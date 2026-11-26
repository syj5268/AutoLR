function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    lag_deadline = t0 + 0.3 * budget
    model = lr.original.model
    vnames = lr.original.variable_names
    sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    xs = Tuple{VariableRef,Int,Int}[]
    zs = Tuple{VariableRef,Int,Int}[]
    ys = Tuple{VariableRef,Int}[]
    for v in all_variables(model)
        nm = name(v)
        parts = split(nm, '_')
        if length(parts) == 3 && (parts[1] == "x" || parts[1] == "z")
            ii = tryparse(Int, parts[2]); jj = tryparse(Int, parts[3])
            (ii === nothing || jj === nothing) && continue
            if parts[1] == "x"
                push!(xs, (v, ii, jj))
            else
                push!(zs, (v, ii, jj))
            end
        elseif length(parts) == 2 && parts[1] == "y"
            jj = tryparse(Int, parts[2])
            jj === nothing && continue
            push!(ys, (v, jj))
        end
    end
    lotids = sort(unique(vcat(Int[t[3] for t in xs], Int[t[2] for t in ys])))
    ordids = sort(unique(Int[t[2] for t in xs]))
    lid = Dict{Int,Int}(); oid = Dict{Int,Int}()
    for (k, jj) in enumerate(lotids); lid[jj] = k; end
    for (k, ii) in enumerate(ordids); oid[ii] = k; end
    nL = length(lotids); nO = length(ordids); np = length(xs)
    vcode = Dict{VariableRef,Tuple{Int,Int}}()
    yname = fill("", nL); yub = zeros(nL)
    for (v, jj) in ys
        l = lid[jj]; yname[l] = name(v)
        yub[l] = has_upper_bound(v) ? floor(upper_bound(v) + 1e-9) : Inf
        vcode[v] = (3, l)
    end
    pord = zeros(Int, np); plot = zeros(Int, np); xname = fill("", np); zname = fill("", np)
    ubx = fill(Inf, np); zub = fill(Inf, np)
    pairkey = Dict{Tuple{Int,Int},Int}()
    for (p, (v, ii, jj)) in enumerate(xs)
        pord[p] = oid[ii]; plot[p] = lid[jj]; xname[p] = name(v)
        ubx[p] = has_upper_bound(v) ? upper_bound(v) : Inf
        pairkey[(ii, jj)] = p; vcode[v] = (1, p)
    end
    for (v, ii, jj) in zs
        p = get(pairkey, (ii, jj), 0)
        p == 0 && continue
        zname[p] = name(v)
        zub[p] = has_upper_bound(v) ? floor(upper_bound(v) + 1e-9) : Inf
        vcode[v] = (2, p)
    end
    objf = objective_function(model)
    a = zeros(np); cz = zeros(np); qT = zeros(nL)
    cst = (objf isa GenericAffExpr) ? sgn * objf.constant : 0.0
    if objf isa GenericAffExpr
        for (v, c) in objf.terms
            cd = get(vcode, v, (0, 0))
            if cd[1] == 1
                a[cd[2]] += sgn * c
            elseif cd[1] == 2
                cz[cd[2]] += sgn * c
            elseif cd[1] == 3
                qT[cd[2]] += sgn * c
            end
        end
    end
    wlo = zeros(np); whi = fill(Inf, np); capO = fill(Inf, nO); Tl = fill(NaN, nL); Pf = NaN
    rows_codes = Vector{Vector{Tuple{Int,Int}}}(); rows_coef = Vector{Vector{Float64}}(); rows_rhs = Float64[]; rows_eq = Bool[]
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref); f = co.func; st = co.set
            rhs = 0.0; sg = 1.0; iseq = false
            if st isa MOI.LessThan
                rhs = st.upper - f.constant
            elseif st isa MOI.GreaterThan
                rhs = -(st.lower - f.constant); sg = -1.0
            elseif st isa MOI.EqualTo
                rhs = st.value - f.constant; iseq = true
            else
                continue
            end
            codes = Tuple{Int,Int}[]; coefs = Float64[]
            nx = 0; nz = 0; ny = 0; px = 0; pz = 0; ly = 0; cxv = 0.0; czv = 0.0; cyv = 0.0; ysum = 0.0; o1 = 0; same = true
            for (v, c) in f.terms
                cd = get(vcode, v, (0, 0)); cc = sg * c
                push!(codes, cd); push!(coefs, cc)
                if cd[1] == 1
                    nx += 1; px = cd[2]; cxv = cc
                    o = pord[cd[2]]
                    if o1 == 0
                        o1 = o
                    elseif o1 != o
                        same = false
                    end
                elseif cd[1] == 2
                    nz += 1; pz = cd[2]; czv = cc
                elseif cd[1] == 3
                    ny += 1; ly = cd[2]; cyv = cc; ysum += cc
                end
            end
            push!(rows_codes, codes); push!(rows_coef, coefs); push!(rows_rhs, rhs); push!(rows_eq, iseq)
            if iseq
                if ny > 0 && nx == 0 && nz == 0 && ysum != 0
                    Pf = rhs * ny / ysum
                end
            elseif nx == 1 && nz == 1 && ny == 0 && px == pz
                if cxv < 0 && czv > 0
                    wlo[px] = max(wlo[px], czv / (-cxv))
                elseif cxv > 0 && czv < 0
                    whi[px] = min(whi[px], -czv / cxv)
                end
            elseif ny == 1 && nz == 0 && cyv < 0
                Tl[ly] = isnan(Tl[ly]) ? -cyv : min(Tl[ly], -cyv)
            elseif nx >= 1 && ny == 0 && nz == 0 && same && cxv > 0
                capO[o1] = min(capO[o1], rhs / cxv)
            end
        end
    end
    P = isnan(Pf) ? 0 : round(Int, Pf)
    Tvals = filter(!isnan, Tl)
    Tdef = isempty(Tvals) ? 0.0 : maximum(Tvals)
    for l in 1:nL
        isnan(Tl[l]) && (Tl[l] = Tdef)
    end
    ordp = [Int[] for _ in 1:nO]; lotp = [Int[] for _ in 1:nL]
    for p in 1:np
        push!(ordp[pord[p]], p); push!(lotp[plot[p]], p)
    end
    for i in 1:nO
        if !isfinite(capO[i])
            sm = 0.0
            for p in ordp[i]; sm += ubx[p]; end
            capO[i] = isfinite(sm) ? sm : 1e9
        end
    end
    for p in 1:np
        ubx[p] = min(ubx[p], capO[pord[p]])
        if isfinite(zub[p]) && isfinite(whi[p])
            ubx[p] = min(ubx[p], zub[p] * whi[p])
        end
        if whi[p] <= 0 || whi[p] < wlo[p]
            ubx[p] = 0.0
        end
        ubx[p] = max(ubx[p], 0.0)
    end
    function fdown(p::Int, v0::Float64)::Float64
        v = min(v0, ubx[p])
        v <= 1e-12 && return 0.0
        wl = wlo[p]; wh = whi[p]
        if !isfinite(wh)
            return v >= wl ? v : 0.0
        end
        (wh <= 0 || wh < wl) && return 0.0
        zz = max(1.0, ceil(v / wh - 1e-9))
        zz = min(zz, zub[p])
        zz < 1 && return 0.0
        v = min(v, zz * wh)
        zz * wl <= v + 1e-12 && return v
        zz -= 1.0
        zz < 1 && return 0.0
        return zz * wh
    end
    function zval(p::Int, v::Float64)::Float64
        v <= 1e-12 && return 0.0
        wh = whi[p]
        isfinite(wh) || return 0.0
        zz = max(1.0, ceil(v / wh - 1e-9))
        return min(zz, zub[p])
    end
    function objval(xv, yv)
        sm = cst
        for p in 1:np
            sm += a[p] * xv[p]
            cz[p] != 0.0 && (sm += cz[p] * zval(p, xv[p]))
        end
        for l in 1:nL; sm += qT[l] * yv[l]; end
        return sm
    end
    function check(xv, yv)
        for r in eachindex(rows_rhs)
            cs = rows_codes[r]; cf = rows_coef[r]; lhs = 0.0
            for t in eachindex(cs)
                cd = cs[t]
                vv = cd[1] == 1 ? xv[cd[2]] : (cd[1] == 2 ? zval(cd[2], xv[cd[2]]) : (cd[1] == 3 ? Float64(yv[cd[2]]) : 0.0))
                lhs += cf[t] * vv
            end
            if rows_eq[r]
                abs(lhs - rows_rhs[r]) > 1e-6 && return false
            else
                lhs > rows_rhs[r] + 1e-6 && return false
            end
        end
        for p in 1:np
            (xv[p] < 0.0 || xv[p] > ubx[p] + 1e-9) && return false
        end
        for l in 1:nL
            (yv[l] < 0 || yv[l] > yub[l]) && return false
        end
        return true
    end
    function build_out(xv, yv)
        vals = Dict{String,Float64}()
        for p in 1:np
            vals[xname[p]] = xv[p]
            zname[p] != "" && (vals[zname[p]] = zval(p, xv[p]))
        end
        for l in 1:nL
            yname[l] != "" && (vals[yname[l]] = Float64(yv[l]))
        end
        for nm in vnames
            haskey(vals, String(nm)) || (vals[String(nm)] = 0.0)
        end
        return vals
    end
    function base_y()
        yv = zeros(Int, nL); rq = P
        for l in sortperm(qT)
            rq <= 0 && break
            tk = Int(min(rq, yub[l])); yv[l] = tk; rq -= tk
        end
        return yv
    end
    xbest = zeros(np); ybest = base_y(); bestobj = objval(xbest, ybest)
    iters = 0; Lbest = -Inf
    if np > 0 && P > 0
        Kmax = Int[Int(min(P, yub[l])) for l in 1:nL]
        lam = zeros(nO); prof = zeros(np); xk = zeros(np); yk = zeros(Int, nL)
        gsub = zeros(nO); xr = zeros(np); usedr = zeros(nO); loadr = zeros(nL)
        sitems = [Int[] for _ in 1:nL]; margs = [Float64[] for _ in 1:nL]
        negs = sort([p for p in 1:np if a[p] < 0], by = p -> (a[p], p))
        pcs = Int[]
        mu = 1.0; noimp = 0
        for it in 1:600
            (it > 1 && time() > lag_deadline) && break
            iters = it
            for p in 1:np; prof[p] = -a[p] - lam[pord[p]]; end
            for l in 1:nL
                its = sitems[l]; empty!(its)
                for p in lotp[l]
                    (prof[p] > 1e-12 && ubx[p] > 1e-12) && push!(its, p)
                end
                sort!(its, by = p -> (-prof[p], p))
                mg = margs[l]; empty!(mg)
                n = length(its); pos = 1; remi = n > 0 ? ubx[its[1]] : 0.0
                for k in 1:Kmax[l]
                    capr = Tl[l]; segv = 0.0
                    while capr > 1e-12 && pos <= n
                        take = min(remi, capr)
                        segv += take * prof[its[pos]]; capr -= take; remi -= take
                        if remi <= 1e-12
                            pos += 1
                            if pos <= n; remi = ubx[its[pos]]; end
                        end
                    end
                    push!(mg, segv - qT[l])
                    pos > n && break
                end
            end
            fill!(yk, 0); Lsum = 0.0
            for cc in 1:P
                bl = 0; bv = -Inf
                for l in 1:nL
                    yk[l] >= Kmax[l] && continue
                    vm = yk[l] < length(margs[l]) ? margs[l][yk[l] + 1] : -qT[l]
                    if vm > bv; bv = vm; bl = l; end
                end
                bl == 0 && break
                yk[bl] += 1; Lsum += bv
            end
            sum(yk) != P && break
            fill!(xk, 0.0)
            for l in 1:nL
                capr = Tl[l] * yk[l]
                for p in sitems[l]
                    capr <= 1e-12 && break
                    tk = min(ubx[p], capr); xk[p] = tk; capr -= tk
                end
            end
            Lval = cst - Lsum
            for i in 1:nO; Lval -= lam[i] * capO[i]; end
            if !isfinite(Lbest) || Lval > Lbest + 1e-9 * max(1.0, abs(Lbest))
                Lbest = Lval; noimp = 0
            else
                noimp += 1
                if noimp >= 15
                    mu *= 0.5; noimp = 0
                end
            end
            fill!(xr, 0.0); fill!(usedr, 0.0); fill!(loadr, 0.0)
            for i in 1:nO
                empty!(pcs)
                for p in ordp[i]; xk[p] > 1e-9 && push!(pcs, p); end
                isempty(pcs) && continue
                sort!(pcs, by = p -> (a[p], p))
                remo = capO[i]
                for p in pcs
                    remo <= 1e-9 && break
                    vq = fdown(p, min(xk[p], remo))
                    xr[p] = vq; remo -= vq; usedr[i] += vq; loadr[plot[p]] += vq
                end
            end
            for p in negs
                i = pord[p]; l = plot[p]
                rr = capO[i] - usedr[i]; rr <= 1e-9 && continue
                sl = Tl[l] * yk[l] - loadr[l]; sl <= 1e-9 && continue
                nv = fdown(p, xr[p] + min(rr, sl))
                if nv > xr[p] + 1e-12
                    dd = nv - xr[p]; xr[p] = nv; usedr[i] += dd; loadr[l] += dd
                end
            end
            ob = objval(xr, yk)
            if ob < bestobj - 1e-9
                bestobj = ob; copyto!(xbest, xr); copyto!(ybest, yk)
            end
            fill!(gsub, 0.0)
            for p in 1:np; gsub[pord[p]] += xk[p]; end
            nrm = 0.0
            for i in 1:nO
                gsub[i] -= capO[i]
                if lam[i] > 0 || gsub[i] > 0; nrm += gsub[i]^2; end
            end
            nrm < 1e-12 && break
            gap = max(bestobj - Lval, 1e-6 * max(1.0, abs(bestobj)))
            stp = mu * gap / nrm
            for i in 1:nO; lam[i] = max(0.0, lam[i] + stp * gsub[i]); end
            mu < 1e-4 && break
        end
    end
    okf = check(xbest, ybest)
    if !okf
        xbest = zeros(np); ybest = base_y(); bestobj = objval(xbest, ybest)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => build_out(xbest, ybest), "diagnostics" => Dict{String,Any}("obj" => bestobj, "lag_iters" => iters, "lag_bound" => (isfinite(Lbest) ? Lbest : 0.0), "ok" => okf))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    deadline = t0 + 0.85 * budget - 0.25
    fs = feasible_solution
    function keep_input(reason)
        vv = Dict{String,Float64}()
        for (kk, vl) in fs; vv[String(kk)] = Float64(vl); end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vv, "diagnostics" => Dict{String,Any}("improved" => false, "reason" => reason))
    end
    model = lr.original.model
    vnames = lr.original.variable_names
    sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    xs = Tuple{VariableRef,Int,Int}[]
    zs = Tuple{VariableRef,Int,Int}[]
    ys = Tuple{VariableRef,Int}[]
    for v in all_variables(model)
        nm = name(v)
        parts = split(nm, '_')
        if length(parts) == 3 && (parts[1] == "x" || parts[1] == "z")
            ii = tryparse(Int, parts[2]); jj = tryparse(Int, parts[3])
            (ii === nothing || jj === nothing) && continue
            if parts[1] == "x"
                push!(xs, (v, ii, jj))
            else
                push!(zs, (v, ii, jj))
            end
        elseif length(parts) == 2 && parts[1] == "y"
            jj = tryparse(Int, parts[2])
            jj === nothing && continue
            push!(ys, (v, jj))
        end
    end
    lotids = sort(unique(vcat(Int[t[3] for t in xs], Int[t[2] for t in ys])))
    ordids = sort(unique(Int[t[2] for t in xs]))
    lid = Dict{Int,Int}(); oid = Dict{Int,Int}()
    for (k, jj) in enumerate(lotids); lid[jj] = k; end
    for (k, ii) in enumerate(ordids); oid[ii] = k; end
    nL = length(lotids); nO = length(ordids); np = length(xs)
    vcode = Dict{VariableRef,Tuple{Int,Int}}()
    yname = fill("", nL); yub = zeros(nL)
    for (v, jj) in ys
        l = lid[jj]; yname[l] = name(v)
        yub[l] = has_upper_bound(v) ? floor(upper_bound(v) + 1e-9) : Inf
        vcode[v] = (3, l)
    end
    pord = zeros(Int, np); plot = zeros(Int, np); xname = fill("", np); zname = fill("", np)
    ubx = fill(Inf, np); zub = fill(Inf, np)
    pairkey = Dict{Tuple{Int,Int},Int}()
    for (p, (v, ii, jj)) in enumerate(xs)
        pord[p] = oid[ii]; plot[p] = lid[jj]; xname[p] = name(v)
        ubx[p] = has_upper_bound(v) ? upper_bound(v) : Inf
        pairkey[(ii, jj)] = p; vcode[v] = (1, p)
    end
    for (v, ii, jj) in zs
        p = get(pairkey, (ii, jj), 0)
        p == 0 && continue
        zname[p] = name(v)
        zub[p] = has_upper_bound(v) ? floor(upper_bound(v) + 1e-9) : Inf
        vcode[v] = (2, p)
    end
    objf = objective_function(model)
    a = zeros(np); cz = zeros(np); qT = zeros(nL)
    cst = (objf isa GenericAffExpr) ? sgn * objf.constant : 0.0
    if objf isa GenericAffExpr
        for (v, c) in objf.terms
            cd = get(vcode, v, (0, 0))
            if cd[1] == 1
                a[cd[2]] += sgn * c
            elseif cd[1] == 2
                cz[cd[2]] += sgn * c
            elseif cd[1] == 3
                qT[cd[2]] += sgn * c
            end
        end
    end
    wlo = zeros(np); whi = fill(Inf, np); capO = fill(Inf, nO); Tl = fill(NaN, nL); Pf = NaN
    rows_codes = Vector{Vector{Tuple{Int,Int}}}(); rows_coef = Vector{Vector{Float64}}(); rows_rhs = Float64[]; rows_eq = Bool[]
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref); f = co.func; st = co.set
            rhs = 0.0; sg = 1.0; iseq = false
            if st isa MOI.LessThan
                rhs = st.upper - f.constant
            elseif st isa MOI.GreaterThan
                rhs = -(st.lower - f.constant); sg = -1.0
            elseif st isa MOI.EqualTo
                rhs = st.value - f.constant; iseq = true
            else
                continue
            end
            codes = Tuple{Int,Int}[]; coefs = Float64[]
            nx = 0; nz = 0; ny = 0; px = 0; pz = 0; ly = 0; cxv = 0.0; czv = 0.0; cyv = 0.0; ysum = 0.0; o1 = 0; same = true
            for (v, c) in f.terms
                cd = get(vcode, v, (0, 0)); cc = sg * c
                push!(codes, cd); push!(coefs, cc)
                if cd[1] == 1
                    nx += 1; px = cd[2]; cxv = cc
                    o = pord[cd[2]]
                    if o1 == 0
                        o1 = o
                    elseif o1 != o
                        same = false
                    end
                elseif cd[1] == 2
                    nz += 1; pz = cd[2]; czv = cc
                elseif cd[1] == 3
                    ny += 1; ly = cd[2]; cyv = cc; ysum += cc
                end
            end
            push!(rows_codes, codes); push!(rows_coef, coefs); push!(rows_rhs, rhs); push!(rows_eq, iseq)
            if iseq
                if ny > 0 && nx == 0 && nz == 0 && ysum != 0
                    Pf = rhs * ny / ysum
                end
            elseif nx == 1 && nz == 1 && ny == 0 && px == pz
                if cxv < 0 && czv > 0
                    wlo[px] = max(wlo[px], czv / (-cxv))
                elseif cxv > 0 && czv < 0
                    whi[px] = min(whi[px], -czv / cxv)
                end
            elseif ny == 1 && nz == 0 && cyv < 0
                Tl[ly] = isnan(Tl[ly]) ? -cyv : min(Tl[ly], -cyv)
            elseif nx >= 1 && ny == 0 && nz == 0 && same && cxv > 0
                capO[o1] = min(capO[o1], rhs / cxv)
            end
        end
    end
    P = isnan(Pf) ? 0 : round(Int, Pf)
    Tvals = filter(!isnan, Tl)
    Tdef = isempty(Tvals) ? 0.0 : maximum(Tvals)
    for l in 1:nL
        isnan(Tl[l]) && (Tl[l] = Tdef)
    end
    ordp = [Int[] for _ in 1:nO]; lotp = [Int[] for _ in 1:nL]
    for p in 1:np
        push!(ordp[pord[p]], p); push!(lotp[plot[p]], p)
    end
    for i in 1:nO
        if !isfinite(capO[i])
            sm = 0.0
            for p in ordp[i]; sm += ubx[p]; end
            capO[i] = isfinite(sm) ? sm : 1e9
        end
    end
    for p in 1:np
        ubx[p] = min(ubx[p], capO[pord[p]])
        if isfinite(zub[p]) && isfinite(whi[p])
            ubx[p] = min(ubx[p], zub[p] * whi[p])
        end
        if whi[p] <= 0 || whi[p] < wlo[p]
            ubx[p] = 0.0
        end
        ubx[p] = max(ubx[p], 0.0)
    end
    function fdown(p::Int, v0::Float64)::Float64
        v = min(v0, ubx[p])
        v <= 1e-12 && return 0.0
        wl = wlo[p]; wh = whi[p]
        if !isfinite(wh)
            return v >= wl ? v : 0.0
        end
        (wh <= 0 || wh < wl) && return 0.0
        zz = max(1.0, ceil(v / wh - 1e-9))
        zz = min(zz, zub[p])
        zz < 1 && return 0.0
        v = min(v, zz * wh)
        zz * wl <= v + 1e-12 && return v
        zz -= 1.0
        zz < 1 && return 0.0
        return zz * wh
    end
    function zval(p::Int, v::Float64)::Float64
        v <= 1e-12 && return 0.0
        wh = whi[p]
        isfinite(wh) || return 0.0
        zz = max(1.0, ceil(v / wh - 1e-9))
        return min(zz, zub[p])
    end
    function objval(xv, yv)
        sm = cst
        for p in 1:np
            sm += a[p] * xv[p]
            cz[p] != 0.0 && (sm += cz[p] * zval(p, xv[p]))
        end
        for l in 1:nL; sm += qT[l] * yv[l]; end
        return sm
    end
    function check(xv, yv)
        for r in eachindex(rows_rhs)
            cs = rows_codes[r]; cf = rows_coef[r]; lhs = 0.0
            for t in eachindex(cs)
                cd = cs[t]
                vv = cd[1] == 1 ? xv[cd[2]] : (cd[1] == 2 ? zval(cd[2], xv[cd[2]]) : (cd[1] == 3 ? Float64(yv[cd[2]]) : 0.0))
                lhs += cf[t] * vv
            end
            if rows_eq[r]
                abs(lhs - rows_rhs[r]) > 1e-6 && return false
            else
                lhs > rows_rhs[r] + 1e-6 && return false
            end
        end
        for p in 1:np
            (xv[p] < 0.0 || xv[p] > ubx[p] + 1e-9) && return false
        end
        for l in 1:nL
            (yv[l] < 0 || yv[l] > yub[l]) && return false
        end
        return true
    end
    function build_out(xv, yv)
        vals = Dict{String,Float64}()
        for p in 1:np
            vals[xname[p]] = xv[p]
            zname[p] != "" && (vals[zname[p]] = zval(p, xv[p]))
        end
        for l in 1:nL
            yname[l] != "" && (vals[yname[l]] = Float64(yv[l]))
        end
        for nm in vnames
            haskey(vals, String(nm)) || (vals[String(nm)] = 0.0)
        end
        return vals
    end
    np == 0 && return keep_input("no_pairs")
    getv(nm) = nm == "" ? 0.0 : Float64(get(fs, nm, 0.0))
    origobj = cst
    for p in 1:np; origobj += a[p] * getv(xname[p]) + cz[p] * getv(zname[p]); end
    for l in 1:nL; origobj += qT[l] * getv(yname[l]); end
    x = zeros(np); y = zeros(Int, nL)
    for p in 1:np; x[p] = fdown(p, max(0.0, getv(xname[p]))); end
    for l in 1:nL; y[l] = round(Int, getv(yname[l])); end
    check(x, y) || return keep_input("snap_check_failed")
    used = zeros(nO); load = zeros(nL); cap = zeros(nL)
    for p in 1:np; used[pord[p]] += x[p]; load[plot[p]] += x[p]; end
    for l in 1:nL; cap[l] = Tl[l] * y[l]; end
    curobj = Ref(objval(x, y))
    logx = Tuple{Int,Float64}[]; logy = Tuple{Int,Int}[]
    lotA = [sort(lotp[l], by = p -> (a[p], p)) for l in 1:nL]
    ordA = [sort(ordp[i], by = p -> (a[p], p)) for i in 1:nO]
    negsorted = sort([p for p in 1:np if a[p] < 0], by = p -> (a[p], p))
    timeup() = time() > deadline
    function putx!(p::Int, v::Float64)
        old = x[p]; push!(logx, (p, old))
        dd = v - old
        used[pord[p]] += dd; load[plot[p]] += dd; x[p] = v
        curobj[] += a[p] * dd + (cz[p] != 0.0 ? cz[p] * (zval(p, v) - zval(p, old)) : 0.0)
        return nothing
    end
    function puty!(l::Int, v::Int)
        old = y[l]; push!(logy, (l, old))
        y[l] = v; cap[l] = Tl[l] * v; curobj[] += qT[l] * (v - old)
        return nothing
    end
    function revert!(mx::Int, my::Int)
        while length(logx) > mx
            (p, old) = pop!(logx)
            dd = old - x[p]
            curobj[] += a[p] * dd + (cz[p] != 0.0 ? cz[p] * (zval(p, old) - zval(p, x[p])) : 0.0)
            used[pord[p]] += dd; load[plot[p]] += dd; x[p] = old
        end
        while length(logy) > my
            (l, old) = pop!(logy)
            curobj[] += qT[l] * (old - y[l]); y[l] = old; cap[l] = Tl[l] * old
        end
        return nothing
    end
    function commit!()
        empty!(logx); empty!(logy)
        return nothing
    end
    function try_add!(p::Int)
        i = pord[p]; l = plot[p]
        rr = capO[i] - used[i]; rr <= 1e-9 && return false
        sl = cap[l] - load[l]; sl <= 1e-9 && return false
        nv = fdown(p, x[p] + min(rr, sl))
        nv > x[p] + 1e-12 || return false
        putx!(p, nv)
        return true
    end
    function fill_order!(i::Int)
        for p in ordA[i]
            a[p] >= 0 && break
            capO[i] - used[i] <= 1e-9 && break
            try_add!(p)
        end
        return nothing
    end
    function fill_lot!(l::Int)
        for p in lotA[l]
            a[p] >= 0 && break
            cap[l] - load[l] <= 1e-9 && break
            try_add!(p)
        end
        return nothing
    end
    function fill_all!()
        for p in negsorted; try_add!(p); end
        return nothing
    end
    function move_piece!(p::Int, p2::Int)
        l2 = plot[p2]
        sl = cap[l2] - load[l2]
        sl <= 1e-9 && return false
        d0 = min(x[p], sl)
        nv2 = fdown(p2, x[p2] + d0)
        dd = nv2 - x[p2]
        dd <= 1e-9 && return false
        nv1 = fdown(p, x[p] - dd)
        putx!(p, nv1); putx!(p2, nv2)
        return true
    end
    function relocate_pass!()
        cnt = 0
        for i in 1:nO
            timeup() && break
            lst = ordA[i]
            for ia in length(lst):-1:1
                p = lst[ia]
                x[p] <= 1e-9 && continue
                for ib in 1:(ia - 1)
                    p2 = lst[ib]
                    a[p2] >= a[p] - 1e-12 && break
                    x[p] <= 1e-9 && break
                    mx = length(logx); my = length(logy); b0 = curobj[]
                    move_piece!(p, p2) || continue
                    fill_order!(i)
                    if curobj[] < b0 - 1e-9
                        commit!(); cnt += 1
                    else
                        revert!(mx, my)
                    end
                end
            end
        end
        return cnt
    end
    function eject_pass!()
        cnt = 0
        for p2 in negsorted
            timeup() && break
            i = pord[p2]; k = plot[p2]
            x[p2] >= ubx[p2] - 1e-9 && continue
            rr = capO[i] - used[i]
            ps = 0; asrc = 0.0; avail = rr
            if rr <= 1e-6
                lst = ordA[i]
                for ia in length(lst):-1:1
                    q = lst[ia]
                    a[q] <= a[p2] + 1e-12 && break
                    if x[q] > 1e-9; ps = q; break; end
                end
                ps == 0 && continue
                asrc = a[ps]; avail = x[ps]
            end
            lk = lotA[k]; p3 = 0
            for ia in length(lk):-1:1
                q = lk[ia]
                a[q] <= a[p2] - asrc + 1e-12 && break
                if x[q] > 1e-9 && pord[q] != i; p3 = q; break; end
            end
            p3 == 0 && continue
            sl = max(0.0, cap[k] - load[k])
            d0 = min(avail, sl + x[p3])
            nv2 = fdown(p2, x[p2] + d0); dd = nv2 - x[p2]
            dd <= 1e-9 && continue
            ee = max(0.0, dd - sl)
            mx = length(logx); my = length(logy); b0 = curobj[]
            if ps != 0; putx!(ps, fdown(ps, x[ps] - dd)); end
            if ee > 0; putx!(p3, fdown(p3, x[p3] - ee)); end
            putx!(p2, nv2)
            fill_order!(pord[p3])
            ps != 0 && fill_lot!(plot[ps])
            fill_order!(i)
            if curobj[] < b0 - 1e-9
                commit!(); cnt += 1
            else
                revert!(mx, my)
            end
        end
        return cnt
    end
    function relocate_into!(k::Int)
        for p2 in lotA[k]
            a[p2] >= 0 && break
            cap[k] - load[k] <= 1e-9 && break
            i = pord[p2]
            lst = ordA[i]
            for ia in length(lst):-1:1
                q = lst[ia]
                a[q] <= a[p2] + 1e-12 && break
                x[q] <= 1e-9 && continue
                mx = length(logx); my = length(logy); b0 = curobj[]
                if move_piece!(q, p2)
                    fill_lot!(plot[q])
                    curobj[] < b0 - 1e-12 || revert!(mx, my)
                end
                cap[k] - load[k] <= 1e-9 && break
            end
        end
        return nothing
    end
    function charge_trial!(j::Int, k::Int)
        b0 = curobj[]; mx = length(logx); my = length(logy)
        puty!(j, y[j] - 1)
        ev = Int[]
        lj = lotA[j]
        for ia in length(lj):-1:1
            ex = load[j] - cap[j]
            ex <= 1e-9 && break
            q = lj[ia]
            x[q] <= 1e-12 && continue
            putx!(q, fdown(q, x[q] - ex)); push!(ev, pord[q])
        end
        if load[j] - cap[j] > 1e-9
            revert!(mx, my); return false
        end
        puty!(k, y[k] + 1)
        fill_lot!(k)
        relocate_into!(k)
        for i in ev; fill_order!(i); end
        fill_lot!(j)
        if curobj[] < b0 - 1e-9
            commit!(); return true
        end
        revert!(mx, my)
        return false
    end
    function est!(remv, insv, lamc, buf)
        for i in 1:nO
            lamc[i] = 0.0
            if capO[i] - used[i] <= 1e-6
                w = -Inf
                for p in ordp[i]; x[p] > 1e-9 && (w = max(w, a[p])); end
                lamc[i] = isfinite(w) ? max(0.0, -w) : 0.0
            end
        end
        for j in 1:nL
            remv[j] = Inf
            y[j] >= 1 || continue
            ex = load[j] - (cap[j] - Tl[j]); cost = 0.0
            lj = lotA[j]
            for ia in length(lj):-1:1
                ex <= 1e-9 && break
                q = lj[ia]
                x[q] > 1e-12 || continue
                tk = min(x[q], ex); cost -= a[q] * tk; ex -= tk
            end
            remv[j] = -qT[j] + cost
        end
        for k in 1:nL
            insv[k] = Inf
            y[k] + 1 <= yub[k] || continue
            empty!(buf)
            for q in lotA[k]
                a[q] >= 0 && break
                i = pord[q]; room = ubx[q] - x[q]
                room <= 1e-9 && continue
                rr = capO[i] - used[i]
                if rr > 1e-6
                    push!(buf, (-a[q], min(rr, room)))
                else
                    pv = -a[q] - lamc[i]
                    pv > 1e-12 && push!(buf, (pv, room))
                end
            end
            sort!(buf, by = t -> -t[1])
            capr = Tl[k]; gain = 0.0
            for (pv, am) in buf
                capr <= 1e-9 && break
                tk = min(am, capr); gain += pv * tk; capr -= tk
            end
            insv[k] = qT[k] - gain
        end
        return nothing
    end
    function charge_pass!()
        acc = 0
        lamc = zeros(nO); remv = fill(Inf, nL); insv = fill(Inf, nL)
        buf = Tuple{Float64,Float64}[]
        width = 6
        while !timeup()
            est!(remv, insv, lamc, buf)
            js = sort([j for j in 1:nL if isfinite(remv[j])], by = j -> (remv[j], j))
            ks = sort([k for k in 1:nL if isfinite(insv[k])], by = k -> (insv[k], k))
            js = js[1:min(length(js), width)]; ks = ks[1:min(length(ks), width)]
            combos = Tuple{Float64,Int,Int}[]
            for j in js, k in ks
                j != k && push!(combos, (remv[j] + insv[k], j, k))
            end
            sort!(combos)
            found = false
            for (est, j, k) in combos
                timeup() && break
                if charge_trial!(j, k)
                    found = true; break
                end
            end
            if found
                acc += 1; width = 6
            else
                width >= nL && break
                width = min(nL, width * 4)
            end
        end
        return acc
    end
    function ls!()
        mv = 0
        while !timeup()
            before = curobj[]
            for p in 1:np
                if x[p] > 0.0 && a[p] > 1e-12
                    putx!(p, 0.0)
                end
            end
            fill_all!(); commit!()
            mv += relocate_pass!()
            mv += eject_pass!()
            mv += charge_pass!()
            curobj[] < before - 1e-7 || break
        end
        return mv
    end
    nmoves = ls!()
    bestx = copy(x); besty = copy(y); bestvR = Ref(curobj[])
    function restore_best!()
        copyto!(x, bestx); copyto!(y, besty)
        fill!(used, 0.0); fill!(load, 0.0)
        for p in 1:np; used[pord[p]] += x[p]; load[plot[p]] += x[p]; end
        for l in 1:nL; cap[l] = Tl[l] * y[l]; end
        curobj[] = objval(x, y)
        empty!(logx); empty!(logy)
        return nothing
    end
    rsr = Ref{UInt64}(0x9E3779B97F4A7C15)
    function rnd(n::Int)::Int
        n <= 1 && return 1
        rsr[] = rsr[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rsr[] >> 33) % UInt64(n)) + 1
    end
    fdl = t0 + 0.66 * budget
    fhard = t0 + 0.72 * budget
    nodeR = nO + nL + 1
    nV = nodeR
    ahead = Int[]; arc_rc = Float64[]; acost = Float64[]
    adj = [Int[] for _ in 1:nV]
    function addarc!(u::Int, w::Int, cp::Float64, cc::Float64)::Int
        push!(ahead, w); push!(arc_rc, cp); push!(acost, cc); push!(adj[u], length(ahead))
        push!(ahead, u); push!(arc_rc, 0.0); push!(acost, -cc); push!(adj[w], length(ahead))
        return length(ahead) - 1
    end
    revarc(e::Int) = isodd(e) ? e + 1 : e - 1
    oarc = zeros(Int, nO)
    for i in 1:nO; oarc[i] = addarc!(nodeR, i, Float64(capO[i]), 0.0); end
    parc = zeros(Int, np)
    for p in 1:np
        if a[p] < -1e-12 && ubx[p] > 1e-9
            parc[p] = addarc!(pord[p], nO + plot[p], ubx[p], a[p])
        end
    end
    larc = zeros(Int, nL)
    for l in 1:nL; larc[l] = addarc!(nO + l, nodeR, 0.0, 0.0); end
    pot = zeros(nV)
    for p in 1:np
        if parc[p] > 0
            wn = nO + plot[p]; pot[wn] = min(pot[wn], a[p])
        end
    end
    fdist = fill(Inf, nV); fpred = zeros(Int, nV); fdone = falses(nV)
    hk = Float64[]; hv = Int[]
    fcost = Ref(0.0); fbroken = Ref(false)
    fC = zeros(nL)
    fy = copy(besty)
    C_rc = copy(arc_rc); C_pot = copy(pot); C_fy = copy(fy); C_fC = copy(fC); C_c = Ref(0.0)
    B_rc = copy(arc_rc); B_pot = copy(pot); B_fy = copy(fy); B_fC = copy(fC); B_c = Ref(0.0)
    frem = fill(Inf, nL); fins = fill(Inf, nL)
    fcombo = Tuple{Float64,Int,Int}[]
    function hpush!(kv::Float64, nd::Int)
        push!(hk, kv); push!(hv, nd)
        c0 = length(hk)
        while c0 > 1
            pa = c0 >> 1
            hk[pa] <= hk[c0] && break
            hk[pa], hk[c0] = hk[c0], hk[pa]
            hv[pa], hv[c0] = hv[c0], hv[pa]
            c0 = pa
        end
        return nothing
    end
    function hpop!()::Int
        nd = hv[1]
        lk2 = pop!(hk); lv2 = pop!(hv)
        n2 = length(hk)
        if n2 > 0
            hk[1] = lk2; hv[1] = lv2
            c0 = 1
            while true
                c1 = 2 * c0; c2 = c1 + 1; mm = c0
                if c1 <= n2 && hk[c1] < hk[mm]; mm = c1; end
                if c2 <= n2 && hk[c2] < hk[mm]; mm = c2; end
                mm == c0 && break
                hk[mm], hk[c0] = hk[c0], hk[mm]
                hv[mm], hv[c0] = hv[c0], hv[mm]
                c0 = mm
            end
        end
        return nd
    end
    function dijk!(src::Int, tgt::Int)::Float64
        fill!(fdist, Inf); fill!(fdone, false)
        empty!(hk); empty!(hv)
        fdist[src] = 0.0; hpush!(0.0, src)
        while !isempty(hk)
            u = hpop!()
            fdone[u] && continue
            fdone[u] = true
            u == tgt && break
            du = fdist[u]; pu = pot[u]
            for e in adj[u]
                arc_rc[e] > 1e-9 || continue
                w = ahead[e]
                fdone[w] && continue
                rcst = acost[e] + pu - pot[w]
                if rcst < 0.0; rcst = 0.0; end
                nd2 = du + rcst
                if nd2 < fdist[w]
                    fdist[w] = nd2; fpred[w] = e; hpush!(nd2, w)
                end
            end
        end
        return fdone[tgt] ? fdist[tgt] : Inf
    end
    function route!(src::Int, tgt::Int, amt0::Float64)
        amt = amt0; guard = 0
        while amt > 1e-9
            guard += 1
            if guard > 200000 || time() > fhard
                fbroken[] = true; return nothing
            end
            D = dijk!(src, tgt)
            if !isfinite(D)
                fbroken[] = true; return nothing
            end
            for vq in 1:nV
                if fdone[vq]
                    pot[vq] += min(fdist[vq], D)
                else
                    pot[vq] += D
                end
            end
            bn = amt; vn = tgt
            while vn != src
                e = fpred[vn]; bn = min(bn, arc_rc[e]); vn = ahead[revarc(e)]
            end
            vn = tgt
            while vn != src
                e = fpred[vn]; er = revarc(e)
                arc_rc[e] -= bn; arc_rc[er] += bn
                fcost[] += bn * acost[e]
                vn = ahead[er]
            end
            amt -= bn
        end
        return nothing
    end
    function set_cap!(l::Int, newC::Float64)
        e = larc[l]; er = e + 1
        fl = arc_rc[er]
        fC[l] = newC
        if newC >= fl - 1e-9
            arc_rc[e] = max(0.0, newC - fl)
            if arc_rc[e] > 1e-9 && pot[nO + l] - pot[nodeR] < -1e-10
                d = arc_rc[e]
                arc_rc[e] = 0.0; arc_rc[er] += d
                route!(nodeR, nO + l, d)
            end
        else
            d = fl - newC
            arc_rc[er] = newC; arc_rc[e] = 0.0
            route!(nO + l, nodeR, d)
        end
        return nothing
    end
    function fexact()::Float64
        sm2 = 0.0
        for p in 1:np
            parc[p] > 0 && (sm2 += a[p] * arc_rc[parc[p] + 1])
        end
        return sm2
    end
    function lpq()::Float64
        sm3 = fcost[]
        for l in 1:nL; sm3 += qT[l] * fy[l]; end
        return sm3
    end
    function ssave!(Src, Spot, Sfy, SfC, Sc)
        copyto!(Src, arc_rc); copyto!(Spot, pot); copyto!(Sfy, fy); copyto!(SfC, fC); Sc[] = fcost[]
        return nothing
    end
    function sload!(Src, Spot, Sfy, SfC, Sc)
        copyto!(arc_rc, Src); copyto!(pot, Spot); copyto!(fy, Sfy); copyto!(fC, SfC); fcost[] = Sc[]
        return nothing
    end
    function apply_move!(j::Int, k::Int)
        fy[k] += 1; set_cap!(k, Tl[k] * fy[k])
        fbroken[] && return nothing
        fy[j] -= 1; set_cap!(j, Tl[j] * fy[j])
        return nothing
    end
    function flow_round!()::Int
        ssave!(C_rc, C_pot, C_fy, C_fC, C_c)
        fill!(frem, Inf); fill!(fins, Inf)
        for j in 1:nL
            fy[j] >= 1 || continue
            time() > fdl && return -1
            c0 = fcost[]
            fy[j] -= 1; set_cap!(j, Tl[j] * fy[j])
            if fbroken[]
                sload!(C_rc, C_pot, C_fy, C_fC, C_c); return -1
            end
            frem[j] = fcost[] - c0 - qT[j]
            sload!(C_rc, C_pot, C_fy, C_fC, C_c)
        end
        for k in 1:nL
            fy[k] + 1 <= yub[k] || continue
            time() > fdl && return -1
            c0 = fcost[]
            fy[k] += 1; set_cap!(k, Tl[k] * fy[k])
            if fbroken[]
                sload!(C_rc, C_pot, C_fy, C_fC, C_c); return -1
            end
            fins[k] = fcost[] - c0 + qT[k]
            sload!(C_rc, C_pot, C_fy, C_fC, C_c)
        end
        jl2 = [j for j in 1:nL if isfinite(frem[j])]
        sort!(jl2, by = j -> (frem[j], j))
        kl2 = [k for k in 1:nL if isfinite(fins[k])]
        sort!(kl2, by = k -> (fins[k], k))
        nj = min(length(jl2), 30); nk = min(length(kl2), 30)
        empty!(fcombo)
        for aa in 1:nj, bb in 1:nk
            j = jl2[aa]; k = kl2[bb]
            j != k && push!(fcombo, (frem[j] + fins[k], j, k))
        end
        sort!(fcombo)
        acc2 = 0; tries = 0; touched = falses(nL)
        for (es, j, k) in fcombo
            tries >= 40 && break
            time() > fdl && break
            (touched[j] || touched[k]) && continue
            (fy[j] >= 1 && fy[k] + 1 <= yub[k]) || continue
            tries += 1
            c0 = fcost[]
            apply_move!(j, k)
            if fbroken[]
                sload!(C_rc, C_pot, C_fy, C_fC, C_c); return -1
            end
            dl = fcost[] - c0 + qT[k] - qT[j]
            if dl < -1e-6
                acc2 += 1; touched[j] = true; touched[k] = true
                ssave!(C_rc, C_pot, C_fy, C_fC, C_c)
            else
                sload!(C_rc, C_pot, C_fy, C_fC, C_c)
            end
        end
        return acc2
    end
    flow_ok = time() < fdl && P > 0
    if flow_ok
        for l in 1:nL
            fy[l] > 0 || continue
            set_cap!(l, Tl[l] * fy[l])
            if fbroken[]
                flow_ok = false; break
            end
        end
    end
    lp_rounds = 0; lp_acc = 0; lp_kicks = 0; conv_obj = 0.0; lp_best = 0.0; lp_start = 0.0
    if flow_ok
        fcost[] = fexact()
        lp_start = lpq()
        bestLP = Ref(lp_start)
        ssave!(B_rc, B_pot, B_fy, B_fC, B_c)
        while time() < fdl
            rr0 = flow_round!()
            rr0 < 0 && break
            lp_rounds += 1; lp_acc += rr0
            rr0 > 0 && continue
            clf = lpq()
            if clf < bestLP[] - 1e-6
                bestLP[] = clf; ssave!(B_rc, B_pot, B_fy, B_fC, B_c)
            else
                sload!(B_rc, B_pot, B_fy, B_fC, B_c)
            end
            jl = [j for j in 1:nL if isfinite(frem[j]) && fy[j] >= 1]
            sort!(jl, by = j -> (frem[j], j))
            kl = [k for k in 1:nL if isfinite(fins[k]) && fy[k] + 1 <= yub[k]]
            sort!(kl, by = k -> (fins[k], k))
            (isempty(jl) || isempty(kl)) && break
            nmv = rnd(3)
            for t in 1:nmv
                j = jl[rnd(min(10, length(jl)))]; k = kl[rnd(min(10, length(kl)))]
                (j != k && fy[j] >= 1 && fy[k] + 1 <= yub[k]) || continue
                apply_move!(j, k)
                fbroken[] && break
            end
            if fbroken[]
                sload!(B_rc, B_pot, B_fy, B_fC, B_c); break
            end
            lp_kicks += 1
        end
        if lpq() > bestLP[] + 1e-9
            sload!(B_rc, B_pot, B_fy, B_fC, B_c)
        end
        lp_best = lpq()
        if time() < deadline
            for p in 1:np
                fv = parc[p] > 0 ? arc_rc[parc[p] + 1] : 0.0
                x[p] = fdown(p, max(0.0, fv))
            end
            for l in 1:nL; y[l] = fy[l]; end
            fill!(used, 0.0); fill!(load, 0.0)
            for p in 1:np; used[pord[p]] += x[p]; load[plot[p]] += x[p]; end
            for l in 1:nL; cap[l] = Tl[l] * y[l]; end
            for l in 1:nL
                if load[l] > cap[l] + 1e-9
                    lj2 = lotA[l]
                    for ia in length(lj2):-1:1
                        exl = load[l] - cap[l]
                        exl <= 1e-9 && break
                        q = lj2[ia]
                        x[q] <= 1e-12 && continue
                        nvq = fdown(q, x[q] - exl); ddq = nvq - x[q]
                        x[q] = nvq; load[l] += ddq; used[pord[q]] += ddq
                    end
                end
            end
            for i in 1:nO
                if used[i] > capO[i] + 1e-9
                    lo2 = ordA[i]
                    for ia in length(lo2):-1:1
                        exo = used[i] - capO[i]
                        exo <= 1e-9 && break
                        q = lo2[ia]
                        x[q] <= 1e-12 && continue
                        nvq = fdown(q, x[q] - exo); ddq = nvq - x[q]
                        x[q] = nvq; used[i] += ddq; load[plot[q]] += ddq
                    end
                end
            end
            curobj[] = objval(x, y); empty!(logx); empty!(logy)
            nmoves += ls!()
            conv_obj = curobj[]
            if curobj[] < bestvR[] - 1e-9 && check(x, y)
                copyto!(bestx, x); copyto!(besty, y); bestvR[] = curobj[]
            end
        end
    end
    restore_best!()
    if check(x, y)
        fo = objval(x, y)
        if fo < origobj - 1e-9
            return Dict{String,Any}("method" => "agent_generated", "variables" => build_out(x, y), "diagnostics" => Dict{String,Any}("improved" => true, "obj" => fo, "orig_obj" => origobj, "moves" => nmoves, "flow_ok" => flow_ok, "lp_rounds" => lp_rounds, "lp_acc" => lp_acc, "lp_kicks" => lp_kicks, "lp_start" => lp_start, "lp_best" => lp_best, "conv_obj" => conv_obj))
        end
    end
    return keep_input("no_improvement")
end
