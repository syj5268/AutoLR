function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    tlim = t0 + 0.35 * budget
    orig = lr.original
    model = orig.model
    vnames = orig.variable_names
    sgn = orig.objective_sense == :Min ? -1.0 : 1.0
    allv = all_variables(model)
    nameinfo = Dict{String,NTuple{4,Int}}()
    vinfo = Dict{VariableRef,NTuple{4,Int}}()
    n0 = 0; nP0 = 0; nK0 = 0
    for v in allv
        nm = name(v)
        parts = split(nm, '_')
        info = (0, 0, 0, 0)
        if length(parts) == 4 && (parts[1] == "x" || parts[1] == "z" || parts[1] == "w")
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3]); a3 = tryparse(Int, parts[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a1 >= 0 && a2 >= 0 && a3 >= 0
                tc = parts[1] == "x" ? 1 : (parts[1] == "z" ? 3 : 4)
                info = (tc, a1 + 1, a2 + 1, a3 + 1)
            end
        elseif length(parts) == 3 && parts[1] == "y"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3])
            if a1 !== nothing && a2 !== nothing && a1 >= 0 && a2 >= 0
                info = (2, a1 + 1, a2 + 1, 0)
            end
        end
        vinfo[v] = info
        nameinfo[nm] = info
        if info[1] == 1
            n0 = max(n0, info[2], info[3]); nP0 = max(nP0, info[4])
        elseif info[1] == 2
            n0 = max(n0, info[2], info[3])
        elseif info[1] >= 3
            n0 = max(n0, info[2]); nP0 = max(nP0, info[3]); nK0 = max(nK0, info[4])
        end
    end
    n = max(n0, 1); nP = max(nP0, 1); nK = max(nK0, 1)
    s = zeros(n, nP, nK); D = fill(Inf, n, nP, nK); gz = zeros(n, nP, nK); gw = zeros(n, nP, nK)
    shipc = zeros(n, n, nP); capx = zeros(n, n, nP); A = fill(Inf, n); B = fill(n, n)
    objf = objective_function(model)
    objconst = objf isa GenericAffExpr ? Float64(objf.constant) : 0.0
    objc = Dict{String,Float64}()
    if objf isa GenericAffExpr
        for (v, cf) in objf.terms
            nm = name(v)
            objc[nm] = get(objc, nm, 0.0) + Float64(cf)
            info = get(vinfo, v, (0, 0, 0, 0))
            c2 = sgn * Float64(cf)
            if info[1] == 1 && info[2] != info[3]
                shipc[info[2], info[3], info[4]] -= c2
            elseif info[1] == 3
                gz[info[2], info[3], info[4]] += c2
            elseif info[1] == 4
                gw[info[2], info[3], info[4]] += c2
            end
        end
    end
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        (S <: MOI.LessThan || S <: MOI.EqualTo || S <: MOI.GreaterThan) || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            f = co.func
            st = co.set
            rhs = 0.0
            if st isa MOI.LessThan
                rhs = Float64(st.upper)
            elseif st isa MOI.GreaterThan
                rhs = Float64(st.lower)
            else
                rhs = Float64(st.value)
            end
            rhs -= Float64(f.constant)
            nx = 0; ny = 0; nz = 0; nw = 0
            for (v, cf) in f.terms
                tt = get(vinfo, v, (0, 0, 0, 0))[1]
                if tt == 1
                    nx += 1
                elseif tt == 2
                    ny += 1
                elseif tt == 3
                    nz += 1
                elseif tt == 4
                    nw += 1
                end
            end
            if st isa MOI.EqualTo && nw == 1 && nz == 0 && ny == 0
                wc = 0.0; wi = (0, 0, 0, 0)
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if inf[1] == 4
                        wc = Float64(cf); wi = inf
                    end
                end
                wc == 0.0 && continue
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if inf[1] == 1 && inf[3] == wi[2] && inf[4] == wi[3]
                        s[inf[2], wi[3], wi[4]] = -Float64(cf) / wc
                    end
                end
            elseif st isa MOI.LessThan && nz == 1 && nx == 0 && ny == 0 && nw == 0
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if inf[1] == 3 && cf > 0
                        D[inf[2], inf[3], inf[4]] = min(D[inf[2], inf[3], inf[4]], rhs / Float64(cf))
                    end
                end
            elseif st isa MOI.LessThan && nx > 0 && ny == 0 && nz == 0 && nw == 0
                oi = 0; ok = true
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if oi == 0
                        oi = inf[2]
                    elseif inf[2] != oi
                        ok = false
                    end
                    inf[2] == inf[3] && (ok = false)
                end
                if ok && oi > 0
                    A[oi] = min(A[oi], rhs)
                    for (v, cf) in f.terms
                        inf = get(vinfo, v, (0, 0, 0, 0))
                        capx[inf[2], inf[3], inf[4]] = Float64(cf)
                    end
                end
            elseif st isa MOI.LessThan && ny > 0 && nx == 0 && nz == 0 && nw == 0
                oi = 0; ok = true; mc = 0.0
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if oi == 0
                        oi = inf[2]
                    elseif inf[2] != oi
                        ok = false
                    end
                    mc = max(mc, Float64(cf))
                end
                if ok && oi > 0 && mc > 0
                    B[oi] = min(B[oi], max(0, floor(Int, rhs / mc + 1e-9)))
                end
            end
        end
    end
    mu = zeros(n)
    nu = zeros(n, n, nP)
    duals = get(raw_data, "dual_variables", nothing)
    rdat = lr.relaxed_data
    if duals isa AbstractVector
        for (idx, rec) in enumerate(rdat)
            idx > length(duals) && break
            dv = duals[idx]
            (dv isa Number && isfinite(dv)) || continue
            prt = split(string(rec.name), '_')
            if length(prt) == 2 && prt[1] == "c4f"
                ii = tryparse(Int, prt[2])
                if ii !== nothing && 0 <= ii < n
                    mu[ii + 1] = abs(Float64(dv))
                end
            elseif length(prt) == 4 && prt[1] == "c4h"
                ii = tryparse(Int, prt[2]); jj = tryparse(Int, prt[3]); pp = tryparse(Int, prt[4])
                if ii !== nothing && jj !== nothing && pp !== nothing && 0 <= ii < n && 0 <= jj < n && 0 <= pp < nP
                    nu[ii + 1, jj + 1, pp + 1] = abs(Float64(dv))
                end
            end
        end
    end
    W = zeros(n, nP, nK)
    dest = zeros(Int, n, nP)
    cnt = zeros(Int, n, n)
    nlinks = zeros(Int, n)
    used = zeros(n)
    objR = Ref(0.0)
    function contrib(j::Int, p::Int, k::Int, wv::Float64)
        g = gz[j, p, k]
        zv = g > 0 ? max(0.0, min(D[j, p, k], wv)) : 0.0
        return g * zv + gw[j, p, k] * wv
    end
    function dV(j::Int, p::Int, i::Int, sg::Float64)
        acc = 0.0
        for k in 1:nK
            sv = s[i, p, k]
            sv == 0.0 && continue
            wv = W[j, p, k]
            acc += contrib(j, p, k, wv + sg * sv) - contrib(j, p, k, wv)
        end
        return acc
    end
    function move!(i::Int, p::Int, nd::Int)
        od = dest[i, p]
        od == nd && return 0.0
        delta = dV(od, p, i, -1.0)
        for k in 1:nK
            W[od, p, k] -= s[i, p, k]
        end
        delta += dV(nd, p, i, 1.0)
        for k in 1:nK
            W[nd, p, k] += s[i, p, k]
        end
        if od != i
            delta += shipc[i, od, p]
            used[i] -= capx[i, od, p]
            cnt[i, od] -= 1
            cnt[i, od] == 0 && (nlinks[i] -= 1)
        end
        if nd != i
            delta -= shipc[i, nd, p]
            used[i] += capx[i, nd, p]
            cnt[i, nd] += 1
            cnt[i, nd] == 1 && (nlinks[i] += 1)
        end
        dest[i, p] = nd
        objR[] += delta
        return delta
    end
    function reset_home!()
        fill!(cnt, 0); fill!(nlinks, 0); fill!(used, 0.0)
        for i in 1:n, p in 1:nP
            dest[i, p] = i
            for k in 1:nK
                W[i, p, k] = s[i, p, k]
            end
        end
        acc = 0.0
        for j in 1:n, p in 1:nP, k in 1:nK
            acc += contrib(j, p, k, W[j, p, k])
        end
        objR[] = acc
        return nothing
    end
    function set_state!(dm::Matrix{Int})
        reset_home!()
        for i in 1:n, p in 1:nP
            if dm[i, p] != i
                move!(i, p, dm[i, p])
            end
        end
        return nothing
    end
    function packsel(i::Int, j::Int, cap::Float64, pm::Float64)
        cs = Int[]; gs = Float64[]; ws = Float64[]; ks = Float64[]
        for p in 1:nP
            dest[i, p] == i || continue
            g = dV(j, p, i, 1.0) + dV(i, p, i, -1.0) - shipc[i, j, p]
            g > 1e-9 || continue
            push!(cs, p); push!(gs, g); push!(ws, capx[i, j, p])
            push!(ks, g - pm * capx[i, j, p] - nu[i, j, p])
        end
        bsel = Int[]; bval = 0.0
        isempty(cs) && return bsel, bval
        for mode in 1:2
            ordp = mode == 1 ? sortperm(ks, rev = true) : sortperm(gs ./ max.(ws, 1e-9), rev = true)
            remc = cap; selc = Int[]; valc = 0.0
            for t in ordp
                if ws[t] <= remc + 1e-9
                    push!(selc, cs[t]); valc += gs[t]; remc -= ws[t]
                end
            end
            if valc > bval + 1e-12
                bval = valc; bsel = selc
            end
        end
        if isfinite(cap) && cap > -1e-9 && cap < 1e8
            intok = true
            for wq in ws
                if wq < 0 || abs(wq - round(wq)) > 1e-9
                    intok = false
                    break
                end
            end
            C = intok ? floor(Int, cap + 1e-9) : -1
            if intok && C >= 0 && C * length(cs) <= 4000000
                fsel = Int[]; fval = 0.0; items = Int[]
                for t in eachindex(cs)
                    wt = round(Int, ws[t])
                    if wt == 0
                        push!(fsel, cs[t]); fval += gs[t]
                    elseif wt <= C
                        push!(items, t)
                    end
                end
                m = length(items)
                dp = zeros(C + 1)
                take = falses(m, C + 1)
                for q in 1:m
                    t = items[q]
                    wt = round(Int, ws[t]); g = gs[t]
                    for cc in C:-1:wt
                        vnew = dp[cc - wt + 1] + g
                        if vnew > dp[cc + 1] + 1e-12
                            dp[cc + 1] = vnew
                            take[q, cc + 1] = true
                        end
                    end
                end
                cc = C
                for q in m:-1:1
                    if take[q, cc + 1]
                        t = items[q]
                        push!(fsel, cs[t])
                        cc -= round(Int, ws[t])
                    end
                end
                tv = fval + dp[C + 1]
                if tv > bval + 1e-9
                    bval = tv; bsel = fsel
                end
            end
        end
        return bsel, bval
    end
    function build_output(dm::Matrix{Int})
        Wl = zeros(n, nP, nK)
        lk = falses(n, n)
        for i in 1:n, p in 1:nP
            jd = dm[i, p]
            for k in 1:nK
                Wl[jd, p, k] += s[i, p, k]
            end
            jd != i && (lk[i, jd] = true)
        end
        outv = Dict{String,Float64}()
        for v in allv
            info = vinfo[v]
            val = 0.0
            if info[1] == 1
                val = dm[info[2], info[4]] == info[3] ? 1.0 : 0.0
            elseif info[1] == 2
                val = lk[info[2], info[3]] ? 1.0 : 0.0
            elseif info[1] == 3
                val = gz[info[2], info[3], info[4]] > 0 ? max(0.0, min(D[info[2], info[3], info[4]], Wl[info[2], info[3], info[4]])) : 0.0
            elseif info[1] == 4
                val = Wl[info[2], info[3], info[4]]
            end
            if has_lower_bound(v)
                val = max(val, lower_bound(v))
            end
            if has_upper_bound(v)
                val = min(val, upper_bound(v))
            end
            if is_binary(v)
                val = val >= 0.5 ? 1.0 : 0.0
            elseif is_integer(v)
                val = round(val)
            end
            outv[name(v)] = val
        end
        for nm in vnames
            haskey(outv, nm) || (outv[nm] = 0.0)
        end
        return outv
    end
    function solve_store!(i::Int, pm::Vector{Float64})
        old = dest[i, :]
        oldobj = objR[]
        for p in 1:nP
            dest[i, p] != i && move!(i, p, i)
        end
        for l in 1:B[i]
            bestj = 0; bestval = 1e-9; bestsel = Int[]
            capr = A[i] - used[i]
            for j in 1:n
                (j == i || cnt[i, j] > 0) && continue
                sel, val = packsel(i, j, capr, pm[i])
                if val > bestval
                    bestval = val; bestj = j; bestsel = sel
                end
            end
            bestj == 0 && break
            for p in bestsel
                move!(i, p, bestj)
            end
        end
        if objR[] < oldobj - 1e-9
            for p in 1:nP
                dest[i, p] != i && move!(i, p, i)
            end
            for p in 1:nP
                old[p] != i && move!(i, p, old[p])
            end
            objR[] = oldobj
            return false
        end
        return objR[] > oldobj + 1e-9
    end
    function lr_start(vals)
        xv = zeros(n, n, nP); yv = zeros(n, n)
        for (kk, vq) in vals
            inf = get(nameinfo, string(kk), (0, 0, 0, 0))
            fv = vq isa Number ? Float64(vq) : 0.0
            if inf[1] == 1
                xv[inf[2], inf[3], inf[4]] = fv
            elseif inf[1] == 2
                yv[inf[2], inf[3]] = fv
            end
        end
        dm = zeros(Int, n, nP)
        for i in 1:n
            for p in 1:nP
                dm[i, p] = i
            end
            B[i] <= 0 && continue
            sc = zeros(n)
            for j in 1:n
                if j == i
                    sc[j] = -Inf
                else
                    tot = yv[i, j]
                    for p in 1:nP
                        tot += xv[i, j, p]
                    end
                    sc[j] = tot
                end
            end
            ordj = sortperm(sc, rev = true)
            links = Int[]
            for j in ordj
                j == i && continue
                sc[j] > 1e-6 || break
                push!(links, j)
                length(links) >= B[i] && break
            end
            isempty(links) && continue
            cand = Tuple{Float64,Int,Int}[]
            for p in 1:nP
                bj = 0; bv = -1.0
                for j in links
                    if xv[i, j, p] > bv
                        bv = xv[i, j, p]; bj = j
                    end
                end
                if bj > 0 && bv > 1e-6 && (bv >= 0.5 || bv > xv[i, i, p] + 1e-9)
                    push!(cand, (bv, -p, bj))
                end
            end
            sort!(cand, rev = true)
            u = 0.0
            for (cv, mp, cj) in cand
                pq = -mp
                if u + capx[i, cj, pq] <= A[i] + 1e-9
                    dm[i, pq] = cj
                    u += capx[i, cj, pq]
                end
            end
        end
        return dm
    end
    starts = Matrix{Int}[]
    snames = String[]
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        apv = get(ap, "variables", nothing)
        if apv isa AbstractDict
            push!(starts, lr_start(apv)); push!(snames, "aggregate")
        end
    end
    rv = get(raw_data, "variables", nothing)
    if rv isa AbstractDict
        push!(starts, lr_start(rv)); push!(snames, "current")
    end
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector && !isempty(its)
        L = length(its)
        for off in (1, 3, 7, 15, 31)
            q = L - off
            q >= 1 || break
            itv = its[q]
            if itv isa AbstractDict
                ivv = get(itv, "variables", nothing)
                if ivv isa AbstractDict
                    push!(starts, lr_start(ivv)); push!(snames, "iterate")
                end
            end
        end
    end
    reset_home!()
    if isempty(starts)
        push!(starts, copy(dest)); push!(snames, "home")
    end
    refacc = 0.0; nref = 0
    for idx in eachindex(gz)
        if gz[idx] > 0
            refacc += gz[idx] + gw[idx]; nref += 1
        end
    end
    refv = nref > 0 ? refacc / nref : 1.0
    order = sortperm(collect(1:n), by = ii -> (-mu[ii], ii))
    bestdm = copy(starts[1]); bestobj = -Inf; bestsrc = ""
    npasses = 0
    for si in eachindex(starts)
        if si > 1 && time() > tlim
            break
        end
        set_state!(starts[si])
        if objR[] > bestobj + 1e-9
            bestobj = objR[]; bestdm = copy(dest); bestsrc = snames[si]
        end
        pmu = copy(mu)
        stall = 0
        for pass in 1:60
            npasses += 1
            improved = false
            for i in order
                if solve_store!(i, pmu)
                    improved = true
                end
                time() > tlim && break
            end
            if objR[] > bestobj + 1e-9
                bestobj = objR[]; bestdm = copy(dest); bestsrc = snames[si]
            end
            stall = improved ? 0 : stall + 1
            (stall >= 2 || time() > tlim) && break
            stp = 0.05 / sqrt(pass) * refv
            for i in 1:n
                if isfinite(A[i]) && A[i] > 0
                    if used[i] >= 0.95 * A[i]
                        pmu[i] += stp
                    else
                        pmu[i] = max(0.0, pmu[i] - stp * (1.0 - used[i] / A[i]))
                    end
                end
            end
        end
    end
    resvars = build_output(bestdm)
    return Dict{String,Any}("method" => "agent_generated", "variables" => resvars, "diagnostics" => Dict{String,Any}("n_starts" => length(starts), "best_start" => bestsrc, "passes" => npasses, "internal_obj" => bestobj))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    orig = lr.original
    model = orig.model
    vnames = orig.variable_names
    sgn = orig.objective_sense == :Min ? -1.0 : 1.0
    allv = all_variables(model)
    nameinfo = Dict{String,NTuple{4,Int}}()
    vinfo = Dict{VariableRef,NTuple{4,Int}}()
    n0 = 0; nP0 = 0; nK0 = 0
    for v in allv
        nm = name(v)
        parts = split(nm, '_')
        info = (0, 0, 0, 0)
        if length(parts) == 4 && (parts[1] == "x" || parts[1] == "z" || parts[1] == "w")
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3]); a3 = tryparse(Int, parts[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a1 >= 0 && a2 >= 0 && a3 >= 0
                tc = parts[1] == "x" ? 1 : (parts[1] == "z" ? 3 : 4)
                info = (tc, a1 + 1, a2 + 1, a3 + 1)
            end
        elseif length(parts) == 3 && parts[1] == "y"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3])
            if a1 !== nothing && a2 !== nothing && a1 >= 0 && a2 >= 0
                info = (2, a1 + 1, a2 + 1, 0)
            end
        end
        vinfo[v] = info
        nameinfo[nm] = info
        if info[1] == 1
            n0 = max(n0, info[2], info[3]); nP0 = max(nP0, info[4])
        elseif info[1] == 2
            n0 = max(n0, info[2], info[3])
        elseif info[1] >= 3
            n0 = max(n0, info[2]); nP0 = max(nP0, info[3]); nK0 = max(nK0, info[4])
        end
    end
    n = max(n0, 1); nP = max(nP0, 1); nK = max(nK0, 1)
    s = zeros(n, nP, nK); D = fill(Inf, n, nP, nK); gz = zeros(n, nP, nK); gw = zeros(n, nP, nK)
    shipc = zeros(n, n, nP); capx = zeros(n, n, nP); A = fill(Inf, n); B = fill(n, n)
    objf = objective_function(model)
    objconst = objf isa GenericAffExpr ? Float64(objf.constant) : 0.0
    objc = Dict{String,Float64}()
    if objf isa GenericAffExpr
        for (v, cf) in objf.terms
            nm = name(v)
            objc[nm] = get(objc, nm, 0.0) + Float64(cf)
            info = get(vinfo, v, (0, 0, 0, 0))
            c2 = sgn * Float64(cf)
            if info[1] == 1 && info[2] != info[3]
                shipc[info[2], info[3], info[4]] -= c2
            elseif info[1] == 3
                gz[info[2], info[3], info[4]] += c2
            elseif info[1] == 4
                gw[info[2], info[3], info[4]] += c2
            end
        end
    end
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        (S <: MOI.LessThan || S <: MOI.EqualTo || S <: MOI.GreaterThan) || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            f = co.func
            st = co.set
            rhs = 0.0
            if st isa MOI.LessThan
                rhs = Float64(st.upper)
            elseif st isa MOI.GreaterThan
                rhs = Float64(st.lower)
            else
                rhs = Float64(st.value)
            end
            rhs -= Float64(f.constant)
            nx = 0; ny = 0; nz = 0; nw = 0
            for (v, cf) in f.terms
                tt = get(vinfo, v, (0, 0, 0, 0))[1]
                if tt == 1
                    nx += 1
                elseif tt == 2
                    ny += 1
                elseif tt == 3
                    nz += 1
                elseif tt == 4
                    nw += 1
                end
            end
            if st isa MOI.EqualTo && nw == 1 && nz == 0 && ny == 0
                wc = 0.0; wi = (0, 0, 0, 0)
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if inf[1] == 4
                        wc = Float64(cf); wi = inf
                    end
                end
                wc == 0.0 && continue
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if inf[1] == 1 && inf[3] == wi[2] && inf[4] == wi[3]
                        s[inf[2], wi[3], wi[4]] = -Float64(cf) / wc
                    end
                end
            elseif st isa MOI.LessThan && nz == 1 && nx == 0 && ny == 0 && nw == 0
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if inf[1] == 3 && cf > 0
                        D[inf[2], inf[3], inf[4]] = min(D[inf[2], inf[3], inf[4]], rhs / Float64(cf))
                    end
                end
            elseif st isa MOI.LessThan && nx > 0 && ny == 0 && nz == 0 && nw == 0
                oi = 0; ok = true
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if oi == 0
                        oi = inf[2]
                    elseif inf[2] != oi
                        ok = false
                    end
                    inf[2] == inf[3] && (ok = false)
                end
                if ok && oi > 0
                    A[oi] = min(A[oi], rhs)
                    for (v, cf) in f.terms
                        inf = get(vinfo, v, (0, 0, 0, 0))
                        capx[inf[2], inf[3], inf[4]] = Float64(cf)
                    end
                end
            elseif st isa MOI.LessThan && ny > 0 && nx == 0 && nz == 0 && nw == 0
                oi = 0; ok = true; mc = 0.0
                for (v, cf) in f.terms
                    inf = get(vinfo, v, (0, 0, 0, 0))
                    if oi == 0
                        oi = inf[2]
                    elseif inf[2] != oi
                        ok = false
                    end
                    mc = max(mc, Float64(cf))
                end
                if ok && oi > 0 && mc > 0
                    B[oi] = min(B[oi], max(0, floor(Int, rhs / mc + 1e-9)))
                end
            end
        end
    end
    W = zeros(n, nP, nK)
    dest = zeros(Int, n, nP)
    cnt = zeros(Int, n, n)
    nlinks = zeros(Int, n)
    used = zeros(n)
    objR = Ref(0.0)
    verj = zeros(Int, n)
    cval = zeros(n, n)
    cex = falses(n, n)
    cvj = fill(-1, n, n)
    cvi = fill(-1, n, n)
    rngs = Ref(UInt64(0x9E3779B97F4A7C15))
    function rnd(m::Int)
        rngs[] = rngs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rngs[] >> 33) % UInt64(m)) + 1
    end
    function contrib(j::Int, p::Int, k::Int, wv::Float64)
        g = gz[j, p, k]
        zv = g > 0 ? max(0.0, min(D[j, p, k], wv)) : 0.0
        return g * zv + gw[j, p, k] * wv
    end
    function dV(j::Int, p::Int, i::Int, sg::Float64)
        acc = 0.0
        for k in 1:nK
            sv = s[i, p, k]
            sv == 0.0 && continue
            wv = W[j, p, k]
            acc += contrib(j, p, k, wv + sg * sv) - contrib(j, p, k, wv)
        end
        return acc
    end
    function move!(i::Int, p::Int, nd::Int)
        od = dest[i, p]
        od == nd && return 0.0
        verj[od] += 1
        verj[nd] += 1
        delta = dV(od, p, i, -1.0)
        for k in 1:nK
            W[od, p, k] -= s[i, p, k]
        end
        delta += dV(nd, p, i, 1.0)
        for k in 1:nK
            W[nd, p, k] += s[i, p, k]
        end
        if od != i
            delta += shipc[i, od, p]
            used[i] -= capx[i, od, p]
            cnt[i, od] -= 1
            cnt[i, od] == 0 && (nlinks[i] -= 1)
        end
        if nd != i
            delta -= shipc[i, nd, p]
            used[i] += capx[i, nd, p]
            cnt[i, nd] += 1
            cnt[i, nd] == 1 && (nlinks[i] += 1)
        end
        dest[i, p] = nd
        objR[] += delta
        return delta
    end
    function reset_home!()
        fill!(cnt, 0); fill!(nlinks, 0); fill!(used, 0.0)
        for j in 1:n
            verj[j] += 1
        end
        for i in 1:n, p in 1:nP
            dest[i, p] = i
            for k in 1:nK
                W[i, p, k] = s[i, p, k]
            end
        end
        acc = 0.0
        for j in 1:n, p in 1:nP, k in 1:nK
            acc += contrib(j, p, k, W[j, p, k])
        end
        objR[] = acc
        return nothing
    end
    function set_state!(dm::Matrix{Int})
        reset_home!()
        for i in 1:n, p in 1:nP
            if dm[i, p] != i
                move!(i, p, dm[i, p])
            end
        end
        return nothing
    end
    function exact_obj()
        acc = 0.0
        for j in 1:n, p in 1:nP, k in 1:nK
            acc += contrib(j, p, k, W[j, p, k])
        end
        for i in 1:n, p in 1:nP
            jd = dest[i, p]
            jd != i && (acc -= shipc[i, jd, p])
        end
        return acc
    end
    function build_output(dm::Matrix{Int})
        Wl = zeros(n, nP, nK)
        lk = falses(n, n)
        for i in 1:n, p in 1:nP
            jd = dm[i, p]
            for k in 1:nK
                Wl[jd, p, k] += s[i, p, k]
            end
            jd != i && (lk[i, jd] = true)
        end
        outv = Dict{String,Float64}()
        for v in allv
            info = vinfo[v]
            val = 0.0
            if info[1] == 1
                val = dm[info[2], info[4]] == info[3] ? 1.0 : 0.0
            elseif info[1] == 2
                val = lk[info[2], info[3]] ? 1.0 : 0.0
            elseif info[1] == 3
                val = gz[info[2], info[3], info[4]] > 0 ? max(0.0, min(D[info[2], info[3], info[4]], Wl[info[2], info[3], info[4]])) : 0.0
            elseif info[1] == 4
                val = Wl[info[2], info[3], info[4]]
            end
            if has_lower_bound(v)
                val = max(val, lower_bound(v))
            end
            if has_upper_bound(v)
                val = min(val, upper_bound(v))
            end
            if is_binary(v)
                val = val >= 0.5 ? 1.0 : 0.0
            elseif is_integer(v)
                val = round(val)
            end
            outv[name(v)] = val
        end
        for nm in vnames
            haskey(outv, nm) || (outv[nm] = 0.0)
        end
        return outv
    end
    function evalobj(vals)
        acc = objconst
        for (nm, cf) in objc
            acc += cf * get(vals, nm, 0.0)
        end
        return acc
    end
    function restore_row!(i::Int, row::Vector{Int})
        for p in 1:nP
            (dest[i, p] != row[p] && dest[i, p] != i) && move!(i, p, i)
        end
        for p in 1:nP
            dest[i, p] != row[p] && move!(i, p, row[p])
        end
        return nothing
    end
    function restore_to!(dm::Matrix{Int})
        for i in 1:n
            diff = false
            for p in 1:nP
                if dest[i, p] != dm[i, p]
                    diff = true
                    break
                end
            end
            diff && restore_row!(i, dm[i, :])
        end
        objR[] = exact_obj()
        return nothing
    end
    function home!(i::Int)
        for p in 1:nP
            dest[i, p] != i && move!(i, p, i)
        end
        return nothing
    end
    function pick_link(i::Int)
        nl = 0
        for jj in 1:n
            cnt[i, jj] > 0 && (nl += 1)
        end
        nl == 0 && return 0
        pk = rnd(nl)
        for jj in 1:n
            if cnt[i, jj] > 0
                pk -= 1
                pk == 0 && return jj
            end
        end
        return 0
    end
    function rand_other(i::Int)
        rj = rnd(n - 1)
        return rj >= i ? rj + 1 : rj
    end
    function knap(gs::Vector{Float64}, ws::Vector{Float64}, cap::Float64)
        ordp = sortperm(gs ./ max.(ws, 1e-9), rev = true)
        remc = cap; bsel = Int[]; bval = 0.0
        for t in ordp
            if ws[t] <= remc + 1e-9
                push!(bsel, t); bval += gs[t]; remc -= ws[t]
            end
        end
        intok = isfinite(cap) && cap > -1e-9 && cap < 1e8
        if intok
            for wq in ws
                if wq < 0 || abs(wq - round(wq)) > 1e-9
                    intok = false
                    break
                end
            end
        end
        if intok
            C = floor(Int, cap + 1e-9)
            m = length(gs)
            if C >= 0 && C * m <= 4000000
                dp = zeros(C + 1)
                take = falses(m, C + 1)
                for q in 1:m
                    wt = round(Int, ws[q]); g = gs[q]
                    wt > C && continue
                    for cc in C:-1:wt
                        vnew = dp[cc - wt + 1] + g
                        if vnew > dp[cc + 1] + 1e-12
                            dp[cc + 1] = vnew
                            take[q, cc + 1] = true
                        end
                    end
                end
                fsel = Int[]
                cc = C
                for q in m:-1:1
                    if take[q, cc + 1]
                        push!(fsel, q)
                        cc -= round(Int, ws[q])
                    end
                end
                if dp[C + 1] > bval + 1e-9
                    bval = dp[C + 1]; bsel = fsel
                end
            end
        end
        return bsel, bval
    end
    function pack_j(i::Int, j::Int, cap::Float64, thr::Float64)
        cs = Int[]; gs = Float64[]; ws = Float64[]
        sumg = 0.0; sumw = 0.0
        for p in 1:nP
            dest[i, p] == i || continue
            wq = capx[i, j, p]
            wq <= cap + 1e-9 || continue
            g = dV(j, p, i, 1.0) + dV(i, p, i, -1.0) - shipc[i, j, p]
            g > 1e-9 || continue
            push!(cs, p); push!(gs, g); push!(ws, wq)
            sumg += g; sumw += wq
        end
        if isempty(cs) || sumg <= thr + 1e-9
            return Int[], 0.0
        end
        if sumw <= cap + 1e-9
            return cs, sumg
        end
        idx, bval = knap(gs, ws, cap)
        return [cs[t] for t in idx], bval
    end
    function gainv(i::Int, j::Int, p::Int)
        jc = dest[i, p]
        acc = 0.0
        for k in 1:nK
            sv = s[i, p, k]
            sv == 0.0 && continue
            wj = W[j, p, k]; wi = W[i, p, k]
            if jc != i
                wi += sv
                jc == j && (wj -= sv)
            end
            acc += contrib(j, p, k, wj + sv) - contrib(j, p, k, wj) + contrib(i, p, k, wi - sv) - contrib(i, p, k, wi)
        end
        return acc - shipc[i, j, p]
    end
    function packv(i::Int, j::Int, cap::Float64, thr::Float64)
        gs = Float64[]; ws = Float64[]
        sumg = 0.0; sumw = 0.0
        for p in 1:nP
            wq = capx[i, j, p]
            wq <= cap + 1e-9 || continue
            g = gainv(i, j, p)
            g > 1e-9 || continue
            push!(gs, g); push!(ws, wq)
            sumg += g; sumw += wq
        end
        isempty(gs) && return 0.0, true
        sumg <= thr + 1e-9 && return sumg, false
        sumw <= cap + 1e-9 && return sumg, true
        idx, bval = knap(gs, ws, cap)
        return bval, true
    end
    function best_resp!(i::Int)
        B[i] > 0 || return false
        oldobj = objR[]
        old = dest[i, :]
        home!(i)
        base = objR[]
        for l in 1:B[i]
            capr = A[i] - used[i]
            bestval = (l == 1 && B[i] == 1) ? max(oldobj - base, 1e-9) : 1e-9
            bestj = 0; bestsel = Int[]
            for j in 1:n
                (j == i || cnt[i, j] > 0) && continue
                sel, val = pack_j(i, j, capr, bestval)
                if val > bestval + 1e-12 && !isempty(sel)
                    bestval = val; bestj = j; bestsel = sel
                end
            end
            bestj == 0 && break
            for p in bestsel
                move!(i, p, bestj)
            end
        end
        if objR[] > oldobj + 1e-9
            return true
        end
        restore_row!(i, old)
        objR[] = oldobj
        return false
    end
    function best_resp1!(i::Int)
        B[i] > 0 || return false
        cur = 0.0
        for p in 1:nP
            jd = dest[i, p]
            jd != i && (cur += gainv(i, jd, p))
        end
        bestval = max(cur, 0.0) + 1e-9
        bestj = 0
        vi = verj[i]
        for j in 1:n
            j == i && continue
            if cvj[i, j] == verj[j] && cvi[i, j] == vi
                cv = cval[i, j]
                cv <= bestval + 1e-12 && continue
                if cex[i, j]
                    bestval = cv; bestj = j
                    continue
                end
            end
            val, ex = packv(i, j, A[i], bestval)
            cval[i, j] = val; cex[i, j] = ex; cvj[i, j] = verj[j]; cvi[i, j] = vi
            if ex && val > bestval + 1e-12
                bestval = val; bestj = j
            end
        end
        if bestj == 0
            if cur < -1e-9
                oldobj = objR[]
                old = dest[i, :]
                home!(i)
                objR[] > oldobj + 1e-9 && return true
                restore_row!(i, old)
                objR[] = oldobj
            end
            return false
        end
        oldobj = objR[]
        old = dest[i, :]
        home!(i)
        sel, _ = pack_j(i, bestj, A[i] - used[i], -1.0)
        for p in sel
            move!(i, p, bestj)
        end
        if objR[] > oldobj + 1e-9
            return true
        end
        restore_row!(i, old)
        objR[] = oldobj
        return false
    end
    function descent!(tabu::Vector{Bool}, dl::Float64, off::Int)
        anytabu = any(tabu)
        for pass in 1:200
            imp = false
            for t in 0:(n - 1)
                i = mod(off + t, n) + 1
                (pass == 1 && tabu[i]) && continue
                r = B[i] == 1 ? best_resp1!(i) : best_resp!(i)
                r && (imp = true)
                time() > dl && return false
            end
            if !imp && (pass > 1 || !anytabu)
                return true
            end
        end
        return true
    end
    fsol = Dict{String,Float64}()
    for (kk, vq) in feasible_solution
        fsol[string(kk)] = vq isa Number ? Float64(vq) : 0.0
    end
    deadline = t0 + max(0.05, 0.9 * budget - 0.3)
    dm0 = zeros(Int, n, nP)
    for i in 1:n, p in 1:nP
        dm0[i, p] = i
    end
    for (nm, vq) in fsol
        inf = get(nameinfo, nm, (0, 0, 0, 0))
        if inf[1] == 1 && inf[2] != inf[3] && vq > 0.5
            dm0[inf[2], inf[4]] = inf[3]
        end
    end
    set_state!(dm0)
    startobj = objR[]
    if n >= 2
        descent!(fill(false, n), deadline, 0)
    end
    objR[] = exact_obj()
    bestobj = objR[]; bestdm = copy(dest)
    descobj = bestobj
    lossum = 0.0; nloss = 0; iter = 0; nacc = 0; since = 0; nbest = 0
    saved = copy(dest)
    span = max(deadline - t0, 1e-6)
    while n >= 2 && time() < deadline
        iter += 1
        copyto!(saved, dest)
        savedobj = objR[]
        tabu = fill(false, n)
        kt = rnd(100)
        ok = false
        if kt <= 40
            i = rnd(n)
            if B[i] > 0
                jcur = 0
                for jj in 1:n
                    cnt[i, jj] > 0 && (jcur = jj)
                end
                jn = rand_other(i)
                if jn != jcur
                    home!(i)
                    sel, _ = pack_j(i, jn, A[i] - used[i], -1.0)
                    for p in sel
                        move!(i, p, jn)
                    end
                    tabu[i] = true; ok = true
                    if rnd(2) == 1
                        cands = Int[]
                        for ii in 1:n
                            (ii != i && cnt[ii, jn] > 0) && push!(cands, ii)
                        end
                        (B[jn] > 0 && nlinks[jn] > 0) && push!(cands, jn)
                        if !isempty(cands)
                            i2 = cands[rnd(length(cands))]
                            home!(i2); tabu[i2] = true
                        end
                    end
                end
            end
        elseif kt <= 60
            j = rnd(n)
            for ii in 1:n
                if ii != j && cnt[ii, j] > 0
                    home!(ii); tabu[ii] = true; ok = true
                end
            end
        elseif kt <= 80
            i1 = rnd(n); i2 = rnd(n)
            if i1 != i2 && nlinks[i1] > 0 && nlinks[i2] > 0
                j1 = pick_link(i1); j2 = pick_link(i2)
                if j1 > 0 && j2 > 0 && j1 != j2 && j2 != i1 && j1 != i2
                    home!(i1); home!(i2)
                    sel1, _ = pack_j(i1, j2, A[i1] - used[i1], -1.0)
                    for p in sel1
                        move!(i1, p, j2)
                    end
                    sel2, _ = pack_j(i2, j1, A[i2] - used[i2], -1.0)
                    for p in sel2
                        move!(i2, p, j1)
                    end
                    tabu[i1] = true; tabu[i2] = true; ok = true
                end
            end
        else
            kk = 1 + rnd(3)
            for q in 1:kk
                ii = rnd(n)
                if nlinks[ii] > 0
                    home!(ii); tabu[ii] = true; ok = true
                end
            end
        end
        if !ok
            restore_to!(saved)
            continue
        end
        off = rnd(n) - 1
        descent!(tabu, deadline, off)
        objR[] = exact_obj()
        newobj = objR[]
        if newobj > bestobj + 1e-9
            bestobj = newobj; copyto!(bestdm, dest); since = 0; nbest += 1
        else
            since += 1
        end
        frac = (time() - t0) / span
        Tcur = nloss > 0 ? 0.3 * (lossum / nloss) * max(0.0, 1.0 - frac / 0.9) : 0.0
        if newobj >= savedobj - 1e-9
            nacc += 1
        else
            lossum += savedobj - newobj; nloss += 1
            if savedobj - newobj <= Tcur
                nacc += 1
            else
                restore_to!(saved)
            end
        end
        if since > 0 && since % 150 == 0 && objR[] < bestobj - 1e-9
            restore_to!(bestdm)
        end
    end
    resvars = build_output(bestdm)
    newobj = evalobj(resvars)
    baseobj = evalobj(fsol)
    diag = Dict{String,Any}("iterations" => iter, "accepted" => nacc, "new_bests" => nbest, "start_internal" => startobj, "after_descent" => descobj, "best_internal" => bestobj)
    if sgn * newobj > sgn * baseobj + 1e-7
        diag["improved"] = true
        return Dict{String,Any}("method" => "agent_generated", "variables" => resvars, "diagnostics" => diag)
    end
    diag["improved"] = false
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsol, "diagnostics" => diag)
end