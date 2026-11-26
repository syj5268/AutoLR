function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    m = lr.original.model
    function parse_formulation()
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        vars = all_variables(m)
        kind = Dict{VariableRef,Tuple{Int,Int}}()
        lotid = Dict{Int,Int}()
        ynames = String[]
        yub = Int[]
        for v in vars
            nm = name(v)
            startswith(nm, "y_") || continue
            parts = split(nm, '_')
            length(parts) == 2 || continue
            jj = tryparse(Int, parts[2])
            jj === nothing && continue
            haskey(lotid, jj) && continue
            push!(ynames, nm)
            lotid[jj] = length(ynames)
            kind[v] = (3, length(ynames))
            push!(yub, has_upper_bound(v) ? max(0, floor(Int, upper_bound(v) + 1e-9)) : 1000000000)
        end
        nL = length(ynames)
        ordid = Dict{Int,Int}()
        ekey = Dict{Tuple{Int,Int},Int}()
        eo = Int[]; el = Int[]; xnames = String[]; xub = Float64[]
        nO = 0
        for v in vars
            nm = name(v)
            startswith(nm, "x_") || continue
            parts = split(nm, '_')
            length(parts) == 3 || continue
            ii = tryparse(Int, parts[2]); jj = tryparse(Int, parts[3])
            (ii === nothing || jj === nothing) && continue
            haskey(lotid, jj) || continue
            if !haskey(ordid, ii)
                nO += 1
                ordid[ii] = nO
            end
            push!(eo, ordid[ii]); push!(el, lotid[jj]); push!(xnames, nm)
            push!(xub, has_upper_bound(v) ? upper_bound(v) : Inf)
            ekey[(ii, jj)] = length(eo)
            kind[v] = (1, length(eo))
        end
        nE = length(eo)
        znames = fill("", nE)
        zub = fill(Inf, nE)
        for v in vars
            nm = name(v)
            startswith(nm, "z_") || continue
            parts = split(nm, '_')
            length(parts) == 3 || continue
            ii = tryparse(Int, parts[2]); jj = tryparse(Int, parts[3])
            (ii === nothing || jj === nothing) && continue
            e = get(ekey, (ii, jj), 0)
            e == 0 && continue
            znames[e] = nm
            kind[v] = (2, e)
            has_upper_bound(v) && (zub[e] = floor(upper_bound(v) + 1e-9))
        end
        a = zeros(nE); qT = zeros(nL)
        obj = objective_function(m)
        for (v, cf) in obj.terms
            k = get(kind, v, (0, 0))
            if k[1] == 1
                a[k[2]] += sgn * cf
            elseif k[1] == 3
                qT[k[2]] += sgn * cf
            end
        end
        ocnt = zeros(Int, nO)
        for e in 1:nE
            ocnt[eo[e]] += 1
        end
        wTo = fill(Inf, nO); wmin = zeros(nE); wmax = fill(Inf, nE); cap = zeros(nL)
        P = 0
        for (F, S) in list_of_constraint_types(m)
            F <: GenericAffExpr || continue
            (S <: MOI.LessThan || S <: MOI.GreaterThan || S <: MOI.EqualTo) || continue
            for cref in all_constraints(m, F, S)
                co = constraint_object(cref)
                f = co.func
                st = co.set
                sg = 1.0
                rhs = 0.0
                iseq = false
                if st isa MOI.LessThan
                    rhs = st.upper - f.constant
                elseif st isa MOI.GreaterThan
                    sg = -1.0
                    rhs = -(st.lower - f.constant)
                else
                    iseq = true
                    rhs = st.value - f.constant
                end
                nx = 0; nz = 0; ny = 0; nother = 0
                xe = 0; ze = 0; yl = 0
                xc = 0.0; zcf = 0.0; ycf = 0.0
                ord = 0; sameord = true; lot = 0; samelot = true; allone = true
                for (v, cf) in f.terms
                    cf == 0.0 && continue
                    k = get(kind, v, (0, 0))
                    c = sg * cf
                    if k[1] == 1
                        nx += 1; xe = k[2]; xc = c
                        o = eo[xe]; l = el[xe]
                        if ord == 0
                            ord = o
                        elseif ord != o
                            sameord = false
                        end
                        if lot == 0
                            lot = l
                        elseif lot != l
                            samelot = false
                        end
                        abs(c - 1.0) > 1e-9 && (allone = false)
                    elseif k[1] == 2
                        nz += 1; ze = k[2]; zcf = c
                    elseif k[1] == 3
                        ny += 1; yl = k[2]; ycf = c
                    else
                        nother += 1
                    end
                end
                nother > 0 && continue
                if iseq
                    if nx == 0 && nz == 0 && ny >= 1
                        P = round(Int, rhs)
                    end
                elseif nx == 1 && nz == 1 && ny == 0 && xe == ze
                    if zcf > 0 && xc < 0
                        wmin[xe] = max(wmin[xe], zcf / (-xc))
                    elseif zcf < 0 && xc > 0
                        wmax[xe] = min(wmax[xe], -zcf / xc)
                    end
                elseif nx >= 1 && ny == 1 && nz == 0 && samelot && yl == lot && ycf < 0 && allone
                    cap[yl] = -ycf
                elseif nx >= 1 && ny == 0 && nz == 0 && sameord && allone
                    if nx == ocnt[ord]
                        wTo[ord] = min(wTo[ord], rhs)
                    end
                    if nx == 1
                        xub[xe] = min(xub[xe], rhs)
                    end
                end
            end
        end
        for e in 1:nE
            if isfinite(zub[e]) && isfinite(wmax[e])
                xub[e] = min(xub[e], zub[e] * wmax[e])
            end
            if !isfinite(xub[e])
                xub[e] = wTo[eo[e]]
            end
        end
        return (nE=nE, nO=nO, nL=nL, eo=eo, el=el, a=a, qT=qT, wmin=wmin, wmax=wmax, xub=xub, wTo=wTo, cap=cap, P=P, yub=yub, xnames=xnames, znames=znames, ynames=ynames)
    end
    D = parse_formulation()
    nE = D.nE; nO = D.nO; nL = D.nL
    eo = D.eo; el = D.el; a = D.a; qT = D.qT
    wmin = D.wmin; wmax = D.wmax; xub = D.xub; wTo = D.wTo; cap = D.cap
    P = D.P; yub = D.yub
    function ffloor(e::Int, v0::Float64)
        v = min(v0, xub[e])
        (v <= 1e-12 || v < wmin[e] - 1e-12) && return 0.0
        wx = wmax[e]
        isfinite(wx) || return v
        k = max(ceil(v / wx - 1e-12), 1.0)
        k * wmin[e] <= v + 1e-12 && return v
        return (k - 1.0) * wx
    end
    function zval(e::Int, v::Float64)
        v <= 1e-9 && return 0.0
        wx = wmax[e]
        isfinite(wx) || return 0.0
        k = max(ceil(v / wx - 1e-12), 1.0)
        if k * wmin[e] > v + 1e-9 && k > 1.0
            k -= 1.0
        end
        return k
    end
    ledges = [Int[] for _ in 1:nL]
    oedges = [Int[] for _ in 1:nO]
    for e in 1:nE
        push!(ledges[el[e]], e); push!(oedges[eo[e]], e)
    end
    lsorted = [sort(ledges[l], by = e -> a[e]) for l in 1:nL]
    osorted = [sort(oedges[o], by = e -> a[e]) for o in 1:nO]
    capE = [min(xub[e], wTo[eo[e]]) for e in 1:nE]
    gorder = Int[]
    for e in sortperm(a)
        if a[e] < 0 && ffloor(e, capE[e]) > 1e-9
            push!(gorder, e)
        end
    end
    function objval(x::Vector{Float64}, yv::Vector{Int})
        s = 0.0
        for e in 1:nE
            s += a[e] * x[e]
        end
        for l in 1:nL
            s += qT[l] * yv[l]
        end
        return s
    end
    function final_fix!(x::Vector{Float64}, yv::Vector{Int})
        for e in 1:nE
            v = ffloor(e, x[e])
            x[e] = v < 1e-9 ? 0.0 : v
        end
        lo = zeros(nO); ll = zeros(nL)
        for e in 1:nE
            lo[eo[e]] += x[e]; ll[el[e]] += x[e]
        end
        for l in 1:nL
            ex = ll[l] - cap[l] * yv[l]
            ex <= 1e-9 && continue
            Ls = lsorted[l]
            for idx in length(Ls):-1:1
                ex <= 1e-9 && break
                e = Ls[idx]
                x[e] <= 0.0 && continue
                nv = ffloor(e, max(x[e] - ex, 0.0)); nv < 1e-9 && (nv = 0.0)
                d = x[e] - nv; x[e] = nv; ex -= d; lo[eo[e]] -= d
            end
        end
        for o in 1:nO
            ex = lo[o] - wTo[o]
            ex <= 1e-9 && continue
            Os = osorted[o]
            for idx in length(Os):-1:1
                ex <= 1e-9 && break
                e = Os[idx]
                x[e] <= 0.0 && continue
                nv = ffloor(e, max(x[e] - ex, 0.0)); nv < 1e-9 && (nv = 0.0)
                d = x[e] - nv; x[e] = nv; ex -= d
            end
        end
        return x
    end
    function make_output(x::Vector{Float64}, yv::Vector{Int}, diag::Dict{String,Any})
        vals = Dict{String,Float64}()
        for nm in lr.original.variable_names
            vals[nm] = 0.0
        end
        for e in 1:nE
            vals[D.xnames[e]] = x[e]
            D.znames[e] != "" && (vals[D.znames[e]] = zval(e, x[e]))
        end
        for l in 1:nL
            vals[D.ynames[l]] = Float64(yv[l])
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
    end
    function build_primal(yv::Vector{Int}, xl)
        x = zeros(nE)
        remO = copy(wTo)
        remL = [cap[l] * yv[l] for l in 1:nL]
        if xl !== nothing
            cand = Int[]
            for e in 1:nE
                (xl[e] > 1e-9 && a[e] < 0) && push!(cand, e)
            end
            sort!(cand, by = e -> a[e])
            for e in cand
                o = eo[e]; l = el[e]
                tv = min(xl[e], remO[o], remL[l])
                tv <= 1e-9 && continue
                v = ffloor(e, tv)
                if v > 1e-9
                    x[e] = v; remO[o] -= v; remL[l] -= v
                end
            end
        end
        for e in gorder
            o = eo[e]; l = el[e]
            av = min(remO[o], remL[l])
            av <= 1e-9 && continue
            nv = ffloor(e, x[e] + av)
            if nv > x[e] + 1e-9
                d = nv - x[e]; x[e] = nv; remO[o] -= d; remL[l] -= d
            end
        end
        return x
    end
    ybase = zeros(Int, nL)
    remP = P
    for l in sortperm(qT)
        remP <= 0 && break
        k = min(remP, yub[l])
        ybase[l] = k
        remP -= k
    end
    bestx = build_primal(ybase, nothing)
    besty = copy(ybase)
    bestobj = objval(bestx, besty)
    lam = zeros(nO); r = zeros(nE)
    sortedL = [Int[] for _ in 1:nL]
    mlist = [Float64[] for _ in 1:nL]
    ylr = zeros(Int, nL); xlr = zeros(nE); loadO = zeros(nO)
    function solve_lr!()
        for e in 1:nE
            r[e] = a[e] + lam[eo[e]]
        end
        for l in 1:nL
            se = sortedL[l]; empty!(se)
            for e in ledges[l]
                if r[e] < -1e-12 && capE[e] > 1e-9
                    push!(se, e)
                end
            end
            sort!(se, by = e -> r[e])
            ml = mlist[l]; empty!(ml)
            cl = cap[l]
            kmax = min(P, yub[l])
            if cl > 1e-9 && !isempty(se)
                idx = 1; remc = capE[se[1]]
                while idx <= length(se) && length(ml) < kmax
                    room = cl; val = qT[l]
                    while room > 1e-12 && idx <= length(se)
                        amt = min(room, remc)
                        val += r[se[idx]] * amt
                        room -= amt; remc -= amt
                        if remc <= 1e-12
                            idx += 1
                            if idx <= length(se)
                                remc = capE[se[idx]]
                            end
                        end
                    end
                    push!(ml, val)
                end
            end
        end
        fill!(ylr, 0)
        lb = 0.0
        for _ in 1:P
            bl = 0; bv = Inf
            for l in 1:nL
                ylr[l] >= yub[l] && continue
                v = ylr[l] < length(mlist[l]) ? mlist[l][ylr[l] + 1] : qT[l]
                if v < bv
                    bv = v; bl = l
                end
            end
            bl == 0 && break
            ylr[bl] += 1; lb += bv
        end
        fill!(xlr, 0.0); fill!(loadO, 0.0)
        for l in 1:nL
            room = cap[l] * ylr[l]
            for e in sortedL[l]
                room <= 1e-12 && break
                amt = min(room, capE[e])
                xlr[e] = amt; loadO[eo[e]] += amt; room -= amt
            end
        end
        for o in 1:nO
            isfinite(wTo[o]) && (lb -= lam[o] * wTo[o])
        end
        return lb
    end
    lag_end = t0 + 0.25 * budget
    bestLB = -Inf; theta = 2.0; noimp = 0; iters = 0; nprim = 0
    while time() < lag_end && P > 0 && nE > 0
        iters += 1
        lb = solve_lr!()
        if !isfinite(bestLB) || lb > bestLB + 1e-7 * max(1.0, abs(bestLB))
            bestLB = lb; noimp = 0
        else
            noimp += 1
        end
        norm2 = 0.0
        for o in 1:nO
            isfinite(wTo[o]) || continue
            g = loadO[o] - wTo[o]
            if lam[o] > 0 || g > 0
                norm2 += g * g
            end
        end
        if iters <= 2 || iters % 5 == 0 || norm2 < 1e-12
            xp = build_primal(ylr, xlr)
            ob = objval(xp, ylr)
            nprim += 1
            if ob < bestobj - 1e-9
                bestobj = ob; bestx = xp; besty = copy(ylr)
            end
        end
        norm2 < 1e-12 && break
        gap = max(bestobj - lb, 1e-6 * max(1.0, abs(bestobj)))
        stp = theta * gap / norm2
        for o in 1:nO
            isfinite(wTo[o]) || continue
            lam[o] = max(0.0, lam[o] + stp * (loadO[o] - wTo[o]))
        end
        if noimp >= 30
            theta *= 0.5; noimp = 0
        end
        theta < 1e-4 && break
    end
    final_fix!(bestx, besty)
    diag = Dict{String,Any}("lag_iters" => iters, "primals" => nprim, "obj_wo_const" => objval(bestx, besty))
    return make_output(bestx, besty, diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    deadline = t0 + 0.9 * budget - 0.3
    m = lr.original.model
    function fallback()
        vals = Dict{String,Float64}()
        for (k, v) in feasible_solution
            vals[String(k)] = Float64(v)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("improved" => false))
    end
    function parse_formulation()
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        vars = all_variables(m)
        kind = Dict{VariableRef,Tuple{Int,Int}}()
        lotid = Dict{Int,Int}()
        ynames = String[]
        yub = Int[]
        for v in vars
            nm = name(v)
            startswith(nm, "y_") || continue
            parts = split(nm, '_')
            length(parts) == 2 || continue
            jj = tryparse(Int, parts[2])
            jj === nothing && continue
            haskey(lotid, jj) && continue
            push!(ynames, nm)
            lotid[jj] = length(ynames)
            kind[v] = (3, length(ynames))
            push!(yub, has_upper_bound(v) ? max(0, floor(Int, upper_bound(v) + 1e-9)) : 1000000000)
        end
        nL = length(ynames)
        ordid = Dict{Int,Int}()
        ekey = Dict{Tuple{Int,Int},Int}()
        eo = Int[]; el = Int[]; xnames = String[]; xub = Float64[]
        nO = 0
        for v in vars
            nm = name(v)
            startswith(nm, "x_") || continue
            parts = split(nm, '_')
            length(parts) == 3 || continue
            ii = tryparse(Int, parts[2]); jj = tryparse(Int, parts[3])
            (ii === nothing || jj === nothing) && continue
            haskey(lotid, jj) || continue
            if !haskey(ordid, ii)
                nO += 1
                ordid[ii] = nO
            end
            push!(eo, ordid[ii]); push!(el, lotid[jj]); push!(xnames, nm)
            push!(xub, has_upper_bound(v) ? upper_bound(v) : Inf)
            ekey[(ii, jj)] = length(eo)
            kind[v] = (1, length(eo))
        end
        nE = length(eo)
        znames = fill("", nE)
        zub = fill(Inf, nE)
        for v in vars
            nm = name(v)
            startswith(nm, "z_") || continue
            parts = split(nm, '_')
            length(parts) == 3 || continue
            ii = tryparse(Int, parts[2]); jj = tryparse(Int, parts[3])
            (ii === nothing || jj === nothing) && continue
            e = get(ekey, (ii, jj), 0)
            e == 0 && continue
            znames[e] = nm
            kind[v] = (2, e)
            has_upper_bound(v) && (zub[e] = floor(upper_bound(v) + 1e-9))
        end
        a = zeros(nE); qT = zeros(nL)
        obj = objective_function(m)
        for (v, cf) in obj.terms
            k = get(kind, v, (0, 0))
            if k[1] == 1
                a[k[2]] += sgn * cf
            elseif k[1] == 3
                qT[k[2]] += sgn * cf
            end
        end
        ocnt = zeros(Int, nO)
        for e in 1:nE
            ocnt[eo[e]] += 1
        end
        wTo = fill(Inf, nO); wmin = zeros(nE); wmax = fill(Inf, nE); cap = zeros(nL)
        P = 0
        for (F, S) in list_of_constraint_types(m)
            F <: GenericAffExpr || continue
            (S <: MOI.LessThan || S <: MOI.GreaterThan || S <: MOI.EqualTo) || continue
            for cref in all_constraints(m, F, S)
                co = constraint_object(cref)
                f = co.func
                st = co.set
                sg = 1.0
                rhs = 0.0
                iseq = false
                if st isa MOI.LessThan
                    rhs = st.upper - f.constant
                elseif st isa MOI.GreaterThan
                    sg = -1.0
                    rhs = -(st.lower - f.constant)
                else
                    iseq = true
                    rhs = st.value - f.constant
                end
                nx = 0; nz = 0; ny = 0; nother = 0
                xe = 0; ze = 0; yl = 0
                xc = 0.0; zcf = 0.0; ycf = 0.0
                ord = 0; sameord = true; lot = 0; samelot = true; allone = true
                for (v, cf) in f.terms
                    cf == 0.0 && continue
                    k = get(kind, v, (0, 0))
                    c = sg * cf
                    if k[1] == 1
                        nx += 1; xe = k[2]; xc = c
                        o = eo[xe]; l = el[xe]
                        if ord == 0
                            ord = o
                        elseif ord != o
                            sameord = false
                        end
                        if lot == 0
                            lot = l
                        elseif lot != l
                            samelot = false
                        end
                        abs(c - 1.0) > 1e-9 && (allone = false)
                    elseif k[1] == 2
                        nz += 1; ze = k[2]; zcf = c
                    elseif k[1] == 3
                        ny += 1; yl = k[2]; ycf = c
                    else
                        nother += 1
                    end
                end
                nother > 0 && continue
                if iseq
                    if nx == 0 && nz == 0 && ny >= 1
                        P = round(Int, rhs)
                    end
                elseif nx == 1 && nz == 1 && ny == 0 && xe == ze
                    if zcf > 0 && xc < 0
                        wmin[xe] = max(wmin[xe], zcf / (-xc))
                    elseif zcf < 0 && xc > 0
                        wmax[xe] = min(wmax[xe], -zcf / xc)
                    end
                elseif nx >= 1 && ny == 1 && nz == 0 && samelot && yl == lot && ycf < 0 && allone
                    cap[yl] = -ycf
                elseif nx >= 1 && ny == 0 && nz == 0 && sameord && allone
                    if nx == ocnt[ord]
                        wTo[ord] = min(wTo[ord], rhs)
                    end
                    if nx == 1
                        xub[xe] = min(xub[xe], rhs)
                    end
                end
            end
        end
        for e in 1:nE
            if isfinite(zub[e]) && isfinite(wmax[e])
                xub[e] = min(xub[e], zub[e] * wmax[e])
            end
            if !isfinite(xub[e])
                xub[e] = wTo[eo[e]]
            end
        end
        return (nE=nE, nO=nO, nL=nL, eo=eo, el=el, a=a, qT=qT, wmin=wmin, wmax=wmax, xub=xub, wTo=wTo, cap=cap, P=P, yub=yub, xnames=xnames, znames=znames, ynames=ynames)
    end
    D = parse_formulation()
    nE = D.nE; nO = D.nO; nL = D.nL
    eo = D.eo; el = D.el; a = D.a; qT = D.qT
    wmin = D.wmin; wmax = D.wmax; xub = D.xub; wTo = D.wTo; cap = D.cap
    P = D.P; yub = D.yub
    (nE == 0 || time() > deadline) && return fallback()
    function ffloor(e::Int, v0::Float64)
        v = min(v0, xub[e])
        (v <= 1e-12 || v < wmin[e] - 1e-12) && return 0.0
        wx = wmax[e]
        isfinite(wx) || return v
        k = max(ceil(v / wx - 1e-12), 1.0)
        k * wmin[e] <= v + 1e-12 && return v
        return (k - 1.0) * wx
    end
    function fceil(e::Int, v::Float64)
        v <= 1e-12 && return 0.0
        wx = wmax[e]
        isfinite(wx) || return max(v, wmin[e])
        k = max(ceil(v / wx - 1e-12), 1.0)
        k * wmin[e] <= v + 1e-12 && return v
        return k * wmin[e]
    end
    function zval(e::Int, v::Float64)
        v <= 1e-9 && return 0.0
        wx = wmax[e]
        isfinite(wx) || return 0.0
        k = max(ceil(v / wx - 1e-12), 1.0)
        if k * wmin[e] > v + 1e-9 && k > 1.0
            k -= 1.0
        end
        return k
    end
    ledges = [Int[] for _ in 1:nL]
    oedges = [Int[] for _ in 1:nO]
    for e in 1:nE
        push!(ledges[el[e]], e); push!(oedges[eo[e]], e)
    end
    lsorted = [sort(ledges[l], by = e -> a[e]) for l in 1:nL]
    osorted = [sort(oedges[o], by = e -> a[e]) for o in 1:nO]
    bestA = [isempty(oedges[o]) ? 0.0 : minimum(a[e] for e in oedges[o]) for o in 1:nO]
    gorder = Int[]
    for e in sortperm(a)
        a[e] < 0 && push!(gorder, e)
    end
    function objval(x::Vector{Float64}, yv::Vector{Int})
        s = 0.0
        for e in 1:nE
            s += a[e] * x[e]
        end
        for l in 1:nL
            s += qT[l] * yv[l]
        end
        return s
    end
    function final_fix!(x::Vector{Float64}, yv::Vector{Int})
        for e in 1:nE
            v = ffloor(e, x[e])
            x[e] = v < 1e-9 ? 0.0 : v
        end
        lo = zeros(nO); ll = zeros(nL)
        for e in 1:nE
            lo[eo[e]] += x[e]; ll[el[e]] += x[e]
        end
        for l in 1:nL
            ex = ll[l] - cap[l] * yv[l]
            ex <= 1e-9 && continue
            Ls = lsorted[l]
            for idx in length(Ls):-1:1
                ex <= 1e-9 && break
                e = Ls[idx]
                x[e] <= 0.0 && continue
                nv = ffloor(e, max(x[e] - ex, 0.0)); nv < 1e-9 && (nv = 0.0)
                d = x[e] - nv; x[e] = nv; ex -= d; lo[eo[e]] -= d
            end
        end
        for o in 1:nO
            ex = lo[o] - wTo[o]
            ex <= 1e-9 && continue
            Os = osorted[o]
            for idx in length(Os):-1:1
                ex <= 1e-9 && break
                e = Os[idx]
                x[e] <= 0.0 && continue
                nv = ffloor(e, max(x[e] - ex, 0.0)); nv < 1e-9 && (nv = 0.0)
                d = x[e] - nv; x[e] = nv; ex -= d
            end
        end
        return x
    end
    function make_output(x::Vector{Float64}, yv::Vector{Int}, diag::Dict{String,Any})
        vals = Dict{String,Float64}()
        for nm in lr.original.variable_names
            vals[nm] = Float64(get(feasible_solution, nm, 0.0))
        end
        for e in 1:nE
            vals[D.xnames[e]] = x[e]
            D.znames[e] != "" && (vals[D.znames[e]] = zval(e, x[e]))
        end
        for l in 1:nL
            vals[D.ynames[l]] = Float64(yv[l])
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
    end
    x = zeros(nE); y = zeros(Int, nL)
    fsobj = 0.0
    for e in 1:nE
        v = Float64(get(feasible_solution, D.xnames[e], 0.0))
        fsobj += a[e] * v
        nv = ffloor(e, max(v, 0.0))
        x[e] = nv < 1e-9 ? 0.0 : nv
    end
    for l in 1:nL
        y[l] = round(Int, Float64(get(feasible_solution, D.ynames[l], 0.0)))
        fsobj += qT[l] * y[l]
    end
    sum(y) == P || return fallback()
    loadO = zeros(nO); loadL = zeros(nL)
    function recompute_loads!()
        fill!(loadO, 0.0); fill!(loadL, 0.0)
        for e in 1:nE
            loadO[eo[e]] += x[e]; loadL[el[e]] += x[e]
        end
    end
    recompute_loads!()
    for l in 1:nL
        loadL[l] > cap[l] * y[l] + 1e-6 && return fallback()
    end
    for o in 1:nO
        loadO[o] > wTo[o] + 1e-6 && return fallback()
    end
    chE = Int[]; chV = Float64[]
    function setx!(e::Int, v::Float64)
        push!(chE, e); push!(chV, x[e])
        d = v - x[e]
        x[e] = v
        loadO[eo[e]] += d; loadL[el[e]] += d
        return a[e] * d
    end
    function revert!()
        for k in length(chE):-1:1
            e = chE[k]; d = chV[k] - x[e]
            x[e] = chV[k]; loadO[eo[e]] += d; loadL[el[e]] += d
        end
        empty!(chE); empty!(chV)
        return nothing
    end
    function commit!()
        empty!(chE); empty!(chV)
        return nothing
    end
    function snapd(s::Int, t::Int, dmax::Float64)
        d = dmax
        for _ in 1:10
            d <= 1e-9 && return 0.0
            nt = ffloor(t, x[t] + d)
            d1 = nt - x[t]
            d1 <= 1e-9 && return 0.0
            s == 0 && return d1
            target = x[s] - d1
            target <= 1e-9 && return d1
            ns = fceil(s, target)
            ns <= target + 1e-12 && return d1
            d = x[s] - ns
        end
        return 0.0
    end
    function apply_transfer!(s::Int, t::Int, d::Float64)
        nt = ffloor(t, x[t] + d)
        d1 = nt - x[t]
        dl = setx!(t, nt)
        if s > 0
            ns = x[s] - d1
            ns < 1e-9 && (ns = 0.0)
            dl += setx!(s, ns)
        end
        return dl
    end
    function pull_into!(t::Int)
        B = el[t]
        free = cap[B] * y[B] - loadL[B]
        free <= 1e-9 && return 0.0
        i = eo[t]
        dl = 0.0
        ro = wTo[i] - loadO[i]
        if ro > 1e-9
            d0 = snapd(0, t, min(ro, free, xub[t] - x[t]))
            d0 > 1e-9 && (dl += apply_transfer!(0, t, d0))
        end
        Ei = osorted[i]
        for idx in length(Ei):-1:1
            s = Ei[idx]
            a[s] <= a[t] + 1e-12 && break
            x[s] <= 1e-9 && continue
            fr = cap[B] * y[B] - loadL[B]
            fr <= 1e-9 && break
            room = xub[t] - x[t]
            room <= 1e-9 && break
            d1 = snapd(s, t, min(x[s], fr, room))
            d1 > 1e-9 && (dl += apply_transfer!(s, t, d1))
        end
        return dl
    end
    function refill_all!()
        tot = 0.0
        for e in gorder
            tot += pull_into!(e)
        end
        commit!()
        return tot
    end
    function transfer_pass!(dl_end::Float64)
        nimp = 0
        for i in 1:nO
            time() > dl_end && break
            Ei = osorted[i]
            for t in Ei
                a[t] >= 0 && break
                B = el[t]
                capB = cap[B] * y[B]
                capB <= 1e-9 && continue
                xub[t] - x[t] <= 1e-9 && continue
                s = -1; as = -Inf
                remO = wTo[i] - loadO[i]
                if remO > 1e-6
                    s = 0; as = 0.0
                end
                for e in Ei
                    if e != t && x[e] > 1e-9 && a[e] > as
                        s = e; as = a[e]
                    end
                end
                (s < 0 || as <= a[t] + 1e-12) && continue
                srcAmt = s == 0 ? remO : x[s]
                gainU = as - a[t]
                freeB = capB - loadL[B]
                need = min(srcAmt, xub[t] - x[t])
                need <= 1e-9 && continue
                bestD = -1e-9; mk = 0; bf = 0; bg = 0; bd2 = 0.0
                if freeB > 1e-9
                    d = snapd(s, t, min(need, freeB))
                    if d > 1e-9
                        dlt = d * (a[t] - as)
                        if dlt < bestD
                            bestD = dlt; mk = 1
                        end
                    end
                end
                if freeB < need - 1e-9
                    want = need - max(freeB, 0.0)
                    for f in lsorted[B]
                        x[f] <= 1e-9 && continue
                        k = eo[f]
                        k == i && continue
                        min(0.0, bestA[k]) - a[f] >= gainU && continue
                        g1 = 0
                        for g in osorted[k]
                            a[g] >= 0 && break
                            g == f && continue
                            C = el[g]
                            if cap[C] * y[C] - loadL[C] > 1e-6 && xub[g] - x[g] > 1e-6
                                g1 = g
                                break
                            end
                        end
                        for pass in 1:2
                            g = pass == 1 ? 0 : g1
                            (pass == 2 && g1 == 0) && continue
                            ga = g == 0 ? 0.0 : a[g]
                            ga - a[f] >= gainU && continue
                            nf = ffloor(f, max(x[f] - want, 0.0))
                            d2 = x[f] - nf
                            if g > 0
                                C = el[g]
                                d2 = snapd(f, g, min(d2, cap[C] * y[C] - loadL[C], xub[g] - x[g]))
                            end
                            d2 <= 1e-9 && continue
                            d = snapd(s, t, min(need, max(freeB, 0.0) + d2))
                            d <= 1e-9 && continue
                            dlt = d * (a[t] - as) + d2 * (ga - a[f])
                            if dlt < bestD
                                bestD = dlt; mk = 2; bf = f; bg = g; bd2 = d2
                            end
                        end
                    end
                end
                mk == 0 && continue
                tot = 0.0
                if mk == 2
                    if bg > 0
                        tot += apply_transfer!(bf, bg, bd2)
                    else
                        nv = x[bf] - bd2
                        nv < 1e-9 && (nv = 0.0)
                        tot += setx!(bf, nv)
                    end
                end
                fb = cap[B] * y[B] - loadL[B]
                srcAmt2 = s == 0 ? wTo[i] - loadO[i] : x[s]
                dd = snapd(s, t, min(srcAmt2, xub[t] - x[t], fb))
                dd > 1e-9 && (tot += apply_transfer!(s, t, dd))
                if tot < -1e-9
                    commit!(); nimp += 1
                else
                    revert!()
                end
            end
        end
        return nimp
    end
    cutbuf = Int[]
    function charge_move!(A::Int, B::Int)
        dl = qT[B] - qT[A]
        y[A] -= 1; y[B] += 1
        empty!(cutbuf)
        ex = loadL[A] - cap[A] * y[A]
        if ex > 1e-9
            Ls = lsorted[A]
            for idx in length(Ls):-1:1
                ex <= 1e-9 && break
                e = Ls[idx]
                x[e] <= 1e-9 && continue
                nv = ffloor(e, max(x[e] - ex, 0.0)); nv < 1e-9 && (nv = 0.0)
                d = x[e] - nv
                dl += setx!(e, nv)
                ex -= d
                push!(cutbuf, eo[e])
            end
        end
        for e in lsorted[B]
            a[e] >= 0 && break
            dl += pull_into!(e)
        end
        for o in cutbuf
            for e in osorted[o]
                a[e] >= 0 && break
                dl += pull_into!(e)
            end
        end
        return dl
    end
    function charge_pass!(dl_end::Float64)
        nimp = 0
        for A in 1:nL
            time() > dl_end && break
            B = 1
            while B <= nL && y[A] >= 1
                if B != A && y[B] < yub[B] && !(cap[B] <= 1e-9 && qT[B] >= qT[A])
                    time() > dl_end && break
                    dl = charge_move!(A, B)
                    if dl < -1e-7
                        commit!(); nimp += 1
                    else
                        revert!(); y[A] += 1; y[B] -= 1
                    end
                end
                B += 1
            end
        end
        return nimp
    end
    flow_end = t0 + 0.7 * (deadline - t0)
    capF = [min(xub[e], wTo[eo[e]]) for e in 1:nE]
    oneg = [Int[] for _ in 1:nO]
    lneg = [Int[] for _ in 1:nL]
    for e in 1:nE
        if a[e] < -1e-12 && capF[e] > 1e-9 && isfinite(capF[e])
            push!(oneg[eo[e]], e); push!(lneg[el[e]], e)
        end
    end
    NV = nO + nL
    flw = zeros(nE); fsup = zeros(nO); fload = zeros(nL)
    yf = copy(y)
    dist = fill(Inf, NV); pred = zeros(Int, NV); inq = falses(NV)
    qbuf = zeros(Int, NV + 1)
    pe = zeros(Int, NV + 1); pdir = zeros(Int, NV + 1)
    fbk = zeros(nE); sbk = zeros(nO); lbk = zeros(nL)
    gunit = zeros(nL); lossv = zeros(nL)
    cand_s = Float64[]; cand_a = Int[]; cand_b = Int[]
    function spfa!(srcl::Int)
        fill!(dist, Inf); fill!(pred, 0); fill!(inq, false)
        qn = NV + 1
        hd = 1; tl = 1; cnt = 0
        if srcl == 0
            for o in 1:nO
                if wTo[o] - fsup[o] > 1e-7 && !isempty(oneg[o])
                    dist[o] = 0.0; inq[o] = true; qbuf[tl] = o; tl = tl % qn + 1; cnt += 1
                end
            end
            for l in 1:nL
                if fload[l] > 1e-7
                    u = nO + l
                    dist[u] = 0.0; inq[u] = true; qbuf[tl] = u; tl = tl % qn + 1; cnt += 1
                end
            end
        else
            u0 = nO + srcl
            dist[u0] = 0.0; inq[u0] = true; qbuf[tl] = u0; tl = tl % qn + 1; cnt += 1
        end
        pops = 0
        maxpops = 50 * NV
        while cnt > 0
            u = qbuf[hd]; hd = hd % qn + 1; cnt -= 1; inq[u] = false
            pops += 1
            pops > maxpops && return false
            du = dist[u]
            if u <= nO
                for e in oneg[u]
                    flw[e] < capF[e] - 1e-9 || continue
                    v = nO + el[e]
                    nd = du + a[e]
                    if nd < dist[v] - 1e-10
                        dist[v] = nd; pred[v] = e
                        if !inq[v]
                            inq[v] = true; qbuf[tl] = v; tl = tl % qn + 1; cnt += 1
                        end
                    end
                end
            else
                for e in lneg[u - nO]
                    flw[e] > 1e-9 || continue
                    v = eo[e]
                    nd = du - a[e]
                    if nd < dist[v] - 1e-10
                        dist[v] = nd; pred[v] = e
                        if !inq[v]
                            inq[v] = true; qbuf[tl] = v; tl = tl % qn + 1; cnt += 1
                        end
                    end
                end
            end
        end
        return true
    end
    function trace_aug!(tgt::Int, srcnode::Int, dmax::Float64)
        np = 0; node = tgt; d = dmax
        while true
            if srcnode > 0 && node == srcnode
                break
            end
            e = pred[node]
            if e == 0
                srcnode > 0 && return 0.0
                if node <= nO
                    d = min(d, wTo[node] - fsup[node])
                else
                    d = min(d, fload[node - nO])
                end
                break
            end
            np += 1
            np > NV && return 0.0
            pe[np] = e
            if node > nO
                pdir[np] = 1; d = min(d, capF[e] - flw[e]); node = eo[e]
            else
                pdir[np] = -1; d = min(d, flw[e]); node = nO + el[e]
            end
        end
        (d <= 1e-9 || np == 0) && return 0.0
        for k in 1:np
            e = pe[k]
            dd = pdir[k] == 1 ? d : -min(d, flw[e])
            flw[e] += dd; fsup[eo[e]] += dd; fload[el[e]] += dd
            if flw[e] < 1e-10
                rr = flw[e]
                flw[e] = 0.0; fsup[eo[e]] -= rr; fload[el[e]] -= rr
            end
        end
        return d
    end
    function augment_all!(tend::Float64)
        it = 0
        while it < 20 * NV
            it += 1
            (it % 16 == 0 && time() > tend) && return false
            spfa!(0) || return false
            bl = 0; bd = -1e-7
            for l in 1:nL
                dv = dist[nO + l]
                if dv < bd && cap[l] * yf[l] - fload[l] > 1e-7
                    bd = dv; bl = l
                end
            end
            bl == 0 && return true
            dd = trace_aug!(nO + bl, 0, cap[bl] * yf[bl] - fload[bl])
            dd <= 0.0 && return false
        end
        return false
    end
    function reduce_lot!(A::Int)
        guard = 0
        while fload[A] - cap[A] * yf[A] > 1e-7
            guard += 1
            guard > 4 * NV && return false
            spfa!(A) || return false
            bt = 0; bd = Inf
            for o in 1:nO
                if dist[o] < bd
                    bd = dist[o]; bt = o
                end
            end
            for l in 1:nL
                l == A && continue
                if dist[nO + l] < bd && cap[l] * yf[l] - fload[l] > 1e-7
                    bd = dist[nO + l]; bt = nO + l
                end
            end
            bt == 0 && return false
            ex = fload[A] - cap[A] * yf[A]
            dm = bt > nO ? min(ex, cap[bt - nO] * yf[bt - nO] - fload[bt - nO]) : ex
            dd = trace_aug!(bt, nO + A, dm)
            dd <= 0.0 && return false
        end
        return true
    end
    function fcost()
        s = 0.0
        for e in 1:nE
            s += a[e] * flw[e]
        end
        return s
    end
    function try_move!(A::Int, B::Int, tend::Float64)
        copyto!(fbk, flw); copyto!(sbk, fsup); copyto!(lbk, fload)
        c0 = fcost()
        yf[A] -= 1; yf[B] += 1
        okm = true
        if fload[A] > cap[A] * yf[A] + 1e-7
            okm = reduce_lot!(A)
        end
        okm && augment_all!(tend)
        dlt = okm ? fcost() - c0 + qT[B] - qT[A] : Inf
        if dlt < -1e-6
            return dlt
        end
        copyto!(flw, fbk); copyto!(fsup, sbk); copyto!(fload, lbk)
        yf[A] += 1; yf[B] -= 1
        return Inf
    end
    function compute_duals!(tend::Float64)
        spfa!(0)
        for l in 1:nL
            dv = dist[nO + l]
            gunit[l] = (isfinite(dv) && dv < 0) ? -dv : 0.0
        end
        for A in 1:nL
            lossv[A] = 0.0
            yf[A] >= 1 || continue
            time() > tend && continue
            ex = fload[A] - cap[A] * (yf[A] - 1)
            ex <= 1e-7 && continue
            spfa!(A)
            bd = Inf
            for o in 1:nO
                dist[o] < bd && (bd = dist[o])
            end
            for l in 1:nL
                l == A && continue
                if dist[nO + l] < bd && cap[l] * yf[l] - fload[l] > 1e-7
                    bd = dist[nO + l]
                end
            end
            isfinite(bd) || (bd = 0.0)
            lossv[A] = max(bd, 0.0) * ex
        end
        return nothing
    end
    flow_ok = false
    flow_built = false
    nmoves = 0
    nevals = 0
    conv_used = false
    if !isempty(gorder) && time() < flow_end
        flow_built = true
        flow_ok = augment_all!(flow_end)
        while flow_ok && time() < flow_end
            compute_duals!(flow_end)
            empty!(cand_s); empty!(cand_a); empty!(cand_b)
            for A in 1:nL
                yf[A] >= 1 || continue
                for B in 1:nL
                    (B == A || yf[B] >= yub[B]) && continue
                    push!(cand_s, qT[B] - qT[A] + lossv[A] - gunit[B] * cap[B])
                    push!(cand_a, A); push!(cand_b, B)
                end
            end
            isempty(cand_s) && break
            perm = sortperm(cand_s)
            nacc = 0
            cnt_e = 0
            for k in perm
                time() > flow_end && break
                A = cand_a[k]; B = cand_b[k]
                (yf[A] >= 1 && yf[B] < yub[B]) || continue
                cnt_e += 1
                cnt_e > 3000 && break
                if try_move!(A, B, flow_end) < 0
                    nacc += 1; nmoves += 1
                    nacc >= 6 && break
                end
            end
            nevals += cnt_e
            nacc == 0 && break
        end
    end
    if flow_built && sum(yf) == P && time() < deadline
        xold = copy(x); yold = copy(y)
        oldobj = objval(x, y)
        for e in 1:nE
            vv = ffloor(e, flw[e])
            x[e] = vv < 1e-9 ? 0.0 : vv
        end
        copyto!(y, yf)
        final_fix!(x, y)
        recompute_loads!()
        refill_all!()
        convobj = objval(x, y)
        if convobj > oldobj - 1e-9
            copyto!(x, xold); copyto!(y, yold); recompute_loads!()
        else
            conv_used = true
        end
    end
    rounds = 0
    while time() < deadline
        rounds += 1
        recompute_loads!()
        before = objval(x, y)
        refill_all!()
        time() < deadline && transfer_pass!(deadline)
        time() < deadline && refill_all!()
        time() < deadline && charge_pass!(deadline)
        after = objval(x, y)
        after > before - 1e-7 && break
    end
    final_fix!(x, y)
    newobj = objval(x, y)
    if newobj < fsobj - 1e-7
        return make_output(x, y, Dict{String,Any}("improved" => true, "rounds" => rounds, "obj_delta" => newobj - fsobj, "flow_moves" => nmoves, "flow_evals" => nevals, "flow_ok" => flow_ok, "flow_start_used" => conv_used))
    end
    return fallback()
end