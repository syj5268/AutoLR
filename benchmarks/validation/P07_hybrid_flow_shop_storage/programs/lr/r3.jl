function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    gT0 = time()
    gBudget = 30.0
    try
        gBudget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        gBudget = 30.0
    end
    model = lr.original.model
    vnames = String[string(s) for s in lr.original.variable_names]
    nidx = Dict{String,Int}()
    for j in 1:length(vnames)
        nidx[vnames[j]] = j
    end
    function parse_all()
        local n = 0
        local T = 0
        local nb = 0
        for s in vnames
            parts = split(s, '_')
            if length(parts) == 3
                a1 = tryparse(Int, parts[2])
                a2 = tryparse(Int, parts[3])
                if a1 !== nothing && a2 !== nothing
                    if parts[1] == "x"
                        n = max(n, a1)
                        T = max(T, a2 + 1)
                    elseif parts[1] == "y" || parts[1] == "z"
                        nb = max(nb, a1)
                        T = max(T, a2 + 1)
                    end
                end
            end
        end
        local vref = Dict{VariableRef,Int}()
        for v in all_variables(model)
            jj = get(nidx, name(v), 0)
            if jj > 0
                vref[v] = jj
            end
        end
        local rows_idx = Vector{Vector{Int}}()
        local rows_cf = Vector{Vector{Float64}}()
        local rows_sense = Int[]
        local rows_rhs = Float64[]
        local p = zeros(Int, n)
        local p7 = zeros(Int, n)
        local rho = zeros(Int, nb)
        local c14r = zeros(Float64, nb)
        local bb = zeros(Float64, nb)
        local Omega = Inf
        local m1 = typemax(Int)
        local m2 = typemax(Int)
        local Nk = [Int[] for _ in 1:nb]
        for (FF, SS) in list_of_constraint_types(model)
            FF <: GenericAffExpr || continue
            sstr = string(SS)
            sn = occursin("LessThan", sstr) ? -1 : (occursin("GreaterThan", sstr) ? 1 : (occursin("EqualTo", sstr) ? 0 : 2))
            sn == 2 && continue
            for cref in all_constraints(model, FF, SS)
                co = constraint_object(cref)
                rh = Float64(normalized_rhs(cref))
                ii = Int[]
                cc = Float64[]
                for (v, c) in co.func.terms
                    jj = get(vref, v, 0)
                    if jj > 0
                        push!(ii, jj)
                        push!(cc, Float64(c))
                    end
                end
                push!(rows_idx, ii)
                push!(rows_cf, cc)
                push!(rows_sense, sn)
                push!(rows_rhs, rh)
                parts = split(name(cref), '_')
                tag = parts[1]
                if tag == "c7" && length(parts) == 2
                    m1 = min(m1, round(Int, rh))
                    if tryparse(Int, parts[2]) == T - 1
                        for jj in ii
                            q = split(vnames[jj], '_')
                            if length(q) == 3 && q[1] == "x"
                                i = tryparse(Int, q[2])
                                if i !== nothing && 1 <= i <= n
                                    p7[i] += 1
                                end
                            end
                        end
                    end
                elseif tag == "c10" && length(parts) == 3
                    k = tryparse(Int, parts[2])
                    i = tryparse(Int, parts[3])
                    if k !== nothing && i !== nothing && 1 <= k <= nb && 1 <= i <= n
                        push!(Nk[k], i)
                        p[i] = max(p[i], round(Int, rh))
                    end
                elseif tag == "c11" && length(parts) == 2
                    Omega = min(Omega, rh)
                    if tryparse(Int, parts[2]) == 0
                        for q2 in 1:length(ii)
                            q = split(vnames[ii[q2]], '_')
                            if length(q) == 3 && q[1] == "z"
                                k = tryparse(Int, q[2])
                                if k !== nothing && 1 <= k <= nb
                                    bb[k] = cc[q2]
                                end
                            end
                        end
                    end
                elseif tag == "c12" && length(parts) == 2
                    m2 = min(m2, round(Int, rh))
                    if tryparse(Int, parts[2]) == T - 1
                        for jj in ii
                            q = split(vnames[jj], '_')
                            if length(q) == 3 && q[1] == "y"
                                k = tryparse(Int, q[2])
                                if k !== nothing && 1 <= k <= nb
                                    rho[k] += 1
                                end
                            end
                        end
                    end
                elseif tag == "c14" && length(parts) == 2
                    k = tryparse(Int, parts[2])
                    if k !== nothing && 1 <= k <= nb
                        c14r[k] = rh
                    end
                end
            end
        end
        local w = zeros(Float64, nb)
        ob = objective_function(model)
        for (v, c) in ob.terms
            q = split(name(v), '_')
            if length(q) == 2 && q[1] == "Tard"
                k = tryparse(Int, q[2])
                if k !== nothing && 1 <= k <= nb
                    w[k] = Float64(c)
                end
            end
        end
        for i in 1:n
            if p[i] <= 0
                p[i] = max(p7[i], 1)
            end
        end
        for k in 1:nb
            if rho[k] <= 0
                rho[k] = 1
            end
            Nk[k] = sort(unique(Nk[k]))
        end
        local d = Float64[Float64(rho[k]) - c14r[k] for k in 1:nb]
        if m1 == typemax(Int)
            m1 = max(n, 1)
        end
        if m2 == typemax(Int)
            m2 = max(nb, 1)
        end
        if !isfinite(Omega)
            Omega = 1.0e18
        end
        return (n=n, T=T, nb=nb, p=p, rho=rho, d=d, bb=bb, w=w, Omega=Omega, m1=m1, m2=m2, Nk=Nk, ri=rows_idx, rc=rows_cf, rs=rows_sense, rr=rows_rhs)
    end
    D = parse_all()
    n = D.n; T = D.T; nb = D.nb; p = D.p; rho = D.rho; d = D.d; bb = D.bb; w = D.w
    Omega = D.Omega; m1 = D.m1; m2 = D.m2; Nk = D.Nk
    rows_idx = D.ri; rows_cf = D.rc; rows_sense = D.rs; rows_rhs = D.rr
    owner = zeros(Int, n)
    for k in 1:nb
        for i in Nk[k]
            if owner[i] == 0
                owner[i] = k
            end
        end
    end
    L1 = zeros(Int, nb)
    for k in 1:nb
        wk = 0
        mp = 0
        for i in Nk[k]
            wk += p[i]
            mp = max(mp, p[i])
        end
        L1[k] = max(mp, cld(wk, max(m1, 1)))
    end
    Tsc = nb > 0 ? max(1.0, sum(L1[k] + rho[k] for k in 1:nb) / nb) : 1.0
    rhobar = nb > 0 ? max(1.0, sum(rho) / nb) : 1.0
    function addw!(cnt::Vector{Int}, s::Int, len::Int, dlt::Int)
        hi = min(s + len - 1, T - 1)
        for tau in s:hi
            cnt[tau+1] += dlt
        end
        return nothing
    end
    function fits(cnt::Vector{Int}, s::Int, len::Int, cap::Int)
        hi = min(s + len - 1, T - 1)
        for tau in s:hi
            if cnt[tau+1] >= cap
                return false
            end
        end
        return true
    end
    function feas_fast(S::Vector{Int}, Y::Vector{Int})
        c1 = zeros(Int, T)
        c2 = zeros(Int, T)
        st = zeros(Float64, T)
        for i in 1:n
            (S[i] < 0 || S[i] > T - 1) && return false
            addw!(c1, S[i], p[i], 1)
        end
        for tau in 1:T
            c1[tau] > m1 && return false
        end
        for k in 1:nb
            yk = Y[k]
            (yk < 0 || yk > T - 1) && return false
            fk = T
            for i in Nk[k]
                S[i] + p[i] > yk && return false
                fk = min(fk, S[i])
            end
            addw!(c2, yk, rho[k], 1)
            hi = min(yk + rho[k] - 1, T - 1)
            for tau in fk:hi
                st[tau+1] += bb[k]
            end
        end
        for tau in 1:T
            c2[tau] > m2 && return false
            st[tau] > Omega + 1e-7 && return false
        end
        return true
    end
    function objY(Y::Vector{Int})
        tot = 0.0
        for k in 1:nb
            tot += w[k] * max(0.0, Y[k] + rho[k] - d[k])
        end
        return tot
    end
    function build_vals(S::Vector{Int}, Y::Vector{Int})
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for i in 1:n
            vals[string("x_", i, "_", S[i])] = 1.0
        end
        for k in 1:nb
            vals[string("y_", k, "_", Y[k])] = 1.0
            if !isempty(Nk[k])
                fk = minimum(S[i] for i in Nk[k])
                for t in fk:T-1
                    vals[string("z_", k, "_", t)] = 1.0
                end
            end
            vals[string("Tard_", k)] = max(0.0, Y[k] + rho[k] - d[k])
        end
        return vals
    end
    function full_ok(vals::Dict{String,Float64})
        xv = zeros(Float64, length(vnames))
        for j in 1:length(vnames)
            xv[j] = get(vals, vnames[j], 0.0)
        end
        for r in 1:length(rows_idx)
            ii = rows_idx[r]
            cc = rows_cf[r]
            lhs = 0.0
            for q in 1:length(ii)
                lhs += cc[q] * xv[ii[q]]
            end
            rh = rows_rhs[r]
            sn = rows_sense[r]
            tol = 1e-6 * max(1.0, abs(rh))
            if sn == -1
                lhs > rh + tol && return false
            elseif sn == 1
                lhs < rh - tol && return false
            else
                abs(lhs - rh) > tol && return false
            end
        end
        return true
    end
    function lr_info()
        local EY = zeros(Float64, nb)
        local EO = zeros(Float64, nb)
        local ES = zeros(Float64, n)
        srcs = Any[]
        ap = get(raw_data, "aggregate_primal", nothing)
        if ap isa AbstractDict
            av = get(ap, "variables", nothing)
            if av isa AbstractDict
                push!(srcs, av)
            end
        end
        rv = get(raw_data, "variables", nothing)
        if rv isa AbstractDict
            push!(srcs, rv)
        end
        for i in 1:n
            for src in srcs
                sx = 0.0
                ex = 0.0
                for t in 0:T-1
                    v = get(src, string("x_", i, "_", t), 0.0)
                    if v isa Real && v != 0
                        sx += Float64(v)
                        ex += t * Float64(v)
                    end
                end
                if sx > 1e-9
                    ES[i] = ex / sx
                    break
                end
            end
        end
        for k in 1:nb
            EY[k] = max(0.0, d[k] - rho[k])
            for src in srcs
                sy = 0.0
                ey = 0.0
                for t in 0:T-1
                    v = get(src, string("y_", k, "_", t), 0.0)
                    if v isa Real && v != 0
                        sy += Float64(v)
                        ey += t * Float64(v)
                    end
                end
                if sy > 1e-9
                    EY[k] = ey / sy
                    break
                end
            end
            if isempty(Nk[k])
                EO[k] = EY[k]
            else
                EO[k] = minimum(ES[i] for i in Nk[k])
            end
        end
        local cs7 = zeros(Float64, T + 1)
        local cs11 = zeros(Float64, T + 1)
        local cs12 = zeros(Float64, T + 1)
        local przs = zeros(Float64, max(nb, 1), T + 1)
        pr7 = zeros(Float64, T)
        pr11 = zeros(Float64, T)
        pr12 = zeros(Float64, T)
        prz = zeros(Float64, max(nb, 1), T)
        dv = get(raw_data, "dual_variables", nothing)
        rel = lr.relaxed_data
        if dv isa AbstractVector
            for j in 1:min(length(dv), length(rel))
                val = dv[j]
                (val isa Real) || continue
                av2 = abs(Float64(val))
                av2 > 0 || continue
                q = split(string(rel[j].name), '_')
                tag = q[1]
                if length(q) == 2 && (tag == "c7" || tag == "c11" || tag == "c12")
                    t = tryparse(Int, q[2])
                    (t === nothing || t < 0 || t >= T) && continue
                    if tag == "c7"
                        pr7[t+1] += av2
                    elseif tag == "c11"
                        pr11[t+1] += av2
                    else
                        pr12[t+1] += av2
                    end
                elseif length(q) == 3 && (tag == "c8" || tag == "c9")
                    k = tryparse(Int, q[2])
                    t = tryparse(Int, q[3])
                    (k === nothing || t === nothing) && continue
                    (1 <= k <= nb && 0 <= t < T) || continue
                    prz[k, t+1] += av2
                end
            end
        end
        for t in 1:T
            cs7[t+1] = cs7[t] + pr7[t]
            cs11[t+1] = cs11[t] + pr11[t]
            cs12[t+1] = cs12[t] + pr12[t]
        end
        for k in 1:nb
            for t in T:-1:1
                przs[k, t] = przs[k, t+1] + prz[k, t]
            end
        end
        return (EY=EY, EO=EO, ES=ES, cs7=cs7, cs11=cs11, cs12=cs12, przs=przs)
    end
    LI = lr_info()
    EY = LI.EY; EO = LI.EO; ES = LI.ES; cs7 = LI.cs7; cs11 = LI.cs11; cs12 = LI.cs12; przs = LI.przs
    function isum(cs::Vector{Float64}, a::Int, b::Int)
        lo = max(a, 0)
        hi = min(b, T - 1)
        lo > hi && return 0.0
        return cs[hi+2] - cs[lo+1]
    end
    function place_free!(S::Vector{Int}, c1::Vector{Int})
        for i in 1:n
            if S[i] < 0
                owner[i] != 0 && return false
                s = -1
                for ss in (T-1):-1:0
                    if fits(c1, ss, p[i], m1)
                        s = ss
                        break
                    end
                end
                s < 0 && return false
                S[i] = s
                addw!(c1, s, p[i], 1)
            end
        end
        return true
    end
    function dispatch(alpha::Float64, beta::Float64, katc::Float64, wip::Int, jrule::Int)
        S = fill(-1, n)
        Y = fill(-1, nb)
        c1 = zeros(Int, T)
        c2 = zeros(Int, T)
        opened = falses(nb)
        orank = zeros(Int, nb)
        nopen = 0
        cand = falses(nb)
        dcs = zeros(Float64, nb)
        prs = zeros(Float64, nb)
        for t in 0:T-1
            while c2[t+1] < m2
                bk = 0
                bv = -Inf
                for k in 1:nb
                    Y[k] >= 0 && continue
                    rdy = true
                    for i in Nk[k]
                        if S[i] < 0 || S[i] + p[i] > t
                            rdy = false
                            break
                        end
                    end
                    rdy || continue
                    sl = d[k] - rho[k] - t
                    u = log(max(w[k], 1e-9) / rho[k]) - max(sl, 0.0) / (katc * rhobar) - 0.05 * alpha * (EY[k] - t) / Tsc
                    if u > bv
                        bv = u
                        bk = k
                    end
                end
                bk == 0 && break
                Y[bk] = t
                addw!(c2, t, rho[bk], 1)
            end
            while c1[t+1] < m1
                bi = 0
                br = typemax(Int)
                bkey = -Inf
                for k in 1:nb
                    opened[k] || continue
                    for i in Nk[k]
                        (S[i] >= 0 || owner[i] != k) && continue
                        key = jrule == 1 ? (p[i] - 1e-3 * ES[i]) : (-ES[i] + 1e-3 * p[i])
                        if orank[k] < br || (orank[k] == br && key > bkey)
                            br = orank[k]
                            bkey = key
                            bi = i
                        end
                    end
                end
                if bi > 0
                    S[bi] = t
                    addw!(c1, t, p[bi], 1)
                    continue
                end
                occ = 0.0
                nw = 0
                for k in 1:nb
                    if opened[k] && (Y[k] < 0 || t < Y[k] + rho[k])
                        occ += bb[k]
                        if Y[k] < 0
                            nw += 1
                        end
                    end
                end
                nw >= wip && break
                ncand = 0
                maxdc = 0.0
                maxpr = 0.0
                for k in 1:nb
                    cand[k] = false
                    (opened[k] || isempty(Nk[k])) && continue
                    bb[k] <= Omega - occ + 1e-9 || continue
                    hasjob = false
                    for i in Nk[k]
                        if S[i] < 0 && owner[i] == k
                            hasjob = true
                            break
                        end
                    end
                    hasjob || continue
                    cand[k] = true
                    ncand += 1
                    L = L1[k]
                    dc = bb[k] * isum(cs11, t, t + L + rho[k] - 1) + isum(cs12, t + L, t + L + rho[k] - 1)
                    for i in Nk[k]
                        dc += isum(cs7, t, t + p[i] - 1)
                    end
                    dcs[k] = dc
                    prs[k] = przs[k, t+1]
                    maxdc = max(maxdc, dc)
                    maxpr = max(maxpr, prs[k])
                end
                ncand == 0 && break
                bk = 0
                bv = -Inf
                for k in 1:nb
                    cand[k] || continue
                    L = L1[k]
                    sl = d[k] - rho[k] - L - t
                    sc = log(max(w[k], 1e-9) / (L + rho[k])) - max(sl, 0.0) / (katc * Tsc) - alpha * (EO[k] - t) / Tsc
                    if beta > 0.0
                        if maxdc > 0.0
                            sc -= beta * dcs[k] / maxdc
                        end
                        if maxpr > 0.0
                            sc += 0.5 * beta * prs[k] / maxpr
                        end
                    end
                    if sc > bv
                        bv = sc
                        bk = k
                    end
                end
                bk == 0 && break
                opened[bk] = true
                nopen += 1
                orank[bk] = nopen
            end
        end
        for k in 1:nb
            Y[k] < 0 && return nothing
        end
        place_free!(S, c1) || return nothing
        feas_fast(S, Y) || return nothing
        return (S, Y)
    end
    function block_seq(order::Vector{Int})
        S = fill(-1, n)
        Y = fill(-1, nb)
        c1 = zeros(Int, T)
        r = 0
        for k in order
            jobs = sort([i for i in Nk[k] if owner[i] == k], by = i -> -p[i])
            C = r
            for i in Nk[k]
                if S[i] >= 0
                    C = max(C, S[i] + p[i])
                end
            end
            for i in jobs
                s = -1
                for ss in r:T-1
                    if fits(c1, ss, p[i], m1)
                        s = ss
                        break
                    end
                end
                s < 0 && return nothing
                S[i] = s
                addw!(c1, s, p[i], 1)
                C = max(C, s + p[i])
            end
            C > T - 1 && return nothing
            Y[k] = C
            r = C + rho[k]
        end
        place_free!(S, c1) || return nothing
        feas_fast(S, Y) || return nothing
        return (S, Y)
    end
    gCands = Vector{Tuple{Vector{Int},Vector{Int},Float64}}()
    gAl = (0.3, 1.0, 3.0, 10.0)
    gBe = (0.0, 0.5, 2.0)
    gKa = (1.0, 3.0)
    gWp = unique(Int[max(m2, 1), m2 + 1, max(nb, 1)])
    for ga in gAl, gb in gBe, gk in gKa, gw in gWp, gj in (1, 2)
        if time() - gT0 > 0.35 * gBudget
            break
        end
        res = dispatch(ga, gb, gk, gw, gj)
        if res !== nothing
            push!(gCands, (res[1], res[2], objY(res[2])))
        end
    end
    sort!(gCands, by = c -> c[3])
    gVals = Dict{String,Float64}()
    gFound = false
    gObj = -1.0
    gSrc = "none"
    for c in gCands
        vv = build_vals(c[1], c[2])
        if full_ok(vv)
            gVals = vv
            gFound = true
            gObj = c[3]
            gSrc = "dispatch"
            break
        end
    end
    if !gFound
        for gord in (sortperm(EY), sortperm(collect(1:nb), by = k -> (d[k] - rho[k], k)))
            bs = block_seq(gord)
            if bs !== nothing
                vv = build_vals(bs[1], bs[2])
                if full_ok(vv)
                    gVals = vv
                    gFound = true
                    gObj = objY(bs[2])
                    gSrc = "block_sequential"
                    break
                end
            end
        end
    end
    if !gFound
        if !isempty(gCands)
            gVals = build_vals(gCands[1][1], gCands[1][2])
            gObj = gCands[1][3]
            gSrc = "unvalidated"
        else
            for nm in vnames
                gVals[nm] = 0.0
            end
            gSrc = "empty"
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => gVals, "diagnostics" => Dict{String,Any}("n_candidates" => length(gCands), "objective" => (isfinite(gObj) ? gObj : -1.0), "source" => gSrc))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    gT0 = time()
    gBudget = 30.0
    try
        gBudget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        gBudget = 30.0
    end
    gFs = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        gFs[string(kk)] = Float64(vv)
    end
    function impr_main()
        model = lr.original.model
        vnames = String[string(s) for s in lr.original.variable_names]
        nidx = Dict{String,Int}()
        for j in 1:length(vnames)
            nidx[vnames[j]] = j
        end
        function parse_all()
            local n = 0
            local T = 0
            local nb = 0
            for s in vnames
                parts = split(s, '_')
                if length(parts) == 3
                    a1 = tryparse(Int, parts[2])
                    a2 = tryparse(Int, parts[3])
                    if a1 !== nothing && a2 !== nothing
                        if parts[1] == "x"
                            n = max(n, a1)
                            T = max(T, a2 + 1)
                        elseif parts[1] == "y" || parts[1] == "z"
                            nb = max(nb, a1)
                            T = max(T, a2 + 1)
                        end
                    end
                end
            end
            local vref = Dict{VariableRef,Int}()
            for v in all_variables(model)
                jj = get(nidx, name(v), 0)
                if jj > 0
                    vref[v] = jj
                end
            end
            local rows_idx = Vector{Vector{Int}}()
            local rows_cf = Vector{Vector{Float64}}()
            local rows_sense = Int[]
            local rows_rhs = Float64[]
            local p = zeros(Int, n)
            local p7 = zeros(Int, n)
            local rho = zeros(Int, nb)
            local c14r = zeros(Float64, nb)
            local bb = zeros(Float64, nb)
            local Omega = Inf
            local m1 = typemax(Int)
            local m2 = typemax(Int)
            local Nk = [Int[] for _ in 1:nb]
            for (FF, SS) in list_of_constraint_types(model)
                FF <: GenericAffExpr || continue
                sstr = string(SS)
                sn = occursin("LessThan", sstr) ? -1 : (occursin("GreaterThan", sstr) ? 1 : (occursin("EqualTo", sstr) ? 0 : 2))
                sn == 2 && continue
                for cref in all_constraints(model, FF, SS)
                    co = constraint_object(cref)
                    rh = Float64(normalized_rhs(cref))
                    ii = Int[]
                    cc = Float64[]
                    for (v, c) in co.func.terms
                        jj = get(vref, v, 0)
                        if jj > 0
                            push!(ii, jj)
                            push!(cc, Float64(c))
                        end
                    end
                    push!(rows_idx, ii)
                    push!(rows_cf, cc)
                    push!(rows_sense, sn)
                    push!(rows_rhs, rh)
                    parts = split(name(cref), '_')
                    tag = parts[1]
                    if tag == "c7" && length(parts) == 2
                        m1 = min(m1, round(Int, rh))
                        if tryparse(Int, parts[2]) == T - 1
                            for jj in ii
                                q = split(vnames[jj], '_')
                                if length(q) == 3 && q[1] == "x"
                                    i = tryparse(Int, q[2])
                                    if i !== nothing && 1 <= i <= n
                                        p7[i] += 1
                                    end
                                end
                            end
                        end
                    elseif tag == "c10" && length(parts) == 3
                        k = tryparse(Int, parts[2])
                        i = tryparse(Int, parts[3])
                        if k !== nothing && i !== nothing && 1 <= k <= nb && 1 <= i <= n
                            push!(Nk[k], i)
                            p[i] = max(p[i], round(Int, rh))
                        end
                    elseif tag == "c11" && length(parts) == 2
                        Omega = min(Omega, rh)
                        if tryparse(Int, parts[2]) == 0
                            for q2 in 1:length(ii)
                                q = split(vnames[ii[q2]], '_')
                                if length(q) == 3 && q[1] == "z"
                                    k = tryparse(Int, q[2])
                                    if k !== nothing && 1 <= k <= nb
                                        bb[k] = cc[q2]
                                    end
                                end
                            end
                        end
                    elseif tag == "c12" && length(parts) == 2
                        m2 = min(m2, round(Int, rh))
                        if tryparse(Int, parts[2]) == T - 1
                            for jj in ii
                                q = split(vnames[jj], '_')
                                if length(q) == 3 && q[1] == "y"
                                    k = tryparse(Int, q[2])
                                    if k !== nothing && 1 <= k <= nb
                                        rho[k] += 1
                                    end
                                end
                            end
                        end
                    elseif tag == "c14" && length(parts) == 2
                        k = tryparse(Int, parts[2])
                        if k !== nothing && 1 <= k <= nb
                            c14r[k] = rh
                        end
                    end
                end
            end
            local w = zeros(Float64, nb)
            ob = objective_function(model)
            for (v, c) in ob.terms
                q = split(name(v), '_')
                if length(q) == 2 && q[1] == "Tard"
                    k = tryparse(Int, q[2])
                    if k !== nothing && 1 <= k <= nb
                        w[k] = Float64(c)
                    end
                end
            end
            for i in 1:n
                if p[i] <= 0
                    p[i] = max(p7[i], 1)
                end
            end
            for k in 1:nb
                if rho[k] <= 0
                    rho[k] = 1
                end
                Nk[k] = sort(unique(Nk[k]))
            end
            local d = Float64[Float64(rho[k]) - c14r[k] for k in 1:nb]
            if m1 == typemax(Int)
                m1 = max(n, 1)
            end
            if m2 == typemax(Int)
                m2 = max(nb, 1)
            end
            if !isfinite(Omega)
                Omega = 1.0e18
            end
            return (n=n, T=T, nb=nb, p=p, rho=rho, d=d, bb=bb, w=w, Omega=Omega, m1=m1, m2=m2, Nk=Nk, ri=rows_idx, rc=rows_cf, rs=rows_sense, rr=rows_rhs)
        end
        D = parse_all()
        n = D.n; T = D.T; nb = D.nb; p = D.p; rho = D.rho; d = D.d; bb = D.bb; w = D.w
        Omega = D.Omega; m1 = D.m1; m2 = D.m2; Nk = D.Nk
        rows_idx = D.ri; rows_cf = D.rc; rows_sense = D.rs; rows_rhs = D.rr
        if n == 0 || nb == 0 || T == 0
            return nothing
        end
        owner = zeros(Int, n)
        for k in 1:nb
            for i in Nk[k]
                if owner[i] == 0
                    owner[i] = k
                end
            end
        end
        L1 = zeros(Int, nb)
        for k in 1:nb
            wk = 0
            mp = 0
            for i in Nk[k]
                wk += p[i]
                mp = max(mp, p[i])
            end
            L1[k] = max(mp, cld(wk, max(m1, 1)))
        end
        function addw!(cnt::Vector{Int}, s::Int, len::Int, dlt::Int)
            hi = min(s + len - 1, T - 1)
            for tau in s:hi
                cnt[tau+1] += dlt
            end
            return nothing
        end
        function fits(cnt::Vector{Int}, s::Int, len::Int, cap::Int)
            hi = min(s + len - 1, T - 1)
            for tau in s:hi
                if cnt[tau+1] >= cap
                    return false
                end
            end
            return true
        end
        function feas_fast(S::Vector{Int}, Y::Vector{Int})
            c1 = zeros(Int, T)
            c2 = zeros(Int, T)
            st = zeros(Float64, T)
            for i in 1:n
                (S[i] < 0 || S[i] > T - 1) && return false
                addw!(c1, S[i], p[i], 1)
            end
            for tau in 1:T
                c1[tau] > m1 && return false
            end
            for k in 1:nb
                yk = Y[k]
                (yk < 0 || yk > T - 1) && return false
                fk = T
                for i in Nk[k]
                    S[i] + p[i] > yk && return false
                    fk = min(fk, S[i])
                end
                addw!(c2, yk, rho[k], 1)
                hi = min(yk + rho[k] - 1, T - 1)
                for tau in fk:hi
                    st[tau+1] += bb[k]
                end
            end
            for tau in 1:T
                c2[tau] > m2 && return false
                st[tau] > Omega + 1e-7 && return false
            end
            return true
        end
        function objY(Y::Vector{Int})
            tot = 0.0
            for k in 1:nb
                tot += w[k] * max(0.0, Y[k] + rho[k] - d[k])
            end
            return tot
        end
        function build_vals(S::Vector{Int}, Y::Vector{Int})
            vals = Dict{String,Float64}()
            for nm in vnames
                vals[nm] = 0.0
            end
            for i in 1:n
                vals[string("x_", i, "_", S[i])] = 1.0
            end
            for k in 1:nb
                vals[string("y_", k, "_", Y[k])] = 1.0
                if !isempty(Nk[k])
                    fk = minimum(S[i] for i in Nk[k])
                    for t in fk:T-1
                        vals[string("z_", k, "_", t)] = 1.0
                    end
                end
                vals[string("Tard_", k)] = max(0.0, Y[k] + rho[k] - d[k])
            end
            return vals
        end
        function full_ok(vals::Dict{String,Float64})
            xv = zeros(Float64, length(vnames))
            for j in 1:length(vnames)
                xv[j] = get(vals, vnames[j], 0.0)
            end
            for r in 1:length(rows_idx)
                ii = rows_idx[r]
                cc = rows_cf[r]
                lhs = 0.0
                for q in 1:length(ii)
                    lhs += cc[q] * xv[ii[q]]
                end
                rh = rows_rhs[r]
                sn = rows_sense[r]
                tol = 1e-6 * max(1.0, abs(rh))
                if sn == -1
                    lhs > rh + tol && return false
                elseif sn == 1
                    lhs < rh - tol && return false
                else
                    abs(lhs - rh) > tol && return false
                end
            end
            return true
        end
        fsv = gFs
        S0 = fill(-1, n)
        Y0 = fill(-1, nb)
        for i in 1:n
            for t in 0:T-1
                if get(fsv, string("x_", i, "_", t), 0.0) > 0.5
                    S0[i] = t
                    break
                end
            end
        end
        for k in 1:nb
            for t in 0:T-1
                if get(fsv, string("y_", k, "_", t), 0.0) > 0.5
                    Y0[k] = t
                    break
                end
            end
        end
        if any(x -> x < 0, S0) || any(x -> x < 0, Y0)
            return nothing
        end
        fobj = 0.0
        for k in 1:nb
            fobj += w[k] * get(fsv, string("Tard_", k), 0.0)
        end
        gDL = gT0 + max(0.3, 0.85 * gBudget - 1.0)
        seedRef = Ref{UInt64}(0x9E3779B97F4A7C15)
        jitRef = Ref{Bool}(true)
        function rnd(m::Int)
            seedRef[] = seedRef[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return Int((seedRef[] >> 33) % UInt64(max(m, 1))) + 1
        end
        function earliest(c1::Vector{Int}, r::Int, len::Int)
            for s in r:T-1
                fits(c1, s, len, m1) && return s
            end
            return -1
        end
        function latest(c1::Vector{Int}, lo::Int, hi::Int, len::Int)
            hi2 = min(hi, T - 1)
            for s in hi2:-1:lo
                fits(c1, s, len, m1) && return s
            end
            return -1
        end
        function decode(perm::Vector{Int}, jord::Vector{Vector{Int}})
            jit = jitRef[]
            c1 = zeros(Int, T)
            c2 = zeros(Int, T)
            st = zeros(Float64, T)
            S = fill(-1, n)
            Y = fill(-1, nb)
            for k in perm
                jobs = jord[k]
                nj = length(jobs)
                r = 0
                done = false
                while r <= T - 1
                    C = r
                    okE = true
                    for i in jobs
                        s = earliest(c1, r, p[i])
                        if s < 0
                            okE = false
                            break
                        end
                        S[i] = s
                        addw!(c1, s, p[i], 1)
                        C = max(C, s + p[i])
                    end
                    if !okE || C > T - 1
                        return nothing
                    end
                    yk = -1
                    for yy in C:T-1
                        if fits(c2, yy, rho[k], m2)
                            yk = yy
                            break
                        end
                    end
                    yk < 0 && return nothing
                    if nj > 0
                        if jit
                            early = Int[S[i] for i in jobs]
                            for i in jobs
                                addw!(c1, S[i], p[i], -1)
                            end
                            placed = 0
                            for i in jobs
                                s = latest(c1, r, yk - p[i], p[i])
                                if s < 0
                                    break
                                end
                                S[i] = s
                                addw!(c1, s, p[i], 1)
                                placed += 1
                            end
                            if placed < nj
                                for q in 1:placed
                                    addw!(c1, S[jobs[q]], p[jobs[q]], -1)
                                end
                                for q in 1:nj
                                    S[jobs[q]] = early[q]
                                    addw!(c1, early[q], p[jobs[q]], 1)
                                end
                            end
                        end
                        fk = T
                        for i in jobs
                            fk = min(fk, S[i])
                        end
                        hi = min(yk + rho[k] - 1, T - 1)
                        viol = -1
                        for tau in hi:-1:fk
                            if st[tau+1] + bb[k] > Omega + 1e-9
                                viol = tau
                                break
                            end
                        end
                        if viol >= 0
                            for i in jobs
                                addw!(c1, S[i], p[i], -1)
                                S[i] = -1
                            end
                            r = viol + 1
                            continue
                        end
                        for tau in fk:hi
                            st[tau+1] += bb[k]
                        end
                    end
                    Y[k] = yk
                    addw!(c2, yk, rho[k], 1)
                    done = true
                    break
                end
                done || return nothing
            end
            for i in 1:n
                if S[i] < 0
                    owner[i] != 0 && return nothing
                    s = -1
                    for ss in (T-1):-1:0
                        if fits(c1, ss, p[i], m1)
                            s = ss
                            break
                        end
                    end
                    s < 0 && return nothing
                    S[i] = s
                    addw!(c1, s, p[i], 1)
                end
            end
            return (S, Y, objY(Y))
        end
        function try_eval(perm::Vector{Int}, jord::Vector{Vector{Int}})
            rr = decode(perm, jord)
            rr === nothing && return Inf
            return rr[3]
        end
        function nb_swap!(perm::Vector{Int}, jord::Vector{Vector{Int}}, cur::Float64)
            for a in 1:nb-1
                for b in a+1:nb
                    time() > gDL && return cur
                    perm[a], perm[b] = perm[b], perm[a]
                    v = try_eval(perm, jord)
                    if v < cur - 1e-9
                        return v
                    end
                    perm[a], perm[b] = perm[b], perm[a]
                end
            end
            return cur
        end
        function nb_ins!(perm::Vector{Int}, jord::Vector{Vector{Int}}, cur::Float64)
            for a in 1:nb
                for b in 1:nb
                    abs(a - b) <= 1 && continue
                    time() > gDL && return cur
                    tmp = copy(perm)
                    el = tmp[a]
                    deleteat!(tmp, a)
                    insert!(tmp, min(b, length(tmp) + 1), el)
                    v = try_eval(tmp, jord)
                    if v < cur - 1e-9
                        copyto!(perm, tmp)
                        return v
                    end
                end
            end
            return cur
        end
        function nb_job!(perm::Vector{Int}, jord::Vector{Vector{Int}}, cur::Float64)
            for k in perm
                jl = jord[k]
                m = length(jl)
                for a in 1:m-1
                    for b in a+1:m
                        time() > gDL && return cur
                        jl[a], jl[b] = jl[b], jl[a]
                        v = try_eval(perm, jord)
                        if v < cur - 1e-9
                            return v
                        end
                        jl[a], jl[b] = jl[b], jl[a]
                    end
                end
            end
            return cur
        end
        function nb_block!(perm::Vector{Int}, jord::Vector{Vector{Int}}, cur::Float64)
            nb < 4 && return cur
            for a in 1:nb-1
                for b in 1:nb-1
                    abs(a - b) <= 1 && continue
                    time() > gDL && return cur
                    tmp = copy(perm)
                    e1 = tmp[a]
                    e2 = tmp[a+1]
                    deleteat!(tmp, a:a+1)
                    pos = min(b, length(tmp) + 1)
                    insert!(tmp, pos, e2)
                    insert!(tmp, pos, e1)
                    v = try_eval(tmp, jord)
                    if v < cur - 1e-9
                        copyto!(perm, tmp)
                        return v
                    end
                end
            end
            return cur
        end
        function vnd!(perm::Vector{Int}, jord::Vector{Vector{Int}}, cur::Float64)
            while time() < gDL && cur > 1e-9
                v = nb_swap!(perm, jord, cur)
                if v < cur
                    cur = v
                    continue
                end
                v = nb_ins!(perm, jord, cur)
                if v < cur
                    cur = v
                    continue
                end
                v = nb_job!(perm, jord, cur)
                if v < cur
                    cur = v
                    continue
                end
                v = nb_block!(perm, jord, cur)
                if v < cur
                    cur = v
                    continue
                end
                break
            end
            return cur
        end
        F0 = [isempty(Nk[k]) ? 0 : minimum(S0[i] for i in Nk[k]) for k in 1:nb]
        gStarts = Vector{Vector{Int}}()
        push!(gStarts, sortperm(collect(1:nb), by = k -> (Y0[k], F0[k], k)))
        push!(gStarts, sortperm(collect(1:nb), by = k -> (d[k] - rho[k], k)))
        push!(gStarts, sortperm(collect(1:nb), by = k -> (-w[k] / (L1[k] + rho[k]), k)))
        push!(gStarts, sortperm(collect(1:nb), by = k -> (F0[k], Y0[k], k)))
        jA = [sort([i for i in Nk[k] if owner[i] == k], by = i -> (S0[i], -p[i], i)) for k in 1:nb]
        jB = [sort([i for i in Nk[k] if owner[i] == k], by = i -> (-p[i], S0[i], i)) for k in 1:nb]
        bestObj = Inf
        bestPerm = Int[]
        bestJord = deepcopy(jA)
        bestJit = true
        for gjit in (true, false)
            jitRef[] = gjit
            for gp in gStarts
                for gjo in (jA, jB)
                    vv = try_eval(gp, gjo)
                    if vv < bestObj - 1e-12
                        bestObj = vv
                        bestPerm = copy(gp)
                        bestJord = deepcopy(gjo)
                        bestJit = gjit
                    end
                end
            end
        end
        jitRef[] = bestJit
        if isfinite(bestObj)
            bestObj = vnd!(bestPerm, bestJord, bestObj)
            gLvl = 1
            gFails = 0
            while time() < gDL && bestObj > 1e-9 && gFails < 1500
                wPerm = copy(bestPerm)
                wJord = deepcopy(bestJord)
                if nb >= 2
                    for _ in 1:(gLvl + 1)
                        a1 = rnd(nb)
                        a2 = rnd(nb)
                        wPerm[a1], wPerm[a2] = wPerm[a2], wPerm[a1]
                    end
                end
                kk = rnd(nb)
                if length(wJord[kk]) >= 2
                    a1 = rnd(length(wJord[kk]))
                    a2 = rnd(length(wJord[kk]))
                    wJord[kk][a1], wJord[kk][a2] = wJord[kk][a2], wJord[kk][a1]
                end
                wv = try_eval(wPerm, wJord)
                if isfinite(wv)
                    wv = vnd!(wPerm, wJord, wv)
                end
                if wv < bestObj - 1e-9
                    bestObj = wv
                    bestPerm = wPerm
                    bestJord = wJord
                    gLvl = 1
                    gFails = 0
                else
                    gLvl = gLvl >= 4 ? 1 : gLvl + 1
                    gFails += 1
                end
            end
        end
        fBase = feas_fast(S0, Y0) ? objY(Y0) : Inf
        if isfinite(bestObj) && bestObj < fobj - 1e-9 && bestObj <= fBase
            fR = decode(bestPerm, bestJord)
            if fR !== nothing && feas_fast(fR[1], fR[2])
                fVals = build_vals(fR[1], fR[2])
                if full_ok(fVals)
                    return Dict{String,Any}("method" => "agent_generated", "variables" => fVals, "diagnostics" => Dict{String,Any}("improved" => true, "objective" => fR[3], "start_objective" => fobj, "source" => "vns"))
                end
            end
        end
        if isfinite(fBase) && fBase < fobj - 1e-9
            fVals2 = build_vals(S0, Y0)
            if full_ok(fVals2)
                return Dict{String,Any}("method" => "agent_generated", "variables" => fVals2, "diagnostics" => Dict{String,Any}("improved" => true, "objective" => fBase, "start_objective" => fobj, "source" => "tight_tardiness"))
            end
        end
        return nothing
    end
    gRes = nothing
    try
        gRes = impr_main()
    catch
        gRes = nothing
    end
    if gRes === nothing
        return Dict{String,Any}("method" => "agent_generated", "variables" => gFs, "diagnostics" => Dict{String,Any}("improved" => false))
    end
    return gRes
end