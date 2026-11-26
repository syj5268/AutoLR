function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t0 + 0.35 * budget
    toF(v) = v isa Number ? Float64(v) : 0.0
    model = lr.original.model
    vnames = lr.original.variable_names
    vinfo = Dict{String,Tuple{Int,Int,Int}}()
    nI0 = 0
    nT0 = 0
    for nm in vnames
        p = split(String(nm), "_")
        kk = 0
        if length(p) == 3
            kk = p[1] == "y" ? 1 : (p[1] == "x" ? 2 : (p[1] == "I" ? 3 : (p[1] == "r" ? 4 : (p[1] == "z" ? 6 : 0))))
        elseif length(p) == 2 && p[1] == "alpha"
            kk = 5
        end
        kk == 0 && continue
        a = tryparse(Int, p[2])
        a === nothing && continue
        b = 0
        if length(p) == 3
            bb = tryparse(Int, p[3])
            bb === nothing && continue
            b = bb
        end
        a < 1 && continue
        (length(p) == 3 && b < 1) && continue
        vinfo[String(nm)] = (kk, a, b)
        if kk <= 4
            nI0 = max(nI0, a)
            nT0 = max(nT0, b)
        elseif kk == 5
            nT0 = max(nT0, a)
        else
            nT0 = max(nT0, b)
        end
    end
    NI = nI0
    NP = nT0
    yN = fill("", NI, NP); xN = fill("", NI, NP); IN = fill("", NI, NP); rN = fill("", NI, NP)
    aN = fill("", NP); zN = fill("", NP, NP)
    for (nm, vi) in vinfo
        if vi[1] == 1
            yN[vi[2], vi[3]] = nm
        elseif vi[1] == 2
            xN[vi[2], vi[3]] = nm
        elseif vi[1] == 3
            IN[vi[2], vi[3]] = nm
        elseif vi[1] == 4
            rN[vi[2], vi[3]] = nm
        elseif vi[1] == 5
            aN[vi[2]] = nm
        else
            zN[vi[2], vi[3]] = nm
        end
    end
    f = zeros(NI, NP); pc = zeros(NI, NP); hc = zeros(NI, NP); phi = zeros(NI, NP)
    cpr = zeros(NP); zcost = zeros(NP, NP)
    objf = objective_function(model)
    objconst = 0.0
    try
        objconst = Float64(objf.constant)
    catch
        objconst = 0.0
    end
    OBJC = objconst
    for (vr, cf) in objf.terms
        vi = get(vinfo, name(vr), (0, 0, 0))
        if vi[1] == 1
            f[vi[2], vi[3]] += cf
        elseif vi[1] == 2
            pc[vi[2], vi[3]] += cf
        elseif vi[1] == 3
            hc[vi[2], vi[3]] += cf
        elseif vi[1] == 4
            phi[vi[2], vi[3]] += cf
        elseif vi[1] == 5
            cpr[vi[2]] += cf
        elseif vi[1] == 6
            zcost[vi[2], vi[3]] += cf
        end
    end
    d = zeros(NI, NP); rho = zeros(NI, NP); K = fill(Inf, NP); dpm = zeros(NP); zc = zeros(NP, NP)
    fixA = fill(-1, NP); windows = Tuple{Int,Int}[]; noadj = false
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            st = co.set
            sense = 2
            rhs = 0.0
            if hasproperty(st, :value)
                sense = 0; rhs = Float64(st.value)
            elseif hasproperty(st, :upper) && !hasproperty(st, :lower)
                sense = -1; rhs = Float64(st.upper)
            elseif hasproperty(st, :lower) && !hasproperty(st, :upper)
                sense = 1; rhs = Float64(st.lower)
            end
            sense == 2 && continue
            fn = co.func
            rhs -= Float64(fn.constant)
            cnt = zeros(Int, 7)
            tl = Tuple{Int,Int,Int,Float64}[]
            for (vr, cf) in fn.terms
                vi = get(vinfo, name(vr), (7, 0, 0))
                cnt[vi[1]] += 1
                push!(tl, (vi[1], vi[2], vi[3], Float64(cf)))
            end
            tot = sum(cnt)
            if sense == 0 && cnt[2] > 0 && cnt[4] > 0
                for e in tl
                    if e[1] == 2 && e[4] != 0.0
                        d[e[2], e[3]] = rhs / e[4]
                        break
                    end
                end
            elseif sense == -1 && cnt[2] > 0 && cnt[1] == 0 && cnt[3] == 0 && cnt[4] == 0
                tt = 0
                for e in tl
                    if e[1] == 2
                        tt = e[3]; break
                    end
                end
                for e in tl
                    if e[1] == 2
                        rho[e[2], e[3]] += e[4]
                    elseif e[1] == 5
                        dpm[e[2]] += e[4]
                    elseif e[1] == 6
                        zc[e[2], e[3]] += e[4]
                    end
                end
                K[tt] = min(K[tt], rhs)
            elseif tot >= 1 && cnt[5] == tot
                if sense == 0 && tot == 1
                    fixA[tl[1][2]] = round(Int, rhs / tl[1][4])
                elseif sense == 0
                    ts = [e[2] for e in tl]
                    push!(windows, (minimum(ts), maximum(ts)))
                elseif sense == -1 && tot == 2
                    noadj = true
                end
            end
        end
    end
    NOADJ = noadj
    cumh = zeros(NI, NP + 1)
    for i in 1:NI, t in 1:NP
        cumh[i, t + 1] = cumh[i, t] + hc[i, t]
    end
    function pmload(alv::Vector{Bool})
        Rv = copy(K); pmc = 0.0; Lp = 0
        for t in 1:NP
            if alv[t]
                Rv[t] -= dpm[t]; pmc += cpr[t]; Lp = t
            elseif Lp > 0
                Rv[t] -= zc[Lp, t]; pmc += zcost[Lp, t]
            end
        end
        return Rv, pmc
    end
    function alpha_dp(target::Vector{Float64}, W::Float64)
        BIGP = 1e9
        V = fill(Inf, NP + 1)
        V[1] = 0.0
        par = zeros(Int, NP)
        for t in 1:NP
            nV = fill(Inf, NP + 1)
            if fixA[t] != 1
                for j in 0:(t - 1)
                    v = V[j + 1]
                    isfinite(v) || continue
                    cc = W * abs(target[t])
                    if j > 0
                        cc += zcost[j, t] + BIGP * max(0.0, zc[j, t] - K[t])
                    end
                    nV[j + 1] = v + cc
                end
            end
            if fixA[t] != 0
                bestv = Inf; bj = -1
                for j in 0:(t - 1)
                    v = V[j + 1]
                    isfinite(v) || continue
                    (NOADJ && j > 0 && j == t - 1) && continue
                    okw = true
                    for w in windows
                        if w[1] <= t <= w[2] && j >= w[1]
                            okw = false; break
                        end
                    end
                    okw || continue
                    if v < bestv
                        bestv = v; bj = j
                    end
                end
                if bj >= 0
                    nV[t + 1] = bestv + W * abs(1.0 - target[t]) + cpr[t] + BIGP * max(0.0, dpm[t] - K[t])
                    par[t] = bj
                end
            end
            for w in windows
                if w[2] == t
                    for j in 0:min(w[1] - 1, t)
                        nV[j + 1] = Inf
                    end
                end
            end
            V = nV
        end
        bs = 0; bv = Inf
        for j in 0:NP
            if V[j + 1] < bv
                bv = V[j + 1]; bs = j
            end
        end
        isfinite(bv) || return nothing
        alr = fill(false, NP)
        sst = bs
        for t in NP:-1:1
            if sst == t
                alr[t] = true; sst = par[t]
            end
        end
        return alr
    end
    function evaluate(Y::Matrix{Bool}, alv::Vector{Bool})
        Rv, pmc = pmload(alv)
        for t in 1:NP
            if Rv[t] < -1e-9
                return (Inf, zeros(0, 0), zeros(0, 0))
            end
            Rv[t] = max(0.0, Rv[t] - 1e-7)
        end
        sets = [Int[] for _ in 1:NI]
        for i in 1:NI, t in 1:NP
            Y[i, t] && push!(sets[i], t)
        end
        ci = Int[]; ct = Int[]; cs = Int[]; cq = Float64[]
        plist = [Int[] for _ in 1:NP]
        short = zeros(NI, NP); load = zeros(NP)
        for i in 1:NI
            si = sets[i]
            for t in 1:NP
                dq = d[i, t]
                dq <= 0.0 && continue
                bsp = 0; bcst = Inf
                for s in si
                    s > t && break
                    cc = pc[i, s] + cumh[i, t] - cumh[i, s]
                    if cc <= bcst
                        bcst = cc; bsp = s
                    end
                end
                if bsp > 0 && bcst < phi[i, t]
                    push!(ci, i); push!(ct, t); push!(cs, bsp); push!(cq, dq)
                    push!(plist[bsp], length(cq)); load[bsp] += rho[i, bsp] * dq
                else
                    short[i, t] += dq
                end
            end
        end
        for s in NP:-1:1
            over = load[s] - Rv[s]
            guard = 0
            while over > 1e-12 && guard < 200000
                guard += 1
                bestv = Inf; bc = 0; bto = 0
                for c in plist[s]
                    q = cq[c]
                    q <= 0.0 && continue
                    i = ci[c]; t = ct[c]; rs = rho[i, s]
                    rs <= 0.0 && continue
                    curc = pc[i, s] + cumh[i, t] - cumh[i, s]
                    v = (phi[i, t] - curc) / rs
                    if v < bestv
                        bestv = v; bc = c; bto = 0
                    end
                    for s2 in sets[i]
                        s2 >= s && break
                        if Rv[s2] - load[s2] > 1e-9 || rho[i, s2] <= 0.0
                            v2 = (pc[i, s2] + cumh[i, t] - cumh[i, s2] - curc) / rs
                            if v2 <= bestv
                                bestv = v2; bc = c; bto = s2
                            end
                        end
                    end
                end
                bc == 0 && break
                i = ci[bc]; t = ct[bc]; rs = rho[i, s]
                amt = min(cq[bc], over / rs)
                if bto > 0
                    rs2 = rho[i, bto]
                    if rs2 > 0.0
                        amt = min(amt, (Rv[bto] - load[bto]) / rs2)
                    end
                    amt <= 0.0 && break
                    push!(ci, i); push!(ct, t); push!(cs, bto); push!(cq, amt)
                    push!(plist[bto], length(cq)); load[bto] += rs2 * amt
                else
                    if cq[bc] - amt < 1e-9
                        amt = cq[bc]
                    end
                    short[i, t] += amt
                end
                cq[bc] -= amt
                load[s] -= rs * amt
                over = load[s] - Rv[s]
            end
            if over > 1e-9
                return (Inf, zeros(0, 0), zeros(0, 0))
            end
        end
        cost = pmc + OBJC
        xs = zeros(NI, NP)
        for c in eachindex(cq)
            q = cq[c]
            q <= 0.0 && continue
            i = ci[c]; t = ct[c]
            if q < 1e-9
                short[i, t] += q
                continue
            end
            s = cs[c]
            xs[i, s] += q
            cost += q * (pc[i, s] + cumh[i, t] - cumh[i, s])
        end
        for i in 1:NI, t in 1:NP
            cost += phi[i, t] * short[i, t]
            if xs[i, t] > 0.0
                cost += f[i, t]
            end
        end
        return (cost, xs, short)
    end
    function materialize(alv::Vector{Bool}, xs::Matrix{Float64}, short::Matrix{Float64})
        vals2 = Dict{String,Float64}()
        for nm in vnames
            vals2[String(nm)] = 0.0
        end
        for i in 1:NI
            inv = 0.0
            for t in 1:NP
                xv = xs[i, t]
                rv = min(short[i, t], d[i, t])
                rv = rv < 0.0 ? 0.0 : rv
                inv = inv + xv + rv - d[i, t]
                inv = inv < 0.0 ? 0.0 : inv
                yN[i, t] != "" && (vals2[yN[i, t]] = xv > 0.0 ? 1.0 : 0.0)
                xN[i, t] != "" && (vals2[xN[i, t]] = xv)
                rN[i, t] != "" && (vals2[rN[i, t]] = rv)
                IN[i, t] != "" && (vals2[IN[i, t]] = inv)
            end
        end
        Lp = 0
        for t in 1:NP
            aN[t] != "" && (vals2[aN[t]] = alv[t] ? 1.0 : 0.0)
            if alv[t]
                Lp = t
            elseif Lp > 0 && zN[Lp, t] != ""
                vals2[zN[Lp, t]] = 1.0
            end
        end
        return vals2
    end
    poolY = Matrix{Bool}[]; poolA = Vector{Bool}[]; poolC = Float64[]
    seen = Set{UInt64}()
    function add_candidate(Y::Matrix{Bool}, alv::Vector{Bool})
        hk = hash((Y, alv))
        hk in seen && return
        push!(seen, hk)
        cc = evaluate(Y, alv)[1]
        isfinite(cc) || return
        pos = searchsortedlast(poolC, cc) + 1
        insert!(poolC, pos, cc); insert!(poolY, pos, Y); insert!(poolA, pos, alv)
        if length(poolC) > 30
            pop!(poolC); pop!(poolY); pop!(poolA)
        end
        return
    end
    function cand_from_vars(vars, thr::Float64)
        Y = Matrix{Bool}(undef, NI, NP)
        for i in 1:NI, t in 1:NP
            nmy = yN[i, t]
            Y[i, t] = nmy != "" && toF(get(vars, nmy, 0.0)) > thr
        end
        target = Float64[aN[t] == "" ? 0.0 : toF(get(vars, aN[t], 0.0)) for t in 1:NP]
        alq = alpha_dp(target, 1e5)
        alq === nothing && return
        add_candidate(Y, alq)
        return
    end
    function build_pool(dl::Float64)
        nused = 0
        rvars = get(raw_data, "variables", nothing)
        if rvars isa AbstractDict
            cand_from_vars(rvars, 0.5)
        end
        ap = get(raw_data, "aggregate_primal", nothing)
        if ap isa AbstractDict
            av = get(ap, "variables", nothing)
            if av isa AbstractDict
                for thr in (0.5, 0.3, 0.7, 0.1)
                    cand_from_vars(av, thr)
                end
            end
        end
        its = get(raw_data, "iterates", nothing)
        if its isa AbstractVector
            for idx in length(its):-1:1
                time() > dl && break
                itv = its[idx]
                itv isa AbstractDict || continue
                vv = get(itv, "variables", nothing)
                vv isa AbstractDict || continue
                cand_from_vars(vv, 0.5)
                nused += 1
            end
        end
        return nused
    end
    n_it_used = build_pool(deadline)
    if isempty(poolC)
        fal = alpha_dp(zeros(NP), 0.0)
        if fal !== nothing
            add_candidate(fill(false, NI, NP), fal)
        end
    end
    outvals = Dict{String,Float64}()
    bestc = Inf
    if !isempty(poolC)
        outres = evaluate(poolY[1], poolA[1])
        bestc = outres[1]
        outvals = materialize(poolA[1], outres[2], outres[3])
    else
        for nm in vnames
            outvals[String(nm)] = 0.0
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => outvals,
        "diagnostics" => Dict{String,Any}("n_unique_candidates" => length(seen), "iterates_used" => n_it_used,
            "pool_size" => length(poolC), "best_cost" => (isfinite(bestc) ? bestc : -1.0)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t0 + max(0.05, min(0.85 * budget, budget - 2.0))
    toF(v) = v isa Number ? Float64(v) : 0.0
    fsd = Dict{String,Float64}()
    for (kname, kv) in feasible_solution
        fsd[String(kname)] = toF(kv)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => Dict{String,Any}("improved" => false))
    model = lr.original.model
    vnames = lr.original.variable_names
    vinfo = Dict{String,Tuple{Int,Int,Int}}()
    nI0 = 0
    nT0 = 0
    for nm in vnames
        p = split(String(nm), "_")
        kk = 0
        if length(p) == 3
            kk = p[1] == "y" ? 1 : (p[1] == "x" ? 2 : (p[1] == "I" ? 3 : (p[1] == "r" ? 4 : (p[1] == "z" ? 6 : 0))))
        elseif length(p) == 2 && p[1] == "alpha"
            kk = 5
        end
        kk == 0 && continue
        a = tryparse(Int, p[2])
        a === nothing && continue
        b = 0
        if length(p) == 3
            bb = tryparse(Int, p[3])
            bb === nothing && continue
            b = bb
        end
        a < 1 && continue
        (length(p) == 3 && b < 1) && continue
        vinfo[String(nm)] = (kk, a, b)
        if kk <= 4
            nI0 = max(nI0, a)
            nT0 = max(nT0, b)
        elseif kk == 5
            nT0 = max(nT0, a)
        else
            nT0 = max(nT0, b)
        end
    end
    NI = nI0
    NP = nT0
    yN = fill("", NI, NP); xN = fill("", NI, NP); IN = fill("", NI, NP); rN = fill("", NI, NP)
    aN = fill("", NP); zN = fill("", NP, NP)
    for (nm, vi) in vinfo
        if vi[1] == 1
            yN[vi[2], vi[3]] = nm
        elseif vi[1] == 2
            xN[vi[2], vi[3]] = nm
        elseif vi[1] == 3
            IN[vi[2], vi[3]] = nm
        elseif vi[1] == 4
            rN[vi[2], vi[3]] = nm
        elseif vi[1] == 5
            aN[vi[2]] = nm
        else
            zN[vi[2], vi[3]] = nm
        end
    end
    f = zeros(NI, NP); pc = zeros(NI, NP); hc = zeros(NI, NP); phi = zeros(NI, NP)
    cpr = zeros(NP); zcost = zeros(NP, NP)
    objf = objective_function(model)
    objconst = 0.0
    try
        objconst = Float64(objf.constant)
    catch
        objconst = 0.0
    end
    OBJC = objconst
    for (vr, cf) in objf.terms
        vi = get(vinfo, name(vr), (0, 0, 0))
        if vi[1] == 1
            f[vi[2], vi[3]] += cf
        elseif vi[1] == 2
            pc[vi[2], vi[3]] += cf
        elseif vi[1] == 3
            hc[vi[2], vi[3]] += cf
        elseif vi[1] == 4
            phi[vi[2], vi[3]] += cf
        elseif vi[1] == 5
            cpr[vi[2]] += cf
        elseif vi[1] == 6
            zcost[vi[2], vi[3]] += cf
        end
    end
    d = zeros(NI, NP); rho = zeros(NI, NP); K = fill(Inf, NP); dpm = zeros(NP); zc = zeros(NP, NP)
    fixA = fill(-1, NP); windows = Tuple{Int,Int}[]; noadj = false
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            st = co.set
            sense = 2
            rhs = 0.0
            if hasproperty(st, :value)
                sense = 0; rhs = Float64(st.value)
            elseif hasproperty(st, :upper) && !hasproperty(st, :lower)
                sense = -1; rhs = Float64(st.upper)
            elseif hasproperty(st, :lower) && !hasproperty(st, :upper)
                sense = 1; rhs = Float64(st.lower)
            end
            sense == 2 && continue
            fn = co.func
            rhs -= Float64(fn.constant)
            cnt = zeros(Int, 7)
            tl = Tuple{Int,Int,Int,Float64}[]
            for (vr, cf) in fn.terms
                vi = get(vinfo, name(vr), (7, 0, 0))
                cnt[vi[1]] += 1
                push!(tl, (vi[1], vi[2], vi[3], Float64(cf)))
            end
            tot = sum(cnt)
            if sense == 0 && cnt[2] > 0 && cnt[4] > 0
                for e in tl
                    if e[1] == 2 && e[4] != 0.0
                        d[e[2], e[3]] = rhs / e[4]
                        break
                    end
                end
            elseif sense == -1 && cnt[2] > 0 && cnt[1] == 0 && cnt[3] == 0 && cnt[4] == 0
                tt = 0
                for e in tl
                    if e[1] == 2
                        tt = e[3]; break
                    end
                end
                for e in tl
                    if e[1] == 2
                        rho[e[2], e[3]] += e[4]
                    elseif e[1] == 5
                        dpm[e[2]] += e[4]
                    elseif e[1] == 6
                        zc[e[2], e[3]] += e[4]
                    end
                end
                K[tt] = min(K[tt], rhs)
            elseif tot >= 1 && cnt[5] == tot
                if sense == 0 && tot == 1
                    fixA[tl[1][2]] = round(Int, rhs / tl[1][4])
                elseif sense == 0
                    ts = [e[2] for e in tl]
                    push!(windows, (minimum(ts), maximum(ts)))
                elseif sense == -1 && tot == 2
                    noadj = true
                end
            end
        end
    end
    NOADJ = noadj
    cumh = zeros(NI, NP + 1)
    for i in 1:NI, t in 1:NP
        cumh[i, t + 1] = cumh[i, t] + hc[i, t]
    end
    function pmload(alv::Vector{Bool})
        Rv = copy(K); pmc = 0.0; Lp = 0
        for t in 1:NP
            if alv[t]
                Rv[t] -= dpm[t]; pmc += cpr[t]; Lp = t
            elseif Lp > 0
                Rv[t] -= zc[Lp, t]; pmc += zcost[Lp, t]
            end
        end
        return Rv, pmc
    end
    function alpha_dp(target::Vector{Float64}, W::Float64)
        BIGP = 1e9
        V = fill(Inf, NP + 1)
        V[1] = 0.0
        par = zeros(Int, NP)
        for t in 1:NP
            nV = fill(Inf, NP + 1)
            if fixA[t] != 1
                for j in 0:(t - 1)
                    v = V[j + 1]
                    isfinite(v) || continue
                    cc = W * abs(target[t])
                    if j > 0
                        cc += zcost[j, t] + BIGP * max(0.0, zc[j, t] - K[t])
                    end
                    nV[j + 1] = v + cc
                end
            end
            if fixA[t] != 0
                bestv = Inf; bj = -1
                for j in 0:(t - 1)
                    v = V[j + 1]
                    isfinite(v) || continue
                    (NOADJ && j > 0 && j == t - 1) && continue
                    okw = true
                    for w in windows
                        if w[1] <= t <= w[2] && j >= w[1]
                            okw = false; break
                        end
                    end
                    okw || continue
                    if v < bestv
                        bestv = v; bj = j
                    end
                end
                if bj >= 0
                    nV[t + 1] = bestv + W * abs(1.0 - target[t]) + cpr[t] + BIGP * max(0.0, dpm[t] - K[t])
                    par[t] = bj
                end
            end
            for w in windows
                if w[2] == t
                    for j in 0:min(w[1] - 1, t)
                        nV[j + 1] = Inf
                    end
                end
            end
            V = nV
        end
        bs = 0; bv = Inf
        for j in 0:NP
            if V[j + 1] < bv
                bv = V[j + 1]; bs = j
            end
        end
        isfinite(bv) || return nothing
        alr = fill(false, NP)
        sst = bs
        for t in NP:-1:1
            if sst == t
                alr[t] = true; sst = par[t]
            end
        end
        return alr
    end
    function evaluate(Y::Matrix{Bool}, alv::Vector{Bool})
        Rv, pmc = pmload(alv)
        for t in 1:NP
            if Rv[t] < -1e-9
                return (Inf, zeros(0, 0), zeros(0, 0))
            end
            Rv[t] = max(0.0, Rv[t] - 1e-7)
        end
        sets = [Int[] for _ in 1:NI]
        for i in 1:NI, t in 1:NP
            Y[i, t] && push!(sets[i], t)
        end
        ci = Int[]; ct = Int[]; cs = Int[]; cq = Float64[]
        plist = [Int[] for _ in 1:NP]
        short = zeros(NI, NP); load = zeros(NP)
        for i in 1:NI
            si = sets[i]
            for t in 1:NP
                dq = d[i, t]
                dq <= 0.0 && continue
                bsp = 0; bcst = Inf
                for s in si
                    s > t && break
                    cc = pc[i, s] + cumh[i, t] - cumh[i, s]
                    if cc <= bcst
                        bcst = cc; bsp = s
                    end
                end
                if bsp > 0 && bcst < phi[i, t]
                    push!(ci, i); push!(ct, t); push!(cs, bsp); push!(cq, dq)
                    push!(plist[bsp], length(cq)); load[bsp] += rho[i, bsp] * dq
                else
                    short[i, t] += dq
                end
            end
        end
        for s in NP:-1:1
            over = load[s] - Rv[s]
            guard = 0
            while over > 1e-12 && guard < 200000
                guard += 1
                bestv = Inf; bc = 0; bto = 0
                for c in plist[s]
                    q = cq[c]
                    q <= 0.0 && continue
                    i = ci[c]; t = ct[c]; rs = rho[i, s]
                    rs <= 0.0 && continue
                    curc = pc[i, s] + cumh[i, t] - cumh[i, s]
                    v = (phi[i, t] - curc) / rs
                    if v < bestv
                        bestv = v; bc = c; bto = 0
                    end
                    for s2 in sets[i]
                        s2 >= s && break
                        if Rv[s2] - load[s2] > 1e-9 || rho[i, s2] <= 0.0
                            v2 = (pc[i, s2] + cumh[i, t] - cumh[i, s2] - curc) / rs
                            if v2 <= bestv
                                bestv = v2; bc = c; bto = s2
                            end
                        end
                    end
                end
                bc == 0 && break
                i = ci[bc]; t = ct[bc]; rs = rho[i, s]
                amt = min(cq[bc], over / rs)
                if bto > 0
                    rs2 = rho[i, bto]
                    if rs2 > 0.0
                        amt = min(amt, (Rv[bto] - load[bto]) / rs2)
                    end
                    amt <= 0.0 && break
                    push!(ci, i); push!(ct, t); push!(cs, bto); push!(cq, amt)
                    push!(plist[bto], length(cq)); load[bto] += rs2 * amt
                else
                    if cq[bc] - amt < 1e-9
                        amt = cq[bc]
                    end
                    short[i, t] += amt
                end
                cq[bc] -= amt
                load[s] -= rs * amt
                over = load[s] - Rv[s]
            end
            if over > 1e-9
                return (Inf, zeros(0, 0), zeros(0, 0))
            end
        end
        cost = pmc + OBJC
        xs = zeros(NI, NP)
        for c in eachindex(cq)
            q = cq[c]
            q <= 0.0 && continue
            i = ci[c]; t = ct[c]
            if q < 1e-9
                short[i, t] += q
                continue
            end
            s = cs[c]
            xs[i, s] += q
            cost += q * (pc[i, s] + cumh[i, t] - cumh[i, s])
        end
        for i in 1:NI, t in 1:NP
            cost += phi[i, t] * short[i, t]
            if xs[i, t] > 0.0
                cost += f[i, t]
            end
        end
        return (cost, xs, short)
    end
    function materialize(alv::Vector{Bool}, xs::Matrix{Float64}, short::Matrix{Float64})
        vals2 = Dict{String,Float64}()
        for nm in vnames
            vals2[String(nm)] = 0.0
        end
        for i in 1:NI
            inv = 0.0
            for t in 1:NP
                xv = xs[i, t]
                rv = min(short[i, t], d[i, t])
                rv = rv < 0.0 ? 0.0 : rv
                inv = inv + xv + rv - d[i, t]
                inv = inv < 0.0 ? 0.0 : inv
                yN[i, t] != "" && (vals2[yN[i, t]] = xv > 0.0 ? 1.0 : 0.0)
                xN[i, t] != "" && (vals2[xN[i, t]] = xv)
                rN[i, t] != "" && (vals2[rN[i, t]] = rv)
                IN[i, t] != "" && (vals2[IN[i, t]] = inv)
            end
        end
        Lp = 0
        for t in 1:NP
            aN[t] != "" && (vals2[aN[t]] = alv[t] ? 1.0 : 0.0)
            if alv[t]
                Lp = t
            elseif Lp > 0 && zN[Lp, t] != ""
                vals2[zN[Lp, t]] = 1.0
            end
        end
        return vals2
    end
    function check_feasible(vals::Dict{String,Float64})
        for (F, S) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, S)
                co = constraint_object(cref)
                fn = co.func
                st = co.set
                lhs = Float64(fn.constant)
                for (vr, cf) in fn.terms
                    lhs += cf * get(vals, name(vr), 0.0)
                end
                if hasproperty(st, :value)
                    rv = Float64(st.value)
                    abs(lhs - rv) > 1e-6 * max(1.0, abs(rv)) && return false
                end
                if hasproperty(st, :upper)
                    rv = Float64(st.upper)
                    lhs > rv + 1e-6 * max(1.0, abs(rv)) && return false
                end
                if hasproperty(st, :lower)
                    rv = Float64(st.lower)
                    lhs < rv - 1e-6 * max(1.0, abs(rv)) && return false
                end
            end
        end
        return true
    end
    poolY = Matrix{Bool}[]; poolA = Vector{Bool}[]; poolC = Float64[]
    seen = Set{UInt64}()
    function add_candidate(Y::Matrix{Bool}, alv::Vector{Bool})
        hk = hash((Y, alv))
        hk in seen && return
        push!(seen, hk)
        cc = evaluate(Y, alv)[1]
        isfinite(cc) || return
        pos = searchsortedlast(poolC, cc) + 1
        insert!(poolC, pos, cc); insert!(poolY, pos, Y); insert!(poolA, pos, alv)
        if length(poolC) > 30
            pop!(poolC); pop!(poolY); pop!(poolA)
        end
        return
    end
    function cand_from_vars(vars, thr::Float64)
        Y = Matrix{Bool}(undef, NI, NP)
        for i in 1:NI, t in 1:NP
            nmy = yN[i, t]
            Y[i, t] = nmy != "" && toF(get(vars, nmy, 0.0)) > thr
        end
        target = Float64[aN[t] == "" ? 0.0 : toF(get(vars, aN[t], 0.0)) for t in 1:NP]
        alq = alpha_dp(target, 1e5)
        alq === nothing && return
        add_candidate(Y, alq)
        return
    end
    function build_pool(dl::Float64)
        nused = 0
        rvars = get(raw_data, "variables", nothing)
        if rvars isa AbstractDict
            cand_from_vars(rvars, 0.5)
        end
        ap = get(raw_data, "aggregate_primal", nothing)
        if ap isa AbstractDict
            av = get(ap, "variables", nothing)
            if av isa AbstractDict
                for thr in (0.5, 0.3, 0.7, 0.1)
                    cand_from_vars(av, thr)
                end
            end
        end
        its = get(raw_data, "iterates", nothing)
        if its isa AbstractVector
            for idx in length(its):-1:1
                time() > dl && break
                itv = its[idx]
                itv isa AbstractDict || continue
                vv = get(itv, "variables", nothing)
                vv isa AbstractDict || continue
                cand_from_vars(vv, 0.5)
                nused += 1
            end
        end
        return nused
    end
    rsd = Ref{UInt64}(0x9E3779B97F4A7C15)
    function nextr(n::Int)
        rsd[] = rsd[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rsd[] >> 33) % UInt64(max(n, 1))) + 1
    end
    function pm_valid(alv::Vector{Bool})
        for tq in 1:NP
            (fixA[tq] == 1 && !alv[tq]) && return false
            (fixA[tq] == 0 && alv[tq]) && return false
            (NOADJ && tq > 1 && alv[tq] && alv[tq - 1]) && return false
        end
        for w in windows
            nc = 0
            for tq in w[1]:w[2]
                alv[tq] && (nc += 1)
            end
            nc == 1 || return false
        end
        return true
    end
    function local_search(Y0::Matrix{Bool}, A0::Vector{Bool}, C0::Float64)
        local LY = copy(Y0)
        local LA = copy(A0)
        local LC = C0
        while time() < deadline
            improved = false
            for tq in 1:NP
                time() > deadline && break
                opts = Vector{Bool}[]
                if LA[tq]
                    for dt in (-1, 1, -2, 2)
                        t2 = tq + dt
                        (1 <= t2 <= NP && !LA[t2]) || continue
                        TA = copy(LA); TA[tq] = false; TA[t2] = true
                        push!(opts, TA)
                    end
                    TA = copy(LA); TA[tq] = false
                    push!(opts, TA)
                else
                    TA = copy(LA); TA[tq] = true
                    push!(opts, TA)
                end
                for TB in opts
                    pm_valid(TB) || continue
                    cv = evaluate(LY, TB)[1]
                    if cv < LC - 1e-6
                        LA = TB; LC = cv; improved = true
                        break
                    end
                end
            end
            for ii in 1:NI
                time() > deadline && break
                for tq in 1:NP
                    LY[ii, tq] || continue
                    time() > deadline && break
                    TY = copy(LY); TY[ii, tq] = false
                    cv = evaluate(TY, LA)[1]
                    if cv < LC - 1e-6
                        LY = TY; LC = cv; improved = true
                    end
                end
                for tq in 1:NP
                    (LY[ii, tq] || yN[ii, tq] == "") && continue
                    time() > deadline && break
                    TY = copy(LY); TY[ii, tq] = true
                    cv = evaluate(TY, LA)[1]
                    if cv < LC - 1e-6
                        LY = TY; LC = cv; improved = true
                    end
                end
                for tq in 1:NP
                    LY[ii, tq] || continue
                    time() > deadline && break
                    pv = tq - 1
                    while pv >= 1 && !LY[ii, pv]
                        pv -= 1
                    end
                    nx = tq + 1
                    while nx <= NP && !LY[ii, nx]
                        nx += 1
                    end
                    for t2 in (pv + 1):(nx - 1)
                        (t2 == tq || yN[ii, t2] == "") && continue
                        time() > deadline && break
                        TY = copy(LY); TY[ii, tq] = false; TY[ii, t2] = true
                        cv = evaluate(TY, LA)[1]
                        if cv < LC - 1e-6
                            LY = TY; LC = cv; improved = true
                            break
                        end
                    end
                end
            end
            improved || break
        end
        return (LY, LA, LC)
    end
    function perturb(Y0::Matrix{Bool}, A0::Vector{Bool}, npl::Int)
        local PY = copy(Y0)
        local PA = copy(A0)
        nops = 1 + nextr(3)
        for _ in 1:nops
            op = nextr(100)
            if op <= 33
                idxs = findall(PY)
                isempty(idxs) && continue
                cix = idxs[nextr(length(idxs))]
                PY[cix] = false
            elseif op <= 58
                ii = nextr(NI); tq = nextr(NP)
                yN[ii, tq] != "" && (PY[ii, tq] = true)
            elseif op <= 83
                idxs = findall(PY)
                isempty(idxs) && continue
                cix = idxs[nextr(length(idxs))]
                ii = cix[1]; tq = cix[2]
                dt = nextr(4)
                nextr(2) == 1 && (dt = -dt)
                t2 = tq + dt
                if 1 <= t2 <= NP && yN[ii, t2] != ""
                    PY[ii, tq] = false; PY[ii, t2] = true
                end
            elseif op <= 91 && npl > 0
                pi2 = nextr(npl); ii = nextr(NI)
                for tq in 1:NP
                    PY[ii, tq] = poolY[pi2][ii, tq]
                end
            else
                for _ in 1:12
                    tq = nextr(NP)
                    TA = copy(PA)
                    if TA[tq]
                        dt = nextr(2)
                        nextr(2) == 1 && (dt = -dt)
                        t2 = tq + dt
                        (1 <= t2 <= NP) || continue
                        TA[tq] = false; TA[t2] = true
                    else
                        TA[tq] = true
                    end
                    if pm_valid(TA)
                        PA = TA
                        break
                    end
                end
            end
        end
        return (PY, PA)
    end
    try
        build_pool(t0 + 0.2 * budget)
        fsobj = OBJC
        for (vr, cf) in objf.terms
            fsobj += cf * get(fsd, name(vr), 0.0)
        end
        curY = Matrix{Bool}(undef, NI, NP)
        for i in 1:NI, t in 1:NP
            curY[i, t] = yN[i, t] != "" && get(fsd, yN[i, t], 0.0) > 0.5
        end
        curA = Bool[aN[t] != "" && get(fsd, aN[t], 0.0) > 0.5 for t in 1:NP]
        curC = evaluate(curY, curA)[1]
        if !isempty(poolC) && poolC[1] < curC
            curY = copy(poolY[1]); curA = copy(poolA[1]); curC = poolC[1]
        end
        if !isfinite(curC)
            return fallback
        end
        npool = min(length(poolC), 15)
        for i in 1:NI
            time() > deadline && break
            for pidx in 1:npool
                time() > deadline && break
                PYm = poolY[pidx]
                dif = false
                for t in 1:NP
                    if PYm[i, t] != curY[i, t]
                        dif = true; break
                    end
                end
                dif || continue
                TY = copy(curY)
                for t in 1:NP
                    TY[i, t] = PYm[i, t]
                end
                cv = evaluate(TY, curA)[1]
                if cv < curC - 1e-6
                    curY = TY; curC = cv
                end
            end
        end
        for pidx in 1:length(poolA)
            time() > deadline && break
            poolA[pidx] == curA && continue
            cv = evaluate(curY, poolA[pidx])[1]
            if cv < curC - 1e-6
                curA = copy(poolA[pidx]); curC = cv
            end
        end
        lsr = local_search(curY, curA, curC)
        curY = lsr[1]; curA = lsr[2]; curC = lsr[3]
        bestY = copy(curY); bestA = copy(curA); bestC = curC
        noimp = 0
        iters = 0
        nbest = 0
        while time() < deadline
            iters += 1
            pr = perturb(curY, curA, npool)
            c0 = evaluate(pr[1], pr[2])[1]
            if !isfinite(c0)
                noimp += 1
                continue
            end
            nr = local_search(pr[1], pr[2], c0)
            if nr[3] < bestC - 1e-6
                bestY = copy(nr[1]); bestA = copy(nr[2]); bestC = nr[3]
                curY = nr[1]; curA = nr[2]; curC = nr[3]
                noimp = 0
                nbest += 1
            else
                noimp += 1
                if nr[3] <= curC + 1e-9 || nr[3] < bestC + 0.001 * abs(bestC)
                    curY = nr[1]; curA = nr[2]; curC = nr[3]
                end
                if noimp % 30 == 0
                    curY = copy(bestY); curA = copy(bestA); curC = bestC
                end
            end
        end
        if bestC < fsobj - 1e-6
            res2 = evaluate(bestY, bestA)
            if isfinite(res2[1])
                vals3 = materialize(bestA, res2[2], res2[3])
                if check_feasible(vals3)
                    return Dict{String,Any}("method" => "agent_generated", "variables" => vals3,
                        "diagnostics" => Dict{String,Any}("improved" => true, "ils_iters" => iters, "ils_best_updates" => nbest,
                            "start_obj" => (isfinite(fsobj) ? fsobj : -1.0), "final_obj" => res2[1], "pool_size" => length(poolC)))
                end
            end
        end
        fallback["diagnostics"] = Dict{String,Any}("improved" => false, "ils_iters" => iters, "pool_size" => length(poolC))
        return fallback
    catch
        return fallback
    end
end
