function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    rdl = t_start + max(0.3, min(4.0, 0.15 * budget))
    m = lr.original.model
    vnames = lr.original.variable_names
    pints = function (s::AbstractString, prefix::String)
        startswith(s, prefix) || return Int[]
        rest = s[length(prefix)+1:end]
        out = Int[]
        for p in split(rest, '_')
            v = tryparse(Int, p)
            v === nothing && return Int[]
            push!(out, v)
        end
        return out
    end
    T0 = 0; nI0 = 0
    for nm in vnames
        p = pints(nm, "alpha_")
        if length(p) == 1
            T0 = max(T0, p[1]); continue
        end
        p = pints(nm, "y_")
        if length(p) == 2
            nI0 = max(nI0, p[1]); T0 = max(T0, p[2])
        end
    end
    T = T0; nI = nI0
    ocoef = Dict{String,Float64}()
    objf = objective_function(m)
    for (v, c) in objf.terms
        nn = name(v); ocoef[nn] = get(ocoef, nn, 0.0) + c
    end
    objconst = try Float64(objf.constant) catch; 0.0 end
    yn = [string("y_", i, "_", t) for i in 1:nI, t in 1:T]
    xn = [string("x_", i, "_", t) for i in 1:nI, t in 1:T]
    In = [string("I_", i, "_", t) for i in 1:nI, t in 1:T]
    rn = [string("r_", i, "_", t) for i in 1:nI, t in 1:T]
    an = [string("alpha_", t) for t in 1:T]
    fy = [get(ocoef, yn[i,t], 0.0) for i in 1:nI, t in 1:T]
    pc = [get(ocoef, xn[i,t], 0.0) for i in 1:nI, t in 1:T]
    hc = [get(ocoef, In[i,t], 0.0) for i in 1:nI, t in 1:T]
    ph = [get(ocoef, rn[i,t], 0.0) for i in 1:nI, t in 1:T]
    Ca = [get(ocoef, an[t], 0.0) for t in 1:T]
    Cz = zeros(T, T)
    for j in 1:T, t in (j+1):T
        Cz[j,t] = get(ocoef, string("z_", j, "_", t), 0.0)
    end
    d = zeros(nI, T); K = fill(Inf, T); rho = zeros(nI, T); dpr = zeros(T); dz = zeros(T, T)
    Mb = fill(Inf, nI, T)
    windows = Vector{Vector{Int}}(); adj = Set{Tuple{Int,Int}}()
    fix1 = falses(T); fix0 = falses(T)
    for (F, S) in list_of_constraint_types(m)
        F <: GenericAffExpr || continue
        for cref in all_constraints(m, F, S)
            cn = name(cref)
            startswith(cn, "z_") && continue
            co = constraint_object(cref)
            st = co.set
            sense = :none; rhs = 0.0
            if st isa MOI.LessThan
                sense = :leq; rhs = Float64(st.upper)
            elseif st isa MOI.GreaterThan
                sense = :geq; rhs = Float64(st.lower)
            elseif st isa MOI.EqualTo
                sense = :eq; rhs = Float64(st.value)
            else
                continue
            end
            rhs -= Float64(co.func.constant)
            if startswith(cn, "cap_")
                p = pints(cn, "cap_"); length(p) == 1 || continue
                t = p[1]; (1 <= t <= T) || continue
                K[t] = rhs
                for (v, c) in co.func.terms
                    vn = name(v)
                    q = pints(vn, "x_")
                    if length(q) == 2; rho[q[1], q[2]] += c; continue; end
                    q = pints(vn, "alpha_")
                    if length(q) == 1; dpr[q[1]] += c; continue; end
                    q = pints(vn, "z_")
                    if length(q) == 2; dz[q[1], q[2]] += c; end
                end
            elseif startswith(cn, "bal_")
                p = pints(cn, "bal_"); length(p) == 2 || continue
                (1 <= p[1] <= nI && 1 <= p[2] <= T) || continue
                d[p[1], p[2]] = rhs
            elseif startswith(cn, "setup_link_")
                p = pints(cn, "setup_link_"); length(p) == 2 || continue
                (1 <= p[1] <= nI && 1 <= p[2] <= T) || continue
                cx = 0.0; cy = 0.0
                for (v, c) in co.func.terms
                    vn = name(v)
                    if startswith(vn, "x_"); cx += c; elseif startswith(vn, "y_"); cy += c; end
                end
                if cx > 1e-12
                    Mb[p[1], p[2]] = max(0.0, (rhs - cy) / cx)
                end
            else
                ps = Int[]; cs = Float64[]; ok = true
                for (v, c) in co.func.terms
                    q = pints(name(v), "alpha_")
                    if length(q) != 1; ok = false; break; end
                    push!(ps, q[1]); push!(cs, c)
                end
                (ok && !isempty(ps)) || continue
                if sense == :eq && length(ps) == 1
                    val = rhs / cs[1]
                    if abs(val - 1) < 1e-6
                        fix1[ps[1]] = true
                    elseif abs(val) < 1e-6
                        fix0[ps[1]] = true
                    end
                elseif sense == :eq && all(c -> abs(c - 1) < 1e-9, cs) && abs(rhs - 1) < 1e-9
                    push!(windows, sort(ps))
                elseif sense == :leq && length(ps) == 2 && all(c -> abs(c - 1) < 1e-9, cs) && abs(rhs - 1) < 1e-9
                    push!(adj, (min(ps[1], ps[2]), max(ps[1], ps[2])))
                end
            end
        end
    end
    nw = length(windows)
    wlb = [minimum(w) for w in windows]
    wub = [maximum(w) for w in windows]
    Hcum = zeros(nI, T + 1)
    for i in 1:nI, u in 1:T
        Hcum[i, u+1] = Hcum[i, u] + hc[i, u]
    end
    order = Tuple{Int,Int}[]
    for i in 1:nI, t in 1:T
        d[i,t] > 1e-12 && push!(order, (i, t))
    end
    sort!(order, by = p -> (-ph[p[1], p[2]], p[1], p[2]))
    alpha_load = function (al::Vector{Bool})
        ld = zeros(T); zsel = zeros(Int, T); last = 0
        for t in 1:T
            if al[t]
                ld[t] = dpr[t]; last = t
            elseif last > 0
                ld[t] = dz[last, t]; zsel[t] = last
            end
        end
        return ld, zsel
    end
    alpha_dp = function (score::Vector{Float64})
        BIGD = 1.0 + sum(abs, Ca) + sum(abs, Cz)
        BIGP = 1000.0 * BIGD
        dp = fill(Inf, T + 1); dp[1] = 0.0
        par = zeros(Int, T, T + 1)
        for t in 1:T
            nd = fill(Inf, T + 1)
            for s in 1:(T+1)
                isfinite(dp[s]) || continue
                j = s - 1
                if !fix1[t]
                    ok = true
                    for w in 1:nw
                        if wub[w] == t && j < wlb[w]; ok = false; break; end
                    end
                    if ok
                        ldv = j > 0 ? dz[j, t] : 0.0
                        c = dp[s] + BIGD * abs(score[t]) + (j > 0 ? Cz[j, t] : 0.0) + BIGP * max(0.0, ldv - K[t])
                        if c < nd[s]; nd[s] = c; par[t, s] = s; end
                    end
                end
                if !fix0[t]
                    ok = !(j > 0 && ((j, t) in adj))
                    if ok
                        for w in 1:nw
                            if wlb[w] <= t <= wub[w] && j >= wlb[w]; ok = false; break; end
                        end
                    end
                    if ok
                        c = dp[s] + BIGD * abs(1.0 - score[t]) + Ca[t] + BIGP * max(0.0, dpr[t] - K[t])
                        if c < nd[t+1]; nd[t+1] = c; par[t, t+1] = s; end
                    end
                end
            end
            dp = nd
        end
        bs = 0; bv = Inf
        for s in 1:(T+1)
            if dp[s] < bv; bv = dp[s]; bs = s; end
        end
        bs == 0 && return nothing
        al = fill(false, T)
        s = bs
        for t in T:-1:1
            if s == t + 1; al[t] = true; end
            s = par[t, s]
        end
        return al
    end
    flowbuf = zeros(nI, T, T)
    evaluate = function (al::Vector{Bool}, Y::AbstractMatrix{Bool})
        ld, zsel = alpha_load(al)
        R = [K[tt] - ld[tt] - 1e-7 for tt in 1:T]
        flow = flowbuf
        xs = zeros(nI, T)
        lists = [Int[] for _ in 1:T]
        opens = [Int[] for _ in 1:nI]
        for i in 1:nI, s in 1:T
            Y[i, s] && push!(opens[i], s)
        end
        dead = falses(T); visited = falses(T)
        par_s = zeros(Int, T); par_d = zeros(Int, T)
        queue = Int[]; pathv = Int[]; gk = Float64[]
        for (i, t) in order
            oi = opens[i]
            isempty(oi) && continue
            rem = d[i, t]
            codeit = (t - 1) * nI + i
            iter = 0
            while rem > 1e-7 && iter < 200
                iter += 1
                bs = 0; bc = Inf; bav = 0.0
                for q in length(oi):-1:1
                    s = oi[q]
                    s <= t || continue
                    c = pc[i, s] + Hcum[i, t] - Hcum[i, s]
                    c < ph[i, t] - 1e-12 || continue
                    avail = Mb[i, s] - xs[i, s]
                    if rho[i, s] > 1e-12
                        avail = min(avail, R[s] / rho[i, s])
                    end
                    avail > 1e-7 || continue
                    if c < bc - 1e-12
                        bc = c; bs = s; bav = avail
                    end
                end
                if bs > 0
                    amt = min(rem, bav)
                    flow[i, t, bs] <= 0.0 && push!(lists[bs], codeit)
                    flow[i, t, bs] += amt; xs[i, bs] += amt
                    R[bs] -= amt * rho[i, bs]; rem -= amt
                    continue
                end
                fill!(visited, false); empty!(queue)
                for s in oi
                    s <= t || break
                    (dead[s] || rho[i, s] <= 1e-12) && continue
                    c = pc[i, s] + Hcum[i, t] - Hcum[i, s]
                    c < ph[i, t] - 1e-12 || continue
                    (Mb[i, s] - xs[i, s]) > 1e-7 || continue
                    visited[s] = true; par_s[s] = 0; par_d[s] = 0
                    push!(queue, s)
                end
                isempty(queue) && break
                found = 0; qh = 1
                while qh <= length(queue) && found == 0
                    s = queue[qh]; qh += 1
                    for code in lists[s]
                        i2 = mod(code - 1, nI) + 1; t2 = div(code - 1, nI) + 1
                        flow[i2, t2, s] > 1e-9 || continue
                        rho[i2, s] > 1e-12 || continue
                        cs = pc[i2, s] + Hcum[i2, t2] - Hcum[i2, s]
                        for s2 in opens[i2]
                            s2 <= t2 || break
                            (visited[s2] || dead[s2]) && continue
                            c2 = pc[i2, s2] + Hcum[i2, t2] - Hcum[i2, s2]
                            c2 <= cs + 1e-9 || continue
                            visited[s2] = true; par_s[s2] = s; par_d[s2] = code
                            if rho[i2, s2] <= 1e-12 || R[s2] > 1e-6
                                found = s2; break
                            end
                            push!(queue, s2)
                        end
                        found != 0 && break
                    end
                end
                if found == 0
                    for s in queue
                        dead[s] = true
                    end
                    break
                end
                empty!(pathv)
                s = found
                while s != 0
                    push!(pathv, s); s = par_s[s]
                end
                reverse!(pathv)
                plen = length(pathv)
                resize!(gk, max(plen - 1, 0))
                cc = rho[i, pathv[1]]
                lim = min(rem, Mb[i, pathv[1]] - xs[i, pathv[1]])
                for k in 1:(plen - 1)
                    code = par_d[pathv[k+1]]
                    i2 = mod(code - 1, nI) + 1; t2 = div(code - 1, nI) + 1
                    ak = cc / rho[i2, pathv[k]]
                    gk[k] = ak
                    lim = min(lim, flow[i2, t2, pathv[k]] / ak)
                    cc = rho[i2, pathv[k+1]] * ak
                end
                if cc > 1e-15
                    lim = min(lim, R[pathv[plen]] / cc)
                end
                lim > 1e-9 || break
                s1 = pathv[1]
                flow[i, t, s1] <= 0.0 && push!(lists[s1], codeit)
                flow[i, t, s1] += lim; xs[i, s1] += lim
                R[s1] -= rho[i, s1] * lim; rem -= lim
                for k in 1:(plen - 1)
                    code = par_d[pathv[k+1]]
                    i2 = mod(code - 1, nI) + 1; t2 = div(code - 1, nI) + 1
                    a = gk[k] * lim; sa = pathv[k]; sb = pathv[k+1]
                    nf = flow[i2, t2, sa] - a
                    if nf < 1e-9
                        nf = 0.0
                    end
                    flow[i2, t2, sa] = nf; xs[i2, sa] -= a; R[sa] += rho[i2, sa] * a
                    flow[i2, t2, sb] <= 0.0 && push!(lists[sb], code)
                    flow[i2, t2, sb] += a; xs[i2, sb] += a; R[sb] -= rho[i2, sb] * a
                end
            end
        end
        x = zeros(nI, T); served = zeros(nI, T)
        for s in 1:T
            for code in lists[s]
                i2 = mod(code - 1, nI) + 1; t2 = div(code - 1, nI) + 1
                fv = flow[i2, t2, s]
                if fv > 0.0
                    x[i2, s] += fv; served[i2, t2] += fv
                end
                flow[i2, t2, s] = 0.0
            end
        end
        Yu = fill(false, nI, T)
        I = zeros(nI, T); r = zeros(nI, T)
        cost = objconst
        for i in 1:nI
            prev = 0.0
            for t in 1:T
                Yu[i, t] = x[i, t] > 0.0
                cur = prev + x[i, t] - served[i, t]
                if cur < 0.0; cur = 0.0; end
                I[i, t] = cur; prev = cur
                rr = d[i, t] - served[i, t]
                if rr < 0.0; rr = 0.0; end
                r[i, t] = rr
                cost += (Yu[i, t] ? fy[i, t] : 0.0) + pc[i, t] * x[i, t] + hc[i, t] * cur + ph[i, t] * rr
            end
        end
        for t in 1:T
            al[t] && (cost += Ca[t])
            zsel[t] > 0 && (cost += Cz[zsel[t], t])
        end
        return cost, Yu, x, I, r, zsel
    end
    build_sol = function (al, Yu, x, I, r, zsel)
        sol = Dict{String,Float64}()
        for nn in vnames; sol[nn] = 0.0; end
        for i in 1:nI, t in 1:T
            haskey(sol, yn[i,t]) && (sol[yn[i,t]] = Yu[i,t] ? 1.0 : 0.0)
            haskey(sol, xn[i,t]) && (sol[xn[i,t]] = Yu[i,t] ? x[i,t] : 0.0)
            haskey(sol, In[i,t]) && (sol[In[i,t]] = I[i,t])
            haskey(sol, rn[i,t]) && (sol[rn[i,t]] = r[i,t])
        end
        for t in 1:T
            haskey(sol, an[t]) && (sol[an[t]] = al[t] ? 1.0 : 0.0)
            if zsel[t] > 0
                zn = string("z_", zsel[t], "_", t)
                haskey(sol, zn) && (sol[zn] = 1.0)
            end
        end
        return sol
    end
    getnum = function (dct, key)
        dct isa AbstractDict || return nothing
        haskey(dct, key) || return nothing
        v = dct[key]
        v isa Number || return nothing
        return Float64(v)
    end
    agg = get(raw_data, "aggregate_primal", nothing)
    aggv = (agg isa AbstractDict) ? get(agg, "variables", nothing) : nothing
    lastv = get(raw_data, "variables", nothing)
    pickv = function (key)
        v = getnum(aggv, key)
        if v === nothing
            v = getnum(lastv, key)
        end
        return v === nothing ? 0.0 : v
    end
    lastval = function (key)
        v = getnum(lastv, key)
        return v === nothing ? pickv(key) : v
    end
    iters = get(raw_data, "iterates", nothing)
    freqy = zeros(nI, T); freqa = zeros(T); wsum = 0.0
    if iters isa AbstractVector && !isempty(iters)
        nuse = min(length(iters), 30)
        for kk in (length(iters) - nuse + 1):length(iters)
            itr = iters[kk]
            itr isa AbstractDict || continue
            vv = get(itr, "variables", nothing)
            vv isa AbstractDict || continue
            wsum += 1.0
            for ii in 1:nI, tt in 1:T
                q = getnum(vv, yn[ii, tt])
                (q !== nothing && q > 0.5) && (freqy[ii, tt] += 1.0)
            end
            for tt in 1:T
                q = getnum(vv, an[tt])
                (q !== nothing && q > 0.5) && (freqa[tt] += 1.0)
            end
        end
    end
    if wsum > 0
        freqy ./= wsum; freqa ./= wsum
    end
    sc_agg = [pickv(an[tt]) for tt in 1:T]
    sc_last = [lastval(an[tt]) for tt in 1:T]
    alcands = Vector{Vector{Bool}}()
    for sc in (wsum > 0 ? [sc_agg, sc_last, freqa] : [sc_agg, sc_last])
        a0 = alpha_dp(sc)
        a0 === nothing && continue
        av = Vector{Bool}(a0)
        any(cv -> cv == av, alcands) || push!(alcands, av)
    end
    if isempty(alcands)
        push!(alcands, Vector{Bool}([sc_agg[tt] >= 0.5 for tt in 1:T]))
    end
    yA = Matrix{Bool}([pickv(yn[ii, tt]) >= 0.5 for ii in 1:nI, tt in 1:T])
    yA3 = Matrix{Bool}([pickv(yn[ii, tt]) >= 0.3 for ii in 1:nI, tt in 1:T])
    yL = Matrix{Bool}([lastval(yn[ii, tt]) >= 0.5 for ii in 1:nI, tt in 1:T])
    yU = Matrix{Bool}(yA .| yL)
    ycands = Matrix{Bool}[yA, yL, yA3, yU]
    if wsum > 0
        push!(ycands, Matrix{Bool}(freqy .>= 0.5))
        push!(ycands, Matrix{Bool}(freqy .>= 0.25))
    end
    bestA = alcands[1]; bestY = ycands[1]; bestC = Inf; nev = 0
    for ac in alcands, yc in ycands
        (nev > 0 && time() >= rdl) && break
        rs0 = evaluate(ac, yc); nev += 1
        if rs0[1] < bestC - 1e-9
            bestA = ac; bestY = rs0[2]; bestC = rs0[1]
        end
    end
    impr = true
    while impr && time() < rdl
        impr = false
        for ii in 1:nI, tt in 1:T
            time() >= rdl && break
            bestY[ii, tt] || continue
            nyy = copy(bestY); nyy[ii, tt] = false
            rs1 = evaluate(bestA, nyy); nev += 1
            if rs1[1] < bestC - 1e-6
                bestY = rs1[2]; bestC = rs1[1]; impr = true
            end
        end
    end
    fin = evaluate(bestA, bestY)
    outsol = build_sol(bestA, fin[2], fin[3], fin[4], fin[5], fin[6])
    diag = Dict{String,Any}("cost" => fin[1], "n_setups" => count(fin[2]), "n_pm" => count(bestA), "n_evals" => nev, "n_alpha_cands" => length(alcands), "time" => time() - t_start)
    return Dict{String,Any}("method" => "agent_generated", "variables" => outsol, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t_start + max(0.2, 0.85 * budget - 0.7)
    fs = feasible_solution
    fsout = Dict{String,Float64}()
    for (kk, vv) in fs; fsout[string(kk)] = Float64(vv); end
    m = lr.original.model
    vnames = lr.original.variable_names
    pints = function (s::AbstractString, prefix::String)
        startswith(s, prefix) || return Int[]
        rest = s[length(prefix)+1:end]
        out = Int[]
        for p in split(rest, '_')
            v = tryparse(Int, p)
            v === nothing && return Int[]
            push!(out, v)
        end
        return out
    end
    T0 = 0; nI0 = 0
    for nm in vnames
        p = pints(nm, "alpha_")
        if length(p) == 1
            T0 = max(T0, p[1]); continue
        end
        p = pints(nm, "y_")
        if length(p) == 2
            nI0 = max(nI0, p[1]); T0 = max(T0, p[2])
        end
    end
    T = T0; nI = nI0
    ocoef = Dict{String,Float64}()
    objf = objective_function(m)
    for (v, c) in objf.terms
        nn = name(v); ocoef[nn] = get(ocoef, nn, 0.0) + c
    end
    objconst = try Float64(objf.constant) catch; 0.0 end
    yn = [string("y_", i, "_", t) for i in 1:nI, t in 1:T]
    xn = [string("x_", i, "_", t) for i in 1:nI, t in 1:T]
    In = [string("I_", i, "_", t) for i in 1:nI, t in 1:T]
    rn = [string("r_", i, "_", t) for i in 1:nI, t in 1:T]
    an = [string("alpha_", t) for t in 1:T]
    fy = [get(ocoef, yn[i,t], 0.0) for i in 1:nI, t in 1:T]
    pc = [get(ocoef, xn[i,t], 0.0) for i in 1:nI, t in 1:T]
    hc = [get(ocoef, In[i,t], 0.0) for i in 1:nI, t in 1:T]
    ph = [get(ocoef, rn[i,t], 0.0) for i in 1:nI, t in 1:T]
    Ca = [get(ocoef, an[t], 0.0) for t in 1:T]
    Cz = zeros(T, T)
    for j in 1:T, t in (j+1):T
        Cz[j,t] = get(ocoef, string("z_", j, "_", t), 0.0)
    end
    d = zeros(nI, T); K = fill(Inf, T); rho = zeros(nI, T); dpr = zeros(T); dz = zeros(T, T)
    Mb = fill(Inf, nI, T)
    windows = Vector{Vector{Int}}(); adj = Set{Tuple{Int,Int}}()
    fix1 = falses(T); fix0 = falses(T)
    for (F, S) in list_of_constraint_types(m)
        F <: GenericAffExpr || continue
        for cref in all_constraints(m, F, S)
            cn = name(cref)
            startswith(cn, "z_") && continue
            co = constraint_object(cref)
            st = co.set
            sense = :none; rhs = 0.0
            if st isa MOI.LessThan
                sense = :leq; rhs = Float64(st.upper)
            elseif st isa MOI.GreaterThan
                sense = :geq; rhs = Float64(st.lower)
            elseif st isa MOI.EqualTo
                sense = :eq; rhs = Float64(st.value)
            else
                continue
            end
            rhs -= Float64(co.func.constant)
            if startswith(cn, "cap_")
                p = pints(cn, "cap_"); length(p) == 1 || continue
                t = p[1]; (1 <= t <= T) || continue
                K[t] = rhs
                for (v, c) in co.func.terms
                    vn = name(v)
                    q = pints(vn, "x_")
                    if length(q) == 2; rho[q[1], q[2]] += c; continue; end
                    q = pints(vn, "alpha_")
                    if length(q) == 1; dpr[q[1]] += c; continue; end
                    q = pints(vn, "z_")
                    if length(q) == 2; dz[q[1], q[2]] += c; end
                end
            elseif startswith(cn, "bal_")
                p = pints(cn, "bal_"); length(p) == 2 || continue
                (1 <= p[1] <= nI && 1 <= p[2] <= T) || continue
                d[p[1], p[2]] = rhs
            elseif startswith(cn, "setup_link_")
                p = pints(cn, "setup_link_"); length(p) == 2 || continue
                (1 <= p[1] <= nI && 1 <= p[2] <= T) || continue
                cx = 0.0; cy = 0.0
                for (v, c) in co.func.terms
                    vn = name(v)
                    if startswith(vn, "x_"); cx += c; elseif startswith(vn, "y_"); cy += c; end
                end
                if cx > 1e-12
                    Mb[p[1], p[2]] = max(0.0, (rhs - cy) / cx)
                end
            else
                ps = Int[]; cs = Float64[]; ok = true
                for (v, c) in co.func.terms
                    q = pints(name(v), "alpha_")
                    if length(q) != 1; ok = false; break; end
                    push!(ps, q[1]); push!(cs, c)
                end
                (ok && !isempty(ps)) || continue
                if sense == :eq && length(ps) == 1
                    val = rhs / cs[1]
                    if abs(val - 1) < 1e-6
                        fix1[ps[1]] = true
                    elseif abs(val) < 1e-6
                        fix0[ps[1]] = true
                    end
                elseif sense == :eq && all(c -> abs(c - 1) < 1e-9, cs) && abs(rhs - 1) < 1e-9
                    push!(windows, sort(ps))
                elseif sense == :leq && length(ps) == 2 && all(c -> abs(c - 1) < 1e-9, cs) && abs(rhs - 1) < 1e-9
                    push!(adj, (min(ps[1], ps[2]), max(ps[1], ps[2])))
                end
            end
        end
    end
    nw = length(windows)
    wlb = Int[minimum(w) for w in windows]
    wub = Int[maximum(w) for w in windows]
    Hcum = zeros(nI, T + 1)
    for i in 1:nI, u in 1:T
        Hcum[i, u+1] = Hcum[i, u] + hc[i, u]
    end
    order = Tuple{Int,Int}[]
    for i in 1:nI, t in 1:T
        d[i,t] > 1e-12 && push!(order, (i, t))
    end
    sort!(order, by = p -> (-ph[p[1], p[2]], p[1], p[2]))
    alpha_load = function (al::Vector{Bool})
        ld = zeros(T); zsel = zeros(Int, T); last = 0
        for t in 1:T
            if al[t]
                ld[t] = dpr[t]; last = t
            elseif last > 0
                ld[t] = dz[last, t]; zsel[t] = last
            end
        end
        return ld, zsel
    end
    alpha_valid = function (al::Vector{Bool})
        for t in 1:T
            (fix1[t] && !al[t]) && return false
            (fix0[t] && al[t]) && return false
        end
        for w in windows
            cnt = 0
            for t in w
                if al[t]; cnt += 1; end
            end
            cnt == 1 || return false
        end
        for (a, b) in adj
            (al[a] && al[b]) && return false
        end
        ld, _ = alpha_load(al)
        for t in 1:T
            ld[t] > K[t] + 1e-9 && return false
        end
        return true
    end
    flowbuf = zeros(nI, T, T)
    evaluate = function (al::Vector{Bool}, Y::AbstractMatrix{Bool})
        ld, zsel = alpha_load(al)
        R = [K[tt] - ld[tt] - 1e-7 for tt in 1:T]
        flow = flowbuf
        xs = zeros(nI, T)
        lists = [Int[] for _ in 1:T]
        opens = [Int[] for _ in 1:nI]
        for i in 1:nI, s in 1:T
            Y[i, s] && push!(opens[i], s)
        end
        dead = falses(T); visited = falses(T)
        par_s = zeros(Int, T); par_d = zeros(Int, T)
        queue = Int[]; pathv = Int[]; gk = Float64[]
        for (i, t) in order
            oi = opens[i]
            isempty(oi) && continue
            rem = d[i, t]
            codeit = (t - 1) * nI + i
            iter = 0
            while rem > 1e-7 && iter < 200
                iter += 1
                bs = 0; bc = Inf; bav = 0.0
                for q in length(oi):-1:1
                    s = oi[q]
                    s <= t || continue
                    c = pc[i, s] + Hcum[i, t] - Hcum[i, s]
                    c < ph[i, t] - 1e-12 || continue
                    avail = Mb[i, s] - xs[i, s]
                    if rho[i, s] > 1e-12
                        avail = min(avail, R[s] / rho[i, s])
                    end
                    avail > 1e-7 || continue
                    if c < bc - 1e-12
                        bc = c; bs = s; bav = avail
                    end
                end
                if bs > 0
                    amt = min(rem, bav)
                    flow[i, t, bs] <= 0.0 && push!(lists[bs], codeit)
                    flow[i, t, bs] += amt; xs[i, bs] += amt
                    R[bs] -= amt * rho[i, bs]; rem -= amt
                    continue
                end
                fill!(visited, false); empty!(queue)
                for s in oi
                    s <= t || break
                    (dead[s] || rho[i, s] <= 1e-12) && continue
                    c = pc[i, s] + Hcum[i, t] - Hcum[i, s]
                    c < ph[i, t] - 1e-12 || continue
                    (Mb[i, s] - xs[i, s]) > 1e-7 || continue
                    visited[s] = true; par_s[s] = 0; par_d[s] = 0
                    push!(queue, s)
                end
                isempty(queue) && break
                found = 0; qh = 1
                while qh <= length(queue) && found == 0
                    s = queue[qh]; qh += 1
                    for code in lists[s]
                        i2 = mod(code - 1, nI) + 1; t2 = div(code - 1, nI) + 1
                        flow[i2, t2, s] > 1e-9 || continue
                        rho[i2, s] > 1e-12 || continue
                        cs = pc[i2, s] + Hcum[i2, t2] - Hcum[i2, s]
                        for s2 in opens[i2]
                            s2 <= t2 || break
                            (visited[s2] || dead[s2]) && continue
                            c2 = pc[i2, s2] + Hcum[i2, t2] - Hcum[i2, s2]
                            c2 <= cs + 1e-9 || continue
                            visited[s2] = true; par_s[s2] = s; par_d[s2] = code
                            if rho[i2, s2] <= 1e-12 || R[s2] > 1e-6
                                found = s2; break
                            end
                            push!(queue, s2)
                        end
                        found != 0 && break
                    end
                end
                if found == 0
                    for s in queue
                        dead[s] = true
                    end
                    break
                end
                empty!(pathv)
                s = found
                while s != 0
                    push!(pathv, s); s = par_s[s]
                end
                reverse!(pathv)
                plen = length(pathv)
                resize!(gk, max(plen - 1, 0))
                cc = rho[i, pathv[1]]
                lim = min(rem, Mb[i, pathv[1]] - xs[i, pathv[1]])
                for k in 1:(plen - 1)
                    code = par_d[pathv[k+1]]
                    i2 = mod(code - 1, nI) + 1; t2 = div(code - 1, nI) + 1
                    ak = cc / rho[i2, pathv[k]]
                    gk[k] = ak
                    lim = min(lim, flow[i2, t2, pathv[k]] / ak)
                    cc = rho[i2, pathv[k+1]] * ak
                end
                if cc > 1e-15
                    lim = min(lim, R[pathv[plen]] / cc)
                end
                lim > 1e-9 || break
                s1 = pathv[1]
                flow[i, t, s1] <= 0.0 && push!(lists[s1], codeit)
                flow[i, t, s1] += lim; xs[i, s1] += lim
                R[s1] -= rho[i, s1] * lim; rem -= lim
                for k in 1:(plen - 1)
                    code = par_d[pathv[k+1]]
                    i2 = mod(code - 1, nI) + 1; t2 = div(code - 1, nI) + 1
                    a = gk[k] * lim; sa = pathv[k]; sb = pathv[k+1]
                    nf = flow[i2, t2, sa] - a
                    if nf < 1e-9
                        nf = 0.0
                    end
                    flow[i2, t2, sa] = nf; xs[i2, sa] -= a; R[sa] += rho[i2, sa] * a
                    flow[i2, t2, sb] <= 0.0 && push!(lists[sb], code)
                    flow[i2, t2, sb] += a; xs[i2, sb] += a; R[sb] -= rho[i2, sb] * a
                end
            end
        end
        x = zeros(nI, T); served = zeros(nI, T)
        minphi = fill(Inf, T)
        for s in 1:T
            for code in lists[s]
                i2 = mod(code - 1, nI) + 1; t2 = div(code - 1, nI) + 1
                fv = flow[i2, t2, s]
                if fv > 0.0
                    x[i2, s] += fv; served[i2, t2] += fv
                    if rho[i2, s] > 1e-12
                        uv = (ph[i2, t2] - pc[i2, s] - (Hcum[i2, t2] - Hcum[i2, s])) / rho[i2, s]
                        if uv < minphi[s]; minphi[s] = uv; end
                    end
                end
                flow[i2, t2, s] = 0.0
            end
        end
        Yu = fill(false, nI, T)
        I = zeros(nI, T); r = zeros(nI, T)
        cost = objconst
        for i in 1:nI
            prev = 0.0
            for t in 1:T
                Yu[i, t] = x[i, t] > 0.0
                cur = prev + x[i, t] - served[i, t]
                if cur < 0.0; cur = 0.0; end
                I[i, t] = cur; prev = cur
                rr = d[i, t] - served[i, t]
                if rr < 0.0; rr = 0.0; end
                r[i, t] = rr
                cost += (Yu[i, t] ? fy[i, t] : 0.0) + pc[i, t] * x[i, t] + hc[i, t] * cur + ph[i, t] * rr
            end
        end
        for t in 1:T
            al[t] && (cost += Ca[t])
            zsel[t] > 0 && (cost += Cz[zsel[t], t])
        end
        mu = zeros(T)
        for s in 1:T
            if R[s] < 1e-3 && isfinite(minphi[s])
                mu[s] = max(0.0, minphi[s])
            end
        end
        return cost, Yu, x, I, r, zsel, mu, R, ld
    end
    build_sol = function (al, Yu, x, I, r, zsel)
        sol = Dict{String,Float64}()
        for nn in vnames; sol[nn] = 0.0; end
        for i in 1:nI, t in 1:T
            haskey(sol, yn[i,t]) && (sol[yn[i,t]] = Yu[i,t] ? 1.0 : 0.0)
            haskey(sol, xn[i,t]) && (sol[xn[i,t]] = Yu[i,t] ? x[i,t] : 0.0)
            haskey(sol, In[i,t]) && (sol[In[i,t]] = I[i,t])
            haskey(sol, rn[i,t]) && (sol[rn[i,t]] = r[i,t])
        end
        for t in 1:T
            haskey(sol, an[t]) && (sol[an[t]] = al[t] ? 1.0 : 0.0)
            if zsel[t] > 0
                zn = string("z_", zsel[t], "_", t)
                haskey(sol, zn) && (sol[zn] = 1.0)
            end
        end
        return sol
    end
    gv = function (nn)
        haskey(fs, nn) || return 0.0
        v = fs[nn]
        return v isa Number ? Float64(v) : 0.0
    end
    incost = objconst
    for (nn, c) in ocoef
        incost += c * gv(nn)
    end
    alc = Vector{Bool}([gv(an[t]) > 0.5 for t in 1:T])
    yc0 = Matrix{Bool}([gv(yn[i,t]) > 0.5 for i in 1:nI, t in 1:T])
    if !alpha_valid(alc)
        return Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => Dict{String,Any}("note" => "input alpha not recognized"))
    end
    nevr = Ref(0)
    price_dp = function (pr::Vector{Float64})
        BIGP = 1.0e9
        dp = fill(Inf, T + 1); dp[1] = 0.0
        par = zeros(Int, T, T + 1)
        for t in 1:T
            nd = fill(Inf, T + 1)
            for s in 1:(T+1)
                isfinite(dp[s]) || continue
                j = s - 1
                if !fix1[t]
                    ok = true
                    for w in 1:nw
                        if wub[w] == t && j < wlb[w]; ok = false; break; end
                    end
                    if ok
                        ldv = j > 0 ? dz[j, t] : 0.0
                        c = dp[s] + (j > 0 ? Cz[j, t] : 0.0) + pr[t] * ldv + BIGP * max(0.0, ldv - K[t])
                        if c < nd[s]; nd[s] = c; par[t, s] = s; end
                    end
                end
                if !fix0[t]
                    ok = !(j > 0 && ((j, t) in adj))
                    if ok
                        for w in 1:nw
                            if wlb[w] <= t <= wub[w] && j >= wlb[w]; ok = false; break; end
                        end
                    end
                    if ok
                        c = dp[s] + Ca[t] + pr[t] * dpr[t] + BIGP * max(0.0, dpr[t] - K[t])
                        if c < nd[t+1]; nd[t+1] = c; par[t, t+1] = s; end
                    end
                end
            end
            dp = nd
        end
        bs = 0; bv = Inf
        for s in 1:(T+1)
            if dp[s] < bv; bv = dp[s]; bs = s; end
        end
        bs == 0 && return nothing
        al = fill(false, T)
        s = bs
        for t in T:-1:1
            if s == t + 1; al[t] = true; end
            s = par[t, s]
        end
        return al
    end
    alpha_simple = function (A::Vector{Bool})
        outl = Vector{Vector{Bool}}()
        for t in 1:T
            A[t] || continue
            fix1[t] && continue
            for t2 in max(1, t - 3):min(T, t + 3)
                (t2 == t || A[t2]) && continue
                nal = copy(A); nal[t] = false; nal[t2] = true
                alpha_valid(nal) && push!(outl, nal)
            end
        end
        for t in 1:T
            (fix1[t] || fix0[t]) && continue
            nal = copy(A); nal[t] = !nal[t]
            alpha_valid(nal) && push!(outl, nal)
        end
        return outl
    end
    alpha_neighbors = function (A::Vector{Bool}, res)
        outl = Vector{Vector{Bool}}()
        mu0 = res[7]
        mm = sum(mu0) / max(T, 1)
        for vk in 1:2
            prv = vk == 1 ? copy(mu0) : [max(mu0[q], 0.5 * mm) for q in 1:T]
            a0 = price_dp(prv)
            if a0 !== nothing && a0 != A && alpha_valid(a0)
                push!(outl, a0)
            end
        end
        append!(outl, alpha_simple(A))
        return outl
    end
    add_est = function (res, Ycur::AbstractMatrix{Bool})
        eYu = res[2]; ex = res[3]; er = res[5]; emu = res[7]; eR = res[8]; eld = res[9]
        cands = Tuple{Float64,Int,Int}[]
        buf = Tuple{Float64,Float64}[]
        for i in 1:nI, s in 1:T
            Ycur[i, s] && continue
            rq = rho[i, s]
            capfree = rq > 1e-12 ? max(0.0, eR[s]) / rq : Inf
            captot = rq > 1e-12 ? max(0.0, K[s] - eld[s]) / rq : Inf
            capfree = min(capfree, Mb[i, s]); captot = min(captot, Mb[i, s])
            empty!(buf)
            for t in s:T
                if er[i, t] > 1e-9
                    push!(buf, (ph[i, t] - pc[i, s] - (Hcum[i, t] - Hcum[i, s]), er[i, t]))
                end
            end
            sort!(buf, by = b -> -b[1])
            gain = 0.0; used = 0.0
            for b in buf
                g = b[1]; rmn = b[2]
                g <= 0.0 && break
                if used < capfree
                    qq = min(rmn, capfree - used); gain += qq * g; used += qq; rmn -= qq
                end
                if rmn > 1e-12 && used < captot
                    g2 = g - emu[s] * rq
                    if g2 > 0.0
                        qq = min(rmn, captot - used); gain += qq * g2; used += qq
                    end
                end
            end
            prevopen = 0
            for s2 in (s-1):-1:1
                if eYu[i, s2]; prevopen = s2; break; end
            end
            if prevopen > 0 && emu[prevopen] > 0.0 && used < captot
                sh = 0.0
                for t in s:T
                    sh += max(0.0, d[i, t] - er[i, t])
                end
                sh = min(sh, ex[i, prevopen], captot - used)
                g3 = emu[prevopen] * rho[i, prevopen] - emu[s] * rq
                if sh > 0.0 && g3 > 0.0
                    gain += 0.5 * sh * g3
                end
            end
            push!(cands, (gain - fy[i, s], i, s))
        end
        sort!(cands, by = c -> -c[1])
        return cands
    end
    ls = function (A0::Vector{Bool}, Y0::AbstractMatrix{Bool}, dl::Float64)
        lA = copy(A0)
        lres = evaluate(lA, Y0); nevr[] += 1
        lY = lres[2]; lC = lres[1]
        lwide = false
        while time() < dl
            limp = false
            for nal in alpha_neighbors(lA, lres)
                time() >= dl && break
                r2 = evaluate(nal, lY); nevr[] += 1
                if r2[1] < lC - 1e-6
                    lA = nal; lres = r2; lY = r2[2]; lC = r2[1]; limp = true
                    break
                end
            end
            for i in 1:nI, t in 1:T
                time() >= dl && break
                lY[i, t] || continue
                ny = copy(lY); ny[i, t] = false
                r2 = evaluate(lA, ny); nevr[] += 1
                if r2[1] < lC - 1e-6
                    lres = r2; lY = r2[2]; lC = r2[1]; limp = true
                end
            end
            for i in 1:nI, t in 1:T
                time() >= dl && break
                lY[i, t] || continue
                for t2 in max(1, t - 1):min(T, t + 1)
                    (t2 == t || lY[i, t2]) && continue
                    ny = copy(lY); ny[i, t] = false; ny[i, t2] = true
                    r2 = evaluate(lA, ny); nevr[] += 1
                    if r2[1] < lC - 1e-6
                        lres = r2; lY = r2[2]; lC = r2[1]; limp = true
                        break
                    end
                end
            end
            if time() < dl
                ests = add_est(lres, lY)
                lim = min(length(ests), lwide ? 150 : 40)
                for k in 1:lim
                    time() >= dl && break
                    ai = ests[k][2]; at = ests[k][3]
                    lY[ai, at] && continue
                    ny = copy(lY); ny[ai, at] = true
                    r2 = evaluate(lA, ny); nevr[] += 1
                    if r2[1] < lC - 1e-6
                        lres = r2; lY = r2[2]; lC = r2[1]; limp = true
                    end
                end
            end
            if lwide && time() < dl
                ests = add_est(lres, lY)
                tops = [Int[] for _ in 1:nI]
                for e in ests
                    length(tops[e[2]]) < 6 && push!(tops[e[2]], e[3])
                end
                for i in 1:nI, t in 1:T
                    time() >= dl && break
                    lY[i, t] || continue
                    for t2 in tops[i]
                        (t2 == t || lY[i, t2]) && continue
                        ny = copy(lY); ny[i, t] = false; ny[i, t2] = true
                        r2 = evaluate(lA, ny); nevr[] += 1
                        if r2[1] < lC - 1e-6
                            lres = r2; lY = r2[2]; lC = r2[1]; limp = true
                            break
                        end
                    end
                end
                if time() < dl
                    xx = lres[3]
                    sopl = [(i, t) for i in 1:nI for t in 1:T if lY[i, t]]
                    sort!(sopl, by = p -> xx[p[1], p[2]])
                    ests2 = add_est(lres, lY)
                    ndr = min(8, length(sopl)); nad = min(8, length(ests2))
                    done = false
                    for a in 1:ndr
                        done && break
                        di = sopl[a][1]; dtt = sopl[a][2]
                        for b in 1:nad
                            if time() >= dl
                                done = true; break
                            end
                            ai2 = ests2[b][2]; at2 = ests2[b][3]
                            (ai2 == di && at2 == dtt) && continue
                            lY[ai2, at2] && continue
                            lY[di, dtt] || continue
                            ny = copy(lY); ny[di, dtt] = false; ny[ai2, at2] = true
                            r2 = evaluate(lA, ny); nevr[] += 1
                            if r2[1] < lC - 1e-6
                                lres = r2; lY = r2[2]; lC = r2[1]; limp = true
                                done = true; break
                            end
                        end
                    end
                end
            end
            if !limp
                lwide && break
                lwide = true
            end
        end
        return lA, lY, lC
    end
    res0 = evaluate(alc, yc0); nevr[] += 1
    bestA, bestY, bestC = ls(alc, res0[2], deadline)
    lsC = bestC
    wA = copy(bestA); wY = copy(bestY); wC = bestC
    rs = Ref{UInt64}(xor(0x9E3779B97F4A7C15, UInt64(nI * 7919 + T * 104729 + 1)))
    nextr = function (n::Int)
        xv = rs[]
        xv = xor(xv, xv << 13); xv = xor(xv, xv >> 7); xv = xor(xv, xv << 17)
        rs[] = xv
        return Int(xv % UInt64(max(n, 1))) + 1
    end
    nils = 0; nacc = 0; stall = 0
    while time() < deadline
        nils += 1
        nA = copy(wA); nY = copy(wY)
        opl = [(ii, tt) for ii in 1:nI for tt in 1:T if nY[ii, tt]]
        kind = nils % 5
        if kind == 1
            nk = min(length(opl), 1 + nextr(3))
            for _ in 1:nk
                isempty(opl) && break
                q = nextr(length(opl))
                nY[opl[q][1], opl[q][2]] = false
                deleteat!(opl, q)
            end
        elseif kind == 2
            nbs = alpha_simple(nA)
            if !isempty(nbs)
                nA = nbs[nextr(length(nbs))]
            end
            if !isempty(opl)
                q = nextr(length(opl))
                nY[opl[q][1], opl[q][2]] = false
            end
        elseif kind == 3
            ip = nextr(nI)
            for tt in 1:T
                nY[ip, tt] = false
            end
            nY[ip, nextr(T)] = true
            if !isempty(opl)
                q = nextr(length(opl))
                nY[opl[q][1], opl[q][2]] = false
            end
        elseif kind == 4
            rsx = evaluate(nA, nY); nevr[] += 1
            mu1 = rsx[7]
            mmu = sum(mu1) / max(T, 1)
            prc = [mu1[q] * (0.2 + 0.2 * nextr(8)) for q in 1:T]
            for _ in 1:3
                tj = nextr(T)
                prc[tj] += mmu * (0.5 + 0.25 * nextr(4))
            end
            a0 = price_dp(prc)
            if a0 !== nothing && alpha_valid(a0)
                nA = a0
            end
            if !isempty(opl)
                q = nextr(length(opl))
                nY[opl[q][1], opl[q][2]] = false
            end
        else
            for _ in 1:2
                isempty(opl) && break
                q = nextr(length(opl))
                ii = opl[q][1]; tt = opl[q][2]
                t2 = clamp(tt + nextr(9) - 5, 1, T)
                nY[ii, tt] = false; nY[ii, t2] = true
                deleteat!(opl, q)
            end
        end
        anew, ynew, cnew = ls(nA, nY, deadline)
        if cnew < bestC - 1e-6
            bestA = copy(anew); bestY = copy(ynew); bestC = cnew; nacc += 1
            wA = anew; wY = ynew; wC = cnew; stall = 0
        else
            stall += 1
            if cnew < wC - 1e-6 || cnew <= bestC + 0.0015 * abs(bestC)
                wA = anew; wY = ynew; wC = cnew
            end
            if stall >= 12
                wA = copy(bestA); wY = copy(bestY); wC = bestC; stall = 0
            end
        end
    end
    fin = evaluate(bestA, bestY)
    diag = Dict{String,Any}("input_cost" => incost, "ls_cost" => lsC, "best_cost" => fin[1], "ils_iters" => nils, "ils_acc" => nacc, "n_evals" => nevr[], "time" => time() - t_start)
    if fin[1] < incost - 1e-6
        outsol = build_sol(bestA, fin[2], fin[3], fin[4], fin[5], fin[6])
        return Dict{String,Any}("method" => "agent_generated", "variables" => outsol, "diagnostics" => diag)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => diag)
end