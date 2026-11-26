function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    if haskey(primal_cfg, "max_runtime_sec") && primal_cfg["max_runtime_sec"] isa Real
        budget = Float64(primal_cfg["max_runtime_sec"])
    end
    orig = lr.original
    vnames = [string(v) for v in orig.variable_names]
    function pname(s::AbstractString)
        local parts = split(s, '_')
        if length(parts) == 3
            local a1 = tryparse(Int, parts[2]); local b1 = tryparse(Int, parts[3])
            if a1 === nothing || b1 === nothing
                return ("", -1, -1)
            end
            return (String(parts[1]), a1, b1)
        elseif length(parts) == 2
            local a2 = tryparse(Int, parts[2])
            if a2 === nothing
                return ("", -1, -1)
            end
            return (String(parts[1]), a2, -1)
        end
        return ("", -1, -1)
    end
    mi = 0; mt = 0
    for vn in vnames
        pr = pname(vn)
        if (pr[1] == "x" || pr[1] == "y") && pr[2] > 0 && pr[3] > 0
            mi = max(mi, pr[2]); mt = max(mt, pr[3])
        end
    end
    nI = mi; nT = mt
    if nI == 0 || nT == 0
        vz = Dict{String,Float64}(vn => 0.0 for vn in vnames)
        return Dict{String,Any}("method" => "agent_generated", "variables" => vz, "diagnostics" => Dict{String,Any}("error" => "parse_failed"))
    end
    pc = zeros(nI, nT); hc = zeros(nI, nT); sc = zeros(nI, nT)
    for (vr, cf) in objective_function(orig.model).terms
        pr = pname(name(vr))
        if 1 <= pr[2] <= nI && 1 <= pr[3] <= nT
            if pr[1] == "x"
                pc[pr[2], pr[3]] += cf
            elseif pr[1] == "y"
                sc[pr[2], pr[3]] += cf
            elseif pr[1] == "Inv"
                hc[pr[2], pr[3]] += cf
            end
        end
    end
    d = zeros(nI, nT)
    for cr in orig.constraint_data
        pr = pname(string(cr.name))
        if pr[1] == "c2" && 1 <= pr[2] <= nI && 1 <= pr[3] <= nT
            d[pr[2], pr[3]] = Float64(cr.rhs)
        end
    end
    C = fill(1e18, nT)
    lam0 = zeros(nT)
    duals = get(raw_data, "dual_variables", nothing)
    for (r, cr) in enumerate(lr.relaxed_data)
        pr = pname(string(cr.name))
        if pr[1] == "c3" && 1 <= pr[2] <= nT
            C[pr[2]] = Float64(cr.rhs)
            if duals !== nothing && duals isa AbstractVector && r <= length(duals)
                dv = duals[r]
                if dv isa Real && isfinite(dv)
                    lam0[pr[2]] = max(0.0, Float64(dv))
                end
            end
        end
    end
    finiteC = [C[t] < 1e17 for t in 1:nT]
    ysrc = nothing
    apr = get(raw_data, "aggregate_primal", nothing)
    if apr isa AbstractDict
        av = get(apr, "variables", nothing)
        if av isa AbstractDict
            ysrc = av
        end
    end
    if ysrc === nothing
        rv = get(raw_data, "variables", nothing)
        if rv isa AbstractDict
            ysrc = rv
        end
    end
    ya = fill(0.5, nI, nT)
    if ysrc !== nothing
        for i in 1:nI, t in 1:nT
            yv = get(ysrc, "y_$(i)_$(t)", 0.0)
            ya[i, t] = yv isa Real ? clamp(Float64(yv), 0.0, 1.0) : 0.0
        end
    end
    sf = [sc[i, t] * (1.1 - 0.2 * ya[i, t]) for i in 1:nI, t in 1:nT]

    function ww_item(i::Int, lamv::Vector{Float64})
        local F = fill(Inf, nT + 1)
        F[1] = 0.0
        local pred = fill(-1, nT + 1)
        for k in 1:nT
            if d[i, k] <= 1e-12 && F[k] < F[k + 1]
                F[k + 1] = F[k]; pred[k + 1] = 0
            end
            local Dm = 0.0
            local Hm = 0.0
            for t in k:-1:1
                Hm += hc[i, t] * Dm
                Dm += d[i, t]
                local cv = F[t] + sf[i, t] + (pc[i, t] + lamv[t]) * Dm + Hm
                if cv < F[k + 1]
                    F[k + 1] = cv; pred[k + 1] = t
                end
            end
        end
        local xr = zeros(nT)
        local kk2 = nT
        while kk2 >= 1
            local tt = pred[kk2 + 1]
            if tt <= 0
                kk2 -= 1
            else
                local sm = 0.0
                for u in tt:kk2
                    sm += d[i, u]
                end
                xr[tt] = sm
                kk2 = tt - 1
            end
        end
        return xr, F[nT + 1]
    end

    function plan_cost(X::Matrix{Float64})
        local tot = 0.0
        for i in 1:nI
            local acc = 0.0
            for t in 1:nT
                local xv = X[i, t]
                acc += xv - d[i, t]
                tot += pc[i, t] * xv + hc[i, t] * acc
                if xv > 1e-9
                    tot += sc[i, t]
                end
            end
        end
        return tot
    end

    function plan_ok(X::Matrix{Float64})
        for t in 1:nT
            local sl = 0.0
            for i in 1:nI
                if X[i, t] < -1e-9
                    return false
                end
                sl += X[i, t]
            end
            if sl > C[t] + 1e-6
                return false
            end
        end
        for i in 1:nI
            local acc = 0.0
            for t in 1:nT
                acc += X[i, t] - d[i, t]
                if acc < -1e-7
                    return false
                end
            end
            if abs(acc) > 1e-7
                return false
            end
        end
        return true
    end

    function repair!(X::Matrix{Float64}, lamv::Vector{Float64})
        local load = zeros(nT)
        for t in 1:nT, i in 1:nI
            load[t] += X[i, t]
        end
        for rep in 1:8
            for t in nT:-1:2
                local over = load[t] - C[t]
                while over > 1e-9
                    local bi = 0; local bs = Inf; local ba = 0.0
                    for i in 1:nI
                        local xv = X[i, t]
                        xv > 1e-9 || continue
                        local am = min(over, xv)
                        local cst = (hc[i, t - 1] + pc[i, t - 1] - pc[i, t] + lamv[t - 1] - lamv[t]) * am
                        if X[i, t - 1] <= 1e-9
                            cst += sc[i, t - 1]
                        end
                        if am >= xv - 1e-9
                            cst -= sc[i, t]
                        end
                        local sco = cst / am
                        if sco < bs
                            bs = sco; bi = i; ba = am
                        end
                    end
                    bi == 0 && break
                    X[bi, t] -= ba; X[bi, t - 1] += ba
                    if X[bi, t] < 1e-9
                        X[bi, t] = 0.0
                    end
                    load[t] -= ba; load[t - 1] += ba; over -= ba
                end
            end
            if load[1] <= C[1] + 1e-9
                break
            end
            local Iv = zeros(nI, nT)
            for i in 1:nI
                local acc = 0.0
                for t in 1:nT
                    acc += X[i, t] - d[i, t]
                    Iv[i, t] = acc
                end
            end
            local moved = false
            for t in 1:(nT - 1)
                local over = load[t] - C[t]
                while over > 1e-9
                    local bi = 0; local bs = Inf; local ba = 0.0
                    for i in 1:nI
                        local xv = X[i, t]
                        (xv > 1e-9 && Iv[i, t] > 1e-9) || continue
                        local am = min(over, xv, Iv[i, t])
                        local cst = (-hc[i, t] + pc[i, t + 1] - pc[i, t] + lamv[t + 1] - lamv[t]) * am
                        if X[i, t + 1] <= 1e-9
                            cst += sc[i, t + 1]
                        end
                        if am >= xv - 1e-9
                            cst -= sc[i, t]
                        end
                        local sco = cst / am
                        if sco < bs
                            bs = sco; bi = i; ba = am
                        end
                    end
                    bi == 0 && break
                    X[bi, t] -= ba; X[bi, t + 1] += ba
                    if X[bi, t] < 1e-9
                        X[bi, t] = 0.0
                    end
                    Iv[bi, t] -= ba
                    load[t] -= ba; load[t + 1] += ba; over -= ba
                    moved = true
                end
            end
            moved || break
        end
        return plan_ok(X)
    end

    lamv = copy(lam0)
    bestX = zeros(nI, nT)
    best_cost = Inf
    have_best = false
    theta = 0.5
    noimp = 0
    it = 0
    nfeas = 0
    first_cost = Inf
    loop_deadline = t_start + 0.15 * budget
    maxit = 1000
    gvec = zeros(nT)
    while true
        it += 1
        Xw = zeros(nI, nT)
        Lval = 0.0
        for i in 1:nI
            xr, ci = ww_item(i, lamv)
            for t in 1:nT
                Xw[i, t] = xr[t]
            end
            Lval += ci
        end
        for t in 1:nT
            gvec[t] = 0.0
            if finiteC[t]
                sl = 0.0
                for i in 1:nI
                    sl += Xw[i, t]
                end
                gvec[t] = sl - C[t]
                Lval -= lamv[t] * C[t]
            end
        end
        Xr = copy(Xw)
        okr = repair!(Xr, lamv)
        if okr
            nfeas += 1
            cst = plan_cost(Xr)
            if it == 1
                first_cost = cst
            end
            if cst < best_cost - 1e-9
                best_cost = cst; bestX = Xr; have_best = true; noimp = 0
            else
                noimp += 1
            end
        else
            noimp += 1
        end
        if time() > loop_deadline || it >= maxit
            break
        end
        gn = 0.0
        for t in 1:nT
            if lamv[t] <= 0.0 && gvec[t] < 0.0
                gvec[t] = 0.0
            end
            gn += gvec[t]^2
        end
        if gn < 1e-9
            break
        end
        gap = have_best ? best_cost - Lval : 0.05 * abs(Lval) + 1.0
        if gap <= 0.0
            gap = 0.01 * abs(Lval) + 1.0
        end
        stp = theta * gap / gn
        for t in 1:nT
            lamv[t] = max(0.0, lamv[t] + stp * gvec[t])
        end
        if noimp >= 10
            theta *= 0.5; noimp = 0
        end
        if theta < 1e-4
            break
        end
    end
    used_fallback = false
    if !have_best
        Xl = copy(d)
        okl = repair!(Xl, lam0)
        bestX = Xl
        used_fallback = true
        best_cost = plan_cost(Xl)
    end
    vars = Dict{String,Float64}()
    for vn in vnames
        vars[vn] = 0.0
    end
    for i in 1:nI
        k0 = "Inv_$(i)_0"
        if haskey(vars, k0)
            vars[k0] = 0.0
        end
        acc = 0.0
        for t in 1:nT
            xv = max(0.0, bestX[i, t])
            acc += xv - d[i, t]
            if abs(acc) < 1e-7
                acc = 0.0
            end
            kx = "x_$(i)_$(t)"; ky = "y_$(i)_$(t)"; kv = "Inv_$(i)_$(t)"
            if haskey(vars, kx)
                vars[kx] = xv
            end
            if haskey(vars, ky)
                vars[ky] = xv > 1e-9 ? 1.0 : 0.0
            end
            if haskey(vars, kv)
                vars[kv] = max(0.0, acc)
            end
        end
    end
    diag = Dict{String,Any}("iterations" => it, "n_feasible" => nfeas, "best_cost" => (isfinite(best_cost) ? best_cost : -1.0), "first_cost" => (isfinite(first_cost) ? first_cost : -1.0), "fallback" => used_fallback)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    if haskey(primal_cfg, "max_runtime_sec") && primal_cfg["max_runtime_sec"] isa Real
        budget = Float64(primal_cfg["max_runtime_sec"])
    end
    deadline = t_start + 0.8 * budget
    orig = lr.original
    vnames = [string(v) for v in orig.variable_names]
    fs = Dict{String,Float64}()
    for (kx, vx) in feasible_solution
        fs[string(kx)] = Float64(vx)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("improved" => false))
    function pname(s::AbstractString)
        local parts = split(s, '_')
        if length(parts) == 3
            local a1 = tryparse(Int, parts[2]); local b1 = tryparse(Int, parts[3])
            if a1 === nothing || b1 === nothing
                return ("", -1, -1)
            end
            return (String(parts[1]), a1, b1)
        elseif length(parts) == 2
            local a2 = tryparse(Int, parts[2])
            if a2 === nothing
                return ("", -1, -1)
            end
            return (String(parts[1]), a2, -1)
        end
        return ("", -1, -1)
    end
    mi = 0; mt = 0
    for vn in vnames
        pr = pname(vn)
        if (pr[1] == "x" || pr[1] == "y") && pr[2] > 0 && pr[3] > 0
            mi = max(mi, pr[2]); mt = max(mt, pr[3])
        end
    end
    nI = mi; nT = mt
    if nI == 0 || nT == 0
        return fallback
    end
    objterms = Tuple{String,Float64}[]
    pc = zeros(nI, nT); hc = zeros(nI, nT); sc = zeros(nI, nT)
    for (vr, cf) in objective_function(orig.model).terms
        nm = name(vr)
        push!(objterms, (nm, Float64(cf)))
        pr = pname(nm)
        if 1 <= pr[2] <= nI && 1 <= pr[3] <= nT
            if pr[1] == "x"
                pc[pr[2], pr[3]] += cf
            elseif pr[1] == "y"
                sc[pr[2], pr[3]] += cf
            elseif pr[1] == "Inv"
                hc[pr[2], pr[3]] += cf
            end
        end
    end
    d = zeros(nI, nT)
    for cr in orig.constraint_data
        pr = pname(string(cr.name))
        if pr[1] == "c2" && 1 <= pr[2] <= nI && 1 <= pr[3] <= nT
            d[pr[2], pr[3]] = Float64(cr.rhs)
        end
    end
    C = fill(1e18, nT)
    for cr in lr.relaxed_data
        pr = pname(string(cr.name))
        if pr[1] == "c3" && 1 <= pr[2] <= nT
            C[pr[2]] = Float64(cr.rhs)
        end
    end
    X = zeros(nI, nT)
    for i in 1:nI, t in 1:nT
        X[i, t] = max(0.0, get(fs, "x_$(i)_$(t)", 0.0))
    end
    load = zeros(nT)
    for t in 1:nT, i in 1:nI
        load[t] += X[i, t]
    end
    HP = zeros(nI, nT + 1)
    for i in 1:nI, t in 1:nT
        HP[i, t + 1] = HP[i, t] + hc[i, t]
    end
    nonneg = all(pc .>= 0.0) && all(hc .>= 0.0) && all(sc .>= 0.0)

    function item_cost(i::Int, xr::Vector{Float64})
        local tot = 0.0
        local acc = 0.0
        for t in 1:nT
            acc += xr[t] - d[i, t]
            tot += pc[i, t] * xr[t] + hc[i, t] * acc
            if xr[t] > 1e-9
                tot += sc[i, t]
            end
        end
        return tot
    end

    function plan_valid(i::Int, plan::Vector{Float64}, Rv::Vector{Float64})
        local acc = 0.0
        for t in 1:nT
            if plan[t] < -1e-9 || plan[t] > Rv[t] + 1e-7
                return false
            end
            acc += plan[t] - d[i, t]
            if acc < -1e-7
                return false
            end
        end
        return abs(acc) <= 1e-7
    end

    function fill_back(i::Int, R::Vector{Float64}, Pp::Vector{Float64}, t::Int, E0::Float64, Pout)
        local E = E0
        local cv = 0.0
        for pass in 1:2
            E <= 1e-9 && break
            for u in (t - 1):-1:1
                local isset = Pp[u] > 1e-9
                if (pass == 1) != isset
                    continue
                end
                local avail = R[u] - Pp[u]
                avail <= 1e-9 && continue
                local am = min(avail, E)
                cv += am * (pc[i, u] + HP[i, t] - HP[i, u])
                if pass == 2
                    cv += sc[i, u]
                end
                if Pout !== nothing
                    Pout[u] += am
                end
                E -= am
                E <= 1e-9 && break
            end
        end
        return cv, E
    end

    function cap_dp(i::Int, R::Vector{Float64})
        local F = fill(Inf, nT + 1)
        F[1] = 0.0
        local P = Vector{Vector{Float64}}(undef, nT + 1)
        P[1] = zeros(nT)
        for k in 1:nT
            local bestc = Inf; local bt = -1; local bD = 0.0
            if d[i, k] <= 1e-12 && isfinite(F[k])
                bestc = F[k]; bt = 0
            end
            local Dm = 0.0; local Hm = 0.0
            for t in k:-1:1
                Hm += hc[i, t] * Dm
                Dm += d[i, t]
                isfinite(F[t]) || continue
                if nonneg && F[t] + Hm >= bestc
                    continue
                end
                local q = min(Dm, max(R[t], 0.0))
                local cv = F[t] + Hm + pc[i, t] * q + (q > 1e-9 ? sc[i, t] : 0.0)
                local E = Dm - q
                if E > 1e-9
                    local fc, rem = fill_back(i, R, P[t], t, E, nothing)
                    if rem > 1e-9
                        continue
                    end
                    cv += fc
                end
                if cv < bestc
                    bestc = cv; bt = t; bD = Dm
                end
            end
            F[k + 1] = bestc
            if bt > 0
                local Pn = copy(P[bt])
                local q2 = min(bD, max(R[bt], 0.0))
                Pn[bt] += q2
                local E2 = bD - q2
                if E2 > 1e-9
                    fill_back(i, R, P[bt], bt, E2, Pn)
                end
                P[k + 1] = Pn
            elseif bt == 0
                P[k + 1] = P[k]
            else
                P[k + 1] = P[k]
            end
        end
        return F[nT + 1], P[nT + 1]
    end

    costs = [item_cost(i, X[i, :]) for i in 1:nI]
    R = zeros(nT)
    tflag = Ref(false)
    function full_sweep()
        local acc_n = 0
        local order = sortperm(costs, rev=true)
        for i in order
            if time() > deadline
                tflag[] = true
                break
            end
            for t in 1:nT
                R[t] = C[t] - (load[t] - X[i, t])
            end
            local nc, plan = cap_dp(i, R)
            isfinite(nc) || continue
            local truec = item_cost(i, plan)
            if truec < costs[i] - 1e-6 && plan_valid(i, plan, R)
                for t in 1:nT
                    load[t] += plan[t] - X[i, t]
                    X[i, t] = plan[t]
                end
                costs[i] = truec
                acc_n += 1
            end
        end
        return acc_n
    end
    sweeps = 0
    nacc = 0
    while !tflag[]
        sweeps += 1
        na = full_sweep()
        nacc += na
        na > 0 || break
    end
    rs = Ref(UInt64(0x9E3779B97F4A7C15))
    function nextr(n::Int)
        rs[] = rs[] * UInt64(0x5851F42D4C957F2D) + UInt64(0x14057B7EF767814F)
        return Int((rs[] >> 33) % UInt64(n)) + 1
    end
    nils = 0; nacc_ils = 0; nimp_ils = 0
    tight = Int[]
    cand = Int[]
    while !tflag[]
        if time() > deadline
            break
        end
        nils += 1
        if nils % 150 == 0
            nacc += full_sweep()
            tflag[] && break
        end
        empty!(tight)
        for t in 1:nT
            if load[t] >= 0.95 * C[t]
                push!(tight, t)
            end
        end
        ts = isempty(tight) ? nextr(nT) : tight[nextr(length(tight))]
        empty!(cand)
        lo = max(1, ts - 1); hi = min(nT, ts + 1)
        for i in 1:nI
            for u in lo:hi
                if X[i, u] > 1e-9
                    push!(cand, i)
                    break
                end
            end
        end
        length(cand) >= 1 || continue
        for a in length(cand):-1:2
            b = nextr(a)
            cand[a], cand[b] = cand[b], cand[a]
        end
        k = min(length(cand), 1 + nextr(5))
        sel = cand[1:k]
        oldrows = X[sel, :]
        oldload = copy(load)
        oldc = costs[sel]
        oldsum = sum(oldc)
        for i in sel
            for t in 1:nT
                load[t] -= X[i, t]
                X[i, t] = 0.0
            end
        end
        okm = true
        for (idx, i) in enumerate(sel)
            for t in 1:nT
                R[t] = C[t] - load[t]
            end
            if idx == 1
                fu = 0
                if oldrows[1, ts] > 1e-9
                    fu = ts
                else
                    for u in lo:hi
                        if oldrows[1, u] > 1e-9
                            fu = u
                            break
                        end
                    end
                end
                if fu > 0
                    R[fu] = 0.0
                end
            end
            nc, plan = cap_dp(i, R)
            if !isfinite(nc) || !plan_valid(i, plan, R)
                okm = false
                break
            end
            for t in 1:nT
                X[i, t] = plan[t]
                load[t] += plan[t]
            end
            costs[i] = item_cost(i, plan)
        end
        if okm
            for pass in 1:3
                chg = false
                for i in sel
                    for t in 1:nT
                        R[t] = C[t] - (load[t] - X[i, t])
                    end
                    nc, plan = cap_dp(i, R)
                    isfinite(nc) || continue
                    plan_valid(i, plan, R) || continue
                    tc = item_cost(i, plan)
                    if tc < costs[i] - 1e-6
                        for t in 1:nT
                            load[t] += plan[t] - X[i, t]
                            X[i, t] = plan[t]
                        end
                        costs[i] = tc
                        chg = true
                    end
                end
                chg || break
            end
        end
        newsum = Inf
        if okm
            newsum = 0.0
            for i in sel
                newsum += costs[i]
            end
        end
        if !okm || newsum > oldsum + 1e-9
            for (idx, i) in enumerate(sel)
                for t in 1:nT
                    X[i, t] = oldrows[idx, t]
                end
                costs[i] = oldc[idx]
            end
            for t in 1:nT
                load[t] = oldload[t]
            end
        else
            nacc_ils += 1
            if newsum < oldsum - 1e-6
                nimp_ils += 1
            end
        end
    end
    okall = true
    for t in 1:nT
        sl = 0.0
        for i in 1:nI
            if X[i, t] < -1e-9
                okall = false
            end
            sl += X[i, t]
        end
        if sl > C[t] + 1e-6
            okall = false
        end
    end
    if !okall
        return fallback
    end
    vars = Dict{String,Float64}()
    for vn in vnames
        vars[vn] = get(fs, vn, 0.0)
    end
    for i in 1:nI
        k0 = "Inv_$(i)_0"
        if haskey(vars, k0)
            vars[k0] = 0.0
        end
        acc = 0.0
        for t in 1:nT
            xv = max(0.0, X[i, t])
            acc += xv - d[i, t]
            if abs(acc) < 1e-7
                acc = 0.0
            end
            if acc < 0.0
                return fallback
            end
            kx = "x_$(i)_$(t)"; ky = "y_$(i)_$(t)"; kv = "Inv_$(i)_$(t)"
            if haskey(vars, kx)
                vars[kx] = xv
            end
            if haskey(vars, ky)
                vars[ky] = xv > 1e-9 ? 1.0 : 0.0
            end
            if haskey(vars, kv)
                vars[kv] = acc
            end
        end
        if abs(acc) > 1e-7
            return fallback
        end
    end
    oldobj = 0.0
    newobj = 0.0
    for (nm, cf) in objterms
        oldobj += cf * get(fs, nm, 0.0)
        newobj += cf * get(vars, nm, 0.0)
    end
    if newobj < oldobj - 1e-6
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("improved" => true, "sweeps" => sweeps, "accepted" => nacc, "ils_iters" => nils, "ils_acc" => nacc_ils, "ils_imp" => nimp_ils, "old_obj" => oldobj, "new_obj" => newobj))
    end
    return fallback
end