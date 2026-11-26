function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    m = lr.original.model
    vnames = lr.original.variable_names
    EPS = 1e-7
    function parse_name(nm::AbstractString)
        parts = split(nm, '_')
        length(parts) == 3 || return (0, 0, 0)
        k = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : (parts[1] == "Inv" ? 3 : 0))
        k == 0 && return (0, 0, 0)
        i = tryparse(Int, parts[2]); t = tryparse(Int, parts[3])
        (i === nothing || t === nothing) && return (0, 0, 0)
        return (k, i, t)
    end
    vinfo = Dict{VariableRef,NTuple{3,Int}}()
    nI0 = 0; nT0 = 0
    for v in all_variables(m)
        k, i, t = parse_name(name(v))
        if k > 0
            vinfo[v] = (k, i, t)
            if k != 3
                nI0 = max(nI0, i); nT0 = max(nT0, t)
            end
        end
    end
    nI = nI0; nT = nT0
    P = zeros(nI, nT); S = zeros(nI, nT); H = zeros(nI, nT + 1)
    for (v, c) in objective_function(m).terms
        haskey(vinfo, v) || continue
        k, i, t = vinfo[v]
        if k == 1
            P[i, t] += c
        elseif k == 2
            S[i, t] += c
        elseif 0 <= t <= nT && 1 <= i <= nI
            H[i, t + 1] += c
        end
    end
    Dm = zeros(nI, nT); Cap = fill(Inf, nT); Mb = fill(Inf, nI, nT)
    for (F, Sx) in list_of_constraint_types(m)
        F == AffExpr || continue
        isEq = Sx == MOI.EqualTo{Float64}
        isLe = Sx == MOI.LessThan{Float64}
        (isEq || isLe) || continue
        for cref in all_constraints(m, F, Sx)
            co = constraint_object(cref)
            f = co.func
            rhs = MOI.constant(co.set) - f.constant
            nx = 0; ny = 0; nv = 0; xi = 0; xt = 0; cx = 0.0; cy = 0.0
            for (v, c) in f.terms
                nv += 1
                haskey(vinfo, v) || continue
                k, i, t = vinfo[v]
                if k == 1
                    nx += 1
                    if nx == 1
                        xi = i; xt = t; cx = c
                    end
                elseif k == 2
                    ny += 1; cy = c
                end
            end
            if isEq && nx == 1 && ny == 0 && abs(cx) > 1e-12
                Dm[xi, xt] = rhs / cx
            elseif isLe && nx >= 1 && ny == 0 && nx == nv && abs(cx) > 1e-12
                Cap[xt] = min(Cap[xt], rhs / cx)
            elseif isLe && nx == 1 && ny == 1 && cx > 1e-12 && cy < 0
                Mb[xi, xt] = min(Mb[xi, xt], -cy / cx)
            end
        end
    end
    for i in 1:nI, t in 1:nT
        r = round(Dm[i, t])
        if abs(Dm[i, t] - r) < 1e-9
            Dm[i, t] = r
        end
    end
    Hp = zeros(nI, nT + 1)
    for i in 1:nI, t in 1:nT
        Hp[i, t + 1] = Hp[i, t] + H[i, t + 1]
    end
    function compute_inv!(InvM, X)
        for i in 1:nI
            InvM[i, 1] = 0.0
            acc = 0.0
            for t in 1:nT
                acc += X[i, t] - Dm[i, t]
                InvM[i, t + 1] = acc
            end
        end
        return InvM
    end
    function plan_cost(X)
        tot = 0.0
        for i in 1:nI
            inv = 0.0
            for t in 1:nT
                x = X[i, t]
                tot += P[i, t] * x + (x > EPS ? S[i, t] : 0.0)
                inv += x - Dm[i, t]
                tot += H[i, t + 1] * inv
            end
        end
        return tot
    end
    function plan_feasible(X)
        for t in 1:nT
            ld = 0.0
            for i in 1:nI
                ld += X[i, t]
            end
            ld > Cap[t] + 1e-6 && return false
        end
        for i in 1:nI
            inv = 0.0
            for t in 1:nT
                x = X[i, t]
                (x < -1e-9 || x > Mb[i, t] + 1e-6) && return false
                inv += x - Dm[i, t]
                inv < -1e-6 && return false
            end
            abs(inv) > 1e-6 && return false
        end
        return true
    end
    function repair(X0, mode::Int)
        X = copy(X0)
        load = zeros(nT)
        for t in 1:nT, i in 1:nI
            load[t] += X[i, t]
        end
        InvM = zeros(nI, nT + 1)
        compute_inv!(InvM, X)
        for t in nT:-1:1
            ex = load[t] - Cap[t]
            guard = 0
            while ex > 1e-9
                guard += 1
                guard > 4 * nI * nT + 10 && break
                bs = Inf; bi = 0; bu = 0; bq = 0.0
                for i in 1:nI
                    xit = X[i, t]
                    xit <= EPS && continue
                    for u in (t - 1):-1:1
                        sl = Cap[u] - load[u]
                        sl <= EPS && continue
                        q = min(ex, xit, sl)
                        sc = 0.0
                        if mode == 1
                            delta = q * (Hp[i, t] - Hp[i, u]) + (P[i, u] - P[i, t]) * q + (X[i, u] <= EPS ? S[i, u] : 0.0) - (q >= xit - EPS ? S[i, t] : 0.0)
                            sc = delta / q
                        else
                            sc = Float64(t - u)
                        end
                        if sc < bs - 1e-12
                            bs = sc; bi = i; bu = u; bq = q
                        end
                    end
                    mn = Inf
                    for u in (t + 1):nT
                        mn = min(mn, InvM[i, u])
                        mn <= EPS && break
                        sl = Cap[u] - load[u]
                        sl <= EPS && continue
                        q = min(ex, xit, sl, mn)
                        sc = 0.0
                        if mode == 1
                            delta = -q * (Hp[i, u] - Hp[i, t]) + (P[i, u] - P[i, t]) * q + (X[i, u] <= EPS ? S[i, u] : 0.0) - (q >= xit - EPS ? S[i, t] : 0.0)
                            sc = delta / q
                        else
                            sc = Float64(nT + u - t)
                        end
                        if sc < bs - 1e-12
                            bs = sc; bi = i; bu = u; bq = q
                        end
                    end
                end
                bi == 0 && break
                X[bi, t] -= bq
                if abs(X[bi, t]) < 1e-9
                    X[bi, t] = 0.0
                end
                X[bi, bu] += bq
                load[t] -= bq; load[bu] += bq
                ex -= bq
                if bu < t
                    for v in bu:(t - 1)
                        InvM[bi, v + 1] += bq
                    end
                else
                    for v in t:(bu - 1)
                        InvM[bi, v + 1] -= bq
                    end
                end
            end
        end
        return plan_feasible(X) ? X : nothing
    end
    function repair3(X0)
        X = copy(X0)
        load = zeros(nT)
        for t in 1:nT, i in 1:nI
            load[t] += X[i, t]
        end
        InvM = zeros(nI, nT + 1)
        compute_inv!(InvM, X)
        for t in 1:(nT - 1)
            ex = load[t] - Cap[t]
            guard = 0
            while ex > 1e-9
                guard += 1
                guard > 4 * nI + 10 && break
                bs = Inf; bi = 0; bq = 0.0
                for i in 1:nI
                    xit = X[i, t]
                    xit <= EPS && continue
                    iv = InvM[i, t + 1]
                    iv <= EPS && continue
                    room = Mb[i, t + 1] - X[i, t + 1]
                    room <= EPS && continue
                    q = min(ex, xit, iv, room)
                    delta = -H[i, t + 1] * q + (P[i, t + 1] - P[i, t]) * q + (X[i, t + 1] <= EPS ? S[i, t + 1] : 0.0) - (q >= xit - EPS ? S[i, t] : 0.0)
                    sc = delta / q
                    if sc < bs
                        bs = sc; bi = i; bq = q
                    end
                end
                bi == 0 && break
                X[bi, t] -= bq
                if abs(X[bi, t]) < 1e-9
                    X[bi, t] = 0.0
                end
                X[bi, t + 1] += bq
                load[t] -= bq; load[t + 1] += bq
                InvM[bi, t + 1] -= bq
                ex -= bq
            end
        end
        for t in nT:-1:2
            ex = load[t] - Cap[t]
            guard = 0
            while ex > 1e-9
                guard += 1
                guard > 4 * nI + 10 && break
                bs = Inf; bi = 0; bq = 0.0
                for i in 1:nI
                    xit = X[i, t]
                    xit <= EPS && continue
                    room = Mb[i, t - 1] - X[i, t - 1]
                    room <= EPS && continue
                    q = min(ex, xit, room)
                    delta = H[i, t] * q + (P[i, t - 1] - P[i, t]) * q + (X[i, t - 1] <= EPS ? S[i, t - 1] : 0.0) - (q >= xit - EPS ? S[i, t] : 0.0)
                    sc = delta / q
                    if sc < bs
                        bs = sc; bi = i; bq = q
                    end
                end
                bi == 0 && break
                X[bi, t] -= bq
                if abs(X[bi, t]) < 1e-9
                    X[bi, t] = 0.0
                end
                X[bi, t - 1] += bq
                load[t] -= bq; load[t - 1] += bq
                InvM[bi, t] += bq
                ex -= bq
            end
        end
        return plan_feasible(X) ? X : nothing
    end
    Dp = zeros(nT + 1); DHp = zeros(nT + 1); Fv = zeros(nT + 1); pred = zeros(Int, nT + 1)
    function ww!(xout, i, lam)
        Dp[1] = 0.0; DHp[1] = 0.0
        for v in 1:nT
            Dp[v + 1] = Dp[v] + Dm[i, v]
            DHp[v + 1] = DHp[v] + Dm[i, v] * Hp[i, v]
        end
        Fv[1] = 0.0
        for k in 1:nT
            best = Inf; bj = k
            for j in 1:k
                D = Dp[k + 1] - Dp[j]
                c = 0.0
                if D > EPS
                    D > Mb[i, j] + 1e-9 && continue
                    c = S[i, j] + (P[i, j] + lam[j]) * D + (DHp[k + 1] - DHp[j]) - Hp[i, j] * D
                end
                val = Fv[j] + c
                if val < best
                    best = val; bj = j
                end
            end
            Fv[k + 1] = best; pred[k + 1] = bj
        end
        for t in 1:nT
            xout[t] = 0.0
        end
        k = nT
        while k > 0
            j = pred[k + 1]
            D = Dp[k + 1] - Dp[j]
            xout[j] = D > EPS ? D : 0.0
            k = j - 1
        end
        return Fv[nT + 1]
    end
    function build_output(X, diag)
        InvM = zeros(nI, nT + 1)
        compute_inv!(InvM, X)
        vals = Dict{String,Float64}()
        for nm in vnames
            k, i, t = parse_name(nm)
            val = 0.0
            if k == 1 && 1 <= i <= nI && 1 <= t <= nT
                val = max(0.0, X[i, t])
            elseif k == 2 && 1 <= i <= nI && 1 <= t <= nT
                val = X[i, t] > EPS ? 1.0 : 0.0
            elseif k == 3 && 1 <= i <= nI && 0 <= t <= nT
                val = max(0.0, InvM[i, t + 1])
            else
                vr = variable_by_name(m, nm)
                if vr !== nothing
                    if has_lower_bound(vr)
                        val = max(val, lower_bound(vr))
                    end
                    if has_upper_bound(vr)
                        val = min(val, upper_bound(vr))
                    end
                end
            end
            vals[nm] = val
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
    end
    if nI == 0 || nT == 0
        return build_output(zeros(max(nI, 1), max(nT, 1)), Dict{String,Any}("note" => "empty"))
    end
    X_lfl = copy(Dm)
    best_X = nothing
    best_cost = Inf
    for cand in (repair3(X_lfl), repair(X_lfl, 1), repair(X_lfl, 2))
        if cand !== nothing
            c = plan_cost(cand)
            if c < best_cost
                best_cost = c; best_X = cand
            end
        end
    end
    if best_X === nothing
        best_X = X_lfl
        best_cost = plan_cost(best_X)
    end
    lfl_cost = best_cost
    lam = zeros(nT); Xd = zeros(nI, nT); xrow = zeros(nT); g = zeros(nT)
    bestL = -Inf; theta = 2.0; noimp = 0; iters = 0; nfail = 0
    rec_deadline = t0 + 0.35 * budget
    while time() < rec_deadline
        iters += 1
        L = 0.0
        for i in 1:nI
            L += ww!(xrow, i, lam)
            for t in 1:nT
                Xd[i, t] = xrow[t]
            end
        end
        for t in 1:nT
            if isfinite(Cap[t])
                L -= lam[t] * Cap[t]
            end
        end
        if L > bestL + 1e-9
            bestL = L; noimp = 0
        else
            noimp += 1
            if noimp >= 10
                theta *= 0.5; noimp = 0
            end
        end
        time() >= rec_deadline && iters > 1 && break
        Xr = repair(Xd, 1)
        Xr3 = repair3(Xd)
        if Xr === nothing && Xr3 === nothing
            Xr = repair(Xd, 2)
            Xr === nothing && (nfail += 1)
        end
        for cand in (Xr, Xr3)
            if cand !== nothing
                c = plan_cost(cand)
                if c < best_cost - 1e-9
                    best_cost = c; best_X = cand
                end
            end
        end
        nrm = 0.0
        for t in 1:nT
            if isfinite(Cap[t])
                ld = 0.0
                for i in 1:nI
                    ld += Xd[i, t]
                end
                gt = ld - Cap[t]
                if lam[t] <= 0.0 && gt < 0.0
                    gt = 0.0
                end
                g[t] = gt
            else
                g[t] = 0.0
            end
            nrm += g[t]^2
        end
        nrm < 1e-12 && break
        gap = best_cost - L
        gap <= 1e-9 && break
        step = theta * gap / nrm
        for t in 1:nT
            lam[t] = max(0.0, lam[t] + step * g[t])
        end
        if theta < 1e-4
            theta = 1.0
        end
    end
    diag = Dict{String,Any}("iters" => iters, "lag_bound" => (isfinite(bestL) ? bestL : 0.0), "best_cost" => best_cost, "lfl_cost" => lfl_cost, "repair_fail" => nfail)
    return build_output(best_X, diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 15.0))
    m = lr.original.model
    vnames = lr.original.variable_names
    EPS = 1e-7
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution), "diagnostics" => Dict{String,Any}("improved" => false))
    function parse_name(nm::AbstractString)
        parts = split(nm, '_')
        length(parts) == 3 || return (0, 0, 0)
        k = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : (parts[1] == "Inv" ? 3 : 0))
        k == 0 && return (0, 0, 0)
        i = tryparse(Int, parts[2]); t = tryparse(Int, parts[3])
        (i === nothing || t === nothing) && return (0, 0, 0)
        return (k, i, t)
    end
    vinfo = Dict{VariableRef,NTuple{3,Int}}()
    nI0 = 0; nT0 = 0
    for v in all_variables(m)
        k, i, t = parse_name(name(v))
        if k > 0
            vinfo[v] = (k, i, t)
            if k != 3
                nI0 = max(nI0, i); nT0 = max(nT0, t)
            end
        end
    end
    nI = nI0; nT = nT0
    (nI == 0 || nT == 0) && return fallback
    P = zeros(nI, nT); S = zeros(nI, nT); H = zeros(nI, nT + 1)
    fobj = 0.0
    ofn = objective_function(m)
    for (v, c) in ofn.terms
        fobj += c * Float64(get(feasible_solution, name(v), 0.0))
        haskey(vinfo, v) || continue
        k, i, t = vinfo[v]
        if k == 1
            P[i, t] += c
        elseif k == 2
            S[i, t] += c
        elseif 0 <= t <= nT && 1 <= i <= nI
            H[i, t + 1] += c
        end
    end
    Dm = zeros(nI, nT); Cap = fill(Inf, nT); Mb = fill(Inf, nI, nT)
    for (F, Sx) in list_of_constraint_types(m)
        F == AffExpr || continue
        isEq = Sx == MOI.EqualTo{Float64}
        isLe = Sx == MOI.LessThan{Float64}
        (isEq || isLe) || continue
        for cref in all_constraints(m, F, Sx)
            co = constraint_object(cref)
            f = co.func
            rhs = MOI.constant(co.set) - f.constant
            nx = 0; ny = 0; nv = 0; xi = 0; xt = 0; cx = 0.0; cy = 0.0
            for (v, c) in f.terms
                nv += 1
                haskey(vinfo, v) || continue
                k, i, t = vinfo[v]
                if k == 1
                    nx += 1
                    if nx == 1
                        xi = i; xt = t; cx = c
                    end
                elseif k == 2
                    ny += 1; cy = c
                end
            end
            if isEq && nx == 1 && ny == 0 && abs(cx) > 1e-12
                Dm[xi, xt] = rhs / cx
            elseif isLe && nx >= 1 && ny == 0 && nx == nv && abs(cx) > 1e-12
                Cap[xt] = min(Cap[xt], rhs / cx)
            elseif isLe && nx == 1 && ny == 1 && cx > 1e-12 && cy < 0
                Mb[xi, xt] = min(Mb[xi, xt], -cy / cx)
            end
        end
    end
    for i in 1:nI, t in 1:nT
        r = round(Dm[i, t])
        if abs(Dm[i, t] - r) < 1e-9
            Dm[i, t] = r
        end
    end
    Hp = zeros(nI, nT + 1)
    for i in 1:nI, t in 1:nT
        Hp[i, t + 1] = Hp[i, t] + H[i, t + 1]
    end
    totD = [sum(Dm[i, t] for t in 1:nT) for i in 1:nI]
    X = zeros(nI, nT)
    for (nm, v) in feasible_solution
        k, i, t = parse_name(String(nm))
        if k == 1 && 1 <= i <= nI && 1 <= t <= nT
            X[i, t] = Float64(v)
        end
    end
    load = zeros(nT)
    for t in 1:nT, i in 1:nI
        load[t] += X[i, t]
    end
    function compute_inv!(InvM, Xm)
        for i in 1:nI
            InvM[i, 1] = 0.0
            acc = 0.0
            for t in 1:nT
                acc += Xm[i, t] - Dm[i, t]
                InvM[i, t + 1] = acc
            end
        end
        return InvM
    end
    function plan_cost(Xm)
        tot = 0.0
        for i in 1:nI
            inv = 0.0
            for t in 1:nT
                x = Xm[i, t]
                tot += P[i, t] * x + (x > EPS ? S[i, t] : 0.0)
                inv += x - Dm[i, t]
                tot += H[i, t + 1] * inv
            end
        end
        return tot
    end
    function plan_feasible(Xm)
        for t in 1:nT
            ld = 0.0
            for i in 1:nI
                ld += Xm[i, t]
            end
            ld > Cap[t] + 1e-6 && return false
        end
        for i in 1:nI
            inv = 0.0
            for t in 1:nT
                x = Xm[i, t]
                (x < -1e-9 || x > Mb[i, t] + 1e-6) && return false
                inv += x - Dm[i, t]
                inv < -1e-6 && return false
            end
            abs(inv) > 1e-6 && return false
        end
        return true
    end
    function item_cost_row(i)
        tot = 0.0; inv = 0.0
        for t in 1:nT
            x = X[i, t]
            tot += P[i, t] * x + (x > EPS ? S[i, t] : 0.0)
            inv += x - Dm[i, t]
            inv < -1e-6 && return Inf
            tot += H[i, t + 1] * inv
        end
        abs(inv) > 1e-6 && return Inf
        return tot
    end
    function item_cost_vec(i, xv)
        tot = 0.0; inv = 0.0
        for t in 1:nT
            x = xv[t]
            tot += P[i, t] * x + (x > EPS ? S[i, t] : 0.0)
            inv += x - Dm[i, t]
            inv < -1e-6 && return Inf
            tot += H[i, t + 1] * inv
        end
        abs(inv) > 1e-6 && return Inf
        return tot
    end
    function residual!(R, i)
        for t in 1:nT
            other = load[t] - X[i, t]
            r = isfinite(Cap[t]) ? Cap[t] - other : totD[i]
            r = min(r, totD[i], Mb[i, t])
            R[t] = max(0.0, r)
        end
        return R
    end
    isint = all(v -> v == round(v) && v >= 0, Dm)
    maxD = isint ? Int(round(maximum(totD))) : 0
    use_int = isint && (maxD + 1) * nT <= 15_000_000
    BIG = 1e30; HALF = 1e29
    choice = use_int ? Matrix{Int32}(undef, maxD + 1, nT) : Matrix{Int32}(undef, 1, 1)
    fprev = zeros(maxD + 2); fcur = zeros(maxD + 2); dq = zeros(Int, maxD + 3)
    dI = zeros(Int, nT); ImaxV = zeros(Int, nT + 1)
    function item_dp_int!(xout, i, R, sfac)
        for t in 1:nT
            dI[t] = Int(Dm[i, t])
        end
        ImaxV[nT + 1] = 0
        for t in nT:-1:1
            ImaxV[t] = ImaxV[t + 1] + dI[t]
        end
        I0 = ImaxV[1]
        for lev in 0:I0
            fprev[lev + 1] = BIG
        end
        fprev[1] = 0.0
        for t in 1:nT
            dt = dI[t]
            Rt = max(0, floor(Int, R[t] + 1e-6))
            c = P[i, t]; ht = H[i, t + 1]; st = S[i, t] * sfac
            Im = ImaxV[t + 1]
            head = 1; tail = 0; nextJ = 0
            for lev in 0:Im
                J0 = lev + dt
                best = fprev[J0 + 1]; bx = 0
                if Rt >= 1 && J0 >= 1
                    hiJ = J0 - 1
                    loJ = max(0, J0 - Rt)
                    while nextJ <= hiJ
                        gv = fprev[nextJ + 1] - c * nextJ
                        while tail >= head && fprev[dq[tail] + 1] - c * dq[tail] >= gv
                            tail -= 1
                        end
                        tail += 1; dq[tail] = nextJ; nextJ += 1
                    end
                    while tail >= head && dq[head] < loJ
                        head += 1
                    end
                    if tail >= head
                        J = dq[head]
                        val = fprev[J + 1] + st + c * (J0 - J)
                        if val < best
                            best = val; bx = J0 - J
                        end
                    end
                end
                if best >= HALF
                    fcur[lev + 1] = BIG
                else
                    fcur[lev + 1] = best + ht * lev
                end
                choice[lev + 1, t] = Int32(bx)
            end
            for lev in 0:Im
                fprev[lev + 1] = fcur[lev + 1]
            end
        end
        fprev[1] >= HALF && return Inf
        lev = 0
        for t in nT:-1:1
            xv = Int(choice[lev + 1, t])
            xout[t] = Float64(xv)
            lev = lev + dI[t] - xv
        end
        return fprev[1]
    end
    Dp = zeros(nT + 1); DHp = zeros(nT + 1); Fv = zeros(nT + 1); pred = zeros(Int, nT + 1)
    function item_ww_cap!(xout, i, R, sfac)
        Dp[1] = 0.0; DHp[1] = 0.0
        for v in 1:nT
            Dp[v + 1] = Dp[v] + Dm[i, v]
            DHp[v + 1] = DHp[v] + Dm[i, v] * Hp[i, v]
        end
        Fv[1] = 0.0
        for k in 1:nT
            best = Inf; bj = 0
            for j in 1:k
                isfinite(Fv[j]) || continue
                D = Dp[k + 1] - Dp[j]
                c = 0.0
                if D > EPS
                    D > R[j] + 1e-9 && continue
                    c = S[i, j] * sfac + P[i, j] * D + (DHp[k + 1] - DHp[j]) - Hp[i, j] * D
                end
                val = Fv[j] + c
                if val < best
                    best = val; bj = j
                end
            end
            Fv[k + 1] = best; pred[k + 1] = bj
        end
        isfinite(Fv[nT + 1]) || return Inf
        for t in 1:nT
            xout[t] = 0.0
        end
        k = nT
        while k > 0
            j = pred[k + 1]
            j == 0 && return Inf
            D = Dp[k + 1] - Dp[j]
            xout[j] = D > EPS ? D : 0.0
            k = j - 1
        end
        return Fv[nT + 1]
    end
    order = sortperm([sum(S[i, t] for t in 1:nT) for i in 1:nI], rev=true)
    function merge_pass!()
        chg = false
        for i in order
            lastu = 0
            for t in 1:nT
                q = X[i, t]
                if q > EPS
                    if lastu > 0 && Cap[lastu] - load[lastu] >= q - 1e-9 && X[i, lastu] + q <= Mb[i, lastu] + 1e-9
                        delta = -S[i, t] + q * (Hp[i, t] - Hp[i, lastu]) + (P[i, lastu] - P[i, t]) * q
                        if delta < -1e-7
                            X[i, lastu] += q; load[lastu] += q
                            X[i, t] = 0.0; load[t] -= q
                            chg = true
                            continue
                        end
                    end
                    lastu = t
                end
            end
        end
        return chg
    end
    function build_output(Xm, diag)
        InvM = zeros(nI, nT + 1)
        compute_inv!(InvM, Xm)
        vals = Dict{String,Float64}()
        for nm in vnames
            k, i, t = parse_name(nm)
            val = 0.0
            if k == 1 && 1 <= i <= nI && 1 <= t <= nT
                val = max(0.0, Xm[i, t])
            elseif k == 2 && 1 <= i <= nI && 1 <= t <= nT
                val = Xm[i, t] > EPS ? 1.0 : 0.0
            elseif k == 3 && 1 <= i <= nI && 0 <= t <= nT
                val = max(0.0, InvM[i, t + 1])
            else
                val = Float64(get(feasible_solution, nm, 0.0))
            end
            vals[nm] = val
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
    end
    base_cost = plan_cost(X)
    deadline = t0 + 0.9 * budget - 0.3
    xnew = zeros(nT); R = zeros(nT)
    ic = zeros(nI)
    for i in 1:nI
        ic[i] = item_cost_row(i)
    end
    function solve_item!(i, sfac)
        residual!(R, i)
        cn = use_int ? item_dp_int!(xnew, i, R, sfac) : item_ww_cap!(xnew, i, R, sfac)
        isfinite(cn) || return Inf
        for t in 1:nT
            (xnew[t] > R[t] + 1e-6 || xnew[t] < 0.0) && return Inf
        end
        return item_cost_vec(i, xnew)
    end
    function set_row!(i, cnew)
        for t in 1:nT
            load[t] += xnew[t] - X[i, t]
            X[i, t] = xnew[t]
        end
        ic[i] = cnew
        return nothing
    end
    function try_improve!(i)
        cnew = solve_item!(i, 1.0)
        if cnew < ic[i] - 1e-7
            set_row!(i, cnew)
            return true
        end
        return false
    end
    function full_descent!()
        anyimp = false
        imp = true
        while imp && time() < deadline
            imp = false
            for i in order
                time() >= deadline && break
                if try_improve!(i)
                    imp = true; anyimp = true
                end
            end
            if time() < deadline && merge_pass!()
                for i in 1:nI
                    ic[i] = item_cost_row(i)
                end
                imp = true; anyimp = true
            end
        end
        return anyimp
    end
    rs = Ref(UInt64(0x2545F4914F6CDD1D))
    function nextu()
        x = rs[]
        x = xor(x, x << 13)
        x = xor(x, x >> 7)
        x = xor(x, x << 17)
        rs[] = x
        return x
    end
    rnd(n::Int) = Int(nextu() % UInt64(max(n, 1))) + 1
    rand01() = Float64(nextu() >> 11) * 2.0^-53
    full_descent!()
    curc = sum(ic)
    Xb = copy(X); bestc = curc
    Xs = similar(X); loads = similar(load); ics = similar(ic)
    mark = falses(nI)
    sel = Int[]; cand = Int[]; aff = Int[]
    nils = 0; nacc = 0; nbest = 0; since = 0
    while time() < deadline
        nils += 1
        copyto!(Xs, X); copyto!(loads, load); copyto!(ics, ic); cs = curc
        tc = rnd(nT); w = rnd(4)
        empty!(cand)
        for i in 1:nI
            for u in max(1, tc - w):min(nT, tc + w)
                if X[i, u] > EPS
                    push!(cand, i); break
                end
            end
        end
        isempty(cand) && continue
        k = min(length(cand), 1 + rnd(4))
        for a in 1:k
            b = a + rnd(length(cand) - a + 1) - 1
            tmp = cand[a]; cand[a] = cand[b]; cand[b] = tmp
        end
        empty!(sel)
        for a in 1:k
            push!(sel, cand[a])
        end
        for i in sel
            for t in 1:nT
                load[t] -= X[i, t]; X[i, t] = 0.0
            end
            ic[i] = totD[i] > EPS ? Inf : 0.0
        end
        noisy = rnd(2) == 1
        ok = true
        for i in sel
            sf = noisy ? 0.5 + rand01() : 1.0
            cn = solve_item!(i, sf)
            if !isfinite(cn)
                ok = false; break
            end
            set_row!(i, cn)
        end
        if ok
            empty!(aff); fill!(mark, false)
            for i in sel
                mark[i] = true; push!(aff, i)
            end
            for t in 1:nT
                if load[t] < loads[t] - 0.5
                    for i in 1:nI
                        mark[i] && continue
                        for u in t:min(nT, t + 6)
                            if X[i, u] > EPS
                                mark[i] = true; push!(aff, i); break
                            end
                        end
                    end
                end
            end
            ns = length(sel)
            lim = ns + 8
            if length(aff) > lim
                for a in (ns + 1):lim
                    b = a + rnd(length(aff) - a + 1) - 1
                    tmp = aff[a]; aff[a] = aff[b]; aff[b] = tmp
                end
                resize!(aff, lim)
            end
            rounds = 0; imp = true
            while imp && rounds < 3 && time() < deadline
                imp = false; rounds += 1
                for i in aff
                    if try_improve!(i)
                        imp = true
                    end
                end
            end
            curc = sum(ic)
        end
        if !ok || !(curc <= cs + 1e-7)
            copyto!(X, Xs); copyto!(load, loads); copyto!(ic, ics); curc = cs
        else
            nacc += 1
            if curc < bestc - 1e-7
                copyto!(Xb, X); bestc = curc; nbest += 1; since = 0
            end
        end
        since += 1
        if since % 300 == 0 && time() < deadline
            full_descent!()
            curc = sum(ic)
            if curc < bestc - 1e-7
                copyto!(Xb, X); bestc = curc; nbest += 1; since = 0
            end
        end
    end
    newc = plan_cost(Xb)
    ref = min(base_cost, fobj)
    if newc < ref - 1e-6 && plan_feasible(Xb)
        return build_output(Xb, Dict{String,Any}("improved" => true, "ils_iters" => nils, "accepted" => nacc, "best_updates" => nbest, "cost" => newc, "start_cost" => ref))
    end
    return fallback
end