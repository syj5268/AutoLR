function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    model = lr.original.model
    vnames = lr.original.variable_names
    function pidx(s::AbstractString, pre::AbstractString)
        startswith(s, pre) || return Int[]
        rest = s[(length(pre)+1):end]
        out = Int[]
        isempty(rest) && return out
        for q in split(rest, '_')
            v = tryparse(Int, q)
            v === nothing && return Int[]
            push!(out, v)
        end
        return out
    end
    function build()
        n = 0
        N = 0
        for vn in vnames
            for pre in ("y_", "x_", "I_", "r_")
                id = pidx(vn, pre)
                if length(id) == 2
                    n = max(n, id[1]); N = max(N, id[2])
                end
            end
            id = pidx(vn, "alpha_")
            if length(id) == 1
                N = max(N, id[1])
            end
        end
        ok2(id) = length(id) == 2 && 1 <= id[1] <= n && 1 <= id[2] <= N
        f = zeros(n, N); pc = zeros(n, N); hh = zeros(n, N); phi = zeros(n, N)
        Cpr = zeros(N); zc = zeros(N, N)
        objf = objective_function(model)
        objc = Float64(objf.constant)
        objterms = Tuple{String,Float64}[]
        for (v, c) in objf.terms
            vn = name(v)
            cf = Float64(c)
            push!(objterms, (vn, cf))
            id = pidx(vn, "y_")
            if ok2(id); f[id[1], id[2]] += cf; continue; end
            id = pidx(vn, "x_")
            if ok2(id); pc[id[1], id[2]] += cf; continue; end
            id = pidx(vn, "I_")
            if ok2(id); hh[id[1], id[2]] += cf; continue; end
            id = pidx(vn, "r_")
            if ok2(id); phi[id[1], id[2]] += cf; continue; end
            id = pidx(vn, "alpha_")
            if length(id) == 1 && 1 <= id[1] <= N; Cpr[id[1]] += cf; continue; end
            id = pidx(vn, "z_")
            if length(id) == 2 && 1 <= id[1] <= N && 1 <= id[2] <= N; zc[id[1], id[2]] += cf; end
        end
        rhsmap = Dict{String,Float64}()
        sensemap = Dict{String,Symbol}()
        for cd in lr.original.constraint_data
            rhsmap[String(cd.name)] = Float64(cd.rhs)
            sensemap[String(cd.name)] = Symbol(cd.sense)
        end
        d = zeros(n, N); K = zeros(N); rho = zeros(n, N); dpr = zeros(N); zcap = zeros(N, N)
        windows = Tuple{Int,Int}[]
        noconsec = falses(N)
        fixed1 = falses(N)
        for (F, S) in list_of_constraint_types(model)
            F == AffExpr || continue
            for cref in all_constraints(model, F, S)
                cn = name(cref)
                co = constraint_object(cref)
                func = co.func
                rhs = get(rhsmap, cn, NaN)
                if isnan(rhs)
                    rhs = try
                        Float64(MOI.constant(co.set))
                    catch
                        0.0
                    end
                end
                if startswith(cn, "bal_")
                    id = pidx(cn, "bal_")
                    if ok2(id); d[id[1], id[2]] = rhs; end
                elseif startswith(cn, "cap_")
                    id = pidx(cn, "cap_")
                    if length(id) == 1 && 1 <= id[1] <= N
                        t = id[1]
                        K[t] = rhs
                        for (v, c) in func.terms
                            vn = name(v)
                            a = pidx(vn, "x_")
                            if ok2(a); rho[a[1], t] = Float64(c); continue; end
                            a = pidx(vn, "alpha_")
                            if length(a) == 1; dpr[t] = Float64(c); continue; end
                            a = pidx(vn, "z_")
                            if length(a) == 2 && 1 <= a[1] <= N; zcap[a[1], t] = Float64(c); end
                        end
                    end
                elseif startswith(cn, "pm_window_")
                    lo = typemax(Int); hi = 0
                    for (v, c) in func.terms
                        a = pidx(name(v), "alpha_")
                        if length(a) == 1
                            lo = min(lo, a[1]); hi = max(hi, a[1])
                        end
                    end
                    if hi > 0; push!(windows, (lo, hi)); end
                elseif startswith(cn, "no_consecutive_pm_")
                    id = pidx(cn, "no_consecutive_pm_")
                    if length(id) == 1 && 1 <= id[1] <= N; noconsec[id[1]] = true; end
                else
                    if get(sensemap, cn, :none) == :eq && length(func.terms) == 1
                        for (v, c) in func.terms
                            a = pidx(name(v), "alpha_")
                            if length(a) == 1 && 1 <= a[1] <= N && abs(c) > 1e-12 && abs(rhs / c - 1.0) < 1e-9
                                fixed1[a[1]] = true
                            end
                        end
                    end
                end
            end
        end
        order = Tuple{Int,Int}[(i, t) for i in 1:n for t in 1:N if d[i, t] > 0]
        sort!(order, by = q -> (-phi[q[1], q[2]], q[2], q[1]))
        return (n=n, N=N, f=f, pc=pc, hh=hh, phi=phi, Cpr=Cpr, zc=zc, objc=objc, objterms=objterms, d=d, K=K, rho=rho, dpr=dpr, zcap=zcap, windows=windows, noconsec=noconsec, fixed1=fixed1, order=order)
    end
    ST = build()
    n = ST.n; N = ST.N; f = ST.f; pc = ST.pc; hh = ST.hh; phi = ST.phi; Cpr = ST.Cpr; zc = ST.zc
    objc = ST.objc; objterms = ST.objterms; d = ST.d; K = ST.K; rho = ST.rho; dpr = ST.dpr; zcap = ST.zcap
    windows = ST.windows; noconsec = ST.noconsec; fixed1 = ST.fixed1; order = ST.order
    basesh = 0.0
    for i in 1:n, t in 1:N
        basesh += phi[i, t] * d[i, t]
    end
    function pm_info(alpha)
        lastv = zeros(Int, N); use = zeros(N); cst = zeros(N)
        lp = 0
        for t in 1:N
            if alpha[t]
                lp = t; use[t] = dpr[t]; cst[t] = Cpr[t]
            elseif lp > 0
                use[t] = zcap[lp, t]; cst[t] = zc[lp, t]
            end
            lastv[t] = lp
        end
        return lastv, use, cst
    end
    function pm_dp(lam::Vector{Float64})
        V = fill(Inf, N, N); P = zeros(Int, N, N)
        V[1, 1] = Cpr[1] + lam[1] * dpr[1]
        for t in 2:N
            for j in 1:(t-1)
                v = V[t-1, j]
                v == Inf && continue
                if !fixed1[t] && zcap[j, t] <= K[t] + 1e-9
                    ok = true
                    for (a, b) in windows
                        if b == t && j < a; ok = false; break; end
                    end
                    if ok
                        c = v + zc[j, t] + lam[t] * zcap[j, t]
                        if c < V[t, j]; V[t, j] = c; P[t, j] = j; end
                    end
                end
                if dpr[t] <= K[t] + 1e-9 && !(noconsec[t] && j == t - 1)
                    ok = true
                    for (a, b) in windows
                        if a <= t <= b && j >= a; ok = false; break; end
                    end
                    if ok
                        c = v + Cpr[t] + lam[t] * dpr[t]
                        if c < V[t, t]; V[t, t] = c; P[t, t] = j; end
                    end
                end
            end
        end
        bj = 0; bv = Inf
        for j in 1:N
            if V[N, j] < bv; bv = V[N, j]; bj = j; end
        end
        alpha = falses(N)
        if bj == 0
            return alpha, Inf, false
        end
        j = bj
        for t in N:-1:2
            alpha[t] = (j == t)
            j = P[t, j]
        end
        alpha[1] = true
        return alpha, bv, true
    end
    function fallback_alpha()
        alpha = falses(N); alpha[1] = true
        for t in 1:N
            if fixed1[t]; alpha[t] = true; end
        end
        for (a, b) in sort(windows)
            has = false
            for t in max(a, 1):min(b, N)
                if alpha[t]; has = true; end
            end
            has && continue
            for t in max(a, 1):min(b, N)
                if !(t >= 2 && noconsec[t] && alpha[t-1]) && !(t < N && noconsec[t+1] && alpha[t+1])
                    alpha[t] = true; break
                end
            end
        end
        return alpha
    end
    Gm = zeros(N, N)
    function items_dp(lam::Vector{Float64})
        Ylag = falses(n, N); use = zeros(N); tot = 0.0
        Fv = zeros(N + 1); ch = zeros(Int, N + 1)
        for i in 1:n
            for s in 1:N
                cs = pc[i, s] + lam[s] * rho[i, s]; hcum = 0.0; acc = f[i, s]
                for e in s:N
                    if e > s; hcum += hh[i, e-1]; end
                    acc += d[i, e] * min(phi[i, e], cs + hcum)
                    Gm[s, e] = acc
                end
            end
            Fv[1] = 0.0
            for e in 1:N
                Fv[e+1] = Fv[e] + phi[i, e] * d[i, e]; ch[e+1] = 0
                for s in 1:e
                    c = Fv[s] + Gm[s, e]
                    if c < Fv[e+1] - 1e-12; Fv[e+1] = c; ch[e+1] = s; end
                end
            end
            tot += Fv[N+1]
            e = N
            while e >= 1
                s = ch[e+1]
                if s == 0
                    e -= 1
                else
                    Ylag[i, s] = true
                    cs = pc[i, s] + lam[s] * rho[i, s]; hcum = 0.0; q = 0.0
                    for tt in s:e
                        if tt > s; hcum += hh[i, tt-1]; end
                        if cs + hcum < phi[i, tt]; q += d[i, tt]; end
                    end
                    use[s] += rho[i, s] * q
                    e = s - 1
                end
            end
        end
        return Ylag, use, tot
    end
    function evalY(Y, R::Vector{Float64})
        capl = copy(R)
        X = zeros(n, N); Rem = zeros(n, N)
        cost = 0.0
        for (i, t) in order
            dem = d[i, t]
            rem = dem; hcum = 0.0; s = t
            while s >= 1 && rem > 1e-9
                if Y[i, s]
                    c = pc[i, s] + hcum
                    if c < phi[i, t]
                        ris = rho[i, s]
                        amt = 0.0
                        if ris <= 1e-12
                            amt = rem
                        elseif capl[s] > 1e-9
                            amt = min(rem, capl[s] / ris)
                        end
                        if amt > 1e-9
                            X[i, s] += amt; capl[s] -= amt * ris; rem -= amt
                            cost += (c - phi[i, t]) * amt
                        end
                    end
                end
                s -= 1
                if s >= 1; hcum += hh[i, s]; end
            end
            Rem[i, t] = max(rem, 0.0)
        end
        for i in 1:n, s in 1:N
            if X[i, s] > 0; cost += f[i, s]; end
        end
        return cost, X, Rem
    end
    Rvec(use) = [max(K[t] - use[t] - 1e-7, 0.0) for t in 1:N]
    uniform = n > 0 && N > 0
    rho0 = uniform ? rho[1, 1] : 1.0
    if uniform
        for i in 1:n, s in 1:N
            if abs(hh[i, s]) > 1e-12 || abs(rho[i, s] - rho0) > 1e-12 || abs(pc[i, s] - pc[i, 1]) > 1e-12
                uniform = false
            end
        end
        if rho0 <= 1e-12; uniform = false; end
    end
    uval = [N > 0 ? pc[i, 1] : 0.0 for i in 1:n]
    eorder = Tuple{Int,Int}[(i, t) for i in 1:n for t in 1:N if d[i, t] > 0 && phi[i, t] - uval[i] > 1e-12]
    sort!(eorder, by = q -> (-(phi[q[1], q[2]] - uval[q[1]]), -q[2], q[1]))
    Fl = zeros(N, N, n)
    capw = zeros(N); deadv = falses(N); visv = falses(N); parv = zeros(Int, N); pitv = zeros(Int, N); quev = zeros(Int, N)
    Slist = [Int[] for _ in 1:n]
    function exact_core!(Y, R)
        fill!(Fl, 0.0)
        for s in 1:N
            capw[s] = max(R[s], 0.0) / rho0
        end
        fill!(deadv, false)
        for i in 1:n
            Si = Slist[i]; empty!(Si)
            for s in 1:N
                if Y[i, s]; push!(Si, s); end
            end
        end
        val = 0.0
        for (i, t) in eorder
            Si = Slist[i]
            k = length(Si)
            while k >= 1 && Si[k] > t; k -= 1; end
            k == 0 && continue
            dem = d[i, t]; rem = dem
            for kk in k:-1:1
                s1 = Si[kk]
                if capw[s1] > 1e-9
                    a = min(rem, capw[s1])
                    Fl[t, s1, i] += a; capw[s1] -= a; rem -= a
                    rem <= 1e-9 && break
                end
            end
            naug = 0
            while rem > 1e-9 && naug < 4 * N + 10
                naug += 1
                fill!(visv, false); qh = 1; qt = 0; found = 0
                for kk in 1:k
                    s1 = Si[kk]
                    deadv[s1] && continue
                    visv[s1] = true; parv[s1] = 0; pitv[s1] = i; qt += 1; quev[qt] = s1
                end
                while qh <= qt
                    sc = quev[qh]; qh += 1
                    if capw[sc] > 1e-9; found = sc; break; end
                    for j in 1:n
                        Y[j, sc] || continue
                        mt = 0
                        for tp in N:-1:sc
                            if Fl[tp, sc, j] > 1e-9; mt = tp; break; end
                        end
                        mt == 0 && continue
                        for s2 in Slist[j]
                            s2 > mt && break
                            if !visv[s2] && !deadv[s2]
                                visv[s2] = true; parv[s2] = sc; pitv[s2] = j; qt += 1; quev[qt] = s2
                            end
                        end
                    end
                end
                if found == 0
                    for qq in 1:qt; deadv[quev[qq]] = true; end
                    break
                end
                del = min(capw[found], rem)
                sa = found
                while parv[sa] != 0
                    p = parv[sa]; j = pitv[sa]
                    av = 0.0
                    for tp in sa:N; av += Fl[tp, p, j]; end
                    del = min(del, av)
                    sa = p
                end
                del <= 1e-12 && break
                sa = found
                while parv[sa] != 0
                    p = parv[sa]; j = pitv[sa]
                    amt = del
                    for tp in N:-1:sa
                        amt <= 0.0 && break
                        fv = Fl[tp, p, j]
                        if fv > 0.0
                            mv = min(fv, amt)
                            Fl[tp, p, j] = fv - mv; Fl[tp, sa, j] += mv; amt -= mv
                        end
                    end
                    sa = p
                end
                Fl[t, sa, i] += del
                capw[found] -= del
                rem -= del
            end
            val += (phi[i, t] - uval[i]) * (dem - max(rem, 0.0))
        end
        return val
    end
    function ex_cost(Y, R)
        val = exact_core!(Y, R)
        c = -val
        for i in 1:n, s in 1:N
            if Y[i, s]
                tot = 0.0
                for t in s:N; tot += Fl[t, s, i]; end
                if tot > 1e-9; c += f[i, s]; end
            end
        end
        return c
    end
    function ex_mat(Y, R)
        exact_core!(Y, R)
        X = zeros(n, N); Rem = copy(d)
        for i in 1:n, s in 1:N, t in s:N
            v = Fl[t, s, i]
            if v > 1e-9
                X[i, s] += v; Rem[i, t] -= v
            end
        end
        for i in 1:n, t in 1:N
            Rem[i, t] = clamp(Rem[i, t], 0.0, d[i, t])
        end
        return X, Rem
    end
    evc(Y, R) = uniform ? ex_cost(Y, R) : evalY(Y, R)[1]
    function total(Y, alpha)
        lastv, use, cst = pm_info(alpha)
        c = evc(Y, Rvec(use))
        return objc + basesh + sum(cst) + c
    end
    function build_sol(Y, alpha)
        lastv, use, cst = pm_info(alpha)
        R = Rvec(use)
        if uniform
            X, Rem = ex_mat(Y, R)
        else
            cost, X, Rem = evalY(Y, R)
        end
        vals = Dict{String,Float64}()
        for vn in vnames; vals[vn] = 0.0; end
        function setv(k, v)
            if haskey(vals, k); vals[k] = v; end
        end
        for i in 1:n
            inv = 0.0
            for t in 1:N
                xv = X[i, t]
                served = d[i, t] - Rem[i, t]
                inv = inv + xv - served
                if inv < 0; inv = 0.0; end
                setv("y_$(i)_$(t)", xv > 0 ? 1.0 : 0.0)
                setv("x_$(i)_$(t)", xv)
                setv("r_$(i)_$(t)", Rem[i, t])
                setv("I_$(i)_$(t)", inv)
            end
        end
        for t in 1:N
            setv("alpha_$(t)", alpha[t] ? 1.0 : 0.0)
            if t >= 2 && !alpha[t] && lastv[t] >= 1
                setv("z_$(lastv[t])_$(t)", 1.0)
            end
        end
        return vals
    end
    lam = zeros(N)
    pm0 = pm_dp(lam)
    a0 = pm0[3] ? pm0[1] : fallback_alpha()
    bestY = falses(n, N)
    bestA = copy(a0)
    UB = total(bestY, a0)
    bestL = -Inf; theta = 2.0; noimp = 0; iter = 0
    tl = t_start + 0.33 * budget
    while true
        iter += 1
        alpha, pval, pok = pm_dp(lam)
        if !pok; alpha = fallback_alpha(); end
        Ylag, use, itot = items_dp(lam)
        lastv, puse, pcst = pm_info(alpha)
        L = itot + pval - sum(lam .* K)
        c = total(Ylag, alpha)
        if c < UB - 1e-9
            UB = c; bestY = copy(Ylag); bestA = copy(alpha)
        end
        if !pok || !isfinite(L); break; end
        if L > bestL + 1e-9
            bestL = L; noimp = 0
        else
            noimp += 1
            if noimp >= 20; theta *= 0.5; noimp = 0; end
        end
        g = [use[t] + puse[t] - K[t] for t in 1:N]
        nrm = sum(abs2, g)
        if nrm < 1e-12; break; end
        gap = max(UB - L, 1e-4 * abs(UB) + 1e-6)
        step = theta * gap / nrm
        for t in 1:N
            lam[t] = max(0.0, lam[t] + step * g[t])
        end
        if time() > tl || iter >= 20000 || theta < 1e-4; break; end
    end
    vals = build_sol(bestY, bestA)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("iters" => iter, "lb" => (isfinite(bestL) ? bestL : 0.0), "ub" => (isfinite(UB) ? UB : 0.0), "uniform" => uniform))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 15.0))
    model = lr.original.model
    vnames = lr.original.variable_names
    fsd = Dict{String,Float64}()
    for (k, v) in feasible_solution
        fsd[String(k)] = Float64(v)
    end
    function pidx(s::AbstractString, pre::AbstractString)
        startswith(s, pre) || return Int[]
        rest = s[(length(pre)+1):end]
        out = Int[]
        isempty(rest) && return out
        for q in split(rest, '_')
            v = tryparse(Int, q)
            v === nothing && return Int[]
            push!(out, v)
        end
        return out
    end
    function build()
        n = 0
        N = 0
        for vn in vnames
            for pre in ("y_", "x_", "I_", "r_")
                id = pidx(vn, pre)
                if length(id) == 2
                    n = max(n, id[1]); N = max(N, id[2])
                end
            end
            id = pidx(vn, "alpha_")
            if length(id) == 1
                N = max(N, id[1])
            end
        end
        ok2(id) = length(id) == 2 && 1 <= id[1] <= n && 1 <= id[2] <= N
        f = zeros(n, N); pc = zeros(n, N); hh = zeros(n, N); phi = zeros(n, N)
        Cpr = zeros(N); zc = zeros(N, N)
        objf = objective_function(model)
        objc = Float64(objf.constant)
        objterms = Tuple{String,Float64}[]
        for (v, c) in objf.terms
            vn = name(v)
            cf = Float64(c)
            push!(objterms, (vn, cf))
            id = pidx(vn, "y_")
            if ok2(id); f[id[1], id[2]] += cf; continue; end
            id = pidx(vn, "x_")
            if ok2(id); pc[id[1], id[2]] += cf; continue; end
            id = pidx(vn, "I_")
            if ok2(id); hh[id[1], id[2]] += cf; continue; end
            id = pidx(vn, "r_")
            if ok2(id); phi[id[1], id[2]] += cf; continue; end
            id = pidx(vn, "alpha_")
            if length(id) == 1 && 1 <= id[1] <= N; Cpr[id[1]] += cf; continue; end
            id = pidx(vn, "z_")
            if length(id) == 2 && 1 <= id[1] <= N && 1 <= id[2] <= N; zc[id[1], id[2]] += cf; end
        end
        rhsmap = Dict{String,Float64}()
        sensemap = Dict{String,Symbol}()
        for cd in lr.original.constraint_data
            rhsmap[String(cd.name)] = Float64(cd.rhs)
            sensemap[String(cd.name)] = Symbol(cd.sense)
        end
        d = zeros(n, N); K = zeros(N); rho = zeros(n, N); dpr = zeros(N); zcap = zeros(N, N)
        windows = Tuple{Int,Int}[]
        noconsec = falses(N)
        fixed1 = falses(N)
        for (F, S) in list_of_constraint_types(model)
            F == AffExpr || continue
            for cref in all_constraints(model, F, S)
                cn = name(cref)
                co = constraint_object(cref)
                func = co.func
                rhs = get(rhsmap, cn, NaN)
                if isnan(rhs)
                    rhs = try
                        Float64(MOI.constant(co.set))
                    catch
                        0.0
                    end
                end
                if startswith(cn, "bal_")
                    id = pidx(cn, "bal_")
                    if ok2(id); d[id[1], id[2]] = rhs; end
                elseif startswith(cn, "cap_")
                    id = pidx(cn, "cap_")
                    if length(id) == 1 && 1 <= id[1] <= N
                        t = id[1]
                        K[t] = rhs
                        for (v, c) in func.terms
                            vn = name(v)
                            a = pidx(vn, "x_")
                            if ok2(a); rho[a[1], t] = Float64(c); continue; end
                            a = pidx(vn, "alpha_")
                            if length(a) == 1; dpr[t] = Float64(c); continue; end
                            a = pidx(vn, "z_")
                            if length(a) == 2 && 1 <= a[1] <= N; zcap[a[1], t] = Float64(c); end
                        end
                    end
                elseif startswith(cn, "pm_window_")
                    lo = typemax(Int); hi = 0
                    for (v, c) in func.terms
                        a = pidx(name(v), "alpha_")
                        if length(a) == 1
                            lo = min(lo, a[1]); hi = max(hi, a[1])
                        end
                    end
                    if hi > 0; push!(windows, (lo, hi)); end
                elseif startswith(cn, "no_consecutive_pm_")
                    id = pidx(cn, "no_consecutive_pm_")
                    if length(id) == 1 && 1 <= id[1] <= N; noconsec[id[1]] = true; end
                else
                    if get(sensemap, cn, :none) == :eq && length(func.terms) == 1
                        for (v, c) in func.terms
                            a = pidx(name(v), "alpha_")
                            if length(a) == 1 && 1 <= a[1] <= N && abs(c) > 1e-12 && abs(rhs / c - 1.0) < 1e-9
                                fixed1[a[1]] = true
                            end
                        end
                    end
                end
            end
        end
        order = Tuple{Int,Int}[(i, t) for i in 1:n for t in 1:N if d[i, t] > 0]
        sort!(order, by = q -> (-phi[q[1], q[2]], q[2], q[1]))
        return (n=n, N=N, f=f, pc=pc, hh=hh, phi=phi, Cpr=Cpr, zc=zc, objc=objc, objterms=objterms, d=d, K=K, rho=rho, dpr=dpr, zcap=zcap, windows=windows, noconsec=noconsec, fixed1=fixed1, order=order)
    end
    ST = build()
    n = ST.n; N = ST.N; f = ST.f; pc = ST.pc; hh = ST.hh; phi = ST.phi; Cpr = ST.Cpr; zc = ST.zc
    objc = ST.objc; objterms = ST.objterms; d = ST.d; K = ST.K; rho = ST.rho; dpr = ST.dpr; zcap = ST.zcap
    windows = ST.windows; noconsec = ST.noconsec; fixed1 = ST.fixed1; order = ST.order
    function objval(vals)
        s = objc
        for (vn, c) in objterms
            s += c * get(vals, vn, 0.0)
        end
        return s
    end
    function pm_info(alpha)
        lastv = zeros(Int, N); use = zeros(N); cst = zeros(N)
        lp = 0
        for t in 1:N
            if alpha[t]
                lp = t; use[t] = dpr[t]; cst[t] = Cpr[t]
            elseif lp > 0
                use[t] = zcap[lp, t]; cst[t] = zc[lp, t]
            end
            lastv[t] = lp
        end
        return lastv, use, cst
    end
    function evalY(Y, R::Vector{Float64})
        capl = copy(R)
        X = zeros(n, N); Rem = zeros(n, N)
        cost = 0.0
        for (i, t) in order
            dem = d[i, t]
            rem = dem; hcum = 0.0; s = t
            while s >= 1 && rem > 1e-9
                if Y[i, s]
                    c = pc[i, s] + hcum
                    if c < phi[i, t]
                        ris = rho[i, s]
                        amt = 0.0
                        if ris <= 1e-12
                            amt = rem
                        elseif capl[s] > 1e-9
                            amt = min(rem, capl[s] / ris)
                        end
                        if amt > 1e-9
                            X[i, s] += amt; capl[s] -= amt * ris; rem -= amt
                            cost += (c - phi[i, t]) * amt
                        end
                    end
                end
                s -= 1
                if s >= 1; hcum += hh[i, s]; end
            end
            Rem[i, t] = max(rem, 0.0)
        end
        for i in 1:n, s in 1:N
            if X[i, s] > 0; cost += f[i, s]; end
        end
        return cost, X, Rem
    end
    Rvec(use) = [max(K[t] - use[t] - 1e-7, 0.0) for t in 1:N]
    uniform = n > 0 && N > 0
    rho0 = uniform ? rho[1, 1] : 1.0
    if uniform
        for i in 1:n, s in 1:N
            if abs(hh[i, s]) > 1e-12 || abs(rho[i, s] - rho0) > 1e-12 || abs(pc[i, s] - pc[i, 1]) > 1e-12
                uniform = false
            end
        end
        if rho0 <= 1e-12; uniform = false; end
    end
    uval = [N > 0 ? pc[i, 1] : 0.0 for i in 1:n]
    eorder = Tuple{Int,Int}[(i, t) for i in 1:n for t in 1:N if d[i, t] > 0 && phi[i, t] - uval[i] > 1e-12]
    sort!(eorder, by = q -> (-(phi[q[1], q[2]] - uval[q[1]]), -q[2], q[1]))
    Fl = zeros(N, N, n)
    lf = zeros(Int, N, n)
    capw = zeros(N); deadv = falses(N); visv = falses(N); parv = zeros(Int, N); pitv = zeros(Int, N); quev = zeros(Int, N)
    Slist = [Int[] for _ in 1:n]
    function exact_core!(Y, R)
        fill!(Fl, 0.0)
        fill!(lf, 0)
        for s in 1:N
            capw[s] = max(R[s], 0.0) / rho0
        end
        fill!(deadv, false)
        for i in 1:n
            Si = Slist[i]; empty!(Si)
            for s in 1:N
                if Y[i, s]; push!(Si, s); end
            end
        end
        val = 0.0
        for (i, t) in eorder
            Si = Slist[i]
            k = length(Si)
            while k >= 1 && Si[k] > t; k -= 1; end
            k == 0 && continue
            dem = d[i, t]; rem = dem
            for kk in k:-1:1
                s1 = Si[kk]
                if capw[s1] > 1e-9
                    a = min(rem, capw[s1])
                    Fl[t, s1, i] += a; capw[s1] -= a; rem -= a
                    if t > lf[s1, i]; lf[s1, i] = t; end
                    rem <= 1e-9 && break
                end
            end
            naug = 0
            while rem > 1e-9 && naug < 4 * N + 10
                naug += 1
                fill!(visv, false); qh = 1; qt = 0; found = 0
                for kk in 1:k
                    s1 = Si[kk]
                    deadv[s1] && continue
                    visv[s1] = true; parv[s1] = 0; pitv[s1] = i; qt += 1; quev[qt] = s1
                end
                while qh <= qt
                    sc = quev[qh]; qh += 1
                    if capw[sc] > 1e-9; found = sc; break; end
                    for j in 1:n
                        Y[j, sc] || continue
                        mt = lf[sc, j]
                        while mt >= sc && Fl[mt, sc, j] <= 1e-9
                            mt -= 1
                        end
                        if mt < sc; mt = 0; end
                        lf[sc, j] = mt
                        mt == 0 && continue
                        for s2 in Slist[j]
                            s2 > mt && break
                            if !visv[s2] && !deadv[s2]
                                visv[s2] = true; parv[s2] = sc; pitv[s2] = j; qt += 1; quev[qt] = s2
                            end
                        end
                    end
                end
                if found == 0
                    for qq in 1:qt; deadv[quev[qq]] = true; end
                    break
                end
                del = min(capw[found], rem)
                sa = found
                while parv[sa] != 0
                    p = parv[sa]; j = pitv[sa]
                    av = 0.0
                    for tp in sa:N; av += Fl[tp, p, j]; end
                    del = min(del, av)
                    sa = p
                end
                del <= 1e-12 && break
                sa = found
                while parv[sa] != 0
                    p = parv[sa]; j = pitv[sa]
                    amt = del
                    for tp in N:-1:sa
                        amt <= 0.0 && break
                        fv = Fl[tp, p, j]
                        if fv > 0.0
                            mv = min(fv, amt)
                            Fl[tp, p, j] = fv - mv; Fl[tp, sa, j] += mv; amt -= mv
                            if tp > lf[sa, j]; lf[sa, j] = tp; end
                        end
                    end
                    sa = p
                end
                Fl[t, sa, i] += del
                if t > lf[sa, i]; lf[sa, i] = t; end
                capw[found] -= del
                rem -= del
            end
            val += (phi[i, t] - uval[i]) * (dem - max(rem, 0.0))
        end
        return val
    end
    function ex_cost(Y, R)
        val = exact_core!(Y, R)
        c = -val
        for i in 1:n, s in 1:N
            if Y[i, s]
                tot = 0.0
                for t in s:N; tot += Fl[t, s, i]; end
                if tot > 1e-9; c += f[i, s]; end
            end
        end
        return c
    end
    function ex_mat(Y, R)
        exact_core!(Y, R)
        X = zeros(n, N); Rem = copy(d)
        for i in 1:n, s in 1:N, t in s:N
            v = Fl[t, s, i]
            if v > 1e-9
                X[i, s] += v; Rem[i, t] -= v
            end
        end
        for i in 1:n, t in 1:N
            Rem[i, t] = clamp(Rem[i, t], 0.0, d[i, t])
        end
        return X, Rem
    end
    evc(Y, R) = uniform ? ex_cost(Y, R) : evalY(Y, R)[1]
    function full(Y, A)
        lastv, use, cst = pm_info(A)
        return sum(cst) + evc(Y, Rvec(use))
    end
    function valid_alpha(A)
        for t in 1:N
            if fixed1[t] && !A[t]; return false; end
            if t >= 2 && noconsec[t] && A[t] && A[t-1]; return false; end
        end
        for (a, b) in windows
            c = 0
            for t in max(a, 1):min(b, N)
                c += A[t] ? 1 : 0
            end
            c == 1 || return false
        end
        lastv, use, cst = pm_info(A)
        for t in 1:N
            use[t] <= K[t] + 1e-9 || return false
        end
        return true
    end
    rhoconst = true
    for i in 1:n, s in 1:N
        if abs(rho[i, s] - rho[i, 1]) > 1e-12 || rho[i, s] < 0; rhoconst = false; end
    end
    function evalExact(Y, R::Vector{Float64})
        capl = copy(R)
        nq = length(order)
        adm = Vector{Vector{Int}}(undef, nq)
        admc = Vector{Vector{Float64}}(undef, nq)
        for q in 1:nq
            i, t = order[q]
            lst = Int[]; lc = Float64[]
            hcum = 0.0; s = t
            while s >= 1
                if Y[i, s]
                    c = pc[i, s] + hcum
                    if c < phi[i, t]; push!(lst, s); push!(lc, c); end
                end
                s -= 1
                if s >= 1; hcum += hh[i, s]; end
            end
            adm[q] = lst; admc[q] = lc
        end
        F = zeros(nq, N)
        inatp = falses(nq, N)
        atp = [Int[] for _ in 1:N]
        vis = falses(N); ps = zeros(Int, N); pq = zeros(Int, N); queue = zeros(Int, N)
        for q in 1:nq
            i, t = order[q]
            rem = d[i, t]
            isempty(adm[q]) && continue
            ri = rho[i, 1]
            if ri <= 1e-12
                s0 = adm[q][1]
                if !inatp[q, s0]; inatp[q, s0] = true; push!(atp[s0], q); end
                F[q, s0] += rem
                continue
            end
            naug = 0
            while rem > 1e-9 && naug < 60
                naug += 1
                fill!(vis, false); qh = 1; qt = 0; found = 0
                for s in adm[q]
                    vis[s] = true; ps[s] = 0; pq[s] = q; qt += 1; queue[qt] = s
                end
                while qh <= qt
                    s = queue[qh]; qh += 1
                    if capl[s] > 1e-9; found = s; break; end
                    for q2 in atp[s]
                        F[q2, s] > 1e-9 || continue
                        rho[order[q2][1], 1] > 1e-12 || continue
                        for s2 in adm[q2]
                            if !vis[s2]
                                vis[s2] = true; ps[s2] = s; pq[s2] = q2; qt += 1; queue[qt] = s2
                            end
                        end
                    end
                end
                found == 0 && break
                del = capl[found]
                s = found
                while true
                    q2 = pq[s]; p = ps[s]
                    if p == 0
                        del = min(del, rem * ri); break
                    end
                    del = min(del, F[q2, p] * rho[order[q2][1], 1])
                    s = p
                end
                del <= 1e-12 && break
                s = found
                while true
                    q2 = pq[s]; p = ps[s]
                    amt = del / rho[order[q2][1], 1]
                    if !inatp[q2, s]; inatp[q2, s] = true; push!(atp[s], q2); end
                    F[q2, s] += amt
                    if p == 0
                        rem -= amt; break
                    end
                    F[q2, p] = max(F[q2, p] - amt, 0.0)
                    s = p
                end
                capl[found] = max(capl[found] - del, 0.0)
            end
        end
        X = zeros(n, N); Rem = zeros(n, N); cost = 0.0
        for q in 1:nq
            i, t = order[q]
            served = 0.0
            for (kk, s) in enumerate(adm[q])
                a = F[q, s]
                if a > 1e-10
                    X[i, s] += a; served += a; cost += (admc[q][kk] - phi[i, t]) * a
                end
            end
            Rem[i, t] = max(d[i, t] - served, 0.0)
        end
        for i in 1:n, s in 1:N
            if X[i, s] > 0; cost += f[i, s]; end
        end
        return cost, X, Rem
    end
    function build_sol(alpha, X, Rem)
        lastv, use, cst = pm_info(alpha)
        vals = Dict{String,Float64}()
        for vn in vnames; vals[vn] = 0.0; end
        function setv(k, v)
            if haskey(vals, k); vals[k] = v; end
        end
        for i in 1:n
            inv = 0.0
            for t in 1:N
                xv = X[i, t]
                served = d[i, t] - Rem[i, t]
                inv = inv + xv - served
                if inv < 0; inv = 0.0; end
                setv("y_$(i)_$(t)", xv > 0 ? 1.0 : 0.0)
                setv("x_$(i)_$(t)", xv)
                setv("r_$(i)_$(t)", Rem[i, t])
                setv("I_$(i)_$(t)", inv)
            end
        end
        for t in 1:N
            setv("alpha_$(t)", alpha[t] ? 1.0 : 0.0)
            if t >= 2 && !alpha[t] && lastv[t] >= 1
                setv("z_$(lastv[t])_$(t)", 1.0)
            end
        end
        for vn in vnames
            if !(startswith(vn, "y_") || startswith(vn, "x_") || startswith(vn, "I_") || startswith(vn, "r_") || startswith(vn, "alpha_") || startswith(vn, "z_"))
                vals[vn] = get(fsd, vn, 0.0)
            end
        end
        return vals
    end
    A0 = falses(N)
    for t in 1:N
        A0[t] = get(fsd, "alpha_$(t)", 0.0) > 0.5
    end
    Y0 = falses(n, N)
    for i in 1:n, t in 1:N
        Y0[i, t] = get(fsd, "y_$(i)_$(t)", 0.0) > 0.5
    end
    pm_ok = valid_alpha(A0)
    act = falses(n); pact = falses(N)
    function touch!(i::Int, s::Int)
        if 1 <= i <= n; act[i] = true; end
        if 1 <= s <= N
            for s2 in max(1, s - 1):min(N, s + 1); pact[s2] = true; end
        end
        return nothing
    end
    function ls!(Y, A, cur0, dlim)
        cur = cur0
        lv0, use0, cst0 = pm_info(A)
        R = Rvec(use0); pcs = sum(cst0)
        while true
            time() > dlim && return cur
            progress = false
            for i in 1:n
                act[i] || continue
                act[i] = false; progress = true
                for s in 1:N
                    Y[i, s] || continue
                    time() > dlim && return cur
                    Y[i, s] = false
                    c = pcs + evc(Y, R)
                    if c < cur - 1e-6
                        cur = c; touch!(i, s); continue
                    end
                    moved = false
                    for dd in (-1, 1, -2, 2, -3, 3)
                        s2 = s + dd
                        if 1 <= s2 <= N && !Y[i, s2]
                            Y[i, s2] = true
                            c = pcs + evc(Y, R)
                            if c < cur - 1e-6
                                cur = c; moved = true; touch!(i, s); touch!(i, s2); break
                            end
                            Y[i, s2] = false
                        end
                    end
                    if !moved; Y[i, s] = true; end
                end
                for s in 1:N
                    Y[i, s] && continue
                    time() > dlim && return cur
                    Y[i, s] = true
                    c = pcs + evc(Y, R)
                    if c < cur - 1e-6
                        cur = c; touch!(i, s)
                    else
                        Y[i, s] = false
                    end
                end
                for s in 1:N
                    Y[i, s] || continue
                    time() > dlim && return cur
                    for i2 in 1:n
                        (i2 == i || Y[i2, s]) && continue
                        Y[i, s] = false; Y[i2, s] = true
                        c = pcs + evc(Y, R)
                        if c < cur - 1e-6
                            cur = c; touch!(i, s); act[i2] = true; break
                        end
                        Y[i, s] = true; Y[i2, s] = false
                    end
                end
                for s in 1:N
                    Y[i, s] && continue
                    time() > dlim && return cur
                    for j in 1:n
                        (j == i || !Y[j, s]) && continue
                        Y[j, s] = false; Y[i, s] = true
                        c = pcs + evc(Y, R)
                        if c < cur - 1e-6
                            cur = c; touch!(i, s); act[j] = true; break
                        end
                        Y[j, s] = true; Y[i, s] = false
                    end
                end
            end
            for s in 1:N
                pact[s] || continue
                pact[s] = false; progress = true
                time() > dlim && return cur
                for j in 1:n
                    if Y[j, s]
                        Y[j, s] = false
                        c = pcs + evc(Y, R)
                        if c < cur - 1e-6
                            cur = c; touch!(j, s)
                        else
                            Y[j, s] = true
                        end
                    else
                        Y[j, s] = true
                        c = pcs + evc(Y, R)
                        if c < cur - 1e-6
                            cur = c; touch!(j, s)
                        else
                            Y[j, s] = false
                        end
                    end
                end
            end
            progress && continue
            pmimp = false
            if pm_ok
                for t in 1:N
                    time() > dlim && return cur
                    if A[t]
                        for t2 in (t - 1, t + 1, t - 2, t + 2, 0)
                            A2 = copy(A); A2[t] = false
                            if t2 != 0
                                (1 <= t2 <= N && !A[t2]) || continue
                                A2[t2] = true
                            end
                            valid_alpha(A2) || continue
                            lv2, u2, cs2 = pm_info(A2)
                            R2 = Rvec(u2); p2 = sum(cs2)
                            c = p2 + evc(Y, R2)
                            if c < cur - 1e-6
                                A .= A2; R = R2; pcs = p2; cur = c; pmimp = true; break
                            end
                        end
                    else
                        A2 = copy(A); A2[t] = true
                        if valid_alpha(A2)
                            lv2, u2, cs2 = pm_info(A2)
                            R2 = Rvec(u2); p2 = sum(cs2)
                            c = p2 + evc(Y, R2)
                            if c < cur - 1e-6
                                A .= A2; R = R2; pcs = p2; cur = c; pmimp = true
                            end
                        end
                    end
                end
            end
            pmimp || return cur
            fill!(pact, true)
        end
        return cur
    end
    tl = t_start + 0.9 * budget - 0.3
    Yc = copy(Y0); Ac = copy(A0)
    curc = full(Yc, Ac)
    fill!(act, true); fill!(pact, true)
    curc = ls!(Yc, Ac, curc, tl)
    bestc = curc; bestY = copy(Yc); bestA = copy(Ac)
    elite = Tuple{Float64,BitMatrix,BitVector}[]
    function push_elite!(c, Y, A)
        for e in elite
            abs(e[1] - c) < 1e-6 && return
        end
        if length(elite) < 6
            push!(elite, (c, copy(Y), copy(A)))
        else
            wi = 1
            for k in 2:length(elite)
                if elite[k][1] > elite[wi][1]; wi = k; end
            end
            if c < elite[wi][1]; elite[wi] = (c, copy(Y), copy(A)); end
        end
    end
    push_elite!(curc, Yc, Ac)
    sd = Ref{UInt64}(0x2545F4914F6CDD1D)
    function rnd(m::Int)
        sd[] = sd[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((sd[] >> 33) % UInt64(max(m, 1))) + 1
    end
    it = 0; stall = 0
    while time() < tl
        it += 1
        Y2 = copy(Yc); A2 = copy(Ac)
        fill!(act, false); fill!(pact, false)
        typ = it % 6
        setl = Tuple{Int,Int}[]
        for i in 1:n, s in 1:N
            if Y2[i, s]; push!(setl, (i, s)); end
        end
        if typ == 0 || typ == 5
            kk = min(length(setl), 1 + rnd(3))
            for _ in 1:kk
                isempty(setl) && break
                p = rnd(length(setl))
                i, s = setl[p]
                Y2[i, s] = false; touch!(i, s)
                deleteat!(setl, p)
            end
            if typ == 5
                ri = rnd(n); rs = rnd(N)
                Y2[ri, rs] = true; touch!(ri, rs)
            end
        elseif typ == 1
            i = rnd(n)
            act[i] = true
            for s in 1:N
                if Y2[i, s]; Y2[i, s] = false; touch!(i, s); end
            end
            s0 = rnd(N)
            Y2[i, s0] = true; touch!(i, s0)
        elseif typ == 2
            a = rnd(N)
            for s in a:min(N, a + 2), i in 1:n
                if Y2[i, s]; Y2[i, s] = false; touch!(i, s); end
            end
            for s in a:min(N, a + 2); pact[s] = true; end
        elseif typ == 3
            for _ in 1:2
                isempty(setl) && break
                p = rnd(length(setl))
                i, s = setl[p]
                s2 = clamp(s + rnd(11) - 6, 1, N)
                if !Y2[i, s2]
                    Y2[i, s] = false; Y2[i, s2] = true
                    touch!(i, s); touch!(i, s2)
                end
            end
        else
            done = false
            if pm_ok
                pts = [t for t in 1:N if A2[t] && !fixed1[t]]
                if !isempty(pts)
                    t = pts[rnd(length(pts))]
                    cands = Int[]
                    for t2 in max(1, t - 3):min(N, t + 3)
                        (t2 == t || A2[t2]) && continue
                        A3 = copy(A2); A3[t] = false; A3[t2] = true
                        if valid_alpha(A3); push!(cands, t2); end
                    end
                    if !isempty(cands)
                        t2 = cands[rnd(length(cands))]
                        A2[t] = false; A2[t2] = true; done = true
                        lo = max(1, min(t, t2) - 1)
                        hi = max(t, t2) + 1
                        while hi < N && !A2[hi]; hi += 1; end
                        hi = min(hi, N)
                        for s in lo:hi
                            pact[s] = true
                            for i in 1:n
                                if Y2[i, s]; act[i] = true; end
                            end
                        end
                    end
                end
            end
            if !done && !isempty(setl)
                i, s = setl[rnd(length(setl))]
                Y2[i, s] = false; touch!(i, s)
            end
        end
        c = full(Y2, A2)
        c = ls!(Y2, A2, c, tl)
        if c < bestc - 1e-6 && time() < tl
            fill!(act, true); fill!(pact, true)
            c = ls!(Y2, A2, c, tl)
        end
        push_elite!(c, Y2, A2)
        if c < bestc - 1e-6
            bestc = c; bestY = copy(Y2); bestA = copy(A2)
            Yc = Y2; Ac = A2; curc = c; stall = 0
        else
            stall += 1
            prog = (time() - t_start) / max(tl - t_start, 1e-6)
            if c < curc - 1e-6 || c <= curc + 0.002 * max(1.0 - prog, 0.0) * abs(curc)
                Yc = Y2; Ac = A2; curc = c
            end
            if stall >= 50
                Yc = copy(bestY); Ac = copy(bestA); curc = bestc; stall = 0
            end
        end
    end
    oldobj = objval(fsd)
    bestsol = fsd; bestobj = oldobj; src = "kept"
    sort!(elite, by = e -> e[1])
    for (k, e) in enumerate(elite)
        if k > 1 && time() > t_start + 0.95 * budget - 0.2; break; end
        Yb = e[2]; Ab = e[3]
        lastv, use, cst = pm_info(Ab)
        R = Rvec(use)
        if uniform
            Xe, Re = ex_mat(Yb, R)
            sol = build_sol(Ab, Xe, Re); ob = objval(sol)
            if ob < bestobj - 1e-6
                bestobj = ob; bestsol = sol; src = "exact_u"
            end
        end
        cg, Xg, Rg = evalY(Yb, R)
        sol = build_sol(Ab, Xg, Rg); ob = objval(sol)
        if ob < bestobj - 1e-6
            bestobj = ob; bestsol = sol; src = "greedy"
        end
        if rhoconst && !uniform
            ce, Xe2, Re2 = evalExact(Yb, R)
            sol = build_sol(Ab, Xe2, Re2); ob = objval(sol)
            if ob < bestobj - 1e-6
                bestobj = ob; bestsol = sol; src = "exact"
            end
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => bestsol, "diagnostics" => Dict{String,Any}("ils_iters" => it, "old" => oldobj, "new" => bestobj, "src" => src, "uniform" => uniform))
end