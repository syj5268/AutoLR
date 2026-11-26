function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    orig = lr.original
    model = orig.model
    vnames = String[String(v) for v in orig.variable_names]
    function pname(nm::AbstractString)
        parts = split(nm, '_')
        if length(parts) == 3
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
            if a !== nothing && b !== nothing
                return (String(parts[1]), a, b)
            end
        elseif length(parts) == 2
            a = tryparse(Int, parts[2])
            if a !== nothing
                return (String(parts[1]), a, -1)
            end
        end
        return ("", -1, -1)
    end
    function extract()
        n = 0
        T = 0
        for nm in vnames
            k, a, b = pname(nm)
            if k == "x" && a >= 1 && b >= 1
                n = max(n, a); T = max(T, b)
            end
        end
        xn = fill("", n, T); yn = fill("", n, T); invn = fill("", n, T + 1)
        for nm in vnames
            k, a, b = pname(nm)
            if 1 <= a <= n
                if k == "x" && 1 <= b <= T
                    xn[a, b] = nm
                elseif k == "y" && 1 <= b <= T
                    yn[a, b] = nm
                elseif k == "Inv" && 0 <= b <= T
                    invn[a, b + 1] = nm
                end
            end
        end
        Pc = zeros(n, T); Hc = zeros(n, T); Sc = zeros(n, T)
        of = objective_function(model)
        objterms = Tuple{String,Float64}[]
        for (v, c) in of.terms
            vn = name(v)
            push!(objterms, (vn, Float64(c)))
            k, a, b = pname(vn)
            if 1 <= a <= n && 1 <= b <= T
                if k == "x"
                    Pc[a, b] += c
                elseif k == "Inv"
                    Hc[a, b] += c
                elseif k == "y"
                    Sc[a, b] += c
                end
            end
        end
        objconst = Float64(of.constant)
        d = zeros(n, T); C = fill(Inf, T)
        nfound = 0
        try
            for r in orig.constraint_data
                k, a, b = pname(String(r.name))
                if k == "c2" && 1 <= a <= n && 1 <= b <= T
                    d[a, b] = Float64(r.rhs); nfound += 1
                elseif k == "c3" && b == -1 && 1 <= a <= T
                    C[a] = Float64(r.rhs)
                end
            end
        catch
            nfound = 0
        end
        if nfound == 0
            fill!(C, Inf)
            for (F, S) in list_of_constraint_types(model)
                F <: GenericAffExpr || continue
                for cref in all_constraints(model, F, S)
                    k, a, b = pname(name(cref))
                    (k == "c2" || k == "c3") || continue
                    st = constraint_object(cref).set
                    rhs = hasproperty(st, :value) ? Float64(st.value) : (hasproperty(st, :upper) ? Float64(st.upper) : (hasproperty(st, :lower) ? Float64(st.lower) : 0.0))
                    if k == "c2" && 1 <= a <= n && 1 <= b <= T
                        d[a, b] = rhs
                    elseif k == "c3" && b == -1 && 1 <= a <= T
                        C[a] = rhs
                    end
                end
            end
        end
        Hcum = zeros(n, T + 1)
        for i in 1:n, k in 2:(T + 1)
            Hcum[i, k] = Hcum[i, k - 1] + Hc[i, k - 1]
        end
        return (n = n, T = T, xn = xn, yn = yn, invn = invn, Pc = Pc, Sc = Sc, Hcum = Hcum, d = d, C = C, objterms = objterms, objconst = objconst)
    end
    D = extract()
    n = D.n; T = D.T; Pc = D.Pc; Sc = D.Sc; Hcum = D.Hcum; d = D.d; C = D.C
    xn = D.xn; yn = D.yn; invn = D.invn; objterms = D.objterms; objconst = D.objconst
    hseg(i, lo, hi) = Hcum[i, hi] - Hcum[i, lo]
    X = zeros(n, T)
    nd = copy(d)
    Dn = zeros(T)
    for t in 1:T, i in 1:n
        Dn[t] += nd[i, t]
    end
    num = zeros(n)
    nxt = zeros(Int, n)
    nforced = 0
    nextend = 0
    for t in 1:T
        rem = C[t]
        for i in 1:n
            q = nd[i, t]
            if q > 1e-9
                X[i, t] += q
                rem -= q
            end
            nd[i, t] = 0.0
        end
        Dn[t] = 0.0
        for i in 1:n
            num[i] = X[i, t] > 1e-9 ? Sc[i, t] : 0.0
        end
        iter = 0
        while iter < 20000
            iter += 1
            S = 0.0; best = 0.0; kf = 0
            for k in (t + 1):T
                S += Dn[k] - C[k]
                if S > best + 1e-9
                    best = S; kf = k
                end
            end
            (kf == 0 || rem <= 1e-9) && break
            bi = 0; bu = 0; bc = Inf
            for u in (t + 1):kf, i in 1:n
                q = nd[i, u]
                q > 1e-9 || continue
                qq = min(q, best, rem)
                c = Pc[i, t] - Pc[i, u] + hseg(i, t, u) + (X[i, t] > 1e-9 ? 0.0 : Sc[i, t] / qq)
                if c < bc
                    bc = c; bi = i; bu = u
                end
            end
            bi == 0 && break
            qq = min(nd[bi, bu], best, rem)
            if X[bi, t] <= 1e-9
                num[bi] = Sc[bi, t]
            end
            X[bi, t] += qq
            nd[bi, bu] -= qq
            if nd[bi, bu] < 1e-9
                nd[bi, bu] = 0.0
            end
            Dn[bu] -= qq
            rem -= qq
            num[bi] += qq * (Pc[bi, t] - Pc[bi, bu] + hseg(bi, t, bu))
            nforced += 1
        end
        for i in 1:n
            nxt[i] = T + 1
            if X[i, t] > 1e-9
                u = t + 1
                while u <= T && nd[i, u] <= 1e-9
                    u += 1
                end
                nxt[i] = u
            end
        end
        while true
            bi = 0; br = -Inf
            for i in 1:n
                X[i, t] > 1e-9 || continue
                u = nxt[i]
                u > T && continue
                q = nd[i, u]
                q <= rem + 1e-9 || continue
                AC = num[i] / (u - t)
                num2 = num[i] + q * (Pc[i, t] - Pc[i, u] + hseg(i, t, u))
                AC2 = num2 / (u - t + 1)
                if AC2 < AC - 1e-12
                    ratio = (AC - AC2) / max(q, 1e-9)
                    if ratio > br
                        br = ratio; bi = i
                    end
                end
            end
            bi == 0 && break
            u = nxt[bi]
            q = nd[bi, u]
            num[bi] += q * (Pc[bi, t] - Pc[bi, u] + hseg(bi, t, u))
            X[bi, t] += q
            nd[bi, u] = 0.0
            Dn[u] -= q
            rem -= q
            nextend += 1
            u2 = u + 1
            while u2 <= T && nd[bi, u2] <= 1e-9
                u2 += 1
            end
            nxt[bi] = u2
        end
    end
    load = zeros(T)
    for t in 1:T, i in 1:n
        load[t] += X[i, t]
    end
    nshift = 0
    for t in T:-1:1
        guard = 0
        while load[t] - C[t] > 1e-9 && guard < 10000
            guard += 1
            over = load[t] - C[t]
            bi = 0; bb = 0; bc = Inf
            for i in 1:n
                X[i, t] > 1e-9 || continue
                for b in 1:(t - 1)
                    sl = C[b] - load[b]
                    sl > 1e-9 || continue
                    amt = min(over, X[i, t], sl)
                    c = Pc[i, b] - Pc[i, t] + hseg(i, b, t) + (X[i, b] > 1e-9 ? 0.0 : Sc[i, b] / amt)
                    if c < bc
                        bc = c; bi = i; bb = b
                    end
                end
            end
            bi == 0 && break
            amt = min(over, X[bi, t], C[bb] - load[bb])
            X[bi, t] -= amt
            if X[bi, t] < 1e-9
                X[bi, t] = 0.0
            end
            X[bi, bb] += amt
            load[t] -= amt
            load[bb] += amt
            nshift += 1
        end
    end
    vals = Dict{String,Float64}()
    for nm in vnames
        vals[nm] = 0.0
    end
    for i in 1:n
        acc = 0.0
        for t in 1:T
            xv = X[i, t] > 1e-9 ? X[i, t] : 0.0
            acc += xv - d[i, t]
            iv = acc > 0.0 ? acc : 0.0
            if t == T && abs(acc) < 1e-6
                iv = 0.0
            end
            if xn[i, t] != ""
                vals[xn[i, t]] = xv
            end
            if yn[i, t] != ""
                vals[yn[i, t]] = xv > 0.0 ? 1.0 : 0.0
            end
            if invn[i, t + 1] != ""
                vals[invn[i, t + 1]] = iv
            end
        end
    end
    obj = objconst
    for (nm, c) in objterms
        obj += c * get(vals, nm, 0.0)
    end
    diag = Dict{String,Any}("objective" => obj, "forced_steps" => nforced, "extensions" => nextend, "backward_shifts" => nshift)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = 30.0
    try
        budget = Float64(primal_cfg["max_runtime_sec"])
    catch
        budget = 30.0
    end
    deadline = tstart + 0.86 * budget
    orig = lr.original
    model = orig.model
    vnames = String[String(v) for v in orig.variable_names]
    fs = Dict{String,Float64}()
    for (k, v) in feasible_solution
        fs[String(k)] = Float64(v)
    end
    function pname(nm::AbstractString)
        parts = split(nm, '_')
        if length(parts) == 3
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
            if a !== nothing && b !== nothing
                return (String(parts[1]), a, b)
            end
        elseif length(parts) == 2
            a = tryparse(Int, parts[2])
            if a !== nothing
                return (String(parts[1]), a, -1)
            end
        end
        return ("", -1, -1)
    end
    function extract()
        n = 0
        T = 0
        for nm in vnames
            k, a, b = pname(nm)
            if k == "x" && a >= 1 && b >= 1
                n = max(n, a); T = max(T, b)
            end
        end
        xn = fill("", n, T); yn = fill("", n, T); invn = fill("", n, T + 1)
        for nm in vnames
            k, a, b = pname(nm)
            if 1 <= a <= n
                if k == "x" && 1 <= b <= T
                    xn[a, b] = nm
                elseif k == "y" && 1 <= b <= T
                    yn[a, b] = nm
                elseif k == "Inv" && 0 <= b <= T
                    invn[a, b + 1] = nm
                end
            end
        end
        Pc = zeros(n, T); Hc = zeros(n, T); Sc = zeros(n, T)
        of = objective_function(model)
        objterms = Tuple{String,Float64}[]
        for (v, c) in of.terms
            vn = name(v)
            push!(objterms, (vn, Float64(c)))
            k, a, b = pname(vn)
            if 1 <= a <= n && 1 <= b <= T
                if k == "x"
                    Pc[a, b] += c
                elseif k == "Inv"
                    Hc[a, b] += c
                elseif k == "y"
                    Sc[a, b] += c
                end
            end
        end
        objconst = Float64(of.constant)
        d = zeros(n, T); C = fill(Inf, T)
        nfound = 0
        try
            for r in orig.constraint_data
                k, a, b = pname(String(r.name))
                if k == "c2" && 1 <= a <= n && 1 <= b <= T
                    d[a, b] = Float64(r.rhs); nfound += 1
                elseif k == "c3" && b == -1 && 1 <= a <= T
                    C[a] = Float64(r.rhs)
                end
            end
        catch
            nfound = 0
        end
        if nfound == 0
            fill!(C, Inf)
            for (F, S) in list_of_constraint_types(model)
                F <: GenericAffExpr || continue
                for cref in all_constraints(model, F, S)
                    k, a, b = pname(name(cref))
                    (k == "c2" || k == "c3") || continue
                    st = constraint_object(cref).set
                    rhs = hasproperty(st, :value) ? Float64(st.value) : (hasproperty(st, :upper) ? Float64(st.upper) : (hasproperty(st, :lower) ? Float64(st.lower) : 0.0))
                    if k == "c2" && 1 <= a <= n && 1 <= b <= T
                        d[a, b] = rhs
                    elseif k == "c3" && b == -1 && 1 <= a <= T
                        C[a] = rhs
                    end
                end
            end
        end
        Hcum = zeros(n, T + 1)
        for i in 1:n, k in 2:(T + 1)
            Hcum[i, k] = Hcum[i, k - 1] + Hc[i, k - 1]
        end
        return (n = n, T = T, xn = xn, yn = yn, invn = invn, Pc = Pc, Sc = Sc, Hcum = Hcum, d = d, C = C, objterms = objterms, objconst = objconst)
    end
    fallback(reason) = Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("improved" => false, "reason" => reason))
    D = extract()
    n = D.n; T = D.T; Pc = D.Pc; Sc = D.Sc; Hcum = D.Hcum; d = D.d; C = D.C
    xn = D.xn; yn = D.yn; invn = D.invn; objterms = D.objterms; objconst = D.objconst
    hseg(i, lo, hi) = Hcum[i, hi] - Hcum[i, lo]
    function objval(vals)
        o = objconst
        for (nm, c) in objterms
            o += c * get(vals, nm, 0.0)
        end
        return o
    end
    function feasible_X(Xm)
        for t in 1:T
            s = 0.0
            for i in 1:n
                Xm[i, t] < -1e-9 && return false
                s += Xm[i, t] > 1e-9 ? Xm[i, t] : 0.0
            end
            s > C[t] + 1e-6 && return false
        end
        for i in 1:n
            acc = 0.0
            for t in 1:T
                acc += (Xm[i, t] > 1e-9 ? Xm[i, t] : 0.0) - d[i, t]
                acc < -1e-6 && return false
            end
            abs(acc) > 1e-6 && return false
        end
        return true
    end
    function build_vals(Xm)
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = get(fs, nm, 0.0)
        end
        for i in 1:n
            if invn[i, 1] != ""
                vals[invn[i, 1]] = 0.0
            end
            acc = 0.0
            for t in 1:T
                xv = Xm[i, t] > 1e-9 ? Xm[i, t] : 0.0
                acc += xv - d[i, t]
                iv = acc > 0.0 ? acc : 0.0
                if t == T && abs(acc) < 1e-6
                    iv = 0.0
                end
                if xn[i, t] != ""
                    vals[xn[i, t]] = xv
                end
                if yn[i, t] != ""
                    vals[yn[i, t]] = xv > 0.0 ? 1.0 : 0.0
                end
                if invn[i, t + 1] != ""
                    vals[invn[i, t + 1]] = iv
                end
            end
        end
        return vals
    end
    (n == 0 || T == 0) && return fallback("empty")
    X = zeros(n, T)
    for i in 1:n, t in 1:T
        if xn[i, t] != ""
            v = get(fs, xn[i, t], 0.0)
            X[i, t] = v > 1e-9 ? v : 0.0
        end
    end
    feasible_X(X) || return fallback("input_check")
    INV = zeros(n, T + 1)
    load = zeros(T)
    for i in 1:n, t in 1:T
        INV[i, t + 1] = INV[i, t] + X[i, t] - d[i, t]
        load[t] += X[i, t]
    end
    Hc = zeros(n, T)
    for i in 1:n, t in 1:T
        Hc[i, t] = Hcum[i, t + 1] - Hcum[i, t]
    end
    function mv!(i, a, b, q)
        X[i, a] -= q
        if X[i, a] < 1e-9
            X[i, a] = 0.0
        end
        X[i, b] += q
        load[a] -= q
        load[b] += q
        if b < a
            for k in (b + 1):a
                INV[i, k] += q
            end
        else
            for k in (a + 1):b
                INV[i, k] -= q
            end
        end
        return nothing
    end
    function try_close(i, a)
        q = X[i, a]
        cands = Int[]
        for b in 1:T
            if b != a && X[i, b] > 1e-9
                push!(cands, b)
            end
        end
        isempty(cands) && return false
        ucost(b) = b < a ? (Pc[i, b] - Pc[i, a] + hseg(i, b, a)) : (Pc[i, b] - Pc[i, a] - hseg(i, a, b))
        sort!(cands, by = ucost)
        tmp = INV[i, :]
        remq = q
        cost = 0.0
        plan_b = Int[]
        plan_q = Float64[]
        for b in cands
            uc = ucost(b)
            if cost + remq * uc >= Sc[i, a] - 1e-7
                return false
            end
            sl = C[b] - load[b]
            sl > 1e-9 || continue
            amt = 0.0
            if b < a
                amt = min(remq, sl)
                for k in (b + 1):a
                    tmp[k] += amt
                end
            else
                mi = Inf
                for k in (a + 1):b
                    mi = min(mi, tmp[k])
                end
                amt = min(remq, sl, mi)
                amt > 1e-9 || continue
                for k in (a + 1):b
                    tmp[k] -= amt
                end
            end
            cost += amt * uc
            push!(plan_b, b)
            push!(plan_q, amt)
            remq -= amt
            remq <= 1e-9 && break
        end
        remq > 1e-9 && return false
        (cost - Sc[i, a]) < -1e-7 || return false
        for k in 1:length(plan_b)
            mv!(i, a, plan_b[k], plan_q[k])
        end
        return true
    end
    function try_push(i, a)
        xa = X[i, a]
        bestd = -1e-7; bb = 0; bq = 0.0
        mi = Inf
        for b in (a + 1):T
            mi = min(mi, INV[i, b])
            mi <= 1e-9 && break
            sl = C[b] - load[b]
            sl > 1e-9 || continue
            qv = min(xa, mi, sl)
            full = qv >= xa - 1e-9
            if full
                qv = xa
            end
            dl = qv * (Pc[i, b] - Pc[i, a] - hseg(i, a, b)) + (X[i, b] > 1e-9 ? 0.0 : Sc[i, b]) - (full ? Sc[i, a] : 0.0)
            if dl < bestd
                bestd = dl; bb = b; bq = qv
            end
        end
        bb == 0 && return false
        mv!(i, a, bb, bq)
        return true
    end
    function try_swap(j, c)
        q = X[j, c]
        q > 1e-9 || return false
        tp = 0
        for t in (c - 1):-1:1
            if X[j, t] > 1e-9
                tp = t
                break
            end
        end
        tp == 0 && return false
        t = tp
        r = q - (C[t] - load[t])
        r <= 1e-9 && return false
        base = q * (Pc[j, t] - Pc[j, c] + hseg(j, t, c)) - Sc[j, c]
        base < -1e-7 || return false
        bestd = -1e-7; bk = 0; be = 0
        for k in 1:n
            k == j && continue
            X[k, t] >= r - 1e-9 || continue
            rr = min(r, X[k, t])
            closeK = (X[k, t] - rr <= 1e-9) ? Sc[k, t] : 0.0
            mi = Inf
            for e in (t + 1):T
                mi = min(mi, INV[k, e])
                mi < rr - 1e-9 && break
                sl = C[e] - load[e] + (e == c ? q : 0.0)
                sl >= rr - 1e-9 || continue
                dl = base + rr * (Pc[k, e] - Pc[k, t] - hseg(k, t, e)) + (X[k, e] > 1e-9 ? 0.0 : Sc[k, e]) - closeK
                if dl < bestd
                    bestd = dl; bk = k; be = e
                end
            end
            for b in 1:(t - 1)
                sl = C[b] - load[b]
                sl >= rr - 1e-9 || continue
                dl = base + rr * (Pc[k, b] - Pc[k, t] + hseg(k, b, t)) + (X[k, b] > 1e-9 ? 0.0 : Sc[k, b]) - closeK
                if dl < bestd
                    bestd = dl; bk = k; be = b
                end
            end
        end
        bk == 0 && return false
        rr = min(r, X[bk, t])
        mv!(bk, t, be, rr)
        mv!(j, c, t, q)
        return true
    end
    function recompute_inv!(i)
        INV[i, 1] = 0.0
        for t in 1:T
            INV[i, t + 1] = INV[i, t] + X[i, t] - d[i, t]
        end
        return nothing
    end
    function setrow!(i, row)
        for t in 1:T
            load[t] += row[t] - X[i, t]
            X[i, t] = row[t]
        end
        recompute_inv!(i)
        return nothing
    end
    function itemcost(i)
        c = 0.0; inv = 0.0
        for t in 1:T
            xv = X[i, t]
            if xv > 1e-9
                c += Pc[i, t] * xv + Sc[i, t]
            end
            inv += xv - d[i, t]
            c += Hc[i, t] * (inv > 0.0 ? inv : 0.0)
        end
        return c
    end
    function rowcost(i, row)
        c = 0.0; inv = 0.0
        for t in 1:T
            xv = row[t]
            if xv > 1e-9
                c += Pc[i, t] * xv + Sc[i, t]
            end
            inv += xv - d[i, t]
            c += Hc[i, t] * (inv > 0.0 ? inv : 0.0)
        end
        return c
    end
    function totcost()
        s = 0.0
        for i in 1:n
            s += itemcost(i)
        end
        return s
    end
    function resid(i)
        R = zeros(T)
        for t in 1:T
            r = C[t] - load[t] + X[i, t]
            R[t] = r > 0.0 ? r : 0.0
        end
        return R
    end
    function dp_plan(i, sv, R)
        Dp = zeros(T + 1); Wp = zeros(T + 1)
        for k in 1:T
            Dp[k + 1] = Dp[k] + d[i, k]
            Wp[k + 1] = Wp[k] + d[i, k] * Hcum[i, k]
        end
        F = fill(Inf, T + 1); F[1] = 0.0
        cu = zeros(Int, T + 1); ct = zeros(Int, T + 1)
        for v in 1:T
            need = 0.0; cB = 0.0
            for u in v:-1:1
                cB += Hc[i, u] * need
                need += d[i, u]
                pr = min(need, R[u])
                if pr > 1e-9
                    cB += pr * Pc[i, u] + sv[u]
                    need -= pr
                    if need < 1e-9
                        need = 0.0
                    end
                end
                Fu = F[u]
                Fu < Inf || continue
                if need <= 1e-9
                    cand = Fu + cB
                    if cand < F[v + 1] - 1e-12
                        F[v + 1] = cand; cu[v + 1] = u; ct[v + 1] = 2
                    end
                end
                Ds = Dp[v + 1] - Dp[u]
                if Ds > 1e-9 && Ds <= R[u] + 1e-9
                    cA = Fu + sv[u] + Pc[i, u] * Ds + (Wp[v + 1] - Wp[u]) - Hcum[i, u] * Ds
                    if cA < F[v + 1] - 1e-12
                        F[v + 1] = cA; cu[v + 1] = u; ct[v + 1] = 1
                    end
                end
            end
        end
        F[T + 1] < Inf || return nothing
        row = zeros(T)
        v = T
        while v >= 1
            u = cu[v + 1]
            u >= 1 || return nothing
            if ct[v + 1] == 1
                row[u] = Dp[v + 1] - Dp[u]
            else
                need = 0.0
                for t in v:-1:u
                    need += d[i, t]
                    pr = min(need, R[t])
                    if pr > 1e-9
                        row[t] = pr
                        need -= pr
                        if need < 1e-9
                            need = 0.0
                        end
                    end
                end
                need > 1e-6 && return nothing
            end
            v = u - 1
        end
        return row
    end
    function try_replan(i)
        R = resid(i)
        sv = Sc[i, :]
        row = dp_plan(i, sv, R)
        row === nothing && return false
        if rowcost(i, row) < itemcost(i) - 1e-7
            setrow!(i, row)
            return true
        end
        return false
    end
    cnt = zeros(Int, 8)
    function local_search(dl)
        improved = true
        passes = 0
        while improved && passes < 500
            improved = false
            passes += 1
            for i in 1:n
                time() > dl && return passes
                if try_replan(i)
                    cnt[4] += 1; improved = true
                end
                for a in 1:T
                    X[i, a] > 1e-9 || continue
                    if try_close(i, a)
                        cnt[1] += 1; improved = true
                        continue
                    end
                    if try_push(i, a)
                        cnt[2] += 1; improved = true
                    end
                    if X[i, a] > 1e-9 && try_swap(i, a)
                        cnt[3] += 1; improved = true
                    end
                end
            end
        end
        return passes
    end
    rs = Ref{UInt64}(0x9E3779B97F4A7C15)
    function rnd()
        rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Float64(rs[] >> 11) / 9007199254740992.0
    end
    rint(k) = min(k, 1 + Int(floor(rnd() * k)))
    function shuffle_v!(v)
        for k in length(v):-1:2
            j = rint(k)
            v[k], v[j] = v[j], v[k]
        end
        return v
    end
    function restore!(M)
        for i in 1:n, t in 1:T
            X[i, t] = M[i, t]
        end
        fill!(load, 0.0)
        for i in 1:n, t in 1:T
            load[t] += X[i, t]
        end
        for i in 1:n
            recompute_inv!(i)
        end
        return nothing
    end
    ecost = fill(Inf, T, T)
    eitem = zeros(Int, T, T)
    ecap = zeros(T, T)
    function flow_opt!(maxcyc, dl)
        V = T + 1
        ncyc = 0
        while ncyc < maxcyc && time() < dl
            fill!(ecost, Inf); fill!(eitem, 0)
            for i in 1:n
                for a in 1:T
                    xa = X[i, a]
                    xa > 1e-9 || continue
                    for b in 1:(a - 1)
                        X[i, b] > 1e-9 || continue
                        c = Pc[i, b] - Pc[i, a] + hseg(i, b, a)
                        if c < ecost[a, b]
                            ecost[a, b] = c; eitem[a, b] = i; ecap[a, b] = xa
                        end
                    end
                    mi = Inf
                    for b in (a + 1):T
                        mi = min(mi, INV[i, b])
                        mi <= 1e-9 && break
                        X[i, b] > 1e-9 || continue
                        c = Pc[i, b] - Pc[i, a] - hseg(i, a, b)
                        if c < ecost[a, b]
                            ecost[a, b] = c; eitem[a, b] = i; ecap[a, b] = min(xa, mi)
                        end
                    end
                end
            end
            eu = Int[]; ev = Int[]; ew = Float64[]
            for a in 1:T, b in 1:T
                eitem[a, b] > 0 || continue
                push!(eu, a); push!(ev, b); push!(ew, ecost[a, b])
            end
            for t in 1:T
                push!(eu, V); push!(ev, t); push!(ew, 0.0)
                if C[t] - load[t] > 1e-9
                    push!(eu, t); push!(ev, V); push!(ew, 0.0)
                end
            end
            dist = zeros(V); pred = zeros(Int, V); px = 0
            for it in 1:V
                px = 0
                for e in eachindex(eu)
                    u = eu[e]; v = ev[e]
                    ndv = dist[u] + ew[e]
                    if ndv < dist[v] - 1e-9
                        dist[v] = ndv; pred[v] = u; px = v
                    end
                end
                px == 0 && break
            end
            px == 0 && break
            x = px
            for k in 1:V
                pred[x] == 0 && break
                x = pred[x]
            end
            pred[x] == 0 && break
            cyc = Int[x]
            y = pred[x]
            while y != x && y != 0 && length(cyc) <= V + 1
                push!(cyc, y)
                y = pred[y]
            end
            y != x && break
            L = reverse(cyc)
            m = length(L)
            m >= 2 || break
            ccost = 0.0
            theta = Inf
            okc = true
            for j in 1:m
                u = L[j]; v = L[j == m ? 1 : j + 1]
                if u == V
                    continue
                elseif v == V
                    sl = C[u] - load[u]
                    if sl <= 1e-9
                        okc = false; break
                    end
                    theta = min(theta, sl)
                else
                    if eitem[u, v] == 0
                        okc = false; break
                    end
                    ccost += ecost[u, v]
                    theta = min(theta, ecap[u, v])
                end
            end
            okc || break
            (ccost < -1e-7 && theta > 1e-9 && theta < Inf) || break
            Xs = copy(X)
            c0 = totcost()
            fail = false
            for j in 1:m
                u = L[j]; v = L[j == m ? 1 : j + 1]
                (u == V || v == V) && continue
                i = eitem[u, v]
                cap = X[i, u]
                if v > u
                    for k in (u + 1):v
                        cap = min(cap, INV[i, k])
                    end
                end
                if cap < theta - 1e-9
                    fail = true; break
                end
                mv!(i, u, v, theta)
            end
            if !fail
                for t in 1:T
                    if load[t] > C[t] + 1e-7
                        fail = true; break
                    end
                end
            end
            if !fail
                c1 = totcost()
                if c1 >= c0 - 1e-7
                    fail = true
                end
            end
            if fail
                restore!(Xs)
                break
            end
            ncyc += 1
            cnt[5] += 1
        end
        return ncyc
    end
    local_search(deadline)
    for r in 1:30
        time() > deadline && break
        k = flow_opt!(2000, deadline)
        k == 0 && break
        local_search(deadline)
    end
    bestX = copy(X)
    bestc = totcost()
    initc = bestc
    iters = 0
    nimp = 0
    nfail = 0
    zr = zeros(T)
    while time() < deadline
        iters += 1
        frac = (time() - tstart) / max(deadline - tstart, 1e-9)
        K = min(n, 2 + Int(floor(rnd() * 5)))
        sel = Int[]
        if rnd() < 0.5
            t0 = rint(T)
            cands = Int[]
            for i in 1:n
                if X[i, t0] > 1e-9
                    push!(cands, i)
                end
            end
            shuffle_v!(cands)
            for i in cands
                length(sel) >= K && break
                push!(sel, i)
            end
        end
        guard = 0
        while length(sel) < K && guard < 1000
            guard += 1
            i = rint(n)
            (i in sel) || push!(sel, i)
        end
        shuffle_v!(sel)
        Xsave = copy(X)
        for i in sel
            setrow!(i, zr)
        end
        ok = true
        for i in sel
            sv = zeros(T)
            for t in 1:T
                sv[t] = Sc[i, t] * (0.5 + rnd())
            end
            R = resid(i)
            row = dp_plan(i, sv, R)
            if row === nothing
                ok = false
                break
            end
            setrow!(i, row)
        end
        if !ok
            nfail += 1
            restore!(Xsave)
            continue
        end
        local_search(deadline)
        c = totcost()
        if c < bestc * 1.003 && time() < deadline
            k = flow_opt!(300, deadline)
            if k > 0
                local_search(deadline)
                c = totcost()
            end
        end
        if c < bestc - 1e-7
            bestX = copy(X); bestc = c; nimp += 1
        elseif c <= bestc * (1.0 + 0.002 * max(0.0, 1.0 - frac))
        else
            restore!(bestX)
        end
    end
    restore!(bestX)
    feasible_X(X) || return fallback("result_check")
    vals = build_vals(X)
    newobj = objval(vals)
    oldobj = objval(fs)
    if newobj < oldobj - 1e-7
        diag = Dict{String,Any}("improved" => true, "objective" => newobj, "initial_objective" => oldobj, "ils_iters" => iters, "ils_improvements" => nimp, "ils_fail" => nfail, "close_moves" => cnt[1], "push_moves" => cnt[2], "swap_moves" => cnt[3], "replan_moves" => cnt[4], "flow_cycles" => cnt[5])
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
    end
    return fallback("no_improvement")
end
