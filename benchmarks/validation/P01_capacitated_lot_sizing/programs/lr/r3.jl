function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    if haskey(primal_cfg, "max_runtime_sec")
        try
            budget = Float64(primal_cfg["max_runtime_sec"])
        catch
            budget = 30.0
        end
    end
    EPS = 1e-7
    orig = lr.original
    vnames = orig.variable_names
    info = Dict{String,NTuple{3,Int}}()
    ni_ = 0
    nt_ = 0
    for nm0 in vnames
        nm = string(nm0)
        parts = split(nm, '_')
        length(parts) == 3 || continue
        k = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : (parts[1] == "Inv" ? 3 : 0))
        k == 0 && continue
        ii = tryparse(Int, parts[2])
        tt = tryparse(Int, parts[3])
        (ii === nothing || tt === nothing) && continue
        info[nm] = (k, ii, tt)
        ni_ = max(ni_, ii)
        k != 3 && (nt_ = max(nt_, tt))
    end
    NI = ni_
    NT = nt_
    p = zeros(NI)
    h = zeros(NI)
    sc = zeros(NI)
    for (v, c) in objective_function(orig.model).terms
        key = get(info, name(v), (0, 0, 0))
        if key[1] == 1
            p[key[2]] = c
        elseif key[1] == 2
            sc[key[2]] = c
        elseif key[1] == 3 && key[3] >= 1
            h[key[2]] = c
        end
    end
    function tovd(v)
        return v isa AbstractDict ? v : Dict{String,Any}()
    end
    function getv(dct, nm)
        val = get(dct, nm, 0.0)
        return val isa Number ? Float64(val) : 0.0
    end
    rv = tovd(get(raw_data, "variables", nothing))
    d = zeros(NI, NT)
    gotd = false
    for rec in orig.constraint_data
        nm = string(rec.name)
        startswith(nm, "c2_") || continue
        parts = split(nm, '_')
        length(parts) == 3 || continue
        ii = tryparse(Int, parts[2])
        tt = tryparse(Int, parts[3])
        (ii === nothing || tt === nothing) && continue
        (1 <= ii <= NI && 1 <= tt <= NT) || continue
        d[ii, tt] = Float64(rec.rhs)
        gotd = true
    end
    if !gotd
        for i in 1:NI, t in 1:NT
            d[i, t] = max(0.0, round(getv(rv, "Inv_$(i)_$(t-1)") + getv(rv, "x_$(i)_$(t)") - getv(rv, "Inv_$(i)_$(t)")))
        end
    end
    C = fill(Inf, NT)
    rel = lr.relaxed_data
    pos2t = zeros(Int, length(rel))
    for (kk, rec) in enumerate(rel)
        nm = string(rec.name)
        parts = split(nm, '_')
        tk = length(parts) >= 2 ? tryparse(Int, parts[end]) : nothing
        tk === nothing && (tk = kk)
        if 1 <= tk <= NT
            C[tk] = Float64(rec.rhs)
            pos2t[kk] = tk
        end
    end
    function total_cost(x)
        c = 0.0
        for i in 1:NI
            inv = 0.0
            for t in 1:NT
                xv = x[i, t]
                c += p[i] * xv
                if xv > EPS
                    c += sc[i]
                end
                inv += xv - d[i, t]
                c += h[i] * inv
            end
        end
        return c
    end
    function plan_from_pattern(pat)
        x = zeros(NI, NT)
        for i in 1:NI
            cur = 0
            for t in 1:NT
                if pat[i, t]
                    cur = t
                end
                if d[i, t] > 0.0
                    if cur == 0
                        cur = t
                    end
                    x[i, cur] += d[i, t]
                end
            end
        end
        return x
    end
    function backward!(x, load)
        for t in NT:-1:1
            E = load[t] - C[t]
            while E > EPS
                t == 1 && return false
                s1 = 0
                for s in t-1:-1:1
                    if C[s] - load[s] > EPS
                        s1 = s
                        break
                    end
                end
                s1 == 0 && return false
                bper = Inf
                bi = 0
                bs = 0
                bq = 0.0
                for i in 1:NI
                    xt = x[i, t]
                    xt > EPS || continue
                    for opt in 1:2
                        s = 0
                        if opt == 1
                            s = s1
                        else
                            for ss in t-1:-1:1
                                if x[i, ss] > EPS && C[ss] - load[ss] > EPS
                                    s = ss
                                    break
                                end
                            end
                            (s == 0 || s == s1) && continue
                        end
                        q = min(E, xt, C[s] - load[s])
                        q > EPS || continue
                        cst = h[i] * (t - s) * q + (x[i, s] > EPS ? 0.0 : sc[i]) - (q >= xt - EPS ? sc[i] : 0.0)
                        per = cst / q
                        if per < bper
                            bper = per
                            bi = i
                            bs = s
                            bq = q
                        end
                    end
                end
                bi == 0 && return false
                x[bi, t] -= bq
                x[bi, bs] += bq
                load[t] -= bq
                load[bs] += bq
                E -= bq
                if abs(x[bi, t]) < 1e-12
                    x[bi, t] = 0.0
                end
            end
        end
        return true
    end
    function forward!(x, load)
        inv = zeros(NI, NT)
        for i in 1:NI
            acc = 0.0
            for t in 1:NT
                acc += x[i, t] - d[i, t]
                inv[i, t] = acc
            end
        end
        for t in 1:NT-1
            E = load[t] - C[t]
            while E > EPS
                bi = 0
                bper = Inf
                bq = 0.0
                for i in 1:NI
                    xt = x[i, t]
                    (xt > EPS && inv[i, t] > EPS) || continue
                    q = min(E, xt, inv[i, t])
                    cst = -h[i] * q + (x[i, t+1] > EPS ? 0.0 : sc[i]) - (q >= xt - EPS ? sc[i] : 0.0)
                    per = cst / q
                    if per < bper
                        bper = per
                        bi = i
                        bq = q
                    end
                end
                bi == 0 && break
                x[bi, t] -= bq
                x[bi, t+1] += bq
                inv[bi, t] -= bq
                load[t] -= bq
                load[t+1] += bq
                E -= bq
            end
        end
        return nothing
    end
    function repair!(x)
        load = zeros(NT)
        for t in 1:NT, i in 1:NI
            load[t] += x[i, t]
        end
        x0 = copy(x)
        l0 = copy(load)
        backward!(x, load) && return true
        x .= x0
        load .= l0
        forward!(x, load)
        return backward!(x, load)
    end
    function to_solution(x)
        invm = zeros(NI, NT + 1)
        for i in 1:NI
            for t in 1:NT
                invm[i, t+1] = invm[i, t] + x[i, t] - d[i, t]
            end
        end
        vars = Dict{String,Float64}()
        for nm0 in vnames
            nm = string(nm0)
            key = get(info, nm, (0, 0, 0))
            k = key[1]
            ii = key[2]
            tt = key[3]
            val = 0.0
            if k == 1 && 1 <= ii <= NI && 1 <= tt <= NT
                val = x[ii, tt]
                val = abs(val) < 1e-9 ? 0.0 : max(val, 0.0)
            elseif k == 2 && 1 <= ii <= NI && 1 <= tt <= NT
                val = x[ii, tt] >= 1e-9 ? 1.0 : 0.0
            elseif k == 3 && 1 <= ii <= NI && 0 <= tt <= NT
                val = tt == 0 ? 0.0 : invm[ii, tt+1]
                val = abs(val) < 1e-9 ? 0.0 : max(val, 0.0)
            end
            vars[nm] = val
        end
        return vars
    end
    function make_pattern(dct, mode, thr)
        pat = falses(NI, NT)
        for (kname, v) in dct
            key = get(info, string(kname), (0, 0, 0))
            (1 <= key[2] <= NI && 1 <= key[3] <= NT) || continue
            v isa Number || continue
            if mode == 1 && key[1] == 1 && v > 1e-6
                pat[key[2], key[3]] = true
            elseif mode == 2 && key[1] == 2 && v >= thr - 1e-9
                pat[key[2], key[3]] = true
            end
        end
        return pat
    end
    agg = get(raw_data, "aggregate_primal", nothing)
    aggv = agg isa AbstractDict ? tovd(get(agg, "variables", nothing)) : Dict{String,Any}()
    agg_has_y = false
    for kname in keys(aggv)
        if get(info, string(kname), (0, 0, 0))[1] == 2
            agg_has_y = true
            break
        end
    end
    sources = Any[]
    if !isempty(rv)
        push!(sources, ("last", rv, 1, 0.0))
    end
    if !isempty(aggv)
        if agg_has_y
            for thr in (0.5, 0.3, 0.7, 0.15, 0.85)
                push!(sources, ("agg", aggv, 2, thr))
            end
        else
            push!(sources, ("agg", aggv, 1, 0.0))
        end
    end
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector
        for kk in length(its):-1:1
            it = its[kk]
            it isa AbstractDict || continue
            iv = tovd(get(it, "variables", nothing))
            isempty(iv) && continue
            push!(sources, ("iter", iv, 1, 0.0))
        end
    end
    rec_deadline = t_start + 0.25 * budget
    seen = Set{UInt64}()
    best_x = zeros(NI, NT)
    best_cost = Inf
    best_label = "none"
    n_eval = 0
    n_fail = 0
    n_dup = 0
    for (idx, src) in enumerate(sources)
        if idx > 1 && time() > rec_deadline
            break
        end
        label, dct, mode, thr = src
        pat = make_pattern(dct, mode, thr)
        hv = hash(pat)
        if hv in seen
            n_dup += 1
            continue
        end
        push!(seen, hv)
        xc = plan_from_pattern(pat)
        n_eval += 1
        if !repair!(xc)
            n_fail += 1
            continue
        end
        c = total_cost(xc)
        if c < best_cost - 1e-9
            best_cost = c
            best_x = xc
            best_label = string(label, "_", idx)
        end
    end
    xl = plan_from_pattern(falses(NI, NT))
    okl = repair!(xl)
    if okl
        cl = total_cost(xl)
        if cl < best_cost - 1e-9
            best_cost = cl
            best_x = xl
            best_label = "lot_for_lot"
        end
    elseif !isfinite(best_cost)
        best_x = xl
        best_label = "lot_for_lot_unrepaired"
    end
    diag = Dict{String,Any}("source" => best_label, "n_sources" => length(sources), "n_eval" => n_eval, "n_fail" => n_fail, "n_dup" => n_dup, "cost" => (isfinite(best_cost) ? best_cost : -1.0), "time" => time() - t_start)
    return Dict{String,Any}("method" => "agent_generated", "variables" => to_solution(best_x), "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    if haskey(primal_cfg, "max_runtime_sec")
        try
            budget = Float64(primal_cfg["max_runtime_sec"])
        catch
            budget = 30.0
        end
    end
    EPS = 1e-7
    fsout = Dict{String,Float64}()
    for (k, v) in feasible_solution
        fsout[string(k)] = v isa Number ? Float64(v) : 0.0
    end
    orig = lr.original
    vnames = orig.variable_names
    info = Dict{String,NTuple{3,Int}}()
    ni_ = 0
    nt_ = 0
    for nm0 in vnames
        nm = string(nm0)
        parts = split(nm, '_')
        length(parts) == 3 || continue
        k = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : (parts[1] == "Inv" ? 3 : 0))
        k == 0 && continue
        ii = tryparse(Int, parts[2])
        tt = tryparse(Int, parts[3])
        (ii === nothing || tt === nothing) && continue
        info[nm] = (k, ii, tt)
        ni_ = max(ni_, ii)
        k != 3 && (nt_ = max(nt_, tt))
    end
    NI = ni_
    NT = nt_
    if NI == 0 || NT == 0
        return Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => Dict{String,Any}("note" => "no_structure"))
    end
    p = zeros(NI)
    h = zeros(NI)
    sc = zeros(NI)
    for (v, c) in objective_function(orig.model).terms
        key = get(info, name(v), (0, 0, 0))
        if key[1] == 1
            p[key[2]] = c
        elseif key[1] == 2
            sc[key[2]] = c
        elseif key[1] == 3 && key[3] >= 1
            h[key[2]] = c
        end
    end
    function getv(dct, nm)
        val = get(dct, nm, 0.0)
        return val isa Number ? Float64(val) : 0.0
    end
    d = zeros(NI, NT)
    gotd = false
    for rec in orig.constraint_data
        nm = string(rec.name)
        startswith(nm, "c2_") || continue
        parts = split(nm, '_')
        length(parts) == 3 || continue
        ii = tryparse(Int, parts[2])
        tt = tryparse(Int, parts[3])
        (ii === nothing || tt === nothing) && continue
        (1 <= ii <= NI && 1 <= tt <= NT) || continue
        d[ii, tt] = Float64(rec.rhs)
        gotd = true
    end
    if !gotd
        for i in 1:NI, t in 1:NT
            d[i, t] = max(0.0, round(getv(fsout, "Inv_$(i)_$(t-1)") + getv(fsout, "x_$(i)_$(t)") - getv(fsout, "Inv_$(i)_$(t)")))
        end
    end
    C = fill(Inf, NT)
    rel = lr.relaxed_data
    pos2t = zeros(Int, length(rel))
    for (kk, rec) in enumerate(rel)
        nm = string(rec.name)
        parts = split(nm, '_')
        tk = length(parts) >= 2 ? tryparse(Int, parts[end]) : nothing
        tk === nothing && (tk = kk)
        if 1 <= tk <= NT
            C[tk] = Float64(rec.rhs)
            pos2t[kk] = tk
        end
    end
    function total_cost(x)
        c = 0.0
        for i in 1:NI
            inv = 0.0
            for t in 1:NT
                xv = x[i, t]
                c += p[i] * xv
                if xv > EPS
                    c += sc[i]
                end
                inv += xv - d[i, t]
                c += h[i] * inv
            end
        end
        return c
    end
    function feasible_x(x)
        for t in 1:NT
            ld = 0.0
            for i in 1:NI
                ld += x[i, t]
            end
            ld <= C[t] + 1e-6 || return false
        end
        for i in 1:NI
            inv = 0.0
            for t in 1:NT
                x[i, t] >= -1e-9 || return false
                inv += x[i, t] - d[i, t]
                inv >= -1e-6 || return false
            end
            abs(inv) <= 1e-6 || return false
        end
        return true
    end
    function backward!(x, load)
        for t in NT:-1:1
            E = load[t] - C[t]
            while E > EPS
                t == 1 && return false
                s1 = 0
                for s in t-1:-1:1
                    if C[s] - load[s] > EPS
                        s1 = s
                        break
                    end
                end
                s1 == 0 && return false
                bper = Inf
                bi = 0
                bs = 0
                bq = 0.0
                for i in 1:NI
                    xt = x[i, t]
                    xt > EPS || continue
                    for opt in 1:2
                        s = 0
                        if opt == 1
                            s = s1
                        else
                            for ss in t-1:-1:1
                                if x[i, ss] > EPS && C[ss] - load[ss] > EPS
                                    s = ss
                                    break
                                end
                            end
                            (s == 0 || s == s1) && continue
                        end
                        q = min(E, xt, C[s] - load[s])
                        q > EPS || continue
                        cst = h[i] * (t - s) * q + (x[i, s] > EPS ? 0.0 : sc[i]) - (q >= xt - EPS ? sc[i] : 0.0)
                        per = cst / q
                        if per < bper
                            bper = per
                            bi = i
                            bs = s
                            bq = q
                        end
                    end
                end
                bi == 0 && return false
                x[bi, t] -= bq
                x[bi, bs] += bq
                load[t] -= bq
                load[bs] += bq
                E -= bq
                if abs(x[bi, t]) < 1e-12
                    x[bi, t] = 0.0
                end
            end
        end
        return true
    end
    function forward!(x, load)
        inv = zeros(NI, NT)
        for i in 1:NI
            acc = 0.0
            for t in 1:NT
                acc += x[i, t] - d[i, t]
                inv[i, t] = acc
            end
        end
        for t in 1:NT-1
            E = load[t] - C[t]
            while E > EPS
                bi = 0
                bper = Inf
                bq = 0.0
                for i in 1:NI
                    xt = x[i, t]
                    (xt > EPS && inv[i, t] > EPS) || continue
                    q = min(E, xt, inv[i, t])
                    cst = -h[i] * q + (x[i, t+1] > EPS ? 0.0 : sc[i]) - (q >= xt - EPS ? sc[i] : 0.0)
                    per = cst / q
                    if per < bper
                        bper = per
                        bi = i
                        bq = q
                    end
                end
                bi == 0 && break
                x[bi, t] -= bq
                x[bi, t+1] += bq
                inv[bi, t] -= bq
                load[t] -= bq
                load[t+1] += bq
                E -= bq
            end
        end
        return nothing
    end
    function repair!(x)
        load = zeros(NT)
        for t in 1:NT, i in 1:NI
            load[t] += x[i, t]
        end
        x0 = copy(x)
        l0 = copy(load)
        backward!(x, load) && return true
        x .= x0
        load .= l0
        forward!(x, load)
        return backward!(x, load)
    end
    function polish!(x, dl)
        load = zeros(NT)
        inv = zeros(NI, NT)
        for i in 1:NI
            acc = 0.0
            for t in 1:NT
                load[t] += x[i, t]
                acc += x[i, t] - d[i, t]
                inv[i, t] = acc
            end
        end
        for pass in 1:100
            time() > dl && break
            improved = false
            for i in 1:NI
                time() > dl && break
                hi = h[i]
                si = sc[i]
                for t in NT:-1:2
                    xt = x[i, t]
                    xt > EPS || continue
                    rem = xt
                    cst = -si
                    for s in t-1:-1:1
                        x[i, s] > EPS || continue
                        sl = C[s] - load[s]
                        sl > EPS || continue
                        q = min(rem, sl)
                        cst += hi * (t - s) * q
                        rem -= q
                        (rem <= EPS || cst >= 0.0) && break
                    end
                    if rem <= EPS && cst < -1e-9
                        rem = xt
                        moved = 0.0
                        for s in t-1:-1:1
                            x[i, s] > EPS || continue
                            sl = C[s] - load[s]
                            sl > EPS || continue
                            q = min(rem, sl)
                            x[i, s] += q
                            load[s] += q
                            for k in s:t-1
                                inv[i, k] += q
                            end
                            rem -= q
                            moved += q
                            rem <= EPS && break
                        end
                        x[i, t] = xt - moved
                        load[t] -= moved
                        improved = true
                    end
                end
                for s in 1:NT-1
                    xs = x[i, s]
                    xs > EPS || continue
                    u = 0
                    for uu in s+1:NT
                        if x[i, uu] > EPS
                            u = uu
                            break
                        end
                    end
                    u == 0 && break
                    mi = Inf
                    for k in s:u-1
                        mi = min(mi, inv[i, k])
                    end
                    q = min(xs, C[u] - load[u], mi)
                    q > EPS || continue
                    gain = hi * (u - s) * q + (q >= xs - EPS ? si : 0.0)
                    gain > 1e-9 || continue
                    x[i, s] -= q
                    x[i, u] += q
                    load[s] -= q
                    load[u] += q
                    for k in s:u-1
                        inv[i, k] -= q
                    end
                    improved = true
                end
            end
            improved || break
        end
        return nothing
    end
    function ww(lam)
        x = zeros(NI, NT)
        F = zeros(NT + 1)
        pred = zeros(Int, NT + 1)
        for i in 1:NI
            fill!(F, Inf)
            F[1] = 0.0
            fill!(pred, -1)
            for s in 1:NT
                if s >= 2 && d[i, s-1] <= EPS && F[s-1] < F[s]
                    F[s] = F[s-1]
                    pred[s] = 0
                end
                base = F[s] + sc[i]
                cp = p[i] + lam[s]
                acc = 0.0
                for t in s:NT
                    acc += d[i, t] * (cp + h[i] * (t - s))
                    v = base + acc
                    if v < F[t+1]
                        F[t+1] = v
                        pred[t+1] = s
                    end
                end
            end
            if d[i, NT] <= EPS && F[NT] < F[NT+1]
                F[NT+1] = F[NT]
                pred[NT+1] = 0
            end
            t = NT
            while t > 0
                s = pred[t+1]
                if s <= 0
                    t -= 1
                else
                    tot = 0.0
                    for k in s:t
                        tot += d[i, k]
                    end
                    x[i, s] += tot
                    t = s - 1
                end
            end
        end
        return x
    end
    function to_solution(x)
        invm = zeros(NI, NT + 1)
        for i in 1:NI
            for t in 1:NT
                invm[i, t+1] = invm[i, t] + x[i, t] - d[i, t]
            end
        end
        vars = Dict{String,Float64}()
        for nm0 in vnames
            nm = string(nm0)
            key = get(info, nm, (0, 0, 0))
            k = key[1]
            ii = key[2]
            tt = key[3]
            val = 0.0
            if k == 1 && 1 <= ii <= NI && 1 <= tt <= NT
                val = x[ii, tt]
                val = abs(val) < 1e-9 ? 0.0 : max(val, 0.0)
            elseif k == 2 && 1 <= ii <= NI && 1 <= tt <= NT
                val = x[ii, tt] >= 1e-9 ? 1.0 : 0.0
            elseif k == 3 && 1 <= ii <= NI && 0 <= tt <= NT
                val = tt == 0 ? 0.0 : invm[ii, tt+1]
                val = abs(val) < 1e-9 ? 0.0 : max(val, 0.0)
            end
            vars[nm] = val
        end
        return vars
    end
    dint = true
    for i in 1:NI, t in 1:NT
        v = d[i, t]
        if v < -1e-9 || abs(v - round(v)) > 1e-9
            dint = false
        end
    end
    di = zeros(Int, NI, NT)
    Dtot = zeros(Int, NI)
    if dint
        for i in 1:NI, t in 1:NT
            di[i, t] = Int(round(d[i, t]))
            Dtot[i] += di[i, t]
        end
    end
    maxD = maximum(Dtot)
    chlen = 0
    for i in 1:NI
        remd = Dtot[i]
        acc = 0
        for t in 1:NT
            remd -= di[i, t]
            acc += remd + 1
        end
        chlen = max(chlen, acc)
    end
    use_dp = dint && chlen <= 20000000 && maxD > 0
    chbuf = zeros(Int32, use_dp ? chlen + 1 : 1)
    fA = zeros(maxD + 2)
    fB = zeros(maxD + 2)
    dq = zeros(Int, maxD + 2)
    Ub = zeros(Int, NT + 1)
    offs = zeros(Int, NT)
    rbuf = zeros(Int, NT)
    xnew = zeros(NT)
    mu = zeros(NT)
    BIG = 1e30
    function item_dp!(i, a, b, Ia, Ib, usemu)
        remd = Ib
        for t in a:b
            remd += di[i, t]
        end
        Ia > remd && return Inf
        o = 1
        for t in a:b
            remd -= di[i, t]
            Ub[t+1] = remd
            offs[t] = o
            o += remd + 1
        end
        o - 1 > length(chbuf) && return Inf
        Ia + 2 > length(fA) && return Inf
        fprev = fA
        fcur = fB
        for I in 0:Ia-1
            fprev[I+1] = BIG
        end
        fprev[Ia+1] = 0.0
        Uprev = Ia
        hi_ = h[i]
        si = sc[i]
        for t in a:b
            Ut = Ub[t+1]
            dt = di[i, t]
            rt = rbuf[t]
            ot = offs[t]
            mt = usemu ? mu[t] : 0.0
            head = 1
            tail = 0
            nxt = 0
            for I in 0:Ut
                need = I + dt
                best = BIG
                bx = -1
                if need <= Uprev
                    v = fprev[need+1]
                    if v < best
                        best = v
                        bx = 0
                    end
                end
                if rt > 0
                    lo = need - rt
                    lo < 0 && (lo = 0)
                    hh = need - 1
                    hh > Uprev && (hh = Uprev)
                    while nxt <= hh
                        v = fprev[nxt+1] - mt * nxt
                        while tail >= head && fprev[dq[tail]+1] - mt * dq[tail] >= v
                            tail -= 1
                        end
                        tail += 1
                        dq[tail] = nxt
                        nxt += 1
                    end
                    while tail >= head && dq[head] < lo
                        head += 1
                    end
                    if tail >= head
                        jj = dq[head]
                        v = fprev[jj+1] - mt * jj + si + mt * need
                        if v < best
                            best = v
                            bx = need - jj
                        end
                    end
                end
                if best < 1e29
                    fcur[I+1] = best + hi_ * I
                else
                    fcur[I+1] = BIG
                    bx = -1
                end
                chbuf[ot+I] = Int32(bx)
            end
            fprev, fcur = fcur, fprev
            Uprev = Ut
        end
        cst = fprev[Ib+1]
        cst < 1e29 || return Inf
        I = Ib
        for t in b:-1:a
            bx = Int(chbuf[offs[t]+I])
            bx < 0 && return Inf
            xnew[t] = Float64(bx)
            I = I + di[i, t] - bx
        end
        I == Ia || return Inf
        return cst
    end
    function item_cost_w(x, i, a, b)
        inv = 0.0
        c = 0.0
        for t in 1:b
            xv = x[i, t]
            inv += xv - d[i, t]
            if t >= a
                if xv > EPS
                    c += sc[i]
                end
                c += h[i] * inv
            end
        end
        return c
    end
    function inv_at(x, i, t)
        inv = 0.0
        for k in 1:t
            inv += x[i, k] - d[i, k]
        end
        return inv
    end
    function set_res!(load, x, i)
        for t in 1:NT
            if isfinite(C[t])
                v = floor(C[t] - (load[t] - x[i, t]) + 1e-6)
                rbuf[t] = v >= Dtot[i] ? Dtot[i] : (v < 0 ? 0 : Int(v))
            else
                rbuf[t] = Dtot[i]
            end
        end
        return nothing
    end
    function dp_sweep!(x, load, dl)
        improved = false
        for i in 1:NI
            time() > dl && break
            Dtot[i] > 0 || continue
            set_res!(load, x, i)
            c = item_dp!(i, 1, NT, 0, 0, false)
            isfinite(c) || continue
            old = item_cost_w(x, i, 1, NT)
            if c < old - 1e-7
                for t in 1:NT
                    load[t] += xnew[t] - x[i, t]
                    x[i, t] = xnew[t]
                end
                improved = true
            end
        end
        return improved
    end
    rng = UInt64[0x9E3779B97F4A7C15]
    function rnd(n)
        rng[1] = rng[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rng[1] >> 33) % UInt64(n)) + 1
    end
    safety = max(1.0, 0.04 * budget)
    deadline = t_start + budget - safety
    x0 = zeros(NI, NT)
    for (nm, key) in info
        if key[1] == 1 && 1 <= key[2] <= NI && 1 <= key[3] <= NT
            x0[key[2], key[3]] = getv(fsout, nm)
        end
    end
    base_cost = total_cost(x0)
    inc = copy(x0)
    inc_cost = base_cost
    if time() < deadline
        xp = copy(x0)
        polish!(xp, deadline)
        if feasible_x(xp)
            c = total_cost(xp)
            if c < inc_cost - 1e-9
                inc = xp
                inc_cost = c
            end
        end
    end
    lam0 = zeros(NT)
    duals = get(raw_data, "dual_variables", nothing)
    if duals isa AbstractVector
        for kk in 1:min(length(duals), length(pos2t))
            tk = pos2t[kk]
            tk >= 1 || continue
            v = duals[kk]
            if v isa Number
                lam0[tk] = max(0.0, Float64(v))
            end
        end
    end
    sg_deadline = use_dp ? time() + 0.12 * max(deadline - time(), 0.0) : deadline
    lbar = max(sum(lam0) / max(NT, 1), 1.0)
    lam = copy(lam0)
    alpha = 0.3
    restart = 0
    factors = (1.0, 0.7, 1.3, 0.4, 1.7, 0.0, 2.2)
    n_iter = 0
    n_acc = 0
    g = zeros(NT)
    while time() < sg_deadline
        n_iter += 1
        xw = ww(lam)
        xr = copy(xw)
        if repair!(xr)
            polish!(xr, deadline)
            if feasible_x(xr)
                c = total_cost(xr)
                if c < inc_cost - 1e-9
                    inc = xr
                    inc_cost = c
                    n_acc += 1
                end
            end
        end
        gmax = 1.0
        for t in 1:NT
            ld = 0.0
            for i in 1:NI
                ld += xw[i, t]
            end
            g[t] = isfinite(C[t]) ? ld - C[t] : 0.0
            gmax = max(gmax, abs(g[t]))
        end
        for t in 1:NT
            lam[t] = max(0.0, lam[t] + alpha * lbar * g[t] / gmax)
            if isfinite(C[t])
                incld = 0.0
                for i in 1:NI
                    incld += inc[i, t]
                end
                if incld >= C[t] - 1e-6
                    lam[t] += 0.05 * alpha * lbar
                end
            end
        end
        alpha *= 0.9
        if alpha < 0.01
            restart += 1
            alpha = 0.3
            f = factors[mod(restart, length(factors)) + 1]
            lam .= lam0 .* f
        end
    end
    n_sweep = 0
    n_lns = 0
    n_lacc = 0
    n_lbest = 0
    n_mu = 0
    n_forced = 0
    if use_dp && time() < deadline
        cur = copy(inc)
        load = zeros(NT)
        for t in 1:NT, i in 1:NI
            load[t] += cur[i, t]
        end
        while time() < deadline
            n_sweep += 1
            dp_sweep!(cur, load, deadline) || break
        end
        cc = total_cost(cur)
        if feasible_x(cur) && cc < inc_cost - 1e-9
            inc = copy(cur)
            inc_cost = cc
        end
        cur = copy(inc)
        fill!(load, 0.0)
        for t in 1:NT, i in 1:NI
            load[t] += cur[i, t]
        end
        curcost = inc_cost
        bestL = copy(cur)
        bestc = curcost
        thr0 = 0.25 * sum(sc) / NI
        hbar = sum(h) / NI
        mufac = (0.3, 0.6, 1.0, 1.5)
        lns_start = time()
        span = max(deadline - lns_start, 1e-3)
        saved = zeros(NI, NT)
        cand = Int[]
        tight = Int[]
        IaV = zeros(Int, 8)
        IbV = zeros(Int, 8)
        since_best = 0
        while time() < deadline
            n_lns += 1
            empty!(tight)
            for t in 1:NT
                if isfinite(C[t]) && load[t] >= C[t] - max(1.0, 0.03 * C[t])
                    push!(tight, t)
                end
            end
            usemu = rnd(2) == 1
            if usemu
                n_mu += 1
                fm = mufac[rnd(4)]
                for t in 1:NT
                    mv = lam0[t]
                    if isfinite(C[t]) && load[t] >= C[t] - max(1.0, 0.03 * C[t])
                        mv += hbar
                    end
                    mu[t] = fm * mv
                end
            end
            tc = isempty(tight) ? rnd(NT) : tight[rnd(length(tight))]
            a = 1
            b = NT
            if rnd(4) != 1
                w = 2 + rnd(11)
                a = max(1, tc - w)
                b = min(NT, tc + w)
            end
            windowed = (a > 1 || b < NT)
            empty!(cand)
            ca = max(1, tc - 3)
            cb = min(NT, tc + 3)
            for i in 1:NI
                Dtot[i] > 0 || continue
                for t in ca:cb
                    if cur[i, t] > EPS
                        push!(cand, i)
                        break
                    end
                end
            end
            isempty(cand) && continue
            k = min(length(cand), 1 + rnd(windowed ? 5 : 4))
            for j in 1:k
                r = j - 1 + rnd(length(cand) - j + 1)
                tmp = cand[j]
                cand[j] = cand[r]
                cand[r] = tmp
            end
            forced = rnd(3) == 1
            if forced
                fj = 0
                for j in 1:length(cand)
                    if cur[cand[j], tc] > EPS
                        fj = j
                        break
                    end
                end
                if fj == 0
                    forced = false
                else
                    tmp = cand[1]
                    cand[1] = cand[fj]
                    cand[fj] = tmp
                    n_forced += 1
                end
            end
            ok = true
            oldc = 0.0
            for j in 1:k
                i = cand[j]
                ia = a > 1 ? inv_at(cur, i, a - 1) : 0.0
                ib = b < NT ? inv_at(cur, i, b) : 0.0
                if abs(ia - round(ia)) > 1e-6 || abs(ib - round(ib)) > 1e-6 || ia < -1e-6 || ib < -1e-6
                    ok = false
                    break
                end
                IaV[j] = max(0, Int(round(ia)))
                IbV[j] = max(0, Int(round(ib)))
                oldc += item_cost_w(cur, i, a, b)
            end
            ok || continue
            for j in 1:k
                i = cand[j]
                for t in a:b
                    saved[i, t] = cur[i, t]
                    load[t] -= cur[i, t]
                    cur[i, t] = 0.0
                end
            end
            for j in 1:k
                i = cand[j]
                set_res!(load, cur, i)
                if forced && j == 1
                    rbuf[tc] = 0
                end
                c = item_dp!(i, a, b, IaV[j], IbV[j], usemu)
                if !isfinite(c)
                    ok = false
                    break
                end
                for t in a:b
                    cur[i, t] = xnew[t]
                    load[t] += xnew[t]
                end
            end
            newc = Inf
            if ok
                for rep in 1:((usemu || forced) ? 2 : 1)
                    for j in 1:k
                        i = cand[j]
                        set_res!(load, cur, i)
                        c = item_dp!(i, a, b, IaV[j], IbV[j], false)
                        if isfinite(c) && c < item_cost_w(cur, i, a, b) - 1e-7
                            for t in a:b
                                load[t] += xnew[t] - cur[i, t]
                                cur[i, t] = xnew[t]
                            end
                        end
                    end
                end
                newc = 0.0
                for j in 1:k
                    newc += item_cost_w(cur, cand[j], a, b)
                end
            end
            thr = thr0 * max(0.0, 1.0 - (time() - lns_start) / span)
            if ok && newc <= oldc + thr
                n_lacc += 1
                curcost += newc - oldc
                if curcost < bestc - 1e-7
                    bestc = curcost
                    bestL .= cur
                    n_lbest += 1
                    since_best = 0
                else
                    since_best += 1
                end
            else
                for j in 1:k
                    i = cand[j]
                    for t in a:b
                        load[t] += saved[i, t] - cur[i, t]
                        cur[i, t] = saved[i, t]
                    end
                end
                since_best += 1
            end
            if n_lns % 150 == 0 && time() < deadline
                dp_sweep!(cur, load, deadline)
                curcost = total_cost(cur)
                if curcost < bestc - 1e-7
                    bestc = curcost
                    bestL .= cur
                    n_lbest += 1
                    since_best = 0
                end
            end
            if since_best > 600
                cur .= bestL
                fill!(load, 0.0)
                for t in 1:NT, i in 1:NI
                    load[t] += cur[i, t]
                end
                curcost = total_cost(cur)
                since_best = 0
            end
        end
        if feasible_x(bestL)
            cb2 = total_cost(bestL)
            if cb2 < inc_cost - 1e-9
                inc = copy(bestL)
                inc_cost = cb2
            end
        end
    end
    diag = Dict{String,Any}("n_iter" => n_iter, "n_acc" => n_acc, "n_sweep" => n_sweep, "n_lns" => n_lns, "n_lacc" => n_lacc, "n_lbest" => n_lbest, "n_mu" => n_mu, "n_forced" => n_forced, "use_dp" => use_dp, "base_cost" => base_cost, "final_cost" => inc_cost, "time" => time() - t_start)
    if inc_cost < base_cost - 1e-9 && feasible_x(inc)
        return Dict{String,Any}("method" => "agent_generated", "variables" => to_solution(inc), "diagnostics" => diag)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => diag)
end