function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bvv = get(primal_cfg, "max_runtime_sec", 30.0)
    if bvv isa Number
        budget = Float64(bvv)
    end
    deadline = t0 + max(0.2, 0.35 * budget)
    model = lr.original.model
    vnames = lr.original.variable_names
    nmax = 0
    kd = Dict{Int,Int}()
    sub = Dict{Int,Int}()
    for v in all_variables(model)
        nm = name(v)
        m1 = match(r"^s_(\d+)$", nm)
        if m1 !== nothing
            i = parse(Int, m1.captures[1])
            nmax = max(nmax, i)
            if has_upper_bound(v)
                sub[i] = round(Int, upper_bound(v))
            end
            continue
        end
        m2 = match(r"^b_(\d+)_(\d+)$", nm)
        if m2 !== nothing
            i = parse(Int, m2.captures[1]); j = parse(Int, m2.captures[2])
            kd[i] = max(get(kd, i, 0), j)
        end
    end
    n = nmax
    if n == 0
        z = Dict{String,Float64}()
        for nm in vnames
            z[nm] = 0.0
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => z, "diagnostics" => Dict{String,Any}("note" => "no nodes"))
    end
    Lc = -1
    for r in lr.original.constraint_data
        if startswith(string(r.name), "c1b_")
            Lc = max(Lc, round(Int, r.rhs))
        end
    end
    if Lc <= 0
        Lc = isempty(sub) ? 1 : maximum(values(sub)) + 1
    end
    L = Lc
    kk = [max(1, get(kd, i, 1)) for i in 1:n]
    kl = [min(kk[i], L) for i in 1:n]
    T = [zeros(kk[i]) for i in 1:n]
    Ssrc = zeros(n); Ssnk = zeros(n); Scc = zeros(n, n)
    for (F, Sset) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for c in all_constraints(model, F, Sset)
            cn = name(c)
            if startswith(cn, "c3_")
                mm = match(r"^c3_(\d+)$", cn)
                mm === nothing && continue
                i = parse(Int, mm.captures[1])
                (1 <= i <= n) || continue
                for (var, coef) in constraint_object(c).func.terms
                    mb = match(r"^b_(\d+)_(\d+)$", name(var))
                    if mb !== nothing && parse(Int, mb.captures[1]) == i
                        j = parse(Int, mb.captures[2])
                        if 1 <= j <= kk[i]
                            T[i][j] = abs(coef)
                        end
                    end
                end
            elseif startswith(cn, "c5_")
                mm = match(r"^c5_(\d+)_(\d+)$", cn)
                mm === nothing && continue
                u = parse(Int, mm.captures[1]); w = parse(Int, mm.captures[2])
                sv = 0.0
                for (var, coef) in constraint_object(c).func.terms
                    if startswith(name(var), "d_")
                        sv = abs(coef)
                    end
                end
                if u == 0 && 1 <= w <= n
                    Ssrc[w] = sv
                elseif w == n + 1 && 1 <= u <= n
                    Ssnk[u] = sv
                elseif 1 <= u <= n && 1 <= w <= n
                    Scc[u, w] = sv
                end
            end
        end
    end
    partial = any(nm -> startswith(nm, "cond1_"), vnames)
    V = 2 * n + 2
    capm = zeros(V, V); Fm = zeros(V, V)
    prv = zeros(Int, V); que = zeros(Int, V)
    act = trues(n)
    capbig = 1.0 + sum(maximum(T[i]) for i in 1:n)
    function linkok(s, len, i, j)
        ei = s[i] + len[i]
        if partial
            return s[j] <= ei && s[j] + len[j] >= ei + 1
        else
            return s[j] == ei
        end
    end
    function maxflow!(s, len)
        fill!(capm, 0.0); fill!(Fm, 0.0)
        for i in 1:n
            act[i] || continue
            capm[2+i, 2+n+i] = T[i][len[i]]
            if s[i] == 0
                capm[1, 2+i] = min(Ssrc[i], capbig)
            end
            if s[i] + len[i] == L
                capm[2+n+i, 2] = min(Ssnk[i], capbig)
            end
            for j in 1:n
                (j != i && act[j]) || continue
                if linkok(s, len, i, j)
                    capm[2+n+i, 2+j] = min(Scc[i, j], capbig)
                end
            end
        end
        total = 0.0
        it = 0
        while it < 10 * V * V
            it += 1
            fill!(prv, 0)
            prv[1] = 1; que[1] = 1; head = 1; tail = 1
            while head <= tail && prv[2] == 0
                u = que[head]; head += 1
                for v in 2:V
                    if prv[v] == 0 && capm[u, v] - Fm[u, v] + Fm[v, u] > 1e-9
                        prv[v] = u; tail += 1; que[tail] = v
                    end
                end
            end
            prv[2] == 0 && break
            delta = Inf; v = 2
            while v != 1
                u = prv[v]; delta = min(delta, capm[u, v] - Fm[u, v] + Fm[v, u]); v = u
            end
            v = 2
            while v != 1
                u = prv[v]; rr = min(delta, Fm[v, u]); Fm[v, u] -= rr; Fm[u, v] += delta - rr; v = u
            end
            total += delta
        end
        return total
    end
    function validp(s, len)
        for i in 1:n
            (1 <= len[i] <= kl[i]) || return false
            (0 <= s[i] <= L - 1) || return false
            s[i] + len[i] <= L || return false
        end
        return true
    end
    function assemble(s, len)
        act .= true
        val = maxflow!(s, len)
        vars = Dict{String,Float64}()
        for nm in vnames
            vars[nm] = 0.0
        end
        function setv(nm, x)
            if haskey(vars, nm)
                vars[nm] = x
            end
        end
        for i in 1:n
            setv("s_$(i)", Float64(s[i]))
            setv("b_$(i)_$(len[i])", 1.0)
            f = min(Fm[1, 2+i], capm[1, 2+i])
            setv("f_0_$(i)", f); setv("d_0_$(i)", f > 0 ? 1.0 : 0.0)
            f = min(Fm[2+n+i, 2], capm[2+n+i, 2])
            setv("f_$(i)_$(n+1)", f); setv("d_$(i)_$(n+1)", f > 0 ? 1.0 : 0.0)
            ei = s[i] + len[i]
            for j in 1:n
                j == i && continue
                f = min(Fm[2+n+i, 2+j], capm[2+n+i, 2+j])
                setv("f_$(i)_$(j)", f); setv("d_$(i)_$(j)", f > 0 ? 1.0 : 0.0)
                if partial
                    setv("cond1_$(i)_$(j)", s[j] <= ei ? 1.0 : 0.0)
                    setv("cond2_$(i)_$(j)", s[j] + len[j] >= ei + 1 ? 1.0 : 0.0)
                end
            end
        end
        return vars, val
    end
    function vget(dct, nm)
        if dct isa AbstractDict && haskey(dct, nm)
            x = dct[nm]
            return x isa Number ? Float64(x) : 0.0
        end
        return 0.0
    end
    aggp = get(raw_data, "aggregate_primal", nothing)
    aggv = aggp isa AbstractDict ? get(aggp, "variables", nothing) : nothing
    lastv = get(raw_data, "variables", nothing)
    hasagg = aggv isa AbstractDict && !isempty(aggv)
    haslast = lastv isa AbstractDict && !isempty(lastv)
    Tsc = max(1e-9, maximum(maximum(T[i]) for i in 1:n))
    prefj = ones(Int, n); lastj = ones(Int, n); settled = falses(n)
    sagg = zeros(n); slast = zeros(n); eagg = zeros(n); elast = zeros(n); strength = zeros(n); startsc = zeros(n)
    for i in 1:n
        bl = [vget(lastv, "b_$(i)_$(j)") for j in 1:kk[i]]
        ba = hasagg ? [vget(aggv, "b_$(i)_$(j)") for j in 1:kk[i]] : copy(bl)
        sa = hasagg ? vget(aggv, "s_$(i)") : vget(lastv, "s_$(i)")
        sl = haslast ? vget(lastv, "s_$(i)") : sa
        sagg[i] = sa; slast[i] = sl
        jm = 1
        if maximum(ba) > 1e-9
            jm = argmax(ba)
        elseif maximum(bl) > 1e-9
            jm = argmax(bl)
        else
            jm = argmax([j * T[i][j] for j in 1:kk[i]])
        end
        prefj[i] = clamp(jm, 1, kl[i])
        lastj[i] = maximum(bl) > 1e-9 ? clamp(argmax(bl), 1, kl[i]) : prefj[i]
        settled[i] = hasagg && maximum(ba) >= 0.999 && abs(sa - round(sa)) < 1e-6
        eagg[i] = sa + sum(j * ba[j] for j in 1:kk[i])
        elast[i] = sl + (maximum(bl) > 1e-9 ? sum(j * bl[j] for j in 1:kk[i]) : Float64(prefj[i]))
        inflow = vget(aggv, "f_0_$(i)") + sum((vget(aggv, "f_$(u)_$(i)") for u in 1:n if u != i); init=0.0)
        expT = sum(ba[j] * T[i][j] for j in 1:kk[i])
        strength[i] = (inflow + expT) / Tsc
        startsc[i] = vget(aggv, "d_0_$(i)") + vget(aggv, "f_0_$(i)") / Tsc + 0.5 * vget(lastv, "d_0_$(i)") + ((settled[i] && round(Int, sa) == 0) ? 1.0 : 0.0) - sa / max(L, 1)
    end
    W = zeros(n, n)
    duals = get(raw_data, "dual_variables", nothing)
    if duals isa AbstractVector
        for (ri, rec) in enumerate(lr.relaxed_data)
            ri > length(duals) && break
            dv = duals[ri]
            dv isa Number || continue
            mm = match(r"^c4[cd]_(\d+)_(\d+)$", string(rec.name))
            mm === nothing && continue
            i = parse(Int, mm.captures[1]); j = parse(Int, mm.captures[2])
            if 1 <= i <= n && 1 <= j <= n && i != j
                W[i, j] += abs(Float64(dv))
            end
        end
    end
    mw = maximum(W)
    if mw > 0
        W ./= mw
    end
    for i in 1:n, j in 1:n
        i == j && continue
        W[i, j] += vget(aggv, "d_$(i)_$(j)") + vget(aggv, "f_$(i)_$(j)") / Tsc
    end
    best_s = zeros(Int, n); best_len = ones(Int, n); bestv = [-1.0]; besttag = ["none"]; ncand = [0]
    function consider(s, len, tag)
        validp(s, len) || return
        act .= true
        v = maxflow!(s, len)
        ncand[1] += 1
        if v > bestv[1] + 1e-9 * max(1.0, bestv[1])
            bestv[1] = v; copyto!(best_s, s); copyto!(best_len, len); besttag[1] = tag
        end
    end
    function roundplace(svals, lens)
        s = zeros(Int, n); len = copy(lens)
        for i in 1:n
            s[i] = clamp(round(Int, svals[i]), 0, L - 1)
            if s[i] + len[i] > L
                s[i] = L - len[i]
            end
        end
        return s, len
    end
    function place_left!(s, len, placed, left)
        sort!(left, by = x -> (-maximum(T[x][1:kl[x]]), x))
        for x in left
            bs = 0; bl = min(prefj[x], kl[x])
            if time() < deadline
                act .= placed
                act[x] = true
                starts = Set{Int}([0])
                for m in 1:n
                    if placed[m]
                        push!(starts, s[m]); push!(starts, s[m] + len[m])
                    end
                end
                for j in 1:kl[x]
                    push!(starts, L - j)
                end
                bestloc = -1.0
                for st in sort(collect(starts))
                    time() > deadline && break
                    for j in 1:kl[x]
                        (st < 0 || st > L - 1 || st + j > L) && continue
                        s[x] = st; len[x] = j
                        v = maxflow!(s, len)
                        if v > bestloc + 1e-9
                            bestloc = v; bs = st; bl = j
                        end
                    end
                end
            end
            s[x] = bs; len[x] = bl; placed[x] = true
        end
        act .= true
    end
    function build(order, want, mode)
        s = zeros(Int, n); len = ones(Int, n); placed = falses(n)
        rem = copy(order); left = Int[]
        while !isempty(rem)
            chain = Int[]; cur = 0
            while cur < L && !isempty(rem)
                idx = 1
                if mode == 2
                    bsc = -Inf
                    for t in 1:length(rem)
                        sc = isempty(chain) ? startsc[rem[t]] : W[chain[end], rem[t]]
                        if sc > bsc + 1e-12
                            bsc = sc; idx = t
                        end
                    end
                end
                i = rem[idx]; deleteat!(rem, idx)
                wv = want[i]
                if cur + wv >= L
                    s[i] = L - wv; len[i] = wv; cur = L
                else
                    s[i] = cur; len[i] = wv; cur += wv
                end
                push!(chain, i)
            end
            if cur < L
                need = L - cur
                while need > 0
                    bi = 0; bt = -1.0
                    for i in chain
                        if len[i] < kl[i] && T[i][len[i]+1] > bt
                            bt = T[i][len[i]+1]; bi = i
                        end
                    end
                    bi == 0 && break
                    len[bi] += 1; need -= 1
                end
                if need == 0
                    c = 0
                    for i in chain
                        s[i] = c; c += len[i]
                    end
                    for i in chain
                        placed[i] = true
                    end
                else
                    append!(left, chain)
                end
            else
                for i in chain
                    placed[i] = true
                end
            end
        end
        if !isempty(left)
            place_left!(s, len, placed, left)
        end
        act .= true
        return s, len
    end
    function wantmax(tau)
        w = zeros(Int, n)
        for i in 1:n
            jj = 0
            for j in 1:kl[i]
                if T[i][j] >= tau
                    jj = j
                end
            end
            if jj == 0
                jj = argmax(T[i][1:kl[i]])
            end
            w[i] = jj
        end
        return w
    end
    function wantnear(tau)
        w = zeros(Int, n)
        for i in 1:n
            jj = 0; bd = typemax(Int)
            for j in 1:kl[i]
                if T[i][j] >= tau
                    dd = abs(j - prefj[i])
                    if dd < bd || (dd == bd && j > jj)
                        bd = dd; jj = j
                    end
                end
            end
            if jj == 0
                jj = argmax(T[i][1:kl[i]])
            end
            w[i] = jj
        end
        return w
    end
    consider(zeros(Int, n), ones(Int, n), "fallback")
    s0, l0 = roundplace(sagg, prefj)
    consider(s0, l0, "round_agg")
    s0, l0 = roundplace(slast, lastj)
    consider(s0, l0, "last_iter")
    O1 = sort(collect(1:n); by = i -> (sagg[i], eagg[i], i))
    O2 = sort(collect(1:n); by = i -> (slast[i], elast[i], i))
    O4 = sort(collect(1:n); by = i -> (-strength[i], sagg[i], i))
    orders = [(O1, 1), (O2, 1), (O1, 2), (O4, 1)]
    tvals = sort(unique([T[i][j] for i in 1:n for j in 1:kl[i] if T[i][j] > 0]))
    taus = Float64[]
    if !isempty(tvals)
        for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
            idx = clamp(round(Int, q * length(tvals) + 0.5), 1, length(tvals))
            push!(taus, tvals[idx])
        end
        taus = unique(taus)
    end
    rules = Vector{Tuple{Vector{Int},String}}()
    push!(rules, (prefj, "pref"))
    for (ti, tau) in enumerate(taus)
        push!(rules, (wantmax(tau), "max$(ti)"))
        push!(rules, (wantnear(tau), "near$(ti)"))
    end
    for (want, rtag) in rules
        time() > deadline && break
        for (oi, od) in enumerate(orders)
            time() > deadline && break
            sb, lb = build(od[1], want, od[2])
            consider(sb, lb, "$(rtag)_o$(oi)")
        end
    end
    vars, val = assemble(best_s, best_len)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("best_tag" => besttag[1], "flow" => val, "n_candidates" => ncand[1], "time" => time() - t0))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 10.0
    bvv = get(primal_cfg, "max_runtime_sec", 10.0)
    if bvv isa Number
        budget = Float64(bvv)
    end
    deadline = t0 + max(0.05, 0.85 * budget - 0.1)
    fs = feasible_solution
    keepvars = Dict{String,Float64}()
    for (kx, vx) in fs
        keepvars[string(kx)] = Float64(vx)
    end
    keep = Dict{String,Any}("method" => "agent_generated", "variables" => keepvars, "diagnostics" => Dict{String,Any}("improved" => false))
    model = lr.original.model
    vnames = lr.original.variable_names
    nmax = 0
    kd = Dict{Int,Int}()
    sub = Dict{Int,Int}()
    for v in all_variables(model)
        nm = name(v)
        m1 = match(r"^s_(\d+)$", nm)
        if m1 !== nothing
            i = parse(Int, m1.captures[1])
            nmax = max(nmax, i)
            if has_upper_bound(v)
                sub[i] = round(Int, upper_bound(v))
            end
            continue
        end
        m2 = match(r"^b_(\d+)_(\d+)$", nm)
        if m2 !== nothing
            i = parse(Int, m2.captures[1]); j = parse(Int, m2.captures[2])
            kd[i] = max(get(kd, i, 0), j)
        end
    end
    n = nmax
    n == 0 && return keep
    Lc = -1
    for r in lr.original.constraint_data
        if startswith(string(r.name), "c1b_")
            Lc = max(Lc, round(Int, r.rhs))
        end
    end
    if Lc <= 0
        Lc = isempty(sub) ? 1 : maximum(values(sub)) + 1
    end
    L = Lc
    kk = [max(1, get(kd, i, 1)) for i in 1:n]
    kl = [min(kk[i], L) for i in 1:n]
    T = [zeros(kk[i]) for i in 1:n]
    Ssrc = zeros(n); Ssnk = zeros(n); Scc = zeros(n, n)
    for (F, Sset) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for c in all_constraints(model, F, Sset)
            cn = name(c)
            if startswith(cn, "c3_")
                mm = match(r"^c3_(\d+)$", cn)
                mm === nothing && continue
                i = parse(Int, mm.captures[1])
                (1 <= i <= n) || continue
                for (var, coef) in constraint_object(c).func.terms
                    mb = match(r"^b_(\d+)_(\d+)$", name(var))
                    if mb !== nothing && parse(Int, mb.captures[1]) == i
                        j = parse(Int, mb.captures[2])
                        if 1 <= j <= kk[i]
                            T[i][j] = abs(coef)
                        end
                    end
                end
            elseif startswith(cn, "c5_")
                mm = match(r"^c5_(\d+)_(\d+)$", cn)
                mm === nothing && continue
                u = parse(Int, mm.captures[1]); w = parse(Int, mm.captures[2])
                sv = 0.0
                for (var, coef) in constraint_object(c).func.terms
                    if startswith(name(var), "d_")
                        sv = abs(coef)
                    end
                end
                if u == 0 && 1 <= w <= n
                    Ssrc[w] = sv
                elseif w == n + 1 && 1 <= u <= n
                    Ssnk[u] = sv
                elseif 1 <= u <= n && 1 <= w <= n
                    Scc[u, w] = sv
                end
            end
        end
    end
    partial = any(nm -> startswith(nm, "cond1_"), vnames)
    V = 2 * n + 2
    capm = zeros(V, V); Fm = zeros(V, V)
    prv = zeros(Int, V); que = zeros(Int, V)
    capbig = 1.0 + sum(maximum(T[i]) for i in 1:n)
    function linkok(s, len, i, j)
        ei = s[i] + len[i]
        if partial
            return s[j] <= ei && s[j] + len[j] >= ei + 1
        else
            return s[j] == ei
        end
    end
    function maxflow!(s, len)
        fill!(capm, 0.0); fill!(Fm, 0.0)
        for i in 1:n
            capm[2+i, 2+n+i] = T[i][len[i]]
            if s[i] == 0
                capm[1, 2+i] = min(Ssrc[i], capbig)
            end
            if s[i] + len[i] == L
                capm[2+n+i, 2] = min(Ssnk[i], capbig)
            end
            for j in 1:n
                j == i && continue
                if linkok(s, len, i, j)
                    capm[2+n+i, 2+j] = min(Scc[i, j], capbig)
                end
            end
        end
        total = 0.0
        it = 0
        while it < 10 * V * V
            it += 1
            fill!(prv, 0)
            prv[1] = 1; que[1] = 1; head = 1; tail = 1
            while head <= tail && prv[2] == 0
                u = que[head]; head += 1
                for v in 2:V
                    if prv[v] == 0 && capm[u, v] - Fm[u, v] + Fm[v, u] > 1e-9
                        prv[v] = u; tail += 1; que[tail] = v
                    end
                end
            end
            prv[2] == 0 && break
            delta = Inf; v = 2
            while v != 1
                u = prv[v]; delta = min(delta, capm[u, v] - Fm[u, v] + Fm[v, u]); v = u
            end
            v = 2
            while v != 1
                u = prv[v]; rr = min(delta, Fm[v, u]); Fm[v, u] -= rr; Fm[u, v] += delta - rr; v = u
            end
            total += delta
        end
        return total
    end
    function validp(s, len)
        for i in 1:n
            (1 <= len[i] <= kl[i]) || return false
            (0 <= s[i] <= L - 1) || return false
            s[i] + len[i] <= L || return false
        end
        return true
    end
    function assemble(s, len)
        val = maxflow!(s, len)
        vars = Dict{String,Float64}()
        for nm in vnames
            vars[nm] = 0.0
        end
        function setv(nm, x)
            if haskey(vars, nm)
                vars[nm] = x
            end
        end
        for i in 1:n
            setv("s_$(i)", Float64(s[i]))
            setv("b_$(i)_$(len[i])", 1.0)
            f = min(Fm[1, 2+i], capm[1, 2+i])
            setv("f_0_$(i)", f); setv("d_0_$(i)", f > 0 ? 1.0 : 0.0)
            f = min(Fm[2+n+i, 2], capm[2+n+i, 2])
            setv("f_$(i)_$(n+1)", f); setv("d_$(i)_$(n+1)", f > 0 ? 1.0 : 0.0)
            ei = s[i] + len[i]
            for j in 1:n
                j == i && continue
                f = min(Fm[2+n+i, 2+j], capm[2+n+i, 2+j])
                setv("f_$(i)_$(j)", f); setv("d_$(i)_$(j)", f > 0 ? 1.0 : 0.0)
                if partial
                    setv("cond1_$(i)_$(j)", s[j] <= ei ? 1.0 : 0.0)
                    setv("cond2_$(i)_$(j)", s[j] + len[j] >= ei + 1 ? 1.0 : 0.0)
                end
            end
        end
        return vars, val
    end
    function vget(dct, nm)
        if dct isa AbstractDict && haskey(dct, nm)
            x = dct[nm]
            return x isa Number ? Float64(x) : 0.0
        end
        return 0.0
    end
    s = zeros(Int, n); len = zeros(Int, n)
    for i in 1:n
        s[i] = round(Int, vget(fs, "s_$(i)"))
        for j in 1:kk[i]
            if vget(fs, "b_$(i)_$(j)") > 0.5
                len[i] = j
            end
        end
    end
    validp(s, len) || return keep
    initv = sum(vget(fs, "f_0_$(i)") for i in 1:n)
    tol(v) = 1e-7 * max(1.0, abs(v))
    curv = maxflow!(s, len)
    function gen_moves(s, len)
        mv = Vector{Vector{Tuple{Int,Int,Int}}}()
        for i in 1:n
            for dl in (-1, 1)
                push!(mv, [(i, s[i], len[i] + dl)])
                push!(mv, [(i, s[i] + dl, len[i] - dl)])
                push!(mv, [(i, s[i] + dl, len[i])])
            end
            if s[i] != 0
                push!(mv, [(i, 0, len[i])])
            end
            if s[i] + len[i] != L
                push!(mv, [(i, L - len[i], len[i])])
            end
        end
        function parallel_slot(x, excl)
            bm = 0; bt = Inf
            for m in 1:n
                (m == x || m == excl) && continue
                len[m] <= kl[x] || continue
                tv = T[m][len[m]]
                if tv < bt
                    bt = tv; bm = m
                end
            end
            return bm == 0 ? (0, kl[x]) : (s[bm], len[bm])
        end
        for i in 1:n, j in 1:n
            i == j && continue
            ei = s[i] + len[i]; ej = s[j] + len[j]
            if s[j] <= ei && ei < ej
                for dl in (-2, -1, 1, 2)
                    push!(mv, [(i, s[i], len[i] + dl), (j, s[j] + dl, len[j] - dl)])
                end
                if ej - s[i] <= kl[i]
                    ps, pl = parallel_slot(j, i)
                    push!(mv, [(i, s[i], ej - s[i]), (j, ps, pl)])
                end
                if ej - s[i] <= kl[j]
                    ps, pl = parallel_slot(i, j)
                    push!(mv, [(j, s[i], ej - s[i]), (i, ps, pl)])
                end
            end
        end
        for i in 1:n-1, j in i+1:n
            if len[j] <= kl[i] && len[i] <= kl[j] && (s[i] != s[j] || len[i] != len[j])
                push!(mv, [(i, s[j], len[j]), (j, s[i], len[i])])
            end
        end
        for x in 1:n, m in 1:n
            x == m && continue
            lm = len[m]
            if lm <= kl[x] && !(s[x] == s[m] && len[x] == lm)
                push!(mv, [(x, s[m], lm)])
            end
            if lm >= 2
                ba = 0; bv = -1.0
                for a in 1:lm-1
                    (lm - a <= kl[x]) || continue
                    v = min(T[m][a], T[x][lm - a])
                    if v > bv
                        bv = v; ba = a
                    end
                end
                if ba > 0
                    push!(mv, [(m, s[m], ba), (x, s[m] + ba, lm - ba)])
                end
                ba = 0; bv = -1.0
                for a in 1:min(lm - 1, kl[x])
                    v = min(T[x][a], T[m][lm - a])
                    if v > bv
                        bv = v; ba = a
                    end
                end
                if ba > 0
                    push!(mv, [(x, s[m], ba), (m, s[m] + ba, lm - ba)])
                end
            end
        end
        return mv
    end
    s2 = zeros(Int, n); l2 = zeros(Int, n)
    function evalmove(bs, bl, m)
        copyto!(s2, bs); copyto!(l2, bl)
        for (x, a, q) in m
            s2[x] = a; l2[x] = q
        end
        validp(s2, l2) || return -1.0
        return maxflow!(s2, l2)
    end
    iters = 0; la_used = 0
    stop = false
    s1 = zeros(Int, n); l1 = zeros(Int, n)
    while !stop && time() < deadline
        iters += 1
        mv = gen_moves(s, len)
        vals = fill(-1.0, length(mv))
        bi = 0; bv = curv
        for t in 1:length(mv)
            if time() > deadline
                stop = true
                break
            end
            v = evalmove(s, len, mv[t]); vals[t] = v
            if v > bv + tol(bv)
                bv = v; bi = t
            end
        end
        if bi > 0
            for (x, a, q) in mv[bi]
                s[x] = a; len[x] = q
            end
            curv = bv
            continue
        end
        stop && break
        perm = sortperm(vals; rev=true, alg=MergeSort)
        b1 = 0; b2m = Tuple{Int,Int,Int}[]; bv2 = curv
        cnt = 0
        for t in perm
            vals[t] < 0 && break
            cnt += 1
            cnt > 8 && break
            copyto!(s1, s); copyto!(l1, len)
            for (x, a, q) in mv[t]
                s1[x] = a; l1[x] = q
            end
            mv2 = gen_moves(s1, l1)
            for m2 in mv2
                time() > deadline && break
                v = evalmove(s1, l1, m2)
                if v > bv2 + tol(bv2)
                    bv2 = v; b1 = t; b2m = m2
                end
            end
            time() > deadline && break
        end
        if b1 > 0
            for (x, a, q) in mv[b1]
                s[x] = a; len[x] = q
            end
            for (x, a, q) in b2m
                s[x] = a; len[x] = q
            end
            curv = bv2; la_used += 1
        else
            break
        end
    end
    if curv > initv + tol(initv) && validp(s, len)
        vars, val = assemble(s, len)
        if val > initv + tol(initv)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("improved" => true, "flow" => val, "init" => initv, "iters" => iters, "lookahead" => la_used))
        end
    end
    return keep
end