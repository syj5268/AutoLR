function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t0 + 0.4 * budget
    varnames = lr.original.variable_names
    function getvars(src)
        local out = Dict{String,Float64}()
        if src isa AbstractDict
            for (k, v) in src
                if v isa Number
                    out[string(k)] = Float64(v)
                end
            end
        end
        return out
    end
    Nm = 0; Sm = 0; Lm = 0
    dkeys = Dict{Tuple{Int,Int,Int},String}()
    ckeys = Dict{Tuple{Int,Int},String}()
    ekeys = Dict{Int,String}()
    tkeys = Dict{Int,String}()
    for nm0 in varnames
        parts0 = split(nm0, "_")
        if length(parts0) == 4 && parts0[1] == "delta"
            a0 = tryparse(Int, parts0[2]); b0 = tryparse(Int, parts0[3]); c0 = tryparse(Int, parts0[4])
            if a0 !== nothing && b0 !== nothing && c0 !== nothing
                dkeys[(a0, b0, c0)] = nm0
                Sm = max(Sm, a0); Nm = max(Nm, b0); Lm = max(Lm, c0)
            end
        elseif length(parts0) == 3 && parts0[1] == "c"
            a0 = tryparse(Int, parts0[2]); b0 = tryparse(Int, parts0[3])
            if a0 !== nothing && b0 !== nothing
                ckeys[(a0, b0)] = nm0
                Nm = max(Nm, a0); Sm = max(Sm, b0)
            end
        elseif length(parts0) == 2 && (parts0[1] == "e" || parts0[1] == "t")
            a0 = tryparse(Int, parts0[2])
            if a0 !== nothing
                if parts0[1] == "e"
                    ekeys[a0] = nm0
                else
                    tkeys[a0] = nm0
                end
                Nm = max(Nm, a0)
            end
        end
    end
    N = Nm; S = Sm; L = Lm
    rawv = getvars(get(raw_data, "variables", nothing))
    agg = get(raw_data, "aggregate_primal", nothing)
    aggv = agg isa AbstractDict ? getvars(get(agg, "variables", nothing)) : Dict{String,Float64}()
    ps = fill(-1, N, S); pc = fill(-1, N, S); dd = fill(NaN, N); Mcap = fill(-1, S)
    alpha = zeros(N); beta = zeros(N)
    function scan!(recs)
        local nm, r, okr, parts, tag, i, j, v
        for cd in recs
            nm = ""; r = 0.0; okr = true
            try
                nm = string(cd.name); r = Float64(cd.rhs)
            catch
                okr = false
            end
            okr || continue
            parts = split(nm, "_")
            length(parts) < 2 && continue
            tag = parts[1]
            if tag == "c9" && length(parts) == 3
                i = tryparse(Int, parts[2]); j = tryparse(Int, parts[3])
                if i !== nothing && j !== nothing && 1 <= i <= N && 1 <= j <= S
                    ps[i, j] = round(Int, abs(r))
                end
            elseif tag == "c8" && length(parts) == 3
                i = tryparse(Int, parts[2]); j = tryparse(Int, parts[3])
                if i !== nothing && j !== nothing && 1 <= i <= N && 1 <= j && j + 1 <= S
                    pc[i, j + 1] = round(Int, abs(r))
                end
            elseif tag == "c3" && length(parts) == 2
                i = tryparse(Int, parts[2])
                if i !== nothing && 1 <= i <= N
                    dd[i] = r
                end
            elseif tag == "c5" && length(parts) == 2
                i = tryparse(Int, parts[2])
                if i !== nothing && 1 <= i <= N && isnan(dd[i])
                    dd[i] = -r
                end
            elseif tag == "c6" && length(parts) == 3
                j = tryparse(Int, parts[2])
                if j !== nothing && 1 <= j <= S
                    v = floor(Int, r + 1e-9)
                    Mcap[j] = Mcap[j] < 0 ? v : min(Mcap[j], v)
                end
            end
        end
    end
    try
        scan!(lr.original.constraint_data)
    catch
    end
    try
        scan!(lr.relaxed_data)
    catch
    end
    try
        obj = objective_function(lr.original.model)
        for (vv, coef) in obj.terms
            pp = split(name(vv), "_")
            if length(pp) == 2
                ii = tryparse(Int, pp[2])
                if ii !== nothing && 1 <= ii <= N
                    if pp[1] == "e"
                        alpha[ii] = Float64(coef)
                    elseif pp[1] == "t"
                        beta[ii] = Float64(coef)
                    end
                end
            end
        end
    catch
    end
    for i0 in 1:N
        if isnan(dd[i0]); dd[i0] = 0.0; end
    end
    for i0 in 1:N, j0 in 1:S
        if ps[i0, j0] < 0
            cnt0 = 0
            for l0 in 1:L
                dn0 = get(dkeys, (j0, i0, l0), "")
                dn0 == "" && continue
                if get(rawv, dn0, 0.0) > 0.5; cnt0 += 1; end
            end
            ps[i0, j0] = cnt0
        end
        if pc[i0, j0] < 0
            pc[i0, j0] = j0 == 1 ? 0 : max(ps[i0, j0], 0)
        end
    end
    for j0 in 1:S
        if Mcap[j0] < 0; Mcap[j0] = 1; end
    end
    jcost(i, cc) = alpha[i] * max(0.0, dd[i] - cc) + beta[i] * max(0.0, cc - dd[i])
    function blockfree(usage, j, s, q)
        (s < 1 || s + q - 1 > L) && return false
        for l in s:(s + q - 1)
            if usage[j, l] >= Mcap[j]; return false; end
        end
        return true
    end
    function findfree(usage, j, lo, q)
        local s, blk
        s = max(lo, 1)
        while s + q - 1 <= L
            blk = 0
            for l in s:(s + q - 1)
                if usage[j, l] >= Mcap[j]; blk = l; end
            end
            blk == 0 && return s
            s = blk + 1
        end
        return 0
    end
    function jitpick(usage, j, f, q, i)
        local best, bestc, s, e, c
        if f + q - 1 >= dd[i]; return f; end
        best = f; bestc = jcost(i, f + q - 1)
        s = f + 1
        while s + q - 1 <= L
            e = s + q - 1
            if blockfree(usage, j, s, q)
                c = jcost(i, e)
                if e <= dd[i]
                    best = s; bestc = c
                else
                    if c < bestc; best = s; end
                    break
                end
            end
            s += 1
        end
        return best
    end
    function decode(order::Vector{Int}, mode::Int)
        local usage, st, en, total, prev, earliestS, q, lo, f, lim, s
        usage = zeros(Int, S, L)
        st = zeros(Int, N, S); en = zeros(Int, N, S)
        total = 0.0
        for i in order
            prev = 0
            earliestS = 0
            for j in 1:S
                q = ps[i, j]
                if q <= 0
                    st[i, j] = 0; en[i, j] = prev
                    continue
                end
                lo = max(prev + 1, prev + pc[i, j] - q + 1)
                f = findfree(usage, j, lo, q)
                f == 0 && return nothing
                if j == S && mode != 2
                    earliestS = f
                    f = jitpick(usage, j, f, q, i)
                end
                st[i, j] = f; en[i, j] = f + q - 1; prev = en[i, j]
            end
            if mode == 1 && S >= 2 && all(ps[i, jj] > 0 for jj in 1:S) && st[i, S] > earliestS
                for j in (S - 1):-1:1
                    q = ps[i, j]
                    lim = min(st[i, j + 1] - 1, en[i, j + 1] - pc[i, j + 1])
                    s = lim - q + 1
                    while s > st[i, j]
                        if blockfree(usage, j, s, q); break; end
                        s -= 1
                    end
                    if s > st[i, j]
                        st[i, j] = s; en[i, j] = s + q - 1
                    end
                end
            end
            for j in 1:S
                q = ps[i, j]
                q > 0 || continue
                for l in st[i, j]:en[i, j]
                    usage[j, l] += 1
                end
            end
            total += jcost(i, en[i, S])
        end
        return (st, en, usage, total)
    end
    function build(st, en)
        local vals, cn, dn, c
        vals = Dict{String,Float64}()
        for nm in varnames; vals[nm] = 0.0; end
        for i in 1:N, j in 1:S
            cn = get(ckeys, (i, j), "")
            if cn != ""; vals[cn] = Float64(en[i, j]); end
            if ps[i, j] > 0
                for l in st[i, j]:en[i, j]
                    dn = get(dkeys, (j, i, l), "")
                    if dn != ""; vals[dn] = 1.0; end
                end
            end
        end
        for i in 1:N
            c = S >= 1 ? Float64(en[i, S]) : 0.0
            if haskey(ekeys, i); vals[ekeys[i]] = max(0.0, dd[i] - c); end
            if haskey(tkeys, i); vals[tkeys[i]] = max(0.0, c - dd[i]); end
        end
        return vals
    end
    function estimates(vals::Dict{String,Float64})
        local E, sw, sl, mx, integral, dn, v
        E = fill(NaN, N, S)
        for i in 1:N, j in 1:S
            sw = 0.0; sl = 0.0; mx = 0; integral = true
            for l in 1:L
                dn = get(dkeys, (j, i, l), "")
                dn == "" && continue
                v = get(vals, dn, 0.0)
                if v > 1e-9
                    sw += v; sl += v * l
                    if v > 0.5; mx = max(mx, l); end
                    if v < 1.0 - 1e-6; integral = false; end
                end
            end
            if sw > 1e-9
                if integral && mx > 0
                    E[i, j] = Float64(mx)
                else
                    E[i, j] = sl / sw + (max(ps[i, j], 1) - 1) / 2
                end
            end
        end
        return E
    end
    function keyvec(E)
        local k, k1, jl, rest
        k = fill(NaN, N); k1 = zeros(N)
        for i in 1:N
            jl = 0
            for j in 1:S
                if !isnan(E[i, j]); jl = j; end
            end
            if jl > 0
                rest = 0
                for j in (jl + 1):S; rest += max(ps[i, j], 0); end
                k[i] = E[i, jl] + rest
            end
            for j in 1:S
                if !isnan(E[i, j]); k1[i] = E[i, j]; break; end
            end
        end
        return k, k1
    end
    function mkorder(k, k1)
        local kk
        kk = [isnan(k[i]) ? dd[i] : k[i] for i in 1:N]
        return sort(collect(1:N), by = i -> (kk[i], k1[i], dd[i], -beta[i], -alpha[i], i))
    end
    orders = Vector{Vector{Int}}(); labels = String[]
    function addorder(o, lab)
        for x in orders
            if x == o; return; end
        end
        push!(orders, o); push!(labels, lab)
    end
    kA = fill(NaN, N); kA1 = zeros(N); kB = fill(NaN, N); kB1 = zeros(N)
    if !isempty(aggv)
        kA, kA1 = keyvec(estimates(aggv))
        addorder(mkorder(kA, kA1), "aggregate")
    end
    if !isempty(rawv)
        kB, kB1 = keyvec(estimates(rawv))
        addorder(mkorder(kB, kB1), "subproblem")
    end
    if !isempty(aggv) && !isempty(rawv)
        kC = [isnan(kA[i]) ? kB[i] : (isnan(kB[i]) ? kA[i] : 0.5 * (kA[i] + kB[i])) for i in 1:N]
        kC1 = [0.5 * (kA1[i] + kB1[i]) for i in 1:N]
        addorder(mkorder(kC, kC1), "blend")
    end
    bestres = nothing; bestlab = ""; bestmode = -1
    for (idx, ord) in enumerate(orders)
        for md in (0, 1, 2)
            rr = decode(ord, md)
            rr === nothing && continue
            if bestres === nothing || rr[4] < bestres[4] - 1e-9
                bestres = rr; bestlab = labels[idx]; bestmode = md
            end
        end
        if bestres !== nothing && time() > deadline; break; end
    end
    if bestres === nothing
        edd = sort(collect(1:N), by = i -> (dd[i], -beta[i], -alpha[i], i))
        for md in (2, 0, 1)
            rr = decode(edd, md)
            rr === nothing && continue
            if bestres === nothing || rr[4] < bestres[4] - 1e-9
                bestres = rr; bestlab = "edd"; bestmode = md
            end
        end
    end
    if bestres === nothing
        fvals = Dict{String,Float64}()
        for nm0 in varnames; fvals[nm0] = get(rawv, nm0, 0.0); end
        return Dict{String,Any}("method" => "agent_generated", "variables" => fvals, "diagnostics" => Dict{String,Any}("status" => "decode_failed"))
    end
    outvals = build(bestres[1], bestres[2])
    return Dict{String,Any}("method" => "agent_generated", "variables" => outvals, "diagnostics" => Dict{String,Any}("source" => bestlab, "mode" => bestmode, "cost" => bestres[4], "n_orders" => length(orders)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    lsdeadline = t0 + 0.7 * budget
    deadline = t0 + 0.88 * budget
    varnames = lr.original.variable_names
    fs = Dict{String,Float64}()
    for (k0, v0) in feasible_solution
        if v0 isa Number
            fs[string(k0)] = Float64(v0)
        end
    end
    Nm = 0; Sm = 0; Lm = 0
    dkeys = Dict{Tuple{Int,Int,Int},String}()
    ckeys = Dict{Tuple{Int,Int},String}()
    ekeys = Dict{Int,String}()
    tkeys = Dict{Int,String}()
    for nm0 in varnames
        parts0 = split(nm0, "_")
        if length(parts0) == 4 && parts0[1] == "delta"
            a0 = tryparse(Int, parts0[2]); b0 = tryparse(Int, parts0[3]); c0 = tryparse(Int, parts0[4])
            if a0 !== nothing && b0 !== nothing && c0 !== nothing
                dkeys[(a0, b0, c0)] = nm0
                Sm = max(Sm, a0); Nm = max(Nm, b0); Lm = max(Lm, c0)
            end
        elseif length(parts0) == 3 && parts0[1] == "c"
            a0 = tryparse(Int, parts0[2]); b0 = tryparse(Int, parts0[3])
            if a0 !== nothing && b0 !== nothing
                ckeys[(a0, b0)] = nm0
                Nm = max(Nm, a0); Sm = max(Sm, b0)
            end
        elseif length(parts0) == 2 && (parts0[1] == "e" || parts0[1] == "t")
            a0 = tryparse(Int, parts0[2])
            if a0 !== nothing
                if parts0[1] == "e"
                    ekeys[a0] = nm0
                else
                    tkeys[a0] = nm0
                end
                Nm = max(Nm, a0)
            end
        end
    end
    N = Nm; S = Sm; L = Lm
    fsout = Dict{String,Float64}()
    for nm0 in varnames; fsout[nm0] = get(fs, nm0, 0.0); end
    noimp = Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => Dict{String,Any}("improved" => false))
    (N == 0 || S == 0 || L == 0) && return noimp
    ps = fill(-1, N, S); pc = fill(-1, N, S); dd = fill(NaN, N); Mcap = fill(-1, S)
    alpha = zeros(N); beta = zeros(N)
    function scan!(recs)
        local nm, r, okr, parts, tag, i, j, v
        for cd in recs
            nm = ""; r = 0.0; okr = true
            try
                nm = string(cd.name); r = Float64(cd.rhs)
            catch
                okr = false
            end
            okr || continue
            parts = split(nm, "_")
            length(parts) < 2 && continue
            tag = parts[1]
            if tag == "c9" && length(parts) == 3
                i = tryparse(Int, parts[2]); j = tryparse(Int, parts[3])
                if i !== nothing && j !== nothing && 1 <= i <= N && 1 <= j <= S
                    ps[i, j] = round(Int, abs(r))
                end
            elseif tag == "c8" && length(parts) == 3
                i = tryparse(Int, parts[2]); j = tryparse(Int, parts[3])
                if i !== nothing && j !== nothing && 1 <= i <= N && 1 <= j && j + 1 <= S
                    pc[i, j + 1] = round(Int, abs(r))
                end
            elseif tag == "c3" && length(parts) == 2
                i = tryparse(Int, parts[2])
                if i !== nothing && 1 <= i <= N
                    dd[i] = r
                end
            elseif tag == "c5" && length(parts) == 2
                i = tryparse(Int, parts[2])
                if i !== nothing && 1 <= i <= N && isnan(dd[i])
                    dd[i] = -r
                end
            elseif tag == "c6" && length(parts) == 3
                j = tryparse(Int, parts[2])
                if j !== nothing && 1 <= j <= S
                    v = floor(Int, r + 1e-9)
                    Mcap[j] = Mcap[j] < 0 ? v : min(Mcap[j], v)
                end
            end
        end
    end
    try
        scan!(lr.original.constraint_data)
    catch
    end
    try
        scan!(lr.relaxed_data)
    catch
    end
    try
        obj = objective_function(lr.original.model)
        for (vv, coef) in obj.terms
            pp = split(name(vv), "_")
            if length(pp) == 2
                ii = tryparse(Int, pp[2])
                if ii !== nothing && 1 <= ii <= N
                    if pp[1] == "e"
                        alpha[ii] = Float64(coef)
                    elseif pp[1] == "t"
                        beta[ii] = Float64(coef)
                    end
                end
            end
        end
    catch
    end
    for i0 in 1:N
        if isnan(dd[i0]); dd[i0] = 0.0; end
    end
    for i0 in 1:N, j0 in 1:S
        if ps[i0, j0] < 0
            cnt0 = 0
            for l0 in 1:L
                dn0 = get(dkeys, (j0, i0, l0), "")
                dn0 == "" && continue
                if get(fs, dn0, 0.0) > 0.5; cnt0 += 1; end
            end
            ps[i0, j0] = cnt0
        end
        if pc[i0, j0] < 0
            pc[i0, j0] = j0 == 1 ? 0 : max(ps[i0, j0], 0)
        end
    end
    for j0 in 1:S
        if Mcap[j0] < 0; Mcap[j0] = 1; end
    end
    jcost(i, cc) = alpha[i] * max(0.0, dd[i] - cc) + beta[i] * max(0.0, cc - dd[i])
    base = 0.0
    for i0 in 1:N
        if haskey(ekeys, i0); base += alpha[i0] * get(fs, ekeys[i0], 0.0); end
        if haskey(tkeys, i0); base += beta[i0] * get(fs, tkeys[i0], 0.0); end
    end
    function blockfree(usage, j, s, q)
        (s < 1 || s + q - 1 > L) && return false
        for l in s:(s + q - 1)
            if usage[j, l] >= Mcap[j]; return false; end
        end
        return true
    end
    function findfree(usage, j, lo, q)
        local s, blk
        s = max(lo, 1)
        while s + q - 1 <= L
            blk = 0
            for l in s:(s + q - 1)
                if usage[j, l] >= Mcap[j]; blk = l; end
            end
            blk == 0 && return s
            s = blk + 1
        end
        return 0
    end
    function jitpick(usage, j, f, q, i)
        local best, bestc, s, e, c
        if f + q - 1 >= dd[i]; return f; end
        best = f; bestc = jcost(i, f + q - 1)
        s = f + 1
        while s + q - 1 <= L
            e = s + q - 1
            if blockfree(usage, j, s, q)
                c = jcost(i, e)
                if e <= dd[i]
                    best = s; bestc = c
                else
                    if c < bestc; best = s; end
                    break
                end
            end
            s += 1
        end
        return best
    end
    function decode(order::Vector{Int}, mode::Int)
        local usage, st, en, total, prev, earliestS, q, lo, f, lim, s
        usage = zeros(Int, S, L)
        st = zeros(Int, N, S); en = zeros(Int, N, S)
        total = 0.0
        for i in order
            prev = 0
            earliestS = 0
            for j in 1:S
                q = ps[i, j]
                if q <= 0
                    st[i, j] = 0; en[i, j] = prev
                    continue
                end
                lo = max(prev + 1, prev + pc[i, j] - q + 1)
                f = findfree(usage, j, lo, q)
                f == 0 && return nothing
                if j == S && mode != 2
                    earliestS = f
                    f = jitpick(usage, j, f, q, i)
                end
                st[i, j] = f; en[i, j] = f + q - 1; prev = en[i, j]
            end
            if mode == 1 && S >= 2 && all(ps[i, jj] > 0 for jj in 1:S) && st[i, S] > earliestS
                for j in (S - 1):-1:1
                    q = ps[i, j]
                    lim = min(st[i, j + 1] - 1, en[i, j + 1] - pc[i, j + 1])
                    s = lim - q + 1
                    while s > st[i, j]
                        if blockfree(usage, j, s, q); break; end
                        s -= 1
                    end
                    if s > st[i, j]
                        st[i, j] = s; en[i, j] = s + q - 1
                    end
                end
            end
            for j in 1:S
                q = ps[i, j]
                q > 0 || continue
                for l in st[i, j]:en[i, j]
                    usage[j, l] += 1
                end
            end
            total += jcost(i, en[i, S])
        end
        return (st, en, usage, total)
    end
    function build(st, en)
        local vals, cn, dn, c
        vals = Dict{String,Float64}()
        for nm in varnames; vals[nm] = 0.0; end
        for i in 1:N, j in 1:S
            cn = get(ckeys, (i, j), "")
            if cn != ""; vals[cn] = Float64(en[i, j]); end
            if ps[i, j] > 0
                for l in st[i, j]:en[i, j]
                    dn = get(dkeys, (j, i, l), "")
                    if dn != ""; vals[dn] = 1.0; end
                end
            end
        end
        for i in 1:N
            c = Float64(en[i, S])
            if haskey(ekeys, i); vals[ekeys[i]] = max(0.0, dd[i] - c); end
            if haskey(tkeys, i); vals[tkeys[i]] = max(0.0, c - dd[i]); end
        end
        return vals
    end
    function schedcost(en)
        local s = 0.0
        for i in 1:N; s += jcost(i, en[i, S]); end
        return s
    end
    function timing!(st, en, usage)
        local passes, improved, cS, cur, dir, K, bestk, bestc, sh, ok, oob, q, s, e, c, prev, prevc, lo, bests, bc
        passes = 0
        improved = true
        while improved && passes < 100 && time() < deadline
            improved = false
            passes += 1
            for i in 1:N
                any(ps[i, jj] > 0 for jj in 1:S) || continue
                cS = en[i, S]
                cur = jcost(i, cS)
                cur <= 1e-12 && continue
                for j in 1:S
                    if ps[i, j] > 0
                        for l in st[i, j]:en[i, j]; usage[j, l] -= 1; end
                    end
                end
                dir = cS < dd[i] ? 1 : -1
                K = Int(ceil(abs(dd[i] - cS) - 1e-9))
                bestk = 0; bestc = cur
                for k in 1:K
                    sh = dir * k
                    ok = true; oob = false
                    for j in 1:S
                        q = ps[i, j]
                        q > 0 || continue
                        s = st[i, j] + sh; e = en[i, j] + sh
                        if s < 1 || e > L
                            ok = false; oob = true; break
                        end
                        if !blockfree(usage, j, s, q)
                            ok = false; break
                        end
                    end
                    oob && break
                    if ok
                        c = jcost(i, cS + sh)
                        if c < bestc - 1e-12; bestc = c; bestk = sh; end
                    end
                end
                if bestk != 0
                    prev = 0
                    for j in 1:S
                        if ps[i, j] > 0
                            st[i, j] += bestk; en[i, j] += bestk; prev = en[i, j]
                        else
                            en[i, j] = prev
                        end
                    end
                    improved = true
                elseif ps[i, S] > 0
                    q = ps[i, S]
                    prevc = S >= 2 ? en[i, S - 1] : 0
                    lo = max(prevc + 1, prevc + pc[i, S] - q + 1, 1)
                    bests = st[i, S]; bc = cur
                    for k in 1:K
                        s = st[i, S] + dir * k
                        e = s + q - 1
                        if s < lo || e > L; break; end
                        if blockfree(usage, S, s, q)
                            c = jcost(i, e)
                            if c < bc - 1e-12; bc = c; bests = s; end
                        end
                    end
                    if bests != st[i, S]
                        st[i, S] = bests; en[i, S] = bests + q - 1; improved = true
                    end
                end
                for j in 1:S
                    if ps[i, j] > 0
                        for l in st[i, j]:en[i, j]; usage[j, l] += 1; end
                    end
                end
            end
        end
    end
    pst = zeros(Int, N, S); pen = zeros(Int, N, S); pusage = zeros(Int, S, L); pok = true
    for i0 in 1:N
        prev0 = 0
        for j0 in 1:S
            q0 = ps[i0, j0]
            if q0 <= 0
                pen[i0, j0] = prev0
                continue
            end
            mn0 = 0; mx0 = 0; cnt0 = 0
            for l0 in 1:L
                dn0 = get(dkeys, (j0, i0, l0), "")
                dn0 == "" && continue
                if get(fs, dn0, 0.0) > 0.5
                    cnt0 += 1; mn0 = mn0 == 0 ? l0 : min(mn0, l0); mx0 = max(mx0, l0)
                end
            end
            if cnt0 != q0 || mx0 - mn0 + 1 != q0 || mn0 <= prev0 || mx0 - prev0 < pc[i0, j0]
                pok = false
            end
            if mn0 < 1; mn0 = 1; end
            if mx0 < mn0; mx0 = mn0; end
            pst[i0, j0] = mn0; pen[i0, j0] = mx0; prev0 = mx0
            if pok
                for l0 in mn0:mx0; pusage[j0, l0] += 1; end
            end
        end
    end
    if pok
        for j0 in 1:S, l0 in 1:L
            if pusage[j0, l0] > Mcap[j0]; pok = false; end
        end
    end
    cS0 = zeros(N); c10 = zeros(N)
    for i0 in 1:N
        cS0[i0] = pok ? Float64(pen[i0, S]) : get(fs, get(ckeys, (i0, S), ""), 0.0)
        c10[i0] = pok ? Float64(pen[i0, 1]) : get(fs, get(ckeys, (i0, 1), ""), 0.0)
    end
    order0 = sort(collect(1:N), by = i -> (cS0[i], c10[i], dd[i], i))
    function evalorder(ord)
        local bestr, r
        bestr = nothing
        for mode in (0, 1, 2)
            r = decode(ord, mode)
            r === nothing && continue
            if bestr === nothing || r[4] < bestr[4] - 1e-12
                bestr = r
            end
        end
        return bestr
    end
    curord = order0
    rcur = evalorder(curord)
    curc = rcur === nothing ? Inf : rcur[4]
    nevals = 1
    lsimproved = true
    while lsimproved && time() < lsdeadline
        lsimproved = false
        for a in 1:(N - 1)
            time() >= lsdeadline && break
            cand = copy(curord); cand[a], cand[a + 1] = cand[a + 1], cand[a]
            rr = evalorder(cand); nevals += 1
            if rr !== nothing && rr[4] < curc - 1e-9
                curord = cand; rcur = rr; curc = rr[4]; lsimproved = true
            end
        end
        lsimproved && continue
        for a in 1:N, b in 1:N
            a == b && continue
            time() >= lsdeadline && break
            cand = copy(curord); x = cand[a]; deleteat!(cand, a); insert!(cand, b, x)
            rr = evalorder(cand); nevals += 1
            if rr !== nothing && rr[4] < curc - 1e-9
                curord = cand; rcur = rr; curc = rr[4]; lsimproved = true
                break
            end
        end
        lsimproved && continue
        for a in 1:(N - 1), b in (a + 2):N
            time() >= lsdeadline && break
            cand = copy(curord); cand[a], cand[b] = cand[b], cand[a]
            rr = evalorder(cand); nevals += 1
            if rr !== nothing && rr[4] < curc - 1e-9
                curord = cand; rcur = rr; curc = rr[4]; lsimproved = true
                break
            end
        end
    end
    bestcost = Inf; bestst = nothing; besten = nothing; srcl = ""
    if pok
        st2 = copy(pst); en2 = copy(pen); us2 = copy(pusage)
        timing!(st2, en2, us2)
        c2 = schedcost(en2)
        bestcost = c2; bestst = st2; besten = en2; srcl = "feasible_timing"
    end
    if rcur !== nothing
        st3 = copy(rcur[1]); en3 = copy(rcur[2]); us3 = copy(rcur[3])
        timing!(st3, en3, us3)
        c3 = schedcost(en3)
        if c3 < bestcost - 1e-12
            bestcost = c3; bestst = st3; besten = en3; srcl = "list_search_timing"
        end
    end
    if bestst !== nothing && bestcost < base - 1e-7
        outvals = build(bestst, besten)
        return Dict{String,Any}("method" => "agent_generated", "variables" => outvals, "diagnostics" => Dict{String,Any}("improved" => true, "source" => srcl, "cost" => bestcost, "base" => base, "evals" => nevals))
    end
    return noimp
end