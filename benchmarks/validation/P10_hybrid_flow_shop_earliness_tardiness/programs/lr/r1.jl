function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t0 + max(0.2, 0.35 * budget)
    orig = lr.original
    vnames = String[string(v) for v in orig.variable_names]
    rname(r) = r isa AbstractDict ? string(get(r, "name", "")) : string(r.name)
    rrhs(r) = r isa AbstractDict ? Float64(get(r, "rhs", 0.0)) : Float64(r.rhs)
    rsense(r) = r isa AbstractDict ? Symbol(get(r, "sense", "geq")) : Symbol(r.sense)
    cis = Int[]; cjs = Int[]; dls = Int[]
    dmap = Dict{String,NTuple{3,Int}}()
    for nm in vnames
        parts = split(nm, "_")
        if length(parts) == 3 && parts[1] == "c"
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
            if a !== nothing && b !== nothing
                push!(cis, a); push!(cjs, b)
            end
        elseif length(parts) == 4 && parts[1] == "delta"
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3]); q = tryparse(Int, parts[4])
            if a !== nothing && b !== nothing && q !== nothing
                dmap[nm] = (a, b, q); push!(dls, q)
            end
        end
    end
    N = isempty(cis) ? 0 : maximum(cis)
    S = isempty(cjs) ? 0 : maximum(cjs)
    L = isempty(dls) ? 0 : maximum(dls)
    rawv = get(raw_data, "variables", nothing)
    if N == 0 || S == 0 || L == 0
        vals0 = Dict{String,Float64}()
        for nm in vnames
            v = rawv isa AbstractDict ? get(rawv, nm, 0.0) : 0.0
            vals0[nm] = v isa Number ? Float64(v) : 0.0
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals0, "diagnostics" => Dict{String,Any}("status" => "parse_fail"))
    end
    alpha = zeros(Float64, N); beta = zeros(Float64, N)
    for (v, cf) in objective_function(orig.model).terms
        parts = split(name(v), "_")
        if length(parts) == 2
            i = tryparse(Int, parts[2])
            if i !== nothing && 1 <= i <= N
                if parts[1] == "e"
                    alpha[i] = Float64(cf)
                elseif parts[1] == "t"
                    beta[i] = Float64(cf)
                end
            end
        end
    end
    d = zeros(Float64, N); dset = falses(N); d5 = fill(NaN, N)
    nlen = zeros(Int, N, S); Mcap = ones(Int, S)
    for r in orig.constraint_data
        parts = split(rname(r), "_")
        if length(parts) == 2 && (parts[1] == "c3" || parts[1] == "c5")
            i = tryparse(Int, parts[2])
            if i !== nothing && 1 <= i <= N
                rh = rrhs(r); sn = rsense(r)
                if parts[1] == "c3"
                    d[i] = sn == :leq ? -rh : rh; dset[i] = true
                else
                    d5[i] = sn == :leq ? rh : -rh
                end
            end
        elseif length(parts) == 3 && (parts[1] == "c9" || parts[1] == "c6")
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
            if a !== nothing && b !== nothing
                if parts[1] == "c9" && 1 <= a <= N && 1 <= b <= S
                    nlen[a, b] = round(Int, rrhs(r))
                elseif parts[1] == "c6" && 1 <= a <= S
                    Mcap[a] = max(0, floor(Int, rrhs(r) + 1e-9))
                end
            end
        end
    end
    for i in 1:N
        if !dset[i] && !isnan(d5[i])
            d[i] = d5[i]
        end
    end
    price = zeros(Float64, S, L)
    duals = get(raw_data, "dual_variables", nothing)
    for (k, r) in enumerate(lr.relaxed_data)
        parts = split(rname(r), "_")
        if length(parts) == 3 && parts[1] == "c6"
            j = tryparse(Int, parts[2]); l = tryparse(Int, parts[3])
            if j !== nothing && l !== nothing && 1 <= j <= S && 1 <= l <= L
                Mcap[j] = max(0, floor(Int, rrhs(r) + 1e-9))
                if duals isa AbstractVector && k <= length(duals) && duals[k] isa Number
                    price[j, l] = max(0.0, Float64(duals[k]))
                end
            end
        end
    end
    if any(x -> x <= 0, nlen) && rawv isa AbstractDict
        cnt = zeros(Int, N, S)
        for (kk, vv) in rawv
            tup = get(dmap, string(kk), nothing)
            tup === nothing && continue
            if vv isa Number && vv > 0.5 && 1 <= tup[2] <= N && 1 <= tup[1] <= S
                cnt[tup[2], tup[1]] += 1
            end
        end
        for i in 1:N, j in 1:S
            if nlen[i, j] <= 0
                nlen[i, j] = cnt[i, j]
            end
        end
    end
    etc(i, e) = alpha[i] * max(0.0, d[i] - e) + beta[i] * max(0.0, e - d[i])
    function objf(E)
        s = 0.0
        for i in 1:N
            s += etc(i, E[i, S])
        end
        return s
    end
    function dp_place!(occ::Matrix{Int}, E::Matrix{Int}, i::Int, w::Float64, mode::Int)
        dp = fill(Inf, S, L)
        par = zeros(Int, S, L)
        cum = zeros(Float64, L + 1)
        pmv = fill(Inf, L); pma = zeros(Int, L)
        for j in 1:S
            n = nlen[i, j]
            for l in 1:L
                cum[l + 1] = cum[l] + price[j, l]
            end
            if j > 1
                bv = Inf; ba = 0
                for l in 1:L
                    if dp[j - 1, l] < bv
                        bv = dp[j - 1, l]; ba = l
                    end
                    pmv[l] = bv; pma[l] = ba
                end
            end
            fr = 0
            for e in 1:L
                fr = occ[j, e] < Mcap[j] ? fr + 1 : 0
                if fr >= n && e >= n
                    st = e - n + 1
                    bp = w * (cum[e + 1] - cum[st])
                    if j == 1
                        dp[1, e] = bp
                    elseif st >= 2 && pmv[st - 1] < Inf
                        dp[j, e] = pmv[st - 1] + bp
                        par[j, e] = pma[st - 1]
                    end
                end
            end
        end
        best = Inf; be = 0
        for e in 1:L
            if dp[S, e] < Inf
                v = dp[S, e] + (mode == 0 ? etc(i, e) : Float64(e))
                if v < best - 1e-12
                    best = v; be = e
                end
            end
        end
        be == 0 && return false
        e = be
        for j in S:-1:1
            E[i, j] = e
            st = e - nlen[i, j] + 1
            for l in st:e
                occ[j, l] += 1
            end
            if j > 1
                e = par[j, e]
            end
        end
        return true
    end
    function build(order::Vector{Int}, w::Float64, mode::Int)
        occ = zeros(Int, S, L)
        E = zeros(Int, N, S)
        for i in order
            if !dp_place!(occ, E, i, w, mode)
                return nothing
            end
        end
        return E
    end
    function targets(sol)
        sw = zeros(Float64, N, S); sl = zeros(Float64, N, S)
        for (kk, vv) in sol
            tup = get(dmap, string(kk), nothing)
            tup === nothing && continue
            vv isa Number || continue
            fv = Float64(vv)
            fv > 1e-9 || continue
            j = tup[1]; i = tup[2]; l = tup[3]
            (1 <= i <= N && 1 <= j <= S) || continue
            sw[i, j] += fv; sl[i, j] += l * fv
        end
        tg = fill(NaN, N, S)
        for i in 1:N, j in 1:S
            if sw[i, j] > 1e-9
                tg[i, j] = sl[i, j] / sw[i, j] + (nlen[i, j] - 1) / 2
            end
        end
        return tg
    end
    pool = Vector{Vector{Int}}()
    seen = Set{Vector{Int}}()
    function add_orders!(sol)
        sol isa AbstractDict || return nothing
        tg = targets(sol)
        kS = [isnan(tg[i, S]) ? d[i] : tg[i, S] for i in 1:N]
        k1 = [isnan(tg[i, 1]) ? kS[i] - sum(nlen[i, :]) : tg[i, 1] for i in 1:N]
        o1 = sort(collect(1:N), by = i -> (kS[i], k1[i], i))
        o2 = sort(collect(1:N), by = i -> (k1[i], kS[i], i))
        for o in (o1, o2)
            if !(o in seen)
                push!(seen, o); push!(pool, o)
            end
        end
        return nothing
    end
    add_orders!(rawv)
    agg = get(raw_data, "aggregate_primal", nothing)
    if agg isa AbstractDict
        add_orders!(get(agg, "variables", nothing))
    end
    its = get(raw_data, "iterates", nothing)
    nits = 0
    if its isa AbstractVector
        nits = length(its)
        for idx in length(its):-1:1
            it = its[idx]
            if it isa AbstractDict
                add_orders!(get(it, "variables", nothing))
            end
        end
    end
    best_E = nothing; best_obj = Inf; nbuilt = 0; best_idx = 0; best_w = -1.0
    for w in (1.0, 0.0)
        for (pidx, o) in enumerate(pool)
            if time() > deadline && nbuilt > 0
                break
            end
            Eb = build(o, w, 0)
            nbuilt += 1
            Eb === nothing && continue
            ob = objf(Eb)
            if ob < best_obj - 1e-9
                best_obj = ob; best_E = Eb; best_idx = pidx; best_w = w
            end
        end
    end
    used_fallback = false
    if best_E === nothing
        used_fallback = true
        fb = copy(pool)
        push!(fb, sort(collect(1:N), by = i -> (d[i] - sum(nlen[i, :]), -beta[i], i)))
        for o in fb
            Eb = build(o, 0.0, 1)
            if Eb !== nothing
                best_obj = objf(Eb); best_E = Eb
                break
            end
        end
    end
    if best_E === nothing
        vals1 = Dict{String,Float64}()
        for nm in vnames
            v = rawv isa AbstractDict ? get(rawv, nm, 0.0) : 0.0
            vals1[nm] = v isa Number ? Float64(v) : 0.0
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals1, "diagnostics" => Dict{String,Any}("status" => "no_schedule"))
    end
    vals = Dict{String,Float64}()
    for nm in vnames
        vals[nm] = 0.0
    end
    for i in 1:N
        for j in 1:S
            cn = "c_$(i)_$(j)"
            if haskey(vals, cn)
                vals[cn] = Float64(best_E[i, j])
            end
            for l in (best_E[i, j] - nlen[i, j] + 1):best_E[i, j]
                dn = "delta_$(j)_$(i)_$(l)"
                if haskey(vals, dn)
                    vals[dn] = 1.0
                end
            end
        end
        cS = Float64(best_E[i, S])
        en = "e_$(i)"; tn = "t_$(i)"
        if haskey(vals, en)
            vals[en] = max(0.0, d[i] - cS)
        end
        if haskey(vals, tn)
            vals[tn] = max(0.0, cS - d[i])
        end
    end
    diag = Dict{String,Any}("pool_size" => length(pool), "builds" => nbuilt, "best_obj" => best_obj, "best_pool_index" => best_idx, "best_w" => best_w, "n_iterates" => nits, "fallback" => used_fallback)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t0 + max(0.05, min(0.6 * budget, budget - 2.0))
    fcopy = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fcopy[string(kk)] = vv isa Number ? Float64(vv) : 0.0
    end
    keep(msg) = Dict{String,Any}("method" => "agent_generated", "variables" => fcopy, "diagnostics" => Dict{String,Any}("status" => msg))
    orig = lr.original
    vnames = String[string(v) for v in orig.variable_names]
    rname(r) = r isa AbstractDict ? string(get(r, "name", "")) : string(r.name)
    rrhs(r) = r isa AbstractDict ? Float64(get(r, "rhs", 0.0)) : Float64(r.rhs)
    rsense(r) = r isa AbstractDict ? Symbol(get(r, "sense", "geq")) : Symbol(r.sense)
    cis = Int[]; cjs = Int[]; dls = Int[]
    dmap = Dict{String,NTuple{3,Int}}()
    for nm in vnames
        parts = split(nm, "_")
        if length(parts) == 3 && parts[1] == "c"
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
            if a !== nothing && b !== nothing
                push!(cis, a); push!(cjs, b)
            end
        elseif length(parts) == 4 && parts[1] == "delta"
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3]); q = tryparse(Int, parts[4])
            if a !== nothing && b !== nothing && q !== nothing
                dmap[nm] = (a, b, q); push!(dls, q)
            end
        end
    end
    N = isempty(cis) ? 0 : maximum(cis)
    S = isempty(cjs) ? 0 : maximum(cjs)
    L = isempty(dls) ? 0 : maximum(dls)
    if N == 0 || S == 0 || L == 0
        return keep("parse_fail")
    end
    alpha = zeros(Float64, N); beta = zeros(Float64, N)
    for (v, cf) in objective_function(orig.model).terms
        parts = split(name(v), "_")
        if length(parts) == 2
            i = tryparse(Int, parts[2])
            if i !== nothing && 1 <= i <= N
                if parts[1] == "e"
                    alpha[i] = Float64(cf)
                elseif parts[1] == "t"
                    beta[i] = Float64(cf)
                end
            end
        end
    end
    d = zeros(Float64, N); dset = falses(N); d5 = fill(NaN, N)
    nlen = zeros(Int, N, S); Mcap = ones(Int, S)
    for r in orig.constraint_data
        parts = split(rname(r), "_")
        if length(parts) == 2 && (parts[1] == "c3" || parts[1] == "c5")
            i = tryparse(Int, parts[2])
            if i !== nothing && 1 <= i <= N
                rh = rrhs(r); sn = rsense(r)
                if parts[1] == "c3"
                    d[i] = sn == :leq ? -rh : rh; dset[i] = true
                else
                    d5[i] = sn == :leq ? rh : -rh
                end
            end
        elseif length(parts) == 3 && (parts[1] == "c9" || parts[1] == "c6")
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
            if a !== nothing && b !== nothing
                if parts[1] == "c9" && 1 <= a <= N && 1 <= b <= S
                    nlen[a, b] = round(Int, rrhs(r))
                elseif parts[1] == "c6" && 1 <= a <= S
                    Mcap[a] = max(0, floor(Int, rrhs(r) + 1e-9))
                end
            end
        end
    end
    for r in lr.relaxed_data
        parts = split(rname(r), "_")
        if length(parts) == 3 && parts[1] == "c6"
            j = tryparse(Int, parts[2])
            if j !== nothing && 1 <= j <= S
                Mcap[j] = max(0, floor(Int, rrhs(r) + 1e-9))
            end
        end
    end
    for i in 1:N
        if !dset[i] && !isnan(d5[i])
            d[i] = d5[i]
        end
    end
    fs(nm) = get(fcopy, nm, 0.0)
    base_obj = 0.0
    for i in 1:N
        base_obj += alpha[i] * fs("e_$(i)") + beta[i] * fs("t_$(i)")
    end
    E = zeros(Int, N, S); cnt = zeros(Int, N, S)
    for (nm, tup) in dmap
        if fs(nm) > 0.5
            j = tup[1]; i = tup[2]; l = tup[3]
            if 1 <= i <= N && 1 <= j <= S
                cnt[i, j] += 1
                E[i, j] = max(E[i, j], l)
            end
        end
    end
    for i in 1:N, j in 1:S
        if nlen[i, j] <= 0
            nlen[i, j] = cnt[i, j]
        end
        if cnt[i, j] != nlen[i, j] || nlen[i, j] <= 0
            return keep("decode_fail")
        end
        if E[i, j] - nlen[i, j] + 1 < 1
            return keep("decode_fail")
        end
        for l in (E[i, j] - nlen[i, j] + 1):E[i, j]
            if fs("delta_$(j)_$(i)_$(l)") <= 0.5
                return keep("decode_fail")
            end
        end
    end
    occ = zeros(Int, S, L)
    for i in 1:N, j in 1:S
        for l in (E[i, j] - nlen[i, j] + 1):E[i, j]
            if 1 <= l <= L
                occ[j, l] += 1
            end
        end
        if j > 1 && E[i, j] - nlen[i, j] + 1 <= E[i, j - 1]
            return keep("decode_fail")
        end
    end
    for j in 1:S, l in 1:L
        if occ[j, l] > Mcap[j]
            return keep("decode_fail")
        end
    end
    etc(i, e) = alpha[i] * max(0.0, d[i] - e) + beta[i] * max(0.0, e - d[i])
    function objf(EE)
        s = 0.0
        for i in 1:N
            s += etc(i, EE[i, S])
        end
        return s
    end
    dpb = fill(Inf, S, L); parb = zeros(Int, S, L)
    pmv = fill(Inf, L); pma = zeros(Int, L)
    fe = Int[]; fc = Float64[]
    rs = Ref{UInt64}(0x2545F4914F6CDD1D)
    function rnd()
        x = rs[]
        x = xor(x, x << 13)
        x = xor(x, x >> 7)
        x = xor(x, x << 17)
        rs[] = x
        return x
    end
    randint(n::Int) = Int(rnd() % UInt64(max(1, n))) + 1
    randf() = Float64(rnd() >> 11) * 1.1102230246251565e-16
    function dp_place!(occ2::Matrix{Int}, E2::Matrix{Int}, i::Int, tb::Int, rm::Int)
        fill!(dpb, Inf); fill!(parb, 0)
        for j in 1:S
            n = nlen[i, j]
            if j > 1
                bv = Inf; ba = 0
                for l in 1:L
                    v = dpb[j - 1, l]
                    if v < bv || (tb == 1 && v < Inf && v <= bv)
                        bv = v; ba = l
                    end
                    pmv[l] = bv; pma[l] = ba
                end
            end
            fr = 0
            for e in 1:L
                fr = occ2[j, e] < Mcap[j] ? fr + 1 : 0
                if fr >= n && e >= n
                    st = e - n + 1
                    if j == 1
                        dpb[1, e] = 0.0
                    elseif st >= 2 && pmv[st - 1] < Inf
                        dpb[j, e] = pmv[st - 1]
                        parb[j, e] = pma[st - 1]
                    end
                end
            end
        end
        be = 0
        if rm <= 0
            best = Inf
            for e in 1:L
                if dpb[S, e] < Inf
                    v = etc(i, e)
                    if v < best - 1e-12
                        best = v; be = e
                    end
                end
            end
        else
            empty!(fe); empty!(fc)
            for e in 1:L
                if dpb[S, e] < Inf
                    push!(fe, e); push!(fc, etc(i, e))
                end
            end
            isempty(fe) && return false
            pp = sortperm(fc)
            mm = min(length(fe), rm)
            be = fe[pp[randint(mm)]]
        end
        be == 0 && return false
        e = be
        for j in S:-1:1
            E2[i, j] = e
            st = e - nlen[i, j] + 1
            for l in st:e
                occ2[j, l] += 1
            end
            if j > 1
                e = parb[j, e]
            end
        end
        return true
    end
    function remove_job!(i::Int)
        for j in 1:S
            for l in (E[i, j] - nlen[i, j] + 1):E[i, j]
                occ[j, l] -= 1
            end
        end
        return nothing
    end
    function add_job!(i::Int)
        for j in 1:S
            for l in (E[i, j] - nlen[i, j] + 1):E[i, j]
                occ[j, l] += 1
            end
        end
        return nothing
    end
    function jdist(x::Int, y::Int)
        bd = typemax(Int)
        for j in 1:S
            sx = E[x, j] - nlen[x, j] + 1; ex = E[x, j]
            sy = E[y, j] - nlen[y, j] + 1; ey = E[y, j]
            g = max(0, max(sx, sy) - min(ex, ey))
            bd = min(bd, g)
        end
        return bd
    end
    function perms(v::Vector{Int})
        length(v) <= 1 && return [copy(v)]
        out = Vector{Vector{Int}}()
        for a in 1:length(v)
            rest = Int[v[b] for b in 1:length(v) if b != a]
            for q in perms(rest)
                push!(out, vcat([v[a]], q))
            end
        end
        return out
    end
    function gen_sets(k::Int)
        costs = [etc(i, E[i, S]) for i in 1:N]
        byc = sort(collect(1:N), by = i -> (-costs[i], i))
        sets = Vector{Vector{Int}}(); sn = Set{Vector{Int}}()
        function adds(R::Vector{Int})
            Rs = sort(unique(R))
            if length(Rs) == k && !(Rs in sn)
                push!(sn, Rs); push!(sets, Rs)
            end
            return nothing
        end
        for r in 1:N
            x = byc[r]
            oth = sort([y for y in 1:N if y != x], by = y -> (jdist(x, y), y))
            adds(vcat([x], oth[1:min(k - 1, length(oth))]))
        end
        for r in 1:N
            adds([byc[mod1(r + q, N)] for q in 0:(k - 1)])
        end
        byt = sort(collect(1:N), by = i -> (E[i, S], i))
        for r in 1:(N - k + 1)
            adds(byt[r:(r + k - 1)])
        end
        return sets
    end
    function make_orders(R::Vector{Int})
        outs = Vector{Vector{Int}}(); so = Set{Vector{Int}}()
        function addo(o::Vector{Int})
            if !(o in so)
                push!(so, o); push!(outs, o)
            end
            return nothing
        end
        addo(sort(R, by = i -> (E[i, S], i)))
        addo(sort(R, by = i -> (-E[i, S], i)))
        addo(sort(R, by = i -> (d[i], -beta[i], i)))
        addo(sort(R, by = i -> (-beta[i], d[i], i)))
        addo(sort(R, by = i -> (-etc(i, E[i, S]), i)))
        addo(sort(R, by = i -> (d[i] - sum(nlen[i, :]), i)))
        if length(R) <= 4
            for p in perms(R)
                addo(p)
            end
        end
        return outs
    end
    function try_reinsert(R::Vector{Int}, ord::Vector{Int}, tb::Int)
        occ2 = copy(occ); E2 = copy(E)
        for i in R, j in 1:S
            for l in (E2[i, j] - nlen[i, j] + 1):E2[i, j]
                occ2[j, l] -= 1
            end
        end
        for i in ord
            if !dp_place!(occ2, E2, i, tb, 0)
                return nothing
            end
        end
        return (E2, occ2, objf(E2))
    end
    function feas_check(EE::Matrix{Int})
        oc = zeros(Int, S, L)
        for i in 1:N, j in 1:S
            st = EE[i, j] - nlen[i, j] + 1
            if st < 1 || EE[i, j] > L
                return false
            end
            if j > 1 && st <= EE[i, j - 1]
                return false
            end
            for l in st:EE[i, j]
                oc[j, l] += 1
            end
        end
        for j in 1:S, l in 1:L
            if oc[j, l] > Mcap[j]
                return false
            end
        end
        return true
    end
    cur = objf(E)
    start_obj = cur
    tbd = 0; kd = 1; fails_in_row = 0; naccept = 0; ntries = 0
    stopd = false
    while !stopd && time() < deadline
        sets = gen_sets(kd)
        found = false
        for R in sets
            time() >= deadline && break
            bestv = cur
            bE = nothing; bO = nothing
            for o in make_orders(R)
                time() >= deadline && break
                ntries += 1
                res = try_reinsert(R, o, tbd)
                res === nothing && continue
                if res[3] < bestv - 1e-9
                    bestv = res[3]; bE = res[1]; bO = res[2]
                end
            end
            if bE !== nothing
                E .= bE; occ .= bO; cur = bestv
                found = true; naccept += 1
                break
            end
        end
        if found
            kd = 1; fails_in_row = 0
        else
            kd += 1
            if kd > N
                fails_in_row += 1
                if fails_in_row >= 2
                    stopd = true
                else
                    tbd = 1 - tbd; kd = 1
                end
            end
        end
    end
    descent_obj = cur
    bestE = copy(E); bestO = copy(occ); bestc = cur
    sumab = 0.0
    for i in 1:N
        sumab += 0.5 * (alpha[i] + beta[i])
    end
    T0 = max(1e-3, sumab / N)
    Tend = 0.01 * T0
    oldrow = zeros(Int, N, S)
    inR = falses(N)
    Rv = Int[]
    nbr = Int[]
    nmoves = 0; nsa_acc = 0; ncyc_done = 0; noimp = 0
    ncyc = 6
    sa_start = time()
    cyc_len = max(0.0, deadline - sa_start) / ncyc
    while ncyc_done < ncyc && noimp < 3 && time() < deadline - 1e-3
        ncyc_done += 1
        E .= bestE; occ .= bestO; cur = bestc
        bc0 = bestc
        cstart = time(); cend = min(deadline, cstart + cyc_len)
        T = T0
        it = 0
        while true
            if (it & 31) == 0
                tnow = time()
                tnow >= cend && break
                frac = (tnow - cstart) / max(1e-9, cend - cstart)
                T = T0 * (Tend / T0)^frac
            end
            it += 1
            nmoves += 1
            rr = randf()
            kq = rr < 0.25 ? 1 : (rr < 0.55 ? 2 : (rr < 0.8 ? 3 : (rr < 0.95 ? 4 : 4 + randint(max(1, N - 3)))))
            kq = min(kq, N)
            sx = randint(N)
            empty!(Rv); fill!(inR, false)
            push!(Rv, sx); inR[sx] = true
            if kq > 1
                if randf() < 0.7
                    empty!(nbr)
                    for y in 1:N
                        if y != sx
                            push!(nbr, y)
                        end
                    end
                    exs = E[sx, S]
                    sort!(nbr, by = y -> (abs(E[y, S] - exs), y))
                    mq = min(length(nbr), 2 * (kq - 1) + 1)
                    while length(Rv) < kq
                        y = nbr[randint(mq)]
                        if !inR[y]
                            push!(Rv, y); inR[y] = true
                        end
                    end
                else
                    while length(Rv) < kq
                        y = randint(N)
                        if !inR[y]
                            push!(Rv, y); inR[y] = true
                        end
                    end
                end
            end
            oldc = 0.0
            for i in Rv
                for j in 1:S
                    oldrow[i, j] = E[i, j]
                end
                oldc += etc(i, E[i, S])
                remove_job!(i)
            end
            for a in length(Rv):-1:2
                b = randint(a)
                tmp = Rv[a]; Rv[a] = Rv[b]; Rv[b] = tmp
            end
            tbr = randint(2) - 1
            rfirst = randf() < (kq == 1 ? 0.5 : 0.3) ? 3 : 0
            np = 0; ok = true
            for q in 1:length(Rv)
                if dp_place!(occ, E, Rv[q], tbr, q == 1 ? rfirst : 0)
                    np += 1
                else
                    ok = false
                    break
                end
            end
            acc = false
            if ok
                newc = 0.0
                for i in Rv
                    newc += etc(i, E[i, S])
                end
                dl = newc - oldc
                if dl <= 1e-9 || randf() < exp(-dl / T)
                    acc = true
                    cur += dl
                end
            end
            if acc
                nsa_acc += 1
                if cur < bestc - 1e-9
                    cur = objf(E)
                    if cur < bestc - 1e-9
                        bestc = cur; bestE .= E; bestO .= occ
                    end
                end
            else
                for q in 1:np
                    remove_job!(Rv[q])
                end
                for i in Rv
                    for j in 1:S
                        E[i, j] = oldrow[i, j]
                    end
                    add_job!(i)
                end
            end
        end
        noimp = bestc < bc0 - 1e-9 ? 0 : noimp + 1
    end
    if bestc < base_obj - 1e-9 && feas_check(bestE)
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for i in 1:N
            for j in 1:S
                cn = "c_$(i)_$(j)"
                if haskey(vals, cn)
                    vals[cn] = Float64(bestE[i, j])
                end
                for l in (bestE[i, j] - nlen[i, j] + 1):bestE[i, j]
                    dn = "delta_$(j)_$(i)_$(l)"
                    if haskey(vals, dn)
                        vals[dn] = 1.0
                    end
                end
            end
            cS = Float64(bestE[i, S])
            en = "e_$(i)"; tn = "t_$(i)"
            if haskey(vals, en)
                vals[en] = max(0.0, d[i] - cS)
            end
            if haskey(vals, tn)
                vals[tn] = max(0.0, cS - d[i])
            end
        end
        diag = Dict{String,Any}("status" => "improved", "start_obj" => start_obj, "descent_obj" => descent_obj, "final_obj" => bestc, "accepts" => naccept, "tries" => ntries, "sa_moves" => nmoves, "sa_accepts" => nsa_acc, "sa_cycles" => ncyc_done)
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
    end
    return keep("no_improvement")
end