function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    orig = lr.original
    vnames = orig.variable_names
    trip = Tuple{Int,Int,Int}[]
    for vn in vnames
        parts = split(string(vn), "_")
        if length(parts) == 4 && parts[1] == "delta"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3]); a3 = tryparse(Int, parts[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing
                push!(trip, (a1, a2, a3))
            end
        end
    end
    S = isempty(trip) ? 0 : maximum(x[1] for x in trip)
    N = isempty(trip) ? 0 : maximum(x[2] for x in trip)
    L = isempty(trip) ? 0 : maximum(x[3] for x in trip)
    rhsmap = Dict{String,Float64}()
    cdat = orig.constraint_data
    recs = cdat isa AbstractDict ? collect(values(cdat)) : cdat
    for r in recs
        try
            rhsmap[string(r.name)] = Float64(r.rhs)
        catch
        end
    end
    getrhs = function (nm::String, default::Float64)
        if haskey(rhsmap, nm)
            return rhsmap[nm]
        end
        try
            cr = constraint_by_name(orig.model, nm)
            if cr !== nothing
                return Float64(normalized_rhs(cr))
            end
        catch
        end
        return default
    end
    ps = zeros(Int, S, N)
    for i in 1:N, j in 1:S
        ps[j, i] = max(0, round(Int, getrhs("c9_$(i)_$(j)", 1.0)))
    end
    d = zeros(Float64, N)
    for i in 1:N
        v = getrhs("c3_$(i)", NaN)
        if isnan(v)
            v2 = getrhs("c5_$(i)", NaN)
            v = isnan(v2) ? Float64(L) : -v2
        end
        d[i] = v
    end
    Mcap = zeros(Int, S)
    for j in 1:S
        Mcap[j] = max(0, floor(Int, getrhs("c6_$(j)_1", 1.0) + 1e-9))
    end
    alpha = zeros(Float64, N)
    beta = zeros(Float64, N)
    objf = objective_function(orig.model)
    for (v, coef) in objf.terms
        parts = split(string(name(v)), "_")
        if length(parts) == 2
            kk = tryparse(Int, parts[2])
            if kk !== nothing && 1 <= kk <= N
                if parts[1] == "e"
                    alpha[kk] += Float64(coef)
                elseif parts[1] == "t"
                    beta[kk] += Float64(coef)
                end
            end
        end
    end
    canprune = all(x -> x >= 0, alpha) && all(x -> x >= 0, beta)
    jobcost = (i::Int, en::Int) -> (Float64(en) <= d[i] ? alpha[i] * (d[i] - en) : beta[i] * (en - d[i]))
    function minblocked(us::Matrix{Int}, j::Int, aa::Int, bb::Int)::Int
        m = Mcap[j]
        for l in aa:bb
            if us[j, l] >= m
                return l
            end
        end
        return 0
    end
    function maxblocked(us::Matrix{Int}, j::Int, aa::Int, bb::Int)::Int
        m = Mcap[j]
        for l in bb:-1:aa
            if us[j, l] >= m
                return l
            end
        end
        return 0
    end
    function backward!(i::Int, TT::Int, us::Matrix{Int}, out::Vector{Int})::Bool
        hi = TT
        for j in S:-1:1
            ln = ps[j, i]
            bb = hi
            fnd = false
            while bb - ln + 1 >= 1
                qq = minblocked(us, j, bb - ln + 1, bb)
                if qq == 0
                    fnd = true
                    break
                end
                bb = qq - 1
            end
            fnd || return false
            out[j] = bb
            hi = bb - ln
        end
        return true
    end
    function forward!(i::Int, minEnd::Int, us::Matrix{Int}, out::Vector{Int})::Bool
        lo = 1
        for j in 1:S
            ln = ps[j, i]
            aa = lo
            if j == S
                aa = max(aa, minEnd - ln + 1)
            end
            fnd = false
            while aa + ln - 1 <= L
                qq = maxblocked(us, j, aa, aa + ln - 1)
                if qq == 0
                    fnd = true
                    break
                end
                aa = qq + 1
            end
            fnd || return false
            out[j] = aa + ln - 1
            lo = out[j] + 1
        end
        return true
    end
    function commit!(i::Int, out::Vector{Int}, us::Matrix{Int}, en::Matrix{Int})
        for j in 1:S
            en[j, i] = out[j]
            for l in (out[j] - ps[j, i] + 1):out[j]
                us[j, l] += 1
            end
        end
        return nothing
    end
    function place!(i::Int, jm::Bool, us::Matrix{Int}, en::Matrix{Int}, tA::Vector{Int}, tB::Vector{Int})::Float64
        if !jm
            forward!(i, 1, us, tA) || return Inf
            commit!(i, tA, us, en)
            return jobcost(i, tA[S])
        end
        DD = floor(Int, min(d[i], 1.0e15) + 1e-9)
        cA = Inf
        cB = Inf
        TT = min(DD, L)
        if TT >= 0 && backward!(i, TT, us, tA)
            cA = jobcost(i, tA[S])
        end
        mE = max(DD + 1, 1)
        if mE <= L + 1 && forward!(i, mE, us, tB)
            cB = jobcost(i, tB[S])
        end
        if cA == Inf && cB == Inf
            return Inf
        end
        if cA <= cB
            commit!(i, tA, us, en)
            return cA
        else
            commit!(i, tB, us, en)
            return cB
        end
    end
    function decode_from!(order::Vector{Int}, k0::Int, jm::Bool, us::Matrix{Int}, en::Matrix{Int}, startcost::Float64, ub::Float64, tA::Vector{Int}, tB::Vector{Int})::Float64
        total = startcost
        for pos in k0:length(order)
            pc = place!(order[pos], jm, us, en, tA, tB)
            pc == Inf && return Inf
            total += pc
            if canprune && total >= ub
                return Inf
            end
        end
        return total
    end
    tA0 = zeros(Int, S)
    tB0 = zeros(Int, S)
    function build_solution(order::Vector{Int}, jm::Bool)
        use2 = zeros(Int, S, L)
        ends2 = zeros(Int, S, N)
        cst = decode_from!(order, 1, jm, use2, ends2, 0.0, Inf, tA0, tB0)
        vals = Dict{String,Float64}()
        for vn in vnames
            vals[string(vn)] = 0.0
        end
        for i in 1:N
            for j in 1:S
                ee = ends2[j, i]
                vals["c_$(i)_$(j)"] = Float64(ee)
                for l in (ee - ps[j, i] + 1):ee
                    vals["delta_$(j)_$(i)_$(l)"] = 1.0
                end
            end
            cS = Float64(ends2[S, i])
            vals["e_$(i)"] = max(0.0, d[i] - cS)
            vals["t_$(i)"] = max(0.0, cS - d[i])
        end
        return vals, cst
    end
    if N == 0 || S == 0
        vals0 = Dict{String,Float64}()
        for vn in vnames
            vals0[string(vn)] = 0.0
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals0, "diagnostics" => Dict{String,Any}("note" => "empty"))
    end
    totps = [sum(ps[j, i] for j in 1:S) for i in 1:N]
    orders = Vector{Vector{Int}}()
    push!(orders, sort(collect(1:N), by = i -> (d[i], -beta[i], i)))
    push!(orders, sort(collect(1:N), by = i -> (d[i] - totps[i], -beta[i], i)))
    push!(orders, sort(collect(1:N), by = i -> (totps[i], d[i], i)))
    push!(orders, sort(collect(1:N), by = i -> (-totps[i], d[i], i)))
    push!(orders, sort(collect(1:N), by = i -> (-beta[i], d[i], i)))
    push!(orders, collect(1:N))
    use = zeros(Int, S, L)
    ends = zeros(Int, S, N)
    bestCost = Inf
    bestOrder = collect(1:N)
    bestJit = true
    for md in (true, false)
        for o in orders
            fill!(use, 0)
            cc = decode_from!(o, 1, md, use, ends, 0.0, Inf, tA0, tB0)
            if cc < bestCost
                bestCost = cc
                bestOrder = copy(o)
                bestJit = md
            end
        end
    end
    if bestCost == Inf
        seed = UInt64(88172645463325252)
        perm = collect(1:N)
        while time() - t0 < 0.4 * budget
            for k in N:-1:2
                seed = seed * UInt64(6364136223846793005) + UInt64(1442695040888963407)
                rr = Int((seed >> 33) % UInt64(k)) + 1
                perm[k], perm[rr] = perm[rr], perm[k]
            end
            for md in (true, false)
                fill!(use, 0)
                cc = decode_from!(perm, 1, md, use, ends, 0.0, Inf, tA0, tB0)
                if cc < bestCost
                    bestCost = cc
                    bestOrder = copy(perm)
                    bestJit = md
                end
            end
            bestCost < Inf && break
        end
    end
    rvals, rcost = build_solution(bestOrder, bestJit)
    return Dict{String,Any}("method" => "agent_generated", "variables" => rvals, "diagnostics" => Dict{String,Any}("cost" => (rcost == Inf ? -1.0 : rcost), "jit" => bestJit))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    deadline = t0 + max(0.0, min(0.75 * budget, budget - 1.5))
    fsol = Dict{String,Float64}()
    for (kk0, vv0) in feasible_solution
        fsol[string(kk0)] = Float64(vv0)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fsol, "diagnostics" => Dict{String,Any}("improved" => false))
    orig = lr.original
    vnames = orig.variable_names
    trip = Tuple{Int,Int,Int}[]
    for vn in vnames
        parts = split(string(vn), "_")
        if length(parts) == 4 && parts[1] == "delta"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3]); a3 = tryparse(Int, parts[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing
                push!(trip, (a1, a2, a3))
            end
        end
    end
    S = isempty(trip) ? 0 : maximum(x[1] for x in trip)
    N = isempty(trip) ? 0 : maximum(x[2] for x in trip)
    L = isempty(trip) ? 0 : maximum(x[3] for x in trip)
    rhsmap = Dict{String,Float64}()
    cdat = orig.constraint_data
    recs = cdat isa AbstractDict ? collect(values(cdat)) : cdat
    for r in recs
        try
            rhsmap[string(r.name)] = Float64(r.rhs)
        catch
        end
    end
    getrhs = function (nm::String, default::Float64)
        if haskey(rhsmap, nm)
            return rhsmap[nm]
        end
        try
            cr = constraint_by_name(orig.model, nm)
            if cr !== nothing
                return Float64(normalized_rhs(cr))
            end
        catch
        end
        return default
    end
    ps = zeros(Int, S, N)
    for i in 1:N, j in 1:S
        ps[j, i] = max(0, round(Int, getrhs("c9_$(i)_$(j)", 1.0)))
    end
    d = zeros(Float64, N)
    for i in 1:N
        v = getrhs("c3_$(i)", NaN)
        if isnan(v)
            v2 = getrhs("c5_$(i)", NaN)
            v = isnan(v2) ? Float64(L) : -v2
        end
        d[i] = v
    end
    Mcap = zeros(Int, S)
    for j in 1:S
        Mcap[j] = max(0, floor(Int, getrhs("c6_$(j)_1", 1.0) + 1e-9))
    end
    alpha = zeros(Float64, N)
    beta = zeros(Float64, N)
    objf = objective_function(orig.model)
    for (v, coef) in objf.terms
        parts = split(string(name(v)), "_")
        if length(parts) == 2
            kk = tryparse(Int, parts[2])
            if kk !== nothing && 1 <= kk <= N
                if parts[1] == "e"
                    alpha[kk] += Float64(coef)
                elseif parts[1] == "t"
                    beta[kk] += Float64(coef)
                end
            end
        end
    end
    canprune = all(x -> x >= 0, alpha) && all(x -> x >= 0, beta)
    jobcost = (i::Int, en::Int) -> (Float64(en) <= d[i] ? alpha[i] * (d[i] - en) : beta[i] * (en - d[i]))
    function minblocked(us::Matrix{Int}, j::Int, aa::Int, bb::Int)::Int
        m = Mcap[j]
        for l in aa:bb
            if us[j, l] >= m
                return l
            end
        end
        return 0
    end
    function maxblocked(us::Matrix{Int}, j::Int, aa::Int, bb::Int)::Int
        m = Mcap[j]
        for l in bb:-1:aa
            if us[j, l] >= m
                return l
            end
        end
        return 0
    end
    function backward!(i::Int, TT::Int, us::Matrix{Int}, out::Vector{Int})::Bool
        hi = TT
        for j in S:-1:1
            ln = ps[j, i]
            bb = hi
            fnd = false
            while bb - ln + 1 >= 1
                qq = minblocked(us, j, bb - ln + 1, bb)
                if qq == 0
                    fnd = true
                    break
                end
                bb = qq - 1
            end
            fnd || return false
            out[j] = bb
            hi = bb - ln
        end
        return true
    end
    function forward!(i::Int, minEnd::Int, us::Matrix{Int}, out::Vector{Int})::Bool
        lo = 1
        for j in 1:S
            ln = ps[j, i]
            aa = lo
            if j == S
                aa = max(aa, minEnd - ln + 1)
            end
            fnd = false
            while aa + ln - 1 <= L
                qq = maxblocked(us, j, aa, aa + ln - 1)
                if qq == 0
                    fnd = true
                    break
                end
                aa = qq + 1
            end
            fnd || return false
            out[j] = aa + ln - 1
            lo = out[j] + 1
        end
        return true
    end
    function commit!(i::Int, out::Vector{Int}, us::Matrix{Int}, en::Matrix{Int})
        for j in 1:S
            en[j, i] = out[j]
            for l in (out[j] - ps[j, i] + 1):out[j]
                us[j, l] += 1
            end
        end
        return nothing
    end
    function place!(i::Int, jm::Bool, us::Matrix{Int}, en::Matrix{Int}, tA::Vector{Int}, tB::Vector{Int})::Float64
        if !jm
            forward!(i, 1, us, tA) || return Inf
            commit!(i, tA, us, en)
            return jobcost(i, tA[S])
        end
        DD = floor(Int, min(d[i], 1.0e15) + 1e-9)
        cA = Inf
        cB = Inf
        TT = min(DD, L)
        if TT >= 0 && backward!(i, TT, us, tA)
            cA = jobcost(i, tA[S])
        end
        mE = max(DD + 1, 1)
        if mE <= L + 1 && forward!(i, mE, us, tB)
            cB = jobcost(i, tB[S])
        end
        if cA == Inf && cB == Inf
            return Inf
        end
        if cA <= cB
            commit!(i, tA, us, en)
            return cA
        else
            commit!(i, tB, us, en)
            return cB
        end
    end
    function decode_from!(order::Vector{Int}, k0::Int, jm::Bool, us::Matrix{Int}, en::Matrix{Int}, startcost::Float64, ub::Float64, tA::Vector{Int}, tB::Vector{Int})::Float64
        total = startcost
        for pos in k0:length(order)
            pc = place!(order[pos], jm, us, en, tA, tB)
            pc == Inf && return Inf
            total += pc
            if canprune && total >= ub
                return Inf
            end
        end
        return total
    end
    tA0 = zeros(Int, S)
    tB0 = zeros(Int, S)
    function build_solution(order::Vector{Int}, jm::Bool)
        use2 = zeros(Int, S, L)
        ends2 = zeros(Int, S, N)
        cst = decode_from!(order, 1, jm, use2, ends2, 0.0, Inf, tA0, tB0)
        vals = Dict{String,Float64}()
        for vn in vnames
            vals[string(vn)] = 0.0
        end
        for i in 1:N
            for j in 1:S
                ee = ends2[j, i]
                vals["c_$(i)_$(j)"] = Float64(ee)
                for l in (ee - ps[j, i] + 1):ee
                    vals["delta_$(j)_$(i)_$(l)"] = 1.0
                end
            end
            cS = Float64(ends2[S, i])
            vals["e_$(i)"] = max(0.0, d[i] - cS)
            vals["t_$(i)"] = max(0.0, cS - d[i])
        end
        return vals, cst
    end
    if N == 0 || S == 0
        return fallback
    end
    objconst = Float64(objf.constant)
    fcost = objconst
    for (v, coef) in objf.terms
        fcost += Float64(coef) * get(fsol, string(name(v)), 0.0)
    end
    totps = [sum(ps[j, i] for j in 1:S) for i in 1:N]
    orders = Vector{Vector{Int}}()
    push!(orders, sort(collect(1:N), by = i -> (get(fsol, "c_$(i)_1", 0.0), i)))
    push!(orders, sort(collect(1:N), by = i -> (get(fsol, "c_$(i)_$(S)", 0.0), i)))
    push!(orders, sort(collect(1:N), by = i -> (d[i], -beta[i], i)))
    push!(orders, sort(collect(1:N), by = i -> (d[i] - totps[i], -beta[i], i)))
    push!(orders, sort(collect(1:N), by = i -> (totps[i], d[i], i)))
    push!(orders, sort(collect(1:N), by = i -> (-totps[i], d[i], i)))
    push!(orders, sort(collect(1:N), by = i -> (-beta[i], d[i], i)))
    push!(orders, collect(1:N))
    use = zeros(Int, S, L)
    ends = zeros(Int, S, N)
    bestCost = Inf
    bestOrder = collect(1:N)
    bestJit = true
    for md in (true, false)
        for o in orders
            fill!(use, 0)
            cc = decode_from!(o, 1, md, use, ends, 0.0, Inf, tA0, tB0)
            if cc < bestCost
                bestCost = cc
                bestOrder = copy(o)
                bestJit = md
            end
        end
    end
    if bestCost == Inf
        return fallback
    end
    jitmode = bestJit
    snapUse = [zeros(Int, S, L) for _ in 1:(N + 1)]
    snapCost = zeros(Float64, N + 1)
    work = zeros(Int, S, L)
    endsW = zeros(Int, S, N)
    function record!(order::Vector{Int})::Float64
        fill!(work, 0)
        total = 0.0
        for pos in 1:N
            copyto!(snapUse[pos], work)
            snapCost[pos] = total
            pc = place!(order[pos], jitmode, work, endsW, tA0, tB0)
            total += pc
        end
        copyto!(snapUse[N + 1], work)
        snapCost[N + 1] = total
        return total
    end
    function evalc(order::Vector{Int}, k0::Int, ub::Float64)::Float64
        copyto!(work, snapUse[k0])
        return decode_from!(order, k0, jitmode, work, endsW, snapCost[k0], ub, tA0, tB0)
    end
    cur = copy(bestOrder)
    curCost = record!(cur)
    gBest = copy(cur)
    gCost = curCost
    cand = copy(cur)
    seed = UInt64(0x9E3779B97F4A7C15)
    iters = 0
    restarts = 0
    while time() < deadline
        improved = true
        while improved && time() < deadline
            improved = false
            for a in 1:(N - 1)
                time() >= deadline && break
                copyto!(cand, cur)
                cand[a], cand[a + 1] = cand[a + 1], cand[a]
                cc = evalc(cand, a, curCost - 1e-9)
                iters += 1
                if cc < curCost - 1e-9
                    copyto!(cur, cand)
                    curCost = record!(cur)
                    improved = true
                end
            end
            for a in 1:N, b in 1:N
                abs(a - b) <= 1 && continue
                time() >= deadline && break
                copyto!(cand, cur)
                x = cur[a]
                if a < b
                    for q in a:(b - 1)
                        cand[q] = cur[q + 1]
                    end
                else
                    for q in (b + 1):a
                        cand[q] = cur[q - 1]
                    end
                end
                cand[b] = x
                cc = evalc(cand, min(a, b), curCost - 1e-9)
                iters += 1
                if cc < curCost - 1e-9
                    copyto!(cur, cand)
                    curCost = record!(cur)
                    improved = true
                end
            end
            for a in 1:(N - 2), b in (a + 2):N
                time() >= deadline && break
                copyto!(cand, cur)
                cand[a], cand[b] = cand[b], cand[a]
                cc = evalc(cand, a, curCost - 1e-9)
                iters += 1
                if cc < curCost - 1e-9
                    copyto!(cur, cand)
                    curCost = record!(cur)
                    improved = true
                end
            end
        end
        if curCost < gCost
            gCost = curCost
            copyto!(gBest, cur)
        end
        if N < 3 || time() >= deadline
            break
        end
        restarts += 1
        ks = 2 + (restarts % 3)
        tries = 0
        curCost = Inf
        while curCost == Inf && tries < 20
            tries += 1
            copyto!(cur, gBest)
            for _ in 1:ks
                seed = seed * UInt64(6364136223846793005) + UInt64(1442695040888963407)
                r1 = Int((seed >> 33) % UInt64(N)) + 1
                seed = seed * UInt64(6364136223846793005) + UInt64(1442695040888963407)
                r2 = Int((seed >> 33) % UInt64(N)) + 1
                cur[r1], cur[r2] = cur[r2], cur[r1]
            end
            curCost = record!(cur)
        end
        if curCost == Inf
            copyto!(cur, gBest)
            curCost = record!(cur)
        end
    end
    if gCost + objconst < fcost - 1e-7
        newvals, newcost = build_solution(gBest, jitmode)
        if newcost < Inf && newcost + objconst < fcost - 1e-7
            return Dict{String,Any}("method" => "agent_generated", "variables" => newvals, "diagnostics" => Dict{String,Any}("improved" => true, "iters" => iters, "restarts" => restarts, "cost" => newcost + objconst))
        end
    end
    return fallback
end