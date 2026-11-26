function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    vnames = [String(x) for x in lr.original.variable_names]
    js = Int[]; is_ = Int[]; ls = Int[]
    for nm in vnames
        parts = split(nm, "_")
        if length(parts) == 4 && parts[1] == "delta"
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3]); c = tryparse(Int, parts[4])
            if a !== nothing && b !== nothing && c !== nothing
                push!(js, a); push!(is_, b); push!(ls, c)
            end
        end
    end
    S = isempty(js) ? 0 : maximum(js)
    N = isempty(is_) ? 0 : maximum(is_)
    L = isempty(ls) ? 0 : maximum(ls)
    lenb = fill(-1, S, N)
    Mcap = fill(-1, S)
    dd = zeros(Float64, N)
    dfound = falses(N)
    alpha = zeros(Float64, N); beta = zeros(Float64, N)
    objf = objective_function(lr.original.model)
    for (v, coef) in objf.terms
        parts = split(name(v), "_")
        if length(parts) == 2
            k = tryparse(Int, parts[2])
            if k !== nothing && 1 <= k <= N
                if parts[1] == "e"
                    alpha[k] += coef
                elseif parts[1] == "t"
                    beta[k] += coef
                end
            end
        end
    end
    function absorb!(nm::String, sense::Symbol, r::Float64)
        parts = split(nm, "_")
        isempty(parts) && return nothing
        tag = parts[1]
        if tag == "c9" && length(parts) == 3
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
            if a !== nothing && b !== nothing && 1 <= a <= N && 1 <= b <= S
                lenb[b, a] = round(Int, abs(r))
            end
        elseif tag == "c6" && length(parts) == 3
            a = tryparse(Int, parts[2])
            if a !== nothing && 1 <= a <= S && Mcap[a] < 0
                Mcap[a] = max(0, round(Int, sense == :geq ? -r : r))
            end
        elseif tag == "c3" && length(parts) == 2
            a = tryparse(Int, parts[2])
            if a !== nothing && 1 <= a <= N && !dfound[a]
                dd[a] = sense == :leq ? -r : r
                dfound[a] = true
            end
        end
        return nothing
    end
    for rec in lr.original.constraint_data
        try
            absorb!(String(rec.name), Symbol(rec.sense), Float64(rec.rhs))
        catch
        end
    end
    if any(x -> x < 0, lenb) || any(x -> x < 0, Mcap) || !all(dfound)
        try
            m = lr.original.model
            for (F, ST) in list_of_constraint_types(m)
                for cref in all_constraints(m, F, ST)
                    try
                        nm = name(cref)
                        isempty(nm) && continue
                        co = constraint_object(cref)
                        r = Float64(MOI.constant(co.set))
                        sn = co.set isa MOI.LessThan ? :leq : (co.set isa MOI.GreaterThan ? :geq : :eq)
                        absorb!(nm, sn, r)
                    catch
                    end
                end
            end
        catch
        end
    end
    for j in 1:S
        if Mcap[j] < 0
            Mcap[j] = 1
        end
        for i in 1:N
            if lenb[j, i] < 0
                lenb[j, i] = 1
            end
        end
    end
    jobcost(i, c) = alpha[i] * max(0.0, dd[i] - c) + beta[i] * max(0.0, c - dd[i])
    function decode(perm::Vector{Int})
        cnt = zeros(Int, S, L)
        busy = falses(N, L)
        st = zeros(Int, S, N); en = zeros(Int, S, N)
        for i in perm
            prev = 0
            for j in 1:S
                ln = lenb[j, i]
                if ln <= 0
                    st[j, i] = 0; en[j, i] = prev
                    continue
                end
                s0 = prev + 1; found = false
                while s0 + ln - 1 <= L
                    bad = 0
                    for u in s0:(s0 + ln - 1)
                        if cnt[j, u] >= Mcap[j] || busy[i, u]
                            bad = u; break
                        end
                    end
                    if bad == 0
                        found = true; break
                    end
                    s0 = bad + 1
                end
                if !found
                    return (false, Inf, st, en)
                end
                for u in s0:(s0 + ln - 1)
                    cnt[j, u] += 1; busy[i, u] = true
                end
                st[j, i] = s0; en[j, i] = s0 + ln - 1; prev = en[j, i]
            end
        end
        if S >= 1
            for pass in 1:(N + 2)
                changed = false
                ord = sort(collect(1:N), by = i -> (-en[S, i], i))
                for i in ord
                    ln = lenb[S, i]
                    ln <= 0 && continue
                    cur = en[S, i]
                    lo = (S > 1 ? en[S - 1, i] : 0) + ln
                    for u in st[S, i]:cur
                        cnt[S, u] -= 1; busy[i, u] = false
                    end
                    bestE = cur; bestC = jobcost(i, cur)
                    for e2 in lo:L
                        e2 == cur && continue
                        cc = jobcost(i, e2)
                        cc < bestC - 1e-12 || continue
                        okk = true
                        for u in (e2 - ln + 1):e2
                            if cnt[S, u] >= Mcap[S] || busy[i, u]
                                okk = false; break
                            end
                        end
                        if okk
                            bestE = e2; bestC = cc
                        end
                    end
                    for u in (bestE - ln + 1):bestE
                        cnt[S, u] += 1; busy[i, u] = true
                    end
                    if bestE != cur
                        changed = true
                    end
                    st[S, i] = bestE - ln + 1; en[S, i] = bestE
                end
                changed || break
            end
        end
        total = 0.0
        for i in 1:N
            total += jobcost(i, Float64(S >= 1 ? en[S, i] : 0))
        end
        return (true, total, st, en)
    end
    function build(st, en)
        vars = Dict{String,Float64}()
        for nm in vnames
            vars[nm] = 0.0
        end
        for i in 1:N
            for j in 1:S
                k = "c_$(i)_$(j)"
                if haskey(vars, k)
                    vars[k] = Float64(en[j, i])
                end
                if lenb[j, i] > 0
                    for u in st[j, i]:en[j, i]
                        k2 = "delta_$(j)_$(i)_$(u)"
                        if haskey(vars, k2)
                            vars[k2] = 1.0
                        end
                    end
                end
            end
            cS = Float64(S >= 1 ? en[S, i] : 0)
            ke = "e_$(i)"; kt = "t_$(i)"
            if haskey(vars, ke)
                vars[ke] = max(0.0, dd[i] - cS)
            end
            if haskey(vars, kt)
                vars[kt] = max(0.0, cS - dd[i])
            end
        end
        return vars
    end
    tot = zeros(Int, N)
    for i in 1:N, j in 1:S
        tot[i] += max(lenb[j, i], 0)
    end
    edd = sort(collect(1:N), by = i -> (dd[i], -beta[i] / max(tot[i], 1), i))
    cands = Vector{Vector{Int}}()
    push!(cands, edd)
    push!(cands, sort(collect(1:N), by = i -> (tot[i], i)))
    push!(cands, collect(1:N))
    push!(cands, sort(collect(1:N), by = i -> (dd[i] - tot[i], i)))
    chosen = 0
    res = (false, Inf, zeros(Int, S, N), zeros(Int, S, N))
    for (ci, p) in enumerate(cands)
        r = decode(p)
        if r[1]
            res = r; chosen = ci
            break
        end
    end
    vars = build(res[3], res[4])
    diag = Dict{String,Any}("cost" => res[2], "order_used" => chosen, "N" => N, "S" => S, "L" => L)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    margin = min(2.0, 0.15 * budget)
    deadline = t0 + budget - margin
    vnames = [String(x) for x in lr.original.variable_names]
    fsv = Dict{String,Float64}()
    for (k, v) in feasible_solution
        fsv[String(k)] = Float64(v)
    end
    js = Int[]; is_ = Int[]; ls = Int[]
    for nm in vnames
        parts = split(nm, "_")
        if length(parts) == 4 && parts[1] == "delta"
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3]); c = tryparse(Int, parts[4])
            if a !== nothing && b !== nothing && c !== nothing
                push!(js, a); push!(is_, b); push!(ls, c)
            end
        end
    end
    S = isempty(js) ? 0 : maximum(js)
    N = isempty(is_) ? 0 : maximum(is_)
    L = isempty(ls) ? 0 : maximum(ls)
    lenb = fill(-1, S, N)
    Mcap = fill(-1, S)
    dd = zeros(Float64, N)
    dfound = falses(N)
    alpha = zeros(Float64, N); beta = zeros(Float64, N)
    objf = objective_function(lr.original.model)
    fsobj = 0.0
    for (v, coef) in objf.terms
        vn = name(v)
        fsobj += coef * get(fsv, vn, 0.0)
        parts = split(vn, "_")
        if length(parts) == 2
            k = tryparse(Int, parts[2])
            if k !== nothing && 1 <= k <= N
                if parts[1] == "e"
                    alpha[k] += coef
                elseif parts[1] == "t"
                    beta[k] += coef
                end
            end
        end
    end
    function absorb!(nm::String, sense::Symbol, r::Float64)
        parts = split(nm, "_")
        isempty(parts) && return nothing
        tag = parts[1]
        if tag == "c9" && length(parts) == 3
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
            if a !== nothing && b !== nothing && 1 <= a <= N && 1 <= b <= S
                lenb[b, a] = round(Int, abs(r))
            end
        elseif tag == "c6" && length(parts) == 3
            a = tryparse(Int, parts[2])
            if a !== nothing && 1 <= a <= S && Mcap[a] < 0
                Mcap[a] = max(0, round(Int, sense == :geq ? -r : r))
            end
        elseif tag == "c3" && length(parts) == 2
            a = tryparse(Int, parts[2])
            if a !== nothing && 1 <= a <= N && !dfound[a]
                dd[a] = sense == :leq ? -r : r
                dfound[a] = true
            end
        end
        return nothing
    end
    for rec in lr.original.constraint_data
        try
            absorb!(String(rec.name), Symbol(rec.sense), Float64(rec.rhs))
        catch
        end
    end
    if any(x -> x < 0, lenb) || any(x -> x < 0, Mcap) || !all(dfound)
        try
            m = lr.original.model
            for (F, ST) in list_of_constraint_types(m)
                for cref in all_constraints(m, F, ST)
                    try
                        nm = name(cref)
                        isempty(nm) && continue
                        co = constraint_object(cref)
                        r = Float64(MOI.constant(co.set))
                        sn = co.set isa MOI.LessThan ? :leq : (co.set isa MOI.GreaterThan ? :geq : :eq)
                        absorb!(nm, sn, r)
                    catch
                    end
                end
            end
        catch
        end
    end
    for j in 1:S
        if Mcap[j] < 0
            Mcap[j] = 1
        end
        for i in 1:N
            if lenb[j, i] < 0
                lenb[j, i] = 1
            end
        end
    end
    jobcost(i, c) = alpha[i] * max(0.0, dd[i] - c) + beta[i] * max(0.0, c - dd[i])
    function decode(perm::Vector{Int})
        cnt = zeros(Int, S, L)
        busy = falses(N, L)
        st = zeros(Int, S, N); en = zeros(Int, S, N)
        for i in perm
            prev = 0
            for j in 1:S
                ln = lenb[j, i]
                if ln <= 0
                    st[j, i] = 0; en[j, i] = prev
                    continue
                end
                s0 = prev + 1; found = false
                while s0 + ln - 1 <= L
                    bad = 0
                    for u in s0:(s0 + ln - 1)
                        if cnt[j, u] >= Mcap[j] || busy[i, u]
                            bad = u; break
                        end
                    end
                    if bad == 0
                        found = true; break
                    end
                    s0 = bad + 1
                end
                if !found
                    return (false, Inf, st, en)
                end
                for u in s0:(s0 + ln - 1)
                    cnt[j, u] += 1; busy[i, u] = true
                end
                st[j, i] = s0; en[j, i] = s0 + ln - 1; prev = en[j, i]
            end
        end
        if S >= 1
            for pass in 1:(N + 2)
                changed = false
                ord = sort(collect(1:N), by = i -> (-en[S, i], i))
                for i in ord
                    ln = lenb[S, i]
                    ln <= 0 && continue
                    cur = en[S, i]
                    lo = (S > 1 ? en[S - 1, i] : 0) + ln
                    for u in st[S, i]:cur
                        cnt[S, u] -= 1; busy[i, u] = false
                    end
                    bestE = cur; bestC = jobcost(i, cur)
                    for e2 in lo:L
                        e2 == cur && continue
                        cc = jobcost(i, e2)
                        cc < bestC - 1e-12 || continue
                        okk = true
                        for u in (e2 - ln + 1):e2
                            if cnt[S, u] >= Mcap[S] || busy[i, u]
                                okk = false; break
                            end
                        end
                        if okk
                            bestE = e2; bestC = cc
                        end
                    end
                    for u in (bestE - ln + 1):bestE
                        cnt[S, u] += 1; busy[i, u] = true
                    end
                    if bestE != cur
                        changed = true
                    end
                    st[S, i] = bestE - ln + 1; en[S, i] = bestE
                end
                changed || break
            end
        end
        total = 0.0
        for i in 1:N
            total += jobcost(i, Float64(S >= 1 ? en[S, i] : 0))
        end
        return (true, total, st, en)
    end
    function build(st, en)
        vars = Dict{String,Float64}()
        for nm in vnames
            vars[nm] = 0.0
        end
        for i in 1:N
            for j in 1:S
                k = "c_$(i)_$(j)"
                if haskey(vars, k)
                    vars[k] = Float64(en[j, i])
                end
                if lenb[j, i] > 0
                    for u in st[j, i]:en[j, i]
                        k2 = "delta_$(j)_$(i)_$(u)"
                        if haskey(vars, k2)
                            vars[k2] = 1.0
                        end
                    end
                end
            end
            cS = Float64(S >= 1 ? en[S, i] : 0)
            ke = "e_$(i)"; kt = "t_$(i)"
            if haskey(vars, ke)
                vars[ke] = max(0.0, dd[i] - cS)
            end
            if haskey(vars, kt)
                vars[kt] = max(0.0, cS - dd[i])
            end
        end
        return vars
    end
    tot = zeros(Int, N)
    for i in 1:N, j in 1:S
        tot[i] += max(lenb[j, i], 0)
    end
    starts = Vector{Vector{Int}}()
    push!(starts, sort(collect(1:N), by = i -> (dd[i], -beta[i] / max(tot[i], 1), i)))
    push!(starts, sort(collect(1:N), by = i -> (get(fsv, "c_$(i)_1", 0.0), i)))
    push!(starts, sort(collect(1:N), by = i -> (dd[i] - tot[i], i)))
    push!(starts, sort(collect(1:N), by = i -> (get(fsv, "c_$(i)_$(S)", 0.0), i)))
    push!(starts, sort(collect(1:N), by = i -> (dd[i], -max(alpha[i], beta[i]), i)))
    bestCost = Inf
    bestSt = zeros(Int, S, N); bestEn = zeros(Int, S, N)
    nevals = 0
    seen = Set{Vector{Int}}()
    for p0 in starts
        time() >= deadline && break
        p0 in seen && continue
        push!(seen, copy(p0))
        r = decode(p0); nevals += 1
        r[1] || continue
        perm = copy(p0); cost = r[2]
        if cost < bestCost - 1e-9
            bestCost = cost; bestSt = r[3]; bestEn = r[4]
        end
        improved = true
        while improved && time() < deadline
            improved = false
            for a in 1:(N - 1), b in (a + 1):N
                time() >= deadline && break
                perm[a], perm[b] = perm[b], perm[a]
                rr = decode(perm); nevals += 1
                if rr[1] && rr[2] < cost - 1e-9
                    cost = rr[2]; improved = true
                    if cost < bestCost - 1e-9
                        bestCost = cost; bestSt = rr[3]; bestEn = rr[4]
                    end
                else
                    perm[a], perm[b] = perm[b], perm[a]
                end
            end
            for a in 1:N, b in 1:N
                time() >= deadline && break
                a == b && continue
                np = copy(perm)
                x = np[a]
                deleteat!(np, a)
                insert!(np, b, x)
                rr = decode(np); nevals += 1
                if rr[1] && rr[2] < cost - 1e-9
                    cost = rr[2]; improved = true; perm = np
                    if cost < bestCost - 1e-9
                        bestCost = cost; bestSt = rr[3]; bestEn = rr[4]
                    end
                end
            end
        end
    end
    if bestCost < fsobj - 1e-7
        vars = build(bestSt, bestEn)
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("cost" => bestCost, "input_cost" => fsobj, "evals" => nevals, "improved" => true))
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsv, "diagnostics" => Dict{String,Any}("cost" => fsobj, "best_found" => (isfinite(bestCost) ? bestCost : -1.0), "evals" => nevals, "improved" => false))
end
