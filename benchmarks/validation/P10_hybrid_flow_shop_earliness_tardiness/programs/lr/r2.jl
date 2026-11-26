function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
    end
    vnames = String[string(v) for v in lr.original.variable_names]
    nmx = 0; smx = 0; lmx = 0
    for nm in vnames
        if startswith(nm, "delta_")
            pr = split(nm, "_")
            if length(pr) == 4
                a1 = tryparse(Int, pr[2]); a2 = tryparse(Int, pr[3]); a3 = tryparse(Int, pr[4])
                if a1 !== nothing && a2 !== nothing && a3 !== nothing
                    smx = max(smx, a1); nmx = max(nmx, a2); lmx = max(lmx, a3)
                end
            end
        elseif startswith(nm, "c_")
            pr = split(nm, "_")
            if length(pr) == 3
                a1 = tryparse(Int, pr[2]); a2 = tryparse(Int, pr[3])
                if a1 !== nothing && a2 !== nothing
                    nmx = max(nmx, a1); smx = max(smx, a2)
                end
            end
        end
    end
    N = nmx; S = smx; L = lmx
    rhsd = Dict{String,Float64}()
    try
        for rec in lr.original.constraint_data
            rhsd[string(rec.name)] = Float64(rec.rhs)
        end
    catch
    end
    try
        for rec in lr.relaxed_data
            kk = string(rec.name)
            if !haskey(rhsd, kk)
                rhsd[kk] = Float64(rec.rhs)
            end
        end
    catch
    end
    mdl = lr.original.model
    getrhs = function (cn::String)
        if haskey(rhsd, cn)
            return rhsd[cn]
        end
        try
            local cr = constraint_by_name(mdl, cn)
            if cr !== nothing
                return Float64(MOI.constant(constraint_object(cr).set))
            end
        catch
        end
        return NaN
    end
    rawv = get(raw_data, "variables", nothing)
    rawd = rawv isa AbstractDict ? rawv : Dict{String,Any}()
    q = zeros(Int, N, S)
    for i in 1:N, j in 1:S
        r = getrhs("c9_$(i)_$(j)")
        if !isnan(r)
            q[i, j] = max(0, round(Int, r))
        else
            cnt = 0
            for l in 1:L
                w = get(rawd, "delta_$(j)_$(i)_$(l)", 0.0)
                if w isa Number && w > 0.5
                    cnt += 1
                end
            end
            q[i, j] = cnt
        end
    end
    Mc = fill(1, S)
    for j in 1:S
        mn = typemax(Int)
        for l in 1:L
            rr = get(rhsd, "c6_$(j)_$(l)", NaN)
            if !isnan(rr)
                mn = min(mn, floor(Int, rr + 1e-9))
            end
        end
        if mn == typemax(Int)
            rr = getrhs("c6_$(j)_1")
            if !isnan(rr)
                mn = floor(Int, rr + 1e-9)
            end
        end
        if mn != typemax(Int)
            Mc[j] = max(1, min(max(N, 1), mn))
        end
    end
    dd = zeros(Float64, N)
    for i in 1:N
        rr = getrhs("c3_$(i)")
        dd[i] = isnan(rr) ? 0.0 : rr
    end
    al = zeros(Float64, N); be = zeros(Float64, N)
    try
        for (vr, cf) in objective_function(mdl).terms
            vn = name(vr)
            if startswith(vn, "e_")
                kx = tryparse(Int, vn[3:end])
                if kx !== nothing && 1 <= kx <= N
                    al[kx] += Float64(cf)
                end
            elseif startswith(vn, "t_")
                kx = tryparse(Int, vn[3:end])
                if kx !== nothing && 1 <= kx <= N
                    be[kx] += Float64(cf)
                end
            end
        end
    catch
    end
    costf = (ii::Int, tt::Int) -> al[ii] * max(0.0, dd[ii] - tt) + be[ii] * max(0.0, tt - dd[ii])
    decode = function (od::Vector{Vector{Int}})
        local ends = zeros(Int, N, S)
        for jj in 1:(S - 1)
            local occ = zeros(Int, L)
            local cp = Mc[jj]
            for ii in od[jj]
                local rr = jj == 1 ? 1 : ends[ii, jj - 1] + 1
                local qq = q[ii, jj]
                if qq <= 0
                    ends[ii, jj] = rr - 1
                    continue
                end
                local st = rr
                local placed = false
                while st + qq - 1 <= L
                    local blk = 0
                    for ll in st:(st + qq - 1)
                        if occ[ll] >= cp
                            blk = ll
                            break
                        end
                    end
                    if blk == 0
                        placed = true
                        break
                    end
                    st = blk + 1
                end
                if !placed
                    return (false, Inf, ends)
                end
                for ll in st:(st + qq - 1)
                    occ[ll] += 1
                end
                ends[ii, jj] = st + qq - 1
            end
        end
        local cpS = Mc[S]
        local mfree = zeros(Int, cpS)
        local mseq = [Int[] for _ in 1:cpS]
        local rel = ones(Int, N)
        local total = 0.0
        for ii in od[S]
            local rr = S == 1 ? 1 : ends[ii, S - 1] + 1
            rel[ii] = rr
            local qq = q[ii, S]
            if qq <= 0
                local tc = clamp(round(Int, dd[ii]), max(rr - 1, 0), L)
                ends[ii, S] = tc
                total += costf(ii, tc)
                continue
            end
            local bm = 1
            local bs = typemax(Int)
            for m in 1:cpS
                local s0 = max(mfree[m] + 1, rr)
                if s0 < bs
                    bs = s0; bm = m
                end
            end
            push!(mseq[bm], ii)
            mfree[bm] = bs + qq - 1
        end
        for m in 1:cpS
            local seq = mseq[m]
            local K = length(seq)
            if K == 0
                continue
            end
            local F = fill(Inf, K + 1, L + 1)
            for tt in 0:L
                F[1, tt + 1] = 0.0
            end
            local ch = falses(K, L + 1)
            for k in 1:K
                local ii = seq[k]
                local qq = q[ii, S]
                local rr = rel[ii]
                for tt in 0:L
                    local bv = tt > 0 ? F[k + 1, tt] : Inf
                    local tk = false
                    local st = tt - qq + 1
                    if st >= rr && st >= 1
                        local pv = F[k, st]
                        if pv < Inf
                            local nv = pv + costf(ii, tt)
                            if nv < bv - 1e-12
                                bv = nv; tk = true
                            end
                        end
                    end
                    F[k + 1, tt + 1] = bv
                    ch[k, tt + 1] = tk
                end
            end
            if !(F[K + 1, L + 1] < Inf)
                return (false, Inf, ends)
            end
            total += F[K + 1, L + 1]
            local tb = L
            for k in K:-1:1
                while tb >= 0 && !ch[k, tb + 1]
                    tb -= 1
                end
                if tb < 0
                    return (false, Inf, ends)
                end
                ends[seq[k], S] = tb
                tb -= q[seq[k], S]
            end
        end
        return (true, total, ends)
    end
    build = function (ends)
        local vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for ii in 1:N, jj in 1:S
            local ck = "c_$(ii)_$(jj)"
            if haskey(vals, ck)
                vals[ck] = Float64(max(ends[ii, jj], 0))
            end
            for ll in (ends[ii, jj] - q[ii, jj] + 1):ends[ii, jj]
                local dk = "delta_$(jj)_$(ii)_$(ll)"
                if haskey(vals, dk)
                    vals[dk] = 1.0
                end
            end
        end
        for ii in 1:N
            local cS = Float64(max(ends[ii, S], 0))
            local ek = "e_$(ii)"
            local tk = "t_$(ii)"
            if haskey(vals, ek)
                vals[ek] = max(0.0, dd[ii] - cS)
            end
            if haskey(vals, tk)
                vals[tk] = max(0.0, cS - dd[ii])
            end
        end
        return vals
    end
    prio = function (vd)
        local T = fill(NaN, N, S)
        if !(vd isa AbstractDict)
            return T
        end
        for ii in 1:N, jj in 1:S
            local cvx = get(vd, "c_$(ii)_$(jj)", nothing)
            if cvx isa Number && cvx > 1e-9
                T[ii, jj] = Float64(cvx)
            else
                local sw = 0.0
                local sl = 0.0
                for ll in 1:L
                    local w = get(vd, "delta_$(jj)_$(ii)_$(ll)", nothing)
                    if w isa Number && w > 1e-12
                        sw += w; sl += w * ll
                    end
                end
                if sw > 1e-9
                    T[ii, jj] = sl / sw + (q[ii, jj] - 1) / 2
                end
            end
        end
        return T
    end
    mkords = function (T1, T2)
        local od = Vector{Vector{Int}}(undef, S)
        for jj in 1:S
            local ks = Tuple{Float64,Float64,Int}[]
            for ii in 1:N
                local a1 = isnan(T1[ii, jj]) ? 1e9 + ii : Float64(T1[ii, jj])
                local a2 = isnan(T2[ii, jj]) ? 1e9 + ii : Float64(T2[ii, jj])
                push!(ks, (a1, a2, ii))
            end
            sort!(ks)
            od[jj] = [x[3] for x in ks]
        end
        return od
    end
    aggd = Dict{String,Any}()
    apr = get(raw_data, "aggregate_primal", nothing)
    if apr isa AbstractDict
        avr = get(apr, "variables", nothing)
        if avr isa AbstractDict
            aggd = avr
        end
    end
    Tagg = prio(aggd)
    Traw = prio(rawd)
    for i in 1:N, j in 1:S
        if isnan(Tagg[i, j]) && !isnan(Traw[i, j])
            Tagg[i, j] = Traw[i, j]
        end
        if isnan(Traw[i, j]) && !isnan(Tagg[i, j])
            Traw[i, j] = Tagg[i, j]
        end
    end
    Tmix = (Tagg .+ Traw) ./ 2
    cands = Tuple{String,Vector{Vector{Int}}}[]
    push!(cands, ("aggregate", mkords(Tagg, Traw)))
    push!(cands, ("subproblem", mkords(Traw, Tagg)))
    push!(cands, ("mixed", mkords(Tmix, Tagg)))
    bestv = Inf
    bestends = zeros(Int, N, S)
    bestsrc = "none"
    for (lab, od) in cands
        dr = decode(od)
        if dr[1] && dr[2] < bestv - 1e-12
            bestv = dr[2]; bestends = copy(dr[3]); bestsrc = lab
        end
    end
    nit = 0
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector && !isempty(its)
        nI = length(its)
        for idx in nI:-1:max(1, nI - 39)
            if time() - t0 > 0.3 * budget
                break
            end
            itv = its[idx]
            itv isa AbstractDict || continue
            vd = get(itv, "variables", nothing)
            vd isa AbstractDict || continue
            Ti = prio(vd)
            for i in 1:N, j in 1:S
                if isnan(Ti[i, j])
                    Ti[i, j] = Tagg[i, j]
                end
            end
            dr = decode(mkords(Ti, Tagg))
            nit += 1
            if dr[1] && dr[2] < bestv - 1e-12
                bestv = dr[2]; bestends = copy(dr[3]); bestsrc = "iterate_$(idx)"
            end
        end
    end
    usedfb = false
    if !isfinite(bestv)
        usedfb = true
        p1 = mkords(Tagg, Traw)[1]
        fods = Vector{Vector{Vector{Int}}}()
        push!(fods, [copy(p1) for _ in 1:S])
        push!(fods, [collect(1:N) for _ in 1:S])
        tot = [sum(q[i, :]) for i in 1:N]
        lpt = sortperm(tot, rev=true)
        push!(fods, [copy(lpt) for _ in 1:S])
        spt = sortperm(tot)
        push!(fods, [copy(spt) for _ in 1:S])
        for od in fods
            dr2 = decode(od)
            if dr2[1] && dr2[2] < bestv - 1e-12
                bestv = dr2[2]; bestends = copy(dr2[3]); bestsrc = "fallback"
            end
        end
    end
    if !isfinite(bestv)
        rv = Dict{String,Float64}()
        for nm in vnames
            w = get(rawd, nm, 0.0)
            x = w isa Number ? Float64(w) : 0.0
            if startswith(nm, "delta_")
                x = x > 0.5 ? 1.0 : 0.0
            end
            rv[nm] = max(0.0, x)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => rv, "diagnostics" => Dict{String,Any}("source" => "raw_subproblem", "fallback" => true))
    end
    vals = build(bestends)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("source" => bestsrc, "objective" => bestv, "n_iterates_used" => nit, "fallback" => usedfb))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
    end
    deadline = t0 + max(0.0, 0.85 * budget - 0.05)
    vnames = String[string(v) for v in lr.original.variable_names]
    nmx = 0; smx = 0; lmx = 0
    for nm in vnames
        if startswith(nm, "delta_")
            pr = split(nm, "_")
            if length(pr) == 4
                a1 = tryparse(Int, pr[2]); a2 = tryparse(Int, pr[3]); a3 = tryparse(Int, pr[4])
                if a1 !== nothing && a2 !== nothing && a3 !== nothing
                    smx = max(smx, a1); nmx = max(nmx, a2); lmx = max(lmx, a3)
                end
            end
        elseif startswith(nm, "c_")
            pr = split(nm, "_")
            if length(pr) == 3
                a1 = tryparse(Int, pr[2]); a2 = tryparse(Int, pr[3])
                if a1 !== nothing && a2 !== nothing
                    nmx = max(nmx, a1); smx = max(smx, a2)
                end
            end
        end
    end
    N = nmx; S = smx; L = lmx
    fsout = function ()
        local o = Dict{String,Float64}()
        for (kk, ww) in feasible_solution
            o[string(kk)] = ww isa Number ? Float64(ww) : 0.0
        end
        return o
    end
    if N < 1 || S < 1 || L < 1
        return Dict{String,Any}("method" => "agent_generated", "variables" => fsout(), "diagnostics" => Dict{String,Any}("improved" => false))
    end
    rhsd = Dict{String,Float64}()
    try
        for rec in lr.original.constraint_data
            rhsd[string(rec.name)] = Float64(rec.rhs)
        end
    catch
    end
    try
        for rec in lr.relaxed_data
            kk = string(rec.name)
            if !haskey(rhsd, kk)
                rhsd[kk] = Float64(rec.rhs)
            end
        end
    catch
    end
    mdl = lr.original.model
    getrhs = function (cn::String)
        if haskey(rhsd, cn)
            return rhsd[cn]
        end
        try
            local cr = constraint_by_name(mdl, cn)
            if cr !== nothing
                return Float64(MOI.constant(constraint_object(cr).set))
            end
        catch
        end
        return NaN
    end
    fsget = function (nm::String)
        local w = get(feasible_solution, nm, 0.0)
        return w isa Number ? Float64(w) : 0.0
    end
    q = zeros(Int, N, S)
    for i in 1:N, j in 1:S
        r = getrhs("c9_$(i)_$(j)")
        if !isnan(r)
            q[i, j] = max(0, round(Int, r))
        else
            cnt = 0
            for l in 1:L
                if fsget("delta_$(j)_$(i)_$(l)") > 0.5
                    cnt += 1
                end
            end
            q[i, j] = cnt
        end
    end
    Mc = fill(1, S)
    for j in 1:S
        mn = typemax(Int)
        for l in 1:L
            rr = get(rhsd, "c6_$(j)_$(l)", NaN)
            if !isnan(rr)
                mn = min(mn, floor(Int, rr + 1e-9))
            end
        end
        if mn == typemax(Int)
            rr = getrhs("c6_$(j)_1")
            if !isnan(rr)
                mn = floor(Int, rr + 1e-9)
            end
        end
        if mn != typemax(Int)
            Mc[j] = max(1, min(max(N, 1), mn))
        end
    end
    dd = zeros(Float64, N)
    for i in 1:N
        rr = getrhs("c3_$(i)")
        dd[i] = isnan(rr) ? 0.0 : rr
    end
    al = zeros(Float64, N); be = zeros(Float64, N)
    try
        for (vr, cf) in objective_function(mdl).terms
            vn = name(vr)
            if startswith(vn, "e_")
                kx = tryparse(Int, vn[3:end])
                if kx !== nothing && 1 <= kx <= N
                    al[kx] += Float64(cf)
                end
            elseif startswith(vn, "t_")
                kx = tryparse(Int, vn[3:end])
                if kx !== nothing && 1 <= kx <= N
                    be[kx] += Float64(cf)
                end
            end
        end
    catch
    end
    costf = (ii::Int, tt::Int) -> al[ii] * max(0.0, dd[ii] - tt) + be[ii] * max(0.0, tt - dd[ii])
    decode = function (od::Vector{Vector{Int}})
        local ends = zeros(Int, N, S)
        for jj in 1:(S - 1)
            local occ = zeros(Int, L)
            local cp = Mc[jj]
            for ii in od[jj]
                local rr = jj == 1 ? 1 : ends[ii, jj - 1] + 1
                local qq = q[ii, jj]
                if qq <= 0
                    ends[ii, jj] = rr - 1
                    continue
                end
                local st = rr
                local placed = false
                while st + qq - 1 <= L
                    local blk = 0
                    for ll in st:(st + qq - 1)
                        if occ[ll] >= cp
                            blk = ll
                            break
                        end
                    end
                    if blk == 0
                        placed = true
                        break
                    end
                    st = blk + 1
                end
                if !placed
                    return (false, Inf, ends)
                end
                for ll in st:(st + qq - 1)
                    occ[ll] += 1
                end
                ends[ii, jj] = st + qq - 1
            end
        end
        local cpS = Mc[S]
        local mfree = zeros(Int, cpS)
        local mseq = [Int[] for _ in 1:cpS]
        local rel = ones(Int, N)
        local total = 0.0
        for ii in od[S]
            local rr = S == 1 ? 1 : ends[ii, S - 1] + 1
            rel[ii] = rr
            local qq = q[ii, S]
            if qq <= 0
                local tc = clamp(round(Int, dd[ii]), max(rr - 1, 0), L)
                ends[ii, S] = tc
                total += costf(ii, tc)
                continue
            end
            local bm = 1
            local bs = typemax(Int)
            for m in 1:cpS
                local s0 = max(mfree[m] + 1, rr)
                if s0 < bs
                    bs = s0; bm = m
                end
            end
            push!(mseq[bm], ii)
            mfree[bm] = bs + qq - 1
        end
        for m in 1:cpS
            local seq = mseq[m]
            local K = length(seq)
            if K == 0
                continue
            end
            local F = fill(Inf, K + 1, L + 1)
            for tt in 0:L
                F[1, tt + 1] = 0.0
            end
            local ch = falses(K, L + 1)
            for k in 1:K
                local ii = seq[k]
                local qq = q[ii, S]
                local rr = rel[ii]
                for tt in 0:L
                    local bv = tt > 0 ? F[k + 1, tt] : Inf
                    local tk = false
                    local st = tt - qq + 1
                    if st >= rr && st >= 1
                        local pv = F[k, st]
                        if pv < Inf
                            local nv = pv + costf(ii, tt)
                            if nv < bv - 1e-12
                                bv = nv; tk = true
                            end
                        end
                    end
                    F[k + 1, tt + 1] = bv
                    ch[k, tt + 1] = tk
                end
            end
            if !(F[K + 1, L + 1] < Inf)
                return (false, Inf, ends)
            end
            total += F[K + 1, L + 1]
            local tb = L
            for k in K:-1:1
                while tb >= 0 && !ch[k, tb + 1]
                    tb -= 1
                end
                if tb < 0
                    return (false, Inf, ends)
                end
                ends[seq[k], S] = tb
                tb -= q[seq[k], S]
            end
        end
        return (true, total, ends)
    end
    build = function (ends)
        local vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for ii in 1:N, jj in 1:S
            local ck = "c_$(ii)_$(jj)"
            if haskey(vals, ck)
                vals[ck] = Float64(max(ends[ii, jj], 0))
            end
            for ll in (ends[ii, jj] - q[ii, jj] + 1):ends[ii, jj]
                local dk = "delta_$(jj)_$(ii)_$(ll)"
                if haskey(vals, dk)
                    vals[dk] = 1.0
                end
            end
        end
        for ii in 1:N
            local cS = Float64(max(ends[ii, S], 0))
            local ek = "e_$(ii)"
            local tk = "t_$(ii)"
            if haskey(vals, ek)
                vals[ek] = max(0.0, dd[ii] - cS)
            end
            if haskey(vals, tk)
                vals[tk] = max(0.0, cS - dd[ii])
            end
        end
        return vals
    end
    fsobj = Inf
    try
        ofn = objective_function(mdl)
        acc = Float64(ofn.constant)
        for (vr, cf) in ofn.terms
            acc += Float64(cf) * fsget(name(vr))
        end
        fsobj = acc
    catch
        fsobj = sum(al[i] * fsget("e_$(i)") + be[i] * fsget("t_$(i)") for i in 1:N; init=0.0)
    end
    ords0 = Vector{Vector{Int}}(undef, S)
    for j in 1:S
        ks = Tuple{Float64,Int}[]
        for i in 1:N
            push!(ks, (fsget("c_$(i)_$(j)") - q[i, j] + 1, i))
        end
        sort!(ks)
        ords0[j] = [x[2] for x in ks]
    end
    rng = Ref{UInt64}(0x9E3779B97F4A7C15)
    nextr = function (n::Int)
        rng[] = rng[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rng[] >> 33) % UInt64(max(n, 1))) + 1
    end
    descend = function (od::Vector{Vector{Int}}, cv0::Float64)
        local curv = cv0
        local improved = true
        while improved
            improved = false
            for js in S:-1:1
                local o = od[js]
                local n = length(o)
                for a in 1:(n - 1)
                    if time() > deadline
                        return curv
                    end
                    o[a], o[a + 1] = o[a + 1], o[a]
                    local dres = decode(od)
                    if dres[1] && dres[2] < curv - 1e-9
                        curv = dres[2]; improved = true
                    else
                        o[a], o[a + 1] = o[a + 1], o[a]
                    end
                end
                for a in 1:n
                    for b in 1:n
                        if a == b || b == a + 1
                            continue
                        end
                        if time() > deadline
                            return curv
                        end
                        local x = o[a]
                        deleteat!(o, a)
                        insert!(o, b, x)
                        local dres = decode(od)
                        if dres[1] && dres[2] < curv - 1e-9
                            curv = dres[2]; improved = true
                        else
                            deleteat!(o, b)
                            insert!(o, a, x)
                        end
                    end
                end
                for a in 1:(n - 2)
                    for b in (a + 2):n
                        if time() > deadline
                            return curv
                        end
                        o[a], o[b] = o[b], o[a]
                        local dres = decode(od)
                        if dres[1] && dres[2] < curv - 1e-9
                            curv = dres[2]; improved = true
                        else
                            o[a], o[b] = o[b], o[a]
                        end
                    end
                end
            end
        end
        return curv
    end
    r0 = decode(ords0)
    curv0 = r0[1] ? r0[2] : Inf
    bestv = curv0
    bestords = deepcopy(ords0)
    if time() < deadline
        wk0 = deepcopy(ords0)
        cvv0 = descend(wk0, curv0)
        if cvv0 < bestv
            bestv = cvv0; bestords = deepcopy(wk0)
        end
    end
    kicks = 0
    while time() < deadline && N >= 2
        wk = deepcopy(bestords)
        nk = 1 + nextr(3)
        for _ in 1:nk
            js = nextr(2) == 1 ? S : nextr(S)
            n = length(wk[js])
            if n < 2
                continue
            end
            a = nextr(n); b = nextr(n)
            if a == b
                continue
            end
            if nextr(2) == 1
                wk[js][a], wk[js][b] = wk[js][b], wk[js][a]
            else
                x = wk[js][a]
                deleteat!(wk[js], a)
                insert!(wk[js], b, x)
            end
        end
        dr = decode(wk)
        kicks += 1
        if !dr[1]
            continue
        end
        cvv = descend(wk, dr[2])
        if cvv <= bestv + 1e-12
            bestv = min(bestv, cvv); bestords = deepcopy(wk)
        end
    end
    if bestv < fsobj - 1e-7
        dr = decode(bestords)
        if dr[1]
            vals = build(dr[3])
            return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("improved" => true, "start_objective" => fsobj, "objective" => dr[2], "kicks" => kicks))
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsout(), "diagnostics" => Dict{String,Any}("improved" => false, "start_objective" => fsobj, "kicks" => kicks))
end