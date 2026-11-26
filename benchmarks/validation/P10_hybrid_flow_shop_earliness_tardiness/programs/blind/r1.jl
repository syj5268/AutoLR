function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    m = lr.original.model
    vnames = [String(v) for v in lr.original.variable_names]
    NI = 0; NJ = 0; NL = 0
    for s in vnames
        parts = split(s, '_')
        if length(parts) == 4 && parts[1] == "delta"
            j = tryparse(Int, parts[2]); i = tryparse(Int, parts[3]); l = tryparse(Int, parts[4])
            if j !== nothing && i !== nothing && l !== nothing
                NJ = max(NJ, j); NI = max(NI, i); NL = max(NL, l)
            end
        elseif length(parts) == 3 && parts[1] == "c"
            i = tryparse(Int, parts[2]); j = tryparse(Int, parts[3])
            if j !== nothing && i !== nothing
                NJ = max(NJ, j); NI = max(NI, i)
            end
        end
    end
    rhsmap = Dict{String,Float64}()
    for rec in lr.original.constraint_data
        try
            rhsmap[String(rec.name)] = Float64(rec.rhs)
        catch
        end
    end
    if !haskey(rhsmap, "c9_1_1") || !haskey(rhsmap, "c3_1")
        try
            for (F, St) in list_of_constraint_types(m)
                F <: GenericAffExpr || continue
                for cref in all_constraints(m, F, St)
                    nm = name(cref)
                    obj = constraint_object(cref)
                    sset = obj.set
                    r = NaN
                    if sset isa MOI.LessThan
                        r = sset.upper
                    elseif sset isa MOI.GreaterThan
                        r = sset.lower
                    elseif sset isa MOI.EqualTo
                        r = sset.value
                    end
                    if !isnan(r)
                        rhsmap[nm] = Float64(r) - Float64(obj.func.constant)
                    end
                end
            end
        catch
        end
    end
    q = ones(Int, NJ, NI); pp = zeros(Int, NJ, NI); Mc = ones(Int, NJ); dd = zeros(Int, NI)
    for i in 1:NI, j in 1:NJ
        k = "c9_$(i)_$(j)"
        if haskey(rhsmap, k); q[j, i] = max(1, round(Int, abs(rhsmap[k]))); end
        if j < NJ
            k2 = "c8_$(i)_$(j)"
            if haskey(rhsmap, k2); pp[j+1, i] = round(Int, abs(rhsmap[k2])); end
        end
    end
    for j in 1:NJ
        k = "c6_$(j)_1"
        if haskey(rhsmap, k); Mc[j] = max(1, round(Int, abs(rhsmap[k]))); end
    end
    for i in 1:NI
        k = "c3_$(i)"
        if haskey(rhsmap, k); dd[i] = round(Int, abs(rhsmap[k])); end
    end
    al = zeros(NI); be = zeros(NI)
    for (v, coef) in objective_function(m).terms
        parts = split(name(v), '_')
        if length(parts) == 2
            i = tryparse(Int, parts[2])
            if i !== nothing && 1 <= i <= NI
                if parts[1] == "e"; al[i] = Float64(coef); end
                if parts[1] == "t"; be[i] = Float64(coef); end
            end
        end
    end
    function decode!(occ, ends, perm, mode, NJ, NL, q, pp, Mc, dd, al, be)
        local cost, prevEnd, qj, stt, found, bad, lim, curEnd, en, cfin
        fill!(occ, 0); fill!(ends, 0)
        cost = 0.0
        for i in perm
            prevEnd = 0
            for j in 1:NJ
                qj = q[j, i]
                stt = prevEnd + 1
                if j > 1
                    stt = max(stt, prevEnd + pp[j, i] - qj + 1)
                end
                stt = max(stt, 1)
                found = false
                while stt + qj - 1 <= NL
                    bad = 0
                    for l in (stt + qj - 1):-1:stt
                        if occ[j, l] >= Mc[j]; bad = l; break; end
                    end
                    if bad == 0; found = true; break; end
                    stt = bad + 1
                end
                found || return Inf
                ends[i, j] = stt + qj - 1
                prevEnd = ends[i, j]
            end
            if mode >= 1 && ends[i, NJ] < dd[i]
                for j in NJ:-1:1
                    (mode == 2 && j < NJ) && break
                    qj = q[j, i]
                    lim = j == NJ ? min(dd[i], NL) : min(ends[i, j+1] - q[j+1, i], ends[i, j+1] - pp[j+1, i])
                    curEnd = ends[i, j]
                    if lim > curEnd
                        en = lim
                        while en > curEnd
                            bad = 0
                            for l in en:-1:(en - qj + 1)
                                if occ[j, l] >= Mc[j]; bad = l; break; end
                            end
                            if bad == 0; ends[i, j] = en; break; end
                            en = bad - 1
                        end
                    end
                end
            end
            for j in 1:NJ
                for l in (ends[i, j] - q[j, i] + 1):ends[i, j]
                    occ[j, l] += 1
                end
            end
            cfin = ends[i, NJ]
            cost += cfin < dd[i] ? al[i] * (dd[i] - cfin) : be[i] * (cfin - dd[i])
        end
        return cost
    end
    occ = zeros(Int, NJ, max(NL, 1)); ends = zeros(Int, NI, NJ)
    perm = sort(collect(1:NI), by = i -> (dd[i], -be[i], i))
    best = Inf; bestmode = 1; bestperm = copy(perm)
    cands = [perm, collect(1:NI)]
    for pr in cands, md in (1, 2, 0)
        cc = decode!(occ, ends, pr, md, NJ, NL, q, pp, Mc, dd, al, be)
        if cc < best - 1e-12
            best = cc; bestmode = md; bestperm = copy(pr)
        end
    end
    cfinal = decode!(occ, ends, bestperm, bestmode, NJ, NL, q, pp, Mc, dd, al, be)
    vals = Dict{String,Float64}(s => 0.0 for s in vnames)
    for i in 1:NI
        for j in 1:NJ
            en = ends[i, j]
            vals["c_$(i)_$(j)"] = Float64(en)
            for l in max(1, en - q[j, i] + 1):en
                k = "delta_$(j)_$(i)_$(l)"
                if haskey(vals, k); vals[k] = 1.0; end
            end
        end
        cS = ends[i, NJ]
        vals["e_$(i)"] = Float64(max(0, dd[i] - cS))
        vals["t_$(i)"] = Float64(max(0, cS - dd[i]))
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("cost" => isfinite(cfinal) ? cfinal : -1.0, "mode" => bestmode))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t0 + max(0.0, 0.85 * budget - 0.3)
    m = lr.original.model
    vnames = [String(v) for v in lr.original.variable_names]
    NI = 0; NJ = 0; NL = 0
    for s in vnames
        parts = split(s, '_')
        if length(parts) == 4 && parts[1] == "delta"
            j = tryparse(Int, parts[2]); i = tryparse(Int, parts[3]); l = tryparse(Int, parts[4])
            if j !== nothing && i !== nothing && l !== nothing
                NJ = max(NJ, j); NI = max(NI, i); NL = max(NL, l)
            end
        elseif length(parts) == 3 && parts[1] == "c"
            i = tryparse(Int, parts[2]); j = tryparse(Int, parts[3])
            if j !== nothing && i !== nothing
                NJ = max(NJ, j); NI = max(NI, i)
            end
        end
    end
    rhsmap = Dict{String,Float64}()
    for rec in lr.original.constraint_data
        try
            rhsmap[String(rec.name)] = Float64(rec.rhs)
        catch
        end
    end
    if !haskey(rhsmap, "c9_1_1") || !haskey(rhsmap, "c3_1")
        try
            for (F, St) in list_of_constraint_types(m)
                F <: GenericAffExpr || continue
                for cref in all_constraints(m, F, St)
                    nm = name(cref)
                    obj = constraint_object(cref)
                    sset = obj.set
                    r = NaN
                    if sset isa MOI.LessThan
                        r = sset.upper
                    elseif sset isa MOI.GreaterThan
                        r = sset.lower
                    elseif sset isa MOI.EqualTo
                        r = sset.value
                    end
                    if !isnan(r)
                        rhsmap[nm] = Float64(r) - Float64(obj.func.constant)
                    end
                end
            end
        catch
        end
    end
    q = ones(Int, NJ, NI); pp = zeros(Int, NJ, NI); Mc = ones(Int, NJ); dd = zeros(Int, NI)
    for i in 1:NI, j in 1:NJ
        k = "c9_$(i)_$(j)"
        if haskey(rhsmap, k); q[j, i] = max(1, round(Int, abs(rhsmap[k]))); end
        if j < NJ
            k2 = "c8_$(i)_$(j)"
            if haskey(rhsmap, k2); pp[j+1, i] = round(Int, abs(rhsmap[k2])); end
        end
    end
    for j in 1:NJ
        k = "c6_$(j)_1"
        if haskey(rhsmap, k); Mc[j] = max(1, round(Int, abs(rhsmap[k]))); end
    end
    for i in 1:NI
        k = "c3_$(i)"
        if haskey(rhsmap, k); dd[i] = round(Int, abs(rhsmap[k])); end
    end
    al = zeros(NI); be = zeros(NI)
    objf = objective_function(m)
    fobj = 0.0
    for (v, coef) in objf.terms
        nmv = name(v)
        fobj += Float64(coef) * Float64(get(feasible_solution, nmv, 0.0))
        parts = split(nmv, '_')
        if length(parts) == 2
            i = tryparse(Int, parts[2])
            if i !== nothing && 1 <= i <= NI
                if parts[1] == "e"; al[i] = Float64(coef); end
                if parts[1] == "t"; be[i] = Float64(coef); end
            end
        end
    end
    function decode!(occ, ends, perm, mode, NJ, NL, q, pp, Mc, dd, al, be)
        local cost, prevEnd, qj, stt, found, bad, lim, curEnd, en, cfin
        fill!(occ, 0); fill!(ends, 0)
        cost = 0.0
        for i in perm
            prevEnd = 0
            for j in 1:NJ
                qj = q[j, i]
                stt = prevEnd + 1
                if j > 1
                    stt = max(stt, prevEnd + pp[j, i] - qj + 1)
                end
                stt = max(stt, 1)
                found = false
                while stt + qj - 1 <= NL
                    bad = 0
                    for l in (stt + qj - 1):-1:stt
                        if occ[j, l] >= Mc[j]; bad = l; break; end
                    end
                    if bad == 0; found = true; break; end
                    stt = bad + 1
                end
                found || return Inf
                ends[i, j] = stt + qj - 1
                prevEnd = ends[i, j]
            end
            if mode >= 1 && ends[i, NJ] < dd[i]
                for j in NJ:-1:1
                    (mode == 2 && j < NJ) && break
                    qj = q[j, i]
                    lim = j == NJ ? min(dd[i], NL) : min(ends[i, j+1] - q[j+1, i], ends[i, j+1] - pp[j+1, i])
                    curEnd = ends[i, j]
                    if lim > curEnd
                        en = lim
                        while en > curEnd
                            bad = 0
                            for l in en:-1:(en - qj + 1)
                                if occ[j, l] >= Mc[j]; bad = l; break; end
                            end
                            if bad == 0; ends[i, j] = en; break; end
                            en = bad - 1
                        end
                    end
                end
            end
            for j in 1:NJ
                for l in (ends[i, j] - q[j, i] + 1):ends[i, j]
                    occ[j, l] += 1
                end
            end
            cfin = ends[i, NJ]
            cost += cfin < dd[i] ? al[i] * (dd[i] - cfin) : be[i] * (cfin - dd[i])
        end
        return cost
    end
    occ = zeros(Int, NJ, max(NL, 1)); ends = zeros(Int, NI, NJ)
    modes = (1, 2, 0)
    edd = sort(collect(1:NI), by = i -> (dd[i], -be[i], i))
    fperm = sort(collect(1:NI), by = i -> (Float64(get(feasible_solution, "c_$(i)_1", 0.0)), Float64(get(feasible_solution, "c_$(i)_$(NJ)", 0.0)), i))
    bestcost = Inf; bestmode = 1; bestperm = copy(edd)
    for pr in (fperm, edd), md in modes
        cc = decode!(occ, ends, pr, md, NJ, NL, q, pp, Mc, dd, al, be)
        if cc < bestcost - 1e-12
            bestcost = cc; bestmode = md; bestperm = copy(pr)
        end
    end
    iters = 0; restarts = 0
    if NI >= 2 && isfinite(bestcost)
        curp = copy(bestperm); curmode = bestmode; curcost = bestcost
        rstate = UInt64(88172645463325252)
        while time() < deadline
            improved = true
            while improved && time() < deadline
                improved = false
                for a in 1:NI, b in 1:NI
                    a == b && continue
                    if time() >= deadline; break; end
                    cand = copy(curp); x = cand[a]; deleteat!(cand, a); insert!(cand, b, x)
                    for md in modes
                        iters += 1
                        cc = decode!(occ, ends, cand, md, NJ, NL, q, pp, Mc, dd, al, be)
                        if cc < curcost - 1e-9
                            curp = cand; curmode = md; curcost = cc; improved = true
                            break
                        end
                    end
                    improved && break
                end
                if !improved
                    for a in 1:NI-1, b in a+1:NI
                        if time() >= deadline; break; end
                        cand = copy(curp); cand[a], cand[b] = cand[b], cand[a]
                        for md in modes
                            iters += 1
                            cc = decode!(occ, ends, cand, md, NJ, NL, q, pp, Mc, dd, al, be)
                            if cc < curcost - 1e-9
                                curp = cand; curmode = md; curcost = cc; improved = true
                                break
                            end
                        end
                        improved && break
                    end
                end
            end
            if curcost < bestcost - 1e-9
                bestcost = curcost; bestperm = copy(curp); bestmode = curmode
            end
            time() >= deadline && break
            restarts += 1
            curp = copy(bestperm); curmode = bestmode
            kk = 2 + (restarts % 3)
            for _ in 1:kk
                rstate = rstate * 0x5851f42d4c957f2d + 0x14057b7ef767814f
                a = Int((rstate >> 33) % UInt64(NI)) + 1
                rstate = rstate * 0x5851f42d4c957f2d + 0x14057b7ef767814f
                b = Int((rstate >> 33) % UInt64(NI)) + 1
                curp[a], curp[b] = curp[b], curp[a]
            end
            curcost = decode!(occ, ends, curp, curmode, NJ, NL, q, pp, Mc, dd, al, be)
            if !isfinite(curcost)
                curp = copy(bestperm); curcost = bestcost
            end
        end
    end
    if isfinite(bestcost) && bestcost < fobj - 1e-7
        cfinal = decode!(occ, ends, bestperm, bestmode, NJ, NL, q, pp, Mc, dd, al, be)
        if isfinite(cfinal)
            vals = Dict{String,Float64}(s => 0.0 for s in vnames)
            for i in 1:NI
                for j in 1:NJ
                    en = ends[i, j]
                    vals["c_$(i)_$(j)"] = Float64(en)
                    for l in max(1, en - q[j, i] + 1):en
                        kd = "delta_$(j)_$(i)_$(l)"
                        if haskey(vals, kd); vals[kd] = 1.0; end
                    end
                end
                cS = ends[i, NJ]
                vals["e_$(i)"] = Float64(max(0, dd[i] - cS))
                vals["t_$(i)"] = Float64(max(0, cS - dd[i]))
            end
            return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("cost" => cfinal, "start_cost" => fobj, "iters" => iters, "restarts" => restarts, "mode" => bestmode))
        end
    end
    fs = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution)
    return Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("cost" => fobj, "iters" => iters, "restarts" => restarts, "improved" => false))
end