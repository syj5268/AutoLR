function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    model = lr.original.model
    allv = all_variables(model)
    nv = length(allv)
    vpos = Dict{VariableRef,Int}()
    for k in 1:nv
        vpos[allv[k]] = k
    end
    vname = String[name(v) for v in allv]
    ocost = zeros(Float64, nv)
    ofun = objective_function(model)
    if ofun isa AffExpr
        for (v, c) in ofun.terms
            ocost[vpos[v]] += c
        end
    end
    vkind = zeros(Int, nv); va = zeros(Int, nv); vb = zeros(Int, nv); vc = zeros(Int, nv)
    for k in 1:nv
        parts = split(vname[k], '_')
        if length(parts) == 3 && parts[1] == "y"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3])
            if a1 !== nothing && a2 !== nothing
                vkind[k] = 1; va[k] = a1; vb[k] = a2
            end
        elseif length(parts) == 4 && parts[1] == "z"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3]); a3 = tryparse(Int, parts[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing
                vkind[k] = 2; va[k] = a1; vb[k] = a2; vc[k] = a3
            end
        elseif length(parts) == 2 && parts[1] == "s"
            a1 = tryparse(Int, parts[2])
            if a1 !== nothing
                vkind[k] = 3; va[k] = a1
            end
        end
    end
    siteids = sort(unique(Int[va[k] for k in 1:nv if vkind[k] == 1 || vkind[k] == 3]))
    S = length(siteids)
    sidx = Dict{Int,Int}()
    for i in 1:S
        sidx[siteids[i]] = i
    end
    tmp = [Tuple{Int,Float64,Int}[] for _ in 1:S]
    svar = zeros(Int, S)
    for k in 1:nv
        if vkind[k] == 1
            push!(tmp[sidx[va[k]]], (vb[k], ocost[k], k))
        elseif vkind[k] == 3
            svar[sidx[va[k]]] = k
        end
    end
    lsig = [Int[] for _ in 1:S]; lcost = [Float64[] for _ in 1:S]; lvar = [Int[] for _ in 1:S]
    labmap = [Dict{Int,Int}() for _ in 1:S]
    for i in 1:S
        sort!(tmp[i])
        for (g, c, k) in tmp[i]
            if !haskey(labmap[i], g)
                push!(lsig[i], g); push!(lcost[i], c); push!(lvar[i], k)
                labmap[i][g] = length(lsig[i])
            end
        end
    end
    nl = [length(lsig[i]) for i in 1:S]
    pairids = sort(unique(Int[va[k] for k in 1:nv if vkind[k] == 2]))
    P = length(pairids)
    pidx = Dict{Int,Int}()
    for p in 1:P
        pidx[pairids[p]] = p
    end
    pL = zeros(Int, P); pR = zeros(Int, P)
    for (F, Sset) in list_of_constraint_types(model)
        F == AffExpr || continue
        for cref in all_constraints(model, F, Sset)
            f = constraint_object(cref).func
            sk = 0; cs = 0.0; ns = 0; zp = 0; bad = false
            for (v, c) in f.terms
                k = vpos[v]
                if vkind[k] == 3
                    ns += 1; sk = k; cs = c
                elseif vkind[k] == 2
                    if zp == 0
                        zp = va[k]
                    elseif zp != va[k]
                        bad = true
                    end
                else
                    bad = true
                end
            end
            (bad || ns != 1 || cs == 0.0) && continue
            nm = name(cref)
            side = 0; pid = zp
            if startswith(nm, "c4_") || startswith(nm, "c5_")
                q = tryparse(Int, nm[4:end])
                if q !== nothing
                    pid = q; side = startswith(nm, "c4_") ? 1 : 2
                end
            end
            p = get(pidx, pid, 0)
            p == 0 && continue
            if side == 0
                mL = true; mR = true
                for (v, c) in f.terms
                    k = vpos[v]
                    if vkind[k] == 2
                        cc = -c / cs
                        if abs(cc - vb[k]) > 1e-6; mL = false; end
                        if abs(cc - vc[k]) > 1e-6; mR = false; end
                    end
                end
                if mL && !mR
                    side = 1
                elseif mR && !mL
                    side = 2
                else
                    side = pL[p] == 0 ? 1 : 2
                end
            end
            stt = sidx[va[sk]]
            if side == 1
                pL[p] = stt
            else
                pR[p] = stt
            end
        end
    end
    totabs = 0.0
    for k in 1:nv
        totabs += abs(ocost[k])
    end
    BIG = 10.0 * (totabs + 1.0)
    ea = Int[]; eb = Int[]; Cm = Matrix{Float64}[]; Zm = Matrix{Int}[]
    epair = zeros(Int, P)
    for p in 1:P
        a = pL[p]; b = pR[p]
        if a > 0 && b > 0 && a != b
            push!(ea, a); push!(eb, b)
            push!(Cm, fill(BIG, nl[a], nl[b])); push!(Zm, zeros(Int, nl[a], nl[b]))
            epair[p] = length(ea)
        end
    end
    E = length(ea)
    for k in 1:nv
        vkind[k] == 2 || continue
        p = pidx[va[k]]; e = epair[p]
        e == 0 && continue
        la = get(labmap[ea[e]], vb[k], 0); lb = get(labmap[eb[e]], vc[k], 0)
        (la == 0 || lb == 0) && continue
        if Zm[e][la, lb] == 0 || ocost[k] < Cm[e][la, lb]
            Zm[e][la, lb] = k; Cm[e][la, lb] = ocost[k]
        end
    end
    adj = [Tuple{Int,Bool}[] for _ in 1:S]
    for e in 1:E
        push!(adj[ea[e]], (e, true)); push!(adj[eb[e]], (e, false))
    end
    mAB = [zeros(Float64, nl[eb[e]]) for e in 1:E]
    mBA = [zeros(Float64, nl[ea[e]]) for e in 1:E]

    function trws_sweep!(ord::Vector{Int}, damp::Float64)
        pos = zeros(Int, S)
        for t in 1:S
            pos[ord[t]] = t
        end
        maxch = 0.0
        for dir in 1:2
            for tt in 1:S
                t = dir == 1 ? tt : S - tt + 1
                i = ord[t]
                (isempty(adj[i]) || nl[i] == 0) && continue
                bl = copy(lcost[i])
                nf = 0; nbk = 0
                for (e, isA) in adj[i]
                    j = isA ? eb[e] : ea[e]
                    if pos[j] > pos[i]
                        nf += 1
                    else
                        nbk += 1
                    end
                    bl .+= (isA ? mBA[e] : mAB[e])
                end
                g = 1.0 / max(nf, nbk, 1)
                ni = nl[i]
                for (e, isA) in adj[i]
                    j = isA ? eb[e] : ea[e]
                    fwd = pos[j] > pos[i]
                    if (dir == 1 && !fwd) || (dir == 2 && fwd)
                        continue
                    end
                    min_in = isA ? mBA[e] : mAB[e]
                    outm = isA ? mAB[e] : mBA[e]
                    C = Cm[e]
                    h = Vector{Float64}(undef, ni)
                    for xi in 1:ni
                        h[xi] = bl[xi] >= 0.5 * BIG ? BIG : g * bl[xi] - min_in[xi]
                    end
                    nj = nl[j]
                    newm = Vector{Float64}(undef, nj)
                    for xj in 1:nj
                        best = Inf
                        if isA
                            for xi in 1:ni
                                v = h[xi] + C[xi, xj]
                                if v < best; best = v; end
                            end
                        else
                            for xi in 1:ni
                                v = h[xi] + C[xj, xi]
                                if v < best; best = v; end
                            end
                        end
                        newm[xj] = best
                    end
                    nj == 0 && continue
                    mn = minimum(newm)
                    for xj in 1:nj
                        v = min(newm[xj] - mn, BIG)
                        nvv = damp * v + (1.0 - damp) * outm[xj]
                        if v < 0.5 * BIG && outm[xj] < 0.5 * BIG
                            ch = abs(nvv - outm[xj])
                            if ch > maxch; maxch = ch; end
                        end
                        outm[xj] = nvv
                    end
                end
            end
        end
        return maxch
    end

    function beliefs()
        res = Vector{Vector{Float64}}(undef, S)
        for i in 1:S
            v = copy(lcost[i])
            for (e, isA) in adj[i]
                v .+= (isA ? mBA[e] : mAB[e])
            end
            res[i] = v
        end
        return res
    end

    function decode(ord::Vector{Int})
        xs = zeros(Int, S)
        for t in 1:S
            i = ord[t]
            nl[i] == 0 && continue
            sc = copy(lcost[i])
            for (e, isA) in adj[i]
                j = isA ? eb[e] : ea[e]
                if xs[j] > 0
                    for l in 1:nl[i]
                        sc[l] += isA ? Cm[e][l, xs[j]] : Cm[e][xs[j], l]
                    end
                else
                    sc .+= (isA ? mBA[e] : mAB[e])
                end
            end
            xs[i] = argmin(sc)
        end
        return xs
    end

    function feasible(xs::Vector{Int})
        length(xs) == S || return false
        for i in 1:S
            (nl[i] > 0 && xs[i] == 0) && return false
        end
        for e in 1:E
            (xs[ea[e]] == 0 || xs[eb[e]] == 0) && return false
            Zm[e][xs[ea[e]], xs[eb[e]]] == 0 && return false
        end
        return true
    end

    function ac_prune!(dom::Vector{Vector{Bool}})
        changed = true
        while changed
            changed = false
            for e in 1:E
                a = ea[e]; b = eb[e]; Z = Zm[e]
                for la in 1:nl[a]
                    dom[a][la] || continue
                    sup = false
                    for lb in 1:nl[b]
                        if dom[b][lb] && Z[la, lb] > 0
                            sup = true; break
                        end
                    end
                    if !sup
                        dom[a][la] = false; changed = true
                    end
                end
                for lb in 1:nl[b]
                    dom[b][lb] || continue
                    sup = false
                    for la in 1:nl[a]
                        if dom[a][la] && Z[la, lb] > 0
                            sup = true; break
                        end
                    end
                    if !sup
                        dom[b][lb] = false; changed = true
                    end
                end
            end
            for i in 1:S
                (nl[i] > 0 && !any(dom[i])) && return false
            end
        end
        return true
    end

    function repair(x0::Vector{Int}, bel::Vector{Vector{Float64}}, dl::Float64, nodelimit::Int)
        dom = [fill(true, nl[i]) for i in 1:S]
        ac_prune!(dom) || return nothing
        asg = fill(false, S); xs = zeros(Int, S)
        nodes = Ref(0); abort = Ref(false)
        function rec(depth::Int)::Bool
            depth > S && return true
            bi = 0; bsz = typemax(Int)
            for i in 1:S
                asg[i] && continue
                sz = count(dom[i])
                if sz < bsz || (sz == bsz && length(adj[i]) > length(adj[bi]))
                    bi = i; bsz = sz
                end
            end
            i = bi
            cands = Int[]; sc = Float64[]
            for l in 1:nl[i]
                dom[i][l] || continue
                v = bel[i][l]
                for (e, isA) in adj[i]
                    j = isA ? eb[e] : ea[e]
                    if asg[j]
                        v += isA ? Cm[e][l, xs[j]] : Cm[e][xs[j], l]
                    end
                end
                if l == x0[i]; v = -Inf; end
                push!(cands, l); push!(sc, v)
            end
            for l in cands[sortperm(sc)]
                nodes[] += 1
                if nodes[] > nodelimit || ((nodes[] & 127) == 0 && time() > dl)
                    abort[] = true
                    return false
                end
                removed = Tuple{Int,Int}[]; ok = true
                for (e, isA) in adj[i]
                    j = isA ? eb[e] : ea[e]
                    asg[j] && continue
                    left = false
                    for lj in 1:nl[j]
                        dom[j][lj] || continue
                        zz = isA ? Zm[e][l, lj] : Zm[e][lj, l]
                        if zz == 0
                            dom[j][lj] = false; push!(removed, (j, lj))
                        else
                            left = true
                        end
                    end
                    if !left
                        ok = false; break
                    end
                end
                if ok
                    asg[i] = true; xs[i] = l
                    rec(depth + 1) && return true
                    asg[i] = false; xs[i] = 0
                end
                for (j, lj) in removed
                    dom[j][lj] = true
                end
                abort[] && return false
            end
            return false
        end
        return rec(1) ? xs : nothing
    end

    function build_out(xs::Vector{Int})
        vals = zeros(Float64, nv)
        for k in 1:nv
            if vkind[k] == 0
                v = allv[k]
                val = 0.0
                if has_lower_bound(v) && lower_bound(v) > 0.0
                    val = lower_bound(v)
                end
                if has_upper_bound(v) && upper_bound(v) < val
                    val = upper_bound(v)
                end
                if is_integer(v) || is_binary(v)
                    val = ceil(val)
                end
                vals[k] = val
            end
        end
        for i in 1:S
            if xs[i] > 0
                vals[lvar[i][xs[i]]] = 1.0
                if svar[i] > 0
                    vals[svar[i]] = Float64(lsig[i][xs[i]])
                end
            end
        end
        for e in 1:E
            a = ea[e]; b = eb[e]
            if xs[a] > 0 && xs[b] > 0 && Zm[e][xs[a], xs[b]] > 0
                vals[Zm[e][xs[a], xs[b]]] = 1.0
            end
        end
        od = Dict{String,Float64}()
        for k in 1:nv
            od[vname[k]] = vals[k]
        end
        return vals, od
    end

    ord0 = sortperm([-length(adj[i]) for i in 1:S])
    nsw = 0
    while nsw < 500 && time() < t0 + 0.2 * budget
        nsw += 1
        trws_sweep!(ord0, 0.8) < 1e-7 && break
    end
    B0 = beliefs()
    xdec = decode(ord0)
    stat = "decoded"
    if !feasible(xdec)
        xrep = repair(xdec, B0, t0 + 0.5 * budget, 200000)
        if xrep === nothing
            xrep = repair(xdec, B0, t0 + 0.9 * budget, typemax(Int))
        end
        if xrep === nothing
            stat = "repair_failed"
        else
            xdec = xrep
            stat = "repaired"
        end
    end
    valsr, outd = build_out(xdec)
    return Dict{String,Any}("method" => "agent_generated", "variables" => outd, "diagnostics" => Dict{String,Any}("sweeps" => nsw, "status" => stat, "sites" => S, "edges" => E))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t0 + 0.85 * budget
    model = lr.original.model
    allv = all_variables(model)
    nv = length(allv)
    vpos = Dict{VariableRef,Int}()
    for k in 1:nv
        vpos[allv[k]] = k
    end
    vname = String[name(v) for v in allv]
    ocost = zeros(Float64, nv)
    ofun = objective_function(model)
    if ofun isa AffExpr
        for (v, c) in ofun.terms
            ocost[vpos[v]] += c
        end
    end
    vkind = zeros(Int, nv); va = zeros(Int, nv); vb = zeros(Int, nv); vc = zeros(Int, nv)
    for k in 1:nv
        parts = split(vname[k], '_')
        if length(parts) == 3 && parts[1] == "y"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3])
            if a1 !== nothing && a2 !== nothing
                vkind[k] = 1; va[k] = a1; vb[k] = a2
            end
        elseif length(parts) == 4 && parts[1] == "z"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3]); a3 = tryparse(Int, parts[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing
                vkind[k] = 2; va[k] = a1; vb[k] = a2; vc[k] = a3
            end
        elseif length(parts) == 2 && parts[1] == "s"
            a1 = tryparse(Int, parts[2])
            if a1 !== nothing
                vkind[k] = 3; va[k] = a1
            end
        end
    end
    siteids = sort(unique(Int[va[k] for k in 1:nv if vkind[k] == 1 || vkind[k] == 3]))
    S = length(siteids)
    sidx = Dict{Int,Int}()
    for i in 1:S
        sidx[siteids[i]] = i
    end
    tmp = [Tuple{Int,Float64,Int}[] for _ in 1:S]
    svar = zeros(Int, S)
    for k in 1:nv
        if vkind[k] == 1
            push!(tmp[sidx[va[k]]], (vb[k], ocost[k], k))
        elseif vkind[k] == 3
            svar[sidx[va[k]]] = k
        end
    end
    lsig = [Int[] for _ in 1:S]; lcost = [Float64[] for _ in 1:S]; lvar = [Int[] for _ in 1:S]
    labmap = [Dict{Int,Int}() for _ in 1:S]
    for i in 1:S
        sort!(tmp[i])
        for (g, c, k) in tmp[i]
            if !haskey(labmap[i], g)
                push!(lsig[i], g); push!(lcost[i], c); push!(lvar[i], k)
                labmap[i][g] = length(lsig[i])
            end
        end
    end
    nl = [length(lsig[i]) for i in 1:S]
    pairids = sort(unique(Int[va[k] for k in 1:nv if vkind[k] == 2]))
    P = length(pairids)
    pidx = Dict{Int,Int}()
    for p in 1:P
        pidx[pairids[p]] = p
    end
    pL = zeros(Int, P); pR = zeros(Int, P)
    for (F, Sset) in list_of_constraint_types(model)
        F == AffExpr || continue
        for cref in all_constraints(model, F, Sset)
            f = constraint_object(cref).func
            sk = 0; cs = 0.0; ns = 0; zp = 0; bad = false
            for (v, c) in f.terms
                k = vpos[v]
                if vkind[k] == 3
                    ns += 1; sk = k; cs = c
                elseif vkind[k] == 2
                    if zp == 0
                        zp = va[k]
                    elseif zp != va[k]
                        bad = true
                    end
                else
                    bad = true
                end
            end
            (bad || ns != 1 || cs == 0.0) && continue
            nm = name(cref)
            side = 0; pid = zp
            if startswith(nm, "c4_") || startswith(nm, "c5_")
                q = tryparse(Int, nm[4:end])
                if q !== nothing
                    pid = q; side = startswith(nm, "c4_") ? 1 : 2
                end
            end
            p = get(pidx, pid, 0)
            p == 0 && continue
            if side == 0
                mL = true; mR = true
                for (v, c) in f.terms
                    k = vpos[v]
                    if vkind[k] == 2
                        cc = -c / cs
                        if abs(cc - vb[k]) > 1e-6; mL = false; end
                        if abs(cc - vc[k]) > 1e-6; mR = false; end
                    end
                end
                if mL && !mR
                    side = 1
                elseif mR && !mL
                    side = 2
                else
                    side = pL[p] == 0 ? 1 : 2
                end
            end
            stt = sidx[va[sk]]
            if side == 1
                pL[p] = stt
            else
                pR[p] = stt
            end
        end
    end
    totabs = 0.0
    for k in 1:nv
        totabs += abs(ocost[k])
    end
    BIG = 10.0 * (totabs + 1.0)
    ea = Int[]; eb = Int[]; Cm = Matrix{Float64}[]; Zm = Matrix{Int}[]
    epair = zeros(Int, P)
    for p in 1:P
        a = pL[p]; b = pR[p]
        if a > 0 && b > 0 && a != b
            push!(ea, a); push!(eb, b)
            push!(Cm, fill(BIG, nl[a], nl[b])); push!(Zm, zeros(Int, nl[a], nl[b]))
            epair[p] = length(ea)
        end
    end
    E = length(ea)
    for k in 1:nv
        vkind[k] == 2 || continue
        p = pidx[va[k]]; e = epair[p]
        e == 0 && continue
        la = get(labmap[ea[e]], vb[k], 0); lb = get(labmap[eb[e]], vc[k], 0)
        (la == 0 || lb == 0) && continue
        if Zm[e][la, lb] == 0 || ocost[k] < Cm[e][la, lb]
            Zm[e][la, lb] = k; Cm[e][la, lb] = ocost[k]
        end
    end
    adj = [Tuple{Int,Bool}[] for _ in 1:S]
    for e in 1:E
        push!(adj[ea[e]], (e, true)); push!(adj[eb[e]], (e, false))
    end
    mAB = [zeros(Float64, nl[eb[e]]) for e in 1:E]
    mBA = [zeros(Float64, nl[ea[e]]) for e in 1:E]

    function trws_sweep!(ord::Vector{Int}, damp::Float64)
        pos = zeros(Int, S)
        for t in 1:S
            pos[ord[t]] = t
        end
        maxch = 0.0
        for dir in 1:2
            for tt in 1:S
                t = dir == 1 ? tt : S - tt + 1
                i = ord[t]
                (isempty(adj[i]) || nl[i] == 0) && continue
                bl = copy(lcost[i])
                nf = 0; nbk = 0
                for (e, isA) in adj[i]
                    j = isA ? eb[e] : ea[e]
                    if pos[j] > pos[i]
                        nf += 1
                    else
                        nbk += 1
                    end
                    bl .+= (isA ? mBA[e] : mAB[e])
                end
                g = 1.0 / max(nf, nbk, 1)
                ni = nl[i]
                for (e, isA) in adj[i]
                    j = isA ? eb[e] : ea[e]
                    fwd = pos[j] > pos[i]
                    if (dir == 1 && !fwd) || (dir == 2 && fwd)
                        continue
                    end
                    min_in = isA ? mBA[e] : mAB[e]
                    outm = isA ? mAB[e] : mBA[e]
                    C = Cm[e]
                    h = Vector{Float64}(undef, ni)
                    for xi in 1:ni
                        h[xi] = bl[xi] >= 0.5 * BIG ? BIG : g * bl[xi] - min_in[xi]
                    end
                    nj = nl[j]
                    newm = Vector{Float64}(undef, nj)
                    for xj in 1:nj
                        best = Inf
                        if isA
                            for xi in 1:ni
                                v = h[xi] + C[xi, xj]
                                if v < best; best = v; end
                            end
                        else
                            for xi in 1:ni
                                v = h[xi] + C[xj, xi]
                                if v < best; best = v; end
                            end
                        end
                        newm[xj] = best
                    end
                    nj == 0 && continue
                    mn = minimum(newm)
                    for xj in 1:nj
                        v = min(newm[xj] - mn, BIG)
                        nvv = damp * v + (1.0 - damp) * outm[xj]
                        if v < 0.5 * BIG && outm[xj] < 0.5 * BIG
                            ch = abs(nvv - outm[xj])
                            if ch > maxch; maxch = ch; end
                        end
                        outm[xj] = nvv
                    end
                end
            end
        end
        return maxch
    end

    function beliefs()
        res = Vector{Vector{Float64}}(undef, S)
        for i in 1:S
            v = copy(lcost[i])
            for (e, isA) in adj[i]
                v .+= (isA ? mBA[e] : mAB[e])
            end
            res[i] = v
        end
        return res
    end

    function decode(ord::Vector{Int})
        xs = zeros(Int, S)
        for t in 1:S
            i = ord[t]
            nl[i] == 0 && continue
            sc = copy(lcost[i])
            for (e, isA) in adj[i]
                j = isA ? eb[e] : ea[e]
                if xs[j] > 0
                    for l in 1:nl[i]
                        sc[l] += isA ? Cm[e][l, xs[j]] : Cm[e][xs[j], l]
                    end
                else
                    sc .+= (isA ? mBA[e] : mAB[e])
                end
            end
            xs[i] = argmin(sc)
        end
        return xs
    end

    function feasible(xs::Vector{Int})
        length(xs) == S || return false
        for i in 1:S
            (nl[i] > 0 && xs[i] == 0) && return false
        end
        for e in 1:E
            (xs[ea[e]] == 0 || xs[eb[e]] == 0) && return false
            Zm[e][xs[ea[e]], xs[eb[e]]] == 0 && return false
        end
        return true
    end

    function energy(xs::Vector{Int})
        s = 0.0
        for i in 1:S
            if xs[i] > 0
                s += lcost[i][xs[i]]
            end
        end
        for e in 1:E
            s += Cm[e][xs[ea[e]], xs[eb[e]]]
        end
        return s
    end

    function ac_prune!(dom::Vector{Vector{Bool}})
        changed = true
        while changed
            changed = false
            for e in 1:E
                a = ea[e]; b = eb[e]; Z = Zm[e]
                for la in 1:nl[a]
                    dom[a][la] || continue
                    sup = false
                    for lb in 1:nl[b]
                        if dom[b][lb] && Z[la, lb] > 0
                            sup = true; break
                        end
                    end
                    if !sup
                        dom[a][la] = false; changed = true
                    end
                end
                for lb in 1:nl[b]
                    dom[b][lb] || continue
                    sup = false
                    for la in 1:nl[a]
                        if dom[a][la] && Z[la, lb] > 0
                            sup = true; break
                        end
                    end
                    if !sup
                        dom[b][lb] = false; changed = true
                    end
                end
            end
            for i in 1:S
                (nl[i] > 0 && !any(dom[i])) && return false
            end
        end
        return true
    end

    function repair(x0::Vector{Int}, bel::Vector{Vector{Float64}}, dl::Float64, nodelimit::Int)
        dom = [fill(true, nl[i]) for i in 1:S]
        ac_prune!(dom) || return nothing
        asg = fill(false, S); xs = zeros(Int, S)
        nodes = Ref(0); abort = Ref(false)
        function rec(depth::Int)::Bool
            depth > S && return true
            bi = 0; bsz = typemax(Int)
            for i in 1:S
                asg[i] && continue
                sz = count(dom[i])
                if sz < bsz || (sz == bsz && length(adj[i]) > length(adj[bi]))
                    bi = i; bsz = sz
                end
            end
            i = bi
            cands = Int[]; sc = Float64[]
            for l in 1:nl[i]
                dom[i][l] || continue
                v = bel[i][l]
                for (e, isA) in adj[i]
                    j = isA ? eb[e] : ea[e]
                    if asg[j]
                        v += isA ? Cm[e][l, xs[j]] : Cm[e][xs[j], l]
                    end
                end
                if l == x0[i]; v = -Inf; end
                push!(cands, l); push!(sc, v)
            end
            for l in cands[sortperm(sc)]
                nodes[] += 1
                if nodes[] > nodelimit || ((nodes[] & 127) == 0 && time() > dl)
                    abort[] = true
                    return false
                end
                removed = Tuple{Int,Int}[]; ok = true
                for (e, isA) in adj[i]
                    j = isA ? eb[e] : ea[e]
                    asg[j] && continue
                    left = false
                    for lj in 1:nl[j]
                        dom[j][lj] || continue
                        zz = isA ? Zm[e][l, lj] : Zm[e][lj, l]
                        if zz == 0
                            dom[j][lj] = false; push!(removed, (j, lj))
                        else
                            left = true
                        end
                    end
                    if !left
                        ok = false; break
                    end
                end
                if ok
                    asg[i] = true; xs[i] = l
                    rec(depth + 1) && return true
                    asg[i] = false; xs[i] = 0
                end
                for (j, lj) in removed
                    dom[j][lj] = true
                end
                abort[] && return false
            end
            return false
        end
        return rec(1) ? xs : nothing
    end

    function edge_sum(a::Int, b::Int, xs::Vector{Int})
        s = 0.0
        for (e, isA) in adj[a]
            z = Zm[e][xs[ea[e]], xs[eb[e]]]
            z == 0 && return Inf
            s += Cm[e][xs[ea[e]], xs[eb[e]]]
        end
        if b > 0
            for (e, isA) in adj[b]
                o = isA ? eb[e] : ea[e]
                o == a && continue
                z = Zm[e][xs[ea[e]], xs[eb[e]]]
                z == 0 && return Inf
                s += Cm[e][xs[ea[e]], xs[eb[e]]]
            end
        end
        return s
    end

    function local_search!(xs::Vector{Int}, rank::Vector{Vector{Int}}, dl::Float64)
        S == 0 && return nothing
        kmax = maximum(nl)
        k = min(kmax, 4)
        while time() < dl
            improved = false
            for i in 1:S
                nl[i] <= 1 && continue
                xi = xs[i]
                old = edge_sum(i, 0, xs)
                bestd = -1e-9; bl = 0
                for t in 1:min(k, nl[i])
                    l = rank[i][t]
                    l == xi && continue
                    xs[i] = l
                    nw = edge_sum(i, 0, xs)
                    xs[i] = xi
                    nw == Inf && continue
                    d = lcost[i][l] - lcost[i][xi] + nw - old
                    if d < bestd
                        bestd = d; bl = l
                    end
                end
                if bl > 0
                    xs[i] = bl; improved = true
                end
            end
            for e in 1:E
                ((e & 15) == 0 && time() > dl) && break
                a = ea[e]; b = eb[e]
                oa = xs[a]; ob = xs[b]
                old = edge_sum(a, b, xs)
                bestd = -1e-9; ba = 0; bb = 0
                for ta in 1:min(k, nl[a]), tb in 1:min(k, nl[b])
                    la = rank[a][ta]; lb = rank[b][tb]
                    (la == oa && lb == ob) && continue
                    xs[a] = la; xs[b] = lb
                    nw = edge_sum(a, b, xs)
                    xs[a] = oa; xs[b] = ob
                    nw == Inf && continue
                    d = lcost[a][la] - lcost[a][oa] + lcost[b][lb] - lcost[b][ob] + nw - old
                    if d < bestd
                        bestd = d; ba = la; bb = lb
                    end
                end
                if ba > 0
                    xs[a] = ba; xs[b] = bb; improved = true
                end
            end
            if !improved
                k >= kmax && break
                k = min(kmax, 2 * k)
            end
        end
        return nothing
    end

    function perm_order(r::Int)
        ord = collect(1:S)
        st = UInt64(r) * 0x9E3779B97F4A7C15 + 0x0000000001234567
        for t in S:-1:2
            st = st * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            j = Int((st >> 33) % UInt64(t)) + 1
            ord[t], ord[j] = ord[j], ord[t]
        end
        return ord
    end

    function build_out(xs::Vector{Int})
        vals = zeros(Float64, nv)
        for k in 1:nv
            if vkind[k] == 0
                v = allv[k]
                val = 0.0
                if has_lower_bound(v) && lower_bound(v) > 0.0
                    val = lower_bound(v)
                end
                if has_upper_bound(v) && upper_bound(v) < val
                    val = upper_bound(v)
                end
                if is_integer(v) || is_binary(v)
                    val = ceil(val)
                end
                vals[k] = val
            end
        end
        for i in 1:S
            if xs[i] > 0
                vals[lvar[i][xs[i]]] = 1.0
                if svar[i] > 0
                    vals[svar[i]] = Float64(lsig[i][xs[i]])
                end
            end
        end
        for e in 1:E
            a = ea[e]; b = eb[e]
            if xs[a] > 0 && xs[b] > 0 && Zm[e][xs[a], xs[b]] > 0
                vals[Zm[e][xs[a], xs[b]]] = 1.0
            end
        end
        od = Dict{String,Float64}()
        for k in 1:nv
            od[vname[k]] = vals[k]
        end
        return vals, od
    end

    fsd = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fsd[String(kk)] = Float64(vv)
    end
    fsobj = 0.0
    for k in 1:nv
        fsobj += ocost[k] * get(fsd, vname[k], 0.0)
    end
    ord0 = sortperm([-length(adj[i]) for i in 1:S])
    nsw = 0
    while nsw < 500 && time() < t0 + 0.2 * budget
        nsw += 1
        trws_sweep!(ord0, 0.8) < 1e-7 && break
    end
    B0 = beliefs()
    R0 = [sortperm(B0[i]) for i in 1:S]
    x0 = zeros(Int, S)
    for i in 1:S
        if svar[i] > 0
            sv = round(Int, get(fsd, vname[svar[i]], -1.0))
            x0[i] = get(labmap[i], sv, 0)
        end
        if x0[i] == 0
            for l in 1:nl[i]
                if get(fsd, vname[lvar[i][l]], 0.0) > 0.5
                    x0[i] = l
                    break
                end
            end
        end
    end
    xbest = Int[]
    Ebest = Inf
    if feasible(x0)
        local_search!(x0, R0, deadline)
        xbest = copy(x0)
        Ebest = energy(x0)
    end
    nrest = 0
    while time() < deadline
        nrest += 1
        ordr = nrest == 1 ? ord0 : perm_order(nrest)
        if nrest > 1
            for q in 1:3
                trws_sweep!(ordr, 0.8)
            end
            B0 = beliefs()
            R0 = [sortperm(B0[i]) for i in 1:S]
        end
        xdec = decode(ordr)
        if !feasible(xdec)
            xrep = repair(xdec, B0, min(deadline, time() + 0.1 * budget), 20000)
            xrep === nothing && continue
            xdec = xrep
        end
        local_search!(xdec, R0, deadline)
        en = energy(xdec)
        if en < Ebest - 1e-9
            Ebest = en
            xbest = copy(xdec)
        end
    end
    if !isempty(xbest) && feasible(xbest)
        valsb, outb = build_out(xbest)
        objb = 0.0
        for k in 1:nv
            objb += ocost[k] * valsb[k]
        end
        if objb < fsobj - 1e-9
            return Dict{String,Any}("method" => "agent_generated", "variables" => outb, "diagnostics" => Dict{String,Any}("restarts" => nrest, "sweeps" => nsw, "obj" => objb, "start_obj" => fsobj))
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => Dict{String,Any}("restarts" => nrest, "sweeps" => nsw, "obj" => fsobj, "improved" => false))
end
