function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    B = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    lagend = t0 + 0.26 * B
    recend = t0 + 0.33 * B
    tol = 1e-9
    mdl = lr.original.model
    vnames = lr.original.variable_names
    nvar = length(vnames)
    pos = Dict{String,Int}()
    for i in 1:nvar
        pos[vnames[i]] = i
    end
    NOB = typemin(Int)
    rawb = fill(NOB, nvar)
    rawp = fill(NOB, nvar)
    for i in 1:nvar
        parts = split(vnames[i], '_')
        if length(parts) == 3 && parts[1] == "x"
            a1 = tryparse(Int, parts[2])
            a2 = tryparse(Int, parts[3])
            if a1 !== nothing && a2 !== nothing
                rawb[i] = a1
                rawp[i] = a2
            end
        end
    end
    blist = sort(unique(Int[rawb[i] for i in 1:nvar if rawb[i] != NOB]))
    plist = sort(unique(Int[rawp[i] for i in 1:nvar if rawp[i] != NOB]))
    bmap = Dict{Int,Int}()
    for k in eachindex(blist)
        bmap[blist[k]] = k
    end
    pmap = Dict{Int,Int}()
    for k in eachindex(plist)
        pmap[plist[k]] = k
    end
    N = length(blist)
    T = length(plist)
    bid = zeros(Int, nvar)
    pid = zeros(Int, nvar)
    vidx = zeros(Int, N, T)
    for i in 1:nvar
        if rawb[i] != NOB
            bid[i] = bmap[rawb[i]]
            pid[i] = pmap[rawp[i]]
            vidx[bid[i], pid[i]] = i
        end
    end
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    NV = zeros(N, T)
    ofun = objective_function(mdl)
    if ofun isa AffExpr
        for (v, c) in ofun.terms
            i = get(pos, name(v), 0)
            if i > 0 && bid[i] > 0
                NV[bid[i], pid[i]] += sgn * c
            end
        end
    end
    Qo = zeros(N)
    Tot = zeros(N)
    A2 = zeros(N, T)
    A3 = zeros(N, T)
    Pc = fill(Inf, T)
    Mc = fill(Inf, T)
    R2 = fill(Inf, T)
    R3 = fill(-Inf, T)
    predsets = [Set{Int}() for _ in 1:N]
    ridx = Vector{Vector{Int}}()
    rcoef = Vector{Vector{Float64}}()
    rlo = Float64[]
    rhi = Float64[]
    for (F, S) in list_of_constraint_types(mdl)
        F <: AffExpr || continue
        for cref in all_constraints(mdl, F, S)
            co = constraint_object(cref)
            f = co.func
            st_ = co.set
            lo = -Inf
            hi = Inf
            if st_ isa MOI.LessThan
                hi = st_.upper
            elseif st_ isa MOI.GreaterThan
                lo = st_.lower
            elseif st_ isa MOI.EqualTo
                lo = st_.value
                hi = st_.value
            elseif st_ isa MOI.Interval
                lo = st_.lower
                hi = st_.upper
            else
                continue
            end
            lo -= f.constant
            hi -= f.constant
            idxs = Int[]
            cfs = Float64[]
            for (v, c) in f.terms
                i = get(pos, name(v), 0)
                if i > 0
                    push!(idxs, i)
                    push!(cfs, c)
                end
            end
            push!(ridx, idxs)
            push!(rcoef, cfs)
            push!(rlo, lo)
            push!(rhi, hi)
            nm = name(cref)
            if startswith(nm, "c7_")
                l = 0
                for k in eachindex(idxs)
                    if cfs[k] > 0 && bid[idxs[k]] > 0
                        l = bid[idxs[k]]
                    end
                end
                if l > 0
                    for k in eachindex(idxs)
                        if cfs[k] < 0 && bid[idxs[k]] > 0 && bid[idxs[k]] != l
                            push!(predsets[l], bid[idxs[k]])
                        end
                    end
                end
            elseif startswith(nm, "c5_") || startswith(nm, "c6_") || startswith(nm, "c2_") || startswith(nm, "c3_")
                tt = 0
                tp = findlast('t', nm)
                if tp !== nothing
                    rt = tryparse(Int, nm[tp+1:end])
                    if rt !== nothing
                        tt = get(pmap, rt, 0)
                    end
                end
                if tt == 0 && !isempty(idxs) && bid[idxs[1]] > 0
                    tt = pid[idxs[1]]
                end
                tt == 0 && continue
                kd = nm[1:2]
                for k in eachindex(idxs)
                    bb = bid[idxs[k]]
                    bb == 0 && continue
                    if kd == "c5"
                        Qo[bb] = cfs[k]
                    elseif kd == "c6"
                        Tot[bb] = cfs[k]
                    elseif kd == "c2"
                        A2[bb, tt] = cfs[k]
                    else
                        A3[bb, tt] = cfs[k]
                    end
                end
                if kd == "c5"
                    Pc[tt] = hi
                elseif kd == "c6"
                    Mc[tt] = hi
                elseif kd == "c2"
                    R2[tt] = hi
                else
                    R3[tt] = lo
                end
            end
        end
    end
    preds = [sort!(collect(predsets[b])) for b in 1:N]
    succs = [Int[] for _ in 1:N]
    for b in 1:N
        for y in preds[b]
            push!(succs[y], b)
        end
    end
    invM = Float64[(isfinite(Mc[t]) && Mc[t] > 1e-9) ? 1.0 / Mc[t] : 0.0 for t in 1:T]
    invP = Float64[(isfinite(Pc[t]) && Pc[t] > 1e-9) ? 1.0 / Pc[t] : 0.0 for t in 1:T]
    mark = zeros(Int, N)
    stamp = Ref(0)
    newstate() = (per = zeros(Int, N), L6 = zeros(T), L5 = zeros(T), G2 = zeros(T), G3 = zeros(T))
    copystate(s) = (per = copy(s.per), L6 = copy(s.L6), L5 = copy(s.L5), G2 = copy(s.G2), G3 = copy(s.G3))
    function setp!(s, b, t)
        o = s.per[b]
        if o > 0
            s.L6[o] -= Tot[b]; s.L5[o] -= Qo[b]; s.G2[o] -= A2[b, o]; s.G3[o] -= A3[b, o]
        end
        if t > 0
            s.L6[t] += Tot[b]; s.L5[t] += Qo[b]; s.G2[t] += A2[b, t]; s.G3[t] += A3[b, t]
        end
        s.per[b] = t
        return nothing
    end
    function rebuild!(s)
        for t in 1:T
            s.L6[t] = 0.0; s.L5[t] = 0.0; s.G2[t] = 0.0; s.G3[t] = 0.0
        end
        for b in 1:N
            t = s.per[b]
            if t > 0
                s.L6[t] += Tot[b]; s.L5[t] += Qo[b]; s.G2[t] += A2[b, t]; s.G3[t] += A3[b, t]
            end
        end
        return nothing
    end
    function objv(s)
        z = 0.0
        for b in 1:N
            t = s.per[b]
            if t > 0
                z += NV[b, t]
            end
        end
        return z
    end
    function fits(s, t, d6, d5, d2, d3)
        return s.L6[t] + d6 <= Mc[t] + tol && s.L5[t] + d5 <= Pc[t] + tol &&
               s.G2[t] + d2 <= R2[t] + tol && s.G3[t] + d3 >= R3[t] - tol
    end
    function fullfeas(s)
        for t in 1:T
            fits(s, t, 0.0, 0.0, 0.0, 0.0) || return false
        end
        for b in 1:N
            t = s.per[b]
            t > 0 || continue
            vidx[b, t] > 0 || return false
            for y in preds[b]
                q = s.per[y]
                (q > 0 && q <= t) || return false
            end
        end
        return true
    end
    function cone!(buf, per, root, t)
        empty!(buf)
        stamp[] += 1
        sm = stamp[]
        push!(buf, root)
        mark[root] = sm
        k = 1
        while k <= length(buf)
            b = buf[k]
            k += 1
            vidx[b, t] > 0 || return false
            for y in preds[b]
                q = per[y]
                if q == 0
                    if mark[y] != sm
                        mark[y] = sm
                        push!(buf, y)
                    end
                elseif q > t
                    return false
                end
            end
        end
        return true
    end
    function relaxed(pr)
        per = zeros(Int, N)
        buf = Int[]
        roots = Int[]
        for t in 1:T
            empty!(roots)
            for b in 1:N
                pr[b, t] > 0 && push!(roots, b)
            end
            sort!(roots, by = b -> -pr[b, t])
            for r in roots
                per[r] == 0 || continue
                cone!(buf, per, r, t) || continue
                ct = 0.0
                for k in buf
                    ct += pr[k, t]
                end
                ct > 0 || continue
                later = false
                for t2 in (t + 1):T
                    c2 = 0.0
                    for k in buf
                        c2 += pr[k, t2]
                    end
                    if c2 > ct
                        later = true
                        break
                    end
                end
                later && continue
                for k in buf
                    per[k] = t
                end
            end
        end
        return per
    end
    function repair!(s)
        members = Int[]
        for t in 1:T
            empty!(members)
            for b in 1:N
                s.per[b] == t && push!(members, b)
            end
            iter = 0
            limit = 3 * N + 10
            while true
                iter += 1
                v6 = s.L6[t] > Mc[t] + tol
                v5 = s.L5[t] > Pc[t] + tol
                v2 = s.G2[t] > R2[t] + tol
                v3 = s.G3[t] < R3[t] - tol
                (v6 || v5 || v2 || v3) || break
                force = iter > limit
                if !force && !(v6 || v5)
                    bb = 0
                    bg = -Inf
                    for b in 1:N
                        o = s.per[b]
                        (o == 0 || o > t) || continue
                        vidx[b, t] > 0 || continue
                        if v3
                            A3[b, t] > 0 || continue
                        else
                            A2[b, t] < 0 || continue
                        end
                        s.L6[t] + Tot[b] <= Mc[t] + tol || continue
                        s.L5[t] + Qo[b] <= Pc[t] + tol || continue
                        if v3 && !v2
                            s.G2[t] + A2[b, t] <= R2[t] + tol || continue
                        end
                        if v2 && !v3
                            s.G3[t] + A3[b, t] >= R3[t] - tol || continue
                        end
                        okp = true
                        for y in preds[b]
                            q = s.per[y]
                            if q == 0 || q > t
                                okp = false
                                break
                            end
                        end
                        okp || continue
                        g = NV[b, t] - (o > 0 ? NV[b, o] : 0.0)
                        if g > bg
                            bg = g
                            bb = b
                        end
                    end
                    if bb > 0
                        setp!(s, bb, t)
                        push!(members, bb)
                        continue
                    end
                end
                bk = 0
                bs = Inf
                for pass in 1:2
                    for k in eachindex(members)
                        b = members[k]
                        leaf = true
                        for z in succs[b]
                            q = s.per[z]
                            if q > 0 && q <= t
                                leaf = false
                                break
                            end
                        end
                        leaf || continue
                        loss = NV[b, t] - (t < T ? NV[b, t + 1] : 0.0)
                        w = 1.0
                        if pass == 1 && !force
                            if v6 || v5
                                w = (v6 ? Tot[b] * invM[t] : 0.0) + (v5 ? Qo[b] * invP[t] : 0.0)
                            elseif v2
                                w = A2[b, t]
                            else
                                w = -A3[b, t]
                            end
                            w > 0 || continue
                        end
                        sc = loss >= 0 ? loss / w : loss * w
                        if sc < bs
                            bs = sc
                            bk = k
                        end
                    end
                    bk > 0 && break
                end
                bk == 0 && break
                bsel = members[bk]
                setp!(s, bsel, t < T ? t + 1 : 0)
                deleteat!(members, bk)
            end
        end
        return nothing
    end
    function greedyfill!(s, pr, beta, tdead, nz)
        buf = Int[]
        cands = Tuple{Float64,Int}[]
        for t in 1:T
            time() > tdead && return nothing
            for pass in 1:2
                empty!(cands)
                for r in 1:N
                    s.per[r] == 0 || continue
                    NV[r, t] > 0 || continue
                    cone!(buf, s.per, r, t) || continue
                    val = 0.0
                    adj = 0.0
                    use = 0.0
                    for k in buf
                        val += NV[k, t]
                        adj += pr[k, t]
                        use += Tot[k] * invM[t] + Qo[k] * invP[t]
                    end
                    val > 0 || continue
                    push!(cands, ((val + beta * adj) / (use + 1e-6) * nz[r], r))
                end
                isempty(cands) && break
                sort!(cands, by = x -> -x[1])
                added = false
                for (key, r) in cands
                    s.per[r] == 0 || continue
                    cone!(buf, s.per, r, t) || continue
                    val = 0.0; d6 = 0.0; d5 = 0.0; d2 = 0.0; d3 = 0.0
                    for k in buf
                        val += NV[k, t]; d6 += Tot[k]; d5 += Qo[k]; d2 += A2[k, t]; d3 += A3[k, t]
                    end
                    val > 0 || continue
                    fits(s, t, d6, d5, d2, d3) || continue
                    for k in buf
                        setp!(s, k, t)
                    end
                    added = true
                end
                added || break
            end
        end
        return nothing
    end
    function ls!(s, tdead)
        rounds = 0
        improved = true
        while improved && rounds < 25 && time() < tdead
            improved = false
            rounds += 1
            for b in 1:N
                o = s.per[b]
                lo = 1
                okp = true
                for y in preds[b]
                    q = s.per[y]
                    if q == 0
                        okp = false
                        break
                    end
                    lo = max(lo, q)
                end
                okp || continue
                hi = T
                for z in succs[b]
                    q = s.per[z]
                    if q > 0
                        hi = min(hi, q)
                    end
                end
                base = o > 0 ? NV[b, o] : 0.0
                if o > 0 && !fits(s, o, -Tot[b], -Qo[b], -A2[b, o], -A3[b, o])
                    continue
                end
                bt = 0
                bg = 1e-9
                for t in lo:hi
                    t == o && continue
                    vidx[b, t] > 0 || continue
                    g = NV[b, t] - base
                    g > bg || continue
                    fits(s, t, Tot[b], Qo[b], A2[b, t], A3[b, t]) || continue
                    bt = t
                    bg = g
                end
                if bt > 0
                    setp!(s, b, bt)
                    improved = true
                end
            end
        end
        return nothing
    end
    function prices!(pr, l6, l5, m2, m3)
        for t in 1:T, b in 1:N
            pr[b, t] = NV[b, t] - l6[t] * Tot[b] - l5[t] * Qo[b] - m2[t] * A2[b, t] + m3[t] * A3[b, t]
        end
        return nothing
    end
    function subgrad!(per, pr, l6, l5, m2, m3, lb, th)
        u6 = zeros(T); u5 = zeros(T); u2 = zeros(T); u3 = zeros(T)
        Lv = 0.0
        for b in 1:N
            t = per[b]
            t > 0 || continue
            Lv += pr[b, t]; u6[t] += Tot[b]; u5[t] += Qo[b]; u2[t] += A2[b, t]; u3[t] += A3[b, t]
        end
        nrm = 0.0
        for t in 1:T
            if isfinite(Mc[t])
                Lv += l6[t] * Mc[t]
                u6[t] -= Mc[t]
                if l6[t] <= 0 && u6[t] < 0
                    u6[t] = 0.0
                end
            else
                u6[t] = 0.0
            end
            if isfinite(Pc[t])
                Lv += l5[t] * Pc[t]
                u5[t] -= Pc[t]
                if l5[t] <= 0 && u5[t] < 0
                    u5[t] = 0.0
                end
            else
                u5[t] = 0.0
            end
            if isfinite(R2[t])
                Lv += m2[t] * R2[t]
                u2[t] -= R2[t]
                if m2[t] <= 0 && u2[t] < 0
                    u2[t] = 0.0
                end
            else
                u2[t] = 0.0
            end
            if isfinite(R3[t])
                Lv -= m3[t] * R3[t]
                u3[t] = R3[t] - u3[t]
                if m3[t] <= 0 && u3[t] < 0
                    u3[t] = 0.0
                end
            else
                u3[t] = 0.0
            end
            nrm += u6[t]^2 + u5[t]^2 + u2[t]^2 + u3[t]^2
        end
        if nrm > 0
            stp = th * max(Lv - lb, 1e-3 * abs(lb) + 1e-6) / nrm
            for t in 1:T
                l6[t] = max(0.0, l6[t] + stp * u6[t])
                l5[t] = max(0.0, l5[t] + stp * u5[t])
                m2[t] = max(0.0, m2[t] + stp * u2[t])
                m3[t] = max(0.0, m3[t] + stp * u3[t])
            end
        end
        return Lv, nrm
    end
    function gcheck(xv)
        for r in eachindex(ridx)
            sacc = 0.0
            ix = ridx[r]
            cf = rcoef[r]
            for k in eachindex(ix)
                sacc += cf[k] * xv[ix[k]]
            end
            if sacc < rlo[r] - 1e-6 || sacc > rhi[r] + 1e-6
                return false
            end
        end
        return true
    end
    ones_nz = ones(N)
    best = newstate()
    bestv = 0.0
    s0 = newstate()
    greedyfill!(s0, NV, 0.0, recend, ones_nz)
    if fullfeas(s0) && objv(s0) > bestv
        best = s0
        bestv = objv(s0)
    end
    lam6 = zeros(T); lam5 = zeros(T); mu2 = zeros(T); mu3 = zeros(T)
    p = copy(NV)
    theta = 1.0
    bestL = Inf
    noimp = 0
    it = 0
    while time() < lagend && it < 2000
        it += 1
        prices!(p, lam6, lam5, mu2, mu3)
        perr = relaxed(p)
        sc_ = newstate()
        for bb in 1:N
            if perr[bb] > 0
                setp!(sc_, bb, perr[bb])
            end
        end
        Lv, nrm = subgrad!(perr, p, lam6, lam5, mu2, mu3, bestv, theta)
        repair!(sc_)
        greedyfill!(sc_, p, 0.5, recend, ones_nz)
        if fullfeas(sc_)
            vv = objv(sc_)
            if vv > bestv + 1e-9
                best = sc_
                bestv = vv
            end
        end
        if !isfinite(bestL) || Lv < bestL - 1e-9 * max(1.0, abs(bestL))
            bestL = Lv
            noimp = 0
        else
            noimp += 1
            if noimp >= 5
                theta = max(theta * 0.5, 1e-3)
                noimp = 0
            end
        end
        nrm <= 0 && break
    end
    ls!(best, recend)
    rebuild!(best)
    bestv = objv(best)
    vals = zeros(nvar)
    for bb in 1:N
        tt = best.per[bb]
        if tt > 0 && vidx[bb, tt] > 0
            vals[vidx[bb, tt]] = 1.0
        end
    end
    feas = fullfeas(best) && gcheck(vals)
    if !feas
        vals = zeros(nvar)
    end
    vars = Dict{String,Float64}()
    for i in 1:nvar
        vars[vnames[i]] = vals[i]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars,
        "diagnostics" => Dict{String,Any}("lag_iters" => it, "obj" => sgn * bestv, "ok" => feas))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    B = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    dead = t0 + 0.86 * B
    finaldead = t0 + 0.92 * B
    lagend = t0 + 0.10 * B
    passthru = Dict{String,Any}("method" => "agent_generated",
        "variables" => Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution),
        "diagnostics" => Dict{String,Any}("improved" => false))
    tol = 1e-9
    mdl = lr.original.model
    vnames = lr.original.variable_names
    nvar = length(vnames)
    pos = Dict{String,Int}()
    for i in 1:nvar
        pos[vnames[i]] = i
    end
    NOB = typemin(Int)
    rawb = fill(NOB, nvar)
    rawp = fill(NOB, nvar)
    for i in 1:nvar
        parts = split(vnames[i], '_')
        if length(parts) == 3 && parts[1] == "x"
            a1 = tryparse(Int, parts[2])
            a2 = tryparse(Int, parts[3])
            if a1 !== nothing && a2 !== nothing
                rawb[i] = a1
                rawp[i] = a2
            end
        end
    end
    blist = sort(unique(Int[rawb[i] for i in 1:nvar if rawb[i] != NOB]))
    plist = sort(unique(Int[rawp[i] for i in 1:nvar if rawp[i] != NOB]))
    bmap = Dict{Int,Int}()
    for k in eachindex(blist)
        bmap[blist[k]] = k
    end
    pmap = Dict{Int,Int}()
    for k in eachindex(plist)
        pmap[plist[k]] = k
    end
    N = length(blist)
    T = length(plist)
    (N == 0 || T == 0) && return passthru
    bid = zeros(Int, nvar)
    pid = zeros(Int, nvar)
    vidx = zeros(Int, N, T)
    for i in 1:nvar
        if rawb[i] != NOB
            bid[i] = bmap[rawb[i]]
            pid[i] = pmap[rawp[i]]
            vidx[bid[i], pid[i]] = i
        end
    end
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    NV = zeros(N, T)
    ofun = objective_function(mdl)
    if ofun isa AffExpr
        for (v, c) in ofun.terms
            i = get(pos, name(v), 0)
            if i > 0 && bid[i] > 0
                NV[bid[i], pid[i]] += sgn * c
            end
        end
    end
    Qo = zeros(N)
    Tot = zeros(N)
    A2 = zeros(N, T)
    A3 = zeros(N, T)
    Pc = fill(Inf, T)
    Mc = fill(Inf, T)
    R2 = fill(Inf, T)
    R3 = fill(-Inf, T)
    predsets = [Set{Int}() for _ in 1:N]
    ridx = Vector{Vector{Int}}()
    rcoef = Vector{Vector{Float64}}()
    rlo = Float64[]
    rhi = Float64[]
    for (F, S) in list_of_constraint_types(mdl)
        F <: AffExpr || continue
        for cref in all_constraints(mdl, F, S)
            co = constraint_object(cref)
            f = co.func
            st_ = co.set
            lo = -Inf
            hi = Inf
            if st_ isa MOI.LessThan
                hi = st_.upper
            elseif st_ isa MOI.GreaterThan
                lo = st_.lower
            elseif st_ isa MOI.EqualTo
                lo = st_.value
                hi = st_.value
            elseif st_ isa MOI.Interval
                lo = st_.lower
                hi = st_.upper
            else
                continue
            end
            lo -= f.constant
            hi -= f.constant
            idxs = Int[]
            cfs = Float64[]
            for (v, c) in f.terms
                i = get(pos, name(v), 0)
                if i > 0
                    push!(idxs, i)
                    push!(cfs, c)
                end
            end
            push!(ridx, idxs)
            push!(rcoef, cfs)
            push!(rlo, lo)
            push!(rhi, hi)
            nm = name(cref)
            if startswith(nm, "c7_")
                l = 0
                for k in eachindex(idxs)
                    if cfs[k] > 0 && bid[idxs[k]] > 0
                        l = bid[idxs[k]]
                    end
                end
                if l > 0
                    for k in eachindex(idxs)
                        if cfs[k] < 0 && bid[idxs[k]] > 0 && bid[idxs[k]] != l
                            push!(predsets[l], bid[idxs[k]])
                        end
                    end
                end
            elseif startswith(nm, "c5_") || startswith(nm, "c6_") || startswith(nm, "c2_") || startswith(nm, "c3_")
                tt = 0
                tp = findlast('t', nm)
                if tp !== nothing
                    rt = tryparse(Int, nm[tp+1:end])
                    if rt !== nothing
                        tt = get(pmap, rt, 0)
                    end
                end
                if tt == 0 && !isempty(idxs) && bid[idxs[1]] > 0
                    tt = pid[idxs[1]]
                end
                tt == 0 && continue
                kd = nm[1:2]
                for k in eachindex(idxs)
                    bb = bid[idxs[k]]
                    bb == 0 && continue
                    if kd == "c5"
                        Qo[bb] = cfs[k]
                    elseif kd == "c6"
                        Tot[bb] = cfs[k]
                    elseif kd == "c2"
                        A2[bb, tt] = cfs[k]
                    else
                        A3[bb, tt] = cfs[k]
                    end
                end
                if kd == "c5"
                    Pc[tt] = hi
                elseif kd == "c6"
                    Mc[tt] = hi
                elseif kd == "c2"
                    R2[tt] = hi
                else
                    R3[tt] = lo
                end
            end
        end
    end
    preds = [sort!(collect(predsets[b])) for b in 1:N]
    succs = [Int[] for _ in 1:N]
    for b in 1:N
        for y in preds[b]
            push!(succs[y], b)
        end
    end
    invM = Float64[(isfinite(Mc[t]) && Mc[t] > 1e-9) ? 1.0 / Mc[t] : 0.0 for t in 1:T]
    invP = Float64[(isfinite(Pc[t]) && Pc[t] > 1e-9) ? 1.0 / Pc[t] : 0.0 for t in 1:T]
    mark = zeros(Int, N)
    stamp = Ref(0)
    newstate() = (per = zeros(Int, N), L6 = zeros(T), L5 = zeros(T), G2 = zeros(T), G3 = zeros(T))
    copystate(s) = (per = copy(s.per), L6 = copy(s.L6), L5 = copy(s.L5), G2 = copy(s.G2), G3 = copy(s.G3))
    function setp!(s, b, t)
        o = s.per[b]
        if o > 0
            s.L6[o] -= Tot[b]; s.L5[o] -= Qo[b]; s.G2[o] -= A2[b, o]; s.G3[o] -= A3[b, o]
        end
        if t > 0
            s.L6[t] += Tot[b]; s.L5[t] += Qo[b]; s.G2[t] += A2[b, t]; s.G3[t] += A3[b, t]
        end
        s.per[b] = t
        return nothing
    end
    function rebuild!(s)
        for t in 1:T
            s.L6[t] = 0.0; s.L5[t] = 0.0; s.G2[t] = 0.0; s.G3[t] = 0.0
        end
        for b in 1:N
            t = s.per[b]
            if t > 0
                s.L6[t] += Tot[b]; s.L5[t] += Qo[b]; s.G2[t] += A2[b, t]; s.G3[t] += A3[b, t]
            end
        end
        return nothing
    end
    function objv(s)
        z = 0.0
        for b in 1:N
            t = s.per[b]
            if t > 0
                z += NV[b, t]
            end
        end
        return z
    end
    function fits(s, t, d6, d5, d2, d3)
        return s.L6[t] + d6 <= Mc[t] + tol && s.L5[t] + d5 <= Pc[t] + tol &&
               s.G2[t] + d2 <= R2[t] + tol && s.G3[t] + d3 >= R3[t] - tol
    end
    function fullfeas(s)
        for t in 1:T
            fits(s, t, 0.0, 0.0, 0.0, 0.0) || return false
        end
        for b in 1:N
            t = s.per[b]
            t > 0 || continue
            vidx[b, t] > 0 || return false
            for y in preds[b]
                q = s.per[y]
                (q > 0 && q <= t) || return false
            end
        end
        return true
    end
    function cone!(buf, per, root, t)
        empty!(buf)
        stamp[] += 1
        sm = stamp[]
        push!(buf, root)
        mark[root] = sm
        k = 1
        while k <= length(buf)
            b = buf[k]
            k += 1
            vidx[b, t] > 0 || return false
            for y in preds[b]
                q = per[y]
                if q == 0
                    if mark[y] != sm
                        mark[y] = sm
                        push!(buf, y)
                    end
                elseif q > t
                    return false
                end
            end
        end
        return true
    end
    function relaxed(pr)
        per = zeros(Int, N)
        buf = Int[]
        roots = Int[]
        for t in 1:T
            empty!(roots)
            for b in 1:N
                pr[b, t] > 0 && push!(roots, b)
            end
            sort!(roots, by = b -> -pr[b, t])
            for r in roots
                per[r] == 0 || continue
                cone!(buf, per, r, t) || continue
                ct = 0.0
                for k in buf
                    ct += pr[k, t]
                end
                ct > 0 || continue
                later = false
                for t2 in (t + 1):T
                    c2 = 0.0
                    for k in buf
                        c2 += pr[k, t2]
                    end
                    if c2 > ct
                        later = true
                        break
                    end
                end
                later && continue
                for k in buf
                    per[k] = t
                end
            end
        end
        return per
    end
    function repair!(s)
        members = Int[]
        for t in 1:T
            empty!(members)
            for b in 1:N
                s.per[b] == t && push!(members, b)
            end
            iter = 0
            limit = 3 * N + 10
            while true
                iter += 1
                v6 = s.L6[t] > Mc[t] + tol
                v5 = s.L5[t] > Pc[t] + tol
                v2 = s.G2[t] > R2[t] + tol
                v3 = s.G3[t] < R3[t] - tol
                (v6 || v5 || v2 || v3) || break
                force = iter > limit
                if !force && !(v6 || v5)
                    bb = 0
                    bg = -Inf
                    for b in 1:N
                        o = s.per[b]
                        (o == 0 || o > t) || continue
                        vidx[b, t] > 0 || continue
                        if v3
                            A3[b, t] > 0 || continue
                        else
                            A2[b, t] < 0 || continue
                        end
                        s.L6[t] + Tot[b] <= Mc[t] + tol || continue
                        s.L5[t] + Qo[b] <= Pc[t] + tol || continue
                        if v3 && !v2
                            s.G2[t] + A2[b, t] <= R2[t] + tol || continue
                        end
                        if v2 && !v3
                            s.G3[t] + A3[b, t] >= R3[t] - tol || continue
                        end
                        okp = true
                        for y in preds[b]
                            q = s.per[y]
                            if q == 0 || q > t
                                okp = false
                                break
                            end
                        end
                        okp || continue
                        g = NV[b, t] - (o > 0 ? NV[b, o] : 0.0)
                        if g > bg
                            bg = g
                            bb = b
                        end
                    end
                    if bb > 0
                        setp!(s, bb, t)
                        push!(members, bb)
                        continue
                    end
                end
                bk = 0
                bs = Inf
                for pass in 1:2
                    for k in eachindex(members)
                        b = members[k]
                        leaf = true
                        for z in succs[b]
                            q = s.per[z]
                            if q > 0 && q <= t
                                leaf = false
                                break
                            end
                        end
                        leaf || continue
                        loss = NV[b, t] - (t < T ? NV[b, t + 1] : 0.0)
                        w = 1.0
                        if pass == 1 && !force
                            if v6 || v5
                                w = (v6 ? Tot[b] * invM[t] : 0.0) + (v5 ? Qo[b] * invP[t] : 0.0)
                            elseif v2
                                w = A2[b, t]
                            else
                                w = -A3[b, t]
                            end
                            w > 0 || continue
                        end
                        sc = loss >= 0 ? loss / w : loss * w
                        if sc < bs
                            bs = sc
                            bk = k
                        end
                    end
                    bk > 0 && break
                end
                bk == 0 && break
                bsel = members[bk]
                setp!(s, bsel, t < T ? t + 1 : 0)
                deleteat!(members, bk)
            end
        end
        return nothing
    end
    function greedyfill!(s, pr, beta, tdead, nz)
        buf = Int[]
        cands = Tuple{Float64,Int}[]
        for t in 1:T
            time() > tdead && return nothing
            for pass in 1:2
                empty!(cands)
                for r in 1:N
                    s.per[r] == 0 || continue
                    NV[r, t] > 0 || continue
                    cone!(buf, s.per, r, t) || continue
                    val = 0.0
                    adj = 0.0
                    use = 0.0
                    for k in buf
                        val += NV[k, t]
                        adj += pr[k, t]
                        use += Tot[k] * invM[t] + Qo[k] * invP[t]
                    end
                    val > 0 || continue
                    push!(cands, ((val + beta * adj) / (use + 1e-6) * nz[r], r))
                end
                isempty(cands) && break
                sort!(cands, by = x -> -x[1])
                added = false
                for (key, r) in cands
                    s.per[r] == 0 || continue
                    cone!(buf, s.per, r, t) || continue
                    val = 0.0; d6 = 0.0; d5 = 0.0; d2 = 0.0; d3 = 0.0
                    for k in buf
                        val += NV[k, t]; d6 += Tot[k]; d5 += Qo[k]; d2 += A2[k, t]; d3 += A3[k, t]
                    end
                    val > 0 || continue
                    fits(s, t, d6, d5, d2, d3) || continue
                    for k in buf
                        setp!(s, k, t)
                    end
                    added = true
                end
                added || break
            end
        end
        return nothing
    end
    function ls!(s, tdead)
        rounds = 0
        improved = true
        while improved && rounds < 25 && time() < tdead
            improved = false
            rounds += 1
            for b in 1:N
                o = s.per[b]
                lo = 1
                okp = true
                for y in preds[b]
                    q = s.per[y]
                    if q == 0
                        okp = false
                        break
                    end
                    lo = max(lo, q)
                end
                okp || continue
                hi = T
                for z in succs[b]
                    q = s.per[z]
                    if q > 0
                        hi = min(hi, q)
                    end
                end
                base = o > 0 ? NV[b, o] : 0.0
                if o > 0 && !fits(s, o, -Tot[b], -Qo[b], -A2[b, o], -A3[b, o])
                    continue
                end
                bt = 0
                bg = 1e-9
                for t in lo:hi
                    t == o && continue
                    vidx[b, t] > 0 || continue
                    g = NV[b, t] - base
                    g > bg || continue
                    fits(s, t, Tot[b], Qo[b], A2[b, t], A3[b, t]) || continue
                    bt = t
                    bg = g
                end
                if bt > 0
                    setp!(s, b, bt)
                    improved = true
                end
            end
        end
        return nothing
    end
    function precok(s, b, t)
        for y in preds[b]
            q = s.per[y]
            (q > 0 && q <= t) || return false
        end
        for z in succs[b]
            q = s.per[z]
            if q > 0 && q < t
                return false
            end
        end
        return true
    end
    function isleaf(s, b)
        for z in succs[b]
            s.per[z] > 0 && return false
        end
        return true
    end
    function swaps!(s, tdead)
        ch = false
        for a in 1:N
            time() > tdead && break
            s.per[a] > 0 || continue
            for b in (a + 1):N
                ta = s.per[a]
                tb = s.per[b]
                (tb > 0 && tb != ta) || continue
                (vidx[a, tb] > 0 && vidx[b, ta] > 0) || continue
                g = NV[a, tb] + NV[b, ta] - NV[a, ta] - NV[b, tb]
                g > 1e-7 || continue
                (insorted(b, preds[a]) || insorted(a, preds[b])) && continue
                precok(s, a, tb) || continue
                precok(s, b, ta) || continue
                fits(s, ta, Tot[b] - Tot[a], Qo[b] - Qo[a], A2[b, ta] - A2[a, ta], A3[b, ta] - A3[a, ta]) || continue
                fits(s, tb, Tot[a] - Tot[b], Qo[a] - Qo[b], A2[a, tb] - A2[b, tb], A3[a, tb] - A3[b, tb]) || continue
                setp!(s, a, tb)
                setp!(s, b, ta)
                ch = true
            end
        end
        return ch
    end
    function repl!(s, tdead)
        ch = false
        for a in 1:N
            time() > tdead && break
            t = s.per[a]
            t > 0 || continue
            isleaf(s, a) || continue
            if NV[a, t] < -1e-7 && fits(s, t, -Tot[a], -Qo[a], -A2[a, t], -A3[a, t])
                setp!(s, a, 0)
                ch = true
                continue
            end
            bb = 0
            bg = 1e-7
            for b in 1:N
                s.per[b] == 0 || continue
                vidx[b, t] > 0 || continue
                g = NV[b, t] - NV[a, t]
                g > bg || continue
                insorted(a, preds[b]) && continue
                precok(s, b, t) || continue
                fits(s, t, Tot[b] - Tot[a], Qo[b] - Qo[a], A2[b, t] - A2[a, t], A3[b, t] - A3[a, t]) || continue
                bb = b
                bg = g
            end
            if bb > 0
                setp!(s, a, 0)
                setp!(s, bb, t)
                ch = true
            end
        end
        return ch
    end
    function ls2!(s, tdead)
        for r in 1:20
            time() > tdead && break
            ls!(s, tdead)
            ca = swaps!(s, tdead)
            cb = repl!(s, tdead)
            (ca || cb) || break
        end
        return nothing
    end
    function prices!(pr, l6, l5, m2, m3)
        for t in 1:T, b in 1:N
            pr[b, t] = NV[b, t] - l6[t] * Tot[b] - l5[t] * Qo[b] - m2[t] * A2[b, t] + m3[t] * A3[b, t]
        end
        return nothing
    end
    function subgrad!(per, pr, l6, l5, m2, m3, lb, th)
        u6 = zeros(T); u5 = zeros(T); u2 = zeros(T); u3 = zeros(T)
        Lv = 0.0
        for b in 1:N
            t = per[b]
            t > 0 || continue
            Lv += pr[b, t]; u6[t] += Tot[b]; u5[t] += Qo[b]; u2[t] += A2[b, t]; u3[t] += A3[b, t]
        end
        nrm = 0.0
        for t in 1:T
            if isfinite(Mc[t])
                Lv += l6[t] * Mc[t]
                u6[t] -= Mc[t]
                if l6[t] <= 0 && u6[t] < 0
                    u6[t] = 0.0
                end
            else
                u6[t] = 0.0
            end
            if isfinite(Pc[t])
                Lv += l5[t] * Pc[t]
                u5[t] -= Pc[t]
                if l5[t] <= 0 && u5[t] < 0
                    u5[t] = 0.0
                end
            else
                u5[t] = 0.0
            end
            if isfinite(R2[t])
                Lv += m2[t] * R2[t]
                u2[t] -= R2[t]
                if m2[t] <= 0 && u2[t] < 0
                    u2[t] = 0.0
                end
            else
                u2[t] = 0.0
            end
            if isfinite(R3[t])
                Lv -= m3[t] * R3[t]
                u3[t] = R3[t] - u3[t]
                if m3[t] <= 0 && u3[t] < 0
                    u3[t] = 0.0
                end
            else
                u3[t] = 0.0
            end
            nrm += u6[t]^2 + u5[t]^2 + u2[t]^2 + u3[t]^2
        end
        if nrm > 0
            stp = th * max(Lv - lb, 1e-3 * abs(lb) + 1e-6) / nrm
            for t in 1:T
                l6[t] = max(0.0, l6[t] + stp * u6[t])
                l5[t] = max(0.0, l5[t] + stp * u5[t])
                m2[t] = max(0.0, m2[t] + stp * u2[t])
                m3[t] = max(0.0, m3[t] + stp * u3[t])
            end
        end
        return Lv, nrm
    end
    function gcheck(xv)
        for r in eachindex(ridx)
            sacc = 0.0
            ix = ridx[r]
            cf = rcoef[r]
            for k in eachindex(ix)
                sacc += cf[k] * xv[ix[k]]
            end
            if sacc < rlo[r] - 1e-6 || sacc > rhi[r] + 1e-6
                return false
            end
        end
        return true
    end
    function clear!(s, b0)
        s.per[b0] > 0 || return nothing
        stk = Int[b0]
        while !isempty(stk)
            b = pop!(stk)
            s.per[b] > 0 || continue
            setp!(s, b, 0)
            for z in succs[b]
                s.per[z] > 0 && push!(stk, z)
            end
        end
        return nothing
    end
    rr = Ref(UInt64(0x2545F4914F6CDD1D))
    function rnd()
        x = rr[]
        x = xor(x, x << 13)
        x = xor(x, x >> 7)
        x = xor(x, x << 17)
        rr[] = x
        return x
    end
    urand() = Float64(rnd() >> 11) / 9.007199254740992e15
    st0 = newstate()
    for bb in 1:N, tt in 1:T
        ixv = vidx[bb, tt]
        ixv > 0 || continue
        if Float64(get(feasible_solution, vnames[ixv], 0.0)) > 0.5 && st0.per[bb] == 0
            setp!(st0, bb, tt)
        end
    end
    fullfeas(st0) || return passthru
    v0 = objv(st0)
    best = copystate(st0)
    bestv = v0
    lam6 = zeros(T); lam5 = zeros(T); mu2 = zeros(T); mu3 = zeros(T)
    p = copy(NV)
    theta = 1.0
    bestL = Inf
    noimp = 0
    for itl in 1:40
        time() > lagend && break
        prices!(p, lam6, lam5, mu2, mu3)
        perr = relaxed(p)
        Lv, nrm = subgrad!(perr, p, lam6, lam5, mu2, mu3, bestv, theta)
        if !isfinite(bestL) || Lv < bestL - 1e-9 * max(1.0, abs(bestL))
            bestL = Lv
            noimp = 0
        else
            noimp += 1
            if noimp >= 5
                theta = max(theta * 0.5, 1e-3)
                noimp = 0
            end
        end
        nrm <= 0 && break
    end
    prices!(p, lam6, lam5, mu2, mu3)
    ls2!(best, dead)
    if fullfeas(best)
        bestv = objv(best)
    else
        best = copystate(st0)
        bestv = v0
    end
    function avgabs(v)
        sacc = 0.0
        cnt = 0
        for x in v
            if abs(x) > 1e-12
                sacc += abs(x)
                cnt += 1
            end
        end
        return cnt > 0 ? sacc / cnt : 1.0
    end
    iw6 = 1.0 / max(avgabs(Tot), 1e-9)
    iw5 = 1.0 / max(avgabs(Qo), 1e-9)
    iw2 = 1.0 / max(avgabs(A2), 1e-9)
    iw3 = 1.0 / max(avgabs(A3), 1e-9)
    vscale = max(avgabs(NV), 1e-6)
    pen(t, l6, l5, g2, g3) = max(0.0, l6 - Mc[t]) * iw6 + max(0.0, l5 - Pc[t]) * iw5 + max(0.0, g2 - R2[t]) * iw2 + max(0.0, R3[t] - g3) * iw3
    function penall(s)
        z = 0.0
        for t in 1:T
            z += pen(t, s.L6[t], s.L5[t], s.G2[t], s.G3[t])
        end
        return z
    end
    sastart = time()
    saend = sastart + 0.6 * max(dead - sastart, 0.0)
    ncyc = 4
    cyclen = max((saend - sastart) / ncyc, 1e-6)
    T0 = 0.1 * vscale
    T1 = 0.001 * vscale
    lammin = 1.0 * vscale
    lammax = 200.0 * vscale
    scur = copystate(best)
    scv = bestv
    scp = 0.0
    lam = 5.0 * vscale
    temp = T0
    cycstart = sastart
    saiter = 0
    sasaves = 0
    while time() < saend
        saiter += 1
        if (saiter & 255) == 0
            nw = time()
            nw >= saend && break
            if nw - cycstart >= cyclen
                cycstart = nw
                scur = copystate(best)
                scv = bestv
                scp = 0.0
                lam = 5.0 * vscale
            end
            fr = min(1.0, max(0.0, (nw - cycstart) / cyclen))
            temp = T0 * (T1 / T0)^fr
            if (saiter & 4095) == 0
                if scp > 1e-9
                    lam = min(lam * 1.1, lammax)
                else
                    lam = max(lam / 1.05, lammin)
                end
            end
            if (saiter & 262143) == 0
                rebuild!(scur)
                scv = objv(scur)
                scp = penall(scur)
            end
        end
        mv = rnd() % UInt64(10)
        moved = false
        dobj = 0.0
        dp = 0.0
        if mv < 7
            b = 1 + Int(rnd() % UInt64(N))
            o = scur.per[b]
            lo = 1
            mine = true
            for y in preds[b]
                q = scur.per[y]
                if q == 0
                    mine = false
                    break
                end
                if q > lo
                    lo = q
                end
            end
            hi = T
            anys = false
            for z in succs[b]
                q = scur.per[z]
                if q > 0
                    anys = true
                    if q < hi
                        hi = q
                    end
                end
            end
            nmo = (mine && lo <= hi) ? hi - lo + 1 : 0
            K = nmo + (anys ? 0 : 1)
            K <= 1 && continue
            t = 0
            if o > 0 && iseven(rnd())
                t = iseven(rnd()) ? o + 1 : o - 1
                (mine && t >= lo && t <= hi) || continue
            else
                kk = Int(rnd() % UInt64(K))
                t = kk < nmo ? lo + kk : 0
                if t == o
                    kk = mod(kk + 1 + Int(rnd() % UInt64(K - 1)), K)
                    t = kk < nmo ? lo + kk : 0
                end
            end
            t == o && continue
            (t > 0 && vidx[b, t] == 0) && continue
            dobj = (t > 0 ? NV[b, t] : 0.0) - (o > 0 ? NV[b, o] : 0.0)
            if o > 0
                dp += pen(o, scur.L6[o] - Tot[b], scur.L5[o] - Qo[b], scur.G2[o] - A2[b, o], scur.G3[o] - A3[b, o]) - pen(o, scur.L6[o], scur.L5[o], scur.G2[o], scur.G3[o])
            end
            if t > 0
                dp += pen(t, scur.L6[t] + Tot[b], scur.L5[t] + Qo[b], scur.G2[t] + A2[b, t], scur.G3[t] + A3[b, t]) - pen(t, scur.L6[t], scur.L5[t], scur.G2[t], scur.G3[t])
            end
            dz = dobj - lam * dp
            if dz >= 0.0 || urand() < exp(dz / temp)
                setp!(scur, b, t)
                moved = true
            end
        else
            a = 1 + Int(rnd() % UInt64(N))
            ta = scur.per[a]
            ta > 0 || continue
            b = 1 + Int(rnd() % UInt64(N))
            tb = scur.per[b]
            (tb > 0 && tb != ta) || continue
            (vidx[a, tb] > 0 && vidx[b, ta] > 0) || continue
            (insorted(b, preds[a]) || insorted(a, preds[b])) && continue
            precok(scur, a, tb) || continue
            precok(scur, b, ta) || continue
            dobj = NV[a, tb] + NV[b, ta] - NV[a, ta] - NV[b, tb]
            dp = pen(ta, scur.L6[ta] - Tot[a] + Tot[b], scur.L5[ta] - Qo[a] + Qo[b], scur.G2[ta] - A2[a, ta] + A2[b, ta], scur.G3[ta] - A3[a, ta] + A3[b, ta]) - pen(ta, scur.L6[ta], scur.L5[ta], scur.G2[ta], scur.G3[ta]) +
                 pen(tb, scur.L6[tb] - Tot[b] + Tot[a], scur.L5[tb] - Qo[b] + Qo[a], scur.G2[tb] - A2[b, tb] + A2[a, tb], scur.G3[tb] - A3[b, tb] + A3[a, tb]) - pen(tb, scur.L6[tb], scur.L5[tb], scur.G2[tb], scur.G3[tb])
            dz = dobj - lam * dp
            if dz >= 0.0 || urand() < exp(dz / temp)
                setp!(scur, a, tb)
                setp!(scur, b, ta)
                moved = true
            end
        end
        if moved
            scv += dobj
            scp += dp
            if scp < 1e-6 && scv > bestv + 1e-7
                candb = copystate(scur)
                rebuild!(candb)
                if fullfeas(candb)
                    cvv = objv(candb)
                    if cvv > bestv + 1e-9
                        best = candb
                        bestv = cvv
                        sasaves += 1
                    end
                end
            end
        end
    end
    ls2!(best, dead)
    rebuild!(best)
    if fullfeas(best)
        bestv = objv(best)
    else
        best = copystate(st0)
        bestv = v0
    end
    cur = copystate(best)
    curv = bestv
    lsstart = time()
    span = max(dead - lsstart, 1e-6)
    stall = 0
    nzv = ones(N)
    clus = Int[]
    betas = [0.0, 0.25, 0.5, 1.0]
    amps = [0.0, 0.05, 0.12, 0.25]
    it = 0
    nacc = 0
    while time() < dead
        it += 1
        cand = copystate(cur)
        kind = it % 3
        if kind == 0
            ta = 1 + Int(rnd() % UInt64(T))
            tb = min(T, ta + Int(rnd() % UInt64(2)))
            frac = (div(it, 3) % 2 == 0) ? 0.5 : 1.0
            for bb in 1:N
                qq = cand.per[bb]
                if qq >= ta && qq <= tb && urand() < frac
                    clear!(cand, bb)
                end
            end
        elseif kind == 1
            empty!(clus)
            ml = Int[bb for bb in 1:N if cur.per[bb] > 0]
            if !isempty(ml)
                seed = ml[1 + mod(div(it, 3) * 7 + Int(rnd() % UInt64(3)), length(ml))]
                push!(clus, seed)
                for y in preds[seed]
                    push!(clus, y)
                    for z in succs[y]
                        push!(clus, z)
                    end
                end
                for z in succs[seed]
                    push!(clus, z)
                end
                for bb in clus
                    clear!(cand, bb)
                end
            end
        else
            empty!(clus)
            seed = 1 + Int(rnd() % UInt64(N))
            push!(clus, seed)
            for y in preds[seed]
                push!(clus, y)
                for y2 in preds[y]
                    push!(clus, y2)
                end
                for z in succs[y]
                    push!(clus, z)
                end
            end
            for z in succs[seed]
                push!(clus, z)
            end
            for bb in clus
                clear!(cand, bb)
            end
        end
        repair!(cand)
        amp = amps[1 + Int(rnd() % UInt64(4))]
        for bb in 1:N
            nzv[bb] = 1.0 + amp * (2.0 * urand() - 1.0)
        end
        beta = betas[1 + div(it, 3) % 4]
        greedyfill!(cand, p, beta, dead, nzv)
        if fullfeas(cand)
            vv = objv(cand)
            fr = max(0.0, (dead - time()) / span)
            thr = 0.002 * abs(bestv) * fr
            if vv > curv + 1e-7
                ls2!(cand, dead)
                if fullfeas(cand)
                    cur = cand
                    curv = objv(cand)
                end
            elseif vv >= curv - thr
                cur = cand
                curv = vv
            end
        end
        if curv > bestv + 1e-7
            best = copystate(cur)
            bestv = curv
            nacc += 1
            stall = 0
        else
            stall += 1
            if stall >= 150
                cur = copystate(best)
                curv = bestv
                stall = 0
            end
        end
    end
    ls2!(best, finaldead)
    rebuild!(best)
    (fullfeas(best) && objv(best) > v0 + 1e-9) || return passthru
    vals = Float64[Float64(get(feasible_solution, vnames[i], 0.0)) for i in 1:nvar]
    for i in 1:nvar
        if bid[i] > 0
            vals[i] = 0.0
        end
    end
    for bb in 1:N
        tt = best.per[bb]
        if tt > 0 && vidx[bb, tt] > 0
            vals[vidx[bb, tt]] = 1.0
        end
    end
    gcheck(vals) || return passthru
    vars = Dict{String,Float64}()
    for i in 1:nvar
        vars[vnames[i]] = vals[i]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars,
        "diagnostics" => Dict{String,Any}("improved" => true, "iters" => it, "accepted" => nacc, "sa_iters" => saiter, "sa_saves" => sasaves, "obj" => sgn * objv(best)))
end