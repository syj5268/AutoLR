function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    model = lr.original.model
    allv = all_variables(model)
    nv = length(allv)
    vid = Dict{VariableRef,Int}()
    vname = Vector{String}(undef, nv)
    kind = zeros(Int, nv)
    vix = zeros(Int, nv, 3)
    kmap = Dict("Delta" => 1, "p" => 2, "v" => 3, "m" => 4, "e" => 5, "x" => 6, "r_after" => 7, "r_before" => 8)
    for (t, var) in enumerate(allv)
        vid[var] = t
        s = name(var)
        vname[t] = s
        br = findfirst(isequal('['), s)
        base = br === nothing ? s : s[1:br-1]
        kind[t] = get(kmap, base, 0)
        if br !== nothing
            z = 0
            cv = 0
            indig = false
            for ch in s[br:end]
                if isdigit(ch)
                    cv = cv * 10 + (ch - '0')
                    indig = true
                elseif indig
                    z += 1
                    if z <= 3
                        vix[t, z] = cv
                    end
                    cv = 0
                    indig = false
                end
            end
            if indig
                z += 1
                if z <= 3
                    vix[t, z] = cv
                end
            end
        end
    end
    name2id = Dict{String,Int}()
    for t in 1:nv
        name2id[vname[t]] = t
    end
    function getdims()
        xk = 0; xf = 0; xb = 0; xw = 0; xd = 0
        for t in 1:nv
            kd = kind[t]
            if kd == 1
                xk = max(xk, vix[t, 1]); xf = max(xf, vix[t, 2])
            elseif kd == 2
                xb = max(xb, vix[t, 1]); xw = max(xw, vix[t, 2])
            elseif kd == 3 || kd == 5
                xw = max(xw, vix[t, 1]); xd = max(xd, vix[t, 2])
            elseif kd == 4
                xw = max(xw, vix[t, 1])
            elseif kd == 6
                xb = max(xb, vix[t, 1])
            end
        end
        return (xk, xf, xb, xw, xd)
    end
    nK, nF, nB, nW, nD = getdims()
    DeltaId = zeros(Int, nK, nF); pId = zeros(Int, nB, nW); vId = zeros(Int, nW, nD)
    mId = zeros(Int, nW); eId = zeros(Int, nW, nD); xId = zeros(Int, nB, 3)
    raId = Dict{Tuple{Int,Int,Int},Int}(); rbId = Dict{Tuple{Int,Int,Int},Int}()
    for t in 1:nv
        kd = kind[t]; a1 = vix[t, 1]; a2 = vix[t, 2]; a3 = vix[t, 3]
        if kd == 1 && a1 >= 1 && a2 >= 1
            DeltaId[a1, a2] = t
        elseif kd == 2 && a1 >= 1 && a2 >= 1
            pId[a1, a2] = t
        elseif kd == 3 && a1 >= 1 && a2 >= 1
            vId[a1, a2] = t
        elseif kd == 4 && a1 >= 1
            mId[a1] = t
        elseif kd == 5 && a1 >= 1 && a2 >= 1
            eId[a1, a2] = t
        elseif kd == 6 && a1 >= 1 && 1 <= a2 <= 3
            xId[a1, a2] = t
        elseif kd == 7
            raId[(a1, a2, a3)] = t
        elseif kd == 8
            rbId[(a1, a2, a3)] = t
        end
    end
    objc = zeros(nv)
    ofun = objective_function(model)
    objconst = Float64(ofun.constant)
    for (var, c) in ofun.terms
        objc[vid[var]] += c
    end
    rIdx = Vector{Vector{Int}}(); rCoef = Vector{Vector{Float64}}(); rRhs = Float64[]; rSense = Int[]
    boxShip = zeros(Int, nB); boxDest = zeros(Int, nB); dockOf = zeros(Int, nW)
    q = zeros(nB, nW)
    A7 = zeros(nW, nD); B7 = zeros(nW, nD); C7 = zeros(nW, nD); has7 = falses(nW, nD)
    Lax = zeros(3); U = fill(NaN, nB, 3); ellc = fill(NaN, nB, 3)
    for (Ft, St) in list_of_constraint_types(model)
        Ft == AffExpr || continue
        ss = string(St)
        sense = occursin("EqualTo", ss) ? 0 : (occursin("LessThan", ss) ? 1 : (occursin("GreaterThan", ss) ? 2 : -1))
        sense < 0 && continue
        for cref in all_constraints(model, Ft, St)
            co = constraint_object(cref)
            fn = co.func
            rhs = Float64(normalized_rhs(cref)) - Float64(fn.constant)
            ids = Int[]; cs = Float64[]
            nDel = 0; nP = 0; nV = 0; nM = 0; nE = 0; nX = 0; nR = 0
            for (var, c) in fn.terms
                t = vid[var]
                push!(ids, t); push!(cs, Float64(c))
                kd = kind[t]
                if kd == 1
                    nDel += 1
                elseif kd == 2
                    nP += 1
                elseif kd == 3
                    nV += 1
                elseif kd == 4
                    nM += 1
                elseif kd == 5
                    nE += 1
                elseif kd == 6
                    nX += 1
                elseif kd == 7 || kd == 8
                    nR += 1
                end
            end
            push!(rIdx, ids); push!(rCoef, cs); push!(rRhs, rhs); push!(rSense, sense)
            nt = length(ids)
            if nDel == 1 && nP >= 1 && nV + nM + nE + nX + nR == 0
                kD = 0; fD = 0
                for z in 1:nt
                    if kind[ids[z]] == 1
                        kD = vix[ids[z], 1]; fD = vix[ids[z], 2]
                    end
                end
                for z in 1:nt
                    tt = ids[z]
                    if kind[tt] == 2
                        ib = vix[tt, 1]; wb = vix[tt, 2]
                        if ib >= 1 && wb >= 1
                            boxShip[ib] = kD
                            dockOf[wb] = fD
                        end
                    end
                end
            elseif nV == 1 && nP == 1 && nt == 2
                dq = 0; ib = 0
                for z in 1:2
                    tt = ids[z]
                    if kind[tt] == 3
                        dq = vix[tt, 2]
                    else
                        ib = vix[tt, 1]
                    end
                end
                if ib >= 1
                    boxDest[ib] = dq
                end
            elseif nM == 1 && nP == 1 && nt == 2
                cm = 0.0; cp = 0.0; wb = 0; ib = 0
                for z in 1:2
                    tt = ids[z]
                    if kind[tt] == 4
                        cm = cs[z]; wb = vix[tt, 1]
                    else
                        cp = cs[z]; ib = vix[tt, 1]
                    end
                end
                if cm != 0.0 && ib >= 1 && wb >= 1
                    q[ib, wb] = max(q[ib, wb], (rhs - cp) / cm)
                end
            elseif nM == 1 && nE == 1 && nP == 0 && nX == 0
                cm = 0.0; cvv = 0.0; ce = 0.0; wb = 0; dq = 0
                for z in 1:nt
                    tt = ids[z]
                    if kind[tt] == 4
                        cm = cs[z]
                    elseif kind[tt] == 3
                        cvv = cs[z]
                    elseif kind[tt] == 5
                        ce = cs[z]; wb = vix[tt, 1]; dq = vix[tt, 2]
                    end
                end
                rr = rhs
                if sense == 2
                    cm = -cm; cvv = -cvv; ce = -ce; rr = -rr
                end
                if ce < 0 && wb >= 1 && dq >= 1
                    A7[wb, dq] = cm / (-ce); B7[wb, dq] = cvv / (-ce); C7[wb, dq] = -rr / (-ce); has7[wb, dq] = true
                end
            elseif nX == 2 && nR == 1 && nt == 3
                cR = 0.0; ipos = 0; ax = 0
                for z in 1:nt
                    tt = ids[z]
                    if kind[tt] == 7 || kind[tt] == 8
                        cR = cs[z]
                    elseif cs[z] > 0
                        ipos = vix[tt, 1]; ax = vix[tt, 2]
                    end
                end
                if 1 <= ax <= 3 && cR > 0 && sense == 1
                    Lax[ax] = max(Lax[ax], cR)
                    if ipos >= 1
                        ellc[ipos, ax] = cR - rhs
                    end
                end
            elseif nX == 1 && nt == 1 && sense == 1 && cs[1] > 0
                tt = ids[1]; ib = vix[tt, 1]; ax = vix[tt, 2]
                if 1 <= ax <= 3 && ib >= 1
                    U[ib, ax] = isnan(U[ib, ax]) ? rhs / cs[1] : min(U[ib, ax], rhs / cs[1])
                end
            end
        end
    end
    for i in 1:nB
        if boxDest[i] == 0
            boxDest[i] = 1
        end
    end
    for w in 1:nW
        if dockOf[w] == 0 && nF >= 1
            dockOf[w] = min(nF, div((w - 1) * nF, nW) + 1)
        end
    end
    Wf = [[w for w in 1:nW if dockOf[w] == f] for f in 1:nF]
    for a in 1:3
        if Lax[a] <= 0
            mx = 0.0
            for i in 1:nB
                if !isnan(U[i, a])
                    mx = max(mx, U[i, a])
                end
            end
            Lax[a] = mx
        end
    end
    ell = zeros(nB, 3)
    for a in 1:3, i in 1:nB
        if !isnan(ellc[i, a])
            ell[i, a] = ellc[i, a]
        elseif !isnan(U[i, a])
            ell[i, a] = max(0.0, Lax[a] - U[i, a])
        end
    end
    shipBoxes = [Int[] for _ in 1:nK]
    for i in 1:nB
        if boxShip[i] >= 1
            push!(shipBoxes[boxShip[i]], i)
        end
    end
    Ka = [k for k in 1:nK if !isempty(shipBoxes[k])]
    cof = zeros(nK, nF)
    for k in 1:nK, f in 1:nF
        if DeltaId[k, f] > 0
            cof[k, f] = objc[DeltaId[k, f]]
        end
    end
    cfd = zeros(nW, nD); Re = zeros(nW, nD)
    for w in 1:nW, d in 1:nD
        if vId[w, d] > 0
            cfd[w, d] = objc[vId[w, d]]
        end
        if eId[w, d] > 0
            Re[w, d] = objc[eId[w, d]]
        end
    end
    cheapf = [argmin([cof[k, f] for f in 1:nF]) for k in 1:nK]
    vol = [ell[i, 1] * ell[i, 2] * ell[i, 3] for i in 1:nB]
    axord = sortperm(Lax, rev = true)
    perms = Vector{Vector{Int}}()
    for p1 in axord, p2 in axord, p3 in axord
        if p1 != p2 && p2 != p3 && p1 != p3
            push!(perms, [p1, p2, p3])
        end
    end
    packcache = Dict{Vector{Int},Union{Nothing,Matrix{Float64}}}()
    bincache = Dict{Tuple{Int,Int,Vector{Int}},Tuple{Vector{Float64},Vector{Vector{Vector{Int}}}}}()
    dockcache = Dict{Tuple{Int,Vector{Int}},Any}()
    function tcostm(w::Int, d::Int, mval::Float64)
        cst = d > 0 ? cfd[w, d] : 0.0
        for dd in 1:nD
            if has7[w, dd]
                ev = A7[w, dd] * mval + (dd == d ? B7[w, dd] : 0.0) + C7[w, dd]
                if ev > 0.0
                    cst += Re[w, dd] * ev
                end
            end
        end
        return cst
    end
    function mof(w::Int, bs::Vector{Int})
        mv = 0.0
        for i in bs
            mv = max(mv, q[i, w])
        end
        return mv
    end
    tcost(w::Int, d::Int, bs::Vector{Int}) = tcostm(w, d, mof(w, bs))
    function shelfpack(bs::Vector{Int}, ordr::Vector{Int}, pr::Vector{Int})
        n = length(bs)
        pos = zeros(n, 3)
        L1 = Lax[pr[1]]; L2 = Lax[pr[2]]; L3 = Lax[pr[3]]
        lz = Float64[]; ldep = Float64[]; lh = Float64[]
        rl = Int[]; ry = Float64[]; rh = Float64[]; ru = Float64[]
        used1 = 0.0
        tol = 1e-9
        for j in ordr
            i = bs[j]
            d1 = ell[i, pr[1]]; d2 = ell[i, pr[2]]; d3 = ell[i, pr[3]]
            if d1 > L1 + tol || d2 > L2 + tol || d3 > L3 + tol
                return nothing
            end
            placed = false
            for l in 1:length(lz)
                if d1 > ldep[l] + tol
                    continue
                end
                for r in 1:length(rl)
                    if rl[r] == l && d3 <= rh[r] + tol && ru[r] + d2 <= L2 + tol
                        pos[j, pr[1]] = lz[l]; pos[j, pr[2]] = ru[r]; pos[j, pr[3]] = ry[r]
                        ru[r] += d2
                        placed = true
                        break
                    end
                end
                if placed
                    break
                end
                if lh[l] + d3 <= L3 + tol
                    push!(rl, l); push!(ry, lh[l]); push!(rh, d3); push!(ru, d2)
                    pos[j, pr[1]] = lz[l]; pos[j, pr[2]] = 0.0; pos[j, pr[3]] = lh[l]
                    lh[l] += d3
                    placed = true
                    break
                end
            end
            if !placed
                if used1 + d1 <= L1 + tol
                    push!(lz, used1); push!(ldep, d1); push!(lh, d3)
                    push!(rl, length(lz)); push!(ry, 0.0); push!(rh, d3); push!(ru, d2)
                    pos[j, pr[1]] = used1; pos[j, pr[2]] = 0.0; pos[j, pr[3]] = 0.0
                    used1 += d1
                else
                    return nothing
                end
            end
        end
        return pos
    end
    function packset(bs::Vector{Int})
        if haskey(packcache, bs)
            return packcache[bs]
        end
        n = length(bs)
        res = nothing
        if n == 0
            res = zeros(0, 3)
        else
            tv = 0.0
            for i in bs
                tv += vol[i]
            end
            if tv <= Lax[1] * Lax[2] * Lax[3] * (1 + 1e-9) + 1e-9
                for pr in perms
                    for ov in 1:3
                        ordr = ov == 1 ? sortperm(bs, by = i -> (-ell[i, pr[1]], -ell[i, pr[3]], -ell[i, pr[2]], i)) : (ov == 2 ? sortperm(bs, by = i -> (-ell[i, pr[3]], -ell[i, pr[1]], -ell[i, pr[2]], i)) : sortperm(bs, by = i -> (-vol[i], i)))
                        ps = shelfpack(bs, ordr, pr)
                        if ps !== nothing
                            res = ps
                            break
                        end
                    end
                    if res !== nothing
                        break
                    end
                end
            end
        end
        if length(packcache) > 400000
            empty!(packcache)
        end
        packcache[copy(bs)] = res
        return res
    end
    function bintable(f::Int, d::Int, S::Vector{Int})
        if haskey(bincache, (f, d, S))
            return bincache[(f, d, S)]
        end
        Wl = Wf[f]
        nWf = length(Wl)
        n = length(S)
        maxb = min(n, nWf)
        costs = fill(Inf, maxb)
        parts = [Vector{Vector{Int}}() for _ in 1:maxb]
        if maxb == 0
            bincache[(f, d, copy(S))] = (costs, parts)
            return (costs, parts)
        end
        w0 = Wl[1]
        Ss = sort(S, by = i -> (-q[i, w0], boxShip[i], -vol[i], i))
        segc = fill(Inf, n, n)
        for s in 1:n
            for t in s:n
                if packset(sort(Ss[s:t])) === nothing
                    break
                end
                segc[s, t] = tcostm(w0, d, max(0.0, q[Ss[s], w0]))
            end
        end
        dp = fill(Inf, n + 1, maxb + 1)
        pv = zeros(Int, n + 1, maxb + 1)
        dp[1, 1] = 0.0
        for t in 1:n
            for b in 1:maxb
                for s in 1:t
                    if dp[s, b] < Inf && segc[s, t] < Inf
                        val = dp[s, b] + segc[s, t]
                        if val < dp[t + 1, b + 1] - 1e-12
                            dp[t + 1, b + 1] = val
                            pv[t + 1, b + 1] = s
                        end
                    end
                end
            end
        end
        for b in 1:maxb
            if dp[n + 1, b + 1] < Inf
                costs[b] = dp[n + 1, b + 1]
                pp = Vector{Vector{Int}}()
                tt = n; bb = b
                while tt > 0
                    s0 = pv[tt + 1, bb + 1]
                    push!(pp, sort(Ss[s0:tt]))
                    tt = s0 - 1; bb -= 1
                end
                parts[b] = pp
            end
        end
        for ov in 1:2
            ordr = ov == 1 ? sort(S, by = i -> (-vol[i], i)) : Ss
            bins = Vector{Vector{Int}}()
            okf = true
            for i in ordr
                put = false
                for bi in 1:length(bins)
                    cand = sort(vcat(bins[bi], [i]))
                    if packset(cand) !== nothing
                        bins[bi] = cand
                        put = true
                        break
                    end
                end
                if !put
                    if packset([i]) === nothing
                        okf = false
                        break
                    end
                    push!(bins, [i])
                end
            end
            nb = length(bins)
            if okf && nb >= 1 && nb <= maxb
                cst = 0.0
                for bn in bins
                    cst += tcost(w0, d, bn)
                end
                if cst < costs[nb] - 1e-12
                    costs[nb] = cst
                    parts[nb] = bins
                end
            end
        end
        bincache[(f, d, copy(S))] = (costs, parts)
        return (costs, parts)
    end
    function dockcost(f::Int, ships::Vector{Int})
        if haskey(dockcache, (f, ships))
            return dockcache[(f, ships)]
        end
        nWf = length(Wf[f])
        byd = [Int[] for _ in 1:nD]
        for k in ships
            for i in shipBoxes[k]
                push!(byd[boxDest[i]], i)
            end
        end
        dpc = fill(Inf, nWf + 1)
        dpc[1] = 0.0
        stg_d = Int[]; stg_p = Vector{Vector{Vector{Vector{Int}}}}(); stg_nb = Vector{Vector{Int}}()
        for d in 1:nD
            isempty(byd[d]) && continue
            sort!(byd[d])
            cs, ps = bintable(f, d, byd[d])
            ndp = fill(Inf, nWf + 1); nbv = zeros(Int, nWf + 1)
            for c0 in 0:nWf
                dpc[c0 + 1] < Inf || continue
                for b in 1:length(cs)
                    if cs[b] < Inf && c0 + b <= nWf
                        val = dpc[c0 + 1] + cs[b]
                        if val < ndp[c0 + b + 1] - 1e-12
                            ndp[c0 + b + 1] = val
                            nbv[c0 + b + 1] = b
                        end
                    end
                end
            end
            push!(stg_d, d); push!(stg_p, ps); push!(stg_nb, nbv)
            dpc = ndp
        end
        bestc = minimum(dpc)
        res = (Inf, nothing)
        if bestc < Inf
            cc = argmin(dpc) - 1
            bins = Tuple{Int,Vector{Int}}[]
            for z in length(stg_d):-1:1
                b = stg_nb[z][cc + 1]
                for bn in stg_p[z][b]
                    push!(bins, (stg_d[z], bn))
                end
                cc -= b
            end
            res = (bestc, bins)
        end
        dockcache[(f, copy(ships))] = res
        return res
    end
    function evalassign(asg::Vector{Int})
        tot = 0.0
        for k in Ka
            if asg[k] > 0
                tot += cof[k, asg[k]]
            end
        end
        for f in 1:nF
            sh = Int[]
            for k in Ka
                if asg[k] == f
                    push!(sh, k)
                end
            end
            dc = dockcost(f, sh)
            if dc[1] == Inf
                return Inf
            end
            tot += dc[1]
        end
        return tot
    end
    function assignbins!(B, D, Pp, f::Int, bins)
        Wl = Wf[f]
        isempty(bins) && return true
        isempty(Wl) && return false
        w0 = Wl[1]
        ordb = sort(collect(1:length(bins)), by = z -> (-mof(w0, bins[z][2]), z))
        free = copy(Wl)
        for z in ordb
            d = bins[z][1]; bn = bins[z][2]
            bw = 0; bc = Inf
            for w in free
                cc = tcost(w, d, bn) - tcostm(w, 0, 0.0)
                if cc < bc - 1e-12
                    bc = cc; bw = w
                end
            end
            bw == 0 && return false
            ps = packset(bn)
            ps === nothing && return false
            B[bw] = copy(bn); D[bw] = d; Pp[bw] = ps
            filter!(x -> x != bw, free)
        end
        return true
    end
    function buildvals(sd::Vector{Int}, B, D, Pp)
        vals = zeros(nv)
        for k in 1:nK
            f = sd[k]
            if f >= 1 && DeltaId[k, f] > 0
                vals[DeltaId[k, f]] = 1.0
            end
        end
        for w in 1:nW
            bs = B[w]
            nb = length(bs)
            mv = mof(w, bs)
            if mId[w] > 0
                vals[mId[w]] = mv
            end
            dw = nb > 0 ? D[w] : 0
            if dw > 0 && vId[w, dw] > 0
                vals[vId[w, dw]] = 1.0
            end
            for dd in 1:nD
                if has7[w, dd] && eId[w, dd] > 0
                    ev = A7[w, dd] * mv + (dd == dw ? B7[w, dd] : 0.0) + C7[w, dd]
                    vals[eId[w, dd]] = max(0.0, ev)
                end
            end
            nb == 0 && continue
            P = Pp[w]
            for j in 1:nb
                i = bs[j]
                if pId[i, w] > 0
                    vals[pId[i, w]] = 1.0
                end
                for a in 1:3
                    xv = max(0.0, P[j, a])
                    if !isnan(U[i, a])
                        xv = min(xv, U[i, a])
                    end
                    if xId[i, a] > 0
                        vals[xId[i, a]] = xv
                    end
                end
            end
            for j1 in 1:nb, j2 in (j1 + 1):nb
                i = bs[j1]; j = bs[j2]
                for a in 1:3
                    if P[j1, a] + ell[i, a] <= P[j2, a] + 1e-7
                        id = get(rbId, (i, j, a), 0)
                        id > 0 && (vals[id] = 1.0)
                        break
                    elseif P[j2, a] + ell[j, a] <= P[j1, a] + 1e-7
                        id = get(raId, (i, j, a), 0)
                        id > 0 && (vals[id] = 1.0)
                        break
                    end
                end
            end
        end
        return vals
    end
    function checkvals(vals::Vector{Float64})
        maxv = 0.0
        for r in 1:length(rRhs)
            s = 0.0
            ids = rIdx[r]; cs = rCoef[r]
            for z in 1:length(ids)
                s += cs[z] * vals[ids[z]]
            end
            sn = rSense[r]; rh = rRhs[r]
            viol = sn == 0 ? abs(s - rh) : (sn == 1 ? s - rh : rh - s)
            maxv = max(maxv, viol)
        end
        return maxv
    end
    gEnumDeadline = t0 + 0.45 * budget
    gBestVal = Inf
    gBestAsg = zeros(Int, nK)
    gNeval = 0
    gAsg0 = zeros(Int, nK)
    for k in Ka
        gAsg0[k] = cheapf[k]
    end
    gv0 = evalassign(gAsg0)
    if gv0 < gBestVal
        gBestVal = gv0
        gBestAsg = copy(gAsg0)
    end
    gOrdK = sort(Ka, by = k -> (-length(shipBoxes[k]), k))
    gBeam = [zeros(Int, nK)]
    for k in gOrdK
        cands = Vector{Vector{Int}}(); scs = Float64[]
        for st in gBeam, f in 1:nF
            ns = copy(st); ns[k] = f
            sc = evalassign(ns)
            if sc < Inf
                push!(cands, ns); push!(scs, sc)
            end
        end
        if isempty(cands)
            gBeam = Vector{Vector{Int}}()
            break
        end
        pr = sortperm(scs)
        wd = time() > gEnumDeadline ? 1 : 30
        gBeam = cands[pr[1:min(wd, length(pr))]]
    end
    for st in gBeam
        if all(k -> st[k] > 0, Ka)
            sv = evalassign(st)
            if sv < gBestVal - 1e-9
                gBestVal = sv
                gBestAsg = copy(st)
            end
        end
    end
    gNKa = length(Ka)
    if nF >= 1 && Float64(nF)^gNKa <= 3.0e5 && time() < gEnumDeadline
        gDigs = ones(Int, gNKa)
        while true
            asg = zeros(Int, nK)
            for z in 1:gNKa
                asg[Ka[z]] = gDigs[z]
            end
            sv = evalassign(asg)
            gNeval += 1
            if sv < gBestVal - 1e-9
                gBestVal = sv
                gBestAsg = asg
            end
            zz = 1
            while zz <= gNKa && gDigs[zz] == nF
                gDigs[zz] = 1
                zz += 1
            end
            zz > gNKa && break
            gDigs[zz] += 1
            time() > gEnumDeadline && break
        end
    end
    gSD = copy(gBestAsg)
    for k in 1:nK
        if gSD[k] == 0
            gSD[k] = cheapf[k]
        end
    end
    gTB = [Int[] for _ in 1:nW]; gTD = zeros(Int, nW); gTP = [zeros(0, 3) for _ in 1:nW]
    gOK = gBestVal < Inf
    if gOK
        for f in 1:nF
            sh = [k for k in Ka if gSD[k] == f]
            dc = dockcost(f, sh)
            if dc[2] === nothing || !assignbins!(gTB, gTD, gTP, f, dc[2])
                gOK = false
                break
            end
        end
    end
    gVals = gOK ? buildvals(gSD, gTB, gTD, gTP) : zeros(nv)
    gViol = gOK ? checkvals(gVals) : Inf
    gUsedFallback = false
    if gViol > 1e-6
        gFSD = zeros(Int, nK)
        gUsedT = zeros(Int, nF)
        for k in gOrdK
            nbk = length(shipBoxes[k])
            fs = sort(collect(1:nF), by = ff -> (cof[k, ff], ff))
            ch = fs[1]
            for ff in fs
                if gUsedT[ff] + nbk <= length(Wf[ff])
                    ch = ff
                    break
                end
            end
            gFSD[k] = ch
            gUsedT[ch] += nbk
        end
        for k in 1:nK
            if gFSD[k] == 0
                gFSD[k] = cheapf[k]
            end
        end
        gFTB = [Int[] for _ in 1:nW]; gFTD = zeros(Int, nW); gFTP = [zeros(0, 3) for _ in 1:nW]
        for f in 1:nF
            fw = copy(Wf[f])
            isempty(fw) && continue
            ptr = 0
            for i in 1:nB
                if boxShip[i] >= 1 && gFSD[boxShip[i]] == f
                    ptr += 1
                    ptr <= length(fw) || continue
                    w = fw[ptr]
                    gFTB[w] = [i]; gFTD[w] = boxDest[i]
                    pk = packset([i])
                    gFTP[w] = pk === nothing ? zeros(1, 3) : pk
                end
            end
        end
        gFV = buildvals(gFSD, gFTB, gFTD, gFTP)
        gFViol = checkvals(gFV)
        if gFViol < gViol
            gVals = gFV
            gViol = gFViol
            gUsedFallback = true
        end
    end
    gOut = Dict{String,Float64}()
    for nmv in lr.original.variable_names
        tt = get(name2id, nmv, 0)
        gOut[nmv] = tt > 0 ? gVals[tt] : 0.0
    end
    gObj = objconst + sum(objc .* gVals)
    return Dict{String,Any}("method" => "agent_generated", "variables" => gOut, "diagnostics" => Dict{String,Any}("obj" => gObj, "viol" => min(gViol, 1e9), "neval" => gNeval, "fallback" => gUsedFallback, "elapsed" => time() - t0))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    model = lr.original.model
    allv = all_variables(model)
    nv = length(allv)
    vid = Dict{VariableRef,Int}()
    vname = Vector{String}(undef, nv)
    kind = zeros(Int, nv)
    vix = zeros(Int, nv, 3)
    kmap = Dict("Delta" => 1, "p" => 2, "v" => 3, "m" => 4, "e" => 5, "x" => 6, "r_after" => 7, "r_before" => 8)
    for (t, var) in enumerate(allv)
        vid[var] = t
        s = name(var)
        vname[t] = s
        br = findfirst(isequal('['), s)
        base = br === nothing ? s : s[1:br-1]
        kind[t] = get(kmap, base, 0)
        if br !== nothing
            z = 0
            cv = 0
            indig = false
            for ch in s[br:end]
                if isdigit(ch)
                    cv = cv * 10 + (ch - '0')
                    indig = true
                elseif indig
                    z += 1
                    if z <= 3
                        vix[t, z] = cv
                    end
                    cv = 0
                    indig = false
                end
            end
            if indig
                z += 1
                if z <= 3
                    vix[t, z] = cv
                end
            end
        end
    end
    function getdims()
        xk = 0; xf = 0; xb = 0; xw = 0; xd = 0
        for t in 1:nv
            kd = kind[t]
            if kd == 1
                xk = max(xk, vix[t, 1]); xf = max(xf, vix[t, 2])
            elseif kd == 2
                xb = max(xb, vix[t, 1]); xw = max(xw, vix[t, 2])
            elseif kd == 3 || kd == 5
                xw = max(xw, vix[t, 1]); xd = max(xd, vix[t, 2])
            elseif kd == 4
                xw = max(xw, vix[t, 1])
            elseif kd == 6
                xb = max(xb, vix[t, 1])
            end
        end
        return (xk, xf, xb, xw, xd)
    end
    nK, nF, nB, nW, nD = getdims()
    DeltaId = zeros(Int, nK, nF); pId = zeros(Int, nB, nW); vId = zeros(Int, nW, nD)
    mId = zeros(Int, nW); eId = zeros(Int, nW, nD); xId = zeros(Int, nB, 3)
    raId = Dict{Tuple{Int,Int,Int},Int}(); rbId = Dict{Tuple{Int,Int,Int},Int}()
    for t in 1:nv
        kd = kind[t]; a1 = vix[t, 1]; a2 = vix[t, 2]; a3 = vix[t, 3]
        if kd == 1 && a1 >= 1 && a2 >= 1
            DeltaId[a1, a2] = t
        elseif kd == 2 && a1 >= 1 && a2 >= 1
            pId[a1, a2] = t
        elseif kd == 3 && a1 >= 1 && a2 >= 1
            vId[a1, a2] = t
        elseif kd == 4 && a1 >= 1
            mId[a1] = t
        elseif kd == 5 && a1 >= 1 && a2 >= 1
            eId[a1, a2] = t
        elseif kd == 6 && a1 >= 1 && 1 <= a2 <= 3
            xId[a1, a2] = t
        elseif kd == 7
            raId[(a1, a2, a3)] = t
        elseif kd == 8
            rbId[(a1, a2, a3)] = t
        end
    end
    objc = zeros(nv)
    ofun = objective_function(model)
    objconst = Float64(ofun.constant)
    for (var, c) in ofun.terms
        objc[vid[var]] += c
    end
    rIdx = Vector{Vector{Int}}(); rCoef = Vector{Vector{Float64}}(); rRhs = Float64[]; rSense = Int[]
    boxShip = zeros(Int, nB); boxDest = zeros(Int, nB); dockOf = zeros(Int, nW)
    q = zeros(nB, nW)
    A7 = zeros(nW, nD); B7 = zeros(nW, nD); C7 = zeros(nW, nD); has7 = falses(nW, nD)
    Lax = zeros(3); U = fill(NaN, nB, 3); ellc = fill(NaN, nB, 3)
    for (Ft, St) in list_of_constraint_types(model)
        Ft == AffExpr || continue
        ss = string(St)
        sense = occursin("EqualTo", ss) ? 0 : (occursin("LessThan", ss) ? 1 : (occursin("GreaterThan", ss) ? 2 : -1))
        sense < 0 && continue
        for cref in all_constraints(model, Ft, St)
            co = constraint_object(cref)
            fn = co.func
            rhs = Float64(normalized_rhs(cref)) - Float64(fn.constant)
            ids = Int[]; cs = Float64[]
            nDel = 0; nP = 0; nV = 0; nM = 0; nE = 0; nX = 0; nR = 0
            for (var, c) in fn.terms
                t = vid[var]
                push!(ids, t); push!(cs, Float64(c))
                kd = kind[t]
                if kd == 1
                    nDel += 1
                elseif kd == 2
                    nP += 1
                elseif kd == 3
                    nV += 1
                elseif kd == 4
                    nM += 1
                elseif kd == 5
                    nE += 1
                elseif kd == 6
                    nX += 1
                elseif kd == 7 || kd == 8
                    nR += 1
                end
            end
            push!(rIdx, ids); push!(rCoef, cs); push!(rRhs, rhs); push!(rSense, sense)
            nt = length(ids)
            if nDel == 1 && nP >= 1 && nV + nM + nE + nX + nR == 0
                kD = 0; fD = 0
                for z in 1:nt
                    if kind[ids[z]] == 1
                        kD = vix[ids[z], 1]; fD = vix[ids[z], 2]
                    end
                end
                for z in 1:nt
                    tt = ids[z]
                    if kind[tt] == 2
                        ib = vix[tt, 1]; wb = vix[tt, 2]
                        if ib >= 1 && wb >= 1
                            boxShip[ib] = kD
                            dockOf[wb] = fD
                        end
                    end
                end
            elseif nV == 1 && nP == 1 && nt == 2
                dq = 0; ib = 0
                for z in 1:2
                    tt = ids[z]
                    if kind[tt] == 3
                        dq = vix[tt, 2]
                    else
                        ib = vix[tt, 1]
                    end
                end
                if ib >= 1
                    boxDest[ib] = dq
                end
            elseif nM == 1 && nP == 1 && nt == 2
                cm = 0.0; cp = 0.0; wb = 0; ib = 0
                for z in 1:2
                    tt = ids[z]
                    if kind[tt] == 4
                        cm = cs[z]; wb = vix[tt, 1]
                    else
                        cp = cs[z]; ib = vix[tt, 1]
                    end
                end
                if cm != 0.0 && ib >= 1 && wb >= 1
                    q[ib, wb] = max(q[ib, wb], (rhs - cp) / cm)
                end
            elseif nM == 1 && nE == 1 && nP == 0 && nX == 0
                cm = 0.0; cvv = 0.0; ce = 0.0; wb = 0; dq = 0
                for z in 1:nt
                    tt = ids[z]
                    if kind[tt] == 4
                        cm = cs[z]
                    elseif kind[tt] == 3
                        cvv = cs[z]
                    elseif kind[tt] == 5
                        ce = cs[z]; wb = vix[tt, 1]; dq = vix[tt, 2]
                    end
                end
                rr = rhs
                if sense == 2
                    cm = -cm; cvv = -cvv; ce = -ce; rr = -rr
                end
                if ce < 0 && wb >= 1 && dq >= 1
                    A7[wb, dq] = cm / (-ce); B7[wb, dq] = cvv / (-ce); C7[wb, dq] = -rr / (-ce); has7[wb, dq] = true
                end
            elseif nX == 2 && nR == 1 && nt == 3
                cR = 0.0; ipos = 0; ax = 0
                for z in 1:nt
                    tt = ids[z]
                    if kind[tt] == 7 || kind[tt] == 8
                        cR = cs[z]
                    elseif cs[z] > 0
                        ipos = vix[tt, 1]; ax = vix[tt, 2]
                    end
                end
                if 1 <= ax <= 3 && cR > 0 && sense == 1
                    Lax[ax] = max(Lax[ax], cR)
                    if ipos >= 1
                        ellc[ipos, ax] = cR - rhs
                    end
                end
            elseif nX == 1 && nt == 1 && sense == 1 && cs[1] > 0
                tt = ids[1]; ib = vix[tt, 1]; ax = vix[tt, 2]
                if 1 <= ax <= 3 && ib >= 1
                    U[ib, ax] = isnan(U[ib, ax]) ? rhs / cs[1] : min(U[ib, ax], rhs / cs[1])
                end
            end
        end
    end
    for i in 1:nB
        if boxDest[i] == 0
            boxDest[i] = 1
        end
    end
    for w in 1:nW
        if dockOf[w] == 0 && nF >= 1
            dockOf[w] = min(nF, div((w - 1) * nF, nW) + 1)
        end
    end
    Wf = [[w for w in 1:nW if dockOf[w] == f] for f in 1:nF]
    for a in 1:3
        if Lax[a] <= 0
            mx = 0.0
            for i in 1:nB
                if !isnan(U[i, a])
                    mx = max(mx, U[i, a])
                end
            end
            Lax[a] = mx
        end
    end
    ell = zeros(nB, 3)
    for a in 1:3, i in 1:nB
        if !isnan(ellc[i, a])
            ell[i, a] = ellc[i, a]
        elseif !isnan(U[i, a])
            ell[i, a] = max(0.0, Lax[a] - U[i, a])
        end
    end
    shipBoxes = [Int[] for _ in 1:nK]
    for i in 1:nB
        if boxShip[i] >= 1
            push!(shipBoxes[boxShip[i]], i)
        end
    end
    Ka = [k for k in 1:nK if !isempty(shipBoxes[k])]
    cof = zeros(nK, nF)
    for k in 1:nK, f in 1:nF
        if DeltaId[k, f] > 0
            cof[k, f] = objc[DeltaId[k, f]]
        end
    end
    cfd = zeros(nW, nD); Re = zeros(nW, nD)
    for w in 1:nW, d in 1:nD
        if vId[w, d] > 0
            cfd[w, d] = objc[vId[w, d]]
        end
        if eId[w, d] > 0
            Re[w, d] = objc[eId[w, d]]
        end
    end
    cheapf = [argmin([cof[k, f] for f in 1:nF]) for k in 1:nK]
    vol = [ell[i, 1] * ell[i, 2] * ell[i, 3] for i in 1:nB]
    axord = sortperm(Lax, rev = true)
    perms = Vector{Vector{Int}}()
    for p1 in axord, p2 in axord, p3 in axord
        if p1 != p2 && p2 != p3 && p1 != p3
            push!(perms, [p1, p2, p3])
        end
    end
    packcache = Dict{Vector{Int},Union{Nothing,Matrix{Float64}}}()
    bincache = Dict{Tuple{Int,Int,Vector{Int}},Tuple{Vector{Float64},Vector{Vector{Vector{Int}}}}}()
    dockcache = Dict{Tuple{Int,Vector{Int}},Any}()
    function tcostm(w::Int, d::Int, mval::Float64)
        cst = d > 0 ? cfd[w, d] : 0.0
        for dd in 1:nD
            if has7[w, dd]
                ev = A7[w, dd] * mval + (dd == d ? B7[w, dd] : 0.0) + C7[w, dd]
                if ev > 0.0
                    cst += Re[w, dd] * ev
                end
            end
        end
        return cst
    end
    function mof(w::Int, bs::Vector{Int})
        mv = 0.0
        for i in bs
            mv = max(mv, q[i, w])
        end
        return mv
    end
    tcost(w::Int, d::Int, bs::Vector{Int}) = tcostm(w, d, mof(w, bs))
    function shelfpack(bs::Vector{Int}, ordr::Vector{Int}, pr::Vector{Int})
        n = length(bs)
        pos = zeros(n, 3)
        L1 = Lax[pr[1]]; L2 = Lax[pr[2]]; L3 = Lax[pr[3]]
        lz = Float64[]; ldep = Float64[]; lh = Float64[]
        rl = Int[]; ry = Float64[]; rh = Float64[]; ru = Float64[]
        used1 = 0.0
        tol = 1e-9
        for j in ordr
            i = bs[j]
            d1 = ell[i, pr[1]]; d2 = ell[i, pr[2]]; d3 = ell[i, pr[3]]
            if d1 > L1 + tol || d2 > L2 + tol || d3 > L3 + tol
                return nothing
            end
            placed = false
            for l in 1:length(lz)
                if d1 > ldep[l] + tol
                    continue
                end
                for r in 1:length(rl)
                    if rl[r] == l && d3 <= rh[r] + tol && ru[r] + d2 <= L2 + tol
                        pos[j, pr[1]] = lz[l]; pos[j, pr[2]] = ru[r]; pos[j, pr[3]] = ry[r]
                        ru[r] += d2
                        placed = true
                        break
                    end
                end
                if placed
                    break
                end
                if lh[l] + d3 <= L3 + tol
                    push!(rl, l); push!(ry, lh[l]); push!(rh, d3); push!(ru, d2)
                    pos[j, pr[1]] = lz[l]; pos[j, pr[2]] = 0.0; pos[j, pr[3]] = lh[l]
                    lh[l] += d3
                    placed = true
                    break
                end
            end
            if !placed
                if used1 + d1 <= L1 + tol
                    push!(lz, used1); push!(ldep, d1); push!(lh, d3)
                    push!(rl, length(lz)); push!(ry, 0.0); push!(rh, d3); push!(ru, d2)
                    pos[j, pr[1]] = used1; pos[j, pr[2]] = 0.0; pos[j, pr[3]] = 0.0
                    used1 += d1
                else
                    return nothing
                end
            end
        end
        return pos
    end
    function packset(bs::Vector{Int})
        if haskey(packcache, bs)
            return packcache[bs]
        end
        n = length(bs)
        res = nothing
        if n == 0
            res = zeros(0, 3)
        else
            tv = 0.0
            for i in bs
                tv += vol[i]
            end
            if tv <= Lax[1] * Lax[2] * Lax[3] * (1 + 1e-9) + 1e-9
                for pr in perms
                    for ov in 1:3
                        ordr = ov == 1 ? sortperm(bs, by = i -> (-ell[i, pr[1]], -ell[i, pr[3]], -ell[i, pr[2]], i)) : (ov == 2 ? sortperm(bs, by = i -> (-ell[i, pr[3]], -ell[i, pr[1]], -ell[i, pr[2]], i)) : sortperm(bs, by = i -> (-vol[i], i)))
                        ps = shelfpack(bs, ordr, pr)
                        if ps !== nothing
                            res = ps
                            break
                        end
                    end
                    if res !== nothing
                        break
                    end
                end
            end
        end
        if length(packcache) > 400000
            empty!(packcache)
        end
        packcache[copy(bs)] = res
        return res
    end
    function bintable(f::Int, d::Int, S::Vector{Int})
        if haskey(bincache, (f, d, S))
            return bincache[(f, d, S)]
        end
        Wl = Wf[f]
        nWf = length(Wl)
        n = length(S)
        maxb = min(n, nWf)
        costs = fill(Inf, maxb)
        parts = [Vector{Vector{Int}}() for _ in 1:maxb]
        if maxb == 0
            bincache[(f, d, copy(S))] = (costs, parts)
            return (costs, parts)
        end
        w0 = Wl[1]
        Ss = sort(S, by = i -> (-q[i, w0], boxShip[i], -vol[i], i))
        segc = fill(Inf, n, n)
        for s in 1:n
            for t in s:n
                if packset(sort(Ss[s:t])) === nothing
                    break
                end
                segc[s, t] = tcostm(w0, d, max(0.0, q[Ss[s], w0]))
            end
        end
        dp = fill(Inf, n + 1, maxb + 1)
        pv = zeros(Int, n + 1, maxb + 1)
        dp[1, 1] = 0.0
        for t in 1:n
            for b in 1:maxb
                for s in 1:t
                    if dp[s, b] < Inf && segc[s, t] < Inf
                        val = dp[s, b] + segc[s, t]
                        if val < dp[t + 1, b + 1] - 1e-12
                            dp[t + 1, b + 1] = val
                            pv[t + 1, b + 1] = s
                        end
                    end
                end
            end
        end
        for b in 1:maxb
            if dp[n + 1, b + 1] < Inf
                costs[b] = dp[n + 1, b + 1]
                pp = Vector{Vector{Int}}()
                tt = n; bb = b
                while tt > 0
                    s0 = pv[tt + 1, bb + 1]
                    push!(pp, sort(Ss[s0:tt]))
                    tt = s0 - 1; bb -= 1
                end
                parts[b] = pp
            end
        end
        for ov in 1:2
            ordr = ov == 1 ? sort(S, by = i -> (-vol[i], i)) : Ss
            bins = Vector{Vector{Int}}()
            okf = true
            for i in ordr
                put = false
                for bi in 1:length(bins)
                    cand = sort(vcat(bins[bi], [i]))
                    if packset(cand) !== nothing
                        bins[bi] = cand
                        put = true
                        break
                    end
                end
                if !put
                    if packset([i]) === nothing
                        okf = false
                        break
                    end
                    push!(bins, [i])
                end
            end
            nb = length(bins)
            if okf && nb >= 1 && nb <= maxb
                cst = 0.0
                for bn in bins
                    cst += tcost(w0, d, bn)
                end
                if cst < costs[nb] - 1e-12
                    costs[nb] = cst
                    parts[nb] = bins
                end
            end
        end
        bincache[(f, d, copy(S))] = (costs, parts)
        return (costs, parts)
    end
    function dockcost(f::Int, ships::Vector{Int})
        if haskey(dockcache, (f, ships))
            return dockcache[(f, ships)]
        end
        nWf = length(Wf[f])
        byd = [Int[] for _ in 1:nD]
        for k in ships
            for i in shipBoxes[k]
                push!(byd[boxDest[i]], i)
            end
        end
        dpc = fill(Inf, nWf + 1)
        dpc[1] = 0.0
        stg_d = Int[]; stg_p = Vector{Vector{Vector{Vector{Int}}}}(); stg_nb = Vector{Vector{Int}}()
        for d in 1:nD
            isempty(byd[d]) && continue
            sort!(byd[d])
            cs, ps = bintable(f, d, byd[d])
            ndp = fill(Inf, nWf + 1); nbv = zeros(Int, nWf + 1)
            for c0 in 0:nWf
                dpc[c0 + 1] < Inf || continue
                for b in 1:length(cs)
                    if cs[b] < Inf && c0 + b <= nWf
                        val = dpc[c0 + 1] + cs[b]
                        if val < ndp[c0 + b + 1] - 1e-12
                            ndp[c0 + b + 1] = val
                            nbv[c0 + b + 1] = b
                        end
                    end
                end
            end
            push!(stg_d, d); push!(stg_p, ps); push!(stg_nb, nbv)
            dpc = ndp
        end
        bestc = minimum(dpc)
        res = (Inf, nothing)
        if bestc < Inf
            cc = argmin(dpc) - 1
            bins = Tuple{Int,Vector{Int}}[]
            for z in length(stg_d):-1:1
                b = stg_nb[z][cc + 1]
                for bn in stg_p[z][b]
                    push!(bins, (stg_d[z], bn))
                end
                cc -= b
            end
            res = (bestc, bins)
        end
        dockcache[(f, copy(ships))] = res
        return res
    end
    function assignbins!(B, D, Pp, f::Int, bins)
        Wl = Wf[f]
        isempty(bins) && return true
        isempty(Wl) && return false
        w0 = Wl[1]
        ordb = sort(collect(1:length(bins)), by = z -> (-mof(w0, bins[z][2]), z))
        free = copy(Wl)
        for z in ordb
            d = bins[z][1]; bn = bins[z][2]
            bw = 0; bc = Inf
            for w in free
                cc = tcost(w, d, bn) - tcostm(w, 0, 0.0)
                if cc < bc - 1e-12
                    bc = cc; bw = w
                end
            end
            bw == 0 && return false
            ps = packset(bn)
            ps === nothing && return false
            B[bw] = copy(bn); D[bw] = d; Pp[bw] = ps
            filter!(x -> x != bw, free)
        end
        return true
    end
    function buildvals(sd::Vector{Int}, B, D, Pp)
        vals = zeros(nv)
        for k in 1:nK
            f = sd[k]
            if f >= 1 && DeltaId[k, f] > 0
                vals[DeltaId[k, f]] = 1.0
            end
        end
        for w in 1:nW
            bs = B[w]
            nb = length(bs)
            mv = mof(w, bs)
            if mId[w] > 0
                vals[mId[w]] = mv
            end
            dw = nb > 0 ? D[w] : 0
            if dw > 0 && vId[w, dw] > 0
                vals[vId[w, dw]] = 1.0
            end
            for dd in 1:nD
                if has7[w, dd] && eId[w, dd] > 0
                    ev = A7[w, dd] * mv + (dd == dw ? B7[w, dd] : 0.0) + C7[w, dd]
                    vals[eId[w, dd]] = max(0.0, ev)
                end
            end
            nb == 0 && continue
            P = Pp[w]
            for j in 1:nb
                i = bs[j]
                if pId[i, w] > 0
                    vals[pId[i, w]] = 1.0
                end
                for a in 1:3
                    xv = max(0.0, P[j, a])
                    if !isnan(U[i, a])
                        xv = min(xv, U[i, a])
                    end
                    if xId[i, a] > 0
                        vals[xId[i, a]] = xv
                    end
                end
            end
            for j1 in 1:nb, j2 in (j1 + 1):nb
                i = bs[j1]; j = bs[j2]
                for a in 1:3
                    if P[j1, a] + ell[i, a] <= P[j2, a] + 1e-7
                        id = get(rbId, (i, j, a), 0)
                        id > 0 && (vals[id] = 1.0)
                        break
                    elseif P[j2, a] + ell[j, a] <= P[j1, a] + 1e-7
                        id = get(raId, (i, j, a), 0)
                        id > 0 && (vals[id] = 1.0)
                        break
                    end
                end
            end
        end
        return vals
    end
    function checkvals(vals::Vector{Float64})
        maxv = 0.0
        for r in 1:length(rRhs)
            s = 0.0
            ids = rIdx[r]; cs = rCoef[r]
            for z in 1:length(ids)
                s += cs[z] * vals[ids[z]]
            end
            sn = rSense[r]; rh = rRhs[r]
            viol = sn == 0 ? abs(s - rh) : (sn == 1 ? s - rh : rh - s)
            maxv = max(maxv, viol)
        end
        return maxv
    end
    function copyst(st)
        return (copy(st[1]), [copy(b) for b in st[2]], copy(st[3]), copy(st[4]))
    end
    function stateobj(st)
        sd = st[1]; B = st[2]; D = st[3]
        s = 0.0
        for k in 1:nK
            if sd[k] >= 1
                s += cof[k, sd[k]]
            end
        end
        for w in 1:nW
            s += isempty(B[w]) ? tcostm(w, 0, 0.0) : tcost(w, D[w], B[w])
        end
        return s
    end
    function removeboxes!(st, rem::Vector{Int})
        rs = Set(rem)
        B = st[2]; D = st[3]; Pp = st[4]
        for w in 1:nW
            bs = B[w]
            isempty(bs) && continue
            keep = [j for j in 1:length(bs) if !(bs[j] in rs)]
            length(keep) == length(bs) && continue
            B[w] = bs[keep]
            Pp[w] = Pp[w][keep, :]
            if isempty(B[w])
                D[w] = 0
            end
        end
        return nothing
    end
    function reinsert!(st, boxes::Vector{Int}, vr::Int, sel::Int)
        sd = st[1]; B = st[2]; D = st[3]; Pp = st[4]
        function qref(i)
            fq = sd[boxShip[i]]
            return isempty(Wf[fq]) ? 0.0 : q[i, Wf[fq][1]]
        end
        ordb = vr == 0 ? sort(boxes, by = i -> (-qref(i), -vol[i], i)) : (vr == 1 ? sort(boxes, by = i -> (-vol[i], i)) : (vr == 2 ? sort(boxes, by = i -> (boxShip[i], -vol[i], i)) : sort(boxes, by = i -> (-maximum(ell[i, :]), i))))
        for i in ordb
            f = sd[boxShip[i]]
            d = boxDest[i]
            cw = Int[]; cdl = Float64[]; cset = Vector{Vector{Int}}(); cpos = Vector{Matrix{Float64}}()
            for w in Wf[f]
                if isempty(B[w])
                    ps = packset([i])
                    ps === nothing && continue
                    push!(cw, w); push!(cdl, tcost(w, d, [i]) - tcostm(w, 0, 0.0)); push!(cset, [i]); push!(cpos, ps)
                elseif D[w] == d
                    ns = sort(vcat(B[w], [i]))
                    ps = packset(ns)
                    ps === nothing && continue
                    push!(cw, w); push!(cdl, tcost(w, d, ns) - tcost(w, d, B[w])); push!(cset, ns); push!(cpos, ps)
                end
            end
            isempty(cw) && return false
            mn = minimum(cdl)
            ties = [z for z in 1:length(cw) if cdl[z] <= mn + 1e-9]
            zc = ties[1 + (sel % length(ties))]
            wsel = cw[zc]
            B[wsel] = cset[zc]; D[wsel] = d; Pp[wsel] = cpos[zc]
        end
        return true
    end
    function dprebuild!(st, f::Int)
        sd = st[1]; B = st[2]; D = st[3]; Pp = st[4]
        sh = [k for k in Ka if sd[k] == f]
        dc = dockcost(f, sh)
        dc[2] === nothing && return false
        for w in Wf[f]
            B[w] = Int[]; D[w] = 0; Pp[w] = zeros(0, 3)
        end
        return assignbins!(B, D, Pp, f, dc[2])
    end
    function domove(cur, it::Int)
        tr = copyst(cur)
        sd = tr[1]; B = tr[2]; D = tr[3]
        NE = [w for w in 1:nW if !isempty(B[w])]
        isempty(NE) && return (false, tr)
        mt = it % 4; sel = div(it, 4); vr = sel % 4; ivr = div(sel, 4) % 4
        if mt == 2 && (nF < 2 || isempty(Ka))
            mt = 1
        end
        rem = Int[]
        if mt == 0
            w1 = NE[1 + sel % length(NE)]
            append!(rem, B[w1])
            removeboxes!(tr, rem)
            return (reinsert!(tr, rem, vr, sel), tr)
        elseif mt == 1
            w1 = NE[1 + sel % length(NE)]
            f1 = dockOf[w1]
            others = [w for w in NE if w != w1 && dockOf[w] == f1]
            same = [w for w in others if D[w] == D[w1]]
            alt = div(sel, length(NE))
            pool = (isempty(same) || alt % 2 == 1) ? others : same
            append!(rem, B[w1])
            if !isempty(pool)
                w2 = pool[1 + div(alt, 2) % length(pool)]
                append!(rem, B[w2])
            end
            removeboxes!(tr, rem)
            return (reinsert!(tr, rem, vr, sel), tr)
        elseif mt == 2
            k = Ka[1 + sel % length(Ka)]
            fo = sd[k]
            stp = 1 + div(sel, length(Ka)) % (nF - 1)
            fnew = ((fo - 1 + stp) % nF) + 1
            if vr == 1 || vr == 3
                sd[k] = fnew
                okk = dprebuild!(tr, fo) && dprebuild!(tr, fnew)
                return (okk, tr)
            end
            if vr == 2
                for w in NE
                    if any(i -> boxShip[i] == k, B[w])
                        append!(rem, B[w])
                    end
                end
            else
                append!(rem, shipBoxes[k])
            end
            rem = unique(rem)
            removeboxes!(tr, rem)
            sd[k] = fnew
            return (reinsert!(tr, rem, ivr, sel), tr)
        else
            if vr == 3
                f = 1 + div(sel, 4) % nF
                return (dprebuild!(tr, f), tr)
            elseif vr == 1
                w1 = NE[1 + div(sel, 4) % length(NE)]
                for w in NE
                    if dockOf[w] == dockOf[w1] && D[w] == D[w1]
                        append!(rem, B[w])
                    end
                end
            else
                f = 1 + div(sel, 4) % nF
                for w in NE
                    if dockOf[w] == f
                        append!(rem, B[w])
                    end
                end
            end
            isempty(rem) && return (false, tr)
            removeboxes!(tr, rem)
            return (reinsert!(tr, rem, ivr, sel), tr)
        end
    end
    gVals0 = zeros(nv)
    for t in 1:nv
        gVals0[t] = Float64(get(feasible_solution, vname[t], 0.0))
    end
    gObj0 = objconst + sum(objc .* gVals0)
    gSD = zeros(Int, nK)
    for k in 1:nK
        bf = cheapf[k]; bv = -1.0
        for f in 1:nF
            if DeltaId[k, f] > 0 && gVals0[DeltaId[k, f]] > bv
                bv = gVals0[DeltaId[k, f]]; bf = f
            end
        end
        gSD[k] = bf
    end
    gTB = [Int[] for _ in 1:nW]
    gTD = zeros(Int, nW)
    gTP = [zeros(0, 3) for _ in 1:nW]
    for w in 1:nW
        for i in 1:nB
            if pId[i, w] > 0 && gVals0[pId[i, w]] > 0.5
                push!(gTB[w], i)
            end
        end
        nb = length(gTB[w])
        M = zeros(nb, 3)
        for j in 1:nb, a in 1:3
            i = gTB[w][j]
            M[j, a] = xId[i, a] > 0 ? gVals0[xId[i, a]] : 0.0
        end
        gTP[w] = M
        gTD[w] = nb > 0 ? boxDest[gTB[w][1]] : 0
        if nb > 0
            packcache[copy(gTB[w])] = M
        end
    end
    gCur = (gSD, gTB, gTD, gTP)
    gCurObj = stateobj(gCur)
    gBest = copyst(gCur)
    gBestObj = gCurObj
    gIt = 0
    gStall = 0
    gDeadline = t0 + max(0.05, 0.9 * budget - 0.4)
    while time() < gDeadline
        gIt += 1
        okm, trial = domove(gCur, gIt)
        gStall += 1
        if okm
            nobj = stateobj(trial)
            if nobj <= gCurObj + 1e-9 || gStall % 300 == 0
                gCur = trial
                gCurObj = nobj
            end
            if nobj < gBestObj - 1e-9
                gBest = copyst(trial)
                gBestObj = nobj
                gStall = 0
            end
        end
        if gStall >= 2000
            gCur = copyst(gBest)
            gCurObj = gBestObj
            gStall = 0
        end
    end
    gBV = buildvals(gBest[1], gBest[2], gBest[3], gBest[4])
    gBViol = checkvals(gBV)
    gBObj = objconst + sum(objc .* gBV)
    if gBViol <= 1e-6 && gBObj < gObj0 - 1e-7
        gOut = Dict{String,Float64}()
        for nmv in lr.original.variable_names
            tt = findfirst(isequal(nmv), vname)
            gOut[nmv] = tt === nothing ? 0.0 : gBV[tt]
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => gOut, "diagnostics" => Dict{String,Any}("obj" => gBObj, "obj0" => gObj0, "iters" => gIt, "improved" => true))
    end
    gKeep = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        gKeep[String(kk)] = Float64(vv)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => gKeep, "diagnostics" => Dict{String,Any}("obj0" => gObj0, "iters" => gIt, "improved" => false, "viol" => min(gBViol, 1e9)))
end