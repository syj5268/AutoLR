function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    function _ints(s::AbstractString)
        out = Int[]
        cur = 0
        inn = false
        for ch in s
            if '0' <= ch <= '9'
                cur = cur * 10 + (Int(ch) - 48)
                inn = true
            else
                if inn
                    push!(out, cur)
                end
                cur = 0
                inn = false
            end
        end
        if inn
            push!(out, cur)
        end
        return out
    end
    function _setrhs(s, cn, rhsN)
        try
            return Float64(s.upper)
        catch
        end
        try
            return Float64(s.lower)
        catch
        end
        try
            return Float64(s.value)
        catch
        end
        return get(rhsN, cn, 0.0)
    end
    function _todict(x)
        out = Dict{String,Float64}()
        if x isa AbstractDict
            for (kk, vv) in x
                try
                    out[string(kk)] = Float64(vv)
                catch
                end
            end
        end
        return out
    end
    function _parse(lr)
        model = lr.original.model
        vnames = String[string(nm) for nm in lr.original.variable_names]
        deltaN = Dict{Tuple{Int,Int},String}()
        pN = Dict{Tuple{Int,Int},String}()
        vN = Dict{Tuple{Int,Int},String}()
        mN = Dict{Int,String}()
        eN = Dict{Tuple{Int,Int},String}()
        xN = Dict{Tuple{Int,Int},String}()
        rbN = Dict{Tuple{Int,Int,Int},String}()
        raN = Dict{Tuple{Int,Int,Int},String}()
        for nm in vnames
            br = findfirst(isequal('['), nm)
            br === nothing && continue
            pre = nm[1:br-1]
            ids = _ints(nm[br:end])
            if pre == "Delta" && length(ids) == 2
                deltaN[(ids[1], ids[2])] = nm
            elseif pre == "p" && length(ids) == 2
                pN[(ids[1], ids[2])] = nm
            elseif pre == "v" && length(ids) == 2
                vN[(ids[1], ids[2])] = nm
            elseif pre == "m" && length(ids) == 1
                mN[ids[1]] = nm
            elseif pre == "e" && length(ids) == 2
                eN[(ids[1], ids[2])] = nm
            elseif pre == "x" && length(ids) == 2
                xN[(ids[1], ids[2])] = nm
            elseif pre == "r_before" && length(ids) == 3
                rbN[(ids[1], ids[2], ids[3])] = nm
            elseif pre == "r_after" && length(ids) == 3
                raN[(ids[1], ids[2], ids[3])] = nm
            end
        end
        Ks = sort(unique(Int[kf[1] for kf in keys(deltaN)]))
        Fs = sort(unique(Int[kf[2] for kf in keys(deltaN)]))
        Bs = sort(unique(Int[ia[1] for ia in keys(xN)]))
        Ws = sort(collect(keys(mN)))
        Ds = sort(unique(Int[wd[2] for wd in keys(vN)]))
        objc = Dict{String,Float64}()
        objconst = 0.0
        try
            of = objective_function(model, AffExpr)
            for (var, c) in of.terms
                nn = name(var)
                objc[nn] = get(objc, nn, 0.0) + Float64(c)
            end
            objconst = Float64(of.constant)
        catch
        end
        rhsN = Dict{String,Float64}()
        try
            for cd in lr.original.constraint_data
                try
                    rhsN[string(cd.name)] = Float64(cd.rhs)
                catch
                end
            end
        catch
        end
        boxShip = Dict{Int,Int}()
        boxDest = Dict{Int,Int}()
        dockOf = Dict{Int,Int}()
        ready = Dict{Tuple{Int,Int},Float64}()
        c7M = Dict{Tuple{Int,Int},Float64}()
        c7T = Dict{Tuple{Int,Int},Float64}()
        c7E = Dict{Tuple{Int,Int},Float64}()
        c7R = Dict{Tuple{Int,Int},Float64}()
        Lax = fill(NaN, 3)
        ell = Dict{Tuple{Int,Int},Float64}()
        cap11 = Dict{Tuple{Int,Int},Float64}()
        for (Ft, St) in list_of_constraint_types(model)
            Ft == AffExpr || continue
            for cref in all_constraints(model, Ft, St)
                cn = name(cref)
                if startswith(cn, "c3_")
                    ids = _ints(cn)
                    length(ids) >= 4 && (boxShip[ids[4]] = ids[3])
                elseif startswith(cn, "c4_")
                    ids = _ints(cn)
                    length(ids) >= 4 && (boxDest[ids[3]] = ids[2])
                elseif startswith(cn, "c6_")
                    ids = _ints(cn)
                    length(ids) >= 4 || continue
                    w = ids[3]
                    i = ids[4]
                    dockOf[w] = ids[2]
                    co = constraint_object(cref)
                    mc = 0.0
                    pc = 0.0
                    for (var, c) in co.func.terms
                        vn = name(var)
                        if startswith(vn, "m[")
                            mc += c
                        elseif startswith(vn, "p[")
                            pc += c
                        end
                    end
                    ready[(i, w)] = mc != 0.0 ? max(0.0, -pc / mc) : 0.0
                elseif startswith(cn, "c7_")
                    ids = _ints(cn)
                    length(ids) >= 4 || continue
                    key = (ids[4], ids[2])
                    co = constraint_object(cref)
                    cm = 0.0
                    ct = 0.0
                    ce = 0.0
                    for (var, c) in co.func.terms
                        vn = name(var)
                        if startswith(vn, "m[")
                            cm += c
                        elseif startswith(vn, "v[")
                            ct += c
                        elseif startswith(vn, "e[")
                            ce += c
                        end
                    end
                    c7M[key] = cm
                    c7T[key] = ct
                    c7E[key] = ce
                    c7R[key] = _setrhs(co.set, cn, rhsN)
                elseif startswith(cn, "c8_") || startswith(cn, "c9_")
                    ids = _ints(cn)
                    length(ids) >= 4 || continue
                    isb = startswith(cn, "c8_")
                    a = ids[4]
                    (1 <= a <= 3) || continue
                    co = constraint_object(cref)
                    lc = 0.0
                    pref = isb ? "r_before[" : "r_after["
                    for (var, c) in co.func.terms
                        startswith(name(var), pref) && (lc += c)
                    end
                    if lc > 0.0
                        r = _setrhs(co.set, cn, rhsN)
                        Lax[a] = lc
                        bi = isb ? ids[2] : ids[3]
                        ell[(bi, a)] = lc - r
                    end
                elseif startswith(cn, "c11_")
                    ids = _ints(cn)
                    length(ids) >= 3 || continue
                    co = constraint_object(cref)
                    cap11[(ids[2], ids[3])] = _setrhs(co.set, cn, rhsN)
                end
            end
        end
        for (cn, r) in rhsN
            if startswith(cn, "c11_")
                ids = _ints(cn)
                if length(ids) >= 3 && !haskey(cap11, (ids[2], ids[3]))
                    cap11[(ids[2], ids[3])] = r
                end
            elseif startswith(cn, "c3_")
                ids = _ints(cn)
                if length(ids) >= 4 && !haskey(boxShip, ids[4])
                    boxShip[ids[4]] = ids[3]
                end
            elseif startswith(cn, "c4_")
                ids = _ints(cn)
                if length(ids) >= 4 && !haskey(boxDest, ids[3])
                    boxDest[ids[3]] = ids[2]
                end
            elseif startswith(cn, "c6_")
                ids = _ints(cn)
                if length(ids) >= 4 && !haskey(dockOf, ids[3])
                    dockOf[ids[3]] = ids[2]
                end
            end
        end
        for a in 1:3
            if isnan(Lax[a])
                mx = 0.0
                for (key, r) in cap11
                    key[2] == a && (mx = max(mx, r))
                end
                Lax[a] = mx
            end
        end
        for i in Bs, a in 1:3
            if !haskey(ell, (i, a))
                ell[(i, a)] = max(0.0, Lax[a] - get(cap11, (i, a), Lax[a]))
            end
        end
        vol = Dict{Int,Float64}()
        for i in Bs
            vol[i] = ell[(i, 1)] * ell[(i, 2)] * ell[(i, 3)]
        end
        dockW = Dict{Int,Vector{Int}}()
        for f in Fs
            dockW[f] = Int[]
        end
        for w in Ws
            f = get(dockOf, w, 0)
            haskey(dockW, f) && push!(dockW[f], w)
        end
        for f in Fs
            sort!(dockW[f])
        end
        boxesOf = Dict{Int,Vector{Int}}()
        for k in Ks
            boxesOf[k] = Int[]
        end
        for i in Bs
            k = get(boxShip, i, 0)
            haskey(boxesOf, k) && push!(boxesOf[k], i)
        end
        cofK = Dict{Tuple{Int,Int},Float64}()
        for (kf, nm) in deltaN
            cofK[kf] = get(objc, nm, 0.0)
        end
        vcoef = Dict{Tuple{Int,Int},Float64}()
        for (kf, nm) in vN
            vcoef[kf] = get(objc, nm, 0.0)
        end
        ecoef = Dict{Tuple{Int,Int},Float64}()
        for (kf, nm) in eN
            ecoef[kf] = get(objc, nm, 0.0)
        end
        pcoef = Dict{Tuple{Int,Int},Float64}()
        for (kf, nm) in pN
            pcoef[kf] = get(objc, nm, 0.0)
        end
        mcoef = Dict{Int,Float64}()
        for (w, nm) in mN
            mcoef[w] = get(objc, nm, 0.0)
        end
        prim = sortperm([-Lax[1], -Lax[2], -Lax[3]])
        p0 = (prim[1], prim[2], prim[3])
        perms = NTuple{3,Int}[p0]
        for q in [(1,2,3), (1,3,2), (2,1,3), (2,3,1), (3,1,2), (3,2,1)]
            q != p0 && push!(perms, q)
        end
        return (vnames = vnames, deltaN = deltaN, pN = pN, vN = vN, mN = mN, eN = eN, xN = xN, rbN = rbN, raN = raN,
                Ks = Ks, Fs = Fs, Bs = Bs, Ws = Ws, Ds = Ds, objc = objc, objconst = objconst,
                boxShip = boxShip, boxDest = boxDest, dockOf = dockOf, dockW = dockW, ready = ready,
                c7M = c7M, c7T = c7T, c7E = c7E, c7R = c7R, Lax = Lax, ell = ell, vol = vol, perms = perms,
                cofK = cofK, vcoef = vcoef, ecoef = ecoef, pcoef = pcoef, mcoef = mcoef, boxesOf = boxesOf)
    end
    function _mkpos(a1, a2, a3, v1, v2, v3)
        c = zeros(3)
        c[a1] = v1
        c[a2] = v2
        c[a3] = v3
        return (c[1], c[2], c[3])
    end
    function _pack_try(P, boxes, perm, mode)
        a1, a2, a3 = perm
        L1 = P.Lax[a1] + 1e-9
        L2 = P.Lax[a2] + 1e-9
        L3 = P.Lax[a3] + 1e-9
        ell = P.ell
        ord = copy(boxes)
        if mode == 1
            sort!(ord, by = b -> (-ell[(b, a3)], -ell[(b, a2)], -ell[(b, a1)], b))
        elseif mode == 2
            sort!(ord, by = b -> (-P.vol[b], b))
        else
            sort!(ord, by = b -> (-ell[(b, a2)], -ell[(b, a3)], -ell[(b, a1)], b))
        end
        lz = Float64[]
        lh = Float64[]
        shy = Vector{Vector{Float64}}()
        shd = Vector{Vector{Float64}}()
        shx = Vector{Vector{Float64}}()
        pos = Dict{Int,NTuple{3,Float64}}()
        for b in ord
            l1 = ell[(b, a1)]
            l2 = ell[(b, a2)]
            l3 = ell[(b, a3)]
            (l1 <= L1 && l2 <= L2 && l3 <= L3) || return nothing
            placed = false
            nl = length(lz)
            for li in 1:nl
                lastL = (li == nl)
                if !(l3 <= lh[li] || (lastL && lz[li] + l3 <= L3))
                    continue
                end
                ns = length(shy[li])
                for si in 1:ns
                    if shx[li][si] + l1 <= L1 && (l2 <= shd[li][si] || (si == ns && shy[li][si] + l2 <= L2))
                        pos[b] = _mkpos(a1, a2, a3, shx[li][si], shy[li][si], lz[li])
                        shx[li][si] += l1
                        shd[li][si] = max(shd[li][si], l2)
                        lh[li] = max(lh[li], l3)
                        placed = true
                        break
                    end
                end
                placed && break
                ystart = ns == 0 ? 0.0 : shy[li][ns] + shd[li][ns]
                if ystart + l2 <= L2
                    push!(shy[li], ystart)
                    push!(shd[li], l2)
                    push!(shx[li], l1)
                    pos[b] = _mkpos(a1, a2, a3, 0.0, ystart, lz[li])
                    lh[li] = max(lh[li], l3)
                    placed = true
                    break
                end
            end
            if !placed
                zstart = nl == 0 ? 0.0 : lz[nl] + lh[nl]
                if zstart + l3 <= L3
                    push!(lz, zstart)
                    push!(lh, l3)
                    push!(shy, [0.0])
                    push!(shd, [l2])
                    push!(shx, [l1])
                    pos[b] = _mkpos(a1, a2, a3, 0.0, 0.0, zstart)
                else
                    return nothing
                end
            end
        end
        return pos
    end
    function _pack(P, boxes)
        isempty(boxes) && return Dict{Int,NTuple{3,Float64}}()
        for perm in P.perms
            for mode in 1:3
                r = _pack_try(P, boxes, perm, mode)
                r !== nothing && return r
            end
        end
        return nothing
    end
    function _cpack(P, cache, boxes)
        key = sort(boxes)
        if haskey(cache, key)
            return cache[key]
        end
        r = _pack(P, key)
        cache[key] = r
        return r
    end
    function _eval_e(P, w, dd, m, vv)
        key = (w, dd)
        haskey(P.c7R, key) || return 0.0
        ce = P.c7E[key]
        ce < 0.0 || return 0.0
        val = P.c7M[key] * m + P.c7T[key] * vv - P.c7R[key]
        return max(0.0, val / (-ce))
    end
    function _tcost(P, w, bx, d)
        m = 0.0
        c = 0.0
        for i in bx
            m = max(m, get(P.ready, (i, w), 0.0))
            c += get(P.pcoef, (i, w), 0.0)
        end
        c += get(P.mcoef, w, 0.0) * m
        for dd in P.Ds
            vv = (!isempty(bx) && dd == d) ? 1.0 : 0.0
            c += get(P.vcoef, (w, dd), 0.0) * vv
            c += get(P.ecoef, (w, dd), 0.0) * _eval_e(P, w, dd, m, vv)
        end
        return c
    end
    function _total(P, S)
        z = P.objconst
        for k in P.Ks
            z += get(P.cofK, (k, get(S.shipDock, k, 0)), 0.0)
        end
        for w in P.Ws
            z += _tcost(P, w, S.tb[w], S.td[w])
        end
        return z
    end
    function _newstate(P)
        return (shipDock = Dict{Int,Int}(),
                tb = Dict{Int,Vector{Int}}(w => Int[] for w in P.Ws),
                td = Dict{Int,Int}(w => 0 for w in P.Ws),
                pos = Dict{Int,NTuple{3,Float64}}(),
                orig = Dict{Int,Bool}(w => false for w in P.Ws),
                bt = Dict{Int,Int}())
    end
    function _snap(S)
        return (shipDock = copy(S.shipDock),
                tb = Dict{Int,Vector{Int}}(w => copy(v) for (w, v) in S.tb),
                td = copy(S.td), pos = copy(S.pos), orig = copy(S.orig), bt = copy(S.bt))
    end
    function _restore!(S, sn)
        empty!(S.shipDock)
        merge!(S.shipDock, sn.shipDock)
        empty!(S.tb)
        for (w, v) in sn.tb
            S.tb[w] = copy(v)
        end
        empty!(S.td)
        merge!(S.td, sn.td)
        empty!(S.pos)
        merge!(S.pos, sn.pos)
        empty!(S.orig)
        merge!(S.orig, sn.orig)
        empty!(S.bt)
        merge!(S.bt, sn.bt)
        return nothing
    end
    function _remove!(S, i)
        w = get(S.bt, i, 0)
        w == 0 && return nothing
        filter!(b -> b != i, S.tb[w])
        isempty(S.tb[w]) && (S.td[w] = 0)
        delete!(S.bt, i)
        return nothing
    end
    function _insert!(P, cache, S, i, f)
        d = get(P.boxDest, i, 0)
        best = Inf
        bw = 0
        bpk = nothing
        for w in get(P.dockW, f, Int[])
            cur = S.tb[w]
            if isempty(cur) || S.td[w] == d
                nb = vcat(cur, [i])
                pk = _cpack(P, cache, nb)
                pk === nothing && continue
                delta = _tcost(P, w, nb, d) - _tcost(P, w, cur, S.td[w])
                if delta < best - 1e-12
                    best = delta
                    bw = w
                    bpk = pk
                end
            end
        end
        bw == 0 && return false
        push!(S.tb[bw], i)
        S.td[bw] = d
        S.bt[i] = bw
        S.orig[bw] = false
        for (b, q) in bpk
            S.pos[b] = q
        end
        return true
    end
    function _relocate!(P, cache, S, k, prefs, fbad)
        bl0 = get(P.boxesOf, k, Int[])
        for i in bl0
            _remove!(S, i)
        end
        sn = _snap(S)
        order = Int[g for g in prefs if g != fbad]
        if fbad != 0 && (fbad in prefs)
            push!(order, fbad)
        end
        bl = sort(bl0, by = b -> (-P.vol[b], b))
        for g in order
            _restore!(S, sn)
            S.shipDock[k] = g
            ok = true
            for i in bl
                if !_insert!(P, cache, S, i, g)
                    ok = false
                    break
                end
            end
            ok && return true
        end
        _restore!(S, sn)
        return false
    end
    function _build(P, S, fsol)
        sol = Dict{String,Float64}()
        for nm in P.vnames
            sol[nm] = 0.0
        end
        for k in P.Ks
            nm = get(P.deltaN, (k, get(S.shipDock, k, 0)), "")
            nm != "" && (sol[nm] = 1.0)
        end
        for w in P.Ws
            bx = S.tb[w]
            d = S.td[w]
            m = 0.0
            for i in bx
                nm = get(P.pN, (i, w), "")
                nm != "" && (sol[nm] = 1.0)
                m = max(m, get(P.ready, (i, w), 0.0))
            end
            haskey(P.mN, w) && (sol[P.mN[w]] = m)
            for dd in P.Ds
                vv = (!isempty(bx) && dd == d) ? 1.0 : 0.0
                haskey(P.vN, (w, dd)) && (sol[P.vN[(w, dd)]] = vv)
                haskey(P.eN, (w, dd)) && (sol[P.eN[(w, dd)]] = _eval_e(P, w, dd, m, vv))
            end
            sb = sort(bx)
            useorig = get(S.orig, w, false) && fsol !== nothing
            for x1 in 1:length(sb)
                for x2 in (x1 + 1):length(sb)
                    i = sb[x1]
                    j = sb[x2]
                    if useorig
                        for a in 1:3
                            nb = get(P.rbN, (i, j, a), "")
                            nb != "" && (sol[nb] = get(fsol, nb, 0.0) > 0.5 ? 1.0 : 0.0)
                            na = get(P.raN, (i, j, a), "")
                            na != "" && (sol[na] = get(fsol, na, 0.0) > 0.5 ? 1.0 : 0.0)
                        end
                    else
                        qi = get(S.pos, i, (0.0, 0.0, 0.0))
                        qj = get(S.pos, j, (0.0, 0.0, 0.0))
                        for a in 1:3
                            if qi[a] + P.ell[(i, a)] <= qj[a] + 1e-9
                                nb = get(P.rbN, (i, j, a), "")
                                nb != "" && (sol[nb] = 1.0)
                                break
                            elseif qj[a] + P.ell[(j, a)] <= qi[a] + 1e-9
                                na = get(P.raN, (i, j, a), "")
                                na != "" && (sol[na] = 1.0)
                                break
                            end
                        end
                    end
                end
            end
        end
        for i in P.Bs
            q = get(S.pos, i, (0.0, 0.0, 0.0))
            for a in 1:3
                nm = get(P.xN, (i, a), "")
                nm != "" && (sol[nm] = q[a])
            end
        end
        return sol
    end
    function _objval(P, sol)
        z = P.objconst
        for (nm, c) in P.objc
            z += c * get(sol, nm, 0.0)
        end
        return z
    end

    P = _parse(lr)
    cache = Dict{Vector{Int},Any}()
    sub = _todict(get(raw_data, "variables", nothing))
    aggd = Dict{String,Float64}()
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        aggd = _todict(get(ap, "variables", nothing))
    end
    dockPref = Dict{Int,Vector{Int}}()
    for k in P.Ks
        fs = Int[f for f in P.Fs if haskey(P.deltaN, (k, f)) && !isempty(get(P.dockW, f, Int[]))]
        if isempty(fs)
            fs = Int[f for f in P.Fs if haskey(P.deltaN, (k, f))]
        end
        sc = Dict{Int,Tuple{Float64,Float64,Float64,Int}}()
        for f in fs
            nm = P.deltaN[(k, f)]
            sv = get(sub, nm, 0.0)
            av = isempty(aggd) ? sv : get(aggd, nm, sv)
            sc[f] = (-av, -sv, get(P.cofK, (k, f), 0.0), f)
        end
        sort!(fs, by = f -> sc[f])
        dockPref[k] = fs
    end
    S = _newstate(P)
    for k in P.Ks
        S.shipDock[k] = isempty(dockPref[k]) ? (isempty(P.Fs) ? 0 : P.Fs[1]) : dockPref[k][1]
    end
    pending = Int[]
    for i in P.Bs
        k = get(P.boxShip, i, 0)
        f = get(S.shipDock, k, 0)
        d = get(P.boxDest, i, 0)
        wsel = 0
        if f != 0
            for w in get(P.dockW, f, Int[])
                nm = get(P.pN, (i, w), "")
                if nm != "" && get(sub, nm, 0.0) > 0.5
                    wsel = w
                    break
                end
            end
        end
        if wsel != 0 && (S.td[wsel] == 0 || S.td[wsel] == d)
            push!(S.tb[wsel], i)
            S.td[wsel] = d
            S.bt[i] = wsel
        else
            push!(pending, i)
        end
    end
    for w in P.Ws
        isempty(S.tb[w]) && continue
        pk = _cpack(P, cache, S.tb[w])
        if pk !== nothing
            for (b, q) in pk
                S.pos[b] = q
            end
        else
            ordb = sort(S.tb[w], by = b -> (-P.vol[b], b))
            acc = Int[]
            accpk = nothing
            for b in ordb
                trial = vcat(acc, [b])
                pk2 = _cpack(P, cache, trial)
                if pk2 !== nothing
                    acc = trial
                    accpk = pk2
                else
                    push!(pending, b)
                    delete!(S.bt, b)
                end
            end
            S.tb[w] = acc
            if isempty(acc)
                S.td[w] = 0
            end
            if accpk !== nothing
                for (b, q) in accpk
                    S.pos[b] = q
                end
            end
        end
    end
    nKept = length(P.Bs) - length(pending)
    pendK = Dict{Int,Vector{Int}}()
    for i in pending
        k = get(P.boxShip, i, 0)
        push!(get!(pendK, k, Int[]), i)
    end
    nRel = 0
    failed = false
    for k in sort(collect(keys(pendK)))
        haskey(P.boxesOf, k) || continue
        lst = sort(pendK[k], by = b -> (-P.vol[b], b))
        f = get(S.shipDock, k, 0)
        ok = true
        for i in lst
            if !_insert!(P, cache, S, i, f)
                ok = false
                break
            end
        end
        if !ok
            nRel += 1
            if !_relocate!(P, cache, S, k, get(dockPref, k, Int[]), f)
                failed = true
            end
        end
    end
    usedFallback = false
    if failed
        usedFallback = true
        for w in P.Ws
            S.tb[w] = Int[]
            S.td[w] = 0
        end
        empty!(S.bt)
        tv = Dict{Int,Float64}()
        for k in P.Ks
            s = 0.0
            for b in P.boxesOf[k]
                s += P.vol[b]
            end
            tv[k] = s
        end
        ordK = sort(P.Ks, by = k -> (-tv[k], k))
        failed = false
        for k in ordK
            if !_relocate!(P, cache, S, k, get(dockPref, k, Int[]), 0)
                failed = true
            end
        end
    end
    sol = _build(P, S, nothing)
    z = _objval(P, sol)
    diag = Dict{String,Any}("n_kept" => nKept, "n_pending" => length(pending), "n_relocated" => nRel,
                            "fallback_rebuild" => usedFallback, "unplaced" => failed, "objective" => z,
                            "time" => time() - t_start)
    return Dict{String,Any}("method" => "agent_generated", "variables" => sol, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 10.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    catch
        budget = 10.0
    end
    deadline = t0 + 0.85 * budget
    fsv = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fsv[string(kk)] = Float64(vv)
    end
    same = Dict{String,Any}("method" => "agent_generated", "variables" => fsv, "diagnostics" => Dict{String,Any}("improved" => false))
    function _ints(s::AbstractString)
        out = Int[]
        cur = 0
        inn = false
        for ch in s
            if '0' <= ch <= '9'
                cur = cur * 10 + (Int(ch) - 48)
                inn = true
            else
                if inn
                    push!(out, cur)
                end
                cur = 0
                inn = false
            end
        end
        if inn
            push!(out, cur)
        end
        return out
    end
    function _setrhs(s, cn, rhsN)
        try
            return Float64(s.upper)
        catch
        end
        try
            return Float64(s.lower)
        catch
        end
        try
            return Float64(s.value)
        catch
        end
        return get(rhsN, cn, 0.0)
    end
    function _parse(lr)
        model = lr.original.model
        vnames = String[string(nm) for nm in lr.original.variable_names]
        deltaN = Dict{Tuple{Int,Int},String}()
        pN = Dict{Tuple{Int,Int},String}()
        vN = Dict{Tuple{Int,Int},String}()
        mN = Dict{Int,String}()
        eN = Dict{Tuple{Int,Int},String}()
        xN = Dict{Tuple{Int,Int},String}()
        rbN = Dict{Tuple{Int,Int,Int},String}()
        raN = Dict{Tuple{Int,Int,Int},String}()
        for nm in vnames
            br = findfirst(isequal('['), nm)
            br === nothing && continue
            pre = nm[1:br-1]
            ids = _ints(nm[br:end])
            if pre == "Delta" && length(ids) == 2
                deltaN[(ids[1], ids[2])] = nm
            elseif pre == "p" && length(ids) == 2
                pN[(ids[1], ids[2])] = nm
            elseif pre == "v" && length(ids) == 2
                vN[(ids[1], ids[2])] = nm
            elseif pre == "m" && length(ids) == 1
                mN[ids[1]] = nm
            elseif pre == "e" && length(ids) == 2
                eN[(ids[1], ids[2])] = nm
            elseif pre == "x" && length(ids) == 2
                xN[(ids[1], ids[2])] = nm
            elseif pre == "r_before" && length(ids) == 3
                rbN[(ids[1], ids[2], ids[3])] = nm
            elseif pre == "r_after" && length(ids) == 3
                raN[(ids[1], ids[2], ids[3])] = nm
            end
        end
        Ks = sort(unique(Int[kf[1] for kf in keys(deltaN)]))
        Fs = sort(unique(Int[kf[2] for kf in keys(deltaN)]))
        Bs = sort(unique(Int[ia[1] for ia in keys(xN)]))
        Ws = sort(collect(keys(mN)))
        Ds = sort(unique(Int[wd[2] for wd in keys(vN)]))
        objc = Dict{String,Float64}()
        objconst = 0.0
        try
            of = objective_function(model, AffExpr)
            for (var, c) in of.terms
                nn = name(var)
                objc[nn] = get(objc, nn, 0.0) + Float64(c)
            end
            objconst = Float64(of.constant)
        catch
        end
        rhsN = Dict{String,Float64}()
        try
            for cd in lr.original.constraint_data
                try
                    rhsN[string(cd.name)] = Float64(cd.rhs)
                catch
                end
            end
        catch
        end
        boxShip = Dict{Int,Int}()
        boxDest = Dict{Int,Int}()
        dockOf = Dict{Int,Int}()
        ready = Dict{Tuple{Int,Int},Float64}()
        c7M = Dict{Tuple{Int,Int},Float64}()
        c7T = Dict{Tuple{Int,Int},Float64}()
        c7E = Dict{Tuple{Int,Int},Float64}()
        c7R = Dict{Tuple{Int,Int},Float64}()
        Lax = fill(NaN, 3)
        ell = Dict{Tuple{Int,Int},Float64}()
        cap11 = Dict{Tuple{Int,Int},Float64}()
        for (Ft, St) in list_of_constraint_types(model)
            Ft == AffExpr || continue
            for cref in all_constraints(model, Ft, St)
                cn = name(cref)
                if startswith(cn, "c3_")
                    ids = _ints(cn)
                    length(ids) >= 4 && (boxShip[ids[4]] = ids[3])
                elseif startswith(cn, "c4_")
                    ids = _ints(cn)
                    length(ids) >= 4 && (boxDest[ids[3]] = ids[2])
                elseif startswith(cn, "c6_")
                    ids = _ints(cn)
                    length(ids) >= 4 || continue
                    w = ids[3]
                    i = ids[4]
                    dockOf[w] = ids[2]
                    co = constraint_object(cref)
                    mc = 0.0
                    pc = 0.0
                    for (var, c) in co.func.terms
                        vn = name(var)
                        if startswith(vn, "m[")
                            mc += c
                        elseif startswith(vn, "p[")
                            pc += c
                        end
                    end
                    ready[(i, w)] = mc != 0.0 ? max(0.0, -pc / mc) : 0.0
                elseif startswith(cn, "c7_")
                    ids = _ints(cn)
                    length(ids) >= 4 || continue
                    key = (ids[4], ids[2])
                    co = constraint_object(cref)
                    cm = 0.0
                    ct = 0.0
                    ce = 0.0
                    for (var, c) in co.func.terms
                        vn = name(var)
                        if startswith(vn, "m[")
                            cm += c
                        elseif startswith(vn, "v[")
                            ct += c
                        elseif startswith(vn, "e[")
                            ce += c
                        end
                    end
                    c7M[key] = cm
                    c7T[key] = ct
                    c7E[key] = ce
                    c7R[key] = _setrhs(co.set, cn, rhsN)
                elseif startswith(cn, "c8_") || startswith(cn, "c9_")
                    ids = _ints(cn)
                    length(ids) >= 4 || continue
                    isb = startswith(cn, "c8_")
                    a = ids[4]
                    (1 <= a <= 3) || continue
                    co = constraint_object(cref)
                    lc = 0.0
                    pref = isb ? "r_before[" : "r_after["
                    for (var, c) in co.func.terms
                        startswith(name(var), pref) && (lc += c)
                    end
                    if lc > 0.0
                        r = _setrhs(co.set, cn, rhsN)
                        Lax[a] = lc
                        bi = isb ? ids[2] : ids[3]
                        ell[(bi, a)] = lc - r
                    end
                elseif startswith(cn, "c11_")
                    ids = _ints(cn)
                    length(ids) >= 3 || continue
                    co = constraint_object(cref)
                    cap11[(ids[2], ids[3])] = _setrhs(co.set, cn, rhsN)
                end
            end
        end
        for (cn, r) in rhsN
            if startswith(cn, "c11_")
                ids = _ints(cn)
                if length(ids) >= 3 && !haskey(cap11, (ids[2], ids[3]))
                    cap11[(ids[2], ids[3])] = r
                end
            elseif startswith(cn, "c3_")
                ids = _ints(cn)
                if length(ids) >= 4 && !haskey(boxShip, ids[4])
                    boxShip[ids[4]] = ids[3]
                end
            elseif startswith(cn, "c4_")
                ids = _ints(cn)
                if length(ids) >= 4 && !haskey(boxDest, ids[3])
                    boxDest[ids[3]] = ids[2]
                end
            elseif startswith(cn, "c6_")
                ids = _ints(cn)
                if length(ids) >= 4 && !haskey(dockOf, ids[3])
                    dockOf[ids[3]] = ids[2]
                end
            end
        end
        for a in 1:3
            if isnan(Lax[a])
                mx = 0.0
                for (key, r) in cap11
                    key[2] == a && (mx = max(mx, r))
                end
                Lax[a] = mx
            end
        end
        for i in Bs, a in 1:3
            if !haskey(ell, (i, a))
                ell[(i, a)] = max(0.0, Lax[a] - get(cap11, (i, a), Lax[a]))
            end
        end
        vol = Dict{Int,Float64}()
        for i in Bs
            vol[i] = ell[(i, 1)] * ell[(i, 2)] * ell[(i, 3)]
        end
        dockW = Dict{Int,Vector{Int}}()
        for f in Fs
            dockW[f] = Int[]
        end
        for w in Ws
            f = get(dockOf, w, 0)
            haskey(dockW, f) && push!(dockW[f], w)
        end
        for f in Fs
            sort!(dockW[f])
        end
        boxesOf = Dict{Int,Vector{Int}}()
        for k in Ks
            boxesOf[k] = Int[]
        end
        for i in Bs
            k = get(boxShip, i, 0)
            haskey(boxesOf, k) && push!(boxesOf[k], i)
        end
        cofK = Dict{Tuple{Int,Int},Float64}()
        for (kf, nm) in deltaN
            cofK[kf] = get(objc, nm, 0.0)
        end
        vcoef = Dict{Tuple{Int,Int},Float64}()
        for (kf, nm) in vN
            vcoef[kf] = get(objc, nm, 0.0)
        end
        ecoef = Dict{Tuple{Int,Int},Float64}()
        for (kf, nm) in eN
            ecoef[kf] = get(objc, nm, 0.0)
        end
        pcoef = Dict{Tuple{Int,Int},Float64}()
        for (kf, nm) in pN
            pcoef[kf] = get(objc, nm, 0.0)
        end
        mcoef = Dict{Int,Float64}()
        for (w, nm) in mN
            mcoef[w] = get(objc, nm, 0.0)
        end
        prim = sortperm([-Lax[1], -Lax[2], -Lax[3]])
        p0 = (prim[1], prim[2], prim[3])
        perms = NTuple{3,Int}[p0]
        for q in [(1,2,3), (1,3,2), (2,1,3), (2,3,1), (3,1,2), (3,2,1)]
            q != p0 && push!(perms, q)
        end
        return (vnames = vnames, deltaN = deltaN, pN = pN, vN = vN, mN = mN, eN = eN, xN = xN, rbN = rbN, raN = raN,
                Ks = Ks, Fs = Fs, Bs = Bs, Ws = Ws, Ds = Ds, objc = objc, objconst = objconst,
                boxShip = boxShip, boxDest = boxDest, dockOf = dockOf, dockW = dockW, ready = ready,
                c7M = c7M, c7T = c7T, c7E = c7E, c7R = c7R, Lax = Lax, ell = ell, vol = vol, perms = perms,
                cofK = cofK, vcoef = vcoef, ecoef = ecoef, pcoef = pcoef, mcoef = mcoef, boxesOf = boxesOf)
    end
    function _mkpos(a1, a2, a3, v1, v2, v3)
        c = zeros(3)
        c[a1] = v1
        c[a2] = v2
        c[a3] = v3
        return (c[1], c[2], c[3])
    end
    function _pack_try(P, boxes, perm, mode)
        a1, a2, a3 = perm
        L1 = P.Lax[a1] + 1e-9
        L2 = P.Lax[a2] + 1e-9
        L3 = P.Lax[a3] + 1e-9
        ell = P.ell
        ord = copy(boxes)
        if mode == 1
            sort!(ord, by = b -> (-ell[(b, a3)], -ell[(b, a2)], -ell[(b, a1)], b))
        elseif mode == 2
            sort!(ord, by = b -> (-P.vol[b], b))
        else
            sort!(ord, by = b -> (-ell[(b, a2)], -ell[(b, a3)], -ell[(b, a1)], b))
        end
        lz = Float64[]
        lh = Float64[]
        shy = Vector{Vector{Float64}}()
        shd = Vector{Vector{Float64}}()
        shx = Vector{Vector{Float64}}()
        pos = Dict{Int,NTuple{3,Float64}}()
        for b in ord
            l1 = ell[(b, a1)]
            l2 = ell[(b, a2)]
            l3 = ell[(b, a3)]
            (l1 <= L1 && l2 <= L2 && l3 <= L3) || return nothing
            placed = false
            nl = length(lz)
            for li in 1:nl
                lastL = (li == nl)
                if !(l3 <= lh[li] || (lastL && lz[li] + l3 <= L3))
                    continue
                end
                ns = length(shy[li])
                for si in 1:ns
                    if shx[li][si] + l1 <= L1 && (l2 <= shd[li][si] || (si == ns && shy[li][si] + l2 <= L2))
                        pos[b] = _mkpos(a1, a2, a3, shx[li][si], shy[li][si], lz[li])
                        shx[li][si] += l1
                        shd[li][si] = max(shd[li][si], l2)
                        lh[li] = max(lh[li], l3)
                        placed = true
                        break
                    end
                end
                placed && break
                ystart = ns == 0 ? 0.0 : shy[li][ns] + shd[li][ns]
                if ystart + l2 <= L2
                    push!(shy[li], ystart)
                    push!(shd[li], l2)
                    push!(shx[li], l1)
                    pos[b] = _mkpos(a1, a2, a3, 0.0, ystart, lz[li])
                    lh[li] = max(lh[li], l3)
                    placed = true
                    break
                end
            end
            if !placed
                zstart = nl == 0 ? 0.0 : lz[nl] + lh[nl]
                if zstart + l3 <= L3
                    push!(lz, zstart)
                    push!(lh, l3)
                    push!(shy, [0.0])
                    push!(shd, [l2])
                    push!(shx, [l1])
                    pos[b] = _mkpos(a1, a2, a3, 0.0, 0.0, zstart)
                else
                    return nothing
                end
            end
        end
        return pos
    end
    function _pack(P, boxes)
        isempty(boxes) && return Dict{Int,NTuple{3,Float64}}()
        for perm in P.perms
            for mode in 1:3
                r = _pack_try(P, boxes, perm, mode)
                r !== nothing && return r
            end
        end
        return nothing
    end
    function _cpack(P, cache, boxes)
        key = sort(boxes)
        if haskey(cache, key)
            return cache[key]
        end
        r = _pack(P, key)
        cache[key] = r
        return r
    end
    function _eval_e(P, w, dd, m, vv)
        key = (w, dd)
        haskey(P.c7R, key) || return 0.0
        ce = P.c7E[key]
        ce < 0.0 || return 0.0
        val = P.c7M[key] * m + P.c7T[key] * vv - P.c7R[key]
        return max(0.0, val / (-ce))
    end
    function _tcost(P, w, bx, d)
        m = 0.0
        c = 0.0
        for i in bx
            m = max(m, get(P.ready, (i, w), 0.0))
            c += get(P.pcoef, (i, w), 0.0)
        end
        c += get(P.mcoef, w, 0.0) * m
        for dd in P.Ds
            vv = (!isempty(bx) && dd == d) ? 1.0 : 0.0
            c += get(P.vcoef, (w, dd), 0.0) * vv
            c += get(P.ecoef, (w, dd), 0.0) * _eval_e(P, w, dd, m, vv)
        end
        return c
    end
    function _total(P, S)
        z = P.objconst
        for k in P.Ks
            z += get(P.cofK, (k, get(S.shipDock, k, 0)), 0.0)
        end
        for w in P.Ws
            z += _tcost(P, w, S.tb[w], S.td[w])
        end
        return z
    end
    function _newstate(P)
        return (shipDock = Dict{Int,Int}(),
                tb = Dict{Int,Vector{Int}}(w => Int[] for w in P.Ws),
                td = Dict{Int,Int}(w => 0 for w in P.Ws),
                pos = Dict{Int,NTuple{3,Float64}}(),
                orig = Dict{Int,Bool}(w => false for w in P.Ws),
                bt = Dict{Int,Int}())
    end
    function _snap(S)
        return (shipDock = copy(S.shipDock),
                tb = Dict{Int,Vector{Int}}(w => copy(v) for (w, v) in S.tb),
                td = copy(S.td), pos = copy(S.pos), orig = copy(S.orig), bt = copy(S.bt))
    end
    function _restore!(S, sn)
        empty!(S.shipDock)
        merge!(S.shipDock, sn.shipDock)
        empty!(S.tb)
        for (w, v) in sn.tb
            S.tb[w] = copy(v)
        end
        empty!(S.td)
        merge!(S.td, sn.td)
        empty!(S.pos)
        merge!(S.pos, sn.pos)
        empty!(S.orig)
        merge!(S.orig, sn.orig)
        empty!(S.bt)
        merge!(S.bt, sn.bt)
        return nothing
    end
    function _remove!(S, i)
        w = get(S.bt, i, 0)
        w == 0 && return nothing
        filter!(b -> b != i, S.tb[w])
        isempty(S.tb[w]) && (S.td[w] = 0)
        delete!(S.bt, i)
        return nothing
    end
    function _insert!(P, cache, S, i, f)
        d = get(P.boxDest, i, 0)
        best = Inf
        bw = 0
        bpk = nothing
        for w in get(P.dockW, f, Int[])
            cur = S.tb[w]
            if isempty(cur) || S.td[w] == d
                nb = vcat(cur, [i])
                pk = _cpack(P, cache, nb)
                pk === nothing && continue
                delta = _tcost(P, w, nb, d) - _tcost(P, w, cur, S.td[w])
                if delta < best - 1e-12
                    best = delta
                    bw = w
                    bpk = pk
                end
            end
        end
        bw == 0 && return false
        push!(S.tb[bw], i)
        S.td[bw] = d
        S.bt[i] = bw
        S.orig[bw] = false
        for (b, q) in bpk
            S.pos[b] = q
        end
        return true
    end
    function _build(P, S, fsol)
        sol = Dict{String,Float64}()
        for nm in P.vnames
            sol[nm] = 0.0
        end
        for k in P.Ks
            nm = get(P.deltaN, (k, get(S.shipDock, k, 0)), "")
            nm != "" && (sol[nm] = 1.0)
        end
        for w in P.Ws
            bx = S.tb[w]
            d = S.td[w]
            m = 0.0
            for i in bx
                nm = get(P.pN, (i, w), "")
                nm != "" && (sol[nm] = 1.0)
                m = max(m, get(P.ready, (i, w), 0.0))
            end
            haskey(P.mN, w) && (sol[P.mN[w]] = m)
            for dd in P.Ds
                vv = (!isempty(bx) && dd == d) ? 1.0 : 0.0
                haskey(P.vN, (w, dd)) && (sol[P.vN[(w, dd)]] = vv)
                haskey(P.eN, (w, dd)) && (sol[P.eN[(w, dd)]] = _eval_e(P, w, dd, m, vv))
            end
            sb = sort(bx)
            useorig = get(S.orig, w, false) && fsol !== nothing
            for x1 in 1:length(sb)
                for x2 in (x1 + 1):length(sb)
                    i = sb[x1]
                    j = sb[x2]
                    if useorig
                        for a in 1:3
                            nb = get(P.rbN, (i, j, a), "")
                            nb != "" && (sol[nb] = get(fsol, nb, 0.0) > 0.5 ? 1.0 : 0.0)
                            na = get(P.raN, (i, j, a), "")
                            na != "" && (sol[na] = get(fsol, na, 0.0) > 0.5 ? 1.0 : 0.0)
                        end
                    else
                        qi = get(S.pos, i, (0.0, 0.0, 0.0))
                        qj = get(S.pos, j, (0.0, 0.0, 0.0))
                        for a in 1:3
                            if qi[a] + P.ell[(i, a)] <= qj[a] + 1e-9
                                nb = get(P.rbN, (i, j, a), "")
                                nb != "" && (sol[nb] = 1.0)
                                break
                            elseif qj[a] + P.ell[(j, a)] <= qi[a] + 1e-9
                                na = get(P.raN, (i, j, a), "")
                                na != "" && (sol[na] = 1.0)
                                break
                            end
                        end
                    end
                end
            end
        end
        for i in P.Bs
            q = get(S.pos, i, (0.0, 0.0, 0.0))
            for a in 1:3
                nm = get(P.xN, (i, a), "")
                nm != "" && (sol[nm] = q[a])
            end
        end
        return sol
    end
    function _objval(P, sol)
        z = P.objconst
        for (nm, c) in P.objc
            z += c * get(sol, nm, 0.0)
        end
        return z
    end

    try
        P = _parse(lr)
        cache = Dict{Vector{Int},Any}()
        S = _newstate(P)
        for k in P.Ks
            bestf = 0
            bv = -Inf
            for f in P.Fs
                nm = get(P.deltaN, (k, f), "")
                nm == "" && continue
                val = get(fsv, nm, 0.0)
                if val > bv
                    bv = val
                    bestf = f
                end
            end
            S.shipDock[k] = bestf
        end
        for i in P.Bs
            for w in P.Ws
                nm = get(P.pN, (i, w), "")
                if nm != "" && get(fsv, nm, 0.0) > 0.5
                    push!(S.tb[w], i)
                    S.bt[i] = w
                    break
                end
            end
            S.pos[i] = (get(fsv, get(P.xN, (i, 1), ""), 0.0), get(fsv, get(P.xN, (i, 2), ""), 0.0), get(fsv, get(P.xN, (i, 3), ""), 0.0))
        end
        for i in P.Bs
            haskey(S.bt, i) || return same
        end
        for w in P.Ws
            if !isempty(S.tb[w])
                S.td[w] = get(P.boxDest, S.tb[w][1], 0)
            end
            S.orig[w] = true
        end
        cur = _total(P, S)
        c_start = cur
        nA = 0
        nM = 0
        nC = 0
        passes = 0
        improved = true
        while improved && time() < deadline
            improved = false
            passes += 1
            for f in P.Fs
                ws = get(P.dockW, f, Int[])
                for x1 in 1:length(ws)
                    time() > deadline && break
                    for x2 in (x1 + 1):length(ws)
                        w1 = ws[x1]
                        w2 = ws[x2]
                        (isempty(S.tb[w1]) || isempty(S.tb[w2])) && continue
                        S.td[w1] == S.td[w2] || continue
                        d = S.td[w1]
                        un = vcat(S.tb[w1], S.tb[w2])
                        pk = _cpack(P, cache, un)
                        pk === nothing && continue
                        old = _tcost(P, w1, S.tb[w1], d) + _tcost(P, w2, S.tb[w2], d)
                        c1 = _tcost(P, w1, un, d) + _tcost(P, w2, Int[], 0)
                        c2 = _tcost(P, w2, un, d) + _tcost(P, w1, Int[], 0)
                        if min(c1, c2) < old - 1e-9
                            tg = c1 <= c2 ? w1 : w2
                            ot = tg == w1 ? w2 : w1
                            S.tb[tg] = un
                            S.td[tg] = d
                            S.orig[tg] = false
                            S.tb[ot] = Int[]
                            S.td[ot] = 0
                            for b in un
                                S.bt[b] = tg
                            end
                            for (b, q) in pk
                                S.pos[b] = q
                            end
                            improved = true
                            nM += 1
                        end
                    end
                end
            end
            for i in P.Bs
                time() > deadline && break
                w0 = get(S.bt, i, 0)
                w0 == 0 && continue
                f = get(P.dockOf, w0, 0)
                d = get(P.boxDest, i, 0)
                rest = Int[b for b in S.tb[w0] if b != i]
                dsrc = _tcost(P, w0, rest, isempty(rest) ? 0 : S.td[w0]) - _tcost(P, w0, S.tb[w0], S.td[w0])
                best = -1e-9
                bw = 0
                bpk = nothing
                for w in get(P.dockW, f, Int[])
                    w == w0 && continue
                    (isempty(S.tb[w]) || S.td[w] == d) || continue
                    nb = vcat(S.tb[w], [i])
                    pk = _cpack(P, cache, nb)
                    pk === nothing && continue
                    delta = dsrc + _tcost(P, w, nb, d) - _tcost(P, w, S.tb[w], S.td[w])
                    if delta < best
                        best = delta
                        bw = w
                        bpk = pk
                    end
                end
                if bw != 0
                    _remove!(S, i)
                    push!(S.tb[bw], i)
                    S.td[bw] = d
                    S.bt[i] = bw
                    S.orig[bw] = false
                    for (b, q) in bpk
                        S.pos[b] = q
                    end
                    improved = true
                    nC += 1
                end
            end
            cur = _total(P, S)
            for k in P.Ks
                time() > deadline && break
                for g in P.Fs
                    time() > deadline && break
                    isempty(get(P.dockW, g, Int[])) && continue
                    sn = _snap(S)
                    for i in P.boxesOf[k]
                        _remove!(S, i)
                    end
                    S.shipDock[k] = g
                    ok = true
                    for i in sort(P.boxesOf[k], by = b -> (-P.vol[b], b))
                        if !_insert!(P, cache, S, i, g)
                            ok = false
                            break
                        end
                    end
                    nc = ok ? _total(P, S) : Inf
                    if ok && nc < cur - 1e-9
                        cur = nc
                        improved = true
                        nA += 1
                    else
                        _restore!(S, sn)
                    end
                end
            end
            cur = _total(P, S)
        end
        sol = _build(P, S, fsv)
        znew = _objval(P, sol)
        zold = _objval(P, fsv)
        diag = Dict{String,Any}("improved" => znew < zold - 1e-9, "start_obj" => zold, "final_obj" => min(znew, zold),
                                "passes" => passes, "merges" => nM, "box_moves" => nC, "ship_moves" => nA,
                                "time" => time() - t0)
        if znew < zold - 1e-9
            return Dict{String,Any}("method" => "agent_generated", "variables" => sol, "diagnostics" => diag)
        end
        same["diagnostics"] = diag
        return same
    catch err
        return same
    end
end