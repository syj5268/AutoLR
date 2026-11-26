function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    hard_deadline = t0 + 0.85 * budget
    rec_deadline = t0 + 0.2 * budget
    mdl = lr.original.model
    vnames = String[string(s) for s in lr.original.variable_names]
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for k in 1:nv
        vidx[vnames[k]] = k
    end
    vlb = fill(-Inf, nv)
    vub = fill(Inf, nv)
    visint = falses(nv)
    for v in all_variables(mdl)
        k = get(vidx, name(v), 0)
        k == 0 && continue
        if is_binary(v)
            vlb[k] = 0.0; vub[k] = 1.0; visint[k] = true
        else
            if is_fixed(v)
                vlb[k] = fix_value(v); vub[k] = fix_value(v)
            end
            has_lower_bound(v) && (vlb[k] = lower_bound(v))
            has_upper_bound(v) && (vub[k] = upper_bound(v))
            is_integer(v) && (visint[k] = true)
        end
    end
    objc = zeros(nv)
    objk = 0.0
    let fo = objective_function(mdl)
        if fo isa GenericAffExpr
            for (v, c) in fo.terms
                k = get(vidx, name(v), 0)
                k > 0 && (objc[k] += Float64(c))
            end
            objk = Float64(fo.constant)
        end
    end
    sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    function objval(x)
        s = objk
        for k in 1:nv
            s += objc[k] * x[k]
        end
        return s
    end
    rnames = String[]
    ridx = Vector{Vector{Int}}()
    rcoef = Vector{Vector{Float64}}()
    rsense = Symbol[]
    rrhs = Float64[]
    for (F, S) in list_of_constraint_types(mdl)
        F <: GenericAffExpr || continue
        for cref in all_constraints(mdl, F, S)
            co = constraint_object(cref)
            f = co.func
            st = co.set
            ii = Int[]
            cc = Float64[]
            for (v, c) in f.terms
                k = get(vidx, name(v), 0)
                k == 0 && continue
                push!(ii, k); push!(cc, Float64(c))
            end
            sn = :none
            r = 0.0
            if st isa MOI.GreaterThan
                sn = :geq; r = Float64(st.lower) - Float64(f.constant)
            elseif st isa MOI.LessThan
                sn = :leq; r = Float64(st.upper) - Float64(f.constant)
            elseif st isa MOI.EqualTo
                sn = :eq; r = Float64(st.value) - Float64(f.constant)
            end
            sn == :none && continue
            push!(rnames, name(cref)); push!(ridx, ii); push!(rcoef, cc); push!(rsense, sn); push!(rrhs, r)
        end
    end
    rowof = Dict{String,Int}()
    for t in eachindex(rnames)
        rowof[rnames[t]] = t
    end
    geqform(t) = rsense[t] == :leq ? (ridx[t], -rcoef[t], -rrhs[t]) : (ridx[t], rcoef[t], rrhs[t])
    N = 0
    while haskey(vidx, "row_$(N+1)") && haskey(vidx, "col_$(N+1)")
        N += 1
    end
    P = 0
    while haskey(vidx, "z_$(P+1)_1")
        P += 1
    end
    E = 0
    while haskey(vidx, "drow_$(E+1)") && haskey(vidx, "dcol_$(E+1)")
        E += 1
    end
    posidx = [zeros(Int, N), zeros(Int, N)]
    wlb = [zeros(Int, N), zeros(Int, N)]
    wub = [zeros(Int, N), zeros(Int, N)]
    posent = Dict{Int,Tuple{Int,Int}}()
    for ax in 1:2, i in 1:N
        k = vidx[(ax == 1 ? "row_" : "col_") * string(i)]
        posidx[ax][i] = k
        posent[k] = (ax, i)
        wlb[ax][i] = isfinite(vlb[k]) ? ceil(Int, vlb[k] - 1e-9) : -100000
        wub[ax][i] = isfinite(vub[k]) ? floor(Int, vub[k] + 1e-9) : 100000
    end
    zidx = zeros(Int, P, 4)
    zinfo = Dict{Int,Tuple{Int,Int}}()
    for p in 1:P, k in 1:4
        q = vidx["z_$(p)_$(k)"]
        zidx[p, k] = q
        zinfo[q] = (p, k)
    end
    arcAx = zeros(Int, P, 4); arcT = zeros(Int, P, 4); arcH = zeros(Int, P, 4); arcG = zeros(Int, P, 4)
    for p in 1:P, k in 1:4
        rn = k == 1 ? "c5_$(p)_1" : (k == 2 ? "c5_$(p)_2" : (k == 3 ? "c6_$(p)_1" : "c6_$(p)_2"))
        (ii, cc, r) = geqform(rowof[rn])
        hd = 0; tl = 0; ah = 1.0; cz = 0.0; axx = k <= 2 ? 1 : 2
        for q in eachindex(ii)
            if haskey(posent, ii[q])
                (a_, e_) = posent[ii[q]]
                axx = a_
                if cc[q] > 0
                    hd = e_; ah = cc[q]
                else
                    tl = e_
                end
            elseif ii[q] == zidx[p, k]
                cz = cc[q]
            end
        end
        arcAx[p, k] = axx; arcT[p, k] = tl; arcH[p, k] = hd
        arcG[p, k] = ceil(Int, (r - cz) / ah - 1e-9)
    end
    pairof = Dict{Tuple{Int,Int},Int}()
    for p in 1:P
        a = arcT[p, 1]; b = arcH[p, 1]
        pairof[(min(a, b), max(a, b))] = p
    end
    TermT = Tuple{Float64,Vector{Tuple{Int,Int,Float64}},Int,Int,Float64}
    function mkterm(rn, auxk)
        (ii, cc, r) = geqform(rowof[rn])
        ca = 0.0
        for q in eachindex(ii)
            ii[q] == auxk && (ca += cc[q])
        end
        ca <= 1e-12 && return nothing
        ents = Tuple{Int,Int,Float64}[]
        zp = 0; zk = 0; zs = 0.0
        for q in eachindex(ii)
            ii[q] == auxk && continue
            if haskey(posent, ii[q])
                (a_, e_) = posent[ii[q]]
                push!(ents, (a_, e_, -cc[q] / ca))
            elseif haskey(zinfo, ii[q])
                (zp, zk) = zinfo[ii[q]]
                zs = -cc[q] / ca
            end
        end
        return (r / ca, ents, zp, zk, zs)
    end
    function termval(tm, pos, opts)
        v = tm[1]
        for (a_, e_, c_) in tm[2]
            v += c_ * pos[a_, e_]
        end
        if tm[3] > 0 && opts[tm[3]] == tm[4]
            v += tm[5]
        end
        return v
    end
    eaux = zeros(Int, E, 2); elb = zeros(E, 2); eub = fill(Inf, E, 2); ew = zeros(E, 2); em = zeros(E, 3)
    eterms = [[TermT[], TermT[]] for e in 1:E]
    eu = zeros(Int, E); ev = zeros(Int, E); ep = zeros(Int, E)
    for e in 1:E
        for ax in 1:2
            k = vidx[(ax == 1 ? "drow_" : "dcol_") * string(e)]
            eaux[e, ax] = k
            elb[e, ax] = isfinite(vlb[k]) ? vlb[k] : 0.0
            eub[e, ax] = vub[k]
            ew[e, ax] = objc[k]
            g1 = ax == 1 ? "c10" : "c11"; g2 = ax == 1 ? "c12" : "c13"; g3 = ax == 1 ? "c14" : "c15"
            for s in 1:2, g in (g1, g2)
                rn = "$(g)_$(e)_$(s)"
                if haskey(rowof, rn)
                    tm = mkterm(rn, k)
                    tm === nothing || push!(eterms[e][ax], tm)
                end
            end
            rn = "$(g3)_$(e)"
            if haskey(rowof, rn)
                (ii, cc, r) = geqform(rowof[rn])
                if length(ii) == 1 && ii[1] == k && cc[1] < 0
                    eub[e, ax] = min(eub[e, ax], r / cc[1])
                end
            end
        end
        em[e, 1] = 1.0; em[e, 2] = 1.0; em[e, 3] = -Inf
        rn = "c9_$(e)"
        if haskey(rowof, rn)
            (ii, cc, r) = geqform(rowof[rn])
            cr = 0.0; c2 = 0.0
            for q in eachindex(ii)
                ii[q] == eaux[e, 1] && (cr += cc[q])
                ii[q] == eaux[e, 2] && (c2 += cc[q])
            end
            em[e, 1] = cr; em[e, 2] = c2; em[e, 3] = r
        end
        ents = Int[]
        for ax in 1:2, tm in eterms[e][ax], (a_, e_, c_) in tm[2]
            (e_ in ents) || push!(ents, e_)
        end
        if length(ents) >= 2
            eu[e] = ents[1]; ev[e] = ents[2]
            ep[e] = get(pairof, (min(ents[1], ents[2]), max(ents[1], ents[2])), 0)
        end
    end
    inc = [Int[] for i in 1:N]
    for e in 1:E
        eu[e] > 0 && push!(inc[eu[e]], e)
        (ev[e] > 0 && ev[e] != eu[e]) && push!(inc[ev[e]], e)
    end
    aaux = zeros(Int, 2, N); alb = zeros(2, N); aw = zeros(2, N); ac3 = zeros(2, N)
    aterms = [[TermT[] for i in 1:N] for ax in 1:2]
    for ax in 1:2, i in 1:N
        k = get(vidx, (ax == 1 ? "crow_" : "ccol_") * string(i), 0)
        aaux[ax, i] = k
        k == 0 && continue
        alb[ax, i] = isfinite(vlb[k]) ? vlb[k] : 0.0
        aw[ax, i] = objc[k]
        g = ax == 1 ? "c1" : "c2"
        for s in 1:2
            rn = "$(g)_$(i)_$(s)"
            if haskey(rowof, rn)
                tm = mkterm(rn, k)
                tm === nothing || push!(aterms[ax][i], tm)
            end
        end
    end
    r3 = -Inf
    let
        if haskey(rowof, "c3")
            (ii, cc, r) = geqform(rowof["c3"])
            r3 = r
            for q in eachindex(ii), ax in 1:2, i in 1:N
                aaux[ax, i] == ii[q] && (ac3[ax, i] += cc[q])
            end
        end
    end
    minratio = Inf
    amin = (0, 0)
    for ax in 1:2, i in 1:N
        if aaux[ax, i] > 0 && ac3[ax, i] > 1e-12 && aw[ax, i] / ac3[ax, i] < minratio
            minratio = aw[ax, i] / ac3[ax, i]
            amin = (ax, i)
        end
    end
    function devval(ax, i, pos, opts)
        v = alb[ax, i]
        for tm in aterms[ax][i]
            v = max(v, termval(tm, pos, opts))
        end
        return v
    end
    function anchorcost(pos, opts)
        c = 0.0; ssum = 0.0
        for ax in 1:2, i in 1:N
            d = devval(ax, i, pos, opts)
            c += aw[ax, i] * d
            ssum += ac3[ax, i] * d
        end
        if r3 - ssum > 1e-12
            c += minratio * (r3 - ssum)
        end
        return c
    end
    function edgeval(e, pos, opts)
        d1 = elb[e, 1]
        for tm in eterms[e][1]
            d1 = max(d1, termval(tm, pos, opts))
        end
        d2 = elb[e, 2]
        for tm in eterms[e][2]
            d2 = max(d2, termval(tm, pos, opts))
        end
        (d1 > eub[e, 1] + 1e-9 || d2 > eub[e, 2] + 1e-9) && return (Inf, d1, d2)
        cr = em[e, 1]; cc2 = em[e, 2]; rr = em[e, 3]
        dfc = rr - cr * d1 - cc2 * d2
        if dfc > 1e-12
            u1 = cr > 1e-12 ? ew[e, 1] / cr : Inf
            u2 = cc2 > 1e-12 ? ew[e, 2] / cc2 : Inf
            fa = u1 <= u2 ? 1 : 2
            for ax2 in (fa, 3 - fa)
                cf = ax2 == 1 ? cr : cc2
                cf > 1e-12 || continue
                room = ax2 == 1 ? eub[e, 1] - d1 : eub[e, 2] - d2
                ic = min(room, dfc / cf)
                ic > 0 || continue
                if ax2 == 1
                    d1 += ic
                else
                    d2 += ic
                end
                dfc -= ic * cf
                dfc <= 1e-12 && break
            end
            dfc > 1e-9 && return (Inf, d1, d2)
        end
        return (ew[e, 1] * d1 + ew[e, 2] * d2, d1, d2)
    end
    function totalcost(pos, opts)
        c = 0.0
        for e in 1:E
            c += edgeval(e, pos, opts)[1]
        end
        return c + anchorcost(pos, opts)
    end
    function localcost(ax, i, pos, opts, soth)
        c = 0.0
        for e in inc[i]
            c += edgeval(e, pos, opts)[1]
        end
        d = devval(ax, i, pos, opts)
        c += aw[ax, i] * d
        s2 = soth + ac3[ax, i] * d
        if r3 - s2 > 1e-12
            c += minratio * (r3 - s2)
        end
        return c
    end
    function assemble(pos, opts)
        x = zeros(nv)
        for k in 1:nv
            v = 0.0
            isfinite(vlb[k]) && (v = max(v, vlb[k]))
            isfinite(vub[k]) && (v = min(v, vub[k]))
            x[k] = visint[k] ? round(v) : v
        end
        for ax in 1:2, i in 1:N
            x[posidx[ax][i]] = pos[ax, i]
        end
        for p in 1:P, k in 1:4
            x[zidx[p, k]] = opts[p] == k ? 1.0 : 0.0
        end
        ssum = 0.0
        for ax in 1:2, i in 1:N
            aaux[ax, i] > 0 || continue
            d = devval(ax, i, pos, opts)
            x[aaux[ax, i]] = d
            ssum += ac3[ax, i] * d
        end
        if r3 - ssum > 1e-12 && amin[1] > 0
            x[aaux[amin[1], amin[2]]] += (r3 - ssum) / ac3[amin[1], amin[2]]
        end
        for e in 1:E
            res = edgeval(e, pos, opts)
            x[eaux[e, 1]] = res[2]
            x[eaux[e, 2]] = res[3]
        end
        return x
    end
    function isfeas(x)
        for k in 1:nv
            (x[k] < vlb[k] - 1e-6 || x[k] > vub[k] + 1e-6) && return false
            (visint[k] && abs(x[k] - round(x[k])) > 1e-6) && return false
        end
        for t in eachindex(rnames)
            a = 0.0
            ii = ridx[t]; cc = rcoef[t]
            for q in eachindex(ii)
                a += cc[q] * x[ii[q]]
            end
            tol = 1e-6 * max(1.0, abs(rrhs[t]))
            if rsense[t] == :geq
                a < rrhs[t] - tol && return false
            elseif rsense[t] == :leq
                a > rrhs[t] + tol && return false
            else
                abs(a - rrhs[t]) > tol && return false
            end
        end
        return true
    end
    function buildadj(opts)
        inA = [[Int[] for i in 1:N] for ax in 1:2]
        outA = [[Int[] for i in 1:N] for ax in 1:2]
        for p in 1:P
            k = opts[p]
            k == 0 && continue
            push!(outA[arcAx[p, k]][arcT[p, k]], p)
            push!(inA[arcAx[p, k]][arcH[p, k]], p)
        end
        return (inA, outA)
    end
    function decode(opts, init)
        adj = buildadj(opts)
        inA = adj[1]; outA = adj[2]
        dpos = zeros(Int, 2, N)
        for ax in 1:2
            indeg = zeros(Int, N)
            for i in 1:N
                indeg[i] = length(inA[ax][i])
            end
            order = Int[]
            for i in 1:N
                indeg[i] == 0 && push!(order, i)
            end
            head = 1
            while head <= length(order)
                a = order[head]
                head += 1
                for p in outA[ax][a]
                    b = arcH[p, opts[p]]
                    indeg[b] -= 1
                    indeg[b] == 0 && push!(order, b)
                end
            end
            length(order) < N && return nothing
            Ev = copy(wlb[ax])
            for a in order, p in outA[ax][a]
                b = arcH[p, opts[p]]
                Ev[b] = max(Ev[b], Ev[a] + arcG[p, opts[p]])
            end
            for i in 1:N
                Ev[i] > wub[ax][i] && return nothing
            end
            Lv = copy(wub[ax])
            for a in reverse(order), p in outA[ax][a]
                b = arcH[p, opts[p]]
                Lv[a] = min(Lv[a], Lv[b] - arcG[p, opts[p]])
            end
            xv = zeros(Int, N)
            for i in 1:N
                v = init[ax, i]
                vi = isfinite(v) ? round(Int, clamp(v, -1.0e8, 1.0e8)) : Ev[i]
                xv[i] = clamp(vi, Ev[i], Lv[i])
            end
            for a in order, p in outA[ax][a]
                b = arcH[p, opts[p]]
                xv[b] = max(xv[b], xv[a] + arcG[p, opts[p]])
            end
            for i in 1:N
                dpos[ax, i] = xv[i]
            end
        end
        return (dpos, inA, outA)
    end
    function cdesc!(pos, opts, inA, outA, rounds, dl)
        devs = zeros(2, N)
        ssum = 0.0
        for ax in 1:2, i in 1:N
            devs[ax, i] = devval(ax, i, pos, opts)
            ssum += ac3[ax, i] * devs[ax, i]
        end
        for rd in 1:rounds
            moved = false
            for ax in 1:2, i in 1:N
                time() > dl && return pos
                lo = wlb[ax][i]; hi = wub[ax][i]
                for p in inA[ax][i]
                    lo = max(lo, pos[ax, arcT[p, opts[p]]] + arcG[p, opts[p]])
                end
                for p in outA[ax][i]
                    hi = min(hi, pos[ax, arcH[p, opts[p]]] - arcG[p, opts[p]])
                end
                lo > hi && continue
                cur = pos[ax, i]
                soth = ssum - ac3[ax, i] * devs[ax, i]
                bc = localcost(ax, i, pos, opts, soth)
                bx = cur
                if hi - lo <= 400
                    for x in lo:hi
                        x == cur && continue
                        pos[ax, i] = x
                        c = localcost(ax, i, pos, opts, soth)
                        if c < bc - 1e-9
                            bc = c; bx = x
                        end
                    end
                else
                    stp = cld(hi - lo, 200)
                    xs = collect(lo:stp:hi)
                    push!(xs, hi)
                    for x in xs
                        pos[ax, i] = x
                        c = localcost(ax, i, pos, opts, soth)
                        if c < bc - 1e-9
                            bc = c; bx = x
                        end
                    end
                    c0 = bx
                    for x in max(lo, c0 - stp):min(hi, c0 + stp)
                        pos[ax, i] = x
                        c = localcost(ax, i, pos, opts, soth)
                        if c < bc - 1e-9
                            bc = c; bx = x
                        end
                    end
                end
                pos[ax, i] = bx
                if bx != cur
                    moved = true
                end
                nd = devval(ax, i, pos, opts)
                devs[ax, i] = nd
                ssum = soth + ac3[ax, i] * nd
            end
            moved || break
        end
        return pos
    end
    tofl(v) = v isa Number ? Float64(v) : 0.0
    function srcmat(d, missingzero)
        sz = zeros(P, 4)
        sp = fill(NaN, 2, N)
        d isa AbstractDict || return (sz, sp)
        for p in 1:P, k in 1:4
            sz[p, k] = tofl(get(d, vnames[zidx[p, k]], 0.0))
        end
        for ax in 1:2, i in 1:N
            v = get(d, vnames[posidx[ax][i]], nothing)
            if v isa Number
                sp[ax, i] = Float64(v)
            elseif missingzero
                sp[ax, i] = 0.0
            end
        end
        return (sz, sp)
    end
    fv = get(raw_data, "variables", nothing)
    agg = get(raw_data, "aggregate_primal", nothing)
    aggv = agg isa AbstractDict ? get(agg, "variables", nothing) : nothing
    aggpair = srcmat(aggv, false)
    aggz = aggpair[1]; aggp = aggpair[2]
    finpair = srcmat(fv, false)
    finz = finpair[1]; finp = finpair[2]
    isedgep = falses(P)
    for e in 1:E
        ep[e] > 0 && (isedgep[ep[e]] = true)
    end
    Einc = [copy(wlb[1]), copy(wlb[2])]
    outI = [[Tuple{Int,Int}[] for i in 1:N] for ax in 1:2]
    opts = zeros(Int, P)
    nodes = Ref(0)
    function tryadd(ax, tl, hd, g)
        ch = Tuple{Int,Int}[]
        Ev = Einc[ax]
        if Ev[tl] + g > Ev[hd]
            stack = Tuple{Int,Int}[(hd, Ev[tl] + g)]
            while !isempty(stack)
                b, val = pop!(stack)
                val <= Ev[b] && continue
                if b == tl || val > wub[ax][b]
                    for q in length(ch):-1:1
                        Ev[ch[q][1]] = ch[q][2]
                    end
                    return (false, ch)
                end
                push!(ch, (b, Ev[b]))
                Ev[b] = val
                for (c2, gg) in outI[ax][b]
                    push!(stack, (c2, val + gg))
                end
            end
        end
        push!(outI[ax][tl], (hd, g))
        return (true, ch)
    end
    function undo(ax, tl, ch)
        pop!(outI[ax][tl])
        Ev = Einc[ax]
        for q in length(ch):-1:1
            Ev[ch[q][1]] = ch[q][2]
        end
        return nothing
    end
    function fixdfs(order, oo, idx, limit)
        idx > length(order) && return true
        p = order[idx]
        for k in oo[p]
            nodes[] += 1
            (nodes[] > limit || time() > hard_deadline) && return false
            res = tryadd(arcAx[p, k], arcT[p, k], arcH[p, k], arcG[p, k])
            if res[1]
                opts[p] = k
                fixdfs(order, oo, idx + 1, limit) && return true
                undo(arcAx[p, k], arcT[p, k], res[2])
                opts[p] = 0
                nodes[] > limit && return false
            end
        end
        return false
    end
    bestx = Float64[]
    bestobj = Inf
    besttag = "none"
    ncand = 0
    nfeas = 0
    tried = Set{Vector{Int}}()
    function runsrc(sz, sp, tag, limmul, dedupe)
        sc = zeros(P, 4)
        for p in 1:P, k in 1:4
            ax = arcAx[p, k]; t = arcT[p, k]; h = arcH[p, k]
            span = max(1.0, Float64(wub[ax][h] - wlb[ax][h]))
            sl = sp[ax, h] - sp[ax, t] - arcG[p, k]
            gf = isfinite(sl) ? clamp(sl / span, -1.0, 1.0) : 0.0
            sc[p, k] = sz[p, k] + 0.3 * aggz[p, k] + 0.05 * gf + ((isfinite(sl) && sl >= -1e-9) ? 0.02 : 0.0)
        end
        oo = [sortperm([-sc[p, k] for k in 1:4]) for p in 1:P]
        top = Int[oo[p][1] for p in 1:P]
        if dedupe
            (top in tried) && return false
            push!(tried, top)
        end
        ncand += 1
        satv = falses(P)
        for p in 1:P
            k = top[p]; ax = arcAx[p, k]
            sl = sp[ax, arcH[p, k]] - sp[ax, arcT[p, k]] - arcG[p, k]
            satv[p] = isfinite(sl) && sl >= -1e-9
        end
        order = sort(collect(1:P), by = p -> (satv[p] ? 0 : 1, -sc[p, top[p]], isedgep[p] ? 0 : 1, p))
        Einc[1] = copy(wlb[1]); Einc[2] = copy(wlb[2])
        for ax in 1:2, i in 1:N
            empty!(outI[ax][i])
        end
        fill!(opts, 0)
        nodes[] = 0
        ok = fixdfs(order, oo, 1, limmul * (20 * P + 200))
        ok || return false
        oc = copy(opts)
        dd = decode(oc, sp)
        dd === nothing && return false
        dpos = dd[1]
        cdesc!(dpos, oc, dd[2], dd[3], 3, hard_deadline)
        x = assemble(dpos, oc)
        isfeas(x) || return false
        nfeas += 1
        ov = sgn * objval(x)
        if ov < bestobj - 1e-9
            bestobj = ov; bestx = x; besttag = tag
        end
        return true
    end
    its = get(raw_data, "iterates", nothing)
    itl = its isa AbstractVector ? its : Any[]
    nit = length(itl)
    vote = zeros(P, 4)
    wsum = 0.0
    for t in 1:nit
        it = itl[t]
        it isa AbstractDict || continue
        vd = get(it, "variables", nothing)
        vd isa AbstractDict || continue
        w = 0.5 + t / nit
        for p in 1:P, k in 1:4
            vote[p, k] += w * tofl(get(vd, vnames[zidx[p, k]], 0.0))
        end
        wsum += w
    end
    if fv isa AbstractDict
        vote .+= finz
        wsum += 1.0
    end
    vote ./= max(wsum, 1e-9)
    basep = any(isfinite, aggp) ? aggp : finp
    if fv isa AbstractDict
        runsrc(finz, finp, "final", 1, true)
    end
    if aggv isa AbstractDict
        runsrc(aggz, basep, "aggregate", 1, true)
    end
    runsrc(vote, basep, "vote", 1, true)
    for t in nit:-1:1
        time() > rec_deadline && break
        it = itl[t]
        it isa AbstractDict || continue
        vd = get(it, "variables", nothing)
        vd isa AbstractDict || continue
        sm = srcmat(vd, true)
        runsrc(sm[1], sm[2], "iterate", 1, true)
    end
    if isempty(bestx)
        runsrc(aggz, finp, "fallback_agg", 30, false)
    end
    if isempty(bestx) && N > 0
        sgrid = max(1, ceil(Int, sqrt(N)))
        gp = zeros(2, N)
        for ax in 1:2
            gmax = 1
            for p in 1:P, k in 1:4
                arcAx[p, k] == ax && (gmax = max(gmax, arcG[p, k]))
            end
            base = maximum(wlb[ax])
            for i in 1:N
                cell = ax == 1 ? div(i - 1, sgrid) : mod(i - 1, sgrid)
                gp[ax, i] = base + cell * gmax
            end
        end
        runsrc(aggz, gp, "grid", 50, false)
    end
    vars = Dict{String,Float64}()
    if !isempty(bestx)
        for k in 1:nv
            vars[vnames[k]] = bestx[k]
        end
    else
        for k in 1:nv
            v0 = fv isa AbstractDict ? tofl(get(fv, vnames[k], 0.0)) : 0.0
            v0 = clamp(v0, vlb[k], vub[k])
            visint[k] && (v0 = round(v0))
            vars[vnames[k]] = v0
        end
    end
    diag = Dict{String,Any}("source" => besttag, "candidates" => ncand, "feasible_candidates" => nfeas, "objective" => (isfinite(bestobj) ? sgn * bestobj : -1.0), "n_iterates" => nit)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    deadline = t0 + 0.85 * budget
    mdl = lr.original.model
    vnames = String[string(s) for s in lr.original.variable_names]
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for k in 1:nv
        vidx[vnames[k]] = k
    end
    vlb = fill(-Inf, nv)
    vub = fill(Inf, nv)
    visint = falses(nv)
    for v in all_variables(mdl)
        k = get(vidx, name(v), 0)
        k == 0 && continue
        if is_binary(v)
            vlb[k] = 0.0; vub[k] = 1.0; visint[k] = true
        else
            if is_fixed(v)
                vlb[k] = fix_value(v); vub[k] = fix_value(v)
            end
            has_lower_bound(v) && (vlb[k] = lower_bound(v))
            has_upper_bound(v) && (vub[k] = upper_bound(v))
            is_integer(v) && (visint[k] = true)
        end
    end
    objc = zeros(nv)
    objk = 0.0
    let fo = objective_function(mdl)
        if fo isa GenericAffExpr
            for (v, c) in fo.terms
                k = get(vidx, name(v), 0)
                k > 0 && (objc[k] += Float64(c))
            end
            objk = Float64(fo.constant)
        end
    end
    sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    function objval(x)
        s = objk
        for k in 1:nv
            s += objc[k] * x[k]
        end
        return s
    end
    tofl(v) = v isa Number ? Float64(v) : 0.0
    fsx = zeros(nv)
    for k in 1:nv
        fsx[k] = tofl(get(feasible_solution, vnames[k], 0.0))
    end
    fsobj = sgn * objval(fsx)
    function retfs(tag)
        vv = Dict{String,Float64}()
        for k in 1:nv
            vv[vnames[k]] = fsx[k]
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vv, "diagnostics" => Dict{String,Any}("improved" => false, "note" => tag))
    end
    rnames = String[]
    ridx = Vector{Vector{Int}}()
    rcoef = Vector{Vector{Float64}}()
    rsense = Symbol[]
    rrhs = Float64[]
    for (F, S) in list_of_constraint_types(mdl)
        F <: GenericAffExpr || continue
        for cref in all_constraints(mdl, F, S)
            co = constraint_object(cref)
            f = co.func
            st = co.set
            ii = Int[]
            cc = Float64[]
            for (v, c) in f.terms
                k = get(vidx, name(v), 0)
                k == 0 && continue
                push!(ii, k); push!(cc, Float64(c))
            end
            sn = :none
            r = 0.0
            if st isa MOI.GreaterThan
                sn = :geq; r = Float64(st.lower) - Float64(f.constant)
            elseif st isa MOI.LessThan
                sn = :leq; r = Float64(st.upper) - Float64(f.constant)
            elseif st isa MOI.EqualTo
                sn = :eq; r = Float64(st.value) - Float64(f.constant)
            end
            sn == :none && continue
            push!(rnames, name(cref)); push!(ridx, ii); push!(rcoef, cc); push!(rsense, sn); push!(rrhs, r)
        end
    end
    rowof = Dict{String,Int}()
    for t in eachindex(rnames)
        rowof[rnames[t]] = t
    end
    geqform(t) = rsense[t] == :leq ? (ridx[t], -rcoef[t], -rrhs[t]) : (ridx[t], rcoef[t], rrhs[t])
    N = 0
    while haskey(vidx, "row_$(N+1)") && haskey(vidx, "col_$(N+1)")
        N += 1
    end
    P = 0
    while haskey(vidx, "z_$(P+1)_1")
        P += 1
    end
    E = 0
    while haskey(vidx, "drow_$(E+1)") && haskey(vidx, "dcol_$(E+1)")
        E += 1
    end
    (N == 0 || P == 0) && return retfs("trivial")
    posidx = [zeros(Int, N), zeros(Int, N)]
    wlb = [zeros(Int, N), zeros(Int, N)]
    wub = [zeros(Int, N), zeros(Int, N)]
    posent = Dict{Int,Tuple{Int,Int}}()
    for ax in 1:2, i in 1:N
        k = vidx[(ax == 1 ? "row_" : "col_") * string(i)]
        posidx[ax][i] = k
        posent[k] = (ax, i)
        wlb[ax][i] = isfinite(vlb[k]) ? ceil(Int, vlb[k] - 1e-9) : -100000
        wub[ax][i] = isfinite(vub[k]) ? floor(Int, vub[k] + 1e-9) : 100000
    end
    zidx = zeros(Int, P, 4)
    zinfo = Dict{Int,Tuple{Int,Int}}()
    for p in 1:P, k in 1:4
        q = vidx["z_$(p)_$(k)"]
        zidx[p, k] = q
        zinfo[q] = (p, k)
    end
    arcAx = zeros(Int, P, 4); arcT = zeros(Int, P, 4); arcH = zeros(Int, P, 4); arcG = zeros(Int, P, 4)
    for p in 1:P, k in 1:4
        rn = k == 1 ? "c5_$(p)_1" : (k == 2 ? "c5_$(p)_2" : (k == 3 ? "c6_$(p)_1" : "c6_$(p)_2"))
        (ii, cc, r) = geqform(rowof[rn])
        hd = 0; tl = 0; ah = 1.0; cz = 0.0; axx = k <= 2 ? 1 : 2
        for q in eachindex(ii)
            if haskey(posent, ii[q])
                (a_, e_) = posent[ii[q]]
                axx = a_
                if cc[q] > 0
                    hd = e_; ah = cc[q]
                else
                    tl = e_
                end
            elseif ii[q] == zidx[p, k]
                cz = cc[q]
            end
        end
        arcAx[p, k] = axx; arcT[p, k] = tl; arcH[p, k] = hd
        arcG[p, k] = ceil(Int, (r - cz) / ah - 1e-9)
    end
    pairof = Dict{Tuple{Int,Int},Int}()
    for p in 1:P
        a = arcT[p, 1]; b = arcH[p, 1]
        pairof[(min(a, b), max(a, b))] = p
    end
    TermT = Tuple{Float64,Vector{Tuple{Int,Int,Float64}},Int,Int,Float64}
    function mkterm(rn, auxk)
        (ii, cc, r) = geqform(rowof[rn])
        ca = 0.0
        for q in eachindex(ii)
            ii[q] == auxk && (ca += cc[q])
        end
        ca <= 1e-12 && return nothing
        ents = Tuple{Int,Int,Float64}[]
        zp = 0; zk = 0; zs = 0.0
        for q in eachindex(ii)
            ii[q] == auxk && continue
            if haskey(posent, ii[q])
                (a_, e_) = posent[ii[q]]
                push!(ents, (a_, e_, -cc[q] / ca))
            elseif haskey(zinfo, ii[q])
                (zp, zk) = zinfo[ii[q]]
                zs = -cc[q] / ca
            end
        end
        return (r / ca, ents, zp, zk, zs)
    end
    function termval(tm, pos, opts)
        v = tm[1]
        for (a_, e_, c_) in tm[2]
            v += c_ * pos[a_, e_]
        end
        if tm[3] > 0 && opts[tm[3]] == tm[4]
            v += tm[5]
        end
        return v
    end
    eaux = zeros(Int, E, 2); elb = zeros(E, 2); eub = fill(Inf, E, 2); ew = zeros(E, 2); em = zeros(E, 3)
    eterms = [[TermT[], TermT[]] for e in 1:E]
    eu = zeros(Int, E); ev = zeros(Int, E); ep = zeros(Int, E)
    for e in 1:E
        for ax in 1:2
            k = vidx[(ax == 1 ? "drow_" : "dcol_") * string(e)]
            eaux[e, ax] = k
            elb[e, ax] = isfinite(vlb[k]) ? vlb[k] : 0.0
            eub[e, ax] = vub[k]
            ew[e, ax] = objc[k]
            g1 = ax == 1 ? "c10" : "c11"; g2 = ax == 1 ? "c12" : "c13"; g3 = ax == 1 ? "c14" : "c15"
            for s in 1:2, g in (g1, g2)
                rn = "$(g)_$(e)_$(s)"
                if haskey(rowof, rn)
                    tm = mkterm(rn, k)
                    tm === nothing || push!(eterms[e][ax], tm)
                end
            end
            rn = "$(g3)_$(e)"
            if haskey(rowof, rn)
                (ii, cc, r) = geqform(rowof[rn])
                if length(ii) == 1 && ii[1] == k && cc[1] < 0
                    eub[e, ax] = min(eub[e, ax], r / cc[1])
                end
            end
        end
        em[e, 1] = 1.0; em[e, 2] = 1.0; em[e, 3] = -Inf
        rn = "c9_$(e)"
        if haskey(rowof, rn)
            (ii, cc, r) = geqform(rowof[rn])
            cr = 0.0; c2 = 0.0
            for q in eachindex(ii)
                ii[q] == eaux[e, 1] && (cr += cc[q])
                ii[q] == eaux[e, 2] && (c2 += cc[q])
            end
            em[e, 1] = cr; em[e, 2] = c2; em[e, 3] = r
        end
        ents = Int[]
        for ax in 1:2, tm in eterms[e][ax], (a_, e_, c_) in tm[2]
            (e_ in ents) || push!(ents, e_)
        end
        if length(ents) >= 2
            eu[e] = ents[1]; ev[e] = ents[2]
            ep[e] = get(pairof, (min(ents[1], ents[2]), max(ents[1], ents[2])), 0)
        end
    end
    inc = [Int[] for i in 1:N]
    for e in 1:E
        eu[e] > 0 && push!(inc[eu[e]], e)
        (ev[e] > 0 && ev[e] != eu[e]) && push!(inc[ev[e]], e)
    end
    aaux = zeros(Int, 2, N); alb = zeros(2, N); aw = zeros(2, N); ac3 = zeros(2, N)
    aterms = [[TermT[] for i in 1:N] for ax in 1:2]
    for ax in 1:2, i in 1:N
        k = get(vidx, (ax == 1 ? "crow_" : "ccol_") * string(i), 0)
        aaux[ax, i] = k
        k == 0 && continue
        alb[ax, i] = isfinite(vlb[k]) ? vlb[k] : 0.0
        aw[ax, i] = objc[k]
        g = ax == 1 ? "c1" : "c2"
        for s in 1:2
            rn = "$(g)_$(i)_$(s)"
            if haskey(rowof, rn)
                tm = mkterm(rn, k)
                tm === nothing || push!(aterms[ax][i], tm)
            end
        end
    end
    r3 = -Inf
    let
        if haskey(rowof, "c3")
            (ii, cc, r) = geqform(rowof["c3"])
            r3 = r
            for q in eachindex(ii), ax in 1:2, i in 1:N
                aaux[ax, i] == ii[q] && (ac3[ax, i] += cc[q])
            end
        end
    end
    minratio = Inf
    amin = (0, 0)
    for ax in 1:2, i in 1:N
        if aaux[ax, i] > 0 && ac3[ax, i] > 1e-12 && aw[ax, i] / ac3[ax, i] < minratio
            minratio = aw[ax, i] / ac3[ax, i]
            amin = (ax, i)
        end
    end
    function devval(ax, i, pos, opts)
        v = alb[ax, i]
        for tm in aterms[ax][i]
            v = max(v, termval(tm, pos, opts))
        end
        return v
    end
    function anchorcost(pos, opts)
        c = 0.0; ssum = 0.0
        for ax in 1:2, i in 1:N
            d = devval(ax, i, pos, opts)
            c += aw[ax, i] * d
            ssum += ac3[ax, i] * d
        end
        if r3 - ssum > 1e-12
            c += minratio * (r3 - ssum)
        end
        return c
    end
    function edgeval(e, pos, opts)
        d1 = elb[e, 1]
        for tm in eterms[e][1]
            d1 = max(d1, termval(tm, pos, opts))
        end
        d2 = elb[e, 2]
        for tm in eterms[e][2]
            d2 = max(d2, termval(tm, pos, opts))
        end
        (d1 > eub[e, 1] + 1e-9 || d2 > eub[e, 2] + 1e-9) && return (Inf, d1, d2)
        cr = em[e, 1]; cc2 = em[e, 2]; rr = em[e, 3]
        dfc = rr - cr * d1 - cc2 * d2
        if dfc > 1e-12
            u1 = cr > 1e-12 ? ew[e, 1] / cr : Inf
            u2 = cc2 > 1e-12 ? ew[e, 2] / cc2 : Inf
            fa = u1 <= u2 ? 1 : 2
            for ax2 in (fa, 3 - fa)
                cf = ax2 == 1 ? cr : cc2
                cf > 1e-12 || continue
                room = ax2 == 1 ? eub[e, 1] - d1 : eub[e, 2] - d2
                ic = min(room, dfc / cf)
                ic > 0 || continue
                if ax2 == 1
                    d1 += ic
                else
                    d2 += ic
                end
                dfc -= ic * cf
                dfc <= 1e-12 && break
            end
            dfc > 1e-9 && return (Inf, d1, d2)
        end
        return (ew[e, 1] * d1 + ew[e, 2] * d2, d1, d2)
    end
    function totalcost(pos, opts)
        c = 0.0
        for e in 1:E
            c += edgeval(e, pos, opts)[1]
        end
        return c + anchorcost(pos, opts)
    end
    function localcost(ax, i, pos, opts, soth)
        c = 0.0
        for e in inc[i]
            c += edgeval(e, pos, opts)[1]
        end
        d = devval(ax, i, pos, opts)
        c += aw[ax, i] * d
        s2 = soth + ac3[ax, i] * d
        if r3 - s2 > 1e-12
            c += minratio * (r3 - s2)
        end
        return c
    end
    function setcost(affE, setS, ax, soth, pos, opts)
        c = 0.0
        for e in affE
            c += edgeval(e, pos, opts)[1]
        end
        s2 = soth
        for a in setS
            d = devval(ax, a, pos, opts)
            c += aw[ax, a] * d
            s2 += ac3[ax, a] * d
        end
        if r3 - s2 > 1e-12
            c += minratio * (r3 - s2)
        end
        return c
    end
    function assemble(pos, opts)
        x = zeros(nv)
        for k in 1:nv
            v = 0.0
            isfinite(vlb[k]) && (v = max(v, vlb[k]))
            isfinite(vub[k]) && (v = min(v, vub[k]))
            x[k] = visint[k] ? round(v) : v
        end
        for ax in 1:2, i in 1:N
            x[posidx[ax][i]] = pos[ax, i]
        end
        for p in 1:P, k in 1:4
            x[zidx[p, k]] = opts[p] == k ? 1.0 : 0.0
        end
        ssum = 0.0
        for ax in 1:2, i in 1:N
            aaux[ax, i] > 0 || continue
            d = devval(ax, i, pos, opts)
            x[aaux[ax, i]] = d
            ssum += ac3[ax, i] * d
        end
        if r3 - ssum > 1e-12 && amin[1] > 0
            x[aaux[amin[1], amin[2]]] += (r3 - ssum) / ac3[amin[1], amin[2]]
        end
        for e in 1:E
            res = edgeval(e, pos, opts)
            x[eaux[e, 1]] = res[2]
            x[eaux[e, 2]] = res[3]
        end
        return x
    end
    function isfeas(x)
        for k in 1:nv
            (x[k] < vlb[k] - 1e-6 || x[k] > vub[k] + 1e-6) && return false
            (visint[k] && abs(x[k] - round(x[k])) > 1e-6) && return false
        end
        for t in eachindex(rnames)
            a = 0.0
            ii = ridx[t]; cc = rcoef[t]
            for q in eachindex(ii)
                a += cc[q] * x[ii[q]]
            end
            tol = 1e-6 * max(1.0, abs(rrhs[t]))
            if rsense[t] == :geq
                a < rrhs[t] - tol && return false
            elseif rsense[t] == :leq
                a > rrhs[t] + tol && return false
            else
                abs(a - rrhs[t]) > tol && return false
            end
        end
        return true
    end
    function buildadj(opts)
        inA = [[Int[] for i in 1:N] for ax in 1:2]
        outA = [[Int[] for i in 1:N] for ax in 1:2]
        for p in 1:P
            k = opts[p]
            k == 0 && continue
            push!(outA[arcAx[p, k]][arcT[p, k]], p)
            push!(inA[arcAx[p, k]][arcH[p, k]], p)
        end
        return (inA, outA)
    end
    function decode(opts, init)
        adj = buildadj(opts)
        inA = adj[1]; outA = adj[2]
        dpos = zeros(Int, 2, N)
        for ax in 1:2
            indeg = zeros(Int, N)
            for i in 1:N
                indeg[i] = length(inA[ax][i])
            end
            order = Int[]
            for i in 1:N
                indeg[i] == 0 && push!(order, i)
            end
            head = 1
            while head <= length(order)
                a = order[head]
                head += 1
                for p in outA[ax][a]
                    b = arcH[p, opts[p]]
                    indeg[b] -= 1
                    indeg[b] == 0 && push!(order, b)
                end
            end
            length(order) < N && return nothing
            Ev = copy(wlb[ax])
            for a in order, p in outA[ax][a]
                b = arcH[p, opts[p]]
                Ev[b] = max(Ev[b], Ev[a] + arcG[p, opts[p]])
            end
            for i in 1:N
                Ev[i] > wub[ax][i] && return nothing
            end
            Lv = copy(wub[ax])
            for a in reverse(order), p in outA[ax][a]
                b = arcH[p, opts[p]]
                Lv[a] = min(Lv[a], Lv[b] - arcG[p, opts[p]])
            end
            xv = zeros(Int, N)
            for i in 1:N
                v = init[ax, i]
                vi = isfinite(v) ? round(Int, clamp(v, -1.0e8, 1.0e8)) : Ev[i]
                xv[i] = clamp(vi, Ev[i], Lv[i])
            end
            for a in order, p in outA[ax][a]
                b = arcH[p, opts[p]]
                xv[b] = max(xv[b], xv[a] + arcG[p, opts[p]])
            end
            for i in 1:N
                dpos[ax, i] = xv[i]
            end
        end
        return (dpos, inA, outA)
    end
    function cdesc!(pos, opts, inA, outA, rounds, dl)
        devs = zeros(2, N)
        ssum = 0.0
        for ax in 1:2, i in 1:N
            devs[ax, i] = devval(ax, i, pos, opts)
            ssum += ac3[ax, i] * devs[ax, i]
        end
        for rd in 1:rounds
            moved = false
            for ax in 1:2, i in 1:N
                time() > dl && return pos
                lo = wlb[ax][i]; hi = wub[ax][i]
                for p in inA[ax][i]
                    lo = max(lo, pos[ax, arcT[p, opts[p]]] + arcG[p, opts[p]])
                end
                for p in outA[ax][i]
                    hi = min(hi, pos[ax, arcH[p, opts[p]]] - arcG[p, opts[p]])
                end
                lo > hi && continue
                cur = pos[ax, i]
                soth = ssum - ac3[ax, i] * devs[ax, i]
                bc = localcost(ax, i, pos, opts, soth)
                bx = cur
                if hi - lo <= 400
                    for x in lo:hi
                        x == cur && continue
                        pos[ax, i] = x
                        c = localcost(ax, i, pos, opts, soth)
                        if c < bc - 1e-9
                            bc = c; bx = x
                        end
                    end
                else
                    stp = cld(hi - lo, 200)
                    xs = collect(lo:stp:hi)
                    push!(xs, hi)
                    for x in xs
                        pos[ax, i] = x
                        c = localcost(ax, i, pos, opts, soth)
                        if c < bc - 1e-9
                            bc = c; bx = x
                        end
                    end
                    c0 = bx
                    for x in max(lo, c0 - stp):min(hi, c0 + stp)
                        pos[ax, i] = x
                        c = localcost(ax, i, pos, opts, soth)
                        if c < bc - 1e-9
                            bc = c; bx = x
                        end
                    end
                end
                pos[ax, i] = bx
                if bx != cur
                    moved = true
                end
                nd = devval(ax, i, pos, opts)
                devs[ax, i] = nd
                ssum = soth + ac3[ax, i] * nd
            end
            moved || break
        end
        return pos
    end
    function clusterpass!(pos, opts, inA, outA, dl)
        cp_improved = false
        cp_mark = falses(N)
        cp_emark = falses(E)
        for ax in 1:2, i in 1:N, sdir in (1, -1)
            time() > dl && return cp_improved
            fill!(cp_mark, false)
            cp_S = Int[i]
            cp_mark[i] = true
            hh = 1
            while hh <= length(cp_S)
                a = cp_S[hh]
                hh += 1
                if sdir == 1
                    for p in outA[ax][a]
                        b = arcH[p, opts[p]]
                        if !cp_mark[b] && pos[ax, b] - pos[ax, a] - arcG[p, opts[p]] <= 0
                            cp_mark[b] = true; push!(cp_S, b)
                        end
                    end
                else
                    for p in inA[ax][a]
                        b = arcT[p, opts[p]]
                        if !cp_mark[b] && pos[ax, a] - pos[ax, b] - arcG[p, opts[p]] <= 0
                            cp_mark[b] = true; push!(cp_S, b)
                        end
                    end
                end
            end
            cp_lim = 200
            for a in cp_S
                cp_lim = min(cp_lim, sdir == 1 ? wub[ax][a] - pos[ax, a] : pos[ax, a] - wlb[ax][a])
                if sdir == 1
                    for p in outA[ax][a]
                        b = arcH[p, opts[p]]
                        cp_mark[b] && continue
                        cp_lim = min(cp_lim, pos[ax, b] - pos[ax, a] - arcG[p, opts[p]])
                    end
                else
                    for p in inA[ax][a]
                        b = arcT[p, opts[p]]
                        cp_mark[b] && continue
                        cp_lim = min(cp_lim, pos[ax, a] - pos[ax, b] - arcG[p, opts[p]])
                    end
                end
            end
            cp_lim < 1 && continue
            fill!(cp_emark, false)
            cp_affE = Int[]
            for a in cp_S, e in inc[a]
                if !cp_emark[e]
                    cp_emark[e] = true; push!(cp_affE, e)
                end
            end
            cp_soth = 0.0
            for ax2 in 1:2, j in 1:N
                (ax2 == ax && cp_mark[j]) && continue
                cp_soth += ac3[ax2, j] * devval(ax2, j, pos, opts)
            end
            cp_base = setcost(cp_affE, cp_S, ax, cp_soth, pos, opts)
            cp_bd = 0
            cp_bc = cp_base
            for dlt in 1:cp_lim
                for a in cp_S
                    pos[ax, a] += sdir
                end
                cv = setcost(cp_affE, cp_S, ax, cp_soth, pos, opts)
                if cv < cp_bc - 1e-9
                    cp_bc = cv; cp_bd = dlt
                end
            end
            for a in cp_S
                pos[ax, a] -= sdir * (cp_lim - cp_bd)
            end
            cp_bd > 0 && (cp_improved = true)
        end
        return cp_improved
    end
    function fulldesc!(pos, opts, inA, outA, maxr, dl)
        for rr in 1:maxr
            cdesc!(pos, opts, inA, outA, 2, dl)
            time() > dl && break
            clusterpass!(pos, opts, inA, outA, dl) || break
        end
        return pos
    end
    function evalopts(nop, init, depth)
        dd0 = decode(nop, init)
        dd0 === nothing && return nothing
        fulldesc!(dd0[1], nop, dd0[2], dd0[3], depth, deadline)
        return (totalcost(dd0[1], nop), dd0)
    end
    function relocs(pos)
        outl = Tuple{Int,Int,Int}[]
        seen = Set{Tuple{Int,Int,Int}}()
        for i in 1:N, e in inc[i]
            j = eu[e] == i ? ev[e] : eu[e]
            (j <= 0 || j == i) && continue
            p = get(pairof, (min(i, j), max(i, j)), 0)
            p == 0 && continue
            for k in 1:4
                ax = arcAx[p, k]; oth = 3 - ax
                vv = arcH[p, k] == i ? Int(pos[ax, j]) + arcG[p, k] : Int(pos[ax, j]) - arcG[p, k]
                vv = clamp(vv, wlb[ax][i], wub[ax][i])
                for ov in (Int(pos[oth, j]), Int(pos[oth, i]))
                    ov2 = clamp(ov, wlb[oth][i], wub[oth][i])
                    tr = ax == 1 ? vv : ov2
                    tc = ax == 1 ? ov2 : vv
                    (tr == pos[1, i] && tc == pos[2, i]) && continue
                    key = (i, tr, tc)
                    key in seen && continue
                    push!(seen, key); push!(outl, key)
                end
            end
        end
        return outl
    end
    function relocopts(i, tr, tc, pos, opts)
        nop = copy(opts)
        init = Float64.(pos)
        init[1, i] = tr; init[2, i] = tc
        for j in 1:N
            j == i && continue
            p = get(pairof, (min(i, j), max(i, j)), 0)
            p == 0 && continue
            bk = opts[p]
            bv = init[arcAx[p, bk], arcH[p, bk]] - init[arcAx[p, bk], arcT[p, bk]] - arcG[p, bk]
            for k in 1:4
                sl = init[arcAx[p, k], arcH[p, k]] - init[arcAx[p, k], arcT[p, k]] - arcG[p, k]
                if sl > bv + 1e-9
                    bv = sl; bk = k
                end
            end
            nop[p] = bk
        end
        return (nop, init)
    end
    function bestreloc(pos, opts, curcost)
        rl = relocs(pos)
        bcost = curcost
        bres = nothing
        for tq in rl
            time() > deadline && break
            ro = relocopts(tq[1], tq[2], tq[3], pos, opts)
            rv = evalopts(ro[1], ro[2], 1)
            rv === nothing && continue
            if rv[1] < bcost - 1e-9
                bcost = rv[1]
                bres = (rv[1], ro[1], rv[2])
            end
        end
        return bres
    end
    pairsOf = [Tuple{Int,Int}[] for i in 1:N]
    for p in 1:P
        a = arcT[p, 1]; b = arcH[p, 1]
        (a > 0 && b > 0 && a != b) || continue
        push!(pairsOf[a], (b, p)); push!(pairsOf[b], (a, p))
    end
    edgesOfPair = [Int[] for p in 1:P]
    for e in 1:E
        ep[e] > 0 && push!(edgesOfPair[ep[e]], e)
    end
    sat(p, k, pos) = pos[arcAx[p, k], arcH[p, k]] - pos[arcAx[p, k], arcT[p, k]] >= arcG[p, k]
    function candvals(ax, i, pos)
        lo = wlb[ax][i]; hi = wub[ax][i]
        vals = Int[Int(pos[ax, i]), lo, hi]
        for (j, p) in pairsOf[i]
            b = Int(pos[ax, j])
            for o in -2:2
                push!(vals, b + o)
            end
            for k in 1:4
                if arcAx[p, k] == ax
                    push!(vals, b + arcG[p, k]); push!(vals, b - arcG[p, k])
                end
            end
        end
        for tm in aterms[ax][i]
            if length(tm[2]) == 1
                c_ = tm[2][1][3]
                if abs(c_) > 1e-12
                    x0 = -tm[1] / c_
                    if isfinite(x0) && abs(x0) < 1.0e8
                        push!(vals, floor(Int, x0)); push!(vals, ceil(Int, x0))
                    end
                end
            end
        end
        outv = Int[]
        for v in vals
            (v >= lo && v <= hi) && push!(outv, v)
        end
        return sort(unique(outv))
    end
    function cellcost(i, pos, opts, soth)
        c = 0.0
        for e in inc[i]
            p = ep[e]
            if p == 0
                c += edgeval(e, pos, opts)[1]
                continue
            end
            sv = opts[p]
            bv = Inf
            for k in 1:4
                sat(p, k, pos) || continue
                opts[p] = k
                v = edgeval(e, pos, opts)[1]
                v < bv && (bv = v)
            end
            opts[p] = sv
            c += bv
        end
        d1 = devval(1, i, pos, opts); d2 = devval(2, i, pos, opts)
        c += aw[1, i] * d1 + aw[2, i] * d2
        s2 = soth + ac3[1, i] * d1 + ac3[2, i] * d2
        if r3 - s2 > 1e-12
            c += minratio * (r3 - s2)
        end
        return c
    end
    function setopts!(i, pos, opts)
        for (j, p) in pairsOf[i]
            if !sat(p, opts[p], pos)
                bk = opts[p]; bs = -Inf
                for k in 1:4
                    sl = pos[arcAx[p, k], arcH[p, k]] - pos[arcAx[p, k], arcT[p, k]] - arcG[p, k]
                    if sl > bs
                        bs = sl; bk = k
                    end
                end
                opts[p] = bk
            end
            if !isempty(edgesOfPair[p])
                curk = opts[p]
                bk = curk
                bv = 0.0
                for e in edgesOfPair[p]
                    bv += edgeval(e, pos, opts)[1]
                end
                for k in 1:4
                    k == curk && continue
                    sat(p, k, pos) || continue
                    opts[p] = k
                    v = 0.0
                    for e in edgesOfPair[p]
                        v += edgeval(e, pos, opts)[1]
                    end
                    if v < bv - 1e-9
                        bv = v; bk = k
                    end
                end
                opts[p] = bk
            end
        end
        return opts
    end
    function relocentity!(i, pos, opts, dl)
        r0 = pos[1, i]; c0 = pos[2, i]
        wr = wub[1][i] - wlb[1][i] + 1; wc = wub[2][i] - wlb[2][i] + 1
        usegrid = wr > 0 && wc > 0 && wr * wc <= 25000
        rs = usegrid ? collect(wlb[1][i]:wub[1][i]) : candvals(1, i, pos)
        cs = usegrid ? collect(wlb[2][i]:wub[2][i]) : candvals(2, i, pos)
        pl = pairsOf[i]
        soth = 0.0
        for ax2 in 1:2, j in 1:N
            j == i && continue
            soth += ac3[ax2, j] * devval(ax2, j, pos, opts)
        end
        bestv = cellcost(i, pos, opts, soth)
        br = r0; bc = c0
        for r in rs
            time() > dl && break
            pos[1, i] = r
            for c in cs
                (r == r0 && c == c0) && continue
                pos[2, i] = c
                feas = true
                for (j, p) in pl
                    ok = false
                    for k in 1:4
                        if sat(p, k, pos)
                            ok = true
                            break
                        end
                    end
                    if !ok
                        feas = false
                        break
                    end
                end
                feas || continue
                v = cellcost(i, pos, opts, soth)
                if v < bestv - 1e-9
                    bestv = v; br = r; bc = c
                end
            end
        end
        pos[1, i] = r0; pos[2, i] = c0
        (br == r0 && bc == c0) && return false
        oldc = totalcost(pos, opts)
        oldop = copy(opts)
        pos[1, i] = br; pos[2, i] = bc
        setopts!(i, pos, opts)
        newc = totalcost(pos, opts)
        if newc < oldc - 1e-9
            return true
        end
        pos[1, i] = r0; pos[2, i] = c0
        copyto!(opts, oldop)
        return false
    end
    function relocpass!(pos, opts, dl)
        imp = false
        for i in 1:N
            time() > dl && break
            relocentity!(i, pos, opts, dl) && (imp = true)
        end
        return imp
    end
    function ls!(pos, opts, maxr, dl)
        adj = buildadj(opts)
        for rr in 1:maxr
            fulldesc!(pos, opts, adj[1], adj[2], 4, dl)
            time() > dl && break
            imp = relocpass!(pos, opts, dl)
            adj = buildadj(opts)
            imp || break
        end
        return adj
    end
    cpos0 = zeros(Float64, 2, N)
    for ax in 1:2, i in 1:N
        cpos0[ax, i] = fsx[posidx[ax][i]]
    end
    copts = zeros(Int, P)
    for p in 1:P
        bk = 1; bv = -Inf
        for k in 1:4
            if fsx[zidx[p, k]] > bv
                bv = fsx[zidx[p, k]]; bk = k
            end
        end
        copts[p] = bk
    end
    dec0 = decode(copts, cpos0)
    dec0 === nothing && return retfs("decode_failed")
    cpos = dec0[1]
    edgeP = Int[]
    for p in 1:P
        isempty(edgesOfPair[p]) || push!(edgeP, p)
    end
    edgePairsOf = [Int[] for i in 1:N]
    for p in edgeP
        pa1 = arcT[p, 1]; pb1 = arcH[p, 1]
        pa1 > 0 && push!(edgePairsOf[pa1], p)
        (pb1 > 0 && pb1 != pa1) && push!(edgePairsOf[pb1], p)
    end
    sa_nbrs = [Tuple{Int,Int}[] for i in 1:N]
    for e in 1:E
        (ep[e] > 0 && eu[e] > 0 && ev[e] > 0 && eu[e] != ev[e]) || continue
        push!(sa_nbrs[eu[e]], (ev[e], ep[e]))
        push!(sa_nbrs[ev[e]], (eu[e], ep[e]))
    end
    sa_groups = Vector{Vector{Int}}()
    for e in 1:E
        (eu[e] > 0 && ev[e] > 0 && eu[e] != ev[e]) || continue
        gseen = falses(N)
        gseen[eu[e]] = true
        gstk = Int[eu[e]]
        while !isempty(gstk)
            ga = pop!(gstk)
            for e2 in inc[ga]
                e2 == e && continue
                go = eu[e2] == ga ? ev[e2] : eu[e2]
                (go > 0 && !gseen[go]) || continue
                gseen[go] = true
                push!(gstk, go)
            end
        end
        gseen[ev[e]] && continue
        gA = Int[q for q in 1:N if gseen[q]]
        gB = Int[q for q in 1:N if !gseen[q]]
        (length(gA) >= 2 && length(gA) < N) && push!(sa_groups, gA)
        (length(gB) >= 2 && length(gB) < N) && push!(sa_groups, gB)
    end
    sa_pen(sa_s) = (r3 - sa_s > 1e-12) ? minratio * (r3 - sa_s) : 0.0
    function sa_paircost(p, pos, opts)
        sa_sv = opts[p]
        sa_bv = Inf
        for k in 1:4
            sat(p, k, pos) || continue
            opts[p] = k
            sa_v = 0.0
            for e in edgesOfPair[p]
                sa_v += edgeval(e, pos, opts)[1]
            end
            sa_v < sa_bv && (sa_bv = sa_v)
        end
        opts[p] = sa_sv
        return sa_bv
    end
    function sa_feasM(sa_M, pos)
        for a in sa_M
            for (j, p) in pairsOf[a]
                sa_ok = false
                for k in 1:4
                    if sat(p, k, pos)
                        sa_ok = true
                        break
                    end
                end
                sa_ok || return false
            end
        end
        return true
    end
    function sa_fullcalc(pos, opts, pc, ec, dev)
        sa_c = 0.0
        for p in edgeP
            pc[p] = sa_paircost(p, pos, opts)
            sa_c += pc[p]
        end
        for e in 1:E
            if ep[e] == 0
                ec[e] = edgeval(e, pos, opts)[1]
                sa_c += ec[e]
            end
        end
        sa_s = 0.0
        for ax in 1:2, i in 1:N
            dev[ax, i] = devval(ax, i, pos, opts)
            sa_c += aw[ax, i] * dev[ax, i]
            sa_s += ac3[ax, i] * dev[ax, i]
        end
        return (sa_c + sa_pen(sa_s), sa_s)
    end
    function sa_next!(rs)
        x0 = rs[]
        x0 = xor(x0, x0 << 13)
        x0 = xor(x0, x0 >> 7)
        x0 = xor(x0, x0 << 17)
        rs[] = x0
        return x0
    end
    sa_randint(rs, n) = Int(sa_next!(rs) % UInt64(max(n, 1))) + 1
    sa_randf(rs) = Float64(sa_next!(rs) >> 11) * 1.1102230246251565e-16
    function sa_search(sa_start, sa_dl)
        sa_pos = copy(sa_start)
        sa_opts = copy(copts)
        sa_pc = zeros(P); sa_ec = zeros(E); sa_dev = zeros(2, N)
        sa_fc = sa_fullcalc(sa_pos, sa_opts, sa_pc, sa_ec, sa_dev)
        sa_cost = sa_fc[1]; sa_ss = sa_fc[2]
        isfinite(sa_cost) || return (copy(sa_start), Inf, 0)
        sa_bestpos = copy(sa_pos); sa_bestc = sa_cost
        sa_w = 0.0
        for e in 1:E, ax in 1:2
            sa_w = max(sa_w, abs(ew[e, ax]))
        end
        sa_w <= 0 && (sa_w = 1.0)
        sa_T0 = 2.0 * sa_w; sa_T1 = 0.02 * sa_w
        sa_T0c = sa_T0
        sa_T = sa_T0
        sa_rs = Ref{UInt64}(0x2545F4914F6CDD1D)
        sa_tstart = time()
        sa_span = max(sa_dl - sa_tstart, 1e-3)
        sa_ncyc = 3
        sa_cyc = 1
        sa_M = Int[]; sa_or = Int[]; sa_oc = Int[]
        sa_npc = zeros(P); sa_nec = zeros(E); sa_nd = zeros(2, N)
        sa_stamp = zeros(Int, P); sa_estamp = zeros(Int, E); sa_tick = 0
        sa_affP = Int[]; sa_affE = Int[]
        sa_mags = (1, 1, 1, 2, 2, 3, 4, 6, 10)
        sa_iter = 0
        while true
            sa_iter += 1
            if sa_iter % 128 == 1
                sa_now = time()
                sa_now >= sa_dl && break
                sa_fr = (sa_now - sa_tstart) / sa_span * sa_ncyc
                sa_cn = clamp(floor(Int, sa_fr) + 1, 1, sa_ncyc)
                if sa_cn != sa_cyc
                    sa_cyc = sa_cn
                    copyto!(sa_pos, sa_bestpos)
                    sa_fc = sa_fullcalc(sa_pos, sa_opts, sa_pc, sa_ec, sa_dev)
                    sa_cost = sa_fc[1]; sa_ss = sa_fc[2]
                    sa_T0c = 0.35 * sa_T0
                end
                sa_loc = clamp(sa_fr - (sa_cyc - 1), 0.0, 1.0)
                sa_T = sa_T0c * (sa_T1 / sa_T0c)^sa_loc
            end
            empty!(sa_M); empty!(sa_or); empty!(sa_oc)
            sa_u = sa_randf(sa_rs)
            if sa_u < 0.38
                i1 = sa_randint(sa_rs, N); ax1 = sa_randint(sa_rs, 2)
                mg = sa_mags[sa_randint(sa_rs, length(sa_mags))]
                sa_randint(sa_rs, 2) == 1 && (mg = -mg)
                push!(sa_M, i1); push!(sa_or, sa_pos[1, i1]); push!(sa_oc, sa_pos[2, i1])
                sa_pos[ax1, i1] += mg
            elseif sa_u < 0.70
                i1 = sa_randint(sa_rs, N)
                isempty(sa_nbrs[i1]) && continue
                nb1 = sa_nbrs[i1][sa_randint(sa_rs, length(sa_nbrs[i1]))]
                j1 = nb1[1]; p1 = nb1[2]
                k1 = sa_randint(sa_rs, 4)
                ax1 = arcAx[p1, k1]; ox1 = 3 - ax1
                hd1 = arcH[p1, k1] == i1
                nv1 = hd1 ? sa_pos[ax1, j1] + arcG[p1, k1] : sa_pos[ax1, j1] - arcG[p1, k1]
                if sa_randint(sa_rs, 4) == 1
                    nv1 += hd1 ? 1 : -1
                end
                ov1 = sa_pos[ox1, j1] + sa_randint(sa_rs, 9) - 5
                push!(sa_M, i1); push!(sa_or, sa_pos[1, i1]); push!(sa_oc, sa_pos[2, i1])
                sa_pos[ax1, i1] = nv1; sa_pos[ox1, i1] = ov1
            elseif sa_u < 0.80
                N < 2 && continue
                i1 = sa_randint(sa_rs, N); j1 = sa_randint(sa_rs, N - 1)
                j1 >= i1 && (j1 += 1)
                push!(sa_M, i1); push!(sa_or, sa_pos[1, i1]); push!(sa_oc, sa_pos[2, i1])
                push!(sa_M, j1); push!(sa_or, sa_pos[1, j1]); push!(sa_oc, sa_pos[2, j1])
                sa_pos[1, i1] = sa_or[2]; sa_pos[2, i1] = sa_oc[2]
                sa_pos[1, j1] = sa_or[1]; sa_pos[2, j1] = sa_oc[1]
            elseif sa_u < 0.95
                isempty(sa_groups) && continue
                g1 = sa_groups[sa_randint(sa_rs, length(sa_groups))]
                ax1 = sa_randint(sa_rs, 2)
                mg = sa_randint(sa_rs, 3)
                sa_randint(sa_rs, 2) == 1 && (mg = -mg)
                for a in g1
                    push!(sa_M, a); push!(sa_or, sa_pos[1, a]); push!(sa_oc, sa_pos[2, a])
                    sa_pos[ax1, a] += mg
                end
            else
                i1 = sa_randint(sa_rs, N)
                push!(sa_M, i1); push!(sa_or, sa_pos[1, i1]); push!(sa_oc, sa_pos[2, i1])
                sa_pos[1, i1] = wlb[1][i1] + sa_randint(sa_rs, wub[1][i1] - wlb[1][i1] + 1) - 1
                sa_pos[2, i1] = wlb[2][i1] + sa_randint(sa_rs, wub[2][i1] - wlb[2][i1] + 1) - 1
            end
            sa_okm = true
            for a in sa_M
                if sa_pos[1, a] < wlb[1][a] || sa_pos[1, a] > wub[1][a] || sa_pos[2, a] < wlb[2][a] || sa_pos[2, a] > wub[2][a]
                    sa_okm = false
                    break
                end
            end
            sa_okm && (sa_okm = sa_feasM(sa_M, sa_pos))
            if !sa_okm
                for q in eachindex(sa_M)
                    sa_pos[1, sa_M[q]] = sa_or[q]; sa_pos[2, sa_M[q]] = sa_oc[q]
                end
                continue
            end
            sa_tick += 1
            empty!(sa_affP); empty!(sa_affE)
            for a in sa_M
                for p in edgePairsOf[a]
                    if sa_stamp[p] != sa_tick
                        sa_stamp[p] = sa_tick; push!(sa_affP, p)
                    end
                end
                for e in inc[a]
                    if ep[e] == 0 && sa_estamp[e] != sa_tick
                        sa_estamp[e] = sa_tick; push!(sa_affE, e)
                    end
                end
            end
            sa_dlt = 0.0
            sa_bad = false
            for p in sa_affP
                sa_v1 = sa_paircost(p, sa_pos, sa_opts)
                if !isfinite(sa_v1)
                    sa_bad = true
                    break
                end
                sa_npc[p] = sa_v1
                sa_dlt += sa_v1 - sa_pc[p]
            end
            if !sa_bad
                for e in sa_affE
                    sa_v1 = edgeval(e, sa_pos, sa_opts)[1]
                    if !isfinite(sa_v1)
                        sa_bad = true
                        break
                    end
                    sa_nec[e] = sa_v1
                    sa_dlt += sa_v1 - sa_ec[e]
                end
            end
            sa_nss = sa_ss
            if !sa_bad
                for a in sa_M, ax in 1:2
                    sa_d0 = devval(ax, a, sa_pos, sa_opts)
                    sa_nd[ax, a] = sa_d0
                    sa_dlt += aw[ax, a] * (sa_d0 - sa_dev[ax, a])
                    sa_nss += ac3[ax, a] * (sa_d0 - sa_dev[ax, a])
                end
                sa_dlt += sa_pen(sa_nss) - sa_pen(sa_ss)
            end
            sa_take = !sa_bad && isfinite(sa_dlt) && (sa_dlt <= 1e-12 || sa_randf(sa_rs) < exp(-sa_dlt / sa_T))
            if sa_take
                for p in sa_affP
                    sa_pc[p] = sa_npc[p]
                end
                for e in sa_affE
                    sa_ec[e] = sa_nec[e]
                end
                for a in sa_M, ax in 1:2
                    sa_dev[ax, a] = sa_nd[ax, a]
                end
                sa_ss = sa_nss
                sa_cost += sa_dlt
                if sa_cost < sa_bestc - 1e-9
                    sa_bestc = sa_cost
                    copyto!(sa_bestpos, sa_pos)
                end
            else
                for q in eachindex(sa_M)
                    sa_pos[1, sa_M[q]] = sa_or[q]; sa_pos[2, sa_M[q]] = sa_oc[q]
                end
            end
        end
        return (sa_bestpos, sa_bestc, sa_iter)
    end
    function sa_toopts(pos)
        sa_o = copy(copts)
        for p in 1:P
            if !isempty(edgesOfPair[p])
                sa_bk = 0; sa_bv = Inf
                for k in 1:4
                    sat(p, k, pos) || continue
                    sa_o[p] = k
                    sa_v = 0.0
                    for e in edgesOfPair[p]
                        sa_v += edgeval(e, pos, sa_o)[1]
                    end
                    if sa_bk == 0 || sa_v < sa_bv - 1e-12
                        sa_bv = sa_v; sa_bk = k
                    end
                end
                sa_o[p] = sa_bk == 0 ? copts[p] : sa_bk
            elseif !sat(p, sa_o[p], pos)
                sa_bk = sa_o[p]; sa_bs = -Inf
                for k in 1:4
                    sa_sl = pos[arcAx[p, k], arcH[p, k]] - pos[arcAx[p, k], arcT[p, k]] - arcG[p, k]
                    if sa_sl > sa_bs
                        sa_bs = sa_sl; sa_bk = k
                    end
                end
                sa_o[p] = sa_bk
            end
        end
        return sa_o
    end
    sa_dlA = time() + 0.55 * max(0.0, deadline - time())
    sa_res = sa_search(cpos, sa_dlA)
    sa_used = false
    if isfinite(sa_res[2])
        sa_op = sa_toopts(sa_res[1])
        sa_x = assemble(sa_res[1], sa_op)
        if isfeas(sa_x) && totalcost(sa_res[1], sa_op) < totalcost(cpos, copts) - 1e-9
            cpos = copy(sa_res[1]); copts = sa_op; sa_used = true
        end
    end
    adjI = ls!(cpos, copts, 10, deadline)
    cin = adjI[1]; cout = adjI[2]
    curc = totalcost(cpos, copts)
    bestc = curc
    bestpos = copy(cpos)
    bestopts = copy(copts)
    isedgep = falses(P)
    endpoint = falses(N)
    for e in 1:E
        ep[e] > 0 && (isedgep[ep[e]] = true)
        eu[e] > 0 && (endpoint[eu[e]] = true)
        ev[e] > 0 && (endpoint[ev[e]] = true)
    end
    tabu = zeros(Int, P)
    niter = 0
    tenure = 3 + min(7, div(P, 10))
    noimp = 0
    nacc = 0
    nrel = 0
    npert = 0
    while time() < deadline
        niter += 1
        pri = Int[]; sec = Int[]; rest = Int[]
        for p in 1:P
            k = copts[p]; ax = arcAx[p, k]
            sl = cpos[ax, arcH[p, k]] - cpos[ax, arcT[p, k]] - arcG[p, k]
            if isedgep[p] || (sl <= 0 && (endpoint[arcT[p, k]] || endpoint[arcH[p, k]]))
                push!(pri, p)
            elseif sl <= 1
                push!(sec, p)
            else
                push!(rest, p)
            end
        end
        cand = copy(pri)
        ns = min(length(sec), max(10, 40 - length(pri)))
        for q in 1:ns
            push!(cand, sec[mod1(niter + q - 1, length(sec))])
        end
        nr = min(length(rest), 6)
        for q in 1:nr
            push!(cand, rest[mod1(niter * 5 + q - 1, length(rest))])
        end
        mvbest = Inf; mvp = 0; mvk = 0; mvdec = nothing
        posf = Float64.(cpos)
        for p in cand
            time() > deadline && break
            for k in 1:4
                k == copts[p] && continue
                nop = copy(copts)
                nop[p] = k
                rv = evalopts(nop, posf, 1)
                rv === nothing && continue
                cv = rv[1]
                (tabu[p] > niter && !(cv < bestc - 1e-9)) && continue
                if cv < mvbest - 1e-9
                    mvbest = cv; mvp = p; mvk = k; mvdec = rv[2]
                end
            end
        end
        time() > deadline && break
        if mvp > 0
            copts[mvp] = mvk
            cpos = mvdec[1]
            aa = ls!(cpos, copts, 3, deadline)
            cin = aa[1]; cout = aa[2]
            curc = totalcost(cpos, copts)
            tabu[mvp] = niter + tenure
            nacc += 1
            if curc < bestc - 1e-9
                bestc = curc; bestpos = copy(cpos); bestopts = copy(copts); noimp = 0
            else
                noimp += 1
            end
        end
        time() > deadline && break
        if mvp == 0 || (noimp > 0 && noimp % 5 == 0)
            br = bestreloc(cpos, copts, curc)
            if br !== nothing
                copts = br[2]; cpos = br[3][1]
                aa = ls!(cpos, copts, 3, deadline)
                cin = aa[1]; cout = aa[2]
                curc = totalcost(cpos, copts)
                nrel += 1
                if curc < bestc - 1e-9
                    bestc = curc; bestpos = copy(cpos); bestopts = copy(copts); noimp = 0
                end
                continue
            end
        end
        time() > deadline && break
        if mvp == 0 || noimp >= 25
            rcl = relocs(bestpos)
            L = length(rcl)
            pdone = false
            for q in 0:(L - 1)
                time() > deadline && break
                idx = mod1(1 + npert * 7 + q, L)
                tq = rcl[idx]
                ro = relocopts(tq[1], tq[2], tq[3], bestpos, bestopts)
                dd = decode(ro[1], ro[2])
                dd === nothing && continue
                copts = ro[1]; cpos = dd[1]
                aa = ls!(cpos, copts, 3, deadline)
                cin = aa[1]; cout = aa[2]
                curc = totalcost(cpos, copts)
                pdone = true
                break
            end
            npert += 1
            fill!(tabu, 0)
            noimp = 0
            if pdone
                if curc < bestc - 1e-9
                    bestc = curc; bestpos = copy(cpos); bestopts = copy(copts)
                end
            else
                mvp == 0 && break
                cpos = copy(bestpos); copts = copy(bestopts)
                adj0 = buildadj(copts)
                cin = adj0[1]; cout = adj0[2]
                curc = bestc
            end
        end
    end
    xb = assemble(bestpos, bestopts)
    if isfeas(xb) && sgn * objval(xb) < fsobj - 1e-7
        vv = Dict{String,Float64}()
        for k in 1:nv
            vv[vnames[k]] = xb[k]
        end
        diag = Dict{String,Any}("improved" => true, "iterations" => niter, "accepted" => nacc, "relocations" => nrel, "perturbations" => npert, "sa_iters" => sa_res[3], "sa_used" => sa_used, "start_obj" => sgn * fsobj, "final_obj" => objval(xb))
        return Dict{String,Any}("method" => "agent_generated", "variables" => vv, "diagnostics" => diag)
    end
    return retfs("no_improvement")
end