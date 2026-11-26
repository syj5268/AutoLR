function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    model = lr.original.model
    vnames = String[string(s) for s in lr.original.variable_names]
    pints(s) = Int[parse(Int, mm.match) for mm in eachmatch(r"\d+", s)]
    function basen(s)
        q = findfirst(isequal('['), s)
        return q === nothing ? s : s[1:prevind(s, q)]
    end
    symmap = Dict{String,Symbol}("Delta" => :D, "p" => :p, "v" => :v, "m" => :m, "e" => :e, "x" => :x, "r_before" => :rb, "r_after" => :ra)
    vsym = Dict{String,Symbol}(); vnum = Dict{String,Vector{Int}}()
    deltaN = Dict{Tuple{Int,Int},String}(); pN = Dict{Tuple{Int,Int},String}()
    vN = Dict{Tuple{Int,Int},String}(); mN = Dict{Int,String}()
    eN = Dict{Tuple{Int,Int},String}(); xN = Dict{Tuple{Int,Int},String}()
    rbN = Dict{NTuple{3,Int},String}(); raN = Dict{NTuple{3,Int},String}()
    for s in vnames
        b = basen(s); nu = pints(s); sy = get(symmap, b, :o)
        vsym[s] = sy; vnum[s] = nu
        if sy == :D && length(nu) >= 2
            deltaN[(nu[1], nu[2])] = s
        elseif sy == :p && length(nu) >= 2
            pN[(nu[1], nu[2])] = s
        elseif sy == :v && length(nu) >= 2
            vN[(nu[1], nu[2])] = s
        elseif sy == :m && length(nu) >= 1
            mN[nu[1]] = s
        elseif sy == :e && length(nu) >= 2
            eN[(nu[1], nu[2])] = s
        elseif sy == :x && length(nu) >= 2
            xN[(nu[1], nu[2])] = s
        elseif sy == :rb && length(nu) >= 3
            rbN[(nu[1], nu[2], nu[3])] = s
        elseif sy == :ra && length(nu) >= 3
            raN[(nu[1], nu[2], nu[3])] = s
        end
    end
    nK = maximum(Int[kk for (kk, ff) in keys(deltaN)]; init=0)
    nF = maximum(Int[ff for (kk, ff) in keys(deltaN)]; init=0)
    nB = maximum(Int[ii for (ii, ww) in keys(pN)]; init=0)
    nW = maximum(Int[ww for (ii, ww) in keys(pN)]; init=0)
    nD = maximum(Int[dd for (ww, dd) in keys(vN)]; init=0)
    ready = zeros(nB, nW); mlow = zeros(nW)
    boxship = zeros(Int, nB); boxdest = zeros(Int, nB); truckdock = zeros(Int, nW)
    Ub = fill(Inf, nB, 3); Lax = zeros(3)
    has7 = falses(nW, nD); c7am = zeros(nW, nD); c7av = zeros(nW, nD); c7ae = fill(-1.0, nW, nD); c7rhs = zeros(nW, nD)
    for (Ft, St) in list_of_constraint_types(model)
        Ft <: GenericAffExpr || continue
        sn = string(St)
        sg = occursin("LessThan", sn) ? 1 : (occursin("GreaterThan", sn) ? -1 : (occursin("EqualTo", sn) ? 0 : 99))
        sg == 99 && continue
        for cr in all_constraints(model, Ft, St)
            co = constraint_object(cr)
            st = co.set
            rhs = sg == 1 ? Float64(st.upper) : (sg == -1 ? Float64(st.lower) : Float64(st.value))
            rhs -= Float64(co.func.constant)
            tn = String[]; tc = Float64[]; ts = Symbol[]
            for (vr, cf) in co.func.terms
                sv = name(vr)
                push!(tn, sv); push!(tc, Float64(cf)); push!(ts, get(vsym, sv, :o))
            end
            if :e in ts
                ie = findfirst(==(:e), ts)
                nu = vnum[tn[ie]]
                w = nu[1]; d = nu[2]
                (1 <= w <= nW && 1 <= d <= nD) || continue
                sgn = sg == -1 ? -1.0 : 1.0
                am = 0.0; av = 0.0
                for t in eachindex(ts)
                    if ts[t] == :m
                        am += tc[t]
                    elseif ts[t] == :v
                        av += tc[t]
                    end
                end
                has7[w, d] = true; c7am[w, d] = sgn * am; c7av[w, d] = sgn * av
                c7ae[w, d] = sgn * tc[ie]; c7rhs[w, d] = sgn * rhs
            elseif :m in ts
                im = findfirst(==(:m), ts)
                w = vnum[tn[im]][1]; am = tc[im]
                ip = findfirst(==(:p), ts)
                if am > 0 && sg == -1 && 1 <= w <= nW
                    mlow[w] = max(mlow[w], rhs / am)
                    if ip !== nothing
                        i = vnum[tn[ip]][1]
                        ready[i, w] = max(ready[i, w], (rhs - tc[ip]) / am)
                    end
                end
            elseif (:D in ts) && (:p in ts)
                iD = findfirst(==(:D), ts)
                k = vnum[tn[iD]][1]; f = vnum[tn[iD]][2]
                for t in eachindex(ts)
                    if ts[t] == :p
                        nu = vnum[tn[t]]
                        boxship[nu[1]] = k; truckdock[nu[2]] = f
                    end
                end
            elseif (:v in ts) && (:p in ts) && length(ts) == 2
                iv = findfirst(==(:v), ts); ip = findfirst(==(:p), ts)
                boxdest[vnum[tn[ip]][1]] = vnum[tn[iv]][2]
            elseif ((:rb in ts) || (:ra in ts)) && (:x in ts)
                ir = findfirst(t -> t == :rb || t == :ra, ts)
                a = vnum[tn[ir]][3]
                (1 <= a <= 3) && (Lax[a] = max(Lax[a], abs(tc[ir])))
            elseif length(ts) == 1 && ts[1] == :x && sg == 1 && tc[1] > 0
                nu = vnum[tn[1]]
                Ub[nu[1], nu[2]] = min(Ub[nu[1], nu[2]], rhs / tc[1])
            end
        end
    end
    for ((i1, a1), s) in xN
        vr = variable_by_name(model, s)
        if vr !== nothing && has_upper_bound(vr)
            Ub[i1, a1] = min(Ub[i1, a1], upper_bound(vr))
        end
    end
    for a in 1:3
        if Lax[a] <= 0.0
            fin = Float64[Ub[i, a] for i in 1:nB if isfinite(Ub[i, a])]
            Lax[a] = isempty(fin) ? 1.0e6 : maximum(fin)
        end
    end
    for i in 1:nB, a in 1:3
        isfinite(Ub[i, a]) || (Ub[i, a] = Lax[a])
    end
    ell = [max(0.0, Lax[a] - Ub[i, a]) for i in 1:nB, a in 1:3]
    vol = [ell[i, 1] * ell[i, 2] * ell[i, 3] for i in 1:nB]
    TV = Lax[1] * Lax[2] * Lax[3]
    for i in 1:nB
        boxship[i] == 0 && (boxship[i] = 1)
        boxdest[i] == 0 && (boxdest[i] = 1)
    end
    for w in 1:nW
        truckdock[w] == 0 && (truckdock[w] = min(nF, max(1, div((w - 1) * nF, max(nW, 1)) + 1)))
    end
    Wf = [Int[w for w in 1:nW if truckdock[w] == f] for f in 1:nF]
    Bk = [Int[i for i in 1:nB if boxship[i] == k] for k in 1:nK]
    objf = objective_function(model)
    objc = Dict{String,Float64}()
    for (vr, cf) in objf.terms
        sv = name(vr); objc[sv] = get(objc, sv, 0.0) + Float64(cf)
    end
    objconst = Float64(objf.constant)
    cof = zeros(nK, nF); cfd = zeros(nW, nD); Rw = zeros(nW, nD)
    for ((k1, f1), s) in deltaN
        cof[k1, f1] = get(objc, s, 0.0)
    end
    for ((w1, d1), s) in vN
        cfd[w1, d1] = get(objc, s, 0.0)
    end
    for ((w1, d1), s) in eN
        Rw[w1, d1] = get(objc, s, 0.0)
    end
    function objval(vv)
        tot = objconst
        for (s, cf) in objc
            tot += cf * get(vv, s, 0.0)
        end
        return tot
    end
    function late_wd(w, d, mv, vv)
        has7[w, d] || return 0.0
        den = -c7ae[w, d]
        den <= 0 && return 0.0
        return max(0.0, (c7am[w, d] * mv + c7av[w, d] * vv - c7rhs[w, d]) / den)
    end
    function truck_cost(w, d, S)
        mv = mlow[w]
        for i in S
            mv = max(mv, ready[i, w])
        end
        cst = 0.0
        usedt = !isempty(S) && d > 0
        usedt && (cst += cfd[w, d])
        for dd in 1:nD
            cst += Rw[w, dd] * late_wd(w, dd, mv, (usedt && dd == d) ? 1.0 : 0.0)
        end
        return cst
    end
    ecost = [truck_cost(w, 0, Int[]) for w in 1:nW]
    PEPS = 1.0e-7
    CT = Tuple{Vector{Int},Dict{Int,NTuple{3,Float64}}}
    perms = [(3, 2, 1), (2, 3, 1), (1, 2, 3), (3, 1, 2), (2, 1, 3), (1, 3, 2)]
    function cand_axis(b, pids, ppos, a)
        cs = Float64[0.0]
        lim = Ub[b, a] + 1.0e-9
        for t in eachindex(pids)
            cv = ppos[t][a] + ell[pids[t], a]
            cv <= lim && push!(cs, cv)
        end
        sort!(cs); unique!(cs)
        return cs
    end
    function place_one(b, pids, ppos, pm)
        for a in 1:3
            Ub[b, a] < -1.0e-9 && return nothing
        end
        a1 = pm[1]; a2 = pm[2]; a3 = pm[3]
        C1 = cand_axis(b, pids, ppos, a1); C2 = cand_axis(b, pids, ppos, a2); C3 = cand_axis(b, pids, ppos, a3)
        pt = zeros(3)
        lb1 = ell[b, 1]; lb2 = ell[b, 2]; lb3 = ell[b, 3]
        for v1 in C1
            pt[a1] = v1
            for v2 in C2
                pt[a2] = v2
                for v3 in C3
                    pt[a3] = v3
                    ok = true
                    for t in eachindex(pids)
                        j = pids[t]; q = ppos[t]
                        if pt[1] < q[1] + ell[j, 1] - PEPS && q[1] < pt[1] + lb1 - PEPS && pt[2] < q[2] + ell[j, 2] - PEPS && q[2] < pt[2] + lb2 - PEPS && pt[3] < q[3] + ell[j, 3] - PEPS && q[3] < pt[3] + lb3 - PEPS
                            ok = false
                            break
                        end
                    end
                    ok && return (pt[1], pt[2], pt[3])
                end
            end
        end
        return nothing
    end
    function kv(i, key)
        key == 1 && return vol[i]
        key == 2 && return max(ell[i, 1], ell[i, 2], ell[i, 3])
        return ell[i, key - 2]
    end
    function pack_try(order, pm)
        pids = Int[]; ppos = NTuple{3,Float64}[]
        for b in order
            pt = place_one(b, pids, ppos, pm)
            pt === nothing && return nothing
            push!(pids, b); push!(ppos, pt)
        end
        return Dict{Int,NTuple{3,Float64}}(pids[t] => ppos[t] for t in eachindex(pids))
    end
    pcache = Dict{Vector{Int},Any}()
    function pack_set(S)
        haskey(pcache, S) && return pcache[S]
        res = nothing
        sv = 0.0
        for i in S
            sv += vol[i]
        end
        if sv <= TV * (1.0 + 1.0e-9)
            for key in 1:5
                ord = sort(S, by = i -> (-kv(i, key), i))
                for pq in 1:4
                    rr = pack_try(ord, perms[pq])
                    if rr !== nothing
                        res = rr
                        break
                    end
                end
                res !== nothing && break
            end
        end
        length(pcache) > 200000 && empty!(pcache)
        pcache[copy(S)] = res
        return res
    end
    function cvol(c)
        sv = 0.0
        for i in c[1]
            sv += vol[i]
        end
        return sv
    end
    function add_box(S, pd, b)
        sv = vol[b]
        for i in S
            sv += vol[i]
        end
        sv > TV * (1.0 + 1.0e-9) && return nothing
        pids = sort(collect(keys(pd))); ppos = NTuple{3,Float64}[pd[j] for j in pids]
        for pm in perms
            pt = place_one(b, pids, ppos, pm)
            if pt !== nothing
                nd = Dict{Int,NTuple{3,Float64}}(pd); nd[b] = pt
                return nd
            end
        end
        return pack_set(sort(vcat(S, b)))
    end
    function ff_build(order)
        cl = CT[]
        for b in order
            placed = false
            for t in eachindex(cl)
                rr = add_box(cl[t][1], cl[t][2], b)
                if rr !== nothing
                    cl[t] = (sort(vcat(cl[t][1], b)), rr); placed = true
                    break
                end
            end
            placed || push!(cl, (Int[b], Dict{Int,NTuple{3,Float64}}(b => (0.0, 0.0, 0.0))))
        end
        return cl
    end
    function merge_pass(cl0)
        cl = copy(cl0)
        changed = true
        while changed && length(cl) > 1
            changed = false
            n = length(cl)
            prs = Tuple{Float64,Int,Int}[]
            for a in 1:n, b in (a + 1):n
                push!(prs, (cvol(cl[a]) + cvol(cl[b]), a, b))
            end
            sort!(prs)
            for (vv, a, b) in prs
                vv > TV * (1.0 + 1.0e-9) && break
                SS = sort(vcat(cl[a][1], cl[b][1]))
                rr = pack_set(SS)
                if rr !== nothing
                    cl[a] = (SS, rr); deleteat!(cl, b); changed = true
                    break
                end
            end
        end
        return cl
    end
    function empty_attempt(cl, t)
        tmp = copy(cl)
        bx = sort(cl[t][1], by = i -> (-vol[i], i))
        for b in bx
            ok = false
            for u in eachindex(tmp)
                u == t && continue
                rr = add_box(tmp[u][1], tmp[u][2], b)
                if rr !== nothing
                    tmp[u] = (sort(vcat(tmp[u][1], b)), rr); ok = true
                    break
                end
            end
            ok || return nothing
        end
        deleteat!(tmp, t)
        return tmp
    end
    function empty_pass(cl0)
        cl = copy(cl0)
        changed = true
        while changed && length(cl) > 1
            changed = false
            ordc = sortperm([cvol(c) for c in cl])
            for t in ordc
                rr = empty_attempt(cl, t)
                if rr !== nothing
                    cl = rr; changed = true
                    break
                end
            end
        end
        return cl
    end
    function lcg_perm(v, seed)
        arr = copy(v)
        s = UInt64(abs(seed) + 1) * 0x9E3779B97F4A7C15
        for t in length(arr):-1:2
            s = s * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            r = Int((s >> 33) % UInt64(t)) + 1
            arr[t], arr[r] = arr[r], arr[t]
        end
        return arr
    end
    function gcost(cl, f, d)
        wr = Wf[f][1]; g = 0.0
        for c in cl
            g += truck_cost(wr, d, c[1]) - ecost[wr]
        end
        return g
    end
    function rebuild_group(boxes, f, d, nvar, bycost)
        wr = Wf[f][1]
        orders = Vector{Vector{Int}}()
        for key in 1:5
            push!(orders, sort(boxes, by = i -> (-kv(i, key), i)))
        end
        push!(orders, sort(boxes, by = i -> (-ready[i, wr], -vol[i], i)))
        sb = sort(boxes)
        for s in 1:nvar
            push!(orders, lcg_perm(sb, s * 7919 + 131 * f + d))
        end
        best = CT[]; bk = (Inf, Inf)
        for ord in orders
            cl = empty_pass(merge_pass(ff_build(ord)))
            gc = gcost(cl, f, d)
            kk = bycost ? (gc, Float64(length(cl))) : (Float64(length(cl)), gc)
            if kk < bk
                bk = kk; best = cl
            end
        end
        return best
    end
    gboxes(dock, f, d) = Int[i for i in 1:nB if dock[boxship[i]] == f && boxdest[i] == d]
    function dock_assign(f, items)
        ws = Wf[f]; nws = length(ws)
        base = 0.0
        for w in ws
            base += ecost[w]
        end
        n = length(items)
        n > nws && return (Inf, Int[])
        n == 0 && return (base, Int[])
        cm = zeros(n, nws)
        for t in 1:n, q in 1:nws
            cm[t, q] = truck_cost(ws[q], items[t][1], items[t][2]) - ecost[ws[q]]
        end
        asg = zeros(Int, n); usedq = falses(nws); done = falses(n); tot = base
        for step in 1:n
            bt = 0; bq = 0; breg = -Inf
            for t in 1:n
                done[t] && continue
                b1 = Inf; b2 = Inf; q1 = 0
                for q in 1:nws
                    usedq[q] && continue
                    c = cm[t, q]
                    if c < b1
                        b2 = b1; b1 = c; q1 = q
                    elseif c < b2
                        b2 = c
                    end
                end
                reg = isfinite(b2) ? b2 - b1 : 1.0e18
                if reg > breg
                    breg = reg; bt = t; bq = q1
                end
            end
            asg[bt] = ws[bq]; usedq[bq] = true; done[bt] = true; tot += cm[bt, bq]
        end
        return (tot, asg)
    end
    function dock_items(groups, f)
        items = Tuple{Int,Vector{Int}}[]; pds = Dict{Int,NTuple{3,Float64}}[]
        for d in 1:nD
            haskey(groups, (f, d)) || continue
            for c in groups[(f, d)]
                push!(items, (d, c[1])); push!(pds, c[2])
            end
        end
        return items, pds
    end
    function total_cost(dock, groups)
        tc_ = objconst
        for k in 1:nK
            tc_ += cof[k, dock[k]]
        end
        for f in 1:nF
            items, _ = dock_items(groups, f)
            cc, _ = dock_assign(f, items)
            tc_ += cc
            isfinite(tc_) || return Inf
        end
        return tc_
    end
    function build_vars(dock, groups)
        vv = Dict{String,Float64}()
        for s in vnames
            vv[s] = 0.0
        end
        for k in 1:nK
            key = (k, dock[k])
            haskey(deltaN, key) && (vv[deltaN[key]] = 1.0)
        end
        tS = [Int[] for w in 1:nW]; tD = zeros(Int, nW)
        for f in 1:nF
            items, pds = dock_items(groups, f)
            isempty(items) && continue
            cc, asg = dock_assign(f, items)
            if length(asg) < length(items)
                ws = Wf[f]
                asg = Int[ws[mod1(t, length(ws))] for t in 1:length(items)]
            end
            for t in eachindex(items)
                w = asg[t]; d = items[t][1]; S = items[t][2]; pd = pds[t]
                append!(tS[w], S); tD[w] = d
                haskey(vN, (w, d)) && (vv[vN[(w, d)]] = 1.0)
                for i in S
                    haskey(pN, (i, w)) && (vv[pN[(i, w)]] = 1.0)
                    q = pd[i]
                    for a in 1:3
                        haskey(xN, (i, a)) && (vv[xN[(i, a)]] = min(max(q[a], 0.0), max(Ub[i, a], 0.0)))
                    end
                end
                for i1 in S, j1 in S
                    i1 < j1 || continue
                    q1 = pd[i1]; q2 = pd[j1]; fnd = false
                    for a in 1:3
                        if q1[a] + ell[i1, a] <= q2[a] + 1.0e-6
                            haskey(rbN, (i1, j1, a)) && (vv[rbN[(i1, j1, a)]] = 1.0)
                            fnd = true
                            break
                        elseif q2[a] + ell[j1, a] <= q1[a] + 1.0e-6
                            haskey(raN, (i1, j1, a)) && (vv[raN[(i1, j1, a)]] = 1.0)
                            fnd = true
                            break
                        end
                    end
                    if !fnd && haskey(rbN, (i1, j1, 1))
                        vv[rbN[(i1, j1, 1)]] = 1.0
                    end
                end
            end
        end
        for w in 1:nW
            mv = mlow[w]
            for i in tS[w]
                mv = max(mv, ready[i, w])
            end
            haskey(mN, w) && (vv[mN[w]] = mv)
            for dd in 1:nD
                vflag = (tD[w] == dd && !isempty(tS[w])) ? 1.0 : 0.0
                haskey(eN, (w, dd)) && (vv[eN[(w, dd)]] = late_wd(w, dd, mv, vflag))
            end
        end
        return vv
    end
    # ================= recovery-specific =================
    R_deadline = t0 + 0.4 * budget
    R_lam = zeros(nB, nB)
    try
        duals = get(raw_data, "dual_variables", nothing)
        rel = lr.relaxed_data
        if duals !== nothing
            for t in 1:min(length(rel), length(duals))
                nmr = string(rel[t].name)
                startswith(nmr, "c10") || continue
                nu = pints(nmr)
                length(nu) >= 4 || continue
                i1 = nu[2]; j1 = nu[3]
                (1 <= i1 <= nB && 1 <= j1 <= nB) || continue
                lv = abs(Float64(duals[t]))
                R_lam[i1, j1] += lv; R_lam[j1, i1] += lv
            end
        end
    catch
    end
    R_dfreq = zeros(nK, nF); R_aff = zeros(nB, nB); R_cco = zeros(nB, nB)
    try
        vsets = Any[]
        its = get(raw_data, "iterates", nothing)
        if its isa AbstractVector
            for it in its
                if it isa AbstractDict && haskey(it, "variables")
                    push!(vsets, it["variables"])
                end
            end
        end
        if isempty(vsets) && haskey(raw_data, "variables")
            push!(vsets, raw_data["variables"])
        end
        nI = length(vsets); wsum = 0.0
        for t in 1:nI
            vs = vsets[t]
            vs isa AbstractDict || continue
            wt = t / nI; wsum += wt
            bt = zeros(Int, nB); sep = Set{Tuple{Int,Int}}()
            for (s0, v0) in vs
                fv = v0 isa Number ? Float64(v0) : 0.0
                fv > 0.5 || continue
                s = string(s0)
                sy = get(vsym, s, :o)
                if sy == :D
                    nu = vnum[s]; R_dfreq[nu[1], nu[2]] += wt
                elseif sy == :p
                    nu = vnum[s]; bt[nu[1]] = nu[2]
                elseif sy == :rb || sy == :ra
                    nu = vnum[s]; push!(sep, (nu[1], nu[2]))
                end
            end
            for i1 in 1:nB, j1 in (i1 + 1):nB
                if bt[i1] > 0 && bt[i1] == bt[j1]
                    if (i1, j1) in sep
                        R_aff[i1, j1] += wt; R_aff[j1, i1] += wt
                    else
                        R_cco[i1, j1] += wt; R_cco[j1, i1] += wt
                    end
                end
            end
        end
        wsum > 0 && (R_dfreq ./= wsum)
    catch
    end
    R_agg = zeros(nK, nF)
    try
        ap = get(raw_data, "aggregate_primal", nothing)
        if ap isa AbstractDict && haskey(ap, "variables")
            av = ap["variables"]
            if av isa AbstractDict
                for ((k1, f1), s) in deltaN
                    if haskey(av, s)
                        x0 = av[s]
                        x0 isa Number && (R_agg[k1, f1] = Float64(x0))
                    end
                end
            end
        end
    catch
    end
    R_hasagg = sum(R_agg) > 0.0
    R_h = R_hasagg ? 0.5 .* (R_dfreq .+ R_agg) : copy(R_dfreq)
    if sum(R_h) <= 0.0
        try
            rv = get(raw_data, "variables", nothing)
            if rv isa AbstractDict
                for ((k1, f1), s) in deltaN
                    x0 = get(rv, s, 0.0)
                    x0 isa Number && (R_h[k1, f1] = Float64(x0))
                end
            end
        catch
        end
    end
    mx1 = maximum(R_lam; init=0.0); mx2 = maximum(R_cco; init=0.0); mx3 = maximum(R_aff; init=0.0)
    R_conf = (mx1 > 0.0 ? R_lam ./ mx1 : R_lam) .+ (mx2 > 0.0 ? R_cco ./ mx2 : R_cco)
    R_affn = mx3 > 0.0 ? R_aff ./ mx3 : copy(R_aff)
    R_est = zeros(nK, nF)
    for k in 1:nK, f in 1:nF
        if isempty(Wf[f])
            R_est[k, f] = Inf
            continue
        end
        w = Wf[f][1]; cc = cof[k, f]; lt = 0.0
        for i in Bk[k]
            d = boxdest[i]
            cc += vol[i] / max(TV, 1.0e-9) * cfd[w, d]
            lt = max(lt, Rw[w, d] * late_wd(w, d, max(mlow[w], ready[i, w]), 1.0))
        end
        R_est[k, f] = cc + lt
    end
    R_Sc = max(sum(abs.(cof)) / max(length(cof), 1), 1.0)
    function affinity_cluster(boxes, f, d)
        wr = Wf[f][1]
        pool = sort(boxes, by = i -> (-vol[i], i))
        cl = CT[]
        rmin = Inf; rmax = -Inf; mvv = 0.0
        for i in boxes
            rmin = min(rmin, ready[i, wr]); rmax = max(rmax, ready[i, wr]); mvv = max(mvv, vol[i])
        end
        rspan = max(rmax - rmin, 1.0e-9); mvv = max(mvv, 1.0e-9)
        while !isempty(pool)
            seed = popfirst!(pool)
            S = Int[seed]; pd = Dict{Int,NTuple{3,Float64}}(seed => (0.0, 0.0, 0.0))
            tried = Set{Int}()
            while true
                best = 0; bv = -Inf
                for j in pool
                    j in tried && continue
                    a_ = 0.0; c_ = 0.0; rd = 0.0
                    for i in S
                        a_ += R_affn[i, j]; c_ += R_conf[i, j]; rd = max(rd, abs(ready[i, wr] - ready[j, wr]))
                    end
                    pri = vol[j] / mvv + 0.6 * a_ / length(S) - 0.6 * c_ / length(S) - 0.3 * rd / rspan
                    if pri > bv
                        bv = pri; best = j
                    end
                end
                best == 0 && break
                rr = add_box(S, pd, best)
                if rr === nothing
                    push!(tried, best)
                else
                    S = sort(vcat(S, best)); pd = rr
                    bb = best
                    filter!(x -> x != bb, pool)
                end
            end
            push!(cl, (S, pd))
        end
        return cl
    end
    function rec_group(boxes, f, d)
        c1 = merge_pass(affinity_cluster(boxes, f, d))
        c2 = rebuild_group(boxes, f, d, 0, false)
        k1 = (length(c1), gcost(c1, f, d)); k2 = (length(c2), gcost(c2, f, d))
        return k2 < k1 ? c2 : c1
    end
    function ncl(g, f)
        n = 0
        for d in 1:nD
            haskey(g, (f, d)) && (n += length(g[(f, d)]))
        end
        return n
    end
    function construct(bw)
        sc = [isempty(Wf[f]) ? Inf : R_est[k, f] - bw * R_h[k, f] * R_Sc for k in 1:nK, f in 1:nF]
        dock = Int[argmin(sc[k, :]) for k in 1:nK]
        g = Dict{Tuple{Int,Int},Vector{CT}}()
        for f in 1:nF, d in 1:nD
            bx = gboxes(dock, f, d)
            isempty(bx) && continue
            g[(f, d)] = rec_group(bx, f, d)
        end
        moved = falses(nK)
        for it in 1:(3 * nK + 3)
            over = Int[f for f in 1:nF if ncl(g, f) > length(Wf[f])]
            isempty(over) && break
            fo = over[1]
            bp = Inf; bkk = 0; bf = 0
            for pass in 1:2
                for k in 1:nK
                    dock[k] == fo || continue
                    (pass == 1 && moved[k]) && continue
                    for f2 in 1:nF
                        (f2 == fo || isempty(Wf[f2])) && continue
                        (pass == 1 && ncl(g, f2) >= length(Wf[f2])) && continue
                        pen = sc[k, f2] - sc[k, fo]
                        if pen < bp || bkk == 0
                            bp = pen; bkk = k; bf = f2
                        end
                    end
                end
                bkk > 0 && break
            end
            bkk == 0 && break
            dock[bkk] = bf; moved[bkk] = true
            for d in unique(Int[boxdest[i] for i in Bk[bkk]])
                for ff in (fo, bf)
                    bx = gboxes(dock, ff, d)
                    if isempty(bx)
                        delete!(g, (ff, d))
                    else
                        g[(ff, d)] = rec_group(bx, ff, d)
                    end
                end
            end
        end
        for f in 1:nF
            if ncl(g, f) > length(Wf[f])
                for d in 1:nD
                    haskey(g, (f, d)) || continue
                    bx = sort(vcat([c[1] for c in g[(f, d)]]...))
                    nc = rebuild_group(bx, f, d, 12, false)
                    length(nc) < length(g[(f, d)]) && (g[(f, d)] = nc)
                end
            end
        end
        return dock, g
    end
    R_bestc = Inf; R_bestD = Int[]; R_bestG = Dict{Tuple{Int,Int},Vector{CT}}(); R_bb = 0.0; R_have = false
    for bw in (1.0, 0.4, 2.5)
        (R_have && time() > R_deadline) && break
        dk, gg = construct(bw)
        cc = total_cost(dk, gg)
        if !R_have || cc < R_bestc
            R_bestc = cc; R_bestD = dk; R_bestG = gg; R_bb = bw; R_have = true
        end
    end
    R_vals = build_vars(R_bestD, R_bestG)
    R_ntr = 0
    for vlist in values(R_bestG)
        R_ntr += length(vlist)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => R_vals, "diagnostics" => Dict{String,Any}("beta" => R_bb, "model_cost" => (isfinite(R_bestc) ? R_bestc : -1.0), "trucks" => R_ntr, "time" => time() - t0))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    model = lr.original.model
    vnames = String[string(s) for s in lr.original.variable_names]
    pints(s) = Int[parse(Int, mm.match) for mm in eachmatch(r"\d+", s)]
    function basen(s)
        q = findfirst(isequal('['), s)
        return q === nothing ? s : s[1:prevind(s, q)]
    end
    symmap = Dict{String,Symbol}("Delta" => :D, "p" => :p, "v" => :v, "m" => :m, "e" => :e, "x" => :x, "r_before" => :rb, "r_after" => :ra)
    vsym = Dict{String,Symbol}(); vnum = Dict{String,Vector{Int}}()
    deltaN = Dict{Tuple{Int,Int},String}(); pN = Dict{Tuple{Int,Int},String}()
    vN = Dict{Tuple{Int,Int},String}(); mN = Dict{Int,String}()
    eN = Dict{Tuple{Int,Int},String}(); xN = Dict{Tuple{Int,Int},String}()
    rbN = Dict{NTuple{3,Int},String}(); raN = Dict{NTuple{3,Int},String}()
    for s in vnames
        b = basen(s); nu = pints(s); sy = get(symmap, b, :o)
        vsym[s] = sy; vnum[s] = nu
        if sy == :D && length(nu) >= 2
            deltaN[(nu[1], nu[2])] = s
        elseif sy == :p && length(nu) >= 2
            pN[(nu[1], nu[2])] = s
        elseif sy == :v && length(nu) >= 2
            vN[(nu[1], nu[2])] = s
        elseif sy == :m && length(nu) >= 1
            mN[nu[1]] = s
        elseif sy == :e && length(nu) >= 2
            eN[(nu[1], nu[2])] = s
        elseif sy == :x && length(nu) >= 2
            xN[(nu[1], nu[2])] = s
        elseif sy == :rb && length(nu) >= 3
            rbN[(nu[1], nu[2], nu[3])] = s
        elseif sy == :ra && length(nu) >= 3
            raN[(nu[1], nu[2], nu[3])] = s
        end
    end
    nK = maximum(Int[kk for (kk, ff) in keys(deltaN)]; init=0)
    nF = maximum(Int[ff for (kk, ff) in keys(deltaN)]; init=0)
    nB = maximum(Int[ii for (ii, ww) in keys(pN)]; init=0)
    nW = maximum(Int[ww for (ii, ww) in keys(pN)]; init=0)
    nD = maximum(Int[dd for (ww, dd) in keys(vN)]; init=0)
    ready = zeros(nB, nW); mlow = zeros(nW)
    boxship = zeros(Int, nB); boxdest = zeros(Int, nB); truckdock = zeros(Int, nW)
    Ub = fill(Inf, nB, 3); Lax = zeros(3)
    has7 = falses(nW, nD); c7am = zeros(nW, nD); c7av = zeros(nW, nD); c7ae = fill(-1.0, nW, nD); c7rhs = zeros(nW, nD)
    for (Ft, St) in list_of_constraint_types(model)
        Ft <: GenericAffExpr || continue
        sn = string(St)
        sg = occursin("LessThan", sn) ? 1 : (occursin("GreaterThan", sn) ? -1 : (occursin("EqualTo", sn) ? 0 : 99))
        sg == 99 && continue
        for cr in all_constraints(model, Ft, St)
            co = constraint_object(cr)
            st = co.set
            rhs = sg == 1 ? Float64(st.upper) : (sg == -1 ? Float64(st.lower) : Float64(st.value))
            rhs -= Float64(co.func.constant)
            tn = String[]; tc = Float64[]; ts = Symbol[]
            for (vr, cf) in co.func.terms
                sv = name(vr)
                push!(tn, sv); push!(tc, Float64(cf)); push!(ts, get(vsym, sv, :o))
            end
            if :e in ts
                ie = findfirst(==(:e), ts)
                nu = vnum[tn[ie]]
                w = nu[1]; d = nu[2]
                (1 <= w <= nW && 1 <= d <= nD) || continue
                sgn = sg == -1 ? -1.0 : 1.0
                am = 0.0; av = 0.0
                for t in eachindex(ts)
                    if ts[t] == :m
                        am += tc[t]
                    elseif ts[t] == :v
                        av += tc[t]
                    end
                end
                has7[w, d] = true; c7am[w, d] = sgn * am; c7av[w, d] = sgn * av
                c7ae[w, d] = sgn * tc[ie]; c7rhs[w, d] = sgn * rhs
            elseif :m in ts
                im = findfirst(==(:m), ts)
                w = vnum[tn[im]][1]; am = tc[im]
                ip = findfirst(==(:p), ts)
                if am > 0 && sg == -1 && 1 <= w <= nW
                    mlow[w] = max(mlow[w], rhs / am)
                    if ip !== nothing
                        i = vnum[tn[ip]][1]
                        ready[i, w] = max(ready[i, w], (rhs - tc[ip]) / am)
                    end
                end
            elseif (:D in ts) && (:p in ts)
                iD = findfirst(==(:D), ts)
                k = vnum[tn[iD]][1]; f = vnum[tn[iD]][2]
                for t in eachindex(ts)
                    if ts[t] == :p
                        nu = vnum[tn[t]]
                        boxship[nu[1]] = k; truckdock[nu[2]] = f
                    end
                end
            elseif (:v in ts) && (:p in ts) && length(ts) == 2
                iv = findfirst(==(:v), ts); ip = findfirst(==(:p), ts)
                boxdest[vnum[tn[ip]][1]] = vnum[tn[iv]][2]
            elseif ((:rb in ts) || (:ra in ts)) && (:x in ts)
                ir = findfirst(t -> t == :rb || t == :ra, ts)
                a = vnum[tn[ir]][3]
                (1 <= a <= 3) && (Lax[a] = max(Lax[a], abs(tc[ir])))
            elseif length(ts) == 1 && ts[1] == :x && sg == 1 && tc[1] > 0
                nu = vnum[tn[1]]
                Ub[nu[1], nu[2]] = min(Ub[nu[1], nu[2]], rhs / tc[1])
            end
        end
    end
    for ((i1, a1), s) in xN
        vr = variable_by_name(model, s)
        if vr !== nothing && has_upper_bound(vr)
            Ub[i1, a1] = min(Ub[i1, a1], upper_bound(vr))
        end
    end
    for a in 1:3
        if Lax[a] <= 0.0
            fin = Float64[Ub[i, a] for i in 1:nB if isfinite(Ub[i, a])]
            Lax[a] = isempty(fin) ? 1.0e6 : maximum(fin)
        end
    end
    for i in 1:nB, a in 1:3
        isfinite(Ub[i, a]) || (Ub[i, a] = Lax[a])
    end
    ell = [max(0.0, Lax[a] - Ub[i, a]) for i in 1:nB, a in 1:3]
    vol = [ell[i, 1] * ell[i, 2] * ell[i, 3] for i in 1:nB]
    TV = Lax[1] * Lax[2] * Lax[3]
    for i in 1:nB
        boxship[i] == 0 && (boxship[i] = 1)
        boxdest[i] == 0 && (boxdest[i] = 1)
    end
    for w in 1:nW
        truckdock[w] == 0 && (truckdock[w] = min(nF, max(1, div((w - 1) * nF, max(nW, 1)) + 1)))
    end
    Wf = [Int[w for w in 1:nW if truckdock[w] == f] for f in 1:nF]
    Bk = [Int[i for i in 1:nB if boxship[i] == k] for k in 1:nK]
    objf = objective_function(model)
    objc = Dict{String,Float64}()
    for (vr, cf) in objf.terms
        sv = name(vr); objc[sv] = get(objc, sv, 0.0) + Float64(cf)
    end
    objconst = Float64(objf.constant)
    cof = zeros(nK, nF); cfd = zeros(nW, nD); Rw = zeros(nW, nD)
    for ((k1, f1), s) in deltaN
        cof[k1, f1] = get(objc, s, 0.0)
    end
    for ((w1, d1), s) in vN
        cfd[w1, d1] = get(objc, s, 0.0)
    end
    for ((w1, d1), s) in eN
        Rw[w1, d1] = get(objc, s, 0.0)
    end
    function objval(vv)
        tot = objconst
        for (s, cf) in objc
            tot += cf * get(vv, s, 0.0)
        end
        return tot
    end
    function late_wd(w, d, mv, vv)
        has7[w, d] || return 0.0
        den = -c7ae[w, d]
        den <= 0 && return 0.0
        return max(0.0, (c7am[w, d] * mv + c7av[w, d] * vv - c7rhs[w, d]) / den)
    end
    function truck_cost(w, d, S)
        mv = mlow[w]
        for i in S
            mv = max(mv, ready[i, w])
        end
        cst = 0.0
        usedt = !isempty(S) && d > 0
        usedt && (cst += cfd[w, d])
        for dd in 1:nD
            cst += Rw[w, dd] * late_wd(w, dd, mv, (usedt && dd == d) ? 1.0 : 0.0)
        end
        return cst
    end
    ecost = [truck_cost(w, 0, Int[]) for w in 1:nW]
    PEPS = 1.0e-7
    CT = Tuple{Vector{Int},Dict{Int,NTuple{3,Float64}}}
    perms = [(3, 2, 1), (2, 3, 1), (1, 2, 3), (3, 1, 2), (2, 1, 3), (1, 3, 2)]
    function cand_axis(b, pids, ppos, a)
        cs = Float64[0.0]
        lim = Ub[b, a] + 1.0e-9
        for t in eachindex(pids)
            cv = ppos[t][a] + ell[pids[t], a]
            cv <= lim && push!(cs, cv)
        end
        sort!(cs); unique!(cs)
        return cs
    end
    function place_one(b, pids, ppos, pm)
        for a in 1:3
            Ub[b, a] < -1.0e-9 && return nothing
        end
        a1 = pm[1]; a2 = pm[2]; a3 = pm[3]
        C1 = cand_axis(b, pids, ppos, a1); C2 = cand_axis(b, pids, ppos, a2); C3 = cand_axis(b, pids, ppos, a3)
        pt = zeros(3)
        lb1 = ell[b, 1]; lb2 = ell[b, 2]; lb3 = ell[b, 3]
        for v1 in C1
            pt[a1] = v1
            for v2 in C2
                pt[a2] = v2
                for v3 in C3
                    pt[a3] = v3
                    ok = true
                    for t in eachindex(pids)
                        j = pids[t]; q = ppos[t]
                        if pt[1] < q[1] + ell[j, 1] - PEPS && q[1] < pt[1] + lb1 - PEPS && pt[2] < q[2] + ell[j, 2] - PEPS && q[2] < pt[2] + lb2 - PEPS && pt[3] < q[3] + ell[j, 3] - PEPS && q[3] < pt[3] + lb3 - PEPS
                            ok = false
                            break
                        end
                    end
                    ok && return (pt[1], pt[2], pt[3])
                end
            end
        end
        return nothing
    end
    function kv(i, key)
        key == 1 && return vol[i]
        key == 2 && return max(ell[i, 1], ell[i, 2], ell[i, 3])
        return ell[i, key - 2]
    end
    function pack_try(order, pm)
        pids = Int[]; ppos = NTuple{3,Float64}[]
        for b in order
            pt = place_one(b, pids, ppos, pm)
            pt === nothing && return nothing
            push!(pids, b); push!(ppos, pt)
        end
        return Dict{Int,NTuple{3,Float64}}(pids[t] => ppos[t] for t in eachindex(pids))
    end
    pcache = Dict{Vector{Int},Any}()
    function pack_set(S)
        haskey(pcache, S) && return pcache[S]
        res = nothing
        sv = 0.0
        for i in S
            sv += vol[i]
        end
        if sv <= TV * (1.0 + 1.0e-9)
            for key in 1:5
                ord = sort(S, by = i -> (-kv(i, key), i))
                for pq in 1:4
                    rr = pack_try(ord, perms[pq])
                    if rr !== nothing
                        res = rr
                        break
                    end
                end
                res !== nothing && break
            end
        end
        length(pcache) > 200000 && empty!(pcache)
        pcache[copy(S)] = res
        return res
    end
    function cvol(c)
        sv = 0.0
        for i in c[1]
            sv += vol[i]
        end
        return sv
    end
    function add_box(S, pd, b)
        sv = vol[b]
        for i in S
            sv += vol[i]
        end
        sv > TV * (1.0 + 1.0e-9) && return nothing
        pids = sort(collect(keys(pd))); ppos = NTuple{3,Float64}[pd[j] for j in pids]
        for pm in perms
            pt = place_one(b, pids, ppos, pm)
            if pt !== nothing
                nd = Dict{Int,NTuple{3,Float64}}(pd); nd[b] = pt
                return nd
            end
        end
        return pack_set(sort(vcat(S, b)))
    end
    function ff_build(order)
        cl = CT[]
        for b in order
            placed = false
            for t in eachindex(cl)
                rr = add_box(cl[t][1], cl[t][2], b)
                if rr !== nothing
                    cl[t] = (sort(vcat(cl[t][1], b)), rr); placed = true
                    break
                end
            end
            placed || push!(cl, (Int[b], Dict{Int,NTuple{3,Float64}}(b => (0.0, 0.0, 0.0))))
        end
        return cl
    end
    function merge_pass(cl0)
        cl = copy(cl0)
        changed = true
        while changed && length(cl) > 1
            changed = false
            n = length(cl)
            prs = Tuple{Float64,Int,Int}[]
            for a in 1:n, b in (a + 1):n
                push!(prs, (cvol(cl[a]) + cvol(cl[b]), a, b))
            end
            sort!(prs)
            for (vv, a, b) in prs
                vv > TV * (1.0 + 1.0e-9) && break
                SS = sort(vcat(cl[a][1], cl[b][1]))
                rr = pack_set(SS)
                if rr !== nothing
                    cl[a] = (SS, rr); deleteat!(cl, b); changed = true
                    break
                end
            end
        end
        return cl
    end
    function empty_attempt(cl, t)
        tmp = copy(cl)
        bx = sort(cl[t][1], by = i -> (-vol[i], i))
        for b in bx
            ok = false
            for u in eachindex(tmp)
                u == t && continue
                rr = add_box(tmp[u][1], tmp[u][2], b)
                if rr !== nothing
                    tmp[u] = (sort(vcat(tmp[u][1], b)), rr); ok = true
                    break
                end
            end
            ok || return nothing
        end
        deleteat!(tmp, t)
        return tmp
    end
    function empty_pass(cl0)
        cl = copy(cl0)
        changed = true
        while changed && length(cl) > 1
            changed = false
            ordc = sortperm([cvol(c) for c in cl])
            for t in ordc
                rr = empty_attempt(cl, t)
                if rr !== nothing
                    cl = rr; changed = true
                    break
                end
            end
        end
        return cl
    end
    function lcg_perm(v, seed)
        arr = copy(v)
        s = UInt64(abs(seed) + 1) * 0x9E3779B97F4A7C15
        for t in length(arr):-1:2
            s = s * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            r = Int((s >> 33) % UInt64(t)) + 1
            arr[t], arr[r] = arr[r], arr[t]
        end
        return arr
    end
    function gcost(cl, f, d)
        wr = Wf[f][1]; g = 0.0
        for c in cl
            g += truck_cost(wr, d, c[1]) - ecost[wr]
        end
        return g
    end
    function rebuild_group(boxes, f, d, nvar, bycost)
        wr = Wf[f][1]
        orders = Vector{Vector{Int}}()
        for key in 1:5
            push!(orders, sort(boxes, by = i -> (-kv(i, key), i)))
        end
        push!(orders, sort(boxes, by = i -> (-ready[i, wr], -vol[i], i)))
        sb = sort(boxes)
        for s in 1:nvar
            push!(orders, lcg_perm(sb, s * 7919 + 131 * f + d))
        end
        best = CT[]; bk = (Inf, Inf)
        for ord in orders
            cl = empty_pass(merge_pass(ff_build(ord)))
            gc = gcost(cl, f, d)
            kk = bycost ? (gc, Float64(length(cl))) : (Float64(length(cl)), gc)
            if kk < bk
                bk = kk; best = cl
            end
        end
        return best
    end
    gboxes(dock, f, d) = Int[i for i in 1:nB if dock[boxship[i]] == f && boxdest[i] == d]
    function dock_assign(f, items)
        ws = Wf[f]; nws = length(ws)
        base = 0.0
        for w in ws
            base += ecost[w]
        end
        n = length(items)
        n > nws && return (Inf, Int[])
        n == 0 && return (base, Int[])
        cm = zeros(n, nws)
        for t in 1:n, q in 1:nws
            cm[t, q] = truck_cost(ws[q], items[t][1], items[t][2]) - ecost[ws[q]]
        end
        asg = zeros(Int, n); usedq = falses(nws); done = falses(n); tot = base
        for step in 1:n
            bt = 0; bq = 0; breg = -Inf
            for t in 1:n
                done[t] && continue
                b1 = Inf; b2 = Inf; q1 = 0
                for q in 1:nws
                    usedq[q] && continue
                    c = cm[t, q]
                    if c < b1
                        b2 = b1; b1 = c; q1 = q
                    elseif c < b2
                        b2 = c
                    end
                end
                reg = isfinite(b2) ? b2 - b1 : 1.0e18
                if reg > breg
                    breg = reg; bt = t; bq = q1
                end
            end
            asg[bt] = ws[bq]; usedq[bq] = true; done[bt] = true; tot += cm[bt, bq]
        end
        return (tot, asg)
    end
    function dock_items(groups, f)
        items = Tuple{Int,Vector{Int}}[]; pds = Dict{Int,NTuple{3,Float64}}[]
        for d in 1:nD
            haskey(groups, (f, d)) || continue
            for c in groups[(f, d)]
                push!(items, (d, c[1])); push!(pds, c[2])
            end
        end
        return items, pds
    end
    function total_cost(dock, groups)
        tc_ = objconst
        for k in 1:nK
            tc_ += cof[k, dock[k]]
        end
        for f in 1:nF
            items, _ = dock_items(groups, f)
            cc, _ = dock_assign(f, items)
            tc_ += cc
            isfinite(tc_) || return Inf
        end
        return tc_
    end
    function build_vars(dock, groups)
        vv = Dict{String,Float64}()
        for s in vnames
            vv[s] = 0.0
        end
        for k in 1:nK
            key = (k, dock[k])
            haskey(deltaN, key) && (vv[deltaN[key]] = 1.0)
        end
        tS = [Int[] for w in 1:nW]; tD = zeros(Int, nW)
        for f in 1:nF
            items, pds = dock_items(groups, f)
            isempty(items) && continue
            cc, asg = dock_assign(f, items)
            if length(asg) < length(items)
                ws = Wf[f]
                asg = Int[ws[mod1(t, length(ws))] for t in 1:length(items)]
            end
            for t in eachindex(items)
                w = asg[t]; d = items[t][1]; S = items[t][2]; pd = pds[t]
                append!(tS[w], S); tD[w] = d
                haskey(vN, (w, d)) && (vv[vN[(w, d)]] = 1.0)
                for i in S
                    haskey(pN, (i, w)) && (vv[pN[(i, w)]] = 1.0)
                    q = pd[i]
                    for a in 1:3
                        haskey(xN, (i, a)) && (vv[xN[(i, a)]] = min(max(q[a], 0.0), max(Ub[i, a], 0.0)))
                    end
                end
                for i1 in S, j1 in S
                    i1 < j1 || continue
                    q1 = pd[i1]; q2 = pd[j1]; fnd = false
                    for a in 1:3
                        if q1[a] + ell[i1, a] <= q2[a] + 1.0e-6
                            haskey(rbN, (i1, j1, a)) && (vv[rbN[(i1, j1, a)]] = 1.0)
                            fnd = true
                            break
                        elseif q2[a] + ell[j1, a] <= q1[a] + 1.0e-6
                            haskey(raN, (i1, j1, a)) && (vv[raN[(i1, j1, a)]] = 1.0)
                            fnd = true
                            break
                        end
                    end
                    if !fnd && haskey(rbN, (i1, j1, 1))
                        vv[rbN[(i1, j1, 1)]] = 1.0
                    end
                end
            end
        end
        for w in 1:nW
            mv = mlow[w]
            for i in tS[w]
                mv = max(mv, ready[i, w])
            end
            haskey(mN, w) && (vv[mN[w]] = mv)
            for dd in 1:nD
                vflag = (tD[w] == dd && !isempty(tS[w])) ? 1.0 : 0.0
                haskey(eN, (w, dd)) && (vv[eN[(w, dd)]] = late_wd(w, dd, mv, vflag))
            end
        end
        return vv
    end
    # ================= improvement-specific =================
    function check_feasible(vv)
        for s in vnames
            haskey(vv, s) || return false
        end
        for vr in all_variables(model)
            s = name(vr)
            haskey(vv, s) || return false
            xv = vv[s]
            if has_lower_bound(vr) && xv < lower_bound(vr) - 1.0e-9
                return false
            end
            if has_upper_bound(vr) && xv > upper_bound(vr) + 1.0e-9
                return false
            end
            if is_binary(vr) && !(xv == 0.0 || xv == 1.0)
                return false
            end
            if is_integer(vr) && xv != round(xv)
                return false
            end
        end
        for (Ft, St) in list_of_constraint_types(model)
            Ft <: GenericAffExpr || continue
            sn = string(St)
            sg = occursin("LessThan", sn) ? 1 : (occursin("GreaterThan", sn) ? -1 : (occursin("EqualTo", sn) ? 0 : 99))
            sg == 99 && continue
            for cr in all_constraints(model, Ft, St)
                co = constraint_object(cr)
                lhs = Float64(co.func.constant)
                for (vr, cf) in co.func.terms
                    lhs += cf * get(vv, name(vr), 0.0)
                end
                st = co.set
                if sg == 1
                    lhs <= st.upper + 1.0e-6 || return false
                elseif sg == -1
                    lhs >= st.lower - 1.0e-6 || return false
                else
                    abs(lhs - st.value) <= 1.0e-6 || return false
                end
            end
        end
        return true
    end
    function move_ships(dock, groups, ks, fns, rnd)
        nd = copy(dock)
        affs = Set{Tuple{Int,Int}}()
        for t in eachindex(ks)
            k = ks[t]
            for i in Bk[k]
                push!(affs, (dock[k], boxdest[i])); push!(affs, (fns[t], boxdest[i]))
            end
            nd[k] = fns[t]
        end
        ng = copy(groups)
        for (f, d) in sort(collect(affs))
            bx = gboxes(nd, f, d)
            if isempty(bx)
                delete!(ng, (f, d))
                continue
            end
            bset = Set(bx)
            inc = CT[]
            have = Set{Int}()
            if haskey(groups, (f, d))
                for c in groups[(f, d)]
                    S = Int[i for i in c[1] if i in bset]
                    isempty(S) && continue
                    pd = Dict{Int,NTuple{3,Float64}}(i => c[2][i] for i in S)
                    push!(inc, (S, pd)); union!(have, S)
                end
            end
            newb = sort(Int[i for i in bx if !(i in have)], by = i -> (-vol[i], i))
            for b in newb
                ok = false
                for u in eachindex(inc)
                    rr = add_box(inc[u][1], inc[u][2], b)
                    if rr !== nothing
                        inc[u] = (sort(vcat(inc[u][1], b)), rr); ok = true
                        break
                    end
                end
                ok || push!(inc, (Int[b], Dict{Int,NTuple{3,Float64}}(b => (0.0, 0.0, 0.0))))
            end
            inc = merge_pass(inc)
            reb = rebuild_group(bx, f, d, min(rnd, 3), false)
            ki = (length(inc), gcost(inc, f, d)); kr = (length(reb), gcost(reb, f, d))
            ng[(f, d)] = kr < ki ? reb : inc
        end
        return nd, ng
    end
    I_deadline = t0 + 0.85 * budget
    I_fsd = Dict{String,Float64}()
    for (k_, v_) in feasible_solution
        I_fsd[string(k_)] = Float64(v_)
    end
    I_obj0 = objval(I_fsd)
    I_dock = zeros(Int, nK)
    for k in 1:nK
        bf = 1; bv = -1.0
        for f in 1:nF
            vv0 = haskey(deltaN, (k, f)) ? get(I_fsd, deltaN[(k, f)], 0.0) : 0.0
            if vv0 > bv
                bv = vv0; bf = f
            end
        end
        I_dock[k] = bf
    end
    I_groups = Dict{Tuple{Int,Int},Vector{CT}}()
    for w in 1:nW
        S = Int[i for i in 1:nB if haskey(pN, (i, w)) && get(I_fsd, pN[(i, w)], 0.0) > 0.5]
        isempty(S) && continue
        d = boxdest[S[1]]
        pd = Dict{Int,NTuple{3,Float64}}(i => (get(I_fsd, get(xN, (i, 1), ""), 0.0), get(I_fsd, get(xN, (i, 2), ""), 0.0), get(I_fsd, get(xN, (i, 3), ""), 0.0)) for i in S)
        push!(get!(I_groups, (truckdock[w], d), CT[]), (S, pd))
    end
    I_cost = total_cost(I_dock, I_groups)
    I_rnd = 0; I_acc = 0; I_rounds = 0
    while time() < I_deadline && isfinite(I_cost)
        I_rounds += 1
        improved = false
        for f in 1:nF, d in 1:nD
            time() > I_deadline && break
            haskey(I_groups, (f, d)) || continue
            cls = I_groups[(f, d)]
            length(cls) <= 1 && continue
            bx = sort(vcat([c[1] for c in cls]...))
            nc = rebuild_group(bx, f, d, 2 + 2 * I_rnd, false)
            ng = copy(I_groups); ng[(f, d)] = nc
            cc = total_cost(I_dock, ng)
            if cc < I_cost - 1.0e-7
                I_groups = ng; I_cost = cc; improved = true; I_acc += 1
            end
        end
        for f in 1:nF
            time() > I_deadline && break
            ng = copy(I_groups); anyg = false
            for d in 1:nD
                haskey(I_groups, (f, d)) || continue
                bx = sort(vcat([c[1] for c in I_groups[(f, d)]]...))
                ng[(f, d)] = rebuild_group(bx, f, d, 1 + I_rnd, true); anyg = true
            end
            anyg || continue
            cc = total_cost(I_dock, ng)
            if cc < I_cost - 1.0e-7
                I_groups = ng; I_cost = cc; improved = true; I_acc += 1
            end
        end
        for k in 1:nK, f2 in 1:nF
            time() > I_deadline && break
            (f2 == I_dock[k] || isempty(Wf[f2])) && continue
            nd, ng = move_ships(I_dock, I_groups, [k], [f2], I_rnd)
            cc = total_cost(nd, ng)
            if cc < I_cost - 1.0e-7
                I_dock = nd; I_groups = ng; I_cost = cc; improved = true; I_acc += 1
            end
        end
        for k1 in 1:nK, k2 in (k1 + 1):nK
            time() > I_deadline && break
            I_dock[k1] == I_dock[k2] && continue
            nd, ng = move_ships(I_dock, I_groups, [k1, k2], [I_dock[k2], I_dock[k1]], I_rnd)
            cc = total_cost(nd, ng)
            if cc < I_cost - 1.0e-7
                I_dock = nd; I_groups = ng; I_cost = cc; improved = true; I_acc += 1
            end
        end
        if !improved
            I_rnd += 1
            I_rnd > 40 && break
        end
    end
    I_vals = nothing
    I_newobj = I_obj0
    if isfinite(I_cost) && I_cost < I_obj0 - 1.0e-7
        cand = build_vars(I_dock, I_groups)
        cobj = objval(cand)
        if cobj < I_obj0 - 1.0e-7 && check_feasible(cand)
            I_vals = cand; I_newobj = cobj
        end
    end
    diag = Dict{String,Any}("start_obj" => I_obj0, "final_obj" => I_newobj, "accepted" => I_acc, "rounds" => I_rounds)
    if I_vals === nothing
        return Dict{String,Any}("method" => "agent_generated", "variables" => I_fsd, "diagnostics" => diag)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => I_vals, "diagnostics" => diag)
end