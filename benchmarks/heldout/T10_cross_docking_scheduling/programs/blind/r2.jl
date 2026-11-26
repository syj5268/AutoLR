function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    EPS = 1e-9
    model = lr.original.model
    allv = all_variables(model)
    nv = length(allv)
    vidx = Dict{VariableRef,Int}()
    kind = zeros(Int, nv); A1 = zeros(Int, nv); A2 = zeros(Int, nv); A3 = zeros(Int, nv)
    vnames = Vector{String}(undef, nv)
    kmap = Dict{String,Tuple{Int,Int}}("Delta" => (1, 2), "p" => (2, 2), "v" => (3, 2), "m" => (4, 1), "e" => (5, 2), "x" => (6, 2), "r_after" => (7, 3), "r_before" => (8, 3))
    for t in 1:nv
        var = allv[t]
        vidx[var] = t
        s = name(var)
        vnames[t] = s
        br = findfirst(isequal('['), s)
        br === nothing && continue
        pre = s[1:prevind(s, br)]
        haskey(kmap, pre) || continue
        kd, na = kmap[pre]
        nums = Int[]; cur = 0; ind = false
        for ch in s[br:end]
            if '0' <= ch <= '9'
                cur = cur * 10 + (ch - '0'); ind = true
            else
                ind && push!(nums, cur)
                cur = 0; ind = false
            end
        end
        ind && push!(nums, cur)
        length(nums) == na || continue
        kind[t] = kd; A1[t] = nums[1]
        na >= 2 && (A2[t] = nums[2])
        na >= 3 && (A3[t] = nums[3])
    end
    nK = maximum([A1[t] for t in 1:nv if kind[t] == 1]; init = 0)
    nF = max(1, maximum([A2[t] for t in 1:nv if kind[t] == 1]; init = 0))
    nB = maximum([A1[t] for t in 1:nv if kind[t] == 2 || kind[t] == 6]; init = 0)
    nW = maximum([kind[t] == 2 ? A2[t] : A1[t] for t in 1:nv if kind[t] in (2, 3, 4, 5)]; init = 0)
    nD = max(1, maximum([A2[t] for t in 1:nv if kind[t] == 3 || kind[t] == 5]; init = 0))
    idD = zeros(Int, nK, nF); idP = zeros(Int, nB, nW); idV = zeros(Int, nW, nD); idM = zeros(Int, nW)
    idE = zeros(Int, nW, nD); idX = zeros(Int, nB, 3); idRA = zeros(Int, nB, nB, 3); idRB = zeros(Int, nB, nB, 3)
    for t in 1:nv
        kd = kind[t]; a = A1[t]; b = A2[t]; c = A3[t]
        if kd == 1 && a >= 1 && b >= 1
            idD[a, b] = t
        elseif kd == 2 && a >= 1 && b >= 1
            idP[a, b] = t
        elseif kd == 3 && a >= 1 && b >= 1
            idV[a, b] = t
        elseif kd == 4 && a >= 1
            idM[a] = t
        elseif kd == 5 && a >= 1 && b >= 1
            idE[a, b] = t
        elseif kd == 6 && a >= 1 && 1 <= b <= 3
            idX[a, b] = t
        elseif kd == 7 && 1 <= a <= nB && 1 <= b <= nB && 1 <= c <= 3
            idRA[a, b, c] = t
        elseif kd == 8 && 1 <= a <= nB && 1 <= b <= nB && 1 <= c <= 3
            idRB[a, b, c] = t
        end
    end
    objf = objective_function(model)
    cobj = zeros(nv)
    for (var, cf) in objf.terms
        cobj[vidx[var]] += cf
    end
    objconst = Float64(objf.constant)
    vlb = fill(-Inf, nv); vub = fill(Inf, nv); vbin = falses(nv)
    for t in 1:nv
        var = allv[t]
        has_lower_bound(var) && (vlb[t] = lower_bound(var))
        has_upper_bound(var) && (vub[t] = upper_bound(var))
        is_binary(var) && (vbin[t] = true)
    end
    rV = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rS = Int[]; rR = Float64[]
    shipOf = zeros(Int, nB); destOf = zeros(Int, nB); dockOf = zeros(Int, nW)
    ready = zeros(nB, nW)
    c7M = zeros(nW, nD); c7T = zeros(nW, nD); c7E = zeros(nW, nD); c7R = zeros(nW, nD)
    Lax = zeros(3); ell = zeros(nB, 3); ubx = fill(Inf, nB, 3)
    for (Ft, St) in list_of_constraint_types(model)
        for cref in all_constraints(model, Ft, St)
            co = constraint_object(cref)
            fn = co.func; st = co.set
            sense = st isa MOI.EqualTo ? 0 : (st isa MOI.LessThan ? 1 : (st isa MOI.GreaterThan ? 2 : -1))
            sense < 0 && continue
            rhs = Float64(sense == 0 ? st.value : (sense == 1 ? st.upper : st.lower))
            if fn isa VariableRef
                tt = vidx[fn]
                sense != 2 && (vub[tt] = min(vub[tt], rhs))
                sense != 1 && (vlb[tt] = max(vlb[tt], rhs))
                if kind[tt] == 6 && sense != 2 && 1 <= A2[tt] <= 3
                    ubx[A1[tt], A2[tt]] = min(ubx[A1[tt], A2[tt]], rhs)
                end
                continue
            end
            fn isa GenericAffExpr || continue
            rhs -= fn.constant
            vs = Int[]; cs = Float64[]
            for (var, cf) in fn.terms
                cf == 0 && continue
                push!(vs, vidx[var]); push!(cs, Float64(cf))
            end
            push!(rV, vs); push!(rC, cs); push!(rS, sense); push!(rR, rhs)
            cnt = zeros(Int, 8)
            for tt in vs
                kind[tt] > 0 && (cnt[kind[tt]] += 1)
            end
            nvs = length(vs)
            if sense == 0 && cnt[1] == 1 && cnt[2] >= 1
                td = vs[findfirst(z -> kind[z] == 1, vs)]
                for tt in vs
                    if kind[tt] == 2
                        shipOf[A1[tt]] = A1[td]; dockOf[A2[tt]] = A2[td]
                    end
                end
            elseif sense == 2 && nvs == 2 && cnt[3] == 1 && cnt[2] == 1
                tv = vs[findfirst(z -> kind[z] == 3, vs)]
                tp = vs[findfirst(z -> kind[z] == 2, vs)]
                destOf[A1[tp]] = A2[tv]
            elseif sense == 2 && nvs == 2 && cnt[4] == 1 && cnt[2] == 1
                q = findfirst(z -> kind[z] == 2, vs)
                ready[A1[vs[q]], A2[vs[q]]] = -cs[q] / cs[3 - q]
            elseif sense == 1 && cnt[5] == 1 && cnt[4] == 1
                qe = findfirst(z -> kind[z] == 5, vs)
                w = A1[vs[qe]]; d = A2[vs[qe]]
                c7R[w, d] = rhs; c7E[w, d] = cs[qe]
                for q in 1:nvs
                    tt = vs[q]
                    if kind[tt] == 4
                        c7M[w, d] = cs[q]
                    elseif kind[tt] == 3 && A1[tt] == w && A2[tt] == d
                        c7T[w, d] = cs[q]
                    end
                end
            elseif sense == 1 && nvs == 1 && cnt[6] == 1 && cs[1] > 0
                tt = vs[1]
                if 1 <= A2[tt] <= 3
                    ubx[A1[tt], A2[tt]] = min(ubx[A1[tt], A2[tt]], rhs / cs[1])
                end
            elseif sense == 1 && nvs == 3 && cnt[6] == 2 && cnt[7] + cnt[8] == 1
                q = findfirst(z -> kind[z] == 7 || kind[z] == 8, vs)
                a = A3[vs[q]]; Lv = cs[q]
                qx = findfirst(qq -> kind[vs[qq]] == 6 && cs[qq] > 0, 1:3)
                if 1 <= a <= 3 && qx !== nothing
                    Lax[a] = max(Lax[a], Lv)
                    ell[A1[vs[qx]], a] = Lv - rhs
                end
            end
        end
    end
    nWf = max(1, div(nW, nF))
    for w in 1:nW
        dockOf[w] == 0 && (dockOf[w] = min(nF, div(w - 1, nWf) + 1))
    end
    for i in 1:nB
        (shipOf[i] == 0 && nK > 0) && (shipOf[i] = 1)
        destOf[i] == 0 && (destOf[i] = 1)
    end
    for a in 1:3
        if Lax[a] <= 0
            Lax[a] = maximum([isfinite(ubx[i, a]) ? ubx[i, a] + ell[i, a] : 0.0 for i in 1:nB]; init = 0.0)
        end
    end
    trucksOf = [Int[] for f in 1:nF]
    for w in 1:nW
        push!(trucksOf[dockOf[w]], w)
    end
    boxesOf = [Int[] for k in 1:nK]
    for i in 1:nB
        shipOf[i] > 0 && push!(boxesOf[shipOf[i]], i)
    end
    cof = [idD[k, f] > 0 ? cobj[idD[k, f]] : 0.0 for k in 1:nK, f in 1:nF]
    cfd = [idV[w, d] > 0 ? cobj[idV[w, d]] : 0.0 for w in 1:nW, d in 1:nD]
    ce = [idE[w, d] > 0 ? cobj[idE[w, d]] : 0.0 for w in 1:nW, d in 1:nD]
    cm = [idM[w] > 0 ? cobj[idM[w]] : 0.0 for w in 1:nW]
    vol = [ell[i, 1] * ell[i, 2] * ell[i, 3] for i in 1:nB]
    tvol = Lax[1] * Lax[2] * Lax[3]
    cofmin = [minimum(cof[k, :]) for k in 1:nK]
    LoadT = Tuple{Vector{Int},Vector{NTuple{3,Float64}}}
    function emaxf(w::Int, d::Int, m::Float64, vv::Float64)
        c7E[w, d] < 0 || return 0.0
        return max(0.0, (c7M[w, d] * m + c7T[w, d] * vv - c7R[w, d]) / (-c7E[w, d]))
    end
    function tcost(w::Int, d::Int, boxes::Vector{Int})
        m = 0.0
        for i in boxes
            ready[i, w] > m && (m = ready[i, w])
        end
        used = !isempty(boxes)
        c = cm[w] * m
        for dd in 1:nD
            vv = (used && dd == d) ? 1.0 : 0.0
            c += cfd[w, dd] * vv + ce[w, dd] * emaxf(w, dd, m, vv)
        end
        c
    end
    function estc(f::Int, d::Int, boxes::Vector{Int})
        bc = Inf
        for w in trucksOf[f]
            cc = tcost(w, d, boxes) - tcost(w, 0, Int[])
            cc < bc && (bc = cc)
        end
        bc
    end
    single = [estc(f, destOf[i], [i]) for i in 1:nB, f in 1:nF]
    rmin = [isempty(trucksOf[f]) ? 0.0 : minimum([ready[i, w] for w in trucksOf[f]]) for i in 1:nB, f in 1:nF]
    cfdmin = [isempty(trucksOf[f]) ? 0.0 : minimum([cfd[w, d] for w in trucksOf[f]]) for f in 1:nF, d in 1:nD]
    tset(p::NTuple{3,Float64}, a::Int, vl::Float64) = a == 1 ? (vl, p[2], p[3]) : (a == 2 ? (p[1], vl, p[3]) : (p[1], p[2], vl))
    function fitsat(b::Int, pt::NTuple{3,Float64}, pl::Vector{Int}, P::Vector{NTuple{3,Float64}})
        for a in 1:3
            (pt[a] + ell[b, a] <= Lax[a] + EPS && pt[a] <= ubx[b, a] + EPS) || return false
        end
        for q in eachindex(pl)
            j = pl[q]; pq = P[q]
            if pt[1] < pq[1] + ell[j, 1] - EPS && pq[1] < pt[1] + ell[b, 1] - EPS && pt[2] < pq[2] + ell[j, 2] - EPS && pq[2] < pt[2] + ell[b, 2] - EPS && pt[3] < pq[3] + ell[j, 3] - EPS && pq[3] < pt[3] + ell[b, 3] - EPS
                return false
            end
        end
        true
    end
    function projc(np::NTuple{3,Float64}, a2::Int, pl::Vector{Int}, P::Vector{NTuple{3,Float64}})
        bst = 0.0
        for q in eachindex(pl)
            j = pl[q]; top = P[q][a2] + ell[j, a2]
            (top <= np[a2] + EPS && top > bst) || continue
            ok = true
            for c in 1:3
                c == a2 && continue
                if !(P[q][c] - EPS <= np[c] && np[c] < P[q][c] + ell[j, c] - EPS)
                    ok = false; break
                end
            end
            ok && (bst = top)
        end
        bst
    end
    function addpts!(pts::Vector{NTuple{3,Float64}}, pt::NTuple{3,Float64}, b::Int, pl::Vector{Int}, P::Vector{NTuple{3,Float64}})
        for a in 1:3
            np = tset(pt, a, pt[a] + ell[b, a])
            np[a] < Lax[a] - EPS || continue
            (np in pts) || push!(pts, np)
            for a2 in 1:3
                a2 == a && continue
                pp = tset(np, a2, projc(np, a2, pl, P))
                (pp in pts) || push!(pts, pp)
            end
        end
        nothing
    end
    epscore(pt::NTuple{3,Float64}, mode::Int) = mode == 1 ? pt[1] + pt[2] + pt[3] : (mode == 2 ? pt[3] * 1e7 + pt[2] * 1e3 + pt[1] : pt[1] * 1e7 + pt[2] * 1e3 + pt[3])
    function ep_pack(order::Vector{Int}, mode::Int)
        pl = Int[]; P = NTuple{3,Float64}[]
        pts = NTuple{3,Float64}[(0.0, 0.0, 0.0)]
        for b in order
            bq = 0; bs = Inf
            for q in eachindex(pts)
                sc = epscore(pts[q], mode)
                sc < bs || continue
                if fitsat(b, pts[q], pl, P)
                    bq = q; bs = sc
                end
            end
            bq == 0 && continue
            pt = pts[bq]
            splice!(pts, bq)
            push!(pl, b); push!(P, pt)
            addpts!(pts, pt, b, pl, P)
        end
        return pl, P
    end
    function pack_all(U::Vector{Int}, f::Int)
        isempty(U) && return (Int[], NTuple{3,Float64}[])
        sum(vol[i] for i in U) <= tvol * (1 + 1e-9) + 1e-6 || return nothing
        ords = Vector{Int}[sort(U, by = i -> (-vol[i], i)), sort(U, by = i -> (-max(ell[i, 1], ell[i, 2], ell[i, 3]), i)), sort(U, by = i -> (-rmin[i, f], -vol[i], i)), sort(U, by = i -> (-ell[i, 1] * ell[i, 2], i))]
        for o in ords, mode in 1:3
            pl, P = ep_pack(o, mode)
            length(pl) == length(U) && return (pl, P)
        end
        return nothing
    end
    function gen_columns(f::Int, G::Vector{Int}, effort::Int)
        cols = LoadT[]
        seen = Set{Vector{Int}}()
        function addc(order::Vector{Int}, mode::Int)
            pl, P = ep_pack(order, mode)
            key = sort(pl)
            if !(key in seen)
                push!(seen, key); push!(cols, (pl, P))
            end
            nothing
        end
        byvol = sort(G, by = i -> (-vol[i], i))
        addc(byvol, 1)
        addc(sort(G, by = i -> (-rmin[i, f], -vol[i], i)), 1)
        addc(sort(G, by = i -> (rmin[i, f], -vol[i], i)), 1)
        if effort >= 2
            addc(byvol, 2); addc(byvol, 3)
        end
        for s in G
            rest = [i for i in G if i != s]
            sort!(rest, by = i -> (abs(rmin[i, f] - rmin[s, f]), -vol[i], i))
            addc(vcat(s, rest), 1)
            if effort >= 2
                addc(vcat(s, rest), 2); addc(vcat(s, rest), 3)
                rest2 = sort([i for i in G if i != s], by = i -> (-vol[i], i))
                addc(vcat(s, rest2), 1)
            end
        end
        cols
    end
    function cover(f::Int, d::Int, G::Vector{Int}, cols, mode::Int)
        unc = Set{Int}(G)
        loads = LoadT[]
        while !isempty(unc)
            bsc = (Inf, Inf)
            bsub = Int[]; bP = NTuple{3,Float64}[]
            for (pl, P) in cols
                idx = [q for q in eachindex(pl) if pl[q] in unc]
                isempty(idx) && continue
                sub = pl[idx]
                cc = estc(f, d, sub)
                nsub = Float64(length(sub))
                sc = mode == 1 ? (cc / nsub, -nsub) : (-nsub, cc)
                if sc < bsc
                    bsc = sc; bsub = sub; bP = P[idx]
                end
            end
            if isempty(bsub)
                bsub = [minimum(unc)]; bP = [(0.0, 0.0, 0.0)]
            end
            push!(loads, (bsub, bP))
            for i in bsub
                pop!(unc, i)
            end
        end
        loads
    end
    function firstfit(f::Int, G::Vector{Int}, om::Int)
        rest = om == 1 ? sort(G, by = i -> (-vol[i], i)) : sort(G, by = i -> (-rmin[i, f], -vol[i], i))
        loads = LoadT[]
        while !isempty(rest)
            pl, P = ep_pack(rest, 1)
            if isempty(pl)
                pl = [rest[1]]; P = [(0.0, 0.0, 0.0)]
            end
            push!(loads, (pl, P))
            sp = Set(pl)
            rest = [i for i in rest if !(i in sp)]
        end
        loads
    end
    function merge_loads(f::Int, d::Int, loads0::Vector, countmode::Bool)
        loads = LoadT[l for l in loads0]
        changed = true
        while changed
            changed = false
            n = length(loads)
            for a in 1:n-1, b in a+1:n
                U = vcat(loads[a][1], loads[b][1])
                cm2 = estc(f, d, U); cs2 = estc(f, d, loads[a][1]) + estc(f, d, loads[b][1])
                (countmode || cm2 <= cs2 + 1e-9) || continue
                res = pack_all(U, f)
                res === nothing && continue
                loads[a] = res
                splice!(loads, b)
                changed = true
                break
            end
        end
        loads
    end
    gcache = Dict{Any,Any}()
    function group_opts(f::Int, d::Int, G::Vector{Int}, effort::Int)
        key = (effort, f, d, G)
        haskey(gcache, key) && return gcache[key]
        cols = gen_columns(f, G, effort)
        lists = Vector{LoadT}[]
        push!(lists, merge_loads(f, d, cover(f, d, G, cols, 1), false))
        push!(lists, merge_loads(f, d, cover(f, d, G, cols, 2), true))
        push!(lists, merge_loads(f, d, firstfit(f, G, 1), true))
        if effort >= 2
            push!(lists, merge_loads(f, d, firstfit(f, G, 2), true))
            push!(lists, merge_loads(f, d, cover(f, d, G, cols, 1), true))
        end
        opts = Tuple{Float64,Vector{LoadT}}[]
        for Lp in lists
            push!(opts, (sum(estc(f, d, l[1]) for l in Lp), Lp))
        end
        gcache[key] = opts
        opts
    end
    function match_trucks(f::Int, loads)
        ws = trucksOf[f]; nw = length(ws); nl = length(loads)
        emp = [tcost(ws[q], 0, Int[]) for q in 1:nw]
        Dm = [tcost(ws[q], loads[l][1], loads[l][2]) - emp[q] for l in 1:nl, q in 1:nw]
        ordl = sort(collect(1:nl), by = l -> (-(maximum(Dm[l, :]) - minimum(Dm[l, :])), l))
        asg = zeros(Int, nl); usd = falses(nw)
        for l in ordl
            bq = 0; bv = Inf
            for q in 1:nw
                if !usd[q] && Dm[l, q] < bv
                    bq = q; bv = Dm[l, q]
                end
            end
            asg[l] = bq; usd[bq] = true
        end
        imp = true
        while imp
            imp = false
            for l1 in 1:nl, l2 in l1+1:nl
                if Dm[l1, asg[l2]] + Dm[l2, asg[l1]] < Dm[l1, asg[l1]] + Dm[l2, asg[l2]] - 1e-9
                    tmp = asg[l1]; asg[l1] = asg[l2]; asg[l2] = tmp; imp = true
                end
            end
            for l in 1:nl, q in 1:nw
                if !usd[q] && Dm[l, q] < Dm[l, asg[l]] - 1e-9
                    usd[asg[l]] = false; asg[l] = q; usd[q] = true; imp = true
                end
            end
        end
        cost = sum(emp; init = 0.0) + sum([Dm[l, asg[l]] for l in 1:nl]; init = 0.0)
        res = [(ws[asg[l]], loads[l][2], loads[l][3]) for l in 1:nl]
        return (cost, res)
    end
    function solve_dock(f::Int, groups, effort::Int)
        ntr = length(trucksOf[f])
        ops = [group_opts(f, g[1], g[2], effort) for g in groups]
        dp = Dict{Int,Tuple{Float64,Vector{Int}}}(0 => (0.0, Int[]))
        for g in eachindex(ops)
            nd = Dict{Int,Tuple{Float64,Vector{Int}}}()
            for tk in sort(collect(keys(dp)))
                c0, ch = dp[tk]
                for oi in eachindex(ops[g])
                    oc, ol = ops[g][oi]
                    t2 = tk + length(ol)
                    t2 <= ntr || continue
                    c2 = c0 + oc
                    if !haskey(nd, t2) || c2 < nd[t2][1] - 1e-12
                        nd[t2] = (c2, vcat(ch, oi))
                    end
                end
            end
            isempty(nd) && return nothing
            dp = nd
        end
        sts = sort(collect(values(dp)), by = first)
        bres = nothing
        for (c0, ch) in sts[1:min(3, length(sts))]
            loads = Tuple{Int,Vector{Int},Vector{NTuple{3,Float64}}}[]
            for g in eachindex(ops)
                for l in ops[g][ch[g]][2]
                    push!(loads, (groups[g][1], l[1], l[2]))
                end
            end
            r = match_trucks(f, loads)
            if bres === nothing || r[1] < bres[1]
                bres = r
            end
        end
        bres
    end
    function solve_assign(sd::Vector{Int}, effort::Int)
        total = 0.0
        for k in 1:nK
            total += cof[k, sd[k]]
        end
        boxTruck = zeros(Int, nB); pos = zeros(nB, 3)
        for f in 1:nF
            groups = Tuple{Int,Vector{Int}}[]
            for d in 1:nD
                G = [i for i in 1:nB if sd[shipOf[i]] == f && destOf[i] == d]
                isempty(G) || push!(groups, (d, G))
            end
            if isempty(groups)
                for w in trucksOf[f]
                    total += tcost(w, 0, Int[])
                end
                continue
            end
            r = solve_dock(f, groups, effort)
            r === nothing && return nothing
            total += r[1]
            for (w, bx, P) in r[2]
                for q in eachindex(bx)
                    boxTruck[bx[q]] = w
                    for a in 1:3
                        pos[bx[q], a] = P[q][a]
                    end
                end
            end
        end
        any(boxTruck .== 0) && return nothing
        return (total, copy(sd), boxTruck, pos)
    end
    function est_assign(sd::Vector{Int})
        c = 0.0
        for k in 1:nK
            c += sd[k] > 0 ? cof[k, sd[k]] : cofmin[k]
        end
        vfd = zeros(nF, nD); lt = zeros(Int, nF, nD); lv = fill(-Inf, nF, nD)
        for i in 1:nB
            f = sd[shipOf[i]]
            f == 0 && continue
            d = destOf[i]
            vfd[f, d] += vol[i]
            if rmin[i, f] > lv[f, d]
                lv[f, d] = rmin[i, f]; lt[f, d] = i
            end
        end
        for f in 1:nF
            nt = 0
            for d in 1:nD
                lt[f, d] == 0 && continue
                lb = tvol > 0 ? max(1, ceil(Int, vfd[f, d] / tvol - 1e-9)) : 1
                ne = tvol > 0 ? max(1, ceil(Int, vfd[f, d] / (0.8 * tvol) - 1e-9)) : 1
                nt += lb
                c += single[lt[f, d], f] + (ne - 1) * cfdmin[f, d]
            end
            nt > length(trucksOf[f]) && return Inf
        end
        c
    end
    function gen_candidates(maxc::Int, dl::Float64)
        sd0 = zeros(Int, nK)
        for k in 1:nK
            isempty(boxesOf[k]) && (sd0[k] = argmin(cof[k, :]))
        end
        S = [k for k in 1:nK if !isempty(boxesOf[k])]
        svol = [sum([vol[i] for i in boxesOf[k]]; init = 0.0) for k in 1:nK]
        sort!(S, by = k -> (-svol[k], k))
        nS = length(S)
        out = Tuple{Float64,Vector{Int}}[]
        if Float64(nF)^nS <= 6000
            idx = ones(Int, nS)
            while true
                sd = copy(sd0)
                for q in 1:nS
                    sd[S[q]] = idx[q]
                end
                ev = est_assign(sd)
                isfinite(ev) && push!(out, (ev, sd))
                q = 1
                while q <= nS
                    idx[q] += 1
                    idx[q] <= nF && break
                    idx[q] = 1; q += 1
                end
                q > nS && break
            end
        else
            beam = [copy(sd0)]
            BW = 150
            for k in S
                nb = Tuple{Float64,Vector{Int}}[]
                for sd in beam, f in 1:nF
                    s2 = copy(sd); s2[k] = f
                    ev = est_assign(s2)
                    isfinite(ev) && push!(nb, (ev, s2))
                end
                isempty(nb) && break
                sort!(nb, by = first)
                beam = [y[2] for y in nb[1:min(BW, length(nb))]]
                time() > dl && (BW = max(10, div(BW, 2)))
            end
            for sd in beam
                all(sd[k] > 0 for k in S) || continue
                push!(out, (est_assign(sd), sd))
            end
        end
        sort!(out, by = first)
        res = [y[2] for y in out[1:min(maxc, length(out))]]
        g = copy(sd0)
        for k in S
            g[k] = argmin(cof[k, :])
        end
        (g in res) || push!(res, g)
        res
    end
    function build_vals(sd::Vector{Int}, boxTruck::Vector{Int}, pos::Matrix{Float64})
        val = zeros(nv)
        for t in 1:nv
            if kind[t] == 0
                val[t] = isfinite(vlb[t]) ? vlb[t] : (isfinite(vub[t]) ? min(0.0, vub[t]) : 0.0)
            end
        end
        for k in 1:nK, f in 1:nF
            idD[k, f] > 0 && (val[idD[k, f]] = sd[k] == f ? 1.0 : 0.0)
        end
        mw = zeros(nW); tdst = zeros(Int, nW)
        for i in 1:nB
            w = boxTruck[i]
            idP[i, w] > 0 && (val[idP[i, w]] = 1.0)
            tdst[w] = destOf[i]
            mw[w] = max(mw[w], ready[i, w])
            for a in 1:3
                idX[i, a] > 0 && (val[idX[i, a]] = pos[i, a])
            end
        end
        for w in 1:nW
            idM[w] > 0 && (val[idM[w]] = mw[w])
            for d in 1:nD
                vv = tdst[w] == d ? 1.0 : 0.0
                idV[w, d] > 0 && (val[idV[w, d]] = vv)
                idE[w, d] > 0 && (val[idE[w, d]] = emaxf(w, d, mw[w], vv))
            end
        end
        for i in 1:nB, j in i+1:nB
            boxTruck[i] == boxTruck[j] || continue
            for a in 1:3
                if pos[i, a] + ell[i, a] <= pos[j, a] + EPS
                    idRB[i, j, a] > 0 && (val[idRB[i, j, a]] = 1.0)
                    break
                elseif pos[j, a] + ell[j, a] <= pos[i, a] + EPS
                    idRA[i, j, a] > 0 && (val[idRA[i, j, a]] = 1.0)
                    break
                end
            end
        end
        val
    end
    function objval(val::Vector{Float64})
        z = objconst
        for t in 1:nv
            z += cobj[t] * val[t]
        end
        z
    end
    function checkv(val::Vector{Float64})
        for t in 1:nv
            y = val[t]
            (y >= vlb[t] - 1e-9 && y <= vub[t] + 1e-9) || return false
            (vbin[t] && !(y == 0.0 || y == 1.0)) && return false
        end
        for r in eachindex(rV)
            s = 0.0
            vs = rV[r]; cs = rC[r]
            for q in eachindex(vs)
                s += cs[q] * val[vs[q]]
            end
            if rS[r] == 0
                abs(s - rR[r]) <= 1e-6 || return false
            elseif rS[r] == 1
                s <= rR[r] + 1e-6 || return false
            else
                s >= rR[r] - 1e-6 || return false
            end
        end
        true
    end
    function mkout(val::Vector{Float64}, diag::Dict{String,Any})
        vars = Dict{String,Float64}()
        for t in 1:nv
            vars[vnames[t]] = val[t]
        end
        for nmv in lr.original.variable_names
            haskey(vars, nmv) || (vars[nmv] = 0.0)
        end
        Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
    end
    let
        soft = t0 + 0.35 * budget
        hardr = t0 + 0.75 * budget
        cands = gen_candidates(500, t0 + 0.15 * budget)
        results = Any[]
        bestc = Inf
        npk = 0
        for sd in cands
            (npk >= 1 && isfinite(bestc) && time() > soft) && break
            time() > hardr && break
            r = solve_assign(sd, 1)
            npk += 1
            r === nothing && continue
            push!(results, r)
            r[1] < bestc && (bestc = r[1])
        end
        if isempty(results)
            for sd in cands[1:min(length(cands), 30)]
                time() > hardr && break
                r = solve_assign(sd, 2)
                r === nothing || push!(results, r)
            end
        end
        sort!(results, by = first)
        for r in results
            val = build_vals(r[2], r[3], r[4])
            if checkv(val)
                return mkout(val, Dict{String,Any}("obj" => objval(val), "packed" => npk, "cands" => length(cands)))
            end
        end
        sdf = isempty(cands) ? ones(Int, nK) : cands[1]
        btf = [isempty(trucksOf[sdf[shipOf[i]]]) ? 1 : trucksOf[sdf[shipOf[i]]][1] for i in 1:nB]
        valf = build_vals(sdf, btf, zeros(nB, 3))
        return mkout(valf, Dict{String,Any}("fallback" => true))
    end
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    EPS = 1e-9
    model = lr.original.model
    allv = all_variables(model)
    nv = length(allv)
    vidx = Dict{VariableRef,Int}()
    kind = zeros(Int, nv); A1 = zeros(Int, nv); A2 = zeros(Int, nv); A3 = zeros(Int, nv)
    vnames = Vector{String}(undef, nv)
    kmap = Dict{String,Tuple{Int,Int}}("Delta" => (1, 2), "p" => (2, 2), "v" => (3, 2), "m" => (4, 1), "e" => (5, 2), "x" => (6, 2), "r_after" => (7, 3), "r_before" => (8, 3))
    for t in 1:nv
        var = allv[t]
        vidx[var] = t
        s = name(var)
        vnames[t] = s
        br = findfirst(isequal('['), s)
        br === nothing && continue
        pre = s[1:prevind(s, br)]
        haskey(kmap, pre) || continue
        kd, na = kmap[pre]
        nums = Int[]; cur = 0; ind = false
        for ch in s[br:end]
            if '0' <= ch <= '9'
                cur = cur * 10 + (ch - '0'); ind = true
            else
                ind && push!(nums, cur)
                cur = 0; ind = false
            end
        end
        ind && push!(nums, cur)
        length(nums) == na || continue
        kind[t] = kd; A1[t] = nums[1]
        na >= 2 && (A2[t] = nums[2])
        na >= 3 && (A3[t] = nums[3])
    end
    nK = maximum([A1[t] for t in 1:nv if kind[t] == 1]; init = 0)
    nF = max(1, maximum([A2[t] for t in 1:nv if kind[t] == 1]; init = 0))
    nB = maximum([A1[t] for t in 1:nv if kind[t] == 2 || kind[t] == 6]; init = 0)
    nW = maximum([kind[t] == 2 ? A2[t] : A1[t] for t in 1:nv if kind[t] in (2, 3, 4, 5)]; init = 0)
    nD = max(1, maximum([A2[t] for t in 1:nv if kind[t] == 3 || kind[t] == 5]; init = 0))
    idD = zeros(Int, nK, nF); idP = zeros(Int, nB, nW); idV = zeros(Int, nW, nD); idM = zeros(Int, nW)
    idE = zeros(Int, nW, nD); idX = zeros(Int, nB, 3); idRA = zeros(Int, nB, nB, 3); idRB = zeros(Int, nB, nB, 3)
    for t in 1:nv
        kd = kind[t]; a = A1[t]; b = A2[t]; c = A3[t]
        if kd == 1 && a >= 1 && b >= 1
            idD[a, b] = t
        elseif kd == 2 && a >= 1 && b >= 1
            idP[a, b] = t
        elseif kd == 3 && a >= 1 && b >= 1
            idV[a, b] = t
        elseif kd == 4 && a >= 1
            idM[a] = t
        elseif kd == 5 && a >= 1 && b >= 1
            idE[a, b] = t
        elseif kd == 6 && a >= 1 && 1 <= b <= 3
            idX[a, b] = t
        elseif kd == 7 && 1 <= a <= nB && 1 <= b <= nB && 1 <= c <= 3
            idRA[a, b, c] = t
        elseif kd == 8 && 1 <= a <= nB && 1 <= b <= nB && 1 <= c <= 3
            idRB[a, b, c] = t
        end
    end
    objf = objective_function(model)
    cobj = zeros(nv)
    for (var, cf) in objf.terms
        cobj[vidx[var]] += cf
    end
    objconst = Float64(objf.constant)
    vlb = fill(-Inf, nv); vub = fill(Inf, nv); vbin = falses(nv)
    for t in 1:nv
        var = allv[t]
        has_lower_bound(var) && (vlb[t] = lower_bound(var))
        has_upper_bound(var) && (vub[t] = upper_bound(var))
        is_binary(var) && (vbin[t] = true)
    end
    rV = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rS = Int[]; rR = Float64[]
    shipOf = zeros(Int, nB); destOf = zeros(Int, nB); dockOf = zeros(Int, nW)
    ready = zeros(nB, nW)
    c7M = zeros(nW, nD); c7T = zeros(nW, nD); c7E = zeros(nW, nD); c7R = zeros(nW, nD)
    Lax = zeros(3); ell = zeros(nB, 3); ubx = fill(Inf, nB, 3)
    for (Ft, St) in list_of_constraint_types(model)
        for cref in all_constraints(model, Ft, St)
            co = constraint_object(cref)
            fn = co.func; st = co.set
            sense = st isa MOI.EqualTo ? 0 : (st isa MOI.LessThan ? 1 : (st isa MOI.GreaterThan ? 2 : -1))
            sense < 0 && continue
            rhs = Float64(sense == 0 ? st.value : (sense == 1 ? st.upper : st.lower))
            if fn isa VariableRef
                tt = vidx[fn]
                sense != 2 && (vub[tt] = min(vub[tt], rhs))
                sense != 1 && (vlb[tt] = max(vlb[tt], rhs))
                if kind[tt] == 6 && sense != 2 && 1 <= A2[tt] <= 3
                    ubx[A1[tt], A2[tt]] = min(ubx[A1[tt], A2[tt]], rhs)
                end
                continue
            end
            fn isa GenericAffExpr || continue
            rhs -= fn.constant
            vs = Int[]; cs = Float64[]
            for (var, cf) in fn.terms
                cf == 0 && continue
                push!(vs, vidx[var]); push!(cs, Float64(cf))
            end
            push!(rV, vs); push!(rC, cs); push!(rS, sense); push!(rR, rhs)
            cnt = zeros(Int, 8)
            for tt in vs
                kind[tt] > 0 && (cnt[kind[tt]] += 1)
            end
            nvs = length(vs)
            if sense == 0 && cnt[1] == 1 && cnt[2] >= 1
                td = vs[findfirst(z -> kind[z] == 1, vs)]
                for tt in vs
                    if kind[tt] == 2
                        shipOf[A1[tt]] = A1[td]; dockOf[A2[tt]] = A2[td]
                    end
                end
            elseif sense == 2 && nvs == 2 && cnt[3] == 1 && cnt[2] == 1
                tv = vs[findfirst(z -> kind[z] == 3, vs)]
                tp = vs[findfirst(z -> kind[z] == 2, vs)]
                destOf[A1[tp]] = A2[tv]
            elseif sense == 2 && nvs == 2 && cnt[4] == 1 && cnt[2] == 1
                q = findfirst(z -> kind[z] == 2, vs)
                ready[A1[vs[q]], A2[vs[q]]] = -cs[q] / cs[3 - q]
            elseif sense == 1 && cnt[5] == 1 && cnt[4] == 1
                qe = findfirst(z -> kind[z] == 5, vs)
                w = A1[vs[qe]]; d = A2[vs[qe]]
                c7R[w, d] = rhs; c7E[w, d] = cs[qe]
                for q in 1:nvs
                    tt = vs[q]
                    if kind[tt] == 4
                        c7M[w, d] = cs[q]
                    elseif kind[tt] == 3 && A1[tt] == w && A2[tt] == d
                        c7T[w, d] = cs[q]
                    end
                end
            elseif sense == 1 && nvs == 1 && cnt[6] == 1 && cs[1] > 0
                tt = vs[1]
                if 1 <= A2[tt] <= 3
                    ubx[A1[tt], A2[tt]] = min(ubx[A1[tt], A2[tt]], rhs / cs[1])
                end
            elseif sense == 1 && nvs == 3 && cnt[6] == 2 && cnt[7] + cnt[8] == 1
                q = findfirst(z -> kind[z] == 7 || kind[z] == 8, vs)
                a = A3[vs[q]]; Lv = cs[q]
                qx = findfirst(qq -> kind[vs[qq]] == 6 && cs[qq] > 0, 1:3)
                if 1 <= a <= 3 && qx !== nothing
                    Lax[a] = max(Lax[a], Lv)
                    ell[A1[vs[qx]], a] = Lv - rhs
                end
            end
        end
    end
    nWf = max(1, div(nW, nF))
    for w in 1:nW
        dockOf[w] == 0 && (dockOf[w] = min(nF, div(w - 1, nWf) + 1))
    end
    for i in 1:nB
        (shipOf[i] == 0 && nK > 0) && (shipOf[i] = 1)
        destOf[i] == 0 && (destOf[i] = 1)
    end
    for a in 1:3
        if Lax[a] <= 0
            Lax[a] = maximum([isfinite(ubx[i, a]) ? ubx[i, a] + ell[i, a] : 0.0 for i in 1:nB]; init = 0.0)
        end
    end
    trucksOf = [Int[] for f in 1:nF]
    for w in 1:nW
        push!(trucksOf[dockOf[w]], w)
    end
    boxesOf = [Int[] for k in 1:nK]
    for i in 1:nB
        shipOf[i] > 0 && push!(boxesOf[shipOf[i]], i)
    end
    cof = [idD[k, f] > 0 ? cobj[idD[k, f]] : 0.0 for k in 1:nK, f in 1:nF]
    cfd = [idV[w, d] > 0 ? cobj[idV[w, d]] : 0.0 for w in 1:nW, d in 1:nD]
    ce = [idE[w, d] > 0 ? cobj[idE[w, d]] : 0.0 for w in 1:nW, d in 1:nD]
    cm = [idM[w] > 0 ? cobj[idM[w]] : 0.0 for w in 1:nW]
    vol = [ell[i, 1] * ell[i, 2] * ell[i, 3] for i in 1:nB]
    tvol = Lax[1] * Lax[2] * Lax[3]
    cofmin = [minimum(cof[k, :]) for k in 1:nK]
    LoadT = Tuple{Vector{Int},Vector{NTuple{3,Float64}}}
    function emaxf(w::Int, d::Int, m::Float64, vv::Float64)
        c7E[w, d] < 0 || return 0.0
        return max(0.0, (c7M[w, d] * m + c7T[w, d] * vv - c7R[w, d]) / (-c7E[w, d]))
    end
    function tcost(w::Int, d::Int, boxes::Vector{Int})
        m = 0.0
        for i in boxes
            ready[i, w] > m && (m = ready[i, w])
        end
        used = !isempty(boxes)
        c = cm[w] * m
        for dd in 1:nD
            vv = (used && dd == d) ? 1.0 : 0.0
            c += cfd[w, dd] * vv + ce[w, dd] * emaxf(w, dd, m, vv)
        end
        c
    end
    function estc(f::Int, d::Int, boxes::Vector{Int})
        bc = Inf
        for w in trucksOf[f]
            cc = tcost(w, d, boxes) - tcost(w, 0, Int[])
            cc < bc && (bc = cc)
        end
        bc
    end
    single = [estc(f, destOf[i], [i]) for i in 1:nB, f in 1:nF]
    rmin = [isempty(trucksOf[f]) ? 0.0 : minimum([ready[i, w] for w in trucksOf[f]]) for i in 1:nB, f in 1:nF]
    cfdmin = [isempty(trucksOf[f]) ? 0.0 : minimum([cfd[w, d] for w in trucksOf[f]]) for f in 1:nF, d in 1:nD]
    tset(p::NTuple{3,Float64}, a::Int, vl::Float64) = a == 1 ? (vl, p[2], p[3]) : (a == 2 ? (p[1], vl, p[3]) : (p[1], p[2], vl))
    function fitsat(b::Int, pt::NTuple{3,Float64}, pl::Vector{Int}, P::Vector{NTuple{3,Float64}})
        for a in 1:3
            (pt[a] + ell[b, a] <= Lax[a] + EPS && pt[a] <= ubx[b, a] + EPS) || return false
        end
        for q in eachindex(pl)
            j = pl[q]; pq = P[q]
            if pt[1] < pq[1] + ell[j, 1] - EPS && pq[1] < pt[1] + ell[b, 1] - EPS && pt[2] < pq[2] + ell[j, 2] - EPS && pq[2] < pt[2] + ell[b, 2] - EPS && pt[3] < pq[3] + ell[j, 3] - EPS && pq[3] < pt[3] + ell[b, 3] - EPS
                return false
            end
        end
        true
    end
    function projc(np::NTuple{3,Float64}, a2::Int, pl::Vector{Int}, P::Vector{NTuple{3,Float64}})
        bst = 0.0
        for q in eachindex(pl)
            j = pl[q]; top = P[q][a2] + ell[j, a2]
            (top <= np[a2] + EPS && top > bst) || continue
            ok = true
            for c in 1:3
                c == a2 && continue
                if !(P[q][c] - EPS <= np[c] && np[c] < P[q][c] + ell[j, c] - EPS)
                    ok = false; break
                end
            end
            ok && (bst = top)
        end
        bst
    end
    function addpts!(pts::Vector{NTuple{3,Float64}}, pt::NTuple{3,Float64}, b::Int, pl::Vector{Int}, P::Vector{NTuple{3,Float64}})
        for a in 1:3
            np = tset(pt, a, pt[a] + ell[b, a])
            np[a] < Lax[a] - EPS || continue
            (np in pts) || push!(pts, np)
            for a2 in 1:3
                a2 == a && continue
                pp = tset(np, a2, projc(np, a2, pl, P))
                (pp in pts) || push!(pts, pp)
            end
        end
        nothing
    end
    epscore(pt::NTuple{3,Float64}, mode::Int) = mode == 1 ? pt[1] + pt[2] + pt[3] : (mode == 2 ? pt[3] * 1e7 + pt[2] * 1e3 + pt[1] : pt[1] * 1e7 + pt[2] * 1e3 + pt[3])
    function ep_pack(order::Vector{Int}, mode::Int)
        pl = Int[]; P = NTuple{3,Float64}[]
        pts = NTuple{3,Float64}[(0.0, 0.0, 0.0)]
        for b in order
            bq = 0; bs = Inf
            for q in eachindex(pts)
                sc = epscore(pts[q], mode)
                sc < bs || continue
                if fitsat(b, pts[q], pl, P)
                    bq = q; bs = sc
                end
            end
            bq == 0 && continue
            pt = pts[bq]
            splice!(pts, bq)
            push!(pl, b); push!(P, pt)
            addpts!(pts, pt, b, pl, P)
        end
        return pl, P
    end
    function pack_all(U::Vector{Int}, f::Int)
        isempty(U) && return (Int[], NTuple{3,Float64}[])
        sum(vol[i] for i in U) <= tvol * (1 + 1e-9) + 1e-6 || return nothing
        ords = Vector{Int}[sort(U, by = i -> (-vol[i], i)), sort(U, by = i -> (-max(ell[i, 1], ell[i, 2], ell[i, 3]), i)), sort(U, by = i -> (-rmin[i, f], -vol[i], i)), sort(U, by = i -> (-ell[i, 1] * ell[i, 2], i))]
        for o in ords, mode in 1:3
            pl, P = ep_pack(o, mode)
            length(pl) == length(U) && return (pl, P)
        end
        return nothing
    end
    function try_insert(B::Vector{Int}, P::Vector{NTuple{3,Float64}}, b::Int, f::Int)
        pts = NTuple{3,Float64}[(0.0, 0.0, 0.0)]
        for q in eachindex(B)
            addpts!(pts, P[q], B[q], B, P)
        end
        bq = 0; bs = Inf
        for q in eachindex(pts)
            sc = pts[q][1] + pts[q][2] + pts[q][3]
            if sc < bs && fitsat(b, pts[q], B, P)
                bq = q; bs = sc
            end
        end
        bq > 0 && return (vcat(B, [b]), vcat(P, [pts[bq]]))
        return pack_all(vcat(B, [b]), f)
    end
    function gen_columns(f::Int, G::Vector{Int}, effort::Int)
        cols = LoadT[]
        seen = Set{Vector{Int}}()
        function addc(order::Vector{Int}, mode::Int)
            pl, P = ep_pack(order, mode)
            key = sort(pl)
            if !(key in seen)
                push!(seen, key); push!(cols, (pl, P))
            end
            nothing
        end
        byvol = sort(G, by = i -> (-vol[i], i))
        addc(byvol, 1)
        addc(sort(G, by = i -> (-rmin[i, f], -vol[i], i)), 1)
        addc(sort(G, by = i -> (rmin[i, f], -vol[i], i)), 1)
        if effort >= 2
            addc(byvol, 2); addc(byvol, 3)
        end
        for s in G
            rest = [i for i in G if i != s]
            sort!(rest, by = i -> (abs(rmin[i, f] - rmin[s, f]), -vol[i], i))
            addc(vcat(s, rest), 1)
            if effort >= 2
                addc(vcat(s, rest), 2); addc(vcat(s, rest), 3)
                rest2 = sort([i for i in G if i != s], by = i -> (-vol[i], i))
                addc(vcat(s, rest2), 1)
            end
        end
        cols
    end
    function cover(f::Int, d::Int, G::Vector{Int}, cols, mode::Int)
        unc = Set{Int}(G)
        loads = LoadT[]
        while !isempty(unc)
            bsc = (Inf, Inf)
            bsub = Int[]; bP = NTuple{3,Float64}[]
            for (pl, P) in cols
                idx = [q for q in eachindex(pl) if pl[q] in unc]
                isempty(idx) && continue
                sub = pl[idx]
                cc = estc(f, d, sub)
                nsub = Float64(length(sub))
                sc = mode == 1 ? (cc / nsub, -nsub) : (-nsub, cc)
                if sc < bsc
                    bsc = sc; bsub = sub; bP = P[idx]
                end
            end
            if isempty(bsub)
                bsub = [minimum(unc)]; bP = [(0.0, 0.0, 0.0)]
            end
            push!(loads, (bsub, bP))
            for i in bsub
                pop!(unc, i)
            end
        end
        loads
    end
    function firstfit(f::Int, G::Vector{Int}, om::Int)
        rest = om == 1 ? sort(G, by = i -> (-vol[i], i)) : sort(G, by = i -> (-rmin[i, f], -vol[i], i))
        loads = LoadT[]
        while !isempty(rest)
            pl, P = ep_pack(rest, 1)
            if isempty(pl)
                pl = [rest[1]]; P = [(0.0, 0.0, 0.0)]
            end
            push!(loads, (pl, P))
            sp = Set(pl)
            rest = [i for i in rest if !(i in sp)]
        end
        loads
    end
    function merge_loads(f::Int, d::Int, loads0::Vector, countmode::Bool)
        loads = LoadT[l for l in loads0]
        changed = true
        while changed
            changed = false
            n = length(loads)
            for a in 1:n-1, b in a+1:n
                U = vcat(loads[a][1], loads[b][1])
                cm2 = estc(f, d, U); cs2 = estc(f, d, loads[a][1]) + estc(f, d, loads[b][1])
                (countmode || cm2 <= cs2 + 1e-9) || continue
                res = pack_all(U, f)
                res === nothing && continue
                loads[a] = res
                splice!(loads, b)
                changed = true
                break
            end
        end
        loads
    end
    gcache = Dict{Any,Any}()
    function group_opts(f::Int, d::Int, G::Vector{Int}, effort::Int)
        key = (effort, f, d, G)
        haskey(gcache, key) && return gcache[key]
        cols = gen_columns(f, G, effort)
        lists = Vector{LoadT}[]
        push!(lists, merge_loads(f, d, cover(f, d, G, cols, 1), false))
        push!(lists, merge_loads(f, d, cover(f, d, G, cols, 2), true))
        push!(lists, merge_loads(f, d, firstfit(f, G, 1), true))
        if effort >= 2
            push!(lists, merge_loads(f, d, firstfit(f, G, 2), true))
            push!(lists, merge_loads(f, d, cover(f, d, G, cols, 1), true))
        end
        opts = Tuple{Float64,Vector{LoadT}}[]
        for Lp in lists
            push!(opts, (sum(estc(f, d, l[1]) for l in Lp), Lp))
        end
        gcache[key] = opts
        opts
    end
    function match_trucks(f::Int, loads)
        ws = trucksOf[f]; nw = length(ws); nl = length(loads)
        emp = [tcost(ws[q], 0, Int[]) for q in 1:nw]
        Dm = [tcost(ws[q], loads[l][1], loads[l][2]) - emp[q] for l in 1:nl, q in 1:nw]
        ordl = sort(collect(1:nl), by = l -> (-(maximum(Dm[l, :]) - minimum(Dm[l, :])), l))
        asg = zeros(Int, nl); usd = falses(nw)
        for l in ordl
            bq = 0; bv = Inf
            for q in 1:nw
                if !usd[q] && Dm[l, q] < bv
                    bq = q; bv = Dm[l, q]
                end
            end
            asg[l] = bq; usd[bq] = true
        end
        imp = true
        while imp
            imp = false
            for l1 in 1:nl, l2 in l1+1:nl
                if Dm[l1, asg[l2]] + Dm[l2, asg[l1]] < Dm[l1, asg[l1]] + Dm[l2, asg[l2]] - 1e-9
                    tmp = asg[l1]; asg[l1] = asg[l2]; asg[l2] = tmp; imp = true
                end
            end
            for l in 1:nl, q in 1:nw
                if !usd[q] && Dm[l, q] < Dm[l, asg[l]] - 1e-9
                    usd[asg[l]] = false; asg[l] = q; usd[q] = true; imp = true
                end
            end
        end
        cost = sum(emp; init = 0.0) + sum([Dm[l, asg[l]] for l in 1:nl]; init = 0.0)
        res = [(ws[asg[l]], loads[l][2], loads[l][3]) for l in 1:nl]
        return (cost, res)
    end
    function solve_dock(f::Int, groups, effort::Int)
        ntr = length(trucksOf[f])
        ops = [group_opts(f, g[1], g[2], effort) for g in groups]
        dp = Dict{Int,Tuple{Float64,Vector{Int}}}(0 => (0.0, Int[]))
        for g in eachindex(ops)
            nd = Dict{Int,Tuple{Float64,Vector{Int}}}()
            for tk in sort(collect(keys(dp)))
                c0, ch = dp[tk]
                for oi in eachindex(ops[g])
                    oc, ol = ops[g][oi]
                    t2 = tk + length(ol)
                    t2 <= ntr || continue
                    c2 = c0 + oc
                    if !haskey(nd, t2) || c2 < nd[t2][1] - 1e-12
                        nd[t2] = (c2, vcat(ch, oi))
                    end
                end
            end
            isempty(nd) && return nothing
            dp = nd
        end
        sts = sort(collect(values(dp)), by = first)
        bres = nothing
        for (c0, ch) in sts[1:min(3, length(sts))]
            loads = Tuple{Int,Vector{Int},Vector{NTuple{3,Float64}}}[]
            for g in eachindex(ops)
                for l in ops[g][ch[g]][2]
                    push!(loads, (groups[g][1], l[1], l[2]))
                end
            end
            r = match_trucks(f, loads)
            if bres === nothing || r[1] < bres[1]
                bres = r
            end
        end
        bres
    end
    function solve_assign(sd::Vector{Int}, effort::Int)
        total = 0.0
        for k in 1:nK
            total += cof[k, sd[k]]
        end
        boxTruck = zeros(Int, nB); pos = zeros(nB, 3)
        for f in 1:nF
            groups = Tuple{Int,Vector{Int}}[]
            for d in 1:nD
                G = [i for i in 1:nB if sd[shipOf[i]] == f && destOf[i] == d]
                isempty(G) || push!(groups, (d, G))
            end
            if isempty(groups)
                for w in trucksOf[f]
                    total += tcost(w, 0, Int[])
                end
                continue
            end
            r = solve_dock(f, groups, effort)
            r === nothing && return nothing
            total += r[1]
            for (w, bx, P) in r[2]
                for q in eachindex(bx)
                    boxTruck[bx[q]] = w
                    for a in 1:3
                        pos[bx[q], a] = P[q][a]
                    end
                end
            end
        end
        any(boxTruck .== 0) && return nothing
        return (total, copy(sd), boxTruck, pos)
    end
    function est_assign(sd::Vector{Int})
        c = 0.0
        for k in 1:nK
            c += sd[k] > 0 ? cof[k, sd[k]] : cofmin[k]
        end
        vfd = zeros(nF, nD); lt = zeros(Int, nF, nD); lv = fill(-Inf, nF, nD)
        for i in 1:nB
            f = sd[shipOf[i]]
            f == 0 && continue
            d = destOf[i]
            vfd[f, d] += vol[i]
            if rmin[i, f] > lv[f, d]
                lv[f, d] = rmin[i, f]; lt[f, d] = i
            end
        end
        for f in 1:nF
            nt = 0
            for d in 1:nD
                lt[f, d] == 0 && continue
                lb = tvol > 0 ? max(1, ceil(Int, vfd[f, d] / tvol - 1e-9)) : 1
                ne = tvol > 0 ? max(1, ceil(Int, vfd[f, d] / (0.8 * tvol) - 1e-9)) : 1
                nt += lb
                c += single[lt[f, d], f] + (ne - 1) * cfdmin[f, d]
            end
            nt > length(trucksOf[f]) && return Inf
        end
        c
    end
    function gen_candidates(maxc::Int, dl::Float64)
        sd0 = zeros(Int, nK)
        for k in 1:nK
            isempty(boxesOf[k]) && (sd0[k] = argmin(cof[k, :]))
        end
        S = [k for k in 1:nK if !isempty(boxesOf[k])]
        svol = [sum([vol[i] for i in boxesOf[k]]; init = 0.0) for k in 1:nK]
        sort!(S, by = k -> (-svol[k], k))
        nS = length(S)
        out = Tuple{Float64,Vector{Int}}[]
        if Float64(nF)^nS <= 6000
            idx = ones(Int, nS)
            while true
                sd = copy(sd0)
                for q in 1:nS
                    sd[S[q]] = idx[q]
                end
                ev = est_assign(sd)
                isfinite(ev) && push!(out, (ev, sd))
                q = 1
                while q <= nS
                    idx[q] += 1
                    idx[q] <= nF && break
                    idx[q] = 1; q += 1
                end
                q > nS && break
            end
        else
            beam = [copy(sd0)]
            BW = 150
            for k in S
                nb = Tuple{Float64,Vector{Int}}[]
                for sd in beam, f in 1:nF
                    s2 = copy(sd); s2[k] = f
                    ev = est_assign(s2)
                    isfinite(ev) && push!(nb, (ev, s2))
                end
                isempty(nb) && break
                sort!(nb, by = first)
                beam = [y[2] for y in nb[1:min(BW, length(nb))]]
                time() > dl && (BW = max(10, div(BW, 2)))
            end
            for sd in beam
                all(sd[k] > 0 for k in S) || continue
                push!(out, (est_assign(sd), sd))
            end
        end
        sort!(out, by = first)
        res = [y[2] for y in out[1:min(maxc, length(out))]]
        g = copy(sd0)
        for k in S
            g[k] = argmin(cof[k, :])
        end
        (g in res) || push!(res, g)
        res
    end
    function build_vals(sd::Vector{Int}, boxTruck::Vector{Int}, pos::Matrix{Float64})
        val = zeros(nv)
        for t in 1:nv
            if kind[t] == 0
                val[t] = isfinite(vlb[t]) ? vlb[t] : (isfinite(vub[t]) ? min(0.0, vub[t]) : 0.0)
            end
        end
        for k in 1:nK, f in 1:nF
            idD[k, f] > 0 && (val[idD[k, f]] = sd[k] == f ? 1.0 : 0.0)
        end
        mw = zeros(nW); tdst = zeros(Int, nW)
        for i in 1:nB
            w = boxTruck[i]
            idP[i, w] > 0 && (val[idP[i, w]] = 1.0)
            tdst[w] = destOf[i]
            mw[w] = max(mw[w], ready[i, w])
            for a in 1:3
                idX[i, a] > 0 && (val[idX[i, a]] = pos[i, a])
            end
        end
        for w in 1:nW
            idM[w] > 0 && (val[idM[w]] = mw[w])
            for d in 1:nD
                vv = tdst[w] == d ? 1.0 : 0.0
                idV[w, d] > 0 && (val[idV[w, d]] = vv)
                idE[w, d] > 0 && (val[idE[w, d]] = emaxf(w, d, mw[w], vv))
            end
        end
        for i in 1:nB, j in i+1:nB
            boxTruck[i] == boxTruck[j] || continue
            for a in 1:3
                if pos[i, a] + ell[i, a] <= pos[j, a] + EPS
                    idRB[i, j, a] > 0 && (val[idRB[i, j, a]] = 1.0)
                    break
                elseif pos[j, a] + ell[j, a] <= pos[i, a] + EPS
                    idRA[i, j, a] > 0 && (val[idRA[i, j, a]] = 1.0)
                    break
                end
            end
        end
        val
    end
    function objval(val::Vector{Float64})
        z = objconst
        for t in 1:nv
            z += cobj[t] * val[t]
        end
        z
    end
    function checkv(val::Vector{Float64})
        for t in 1:nv
            y = val[t]
            (y >= vlb[t] - 1e-9 && y <= vub[t] + 1e-9) || return false
            (vbin[t] && !(y == 0.0 || y == 1.0)) && return false
        end
        for r in eachindex(rV)
            s = 0.0
            vs = rV[r]; cs = rC[r]
            for q in eachindex(vs)
                s += cs[q] * val[vs[q]]
            end
            if rS[r] == 0
                abs(s - rR[r]) <= 1e-6 || return false
            elseif rS[r] == 1
                s <= rR[r] + 1e-6 || return false
            else
                s >= rR[r] - 1e-6 || return false
            end
        end
        true
    end
    function scost(sd::Vector{Int}, bt::Vector{Int})
        c = 0.0
        for k in 1:nK
            c += cof[k, sd[k]]
        end
        lbx = [Int[] for w in 1:nW]; tdx = zeros(Int, nW)
        for i in 1:nB
            push!(lbx[bt[i]], i); tdx[bt[i]] = destOf[i]
        end
        for w in 1:nW
            c += tcost(w, tdx[w], lbx[w])
        end
        c
    end
    function mkout(val::Vector{Float64}, diag::Dict{String,Any})
        vars = Dict{String,Float64}()
        for t in 1:nv
            vars[vnames[t]] = val[t]
        end
        for nmv in lr.original.variable_names
            haskey(vars, nmv) || (vars[nmv] = 0.0)
        end
        Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
    end
    function assign_ls(sol, dl::Float64)
        cur = sol
        S = [k for k in 1:nK if !isempty(boxesOf[k])]
        improved = true
        while improved && time() < dl
            improved = false
            sd = cur[2]
            neigh = Vector{Int}[]
            for k in S, f in 1:nF
                f == sd[k] && continue
                s2 = copy(sd); s2[k] = f; push!(neigh, s2)
            end
            for x1 in eachindex(S), x2 in x1+1:length(S)
                k1 = S[x1]; k2 = S[x2]
                sd[k1] == sd[k2] && continue
                s2 = copy(sd); s2[k1] = sd[k2]; s2[k2] = sd[k1]; push!(neigh, s2)
            end
            evs = [est_assign(s2) for s2 in neigh]
            for q in sortperm(evs)
                isfinite(evs[q]) || break
                time() > dl && break
                r = solve_assign(neigh[q], 2)
                r === nothing && continue
                if r[1] < cur[1] - 1e-7
                    cur = r; improved = true
                    break
                end
            end
        end
        cur
    end
    function box_ls(sol, dl::Float64)
        sd = sol[2]; bt = copy(sol[3]); pos = copy(sol[4])
        LB = [Int[] for w in 1:nW]; LP = [NTuple{3,Float64}[] for w in 1:nW]; TD = zeros(Int, nW)
        for i in 1:nB
            w = bt[i]
            push!(LB[w], i); push!(LP[w], (pos[i, 1], pos[i, 2], pos[i, 3])); TD[w] = destOf[i]
        end
        TC = [tcost(w, TD[w], LB[w]) for w in 1:nW]
        improved = true
        while improved && time() < dl
            improved = false
            for f in 1:nF
                ws = trucksOf[f]
                for x1 in eachindex(ws), x2 in x1+1:length(ws)
                    w1 = ws[x1]; w2 = ws[x2]
                    n1 = tcost(w1, TD[w2], LB[w2]); n2 = tcost(w2, TD[w1], LB[w1])
                    if n1 + n2 < TC[w1] + TC[w2] - 1e-7
                        tb = LB[w1]; LB[w1] = LB[w2]; LB[w2] = tb
                        tq = LP[w1]; LP[w1] = LP[w2]; LP[w2] = tq
                        td2 = TD[w1]; TD[w1] = TD[w2]; TD[w2] = td2
                        TC[w1] = n1; TC[w2] = n2; improved = true
                    end
                end
                for w1 in ws
                    time() > dl && break
                    isempty(LB[w1]) && continue
                    d = TD[w1]
                    others = [w for w in ws if w != w1 && TD[w] == d && !isempty(LB[w])]
                    isempty(others) && continue
                    tB = Dict(w => copy(LB[w]) for w in others); tP = Dict(w => copy(LP[w]) for w in others)
                    ok = true
                    for b in sort(LB[w1], by = i -> (-vol[i], i))
                        bw = 0; bdc = Inf; bins = nothing
                        for w in others
                            dc = tcost(w, d, vcat(tB[w], [b])) - tcost(w, d, tB[w])
                            dc < bdc || continue
                            ins = try_insert(tB[w], tP[w], b, f)
                            ins === nothing && continue
                            bw = w; bdc = dc; bins = ins
                        end
                        if bw == 0
                            ok = false; break
                        end
                        tB[bw] = bins[1]; tP[bw] = bins[2]
                    end
                    ok || continue
                    newc = tcost(w1, 0, Int[]) + sum(tcost(w, d, tB[w]) for w in others)
                    oldc = TC[w1] + sum(TC[w] for w in others)
                    if newc < oldc - 1e-7
                        for w in others
                            LB[w] = tB[w]; LP[w] = tP[w]; TC[w] = tcost(w, d, tB[w])
                        end
                        LB[w1] = Int[]; LP[w1] = NTuple{3,Float64}[]; TD[w1] = 0; TC[w1] = tcost(w1, 0, Int[])
                        improved = true
                    end
                end
                for w1 in ws
                    time() > dl && break
                    isempty(LB[w1]) && continue
                    d = TD[w1]; moved = false
                    for qb in eachindex(LB[w1])
                        b = LB[w1][qb]
                        r1 = [LB[w1][q] for q in eachindex(LB[w1]) if q != qb]
                        nc1 = tcost(w1, isempty(r1) ? 0 : d, r1)
                        for w2 in ws
                            w2 == w1 && continue
                            (isempty(LB[w2]) || TD[w2] == d) || continue
                            nc2 = tcost(w2, d, vcat(LB[w2], [b]))
                            nc1 + nc2 < TC[w1] + TC[w2] - 1e-7 || continue
                            ins = try_insert(LB[w2], LP[w2], b, f)
                            ins === nothing && continue
                            LP[w1] = [LP[w1][q] for q in eachindex(LB[w1]) if q != qb]
                            LB[w1] = r1
                            isempty(r1) && (TD[w1] = 0)
                            LB[w2] = ins[1]; LP[w2] = ins[2]; TD[w2] = d
                            TC[w1] = nc1; TC[w2] = nc2
                            moved = true; improved = true
                            break
                        end
                        moved && break
                    end
                end
                for w1 in ws, w2 in ws
                    time() > dl && break
                    (w1 < w2 && !isempty(LB[w1]) && !isempty(LB[w2]) && TD[w1] == TD[w2]) || continue
                    d = TD[w1]
                    for q1 in eachindex(LB[w1]), q2 in eachindex(LB[w2])
                        b1 = LB[w1][q1]; b2 = LB[w2][q2]
                        r1 = [LB[w1][q] for q in eachindex(LB[w1]) if q != q1]
                        r2 = [LB[w2][q] for q in eachindex(LB[w2]) if q != q2]
                        n1 = tcost(w1, d, vcat(r1, [b2])); n2 = tcost(w2, d, vcat(r2, [b1]))
                        n1 + n2 < TC[w1] + TC[w2] - 1e-7 || continue
                        p1 = [LP[w1][q] for q in eachindex(LB[w1]) if q != q1]
                        p2 = [LP[w2][q] for q in eachindex(LB[w2]) if q != q2]
                        i1 = try_insert(r1, p1, b2, f)
                        i1 === nothing && continue
                        i2 = try_insert(r2, p2, b1, f)
                        i2 === nothing && continue
                        LB[w1] = i1[1]; LP[w1] = i1[2]; LB[w2] = i2[1]; LP[w2] = i2[2]
                        TC[w1] = n1; TC[w2] = n2; improved = true
                        break
                    end
                end
            end
        end
        for w in 1:nW
            for q in eachindex(LB[w])
                i = LB[w][q]; bt[i] = w
                for a in 1:3
                    pos[i, a] = LP[w][q][a]
                end
            end
        end
        (scost(sd, bt), sd, bt, pos)
    end
    let
        dl = t0 + 0.85 * budget - 0.3
        fsol = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution)
        noimp = Dict{String,Any}("method" => "agent_generated", "variables" => fsol, "diagnostics" => Dict{String,Any}("improved" => false))
        bval = [get(fsol, vnames[t], 0.0) for t in 1:nv]
        baseObj = objval(bval)
        sd0 = zeros(Int, nK)
        for k in 1:nK
            bf = 0; bvv = -1.0
            for f in 1:nF
                if idD[k, f] > 0 && bval[idD[k, f]] > bvv
                    bvv = bval[idD[k, f]]; bf = f
                end
            end
            sd0[k] = max(bf, 1)
        end
        bt0 = zeros(Int, nB)
        for i in 1:nB, w in 1:nW
            (idP[i, w] > 0 && bval[idP[i, w]] > 0.5) && (bt0[i] = w)
        end
        pos0 = [idX[i, a] > 0 ? bval[idX[i, a]] : 0.0 for i in 1:nB, a in 1:3]
        best = nothing
        if all(bt0 .> 0)
            best = (scost(sd0, bt0), sd0, bt0, pos0)
        end
        ph1 = t0 + 0.35 * budget
        cands = gen_candidates(500, t0 + 0.1 * budget)
        for sd in cands
            time() > ph1 && break
            r = solve_assign(sd, 2)
            r === nothing && continue
            if best === nothing || r[1] < best[1] - 1e-9
                best = r
            end
        end
        best === nothing && return noimp
        time() < dl && (best = assign_ls(best, t0 + 0.6 * budget))
        time() < dl && (best = box_ls(best, dl))
        val = build_vals(best[2], best[3], best[4])
        if checkv(val)
            ov = objval(val)
            if ov < baseObj - 1e-7
                return mkout(val, Dict{String,Any}("improved" => true, "obj" => ov, "base" => baseObj))
            end
        end
        return noimp
    end
end