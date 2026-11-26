function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t0 + 0.35 * budget
    model = lr.original.model
    allv = all_variables(model)
    nv = length(allv)
    vidx = Dict{VariableRef,Int}()
    for q in 1:nv
        vidx[allv[q]] = q
    end
    vnm = String[name(allv[q]) for q in 1:nv]
    vkind = zeros(Int, nv)
    vi1 = zeros(Int, nv)
    vi2 = zeros(Int, nv)
    for q in 1:nv
        s = vnm[q]
        br = findfirst(isequal('['), s)
        br === nothing && continue
        pre = s[1:br-1]
        ints = Int[parse(Int, mm.match) for mm in eachmatch(r"\d+", s[br:end])]
        kd = 0
        if pre == "Delta"
            kd = 1
        elseif pre == "p"
            kd = 2
        elseif pre == "v"
            kd = 3
        elseif pre == "m"
            kd = 4
        elseif pre == "e"
            kd = 5
        elseif pre == "x"
            kd = 6
        elseif pre == "r_after" || pre == "r_before"
            kd = 7
        end
        need = kd == 4 ? 1 : (kd == 7 ? 3 : 2)
        if kd > 0 && length(ints) == need
            vkind[q] = kd
            vi1[q] = ints[1]
            if need >= 2
                vi2[q] = ints[2]
            end
        end
    end
    nK = 0; nF = 0; nB = 0; nW = 0; nD = 0
    for q in 1:nv
        kd = vkind[q]
        if kd == 1
            nK = max(nK, vi1[q]); nF = max(nF, vi2[q])
        elseif kd == 2
            nB = max(nB, vi1[q]); nW = max(nW, vi2[q])
        elseif kd == 3 || kd == 5
            nW = max(nW, vi1[q]); nD = max(nD, vi2[q])
        elseif kd == 4
            nW = max(nW, vi1[q])
        elseif kd == 6
            nB = max(nB, vi1[q])
        end
    end
    varDelta = zeros(Int, nK, nF); varP = zeros(Int, nB, nW); varV = zeros(Int, nW, nD)
    varM = zeros(Int, nW); varE = zeros(Int, nW, nD); varX = zeros(Int, nB, 3)
    for q in 1:nv
        kd = vkind[q]
        if kd == 1
            varDelta[vi1[q], vi2[q]] = q
        elseif kd == 2
            varP[vi1[q], vi2[q]] = q
        elseif kd == 3
            varV[vi1[q], vi2[q]] = q
        elseif kd == 4
            varM[vi1[q]] = q
        elseif kd == 5
            varE[vi1[q], vi2[q]] = q
        elseif kd == 6 && 1 <= vi2[q] <= 3
            varX[vi1[q], vi2[q]] = q
        end
    end
    lbv = fill(-Inf, nv); ubv = fill(Inf, nv); isint = falses(nv)
    for q in 1:nv
        vr = allv[q]
        if is_fixed(vr)
            lbv[q] = fix_value(vr); ubv[q] = fix_value(vr)
        else
            has_lower_bound(vr) && (lbv[q] = lower_bound(vr))
            has_upper_bound(vr) && (ubv[q] = upper_bound(vr))
        end
        if is_binary(vr)
            isint[q] = true; lbv[q] = max(lbv[q], 0.0); ubv[q] = min(ubv[q], 1.0)
        elseif is_integer(vr)
            isint[q] = true
        end
    end
    dflt = zeros(nv)
    for q in 1:nv
        z = clamp(0.0, lbv[q], ubv[q])
        if isint[q]
            z = clamp(round(z), ceil(lbv[q] - 1e-9), floor(ubv[q] + 1e-9))
        end
        dflt[q] = z
    end
    objf = objective_function(model)
    objconst = Float64(objf.constant)
    objq = Int[]; objc = Float64[]
    cof = zeros(nK, nF); cvd = zeros(nW, nD); ce = zeros(nW, nD)
    for (vr, c) in objf.terms
        q = vidx[vr]
        push!(objq, q); push!(objc, Float64(c))
        kd = vkind[q]
        if kd == 1
            cof[vi1[q], vi2[q]] += c
        elseif kd == 3
            cvd[vi1[q], vi2[q]] += c
        elseif kd == 5
            ce[vi1[q], vi2[q]] += c
        end
    end
    osgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    rV = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rS = Int[]; rR = Float64[]
    for (Ft, St) in list_of_constraint_types(model)
        isaff = Ft <: GenericAffExpr
        isvar = Ft == VariableRef
        (isaff || isvar) || continue
        (St <: MOI.LessThan || St <: MOI.GreaterThan || St <: MOI.EqualTo) || continue
        for cr in all_constraints(model, Ft, St)
            co = constraint_object(cr)
            st = co.set
            sn = 0; rh = 0.0
            if st isa MOI.LessThan
                sn = -1; rh = Float64(st.upper)
            elseif st isa MOI.GreaterThan
                sn = 1; rh = Float64(st.lower)
            elseif st isa MOI.EqualTo
                sn = 0; rh = Float64(st.value)
            else
                continue
            end
            vs = Int[]; cs = Float64[]
            if isaff
                rh -= Float64(co.func.constant)
                for (vr, c) in co.func.terms
                    push!(vs, vidx[vr]); push!(cs, Float64(c))
                end
            else
                push!(vs, vidx[co.func]); push!(cs, 1.0)
            end
            push!(rV, vs); push!(rC, cs); push!(rS, sn); push!(rR, rh)
        end
    end
    shipOf = zeros(Int, nB); destOf = zeros(Int, nB); dockOf = zeros(Int, nW)
    ready1 = zeros(nB, nW); ready0 = zeros(nW)
    has7 = falses(nW, nD); c7am = zeros(nW, nD); c7av = zeros(nW, nD); c7ae = ones(nW, nD); c7r = zeros(nW, nD)
    Lax = fill(Inf, 3); ellM = zeros(nB, 3); ellK = falses(nB, 3); capX = fill(Inf, nB, 3)
    recR = Int[]; recP = Int[]; recQ = Int[]; recA = Int[]; recL = Float64[]; recH = Float64[]
    cnt = zeros(Int, 7)
    for r in eachindex(rV)
        vs = rV[r]; cs = rC[r]; sn = rS[r]; rh = rR[r]; nt = length(vs)
        fill!(cnt, 0)
        for q in vs
            kd = vkind[q]
            kd > 0 && (cnt[kd] += 1)
        end
        if cnt[5] == 1 && cnt[4] == 1 && cnt[3] <= 1 && nt == 2 + cnt[3] && sn != 0
            sg = sn == -1 ? -1.0 : 1.0
            am = 0.0; av = 0.0; ae = 0.0; w = 0; d = 0
            for t in 1:nt
                q = vs[t]; kd = vkind[q]
                if kd == 5
                    ae = sg * cs[t]; w = vi1[q]; d = vi2[q]
                elseif kd == 4
                    am = sg * cs[t]
                elseif kd == 3
                    av = sg * cs[t]
                end
            end
            if ae > 0 && w > 0 && d > 0
                has7[w, d] = true; c7am[w, d] = am; c7av[w, d] = av; c7ae[w, d] = ae; c7r[w, d] = sg * rh
            end
        elseif cnt[4] == 1 && cnt[2] == 1 && nt == 2 && sn != 0
            sg = sn == -1 ? -1.0 : 1.0
            am = 0.0; ap = 0.0; i = 0; w = 0
            for t in 1:nt
                q = vs[t]
                if vkind[q] == 4
                    am = sg * cs[t]
                else
                    ap = sg * cs[t]; i = vi1[q]; w = vi2[q]
                end
            end
            if am > 0 && i > 0 && w > 0
                ready1[i, w] = max(ready1[i, w], (sg * rh - ap) / am)
                ready0[w] = max(ready0[w], sg * rh / am)
            end
        elseif cnt[1] == 1 && cnt[2] >= 1 && nt == 1 + cnt[2] && sn == 0
            k = 0; f = 0
            for q in vs
                if vkind[q] == 1
                    k = vi1[q]; f = vi2[q]
                end
            end
            for q in vs
                if vkind[q] == 2
                    shipOf[vi1[q]] = k; dockOf[vi2[q]] = f
                end
            end
        elseif cnt[3] == 1 && cnt[2] == 1 && nt == 2
            i = 0; d = 0
            for q in vs
                if vkind[q] == 2
                    i = vi1[q]
                elseif vkind[q] == 3
                    d = vi2[q]
                end
            end
            i > 0 && (destOf[i] = d)
        elseif cnt[6] == 2 && cnt[7] == 1 && nt == 3 && sn != 0
            sg = sn == 1 ? -1.0 : 1.0
            px = 0; qx = 0; a = 0; cp = 0.0; crr = 0.0; rq = 0
            for t in 1:nt
                q = vs[t]; c = sg * cs[t]
                if vkind[q] == 6
                    if c > 0
                        px = vi1[q]; a = vi2[q]; cp = c
                    else
                        qx = vi1[q]
                    end
                else
                    crr = c; rq = q
                end
            end
            if px > 0 && qx > 0 && cp > 0 && 1 <= a <= 3 && crr > 0
                Lr = crr / cp; hh = sg * rh / cp
                push!(recR, rq); push!(recP, px); push!(recQ, qx); push!(recA, a); push!(recL, Lr); push!(recH, hh)
                Lax[a] = isinf(Lax[a]) ? Lr : min(Lax[a], Lr)
                ellM[px, a] = max(ellM[px, a], Lr - hh); ellK[px, a] = true
            end
        elseif cnt[6] == 1 && nt == 1 && sn == -1 && cs[1] > 0
            q = vs[1]
            if 1 <= vi2[q] <= 3
                capX[vi1[q], vi2[q]] = min(capX[vi1[q], vi2[q]], rh / cs[1])
            end
        end
    end
    for i in 1:nB, a in 1:3
        if !ellK[i, a] && isfinite(Lax[a]) && isfinite(capX[i, a])
            ellM[i, a] = max(0.0, Lax[a] - capX[i, a])
        end
    end
    vol = Float64[ellM[i, 1] * ellM[i, 2] * ellM[i, 3] for i in 1:nB]
    totL = Lax[1] * Lax[2] * Lax[3]
    mlow = Float64[varM[w] > 0 ? lbv[varM[w]] : 0.0 for w in 1:nW]
    elow = zeros(nW, nD)
    for w in 1:nW, d in 1:nD
        q = varE[w, d]
        elow[w, d] = (q > 0 && isfinite(lbv[q])) ? lbv[q] : 0.0
    end
    dockT = [Int[] for _ in 1:nF]
    for w in 1:nW
        dockOf[w] > 0 && push!(dockT[dockOf[w]], w)
    end
    boxesOf = [Int[] for _ in 1:nK]
    for i in 1:nB
        shipOf[i] > 0 && push!(boxesOf[shipOf[i]], i)
    end
    EPS = 1e-9
    axk = Float64[isfinite(Lax[a]) ? Lax[a] : 1e300 for a in 1:3]
    axo = sortperm(axk, rev = true)
    PERMS = [(axo[1], axo[2], axo[3]), (axo[1], axo[3], axo[2]), (axo[2], axo[1], axo[3]), (axo[2], axo[3], axo[1]), (axo[3], axo[1], axo[2]), (axo[3], axo[2], axo[1])]
    function okpos(i::Int, x1::Float64, x2::Float64, x3::Float64)
        return x1 + ellM[i, 1] <= Lax[1] + EPS && x2 + ellM[i, 2] <= Lax[2] + EPS && x3 + ellM[i, 3] <= Lax[3] + EPS &&
               x1 <= capX[i, 1] + EPS && x2 <= capX[i, 2] + EPS && x3 <= capX[i, 3] + EPS
    end
    function overl(i::Int, a1::Float64, a2::Float64, a3::Float64, j::Int, b1::Float64, b2::Float64, b3::Float64)
        return !(a1 + ellM[i, 1] <= b1 + EPS || b1 + ellM[j, 1] <= a1 + EPS ||
                 a2 + ellM[i, 2] <= b2 + EPS || b2 + ellM[j, 2] <= a2 + EPS ||
                 a3 + ellM[i, 3] <= b3 + EPS || b3 + ellM[j, 3] <= a3 + EPS)
    end
    function validpack(bx::Vector{Int}, P::Matrix{Float64})
        for t in eachindex(bx)
            okpos(bx[t], P[t, 1], P[t, 2], P[t, 3]) || return false
            for u in 1:t-1
                overl(bx[t], P[t, 1], P[t, 2], P[t, 3], bx[u], P[u, 1], P[u, 2], P[u, 3]) && return false
            end
        end
        return true
    end
    function shelfpack(bx::Vector{Int}, a1::Int, a2::Int, a3::Int)
        n = length(bx)
        ord = sort(collect(1:n), by = t -> (-ellM[bx[t], a3], -ellM[bx[t], a2], -ellM[bx[t], a1], bx[t]))
        P = zeros(n, 3)
        L1 = Lax[a1]; L2 = Lax[a2]; L3 = Lax[a3]
        z0 = 0.0; lh = 0.0; y0 = 0.0; sd = 0.0; xc = 0.0
        firstb = true
        for t in ord
            i = bx[t]
            l1 = ellM[i, a1]; l2 = ellM[i, a2]; l3 = ellM[i, a3]
            if l1 > L1 + EPS || l2 > L2 + EPS || l3 > L3 + EPS
                return nothing
            end
            if firstb
                firstb = false
                lh = l3; sd = l2; xc = l1
                P[t, a1] = 0.0; P[t, a2] = 0.0; P[t, a3] = 0.0
            elseif xc + l1 <= L1 + EPS && y0 + l2 <= L2 + EPS && l3 <= lh + EPS
                P[t, a1] = xc; P[t, a2] = y0; P[t, a3] = z0
                xc += l1; sd = max(sd, l2)
            elseif y0 + sd + l2 <= L2 + EPS && l3 <= lh + EPS
                y0 += sd; sd = l2; xc = l1
                P[t, a1] = 0.0; P[t, a2] = y0; P[t, a3] = z0
            elseif z0 + lh + l3 <= L3 + EPS
                z0 += lh; lh = l3; y0 = 0.0; sd = l2; xc = l1
                P[t, a1] = 0.0; P[t, a2] = 0.0; P[t, a3] = z0
            else
                return nothing
            end
        end
        return validpack(bx, P) ? P : nothing
    end
    function eppack(bx::Vector{Int}, o1::Int, o2::Int, o3::Int, bymax::Bool)
        n = length(bx)
        ord = bymax ? sort(collect(1:n), by = t -> (-max(ellM[bx[t], 1], ellM[bx[t], 2], ellM[bx[t], 3]), -vol[bx[t]], bx[t])) : sort(collect(1:n), by = t -> (-vol[bx[t]], bx[t]))
        pts = Tuple{Float64,Float64,Float64}[(0.0, 0.0, 0.0)]
        P = zeros(n, 3)
        placed = Int[]
        for t in ord
            i = bx[t]
            bestp = 0
            bk = (Inf, Inf, Inf)
            for pidx in eachindex(pts)
                pt = pts[pidx]
                okpos(i, pt[1], pt[2], pt[3]) || continue
                key = (pt[o1], pt[o2], pt[o3])
                key < bk || continue
                bad = false
                for u in placed
                    if overl(i, pt[1], pt[2], pt[3], bx[u], P[u, 1], P[u, 2], P[u, 3])
                        bad = true
                        break
                    end
                end
                bad && continue
                bestp = pidx
                bk = key
            end
            bestp == 0 && return nothing
            pt = pts[bestp]
            P[t, 1] = pt[1]; P[t, 2] = pt[2]; P[t, 3] = pt[3]
            push!(placed, t)
            deleteat!(pts, bestp)
            push!(pts, (pt[1] + ellM[i, 1], pt[2], pt[3]))
            push!(pts, (pt[1], pt[2] + ellM[i, 2], pt[3]))
            push!(pts, (pt[1], pt[2], pt[3] + ellM[i, 3]))
        end
        return validpack(bx, P) ? P : nothing
    end
    pcache = Dict{Vector{Int},Union{Nothing,Matrix{Float64}}}()
    function packs(bx0::Vector{Int})
        bx = sort(bx0)
        if haskey(pcache, bx)
            return pcache[bx]
        end
        res = nothing
        if isempty(bx)
            res = zeros(0, 3)
        else
            sv = 0.0
            for i in bx
                sv += vol[i]
            end
            if sv <= totL * (1.0 + 1e-12) + 1e-9
                for pr in PERMS
                    res = shelfpack(bx, pr[1], pr[2], pr[3])
                    res === nothing || break
                end
                if res === nothing
                    for md in 1:4
                        if md == 1
                            res = eppack(bx, 3, 2, 1, false)
                        elseif md == 2
                            res = eppack(bx, 1, 2, 3, false)
                        elseif md == 3
                            res = eppack(bx, 2, 3, 1, false)
                        else
                            res = eppack(bx, 3, 2, 1, true)
                        end
                        res === nothing || break
                    end
                end
            end
        end
        if length(pcache) > 200000
            empty!(pcache)
        end
        pcache[bx] = res
        return res
    end
    function mval(w::Int, bx::Vector{Int})
        mv = max(mlow[w], ready0[w])
        for i in bx
            mv = max(mv, ready1[i, w])
        end
        return mv
    end
    function ecalc(w::Int, d::Int, mv::Float64, vv::Float64)
        lo = elow[w, d]
        if has7[w, d]
            return max(lo, (c7r[w, d] - c7am[w, d] * mv - c7av[w, d] * vv) / c7ae[w, d])
        end
        return lo
    end
    function tcost(w::Int, d::Int, bx::Vector{Int})
        mv = mval(w, bx)
        cc = d > 0 ? cvd[w, d] : 0.0
        for dd in 1:nD
            cc += ce[w, dd] * ecalc(w, dd, mv, dd == d ? 1.0 : 0.0)
        end
        return cc
    end
    ecost0 = Float64[tcost(w, 0, Int[]) for w in 1:nW]
    function crep(f::Int, d::Int, bx::Vector{Int})
        bst = Inf
        for w in dockT[f]
            bst = min(bst, tcost(w, d, bx) - ecost0[w])
        end
        return bst
    end
    function dockassign(f::Int, cdv::Vector{Int}, cbv::Vector{Vector{Int}})
        T = dockT[f]
        nT = length(T)
        nc = length(cdv)
        base = 0.0
        for w in T
            base += ecost0[w]
        end
        nc > nT && return (Inf, Int[])
        nc == 0 && return (base, Int[])
        C = zeros(nc, nT)
        for c in 1:nc, t in 1:nT
            C[c, t] = tcost(T[t], cdv[c], cbv[c]) - ecost0[T[t]]
        end
        if nT <= 10
            NM = 1 << nT
            dp = fill(Inf, NM)
            par = zeros(Int, NM)
            dp[1] = 0.0
            bestv = Inf
            bestm = -1
            for mask in 0:NM-1
                v0 = dp[mask + 1]
                isfinite(v0) || continue
                c = count_ones(mask)
                if c == nc
                    if v0 < bestv - 1e-12
                        bestv = v0
                        bestm = mask
                    end
                    continue
                end
                for t in 1:nT
                    ((mask >> (t - 1)) & 1) == 1 && continue
                    nm2 = mask | (1 << (t - 1))
                    val = v0 + C[c + 1, t]
                    if val < dp[nm2 + 1] - 1e-12
                        dp[nm2 + 1] = val
                        par[nm2 + 1] = t
                    end
                end
            end
            asg = zeros(Int, nc)
            mk = bestm
            for c in nc:-1:1
                t = par[mk + 1]
                asg[c] = T[t]
                mk = mk & ~(1 << (t - 1))
            end
            return (base + bestv, asg)
        end
        owner = zeros(Int, nT)
        at = zeros(Int, nc)
        for c in 1:nc
            bt = 0; bv = Inf
            for t in 1:nT
                owner[t] == 0 || continue
                if C[c, t] < bv
                    bv = C[c, t]; bt = t
                end
            end
            at[c] = bt; owner[bt] = c
        end
        improved = true
        it = 0
        while improved && it < 50
            improved = false
            it += 1
            for c in 1:nc, t in 1:nT
                t == at[c] && continue
                c2 = owner[t]
                if c2 == 0
                    dl = C[c, t] - C[c, at[c]]
                    if dl < -1e-9
                        owner[at[c]] = 0; owner[t] = c; at[c] = t; improved = true
                    end
                else
                    dl = C[c, t] + C[c2, at[c]] - C[c, at[c]] - C[c2, t]
                    if dl < -1e-9
                        t1 = at[c]; at[c] = t; at[c2] = t1; owner[t] = c; owner[t1] = c2; improved = true
                    end
                end
            end
        end
        tot = base
        for c in 1:nc
            tot += C[c, at[c]]
        end
        return (tot, Int[T[at[c]] for c in 1:nc])
    end
    function totalcost(dk::Vector{Int}, cdv::Vector{Vector{Int}}, cbv::Vector{Vector{Vector{Int}}})
        cc = objconst
        for k in 1:nK
            cc += cof[k, dk[k]]
        end
        for f in 1:nF
            cc += dockassign(f, cdv[f], cbv[f])[1]
        end
        for w in 1:nW
            dockOf[w] == 0 && (cc += ecost0[w])
        end
        return cc
    end
    function writepos!(pz::Matrix{Float64}, bx::Vector{Int})
        P = packs(bx)
        P === nothing && return false
        sb = sort(bx)
        for t in eachindex(sb), a in 1:3
            pz[sb[t], a] = P[t, a]
        end
        return true
    end
    function buildsol(dk::Vector{Int}, cdv::Vector{Vector{Int}}, cbv::Vector{Vector{Vector{Int}}}, pz::Matrix{Float64})
        sv_ = copy(dflt)
        tOf = zeros(Int, nB)
        tB = [Int[] for _ in 1:nW]
        tD = zeros(Int, nW)
        for k in 1:nK
            q = varDelta[k, dk[k]]
            q > 0 && (sv_[q] = 1.0)
        end
        for f in 1:nF
            asg = dockassign(f, cdv[f], cbv[f])[2]
            for c in eachindex(asg)
                tB[asg[c]] = cbv[f][c]; tD[asg[c]] = cdv[f][c]
            end
        end
        for w in 1:nW
            for i in tB[w]
                tOf[i] = w
                q = varP[i, w]
                q > 0 && (sv_[q] = 1.0)
            end
            d = tD[w]
            if d > 0 && varV[w, d] > 0
                sv_[varV[w, d]] = 1.0
            end
            mv = mval(w, tB[w])
            varM[w] > 0 && (sv_[varM[w]] = mv)
            for dd in 1:nD
                q = varE[w, dd]
                q > 0 && (sv_[q] = ecalc(w, dd, mv, dd == d ? 1.0 : 0.0))
            end
        end
        for i in 1:nB, a in 1:3
            q = varX[i, a]
            q > 0 && (sv_[q] = pz[i, a])
        end
        for t in eachindex(recR)
            pp = recP[t]; qq = recQ[t]; a = recA[t]
            if tOf[pp] > 0 && tOf[pp] == tOf[qq] && pz[pp, a] - pz[qq, a] + recL[t] <= recH[t] + 1e-7
                sv_[recR[t]] = 1.0
            end
        end
        return sv_
    end
    function checkrows(xv::Vector{Float64})
        for r in eachindex(rV)
            vs = rV[r]; cs = rC[r]
            act = 0.0
            for t in eachindex(vs)
                act += cs[t] * xv[vs[t]]
            end
            rh = rR[r]
            tol = 1e-7 * (1.0 + abs(rh))
            if rS[r] == -1
                act > rh + tol && return false
            elseif rS[r] == 1
                act < rh - tol && return false
            else
                abs(act - rh) > tol && return false
            end
        end
        for q in 1:nv
            (xv[q] < lbv[q] - 1e-9 || xv[q] > ubv[q] + 1e-9) && return false
            isint[q] && abs(xv[q] - round(xv[q])) > 1e-9 && return false
        end
        return true
    end
    nameIdx = Dict{String,Int}()
    for q in 1:nv
        nameIdx[vnm[q]] = q
    end
    function outdict(xv::Vector{Float64})
        od = Dict{String,Float64}()
        for sn_ in lr.original.variable_names
            q = get(nameIdx, sn_, 0)
            od[sn_] = q > 0 ? xv[q] : 0.0
        end
        return od
    end
    function exactobj(xv::Vector{Float64})
        so = objconst
        for t in eachindex(objq)
            so += objc[t] * xv[objq[t]]
        end
        return so
    end
    function binpackord(ordb::Vector{Int})
        bins = Vector{Int}[]
        for i in ordb
            placed = false
            for b in bins
                if packs(vcat(b, i)) !== nothing
                    push!(b, i)
                    placed = true
                    break
                end
            end
            if !placed
                packs([i]) === nothing && return nothing
                push!(bins, [i])
            end
        end
        return bins
    end
    function ffdDock(f::Int, bxs::Vector{Int})
        cds = Int[]; cbs = Vector{Int}[]
        for d in 1:nD
            gb = sort([i for i in bxs if destOf[i] == d], by = i -> (-vol[i], i))
            isempty(gb) && continue
            part = binpackord(gb)
            part === nothing && return nothing
            for b in part
                push!(cds, d); push!(cbs, b)
            end
        end
        length(cds) > length(dockT[f]) && return nothing
        return (cds, cbs)
    end
    shipVol = zeros(nK)
    for k in 1:nK, i in boxesOf[k]
        shipVol[k] += vol[i]
    end
    function greedy(order::Vector{Int})
        dk = zeros(Int, nK)
        gcd = [Int[] for _ in 1:nF]
        gcb = [Vector{Int}[] for _ in 1:nF]
        for k in order
            bxk = sort(boxesOf[k], by = i -> (-vol[i], i))
            bestf = 0; bestc = Inf; bestcd = Int[]; bestcb = Vector{Int}[]
            for f in 1:nF
                nT = length(dockT[f])
                nT == 0 && continue
                cdl = copy(gcd[f]); cbl = [copy(b) for b in gcb[f]]
                tot = cof[k, f]; ok = true
                for i in bxk
                    d = destOf[i]
                    bc = 0; bv = Inf
                    for c in eachindex(cdl)
                        cdl[c] == d || continue
                        nb = vcat(cbl[c], i)
                        packs(nb) === nothing && continue
                        dv = crep(f, d, nb) - crep(f, d, cbl[c])
                        if dv < bv - 1e-12
                            bv = dv; bc = c
                        end
                    end
                    if length(cdl) < nT && packs([i]) !== nothing
                        dv = crep(f, d, [i])
                        if dv < bv - 1e-12
                            bv = dv; bc = -1
                        end
                    end
                    if bc == 0
                        ok = false
                        break
                    end
                    if bc == -1
                        push!(cdl, d); push!(cbl, [i])
                    else
                        push!(cbl[bc], i)
                    end
                    tot += bv
                end
                if !ok
                    allb = Int[]
                    for b in gcb[f]
                        append!(allb, b)
                    end
                    append!(allb, bxk)
                    rz = ffdDock(f, allb)
                    if rz !== nothing
                        cdl = rz[1]; cbl = rz[2]
                        tot = cof[k, f]
                        for c in eachindex(cdl)
                            tot += crep(f, cdl[c], cbl[c])
                        end
                        for c in eachindex(gcd[f])
                            tot -= crep(f, gcd[f][c], gcb[f][c])
                        end
                        ok = true
                    end
                end
                if ok && tot < bestc
                    bestc = tot; bestf = f; bestcd = cdl; bestcb = cbl
                end
            end
            bestf == 0 && return nothing
            dk[k] = bestf; gcd[bestf] = bestcd; gcb[bestf] = bestcb
        end
        return (dk, gcd, gcb)
    end
    stand = fill(Inf, nK, nF)
    for k in 1:nK, f in 1:nF
        isempty(dockT[f]) && continue
        st0 = cof[k, f]
        for d in 1:nD
            gb = [i for i in boxesOf[k] if destOf[i] == d]
            isempty(gb) || (st0 += crep(f, d, gb))
        end
        stand[k, f] = st0
    end
    regret = zeros(nK); bestst = zeros(nK)
    for k in 1:nK
        srow = sort(stand[k, :])
        bestst[k] = srow[1]
        regret[k] = (length(srow) >= 2 && isfinite(srow[2])) ? srow[2] - srow[1] : 0.0
    end
    orders = Vector{Vector{Int}}()
    push!(orders, sort(collect(1:nK), by = k -> (-shipVol[k], k)))
    push!(orders, sort(collect(1:nK), by = k -> (-regret[k], -shipVol[k], k)))
    push!(orders, sort(collect(1:nK), by = k -> (-bestst[k], k)))
    push!(orders, collect(1:nK))
    push!(orders, sort(collect(1:nK), by = k -> (shipVol[k], k)))
    results = Any[]
    for oi in eachindex(orders)
        if oi > 1 && time() > deadline
            break
        end
        g = greedy(orders[oi])
        g === nothing && continue
        push!(results, (totalcost(g[1], g[2], g[3]), oi, g))
    end
    sort!(results, by = rr -> (rr[1], rr[2]))
    for rr in results
        g = rr[3]
        pz = zeros(nB, 3)
        okp = true
        for f in 1:nF, b in g[3][f]
            if !writepos!(pz, b)
                okp = false
            end
        end
        okp || continue
        xv = buildsol(g[1], g[2], g[3], pz)
        checkrows(xv) || continue
        return Dict{String,Any}("method" => "agent_generated", "variables" => outdict(xv), "diagnostics" => Dict{String,Any}("est_cost" => rr[1], "obj" => exactobj(xv), "variant" => rr[2], "n_variants" => length(results)))
    end
    error("t014 recovery: could not construct a feasible solution")
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    deadline = t0 + max(0.05, 0.85 * budget - 0.3)
    model = lr.original.model
    retin() = Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(kk) => Float64(vv) for (kk, vv) in feasible_solution), "diagnostics" => Dict{String,Any}("improved" => false))
    allv = all_variables(model)
    nv = length(allv)
    vidx = Dict{VariableRef,Int}()
    for q in 1:nv
        vidx[allv[q]] = q
    end
    vnm = String[name(allv[q]) for q in 1:nv]
    vkind = zeros(Int, nv)
    vi1 = zeros(Int, nv)
    vi2 = zeros(Int, nv)
    for q in 1:nv
        s = vnm[q]
        br = findfirst(isequal('['), s)
        br === nothing && continue
        pre = s[1:br-1]
        ints = Int[parse(Int, mm.match) for mm in eachmatch(r"\d+", s[br:end])]
        kd = 0
        if pre == "Delta"
            kd = 1
        elseif pre == "p"
            kd = 2
        elseif pre == "v"
            kd = 3
        elseif pre == "m"
            kd = 4
        elseif pre == "e"
            kd = 5
        elseif pre == "x"
            kd = 6
        elseif pre == "r_after" || pre == "r_before"
            kd = 7
        end
        need = kd == 4 ? 1 : (kd == 7 ? 3 : 2)
        if kd > 0 && length(ints) == need
            vkind[q] = kd
            vi1[q] = ints[1]
            if need >= 2
                vi2[q] = ints[2]
            end
        end
    end
    nK = 0; nF = 0; nB = 0; nW = 0; nD = 0
    for q in 1:nv
        kd = vkind[q]
        if kd == 1
            nK = max(nK, vi1[q]); nF = max(nF, vi2[q])
        elseif kd == 2
            nB = max(nB, vi1[q]); nW = max(nW, vi2[q])
        elseif kd == 3 || kd == 5
            nW = max(nW, vi1[q]); nD = max(nD, vi2[q])
        elseif kd == 4
            nW = max(nW, vi1[q])
        elseif kd == 6
            nB = max(nB, vi1[q])
        end
    end
    varDelta = zeros(Int, nK, nF); varP = zeros(Int, nB, nW); varV = zeros(Int, nW, nD)
    varM = zeros(Int, nW); varE = zeros(Int, nW, nD); varX = zeros(Int, nB, 3)
    for q in 1:nv
        kd = vkind[q]
        if kd == 1
            varDelta[vi1[q], vi2[q]] = q
        elseif kd == 2
            varP[vi1[q], vi2[q]] = q
        elseif kd == 3
            varV[vi1[q], vi2[q]] = q
        elseif kd == 4
            varM[vi1[q]] = q
        elseif kd == 5
            varE[vi1[q], vi2[q]] = q
        elseif kd == 6 && 1 <= vi2[q] <= 3
            varX[vi1[q], vi2[q]] = q
        end
    end
    lbv = fill(-Inf, nv); ubv = fill(Inf, nv); isint = falses(nv)
    for q in 1:nv
        vr = allv[q]
        if is_fixed(vr)
            lbv[q] = fix_value(vr); ubv[q] = fix_value(vr)
        else
            has_lower_bound(vr) && (lbv[q] = lower_bound(vr))
            has_upper_bound(vr) && (ubv[q] = upper_bound(vr))
        end
        if is_binary(vr)
            isint[q] = true; lbv[q] = max(lbv[q], 0.0); ubv[q] = min(ubv[q], 1.0)
        elseif is_integer(vr)
            isint[q] = true
        end
    end
    dflt = zeros(nv)
    for q in 1:nv
        z = clamp(0.0, lbv[q], ubv[q])
        if isint[q]
            z = clamp(round(z), ceil(lbv[q] - 1e-9), floor(ubv[q] + 1e-9))
        end
        dflt[q] = z
    end
    objf = objective_function(model)
    objconst = Float64(objf.constant)
    objq = Int[]; objc = Float64[]
    cof = zeros(nK, nF); cvd = zeros(nW, nD); ce = zeros(nW, nD)
    for (vr, c) in objf.terms
        q = vidx[vr]
        push!(objq, q); push!(objc, Float64(c))
        kd = vkind[q]
        if kd == 1
            cof[vi1[q], vi2[q]] += c
        elseif kd == 3
            cvd[vi1[q], vi2[q]] += c
        elseif kd == 5
            ce[vi1[q], vi2[q]] += c
        end
    end
    osgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    rV = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rS = Int[]; rR = Float64[]
    for (Ft, St) in list_of_constraint_types(model)
        isaff = Ft <: GenericAffExpr
        isvar = Ft == VariableRef
        (isaff || isvar) || continue
        (St <: MOI.LessThan || St <: MOI.GreaterThan || St <: MOI.EqualTo) || continue
        for cr in all_constraints(model, Ft, St)
            co = constraint_object(cr)
            st = co.set
            sn = 0; rh = 0.0
            if st isa MOI.LessThan
                sn = -1; rh = Float64(st.upper)
            elseif st isa MOI.GreaterThan
                sn = 1; rh = Float64(st.lower)
            elseif st isa MOI.EqualTo
                sn = 0; rh = Float64(st.value)
            else
                continue
            end
            vs = Int[]; cs = Float64[]
            if isaff
                rh -= Float64(co.func.constant)
                for (vr, c) in co.func.terms
                    push!(vs, vidx[vr]); push!(cs, Float64(c))
                end
            else
                push!(vs, vidx[co.func]); push!(cs, 1.0)
            end
            push!(rV, vs); push!(rC, cs); push!(rS, sn); push!(rR, rh)
        end
    end
    shipOf = zeros(Int, nB); destOf = zeros(Int, nB); dockOf = zeros(Int, nW)
    ready1 = zeros(nB, nW); ready0 = zeros(nW)
    has7 = falses(nW, nD); c7am = zeros(nW, nD); c7av = zeros(nW, nD); c7ae = ones(nW, nD); c7r = zeros(nW, nD)
    Lax = fill(Inf, 3); ellM = zeros(nB, 3); ellK = falses(nB, 3); capX = fill(Inf, nB, 3)
    recR = Int[]; recP = Int[]; recQ = Int[]; recA = Int[]; recL = Float64[]; recH = Float64[]
    cnt = zeros(Int, 7)
    for r in eachindex(rV)
        vs = rV[r]; cs = rC[r]; sn = rS[r]; rh = rR[r]; nt = length(vs)
        fill!(cnt, 0)
        for q in vs
            kd = vkind[q]
            kd > 0 && (cnt[kd] += 1)
        end
        if cnt[5] == 1 && cnt[4] == 1 && cnt[3] <= 1 && nt == 2 + cnt[3] && sn != 0
            sg = sn == -1 ? -1.0 : 1.0
            am = 0.0; av = 0.0; ae = 0.0; w = 0; d = 0
            for t in 1:nt
                q = vs[t]; kd = vkind[q]
                if kd == 5
                    ae = sg * cs[t]; w = vi1[q]; d = vi2[q]
                elseif kd == 4
                    am = sg * cs[t]
                elseif kd == 3
                    av = sg * cs[t]
                end
            end
            if ae > 0 && w > 0 && d > 0
                has7[w, d] = true; c7am[w, d] = am; c7av[w, d] = av; c7ae[w, d] = ae; c7r[w, d] = sg * rh
            end
        elseif cnt[4] == 1 && cnt[2] == 1 && nt == 2 && sn != 0
            sg = sn == -1 ? -1.0 : 1.0
            am = 0.0; ap = 0.0; i = 0; w = 0
            for t in 1:nt
                q = vs[t]
                if vkind[q] == 4
                    am = sg * cs[t]
                else
                    ap = sg * cs[t]; i = vi1[q]; w = vi2[q]
                end
            end
            if am > 0 && i > 0 && w > 0
                ready1[i, w] = max(ready1[i, w], (sg * rh - ap) / am)
                ready0[w] = max(ready0[w], sg * rh / am)
            end
        elseif cnt[1] == 1 && cnt[2] >= 1 && nt == 1 + cnt[2] && sn == 0
            k = 0; f = 0
            for q in vs
                if vkind[q] == 1
                    k = vi1[q]; f = vi2[q]
                end
            end
            for q in vs
                if vkind[q] == 2
                    shipOf[vi1[q]] = k; dockOf[vi2[q]] = f
                end
            end
        elseif cnt[3] == 1 && cnt[2] == 1 && nt == 2
            i = 0; d = 0
            for q in vs
                if vkind[q] == 2
                    i = vi1[q]
                elseif vkind[q] == 3
                    d = vi2[q]
                end
            end
            i > 0 && (destOf[i] = d)
        elseif cnt[6] == 2 && cnt[7] == 1 && nt == 3 && sn != 0
            sg = sn == 1 ? -1.0 : 1.0
            px = 0; qx = 0; a = 0; cp = 0.0; crr = 0.0; rq = 0
            for t in 1:nt
                q = vs[t]; c = sg * cs[t]
                if vkind[q] == 6
                    if c > 0
                        px = vi1[q]; a = vi2[q]; cp = c
                    else
                        qx = vi1[q]
                    end
                else
                    crr = c; rq = q
                end
            end
            if px > 0 && qx > 0 && cp > 0 && 1 <= a <= 3 && crr > 0
                Lr = crr / cp; hh = sg * rh / cp
                push!(recR, rq); push!(recP, px); push!(recQ, qx); push!(recA, a); push!(recL, Lr); push!(recH, hh)
                Lax[a] = isinf(Lax[a]) ? Lr : min(Lax[a], Lr)
                ellM[px, a] = max(ellM[px, a], Lr - hh); ellK[px, a] = true
            end
        elseif cnt[6] == 1 && nt == 1 && sn == -1 && cs[1] > 0
            q = vs[1]
            if 1 <= vi2[q] <= 3
                capX[vi1[q], vi2[q]] = min(capX[vi1[q], vi2[q]], rh / cs[1])
            end
        end
    end
    for i in 1:nB, a in 1:3
        if !ellK[i, a] && isfinite(Lax[a]) && isfinite(capX[i, a])
            ellM[i, a] = max(0.0, Lax[a] - capX[i, a])
        end
    end
    vol = Float64[ellM[i, 1] * ellM[i, 2] * ellM[i, 3] for i in 1:nB]
    totL = Lax[1] * Lax[2] * Lax[3]
    mlow = Float64[varM[w] > 0 ? lbv[varM[w]] : 0.0 for w in 1:nW]
    elow = zeros(nW, nD)
    for w in 1:nW, d in 1:nD
        q = varE[w, d]
        elow[w, d] = (q > 0 && isfinite(lbv[q])) ? lbv[q] : 0.0
    end
    dockT = [Int[] for _ in 1:nF]
    for w in 1:nW
        dockOf[w] > 0 && push!(dockT[dockOf[w]], w)
    end
    boxesOf = [Int[] for _ in 1:nK]
    for i in 1:nB
        shipOf[i] > 0 && push!(boxesOf[shipOf[i]], i)
    end
    EPS = 1e-9
    axk = Float64[isfinite(Lax[a]) ? Lax[a] : 1e300 for a in 1:3]
    axo = sortperm(axk, rev = true)
    PERMS = [(axo[1], axo[2], axo[3]), (axo[1], axo[3], axo[2]), (axo[2], axo[1], axo[3]), (axo[2], axo[3], axo[1]), (axo[3], axo[1], axo[2]), (axo[3], axo[2], axo[1])]
    function okpos(i::Int, x1::Float64, x2::Float64, x3::Float64)
        return x1 + ellM[i, 1] <= Lax[1] + EPS && x2 + ellM[i, 2] <= Lax[2] + EPS && x3 + ellM[i, 3] <= Lax[3] + EPS &&
               x1 <= capX[i, 1] + EPS && x2 <= capX[i, 2] + EPS && x3 <= capX[i, 3] + EPS
    end
    function overl(i::Int, a1::Float64, a2::Float64, a3::Float64, j::Int, b1::Float64, b2::Float64, b3::Float64)
        return !(a1 + ellM[i, 1] <= b1 + EPS || b1 + ellM[j, 1] <= a1 + EPS ||
                 a2 + ellM[i, 2] <= b2 + EPS || b2 + ellM[j, 2] <= a2 + EPS ||
                 a3 + ellM[i, 3] <= b3 + EPS || b3 + ellM[j, 3] <= a3 + EPS)
    end
    function validpack(bx::Vector{Int}, P::Matrix{Float64})
        for t in eachindex(bx)
            okpos(bx[t], P[t, 1], P[t, 2], P[t, 3]) || return false
            for u in 1:t-1
                overl(bx[t], P[t, 1], P[t, 2], P[t, 3], bx[u], P[u, 1], P[u, 2], P[u, 3]) && return false
            end
        end
        return true
    end
    function shelfpack(bx::Vector{Int}, a1::Int, a2::Int, a3::Int)
        n = length(bx)
        ord = sort(collect(1:n), by = t -> (-ellM[bx[t], a3], -ellM[bx[t], a2], -ellM[bx[t], a1], bx[t]))
        P = zeros(n, 3)
        L1 = Lax[a1]; L2 = Lax[a2]; L3 = Lax[a3]
        z0 = 0.0; lh = 0.0; y0 = 0.0; sd = 0.0; xc = 0.0
        firstb = true
        for t in ord
            i = bx[t]
            l1 = ellM[i, a1]; l2 = ellM[i, a2]; l3 = ellM[i, a3]
            if l1 > L1 + EPS || l2 > L2 + EPS || l3 > L3 + EPS
                return nothing
            end
            if firstb
                firstb = false
                lh = l3; sd = l2; xc = l1
                P[t, a1] = 0.0; P[t, a2] = 0.0; P[t, a3] = 0.0
            elseif xc + l1 <= L1 + EPS && y0 + l2 <= L2 + EPS && l3 <= lh + EPS
                P[t, a1] = xc; P[t, a2] = y0; P[t, a3] = z0
                xc += l1; sd = max(sd, l2)
            elseif y0 + sd + l2 <= L2 + EPS && l3 <= lh + EPS
                y0 += sd; sd = l2; xc = l1
                P[t, a1] = 0.0; P[t, a2] = y0; P[t, a3] = z0
            elseif z0 + lh + l3 <= L3 + EPS
                z0 += lh; lh = l3; y0 = 0.0; sd = l2; xc = l1
                P[t, a1] = 0.0; P[t, a2] = 0.0; P[t, a3] = z0
            else
                return nothing
            end
        end
        return validpack(bx, P) ? P : nothing
    end
    function eppack(bx::Vector{Int}, o1::Int, o2::Int, o3::Int, bymax::Bool)
        n = length(bx)
        ord = bymax ? sort(collect(1:n), by = t -> (-max(ellM[bx[t], 1], ellM[bx[t], 2], ellM[bx[t], 3]), -vol[bx[t]], bx[t])) : sort(collect(1:n), by = t -> (-vol[bx[t]], bx[t]))
        pts = Tuple{Float64,Float64,Float64}[(0.0, 0.0, 0.0)]
        P = zeros(n, 3)
        placed = Int[]
        for t in ord
            i = bx[t]
            bestp = 0
            bk = (Inf, Inf, Inf)
            for pidx in eachindex(pts)
                pt = pts[pidx]
                okpos(i, pt[1], pt[2], pt[3]) || continue
                key = (pt[o1], pt[o2], pt[o3])
                key < bk || continue
                bad = false
                for u in placed
                    if overl(i, pt[1], pt[2], pt[3], bx[u], P[u, 1], P[u, 2], P[u, 3])
                        bad = true
                        break
                    end
                end
                bad && continue
                bestp = pidx
                bk = key
            end
            bestp == 0 && return nothing
            pt = pts[bestp]
            P[t, 1] = pt[1]; P[t, 2] = pt[2]; P[t, 3] = pt[3]
            push!(placed, t)
            deleteat!(pts, bestp)
            push!(pts, (pt[1] + ellM[i, 1], pt[2], pt[3]))
            push!(pts, (pt[1], pt[2] + ellM[i, 2], pt[3]))
            push!(pts, (pt[1], pt[2], pt[3] + ellM[i, 3]))
        end
        return validpack(bx, P) ? P : nothing
    end
    pcache = Dict{Vector{Int},Union{Nothing,Matrix{Float64}}}()
    function packs(bx0::Vector{Int})
        bx = sort(bx0)
        if haskey(pcache, bx)
            return pcache[bx]
        end
        res = nothing
        if isempty(bx)
            res = zeros(0, 3)
        else
            sv = 0.0
            for i in bx
                sv += vol[i]
            end
            if sv <= totL * (1.0 + 1e-12) + 1e-9
                for pr in PERMS
                    res = shelfpack(bx, pr[1], pr[2], pr[3])
                    res === nothing || break
                end
                if res === nothing
                    for md in 1:4
                        if md == 1
                            res = eppack(bx, 3, 2, 1, false)
                        elseif md == 2
                            res = eppack(bx, 1, 2, 3, false)
                        elseif md == 3
                            res = eppack(bx, 2, 3, 1, false)
                        else
                            res = eppack(bx, 3, 2, 1, true)
                        end
                        res === nothing || break
                    end
                end
            end
        end
        if length(pcache) > 200000
            empty!(pcache)
        end
        pcache[bx] = res
        return res
    end
    function mval(w::Int, bx::Vector{Int})
        mv = max(mlow[w], ready0[w])
        for i in bx
            mv = max(mv, ready1[i, w])
        end
        return mv
    end
    function ecalc(w::Int, d::Int, mv::Float64, vv::Float64)
        lo = elow[w, d]
        if has7[w, d]
            return max(lo, (c7r[w, d] - c7am[w, d] * mv - c7av[w, d] * vv) / c7ae[w, d])
        end
        return lo
    end
    function tcost(w::Int, d::Int, bx::Vector{Int})
        mv = mval(w, bx)
        cc = d > 0 ? cvd[w, d] : 0.0
        for dd in 1:nD
            cc += ce[w, dd] * ecalc(w, dd, mv, dd == d ? 1.0 : 0.0)
        end
        return cc
    end
    ecost0 = Float64[tcost(w, 0, Int[]) for w in 1:nW]
    function crep(f::Int, d::Int, bx::Vector{Int})
        bst = Inf
        for w in dockT[f]
            bst = min(bst, tcost(w, d, bx) - ecost0[w])
        end
        return bst
    end
    function dockassign(f::Int, cdv::Vector{Int}, cbv::Vector{Vector{Int}})
        T = dockT[f]
        nT = length(T)
        nc = length(cdv)
        base = 0.0
        for w in T
            base += ecost0[w]
        end
        nc > nT && return (Inf, Int[])
        nc == 0 && return (base, Int[])
        C = zeros(nc, nT)
        for c in 1:nc, t in 1:nT
            C[c, t] = tcost(T[t], cdv[c], cbv[c]) - ecost0[T[t]]
        end
        if nT <= 10
            NM = 1 << nT
            dp = fill(Inf, NM)
            par = zeros(Int, NM)
            dp[1] = 0.0
            bestv = Inf
            bestm = -1
            for mask in 0:NM-1
                v0 = dp[mask + 1]
                isfinite(v0) || continue
                c = count_ones(mask)
                if c == nc
                    if v0 < bestv - 1e-12
                        bestv = v0
                        bestm = mask
                    end
                    continue
                end
                for t in 1:nT
                    ((mask >> (t - 1)) & 1) == 1 && continue
                    nm2 = mask | (1 << (t - 1))
                    val = v0 + C[c + 1, t]
                    if val < dp[nm2 + 1] - 1e-12
                        dp[nm2 + 1] = val
                        par[nm2 + 1] = t
                    end
                end
            end
            asg = zeros(Int, nc)
            mk = bestm
            for c in nc:-1:1
                t = par[mk + 1]
                asg[c] = T[t]
                mk = mk & ~(1 << (t - 1))
            end
            return (base + bestv, asg)
        end
        owner = zeros(Int, nT)
        at = zeros(Int, nc)
        for c in 1:nc
            bt = 0; bv = Inf
            for t in 1:nT
                owner[t] == 0 || continue
                if C[c, t] < bv
                    bv = C[c, t]; bt = t
                end
            end
            at[c] = bt; owner[bt] = c
        end
        improved = true
        it = 0
        while improved && it < 50
            improved = false
            it += 1
            for c in 1:nc, t in 1:nT
                t == at[c] && continue
                c2 = owner[t]
                if c2 == 0
                    dl = C[c, t] - C[c, at[c]]
                    if dl < -1e-9
                        owner[at[c]] = 0; owner[t] = c; at[c] = t; improved = true
                    end
                else
                    dl = C[c, t] + C[c2, at[c]] - C[c, at[c]] - C[c2, t]
                    if dl < -1e-9
                        t1 = at[c]; at[c] = t; at[c2] = t1; owner[t] = c; owner[t1] = c2; improved = true
                    end
                end
            end
        end
        tot = base
        for c in 1:nc
            tot += C[c, at[c]]
        end
        return (tot, Int[T[at[c]] for c in 1:nc])
    end
    function writepos!(pz::Matrix{Float64}, bx::Vector{Int})
        P = packs(bx)
        P === nothing && return false
        sb = sort(bx)
        for t in eachindex(sb), a in 1:3
            pz[sb[t], a] = P[t, a]
        end
        return true
    end
    function buildsol(dk::Vector{Int}, cdv::Vector{Vector{Int}}, cbv::Vector{Vector{Vector{Int}}}, pz::Matrix{Float64})
        sv_ = copy(dflt)
        tOf = zeros(Int, nB)
        tB = [Int[] for _ in 1:nW]
        tD = zeros(Int, nW)
        for k in 1:nK
            q = varDelta[k, dk[k]]
            q > 0 && (sv_[q] = 1.0)
        end
        for f in 1:nF
            asg = dockassign(f, cdv[f], cbv[f])[2]
            for c in eachindex(asg)
                tB[asg[c]] = cbv[f][c]; tD[asg[c]] = cdv[f][c]
            end
        end
        for w in 1:nW
            for i in tB[w]
                tOf[i] = w
                q = varP[i, w]
                q > 0 && (sv_[q] = 1.0)
            end
            d = tD[w]
            if d > 0 && varV[w, d] > 0
                sv_[varV[w, d]] = 1.0
            end
            mv = mval(w, tB[w])
            varM[w] > 0 && (sv_[varM[w]] = mv)
            for dd in 1:nD
                q = varE[w, dd]
                q > 0 && (sv_[q] = ecalc(w, dd, mv, dd == d ? 1.0 : 0.0))
            end
        end
        for i in 1:nB, a in 1:3
            q = varX[i, a]
            q > 0 && (sv_[q] = pz[i, a])
        end
        for t in eachindex(recR)
            pp = recP[t]; qq = recQ[t]; a = recA[t]
            if tOf[pp] > 0 && tOf[pp] == tOf[qq] && pz[pp, a] - pz[qq, a] + recL[t] <= recH[t] + 1e-7
                sv_[recR[t]] = 1.0
            end
        end
        return sv_
    end
    function checkrows(xv::Vector{Float64})
        for r in eachindex(rV)
            vs = rV[r]; cs = rC[r]
            act = 0.0
            for t in eachindex(vs)
                act += cs[t] * xv[vs[t]]
            end
            rh = rR[r]
            tol = 1e-7 * (1.0 + abs(rh))
            if rS[r] == -1
                act > rh + tol && return false
            elseif rS[r] == 1
                act < rh - tol && return false
            else
                abs(act - rh) > tol && return false
            end
        end
        for q in 1:nv
            (xv[q] < lbv[q] - 1e-9 || xv[q] > ubv[q] + 1e-9) && return false
            isint[q] && abs(xv[q] - round(xv[q])) > 1e-9 && return false
        end
        return true
    end
    nameIdx = Dict{String,Int}()
    for q in 1:nv
        nameIdx[vnm[q]] = q
    end
    function outdict(xv::Vector{Float64})
        od = Dict{String,Float64}()
        for sn_ in lr.original.variable_names
            q = get(nameIdx, sn_, 0)
            od[sn_] = q > 0 ? xv[q] : 0.0
        end
        return od
    end
    function exactobj(xv::Vector{Float64})
        so = objconst
        for t in eachindex(objq)
            so += objc[t] * xv[objq[t]]
        end
        return so
    end
    function binpackord(ordb::Vector{Int})
        bins = Vector{Int}[]
        for i in ordb
            placed = false
            for b in bins
                if packs(vcat(b, i)) !== nothing
                    push!(b, i)
                    placed = true
                    break
                end
            end
            if !placed
                packs([i]) === nothing && return nothing
                push!(bins, [i])
            end
        end
        return bins
    end
    fv = Float64[Float64(get(feasible_solution, vnm[q], dflt[q])) for q in 1:nv]
    dock = zeros(Int, nK)
    for k in 1:nK, f in 1:nF
        q = varDelta[k, f]
        if q > 0 && fv[q] > 0.5
            dock[k] = f
        end
    end
    any(dock .== 0) && return retin()
    truckOf = zeros(Int, nB)
    for i in 1:nB, w in 1:nW
        q = varP[i, w]
        if q > 0 && fv[q] > 0.5
            truckOf[i] = w
        end
    end
    any(truckOf .== 0) && return retin()
    pos = zeros(nB, 3)
    for i in 1:nB, a in 1:3
        q = varX[i, a]
        q > 0 && (pos[i, a] = fv[q])
    end
    tbx = [Int[] for _ in 1:nW]
    for i in 1:nB
        push!(tbx[truckOf[i]], i)
    end
    dcd = [Int[] for _ in 1:nF]
    dcb = [Vector{Int}[] for _ in 1:nF]
    for w in 1:nW
        isempty(tbx[w]) && continue
        fw = dockOf[w]
        fw == 0 && return retin()
        dw = destOf[tbx[w][1]]
        all(i -> destOf[i] == dw, tbx[w]) || return retin()
        push!(dcd[fw], dw); push!(dcb[fw], tbx[w])
    end
    function addopt!(op::Dict{Int,Tuple{Float64,Vector{Vector{Int}}}}, f::Int, d::Int, part::Vector{Vector{Int}})
        tq = length(part)
        cq = 0.0
        for b in part
            cq += crep(f, d, b)
        end
        if !haskey(op, tq) || cq < op[tq][1] - 1e-12
            op[tq] = (cq, part)
        end
        return nothing
    end
    function resplit(f::Int)
        nT = length(dockT[f])
        ds = sort(unique(dcd[f]))
        isempty(ds) && return nothing
        w1 = dockT[f][1]
        opts = Dict{Int,Tuple{Float64,Vector{Vector{Int}}}}[]
        for d in ds
            gb = Int[]
            curpart = Vector{Int}[]
            for c in eachindex(dcd[f])
                if dcd[f][c] == d
                    append!(gb, dcb[f][c]); push!(curpart, copy(dcb[f][c]))
                end
            end
            op = Dict{Int,Tuple{Float64,Vector{Vector{Int}}}}()
            addopt!(op, f, d, curpart)
            srt = sort(gb, by = i -> (-ready1[i, w1], -vol[i], i))
            n = length(srt)
            tmax = min(n, nT)
            dpc = fill(Inf, n + 1, tmax + 1)
            pa = zeros(Int, n + 1, tmax + 1)
            dpc[1, 1] = 0.0
            for b in 1:n
                time() > deadline && break
                for a in b:-1:1
                    seg = srt[a:b]
                    packs(seg) === nothing && break
                    cseg = crep(f, d, seg)
                    for t in 1:tmax
                        v0 = dpc[a, t]
                        isfinite(v0) || continue
                        if v0 + cseg < dpc[b + 1, t + 1] - 1e-12
                            dpc[b + 1, t + 1] = v0 + cseg
                            pa[b + 1, t + 1] = a
                        end
                    end
                end
            end
            for t in 1:tmax
                isfinite(dpc[n + 1, t + 1]) || continue
                part = Vector{Int}[]
                j = n; tt = t
                while j > 0
                    a = pa[j + 1, tt + 1]
                    push!(part, srt[a:j])
                    j = a - 1; tt -= 1
                end
                addopt!(op, f, d, part)
            end
            if time() < deadline
                p1 = binpackord(srt)
                p1 === nothing || addopt!(op, f, d, p1)
                p2 = binpackord(sort(gb, by = i -> (-vol[i], i)))
                p2 === nothing || addopt!(op, f, d, p2)
            end
            push!(opts, op)
        end
        G = length(ds)
        kdp = fill(Inf, G + 1, nT + 1)
        kp = zeros(Int, G + 1, nT + 1)
        kdp[1, 1] = 0.0
        for g in 1:G
            ks = sort(collect(keys(opts[g])))
            for uu in 0:nT
                v0 = kdp[g, uu + 1]
                isfinite(v0) || continue
                for t in ks
                    uu + t > nT && continue
                    val = v0 + opts[g][t][1]
                    if val < kdp[g + 1, uu + t + 1] - 1e-12
                        kdp[g + 1, uu + t + 1] = val
                        kp[g + 1, uu + t + 1] = t
                    end
                end
            end
        end
        bu = -1; bvv = Inf
        for uu in 0:nT
            if kdp[G + 1, uu + 1] < bvv - 1e-12
                bvv = kdp[G + 1, uu + 1]; bu = uu
            end
        end
        bu < 0 && return nothing
        cds = Int[]; cbs = Vector{Int}[]
        ucur = bu
        for g in G:-1:1
            t = kp[g + 1, ucur + 1]
            for b in opts[g][t][2]
                push!(cds, ds[g]); push!(cbs, copy(b))
            end
            ucur -= t
        end
        cst = dockassign(f, cds, cbs)[1]
        return (cst, cds, cbs)
    end
    function trycommit!(f::Int, newcd::Vector{Int}, newcb::Vector{Vector{Int}}, cur::Float64)
        cst = dockassign(f, newcd, newcb)[1]
        if cst < cur - 1e-7
            dcd[f] = newcd
            dcb[f] = newcb
            for b in newcb
                writepos!(pos, b)
            end
            return true
        end
        return false
    end
    function localmoves!(f::Int)
        cds = dcd[f]; cbs = dcb[f]; nc = length(cds)
        cur = dockassign(f, cds, cbs)[1]
        for c1 in 1:nc, c2 in 1:nc
            c1 == c2 && continue
            cds[c1] == cds[c2] || continue
            time() > deadline && return false
            for i in cbs[c1]
                nb2 = vcat(cbs[c2], i)
                packs(nb2) === nothing && continue
                nb1 = filter(x -> x != i, cbs[c1])
                newcd = copy(cds); newcb = [copy(b) for b in cbs]
                newcb[c2] = nb2
                if isempty(nb1)
                    deleteat!(newcd, c1); deleteat!(newcb, c1)
                else
                    packs(nb1) === nothing && continue
                    newcb[c1] = nb1
                end
                trycommit!(f, newcd, newcb, cur) && return true
            end
            if c1 < c2
                for i in cbs[c1], j in cbs[c2]
                    nb1 = vcat(filter(x -> x != i, cbs[c1]), j)
                    nb2 = vcat(filter(x -> x != j, cbs[c2]), i)
                    (packs(nb1) === nothing || packs(nb2) === nothing) && continue
                    newcd = copy(cds); newcb = [copy(b) for b in cbs]
                    newcb[c1] = nb1; newcb[c2] = nb2
                    trycommit!(f, newcd, newcb, cur) && return true
                end
            end
        end
        if nc < length(dockT[f])
            for c1 in 1:nc
                length(cbs[c1]) > 1 || continue
                time() > deadline && return false
                for i in cbs[c1]
                    nb1 = filter(x -> x != i, cbs[c1])
                    packs(nb1) === nothing && continue
                    newcd = copy(cds); newcb = [copy(b) for b in cbs]
                    newcb[c1] = nb1
                    push!(newcd, cds[c1]); push!(newcb, [i])
                    trycommit!(f, newcd, newcb, cur) && return true
                end
            end
        end
        return false
    end
    nimp = 0
    passes = 0
    while time() < deadline
        passes += 1
        chg = false
        for f in 1:nF
            time() > deadline && break
            isempty(dcd[f]) && continue
            cur0 = dockassign(f, dcd[f], dcb[f])[1]
            rs = resplit(f)
            if rs !== nothing && rs[1] < cur0 - 1e-7
                dcd[f] = rs[2]
                dcb[f] = rs[3]
                for b in rs[3]
                    writepos!(pos, b)
                end
                chg = true
                nimp += 1
            end
            cnt2 = 0
            while time() < deadline && cnt2 < 10000 && localmoves!(f)
                chg = true
                nimp += 1
                cnt2 += 1
            end
        end
        chg || break
    end
    xnew = buildsol(dock, dcd, dcb, pos)
    newobj = exactobj(xnew)
    oldobj = exactobj(fv)
    if osgn * newobj < osgn * oldobj - 1e-7 && checkrows(xnew)
        return Dict{String,Any}("method" => "agent_generated", "variables" => outdict(xnew), "diagnostics" => Dict{String,Any}("improved" => true, "obj_before" => oldobj, "obj_after" => newobj, "moves" => nimp, "passes" => passes))
    end
    return retin()
end