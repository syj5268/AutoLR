function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    loop_deadline = t_start + 0.25 * budget
    hard_deadline = t_start + 0.5 * budget
    model = lr.original.model
    vnames = lr.original.variable_names
    nV = length(vnames)
    vidx = Dict{String,Int}()
    for i in 1:nV
        vidx[String(vnames[i])] = i
    end
    kind = zeros(Int, nV)
    a1 = zeros(Int, nV)
    a2 = zeros(Int, nV)
    a3 = zeros(Int, nV)
    for i in 1:nV
        p = split(String(vnames[i]), '_')
        if length(p) == 4 && (p[1] == "X" || p[1] == "Y")
            jj = tryparse(Int, p[2]); tt = tryparse(Int, p[3]); mm = tryparse(Int, p[4])
            if jj !== nothing && tt !== nothing && mm !== nothing && jj > 0 && tt > 0 && mm > 0
                kind[i] = p[1] == "X" ? 1 : 2
                a1[i] = jj; a2[i] = tt; a3[i] = mm
            end
        elseif length(p) == 3 && p[1] == "I"
            jj = tryparse(Int, p[2]); tt = tryparse(Int, p[3])
            if jj !== nothing && tt !== nothing && jj > 0 && tt > 0
                kind[i] = 3; a1[i] = jj; a2[i] = tt
            end
        elseif length(p) == 2 && p[1] == "P"
            mm = tryparse(Int, p[2])
            if mm !== nothing && mm > 0
                kind[i] = 4; a3[i] = mm
            end
        end
    end
    nJ = max(1, maximum(a1))
    nT = max(1, maximum(a2))
    nM = max(1, maximum(a3))
    Xi = zeros(Int, nJ, nT, nM)
    Yi = zeros(Int, nJ, nT, nM)
    Ii = zeros(Int, nJ, nT)
    Pi = zeros(Int, nM)
    for i in 1:nV
        if kind[i] == 1
            Xi[a1[i], a2[i], a3[i]] = i
        elseif kind[i] == 2
            Yi[a1[i], a2[i], a3[i]] = i
        elseif kind[i] == 3
            Ii[a1[i], a2[i]] = i
        elseif kind[i] == 4
            Pi[a3[i]] = i
        end
    end
    cap3 = falses(nJ, nT, nM)
    for jj in 1:nJ, tt in 1:nT, mm in 1:nM
        cap3[jj, tt, mm] = Xi[jj, tt, mm] > 0 && Yi[jj, tt, mm] > 0
    end
    purch = falses(nM)
    for mm in 1:nM
        purch[mm] = Pi[mm] > 0
    end
    sc = zeros(nJ, nT, nM)
    pc = zeros(nJ, nT, nM)
    hc = zeros(nJ, nT)
    bc = zeros(nM)
    objf = objective_function(model)
    objIdx = Int[]
    objCoef = Float64[]
    for (v, cv) in objf.terms
        ii = get(vidx, name(v), 0)
        ii > 0 || continue
        push!(objIdx, ii); push!(objCoef, Float64(cv))
        if kind[ii] == 1
            pc[a1[ii], a2[ii], a3[ii]] += cv
        elseif kind[ii] == 2
            sc[a1[ii], a2[ii], a3[ii]] += cv
        elseif kind[ii] == 3
            hc[a1[ii], a2[ii]] += cv
        elseif kind[ii] == 4
            bc[a3[ii]] += cv
        end
    end
    dem = zeros(nJ, nT)
    pt = zeros(nJ, nT, nM)
    st = zeros(nJ, nT, nM)
    pe = zeros(nJ, nT, nM)
    se = zeros(nJ, nT, nM)
    BM = fill(-1.0, nJ, nT, nM)
    ca = fill(Inf, nM, nT)
    em = fill(Inf, nT)
    rIdx = Vector{Vector{Int}}()
    rCoef = Vector{Vector{Float64}}()
    rLo = Float64[]
    rHi = Float64[]
    for (FF, SS) in list_of_constraint_types(model)
        FF == AffExpr || continue
        for cref in all_constraints(model, FF, SS)
            co = constraint_object(cref)
            fn = co.func
            sset = co.set
            lo_ = -Inf
            hi_ = Inf
            if hasproperty(sset, :value)
                lo_ = Float64(sset.value); hi_ = lo_
            else
                if hasproperty(sset, :lower); lo_ = Float64(sset.lower); end
                if hasproperty(sset, :upper); hi_ = Float64(sset.upper); end
            end
            cst = Float64(fn.constant)
            lo_ -= cst; hi_ -= cst
            ids = Int[]; cfs = Float64[]
            for (v, cv) in fn.terms
                ii = get(vidx, name(v), 0)
                if ii > 0
                    push!(ids, ii); push!(cfs, Float64(cv))
                end
            end
            push!(rIdx, ids); push!(rCoef, cfs); push!(rLo, lo_); push!(rHi, hi_)
            pp = split(name(cref), '_')
            if length(pp) == 3 && pp[1] == "balance"
                jj = tryparse(Int, pp[2]); tt = tryparse(Int, pp[3])
                if jj !== nothing && tt !== nothing && 1 <= jj <= nJ && 1 <= tt <= nT && isfinite(lo_)
                    dem[jj, tt] = lo_
                end
            elseif length(pp) == 3 && pp[1] == "capacity"
                mm = tryparse(Int, pp[2]); tt = tryparse(Int, pp[3])
                if mm !== nothing && tt !== nothing && 1 <= mm <= nM && 1 <= tt <= nT
                    ca[mm, tt] = hi_
                    for k in eachindex(ids)
                        ii = ids[k]
                        if kind[ii] == 1
                            pt[a1[ii], a2[ii], a3[ii]] = cfs[k]
                        elseif kind[ii] == 2
                            st[a1[ii], a2[ii], a3[ii]] = cfs[k]
                        end
                    end
                end
            elseif length(pp) == 2 && pp[1] == "emission"
                tt = tryparse(Int, pp[2])
                if tt !== nothing && 1 <= tt <= nT
                    em[tt] = hi_
                    for k in eachindex(ids)
                        ii = ids[k]
                        if kind[ii] == 1
                            pe[a1[ii], a2[ii], a3[ii]] = cfs[k]
                        elseif kind[ii] == 2
                            se[a1[ii], a2[ii], a3[ii]] = cfs[k]
                        end
                    end
                end
            elseif length(pp) == 4 && pp[1] == "bigM"
                jj = tryparse(Int, pp[2]); tt = tryparse(Int, pp[3]); mm = tryparse(Int, pp[4])
                if jj !== nothing && tt !== nothing && mm !== nothing && 1 <= jj <= nJ && 1 <= tt <= nT && 1 <= mm <= nM
                    cx = 0.0; cy = 0.0
                    for k in eachindex(ids)
                        ii = ids[k]
                        if kind[ii] == 1
                            cx += cfs[k]
                        elseif kind[ii] == 2
                            cy += cfs[k]
                        end
                    end
                    BM[jj, tt, mm] = cx > 0.0 ? max(0.0, (hi_ - cy) / cx) : Inf
                end
            end
        end
    end
    for jj in 1:nJ, tt in 1:nT, mm in 1:nM
        if BM[jj, tt, mm] < 0.0
            BM[jj, tt, mm] = Inf
        end
    end
    caL = fill(Inf, nM, nT)
    for mm in 1:nM, tt in 1:nT
        if isfinite(ca[mm, tt])
            caL[mm, tt] = ca[mm, tt] - 1e-7 * max(1.0, abs(ca[mm, tt]))
        end
    end
    emL = fill(Inf, nT)
    for tt in 1:nT
        if isfinite(em[tt])
            emL[tt] = em[tt] - 1e-7 * max(1.0, abs(em[tt]))
        end
    end
    Hcum = zeros(nJ, nT + 1)
    for jj in 1:nJ, tt in 1:nT
        Hcum[jj, tt + 1] = Hcum[jj, tt] + hc[jj, tt]
    end

    function plan_cost(mach, qty)
        c = 0.0
        used = falses(nM)
        for j in 1:nJ
            inv = 0.0
            for t in 1:nT
                m = mach[j, t]
                if m > 0
                    c += sc[j, t, m] + pc[j, t, m] * qty[j, t]
                    used[m] = true
                    inv += qty[j, t]
                end
                inv -= dem[j, t]
                if inv > 0.0
                    c += hc[j, t] * inv
                end
            end
        end
        for m in 1:nM
            if used[m] && purch[m]
                c += bc[m]
            end
        end
        return c
    end

    function loads!(capload, emload, lotcnt, mach, qty, jx)
        fill!(capload, 0.0); fill!(emload, 0.0); fill!(lotcnt, 0)
        for j in 1:nJ
            j == jx && continue
            for t in 1:nT
                m = mach[j, t]
                if m > 0
                    q = qty[j, t]
                    capload[m, t] += pt[j, t, m] * q + st[j, t, m]
                    emload[t] += pe[j, t, m] * q + se[j, t, m]
                    lotcnt[m] += 1
                end
            end
        end
        return nothing
    end

    function build_vals(mach, qty)
        vals = zeros(nV)
        used = falses(nM)
        for j in 1:nJ, t in 1:nT
            m = mach[j, t]
            if m > 0 && Xi[j, t, m] > 0
                vals[Xi[j, t, m]] = max(qty[j, t], 0.0)
                vals[Yi[j, t, m]] = 1.0
                used[m] = true
            end
        end
        for j in 1:nJ
            inv = 0.0
            for t in 1:nT
                m = mach[j, t]
                inv += (m > 0 ? max(qty[j, t], 0.0) : 0.0) - dem[j, t]
                if Ii[j, t] > 0
                    vals[Ii[j, t]] = max(inv, 0.0)
                end
            end
        end
        for m in 1:nM
            if Pi[m] > 0
                vals[Pi[m]] = used[m] ? 1.0 : 0.0
            end
        end
        return vals
    end

    function check_vals(vals)
        for i in 1:nV
            x = vals[i]
            isfinite(x) || return false
            x >= -1e-9 || return false
            if kind[i] == 2 || kind[i] == 4
                (x == 0.0 || x == 1.0) || return false
            end
        end
        for r in eachindex(rIdx)
            ids = rIdx[r]; cfs = rCoef[r]
            s = 0.0
            for k in eachindex(ids)
                s += cfs[k] * vals[ids[k]]
            end
            lo = rLo[r]; hi = rHi[r]
            if isfinite(lo) && s < lo - 1e-7 - 1e-9 * abs(lo)
                return false
            end
            if isfinite(hi) && s > hi + 1e-7 + 1e-9 * abs(hi)
                return false
            end
        end
        return true
    end

    function ww_item!(mach, qty, j, lam, mu, pim, forb)
        f = fill(Inf, nT + 1); f[nT + 1] = 0.0
        bk = zeros(Int, nT); bm = zeros(Int, nT); bq = zeros(nT)
        for s in nT:-1:1
            Q = 0.0; hold = 0.0
            for k in s:nT
                Q += dem[j, k]
                if k > s
                    hold += dem[j, k] * (Hcum[j, k] - Hcum[j, s])
                end
                if Q <= 1e-12
                    if f[k + 1] < f[s]
                        f[s] = f[k + 1]; bk[s] = k; bm[s] = 0; bq[s] = 0.0
                    end
                    continue
                end
                bestc = Inf; bestmm = 0
                for m in 1:nM
                    (cap3[j, s, m] && !forb[m]) || continue
                    Q <= BM[j, s, m] + 1e-9 || continue
                    pt[j, s, m] * Q + st[j, s, m] <= caL[m, s] || continue
                    pe[j, s, m] * Q + se[j, s, m] <= emL[s] || continue
                    c = sc[j, s, m] + lam[m, s] * st[j, s, m] + mu[s] * se[j, s, m] + pim[m] + (pc[j, s, m] + lam[m, s] * pt[j, s, m] + mu[s] * pe[j, s, m]) * Q
                    if c < bestc
                        bestc = c; bestmm = m
                    end
                end
                bestmm == 0 && break
                isfinite(f[k + 1]) || continue
                v = bestc + hold + f[k + 1]
                if v < f[s]
                    f[s] = v; bk[s] = k; bm[s] = bestmm; bq[s] = Q
                end
            end
        end
        isfinite(f[1]) || return (false, Inf)
        for t in 1:nT
            mach[j, t] = 0; qty[j, t] = 0.0
        end
        sp = 1
        while sp <= nT
            if bm[sp] > 0
                mach[j, sp] = bm[sp]; qty[j, sp] = bq[sp]
            end
            sp = bk[sp] + 1
        end
        return (true, f[1])
    end

    function repair!(mach, qty, forb, dl)
        for j in 1:nJ, t in 1:nT
            if mach[j, t] > 0 && qty[j, t] <= 1e-12
                mach[j, t] = 0
            end
            if mach[j, t] == 0
                qty[j, t] = 0.0
            end
        end
        capload = zeros(nM, nT); emload = zeros(nT); lotcnt = zeros(Int, nM)
        Iv = zeros(nT)
        maxit = 40 * nJ * nT + 200
        for it in 1:maxit
            if it % 50 == 0
                time() < dl || return false
            end
            loads!(capload, emload, lotcnt, mach, qty, 0)
            wtype = 0; wm = 0; wt = 0; wrel = 0.0; wex = 0.0
            for t in 1:nT
                ex = emload[t] - emL[t]
                if ex > 1e-9
                    rel = ex / max(1.0, abs(emL[t]))
                    if rel > wrel
                        wrel = rel; wtype = 2; wt = t; wm = 0; wex = ex
                    end
                end
                for m in 1:nM
                    ex2 = capload[m, t] - caL[m, t]
                    if ex2 > 1e-9
                        rel2 = ex2 / max(1.0, abs(caL[m, t]))
                        if rel2 > wrel
                            wrel = rel2; wtype = 1; wt = t; wm = m; wex = ex2
                        end
                    end
                end
            end
            if wtype == 0
                for j in 1:nJ
                    inv = 0.0
                    for t in 1:nT
                        inv += (mach[j, t] > 0 ? qty[j, t] : 0.0) - dem[j, t]
                        inv < -1e-7 && return false
                    end
                end
                return true
            end
            tv = wt
            bestsco = Inf; bkind = 0; bj = 0; bu = 0; bm2 = 0; bdq = 0.0; bfull = false; bnew = false
            for j in 1:nJ
                m = mach[j, tv]
                m == 0 && continue
                (wtype == 1 && m != wm) && continue
                q = qty[j, tv]
                a = wtype == 1 ? pt[j, tv, m] : pe[j, tv, m]
                b = wtype == 1 ? st[j, tv, m] : se[j, tv, m]
                inv = 0.0
                for t in 1:nT
                    inv += (mach[j, t] > 0 ? qty[j, t] : 0.0) - dem[j, t]
                    Iv[t] = inv
                end
                for m2 in 1:nM
                    (m2 != m && cap3[j, tv, m2] && !forb[m2]) || continue
                    q <= BM[j, tv, m2] + 1e-9 || continue
                    use2 = pt[j, tv, m2] * q + st[j, tv, m2]
                    capload[m2, tv] + use2 <= caL[m2, tv] || continue
                    de = (pe[j, tv, m2] * q + se[j, tv, m2]) - (pe[j, tv, m] * q + se[j, tv, m])
                    r = 0.0
                    if wtype == 1
                        if de > 0.0 && emload[tv] + de > emL[tv]
                            continue
                        end
                        r = min(wex, pt[j, tv, m] * q + st[j, tv, m])
                    else
                        de < -1e-12 || continue
                        r = min(wex, -de)
                    end
                    r > 1e-12 || continue
                    cd = sc[j, tv, m2] - sc[j, tv, m] + (pc[j, tv, m2] - pc[j, tv, m]) * q
                    if purch[m] && lotcnt[m] == 1
                        cd -= bc[m]
                    end
                    if purch[m2] && lotcnt[m2] == 0
                        cd += bc[m2]
                    end
                    sco = cd / r
                    if sco < bestsco
                        bestsco = sco; bkind = 1; bj = j; bm2 = m2
                    end
                end
                for u in 1:nT
                    u == tv && continue
                    dinv = Inf
                    if u > tv
                        for t in tv:(u - 1)
                            dinv = min(dinv, Iv[t])
                        end
                        dinv > 1e-9 || continue
                    end
                    hdel = u < tv ? (Hcum[j, tv] - Hcum[j, u]) : -(Hcum[j, u] - Hcum[j, tv])
                    m2e = mach[j, u]
                    newlot = m2e == 0
                    lo2 = newlot ? 1 : m2e
                    hi2 = newlot ? nM : m2e
                    for m2 in lo2:hi2
                        if newlot
                            (cap3[j, u, m2] && !forb[m2]) || continue
                        end
                        rc = caL[m2, u] - capload[m2, u] - (newlot ? st[j, u, m2] : 0.0)
                        re = emL[u] - emload[u] - (newlot ? se[j, u, m2] : 0.0)
                        (rc >= 0.0 && re >= 0.0) || continue
                        dm = min(q, dinv, BM[j, u, m2] - (newlot ? 0.0 : qty[j, u]))
                        if pt[j, u, m2] > 0.0
                            dm = min(dm, rc / pt[j, u, m2])
                        end
                        if pe[j, u, m2] > 0.0
                            dm = min(dm, re / pe[j, u, m2])
                        end
                        dm > 1e-9 || continue
                        full = dm >= q - 1e-9
                        dq = q
                        r = 0.0
                        if full
                            dq = q
                            r = min(wex, a * q + b)
                        else
                            a > 0.0 || continue
                            dq = min(dm, wex / a + 1e-9)
                            r = min(wex, a * dq)
                        end
                        r > 1e-12 || continue
                        cd = (pc[j, u, m2] - pc[j, tv, m]) * dq + hdel * dq
                        if newlot
                            cd += sc[j, u, m2]
                        end
                        if full
                            cd -= sc[j, tv, m]
                        end
                        bef = lotcnt[m]
                        aft = bef - (full ? 1 : 0) + ((newlot && m2 == m) ? 1 : 0)
                        if purch[m] && bef > 0 && aft == 0
                            cd -= bc[m]
                        end
                        if m2 != m && newlot && purch[m2] && lotcnt[m2] == 0
                            cd += bc[m2]
                        end
                        sco = cd / r
                        if sco < bestsco
                            bestsco = sco; bkind = 2; bj = j; bu = u; bm2 = m2; bdq = dq; bfull = full; bnew = newlot
                        end
                    end
                end
            end
            bkind == 0 && return false
            jb = bj; qb = qty[jb, tv]
            if bkind == 1
                mach[jb, tv] = bm2
            else
                if bfull
                    mach[jb, tv] = 0; qty[jb, tv] = 0.0
                else
                    qty[jb, tv] = qb - bdq
                end
                if bnew
                    mach[jb, bu] = bm2; qty[jb, bu] = bdq
                else
                    qty[jb, bu] += bdq
                end
            end
        end
        return false
    end

    function price_iter!(lam, mu, est, ps, forb, ub, dl)
        pim = zeros(nM)
        for m in 1:nM
            pim[m] = purch[m] ? bc[m] / max(1.0, est[m]) : 0.0
        end
        mach = zeros(Int, nJ, nT); qty = zeros(nJ, nT)
        L = 0.0
        for j in 1:nJ
            ok, fv = ww_item!(mach, qty, j, lam, mu, pim, forb)
            if !ok
                return (false, false, mach, qty)
            end
            L += fv
        end
        for m in 1:nM, t in 1:nT
            if isfinite(ca[m, t])
                L -= lam[m, t] * ca[m, t]
            end
        end
        for t in 1:nT
            if isfinite(em[t])
                L -= mu[t] * em[t]
            end
        end
        capload = zeros(nM, nT); emload = zeros(nT); lotcnt = zeros(Int, nM)
        loads!(capload, emload, lotcnt, mach, qty, 0)
        gn = 0.0
        for m in 1:nM, t in 1:nT
            if isfinite(ca[m, t])
                g = capload[m, t] - ca[m, t]
                if g > 0.0 || lam[m, t] > 0.0
                    gn += g * g
                end
            end
        end
        for t in 1:nT
            if isfinite(em[t])
                g = emload[t] - em[t]
                if g > 0.0 || mu[t] > 0.0
                    gn += g * g
                end
            end
        end
        for m in 1:nM
            if purch[m]
                est[m] = 0.7 * est[m] + 0.3 * max(1.0, Float64(lotcnt[m]))
            end
        end
        if !isfinite(ps[2]) || L > ps[2] + 1e-9 * max(1.0, abs(ps[2]))
            ps[2] = L; ps[3] = 0.0
        else
            ps[3] += 1.0
            if ps[3] >= 8.0
                ps[1] *= 0.5; ps[3] = 0.0
                if ps[1] < 0.005
                    ps[1] = 0.5
                end
            end
        end
        if gn > 1e-12
            target = isfinite(ub) ? ub : 1.2 * abs(L) + 1.0
            gap = max(target - L, 0.01 * abs(target) + 1e-6)
            stp = ps[1] * gap / gn
            for m in 1:nM, t in 1:nT
                if isfinite(ca[m, t])
                    lam[m, t] = max(0.0, lam[m, t] + stp * (capload[m, t] - ca[m, t]))
                end
            end
            for t in 1:nT
                if isfinite(em[t])
                    mu[t] = max(0.0, mu[t] + stp * (emload[t] - em[t]))
                end
            end
        end
        m2 = copy(mach); q2 = copy(qty)
        okr = repair!(m2, q2, forb, dl)
        return (true, okr, m2, q2)
    end

    function backward_greedy(forb)
        mach = zeros(Int, nJ, nT); qty = zeros(nJ, nT)
        capload = zeros(nM, nT); emload = zeros(nT)
        carry = zeros(nJ)
        for t in nT:-1:1
            for j in 1:nJ
                carry[j] += dem[j, t]
            end
            ord = sortperm(carry, rev = true)
            for j in ord
                carry[j] > 1e-12 || continue
                bm = 0; bq = 0.0; buse = Inf
                for m in 1:nM
                    (cap3[j, t, m] && !forb[m]) || continue
                    rc = caL[m, t] - capload[m, t] - st[j, t, m]
                    re = emL[t] - emload[t] - se[j, t, m]
                    (rc >= 0.0 && re >= 0.0) || continue
                    q = min(carry[j], BM[j, t, m])
                    if pt[j, t, m] > 0.0
                        q = min(q, rc / pt[j, t, m])
                    end
                    if pe[j, t, m] > 0.0
                        q = min(q, re / pe[j, t, m])
                    end
                    q > 1e-9 || continue
                    use = pe[j, t, m] * q + se[j, t, m]
                    if q > bq + 1e-9 || (abs(q - bq) <= 1e-9 && use < buse)
                        bm = m; bq = q; buse = use
                    end
                end
                if bm > 0
                    mach[j, t] = bm; qty[j, t] = bq
                    capload[bm, t] += pt[j, t, bm] * bq + st[j, t, bm]
                    emload[t] += pe[j, t, bm] * bq + se[j, t, bm]
                    carry[j] -= bq
                    if carry[j] < 1e-12
                        carry[j] = 0.0
                    end
                end
            end
        end
        ok = all(x -> x <= 1e-9, carry)
        return (ok, mach, qty)
    end

    function label_dp(j, capload, emload, lotcnt, forb)
        capq = zeros(nT, nM)
        cumcap = zeros(nT + 1)
        for t in 1:nT
            mx = 0.0
            for m in 1:nM
                (cap3[j, t, m] && !forb[m]) || continue
                rc = caL[m, t] - capload[m, t] - st[j, t, m]
                re = emL[t] - emload[t] - se[j, t, m]
                (rc >= 0.0 && re >= 0.0) || continue
                c = BM[j, t, m]
                if pt[j, t, m] > 0.0
                    c = min(c, rc / pt[j, t, m])
                end
                if pe[j, t, m] > 0.0
                    c = min(c, re / pe[j, t, m])
                end
                if c > 1e-9
                    capq[t, m] = c
                    mx = max(mx, c)
                end
            end
            cumcap[t + 1] = cumcap[t] + mx
        end
        K = 250
        Sm = Vector{Vector{Int}}(undef, nT)
        Sq = Vector{Vector{Float64}}(undef, nT)
        Sp = Vector{Vector{Int}}(undef, nT)
        pcar = [0.0]; pcost = [0.0]; pmask = UInt64[0]
        for t in nT:-1:1
            cc = Float64[]; co = Float64[]; mk = UInt64[]; pa = Int[]; mmv = Int[]; qq = Float64[]
            for li in eachindex(pcar)
                carry = pcar[li]
                base = pcost[li] + hc[j, t] * carry
                cr = carry + dem[j, t]
                push!(cc, cr); push!(co, base); push!(mk, pmask[li]); push!(pa, li); push!(mmv, 0); push!(qq, 0.0)
                if cr > 1e-9
                    for m in 1:nM
                        cq = capq[t, m]
                        cq > 0.0 || continue
                        q = min(cr, cq)
                        c = base + sc[j, t, m] + pc[j, t, m] * q
                        k2 = pmask[li]
                        if purch[m] && lotcnt[m] == 0
                            if m <= 64
                                bit = UInt64(1) << (m - 1)
                                if (k2 & bit) == 0
                                    c += bc[m]; k2 = k2 | bit
                                end
                            else
                                c += bc[m]
                            end
                        end
                        rest = cr - q
                        if rest < 1e-12
                            rest = 0.0
                        end
                        push!(cc, rest); push!(co, c); push!(mk, k2); push!(pa, li); push!(mmv, m); push!(qq, q)
                    end
                end
            end
            lim = cumcap[t] + 1e-9
            ord = collect(1:length(cc))
            sort!(ord, by = i -> (cc[i], co[i]))
            keep = Int[]
            bestc = Inf
            for i in ord
                cc[i] > lim && break
                if co[i] < bestc - 1e-9
                    push!(keep, i); bestc = co[i]
                end
            end
            isempty(keep) && return (false, Int[], Float64[])
            if length(keep) > K
                L = length(keep)
                sel = Int[]
                for k in 1:K
                    push!(sel, keep[1 + div((k - 1) * (L - 1), K - 1)])
                end
                keep = unique(sel)
            end
            Sm[t] = mmv[keep]; Sq[t] = qq[keep]; Sp[t] = pa[keep]
            pcar = cc[keep]; pcost = co[keep]; pmask = mk[keep]
        end
        bi = argmin(pcost)
        nm = zeros(Int, nT); nq = zeros(nT)
        idx = bi
        for t in 1:nT
            nm[t] = Sm[t][idx]; nq[t] = Sq[t][idx]; idx = Sp[t][idx]
        end
        return (true, nm, nq)
    end

    function seq_construct(order, forb)
        mach = zeros(Int, nJ, nT); qty = zeros(nJ, nT)
        capload = zeros(nM, nT); emload = zeros(nT); lotcnt = zeros(Int, nM)
        for j in order
            loads!(capload, emload, lotcnt, mach, qty, 0)
            ok, nm, nq = label_dp(j, capload, emload, lotcnt, forb)
            if !ok
                return (false, mach, qty)
            end
            for t in 1:nT
                mach[j, t] = nm[t]; qty[j, t] = nq[t]
            end
        end
        return (true, mach, qty)
    end

    forbN = falses(nM)
    lamR = zeros(nM, nT)
    muR = zeros(nT)
    estR = ones(nM)
    for mm in 1:nM
        estR[mm] = max(1.0, Float64(count(jj -> cap3[jj, 1, mm], 1:nJ)))
    end
    psR = [1.0, -Inf, 0.0]
    bestM = zeros(Int, nJ, nT)
    bestQ = zeros(nJ, nT)
    bestCost = Inf
    nIter = 0
    nRep = 0
    while time() < loop_deadline && nIter < 500
        nIter += 1
        okd, okr, mP, qP = price_iter!(lamR, muR, estR, psR, forbN, bestCost, hard_deadline)
        okd || break
        if okr
            nRep += 1
            cP = plan_cost(mP, qP)
            if cP < bestCost
                bestCost = cP; bestM = mP; bestQ = qP
            end
        end
    end
    if isfinite(bestCost)
        solv = build_vals(bestM, bestQ)
        if check_vals(solv)
            return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(vnames[i]) => solv[i] for i in 1:nV), "diagnostics" => Dict{String,Any}("source" => "price_dp_repair", "iters" => nIter, "repaired" => nRep, "cost" => bestCost))
        end
    end
    cands = Vector{Tuple{Float64,Matrix{Int},Matrix{Float64}}}()
    ordA = sortperm([sum(dem[jj, :]) for jj in 1:nJ], rev = true)
    okA, mA, qA = seq_construct(ordA, forbN)
    if okA
        push!(cands, (plan_cost(mA, qA), mA, qA))
    end
    okB, mB, qB = backward_greedy(forbN)
    if okB
        push!(cands, (plan_cost(mB, qB), mB, qB))
    end
    okC, mC, qC = seq_construct(collect(1:nJ), forbN)
    if okC
        push!(cands, (plan_cost(mC, qC), mC, qC))
    end
    sort!(cands, by = x -> x[1])
    for cnd in cands
        solv2 = build_vals(cnd[2], cnd[3])
        if check_vals(solv2)
            return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(vnames[i]) => solv2[i] for i in 1:nV), "diagnostics" => Dict{String,Any}("source" => "fallback", "iters" => nIter, "cost" => cnd[1]))
        end
    end
    solv3 = build_vals(bestM, bestQ)
    return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(vnames[i]) => solv3[i] for i in 1:nV), "diagnostics" => Dict{String,Any}("source" => "none_feasible", "iters" => nIter))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    dl = t_start + max(0.05, 0.86 * budget - 0.3)
    model = lr.original.model
    vnames = lr.original.variable_names
    nV = length(vnames)
    vidx = Dict{String,Int}()
    for i in 1:nV
        vidx[String(vnames[i])] = i
    end
    kind = zeros(Int, nV)
    a1 = zeros(Int, nV)
    a2 = zeros(Int, nV)
    a3 = zeros(Int, nV)
    for i in 1:nV
        p = split(String(vnames[i]), '_')
        if length(p) == 4 && (p[1] == "X" || p[1] == "Y")
            jj = tryparse(Int, p[2]); tt = tryparse(Int, p[3]); mm = tryparse(Int, p[4])
            if jj !== nothing && tt !== nothing && mm !== nothing && jj > 0 && tt > 0 && mm > 0
                kind[i] = p[1] == "X" ? 1 : 2
                a1[i] = jj; a2[i] = tt; a3[i] = mm
            end
        elseif length(p) == 3 && p[1] == "I"
            jj = tryparse(Int, p[2]); tt = tryparse(Int, p[3])
            if jj !== nothing && tt !== nothing && jj > 0 && tt > 0
                kind[i] = 3; a1[i] = jj; a2[i] = tt
            end
        elseif length(p) == 2 && p[1] == "P"
            mm = tryparse(Int, p[2])
            if mm !== nothing && mm > 0
                kind[i] = 4; a3[i] = mm
            end
        end
    end
    nJ = max(1, maximum(a1))
    nT = max(1, maximum(a2))
    nM = max(1, maximum(a3))
    Xi = zeros(Int, nJ, nT, nM)
    Yi = zeros(Int, nJ, nT, nM)
    Ii = zeros(Int, nJ, nT)
    Pi = zeros(Int, nM)
    for i in 1:nV
        if kind[i] == 1
            Xi[a1[i], a2[i], a3[i]] = i
        elseif kind[i] == 2
            Yi[a1[i], a2[i], a3[i]] = i
        elseif kind[i] == 3
            Ii[a1[i], a2[i]] = i
        elseif kind[i] == 4
            Pi[a3[i]] = i
        end
    end
    cap3 = falses(nJ, nT, nM)
    for jj in 1:nJ, tt in 1:nT, mm in 1:nM
        cap3[jj, tt, mm] = Xi[jj, tt, mm] > 0 && Yi[jj, tt, mm] > 0
    end
    purch = falses(nM)
    for mm in 1:nM
        purch[mm] = Pi[mm] > 0
    end
    sc = zeros(nJ, nT, nM)
    pc = zeros(nJ, nT, nM)
    hc = zeros(nJ, nT)
    bc = zeros(nM)
    objf = objective_function(model)
    objIdx = Int[]
    objCoef = Float64[]
    for (v, cv) in objf.terms
        ii = get(vidx, name(v), 0)
        ii > 0 || continue
        push!(objIdx, ii); push!(objCoef, Float64(cv))
        if kind[ii] == 1
            pc[a1[ii], a2[ii], a3[ii]] += cv
        elseif kind[ii] == 2
            sc[a1[ii], a2[ii], a3[ii]] += cv
        elseif kind[ii] == 3
            hc[a1[ii], a2[ii]] += cv
        elseif kind[ii] == 4
            bc[a3[ii]] += cv
        end
    end
    dem = zeros(nJ, nT)
    pt = zeros(nJ, nT, nM)
    st = zeros(nJ, nT, nM)
    pe = zeros(nJ, nT, nM)
    se = zeros(nJ, nT, nM)
    BM = fill(-1.0, nJ, nT, nM)
    ca = fill(Inf, nM, nT)
    em = fill(Inf, nT)
    rIdx = Vector{Vector{Int}}()
    rCoef = Vector{Vector{Float64}}()
    rLo = Float64[]
    rHi = Float64[]
    for (FF, SS) in list_of_constraint_types(model)
        FF == AffExpr || continue
        for cref in all_constraints(model, FF, SS)
            co = constraint_object(cref)
            fn = co.func
            sset = co.set
            lo_ = -Inf
            hi_ = Inf
            if hasproperty(sset, :value)
                lo_ = Float64(sset.value); hi_ = lo_
            else
                if hasproperty(sset, :lower); lo_ = Float64(sset.lower); end
                if hasproperty(sset, :upper); hi_ = Float64(sset.upper); end
            end
            cst = Float64(fn.constant)
            lo_ -= cst; hi_ -= cst
            ids = Int[]; cfs = Float64[]
            for (v, cv) in fn.terms
                ii = get(vidx, name(v), 0)
                if ii > 0
                    push!(ids, ii); push!(cfs, Float64(cv))
                end
            end
            push!(rIdx, ids); push!(rCoef, cfs); push!(rLo, lo_); push!(rHi, hi_)
            pp = split(name(cref), '_')
            if length(pp) == 3 && pp[1] == "balance"
                jj = tryparse(Int, pp[2]); tt = tryparse(Int, pp[3])
                if jj !== nothing && tt !== nothing && 1 <= jj <= nJ && 1 <= tt <= nT && isfinite(lo_)
                    dem[jj, tt] = lo_
                end
            elseif length(pp) == 3 && pp[1] == "capacity"
                mm = tryparse(Int, pp[2]); tt = tryparse(Int, pp[3])
                if mm !== nothing && tt !== nothing && 1 <= mm <= nM && 1 <= tt <= nT
                    ca[mm, tt] = hi_
                    for k in eachindex(ids)
                        ii = ids[k]
                        if kind[ii] == 1
                            pt[a1[ii], a2[ii], a3[ii]] = cfs[k]
                        elseif kind[ii] == 2
                            st[a1[ii], a2[ii], a3[ii]] = cfs[k]
                        end
                    end
                end
            elseif length(pp) == 2 && pp[1] == "emission"
                tt = tryparse(Int, pp[2])
                if tt !== nothing && 1 <= tt <= nT
                    em[tt] = hi_
                    for k in eachindex(ids)
                        ii = ids[k]
                        if kind[ii] == 1
                            pe[a1[ii], a2[ii], a3[ii]] = cfs[k]
                        elseif kind[ii] == 2
                            se[a1[ii], a2[ii], a3[ii]] = cfs[k]
                        end
                    end
                end
            elseif length(pp) == 4 && pp[1] == "bigM"
                jj = tryparse(Int, pp[2]); tt = tryparse(Int, pp[3]); mm = tryparse(Int, pp[4])
                if jj !== nothing && tt !== nothing && mm !== nothing && 1 <= jj <= nJ && 1 <= tt <= nT && 1 <= mm <= nM
                    cx = 0.0; cy = 0.0
                    for k in eachindex(ids)
                        ii = ids[k]
                        if kind[ii] == 1
                            cx += cfs[k]
                        elseif kind[ii] == 2
                            cy += cfs[k]
                        end
                    end
                    BM[jj, tt, mm] = cx > 0.0 ? max(0.0, (hi_ - cy) / cx) : Inf
                end
            end
        end
    end
    for jj in 1:nJ, tt in 1:nT, mm in 1:nM
        if BM[jj, tt, mm] < 0.0
            BM[jj, tt, mm] = Inf
        end
    end
    caL = fill(Inf, nM, nT)
    for mm in 1:nM, tt in 1:nT
        if isfinite(ca[mm, tt])
            caL[mm, tt] = ca[mm, tt] - 1e-7 * max(1.0, abs(ca[mm, tt]))
        end
    end
    emL = fill(Inf, nT)
    for tt in 1:nT
        if isfinite(em[tt])
            emL[tt] = em[tt] - 1e-7 * max(1.0, abs(em[tt]))
        end
    end
    Hcum = zeros(nJ, nT + 1)
    for jj in 1:nJ, tt in 1:nT
        Hcum[jj, tt + 1] = Hcum[jj, tt] + hc[jj, tt]
    end

    function plan_cost_o(mach, qty, openv)
        c = 0.0
        used = falses(nM)
        for j in 1:nJ
            inv = 0.0
            for t in 1:nT
                m = mach[j, t]
                if m > 0
                    c += sc[j, t, m] + pc[j, t, m] * qty[j, t]
                    used[m] = true
                    inv += qty[j, t]
                end
                inv -= dem[j, t]
                if inv > 0.0
                    c += hc[j, t] * inv
                end
            end
        end
        for m in 1:nM
            if purch[m] && (used[m] || openv[m])
                c += bc[m]
            end
        end
        return c
    end

    noOpen = falses(nM)
    plan_cost(mach, qty) = plan_cost_o(mach, qty, noOpen)

    function loads!(capload, emload, lotcnt, mach, qty, jx)
        fill!(capload, 0.0); fill!(emload, 0.0); fill!(lotcnt, 0)
        for j in 1:nJ
            j == jx && continue
            for t in 1:nT
                m = mach[j, t]
                if m > 0
                    q = qty[j, t]
                    capload[m, t] += pt[j, t, m] * q + st[j, t, m]
                    emload[t] += pe[j, t, m] * q + se[j, t, m]
                    lotcnt[m] += 1
                end
            end
        end
        return nothing
    end

    function build_vals(mach, qty)
        vals = zeros(nV)
        used = falses(nM)
        for j in 1:nJ, t in 1:nT
            m = mach[j, t]
            if m > 0 && Xi[j, t, m] > 0
                vals[Xi[j, t, m]] = max(qty[j, t], 0.0)
                vals[Yi[j, t, m]] = 1.0
                used[m] = true
            end
        end
        for j in 1:nJ
            inv = 0.0
            for t in 1:nT
                m = mach[j, t]
                inv += (m > 0 ? max(qty[j, t], 0.0) : 0.0) - dem[j, t]
                if Ii[j, t] > 0
                    vals[Ii[j, t]] = max(inv, 0.0)
                end
            end
        end
        for m in 1:nM
            if Pi[m] > 0
                vals[Pi[m]] = used[m] ? 1.0 : 0.0
            end
        end
        return vals
    end

    function check_vals(vals)
        for i in 1:nV
            x = vals[i]
            isfinite(x) || return false
            x >= -1e-9 || return false
            if kind[i] == 2 || kind[i] == 4
                (x == 0.0 || x == 1.0) || return false
            end
        end
        for r in eachindex(rIdx)
            ids = rIdx[r]; cfs = rCoef[r]
            s = 0.0
            for k in eachindex(ids)
                s += cfs[k] * vals[ids[k]]
            end
            lo = rLo[r]; hi = rHi[r]
            if isfinite(lo) && s < lo - 1e-7 - 1e-9 * abs(lo)
                return false
            end
            if isfinite(hi) && s > hi + 1e-7 + 1e-9 * abs(hi)
                return false
            end
        end
        return true
    end

    function obj_of(vals)
        s = Float64(objf.constant)
        for k in eachindex(objIdx)
            s += objCoef[k] * vals[objIdx[k]]
        end
        return s
    end

    function ww_item!(mach, qty, j, lam, mu, pim, forb)
        f = fill(Inf, nT + 1); f[nT + 1] = 0.0
        bk = zeros(Int, nT); bm = zeros(Int, nT); bq = zeros(nT)
        for s in nT:-1:1
            Q = 0.0; hold = 0.0
            for k in s:nT
                Q += dem[j, k]
                if k > s
                    hold += dem[j, k] * (Hcum[j, k] - Hcum[j, s])
                end
                if Q <= 1e-12
                    if f[k + 1] < f[s]
                        f[s] = f[k + 1]; bk[s] = k; bm[s] = 0; bq[s] = 0.0
                    end
                    continue
                end
                bestc = Inf; bestmm = 0
                for m in 1:nM
                    (cap3[j, s, m] && !forb[m]) || continue
                    Q <= BM[j, s, m] + 1e-9 || continue
                    pt[j, s, m] * Q + st[j, s, m] <= caL[m, s] || continue
                    pe[j, s, m] * Q + se[j, s, m] <= emL[s] || continue
                    c = sc[j, s, m] + lam[m, s] * st[j, s, m] + mu[s] * se[j, s, m] + pim[m] + (pc[j, s, m] + lam[m, s] * pt[j, s, m] + mu[s] * pe[j, s, m]) * Q
                    if c < bestc
                        bestc = c; bestmm = m
                    end
                end
                bestmm == 0 && break
                isfinite(f[k + 1]) || continue
                v = bestc + hold + f[k + 1]
                if v < f[s]
                    f[s] = v; bk[s] = k; bm[s] = bestmm; bq[s] = Q
                end
            end
        end
        isfinite(f[1]) || return (false, Inf)
        for t in 1:nT
            mach[j, t] = 0; qty[j, t] = 0.0
        end
        sp = 1
        while sp <= nT
            if bm[sp] > 0
                mach[j, sp] = bm[sp]; qty[j, sp] = bq[sp]
            end
            sp = bk[sp] + 1
        end
        return (true, f[1])
    end

    function repair!(mach, qty, forb, dl)
        for j in 1:nJ, t in 1:nT
            if mach[j, t] > 0 && qty[j, t] <= 1e-12
                mach[j, t] = 0
            end
            if mach[j, t] == 0
                qty[j, t] = 0.0
            end
        end
        capload = zeros(nM, nT); emload = zeros(nT); lotcnt = zeros(Int, nM)
        Iv = zeros(nT)
        maxit = 40 * nJ * nT + 200
        for it in 1:maxit
            if it % 50 == 0
                time() < dl || return false
            end
            loads!(capload, emload, lotcnt, mach, qty, 0)
            wtype = 0; wm = 0; wt = 0; wrel = 0.0; wex = 0.0
            for t in 1:nT
                ex = emload[t] - emL[t]
                if ex > 1e-9
                    rel = ex / max(1.0, abs(emL[t]))
                    if rel > wrel
                        wrel = rel; wtype = 2; wt = t; wm = 0; wex = ex
                    end
                end
                for m in 1:nM
                    ex2 = capload[m, t] - caL[m, t]
                    if ex2 > 1e-9
                        rel2 = ex2 / max(1.0, abs(caL[m, t]))
                        if rel2 > wrel
                            wrel = rel2; wtype = 1; wt = t; wm = m; wex = ex2
                        end
                    end
                end
            end
            if wtype == 0
                for j in 1:nJ
                    inv = 0.0
                    for t in 1:nT
                        inv += (mach[j, t] > 0 ? qty[j, t] : 0.0) - dem[j, t]
                        inv < -1e-7 && return false
                    end
                end
                return true
            end
            tv = wt
            bestsco = Inf; bkind = 0; bj = 0; bu = 0; bm2 = 0; bdq = 0.0; bfull = false; bnew = false
            for j in 1:nJ
                m = mach[j, tv]
                m == 0 && continue
                (wtype == 1 && m != wm) && continue
                q = qty[j, tv]
                a = wtype == 1 ? pt[j, tv, m] : pe[j, tv, m]
                b = wtype == 1 ? st[j, tv, m] : se[j, tv, m]
                inv = 0.0
                for t in 1:nT
                    inv += (mach[j, t] > 0 ? qty[j, t] : 0.0) - dem[j, t]
                    Iv[t] = inv
                end
                for m2 in 1:nM
                    (m2 != m && cap3[j, tv, m2] && !forb[m2]) || continue
                    q <= BM[j, tv, m2] + 1e-9 || continue
                    use2 = pt[j, tv, m2] * q + st[j, tv, m2]
                    capload[m2, tv] + use2 <= caL[m2, tv] || continue
                    de = (pe[j, tv, m2] * q + se[j, tv, m2]) - (pe[j, tv, m] * q + se[j, tv, m])
                    r = 0.0
                    if wtype == 1
                        if de > 0.0 && emload[tv] + de > emL[tv]
                            continue
                        end
                        r = min(wex, pt[j, tv, m] * q + st[j, tv, m])
                    else
                        de < -1e-12 || continue
                        r = min(wex, -de)
                    end
                    r > 1e-12 || continue
                    cd = sc[j, tv, m2] - sc[j, tv, m] + (pc[j, tv, m2] - pc[j, tv, m]) * q
                    if purch[m] && lotcnt[m] == 1
                        cd -= bc[m]
                    end
                    if purch[m2] && lotcnt[m2] == 0
                        cd += bc[m2]
                    end
                    sco = cd / r
                    if sco < bestsco
                        bestsco = sco; bkind = 1; bj = j; bm2 = m2
                    end
                end
                for u in 1:nT
                    u == tv && continue
                    dinv = Inf
                    if u > tv
                        for t in tv:(u - 1)
                            dinv = min(dinv, Iv[t])
                        end
                        dinv > 1e-9 || continue
                    end
                    hdel = u < tv ? (Hcum[j, tv] - Hcum[j, u]) : -(Hcum[j, u] - Hcum[j, tv])
                    m2e = mach[j, u]
                    newlot = m2e == 0
                    lo2 = newlot ? 1 : m2e
                    hi2 = newlot ? nM : m2e
                    for m2 in lo2:hi2
                        if newlot
                            (cap3[j, u, m2] && !forb[m2]) || continue
                        end
                        rc = caL[m2, u] - capload[m2, u] - (newlot ? st[j, u, m2] : 0.0)
                        re = emL[u] - emload[u] - (newlot ? se[j, u, m2] : 0.0)
                        (rc >= 0.0 && re >= 0.0) || continue
                        dm = min(q, dinv, BM[j, u, m2] - (newlot ? 0.0 : qty[j, u]))
                        if pt[j, u, m2] > 0.0
                            dm = min(dm, rc / pt[j, u, m2])
                        end
                        if pe[j, u, m2] > 0.0
                            dm = min(dm, re / pe[j, u, m2])
                        end
                        dm > 1e-9 || continue
                        full = dm >= q - 1e-9
                        dq = q
                        r = 0.0
                        if full
                            dq = q
                            r = min(wex, a * q + b)
                        else
                            a > 0.0 || continue
                            dq = min(dm, wex / a + 1e-9)
                            r = min(wex, a * dq)
                        end
                        r > 1e-12 || continue
                        cd = (pc[j, u, m2] - pc[j, tv, m]) * dq + hdel * dq
                        if newlot
                            cd += sc[j, u, m2]
                        end
                        if full
                            cd -= sc[j, tv, m]
                        end
                        bef = lotcnt[m]
                        aft = bef - (full ? 1 : 0) + ((newlot && m2 == m) ? 1 : 0)
                        if purch[m] && bef > 0 && aft == 0
                            cd -= bc[m]
                        end
                        if m2 != m && newlot && purch[m2] && lotcnt[m2] == 0
                            cd += bc[m2]
                        end
                        sco = cd / r
                        if sco < bestsco
                            bestsco = sco; bkind = 2; bj = j; bu = u; bm2 = m2; bdq = dq; bfull = full; bnew = newlot
                        end
                    end
                end
            end
            bkind == 0 && return false
            jb = bj; qb = qty[jb, tv]
            if bkind == 1
                mach[jb, tv] = bm2
            else
                if bfull
                    mach[jb, tv] = 0; qty[jb, tv] = 0.0
                else
                    qty[jb, tv] = qb - bdq
                end
                if bnew
                    mach[jb, bu] = bm2; qty[jb, bu] = bdq
                else
                    qty[jb, bu] += bdq
                end
            end
        end
        return false
    end

    function price_iter!(lam, mu, est, ps, forb, ub, dl)
        pim = zeros(nM)
        for m in 1:nM
            pim[m] = purch[m] ? bc[m] / max(1.0, est[m]) : 0.0
        end
        mach = zeros(Int, nJ, nT); qty = zeros(nJ, nT)
        L = 0.0
        for j in 1:nJ
            ok, fv = ww_item!(mach, qty, j, lam, mu, pim, forb)
            if !ok
                return (false, false, mach, qty)
            end
            L += fv
        end
        for m in 1:nM, t in 1:nT
            if isfinite(ca[m, t])
                L -= lam[m, t] * ca[m, t]
            end
        end
        for t in 1:nT
            if isfinite(em[t])
                L -= mu[t] * em[t]
            end
        end
        capload = zeros(nM, nT); emload = zeros(nT); lotcnt = zeros(Int, nM)
        loads!(capload, emload, lotcnt, mach, qty, 0)
        gn = 0.0
        for m in 1:nM, t in 1:nT
            if isfinite(ca[m, t])
                g = capload[m, t] - ca[m, t]
                if g > 0.0 || lam[m, t] > 0.0
                    gn += g * g
                end
            end
        end
        for t in 1:nT
            if isfinite(em[t])
                g = emload[t] - em[t]
                if g > 0.0 || mu[t] > 0.0
                    gn += g * g
                end
            end
        end
        for m in 1:nM
            if purch[m]
                est[m] = 0.7 * est[m] + 0.3 * max(1.0, Float64(lotcnt[m]))
            end
        end
        if !isfinite(ps[2]) || L > ps[2] + 1e-9 * max(1.0, abs(ps[2]))
            ps[2] = L; ps[3] = 0.0
        else
            ps[3] += 1.0
            if ps[3] >= 8.0
                ps[1] *= 0.5; ps[3] = 0.0
                if ps[1] < 0.005
                    ps[1] = 0.5
                end
            end
        end
        if gn > 1e-12
            target = isfinite(ub) ? ub : 1.2 * abs(L) + 1.0
            gap = max(target - L, 0.01 * abs(target) + 1e-6)
            stp = ps[1] * gap / gn
            for m in 1:nM, t in 1:nT
                if isfinite(ca[m, t])
                    lam[m, t] = max(0.0, lam[m, t] + stp * (capload[m, t] - ca[m, t]))
                end
            end
            for t in 1:nT
                if isfinite(em[t])
                    mu[t] = max(0.0, mu[t] + stp * (emload[t] - em[t]))
                end
            end
        end
        m2 = copy(mach); q2 = copy(qty)
        okr = repair!(m2, q2, forb, dl)
        return (true, okr, m2, q2)
    end

    function label_dp(j, capload, emload, lotcnt, forb)
        capq = zeros(nT, nM)
        cumcap = zeros(nT + 1)
        for t in 1:nT
            mx = 0.0
            for m in 1:nM
                (cap3[j, t, m] && !forb[m]) || continue
                rc = caL[m, t] - capload[m, t] - st[j, t, m]
                re = emL[t] - emload[t] - se[j, t, m]
                (rc >= 0.0 && re >= 0.0) || continue
                c = BM[j, t, m]
                if pt[j, t, m] > 0.0
                    c = min(c, rc / pt[j, t, m])
                end
                if pe[j, t, m] > 0.0
                    c = min(c, re / pe[j, t, m])
                end
                if c > 1e-9
                    capq[t, m] = c
                    mx = max(mx, c)
                end
            end
            cumcap[t + 1] = cumcap[t] + mx
        end
        K = 250
        Sm = Vector{Vector{Int}}(undef, nT)
        Sq = Vector{Vector{Float64}}(undef, nT)
        Sp = Vector{Vector{Int}}(undef, nT)
        pcar = [0.0]; pcost = [0.0]; pmask = UInt64[0]
        for t in nT:-1:1
            cc = Float64[]; co = Float64[]; mk = UInt64[]; pa = Int[]; mmv = Int[]; qq = Float64[]
            for li in eachindex(pcar)
                carry = pcar[li]
                base = pcost[li] + hc[j, t] * carry
                cr = carry + dem[j, t]
                push!(cc, cr); push!(co, base); push!(mk, pmask[li]); push!(pa, li); push!(mmv, 0); push!(qq, 0.0)
                if cr > 1e-9
                    for m in 1:nM
                        cq = capq[t, m]
                        cq > 0.0 || continue
                        q = min(cr, cq)
                        c = base + sc[j, t, m] + pc[j, t, m] * q
                        k2 = pmask[li]
                        if purch[m] && lotcnt[m] == 0
                            if m <= 64
                                bit = UInt64(1) << (m - 1)
                                if (k2 & bit) == 0
                                    c += bc[m]; k2 = k2 | bit
                                end
                            else
                                c += bc[m]
                            end
                        end
                        rest = cr - q
                        if rest < 1e-12
                            rest = 0.0
                        end
                        push!(cc, rest); push!(co, c); push!(mk, k2); push!(pa, li); push!(mmv, m); push!(qq, q)
                    end
                end
            end
            lim = cumcap[t] + 1e-9
            ord = collect(1:length(cc))
            sort!(ord, by = i -> (cc[i], co[i]))
            keep = Int[]
            bestc = Inf
            for i in ord
                cc[i] > lim && break
                if co[i] < bestc - 1e-9
                    push!(keep, i); bestc = co[i]
                end
            end
            isempty(keep) && return (false, Int[], Float64[])
            if length(keep) > K
                L = length(keep)
                sel = Int[]
                for k in 1:K
                    push!(sel, keep[1 + div((k - 1) * (L - 1), K - 1)])
                end
                keep = unique(sel)
            end
            Sm[t] = mmv[keep]; Sq[t] = qq[keep]; Sp[t] = pa[keep]
            pcar = cc[keep]; pcost = co[keep]; pmask = mk[keep]
        end
        bi = argmin(pcost)
        nm = zeros(Int, nT); nq = zeros(nT)
        idx = bi
        for t in 1:nT
            nm[t] = Sm[t][idx]; nq[t] = Sq[t][idx]; idx = Sp[t][idx]
        end
        return (true, nm, nq)
    end

    function coord_descent!(mach, qty, forb, dl2, maxpass, openv)
        cur = plan_cost_o(mach, qty, openv)
        capload = zeros(nM, nT); emload = zeros(nT); lotcnt = zeros(Int, nM)
        oldm = zeros(Int, nT); oldq = zeros(nT)
        improved = true
        passes = 0
        while improved && passes < maxpass && time() < dl2
            improved = false
            passes += 1
            for j in 1:nJ
                time() < dl2 || break
                loads!(capload, emload, lotcnt, mach, qty, j)
                for m in 1:nM
                    if openv[m] && lotcnt[m] == 0
                        lotcnt[m] = 1
                    end
                end
                ok, nm, nq = label_dp(j, capload, emload, lotcnt, forb)
                ok || continue
                for t in 1:nT
                    oldm[t] = mach[j, t]; oldq[t] = qty[j, t]
                    mach[j, t] = nm[t]; qty[j, t] = nq[t]
                end
                c = plan_cost_o(mach, qty, openv)
                if c < cur - 1e-7 * max(1.0, abs(cur))
                    cur = c
                    improved = true
                else
                    for t in 1:nT
                        mach[j, t] = oldm[t]; qty[j, t] = oldq[t]
                    end
                end
            end
        end
        return cur
    end

    fsv = zeros(nV)
    for i in 1:nV
        fsv[i] = Float64(get(feasible_solution, vnames[i], 0.0))
    end
    objFS = obj_of(fsv)
    curM0 = zeros(Int, nJ, nT)
    curQ0 = zeros(nJ, nT)
    for jj in 1:nJ, tt in 1:nT, mm in 1:nM
        yi = Yi[jj, tt, mm]; xi = Xi[jj, tt, mm]
        if yi > 0 && xi > 0 && curM0[jj, tt] == 0 && fsv[yi] > 0.5 && fsv[xi] > 1e-12
            curM0[jj, tt] = mm; curQ0[jj, tt] = fsv[xi]
        end
    end
    forbN = falses(nM)
    bestM = curM0
    bestQ = curQ0
    if time() < dl
        coord_descent!(bestM, bestQ, forbN, dl, 30, noOpen)
    end
    bestCost = plan_cost(bestM, bestQ)
    nDrop = 0
    if time() < dl
        usedB = falses(nM)
        for jj in 1:nJ, tt in 1:nT
            if bestM[jj, tt] > 0
                usedB[bestM[jj, tt]] = true
            end
        end
        mlist = [mm for mm in 1:nM if purch[mm] && usedB[mm]]
        sort!(mlist, by = mm -> -bc[mm])
        for m0 in mlist
            time() < dl || break
            forbD = falses(nM); forbD[m0] = true
            mD = copy(bestM); qD = copy(bestQ)
            items = [jj for jj in 1:nJ if any(tt -> mD[jj, tt] == m0, 1:nT)]
            for jj in items, tt in 1:nT
                mD[jj, tt] = 0; qD[jj, tt] = 0.0
            end
            sort!(items, by = jj -> -sum(dem[jj, :]))
            okD = true
            capD = zeros(nM, nT); emD = zeros(nT); lcD = zeros(Int, nM)
            for jj in items
                loads!(capD, emD, lcD, mD, qD, 0)
                okj, nmj, nqj = label_dp(jj, capD, emD, lcD, forbD)
                if !okj
                    okD = false
                    break
                end
                for tt in 1:nT
                    mD[jj, tt] = nmj[tt]; qD[jj, tt] = nqj[tt]
                end
            end
            okD || continue
            coord_descent!(mD, qD, forbD, dl, 30, noOpen)
            cD = plan_cost(mD, qD)
            if cD < bestCost - 1e-9 * max(1.0, abs(bestCost))
                bestCost = cD; bestM = mD; bestQ = qD; nDrop += 1
            end
        end
    end
    nOpen = 0
    if time() < dl
        usedO = falses(nM)
        for jj in 1:nJ, tt in 1:nT
            if bestM[jj, tt] > 0
                usedO[bestM[jj, tt]] = true
            end
        end
        for m0 in 1:nM
            (purch[m0] && !usedO[m0]) || continue
            time() < dl || break
            openv = falses(nM); openv[m0] = true
            mO = copy(bestM); qO = copy(bestQ)
            coord_descent!(mO, qO, forbN, dl, 30, openv)
            coord_descent!(mO, qO, forbN, dl, 30, noOpen)
            cO = plan_cost(mO, qO)
            if cO < bestCost - 1e-9 * max(1.0, abs(bestCost))
                bestCost = cO; bestM = mO; bestQ = qO; nOpen += 1
            end
        end
    end
    priceDl = time() + 0.25 * max(0.0, dl - time())
    lamI = zeros(nM, nT)
    muI = zeros(nT)
    estI = ones(nM)
    cI = zeros(nM, nT); eI = zeros(nT); lcI = zeros(Int, nM)
    loads!(cI, eI, lcI, bestM, bestQ, 0)
    for mm in 1:nM
        estI[mm] = max(1.0, Float64(lcI[mm]))
    end
    psI = [1.0, -Inf, 0.0]
    nIt = 0
    nAcc = 0
    lastRep = -1.0
    while time() < priceDl
        nIt += 1
        okd, okr, mP, qP = price_iter!(lamI, muI, estI, psI, forbN, bestCost, priceDl)
        okd || break
        if okr && time() < priceDl
            cR = plan_cost(mP, qP)
            if abs(cR - lastRep) > 1e-9 * max(1.0, abs(cR))
                lastRep = cR
                coord_descent!(mP, qP, forbN, priceDl, 30, noOpen)
                cP = plan_cost(mP, qP)
                if cP < bestCost - 1e-9 * max(1.0, abs(bestCost))
                    bestCost = cP; bestM = mP; bestQ = qP; nAcc += 1
                end
            end
        end
    end
    rs = Ref{UInt64}(0x2545F4914F6CDD1D)
    function rnd(n::Int)
        rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rs[] >> 33) % UInt64(max(n, 1))) + 1
    end
    curM = copy(bestM); curQ = copy(bestQ); curC = bestCost
    lnsStart = time(); lnsSpan = max(1e-3, dl - lnsStart)
    noImp = 0; nL = 0; nLacc = 0; nLbest = 0
    capL = zeros(nM, nT); emLd = zeros(nT); lcL = zeros(Int, nM)
    inSel = falses(nJ)
    while time() < dl && nJ >= 2
        nL += 1
        frac = min(1.0, (time() - lnsStart) / lnsSpan)
        k = min(nJ, 2 + (nL % 3))
        mode = nL % 4
        cand = Int[]
        chosen = Int[]
        fill!(inSel, false)
        if mode == 1
            t0 = rnd(nT)
            for j in 1:nJ
                if curM[j, t0] > 0 || (t0 < nT && curM[j, t0 + 1] > 0)
                    push!(cand, j)
                end
            end
        elseif mode == 2
            j0 = rnd(nJ)
            push!(chosen, j0); inSel[j0] = true
            for j in 1:nJ
                j == j0 && continue
                for t in 1:nT
                    if curM[j0, t] > 0 && curM[j, t] == curM[j0, t]
                        push!(cand, j)
                        break
                    end
                end
            end
        elseif mode == 3
            m0 = rnd(nM)
            for j in 1:nJ
                if any(t -> curM[j, t] == m0, 1:nT)
                    push!(cand, j)
                end
            end
        end
        for i in length(cand):-1:2
            r = rnd(i)
            cand[i], cand[r] = cand[r], cand[i]
        end
        for j in cand
            length(chosen) >= k && break
            if !inSel[j]
                push!(chosen, j); inSel[j] = true
            end
        end
        guard = 0
        while length(chosen) < k && guard < 20 * nJ
            guard += 1
            j = rnd(nJ)
            if !inSel[j]
                push!(chosen, j); inSel[j] = true
            end
        end
        for i in length(chosen):-1:2
            r = rnd(i)
            chosen[i], chosen[r] = chosen[r], chosen[i]
        end
        mT = copy(curM); qT = copy(curQ)
        for j in chosen, t in 1:nT
            mT[j, t] = 0; qT[j, t] = 0.0
        end
        okI = true
        for j in chosen
            loads!(capL, emLd, lcL, mT, qT, 0)
            okj, nmj, nqj = label_dp(j, capL, emLd, lcL, forbN)
            if !okj
                okI = false
                break
            end
            for t in 1:nT
                mT[j, t] = nmj[t]; qT[j, t] = nqj[t]
            end
        end
        okI || continue
        time() < dl || break
        coord_descent!(mT, qT, forbN, dl, 2, noOpen)
        c = plan_cost(mT, qT)
        thr = 0.006 * (1.0 - frac) * bestCost
        if c <= curC + thr
            curM = mT; curQ = qT; curC = c; nLacc += 1
        end
        if c < bestCost - 1e-9 * max(1.0, abs(bestCost))
            bestCost = c; bestM = copy(mT); bestQ = copy(qT); nLbest += 1; noImp = 0
        else
            noImp += 1
            if noImp >= 120
                curM = copy(bestM); curQ = copy(bestQ); curC = bestCost; noImp = 0
            end
        end
    end
    solv = build_vals(bestM, bestQ)
    if check_vals(solv)
        objN = obj_of(solv)
        if objN < objFS - 1e-9 * max(1.0, abs(objFS))
            return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(vnames[i]) => solv[i] for i in 1:nV), "diagnostics" => Dict{String,Any}("price_iters" => nIt, "accepted" => nAcc, "drops" => nDrop, "opens" => nOpen, "lns_iters" => nL, "lns_best" => nLbest, "obj" => objN, "start_obj" => objFS))
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution), "diagnostics" => Dict{String,Any}("price_iters" => nIt, "lns_iters" => nL, "improved" => false))
end
