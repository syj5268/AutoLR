function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    tend = t0 + max(0.3, 0.25 * budget)
    model = lr.original.model
    vnames = [String(nm) for nm in lr.original.variable_names]
    parsed = [split(nm, "_") for nm in vnames]
    nJ = maximum(vcat(0, [parse(Int, p[2]) for p in parsed if (p[1] == "X" || p[1] == "Y" || p[1] == "I") && length(p) >= 3]))
    nT = maximum(vcat(0, [parse(Int, p[3]) for p in parsed if (p[1] == "X" || p[1] == "Y" || p[1] == "I") && length(p) >= 3]))
    nM = maximum(vcat(0, [parse(Int, p[4]) for p in parsed if (p[1] == "X" || p[1] == "Y") && length(p) == 4], [parse(Int, p[2]) for p in parsed if p[1] == "P" && length(p) == 2]))
    capable = falses(nJ, nM)
    purch = falses(nM)
    for p in parsed
        if p[1] == "X" && length(p) == 4
            capable[parse(Int, p[2]), parse(Int, p[4])] = true
        elseif p[1] == "P" && length(p) == 2
            purch[parse(Int, p[2])] = true
        end
    end
    sc = zeros(nJ, nT, nM); pc = zeros(nJ, nT, nM); st = zeros(nJ, nT, nM); pt = zeros(nJ, nT, nM)
    se = zeros(nJ, nT, nM); pe = zeros(nJ, nT, nM); BM = zeros(nJ, nT, nM)
    hc = zeros(nJ, nT); d = zeros(nJ, nT); bc = zeros(nM)
    ca = fill(Inf, nM, nT); em = fill(Inf, nT)
    objf = objective_function(model)
    for (v, c) in objf.terms
        p = split(name(v), "_")
        if (p[1] == "X" || p[1] == "Y") && length(p) == 4
            jj = parse(Int, p[2]); tt = parse(Int, p[3]); mm = parse(Int, p[4])
            if p[1] == "X"
                pc[jj, tt, mm] = c
            else
                sc[jj, tt, mm] = c
            end
        elseif p[1] == "I" && length(p) == 3
            hc[parse(Int, p[2]), parse(Int, p[3])] = c
        elseif p[1] == "P" && length(p) == 2
            bc[parse(Int, p[2])] = c
        end
    end
    for (FF, SS) in list_of_constraint_types(model)
        FF == AffExpr || continue
        for cref in all_constraints(model, FF, SS)
            pp = split(name(cref), "_")
            if pp[1] == "capacity" && length(pp) == 3
                mm = parse(Int, pp[2]); tt = parse(Int, pp[3])
                (mm <= nM && tt <= nT) || continue
                ca[mm, tt] = normalized_rhs(cref)
                for (v, c) in constraint_object(cref).func.terms
                    q = split(name(v), "_")
                    length(q) == 4 || continue
                    jj = parse(Int, q[2])
                    if q[1] == "X"
                        pt[jj, tt, mm] = c
                    elseif q[1] == "Y"
                        st[jj, tt, mm] = c
                    end
                end
            elseif pp[1] == "emission" && length(pp) == 2
                tt = parse(Int, pp[2])
                tt <= nT || continue
                em[tt] = normalized_rhs(cref)
                for (v, c) in constraint_object(cref).func.terms
                    q = split(name(v), "_")
                    length(q) == 4 || continue
                    jj = parse(Int, q[2]); mm = parse(Int, q[4])
                    if q[1] == "X"
                        pe[jj, tt, mm] = c
                    elseif q[1] == "Y"
                        se[jj, tt, mm] = c
                    end
                end
            elseif pp[1] == "bigM" && length(pp) == 4
                jj = parse(Int, pp[2]); tt = parse(Int, pp[3]); mm = parse(Int, pp[4])
                for (v, c) in constraint_object(cref).func.terms
                    q = split(name(v), "_")
                    if q[1] == "Y"
                        BM[jj, tt, mm] = -c
                    end
                end
            elseif pp[1] == "balance" && length(pp) == 3
                d[parse(Int, pp[2]), parse(Int, pp[3])] = normalized_rhs(cref)
            end
        end
    end
    TOL = 1e-6
    dem = [sum(d[j, :]) for j in 1:nJ]
    ncap = [count(capable[j, :]) for j in 1:nJ]
    function usage_excl(um, uq, excl)
        capU = zeros(nM, nT); emU = zeros(nT)
        for j in 1:nJ
            excl[j] && continue
            for t in 1:nT
                m = um[j, t]
                if m > 0
                    q = uq[j, t]
                    capU[m, t] += pt[j, t, m] * q + st[j, t, m]
                    emU[t] += pe[j, t, m] * q + se[j, t, m]
                end
            end
        end
        return capU, emU
    end
    function build_maxq(j, capU, emU, Popen)
        mq = fill(-1.0, nT, nM)
        for m in 1:nM
            capable[j, m] || continue
            (purch[m] && !Popen[m]) && continue
            for t in 1:nT
                b = BM[j, t, m]
                b > 1e-9 || continue
                rc = ca[m, t] - capU[m, t] - st[j, t, m] - TOL
                re = em[t] - emU[t] - se[j, t, m] - TOL
                (rc >= 0.0 && re >= 0.0) || continue
                q = b
                if pt[j, t, m] > 1e-12
                    q = min(q, rc / pt[j, t, m])
                end
                if pe[j, t, m] > 1e-12
                    q = min(q, re / pe[j, t, m])
                end
                if q > 1e-9
                    mq[t, m] = q
                end
            end
        end
        return mq
    end
    function item_dp(j, mq, cs, cu)
        dd = [d[j, t] for t in 1:nT]
        mc = [maximum(mq[t, :]) for t in 1:nT]
        for t in nT:-1:2
            lim = max(mc[t], 0.0)
            if dd[t] > lim
                dd[t - 1] += dd[t] - lim
                dd[t] = lim
            end
        end
        if dd[1] > max(mc[1], 0.0)
            return (false, zeros(Int, nT), zeros(nT))
        end
        gmax = maximum(mq)
        F = fill(Inf, nT + 1); F[1] = 0.0
        ps = zeros(Int, nT + 1); pm = zeros(Int, nT + 1)
        for e in 1:nT
            if dd[e] <= 1e-12 && F[e] < F[e + 1]
                F[e + 1] = F[e]; ps[e + 1] = 0; pm[e + 1] = 0
            end
            D = 0.0; H = 0.0
            for s in e:-1:1
                H += hc[j, s] * D
                D += dd[s]
                D > gmax && break
                Fs = F[s]
                Fs < Inf || continue
                for m in 1:nM
                    q = mq[s, m]
                    (q > 0.0 && D <= q) || continue
                    c = Fs + cs[s, m] + cu[s, m] * D + H
                    if c < F[e + 1]
                        F[e + 1] = c; ps[e + 1] = s; pm[e + 1] = m
                    end
                end
            end
        end
        if !(F[nT + 1] < Inf)
            return (false, zeros(Int, nT), zeros(nT))
        end
        mv_ = zeros(Int, nT); qv_ = zeros(nT)
        ee = nT
        while ee >= 1
            s = ps[ee + 1]
            if s == 0
                ee -= 1
            else
                D = 0.0
                for k in ee:-1:s
                    D += dd[k]
                end
                mv_[s] = pm[ee + 1]; qv_[s] = D
                ee = s - 1
            end
        end
        return (true, mv_, qv_)
    end
    function item_cost(j, mv, qv)
        c = 0.0; cum = 0.0
        for t in 1:nT
            m = mv[t]
            if m > 0
                c += sc[j, t, m] + pc[j, t, m] * qv[t]
                cum += qv[t]
            end
            cum -= d[j, t]
            if cum > 0.0
                c += hc[j, t] * cum
            end
        end
        return c
    end
    function plan_feasible(fm, fq)
        capU, emU = usage_excl(fm, fq, falses(nJ))
        for m in 1:nM, t in 1:nT
            if capU[m, t] > ca[m, t] + 1e-7
                return false
            end
        end
        for t in 1:nT
            if emU[t] > em[t] + 1e-7
                return false
            end
        end
        for j in 1:nJ
            cum = 0.0
            for t in 1:nT
                m = fm[j, t]
                if m > 0
                    (capable[j, m] && fq[j, t] >= 0.0 && fq[j, t] <= BM[j, t, m] + 1e-9) || return false
                    cum += fq[j, t]
                elseif fq[j, t] != 0.0
                    return false
                end
                cum -= d[j, t]
                if cum < -1e-6
                    return false
                end
            end
        end
        return true
    end
    function build_out(om, oq, oP)
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for j in 1:nJ
            cum = 0.0
            for t in 1:nT
                m = om[j, t]
                if m > 0
                    vals["Y_$(j)_$(t)_$(m)"] = 1.0
                    vals["X_$(j)_$(t)_$(m)"] = oq[j, t]
                    cum += oq[j, t]
                end
                cum -= d[j, t]
                vals["I_$(j)_$(t)"] = max(cum, 0.0)
            end
        end
        for m in 1:nM
            if purch[m]
                usedm = any(==(m), om)
                vals["P_$(m)"] = (usedm || oP[m]) ? 1.0 : 0.0
            end
        end
        return vals
    end
    function priced(j, lamU, muU, piU)
        cs = zeros(nT, nM); cu = zeros(nT, nM)
        for t in 1:nT, m in 1:nM
            cs[t, m] = sc[j, t, m] + lamU[m, t] * st[j, t, m] + muU[t] * se[j, t, m] + (purch[m] ? piU[m] : 0.0)
            cu[t, m] = pc[j, t, m] + lamU[m, t] * pt[j, t, m] + muU[t] * pe[j, t, m]
        end
        return cs, cu
    end
    function total_cost(tm, tq)
        s_ = 0.0
        for j in 1:nJ
            s_ += item_cost(j, tm[j, :], tq[j, :])
        end
        for m in 1:nM
            if purch[m] && any(==(m), tm)
                s_ += bc[m]
            end
        end
        return s_
    end
    allopen = trues(nM)
    function seq_insert(sm, sq, removed, order, lamU, muU, piU)
        for j in order
            removed[j] || continue
            capU, emU = usage_excl(sm, sq, removed)
            mq = build_maxq(j, capU, emU, allopen)
            cs, cu = priced(j, lamU, muU, piU)
            ok, mv, qv = item_dp(j, mq, cs, cu)
            ok || return false
            sm[j, :] = mv; sq[j, :] = qv; removed[j] = false
        end
        return true
    end
    function repair_plan(m0, q0, lamU, muU, piU, order)
        rm_ = copy(m0); rq_ = copy(q0)
        removed = falses(nJ)
        while true
            capU, emU = usage_excl(rm_, rq_, removed)
            cv = capU .> ca
            ev = emU .> em
            (any(cv) || any(ev)) || break
            bj = 0; bv = 0.0
            for j in 1:nJ
                removed[j] && continue
                v = 0.0
                for t in 1:nT
                    m = rm_[j, t]
                    m > 0 || continue
                    if cv[m, t]
                        v += (pt[j, t, m] * rq_[j, t] + st[j, t, m]) / max(ca[m, t], 1.0)
                    end
                    if ev[t]
                        v += (pe[j, t, m] * rq_[j, t] + se[j, t, m]) / max(em[t], 1.0)
                    end
                end
                if v > bv
                    bv = v; bj = j
                end
            end
            bj == 0 && break
            removed[bj] = true
        end
        ok = seq_insert(rm_, rq_, removed, order, lamU, muU, piU)
        return ok, rm_, rq_
    end
    function greedy(order, mode, lamU, muU)
        gm = zeros(Int, nJ, nT); gq = zeros(nJ, nT)
        capU = zeros(nM, nT); emU = zeros(nT); carry = zeros(nJ)
        for t in nT:-1:1
            for j in order
                R = d[j, t] + carry[j]; carry[j] = 0.0
                R > 1e-12 || continue
                bm = 0; bs = Inf; bq = 0.0; bfull = false
                for m in 1:nM
                    capable[j, m] || continue
                    b = BM[j, t, m]
                    b > 1e-9 || continue
                    rc = ca[m, t] - capU[m, t] - st[j, t, m] - TOL
                    re = em[t] - emU[t] - se[j, t, m] - TOL
                    (rc >= 0.0 && re >= 0.0) || continue
                    q = b
                    if pt[j, t, m] > 1e-12
                        q = min(q, rc / pt[j, t, m])
                    end
                    if pe[j, t, m] > 1e-12
                        q = min(q, re / pe[j, t, m])
                    end
                    q > 1e-9 || continue
                    full = q >= R
                    sco = mode == 1 ? (sc[j, t, m] / R + pc[j, t, m] + lamU[m, t] * pt[j, t, m] + muU[t] * pe[j, t, m]) : (pe[j, t, m] + se[j, t, m] / R)
                    if full
                        if !bfull || sco < bs
                            bfull = true; bs = sco; bm = m; bq = q
                        end
                    elseif !bfull && q > bq
                        bm = m; bq = q; bs = sco
                    end
                end
                if bm > 0
                    qq = bfull ? R : bq
                    gm[j, t] = bm; gq[j, t] = qq
                    capU[bm, t] += pt[j, t, bm] * qq + st[j, t, bm]
                    emU[t] += pe[j, t, bm] * qq + se[j, t, bm]
                    carry[j] = R - qq
                else
                    carry[j] = R
                end
            end
        end
        if nJ > 0 && maximum(carry) > 1e-9
            return (false, gm, gq)
        end
        return (true, gm, gq)
    end
    zc = zeros(nM, nT); ze = zeros(nT)
    mqfree = [build_maxq(j, zc, ze, allopen) for j in 1:nJ]
    order1 = sortperm(dem, rev = true)
    order2 = sort(collect(1:nJ), by = j -> (ncap[j], -dem[j]))
    spc = 0.0; spt = 0.0; spe = 0.0; ssc = 0.0; sbm = 0.0; ncnt = 0
    for j in 1:nJ, m in 1:nM
        capable[j, m] || continue
        for t in 1:nT
            BM[j, t, m] > 1e-9 || continue
            spc += pc[j, t, m]; spt += pt[j, t, m]; spe += pe[j, t, m]; ssc += sc[j, t, m]; sbm += BM[j, t, m]; ncnt += 1
        end
    end
    ncnt = max(ncnt, 1)
    unitv = spc / ncnt + (ssc / ncnt) / max(sbm / ncnt, 1.0)
    baseC = unitv / max(spt / ncnt, 1e-6)
    baseE = unitv / max(spe / ncnt, 1e-6)
    lam = zeros(nM, nT); mu = zeros(nT); piv = zeros(nM)
    for m in 1:nM
        if purch[m]
            piv[m] = bc[m] / max(1.0, 2.0 * count(capable[:, m]))
        end
    end
    bestV = Inf; bestCost = Inf; haveBest = false
    bestMach = zeros(Int, nJ, nT); bestQty = zeros(nJ, nT)
    bLam = copy(lam); bMu = copy(mu); bPi = copy(piv)
    feasCost = Inf; feasMach = zeros(Int, nJ, nT); feasQty = zeros(nJ, nT)
    alpha = 1.0; noimp = 0; rounds = 0
    lagEnd = t0 + 0.5 * (tend - t0)
    while rounds < 400 && time() < lagEnd
        rounds += 1
        lm = zeros(Int, nJ, nT); lq = zeros(nJ, nT); okall = true
        for j in 1:nJ
            cs, cu = priced(j, lam, mu, piv)
            ok, mv, qv = item_dp(j, mqfree[j], cs, cu)
            if !ok
                okall = false
                break
            end
            lm[j, :] = mv; lq[j, :] = qv
        end
        okall || break
        capU, emU = usage_excl(lm, lq, falses(nJ))
        V = 0.0
        for m in 1:nM, t in 1:nT
            if capU[m, t] > ca[m, t]
                V += (capU[m, t] - ca[m, t]) / max(ca[m, t], 1.0)
            end
        end
        for t in 1:nT
            if emU[t] > em[t]
                V += (emU[t] - em[t]) / max(em[t], 1.0)
            end
        end
        cst = total_cost(lm, lq)
        if V <= 0.0 && cst < feasCost
            feasCost = cst; feasMach = copy(lm); feasQty = copy(lq)
        end
        if V < bestV - 1e-12 || (V <= bestV + 1e-12 && cst < bestCost - 1e-9)
            bestV = V; bestCost = cst; haveBest = true
            bestMach = copy(lm); bestQty = copy(lq)
            bLam = copy(lam); bMu = copy(mu); bPi = copy(piv)
            noimp = 0
        else
            noimp += 1
            if noimp >= 8
                alpha *= 0.5; noimp = 0
            end
        end
        alpha < 1e-3 && break
        for m in 1:nM, t in 1:nT
            if ca[m, t] < Inf
                g = (capU[m, t] - ca[m, t]) / max(ca[m, t], 1.0)
                lam[m, t] = max(0.0, lam[m, t] + alpha * baseC * g)
            end
        end
        for t in 1:nT
            if em[t] < Inf
                g = (emU[t] - em[t]) / max(em[t], 1.0)
                mu[t] = max(0.0, mu[t] + alpha * baseE * g)
            end
        end
        for m in 1:nM
            if purch[m]
                cntm = count(==(m), lm)
                piv[m] = 0.5 * piv[m] + 0.5 * bc[m] / max(cntm, 1)
            end
        end
    end
    cands = Tuple{String,Matrix{Int},Matrix{Float64}}[]
    if feasCost < Inf
        push!(cands, ("lagr_feasible", feasMach, feasQty))
    end
    if haveBest
        for (nmc, L, Mu, Pi) in (("repair_best", bLam, bMu, bPi), ("repair_last", lam, mu, piv))
            for ord in (order1, order2)
                ok, mm, qq = repair_plan(bestMach, bestQty, L, Mu, Pi, ord)
                if ok
                    push!(cands, (nmc, mm, qq))
                end
            end
        end
    end
    for (nmc, L, Mu, Pi) in (("seq_priced", bLam, bMu, bPi), ("seq_true", zeros(nM, nT), zeros(nT), zeros(nM)))
        for ord in (order1, order2)
            mm = zeros(Int, nJ, nT); qq = zeros(nJ, nT); rmv = trues(nJ)
            if seq_insert(mm, qq, rmv, ord, L, Mu, Pi)
                push!(cands, (nmc, mm, qq))
            end
        end
    end
    for (mode, ord) in ((1, order1), (2, order1), (2, order2), (1, order2))
        ok, mm, qq = greedy(ord, mode, bLam, bMu)
        if ok
            push!(cands, ("greedy$(mode)", mm, qq))
        end
    end
    selM = zeros(Int, nJ, nT); selQ = zeros(nJ, nT); selC = Inf; selSrc = "none"
    for cand in cands
        if plan_feasible(cand[2], cand[3])
            cc = total_cost(cand[2], cand[3])
            if cc < selC
                selC = cc; selM = cand[2]; selQ = cand[3]; selSrc = cand[1]
            end
        end
    end
    if selC == Inf
        okg, mmg, qqg = greedy(order2, 2, zeros(nM, nT), zeros(nT))
        selM = mmg; selQ = qqg; selSrc = "greedy_unchecked"
    end
    Pu = [purch[m] && any(==(m), selM) for m in 1:nM]
    vals = build_out(selM, selQ, Pu)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("source" => selSrc, "cost" => (selC == Inf ? -1.0 : selC), "rounds" => rounds, "best_violation" => (bestV == Inf ? -1.0 : bestV)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    tend = t0 + max(0.05, 0.85 * budget - 0.5)
    fb = Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution), "diagnostics" => Dict{String,Any}("improved" => false))
    try
        model = lr.original.model
        vnames = [String(nm) for nm in lr.original.variable_names]
        parsed = [split(nm, "_") for nm in vnames]
        nJ = maximum(vcat(0, [parse(Int, p[2]) for p in parsed if (p[1] == "X" || p[1] == "Y" || p[1] == "I") && length(p) >= 3]))
        nT = maximum(vcat(0, [parse(Int, p[3]) for p in parsed if (p[1] == "X" || p[1] == "Y" || p[1] == "I") && length(p) >= 3]))
        nM = maximum(vcat(0, [parse(Int, p[4]) for p in parsed if (p[1] == "X" || p[1] == "Y") && length(p) == 4], [parse(Int, p[2]) for p in parsed if p[1] == "P" && length(p) == 2]))
        (nJ > 0 && nT > 0 && nM > 0) || return fb
        capable = falses(nJ, nM)
        purch = falses(nM)
        for p in parsed
            if p[1] == "X" && length(p) == 4
                capable[parse(Int, p[2]), parse(Int, p[4])] = true
            elseif p[1] == "P" && length(p) == 2
                purch[parse(Int, p[2])] = true
            end
        end
        sc = zeros(nJ, nT, nM); pc = zeros(nJ, nT, nM); st = zeros(nJ, nT, nM); pt = zeros(nJ, nT, nM)
        se = zeros(nJ, nT, nM); pe = zeros(nJ, nT, nM); BM = zeros(nJ, nT, nM)
        hc = zeros(nJ, nT); d = zeros(nJ, nT); bc = zeros(nM)
        ca = fill(Inf, nM, nT); em = fill(Inf, nT)
        objf = objective_function(model)
        for (v, c) in objf.terms
            p = split(name(v), "_")
            if (p[1] == "X" || p[1] == "Y") && length(p) == 4
                jj = parse(Int, p[2]); tt = parse(Int, p[3]); mm = parse(Int, p[4])
                if p[1] == "X"
                    pc[jj, tt, mm] = c
                else
                    sc[jj, tt, mm] = c
                end
            elseif p[1] == "I" && length(p) == 3
                hc[parse(Int, p[2]), parse(Int, p[3])] = c
            elseif p[1] == "P" && length(p) == 2
                bc[parse(Int, p[2])] = c
            end
        end
        for (FF, SS) in list_of_constraint_types(model)
            FF == AffExpr || continue
            for cref in all_constraints(model, FF, SS)
                pp = split(name(cref), "_")
                if pp[1] == "capacity" && length(pp) == 3
                    mm = parse(Int, pp[2]); tt = parse(Int, pp[3])
                    (mm <= nM && tt <= nT) || continue
                    ca[mm, tt] = normalized_rhs(cref)
                    for (v, c) in constraint_object(cref).func.terms
                        q = split(name(v), "_")
                        length(q) == 4 || continue
                        jj = parse(Int, q[2])
                        if q[1] == "X"
                            pt[jj, tt, mm] = c
                        elseif q[1] == "Y"
                            st[jj, tt, mm] = c
                        end
                    end
                elseif pp[1] == "emission" && length(pp) == 2
                    tt = parse(Int, pp[2])
                    tt <= nT || continue
                    em[tt] = normalized_rhs(cref)
                    for (v, c) in constraint_object(cref).func.terms
                        q = split(name(v), "_")
                        length(q) == 4 || continue
                        jj = parse(Int, q[2]); mm = parse(Int, q[4])
                        if q[1] == "X"
                            pe[jj, tt, mm] = c
                        elseif q[1] == "Y"
                            se[jj, tt, mm] = c
                        end
                    end
                elseif pp[1] == "bigM" && length(pp) == 4
                    jj = parse(Int, pp[2]); tt = parse(Int, pp[3]); mm = parse(Int, pp[4])
                    for (v, c) in constraint_object(cref).func.terms
                        q = split(name(v), "_")
                        if q[1] == "Y"
                            BM[jj, tt, mm] = -c
                        end
                    end
                elseif pp[1] == "balance" && length(pp) == 3
                    d[parse(Int, pp[2]), parse(Int, pp[3])] = normalized_rhs(cref)
                end
            end
        end
        TOL = 1e-6
        dem = [sum(d[j, :]) for j in 1:nJ]
        function usage_excl(um, uq, excl)
            capU = zeros(nM, nT); emU = zeros(nT)
            for j in 1:nJ
                excl[j] && continue
                for t in 1:nT
                    m = um[j, t]
                    if m > 0
                        q = uq[j, t]
                        capU[m, t] += pt[j, t, m] * q + st[j, t, m]
                        emU[t] += pe[j, t, m] * q + se[j, t, m]
                    end
                end
            end
            return capU, emU
        end
        function build_maxq(j, capU, emU, Popen)
            mq = fill(-1.0, nT, nM)
            for m in 1:nM
                capable[j, m] || continue
                (purch[m] && !Popen[m]) && continue
                for t in 1:nT
                    b = BM[j, t, m]
                    b > 1e-9 || continue
                    rc = ca[m, t] - capU[m, t] - st[j, t, m] - TOL
                    re = em[t] - emU[t] - se[j, t, m] - TOL
                    (rc >= 0.0 && re >= 0.0) || continue
                    q = b
                    if pt[j, t, m] > 1e-12
                        q = min(q, rc / pt[j, t, m])
                    end
                    if pe[j, t, m] > 1e-12
                        q = min(q, re / pe[j, t, m])
                    end
                    if q > 1e-9
                        mq[t, m] = q
                    end
                end
            end
            return mq
        end
        function item_dp(j, mq, cs, cu)
            dd = [d[j, t] for t in 1:nT]
            mc = [maximum(mq[t, :]) for t in 1:nT]
            for t in nT:-1:2
                lim = max(mc[t], 0.0)
                if dd[t] > lim
                    dd[t - 1] += dd[t] - lim
                    dd[t] = lim
                end
            end
            if dd[1] > max(mc[1], 0.0)
                return (false, zeros(Int, nT), zeros(nT))
            end
            gmax = maximum(mq)
            F = fill(Inf, nT + 1); F[1] = 0.0
            ps = zeros(Int, nT + 1); pm = zeros(Int, nT + 1)
            for e in 1:nT
                if dd[e] <= 1e-12 && F[e] < F[e + 1]
                    F[e + 1] = F[e]; ps[e + 1] = 0; pm[e + 1] = 0
                end
                D = 0.0; H = 0.0
                for s in e:-1:1
                    H += hc[j, s] * D
                    D += dd[s]
                    D > gmax && break
                    Fs = F[s]
                    Fs < Inf || continue
                    for m in 1:nM
                        q = mq[s, m]
                        (q > 0.0 && D <= q) || continue
                        c = Fs + cs[s, m] + cu[s, m] * D + H
                        if c < F[e + 1]
                            F[e + 1] = c; ps[e + 1] = s; pm[e + 1] = m
                        end
                    end
                end
            end
            if !(F[nT + 1] < Inf)
                return (false, zeros(Int, nT), zeros(nT))
            end
            mv_ = zeros(Int, nT); qv_ = zeros(nT)
            ee = nT
            while ee >= 1
                s = ps[ee + 1]
                if s == 0
                    ee -= 1
                else
                    D = 0.0
                    for k in ee:-1:s
                        D += dd[k]
                    end
                    mv_[s] = pm[ee + 1]; qv_[s] = D
                    ee = s - 1
                end
            end
            return (true, mv_, qv_)
        end
        function item_cost(j, mv, qv)
            c = 0.0; cum = 0.0
            for t in 1:nT
                m = mv[t]
                if m > 0
                    c += sc[j, t, m] + pc[j, t, m] * qv[t]
                    cum += qv[t]
                end
                cum -= d[j, t]
                if cum > 0.0
                    c += hc[j, t] * cum
                end
            end
            return c
        end
        function plan_feasible(fm, fq)
            capU, emU = usage_excl(fm, fq, falses(nJ))
            for m in 1:nM, t in 1:nT
                if capU[m, t] > ca[m, t] + 1e-7
                    return false
                end
            end
            for t in 1:nT
                if emU[t] > em[t] + 1e-7
                    return false
                end
            end
            for j in 1:nJ
                cum = 0.0
                for t in 1:nT
                    m = fm[j, t]
                    if m > 0
                        (capable[j, m] && fq[j, t] >= 0.0 && fq[j, t] <= BM[j, t, m] + 1e-9) || return false
                        cum += fq[j, t]
                    elseif fq[j, t] != 0.0
                        return false
                    end
                    cum -= d[j, t]
                    if cum < -1e-6
                        return false
                    end
                end
            end
            return true
        end
        function build_out(om, oq, oP)
            vals = Dict{String,Float64}()
            for nm in vnames
                vals[nm] = 0.0
            end
            for j in 1:nJ
                cum = 0.0
                for t in 1:nT
                    m = om[j, t]
                    if m > 0
                        vals["Y_$(j)_$(t)_$(m)"] = 1.0
                        vals["X_$(j)_$(t)_$(m)"] = oq[j, t]
                        cum += oq[j, t]
                    end
                    cum -= d[j, t]
                    vals["I_$(j)_$(t)"] = max(cum, 0.0)
                end
            end
            for m in 1:nM
                if purch[m]
                    usedm = any(==(m), om)
                    vals["P_$(m)"] = (usedm || oP[m]) ? 1.0 : 0.0
                end
            end
            return vals
        end
        capm = [[m for m in 1:nM if capable[j, m]] for j in 1:nJ]
        HP = zeros(nJ, nT)
        for j in 1:nJ, t in 2:nT
            HP[j, t] = HP[j, t - 1] + hc[j, t - 1]
        end
        avail = zeros(nT)
        function flow_eval(j, mv, capX, emX, qv)
            for t in 1:nT
                qv[t] = 0.0
                avail[t] = 0.0
                m = mv[t]
                if m > 0
                    capable[j, m] || return Inf
                    rc = ca[m, t] - capX[m, t] - st[j, t, m] - TOL
                    re = em[t] - emX[t] - se[j, t, m] - TOL
                    (rc >= 0.0 && re >= 0.0) || return Inf
                    q = BM[j, t, m]
                    if pt[j, t, m] > 1e-12
                        q = min(q, rc / pt[j, t, m])
                    end
                    if pe[j, t, m] > 1e-12
                        q = min(q, re / pe[j, t, m])
                    end
                    avail[t] = max(q, 0.0)
                end
            end
            cost = 0.0
            for t in 1:nT
                rem = d[j, t]
                while rem > 1e-9
                    bs = 0; bv = Inf
                    for s in 1:t
                        if avail[s] > 1e-12
                            v = pc[j, s, mv[s]] - HP[j, s]
                            if v < bv
                                bv = v; bs = s
                            end
                        end
                    end
                    bs == 0 && return Inf
                    a = min(rem, avail[bs])
                    avail[bs] -= a; qv[bs] += a; rem -= a
                    cost += a * (bv + HP[j, t])
                end
            end
            for t in 1:nT
                if mv[t] > 0 && qv[t] > 0.0
                    cost += sc[j, t, mv[t]]
                end
            end
            return cost
        end
        function bcj(mv, cntO)
            s_ = 0.0
            for m in 1:nM
                if purch[m] && cntO[m] == 0
                    for t in 1:nT
                        if mv[t] == m
                            s_ += bc[m]
                            break
                        end
                    end
                end
            end
            return s_
        end
        function eval_plan(j, mv, capX, emX, cntO)
            qv = zeros(nT)
            c = flow_eval(j, mv, capX, emX, qv)
            c < Inf || return (Inf, mv, qv)
            mvc = copy(mv)
            for t in 1:nT
                if mvc[t] > 0 && qv[t] <= 0.0
                    mvc[t] = 0
                end
            end
            return (c + bcj(mvc, cntO), mvc, qv)
        end
        sol = feasible_solution
        Smach = zeros(Int, nJ, nT); Sqty = zeros(nJ, nT)
        for j in 1:nJ, t in 1:nT, m in 1:nM
            capable[j, m] || continue
            yv = Float64(get(sol, "Y_$(j)_$(t)_$(m)", 0.0))
            if yv > 0.5
                Smach[j, t] = m
                Sqty[j, t] = max(Float64(get(sol, "X_$(j)_$(t)_$(m)", 0.0)), 0.0)
            end
        end
        csT = [sc[j, :, :] for j in 1:nJ]
        cuT = [pc[j, :, :] for j in 1:nJ]
        Sicost = [item_cost(j, Smach[j, :], Sqty[j, :]) for j in 1:nJ]
        function used_vec()
            u = falses(nM)
            for x in Smach
                if x > 0
                    u[x] = true
                end
            end
            return u
        end
        function tot_cur()
            s_ = 0.0
            for j in 1:nJ
                s_ += Sicost[j]
            end
            u = used_vec()
            for m in 1:nM
                if purch[m] && u[m]
                    s_ += bc[m]
                end
            end
            return s_
        end
        exactCalls = Ref(0); exactImps = Ref(0)
        function exact_item!(j, nodecap)
            time() < tend || return false
            exactCalls[] += 1
            excl = falses(nJ); excl[j] = true
            capX, emX = usage_excl(Smach, Sqty, excl)
            cntO = zeros(Int, nM)
            for i in 1:nJ
                i == j && continue
                for t in 1:nT
                    m = Smach[i, t]
                    if m > 0
                        cntO[m] += 1
                    end
                end
            end
            qa = zeros(nT, nM)
            opts = [Int[] for t in 1:nT]
            for t in 1:nT
                for m in capm[j]
                    rc = ca[m, t] - capX[m, t] - st[j, t, m] - TOL
                    re = em[t] - emX[t] - se[j, t, m] - TOL
                    (rc >= 0.0 && re >= 0.0) || continue
                    q = BM[j, t, m]
                    if pt[j, t, m] > 1e-12
                        q = min(q, rc / pt[j, t, m])
                    end
                    if pe[j, t, m] > 1e-12
                        q = min(q, re / pe[j, t, m])
                    end
                    if q > 1e-9
                        qa[t, m] = q
                        push!(opts[t], m)
                    end
                end
                sort!(opts[t], by = m -> sc[j, t, m])
            end
            maxQf = zeros(nT + 1); minSf = fill(Inf, nT + 1)
            for t in nT:-1:1
                mq_ = 0.0; ms_ = Inf
                for m in opts[t]
                    mq_ = max(mq_, qa[t, m]); ms_ = min(ms_, sc[j, t, m])
                end
                maxQf[t] = max(maxQf[t + 1], mq_); minSf[t] = min(minSf[t + 1], ms_)
            end
            cumd = zeros(nT)
            pcLB = 0.0; pmin = Inf; acc = 0.0
            for t in 1:nT
                for m in opts[t]
                    pmin = min(pmin, pc[j, t, m])
                end
                acc += d[j, t]; cumd[t] = acc
                if d[j, t] > 1e-12
                    pmin < Inf || return false
                    pcLB += d[j, t] * pmin
                end
            end
            totd = cumd[nT]
            mv0 = Smach[j, :]
            inc = Ref(Sicost[j] + bcj(mv0, cntO) - 1e-6)
            bestmv = Ref(Int[]); bestqv = Ref(Float64[])
            mv = zeros(Int, nT); usedC = zeros(Int, nM); nodes = Ref(0)
            function dfs(t, capc, cost)
                nodes[] += 1
                nodes[] > nodecap && return
                if (nodes[] & 1023) == 0 && time() >= tend
                    nodes[] = nodecap + 1
                    return
                end
                D = totd - capc
                lb = cost + pcLB
                if D > 1e-9
                    t <= nT || return
                    maxQf[t] > 1e-9 || return
                    lb += ceil(D / maxQf[t] - 1e-9) * minSf[t]
                end
                lb < inc[] || return
                if t > nT
                    c, mvc, qv = eval_plan(j, mv, capX, emX, cntO)
                    if c < inc[]
                        inc[] = c; bestmv[] = mvc; bestqv[] = qv
                    end
                    return
                end
                if capc >= cumd[t] - 1e-9
                    dfs(t + 1, capc, cost)
                end
                for m in opts[t]
                    nc = capc + qa[t, m]
                    nc >= cumd[t] - 1e-9 || continue
                    add = sc[j, t, m]
                    if purch[m] && cntO[m] == 0 && usedC[m] == 0
                        add += bc[m]
                    end
                    usedC[m] += 1; mv[t] = m
                    dfs(t + 1, nc, cost + add)
                    usedC[m] -= 1; mv[t] = 0
                end
            end
            dfs(1, 0.0, 0.0)
            if !isempty(bestmv[])
                bmv = bestmv[]; bqv = bestqv[]
                c2 = item_cost(j, bmv, bqv)
                Smach[j, :] = bmv; Sqty[j, :] = bqv; Sicost[j] = c2
                exactImps[] += 1
                return true
            end
            return false
        end
        function setup_ls!(j)
            impany = false
            excl = falses(nJ); excl[j] = true
            for rep in 1:30
                time() < tend || break
                capX, emX = usage_excl(Smach, Sqty, excl)
                cntO = zeros(Int, nM)
                for i in 1:nJ
                    i == j && continue
                    for t in 1:nT
                        m = Smach[i, t]
                        if m > 0
                            cntO[m] += 1
                        end
                    end
                end
                mv0 = Smach[j, :]
                cur = Sicost[j] + bcj(mv0, cntO)
                bestc = cur - 1e-6; found = false
                bmv = mv0; bqv = Sqty[j, :]
                S = [t for t in 1:nT if mv0[t] > 0]
                ns = length(S)
                for a in 1:ns
                    s = S[a]
                    mv = copy(mv0); mv[s] = 0
                    c, mvc, qvc = eval_plan(j, mv, capX, emX, cntO)
                    if c < bestc
                        bestc = c; bmv = mvc; bqv = qvc; found = true
                    end
                    for m in capm[j]
                        m == mv0[s] && continue
                        mv[s] = m
                        c, mvc, qvc = eval_plan(j, mv, capX, emX, cntO)
                        if c < bestc
                            bestc = c; bmv = mvc; bqv = qvc; found = true
                        end
                    end
                    mv[s] = 0
                    for t2 in 1:nT
                        mv0[t2] == 0 || continue
                        for m in capm[j]
                            mv[t2] = m
                            c, mvc, qvc = eval_plan(j, mv, capX, emX, cntO)
                            if c < bestc
                                bestc = c; bmv = mvc; bqv = qvc; found = true
                            end
                        end
                        mv[t2] = 0
                    end
                end
                for a in 1:ns, b in (a + 1):ns
                    time() < tend || break
                    mv = copy(mv0); mv[S[a]] = 0; mv[S[b]] = 0
                    for t2 in 1:nT
                        mv[t2] == 0 || continue
                        for m in capm[j]
                            mv[t2] = m
                            c, mvc, qvc = eval_plan(j, mv, capX, emX, cntO)
                            if c < bestc
                                bestc = c; bmv = mvc; bqv = qvc; found = true
                            end
                        end
                        mv[t2] = 0
                    end
                end
                found || break
                Smach[j, :] = bmv; Sqty[j, :] = bqv; Sicost[j] = item_cost(j, bmv, bqv)
                impany = true
            end
            return impany
        end
        function item_pass!(Popen)
            anyimp = false
            for j in 1:nJ
                time() < tend || break
                excl = falses(nJ); excl[j] = true
                capU, emU = usage_excl(Smach, Sqty, excl)
                mq = build_maxq(j, capU, emU, Popen)
                ok, mv, qv = item_dp(j, mq, csT[j], cuT[j])
                if ok
                    c2 = item_cost(j, mv, qv)
                    if c2 < Sicost[j] - 1e-6
                        Smach[j, :] = mv; Sqty[j, :] = qv; Sicost[j] = c2; anyimp = true
                    end
                end
            end
            return anyimp
        end
        NC_SMALL = 20000; NC_BIG = 100000
        function descent!(first, deep)
            for j in first
                time() < tend || break
                exact_item!(j, NC_SMALL)
                setup_ls!(j)
            end
            for r_ in 1:100
                time() < tend || break
                imp = false
                for j in 1:nJ
                    time() < tend || break
                    if setup_ls!(j)
                        imp = true
                    end
                end
                if item_pass!(used_vec())
                    imp = true
                end
                if !imp && deep
                    for j in 1:nJ
                        time() < tend || break
                        if exact_item!(j, NC_BIG)
                            imp = true
                        end
                    end
                end
                imp || break
            end
            return nothing
        end
        function try_close(m)
            cur = tot_cur()
            svM = copy(Smach); svQ = copy(Sqty); svI = copy(Sicost)
            P2 = used_vec(); P2[m] = false
            items = [j for j in 1:nJ if any(==(m), view(Smach, j, :))]
            isempty(items) && return false
            sort!(items, by = j -> -dem[j])
            excl = falses(nJ)
            for j in items
                excl[j] = true
            end
            for j in items
                capU, emU = usage_excl(Smach, Sqty, excl)
                mq = build_maxq(j, capU, emU, P2)
                ok, mv, qv = item_dp(j, mq, csT[j], cuT[j])
                if !ok
                    Smach .= svM; Sqty .= svQ; Sicost .= svI
                    return false
                end
                Smach[j, :] = mv; Sqty[j, :] = qv; Sicost[j] = item_cost(j, mv, qv); excl[j] = false
            end
            descent!(items, false)
            if tot_cur() < cur - 1e-6
                return true
            end
            Smach .= svM; Sqty .= svQ; Sicost .= svI
            return false
        end
        function try_open(m)
            cur = tot_cur()
            svM = copy(Smach); svQ = copy(Sqty); svI = copy(Sicost)
            P2 = used_vec(); P2[m] = true
            item_pass!(P2)
            descent!(Int[], false)
            if tot_cur() < cur - 1e-6
                return true
            end
            Smach .= svM; Sqty .= svQ; Sicost .= svI
            return false
        end
        function toggle_pass!()
            u = used_vec()
            for m in 1:nM
                time() < tend || return false
                if purch[m] && u[m] && try_close(m)
                    return true
                end
            end
            u = used_vec()
            for m in 1:nM
                time() < tend || return false
                if purch[m] && !u[m] && try_open(m)
                    return true
                end
            end
            return false
        end
        initTot = tot_cur()
        descent!(Int[], true)
        for k_ in 1:5
            toggle_pass!() || break
        end
        descent!(Int[], true)
        bestTot = tot_cur(); bM = copy(Smach); bQ = copy(Sqty); bI = copy(Sicost)
        curTot = bestTot
        rs = Ref(UInt64(0x9E3779B97F4A7C15))
        function rnd()
            x = rs[]
            x = xor(x, x << 13); x = xor(x, x >> 7); x = xor(x, x << 17)
            rs[] = x
            return Float64(x >> 11) / 9007199254740992.0
        end
        function rint(n)
            return max(1, min(n, 1 + floor(Int, rnd() * n)))
        end
        iter = 0; sinceBest = 0; tstart = time()
        while time() < tend
            iter += 1
            svM = copy(Smach); svQ = copy(Sqty); svI = copy(Sicost)
            Popen = used_vec()
            R = Int[]
            if rnd() < 0.5
                k = min(nJ, 2 + floor(Int, rnd() * 4))
                while length(R) < k
                    j = rint(nJ)
                    (j in R) || push!(R, j)
                end
            else
                tt = rint(nT); mm = rint(nM); w = rint(3)
                for j in 1:nJ
                    for t in tt:min(nT, tt + w - 1)
                        if Smach[j, t] == mm
                            push!(R, j)
                            break
                        end
                    end
                end
                kk = min(nJ, 2)
                while length(R) < kk
                    j = rint(nJ)
                    (j in R) || push!(R, j)
                end
            end
            for i in length(R):-1:2
                k2 = rint(i)
                R[i], R[k2] = R[k2], R[i]
            end
            if rnd() < 0.1
                mm = rint(nM)
                if purch[mm]
                    Popen[mm] = true
                end
            end
            excl = falses(nJ)
            for j in R
                excl[j] = true
            end
            okall = true
            sig = 0.2 + 0.4 * rnd()
            for j in R
                capU, emU = usage_excl(Smach, Sqty, excl)
                mq = build_maxq(j, capU, emU, Popen)
                cs = zeros(nT, nM)
                for t in 1:nT, m in 1:nM
                    cs[t, m] = sc[j, t, m] * (1.0 - sig + 2.0 * sig * rnd())
                end
                ok, mv, qv = item_dp(j, mq, cs, cuT[j])
                if !ok
                    okall = false
                    break
                end
                Smach[j, :] = mv; Sqty[j, :] = qv; Sicost[j] = item_cost(j, mv, qv); excl[j] = false
            end
            if !okall
                Smach .= svM; Sqty .= svQ; Sicost .= svI
                continue
            end
            descent!(R, false)
            if iter % 30 == 0
                toggle_pass!()
            end
            newTot = tot_cur()
            if newTot < bestTot - 1e-6
                descent!(Int[], true)
                newTot = tot_cur()
                bestTot = newTot; bM = copy(Smach); bQ = copy(Sqty); bI = copy(Sicost); sinceBest = 0
            else
                sinceBest += 1
            end
            frac = (time() - tstart) / max(tend - tstart, 1e-9)
            temp = 0.002 * max(0.0, 1.0 - frac)
            if newTot <= curTot + abs(curTot) * temp + 1e-9
                curTot = newTot
            else
                Smach .= svM; Sqty .= svQ; Sicost .= svI
            end
            if sinceBest >= 80
                Smach .= bM; Sqty .= bQ; Sicost .= bI
                curTot = bestTot; sinceBest = 0
            end
        end
        Smach .= bM; Sqty .= bQ; Sicost .= bI
        finTot = tot_cur()
        if finTot < initTot - 1e-6 && plan_feasible(Smach, Sqty)
            vals = build_out(Smach, Sqty, falses(nM))
            return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("improved" => true, "initial" => initTot, "final" => finTot, "iters" => iter, "exact_calls" => exactCalls[], "exact_imps" => exactImps[]))
        end
        return fb
    catch
        return fb
    end
end