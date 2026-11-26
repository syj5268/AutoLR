function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bv = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv isa Real
        budget = Float64(bv)
    end
    deadline = t0 + 0.3 * budget
    model = lr.original.model
    vnames = lr.original.variable_names
    tofl(v) = v isa Real ? Float64(v) : 0.0
    vinfo = Dict{String,NTuple{4,Int}}()
    for nm0 in vnames
        nmx = String(nm0)
        parts = split(nmx, '_')
        length(parts) >= 2 || continue
        kk = parts[1] == "X" ? 1 : (parts[1] == "Y" ? 2 : (parts[1] == "I" ? 3 : (parts[1] == "P" ? 4 : 0)))
        kk == 0 && continue
        ids = Int[]
        okp = true
        for pp in parts[2:end]
            vv = tryparse(Int, pp)
            if vv === nothing || vv < 1
                okp = false
                break
            end
            push!(ids, vv)
        end
        okp || continue
        if kk <= 2 && length(ids) == 3
            vinfo[nmx] = (kk, ids[1], ids[2], ids[3])
        elseif kk == 3 && length(ids) == 2
            vinfo[nmx] = (3, ids[1], ids[2], 0)
        elseif kk == 4 && length(ids) == 1
            vinfo[nmx] = (4, ids[1], 0, 0)
        end
    end
    nj = 0; nt = 0; nmm = 0
    for (_, inf) in vinfo
        if inf[1] <= 2
            nj = max(nj, inf[2]); nt = max(nt, inf[3]); nmm = max(nmm, inf[4])
        elseif inf[1] == 3
            nj = max(nj, inf[2]); nt = max(nt, inf[3])
        else
            nmm = max(nmm, inf[2])
        end
    end
    NJ = nj; NT = nt; NM = nmm
    ex = fill(false, NJ, NT, NM)
    XN = fill("", NJ, NT, NM)
    YN = fill("", NJ, NT, NM)
    PN = fill("", NM)
    isP = fill(false, NM)
    for (nmx, inf) in vinfo
        if inf[1] == 1
            ex[inf[2], inf[3], inf[4]] = true
            XN[inf[2], inf[3], inf[4]] = nmx
        elseif inf[1] == 2
            YN[inf[2], inf[3], inf[4]] = nmx
        elseif inf[1] == 4
            isP[inf[2]] = true
            PN[inf[2]] = nmx
        end
    end
    for j in 1:NJ, t in 1:NT, m in 1:NM
        if ex[j, t, m] && YN[j, t, m] == ""
            ex[j, t, m] = false
        end
    end
    PT = zeros(NJ, NT, NM); ST = zeros(NJ, NT, NM); PE = zeros(NJ, NT, NM); SE = zeros(NJ, NT, NM)
    PC = zeros(NJ, NT, NM); SC = zeros(NJ, NT, NM); BMa = fill(Inf, NJ, NT, NM)
    D = zeros(NJ, NT); HC = zeros(NJ, NT); CAP = fill(Inf, NM, NT); EM = fill(Inf, NT); BC = zeros(NM)
    vref = Dict{VariableRef,NTuple{4,Int}}()
    for vr in all_variables(model)
        inf = get(vinfo, name(vr), nothing)
        inf === nothing || (vref[vr] = inf)
    end
    objf = objective_function(model)
    for (vr, cf) in objf.terms
        inf = get(vref, vr, nothing)
        inf === nothing && continue
        if inf[1] == 1
            PC[inf[2], inf[3], inf[4]] = cf
        elseif inf[1] == 2
            SC[inf[2], inf[3], inf[4]] = cf
        elseif inf[1] == 3
            HC[inf[2], inf[3]] = cf
        else
            BC[inf[2]] = cf
        end
    end
    for (FF, SS) in list_of_constraint_types(model)
        FF == AffExpr || continue
        for cref in all_constraints(model, FF, SS)
            cn = name(cref)
            kind = startswith(cn, "capacity_") ? 1 : (startswith(cn, "emission_") ? 2 : (startswith(cn, "balance_") ? 3 : (startswith(cn, "bigM_") ? 4 : 0)))
            kind == 0 && continue
            ids = Int[]
            for pp in split(cn, '_')
                vv = tryparse(Int, pp)
                vv === nothing || push!(ids, vv)
            end
            rhs = normalized_rhs(cref)
            fn = constraint_object(cref).func
            if kind == 1
                length(ids) >= 2 || continue
                mc = ids[end-1]; tc = ids[end]
                (1 <= mc <= NM && 1 <= tc <= NT) || continue
                CAP[mc, tc] = rhs
                for (vr, cf) in fn.terms
                    inf = get(vref, vr, nothing)
                    inf === nothing && continue
                    if inf[1] == 1
                        PT[inf[2], inf[3], inf[4]] = cf
                    elseif inf[1] == 2
                        ST[inf[2], inf[3], inf[4]] = cf
                    end
                end
            elseif kind == 2
                length(ids) >= 1 || continue
                tc = ids[end]
                (1 <= tc <= NT) || continue
                EM[tc] = rhs
                for (vr, cf) in fn.terms
                    inf = get(vref, vr, nothing)
                    inf === nothing && continue
                    if inf[1] == 1
                        PE[inf[2], inf[3], inf[4]] = cf
                    elseif inf[1] == 2
                        SE[inf[2], inf[3], inf[4]] = cf
                    end
                end
            elseif kind == 3
                length(ids) >= 2 || continue
                jc = ids[end-1]; tc = ids[end]
                (1 <= jc <= NJ && 1 <= tc <= NT) || continue
                D[jc, tc] = rhs
            else
                length(ids) >= 3 || continue
                jc = ids[end-2]; tc = ids[end-1]; mc = ids[end]
                (1 <= jc <= NJ && 1 <= tc <= NT && 1 <= mc <= NM) || continue
                BMa[jc, tc, mc] = 0.0
                for (vr, cf) in fn.terms
                    inf = get(vref, vr, nothing)
                    inf === nothing && continue
                    if inf[1] == 2
                        BMa[jc, tc, mc] = max(0.0, -cf)
                    end
                end
            end
        end
    end
    TOLQ = 1e-9
    CMARG = [isfinite(CAP[m, t]) ? 1e-7 * max(1.0, abs(CAP[m, t])) : 0.0 for m in 1:NM, t in 1:NT]
    EMARG = [isfinite(EM[t]) ? 1e-7 * max(1.0, abs(EM[t])) : 0.0 for t in 1:NT]
    spc = 0.0; spe = 0.0; maxpc = 0.0
    for j in 1:NJ, t in 1:NT, m in 1:NM
        if ex[j, t, m]
            spc += PC[j, t, m]; spe += PE[j, t, m]; maxpc = max(maxpc, PC[j, t, m])
        end
    end
    PENU = 2.0 * maxpc + 1.0
    ewt1 = spe > 0 ? spc / spe : 0.0
    ncap = [count(m -> any(t -> ex[j, t, m], 1:NT), 1:NM) for j in 1:NJ]
    ord1 = sort(collect(1:NJ), by = j -> (ncap[j], j))
    dtot = [sum(D[j, :]) for j in 1:NJ]
    ord2 = sort(collect(1:NJ), by = j -> (-dtot[j], j))
    itlist = Any[]
    itsr = get(raw_data, "iterates", nothing)
    if itsr isa AbstractVector
        for it in itsr
            if it isa AbstractDict
                vs = get(it, "variables", nothing)
                vs isa AbstractDict && push!(itlist, vs)
            end
        end
    end
    FREQ = zeros(NJ, NT, NM)
    for vs in itlist
        for (kx, vx) in vs
            inf = get(vinfo, string(kx), nothing)
            if inf !== nothing && inf[1] == 2 && tofl(vx) >= 0.5
                FREQ[inf[2], inf[3], inf[4]] += 1.0
            end
        end
    end
    if length(itlist) > 0
        FREQ ./= length(itlist)
    end
    function repair(pat::Matrix{Int}, pinit::Vector{Bool}, forbid::Vector{Bool}, ext::Bool, ewt::Float64, ord::Vector{Int})
        mach = zeros(Int, NJ, NT)
        xq = zeros(Float64, NJ, NT)
        capU = zeros(Float64, NM, NT)
        emU = zeros(Float64, NT)
        purch = copy(pinit)
        inv = zeros(Float64, NJ)
        Ifin = zeros(Float64, NJ, NT)
        used = fill(false, NM)
        failres = (ok = false, mach = mach, xq = xq, I = Ifin, used = used, cost = Inf)
        function roomNew(j::Int, t::Int, m::Int)
            crn = CAP[m, t] - capU[m, t] - ST[j, t, m] - CMARG[m, t]
            ern = EM[t] - emU[t] - SE[j, t, m] - EMARG[t]
            if crn < 0.0 || ern < 0.0
                return -1.0
            end
            rn = BMa[j, t, m]
            if PT[j, t, m] > 0.0
                rn = min(rn, crn / PT[j, t, m])
            end
            if PE[j, t, m] > 0.0
                rn = min(rn, ern / PE[j, t, m])
            end
            return rn
        end
        function roomEx(j::Int, t::Int)
            me = mach[j, t]
            me == 0 && return 0.0
            cre = CAP[me, t] - capU[me, t] - CMARG[me, t]
            ere = EM[t] - emU[t] - EMARG[t]
            rx = BMa[j, t, me] - xq[j, t]
            if PT[j, t, me] > 0.0
                rx = min(rx, cre / PT[j, t, me])
            end
            if PE[j, t, me] > 0.0
                rx = min(rx, ere / PE[j, t, me])
            end
            return max(rx, 0.0)
        end
        function doOpen(j::Int, t::Int, m::Int, q::Float64)
            mach[j, t] = m
            xq[j, t] = q
            capU[m, t] += ST[j, t, m] + PT[j, t, m] * q
            emU[t] += SE[j, t, m] + PE[j, t, m] * q
            if isP[m]
                purch[m] = true
            end
            return nothing
        end
        function doAdd(j::Int, t::Int, q::Float64)
            ma = mach[j, t]
            xq[j, t] += q
            capU[ma, t] += PT[j, t, ma] * q
            emU[t] += PE[j, t, ma] * q
            return nothing
        end
        function pick(j::Int, t::Int, need::Float64, tg::Float64, p::Int)
            if p > 0 && ex[j, t, p] && !forbid[p]
                rp0 = roomNew(j, t, p)
                if rp0 > TOLQ && rp0 >= need - TOLQ
                    return p
                end
            end
            bestm = 0; bsc = Inf; bfe = false; brm = 0.0
            for m in 1:NM
                (ex[j, t, m] && !forbid[m]) || continue
                rp = roomNew(j, t, m)
                rp > TOLQ || continue
                fe = rp >= need - TOLQ
                qp = min(tg, rp)
                scr = SC[j, t, m] + ((isP[m] && !purch[m]) ? BC[m] : 0.0) + ewt * SE[j, t, m] + (PC[j, t, m] + ewt * PE[j, t, m]) * qp + PENU * max(tg - qp, 0.0)
                scr *= (1.0 - 0.3 * FREQ[j, t, m])
                if fe
                    if !bfe || scr < bsc
                        bestm = m; bsc = scr; bfe = true
                    end
                elseif !bfe && rp > brm
                    bestm = m; brm = rp
                end
            end
            return bestm
        end
        function lotTarget(j::Int, t::Int)
            sl = 0.0
            ul = t
            while true
                sl += D[j, ul]
                ul += 1
                if ul > NT || pat[j, ul] != 0
                    break
                end
            end
            return sl - inv[j]
        end
        function shiftEx(j::Int, t::Int, sh::Float64)
            s1 = t - 1
            while s1 >= 1 && sh > TOLQ
                if mach[j, s1] > 0
                    q1 = min(sh, roomEx(j, s1))
                    if q1 > TOLQ
                        doAdd(j, s1, q1)
                        inv[j] += q1
                        sh -= q1
                    end
                end
                s1 -= 1
            end
            return sh
        end
        function openEarlier(j::Int, t::Int, sh::Float64)
            s2 = t - 1
            while s2 >= 1 && sh > TOLQ
                if mach[j, s2] == 0
                    m2 = pick(j, s2, sh, sh, 0)
                    if m2 > 0
                        q2 = min(sh, roomNew(j, s2, m2))
                        if q2 > TOLQ
                            doOpen(j, s2, m2, q2)
                            inv[j] += q2
                            sh -= q2
                        end
                    end
                end
                s2 -= 1
            end
            return sh
        end
        for t in 1:NT
            for j in ord
                shortA = D[j, t] - inv[j]
                shortA > TOLQ || continue
                pA = pat[j, t]
                if pA != 0
                    tgA = max(lotTarget(j, t), shortA)
                    mA = pick(j, t, shortA, tgA, pA)
                    if mA > 0
                        qA = min(shortA, roomNew(j, t, mA))
                        if qA > TOLQ
                            doOpen(j, t, mA, qA)
                            shortA -= qA
                        end
                    end
                    if shortA > TOLQ
                        shortA = shiftEx(j, t, shortA)
                    end
                else
                    shortA = shiftEx(j, t, shortA)
                    if shortA > TOLQ
                        tgA = max(lotTarget(j, t), shortA)
                        mA = pick(j, t, shortA, tgA, 0)
                        if mA > 0
                            qA = min(shortA, roomNew(j, t, mA))
                            if qA > TOLQ
                                doOpen(j, t, mA, qA)
                                shortA -= qA
                            end
                        end
                    end
                end
                if shortA > TOLQ
                    shortA = openEarlier(j, t, shortA)
                end
                if shortA > 1e-7
                    return failres
                end
            end
            if ext
                for j in ord
                    (pat[j, t] != 0 || mach[j, t] > 0) || continue
                    extA = lotTarget(j, t) - xq[j, t]
                    extA > 1e-6 || continue
                    if mach[j, t] > 0
                        qB = min(extA, roomEx(j, t))
                        if qB > TOLQ
                            doAdd(j, t, qB)
                        end
                    else
                        mB = pick(j, t, 0.0, extA, pat[j, t])
                        if mB > 0
                            qB = min(extA, roomNew(j, t, mB))
                            if qB > 1e-6
                                doOpen(j, t, mB, qB)
                            end
                        end
                    end
                end
            end
            for j in 1:NJ
                inv[j] += xq[j, t] - D[j, t]
            end
        end
        costA = 0.0
        for j in 1:NJ
            prevA = 0.0
            for t in 1:NT
                vA = prevA + xq[j, t] - D[j, t]
                if vA < -1e-6
                    return failres
                end
                vA = max(vA, 0.0)
                Ifin[j, t] = vA
                prevA = vA
                costA += HC[j, t] * vA
                mz = mach[j, t]
                if mz > 0
                    costA += SC[j, t, mz] + PC[j, t, mz] * xq[j, t]
                    used[mz] = true
                end
            end
        end
        for m in 1:NM
            if used[m] && isP[m]
                costA += BC[m]
            end
        end
        return (ok = true, mach = mach, xq = xq, I = Ifin, used = used, cost = costA)
    end
    function buildvals(res)
        out = Dict{String,Float64}()
        for nm0 in vnames
            nmb = String(nm0)
            infb = get(vinfo, nmb, nothing)
            val = 0.0
            if infb !== nothing
                if infb[1] == 1
                    val = res.mach[infb[2], infb[3]] == infb[4] ? res.xq[infb[2], infb[3]] : 0.0
                elseif infb[1] == 2
                    val = res.mach[infb[2], infb[3]] == infb[4] ? 1.0 : 0.0
                elseif infb[1] == 3
                    val = res.I[infb[2], infb[3]]
                else
                    val = res.used[infb[2]] ? 1.0 : 0.0
                end
            end
            out[nmb] = val
        end
        return out
    end
    nof = fill(false, NM)
    function patFrom(getv, thr::Float64)
        pt_ = zeros(Int, NJ, NT)
        pn_ = fill(false, NM)
        for j in 1:NJ, t in 1:NT
            bmx = 0; bx = -Inf; by = -Inf
            for m in 1:NM
                ex[j, t, m] || continue
                yv = getv(YN[j, t, m])
                yv >= thr || continue
                xv = getv(XN[j, t, m])
                if xv > bx + 1e-9 || (abs(xv - bx) <= 1e-9 && yv > by + 1e-12)
                    bmx = m; bx = xv; by = yv
                end
            end
            pt_[j, t] = bmx
        end
        for m in 1:NM
            if isP[m] && PN[m] != ""
                pn_[m] = getv(PN[m]) >= 0.5
            end
        end
        for j in 1:NJ, t in 1:NT
            if pt_[j, t] > 0 && isP[pt_[j, t]]
                pn_[pt_[j, t]] = true
            end
        end
        return pt_, pn_
    end
    cands = Tuple{Matrix{Int},Vector{Bool},String}[]
    rvv = get(raw_data, "variables", nothing)
    if rvv isa AbstractDict
        pr = patFrom(nmq -> tofl(get(rvv, nmq, 0.0)), 0.5)
        push!(cands, (pr[1], pr[2], "lr_current"))
    end
    agg = get(raw_data, "aggregate_primal", nothing)
    if agg isa AbstractDict
        av = get(agg, "variables", nothing)
        if av isa AbstractDict
            for th in (0.5, 0.25, 0.75)
                pr2 = patFrom(nmq -> tofl(get(av, nmq, 0.0)), th)
                push!(cands, (pr2[1], pr2[2], "aggregate_$(th)"))
            end
        end
    end
    nIt = length(itlist)
    if nIt > 0
        for ii in nIt:-1:max(1, nIt - 39)
            vsd = itlist[ii]
            pr3 = patFrom(nmq -> tofl(get(vsd, nmq, 0.0)), 0.5)
            push!(cands, (pr3[1], pr3[2], "iterate_$(ii)"))
        end
    end
    bestRes = nothing
    bestCost = Inf
    bestSrc = "none"
    nFeas = 0
    nTried = 0
    seen = Set{Vector{Int}}()
    modesR = [(true, 0.0, ord1), (true, ewt1, ord1), (true, 0.0, ord2), (false, ewt1, ord1)]
    for (cp, cpin, src) in cands
        if time() > deadline && bestRes !== nothing
            break
        end
        key = vcat(vec(cp), Int.(cpin))
        key in seen && continue
        push!(seen, key)
        gotOne = false
        for mi in 1:length(modesR)
            if mi == length(modesR) && gotOne
                break
            end
            md = modesR[mi]
            res = repair(cp, cpin, nof, md[1], md[2], md[3])
            nTried += 1
            if res.ok
                nFeas += 1
                gotOne = true
                if res.cost < bestCost
                    bestRes = res; bestCost = res.cost; bestSrc = src
                end
            end
        end
    end
    emptyPat = zeros(Int, NJ, NT)
    for pinF in (fill(false, NM), copy(isP))
        for md in ((true, 0.0, ord1), (true, ewt1, ord1), (false, 0.0, ord1), (false, ewt1, ord2), (false, 0.0, ord2), (true, ewt1, ord2))
            res = repair(emptyPat, pinF, nof, md[1], md[2], md[3])
            nTried += 1
            if res.ok
                nFeas += 1
                if res.cost < bestCost
                    bestRes = res; bestCost = res.cost; bestSrc = "fallback"
                end
            end
        end
    end
    if bestRes === nothing
        res0 = (ok = false, mach = zeros(Int, NJ, NT), xq = zeros(NJ, NT), I = zeros(NJ, NT), used = fill(false, NM), cost = Inf)
        return Dict{String,Any}("method" => "agent_generated", "variables" => buildvals(res0), "diagnostics" => Dict{String,Any}("status" => "no_feasible_found", "n_candidates" => length(cands)))
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => buildvals(bestRes), "diagnostics" => Dict{String,Any}("n_candidates" => length(cands), "n_tried" => nTried, "n_feasible" => nFeas, "best_source" => bestSrc, "best_cost" => bestCost))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bv = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv isa Real
        budget = Float64(bv)
    end
    deadline = t0 + max(0.05, 0.9 * budget - 0.6)
    model = lr.original.model
    vnames = lr.original.variable_names
    tofl(v) = v isa Real ? Float64(v) : 0.0
    fs = feasible_solution
    fsOut = Dict{String,Float64}()
    for (kx, vx) in fs
        fsOut[string(kx)] = tofl(vx)
    end
    retFS() = Dict{String,Any}("method" => "agent_generated", "variables" => fsOut, "diagnostics" => Dict{String,Any}("improved" => false))
    vinfo = Dict{String,NTuple{4,Int}}()
    for nm0 in vnames
        nmx = String(nm0)
        parts = split(nmx, '_')
        length(parts) >= 2 || continue
        kk = parts[1] == "X" ? 1 : (parts[1] == "Y" ? 2 : (parts[1] == "I" ? 3 : (parts[1] == "P" ? 4 : 0)))
        kk == 0 && continue
        ids = Int[]
        okp = true
        for pp in parts[2:end]
            vv = tryparse(Int, pp)
            if vv === nothing || vv < 1
                okp = false
                break
            end
            push!(ids, vv)
        end
        okp || continue
        if kk <= 2 && length(ids) == 3
            vinfo[nmx] = (kk, ids[1], ids[2], ids[3])
        elseif kk == 3 && length(ids) == 2
            vinfo[nmx] = (3, ids[1], ids[2], 0)
        elseif kk == 4 && length(ids) == 1
            vinfo[nmx] = (4, ids[1], 0, 0)
        end
    end
    nj = 0; nt = 0; nmm = 0
    for (_, inf) in vinfo
        if inf[1] <= 2
            nj = max(nj, inf[2]); nt = max(nt, inf[3]); nmm = max(nmm, inf[4])
        elseif inf[1] == 3
            nj = max(nj, inf[2]); nt = max(nt, inf[3])
        else
            nmm = max(nmm, inf[2])
        end
    end
    NJ = nj; NT = nt; NM = nmm
    ex = fill(false, NJ, NT, NM)
    YN = fill("", NJ, NT, NM)
    isP = fill(false, NM)
    for (nmx, inf) in vinfo
        if inf[1] == 1
            ex[inf[2], inf[3], inf[4]] = true
        elseif inf[1] == 2
            YN[inf[2], inf[3], inf[4]] = nmx
        elseif inf[1] == 4
            isP[inf[2]] = true
        end
    end
    for j in 1:NJ, t in 1:NT, m in 1:NM
        if ex[j, t, m] && YN[j, t, m] == ""
            ex[j, t, m] = false
        end
    end
    PT = zeros(NJ, NT, NM); ST = zeros(NJ, NT, NM); PE = zeros(NJ, NT, NM); SE = zeros(NJ, NT, NM)
    PC = zeros(NJ, NT, NM); SC = zeros(NJ, NT, NM); BMa = fill(Inf, NJ, NT, NM)
    D = zeros(NJ, NT); HC = zeros(NJ, NT); CAP = fill(Inf, NM, NT); EM = fill(Inf, NT); BC = zeros(NM)
    vref = Dict{VariableRef,NTuple{4,Int}}()
    for vr in all_variables(model)
        inf = get(vinfo, name(vr), nothing)
        inf === nothing || (vref[vr] = inf)
    end
    objf = objective_function(model)
    for (vr, cf) in objf.terms
        inf = get(vref, vr, nothing)
        inf === nothing && continue
        if inf[1] == 1
            PC[inf[2], inf[3], inf[4]] = cf
        elseif inf[1] == 2
            SC[inf[2], inf[3], inf[4]] = cf
        elseif inf[1] == 3
            HC[inf[2], inf[3]] = cf
        else
            BC[inf[2]] = cf
        end
    end
    for (FF, SS) in list_of_constraint_types(model)
        FF == AffExpr || continue
        for cref in all_constraints(model, FF, SS)
            cn = name(cref)
            kind = startswith(cn, "capacity_") ? 1 : (startswith(cn, "emission_") ? 2 : (startswith(cn, "balance_") ? 3 : (startswith(cn, "bigM_") ? 4 : 0)))
            kind == 0 && continue
            ids = Int[]
            for pp in split(cn, '_')
                vv = tryparse(Int, pp)
                vv === nothing || push!(ids, vv)
            end
            rhs = normalized_rhs(cref)
            fn = constraint_object(cref).func
            if kind == 1
                length(ids) >= 2 || continue
                mc = ids[end-1]; tc = ids[end]
                (1 <= mc <= NM && 1 <= tc <= NT) || continue
                CAP[mc, tc] = rhs
                for (vr, cf) in fn.terms
                    inf = get(vref, vr, nothing)
                    inf === nothing && continue
                    if inf[1] == 1
                        PT[inf[2], inf[3], inf[4]] = cf
                    elseif inf[1] == 2
                        ST[inf[2], inf[3], inf[4]] = cf
                    end
                end
            elseif kind == 2
                length(ids) >= 1 || continue
                tc = ids[end]
                (1 <= tc <= NT) || continue
                EM[tc] = rhs
                for (vr, cf) in fn.terms
                    inf = get(vref, vr, nothing)
                    inf === nothing && continue
                    if inf[1] == 1
                        PE[inf[2], inf[3], inf[4]] = cf
                    elseif inf[1] == 2
                        SE[inf[2], inf[3], inf[4]] = cf
                    end
                end
            elseif kind == 3
                length(ids) >= 2 || continue
                jc = ids[end-1]; tc = ids[end]
                (1 <= jc <= NJ && 1 <= tc <= NT) || continue
                D[jc, tc] = rhs
            else
                length(ids) >= 3 || continue
                jc = ids[end-2]; tc = ids[end-1]; mc = ids[end]
                (1 <= jc <= NJ && 1 <= tc <= NT && 1 <= mc <= NM) || continue
                BMa[jc, tc, mc] = 0.0
                for (vr, cf) in fn.terms
                    inf = get(vref, vr, nothing)
                    inf === nothing && continue
                    if inf[1] == 2
                        BMa[jc, tc, mc] = max(0.0, -cf)
                    end
                end
            end
        end
    end
    TOLQ = 1e-9
    CMARG = [isfinite(CAP[m, t]) ? 1e-7 * max(1.0, abs(CAP[m, t])) : 0.0 for m in 1:NM, t in 1:NT]
    EMARG = [isfinite(EM[t]) ? 1e-7 * max(1.0, abs(EM[t])) : 0.0 for t in 1:NT]
    spc = 0.0; spe = 0.0; maxpc = 0.0
    for j in 1:NJ, t in 1:NT, m in 1:NM
        if ex[j, t, m]
            spc += PC[j, t, m]; spe += PE[j, t, m]; maxpc = max(maxpc, PC[j, t, m])
        end
    end
    PENU = 2.0 * maxpc + 1.0
    ewt1 = spe > 0 ? spc / spe : 0.0
    ncap = [count(m -> any(t -> ex[j, t, m], 1:NT), 1:NM) for j in 1:NJ]
    ord1 = sort(collect(1:NJ), by = j -> (ncap[j], j))
    dtot = [sum(D[j, :]) for j in 1:NJ]
    ord2 = sort(collect(1:NJ), by = j -> (-dtot[j], j))
    itlist = Any[]
    itsr = get(raw_data, "iterates", nothing)
    if itsr isa AbstractVector
        for it in itsr
            if it isa AbstractDict
                vs = get(it, "variables", nothing)
                vs isa AbstractDict && push!(itlist, vs)
            end
        end
    end
    FREQ = zeros(NJ, NT, NM)
    for vs in itlist
        for (kx, vx) in vs
            inf = get(vinfo, string(kx), nothing)
            if inf !== nothing && inf[1] == 2 && tofl(vx) >= 0.5
                FREQ[inf[2], inf[3], inf[4]] += 1.0
            end
        end
    end
    if length(itlist) > 0
        FREQ ./= length(itlist)
    end
    function repair(pat::Matrix{Int}, pinit::Vector{Bool}, forbid::Vector{Bool}, ext::Bool, ewt::Float64, ord::Vector{Int})
        mach = zeros(Int, NJ, NT)
        xq = zeros(Float64, NJ, NT)
        capU = zeros(Float64, NM, NT)
        emU = zeros(Float64, NT)
        purch = copy(pinit)
        inv = zeros(Float64, NJ)
        Ifin = zeros(Float64, NJ, NT)
        used = fill(false, NM)
        failres = (ok = false, mach = mach, xq = xq, I = Ifin, used = used, cost = Inf)
        function roomNew(j::Int, t::Int, m::Int)
            crn = CAP[m, t] - capU[m, t] - ST[j, t, m] - CMARG[m, t]
            ern = EM[t] - emU[t] - SE[j, t, m] - EMARG[t]
            if crn < 0.0 || ern < 0.0
                return -1.0
            end
            rn = BMa[j, t, m]
            if PT[j, t, m] > 0.0
                rn = min(rn, crn / PT[j, t, m])
            end
            if PE[j, t, m] > 0.0
                rn = min(rn, ern / PE[j, t, m])
            end
            return rn
        end
        function roomEx(j::Int, t::Int)
            me = mach[j, t]
            me == 0 && return 0.0
            cre = CAP[me, t] - capU[me, t] - CMARG[me, t]
            ere = EM[t] - emU[t] - EMARG[t]
            rx = BMa[j, t, me] - xq[j, t]
            if PT[j, t, me] > 0.0
                rx = min(rx, cre / PT[j, t, me])
            end
            if PE[j, t, me] > 0.0
                rx = min(rx, ere / PE[j, t, me])
            end
            return max(rx, 0.0)
        end
        function doOpen(j::Int, t::Int, m::Int, q::Float64)
            mach[j, t] = m
            xq[j, t] = q
            capU[m, t] += ST[j, t, m] + PT[j, t, m] * q
            emU[t] += SE[j, t, m] + PE[j, t, m] * q
            if isP[m]
                purch[m] = true
            end
            return nothing
        end
        function doAdd(j::Int, t::Int, q::Float64)
            ma = mach[j, t]
            xq[j, t] += q
            capU[ma, t] += PT[j, t, ma] * q
            emU[t] += PE[j, t, ma] * q
            return nothing
        end
        function pick(j::Int, t::Int, need::Float64, tg::Float64, p::Int)
            if p > 0 && ex[j, t, p] && !forbid[p]
                rp0 = roomNew(j, t, p)
                if rp0 > TOLQ && rp0 >= need - TOLQ
                    return p
                end
            end
            bestm = 0; bsc = Inf; bfe = false; brm = 0.0
            for m in 1:NM
                (ex[j, t, m] && !forbid[m]) || continue
                rp = roomNew(j, t, m)
                rp > TOLQ || continue
                fe = rp >= need - TOLQ
                qp = min(tg, rp)
                scr = SC[j, t, m] + ((isP[m] && !purch[m]) ? BC[m] : 0.0) + ewt * SE[j, t, m] + (PC[j, t, m] + ewt * PE[j, t, m]) * qp + PENU * max(tg - qp, 0.0)
                scr *= (1.0 - 0.3 * FREQ[j, t, m])
                if fe
                    if !bfe || scr < bsc
                        bestm = m; bsc = scr; bfe = true
                    end
                elseif !bfe && rp > brm
                    bestm = m; brm = rp
                end
            end
            return bestm
        end
        function lotTarget(j::Int, t::Int)
            sl = 0.0
            ul = t
            while true
                sl += D[j, ul]
                ul += 1
                if ul > NT || pat[j, ul] != 0
                    break
                end
            end
            return sl - inv[j]
        end
        function shiftEx(j::Int, t::Int, sh::Float64)
            s1 = t - 1
            while s1 >= 1 && sh > TOLQ
                if mach[j, s1] > 0
                    q1 = min(sh, roomEx(j, s1))
                    if q1 > TOLQ
                        doAdd(j, s1, q1)
                        inv[j] += q1
                        sh -= q1
                    end
                end
                s1 -= 1
            end
            return sh
        end
        function openEarlier(j::Int, t::Int, sh::Float64)
            s2 = t - 1
            while s2 >= 1 && sh > TOLQ
                if mach[j, s2] == 0
                    m2 = pick(j, s2, sh, sh, 0)
                    if m2 > 0
                        q2 = min(sh, roomNew(j, s2, m2))
                        if q2 > TOLQ
                            doOpen(j, s2, m2, q2)
                            inv[j] += q2
                            sh -= q2
                        end
                    end
                end
                s2 -= 1
            end
            return sh
        end
        for t in 1:NT
            for j in ord
                shortA = D[j, t] - inv[j]
                shortA > TOLQ || continue
                pA = pat[j, t]
                if pA != 0
                    tgA = max(lotTarget(j, t), shortA)
                    mA = pick(j, t, shortA, tgA, pA)
                    if mA > 0
                        qA = min(shortA, roomNew(j, t, mA))
                        if qA > TOLQ
                            doOpen(j, t, mA, qA)
                            shortA -= qA
                        end
                    end
                    if shortA > TOLQ
                        shortA = shiftEx(j, t, shortA)
                    end
                else
                    shortA = shiftEx(j, t, shortA)
                    if shortA > TOLQ
                        tgA = max(lotTarget(j, t), shortA)
                        mA = pick(j, t, shortA, tgA, 0)
                        if mA > 0
                            qA = min(shortA, roomNew(j, t, mA))
                            if qA > TOLQ
                                doOpen(j, t, mA, qA)
                                shortA -= qA
                            end
                        end
                    end
                end
                if shortA > TOLQ
                    shortA = openEarlier(j, t, shortA)
                end
                if shortA > 1e-7
                    return failres
                end
            end
            if ext
                for j in ord
                    (pat[j, t] != 0 || mach[j, t] > 0) || continue
                    extA = lotTarget(j, t) - xq[j, t]
                    extA > 1e-6 || continue
                    if mach[j, t] > 0
                        qB = min(extA, roomEx(j, t))
                        if qB > TOLQ
                            doAdd(j, t, qB)
                        end
                    else
                        mB = pick(j, t, 0.0, extA, pat[j, t])
                        if mB > 0
                            qB = min(extA, roomNew(j, t, mB))
                            if qB > 1e-6
                                doOpen(j, t, mB, qB)
                            end
                        end
                    end
                end
            end
            for j in 1:NJ
                inv[j] += xq[j, t] - D[j, t]
            end
        end
        costA = 0.0
        for j in 1:NJ
            prevA = 0.0
            for t in 1:NT
                vA = prevA + xq[j, t] - D[j, t]
                if vA < -1e-6
                    return failres
                end
                vA = max(vA, 0.0)
                Ifin[j, t] = vA
                prevA = vA
                costA += HC[j, t] * vA
                mz = mach[j, t]
                if mz > 0
                    costA += SC[j, t, mz] + PC[j, t, mz] * xq[j, t]
                    used[mz] = true
                end
            end
        end
        for m in 1:NM
            if used[m] && isP[m]
                costA += BC[m]
            end
        end
        return (ok = true, mach = mach, xq = xq, I = Ifin, used = used, cost = costA)
    end
    function buildvals(res)
        out = Dict{String,Float64}()
        for nm0 in vnames
            nmb = String(nm0)
            infb = get(vinfo, nmb, nothing)
            val = 0.0
            if infb !== nothing
                if infb[1] == 1
                    val = res.mach[infb[2], infb[3]] == infb[4] ? res.xq[infb[2], infb[3]] : 0.0
                elseif infb[1] == 2
                    val = res.mach[infb[2], infb[3]] == infb[4] ? 1.0 : 0.0
                elseif infb[1] == 3
                    val = res.I[infb[2], infb[3]]
                else
                    val = res.used[infb[2]] ? 1.0 : 0.0
                end
            end
            out[nmb] = val
        end
        return out
    end
    nof = fill(false, NM)
    pat0 = zeros(Int, NJ, NT)
    pin0 = fill(false, NM)
    for (nmx, inf) in vinfo
        vv = tofl(get(fs, nmx, 0.0))
        if inf[1] == 2 && vv >= 0.5 && ex[inf[2], inf[3], inf[4]]
            pat0[inf[2], inf[3]] = inf[4]
        elseif inf[1] == 4 && vv >= 0.5
            pin0[inf[2]] = true
        end
    end
    feasCost = 0.0
    for (vr, cf) in objf.terms
        feasCost += cf * tofl(get(fs, name(vr), 0.0))
    end
    modes = [(true, 0.0, ord1), (true, ewt1, ord1), (true, 0.0, ord2), (true, ewt1, ord2)]
    cur = (ok = false, mach = zeros(Int, NJ, NT), xq = zeros(NJ, NT), I = zeros(NJ, NT), used = fill(false, NM), cost = Inf)
    for md in modes
        rs = repair(pat0, pin0, nof, md[1], md[2], md[3])
        if rs.ok && rs.cost < cur.cost
            cur = rs
        end
    end
    if !cur.ok
        for md in ((false, 0.0, ord1), (false, ewt1, ord2))
            rs = repair(pat0, pin0, nof, md[1], md[2], md[3])
            if rs.ok && rs.cost < cur.cost
                cur = rs
            end
        end
    end
    HCc = zeros(NJ, NT + 1)
    for j in 1:NJ, t in 1:NT
        HCc[j, t + 1] = HCc[j, t] + HC[j, t]
    end
    maxBMj = zeros(NJ)
    for j in 1:NJ, t in 1:NT, m in 1:NM
        if ex[j, t, m]
            maxBMj[j] = max(maxBMj[j], BMa[j, t, m])
        end
    end
    function mkres(mach::Matrix{Int}, xq::Matrix{Float64})
        Ifin = zeros(Float64, NJ, NT)
        used = fill(false, NM)
        costA = 0.0
        for j in 1:NJ
            prevA = 0.0
            for t in 1:NT
                vA = prevA + xq[j, t] - D[j, t]
                if vA < -1e-6
                    return (ok = false, mach = mach, xq = xq, I = Ifin, used = used, cost = Inf)
                end
                vA = max(vA, 0.0)
                Ifin[j, t] = vA
                prevA = vA
                costA += HC[j, t] * vA
                mz = mach[j, t]
                if mz > 0
                    costA += SC[j, t, mz] + PC[j, t, mz] * xq[j, t]
                    used[mz] = true
                end
            end
        end
        for m in 1:NM
            if used[m] && isP[m]
                costA += BC[m]
            end
        end
        return (ok = true, mach = mach, xq = xq, I = Ifin, used = used, cost = costA)
    end
    function itemDP!(mach::Matrix{Int}, xq::Matrix{Float64}, j::Int)
        capU = zeros(NM, NT)
        emU = zeros(NT)
        usedO = fill(false, NM)
        for jj in 1:NJ
            jj == j && continue
            for t in 1:NT
                m = mach[jj, t]
                m > 0 || continue
                capU[m, t] += ST[jj, t, m] + PT[jj, t, m] * xq[jj, t]
                emU[t] += SE[jj, t, m] + PE[jj, t, m] * xq[jj, t]
                usedO[m] = true
            end
        end
        f = fill(Inf, NT + 1)
        f[1] = 0.0
        pu = zeros(Int, NT + 1)
        pmach = zeros(Int, NT + 1)
        pqv = zeros(Float64, NT + 1)
        for t in 1:NT
            isfinite(f[t]) || continue
            if D[j, t] <= 1e-12 && f[t] < f[t + 1]
                f[t + 1] = f[t]; pu[t + 1] = t; pmach[t + 1] = 0; pqv[t + 1] = 0.0
            end
            q = 0.0
            hold = 0.0
            for u in (t + 1):(NT + 1)
                r = u - 1
                q += D[j, r]
                hold += D[j, r] * (HCc[j, r] - HCc[j, t])
                q > maxBMj[j] && break
                bcc = Inf
                bm = 0
                for m in 1:NM
                    ex[j, t, m] || continue
                    q <= BMa[j, t, m] || continue
                    capU[m, t] + ST[j, t, m] + PT[j, t, m] * q <= CAP[m, t] - CMARG[m, t] || continue
                    emU[t] + SE[j, t, m] + PE[j, t, m] * q <= EM[t] - EMARG[t] || continue
                    cc = SC[j, t, m] + PC[j, t, m] * q + ((isP[m] && !usedO[m]) ? BC[m] : 0.0)
                    if cc < bcc
                        bcc = cc; bm = m
                    end
                end
                bm > 0 || continue
                v = f[t] + hold + bcc
                if v < f[u] - 1e-12
                    f[u] = v; pu[u] = t; pmach[u] = bm; pqv[u] = q
                end
            end
        end
        isfinite(f[NT + 1]) || return false
        for t in 1:NT
            mach[j, t] = 0
            xq[j, t] = 0.0
        end
        u = NT + 1
        while u > 1
            t = pu[u]
            m = pmach[u]
            if m > 0
                mach[j, t] = m
                xq[j, t] = pqv[u]
            end
            u = t
        end
        return true
    end
    machF = zeros(Int, NJ, NT)
    xqF = zeros(Float64, NJ, NT)
    for (nmx, inf) in vinfo
        if inf[1] == 2 && ex[inf[2], inf[3], inf[4]] && tofl(get(fs, nmx, 0.0)) >= 0.5
            machF[inf[2], inf[3]] = inf[4]
        end
    end
    for (nmx, inf) in vinfo
        if inf[1] == 1 && ex[inf[2], inf[3], inf[4]]
            vX = tofl(get(fs, nmx, 0.0))
            if vX > 0.0 && machF[inf[2], inf[3]] == inf[4]
                xqF[inf[2], inf[3]] += vX
            end
        end
    end
    rF = mkres(machF, xqF)
    if rF.ok && rF.cost < cur.cost
        cur = rF
    end
    if !cur.ok
        return retFS()
    end
    nEvalR = Ref(0)
    MoveT = Tuple{Matrix{Int},Vector{Bool},Vector{Bool}}
    function tryList(cl, md, ccost, dl)
        for c in cl
            if time() > dl
                return nothing
            end
            rt = repair(c[1], c[2], c[3], md[1], md[2], md[3])
            nEvalR[] += 1
            if rt.ok && rt.cost < ccost - 1e-7 * max(1.0, abs(ccost))
                return rt
            end
        end
        return nothing
    end
    function neighborScan(c, md, dl)
        curPat = c.mach
        curUsed = c.used
        curCost = c.cost
        for m in 1:NM
            isP[m] || continue
            time() > dl && return nothing
            cl = MoveT[]
            if curUsed[m]
                p = copy(curPat)
                for j in 1:NJ, t in 1:NT
                    if p[j, t] == m
                        p[j, t] = -1
                    end
                end
                pin = copy(curUsed); pin[m] = false
                fb = copy(nof); fb[m] = true
                push!(cl, (p, pin, fb))
            else
                p = copy(curPat)
                ch = false
                for j in 1:NJ, t in 1:NT
                    m0 = p[j, t]
                    (m0 > 0 && ex[j, t, m]) || continue
                    q = c.xq[j, t]
                    if SC[j, t, m] + (PC[j, t, m] + ewt1 * PE[j, t, m]) * q < SC[j, t, m0] + (PC[j, t, m0] + ewt1 * PE[j, t, m0]) * q - 1e-9
                        p[j, t] = m
                        ch = true
                    end
                end
                pin = copy(curUsed); pin[m] = true
                if ch
                    push!(cl, (p, pin, copy(nof)))
                end
                for m2 in 1:NM
                    (isP[m2] && curUsed[m2] && m2 != m) || continue
                    p2 = copy(p)
                    for j in 1:NJ, t in 1:NT
                        if p2[j, t] == m2
                            p2[j, t] = ex[j, t, m] ? m : -1
                        end
                    end
                    pin2 = copy(pin); pin2[m2] = false
                    fb2 = copy(nof); fb2[m2] = true
                    push!(cl, (p2, pin2, fb2))
                end
            end
            r = tryList(cl, md, curCost, dl)
            r === nothing || return r
        end
        lst = Tuple{Float64,Int,Int}[]
        for j in 1:NJ, t in 1:NT
            if curPat[j, t] > 0
                push!(lst, (-SC[j, t, curPat[j, t]], j, t))
            end
        end
        sort!(lst)
        for (_, j, t) in lst
            time() > dl && return nothing
            m = curPat[j, t]
            cl = MoveT[]
            p1 = copy(curPat); p1[j, t] = 0
            push!(cl, (p1, curUsed, nof))
            tp = t - 1
            while tp >= 1 && curPat[j, tp] == 0
                tp -= 1
            end
            if tp >= 1
                mp = curPat[j, tp]
                for m2 in 1:NM
                    (m2 != mp && ex[j, tp, m2] && !(isP[m2] && !curUsed[m2])) || continue
                    p2 = copy(curPat); p2[j, t] = 0; p2[j, tp] = m2
                    push!(cl, (p2, curUsed, nof))
                end
            end
            if t > 1 && curPat[j, t-1] == 0
                p3 = copy(curPat); p3[j, t] = 0; p3[j, t-1] = ex[j, t-1, m] ? m : -1
                push!(cl, (p3, curUsed, nof))
            end
            if t < NT && curPat[j, t+1] == 0
                p4 = copy(curPat); p4[j, t] = 0; p4[j, t+1] = ex[j, t+1, m] ? m : -1
                push!(cl, (p4, curUsed, nof))
            end
            r = tryList(cl, md, curCost, dl)
            r === nothing || return r
        end
        for j in 1:NJ, t in 1:NT
            m0 = curPat[j, t]
            m0 > 0 || continue
            time() > dl && return nothing
            alts = [mm for mm in 1:NM if mm != m0 && ex[j, t, mm] && !(isP[mm] && !curUsed[mm])]
            isempty(alts) && continue
            sort!(alts, by = mm -> (PC[j, t, mm] + ewt1 * PE[j, t, mm], mm))
            cl = MoveT[]
            for mm in alts
                pq = copy(curPat); pq[j, t] = mm
                push!(cl, (pq, curUsed, nof))
            end
            r = tryList(cl, md, curCost, dl)
            r === nothing || return r
        end
        capUse = zeros(NM, NT)
        for j in 1:NJ, t in 1:NT
            mu = curPat[j, t]
            if mu > 0
                capUse[mu, t] += ST[j, t, mu] + PT[j, t, mu] * c.xq[j, t]
            end
        end
        for t in 1:NT, m in 1:NM
            (isfinite(CAP[m, t]) && CAP[m, t] > 0 && capUse[m, t] >= 0.9 * CAP[m, t]) || continue
            time() > dl && return nothing
            items = [j for j in 1:NJ if curPat[j, t] == m]
            length(items) >= 2 || continue
            for j1 in items, j2 in items
                j1 == j2 && continue
                nx = t + 1
                while nx <= NT && curPat[j2, nx] == 0
                    nx += 1
                end
                nx <= NT || continue
                cl = MoveT[]
                alts = [mm for mm in 1:NM if mm != m && ex[j1, t, mm] && !(isP[mm] && !curUsed[mm])]
                sort!(alts, by = mm -> (PC[j1, t, mm] + ewt1 * PE[j1, t, mm], mm))
                for mm in alts[1:min(2, length(alts))]
                    pe1 = copy(curPat); pe1[j1, t] = mm; pe1[j2, nx] = 0
                    push!(cl, (pe1, curUsed, nof))
                end
                pe2 = copy(curPat); pe2[j1, t] = 0; pe2[j2, nx] = 0
                push!(cl, (pe2, curUsed, nof))
                r = tryList(cl, md, curCost, dl)
                r === nothing || return r
            end
        end
        return nothing
    end
    nDpImp = Ref(0)
    function dpPass(c, dl)
        best = c
        improved = true
        while improved && time() < dl
            improved = false
            for j in ord2
                time() < dl || break
                machD = copy(best.mach)
                xqD = copy(best.xq)
                itemDP!(machD, xqD, j) || continue
                rD = mkres(machD, xqD)
                if rD.ok && rD.cost < best.cost - 1e-7 * max(1.0, abs(best.cost))
                    best = rD
                    improved = true
                    nDpImp[] += 1
                end
            end
        end
        return best
    end
    function descend(c0, dl)
        c = c0
        nsImp = true
        while nsImp && time() < dl
            nsImp = false
            cd = dpPass(c, dl)
            if cd.cost < c.cost - 1e-7 * max(1.0, abs(c.cost))
                c = cd
            end
            for mi in 1:length(modes)
                time() < dl || break
                md = modes[mi]
                while time() < dl
                    r = neighborScan(c, md, dl)
                    r === nothing && break
                    c = r
                    nsImp = true
                end
            end
        end
        return c
    end
    seedR = Ref{UInt64}(0x2545f4914f6cdd1d)
    function rnd(n)
        s = seedR[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        seedR[] = s
        return Int((s >> 33) % UInt64(max(n, 1))) + 1
    end
    function perturb(c)
        p = copy(c.mach)
        pin = copy(c.used)
        fb = copy(nof)
        setups = Tuple{Int,Int}[]
        for j in 1:NJ, t in 1:NT
            p[j, t] > 0 && push!(setups, (j, t))
        end
        isempty(setups) && return (p, pin, fb)
        kind = rnd(7)
        k = 1 + rnd(min(3, length(setups)))
        if kind == 1
            for _ in 1:k
                jt = setups[rnd(length(setups))]
                p[jt[1], jt[2]] = 0
            end
        elseif kind == 2
            for _ in 1:k
                jt = setups[rnd(length(setups))]
                j = jt[1]; t = jt[2]
                m = p[j, t]
                m > 0 || continue
                t2 = rnd(2) == 1 ? t - 1 : t + 1
                (1 <= t2 <= NT && p[j, t2] == 0) || continue
                p[j, t] = 0
                p[j, t2] = ex[j, t2, m] ? m : -1
            end
        elseif kind == 3
            for _ in 1:k
                jt = setups[rnd(length(setups))]
                j = jt[1]; t = jt[2]
                alts = [mm for mm in 1:NM if ex[j, t, mm] && mm != p[j, t]]
                isempty(alts) && continue
                mm = alts[rnd(length(alts))]
                p[j, t] = mm
                if isP[mm]
                    pin[mm] = true
                end
            end
        elseif kind == 4
            for _ in 1:k
                jt = setups[rnd(length(setups))]
                j = jt[1]; t = jt[2]
                p[j, t] > 0 || continue
                tp = t - 1
                while tp >= 1 && p[j, tp] == 0
                    tp -= 1
                end
                tp >= 1 || continue
                p[j, t] = 0
                p[j, tp] = -1
            end
        elseif kind == 5
            j = setups[rnd(length(setups))][1]
            L = 1 + rnd(5)
            for t in 1:NT
                p[j, t] = ((t - 1) % L == 0) ? -1 : 0
            end
        elseif kind == 6
            jt = setups[rnd(length(setups))]
            t = jt[2]
            m = p[jt[1], t]
            for j in 1:NJ
                if p[j, t] == m
                    p[j, t] = rnd(3) == 1 ? 0 : -1
                end
            end
        else
            unusedP = [m for m in 1:NM if isP[m] && !c.used[m]]
            usedP = [m for m in 1:NM if isP[m] && c.used[m]]
            if !isempty(unusedP) && (isempty(usedP) || rnd(2) == 1)
                m = unusedP[rnd(length(unusedP))]
                pin[m] = true
                for j in 1:NJ, t in 1:NT
                    if p[j, t] > 0 && ex[j, t, m] && rnd(2) == 1
                        p[j, t] = m
                    end
                end
            elseif !isempty(usedP)
                m = usedP[rnd(length(usedP))]
                for j in 1:NJ, t in 1:NT
                    if p[j, t] == m
                        p[j, t] = -1
                    end
                end
                pin[m] = false
                fb[m] = true
            else
                for _ in 1:k
                    jt = setups[rnd(length(setups))]
                    p[jt[1], jt[2]] = 0
                end
            end
        end
        return (p, pin, fb)
    end
    function ruinDP(c)
        machR = copy(c.mach)
        xqR = copy(c.xq)
        items = Int[]
        kd = rnd(3)
        if kd == 1
            k = 2 + rnd(3)
            for _ in 1:k
                jr = rnd(NJ)
                jr in items || push!(items, jr)
            end
        elseif kd == 2
            setups = Tuple{Int,Int}[]
            for j in 1:NJ, t in 1:NT
                machR[j, t] > 0 && push!(setups, (j, t))
            end
            isempty(setups) && return nothing
            jt = setups[rnd(length(setups))]
            mR = machR[jt[1], jt[2]]
            for j in 1:NJ
                if machR[j, jt[2]] == mR && length(items) < 6
                    push!(items, j)
                end
            end
            jr = rnd(NJ)
            jr in items || push!(items, jr)
        else
            tR = rnd(NT)
            cand = [j for j in 1:NJ if machR[j, tR] > 0]
            isempty(cand) && return nothing
            for _ in 1:3
                jr = cand[rnd(length(cand))]
                jr in items || push!(items, jr)
            end
        end
        isempty(items) && return nothing
        for j in items, t in 1:NT
            machR[j, t] = 0
            xqR[j, t] = 0.0
        end
        nI = length(items)
        for i in nI:-1:2
            k2 = rnd(i)
            tmp = items[i]; items[i] = items[k2]; items[k2] = tmp
        end
        for j in items
            itemDP!(machR, xqR, j) || return nothing
        end
        rR = mkres(machR, xqR)
        return rR.ok ? rR : nothing
    end
    bestS = descend(cur, deadline)
    curS = bestS
    nIls = 0
    nNoImp = 0
    nBestUpd = 0
    nRuin = 0
    while time() < deadline
        nIls += 1
        stS = nothing
        if rnd(3) == 1
            stS = ruinDP(curS)
            if stS !== nothing
                nRuin += 1
            end
        end
        if stS === nothing
            ppP, pinP, fbP = perturb(curS)
            mi0 = rnd(length(modes))
            for q in 0:(length(modes) - 1)
                mdq = modes[((mi0 - 1 + q) % length(modes)) + 1]
                rq = repair(ppP, pinP, fbP, mdq[1], mdq[2], mdq[3])
                nEvalR[] += 1
                if rq.ok
                    stS = rq
                    break
                end
            end
        end
        if stS === nothing
            nNoImp += 1
            if nNoImp >= 30
                curS = bestS
                nNoImp = 0
            end
            continue
        end
        stS = descend(stS, deadline)
        if stS.cost < bestS.cost - 1e-7 * max(1.0, abs(bestS.cost))
            bestS = stS
            curS = stS
            nNoImp = 0
            nBestUpd += 1
        else
            nNoImp += 1
            if stS.cost <= bestS.cost + 0.01 * abs(bestS.cost)
                curS = stS
            end
            if nNoImp >= 30
                curS = bestS
                nNoImp = 0
            end
        end
    end
    if bestS.ok && bestS.cost < feasCost - 1e-7 * max(1.0, abs(feasCost))
        return Dict{String,Any}("method" => "agent_generated", "variables" => buildvals(bestS), "diagnostics" => Dict{String,Any}("improved" => true, "start_cost" => feasCost, "final_cost" => bestS.cost, "n_eval" => nEvalR[], "n_ils" => nIls, "n_best_updates" => nBestUpd, "n_ruin_ok" => nRuin, "n_dp_imp" => nDpImp[]))
    end
    return retFS()
end