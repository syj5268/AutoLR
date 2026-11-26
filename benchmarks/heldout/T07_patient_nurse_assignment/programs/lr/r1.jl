function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    cfg = Dict{String,Any}()
    for (ck, cv) in primal_cfg
        cfg[string(ck)] = cv
    end
    cfg["_agent_mode"] = "recover"
    return generated_primal_improvement(lr, raw_data, Dict{String,Float64}(); optimizer=optimizer, primal_cfg=cfg)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    bval = get(primal_cfg, "max_runtime_sec", 30.0)
    budget_s = (bval isa Real && isfinite(Float64(bval)) && Float64(bval) > 0) ? Float64(bval) : 30.0
    agent_mode = string(get(primal_cfg, "_agent_mode", "improve"))
    is_rec = agent_mode == "recover"
    deadline = is_rec ? t_start + max(0.2, min(0.3 * budget_s, budget_s - 2.0)) : t_start + max(0.02, 0.9 * budget_s - 0.6)
    function fallback_result(note)
        fv = Dict{String,Float64}()
        for (k0, v0) in feasible_solution
            fv[string(k0)] = Float64(v0)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => fv, "diagnostics" => Dict{String,Any}("note" => string(note)))
    end
    function main_body()
        orig = lr.original
        model = orig.model
        vnames = String[string(vn) for vn in orig.variable_names]
        nV = length(vnames)
        nameidx = Dict{String,Int}()
        for i in 1:nV
            nameidx[vnames[i]] = i
        end
        function pint(str::AbstractString)
            out = Int[]
            for q in split(str, "_")
                v = tryparse(Int, q)
                v === nothing && return Int[]
                push!(out, v)
            end
            return out
        end
        function set_rhs(st)
            try
                return Float64(st.upper)
            catch
            end
            try
                return Float64(st.lower)
            catch
            end
            try
                return Float64(st.value)
            catch
            end
            return NaN
        end
        prefixes = ("vio_fair_shift", "vio_fair", "vio_gender", "vio_skill", "vio_load", "f_in_room", "m_in_room", "in_room", "age_group_max", "age_group_min", "ever_assigned", "both_rooms", "trans", "dist", "y", "x")
        explen = (3, 2, 2, 2, 2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 3, 3)
        K_VFS = 1; K_VF = 2; K_VG = 3; K_VS = 4; K_VL = 5; K_F = 6; K_M = 7; K_IN = 8
        K_AMAX = 9; K_AMIN = 10; K_EV = 11; K_BOTH = 12; K_TR = 13; K_DIST = 14; K_Y = 15; K_X = 16
        vkind = zeros(Int, nV)
        vidx = [Int[] for i1 in 1:nV]
        for i in 1:nV
            nmv = vnames[i]
            for kp in 1:length(prefixes)
                pre = prefixes[kp]
                if startswith(nmv, pre * "_")
                    idv = pint(nmv[length(pre)+2:end])
                    if length(idv) == explen[kp]
                        vkind[i] = kp; vidx[i] = idv
                        break
                    end
                end
            end
        end
        dims = let a1 = 0, a2 = 0, a3 = 0, a4 = 0
            for i in 1:nV
                kv = vkind[i]; id = vidx[i]
                if kv == K_Y
                    a1 = max(a1, id[1]); a3 = max(a3, id[2]); a4 = max(a4, id[3])
                elseif kv == K_X
                    a1 = max(a1, id[1]); a2 = max(a2, id[2]); a4 = max(a4, id[3])
                elseif kv == K_EV
                    a1 = max(a1, id[1]); a2 = max(a2, id[2])
                elseif kv == K_IN
                    a2 = max(a2, id[1]); a3 = max(a3, id[2]); a4 = max(a4, id[3])
                elseif kv == K_DIST || kv == K_VL
                    a2 = max(a2, id[1]); a4 = max(a4, id[2])
                elseif kv == K_F || kv == K_M || kv == K_VG || kv == K_AMAX || kv == K_AMIN
                    a3 = max(a3, id[1]); a4 = max(a4, id[2])
                elseif kv == K_TR || kv == K_VS
                    a1 = max(a1, id[1]); a4 = max(a4, id[2])
                end
            end
            (max(a1, 1), max(a2, 1), max(a3, 1), max(3, 3 * cld(a4, 3)))
        end
        nP, nN, nR, nS = dims
        hasY = falses(nP, nS); xok = falses(nP, nN, nS); works = falses(nN, nS)
        hasT = falses(nP, nS + 1); hasSk = falses(nP, nS)
        ycost = zeros(nP, nR, nS); evc = zeros(nP, nN); isPrev = falses(nP, nN)
        ocoef = zeros(nV); wk = zeros(16)
        fem = fill(-1, nP); age = zeros(nP); beds = fill(nP, nR, nS); forb0 = falses(nP, nR)
        qual = falses(nP, nN, nS); wl = zeros(nP, nS); ML = zeros(nN, nS)
        DB = zeros(nR, nR, nS); DI = zeros(nR, nS); bigM = [12.0, 12.0]
        for i in 1:nV
            kv = vkind[i]; id = vidx[i]
            if kv == K_Y
                hasY[id[1], id[3]] = true
            elseif kv == K_X
                xok[id[1], id[2], id[3]] = true; works[id[2], id[3]] = true
            elseif kv == K_DIST
                works[id[1], id[2]] = true
            elseif kv == K_TR
                (0 <= id[2] <= nS) && (hasT[id[1], id[2] + 1] = true)
            elseif kv == K_VS
                hasSk[id[1], id[2]] = true
            end
        end
        objf = objective_function(model)
        for (vr, cf) in objf.terms
            ii = get(nameidx, name(vr), 0)
            ii == 0 && continue
            ocoef[ii] += cf
        end
        obj_const = Float64(objf.constant)
        for i in 1:nV
            kv = vkind[i]; cf = ocoef[i]
            kv == 0 && continue
            cf != 0.0 && (wk[kv] = cf)
            id = vidx[i]
            if kv == K_Y
                ycost[id[1], id[2], id[3]] = cf
            elseif kv == K_EV
                evc[id[1], id[2]] = cf
            end
        end
        rhsd = Dict{String,Float64}()
        for rec in orig.constraint_data
            cnm = string(rec.name)
            rhsd[cnm] = Float64(rec.rhs)
            if startswith(cnm, "c22_") && rec.sense == :eq
                id2 = pint(cnm[5:end])
                if length(id2) == 2 && 1 <= id2[1] <= nP && 1 <= id2[2] <= nN
                    isPrev[id2[1], id2[2]] = true
                end
            end
        end
        wanted = ("c11_", "c12_", "c15_", "c16_", "c17_", "c18_", "c21_", "c22_", "c23_", "c28_")
        for (Ft, St) in list_of_constraint_types(model)
            for cref in all_constraints(model, Ft, St)
                cn = name(cref)
                length(cn) >= 6 || continue
                cpre = cn[1:4]
                cpre in wanted || continue
                cid = pint(cn[5:end])
                isempty(cid) && continue
                cobj = constraint_object(cref)
                if cpre == "c22_"
                    if length(cid) == 2 && 1 <= cid[1] <= nP && 1 <= cid[2] <= nN && occursin("EqualTo", string(typeof(cobj.set)))
                        isPrev[cid[1], cid[2]] = true
                    end
                    continue
                end
                fn = cobj.func
                fn isa GenericAffExpr || continue
                rhsv = get(rhsd, cn, NaN)
                if !isfinite(rhsv)
                    rhsv = set_rhs(cobj.set)
                end
                if cpre == "c11_"
                    if length(cid) == 2 && 1 <= cid[1] <= nR && 1 <= cid[2] <= nS && isfinite(rhsv)
                        beds[cid[1], cid[2]] = floor(Int, rhsv + 1e-6)
                    end
                elseif cpre == "c12_"
                    if 1 <= cid[1] <= nP
                        for (vr, cf) in fn.terms
                            ii = get(nameidx, name(vr), 0)
                            ii == 0 && continue
                            if vkind[ii] == K_F
                                fem[cid[1]] = 1
                            elseif vkind[ii] == K_M
                                fem[cid[1]] = 0
                            end
                        end
                    end
                elseif cpre == "c15_"
                    if length(cid) == 2 && 1 <= cid[1] <= nP && 1 <= cid[2] <= nR
                        forb0[cid[1], cid[2]] = true
                    end
                elseif cpre == "c16_" || cpre == "c17_" || cpre == "c18_"
                    for (vr, cf) in fn.terms
                        ii = get(nameidx, name(vr), 0)
                        (ii == 0 || vkind[ii] != K_Y) && continue
                        if cpre == "c16_"
                            (1 <= cid[1] <= nP) && (age[cid[1]] = -cf)
                        elseif cpre == "c17_"
                            bigM[1] = abs(cf)
                        else
                            bigM[2] = abs(cf)
                        end
                    end
                elseif cpre == "c21_"
                    for (vr, cf) in fn.terms
                        ii = get(nameidx, name(vr), 0)
                        (ii == 0 || vkind[ii] != K_X) && continue
                        id = vidx[ii]
                        qual[id[1], id[2], id[3]] = true
                    end
                elseif cpre == "c23_"
                    if length(cid) == 2 && 1 <= cid[1] <= nN && 1 <= cid[2] <= nS
                        isfinite(rhsv) && (ML[cid[1], cid[2]] = rhsv)
                        for (vr, cf) in fn.terms
                            ii = get(nameidx, name(vr), 0)
                            (ii == 0 || vkind[ii] != K_X) && continue
                            id = vidx[ii]
                            wl[id[1], id[3]] = cf
                        end
                    end
                elseif cpre == "c28_"
                    cd = 0.0
                    for (vr, cf) in fn.terms
                        ii = get(nameidx, name(vr), 0)
                        (ii != 0 && vkind[ii] == K_DIST) && (cd = cf)
                    end
                    if cd != 0.0
                        for (vr, cf) in fn.terms
                            ii = get(nameidx, name(vr), 0)
                            ii == 0 && continue
                            id = vidx[ii]
                            if vkind[ii] == K_BOTH
                                DB[id[2], id[3], id[4]] = -cf / cd
                            elseif vkind[ii] == K_IN
                                DI[id[2], id[3]] = -cf / cd
                            end
                        end
                    end
                end
            end
        end
        M17 = bigM[1]; M18 = bigM[2]
        wT = wk[K_TR]; cAmax = wk[K_AMAX]; cAmin = wk[K_AMIN]; cAminE = cAmin < 0 ? cAmin : 0.0
        wG = wk[K_VG]; wS = wk[K_VS]; wL = wk[K_VL]; wFS = wk[K_VFS]; wF = wk[K_VF]; wI = wk[K_IN]; wD = wk[K_DIST]
        cand = [Int[] for i1 in 1:nP, i2 in 1:nS]
        onw = falses(nP, nS)
        relc = zeros(nP, nN, nS)
        for s0 in 1:nS, n0 in 1:nN, p0 in 1:nP
            if xok[p0, n0, s0]
                push!(cand[p0, s0], n0); onw[p0, s0] = true
                relc[p0, n0, s0] = ML[n0, s0] > 0 ? wl[p0, s0] / ML[n0, s0] : 0.0
            end
        end
        wlist = [Int[n0 for n0 in 1:nN if works[n0, s0]] for s0 in 1:nS]
        es = collect(1:3:nS)
        early(s) = s - mod(s - 1, 3)
        mu = Dict{NTuple{4,Int},Float64}()
        muRoom = zeros(nP, nR, nS)
        duals_raw = get(raw_data, "dual_variables", nothing)
        if duals_raw isa AbstractVector
            rdat = lr.relaxed_data
            for i in 1:min(length(rdat), length(duals_raw))
                dv = duals_raw[i]
                dv isa Real || continue
                av = abs(Float64(dv))
                (isfinite(av) && av > 0) || continue
                nmr = string(rdat[i].name)
                startswith(nmr, "c26_") || continue
                id4 = pint(nmr[5:end])
                length(id4) == 4 || continue
                (1 <= id4[1] <= nP && 1 <= id4[2] <= nN && 1 <= id4[3] <= nR && 1 <= id4[4] <= nS) || continue
                mu[(id4[1], id4[2], id4[3], id4[4])] = av
            end
        end
        let mx = zeros(nP, nR, nS)
            for (key, av) in mu
                if av > mx[key[1], key[3], key[4]]
                    mx[key[1], key[3], key[4]] = av
                end
            end
            for s1 in 1:nS, r1 in 1:nR, p1 in 1:nP
                muRoom[p1, r1, early(s1)] += mx[p1, r1, s1]
            end
        end
        sigY = zeros(nP, nR, nS); sigX = zeros(nP, nN, nS)
        nsrc = [0]
        function addsrc!(vars, wgt, accY, accX)
            for (nm0, val) in vars
                val isa Real || continue
                fv = Float64(val)
                (isfinite(fv) && fv > 1e-9) || continue
                ii = get(nameidx, string(nm0), 0)
                ii == 0 && continue
                kv = vkind[ii]; id = vidx[ii]
                if kv == K_Y
                    accY[id[1], id[2], id[3]] += wgt * fv
                elseif kv == K_X
                    accX[id[1], id[2], id[3]] += wgt * fv
                end
            end
            return nothing
        end
        iters = get(raw_data, "iterates", nothing)
        if iters isa AbstractVector && !isempty(iters)
            fY = zeros(nP, nR, nS); fX = zeros(nP, nN, nS); wsum = 0.0
            for (j, it) in enumerate(iters)
                it isa AbstractDict || continue
                vv = get(it, "variables", nothing)
                vv isa AbstractDict || continue
                wsum += j
                addsrc!(vv, Float64(j), fY, fX)
            end
            if wsum > 0
                sigY .+= fY ./ wsum; sigX .+= fX ./ wsum; nsrc[1] += 1
            end
        end
        agp = get(raw_data, "aggregate_primal", nothing)
        if agp isa AbstractDict
            agv = get(agp, "variables", nothing)
            if agv isa AbstractDict
                addsrc!(agv, 1.0, sigY, sigX); nsrc[1] += 1
            end
        end
        lastv = get(raw_data, "variables", nothing)
        if lastv isa AbstractDict
            addsrc!(lastv, 1.0, sigY, sigX); nsrc[1] += 1
        end
        if nsrc[1] > 1
            sigY ./= nsrc[1]; sigX ./= nsrc[1]
        end
        bscale = let sm = 0.0, ct = 0
            for s1 in 1:nS, r1 in 1:nR
                if DI[r1, s1] > 0
                    sm += DI[r1, s1]; ct += 1
                end
            end
            max(wI + wD * (ct > 0 ? sm / ct : 0.0), 0.1)
        end
        room = zeros(Int, nP, nS); nurse = zeros(Int, nP, nS)
        function trans_in(p, e, r)
            if e == 1
                return (hasT[p, 1] && forb0[p, r]) ? wT : 0.0
            end
            e - 3 >= 1 || return 0.0
            (hasT[p, e] && hasY[p, e - 3]) || return 0.0
            r0 = room[p, e - 3]
            return (r0 > 0 && r0 != r) ? wT : 0.0
        end
        function trans_out(p, e, r)
            e2 = e + 3
            e2 <= nS || return 0.0
            (hasT[p, e2] && hasY[p, e2]) || return 0.0
            r2 = room[p, e2]
            return (r2 > 0 && r2 != r) ? wT : 0.0
        end
        function agmin_val(amxr, amnr, mnall, cr)
            cAmin < 0 || return 0.0
            vv = min(amnr, mnall + M17, M18 * cr, amxr)
            return max(vv, 0.0)
        end
        function day_cost(e)
            (1 <= e <= nS) || return 0.0
            cnt = zeros(Int, nR); nf = zeros(Int, nR); nm = zeros(Int, nR)
            amx = fill(-Inf, nR); amn = fill(Inf, nR)
            c = 0.0; mn = Inf
            for p in 1:nP
                hasY[p, e] || continue
                mn = min(mn, age[p])
                r = room[p, e]
                r == 0 && continue
                cnt[r] += 1
                if fem[p] == 1
                    nf[r] += 1
                elseif fem[p] == 0
                    nm[r] += 1
                end
                amx[r] = max(amx[r], age[p]); amn[r] = min(amn[r], age[p])
                c += ycost[p, r, e] + trans_in(p, e, r)
            end
            for r in 1:nR
                cnt[r] == 0 && continue
                (nf[r] > 0 && nm[r] > 0) && (c += wG)
                c += cAmax * amx[r] + cAmin * agmin_val(amx[r], amn[r], mn, cnt[r])
            end
            return c
        end
        function nurse_room_cost(rlst, s)
            isempty(rlst) && return 0.0
            c = wI * length(rlst)
            if wD != 0.0
                d = 0.0
                for r in rlst
                    d += DI[r, s]
                    for r2 in rlst
                        r2 == r && continue
                        d += DB[r, r2, s]
                    end
                end
                c += wD * d
            end
            return c
        end
        function shift_cost(s)
            (1 <= s <= nS) || return 0.0
            e = early(s)
            L = zeros(nN); rl = zeros(nN); inr = falses(nN, nR)
            c = 0.0
            for p in 1:nP
                n = nurse[p, s]
                n == 0 && continue
                L[n] += wl[p, s]; rl[n] += relc[p, n, s]
                r = room[p, e]
                r > 0 && (inr[n, r] = true)
                (hasSk[p, s] && !qual[p, n, s]) && (c += wS)
            end
            for n in wlist[s]
                c += wL * max(0.0, L[n] - ML[n, s])
                rlst = Int[]
                for r in 1:nR
                    inr[n, r] && push!(rlst, r)
                end
                c += nurse_room_cost(rlst, s)
                if wFS != 0.0
                    for n2 in wlist[s]
                        n2 == n && continue
                        c += wFS * max(0.0, rl[n] - rl[n2])
                    end
                end
            end
            return c
        end
        function global_counts()
            ec = zeros(Int, nP, nN); T = zeros(nN)
            for s in 1:nS, p in 1:nP
                n = nurse[p, s]
                n == 0 && continue
                ec[p, n] += 1; T[n] += relc[p, n, s]
            end
            return ec, T
        end
        function global_cost()
            ec, T = global_counts()
            c = 0.0
            for n in 1:nN, p in 1:nP
                (isPrev[p, n] || ec[p, n] > 0) && (c += evc[p, n])
            end
            if wF != 0.0
                for n in 1:nN, n2 in 1:nN
                    n == n2 && continue
                    c += wF * max(0.0, T[n] - T[n2])
                end
            end
            return c
        end
        function full_cost()
            c = global_cost()
            for e in es
                c += day_cost(e)
            end
            for s in 1:nS
                c += shift_cost(s)
            end
            return c
        end
        function shift_state(s)
            e = early(s)
            L = zeros(nN); rl = zeros(nN); rc = zeros(Int, nN, nR); rlist = [Int[] for i1 in 1:nN]
            for p in 1:nP
                n = nurse[p, s]
                n == 0 && continue
                L[n] += wl[p, s]; rl[n] += relc[p, n, s]
                r = room[p, e]
                if r > 0
                    rc[n, r] += 1
                    rc[n, r] == 1 && push!(rlist[n], r)
                end
            end
            return L, rl, rc, rlist
        end
        function ins_cost(p, n, s, r, L, rl, rc, rlist, ec, T)
            c = 0.0
            (hasSk[p, s] && !qual[p, n, s]) && (c += wS)
            (!isPrev[p, n] && ec[p, n] == 0) && (c += evc[p, n])
            if r > 0 && rc[n, r] == 0
                c += wI
                if wD != 0.0
                    d = DI[r, s]
                    for r2 in rlist[n]
                        d += DB[r, r2, s] + DB[r2, r, s]
                    end
                    c += wD * d
                end
            end
            dl = wl[p, s]; M = ML[n, s]
            c += wL * (max(0.0, L[n] + dl - M) - max(0.0, L[n] - M))
            dd = relc[p, n, s]
            if dd != 0.0
                if wFS != 0.0
                    a = rl[n]
                    for n2 in wlist[s]
                        n2 == n && continue
                        b = rl[n2]
                        c += wFS * (max(0.0, a + dd - b) - max(0.0, a - b) + max(0.0, b - a - dd) - max(0.0, b - a))
                    end
                end
                if wF != 0.0
                    a = T[n]
                    for n2 in 1:nN
                        n2 == n && continue
                        b = T[n2]
                        c += wF * (max(0.0, a + dd - b) - max(0.0, a - b) + max(0.0, b - a - dd) - max(0.0, b - a))
                    end
                end
            end
            return c
        end
        function add_pn!(p, n, s, r, L, rl, rc, rlist, ec, T)
            nurse[p, s] = n
            L[n] += wl[p, s]; rl[n] += relc[p, n, s]; T[n] += relc[p, n, s]; ec[p, n] += 1
            if r > 0
                rc[n, r] += 1
                rc[n, r] == 1 && push!(rlist[n], r)
            end
            return nothing
        end
        function rem_pn!(p, n, s, r, L, rl, rc, rlist, ec, T)
            nurse[p, s] = 0
            L[n] -= wl[p, s]; rl[n] -= relc[p, n, s]; T[n] -= relc[p, n, s]; ec[p, n] -= 1
            if r > 0
                rc[n, r] -= 1
                if rc[n, r] == 0
                    k = findfirst(==(r), rlist[n])
                    k !== nothing && deleteat!(rlist[n], k)
                end
            end
            return nothing
        end
        function assign_nurses!(s, ord, ka, kf)
            e = early(s)
            for p in 1:nP
                nurse[p, s] = 0
            end
            ec, T = global_counts()
            L = zeros(nN); rl = zeros(nN); rc = zeros(Int, nN, nR); rlist = [Int[] for i1 in 1:nN]
            for p in ord
                onw[p, s] || continue
                r = room[p, e]
                best = Inf; bn = 0
                for n in cand[p, s]
                    v = ins_cost(p, n, s, r, L, rl, rc, rlist, ec, T)
                    if ka != 0.0 && r > 0
                        v -= ka * get(mu, (p, n, r, s), 0.0)
                    end
                    if kf != 0.0
                        v -= kf * sigX[p, n, s]
                    end
                    if v < best - 1e-12
                        best = v; bn = n
                    end
                end
                bn == 0 && continue
                add_pn!(p, bn, s, r, L, rl, rc, rlist, ec, T)
            end
            return nothing
        end
        function assign_rooms!(e, ord, ka, kf)
            pts = Int[p for p in 1:nP if hasY[p, e]]
            for p in pts
                room[p, e] = 0
            end
            cnt = zeros(Int, nR); nf = zeros(Int, nR); nm = zeros(Int, nR)
            amx = fill(-Inf, nR); amn = fill(Inf, nR)
            function sc(p, r)
                c = ycost[p, r, e] + trans_in(p, e, r) + trans_out(p, e, r)
                if fem[p] == 1 && nm[r] > 0 && nf[r] == 0
                    c += wG
                elseif fem[p] == 0 && nf[r] > 0 && nm[r] == 0
                    c += wG
                end
                a = age[p]
                if cnt[r] == 0
                    c += (cAmax + cAminE) * a
                else
                    c += cAmax * (max(amx[r], a) - amx[r]) + cAminE * (min(amn[r], a) - amn[r])
                end
                ka != 0.0 && (c -= ka * muRoom[p, r, e])
                kf != 0.0 && (c -= kf * sigY[p, r, e])
                return c
            end
            function place!(p, r)
                room[p, e] = r
                cnt[r] += 1
                if fem[p] == 1
                    nf[r] += 1
                elseif fem[p] == 0
                    nm[r] += 1
                end
                amx[r] = max(amx[r], age[p]); amn[r] = min(amn[r], age[p])
                return nothing
            end
            function fbroom()
                fb = 1; fbv = typemin(Int)
                for r in 1:nR
                    if beds[r, e] - cnt[r] > fbv
                        fbv = beds[r, e] - cnt[r]; fb = r
                    end
                end
                return fb
            end
            if isempty(ord)
                left = copy(pts)
                while !isempty(left)
                    best = Inf; bi = 0; br = 0
                    for i in eachindex(left)
                        p = left[i]
                        for r in 1:nR
                            cnt[r] < beds[r, e] || continue
                            v = sc(p, r)
                            if v < best - 1e-12
                                best = v; bi = i; br = r
                            end
                        end
                    end
                    if bi == 0
                        bi = 1; br = fbroom()
                    end
                    place!(left[bi], br)
                    deleteat!(left, bi)
                end
            else
                for p in ord
                    hasY[p, e] || continue
                    best = Inf; br = 0
                    for r in 1:nR
                        cnt[r] < beds[r, e] || continue
                        v = sc(p, r)
                        if v < best - 1e-12
                            best = v; br = r
                        end
                    end
                    br == 0 && (br = fbroom())
                    place!(p, br)
                end
            end
            return nothing
        end
        function nurse_order(s, o)
            e = early(s)
            pts = Int[p for p in 1:nP if onw[p, s]]
            if o == 1
                sort!(pts, by = p -> (-wl[p, s], p))
            elseif o == 2
                sort!(pts, by = p -> (room[p, e], -wl[p, s], p))
            elseif o == 3
                sort!(pts, by = p -> ((hasSk[p, s] ? count(nq -> qual[p, nq, s], cand[p, s]) : 1000000), -wl[p, s], p))
            else
                rsz = zeros(Int, nR + 1)
                for p in pts
                    rsz[room[p, e] + 1] += 1
                end
                sort!(pts, by = p -> (-rsz[room[p, e] + 1], room[p, e], -wl[p, s], p))
            end
            return pts
        end
        function room_order(e, o)
            o == 1 && return Int[]
            pts = Int[p for p in 1:nP if hasY[p, e]]
            if o == 2
                sort!(pts, by = p -> ((((e > 3 && hasY[p, e - 3]) || (e == 1 && hasT[p, 1])) ? 0 : 1), -age[p], p))
            elseif o == 3
                sort!(pts, by = p -> (fem[p], age[p], p))
            else
                sort!(pts, by = p -> (-(maximum(ycost[p, r, e] for r in 1:nR) - minimum(ycost[p, r, e] for r in 1:nR)), p))
            end
            return pts
        end
        function loc_day(e)
            c = day_cost(e) + day_cost(e + 3)
            for s in e:min(e + 2, nS)
                c += shift_cost(s)
            end
            return c
        end
        function rebuild_shift!(s, o, lw)
            assign_nurses!(s, nurse_order(s, o), lw, lw * bscale)
            return nothing
        end
        function rebuild_day!(e, o, lw)
            assign_rooms!(e, room_order(e, o), lw, lw * bscale)
            for s in e:min(e + 2, nS)
                assign_nurses!(s, nurse_order(s, o), lw, lw * bscale)
            end
            return nothing
        end
        function try_shift!(s, o, lw)
            saved = nurse[:, s]
            before = shift_cost(s) + global_cost()
            rebuild_shift!(s, o, lw)
            after = shift_cost(s) + global_cost()
            if after < before - 1e-9
                return before - after
            end
            nurse[:, s] .= saved
            return 0.0
        end
        function try_day!(e, o, lw)
            sh = e:min(e + 2, nS)
            savedR = room[:, e]
            savedN = nurse[:, sh]
            before = loc_day(e) + global_cost()
            rebuild_day!(e, o, lw)
            after = loc_day(e) + global_cost()
            if after < before - 1e-9
                return before - after
            end
            room[:, e] .= savedR
            nurse[:, sh] .= savedN
            return 0.0
        end
        function nurse_sweep!()
            gain = 0.0
            ec, T = global_counts()
            for s in 1:nS
                time() > deadline && break
                e = early(s)
                L, rl, rc, rlist = shift_state(s)
                for p in 1:nP
                    n0 = nurse[p, s]
                    (n0 == 0 || length(cand[p, s]) <= 1) && continue
                    r = room[p, e]
                    rem_pn!(p, n0, s, r, L, rl, rc, rlist, ec, T)
                    c0 = ins_cost(p, n0, s, r, L, rl, rc, rlist, ec, T)
                    bn = n0; bc = c0
                    for n in cand[p, s]
                        n == n0 && continue
                        cc = ins_cost(p, n, s, r, L, rl, rc, rlist, ec, T)
                        if cc < bc - 1e-9
                            bc = cc; bn = n
                        end
                    end
                    add_pn!(p, bn, s, r, L, rl, rc, rlist, ec, T)
                    gain += c0 - bc
                end
            end
            return gain
        end
        function room_sweep!()
            gain = 0.0
            for e in es
                time() > deadline && break
                cnt = zeros(Int, nR)
                for p in 1:nP
                    (hasY[p, e] && room[p, e] > 0) && (cnt[room[p, e]] += 1)
                end
                base_c = loc_day(e)
                for p in 1:nP
                    hasY[p, e] || continue
                    time() > deadline && break
                    r0 = room[p, e]
                    r0 == 0 && continue
                    for r in 1:nR
                        (r == r0 || cnt[r] >= beds[r, e]) && continue
                        room[p, e] = r
                        nc = loc_day(e)
                        if nc < base_c - 1e-9
                            gain += base_c - nc; base_c = nc
                            cnt[r0] -= 1; cnt[r] += 1; r0 = r
                        else
                            room[p, e] = r0
                        end
                    end
                end
                for p in 1:nP
                    hasY[p, e] || continue
                    time() > deadline && break
                    for q in (p + 1):nP
                        hasY[q, e] || continue
                        rp = room[p, e]; rq = room[q, e]
                        (rp == rq || rp == 0 || rq == 0) && continue
                        room[p, e] = rq; room[q, e] = rp
                        nc = loc_day(e)
                        if nc < base_c - 1e-9
                            gain += base_c - nc; base_c = nc
                        else
                            room[p, e] = rp; room[q, e] = rq
                        end
                    end
                end
            end
            return gain
        end
        function roomcount(r, e)
            c = 0
            for q in 1:nP
                (hasY[q, e] && room[q, e] == r) && (c += 1)
            end
            return c
        end
        function room_nurse(r, s, excl)
            e = early(s)
            for q in 1:nP
                q == excl && continue
                if hasY[q, e] && room[q, e] == r && nurse[q, s] > 0
                    return nurse[q, s]
                end
            end
            return 0
        end
        function seg_cost(days)
            c = global_cost()
            for e in days
                c += day_cost(e)
                for s in e:min(e + 2, nS)
                    c += shift_cost(s)
                end
            end
            c += day_cost(days[end] + 3)
            return c
        end
        function block_sweep!()
            gain = 0.0
            for s in 1:nS
                time() > deadline && break
                e = early(s)
                base = shift_cost(s) + global_cost()
                bl_n = Int[]; bl_p = Vector{Vector{Int}}()
                for n0 in wlist[s], r in 1:nR
                    pts = Int[p for p in 1:nP if nurse[p, s] == n0 && room[p, e] == r]
                    isempty(pts) && continue
                    push!(bl_n, n0); push!(bl_p, pts)
                end
                nb = length(bl_n)
                for i in 1:nb
                    pts = bl_p[i]; n0 = bl_n[i]
                    bn = 0; bc = base
                    for n in wlist[s]
                        n == n0 && continue
                        all(p -> xok[p, n, s], pts) || continue
                        for p in pts
                            nurse[p, s] = n
                        end
                        c = shift_cost(s) + global_cost()
                        if c < bc - 1e-9
                            bc = c; bn = n
                        end
                        for p in pts
                            nurse[p, s] = n0
                        end
                    end
                    if bn != 0
                        for p in pts
                            nurse[p, s] = bn
                        end
                        bl_n[i] = bn
                        gain += base - bc; base = bc
                    end
                end
                for i in 1:nb, j in (i + 1):nb
                    time() > deadline && break
                    ni = bl_n[i]; nj = bl_n[j]
                    ni == nj && continue
                    pi_ = bl_p[i]; pj = bl_p[j]
                    (all(p -> xok[p, nj, s], pi_) && all(p -> xok[p, ni, s], pj)) || continue
                    for p in pi_
                        nurse[p, s] = nj
                    end
                    for p in pj
                        nurse[p, s] = ni
                    end
                    c = shift_cost(s) + global_cost()
                    if c < base - 1e-9
                        gain += base - c; base = c
                        bl_n[i] = nj; bl_n[j] = ni
                    else
                        for p in pi_
                            nurse[p, s] = ni
                        end
                        for p in pj
                            nurse[p, s] = nj
                        end
                    end
                end
            end
            return gain
        end
        function seg_sweep!()
            gain = 0.0
            for p in 1:nP
                time() > deadline && break
                stay = Int[e for e in es if hasY[p, e]]
                Ls = length(stay)
                Ls == 0 && continue
                for a in 1:Ls, b in a:Ls
                    time() > deadline && break
                    days = stay[a:b]
                    (days[end] - days[1] == 3 * (length(days) - 1)) || continue
                    shs = Int[s for e in days for s in e:min(e + 2, nS)]
                    for r in 1:nR
                        chg = false; feas = true
                        for e in days
                            if room[p, e] != r
                                chg = true
                                if roomcount(r, e) >= beds[r, e]
                                    feas = false
                                    break
                                end
                            end
                        end
                        (chg && feas) || continue
                        before = seg_cost(days)
                        oldR = Int[room[p, e] for e in days]
                        oldN = Int[nurse[p, s] for s in shs]
                        for e in days
                            room[p, e] = r
                        end
                        for s in shs
                            nurse[p, s] == 0 && continue
                            n = room_nurse(r, s, p)
                            if n > 0 && xok[p, n, s]
                                nurse[p, s] = n
                            end
                        end
                        after = seg_cost(days)
                        if after < before - 1e-9
                            gain += before - after
                        else
                            for k in eachindex(days)
                                room[p, days[k]] = oldR[k]
                            end
                            for k in eachindex(shs)
                                nurse[p, shs[k]] = oldN[k]
                            end
                        end
                    end
                end
            end
            return gain
        end
        function swap_seg_sweep!()
            gain = 0.0
            for p in 1:nP, q in (p + 1):nP
                time() > deadline && break
                com = Int[e for e in es if hasY[p, e] && hasY[q, e]]
                Lc = length(com)
                Lc == 0 && continue
                any(e -> room[p, e] != room[q, e], com) || continue
                for a in 1:Lc, b in a:Lc
                    days = com[a:b]
                    (days[end] - days[1] == 3 * (length(days) - 1)) || continue
                    any(e -> room[p, e] != room[q, e], days) || continue
                    shs = Int[s for e in days for s in e:min(e + 2, nS)]
                    before = seg_cost(days)
                    oldP = Int[room[p, e] for e in days]; oldQ = Int[room[q, e] for e in days]
                    oNP = Int[nurse[p, s] for s in shs]; oNQ = Int[nurse[q, s] for s in shs]
                    for k in eachindex(days)
                        room[p, days[k]] = oldQ[k]; room[q, days[k]] = oldP[k]
                    end
                    for k in eachindex(shs)
                        s = shs[k]; np_ = oNP[k]; nq_ = oNQ[k]
                        if np_ > 0 && nq_ > 0 && np_ != nq_ && xok[p, nq_, s] && xok[q, np_, s]
                            nurse[p, s] = nq_; nurse[q, s] = np_
                        end
                    end
                    after = seg_cost(days)
                    if after < before - 1e-9
                        gain += before - after
                    else
                        for k in eachindex(days)
                            room[p, days[k]] = oldP[k]; room[q, days[k]] = oldQ[k]
                        end
                        for k in eachindex(shs)
                            nurse[p, shs[k]] = oNP[k]; nurse[q, shs[k]] = oNQ[k]
                        end
                    end
                end
            end
            return gain
        end
        function pn_sweep!(follow::Bool)
            gain = 0.0
            for p in 1:nP
                time() > deadline && break
                usedn = Int[]
                for s in 1:nS
                    n0 = nurse[p, s]
                    (n0 > 0 && !(n0 in usedn)) && push!(usedn, n0)
                end
                for n0 in usedn
                    time() > deadline && break
                    for n in 1:nN
                        n == n0 && continue
                        shs = Int[s for s in 1:nS if nurse[p, s] == n0]
                        isempty(shs) && break
                        chg = Tuple{Int,Int}[]
                        for s in shs
                            if follow
                                e = early(s); rr = room[p, e]
                                grp = rr > 0 ? Int[q for q in 1:nP if nurse[q, s] == n0 && room[q, e] == rr] : Int[p]
                                all(q -> xok[q, n, s], grp) || continue
                                for q in grp
                                    push!(chg, (q, s))
                                end
                            else
                                xok[p, n, s] && push!(chg, (p, s))
                            end
                        end
                        isempty(chg) && continue
                        sub = unique(Int[c[2] for c in chg])
                        before = global_cost()
                        for s in sub
                            before += shift_cost(s)
                        end
                        for c in chg
                            nurse[c[1], c[2]] = n
                        end
                        after = global_cost()
                        for s in sub
                            after += shift_cost(s)
                        end
                        if after < before - 1e-9
                            gain += before - after
                        else
                            for c in chg
                                nurse[c[1], c[2]] = n0
                            end
                        end
                    end
                end
            end
            return gain
        end
        function nswap_sweep!()
            gain = 0.0
            for s in 1:nS
                time() > deadline && break
                wls = wlist[s]
                for i in 1:length(wls), j in (i + 1):length(wls)
                    a = wls[i]; b = wls[j]
                    pa = Int[p for p in 1:nP if nurse[p, s] == a]
                    pb = Int[p for p in 1:nP if nurse[p, s] == b]
                    (isempty(pa) && isempty(pb)) && continue
                    (all(p -> xok[p, b, s], pa) && all(p -> xok[p, a, s], pb)) || continue
                    before = shift_cost(s) + global_cost()
                    for p in pa
                        nurse[p, s] = b
                    end
                    for p in pb
                        nurse[p, s] = a
                    end
                    after = shift_cost(s) + global_cost()
                    if after < before - 1e-9
                        gain += before - after
                    else
                        for p in pa
                            nurse[p, s] = a
                        end
                        for p in pb
                            nurse[p, s] = b
                        end
                    end
                end
            end
            return gain
        end
        function local_opt!()
            while time() < deadline
                gl = nurse_sweep!()
                time() < deadline && (gl += block_sweep!())
                time() < deadline && (gl += room_sweep!())
                for s in 1:nS
                    time() > deadline && break
                    gl += try_shift!(s, 2, 0.0)
                end
                if gl <= 1e-9
                    time() < deadline && (gl += pn_sweep!(false))
                    time() < deadline && (gl += pn_sweep!(true))
                    time() < deadline && (gl += nswap_sweep!())
                end
                if gl <= 1e-9
                    time() < deadline && (gl += seg_sweep!())
                    time() < deadline && (gl += swap_seg_sweep!())
                end
                gl > 1e-9 || break
            end
            return nothing
        end
        function materialize()
            cntA = zeros(Int, nR, nS); nfA = zeros(Int, nR, nS); nmA = zeros(Int, nR, nS)
            amxA = fill(-Inf, nR, nS); amnA = fill(Inf, nR, nS); mnAll = fill(Inf, nS)
            for e in es, p in 1:nP
                hasY[p, e] || continue
                mnAll[e] = min(mnAll[e], age[p])
                r = room[p, e]
                r == 0 && continue
                cntA[r, e] += 1
                if fem[p] == 1
                    nfA[r, e] += 1
                elseif fem[p] == 0
                    nmA[r, e] += 1
                end
                amxA[r, e] = max(amxA[r, e], age[p]); amnA[r, e] = min(amnA[r, e], age[p])
            end
            inr = falses(nN, nR, nS); Ls = zeros(nN, nS); rls = zeros(nN, nS); used = falses(nP, nN)
            for s in 1:nS, p in 1:nP
                n = nurse[p, s]
                n == 0 && continue
                Ls[n, s] += wl[p, s]; rls[n, s] += relc[p, n, s]; used[p, n] = true
                r = room[p, early(s)]
                r > 0 && (inr[n, r, s] = true)
            end
            Tt = zeros(nN)
            for n in 1:nN, s in 1:nS
                Tt[n] += rls[n, s]
            end
            vals = Dict{String,Float64}()
            for i in 1:nV
                kv = vkind[i]; id = vidx[i]; val = 0.0
                if kv == K_Y
                    val = room[id[1], id[3]] == id[2] ? 1.0 : 0.0
                elseif kv == K_X
                    val = nurse[id[1], id[3]] == id[2] ? 1.0 : 0.0
                elseif kv == K_TR
                    p = id[1]; s = id[2]
                    if s == 0
                        r1 = room[p, 1]
                        val = (r1 > 0 && forb0[p, r1]) ? 1.0 : 0.0
                    elseif s + 1 <= nS && s - 2 >= 1
                        r1 = room[p, s + 1]; r0 = room[p, s - 2]
                        val = (r1 > 0 && r0 > 0 && r1 != r0) ? 1.0 : 0.0
                    end
                elseif kv == K_F
                    val = nfA[id[1], id[2]] > 0 ? 1.0 : 0.0
                elseif kv == K_M
                    val = nmA[id[1], id[2]] > 0 ? 1.0 : 0.0
                elseif kv == K_VG
                    val = (nfA[id[1], id[2]] > 0 && nmA[id[1], id[2]] > 0) ? 1.0 : 0.0
                elseif kv == K_AMAX
                    val = cntA[id[1], id[2]] > 0 ? max(amxA[id[1], id[2]], 0.0) : 0.0
                elseif kv == K_AMIN
                    val = cntA[id[1], id[2]] > 0 ? agmin_val(amxA[id[1], id[2]], amnA[id[1], id[2]], mnAll[id[2]], cntA[id[1], id[2]]) : 0.0
                elseif kv == K_VS
                    n = nurse[id[1], id[2]]
                    val = (n == 0 || !qual[id[1], n, id[2]]) ? 1.0 : 0.0
                elseif kv == K_EV
                    val = (isPrev[id[1], id[2]] || used[id[1], id[2]]) ? 1.0 : 0.0
                elseif kv == K_VL
                    val = max(0.0, Ls[id[1], id[2]] - ML[id[1], id[2]])
                elseif kv == K_VFS
                    val = id[1] == id[2] ? 0.0 : max(0.0, rls[id[1], id[3]] - rls[id[2], id[3]])
                elseif kv == K_VF
                    val = id[1] == id[2] ? 0.0 : max(0.0, Tt[id[1]] - Tt[id[2]])
                elseif kv == K_IN
                    val = inr[id[1], id[2], id[3]] ? 1.0 : 0.0
                elseif kv == K_BOTH
                    val = (inr[id[1], id[2], id[4]] && inr[id[1], id[3], id[4]]) ? 1.0 : 0.0
                elseif kv == K_DIST
                    n = id[1]; s = id[2]; d = 0.0
                    for r in 1:nR
                        inr[n, r, s] || continue
                        d += DI[r, s]
                        for r2 in 1:nR
                            (r2 != r && inr[n, r2, s]) && (d += DB[r, r2, s])
                        end
                    end
                    val = d
                end
                vals[vnames[i]] = val
            end
            return vals
        end
        if is_rec
            rec_vars = [(1.0, 1.0, 2), (0.0, 2.0, 1), (2.0, 0.0, 2), (1.0, 0.25, 4), (0.5, 4.0, 3)]
            bestc_r = Inf
            broom = copy(room); bnurse = copy(nurse); nvar_done = 0
            for (vi, prm) in enumerate(rec_vars)
                if vi > 1 && time() > deadline
                    break
                end
                fill!(room, 0); fill!(nurse, 0)
                for e1 in es
                    assign_rooms!(e1, Int[], prm[1], prm[2] * bscale)
                    for s1 in e1:min(e1 + 2, nS)
                        assign_nurses!(s1, nurse_order(s1, prm[3]), prm[1], prm[2] * bscale)
                    end
                end
                cv = full_cost()
                nvar_done += 1
                if cv < bestc_r - 1e-12
                    bestc_r = cv; broom .= room; bnurse .= nurse
                end
            end
            room .= broom; nurse .= bnurse
            rec_vals = materialize()
            rec_obj = obj_const
            for i in 1:nV
                rec_obj += ocoef[i] * rec_vals[vnames[i]]
            end
            return Dict{String,Any}("method" => "agent_generated", "variables" => rec_vals, "diagnostics" => Dict{String,Any}("mode" => "recover", "variants" => nvar_done, "objective" => rec_obj, "n_mu" => length(mu), "n_sources" => nsrc[1]))
        end
        for (k0, v0) in feasible_solution
            ii = get(nameidx, string(k0), 0)
            ii == 0 && continue
            Float64(v0) > 0.5 || continue
            kv = vkind[ii]; id = vidx[ii]
            if kv == K_Y
                room[id[1], id[3]] = id[2]
            elseif kv == K_X
                nurse[id[1], id[3]] = id[2]
            end
        end
        state_ok = true
        for s1 in 1:nS, p1 in 1:nP
            if hasY[p1, s1] && room[p1, s1] == 0
                state_ok = false
            end
            if onw[p1, s1] && nurse[p1, s1] == 0
                state_ok = false
            end
        end
        state_ok || return fallback_result("bad_state")
        init_obj = obj_const
        for i in 1:nV
            ocoef[i] == 0.0 && continue
            init_obj += ocoef[i] * Float64(get(feasible_solution, vnames[i], 0.0))
        end
        lns_vars = [(o1, lw1) for lw1 in (0.0, 0.5) for o1 in 1:4]
        nlv = length(lns_vars)
        rnd = 0; stall = 0
        while time() < deadline && stall <= nlv
            g1 = 0.0
            for (di, e1) in enumerate(es)
                time() > deadline && break
                prm = lns_vars[mod(rnd + di - 1, nlv) + 1]
                g1 += try_day!(e1, prm[1], prm[2])
            end
            for s1 in 1:nS
                time() > deadline && break
                prm = lns_vars[mod(rnd + s1 - 1, nlv) + 1]
                g1 += try_shift!(s1, prm[1], prm[2])
            end
            time() < deadline && (g1 += nurse_sweep!())
            time() < deadline && (g1 += room_sweep!())
            rnd += 1
            stall = g1 > 1e-9 ? 0 : stall + 1
        end
        time() < deadline && local_opt!()
        rs = Ref(UInt64(0x2545F4914F6CDD1D) + UInt64(nP) * UInt64(7919) + UInt64(nS))
        function rint(m::Int)
            rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return Int((rs[] >> 33) % UInt64(max(m, 1))) + 1
        end
        function perturb_seg!()
            p = rint(nP)
            stay = Int[e for e in es if hasY[p, e]]
            isempty(stay) && return false
            a = rint(length(stay)); b = min(length(stay), a + rint(3) - 1)
            days = stay[a:b]
            r = rint(nR)
            for e in days
                room[p, e] == r && continue
                if roomcount(r, e) >= beds[r, e]
                    q = 0
                    for q2 in 1:nP
                        if q2 != p && hasY[q2, e] && room[q2, e] == r
                            q = q2
                            break
                        end
                    end
                    q == 0 && continue
                    room[q, e] = room[p, e]
                end
                room[p, e] = r
            end
            for e in days, s in e:min(e + 2, nS)
                nurse[p, s] == 0 && continue
                n = room_nurse(room[p, e], s, p)
                if n > 0 && xok[p, n, s]
                    nurse[p, s] = n
                end
            end
            return true
        end
        bestc = full_cost(); broom = copy(room); bnurse = copy(nurse)
        curc = bestc; croom = copy(room); cnurse = copy(nurse)
        kick_vars = [(o1, lw1) for lw1 in (0.5, 0.0, 1.5) for o1 in 1:4]
        nk = length(kick_vars)
        ntarget = length(es) + nS
        kcount = 0; since_best = 0; nacc = 0
        while time() < deadline
            kt = mod(kcount, 3)
            if kt == 0
                idx = div(kcount, 3)
                tgt = mod(idx, ntarget) + 1
                prm = kick_vars[mod(div(idx, ntarget), nk) + 1]
                if tgt <= length(es)
                    rebuild_day!(es[tgt], prm[1], prm[2])
                else
                    rebuild_shift!(tgt - length(es), prm[1], prm[2])
                end
            elseif kt == 1
                for t in 1:(1 + rint(3))
                    perturb_seg!()
                end
            else
                e1 = es[rint(length(es))]
                rebuild_day!(e1, rint(4), (0.0, 0.5, 1.5)[rint(3)])
                perturb_seg!()
            end
            local_opt!()
            cv2 = full_cost()
            if cv2 < bestc - 1e-9
                bestc = cv2; broom .= room; bnurse .= nurse; since_best = 0
                curc = cv2; croom .= room; cnurse .= nurse
            else
                since_best += 1
                if cv2 < curc - 1e-9 || cv2 <= bestc + 0.01 * abs(bestc) + 1e-9
                    curc = cv2; croom .= room; cnurse .= nurse; nacc += 1
                else
                    room .= croom; nurse .= cnurse
                end
                if since_best % 40 == 0
                    room .= broom; nurse .= bnurse; curc = bestc; croom .= room; cnurse .= nurse
                end
            end
            kcount += 1
        end
        room .= broom; nurse .= bnurse
        newvals = materialize()
        newobj = obj_const
        for i in 1:nV
            newobj += ocoef[i] * newvals[vnames[i]]
        end
        if newobj < init_obj - 1e-7
            return Dict{String,Any}("method" => "agent_generated", "variables" => newvals, "diagnostics" => Dict{String,Any}("mode" => "improve", "objective" => newobj, "initial" => init_obj, "rounds" => rnd, "kicks" => kcount, "accepted" => nacc))
        end
        return fallback_result("no_improvement")
    end
    if is_rec
        return main_body()
    end
    try
        return main_body()
    catch
        return fallback_result("exception")
    end
end