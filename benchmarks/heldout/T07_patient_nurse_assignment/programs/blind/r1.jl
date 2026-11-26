function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    cfg = Dict{String,Any}()
    for (key, val) in primal_cfg
        cfg[string(key)] = val
    end
    cfg["__mode"] = "recover"
    return generated_primal_improvement(lr, raw_data, Dict{String,Float64}(); optimizer=optimizer, primal_cfg=cfg)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    isrec = string(get(primal_cfg, "__mode", "improve")) == "recover"
    bval = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bval isa Real ? Float64(bval) : 30.0
    function fallback_result()
        fv = Dict{String,Float64}()
        for (key, val) in feasible_solution
            fv[string(key)] = Float64(val)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => fv, "diagnostics" => Dict{String,Any}("note" => "returned_input"))
    end
    function core()
        mdl = lr.original.model
        allv = all_variables(mdl)
        nv = length(allv)
        vname = Vector{String}(undef, nv)
        vkind = zeros(Int, nv)
        va = zeros(Int, nv)
        vb = zeros(Int, nv)
        vc = zeros(Int, nv)
        vd = zeros(Int, nv)
        vindex = Dict{VariableRef,Int}()
        nameidx = Dict{String,Int}()
        prefs = ("vio_fair_shift_", "vio_fair_", "both_rooms_", "in_room_", "f_in_room_", "m_in_room_", "vio_gender_", "trans_", "age_group_max_", "age_group_min_", "x_", "y_", "vio_skill_", "ever_assigned_", "vio_load_", "dist_")
        pkind = (12, 13, 16, 14, 2, 3, 4, 5, 6, 7, 8, 1, 9, 10, 11, 15)
        plen = (3, 2, 4, 3, 2, 2, 2, 2, 2, 2, 3, 3, 2, 2, 2, 2)
        dims = zeros(Int, 4)
        for idx in 1:nv
            vref = allv[idx]
            vnm = name(vref)
            vname[idx] = vnm
            vindex[vref] = idx
            nameidx[vnm] = idx
            for jp in 1:length(prefs)
                pre = prefs[jp]
                startswith(vnm, pre) || continue
                parts = split(vnm[(ncodeunits(pre) + 1):end], '_')
                kd = pkind[jp]
                if length(parts) == plen[jp]
                    ints = zeros(Int, 4)
                    good = true
                    for qq in 1:length(parts)
                        tv = tryparse(Int, parts[qq])
                        if tv === nothing
                            good = false
                            break
                        end
                        ints[qq] = tv
                        if tv < ((kd == 5 && qq == 2) ? 0 : 1)
                            good = false
                            break
                        end
                    end
                    if good
                        vkind[idx] = kd
                        va[idx] = ints[1]
                        vb[idx] = ints[2]
                        vc[idx] = ints[3]
                        vd[idx] = ints[4]
                        if kd == 1
                            dims[1] = max(dims[1], ints[1]); dims[3] = max(dims[3], ints[2]); dims[4] = max(dims[4], ints[3])
                        elseif kd == 2 || kd == 3 || kd == 4 || kd == 6 || kd == 7
                            dims[3] = max(dims[3], ints[1]); dims[4] = max(dims[4], ints[2])
                        elseif kd == 5 || kd == 9
                            dims[1] = max(dims[1], ints[1]); dims[4] = max(dims[4], ints[2])
                        elseif kd == 8
                            dims[1] = max(dims[1], ints[1]); dims[2] = max(dims[2], ints[2]); dims[4] = max(dims[4], ints[3])
                        elseif kd == 10
                            dims[1] = max(dims[1], ints[1]); dims[2] = max(dims[2], ints[2])
                        elseif kd == 11 || kd == 15
                            dims[2] = max(dims[2], ints[1]); dims[4] = max(dims[4], ints[2])
                        elseif kd == 12
                            dims[2] = max(dims[2], ints[1], ints[2]); dims[4] = max(dims[4], ints[3])
                        elseif kd == 13
                            dims[2] = max(dims[2], ints[1], ints[2])
                        elseif kd == 14
                            dims[2] = max(dims[2], ints[1]); dims[3] = max(dims[3], ints[2]); dims[4] = max(dims[4], ints[3])
                        elseif kd == 16
                            dims[2] = max(dims[2], ints[1]); dims[3] = max(dims[3], ints[2], ints[3]); dims[4] = max(dims[4], ints[4])
                        end
                    end
                end
                break
            end
        end
        P = max(dims[1], 1)
        N = max(dims[2], 1)
        R = max(dims[3], 1)
        D = max(1, cld(dims[4], 3))
        S = 3 * D
        osign = lr.original.objective_sense == :Max ? -1.0 : 1.0
        oc = zeros(nv)
        objf = objective_function(mdl)
        for (vref, cf) in objf.terms
            ii = get(vindex, vref, 0)
            ii > 0 && (oc[ii] += osign * cf)
        end
        yex = falses(P, D)
        ycost = zeros(P, R, D)
        xex = falses(P, N, S)
        onw = falses(P, S)
        works = falses(N, S)
        tex = falses(P, D + 1)
        octr = zeros(P, D + 1)
        ocf = zeros(R, D)
        ocm = zeros(R, D)
        ocvg = zeros(R, D)
        ocamax = zeros(R, D)
        ocamin = zeros(R, D)
        ocskill = zeros(P, S)
        hasreq = falses(P, S)
        ocever = zeros(P, N)
        oclo = zeros(N, S)
        W = zeros(2)
        wseen = falses(2)
        ocin = zeros(N, R, S)
        ocd = zeros(N, S)
        for idx in 1:nv
            kd = vkind[idx]
            kd == 0 && continue
            a1 = va[idx]; a2 = vb[idx]; a3 = vc[idx]
            o1 = oc[idx]
            if kd == 1
                dy = div(a3 + 2, 3)
                yex[a1, dy] = true
                ycost[a1, a2, dy] = o1
            elseif kd == 2
                ocf[a1, div(a2 + 2, 3)] = o1
            elseif kd == 3
                ocm[a1, div(a2 + 2, 3)] = o1
            elseif kd == 4
                ocvg[a1, div(a2 + 2, 3)] = o1
            elseif kd == 6
                ocamax[a1, div(a2 + 2, 3)] = o1
            elseif kd == 7
                ocamin[a1, div(a2 + 2, 3)] = o1
            elseif kd == 5
                kk = div(a2, 3)
                if kk + 1 <= D + 1
                    tex[a1, kk + 1] = true
                    octr[a1, kk + 1] = o1
                end
            elseif kd == 8
                xex[a1, a2, a3] = true
                onw[a1, a3] = true
                works[a2, a3] = true
            elseif kd == 9
                ocskill[a1, a2] = o1
                hasreq[a1, a2] = true
            elseif kd == 10
                ocever[a1, a2] = o1
            elseif kd == 11
                oclo[a1, a2] = o1
                works[a1, a2] = true
            elseif kd == 12
                if !wseen[1] && a1 != a2
                    W[1] = o1
                    wseen[1] = true
                end
            elseif kd == 13
                if !wseen[2] && a1 != a2
                    W[2] = o1
                    wseen[2] = true
                end
            elseif kd == 14
                ocin[a1, a2, a3] = o1
                works[a1, a3] = true
            elseif kd == 15
                ocd[a1, a2] = o1
                works[a1, a2] = true
            end
        end
        age = zeros(P)
        female = falses(P)
        beds = fill(1000000, R)
        hasc15 = falses(P)
        c15seen = falses(P, R)
        qual = falses(P, N, S)
        isprev = falses(P, N)
        ml = zeros(N, S)
        wl = zeros(P, S)
        cin28 = zeros(N, S, R)
        cb28 = zeros(R, R, N, S)
        for (Fc, Sc) in list_of_constraint_types(mdl)
            isaff = Fc == AffExpr
            isvar = Fc == VariableRef
            (isaff || isvar) || continue
            eqc = occursin("EqualTo", string(Sc))
            for cref in all_constraints(mdl, Fc, Sc)
                cnm = name(cref)
                length(cnm) >= 4 || continue
                grp = cnm[1:4]
                if isvar
                    if grp == "c22_" && eqc
                        co = constraint_object(cref)
                        ii = get(vindex, co.func, 0)
                        if ii > 0 && vkind[ii] == 10 && co.set.value > 0.5
                            isprev[va[ii], vb[ii]] = true
                        end
                    end
                    continue
                end
                if !(grp == "c11_" || grp == "c12_" || grp == "c15_" || grp == "c16_" || grp == "c21_" || grp == "c22_" || grp == "c23_" || grp == "c28_")
                    continue
                end
                fn = constraint_object(cref).func
                crhs = normalized_rhs(cref)
                if grp == "c11_"
                    pr = split(cnm, '_')
                    rr = length(pr) >= 2 ? tryparse(Int, pr[2]) : nothing
                    if rr !== nothing && 1 <= rr <= R
                        beds[rr] = min(beds[rr], floor(Int, crhs + 1e-6))
                    end
                elseif grp == "c12_"
                    pp = 0; fem = false; hg = false
                    for (vref, cf) in fn.terms
                        ii = get(vindex, vref, 0)
                        ii == 0 && continue
                        if vkind[ii] == 1
                            pp = va[ii]
                        elseif vkind[ii] == 2
                            fem = true; hg = true
                        elseif vkind[ii] == 3
                            hg = true
                        end
                    end
                    (pp > 0 && hg) && (female[pp] = fem)
                elseif grp == "c15_"
                    for (vref, cf) in fn.terms
                        ii = get(vindex, vref, 0)
                        if ii > 0 && vkind[ii] == 1
                            hasc15[va[ii]] = true
                            c15seen[va[ii], vb[ii]] = true
                        end
                    end
                elseif grp == "c16_"
                    cag = 0.0; cy = 0.0; pp = 0
                    for (vref, cf) in fn.terms
                        ii = get(vindex, vref, 0)
                        ii == 0 && continue
                        if vkind[ii] == 6
                            cag = cf
                        elseif vkind[ii] == 1
                            cy = cf; pp = va[ii]
                        end
                    end
                    if pp > 0 && cag != 0.0
                        age[pp] = -cy / cag
                    end
                elseif grp == "c21_"
                    pp = 0
                    for (vref, cf) in fn.terms
                        ii = get(vindex, vref, 0)
                        (ii > 0 && vkind[ii] == 9) && (pp = va[ii])
                    end
                    if pp > 0
                        for (vref, cf) in fn.terms
                            ii = get(vindex, vref, 0)
                            (ii > 0 && vkind[ii] == 8) && (qual[va[ii], vb[ii], vc[ii]] = true)
                        end
                    end
                elseif grp == "c22_"
                    if eqc && crhs > 0.5
                        for (vref, cf) in fn.terms
                            ii = get(vindex, vref, 0)
                            (ii > 0 && vkind[ii] == 10) && (isprev[va[ii], vb[ii]] = true)
                        end
                    end
                elseif grp == "c23_"
                    nn = 0; sh = 0
                    for (vref, cf) in fn.terms
                        ii = get(vindex, vref, 0)
                        if ii > 0 && vkind[ii] == 11
                            nn = va[ii]; sh = vb[ii]
                        end
                    end
                    if nn > 0
                        ml[nn, sh] = crhs
                        for (vref, cf) in fn.terms
                            ii = get(vindex, vref, 0)
                            (ii > 0 && vkind[ii] == 8) && (wl[va[ii], vc[ii]] = cf)
                        end
                    end
                elseif grp == "c28_"
                    cdd = 0.0
                    for (vref, cf) in fn.terms
                        ii = get(vindex, vref, 0)
                        (ii > 0 && vkind[ii] == 15) && (cdd = cf)
                    end
                    if cdd != 0.0
                        for (vref, cf) in fn.terms
                            ii = get(vindex, vref, 0)
                            ii == 0 && continue
                            if vkind[ii] == 16
                                cb28[vb[ii], vc[ii], va[ii], vd[ii]] = -cf / cdd
                            elseif vkind[ii] == 14
                                cin28[va[ii], vc[ii], vb[ii]] = -cf / cdd
                            end
                        end
                    end
                end
            end
        end
        prevroom = zeros(Int, P)
        for pq in 1:P
            hasc15[pq] || continue
            cand = 0; ncand = 0
            for rq in 1:R
                if !c15seen[pq, rq]
                    cand = rq; ncand += 1
                end
            end
            ncand == 1 && (prevroom[pq] = cand)
        end
        mld = [ml[a, b] > 1e-12 ? ml[a, b] : 1.0 for a in 1:N, b in 1:S]
        minplus12 = fill(Inf, D)
        for pq in 1:P, dq in 1:D
            yex[pq, dq] && (minplus12[dq] = min(minplus12[dq], age[pq] + 12.0))
        end
        WN = [Int[] for _s in 1:S]
        for sq in 1:S, nq0 in 1:N
            works[nq0, sq] && push!(WN[sq], nq0)
        end
        room = zeros(Int, P, D)
        nurse = zeros(Int, P, S)
        occ = [Int[] for _r in 1:R, _d in 1:D]
        cnt = zeros(Int, N, S, R)
        ldv = zeros(N, S)
        rel = zeros(N, S)
        Tn = zeros(N)
        evcnt = zeros(Int, P, N)
        rc_p = Int[]; rc_d = Int[]; rc_r = Int[]; rc_old = Int[]
        nc_p = Int[]; nc_s = Int[]; nc_n = Int[]; nc_old = Int[]
        rdl = Tuple{Int,Int}[]; trl = Int[]; nsl = Tuple{Int,Int}[]; fsl = Tuple{Int,Int}[]
        ftl = Int[]; evl = Tuple{Int,Int}[]; skl = Tuple{Int,Int}[]
        abuf = Int[]
        rngs = UInt64[0x9e3779b97f4a7c15]
        curobj = [0.0]
        nmv = [0]
        deadline = t0 + max(0.05, 0.86 * budget - 0.8)

        function pushu!(lst, x)
            for y in lst
                y == x && return nothing
            end
            push!(lst, x)
            return nothing
        end
        function rnd(m::Int)
            z = rngs[1] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
            rngs[1] = z
            return Int((z >> 33) % UInt64(max(m, 1))) + 1
        end
        function assign_room!(p, d, r)
            o = room[p, d]
            o == r && return nothing
            if o > 0
                lst = occ[o, d]
                for k in 1:length(lst)
                    if lst[k] == p
                        lst[k] = lst[end]
                        pop!(lst)
                        break
                    end
                end
            end
            r > 0 && push!(occ[r, d], p)
            room[p, d] = r
            for s in (3 * d - 2):min(3 * d, S)
                n = nurse[p, s]
                if n > 0
                    o > 0 && (cnt[n, s, o] -= 1)
                    r > 0 && (cnt[n, s, r] += 1)
                end
            end
            return nothing
        end
        function assign_nurse!(p, s, n)
            o = nurse[p, s]
            o == n && return nothing
            r = room[p, div(s + 2, 3)]
            if o > 0
                evcnt[p, o] -= 1
                ldv[o, s] -= wl[p, s]
                x = ldv[o, s] / mld[o, s]
                Tn[o] += x - rel[o, s]
                rel[o, s] = x
                r > 0 && (cnt[o, s, r] -= 1)
            end
            if n > 0
                evcnt[p, n] += 1
                ldv[n, s] += wl[p, s]
                x = ldv[n, s] / mld[n, s]
                Tn[n] += x - rel[n, s]
                rel[n, s] = x
                r > 0 && (cnt[n, s, r] += 1)
            end
            nurse[p, s] = n
            return nothing
        end
        function rebuild!()
            fill!(cnt, 0); fill!(ldv, 0.0); fill!(rel, 0.0); fill!(Tn, 0.0); fill!(evcnt, 0)
            for r in 1:R, d in 1:D
                empty!(occ[r, d])
            end
            for p in 1:P, d in 1:D
                r = room[p, d]
                r > 0 && push!(occ[r, d], p)
            end
            for p in 1:P, s in 1:S
                n = nurse[p, s]
                n > 0 || continue
                evcnt[p, n] += 1
                ldv[n, s] += wl[p, s]
                r = room[p, div(s + 2, 3)]
                r > 0 && (cnt[n, s, r] += 1)
            end
            for n in 1:N, s in 1:S
                rel[n, s] = ldv[n, s] / mld[n, s]
                Tn[n] += rel[n, s]
            end
            return nothing
        end
        function rd_info(r, d)
            lst = occ[r, d]
            isempty(lst) && return (false, false, 0.0, 0.0, 0.0)
            hf = false; hm = false; mx = 0.0; mn = Inf; eq = 0.0
            for p in lst
                eq += ycost[p, r, d]
                if female[p]
                    hf = true
                else
                    hm = true
                end
                a = age[p]
                a > mx && (mx = a)
                a < mn && (mn = a)
            end
            amin = max(0.0, min(mn, minplus12[d], 12.0))
            amax = max(mx, amin)
            return (hf, hm, amax, amin, eq)
        end
        function rd_cost(r, d)
            hf, hm, amax, amin, eq = rd_info(r, d)
            c = eq + ocamax[r, d] * amax + ocamin[r, d] * amin
            hf && (c += ocf[r, d])
            hm && (c += ocm[r, d])
            (hf && hm) && (c += ocvg[r, d])
            return c
        end
        function tr_val(p, k)
            if k == 0
                return hasc15[p] && room[p, 1] != prevroom[p]
            end
            return room[p, k + 1] != room[p, k]
        end
        function tr_cost(p)
            c = 0.0
            for k in 0:(D - 1)
                if tex[p, k + 1] && tr_val(p, k)
                    c += octr[p, k + 1]
                end
            end
            return c
        end
        function ns_cost(n, s)
            empty!(abuf)
            for r in 1:R
                cnt[n, s, r] > 0 && push!(abuf, r)
            end
            isempty(abuf) && return 0.0
            c = 0.0; dsum = 0.0
            for r in abuf
                c += ocin[n, r, s]
                dsum += cin28[n, s, r]
                for r2 in abuf
                    r2 != r && (dsum += cb28[r, r2, n, s])
                end
            end
            return c + ocd[n, s] * dsum
        end
        load_cost(n, s) = oclo[n, s] * max(0.0, ldv[n, s] - ml[n, s])
        ever_cost(p, n) = (evcnt[p, n] > 0 && !isprev[p, n]) ? ocever[p, n] : 0.0
        function skill_cost(p, s)
            hasreq[p, s] || return 0.0
            n = nurse[p, s]
            return (n > 0 && qual[p, n, s]) ? 0.0 : ocskill[p, s]
        end
        function local_cost()
            c = 0.0
            for (r, d) in rdl
                c += rd_cost(r, d)
            end
            for p in trl
                c += tr_cost(p)
            end
            for (n, s) in nsl
                c += ns_cost(n, s) + load_cost(n, s)
            end
            wfs = W[1]
            wf = W[2]
            for i in 1:length(fsl)
                n, s = fsl[i]
                v = rel[n, s]
                for j in WN[s]
                    c += wfs * abs(v - rel[j, s])
                end
                for k in 1:(i - 1)
                    n2, s2 = fsl[k]
                    s2 == s && (c -= wfs * abs(v - rel[n2, s]))
                end
            end
            for i in 1:length(ftl)
                n = ftl[i]
                v = Tn[n]
                for j in 1:N
                    c += wf * abs(v - Tn[j])
                end
                for k in 1:(i - 1)
                    c -= wf * abs(v - Tn[ftl[k]])
                end
            end
            for (p, n) in evl
                c += ever_cost(p, n)
            end
            for (p, s) in skl
                c += skill_cost(p, s)
            end
            return c
        end
        function clearmv!()
            empty!(rc_p); empty!(rc_d); empty!(rc_r)
            empty!(nc_p); empty!(nc_s); empty!(nc_n)
            return nothing
        end
        function try_move!(thr)
            nmv[1] += 1
            empty!(rdl); empty!(trl); empty!(nsl); empty!(fsl); empty!(ftl); empty!(evl); empty!(skl)
            for i in 1:length(rc_p)
                p = rc_p[i]; d = rc_d[i]; r = rc_r[i]
                o = room[p, d]
                o > 0 && pushu!(rdl, (o, d))
                r > 0 && pushu!(rdl, (r, d))
                pushu!(trl, p)
                for s in (3 * d - 2):min(3 * d, S)
                    n = nurse[p, s]
                    n > 0 && pushu!(nsl, (n, s))
                end
            end
            for i in 1:length(nc_p)
                p = nc_p[i]; s = nc_s[i]; n = nc_n[i]
                o = nurse[p, s]
                if o > 0
                    pushu!(nsl, (o, s)); pushu!(fsl, (o, s)); pushu!(ftl, o); pushu!(evl, (p, o))
                end
                if n > 0
                    pushu!(nsl, (n, s)); pushu!(fsl, (n, s)); pushu!(ftl, n); pushu!(evl, (p, n))
                end
                pushu!(skl, (p, s))
            end
            before = local_cost()
            resize!(rc_old, length(rc_p))
            resize!(nc_old, length(nc_p))
            for i in 1:length(rc_p)
                rc_old[i] = room[rc_p[i], rc_d[i]]
                assign_room!(rc_p[i], rc_d[i], rc_r[i])
            end
            for i in 1:length(nc_p)
                nc_old[i] = nurse[nc_p[i], nc_s[i]]
                assign_nurse!(nc_p[i], nc_s[i], nc_n[i])
            end
            capok = true
            for (r, d) in rdl
                if length(occ[r, d]) > beds[r]
                    capok = false
                    break
                end
            end
            after = local_cost()
            delta = after - before
            if capok && delta < thr
                return (true, delta)
            end
            for i in length(nc_p):-1:1
                assign_nurse!(nc_p[i], nc_s[i], nc_old[i])
            end
            for i in length(rc_p):-1:1
                assign_room!(rc_p[i], rc_d[i], rc_old[i])
            end
            return (false, capok ? delta : Inf)
        end
        function total_obj()
            c = 0.0
            for r in 1:R, d in 1:D
                c += rd_cost(r, d)
            end
            for p in 1:P
                c += tr_cost(p)
            end
            for s in 1:S
                ws = WN[s]
                for n in ws
                    c += ns_cost(n, s) + load_cost(n, s)
                end
                for i in 1:length(ws), j in (i + 1):length(ws)
                    c += W[1] * abs(rel[ws[i], s] - rel[ws[j], s])
                end
            end
            for i in 1:N, j in (i + 1):N
                c += W[2] * abs(Tn[i] - Tn[j])
            end
            for p in 1:P, n in 1:N
                c += ever_cost(p, n)
            end
            for p in 1:P, s in 1:S
                c += skill_cost(p, s)
            end
            return c
        end
        function add_align!(p, d, r2)
            for s in (3 * d - 2):min(3 * d, S)
                onw[p, s] || continue
                np = nurse[p, s]
                for q in occ[r2, d]
                    q == p && continue
                    onw[q, s] || continue
                    nq = nurse[q, s]
                    nq == np && break
                    if nq > 0 && xex[p, nq, s]
                        push!(nc_p, p); push!(nc_s, s); push!(nc_n, nq)
                        break
                    end
                end
            end
            return nothing
        end
        function fill_rest!(p, d, r2)
            dd = d
            while dd <= D && yex[p, dd]
                if room[p, dd] != r2
                    push!(rc_p, p); push!(rc_d, dd); push!(rc_r, r2)
                end
                dd += 1
            end
            return nothing
        end
        function add_swapn!(p, q, d)
            for s in (3 * d - 2):min(3 * d, S)
                (onw[p, s] && onw[q, s]) || continue
                np = nurse[p, s]; nq = nurse[q, s]
                (np > 0 && nq > 0 && np != nq && xex[p, nq, s] && xex[q, np, s]) || continue
                push!(nc_p, p); push!(nc_s, s); push!(nc_n, nq)
                push!(nc_p, q); push!(nc_s, s); push!(nc_n, np)
            end
            return nothing
        end
        function ls_pass!()
            improved = false
            thr = -1e-7
            for p in 1:P
                for d in 1:D
                    yex[p, d] || continue
                    time() > deadline && return improved
                    for r2 in 1:R
                        r2 == room[p, d] && continue
                        clearmv!()
                        push!(rc_p, p); push!(rc_d, d); push!(rc_r, r2)
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                            continue
                        end
                        add_align!(p, d, r2)
                        if !isempty(nc_p)
                            ok, dl = try_move!(thr)
                            if ok
                                curobj[1] += dl; improved = true
                                continue
                            end
                        end
                        clearmv!()
                        fill_rest!(p, d, r2)
                        length(rc_p) > 1 || continue
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                            continue
                        end
                        for i in 1:length(rc_p)
                            add_align!(p, rc_d[i], r2)
                        end
                        isempty(nc_p) && continue
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                        end
                    end
                end
            end
            for d in 1:D
                for p in 1:P
                    yex[p, d] || continue
                    time() > deadline && return improved
                    for q in (p + 1):P
                        yex[q, d] || continue
                        ra = room[p, d]; rb = room[q, d]
                        (ra == rb || ra == 0 || rb == 0) && continue
                        clearmv!()
                        push!(rc_p, p); push!(rc_d, d); push!(rc_r, rb)
                        push!(rc_p, q); push!(rc_d, d); push!(rc_r, ra)
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                            continue
                        end
                        add_swapn!(p, q, d)
                        isempty(nc_p) && continue
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                        end
                    end
                end
            end
            for s in 1:S
                time() > deadline && return improved
                ws = WN[s]
                length(ws) >= 2 || continue
                d = div(s + 2, 3)
                for p in 1:P
                    onw[p, s] || continue
                    for n2 in ws
                        (n2 == nurse[p, s] || !xex[p, n2, s]) && continue
                        clearmv!()
                        push!(nc_p, p); push!(nc_s, s); push!(nc_n, n2)
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                        end
                    end
                end
                for n1 in ws, r in 1:R
                    for n2 in ws
                        n2 == n1 && continue
                        cnt[n1, s, r] > 0 || break
                        clearmv!()
                        for q in occ[r, d]
                            (onw[q, s] && nurse[q, s] == n1 && xex[q, n2, s]) || continue
                            push!(nc_p, q); push!(nc_s, s); push!(nc_n, n2)
                        end
                        isempty(nc_p) && continue
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                        end
                    end
                end
                for i in 1:length(ws), j in (i + 1):length(ws)
                    n1 = ws[i]; n2 = ws[j]
                    for r in 1:R, r2 in 1:R
                        r == r2 && continue
                        (cnt[n1, s, r] > 0 && cnt[n2, s, r2] > 0) || continue
                        clearmv!()
                        for q in occ[r, d]
                            (onw[q, s] && nurse[q, s] == n1 && xex[q, n2, s]) || continue
                            push!(nc_p, q); push!(nc_s, s); push!(nc_n, n2)
                        end
                        for q in occ[r2, d]
                            (onw[q, s] && nurse[q, s] == n2 && xex[q, n1, s]) || continue
                            push!(nc_p, q); push!(nc_s, s); push!(nc_n, n1)
                        end
                        isempty(nc_p) && continue
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                        end
                    end
                    clearmv!()
                    for q in 1:P
                        onw[q, s] || continue
                        if nurse[q, s] == n1 && xex[q, n2, s]
                            push!(nc_p, q); push!(nc_s, s); push!(nc_n, n2)
                        elseif nurse[q, s] == n2 && xex[q, n1, s]
                            push!(nc_p, q); push!(nc_s, s); push!(nc_n, n1)
                        end
                    end
                    isempty(nc_p) && continue
                    ok, dl = try_move!(thr)
                    if ok
                        curobj[1] += dl; improved = true
                    end
                end
            end
            for p in 1:P
                time() > deadline && return improved
                for n1 in 1:N
                    evcnt[p, n1] > 0 || continue
                    for n2 in 1:N
                        n2 == n1 && continue
                        evcnt[p, n1] > 0 || break
                        clearmv!()
                        for s in 1:S
                            (onw[p, s] && nurse[p, s] == n1 && xex[p, n2, s]) || continue
                            push!(nc_p, p); push!(nc_s, s); push!(nc_n, n2)
                        end
                        isempty(nc_p) && continue
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                            continue
                        end
                        clearmv!()
                        for s in 1:S
                            (onw[p, s] && nurse[p, s] == n1 && xex[p, n2, s]) || continue
                            push!(nc_p, p); push!(nc_s, s); push!(nc_n, n2)
                            dq = div(s + 2, 3)
                            rq = room[p, dq]
                            rq > 0 || continue
                            for q in occ[rq, dq]
                                q == p && continue
                                (onw[q, s] && nurse[q, s] == n1 && xex[q, n2, s]) || continue
                                push!(nc_p, q); push!(nc_s, s); push!(nc_n, n2)
                            end
                        end
                        length(nc_p) > 0 || continue
                        ok, dl = try_move!(thr)
                        if ok
                            curobj[1] += dl; improved = true
                        end
                    end
                end
            end
            return improved
        end
        function perturb!(k)
            for it in 1:k
                t = rnd(3)
                if t == 1
                    R < 2 && continue
                    p = rnd(P)
                    cntd = 0
                    for d in 1:D
                        yex[p, d] && (cntd += 1)
                    end
                    cntd == 0 && continue
                    j = rnd(cntd); d0 = 0
                    for d in 1:D
                        if yex[p, d]
                            j -= 1
                            if j == 0
                                d0 = d
                                break
                            end
                        end
                    end
                    d0 == 0 && continue
                    r2 = rnd(R)
                    r2 == room[p, d0] && continue
                    clearmv!()
                    fill_rest!(p, d0, r2)
                    isempty(rc_p) && continue
                    for i in 1:length(rc_p)
                        add_align!(p, rc_d[i], r2)
                    end
                    ok, dl = try_move!(Inf)
                    ok && (curobj[1] += dl)
                elseif t == 2
                    d = rnd(D)
                    cntd = 0
                    for p in 1:P
                        yex[p, d] && (cntd += 1)
                    end
                    cntd < 2 && continue
                    i1 = rnd(cntd); i2 = rnd(cntd)
                    i1 == i2 && continue
                    p1 = 0; q1 = 0; j = 0
                    for p in 1:P
                        if yex[p, d]
                            j += 1
                            j == i1 && (p1 = p)
                            j == i2 && (q1 = p)
                        end
                    end
                    (p1 == 0 || q1 == 0) && continue
                    ra = room[p1, d]; rb = room[q1, d]
                    (ra == rb || ra == 0 || rb == 0) && continue
                    clearmv!()
                    push!(rc_p, p1); push!(rc_d, d); push!(rc_r, rb)
                    push!(rc_p, q1); push!(rc_d, d); push!(rc_r, ra)
                    add_swapn!(p1, q1, d)
                    ok, dl = try_move!(Inf)
                    ok && (curobj[1] += dl)
                else
                    s = rnd(S)
                    ws = WN[s]
                    length(ws) < 2 && continue
                    n1 = ws[rnd(length(ws))]; n2 = ws[rnd(length(ws))]
                    n1 == n2 && continue
                    d = div(s + 2, 3)
                    r0 = rnd(R); rr = 0
                    for t2 in 0:(R - 1)
                        r = mod1(r0 + t2, R)
                        if cnt[n1, s, r] > 0
                            rr = r
                            break
                        end
                    end
                    rr == 0 && continue
                    clearmv!()
                    for q in occ[rr, d]
                        (onw[q, s] && nurse[q, s] == n1 && xex[q, n2, s]) || continue
                        push!(nc_p, q); push!(nc_s, s); push!(nc_n, n2)
                    end
                    isempty(nc_p) && continue
                    ok, dl = try_move!(Inf)
                    ok && (curobj[1] += dl)
                end
            end
            return nothing
        end
        function greedy!()
            fill!(room, 0); fill!(nurse, 0); rebuild!()
            for d in 1:D
                for p in 1:P
                    if yex[p, d] && d > 1 && yex[p, d - 1]
                        r = room[p, d - 1]
                        if r > 0 && length(occ[r, d]) < beds[r]
                            assign_room!(p, d, r)
                        end
                    end
                end
                newl = Int[]
                for p in 1:P
                    (yex[p, d] && room[p, d] == 0 && d == 1 && prevroom[p] > 0) && push!(newl, p)
                end
                for p in 1:P
                    (yex[p, d] && room[p, d] == 0 && !(d == 1 && prevroom[p] > 0)) && push!(newl, p)
                end
                for p in newl
                    best = 0; bestc = Inf
                    for r in 1:R
                        length(occ[r, d]) < beds[r] || continue
                        c0 = rd_cost(r, d)
                        push!(occ[r, d], p)
                        c1 = rd_cost(r, d)
                        pop!(occ[r, d])
                        c = c1 - c0
                        if d == 1
                            (tex[p, 1] && hasc15[p] && r != prevroom[p]) && (c += octr[p, 1])
                        elseif yex[p, d - 1] && room[p, d - 1] > 0 && tex[p, d] && r != room[p, d - 1]
                            c += octr[p, d]
                        end
                        dd = d + 1
                        while dd <= D && yex[p, dd]
                            c += ycost[p, r, dd]
                            dd += 1
                        end
                        if c < bestc - 1e-12
                            bestc = c; best = r
                        end
                    end
                    if best == 0
                        bsl = typemax(Int)
                        for r in 1:R
                            sl = length(occ[r, d]) - beds[r]
                            if sl < bsl
                                bsl = sl; best = r
                            end
                        end
                    end
                    assign_room!(p, d, best)
                end
            end
            for s in 1:S
                ws = WN[s]
                isempty(ws) && continue
                d = div(s + 2, 3)
                clusters = Vector{Vector{Int}}()
                for r in 1:R
                    cl = Int[]
                    for q in occ[r, d]
                        onw[q, s] && push!(cl, q)
                    end
                    isempty(cl) || push!(clusters, cl)
                end
                for p in 1:P
                    (onw[p, s] && room[p, d] == 0) && push!(clusters, [p])
                end
                isempty(clusters) && continue
                wts = [sum(wl[q, s] for q in cl) for cl in clusters]
                ord = sortperm(wts, rev = true)
                for oi in ord
                    cl = clusters[oi]
                    bestn = 0; bestc = Inf
                    for n in ws
                        all(q -> xex[q, n, s], cl) || continue
                        clearmv!()
                        for q in cl
                            push!(nc_p, q); push!(nc_s, s); push!(nc_n, n)
                        end
                        ok, dl = try_move!(-Inf)
                        if dl < bestc - 1e-12
                            bestc = dl; bestn = n
                        end
                    end
                    if bestn > 0
                        clearmv!()
                        for q in cl
                            push!(nc_p, q); push!(nc_s, s); push!(nc_n, bestn)
                        end
                        try_move!(Inf)
                    else
                        for q in cl
                            for n in ws
                                if xex[q, n, s]
                                    assign_nurse!(q, s, n)
                                    break
                                end
                            end
                        end
                    end
                end
            end
            return nothing
        end
        function build_values()
            rebuild!()
            relx = zeros(N, S)
            for p in 1:P, s in 1:S
                n = nurse[p, s]
                n > 0 && (relx[n, s] += wl[p, s] / mld[n, s])
            end
            Tx = zeros(N)
            for n in 1:N, s in 1:S
                Tx[n] += relx[n, s]
            end
            vals = zeros(nv)
            for i in 1:nv
                k = vkind[i]
                a1 = va[i]; a2 = vb[i]; a3 = vc[i]; a4 = vd[i]
                val = 0.0
                if k == 1
                    val = room[a1, div(a3 + 2, 3)] == a2 ? 1.0 : 0.0
                elseif k == 2 || k == 3 || k == 4 || k == 6 || k == 7
                    hf, hm, amax, amin, eq = rd_info(a1, div(a2 + 2, 3))
                    if k == 2
                        val = hf ? 1.0 : 0.0
                    elseif k == 3
                        val = hm ? 1.0 : 0.0
                    elseif k == 4
                        val = (hf && hm) ? 1.0 : 0.0
                    elseif k == 6
                        val = amax
                    else
                        val = amin
                    end
                elseif k == 5
                    val = tr_val(a1, div(a2, 3)) ? 1.0 : 0.0
                elseif k == 8
                    val = nurse[a1, a3] == a2 ? 1.0 : 0.0
                elseif k == 9
                    n = nurse[a1, a2]
                    val = (n > 0 && qual[a1, n, a2]) ? 0.0 : 1.0
                elseif k == 10
                    val = (isprev[a1, a2] || evcnt[a1, a2] > 0) ? 1.0 : 0.0
                elseif k == 11
                    val = max(0.0, ldv[a1, a2] - ml[a1, a2])
                elseif k == 12
                    val = max(0.0, relx[a1, a3] - relx[a2, a3])
                elseif k == 13
                    val = max(0.0, Tx[a1] - Tx[a2])
                elseif k == 14
                    val = cnt[a1, a3, a2] > 0 ? 1.0 : 0.0
                elseif k == 15
                    dsum = 0.0
                    for r in 1:R
                        cnt[a1, a2, r] > 0 || continue
                        dsum += cin28[a1, a2, r]
                        for r2 in 1:R
                            (r2 != r && cnt[a1, a2, r2] > 0) && (dsum += cb28[r, r2, a1, a2])
                        end
                    end
                    val = dsum
                elseif k == 16
                    val = (cnt[a1, a4, a2] > 0 && cnt[a1, a4, a3] > 0) ? 1.0 : 0.0
                end
                vals[i] = val
            end
            return vals
        end
        function maxviol(vals)
            mv = 0.0
            for (Fc, Sc) in list_of_constraint_types(mdl)
                ss = string(Sc)
                isle = occursin("LessThan", ss)
                isge = occursin("GreaterThan", ss)
                iseq = occursin("EqualTo", ss)
                isbin = occursin("ZeroOne", ss)
                if Fc == AffExpr
                    (isle || isge || iseq) || continue
                    for cref in all_constraints(mdl, Fc, Sc)
                        fn = constraint_object(cref).func
                        lhs = fn.constant
                        for (vref, cf) in fn.terms
                            ii = get(vindex, vref, 0)
                            ii > 0 && (lhs += cf * vals[ii])
                        end
                        rhs = normalized_rhs(cref)
                        if isle
                            mv = max(mv, lhs - rhs)
                        elseif isge
                            mv = max(mv, rhs - lhs)
                        else
                            mv = max(mv, abs(lhs - rhs))
                        end
                    end
                elseif Fc == VariableRef
                    for cref in all_constraints(mdl, Fc, Sc)
                        co = constraint_object(cref)
                        ii = get(vindex, co.func, 0)
                        ii == 0 && continue
                        xv = vals[ii]
                        if isle
                            mv = max(mv, xv - co.set.upper)
                        elseif isge
                            mv = max(mv, co.set.lower - xv)
                        elseif iseq
                            mv = max(mv, abs(xv - co.set.value))
                        elseif isbin
                            mv = max(mv, min(abs(xv), abs(xv - 1.0)))
                        end
                    end
                end
            end
            return mv
        end
        function make_result(vals, diag)
            outv = Dict{String,Float64}()
            for vn in lr.original.variable_names
                ii = get(nameidx, string(vn), 0)
                outv[string(vn)] = ii > 0 ? vals[ii] : 0.0
            end
            return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => diag)
        end

        if isrec
            greedy!()
            gobj = total_obj()
            gvals = build_values()
            gviol = maxviol(gvals)
            return make_result(gvals, Dict{String,Any}("mode" => "recover", "obj_est" => gobj, "max_viol" => gviol))
        end
        for idx in 1:nv
            kd = vkind[idx]
            (kd == 1 || kd == 8) || continue
            vv = get(feasible_solution, vname[idx], 0.0)
            fv = vv isa Real ? Float64(vv) : 0.0
            fv > 0.5 || continue
            if kd == 1
                room[va[idx], div(vc[idx] + 2, 3)] = vb[idx]
            else
                nurse[va[idx], vc[idx]] = vb[idx]
            end
        end
        rebuild!()
        curobj[1] = total_obj()
        startobj = curobj[1]
        bestobj = [curobj[1]]
        best_room = copy(room)
        best_nurse = copy(nurse)
        npass = 0
        stall = 0
        while time() < deadline
            imp = ls_pass!()
            npass += 1
            if curobj[1] < bestobj[1] - 1e-9
                bestobj[1] = curobj[1]
                copyto!(best_room, room)
                copyto!(best_nurse, nurse)
                stall = 0
            end
            if !imp && time() < deadline
                if curobj[1] > bestobj[1] + 1e-9
                    copyto!(room, best_room)
                    copyto!(nurse, best_nurse)
                    rebuild!()
                    curobj[1] = total_obj()
                end
                stall += 1
                perturb!(1 + rnd(4) + min(div(stall, 10), 6))
            end
        end
        copyto!(room, best_room)
        copyto!(nurse, best_nurse)
        fvals = build_values()
        fviol = maxviol(fvals)
        newobj = 0.0
        inobj = 0.0
        for idx in 1:nv
            newobj += oc[idx] * fvals[idx]
            vv = get(feasible_solution, vname[idx], 0.0)
            inobj += oc[idx] * (vv isa Real ? Float64(vv) : 0.0)
        end
        if fviol <= 1e-6 && newobj < inobj - 1e-9
            return make_result(fvals, Dict{String,Any}("mode" => "improve", "start_obj" => startobj, "input_obj" => inobj, "final_obj" => newobj, "passes" => npass, "moves" => nmv[1], "max_viol" => fviol))
        end
        return fallback_result()
    end
    if isrec
        return core()
    end
    try
        return core()
    catch
        return fallback_result()
    end
end