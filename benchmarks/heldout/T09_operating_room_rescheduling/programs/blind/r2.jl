function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    model = lr.original.model
    sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    allv = all_variables(model)
    nv = length(allv)
    vidx = Dict{VariableRef,Int}()
    vname = Vector{String}(undef, nv)
    for i in 1:nv
        vidx[allv[i]] = i
        vname[i] = name(allv[i])
    end
    function splitints(parts)
        local out = Int[]
        for pt in parts
            local v = tryparse(Int, pt)
            v === nothing && return nothing
            push!(out, v)
        end
        return out
    end
    vkind = zeros(Int, nv)
    va = zeros(Int, nv)
    vbb = zeros(Int, nv)
    vcc = zeros(Int, nv)
    kmap = Dict("s" => 3, "g" => 4, "sS" => 5, "eS" => 6, "i" => 7, "cB" => 8, "oB" => 9, "cR" => 10, "oR" => 11, "cPACU" => 12)
    cnt = zeros(Int, 5)
    for i in 1:nv
        nm = vname[i]
        if startswith(nm, "x_")
            ids = splitints(split(nm[3:end], '_'))
            if ids !== nothing && length(ids) == 3 && minimum(ids) >= 1
                vkind[i] = 1; va[i] = ids[1]; vbb[i] = ids[2]; vcc[i] = ids[3]
                cnt[1] = max(cnt[1], ids[1]); cnt[2] = max(cnt[2], ids[2]); cnt[3] = max(cnt[3], ids[3])
            end
        elseif startswith(nm, "z_")
            ids = splitints(split(nm[3:end], '_'))
            if ids !== nothing && length(ids) == 2
                vkind[i] = 2; va[i] = ids[1]; vbb[i] = ids[2]
            end
        elseif nm == "oPACU"
            vkind[i] = 13
        else
            br = findfirst(isequal('['), nm)
            if br !== nothing && br > 1 && endswith(nm, "]")
                kd = get(kmap, nm[1:br-1], 0)
                id = tryparse(Int, nm[br+1:end-1])
                if kd > 0 && id !== nothing && id >= 1
                    vkind[i] = kd; va[i] = id
                    kd == 3 && (cnt[1] = max(cnt[1], id))
                    kd == 8 && (cnt[2] = max(cnt[2], id))
                    (kd == 5 || kd == 6 || kd == 7) && (cnt[4] = max(cnt[4], id))
                    (kd == 10 || kd == 11) && (cnt[5] = max(cnt[5], id))
                end
            end
        end
    end
    nQ = cnt[1]; nB = cnt[2]; nK = cnt[3]; nS = cnt[4]; nR = cnt[5]
    xv = zeros(Int, max(nQ, 1), max(nB, 1), max(nK, 1))
    sv = zeros(Int, nQ); gv = zeros(Int, nQ); cPv = zeros(Int, nQ)
    sSv = zeros(Int, nS); eSv = zeros(Int, nS); iv = zeros(Int, nS)
    cBv = zeros(Int, nB); oBv = zeros(Int, nB); cRv = zeros(Int, nR); oRv = zeros(Int, nR)
    oPv = zeros(Int, 1)
    zlist = Tuple{Int,Int,Int}[]
    for i in 1:nv
        kd = vkind[i]; a = va[i]
        if kd == 1
            xv[a, vbb[i], vcc[i]] = i
        elseif kd == 2
            push!(zlist, (a, vbb[i], i))
        elseif kd == 3 && a <= nQ
            sv[a] = i
        elseif kd == 4 && a <= nQ
            gv[a] = i
        elseif kd == 5 && a <= nS
            sSv[a] = i
        elseif kd == 6 && a <= nS
            eSv[a] = i
        elseif kd == 7 && a <= nS
            iv[a] = i
        elseif kd == 8 && a <= nB
            cBv[a] = i
        elseif kd == 9 && a <= nB
            oBv[a] = i
        elseif kd == 10 && a <= nR
            cRv[a] = i
        elseif kd == 11 && a <= nR
            oRv[a] = i
        elseif kd == 12 && a <= nQ
            cPv[a] = i
        elseif kd == 13
            oPv[1] = i
        end
    end
    lbv = zeros(nv); ubv = zeros(nv); isint = falses(nv)
    for i in 1:nv
        v = allv[i]
        if is_binary(v)
            lbv[i] = 0.0; ubv[i] = 1.0; isint[i] = true
        else
            lbv[i] = has_lower_bound(v) ? lower_bound(v) : -Inf
            ubv[i] = has_upper_bound(v) ? upper_bound(v) : Inf
            isint[i] = is_integer(v)
        end
    end
    ocoef = zeros(nv)
    objf = objective_function(model)
    for (v, cf) in objf.terms
        ocoef[vidx[v]] += sgn * cf
    end
    oconst = sgn * objf.constant
    rI = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rLo = Float64[]; rHi = Float64[]
    perm = falses(max(nQ, 1), max(nB, 1))
    SB = zeros(nB); EB = fill(1e9, nB); OB = fill(1e9, nB); D = zeros(nQ); room = zeros(Int, nB)
    ER = fill(1e9, nR); OR = fill(1e9, nR); Lp = zeros(nQ); EPa = [1e9]; OPa = [1e9]
    Sold = zeros(nQ); Tpre = zeros(nQ); TpTO = zeros(nQ); W = zeros(nQ); surg = zeros(Int, nQ)
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for c in all_constraints(model, F, S)
            cobj_ = constraint_object(c)
            fn_ = cobj_.func; st_ = cobj_.set
            lo = -Inf; hi = Inf
            if st_ isa MOI.LessThan
                hi = st_.upper - fn_.constant
            elseif st_ isa MOI.GreaterThan
                lo = st_.lower - fn_.constant
            elseif st_ isa MOI.EqualTo
                lo = st_.value - fn_.constant; hi = lo
            elseif st_ isa MOI.Interval
                lo = st_.lower - fn_.constant; hi = st_.upper - fn_.constant
            else
                continue
            end
            idxs = Int[]; cfs = Float64[]
            for (v, cf) in fn_.terms
                push!(idxs, vidx[v]); push!(cfs, cf)
            end
            push!(rI, idxs); push!(rC, cfs); push!(rLo, lo); push!(rHi, hi)
            cn = name(c)
            (length(cn) >= 2 && cn[1] == 'c') || continue
            parts = split(cn[2:end], '_')
            gid = tryparse(Int, parts[1])
            gid === nothing && continue
            ids = splitints(parts[2:end])
            ids === nothing && continue
            if gid == 6 && length(ids) == 2
                if ids[2] <= nQ && ids[1] <= nB
                    perm[ids[2], ids[1]] = true
                    for j in eachindex(idxs)
                        vkind[idxs[j]] == 1 && (SB[ids[1]] = max(SB[ids[1]], -cfs[j]))
                    end
                end
            elseif gid == 15 && length(ids) == 3
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (D[va[idxs[j]]] = -cfs[j])
                end
            elseif gid == 16 && length(ids) == 1 && ids[1] <= nB
                EB[ids[1]] = -lo
            elseif gid == 17 && length(ids) == 1 && ids[1] <= nB
                OB[ids[1]] = hi
            elseif gid == 18 && length(ids) == 3 && ids[1] <= nB
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 10 && (room[ids[1]] = va[idxs[j]])
                end
            elseif gid == 19 && length(ids) == 1 && ids[1] <= nR
                ER[ids[1]] = -lo
            elseif gid == 20 && length(ids) == 1 && ids[1] <= nR
                OR[ids[1]] = hi
            elseif gid == 21 && length(ids) == 1 && ids[1] <= nQ
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (Lp[ids[1]] = -cfs[j])
                end
            elseif gid == 22 && length(ids) == 1
                EPa[1] = -lo
            elseif gid == 23 && length(ids) == 0
                OPa[1] = hi
            elseif gid == 11 && length(ids) == 1 && ids[1] <= nQ
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (Sold[ids[1]] = cfs[j])
                end
            elseif gid == 12 && length(ids) == 2 && ids[2] <= nQ
                surg[ids[2]] = ids[1]
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (Tpre[ids[2]] = hi - cfs[j])
                end
            elseif gid == 13 && length(ids) == 2 && ids[2] <= nQ
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (TpTO[ids[2]] = -cfs[j])
                end
            elseif gid == 14 && length(ids) == 1
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (W[va[idxs[j]]] = cfs[j])
                end
            end
        end
    end
    PB = [Int[] for _ in 1:nQ]
    Qbs = [Int[] for _ in 1:nB]
    for q in 1:nQ, b in 1:nB
        if perm[q, b]
            push!(PB[q], b); push!(Qbs[b], q)
        end
    end
    EP = EPa[1]; OP = OPa[1]
    sUB = fill(-Inf, max(nQ, 1), max(nB, 1))
    for q in 1:nQ
        gub = EP + OP - Lp[q]
        for b in PB[q]
            gub = min(gub, EB[b] + OB[b])
            room[b] > 0 && (gub = min(gub, ER[room[b]] + OR[room[b]]))
        end
        for b in PB[q]
            u = min(gub, EB[b] - D[q], EB[b] + OB[b] - D[q])
            room[b] > 0 && (u = min(u, ER[room[b]] + OR[room[b]] - D[q]))
            sUB[q, b] = u
        end
    end
    SP = [Int[] for _ in 1:nS]
    for q in 1:nQ
        (surg[q] >= 1 && surg[q] <= nS) && push!(SP[surg[q]], q)
    end
    benefit = zeros(nQ)
    for q in 1:nQ
        if !isempty(PB[q]) && xv[q, PB[q][1], 1] > 0
            benefit[q] = -ocoef[xv[q, PB[q][1], 1]]
        end
    end
    cands_all = Int[q for q in 1:nQ if !isempty(PB[q])]
    function putv!(vals, wv::Bool, i::Int, x::Float64)
        i == 0 && return 0.0
        wv && (vals[i] = x)
        return ocoef[i] * x
    end
    function timing(seq::Vector{Vector{Int}})
        local s = zeros(nQ)
        local blk = zeros(Int, nQ)
        local pos = zeros(Int, nQ)
        local ptr = ones(Int, nB)
        local rdy = copy(SB)
        local wst = [Float64[] for _ in 1:max(nS, 1)]
        local wen = [Float64[] for _ in 1:max(nS, 1)]
        local wbk = [Int[] for _ in 1:max(nS, 1)]
        local rem = 0
        for b in 1:nB
            rem += length(seq[b])
        end
        while rem > 0
            local bb = 0
            local bestr = Inf
            for b in 1:nB
                if ptr[b] <= length(seq[b]) && rdy[b] < bestr
                    bestr = rdy[b]; bb = b
                end
            end
            local q = seq[bb][ptr[bb]]
            local t = rdy[bb]
            local sg = surg[q]
            if sg >= 1 && sg <= nS
                local changed = true
                while changed
                    changed = false
                    for j in eachindex(wst[sg])
                        wbk[sg][j] == bb && continue
                        if t + Tpre[q] < wen[sg][j] - 1e-9 && t + Tpre[q] + W[q] > wst[sg][j] + 1e-9
                            t = wen[sg][j] - Tpre[q]; changed = true
                        end
                    end
                end
                push!(wst[sg], t + Tpre[q]); push!(wen[sg], t + Tpre[q] + W[q]); push!(wbk[sg], bb)
            end
            if t > sUB[q, bb] + 1e-9
                return false, s, blk, pos
            end
            s[q] = t; blk[q] = bb; pos[q] = ptr[bb]
            rdy[bb] = t + D[q]; ptr[bb] += 1; rem -= 1
        end
        return true, s, blk, pos
    end
    function calcobj(s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int}, wv::Bool)
        local vals = wv ? zeros(nv) : Float64[]
        local tot = oconst
        local feas = true
        local cpm = 0.0
        for q in 1:nQ
            local b = blk[q]
            b > 0 || continue
            tot += putv!(vals, wv, xv[q, b, pos[q]], 1.0)
            tot += putv!(vals, wv, sv[q], s[q])
            gv[q] > 0 && (tot += putv!(vals, wv, gv[q], max(0.0, s[q] - Sold[q])))
            local cp = s[q] + Lp[q]
            tot += putv!(vals, wv, cPv[q], cp)
            cpm = max(cpm, cp)
        end
        local opv = max(0.0, cpm - EP)
        opv > OP + 1e-7 && (feas = false)
        tot += putv!(vals, wv, oPv[1], opv)
        for sg in 1:nS
            local has = false
            local smin = Inf
            local emax = 0.0
            local busy = 0.0
            for p in SP[sg]
                if blk[p] > 0
                    has = true
                    smin = min(smin, s[p] + Tpre[p])
                    emax = max(emax, s[p] + TpTO[p])
                    busy += W[p]
                end
            end
            if has
                local sm0 = max(0.0, smin)
                tot += putv!(vals, wv, sSv[sg], sm0)
                tot += putv!(vals, wv, eSv[sg], emax)
                tot += putv!(vals, wv, iv[sg], max(0.0, emax - sm0 - busy))
            end
        end
        local cbr = zeros(nB)
        for b in 1:nB
            local mx = 0.0
            for q in Qbs[b]
                blk[q] > 0 || continue
                local vq = blk[q] == b ? s[q] + D[q] : s[q]
                vq > mx && (mx = vq)
            end
            cbr[b] = mx
            tot += putv!(vals, wv, cBv[b], mx)
            local ob = max(0.0, mx - EB[b])
            ob > OB[b] + 1e-7 && (feas = false)
            tot += putv!(vals, wv, oBv[b], ob)
        end
        for r in 1:nR
            local mx = 0.0
            for b in 1:nB
                (room[b] == r && cbr[b] > mx) && (mx = cbr[b])
            end
            tot += putv!(vals, wv, cRv[r], mx)
            local orv = max(0.0, mx - ER[r])
            orv > OR[r] + 1e-7 && (feas = false)
            tot += putv!(vals, wv, oRv[r], orv)
        end
        if wv
            for (p, pp, zi) in zlist
                if p <= nQ && pp <= nQ && blk[p] > 0 && blk[pp] > 0 && blk[p] != blk[pp]
                    vals[zi] = (s[pp] + Tpre[pp] >= s[p] + Tpre[p] + W[p] - 1e-7) ? 1.0 : 0.0
                end
            end
        end
        return feas, tot, vals
    end
    function evalfast(seq::Vector{Vector{Int}})
        local ok, s, blk, pos = timing(seq)
        ok || return false, Inf
        local f, o, vd = calcobj(s, blk, pos, false)
        return f, (f ? o : Inf)
    end
    function evalfull(seq::Vector{Vector{Int}})
        local ok, s, blk, pos = timing(seq)
        ok || return false, Inf, s, blk, pos
        local feas, obj, vdum = calcobj(s, blk, pos, false)
        feas || return false, Inf, s, blk, pos
        for sg in 1:nS
            local fp = 0
            local fst = Inf
            local cntp = 0
            for p in SP[sg]
                if blk[p] > 0
                    cntp += 1
                    if s[p] + Tpre[p] < fst
                        fst = s[p] + Tpre[p]; fp = p
                    end
                end
            end
            (cntp >= 2 && fp > 0) || continue
            local bf = blk[fp]
            local ub = sUB[fp, bf]
            if pos[fp] < length(seq[bf])
                ub = min(ub, s[seq[bf][pos[fp] + 1]] - D[fp])
            end
            for p in SP[sg]
                if p != fp && blk[p] > 0 && blk[p] != bf
                    ub = min(ub, s[p] + Tpre[p] - Tpre[fp] - W[fp])
                end
            end
            local s0 = s[fp]
            ub > s0 + 1e-6 || continue
            local cands = Float64[ub]
            (Sold[fp] > s0 + 1e-6 && Sold[fp] < ub - 1e-6) && push!(cands, Sold[fp])
            local bestv = obj
            local bestt = s0
            for tc in cands
                s[fp] = tc
                local f2, o2, vd2 = calcobj(s, blk, pos, false)
                if f2 && o2 < bestv - 1e-9
                    bestv = o2; bestt = tc
                end
            end
            s[fp] = bestt
            obj = bestv
        end
        return true, obj, s, blk, pos
    end
    function fullcheck(vals::Vector{Float64})
        for i in 1:nv
            local xx = vals[i]
            (isfinite(xx) && xx >= lbv[i] - 1e-9 && xx <= ubv[i] + 1e-9) || return false
            (isint[i] && abs(xx - round(xx)) > 1e-9) && return false
        end
        for r in eachindex(rI)
            local acc = 0.0
            local ii = rI[r]
            local cc = rC[r]
            for j in eachindex(ii)
                acc += cc[j] * vals[ii[j]]
            end
            (acc < rLo[r] - 1e-6 || acc > rHi[r] + 1e-6) && return false
        end
        return true
    end
    function mkresult(vals::Vector{Float64}, diag::Dict{String,Any})
        local d = Dict{String,Float64}()
        for i in 1:nv
            d[vname[i]] = vals[i]
        end
        for nm in lr.original.variable_names
            haskey(d, nm) || (d[nm] = 0.0)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => d, "diagnostics" => diag)
    end
    function ordered(cl::Vector{Int}, rule::Int)
        if rule == 1
            return sort(cl, by = q -> (-benefit[q] / max(D[q], 1e-6), q))
        elseif rule == 2
            return sort(cl, by = q -> (Sold[q], -benefit[q], q))
        elseif rule == 3
            return sort(cl, by = q -> (-D[q], q))
        else
            return sort(cl, by = q -> (surg[q], Sold[q], q))
        end
    end
    function bestinsert!(seq::Vector{Vector{Int}}, q::Int, curobj::Float64)
        local bo = curobj
        local bk = 0
        local bj = 0
        for b in PB[q]
            length(seq[b]) < nK || continue
            D[q] <= EB[b] - SB[b] + 1e-9 || continue
            for j in 1:(length(seq[b]) + 1)
                insert!(seq[b], j, q)
                local f, o = evalfast(seq)
                deleteat!(seq[b], j)
                if f && o < bo - 1e-9
                    bo = o; bk = b; bj = j
                end
            end
        end
        bk > 0 && insert!(seq[bk], bj, q)
        return bk > 0, bo
    end
    function appendinsert!(seq::Vector{Vector{Int}}, q::Int, curobj::Float64, mode::Int)
        local bk = 0
        local bcrit = Inf
        local bobj = curobj
        for b in PB[q]
            length(seq[b]) < nK || continue
            D[q] <= EB[b] - SB[b] + 1e-9 || continue
            push!(seq[b], q)
            local ok, s, blk, pos = timing(seq)
            local f = false
            local o = Inf
            if ok
                local f2, o2, vv = calcobj(s, blk, pos, false)
                f = f2; o = o2
            end
            pop!(seq[b])
            if f && o < curobj - 1e-9
                local crit = mode == 2 ? (EB[b] - s[q] - D[q]) : s[q]
                if crit < bcrit - 1e-9 || (abs(crit - bcrit) <= 1e-9 && o < bobj)
                    bcrit = crit; bk = b; bobj = o
                end
            end
        end
        bk > 0 && push!(seq[bk], q)
        return bk > 0, (bk > 0 ? bobj : curobj)
    end
    if nQ == 0 || nB == 0 || nK == 0
        return mkresult(zeros(nv), Dict{String,Any}("note" => "decode_failed"))
    end
    rec_list = Tuple{Float64,Int,Vector{Vector{Int}}}[]
    let es = [Int[] for _ in 1:nB]
        okE, objE, sE, bE, pE = evalfull(es)
        okE && push!(rec_list, (objE, 0, es))
    end
    for rule in 1:4, mode in 1:3
        time() - t0 > 0.3 * budget && break
        rseq = [Int[] for _ in 1:nB]
        okf, cobj = evalfast(rseq)
        okf || continue
        for q in ordered(cands_all, rule)
            if mode == 1
                insd, cobj = bestinsert!(rseq, q, cobj)
            else
                insd, cobj = appendinsert!(rseq, q, cobj, mode)
            end
        end
        okr, objr, sr, br_, pr_ = evalfull(rseq)
        okr && push!(rec_list, (objr, rule * 10 + mode, rseq))
    end
    sort!(rec_list, by = tt -> (tt[1], tt[2]))
    for (objc, tag, sq) in rec_list
        okc, objc2, sc, bc, pc = evalfull(sq)
        okc || continue
        fv, ov, vals = calcobj(sc, bc, pc, true)
        if fv && fullcheck(vals)
            nsch = 0
            for b in 1:nB
                nsch += length(sq[b])
            end
            return mkresult(vals, Dict{String,Any}("obj" => sgn * objc2, "rule" => tag, "n_scheduled" => nsch, "n_candidates" => length(rec_list)))
        end
    end
    return mkresult(zeros(nv), Dict{String,Any}("note" => "fallback_zero"))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    fallback_res = Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution), "diagnostics" => Dict{String,Any}("improved" => false))
    model = lr.original.model
    sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    allv = all_variables(model)
    nv = length(allv)
    vidx = Dict{VariableRef,Int}()
    vname = Vector{String}(undef, nv)
    for i in 1:nv
        vidx[allv[i]] = i
        vname[i] = name(allv[i])
    end
    function splitints(parts)
        local out = Int[]
        for pt in parts
            local v = tryparse(Int, pt)
            v === nothing && return nothing
            push!(out, v)
        end
        return out
    end
    vkind = zeros(Int, nv)
    va = zeros(Int, nv)
    vbb = zeros(Int, nv)
    vcc = zeros(Int, nv)
    kmap = Dict("s" => 3, "g" => 4, "sS" => 5, "eS" => 6, "i" => 7, "cB" => 8, "oB" => 9, "cR" => 10, "oR" => 11, "cPACU" => 12)
    cnt = zeros(Int, 5)
    for i in 1:nv
        nm = vname[i]
        if startswith(nm, "x_")
            ids = splitints(split(nm[3:end], '_'))
            if ids !== nothing && length(ids) == 3 && minimum(ids) >= 1
                vkind[i] = 1; va[i] = ids[1]; vbb[i] = ids[2]; vcc[i] = ids[3]
                cnt[1] = max(cnt[1], ids[1]); cnt[2] = max(cnt[2], ids[2]); cnt[3] = max(cnt[3], ids[3])
            end
        elseif startswith(nm, "z_")
            ids = splitints(split(nm[3:end], '_'))
            if ids !== nothing && length(ids) == 2
                vkind[i] = 2; va[i] = ids[1]; vbb[i] = ids[2]
            end
        elseif nm == "oPACU"
            vkind[i] = 13
        else
            br = findfirst(isequal('['), nm)
            if br !== nothing && br > 1 && endswith(nm, "]")
                kd = get(kmap, nm[1:br-1], 0)
                id = tryparse(Int, nm[br+1:end-1])
                if kd > 0 && id !== nothing && id >= 1
                    vkind[i] = kd; va[i] = id
                    kd == 3 && (cnt[1] = max(cnt[1], id))
                    kd == 8 && (cnt[2] = max(cnt[2], id))
                    (kd == 5 || kd == 6 || kd == 7) && (cnt[4] = max(cnt[4], id))
                    (kd == 10 || kd == 11) && (cnt[5] = max(cnt[5], id))
                end
            end
        end
    end
    nQ = cnt[1]; nB = cnt[2]; nK = cnt[3]; nS = cnt[4]; nR = cnt[5]
    xv = zeros(Int, max(nQ, 1), max(nB, 1), max(nK, 1))
    sv = zeros(Int, nQ); gv = zeros(Int, nQ); cPv = zeros(Int, nQ)
    sSv = zeros(Int, nS); eSv = zeros(Int, nS); iv = zeros(Int, nS)
    cBv = zeros(Int, nB); oBv = zeros(Int, nB); cRv = zeros(Int, nR); oRv = zeros(Int, nR)
    oPv = zeros(Int, 1)
    zlist = Tuple{Int,Int,Int}[]
    for i in 1:nv
        kd = vkind[i]; a = va[i]
        if kd == 1
            xv[a, vbb[i], vcc[i]] = i
        elseif kd == 2
            push!(zlist, (a, vbb[i], i))
        elseif kd == 3 && a <= nQ
            sv[a] = i
        elseif kd == 4 && a <= nQ
            gv[a] = i
        elseif kd == 5 && a <= nS
            sSv[a] = i
        elseif kd == 6 && a <= nS
            eSv[a] = i
        elseif kd == 7 && a <= nS
            iv[a] = i
        elseif kd == 8 && a <= nB
            cBv[a] = i
        elseif kd == 9 && a <= nB
            oBv[a] = i
        elseif kd == 10 && a <= nR
            cRv[a] = i
        elseif kd == 11 && a <= nR
            oRv[a] = i
        elseif kd == 12 && a <= nQ
            cPv[a] = i
        elseif kd == 13
            oPv[1] = i
        end
    end
    lbv = zeros(nv); ubv = zeros(nv); isint = falses(nv)
    for i in 1:nv
        v = allv[i]
        if is_binary(v)
            lbv[i] = 0.0; ubv[i] = 1.0; isint[i] = true
        else
            lbv[i] = has_lower_bound(v) ? lower_bound(v) : -Inf
            ubv[i] = has_upper_bound(v) ? upper_bound(v) : Inf
            isint[i] = is_integer(v)
        end
    end
    ocoef = zeros(nv)
    objf = objective_function(model)
    for (v, cf) in objf.terms
        ocoef[vidx[v]] += sgn * cf
    end
    oconst = sgn * objf.constant
    rI = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rLo = Float64[]; rHi = Float64[]
    perm = falses(max(nQ, 1), max(nB, 1))
    SB = zeros(nB); EB = fill(1e9, nB); OB = fill(1e9, nB); D = zeros(nQ); room = zeros(Int, nB)
    ER = fill(1e9, nR); OR = fill(1e9, nR); Lp = zeros(nQ); EPa = [1e9]; OPa = [1e9]
    Sold = zeros(nQ); Tpre = zeros(nQ); TpTO = zeros(nQ); W = zeros(nQ); surg = zeros(Int, nQ)
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for c in all_constraints(model, F, S)
            cobj_ = constraint_object(c)
            fn_ = cobj_.func; st_ = cobj_.set
            lo = -Inf; hi = Inf
            if st_ isa MOI.LessThan
                hi = st_.upper - fn_.constant
            elseif st_ isa MOI.GreaterThan
                lo = st_.lower - fn_.constant
            elseif st_ isa MOI.EqualTo
                lo = st_.value - fn_.constant; hi = lo
            elseif st_ isa MOI.Interval
                lo = st_.lower - fn_.constant; hi = st_.upper - fn_.constant
            else
                continue
            end
            idxs = Int[]; cfs = Float64[]
            for (v, cf) in fn_.terms
                push!(idxs, vidx[v]); push!(cfs, cf)
            end
            push!(rI, idxs); push!(rC, cfs); push!(rLo, lo); push!(rHi, hi)
            cn = name(c)
            (length(cn) >= 2 && cn[1] == 'c') || continue
            parts = split(cn[2:end], '_')
            gid = tryparse(Int, parts[1])
            gid === nothing && continue
            ids = splitints(parts[2:end])
            ids === nothing && continue
            if gid == 6 && length(ids) == 2
                if ids[2] <= nQ && ids[1] <= nB
                    perm[ids[2], ids[1]] = true
                    for j in eachindex(idxs)
                        vkind[idxs[j]] == 1 && (SB[ids[1]] = max(SB[ids[1]], -cfs[j]))
                    end
                end
            elseif gid == 15 && length(ids) == 3
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (D[va[idxs[j]]] = -cfs[j])
                end
            elseif gid == 16 && length(ids) == 1 && ids[1] <= nB
                EB[ids[1]] = -lo
            elseif gid == 17 && length(ids) == 1 && ids[1] <= nB
                OB[ids[1]] = hi
            elseif gid == 18 && length(ids) == 3 && ids[1] <= nB
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 10 && (room[ids[1]] = va[idxs[j]])
                end
            elseif gid == 19 && length(ids) == 1 && ids[1] <= nR
                ER[ids[1]] = -lo
            elseif gid == 20 && length(ids) == 1 && ids[1] <= nR
                OR[ids[1]] = hi
            elseif gid == 21 && length(ids) == 1 && ids[1] <= nQ
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (Lp[ids[1]] = -cfs[j])
                end
            elseif gid == 22 && length(ids) == 1
                EPa[1] = -lo
            elseif gid == 23 && length(ids) == 0
                OPa[1] = hi
            elseif gid == 11 && length(ids) == 1 && ids[1] <= nQ
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (Sold[ids[1]] = cfs[j])
                end
            elseif gid == 12 && length(ids) == 2 && ids[2] <= nQ
                surg[ids[2]] = ids[1]
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (Tpre[ids[2]] = hi - cfs[j])
                end
            elseif gid == 13 && length(ids) == 2 && ids[2] <= nQ
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (TpTO[ids[2]] = -cfs[j])
                end
            elseif gid == 14 && length(ids) == 1
                for j in eachindex(idxs)
                    vkind[idxs[j]] == 1 && (W[va[idxs[j]]] = cfs[j])
                end
            end
        end
    end
    PB = [Int[] for _ in 1:nQ]
    Qbs = [Int[] for _ in 1:nB]
    for q in 1:nQ, b in 1:nB
        if perm[q, b]
            push!(PB[q], b); push!(Qbs[b], q)
        end
    end
    EP = EPa[1]; OP = OPa[1]
    sUB = fill(-Inf, max(nQ, 1), max(nB, 1))
    for q in 1:nQ
        gub = EP + OP - Lp[q]
        for b in PB[q]
            gub = min(gub, EB[b] + OB[b])
            room[b] > 0 && (gub = min(gub, ER[room[b]] + OR[room[b]]))
        end
        for b in PB[q]
            u = min(gub, EB[b] - D[q], EB[b] + OB[b] - D[q])
            room[b] > 0 && (u = min(u, ER[room[b]] + OR[room[b]] - D[q]))
            sUB[q, b] = u
        end
    end
    SP = [Int[] for _ in 1:nS]
    for q in 1:nQ
        (surg[q] >= 1 && surg[q] <= nS) && push!(SP[surg[q]], q)
    end
    benefit = zeros(nQ)
    for q in 1:nQ
        if !isempty(PB[q]) && xv[q, PB[q][1], 1] > 0
            benefit[q] = -ocoef[xv[q, PB[q][1], 1]]
        end
    end
    cands_all = Int[q for q in 1:nQ if !isempty(PB[q])]
    function putv!(vals, wv::Bool, i::Int, x::Float64)
        i == 0 && return 0.0
        wv && (vals[i] = x)
        return ocoef[i] * x
    end
    function calcobj(s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int}, wv::Bool)
        local vals = wv ? zeros(nv) : Float64[]
        local tot = oconst
        local feas = true
        local cpm = 0.0
        for q in 1:nQ
            local b = blk[q]
            b > 0 || continue
            tot += putv!(vals, wv, xv[q, b, pos[q]], 1.0)
            tot += putv!(vals, wv, sv[q], s[q])
            gv[q] > 0 && (tot += putv!(vals, wv, gv[q], max(0.0, s[q] - Sold[q])))
            local cp = s[q] + Lp[q]
            tot += putv!(vals, wv, cPv[q], cp)
            cpm = max(cpm, cp)
        end
        local opv = max(0.0, cpm - EP)
        opv > OP + 1e-7 && (feas = false)
        tot += putv!(vals, wv, oPv[1], opv)
        for sg in 1:nS
            local has = false
            local smin = Inf
            local emax = 0.0
            local busy = 0.0
            for p in SP[sg]
                if blk[p] > 0
                    has = true
                    smin = min(smin, s[p] + Tpre[p])
                    emax = max(emax, s[p] + TpTO[p])
                    busy += W[p]
                end
            end
            if has
                local sm0 = max(0.0, smin)
                tot += putv!(vals, wv, sSv[sg], sm0)
                tot += putv!(vals, wv, eSv[sg], emax)
                tot += putv!(vals, wv, iv[sg], max(0.0, emax - sm0 - busy))
            end
        end
        local cbr = zeros(nB)
        for b in 1:nB
            local mx = 0.0
            for q in Qbs[b]
                blk[q] > 0 || continue
                local vq = blk[q] == b ? s[q] + D[q] : s[q]
                vq > mx && (mx = vq)
            end
            cbr[b] = mx
            tot += putv!(vals, wv, cBv[b], mx)
            local ob = max(0.0, mx - EB[b])
            ob > OB[b] + 1e-7 && (feas = false)
            tot += putv!(vals, wv, oBv[b], ob)
        end
        for r in 1:nR
            local mx = 0.0
            for b in 1:nB
                (room[b] == r && cbr[b] > mx) && (mx = cbr[b])
            end
            tot += putv!(vals, wv, cRv[r], mx)
            local orv = max(0.0, mx - ER[r])
            orv > OR[r] + 1e-7 && (feas = false)
            tot += putv!(vals, wv, oRv[r], orv)
        end
        if wv
            for (p, pp, zi) in zlist
                if p <= nQ && pp <= nQ && blk[p] > 0 && blk[pp] > 0 && blk[p] != blk[pp]
                    vals[zi] = (s[pp] + Tpre[pp] >= s[p] + Tpre[p] + W[p] - 1e-7) ? 1.0 : 0.0
                end
            end
        end
        return feas, tot, vals
    end
    function fullcheck(vals::Vector{Float64})
        for i in 1:nv
            local xx = vals[i]
            (isfinite(xx) && xx >= lbv[i] - 1e-9 && xx <= ubv[i] + 1e-9) || return false
            (isint[i] && abs(xx - round(xx)) > 1e-9) && return false
        end
        for r in eachindex(rI)
            local acc = 0.0
            local ii = rI[r]
            local cc = rC[r]
            for j in eachindex(ii)
                acc += cc[j] * vals[ii[j]]
            end
            (acc < rLo[r] - 1e-6 || acc > rHi[r] + 1e-6) && return false
        end
        return true
    end
    function mkresult(vals::Vector{Float64}, diag::Dict{String,Any})
        local d = Dict{String,Float64}()
        for i in 1:nv
            d[vname[i]] = vals[i]
        end
        for nm in lr.original.variable_names
            haskey(d, nm) || (d[nm] = 0.0)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => d, "diagnostics" => diag)
    end
    function ordered(cl::Vector{Int}, rule::Int)
        if rule == 1
            return sort(cl, by = q -> (-benefit[q] / max(D[q], 1e-6), q))
        elseif rule == 2
            return sort(cl, by = q -> (Sold[q], -benefit[q], q))
        elseif rule == 3
            return sort(cl, by = q -> (-D[q], q))
        else
            return sort(cl, by = q -> (surg[q], Sold[q], q))
        end
    end
    rng = UInt64[0x2545F4914F6CDD1D]
    function rnd(n::Int)
        local x = rng[1]
        x = xor(x, x << 13)
        x = xor(x, x >> 7)
        x = xor(x, x << 17)
        rng[1] = x
        return Int(x % UInt64(max(n, 1))) + 1
    end
    function shuf(v::Vector{Int})
        local w = copy(v)
        for i in length(w):-1:2
            local j = rnd(i)
            local tmp = w[i]
            w[i] = w[j]
            w[j] = tmp
        end
        return w
    end
    RSTEPS = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0)
    Z0 = zeros(nQ)
    function timing(seq::Vector{Vector{Int}}, rel::Vector{Float64})
        local s = zeros(nQ)
        local blk = zeros(Int, nQ)
        local pos = zeros(Int, nQ)
        local ptr = ones(Int, nB)
        local rdy = copy(SB)
        local wst = [Float64[] for _ in 1:max(nS, 1)]
        local wen = [Float64[] for _ in 1:max(nS, 1)]
        local wbk = [Int[] for _ in 1:max(nS, 1)]
        local nrem = 0
        for b in 1:nB
            nrem += length(seq[b])
        end
        while nrem > 0
            local bb = 0
            local bestr = Inf
            for b in 1:nB
                if ptr[b] <= length(seq[b])
                    local e = max(rdy[b], rel[seq[b][ptr[b]]])
                    if e < bestr
                        bestr = e; bb = b
                    end
                end
            end
            local q = seq[bb][ptr[bb]]
            local t = bestr
            local sg = surg[q]
            if sg >= 1 && sg <= nS
                local changed = true
                while changed
                    changed = false
                    for j in eachindex(wst[sg])
                        wbk[sg][j] == bb && continue
                        if t + Tpre[q] < wen[sg][j] - 1e-9 && t + Tpre[q] + W[q] > wst[sg][j] + 1e-9
                            t = wen[sg][j] - Tpre[q]; changed = true
                        end
                    end
                end
                push!(wst[sg], t + Tpre[q]); push!(wen[sg], t + Tpre[q] + W[q]); push!(wbk[sg], bb)
            end
            if t > sUB[q, bb] + 1e-9
                return false, s, blk, pos
            end
            s[q] = t; blk[q] = bb; pos[q] = ptr[bb]
            rdy[bb] = t + D[q]; ptr[bb] += 1; nrem -= 1
        end
        return true, s, blk, pos
    end
    function shift!(seq::Vector{Vector{Int}}, s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int}, obj0::Float64, lvl::Int)
        local obj = obj0
        if lvl == 1
            for sg in 1:nS
                local fp = 0
                local fst = Inf
                local cntp = 0
                for p in SP[sg]
                    if blk[p] > 0
                        cntp += 1
                        if s[p] + Tpre[p] < fst
                            fst = s[p] + Tpre[p]; fp = p
                        end
                    end
                end
                (cntp >= 2 && fp > 0) || continue
                local bf = blk[fp]
                local ub = sUB[fp, bf]
                if pos[fp] < length(seq[bf])
                    ub = min(ub, s[seq[bf][pos[fp] + 1]] - D[fp])
                end
                for p in SP[sg]
                    if p != fp && blk[p] > 0 && blk[p] != bf
                        ub = min(ub, s[p] + Tpre[p] - Tpre[fp] - W[fp])
                    end
                end
                local s0 = s[fp]
                ub > s0 + 1e-6 || continue
                local cands = Float64[ub]
                (Sold[fp] > s0 + 1e-6 && Sold[fp] < ub - 1e-6) && push!(cands, Sold[fp])
                local bestv = obj
                local bestt = s0
                for tc in cands
                    s[fp] = tc
                    local f2, o2, vd2 = calcobj(s, blk, pos, false)
                    if f2 && o2 < bestv - 1e-9
                        bestv = o2; bestt = tc
                    end
                end
                s[fp] = bestt
                obj = bestv
            end
            return obj
        end
        local order = Int[q for q in 1:nQ if blk[q] > 0 && surg[q] >= 1 && surg[q] <= nS]
        sort!(order, by = q -> (-s[q], q))
        for pass in 1:3
            local anyc = false
            for q in order
                local b = blk[q]
                local sg = surg[q]
                local s0 = s[q]
                local ub = sUB[q, b]
                if pos[q] < length(seq[b])
                    ub = min(ub, s[seq[b][pos[q] + 1]] - D[q])
                end
                local qs = s0 + Tpre[q]
                for p in SP[sg]
                    (p != q && blk[p] > 0 && blk[p] != b) || continue
                    if s[p] + Tpre[p] >= qs - 1e-9
                        ub = min(ub, s[p] + Tpre[p] - Tpre[q] - W[q])
                    end
                end
                ub > s0 + 1e-6 || continue
                local cands = Float64[ub]
                (Sold[q] > s0 + 1e-6 && Sold[q] < ub - 1e-6) && push!(cands, Sold[q])
                for p in SP[sg]
                    (p != q && blk[p] > 0) || continue
                    local tt = s[p] + Tpre[p] - Tpre[q] - W[q]
                    (tt > s0 + 1e-6 && tt < ub - 1e-6) && push!(cands, tt)
                end
                local bestv = obj
                local bestt = s0
                for tc in cands
                    s[q] = tc
                    local f2, o2, vd2 = calcobj(s, blk, pos, false)
                    if f2 && o2 < bestv - 1e-9
                        bestv = o2; bestt = tc
                    end
                end
                s[q] = bestt
                if bestt != s0
                    obj = bestv; anyc = true
                end
            end
            anyc || break
        end
        return obj
    end
    function evalr(seq::Vector{Vector{Int}}, rel::Vector{Float64}, lvl::Int)
        local ok, s, blk, pos = timing(seq, rel)
        ok || return false, Inf, s, blk, pos
        local f, o, vd = calcobj(s, blk, pos, false)
        f || return false, Inf, s, blk, pos
        if lvl > 0
            o = shift!(seq, s, blk, pos, o, lvl)
        end
        return true, o, s, blk, pos
    end
    function evalseq(seq::Vector{Vector{Int}}, lvl::Int)
        return evalr(seq, Z0, lvl)
    end
    function evo(seq::Vector{Vector{Int}}, lvl::Int)
        local r = evalseq(seq, lvl)
        return r[2]
    end
    function bestins!(seq::Vector{Vector{Int}}, q::Int, curobj::Float64, lvl::Int)
        local bo = curobj
        local bk = 0
        local bj = 0
        for b in PB[q]
            length(seq[b]) < nK || continue
            D[q] <= EB[b] - SB[b] + 1e-9 || continue
            for j in 1:(length(seq[b]) + 1)
                insert!(seq[b], j, q)
                local o = evo(seq, lvl)
                deleteat!(seq[b], j)
                if o < bo - 1e-9
                    bo = o; bk = b; bj = j
                end
            end
        end
        bk > 0 && insert!(seq[bk], bj, q)
        return bo
    end
    function lsearch!(seq::Vector{Vector{Int}}, obj0::Float64, lvl::Int, tl::Float64)
        local obj = obj0
        local inq = falses(nQ)
        local improved = true
        while improved && time() - t0 < tl
            improved = false
            fill!(inq, false)
            for b in 1:nB, q in seq[b]
                inq[q] = true
            end
            for q in cands_all
                inq[q] && continue
                time() - t0 < tl || return obj
                local o = bestins!(seq, q, obj, lvl)
                if o < obj - 1e-9
                    obj = o; inq[q] = true; improved = true
                end
            end
            for q in cands_all
                inq[q] || continue
                time() - t0 < tl || return obj
                local b0 = 0
                local j0 = 0
                for b in 1:nB
                    local jj = findfirst(isequal(q), seq[b])
                    if jj !== nothing
                        b0 = b; j0 = jj
                        break
                    end
                end
                b0 == 0 && continue
                deleteat!(seq[b0], j0)
                local bo = obj
                local bk = -1
                local bj = 0
                local orem = evo(seq, lvl)
                if orem < bo - 1e-9
                    bo = orem; bk = 0
                end
                for b in PB[q]
                    length(seq[b]) < nK || continue
                    D[q] <= EB[b] - SB[b] + 1e-9 || continue
                    for j in 1:(length(seq[b]) + 1)
                        (b == b0 && j == j0) && continue
                        insert!(seq[b], j, q)
                        local o = evo(seq, lvl)
                        deleteat!(seq[b], j)
                        if o < bo - 1e-9
                            bo = o; bk = b; bj = j
                        end
                    end
                end
                if bk < 0
                    insert!(seq[b0], j0, q)
                else
                    if bk > 0
                        insert!(seq[bk], bj, q)
                    else
                        inq[q] = false
                    end
                    obj = bo; improved = true
                end
            end
            local locs = Tuple{Int,Int}[]
            for b in 1:nB, j in 1:length(seq[b])
                push!(locs, (b, j))
            end
            local nl = length(locs)
            for i1 in 1:nl
                time() - t0 < tl || return obj
                local b1 = locs[i1][1]
                local j1 = locs[i1][2]
                for i2 in (i1 + 1):nl
                    local b2 = locs[i2][1]
                    local j2 = locs[i2][2]
                    local q1 = seq[b1][j1]
                    local q2 = seq[b2][j2]
                    if b1 != b2
                        (perm[q1, b2] && perm[q2, b1]) || continue
                    end
                    seq[b1][j1] = q2; seq[b2][j2] = q1
                    local o = evo(seq, lvl)
                    if o < obj - 1e-9
                        obj = o; improved = true
                    else
                        seq[b1][j1] = q1; seq[b2][j2] = q2
                    end
                end
            end
            for (b, j) in locs
                time() - t0 < tl || return obj
                local qo = seq[b][j]
                local bo = obj
                local bu = 0
                for u in Qbs[b]
                    inq[u] && continue
                    seq[b][j] = u
                    local o = evo(seq, lvl)
                    if o < bo - 1e-9
                        bo = o; bu = u
                    end
                end
                if bu > 0
                    seq[b][j] = bu; inq[bu] = true; inq[qo] = false; obj = bo; improved = true
                else
                    seq[b][j] = qo
                end
            end
        end
        return obj
    end
    function relopt!(seq::Vector{Vector{Int}}, rel::Vector{Float64}, tl::Float64, maxpass::Int)
        local r = evalr(seq, rel, 0)
        r[1] || return Inf
        local obj = r[2]
        local s = r[3]
        local blk = r[4]
        local pos = r[5]
        local cands = Float64[]
        for pass in 1:maxpass
            local anyc = false
            local order = Int[q for q in 1:nQ if blk[q] > 0]
            sort!(order, by = q -> (s[q], q))
            for q in order
                time() - t0 < tl || return obj
                blk[q] > 0 || continue
                local sq = s[q]
                empty!(cands)
                for d in RSTEPS
                    push!(cands, sq + d)
                end
                (Sold[q] > sq + 1e-6) && push!(cands, Sold[q])
                local bq = blk[q]
                if pos[q] < length(seq[bq])
                    local vn = s[seq[bq][pos[q] + 1]] - D[q]
                    vn > sq + 1e-6 && push!(cands, vn)
                end
                local sg = surg[q]
                if sg >= 1 && sg <= nS
                    for p in SP[sg]
                        (p != q && blk[p] > 0) || continue
                        local v1 = s[p] + Tpre[p] - Tpre[q] - W[q]
                        v1 > sq + 1e-6 && push!(cands, v1)
                        local v2 = s[p] + Tpre[p] + W[p] - Tpre[q]
                        v2 > sq + 1e-6 && push!(cands, v2)
                    end
                end
                local old = rel[q]
                if old > 1e-9 && old >= sq - 1e-6
                    push!(cands, 0.0)
                    for d in RSTEPS
                        old - d > 1e-9 && push!(cands, old - d)
                    end
                end
                local bestv = obj
                local bestc = old
                for c in cands
                    abs(c - old) < 1e-9 && continue
                    rel[q] = c
                    local rr = evalr(seq, rel, 0)
                    if rr[1] && rr[2] < bestv - 1e-9
                        bestv = rr[2]; bestc = c
                    end
                end
                rel[q] = bestc
                if bestc != old
                    obj = bestv; anyc = true
                    local r2 = evalr(seq, rel, 0)
                    s = r2[3]; blk = r2[4]; pos = r2[5]
                end
            end
            anyc || break
        end
        return obj
    end
    (nQ == 0 || nB == 0 || nK == 0) && return fallback_res
    imp_init = [Int[] for _ in 1:nB]
    tmpl = [Tuple{Int,Int}[] for _ in 1:nB]
    for q in 1:nQ, b in 1:nB, k in 1:nK
        xi = xv[q, b, k]
        if xi > 0 && Float64(get(feasible_solution, vname[xi], 0.0)) > 0.5
            push!(tmpl[b], (k, q))
        end
    end
    for b in 1:nB
        sort!(tmpl[b])
        imp_init[b] = Int[pr[2] for pr in tmpl[b]]
    end
    given_obj = oconst
    for i in 1:nv
        given_obj += ocoef[i] * Float64(get(feasible_solution, vname[i], 0.0))
    end
    tlimit = budget - max(1.5, 0.1 * budget)
    tA = 0.45 * tlimit
    tB = 0.6 * tlimit
    cur_seq = imp_init
    r0 = evalseq(cur_seq, 1)
    if !r0[1]
        cur_seq = [Int[] for _ in 1:nB]
        r0 = evalseq(cur_seq, 1)
    end
    r0[1] || return fallback_res
    cur_obj = r0[2]
    bestO = Float64[given_obj]
    bestV = Any[nothing]
    bestS = Any[deepcopy(cur_seq)]
    bestR = Any[zeros(nQ)]
    function consider!(seq::Vector{Vector{Int}}, rel::Vector{Float64})
        local r = evalr(seq, rel, 2)
        r[1] || return false
        r[2] < bestO[1] - 1e-9 || return false
        local fv, ov, vv = calcobj(r[3], r[4], r[5], true)
        (fv && fullcheck(vv)) || return false
        bestO[1] = ov; bestV[1] = vv; bestS[1] = deepcopy(seq); bestR[1] = copy(rel)
        return true
    end
    KPOOL = 15
    poolO = Float64[]
    poolS = Vector{Vector{Vector{Int}}}()
    function poolpush!(o::Float64, seq::Vector{Vector{Int}})
        isfinite(o) || return nothing
        for i in eachindex(poolS)
            poolS[i] == seq && return nothing
        end
        if length(poolS) < KPOOL
            push!(poolO, o); push!(poolS, deepcopy(seq))
        else
            local wi = argmax(poolO)
            if o < poolO[wi]
                poolO[wi] = o; poolS[wi] = deepcopy(seq)
            end
        end
        return nothing
    end
    consider!(cur_seq, Z0)
    poolpush!(cur_obj, cur_seq)
    cur_obj = lsearch!(cur_seq, cur_obj, 1, tA)
    consider!(cur_seq, Z0)
    poolpush!(cur_obj, cur_seq)
    elite_seq = deepcopy(cur_seq)
    elite_obj = cur_obj
    T0 = 0.01 * max(1.0, abs(cur_obj))
    maxd = max(3, div(length(cands_all), 2))
    dsize = 2; noimp = 0; it = 0; nacc = 0
    while time() - t0 < tA
        it += 1
        op = rnd(5) - 1
        insc = falses(nQ)
        for b in 1:nB, q in cur_seq[b]
            insc[q] = true
        end
        sch = Int[q for q in 1:nQ if insc[q]]
        removed = Int[]
        if op == 0
            removed = copy(cur_seq[rnd(nB)])
        elseif op == 1 && nS > 0
            sgsel = rnd(nS)
            removed = Int[p for p in SP[sgsel] if insc[p]]
        elseif op == 2 && !isempty(sch)
            rr = evalseq(cur_seq, 1)
            cs = rr[3]
            sc = zeros(nQ)
            for q in sch
                vq = 0.0
                sv[q] > 0 && (vq += ocoef[sv[q]] * cs[q])
                gv[q] > 0 && (vq += ocoef[gv[q]] * max(0.0, cs[q] - Sold[q]))
                sc[q] = vq
            end
            for sg in 1:nS
                mem = Int[p for p in SP[sg] if insc[p]]
                length(mem) >= 2 || continue
                smn = minimum([cs[p] + Tpre[p] for p in mem])
                emx = maximum([cs[p] + TpTO[p] for p in mem])
                bsy = sum([W[p] for p in mem])
                share = iv[sg] > 0 ? ocoef[iv[sg]] * max(0.0, emx - smn - bsy) / length(mem) : 0.0
                for p in mem
                    sc[p] += share
                end
            end
            srt = sort(sch, by = q -> (-sc[q], q))
            off = rnd(min(3, length(srt))) - 1
            for j in 1:dsize
                jj = off + j
                jj <= length(srt) && push!(removed, srt[jj])
            end
        elseif op == 3 && !isempty(sch)
            rr3 = evalseq(cur_seq, 0)
            cs3 = rr3[3]
            srt3 = sort(sch, by = q -> (cs3[q], q))
            L = length(srt3)
            st = rnd(L)
            for j in 0:(min(dsize, L) - 1)
                push!(removed, srt3[((st - 1 + j) % L) + 1])
            end
        else
            if !isempty(sch)
                sh = shuf(sch)
                for j in 1:min(dsize, length(sh))
                    push!(removed, sh[j])
                end
            end
        end
        remset = falses(nQ)
        for q in removed
            remset[q] = true
        end
        new_seq = [Int[q for q in cur_seq[b] if !remset[q]] for b in 1:nB]
        co = evo(new_seq, 1)
        if !isfinite(co)
            noimp += 1
            continue
        end
        inn = falses(nQ)
        for b in 1:nB, q in new_seq[b]
            inn[q] = true
        end
        cl = Int[q for q in cands_all if !inn[q]]
        rule = rnd(6)
        ordl = rule <= 4 ? ordered(cl, rule) : shuf(cl)
        for q in ordl
            time() - t0 < tA || break
            co = bestins!(new_seq, q, co, 1)
        end
        co = lsearch!(new_seq, co, 1, tA)
        poolpush!(co, new_seq)
        impb = consider!(new_seq, Z0)
        if co < elite_obj - 1e-9
            elite_obj = co
            elite_seq = deepcopy(new_seq)
            impb = true
        end
        frac = (time() - t0) / max(tA, 1e-6)
        thr = T0 * max(0.0, 1.0 - frac)
        if co <= cur_obj + thr
            cur_seq = new_seq; cur_obj = co; nacc += 1
        end
        if impb
            noimp = 0; dsize = 2
        else
            noimp += 1
            if noimp % 6 == 0
                dsize += 1
                if dsize > maxd
                    dsize = 2
                    cur_seq = deepcopy(elite_seq); cur_obj = elite_obj
                end
            end
        end
    end
    poolpush!(elite_obj, elite_seq)
    let bs0 = bestS[1]::Vector{Vector{Int}}
        poolpush!(evo(bs0, 1), bs0)
    end
    relpool = Tuple{Float64,Vector{Vector{Int}},Vector{Float64}}[]
    ordp = sortperm(poolO)
    for i in ordp
        time() - t0 < tB || break
        sqp = deepcopy(poolS[i])
        rlp = zeros(nQ)
        op_ = relopt!(sqp, rlp, tB, 10)
        isfinite(op_) || continue
        consider!(sqp, rlp)
        push!(relpool, (op_, sqp, rlp))
    end
    sort!(relpool, by = tt -> tt[1])
    curS = Any[[Int[] for _ in 1:nB]]
    curR = Any[zeros(nQ)]
    curO = Float64[Inf]
    function tryacc!(ns::Vector{Vector{Int}}, moved::Vector{Int}, tl::Float64)
        local nr = copy(curR[1]::Vector{Float64})
        for q in moved
            nr[q] = 0.0
        end
        local r = evalr(ns, nr, 0)
        r[1] || return false
        local slack = max(0.5, 0.005 * abs(curO[1]))
        r[2] < curO[1] + slack || return false
        local o2 = relopt!(ns, nr, tl, 2)
        if o2 < curO[1] - 1e-9
            curS[1] = ns; curR[1] = nr; curO[1] = o2
            return true
        end
        return false
    end
    function rscan!(tl::Float64)
        local seq = curS[1]::Vector{Vector{Int}}
        local inq = falses(nQ)
        for b in 1:nB, q in seq[b]
            inq[q] = true
        end
        for u in cands_all
            inq[u] && continue
            for b in PB[u]
                length(seq[b]) < nK || continue
                D[u] <= EB[b] - SB[b] + 1e-9 || continue
                for j in 1:(length(seq[b]) + 1)
                    time() - t0 < tl || return false
                    local ns = deepcopy(seq)
                    insert!(ns[b], j, u)
                    tryacc!(ns, Int[u], tl) && return true
                end
            end
        end
        for b0 in 1:nB
            for j0 in 1:length(seq[b0])
                local q = seq[b0][j0]
                local ns = deepcopy(seq)
                deleteat!(ns[b0], j0)
                time() - t0 < tl || return false
                tryacc!(deepcopy(ns), Int[], tl) && return true
                for b in PB[q]
                    length(ns[b]) < nK || continue
                    D[q] <= EB[b] - SB[b] + 1e-9 || continue
                    for j in 1:(length(ns[b]) + 1)
                        (b == b0 && j == j0) && continue
                        time() - t0 < tl || return false
                        local n2 = deepcopy(ns)
                        insert!(n2[b], j, q)
                        tryacc!(n2, Int[q], tl) && return true
                    end
                end
            end
        end
        local locs = Tuple{Int,Int}[]
        for b in 1:nB, j in 1:length(seq[b])
            push!(locs, (b, j))
        end
        local nl = length(locs)
        for i1 in 1:nl
            for i2 in (i1 + 1):nl
                local b1 = locs[i1][1]
                local j1 = locs[i1][2]
                local b2 = locs[i2][1]
                local j2 = locs[i2][2]
                local q1 = seq[b1][j1]
                local q2 = seq[b2][j2]
                if b1 != b2
                    (perm[q1, b2] && perm[q2, b1]) || continue
                end
                time() - t0 < tl || return false
                local ns = deepcopy(seq)
                ns[b1][j1] = q2; ns[b2][j2] = q1
                tryacc!(ns, Int[q1, q2], tl) && return true
            end
        end
        for (b, j) in locs
            for u in Qbs[b]
                inq[u] && continue
                time() - t0 < tl || return false
                local ns = deepcopy(seq)
                ns[b][j] = u
                tryacc!(ns, Int[u], tl) && return true
            end
        end
        return false
    end
    cbS = deepcopy(bestS[1]::Vector{Vector{Int}})
    cbR = copy(bestR[1]::Vector{Float64})
    cbq = evalr(cbS, cbR, 0)
    cbO = cbq[1] ? cbq[2] : Inf
    for ii in 1:min(3, length(relpool))
        time() - t0 < tlimit || break
        curS[1] = deepcopy(relpool[ii][2]); curR[1] = copy(relpool[ii][3]); curO[1] = relpool[ii][1]
        while time() - t0 < tlimit
            rscan!(tlimit) || break
        end
        consider!(curS[1], curR[1])
        if curO[1] < cbO - 1e-9
            cbO = curO[1]; cbS = deepcopy(curS[1]); cbR = copy(curR[1])
        end
    end
    pd = 2; pfail = 0; pit = 0
    maxd2 = max(3, div(length(cands_all), 3))
    while time() - t0 < tlimit && isfinite(cbO)
        pit += 1
        ns0 = deepcopy(cbS)
        nr = copy(cbR)
        schp = Int[q for b in 1:nB for q in ns0[b]]
        remv = Int[]
        opp = rnd(4)
        if opp == 1 && nS > 0
            sgsel = rnd(nS)
            for p in SP[sgsel]
                (p in schp) && push!(remv, p)
            end
        elseif opp == 2
            remv = copy(ns0[rnd(nB)])
        end
        if isempty(remv) && !isempty(schp)
            shp = shuf(schp)
            for j in 1:min(pd, length(shp))
                push!(remv, shp[j])
            end
        end
        rset = falses(nQ)
        for q in remv
            rset[q] = true; nr[q] = 0.0
        end
        nsq = [Int[q for q in ns0[b] if !rset[q]] for b in 1:nB]
        rq = evalr(nsq, nr, 0)
        if !rq[1]
            pfail += 1
            continue
        end
        cop = rq[2]
        innp = falses(nQ)
        for b in 1:nB, q in nsq[b]
            innp[q] = true
        end
        clp = shuf(Int[q for q in cands_all if !innp[q]])
        for u in clp
            time() - t0 < tlimit || break
            bo = cop; bk = 0; bj = 0
            for b in PB[u]
                length(nsq[b]) < nK || continue
                D[u] <= EB[b] - SB[b] + 1e-9 || continue
                for j in 1:(length(nsq[b]) + 1)
                    insert!(nsq[b], j, u)
                    r3 = evalr(nsq, nr, 0)
                    deleteat!(nsq[b], j)
                    if r3[1] && r3[2] < bo - 1e-9
                        bo = r3[2]; bk = b; bj = j
                    end
                end
            end
            if bk > 0
                insert!(nsq[bk], bj, u); cop = bo
            end
        end
        cop = relopt!(nsq, nr, tlimit, 6)
        if !isfinite(cop)
            pfail += 1
            continue
        end
        curS[1] = nsq; curR[1] = nr; curO[1] = cop
        while time() - t0 < tlimit
            rscan!(tlimit) || break
        end
        consider!(curS[1], curR[1])
        if curO[1] < cbO - 1e-9
            cbO = curO[1]; cbS = deepcopy(curS[1]); cbR = copy(curR[1]); pd = 2
        else
            pfail += 1
            if pfail % 4 == 0
                pd = pd >= maxd2 ? 2 : pd + 1
            end
        end
    end
    if bestV[1] !== nothing
        return mkresult(bestV[1], Dict{String,Any}("improved" => true, "iters" => it, "accepted" => nacc, "pit" => pit, "obj" => sgn * bestO[1], "given_obj" => sgn * given_obj))
    end
    fallback_res["diagnostics"] = Dict{String,Any}("improved" => false, "iters" => it, "pit" => pit)
    return fallback_res
end