function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    bcfg = get(primal_cfg, "max_runtime_sec", 30.0)
    if bcfg isa Real
        budget = Float64(bcfg)
    end
    mdl = lr.original.model
    vnames = [String(x) for x in lr.original.variable_names]
    parsed = Dict{String,NTuple{3,Int}}()
    nmax = 0; tmax = 0; dmax = 0
    for vn in vnames
        ps = split(vn, "_")
        if length(ps) == 4 && ps[1] == "b"
            a1 = tryparse(Int, ps[2]); a2 = tryparse(Int, ps[3]); a3 = tryparse(Int, ps[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a1 >= 0 && a2 >= 1 && a3 >= 0
                parsed[vn] = (a1 + 1, a2, a3 + 1)
                nmax = max(nmax, a1 + 1); tmax = max(tmax, a2); dmax = max(dmax, a3 + 1)
            end
        end
    end
    nB = nmax; nT = tmax; nD = dmax
    vname_of = Dict{NTuple{3,Int},String}()
    for (vn, kk) in parsed
        vname_of[kk] = vn
    end
    osgn = lr.original.objective_sense == :Max ? 1.0 : -1.0
    V = zeros(nB, nT, max(nD, 1))
    for (vr, cf) in objective_function(mdl).terms
        kk = get(parsed, name(vr), nothing)
        kk === nothing && continue
        V[kk[1], kk[2], kk[3]] += osgn * cf
    end
    qo = zeros(nB); tons = zeros(nB); gc = zeros(nB, nT)
    Pcap = fill(Inf, nT); Mcap = fill(Inf, nT); Grhs = fill(-Inf, nT)
    predsets = [Set{Int}() for _ in 1:nB]
    tgt_p = 0; tgt_g = 0
    rowinfo = Dict{String,Tuple{Symbol,Int}}()
    for (F, S) in list_of_constraint_types(mdl)
        F == AffExpr || continue
        isle = S <: MOI.LessThan
        isge = S <: MOI.GreaterThan
        (isle || isge) || continue
        for cref in all_constraints(mdl, F, S)
            co = constraint_object(cref)
            rhs = Float64(MOI.constant(co.set))
            ks = NTuple{3,Int}[]; cs = Float64[]
            for (vr, cf) in co.func.terms
                kk = get(parsed, name(vr), nothing)
                kk === nothing && continue
                push!(ks, kk); push!(cs, Float64(cf))
            end
            isempty(ks) && continue
            cn = name(cref)
            tt = ks[1][2]
            if isge
                for j in eachindex(ks)
                    gc[ks[j][1], ks[j][2]] = cs[j]
                end
                Grhs[tt] = max(Grhs[tt], rhs)
                rowinfo[cn] = (:g, tt)
                tgt_g = ks[1][3]
            elseif any(c -> c < 0, cs)
                l = 0
                for j in eachindex(ks)
                    if cs[j] > 0
                        l = ks[j][1]
                    end
                end
                if l > 0
                    for j in eachindex(ks)
                        if cs[j] < 0 && ks[j][1] != l
                            push!(predsets[l], ks[j][1])
                        end
                    end
                end
            else
                dset = Set{Int}(x[3] for x in ks)
                if length(dset) >= 2
                    for j in eachindex(ks); tons[ks[j][1]] = cs[j]; end
                    Mcap[tt] = min(Mcap[tt], rhs)
                    rowinfo[cn] = (:m, tt)
                else
                    for j in eachindex(ks); qo[ks[j][1]] = cs[j]; end
                    Pcap[tt] = min(Pcap[tt], rhs)
                    rowinfo[cn] = (:p, tt)
                    tgt_p = ks[1][3]
                end
            end
        end
    end
    tgt = tgt_p > 0 ? tgt_p : (tgt_g > 0 ? tgt_g : 1)
    predl = [sort(collect(s)) for s in predsets]
    succl = [Int[] for _ in 1:nB]
    for i in 1:nB
        for p in predl[i]
            push!(succl[p], i)
        end
    end
    wv = zeros(nB, nT); wd = fill(tgt, nB, nT)
    for i in 1:nB, t in 1:nT
        bvv = -Inf; bdd = tgt
        for d in 1:nD
            d == tgt && continue
            if V[i, t, d] > bvv
                bvv = V[i, t, d]; bdd = d
            end
        end
        if bvv == -Inf
            bvv = V[i, t, tgt]; bdd = tgt
        end
        wv[i, t] = bvv; wd[i, t] = bdd
    end
    gain = zeros(nB, nT)
    for i in 1:nB, t in 1:nT
        gain[i, t] = wd[i, t] == tgt ? 0.0 : V[i, t, tgt] - wv[i, t]
    end
    lamfac = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0)
    function millsel(t::Int, blks::Vector{Int}, dopol::Bool)
        local base, sel, cand, m, P, G, sg, sc, scale, gd, ordg, score, dens, bestv, bestch, lam, ord, ch, used, gs, bj, br, cc, rr, v, imp, rnd, ii, hh
        base = 0.0
        sel = Int[]
        cand = Int[]
        for i in blks
            base += wv[i, t]
            wd[i, t] == tgt && continue
            if qo[i] <= 1e-12 && abs(gc[i, t]) <= 1e-12
                if gain[i, t] > 0
                    push!(sel, i); base += gain[i, t]
                end
            else
                push!(cand, i)
            end
        end
        m = length(cand)
        m == 0 && return base, sel
        P = Pcap[t]; G = Grhs[t]
        sg = 0.0; sc = 0.0
        for i in cand
            sg += abs(gain[i, t]); sc += abs(gc[i, t])
        end
        scale = sc > 1e-12 ? sg / sc : 0.0
        gd = [gain[cand[j], t] / max(qo[cand[j]], 1e-9) for j in 1:m]
        ordg = sortperm(gd, rev=true)
        score = zeros(m); dens = zeros(m)
        bestv = -Inf; bestch = falses(m)
        for lf in lamfac
            (lf > 0 && scale == 0.0) && break
            lam = lf * scale
            for j in 1:m
                ii = cand[j]
                score[j] = gain[ii, t] + lam * gc[ii, t]
                dens[j] = score[j] / max(qo[ii], 1e-9)
            end
            ord = sortperm(dens, rev=true)
            ch = falses(m); used = 0.0; gs = 0.0
            for j in ord
                score[j] > 0 || continue
                ii = cand[j]
                if used + qo[ii] <= P + 1e-9
                    ch[j] = true; used += qo[ii]; gs += gc[ii, t]
                end
            end
            while gs < G - 1e-9
                bj = 0; br = Inf
                for j in 1:m
                    ch[j] || continue
                    cc = gc[cand[j], t]
                    cc < 0 || continue
                    rr = gain[cand[j], t] / (-cc)
                    if rr < br
                        br = rr; bj = j
                    end
                end
                bj == 0 && break
                ch[bj] = false; used -= qo[cand[bj]]; gs -= gc[cand[bj], t]
            end
            gs >= G - 1e-9 || continue
            for j in ordg
                ch[j] && continue
                ii = cand[j]
                gain[ii, t] > 0 || continue
                if used + qo[ii] <= P + 1e-9 && gs + gc[ii, t] >= G - 1e-9
                    ch[j] = true; used += qo[ii]; gs += gc[ii, t]
                end
            end
            v = 0.0
            for j in 1:m
                if ch[j]; v += gain[cand[j], t]; end
            end
            if v > bestv + 1e-12
                bestv = v; bestch = ch
            end
        end
        if bestv == -Inf
            bestv = 0.0; bestch = falses(m)
        end
        if dopol
            ch = copy(bestch)
            used = 0.0; gs = 0.0
            for j in 1:m
                if ch[j]; used += qo[cand[j]]; gs += gc[cand[j], t]; end
            end
            imp = true; rnd = 0
            while imp && rnd < 100
                imp = false; rnd += 1
                for j in 1:m
                    ch[j] && continue
                    ii = cand[j]
                    if gain[ii, t] > 1e-9 && used + qo[ii] <= P + 1e-9 && gs + gc[ii, t] >= G - 1e-9
                        ch[j] = true; used += qo[ii]; gs += gc[ii, t]; imp = true
                    end
                end
                for j in 1:m
                    ch[j] || continue
                    ii = cand[j]
                    if gain[ii, t] < -1e-9 && gs - gc[ii, t] >= G - 1e-9
                        ch[j] = false; used -= qo[ii]; gs -= gc[ii, t]; imp = true
                    end
                end
                for j in 1:m
                    ch[j] || continue
                    ii = cand[j]
                    for k in 1:m
                        ch[k] && continue
                        hh = cand[k]
                        if gain[hh, t] - gain[ii, t] > 1e-9 && used - qo[ii] + qo[hh] <= P + 1e-9 && gs - gc[ii, t] + gc[hh, t] >= G - 1e-9
                            ch[j] = false; ch[k] = true
                            used += qo[hh] - qo[ii]; gs += gc[hh, t] - gc[ii, t]
                            imp = true
                            break
                        end
                    end
                end
            end
            bestch = ch
            bestv = 0.0
            for j in 1:m
                if ch[j]; bestv += gain[cand[j], t]; end
            end
        end
        for j in 1:m
            if bestch[j]; push!(sel, cand[j]); end
        end
        return base + bestv, sel
    end
    function decode(seq::Vector{Int}, W::Int, bf::Bool)
        local per, load, pos, cap, cnt, kq, changed, okp, bj, bt, iq
        per = zeros(Int, nB); load = zeros(nT); pos = 1
        for t in 1:nT
            cap = Mcap[t]
            while true
                while pos <= nB && per[seq[pos]] != 0
                    pos += 1
                end
                pos > nB && break
                iq = seq[pos]
                if load[t] + tons[iq] <= cap + 1e-9
                    per[iq] = t; load[t] += tons[iq]; pos += 1
                else
                    break
                end
            end
            pos > nB && break
            changed = true
            while changed
                changed = false
                bj = 0; bt = -1.0; cnt = 0; kq = pos
                while kq <= nB && cnt < W
                    iq = seq[kq]
                    if per[iq] == 0
                        cnt += 1
                        if load[t] + tons[iq] <= cap + 1e-9
                            okp = true
                            for p in predl[iq]
                                if per[p] == 0
                                    okp = false; break
                                end
                            end
                            if okp
                                if bf
                                    if tons[iq] > bt
                                        bt = tons[iq]; bj = iq
                                    end
                                else
                                    per[iq] = t; load[t] += tons[iq]; changed = true
                                end
                            end
                        end
                    end
                    kq += 1
                end
                if bf && bj > 0
                    per[bj] = t; load[t] += tons[bj]; changed = true
                end
            end
        end
        for q in 1:nB
            if per[q] == 0
                return per, false
            end
        end
        return per, true
    end
    function evalper(per::Vector{Int}, dopol::Bool)
        local groups, tot, mills, vv, ss
        groups = [Int[] for _ in 1:nT]
        for q in 1:nB
            push!(groups[per[q]], q)
        end
        tot = 0.0
        mills = [Int[] for _ in 1:nT]
        for t in 1:nT
            vv, ss = millsel(t, groups[t], dopol)
            tot += vv; mills[t] = ss
        end
        return tot, mills
    end
    function checkfeas(per::Vector{Int}, mills::Vector{Vector{Int}})
        local ism, load, ore, gsum, tq
        length(per) == nB || return false
        ism = falses(nB)
        for t in 1:nT
            for q in mills[t]
                per[q] == t || return false
                ism[q] = true
            end
        end
        for q in 1:nB
            (per[q] >= 1 && per[q] <= nT) || return false
            for p in predl[q]
                per[p] <= per[q] || return false
            end
        end
        load = zeros(nT); ore = zeros(nT); gsum = zeros(nT)
        for q in 1:nB
            tq = per[q]
            load[tq] += tons[q]
            if ism[q]
                ore[tq] += qo[q]; gsum[tq] += gc[q, tq]
            end
        end
        for t in 1:nT
            load[t] <= Mcap[t] + 1e-6 || return false
            ore[t] <= Pcap[t] + 1e-6 || return false
            gsum[t] >= Grhs[t] - 1e-6 || return false
        end
        return true
    end
    function buildvars(per::Vector{Int}, mills::Vector{Vector{Int}})
        local vars, ism, dq, vnq, tq
        vars = Dict{String,Float64}()
        for x in vnames
            vars[x] = 0.0
        end
        ism = falses(nB)
        for t in 1:nT
            for q in mills[t]
                ism[q] = true
            end
        end
        for q in 1:nB
            tq = per[q]
            (tq >= 1 && tq <= nT) || continue
            dq = ism[q] ? tgt : wd[q, tq]
            vnq = get(vname_of, (q, tq, dq), "")
            if vnq != ""
                vars[vnq] = 1.0
            end
        end
        return vars
    end
    function topo(key::Vector{Float64})
        local indeg, avail, seq, bk, inseq, q
        indeg = [length(predl[x]) for x in 1:nB]
        avail = Int[]
        for x in 1:nB
            if indeg[x] == 0; push!(avail, x); end
        end
        seq = Int[]
        while !isempty(avail)
            bk = 1
            for j in 2:length(avail)
                if key[avail[j]] < key[avail[bk]] || (key[avail[j]] == key[avail[bk]] && avail[j] < avail[bk])
                    bk = j
                end
            end
            q = avail[bk]
            avail[bk] = avail[end]; pop!(avail)
            push!(seq, q)
            for s in succl[q]
                indeg[s] -= 1
                if indeg[s] == 0; push!(avail, s); end
            end
        end
        if length(seq) < nB
            inseq = falses(nB)
            for x in seq; inseq[x] = true; end
            for x in 1:nB
                if !inseq[x]; push!(seq, x); end
            end
        end
        return seq
    end
    function todict(x)
        local out
        out = Dict{String,Float64}()
        if x isa AbstractDict
            for (kx, vx) in x
                if vx isa Real
                    out[string(kx)] = Float64(vx)
                end
            end
        end
        return out
    end
    function expper(xd::Dict{String,Float64})
        local sw, st, E, kx
        sw = zeros(nB); st = zeros(nB)
        for (vn, vx) in xd
            kx = get(parsed, vn, nothing)
            kx === nothing && continue
            vx > 1e-12 || continue
            sw[kx[1]] += vx; st[kx[1]] += vx * kx[2]
        end
        E = fill(NaN, nB)
        for q in 1:nB
            if sw[q] > 1e-9; E[q] = st[q] / sw[q]; end
        end
        return E
    end
    apd = get(raw_data, "aggregate_primal", nothing)
    aggx = apd isa AbstractDict ? todict(get(apd, "variables", nothing)) : Dict{String,Float64}()
    curx = todict(get(raw_data, "variables", nothing))
    Eagg = expper(aggx); Ecur = expper(curx)
    for i in 1:nB
        if isnan(Ecur[i]); Ecur[i] = isnan(Eagg[i]) ? (nT + 1) / 2 : Eagg[i]; end
        if isnan(Eagg[i]); Eagg[i] = Ecur[i]; end
    end
    Emode = copy(Eagg)
    itv = get(raw_data, "iterates", nothing)
    if itv isa AbstractVector && !isempty(itv)
        Kl = min(60, length(itv))
        votes = zeros(Int, nB, nT)
        for qi in (length(itv) - Kl + 1):length(itv)
            itq = itv[qi]
            itq isa AbstractDict || continue
            xd = todict(get(itq, "variables", nothing))
            for (vn, vx) in xd
                vx > 0.5 || continue
                kx = get(parsed, vn, nothing)
                kx === nothing && continue
                votes[kx[1], kx[2]] += 1
            end
        end
        for i in 1:nB
            btv = 0; bcv = 0
            for t in 1:nT
                if votes[i, t] > bcv
                    bcv = votes[i, t]; btv = t
                end
            end
            if btv > 0; Emode[i] = btv; end
        end
    end
    lamP = zeros(nT); lamM = zeros(nT); lamG = zeros(nT)
    dvv = get(raw_data, "dual_variables", nothing)
    rdl = lr.relaxed_data
    if dvv isa AbstractVector
        for j in 1:min(length(dvv), length(rdl))
            xv = dvv[j]
            xv isa Real || continue
            info = get(rowinfo, string(rdl[j].name), nothing)
            info === nothing && continue
            if info[1] == :p
                lamP[info[2]] += abs(xv)
            elseif info[1] == :m
                lamM[info[2]] += abs(xv)
            else
                lamG[info[2]] += abs(xv)
            end
        end
    end
    adj = zeros(nB)
    for i in 1:nB
        t0 = clamp(round(Int, Eagg[i]), 1, max(nT, 1))
        av = wv[i, t0] - lamM[t0] * tons[i]
        bv2 = V[i, t0, tgt] - lamM[t0] * tons[i] - lamP[t0] * qo[i] + lamG[t0] * gc[i, t0]
        adj[i] = max(av, bv2)
    end
    rk = zeros(nB)
    if nB > 1
        oadj = sortperm(adj)
        for (rpos, i) in enumerate(oadj)
            rk[i] = (rpos - 1) / (nB - 1)
        end
    end
    keys_list = Vector{Vector{Float64}}()
    for (wl, wr) in ((0.3, 0.3), (0.0, 0.0), (0.6, 0.3), (0.3, 1.0), (0.0, 1.0), (0.3, 2.0), (1.0, 0.3))
        push!(keys_list, [(1 - wl) * Eagg[i] + wl * Emode[i] - wr * (rk[i] - 0.5) for i in 1:nB])
    end
    push!(keys_list, [Ecur[i] - 0.3 * (rk[i] - 0.5) for i in 1:nB])
    seq0 = topo(zeros(nB))
    depth = zeros(nB)
    for i in seq0
        for p in predl[i]
            depth[i] = max(depth[i], depth[p] + 1)
        end
    end
    push!(keys_list, [depth[i] + 0.01 * Eagg[i] for i in 1:nB])
    push!(keys_list, [Eagg[i] - 0.02 * tons[i] for i in 1:nB])
    r_bestv = -Inf; r_bestper = Int[]; r_nok = 0; r_besttry = 0; r_ntry = 0
    for key in keys_list
        sq = topo(key)
        for (W, bf) in ((nB, false), (8, false), (nB, true))
            r_ntry += 1
            pr, okd = decode(sq, W, bf)
            okd || continue
            r_nok += 1
            vd = evalper(pr, false)[1]
            if vd > r_bestv + 1e-9
                r_bestv = vd; r_bestper = pr; r_besttry = r_ntry
            end
        end
        (time() - t_start > 0.3 * budget && r_nok > 0) && break
    end
    if isempty(r_bestper)
        fper = zeros(Int, nB)
        for (vn, vx) in curx
            vx > 0.5 || continue
            kx = get(parsed, vn, nothing)
            kx === nothing && continue
            fper[kx[1]] = kx[2]
        end
        for i in 1:nB
            if fper[i] == 0; fper[i] = nT; end
        end
        fmills = [Int[] for _ in 1:nT]
        return Dict{String,Any}("method" => "agent_generated", "variables" => buildvars(fper, fmills), "diagnostics" => Dict{String,Any}("status" => "decode_failed"))
    end
    r_v, r_mills = evalper(r_bestper, true)
    r_feas = checkfeas(r_bestper, r_mills)
    return Dict{String,Any}("method" => "agent_generated", "variables" => buildvars(r_bestper, r_mills), "diagnostics" => Dict{String,Any}("objective" => osgn * r_v, "n_decoded_ok" => r_nok, "best_try" => r_besttry, "self_check" => r_feas))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    bcfg = get(primal_cfg, "max_runtime_sec", 30.0)
    if bcfg isa Real
        budget = Float64(bcfg)
    end
    mdl = lr.original.model
    vnames = [String(x) for x in lr.original.variable_names]
    parsed = Dict{String,NTuple{3,Int}}()
    nmax = 0; tmax = 0; dmax = 0
    for vn in vnames
        ps = split(vn, "_")
        if length(ps) == 4 && ps[1] == "b"
            a1 = tryparse(Int, ps[2]); a2 = tryparse(Int, ps[3]); a3 = tryparse(Int, ps[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a1 >= 0 && a2 >= 1 && a3 >= 0
                parsed[vn] = (a1 + 1, a2, a3 + 1)
                nmax = max(nmax, a1 + 1); tmax = max(tmax, a2); dmax = max(dmax, a3 + 1)
            end
        end
    end
    nB = nmax; nT = tmax; nD = dmax
    vname_of = Dict{NTuple{3,Int},String}()
    for (vn, kk) in parsed
        vname_of[kk] = vn
    end
    osgn = lr.original.objective_sense == :Max ? 1.0 : -1.0
    V = zeros(nB, nT, max(nD, 1))
    for (vr, cf) in objective_function(mdl).terms
        kk = get(parsed, name(vr), nothing)
        kk === nothing && continue
        V[kk[1], kk[2], kk[3]] += osgn * cf
    end
    qo = zeros(nB); tons = zeros(nB); gc = zeros(nB, nT)
    Pcap = fill(Inf, nT); Mcap = fill(Inf, nT); Grhs = fill(-Inf, nT)
    predsets = [Set{Int}() for _ in 1:nB]
    tgt_p = 0; tgt_g = 0
    for (F, S) in list_of_constraint_types(mdl)
        F == AffExpr || continue
        isle = S <: MOI.LessThan
        isge = S <: MOI.GreaterThan
        (isle || isge) || continue
        for cref in all_constraints(mdl, F, S)
            co = constraint_object(cref)
            rhs = Float64(MOI.constant(co.set))
            ks = NTuple{3,Int}[]; cs = Float64[]
            for (vr, cf) in co.func.terms
                kk = get(parsed, name(vr), nothing)
                kk === nothing && continue
                push!(ks, kk); push!(cs, Float64(cf))
            end
            isempty(ks) && continue
            tt = ks[1][2]
            if isge
                for j in eachindex(ks)
                    gc[ks[j][1], ks[j][2]] = cs[j]
                end
                Grhs[tt] = max(Grhs[tt], rhs)
                tgt_g = ks[1][3]
            elseif any(c -> c < 0, cs)
                l = 0
                for j in eachindex(ks)
                    if cs[j] > 0
                        l = ks[j][1]
                    end
                end
                if l > 0
                    for j in eachindex(ks)
                        if cs[j] < 0 && ks[j][1] != l
                            push!(predsets[l], ks[j][1])
                        end
                    end
                end
            else
                dset = Set{Int}(x[3] for x in ks)
                if length(dset) >= 2
                    for j in eachindex(ks); tons[ks[j][1]] = cs[j]; end
                    Mcap[tt] = min(Mcap[tt], rhs)
                else
                    for j in eachindex(ks); qo[ks[j][1]] = cs[j]; end
                    Pcap[tt] = min(Pcap[tt], rhs)
                    tgt_p = ks[1][3]
                end
            end
        end
    end
    tgt = tgt_p > 0 ? tgt_p : (tgt_g > 0 ? tgt_g : 1)
    predl = [sort(collect(s)) for s in predsets]
    succl = [Int[] for _ in 1:nB]
    for i in 1:nB
        for p in predl[i]
            push!(succl[p], i)
        end
    end
    wv = zeros(nB, nT); wd = fill(tgt, nB, nT)
    for i in 1:nB, t in 1:nT
        bvv = -Inf; bdd = tgt
        for d in 1:nD
            d == tgt && continue
            if V[i, t, d] > bvv
                bvv = V[i, t, d]; bdd = d
            end
        end
        if bvv == -Inf
            bvv = V[i, t, tgt]; bdd = tgt
        end
        wv[i, t] = bvv; wd[i, t] = bdd
    end
    gain = zeros(nB, nT)
    for i in 1:nB, t in 1:nT
        gain[i, t] = wd[i, t] == tgt ? 0.0 : V[i, t, tgt] - wv[i, t]
    end
    lamfac = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0)
    function millsel(t::Int, blks::Vector{Int}, dopol::Bool)
        local base, sel, cand, m, P, G, sg, sc, scale, gd, ordg, score, dens, bestv, bestch, lam, ord, ch, used, gs, bj, br, cc, rr, v, imp, rnd, ii, hh
        base = 0.0
        sel = Int[]
        cand = Int[]
        for i in blks
            base += wv[i, t]
            wd[i, t] == tgt && continue
            if qo[i] <= 1e-12 && abs(gc[i, t]) <= 1e-12
                if gain[i, t] > 0
                    push!(sel, i); base += gain[i, t]
                end
            else
                push!(cand, i)
            end
        end
        m = length(cand)
        m == 0 && return base, sel
        P = Pcap[t]; G = Grhs[t]
        sg = 0.0; sc = 0.0
        for i in cand
            sg += abs(gain[i, t]); sc += abs(gc[i, t])
        end
        scale = sc > 1e-12 ? sg / sc : 0.0
        gd = [gain[cand[j], t] / max(qo[cand[j]], 1e-9) for j in 1:m]
        ordg = sortperm(gd, rev=true)
        score = zeros(m); dens = zeros(m)
        bestv = -Inf; bestch = falses(m)
        for lf in lamfac
            (lf > 0 && scale == 0.0) && break
            lam = lf * scale
            for j in 1:m
                ii = cand[j]
                score[j] = gain[ii, t] + lam * gc[ii, t]
                dens[j] = score[j] / max(qo[ii], 1e-9)
            end
            ord = sortperm(dens, rev=true)
            ch = falses(m); used = 0.0; gs = 0.0
            for j in ord
                score[j] > 0 || continue
                ii = cand[j]
                if used + qo[ii] <= P + 1e-9
                    ch[j] = true; used += qo[ii]; gs += gc[ii, t]
                end
            end
            while gs < G - 1e-9
                bj = 0; br = Inf
                for j in 1:m
                    ch[j] || continue
                    cc = gc[cand[j], t]
                    cc < 0 || continue
                    rr = gain[cand[j], t] / (-cc)
                    if rr < br
                        br = rr; bj = j
                    end
                end
                bj == 0 && break
                ch[bj] = false; used -= qo[cand[bj]]; gs -= gc[cand[bj], t]
            end
            gs >= G - 1e-9 || continue
            for j in ordg
                ch[j] && continue
                ii = cand[j]
                gain[ii, t] > 0 || continue
                if used + qo[ii] <= P + 1e-9 && gs + gc[ii, t] >= G - 1e-9
                    ch[j] = true; used += qo[ii]; gs += gc[ii, t]
                end
            end
            v = 0.0
            for j in 1:m
                if ch[j]; v += gain[cand[j], t]; end
            end
            if v > bestv + 1e-12
                bestv = v; bestch = ch
            end
        end
        if bestv == -Inf
            bestv = 0.0; bestch = falses(m)
        end
        if dopol
            ch = copy(bestch)
            used = 0.0; gs = 0.0
            for j in 1:m
                if ch[j]; used += qo[cand[j]]; gs += gc[cand[j], t]; end
            end
            imp = true; rnd = 0
            while imp && rnd < 100
                imp = false; rnd += 1
                for j in 1:m
                    ch[j] && continue
                    ii = cand[j]
                    if gain[ii, t] > 1e-9 && used + qo[ii] <= P + 1e-9 && gs + gc[ii, t] >= G - 1e-9
                        ch[j] = true; used += qo[ii]; gs += gc[ii, t]; imp = true
                    end
                end
                for j in 1:m
                    ch[j] || continue
                    ii = cand[j]
                    if gain[ii, t] < -1e-9 && gs - gc[ii, t] >= G - 1e-9
                        ch[j] = false; used -= qo[ii]; gs -= gc[ii, t]; imp = true
                    end
                end
                for j in 1:m
                    ch[j] || continue
                    ii = cand[j]
                    for k in 1:m
                        ch[k] && continue
                        hh = cand[k]
                        if gain[hh, t] - gain[ii, t] > 1e-9 && used - qo[ii] + qo[hh] <= P + 1e-9 && gs - gc[ii, t] + gc[hh, t] >= G - 1e-9
                            ch[j] = false; ch[k] = true
                            used += qo[hh] - qo[ii]; gs += gc[hh, t] - gc[ii, t]
                            imp = true
                            break
                        end
                    end
                end
            end
            bestch = ch
            bestv = 0.0
            for j in 1:m
                if ch[j]; bestv += gain[cand[j], t]; end
            end
        end
        for j in 1:m
            if bestch[j]; push!(sel, cand[j]); end
        end
        return base + bestv, sel
    end
    function pexact(t::Int, blks::Vector{Int})
        local base, sel, cand, m, P, G, gq0, ord, gq, qq, cq, sufg, sufc, best, binc, inc, stage, k, used, gs, val, nodes, aborted, hv, hs
        base = 0.0
        sel = Int[]
        cand = Int[]
        for i in blks
            base += wv[i, t]
            wd[i, t] == tgt && continue
            if qo[i] <= 1e-12 && abs(gc[i, t]) <= 1e-12
                if gain[i, t] > 0
                    push!(sel, i); base += gain[i, t]
                end
            else
                push!(cand, i)
            end
        end
        m = length(cand)
        m == 0 && return base, sel
        m > 24 && return millsel(t, blks, true)
        P = Pcap[t]; G = Grhs[t]
        gq0 = [gain[cand[j], t] for j in 1:m]
        ord = sortperm(gq0, rev=true)
        cand = cand[ord]
        gq = gq0[ord]
        qq = [qo[x] for x in cand]
        cq = [gc[x, t] for x in cand]
        sufg = zeros(m + 1); sufc = zeros(m + 1)
        for j in m:-1:1
            sufg[j] = sufg[j + 1] + max(gq[j], 0.0)
            sufc[j] = sufc[j + 1] + max(cq[j], 0.0)
        end
        best = G <= 1e-9 ? 0.0 : -Inf
        binc = falses(m); inc = falses(m); stage = zeros(Int, m + 1)
        k = 1; used = 0.0; gs = 0.0; val = 0.0; nodes = 0; aborted = false
        while k >= 1
            if k > m
                if gs >= G - 1e-9 && val > best + 1e-9
                    best = val
                    for j in 1:m; binc[j] = inc[j]; end
                end
                k -= 1
                continue
            end
            if stage[k] == 0
                nodes += 1
                if nodes > 40000
                    aborted = true
                    break
                end
                if val + sufg[k] <= best + 1e-9 || gs + sufc[k] < G - 1e-9
                    k -= 1
                    continue
                end
                stage[k] = 1
                if used + qq[k] <= P + 1e-9
                    inc[k] = true; used += qq[k]; gs += cq[k]; val += gq[k]
                    k += 1
                    continue
                end
            end
            if stage[k] == 1
                if inc[k]
                    inc[k] = false; used -= qq[k]; gs -= cq[k]; val -= gq[k]
                end
                stage[k] = 2
                k += 1
                continue
            end
            stage[k] = 0
            k -= 1
        end
        if aborted || best == -Inf
            hv, hs = millsel(t, blks, true)
            if best == -Inf || hv >= base + best
                return hv, hs
            end
        end
        for j in 1:m
            if binc[j]; push!(sel, cand[j]); end
        end
        return base + best, sel
    end
    pcache = Dict{Vector{Int},Float64}()
    function pval(t::Int, blks::Vector{Int})
        local ck, sv, v
        sv = sort(blks)
        ck = Vector{Int}(undef, length(sv) + 1)
        ck[1] = t
        for j in eachindex(sv); ck[j + 1] = sv[j]; end
        v = get(pcache, ck, NaN)
        if isnan(v)
            v = pexact(t, sv)[1]
            if length(pcache) > 400000; empty!(pcache); end
            pcache[ck] = v
        end
        return v
    end
    function evalv(per::Vector{Int})
        local groups, tot
        groups = [Int[] for _ in 1:nT]
        for q in 1:nB; push!(groups[per[q]], q); end
        tot = 0.0
        for t in 1:nT; tot += pval(t, groups[t]); end
        return tot
    end
    function evalsel(per::Vector{Int})
        local groups, tot, mills, vv, ss
        groups = [Int[] for _ in 1:nT]
        for q in 1:nB; push!(groups[per[q]], q); end
        tot = 0.0
        mills = [Int[] for _ in 1:nT]
        for t in 1:nT
            vv, ss = pexact(t, sort(groups[t]))
            tot += vv; mills[t] = ss
        end
        return tot, mills
    end
    rsv = UInt64[0x9E3779B97F4A7C15]
    function nxt()
        rsv[1] = rsv[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int(rsv[1] >> 33)
    end
    function decode(seq::Vector{Int}, W::Int, bf::Bool)
        local per, load, pos, cap, cnt, kq, changed, okp, bj, bt, iq
        per = zeros(Int, nB); load = zeros(nT); pos = 1
        for t in 1:nT
            cap = Mcap[t]
            while true
                while pos <= nB && per[seq[pos]] != 0
                    pos += 1
                end
                pos > nB && break
                iq = seq[pos]
                if load[t] + tons[iq] <= cap + 1e-9
                    per[iq] = t; load[t] += tons[iq]; pos += 1
                else
                    break
                end
            end
            pos > nB && break
            changed = true
            while changed
                changed = false
                bj = 0; bt = -1.0; cnt = 0; kq = pos
                while kq <= nB && cnt < W
                    iq = seq[kq]
                    if per[iq] == 0
                        cnt += 1
                        if load[t] + tons[iq] <= cap + 1e-9
                            okp = true
                            for p in predl[iq]
                                if per[p] == 0
                                    okp = false; break
                                end
                            end
                            if okp
                                if bf
                                    if tons[iq] > bt
                                        bt = tons[iq]; bj = iq
                                    end
                                else
                                    per[iq] = t; load[t] += tons[iq]; changed = true
                                end
                            end
                        end
                    end
                    kq += 1
                end
                if bf && bj > 0
                    per[bj] = t; load[t] += tons[bj]; changed = true
                end
            end
        end
        for q in 1:nB
            if per[q] == 0
                return per, false
            end
        end
        return per, true
    end
    function checkfeas(per::Vector{Int}, mills::Vector{Vector{Int}})
        local ism, load, ore, gsum, tq
        length(per) == nB || return false
        ism = falses(nB)
        for t in 1:nT
            for q in mills[t]
                per[q] == t || return false
                ism[q] = true
            end
        end
        for q in 1:nB
            (per[q] >= 1 && per[q] <= nT) || return false
            for p in predl[q]
                per[p] <= per[q] || return false
            end
        end
        load = zeros(nT); ore = zeros(nT); gsum = zeros(nT)
        for q in 1:nB
            tq = per[q]
            load[tq] += tons[q]
            if ism[q]
                ore[tq] += qo[q]; gsum[tq] += gc[q, tq]
            end
        end
        for t in 1:nT
            load[t] <= Mcap[t] + 1e-6 || return false
            ore[t] <= Pcap[t] + 1e-6 || return false
            gsum[t] >= Grhs[t] - 1e-6 || return false
        end
        return true
    end
    function buildvars(per::Vector{Int}, mills::Vector{Vector{Int}})
        local vars, ism, dq, vnq, tq
        vars = Dict{String,Float64}()
        for x in vnames
            vars[x] = 0.0
        end
        ism = falses(nB)
        for t in 1:nT
            for q in mills[t]
                ism[q] = true
            end
        end
        for q in 1:nB
            tq = per[q]
            (tq >= 1 && tq <= nT) || continue
            dq = ism[q] ? tgt : wd[q, tq]
            vnq = get(vname_of, (q, tq, dq), "")
            if vnq != ""
                vars[vnq] = 1.0
            end
        end
        return vars
    end
    function topo(key::Vector{Float64})
        local indeg, avail, seq, bk, inseq, q
        indeg = [length(predl[x]) for x in 1:nB]
        avail = Int[]
        for x in 1:nB
            if indeg[x] == 0; push!(avail, x); end
        end
        seq = Int[]
        while !isempty(avail)
            bk = 1
            for j in 2:length(avail)
                if key[avail[j]] < key[avail[bk]] || (key[avail[j]] == key[avail[bk]] && avail[j] < avail[bk])
                    bk = j
                end
            end
            q = avail[bk]
            avail[bk] = avail[end]; pop!(avail)
            push!(seq, q)
            for s in succl[q]
                indeg[s] -= 1
                if indeg[s] == 0; push!(avail, s); end
            end
        end
        if length(seq) < nB
            inseq = falses(nB)
            for x in seq; inseq[x] = true; end
            for x in 1:nB
                if !inseq[x]; push!(seq, x); end
            end
        end
        return seq
    end
    function todict(x)
        local out
        out = Dict{String,Float64}()
        if x isa AbstractDict
            for (kx, vx) in x
                if vx isa Real
                    out[string(kx)] = Float64(vx)
                end
            end
        end
        return out
    end
    function expper(xd::Dict{String,Float64})
        local sw, st, E, kx
        sw = zeros(nB); st = zeros(nB)
        for (vn, vx) in xd
            kx = get(parsed, vn, nothing)
            kx === nothing && continue
            vx > 1e-12 || continue
            sw[kx[1]] += vx; st[kx[1]] += vx * kx[2]
        end
        E = fill(NaN, nB)
        for q in 1:nB
            if sw[q] > 1e-9; E[q] = st[q] / sw[q]; end
        end
        return E
    end
    function canplace(i::Int, t::Int, per::Vector{Int}, j::Int, tj::Int)
        for p in predl[i]
            (p == j ? tj : per[p]) <= t || return false
        end
        for s in succl[i]
            (s == j ? tj : per[s]) >= t || return false
        end
        return true
    end
    function okmv(mv::Vector{Int}, nt::Vector{Int}, per::Vector{Int})
        local x, tx, tp
        for a in eachindex(mv)
            x = mv[a]; tx = nt[a]
            for p in predl[x]
                tp = per[p]
                for b in eachindex(mv)
                    if mv[b] == p; tp = nt[b]; end
                end
                tp <= tx || return false
            end
            for s in succl[x]
                tp = per[s]
                for b in eachindex(mv)
                    if mv[b] == s; tp = nt[b]; end
                end
                tp >= tx || return false
            end
        end
        return true
    end
    function shift_pass!(per::Vector{Int}, dl::Float64)
        local groups, load, pv, bvx, order, nmoves, rounds, improved, ti, lo, hi, ga, va, bt, bd, bvb, vb, dlt, tj, gb
        groups = [Int[] for _ in 1:nT]
        for q in 1:nB
            push!(groups[per[q]], q)
        end
        load = zeros(nT)
        for q in 1:nB
            load[per[q]] += tons[q]
        end
        pv = [pval(t, groups[t]) for t in 1:nT]
        bvx = [maximum(V[q, :, :]) for q in 1:nB]
        order = sortperm(bvx, rev=true)
        nmoves = 0; rounds = 0; improved = true
        while improved && rounds < 30 && time() < dl
            improved = false; rounds += 1
            for i in order
                time() > dl && break
                ti = per[i]
                lo = 1
                for p in predl[i]; lo = max(lo, per[p]); end
                hi = nT
                for s in succl[i]; hi = min(hi, per[s]); end
                lo == hi && continue
                ga = Int[x for x in groups[ti] if x != i]
                va = pval(ti, ga)
                bt = 0; bd = 1e-7; bvb = 0.0
                for t2 in lo:hi
                    t2 == ti && continue
                    load[t2] + tons[i] <= Mcap[t2] + 1e-9 || continue
                    vb = pval(t2, vcat(groups[t2], [i]))
                    dlt = va + vb - pv[ti] - pv[t2]
                    if dlt > bd
                        bd = dlt; bt = t2; bvb = vb
                    end
                end
                if bt > 0
                    groups[ti] = ga; push!(groups[bt], i)
                    load[ti] -= tons[i]; load[bt] += tons[i]
                    pv[ti] = va; pv[bt] = bvb; per[i] = bt
                    improved = true; nmoves += 1
                end
            end
            for i in order
                time() > dl && break
                ti = per[i]
                for j in 1:nB
                    if (j & 31) == 0 && time() > dl
                        break
                    end
                    tj = per[j]
                    tj > ti || continue
                    load[ti] - tons[i] + tons[j] <= Mcap[ti] + 1e-9 || continue
                    load[tj] - tons[j] + tons[i] <= Mcap[tj] + 1e-9 || continue
                    canplace(i, tj, per, j, ti) || continue
                    canplace(j, ti, per, i, tj) || continue
                    ga = Int[x == i ? j : x for x in groups[ti]]
                    gb = Int[x == j ? i : x for x in groups[tj]]
                    va = pval(ti, ga)
                    vb = pval(tj, gb)
                    if va + vb - pv[ti] - pv[tj] > 1e-7
                        groups[ti] = ga; groups[tj] = gb
                        load[ti] += tons[j] - tons[i]; load[tj] += tons[i] - tons[j]
                        pv[ti] = va; pv[tj] = vb; per[i] = tj; per[j] = ti
                        improved = true; nmoves += 1
                        break
                    end
                end
            end
        end
        return nmoves
    end
    apd = get(raw_data, "aggregate_primal", nothing)
    aggx = apd isa AbstractDict ? todict(get(apd, "variables", nothing)) : Dict{String,Float64}()
    curx = todict(get(raw_data, "variables", nothing))
    Eagg = expper(aggx); Ecur = expper(curx)
    for i in 1:nB
        if isnan(Ecur[i]); Ecur[i] = isnan(Eagg[i]) ? (nT + 1) / 2 : Eagg[i]; end
        if isnan(Eagg[i]); Eagg[i] = Ecur[i]; end
    end
    deadline = t_start + max(0.1, 0.93 * budget - 0.5)
    fsd = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        if vv isa Real
            fsd[string(kk)] = Float64(vv)
        end
    end
    per_in = zeros(Int, nB); ism_in = falses(nB); val_in = 0.0
    for (vn, vv) in fsd
        vv > 0.5 || continue
        kk = get(parsed, vn, nothing)
        kk === nothing && continue
        per_in[kk[1]] = kk[2]
        ism_in[kk[1]] = (kk[3] == tgt)
        val_in += V[kk[1], kk[2], kk[3]]
    end
    function retin(reason::String)
        return Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => Dict{String,Any}("improved" => false, "reason" => reason))
    end
    if nB == 0 || nT == 0 || any(p -> p == 0, per_in)
        return retin("parse")
    end
    function core_improve()
        local gbest_v, gbest_per, gbest_mills, from_input, v1, m1, tB, tS, key0, seqB, cperB, okB, nit, nacc, nseqimp, curv, bseq_v, bseq_per, bseqB, posB, lastimp, vbq, mbq, cpc, nmv, vcq, mcq, r1, r2, r3, a, bi, rsel, R, off, newseq, lo, hi, b, bj, okm, nper, nok2, nv
        local cper, grp, load, pvv, curS, bestS, bestSper, ncyc, sa0, cyclen, T0, nsamp, ssum, sit, nacS, cs, ce, nowt, frac, temp, i, ti, mt, t2, ga, gb, g3, va, vb, v3, delta, acc, tj, dt, j, kb, lo3, hi3, t3, vS, mS, kind
        gbest_v = val_in
        gbest_per = copy(per_in)
        gbest_mills = [Int[] for _ in 1:nT]
        for q in 1:nB
            if ism_in[q]; push!(gbest_mills[per_in[q]], q); end
        end
        from_input = true
        v1, m1 = evalsel(per_in)
        if v1 > gbest_v + 1e-7 && checkfeas(per_in, m1)
            gbest_v = v1; gbest_mills = m1; from_input = false
        end
        tB = t_start + 0.2 * (deadline - t_start)
        tS = t_start + 0.93 * (deadline - t_start)
        key0 = [per_in[q] + 0.5 * (Eagg[q] - 1) / max(nT, 1) for q in 1:nB]
        seqB = topo(key0)
        cperB, okB = decode(seqB, nB, false)
        nit = 0; nacc = 0; nseqimp = 0
        if okB
            curv = evalv(cperB)
            bseq_v = curv; bseq_per = copy(cperB); bseqB = copy(seqB)
            posB = zeros(Int, nB)
            for q in 1:nB; posB[seqB[q]] = q; end
            lastimp = 0
            while time() < tB
                nit += 1
                r1 = nxt(); r2 = nxt(); r3 = nxt()
                a = r1 % nB + 1
                bi = seqB[a]
                rsel = r3 % 3
                R = rsel == 0 ? 2 : (rsel == 1 ? 8 : max(2, div(nB, 4)))
                off = r2 % R + 1
                newseq = Int[]
                if (r3 >> 4) % 2 == 0
                    lo = 1
                    for p in predl[bi]; lo = max(lo, posB[p] + 1); end
                    hi = nB
                    for s in succl[bi]; hi = min(hi, posB[s] - 1); end
                    b = (r3 >> 6) % 2 == 0 ? a - off : a + off
                    b = clamp(b, lo, max(lo, hi))
                    (b == a || b < 1 || b > nB) && continue
                    newseq = copy(seqB); deleteat!(newseq, a); insert!(newseq, b, bi)
                else
                    b = a + off
                    b > nB && continue
                    bj = seqB[b]
                    okm = true
                    for p in predl[bj]
                        if posB[p] >= a; okm = false; break; end
                    end
                    if okm
                        for s in succl[bi]
                            if posB[s] <= b; okm = false; break; end
                        end
                    end
                    okm || continue
                    newseq = copy(seqB); newseq[a] = bj; newseq[b] = bi
                end
                nper, nok2 = decode(newseq, nB, false)
                nok2 || continue
                if nper == cperB
                    if nit % 2 == 0
                        seqB = newseq
                        for q in 1:nB; posB[seqB[q]] = q; end
                    end
                    continue
                end
                nv = evalv(nper)
                if nv > curv + 1e-9 || (nv >= curv - 1e-9 && nit % 4 == 0)
                    if nv > curv + 1e-9; lastimp = nit; end
                    seqB = newseq; cperB = nper; curv = nv; nacc += 1
                    for q in 1:nB; posB[seqB[q]] = q; end
                    if nv > bseq_v + 1e-9
                        bseq_v = nv; bseq_per = copy(nper); bseqB = copy(newseq); nseqimp += 1
                    end
                end
                if nit - lastimp > 3000
                    seqB = copy(bseqB); cperB = copy(bseq_per); curv = bseq_v; lastimp = nit
                    for q in 1:nB; posB[seqB[q]] = q; end
                end
            end
            vbq, mbq = evalsel(bseq_per)
            if vbq > gbest_v + 1e-7 && checkfeas(bseq_per, mbq)
                gbest_v = vbq; gbest_per = copy(bseq_per); gbest_mills = mbq; from_input = false
            end
        end
        bestS = -Inf; bestSper = copy(gbest_per)
        ncyc = 4
        sa0 = time()
        cyclen = max(0.0, tS - sa0) / ncyc
        T0 = 0.0; nsamp = 0; ssum = 0.0; sit = 0; nacS = 0
        for cyc in 1:ncyc
            cper = copy(cyc == 1 ? gbest_per : bestSper)
            grp = [Int[] for _ in 1:nT]; load = zeros(nT)
            for q in 1:nB
                push!(grp[cper[q]], q); load[cper[q]] += tons[q]
            end
            pvv = [pval(t, grp[t]) for t in 1:nT]
            curS = sum(pvv)
            if curS > bestS + 1e-9
                bestS = curS; bestSper = copy(cper)
            end
            cs = time(); ce = sa0 + cyc * cyclen
            while true
                nowt = time()
                nowt >= ce && break
                sit += 1
                if T0 == 0.0 && sit > 3000 && nsamp > 0
                    T0 = 0.15 * ssum / nsamp
                end
                frac = (nowt - cs) / max(ce - cs, 1e-9)
                temp = T0 * 0.002^frac
                i = nxt() % nB + 1
                ti = cper[i]
                lo = 1
                for p in predl[i]; lo = max(lo, cper[p]); end
                hi = nT
                for s in succl[i]; hi = min(hi, cper[s]); end
                mt = nxt() % 12
                kind = 0; t2 = 0; t3 = 0; j = 0; kb = 0
                delta = 0.0; va = 0.0; vb = 0.0; v3 = 0.0
                ga = Int[]; gb = Int[]; g3 = Int[]
                if mt < 4
                    lo == hi && continue
                    t2 = lo + nxt() % (hi - lo + 1)
                    t2 == ti && continue
                    load[t2] + tons[i] <= Mcap[t2] + 1e-9 || continue
                    ga = Int[x for x in grp[ti] if x != i]
                    gb = vcat(grp[t2], i)
                    va = pval(ti, ga); vb = pval(t2, gb)
                    delta = va + vb - pvv[ti] - pvv[t2]
                    kind = 1
                elseif mt < 7
                    dt = nxt() % 3 + 1
                    tj = (nxt() % 2 == 0) ? ti + dt : ti - dt
                    (tj >= 1 && tj <= nT) || continue
                    isempty(grp[tj]) && continue
                    j = grp[tj][nxt() % length(grp[tj]) + 1]
                    load[ti] - tons[i] + tons[j] <= Mcap[ti] + 1e-9 || continue
                    load[tj] - tons[j] + tons[i] <= Mcap[tj] + 1e-9 || continue
                    canplace(i, tj, cper, j, ti) || continue
                    canplace(j, ti, cper, i, tj) || continue
                    ga = Int[x == i ? j : x for x in grp[ti]]
                    gb = Int[x == j ? i : x for x in grp[tj]]
                    va = pval(ti, ga); vb = pval(tj, gb)
                    delta = va + vb - pvv[ti] - pvv[tj]
                    t2 = tj; kind = 2
                elseif mt < 9
                    lo == hi && continue
                    t2 = lo + nxt() % (hi - lo + 1)
                    t2 == ti && continue
                    isempty(grp[t2]) && continue
                    j = grp[t2][nxt() % length(grp[t2]) + 1]
                    j == i && continue
                    lo3 = 1
                    for p in predl[j]; lo3 = max(lo3, p == i ? t2 : cper[p]); end
                    hi3 = nT
                    for s in succl[j]; hi3 = min(hi3, s == i ? t2 : cper[s]); end
                    lo3 < hi3 || continue
                    t3 = lo3 + nxt() % (hi3 - lo3 + 1)
                    (t3 == t2 || t3 == ti) && continue
                    canplace(i, t2, cper, j, t3) || continue
                    canplace(j, t3, cper, i, t2) || continue
                    load[t2] + tons[i] - tons[j] <= Mcap[t2] + 1e-9 || continue
                    load[t3] + tons[j] <= Mcap[t3] + 1e-9 || continue
                    ga = Int[x for x in grp[ti] if x != i]
                    gb = Int[x == j ? i : x for x in grp[t2]]
                    g3 = vcat(grp[t3], j)
                    va = pval(ti, ga); vb = pval(t2, gb); v3 = pval(t3, g3)
                    delta = va + vb + v3 - pvv[ti] - pvv[t2] - pvv[t3]
                    kind = 3
                else
                    dt = nxt() % 3 + 1
                    tj = (nxt() % 2 == 0) ? ti + dt : ti - dt
                    (tj >= 1 && tj <= nT) || continue
                    length(grp[tj]) >= 2 || continue
                    j = grp[tj][nxt() % length(grp[tj]) + 1]
                    kb = grp[tj][nxt() % length(grp[tj]) + 1]
                    j == kb && continue
                    load[ti] - tons[i] + tons[j] + tons[kb] <= Mcap[ti] + 1e-9 || continue
                    load[tj] - tons[j] - tons[kb] + tons[i] <= Mcap[tj] + 1e-9 || continue
                    okmv([i, j, kb], [tj, ti, ti], cper) || continue
                    ga = Int[x for x in grp[ti] if x != i]
                    push!(ga, j); push!(ga, kb)
                    gb = Int[x for x in grp[tj] if x != j && x != kb]
                    push!(gb, i)
                    va = pval(ti, ga); vb = pval(tj, gb)
                    delta = va + vb - pvv[ti] - pvv[tj]
                    t2 = tj; kind = 4
                end
                kind == 0 && continue
                if delta < -1e-9 && nsamp < 500
                    nsamp += 1; ssum += -delta
                    if nsamp == 500 && T0 == 0.0
                        T0 = 0.15 * ssum / nsamp
                    end
                end
                acc = delta > -1e-9
                if !acc && temp > 1e-12
                    acc = (nxt() % 1000000) / 1.0e6 < exp(delta / temp)
                end
                acc || continue
                if kind == 1
                    grp[ti] = ga; grp[t2] = gb
                    load[ti] -= tons[i]; load[t2] += tons[i]
                    pvv[ti] = va; pvv[t2] = vb; cper[i] = t2
                elseif kind == 2
                    grp[ti] = ga; grp[t2] = gb
                    load[ti] += tons[j] - tons[i]; load[t2] += tons[i] - tons[j]
                    pvv[ti] = va; pvv[t2] = vb; cper[i] = t2; cper[j] = ti
                elseif kind == 3
                    grp[ti] = ga; grp[t2] = gb; grp[t3] = g3
                    load[ti] -= tons[i]; load[t2] += tons[i] - tons[j]; load[t3] += tons[j]
                    pvv[ti] = va; pvv[t2] = vb; pvv[t3] = v3; cper[i] = t2; cper[j] = t3
                else
                    grp[ti] = ga; grp[t2] = gb
                    load[ti] += tons[j] + tons[kb] - tons[i]; load[t2] += tons[i] - tons[j] - tons[kb]
                    pvv[ti] = va; pvv[t2] = vb; cper[i] = t2; cper[j] = ti; cper[kb] = ti
                end
                nacS += 1
                curS = sum(pvv)
                if curS > bestS + 1e-9
                    bestS = curS; bestSper = copy(cper)
                end
            end
        end
        vS, mS = evalsel(bestSper)
        if vS > gbest_v + 1e-7 && checkfeas(bestSper, mS)
            gbest_v = vS; gbest_per = copy(bestSper); gbest_mills = mS; from_input = false
        end
        cpc = copy(gbest_per)
        nmv = shift_pass!(cpc, deadline)
        vcq, mcq = evalsel(cpc)
        if vcq > gbest_v + 1e-7 && checkfeas(cpc, mcq)
            gbest_v = vcq; gbest_per = cpc; gbest_mills = mcq; from_input = false
        end
        if from_input
            return retin("no_improvement")
        end
        if !checkfeas(gbest_per, gbest_mills)
            return retin("check_failed")
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => buildvars(gbest_per, gbest_mills), "diagnostics" => Dict{String,Any}("objective" => osgn * gbest_v, "input_objective" => osgn * val_in, "seq_iters" => nit, "seq_improvements" => nseqimp, "sa_iters" => sit, "sa_accepted" => nacS, "shift_moves" => nmv))
    end
    try
        return core_improve()
    catch
        return retin("error")
    end
end