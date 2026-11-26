function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    bval = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bval isa Number ? Float64(bval) : 30.0
    deadline = t_start + 0.35 * budget
    vnames0 = lr.original.variable_names
    try
        model = lr.original.model
        vnames = lr.original.variable_names
        nV = length(vnames)
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        vidx = Dict{String,Int}()
        for i in 1:nV
            vidx[vnames[i]] = i
        end
        ref2idx = Dict{Any,Int}()
        vlb = fill(-Inf, nV)
        vub = fill(Inf, nV)
        for vr in all_variables(model)
            j = get(vidx, name(vr), 0)
            j > 0 || continue
            ref2idx[vr] = j
            if has_lower_bound(vr)
                vlb[j] = lower_bound(vr)
            end
            if has_upper_bound(vr)
                vub[j] = upper_bound(vr)
            end
            if is_binary(vr)
                vlb[j] = max(vlb[j], 0.0)
                vub[j] = min(vub[j], 1.0)
            end
        end
        xkey = Dict{String,NTuple{3,Int}}()
        xid = Dict{NTuple{3,Int},Int}()
        zid = Dict{Tuple{Int,Int},Int}()
        svar = Dict{String,Dict{Int,Int}}()
        for i in 1:nV
            nm = vnames[i]
            mm = match(r"^x_(\d+)_(\d+)_(\d+)$", nm)
            if mm !== nothing
                tt = (parse(Int, mm.captures[1]), parse(Int, mm.captures[2]), parse(Int, mm.captures[3]))
                xkey[nm] = tt
                xid[tt] = i
                continue
            end
            mm = match(r"^z_(\d+)_(\d+)$", nm)
            if mm !== nothing
                zid[(parse(Int, mm.captures[1]), parse(Int, mm.captures[2]))] = i
                continue
            end
            mm = match(r"^([A-Za-z]+)\[(\d+)\]$", nm)
            if mm !== nothing
                bs = String(mm.captures[1])
                if !haskey(svar, bs)
                    svar[bs] = Dict{Int,Int}()
                end
                svar[bs][parse(Int, mm.captures[2])] = i
            end
        end
        emptyd = Dict{Int,Int}()
        sid = get(svar, "s", emptyd)
        gid = get(svar, "g", emptyd)
        sSid = get(svar, "sS", emptyd)
        eSid = get(svar, "eS", emptyd)
        iid = get(svar, "i", emptyd)
        cBid = get(svar, "cB", emptyd)
        oBid = get(svar, "oB", emptyd)
        cRid = get(svar, "cR", emptyd)
        oRid = get(svar, "oR", emptyd)
        cPid = get(svar, "cPACU", emptyd)
        oPid = get(vidx, "oPACU", 0)
        nQ = max(isempty(xid) ? 0 : maximum(tt[1] for tt in keys(xid)), isempty(sid) ? 0 : maximum(keys(sid)))
        nB = max(isempty(xid) ? 0 : maximum(tt[2] for tt in keys(xid)), isempty(cBid) ? 0 : maximum(keys(cBid)))
        nK = isempty(xid) ? 0 : maximum(tt[3] for tt in keys(xid))
        nR = isempty(cRid) ? 0 : maximum(keys(cRid))
        nS = max(isempty(sSid) ? 0 : maximum(keys(sSid)), isempty(iid) ? 0 : maximum(keys(iid)))
        xof = fill((0, 0, 0), nV)
        for (tt, i) in xid
            xof[i] = tt
        end
        cRof = zeros(Int, nV)
        for (r, i) in cRid
            cRof[i] = r
        end
        objf = objective_function(model)
        objc = zeros(nV)
        for (vr, cc) in objf.terms
            j = get(ref2idx, vr, 0)
            if j > 0
                objc[j] += Float64(cc)
            end
        end
        objconst = Float64(objf.constant)
        c_idx = Vector{Vector{Int}}()
        c_cf = Vector{Vector{Float64}}()
        c_sense = Int[]
        c_rhs = Float64[]
        c_name = String[]
        for (F, S) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            sstr = string(S)
            sn = occursin("GreaterThan", sstr) ? 1 : (occursin("LessThan", sstr) ? -1 : (occursin("EqualTo", sstr) ? 0 : 9))
            sn == 9 && continue
            for cref in all_constraints(model, F, S)
                co = constraint_object(cref)
                fn = co.func
                ids = Int[]
                cfs = Float64[]
                for (vr, cc) in fn.terms
                    j = get(ref2idx, vr, 0)
                    if j > 0
                        push!(ids, j)
                        push!(cfs, Float64(cc))
                    end
                end
                push!(c_idx, ids)
                push!(c_cf, cfs)
                push!(c_sense, sn)
                push!(c_rhs, Float64(normalized_rhs(cref)) - Float64(fn.constant))
                push!(c_name, name(cref))
            end
        end
        D = zeros(nQ); PD = zeros(nQ); SB = zeros(nB)
        EB = fill(1e9, nB); OmB = fill(1e9, nB)
        ER = fill(1e9, max(nR, 1)); OmR = fill(1e9, max(nR, 1))
        EPv = [1e9]; OmPv = [1e9]
        room = zeros(Int, nB)
        notperm = falses(nQ, nB)
        surg = zeros(Int, nQ); Tpre = zeros(nQ); TPO = zeros(nQ); TSO = zeros(nQ); Sold = zeros(nQ)
        c10c = Dict{Tuple{Int,Int},Float64}()
        for ci in 1:length(c_name)
            parts = split(c_name[ci], '_')
            isempty(parts) && continue
            tag = parts[1]
            nums = Int[]
            okn = true
            for pp in parts[2:end]
                u = tryparse(Int, pp)
                if u === nothing
                    okn = false
                    break
                end
                push!(nums, u)
            end
            okn || continue
            ids = c_idx[ci]; cfs = c_cf[ci]; rhs = c_rhs[ci]; nn = length(nums)
            if tag == "c15" && nn == 3
                for t in 1:length(ids)
                    if xof[ids[t]] == (nums[2], nums[1], nums[3])
                        D[nums[2]] = -cfs[t]
                    end
                end
            elseif tag == "c21" && nn == 1
                for t in 1:length(ids)
                    if xof[ids[t]][1] == nums[1]
                        PD[nums[1]] = -cfs[t]
                        break
                    end
                end
            elseif tag == "c6" && nn == 2
                if 1 <= nums[1] <= nB
                    for t in 1:length(ids)
                        if xof[ids[t]][2] == nums[1]
                            SB[nums[1]] = max(SB[nums[1]], -cfs[t])
                        end
                    end
                end
            elseif tag == "c3" && nn == 2
                if 1 <= nums[1] <= nB && 1 <= nums[2] <= nQ
                    notperm[nums[2], nums[1]] = true
                end
            elseif tag == "c16" && nn == 1 && 1 <= nums[1] <= nB
                EB[nums[1]] = -rhs
            elseif tag == "c17" && nn == 1 && 1 <= nums[1] <= nB
                OmB[nums[1]] = rhs
            elseif tag == "c19" && nn == 1 && 1 <= nums[1] <= nR
                ER[nums[1]] = -rhs
            elseif tag == "c20" && nn == 1 && 1 <= nums[1] <= nR
                OmR[nums[1]] = rhs
            elseif tag == "c22" && nn == 1
                EPv[1] = min(EPv[1], -rhs)
            elseif tag == "c23" && nn == 0
                OmPv[1] = min(OmPv[1], rhs)
            elseif tag == "c18" && nn == 3 && 1 <= nums[1] <= nB
                for t in 1:length(ids)
                    if cRof[ids[t]] > 0
                        room[nums[1]] = cRof[ids[t]]
                    end
                end
            elseif tag == "c12" && nn == 2
                if 1 <= nums[2] <= nQ
                    surg[nums[2]] = nums[1]
                    for t in 1:length(ids)
                        if xof[ids[t]][1] == nums[2]
                            Tpre[nums[2]] = rhs - cfs[t]
                            break
                        end
                    end
                end
            elseif tag == "c13" && nn == 2
                if 1 <= nums[2] <= nQ
                    for t in 1:length(ids)
                        if xof[ids[t]][1] == nums[2]
                            TPO[nums[2]] = -cfs[t]
                            break
                        end
                    end
                end
            elseif tag == "c14" && nn == 1
                for t in 1:length(ids)
                    xx = xof[ids[t]]
                    if xx[1] > 0
                        TSO[xx[1]] = cfs[t]
                    end
                end
            elseif tag == "c11" && nn == 1
                if 1 <= nums[1] <= nQ
                    for t in 1:length(ids)
                        if xof[ids[t]][1] == nums[1]
                            Sold[nums[1]] = cfs[t]
                            break
                        end
                    end
                end
            elseif tag == "c10" && nn == 1
                for t in 1:length(ids)
                    xx = xof[ids[t]]
                    if xx[1] == nums[1]
                        c10c[(xx[1], xx[2])] = cfs[t]
                    end
                end
            end
        end
        for (qb, cc) in c10c
            if D[qb[1]] <= 0.0 && EB[qb[2]] < 1e8
                D[qb[1]] = EB[qb[2]] - cc
            end
        end
        permitted = falses(nQ, nB)
        for q in 1:nQ, b in 1:nB
            permitted[q, b] = !notperm[q, b] && haskey(xid, (q, b, 1))
        end
        anyperm = [any(permitted[q, b] for b in 1:nB) for q in 1:nQ]
        wU = zeros(nQ)
        for (tt, j) in xid
            wU[tt[1]] = max(wU[tt[1]], -sgn * objc[j])
        end
        pcap = EPv[1] + OmPv[1]
        rcap = [room[b] > 0 ? ER[room[b]] + OmR[room[b]] : Inf for b in 1:nB]
        cap = fill(Inf, nQ)
        for q in 1:nQ, b in 1:nB
            if permitted[q, b]
                cap[q] = min(cap[q], EB[b] + OmB[b], rcap[b])
            end
        end
        members = [Int[] for _ in 1:max(nS, 1)]
        for q in 1:nQ
            if 1 <= surg[q] <= nS
                push!(members[surg[q]], q)
            end
        end

        function objv(v::Vector{Float64})
            t = objconst
            for i in 1:nV
                t += objc[i] * v[i]
            end
            return sgn * t
        end

        function build_vec(L::Vector{Vector{Int}}, s::Vector{Float64})
            v = zeros(nV)
            blk = zeros(Int, nQ)
            ss = zeros(nQ)
            for b in 1:nB
                l = L[b]
                for k in 1:length(l)
                    q = l[k]
                    blk[q] = b
                    ss[q] = max(0.0, s[q])
                    j = get(xid, (q, b, k), 0)
                    if j > 0
                        v[j] = 1.0
                    end
                end
            end
            for (q, j) in sid
                if q <= nQ
                    v[j] = ss[q]
                end
            end
            for (p, j) in gid
                if p <= nQ
                    v[j] = blk[p] > 0 ? max(0.0, ss[p] - Sold[p]) : 0.0
                end
            end
            for sg in 1:nS
                lo = Inf; hi = -Inf; busy = 0.0
                for p in members[sg]
                    blk[p] > 0 || continue
                    lo = min(lo, ss[p] + Tpre[p]); hi = max(hi, ss[p] + TPO[p]); busy += TSO[p]
                end
                a1 = 0.0; a2 = 0.0; a3 = 0.0
                if lo < Inf
                    a1 = max(lo, 0.0); a2 = max(hi, 0.0); a3 = max(0.0, a2 - a1 - busy)
                end
                j = get(sSid, sg, 0); j > 0 && (v[j] = a1)
                j = get(eSid, sg, 0); j > 0 && (v[j] = a2)
                j = get(iid, sg, 0); j > 0 && (v[j] = a3)
            end
            cBv = zeros(nB)
            for b in 1:nB
                c = 0.0
                for q in 1:nQ
                    permitted[q, b] || continue
                    c = max(c, ss[q] + (blk[q] == b ? D[q] : 0.0))
                end
                cBv[b] = c
                j = get(cBid, b, 0); j > 0 && (v[j] = c)
                j = get(oBid, b, 0); j > 0 && (v[j] = max(0.0, c - EB[b]))
            end
            for r in 1:nR
                c = 0.0
                for b in 1:nB
                    if room[b] == r
                        c = max(c, cBv[b])
                    end
                end
                j = get(cRid, r, 0); j > 0 && (v[j] = c)
                j = get(oRid, r, 0); j > 0 && (v[j] = max(0.0, c - ER[r]))
            end
            cpm = 0.0
            for q in 1:nQ
                cp = ss[q] + (blk[q] > 0 ? PD[q] : 0.0)
                cpm = max(cpm, cp)
                j = get(cPid, q, 0); j > 0 && (v[j] = cp)
            end
            if oPid > 0
                v[oPid] = max(0.0, cpm - EPv[1])
            end
            for (pr, j) in zid
                p = pr[1]; pp = pr[2]
                (p <= nQ && pp <= nQ) || continue
                v[j] = (ss[p] + Tpre[p] <= ss[pp] + Tpre[pp]) ? 1.0 : 0.0
            end
            return v
        end

        function full_feasible(v::Vector{Float64})
            for ci in 1:length(c_rhs)
                ids = c_idx[ci]; cfs = c_cf[ci]
                lhs = 0.0
                for t in 1:length(ids)
                    lhs += cfs[t] * v[ids[t]]
                end
                r = c_rhs[ci]; sn = c_sense[ci]
                if sn == 1
                    lhs < r - 1e-6 && return false
                elseif sn == -1
                    lhs > r + 1e-6 && return false
                else
                    abs(lhs - r) > 1e-6 && return false
                end
            end
            for i in 1:nV
                (v[i] < vlb[i] - 1e-9 || v[i] > vub[i] + 1e-9) && return false
            end
            return true
        end

        function earliest(q::Int, b::Int, t::Float64, ivs::Vector{Vector{Tuple{Float64,Float64,Int}}})
            st = max(t, SB[b])
            sg = surg[q]
            if sg < 1 || sg > nS
                return st
            end
            changed = true
            cnt = 0
            while changed && cnt < 10000
                changed = false
                cnt += 1
                a = st + Tpre[q]
                e = a + TSO[q]
                for iv in ivs[sg]
                    iv[3] == b && continue
                    if a < iv[2] - 1e-9 && iv[1] < e - 1e-9
                        st = iv[2] - Tpre[q]
                        changed = true
                        break
                    end
                end
            end
            return st
        end

        function sched(L::Vector{Vector{Int}})
            s = zeros(nQ)
            ptr = ones(Int, nB)
            tend = copy(SB)
            ivs = [Tuple{Float64,Float64,Int}[] for _ in 1:max(nS, 1)]
            total = 0
            for b in 1:nB
                total += length(L[b])
            end
            for step in 1:total
                bb = 0
                bst = Inf
                for b in 1:nB
                    ptr[b] <= length(L[b]) || continue
                    st = earliest(L[b][ptr[b]], b, tend[b], ivs)
                    if st < bst
                        bst = st
                        bb = b
                    end
                end
                bb == 0 && break
                q = L[bb][ptr[bb]]
                if bst + D[q] > EB[bb] + 1e-9 || bst > cap[q] + 1e-9 || bst + D[q] > rcap[bb] + 1e-9 || bst + PD[q] > pcap + 1e-9
                    return (false, s, bb, ptr[bb])
                end
                s[q] = bst
                tend[bb] = bst + D[q]
                ptr[bb] += 1
                sg = surg[q]
                if 1 <= sg <= nS
                    push!(ivs[sg], (bst + Tpre[q], bst + Tpre[q] + TSO[q], bb))
                end
            end
            return (true, s, 0, 0)
        end

        function decode_drop(L0::Vector{Vector{Int}})
            L = [copy(l) for l in L0]
            dropped = 0
            while true
                okd, sd, fb, fp = sched(L)
                if okd
                    return (L, sd, dropped)
                end
                l = L[fb]
                bj = fp
                br = Inf
                for j in 1:min(fp, length(l))
                    r = wU[l[j]] / max(D[l[j]], 1e-9)
                    if r < br
                        br = r
                        bj = j
                    end
                end
                deleteat!(l, bj)
                dropped += 1
            end
        end

        function lists_from_dict(d::AbstractDict)
            bv = fill(0.5, nQ); bb = zeros(Int, nQ); bk = zeros(Int, nQ)
            for (n, val) in d
                tt = get(xkey, string(n), nothing)
                tt === nothing && continue
                fv = val isa Number ? Float64(val) : 0.0
                q = tt[1]; b = tt[2]
                (1 <= q <= nQ && 1 <= b <= nB) || continue
                permitted[q, b] || continue
                if fv > bv[q]
                    bv[q] = fv; bb[q] = b; bk[q] = tt[3]
                end
            end
            L = [Int[] for _ in 1:nB]
            for b in 1:nB
                qs = [q for q in 1:nQ if bb[q] == b]
                sort!(qs, by = q -> (bk[q], q))
                if length(qs) > nK
                    resize!(qs, nK)
                end
                L[b] = qs
            end
            return L
        end

        function lists_from_scores(score::AbstractMatrix, posm::AbstractMatrix, th::Float64)
            L = [Int[] for _ in 1:nB]
            sc = zeros(nQ)
            for q in 1:nQ
                bb = 0; bv = -Inf
                for b in 1:nB
                    permitted[q, b] || continue
                    if score[q, b] > bv
                        bv = score[q, b]; bb = b
                    end
                end
                if bb > 0 && bv >= th && bv > 1e-9
                    push!(L[bb], q)
                    sc[q] = bv
                end
            end
            for b in 1:nB
                l = L[b]
                if length(l) > nK
                    sort!(l, by = q -> (-sc[q], q))
                    resize!(l, nK)
                end
                sort!(l, by = q -> (posm[q, b], q))
            end
            return L
        end

        function run_recovery()
            cands = Tuple{String,Vector{Vector{Int}}}[]
            seen = Set{String}()
            function addc(src::String, L::Vector{Vector{Int}})
                key = string(L)
                if !(key in seen)
                    push!(seen, key)
                    push!(cands, (src, L))
                end
                return nothing
            end
            rv = get(raw_data, "variables", nothing)
            if rv isa AbstractDict
                addc("subproblem", lists_from_dict(rv))
            end
            agg = get(raw_data, "aggregate_primal", nothing)
            aggv = agg isa AbstractDict ? get(agg, "variables", nothing) : nothing
            if aggv isa AbstractDict
                tot = zeros(nQ, nB)
                kp = zeros(nQ, nB)
                for (n, val) in aggv
                    tt = get(xkey, string(n), nothing)
                    tt === nothing && continue
                    fv = val isa Number ? Float64(val) : 0.0
                    (1 <= tt[1] <= nQ && 1 <= tt[2] <= nB) || continue
                    tot[tt[1], tt[2]] += fv
                    kp[tt[1], tt[2]] += tt[3] * fv
                end
                posm = [tot[q, b] > 1e-12 ? kp[q, b] / tot[q, b] : 1e9 for q in 1:nQ, b in 1:nB]
                for th in (0.5, 0.3, 0.7, 0.15)
                    addc("aggregate_$(th)", lists_from_scores(tot, posm, th))
                end
            end
            itlists = Vector{Vector{Int}}[]
            its = get(raw_data, "iterates", nothing)
            if its isa AbstractVector
                nit = length(its)
                for ii in nit:-1:max(1, nit - 299)
                    time() > deadline && break
                    itr = its[ii]
                    itr isa AbstractDict || continue
                    dv = get(itr, "variables", nothing)
                    dv isa AbstractDict || continue
                    push!(itlists, lists_from_dict(dv))
                end
            end
            if !isempty(itlists)
                cnt = zeros(nQ, nB)
                ps = zeros(nQ, nB)
                for Lc in itlists
                    for b in 1:nB
                        for k in 1:length(Lc[b])
                            q = Lc[b][k]
                            cnt[q, b] += 1.0
                            ps[q, b] += k
                        end
                    end
                end
                nvt = Float64(length(itlists))
                score = cnt ./ nvt
                posc = [cnt[q, b] > 0 ? ps[q, b] / cnt[q, b] : 1e9 for q in 1:nQ, b in 1:nB]
                for th in (0.5, 0.35, 0.65)
                    addc("consensus_$(th)", lists_from_scores(score, posc, th))
                end
                for ii in 1:length(itlists)
                    addc("iterate_$(ii)", itlists[ii])
                end
            end
            res = Tuple{Float64,Int}[]
            dec = Tuple{Vector{Vector{Int}},Vector{Float64},Int}[]
            for ci in 1:length(cands)
                (ci > 10 && time() > deadline) && break
                Ld, sd, drd = decode_drop(cands[ci][2])
                o = objv(build_vec(Ld, sd))
                push!(dec, (Ld, sd, drd))
                push!(res, (o, ci))
            end
            sort!(res)
            chosen = 0
            vbest = Float64[]
            for (o, ci) in res
                vt = build_vec(dec[ci][1], dec[ci][2])
                if full_feasible(vt)
                    chosen = ci
                    vbest = vt
                    break
                end
            end
            src = "empty"
            ndrop = 0
            nass = 0
            if chosen == 0
                vbest = build_vec([Int[] for _ in 1:nB], zeros(nQ))
            else
                src = cands[chosen][1]
                ndrop = dec[chosen][3]
                nass = sum(length(l) for l in dec[chosen][1]; init = 0)
            end
            vars = Dict{String,Float64}(vnames[i] => vbest[i] for i in 1:nV)
            diag = Dict{String,Any}("n_candidates" => length(cands), "n_evaluated" => length(res), "best_source" => src, "best_obj" => objv(vbest), "n_dropped" => ndrop, "n_assigned" => nass)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
        end
        return run_recovery()
    catch err
        vars0 = Dict{String,Float64}()
        for n in vnames0
            vars0[n] = 0.0
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars0, "diagnostics" => Dict{String,Any}("error" => first(sprint(showerror, err), 200)))
    end
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    bval = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bval isa Number ? Float64(bval) : 30.0
    dl_search = t_start + 0.64 * budget
    dl_total = t_start + 0.76 * budget
    vnames0 = lr.original.variable_names
    try
        model = lr.original.model
        vnames = lr.original.variable_names
        nV = length(vnames)
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        vidx = Dict{String,Int}()
        for i in 1:nV
            vidx[vnames[i]] = i
        end
        ref2idx = Dict{Any,Int}()
        vlb = fill(-Inf, nV)
        vub = fill(Inf, nV)
        for vr in all_variables(model)
            j = get(vidx, name(vr), 0)
            j > 0 || continue
            ref2idx[vr] = j
            if has_lower_bound(vr)
                vlb[j] = lower_bound(vr)
            end
            if has_upper_bound(vr)
                vub[j] = upper_bound(vr)
            end
            if is_binary(vr)
                vlb[j] = max(vlb[j], 0.0)
                vub[j] = min(vub[j], 1.0)
            end
        end
        xkey = Dict{String,NTuple{3,Int}}()
        xid = Dict{NTuple{3,Int},Int}()
        zid = Dict{Tuple{Int,Int},Int}()
        svar = Dict{String,Dict{Int,Int}}()
        for i in 1:nV
            nm = vnames[i]
            mm = match(r"^x_(\d+)_(\d+)_(\d+)$", nm)
            if mm !== nothing
                tt = (parse(Int, mm.captures[1]), parse(Int, mm.captures[2]), parse(Int, mm.captures[3]))
                xkey[nm] = tt
                xid[tt] = i
                continue
            end
            mm = match(r"^z_(\d+)_(\d+)$", nm)
            if mm !== nothing
                zid[(parse(Int, mm.captures[1]), parse(Int, mm.captures[2]))] = i
                continue
            end
            mm = match(r"^([A-Za-z]+)\[(\d+)\]$", nm)
            if mm !== nothing
                bs = String(mm.captures[1])
                if !haskey(svar, bs)
                    svar[bs] = Dict{Int,Int}()
                end
                svar[bs][parse(Int, mm.captures[2])] = i
            end
        end
        emptyd = Dict{Int,Int}()
        sid = get(svar, "s", emptyd)
        gid = get(svar, "g", emptyd)
        sSid = get(svar, "sS", emptyd)
        eSid = get(svar, "eS", emptyd)
        iid = get(svar, "i", emptyd)
        cBid = get(svar, "cB", emptyd)
        oBid = get(svar, "oB", emptyd)
        cRid = get(svar, "cR", emptyd)
        oRid = get(svar, "oR", emptyd)
        cPid = get(svar, "cPACU", emptyd)
        oPid = get(vidx, "oPACU", 0)
        nQ = max(isempty(xid) ? 0 : maximum(tt[1] for tt in keys(xid)), isempty(sid) ? 0 : maximum(keys(sid)))
        nB = max(isempty(xid) ? 0 : maximum(tt[2] for tt in keys(xid)), isempty(cBid) ? 0 : maximum(keys(cBid)))
        nK = isempty(xid) ? 0 : maximum(tt[3] for tt in keys(xid))
        nR = isempty(cRid) ? 0 : maximum(keys(cRid))
        nS = max(isempty(sSid) ? 0 : maximum(keys(sSid)), isempty(iid) ? 0 : maximum(keys(iid)))
        xof = fill((0, 0, 0), nV)
        for (tt, i) in xid
            xof[i] = tt
        end
        cRof = zeros(Int, nV)
        for (r, i) in cRid
            cRof[i] = r
        end
        objf = objective_function(model)
        objc = zeros(nV)
        for (vr, cc) in objf.terms
            j = get(ref2idx, vr, 0)
            if j > 0
                objc[j] += Float64(cc)
            end
        end
        objconst = Float64(objf.constant)
        c_idx = Vector{Vector{Int}}()
        c_cf = Vector{Vector{Float64}}()
        c_sense = Int[]
        c_rhs = Float64[]
        c_name = String[]
        for (F, S) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            sstr = string(S)
            sn = occursin("GreaterThan", sstr) ? 1 : (occursin("LessThan", sstr) ? -1 : (occursin("EqualTo", sstr) ? 0 : 9))
            sn == 9 && continue
            for cref in all_constraints(model, F, S)
                co = constraint_object(cref)
                fn = co.func
                ids = Int[]
                cfs = Float64[]
                for (vr, cc) in fn.terms
                    j = get(ref2idx, vr, 0)
                    if j > 0
                        push!(ids, j)
                        push!(cfs, Float64(cc))
                    end
                end
                push!(c_idx, ids)
                push!(c_cf, cfs)
                push!(c_sense, sn)
                push!(c_rhs, Float64(normalized_rhs(cref)) - Float64(fn.constant))
                push!(c_name, name(cref))
            end
        end
        D = zeros(nQ); PD = zeros(nQ); SB = zeros(nB)
        EB = fill(1e9, nB); OmB = fill(1e9, nB)
        ER = fill(1e9, max(nR, 1)); OmR = fill(1e9, max(nR, 1))
        EPv = [1e9]; OmPv = [1e9]
        room = zeros(Int, nB)
        notperm = falses(nQ, nB)
        surg = zeros(Int, nQ); Tpre = zeros(nQ); TPO = zeros(nQ); TSO = zeros(nQ); Sold = zeros(nQ)
        c10c = Dict{Tuple{Int,Int},Float64}()
        for ci in 1:length(c_name)
            parts = split(c_name[ci], '_')
            isempty(parts) && continue
            tag = parts[1]
            nums = Int[]
            okn = true
            for pp in parts[2:end]
                u = tryparse(Int, pp)
                if u === nothing
                    okn = false
                    break
                end
                push!(nums, u)
            end
            okn || continue
            ids = c_idx[ci]; cfs = c_cf[ci]; rhs = c_rhs[ci]; nn = length(nums)
            if tag == "c15" && nn == 3
                for t in 1:length(ids)
                    if xof[ids[t]] == (nums[2], nums[1], nums[3])
                        D[nums[2]] = -cfs[t]
                    end
                end
            elseif tag == "c21" && nn == 1
                for t in 1:length(ids)
                    if xof[ids[t]][1] == nums[1]
                        PD[nums[1]] = -cfs[t]
                        break
                    end
                end
            elseif tag == "c6" && nn == 2
                if 1 <= nums[1] <= nB
                    for t in 1:length(ids)
                        if xof[ids[t]][2] == nums[1]
                            SB[nums[1]] = max(SB[nums[1]], -cfs[t])
                        end
                    end
                end
            elseif tag == "c3" && nn == 2
                if 1 <= nums[1] <= nB && 1 <= nums[2] <= nQ
                    notperm[nums[2], nums[1]] = true
                end
            elseif tag == "c16" && nn == 1 && 1 <= nums[1] <= nB
                EB[nums[1]] = -rhs
            elseif tag == "c17" && nn == 1 && 1 <= nums[1] <= nB
                OmB[nums[1]] = rhs
            elseif tag == "c19" && nn == 1 && 1 <= nums[1] <= nR
                ER[nums[1]] = -rhs
            elseif tag == "c20" && nn == 1 && 1 <= nums[1] <= nR
                OmR[nums[1]] = rhs
            elseif tag == "c22" && nn == 1
                EPv[1] = min(EPv[1], -rhs)
            elseif tag == "c23" && nn == 0
                OmPv[1] = min(OmPv[1], rhs)
            elseif tag == "c18" && nn == 3 && 1 <= nums[1] <= nB
                for t in 1:length(ids)
                    if cRof[ids[t]] > 0
                        room[nums[1]] = cRof[ids[t]]
                    end
                end
            elseif tag == "c12" && nn == 2
                if 1 <= nums[2] <= nQ
                    surg[nums[2]] = nums[1]
                    for t in 1:length(ids)
                        if xof[ids[t]][1] == nums[2]
                            Tpre[nums[2]] = rhs - cfs[t]
                            break
                        end
                    end
                end
            elseif tag == "c13" && nn == 2
                if 1 <= nums[2] <= nQ
                    for t in 1:length(ids)
                        if xof[ids[t]][1] == nums[2]
                            TPO[nums[2]] = -cfs[t]
                            break
                        end
                    end
                end
            elseif tag == "c14" && nn == 1
                for t in 1:length(ids)
                    xx = xof[ids[t]]
                    if xx[1] > 0
                        TSO[xx[1]] = cfs[t]
                    end
                end
            elseif tag == "c11" && nn == 1
                if 1 <= nums[1] <= nQ
                    for t in 1:length(ids)
                        if xof[ids[t]][1] == nums[1]
                            Sold[nums[1]] = cfs[t]
                            break
                        end
                    end
                end
            elseif tag == "c10" && nn == 1
                for t in 1:length(ids)
                    xx = xof[ids[t]]
                    if xx[1] == nums[1]
                        c10c[(xx[1], xx[2])] = cfs[t]
                    end
                end
            end
        end
        for (qb, cc) in c10c
            if D[qb[1]] <= 0.0 && EB[qb[2]] < 1e8
                D[qb[1]] = EB[qb[2]] - cc
            end
        end
        permitted = falses(nQ, nB)
        for q in 1:nQ, b in 1:nB
            permitted[q, b] = !notperm[q, b] && haskey(xid, (q, b, 1))
        end
        anyperm = [any(permitted[q, b] for b in 1:nB) for q in 1:nQ]
        wU = zeros(nQ)
        for (tt, j) in xid
            wU[tt[1]] = max(wU[tt[1]], -sgn * objc[j])
        end
        pcap = EPv[1] + OmPv[1]
        rcap = [room[b] > 0 ? ER[room[b]] + OmR[room[b]] : Inf for b in 1:nB]
        cap = fill(Inf, nQ)
        for q in 1:nQ, b in 1:nB
            if permitted[q, b]
                cap[q] = min(cap[q], EB[b] + OmB[b], rcap[b])
            end
        end
        members = [Int[] for _ in 1:max(nS, 1)]
        for q in 1:nQ
            if 1 <= surg[q] <= nS
                push!(members[surg[q]], q)
            end
        end

        function objv(v::Vector{Float64})
            t = objconst
            for i in 1:nV
                t += objc[i] * v[i]
            end
            return sgn * t
        end

        function build_vec(L::Vector{Vector{Int}}, s::Vector{Float64})
            v = zeros(nV)
            blk = zeros(Int, nQ)
            ss = zeros(nQ)
            for b in 1:nB
                l = L[b]
                for k in 1:length(l)
                    q = l[k]
                    blk[q] = b
                    ss[q] = max(0.0, s[q])
                    j = get(xid, (q, b, k), 0)
                    if j > 0
                        v[j] = 1.0
                    end
                end
            end
            for (q, j) in sid
                if q <= nQ
                    v[j] = ss[q]
                end
            end
            for (p, j) in gid
                if p <= nQ
                    v[j] = blk[p] > 0 ? max(0.0, ss[p] - Sold[p]) : 0.0
                end
            end
            for sg in 1:nS
                lo = Inf; hi = -Inf; busy = 0.0
                for p in members[sg]
                    blk[p] > 0 || continue
                    lo = min(lo, ss[p] + Tpre[p]); hi = max(hi, ss[p] + TPO[p]); busy += TSO[p]
                end
                a1 = 0.0; a2 = 0.0; a3 = 0.0
                if lo < Inf
                    a1 = max(lo, 0.0); a2 = max(hi, 0.0); a3 = max(0.0, a2 - a1 - busy)
                end
                j = get(sSid, sg, 0); j > 0 && (v[j] = a1)
                j = get(eSid, sg, 0); j > 0 && (v[j] = a2)
                j = get(iid, sg, 0); j > 0 && (v[j] = a3)
            end
            cBv = zeros(nB)
            for b in 1:nB
                c = 0.0
                for q in 1:nQ
                    permitted[q, b] || continue
                    c = max(c, ss[q] + (blk[q] == b ? D[q] : 0.0))
                end
                cBv[b] = c
                j = get(cBid, b, 0); j > 0 && (v[j] = c)
                j = get(oBid, b, 0); j > 0 && (v[j] = max(0.0, c - EB[b]))
            end
            for r in 1:nR
                c = 0.0
                for b in 1:nB
                    if room[b] == r
                        c = max(c, cBv[b])
                    end
                end
                j = get(cRid, r, 0); j > 0 && (v[j] = c)
                j = get(oRid, r, 0); j > 0 && (v[j] = max(0.0, c - ER[r]))
            end
            cpm = 0.0
            for q in 1:nQ
                cp = ss[q] + (blk[q] > 0 ? PD[q] : 0.0)
                cpm = max(cpm, cp)
                j = get(cPid, q, 0); j > 0 && (v[j] = cp)
            end
            if oPid > 0
                v[oPid] = max(0.0, cpm - EPv[1])
            end
            for (pr, j) in zid
                p = pr[1]; pp = pr[2]
                (p <= nQ && pp <= nQ) || continue
                v[j] = (ss[p] + Tpre[p] <= ss[pp] + Tpre[pp]) ? 1.0 : 0.0
            end
            return v
        end

        function full_feasible(v::Vector{Float64})
            for ci in 1:length(c_rhs)
                ids = c_idx[ci]; cfs = c_cf[ci]
                lhs = 0.0
                for t in 1:length(ids)
                    lhs += cfs[t] * v[ids[t]]
                end
                r = c_rhs[ci]; sn = c_sense[ci]
                if sn == 1
                    lhs < r - 1e-6 && return false
                elseif sn == -1
                    lhs > r + 1e-6 && return false
                else
                    abs(lhs - r) > 1e-6 && return false
                end
            end
            for i in 1:nV
                (v[i] < vlb[i] - 1e-9 || v[i] > vub[i] + 1e-9) && return false
            end
            return true
        end

        function timing_ok(L::Vector{Vector{Int}}, s::Vector{Float64})
            for b in 1:nB
                l = L[b]
                pe = SB[b]
                for k in 1:length(l)
                    q = l[k]
                    st = s[q]
                    if st < pe - 1e-9 || st < 0.0 || st + D[q] > EB[b] + 1e-9 || st > cap[q] + 1e-9 || st + D[q] > rcap[b] + 1e-9 || st + PD[q] > pcap + 1e-9
                        return false
                    end
                    pe = st + D[q]
                end
            end
            for sg in 1:nS
                ivs = Tuple{Float64,Float64,Int}[]
                for b in 1:nB
                    for q in L[b]
                        if surg[q] == sg
                            push!(ivs, (s[q] + Tpre[q], s[q] + Tpre[q] + TSO[q], b))
                        end
                    end
                end
                for i1 in 1:length(ivs)
                    for i2 in (i1 + 1):length(ivs)
                        ivs[i1][3] == ivs[i2][3] && continue
                        if ivs[i1][1] < ivs[i2][2] - 1e-9 && ivs[i2][1] < ivs[i1][2] - 1e-9
                            return false
                        end
                    end
                end
            end
            return true
        end

        function earliest(q::Int, b::Int, t::Float64, ivs::Vector{Vector{Tuple{Float64,Float64,Int}}})
            st = max(t, SB[b])
            sg = surg[q]
            if sg < 1 || sg > nS
                return st
            end
            changed = true
            cnt = 0
            while changed && cnt < 10000
                changed = false
                cnt += 1
                a = st + Tpre[q]
                e = a + TSO[q]
                for iv in ivs[sg]
                    iv[3] == b && continue
                    if a < iv[2] - 1e-9 && iv[1] < e - 1e-9
                        st = iv[2] - Tpre[q]
                        changed = true
                        break
                    end
                end
            end
            return st
        end

        function sched(L::Vector{Vector{Int}})
            s = zeros(nQ)
            ptr = ones(Int, nB)
            tend = copy(SB)
            ivs = [Tuple{Float64,Float64,Int}[] for _ in 1:max(nS, 1)]
            total = 0
            for b in 1:nB
                total += length(L[b])
            end
            for step in 1:total
                bb = 0
                bst = Inf
                for b in 1:nB
                    ptr[b] <= length(L[b]) || continue
                    st = earliest(L[b][ptr[b]], b, tend[b], ivs)
                    if st < bst
                        bst = st
                        bb = b
                    end
                end
                bb == 0 && break
                q = L[bb][ptr[bb]]
                if bst + D[q] > EB[bb] + 1e-9 || bst > cap[q] + 1e-9 || bst + D[q] > rcap[bb] + 1e-9 || bst + PD[q] > pcap + 1e-9
                    return (false, s, bb, ptr[bb])
                end
                s[q] = bst
                tend[bb] = bst + D[q]
                ptr[bb] += 1
                sg = surg[q]
                if 1 <= sg <= nS
                    push!(ivs[sg], (bst + Tpre[q], bst + Tpre[q] + TSO[q], bb))
                end
            end
            return (true, s, 0, 0)
        end

        function lists_from_dict(d::AbstractDict)
            bv = fill(0.5, nQ); bb = zeros(Int, nQ); bk = zeros(Int, nQ)
            for (n, val) in d
                tt = get(xkey, string(n), nothing)
                tt === nothing && continue
                fv = val isa Number ? Float64(val) : 0.0
                q = tt[1]; b = tt[2]
                (1 <= q <= nQ && 1 <= b <= nB) || continue
                permitted[q, b] || continue
                if fv > bv[q]
                    bv[q] = fv; bb[q] = b; bk[q] = tt[3]
                end
            end
            L = [Int[] for _ in 1:nB]
            for b in 1:nB
                qs = [q for q in 1:nQ if bb[q] == b]
                sort!(qs, by = q -> (bk[q], q))
                if length(qs) > nK
                    resize!(qs, nK)
                end
                L[b] = qs
            end
            return L
        end

        xc = zeros(max(nQ, 1), max(nB, 1), max(nK, 1))
        for (tt, j) in xid
            if 1 <= tt[1] <= nQ && 1 <= tt[2] <= nB && 1 <= tt[3] <= nK
                xc[tt[1], tt[2], tt[3]] = objc[j]
            end
        end
        cs = zeros(max(nQ, 1)); cg = zeros(max(nQ, 1)); ccP = zeros(max(nQ, 1))
        for (q, j) in sid
            if 1 <= q <= nQ
                cs[q] = objc[j]
            end
        end
        for (q, j) in gid
            if 1 <= q <= nQ
                cg[q] = objc[j]
            end
        end
        for (q, j) in cPid
            if 1 <= q <= nQ
                ccP[q] = objc[j]
            end
        end
        csS = zeros(max(nS, 1)); ceS = zeros(max(nS, 1)); cI = zeros(max(nS, 1))
        for (k, j) in sSid
            if 1 <= k <= nS
                csS[k] = objc[j]
            end
        end
        for (k, j) in eSid
            if 1 <= k <= nS
                ceS[k] = objc[j]
            end
        end
        for (k, j) in iid
            if 1 <= k <= nS
                cI[k] = objc[j]
            end
        end
        ccB = zeros(max(nB, 1)); coB = zeros(max(nB, 1))
        for (k, j) in cBid
            if 1 <= k <= nB
                ccB[k] = objc[j]
            end
        end
        for (k, j) in oBid
            if 1 <= k <= nB
                coB[k] = objc[j]
            end
        end
        ccR = zeros(max(nR, 1)); coR = zeros(max(nR, 1))
        for (k, j) in cRid
            if 1 <= k <= nR
                ccR[k] = objc[j]
            end
        end
        for (k, j) in oRid
            if 1 <= k <= nR
                coR[k] = objc[j]
            end
        end
        coP = oPid > 0 ? objc[oPid] : 0.0
        zl = Tuple{Int,Int,Float64}[]
        for (pr, j) in zid
            if objc[j] != 0.0 && 1 <= pr[1] <= nQ && 1 <= pr[2] <= nQ
                push!(zl, (pr[1], pr[2], objc[j]))
            end
        end
        fb_blk = zeros(Int, max(nQ, 1)); fb_ss = zeros(max(nQ, 1)); fb_cB = zeros(max(nB, 1))
        lastIdle = Ref(0.0)

        function fastobj(L::Vector{Vector{Int}}, s::Vector{Float64})
            fill!(fb_blk, 0)
            fill!(fb_ss, 0.0)
            t = objconst
            for b in 1:nB
                l = L[b]
                for k in 1:length(l)
                    q = l[k]
                    fb_blk[q] = b
                    fb_ss[q] = max(0.0, s[q])
                    if k <= nK
                        t += xc[q, b, k]
                    end
                end
            end
            cpm = 0.0
            for q in 1:nQ
                fb_blk[q] > 0 || continue
                sq = fb_ss[q]
                t += cs[q] * sq + cg[q] * max(0.0, sq - Sold[q])
                cp = sq + PD[q]
                t += ccP[q] * cp
                cpm = max(cpm, cp)
            end
            idc = 0.0
            for sg in 1:nS
                lo = Inf; hi = -Inf; busy = 0.0
                for p in members[sg]
                    fb_blk[p] > 0 || continue
                    lo = min(lo, fb_ss[p] + Tpre[p]); hi = max(hi, fb_ss[p] + TPO[p]); busy += TSO[p]
                end
                if lo < Inf
                    a1 = max(lo, 0.0); a2 = max(hi, 0.0); a3 = max(0.0, a2 - a1 - busy)
                    t += csS[sg] * a1 + ceS[sg] * a2 + cI[sg] * a3
                    idc += max(0.0, sgn * cI[sg] * a3)
                end
            end
            for b in 1:nB
                c = 0.0
                for q in 1:nQ
                    (fb_blk[q] > 0 && permitted[q, b]) || continue
                    c = max(c, fb_ss[q] + (fb_blk[q] == b ? D[q] : 0.0))
                end
                fb_cB[b] = c
                t += ccB[b] * c + coB[b] * max(0.0, c - EB[b])
            end
            for r in 1:nR
                c = 0.0
                for b in 1:nB
                    if room[b] == r
                        c = max(c, fb_cB[b])
                    end
                end
                t += ccR[r] * c + coR[r] * max(0.0, c - ER[r])
            end
            t += coP * max(0.0, cpm - EPv[1])
            for zz in zl
                t += zz[3] * ((fb_ss[zz[1]] + Tpre[zz[1]] <= fb_ss[zz[2]] + Tpre[zz[2]]) ? 1.0 : 0.0)
            end
            lastIdle[] = idc
            return sgn * t
        end

        function compact(L::Vector{Vector{Int}}, s::Vector{Float64}, v0::Float64)
            blk = zeros(Int, max(nQ, 1)); pos = zeros(Int, max(nQ, 1))
            for b in 1:nB
                for k in 1:length(L[b])
                    blk[L[b][k]] = b; pos[L[b][k]] = k
                end
            end
            cur = copy(s); curv = v0
            s2 = copy(s)
            for round in 1:3
                improved = false
                for sg in 1:nS
                    q1 = 0; a1 = Inf; nops = 0
                    for p in members[sg]
                        blk[p] > 0 || continue
                        nops += 1
                        a = cur[p] + Tpre[p]
                        if a < a1
                            a1 = a; q1 = p
                        end
                    end
                    (nops >= 2 && q1 > 0) || continue
                    b = blk[q1]; j = pos[q1]
                    lim = min(EB[b] - D[q1], cap[q1], rcap[b] - D[q1], pcap - PD[q1])
                    a2 = Inf
                    for p in members[sg]
                        (p != q1 && blk[p] > 0) || continue
                        ap = cur[p] + Tpre[p]
                        a2 = min(a2, ap)
                        if blk[p] != b
                            lim = min(lim, ap - TSO[q1] - Tpre[q1])
                        end
                    end
                    lim > cur[q1] + 1e-9 || continue
                    cvals = Float64[lim]
                    if haskey(gid, q1) && Sold[q1] > cur[q1] + 1e-9
                        push!(cvals, Sold[q1])
                    end
                    if j < length(L[b])
                        push!(cvals, cur[L[b][j + 1]] - D[q1])
                    end
                    if isfinite(a2)
                        push!(cvals, a2 - Tpre[q1])
                    end
                    bestc = 0.0; bv = curv - 1e-9; found = false
                    for c in cvals
                        (isfinite(c) && c > cur[q1] + 1e-9 && c <= lim + 1e-9) || continue
                        copyto!(s2, cur)
                        s2[q1] = c
                        for jj in (j + 1):length(L[b])
                            pq = L[b][jj - 1]; qq = L[b][jj]
                            s2[qq] = max(s2[qq], s2[pq] + D[pq])
                        end
                        timing_ok(L, s2) || continue
                        v = fastobj(L, s2)
                        if v < bv
                            bv = v; bestc = c; found = true
                        end
                    end
                    if found
                        cur[q1] = bestc
                        for jj in (j + 1):length(L[b])
                            pq = L[b][jj - 1]; qq = L[b][jj]
                            cur[qq] = max(cur[qq], cur[pq] + D[pq])
                        end
                        curv = bv
                        improved = true
                    end
                end
                improved || break
            end
            return (curv, cur)
        end

        function polish!(L::Vector{Vector{Int}}, s::Vector{Float64}, tlim::Float64)
            best = fastobj(L, s)
            blk = zeros(Int, nQ)
            for b in 1:nB
                for q in L[b]
                    blk[q] = b
                end
            end
            for pass in 1:40
                time() > tlim && break
                improved = false
                for b in 1:nB
                    nl = length(L[b])
                    nl == 0 && continue
                    lat = zeros(nl)
                    for jj in nl:-1:1
                        qq = L[b][jj]
                        u = min(EB[b] - D[qq], cap[qq], rcap[b] - D[qq], pcap - PD[qq])
                        if jj < nl
                            u = min(u, lat[jj + 1] - D[qq])
                        end
                        lat[jj] = u
                    end
                    for j in 1:nl
                        time() > tlim && break
                        q = L[b][j]
                        lo = j == 1 ? SB[b] : s[L[b][j - 1]] + D[L[b][j - 1]]
                        cv = Float64[lo, lat[j]]
                        if haskey(gid, q)
                            push!(cv, Sold[q])
                        end
                        if j < nl
                            push!(cv, s[L[b][j + 1]] - D[q])
                        end
                        sg = surg[q]
                        if 1 <= sg <= nS
                            for q2 in members[sg]
                                (q2 != q && blk[q2] > 0) || continue
                                a2 = s[q2] + Tpre[q2]
                                push!(cv, a2 + TSO[q2] - Tpre[q])
                                push!(cv, a2 - TSO[q] - Tpre[q])
                            end
                        end
                        for c in cv
                            (isfinite(c) && c >= lo - 1e-9 && abs(c - s[q]) > 1e-9) || continue
                            s2 = copy(s)
                            s2[q] = max(c, lo)
                            for jj in (j + 1):nl
                                pq = L[b][jj - 1]
                                qq = L[b][jj]
                                s2[qq] = max(s2[qq], s2[pq] + D[pq])
                            end
                            timing_ok(L, s2) || continue
                            o = fastobj(L, s2)
                            if o < best - 1e-9
                                best = o
                                copyto!(s, s2)
                                improved = true
                            end
                        end
                    end
                end
                improved || break
            end
            return best
        end

        function evalL(L::Vector{Vector{Int}}, thr::Float64=Inf)
            okx, sx, u1, u2 = sched(L)
            okx || return Inf
            v = fastobj(L, sx)
            ic = lastIdle[]
            if ic > 1e-9 && v - ic < thr
                v2, s3 = compact(L, sx, v)
                v = min(v, v2)
            end
            return v
        end

        snap(L::Vector{Vector{Int}}) = [copy(l) for l in L]

        rs = Ref{UInt64}(0x2545f4914f6cdd1d + UInt64(max(nQ, 0)) * 0x9e3779b97f4a7c15)
        function rnd(n::Int)
            rs[] = rs[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
            return Int(rs[] >> 33) % max(n, 1) + 1
        end
        function rndf()
            rs[] = rs[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
            return Float64(rs[] >> 11) / 9.007199254740992e15
        end

        function local_search!(L::Vector{Vector{Int}}, v0::Float64, tlim::Float64)
            curv = v0
            inL = falses(max(nQ, 1))
            while time() < tlim
                fill!(inL, false)
                for b in 1:nB
                    for q in L[b]
                        inL[q] = true
                    end
                end
                bv = curv - 1e-7
                bL = L
                found = false
                for q in 1:nQ
                    (inL[q] || !anyperm[q]) && continue
                    for b in 1:nB
                        (permitted[q, b] && length(L[b]) < nK) || continue
                        for j in 1:(length(L[b]) + 1)
                            insert!(L[b], j, q)
                            v = evalL(L, bv)
                            if v < bv
                                bv = v; bL = snap(L); found = true
                            end
                            deleteat!(L[b], j)
                        end
                    end
                end
                if !found
                    for b in 1:nB
                        time() > tlim && break
                        for j in 1:length(L[b])
                            q = L[b][j]
                            deleteat!(L[b], j)
                            for q2 in 1:nQ
                                (inL[q2] || !permitted[q2, b]) && continue
                                for j2 in 1:(length(L[b]) + 1)
                                    insert!(L[b], j2, q2)
                                    v = evalL(L, bv)
                                    if v < bv
                                        bv = v; bL = snap(L); found = true
                                    end
                                    deleteat!(L[b], j2)
                                end
                            end
                            insert!(L[b], j, q)
                        end
                    end
                end
                if !found
                    for b in 1:nB
                        time() > tlim && break
                        for j in 1:length(L[b])
                            q = L[b][j]
                            deleteat!(L[b], j)
                            for b2 in 1:nB
                                (permitted[q, b2] && length(L[b2]) < nK) || continue
                                for j2 in 1:(length(L[b2]) + 1)
                                    (b2 == b && j2 == j) && continue
                                    insert!(L[b2], j2, q)
                                    v = evalL(L, bv)
                                    if v < bv
                                        bv = v; bL = snap(L); found = true
                                    end
                                    deleteat!(L[b2], j2)
                                end
                            end
                            insert!(L[b], j, q)
                        end
                    end
                end
                if !found
                    for b1 in 1:nB
                        time() > tlim && break
                        for j1 in 1:length(L[b1])
                            for b2 in b1:nB
                                for j2 in 1:length(L[b2])
                                    (b2 == b1 && j2 <= j1) && continue
                                    q1 = L[b1][j1]; q2 = L[b2][j2]
                                    if b1 != b2 && !(permitted[q1, b2] && permitted[q2, b1])
                                        continue
                                    end
                                    L[b1][j1] = q2; L[b2][j2] = q1
                                    v = evalL(L, bv)
                                    if v < bv
                                        bv = v; bL = snap(L); found = true
                                    end
                                    L[b1][j1] = q1; L[b2][j2] = q2
                                end
                            end
                        end
                    end
                end
                if !found
                    for b in 1:nB
                        time() > tlim && break
                        for j in 1:length(L[b])
                            time() > tlim && break
                            q = L[b][j]
                            deleteat!(L[b], j)
                            for q2 in 1:nQ
                                (inL[q2] || !permitted[q2, b]) && continue
                                bj2 = 0; bv2 = Inf
                                for j2 in 1:(length(L[b]) + 1)
                                    insert!(L[b], j2, q2)
                                    v = evalL(L, bv2)
                                    if v < bv2
                                        bv2 = v; bj2 = j2
                                    end
                                    deleteat!(L[b], j2)
                                end
                                bj2 == 0 && continue
                                insert!(L[b], bj2, q2)
                                for b2 in 1:nB
                                    (b2 != b && permitted[q, b2] && length(L[b2]) < nK) || continue
                                    for j3 in 1:(length(L[b2]) + 1)
                                        insert!(L[b2], j3, q)
                                        v = evalL(L, bv)
                                        if v < bv
                                            bv = v; bL = snap(L); found = true
                                        end
                                        deleteat!(L[b2], j3)
                                    end
                                end
                                deleteat!(L[b], bj2)
                            end
                            insert!(L[b], j, q)
                        end
                    end
                end
                if !found
                    for b in 1:nB
                        for j in 1:length(L[b])
                            q = L[b][j]
                            deleteat!(L[b], j)
                            v = evalL(L, bv)
                            if v < bv
                                bv = v; bL = snap(L); found = true
                            end
                            insert!(L[b], j, q)
                        end
                    end
                end
                found || break
                for b in 1:nB
                    L[b] = bL[b]
                end
                curv = bv
            end
            return curv
        end

        function greedy_fill!(L::Vector{Vector{Int}}, tabu::BitVector)
            curv = evalL(L)
            inL = falses(max(nQ, 1))
            for b in 1:nB
                for q in L[b]
                    inL[q] = true
                end
            end
            cands = Int[]
            for q in 1:nQ
                (inL[q] || tabu[q] || !anyperm[q]) && continue
                push!(cands, q)
            end
            for i in length(cands):-1:2
                jj = rnd(i)
                tmp = cands[i]; cands[i] = cands[jj]; cands[jj] = tmp
            end
            for q in cands
                bvv = curv; bb = 0; bj = 0
                for b in 1:nB
                    (permitted[q, b] && length(L[b]) < nK) || continue
                    for j in 1:(length(L[b]) + 1)
                        insert!(L[b], j, q)
                        v = evalL(L, bvv - 1e-9)
                        if v < bvv - 1e-9
                            bvv = v; bb = b; bj = j
                        end
                        deleteat!(L[b], j)
                    end
                end
                if bb > 0
                    insert!(L[bb], bj, q)
                    curv = bvv
                end
            end
            return curv
        end

        function pick_pos(L::Vector{Vector{Int}})
            tot = 0
            for b in 1:nB
                tot += length(L[b])
            end
            tot == 0 && return (0, 0)
            p = rnd(tot)
            for b in 1:nB
                if p <= length(L[b])
                    return (b, p)
                end
                p -= length(L[b])
            end
            return (0, 0)
        end

        function perturb!(L::Vector{Vector{Int}})
            tabu = falses(max(nQ, 1))
            kind = rnd(5)
            if kind == 1 || kind == 2
                k = kind == 1 ? rnd(2) : 1 + rnd(3)
                for rep in 1:k
                    pb, pj = pick_pos(L)
                    pb == 0 && break
                    tabu[L[pb][pj]] = true
                    deleteat!(L[pb], pj)
                end
            elseif kind == 3
                ne = [b for b in 1:nB if !isempty(L[b])]
                if !isempty(ne)
                    eb = ne[rnd(length(ne))]
                    for q in L[eb]
                        tabu[q] = rnd(2) == 1
                    end
                    L[eb] = Int[]
                end
            else
                for rep in 1:(kind == 4 ? 1 : 2)
                    pb, pj = pick_pos(L)
                    pb == 0 && break
                    q = L[pb][pj]
                    opts = [b2 for b2 in 1:nB if b2 != pb && permitted[q, b2] && length(L[b2]) < nK]
                    if isempty(opts)
                        ob, oj = pick_pos(L)
                        if ob > 0 && ob != pb && permitted[q, ob] && permitted[L[ob][oj], pb]
                            q2 = L[ob][oj]
                            L[pb][pj] = q2; L[ob][oj] = q
                            if !isfinite(evalL(L, -Inf))
                                L[pb][pj] = q; L[ob][oj] = q2
                            end
                        end
                    else
                        b2 = opts[rnd(length(opts))]
                        deleteat!(L[pb], pj)
                        j2 = rnd(length(L[b2]) + 1)
                        insert!(L[b2], j2, q)
                        if !isfinite(evalL(L, -Inf))
                            deleteat!(L[b2], j2)
                            insert!(L[pb], pj, q)
                        end
                    end
                end
            end
            greedy_fill!(L, tabu)
            return nothing
        end

        function add_elite!(el::Vector{Tuple{Float64,Vector{Vector{Int}}}}, ek::Set{String}, v::Float64, L::Vector{Vector{Int}})
            isfinite(v) || return nothing
            key = string(L)
            key in ek && return nothing
            if length(el) < 10
                push!(el, (v, snap(L)))
                push!(ek, key)
            else
                wi = 1
                for i in 2:length(el)
                    if el[i][1] > el[wi][1]
                        wi = i
                    end
                end
                if v < el[wi][1]
                    delete!(ek, string(el[wi][2]))
                    el[wi] = (v, snap(L))
                    push!(ek, key)
                end
            end
            return nothing
        end

        function run_improvement()
            fsv = Dict{String,Float64}()
            for n in vnames
                val = get(feasible_solution, n, 0.0)
                fsv[n] = val isa Number ? Float64(val) : 0.0
            end
            v0 = Float64[fsv[n] for n in vnames]
            obj0 = objv(v0)
            L0 = lists_from_dict(fsv)
            cur = snap(L0)
            curv = local_search!(cur, evalL(cur), dl_search)
            best = snap(cur)
            bestv = curv
            elites = Tuple{Float64,Vector{Vector{Int}}}[]
            ekeys = Set{String}()
            add_elite!(elites, ekeys, curv, cur)
            it = 0; lastimp = 0; nacc = 0
            t0 = time()
            while time() < dl_search
                it += 1
                cand = snap(cur)
                perturb!(cand)
                cv = local_search!(cand, evalL(cand), dl_search)
                isfinite(cv) || continue
                add_elite!(elites, ekeys, cv, cand)
                if cv < bestv - 1e-9
                    best = snap(cand); bestv = cv; lastimp = it
                end
                frac = (time() - t0) / max(dl_search - t0, 1e-6)
                T = 0.02 * max(isfinite(bestv) ? abs(bestv) : 1.0, 1.0) * max(0.02, 1.0 - frac)
                if !isfinite(curv) || cv < curv - 1e-9 || rndf() < exp(-(cv - curv) / T)
                    cur = cand; curv = cv; nacc += 1
                end
                if it - lastimp > 80
                    cur = snap(best); curv = bestv; lastimp = it
                end
            end
            bestobj = obj0
            outv = fsv
            src = "input"
            sort!(elites, by = e -> e[1])
            npol = 0
            for e in elites
                time() > dl_total && break
                Le = snap(e[2])
                okx, sx, u1, u2 = sched(Le)
                okx || continue
                vb0 = build_vec(Le, sx)
                ob0 = objv(vb0)
                vc, sc = compact(Le, sx, fastobj(Le, sx))
                polish!(Le, sc, dl_total)
                npol += 1
                vb = build_vec(Le, sc)
                ob = objv(vb)
                if ob < bestobj - 1e-9 && ob <= ob0 + 1e-9 && full_feasible(vb)
                    bestobj = ob; outv = Dict{String,Float64}(vnames[i] => vb[i] for i in 1:nV); src = "polished"
                elseif ob0 < bestobj - 1e-9 && full_feasible(vb0)
                    bestobj = ob0; outv = Dict{String,Float64}(vnames[i] => vb0[i] for i in 1:nV); src = "search"
                end
            end
            diag = Dict{String,Any}("obj_in" => obj0, "obj_out" => bestobj, "iterations" => it, "accepted" => nacc, "n_elite" => length(elites), "n_polished" => npol, "source" => src, "search_best" => (isfinite(bestv) ? bestv : -1.0))
            return (outv, diag)
        end
        outv, dg = run_improvement()
        return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => dg)
    catch err
        vars0 = Dict{String,Float64}()
        for n in vnames0
            val = get(feasible_solution, n, 0.0)
            vars0[n] = val isa Number ? Float64(val) : 0.0
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars0, "diagnostics" => Dict{String,Any}("error" => first(sprint(showerror, err), 200)))
    end
end