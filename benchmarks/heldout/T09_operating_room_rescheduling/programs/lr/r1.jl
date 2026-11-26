function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    Tb = 30.0
    try
        Tb = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        Tb = 30.0
    end
    function impl()
        m = lr.original.model
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        allv = all_variables(m)
        nv = length(allv)
        vname = String[name(v) for v in allv]
        vidx = Dict{VariableRef,Int}()
        name2i = Dict{String,Int}()
        for i in 1:nv
            vidx[allv[i]] = i
            name2i[vname[i]] = i
        end
        vi(nm::String) = get(name2i, nm, 0)
        function pack(vals::Vector{Float64}, diag::Dict{String,Any})
            out = Dict{String,Float64}()
            for nm in lr.original.variable_names
                i = get(name2i, nm, 0)
                out[nm] = i > 0 ? vals[i] : 0.0
            end
            return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => diag)
        end
        function parse_ints(str::AbstractString, n::Int)
            parts = split(str, "_")
            length(parts) == n || return Int[]
            res = Int[]
            for p in parts
                v = tryparse(Int, p)
                v === nothing && return Int[]
                push!(res, v)
            end
            return res
        end
        xl = NTuple{4,Int}[]
        zpairs = NTuple{3,Int}[]
        for i in 1:nv
            nm = vname[i]
            if startswith(nm, "x_")
                r = parse_ints(nm[3:end], 3)
                length(r) == 3 && push!(xl, (r[1], r[2], r[3], i))
            elseif startswith(nm, "z_")
                r = parse_ints(nm[3:end], 2)
                length(r) == 2 && push!(zpairs, (r[1], r[2], i))
            end
        end
        sort!(zpairs)
        isempty(xl) && return nothing
        nQ = maximum(t[1] for t in xl)
        nB = maximum(t[2] for t in xl)
        nK = maximum(t[3] for t in xl)
        xid = zeros(Int, nQ, nB, nK)
        xq = zeros(Int, nv)
        xb = zeros(Int, nv)
        for t in xl
            xid[t[1], t[2], t[3]] = t[4]
            xq[t[4]] = t[1]
            xb[t[4]] = t[2]
        end
        sid = [vi("s[$q]") for q in 1:nQ]
        gid = [vi("g[$q]") for q in 1:nQ]
        cPid = [vi("cPACU[$q]") for q in 1:nQ]
        nSG = 0
        while vi("sS[$(nSG + 1)]") > 0
            nSG += 1
        end
        sSid = [vi("sS[$j]") for j in 1:nSG]
        eSid = [vi("eS[$j]") for j in 1:nSG]
        idid = [vi("i[$j]") for j in 1:nSG]
        cBid = [vi("cB[$b]") for b in 1:nB]
        oBid = [vi("oB[$b]") for b in 1:nB]
        nR = 0
        while vi("cR[$(nR + 1)]") > 0
            nR += 1
        end
        cRid = [vi("cR[$r]") for r in 1:nR]
        oRid = [vi("oR[$r]") for r in 1:nR]
        oPid = vi("oPACU")
        rI = Vector{Vector{Int}}()
        rC = Vector{Vector{Float64}}()
        rR = Float64[]
        rS = Int[]
        rowmap = Dict{String,Int}()
        bigm = Tuple{Any,Int}[]
        for (F, S) in list_of_constraint_types(m)
            F <: GenericAffExpr || continue
            ss = string(S)
            sense = occursin("LessThan", ss) ? 1 : (occursin("GreaterThan", ss) ? 2 : (occursin("EqualTo", ss) ? 3 : 0))
            sense == 0 && continue
            for cr in all_constraints(m, F, S)
                nm = name(cr)
                if startswith(nm, "c7_") || startswith(nm, "c8_") || startswith(nm, "c9_")
                    push!(bigm, (cr, sense))
                    continue
                end
                co = constraint_object(cr)
                f = co.func
                st = co.set
                rhs = sense == 1 ? Float64(st.upper) : (sense == 2 ? Float64(st.lower) : Float64(st.value))
                rhs -= Float64(f.constant)
                ids = Int[]
                cs = Float64[]
                for (v, c) in f.terms
                    push!(ids, vidx[v])
                    push!(cs, Float64(c))
                end
                push!(rI, ids); push!(rC, cs); push!(rR, rhs); push!(rS, sense)
                isempty(nm) || (rowmap[nm] = length(rR))
            end
        end
        rowof(nm::String) = get(rowmap, nm, 0)
        function rcoef(r::Int, i::Int)
            (r == 0 || i == 0) && return 0.0
            ids = rI[r]
            for t in eachindex(ids)
                ids[t] == i && return rC[r][t]
            end
            return 0.0
        end
        function xcoef(r::Int, q::Int, b::Int)
            r == 0 && return 0.0
            ids = rI[r]
            cs = rC[r]
            for t in eachindex(ids)
                i = ids[t]
                if xq[i] == q && (b == 0 || xb[i] == b) && cs[t] != 0.0
                    return cs[t]
                end
            end
            return 0.0
        end
        allowed = falses(nQ, nB)
        for q in 1:nQ, b in 1:nB
            allowed[q, b] = rowof("c2_$(b)_$(q)") > 0 ? true : (rowof("c3_$(b)_$(q)") > 0 ? false : true)
        end
        D = zeros(nQ)
        for q in 1:nQ
            for b in 1:nB
                allowed[q, b] || continue
                r = rowof("c15_$(b)_$(q)_1")
                cb = rcoef(r, cBid[b])
                if r > 0 && cb != 0.0
                    D[q] = -xcoef(r, q, b) / cb
                    break
                end
            end
        end
        S_B = zeros(nB)
        E_B = fill(1e12, nB)
        OB = fill(1e12, nB)
        for b in 1:nB
            for q in 1:nQ
                allowed[q, b] || continue
                r = rowof("c6_$(b)_$(q)")
                cs = rcoef(r, sid[q])
                if r > 0 && cs != 0.0
                    S_B[b] = -xcoef(r, q, b) / cs
                    break
                end
            end
            r = rowof("c16_$(b)")
            c = rcoef(r, oBid[b])
            c != 0.0 && (E_B[b] = -rR[r] / c)
            r = rowof("c17_$(b)")
            c = rcoef(r, oBid[b])
            c != 0.0 && (OB[b] = rR[r] / c)
        end
        cRrev = Dict{Int,Int}()
        for r in 1:nR
            cRid[r] > 0 && (cRrev[cRid[r]] = r)
        end
        roomof = zeros(Int, nB)
        for b in 1:nB
            for q in 1:nQ
                allowed[q, b] || continue
                r = rowof("c18_$(b)_$(q)_1")
                r == 0 && continue
                for i in rI[r]
                    if haskey(cRrev, i)
                        roomof[b] = cRrev[i]
                        break
                    end
                end
                roomof[b] > 0 && break
            end
        end
        E_R = fill(1e12, nR)
        OR = fill(1e12, nR)
        for r in 1:nR
            rr = rowof("c19_$(r)")
            c = rcoef(rr, oRid[r])
            c != 0.0 && (E_R[r] = -rR[rr] / c)
            rr = rowof("c20_$(r)")
            c = rcoef(rr, oRid[r])
            c != 0.0 && (OR[r] = rR[rr] / c)
        end
        E_P = 1e12
        OP = 1e12
        rp = rowof("c22_1")
        cpc = rcoef(rp, oPid)
        cpc != 0.0 && (E_P = -rR[rp] / cpc)
        rp = rowof("c23")
        cpc = rcoef(rp, oPid)
        cpc != 0.0 && (OP = rR[rp] / cpc)
        PD = zeros(nQ)
        for q in 1:nQ
            r = rowof("c21_$(q)")
            c = rcoef(r, cPid[q])
            c != 0.0 && (PD[q] = -xcoef(r, q, 0) / c)
        end
        surg = zeros(Int, nQ)
        Tpre = zeros(nQ)
        TOS = zeros(nQ)
        TpO = zeros(nQ)
        Sold = zeros(nQ)
        for sg in 1:nSG, q in 1:nQ
            r = rowof("c12_$(sg)_$(q)")
            r == 0 && continue
            surg[q] = sg
            c = rcoef(r, sSid[sg])
            c == 0.0 && (c = 1.0)
            Tpre[q] = (rR[r] - xcoef(r, q, 0)) / c
            r2 = rowof("c13_$(sg)_$(q)")
            c2 = rcoef(r2, eSid[sg])
            c2 != 0.0 && (TpO[q] = -xcoef(r2, q, 0) / c2)
        end
        sgP = [Int[] for _ in 1:nSG]
        for q in 1:nQ
            surg[q] > 0 && push!(sgP[surg[q]], q)
        end
        for sg in 1:nSG
            r = rowof("c14_$(sg)")
            c = rcoef(r, idid[sg])
            c == 0.0 && continue
            for q in sgP[sg]
                TOS[q] = xcoef(r, q, 0) / c
            end
        end
        for q in 1:nQ
            gid[q] > 0 || continue
            r = rowof("c11_$(q)")
            c = rcoef(r, gid[q])
            c != 0.0 && (Sold[q] = xcoef(r, q, 0) / c)
        end
        rcap(b::Int) = roomof[b] > 0 ? E_R[roomof[b]] + OR[roomof[b]] : 1e12
        capS = fill(1e12, nQ)
        for q in 1:nQ
            for b in 1:nB
                allowed[q, b] || continue
                capS[q] = min(capS[q], E_B[b] + OB[b], rcap(b))
            end
            capS[q] = min(capS[q], E_P + OP - PD[q])
        end
        latest = fill(-1e12, nQ, nB)
        for q in 1:nQ
            r = rowof("c10_$(q)")
            cs = rcoef(r, sid[q])
            for b in 1:nB
                allowed[q, b] || continue
                l = cs != 0.0 ? -xcoef(r, q, b) / cs : E_B[b] - D[q]
                latest[q, b] = min(l, capS[q], E_B[b] + OB[b] - D[q], rcap(b) - D[q])
            end
        end
        of = objective_function(m)
        objc = zeros(nv)
        objconst = sgn * Float64(of.constant)
        for (v, c) in of.terms
            objc[vidx[v]] += sgn * Float64(c)
        end
        Uw = fill(-Inf, nQ)
        for q in 1:nQ, b in 1:nB
            if allowed[q, b] && xid[q, b, 1] > 0
                Uw[q] = max(Uw[q], -objc[xid[q, b, 1]])
            end
        end
        vbuf = zeros(nv)
        function schedule(seq::Vector{Vector{Int}})
            s = zeros(nQ)
            ptr = ones(Int, nB)
            ready = copy(S_B)
            ints = [NTuple{2,Float64}[] for _ in 1:nSG]
            while true
                bsel = 0
                bt = Inf
                for b in 1:nB
                    if ptr[b] <= length(seq[b]) && ready[b] < bt
                        bt = ready[b]
                        bsel = b
                    end
                end
                bsel == 0 && break
                q = seq[bsel][ptr[bsel]]
                st = max(ready[bsel], S_B[bsel])
                sg = surg[q]
                if sg > 0
                    a = st + Tpre[q]
                    L = TOS[q]
                    changed = true
                    while changed
                        changed = false
                        for iv in ints[sg]
                            if a < iv[2] - 1e-9 && a + L > iv[1] + 1e-9
                                a = iv[2]
                                changed = true
                            end
                        end
                    end
                    st = max(st, a - Tpre[q])
                end
                if st > latest[q, bsel] + 1e-9
                    return (false, s, bsel, ptr[bsel])
                end
                s[q] = st
                sg > 0 && push!(ints[sg], (st + Tpre[q], st + Tpre[q] + TOS[q]))
                ready[bsel] = st + D[q]
                ptr[bsel] += 1
            end
            return (true, s, 0, 0)
        end
        function sgcost(lst::Vector{Int}, q1::Int, sn::Float64, s::Vector{Float64}, sg::Int)
            sS = Inf
            eS = 0.0
            busy = 0.0
            for q in lst
                sq = q == q1 ? sn : s[q]
                sS = min(sS, sq + Tpre[q])
                eS = max(eS, sq + TpO[q])
                busy += TOS[q]
            end
            idl = max(0.0, eS - sS - busy)
            c = 0.0
            gid[q1] > 0 && (c += objc[gid[q1]] * max(0.0, sn - Sold[q1]))
            sid[q1] > 0 && (c += objc[sid[q1]] * sn)
            idid[sg] > 0 && (c += objc[idid[sg]] * idl)
            sSid[sg] > 0 && (c += objc[sSid[sg]] * sS)
            eSid[sg] > 0 && (c += objc[eSid[sg]] * eS)
            return c
        end
        function idle_pass!(s::Vector{Float64}, seq::Vector{Vector{Int}})
            nSG == 0 && return nothing
            inb = zeros(Int, nQ)
            pos = zeros(Int, nQ)
            for b in 1:nB, k in eachindex(seq[b])
                inb[seq[b][k]] = b
                pos[seq[b][k]] = k
            end
            cBv = zeros(nB)
            for b in 1:nB
                c = 0.0
                for q in 1:nQ
                    allowed[q, b] || continue
                    sq = inb[q] > 0 ? s[q] : 0.0
                    c = max(c, sq + (inb[q] == b ? D[q] : 0.0))
                end
                cBv[b] = c
            end
            mcp = E_P
            for q in 1:nQ
                inb[q] > 0 && (mcp = max(mcp, s[q] + PD[q]))
            end
            for sg in 1:nSG
                lst = Int[]
                for q in sgP[sg]
                    inb[q] > 0 && push!(lst, q)
                end
                length(lst) < 2 && continue
                sort!(lst, by = q -> (s[q] + Tpre[q], q))
                q1 = lst[1]
                q2 = lst[2]
                b1 = inb[q1]
                ub = s[q2] + Tpre[q2] - TOS[q1] - Tpre[q1]
                ub = min(ub, latest[q1, b1])
                if pos[q1] < length(seq[b1])
                    ub = min(ub, s[seq[b1][pos[q1] + 1]] - D[q1])
                end
                for b in 1:nB
                    allowed[q1, b] || continue
                    ub = min(ub, cBv[b] - (b == b1 ? D[q1] : 0.0))
                end
                ub = min(ub, mcp - PD[q1])
                s1 = s[q1]
                ub <= s1 + 1e-7 && continue
                bestc = sgcost(lst, q1, s1, s, sg)
                bestsn = s1
                for sn in (ub, min(ub, max(s1, Sold[q1])))
                    cc = sgcost(lst, q1, sn, s, sg)
                    if cc < bestc - 1e-9
                        bestc = cc
                        bestsn = sn
                    end
                end
                s[q1] = bestsn
            end
            return nothing
        end
        function compute_vals!(vals::Vector{Float64}, seq::Vector{Vector{Int}}, s::Vector{Float64})
            fill!(vals, 0.0)
            inb = zeros(Int, nQ)
            ok = true
            for b in 1:nB
                length(seq[b]) > nK && return (false, Inf)
                for (k, q) in enumerate(seq[b])
                    vals[xid[q, b, k]] = 1.0
                    inb[q] = b
                end
            end
            sv = zeros(nQ)
            mcp = 0.0
            for q in 1:nQ
                sq = inb[q] > 0 ? max(0.0, s[q]) : 0.0
                sv[q] = sq
                sid[q] > 0 && (vals[sid[q]] = sq)
                if gid[q] > 0
                    vals[gid[q]] = inb[q] > 0 ? max(0.0, sq - Sold[q]) : 0.0
                end
                cp = inb[q] > 0 ? sq + PD[q] : 0.0
                cPid[q] > 0 && (vals[cPid[q]] = cp)
                mcp = max(mcp, cp)
            end
            op = max(0.0, mcp - E_P)
            op > OP + 1e-7 && (ok = false)
            oPid > 0 && (vals[oPid] = op)
            cBv = zeros(nB)
            for b in 1:nB
                c = 0.0
                for q in 1:nQ
                    allowed[q, b] || continue
                    c = max(c, sv[q] + (inb[q] == b ? D[q] : 0.0))
                end
                cBv[b] = c
                cBid[b] > 0 && (vals[cBid[b]] = c)
                ob = max(0.0, c - E_B[b])
                ob > OB[b] + 1e-7 && (ok = false)
                oBid[b] > 0 && (vals[oBid[b]] = ob)
            end
            for r in 1:nR
                c = 0.0
                for b in 1:nB
                    roomof[b] == r && (c = max(c, cBv[b]))
                end
                cRid[r] > 0 && (vals[cRid[r]] = c)
                orr = max(0.0, c - E_R[r])
                orr > OR[r] + 1e-7 && (ok = false)
                oRid[r] > 0 && (vals[oRid[r]] = orr)
            end
            for sg in 1:nSG
                sS = Inf
                eS = 0.0
                busy = 0.0
                has = false
                for q in sgP[sg]
                    inb[q] > 0 || continue
                    has = true
                    sS = min(sS, sv[q] + Tpre[q])
                    eS = max(eS, sv[q] + TpO[q])
                    busy += TOS[q]
                end
                if !has
                    sS = 0.0
                    eS = 0.0
                end
                sS = max(sS, 0.0)
                idl = max(0.0, eS - sS - busy)
                sSid[sg] > 0 && (vals[sSid[sg]] = sS)
                eSid[sg] > 0 && (vals[eSid[sg]] = eS)
                idid[sg] > 0 && (vals[idid[sg]] = idl)
            end
            for t in zpairs
                p = t[1]
                pp = t[2]
                (p <= nQ && pp <= nQ) || continue
                ap = sv[p] + Tpre[p]
                app = sv[pp] + Tpre[pp]
                vals[t[3]] = (ap < app || (ap == app && p < pp)) ? 1.0 : 0.0
            end
            obj = objconst
            for i in 1:nv
                obj += objc[i] * vals[i]
            end
            return (ok, obj)
        end
        function rowok(lhs::Float64, rhs::Float64, sense::Int)
            tol = 1e-6 + 1e-9 * abs(rhs)
            sense == 1 && return lhs <= rhs + tol
            sense == 2 && return lhs >= rhs - tol
            return abs(lhs - rhs) <= tol
        end
        function verify(vals::Vector{Float64})
            for r in eachindex(rR)
                ids = rI[r]
                cs = rC[r]
                lhs = 0.0
                for t in eachindex(ids)
                    lhs += cs[t] * vals[ids[t]]
                end
                rowok(lhs, rR[r], rS[r]) || return false
            end
            if length(bigm) <= 300000
                for (cr, sense) in bigm
                    co = constraint_object(cr)
                    f = co.func
                    st = co.set
                    rhs = sense == 1 ? Float64(st.upper) : (sense == 2 ? Float64(st.lower) : Float64(st.value))
                    rhs -= Float64(f.constant)
                    lhs = 0.0
                    for (v, c) in f.terms
                        lhs += Float64(c) * vals[vidx[v]]
                    end
                    rowok(lhs, rhs, sense) || return false
                end
            end
            for i in 1:nv
                vals[i] < -1e-9 && return false
            end
            return true
        end
        function decode_repair(seq0::Vector{Vector{Int}})
            seq = [copy(v) for v in seq0]
            nd = 0
            while true
                ok, s, fb, fp = schedule(seq)
                if ok
                    idle_pass!(s, seq)
                    vals = zeros(nv)
                    ok2, obj = compute_vals!(vals, seq, s)
                    tot = sum(length(v) for v in seq)
                    if ok2 || tot == 0
                        return (seq, vals, obj, nd, ok2)
                    end
                    bb = 0
                    bk = 0
                    bu = Inf
                    for b in 1:nB, k in eachindex(seq[b])
                        u = Uw[seq[b][k]]
                        if u <= bu
                            bu = u
                            bb = b
                            bk = k
                        end
                    end
                    deleteat!(seq[bb], bk)
                    nd += 1
                else
                    lst = seq[fb]
                    j = 1
                    bu = Inf
                    for t in 1:fp
                        u = Uw[lst[t]]
                        if u <= bu
                            bu = u
                            j = t
                        end
                    end
                    deleteat!(seq[fb], j)
                    nd += 1
                end
            end
        end
        tlim = t0 + max(0.5, 0.3 * Tb)
        function dict_to_vec(d)
            v = zeros(nv)
            d isa AbstractDict || return v
            for (k, x) in d
                i = get(name2i, string(k), 0)
                if i > 0 && x isa Real
                    v[i] = Float64(x)
                end
            end
            return v
        end
        function build_seq(lists)
            seq = Vector{Vector{Int}}(undef, nB)
            for b in 1:nB
                l = sort(lists[b])
                qs = Int[Int(t[4]) for t in l]
                while length(qs) > nK
                    j = 1
                    bu = Inf
                    for t in eachindex(qs)
                        if Uw[qs[t]] <= bu
                            bu = Uw[qs[t]]
                            j = t
                        end
                    end
                    deleteat!(qs, j)
                end
                seq[b] = qs
            end
            return seq
        end
        function seq_from_vec(val::Vector{Float64})
            lists = [NTuple{4,Float64}[] for _ in 1:nB]
            used = falses(nQ)
            for q in 1:nQ
                for b in 1:nB
                    (allowed[q, b] && !used[q]) || continue
                    for k in 1:nK
                        i = xid[q, b, k]
                        if i > 0 && val[i] > 0.5
                            used[q] = true
                            push!(lists[b], (sid[q] > 0 ? val[sid[q]] : 0.0, gid[q] > 0 ? Sold[q] : -1.0, Float64(k), Float64(q)))
                            break
                        end
                    end
                end
            end
            return build_seq(lists)
        end
        function seq_from_agg(val::Vector{Float64}, thr::Float64)
            lists = [NTuple{4,Float64}[] for _ in 1:nB]
            for q in 1:nQ
                Uw[q] == -Inf && continue
                bb = 0
                bm = 0.0
                for b in 1:nB
                    allowed[q, b] || continue
                    ms = 0.0
                    for k in 1:nK
                        xid[q, b, k] > 0 && (ms += val[xid[q, b, k]])
                    end
                    if ms > bm + 1e-12
                        bm = ms
                        bb = b
                    end
                end
                if bb > 0 && bm >= thr
                    ep = 0.0
                    for k in 1:nK
                        xid[q, bb, k] > 0 && (ep += k * val[xid[q, bb, k]])
                    end
                    sa = sid[q] > 0 ? val[sid[q]] / max(bm, 1e-9) : 0.0
                    push!(lists[bb], (sa, ep / bm, gid[q] > 0 ? Sold[q] : -1.0, Float64(q)))
                end
            end
            return build_seq(lists)
        end
        cands = Tuple{String,Vector{Vector{Int}}}[]
        seen = Set{String}()
        function addc(label::String, seq::Vector{Vector{Int}})
            key = join([join(v, ",") for v in seq], "|")
            key in seen && return nothing
            push!(seen, key)
            push!(cands, (label, seq))
            return nothing
        end
        cv = get(raw_data, "variables", nothing)
        if cv isa AbstractDict
            addc("current", seq_from_vec(dict_to_vec(cv)))
        end
        ag = get(raw_data, "aggregate_primal", nothing)
        if ag isa AbstractDict
            av = get(ag, "variables", nothing)
            if av isa AbstractDict
                avv = dict_to_vec(av)
                addc("agg_50", seq_from_agg(avv, 0.5))
                addc("agg_25", seq_from_agg(avv, 0.25))
                addc("agg_70", seq_from_agg(avv, 0.7))
            end
        end
        its = get(raw_data, "iterates", nothing)
        ncand = clamp(round(Int, 3 * Tb), 5, 150)
        if its isa AbstractVector
            cnt = 0
            for j in length(its):-1:1
                cnt >= ncand && break
                time() > tlim && break
                itj = its[j]
                itj isa AbstractDict || continue
                ivs = get(itj, "variables", nothing)
                ivs isa AbstractDict || continue
                addc("iter_" * string(get(itj, "iteration", j)), seq_from_vec(dict_to_vec(ivs)))
                cnt += 1
            end
        end
        isempty(cands) && addc("empty", [Int[] for _ in 1:nB])
        bestobj = Inf
        bestvals = zeros(nv)
        bestlab = ""
        bestdrop = 0
        bestn = 0
        found = false
        ndec = 0
        for (lab, sq) in cands
            if ndec > 0 && time() > tlim
                break
            end
            seq, vals, obj, nd, ok = decode_repair(sq)
            ndec += 1
            ok || continue
            if obj < bestobj - 1e-9
                bestobj = obj
                bestvals = vals
                bestlab = lab
                bestdrop = nd
                bestn = sum(length(v) for v in seq)
                found = true
            end
        end
        if !found || !verify(bestvals)
            seq, vals, obj, nd, ok = decode_repair([Int[] for _ in 1:nB])
            return pack(vals, Dict{String,Any}("winner" => "empty_fallback", "n_candidates" => length(cands)))
        end
        return pack(bestvals, Dict{String,Any}("winner" => bestlab, "n_dropped" => bestdrop, "n_candidates" => length(cands), "n_decoded" => ndec, "n_assigned" => bestn, "objective" => sgn * bestobj))
    end
    try
        res = impl()
        if res !== nothing
            return res
        end
    catch err
    end
    out = Dict{String,Float64}()
    for nm in lr.original.variable_names
        out[nm] = 0.0
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("winner" => "zero_fallback"))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    Tb = 30.0
    try
        Tb = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        Tb = 30.0
    end
    fsout = Dict{String,Float64}()
    for (k, v) in feasible_solution
        fsout[string(k)] = v isa Real ? Float64(v) : 0.0
    end
    keep = Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => Dict{String,Any}("improved" => false))
    function impl()
        m = lr.original.model
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        allv = all_variables(m)
        nv = length(allv)
        vname = String[name(v) for v in allv]
        vidx = Dict{VariableRef,Int}()
        name2i = Dict{String,Int}()
        for i in 1:nv
            vidx[allv[i]] = i
            name2i[vname[i]] = i
        end
        vi(nm::String) = get(name2i, nm, 0)
        function pack(vals::Vector{Float64}, diag::Dict{String,Any})
            out = Dict{String,Float64}()
            for nm in lr.original.variable_names
                i = get(name2i, nm, 0)
                out[nm] = i > 0 ? vals[i] : 0.0
            end
            return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => diag)
        end
        function parse_ints(str::AbstractString, n::Int)
            parts = split(str, "_")
            length(parts) == n || return Int[]
            res = Int[]
            for p in parts
                v = tryparse(Int, p)
                v === nothing && return Int[]
                push!(res, v)
            end
            return res
        end
        xl = NTuple{4,Int}[]
        zpairs = NTuple{3,Int}[]
        for i in 1:nv
            nm = vname[i]
            if startswith(nm, "x_")
                r = parse_ints(nm[3:end], 3)
                length(r) == 3 && push!(xl, (r[1], r[2], r[3], i))
            elseif startswith(nm, "z_")
                r = parse_ints(nm[3:end], 2)
                length(r) == 2 && push!(zpairs, (r[1], r[2], i))
            end
        end
        sort!(zpairs)
        isempty(xl) && return nothing
        nQ = maximum(t[1] for t in xl)
        nB = maximum(t[2] for t in xl)
        nK = maximum(t[3] for t in xl)
        xid = zeros(Int, nQ, nB, nK)
        xq = zeros(Int, nv)
        xb = zeros(Int, nv)
        for t in xl
            xid[t[1], t[2], t[3]] = t[4]
            xq[t[4]] = t[1]
            xb[t[4]] = t[2]
        end
        sid = [vi("s[$q]") for q in 1:nQ]
        gid = [vi("g[$q]") for q in 1:nQ]
        cPid = [vi("cPACU[$q]") for q in 1:nQ]
        nSG = 0
        while vi("sS[$(nSG + 1)]") > 0
            nSG += 1
        end
        sSid = [vi("sS[$j]") for j in 1:nSG]
        eSid = [vi("eS[$j]") for j in 1:nSG]
        idid = [vi("i[$j]") for j in 1:nSG]
        cBid = [vi("cB[$b]") for b in 1:nB]
        oBid = [vi("oB[$b]") for b in 1:nB]
        nR = 0
        while vi("cR[$(nR + 1)]") > 0
            nR += 1
        end
        cRid = [vi("cR[$r]") for r in 1:nR]
        oRid = [vi("oR[$r]") for r in 1:nR]
        oPid = vi("oPACU")
        rI = Vector{Vector{Int}}()
        rC = Vector{Vector{Float64}}()
        rR = Float64[]
        rS = Int[]
        rowmap = Dict{String,Int}()
        bigm = Tuple{Any,Int}[]
        for (F, S) in list_of_constraint_types(m)
            F <: GenericAffExpr || continue
            ss = string(S)
            sense = occursin("LessThan", ss) ? 1 : (occursin("GreaterThan", ss) ? 2 : (occursin("EqualTo", ss) ? 3 : 0))
            sense == 0 && continue
            for cr in all_constraints(m, F, S)
                nm = name(cr)
                if startswith(nm, "c7_") || startswith(nm, "c8_") || startswith(nm, "c9_")
                    push!(bigm, (cr, sense))
                    continue
                end
                co = constraint_object(cr)
                f = co.func
                st = co.set
                rhs = sense == 1 ? Float64(st.upper) : (sense == 2 ? Float64(st.lower) : Float64(st.value))
                rhs -= Float64(f.constant)
                ids = Int[]
                cs = Float64[]
                for (v, c) in f.terms
                    push!(ids, vidx[v])
                    push!(cs, Float64(c))
                end
                push!(rI, ids); push!(rC, cs); push!(rR, rhs); push!(rS, sense)
                isempty(nm) || (rowmap[nm] = length(rR))
            end
        end
        rowof(nm::String) = get(rowmap, nm, 0)
        function rcoef(r::Int, i::Int)
            (r == 0 || i == 0) && return 0.0
            ids = rI[r]
            for t in eachindex(ids)
                ids[t] == i && return rC[r][t]
            end
            return 0.0
        end
        function xcoef(r::Int, q::Int, b::Int)
            r == 0 && return 0.0
            ids = rI[r]
            cs = rC[r]
            for t in eachindex(ids)
                i = ids[t]
                if xq[i] == q && (b == 0 || xb[i] == b) && cs[t] != 0.0
                    return cs[t]
                end
            end
            return 0.0
        end
        allowed = falses(nQ, nB)
        for q in 1:nQ, b in 1:nB
            allowed[q, b] = rowof("c2_$(b)_$(q)") > 0 ? true : (rowof("c3_$(b)_$(q)") > 0 ? false : true)
        end
        D = zeros(nQ)
        for q in 1:nQ
            for b in 1:nB
                allowed[q, b] || continue
                r = rowof("c15_$(b)_$(q)_1")
                cb = rcoef(r, cBid[b])
                if r > 0 && cb != 0.0
                    D[q] = -xcoef(r, q, b) / cb
                    break
                end
            end
        end
        S_B = zeros(nB)
        E_B = fill(1e12, nB)
        OB = fill(1e12, nB)
        for b in 1:nB
            for q in 1:nQ
                allowed[q, b] || continue
                r = rowof("c6_$(b)_$(q)")
                cs = rcoef(r, sid[q])
                if r > 0 && cs != 0.0
                    S_B[b] = -xcoef(r, q, b) / cs
                    break
                end
            end
            r = rowof("c16_$(b)")
            c = rcoef(r, oBid[b])
            c != 0.0 && (E_B[b] = -rR[r] / c)
            r = rowof("c17_$(b)")
            c = rcoef(r, oBid[b])
            c != 0.0 && (OB[b] = rR[r] / c)
        end
        cRrev = Dict{Int,Int}()
        for r in 1:nR
            cRid[r] > 0 && (cRrev[cRid[r]] = r)
        end
        roomof = zeros(Int, nB)
        for b in 1:nB
            for q in 1:nQ
                allowed[q, b] || continue
                r = rowof("c18_$(b)_$(q)_1")
                r == 0 && continue
                for i in rI[r]
                    if haskey(cRrev, i)
                        roomof[b] = cRrev[i]
                        break
                    end
                end
                roomof[b] > 0 && break
            end
        end
        E_R = fill(1e12, nR)
        OR = fill(1e12, nR)
        for r in 1:nR
            rr = rowof("c19_$(r)")
            c = rcoef(rr, oRid[r])
            c != 0.0 && (E_R[r] = -rR[rr] / c)
            rr = rowof("c20_$(r)")
            c = rcoef(rr, oRid[r])
            c != 0.0 && (OR[r] = rR[rr] / c)
        end
        E_P = 1e12
        OP = 1e12
        rp = rowof("c22_1")
        cpc = rcoef(rp, oPid)
        cpc != 0.0 && (E_P = -rR[rp] / cpc)
        rp = rowof("c23")
        cpc = rcoef(rp, oPid)
        cpc != 0.0 && (OP = rR[rp] / cpc)
        PD = zeros(nQ)
        for q in 1:nQ
            r = rowof("c21_$(q)")
            c = rcoef(r, cPid[q])
            c != 0.0 && (PD[q] = -xcoef(r, q, 0) / c)
        end
        surg = zeros(Int, nQ)
        Tpre = zeros(nQ)
        TOS = zeros(nQ)
        TpO = zeros(nQ)
        Sold = zeros(nQ)
        for sg in 1:nSG, q in 1:nQ
            r = rowof("c12_$(sg)_$(q)")
            r == 0 && continue
            surg[q] = sg
            c = rcoef(r, sSid[sg])
            c == 0.0 && (c = 1.0)
            Tpre[q] = (rR[r] - xcoef(r, q, 0)) / c
            r2 = rowof("c13_$(sg)_$(q)")
            c2 = rcoef(r2, eSid[sg])
            c2 != 0.0 && (TpO[q] = -xcoef(r2, q, 0) / c2)
        end
        sgP = [Int[] for _ in 1:nSG]
        for q in 1:nQ
            surg[q] > 0 && push!(sgP[surg[q]], q)
        end
        for sg in 1:nSG
            r = rowof("c14_$(sg)")
            c = rcoef(r, idid[sg])
            c == 0.0 && continue
            for q in sgP[sg]
                TOS[q] = xcoef(r, q, 0) / c
            end
        end
        for q in 1:nQ
            gid[q] > 0 || continue
            r = rowof("c11_$(q)")
            c = rcoef(r, gid[q])
            c != 0.0 && (Sold[q] = xcoef(r, q, 0) / c)
        end
        rcap(b::Int) = roomof[b] > 0 ? E_R[roomof[b]] + OR[roomof[b]] : 1e12
        capS = fill(1e12, nQ)
        for q in 1:nQ
            for b in 1:nB
                allowed[q, b] || continue
                capS[q] = min(capS[q], E_B[b] + OB[b], rcap(b))
            end
            capS[q] = min(capS[q], E_P + OP - PD[q])
        end
        latest = fill(-1e12, nQ, nB)
        for q in 1:nQ
            r = rowof("c10_$(q)")
            cs = rcoef(r, sid[q])
            for b in 1:nB
                allowed[q, b] || continue
                l = cs != 0.0 ? -xcoef(r, q, b) / cs : E_B[b] - D[q]
                latest[q, b] = min(l, capS[q], E_B[b] + OB[b] - D[q], rcap(b) - D[q])
            end
        end
        of = objective_function(m)
        objc = zeros(nv)
        objconst = sgn * Float64(of.constant)
        for (v, c) in of.terms
            objc[vidx[v]] += sgn * Float64(c)
        end
        Uw = fill(-Inf, nQ)
        for q in 1:nQ, b in 1:nB
            if allowed[q, b] && xid[q, b, 1] > 0
                Uw[q] = max(Uw[q], -objc[xid[q, b, 1]])
            end
        end
        vbuf = zeros(nv)
        function schedule(seq::Vector{Vector{Int}})
            s = zeros(nQ)
            ptr = ones(Int, nB)
            ready = copy(S_B)
            ints = [NTuple{2,Float64}[] for _ in 1:nSG]
            while true
                bsel = 0
                bt = Inf
                for b in 1:nB
                    if ptr[b] <= length(seq[b]) && ready[b] < bt
                        bt = ready[b]
                        bsel = b
                    end
                end
                bsel == 0 && break
                q = seq[bsel][ptr[bsel]]
                st = max(ready[bsel], S_B[bsel])
                sg = surg[q]
                if sg > 0
                    a = st + Tpre[q]
                    L = TOS[q]
                    changed = true
                    while changed
                        changed = false
                        for iv in ints[sg]
                            if a < iv[2] - 1e-9 && a + L > iv[1] + 1e-9
                                a = iv[2]
                                changed = true
                            end
                        end
                    end
                    st = max(st, a - Tpre[q])
                end
                if st > latest[q, bsel] + 1e-9
                    return (false, s, bsel, ptr[bsel])
                end
                s[q] = st
                sg > 0 && push!(ints[sg], (st + Tpre[q], st + Tpre[q] + TOS[q]))
                ready[bsel] = st + D[q]
                ptr[bsel] += 1
            end
            return (true, s, 0, 0)
        end
        function sgcost(lst::Vector{Int}, q1::Int, sn::Float64, s::Vector{Float64}, sg::Int)
            sS = Inf
            eS = 0.0
            busy = 0.0
            for q in lst
                sq = q == q1 ? sn : s[q]
                sS = min(sS, sq + Tpre[q])
                eS = max(eS, sq + TpO[q])
                busy += TOS[q]
            end
            idl = max(0.0, eS - sS - busy)
            c = 0.0
            gid[q1] > 0 && (c += objc[gid[q1]] * max(0.0, sn - Sold[q1]))
            sid[q1] > 0 && (c += objc[sid[q1]] * sn)
            idid[sg] > 0 && (c += objc[idid[sg]] * idl)
            sSid[sg] > 0 && (c += objc[sSid[sg]] * sS)
            eSid[sg] > 0 && (c += objc[eSid[sg]] * eS)
            return c
        end
        function idle_pass!(s::Vector{Float64}, seq::Vector{Vector{Int}})
            nSG == 0 && return nothing
            inb = zeros(Int, nQ)
            pos = zeros(Int, nQ)
            for b in 1:nB, k in eachindex(seq[b])
                inb[seq[b][k]] = b
                pos[seq[b][k]] = k
            end
            cBv = zeros(nB)
            for b in 1:nB
                c = 0.0
                for q in 1:nQ
                    allowed[q, b] || continue
                    sq = inb[q] > 0 ? s[q] : 0.0
                    c = max(c, sq + (inb[q] == b ? D[q] : 0.0))
                end
                cBv[b] = c
            end
            mcp = E_P
            for q in 1:nQ
                inb[q] > 0 && (mcp = max(mcp, s[q] + PD[q]))
            end
            for sg in 1:nSG
                lst = Int[]
                for q in sgP[sg]
                    inb[q] > 0 && push!(lst, q)
                end
                length(lst) < 2 && continue
                sort!(lst, by = q -> (s[q] + Tpre[q], q))
                q1 = lst[1]
                q2 = lst[2]
                b1 = inb[q1]
                ub = s[q2] + Tpre[q2] - TOS[q1] - Tpre[q1]
                ub = min(ub, latest[q1, b1])
                if pos[q1] < length(seq[b1])
                    ub = min(ub, s[seq[b1][pos[q1] + 1]] - D[q1])
                end
                for b in 1:nB
                    allowed[q1, b] || continue
                    ub = min(ub, cBv[b] - (b == b1 ? D[q1] : 0.0))
                end
                ub = min(ub, mcp - PD[q1])
                s1 = s[q1]
                ub <= s1 + 1e-7 && continue
                bestc = sgcost(lst, q1, s1, s, sg)
                bestsn = s1
                for sn in (ub, min(ub, max(s1, Sold[q1])))
                    cc = sgcost(lst, q1, sn, s, sg)
                    if cc < bestc - 1e-9
                        bestc = cc
                        bestsn = sn
                    end
                end
                s[q1] = bestsn
            end
            return nothing
        end
        function compute_vals!(vals::Vector{Float64}, seq::Vector{Vector{Int}}, s::Vector{Float64})
            fill!(vals, 0.0)
            inb = zeros(Int, nQ)
            ok = true
            for b in 1:nB
                length(seq[b]) > nK && return (false, Inf)
                for (k, q) in enumerate(seq[b])
                    vals[xid[q, b, k]] = 1.0
                    inb[q] = b
                end
            end
            sv = zeros(nQ)
            mcp = 0.0
            for q in 1:nQ
                sq = inb[q] > 0 ? max(0.0, s[q]) : 0.0
                sv[q] = sq
                sid[q] > 0 && (vals[sid[q]] = sq)
                if gid[q] > 0
                    vals[gid[q]] = inb[q] > 0 ? max(0.0, sq - Sold[q]) : 0.0
                end
                cp = inb[q] > 0 ? sq + PD[q] : 0.0
                cPid[q] > 0 && (vals[cPid[q]] = cp)
                mcp = max(mcp, cp)
            end
            op = max(0.0, mcp - E_P)
            op > OP + 1e-7 && (ok = false)
            oPid > 0 && (vals[oPid] = op)
            cBv = zeros(nB)
            for b in 1:nB
                c = 0.0
                for q in 1:nQ
                    allowed[q, b] || continue
                    c = max(c, sv[q] + (inb[q] == b ? D[q] : 0.0))
                end
                cBv[b] = c
                cBid[b] > 0 && (vals[cBid[b]] = c)
                ob = max(0.0, c - E_B[b])
                ob > OB[b] + 1e-7 && (ok = false)
                oBid[b] > 0 && (vals[oBid[b]] = ob)
            end
            for r in 1:nR
                c = 0.0
                for b in 1:nB
                    roomof[b] == r && (c = max(c, cBv[b]))
                end
                cRid[r] > 0 && (vals[cRid[r]] = c)
                orr = max(0.0, c - E_R[r])
                orr > OR[r] + 1e-7 && (ok = false)
                oRid[r] > 0 && (vals[oRid[r]] = orr)
            end
            for sg in 1:nSG
                sS = Inf
                eS = 0.0
                busy = 0.0
                has = false
                for q in sgP[sg]
                    inb[q] > 0 || continue
                    has = true
                    sS = min(sS, sv[q] + Tpre[q])
                    eS = max(eS, sv[q] + TpO[q])
                    busy += TOS[q]
                end
                if !has
                    sS = 0.0
                    eS = 0.0
                end
                sS = max(sS, 0.0)
                idl = max(0.0, eS - sS - busy)
                sSid[sg] > 0 && (vals[sSid[sg]] = sS)
                eSid[sg] > 0 && (vals[eSid[sg]] = eS)
                idid[sg] > 0 && (vals[idid[sg]] = idl)
            end
            for t in zpairs
                p = t[1]
                pp = t[2]
                (p <= nQ && pp <= nQ) || continue
                ap = sv[p] + Tpre[p]
                app = sv[pp] + Tpre[pp]
                vals[t[3]] = (ap < app || (ap == app && p < pp)) ? 1.0 : 0.0
            end
            obj = objconst
            for i in 1:nv
                obj += objc[i] * vals[i]
            end
            return (ok, obj)
        end
        function rowok(lhs::Float64, rhs::Float64, sense::Int)
            tol = 1e-6 + 1e-9 * abs(rhs)
            sense == 1 && return lhs <= rhs + tol
            sense == 2 && return lhs >= rhs - tol
            return abs(lhs - rhs) <= tol
        end
        function verify(vals::Vector{Float64})
            for r in eachindex(rR)
                ids = rI[r]
                cs = rC[r]
                lhs = 0.0
                for t in eachindex(ids)
                    lhs += cs[t] * vals[ids[t]]
                end
                rowok(lhs, rR[r], rS[r]) || return false
            end
            if length(bigm) <= 300000
                for (cr, sense) in bigm
                    co = constraint_object(cr)
                    f = co.func
                    st = co.set
                    rhs = sense == 1 ? Float64(st.upper) : (sense == 2 ? Float64(st.lower) : Float64(st.value))
                    rhs -= Float64(f.constant)
                    lhs = 0.0
                    for (v, c) in f.terms
                        lhs += Float64(c) * vals[vidx[v]]
                    end
                    rowok(lhs, rhs, sense) || return false
                end
            end
            for i in 1:nv
                vals[i] < -1e-9 && return false
            end
            return true
        end
        function decode_repair(seq0::Vector{Vector{Int}})
            seq = [copy(v) for v in seq0]
            nd = 0
            while true
                ok, s, fb, fp = schedule(seq)
                if ok
                    idle_pass!(s, seq)
                    vals = zeros(nv)
                    ok2, obj = compute_vals!(vals, seq, s)
                    tot = sum(length(v) for v in seq)
                    if ok2 || tot == 0
                        return (seq, vals, obj, nd, ok2)
                    end
                    bb = 0
                    bk = 0
                    bu = Inf
                    for b in 1:nB, k in eachindex(seq[b])
                        u = Uw[seq[b][k]]
                        if u <= bu
                            bu = u
                            bb = b
                            bk = k
                        end
                    end
                    deleteat!(seq[bb], bk)
                    nd += 1
                else
                    lst = seq[fb]
                    j = 1
                    bu = Inf
                    for t in 1:fp
                        u = Uw[lst[t]]
                        if u <= bu
                            bu = u
                            j = t
                        end
                    end
                    deleteat!(seq[fb], j)
                    nd += 1
                end
            end
        end
        deadline = t0 + 0.85 * Tb - 0.1
        fsget(nm::String) = get(fsout, nm, 0.0)
        fsobj = objconst
        for i in 1:nv
            fsobj += objc[i] * fsget(vname[i])
        end
        used = falses(nQ)
        lists = [Tuple{Int,Int}[] for _ in 1:nB]
        for q in 1:nQ, b in 1:nB, k in 1:nK
            i = xid[q, b, k]
            if i > 0 && !used[q] && allowed[q, b] && fsget(vname[i]) > 0.5
                used[q] = true
                push!(lists[b], (k, q))
            end
        end
        seq0 = [Int[t[2] for t in sort(l)] for l in lists]
        for b in 1:nB
            length(seq0[b]) > nK && (seq0[b] = seq0[b][1:nK])
        end
        sq0, v0, o0, nd0, ok0 = decode_repair(seq0)
        cur = sq0
        curobj = ok0 ? o0 : Inf
        best = [copy(v) for v in cur]
        bestobj = curobj
        tabu = zeros(Int, nQ)
        mv_obj = Ref(Inf)
        mv_seq = Ref{Vector{Vector{Int}}}([Int[] for _ in 1:nB])
        mv_have = Ref(false)
        mv_q1 = Ref(0)
        mv_q2 = Ref(0)
        stopf = Ref(false)
        nev = Ref(0)
        itr = Ref(0)
        bref = Ref(bestobj)
        function evalseq(c::Vector{Vector{Int}})
            ok, s, fb, fp = schedule(c)
            ok || return Inf
            idle_pass!(s, c)
            ok2, obj = compute_vals!(vbuf, c, s)
            return ok2 ? obj : Inf
        end
        function consider(c::Vector{Vector{Int}}, q1::Int, q2::Int)
            stopf[] && return nothing
            nev[] += 1
            if (nev[] & 15) == 0 && time() > deadline
                stopf[] = true
                return nothing
            end
            o = evalseq(c)
            o == Inf && return nothing
            istabu = tabu[q1] >= itr[] || (q2 > 0 && tabu[q2] >= itr[])
            if istabu && !(o < bref[] - 1e-9)
                return nothing
            end
            if o < mv_obj[] - 1e-12
                mv_obj[] = o
                mv_seq[] = c
                mv_have[] = true
                mv_q1[] = q1
                mv_q2[] = q2
            end
            return nothing
        end
        it = 0
        noimp = 0
        nimp = 0
        tenure0 = max(3, min(10, div(nQ, 4)))
        while ok0 && !stopf[] && time() < deadline
            it += 1
            itr[] = it
            mv_obj[] = Inf
            mv_have[] = false
            inb = zeros(Int, nQ)
            for b in 1:nB, q in cur[b]
                inb[q] = b
            end
            unas = Int[q for q in 1:nQ if inb[q] == 0 && Uw[q] > -Inf]
            for q in unas
                stopf[] && break
                for b in 1:nB
                    (allowed[q, b] && length(cur[b]) < nK) || continue
                    for p in 1:(length(cur[b]) + 1)
                        c = [copy(v) for v in cur]
                        insert!(c[b], p, q)
                        consider(c, q, 0)
                    end
                end
            end
            for b in 1:nB, k in eachindex(cur[b])
                stopf[] && break
                q = cur[b][k]
                for u in unas
                    allowed[u, b] || continue
                    c = [copy(v) for v in cur]
                    c[b][k] = u
                    consider(c, u, q)
                end
            end
            for b in 1:nB, k in eachindex(cur[b])
                stopf[] && break
                q = cur[b][k]
                for b2 in 1:nB
                    allowed[q, b2] || continue
                    if b2 == b
                        for p in eachindex(cur[b])
                            p == k && continue
                            c = [copy(v) for v in cur]
                            deleteat!(c[b], k)
                            insert!(c[b], p, q)
                            consider(c, q, 0)
                        end
                    elseif length(cur[b2]) < nK
                        for p in 1:(length(cur[b2]) + 1)
                            c = [copy(v) for v in cur]
                            deleteat!(c[b], k)
                            insert!(c[b2], p, q)
                            consider(c, q, 0)
                        end
                    end
                end
            end
            for b1 in 1:nB, b2 in (b1 + 1):nB
                stopf[] && break
                for k1 in eachindex(cur[b1]), k2 in eachindex(cur[b2])
                    q1 = cur[b1][k1]
                    q2 = cur[b2][k2]
                    (allowed[q1, b2] && allowed[q2, b1]) || continue
                    c = [copy(v) for v in cur]
                    c[b1][k1] = q2
                    c[b2][k2] = q1
                    consider(c, q1, q2)
                end
            end
            for b in 1:nB
                stopf[] && break
                L = length(cur[b])
                for k1 in 1:L, k2 in (k1 + 2):L
                    c = [copy(v) for v in cur]
                    tmp = c[b][k1]
                    c[b][k1] = c[b][k2]
                    c[b][k2] = tmp
                    consider(c, cur[b][k1], cur[b][k2])
                end
            end
            for b in 1:nB, k in eachindex(cur[b])
                stopf[] && break
                c = [copy(v) for v in cur]
                deleteat!(c[b], k)
                consider(c, cur[b][k], 0)
            end
            mv_have[] || break
            cur = mv_seq[]
            curobj = mv_obj[]
            ten = tenure0 + (it % 3)
            tabu[mv_q1[]] = it + ten
            mv_q2[] > 0 && (tabu[mv_q2[]] = it + ten)
            if curobj < bestobj - 1e-9
                best = [copy(v) for v in cur]
                bestobj = curobj
                bref[] = bestobj
                noimp = 0
                nimp += 1
            else
                noimp += 1
            end
            if noimp >= max(30, 2 * nQ)
                cur = [copy(v) for v in best]
                curobj = bestobj
                fill!(tabu, 0)
                noimp = 0
                tenure0 = tenure0 + 2 > max(4, div(nQ, 2)) ? 3 : tenure0 + 2
            end
        end
        ok, s, fb, fp = schedule(best)
        if ok
            idle_pass!(s, best)
            vals = zeros(nv)
            ok2, obj = compute_vals!(vals, best, s)
            if ok2 && obj < fsobj - 1e-7 && verify(vals)
                return pack(vals, Dict{String,Any}("improved" => true, "iterations" => it, "evals" => nev[], "n_improvements" => nimp, "objective" => sgn * obj, "start_objective" => sgn * fsobj))
            end
        end
        return nothing
    end
    try
        res = impl()
        if res !== nothing
            return res
        end
    catch err
    end
    return keep
end