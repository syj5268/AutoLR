function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = let bval = get(primal_cfg, "max_runtime_sec", 30.0)
        (bval isa Number && isfinite(bval) && bval > 0) ? Float64(bval) : 30.0
    end
    orig = lr.original
    model = orig.model
    vnames = String[string(s) for s in orig.variable_names]
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for k in 1:nv
        vidx[vnames[k]] = k
    end
    function gd_parse()
        lbv = fill(-Inf, nv); ubv = fill(Inf, nv); isint = falses(nv); objc = zeros(nv)
        for v in all_variables(model)
            k = get(vidx, name(v), 0)
            k == 0 && continue
            has_lower_bound(v) && (lbv[k] = Float64(lower_bound(v)))
            has_upper_bound(v) && (ubv[k] = Float64(upper_bound(v)))
            if is_binary(v)
                isint[k] = true
                lbv[k] = max(lbv[k], 0.0); ubv[k] = min(ubv[k], 1.0)
            elseif is_integer(v)
                isint[k] = true
            end
        end
        objconst = 0.0
        of = objective_function(model)
        if of isa GenericAffExpr
            objconst = Float64(of.constant)
            for (v, c) in of.terms
                k = get(vidx, name(v), 0)
                k > 0 && (objc[k] += Float64(c))
            end
        end
        vkind = zeros(Int, nv); vent = zeros(Int, nv); vopt = zeros(Int, nv)
        nN = 0; nP = 0; nE = 0
        for k in 1:nv
            parts = split(vnames[k], "_")
            if length(parts) == 2
                a = tryparse(Int, parts[2])
                a === nothing && continue
                t = parts[1]
                kd = t == "row" ? 1 : (t == "col" ? 2 : (t == "crow" ? 3 : (t == "ccol" ? 4 : (t == "drow" ? 6 : (t == "dcol" ? 7 : 0)))))
                (kd == 0 || a < 1) && continue
                vkind[k] = kd; vent[k] = a
                if kd <= 4
                    nN = max(nN, a)
                else
                    nE = max(nE, a)
                end
            elseif length(parts) == 3 && parts[1] == "z"
                a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
                (a === nothing || b === nothing) && continue
                (a < 1 || b < 1 || b > 4) && continue
                vkind[k] = 5; vent[k] = a; vopt[k] = b
                nP = max(nP, a)
            end
        end
        rowv = zeros(Int, nN); colv = zeros(Int, nN); crowv = zeros(Int, nN); ccolv = zeros(Int, nN)
        zv = zeros(Int, nP, 4); drowv = zeros(Int, nE); dcolv = zeros(Int, nE)
        for k in 1:nv
            kd = vkind[k]; a = vent[k]
            if kd == 1
                rowv[a] = k
            elseif kd == 2
                colv[a] = k
            elseif kd == 3
                crowv[a] = k
            elseif kd == 4
                ccolv[a] = k
            elseif kd == 5
                zv[a, vopt[k]] = k
            elseif kd == 6
                drowv[a] = k
            elseif kd == 7
                dcolv[a] = k
            end
        end
        arow = fill(NaN, nN); acol = fill(NaN, nN); clb = -Inf
        pI = zeros(Int, nP); pJ = zeros(Int, nP); gap = fill(Inf, nP, 4)
        eu = zeros(Int, nE); ev = zeros(Int, nE); mlb = fill(-Inf, nE)
        r1r = fill(-Inf, nE); r2r = fill(-Inf, nE); r1c = fill(-Inf, nE); r2c = fill(-Inf, nE)
        mindr = zeros(nE); mindc = zeros(nE); dubr = fill(Inf, nE); dubc = fill(Inf, nE)
        cidx = Vector{Vector{Int}}(); ccoef = Vector{Vector{Float64}}(); kslo = Float64[]; kshi = Float64[]
        for (F, S) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, S)
                co = constraint_object(cref)
                f = co.func; st = co.set
                lo = -Inf; hi = Inf
                if st isa MOI.GreaterThan
                    lo = Float64(st.lower)
                elseif st isa MOI.LessThan
                    hi = Float64(st.upper)
                elseif st isa MOI.EqualTo
                    lo = Float64(st.value); hi = lo
                elseif st isa MOI.Interval
                    lo = Float64(st.lower); hi = Float64(st.upper)
                else
                    continue
                end
                cst = Float64(f.constant); lo -= cst; hi -= cst
                ids = Int[]; cs = Float64[]
                for (v, c) in f.terms
                    k = get(vidx, name(v), 0)
                    k == 0 && continue
                    push!(ids, k); push!(cs, Float64(c))
                end
                push!(cidx, ids); push!(ccoef, cs); push!(kslo, lo); push!(kshi, hi)
                parts = split(name(cref), "_")
                isempty(parts) && continue
                tg = parts[1]
                n2 = length(parts) >= 2 ? tryparse(Int, parts[2]) : nothing
                n3 = length(parts) >= 3 ? tryparse(Int, parts[3]) : nothing
                if tg == "c3"
                    isfinite(lo) && (clb = lo)
                elseif (tg == "c1" || tg == "c2") && n2 !== nothing
                    want = tg == "c1" ? 1 : 2
                    for t in eachindex(ids)
                        k = ids[t]
                        if vkind[k] == want && abs(cs[t]) > 1e-12 && isfinite(lo) && 1 <= vent[k] <= nN
                            if want == 1
                                arow[vent[k]] = lo / cs[t]
                            else
                                acol[vent[k]] = lo / cs[t]
                            end
                        end
                    end
                elseif (tg == "c5" || tg == "c6") && n2 !== nothing && n3 !== nothing
                    p = n2; sd = n3
                    (1 <= p <= nP && (sd == 1 || sd == 2) && isfinite(lo)) || continue
                    want = tg == "c5" ? 1 : 2
                    cz = 0.0; ipos = 0; ineg = 0
                    for t in eachindex(ids)
                        k = ids[t]
                        if vkind[k] == want
                            if cs[t] > 0
                                ipos = vent[k]
                            elseif cs[t] < 0
                                ineg = vent[k]
                            end
                        elseif vkind[k] == 5
                            cz += cs[t]
                        end
                    end
                    (ipos == 0 || ineg == 0) && continue
                    gap[p, (want - 1) * 2 + sd] = lo - cz
                    if sd == 1
                        pI[p] = ineg; pJ[p] = ipos
                    else
                        pI[p] = ipos; pJ[p] = ineg
                    end
                elseif tg == "c9" && n2 !== nothing
                    (1 <= n2 <= nE && isfinite(lo)) && (mlb[n2] = lo)
                elseif (tg == "c10" || tg == "c11") && n2 !== nothing && n3 !== nothing
                    e = n2; sd = n3
                    (1 <= e <= nE && (sd == 1 || sd == 2) && isfinite(lo)) || continue
                    want = tg == "c10" ? 1 : 2
                    ipos = 0; ineg = 0
                    for t in eachindex(ids)
                        k = ids[t]
                        if vkind[k] == want
                            cs[t] > 0 ? (ipos = vent[k]) : (ineg = vent[k])
                        end
                    end
                    (ipos == 0 || ineg == 0) && continue
                    if sd == 1
                        eu[e] = ineg; ev[e] = ipos
                        if want == 1
                            r1r[e] = lo
                        else
                            r1c[e] = lo
                        end
                    else
                        eu[e] = ipos; ev[e] = ineg
                        if want == 1
                            r2r[e] = lo
                        else
                            r2c[e] = lo
                        end
                    end
                elseif (tg == "c12" || tg == "c13") && n2 !== nothing
                    e = n2
                    (1 <= e <= nE && isfinite(lo)) || continue
                    cz = 0.0
                    for t in eachindex(ids)
                        vkind[ids[t]] == 5 && (cz += cs[t])
                    end
                    if tg == "c12"
                        mindr[e] = max(mindr[e], lo - cz)
                    else
                        mindc[e] = max(mindc[e], lo - cz)
                    end
                elseif tg == "c14" && n2 !== nothing
                    (1 <= n2 <= nE && isfinite(hi)) && (dubr[n2] = min(dubr[n2], hi))
                elseif tg == "c15" && n2 !== nothing
                    (1 <= n2 <= nE && isfinite(hi)) && (dubc[n2] = min(dubc[n2], hi))
                end
            end
        end
        rlo = zeros(Int, nN); rhi = zeros(Int, nN); clo = zeros(Int, nN); chi = zeros(Int, nN)
        for i in 1:nN
            kr = rowv[i]; kc = colv[i]
            rlo[i] = (kr > 0 && isfinite(lbv[kr])) ? ceil(Int, lbv[kr] - 1e-9) : -1000
            rhi[i] = (kr > 0 && isfinite(ubv[kr])) ? floor(Int, ubv[kr] + 1e-9) : 1000
            clo[i] = (kc > 0 && isfinite(lbv[kc])) ? ceil(Int, lbv[kc] - 1e-9) : -1000
            chi[i] = (kc > 0 && isfinite(ubv[kc])) ? floor(Int, ubv[kc] + 1e-9) : 1000
            isfinite(arow[i]) || (arow[i] = (rlo[i] + rhi[i]) / 2)
            isfinite(acol[i]) || (acol[i] = (clo[i] + chi[i]) / 2)
        end
        wr = [drowv[e] > 0 ? objc[drowv[e]] : 0.0 for e in 1:nE]
        wc = [dcolv[e] > 0 ? objc[dcolv[e]] : 0.0 for e in 1:nE]
        cwr = [crowv[i] > 0 ? objc[crowv[i]] : 0.0 for i in 1:nN]
        cwc = [ccolv[i] > 0 ? objc[ccolv[i]] : 0.0 for i in 1:nN]
        minw = nN > 0 ? min(minimum(cwr), minimum(cwc)) : 0.0
        pairOf = Dict{Tuple{Int,Int},Int}()
        for p in 1:nP
            (pI[p] > 0 && pJ[p] > 0) && (pairOf[(min(pI[p], pJ[p]), max(pI[p], pJ[p]))] = p)
        end
        pe = zeros(Int, nE)
        for e in 1:nE
            if eu[e] > 0 && ev[e] > 0
                pe[e] = get(pairOf, (min(eu[e], ev[e]), max(eu[e], ev[e])), 0)
            end
        end
        pedges = [Int[] for _ in 1:nP]; e0 = Int[]
        for e in 1:nE
            pe[e] > 0 ? push!(pedges[pe[e]], e) : push!(e0, e)
        end
        incP = [Int[] for _ in 1:nN]; incE0 = [Int[] for _ in 1:nN]
        for p in 1:nP
            pI[p] > 0 && push!(incP[pI[p]], p)
            pJ[p] > 0 && push!(incP[pJ[p]], p)
        end
        for e in e0
            eu[e] > 0 && push!(incE0[eu[e]], e)
            (ev[e] > 0 && ev[e] != eu[e]) && push!(incE0[ev[e]], e)
        end
        valid = nN > 0 && all(y -> y > 0, rowv) && all(y -> y > 0, colv) && all(y -> y > 0, pI) && all(y -> y > 0, pJ) && all(y -> y > 0, eu) && all(y -> y > 0, ev) && all(i -> rlo[i] <= rhi[i] && clo[i] <= chi[i], 1:nN)
        return (ok = valid, N = nN, P = nP, E = nE, lbv = lbv, ubv = ubv, isint = isint, objc = objc, objconst = objconst,
                rowv = rowv, colv = colv, crowv = crowv, ccolv = ccolv, zv = zv, drowv = drowv, dcolv = dcolv,
                arow = arow, acol = acol, clb = clb, pI = pI, pJ = pJ, gap = gap, eu = eu, ev = ev, mlb = mlb,
                r1r = r1r, r2r = r2r, r1c = r1c, r2c = r2c, mindr = mindr, mindc = mindc, dubr = dubr, dubc = dubc,
                wr = wr, wc = wc, cwr = cwr, cwc = cwc, minw = minw, rlo = rlo, rhi = rhi, clo = clo, chi = chi,
                pedges = pedges, e0 = e0, incP = incP, incE0 = incE0, cidx = cidx, ccoef = ccoef, kslo = kslo, kshi = kshi)
    end
    D = gd_parse()
    function edge_cost(e::Int, R::Vector{Int}, C::Vector{Int}, k::Int)
        u = D.eu[e]; w = D.ev[e]
        Lr = max(0.0, D.r1r[e] - (R[w] - R[u]), D.r2r[e] - (R[u] - R[w]))
        Lc = max(0.0, D.r1c[e] - (C[w] - C[u]), D.r2c[e] - (C[u] - C[w]))
        if k == 1 || k == 2
            Lr = max(Lr, D.mindr[e])
        elseif k == 3 || k == 4
            Lc = max(Lc, D.mindc[e])
        end
        if Lr > D.dubr[e] + 1e-9 || Lc > D.dubc[e] + 1e-9
            return (Inf, Lr, Lc)
        end
        dd = D.mlb[e] - Lr - Lc
        if dd > 1e-12
            if D.wr[e] <= D.wc[e]
                a = max(0.0, min(dd, D.dubr[e] - Lr)); Lr += a; dd -= a
                b = max(0.0, min(dd, D.dubc[e] - Lc)); Lc += b; dd -= b
            else
                b = max(0.0, min(dd, D.dubc[e] - Lc)); Lc += b; dd -= b
                a = max(0.0, min(dd, D.dubr[e] - Lr)); Lr += a; dd -= a
            end
            if dd > 1e-9
                return (Inf, Lr, Lc)
            end
        end
        return (D.wr[e] * Lr + D.wc[e] * Lc, Lr, Lc)
    end
    function opt_sat(p::Int, k::Int, R::Vector{Int}, C::Vector{Int})
        D.zv[p, k] > 0 || return false
        g = D.gap[p, k]
        isfinite(g) || return false
        i = D.pI[p]; j = D.pJ[p]
        if k == 1
            return R[j] - R[i] >= g - 1e-9
        elseif k == 2
            return R[i] - R[j] >= g - 1e-9
        elseif k == 3
            return C[j] - C[i] >= g - 1e-9
        else
            return C[i] - C[j] >= g - 1e-9
        end
    end
    function pair_choice(p::Int, R::Vector{Int}, C::Vector{Int})
        bk = 0; bc = Inf
        ed = D.pedges[p]
        for k in 1:4
            opt_sat(p, k, R, C) || continue
            if isempty(ed)
                return (k, 0.0)
            end
            c = 0.0
            for e in ed
                c += edge_cost(e, R, C, k)[1]
            end
            if c < bc
                bc = c; bk = k
            end
        end
        return (bk, bc)
    end
    function anchor_term(R::Vector{Int}, C::Vector{Int})
        s = 0.0; dv = 0.0
        for i in 1:D.N
            a = abs(R[i] - D.arow[i]); b = abs(C[i] - D.acol[i])
            s += a + b; dv += D.cwr[i] * a + D.cwc[i] * b
        end
        if s < D.clb
            dv += (D.clb - s) * D.minw
        end
        return dv
    end
    function full_eval(R::Vector{Int}, C::Vector{Int})
        for i in 1:D.N
            if R[i] < D.rlo[i] || R[i] > D.rhi[i] || C[i] < D.clo[i] || C[i] > D.chi[i]
                return Inf
            end
        end
        tot = 0.0
        for p in 1:D.P
            k, c = pair_choice(p, R, C)
            k == 0 && return Inf
            tot += c
        end
        for e in D.e0
            c = edge_cost(e, R, C, 0)[1]
            isfinite(c) || return Inf
            tot += c
        end
        return tot + anchor_term(R, C) + D.objconst
    end
    function build_x(R::Vector{Int}, C::Vector{Int})
        xs = zeros(nv)
        for k in 1:nv
            val = 0.0
            if isfinite(D.lbv[k]) && val < D.lbv[k]
                val = D.lbv[k]
            end
            if isfinite(D.ubv[k]) && val > D.ubv[k]
                val = D.ubv[k]
            end
            if D.isint[k]
                val = ceil(val - 1e-9)
            end
            xs[k] = val
        end
        s = 0.0
        for i in 1:D.N
            xs[D.rowv[i]] = Float64(R[i]); xs[D.colv[i]] = Float64(C[i])
            a = abs(R[i] - D.arow[i]); b = abs(C[i] - D.acol[i]); s += a + b
            D.crowv[i] > 0 && (xs[D.crowv[i]] = a)
            D.ccolv[i] > 0 && (xs[D.ccolv[i]] = b)
        end
        if s < D.clb
            bi = 0; bw = Inf; bcol = false
            for i in 1:D.N
                if D.crowv[i] > 0 && D.cwr[i] < bw
                    bw = D.cwr[i]; bi = i; bcol = false
                end
                if D.ccolv[i] > 0 && D.cwc[i] < bw
                    bw = D.cwc[i]; bi = i; bcol = true
                end
            end
            if bi > 0
                kk = bcol ? D.ccolv[bi] : D.crowv[bi]
                xs[kk] += (D.clb - s) + 1e-7
            end
        end
        for p in 1:D.P
            k, _ = pair_choice(p, R, C)
            for kk in 1:4
                D.zv[p, kk] > 0 && (xs[D.zv[p, kk]] = (kk == k ? 1.0 : 0.0))
            end
            for e in D.pedges[p]
                _, lrv, lcv = edge_cost(e, R, C, k)
                D.drowv[e] > 0 && (xs[D.drowv[e]] = lrv)
                D.dcolv[e] > 0 && (xs[D.dcolv[e]] = lcv)
            end
        end
        for e in D.e0
            _, lrv, lcv = edge_cost(e, R, C, 0)
            D.drowv[e] > 0 && (xs[D.drowv[e]] = lrv)
            D.dcolv[e] > 0 && (xs[D.dcolv[e]] = lcv)
        end
        return xs
    end
    function check_x(xs::Vector{Float64})
        for k in 1:nv
            val = xs[k]
            isfinite(val) || return false
            (val < D.lbv[k] - 1e-6 || val > D.ubv[k] + 1e-6) && return false
            (D.isint[k] && abs(val - round(val)) > 1e-6) && return false
        end
        for q in eachindex(D.kslo)
            ids = D.cidx[q]; cs = D.ccoef[q]
            act = 0.0
            for t in eachindex(ids)
                act += cs[t] * xs[ids[t]]
            end
            tl = 1e-6 * max(1.0, abs(act))
            (act < D.kslo[q] - tl || act > D.kshi[q] + tl) && return false
        end
        return true
    end
    function x_obj(xs::Vector{Float64})
        tot = D.objconst
        for k in 1:nv
            tot += D.objc[k] * xs[k]
        end
        return tot
    end
    function nval(dct, key, dflt::Float64)
        if dct isa AbstractDict && haskey(dct, key)
            xv = dct[key]
            if xv isa Number && isfinite(xv)
                return Float64(xv)
            end
        end
        return dflt
    end
    function mkout(xs::Vector{Float64}, diag::Dict{String,Any})
        return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(vnames[k] => xs[k] for k in 1:nv), "diagnostics" => diag)
    end
    m_rv = haskey(raw_data, "variables") ? raw_data["variables"] : nothing
    function raw_fallback()
        xs = zeros(nv)
        for k in 1:nv
            val = nval(m_rv, vnames[k], 0.0)
            isfinite(D.lbv[k]) && (val = max(val, D.lbv[k]))
            isfinite(D.ubv[k]) && (val = min(val, D.ubv[k]))
            D.isint[k] && (val = round(val))
            xs[k] = val
        end
        return xs
    end
    function make_rank(pri::Vector{Float64}, tie::Vector{Float64})
        nn = D.N
        ordv = sort(collect(1:nn), by = i -> (pri[i], tie[i], i))
        rk = zeros(Int, nn)
        for r in 1:nn
            rk[ordv[r]] = r
        end
        return rk
    end
    function place_axis(rank::Vector{Int}, onrow, isrow::Bool)
        nn = D.N
        lo = isrow ? D.rlo : D.clo
        hi = isrow ? D.rhi : D.chi
        anc = isrow ? D.arow : D.acol
        ordv = zeros(Int, nn)
        for i in 1:nn
            ordv[rank[i]] = i
        end
        preds = [Tuple{Int,Int,Float64}[] for _ in 1:nn]
        succs = [Tuple{Int,Int,Float64}[] for _ in 1:nn]
        for p in 1:D.P
            onrow[p] == isrow || continue
            i = D.pI[p]; j = D.pJ[p]
            if rank[i] < rank[j]
                g = D.gap[p, isrow ? 1 : 3]
                isfinite(g) || continue
                push!(preds[j], (i, p, g)); push!(succs[i], (j, p, g))
            else
                g = D.gap[p, isrow ? 2 : 4]
                isfinite(g) || continue
                push!(preds[i], (j, p, g)); push!(succs[j], (i, p, g))
            end
        end
        early = zeros(Int, nn); bpv = zeros(Int, nn)
        for r in 1:nn
            j = ordv[r]; v = lo[j]; b = 0
            for (i, p, g) in preds[j]
                w = ceil(Int, early[i] + g - 1e-9)
                if w > v
                    v = w; b = p
                end
            end
            early[j] = v; bpv[j] = b
        end
        worst = 0; wv = 0
        for j in 1:nn
            ex = early[j] - hi[j]
            if ex > wv
                wv = ex; worst = j
            end
        end
        if worst > 0
            path = Int[]; jj = worst; guard = 0
            while bpv[jj] > 0 && guard <= nn
                p = bpv[jj]; push!(path, p)
                jj = D.pJ[p] == jj ? D.pI[p] : D.pJ[p]
                guard += 1
            end
            return (false, early, path)
        end
        late = zeros(Int, nn)
        for r in nn:-1:1
            i = ordv[r]; v = hi[i]
            for (j, p, g) in succs[i]
                w = floor(Int, late[j] - g + 1e-9)
                if w < v
                    v = w
                end
            end
            late[i] = v
        end
        pos = zeros(Int, nn)
        for r in 1:nn
            j = ordv[r]; lbb = lo[j]
            for (i, p, g) in preds[j]
                w = ceil(Int, pos[i] + g - 1e-9)
                if w > lbb
                    lbb = w
                end
            end
            pos[j] = min(max(round(Int, anc[j]), lbb), late[j])
        end
        return (true, pos, Int[])
    end
    function build_candidate(rankR::Vector{Int}, rankC::Vector{Int}, priR::Vector{Float64}, priC::Vector{Float64}, gamma::Float64, mu::Float64, fw::Float64, Z::Matrix{Float64}, lam::Matrix{Float64}, flippen::Float64)
        np_ = D.P
        onrow = falses(np_); sr = zeros(np_); sc = zeros(np_)
        for p in 1:np_
            i = D.pI[p]; j = D.pJ[p]
            kr = rankR[i] < rankR[j] ? 1 : 2
            kc = rankC[i] < rankC[j] ? 3 : 4
            gr = D.gap[p, kr]; gc = D.gap[p, kc]
            a = 0.0; b = 0.0
            for e in D.pedges[p]
                lr_ = max(D.mindr[e], isfinite(gr) ? gr : 0.0)
                lc_ = max(D.mindc[e], isfinite(gc) ? gc : 0.0)
                mw = min(D.wr[e], D.wc[e])
                a += D.wr[e] * lr_ + mw * max(0.0, D.mlb[e] - lr_)
                b += D.wc[e] * lc_ + mw * max(0.0, D.mlb[e] - lc_)
            end
            isfinite(gr) && (a += fw * max(0.0, gr - abs(priR[j] - priR[i])))
            isfinite(gc) && (b += fw * max(0.0, gc - abs(priC[j] - priC[i])))
            isfinite(gc) && (b += mu * lam[p, kc] * gc)
            a -= gamma * Z[p, kr]; b -= gamma * Z[p, kc]
            (isfinite(gr) && D.zv[p, kr] > 0) || (a = Inf)
            (isfinite(gc) && D.zv[p, kc] > 0) || (b = Inf)
            sr[p] = a; sc[p] = b
            onrow[p] = a <= b
        end
        flips = zeros(Int, np_)
        for it in 1:(4 * np_ + 20)
            okR, posR, pathR = place_axis(rankR, onrow, true)
            okC, posC, pathC = place_axis(rankC, onrow, false)
            if okR && okC
                return (posR, posC)
            end
            fromRow = !okR
            path = fromRow ? pathR : pathC
            bp = 0; bd = Inf
            for p in path
                tgt = fromRow ? sc[p] : sr[p]
                isfinite(tgt) || continue
                d = tgt - (fromRow ? sr[p] : sc[p]) + flips[p] * flippen
                if d < bd
                    bd = d; bp = p
                end
            end
            bp == 0 && return nothing
            onrow[bp] = !onrow[bp]; flips[bp] += 1
        end
        return nothing
    end
    function grid_layout(rk::Vector{Int})
        nn = D.N
        m = max(1, ceil(Int, sqrt(nn)))
        gR = 1.0; gC = 1.0
        for p in 1:D.P
            for kk in 1:2
                g = D.gap[p, kk]; isfinite(g) && (gR = max(gR, g))
            end
            for kk in 3:4
                g = D.gap[p, kk]; isfinite(g) && (gC = max(gC, g))
            end
        end
        ordv = zeros(Int, nn)
        for i in 1:nn
            ordv[rk[i]] = i
        end
        sR = ceil(Int, gR - 1e-9); sC = ceil(Int, gC - 1e-9)
        spanR = div(nn - 1, m) * sR; spanC = (min(nn, m) - 1) * sC
        loR = maximum(D.rlo); hiR = minimum(D.rhi) - spanR
        loC = maximum(D.clo); hiC = minimum(D.chi) - spanC
        tR = round(Int, sum(D.arow) / nn - spanR / 2); tC = round(Int, sum(D.acol) / nn - spanC / 2)
        bR = hiR >= loR ? min(max(tR, loR), hiR) : loR
        bC = hiC >= loC ? min(max(tC, loC), hiC) : loC
        R = zeros(Int, nn); C = zeros(Int, nn)
        for r in 1:nn
            i = ordv[r]; q = r - 1
            R[i] = bR + div(q, m) * sR
            C[i] = bC + rem(q, m) * sC
        end
        return (R, C)
    end
    if !D.ok
        return mkout(raw_fallback(), Dict{String,Any}("note" => "parse_failed"))
    end
    NN = D.N; PP = D.P
    m_agg = haskey(raw_data, "aggregate_primal") ? raw_data["aggregate_primal"] : nothing
    m_aggv = (m_agg isa AbstractDict && haskey(m_agg, "variables")) ? m_agg["variables"] : nothing
    m_has_rv = m_rv isa AbstractDict && !isempty(m_rv)
    m_has_agg = m_aggv isa AbstractDict && !isempty(m_aggv)
    m_rawR = [nval(m_rv, vnames[D.rowv[i]], D.arow[i]) for i in 1:NN]
    m_rawC = [nval(m_rv, vnames[D.colv[i]], D.acol[i]) for i in 1:NN]
    m_aggR = [nval(m_aggv, vnames[D.rowv[i]], m_rawR[i]) for i in 1:NN]
    m_aggC = [nval(m_aggv, vnames[D.colv[i]], m_rawC[i]) for i in 1:NN]
    m_rawZ = zeros(PP, 4); m_aggZ = zeros(PP, 4)
    for p in 1:PP, kk in 1:4
        if D.zv[p, kk] > 0
            m_rawZ[p, kk] = nval(m_rv, vnames[D.zv[p, kk]], 0.0)
            m_aggZ[p, kk] = nval(m_aggv, vnames[D.zv[p, kk]], 0.0)
        end
    end
    m_itR = zeros(NN); m_itC = zeros(NN); m_itZ = zeros(PP, 4); m_have_it = false
    m_its = haskey(raw_data, "iterates") ? raw_data["iterates"] : nothing
    if m_its isa AbstractVector && !isempty(m_its)
        m_T = length(m_its)
        m_lv = Float64[nval(m_its[t], "lagrangian_value", -1e300) for t in 1:m_T]
        m_ordit = sortperm(m_lv)
        m_w = zeros(m_T)
        for r in 1:m_T
            m_w[m_ordit[r]] = Float64(r)
        end
        m_wsum = 0.0
        for t in 1:m_T
            m_itv = (m_its[t] isa AbstractDict && haskey(m_its[t], "variables")) ? m_its[t]["variables"] : nothing
            m_itv isa AbstractDict || continue
            m_wsum += m_w[t]
            for i in 1:NN
                m_itR[i] += m_w[t] * nval(m_itv, vnames[D.rowv[i]], 0.0)
                m_itC[i] += m_w[t] * nval(m_itv, vnames[D.colv[i]], 0.0)
            end
            for p in 1:PP, kk in 1:4
                D.zv[p, kk] > 0 && (m_itZ[p, kk] += m_w[t] * nval(m_itv, vnames[D.zv[p, kk]], 0.0))
            end
        end
        if m_wsum > 0
            m_itR ./= m_wsum; m_itC ./= m_wsum; m_itZ ./= m_wsum
            m_have_it = true
        end
    end
    m_lam = zeros(PP, 4)
    m_duals = haskey(raw_data, "dual_variables") ? raw_data["dual_variables"] : nothing
    if m_duals isa AbstractVector
        m_rd = lr.relaxed_data
        for q in 1:min(length(m_rd), length(m_duals))
            m_dq = m_duals[q]
            (m_dq isa Number && isfinite(m_dq)) || continue
            m_parts = split(string(m_rd[q].name), "_")
            if length(m_parts) == 3 && m_parts[1] == "c6"
                m_pq = tryparse(Int, m_parts[2]); m_sq = tryparse(Int, m_parts[3])
                if m_pq !== nothing && m_sq !== nothing && 1 <= m_pq <= PP && 1 <= m_sq <= 2
                    m_lam[m_pq, 2 + m_sq] = abs(Float64(m_dq))
                end
            end
        end
    end
    m_tieR = m_have_it ? m_itR : m_aggR
    m_tieC = m_have_it ? m_itC : m_aggC
    m_combos = NTuple{4,Vector{Float64}}[]
    m_has_rv && m_has_agg && push!(m_combos, (m_rawR, m_aggC, m_tieR, m_tieC))
    m_has_agg && push!(m_combos, (m_aggR, m_aggC, m_tieR, m_tieC))
    m_has_rv && push!(m_combos, (m_rawR, m_rawC, m_tieR, m_tieC))
    m_have_it && push!(m_combos, (m_itR, m_itC, m_aggR, m_aggC))
    isempty(m_combos) && push!(m_combos, (copy(D.arow), copy(D.acol), copy(D.arow), copy(D.acol)))
    m_avgw = D.E > 0 ? sum((D.wr[e] + D.wc[e]) / 2 for e in 1:D.E) / D.E : 1.0
    m_fg = Float64[D.gap[p, kk] for p in 1:PP for kk in 1:4 if isfinite(D.gap[p, kk])]
    m_gmean = isempty(m_fg) ? 1.0 : sum(m_fg) / length(m_fg)
    m_cwavg = sum((D.cwr[i] + D.cwc[i]) / 2 for i in 1:NN) / NN
    m_G = m_avgw * m_gmean
    m_Zp = m_has_agg ? m_aggZ : m_rawZ
    m_params = Tuple{Float64,Float64,Float64,Matrix{Float64}}[(0.0, 1.0, m_cwavg, m_Zp), (m_G, 1.0, m_cwavg, m_Zp), (m_G, 1.0, m_cwavg, m_rawZ), (0.0, 1.0, 0.1 * m_avgw, m_Zp), (0.0, 0.0, m_cwavg, m_Zp)]
    m_have_it && push!(m_params, (m_G, 1.0, m_cwavg, m_itZ))
    m_cands = Tuple{Float64,Vector{Int},Vector{Int},String}[]
    for ci in eachindex(m_combos)
        cb = m_combos[ci]
        rkR = make_rank(cb[1], cb[3]); rkC = make_rank(cb[2], cb[4])
        for pidx in eachindex(m_params)
            time() - t_start > 0.35 * budget && break
            prm = m_params[pidx]
            res = build_candidate(rkR, rkC, cb[1], cb[2], prm[1], prm[2], prm[3], prm[4], m_lam, m_G + 1.0)
            res === nothing && continue
            vv = full_eval(res[1], res[2])
            isfinite(vv) && push!(m_cands, (vv, res[1], res[2], string("o", ci, "p", pidx)))
        end
        gl = grid_layout(rkR)
        vg = full_eval(gl[1], gl[2])
        isfinite(vg) && push!(m_cands, (vg, gl[1], gl[2], string("g", ci)))
    end
    sort!(m_cands, by = c -> (c[1], c[4]))
    for cnd in m_cands
        m_xs = build_x(cnd[2], cnd[3])
        if check_x(m_xs)
            return mkout(m_xs, Dict{String,Any}("source" => cnd[4], "n_candidates" => length(m_cands), "objective" => x_obj(m_xs)))
        end
    end
    return mkout(raw_fallback(), Dict{String,Any}("note" => "no_feasible_candidate"))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = let bval = get(primal_cfg, "max_runtime_sec", 30.0)
        (bval isa Number && isfinite(bval) && bval > 0) ? Float64(bval) : 30.0
    end
    m_deadline = t_start + max(0.05, 0.8 * budget - 0.25)
    orig = lr.original
    model = orig.model
    vnames = String[string(s) for s in orig.variable_names]
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for k in 1:nv
        vidx[vnames[k]] = k
    end
    function gd_parse()
        lbv = fill(-Inf, nv); ubv = fill(Inf, nv); isint = falses(nv); objc = zeros(nv)
        for v in all_variables(model)
            k = get(vidx, name(v), 0)
            k == 0 && continue
            has_lower_bound(v) && (lbv[k] = Float64(lower_bound(v)))
            has_upper_bound(v) && (ubv[k] = Float64(upper_bound(v)))
            if is_binary(v)
                isint[k] = true
                lbv[k] = max(lbv[k], 0.0); ubv[k] = min(ubv[k], 1.0)
            elseif is_integer(v)
                isint[k] = true
            end
        end
        objconst = 0.0
        of = objective_function(model)
        if of isa GenericAffExpr
            objconst = Float64(of.constant)
            for (v, c) in of.terms
                k = get(vidx, name(v), 0)
                k > 0 && (objc[k] += Float64(c))
            end
        end
        vkind = zeros(Int, nv); vent = zeros(Int, nv); vopt = zeros(Int, nv)
        nN = 0; nP = 0; nE = 0
        for k in 1:nv
            parts = split(vnames[k], "_")
            if length(parts) == 2
                a = tryparse(Int, parts[2])
                a === nothing && continue
                t = parts[1]
                kd = t == "row" ? 1 : (t == "col" ? 2 : (t == "crow" ? 3 : (t == "ccol" ? 4 : (t == "drow" ? 6 : (t == "dcol" ? 7 : 0)))))
                (kd == 0 || a < 1) && continue
                vkind[k] = kd; vent[k] = a
                if kd <= 4
                    nN = max(nN, a)
                else
                    nE = max(nE, a)
                end
            elseif length(parts) == 3 && parts[1] == "z"
                a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3])
                (a === nothing || b === nothing) && continue
                (a < 1 || b < 1 || b > 4) && continue
                vkind[k] = 5; vent[k] = a; vopt[k] = b
                nP = max(nP, a)
            end
        end
        rowv = zeros(Int, nN); colv = zeros(Int, nN); crowv = zeros(Int, nN); ccolv = zeros(Int, nN)
        zv = zeros(Int, nP, 4); drowv = zeros(Int, nE); dcolv = zeros(Int, nE)
        for k in 1:nv
            kd = vkind[k]; a = vent[k]
            if kd == 1
                rowv[a] = k
            elseif kd == 2
                colv[a] = k
            elseif kd == 3
                crowv[a] = k
            elseif kd == 4
                ccolv[a] = k
            elseif kd == 5
                zv[a, vopt[k]] = k
            elseif kd == 6
                drowv[a] = k
            elseif kd == 7
                dcolv[a] = k
            end
        end
        arow = fill(NaN, nN); acol = fill(NaN, nN); clb = -Inf
        pI = zeros(Int, nP); pJ = zeros(Int, nP); gap = fill(Inf, nP, 4)
        eu = zeros(Int, nE); ev = zeros(Int, nE); mlb = fill(-Inf, nE)
        r1r = fill(-Inf, nE); r2r = fill(-Inf, nE); r1c = fill(-Inf, nE); r2c = fill(-Inf, nE)
        mindr = zeros(nE); mindc = zeros(nE); dubr = fill(Inf, nE); dubc = fill(Inf, nE)
        cidx = Vector{Vector{Int}}(); ccoef = Vector{Vector{Float64}}(); kslo = Float64[]; kshi = Float64[]
        for (F, S) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, S)
                co = constraint_object(cref)
                f = co.func; st = co.set
                lo = -Inf; hi = Inf
                if st isa MOI.GreaterThan
                    lo = Float64(st.lower)
                elseif st isa MOI.LessThan
                    hi = Float64(st.upper)
                elseif st isa MOI.EqualTo
                    lo = Float64(st.value); hi = lo
                elseif st isa MOI.Interval
                    lo = Float64(st.lower); hi = Float64(st.upper)
                else
                    continue
                end
                cst = Float64(f.constant); lo -= cst; hi -= cst
                ids = Int[]; cs = Float64[]
                for (v, c) in f.terms
                    k = get(vidx, name(v), 0)
                    k == 0 && continue
                    push!(ids, k); push!(cs, Float64(c))
                end
                push!(cidx, ids); push!(ccoef, cs); push!(kslo, lo); push!(kshi, hi)
                parts = split(name(cref), "_")
                isempty(parts) && continue
                tg = parts[1]
                n2 = length(parts) >= 2 ? tryparse(Int, parts[2]) : nothing
                n3 = length(parts) >= 3 ? tryparse(Int, parts[3]) : nothing
                if tg == "c3"
                    isfinite(lo) && (clb = lo)
                elseif (tg == "c1" || tg == "c2") && n2 !== nothing
                    want = tg == "c1" ? 1 : 2
                    for t in eachindex(ids)
                        k = ids[t]
                        if vkind[k] == want && abs(cs[t]) > 1e-12 && isfinite(lo) && 1 <= vent[k] <= nN
                            if want == 1
                                arow[vent[k]] = lo / cs[t]
                            else
                                acol[vent[k]] = lo / cs[t]
                            end
                        end
                    end
                elseif (tg == "c5" || tg == "c6") && n2 !== nothing && n3 !== nothing
                    p = n2; sd = n3
                    (1 <= p <= nP && (sd == 1 || sd == 2) && isfinite(lo)) || continue
                    want = tg == "c5" ? 1 : 2
                    cz = 0.0; ipos = 0; ineg = 0
                    for t in eachindex(ids)
                        k = ids[t]
                        if vkind[k] == want
                            if cs[t] > 0
                                ipos = vent[k]
                            elseif cs[t] < 0
                                ineg = vent[k]
                            end
                        elseif vkind[k] == 5
                            cz += cs[t]
                        end
                    end
                    (ipos == 0 || ineg == 0) && continue
                    gap[p, (want - 1) * 2 + sd] = lo - cz
                    if sd == 1
                        pI[p] = ineg; pJ[p] = ipos
                    else
                        pI[p] = ipos; pJ[p] = ineg
                    end
                elseif tg == "c9" && n2 !== nothing
                    (1 <= n2 <= nE && isfinite(lo)) && (mlb[n2] = lo)
                elseif (tg == "c10" || tg == "c11") && n2 !== nothing && n3 !== nothing
                    e = n2; sd = n3
                    (1 <= e <= nE && (sd == 1 || sd == 2) && isfinite(lo)) || continue
                    want = tg == "c10" ? 1 : 2
                    ipos = 0; ineg = 0
                    for t in eachindex(ids)
                        k = ids[t]
                        if vkind[k] == want
                            cs[t] > 0 ? (ipos = vent[k]) : (ineg = vent[k])
                        end
                    end
                    (ipos == 0 || ineg == 0) && continue
                    if sd == 1
                        eu[e] = ineg; ev[e] = ipos
                        if want == 1
                            r1r[e] = lo
                        else
                            r1c[e] = lo
                        end
                    else
                        eu[e] = ipos; ev[e] = ineg
                        if want == 1
                            r2r[e] = lo
                        else
                            r2c[e] = lo
                        end
                    end
                elseif (tg == "c12" || tg == "c13") && n2 !== nothing
                    e = n2
                    (1 <= e <= nE && isfinite(lo)) || continue
                    cz = 0.0
                    for t in eachindex(ids)
                        vkind[ids[t]] == 5 && (cz += cs[t])
                    end
                    if tg == "c12"
                        mindr[e] = max(mindr[e], lo - cz)
                    else
                        mindc[e] = max(mindc[e], lo - cz)
                    end
                elseif tg == "c14" && n2 !== nothing
                    (1 <= n2 <= nE && isfinite(hi)) && (dubr[n2] = min(dubr[n2], hi))
                elseif tg == "c15" && n2 !== nothing
                    (1 <= n2 <= nE && isfinite(hi)) && (dubc[n2] = min(dubc[n2], hi))
                end
            end
        end
        rlo = zeros(Int, nN); rhi = zeros(Int, nN); clo = zeros(Int, nN); chi = zeros(Int, nN)
        for i in 1:nN
            kr = rowv[i]; kc = colv[i]
            rlo[i] = (kr > 0 && isfinite(lbv[kr])) ? ceil(Int, lbv[kr] - 1e-9) : -1000
            rhi[i] = (kr > 0 && isfinite(ubv[kr])) ? floor(Int, ubv[kr] + 1e-9) : 1000
            clo[i] = (kc > 0 && isfinite(lbv[kc])) ? ceil(Int, lbv[kc] - 1e-9) : -1000
            chi[i] = (kc > 0 && isfinite(ubv[kc])) ? floor(Int, ubv[kc] + 1e-9) : 1000
            isfinite(arow[i]) || (arow[i] = (rlo[i] + rhi[i]) / 2)
            isfinite(acol[i]) || (acol[i] = (clo[i] + chi[i]) / 2)
        end
        wr = [drowv[e] > 0 ? objc[drowv[e]] : 0.0 for e in 1:nE]
        wc = [dcolv[e] > 0 ? objc[dcolv[e]] : 0.0 for e in 1:nE]
        cwr = [crowv[i] > 0 ? objc[crowv[i]] : 0.0 for i in 1:nN]
        cwc = [ccolv[i] > 0 ? objc[ccolv[i]] : 0.0 for i in 1:nN]
        minw = nN > 0 ? min(minimum(cwr), minimum(cwc)) : 0.0
        pairOf = Dict{Tuple{Int,Int},Int}()
        for p in 1:nP
            (pI[p] > 0 && pJ[p] > 0) && (pairOf[(min(pI[p], pJ[p]), max(pI[p], pJ[p]))] = p)
        end
        pe = zeros(Int, nE)
        for e in 1:nE
            if eu[e] > 0 && ev[e] > 0
                pe[e] = get(pairOf, (min(eu[e], ev[e]), max(eu[e], ev[e])), 0)
            end
        end
        pedges = [Int[] for _ in 1:nP]; e0 = Int[]
        for e in 1:nE
            pe[e] > 0 ? push!(pedges[pe[e]], e) : push!(e0, e)
        end
        incP = [Int[] for _ in 1:nN]; incE0 = [Int[] for _ in 1:nN]
        for p in 1:nP
            pI[p] > 0 && push!(incP[pI[p]], p)
            pJ[p] > 0 && push!(incP[pJ[p]], p)
        end
        for e in e0
            eu[e] > 0 && push!(incE0[eu[e]], e)
            (ev[e] > 0 && ev[e] != eu[e]) && push!(incE0[ev[e]], e)
        end
        valid = nN > 0 && all(y -> y > 0, rowv) && all(y -> y > 0, colv) && all(y -> y > 0, pI) && all(y -> y > 0, pJ) && all(y -> y > 0, eu) && all(y -> y > 0, ev) && all(i -> rlo[i] <= rhi[i] && clo[i] <= chi[i], 1:nN)
        return (ok = valid, N = nN, P = nP, E = nE, lbv = lbv, ubv = ubv, isint = isint, objc = objc, objconst = objconst,
                rowv = rowv, colv = colv, crowv = crowv, ccolv = ccolv, zv = zv, drowv = drowv, dcolv = dcolv,
                arow = arow, acol = acol, clb = clb, pI = pI, pJ = pJ, gap = gap, eu = eu, ev = ev, mlb = mlb,
                r1r = r1r, r2r = r2r, r1c = r1c, r2c = r2c, mindr = mindr, mindc = mindc, dubr = dubr, dubc = dubc,
                wr = wr, wc = wc, cwr = cwr, cwc = cwc, minw = minw, rlo = rlo, rhi = rhi, clo = clo, chi = chi,
                pedges = pedges, e0 = e0, incP = incP, incE0 = incE0, cidx = cidx, ccoef = ccoef, kslo = kslo, kshi = kshi)
    end
    D = gd_parse()
    function edge_cost(e::Int, R::Vector{Int}, C::Vector{Int}, k::Int)
        u = D.eu[e]; w = D.ev[e]
        Lr = max(0.0, D.r1r[e] - (R[w] - R[u]), D.r2r[e] - (R[u] - R[w]))
        Lc = max(0.0, D.r1c[e] - (C[w] - C[u]), D.r2c[e] - (C[u] - C[w]))
        if k == 1 || k == 2
            Lr = max(Lr, D.mindr[e])
        elseif k == 3 || k == 4
            Lc = max(Lc, D.mindc[e])
        end
        if Lr > D.dubr[e] + 1e-9 || Lc > D.dubc[e] + 1e-9
            return (Inf, Lr, Lc)
        end
        dd = D.mlb[e] - Lr - Lc
        if dd > 1e-12
            if D.wr[e] <= D.wc[e]
                a = max(0.0, min(dd, D.dubr[e] - Lr)); Lr += a; dd -= a
                b = max(0.0, min(dd, D.dubc[e] - Lc)); Lc += b; dd -= b
            else
                b = max(0.0, min(dd, D.dubc[e] - Lc)); Lc += b; dd -= b
                a = max(0.0, min(dd, D.dubr[e] - Lr)); Lr += a; dd -= a
            end
            if dd > 1e-9
                return (Inf, Lr, Lc)
            end
        end
        return (D.wr[e] * Lr + D.wc[e] * Lc, Lr, Lc)
    end
    function opt_sat(p::Int, k::Int, R::Vector{Int}, C::Vector{Int})
        D.zv[p, k] > 0 || return false
        g = D.gap[p, k]
        isfinite(g) || return false
        i = D.pI[p]; j = D.pJ[p]
        if k == 1
            return R[j] - R[i] >= g - 1e-9
        elseif k == 2
            return R[i] - R[j] >= g - 1e-9
        elseif k == 3
            return C[j] - C[i] >= g - 1e-9
        else
            return C[i] - C[j] >= g - 1e-9
        end
    end
    function pair_choice(p::Int, R::Vector{Int}, C::Vector{Int})
        bk = 0; bc = Inf
        ed = D.pedges[p]
        for k in 1:4
            opt_sat(p, k, R, C) || continue
            if isempty(ed)
                return (k, 0.0)
            end
            c = 0.0
            for e in ed
                c += edge_cost(e, R, C, k)[1]
            end
            if c < bc
                bc = c; bk = k
            end
        end
        return (bk, bc)
    end
    function anchor_term(R::Vector{Int}, C::Vector{Int})
        s = 0.0; dv = 0.0
        for i in 1:D.N
            a = abs(R[i] - D.arow[i]); b = abs(C[i] - D.acol[i])
            s += a + b; dv += D.cwr[i] * a + D.cwc[i] * b
        end
        if s < D.clb
            dv += (D.clb - s) * D.minw
        end
        return dv
    end
    function full_eval(R::Vector{Int}, C::Vector{Int})
        for i in 1:D.N
            if R[i] < D.rlo[i] || R[i] > D.rhi[i] || C[i] < D.clo[i] || C[i] > D.chi[i]
                return Inf
            end
        end
        tot = 0.0
        for p in 1:D.P
            k, c = pair_choice(p, R, C)
            k == 0 && return Inf
            tot += c
        end
        for e in D.e0
            c = edge_cost(e, R, C, 0)[1]
            isfinite(c) || return Inf
            tot += c
        end
        return tot + anchor_term(R, C) + D.objconst
    end
    function build_x(R::Vector{Int}, C::Vector{Int})
        xs = zeros(nv)
        for k in 1:nv
            val = 0.0
            if isfinite(D.lbv[k]) && val < D.lbv[k]
                val = D.lbv[k]
            end
            if isfinite(D.ubv[k]) && val > D.ubv[k]
                val = D.ubv[k]
            end
            if D.isint[k]
                val = ceil(val - 1e-9)
            end
            xs[k] = val
        end
        s = 0.0
        for i in 1:D.N
            xs[D.rowv[i]] = Float64(R[i]); xs[D.colv[i]] = Float64(C[i])
            a = abs(R[i] - D.arow[i]); b = abs(C[i] - D.acol[i]); s += a + b
            D.crowv[i] > 0 && (xs[D.crowv[i]] = a)
            D.ccolv[i] > 0 && (xs[D.ccolv[i]] = b)
        end
        if s < D.clb
            bi = 0; bw = Inf; bcol = false
            for i in 1:D.N
                if D.crowv[i] > 0 && D.cwr[i] < bw
                    bw = D.cwr[i]; bi = i; bcol = false
                end
                if D.ccolv[i] > 0 && D.cwc[i] < bw
                    bw = D.cwc[i]; bi = i; bcol = true
                end
            end
            if bi > 0
                kk = bcol ? D.ccolv[bi] : D.crowv[bi]
                xs[kk] += (D.clb - s) + 1e-7
            end
        end
        for p in 1:D.P
            k, _ = pair_choice(p, R, C)
            for kk in 1:4
                D.zv[p, kk] > 0 && (xs[D.zv[p, kk]] = (kk == k ? 1.0 : 0.0))
            end
            for e in D.pedges[p]
                _, lrv, lcv = edge_cost(e, R, C, k)
                D.drowv[e] > 0 && (xs[D.drowv[e]] = lrv)
                D.dcolv[e] > 0 && (xs[D.dcolv[e]] = lcv)
            end
        end
        for e in D.e0
            _, lrv, lcv = edge_cost(e, R, C, 0)
            D.drowv[e] > 0 && (xs[D.drowv[e]] = lrv)
            D.dcolv[e] > 0 && (xs[D.dcolv[e]] = lcv)
        end
        return xs
    end
    function check_x(xs::Vector{Float64})
        for k in 1:nv
            val = xs[k]
            isfinite(val) || return false
            (val < D.lbv[k] - 1e-6 || val > D.ubv[k] + 1e-6) && return false
            (D.isint[k] && abs(val - round(val)) > 1e-6) && return false
        end
        for q in eachindex(D.kslo)
            ids = D.cidx[q]; cs = D.ccoef[q]
            act = 0.0
            for t in eachindex(ids)
                act += cs[t] * xs[ids[t]]
            end
            tl = 1e-6 * max(1.0, abs(act))
            (act < D.kslo[q] - tl || act > D.kshi[q] + tl) && return false
        end
        return true
    end
    function x_obj(xs::Vector{Float64})
        tot = D.objconst
        for k in 1:nv
            tot += D.objc[k] * xs[k]
        end
        return tot
    end
    function entity_cost(i::Int, R::Vector{Int}, C::Vector{Int})
        tot = 0.0
        for p in D.incP[i]
            k, c = pair_choice(p, R, C)
            k == 0 && return Inf
            tot += c
        end
        for e in D.incE0[i]
            c = edge_cost(e, R, C, 0)[1]
            isfinite(c) || return Inf
            tot += c
        end
        return tot
    end
    function relocate2d!(R::Vector{Int}, C::Vector{Int}, dl::Float64)
        nn = D.N
        anyimp = false
        for i in 1:nn
            time() > dl && return anyimp
            oR = R[i]; oC = C[i]
            base = entity_cost(i, R, C) + anchor_term(R, C)
            isfinite(base) || continue
            bestd = -1e-7; bR = oR; bC = oC
            for r in D.rlo[i]:D.rhi[i]
                if time() > dl
                    break
                end
                R[i] = r
                for c in D.clo[i]:D.chi[i]
                    (r == oR && c == oC) && continue
                    C[i] = c
                    ec = entity_cost(i, R, C)
                    if isfinite(ec)
                        dlt = ec + anchor_term(R, C) - base
                        if dlt < bestd
                            bestd = dlt; bR = r; bC = c
                        end
                    end
                end
                C[i] = oC
            end
            R[i] = bR; C[i] = bC
            if bR != oR || bC != oC
                anyimp = true
            end
        end
        return anyimp
    end
    function local_search!(R::Vector{Int}, C::Vector{Int}, cur0::Float64, dl::Float64, gmR::Float64, gmC::Float64)
        cur = cur0
        nn = D.N
        improved = true
        while improved
            improved = false
            for ax in 1:2, i in 1:nn
                time() > dl && return cur
                X = ax == 1 ? R : C
                lo = ax == 1 ? D.rlo[i] : D.clo[i]
                hi = ax == 1 ? D.rhi[i] : D.chi[i]
                old = X[i]
                be = entity_cost(i, R, C); ba = anchor_term(R, C)
                bestd = -1e-7; bestp = old
                for npos in lo:hi
                    npos == old && continue
                    X[i] = npos
                    ec = entity_cost(i, R, C)
                    if isfinite(ec)
                        dlt = (ec - be) + (anchor_term(R, C) - ba)
                        if dlt < bestd
                            bestd = dlt; bestp = npos
                        end
                    end
                end
                X[i] = bestp
                if bestp != old
                    cur = full_eval(R, C); improved = true
                end
            end
            for ax in 1:2
                X = ax == 1 ? R : C
                lov = ax == 1 ? D.rlo : D.clo
                hiv = ax == 1 ? D.rhi : D.chi
                Dm = ceil(Int, ax == 1 ? gmR : gmC) + 2
                vals = sort(unique(X))
                for t in vals, side in 1:2
                    time() > dl && return cur
                    S = Int[]
                    for i in 1:nn
                        if (side == 1 && X[i] >= t) || (side == 2 && X[i] <= t)
                            push!(S, i)
                        end
                    end
                    old = X[S]
                    bestv = cur - 1e-7; bestd = 0
                    for d in -Dm:Dm
                        d == 0 && continue
                        okw = true
                        for q in eachindex(S)
                            npos = old[q] + d
                            if npos < lov[S[q]] || npos > hiv[S[q]]
                                okw = false; break
                            end
                        end
                        okw || continue
                        for q in eachindex(S)
                            X[S[q]] = old[q] + d
                        end
                        v = full_eval(R, C)
                        if v < bestv
                            bestv = v; bestd = d
                        end
                        for q in eachindex(S)
                            X[S[q]] = old[q]
                        end
                    end
                    if bestd != 0
                        for q in eachindex(S)
                            X[S[q]] = old[q] + bestd
                        end
                        cur = full_eval(R, C); improved = true
                    end
                end
            end
            for ax in 1:2
                X = ax == 1 ? R : C
                ordv = sortperm(X)
                for r in 1:(nn - 1)
                    time() > dl && return cur
                    a = ordv[r]; b = ordv[r + 1]
                    X[a] == X[b] && continue
                    xa = X[a]; xb = X[b]
                    X[a] = xb; X[b] = xa
                    v = full_eval(R, C)
                    if v < cur - 1e-7
                        cur = v; improved = true
                    else
                        X[a] = xa; X[b] = xb
                    end
                end
            end
            for a in 1:(nn - 1), b in (a + 1):nn
                time() > dl && return cur
                ra = R[a]; ca = C[a]
                R[a] = R[b]; C[a] = C[b]; R[b] = ra; C[b] = ca
                v = full_eval(R, C)
                if v < cur - 1e-7
                    cur = v; improved = true
                else
                    R[b] = R[a]; C[b] = C[a]; R[a] = ra; C[a] = ca
                end
            end
            if !improved
                time() > dl && return cur
                if relocate2d!(R, C, dl)
                    v = full_eval(R, C)
                    if v < cur - 1e-7
                        improved = true
                    end
                    cur = v
                end
            end
        end
        return cur
    end
    function kick!(R::Vector{Int}, C::Vector{Int}, q::Int, gmR::Float64, gmC::Float64)
        nn = D.N
        L1 = nn * 2 * 3
        q0 = rem(q - 1, L1 + nn)
        if q0 < L1
            i = rem(q0, nn) + 1
            ax = rem(div(q0, nn), 2) + 1
            mag = div(q0, 2 * nn)
            gm = ax == 1 ? gmR : gmC
            ms = mag == 0 ? 2 : (mag == 1 ? ceil(Int, gm) : ceil(Int, 2 * gm))
            X = ax == 1 ? R : C
            lo = ax == 1 ? D.rlo[i] : D.clo[i]
            hi = ax == 1 ? D.rhi[i] : D.chi[i]
            old = X[i]; bestv = Inf; bestp = old
            for npos in lo:hi
                abs(npos - old) < ms && continue
                X[i] = npos
                ec = entity_cost(i, R, C)
                if isfinite(ec)
                    v = ec + anchor_term(R, C)
                    if v < bestv
                        bestv = v; bestp = npos
                    end
                end
            end
            X[i] = bestp
            return bestp != old
        else
            i = q0 - L1 + 1
            j = rem(i, nn) + 1
            j == i && return false
            ri = R[i]; ci = C[i]
            R[i] = R[j]; C[i] = C[j]; R[j] = ri; C[j] = ci
            return true
        end
    end
    m_rs = Ref{UInt64}(UInt64(0x2545F4914F6CDD1D))
    function rnd(n::Int)
        m_rs[] = m_rs[] * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        return Int((m_rs[] >> 33) % UInt64(max(n, 1))) + 1
    end
    function perturb!(R::Vector{Int}, C::Vector{Int}, s::Int)
        nn = D.N
        moved = false
        for h in 1:s
            t = rnd(4)
            i = rnd(nn)
            if t == 1 || t == 4
                oR = R[i]; oC = C[i]
                for tries in 1:40
                    R[i] = D.rlo[i] + rnd(D.rhi[i] - D.rlo[i] + 1) - 1
                    C[i] = D.clo[i] + rnd(D.chi[i] - D.clo[i] + 1) - 1
                    if (R[i] != oR || C[i] != oC) && isfinite(entity_cost(i, R, C))
                        moved = true; break
                    end
                    R[i] = oR; C[i] = oC
                end
            elseif t == 2
                nn < 2 && continue
                j = rnd(nn - 1)
                j >= i && (j += 1)
                ri = R[i]; ci = C[i]; rj = R[j]; cj = C[j]
                R[i] = rj; C[i] = cj; R[j] = ri; C[j] = ci
                if rj < D.rlo[i] || rj > D.rhi[i] || cj < D.clo[i] || cj > D.chi[i] || ri < D.rlo[j] || ri > D.rhi[j] || ci < D.clo[j] || ci > D.chi[j] || !isfinite(entity_cost(i, R, C)) || !isfinite(entity_cost(j, R, C))
                    R[i] = ri; C[i] = ci; R[j] = rj; C[j] = cj
                else
                    moved = true
                end
            else
                ax = rnd(2)
                X = ax == 1 ? R : C
                lo = ax == 1 ? D.rlo[i] : D.clo[i]
                hi = ax == 1 ? D.rhi[i] : D.chi[i]
                old = X[i]
                for tries in 1:20
                    X[i] = lo + rnd(hi - lo + 1) - 1
                    if X[i] != old && isfinite(entity_cost(i, R, C))
                        moved = true; break
                    end
                    X[i] = old
                end
            end
        end
        return moved
    end
    m_fs = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        m_fs[string(kk)] = vv isa Number ? Float64(vv) : 0.0
    end
    function mkret(vars::Dict{String,Float64}, diag::Dict{String,Any})
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
    end
    if !D.ok
        return mkret(m_fs, Dict{String,Any}("note" => "parse_failed"))
    end
    NN = D.N
    m_rs[] = m_rs[] + UInt64(NN) * UInt64(1000003) + UInt64(D.P)
    m_base_x = Float64[get(m_fs, vnames[k], 0.0) for k in 1:nv]
    m_base_obj = x_obj(m_base_x)
    m_R = Int[round(Int, get(m_fs, vnames[D.rowv[i]], 0.0)) for i in 1:NN]
    m_C = Int[round(Int, get(m_fs, vnames[D.colv[i]], 0.0)) for i in 1:NN]
    m_cur = full_eval(m_R, m_C)
    if !isfinite(m_cur)
        return mkret(m_fs, Dict{String,Any}("note" => "start_not_recognized"))
    end
    m_gmR = max(1.0, maximum((isfinite(D.gap[p, kk]) ? D.gap[p, kk] : 0.0 for p in 1:D.P for kk in 1:2); init = 0.0))
    m_gmC = max(1.0, maximum((isfinite(D.gap[p, kk]) ? D.gap[p, kk] : 0.0 for p in 1:D.P for kk in 3:4); init = 0.0))
    local_search!(m_R, m_C, m_cur, m_deadline, m_gmR, m_gmC)
    m_best = full_eval(m_R, m_C)
    if !isfinite(m_best)
        m_R = Int[round(Int, get(m_fs, vnames[D.rowv[i]], 0.0)) for i in 1:NN]
        m_C = Int[round(Int, get(m_fs, vnames[D.colv[i]], 0.0)) for i in 1:NN]
        m_best = m_cur
    end
    m_bestR = copy(m_R); m_bestC = copy(m_C)
    m_phase = 1; m_q = 0; m_noimp = 0
    m_cycle = 7 * NN
    while time() < m_deadline && m_phase <= 3
        m_q += 1
        m_R .= m_bestR; m_C .= m_bestC
        moved = false
        for h in 0:(m_phase - 1)
            moved = kick!(m_R, m_C, m_q + h * (3 * NN + 1), m_gmR, m_gmC) || moved
        end
        if moved
            v0 = full_eval(m_R, m_C)
            if isfinite(v0)
                local_search!(m_R, m_C, v0, m_deadline, m_gmR, m_gmC)
                v1 = full_eval(m_R, m_C)
                if v1 < m_best - 1e-7
                    m_best = v1; m_bestR .= m_R; m_bestC .= m_C; m_noimp = 0
                else
                    m_noimp += 1
                end
            else
                m_noimp += 1
            end
        else
            m_noimp += 1
        end
        if m_noimp >= m_cycle
            m_phase += 1; m_noimp = 0
        end
    end
    m_accR = copy(m_bestR); m_accC = copy(m_bestC); m_acc = m_best
    m_ils = 0; m_stall = 0; m_ilsimp = 0
    while time() < m_deadline
        m_ils += 1
        m_R .= m_accR; m_C .= m_accC
        s = 1 + rem(div(m_stall, 30), 4)
        if !perturb!(m_R, m_C, s)
            m_stall += 1
            continue
        end
        v0 = full_eval(m_R, m_C)
        if !isfinite(v0)
            m_stall += 1
            continue
        end
        local_search!(m_R, m_C, v0, m_deadline, m_gmR, m_gmC)
        v1 = full_eval(m_R, m_C)
        if !isfinite(v1)
            m_stall += 1
            continue
        end
        if v1 < m_best - 1e-7
            m_best = v1; m_bestR .= m_R; m_bestC .= m_C
            m_accR .= m_R; m_accC .= m_C; m_acc = v1
            m_stall = 0; m_ilsimp += 1
        elseif v1 <= m_acc + 0.01 * abs(m_best) + 1e-7
            m_accR .= m_R; m_accC .= m_C; m_acc = v1
            m_stall += 1
        else
            m_stall += 1
        end
        if m_stall > 0 && rem(m_stall, 60) == 0
            m_accR .= m_bestR; m_accC .= m_bestC; m_acc = m_best
        end
    end
    m_x = build_x(m_bestR, m_bestC)
    if check_x(m_x) && x_obj(m_x) < m_base_obj - 1e-9
        return mkret(Dict{String,Float64}(vnames[k] => m_x[k] for k in 1:nv), Dict{String,Any}("start_obj" => m_base_obj, "final_obj" => x_obj(m_x), "kicks" => m_q, "ils_iters" => m_ils, "ils_improvements" => m_ilsimp))
    end
    return mkret(m_fs, Dict{String,Any}("start_obj" => m_base_obj, "note" => "no_improvement", "kicks" => m_q, "ils_iters" => m_ils))
end