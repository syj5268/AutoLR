function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_begin = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    model = lr.original.model
    vnames = lr.original.variable_names
    allv = all_variables(model)
    vref = Dict{String,Any}()
    for v in allv
        vref[name(v)] = v
    end
    objc = Dict{String,Float64}()
    ofn = objective_function(model)
    for (v, c) in ofn.terms
        objc[name(v)] = get(objc, name(v), 0.0) + Float64(c)
    end
    cons = Dict{String,Tuple{Dict{String,Float64},Float64,Float64}}()
    clist = Vector{Tuple{Vector{Tuple{String,Float64}},Float64,Float64}}()
    for (FT, ST) in list_of_constraint_types(model)
        for cref in all_constraints(model, FT, ST)
            o = constraint_object(cref)
            f = o.func
            f isa AffExpr || continue
            s = o.set
            lo = -Inf
            hi = Inf
            if hasproperty(s, :lower)
                lo = Float64(s.lower)
            end
            if hasproperty(s, :upper)
                hi = Float64(s.upper)
            end
            if hasproperty(s, :value)
                lo = Float64(s.value)
                hi = lo
            end
            k0 = Float64(f.constant)
            lo -= k0
            hi -= k0
            cd = Dict{String,Float64}()
            for (v, c) in f.terms
                vn = name(v)
                cd[vn] = get(cd, vn, 0.0) + Float64(c)
            end
            push!(clist, ([(a, b) for (a, b) in cd], lo, hi))
            cn = name(cref)
            if !isempty(cn)
                cons[cn] = (cd, lo, hi)
            end
        end
    end
    vlb(nm) = (vv = vref[nm]; has_lower_bound(vv) ? Float64(lower_bound(vv)) : (is_binary(vv) ? 0.0 : -Inf))
    vub(nm) = (vv = vref[nm]; has_upper_bound(vv) ? Float64(upper_bound(vv)) : (is_binary(vv) ? 1.0 : Inf))
    function cnt(fmt)
        n = 0
        while haskey(vref, fmt(n + 1))
            n += 1
        end
        return n
    end
    N = cnt(q -> "row_$(q)")
    P = cnt(q -> "z_$(q)_1")
    E = cnt(q -> "drow_$(q)")
    rlb = zeros(Int, N); rub = zeros(Int, N); clb = zeros(Int, N); cub = zeros(Int, N)
    for i in 1:N
        a1 = vlb("row_$(i)"); b1 = vub("row_$(i)")
        rlb[i] = isfinite(a1) ? ceil(Int, a1 - 1e-9) : -1000000
        rub[i] = isfinite(b1) ? floor(Int, b1 + 1e-9) : 1000000
        a2 = vlb("col_$(i)"); b2 = vub("col_$(i)")
        clb[i] = isfinite(a2) ? ceil(Int, a2 - 1e-9) : -1000000
        cub[i] = isfinite(b2) ? floor(Int, b2 + 1e-9) : 1000000
    end
    arow = zeros(N); acol = zeros(N)
    for i in 1:N
        ca = get(cons, "c1_$(i)_2", nothing)
        fa = ca === nothing ? 0.0 : get(ca[1], "row_$(i)", 0.0)
        arow[i] = (ca !== nothing && abs(fa) > 1e-12 && isfinite(ca[2])) ? ca[2] / fa : 0.5 * (rlb[i] + rub[i])
        cb = get(cons, "c2_$(i)_2", nothing)
        fb = cb === nothing ? 0.0 : get(cb[1], "col_$(i)", 0.0)
        acol[i] = (cb !== nothing && abs(fb) > 1e-12 && isfinite(cb[2])) ? cb[2] / fb : 0.5 * (clb[i] + cub[i])
    end
    c3rec = get(cons, "c3", nothing)
    cslb = (c3rec === nothing || !isfinite(c3rec[2])) ? -Inf : c3rec[2]
    cwr = [get(objc, "crow_$(i)", 0.0) for i in 1:N]
    cwc = [get(objc, "ccol_$(i)", 0.0) for i in 1:N]
    function pick_slack()
        bw = Inf; brw = true; bi = 1
        for i in 1:N
            if cwr[i] < bw
                bw = cwr[i]; brw = true; bi = i
            end
            if cwc[i] < bw
                bw = cwc[i]; brw = false; bi = i
            end
        end
        return brw, bi, (isfinite(bw) ? bw : 0.0)
    end
    sl_row, sl_i, sl_w = pick_slack()
    rowidx = Dict{String,Int}("row_$(i)" => i for i in 1:N)
    pI = zeros(Int, P); pJ = zeros(Int, P); gap = zeros(P, 4)
    pairmap = Dict{Tuple{Int,Int},Int}()
    for p in 1:P
        c51 = cons["c5_$(p)_1"]
        ii = 0; jj = 0
        for (vn, cf) in c51[1]
            if haskey(rowidx, vn)
                if cf > 0
                    jj = rowidx[vn]
                elseif cf < 0
                    ii = rowidx[vn]
                end
            end
        end
        pI[p] = ii; pJ[p] = jj
        nms = ("c5_$(p)_1", "c5_$(p)_2", "c6_$(p)_1", "c6_$(p)_2")
        for k in 1:4
            ck = cons[nms[k]]
            gap[p, k] = ck[2] - get(ck[1], "z_$(p)_$(k)", 0.0)
        end
        pairmap[(min(ii, jj), max(ii, jj))] = p
    end
    eu = zeros(Int, E); ev = zeros(Int, E); epair = zeros(Int, E)
    r1r = zeros(E); r2r = zeros(E); r1c = zeros(E); r2c = zeros(E)
    mlb = fill(-Inf, E); dur = fill(Inf, E); duc = fill(Inf, E)
    wr = zeros(E); wc = zeros(E); mk = zeros(E, 4)
    for e in 1:E
        c101 = cons["c10_$(e)_1"]
        uu = 0; vv2 = 0
        for (vn, cf) in c101[1]
            if haskey(rowidx, vn)
                if cf > 0
                    vv2 = rowidx[vn]
                elseif cf < 0
                    uu = rowidx[vn]
                end
            end
        end
        eu[e] = uu; ev[e] = vv2
        r1r[e] = c101[2]
        r2r[e] = cons["c10_$(e)_2"][2]
        r1c[e] = cons["c11_$(e)_1"][2]
        r2c[e] = cons["c11_$(e)_2"][2]
        c9r = get(cons, "c9_$(e)", nothing)
        if c9r !== nothing && isfinite(c9r[2])
            mlb[e] = c9r[2]
        end
        c14r = get(cons, "c14_$(e)", nothing)
        if c14r !== nothing && isfinite(c14r[3])
            dur[e] = c14r[3]
        end
        c15r = get(cons, "c15_$(e)", nothing)
        if c15r !== nothing && isfinite(c15r[3])
            duc[e] = c15r[3]
        end
        pq = pairmap[(min(uu, vv2), max(uu, vv2))]
        epair[e] = pq
        mn = ("c12_$(e)_1", "c12_$(e)_2", "c13_$(e)_1", "c13_$(e)_2")
        for k in 1:4
            cm = get(cons, mn[k], nothing)
            mk[e, k] = cm === nothing ? 0.0 : max(0.0, cm[2] - get(cm[1], "z_$(pq)_$(k)", 0.0))
        end
        wr[e] = get(objc, "drow_$(e)", 0.0)
        wc[e] = get(objc, "dcol_$(e)", 0.0)
    end
    pedges = [Int[] for _ in 1:P]
    nodeedges = [Int[] for _ in 1:N]
    for e in 1:E
        push!(pedges[epair[e]], e); push!(nodeedges[eu[e]], e); push!(nodeedges[ev[e]], e)
    end
    nodepairs = [Int[] for _ in 1:N]
    for p in 1:P
        if !isempty(pedges[p])
            push!(nodepairs[pI[p]], p); push!(nodepairs[pJ[p]], p)
        end
    end
    gi = [ceil(Int, gap[p, k] - 1e-9) for p in 1:P, k in 1:4]
    function build_adj(rel, ax)
        succ = [Tuple{Int,Int,Int}[] for _ in 1:N]
        pred = [Tuple{Int,Int,Int}[] for _ in 1:N]
        for p in 1:P
            k = rel[p]; i = pI[p]; j = pJ[p]
            if ax == 1
                if k == 1
                    push!(succ[i], (j, gi[p, 1], p)); push!(pred[j], (i, gi[p, 1], p))
                elseif k == 2
                    push!(succ[j], (i, gi[p, 2], p)); push!(pred[i], (j, gi[p, 2], p))
                end
            else
                if k == 3
                    push!(succ[i], (j, gi[p, 3], p)); push!(pred[j], (i, gi[p, 3], p))
                elseif k == 4
                    push!(succ[j], (i, gi[p, 4], p)); push!(pred[i], (j, gi[p, 4], p))
                end
            end
        end
        return succ, pred
    end
    function topo(succ, pred)
        indeg = [length(pred[x]) for x in 1:N]
        q = Int[x for x in 1:N if indeg[x] == 0]
        h = 1
        while h <= length(q)
            x = q[h]; h += 1
            for (y, _, _) in succ[x]
                indeg[y] -= 1
                if indeg[y] == 0
                    push!(q, y)
                end
            end
        end
        return length(q) == N ? q : nothing
    end
    function compact(rel, ax, target)
        sp = build_adj(rel, ax)
        succ = sp[1]; pred = sp[2]
        ord = topo(succ, pred)
        ord === nothing && return nothing
        lbv = ax == 1 ? rlb : clb
        ubv = ax == 1 ? rub : cub
        asap = copy(lbv)
        for x in ord
            for (y, g, _) in succ[x]
                if asap[x] + g > asap[y]
                    asap[y] = asap[x] + g
                end
            end
        end
        for x in 1:N
            asap[x] > ubv[x] && return nothing
        end
        alap = copy(ubv)
        for t in N:-1:1
            x = ord[t]
            for (y, g, _) in succ[x]
                if alap[y] - g < alap[x]
                    alap[x] = alap[y] - g
                end
            end
        end
        pos = zeros(Int, N)
        for x in ord
            lo = lbv[x]
            for (y, g, _) in pred[x]
                lo = max(lo, pos[y] + g)
            end
            hi = alap[x]
            lo > hi && return nothing
            tv = round(Int, Float64(target[x]))
            pos[x] = min(max(tv, lo), hi)
        end
        return pos
    end
    function optok(p, k, R, C, rel)
        i = pI[p]; j = pJ[p]
        d = k == 1 ? R[j] - R[i] : (k == 2 ? R[i] - R[j] : (k == 3 ? C[j] - C[i] : C[i] - C[j]))
        return (d >= gap[p, k] - 1e-9) && (d >= 1 || k == rel[p])
    end
    function ecostk(e, k, R, C)
        ddr = Float64(R[ev[e]] - R[eu[e]])
        ddc = Float64(C[ev[e]] - C[eu[e]])
        dr = max(0.0, r1r[e] - ddr, r2r[e] + ddr)
        dc = max(0.0, r1c[e] - ddc, r2c[e] + ddc)
        if k <= 2
            dr = max(dr, mk[e, k])
        else
            dc = max(dc, mk[e, k])
        end
        if dr > dur[e] + 1e-9 || dc > duc[e] + 1e-9
            return (Inf, 0.0, 0.0)
        end
        df = mlb[e] - dr - dc
        if df > 0
            if wr[e] <= wc[e]
                a = max(0.0, min(df, dur[e] - dr)); dr += a; dc += max(0.0, df - a)
            else
                a = max(0.0, min(df, duc[e] - dc)); dc += a; dr += max(0.0, df - a)
            end
            if dr > dur[e] + 1e-9 || dc > duc[e] + 1e-9
                return (Inf, 0.0, 0.0)
            end
        end
        return (wr[e] * dr + wc[e] * dc, dr, dc)
    end
    function paircost(p, R, C, rel)
        bc = Inf; bk = 0
        for k in 1:4
            optok(p, k, R, C, rel) || continue
            sc = 0.0
            for e in pedges[p]
                ec, _, _ = ecostk(e, k, R, C)
                sc += ec
            end
            if sc < bc
                bc = sc; bk = k
            end
        end
        return bc, bk
    end
    function complete(rel, R, C)
        kz = copy(rel)
        drv = zeros(E); dcv = zeros(E)
        tot = 0.0
        for p in 1:P
            if isempty(pedges[p])
                if !optok(p, rel[p], R, C, rel)
                    fk = 0
                    for k in 1:4
                        if optok(p, k, R, C, rel)
                            fk = k
                            break
                        end
                    end
                    fk == 0 && return nothing
                    kz[p] = fk
                end
            else
                pc, pk = paircost(p, R, C, rel)
                (pk == 0 || !isfinite(pc)) && return nothing
                kz[p] = pk
                for e in pedges[p]
                    ec, a, b = ecostk(e, pk, R, C)
                    drv[e] = a; dcv[e] = b; tot += ec
                end
            end
        end
        crw = [abs(R[i] - arow[i]) for i in 1:N]
        ccl = [abs(C[i] - acol[i]) for i in 1:N]
        ssum = sum(crw) + sum(ccl)
        if ssum < cslb
            slk = cslb - ssum + 1e-9
            if sl_row
                crw[sl_i] += slk
            else
                ccl[sl_i] += slk
            end
        end
        for i in 1:N
            tot += cwr[i] * crw[i] + cwc[i] * ccl[i]
        end
        return (obj = tot, kz = kz, dr = drv, dc = dcv, crow = crw, ccol = ccl)
    end
    function wmedian(vs, ws, dflt)
        tw = sum(ws)
        tw <= 0 && return Float64(dflt)
        idx = sortperm(vs)
        acc = 0.0
        for t in idx
            acc += ws[t]
            if acc >= 0.5 * tw - 1e-12
                return Float64(vs[t])
            end
        end
        return Float64(vs[idx[end]])
    end
    function local_cost(x, ax, t, R, C, rel, soth)
        if ax == 1
            R[x] = t; dv = abs(t - arow[x]); w = cwr[x]
        else
            C[x] = t; dv = abs(t - acol[x]); w = cwc[x]
        end
        cst = w * dv
        if soth + dv < cslb
            cst += sl_w * (cslb - soth - dv)
        end
        for p in nodepairs[x]
            pc, _ = paircost(p, R, C, rel)
            cst += pc
        end
        return cst
    end
    function recenter!(rel, R, C, rounds)
        A1 = build_adj(rel, 1)
        A2 = build_adj(rel, 2)
        for rd in 1:rounds
            moved = false
            for ax in 1:2
                pos = ax == 1 ? R : C
                sp = ax == 1 ? A1 : A2
                succ = sp[1]; pred = sp[2]
                lbv = ax == 1 ? rlb : clb
                ubv = ax == 1 ? rub : cub
                anc = ax == 1 ? arow : acol
                cw = ax == 1 ? cwr : cwc
                for x in 1:N
                    lo = lbv[x]
                    for (y, g, _) in pred[x]
                        lo = max(lo, pos[y] + g)
                    end
                    hi = ubv[x]
                    for (y, g, _) in succ[x]
                        hi = min(hi, pos[y] - g)
                    end
                    lo > hi && continue
                    stot = 0.0
                    for q in 1:N
                        stot += abs(R[q] - arow[q]) + abs(C[q] - acol[q])
                    end
                    cur = pos[x]
                    soth = stot - abs(cur - anc[x])
                    vs = Float64[anc[x]]
                    ws = Float64[max(cw[x], 0.0)]
                    for e in nodeedges[x]
                        y = eu[e] == x ? ev[e] : eu[e]
                        push!(vs, Float64(pos[y]))
                        push!(ws, max(ax == 1 ? wr[e] : wc[e], 0.0))
                    end
                    med = wmedian(vs, ws, cur)
                    bt = cur
                    bc = local_cost(x, ax, cur, R, C, rel, soth)
                    a = lo; b = hi
                    if b - a > 400
                        mi = round(Int, med)
                        a = max(lo, min(mi, cur) - 150)
                        b = min(hi, max(mi, cur) + 150)
                    end
                    for t in a:b
                        t == cur && continue
                        cc = local_cost(x, ax, t, R, C, rel, soth)
                        if cc < bc - 1e-9 || (cc <= bc + 1e-9 && abs(t - med) < abs(bt - med) - 1e-9)
                            bt = t; bc = cc
                        end
                    end
                    pos[x] = bt
                    if bt != cur
                        moved = true
                    end
                end
            end
            moved || break
        end
        return nothing
    end
    function tovals(R, C, res)
        vals = Dict{String,Float64}()
        for nm in vnames
            d = 0.0
            if haskey(vref, nm)
                d = min(max(0.0, vlb(nm)), vub(nm))
                if is_integer(vref[nm]) || is_binary(vref[nm])
                    d = round(d)
                end
            end
            vals[String(nm)] = d
        end
        for i in 1:N
            vals["row_$(i)"] = Float64(R[i]); vals["col_$(i)"] = Float64(C[i])
            vals["crow_$(i)"] = res.crow[i]; vals["ccol_$(i)"] = res.ccol[i]
        end
        for p in 1:P, k in 1:4
            vals["z_$(p)_$(k)"] = res.kz[p] == k ? 1.0 : 0.0
        end
        for e in 1:E
            vals["drow_$(e)"] = res.dr[e]; vals["dcol_$(e)"] = res.dc[e]
        end
        return vals
    end
    function verify(vals)
        worst = 0.0
        for (terms, lo, hi) in clist
            sv = 0.0
            for (vn, cf) in terms
                sv += cf * get(vals, vn, 0.0)
            end
            worst = max(worst, lo - sv, sv - hi)
        end
        for vv in allv
            nm = name(vv)
            haskey(vals, nm) || return Inf
            xv = vals[nm]
            isfinite(xv) || return Inf
            if has_lower_bound(vv)
                worst = max(worst, lower_bound(vv) - xv)
            end
            if has_upper_bound(vv)
                worst = max(worst, xv - upper_bound(vv))
            end
            if is_binary(vv)
                worst = max(worst, min(abs(xv), abs(xv - 1.0)), -xv, xv - 1.0)
            elseif is_integer(vv)
                worst = max(worst, abs(xv - round(xv)))
            end
        end
        return worst
    end
    rlimit = t_begin + 0.3 * budget
    perm_r = sort(collect(1:N), by = q -> (arow[q], q))
    perm_c = sort(collect(1:N), by = q -> (acol[q], q))
    rkr = zeros(Int, N); rkc = zeros(Int, N)
    for t in 1:N
        rkr[perm_r[t]] = t
        rkc[perm_c[t]] = t
    end
    rel0 = zeros(Int, P)
    for p in 1:P
        i = pI[p]; j = pJ[p]
        userow = true
        if !isempty(pedges[p])
            e1 = pedges[p][1]
            userow = max(mk[e1, 1], mk[e1, 2]) <= max(mk[e1, 3], mk[e1, 4])
        else
            dr0 = abs(arow[i] - arow[j]); dc0 = abs(acol[i] - acol[j])
            userow = dr0 > dc0 + 1e-9 ? true : (dc0 > dr0 + 1e-9 ? false : isodd(i + j))
        end
        rel0[p] = userow ? (rkr[i] < rkr[j] ? 1 : 2) : (rkc[i] < rkc[j] ? 3 : 4)
    end
    function crit_path(rel, ax)
        sp = build_adj(rel, ax)
        succ = sp[1]; pred = sp[2]
        ord = topo(succ, pred)
        ord === nothing && return nothing
        lbv = ax == 1 ? rlb : clb
        ubv = ax == 1 ? rub : cub
        asap = copy(lbv)
        bp = zeros(Int, N); bn = zeros(Int, N)
        for x in ord
            for (y, g, q) in succ[x]
                if asap[x] + g > asap[y]
                    asap[y] = asap[x] + g; bp[y] = q; bn[y] = x
                end
            end
        end
        for y in 1:N
            if asap[y] > ubv[y]
                path = Int[]
                zn = y; cntp = 0
                while bp[zn] != 0 && cntp <= N
                    push!(path, bp[zn]); zn = bn[zn]; cntp += 1
                end
                isempty(path) && return nothing
                return path
            end
        end
        return Int[]
    end
    function anchor_rel()
        rel = copy(rel0)
        sw = falses(P)
        for it in 1:(3 * P + 10)
            done = true
            for ax in 1:2
                path = crit_path(rel, ax)
                path === nothing && return nothing
                isempty(path) && continue
                done = false
                bq = 0
                bs = (Inf, Inf)
                for q in path
                    sw[q] && continue
                    og = ax == 1 ? min(gap[q, 3], gap[q, 4]) : min(gap[q, 1], gap[q, 2])
                    sc = (isempty(pedges[q]) ? 0.0 : 1.0, og)
                    if sc < bs
                        bs = sc; bq = q
                    end
                end
                bq == 0 && return nothing
                sw[bq] = true
                i = pI[bq]; j = pJ[bq]
                rel[bq] = ax == 1 ? (rkc[i] < rkc[j] ? 3 : 4) : (rkr[i] < rkr[j] ? 1 : 2)
                break
            end
            done && return rel
        end
        return nothing
    end
    function grid_rel(kc)
        gr = zeros(Int, N); gcl = zeros(Int, N)
        for i in 1:N
            gr[i] = div(rkr[i] - 1, kc)
        end
        for g in 0:div(N - 1, kc)
            mem = [i for i in 1:N if gr[i] == g]
            sort!(mem, by = q -> rkc[q])
            for (t, i) in enumerate(mem)
                gcl[i] = t - 1
            end
        end
        rel = zeros(Int, P)
        for p in 1:P
            i = pI[p]; j = pJ[p]
            if gcl[i] == gcl[j]
                rel[p] = gr[i] < gr[j] ? 1 : 2
            else
                rel[p] = gcl[i] < gcl[j] ? 3 : 4
            end
        end
        return rel
    end
    function finish_layout(rel)
        R = compact(rel, 1, arow)
        R === nothing && return nothing
        C = compact(rel, 2, acol)
        C === nothing && return nothing
        recenter!(rel, R, C, 8)
        res = complete(rel, R, C)
        res === nothing && return nothing
        vals = tovals(R, C, res)
        verify(vals) > 1e-6 && return nothing
        return (res.obj, vals)
    end
    let
        bestout = nothing
        srcname = "none"
        try
            ra = anchor_rel()
            if ra !== nothing
                rr = finish_layout(ra)
                if rr !== nothing
                    bestout = rr
                    srcname = "anchor"
                end
            end
        catch
        end
        kcs = sort(collect(1:max(N, 1)), by = q -> (abs(q - sqrt(N)), q))
        nfound = 0
        for kc in kcs
            if bestout !== nothing && (nfound >= 4 || time() > rlimit)
                break
            end
            rg = nothing
            try
                rg = finish_layout(grid_rel(kc))
            catch
                rg = nothing
            end
            if rg !== nothing
                nfound += 1
                if bestout === nothing || rg[1] < bestout[1]
                    bestout = rg
                    srcname = "grid$(kc)"
                end
            end
        end
        bestout === nothing && error("graphdraw recovery: no feasible layout found")
        return Dict{String,Any}("method" => "agent_generated", "variables" => bestout[2], "diagnostics" => Dict{String,Any}("source" => srcname, "objective" => Float64(bestout[1])))
    end
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_begin = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    fsv = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fsv[String(kk)] = Float64(vv)
    end
    keep = Dict{String,Any}("method" => "agent_generated", "variables" => fsv, "diagnostics" => Dict{String,Any}("improved" => false))
    model = lr.original.model
    vnames = lr.original.variable_names
    allv = all_variables(model)
    vref = Dict{String,Any}()
    for v in allv
        vref[name(v)] = v
    end
    objc = Dict{String,Float64}()
    ofn = objective_function(model)
    for (v, c) in ofn.terms
        objc[name(v)] = get(objc, name(v), 0.0) + Float64(c)
    end
    cons = Dict{String,Tuple{Dict{String,Float64},Float64,Float64}}()
    clist = Vector{Tuple{Vector{Tuple{String,Float64}},Float64,Float64}}()
    for (FT, ST) in list_of_constraint_types(model)
        for cref in all_constraints(model, FT, ST)
            o = constraint_object(cref)
            f = o.func
            f isa AffExpr || continue
            s = o.set
            lo = -Inf
            hi = Inf
            if hasproperty(s, :lower)
                lo = Float64(s.lower)
            end
            if hasproperty(s, :upper)
                hi = Float64(s.upper)
            end
            if hasproperty(s, :value)
                lo = Float64(s.value)
                hi = lo
            end
            k0 = Float64(f.constant)
            lo -= k0
            hi -= k0
            cd = Dict{String,Float64}()
            for (v, c) in f.terms
                vn = name(v)
                cd[vn] = get(cd, vn, 0.0) + Float64(c)
            end
            push!(clist, ([(a, b) for (a, b) in cd], lo, hi))
            cn = name(cref)
            if !isempty(cn)
                cons[cn] = (cd, lo, hi)
            end
        end
    end
    vlb(nm) = (vv = vref[nm]; has_lower_bound(vv) ? Float64(lower_bound(vv)) : (is_binary(vv) ? 0.0 : -Inf))
    vub(nm) = (vv = vref[nm]; has_upper_bound(vv) ? Float64(upper_bound(vv)) : (is_binary(vv) ? 1.0 : Inf))
    function cnt(fmt)
        n = 0
        while haskey(vref, fmt(n + 1))
            n += 1
        end
        return n
    end
    N = cnt(q -> "row_$(q)")
    P = cnt(q -> "z_$(q)_1")
    E = cnt(q -> "drow_$(q)")
    rlb = zeros(Int, N); rub = zeros(Int, N); clb = zeros(Int, N); cub = zeros(Int, N)
    for i in 1:N
        a1 = vlb("row_$(i)"); b1 = vub("row_$(i)")
        rlb[i] = isfinite(a1) ? ceil(Int, a1 - 1e-9) : -1000000
        rub[i] = isfinite(b1) ? floor(Int, b1 + 1e-9) : 1000000
        a2 = vlb("col_$(i)"); b2 = vub("col_$(i)")
        clb[i] = isfinite(a2) ? ceil(Int, a2 - 1e-9) : -1000000
        cub[i] = isfinite(b2) ? floor(Int, b2 + 1e-9) : 1000000
    end
    arow = zeros(N); acol = zeros(N)
    for i in 1:N
        ca = get(cons, "c1_$(i)_2", nothing)
        fa = ca === nothing ? 0.0 : get(ca[1], "row_$(i)", 0.0)
        arow[i] = (ca !== nothing && abs(fa) > 1e-12 && isfinite(ca[2])) ? ca[2] / fa : 0.5 * (rlb[i] + rub[i])
        cb = get(cons, "c2_$(i)_2", nothing)
        fb = cb === nothing ? 0.0 : get(cb[1], "col_$(i)", 0.0)
        acol[i] = (cb !== nothing && abs(fb) > 1e-12 && isfinite(cb[2])) ? cb[2] / fb : 0.5 * (clb[i] + cub[i])
    end
    c3rec = get(cons, "c3", nothing)
    cslb = (c3rec === nothing || !isfinite(c3rec[2])) ? -Inf : c3rec[2]
    cwr = [get(objc, "crow_$(i)", 0.0) for i in 1:N]
    cwc = [get(objc, "ccol_$(i)", 0.0) for i in 1:N]
    function pick_slack()
        bw = Inf; brw = true; bi = 1
        for i in 1:N
            if cwr[i] < bw
                bw = cwr[i]; brw = true; bi = i
            end
            if cwc[i] < bw
                bw = cwc[i]; brw = false; bi = i
            end
        end
        return brw, bi, (isfinite(bw) ? bw : 0.0)
    end
    sl_row, sl_i, sl_w = pick_slack()
    rowidx = Dict{String,Int}("row_$(i)" => i for i in 1:N)
    pI = zeros(Int, P); pJ = zeros(Int, P); gap = zeros(P, 4)
    pairmap = Dict{Tuple{Int,Int},Int}()
    for p in 1:P
        c51 = cons["c5_$(p)_1"]
        ii = 0; jj = 0
        for (vn, cf) in c51[1]
            if haskey(rowidx, vn)
                if cf > 0
                    jj = rowidx[vn]
                elseif cf < 0
                    ii = rowidx[vn]
                end
            end
        end
        pI[p] = ii; pJ[p] = jj
        nms = ("c5_$(p)_1", "c5_$(p)_2", "c6_$(p)_1", "c6_$(p)_2")
        for k in 1:4
            ck = cons[nms[k]]
            gap[p, k] = ck[2] - get(ck[1], "z_$(p)_$(k)", 0.0)
        end
        pairmap[(min(ii, jj), max(ii, jj))] = p
    end
    eu = zeros(Int, E); ev = zeros(Int, E); epair = zeros(Int, E)
    r1r = zeros(E); r2r = zeros(E); r1c = zeros(E); r2c = zeros(E)
    mlb = fill(-Inf, E); dur = fill(Inf, E); duc = fill(Inf, E)
    wr = zeros(E); wc = zeros(E); mk = zeros(E, 4)
    for e in 1:E
        c101 = cons["c10_$(e)_1"]
        uu = 0; vv2 = 0
        for (vn, cf) in c101[1]
            if haskey(rowidx, vn)
                if cf > 0
                    vv2 = rowidx[vn]
                elseif cf < 0
                    uu = rowidx[vn]
                end
            end
        end
        eu[e] = uu; ev[e] = vv2
        r1r[e] = c101[2]
        r2r[e] = cons["c10_$(e)_2"][2]
        r1c[e] = cons["c11_$(e)_1"][2]
        r2c[e] = cons["c11_$(e)_2"][2]
        c9r = get(cons, "c9_$(e)", nothing)
        if c9r !== nothing && isfinite(c9r[2])
            mlb[e] = c9r[2]
        end
        c14r = get(cons, "c14_$(e)", nothing)
        if c14r !== nothing && isfinite(c14r[3])
            dur[e] = c14r[3]
        end
        c15r = get(cons, "c15_$(e)", nothing)
        if c15r !== nothing && isfinite(c15r[3])
            duc[e] = c15r[3]
        end
        pq = pairmap[(min(uu, vv2), max(uu, vv2))]
        epair[e] = pq
        mn = ("c12_$(e)_1", "c12_$(e)_2", "c13_$(e)_1", "c13_$(e)_2")
        for k in 1:4
            cm = get(cons, mn[k], nothing)
            mk[e, k] = cm === nothing ? 0.0 : max(0.0, cm[2] - get(cm[1], "z_$(pq)_$(k)", 0.0))
        end
        wr[e] = get(objc, "drow_$(e)", 0.0)
        wc[e] = get(objc, "dcol_$(e)", 0.0)
    end
    pedges = [Int[] for _ in 1:P]
    nodeedges = [Int[] for _ in 1:N]
    for e in 1:E
        push!(pedges[epair[e]], e); push!(nodeedges[eu[e]], e); push!(nodeedges[ev[e]], e)
    end
    nodepairs = [Int[] for _ in 1:N]
    for p in 1:P
        if !isempty(pedges[p])
            push!(nodepairs[pI[p]], p); push!(nodepairs[pJ[p]], p)
        end
    end
    gi = [ceil(Int, gap[p, k] - 1e-9) for p in 1:P, k in 1:4]
    function build_adj(rel, ax)
        succ = [Tuple{Int,Int,Int}[] for _ in 1:N]
        pred = [Tuple{Int,Int,Int}[] for _ in 1:N]
        for p in 1:P
            k = rel[p]; i = pI[p]; j = pJ[p]
            if ax == 1
                if k == 1
                    push!(succ[i], (j, gi[p, 1], p)); push!(pred[j], (i, gi[p, 1], p))
                elseif k == 2
                    push!(succ[j], (i, gi[p, 2], p)); push!(pred[i], (j, gi[p, 2], p))
                end
            else
                if k == 3
                    push!(succ[i], (j, gi[p, 3], p)); push!(pred[j], (i, gi[p, 3], p))
                elseif k == 4
                    push!(succ[j], (i, gi[p, 4], p)); push!(pred[i], (j, gi[p, 4], p))
                end
            end
        end
        return succ, pred
    end
    function topo(succ, pred)
        indeg = [length(pred[x]) for x in 1:N]
        q = Int[x for x in 1:N if indeg[x] == 0]
        h = 1
        while h <= length(q)
            x = q[h]; h += 1
            for (y, _, _) in succ[x]
                indeg[y] -= 1
                if indeg[y] == 0
                    push!(q, y)
                end
            end
        end
        return length(q) == N ? q : nothing
    end
    function compact(rel, ax, target)
        sp = build_adj(rel, ax)
        succ = sp[1]; pred = sp[2]
        ord = topo(succ, pred)
        ord === nothing && return nothing
        lbv = ax == 1 ? rlb : clb
        ubv = ax == 1 ? rub : cub
        asap = copy(lbv)
        for x in ord
            for (y, g, _) in succ[x]
                if asap[x] + g > asap[y]
                    asap[y] = asap[x] + g
                end
            end
        end
        for x in 1:N
            asap[x] > ubv[x] && return nothing
        end
        alap = copy(ubv)
        for t in N:-1:1
            x = ord[t]
            for (y, g, _) in succ[x]
                if alap[y] - g < alap[x]
                    alap[x] = alap[y] - g
                end
            end
        end
        pos = zeros(Int, N)
        for x in ord
            lo = lbv[x]
            for (y, g, _) in pred[x]
                lo = max(lo, pos[y] + g)
            end
            hi = alap[x]
            lo > hi && return nothing
            tv = round(Int, Float64(target[x]))
            pos[x] = min(max(tv, lo), hi)
        end
        return pos
    end
    function optok(p, k, R, C, rel)
        i = pI[p]; j = pJ[p]
        d = k == 1 ? R[j] - R[i] : (k == 2 ? R[i] - R[j] : (k == 3 ? C[j] - C[i] : C[i] - C[j]))
        return (d >= gap[p, k] - 1e-9) && (d >= 1 || k == rel[p])
    end
    function ecostk(e, k, R, C)
        ddr = Float64(R[ev[e]] - R[eu[e]])
        ddc = Float64(C[ev[e]] - C[eu[e]])
        dr = max(0.0, r1r[e] - ddr, r2r[e] + ddr)
        dc = max(0.0, r1c[e] - ddc, r2c[e] + ddc)
        if k <= 2
            dr = max(dr, mk[e, k])
        else
            dc = max(dc, mk[e, k])
        end
        if dr > dur[e] + 1e-9 || dc > duc[e] + 1e-9
            return (Inf, 0.0, 0.0)
        end
        df = mlb[e] - dr - dc
        if df > 0
            if wr[e] <= wc[e]
                a = max(0.0, min(df, dur[e] - dr)); dr += a; dc += max(0.0, df - a)
            else
                a = max(0.0, min(df, duc[e] - dc)); dc += a; dr += max(0.0, df - a)
            end
            if dr > dur[e] + 1e-9 || dc > duc[e] + 1e-9
                return (Inf, 0.0, 0.0)
            end
        end
        return (wr[e] * dr + wc[e] * dc, dr, dc)
    end
    function paircost(p, R, C, rel)
        bc = Inf; bk = 0
        for k in 1:4
            optok(p, k, R, C, rel) || continue
            sc = 0.0
            for e in pedges[p]
                ec, _, _ = ecostk(e, k, R, C)
                sc += ec
            end
            if sc < bc
                bc = sc; bk = k
            end
        end
        return bc, bk
    end
    function complete(rel, R, C)
        kz = copy(rel)
        drv = zeros(E); dcv = zeros(E)
        tot = 0.0
        for p in 1:P
            if isempty(pedges[p])
                if !optok(p, rel[p], R, C, rel)
                    fk = 0
                    for k in 1:4
                        if optok(p, k, R, C, rel)
                            fk = k
                            break
                        end
                    end
                    fk == 0 && return nothing
                    kz[p] = fk
                end
            else
                pc, pk = paircost(p, R, C, rel)
                (pk == 0 || !isfinite(pc)) && return nothing
                kz[p] = pk
                for e in pedges[p]
                    ec, a, b = ecostk(e, pk, R, C)
                    drv[e] = a; dcv[e] = b; tot += ec
                end
            end
        end
        crw = [abs(R[i] - arow[i]) for i in 1:N]
        ccl = [abs(C[i] - acol[i]) for i in 1:N]
        ssum = sum(crw) + sum(ccl)
        if ssum < cslb
            slk = cslb - ssum + 1e-9
            if sl_row
                crw[sl_i] += slk
            else
                ccl[sl_i] += slk
            end
        end
        for i in 1:N
            tot += cwr[i] * crw[i] + cwc[i] * ccl[i]
        end
        return (obj = tot, kz = kz, dr = drv, dc = dcv, crow = crw, ccol = ccl)
    end
    function wmedian(vs, ws, dflt)
        tw = sum(ws)
        tw <= 0 && return Float64(dflt)
        idx = sortperm(vs)
        acc = 0.0
        for t in idx
            acc += ws[t]
            if acc >= 0.5 * tw - 1e-12
                return Float64(vs[t])
            end
        end
        return Float64(vs[idx[end]])
    end
    function local_cost(x, ax, t, R, C, rel, soth)
        if ax == 1
            R[x] = t; dv = abs(t - arow[x]); w = cwr[x]
        else
            C[x] = t; dv = abs(t - acol[x]); w = cwc[x]
        end
        cst = w * dv
        if soth + dv < cslb
            cst += sl_w * (cslb - soth - dv)
        end
        for p in nodepairs[x]
            pc, _ = paircost(p, R, C, rel)
            cst += pc
        end
        return cst
    end
    function recenter!(rel, R, C, rounds)
        A1 = build_adj(rel, 1)
        A2 = build_adj(rel, 2)
        for rd in 1:rounds
            moved = false
            for ax in 1:2
                pos = ax == 1 ? R : C
                sp = ax == 1 ? A1 : A2
                succ = sp[1]; pred = sp[2]
                lbv = ax == 1 ? rlb : clb
                ubv = ax == 1 ? rub : cub
                anc = ax == 1 ? arow : acol
                cw = ax == 1 ? cwr : cwc
                for x in 1:N
                    lo = lbv[x]
                    for (y, g, _) in pred[x]
                        lo = max(lo, pos[y] + g)
                    end
                    hi = ubv[x]
                    for (y, g, _) in succ[x]
                        hi = min(hi, pos[y] - g)
                    end
                    lo > hi && continue
                    stot = 0.0
                    for q in 1:N
                        stot += abs(R[q] - arow[q]) + abs(C[q] - acol[q])
                    end
                    cur = pos[x]
                    soth = stot - abs(cur - anc[x])
                    vs = Float64[anc[x]]
                    ws = Float64[max(cw[x], 0.0)]
                    for e in nodeedges[x]
                        y = eu[e] == x ? ev[e] : eu[e]
                        push!(vs, Float64(pos[y]))
                        push!(ws, max(ax == 1 ? wr[e] : wc[e], 0.0))
                    end
                    med = wmedian(vs, ws, cur)
                    bt = cur
                    bc = local_cost(x, ax, cur, R, C, rel, soth)
                    a = lo; b = hi
                    if b - a > 400
                        mi = round(Int, med)
                        a = max(lo, min(mi, cur) - 150)
                        b = min(hi, max(mi, cur) + 150)
                    end
                    for t in a:b
                        t == cur && continue
                        cc = local_cost(x, ax, t, R, C, rel, soth)
                        if cc < bc - 1e-9 || (cc <= bc + 1e-9 && abs(t - med) < abs(bt - med) - 1e-9)
                            bt = t; bc = cc
                        end
                    end
                    pos[x] = bt
                    if bt != cur
                        moved = true
                    end
                end
            end
            moved || break
        end
        return nothing
    end
    function tovals(R, C, res)
        vals = Dict{String,Float64}()
        for nm in vnames
            d = 0.0
            if haskey(vref, nm)
                d = min(max(0.0, vlb(nm)), vub(nm))
                if is_integer(vref[nm]) || is_binary(vref[nm])
                    d = round(d)
                end
            end
            vals[String(nm)] = d
        end
        for i in 1:N
            vals["row_$(i)"] = Float64(R[i]); vals["col_$(i)"] = Float64(C[i])
            vals["crow_$(i)"] = res.crow[i]; vals["ccol_$(i)"] = res.ccol[i]
        end
        for p in 1:P, k in 1:4
            vals["z_$(p)_$(k)"] = res.kz[p] == k ? 1.0 : 0.0
        end
        for e in 1:E
            vals["drow_$(e)"] = res.dr[e]; vals["dcol_$(e)"] = res.dc[e]
        end
        return vals
    end
    function verify(vals)
        worst = 0.0
        for (terms, lo, hi) in clist
            sv = 0.0
            for (vn, cf) in terms
                sv += cf * get(vals, vn, 0.0)
            end
            worst = max(worst, lo - sv, sv - hi)
        end
        for vv in allv
            nm = name(vv)
            haskey(vals, nm) || return Inf
            xv = vals[nm]
            isfinite(xv) || return Inf
            if has_lower_bound(vv)
                worst = max(worst, lower_bound(vv) - xv)
            end
            if has_upper_bound(vv)
                worst = max(worst, xv - upper_bound(vv))
            end
            if is_binary(vv)
                worst = max(worst, min(abs(xv), abs(xv - 1.0)), -xv, xv - 1.0)
            elseif is_integer(vv)
                worst = max(worst, abs(xv - round(xv)))
            end
        end
        return worst
    end
    function objval(vals)
        sv = 0.0
        for (vn, cf) in objc
            sv += cf * get(vals, vn, 0.0)
        end
        return sv
    end
    st = Ref{UInt64}(xor(UInt64(0x2545F4914F6CDD1D), UInt64(N * 1000003 + P * 7919 + E * 31)))
    function rnd()
        st[] = st[] * UInt64(0x5851F42D4C957F2D) + UInt64(0x14057B7EF767814F)
        return Float64(st[] >> 11) / 9007199254740992.0
    end
    pick(n) = 1 + min(n - 1, floor(Int, rnd() * n))
    t_dead = t_begin + max(0.0, min(0.85 * budget, budget - 1.5))
    t_A = t_begin + 0.3 * max(0.0, t_dead - t_begin)
    function phaseA(tlim)
        R0 = [round(Int, get(fsv, "row_$(i)", Float64(rlb[i]))) for i in 1:N]
        C0 = [round(Int, get(fsv, "col_$(i)", Float64(clb[i]))) for i in 1:N]
        rel = zeros(Int, P)
        for p in 1:P, k in 1:4
            if get(fsv, "z_$(p)_$(k)", 0.0) > 0.5
                rel[p] = k
            end
        end
        any(rel .== 0) && return nothing
        R = compact(rel, 1, R0)
        C = compact(rel, 2, C0)
        (R === nothing || C === nothing) && return nothing
        res = complete(rel, R, C)
        res === nothing && return nothing
        R1 = copy(R); C1 = copy(C)
        recenter!(rel, R1, C1, 6)
        r1 = complete(rel, R1, C1)
        if r1 !== nothing && r1.obj < res.obj
            R = R1; C = C1; res = r1
        end
        curR = R; curC = C; currel = copy(rel); curobj = res.obj
        bR = copy(R); bC = copy(C); brel = copy(rel); bres = res
        T0 = max(1.0, 0.02 * abs(curobj))
        Tend = T0 * 1e-3
        epairs = [p for p in 1:P if !isempty(pedges[p])]
        it = 0; lastimp = 0
        resetint = max(300, 10 * P)
        ta = time()
        span = max(1e-6, tlim - ta)
        while P > 0
            nowt = time()
            nowt >= tlim && break
            it += 1
            fr = min(1.0, (nowt - ta) / span)
            T = T0 * (Tend / T0)^fr
            p = (!isempty(epairs) && rnd() < 0.4) ? epairs[pick(length(epairs))] : pick(P)
            kn = pick(3)
            if kn >= currel[p]
                kn += 1
            end
            nrel = copy(currel)
            nrel[p] = kn
            if it - lastimp > resetint
                currel = copy(brel); curR = copy(bR); curC = copy(bC); curobj = bres.obj; lastimp = it
                continue
            end
            R2 = compact(nrel, 1, curR)
            R2 === nothing && continue
            C2 = compact(nrel, 2, curC)
            C2 === nothing && continue
            recenter!(nrel, R2, C2, 2)
            r2 = complete(nrel, R2, C2)
            r2 === nothing && continue
            d = r2.obj - curobj
            if d <= 1e-9 || rnd() < exp(-d / T)
                currel = nrel; curR = R2; curC = C2; curobj = r2.obj
                if r2.obj < bres.obj - 1e-9
                    bR = copy(R2); bC = copy(C2); brel = copy(nrel); bres = r2; lastimp = it
                end
            end
        end
        return (bR, bC, brel, bres, it)
    end
    gp = [max(gi[p, k], 1) for p in 1:P, k in 1:4]
    pid = zeros(Int, N, N)
    for p in 1:P
        pid[pI[p], pJ[p]] = p
        pid[pJ[p], pI[p]] = p
    end
    hasE = [!isempty(pedges[p]) for p in 1:P]
    enb = [Tuple{Int,Int}[] for _ in 1:N]
    for p in 1:P
        if hasE[p]
            push!(enb[pI[p]], (pJ[p], p)); push!(enb[pJ[p]], (pI[p], p))
        end
    end
    slackc(S) = S < cslb ? sl_w * (cslb - S) : 0.0
    function pfeas(p, R, C)
        i = pI[p]; j = pJ[p]
        dr = R[j] - R[i]; dc = C[j] - C[i]
        return dr >= gp[p, 1] || -dr >= gp[p, 2] || dc >= gp[p, 3] || -dc >= gp[p, 4]
    end
    function pok(p, k, R, C)
        i = pI[p]; j = pJ[p]
        d = k == 1 ? R[j] - R[i] : (k == 2 ? R[i] - R[j] : (k == 3 ? C[j] - C[i] : C[i] - C[j]))
        return d >= gp[p, k]
    end
    function pcost(p, R, C)
        bc = Inf; bk = 0
        for k in 1:4
            pok(p, k, R, C) || continue
            sc = 0.0
            for e in pedges[p]
                sc += ecostk(e, k, R, C)[1]
            end
            if sc < bc
                bc = sc; bk = k
            end
        end
        return bc, bk
    end
    anchdev(i, R, C) = abs(R[i] - arow[i]) + abs(C[i] - acol[i])
    function fullobj(R, C)
        tot = 0.0
        for p in 1:P
            if hasE[p]
                c, _ = pcost(p, R, C)
                isfinite(c) || return Inf
                tot += c
            else
                pfeas(p, R, C) || return Inf
            end
        end
        S = 0.0
        for i in 1:N
            a = abs(R[i] - arow[i]); b = abs(C[i] - acol[i])
            S += a + b
            tot += cwr[i] * a + cwc[i] * b
        end
        return tot + slackc(S)
    end
    function xcost(x, R, C, pres)
        for y in 1:N
            (y == x || !pres[y]) && continue
            p = pid[x, y]
            hasE[p] && continue
            pfeas(p, R, C) || return Inf
        end
        cst = cwr[x] * abs(R[x] - arow[x]) + cwc[x] * abs(C[x] - acol[x])
        for (y, p) in enb[x]
            pres[y] || continue
            pc, _ = pcost(p, R, C)
            isfinite(pc) || return Inf
            cst += pc
        end
        return cst
    end
    maxcells = 12000
    function best_cell(x, R, C, pres, Soth, allp)
        r0 = R[x]; c0 = C[x]
        ra = rlb[x]; rb = rub[x]; ca = clb[x]; cb = cub[x]
        if (rb - ra + 1) * (cb - ca + 1) > maxcells
            hw = max(5, floor(Int, sqrt(maxcells) / 2))
            ra = max(rlb[x], r0 - hw); rb = min(rub[x], r0 + hw)
            ca = max(clb[x], c0 - hw); cb = min(cub[x], c0 + hw)
        end
        br = r0; bcc = c0
        bv = xcost(x, R, C, pres)
        if isfinite(bv) && allp
            bv += slackc(Soth + anchdev(x, R, C))
        end
        for r in ra:rb
            R[x] = r
            for c in ca:cb
                C[x] = c
                v = xcost(x, R, C, pres)
                v < bv - 1e-9 || continue
                if allp
                    v += slackc(Soth + abs(r - arow[x]) + abs(c - acol[x]))
                end
                if v < bv - 1e-9
                    bv = v; br = r; bcc = c
                end
            end
        end
        R[x] = r0; C[x] = c0
        return br, bcc, bv
    end
    function shift!(R, C, ax, t, side, dl)
        pos = ax == 1 ? R : C
        lbv = ax == 1 ? rlb : clb
        ubv = ax == 1 ? rub : cub
        for i in 1:N
            if (side == 1 ? pos[i] >= t : pos[i] <= t)
                np = pos[i] + dl
                (np < lbv[i] || np > ubv[i]) && return false
            end
        end
        for i in 1:N
            if (side == 1 ? pos[i] >= t : pos[i] <= t)
                pos[i] += dl
            end
        end
        return true
    end
    function descent!(R, C, tlim)
        pres = trues(N)
        for rd in 1:200
            improved = false
            for x in 1:N
                time() > tlim && return nothing
                S = 0.0
                for i in 1:N
                    S += anchdev(i, R, C)
                end
                Soth = S - anchdev(x, R, C)
                br, bc, bv = best_cell(x, R, C, pres, Soth, true)
                if br != R[x] || bc != C[x]
                    R[x] = br; C[x] = bc; improved = true
                end
            end
            cur = fullobj(R, C)
            for ax in 1:2
                pos = ax == 1 ? R : C
                ths = sort(unique(pos))
                for t in ths, side in 1:2, dl in (-1, 1, -2, 2)
                    old = copy(pos)
                    if shift!(R, C, ax, t, side, dl)
                        v = fullobj(R, C)
                        if v < cur - 1e-9
                            cur = v; improved = true
                        else
                            copyto!(pos, old)
                        end
                    end
                end
            end
            improved || break
        end
        return nothing
    end
    function lns!(R, C)
        k = min(N, 1 + pick(min(4, N)))
        x = pick(N)
        pres = trues(N)
        pres[x] = false
        rem = [x]
        cand = sort([y for y in 1:N if y != x], by = y -> (abs(R[y] - R[x]) + abs(C[y] - C[x]), y))
        for y in cand
            length(rem) >= k && break
            if rnd() < 0.6
                push!(rem, y); pres[y] = false
            end
        end
        for t in length(rem):-1:2
            s = pick(t)
            tmp = rem[t]; rem[t] = rem[s]; rem[s] = tmp
        end
        for (idx, y) in enumerate(rem)
            placed = false
            if idx == 1 && rnd() < 0.25
                for tr in 1:40
                    R[y] = rlb[y] + pick(rub[y] - rlb[y] + 1) - 1
                    C[y] = clb[y] + pick(cub[y] - clb[y] + 1) - 1
                    if isfinite(xcost(y, R, C, pres))
                        placed = true
                        break
                    end
                end
            end
            if !placed
                br, bc, bv = best_cell(y, R, C, pres, 0.0, false)
                isfinite(bv) || return false
                R[y] = br; C[y] = bc
            end
            pres[y] = true
        end
        return true
    end
    function phaseB(R0, C0, tlim)
        R = copy(R0); C = copy(C0)
        isfinite(fullobj(R, C)) || return nothing
        descent!(R, C, tlim)
        curR = copy(R); curC = copy(C); curv = fullobj(R, C)
        isfinite(curv) || return nothing
        bestR = copy(R); bestC = copy(C); bestv = curv
        T0 = max(1.0, 0.004 * abs(bestv)); Tend = T0 * 0.02
        ta = time(); span = max(1e-6, tlim - ta)
        it = 0; lastimp = 0
        while N >= 2 && time() < tlim
            it += 1
            fr = min(1.0, (time() - ta) / span)
            T = T0 * (Tend / T0)^fr
            if it - lastimp > 40
                curR = copy(bestR); curC = copy(bestC); curv = bestv; lastimp = it
            end
            R = copy(curR); C = copy(curC)
            u = rnd()
            okm = true
            if u < 0.65
                okm = lns!(R, C)
            elseif u < 0.82
                a = pick(N); b = pick(N)
                a == b && continue
                ra_ = R[a]; ca_ = C[a]
                R[a] = R[b]; C[a] = C[b]; R[b] = ra_; C[b] = ca_
                okm = R[a] >= rlb[a] && R[a] <= rub[a] && C[a] >= clb[a] && C[a] <= cub[a] && R[b] >= rlb[b] && R[b] <= rub[b] && C[b] >= clb[b] && C[b] <= cub[b]
            else
                ax = pick(2)
                pos = ax == 1 ? R : C
                t = pos[pick(N)]
                side = pick(2)
                dl = pick(6) * (rnd() < 0.5 ? -1 : 1)
                okm = shift!(R, C, ax, t, side, dl)
            end
            okm || continue
            isfinite(fullobj(R, C)) || continue
            descent!(R, C, tlim)
            v = fullobj(R, C)
            isfinite(v) || continue
            if v < curv - 1e-9 || rnd() < exp(-(v - curv) / T)
                curR = R; curC = C; curv = v
                if v < bestv - 1e-9
                    bestR = copy(R); bestC = copy(C); bestv = v; lastimp = it
                end
            end
        end
        return (bestR, bestC, bestv, it)
    end
    function mkvals(R, C)
        kz = zeros(Int, P); drv = zeros(E); dcv = zeros(E)
        for p in 1:P
            if hasE[p]
                pc, pk = pcost(p, R, C)
                (pk == 0 || !isfinite(pc)) && return nothing
                kz[p] = pk
                for e in pedges[p]
                    _, a, b = ecostk(e, pk, R, C)
                    drv[e] = a; dcv[e] = b
                end
            else
                fk = 0
                for k in 1:4
                    if pok(p, k, R, C)
                        fk = k
                        break
                    end
                end
                fk == 0 && return nothing
                kz[p] = fk
            end
        end
        crw = [abs(R[i] - arow[i]) for i in 1:N]
        ccl = [abs(C[i] - acol[i]) for i in 1:N]
        ssum = sum(crw) + sum(ccl)
        if ssum < cslb
            slk = cslb - ssum + 1e-9
            if sl_row
                crw[sl_i] += slk
            else
                ccl[sl_i] += slk
            end
        end
        res = (obj = 0.0, kz = kz, dr = drv, dc = dcv, crow = crw, ccol = ccl)
        return tovals(R, C, res)
    end
    try
        fo = objval(fsv)
        bestvals = nothing
        bestobj = fo
        src = "none"
        sR = [round(Int, get(fsv, "row_$(i)", Float64(rlb[i]))) for i in 1:N]
        sC = [round(Int, get(fsv, "col_$(i)", Float64(clb[i]))) for i in 1:N]
        ra = nothing
        try
            ra = phaseA(t_A)
        catch
            ra = nothing
        end
        if ra !== nothing
            va = tovals(ra[1], ra[2], ra[4])
            if verify(va) <= 1e-6
                oa = objval(va)
                if oa < bestobj - 1e-7
                    bestvals = va; bestobj = oa; src = "relSA"
                end
            end
            if isfinite(fullobj(ra[1], ra[2]))
                sR = copy(ra[1]); sC = copy(ra[2])
            end
        end
        rb = nothing
        itB = 0
        if isfinite(fullobj(sR, sC))
            try
                rb = phaseB(sR, sC, t_dead)
            catch
                rb = nothing
            end
        end
        if rb !== nothing
            itB = rb[4]
            vb = mkvals(rb[1], rb[2])
            if vb !== nothing && verify(vb) <= 1e-6
                ob = objval(vb)
                if ob < bestobj - 1e-7
                    bestvals = vb; bestobj = ob; src = "ils"
                end
            end
        end
        bestvals === nothing && return keep
        return Dict{String,Any}("method" => "agent_generated", "variables" => bestvals, "diagnostics" => Dict{String,Any}("improved" => true, "source" => src, "objective" => bestobj, "start_objective" => fo, "ils_iterations" => itB))
    catch
        return keep
    end
    return keep
end
