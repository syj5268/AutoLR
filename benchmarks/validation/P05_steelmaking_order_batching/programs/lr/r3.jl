function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    soft = t0 + 0.15 * budget
    hard = t0 + 0.32 * budget
    m = lr.original.model
    sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    allv = all_variables(m)
    ordid = Dict{Int,Int}()
    lotid = Dict{Int,Int}()
    ordlist = Int[]
    lotlist = Int[]
    xs = Tuple{Int,Int,VariableRef}[]
    zs = Tuple{Int,Int,VariableRef}[]
    ys = Tuple{Int,VariableRef}[]
    others = VariableRef[]
    for v in allv
        nm = name(v)
        parts = split(nm, '_')
        placed = false
        if length(parts) == 3 && (parts[1] == "x" || parts[1] == "z")
            ii = tryparse(Int, parts[2])
            jj = tryparse(Int, parts[3])
            if ii !== nothing && jj !== nothing
                if parts[1] == "x"
                    push!(xs, (ii, jj, v))
                else
                    push!(zs, (ii, jj, v))
                end
                placed = true
            end
        elseif length(parts) == 2 && parts[1] == "y"
            jj = tryparse(Int, parts[2])
            if jj !== nothing
                push!(ys, (jj, v))
                placed = true
            end
        end
        placed || push!(others, v)
    end
    arcO = Int[]
    arcL = Int[]
    xref = VariableRef[]
    arcmap = Dict{Tuple{Int,Int},Int}()
    for (ii, jj, v) in xs
        kk = get(ordid, ii, 0)
        if kk == 0
            push!(ordlist, ii)
            kk = length(ordlist)
            ordid[ii] = kk
        end
        ll = get(lotid, jj, 0)
        if ll == 0
            push!(lotlist, jj)
            ll = length(lotlist)
            lotid[jj] = ll
        end
        push!(arcO, kk)
        push!(arcL, ll)
        push!(xref, v)
        arcmap[(ii, jj)] = length(xref)
    end
    for (jj, v) in ys
        if !haskey(lotid, jj)
            push!(lotlist, jj)
            lotid[jj] = length(lotlist)
        end
    end
    nA = length(xref)
    nO = length(ordlist)
    nL = length(lotlist)
    zref = Vector{Union{Nothing,VariableRef}}(nothing, nA)
    for (ii, jj, v) in zs
        a0 = get(arcmap, (ii, jj), 0)
        if a0 > 0 && zref[a0] === nothing
            zref[a0] = v
        else
            push!(others, v)
        end
    end
    yref = Vector{Union{Nothing,VariableRef}}(nothing, nL)
    for (jj, v) in ys
        l0 = lotid[jj]
        if yref[l0] === nothing
            yref[l0] = v
        else
            push!(others, v)
        end
    end
    xname = [name(v) for v in xref]
    zname = [zref[a] === nothing ? "" : name(zref[a]) for a in 1:nA]
    yname = [yref[l] === nothing ? "" : name(yref[l]) for l in 1:nL]
    xub = [has_upper_bound(v) ? upper_bound(v) : Inf for v in xref]
    varinfo = Dict{VariableRef,Tuple{Int,Int}}()
    for a in 1:nA
        varinfo[xref[a]] = (1, a)
        if zref[a] !== nothing
            varinfo[zref[a]] = (2, a)
        end
    end
    for l in 1:nL
        if yref[l] !== nothing
            varinfo[yref[l]] = (3, l)
        end
    end
    wTo = fill(Inf, nO)
    for a in 1:nA
        wTo[arcO[a]] = min(wTo[arcO[a]], xub[a])
    end
    wminA = zeros(nA)
    wmaxA = fill(Inf, nA)
    Tl = zeros(nL)
    Pref = Ref(-1)
    for (F, S) in list_of_constraint_types(m)
        F <: GenericAffExpr || continue
        sense = S <: MOI.LessThan ? 1 : (S <: MOI.GreaterThan ? -1 : (S <: MOI.EqualTo ? 0 : 99))
        sense == 99 && continue
        for cref in all_constraints(m, F, S)
            co = constraint_object(cref)
            f = co.func
            rhs = MOI.constant(co.set) - f.constant
            nx = 0; nz = 0; ny = 0; no = 0
            ax = 0.0; az = 0.0; ay = 0.0
            xa = 0; za = 0; ya = 0
            ok1 = 0; same = true
            for (v, cf) in f.terms
                cf == 0.0 && continue
                vi = get(varinfo, v, (0, 0))
                if vi[1] == 1
                    nx += 1; ax = cf; xa = vi[2]
                    if ok1 == 0
                        ok1 = arcO[xa]
                    elseif ok1 != arcO[xa]
                        same = false
                    end
                elseif vi[1] == 2
                    nz += 1; az = cf; za = vi[2]
                elseif vi[1] == 3
                    ny += 1; ay = cf; ya = vi[2]
                else
                    no += 1
                end
            end
            no > 0 && continue
            if nx == 1 && nz == 1 && ny == 0 && xa == za && abs(rhs) < 1e-9 && sense != 0
                a1 = sense * ax; b1 = sense * az
                if a1 < 0 && b1 > 0
                    wminA[xa] = max(wminA[xa], b1 / (-a1))
                elseif a1 > 0 && b1 < 0
                    wmaxA[xa] = min(wmaxA[xa], -b1 / a1)
                end
            elseif nx >= 1 && nz == 0 && ny == 1 && abs(rhs) < 1e-9 && sense != 0
                a1 = sense * ax; b1 = sense * ay
                if a1 > 0 && b1 < 0
                    Tl[ya] = -b1 / a1
                end
            elseif nx == 0 && nz == 0 && ny >= 1 && sense == 0 && ay != 0.0
                Pref[] = round(Int, rhs / ay)
            elseif nx >= 1 && nz == 0 && ny == 0 && sense == 1 && same && ax > 0
                wTo[ok1] = min(wTo[ok1], rhs / ax)
            end
        end
    end
    P = Pref[]
    for k in 1:nO
        if !isfinite(wTo[k])
            wTo[k] = 1.0e6
        end
    end
    for a in 1:nA
        if wminA[a] > wmaxA[a] + 1e-12
            wminA[a] = Inf
        end
    end
    cxA = zeros(nA); czA = zeros(nA); cyL = zeros(nL)
    objf = objective_function(m)
    objconst = Float64(objf.constant)
    objvn = String[]; objvc = Float64[]
    for (v, cf) in objf.terms
        push!(objvn, name(v)); push!(objvc, sgn * cf)
        vi = get(varinfo, v, (0, 0))
        if vi[1] == 1
            cxA[vi[2]] += cf
        elseif vi[1] == 2
            czA[vi[2]] += cf
        elseif vi[1] == 3
            cyL[vi[2]] += cf
        end
    end
    costA = sgn .* cxA; costZ = sgn .* czA; costY = sgn .* cyL
    ordArcs = [Int[] for _ in 1:nO]; lotArcs = [Int[] for _ in 1:nL]
    for a in 1:nA
        push!(ordArcs[arcO[a]], a); push!(lotArcs[arcL[a]], a)
    end
    aggx = zeros(nA); aggy = zeros(nL)
    hasagg = false
    apr = get(raw_data, "aggregate_primal", nothing)
    if apr isa AbstractDict
        avr = get(apr, "variables", nothing)
        if avr isa AbstractDict
            hasagg = true
            for a in 1:nA
                val = get(avr, xname[a], 0.0)
                aggx[a] = (val isa Number && isfinite(Float64(val))) ? max(0.0, Float64(val)) : 0.0
            end
            for l in 1:nL
                if yref[l] !== nothing
                    val = get(avr, yname[l], 0.0)
                    aggy[l] = (val isa Number && isfinite(Float64(val))) ? max(0.0, Float64(val)) : 0.0
                end
            end
        end
    end
    lam = zeros(nO)
    dvr = get(raw_data, "dual_variables", nothing)
    if dvr isa AbstractVector
        try
            rdat = lr.relaxed_data
            for r in 1:min(length(rdat), length(dvr))
                rn = string(rdat[r].name)
                if startswith(rn, "c2")
                    pr = split(rn, '_')
                    io = tryparse(Int, pr[end])
                    dval = dvr[r]
                    if io !== nothing && haskey(ordid, io) && dval isa Number
                        lam[ordid[io]] = abs(Float64(dval))
                    end
                end
            end
        catch
        end
    end
    lmax = maximum(lam; init = 0.0)
    pcost = zeros(nA)
    for a in 1:nA
        k = arcO[a]
        pcost[a] = costA[a] - 1e-7 * min(1.0, aggx[a] / max(wTo[k], 1e-9)) + 1e-8 * lam[k] / (1.0 + lmax)
    end
    prof = [a for a in 1:nA if costA[a] < -1e-9 && isfinite(wminA[a]) && Tl[arcL[a]] > 0.0]
    sort!(prof, by = a -> (pcost[a], a))
    np = length(prof)
    NN = nO + nL + 2
    TN = NN
    base1 = 2 * nO
    base2 = 2 * nO + 2 * np
    NE = base2 + 2 * nL
    eto = zeros(Int, NE); efr = zeros(Int, NE); ecost = zeros(NE); ecap = zeros(NE)
    for k in 1:nO
        e = 2 * k - 1
        efr[e] = 1; eto[e] = 1 + k; efr[e+1] = 1 + k; eto[e+1] = 1
    end
    for p in 1:np
        a = prof[p]; e = base1 + 2 * p - 1
        u = 1 + arcO[a]; w = 1 + nO + arcL[a]
        efr[e] = u; eto[e] = w; ecost[e] = pcost[a]
        efr[e+1] = w; eto[e+1] = u; ecost[e+1] = -pcost[a]
    end
    for l in 1:nL
        e = base2 + 2 * l - 1; u = 1 + nO + l
        efr[e] = u; eto[e] = TN; efr[e+1] = TN; eto[e+1] = u
    end
    adjptr = ones(Int, NN + 1)
    degc = zeros(Int, NN)
    for e in 1:NE
        degc[efr[e]] += 1
    end
    for nd in 1:NN
        adjptr[nd+1] = adjptr[nd] + degc[nd]
    end
    adje = zeros(Int, NE)
    fillp = adjptr[1:NN]
    for e in 1:NE
        u = efr[e]; adje[fillp[u]] = e; fillp[u] += 1
    end
    dist = fill(Inf, NN); prev = zeros(Int, NN); done = falses(NN); pot = zeros(NN)
    hk = Float64[]; hv = Int[]
    osum = zeros(nO); lload = zeros(nL)
    gsup = zeros(nO); gcap = zeros(nL)
    eligible = [yref[l] !== nothing for l in 1:nL]
    aggload = zeros(nL)
    for a in 1:nA
        aggload[arcL[a]] += aggx[a]
    end
    prio = [Tl[l] > 0.0 ? aggload[l] / Tl[l] : 0.0 for l in 1:nL]
    function hpush!(key, node)
        push!(hk, key); push!(hv, node)
        local i = length(hk)
        while i > 1
            local pp = i >> 1
            if hk[pp] > hk[i]
                hk[pp], hk[i] = hk[i], hk[pp]
                hv[pp], hv[i] = hv[i], hv[pp]
                i = pp
            else
                break
            end
        end
        return nothing
    end
    function hpop!()
        local key = hk[1]; local node = hv[1]
        local lk = pop!(hk); local lv = pop!(hv)
        local n = length(hk)
        local i = 1
        if n > 0
            hk[1] = lk; hv[1] = lv
            while true
                local lc = 2 * i; local rc = lc + 1; local sm = i
                if lc <= n && hk[lc] < hk[sm]; sm = lc; end
                if rc <= n && hk[rc] < hk[sm]; sm = rc; end
                sm == i && break
                hk[sm], hk[i] = hk[i], hk[sm]
                hv[sm], hv[i] = hv[i], hv[sm]
                i = sm
            end
        end
        return key, node
    end
    function dijkstra!(stopT::Bool)
        fill!(dist, Inf); fill!(done, false)
        empty!(hk); empty!(hv)
        dist[1] = 0.0
        hpush!(0.0, 1)
        while !isempty(hk)
            local du, u
            du, u = hpop!()
            done[u] && continue
            done[u] = true
            (stopT && u == TN) && return nothing
            local pu = pot[u]
            for idx in adjptr[u]:(adjptr[u+1]-1)
                local e = adje[idx]
                ecap[e] > 1e-12 || continue
                local w = eto[e]
                done[w] && continue
                local rc = ecost[e] + pu - pot[w]
                if rc < 0.0; rc = 0.0; end
                local ndv = du + rc
                if ndv < dist[w]
                    dist[w] = ndv; prev[w] = e; hpush!(ndv, w)
                end
            end
        end
        return nothing
    end
    function solve_flow!(capL, hdl)
        for k in 1:nO
            ecap[2*k-1] = wTo[k]; ecap[2*k] = 0.0
        end
        for p in 1:np
            local e = base1 + 2 * p - 1
            ecap[e] = wTo[arcO[prof[p]]]; ecap[e+1] = 0.0
        end
        for l in 1:nL
            local e = base2 + 2 * l - 1
            ecap[e] = max(capL[l], 0.0); ecap[e+1] = 0.0
        end
        fill!(pot, 0.0)
        for p in 1:np
            local e = base1 + 2 * p - 1
            local w = eto[e]
            if ecost[e] < pot[w]; pot[w] = ecost[e]; end
        end
        local mt = 0.0
        for l in 1:nL
            mt = min(mt, pot[1 + nO + l])
        end
        pot[TN] = mt
        local it = 0
        while true
            it += 1
            if (it & 15) == 0 && time() > hdl
                return false
            end
            dijkstra!(true)
            local dt = dist[TN]
            isfinite(dt) || break
            for nd in 1:NN
                local d = dist[nd]
                pot[nd] += (d < dt ? d : dt)
            end
            (pot[TN] - pot[1]) >= -1e-10 && break
            local bn = Inf
            local w = TN
            while w != 1
                local e = prev[w]
                bn = min(bn, ecap[e]); w = efr[e]
            end
            bn <= 1e-12 && break
            w = TN
            while w != 1
                local e = prev[w]
                ecap[e] -= bn
                ecap[isodd(e) ? e + 1 : e - 1] += bn
                w = efr[e]
            end
        end
        return true
    end
    function snapdown(v, a)
        v <= 1e-12 && return 0.0
        local lo = wminA[a]; local hi = wmaxA[a]
        lo <= 1e-12 && return v
        isinf(lo) && return 0.0
        local kq = floor(v / lo + 1e-10)
        kq < 1.0 && return 0.0
        isinf(hi) && return v
        return v <= kq * hi ? v : kq * hi
    end
    function snapup(v, a)
        v <= 1e-12 && return 0.0
        local lo = wminA[a]; local hi = wmaxA[a]
        lo <= 1e-12 && return v
        isinf(lo) && return Inf
        isinf(hi) && return max(v, lo)
        local kq = max(1.0, ceil(v / hi - 1e-10))
        return kq * lo <= v ? v : kq * lo
    end
    function isfeas(v, a)
        v <= 1e-12 && return true
        return snapdown(v, a) >= v - 1e-9
    end
    function zval(v, a)
        v <= 1e-12 && return 0.0
        local lo = wminA[a]; local hi = wmaxA[a]
        local zz = isinf(hi) ? 1.0 : max(1.0, ceil(v / hi - 1e-10))
        if lo > 1e-12 && isfinite(lo) && zz * lo > v + 1e-7
            zz = max(1.0, floor(v / lo + 1e-10))
        end
        return zz
    end
    function setx!(xv, a, nv)
        local d = nv - xv[a]
        xv[a] = nv; osum[arcO[a]] += d; lload[arcL[a]] += d
        return nothing
    end
    function recompute!(xv)
        fill!(osum, 0.0); fill!(lload, 0.0)
        for a in 1:nA
            osum[arcO[a]] += xv[a]; lload[arcL[a]] += xv[a]
        end
        return nothing
    end
    function repair!(xv, capL)
        for a in 1:nA
            local v = xv[a]
            v > 0.0 || continue
            isfeas(v, a) && continue
            local k = arcO[a]; local l = arcL[a]
            local up = snapup(v, a); local dn = snapdown(v, a)
            local f = v - dn
            local oslack = wTo[k] - osum[k] + f
            local bestr = 0.0; local rb = 0; local rval = 0.0
            for b in ordArcs[k]
                (b == a || costA[b] >= 0.0) && continue
                local lb = arcL[b]
                local room = min(oslack, capL[lb] - lload[lb])
                room > 1e-9 || continue
                local nv = snapdown(xv[b] + room, b)
                nv > xv[b] + 1e-9 || continue
                local g = costA[b] * (nv - xv[b])
                if g < bestr
                    bestr = g; rb = b; rval = nv
                end
            end
            local best = -costA[a] * f + bestr
            local act = 1; local bb = 0; local bval = 0.0
            local du = up - v
            local os = wTo[k] - osum[k]; local ls = capL[l] - lload[l]
            local need = 0.0
            if isfinite(du) && du > 0.0
                if du <= os + 1e-9 && du <= ls + 1e-9
                    local cu = costA[a] * du
                    if cu < best; best = cu; act = 2; end
                elseif du <= ls + 1e-9
                    need = du - max(os, 0.0)
                    for b in ordArcs[k]
                        (b == a || xv[b] <= 0.0) && continue
                        local nb = snapdown(xv[b] - need, b)
                        local cc = costA[a] * du + costA[b] * (nb - xv[b])
                        if cc < best; best = cc; act = 3; bb = b; bval = nb; end
                    end
                elseif du <= os + 1e-9
                    need = du - max(ls, 0.0)
                    for b in lotArcs[l]
                        (b == a || xv[b] <= 0.0) && continue
                        local nb = snapdown(xv[b] - need, b)
                        local cc = costA[a] * du + costA[b] * (nb - xv[b])
                        if cc < best; best = cc; act = 4; bb = b; bval = nb; end
                    end
                end
            end
            if act == 1
                setx!(xv, a, dn)
                rb > 0 && setx!(xv, rb, rval)
            else
                setx!(xv, a, up)
                bb > 0 && setx!(xv, bb, bval)
            end
        end
        return nothing
    end
    function fillpass!(xv, capL)
        for a in prof
            local k = arcO[a]; local l = arcL[a]
            local room = min(wTo[k] - osum[k], capL[l] - lload[l])
            room > 1e-9 || continue
            isfeas(xv[a], a) || continue
            local nv = snapdown(xv[a] + room, a)
            if nv > xv[a] + 1e-9
                setx!(xv, a, nv)
            end
        end
        return nothing
    end
    function polish!(xv, capL)
        local changed = false
        for a in prof
            local k = arcO[a]; local l = arcL[a]
            (capL[l] - lload[l]) > 1e-9 || continue
            isfeas(xv[a], a) || continue
            for b in ordArcs[k]
                (b == a || xv[b] <= 0.0 || costA[b] <= costA[a] + 1e-9) && continue
                local lsn = capL[l] - lload[l]
                lsn > 1e-9 || break
                local osn = max(wTo[k] - osum[k], 0.0)
                local nb = snapdown(xv[b] - max(0.0, lsn - osn), b)
                local room = min(osn + (xv[b] - nb), lsn)
                local na = snapdown(xv[a] + room, a)
                local inc = na - xv[a]
                inc > 1e-9 || continue
                local nb2 = snapdown(xv[b] - max(0.0, inc - osn), b)
                local delta = costA[a] * inc + costA[b] * (nb2 - xv[b])
                if delta < -1e-9
                    setx!(xv, b, nb2)
                    setx!(xv, a, na)
                    changed = true
                end
            end
        end
        return changed
    end
    function safety!(xv, capL)
        for k in 1:nO
            local ex = osum[k] - wTo[k]
            ex > 1e-9 || continue
            for a in ordArcs[k]
                xv[a] > 0.0 || continue
                setx!(xv, a, snapdown(max(0.0, xv[a] - ex), a))
                ex = osum[k] - wTo[k]
                ex > 1e-9 || break
            end
        end
        for l in 1:nL
            local ex = lload[l] - max(capL[l], 0.0)
            ex > 1e-9 || continue
            for a in lotArcs[l]
                xv[a] > 0.0 || continue
                setx!(xv, a, snapdown(max(0.0, xv[a] - ex), a))
                ex = lload[l] - max(capL[l], 0.0)
                ex > 1e-9 || break
            end
        end
        for a in 1:nA
            if xv[a] > 0.0 && (xv[a] < 1e-9 || !isfeas(xv[a], a))
                setx!(xv, a, xv[a] < 1e-9 ? 0.0 : snapdown(xv[a], a))
            end
        end
        return nothing
    end
    function finish!(xv, capL)
        for a in 1:nA
            if xv[a] < 1e-9; xv[a] = 0.0; end
        end
        recompute!(xv)
        repair!(xv, capL)
        fillpass!(xv, capL)
        for rr in 1:4
            polish!(xv, capL) || break
            fillpass!(xv, capL)
        end
        safety!(xv, capL)
        return nothing
    end
    function greedy_x!(xv, capL)
        fill!(xv, 0.0)
        for k in 1:nO; gsup[k] = wTo[k]; end
        for l in 1:nL; gcap[l] = max(capL[l], 0.0); end
        local tot = 0.0
        for a in prof
            local k = arcO[a]; local l = arcL[a]
            local amt = min(gsup[k], gcap[l])
            if amt > 1e-12
                xv[a] = amt; gsup[k] -= amt; gcap[l] -= amt; tot += costA[a] * amt
            end
        end
        return tot
    end
    function objval(xv, yv)
        local s = 0.0
        for a in 1:nA
            s += costA[a] * xv[a]
            if costZ[a] != 0.0
                s += costZ[a] * zval(xv[a], a)
            end
        end
        for l in 1:nL
            s += costY[l] * yv[l]
        end
        return s
    end
    function dictobj(d)
        local s = 0.0
        for q in 1:length(objvn)
            s += objvc[q] * get(d, objvn[q], 0.0)
        end
        return s
    end
    function evaluate(yv::Vector{Int}, hdl)
        local capL = Float64[Tl[l] * yv[l] for l in 1:nL]
        local okf = solve_flow!(capL, hdl)
        if !okf
            return (false, Inf, zeros(0), zeros(0), zeros(0))
        end
        local xv = zeros(nA)
        for p in 1:np
            xv[prof[p]] = ecap[base1 + 2 * p]
        end
        local fl = zeros(nL)
        for a in 1:nA
            fl[arcL[a]] += xv[a]
        end
        dijkstra!(false)
        local Dl = zeros(nL)
        for l in 1:nL
            local nd = 1 + nO + l
            Dl[l] = isfinite(dist[nd]) ? dist[nd] + pot[nd] - pot[1] : Inf
        end
        finish!(xv, capL)
        return (true, objval(xv, yv), xv, Dl, fl)
    end
    function build_vars(xv, yv)
        local vars = Dict{String,Float64}()
        for a in 1:nA
            local xx = min(max(xv[a], 0.0), xub[a])
            if xx < 1e-9; xx = 0.0; end
            vars[xname[a]] = xx
            if zref[a] !== nothing
                vars[zname[a]] = zval(xx, a)
            end
        end
        for l in 1:nL
            if yref[l] !== nothing
                vars[yname[l]] = Float64(yv[l])
            end
        end
        for v in others
            local val = 0.0
            if is_fixed(v)
                val = fix_value(v)
            else
                if has_lower_bound(v); val = max(val, lower_bound(v)); end
                if has_upper_bound(v); val = min(val, upper_bound(v)); end
            end
            if is_binary(v) || is_integer(v)
                val = round(val)
            end
            vars[name(v)] = val
        end
        for nm2 in lr.original.variable_names
            haskey(vars, nm2) || (vars[nm2] = 0.0)
        end
        return vars
    end
    function yvec_from(vv)
        local yf = zeros(nL)
        for l in 1:nL
            eligible[l] || continue
            local val = get(vv, yname[l], 0.0)
            if val isa Number
                local fv = Float64(val)
                if isfinite(fv); yf[l] = max(0.0, fv); end
            end
        end
        return yf
    end
    function to_int_P(yf, pr)
        local yi = zeros(Int, nL)
        for l in 1:nL
            eligible[l] || continue
            local fv = yf[l]
            isfinite(fv) || continue
            yi[l] = max(0, floor(Int, fv + 1e-6))
        end
        local s = sum(yi)
        local target = P >= 0 ? P : s
        while s < target
            local bl = 0; local bs = -Inf
            for l in 1:nL
                eligible[l] || continue
                local sc = (yf[l] - yi[l]) + 1e-6 * pr[l]
                if sc > bs; bs = sc; bl = l; end
            end
            bl == 0 && break
            yi[bl] += 1; s += 1
        end
        while s > target
            local bl = 0; local bs = Inf
            for l in 1:nL
                (eligible[l] && yi[l] > 0) || continue
                local sc = (yf[l] - yi[l]) + 1e-6 * pr[l]
                if sc < bs; bs = sc; bl = l; end
            end
            bl == 0 && break
            yi[bl] -= 1; s -= 1
        end
        return yi
    end
    cands = Vector{Vector{Int}}()
    seen = Set{Vector{Int}}()
    function addc!(yi)
        if !(yi in seen)
            push!(seen, yi); push!(cands, yi)
        end
        return nothing
    end
    if hasagg
        addc!(to_int_P(aggy, prio))
        sp = sum(prio)
        if sp > 0 && P > 0
            addc!(to_int_P(prio .* (P / sp), prio))
        end
    end
    rv = get(raw_data, "variables", nothing)
    if rv isa AbstractDict
        addc!(to_int_P(yvec_from(rv), prio))
    end
    nit = 0
    itr = get(raw_data, "iterates", nothing)
    if itr isa AbstractVector
        for idx in length(itr):-1:1
            time() > soft && break
            itv = itr[idx]
            itv isa AbstractDict || continue
            ivv = get(itv, "variables", nothing)
            ivv isa AbstractDict || continue
            addc!(to_int_P(yvec_from(ivv), prio))
            nit += 1
        end
    end
    if isempty(cands)
        ne = count(eligible)
        yf0 = [eligible[l] ? max(P, 0) / max(ne, 1) : 0.0 for l in 1:nL]
        addc!(to_int_P(yf0, prio))
    end
    tmpx = zeros(nA)
    scores = zeros(length(cands))
    for ci in 1:length(cands)
        cy = cands[ci]
        capc = Float64[Tl[l] * cy[l] for l in 1:nL]
        sc = greedy_x!(tmpx, capc)
        for l in 1:nL
            sc += costY[l] * cy[l]
        end
        scores[ci] = sc
    end
    ordc = sortperm(scores)
    c1 = cands[ordc[1]]
    cap1 = Float64[Tl[l] * c1[l] for l in 1:nL]
    bestx = zeros(nA)
    greedy_x!(bestx, cap1)
    finish!(bestx, cap1)
    besty = copy(c1)
    bestobj = objval(bestx, besty)
    nflow = 0
    for r in 1:min(6, length(ordc))
        time() > soft && break
        cy = cands[ordc[r]]
        res = evaluate(cy, hard)
        res[1] || break
        nflow += 1
        if res[2] < bestobj - 1e-9
            bestobj = res[2]; bestx = res[3]; besty = copy(cy)
        end
    end
    vars = build_vars(bestx, besty)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("n_candidates" => length(cands), "n_iterates_used" => nit, "n_flow" => nflow, "obj_est" => sgn * bestobj + objconst))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    hard = t0 + 0.9 * budget
    tabu_end = t0 + 0.55 * budget
    fsvars = Dict{String,Float64}()
    for (kname, kval) in feasible_solution
        fsvars[string(kname)] = kval isa Number ? Float64(kval) : 0.0
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fsvars, "diagnostics" => Dict{String,Any}("improved" => false))
    m = lr.original.model
    sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    allv = all_variables(m)
    ordid = Dict{Int,Int}()
    lotid = Dict{Int,Int}()
    ordlist = Int[]
    lotlist = Int[]
    xs = Tuple{Int,Int,VariableRef}[]
    zs = Tuple{Int,Int,VariableRef}[]
    ys = Tuple{Int,VariableRef}[]
    others = VariableRef[]
    for v in allv
        nm = name(v)
        parts = split(nm, '_')
        placed = false
        if length(parts) == 3 && (parts[1] == "x" || parts[1] == "z")
            ii = tryparse(Int, parts[2])
            jj = tryparse(Int, parts[3])
            if ii !== nothing && jj !== nothing
                if parts[1] == "x"
                    push!(xs, (ii, jj, v))
                else
                    push!(zs, (ii, jj, v))
                end
                placed = true
            end
        elseif length(parts) == 2 && parts[1] == "y"
            jj = tryparse(Int, parts[2])
            if jj !== nothing
                push!(ys, (jj, v))
                placed = true
            end
        end
        placed || push!(others, v)
    end
    arcO = Int[]
    arcL = Int[]
    xref = VariableRef[]
    arcmap = Dict{Tuple{Int,Int},Int}()
    for (ii, jj, v) in xs
        kk = get(ordid, ii, 0)
        if kk == 0
            push!(ordlist, ii)
            kk = length(ordlist)
            ordid[ii] = kk
        end
        ll = get(lotid, jj, 0)
        if ll == 0
            push!(lotlist, jj)
            ll = length(lotlist)
            lotid[jj] = ll
        end
        push!(arcO, kk)
        push!(arcL, ll)
        push!(xref, v)
        arcmap[(ii, jj)] = length(xref)
    end
    for (jj, v) in ys
        if !haskey(lotid, jj)
            push!(lotlist, jj)
            lotid[jj] = length(lotlist)
        end
    end
    nA = length(xref)
    nO = length(ordlist)
    nL = length(lotlist)
    zref = Vector{Union{Nothing,VariableRef}}(nothing, nA)
    for (ii, jj, v) in zs
        a0 = get(arcmap, (ii, jj), 0)
        if a0 > 0 && zref[a0] === nothing
            zref[a0] = v
        else
            push!(others, v)
        end
    end
    yref = Vector{Union{Nothing,VariableRef}}(nothing, nL)
    for (jj, v) in ys
        l0 = lotid[jj]
        if yref[l0] === nothing
            yref[l0] = v
        else
            push!(others, v)
        end
    end
    xname = [name(v) for v in xref]
    zname = [zref[a] === nothing ? "" : name(zref[a]) for a in 1:nA]
    yname = [yref[l] === nothing ? "" : name(yref[l]) for l in 1:nL]
    xub = [has_upper_bound(v) ? upper_bound(v) : Inf for v in xref]
    varinfo = Dict{VariableRef,Tuple{Int,Int}}()
    for a in 1:nA
        varinfo[xref[a]] = (1, a)
        if zref[a] !== nothing
            varinfo[zref[a]] = (2, a)
        end
    end
    for l in 1:nL
        if yref[l] !== nothing
            varinfo[yref[l]] = (3, l)
        end
    end
    wTo = fill(Inf, nO)
    for a in 1:nA
        wTo[arcO[a]] = min(wTo[arcO[a]], xub[a])
    end
    wminA = zeros(nA)
    wmaxA = fill(Inf, nA)
    Tl = zeros(nL)
    Pref = Ref(-1)
    for (F, S) in list_of_constraint_types(m)
        F <: GenericAffExpr || continue
        sense = S <: MOI.LessThan ? 1 : (S <: MOI.GreaterThan ? -1 : (S <: MOI.EqualTo ? 0 : 99))
        sense == 99 && continue
        for cref in all_constraints(m, F, S)
            co = constraint_object(cref)
            f = co.func
            rhs = MOI.constant(co.set) - f.constant
            nx = 0; nz = 0; ny = 0; no = 0
            ax = 0.0; az = 0.0; ay = 0.0
            xa = 0; za = 0; ya = 0
            ok1 = 0; same = true
            for (v, cf) in f.terms
                cf == 0.0 && continue
                vi = get(varinfo, v, (0, 0))
                if vi[1] == 1
                    nx += 1; ax = cf; xa = vi[2]
                    if ok1 == 0
                        ok1 = arcO[xa]
                    elseif ok1 != arcO[xa]
                        same = false
                    end
                elseif vi[1] == 2
                    nz += 1; az = cf; za = vi[2]
                elseif vi[1] == 3
                    ny += 1; ay = cf; ya = vi[2]
                else
                    no += 1
                end
            end
            no > 0 && continue
            if nx == 1 && nz == 1 && ny == 0 && xa == za && abs(rhs) < 1e-9 && sense != 0
                a1 = sense * ax; b1 = sense * az
                if a1 < 0 && b1 > 0
                    wminA[xa] = max(wminA[xa], b1 / (-a1))
                elseif a1 > 0 && b1 < 0
                    wmaxA[xa] = min(wmaxA[xa], -b1 / a1)
                end
            elseif nx >= 1 && nz == 0 && ny == 1 && abs(rhs) < 1e-9 && sense != 0
                a1 = sense * ax; b1 = sense * ay
                if a1 > 0 && b1 < 0
                    Tl[ya] = -b1 / a1
                end
            elseif nx == 0 && nz == 0 && ny >= 1 && sense == 0 && ay != 0.0
                Pref[] = round(Int, rhs / ay)
            elseif nx >= 1 && nz == 0 && ny == 0 && sense == 1 && same && ax > 0
                wTo[ok1] = min(wTo[ok1], rhs / ax)
            end
        end
    end
    P = Pref[]
    for k in 1:nO
        if !isfinite(wTo[k])
            wTo[k] = 1.0e6
        end
    end
    for a in 1:nA
        if wminA[a] > wmaxA[a] + 1e-12
            wminA[a] = Inf
        end
    end
    cxA = zeros(nA); czA = zeros(nA); cyL = zeros(nL)
    objf = objective_function(m)
    objconst = Float64(objf.constant)
    objvn = String[]; objvc = Float64[]
    for (v, cf) in objf.terms
        push!(objvn, name(v)); push!(objvc, sgn * cf)
        vi = get(varinfo, v, (0, 0))
        if vi[1] == 1
            cxA[vi[2]] += cf
        elseif vi[1] == 2
            czA[vi[2]] += cf
        elseif vi[1] == 3
            cyL[vi[2]] += cf
        end
    end
    costA = sgn .* cxA; costZ = sgn .* czA; costY = sgn .* cyL
    ordArcs = [Int[] for _ in 1:nO]; lotArcs = [Int[] for _ in 1:nL]
    for a in 1:nA
        push!(ordArcs[arcO[a]], a); push!(lotArcs[arcL[a]], a)
    end
    aggx = zeros(nA)
    apr = get(raw_data, "aggregate_primal", nothing)
    if apr isa AbstractDict
        avr = get(apr, "variables", nothing)
        if avr isa AbstractDict
            for a in 1:nA
                val = get(avr, xname[a], 0.0)
                aggx[a] = (val isa Number && isfinite(Float64(val))) ? max(0.0, Float64(val)) : 0.0
            end
        end
    end
    lam = zeros(nO)
    dvr = get(raw_data, "dual_variables", nothing)
    if dvr isa AbstractVector
        try
            rdat = lr.relaxed_data
            for r in 1:min(length(rdat), length(dvr))
                rn = string(rdat[r].name)
                if startswith(rn, "c2")
                    pr = split(rn, '_')
                    io = tryparse(Int, pr[end])
                    dval = dvr[r]
                    if io !== nothing && haskey(ordid, io) && dval isa Number
                        lam[ordid[io]] = abs(Float64(dval))
                    end
                end
            end
        catch
        end
    end
    lmax = maximum(lam; init = 0.0)
    pcost = zeros(nA)
    for a in 1:nA
        k = arcO[a]
        pcost[a] = costA[a] - 1e-7 * min(1.0, aggx[a] / max(wTo[k], 1e-9)) + 1e-8 * lam[k] / (1.0 + lmax)
    end
    prof = [a for a in 1:nA if costA[a] < -1e-9 && isfinite(wminA[a]) && Tl[arcL[a]] > 0.0]
    sort!(prof, by = a -> (pcost[a], a))
    np = length(prof)
    NN = nO + nL + 2
    TN = NN
    base1 = 2 * nO
    base2 = 2 * nO + 2 * np
    eb = base2 + 2 * nL + 1
    NE = eb + 1
    eto = zeros(Int, NE); efr = zeros(Int, NE); ecost = zeros(NE); ecap = zeros(NE)
    for k in 1:nO
        e = 2 * k - 1
        efr[e] = 1; eto[e] = 1 + k; efr[e+1] = 1 + k; eto[e+1] = 1
    end
    for p in 1:np
        a = prof[p]; e = base1 + 2 * p - 1
        u = 1 + arcO[a]; w = 1 + nO + arcL[a]
        efr[e] = u; eto[e] = w; ecost[e] = pcost[a]
        efr[e+1] = w; eto[e+1] = u; ecost[e+1] = -pcost[a]
    end
    for l in 1:nL
        e = base2 + 2 * l - 1; u = 1 + nO + l
        efr[e] = u; eto[e] = TN; efr[e+1] = TN; eto[e+1] = u
    end
    efr[eb] = 1; eto[eb] = TN; efr[eb+1] = TN; eto[eb+1] = 1
    adjptr = ones(Int, NN + 1)
    degc = zeros(Int, NN)
    for e in 1:NE
        degc[efr[e]] += 1
    end
    for nd in 1:NN
        adjptr[nd+1] = adjptr[nd] + degc[nd]
    end
    adje = zeros(Int, NE)
    fillp = adjptr[1:NN]
    for e in 1:NE
        u = efr[e]; adje[fillp[u]] = e; fillp[u] += 1
    end
    radjptr = ones(Int, NN + 1)
    rdeg = zeros(Int, NN)
    for e in 1:NE
        rdeg[eto[e]] += 1
    end
    for nd in 1:NN
        radjptr[nd+1] = radjptr[nd] + rdeg[nd]
    end
    radje = zeros(Int, NE)
    rfill = radjptr[1:NN]
    for e in 1:NE
        vv2 = eto[e]; radje[rfill[vv2]] = e; rfill[vv2] += 1
    end
    dist = fill(Inf, NN); prev = zeros(Int, NN); done = falses(NN); pot = zeros(NN)
    dist2 = fill(Inf, NN); done2 = falses(NN)
    bkcap = zeros(NE); bkpot = zeros(NN)
    hk = Float64[]; hv = Int[]
    osum = zeros(nO); lload = zeros(nL)
    eligible = [yref[l] !== nothing for l in 1:nL]
    cur_y = zeros(Int, nL)
    capw = zeros(nL)
    Fsum = sum(wTo)
    Lfix = zeros(np); decided = falses(np); fixc = Ref(0.0)
    function hpush!(key, node)
        push!(hk, key); push!(hv, node)
        local i = length(hk)
        while i > 1
            local pp = i >> 1
            if hk[pp] > hk[i]
                hk[pp], hk[i] = hk[i], hk[pp]
                hv[pp], hv[i] = hv[i], hv[pp]
                i = pp
            else
                break
            end
        end
        return nothing
    end
    function hpop!()
        local key = hk[1]; local node = hv[1]
        local lk = pop!(hk); local lv = pop!(hv)
        local n = length(hk)
        local i = 1
        if n > 0
            hk[1] = lk; hv[1] = lv
            while true
                local lc = 2 * i; local rc = lc + 1; local sm = i
                if lc <= n && hk[lc] < hk[sm]; sm = lc; end
                if rc <= n && hk[rc] < hk[sm]; sm = rc; end
                sm == i && break
                hk[sm], hk[i] = hk[i], hk[sm]
                hv[sm], hv[i] = hv[i], hv[sm]
                i = sm
            end
        end
        return key, node
    end
    function dijkstra!(src::Int, dst::Int)
        fill!(dist, Inf); fill!(done, false)
        empty!(hk); empty!(hv)
        dist[src] = 0.0
        hpush!(0.0, src)
        while !isempty(hk)
            local du, u
            du, u = hpop!()
            done[u] && continue
            done[u] = true
            u == dst && return nothing
            local pu = pot[u]
            for idx in adjptr[u]:(adjptr[u+1]-1)
                local e = adje[idx]
                ecap[e] > 1e-12 || continue
                local w = eto[e]
                done[w] && continue
                local rc = ecost[e] + pu - pot[w]
                if rc < 0.0; rc = 0.0; end
                local ndv = du + rc
                if ndv < dist[w]
                    dist[w] = ndv; prev[w] = e; hpush!(ndv, w)
                end
            end
        end
        return nothing
    end
    function dijkstra_rev!()
        fill!(dist2, Inf); fill!(done2, false)
        empty!(hk); empty!(hv)
        dist2[TN] = 0.0
        hpush!(0.0, TN)
        while !isempty(hk)
            local du, v
            du, v = hpop!()
            done2[v] && continue
            done2[v] = true
            local pv = pot[v]
            for idx in radjptr[v]:(radjptr[v+1]-1)
                local e = radje[idx]
                ecap[e] > 1e-12 || continue
                local u = efr[e]
                done2[u] && continue
                local rc = ecost[e] + pot[u] - pv
                if rc < 0.0; rc = 0.0; end
                local ndv = du + rc
                if ndv < dist2[u]
                    dist2[u] = ndv; hpush!(ndv, u)
                end
            end
        end
        return nothing
    end
    function route!(src::Int, dst::Int, amt::Float64)
        local rem = amt
        local it = 0
        while rem > 1e-9
            it += 1
            if it > 200000 || ((it & 7) == 0 && time() > hard)
                return false
            end
            dijkstra!(src, dst)
            local dd = dist[dst]
            isfinite(dd) || return false
            for nd in 1:NN
                local d = dist[nd]
                pot[nd] += (d < dd ? d : dd)
            end
            local bn = rem
            local w = dst
            while w != src
                local e = prev[w]
                if ecap[e] < bn; bn = ecap[e]; end
                w = efr[e]
            end
            bn > 0.0 || return false
            w = dst
            while w != src
                local e = prev[w]
                ecap[e] -= bn
                ecap[isodd(e) ? e + 1 : e - 1] += bn
                w = efr[e]
            end
            rem -= bn
        end
        return true
    end
    function setcap!(l::Int, newcap::Float64)
        local e = base2 + 2 * l - 1
        local er = e + 1
        local fl = ecap[er]
        local oldcap = ecap[e] + fl
        local ln = 1 + nO + l
        if newcap >= oldcap
            ecap[e] += newcap - oldcap
            local rc = pot[ln] - pot[TN]
            if rc < -1e-12 && ecap[e] > 1e-12
                local amt = ecap[e]
                ecap[e] = 0.0; ecap[er] += amt
                return route!(TN, ln, amt)
            end
            return true
        else
            if fl > newcap + 1e-12
                local amt = fl - newcap
                ecap[er] = max(newcap, 0.0); ecap[e] = 0.0
                return route!(ln, TN, amt)
            else
                ecap[e] = newcap - fl
                return true
            end
        end
    end
    function solve_full!(capL)
        for k in 1:nO
            ecap[2*k-1] = wTo[k]; ecap[2*k] = 0.0
        end
        for p in 1:np
            local e = base1 + 2 * p - 1
            ecap[e] = wTo[arcO[prof[p]]]; ecap[e+1] = 0.0
        end
        for l in 1:nL
            local e = base2 + 2 * l - 1
            ecap[e] = max(capL[l], 0.0); ecap[e+1] = 0.0
        end
        ecap[eb] = 2.0 * Fsum + 1.0; ecap[eb+1] = 0.0
        fill!(pot, 0.0)
        for p in 1:np
            local e = base1 + 2 * p - 1
            local w = eto[e]
            if ecost[e] < pot[w]; pot[w] = ecost[e]; end
        end
        local mt = 0.0
        for l in 1:nL
            mt = min(mt, pot[1 + nO + l])
        end
        pot[TN] = mt
        return route!(1, TN, Fsum)
    end
    function flowcost()
        local s = 0.0
        for p in 1:np
            s += costA[prof[p]] * ecap[base1 + 2 * p]
        end
        return s
    end
    function snapshot!()
        copyto!(bkcap, ecap); copyto!(bkpot, pot)
        return nothing
    end
    function restore!()
        copyto!(ecap, bkcap); copyto!(pot, bkpot)
        return nothing
    end
    function domove!(a1::Int, b1::Int)
        setcap!(b1, Tl[b1] * (cur_y[b1] + 1)) || return false
        return setcap!(a1, Tl[a1] * (cur_y[a1] - 1))
    end
    function snapdown(v, a)
        v <= 1e-12 && return 0.0
        local lo = wminA[a]; local hi = wmaxA[a]
        lo <= 1e-12 && return v
        isinf(lo) && return 0.0
        local kq = floor(v / lo + 1e-10)
        kq < 1.0 && return 0.0
        isinf(hi) && return v
        return v <= kq * hi ? v : kq * hi
    end
    function snapup(v, a)
        v <= 1e-12 && return 0.0
        local lo = wminA[a]; local hi = wmaxA[a]
        lo <= 1e-12 && return v
        isinf(lo) && return Inf
        isinf(hi) && return max(v, lo)
        local kq = max(1.0, ceil(v / hi - 1e-10))
        return kq * lo <= v ? v : kq * lo
    end
    function isfeas(v, a)
        v <= 1e-12 && return true
        return snapdown(v, a) >= v - 1e-9
    end
    function zval(v, a)
        v <= 1e-12 && return 0.0
        local lo = wminA[a]; local hi = wmaxA[a]
        local zz = isinf(hi) ? 1.0 : max(1.0, ceil(v / hi - 1e-10))
        if lo > 1e-12 && isfinite(lo) && zz * lo > v + 1e-7
            zz = max(1.0, floor(v / lo + 1e-10))
        end
        return zz
    end
    function setx!(xv, a, nv)
        local d = nv - xv[a]
        xv[a] = nv; osum[arcO[a]] += d; lload[arcL[a]] += d
        return nothing
    end
    function recompute!(xv)
        fill!(osum, 0.0); fill!(lload, 0.0)
        for a in 1:nA
            osum[arcO[a]] += xv[a]; lload[arcL[a]] += xv[a]
        end
        return nothing
    end
    function repair!(xv, capL)
        for a in 1:nA
            local v = xv[a]
            v > 0.0 || continue
            isfeas(v, a) && continue
            local k = arcO[a]; local l = arcL[a]
            local up = snapup(v, a); local dn = snapdown(v, a)
            local f = v - dn
            local oslack = wTo[k] - osum[k] + f
            local bestr = 0.0; local rb = 0; local rval = 0.0
            for b in ordArcs[k]
                (b == a || costA[b] >= 0.0) && continue
                local lb = arcL[b]
                local room = min(oslack, capL[lb] - lload[lb])
                room > 1e-9 || continue
                local nv = snapdown(xv[b] + room, b)
                nv > xv[b] + 1e-9 || continue
                local g = costA[b] * (nv - xv[b])
                if g < bestr
                    bestr = g; rb = b; rval = nv
                end
            end
            local best = -costA[a] * f + bestr
            local act = 1; local bb = 0; local bval = 0.0
            local du = up - v
            local os = wTo[k] - osum[k]; local ls = capL[l] - lload[l]
            local need = 0.0
            if isfinite(du) && du > 0.0
                if du <= os + 1e-9 && du <= ls + 1e-9
                    local cu = costA[a] * du
                    if cu < best; best = cu; act = 2; end
                elseif du <= ls + 1e-9
                    need = du - max(os, 0.0)
                    for b in ordArcs[k]
                        (b == a || xv[b] <= 0.0) && continue
                        local nb = snapdown(xv[b] - need, b)
                        local cc = costA[a] * du + costA[b] * (nb - xv[b])
                        if cc < best; best = cc; act = 3; bb = b; bval = nb; end
                    end
                elseif du <= os + 1e-9
                    need = du - max(ls, 0.0)
                    for b in lotArcs[l]
                        (b == a || xv[b] <= 0.0) && continue
                        local nb = snapdown(xv[b] - need, b)
                        local cc = costA[a] * du + costA[b] * (nb - xv[b])
                        if cc < best; best = cc; act = 4; bb = b; bval = nb; end
                    end
                end
            end
            if act == 1
                setx!(xv, a, dn)
                rb > 0 && setx!(xv, rb, rval)
            else
                setx!(xv, a, up)
                bb > 0 && setx!(xv, bb, bval)
            end
        end
        return nothing
    end
    function fillpass!(xv, capL)
        for a in prof
            local k = arcO[a]; local l = arcL[a]
            local room = min(wTo[k] - osum[k], capL[l] - lload[l])
            room > 1e-9 || continue
            isfeas(xv[a], a) || continue
            local nv = snapdown(xv[a] + room, a)
            if nv > xv[a] + 1e-9
                setx!(xv, a, nv)
            end
        end
        return nothing
    end
    function polish!(xv, capL)
        local changed = false
        for a in prof
            local k = arcO[a]; local l = arcL[a]
            (capL[l] - lload[l]) > 1e-9 || continue
            isfeas(xv[a], a) || continue
            for b in ordArcs[k]
                (b == a || xv[b] <= 0.0 || costA[b] <= costA[a] + 1e-9) && continue
                local lsn = capL[l] - lload[l]
                lsn > 1e-9 || break
                local osn = max(wTo[k] - osum[k], 0.0)
                local nb = snapdown(xv[b] - max(0.0, lsn - osn), b)
                local room = min(osn + (xv[b] - nb), lsn)
                local na = snapdown(xv[a] + room, a)
                local inc = na - xv[a]
                inc > 1e-9 || continue
                local nb2 = snapdown(xv[b] - max(0.0, inc - osn), b)
                local delta = costA[a] * inc + costA[b] * (nb2 - xv[b])
                if delta < -1e-9
                    setx!(xv, b, nb2)
                    setx!(xv, a, na)
                    changed = true
                end
            end
        end
        return changed
    end
    function safety!(xv, capL)
        for k in 1:nO
            local ex = osum[k] - wTo[k]
            ex > 1e-9 || continue
            for a in ordArcs[k]
                xv[a] > 0.0 || continue
                setx!(xv, a, snapdown(max(0.0, xv[a] - ex), a))
                ex = osum[k] - wTo[k]
                ex > 1e-9 || break
            end
        end
        for l in 1:nL
            local ex = lload[l] - max(capL[l], 0.0)
            ex > 1e-9 || continue
            for a in lotArcs[l]
                xv[a] > 0.0 || continue
                setx!(xv, a, snapdown(max(0.0, xv[a] - ex), a))
                ex = lload[l] - max(capL[l], 0.0)
                ex > 1e-9 || break
            end
        end
        for a in 1:nA
            if xv[a] > 0.0 && (xv[a] < 1e-9 || !isfeas(xv[a], a))
                setx!(xv, a, xv[a] < 1e-9 ? 0.0 : snapdown(xv[a], a))
            end
        end
        return nothing
    end
    function finish!(xv, capL)
        for a in 1:nA
            if xv[a] < 1e-9; xv[a] = 0.0; end
        end
        recompute!(xv)
        repair!(xv, capL)
        fillpass!(xv, capL)
        for rr in 1:4
            polish!(xv, capL) || break
            fillpass!(xv, capL)
        end
        safety!(xv, capL)
        return nothing
    end
    function objval(xv, yv)
        local s = 0.0
        for a in 1:nA
            s += costA[a] * xv[a]
            if costZ[a] != 0.0
                s += costZ[a] * zval(xv[a], a)
            end
        end
        for l in 1:nL
            s += costY[l] * yv[l]
        end
        return s
    end
    function ycost(yv)
        local s = 0.0
        for l in 1:nL
            s += costY[l] * yv[l]
        end
        return s
    end
    function dictobj(d)
        local s = 0.0
        for q in 1:length(objvn)
            s += objvc[q] * get(d, objvn[q], 0.0)
        end
        return s
    end
    function build_vars(xv, yv)
        local vars = Dict{String,Float64}()
        for a in 1:nA
            local xx = min(max(xv[a], 0.0), xub[a])
            if xx < 1e-9; xx = 0.0; end
            vars[xname[a]] = xx
            if zref[a] !== nothing
                vars[zname[a]] = zval(xx, a)
            end
        end
        for l in 1:nL
            if yref[l] !== nothing
                vars[yname[l]] = Float64(yv[l])
            end
        end
        for v in others
            local val = 0.0
            if is_fixed(v)
                val = fix_value(v)
            else
                if has_lower_bound(v); val = max(val, lower_bound(v)); end
                if has_upper_bound(v); val = min(val, upper_bound(v)); end
            end
            if is_binary(v) || is_integer(v)
                val = round(val)
            end
            vars[name(v)] = val
        end
        for nm2 in lr.original.variable_names
            haskey(vars, nm2) || (vars[nm2] = 0.0)
        end
        return vars
    end
    function repaired!(xv)
        fill!(xv, 0.0)
        for p in 1:np
            local fq = ecap[base1 + 2 * p]
            xv[prof[p]] = fq > 1e-9 ? fq : 0.0
        end
        for l in 1:nL
            capw[l] = Tl[l] * cur_y[l]
        end
        finish!(xv, capw)
        return objval(xv, cur_y)
    end
    function estimates!(gainu, lossu, uu, flowl)
        dijkstra!(TN, 0)
        for l in 1:nL
            local ln = 1 + nO + l
            local d = dist[ln]
            local rl = isfinite(d) ? d + pot[ln] - pot[TN] : Inf
            gainu[l] = isfinite(rl) ? max(0.0, -rl) : 0.0
            uu[l] = max(0.0, pot[TN] - pot[ln])
            flowl[l] = ecap[base2 + 2 * l]
        end
        dijkstra_rev!()
        for l in 1:nL
            local ln = 1 + nO + l
            local own = base2 + 2 * l - 1
            local mr = Inf
            for idx in adjptr[ln]:(adjptr[ln+1]-1)
                local e = adje[idx]
                (e == own || ecap[e] <= 1e-12) && continue
                local w = eto[e]
                isfinite(dist2[w]) || continue
                local rc = ecost[e] + pot[ln] - pot[w]
                if rc < 0.0; rc = 0.0; end
                local vq = rc + dist2[w]
                if vq < mr; mr = vq; end
            end
            lossu[l] = isfinite(mr) ? max(0.0, mr - pot[ln] + pot[TN]) : 0.0
        end
        return nothing
    end
    function reduce_e!(e::Int, newcap::Float64)
        local nc = max(newcap, 0.0)
        local fq = ecap[e + 1]
        if nc >= ecap[e] + fq - 1e-12
            return true
        end
        if fq > nc + 1e-12
            local amt = fq - nc
            ecap[e + 1] = nc; ecap[e] = 0.0
            return route!(efr[e], eto[e], amt)
        else
            ecap[e] = nc - fq
            return true
        end
    end
    function confine!(p::Int, L::Float64, U::Float64)
        local a = prof[p]; local k = arcO[a]; local l = arcL[a]
        local e = base1 + 2 * p - 1; local es = 2 * k - 1; local el = base2 + 2 * l - 1
        if L > 1e-12
            local tots = ecap[es] + ecap[es + 1]; local totl = ecap[el] + ecap[el + 1]
            (tots >= L - 1e-9 && totl >= L - 1e-9) || return false
            local mm = min(ecap[e + 1], L)
            if mm > 0.0
                ecap[e + 1] = max(0.0, ecap[e + 1] - mm)
                ecap[es + 1] = max(0.0, ecap[es + 1] - mm)
                ecap[el + 1] = max(0.0, ecap[el + 1] - mm)
            end
            local rm = L - mm
            if rm > 1e-12
                reduce_e!(es, ecap[es] + ecap[es + 1] - rm) || return false
                reduce_e!(el, ecap[el] + ecap[el + 1] - rm) || return false
            end
        end
        local newc = isfinite(U) ? max(U - L, 0.0) : Inf
        if newc < ecap[e] + ecap[e + 1] - 1e-12
            reduce_e!(e, newc) || return false
        end
        return true
    end
    function dive!()
        fill!(Lfix, 0.0); fill!(decided, false); fixc[] = 0.0
        local nd = 0
        local optL = zeros(3); local optU = zeros(3)
        while time() < hard
            local bp = 0; local bsc = Inf
            for p in 1:np
                decided[p] && continue
                local fq = ecap[base1 + 2 * p]
                fq > 1e-7 || continue
                local a = prof[p]
                local sd = snapdown(fq, a)
                sd >= fq - 1e-7 && continue
                local su = snapup(fq, a)
                local dd = min(fq - sd, isfinite(su) ? su - fq : Inf) * (-costA[a])
                if bp == 0 || dd < bsc
                    bsc = dd; bp = p
                end
            end
            bp == 0 && break
            local a = prof[bp]
            local fq = ecap[base1 + 2 * bp]
            local lo = wminA[a]; local hi = wmaxA[a]
            local nopt = 1
            optL[1] = 0.0; optU[1] = 0.0
            if isfinite(lo) && lo > 1e-12
                local kd = floor(fq / lo + 1e-10)
                if kd >= 1.0 && isfinite(hi)
                    local j = kd
                    while j > 1.0 && j * lo <= (j - 1.0) * hi + 1e-9
                        j -= 1.0
                    end
                    nopt += 1; optL[nopt] = j * lo; optU[nopt] = kd * hi
                end
                local ju = kd + 1.0
                nopt += 1; optL[nopt] = ju * lo
                optU[nopt] = (!isfinite(hi) || (ju + 1.0) * lo <= ju * hi + 1e-9) ? Inf : ju * hi
            end
            local bc = Inf; local bo = 0
            for oi in 1:nopt
                snapshot!()
                local okc = confine!(bp, optL[oi], optU[oi])
                if okc
                    local cc = flowcost() + fixc[] + costA[a] * optL[oi]
                    if cc < bc - 1e-9
                        bc = cc; bo = oi
                    end
                end
                restore!()
            end
            bo == 0 && break
            snapshot!()
            if !confine!(bp, optL[bo], optU[bo])
                restore!()
                break
            end
            Lfix[bp] = optL[bo]; decided[bp] = true; fixc[] += costA[a] * optL[bo]
            nd += 1
        end
        return nd
    end
    if time() > t0 + 0.5 * budget
        return fallback
    end
    fsobj = dictobj(fsvars)
    for l in 1:nL
        eligible[l] || continue
        cur_y[l] = max(0, round(Int, get(fsvars, yname[l], 0.0)))
    end
    for l in 1:nL
        capw[l] = Tl[l] * cur_y[l]
    end
    solve_full!(capw) || return fallback
    xw = zeros(nA); best_x = zeros(nA); best_y = copy(cur_y)
    best_obj = fsobj; have_best = false
    ro = repaired!(xw)
    if ro < best_obj - 1e-7
        best_obj = ro; copyto!(best_x, xw); copyto!(best_y, cur_y); have_best = true
    end
    topY = Vector{Vector{Int}}(); topO = Float64[]
    KT = 6
    function addtop!(o, yv)
        for q in 1:length(topY)
            if topY[q] == yv
                if o < topO[q]; topO[q] = o; end
                return nothing
            end
        end
        if length(topY) < KT
            push!(topY, copy(yv)); push!(topO, o)
        else
            local wq = argmax(topO)
            if o < topO[wq]
                topY[wq] = copy(yv); topO[wq] = o
            end
        end
        return nothing
    end
    addtop!(ro, cur_y)
    cur_fc = flowcost()
    lpY = copy(cur_y); lpbest = cur_fc + ycost(cur_y)
    tabu_inc = zeros(Int, nL); tabu_dec = zeros(Int, nL)
    gainu = zeros(nL); lossu = zeros(nL); uu = zeros(nL); flowl = zeros(nL)
    pl = Tuple{Float64,Float64,Int,Int}[]
    tenure = max(5, min(15, div(nL, 15)))
    Kmax = 40
    iter = 0; nmoves = 0; nevals = 0; nimpr = 0
    while time() < tabu_end
        iter += 1
        estimates!(gainu, lossu, uu, flowl)
        empty!(pl)
        for a1 in 1:nL
            (eligible[a1] && cur_y[a1] >= 1 && tabu_dec[a1] <= iter) || continue
            units = flowl[a1] - Tl[a1] * (cur_y[a1] - 1)
            lh = units > 1e-9 ? units * lossu[a1] : 0.0
            la = lh - costY[a1]
            lba = uu[a1] * Tl[a1] - costY[a1]
            for b1 in 1:nL
                (b1 != a1 && eligible[b1] && Tl[b1] > 0.0 && tabu_inc[b1] <= iter) || continue
                push!(pl, (la - (Tl[b1] * gainu[b1] - costY[b1]), lba - (uu[b1] * Tl[b1] - costY[b1]), a1, b1))
            end
        end
        isempty(pl) && break
        sort!(pl, by = t -> t[1])
        nev = 0; acc = false; tout = false; bd = Inf; ba = 0; bb2 = 0
        for t in pl
            t[2] < -1e-7 || continue
            nev >= Kmax && break
            if time() > tabu_end; tout = true; break; end
            snapshot!()
            okm = domove!(t[3], t[4])
            nev += 1; nevals += 1
            if !okm
                restore!(); tout = true; break
            end
            nfc = flowcost()
            dl = nfc - cur_fc + costY[t[4]] - costY[t[3]]
            if dl < -1e-7
                cur_y[t[3]] -= 1; cur_y[t[4]] += 1; cur_fc = nfc
                acc = true; ba = t[3]; bb2 = t[4]
                break
            end
            restore!()
            if dl < bd; bd = dl; ba = t[3]; bb2 = t[4]; end
        end
        tout && break
        if !acc
            if ba == 0
                cnt = 0
                for t in pl
                    cnt >= 8 && break
                    if time() > tabu_end; tout = true; break; end
                    snapshot!()
                    okm = domove!(t[3], t[4])
                    cnt += 1; nevals += 1
                    if !okm; restore!(); tout = true; break; end
                    dl = flowcost() - cur_fc + costY[t[4]] - costY[t[3]]
                    restore!()
                    if dl < bd; bd = dl; ba = t[3]; bb2 = t[4]; end
                end
                tout && break
            end
            ba == 0 && break
            snapshot!()
            okm2 = domove!(ba, bb2)
            if !okm2
                restore!(); break
            end
            cur_y[ba] -= 1; cur_y[bb2] += 1; cur_fc = flowcost()
        else
            nimpr += 1
        end
        nmoves += 1
        tabu_inc[ba] = iter + tenure; tabu_dec[bb2] = iter + tenure
        ro2 = repaired!(xw)
        addtop!(ro2, cur_y)
        lpv = cur_fc + ycost(cur_y)
        if lpv < lpbest - 1e-7
            lpbest = lpv; copyto!(lpY, cur_y)
        end
        if ro2 < best_obj - 1e-7
            best_obj = ro2; copyto!(best_x, xw); copyto!(best_y, cur_y); have_best = true
        end
        if nmoves % 300 == 0 && tabu_end - time() > 2.0
            for l in 1:nL
                capw[l] = Tl[l] * cur_y[l]
            end
            snapshot!()
            if solve_full!(capw)
                cur_fc = flowcost()
            else
                restore!(); break
            end
        end
    end
    candY = Vector{Vector{Int}}()
    for q in sortperm(topO)
        push!(candY, topY[q])
    end
    if !(lpY in candY)
        insert!(candY, min(2, length(candY) + 1), copy(lpY))
    end
    ndive = 0; ndimpr = 0; ndec = 0; lastdur = 0.0
    for yc in candY
        remt = hard - time()
        remt < max(0.3, 1.2 * lastdur) && break
        ts = time()
        copyto!(cur_y, yc)
        for l in 1:nL
            capw[l] = Tl[l] * cur_y[l]
        end
        solve_full!(capw) || break
        ndec += dive!()
        fill!(xw, 0.0)
        for p in 1:np
            vq = Lfix[p] + ecap[base1 + 2 * p]
            xw[prof[p]] = vq > 1e-9 ? vq : 0.0
        end
        finish!(xw, capw)
        od = objval(xw, cur_y)
        ndive += 1
        if od < best_obj - 1e-7
            best_obj = od; copyto!(best_x, xw); copyto!(best_y, cur_y); have_best = true; ndimpr += 1
        end
        lastdur = time() - ts
    end
    have_best || return fallback
    capc = Float64[Tl[l] * best_y[l] for l in 1:nL]
    recompute!(best_x)
    for rr in 1:10
        ch = polish!(best_x, capc)
        fillpass!(best_x, capc)
        ch || break
    end
    safety!(best_x, capc)
    vars = build_vars(best_x, best_y)
    nobj = dictobj(vars)
    if nobj < fsobj - 1e-7
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("improved" => true, "n_moves" => nmoves, "n_improving" => nimpr, "n_evals" => nevals, "n_dive" => ndive, "n_dive_impr" => ndimpr, "n_dec" => ndec, "obj" => sgn * nobj + objconst))
    end
    return fallback
end