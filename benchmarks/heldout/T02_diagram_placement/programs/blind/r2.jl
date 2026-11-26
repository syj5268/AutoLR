function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    m = lr.original.model
    allv = all_variables(m)
    nv = length(allv)
    vk = Dict{VariableRef,Int}()
    idx = Dict{String,Int}()
    vlb = fill(-Inf, nv)
    vub = fill(Inf, nv)
    isint = falses(nv)
    for (k, v) in enumerate(allv)
        vk[v] = k
        idx[name(v)] = k
        if is_fixed(v)
            vlb[k] = fix_value(v)
            vub[k] = fix_value(v)
        else
            if has_lower_bound(v)
                vlb[k] = lower_bound(v)
            end
            if has_upper_bound(v)
                vub[k] = upper_bound(v)
            end
        end
        if is_binary(v)
            isint[k] = true
            vlb[k] = max(vlb[k], 0.0)
            vub[k] = min(vub[k], 1.0)
        elseif is_integer(v)
            isint[k] = true
        end
    end
    N = let n = 0
        while haskey(idx, string("row_", n + 1))
            n += 1
        end
        n
    end
    E = let n = 0
        while haskey(idx, string("drow_", n + 1))
            n += 1
        end
        n
    end
    P = let n = 0
        while haskey(idx, string("z_", n + 1, "_1"))
            n += 1
        end
        n
    end
    posv = zeros(Int, 2, N)
    cv = zeros(Int, 2, N)
    dv = zeros(Int, 2, E)
    for i in 1:N
        posv[1, i] = idx[string("row_", i)]
        posv[2, i] = idx[string("col_", i)]
        cv[1, i] = idx[string("crow_", i)]
        cv[2, i] = idx[string("ccol_", i)]
    end
    for e in 1:E
        dv[1, e] = idx[string("drow_", e)]
        dv[2, e] = idx[string("dcol_", e)]
    end
    entOf = zeros(Int, nv)
    axOf = zeros(Int, nv)
    cEnt = zeros(Int, nv)
    cAx = zeros(Int, nv)
    for i in 1:N, a in 1:2
        entOf[posv[a, i]] = i
        axOf[posv[a, i]] = a
        cEnt[cv[a, i]] = i
        cAx[cv[a, i]] = a
    end
    plo = zeros(Int, 2, N)
    phi = zeros(Int, 2, N)
    for i in 1:N, a in 1:2
        kk = posv[a, i]
        plo[a, i] = isfinite(vlb[kk]) ? ceil(Int, vlb[kk] - 1e-9) : -100000
        phi[a, i] = isfinite(vub[kk]) ? floor(Int, vub[kk] + 1e-9) : 100000
    end
    sg = lr.original.objective_sense == :Max ? -1.0 : 1.0
    objc = zeros(nv)
    objf = objective_function(m)
    for (v, c) in objf.terms
        objc[vk[v]] += c
    end
    objk = objf.constant
    wd = zeros(2, E)
    wcv = zeros(2, N)
    posw = zeros(2, N)
    for e in 1:E, a in 1:2
        wd[a, e] = sg * objc[dv[a, e]]
    end
    for i in 1:N, a in 1:2
        wcv[a, i] = sg * objc[cv[a, i]]
        posw[a, i] = sg * objc[posv[a, i]]
    end
    cterms = Vector{Vector{Tuple{Int,Float64}}}()
    clo = Float64[]
    chi = Float64[]
    cname = String[]
    for (F, S) in list_of_constraint_types(m)
        F <: GenericAffExpr || continue
        for cref in all_constraints(m, F, S)
            co = constraint_object(cref)
            f = co.func
            st = co.set
            cst = f.constant
            lo = -Inf
            hi = Inf
            if st isa MOI.GreaterThan
                lo = st.lower - cst
            elseif st isa MOI.LessThan
                hi = st.upper - cst
            elseif st isa MOI.EqualTo
                lo = st.value - cst
                hi = lo
            elseif st isa MOI.Interval
                lo = st.lower - cst
                hi = st.upper - cst
            else
                continue
            end
            tl0 = Tuple{Int,Float64}[]
            for (v, c) in f.terms
                push!(tl0, (vk[v], c))
            end
            push!(cterms, tl0)
            push!(clo, lo)
            push!(chi, hi)
            push!(cname, name(cref))
        end
    end
    popts = [Tuple{Int,Int,Int,Float64,Int}[] for _ in 1:P]
    pairidx = zeros(Int, N, N)
    anch = [Tuple{Float64,Float64,Float64}[] for a in 1:2, i in 1:N]
    erows = [Tuple{Float64,Float64,Vector{Tuple{Int,Float64}}}[] for a in 1:2, e in 1:E]
    ezr = [Tuple{Int,Float64,Float64}[] for a in 1:2, e in 1:E]
    mlb = fill(-Inf, E)
    dub = zeros(2, E)
    for e in 1:E, a in 1:2
        dub[a, e] = vub[dv[a, e]]
    end
    eu = zeros(Int, E)
    ev = zeros(Int, E)
    c3coef = zeros(2, N)
    c3ref = Ref(-Inf)
    for t in eachindex(cterms)
        parts = split(cname[t], '_')
        fam = parts[1]
        tl1 = cterms[t]
        lo = clo[t]
        hi = chi[t]
        if fam == "c1" || fam == "c2"
            isfinite(lo) || continue
            pe = 0
            pa = 0
            pc = 0.0
            cc = 0.0
            for (k, c) in tl1
                if entOf[k] > 0
                    pe = entOf[k]
                    pa = axOf[k]
                    pc = c
                elseif cEnt[k] > 0
                    cc = c
                end
            end
            (pe > 0 && cc > 0) || continue
            push!(anch[pa, pe], (lo, pc, cc))
        elseif fam == "c3"
            isfinite(lo) || continue
            c3ref[] = lo
            for (k, c) in tl1
                if cEnt[k] > 0
                    c3coef[cAx[k], cEnt[k]] += c
                end
            end
        elseif fam == "c5" || fam == "c6"
            length(parts) >= 3 || continue
            p = tryparse(Int, parts[2])
            kq = tryparse(Int, parts[3])
            (p === nothing || kq === nothing) && continue
            (1 <= p <= P) || continue
            isfinite(lo) || continue
            fr = 0
            to = 0
            ax = 0
            zc = 0.0
            zvar = 0
            for (k, c) in tl1
                if entOf[k] > 0
                    ax = axOf[k]
                    if c > 0
                        to = entOf[k]
                    else
                        fr = entOf[k]
                    end
                elseif isint[k]
                    zvar = k
                    zc = c
                end
            end
            if zvar == 0
                zoff = fam == "c5" ? 0 : 2
                zn = string("z_", p, "_", zoff + kq)
                haskey(idx, zn) || continue
                zvar = idx[zn]
            end
            (fr > 0 && to > 0 && fr != to) || continue
            push!(popts[p], (ax, fr, to, lo - zc, zvar))
            pairidx[fr, to] = p
            pairidx[to, fr] = p
        elseif fam == "c9"
            length(parts) >= 2 || continue
            e = tryparse(Int, parts[2])
            (e === nothing || !(1 <= e <= E)) && continue
            if isfinite(lo)
                mlb[e] = max(mlb[e], lo)
            end
        elseif fam == "c10" || fam == "c11" || fam == "c12" || fam == "c13" || fam == "c14" || fam == "c15"
            length(parts) >= 2 || continue
            e = tryparse(Int, parts[2])
            (e === nothing || !(1 <= e <= E)) && continue
            a = (fam == "c10" || fam == "c12" || fam == "c14") ? 1 : 2
            dc = 0.0
            zc = 0.0
            zvar = 0
            tt = Tuple{Int,Float64}[]
            for (k, c) in tl1
                if k == dv[a, e]
                    dc += c
                elseif entOf[k] > 0
                    push!(tt, (entOf[k], c))
                elseif isint[k]
                    zvar = k
                    zc = c
                end
            end
            dc > 0 || continue
            if fam == "c10" || fam == "c11"
                isfinite(lo) || continue
                push!(erows[a, e], (lo, dc, tt))
                for (en, c) in tt
                    if eu[e] == 0
                        eu[e] = en
                    elseif en != eu[e]
                        ev[e] = en
                    end
                end
            elseif fam == "c12" || fam == "c13"
                isfinite(lo) || continue
                if zvar > 0
                    push!(ezr[a, e], (zvar, (lo - zc) / dc, lo / dc))
                else
                    push!(erows[a, e], (lo, dc, Tuple{Int,Float64}[]))
                end
            else
                if isfinite(hi)
                    dub[a, e] = min(dub[a, e], hi / dc)
                end
            end
        end
    end
    c3lo = c3ref[]
    edgePair = zeros(Int, E)
    pairEdges = [Int[] for _ in 1:P]
    nbrs = [Tuple{Int,Int}[] for _ in 1:N]
    for e in 1:E
        u = eu[e]
        w = ev[e]
        (u > 0 && w > 0) || continue
        p = pairidx[u, w]
        edgePair[e] = p
        if p > 0
            push!(pairEdges[p], e)
        end
        push!(nbrs[u], (w, e))
        push!(nbrs[w], (u, e))
    end
    c3sel = let ba = 0, bi = 0, brt = Inf
        for i in 1:N, a in 1:2
            if c3coef[a, i] > 1e-12 && !isfinite(vub[cv[a, i]])
                rr = wcv[a, i] / c3coef[a, i]
                if rr < brt
                    brt = rr
                    ba = a
                    bi = i
                end
            end
        end
        (ba, bi, brt)
    end
    c3a = c3sel[1]
    c3i = c3sel[2]
    c3rate = isfinite(c3sel[3]) ? c3sel[3] : 1e9
    maxgap = let g = 1.0
        for p in 1:P, o in popts[p]
            g = max(g, o[4])
        end
        min(g, 1000.0)
    end
    ringslack = 2 * ceil(Int, maxgap) + 4
    function optvalid(o, pos)
        local d = pos[o[1], o[3]] - pos[o[1], o[2]]
        return d >= 1 && d + 1e-9 >= o[4]
    end
    function ancval(i, a, x)
        local lbv = isfinite(vlb[cv[a, i]]) ? vlb[cv[a, i]] : 0.0
        for (lo_, pc_, cc_) in anch[a, i]
            local s = (lo_ - pc_ * x) / cc_
            if s > lbv
                lbv = s
            end
        end
        return lbv
    end
    function edgecost(e, pos, zsel)
        local d1 = 0.0
        local d2 = 0.0
        for a in 1:2
            local lbv = isfinite(vlb[dv[a, e]]) ? vlb[dv[a, e]] : 0.0
            for (lo_, dc_, tt_) in erows[a, e]
                local s = lo_
                for (en, c) in tt_
                    s -= c * pos[a, en]
                end
                s /= dc_
                if s > lbv
                    lbv = s
                end
            end
            for (zv, v1, v0) in ezr[a, e]
                local vv = zv == zsel ? v1 : v0
                if vv > lbv
                    lbv = vv
                end
            end
            if lbv > dub[a, e] + 1e-9
                return (Inf, 0.0, 0.0)
            end
            if a == 1
                d1 = lbv
            else
                d2 = lbv
            end
        end
        local def = mlb[e] - d1 - d2
        if def > 1e-12
            local fa = wd[1, e] <= wd[2, e] ? 1 : 2
            for a in (fa, 3 - fa)
                local room = a == 1 ? dub[1, e] - d1 : dub[2, e] - d2
                local r = min(def, room)
                if r > 0
                    if a == 1
                        d1 += r
                    else
                        d2 += r
                    end
                    def -= r
                end
            end
            if def > 1e-9
                return (Inf, 0.0, 0.0)
            end
        end
        return (wd[1, e] * d1 + wd[2, e] * d2, d1, d2)
    end
    function pairbest(p, pos)
        local pe = pairEdges[p]
        if isempty(popts[p])
            local c0 = 0.0
            for e in pe
                c0 += edgecost(e, pos, 0)[1]
            end
            return (c0, 0)
        end
        local bestv = Inf
        local bz = 0
        for o in popts[p]
            optvalid(o, pos) || continue
            local c = 0.0
            for e in pe
                c += edgecost(e, pos, o[5])[1]
            end
            if c < bestv
                bestv = c
                bz = o[5]
            end
            if isempty(pe) && bz > 0
                break
            end
        end
        return (bestv, bz)
    end
    function inscost(i, pos, placed, bound)
        local c = 0.0
        for a in 1:2
            local x = pos[a, i]
            c += wcv[a, i] * ancval(i, a, x) + posw[a, i] * x
        end
        for j in 1:N
            (j == i || !placed[j]) && continue
            local p = pairidx[i, j]
            (p == 0 || !isempty(pairEdges[p]) || isempty(popts[p])) && continue
            local okv = false
            for o in popts[p]
                if optvalid(o, pos)
                    okv = true
                    break
                end
            end
            okv || return Inf
        end
        for (j, e) in nbrs[i]
            placed[j] || continue
            if edgePair[e] == 0
                c += edgecost(e, pos, 0)[1]
            end
        end
        for j in 1:N
            (j == i || !placed[j]) && continue
            local p = pairidx[i, j]
            (p == 0 || isempty(pairEdges[p])) && continue
            local bb = pairbest(p, pos)
            c += bb[1]
            c > bound && return c
        end
        return c
    end
    function total(pos)
        local tot = 0.0
        local s3 = 0.0
        for i in 1:N, a in 1:2
            local x = pos[a, i]
            if x < plo[a, i] || x > phi[a, i]
                return Inf
            end
            local v = ancval(i, a, x)
            tot += wcv[a, i] * v + posw[a, i] * x
            s3 += c3coef[a, i] * v
        end
        if s3 < c3lo
            tot += (c3lo - s3) * c3rate
        end
        for p in 1:P
            local bb = pairbest(p, pos)
            if bb[1] == Inf
                return Inf
            end
            tot += bb[1]
        end
        for e in 1:E
            if edgePair[e] == 0
                local ec = edgecost(e, pos, 0)
                if ec[1] == Inf
                    return Inf
                end
                tot += ec[1]
            end
        end
        return tot
    end
    function bestcell(i, pos, placed, tr, tc, tlim)
        local rlo = plo[1, i]
        local rhi = phi[1, i]
        local cl0 = plo[2, i]
        local ch0 = phi[2, i]
        local orr = pos[1, i]
        local occ = pos[2, i]
        local trr = clamp(tr, rlo, rhi)
        local tcc = clamp(tc, cl0, ch0)
        local maxrad = max(trr - rlo, rhi - trr) + max(tcc - cl0, ch0 - tcc)
        local bestv = Inf
        local br = orr
        local bc = occ
        local rf = -1
        for rad in 0:maxrad
            if rf >= 0 && rad > rf + ringslack
                break
            end
            if rf >= 0 && time() > tlim
                break
            end
            for dr in -rad:rad
                local r = trr + dr
                (r < rlo || r > rhi) && continue
                local rem = rad - abs(dr)
                for sgn in (1, -1)
                    (rem == 0 && sgn == -1) && continue
                    local c = tcc + sgn * rem
                    (c < cl0 || c > ch0) && continue
                    pos[1, i] = r
                    pos[2, i] = c
                    local v = inscost(i, pos, placed, bestv)
                    if v < bestv - 1e-9
                        bestv = v
                        br = r
                        bc = c
                        if rf < 0
                            rf = rad
                        end
                    end
                end
            end
        end
        pos[1, i] = br
        pos[2, i] = bc
        return bestv
    end
    anctgt = zeros(Int, 2, N)
    for i in 1:N, a in 1:2
        bv = Inf
        bx = plo[a, i]
        hi2 = min(phi[a, i], plo[a, i] + 200000)
        for x in plo[a, i]:hi2
            vv = wcv[a, i] * ancval(i, a, x) + posw[a, i] * x
            if vv < bv - 1e-12
                bv = vv
                bx = x
            end
        end
        anctgt[a, i] = bx
    end
    function target(i, pos, placed)
        local rs_ = Int[]
        local cs_ = Int[]
        for (j, e) in nbrs[i]
            if placed[j]
                push!(rs_, pos[1, j])
                push!(cs_, pos[2, j])
            end
        end
        if isempty(rs_)
            return (anctgt[1, i], anctgt[2, i])
        end
        sort!(rs_)
        sort!(cs_)
        return (rs_[cld(length(rs_), 2)], cs_[cld(length(cs_), 2)])
    end
    function bfsorder()
        local deg = [length(nbrs[i]) for i in 1:N]
        local seen = falses(N)
        local ordL = Int[]
        while length(ordL) < N
            local s0 = 0
            local bd = -1
            for i in 1:N
                if !seen[i] && deg[i] > bd
                    bd = deg[i]
                    s0 = i
                end
            end
            seen[s0] = true
            push!(ordL, s0)
            local q = [s0]
            local h = 1
            while h <= length(q)
                local u0 = q[h]
                h += 1
                local nb = sort(unique([j for (j, e) in nbrs[u0]]), by = j -> (-deg[j], j))
                for j in nb
                    if !seen[j]
                        seen[j] = true
                        push!(ordL, j)
                        push!(q, j)
                    end
                end
            end
        end
        return ordL
    end
    function greedy(ordG, tlim)
        local pos = zeros(Int, 2, N)
        for i in 1:N
            pos[1, i] = anctgt[1, i]
            pos[2, i] = anctgt[2, i]
        end
        local placed = falses(N)
        for i in ordG
            local tg = target(i, pos, placed)
            local v = bestcell(i, pos, placed, tg[1], tg[2], tlim)
            if v == Inf
                return nothing
            end
            placed[i] = true
        end
        return pos
    end
    function lattice(ordL)
        N == 0 && return zeros(Int, 2, 0)
        local R0 = maximum(plo[1, :])
        local R1 = minimum(phi[1, :])
        local C0 = maximum(plo[2, :])
        local C1 = minimum(phi[2, :])
        local gr = 1
        local gc = 1
        for p in 1:P, o in popts[p]
            if o[1] == 1
                gr = max(gr, ceil(Int, o[4]))
            else
                gc = max(gc, ceil(Int, o[4]))
            end
        end
        local mr = round(Int, sum(anctgt[1, :]) / N)
        local mc = round(Int, sum(anctgt[2, :]) / N)
        local cands = sort(collect(1:N), by = k -> (abs(k - sqrt(N)), k))
        for kr in cands
            local kc = cld(N, kr)
            local nR = (kr - 1) * gr
            local nC = (kc - 1) * gc
            (nR <= R1 - R0 && nC <= C1 - C0) || continue
            local r0 = clamp(mr - div(nR, 2), R0, R1 - nR)
            local c0 = clamp(mc - div(nC, 2), C0, C1 - nC)
            local pos = zeros(Int, 2, N)
            for (t, i) in enumerate(ordL)
                local q = t - 1
                pos[1, i] = r0 + div(q, kc) * gr
                pos[2, i] = c0 + mod(q, kc) * gc
            end
            if total(pos) < Inf
                return pos
            end
        end
        return nothing
    end
    function buildx(pos)
        local x = zeros(nv)
        for k in 1:nv
            x[k] = clamp(0.0, vlb[k], vub[k])
        end
        for i in 1:N, a in 1:2
            x[posv[a, i]] = pos[a, i]
        end
        local zs = zeros(Int, P)
        for p in 1:P
            for o in popts[p]
                x[o[5]] = 0.0
            end
            local bb = pairbest(p, pos)
            zs[p] = bb[2]
            if bb[2] > 0
                x[bb[2]] = 1.0
            end
        end
        for e in 1:E
            local zsel = edgePair[e] > 0 ? zs[edgePair[e]] : 0
            local ec = edgecost(e, pos, zsel)
            x[dv[1, e]] = ec[2]
            x[dv[2, e]] = ec[3]
        end
        local s3 = 0.0
        for i in 1:N, a in 1:2
            local v = ancval(i, a, pos[a, i])
            x[cv[a, i]] = v
            s3 += c3coef[a, i] * v
        end
        if s3 < c3lo && c3a > 0
            x[cv[c3a, c3i]] += (c3lo - s3) / c3coef[c3a, c3i] + 1e-9
        end
        return x
    end
    function checkx(x)
        for k in 1:nv
            if x[k] < vlb[k] - 1e-7 || x[k] > vub[k] + 1e-7
                return false
            end
            if isint[k] && abs(x[k] - round(x[k])) > 1e-9
                return false
            end
        end
        for t in eachindex(cterms)
            local s = 0.0
            for (k, c) in cterms[t]
                s += c * x[k]
            end
            if s < clo[t] - 1e-6 || s > chi[t] + 1e-6
                return false
            end
        end
        return true
    end
    function objx(x)
        local s = objk
        for k in 1:nv
            s += objc[k] * x[k]
        end
        return s
    end
    function todict(x)
        local d = Dict{String,Float64}()
        for nmv in lr.original.variable_names
            local k = get(idx, nmv, 0)
            d[nmv] = k > 0 ? x[k] : 0.0
        end
        return d
    end
    ordB = bfsorder()
    tlim = t0 + 0.35 * budget
    found = false
    xsol = zeros(nv)
    phase = "none"
    for attempt in 1:3
        if found || (attempt > 1 && time() > tlim)
            break
        end
        ordA = attempt == 1 ? ordB : (attempt == 2 ? reverse(ordB) : collect(1:N))
        pg = greedy(ordA, tlim)
        if pg !== nothing
            xx = buildx(pg)
            if checkx(xx)
                xsol = xx
                found = true
                phase = string("greedy_", attempt)
            end
        end
    end
    if !found
        pl = lattice(ordB)
        if pl !== nothing
            xl = buildx(pl)
            if checkx(xl)
                xsol = xl
                found = true
                phase = "lattice"
            end
        end
    end
    if !found
        pg2 = greedy(ordB, t0 + 0.6 * budget)
        xsol = pg2 !== nothing ? buildx(pg2) : buildx(anctgt)
        phase = "unchecked"
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => todict(xsol), "diagnostics" => Dict{String,Any}("phase" => phase, "objective" => objx(xsol)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    m = lr.original.model
    allv = all_variables(m)
    nv = length(allv)
    vk = Dict{VariableRef,Int}()
    idx = Dict{String,Int}()
    vlb = fill(-Inf, nv)
    vub = fill(Inf, nv)
    isint = falses(nv)
    for (k, v) in enumerate(allv)
        vk[v] = k
        idx[name(v)] = k
        if is_fixed(v)
            vlb[k] = fix_value(v)
            vub[k] = fix_value(v)
        else
            if has_lower_bound(v)
                vlb[k] = lower_bound(v)
            end
            if has_upper_bound(v)
                vub[k] = upper_bound(v)
            end
        end
        if is_binary(v)
            isint[k] = true
            vlb[k] = max(vlb[k], 0.0)
            vub[k] = min(vub[k], 1.0)
        elseif is_integer(v)
            isint[k] = true
        end
    end
    N = let n = 0
        while haskey(idx, string("row_", n + 1))
            n += 1
        end
        n
    end
    E = let n = 0
        while haskey(idx, string("drow_", n + 1))
            n += 1
        end
        n
    end
    P = let n = 0
        while haskey(idx, string("z_", n + 1, "_1"))
            n += 1
        end
        n
    end
    posv = zeros(Int, 2, N)
    cv = zeros(Int, 2, N)
    dv = zeros(Int, 2, E)
    for i in 1:N
        posv[1, i] = idx[string("row_", i)]
        posv[2, i] = idx[string("col_", i)]
        cv[1, i] = idx[string("crow_", i)]
        cv[2, i] = idx[string("ccol_", i)]
    end
    for e in 1:E
        dv[1, e] = idx[string("drow_", e)]
        dv[2, e] = idx[string("dcol_", e)]
    end
    entOf = zeros(Int, nv)
    axOf = zeros(Int, nv)
    cEnt = zeros(Int, nv)
    cAx = zeros(Int, nv)
    for i in 1:N, a in 1:2
        entOf[posv[a, i]] = i
        axOf[posv[a, i]] = a
        cEnt[cv[a, i]] = i
        cAx[cv[a, i]] = a
    end
    plo = zeros(Int, 2, N)
    phi = zeros(Int, 2, N)
    for i in 1:N, a in 1:2
        kk = posv[a, i]
        plo[a, i] = isfinite(vlb[kk]) ? ceil(Int, vlb[kk] - 1e-9) : -100000
        phi[a, i] = isfinite(vub[kk]) ? floor(Int, vub[kk] + 1e-9) : 100000
    end
    sg = lr.original.objective_sense == :Max ? -1.0 : 1.0
    objc = zeros(nv)
    objf = objective_function(m)
    for (v, c) in objf.terms
        objc[vk[v]] += c
    end
    objk = objf.constant
    wd = zeros(2, E)
    wcv = zeros(2, N)
    posw = zeros(2, N)
    for e in 1:E, a in 1:2
        wd[a, e] = sg * objc[dv[a, e]]
    end
    for i in 1:N, a in 1:2
        wcv[a, i] = sg * objc[cv[a, i]]
        posw[a, i] = sg * objc[posv[a, i]]
    end
    cterms = Vector{Vector{Tuple{Int,Float64}}}()
    clo = Float64[]
    chi = Float64[]
    cname = String[]
    for (F, S) in list_of_constraint_types(m)
        F <: GenericAffExpr || continue
        for cref in all_constraints(m, F, S)
            co = constraint_object(cref)
            f = co.func
            st = co.set
            cst = f.constant
            lo = -Inf
            hi = Inf
            if st isa MOI.GreaterThan
                lo = st.lower - cst
            elseif st isa MOI.LessThan
                hi = st.upper - cst
            elseif st isa MOI.EqualTo
                lo = st.value - cst
                hi = lo
            elseif st isa MOI.Interval
                lo = st.lower - cst
                hi = st.upper - cst
            else
                continue
            end
            tl0 = Tuple{Int,Float64}[]
            for (v, c) in f.terms
                push!(tl0, (vk[v], c))
            end
            push!(cterms, tl0)
            push!(clo, lo)
            push!(chi, hi)
            push!(cname, name(cref))
        end
    end
    popts = [Tuple{Int,Int,Int,Float64,Int}[] for _ in 1:P]
    pairidx = zeros(Int, N, N)
    anch = [Tuple{Float64,Float64,Float64}[] for a in 1:2, i in 1:N]
    erows = [Tuple{Float64,Float64,Vector{Tuple{Int,Float64}}}[] for a in 1:2, e in 1:E]
    ezr = [Tuple{Int,Float64,Float64}[] for a in 1:2, e in 1:E]
    mlb = fill(-Inf, E)
    dub = zeros(2, E)
    for e in 1:E, a in 1:2
        dub[a, e] = vub[dv[a, e]]
    end
    eu = zeros(Int, E)
    ev = zeros(Int, E)
    c3coef = zeros(2, N)
    c3ref = Ref(-Inf)
    for t in eachindex(cterms)
        parts = split(cname[t], '_')
        fam = parts[1]
        tl1 = cterms[t]
        lo = clo[t]
        hi = chi[t]
        if fam == "c1" || fam == "c2"
            isfinite(lo) || continue
            pe = 0
            pa = 0
            pc = 0.0
            cc = 0.0
            for (k, c) in tl1
                if entOf[k] > 0
                    pe = entOf[k]
                    pa = axOf[k]
                    pc = c
                elseif cEnt[k] > 0
                    cc = c
                end
            end
            (pe > 0 && cc > 0) || continue
            push!(anch[pa, pe], (lo, pc, cc))
        elseif fam == "c3"
            isfinite(lo) || continue
            c3ref[] = lo
            for (k, c) in tl1
                if cEnt[k] > 0
                    c3coef[cAx[k], cEnt[k]] += c
                end
            end
        elseif fam == "c5" || fam == "c6"
            length(parts) >= 3 || continue
            p = tryparse(Int, parts[2])
            kq = tryparse(Int, parts[3])
            (p === nothing || kq === nothing) && continue
            (1 <= p <= P) || continue
            isfinite(lo) || continue
            fr = 0
            to = 0
            ax = 0
            zc = 0.0
            zvar = 0
            for (k, c) in tl1
                if entOf[k] > 0
                    ax = axOf[k]
                    if c > 0
                        to = entOf[k]
                    else
                        fr = entOf[k]
                    end
                elseif isint[k]
                    zvar = k
                    zc = c
                end
            end
            if zvar == 0
                zoff = fam == "c5" ? 0 : 2
                zn = string("z_", p, "_", zoff + kq)
                haskey(idx, zn) || continue
                zvar = idx[zn]
            end
            (fr > 0 && to > 0 && fr != to) || continue
            push!(popts[p], (ax, fr, to, lo - zc, zvar))
            pairidx[fr, to] = p
            pairidx[to, fr] = p
        elseif fam == "c9"
            length(parts) >= 2 || continue
            e = tryparse(Int, parts[2])
            (e === nothing || !(1 <= e <= E)) && continue
            if isfinite(lo)
                mlb[e] = max(mlb[e], lo)
            end
        elseif fam == "c10" || fam == "c11" || fam == "c12" || fam == "c13" || fam == "c14" || fam == "c15"
            length(parts) >= 2 || continue
            e = tryparse(Int, parts[2])
            (e === nothing || !(1 <= e <= E)) && continue
            a = (fam == "c10" || fam == "c12" || fam == "c14") ? 1 : 2
            dc = 0.0
            zc = 0.0
            zvar = 0
            tt = Tuple{Int,Float64}[]
            for (k, c) in tl1
                if k == dv[a, e]
                    dc += c
                elseif entOf[k] > 0
                    push!(tt, (entOf[k], c))
                elseif isint[k]
                    zvar = k
                    zc = c
                end
            end
            dc > 0 || continue
            if fam == "c10" || fam == "c11"
                isfinite(lo) || continue
                push!(erows[a, e], (lo, dc, tt))
                for (en, c) in tt
                    if eu[e] == 0
                        eu[e] = en
                    elseif en != eu[e]
                        ev[e] = en
                    end
                end
            elseif fam == "c12" || fam == "c13"
                isfinite(lo) || continue
                if zvar > 0
                    push!(ezr[a, e], (zvar, (lo - zc) / dc, lo / dc))
                else
                    push!(erows[a, e], (lo, dc, Tuple{Int,Float64}[]))
                end
            else
                if isfinite(hi)
                    dub[a, e] = min(dub[a, e], hi / dc)
                end
            end
        end
    end
    c3lo = c3ref[]
    edgePair = zeros(Int, E)
    pairEdges = [Int[] for _ in 1:P]
    nbrs = [Tuple{Int,Int}[] for _ in 1:N]
    for e in 1:E
        u = eu[e]
        w = ev[e]
        (u > 0 && w > 0) || continue
        p = pairidx[u, w]
        edgePair[e] = p
        if p > 0
            push!(pairEdges[p], e)
        end
        push!(nbrs[u], (w, e))
        push!(nbrs[w], (u, e))
    end
    c3sel = let ba = 0, bi = 0, brt = Inf
        for i in 1:N, a in 1:2
            if c3coef[a, i] > 1e-12 && !isfinite(vub[cv[a, i]])
                rr = wcv[a, i] / c3coef[a, i]
                if rr < brt
                    brt = rr
                    ba = a
                    bi = i
                end
            end
        end
        (ba, bi, brt)
    end
    c3a = c3sel[1]
    c3i = c3sel[2]
    c3rate = isfinite(c3sel[3]) ? c3sel[3] : 1e9
    maxgap = let g = 1.0
        for p in 1:P, o in popts[p]
            g = max(g, o[4])
        end
        min(g, 1000.0)
    end
    ringslack = 2 * ceil(Int, maxgap) + 4
    function optvalid(o, pos)
        local d = pos[o[1], o[3]] - pos[o[1], o[2]]
        return d >= 1 && d + 1e-9 >= o[4]
    end
    function ancval(i, a, x)
        local lbv = isfinite(vlb[cv[a, i]]) ? vlb[cv[a, i]] : 0.0
        for (lo_, pc_, cc_) in anch[a, i]
            local s = (lo_ - pc_ * x) / cc_
            if s > lbv
                lbv = s
            end
        end
        return lbv
    end
    function edgecost(e, pos, zsel)
        local d1 = 0.0
        local d2 = 0.0
        for a in 1:2
            local lbv = isfinite(vlb[dv[a, e]]) ? vlb[dv[a, e]] : 0.0
            for (lo_, dc_, tt_) in erows[a, e]
                local s = lo_
                for (en, c) in tt_
                    s -= c * pos[a, en]
                end
                s /= dc_
                if s > lbv
                    lbv = s
                end
            end
            for (zv, v1, v0) in ezr[a, e]
                local vv = zv == zsel ? v1 : v0
                if vv > lbv
                    lbv = vv
                end
            end
            if lbv > dub[a, e] + 1e-9
                return (Inf, 0.0, 0.0)
            end
            if a == 1
                d1 = lbv
            else
                d2 = lbv
            end
        end
        local def = mlb[e] - d1 - d2
        if def > 1e-12
            local fa = wd[1, e] <= wd[2, e] ? 1 : 2
            for a in (fa, 3 - fa)
                local room = a == 1 ? dub[1, e] - d1 : dub[2, e] - d2
                local r = min(def, room)
                if r > 0
                    if a == 1
                        d1 += r
                    else
                        d2 += r
                    end
                    def -= r
                end
            end
            if def > 1e-9
                return (Inf, 0.0, 0.0)
            end
        end
        return (wd[1, e] * d1 + wd[2, e] * d2, d1, d2)
    end
    function pairbest(p, pos)
        local pe = pairEdges[p]
        if isempty(popts[p])
            local c0 = 0.0
            for e in pe
                c0 += edgecost(e, pos, 0)[1]
            end
            return (c0, 0)
        end
        local bestv = Inf
        local bz = 0
        for o in popts[p]
            optvalid(o, pos) || continue
            local c = 0.0
            for e in pe
                c += edgecost(e, pos, o[5])[1]
            end
            if c < bestv
                bestv = c
                bz = o[5]
            end
            if isempty(pe) && bz > 0
                break
            end
        end
        return (bestv, bz)
    end
    function inscost(i, pos, placed, bound)
        local c = 0.0
        for a in 1:2
            local x = pos[a, i]
            c += wcv[a, i] * ancval(i, a, x) + posw[a, i] * x
        end
        for j in 1:N
            (j == i || !placed[j]) && continue
            local p = pairidx[i, j]
            (p == 0 || !isempty(pairEdges[p]) || isempty(popts[p])) && continue
            local okv = false
            for o in popts[p]
                if optvalid(o, pos)
                    okv = true
                    break
                end
            end
            okv || return Inf
        end
        for (j, e) in nbrs[i]
            placed[j] || continue
            if edgePair[e] == 0
                c += edgecost(e, pos, 0)[1]
            end
        end
        for j in 1:N
            (j == i || !placed[j]) && continue
            local p = pairidx[i, j]
            (p == 0 || isempty(pairEdges[p])) && continue
            local bb = pairbest(p, pos)
            c += bb[1]
            c > bound && return c
        end
        return c
    end
    function total(pos)
        local tot = 0.0
        local s3 = 0.0
        for i in 1:N, a in 1:2
            local x = pos[a, i]
            if x < plo[a, i] || x > phi[a, i]
                return Inf
            end
            local v = ancval(i, a, x)
            tot += wcv[a, i] * v + posw[a, i] * x
            s3 += c3coef[a, i] * v
        end
        if s3 < c3lo
            tot += (c3lo - s3) * c3rate
        end
        for p in 1:P
            local bb = pairbest(p, pos)
            if bb[1] == Inf
                return Inf
            end
            tot += bb[1]
        end
        for e in 1:E
            if edgePair[e] == 0
                local ec = edgecost(e, pos, 0)
                if ec[1] == Inf
                    return Inf
                end
                tot += ec[1]
            end
        end
        return tot
    end
    function bestcell(i, pos, placed, tr, tc, tlim)
        local rlo = plo[1, i]
        local rhi = phi[1, i]
        local cl0 = plo[2, i]
        local ch0 = phi[2, i]
        local orr = pos[1, i]
        local occ = pos[2, i]
        local trr = clamp(tr, rlo, rhi)
        local tcc = clamp(tc, cl0, ch0)
        local maxrad = max(trr - rlo, rhi - trr) + max(tcc - cl0, ch0 - tcc)
        local bestv = Inf
        local br = orr
        local bc = occ
        local rf = -1
        for rad in 0:maxrad
            if rf >= 0 && rad > rf + ringslack
                break
            end
            if rf >= 0 && time() > tlim
                break
            end
            for dr in -rad:rad
                local r = trr + dr
                (r < rlo || r > rhi) && continue
                local rem = rad - abs(dr)
                for sgn in (1, -1)
                    (rem == 0 && sgn == -1) && continue
                    local c = tcc + sgn * rem
                    (c < cl0 || c > ch0) && continue
                    pos[1, i] = r
                    pos[2, i] = c
                    local v = inscost(i, pos, placed, bestv)
                    if v < bestv - 1e-9
                        bestv = v
                        br = r
                        bc = c
                        if rf < 0
                            rf = rad
                        end
                    end
                end
            end
        end
        pos[1, i] = br
        pos[2, i] = bc
        return bestv
    end
    anctgt = zeros(Int, 2, N)
    for i in 1:N, a in 1:2
        bv = Inf
        bx = plo[a, i]
        hi2 = min(phi[a, i], plo[a, i] + 200000)
        for x in plo[a, i]:hi2
            vv = wcv[a, i] * ancval(i, a, x) + posw[a, i] * x
            if vv < bv - 1e-12
                bv = vv
                bx = x
            end
        end
        anctgt[a, i] = bx
    end
    function target(i, pos, placed)
        local rs_ = Int[]
        local cs_ = Int[]
        for (j, e) in nbrs[i]
            if placed[j]
                push!(rs_, pos[1, j])
                push!(cs_, pos[2, j])
            end
        end
        if isempty(rs_)
            return (anctgt[1, i], anctgt[2, i])
        end
        sort!(rs_)
        sort!(cs_)
        return (rs_[cld(length(rs_), 2)], cs_[cld(length(cs_), 2)])
    end
    function bfsorder()
        local deg = [length(nbrs[i]) for i in 1:N]
        local seen = falses(N)
        local ordL = Int[]
        while length(ordL) < N
            local s0 = 0
            local bd = -1
            for i in 1:N
                if !seen[i] && deg[i] > bd
                    bd = deg[i]
                    s0 = i
                end
            end
            seen[s0] = true
            push!(ordL, s0)
            local q = [s0]
            local h = 1
            while h <= length(q)
                local u0 = q[h]
                h += 1
                local nb = sort(unique([j for (j, e) in nbrs[u0]]), by = j -> (-deg[j], j))
                for j in nb
                    if !seen[j]
                        seen[j] = true
                        push!(ordL, j)
                        push!(q, j)
                    end
                end
            end
        end
        return ordL
    end
    function buildx(pos)
        local x = zeros(nv)
        for k in 1:nv
            x[k] = clamp(0.0, vlb[k], vub[k])
        end
        for i in 1:N, a in 1:2
            x[posv[a, i]] = pos[a, i]
        end
        local zs = zeros(Int, P)
        for p in 1:P
            for o in popts[p]
                x[o[5]] = 0.0
            end
            local bb = pairbest(p, pos)
            zs[p] = bb[2]
            if bb[2] > 0
                x[bb[2]] = 1.0
            end
        end
        for e in 1:E
            local zsel = edgePair[e] > 0 ? zs[edgePair[e]] : 0
            local ec = edgecost(e, pos, zsel)
            x[dv[1, e]] = ec[2]
            x[dv[2, e]] = ec[3]
        end
        local s3 = 0.0
        for i in 1:N, a in 1:2
            local v = ancval(i, a, pos[a, i])
            x[cv[a, i]] = v
            s3 += c3coef[a, i] * v
        end
        if s3 < c3lo && c3a > 0
            x[cv[c3a, c3i]] += (c3lo - s3) / c3coef[c3a, c3i] + 1e-9
        end
        return x
    end
    function checkx(x)
        for k in 1:nv
            if x[k] < vlb[k] - 1e-7 || x[k] > vub[k] + 1e-7
                return false
            end
            if isint[k] && abs(x[k] - round(x[k])) > 1e-9
                return false
            end
        end
        for t in eachindex(cterms)
            local s = 0.0
            for (k, c) in cterms[t]
                s += c * x[k]
            end
            if s < clo[t] - 1e-6 || s > chi[t] + 1e-6
                return false
            end
        end
        return true
    end
    function objx(x)
        local s = objk
        for k in 1:nv
            s += objc[k] * x[k]
        end
        return s
    end
    function todict(x)
        local d = Dict{String,Float64}()
        for nmv in lr.original.variable_names
            local k = get(idx, nmv, 0)
            d[nmv] = k > 0 ? x[k] : 0.0
        end
        return d
    end
    fs = Dict{String,Float64}()
    for (kk0, vv0) in feasible_solution
        fs[String(kk0)] = Float64(vv0)
    end
    retin = Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("improved" => false))
    tl = t0 + 0.6 * budget
    xin = zeros(nv)
    for (nmv, kk1) in idx
        xin[kk1] = get(fs, nmv, 0.0)
    end
    inobj = objx(xin)
    cur = zeros(Int, 2, N)
    for i in 1:N, a in 1:2
        cur[a, i] = round(Int, xin[posv[a, i]])
    end
    curc = total(cur)
    if !(curc < Inf)
        return retin
    end
    ordB = bfsorder()
    best = copy(cur)
    bestc = curc
    nk = 0
    iters = 0
    while time() < tl
        iters += 1
        if curc < bestc - 1e-9
            best = copy(cur)
            bestc = curc
        end
        improved = false
        for i in 1:N
            time() > tl && break
            trial = copy(cur)
            placed = trues(N)
            placed[i] = false
            tg = target(i, trial, placed)
            if bestcell(i, trial, placed, tg[1], tg[2], tl) < Inf
                tc = total(trial)
                if tc < curc - 1e-9
                    cur = trial
                    curc = tc
                    improved = true
                end
            end
        end
        for e in 1:E
            time() > tl && break
            u = eu[e]
            w = ev[e]
            (u > 0 && w > 0) || continue
            for fl in 1:2
                f1 = fl == 1 ? u : w
                s1 = fl == 1 ? w : u
                trial = copy(cur)
                placed = trues(N)
                placed[u] = false
                placed[w] = false
                ok = true
                for y in (f1, s1)
                    tg = target(y, trial, placed)
                    if bestcell(y, trial, placed, tg[1], tg[2], tl) == Inf
                        ok = false
                        break
                    end
                    placed[y] = true
                end
                if ok
                    tc = total(trial)
                    if tc < curc - 1e-9
                        cur = trial
                        curc = tc
                        improved = true
                    end
                end
            end
        end
        for i in 1:(N - 1)
            time() > tl && break
            for j in (i + 1):N
                trial = copy(cur)
                trial[1, i] = cur[1, j]
                trial[2, i] = cur[2, j]
                trial[1, j] = cur[1, i]
                trial[2, j] = cur[2, i]
                tc = total(trial)
                if tc < curc - 1e-9
                    cur = trial
                    curc = tc
                    improved = true
                end
            end
        end
        for dr in -2:2, dcx in -2:2
            (dr == 0 && dcx == 0) && continue
            trial = copy(cur)
            for i in 1:N
                trial[1, i] += dr
                trial[2, i] += dcx
            end
            tc = total(trial)
            if tc < curc - 1e-9
                cur = trial
                curc = tc
                improved = true
            end
        end
        if curc < bestc - 1e-9
            best = copy(cur)
            bestc = curc
        end
        if !improved && N > 0
            nk += 1
            kq = (nk - 1) % N + 1
            cyc = div(nk - 1, N)
            hops = 1 + cyc % 2
            rev = (div(cyc, 2) % 2) == 1
            rs = falses(N)
            rs[kq] = true
            frontier = [kq]
            for h in 1:hops
                nf = Int[]
                for u2 in frontier
                    for (j, e2) in nbrs[u2]
                        if !rs[j]
                            rs[j] = true
                            push!(nf, j)
                        end
                    end
                end
                frontier = nf
            end
            rest = [i for i in ordB if rs[i] && i != kq]
            if rev
                rest = reverse(rest)
            end
            sub = vcat([kq], rest)
            trial = copy(best)
            placed = .!rs
            ok = true
            for y in sub
                tg = target(y, trial, placed)
                if bestcell(y, trial, placed, tg[1], tg[2], tl) == Inf
                    ok = false
                    break
                end
                placed[y] = true
            end
            tck = ok ? total(trial) : Inf
            if tck < Inf
                cur = trial
                curc = tck
            else
                cur = copy(best)
                curc = bestc
            end
        end
    end
    if curc < bestc - 1e-9
        best = copy(cur)
        bestc = curc
    end
    xb = buildx(best)
    if checkx(xb) && objx(xb) < inobj - 1e-7
        return Dict{String,Any}("method" => "agent_generated", "variables" => todict(xb), "diagnostics" => Dict{String,Any}("improved" => true, "iters" => iters, "kicks" => nk, "obj" => objx(xb), "in_obj" => inobj))
    end
    return retin
end
