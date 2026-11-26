function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    tlimit = t0 + 0.35 * budget
    orig = lr.original
    model = orig.model
    vnames = orig.variable_names
    function intsof(s)
        local out = Int[]
        local cur = 0
        local indig = false
        for ch in s
            if '0' <= ch <= '9'
                cur = cur * 10 + (ch - '0')
                indig = true
            elseif indig
                push!(out, cur)
                cur = 0
                indig = false
            end
        end
        indig && push!(out, cur)
        return out
    end
    function prefof(s)
        local q = findfirst('[', s)
        return q === nothing ? String(s) : String(s[1:q-1])
    end
    nK = 0; nF = 0; nB = 0; nW = 0; nD = 0
    deltaN = Dict{Tuple{Int,Int},String}()
    pN = Dict{Tuple{Int,Int},String}()
    vN = Dict{Tuple{Int,Int},String}()
    eN = Dict{Tuple{Int,Int},String}()
    mN = Dict{Int,String}()
    xN = Dict{Tuple{Int,Int},String}()
    rbN = Dict{NTuple{3,Int},String}()
    raN = Dict{NTuple{3,Int},String}()
    for s0 in vnames
        s = String(s0)
        pf = prefof(s)
        id = intsof(s)
        if pf == "Delta" && length(id) == 2
            deltaN[(id[1], id[2])] = s; nK = max(nK, id[1]); nF = max(nF, id[2])
        elseif pf == "p" && length(id) == 2
            pN[(id[1], id[2])] = s; nB = max(nB, id[1]); nW = max(nW, id[2])
        elseif pf == "v" && length(id) == 2
            vN[(id[1], id[2])] = s; nW = max(nW, id[1]); nD = max(nD, id[2])
        elseif pf == "e" && length(id) == 2
            eN[(id[1], id[2])] = s; nW = max(nW, id[1]); nD = max(nD, id[2])
        elseif pf == "m" && length(id) == 1
            mN[id[1]] = s; nW = max(nW, id[1])
        elseif pf == "x" && length(id) == 2
            xN[(id[1], id[2])] = s; nB = max(nB, id[1])
        elseif pf == "r_before" && length(id) == 3
            rbN[(id[1], id[2], id[3])] = s
        elseif pf == "r_after" && length(id) == 3
            raN[(id[1], id[2], id[3])] = s
        end
    end
    objf = objective_function(model)
    objc = Dict{String,Float64}()
    objconst = 0.0
    try
        objconst = Float64(objf.constant)
    catch
        objconst = 0.0
    end
    for (var, c) in objf.terms
        s = name(var)
        objc[s] = get(objc, s, 0.0) + Float64(c)
    end
    cDelta = zeros(nK, nF); cvw = zeros(nW, nD); cew = zeros(nW, nD)
    for ((k, f), s) in deltaN; cDelta[k, f] = get(objc, s, 0.0); end
    for ((w, d), s) in vN; cvw[w, d] = get(objc, s, 0.0); end
    for ((w, d), s) in eN; cew[w, d] = get(objc, s, 0.0); end
    rhsByName = Dict{String,Float64}()
    senseByName = Dict{String,Symbol}()
    for c in orig.constraint_data
        rhsByName[string(c.name)] = Float64(c.rhs)
        senseByName[string(c.name)] = Symbol(c.sense)
    end
    boxShip = zeros(Int, nB); boxDest = zeros(Int, nB); truckDock = zeros(Int, nW)
    ready = zeros(nB, nW)
    c7d = Dict{Tuple{Int,Int},NTuple{4,Float64}}()
    c7t = Dict{Tuple{Int,Int},Vector{Tuple{String,Float64}}}()
    c7s = Dict{Tuple{Int,Int},Symbol}()
    Lv = zeros(3); ell = fill(NaN, nB, 3); capb = fill(Inf, nB, 3)
    for (Fty, Sty) in list_of_constraint_types(model)
        Fty == VariableRef && continue
        for cref in all_constraints(model, Fty, Sty)
            cn = name(cref)
            us = findfirst('_', cn)
            us === nothing && continue
            g = cn[1:us-1]
            (g == "c3" || g == "c4" || g == "c6" || g == "c7" || g == "c8" || g == "c9" || g == "c11") || continue
            id = Int[]; okid = true
            for t in split(cn[us+1:end], '_')
                vv = tryparse(Int, t)
                if vv === nothing; okid = false; break; end
                push!(id, vv)
            end
            okid || continue
            haskey(rhsByName, cn) || continue
            rhs = rhsByName[cn]
            trm = nothing
            try
                trm = constraint_object(cref).func.terms
            catch
                trm = nothing
            end
            trm === nothing && continue
            if g == "c3" && length(id) == 3
                f = id[1]; k = id[2]; i = id[3]
                (1 <= i <= nB) && (boxShip[i] = k)
                for (var, c) in trm
                    s = name(var)
                    if prefof(s) == "p"
                        ii = intsof(s)
                        if length(ii) == 2 && 1 <= ii[2] <= nW; truckDock[ii[2]] = f; end
                    end
                end
            elseif g == "c4" && length(id) == 3
                (1 <= id[2] <= nB) && (boxDest[id[2]] = id[1])
            elseif g == "c6"
                cm = 0.0; cp = 0.0; ib = 0; wb = 0
                for (var, c) in trm
                    s = name(var); pf = prefof(s)
                    if pf == "m"
                        cm += c
                    elseif pf == "p"
                        cp += c; ii = intsof(s)
                        if length(ii) == 2; ib = ii[1]; wb = ii[2]; end
                    end
                end
                if cm > 1e-12 && 1 <= ib <= nB && 1 <= wb <= nW
                    ready[ib, wb] = max(ready[ib, wb], (rhs - cp) / cm)
                end
            elseif g == "c7"
                cm = 0.0; cvv = 0.0; ce = 0.0; key = (0, 0)
                tl7 = Tuple{String,Float64}[]
                for (var, c) in trm
                    s = name(var); pf = prefof(s)
                    push!(tl7, (String(s), Float64(c)))
                    if pf == "m"
                        cm += c
                    elseif pf == "v"
                        cvv += c
                    elseif pf == "e"
                        ce += c; ii = intsof(s)
                        length(ii) == 2 && (key = (ii[1], ii[2]))
                    end
                end
                if key[1] > 0
                    c7d[key] = (cm, cvv, ce, rhs)
                    c7t[key] = tl7
                    c7s[key] = get(senseByName, cn, :leq)
                end
            elseif (g == "c8" || g == "c9") && length(id) == 3
                i = id[1]; j = id[2]; a = id[3]
                (1 <= a <= 3) || continue
                Lc = 0.0
                for (var, c) in trm
                    pf = prefof(name(var))
                    if pf == "r_before" || pf == "r_after"; Lc += c; end
                end
                Lc > 0 || continue
                Lv[a] = max(Lv[a], Lc)
                b = g == "c8" ? i : j
                (1 <= b <= nB) && (ell[b, a] = Lc - rhs)
            elseif g == "c11" && length(id) == 2
                i = id[1]; a = id[2]
                cx = 0.0
                for (var, c) in trm; cx += c; end
                if cx > 1e-12 && 1 <= i <= nB && 1 <= a <= 3
                    capb[i, a] = min(capb[i, a], rhs / cx)
                end
            end
        end
    end
    for i in 1:nB, a in 1:3
        if isnan(ell[i, a])
            ell[i, a] = (Lv[a] > 0 && isfinite(capb[i, a])) ? max(0.0, Lv[a] - capb[i, a]) : 0.0
        end
    end
    for a in 1:3
        if Lv[a] <= 0
            mx = 0.0
            for i in 1:nB
                isfinite(capb[i, a]) && (mx = max(mx, capb[i, a] + ell[i, a]))
            end
            Lv[a] = mx > 0 ? mx : 1.0
        end
    end
    for i in 1:nB, a in 1:3
        isfinite(capb[i, a]) || (capb[i, a] = Lv[a] - ell[i, a])
    end
    vol = [ell[i, 1] * ell[i, 2] * ell[i, 3] for i in 1:nB]
    truckVol = Lv[1] * Lv[2] * Lv[3]
    dockTrucks = [Int[w for w in 1:nW if truckDock[w] == f] for f in 1:nF]
    rep = [isempty(dockTrucks[f]) ? 0 : dockTrucks[f][1] for f in 1:nF]
    boxesOf = [Int[i for i in 1:nB if boxShip[i] == k] for k in 1:nK]
    shipVol = [isempty(boxesOf[k]) ? 0.0 : sum(vol[boxesOf[k]]) for k in 1:nK]
    function latecost(w::Int, d::Int, m::Float64)
        local t = get(c7d, (w, d), nothing)
        t === nothing && return 0.0
        t[3] >= -1e-12 && return 0.0
        return max(0.0, (t[1] * m + t[2] - t[4]) / (-t[3]))
    end
    function trk_cost(w::Int, d::Int, S::Vector{Int})
        local mm = 0.0
        for i in S; mm = max(mm, ready[i, w]); end
        return cvw[w, d] + cew[w, d] * latecost(w, d, mm)
    end
    function addpt!(pts::Vector{Vector{Float64}}, np::Vector{Float64})
        for q in pts
            if abs(q[1] - np[1]) < 1e-9 && abs(q[2] - np[2]) < 1e-9 && abs(q[3] - np[3]) < 1e-9
                return nothing
            end
        end
        push!(pts, np)
        return nothing
    end
    function ep_pack(order::Vector{Int}, ax::Vector{Int})
        local pb = Int[]
        local pp = Vector{Vector{Float64}}()
        local pts = Vector{Vector{Float64}}()
        push!(pts, [0.0, 0.0, 0.0])
        for i in order
            sort!(pts, by = q -> (q[ax[1]], q[ax[2]], q[ax[3]]))
            local ch = 0
            for qi in 1:length(pts)
                local q = pts[qi]
                local fits = true
                for a in 1:3
                    if q[a] > capb[i, a] + 1e-9; fits = false; break; end
                end
                fits || continue
                for t in 1:length(pb)
                    local j = pb[t]; local pj = pp[t]
                    if q[1] < pj[1] + ell[j, 1] - 1e-9 && pj[1] < q[1] + ell[i, 1] - 1e-9 && q[2] < pj[2] + ell[j, 2] - 1e-9 && pj[2] < q[2] + ell[i, 2] - 1e-9 && q[3] < pj[3] + ell[j, 3] - 1e-9 && pj[3] < q[3] + ell[i, 3] - 1e-9
                        fits = false; break
                    end
                end
                if fits; ch = qi; break; end
            end
            ch == 0 && return nothing
            local q0 = pts[ch]
            deleteat!(pts, ch)
            push!(pb, i); push!(pp, q0)
            for a in 1:3
                local np = copy(q0); np[a] += ell[i, a]
                np[a] > Lv[a] - 1e-9 && continue
                addpt!(pts, np)
                for b in 1:3
                    b == a && continue
                    local best = 0.0
                    for t in 1:length(pb)
                        local j = pb[t]; local pj = pp[t]
                        local top = pj[b] + ell[j, b]
                        top <= np[b] + 1e-9 || continue
                        local okc = true
                        for c in 1:3
                            c == b && continue
                            if !(pj[c] <= np[c] + 1e-9 && np[c] < pj[c] + ell[j, c] - 1e-9); okc = false; break; end
                        end
                        okc && (best = max(best, top))
                    end
                    if best < np[b] - 1e-9
                        local pr = copy(np); pr[b] = best; addpt!(pts, pr)
                    end
                end
            end
        end
        return (pb, pp)
    end
    packCache = Dict{Vector{Int},Any}()
    axperms = [[3, 2, 1], [1, 2, 3], [2, 1, 3], [3, 1, 2], [1, 3, 2], [2, 3, 1]]
    function pack(bs::Vector{Int})
        local key = sort(bs)
        if haskey(packCache, key); return packCache[key]; end
        local res = nothing
        if isempty(key)
            res = (Int[], Vector{Vector{Float64}}())
        else
            local tv = 0.0
            for i in key; tv += vol[i]; end
            if tv <= truckVol * (1 + 1e-9)
                local orders = Vector{Vector{Int}}()
                push!(orders, sort(key, by = i -> (-vol[i], i)))
                for a in 1:3
                    push!(orders, sort(key, by = i -> (-ell[i, a], -vol[i], i)))
                end
                push!(orders, sort(key, by = i -> (-(ell[i, 1] * ell[i, 2] + ell[i, 1] * ell[i, 3] + ell[i, 2] * ell[i, 3]), i)))
                for o in orders
                    for ax in axperms
                        local rr = ep_pack(o, ax)
                        if rr !== nothing; res = rr; break; end
                    end
                    res === nothing || break
                end
            end
        end
        packCache[key] = res
        return res
    end
    function ff_insert!(trucks::Vector{Vector{Int}}, i::Int, ord)
        for t in ord
            local cand = vcat(trucks[t], i)
            if pack(cand) !== nothing
                trucks[t] = cand
                return true
            end
        end
        return false
    end
    function ff_partition(seq::Vector{Int}, nmax::Int)
        local trucks = Vector{Vector{Int}}()
        for i in seq
            if !ff_insert!(trucks, i, 1:length(trucks))
                (length(trucks) >= nmax || pack([i]) === nothing) && return nothing
                push!(trucks, [i])
            end
        end
        return trucks
    end
    function compact(w::Int, P::Vector{Vector{Int}})
        local tr = [copy(t) for t in P]
        local changed = true
        while changed && length(tr) > 1 && time() < tlimit
            changed = false
            local ord = sortperm([sum(vol[i] for i in t) for t in tr])
            for t in ord
                local others = [copy(tr[s]) for s in 1:length(tr) if s != t]
                local mr = [maximum(ready[i, w] for i in S) for S in others]
                local oo = sortperm(mr, rev = true)
                local ok = true
                for i in sort(tr[t], by = i -> (-ready[i, w], -vol[i], i))
                    if !ff_insert!(others, i, oo); ok = false; break; end
                end
                if ok; tr = others; changed = true; break; end
            end
        end
        return tr
    end
    function part_cost(w::Int, d::Int, P::Vector{Vector{Int}})
        local c = 0.0
        for S in P; c += trk_cost(w, d, S); end
        return c
    end
    function chunk_partition(seq::Vector{Int}, n::Int)
        local tv = 0.0
        for i in seq; tv += vol[i]; end
        local target = tv / n
        local chunks = [Int[] for _ in 1:n]
        local c = 1
        local cvol = 0.0
        for i in seq
            if c < n && !isempty(chunks[c]) && cvol + vol[i] > target * (1 + 1e-9)
                c += 1; cvol = 0.0
            end
            push!(chunks[c], i); cvol += vol[i]
        end
        local overflow = Int[]
        for cc in 1:n
            while !isempty(chunks[cc]) && pack(chunks[cc]) === nothing
                push!(overflow, pop!(chunks[cc]))
            end
        end
        for i in overflow
            ff_insert!(chunks, i, 1:n) || return nothing
        end
        return [ch for ch in chunks if !isempty(ch)]
    end
    goCache = Dict{Any,Any}()
    function group_opts(f::Int, d::Int, bs::Vector{Int}, navail::Int)
        local key = (f, d, navail, sort(bs))
        haskey(goCache, key) && return goCache[key]
        local w = rep[f]
        local bestc = fill(Inf, navail)
        local best = Vector{Any}(nothing, navail)
        local consider = function (P)
            P === nothing && return nothing
            local n = length(P)
            (n == 0 || n > navail) && return nothing
            local c = part_cost(w, d, P)
            if c < bestc[n] - 1e-12; bestc[n] = c; best[n] = P; end
            return nothing
        end
        local seqR = sort(bs, by = i -> (-ready[i, w], -vol[i], i))
        local seqV = sort(bs, by = i -> (-vol[i], -ready[i, w], i))
        for seq in (seqR, seqV)
            local P = ff_partition(seq, navail)
            consider(P)
            P === nothing || consider(compact(w, P))
        end
        local nmin = 0
        for n in 1:navail
            if bestc[n] < Inf; nmin = n; break; end
        end
        local tv = 0.0
        for i in bs; tv += vol[i]; end
        local lb = max(1, ceil(Int, tv / truckVol - 1e-9))
        local hi = nmin > 0 ? min(navail, nmin + 2) : navail
        for n in lb:hi
            (time() > tlimit && nmin > 0) && break
            local P = chunk_partition(seqR, n)
            consider(P)
            P === nothing || consider(compact(w, P))
        end
        for n in 2:navail
            if bestc[n - 1] < bestc[n]; bestc[n] = bestc[n - 1]; best[n] = best[n - 1]; end
        end
        local res = (bestc, best)
        goCache[key] = res
        return res
    end
    dockCache = Dict{Any,Any}()
    function dock_eval(f::Int, ships::Vector{Int})
        local key = (f, sort(ships))
        haskey(dockCache, key) && return dockCache[key]
        local nWf = length(dockTrucks[f])
        local bydest = Dict{Int,Vector{Int}}()
        for k in ships, i in boxesOf[k]
            push!(get!(bydest, boxDest[i], Int[]), i)
        end
        local dests = sort(collect(keys(bydest)))
        local G = length(dests)
        local res = (Inf, nothing)
        if G == 0
            res = (0.0, Any[])
        elseif nWf >= G
            local dps = [fill(Inf, nWf + 1) for _ in 0:G]
            dps[1][1] = 0.0
            local chn = [zeros(Int, nWf + 1) for _ in 1:G]
            local opts = Any[]
            for g in 1:G
                local gopt = group_opts(f, dests[g], bydest[dests[g]], nWf)
                local bc = gopt[1]
                push!(opts, gopt[2])
                for t in 0:nWf
                    dps[g][t + 1] == Inf && continue
                    for n in 1:(nWf - t)
                        bc[n] == Inf && continue
                        local val = dps[g][t + 1] + bc[n]
                        if val < dps[g + 1][t + n + 1] - 1e-12
                            dps[g + 1][t + n + 1] = val
                            chn[g][t + n + 1] = n
                        end
                    end
                end
            end
            local fm = findmin(dps[G + 1])
            if fm[1] < Inf
                local plan = Any[]
                local t = fm[2] - 1
                for g in G:-1:1
                    local n = chn[g][t + 1]
                    push!(plan, (dests[g], opts[g][n]))
                    t -= n
                end
                res = (fm[1], plan)
            end
        end
        dockCache[key] = res
        return res
    end
    shipsAt(dk, ff) = Int[kk for kk in 1:nK if dk[kk] == ff]
    function total_cost(dk::Vector{Int})
        local z = 0.0
        for k in 1:nK; z += cDelta[k, dk[k]]; end
        for f in 1:nF
            local r = dock_eval(f, shipsAt(dk, f))
            z += r[1]
            z == Inf && return Inf
        end
        return z
    end
    function assemble(dk::Vector{Int})
        local tl = Tuple{Int,Int,Vector{Int}}[]
        for f in 1:nF
            local r = dock_eval(f, shipsAt(dk, f))
            r[2] === nothing && return nothing
            local free = copy(dockTrucks[f])
            for (d, P) in r[2]
                for S in P
                    isempty(free) && return nothing
                    local bi = 1
                    local bcst = Inf
                    for q in 1:length(free)
                        local cst = trk_cost(free[q], d, S)
                        if cst < bcst - 1e-12; bcst = cst; bi = q; end
                    end
                    push!(tl, (free[bi], d, S))
                    deleteat!(free, bi)
                end
            end
        end
        return tl
    end
    function tight_e(key, se::String, e0::Float64, vals)
        local terms = get(c7t, key, nothing)
        terms === nothing && return e0
        get(c7s, key, :leq) == :leq || return e0
        local rhs = c7d[key][4]
        local lhsf = function (ev::Float64)
            local acc = 0.0
            for (s, c) in terms
                acc += c * (s == se ? ev : Float64(get(vals, s, 0.0)))
            end
            return acc
        end
        lhsf(0.0) <= rhs && return 0.0
        local e = max(0.0, e0)
        local it = 0
        while lhsf(e) > rhs && it < 200
            e = nextfloat(e); it += 1
        end
        lhsf(e) > rhs && return e0
        it = 0
        while e > 0.0 && it < 200
            local pe = prevfloat(e)
            pe < 0.0 && break
            lhsf(pe) <= rhs || break
            e = pe; it += 1
        end
        return e
    end
    function build_vals(dk::Vector{Int}, tlist)
        local vals = Dict{String,Float64}()
        for s0 in vnames; vals[String(s0)] = 0.0; end
        for k in 1:nK
            local sd = get(deltaN, (k, dk[k]), "")
            sd == "" || (vals[sd] = 1.0)
        end
        local mval = zeros(nW)
        local vv = zeros(nW, nD)
        for (w, d, S) in tlist
            isempty(S) && continue
            vv[w, d] = 1.0
            haskey(vN, (w, d)) && (vals[vN[(w, d)]] = 1.0)
            for i in S
                haskey(pN, (i, w)) && (vals[pN[(i, w)]] = 1.0)
                mval[w] = max(mval[w], ready[i, w])
            end
            local res = pack(S)
            res === nothing && continue
            local pb = res[1]
            local pp = res[2]
            for t in 1:length(pb)
                local i = pb[t]
                for a in 1:3
                    local sx = get(xN, (i, a), "")
                    sx == "" && continue
                    vals[sx] = clamp(pp[t][a], 0.0, max(0.0, capb[i, a]))
                end
            end
            for t1 in 1:length(pb), t2 in (t1 + 1):length(pb)
                local i1 = pb[t1]; local i2 = pb[t2]
                local ia = min(i1, i2); local ja = max(i1, i2)
                local pI = i1 < i2 ? pp[t1] : pp[t2]
                local pJ = i1 < i2 ? pp[t2] : pp[t1]
                for a in 1:3
                    if pI[a] + ell[ia, a] <= pJ[a] + 1e-7
                        local sr1 = get(rbN, (ia, ja, a), "")
                        sr1 == "" || (vals[sr1] = 1.0)
                        break
                    elseif pJ[a] + ell[ja, a] <= pI[a] + 1e-7
                        local sr2 = get(raN, (ia, ja, a), "")
                        sr2 == "" || (vals[sr2] = 1.0)
                        break
                    end
                end
            end
        end
        for (w, sm) in mN
            (1 <= w <= nW) && (vals[sm] = max(0.0, mval[w]))
        end
        for ((w, d), se) in eN
            local t = get(c7d, (w, d), nothing)
            (t === nothing || t[3] >= -1e-12) && continue
            local vvd = (1 <= w <= nW && 1 <= d <= nD) ? vv[w, d] : 0.0
            local mw0 = (1 <= w <= nW) ? mval[w] : 0.0
            local e0 = max(0.0, (t[1] * mw0 + t[2] * vvd - t[4]) / (-t[3]))
            vals[se] = max(0.0, tight_e((w, d), se, e0, vals))
        end
        return vals
    end
    function objval(vals)
        local z = objconst
        for (s, c) in objc; z += c * Float64(get(vals, s, 0.0)); end
        return z
    end
    pairPrice = Dict{Tuple{Int,Int},Float64}()
    ptw = Dict{NTuple{3,Int},Float64}()
    truckPrice = zeros(nW)
    duals = get(raw_data, "dual_variables", nothing)
    rdata = lr.relaxed_data
    if duals isa AbstractVector
        for idx in 1:min(length(rdata), length(duals))
            dv0 = duals[idx]
            dv = dv0 isa Number ? abs(Float64(dv0)) : 0.0
            parts = split(string(rdata[idx].name), '_')
            ids = Int[]
            for t in parts[2:end]
                vv = tryparse(Int, t)
                vv === nothing || push!(ids, vv)
            end
            if parts[1] == "c10" && length(ids) == 3
                key = (min(ids[1], ids[2]), max(ids[1], ids[2]))
                pairPrice[key] = get(pairPrice, key, 0.0) + dv
                ptw[(key[1], key[2], ids[3])] = dv
            elseif parts[1] == "c5" && length(ids) == 1 && 1 <= ids[1] <= nW
                truckPrice[ids[1]] = dv
            end
        end
    end
    aggv = nothing
    apd = get(raw_data, "aggregate_primal", nothing)
    if apd isa AbstractDict
        aggv = get(apd, "variables", nothing)
    end
    rawv = get(raw_data, "variables", nothing)
    function aval(s::String)
        if aggv isa AbstractDict && haskey(aggv, s)
            local x1 = aggv[s]
            x1 isa Number && return Float64(x1)
        end
        if rawv isa AbstractDict && haskey(rawv, s)
            local x2 = rawv[s]
            x2 isa Number && return Float64(x2)
        end
        return 0.0
    end
    meanCv = 0.0
    ncv = 0
    for ww in 1:nW, dd in 1:nD
        if cvw[ww, dd] > 0; meanCv += cvw[ww, dd]; ncv += 1; end
    end
    meanCv = ncv > 0 ? meanCv / ncv : 0.0
    score = fill(Inf, nK, nF)
    for kk in 1:nK, ff in 1:nF
        bsk = boxesOf[kk]
        agk = aval(get(deltaN, (kk, ff), ""))
        if isempty(bsk)
            score[kk, ff] = cDelta[kk, ff] - 1e-3 * agk
            continue
        end
        isempty(dockTrucks[ff]) && continue
        w0 = rep[ff]
        sc = cDelta[kk, ff]
        mt = sum(truckPrice[w] for w in dockTrucks[ff]) / length(dockTrucks[ff])
        for dd in unique([boxDest[i] for i in bsk])
            bsd = [i for i in bsk if boxDest[i] == dd]
            vd = sum(vol[bsd])
            mx = maximum(ready[i, w0] for i in bsd)
            sc += cvw[w0, dd] * min(1.0, vd / (0.6 * truckVol)) + 0.5 * cew[w0, dd] * latecost(w0, dd, mx) + mt
        end
        confl = 0.0
        for a1 in 1:length(bsk), a2 in (a1 + 1):length(bsk)
            ia = min(bsk[a1], bsk[a2]); ja = max(bsk[a1], bsk[a2])
            boxDest[ia] == boxDest[ja] || continue
            for w in dockTrucks[ff]
                confl += get(ptw, (ia, ja, w), 0.0)
            end
        end
        sc += confl / length(dockTrucks[ff])
        spread = maximum(cDelta[kk, :]) - minimum(cDelta[kk, :]) + meanCv
        sc -= spread * agk
        score[kk, ff] = sc
    end
    dockOf = zeros(Int, nK)
    loadf = zeros(nF)
    capf = [0.7 * truckVol * length(dockTrucks[ff]) for ff in 1:nF]
    shipOrder = sort(collect(1:nK), by = kk -> (-shipVol[kk], kk))
    for kk in shipOrder
        bestf = 0
        bests = Inf
        for ff in 1:nF
            (isempty(dockTrucks[ff]) && !isempty(boxesOf[kk])) && continue
            loadf[ff] + shipVol[kk] <= capf[ff] + 1e-9 || continue
            if score[kk, ff] < bests; bests = score[kk, ff]; bestf = ff; end
        end
        if bestf == 0
            bestr = Inf
            for ff in 1:nF
                capf[ff] > 0 || continue
                r = (loadf[ff] + shipVol[kk]) / capf[ff]
                if r < bestr; bestr = r; bestf = ff; end
            end
            bestf == 0 && (bestf = 1)
        end
        dockOf[kk] = bestf
        loadf[bestf] += shipVol[kk]
    end
    function rec_pack_dock(f::Int, ships::Vector{Int})
        local out = Tuple{Int,Int,Vector{Int}}[]
        if isempty(dockTrucks[f])
            for k in ships
                isempty(boxesOf[k]) || return (nothing, k)
            end
            return (out, 0)
        end
        local free = copy(dockTrucks[f])
        local w0 = rep[f]
        local bydest = Dict{Int,Vector{Int}}()
        for k in ships, i in boxesOf[k]
            push!(get!(bydest, boxDest[i], Int[]), i)
        end
        local dests = sort(collect(keys(bydest)), by = d -> (-sum(vol[bydest[d]]), d))
        for d in dests
            local bs = sort(bydest[d], by = i -> (-ready[i, w0], -vol[i], i))
            local gtr = Vector{Vector{Int}}()
            local gw = Int[]
            for i in bs
                local cf = [isempty(S) ? 0.0 : sum(get(pairPrice, (min(i, j), max(i, j)), 0.0) for j in S) for S in gtr]
                local ord = sort(collect(1:length(gtr)), by = t -> (cf[t], t))
                ff_insert!(gtr, i, ord) && continue
                if isempty(free) || pack([i]) === nothing
                    return (nothing, boxShip[i])
                end
                local bq = 1
                local bv = Inf
                for q in 1:length(free)
                    local v0 = cvw[free[q], d] + 1e-3 * truckPrice[free[q]]
                    if v0 < bv - 1e-12; bv = v0; bq = q; end
                end
                push!(gtr, [i]); push!(gw, free[bq]); deleteat!(free, bq)
            end
            for t in 1:length(gtr); push!(out, (gw[t], d, gtr[t])); end
        end
        return (out, 0)
    end
    plans = Vector{Any}(nothing, nF)
    cascadeIt = 0
    recOK = false
    while cascadeIt < 4 * nK * nF + 10 && time() < tlimit
        cascadeIt += 1
        failf = 0
        failk = 0
        for ff in 1:nF
            plans[ff] === nothing || continue
            r = rec_pack_dock(ff, shipsAt(dockOf, ff))
            if r[1] === nothing; failf = ff; failk = r[2]; break; end
            plans[ff] = r[1]
        end
        if failf == 0; recOK = true; break; end
        moved = false
        cands = vcat([failk], sort([kk for kk in shipsAt(dockOf, failf) if kk != failk], by = kk -> (shipVol[kk], kk)))
        for kk in cands
            (1 <= kk <= nK) || continue
            alts = sort([g for g in 1:nF if g != failf], by = g -> (score[kk, g], g))
            for g in alts
                r = rec_pack_dock(g, vcat(shipsAt(dockOf, g), [kk]))
                if r[1] !== nothing
                    dockOf[kk] = g; plans[g] = r[1]; plans[failf] = nothing; moved = true
                    break
                end
            end
            moved && break
        end
        moved || break
    end
    tl = nothing
    if recOK
        tl = Tuple{Int,Int,Vector{Int}}[]
        for ff in 1:nF
            plans[ff] === nothing || append!(tl, plans[ff])
        end
    else
        tl = assemble(dockOf)
        if tl === nothing
            dk3 = zeros(Int, nK)
            for kk in shipOrder
                bf = 0
                bv = Inf
                for ff in 1:nF
                    dk3[kk] = ff
                    r1 = dock_eval(ff, shipsAt(dk3, ff))[1]
                    dk3[kk] = 0
                    r0 = dock_eval(ff, shipsAt(dk3, ff))[1]
                    (r1 < Inf && r0 < Inf) || continue
                    vdel = cDelta[kk, ff] + r1 - r0
                    if vdel < bv; bv = vdel; bf = ff; end
                end
                dk3[kk] = bf == 0 ? dockOf[kk] : bf
            end
            tl2 = assemble(dk3)
            if tl2 !== nothing
                dockOf = dk3
                tl = tl2
            end
        end
    end
    if tl === nothing
        tl = Tuple{Int,Int,Vector{Int}}[]
    end
    vals = build_vals(dockOf, tl)
    zrec = objval(vals)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("objective" => zrec, "n_trucks" => length(tl), "cascade_iters" => cascadeIt, "greedy_ok" => recOK))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    tlimit = t0 + 0.75 * budget
    orig = lr.original
    model = orig.model
    vnames = orig.variable_names
    function intsof(s)
        local out = Int[]
        local cur = 0
        local indig = false
        for ch in s
            if '0' <= ch <= '9'
                cur = cur * 10 + (ch - '0')
                indig = true
            elseif indig
                push!(out, cur)
                cur = 0
                indig = false
            end
        end
        indig && push!(out, cur)
        return out
    end
    function prefof(s)
        local q = findfirst('[', s)
        return q === nothing ? String(s) : String(s[1:q-1])
    end
    nK = 0; nF = 0; nB = 0; nW = 0; nD = 0
    deltaN = Dict{Tuple{Int,Int},String}()
    pN = Dict{Tuple{Int,Int},String}()
    vN = Dict{Tuple{Int,Int},String}()
    eN = Dict{Tuple{Int,Int},String}()
    mN = Dict{Int,String}()
    xN = Dict{Tuple{Int,Int},String}()
    rbN = Dict{NTuple{3,Int},String}()
    raN = Dict{NTuple{3,Int},String}()
    for s0 in vnames
        s = String(s0)
        pf = prefof(s)
        id = intsof(s)
        if pf == "Delta" && length(id) == 2
            deltaN[(id[1], id[2])] = s; nK = max(nK, id[1]); nF = max(nF, id[2])
        elseif pf == "p" && length(id) == 2
            pN[(id[1], id[2])] = s; nB = max(nB, id[1]); nW = max(nW, id[2])
        elseif pf == "v" && length(id) == 2
            vN[(id[1], id[2])] = s; nW = max(nW, id[1]); nD = max(nD, id[2])
        elseif pf == "e" && length(id) == 2
            eN[(id[1], id[2])] = s; nW = max(nW, id[1]); nD = max(nD, id[2])
        elseif pf == "m" && length(id) == 1
            mN[id[1]] = s; nW = max(nW, id[1])
        elseif pf == "x" && length(id) == 2
            xN[(id[1], id[2])] = s; nB = max(nB, id[1])
        elseif pf == "r_before" && length(id) == 3
            rbN[(id[1], id[2], id[3])] = s
        elseif pf == "r_after" && length(id) == 3
            raN[(id[1], id[2], id[3])] = s
        end
    end
    objf = objective_function(model)
    objc = Dict{String,Float64}()
    objconst = 0.0
    try
        objconst = Float64(objf.constant)
    catch
        objconst = 0.0
    end
    for (var, c) in objf.terms
        s = name(var)
        objc[s] = get(objc, s, 0.0) + Float64(c)
    end
    cDelta = zeros(nK, nF); cvw = zeros(nW, nD); cew = zeros(nW, nD)
    for ((k, f), s) in deltaN; cDelta[k, f] = get(objc, s, 0.0); end
    for ((w, d), s) in vN; cvw[w, d] = get(objc, s, 0.0); end
    for ((w, d), s) in eN; cew[w, d] = get(objc, s, 0.0); end
    rhsByName = Dict{String,Float64}()
    senseByName = Dict{String,Symbol}()
    for c in orig.constraint_data
        rhsByName[string(c.name)] = Float64(c.rhs)
        senseByName[string(c.name)] = Symbol(c.sense)
    end
    boxShip = zeros(Int, nB); boxDest = zeros(Int, nB); truckDock = zeros(Int, nW)
    ready = zeros(nB, nW)
    c7d = Dict{Tuple{Int,Int},NTuple{4,Float64}}()
    c7t = Dict{Tuple{Int,Int},Vector{Tuple{String,Float64}}}()
    c7s = Dict{Tuple{Int,Int},Symbol}()
    Lv = zeros(3); ell = fill(NaN, nB, 3); capb = fill(Inf, nB, 3)
    for (Fty, Sty) in list_of_constraint_types(model)
        Fty == VariableRef && continue
        for cref in all_constraints(model, Fty, Sty)
            cn = name(cref)
            us = findfirst('_', cn)
            us === nothing && continue
            g = cn[1:us-1]
            (g == "c3" || g == "c4" || g == "c6" || g == "c7" || g == "c8" || g == "c9" || g == "c11") || continue
            id = Int[]; okid = true
            for t in split(cn[us+1:end], '_')
                vv = tryparse(Int, t)
                if vv === nothing; okid = false; break; end
                push!(id, vv)
            end
            okid || continue
            haskey(rhsByName, cn) || continue
            rhs = rhsByName[cn]
            trm = nothing
            try
                trm = constraint_object(cref).func.terms
            catch
                trm = nothing
            end
            trm === nothing && continue
            if g == "c3" && length(id) == 3
                f = id[1]; k = id[2]; i = id[3]
                (1 <= i <= nB) && (boxShip[i] = k)
                for (var, c) in trm
                    s = name(var)
                    if prefof(s) == "p"
                        ii = intsof(s)
                        if length(ii) == 2 && 1 <= ii[2] <= nW; truckDock[ii[2]] = f; end
                    end
                end
            elseif g == "c4" && length(id) == 3
                (1 <= id[2] <= nB) && (boxDest[id[2]] = id[1])
            elseif g == "c6"
                cm = 0.0; cp = 0.0; ib = 0; wb = 0
                for (var, c) in trm
                    s = name(var); pf = prefof(s)
                    if pf == "m"
                        cm += c
                    elseif pf == "p"
                        cp += c; ii = intsof(s)
                        if length(ii) == 2; ib = ii[1]; wb = ii[2]; end
                    end
                end
                if cm > 1e-12 && 1 <= ib <= nB && 1 <= wb <= nW
                    ready[ib, wb] = max(ready[ib, wb], (rhs - cp) / cm)
                end
            elseif g == "c7"
                cm = 0.0; cvv = 0.0; ce = 0.0; key = (0, 0)
                tl7 = Tuple{String,Float64}[]
                for (var, c) in trm
                    s = name(var); pf = prefof(s)
                    push!(tl7, (String(s), Float64(c)))
                    if pf == "m"
                        cm += c
                    elseif pf == "v"
                        cvv += c
                    elseif pf == "e"
                        ce += c; ii = intsof(s)
                        length(ii) == 2 && (key = (ii[1], ii[2]))
                    end
                end
                if key[1] > 0
                    c7d[key] = (cm, cvv, ce, rhs)
                    c7t[key] = tl7
                    c7s[key] = get(senseByName, cn, :leq)
                end
            elseif (g == "c8" || g == "c9") && length(id) == 3
                i = id[1]; j = id[2]; a = id[3]
                (1 <= a <= 3) || continue
                Lc = 0.0
                for (var, c) in trm
                    pf = prefof(name(var))
                    if pf == "r_before" || pf == "r_after"; Lc += c; end
                end
                Lc > 0 || continue
                Lv[a] = max(Lv[a], Lc)
                b = g == "c8" ? i : j
                (1 <= b <= nB) && (ell[b, a] = Lc - rhs)
            elseif g == "c11" && length(id) == 2
                i = id[1]; a = id[2]
                cx = 0.0
                for (var, c) in trm; cx += c; end
                if cx > 1e-12 && 1 <= i <= nB && 1 <= a <= 3
                    capb[i, a] = min(capb[i, a], rhs / cx)
                end
            end
        end
    end
    for i in 1:nB, a in 1:3
        if isnan(ell[i, a])
            ell[i, a] = (Lv[a] > 0 && isfinite(capb[i, a])) ? max(0.0, Lv[a] - capb[i, a]) : 0.0
        end
    end
    for a in 1:3
        if Lv[a] <= 0
            mx = 0.0
            for i in 1:nB
                isfinite(capb[i, a]) && (mx = max(mx, capb[i, a] + ell[i, a]))
            end
            Lv[a] = mx > 0 ? mx : 1.0
        end
    end
    for i in 1:nB, a in 1:3
        isfinite(capb[i, a]) || (capb[i, a] = Lv[a] - ell[i, a])
    end
    vol = [ell[i, 1] * ell[i, 2] * ell[i, 3] for i in 1:nB]
    truckVol = Lv[1] * Lv[2] * Lv[3]
    dockTrucks = [Int[w for w in 1:nW if truckDock[w] == f] for f in 1:nF]
    rep = [isempty(dockTrucks[f]) ? 0 : dockTrucks[f][1] for f in 1:nF]
    boxesOf = [Int[i for i in 1:nB if boxShip[i] == k] for k in 1:nK]
    function latecost(w::Int, d::Int, m::Float64)
        local t = get(c7d, (w, d), nothing)
        t === nothing && return 0.0
        t[3] >= -1e-12 && return 0.0
        return max(0.0, (t[1] * m + t[2] - t[4]) / (-t[3]))
    end
    function trk_cost(w::Int, d::Int, S::Vector{Int})
        local mm = 0.0
        for i in S; mm = max(mm, ready[i, w]); end
        return cvw[w, d] + cew[w, d] * latecost(w, d, mm)
    end
    function addpt!(pts::Vector{Vector{Float64}}, np::Vector{Float64})
        for q in pts
            if abs(q[1] - np[1]) < 1e-9 && abs(q[2] - np[2]) < 1e-9 && abs(q[3] - np[3]) < 1e-9
                return nothing
            end
        end
        push!(pts, np)
        return nothing
    end
    function ep_pack(order::Vector{Int}, ax::Vector{Int})
        local pb = Int[]
        local pp = Vector{Vector{Float64}}()
        local pts = Vector{Vector{Float64}}()
        push!(pts, [0.0, 0.0, 0.0])
        for i in order
            sort!(pts, by = q -> (q[ax[1]], q[ax[2]], q[ax[3]]))
            local ch = 0
            for qi in 1:length(pts)
                local q = pts[qi]
                local fits = true
                for a in 1:3
                    if q[a] > capb[i, a] + 1e-9; fits = false; break; end
                end
                fits || continue
                for t in 1:length(pb)
                    local j = pb[t]; local pj = pp[t]
                    if q[1] < pj[1] + ell[j, 1] - 1e-9 && pj[1] < q[1] + ell[i, 1] - 1e-9 && q[2] < pj[2] + ell[j, 2] - 1e-9 && pj[2] < q[2] + ell[i, 2] - 1e-9 && q[3] < pj[3] + ell[j, 3] - 1e-9 && pj[3] < q[3] + ell[i, 3] - 1e-9
                        fits = false; break
                    end
                end
                if fits; ch = qi; break; end
            end
            ch == 0 && return nothing
            local q0 = pts[ch]
            deleteat!(pts, ch)
            push!(pb, i); push!(pp, q0)
            for a in 1:3
                local np = copy(q0); np[a] += ell[i, a]
                np[a] > Lv[a] - 1e-9 && continue
                addpt!(pts, np)
                for b in 1:3
                    b == a && continue
                    local best = 0.0
                    for t in 1:length(pb)
                        local j = pb[t]; local pj = pp[t]
                        local top = pj[b] + ell[j, b]
                        top <= np[b] + 1e-9 || continue
                        local okc = true
                        for c in 1:3
                            c == b && continue
                            if !(pj[c] <= np[c] + 1e-9 && np[c] < pj[c] + ell[j, c] - 1e-9); okc = false; break; end
                        end
                        okc && (best = max(best, top))
                    end
                    if best < np[b] - 1e-9
                        local pr = copy(np); pr[b] = best; addpt!(pts, pr)
                    end
                end
            end
        end
        return (pb, pp)
    end
    packCache = Dict{Vector{Int},Any}()
    axperms = [[3, 2, 1], [1, 2, 3], [2, 1, 3], [3, 1, 2], [1, 3, 2], [2, 3, 1]]
    function pack(bs::Vector{Int})
        local key = sort(bs)
        if haskey(packCache, key); return packCache[key]; end
        local res = nothing
        if isempty(key)
            res = (Int[], Vector{Vector{Float64}}())
        else
            local tv = 0.0
            for i in key; tv += vol[i]; end
            if tv <= truckVol * (1 + 1e-9)
                local orders = Vector{Vector{Int}}()
                push!(orders, sort(key, by = i -> (-vol[i], i)))
                for a in 1:3
                    push!(orders, sort(key, by = i -> (-ell[i, a], -vol[i], i)))
                end
                push!(orders, sort(key, by = i -> (-(ell[i, 1] * ell[i, 2] + ell[i, 1] * ell[i, 3] + ell[i, 2] * ell[i, 3]), i)))
                for o in orders
                    for ax in axperms
                        local rr = ep_pack(o, ax)
                        if rr !== nothing; res = rr; break; end
                    end
                    res === nothing || break
                end
            end
        end
        packCache[key] = res
        return res
    end
    function ff_insert!(trucks::Vector{Vector{Int}}, i::Int, ord)
        for t in ord
            local cand = vcat(trucks[t], i)
            if pack(cand) !== nothing
                trucks[t] = cand
                return true
            end
        end
        return false
    end
    function ff_partition(seq::Vector{Int}, nmax::Int)
        local trucks = Vector{Vector{Int}}()
        for i in seq
            if !ff_insert!(trucks, i, 1:length(trucks))
                (length(trucks) >= nmax || pack([i]) === nothing) && return nothing
                push!(trucks, [i])
            end
        end
        return trucks
    end
    function compact(w::Int, P::Vector{Vector{Int}})
        local tr = [copy(t) for t in P]
        local changed = true
        while changed && length(tr) > 1 && time() < tlimit
            changed = false
            local ord = sortperm([sum(vol[i] for i in t) for t in tr])
            for t in ord
                local others = [copy(tr[s]) for s in 1:length(tr) if s != t]
                local mr = [maximum(ready[i, w] for i in S) for S in others]
                local oo = sortperm(mr, rev = true)
                local ok = true
                for i in sort(tr[t], by = i -> (-ready[i, w], -vol[i], i))
                    if !ff_insert!(others, i, oo); ok = false; break; end
                end
                if ok; tr = others; changed = true; break; end
            end
        end
        return tr
    end
    function part_cost(w::Int, d::Int, P::Vector{Vector{Int}})
        local c = 0.0
        for S in P; c += trk_cost(w, d, S); end
        return c
    end
    function chunk_partition(seq::Vector{Int}, n::Int)
        local tv = 0.0
        for i in seq; tv += vol[i]; end
        local target = tv / n
        local chunks = [Int[] for _ in 1:n]
        local c = 1
        local cvol = 0.0
        for i in seq
            if c < n && !isempty(chunks[c]) && cvol + vol[i] > target * (1 + 1e-9)
                c += 1; cvol = 0.0
            end
            push!(chunks[c], i); cvol += vol[i]
        end
        local overflow = Int[]
        for cc in 1:n
            while !isempty(chunks[cc]) && pack(chunks[cc]) === nothing
                push!(overflow, pop!(chunks[cc]))
            end
        end
        for i in overflow
            ff_insert!(chunks, i, 1:n) || return nothing
        end
        return [ch for ch in chunks if !isempty(ch)]
    end
    goCache = Dict{Any,Any}()
    function group_opts(f::Int, d::Int, bs::Vector{Int}, navail::Int)
        local key = (f, d, navail, sort(bs))
        haskey(goCache, key) && return goCache[key]
        local w = rep[f]
        local bestc = fill(Inf, navail)
        local best = Vector{Any}(nothing, navail)
        local consider = function (P)
            P === nothing && return nothing
            local n = length(P)
            (n == 0 || n > navail) && return nothing
            local c = part_cost(w, d, P)
            if c < bestc[n] - 1e-12; bestc[n] = c; best[n] = P; end
            return nothing
        end
        local seqR = sort(bs, by = i -> (-ready[i, w], -vol[i], i))
        local seqV = sort(bs, by = i -> (-vol[i], -ready[i, w], i))
        for seq in (seqR, seqV)
            local P = ff_partition(seq, navail)
            consider(P)
            P === nothing || consider(compact(w, P))
        end
        local nmin = 0
        for n in 1:navail
            if bestc[n] < Inf; nmin = n; break; end
        end
        local tv = 0.0
        for i in bs; tv += vol[i]; end
        local lb = max(1, ceil(Int, tv / truckVol - 1e-9))
        local hi = nmin > 0 ? min(navail, nmin + 2) : navail
        for n in lb:hi
            (time() > tlimit && nmin > 0) && break
            local P = chunk_partition(seqR, n)
            consider(P)
            P === nothing || consider(compact(w, P))
        end
        for n in 2:navail
            if bestc[n - 1] < bestc[n]; bestc[n] = bestc[n - 1]; best[n] = best[n - 1]; end
        end
        local res = (bestc, best)
        goCache[key] = res
        return res
    end
    dockCache = Dict{Any,Any}()
    function dock_eval(f::Int, ships::Vector{Int})
        local key = (f, sort(ships))
        haskey(dockCache, key) && return dockCache[key]
        local nWf = length(dockTrucks[f])
        local bydest = Dict{Int,Vector{Int}}()
        for k in ships, i in boxesOf[k]
            push!(get!(bydest, boxDest[i], Int[]), i)
        end
        local dests = sort(collect(keys(bydest)))
        local G = length(dests)
        local res = (Inf, nothing)
        if G == 0
            res = (0.0, Any[])
        elseif nWf >= G
            local dps = [fill(Inf, nWf + 1) for _ in 0:G]
            dps[1][1] = 0.0
            local chn = [zeros(Int, nWf + 1) for _ in 1:G]
            local opts = Any[]
            for g in 1:G
                local gopt = group_opts(f, dests[g], bydest[dests[g]], nWf)
                local bc = gopt[1]
                push!(opts, gopt[2])
                for t in 0:nWf
                    dps[g][t + 1] == Inf && continue
                    for n in 1:(nWf - t)
                        bc[n] == Inf && continue
                        local val = dps[g][t + 1] + bc[n]
                        if val < dps[g + 1][t + n + 1] - 1e-12
                            dps[g + 1][t + n + 1] = val
                            chn[g][t + n + 1] = n
                        end
                    end
                end
            end
            local fm = findmin(dps[G + 1])
            if fm[1] < Inf
                local plan = Any[]
                local t = fm[2] - 1
                for g in G:-1:1
                    local n = chn[g][t + 1]
                    push!(plan, (dests[g], opts[g][n]))
                    t -= n
                end
                res = (fm[1], plan)
            end
        end
        dockCache[key] = res
        return res
    end
    shipsAt(dk, ff) = Int[kk for kk in 1:nK if dk[kk] == ff]
    function total_cost(dk::Vector{Int})
        local z = 0.0
        for k in 1:nK; z += cDelta[k, dk[k]]; end
        for f in 1:nF
            local r = dock_eval(f, shipsAt(dk, f))
            z += r[1]
            z == Inf && return Inf
        end
        return z
    end
    function assemble(dk::Vector{Int})
        local tl = Tuple{Int,Int,Vector{Int}}[]
        for f in 1:nF
            local r = dock_eval(f, shipsAt(dk, f))
            r[2] === nothing && return nothing
            local free = copy(dockTrucks[f])
            for (d, P) in r[2]
                for S in P
                    isempty(free) && return nothing
                    local bi = 1
                    local bcst = Inf
                    for q in 1:length(free)
                        local cst = trk_cost(free[q], d, S)
                        if cst < bcst - 1e-12; bcst = cst; bi = q; end
                    end
                    push!(tl, (free[bi], d, S))
                    deleteat!(free, bi)
                end
            end
        end
        return tl
    end
    function tight_e(key, se::String, e0::Float64, vals)
        local terms = get(c7t, key, nothing)
        terms === nothing && return e0
        get(c7s, key, :leq) == :leq || return e0
        local rhs = c7d[key][4]
        local lhsf = function (ev::Float64)
            local acc = 0.0
            for (s, c) in terms
                acc += c * (s == se ? ev : Float64(get(vals, s, 0.0)))
            end
            return acc
        end
        lhsf(0.0) <= rhs && return 0.0
        local e = max(0.0, e0)
        local it = 0
        while lhsf(e) > rhs && it < 200
            e = nextfloat(e); it += 1
        end
        lhsf(e) > rhs && return e0
        it = 0
        while e > 0.0 && it < 200
            local pe = prevfloat(e)
            pe < 0.0 && break
            lhsf(pe) <= rhs || break
            e = pe; it += 1
        end
        return e
    end
    function build_vals(dk::Vector{Int}, tlist)
        local vals = Dict{String,Float64}()
        for s0 in vnames; vals[String(s0)] = 0.0; end
        for k in 1:nK
            local sd = get(deltaN, (k, dk[k]), "")
            sd == "" || (vals[sd] = 1.0)
        end
        local mval = zeros(nW)
        local vv = zeros(nW, nD)
        for (w, d, S) in tlist
            isempty(S) && continue
            vv[w, d] = 1.0
            haskey(vN, (w, d)) && (vals[vN[(w, d)]] = 1.0)
            for i in S
                haskey(pN, (i, w)) && (vals[pN[(i, w)]] = 1.0)
                mval[w] = max(mval[w], ready[i, w])
            end
            local res = pack(S)
            res === nothing && return nothing
            local pb = res[1]
            local pp = res[2]
            for t in 1:length(pb)
                local i = pb[t]
                for a in 1:3
                    local sx = get(xN, (i, a), "")
                    sx == "" && continue
                    vals[sx] = clamp(pp[t][a], 0.0, max(0.0, capb[i, a]))
                end
            end
            for t1 in 1:length(pb), t2 in (t1 + 1):length(pb)
                local i1 = pb[t1]; local i2 = pb[t2]
                local ia = min(i1, i2); local ja = max(i1, i2)
                local pI = i1 < i2 ? pp[t1] : pp[t2]
                local pJ = i1 < i2 ? pp[t2] : pp[t1]
                for a in 1:3
                    if pI[a] + ell[ia, a] <= pJ[a] + 1e-7
                        local sr1 = get(rbN, (ia, ja, a), "")
                        sr1 == "" || (vals[sr1] = 1.0)
                        break
                    elseif pJ[a] + ell[ja, a] <= pI[a] + 1e-7
                        local sr2 = get(raN, (ia, ja, a), "")
                        sr2 == "" || (vals[sr2] = 1.0)
                        break
                    end
                end
            end
        end
        for (w, sm) in mN
            (1 <= w <= nW) && (vals[sm] = max(0.0, mval[w]))
        end
        for ((w, d), se) in eN
            local t = get(c7d, (w, d), nothing)
            (t === nothing || t[3] >= -1e-12) && continue
            local vvd = (1 <= w <= nW && 1 <= d <= nD) ? vv[w, d] : 0.0
            local mw0 = (1 <= w <= nW) ? mval[w] : 0.0
            local e0 = max(0.0, (t[1] * mw0 + t[2] * vvd - t[4]) / (-t[3]))
            vals[se] = max(0.0, tight_e((w, d), se, e0, vals))
        end
        return vals
    end
    function objval(vals)
        local z = objconst
        for (s, c) in objc; z += c * Float64(get(vals, s, 0.0)); end
        return z
    end
    fsol = feasible_solution
    z0 = objval(fsol)
    curDk = zeros(Int, nK)
    for kk in 1:nK
        bf = 1
        bv = -Inf
        for ff in 1:nF
            vx = Float64(get(fsol, get(deltaN, (kk, ff), ""), 0.0))
            if vx > bv + 1e-9; bv = vx; bf = ff; end
        end
        curDk[kk] = bf
    end
    curC = total_cost(curDk)
    ncomb = 1.0
    for kk in 1:nK; ncomb *= max(nF, 1); end
    enumDone = false
    if nF >= 1 && nK >= 1 && ncomb <= 20000.0
        dkE = ones(Int, nK)
        while time() < tlimit
            ccE = total_cost(dkE)
            if ccE < curC - 1e-9; curC = ccE; curDk = copy(dkE); end
            pos = 1
            while pos <= nK
                dkE[pos] += 1
                if dkE[pos] > nF
                    dkE[pos] = 1; pos += 1
                else
                    break
                end
            end
            if pos > nK; enumDone = true; break; end
        end
    end
    passes = 0
    improved = !enumDone
    while improved && time() < tlimit
        improved = false
        passes += 1
        for kk in 1:nK, ff in 1:nF
            time() > tlimit && break
            ff == curDk[kk] && continue
            cand = copy(curDk)
            cand[kk] = ff
            cc = total_cost(cand)
            if cc < curC - 1e-9; curDk = cand; curC = cc; improved = true; end
        end
        if !improved
            for k1 in 1:nK, k2 in (k1 + 1):nK
                time() > tlimit && break
                curDk[k1] == curDk[k2] && continue
                cand = copy(curDk)
                cand[k1] = curDk[k2]
                cand[k2] = curDk[k1]
                cc = total_cost(cand)
                if cc < curC - 1e-9; curDk = cand; curC = cc; improved = true; end
            end
        end
    end
    bestVals = nothing
    bestZ = z0
    if curC < Inf
        tlI = assemble(curDk)
        if tlI !== nothing
            valsI = build_vals(curDk, tlI)
            if valsI !== nothing
                zz = objval(valsI)
                if zz <= bestZ
                    bestVals = valsI
                    bestZ = zz
                end
            end
        end
    end
    if bestVals === nothing
        outv = Dict{String,Float64}()
        for (kx, vx) in fsol; outv[string(kx)] = Float64(vx); end
        return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("improved" => false, "passes" => passes, "enum_done" => enumDone))
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => bestVals, "diagnostics" => Dict{String,Any}("improved" => bestZ < z0, "passes" => passes, "enum_done" => enumDone, "objective" => bestZ, "start_objective" => z0))
end