function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    model = lr.original.model
    vnames = String[string(v) for v in lr.original.variable_names]
    pos = Dict{String,Int}()
    for (i, nm) in enumerate(vnames)
        pos[nm] = i
    end
    of = objective_function(model)
    objc = Dict{String,Float64}()
    for (v, cf) in of.terms
        vn = name(v)
        objc[vn] = get(objc, vn, 0.0) + cf
    end
    ocst = Float64(of.constant)
    prefixes = (("vio_fair_shift_", :vfs, "nns"), ("vio_fair_", :vf, "nn"), ("vio_gender_", :vg, "rs"), ("vio_skill_", :vs, "ps"), ("vio_load_", :vl, "ns"), ("age_group_max_", :amax, "rs"), ("age_group_min_", :amin, "rs"), ("f_in_room_", :fr, "rs"), ("m_in_room_", :mr, "rs"), ("in_room_", :ir, "nrs"), ("both_rooms_", :br, "nrrs"), ("ever_assigned_", :ev, "pn"), ("trans_", :tr, "ps"), ("dist_", :di, "ns"), ("x_", :x, "pns"), ("y_", :y, "prs"))
    kind = Dict{String,Tuple{Symbol,Vector{Int}}}()
    dm = [0, 0, 0, 3]
    for nm in vnames
        for (pre, k, roles) in prefixes
            startswith(nm, pre) || continue
            parts = split(nm[length(pre)+1:end], '_')
            if length(parts) == length(roles)
                ix = Int[]
                for q in parts
                    t = tryparse(Int, q)
                    t === nothing && break
                    push!(ix, t)
                end
                ok = length(ix) == length(roles)
                if ok
                    for ci in 1:length(roles)
                        if ix[ci] < (roles[ci] == 's' ? 0 : 1)
                            ok = false
                        end
                    end
                end
                if ok
                    kind[nm] = (k, ix)
                    for ci in 1:length(roles)
                        rc = roles[ci]; iv = ix[ci]
                        if rc == 'p'
                            dm[1] = max(dm[1], iv)
                        elseif rc == 'n'
                            dm[2] = max(dm[2], iv)
                        elseif rc == 'r'
                            dm[3] = max(dm[3], iv)
                        else
                            dm[4] = max(dm[4], iv)
                        end
                    end
                end
            end
            break
        end
    end
    P = dm[1]; N = dm[2]; R = dm[3]; S = dm[4]; SA = S + 3
    xex = falses(P, N, SA); onw = falses(P, SA); yex = falses(P, SA); works = falses(N, SA)
    ycost = zeros(P, R, SA); evc = zeros(P, N); wv = zeros(9)
    trsof = [Int[] for _ in 1:P]
    for nm in vnames
        haskey(kind, nm) || continue
        k, ix = kind[nm]
        c = get(objc, nm, 0.0)
        if k == :y
            yex[ix[1], ix[3]] = true; ycost[ix[1], ix[2], ix[3]] = c
        elseif k == :x
            xex[ix[1], ix[2], ix[3]] = true; onw[ix[1], ix[3]] = true; works[ix[2], ix[3]] = true
        elseif k == :ir
            works[ix[1], ix[3]] = true; wv[8] = max(wv[8], c)
        elseif k == :di
            works[ix[1], ix[2]] = true; wv[9] = max(wv[9], c)
        elseif k == :vl
            works[ix[1], ix[2]] = true; wv[7] = max(wv[7], c)
        elseif k == :vfs
            wv[5] = max(wv[5], c)
        elseif k == :vf
            wv[4] = max(wv[4], c)
        elseif k == :ev
            evc[ix[1], ix[2]] = c
        elseif k == :tr
            push!(trsof[ix[1]], ix[2]); wv[1] = max(wv[1], c)
        elseif k == :amax
            wv[2] = max(wv[2], c)
        elseif k == :vg
            wv[3] = max(wv[3], c)
        elseif k == :vs
            wv[6] = max(wv[6], c)
        end
    end
    for tv in trsof
        sort!(tv)
    end
    w1 = wv[1]; w2 = wv[2]; w3 = wv[3]; w7f = wv[4]; w7s = wv[5]; w6 = wv[6]; w7l = wv[7]; w8 = wv[8]; w9 = wv[9]
    cap = zeros(Int, R); fem = zeros(Int, P); age = zeros(P); R0 = falses(P, R)
    skreq = falses(P, SA); qok = falses(P, N, SA); nprev = falses(P, N)
    wl = zeros(P, SA); ml = zeros(N, SA); bcf = zeros(N, R, R, SA); icf = zeros(N, R, SA)
    rows_i = Vector{Vector{Int}}(); rows_c = Vector{Vector{Float64}}(); rows_s = Int[]; rows_b = Float64[]
    nokind = (:none, Int[])
    for (F, ST) in list_of_constraint_types(model)
        F == AffExpr || continue
        for cr in all_constraints(model, F, ST)
            co = constraint_object(cr)
            fx = co.func; st = co.set
            sn = 0; bb = 0.0
            if st isa MOI.LessThan
                sn = 1; bb = st.upper
            elseif st isa MOI.GreaterThan
                sn = 2; bb = st.lower
            elseif st isa MOI.EqualTo
                sn = 3; bb = st.value
            else
                continue
            end
            bb -= fx.constant
            ti = Int[]; tc = Float64[]; tk = Symbol[]; tx = Vector{Int}[]
            for (v, cf) in fx.terms
                vn = name(v)
                push!(ti, get(pos, vn, 0)); push!(tc, cf)
                kk = get(kind, vn, nokind)
                push!(tk, kk[1]); push!(tx, kk[2])
            end
            push!(rows_i, ti); push!(rows_c, tc); push!(rows_s, sn); push!(rows_b, bb)
            nt = length(ti)
            if :vs in tk
                j = findfirst(==(:vs), tk); pp = tx[j][1]; ss = tx[j][2]; skreq[pp, ss] = true
                for q in 1:nt
                    if tk[q] == :x && tc[q] > 0.5
                        qok[pp, tx[q][2], ss] = true
                    end
                end
            elseif :vl in tk
                j = findfirst(==(:vl), tk); nn = tx[j][1]; ss = tx[j][2]; ml[nn, ss] = bb
                for q in 1:nt
                    if tk[q] == :x
                        wl[tx[q][1], ss] = tc[q]
                    end
                end
            elseif :di in tk
                j = findfirst(==(:di), tk); nn = tx[j][1]; ss = tx[j][2]; cd = tc[j]
                for q in 1:nt
                    if tk[q] == :br
                        bcf[nn, tx[q][2], tx[q][3], ss] += -tc[q] / cd
                    elseif tk[q] == :ir
                        icf[nn, tx[q][2], ss] += -tc[q] / cd
                    end
                end
            elseif nt == 1 && tk[1] == :ev && sn == 3 && bb > 0.5
                nprev[tx[1][1], tx[1][2]] = true
            elseif nt == 2 && (:y in tk)
                jy = findfirst(==(:y), tk); jo = 3 - jy; ko = tk[jo]; pp = tx[jy][1]
                if ko == :amax
                    age[pp] = -tc[jy] / tc[jo]
                elseif ko == :fr
                    fem[pp] = 1
                elseif ko == :mr
                    fem[pp] = 2
                elseif ko == :tr && tx[jo][2] == 0
                    R0[pp, tx[jy][2]] = true
                end
            elseif nt >= 1 && sn == 1 && all(==(:y), tk)
                rr = tx[1][2]; cap[rr] = max(cap[rr], round(Int, bb))
            end
        end
    end
    de(s) = s - mod(s - 1, 3)
    patat = [Int[] for _ in 1:SA]; paton = [Int[] for _ in 1:SA]; nat = [Int[] for _ in 1:SA]
    for s in 1:S
        for p in 1:P
            yex[p, s] && push!(patat[s], p)
            onw[p, s] && push!(paton[s], p)
        end
        for n in 1:N
            works[n, s] && push!(nat[s], n)
        end
    end
    earlies = [s for s in 1:S if !isempty(patat[s])]
    pearly = [[s for s in 1:S if yex[p, s]] for p in 1:P]
    pshift = [[s for s in 1:S if onw[p, s]] for p in 1:P]
    relc(p, n, s) = ml[n, s] > 0 ? wl[p, s] / ml[n, s] : 0.0
    room = zeros(Int, P, SA); nur = zeros(Int, P, SA); cnt = zeros(Int, R, SA)
    rel = zeros(N, SA); Tn = zeros(N); rsb = falses(R); nbb = falses(N)
    function transval(p, s)
        if s == 0
            r = room[p, 1]
            return (r == 0 || R0[p, r]) ? 1.0 : 0.0
        end
        (s >= 3 && s + 1 <= S) || return 1.0
        a = room[p, s - 2]; b = room[p, s + 1]
        (a == 0 || b == 0) && return 1.0
        return a == b ? 0.0 : 1.0
    end
    function roomcost(r, s)
        mx = 0.0; mn = Inf; hf = false; hm = false; c = 0.0; occ = false
        for p in patat[s]
            room[p, s] == r || continue
            occ = true
            a = age[p]
            if a > mx
                mx = a
            end
            if a < mn
                mn = a
            end
            if fem[p] == 1
                hf = true
            else
                hm = true
            end
            c += ycost[p, r, s]
        end
        occ || return 0.0
        return c + w2 * (mx - mn) + ((hf && hm) ? w3 : 0.0)
    end
    function nscost(n, s)
        fill!(rsb, false)
        ld = 0.0
        d = de(s)
        for p in paton[s]
            if nur[p, s] == n
                ld += wl[p, s]
                r = room[p, d]
                if r > 0
                    rsb[r] = true
                end
            end
        end
        c = w7l * max(0.0, ld - ml[n, s])
        for r in 1:R
            rsb[r] || continue
            c += w8 + w9 * icf[n, r, s]
            for r2 in 1:R
                if r2 != r && rsb[r2]
                    c += w9 * bcf[n, r, r2, s]
                end
            end
        end
        return c
    end
    function derive()
        hf = falses(R, SA); hm = falses(R, SA); amx = zeros(R, SA); amn = fill(Inf, R, SA)
        for s in 1:S, p in patat[s]
            r = room[p, s]
            r == 0 && continue
            if fem[p] == 1
                hf[r, s] = true
            else
                hm[r, s] = true
            end
            amx[r, s] = max(amx[r, s], age[p]); amn[r, s] = min(amn[r, s], age[p])
        end
        ld = zeros(N, SA); rl = zeros(N, SA); inr = falses(N, R, SA); evd = copy(nprev)
        for s in 1:S, p in paton[s]
            n = nur[p, s]
            n == 0 && continue
            ld[n, s] += wl[p, s]; rl[n, s] += relc(p, n, s); evd[p, n] = true
            r = room[p, de(s)]
            if r > 0
                inr[n, r, s] = true
            end
        end
        tt = zeros(N)
        for n in 1:N, s in 1:S
            tt[n] += rl[n, s]
        end
        out = Dict{String,Float64}()
        for nm in vnames
            v = 0.0
            if haskey(kind, nm)
                k, ix = kind[nm]
                if k == :y
                    v = room[ix[1], ix[3]] == ix[2] ? 1.0 : 0.0
                elseif k == :x
                    v = nur[ix[1], ix[3]] == ix[2] ? 1.0 : 0.0
                elseif k == :fr
                    v = hf[ix[1], ix[2]] ? 1.0 : 0.0
                elseif k == :mr
                    v = hm[ix[1], ix[2]] ? 1.0 : 0.0
                elseif k == :vg
                    v = (hf[ix[1], ix[2]] && hm[ix[1], ix[2]]) ? 1.0 : 0.0
                elseif k == :amax
                    v = amx[ix[1], ix[2]]
                elseif k == :amin
                    v = isfinite(amn[ix[1], ix[2]]) ? amn[ix[1], ix[2]] : 0.0
                elseif k == :tr
                    v = transval(ix[1], ix[2])
                elseif k == :vs
                    n = nur[ix[1], ix[2]]
                    v = (n > 0 && qok[ix[1], n, ix[2]]) ? 0.0 : 1.0
                elseif k == :ev
                    v = evd[ix[1], ix[2]] ? 1.0 : 0.0
                elseif k == :vl
                    v = max(0.0, ld[ix[1], ix[2]] - ml[ix[1], ix[2]])
                elseif k == :vfs
                    v = max(0.0, rl[ix[1], ix[3]] - rl[ix[2], ix[3]])
                elseif k == :vf
                    v = max(0.0, tt[ix[1]] - tt[ix[2]])
                elseif k == :ir
                    v = inr[ix[1], ix[2], ix[3]] ? 1.0 : 0.0
                elseif k == :br
                    v = (inr[ix[1], ix[2], ix[4]] && inr[ix[1], ix[3], ix[4]]) ? 1.0 : 0.0
                elseif k == :di
                    n = ix[1]; s = ix[2]
                    for r in 1:R
                        inr[n, r, s] || continue
                        v += icf[n, r, s]
                        for r2 in 1:R
                            if r2 != r && inr[n, r2, s]
                                v += bcf[n, r, r2, s]
                            end
                        end
                    end
                end
            end
            out[nm] = v
        end
        return out
    end
    function maxviol(vals)
        xv = [get(vals, nm, 0.0) for nm in vnames]
        worst = 0.0
        for k in eachindex(rows_s)
            a = 0.0; ii = rows_i[k]; cc = rows_c[k]
            for q in eachindex(ii)
                if ii[q] > 0
                    a += cc[q] * xv[ii[q]]
                end
            end
            b = rows_b[k]; sg = rows_s[k]
            v = sg == 1 ? a - b : (sg == 2 ? b - a : abs(a - b))
            if v > worst
                worst = v
            end
        end
        return worst
    end
    objval(vals) = ocst + sum((c * get(vals, nm, 0.0) for (nm, c) in objc); init=0.0)
    for s in earlies
        ps = patat[s]
        prv = zeros(Int, P)
        for p in ps
            if s > 3 && yex[p, s - 3]
                prv[p] = room[p, s - 3]
            end
        end
        order = sort(ps, by = p -> (prv[p] > 0 ? 0 : 1, -age[p], p))
        for p in order
            best = 0; bcst = Inf
            for r in 1:R
                cnt[r, s] < cap[r] || continue
                c0 = roomcost(r, s)
                room[p, s] = r
                c1 = roomcost(r, s)
                room[p, s] = 0
                cc = c1 - c0
                if s == 1 && R0[p, r]
                    cc += w1
                end
                if prv[p] > 0 && prv[p] != r
                    cc += w1
                end
                if cc < bcst - 1e-12
                    bcst = cc; best = r
                end
            end
            if best == 0
                bv = typemax(Int)
                for r in 1:R
                    if cnt[r, s] - cap[r] < bv
                        bv = cnt[r, s] - cap[r]; best = r
                    end
                end
            end
            best == 0 && continue
            room[p, s] = best; cnt[best, s] += 1
        end
    end
    evs = copy(nprev)
    for s in 1:S
        ps = copy(paton[s])
        isempty(ps) && continue
        d = de(s)
        sort!(ps, by = p -> (room[p, d], -wl[p, s], p))
        for p in ps
            best = 0; bcst = Inf
            for n in nat[s]
                xex[p, n, s] || continue
                cc = 0.0
                if skreq[p, s] && !qok[p, n, s]
                    cc += w6
                end
                if !evs[p, n]
                    cc += evc[p, n]
                end
                b0 = nscost(n, s)
                nur[p, s] = n
                b1 = nscost(n, s)
                nur[p, s] = 0
                cc += b1 - b0
                dr = relc(p, n, s)
                for m in nat[s]
                    m == n && continue
                    cc += w7s * (abs(rel[n, s] + dr - rel[m, s]) - abs(rel[n, s] - rel[m, s]))
                end
                for m in 1:N
                    m == n && continue
                    cc += w7f * (abs(Tn[n] + dr - Tn[m]) - abs(Tn[n] - Tn[m]))
                end
                if cc < bcst - 1e-12
                    bcst = cc; best = n
                end
            end
            if best == 0
                for n in nat[s]
                    if xex[p, n, s]
                        best = n
                        break
                    end
                end
            end
            best == 0 && continue
            nur[p, s] = best
            dv = relc(p, best, s); rel[best, s] += dv; Tn[best] += dv
            evs[p, best] = true
        end
    end
    resv = derive()
    resmv = maxviol(resv)
    return Dict{String,Any}("method" => "agent_generated", "variables" => resv, "diagnostics" => Dict{String,Any}("maxviol" => resmv, "obj" => objval(resv), "P" => P, "N" => N, "R" => R))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    deadline = t0 + max(0.2, 0.9 * budget - 0.5)
    timeup() = time() > deadline
    model = lr.original.model
    vnames = String[string(v) for v in lr.original.variable_names]
    pos = Dict{String,Int}()
    for (i, nm) in enumerate(vnames)
        pos[nm] = i
    end
    of = objective_function(model)
    objc = Dict{String,Float64}()
    for (v, cf) in of.terms
        vn = name(v)
        objc[vn] = get(objc, vn, 0.0) + cf
    end
    ocst = Float64(of.constant)
    prefixes = (("vio_fair_shift_", :vfs, "nns"), ("vio_fair_", :vf, "nn"), ("vio_gender_", :vg, "rs"), ("vio_skill_", :vs, "ps"), ("vio_load_", :vl, "ns"), ("age_group_max_", :amax, "rs"), ("age_group_min_", :amin, "rs"), ("f_in_room_", :fr, "rs"), ("m_in_room_", :mr, "rs"), ("in_room_", :ir, "nrs"), ("both_rooms_", :br, "nrrs"), ("ever_assigned_", :ev, "pn"), ("trans_", :tr, "ps"), ("dist_", :di, "ns"), ("x_", :x, "pns"), ("y_", :y, "prs"))
    kind = Dict{String,Tuple{Symbol,Vector{Int}}}()
    dm = [0, 0, 0, 3]
    for nm in vnames
        for (pre, k, roles) in prefixes
            startswith(nm, pre) || continue
            parts = split(nm[length(pre)+1:end], '_')
            if length(parts) == length(roles)
                ix = Int[]
                for q in parts
                    t = tryparse(Int, q)
                    t === nothing && break
                    push!(ix, t)
                end
                ok = length(ix) == length(roles)
                if ok
                    for ci in 1:length(roles)
                        if ix[ci] < (roles[ci] == 's' ? 0 : 1)
                            ok = false
                        end
                    end
                end
                if ok
                    kind[nm] = (k, ix)
                    for ci in 1:length(roles)
                        rc = roles[ci]; iv = ix[ci]
                        if rc == 'p'
                            dm[1] = max(dm[1], iv)
                        elseif rc == 'n'
                            dm[2] = max(dm[2], iv)
                        elseif rc == 'r'
                            dm[3] = max(dm[3], iv)
                        else
                            dm[4] = max(dm[4], iv)
                        end
                    end
                end
            end
            break
        end
    end
    P = dm[1]; N = dm[2]; R = dm[3]; S = dm[4]; SA = S + 3
    xex = falses(P, N, SA); onw = falses(P, SA); yex = falses(P, SA); works = falses(N, SA)
    ycost = zeros(P, R, SA); evc = zeros(P, N); wv = zeros(9)
    trsof = [Int[] for _ in 1:P]
    for nm in vnames
        haskey(kind, nm) || continue
        k, ix = kind[nm]
        c = get(objc, nm, 0.0)
        if k == :y
            yex[ix[1], ix[3]] = true; ycost[ix[1], ix[2], ix[3]] = c
        elseif k == :x
            xex[ix[1], ix[2], ix[3]] = true; onw[ix[1], ix[3]] = true; works[ix[2], ix[3]] = true
        elseif k == :ir
            works[ix[1], ix[3]] = true; wv[8] = max(wv[8], c)
        elseif k == :di
            works[ix[1], ix[2]] = true; wv[9] = max(wv[9], c)
        elseif k == :vl
            works[ix[1], ix[2]] = true; wv[7] = max(wv[7], c)
        elseif k == :vfs
            wv[5] = max(wv[5], c)
        elseif k == :vf
            wv[4] = max(wv[4], c)
        elseif k == :ev
            evc[ix[1], ix[2]] = c
        elseif k == :tr
            push!(trsof[ix[1]], ix[2]); wv[1] = max(wv[1], c)
        elseif k == :amax
            wv[2] = max(wv[2], c)
        elseif k == :vg
            wv[3] = max(wv[3], c)
        elseif k == :vs
            wv[6] = max(wv[6], c)
        end
    end
    for tv in trsof
        sort!(tv)
    end
    w1 = wv[1]; w2 = wv[2]; w3 = wv[3]; w7f = wv[4]; w7s = wv[5]; w6 = wv[6]; w7l = wv[7]; w8 = wv[8]; w9 = wv[9]
    cap = zeros(Int, R); fem = zeros(Int, P); age = zeros(P); R0 = falses(P, R)
    skreq = falses(P, SA); qok = falses(P, N, SA); nprev = falses(P, N)
    wl = zeros(P, SA); ml = zeros(N, SA); bcf = zeros(N, R, R, SA); icf = zeros(N, R, SA)
    rows_i = Vector{Vector{Int}}(); rows_c = Vector{Vector{Float64}}(); rows_s = Int[]; rows_b = Float64[]
    nokind = (:none, Int[])
    for (F, ST) in list_of_constraint_types(model)
        F == AffExpr || continue
        for cr in all_constraints(model, F, ST)
            co = constraint_object(cr)
            fx = co.func; st = co.set
            sn = 0; bb = 0.0
            if st isa MOI.LessThan
                sn = 1; bb = st.upper
            elseif st isa MOI.GreaterThan
                sn = 2; bb = st.lower
            elseif st isa MOI.EqualTo
                sn = 3; bb = st.value
            else
                continue
            end
            bb -= fx.constant
            ti = Int[]; tc = Float64[]; tk = Symbol[]; tx = Vector{Int}[]
            for (v, cf) in fx.terms
                vn = name(v)
                push!(ti, get(pos, vn, 0)); push!(tc, cf)
                kk = get(kind, vn, nokind)
                push!(tk, kk[1]); push!(tx, kk[2])
            end
            push!(rows_i, ti); push!(rows_c, tc); push!(rows_s, sn); push!(rows_b, bb)
            nt = length(ti)
            if :vs in tk
                j = findfirst(==(:vs), tk); pp = tx[j][1]; ss = tx[j][2]; skreq[pp, ss] = true
                for q in 1:nt
                    if tk[q] == :x && tc[q] > 0.5
                        qok[pp, tx[q][2], ss] = true
                    end
                end
            elseif :vl in tk
                j = findfirst(==(:vl), tk); nn = tx[j][1]; ss = tx[j][2]; ml[nn, ss] = bb
                for q in 1:nt
                    if tk[q] == :x
                        wl[tx[q][1], ss] = tc[q]
                    end
                end
            elseif :di in tk
                j = findfirst(==(:di), tk); nn = tx[j][1]; ss = tx[j][2]; cd = tc[j]
                for q in 1:nt
                    if tk[q] == :br
                        bcf[nn, tx[q][2], tx[q][3], ss] += -tc[q] / cd
                    elseif tk[q] == :ir
                        icf[nn, tx[q][2], ss] += -tc[q] / cd
                    end
                end
            elseif nt == 1 && tk[1] == :ev && sn == 3 && bb > 0.5
                nprev[tx[1][1], tx[1][2]] = true
            elseif nt == 2 && (:y in tk)
                jy = findfirst(==(:y), tk); jo = 3 - jy; ko = tk[jo]; pp = tx[jy][1]
                if ko == :amax
                    age[pp] = -tc[jy] / tc[jo]
                elseif ko == :fr
                    fem[pp] = 1
                elseif ko == :mr
                    fem[pp] = 2
                elseif ko == :tr && tx[jo][2] == 0
                    R0[pp, tx[jy][2]] = true
                end
            elseif nt >= 1 && sn == 1 && all(==(:y), tk)
                rr = tx[1][2]; cap[rr] = max(cap[rr], round(Int, bb))
            end
        end
    end
    de(s) = s - mod(s - 1, 3)
    patat = [Int[] for _ in 1:SA]; paton = [Int[] for _ in 1:SA]; nat = [Int[] for _ in 1:SA]
    for s in 1:S
        for p in 1:P
            yex[p, s] && push!(patat[s], p)
            onw[p, s] && push!(paton[s], p)
        end
        for n in 1:N
            works[n, s] && push!(nat[s], n)
        end
    end
    earlies = [s for s in 1:S if !isempty(patat[s])]
    pearly = [[s for s in 1:S if yex[p, s]] for p in 1:P]
    pshift = [[s for s in 1:S if onw[p, s]] for p in 1:P]
    relc(p, n, s) = ml[n, s] > 0 ? wl[p, s] / ml[n, s] : 0.0
    room = zeros(Int, P, SA); nur = zeros(Int, P, SA); cnt = zeros(Int, R, SA)
    rel = zeros(N, SA); Tn = zeros(N); rsb = falses(R); nbb = falses(N); rocc = falses(R)
    function transval(p, s)
        if s == 0
            r = room[p, 1]
            return (r == 0 || R0[p, r]) ? 1.0 : 0.0
        end
        (s >= 3 && s + 1 <= S) || return 1.0
        a = room[p, s - 2]; b = room[p, s + 1]
        (a == 0 || b == 0) && return 1.0
        return a == b ? 0.0 : 1.0
    end
    function transcost(p)
        c = 0.0
        for s in trsof[p]
            c += transval(p, s)
        end
        return w1 * c
    end
    function roomcost(r, s)
        mx = 0.0; mn = Inf; hf = false; hm = false; c = 0.0; occ = false
        for p in patat[s]
            room[p, s] == r || continue
            occ = true
            a = age[p]
            if a > mx
                mx = a
            end
            if a < mn
                mn = a
            end
            if fem[p] == 1
                hf = true
            else
                hm = true
            end
            c += ycost[p, r, s]
        end
        occ || return 0.0
        return c + w2 * (mx - mn) + ((hf && hm) ? w3 : 0.0)
    end
    function nscost(n, s)
        fill!(rsb, false)
        ld = 0.0
        d = de(s)
        for p in paton[s]
            if nur[p, s] == n
                ld += wl[p, s]
                r = room[p, d]
                if r > 0
                    rsb[r] = true
                end
            end
        end
        c = w7l * max(0.0, ld - ml[n, s])
        for r in 1:R
            rsb[r] || continue
            c += w8 + w9 * icf[n, r, s]
            for r2 in 1:R
                if r2 != r && rsb[r2]
                    c += w9 * bcf[n, r, r2, s]
                end
            end
        end
        return c
    end
    function pcost(p)
        fill!(nbb, false)
        c = 0.0
        for s in pshift[p]
            n = nur[p, s]
            n == 0 && continue
            nbb[n] = true
            if skreq[p, s] && !qok[p, n, s]
                c += w6
            end
        end
        for n in 1:N
            if nbb[n] || nprev[p, n]
                c += evc[p, n]
            end
        end
        return c
    end
    function fscost(s)
        ns = nat[s]; c = 0.0; L = length(ns)
        for a in 1:L-1, b in a+1:L
            c += abs(rel[ns[a], s] - rel[ns[b], s])
        end
        return w7s * c
    end
    function fcost()
        c = 0.0
        for a in 1:N-1, b in a+1:N
            c += abs(Tn[a] - Tn[b])
        end
        return w7f * c
    end
    function recrel!(n, s)
        v = 0.0
        for p in paton[s]
            if nur[p, s] == n
                v += relc(p, n, s)
            end
        end
        Tn[n] += v - rel[n, s]
        rel[n, s] = v
        return nothing
    end
    function rebuild!()
        fill!(rel, 0.0); fill!(Tn, 0.0)
        for s in 1:S, p in paton[s]
            n = nur[p, s]
            n > 0 || continue
            v = relc(p, n, s)
            rel[n, s] += v; Tn[n] += v
        end
        return nothing
    end
    function fullcost()
        c = 0.0
        for s in earlies, r in 1:R
            c += roomcost(r, s)
        end
        for p in 1:P
            c += transcost(p) + pcost(p)
        end
        for s in 1:S, n in nat[s]
            c += nscost(n, s)
        end
        for s in 1:S
            c += fscost(s)
        end
        return c + fcost()
    end
    function derive()
        hf = falses(R, SA); hm = falses(R, SA); amx = zeros(R, SA); amn = fill(Inf, R, SA)
        for s in 1:S, p in patat[s]
            r = room[p, s]
            r == 0 && continue
            if fem[p] == 1
                hf[r, s] = true
            else
                hm[r, s] = true
            end
            amx[r, s] = max(amx[r, s], age[p]); amn[r, s] = min(amn[r, s], age[p])
        end
        ld = zeros(N, SA); rl = zeros(N, SA); inr = falses(N, R, SA); evd = copy(nprev)
        for s in 1:S, p in paton[s]
            n = nur[p, s]
            n == 0 && continue
            ld[n, s] += wl[p, s]; rl[n, s] += relc(p, n, s); evd[p, n] = true
            r = room[p, de(s)]
            if r > 0
                inr[n, r, s] = true
            end
        end
        tt = zeros(N)
        for n in 1:N, s in 1:S
            tt[n] += rl[n, s]
        end
        out = Dict{String,Float64}()
        for nm in vnames
            v = 0.0
            if haskey(kind, nm)
                k, ix = kind[nm]
                if k == :y
                    v = room[ix[1], ix[3]] == ix[2] ? 1.0 : 0.0
                elseif k == :x
                    v = nur[ix[1], ix[3]] == ix[2] ? 1.0 : 0.0
                elseif k == :fr
                    v = hf[ix[1], ix[2]] ? 1.0 : 0.0
                elseif k == :mr
                    v = hm[ix[1], ix[2]] ? 1.0 : 0.0
                elseif k == :vg
                    v = (hf[ix[1], ix[2]] && hm[ix[1], ix[2]]) ? 1.0 : 0.0
                elseif k == :amax
                    v = amx[ix[1], ix[2]]
                elseif k == :amin
                    v = isfinite(amn[ix[1], ix[2]]) ? amn[ix[1], ix[2]] : 0.0
                elseif k == :tr
                    v = transval(ix[1], ix[2])
                elseif k == :vs
                    n = nur[ix[1], ix[2]]
                    v = (n > 0 && qok[ix[1], n, ix[2]]) ? 0.0 : 1.0
                elseif k == :ev
                    v = evd[ix[1], ix[2]] ? 1.0 : 0.0
                elseif k == :vl
                    v = max(0.0, ld[ix[1], ix[2]] - ml[ix[1], ix[2]])
                elseif k == :vfs
                    v = max(0.0, rl[ix[1], ix[3]] - rl[ix[2], ix[3]])
                elseif k == :vf
                    v = max(0.0, tt[ix[1]] - tt[ix[2]])
                elseif k == :ir
                    v = inr[ix[1], ix[2], ix[3]] ? 1.0 : 0.0
                elseif k == :br
                    v = (inr[ix[1], ix[2], ix[4]] && inr[ix[1], ix[3], ix[4]]) ? 1.0 : 0.0
                elseif k == :di
                    n = ix[1]; s = ix[2]
                    for r in 1:R
                        inr[n, r, s] || continue
                        v += icf[n, r, s]
                        for r2 in 1:R
                            if r2 != r && inr[n, r2, s]
                                v += bcf[n, r, r2, s]
                            end
                        end
                    end
                end
            end
            out[nm] = v
        end
        return out
    end
    function maxviol(vals)
        xv = [get(vals, nm, 0.0) for nm in vnames]
        worst = 0.0
        for k in eachindex(rows_s)
            a = 0.0; ii = rows_i[k]; cc = rows_c[k]
            for q in eachindex(ii)
                if ii[q] > 0
                    a += cc[q] * xv[ii[q]]
                end
            end
            b = rows_b[k]; sg = rows_s[k]
            v = sg == 1 ? a - b : (sg == 2 ? b - a : abs(a - b))
            if v > worst
                worst = v
            end
        end
        return worst
    end
    objval(vals) = ocst + sum((c * get(vals, nm, 0.0) for (nm, c) in objc); init=0.0)
    fsv = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fsv[string(kk)] = Float64(vv)
    end
    fallback(msg) = Dict{String,Any}("method" => "agent_generated", "variables" => fsv, "diagnostics" => Dict{String,Any}("note" => msg))
    (P > 0 && R > 0 && N > 0) || return fallback("empty")
    for nm in vnames
        haskey(kind, nm) || continue
        k, ix = kind[nm]
        (k == :y || k == :x) || continue
        get(fsv, nm, 0.0) > 0.5 || continue
        if k == :y
            room[ix[1], ix[3]] = ix[2]
        else
            nur[ix[1], ix[3]] = ix[2]
        end
    end
    for p in 1:P
        for s in pearly[p]
            room[p, s] == 0 && return fallback("decode")
        end
        for s in pshift[p]
            nur[p, s] == 0 && return fallback("decode")
        end
    end
    for s in earlies, p in patat[s]
        cnt[room[p, s], s] += 1
    end
    rebuild!()
    base = objval(fsv)
    cur = Ref(fullcost())
    function blk_eval(p, ch, olds, r, nss)
        c = transcost(p)
        for k in eachindex(ch)
            c += roomcost(olds[k], ch[k]) + roomcost(r, ch[k])
        end
        for (n, t) in nss
            c += nscost(n, t)
        end
        return c
    end
    function mv_block(p, i, j, r, force)
        E = pearly[p]
        ch = Int[]
        for k in i:j
            s = E[k]
            if room[p, s] != r
                cnt[r, s] >= cap[r] && return false
                push!(ch, s)
            end
        end
        isempty(ch) && return false
        olds = Int[room[p, s] for s in ch]
        nss = Tuple{Int,Int}[]
        for s in ch
            for t in s:min(s + 2, S)
                if onw[p, t] && nur[p, t] > 0
                    push!(nss, (nur[p, t], t))
                end
            end
        end
        bf = blk_eval(p, ch, olds, r, nss)
        for k in eachindex(ch)
            s = ch[k]
            cnt[olds[k], s] -= 1; room[p, s] = r; cnt[r, s] += 1
        end
        af = blk_eval(p, ch, olds, r, nss)
        if force || af < bf - 1e-9
            cur[] += af - bf
            return true
        end
        for k in eachindex(ch)
            s = ch[k]
            cnt[r, s] -= 1; room[p, s] = olds[k]; cnt[olds[k], s] += 1
        end
        return false
    end
    function bad_eval(p, ch, olds, r, nss, tset)
        c = transcost(p) + pcost(p) + fcost()
        for k in eachindex(ch)
            c += roomcost(olds[k], ch[k]) + roomcost(r, ch[k])
        end
        for (n, t) in nss
            c += nscost(n, t)
        end
        for t in tset
            c += fscost(t)
        end
        return c
    end
    function mv_badopt(p, i, j, r)
        E = pearly[p]
        ch = Int[]
        for k in i:j
            s = E[k]
            if room[p, s] != r
                cnt[r, s] >= cap[r] && return false
                push!(ch, s)
            end
        end
        isempty(ch) && return false
        ts = Int[]; tn = Int[]; to = Int[]
        for s in ch
            for t in s:min(s + 2, S)
                (onw[p, t] && nur[p, t] > 0) || continue
                m = 0
                for q in paton[t]
                    if q != p && room[q, s] == r && nur[q, t] > 0
                        m = nur[q, t]
                        break
                    end
                end
                if m > 0 && m != nur[p, t] && xex[p, m, t]
                    push!(ts, t); push!(tn, m); push!(to, nur[p, t])
                end
            end
        end
        isempty(ts) && return false
        olds = Int[room[p, s] for s in ch]
        nss = Tuple{Int,Int}[]
        for s in ch
            for t in s:min(s + 2, S)
                if onw[p, t] && nur[p, t] > 0
                    push!(nss, (nur[p, t], t))
                end
            end
        end
        for k in eachindex(ts)
            push!(nss, (tn[k], ts[k]))
        end
        unique!(nss)
        tset = unique(ts)
        bf = bad_eval(p, ch, olds, r, nss, tset)
        for k in eachindex(ch)
            s = ch[k]
            cnt[olds[k], s] -= 1; room[p, s] = r; cnt[r, s] += 1
        end
        for k in eachindex(ts)
            t = ts[k]
            nur[p, t] = tn[k]; recrel!(to[k], t); recrel!(tn[k], t)
        end
        af = bad_eval(p, ch, olds, r, nss, tset)
        if af < bf - 1e-9
            cur[] += af - bf
            return true
        end
        for k in eachindex(ts)
            t = ts[k]
            nur[p, t] = to[k]; recrel!(to[k], t); recrel!(tn[k], t)
        end
        for k in eachindex(ch)
            s = ch[k]
            cnt[r, s] -= 1; room[p, s] = olds[k]; cnt[olds[k], s] += 1
        end
        return false
    end
    function swp_eval(p, q, s, ra, rb, nss)
        c = roomcost(ra, s) + roomcost(rb, s) + transcost(p) + transcost(q)
        for (n, t) in nss
            c += nscost(n, t)
        end
        return c
    end
    function mv_swap(p, q, s, force)
        rp = room[p, s]; rq = room[q, s]
        (rp == rq || rp == 0 || rq == 0) && return false
        nss = Tuple{Int,Int}[]
        for t in s:min(s + 2, S)
            if onw[p, t] && nur[p, t] > 0
                push!(nss, (nur[p, t], t))
            end
            if onw[q, t] && nur[q, t] > 0
                push!(nss, (nur[q, t], t))
            end
        end
        unique!(nss)
        bf = swp_eval(p, q, s, rp, rq, nss)
        room[p, s] = rq; room[q, s] = rp
        af = swp_eval(p, q, s, rp, rq, nss)
        if force || af < bf - 1e-9
            cur[] += af - bf
            return true
        end
        room[p, s] = rp; room[q, s] = rq
        return false
    end
    function bsw_eval(p, q, ch, ra, rb, nss, ts)
        c = transcost(p) + transcost(q) + pcost(p) + pcost(q) + fcost()
        for k in eachindex(ch)
            c += roomcost(ra[k], ch[k]) + roomcost(rb[k], ch[k])
        end
        for (n, t) in nss
            c += nscost(n, t)
        end
        for t in ts
            c += fscost(t)
        end
        return c
    end
    function mv_bswap(p, q, sa, sb, wn)
        ch = Int[]; ra = Int[]; rb = Int[]
        for s in pearly[p]
            (s < sa || s > sb) && continue
            yex[q, s] || continue
            a = room[p, s]; b = room[q, s]
            (a == b || a == 0 || b == 0) && continue
            push!(ch, s); push!(ra, a); push!(rb, b)
        end
        isempty(ch) && return false
        (!wn && length(ch) < 2) && return false
        ts = Int[]
        if wn
            for s in ch, t in s:min(s + 2, S)
                (onw[p, t] && onw[q, t]) || continue
                a = nur[p, t]; b = nur[q, t]
                (a == 0 || b == 0 || a == b) && continue
                (xex[p, b, t] && xex[q, a, t]) || continue
                push!(ts, t)
            end
            isempty(ts) && return false
        end
        nss = Tuple{Int,Int}[]
        for s in ch, t in s:min(s + 2, S)
            if onw[p, t] && nur[p, t] > 0
                push!(nss, (nur[p, t], t))
            end
            if onw[q, t] && nur[q, t] > 0
                push!(nss, (nur[q, t], t))
            end
        end
        unique!(nss)
        bf = bsw_eval(p, q, ch, ra, rb, nss, ts)
        for k in eachindex(ch)
            room[p, ch[k]] = rb[k]; room[q, ch[k]] = ra[k]
        end
        for t in ts
            a = nur[p, t]; b = nur[q, t]
            nur[p, t] = b; nur[q, t] = a
            recrel!(a, t); recrel!(b, t)
        end
        af = bsw_eval(p, q, ch, ra, rb, nss, ts)
        if af < bf - 1e-9
            cur[] += af - bf
            return true
        end
        for t in ts
            a = nur[p, t]; b = nur[q, t]
            nur[p, t] = b; nur[q, t] = a
            recrel!(a, t); recrel!(b, t)
        end
        for k in eachindex(ch)
            room[p, ch[k]] = ra[k]; room[q, ch[k]] = rb[k]
        end
        return false
    end
    function mv_nurse(p, s, n, force)
        o = nur[p, s]
        (o == n || o == 0) && return false
        bf = nscost(o, s) + nscost(n, s) + pcost(p) + fscost(s) + fcost()
        nur[p, s] = n; recrel!(o, s); recrel!(n, s)
        af = nscost(o, s) + nscost(n, s) + pcost(p) + fscost(s) + fcost()
        if force || af < bf - 1e-9
            cur[] += af - bf
            return true
        end
        nur[p, s] = o; recrel!(o, s); recrel!(n, s)
        return false
    end
    function mv_nswap(p, q, s)
        a = nur[p, s]; b = nur[q, s]
        (a == b || a == 0 || b == 0) && return false
        (xex[p, b, s] && xex[q, a, s]) || return false
        bf = nscost(a, s) + nscost(b, s) + pcost(p) + pcost(q) + fscost(s) + fcost()
        nur[p, s] = b; nur[q, s] = a; recrel!(a, s); recrel!(b, s)
        af = nscost(a, s) + nscost(b, s) + pcost(p) + pcost(q) + fscost(s) + fcost()
        if af < bf - 1e-9
            cur[] += af - bf
            return true
        end
        nur[p, s] = a; nur[q, s] = b; recrel!(a, s); recrel!(b, s)
        return false
    end
    function set_eval(s, ps, aff)
        c = fscost(s) + fcost()
        for m in aff
            c += nscost(m, s)
        end
        for p in ps
            c += pcost(p)
        end
        return c
    end
    function try_set!(s, ps, nn, force)
        isempty(ps) && return false
        olds = Int[nur[p, s] for p in ps]
        aff = unique(vcat(olds, nn))
        bf = set_eval(s, ps, aff)
        for k in eachindex(ps)
            nur[ps[k], s] = nn[k]
        end
        for m in aff
            recrel!(m, s)
        end
        af = set_eval(s, ps, aff)
        if force || af < bf - 1e-9
            cur[] += af - bf
            return true
        end
        for k in eachindex(ps)
            nur[ps[k], s] = olds[k]
        end
        for m in aff
            recrel!(m, s)
        end
        return false
    end
    function mv_rnurse(r, s, n, force)
        d = de(s)
        ps = Int[]; nn = Int[]
        for p in paton[s]
            if room[p, d] == r && nur[p, s] != n
                xex[p, n, s] || return false
                push!(ps, p); push!(nn, n)
            end
        end
        return try_set!(s, ps, nn, force)
    end
    function mv_rswap(r1, r2, s)
        d = de(s)
        a = 0; b = 0
        for p in paton[s]
            if room[p, d] == r1 && a == 0
                a = nur[p, s]
            end
            if room[p, d] == r2 && b == 0
                b = nur[p, s]
            end
        end
        (a == 0 || b == 0 || a == b) && return false
        ps = Int[]; nn = Int[]
        for p in paton[s]
            if room[p, d] == r1 && nur[p, s] == a
                xex[p, b, s] || return false
                push!(ps, p); push!(nn, b)
            elseif room[p, d] == r2 && nur[p, s] == b
                xex[p, a, s] || return false
                push!(ps, p); push!(nn, a)
            end
        end
        return try_set!(s, ps, nn, false)
    end
    function stay_eval(p, b, T, olds)
        c = pcost(p) + fcost()
        for k in eachindex(T)
            t = T[k]
            c += nscost(olds[k], t) + nscost(b, t) + fscost(t)
        end
        return c
    end
    function mv_stay(p, b)
        T = Int[]; olds = Int[]
        for t in pshift[p]
            if xex[p, b, t] && nur[p, t] != b && nur[p, t] > 0
                push!(T, t); push!(olds, nur[p, t])
            end
        end
        length(T) < 2 && return false
        bf = stay_eval(p, b, T, olds)
        for k in eachindex(T)
            t = T[k]
            nur[p, t] = b; recrel!(olds[k], t); recrel!(b, t)
        end
        af = stay_eval(p, b, T, olds)
        if af < bf - 1e-9
            cur[] += af - bf
            return true
        end
        for k in eachindex(T)
            t = T[k]
            nur[p, t] = olds[k]; recrel!(olds[k], t); recrel!(b, t)
        end
        return false
    end
    function ls_pass()
        imp = false
        for p in 1:P
            L = length(pearly[p])
            for i in 1:L, j in i:L
                timeup() && return imp
                for r in 1:R
                    if mv_block(p, i, j, r, false)
                        imp = true
                    elseif mv_badopt(p, i, j, r)
                        imp = true
                    end
                end
            end
        end
        for s in earlies
            ps = patat[s]; L = length(ps)
            for a in 1:L-1
                timeup() && return imp
                for b in a+1:L
                    if mv_swap(ps[a], ps[b], s, false)
                        imp = true
                    end
                end
            end
        end
        for p in 1:P-1
            timeup() && return imp
            for q in p+1:P
                com = Int[]
                for s in pearly[p]
                    if yex[q, s]
                        push!(com, s)
                    end
                end
                isempty(com) && continue
                for s in com
                    if mv_bswap(p, q, s, S, false)
                        imp = true
                    end
                    if mv_bswap(p, q, 0, s, false)
                        imp = true
                    end
                    if mv_bswap(p, q, s, s, true)
                        imp = true
                    end
                    if mv_bswap(p, q, s, S, true)
                        imp = true
                    end
                end
            end
        end
        for s in 1:S
            ps = paton[s]; L = length(ps)
            for p in ps
                timeup() && return imp
                for n in nat[s]
                    if xex[p, n, s] && mv_nurse(p, s, n, false)
                        imp = true
                    end
                end
            end
            for a in 1:L-1
                timeup() && return imp
                for b in a+1:L
                    if mv_nswap(ps[a], ps[b], s)
                        imp = true
                    end
                end
            end
        end
        for s in 1:S
            timeup() && return imp
            d = de(s)
            fill!(rocc, false)
            for p in paton[s]
                r = room[p, d]
                if r > 0
                    rocc[r] = true
                end
            end
            for r in 1:R
                rocc[r] || continue
                for n in nat[s]
                    if mv_rnurse(r, s, n, false)
                        imp = true
                    end
                end
            end
            for r1 in 1:R-1, r2 in r1+1:R
                (rocc[r1] && rocc[r2]) || continue
                if mv_rswap(r1, r2, s)
                    imp = true
                end
            end
        end
        for p in 1:P
            timeup() && return imp
            for n in 1:N
                if mv_stay(p, n)
                    imp = true
                end
            end
        end
        return imp
    end
    seed = Ref(UInt64(0x2545F4914F6CDD1D))
    function rnd(m)
        seed[] = seed[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((seed[] >> 33) % UInt64(max(m, 1)))
    end
    function kick(kn)
        for _ in 1:kn
            p = 1 + rnd(P)
            E = pearly[p]; L = length(E)
            L == 0 && continue
            mode = rnd(4)
            if mode == 0
                i = 1 + rnd(L); j = i + rnd(L - i + 1); r = 1 + rnd(R)
                mv_block(p, i, j, r, true)
            elseif mode == 1
                s = E[1 + rnd(L)]; ps = patat[s]
                q = ps[1 + rnd(length(ps))]
                if q != p
                    mv_swap(p, q, s, true)
                end
            elseif mode == 2
                sh = pshift[p]
                isempty(sh) && continue
                s = sh[1 + rnd(length(sh))]
                cand = [n for n in nat[s] if xex[p, n, s]]
                isempty(cand) && continue
                mv_nurse(p, s, cand[1 + rnd(length(cand))], true)
            else
                sh = pshift[p]
                isempty(sh) && continue
                s = sh[1 + rnd(length(sh))]
                r = room[p, de(s)]
                r == 0 && continue
                ns = nat[s]
                isempty(ns) && continue
                mv_rnurse(r, s, ns[1 + rnd(length(ns))], true)
            end
        end
        return nothing
    end
    while !timeup() && ls_pass()
    end
    rebuild!(); cur[] = fullcost()
    bestc = cur[]; broom = copy(room); bnur = copy(nur); bcnt = copy(cnt)
    hroom = copy(room); hnur = copy(nur); hcnt = copy(cnt)
    nkick = 0; stall = 0; nacc = 0
    while !timeup()
        nkick += 1
        kick(2 + rnd(4))
        while !timeup() && ls_pass()
        end
        rebuild!()
        cnew = fullcost()
        if cnew < bestc - 1e-9
            bestc = cnew; copyto!(broom, room); copyto!(bnur, nur); copyto!(bcnt, cnt)
            copyto!(hroom, room); copyto!(hnur, nur); copyto!(hcnt, cnt)
            stall = 0
        else
            stall += 1
            frac = clamp((time() - t0) / max(deadline - t0, 1e-6), 0.0, 1.0)
            thr = 0.01 * max(abs(bestc), 1.0) * (1.0 - frac)
            if stall % 40 == 0
                copyto!(room, broom); copyto!(nur, bnur); copyto!(cnt, bcnt)
                copyto!(hroom, broom); copyto!(hnur, bnur); copyto!(hcnt, bcnt)
            elseif cnew <= bestc + thr
                nacc += 1
                copyto!(hroom, room); copyto!(hnur, nur); copyto!(hcnt, cnt)
            else
                copyto!(room, hroom); copyto!(nur, hnur); copyto!(cnt, hcnt)
            end
        end
        rebuild!(); cur[] = fullcost()
    end
    copyto!(room, broom); copyto!(nur, bnur); copyto!(cnt, bcnt); rebuild!()
    resv = derive()
    resmv = maxviol(resv)
    resobj = objval(resv)
    if resmv <= 1e-6 && resobj < base - 1e-9
        return Dict{String,Any}("method" => "agent_generated", "variables" => resv, "diagnostics" => Dict{String,Any}("base" => base, "obj" => resobj, "kicks" => nkick, "acc" => nacc, "maxviol" => resmv))
    end
    return fallback("noimp")
end
