function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    tlim = t0 + max(0.05, 0.35 * budget)
    m = lr.original.model
    vnames = lr.original.variable_names
    n = length(vnames)
    nidx = Dict{String,Int}()
    for j in 1:n
        nidx[vnames[j]] = j
    end
    vmap = Dict{VariableRef,Int}()
    for vr in all_variables(m)
        jj = get(nidx, name(vr), 0)
        if jj > 0
            vmap[vr] = jj
        end
    end
    lb = zeros(n)
    ub = ones(n)
    isint = trues(n)
    for (vr, jj) in vmap
        if is_binary(vr)
            lb[jj] = 0.0
            ub[jj] = 1.0
        else
            isint[jj] = is_integer(vr)
            lb[jj] = has_lower_bound(vr) ? Float64(lower_bound(vr)) : -Inf
            ub[jj] = has_upper_bound(vr) ? Float64(upper_bound(vr)) : Inf
        end
    end
    sgn = occursin("min", lowercase(string(lr.original.objective_sense))) ? -1.0 : 1.0
    prof = zeros(n)
    objf = objective_function(m)
    if objf isa GenericAffExpr
        for (vr, c) in objf.terms
            jj = get(vmap, vr, 0)
            if jj > 0
                prof[jj] += sgn * Float64(c)
            end
        end
    end
    rows_v = Vector{Vector{Int}}()
    rows_c = Vector{Vector{Float64}}()
    rsense = Int[]
    rrhs = Float64[]
    for (F, S) in list_of_constraint_types(m)
        sstr = string(S)
        sn = occursin("GreaterThan", sstr) ? 1 : (occursin("LessThan", sstr) ? -1 : (occursin("EqualTo", sstr) ? 0 : 99))
        sn == 99 && continue
        if F <: VariableRef
            for cr in all_constraints(m, F, S)
                co = constraint_object(cr)
                jj = get(vmap, co.func, 0)
                jj == 0 && continue
                bv = sn == 1 ? Float64(co.set.lower) : (sn == -1 ? Float64(co.set.upper) : Float64(co.set.value))
                if sn >= 0
                    lb[jj] = max(lb[jj], bv)
                end
                if sn <= 0
                    ub[jj] = min(ub[jj], bv)
                end
            end
        elseif F <: GenericAffExpr
            for cr in all_constraints(m, F, S)
                co = constraint_object(cr)
                fn = co.func
                rhs = (sn == 1 ? Float64(co.set.lower) : (sn == -1 ? Float64(co.set.upper) : Float64(co.set.value))) - Float64(fn.constant)
                dd = Dict{Int,Float64}()
                for (vr, c) in fn.terms
                    jj = get(vmap, vr, 0)
                    jj == 0 && continue
                    dd[jj] = get(dd, jj, 0.0) + Float64(c)
                end
                ks = sort([q for (q, c) in dd if c != 0.0])
                if length(ks) == 1
                    q = ks[1]
                    c1 = dd[q]
                    bd = rhs / c1
                    if sn == 0
                        lb[q] = max(lb[q], bd)
                        ub[q] = min(ub[q], bd)
                    elseif (sn == 1) == (c1 > 0)
                        lb[q] = max(lb[q], bd)
                    else
                        ub[q] = min(ub[q], bd)
                    end
                elseif length(ks) >= 2
                    push!(rows_v, ks)
                    push!(rows_c, [dd[q] for q in ks])
                    push!(rsense, sn)
                    push!(rrhs, rhs)
                end
            end
        end
    end
    for j in 1:n
        if isint[j]
            lb[j] = ceil(lb[j] - 1e-9)
            ub[j] = floor(ub[j] + 1e-9)
        end
    end
    nr = length(rsense)
    colr = [Int[] for _ in 1:n]
    colc = [Float64[] for _ in 1:n]
    rscale = ones(nr)
    for r in 1:nr
        rv = rows_v[r]
        rc = rows_c[r]
        mx = 0.0
        for q in eachindex(rv)
            push!(colr[rv[q]], r)
            push!(colc[rv[q]], rc[q])
            mx = max(mx, abs(rc[q]))
        end
        rscale[r] = max(mx, 1e-6)
    end
    isx = falses(n)
    isy = falses(n)
    dk = zeros(Int, n); dv = zeros(Int, n); dh = zeros(Int, n); di = zeros(Int, n); da = zeros(Int, n)
    for j in 1:n
        p = split(vnames[j], '_')
        if length(p) == 4 && p[1] == "x"
            a1 = tryparse(Int, p[2]); a2 = tryparse(Int, p[3]); a3 = tryparse(Int, p[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a1 > 0 && a2 > 0 && a3 > 0
                isx[j] = true; dk[j] = a1; dv[j] = a2; dh[j] = a3
            end
        elseif length(p) == 6 && p[1] == "y"
            a1 = tryparse(Int, p[2]); a2 = tryparse(Int, p[3]); a3 = tryparse(Int, p[4]); a4 = tryparse(Int, p[5]); a5 = tryparse(Int, p[6])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a4 !== nothing && a5 !== nothing && a1 > 0 && a2 > 0 && a3 > 0 && a4 > 0 && a5 > 0
                isy[j] = true; dk[j] = a1; dv[j] = a2; dh[j] = a3; di[j] = a4; da[j] = a5
            end
        end
    end
    NK = maximum(dk; init = 0)
    NV = maximum(dv; init = 0)
    NH = maximum(dh; init = 0)
    NI = maximum(di; init = 0)
    (NK == 0 || NV == 0 || NH == 0 || NI == 0) && error("unrecognized structure")
    nA = zeros(Int, NV)
    for j in 1:n
        if isy[j]
            nA[dv[j]] = max(nA[dv[j]], da[j])
        end
    end
    Am = max(maximum(nA; init = 0), 1)
    xid = zeros(Int, NK, NV, NH)
    yid = zeros(Int, NK, NV, NH, NI, Am)
    for j in 1:n
        if isx[j] && ub[j] >= 0.5
            xid[dk[j], dv[j], dh[j]] = j
        elseif isy[j] && ub[j] >= 0.5
            yid[dk[j], dv[j], dh[j], di[j], da[j]] = j
        end
    end
    function viol(r::Int, a::Float64)
        local sv = rsense[r]
        if sv == 1
            return max(0.0, rrhs[r] - a)
        elseif sv == -1
            return max(0.0, a - rrhs[r])
        end
        return abs(a - rrhs[r])
    end
    psum = 0.0
    pcnt = 0
    for j in 1:n
        if isy[j] && prof[j] > 0.0
            psum += prof[j]
            pcnt += 1
        end
    end
    del0 = 1e-3 * (pcnt > 0 ? psum / pcnt : 1.0) + 1e-9
    xri = zeros(Int, nr)
    yri = zeros(Int, nr)
    xrows = Int[]
    yrows = Int[]
    for r in 1:nr
        allx = true
        ally = true
        for j in rows_v[r]
            if !isx[j]
                allx = false
            end
            if !isy[j]
                ally = false
            end
        end
        if allx
            push!(xrows, r)
            xri[r] = length(xrows)
        elseif ally
            push!(yrows, r)
            yri[r] = length(yrows)
        end
    end
    nXR = length(xrows)
    R = length(yrows)
    lin(k::Int, v::Int, h::Int) = ((k - 1) * NV + (v - 1)) * NH + h
    xco = zeros(max(nXR, 1), NK * NV * NH)
    for k in 1:NK, v in 1:NV, h in 1:NH
        j = xid[k, v, h]
        j == 0 && continue
        l = lin(k, v, h)
        for q in eachindex(colr[j])
            xr = xri[colr[j][q]]
            if xr > 0
                xco[xr, l] += colc[j][q]
            end
        end
    end
    KL = NI * (2 + R)
    cmap = Dict{Vector{Float64},Int}()
    slotcls = zeros(Int, NK, NV, NH, Am)
    keyb = zeros(KL)
    keys_l = Vector{Vector{Float64}}()
    for k in 1:NK, v in 1:NV, h in 1:NH
        xid[k, v, h] == 0 && continue
        for a in 1:nA[v]
            fill!(keyb, 0.0)
            for i in 1:NI
                j = yid[k, v, h, i, a]
                j == 0 && continue
                bse = (i - 1) * (2 + R)
                keyb[bse + 1] = 1.0
                keyb[bse + 2] = prof[j]
                for q in eachindex(colr[j])
                    yr = yri[colr[j][q]]
                    if yr > 0
                        keyb[bse + 2 + yr] += colc[j][q]
                    end
                end
            end
            c = get(cmap, keyb, 0)
            if c == 0
                kc = copy(keyb)
                push!(keys_l, kc)
                c = length(keys_l)
                cmap[kc] = c
            end
            slotcls[k, v, h, a] = c
        end
    end
    C = length(keys_l)
    NS = NI + 1
    Pm = zeros(NS, C)
    Gm = zeros(max(R, 1), NS, C)
    Av = falses(NS, C)
    for c in 1:C
        kc = keys_l[c]
        Av[1, c] = true
        for i in 1:NI
            bse = (i - 1) * (2 + R)
            if kc[bse + 1] > 0.5
                Av[i + 1, c] = true
                Pm[i + 1, c] = kc[bse + 2]
                for q in 1:R
                    Gm[q, i + 1, c] = kc[bse + 2 + q]
                end
            end
        end
    end
    ysen = Int[rsense[r] for r in yrows]
    yrh = Float64[rrhs[r] for r in yrows]
    ysc = Float64[rscale[r] for r in yrows]
    ytol = 1e-7
    function yvio(q::Int, a::Float64)
        local sv = ysen[q]
        if sv == 1
            return max(0.0, yrh[q] - a)
        elseif sv == -1
            return max(0.0, a - yrh[q])
        end
        return abs(a - yrh[q])
    end
    ysg = Float64[ysen[q] == -1 ? -1.0 : 1.0 for q in 1:R]
    lam = zeros(max(R, 1))
    uselam = Ref(false)
    nm = zeros(Int, NS, C)
    yact = zeros(max(R, 1))
    Mmax = max(1, C * NS * NS)
    mc = zeros(Int, Mmax)
    mf = zeros(Int, Mmax)
    mt = zeros(Int, Mmax)
    mdp = zeros(Mmax)
    Dm = zeros(max(R, 1), Mmax)
    function yfeas3(a::Int, b::Int, c::Int)
        for q in 1:R
            local s = yact[q]
            if a > 0
                s += Dm[q, a]
            end
            if b > 0
                s += Dm[q, b]
            end
            if c > 0
                s += Dm[q, c]
            end
            if yvio(q, s) > ytol
                return false
            end
        end
        return true
    end
    function domove!(c::Int, f::Int, t::Int)
        nm[f, c] -= 1
        nm[t, c] += 1
        for q in 1:R
            yact[q] += Gm[q, t, c] - Gm[q, f, c]
        end
        return nothing
    end
    function buildmoves!(NN::Vector{Int})
        local M = 0
        for c in 1:C
            NN[c] == 0 && continue
            for f in 1:NS
                nm[f, c] > 0 || continue
                for t in 1:NS
                    (t == f || !Av[t, c]) && continue
                    M += 1
                    mc[M] = c
                    mf[M] = f
                    mt[M] = t
                    mdp[M] = Pm[t, c] - Pm[f, c]
                    for q in 1:R
                        Dm[q, M] = Gm[q, t, c] - Gm[q, f, c]
                    end
                end
            end
        end
        return M
    end
    function cntok(a::Int, b::Int, c::Int)
        for x in (a, b, c)
            x == 0 && continue
            local need = 0
            for z in (a, b, c)
                if z > 0 && mc[z] == mc[x] && mf[z] == mf[x]
                    need += 1
                end
            end
            need > nm[mf[x], mc[x]] && return false
        end
        return true
    end
    function lower_core!(NN::Vector{Int}, useL::Bool)
        fill!(nm, 0)
        fill!(yact, 0.0)
        local pr = 0.0
        local tot = 0
        for c in 1:C
            NN[c] == 0 && continue
            tot += NN[c]
            local bs = 1
            local bpv = 0.0
            for s in 2:NS
                Av[s, c] || continue
                local scv = Pm[s, c]
                if useL
                    for q in 1:R
                        scv += lam[q] * ysg[q] * Gm[q, s, c]
                    end
                end
                if scv > bpv + 1e-12
                    bpv = scv
                    bs = s
                end
            end
            nm[bs, c] = NN[c]
            if bs > 1
                pr += NN[c] * Pm[bs, c]
                for q in 1:R
                    yact[q] += NN[c] * Gm[q, bs, c]
                end
            end
        end
        local it = 0
        while true
            local cur = 0.0
            local allok = true
            for q in 1:R
                local vq = yvio(q, yact[q])
                cur += vq / ysc[q]
                if vq > ytol
                    allok = false
                end
            end
            allok && break
            it += 1
            local okm = false
            if it <= 4 * tot + 20
                local M = buildmoves!(NN)
                local bsc = -Inf
                local bm = 0
                for mi in 1:M
                    local nv = 0.0
                    for q in 1:R
                        nv += yvio(q, yact[q] + Dm[q, mi]) / ysc[q]
                    end
                    local dvv = nv - cur
                    if dvv < -1e-12
                        local sc = -dvv / (max(-mdp[mi], 0.0) + del0)
                        if sc > bsc
                            bsc = sc
                            bm = mi
                        end
                    end
                end
                if bm > 0
                    domove!(mc[bm], mf[bm], mt[bm])
                    pr += mdp[bm]
                    okm = true
                end
            end
            if !okm
                fill!(nm, 0)
                fill!(yact, 0.0)
                pr = 0.0
                for c in 1:C
                    nm[1, c] = NN[c]
                end
                break
            end
        end
        while true
            local M = buildmoves!(NN)
            M == 0 && break
            local bg = 1e-9
            local b1 = 0
            for mi in 1:M
                if mdp[mi] > bg && yfeas3(mi, 0, 0)
                    bg = mdp[mi]
                    b1 = mi
                end
            end
            if b1 > 0
                domove!(mc[b1], mf[b1], mt[b1])
                pr += mdp[b1]
                continue
            end
            local ordm = sortperm(view(mdp, 1:M); rev = true)
            local ba = 0
            local bb = 0
            bg = 1e-9
            for ia in 1:M
                local a = ordm[ia]
                2.0 * mdp[a] <= bg && break
                for ib in ia:M
                    local b = ordm[ib]
                    mdp[a] + mdp[b] <= bg && break
                    cntok(a, b, 0) || continue
                    if yfeas3(a, b, 0)
                        bg = mdp[a] + mdp[b]
                        ba = a
                        bb = b
                        break
                    end
                end
            end
            if ba > 0
                domove!(mc[ba], mf[ba], mt[ba])
                domove!(mc[bb], mf[bb], mt[bb])
                pr += mdp[ba] + mdp[bb]
                continue
            end
            local L = min(M, 30)
            local ta = 0
            local tb = 0
            local tc = 0
            bg = 1e-9
            for ia in 1:L
                local a = ordm[ia]
                3.0 * mdp[a] <= bg && break
                for ib in ia:L
                    local b = ordm[ib]
                    mdp[a] + 2.0 * mdp[b] <= bg && break
                    for ic in ib:L
                        local c3 = ordm[ic]
                        local g = mdp[a] + mdp[b] + mdp[c3]
                        g <= bg && break
                        cntok(a, b, c3) || continue
                        if yfeas3(a, b, c3)
                            bg = g
                            ta = a
                            tb = b
                            tc = c3
                            break
                        end
                    end
                end
            end
            if ta > 0
                domove!(mc[ta], mf[ta], mt[ta])
                domove!(mc[tb], mf[tb], mt[tb])
                domove!(mc[tc], mf[tc], mt[tc])
                pr += mdp[ta] + mdp[tb] + mdp[tc]
                continue
            end
            break
        end
        return pr
    end
    function lower_solve!(NN::Vector{Int})
        local p1 = lower_core!(NN, false)
        uselam[] || return p1
        local s1 = copy(nm)
        local a1 = copy(yact)
        local p2 = lower_core!(NN, true)
        if p1 >= p2
            copyto!(nm, s1)
            copyto!(yact, a1)
            return p1
        end
        return p2
    end
    function subgrad!(NN::Vector{Int}, target::Float64)
        fill!(lam, 0.0)
        R == 0 && return 0.0
        local blam = copy(lam)
        local bL = Inf
        local th = 2.0
        local noimp = 0
        local dg = zeros(R)
        for itr in 1:800
            local Lv = 0.0
            for q in 1:R
                Lv -= lam[q] * ysg[q] * yrh[q]
                dg[q] = -ysg[q] * yrh[q]
            end
            for c in 1:C
                NN[c] == 0 && continue
                local bs = 1
                local bw = 0.0
                for s in 2:NS
                    Av[s, c] || continue
                    local scv = Pm[s, c]
                    for q in 1:R
                        scv += lam[q] * ysg[q] * Gm[q, s, c]
                    end
                    if scv > bw + 1e-12
                        bw = scv
                        bs = s
                    end
                end
                Lv += NN[c] * bw
                if bs > 1
                    for q in 1:R
                        dg[q] += ysg[q] * NN[c] * Gm[q, bs, c]
                    end
                end
            end
            if Lv < bL - 1e-9
                bL = Lv
                blam .= lam
                noimp = 0
            else
                noimp += 1
                if noimp >= 20
                    th *= 0.5
                    noimp = 0
                end
            end
            th < 1e-5 && break
            local nn2 = 0.0
            for q in 1:R
                if ysen[q] != 0 && lam[q] <= 0.0 && dg[q] > 0.0
                    continue
                end
                nn2 += dg[q]^2
            end
            nn2 < 1e-12 && break
            local gp = max(Lv - target, 1e-4 * abs(target) + 1e-6)
            local st = th * gp / nn2
            for q in 1:R
                lam[q] -= st * dg[q]
                if ysen[q] != 0 && lam[q] < 0.0
                    lam[q] = 0.0
                end
            end
        end
        lam .= blam
        return bL
    end
    fopts = [Tuple{Int,Int}[] for _ in 1:NK]
    for k in 1:NK, v in 1:NV, h in 1:NH
        if xid[k, v, h] > 0
            push!(fopts[k], (v, h))
        end
    end
    for k in 1:NK
        isempty(fopts[k]) && error("floor without option")
    end
    cv = zeros(Int, NK)
    ch = zeros(Int, NK)
    N = zeros(Int, C)
    xa = zeros(max(nXR, 1))
    cache = Dict{Vector{Int},Float64}()
    sp = [fill(-Inf, length(fopts[k])) for k in 1:NK]
    TC = 5
    function addfl!(k::Int, v::Int, h::Int, sg::Int)
        for a in 1:nA[v]
            local c = slotcls[k, v, h, a]
            if c > 0
                N[c] += sg
            end
        end
        local l = lin(k, v, h)
        for q in 1:nXR
            xa[q] += sg * xco[q, l]
        end
        return nothing
    end
    function load!(vv::Vector{Int}, hh::Vector{Int})
        fill!(N, 0)
        fill!(xa, 0.0)
        for k in 1:NK
            cv[k] = vv[k]
            ch[k] = hh[k]
            addfl!(k, vv[k], hh[k], 1)
        end
        return nothing
    end
    function xvf()
        local s = 0.0
        for q in 1:nXR
            local r = xrows[q]
            s += viol(r, xa[q]) / rscale[r]
        end
        return s < 1e-9 ? 0.0 : s
    end
    function lval()
        local v0 = get(cache, N, NaN)
        isnan(v0) || return v0
        local v1 = lower_solve!(N)
        if length(cache) >= 400000
            empty!(cache)
        end
        cache[copy(N)] = v1
        return v1
    end
    better(x1, p1, x2, p2) = (x1 < x2 - 1e-9) || (x1 <= x2 + 1e-9 && p1 > p2 + 1e-6)
    function lsearch!()
        local curx = xvf()
        local curp = lval()
        while time() < tlim
            load!(cv, ch)
            local bk = 0
            local bo = 0
            local bx = curx
            local bp = curp
            for k in 1:NK
                local ov = cv[k]
                local oh = ch[k]
                addfl!(k, ov, oh, -1)
                local fo = fopts[k]
                local spk = sp[k]
                for oi in eachindex(fo)
                    local vq = fo[oi][1]
                    local hq = fo[oi][2]
                    if vq == ov && hq == oh
                        spk[oi] = -Inf
                        continue
                    end
                    addfl!(k, vq, hq, 1)
                    local xv = xvf()
                    local pv = lval()
                    spk[oi] = pv
                    if better(xv, pv, bx, bp)
                        bx = xv
                        bp = pv
                        bk = k
                        bo = oi
                    end
                    addfl!(k, vq, hq, -1)
                end
                addfl!(k, ov, oh, 1)
                time() > tlim && break
            end
            if bk > 0
                cv[bk] = fopts[bk][bo][1]
                ch[bk] = fopts[bk][bo][2]
                load!(cv, ch)
                curx = xvf()
                curp = lval()
                continue
            end
            (time() > tlim || NK < 2) && break
            local cands = Vector{Vector{Int}}(undef, NK)
            for k in 1:NK
                local spk = sp[k]
                local ordk = sortperm(spk; rev = true)
                local lst = Int[]
                for oi in ordk
                    length(lst) >= TC && break
                    spk[oi] == -Inf && continue
                    push!(lst, oi)
                end
                for oi in eachindex(fopts[k])
                    if fopts[k][oi][1] == cv[k] && fopts[k][oi][2] != ch[k] && !(oi in lst)
                        push!(lst, oi)
                    end
                end
                cands[k] = lst
            end
            local q1 = 0
            local q2 = 0
            local o1 = 0
            local o2 = 0
            for k1 in 1:(NK - 1)
                for k2 in (k1 + 1):NK
                    time() > tlim && break
                    addfl!(k1, cv[k1], ch[k1], -1)
                    addfl!(k2, cv[k2], ch[k2], -1)
                    for i1 in cands[k1]
                        local v1 = fopts[k1][i1][1]
                        local h1 = fopts[k1][i1][2]
                        addfl!(k1, v1, h1, 1)
                        for i2 in cands[k2]
                            local v2 = fopts[k2][i2][1]
                            local h2 = fopts[k2][i2][2]
                            addfl!(k2, v2, h2, 1)
                            local xv = xvf()
                            if xv <= bx + 1e-9
                                local pv = lval()
                                if better(xv, pv, bx, bp)
                                    bx = xv
                                    bp = pv
                                    q1 = k1
                                    q2 = k2
                                    o1 = i1
                                    o2 = i2
                                end
                            end
                            addfl!(k2, v2, h2, -1)
                        end
                        addfl!(k1, v1, h1, -1)
                    end
                    addfl!(k1, cv[k1], ch[k1], 1)
                    addfl!(k2, cv[k2], ch[k2], 1)
                end
            end
            if q1 > 0
                cv[q1] = fopts[q1][o1][1]
                ch[q1] = fopts[q1][o1][2]
                cv[q2] = fopts[q2][o2][1]
                ch[q2] = fopts[q2][o2][2]
                load!(cv, ch)
                curx = xvf()
                curp = lval()
                continue
            end
            break
        end
        load!(cv, ch)
        return (xvf(), lval())
    end
    function assemble(vv::Vector{Int}, hh::Vector{Int})
        load!(vv, hh)
        lower_solve!(N)
        local rem = copy(nm)
        local vl = zeros(n)
        for j in 1:n
            vl[j] = min(max(0.0, lb[j]), ub[j])
        end
        for k in 1:NK
            local v = cv[k]
            local h = ch[k]
            vl[xid[k, v, h]] = 1.0
            for a in 1:nA[v]
                local c = slotcls[k, v, h, a]
                c == 0 && continue
                for s in 2:NS
                    if rem[s, c] > 0
                        local j = yid[k, v, h, s - 1, a]
                        if j > 0
                            vl[j] = 1.0
                            rem[s, c] -= 1
                            break
                        end
                    end
                end
            end
        end
        return vl
    end
    function fullok(vl::Vector{Float64})
        for r in 1:nr
            local acc = 0.0
            local rv2 = rows_v[r]
            local rc2 = rows_c[r]
            for q in eachindex(rv2)
                acc += rc2[q] * vl[rv2[q]]
            end
            viol(r, acc) > 1e-6 && return false
        end
        for j in 1:n
            (vl[j] < lb[j] - 1e-9 || vl[j] > ub[j] + 1e-9) && return false
        end
        return true
    end
    rng = Ref{UInt64}(0x9e3779b97f4a7c15)
    function rnd(mx::Int)
        rng[] = rng[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        return Int((rng[] >> 33) % UInt64(mx)) + 1
    end
    vv0 = zeros(Int, NK)
    hh0 = zeros(Int, NK)
    for k in 1:NK
        bvl = -Inf
        for oo in fopts[k]
            v = oo[1]
            h = oo[2]
            tv = 0.0
            for a in 1:nA[v]
                c = slotcls[k, v, h, a]
                bq = 0.0
                for s in 2:NS
                    if Av[s, c] && Pm[s, c] > bq
                        bq = Pm[s, c]
                    end
                end
                tv += bq
            end
            if tv > bvl
                bvl = tv
                vv0[k] = v
                hh0[k] = h
            end
        end
    end
    load!(vv0, hh0)
    bex = xvf()
    bep = lval()
    bestv = copy(cv)
    besth = copy(ch)
    if (NH - 1) * log(NK + 1.0) < log(2.0e6)
        tot = (NK + 1)^(NH - 1)
        cnt = zeros(Int, NH)
        own = zeros(Int, NK)
        vf = zeros(Int, NK)
        nev = 0
        for v in 1:NV
            (time() > t0 + 0.12 * budget || nev > 20000) && break
            for code in 0:(tot - 1)
                cc = code
                ssum = 0
                for h in 1:(NH - 1)
                    cnt[h] = cc % (NK + 1)
                    cc = div(cc, NK + 1)
                    ssum += cnt[h]
                end
                ssum > NK && continue
                cnt[NH] = NK - ssum
                pos = 0
                for h in 1:NH
                    for q in 1:cnt[h]
                        pos += 1
                        own[pos] = h
                    end
                end
                okc = true
                for k in 1:NK
                    if xid[k, v, own[k]] == 0
                        okc = false
                        break
                    end
                end
                okc || continue
                fill!(vf, v)
                load!(vf, own)
                xv = xvf()
                xv > bex + 1e-9 && continue
                nev += 1
                pv = lval()
                if better(xv, pv, bex, bep)
                    bex = xv
                    bep = pv
                    bestv .= cv
                    besth .= ch
                end
            end
        end
    end
    load!(bestv, besth)
    p00 = lval()
    subgrad!(N, p00)
    uselam[] = true
    empty!(cache)
    load!(bestv, besth)
    bex = xvf()
    bep = lval()
    res = lsearch!()
    if better(res[1], res[2], bex, bep)
        bex = res[1]
        bep = res[2]
        bestv .= cv
        besth .= ch
    end
    curv = copy(cv)
    curh = copy(ch)
    cup = res[2]
    nils = 0
    while time() < tlim
        nils += 1
        load!(curv, curh)
        np = rnd(min(3, NK))
        for q in 1:np
            k = rnd(NK)
            oi = rnd(length(fopts[k]))
            cv[k] = fopts[k][oi][1]
            ch[k] = fopts[k][oi][2]
        end
        load!(cv, ch)
        res = lsearch!()
        if better(res[1], res[2], bex, bep)
            bex = res[1]
            bep = res[2]
            bestv .= cv
            besth .= ch
        end
        if res[1] <= 1e-9 && (res[2] >= cup - 1e-6 || res[2] >= bep - 0.01 * abs(bep))
            cup = res[2]
            curv .= cv
            curh .= ch
        else
            cup = bep
            curv .= bestv
            curh .= besth
        end
    end
    vl = assemble(bestv, besth)
    feas = fullok(vl)
    if !feas
        for j in 1:n
            if isy[j]
                vl[j] = min(max(0.0, lb[j]), ub[j])
            end
        end
        feas = fullok(vl)
    end
    pobj = 0.0
    for j in 1:n
        pobj += prof[j] * vl[j]
    end
    vars = Dict{String,Float64}()
    for j in 1:n
        vars[vnames[j]] = isint[j] ? round(vl[j]) : vl[j]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("feasible_check" => feas, "profit" => pobj, "ils" => nils, "classes" => C))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    tlim = t0 + max(0.05, 0.82 * budget - 0.3)
    fs = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fs[string(kk)] = Float64(vv)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("improved" => false))
    try
    m = lr.original.model
    vnames = lr.original.variable_names
    n = length(vnames)
    nidx = Dict{String,Int}()
    for j in 1:n
        nidx[vnames[j]] = j
    end
    vmap = Dict{VariableRef,Int}()
    for vr in all_variables(m)
        jj = get(nidx, name(vr), 0)
        if jj > 0
            vmap[vr] = jj
        end
    end
    lb = zeros(n)
    ub = ones(n)
    isint = trues(n)
    for (vr, jj) in vmap
        if is_binary(vr)
            lb[jj] = 0.0
            ub[jj] = 1.0
        else
            isint[jj] = is_integer(vr)
            lb[jj] = has_lower_bound(vr) ? Float64(lower_bound(vr)) : -Inf
            ub[jj] = has_upper_bound(vr) ? Float64(upper_bound(vr)) : Inf
        end
    end
    sgn = occursin("min", lowercase(string(lr.original.objective_sense))) ? -1.0 : 1.0
    prof = zeros(n)
    objf = objective_function(m)
    if objf isa GenericAffExpr
        for (vr, c) in objf.terms
            jj = get(vmap, vr, 0)
            if jj > 0
                prof[jj] += sgn * Float64(c)
            end
        end
    end
    rows_v = Vector{Vector{Int}}()
    rows_c = Vector{Vector{Float64}}()
    rsense = Int[]
    rrhs = Float64[]
    for (F, S) in list_of_constraint_types(m)
        sstr = string(S)
        sn = occursin("GreaterThan", sstr) ? 1 : (occursin("LessThan", sstr) ? -1 : (occursin("EqualTo", sstr) ? 0 : 99))
        sn == 99 && continue
        if F <: VariableRef
            for cr in all_constraints(m, F, S)
                co = constraint_object(cr)
                jj = get(vmap, co.func, 0)
                jj == 0 && continue
                bv = sn == 1 ? Float64(co.set.lower) : (sn == -1 ? Float64(co.set.upper) : Float64(co.set.value))
                if sn >= 0
                    lb[jj] = max(lb[jj], bv)
                end
                if sn <= 0
                    ub[jj] = min(ub[jj], bv)
                end
            end
        elseif F <: GenericAffExpr
            for cr in all_constraints(m, F, S)
                co = constraint_object(cr)
                fn = co.func
                rhs = (sn == 1 ? Float64(co.set.lower) : (sn == -1 ? Float64(co.set.upper) : Float64(co.set.value))) - Float64(fn.constant)
                dd = Dict{Int,Float64}()
                for (vr, c) in fn.terms
                    jj = get(vmap, vr, 0)
                    jj == 0 && continue
                    dd[jj] = get(dd, jj, 0.0) + Float64(c)
                end
                ks = sort([q for (q, c) in dd if c != 0.0])
                if length(ks) == 1
                    q = ks[1]
                    c1 = dd[q]
                    bd = rhs / c1
                    if sn == 0
                        lb[q] = max(lb[q], bd)
                        ub[q] = min(ub[q], bd)
                    elseif (sn == 1) == (c1 > 0)
                        lb[q] = max(lb[q], bd)
                    else
                        ub[q] = min(ub[q], bd)
                    end
                elseif length(ks) >= 2
                    push!(rows_v, ks)
                    push!(rows_c, [dd[q] for q in ks])
                    push!(rsense, sn)
                    push!(rrhs, rhs)
                end
            end
        end
    end
    for j in 1:n
        if isint[j]
            lb[j] = ceil(lb[j] - 1e-9)
            ub[j] = floor(ub[j] + 1e-9)
        end
    end
    nr = length(rsense)
    colr = [Int[] for _ in 1:n]
    colc = [Float64[] for _ in 1:n]
    rscale = ones(nr)
    for r in 1:nr
        rv = rows_v[r]
        rc = rows_c[r]
        mx = 0.0
        for q in eachindex(rv)
            push!(colr[rv[q]], r)
            push!(colc[rv[q]], rc[q])
            mx = max(mx, abs(rc[q]))
        end
        rscale[r] = max(mx, 1e-6)
    end
    isx = falses(n)
    isy = falses(n)
    dk = zeros(Int, n); dv = zeros(Int, n); dh = zeros(Int, n); di = zeros(Int, n); da = zeros(Int, n)
    for j in 1:n
        p = split(vnames[j], '_')
        if length(p) == 4 && p[1] == "x"
            a1 = tryparse(Int, p[2]); a2 = tryparse(Int, p[3]); a3 = tryparse(Int, p[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a1 > 0 && a2 > 0 && a3 > 0
                isx[j] = true; dk[j] = a1; dv[j] = a2; dh[j] = a3
            end
        elseif length(p) == 6 && p[1] == "y"
            a1 = tryparse(Int, p[2]); a2 = tryparse(Int, p[3]); a3 = tryparse(Int, p[4]); a4 = tryparse(Int, p[5]); a5 = tryparse(Int, p[6])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a4 !== nothing && a5 !== nothing && a1 > 0 && a2 > 0 && a3 > 0 && a4 > 0 && a5 > 0
                isy[j] = true; dk[j] = a1; dv[j] = a2; dh[j] = a3; di[j] = a4; da[j] = a5
            end
        end
    end
    NK = maximum(dk; init = 0)
    NV = maximum(dv; init = 0)
    NH = maximum(dh; init = 0)
    NI = maximum(di; init = 0)
    (NK == 0 || NV == 0 || NH == 0 || NI == 0) && return fallback
    nA = zeros(Int, NV)
    for j in 1:n
        if isy[j]
            nA[dv[j]] = max(nA[dv[j]], da[j])
        end
    end
    Am = max(maximum(nA; init = 0), 1)
    xid = zeros(Int, NK, NV, NH)
    yid = zeros(Int, NK, NV, NH, NI, Am)
    for j in 1:n
        if isx[j] && ub[j] >= 0.5
            xid[dk[j], dv[j], dh[j]] = j
        elseif isy[j] && ub[j] >= 0.5
            yid[dk[j], dv[j], dh[j], di[j], da[j]] = j
        end
    end
    function viol(r::Int, a::Float64)
        local sv = rsense[r]
        if sv == 1
            return max(0.0, rrhs[r] - a)
        elseif sv == -1
            return max(0.0, a - rrhs[r])
        end
        return abs(a - rrhs[r])
    end
    psum = 0.0
    pcnt = 0
    for j in 1:n
        if isy[j] && prof[j] > 0.0
            psum += prof[j]
            pcnt += 1
        end
    end
    del0 = 1e-3 * (pcnt > 0 ? psum / pcnt : 1.0) + 1e-9
    xri = zeros(Int, nr)
    yri = zeros(Int, nr)
    xrows = Int[]
    yrows = Int[]
    for r in 1:nr
        allx = true
        ally = true
        for j in rows_v[r]
            if !isx[j]
                allx = false
            end
            if !isy[j]
                ally = false
            end
        end
        if allx
            push!(xrows, r)
            xri[r] = length(xrows)
        elseif ally
            push!(yrows, r)
            yri[r] = length(yrows)
        end
    end
    nXR = length(xrows)
    R = length(yrows)
    lin(k::Int, v::Int, h::Int) = ((k - 1) * NV + (v - 1)) * NH + h
    xco = zeros(max(nXR, 1), NK * NV * NH)
    for k in 1:NK, v in 1:NV, h in 1:NH
        j = xid[k, v, h]
        j == 0 && continue
        l = lin(k, v, h)
        for q in eachindex(colr[j])
            xr = xri[colr[j][q]]
            if xr > 0
                xco[xr, l] += colc[j][q]
            end
        end
    end
    KL = NI * (2 + R)
    cmap = Dict{Vector{Float64},Int}()
    slotcls = zeros(Int, NK, NV, NH, Am)
    keyb = zeros(KL)
    keys_l = Vector{Vector{Float64}}()
    for k in 1:NK, v in 1:NV, h in 1:NH
        xid[k, v, h] == 0 && continue
        for a in 1:nA[v]
            fill!(keyb, 0.0)
            for i in 1:NI
                j = yid[k, v, h, i, a]
                j == 0 && continue
                bse = (i - 1) * (2 + R)
                keyb[bse + 1] = 1.0
                keyb[bse + 2] = prof[j]
                for q in eachindex(colr[j])
                    yr = yri[colr[j][q]]
                    if yr > 0
                        keyb[bse + 2 + yr] += colc[j][q]
                    end
                end
            end
            c = get(cmap, keyb, 0)
            if c == 0
                kc = copy(keyb)
                push!(keys_l, kc)
                c = length(keys_l)
                cmap[kc] = c
            end
            slotcls[k, v, h, a] = c
        end
    end
    C = length(keys_l)
    NS = NI + 1
    Pm = zeros(NS, C)
    Gm = zeros(max(R, 1), NS, C)
    Av = falses(NS, C)
    for c in 1:C
        kc = keys_l[c]
        Av[1, c] = true
        for i in 1:NI
            bse = (i - 1) * (2 + R)
            if kc[bse + 1] > 0.5
                Av[i + 1, c] = true
                Pm[i + 1, c] = kc[bse + 2]
                for q in 1:R
                    Gm[q, i + 1, c] = kc[bse + 2 + q]
                end
            end
        end
    end
    ysen = Int[rsense[r] for r in yrows]
    yrh = Float64[rrhs[r] for r in yrows]
    ysc = Float64[rscale[r] for r in yrows]
    ytol = 1e-7
    function yvio(q::Int, a::Float64)
        local sv = ysen[q]
        if sv == 1
            return max(0.0, yrh[q] - a)
        elseif sv == -1
            return max(0.0, a - yrh[q])
        end
        return abs(a - yrh[q])
    end
    ysg = Float64[ysen[q] == -1 ? -1.0 : 1.0 for q in 1:R]
    lam = zeros(max(R, 1))
    uselam = Ref(false)
    nm = zeros(Int, NS, C)
    yact = zeros(max(R, 1))
    Mmax = max(1, C * NS * NS)
    mc = zeros(Int, Mmax)
    mf = zeros(Int, Mmax)
    mt = zeros(Int, Mmax)
    mdp = zeros(Mmax)
    Dm = zeros(max(R, 1), Mmax)
    function yfeas3(a::Int, b::Int, c::Int)
        for q in 1:R
            local s = yact[q]
            if a > 0
                s += Dm[q, a]
            end
            if b > 0
                s += Dm[q, b]
            end
            if c > 0
                s += Dm[q, c]
            end
            if yvio(q, s) > ytol
                return false
            end
        end
        return true
    end
    function domove!(c::Int, f::Int, t::Int)
        nm[f, c] -= 1
        nm[t, c] += 1
        for q in 1:R
            yact[q] += Gm[q, t, c] - Gm[q, f, c]
        end
        return nothing
    end
    function buildmoves!(NN::Vector{Int})
        local M = 0
        for c in 1:C
            NN[c] == 0 && continue
            for f in 1:NS
                nm[f, c] > 0 || continue
                for t in 1:NS
                    (t == f || !Av[t, c]) && continue
                    M += 1
                    mc[M] = c
                    mf[M] = f
                    mt[M] = t
                    mdp[M] = Pm[t, c] - Pm[f, c]
                    for q in 1:R
                        Dm[q, M] = Gm[q, t, c] - Gm[q, f, c]
                    end
                end
            end
        end
        return M
    end
    function cntok(a::Int, b::Int, c::Int)
        for x in (a, b, c)
            x == 0 && continue
            local need = 0
            for z in (a, b, c)
                if z > 0 && mc[z] == mc[x] && mf[z] == mf[x]
                    need += 1
                end
            end
            need > nm[mf[x], mc[x]] && return false
        end
        return true
    end
    function lower_core!(NN::Vector{Int}, useL::Bool)
        fill!(nm, 0)
        fill!(yact, 0.0)
        local pr = 0.0
        local tot = 0
        for c in 1:C
            NN[c] == 0 && continue
            tot += NN[c]
            local bs = 1
            local bpv = 0.0
            for s in 2:NS
                Av[s, c] || continue
                local scv = Pm[s, c]
                if useL
                    for q in 1:R
                        scv += lam[q] * ysg[q] * Gm[q, s, c]
                    end
                end
                if scv > bpv + 1e-12
                    bpv = scv
                    bs = s
                end
            end
            nm[bs, c] = NN[c]
            if bs > 1
                pr += NN[c] * Pm[bs, c]
                for q in 1:R
                    yact[q] += NN[c] * Gm[q, bs, c]
                end
            end
        end
        local it = 0
        while true
            local cur = 0.0
            local allok = true
            for q in 1:R
                local vq = yvio(q, yact[q])
                cur += vq / ysc[q]
                if vq > ytol
                    allok = false
                end
            end
            allok && break
            it += 1
            local okm = false
            if it <= 4 * tot + 20
                local M = buildmoves!(NN)
                local bsc = -Inf
                local bm = 0
                for mi in 1:M
                    local nv = 0.0
                    for q in 1:R
                        nv += yvio(q, yact[q] + Dm[q, mi]) / ysc[q]
                    end
                    local dvv = nv - cur
                    if dvv < -1e-12
                        local sc = -dvv / (max(-mdp[mi], 0.0) + del0)
                        if sc > bsc
                            bsc = sc
                            bm = mi
                        end
                    end
                end
                if bm > 0
                    domove!(mc[bm], mf[bm], mt[bm])
                    pr += mdp[bm]
                    okm = true
                end
            end
            if !okm
                fill!(nm, 0)
                fill!(yact, 0.0)
                pr = 0.0
                for c in 1:C
                    nm[1, c] = NN[c]
                end
                break
            end
        end
        while true
            local M = buildmoves!(NN)
            M == 0 && break
            local bg = 1e-9
            local b1 = 0
            for mi in 1:M
                if mdp[mi] > bg && yfeas3(mi, 0, 0)
                    bg = mdp[mi]
                    b1 = mi
                end
            end
            if b1 > 0
                domove!(mc[b1], mf[b1], mt[b1])
                pr += mdp[b1]
                continue
            end
            local ordm = sortperm(view(mdp, 1:M); rev = true)
            local ba = 0
            local bb = 0
            bg = 1e-9
            for ia in 1:M
                local a = ordm[ia]
                2.0 * mdp[a] <= bg && break
                for ib in ia:M
                    local b = ordm[ib]
                    mdp[a] + mdp[b] <= bg && break
                    cntok(a, b, 0) || continue
                    if yfeas3(a, b, 0)
                        bg = mdp[a] + mdp[b]
                        ba = a
                        bb = b
                        break
                    end
                end
            end
            if ba > 0
                domove!(mc[ba], mf[ba], mt[ba])
                domove!(mc[bb], mf[bb], mt[bb])
                pr += mdp[ba] + mdp[bb]
                continue
            end
            local L = min(M, 30)
            local ta = 0
            local tb = 0
            local tc = 0
            bg = 1e-9
            for ia in 1:L
                local a = ordm[ia]
                3.0 * mdp[a] <= bg && break
                for ib in ia:L
                    local b = ordm[ib]
                    mdp[a] + 2.0 * mdp[b] <= bg && break
                    for ic in ib:L
                        local c3 = ordm[ic]
                        local g = mdp[a] + mdp[b] + mdp[c3]
                        g <= bg && break
                        cntok(a, b, c3) || continue
                        if yfeas3(a, b, c3)
                            bg = g
                            ta = a
                            tb = b
                            tc = c3
                            break
                        end
                    end
                end
            end
            if ta > 0
                domove!(mc[ta], mf[ta], mt[ta])
                domove!(mc[tb], mf[tb], mt[tb])
                domove!(mc[tc], mf[tc], mt[tc])
                pr += mdp[ta] + mdp[tb] + mdp[tc]
                continue
            end
            break
        end
        return pr
    end
    function lower_solve!(NN::Vector{Int})
        local p1 = lower_core!(NN, false)
        uselam[] || return p1
        local s1 = copy(nm)
        local a1 = copy(yact)
        local p2 = lower_core!(NN, true)
        if p1 >= p2
            copyto!(nm, s1)
            copyto!(yact, a1)
            return p1
        end
        return p2
    end
    function subgrad!(NN::Vector{Int}, target::Float64)
        fill!(lam, 0.0)
        R == 0 && return 0.0
        local blam = copy(lam)
        local bL = Inf
        local th = 2.0
        local noimp = 0
        local dg = zeros(R)
        for itr in 1:800
            local Lv = 0.0
            for q in 1:R
                Lv -= lam[q] * ysg[q] * yrh[q]
                dg[q] = -ysg[q] * yrh[q]
            end
            for c in 1:C
                NN[c] == 0 && continue
                local bs = 1
                local bw = 0.0
                for s in 2:NS
                    Av[s, c] || continue
                    local scv = Pm[s, c]
                    for q in 1:R
                        scv += lam[q] * ysg[q] * Gm[q, s, c]
                    end
                    if scv > bw + 1e-12
                        bw = scv
                        bs = s
                    end
                end
                Lv += NN[c] * bw
                if bs > 1
                    for q in 1:R
                        dg[q] += ysg[q] * NN[c] * Gm[q, bs, c]
                    end
                end
            end
            if Lv < bL - 1e-9
                bL = Lv
                blam .= lam
                noimp = 0
            else
                noimp += 1
                if noimp >= 20
                    th *= 0.5
                    noimp = 0
                end
            end
            th < 1e-5 && break
            local nn2 = 0.0
            for q in 1:R
                if ysen[q] != 0 && lam[q] <= 0.0 && dg[q] > 0.0
                    continue
                end
                nn2 += dg[q]^2
            end
            nn2 < 1e-12 && break
            local gp = max(Lv - target, 1e-4 * abs(target) + 1e-6)
            local st = th * gp / nn2
            for q in 1:R
                lam[q] -= st * dg[q]
                if ysen[q] != 0 && lam[q] < 0.0
                    lam[q] = 0.0
                end
            end
        end
        lam .= blam
        return bL
    end
    fopts = [Tuple{Int,Int}[] for _ in 1:NK]
    for k in 1:NK, v in 1:NV, h in 1:NH
        if xid[k, v, h] > 0
            push!(fopts[k], (v, h))
        end
    end
    for k in 1:NK
        isempty(fopts[k]) && return fallback
    end
    cv = zeros(Int, NK)
    ch = zeros(Int, NK)
    N = zeros(Int, C)
    xa = zeros(max(nXR, 1))
    cache = Dict{Vector{Int},Float64}()
    sp = [fill(-Inf, length(fopts[k])) for k in 1:NK]
    TC = 5
    function addfl!(k::Int, v::Int, h::Int, sg::Int)
        for a in 1:nA[v]
            local c = slotcls[k, v, h, a]
            if c > 0
                N[c] += sg
            end
        end
        local l = lin(k, v, h)
        for q in 1:nXR
            xa[q] += sg * xco[q, l]
        end
        return nothing
    end
    function load!(vv::Vector{Int}, hh::Vector{Int})
        fill!(N, 0)
        fill!(xa, 0.0)
        for k in 1:NK
            cv[k] = vv[k]
            ch[k] = hh[k]
            addfl!(k, vv[k], hh[k], 1)
        end
        return nothing
    end
    function xvf()
        local s = 0.0
        for q in 1:nXR
            local r = xrows[q]
            s += viol(r, xa[q]) / rscale[r]
        end
        return s < 1e-9 ? 0.0 : s
    end
    function lval()
        local v0 = get(cache, N, NaN)
        isnan(v0) || return v0
        local v1 = lower_solve!(N)
        if length(cache) >= 400000
            empty!(cache)
        end
        cache[copy(N)] = v1
        return v1
    end
    better(x1, p1, x2, p2) = (x1 < x2 - 1e-9) || (x1 <= x2 + 1e-9 && p1 > p2 + 1e-6)
    function lsearch!()
        local curx = xvf()
        local curp = lval()
        while time() < tlim
            load!(cv, ch)
            local bk = 0
            local bo = 0
            local bx = curx
            local bp = curp
            for k in 1:NK
                local ov = cv[k]
                local oh = ch[k]
                addfl!(k, ov, oh, -1)
                local fo = fopts[k]
                local spk = sp[k]
                for oi in eachindex(fo)
                    local vq = fo[oi][1]
                    local hq = fo[oi][2]
                    if vq == ov && hq == oh
                        spk[oi] = -Inf
                        continue
                    end
                    addfl!(k, vq, hq, 1)
                    local xv = xvf()
                    local pv = lval()
                    spk[oi] = pv
                    if better(xv, pv, bx, bp)
                        bx = xv
                        bp = pv
                        bk = k
                        bo = oi
                    end
                    addfl!(k, vq, hq, -1)
                end
                addfl!(k, ov, oh, 1)
                time() > tlim && break
            end
            if bk > 0
                cv[bk] = fopts[bk][bo][1]
                ch[bk] = fopts[bk][bo][2]
                load!(cv, ch)
                curx = xvf()
                curp = lval()
                continue
            end
            (time() > tlim || NK < 2) && break
            local cands = Vector{Vector{Int}}(undef, NK)
            for k in 1:NK
                local spk = sp[k]
                local ordk = sortperm(spk; rev = true)
                local lst = Int[]
                for oi in ordk
                    length(lst) >= TC && break
                    spk[oi] == -Inf && continue
                    push!(lst, oi)
                end
                for oi in eachindex(fopts[k])
                    if fopts[k][oi][1] == cv[k] && fopts[k][oi][2] != ch[k] && !(oi in lst)
                        push!(lst, oi)
                    end
                end
                cands[k] = lst
            end
            local q1 = 0
            local q2 = 0
            local o1 = 0
            local o2 = 0
            for k1 in 1:(NK - 1)
                for k2 in (k1 + 1):NK
                    time() > tlim && break
                    addfl!(k1, cv[k1], ch[k1], -1)
                    addfl!(k2, cv[k2], ch[k2], -1)
                    for i1 in cands[k1]
                        local v1 = fopts[k1][i1][1]
                        local h1 = fopts[k1][i1][2]
                        addfl!(k1, v1, h1, 1)
                        for i2 in cands[k2]
                            local v2 = fopts[k2][i2][1]
                            local h2 = fopts[k2][i2][2]
                            addfl!(k2, v2, h2, 1)
                            local xv = xvf()
                            if xv <= bx + 1e-9
                                local pv = lval()
                                if better(xv, pv, bx, bp)
                                    bx = xv
                                    bp = pv
                                    q1 = k1
                                    q2 = k2
                                    o1 = i1
                                    o2 = i2
                                end
                            end
                            addfl!(k2, v2, h2, -1)
                        end
                        addfl!(k1, v1, h1, -1)
                    end
                    addfl!(k1, cv[k1], ch[k1], 1)
                    addfl!(k2, cv[k2], ch[k2], 1)
                end
            end
            if q1 > 0
                cv[q1] = fopts[q1][o1][1]
                ch[q1] = fopts[q1][o1][2]
                cv[q2] = fopts[q2][o2][1]
                ch[q2] = fopts[q2][o2][2]
                load!(cv, ch)
                curx = xvf()
                curp = lval()
                continue
            end
            break
        end
        load!(cv, ch)
        return (xvf(), lval())
    end
    function assemble(vv::Vector{Int}, hh::Vector{Int})
        load!(vv, hh)
        lower_solve!(N)
        local rem = copy(nm)
        local vl = zeros(n)
        for j in 1:n
            vl[j] = min(max(0.0, lb[j]), ub[j])
        end
        for k in 1:NK
            local v = cv[k]
            local h = ch[k]
            vl[xid[k, v, h]] = 1.0
            for a in 1:nA[v]
                local c = slotcls[k, v, h, a]
                c == 0 && continue
                for s in 2:NS
                    if rem[s, c] > 0
                        local j = yid[k, v, h, s - 1, a]
                        if j > 0
                            vl[j] = 1.0
                            rem[s, c] -= 1
                            break
                        end
                    end
                end
            end
        end
        return vl
    end
    function fullok(vl::Vector{Float64})
        for r in 1:nr
            local acc = 0.0
            local rv2 = rows_v[r]
            local rc2 = rows_c[r]
            for q in eachindex(rv2)
                acc += rc2[q] * vl[rv2[q]]
            end
            viol(r, acc) > 1e-6 && return false
        end
        for j in 1:n
            (vl[j] < lb[j] - 1e-9 || vl[j] > ub[j] + 1e-9) && return false
        end
        return true
    end
    rng = Ref{UInt64}(0x2545f4914f6cdd1d)
    function rnd(mx::Int)
        rng[] = rng[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        return Int((rng[] >> 33) % UInt64(mx)) + 1
    end
    function enum_phase!(tdfs::Float64, tev::Float64, inc::Float64)
        local nopt = length(fopts[1])
        local wv = zeros(nopt)
        for oi in 1:nopt
            local vq = fopts[1][oi][1]
            local hq = fopts[1][oi][2]
            local s0 = 0.0
            for a in 1:nA[vq]
                local cq = slotcls[1, vq, hq, a]
                cq == 0 && continue
                local bw = 0.0
                for s in 2:NS
                    Av[s, cq] || continue
                    local scv = Pm[s, cq]
                    for q in 1:R
                        scv += lam[q] * ysg[q] * Gm[q, s, cq]
                    end
                    if scv > bw
                        bw = scv
                    end
                end
                s0 += bw
            end
            wv[oi] = s0
        end
        local cst = 0.0
        for q in 1:R
            cst -= lam[q] * ysg[q] * yrh[q]
        end
        local ordo = sortperm(wv; rev = true)
        local ws = wv[ordo]
        local pick = zeros(Int, NK)
        local part = zeros(NK + 1)
        local vb = zeros(Int, NK)
        local hb = zeros(Int, NK)
        local thr = inc + 1e-6
        local cb = Float64[]
        local cm = Vector{Vector{Int}}()
        local cap = 100000
        local d = 1
        local iters = 0
        local complete = true
        pick[1] = 0
        while d >= 1
            iters += 1
            if (iters & 4095) == 0 && time() > tdfs
                complete = false
                break
            end
            local idx = pick[d] + 1
            if idx > nopt || part[d] + (NK - d + 1) * ws[idx] + cst <= thr
                d -= 1
                continue
            end
            pick[d] = idx
            part[d + 1] = part[d] + ws[idx]
            if d == NK
                for k in 1:NK
                    local oj = ordo[pick[k]]
                    vb[k] = fopts[1][oj][1]
                    hb[k] = fopts[1][oj][2]
                end
                load!(vb, hb)
                if xvf() <= 1e-9
                    push!(cb, part[d + 1] + cst)
                    push!(cm, copy(pick))
                    if length(cb) >= cap
                        local pp = sortperm(cb; rev = true)
                        local keep = pp[1:div(cap, 2)]
                        thr = max(thr, cb[keep[end]])
                        cb = cb[keep]
                        cm = cm[keep]
                    end
                end
            else
                d += 1
                pick[d] = idx - 1
            end
        end
        local pp2 = sortperm(cb; rev = true)
        local bestval = inc
        local found = false
        local bv2 = zeros(Int, NK)
        local bh2 = zeros(Int, NK)
        local nev = 0
        for tt in pp2
            time() > tev && break
            cb[tt] <= bestval + 1e-6 && break
            local pk = cm[tt]
            for k in 1:NK
                local oj = ordo[pk[k]]
                vb[k] = fopts[1][oj][1]
                hb[k] = fopts[1][oj][2]
            end
            load!(vb, hb)
            local pv = lval()
            nev += 1
            if pv > bestval + 1e-6
                bestval = pv
                found = true
                bv2 .= vb
                bh2 .= hb
            end
        end
        return (found, bestval, bv2, bh2, length(cb), nev, complete)
    end
    startv = zeros(Int, NK)
    starth = zeros(Int, NK)
    for k in 1:NK
        nxk = 0
        for v in 1:NV, h in 1:NH
            j = xid[k, v, h]
            if j > 0 && get(fs, vnames[j], 0.0) > 0.5
                startv[k] = v
                starth[k] = h
                nxk += 1
            end
        end
        nxk == 1 || return fallback
    end
    initp = 0.0
    for j in 1:n
        initp += prof[j] * get(fs, vnames[j], 0.0)
    end
    load!(startv, starth)
    p00 = lval()
    subgrad!(N, p00)
    uselam[] = true
    empty!(cache)
    load!(startv, starth)
    bex = xvf()
    bep = lval()
    bestv = copy(startv)
    besth = copy(starth)
    sym = true
    for k in 2:NK
        if fopts[k] != fopts[1]
            sym = false
        end
    end
    if sym
        for k in 2:NK
            for oo in fopts[1]
                for a in 1:nA[oo[1]]
                    if slotcls[k, oo[1], oo[2], a] != slotcls[1, oo[1], oo[2], a]
                        sym = false
                    end
                end
            end
        end
    end
    ncand = 0
    nevl = 0
    efound = false
    ecomp = false
    if sym && bex <= 1e-9 && time() < tlim
        tnow = time()
        span = tlim - tnow
        er = enum_phase!(tnow + 0.3 * span, tnow + 0.65 * span, bep)
        ncand = er[5]
        nevl = er[6]
        ecomp = er[7]
        if er[1]
            efound = true
            bestv .= er[3]
            besth .= er[4]
            bep = er[2]
        end
    end
    load!(bestv, besth)
    res = lsearch!()
    if better(res[1], res[2], bex, bep)
        bex = res[1]
        bep = res[2]
        bestv .= cv
        besth .= ch
    end
    curv = copy(bestv)
    curh = copy(besth)
    cup = bep
    nils = 0
    while time() < tlim
        nils += 1
        load!(curv, curh)
        np = rnd(min(3, NK))
        for q in 1:np
            k = rnd(NK)
            oi = rnd(length(fopts[k]))
            cv[k] = fopts[k][oi][1]
            ch[k] = fopts[k][oi][2]
        end
        load!(cv, ch)
        res = lsearch!()
        if better(res[1], res[2], bex, bep)
            bex = res[1]
            bep = res[2]
            bestv .= cv
            besth .= ch
        end
        if res[1] <= 1e-9 && (res[2] >= cup - 1e-6 || res[2] >= bep - 0.01 * abs(bep))
            cup = res[2]
            curv .= cv
            curh .= ch
        else
            cup = bep
            curv .= bestv
            curh .= besth
        end
    end
    if bex <= 1e-9
        vl = assemble(bestv, besth)
        if fullok(vl)
            pobj = 0.0
            for j in 1:n
                pobj += prof[j] * vl[j]
            end
            if pobj > initp + 1e-6
                vars = Dict{String,Float64}()
                for j in 1:n
                    vars[vnames[j]] = isint[j] ? round(vl[j]) : vl[j]
                end
                return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("improved" => true, "ils" => nils, "profit" => pobj, "ncand" => ncand, "nev" => nevl, "efound" => efound, "ecomplete" => ecomp, "sym" => sym))
            end
        end
    end
    return fallback
    catch
        return fallback
    end
end
