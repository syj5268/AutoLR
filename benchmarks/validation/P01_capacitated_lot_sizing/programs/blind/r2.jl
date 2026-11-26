function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    EPS = 1e-9
    orig = lr.original
    model = orig.model
    vnames = orig.variable_names
    info = Dict{String,NTuple{3,Int}}()
    nI0 = 0
    nT0 = 0
    for nm in vnames
        snm = String(nm)
        parts = split(snm, '_')
        length(parts) == 3 || continue
        a = tryparse(Int, parts[2])
        b = tryparse(Int, parts[3])
        (a === nothing || b === nothing) && continue
        k = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : (parts[1] == "Inv" ? 3 : 0))
        (k == 0 || a < 1 || b < 0) && continue
        info[snm] = (k, a, b)
        nI0 = max(nI0, a)
        nT0 = max(nT0, b)
    end
    NI = nI0
    NT = nT0
    px = zeros(NI, NT)
    hc = zeros(NI, NT)
    sc = zeros(NI, NT)
    objf = objective_function(model)
    objterms = Tuple{String,Float64}[]
    objconst = Float64(objf.constant)
    for (v, c) in objf.terms
        nmv = name(v)
        push!(objterms, (nmv, Float64(c)))
        r = get(info, nmv, nothing)
        r === nothing && continue
        (r[3] >= 1 && r[3] <= NT) || continue
        if r[1] == 1
            px[r[2], r[3]] += c
        elseif r[1] == 2
            sc[r[2], r[3]] += c
        else
            hc[r[2], r[3]] += c
        end
    end
    d = zeros(NI, NT)
    C = fill(1e15, NT)
    M = fill(Inf, NI, NT)
    for (F, S) in list_of_constraint_types(model)
        F == AffExpr || continue
        sS = string(S)
        ise = occursin("EqualTo", sS)
        isl = occursin("LessThan", sS)
        (ise || isl) || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            fn = co.func
            rhs = (ise ? co.set.value : co.set.upper) - fn.constant
            nx = 0; ny = 0; nv = 0; xi = 0; xt = 0; xc = 0.0; yc = 0.0; same = true
            for (v, c) in fn.terms
                r = get(info, name(v), nothing)
                if r === nothing
                    nv += 1
                elseif r[1] == 1
                    nx += 1
                    if nx == 1
                        xi = r[2]; xt = r[3]; xc = c
                    elseif r[3] != xt
                        same = false
                    end
                elseif r[1] == 2
                    ny += 1; yc = c
                else
                    nv += 1
                end
            end
            (xt >= 1 && xt <= NT) || continue
            if ise && nx == 1 && ny == 0 && abs(xc) > EPS
                d[xi, xt] = rhs / xc
            elseif isl && ny == 0 && nv == 0 && nx >= 1 && same && xc > EPS
                C[xt] = min(C[xt], rhs / xc)
            elseif isl && nx == 1 && ny == 1 && xc > EPS
                M[xi, xt] = -yc / xc
            end
        end
    end
    HP = zeros(NI, NT + 1)
    for i in 1:NI, t in 1:NT
        HP[i, t + 1] = HP[i, t] + hc[i, t]
    end
    function objval(vars)
        s = objconst
        for (nmv, c) in objterms
            s += c * get(vars, nmv, 0.0)
        end
        return s
    end
    function repair!(xm, ld, a, b)
        guard = 0
        for tt in b:-1:a
            excess = ld[tt] - C[tt]
            while excess > 1e-7
                guard += 1
                guard > 2000000 && return false
                tt == a && return false
                s1 = 0
                for s in (tt - 1):-1:a
                    if C[s] - ld[s] > 1e-7
                        s1 = s
                        break
                    end
                end
                s1 == 0 && return false
                bi = 0; bs = 0; bm = Inf; bamt = 0.0
                for i in 1:NI
                    xv = xm[i, tt]
                    xv > EPS || continue
                    s2 = 0
                    for u in (tt - 1):-1:a
                        if xm[i, u] > EPS && C[u] - ld[u] > 1e-7
                            s2 = u
                            break
                        end
                    end
                    for cand in 1:2
                        s = cand == 1 ? s1 : s2
                        s == 0 && continue
                        (cand == 2 && s2 == s1) && continue
                        amt = min(xv, excess, C[s] - ld[s])
                        amt > 1e-9 || continue
                        full = amt >= xv - 1e-9
                        if full
                            amt = xv
                        end
                        cst = amt * ((HP[i, tt] - HP[i, s]) + px[i, s] - px[i, tt]) + (xm[i, s] > EPS ? 0.0 : sc[i, s]) - (full ? sc[i, tt] : 0.0)
                        m = cst / amt
                        if m < bm
                            bm = m; bi = i; bs = s; bamt = amt
                        end
                    end
                end
                bi == 0 && return false
                xm[bi, tt] -= bamt
                if xm[bi, tt] < EPS
                    xm[bi, tt] = 0.0
                end
                xm[bi, bs] += bamt
                ld[tt] -= bamt
                ld[bs] += bamt
                excess -= bamt
            end
        end
        return true
    end
    function feasx(xm)
        for t in 1:NT
            ld = 0.0
            for i in 1:NI
                xm[i, t] < -1e-9 && return false
                ld += xm[i, t]
            end
            ld > C[t] + 1e-6 && return false
        end
        for i in 1:NI
            inv = 0.0
            for t in 1:NT
                inv += xm[i, t] - d[i, t]
                inv < -1e-6 && return false
                xm[i, t] > M[i, t] + 1e-6 && return false
            end
            abs(inv) > 1e-6 && return false
        end
        return true
    end
    function buildvars(xm)
        InvL = zeros(NI, NT + 1)
        for i in 1:NI, t in 1:NT
            InvL[i, t + 1] = InvL[i, t] + xm[i, t] - d[i, t]
        end
        vars = Dict{String,Float64}()
        for nm in vnames
            snm = String(nm)
            r = get(info, snm, nothing)
            v = 0.0
            if r === nothing
                vr = variable_by_name(model, snm)
                if vr !== nothing
                    if has_lower_bound(vr)
                        v = max(v, lower_bound(vr))
                    end
                    if has_upper_bound(vr)
                        v = min(v, upper_bound(vr))
                    end
                    if is_binary(vr) || is_integer(vr)
                        v = round(v)
                    end
                end
            elseif r[1] == 1
                if r[3] >= 1 && r[3] <= NT
                    v = xm[r[2], r[3]]
                    if v < EPS
                        v = 0.0
                    end
                end
            elseif r[1] == 2
                if r[3] >= 1 && r[3] <= NT && xm[r[2], r[3]] > EPS
                    v = 1.0
                end
            else
                if r[3] >= 0 && r[3] <= NT
                    v = InvL[r[2], r[3] + 1]
                    if v < 1e-9
                        v = 0.0
                    end
                end
            end
            vars[snm] = v
        end
        return vars
    end
    x = zeros(NI, NT)
    remd = copy(d)
    for i in 1:NI, t in 1:NT
        if remd[i, t] < 0.0
            remd[i, t] = 0.0
        end
    end
    ok = true
    Uv = zeros(NT)
    hasS = falses(NI)
    Hc = zeros(NI)
    ee = zeros(Int, NI)
    for t in 1:NT
        L = 0.0
        for i in 1:NI
            hasS[i] = false
            Hc[i] = 0.0
            if remd[i, t] > EPS
                x[i, t] += remd[i, t]
                L += remd[i, t]
                remd[i, t] = 0.0
                hasS[i] = true
            end
        end
        if L > C[t] + 1e-6
            ok = false
            break
        end
        t == NT && break
        for tt in (t + 1):NT
            s_ = 0.0
            for i in 1:NI
                s_ += remd[i, tt]
            end
            Uv[tt] = s_
        end
        while true
            P = 0.0; kf = 0; needmax = 0.0
            for tt in (t + 1):NT
                P += Uv[tt] - C[tt]
                if P > 1e-7
                    if kf == 0
                        kf = tt
                    end
                    if P > needmax
                        needmax = P
                    end
                end
            end
            kf == 0 && break
            av = C[t] - L
            if av <= 1e-9
                ok = false
                break
            end
            bi = 0; bt = 0; bm = Inf; bamt = 0.0
            for i in 1:NI
                ti = 0
                for tt in (t + 1):kf
                    if remd[i, tt] > EPS
                        ti = tt
                        break
                    end
                end
                ti == 0 && continue
                amt = min(remd[i, ti], needmax, av)
                m = (HP[i, ti] - HP[i, t]) + px[i, t] - px[i, ti] + (hasS[i] ? 0.0 : sc[i, t] / amt)
                if m < bm
                    bm = m; bi = i; bt = ti; bamt = amt
                end
            end
            if bi == 0
                ok = false
                break
            end
            x[bi, t] += bamt
            remd[bi, bt] -= bamt
            if remd[bi, bt] < EPS
                remd[bi, bt] = 0.0
            end
            Uv[bt] -= bamt
            L += bamt
            Hc[bi] += bamt * (HP[bi, bt] - HP[bi, t])
            hasS[bi] = true
        end
        ok || break
        avail = C[t] - L
        for i in 1:NI
            ee[i] = t
        end
        while avail > EPS
            bi = 0; bk = 0; bpr = 0.0; bq = 0.0; bh = 0.0
            for i in 1:NI
                hasS[i] || continue
                e = ee[i]
                while e < NT && remd[i, e + 1] <= EPS
                    e += 1
                end
                ee[i] = e
                k = e + 1
                k > NT && continue
                q = remd[i, k]
                q > avail + 1e-9 && continue
                hu = (HP[i, k] - HP[i, t]) + px[i, t] - px[i, k]
                ac0 = (sc[i, t] + Hc[i]) / (e - t + 1)
                ac1 = (sc[i, t] + Hc[i] + hu * q) / (k - t + 1)
                g = ac0 - ac1
                if g > 1e-12
                    pr = g / q
                    if pr > bpr
                        bpr = pr; bi = i; bk = k; bq = q; bh = hu
                    end
                end
            end
            bi == 0 && break
            x[bi, t] += bq
            remd[bi, bk] = 0.0
            Hc[bi] += bh * bq
            avail -= bq
            ee[bi] = bk
        end
    end
    phase = "dixon_silver"
    xf = x
    if !(ok && feasx(x))
        x2 = copy(d)
        for i in 1:NI, t in 1:NT
            if x2[i, t] < 0.0
                x2[i, t] = 0.0
            end
        end
        ld2 = zeros(NT)
        for t in 1:NT, i in 1:NI
            ld2[t] += x2[i, t]
        end
        repair!(x2, ld2, 1, NT)
        xf = x2
        phase = "l4l_repair"
    end
    vars = buildvars(xf)
    ov = objval(vars)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("phase" => phase, "obj" => ov))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = tstart + 0.85 * budget - 0.5
    EPS = 1e-9
    invars = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        invars[String(kk)] = Float64(vv)
    end
    orig = lr.original
    model = orig.model
    vnames = orig.variable_names
    info = Dict{String,NTuple{3,Int}}()
    nI0 = 0
    nT0 = 0
    for nm in vnames
        snm = String(nm)
        parts = split(snm, '_')
        length(parts) == 3 || continue
        a = tryparse(Int, parts[2])
        b = tryparse(Int, parts[3])
        (a === nothing || b === nothing) && continue
        k = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : (parts[1] == "Inv" ? 3 : 0))
        (k == 0 || a < 1 || b < 0) && continue
        info[snm] = (k, a, b)
        nI0 = max(nI0, a)
        nT0 = max(nT0, b)
    end
    NI = nI0
    NT = nT0
    if NI == 0 || NT == 0
        return Dict{String,Any}("method" => "agent_generated", "variables" => invars, "diagnostics" => Dict{String,Any}("note" => "empty"))
    end
    px = zeros(NI, NT)
    hc = zeros(NI, NT)
    sc = zeros(NI, NT)
    objf = objective_function(model)
    objterms = Tuple{String,Float64}[]
    objconst = Float64(objf.constant)
    for (v, c) in objf.terms
        nmv = name(v)
        push!(objterms, (nmv, Float64(c)))
        r = get(info, nmv, nothing)
        r === nothing && continue
        (r[3] >= 1 && r[3] <= NT) || continue
        if r[1] == 1
            px[r[2], r[3]] += c
        elseif r[1] == 2
            sc[r[2], r[3]] += c
        else
            hc[r[2], r[3]] += c
        end
    end
    d = zeros(NI, NT)
    C = fill(1e15, NT)
    M = fill(Inf, NI, NT)
    for (F, S) in list_of_constraint_types(model)
        F == AffExpr || continue
        sS = string(S)
        ise = occursin("EqualTo", sS)
        isl = occursin("LessThan", sS)
        (ise || isl) || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            fn = co.func
            rhs = (ise ? co.set.value : co.set.upper) - fn.constant
            nx = 0; ny = 0; nv = 0; xi = 0; xt = 0; xc = 0.0; yc = 0.0; same = true
            for (v, c) in fn.terms
                r = get(info, name(v), nothing)
                if r === nothing
                    nv += 1
                elseif r[1] == 1
                    nx += 1
                    if nx == 1
                        xi = r[2]; xt = r[3]; xc = c
                    elseif r[3] != xt
                        same = false
                    end
                elseif r[1] == 2
                    ny += 1; yc = c
                else
                    nv += 1
                end
            end
            (xt >= 1 && xt <= NT) || continue
            if ise && nx == 1 && ny == 0 && abs(xc) > EPS
                d[xi, xt] = rhs / xc
            elseif isl && ny == 0 && nv == 0 && nx >= 1 && same && xc > EPS
                C[xt] = min(C[xt], rhs / xc)
            elseif isl && nx == 1 && ny == 1 && xc > EPS
                M[xi, xt] = -yc / xc
            end
        end
    end
    HP = zeros(NI, NT + 1)
    for i in 1:NI, t in 1:NT
        HP[i, t + 1] = HP[i, t] + hc[i, t]
    end
    function objval(vars)
        s = objconst
        for (nmv, c) in objterms
            s += c * get(vars, nmv, 0.0)
        end
        return s
    end
    function repair!(xm, ld, a, b)
        guard = 0
        for tt in b:-1:a
            excess = ld[tt] - C[tt]
            while excess > 1e-7
                guard += 1
                guard > 2000000 && return false
                tt == a && return false
                s1 = 0
                for s in (tt - 1):-1:a
                    if C[s] - ld[s] > 1e-7
                        s1 = s
                        break
                    end
                end
                s1 == 0 && return false
                bi = 0; bs = 0; bm = Inf; bamt = 0.0
                for i in 1:NI
                    xv = xm[i, tt]
                    xv > EPS || continue
                    s2 = 0
                    for u in (tt - 1):-1:a
                        if xm[i, u] > EPS && C[u] - ld[u] > 1e-7
                            s2 = u
                            break
                        end
                    end
                    for cand in 1:2
                        s = cand == 1 ? s1 : s2
                        s == 0 && continue
                        (cand == 2 && s2 == s1) && continue
                        amt = min(xv, excess, C[s] - ld[s])
                        amt > 1e-9 || continue
                        full = amt >= xv - 1e-9
                        if full
                            amt = xv
                        end
                        cst = amt * ((HP[i, tt] - HP[i, s]) + px[i, s] - px[i, tt]) + (xm[i, s] > EPS ? 0.0 : sc[i, s]) - (full ? sc[i, tt] : 0.0)
                        m = cst / amt
                        if m < bm
                            bm = m; bi = i; bs = s; bamt = amt
                        end
                    end
                end
                bi == 0 && return false
                xm[bi, tt] -= bamt
                if xm[bi, tt] < EPS
                    xm[bi, tt] = 0.0
                end
                xm[bi, bs] += bamt
                ld[tt] -= bamt
                ld[bs] += bamt
                excess -= bamt
            end
        end
        return true
    end
    function feasx(xm)
        for t in 1:NT
            ld = 0.0
            for i in 1:NI
                xm[i, t] < -1e-9 && return false
                ld += xm[i, t]
            end
            ld > C[t] + 1e-6 && return false
        end
        for i in 1:NI
            inv = 0.0
            for t in 1:NT
                inv += xm[i, t] - d[i, t]
                inv < -1e-6 && return false
                xm[i, t] > M[i, t] + 1e-6 && return false
            end
            abs(inv) > 1e-6 && return false
        end
        return true
    end
    function buildvars(xm)
        InvL = zeros(NI, NT + 1)
        for i in 1:NI, t in 1:NT
            InvL[i, t + 1] = InvL[i, t] + xm[i, t] - d[i, t]
        end
        vars = Dict{String,Float64}()
        for nm in vnames
            snm = String(nm)
            r = get(info, snm, nothing)
            v = 0.0
            if r === nothing
                vr = variable_by_name(model, snm)
                if vr !== nothing
                    if has_lower_bound(vr)
                        v = max(v, lower_bound(vr))
                    end
                    if has_upper_bound(vr)
                        v = min(v, upper_bound(vr))
                    end
                    if is_binary(vr) || is_integer(vr)
                        v = round(v)
                    end
                end
            elseif r[1] == 1
                if r[3] >= 1 && r[3] <= NT
                    v = xm[r[2], r[3]]
                    if v < EPS
                        v = 0.0
                    end
                end
            elseif r[1] == 2
                if r[3] >= 1 && r[3] <= NT && xm[r[2], r[3]] > EPS
                    v = 1.0
                end
            else
                if r[3] >= 0 && r[3] <= NT
                    v = InvL[r[2], r[3] + 1]
                    if v < 1e-9
                        v = 0.0
                    end
                end
            end
            vars[snm] = v
        end
        return vars
    end
    x = zeros(NI, NT)
    for (nm, r) in info
        if r[1] == 1 && r[3] >= 1 && r[3] <= NT
            v = get(invars, nm, 0.0)
            x[r[2], r[3]] = v > EPS ? v : 0.0
        end
    end
    objin = objval(invars)
    if !feasx(x)
        return Dict{String,Any}("method" => "agent_generated", "variables" => invars, "diagnostics" => Dict{String,Any}("note" => "input_not_parsed"))
    end
    Inv = zeros(NI, NT + 1)
    load = zeros(NT)
    function recompute!()
        for i in 1:NI, t in 1:NT
            Inv[i, t + 1] = Inv[i, t] + x[i, t] - d[i, t]
        end
        for t in 1:NT
            s_ = 0.0
            for i in 1:NI
                s_ += x[i, t]
            end
            load[t] = s_
        end
    end
    recompute!()
    R = zeros(NT)
    dn = zeros(NT)
    f = zeros(NT + 1)
    pred = zeros(Int, NT + 1)
    xs = zeros(NI, NT)
    sfac = ones(NI)
    function wcost(a, b)
        tot = 0.0
        for i in 1:NI
            inv = Inv[i, a]
            for tt in a:b
                xv = x[i, tt]
                inv += xv - d[i, tt]
                inv < -1e-6 && return Inf
                tot += px[i, tt] * xv + hc[i, tt] * inv + (xv > EPS ? sc[i, tt] : 0.0)
            end
            abs(inv - Inv[i, b + 1]) > 1e-6 && return Inf
        end
        return tot
    end
    function totcost()
        s = 0.0
        for i in 1:NI, t in 1:NT
            xv = x[i, t]
            s += px[i, t] * xv + hc[i, t] * Inv[i, t + 1] + (xv > EPS ? sc[i, t] : 0.0)
        end
        return s
    end
    function plan_item!(i, a, b, capmode, pert)
        Wn = b - a + 1
        rest = Inv[i, a]
        for k in 1:Wn
            dv = d[i, a + k - 1]
            if rest > 0.0
                u = min(rest, dv)
                dv -= u
                rest -= u
            end
            dn[k] = dv
        end
        dn[Wn] += max(0.0, Inv[i, b + 1] - rest)
        fs = pert ? sfac[i] : 1.0
        f[1] = 0.0
        for k in 1:Wn
            f[k + 1] = Inf
            pred[k + 1] = 0
        end
        for j in 1:Wn
            fj = f[j]
            fj == Inf && continue
            tj = a + j - 1
            Q = 0.0
            hold = 0.0
            for k in j:Wn
                tk = a + k - 1
                Q += dn[k]
                hold += dn[k] * (HP[i, tk] - HP[i, tj])
                c = 0.0
                if Q > EPS
                    if capmode && Q > R[tj] + 1e-9
                        break
                    end
                    c = sc[i, tj] * fs + px[i, tj] * Q + hold
                end
                v = fj + c
                if v < f[k + 1]
                    f[k + 1] = v
                    pred[k + 1] = j
                end
            end
        end
        f[Wn + 1] == Inf && return false
        k = Wn
        while k >= 1
            j = pred[k + 1]
            j < 1 && return false
            Q = 0.0
            for u in j:k
                Q += dn[u]
            end
            x[i, a + j - 1] = Q > EPS ? Q : 0.0
            k = j - 1
        end
        return true
    end
    function try_nbhd(a, b, S, force)
        old = force ? 0.0 : wcost(a, b)
        for tt in a:b, i in 1:NI
            xs[i, tt] = x[i, tt]
        end
        for tt in a:b
            r = C[tt] - load[tt]
            for i in S
                r += x[i, tt]
            end
            R[tt] = r
        end
        for i in S, tt in a:b
            x[i, tt] = 0.0
        end
        for i in S
            if !plan_item!(i, a, b, true, force)
                for tt in a:b
                    x[i, tt] = 0.0
                end
                plan_item!(i, a, b, false, force)
            end
            for tt in a:b
                R[tt] -= x[i, tt]
            end
        end
        for tt in a:b
            s_ = 0.0
            for i in 1:NI
                s_ += x[i, tt]
            end
            load[tt] = s_
        end
        if repair!(x, load, a, b)
            nw = wcost(a, b)
            if nw < Inf && (force || nw < old - 1e-6)
                for i in 1:NI, tt in a:b
                    Inv[i, tt + 1] = Inv[i, tt] + x[i, tt] - d[i, tt]
                end
                return true
            end
        end
        for tt in a:b, i in 1:NI
            x[i, tt] = xs[i, tt]
        end
        for tt in a:b
            s_ = 0.0
            for i in 1:NI
                s_ += x[i, tt]
            end
            load[tt] = s_
        end
        return false
    end
    order = sortperm([sum(sc[i, :]) for i in 1:NI], rev=true)
    Gs = unique([1, min(3, NI), min(8, NI), NI])
    passno = Ref(0)
    nimp = Ref(0)
    nevals = Ref(0)
    function lsearch!(lo, hi, W0, Wmx)
        span = hi - lo + 1
        W = min(span, W0)
        Wmax = min(span, Wmx)
        anyimp = false
        while true
            time() > deadline && return anyimp
            round_imp = false
            for G in Gs
                passno[] += 1
                off = (passno[] * 7) % NI
                ord = Int[order[mod(k - 1 + off, NI) + 1] for k in 1:NI]
                step = max(1, div(W, 2))
                a = lo
                while true
                    b = min(hi, a + W - 1)
                    g0 = 1
                    while g0 <= NI
                        time() > deadline && return (anyimp || round_imp)
                        S = ord[g0:min(NI, g0 + G - 1)]
                        nevals[] += 1
                        if try_nbhd(a, b, S, false)
                            round_imp = true
                            nimp[] += 1
                        end
                        g0 += G
                    end
                    b >= hi && break
                    a += step
                end
            end
            anyimp = anyimp || round_imp
            if !round_imp
                W >= Wmax && return anyimp
                W = min(Wmax, W + 4)
            end
        end
    end
    lsearch!(1, NT, 8, NT)
    xbest = copy(x)
    bestc = totcost()
    c_after_ls = bestc
    rs = Ref(UInt64(0x9E3779B97F4A7C15))
    function rnd()
        rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Float64(rs[] >> 11) / 9007199254740992.0
    end
    rint(n) = min(n, 1 + floor(Int, rnd() * n))
    pool = collect(1:NI)
    iters = 0
    nbest = 0
    nobest = 0
    while time() < deadline
        iters += 1
        Wp = 3 + rint(14)
        a = rint(NT)
        b = min(NT, a + Wp - 1)
        if b - a + 1 < 3
            a = max(1, b - 2)
        end
        k = rint(min(NI, 6))
        for j in 1:k
            jj = j - 1 + rint(NI - j + 1)
            tmp = pool[j]; pool[j] = pool[jj]; pool[jj] = tmp
        end
        S = pool[1:k]
        for i in S
            sfac[i] = rnd() < 0.5 ? (0.1 + 0.5 * rnd()) : (1.5 + 2.0 * rnd())
        end
        ok = try_nbhd(a, b, S, true)
        for i in S
            sfac[i] = 1.0
        end
        ok || continue
        lo = max(1, a - 12)
        hi = min(NT, b + 12)
        lsearch!(lo, hi, 6, 24)
        curc = totcost()
        if curc < bestc - 1e-6
            bestc = curc
            xbest .= x
            nbest += 1
            nobest = 0
        else
            nobest += 1
            if curc > bestc * 1.002 || nobest % 25 == 0
                x .= xbest
                recompute!()
            end
        end
    end
    x .= xbest
    if feasx(x)
        vv = buildvars(x)
        ov = objval(vv)
        if ov < objin - 1e-6
            return Dict{String,Any}("method" => "agent_generated", "variables" => vv, "diagnostics" => Dict{String,Any}("n_evals" => nevals[], "n_improve" => nimp[], "obj_in" => objin, "obj_ls" => c_after_ls, "obj_out" => ov, "ils_iters" => iters, "ils_best" => nbest))
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => invars, "diagnostics" => Dict{String,Any}("n_evals" => nevals[], "n_improve" => nimp[], "obj_in" => objin, "ils_iters" => iters))
end