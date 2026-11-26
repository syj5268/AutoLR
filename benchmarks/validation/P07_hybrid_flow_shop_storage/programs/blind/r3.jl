function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    Bud = 30.0
    try
        Bud = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
    end
    rdead = t0 + max(0.05, 0.25 * Bud)
    model = lr.original.model
    vnames = String[string(v) for v in lr.original.variable_names]
    nameset = Set{String}(vnames)
    T = 0; n = 0; nb = 0
    for nm in vnames
        ps = split(nm, '_')
        if length(ps) == 3 && (ps[1] == "x" || ps[1] == "y" || ps[1] == "z")
            a = tryparse(Int, ps[2]); t = tryparse(Int, ps[3])
            if a === nothing || t === nothing
                continue
            end
            T = max(T, t + 1)
            if ps[1] == "x"
                n = max(n, a)
            else
                nb = max(nb, a)
            end
        elseif length(ps) == 2 && ps[1] == "Tard"
            a = tryparse(Int, ps[2])
            if a !== nothing
                nb = max(nb, a)
            end
        end
    end
    rhs = Dict{String,Float64}()
    for rec0 in lr.original.constraint_data
        rec = rec0 isa Pair ? rec0.second : rec0
        try
            rhs[string(rec.name)] = Float64(rec.rhs)
        catch
        end
    end
    rho = zeros(Int, nb); bk = zeros(Float64, nb)
    c7rows = Any[]
    for (FF, SS) in list_of_constraint_types(model)
        FF <: GenericAffExpr || continue
        for cref in all_constraints(model, FF, SS)
            nm = name(cref)
            isrel = startswith(nm, "c7_") || startswith(nm, "c10_") || startswith(nm, "c11_") || startswith(nm, "c12_") || startswith(nm, "c14_")
            isrel || continue
            if !haskey(rhs, nm)
                try
                    rhs[nm] = Float64(normalized_rhs(cref))
                catch
                end
            end
            if startswith(nm, "c7_")
                push!(c7rows, cref)
            end
            is11 = startswith(nm, "c11_"); is12 = startswith(nm, "c12_")
            if is11 || is12
                f = constraint_object(cref).func
                for (v, c) in f.terms
                    vn = name(v)
                    if is12 && startswith(vn, "y_")
                        ps = split(vn, '_')
                        if length(ps) == 3 && ps[3] == "0"
                            k = tryparse(Int, ps[2])
                            if k !== nothing && 1 <= k <= nb && c != 0
                                rho[k] += 1
                            end
                        end
                    elseif is11 && startswith(vn, "z_")
                        ps = split(vn, '_')
                        if length(ps) == 3
                            k = tryparse(Int, ps[2])
                            if k !== nothing && 1 <= k <= nb
                                bk[k] = max(bk[k], Float64(c))
                            end
                        end
                    end
                end
            end
        end
    end
    p = zeros(Int, n)
    members = [Int[] for _ in 1:nb]
    for (nm, r) in rhs
        startswith(nm, "c10_") || continue
        ps = split(nm, '_')
        length(ps) == 3 || continue
        k = tryparse(Int, ps[2]); i = tryparse(Int, ps[3])
        (k === nothing || i === nothing) && continue
        (1 <= k <= nb && 1 <= i <= n) || continue
        push!(members[k], i)
        p[i] = max(p[i], round(Int, r))
    end
    for k in 1:nb
        sort!(members[k]); unique!(members[k])
    end
    inb = falses(n)
    for k in 1:nb, i in members[k]
        inb[i] = true
    end
    orphans = Int[i for i in 1:n if !inb[i] && ("x_$(i)_0" in nameset)]
    if !isempty(orphans)
        cnt = zeros(Int, n)
        for cref in c7rows
            for (v, c) in constraint_object(cref).func.terms
                vn = name(v)
                if startswith(vn, "x_")
                    ps = split(vn, '_')
                    if length(ps) == 3 && ps[3] == "0"
                        i = tryparse(Int, ps[2])
                        if i !== nothing && 1 <= i <= n && c != 0
                            cnt[i] += 1
                        end
                    end
                end
            end
        end
        for i in orphans
            p[i] = max(1, cnt[i])
        end
    end
    for i in 1:n
        if p[i] < 1
            p[i] = 1
        end
    end
    for k in 1:nb
        if rho[k] < 1
            rho[k] = 1
        end
    end
    m1t = Float64[get(rhs, "c7_$(t)", Inf) for t in 0:T-1]
    m2t = Float64[get(rhs, "c12_$(t)", Inf) for t in 0:T-1]
    Omt = Float64[get(rhs, "c11_$(t)", Inf) for t in 0:T-1]
    r14 = Float64[get(rhs, "c14_$(k)", 0.0) for k in 1:nb]
    dd = Float64[rho[k] - r14[k] for k in 1:nb]
    w = zeros(Float64, nb)
    objf = objective_function(model)
    for (v, c) in objf.terms
        vn = name(v)
        if startswith(vn, "Tard_")
            k = tryparse(Int, vn[6:end])
            if k !== nothing && 1 <= k <= nb
                w[k] = Float64(c)
            end
        end
    end
    m1min = 1e9
    for t in 1:T
        if isfinite(m1t[t])
            m1min = min(m1min, m1t[t])
        end
    end
    m1min = m1min >= 1e9 ? 1.0 : max(1.0, m1min)
    sumP = zeros(Float64, nb)
    for k in 1:nb, i in members[k]
        sumP[k] += p[i]
    end
    jobsorted = [sort(members[k], by = i -> (-p[i], i)) for k in 1:nb]
    maxp = zeros(Int, nb)
    for k in 1:nb, i in members[k]
        maxp[k] = max(maxp[k], p[i])
    end
    minw = Inf
    for k in 1:nb
        if w[k] > 0
            minw = min(minw, w[k])
        end
    end
    isfinite(minw) || (minw = 1.0)
    epsw = 1e-7 * minw / max(1, nb * max(T, 1))
    c0 = 0.0
    try
        c0 = Float64(objf.constant)
    catch
    end
    newstate() = (use1 = zeros(Int, T), use2 = zeros(Int, T), stor = zeros(Float64, T), s = fill(-1, n), Y = fill(-1, nb), Sk = fill(-1, nb))
    cpstate(a) = (use1 = copy(a.use1), use2 = copy(a.use2), stor = copy(a.stor), s = copy(a.s), Y = copy(a.Y), Sk = copy(a.Sk))
    function addjob!(S, i, st)
        for tt in st:min(st + p[i] - 1, T - 1)
            S.use1[tt + 1] += 1
        end
        S.s[i] = st
    end
    function remjob!(S, i)
        st = S.s[i]
        if st >= 0
            for tt in st:min(st + p[i] - 1, T - 1)
                S.use1[tt + 1] -= 1
            end
        end
        S.s[i] = -1
    end
    function addb2!(S, k, Yv, Sb)
        e = min(Yv + rho[k] - 1, T - 1)
        for tt in Yv:e
            S.use2[tt + 1] += 1
        end
        if Sb >= 0
            for tt in Sb:e
                S.stor[tt + 1] += bk[k]
            end
        end
        S.Y[k] = Yv; S.Sk[k] = Sb
    end
    function remb!(S, k)
        Yv = S.Y[k]
        if Yv >= 0
            e = min(Yv + rho[k] - 1, T - 1)
            for tt in Yv:e
                S.use2[tt + 1] -= 1
            end
            Sb = S.Sk[k]
            if Sb >= 0
                for tt in Sb:e
                    S.stor[tt + 1] -= bk[k]
                end
            end
        end
        S.Y[k] = -1; S.Sk[k] = -1
        for i in members[k]
            remjob!(S, i)
        end
    end
    function m2viol(S, k, Yv)
        for tt in Yv:min(Yv + rho[k] - 1, T - 1)
            if S.use2[tt + 1] + 1 > m2t[tt + 1] + 1e-9
                return tt
            end
        end
        return -1
    end
    function storviol(S, k, Sb, Yv)
        Sb < 0 && return -1
        for tt in Sb:min(Yv + rho[k] - 1, T - 1)
            if S.stor[tt + 1] + bk[k] > Omt[tt + 1] + 1e-9
                return tt
            end
        end
        return -1
    end
    function earliest1(S, pj, L, lim)
        st = L
        while st + pj <= lim
            good = true
            for tt in st:(st + pj - 1)
                if S.use1[tt + 1] + 1 > m1t[tt + 1] + 1e-9
                    good = false; st = tt + 1; break
                end
            end
            good && return st
        end
        return -1
    end
    function latest1(S, pj, L, Yv)
        st = Yv - pj
        while st >= L
            good = true
            for tt in (st + pj - 1):-1:st
                if S.use1[tt + 1] + 1 > m1t[tt + 1] + 1e-9
                    good = false; st = tt - pj; break
                end
            end
            good && return st
        end
        return -1
    end
    function ins_fwd!(S, k, L0, Y0)
        L = L0
        js = jobsorted[k]
        while L <= T - 1
            ok = true
            for i in js
                st = earliest1(S, p[i], L, T - 1)
                if st < 0
                    ok = false; break
                end
                addjob!(S, i, st)
            end
            if !ok
                for i in js
                    remjob!(S, i)
                end
                return false
            end
            Cb = isempty(js) ? L : 0
            Sb = -1
            for i in js
                Cb = max(Cb, S.s[i] + p[i])
                Sb = Sb < 0 ? S.s[i] : min(Sb, S.s[i])
            end
            yy = max(Cb, Y0)
            Yf = -1
            while yy <= T - 1
                v = m2viol(S, k, yy)
                if v < 0
                    Yf = yy; break
                end
                yy = v + 1
            end
            if Yf < 0
                for i in js
                    remjob!(S, i)
                end
                return false
            end
            v = storviol(S, k, Sb, Yf)
            if v >= 0
                for i in js
                    remjob!(S, i)
                end
                L = max(L + 1, v + 1)
                continue
            end
            addb2!(S, k, Yf, Sb)
            return true
        end
        return false
    end
    function ins_bwd!(S, k, L0, Y0, Ymax)
        js = jobsorted[k]
        Yv = max(Y0, L0 + maxp[k])
        ylim = min(Ymax, T - 1)
        while Yv <= ylim
            v = m2viol(S, k, Yv)
            if v >= 0
                Yv = v + 1; continue
            end
            ok = true
            for i in js
                st = latest1(S, p[i], L0, Yv)
                if st < 0
                    ok = false; break
                end
                addjob!(S, i, st)
            end
            if !ok
                for i in js
                    remjob!(S, i)
                end
                Yv += 1; continue
            end
            Sb = -1
            for i in js
                Sb = Sb < 0 ? S.s[i] : min(Sb, S.s[i])
            end
            v2 = storviol(S, k, Sb, Yv)
            if v2 >= 0
                for i in js
                    remjob!(S, i)
                end
                Yv += 1; continue
            end
            addb2!(S, k, Yv, Sb)
            return true
        end
        return false
    end
    function ins_hyb!(S, k, L0, Y0)
        okf = ins_fwd!(S, k, L0, Y0)
        Yf = -1; Sbf = -1; sf = Int[]
        if okf
            Yf = S.Y[k]; Sbf = S.Sk[k]; sf = Int[S.s[i] for i in members[k]]
            remb!(S, k)
        end
        okb = ins_bwd!(S, k, L0, Y0, okf ? Yf : T - 1)
        if okb
            if !okf || S.Y[k] < Yf || S.Sk[k] >= Sbf
                return true
            end
            remb!(S, k)
        end
        if okf
            for (j, i) in enumerate(members[k])
                addjob!(S, i, sf[j])
            end
            addb2!(S, k, Yf, Sbf)
            return true
        end
        return false
    end
    function objS(Yv)
        o = 0.0
        for k in 1:nb
            o += w[k] * max(0.0, Yv[k] + r14[k])
        end
        return o
    end
    keyS(S) = objS(S.Y) + epsw * sum(S.Y; init = 0)
    function compact!(S)
        for pass in 1:4
            changed = false
            ord = sort(collect(1:nb), by = k -> (S.Y[k], k))
            for k in ord
                oldY = S.Y[k]; oldSb = S.Sk[k]
                olds = Int[S.s[i] for i in members[k]]
                remb!(S, k)
                ok = ins_hyb!(S, k, 0, 0)
                if ok && (S.Y[k] < oldY || (S.Y[k] == oldY && S.Sk[k] > oldSb))
                    changed = true
                else
                    ok && remb!(S, k)
                    for (j, i) in enumerate(members[k])
                        addjob!(S, i, olds[j])
                    end
                    addb2!(S, k, oldY, oldSb)
                end
            end
            changed || break
        end
        return S
    end
    function decode(order::Vector{Int}, md::Int)
        S = newstate()
        prevEnd = 0
        for k in order
            ok = false
            if md == 1
                ok = ins_fwd!(S, k, 0, 0)
            elseif md == 2
                ok = ins_fwd!(S, k, prevEnd, prevEnd)
            elseif md == 3
                ok = ins_bwd!(S, k, 0, 0, T - 1)
            else
                ok = ins_hyb!(S, k, 0, 0)
            end
            ok || return nothing
            prevEnd = S.Y[k] + rho[k]
        end
        for i in orphans
            st = earliest1(S, p[i], 0, T)
            st < 0 && return nothing
            addjob!(S, i, st)
        end
        return S
    end
    function verify(sv::Vector{Int}, Yv::Vector{Int})
        u1 = zeros(Int, T); u2 = zeros(Int, T); so = zeros(Float64, T)
        for i in 1:n
            (sv[i] < 0 || sv[i] > T - 1) && return false
            for tt in sv[i]:min(sv[i] + p[i] - 1, T - 1)
                u1[tt + 1] += 1
            end
        end
        for k in 1:nb
            (Yv[k] < 0 || Yv[k] > T - 1) && return false
            Sb = -1
            for i in members[k]
                sv[i] + p[i] <= Yv[k] || return false
                Sb = Sb < 0 ? sv[i] : min(Sb, sv[i])
            end
            e = min(Yv[k] + rho[k] - 1, T - 1)
            for tt in Yv[k]:e
                u2[tt + 1] += 1
            end
            if Sb >= 0
                for tt in Sb:e
                    so[tt + 1] += bk[k]
                end
            end
        end
        for t in 1:T
            u1[t] > m1t[t] + 1e-9 && return false
            u2[t] > m2t[t] + 1e-9 && return false
            so[t] > Omt[t] + 1e-6 && return false
        end
        return true
    end
    function buildvars(S)
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for i in 1:n
            if S.s[i] >= 0
                nmk = "x_$(i)_$(S.s[i])"
                if haskey(vals, nmk)
                    vals[nmk] = 1.0
                end
            end
        end
        for k in 1:nb
            nmk = "y_$(k)_$(S.Y[k])"
            if haskey(vals, nmk)
                vals[nmk] = 1.0
            end
            Sb = -1
            for i in members[k]
                Sb = Sb < 0 ? S.s[i] : min(Sb, S.s[i])
            end
            if Sb >= 0
                for t in Sb:(T - 1)
                    nmz = "z_$(k)_$(t)"
                    if haskey(vals, nmz)
                        vals[nmz] = 1.0
                    end
                end
            end
            nmt = "Tard_$(k)"
            if haskey(vals, nmt)
                vals[nmt] = max(0.0, S.Y[k] + r14[k])
            end
        end
        return vals
    end
    function nextperm!(a::Vector{Int})
        m = length(a)
        i = m - 1
        while i >= 1 && a[i] >= a[i + 1]
            i -= 1
        end
        i < 1 && return false
        j = m
        while a[j] <= a[i]
            j -= 1
        end
        a[i], a[j] = a[j], a[i]
        reverse!(a, i + 1, m)
        return true
    end
    bas = collect(1:nb)
    o1 = sort(bas, by = k -> (dd[k] - rho[k], -w[k], k))
    o2 = sort(bas, by = k -> (dd[k], k))
    o3 = sort(bas, by = k -> (rho[k], k))
    o4 = sort(bas, by = k -> ((dd[k] - rho[k] - sumP[k] / m1min) / max(w[k], 1e-9), k))
    olist = [o1, o2, o3, o4]
    best = nothing
    bestk = Inf
    besto = copy(o1)
    ndec = 0
    for o in olist
        for md in (4, 1, 3, 2)
            S = decode(o, md)
            ndec += 1
            S === nothing && continue
            compact!(S)
            kk = keyS(S)
            if kk < bestk - 1e-12 && verify(S.s, S.Y)
                best = S; bestk = kk; besto = copy(o)
            end
        end
    end
    if nb >= 2 && nb <= 8
        perm = collect(1:nb)
        base = copy(o1)
        while time() < rdead
            o = base[perm]
            for md in (4, 1, 3)
                S = decode(o, md)
                ndec += 1
                S === nothing && continue
                compact!(S)
                kk = keyS(S)
                if kk < bestk - 1e-12 && verify(S.s, S.Y)
                    best = S; bestk = kk; besto = copy(o)
                end
            end
            nextperm!(perm) || break
        end
    elseif nb > 8
        curo = copy(besto); curk = bestk
        improved = true
        while improved && time() < rdead
            improved = false
            a = 1
            while a <= nb && !improved && time() < rdead
                for c in 1:nb
                    c == a && continue
                    cand = copy(curo)
                    el = cand[a]
                    deleteat!(cand, a)
                    insert!(cand, c, el)
                    S = decode(cand, 4)
                    ndec += 1
                    S === nothing && continue
                    compact!(S)
                    kk = keyS(S)
                    if kk < curk - 1e-12
                        curo = cand; curk = kk
                        if kk < bestk - 1e-12 && verify(S.s, S.Y)
                            best = S; bestk = kk; besto = copy(cand)
                        end
                        improved = true
                        break
                    end
                end
                a += 1
            end
        end
    end
    if best === nothing
        for o in olist
            for sh in 0:max(nb - 1, 0)
                oo = [o[mod(j - 1 + sh, nb) + 1] for j in 1:nb]
                S = decode(oo, 2)
                if S !== nothing && verify(S.s, S.Y)
                    best = S
                    break
                end
            end
            best === nothing || break
        end
    end
    if best === nothing
        error("batch decoder found no feasible schedule")
    end
    vals = buildvars(best)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("obj" => objS(best.Y) + c0, "decodes" => ndec, "time" => time() - t0))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    Bud = 30.0
    try
        Bud = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
    end
    deadline = t0 + max(0.05, min(0.85 * Bud, Bud - 2.0))
    model = lr.original.model
    vnames = String[string(v) for v in lr.original.variable_names]
    nameset = Set{String}(vnames)
    T = 0; n = 0; nb = 0
    for nm in vnames
        ps = split(nm, '_')
        if length(ps) == 3 && (ps[1] == "x" || ps[1] == "y" || ps[1] == "z")
            a = tryparse(Int, ps[2]); t = tryparse(Int, ps[3])
            if a === nothing || t === nothing
                continue
            end
            T = max(T, t + 1)
            if ps[1] == "x"
                n = max(n, a)
            else
                nb = max(nb, a)
            end
        elseif length(ps) == 2 && ps[1] == "Tard"
            a = tryparse(Int, ps[2])
            if a !== nothing
                nb = max(nb, a)
            end
        end
    end
    rhs = Dict{String,Float64}()
    for rec0 in lr.original.constraint_data
        rec = rec0 isa Pair ? rec0.second : rec0
        try
            rhs[string(rec.name)] = Float64(rec.rhs)
        catch
        end
    end
    rho = zeros(Int, nb); bk = zeros(Float64, nb)
    c7rows = Any[]
    for (FF, SS) in list_of_constraint_types(model)
        FF <: GenericAffExpr || continue
        for cref in all_constraints(model, FF, SS)
            nm = name(cref)
            isrel = startswith(nm, "c7_") || startswith(nm, "c10_") || startswith(nm, "c11_") || startswith(nm, "c12_") || startswith(nm, "c14_")
            isrel || continue
            if !haskey(rhs, nm)
                try
                    rhs[nm] = Float64(normalized_rhs(cref))
                catch
                end
            end
            if startswith(nm, "c7_")
                push!(c7rows, cref)
            end
            is11 = startswith(nm, "c11_"); is12 = startswith(nm, "c12_")
            if is11 || is12
                f = constraint_object(cref).func
                for (v, c) in f.terms
                    vn = name(v)
                    if is12 && startswith(vn, "y_")
                        ps = split(vn, '_')
                        if length(ps) == 3 && ps[3] == "0"
                            k = tryparse(Int, ps[2])
                            if k !== nothing && 1 <= k <= nb && c != 0
                                rho[k] += 1
                            end
                        end
                    elseif is11 && startswith(vn, "z_")
                        ps = split(vn, '_')
                        if length(ps) == 3
                            k = tryparse(Int, ps[2])
                            if k !== nothing && 1 <= k <= nb
                                bk[k] = max(bk[k], Float64(c))
                            end
                        end
                    end
                end
            end
        end
    end
    p = zeros(Int, n)
    members = [Int[] for _ in 1:nb]
    for (nm, r) in rhs
        startswith(nm, "c10_") || continue
        ps = split(nm, '_')
        length(ps) == 3 || continue
        k = tryparse(Int, ps[2]); i = tryparse(Int, ps[3])
        (k === nothing || i === nothing) && continue
        (1 <= k <= nb && 1 <= i <= n) || continue
        push!(members[k], i)
        p[i] = max(p[i], round(Int, r))
    end
    for k in 1:nb
        sort!(members[k]); unique!(members[k])
    end
    inb = falses(n)
    for k in 1:nb, i in members[k]
        inb[i] = true
    end
    orphans = Int[i for i in 1:n if !inb[i] && ("x_$(i)_0" in nameset)]
    if !isempty(orphans)
        cnt = zeros(Int, n)
        for cref in c7rows
            for (v, c) in constraint_object(cref).func.terms
                vn = name(v)
                if startswith(vn, "x_")
                    ps = split(vn, '_')
                    if length(ps) == 3 && ps[3] == "0"
                        i = tryparse(Int, ps[2])
                        if i !== nothing && 1 <= i <= n && c != 0
                            cnt[i] += 1
                        end
                    end
                end
            end
        end
        for i in orphans
            p[i] = max(1, cnt[i])
        end
    end
    for i in 1:n
        if p[i] < 1
            p[i] = 1
        end
    end
    for k in 1:nb
        if rho[k] < 1
            rho[k] = 1
        end
    end
    m1t = Float64[get(rhs, "c7_$(t)", Inf) for t in 0:T-1]
    m2t = Float64[get(rhs, "c12_$(t)", Inf) for t in 0:T-1]
    Omt = Float64[get(rhs, "c11_$(t)", Inf) for t in 0:T-1]
    r14 = Float64[get(rhs, "c14_$(k)", 0.0) for k in 1:nb]
    dd = Float64[rho[k] - r14[k] for k in 1:nb]
    w = zeros(Float64, nb)
    objf = objective_function(model)
    for (v, c) in objf.terms
        vn = name(v)
        if startswith(vn, "Tard_")
            k = tryparse(Int, vn[6:end])
            if k !== nothing && 1 <= k <= nb
                w[k] = Float64(c)
            end
        end
    end
    m1min = 1e9
    for t in 1:T
        if isfinite(m1t[t])
            m1min = min(m1min, m1t[t])
        end
    end
    m1min = m1min >= 1e9 ? 1.0 : max(1.0, m1min)
    sumP = zeros(Float64, nb)
    for k in 1:nb, i in members[k]
        sumP[k] += p[i]
    end
    jobsorted = [sort(members[k], by = i -> (-p[i], i)) for k in 1:nb]
    maxp = zeros(Int, nb)
    for k in 1:nb, i in members[k]
        maxp[k] = max(maxp[k], p[i])
    end
    minw = Inf
    for k in 1:nb
        if w[k] > 0
            minw = min(minw, w[k])
        end
    end
    isfinite(minw) || (minw = 1.0)
    epsw = 1e-7 * minw / max(1, nb * max(T, 1))
    c0 = 0.0
    try
        c0 = Float64(objf.constant)
    catch
    end
    newstate() = (use1 = zeros(Int, T), use2 = zeros(Int, T), stor = zeros(Float64, T), s = fill(-1, n), Y = fill(-1, nb), Sk = fill(-1, nb))
    cpstate(a) = (use1 = copy(a.use1), use2 = copy(a.use2), stor = copy(a.stor), s = copy(a.s), Y = copy(a.Y), Sk = copy(a.Sk))
    function addjob!(S, i, st)
        for tt in st:min(st + p[i] - 1, T - 1)
            S.use1[tt + 1] += 1
        end
        S.s[i] = st
    end
    function remjob!(S, i)
        st = S.s[i]
        if st >= 0
            for tt in st:min(st + p[i] - 1, T - 1)
                S.use1[tt + 1] -= 1
            end
        end
        S.s[i] = -1
    end
    function addb2!(S, k, Yv, Sb)
        e = min(Yv + rho[k] - 1, T - 1)
        for tt in Yv:e
            S.use2[tt + 1] += 1
        end
        if Sb >= 0
            for tt in Sb:e
                S.stor[tt + 1] += bk[k]
            end
        end
        S.Y[k] = Yv; S.Sk[k] = Sb
    end
    function remb!(S, k)
        Yv = S.Y[k]
        if Yv >= 0
            e = min(Yv + rho[k] - 1, T - 1)
            for tt in Yv:e
                S.use2[tt + 1] -= 1
            end
            Sb = S.Sk[k]
            if Sb >= 0
                for tt in Sb:e
                    S.stor[tt + 1] -= bk[k]
                end
            end
        end
        S.Y[k] = -1; S.Sk[k] = -1
        for i in members[k]
            remjob!(S, i)
        end
    end
    function m2viol(S, k, Yv)
        for tt in Yv:min(Yv + rho[k] - 1, T - 1)
            if S.use2[tt + 1] + 1 > m2t[tt + 1] + 1e-9
                return tt
            end
        end
        return -1
    end
    function storviol(S, k, Sb, Yv)
        Sb < 0 && return -1
        for tt in Sb:min(Yv + rho[k] - 1, T - 1)
            if S.stor[tt + 1] + bk[k] > Omt[tt + 1] + 1e-9
                return tt
            end
        end
        return -1
    end
    function earliest1(S, pj, L, lim)
        st = L
        while st + pj <= lim
            good = true
            for tt in st:(st + pj - 1)
                if S.use1[tt + 1] + 1 > m1t[tt + 1] + 1e-9
                    good = false; st = tt + 1; break
                end
            end
            good && return st
        end
        return -1
    end
    function latest1(S, pj, L, Yv)
        st = Yv - pj
        while st >= L
            good = true
            for tt in (st + pj - 1):-1:st
                if S.use1[tt + 1] + 1 > m1t[tt + 1] + 1e-9
                    good = false; st = tt - pj; break
                end
            end
            good && return st
        end
        return -1
    end
    function ins_fwdj!(S, k, L0, Y0, js)
        L = L0
        while L <= T - 1
            ok = true
            for i in js
                st = earliest1(S, p[i], L, T - 1)
                if st < 0
                    ok = false; break
                end
                addjob!(S, i, st)
            end
            if !ok
                for i in js
                    remjob!(S, i)
                end
                return false
            end
            Cb = isempty(js) ? L : 0
            Sb = -1
            for i in js
                Cb = max(Cb, S.s[i] + p[i])
                Sb = Sb < 0 ? S.s[i] : min(Sb, S.s[i])
            end
            yy = max(Cb, Y0)
            Yf = -1
            while yy <= T - 1
                v = m2viol(S, k, yy)
                if v < 0
                    Yf = yy; break
                end
                yy = v + 1
            end
            if Yf < 0
                for i in js
                    remjob!(S, i)
                end
                return false
            end
            v = storviol(S, k, Sb, Yf)
            if v >= 0
                for i in js
                    remjob!(S, i)
                end
                L = max(L + 1, v + 1)
                continue
            end
            addb2!(S, k, Yf, Sb)
            return true
        end
        return false
    end
    function ins_bwdj!(S, k, L0, Y0, Ymax, js)
        Yv = max(Y0, L0 + maxp[k])
        ylim = min(Ymax, T - 1)
        while Yv <= ylim
            v = m2viol(S, k, Yv)
            if v >= 0
                Yv = v + 1; continue
            end
            ok = true
            for i in js
                st = latest1(S, p[i], L0, Yv)
                if st < 0
                    ok = false; break
                end
                addjob!(S, i, st)
            end
            if !ok
                for i in js
                    remjob!(S, i)
                end
                Yv += 1; continue
            end
            Sb = -1
            for i in js
                Sb = Sb < 0 ? S.s[i] : min(Sb, S.s[i])
            end
            v2 = storviol(S, k, Sb, Yv)
            if v2 >= 0
                for i in js
                    remjob!(S, i)
                end
                Yv += 1; continue
            end
            addb2!(S, k, Yv, Sb)
            return true
        end
        return false
    end
    function ins_hybj!(S, k, L0, Y0, js)
        okf = ins_fwdj!(S, k, L0, Y0, js)
        Yf = -1; Sbf = -1; sf = Int[]
        if okf
            Yf = S.Y[k]; Sbf = S.Sk[k]; sf = Int[S.s[i] for i in members[k]]
            remb!(S, k)
        end
        okb = ins_bwdj!(S, k, L0, Y0, okf ? Yf : T - 1, js)
        if okb
            if !okf || S.Y[k] < Yf || S.Sk[k] >= Sbf
                return true
            end
            remb!(S, k)
        end
        if okf
            for (j, i) in enumerate(members[k])
                addjob!(S, i, sf[j])
            end
            addb2!(S, k, Yf, Sbf)
            return true
        end
        return false
    end
    ins_fwd!(S, k, L0, Y0) = ins_fwdj!(S, k, L0, Y0, jobsorted[k])
    ins_bwd!(S, k, L0, Y0, Ymax) = ins_bwdj!(S, k, L0, Y0, Ymax, jobsorted[k])
    ins_hyb!(S, k, L0, Y0) = ins_hybj!(S, k, L0, Y0, jobsorted[k])
    function objS(Yv)
        o = 0.0
        for k in 1:nb
            o += w[k] * max(0.0, Yv[k] + r14[k])
        end
        return o
    end
    keyS(S) = objS(S.Y) + epsw * sum(S.Y; init = 0)
    function compact!(S, np)
        for pass in 1:np
            changed = false
            ord = sort(collect(1:nb), by = k -> (S.Y[k], k))
            for k in ord
                oldY = S.Y[k]; oldSb = S.Sk[k]
                olds = Int[S.s[i] for i in members[k]]
                remb!(S, k)
                ok = ins_hyb!(S, k, 0, 0)
                if ok && (S.Y[k] < oldY || (S.Y[k] == oldY && S.Sk[k] > oldSb))
                    changed = true
                else
                    ok && remb!(S, k)
                    for (j, i) in enumerate(members[k])
                        addjob!(S, i, olds[j])
                    end
                    addb2!(S, k, oldY, oldSb)
                end
            end
            changed || break
        end
        return S
    end
    function decode(order::Vector{Int}, md::Int)
        S = newstate()
        prevEnd = 0
        for k in order
            ok = false
            if md == 1
                ok = ins_fwd!(S, k, 0, 0)
            elseif md == 2
                ok = ins_fwd!(S, k, prevEnd, prevEnd)
            elseif md == 3
                ok = ins_bwd!(S, k, 0, 0, T - 1)
            else
                ok = ins_hyb!(S, k, 0, 0)
            end
            ok || return nothing
            prevEnd = S.Y[k] + rho[k]
        end
        for i in orphans
            st = earliest1(S, p[i], 0, T)
            st < 0 && return nothing
            addjob!(S, i, st)
        end
        return S
    end
    function verify(sv::Vector{Int}, Yv::Vector{Int})
        u1 = zeros(Int, T); u2 = zeros(Int, T); so = zeros(Float64, T)
        for i in 1:n
            (sv[i] < 0 || sv[i] > T - 1) && return false
            for tt in sv[i]:min(sv[i] + p[i] - 1, T - 1)
                u1[tt + 1] += 1
            end
        end
        for k in 1:nb
            (Yv[k] < 0 || Yv[k] > T - 1) && return false
            Sb = -1
            for i in members[k]
                sv[i] + p[i] <= Yv[k] || return false
                Sb = Sb < 0 ? sv[i] : min(Sb, sv[i])
            end
            e = min(Yv[k] + rho[k] - 1, T - 1)
            for tt in Yv[k]:e
                u2[tt + 1] += 1
            end
            if Sb >= 0
                for tt in Sb:e
                    so[tt + 1] += bk[k]
                end
            end
        end
        for t in 1:T
            u1[t] > m1t[t] + 1e-9 && return false
            u2[t] > m2t[t] + 1e-9 && return false
            so[t] > Omt[t] + 1e-6 && return false
        end
        return true
    end
    function buildvars(S)
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for i in 1:n
            if S.s[i] >= 0
                nmk = "x_$(i)_$(S.s[i])"
                if haskey(vals, nmk)
                    vals[nmk] = 1.0
                end
            end
        end
        for k in 1:nb
            nmk = "y_$(k)_$(S.Y[k])"
            if haskey(vals, nmk)
                vals[nmk] = 1.0
            end
            Sb = -1
            for i in members[k]
                Sb = Sb < 0 ? S.s[i] : min(Sb, S.s[i])
            end
            if Sb >= 0
                for t in Sb:(T - 1)
                    nmz = "z_$(k)_$(t)"
                    if haskey(vals, nmz)
                        vals[nmz] = 1.0
                    end
                end
            end
            nmt = "Tard_$(k)"
            if haskey(vals, nmt)
                vals[nmt] = max(0.0, S.Y[k] + r14[k])
            end
        end
        return vals
    end
    function retinput(dg)
        vals = Dict{String,Float64}()
        for (kk, vv) in feasible_solution
            vals[string(kk)] = Float64(vv)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => dg)
    end
    obj_in = c0
    for (v, c) in objf.terms
        obj_in += Float64(c) * Float64(get(feasible_solution, name(v), 0.0))
    end
    sp = fill(-1, n); Yp = fill(-1, nb)
    for (kk, vv) in feasible_solution
        nm = string(kk)
        Float64(vv) > 0.5 || continue
        if startswith(nm, "x_") || startswith(nm, "y_")
            ps = split(nm, '_')
            length(ps) == 3 || continue
            a = tryparse(Int, ps[2]); t = tryparse(Int, ps[3])
            (a === nothing || t === nothing) && continue
            if ps[1] == "x" && 1 <= a <= n
                sp[a] = t
            elseif ps[1] == "y" && 1 <= a <= nb
                Yp[a] = t
            end
        end
    end
    S0 = nothing
    if all(x -> x >= 0, sp) && all(x -> x >= 0, Yp) && verify(sp, Yp)
        Sx0 = newstate()
        for i in 1:n
            addjob!(Sx0, i, sp[i])
        end
        for k in 1:nb
            Sb0 = -1
            for i in members[k]
                Sb0 = Sb0 < 0 ? sp[i] : min(Sb0, sp[i])
            end
            addb2!(Sx0, k, Yp[k], Sb0)
        end
        S0 = Sx0
    end
    bas = collect(1:nb)
    o1 = sort(bas, by = k -> (dd[k] - rho[k], -w[k], k))
    o2 = sort(bas, by = k -> (dd[k], k))
    o3 = sort(bas, by = k -> (rho[k], k))
    o4 = sort(bas, by = k -> ((dd[k] - rho[k] - sumP[k] / m1min) / max(w[k], 1e-9), k))
    if S0 === nothing
        bk0 = Inf
        for o in (o1, o2, o3, o4)
            for md in (4, 1, 2)
                Sd = decode(o, md)
                Sd === nothing && continue
                compact!(Sd, 4)
                kk = keyS(Sd)
                if kk < bk0
                    bk0 = kk; S0 = Sd
                end
            end
        end
    end
    if S0 === nothing || nb == 0
        return retinput(Dict{String,Any}("improved" => false, "obj_in" => obj_in))
    end
    rsr = Ref(UInt64(0x9E3779B97F4A7C15))
    function rnd(m::Int)
        rsr[] = rsr[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rsr[] >> 33) % UInt64(max(m, 1)))
    end
    rndf() = rnd(1000000) / 1000000.0
    dstep = max(2, div(T, 15))
    function lns(Sst, until)
        lcur = cpstate(Sst)
        compact!(lcur, 4)
        lcurk = keyS(lcur)
        lbest = cpstate(lcur)
        lbestk = lcurk
        lnoimp = 0; lits = 0; lres = 0
        llim = 150 + 30 * nb
        lR = Int[]
        ltl = Int[]
        while time() < until
            lits += 1
            lS = cpstate(lcur)
            lq = 1 + rnd(min(4, nb))
            empty!(lR)
            if rnd(10) < 7
                empty!(ltl)
                for k in 1:nb
                    if lcur.Y[k] + r14[k] > 1e-9
                        push!(ltl, k)
                    end
                end
                isempty(ltl) || push!(lR, ltl[1 + rnd(length(ltl))])
            end
            lguard = 0
            while length(lR) < lq && lguard < 200
                lguard += 1
                kq = 1 + rnd(nb)
                (kq in lR) || push!(lR, kq)
            end
            for j in length(lR):-1:2
                jj = 1 + rnd(j)
                lR[j], lR[jj] = lR[jj], lR[j]
            end
            for k in lR
                remb!(lS, k)
            end
            lok = true
            for k in lR
                lmd = rnd(10)
                if lmd <= 4
                    lok = ins_hyb!(lS, k, 0, 0)
                elseif lmd <= 6
                    lok = ins_fwd!(lS, k, 0, 0)
                elseif lmd == 7
                    lok = ins_bwd!(lS, k, 0, 0, T - 1)
                else
                    ltgt = max(0, round(Int, dd[k]) - rho[k])
                    lok = ins_hyb!(lS, k, 0, ltgt)
                    lok || (lok = ins_hyb!(lS, k, 0, 0))
                end
                lok || break
            end
            if lok
                compact!(lS, 4)
                lks = keyS(lS)
                if lks <= lcurk + 1e-12 || (lks <= lcurk + 0.03 * max(lbestk, 1e-6) && rnd(100) < 3)
                    lcur = lS; lcurk = lks
                end
            end
            if lcurk < lbestk - 1e-12
                lbest = cpstate(lcur); lbestk = lcurk; lnoimp = 0
            else
                lnoimp += 1
            end
            if lnoimp >= llim
                lnoimp = 0
                lres += 1
                if lres % 3 == 0
                    lo = collect(1:nb)
                    for j in nb:-1:2
                        jj = 1 + rnd(j)
                        lo[j], lo[jj] = lo[jj], lo[j]
                    end
                    lSr = decode(lo, 4)
                    if lSr !== nothing
                        compact!(lSr, 4)
                        lcur = lSr; lcurk = keyS(lSr)
                    else
                        lcur = cpstate(lbest); lcurk = lbestk
                    end
                else
                    lcur = cpstate(lbest); lcurk = lbestk
                end
            end
        end
        return lbest, lbestk, lits
    end
    gcopy(gg) = (ord = copy(gg.ord), gm = copy(gg.gm), gr = copy(gg.gr), gy = copy(gg.gy), gj = [copy(vq) for vq in gg.gj])
    gmake(oq, mval) = (ord = copy(oq), gm = fill(mval, nb), gr = zeros(Int, nb), gy = zeros(Int, nb), gj = [copy(jobsorted[kq]) for kq in 1:nb])
    function gdecode(gg)
        dS = newstate()
        for dk in gg.ord
            djs = gg.gj[dk]
            dL = gg.gr[dk]; dY = gg.gy[dk]; dm = gg.gm[dk]
            dok = false
            if dm == 1
                dok = ins_fwdj!(dS, dk, dL, dY, djs)
            elseif dm == 2
                dok = ins_bwdj!(dS, dk, dL, dY, T - 1, djs)
            else
                dok = ins_hybj!(dS, dk, dL, dY, djs)
            end
            if !dok
                dok = ins_hybj!(dS, dk, 0, 0, djs)
            end
            dok || return nothing
        end
        for i in orphans
            st0 = earliest1(dS, p[i], 0, T)
            st0 < 0 && return nothing
            addjob!(dS, i, st0)
        end
        return dS
    end
    function geval(gg)
        gS = gdecode(gg)
        gS === nothing && return (nothing, Inf)
        compact!(gS, 2)
        return (gS, keyS(gS))
    end
    function gmutate!(gg)
        mr = rnd(100)
        if nb >= 2 && mr < 25
            ma = 1 + rnd(nb); mc = 1 + rnd(nb)
            if ma == mc
                mc = ma == nb ? 1 : ma + 1
            end
            gg.ord[ma], gg.ord[mc] = gg.ord[mc], gg.ord[ma]
        elseif nb >= 2 && mr < 45
            ma = 1 + rnd(nb); mc = 1 + rnd(nb)
            mel = gg.ord[ma]
            deleteat!(gg.ord, ma)
            insert!(gg.ord, mc, mel)
        elseif mr < 55
            mk = 1 + rnd(nb)
            gg.gm[mk] = 1 + rnd(3)
        elseif mr < 70
            mk = 1 + rnd(nb)
            if rnd(3) == 0
                gg.gr[mk] = 0
            else
                mdl = 1 + rnd(dstep)
                gg.gr[mk] = clamp(gg.gr[mk] + (rnd(2) == 0 ? mdl : -mdl), 0, T - 1)
            end
        elseif mr < 82
            mk = 1 + rnd(nb)
            mu = rnd(3)
            if mu == 0
                gg.gy[mk] = 0
            elseif mu == 1
                gg.gy[mk] = clamp(round(Int, dd[mk]) - rho[mk], 0, T - 1)
            else
                mdl = 1 + rnd(dstep)
                gg.gy[mk] = clamp(gg.gy[mk] + (rnd(2) == 0 ? mdl : -mdl), 0, T - 1)
            end
        else
            mk = 1 + rnd(nb)
            mvv = gg.gj[mk]
            if length(mvv) >= 2
                ma = 1 + rnd(length(mvv)); mc = 1 + rnd(length(mvv))
                mvv[ma], mvv[mc] = mvv[mc], mvv[ma]
            end
        end
        return gg
    end
    tnow = time()
    span = max(0.0, deadline - tnow)
    tA = tnow + 0.3 * span
    tB = tnow + 0.8 * span
    bestAll, bestAllk, it1 = lns(S0, tA)
    sait = 0
    ordY = sort(collect(1:nb), by = q -> (bestAll.Y[q], q))
    ordS = sort(collect(1:nb), by = q -> (bestAll.Sk[q], q))
    seedlist = [ordY, ordS, o1, o2, o3, o4]
    sacur = nothing
    sacurk = Inf
    for sd in seedlist
        for mv in (3, 1, 2)
            time() < tB || break
            gs = gmake(sd, mv)
            Ss, kss = geval(gs)
            Ss === nothing && continue
            if kss < sacurk
                sacur = gs; sacurk = kss
            end
            if kss < bestAllk - 1e-12
                bestAll = cpstate(Ss); bestAllk = kss
            end
        end
    end
    if sacur !== nothing
        sabest = gcopy(sacur); sabestk = sacurk
        T0s = max(0.02 * sacurk, 0.3 * minw)
        T1s = max(0.0005 * sacurk, 0.005 * minw)
        tS = time()
        sanoimp = 0
        while true
            tc = time()
            tc < tB || break
            sait += 1
            gnew = gcopy(sacur)
            gmutate!(gnew)
            if rnd(4) == 0
                gmutate!(gnew)
            end
            Sn, ksn = geval(gnew)
            sanoimp += 1
            if Sn !== nothing
                frac = clamp((tc - tS) / max(tB - tS, 1e-6), 0.0, 1.0)
                tmp = T0s * (T1s / T0s)^frac
                if ksn <= sacurk + 1e-12 || rndf() < exp(-(ksn - sacurk) / tmp)
                    sacur = gnew; sacurk = ksn
                    if ksn < sabestk - 1e-12
                        sabest = gcopy(gnew); sabestk = ksn; sanoimp = 0
                    end
                    if ksn < bestAllk - 1e-12
                        bestAll = cpstate(Sn); bestAllk = ksn
                    end
                end
            end
            if sanoimp > 1500 + 100 * nb
                sacur = gcopy(sabest); sacurk = sabestk; sanoimp = 0
            end
        end
    end
    it3 = 0
    if time() < deadline - 0.01
        b3, b3k, it3 = lns(bestAll, deadline)
        if b3k < bestAllk - 1e-12
            bestAll = b3; bestAllk = b3k
        end
    end
    bobj = objS(bestAll.Y) + c0
    if bobj < obj_in - 1e-9 && verify(bestAll.s, bestAll.Y)
        outvals = buildvars(bestAll)
        return Dict{String,Any}("method" => "agent_generated", "variables" => outvals, "diagnostics" => Dict{String,Any}("improved" => true, "obj" => bobj, "obj_in" => obj_in, "lns1" => it1, "sa" => sait, "lns2" => it3))
    end
    return retinput(Dict{String,Any}("improved" => false, "obj_in" => obj_in, "lns1" => it1, "sa" => sait, "lns2" => it3))
end
