function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    model = lr.original.model
    vnames = lr.original.variable_names
    vset = Set{String}(vnames)
    ncount = 0
    while ("s_" * string(ncount + 1)) in vset
        ncount += 1
    end
    NN = ncount
    if NN == 0
        return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(nm => 0.0 for nm in vnames), "diagnostics" => Dict{String,Any}("note" => "no_nodes"))
    end
    kk = zeros(Int, NN)
    for i in 1:NN
        cnt = 0
        while ("b_" * string(i) * "_" * string(cnt + 1)) in vset
            cnt += 1
        end
        kk[i] = max(cnt, 1)
    end
    Lc = 0
    sv1 = variable_by_name(model, "s_1")
    if sv1 !== nothing && has_upper_bound(sv1)
        Lc = round(Int, upper_bound(sv1)) + 1
    end
    if Lc <= 0
        for cd in lr.original.constraint_data
            if string(cd.name) == "c1b_1"
                Lc = round(Int, cd.rhs)
            end
        end
    end
    if Lc <= 0
        Lc = maximum(kk)
    end
    LL = Lc
    partial = any(nm -> startswith(nm, "cond1_"), vnames)
    T = [zeros(kk[i]) for i in 1:NN]
    Ssrc = zeros(NN); Ssnk = zeros(NN); Scc = zeros(NN, NN)
    for (Ft, St) in list_of_constraint_types(model)
        Ft <: GenericAffExpr || continue
        for cref in all_constraints(model, Ft, St)
            cn = name(cref)
            isc3 = startswith(cn, "c3_")
            isc5 = startswith(cn, "c5_")
            (isc3 || isc5) || continue
            fobj = constraint_object(cref).func
            for (var, coef) in fobj.terms
                parts = split(name(var), "_")
                length(parts) == 3 || continue
                ua = tryparse(Int, parts[2]); vb = tryparse(Int, parts[3])
                (ua === nothing || vb === nothing) && continue
                if isc3 && parts[1] == "b"
                    if 1 <= ua <= NN && 1 <= vb <= kk[ua]
                        T[ua][vb] = abs(coef)
                    end
                elseif isc5 && parts[1] == "d"
                    if ua == 0 && 1 <= vb <= NN
                        Ssrc[vb] = abs(coef)
                    elseif vb == NN + 1 && 1 <= ua <= NN
                        Ssnk[ua] = abs(coef)
                    elseif 1 <= ua <= NN && 1 <= vb <= NN && ua != vb
                        Scc[ua, vb] = abs(coef)
                    end
                end
            end
        end
    end
    N = 2 * NN + 2
    cap = zeros(N, N); Fl = zeros(N, N)
    par = zeros(Int, N); que = zeros(Int, N)
    EPS = 1e-9
    function maxflow!(s, jl)
        fill!(cap, 0.0); fill!(Fl, 0.0)
        src = 1; snk = N
        for i in 1:NN
            ei = s[i] + jl[i]
            cap[1 + i, 1 + NN + i] = T[i][jl[i]]
            if s[i] == 0
                cap[src, 1 + i] = Ssrc[i]
            end
            if ei == LL
                cap[1 + NN + i, snk] = Ssnk[i]
            end
            for j in 1:NN
                j == i && continue
                ej = s[j] + jl[j]
                okk = partial ? (s[j] <= ei && ej >= ei + 1) : (s[j] == ei)
                if okk
                    cap[1 + NN + i, 1 + j] = Scc[i, j]
                end
            end
        end
        total = 0.0
        while true
            fill!(par, 0); par[src] = src
            hd = 1; tl = 1; que[1] = src
            while hd <= tl && par[snk] == 0
                u = que[hd]; hd += 1
                for v in 1:N
                    if par[v] == 0 && cap[u, v] - Fl[u, v] > EPS
                        par[v] = u; tl += 1; que[tl] = v
                    end
                end
            end
            par[snk] == 0 && break
            delta = Inf; w = snk
            while w != src
                u = par[w]; delta = min(delta, cap[u, w] - Fl[u, w]); w = u
            end
            w = snk
            while w != src
                u = par[w]; Fl[u, w] += delta; Fl[w, u] -= delta; w = u
            end
            total += delta
        end
        return total
    end
    function setv!(dd, key, x)
        if haskey(dd, key)
            dd[key] = x
        end
        return nothing
    end
    function build(s, jl)
        fv = maxflow!(s, jl)
        vd = Dict{String,Float64}(nm => 0.0 for nm in vnames)
        for i in 1:NN
            ei = s[i] + jl[i]
            setv!(vd, "s_$(i)", Float64(s[i]))
            for j in 1:kk[i]
                setv!(vd, "b_$(i)_$(j)", j == jl[i] ? 1.0 : 0.0)
            end
            if s[i] == 0
                setv!(vd, "d_0_$(i)", 1.0)
                setv!(vd, "f_0_$(i)", max(Fl[1, 1 + i], 0.0))
            end
            if ei == LL
                setv!(vd, "d_$(i)_$(NN + 1)", 1.0)
                setv!(vd, "f_$(i)_$(NN + 1)", max(Fl[1 + NN + i, N], 0.0))
            end
            for j in 1:NN
                j == i && continue
                ej = s[j] + jl[j]
                cnd1 = s[j] <= ei
                cnd2 = ej >= ei + 1
                dd = false
                if partial
                    setv!(vd, "cond1_$(i)_$(j)", cnd1 ? 1.0 : 0.0)
                    setv!(vd, "cond2_$(i)_$(j)", cnd2 ? 1.0 : 0.0)
                    dd = cnd1 && cnd2
                else
                    dd = s[j] == ei
                end
                if dd
                    setv!(vd, "d_$(i)_$(j)", 1.0)
                    setv!(vd, "f_$(i)_$(j)", max(Fl[1 + NN + i, 1 + j], 0.0))
                end
            end
        end
        return vd, fv
    end
    function numval(dct, key)
        if dct isa AbstractDict && haskey(dct, key)
            x = dct[key]
            if x isa Real
                y = Float64(x)
                return isfinite(y) ? y : nothing
            end
        end
        return nothing
    end
    agg = get(raw_data, "aggregate_primal", nothing)
    aggv = agg isa AbstractDict ? get(agg, "variables", nothing) : nothing
    rawv = get(raw_data, "variables", nothing)
    sP = zeros(Int, NN); jP = ones(Int, NN)
    nsrc_agg = 0
    for i in 1:NN
        kmax = max(1, min(kk[i], LL))
        svv = numval(aggv, "s_$(i)")
        if svv === nothing
            svv = numval(rawv, "s_$(i)")
        else
            nsrc_agg += 1
        end
        if svv === nothing
            svv = 0.0
        end
        bestj = 1; bestsc = -Inf
        for j in 1:kmax
            a = numval(aggv, "b_$(i)_$(j)"); r = numval(rawv, "b_$(i)_$(j)")
            sc = (a === nothing ? 0.0 : a) + 1e-6 * (r === nothing ? 0.0 : r)
            if sc > bestsc + 1e-12
                bestsc = sc; bestj = j
            end
        end
        si = clamp(round(Int, svv), 0, max(LL - 1, 0))
        if si + bestj > LL
            si = max(LL - bestj, 0)
        end
        sP[i] = si; jP[i] = bestj
    end
    rvals, rflow = build(sP, jP)
    return Dict{String,Any}("method" => "agent_generated", "variables" => rvals, "diagnostics" => Dict{String,Any}("flow" => rflow, "n_nodes" => NN, "L" => LL, "agg_s_used" => nsrc_agg))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bv = get(primal_cfg, "max_runtime_sec", nothing)
    if bv isa Real && isfinite(Float64(bv))
        budget = Float64(bv)
    end
    deadline = t0 + max(0.0, 0.85 * budget - 0.3)
    model = lr.original.model
    vnames = lr.original.variable_names
    vset = Set{String}(vnames)
    fs = Dict{String,Float64}()
    for (kn, x) in feasible_solution
        fs[string(kn)] = x isa Real ? Float64(x) : 0.0
    end
    for nm in vnames
        if !haskey(fs, nm)
            fs[nm] = 0.0
        end
    end
    function passthrough(note)
        return Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("note" => note))
    end
    ncount = 0
    while ("s_" * string(ncount + 1)) in vset
        ncount += 1
    end
    NN = ncount
    NN == 0 && return passthrough("no_nodes")
    kk = zeros(Int, NN)
    for i in 1:NN
        cnt = 0
        while ("b_" * string(i) * "_" * string(cnt + 1)) in vset
            cnt += 1
        end
        kk[i] = max(cnt, 1)
    end
    Lc = 0
    sv1 = variable_by_name(model, "s_1")
    if sv1 !== nothing && has_upper_bound(sv1)
        Lc = round(Int, upper_bound(sv1)) + 1
    end
    if Lc <= 0
        for cd in lr.original.constraint_data
            if string(cd.name) == "c1b_1"
                Lc = round(Int, cd.rhs)
            end
        end
    end
    if Lc <= 0
        Lc = maximum(kk)
    end
    LL = Lc
    partial = any(nm -> startswith(nm, "cond1_"), vnames)
    T = [zeros(kk[i]) for i in 1:NN]
    Ssrc = zeros(NN); Ssnk = zeros(NN); Scc = zeros(NN, NN)
    for (Ft, St) in list_of_constraint_types(model)
        Ft <: GenericAffExpr || continue
        for cref in all_constraints(model, Ft, St)
            cn = name(cref)
            isc3 = startswith(cn, "c3_")
            isc5 = startswith(cn, "c5_")
            (isc3 || isc5) || continue
            fobj = constraint_object(cref).func
            for (var, coef) in fobj.terms
                parts = split(name(var), "_")
                length(parts) == 3 || continue
                ua = tryparse(Int, parts[2]); vb = tryparse(Int, parts[3])
                (ua === nothing || vb === nothing) && continue
                if isc3 && parts[1] == "b"
                    if 1 <= ua <= NN && 1 <= vb <= kk[ua]
                        T[ua][vb] = abs(coef)
                    end
                elseif isc5 && parts[1] == "d"
                    if ua == 0 && 1 <= vb <= NN
                        Ssrc[vb] = abs(coef)
                    elseif vb == NN + 1 && 1 <= ua <= NN
                        Ssnk[ua] = abs(coef)
                    elseif 1 <= ua <= NN && 1 <= vb <= NN && ua != vb
                        Scc[ua, vb] = abs(coef)
                    end
                end
            end
        end
    end
    N = 2 * NN + 2
    cap = zeros(N, N); Fl = zeros(N, N)
    par = zeros(Int, N); que = zeros(Int, N)
    vis = falses(N); vis2 = falses(N)
    EPS = 1e-9
    function maxflow!(s, jl)
        fill!(cap, 0.0); fill!(Fl, 0.0)
        src = 1; snk = N
        for i in 1:NN
            ei = s[i] + jl[i]
            cap[1 + i, 1 + NN + i] = T[i][jl[i]]
            if s[i] == 0
                cap[src, 1 + i] = Ssrc[i]
            end
            if ei == LL
                cap[1 + NN + i, snk] = Ssnk[i]
            end
            for j in 1:NN
                j == i && continue
                ej = s[j] + jl[j]
                okk = partial ? (s[j] <= ei && ej >= ei + 1) : (s[j] == ei)
                if okk
                    cap[1 + NN + i, 1 + j] = Scc[i, j]
                end
            end
        end
        total = 0.0
        while true
            fill!(par, 0); par[src] = src
            hd = 1; tl = 1; que[1] = src
            while hd <= tl && par[snk] == 0
                u = que[hd]; hd += 1
                for v in 1:N
                    if par[v] == 0 && cap[u, v] - Fl[u, v] > EPS
                        par[v] = u; tl += 1; que[tl] = v
                    end
                end
            end
            par[snk] == 0 && break
            delta = Inf; w = snk
            while w != src
                u = par[w]; delta = min(delta, cap[u, w] - Fl[u, w]); w = u
            end
            w = snk
            while w != src
                u = par[w]; Fl[u, w] += delta; Fl[w, u] -= delta; w = u
            end
            total += delta
        end
        return total
    end
    function setv!(dd, key, x)
        if haskey(dd, key)
            dd[key] = x
        end
        return nothing
    end
    function build(s, jl)
        fv = maxflow!(s, jl)
        vd = Dict{String,Float64}(nm => 0.0 for nm in vnames)
        for i in 1:NN
            ei = s[i] + jl[i]
            setv!(vd, "s_$(i)", Float64(s[i]))
            for j in 1:kk[i]
                setv!(vd, "b_$(i)_$(j)", j == jl[i] ? 1.0 : 0.0)
            end
            if s[i] == 0
                setv!(vd, "d_0_$(i)", 1.0)
                setv!(vd, "f_0_$(i)", max(Fl[1, 1 + i], 0.0))
            end
            if ei == LL
                setv!(vd, "d_$(i)_$(NN + 1)", 1.0)
                setv!(vd, "f_$(i)_$(NN + 1)", max(Fl[1 + NN + i, N], 0.0))
            end
            for j in 1:NN
                j == i && continue
                ej = s[j] + jl[j]
                cnd1 = s[j] <= ei
                cnd2 = ej >= ei + 1
                dd = false
                if partial
                    setv!(vd, "cond1_$(i)_$(j)", cnd1 ? 1.0 : 0.0)
                    setv!(vd, "cond2_$(i)_$(j)", cnd2 ? 1.0 : 0.0)
                    dd = cnd1 && cnd2
                else
                    dd = s[j] == ei
                end
                if dd
                    setv!(vd, "d_$(i)_$(j)", 1.0)
                    setv!(vd, "f_$(i)_$(j)", max(Fl[1 + NN + i, 1 + j], 0.0))
                end
            end
        end
        return vd, fv
    end
    function score(s, jl)
        fl = maxflow!(s, jl)
        fill!(vis, false); vis[1] = true; que[1] = 1; hd = 1; tl = 1
        while hd <= tl
            u = que[hd]; hd += 1
            for v in 1:N
                if !vis[v] && cap[u, v] > EPS
                    vis[v] = true; tl += 1; que[tl] = v
                end
            end
        end
        fill!(vis2, false); vis2[N] = true; que[1] = N; hd = 1; tl = 1
        while hd <= tl
            u = que[hd]; hd += 1
            for v in 1:N
                if !vis2[v] && cap[v, u] > EPS
                    vis2[v] = true; tl += 1; que[tl] = v
                end
            end
        end
        fwd = 0; bwd = LL
        for i in 1:NN
            if vis[1 + NN + i]
                fwd = max(fwd, s[i] + jl[i])
            end
            if vis2[1 + i]
                bwd = min(bwd, s[i])
            end
        end
        return fl, fwd + (LL - bwd)
    end
    function better(fa, ca, fb, cb)
        tol = 1e-7 * max(1.0, abs(fb))
        fa > fb + tol && return true
        return fa >= fb - tol && ca > cb
    end
    function local_search!(s, jl, fcur, ccur, dl)
        cf = fcur; cc = ccur
        improved = true
        cand = Tuple{Int,Int}[]
        while improved && time() < dl
            improved = false
            for i in 1:NN
                time() >= dl && break
                kmax = max(1, min(kk[i], LL))
                si = s[i]; ji = jl[i]; ei = si + ji
                empty!(cand)
                for dlt in (-1, 1, -2, 2, -3, 3, -5, 5)
                    push!(cand, (si + dlt, ji))
                end
                for dj in (-1, 1)
                    push!(cand, (si, ji + dj))
                    push!(cand, (ei - ji - dj, ji + dj))
                end
                for (ns, nj) in cand
                    (nj < 1 || nj > kmax || ns < 0 || ns + nj > LL) && continue
                    (ns == s[i] && nj == jl[i]) && continue
                    os = s[i]; oj = jl[i]
                    s[i] = ns; jl[i] = nj
                    fq, cq = score(s, jl)
                    if better(fq, cq, cf, cc)
                        cf = fq; cc = cq; improved = true
                    else
                        s[i] = os; jl[i] = oj
                    end
                end
            end
            for i in 1:(NN - 1)
                time() >= dl && break
                for m in (i + 1):NN
                    (s[i] == s[m] && jl[i] == jl[m]) && continue
                    (jl[m] <= min(kk[i], LL) && jl[i] <= min(kk[m], LL)) || continue
                    s[i], s[m] = s[m], s[i]; jl[i], jl[m] = jl[m], jl[i]
                    fq, cq = score(s, jl)
                    if better(fq, cq, cf, cc)
                        cf = fq; cc = cq; improved = true
                    else
                        s[i], s[m] = s[m], s[i]; jl[i], jl[m] = jl[m], jl[i]
                    end
                end
            end
        end
        return cf, cc
    end
    rng = Ref{UInt64}(0x9e3779b97f4a7c15)
    function rnd(m::Int)
        rng[] = rng[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        return Int((rng[] >> 33) % UInt64(max(m, 1))) + 1
    end
    function kick!(s, jl)
        nkk = rnd(min(3, NN))
        for _ in 1:nkk
            i = rnd(NN)
            kmax = max(1, min(kk[i], LL))
            tt = rnd(5)
            if tt == 1
                nj = rnd(kmax); jl[i] = nj; s[i] = rnd(max(LL - nj + 1, 1)) - 1
            elseif tt == 2
                s[i] = 0
            elseif tt == 3
                s[i] = max(LL - jl[i], 0)
            elseif tt == 4
                o = rnd(NN)
                s[i] = clamp(s[o] + jl[o], 0, max(LL - jl[i], 0))
            else
                nj = rnd(kmax); jl[i] = nj
                if s[i] + nj > LL
                    s[i] = max(LL - nj, 0)
                end
            end
        end
        return nothing
    end
    given = 0.0
    for i in 1:NN
        given += get(fs, "f_0_$(i)", 0.0)
    end
    s0 = zeros(Int, NN); j0 = ones(Int, NN)
    for i in 1:NN
        kmax = max(1, min(kk[i], LL))
        bjj = 1; bvv = -Inf
        for j in 1:kk[i]
            x = get(fs, "b_$(i)_$(j)", 0.0)
            if x > bvv + 1e-12
                bvv = x; bjj = j
            end
        end
        bjj = min(bjj, kmax)
        sx = get(fs, "s_$(i)", 0.0)
        sii = isfinite(sx) ? clamp(round(Int, sx), 0, max(LL - 1, 0)) : 0
        if sii + bjj > LL
            sii = max(LL - bjj, 0)
        end
        s0[i] = sii; j0[i] = bjj
    end
    curS = copy(s0); curJ = copy(j0)
    f0, c0 = score(curS, curJ)
    f1, c1 = local_search!(curS, curJ, f0, c0, deadline)
    bestS = copy(curS); bestJ = copy(curJ); bestF = f1; bestC = c1
    nkicks = 0
    nimpr = 0
    while time() < deadline
        wS = copy(bestS); wJ = copy(bestJ)
        kick!(wS, wJ)
        fw, cw = score(wS, wJ)
        fw, cw = local_search!(wS, wJ, fw, cw, deadline)
        nkicks += 1
        if better(fw, cw, bestF, bestC)
            bestS = wS; bestJ = wJ; bestF = fw; bestC = cw
            nimpr += 1
        elseif !better(bestF, bestC, fw, cw)
            bestS = wS; bestJ = wJ; bestF = fw; bestC = cw
        end
    end
    fvals, ff = build(bestS, bestJ)
    tolg = 1e-7 * max(1.0, abs(given))
    if ff > given + tolg
        return Dict{String,Any}("method" => "agent_generated", "variables" => fvals, "diagnostics" => Dict{String,Any}("flow" => ff, "given" => given, "kicks" => nkicks, "kick_improvements" => nimpr))
    end
    return passthrough("no_improvement")
end