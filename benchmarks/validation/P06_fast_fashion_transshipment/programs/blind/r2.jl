function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    model = lr.original.model
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    function p058_parse()
        allv = all_variables(model)
        info = Dict{VariableRef,NTuple{4,Int}}()
        nn = 0; npp = 0; nkk = 0
        for v in allv
            parts = split(name(v), '_')
            if length(parts) == 4 && (parts[1] == "x" || parts[1] == "z" || parts[1] == "w")
                pa = tryparse(Int, parts[2]); pb = tryparse(Int, parts[3]); pc = tryparse(Int, parts[4])
                (pa === nothing || pb === nothing || pc === nothing) && continue
                if parts[1] == "x"
                    info[v] = (1, pa + 1, pb + 1, pc + 1)
                    nn = max(nn, pa + 1, pb + 1); npp = max(npp, pc + 1)
                else
                    info[v] = (parts[1] == "z" ? 3 : 4, pa + 1, pb + 1, pc + 1)
                    nn = max(nn, pa + 1); npp = max(npp, pb + 1); nkk = max(nkk, pc + 1)
                end
            elseif length(parts) == 3 && parts[1] == "y"
                pa = tryparse(Int, parts[2]); pb = tryparse(Int, parts[3])
                (pa === nothing || pb === nothing) && continue
                info[v] = (2, pa + 1, pb + 1, 0)
                nn = max(nn, pa + 1, pb + 1)
            end
        end
        ss = zeros(nn, npp, nkk); dd = fill(Inf, nn, npp, nkk)
        AA = fill(Inf, nn); BB = fill(nn, nn)
        zcc = zeros(nn, npp, nkk); wcc = zeros(nn, npp, nkk); xcc = zeros(nn, nn, npp)
        objf = objective_function(model)
        for (v, cf) in objf.terms
            tt = get(info, v, nothing)
            tt === nothing && continue
            if tt[1] == 1
                xcc[tt[2], tt[3], tt[4]] += sgn * cf
            elseif tt[1] == 3
                zcc[tt[2], tt[3], tt[4]] += sgn * cf
            elseif tt[1] == 4
                wcc[tt[2], tt[3], tt[4]] += sgn * cf
            end
        end
        for (F, Sset) in list_of_constraint_types(model)
            if F == AffExpr && (Sset == MOI.EqualTo{Float64} || Sset == MOI.LessThan{Float64})
                iseq = Sset == MOI.EqualTo{Float64}
                for cr in all_constraints(model, F, Sset)
                    co = constraint_object(cr)
                    fn = co.func
                    rhs = MOI.constant(co.set) - fn.constant
                    nx = 0; ny = 0; nz = 0; nw = 0
                    xt = (0, 0, 0, 0); yt = (0, 0, 0, 0); zt = (0, 0, 0, 0); wt = (0, 0, 0, 0)
                    zcoef = 0.0; wcoef = 0.0
                    for (v, cf) in fn.terms
                        tt = get(info, v, nothing)
                        tt === nothing && continue
                        if tt[1] == 1
                            nx += 1; xt = tt
                        elseif tt[1] == 2
                            ny += 1; yt = tt
                        elseif tt[1] == 3
                            nz += 1; zt = tt; zcoef = cf
                        else
                            nw += 1; wt = tt; wcoef = cf
                        end
                    end
                    if iseq
                        if nw == 1 && nz == 0 && ny == 0 && wcoef != 0.0
                            for (v, cf) in fn.terms
                                tt = get(info, v, nothing)
                                if tt !== nothing && tt[1] == 1 && tt[3] == wt[2] && tt[4] == wt[3]
                                    ss[tt[2], wt[3], wt[4]] = -cf / wcoef
                                end
                            end
                        end
                    else
                        if nz == 1 && nx == 0 && ny == 0 && nw == 0 && zcoef > 0.0
                            dd[zt[2], zt[3], zt[4]] = min(dd[zt[2], zt[3], zt[4]], max(rhs / zcoef, 0.0))
                        elseif ny > 0 && nx == 0 && nz == 0 && nw == 0 && rhs < 1e9
                            BB[yt[2]] = min(BB[yt[2]], max(floor(Int, rhs + 1e-9), 0))
                        elseif nx > 0 && ny == 0 && nz == 0 && nw == 0
                            AA[xt[2]] = min(AA[xt[2]], rhs)
                        end
                    end
                end
            elseif F == VariableRef && Sset == MOI.LessThan{Float64}
                for cr in all_constraints(model, F, Sset)
                    co = constraint_object(cr)
                    tt = get(info, co.func, nothing)
                    if tt !== nothing && tt[1] == 3
                        dd[tt[2], tt[3], tt[4]] = min(dd[tt[2], tt[3], tt[4]], max(MOI.constant(co.set), 0.0))
                    end
                end
            end
        end
        SS = zeros(nn, npp)
        for i in 1:nn, p in 1:npp, k in 1:nkk
            SS[i, p] += ss[i, p, k]
        end
        return (allv = allv, info = info, n = nn, np = npp, nk = nkk, s = ss, d = dd, A = AA, B = BB, zc = zcc, wc = wcc, xc = xcc, S = SS)
    end
    P = p058_parse()
    n = P.n; np = P.np; nk = P.nk
    s = P.s; d = P.d; A = P.A; B = P.B; zc = P.zc; wc = P.wc; xc = P.xc; S = P.S
    dest = [i for i in 1:n, p in 1:np]
    W = copy(s)
    load = zeros(n); cnt = zeros(Int, n, n); ndest = zeros(Int, n)
    function rdelta(j, p, i, sg)
        dl = 0.0
        @inbounds for k in 1:nk
            sv = s[i, p, k]
            sv == 0.0 && continue
            old = W[j, p, k]; nw = old + sg * sv
            dl += wc[j, p, k] * sg * sv
            if zc[j, p, k] > 0.0
                dl += zc[j, p, k] * (min(nw, d[j, p, k]) - min(old, d[j, p, k]))
            end
        end
        return dl
    end
    function mdelta(i, p, b)
        a = dest[i, p]
        return rdelta(a, p, i, -1.0) + rdelta(b, p, i, 1.0) + xc[i, b, p] - xc[i, a, p]
    end
    function feas(i, p, b)
        a = dest[i, p]
        a == b && return false
        nl = load[i] - (a != i ? S[i, p] : 0.0) + (b != i ? S[i, p] : 0.0)
        nl <= A[i] + 1e-7 || return false
        if b != i && cnt[i, b] == 0
            nd = ndest[i] - ((a != i && cnt[i, a] == 1) ? 1 : 0) + 1
            nd <= B[i] || return false
        end
        return true
    end
    function apply!(i, p, b)
        a = dest[i, p]
        a == b && return
        @inbounds for k in 1:nk
            W[a, p, k] -= s[i, p, k]; W[b, p, k] += s[i, p, k]
        end
        if a != i
            load[i] -= S[i, p]; cnt[i, a] -= 1
            cnt[i, a] == 0 && (ndest[i] -= 1)
        end
        if b != i
            load[i] += S[i, p]
            cnt[i, b] == 0 && (ndest[i] += 1)
            cnt[i, b] += 1
        end
        dest[i, p] = b
        return
    end
    function p058_build(dst)
        W2 = zeros(n, np, nk); cnt2 = zeros(Int, n, n)
        for i in 1:n, p in 1:np
            j = dst[i, p]
            for k in 1:nk
                W2[j, p, k] += s[i, p, k]
            end
            j != i && (cnt2[i, j] += 1)
        end
        vals = Dict{String,Float64}()
        for v in P.allv
            t = get(P.info, v, nothing)
            val = 0.0
            if t === nothing
                if has_lower_bound(v); val = max(val, lower_bound(v)); end
                if has_upper_bound(v); val = min(val, upper_bound(v)); end
                if is_integer(v) || is_binary(v); val = round(val); end
            elseif t[1] == 1
                val = dst[t[2], t[4]] == t[3] ? 1.0 : 0.0
            elseif t[1] == 2
                val = (t[2] != t[3] && cnt2[t[2], t[3]] > 0) ? 1.0 : 0.0
            elseif t[1] == 3
                val = zc[t[2], t[3], t[4]] > 0.0 ? max(0.0, min(W2[t[2], t[3], t[4]], d[t[2], t[3], t[4]])) : 0.0
            else
                val = W2[t[2], t[3], t[4]]
            end
            vals[name(v)] = val
        end
        for nmv in lr.original.variable_names
            haskey(vals, nmv) || (vals[nmv] = 0.0)
        end
        return vals
    end
    function objdict(vv)
        of = objective_function(model)
        tot = of.constant
        for (v, cf) in of.terms
            tot += cf * get(vv, name(v), 0.0)
        end
        return tot
    end
    bg = fill(-Inf, n, np); bd = zeros(Int, n, np)
    function comp!(i, p)
        bg[i, p] = -Inf; bd[i, p] = 0
        (dest[i, p] != i || S[i, p] <= 0.0) && return
        for b in 1:n
            b == i && continue
            feas(i, p, b) || continue
            g = mdelta(i, p, b)
            if g > bg[i, p]
                bg[i, p] = g; bd[i, p] = b
            end
        end
        return
    end
    for i in 1:n, p in 1:np
        comp!(i, p)
    end
    deadline = t0 + 0.45 * budget
    iters = 0
    while time() < deadline
        best = 1e-7; bi = 0; bp = 0
        for i in 1:n, p in 1:np
            if bg[i, p] > best
                best = bg[i, p]; bi = i; bp = p
            end
        end
        bi == 0 && break
        bb = bd[bi, bp]
        if bb == 0 || !feas(bi, bp, bb)
            comp!(bi, bp)
            continue
        end
        apply!(bi, bp, bb)
        iters += 1
        for i2 in 1:n
            comp!(i2, bp)
        end
        for p2 in 1:np
            comp!(bi, p2)
        end
    end
    vars = p058_build(dest)
    objv = objdict(vars)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("transfers" => iters, "objective" => objv, "n_stores" => n, "n_products" => np))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    model = lr.original.model
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    fsol = Dict{String,Float64}(String(kk) => Float64(vv) for (kk, vv) in feasible_solution)
    function p058_parse()
        allv = all_variables(model)
        info = Dict{VariableRef,NTuple{4,Int}}()
        nn = 0; npp = 0; nkk = 0
        for v in allv
            parts = split(name(v), '_')
            if length(parts) == 4 && (parts[1] == "x" || parts[1] == "z" || parts[1] == "w")
                pa = tryparse(Int, parts[2]); pb = tryparse(Int, parts[3]); pc = tryparse(Int, parts[4])
                (pa === nothing || pb === nothing || pc === nothing) && continue
                if parts[1] == "x"
                    info[v] = (1, pa + 1, pb + 1, pc + 1)
                    nn = max(nn, pa + 1, pb + 1); npp = max(npp, pc + 1)
                else
                    info[v] = (parts[1] == "z" ? 3 : 4, pa + 1, pb + 1, pc + 1)
                    nn = max(nn, pa + 1); npp = max(npp, pb + 1); nkk = max(nkk, pc + 1)
                end
            elseif length(parts) == 3 && parts[1] == "y"
                pa = tryparse(Int, parts[2]); pb = tryparse(Int, parts[3])
                (pa === nothing || pb === nothing) && continue
                info[v] = (2, pa + 1, pb + 1, 0)
                nn = max(nn, pa + 1, pb + 1)
            end
        end
        ss = zeros(nn, npp, nkk); dd = fill(Inf, nn, npp, nkk)
        AA = fill(Inf, nn); BB = fill(nn, nn)
        zcc = zeros(nn, npp, nkk); wcc = zeros(nn, npp, nkk); xcc = zeros(nn, nn, npp)
        objf = objective_function(model)
        for (v, cf) in objf.terms
            tt = get(info, v, nothing)
            tt === nothing && continue
            if tt[1] == 1
                xcc[tt[2], tt[3], tt[4]] += sgn * cf
            elseif tt[1] == 3
                zcc[tt[2], tt[3], tt[4]] += sgn * cf
            elseif tt[1] == 4
                wcc[tt[2], tt[3], tt[4]] += sgn * cf
            end
        end
        for (F, Sset) in list_of_constraint_types(model)
            if F == AffExpr && (Sset == MOI.EqualTo{Float64} || Sset == MOI.LessThan{Float64})
                iseq = Sset == MOI.EqualTo{Float64}
                for cr in all_constraints(model, F, Sset)
                    co = constraint_object(cr)
                    fn = co.func
                    rhs = MOI.constant(co.set) - fn.constant
                    nx = 0; ny = 0; nz = 0; nw = 0
                    xt = (0, 0, 0, 0); yt = (0, 0, 0, 0); zt = (0, 0, 0, 0); wt = (0, 0, 0, 0)
                    zcoef = 0.0; wcoef = 0.0
                    for (v, cf) in fn.terms
                        tt = get(info, v, nothing)
                        tt === nothing && continue
                        if tt[1] == 1
                            nx += 1; xt = tt
                        elseif tt[1] == 2
                            ny += 1; yt = tt
                        elseif tt[1] == 3
                            nz += 1; zt = tt; zcoef = cf
                        else
                            nw += 1; wt = tt; wcoef = cf
                        end
                    end
                    if iseq
                        if nw == 1 && nz == 0 && ny == 0 && wcoef != 0.0
                            for (v, cf) in fn.terms
                                tt = get(info, v, nothing)
                                if tt !== nothing && tt[1] == 1 && tt[3] == wt[2] && tt[4] == wt[3]
                                    ss[tt[2], wt[3], wt[4]] = -cf / wcoef
                                end
                            end
                        end
                    else
                        if nz == 1 && nx == 0 && ny == 0 && nw == 0 && zcoef > 0.0
                            dd[zt[2], zt[3], zt[4]] = min(dd[zt[2], zt[3], zt[4]], max(rhs / zcoef, 0.0))
                        elseif ny > 0 && nx == 0 && nz == 0 && nw == 0 && rhs < 1e9
                            BB[yt[2]] = min(BB[yt[2]], max(floor(Int, rhs + 1e-9), 0))
                        elseif nx > 0 && ny == 0 && nz == 0 && nw == 0
                            AA[xt[2]] = min(AA[xt[2]], rhs)
                        end
                    end
                end
            elseif F == VariableRef && Sset == MOI.LessThan{Float64}
                for cr in all_constraints(model, F, Sset)
                    co = constraint_object(cr)
                    tt = get(info, co.func, nothing)
                    if tt !== nothing && tt[1] == 3
                        dd[tt[2], tt[3], tt[4]] = min(dd[tt[2], tt[3], tt[4]], max(MOI.constant(co.set), 0.0))
                    end
                end
            end
        end
        SS = zeros(nn, npp)
        for i in 1:nn, p in 1:npp, k in 1:nkk
            SS[i, p] += ss[i, p, k]
        end
        return (allv = allv, info = info, n = nn, np = npp, nk = nkk, s = ss, d = dd, A = AA, B = BB, zc = zcc, wc = wcc, xc = xcc, S = SS)
    end
    P = p058_parse()
    n = P.n; np = P.np; nk = P.nk
    s = P.s; d = P.d; A = P.A; B = P.B; zc = P.zc; wc = P.wc; xc = P.xc; S = P.S
    dest = [i for i in 1:n, p in 1:np]
    for (v, tq) in P.info
        if tq[1] == 1 && get(fsol, name(v), 0.0) > 0.5
            dest[tq[2], tq[4]] = tq[3]
        end
    end
    W = zeros(n, np, nk)
    load = zeros(n); cnt = zeros(Int, n, n); ndest = zeros(Int, n)
    function rebuild!()
        fill!(W, 0.0); fill!(load, 0.0); fill!(cnt, 0); fill!(ndest, 0)
        for i in 1:n, p in 1:np
            j = dest[i, p]
            for k in 1:nk
                W[j, p, k] += s[i, p, k]
            end
            if j != i
                load[i] += S[i, p]
                cnt[i, j] == 0 && (ndest[i] += 1)
                cnt[i, j] += 1
            end
        end
        return
    end
    function rdelta(j, p, i, sg)
        dl = 0.0
        @inbounds for k in 1:nk
            sv = s[i, p, k]
            sv == 0.0 && continue
            old = W[j, p, k]; nw = old + sg * sv
            dl += wc[j, p, k] * sg * sv
            if zc[j, p, k] > 0.0
                dl += zc[j, p, k] * (min(nw, d[j, p, k]) - min(old, d[j, p, k]))
            end
        end
        return dl
    end
    function mdelta(i, p, b)
        a = dest[i, p]
        return rdelta(a, p, i, -1.0) + rdelta(b, p, i, 1.0) + xc[i, b, p] - xc[i, a, p]
    end
    function feas(i, p, b)
        a = dest[i, p]
        a == b && return false
        nl = load[i] - (a != i ? S[i, p] : 0.0) + (b != i ? S[i, p] : 0.0)
        nl <= A[i] + 1e-7 || return false
        if b != i && cnt[i, b] == 0
            nd = ndest[i] - ((a != i && cnt[i, a] == 1) ? 1 : 0) + 1
            nd <= B[i] || return false
        end
        return true
    end
    function apply!(i, p, b)
        a = dest[i, p]
        a == b && return
        @inbounds for k in 1:nk
            W[a, p, k] -= s[i, p, k]; W[b, p, k] += s[i, p, k]
        end
        if a != i
            load[i] -= S[i, p]; cnt[i, a] -= 1
            cnt[i, a] == 0 && (ndest[i] -= 1)
        end
        if b != i
            load[i] += S[i, p]
            cnt[i, b] == 0 && (ndest[i] += 1)
            cnt[i, b] += 1
        end
        dest[i, p] = b
        return
    end
    function curobj()
        tot = 0.0
        for j in 1:n, p in 1:np, k in 1:nk
            tot += wc[j, p, k] * W[j, p, k]
            zc[j, p, k] > 0.0 && (tot += zc[j, p, k] * min(W[j, p, k], d[j, p, k]))
        end
        for i in 1:n, p in 1:np
            tot += xc[i, dest[i, p], p]
        end
        return tot
    end
    function p058_build(dst)
        W2 = zeros(n, np, nk); cnt2 = zeros(Int, n, n)
        for i in 1:n, p in 1:np
            j = dst[i, p]
            for k in 1:nk
                W2[j, p, k] += s[i, p, k]
            end
            j != i && (cnt2[i, j] += 1)
        end
        vals = Dict{String,Float64}()
        for v in P.allv
            t = get(P.info, v, nothing)
            val = 0.0
            if t === nothing
                if has_lower_bound(v); val = max(val, lower_bound(v)); end
                if has_upper_bound(v); val = min(val, upper_bound(v)); end
                if is_integer(v) || is_binary(v); val = round(val); end
            elseif t[1] == 1
                val = dst[t[2], t[4]] == t[3] ? 1.0 : 0.0
            elseif t[1] == 2
                val = (t[2] != t[3] && cnt2[t[2], t[3]] > 0) ? 1.0 : 0.0
            elseif t[1] == 3
                val = zc[t[2], t[3], t[4]] > 0.0 ? max(0.0, min(W2[t[2], t[3], t[4]], d[t[2], t[3], t[4]])) : 0.0
            else
                val = W2[t[2], t[3], t[4]]
            end
            vals[name(v)] = val
        end
        for nmv in lr.original.variable_names
            haskey(vals, nmv) || (vals[nmv] = 0.0)
        end
        return vals
    end
    function objdict(vv)
        of = objective_function(model)
        tot = of.constant
        for (v, cf) in of.terms
            tot += cf * get(vv, name(v), 0.0)
        end
        return tot
    end
    function ls!(dl_end)
        improved = true
        while improved
            improved = false
            for i in 1:n
                time() > dl_end && return
                for p in 1:np
                    S[i, p] <= 0.0 && continue
                    for b in 1:n
                        b == dest[i, p] && continue
                        feas(i, p, b) || continue
                        if mdelta(i, p, b) > 1e-7
                            apply!(i, p, b); improved = true
                        end
                    end
                end
                for q in 1:np
                    jq = dest[i, q]
                    (jq == i || S[i, q] <= 0.0) && continue
                    for p in 1:np
                        (p == q || dest[i, p] != i || S[i, p] <= 0.0) && continue
                        load[i] - S[i, q] + S[i, p] <= A[i] + 1e-7 || continue
                        if mdelta(i, p, jq) + mdelta(i, q, i) > 1e-7
                            apply!(i, q, i); apply!(i, p, jq); improved = true
                            break
                        end
                    end
                end
                for a in 1:n
                    (a == i || cnt[i, a] == 0) && continue
                    for b in 1:n
                        (b == i || b == a) && continue
                        cnt[i, a] == 0 && break
                        dsum = 0.0
                        for p in 1:np
                            dest[i, p] == a && (dsum += mdelta(i, p, b))
                        end
                        if dsum > 1e-7
                            for p in 1:np
                                dest[i, p] == a && apply!(i, p, b)
                            end
                            improved = true
                            break
                        end
                    end
                end
            end
        end
        return
    end
    rsr = Ref{UInt64}(UInt64(0x9E3779B97F4A7C15))
    function rndi(m::Int)
        x = rsr[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        rsr[] = x
        return Int((x >> 33) % UInt64(m)) + 1
    end
    function rndf()
        x = rsr[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        rsr[] = x
        return Float64(x >> 11) / 9.007199254740992e15
    end
    gv = zeros(np); ratio = zeros(np); ord = collect(1:np); chosen = falses(np)
    function finddest(i)
        off = rndi(n)
        for tz in 0:(n - 1)
            c2 = (off + tz) % n + 1
            if c2 != i && cnt[i, c2] > 0
                return c2
            end
        end
        return 0
    end
    function calib()
        vals = Float64[]
        for t in 1:6000
            i = rndi(n); p = rndi(np)
            S[i, p] <= 0.0 && continue
            b = rndi(n)
            b == dest[i, p] && continue
            feas(i, p, b) || continue
            dl = mdelta(i, p, b)
            dl < -1e-9 && push!(vals, -dl)
        end
        isempty(vals) && return 1.0
        sort!(vals)
        return max(vals[max(1, ceil(Int, 0.25 * length(vals)))], 1e-3)
    end
    function sa_run!(T0, T1, tend, bestin, bdest)
        cur = curobj()
        bestv = bestin
        tb = time()
        span = max(tend - tb, 1e-3)
        T = T0
        lnr = log(T1 / T0)
        it = 0
        nacc = 0
        while true
            it += 1
            if (it & 255) == 0
                tn = time()
                tn >= tend && break
                T = T0 * exp(lnr * (tn - tb) / span)
            end
            mv = rndi(100)
            i = rndi(n)
            if mv <= 55
                p = rndi(np)
                S[i, p] <= 0.0 && continue
                a = dest[i, p]
                rr = rndi(3)
                b = 0
                if rr == 1
                    b = i
                elseif rr == 2 && ndest[i] > 0
                    b = finddest(i)
                else
                    b = rndi(n)
                end
                (b == 0 || b == a) && continue
                feas(i, p, b) || continue
                dl = mdelta(i, p, b)
                if dl >= 0.0 || rndf() < exp(dl / T)
                    apply!(i, p, b); cur += dl; nacc += 1
                else
                    continue
                end
            elseif mv <= 73
                ndest[i] == 0 && continue
                a = finddest(i)
                a == 0 && continue
                b = rndi(n)
                (b == i || b == a) && continue
                dl = 0.0
                for p in 1:np
                    dest[i, p] == a && (dl += mdelta(i, p, b))
                end
                if dl >= 0.0 || rndf() < exp(dl / T)
                    for p in 1:np
                        dest[i, p] == a && apply!(i, p, b)
                    end
                    cur += dl; nacc += 1
                else
                    continue
                end
            elseif mv <= 92
                ndest[i] == 0 && continue
                q = 0
                off = rndi(np)
                for tz in 0:(np - 1)
                    c2 = (off + tz) % np + 1
                    if dest[i, c2] != i && S[i, c2] > 0.0
                        q = c2; break
                    end
                end
                q == 0 && continue
                jq = dest[i, q]
                p = 0
                off = rndi(np)
                for tz in 0:(np - 1)
                    c2 = (off + tz) % np + 1
                    if dest[i, c2] == i && S[i, c2] > 0.0
                        p = c2; break
                    end
                end
                p == 0 && continue
                load[i] - S[i, q] + S[i, p] <= A[i] + 1e-7 || continue
                dl = mdelta(i, q, i) + mdelta(i, p, jq)
                if dl >= 0.0 || rndf() < exp(dl / T)
                    apply!(i, q, i); apply!(i, p, jq)
                    cur += dl; nacc += 1
                else
                    continue
                end
            else
                B[i] < 1 && continue
                b = 0
                if ndest[i] > 0 && rndi(3) == 1
                    b = finddest(i)
                else
                    b = rndi(n)
                end
                (b == 0 || b == i) && continue
                dl = 0.0
                for p in 1:np
                    a = dest[i, p]
                    vb = 0.0; vc = 0.0
                    if a == i
                        vb = S[i, p] > 0.0 ? mdelta(i, p, b) : 0.0
                    elseif a == b
                        vc = -mdelta(i, p, i); vb = vc
                    else
                        vc = -mdelta(i, p, i); vb = mdelta(i, p, b) + vc
                    end
                    dl -= vc
                    gv[p] = vb
                    ratio[p] = (S[i, p] > 0.0 && vb > 1e-12) ? vb / S[i, p] : -Inf
                    chosen[p] = false
                end
                sortperm!(ord, ratio; rev=true)
                capl = A[i]
                for t in 1:np
                    p = ord[t]
                    ratio[p] == -Inf && break
                    if S[i, p] <= capl + 1e-7
                        chosen[p] = true; capl -= S[i, p]; dl += gv[p]
                    end
                end
                abs(dl) < 1e-9 && continue
                if dl >= 0.0 || rndf() < exp(dl / T)
                    for p in 1:np
                        tg = chosen[p] ? b : i
                        dest[i, p] != tg && apply!(i, p, tg)
                    end
                    cur += dl; nacc += 1
                else
                    continue
                end
            end
            if cur > bestv + 1e-9
                bestv = cur
                copyto!(bdest, dest)
            end
        end
        return nacc
    end
    rebuild!()
    okin = true
    for i in 1:n
        if load[i] > A[i] + 1e-6 || ndest[i] > B[i]
            okin = false
        end
    end
    if !okin || n == 0 || np == 0
        return Dict{String,Any}("method" => "agent_generated", "variables" => fsol, "diagnostics" => Dict{String,Any}("improved" => false, "reason" => "no_state"))
    end
    deadline = t0 + budget - max(0.3, 0.05 * budget)
    for i in 1:n, p in 1:np
        if dest[i, p] != i && S[i, p] <= 0.0 && mdelta(i, p, i) >= -1e-12
            apply!(i, p, i)
        end
    end
    ls!(deadline)
    bestobj = curobj()
    bestdest = copy(dest)
    T0 = calib()
    T1 = max(T0 * 1e-3, 1e-5)
    tnow = time()
    total = max(deadline - tnow, 0.0)
    ends = (tnow + 0.45 * total, tnow + 0.8 * total)
    temps = (T0, 0.3 * T0)
    saacc = 0
    for r in 1:2
        te = ends[r]
        time() >= te && continue
        copyto!(dest, bestdest); rebuild!()
        saacc += sa_run!(temps[r], T1, te, bestobj, bestdest)
        copyto!(dest, bestdest); rebuild!()
        ls!(deadline)
        o = curobj()
        if o > bestobj + 1e-9
            bestobj = o
            copyto!(bestdest, dest)
        else
            o2 = o
            if o2 >= bestobj - 1e-6
                copyto!(bestdest, dest)
                bestobj = max(bestobj, o2)
            end
        end
    end
    copyto!(dest, bestdest); rebuild!()
    bestobj = curobj()
    kicks = 0; accepted = 0
    while time() < deadline
        kicks += 1
        nmk = 1 + kicks % 3
        for _ in 1:nmk
            ki = rndi(n)
            kr = rndi(1000)
            if ndest[ki] > 0 && kr <= 500
                ka = finddest(ki)
                kb = rndi(n)
                if ka > 0 && kb != ki && kb != ka
                    for pz in 1:np
                        dest[ki, pz] == ka && apply!(ki, pz, kb)
                    end
                end
            else
                kp = rndi(np)
                kb = rndi(n)
                if S[ki, kp] > 0.0 && feas(ki, kp, kb)
                    apply!(ki, kp, kb)
                end
            end
        end
        ls!(deadline)
        ocur = curobj()
        if ocur > bestobj + 1e-9
            bestobj = ocur
            copyto!(bestdest, dest)
            accepted += 1
        else
            copyto!(dest, bestdest)
            rebuild!()
        end
    end
    copyto!(dest, bestdest)
    rebuild!()
    vars = p058_build(dest)
    newobj = objdict(vars)
    oldobj = objdict(fsol)
    if sgn * (newobj - oldobj) > 1e-7
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("improved" => true, "objective" => newobj, "input_objective" => oldobj, "kicks" => kicks, "accepted" => accepted, "sa_accepted" => saacc, "T0" => T0))
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsol, "diagnostics" => Dict{String,Any}("improved" => false, "objective" => oldobj, "kicks" => kicks))
end