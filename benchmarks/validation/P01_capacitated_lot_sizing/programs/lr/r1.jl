function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    orig = lr.original
    vnames = orig.variable_names
    kind = Dict{String,NTuple{3,Int}}()
    nI = 0; nT = 0
    for nm0 in vnames
        nm = string(nm0)
        parts = split(nm, '_')
        length(parts) == 3 || continue
        k = parts[1] == "x" ? 1 : (parts[1] == "Inv" ? 2 : (parts[1] == "y" ? 3 : 0))
        k == 0 && continue
        i = tryparse(Int, parts[2]); t = tryparse(Int, parts[3])
        (i === nothing || t === nothing) && continue
        kind[nm] = (k, i, t)
        nI = max(nI, i); nT = max(nT, t)
    end
    p = zeros(nI); h = zeros(nI); s = zeros(nI)
    for (v, c) in objective_function(orig.model).terms
        kv = get(kind, name(v), nothing)
        kv === nothing && continue
        k, i, t = kv
        if k == 1
            p[i] = c
        elseif k == 2 && t >= 1
            h[i] = c
        elseif k == 3
            s[i] = c
        end
    end
    BIG = 10^12
    d = zeros(Int, nI, nT); C = fill(BIG, nT)
    function parsecon(con)
        parts = split(string(con.name), '_')
        if length(parts) == 3 && parts[1] == "c2"
            i = tryparse(Int, parts[2]); t = tryparse(Int, parts[3])
            if i !== nothing && t !== nothing && 1 <= i <= nI && 1 <= t <= nT
                d[i, t] = round(Int, Float64(con.rhs))
            end
        elseif length(parts) == 2 && parts[1] == "c3"
            t = tryparse(Int, parts[2])
            if t !== nothing && 1 <= t <= nT
                C[t] = floor(Int, Float64(con.rhs) + 1e-7)
            end
        end
    end
    for con in orig.constraint_data
        parsecon(con)
    end
    for con in lr.relaxed_data
        parsecon(con)
    end
    Dtot = [sum(d[i, :]) for i in 1:nI]

    function to_x(vars)
        x = zeros(Int, nI, nT)
        for (nm, v) in vars
            kv = get(kind, string(nm), nothing)
            kv === nothing && continue
            kv[1] == 1 || continue
            v isa Real || continue
            fv = Float64(v)
            isfinite(fv) || continue
            fv = clamp(fv, 0.0, 1e12)
            x[kv[2], kv[3]] = max(0, round(Int, fv))
        end
        return x
    end
    function normalize!(x)
        for i in 1:nI
            cum = 0
            for t in 1:nT
                cum += x[i, t] - d[i, t]
                if cum < 0
                    x[i, t] -= cum
                    cum = 0
                end
            end
            acc = 0; out = 0; D = Dtot[i]
            for t in 1:nT
                acc += x[i, t]
                nc = min(acc, D)
                x[i, t] = nc - out
                out = nc
            end
        end
        return x
    end
    function inv_of(x)
        iv = zeros(Int, nI, nT)
        for i in 1:nI
            cum = 0
            for t in 1:nT
                cum += x[i, t] - d[i, t]
                iv[i, t] = cum
            end
        end
        return iv
    end
    function repair!(x)
        iv = inv_of(x)
        col = vec(sum(x, dims=1))
        for rd in 1:4
            for t in nT:-1:2
                e = col[t] - C[t]
                while e > 0
                    bi = 0; bv = Inf; bq = 0
                    for i in 1:nI
                        xi = x[i, t]
                        xi > 0 || continue
                        q = min(e, xi)
                        v = (h[i] * q + (x[i, t-1] == 0 ? s[i] : 0.0) - (q == xi ? s[i] : 0.0)) / q
                        if v < bv
                            bv = v; bi = i; bq = q
                        end
                    end
                    bi == 0 && break
                    x[bi, t] -= bq; x[bi, t-1] += bq; iv[bi, t-1] += bq
                    col[t] -= bq; col[t-1] += bq; e -= bq
                end
            end
            all(col .<= C) && return true
            for t in 1:nT-1
                e = col[t] - C[t]
                while e > 0
                    bi = 0; bv = Inf; bq = 0
                    for i in 1:nI
                        m = min(x[i, t], iv[i, t])
                        m > 0 || continue
                        q = min(e, m)
                        v = (-h[i] * q + (x[i, t+1] == 0 ? s[i] : 0.0) - (q == x[i, t] ? s[i] : 0.0)) / q
                        if v < bv
                            bv = v; bi = i; bq = q
                        end
                    end
                    bi == 0 && break
                    x[bi, t] -= bq; x[bi, t+1] += bq; iv[bi, t] -= bq
                    col[t] -= bq; col[t+1] += bq; e -= bq
                end
            end
            all(col .<= C) && return true
        end
        return all(col .<= C)
    end
    function feasible(x)
        for i in 1:nI
            cum = 0
            for t in 1:nT
                x[i, t] < 0 && return false
                cum += x[i, t] - d[i, t]
                cum < 0 && return false
            end
            cum != 0 && return false
        end
        col = vec(sum(x, dims=1))
        return all(col .<= C)
    end
    function cost(x)
        c = 0.0
        for i in 1:nI
            cum = 0
            for t in 1:nT
                cum += x[i, t] - d[i, t]
                c += p[i] * x[i, t] + h[i] * cum + (x[i, t] > 0 ? s[i] : 0.0)
            end
        end
        return c
    end

    best_x = nothing; best_c = Inf; best_src = "none"; ncand = 0; nfeas = 0
    function consider(x, src)
        normalize!(x)
        repair!(x)
        ncand += 1
        if feasible(x)
            nfeas += 1
            c = cost(x)
            if c < best_c - 1e-9
                best_c = c; best_x = copy(x); best_src = src
            end
        end
    end
    rv = get(raw_data, "variables", nothing)
    if rv isa AbstractDict
        consider(to_x(rv), "final_subproblem")
    end
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        apv = get(ap, "variables", nothing)
        if apv isa AbstractDict
            consider(to_x(apv), "aggregate_rounded")
        end
    end
    its = get(raw_data, "iterates", nothing)
    nits_used = 0
    if its isa AbstractVector
        dl = t0 + 0.2 * budget
        for idx in length(its):-1:1
            time() > dl && break
            it = its[idx]
            it isa AbstractDict || continue
            vv = get(it, "variables", nothing)
            vv isa AbstractDict || continue
            consider(to_x(vv), "iterate")
            nits_used += 1
        end
    end
    if best_x === nothing
        x = copy(d)
        repair!(x)
        best_x = x; best_src = "lot_for_lot_fallback"; best_c = cost(x)
    end
    x = best_x
    vars = Dict{String,Float64}()
    for nm0 in vnames
        nm = string(nm0)
        kv = get(kind, nm, nothing)
        if kv === nothing
            vars[nm] = 0.0
            continue
        end
        k, i, t = kv
        if k == 1
            vars[nm] = Float64(x[i, t])
        elseif k == 3
            vars[nm] = x[i, t] > 0 ? 1.0 : 0.0
        else
            if t == 0
                vars[nm] = 0.0
            else
                cum = 0
                for tt in 1:t
                    cum += x[i, tt] - d[i, tt]
                end
                vars[nm] = Float64(max(cum, 0))
            end
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars,
        "diagnostics" => Dict{String,Any}("best_source" => best_src, "best_cost" => best_c, "n_candidates" => ncand, "n_feasible" => nfeas, "n_iterates_used" => nits_used))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    bud = 30.0
    try
        bud = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        bud = 30.0
    end
    deadline = t0 + max(0.05, min(0.91 * bud, bud - 2.0))
    passthrough = Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(string(k) => Float64(v) for (k, v) in feasible_solution), "diagnostics" => Dict{String,Any}("improved" => false))
    orig = lr.original
    vnames = orig.variable_names
    kind = Dict{String,NTuple{3,Int}}()
    nIp = 0; nTp = 0
    for nm0 in vnames
        nm = string(nm0)
        parts = split(nm, '_')
        length(parts) == 3 || continue
        k = parts[1] == "x" ? 1 : (parts[1] == "Inv" ? 2 : (parts[1] == "y" ? 3 : 0))
        k == 0 && continue
        i = tryparse(Int, parts[2]); t = tryparse(Int, parts[3])
        (i === nothing || t === nothing) && continue
        kind[nm] = (k, i, t)
        nIp = max(nIp, i); nTp = max(nTp, t)
    end
    (nIp == 0 || nTp == 0) && return passthrough
    nI = nIp; nT = nTp
    p = zeros(nI); h = zeros(nI); s = zeros(nI)
    for (v, c) in objective_function(orig.model).terms
        kv = get(kind, name(v), nothing)
        kv === nothing && continue
        k, i, t = kv
        if k == 1
            p[i] = c
        elseif k == 2 && t >= 1
            h[i] = c
        elseif k == 3
            s[i] = c
        end
    end
    BIG = 10^12
    d = zeros(Int, nI, nT); C = fill(BIG, nT)
    function parsecon(con)
        parts = split(string(con.name), '_')
        if length(parts) == 3 && parts[1] == "c2"
            i = tryparse(Int, parts[2]); t = tryparse(Int, parts[3])
            if i !== nothing && t !== nothing && 1 <= i <= nI && 1 <= t <= nT
                d[i, t] = round(Int, Float64(con.rhs))
            end
        elseif length(parts) == 2 && parts[1] == "c3"
            t = tryparse(Int, parts[2])
            if t !== nothing && 1 <= t <= nT
                C[t] = floor(Int, Float64(con.rhs) + 1e-7)
            end
        end
    end
    for con in orig.constraint_data
        parsecon(con)
    end
    for con in lr.relaxed_data
        parsecon(con)
    end
    Dtot = [sum(d[i, :]) for i in 1:nI]
    any(Dtot .< 0) && return passthrough
    remD = zeros(Int, nI, nT + 1)
    for i in 1:nI
        for t in nT:-1:1
            remD[i, t] = remD[i, t+1] + d[i, t]
        end
    end
    lam = zeros(nT)
    dv = get(raw_data, "dual_variables", nothing)
    if dv isa AbstractVector && length(dv) == length(lr.relaxed_data)
        for (k, rec) in enumerate(lr.relaxed_data)
            parts = split(string(rec.name), '_')
            if length(parts) == 2 && parts[1] == "c3"
                t = tryparse(Int, parts[2])
                if t !== nothing && 1 <= t <= nT && dv[k] isa Real && isfinite(Float64(dv[k]))
                    lam[t] = abs(Float64(dv[k]))
                end
            end
        end
    end
    x = zeros(Int, nI, nT)
    for (nm, v) in feasible_solution
        kv = get(kind, string(nm), nothing)
        kv === nothing && continue
        kv[1] == 1 || continue
        v isa Real || continue
        fv = Float64(v)
        isfinite(fv) || continue
        x[kv[2], kv[3]] = max(0, round(Int, clamp(fv, 0.0, 1e12)))
    end
    function feasible(xx)
        for i in 1:nI
            cum = 0
            for t in 1:nT
                xx[i, t] < 0 && return false
                cum += xx[i, t] - d[i, t]
                cum < 0 && return false
            end
            cum != 0 && return false
        end
        cl = vec(sum(xx, dims=1))
        return all(cl .<= C)
    end
    function cost(xx)
        c = 0.0
        for i in 1:nI
            cum = 0
            for t in 1:nT
                cum += xx[i, t] - d[i, t]
                c += p[i] * xx[i, t] + h[i] * cum + (xx[i, t] > 0 ? s[i] : 0.0)
            end
        end
        return c
    end
    feasible(x) || return passthrough
    cost0 = cost(x)
    maxD = max(maximum(Dtot), 0)
    (maxD + 1) * nT > 30_000_000 && return passthrough
    col = vec(sum(x, dims=1))
    ch = Matrix{Int32}(undef, maxD + 1, nT)
    fprev = zeros(maxD + 1); fcur = zeros(maxD + 1); gv = zeros(maxD + 1)
    dq = zeros(Int, maxD + 2)
    remv = zeros(Int, nT + 1)
    xn = zeros(Int, nT)
    R = zeros(Int, nT); pr = zeros(nT); zpr = zeros(nT)
    lastX = fill(-1, nI, nT)
    lastRe = zeros(Int, nI, nT)
    tight = zeros(Int, nT)
    function dp!(i::Int, Rv::Vector{Int}, pv::Vector{Float64})::Float64
        D = Dtot[i]
        remv[1] = D
        for t in 1:nT
            remv[t+1] = remv[t] - d[i, t]
        end
        fprev[1] = 0.0
        for J in 1:D
            fprev[J+1] = Inf
        end
        si = s[i]; hh = h[i]
        for t in 1:nT
            dt = d[i, t]; Rt = Rv[t]; pt = pv[t]
            rp = remv[t]; rn = remv[t+1]
            if Rt > 0
                for J in 0:rp
                    gv[J+1] = fprev[J+1] - pt * J
                end
            end
            head = 1; tail = 0; nextJ = 0
            for I in 0:rn
                need = I + dt
                bc = fprev[need+1]; bj = need
                if Rt > 0 && need >= 1
                    hiJ = need - 1
                    while nextJ <= hiJ
                        gj = gv[nextJ+1]
                        while tail >= head && gv[dq[tail]+1] >= gj
                            tail -= 1
                        end
                        tail += 1; dq[tail] = nextJ; nextJ += 1
                    end
                    lo = need - Rt
                    if lo < 0
                        lo = 0
                    end
                    while tail >= head && dq[head] < lo
                        head += 1
                    end
                    if tail >= head
                        jb = dq[head]
                        c1 = si + pt * need + gv[jb+1]
                        if c1 < bc
                            bc = c1; bj = jb
                        end
                    end
                end
                fcur[I+1] = bc + hh * I
                ch[I+1, t] = Int32(bj)
            end
            for I in 0:rn
                fprev[I+1] = fcur[I+1]
            end
        end
        val = fprev[1]
        isfinite(val) || return Inf
        I = 0
        for t in nT:-1:1
            J = Int(ch[I+1, t])
            xn[t] = I + d[i, t] - J
            I = J
        end
        I == 0 || return Inf
        return val
    end
    function rowcost(i::Int)::Float64
        c = 0.0; cum = 0
        for t in 1:nT
            cum += x[i, t] - d[i, t]
            c += h[i] * cum + (x[i, t] > 0 ? s[i] : 0.0)
        end
        return c
    end
    rc = [rowcost(i) for i in 1:nI]
    function setR!(i::Int)
        for t in 1:nT
            r = C[t] - (col[t] - x[i, t])
            R[t] = r < 0 ? 0 : r
        end
    end
    function cachehit(i::Int)::Bool
        for t in 1:nT
            lastX[i, t] == x[i, t] || return false
            re = R[t] < remD[i, t] ? R[t] : remD[i, t]
            re <= lastRe[i, t] || return false
        end
        return true
    end
    function cachestore!(i::Int)
        for t in 1:nT
            lastX[i, t] = x[i, t]
            lastRe[i, t] = R[t] < remD[i, t] ? R[t] : remD[i, t]
        end
    end
    function rowok(i::Int)::Bool
        cum = 0
        for t in 1:nT
            (xn[t] < 0 || xn[t] > R[t]) && return false
            cum += xn[t] - d[i, t]
            cum < 0 && return false
        end
        return cum == 0
    end
    function applyrow!(i::Int)
        for t in 1:nT
            col[t] += xn[t] - x[i, t]
            x[i, t] = xn[t]
        end
        rc[i] = rowcost(i)
    end
    ncache = 0; ndp = 0
    function sweep!(items::Vector{Int})::Int
        n = 0
        for i in items
            time() > deadline && break
            setR!(i)
            if cachehit(i)
                ncache += 1
                continue
            end
            ndp += 1
            v = dp!(i, R, zpr)
            if v < rc[i] - 1e-6 && rowok(i)
                applyrow!(i); n += 1
            else
                cachestore!(i)
            end
        end
        return n
    end
    function ls!(items::Vector{Int}, maxr::Int)
        r = 0
        while r < maxr && time() < deadline
            r += 1
            sweep!(items) == 0 && break
        end
        return r
    end
    rs = Ref{UInt64}(0x2545F4914F6CDD1D)
    function rnd(n::Int)::Int
        v = rs[]
        v = xor(v, v << 13); v = xor(v, v >> 7); v = xor(v, v << 17)
        rs[] = v
        return Int(v % UInt64(max(n, 1))) + 1
    end
    allitems = sortperm(rc, rev=true)
    ls!(allitems, 100)
    curx = copy(x); curcol = copy(col); currc = copy(rc); curc = sum(rc)
    bestx = copy(x); bestcol = copy(col); bestrc = copy(rc); bestc = curc
    totconst = sum(p[i] * Dtot[i] for i in 1:nI)
    tstart = time(); span = max(deadline - tstart, 1e-6)
    mark = falses(nI); sel = Int[]; cand = Int[]
    alphaset = (0.0, 0.5, 1.0, 2.0)
    nit = 0; nacc = 0; nbest = 0; nfail = 0; lastbest = 0; nrestart = 0
    while time() < deadline - 0.005
        nit += 1
        if nit - lastbest > 400
            copyto!(x, bestx); copyto!(col, bestcol); copyto!(rc, bestrc)
            copyto!(curx, bestx); copyto!(curcol, bestcol); copyto!(currc, bestrc); curc = bestc
            lastbest = nit; nrestart += 1
        end
        empty!(sel); fill!(mark, false)
        kmax = min(nI, 10)
        k = kmax <= 2 ? kmax : 1 + rnd(kmax - 1)
        r4 = rnd(4)
        if r4 <= 3
            tw = 0
            if r4 <= 2
                nt = 0
                for t in 1:nT
                    if C[t] < BIG && col[t] >= C[t] - max(1, div(C[t], 50))
                        nt += 1; tight[nt] = t
                    end
                end
                if nt > 0
                    tw = tight[rnd(nt)]
                end
            end
            if tw == 0
                tw = rnd(nT)
            end
            w = rnd(6) - 1
            empty!(cand)
            for i in 1:nI
                for t in max(1, tw - w):min(nT, tw + w)
                    if x[i, t] > 0
                        push!(cand, i); break
                    end
                end
            end
            for j in length(cand):-1:2
                r = rnd(j)
                cand[j], cand[r] = cand[r], cand[j]
            end
            for i in cand
                length(sel) >= k && break
                push!(sel, i); mark[i] = true
            end
        end
        while length(sel) < k
            i = rnd(nI)
            mark[i] && continue
            push!(sel, i); mark[i] = true
        end
        om = rnd(3)
        if om == 2
            sort!(sel, by = i -> -s[i])
        elseif om == 3
            sort!(sel, by = i -> -Dtot[i])
        end
        for i in sel
            for t in 1:nT
                col[t] -= x[i, t]; x[i, t] = 0
            end
        end
        a = alphaset[rnd(4)]
        ok = true
        for i in sel
            setR!(i)
            for t in 1:nT
                pr[t] = a * lam[t] * (0.5 + rnd(101) / 100.0)
            end
            v = dp!(i, R, pr)
            if v < Inf && rowok(i)
                applyrow!(i)
            else
                for t in 1:nT
                    xn[t] = curx[i, t]
                end
                if rowok(i)
                    applyrow!(i)
                else
                    ok = false
                    break
                end
            end
        end
        if ok
            ls!(sel, 3)
            newc = sum(rc)
            frac = (time() - tstart) / span
            thr = (bestc + totconst) * 1.5e-4 * max(0.0, 1.0 - frac)
            if newc <= bestc + thr
                ls!(allitems, 3)
                newc = sum(rc)
            end
            if newc < curc - 1e-9 || newc <= bestc + thr
                copyto!(curx, x); copyto!(curcol, col); copyto!(currc, rc); curc = newc
                nacc += 1
                if newc < bestc - 1e-9
                    copyto!(bestx, x); copyto!(bestcol, col); copyto!(bestrc, rc); bestc = newc
                    nbest += 1; lastbest = nit
                end
                continue
            end
        else
            nfail += 1
        end
        copyto!(x, curx); copyto!(col, curcol); copyto!(rc, currc)
    end
    copyto!(x, bestx)
    feasible(x) || return passthrough
    c1 = cost(x)
    c1 < cost0 - 1e-9 || return passthrough
    vars = Dict{String,Float64}()
    for nm0 in vnames
        nm = string(nm0)
        kv = get(kind, nm, nothing)
        if kv === nothing
            vv = get(feasible_solution, nm, 0.0)
            vars[nm] = vv isa Real ? Float64(vv) : 0.0
            continue
        end
        k, i, t = kv
        if k == 1
            vars[nm] = Float64(x[i, t])
        elseif k == 3
            vars[nm] = x[i, t] > 0 ? 1.0 : 0.0
        else
            if t == 0
                vars[nm] = 0.0
            else
                cum = 0
                for tt in 1:t
                    cum += x[i, tt] - d[i, tt]
                end
                vars[nm] = Float64(max(cum, 0))
            end
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars,
        "diagnostics" => Dict{String,Any}("improved" => true, "cost_in" => cost0, "cost_out" => c1, "ils_iters" => nit, "ils_accepted" => nacc, "ils_best" => nbest, "ils_fail" => nfail, "restarts" => nrestart, "cache_hits" => ncache, "dp_calls" => ndp))
end