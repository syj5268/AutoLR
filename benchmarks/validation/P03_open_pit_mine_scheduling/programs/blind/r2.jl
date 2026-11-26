function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    TOL = 1e-7
    BIGC = 1 << 60

    function parse_model()
        md = lr.original.model
        sgn = lr.original.objective_sense == :Max ? 1.0 : -1.0
        vmap = Dict{VariableRef,Tuple{Int,Int}}()
        name2bt = Dict{String,Tuple{Int,Int}}()
        maxn = -1; maxt = 0
        for v in all_variables(md)
            s = name(v)
            parts = split(s, '_')
            if length(parts) == 3 && parts[1] == "x"
                nb = tryparse(Int, parts[2]); tp = tryparse(Int, parts[3])
                if nb !== nothing && tp !== nothing && nb >= 0 && tp >= 1
                    vmap[v] = (nb + 1, tp)
                    name2bt[String(s)] = (nb + 1, tp)
                    maxn = max(maxn, nb); maxt = max(maxt, tp)
                end
            end
        end
        N = max(maxn + 1, 0); T = maxt
        NV = zeros(N, T)
        objf = objective_function(md)
        for (v, c) in objf.terms
            if haskey(vmap, v)
                bt = vmap[v]
                NV[bt[1], bt[2]] += sgn * Float64(c)
            end
        end
        predsets = [Set{Int}() for _ in 1:N]
        rowsA = [Vector{Vector{Float64}}() for _ in 1:T]
        rowsLo = [Float64[] for _ in 1:T]
        rowsHi = [Float64[] for _ in 1:T]
        for (F, S) in list_of_constraint_types(md)
            F <: AffExpr || continue
            for cref in all_constraints(md, F, S)
                co = constraint_object(cref)
                f = co.func; st = co.set
                lo = -Inf; hi = Inf
                if st isa MOI.LessThan
                    hi = Float64(st.upper)
                elseif st isa MOI.GreaterThan
                    lo = Float64(st.lower)
                elseif st isa MOI.EqualTo
                    lo = Float64(st.value); hi = lo
                elseif st isa MOI.Interval
                    lo = Float64(st.lower); hi = Float64(st.upper)
                else
                    continue
                end
                c0 = Float64(f.constant)
                lo -= c0; hi -= c0
                bs = Int[]; ts = Int[]; cs = Float64[]
                for (v, c) in f.terms
                    c == 0 && continue
                    haskey(vmap, v) || continue
                    bt = vmap[v]
                    push!(bs, bt[1]); push!(ts, bt[2]); push!(cs, Float64(c))
                end
                isempty(bs) && continue
                cn = name(cref)
                kind = 0
                if startswith(cn, "c7")
                    kind = 1
                elseif startswith(cn, "c4")
                    kind = 2
                else
                    npos = count(>(0.0), cs)
                    allm1 = all(c -> c > 0 || abs(c + 1.0) < 1e-9, cs)
                    if isempty(cn) && npos == 1 && allm1 && length(cs) >= 2 && hi == 0.0 && lo == -Inf
                        ib = findfirst(>(0.0), cs)
                        dn = length(unique([bs[i] for i in eachindex(bs) if cs[i] < 0]))
                        if abs(cs[ib] - dn) < 1e-9
                            kind = 1
                        end
                    end
                    if kind == 0
                        if all(==(ts[1]), ts)
                            kind = 3
                        elseif all(==(bs[1]), bs)
                            kind = 2
                        end
                    end
                end
                if kind == 1
                    ib = findfirst(>(0.0), cs)
                    ib === nothing && continue
                    l = bs[ib]
                    for i in eachindex(bs)
                        if cs[i] < 0 && bs[i] != l
                            push!(predsets[l], bs[i])
                        end
                    end
                elseif kind == 3
                    t = ts[1]
                    a = zeros(N)
                    for i in eachindex(bs)
                        a[bs[i]] += cs[i]
                    end
                    push!(rowsA[t], a); push!(rowsLo[t], lo); push!(rowsHi[t], hi)
                end
            end
        end
        preds = [sort!(collect(ps)) for ps in predsets]
        succs = [Int[] for _ in 1:N]
        for n in 1:N, p in preds[n]
            push!(succs[p], n)
        end
        indeg = [length(preds[n]) for n in 1:N]
        depth = zeros(Int, N)
        q = [n for n in 1:N if indeg[n] == 0]
        h = 1
        while h <= length(q)
            n = q[h]; h += 1
            for s in succs[n]
                depth[s] = max(depth[s], depth[n] + 1)
                indeg[s] -= 1
                if indeg[s] == 0
                    push!(q, s)
                end
            end
        end
        rowSc = [Float64[] for _ in 1:T]; capk = [Int[] for _ in 1:T]
        u1 = [zeros(N) for _ in 1:T]; u2 = [zeros(N) for _ in 1:T]
        for t in 1:T
            for k in 1:length(rowsA[t])
                a = rowsA[t][k]
                mx = isempty(a) ? 0.0 : maximum(abs, a)
                push!(rowSc[t], mx > 1e-12 ? mx : 1.0)
                hk = rowsHi[t][k]
                if all(>=(0.0), a) && isfinite(hk) && hk > 0 && rowsLo[t][k] <= 0
                    push!(capk[t], k)
                    for n in 1:N
                        r = a[n] / hk
                        u1[t][n] = max(u1[t][n], r); u2[t][n] += r
                    end
                end
            end
        end
        maxabs = (N * T > 0) ? maximum(abs, NV) : 1.0
        isc = 1.0e6 / max(1.0, maxabs)
        pos = [x for x in NV if x > 0]
        NVs = isempty(pos) ? 1.0 : sum(pos) / length(pos)
        return (N=N, T=T, NV=NV, preds=preds, succs=succs, depth=depth, rowsA=rowsA, rowsLo=rowsLo, rowsHi=rowsHi, rowSc=rowSc, capk=capk, u1=u1, u2=u2, isc=isc, NVs=NVs, name2bt=name2bt)
    end

    function mf_maxflow!(V, s, tt, adjStart, adjList, eto, ecap, level, itp, queue, pe)
        flow = 0
        while true
            fill!(level, -1)
            level[s] = 0; qh = 1; qt = 1; queue[1] = s
            while qh <= qt
                v = queue[qh]; qh += 1
                for idx in adjStart[v]:(adjStart[v+1]-1)
                    e = adjList[idx]; w = eto[e]
                    if ecap[e] > 0 && level[w] < 0
                        level[w] = level[v] + 1
                        qt += 1; queue[qt] = w
                    end
                end
            end
            level[tt] < 0 && break
            for v in 1:V
                itp[v] = adjStart[v]
            end
            np = 0; v = s
            while true
                if v == tt
                    f = typemax(Int)
                    for j in 1:np
                        f = min(f, ecap[pe[j]])
                    end
                    for j in 1:np
                        e = pe[j]; ecap[e] -= f
                        r = isodd(e) ? e + 1 : e - 1
                        ecap[r] += f
                    end
                    flow += f
                    np = 0; v = s
                    continue
                end
                advanced = false
                while itp[v] < adjStart[v+1]
                    e = adjList[itp[v]]; w = eto[e]
                    if ecap[e] > 0 && level[w] == level[v] + 1
                        np += 1; pe[np] = e; v = w; advanced = true
                        break
                    end
                    itp[v] += 1
                end
                if !advanced
                    v == s && break
                    level[v] = -1
                    e = pe[np]; np -= 1
                    v = eto[isodd(e) ? e + 1 : e - 1]
                    itp[v] += 1
                end
            end
        end
        return flow
    end

    function mf_reach!(mark, s, adjStart, adjList, eto, ecap, queue)
        fill!(mark, false)
        mark[s] = true; qh = 1; qt = 1; queue[1] = s
        while qh <= qt
            v = queue[qh]; qh += 1
            for idx in adjStart[v]:(adjStart[v+1]-1)
                e = adjList[idx]; w = eto[e]
                if ecap[e] > 0 && !mark[w]
                    mark[w] = true; qt += 1; queue[qt] = w
                end
            end
        end
        return nothing
    end

    function closure_eval!(inset, lam, m, b, u, glob, eto, ecap, nE, adjStart, adjList, level, itp, queue, pe, mark, isc)
        for i in 1:m
            w = (b[i] - lam * u[glob[i]]) * isc
            w = clamp(w, -1.0e12, 1.0e12)
            wi = round(Int, w)
            ecap[2*i-1] = wi > 0 ? wi : 0
            ecap[2*i] = 0
            ecap[2*m+2*i-1] = wi < 0 ? -wi : 0
            ecap[2*m+2*i] = 0
        end
        x = 4*m + 1
        while x < nE
            ecap[x] = BIGC; ecap[x+1] = 0; x += 2
        end
        mf_maxflow!(m + 2, m + 1, m + 2, adjStart, adjList, eto, ecap, level, itp, queue, pe)
        mf_reach!(mark, m + 1, adjStart, adjList, eto, ecap, queue)
        for i in 1:m
            inset[i] = mark[i]
        end
        return nothing
    end

    function fits_set(set, m, glob, A, capk, hi, rho)
        for k in capk
            s = 0.0; a = A[k]
            for i in 1:m
                if set[i]
                    s += a[glob[i]]
                end
            end
            if s > rho * hi[k] + TOL
                return false
            end
        end
        return true
    end

    function rows_ok(Ss, lo, hi, K)
        for k in 1:K
            if Ss[k] > hi[k] + TOL || Ss[k] < lo[k] - TOL
                return false
            end
        end
        return true
    end

    function construct(D, muU, muL, rho, overfill, umode, deadline)
        N = D.N; T = D.T
        P = zeros(Int, N)
        rawS = [zeros(length(D.rowsA[t])) for t in 1:T]
        cnt = zeros(Int, N)
        loc = zeros(Int, N)
        veps = 1e-3 * D.NVs
        for t in 1:T
            time() > deadline && break
            A = D.rowsA[t]; lo = D.rowsLo[t]; hi = D.rowsHi[t]; K = length(A); sc = D.rowSc[t]
            u = umode == 1 ? D.u1[t] : D.u2[t]
            capk = D.capk[t]
            glob = Int[]
            for n in 1:N
                if P[n] == 0
                    push!(glob, n); loc[n] = length(glob)
                else
                    loc[n] = 0
                end
            end
            m = length(glob)
            m == 0 && break
            b = zeros(m)
            for i in 1:m
                n = glob[i]; v = D.NV[n, t]
                for k in 1:K
                    mk = muU[t][k] - muL[t][k]
                    if mk != 0.0
                        v -= mk * A[k][n]
                    end
                end
                b[i] = v
            end
            npe = 0
            for i in 1:m, p in D.preds[glob[i]]
                if P[p] == 0
                    npe += 1
                end
            end
            nE = 4*m + 2*npe
            V = m + 2
            eto = zeros(Int, nE); efrom = zeros(Int, nE); ecap = zeros(Int, nE)
            for i in 1:m
                eto[2*i-1] = i; efrom[2*i-1] = m + 1
                eto[2*i] = m + 1; efrom[2*i] = i
                eto[2*m+2*i-1] = m + 2; efrom[2*m+2*i-1] = i
                eto[2*m+2*i] = i; efrom[2*m+2*i] = m + 2
            end
            e = 4*m
            for i in 1:m
                for p in D.preds[glob[i]]
                    if P[p] == 0
                        j = loc[p]
                        eto[e+1] = j; efrom[e+1] = i
                        eto[e+2] = i; efrom[e+2] = j
                        e += 2
                    end
                end
            end
            deg = zeros(Int, V)
            for x in 1:nE
                deg[efrom[x]] += 1
            end
            adjStart = zeros(Int, V + 1); adjStart[1] = 1
            for v in 1:V
                adjStart[v+1] = adjStart[v] + deg[v]
            end
            fp = adjStart[1:V]
            adjList = zeros(Int, nE)
            for x in 1:nE
                v = efrom[x]; adjList[fp[v]] = x; fp[v] += 1
            end
            level = zeros(Int, V); itp = zeros(Int, V); queue = zeros(Int, V); pe = zeros(Int, V + 1); mark = fill(false, V)
            cl! = (set, lam) -> closure_eval!(set, lam, m, b, u, glob, eto, ecap, nE, adjStart, adjList, level, itp, queue, pe, mark, D.isc)
            cur = fill(false, m)
            cl!(cur, 0.0)
            pit = cur
            if !isempty(capk) && !fits_set(cur, m, glob, A, capk, hi, rho)
                lamhi = 0.0
                for i in 1:m
                    uu = u[glob[i]]
                    if uu > 0 && b[i] > 0
                        lamhi = max(lamhi, b[i] / uu)
                    end
                end
                lamhi = lamhi * 1.001 + 1.0
                hiset = fill(false, m)
                cl!(hiset, lamhi)
                kk = 0
                while !fits_set(hiset, m, glob, A, capk, hi, rho) && kk < 40
                    lamhi *= 2.0; cl!(hiset, lamhi); kk += 1
                end
                loset = copy(cur); lamlo = 0.0
                tmp = fill(false, m)
                for itb in 1:30
                    (lamhi - lamlo) <= 1e-7 * max(1.0, lamhi) && break
                    time() > deadline && break
                    mid = 0.5 * (lamlo + lamhi)
                    cl!(tmp, mid)
                    if fits_set(tmp, m, glob, A, capk, hi, rho)
                        lamhi = mid; copyto!(hiset, tmp)
                    else
                        lamlo = mid; copyto!(loset, tmp)
                    end
                end
                pit = overfill ? loset : hiset
            end
            mem = Int[]
            for i in 1:m
                if pit[i]
                    n = glob[i]; P[n] = t; push!(mem, n)
                end
            end
            for n in mem
                cnt[n] = 0
            end
            for n in mem, p in D.preds[n]
                if P[p] == t
                    cnt[p] += 1
                end
            end
            Ss = zeros(K)
            for n in mem, k in 1:K
                Ss[k] += A[k][n]
            end
            rawS[t] .= Ss
            while !rows_ok(Ss, lo, hi, K)
                V0 = 0.0
                for k in 1:K
                    V0 += (max(0.0, Ss[k] - hi[k]) + max(0.0, lo[k] - Ss[k])) / sc[k]
                end
                bestj = 0; bestsc = -Inf; fbj = 0; fbv = Inf; fcj = 0; fcd = -Inf
                for (j, n) in enumerate(mem)
                    cnt[n] == 0 || continue
                    Vn = 0.0
                    for k in 1:K
                        s2 = Ss[k] - A[k][n]
                        Vn += (max(0.0, s2 - hi[k]) + max(0.0, lo[k] - s2)) / sc[k]
                    end
                    d = V0 - Vn
                    val = D.NV[n, t]
                    if d > 1e-12
                        score = d / (max(val, 0.0) + veps) * (1.0 + 1e-3 * D.depth[n])
                        if score > bestsc
                            bestsc = score; bestj = j
                        end
                    elseif d >= -1e-12
                        if val < fbv
                            fbv = val; fbj = j
                        end
                    else
                        if d > fcd
                            fcd = d; fcj = j
                        end
                    end
                end
                j = bestj > 0 ? bestj : (fbj > 0 ? fbj : fcj)
                j == 0 && break
                n = mem[j]
                P[n] = 0
                for k in 1:K
                    Ss[k] -= A[k][n]
                end
                for p in D.preds[n]
                    if P[p] == t
                        cnt[p] -= 1
                    end
                end
                mem[j] = mem[end]; pop!(mem)
            end
            if !rows_ok(Ss, lo, hi, K)
                for n in mem
                    P[n] = 0
                end
                empty!(mem); fill!(Ss, 0.0)
                rows_ok(Ss, lo, hi, K) || continue
            end
            changed = true; passes = 0
            while changed && passes < 60
                changed = false; passes += 1
                cand = Int[]
                for n in 1:N
                    if P[n] == 0 && D.NV[n, t] > 1e-9
                        ok = true
                        for p in D.preds[n]
                            if P[p] == 0
                                ok = false; break
                            end
                        end
                        ok && push!(cand, n)
                    end
                end
                isempty(cand) && break
                sort!(cand, by = n -> -(D.NV[n, t] / (u[n] + 1e-6)))
                for n in cand
                    ok = true
                    for k in 1:K
                        s2 = Ss[k] + A[k][n]
                        if s2 > hi[k] + TOL || s2 < lo[k] - TOL
                            ok = false; break
                        end
                    end
                    if ok
                        P[n] = t
                        for k in 1:K
                            Ss[k] += A[k][n]
                        end
                        push!(mem, n); changed = true
                    end
                end
            end
            for n in mem
                cnt[n] = 0
            end
            for n in mem, p in D.preds[n]
                if P[p] == t
                    cnt[p] += 1
                end
            end
            changed = true
            while changed
                changed = false
                for j in length(mem):-1:1
                    j > length(mem) && continue
                    n = mem[j]
                    (cnt[n] == 0 && D.NV[n, t] < -1e-9) || continue
                    ok = true
                    for k in 1:K
                        s2 = Ss[k] - A[k][n]
                        if s2 > hi[k] + TOL || s2 < lo[k] - TOL
                            ok = false; break
                        end
                    end
                    ok || continue
                    P[n] = 0
                    for k in 1:K
                        Ss[k] -= A[k][n]
                    end
                    for p in D.preds[n]
                        if P[p] == t
                            cnt[p] -= 1
                        end
                    end
                    mem[j] = mem[end]; pop!(mem)
                    changed = true
                end
            end
        end
        return P, rawS
    end

    function objval(D, P)
        z = 0.0
        for n in 1:D.N
            t = P[n]
            if t > 0
                z += D.NV[n, t]
            end
        end
        return z
    end

    function verify(D, P)
        N = D.N; T = D.T
        for n in 1:N
            t = P[n]
            (t < 0 || t > T) && return false
            t == 0 && continue
            for p in D.preds[n]
                (P[p] == 0 || P[p] > t) && return false
            end
        end
        for t in 1:T
            K = length(D.rowsA[t])
            Ss = zeros(K)
            for n in 1:N
                if P[n] == t
                    for k in 1:K
                        Ss[k] += D.rowsA[t][k][n]
                    end
                end
            end
            rows_ok(Ss, D.rowsLo[t], D.rowsHi[t], K) || return false
        end
        return true
    end

    function to_vars(D, P)
        vars = Dict{String,Float64}()
        for nm in lr.original.variable_names
            s = String(nm)
            bt = get(D.name2bt, s, (0, 0))
            vars[s] = (bt[1] >= 1 && bt[1] <= length(P) && P[bt[1]] == bt[2]) ? 1.0 : 0.0
        end
        return vars
    end

    D = parse_model()
    N = D.N; T = D.T
    rec_deadline = t_start + max(0.5, 0.35 * budget)
    zeromu = [zeros(length(D.rowsA[t])) for t in 1:T]
    bestP = zeros(Int, N); bestz = 0.0
    variants = [(1.0, false, 1), (1.0, true, 1)]
    nok = 0
    for (vi, var) in enumerate(variants)
        if vi > 1 && time() > t_start + 0.2 * budget
            break
        end
        P, _ = construct(D, zeromu, zeromu, var[1], var[2], var[3], rec_deadline)
        if verify(D, P)
            nok += 1
            z = objval(D, P)
            if z > bestz + 1e-9
                bestP = P; bestz = z
            end
        end
    end
    if !verify(D, bestP)
        bestP = zeros(Int, N); bestz = 0.0
    end
    diag = Dict{String,Any}("objective" => bestz, "feasible_constructions" => nok, "elapsed" => time() - t_start)
    return Dict{String,Any}("method" => "agent_generated", "variables" => to_vars(D, bestP), "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    TOL = 1e-7
    BIGC = 1 << 60

    function parse_model()
        md = lr.original.model
        sgn = lr.original.objective_sense == :Max ? 1.0 : -1.0
        vmap = Dict{VariableRef,Tuple{Int,Int}}()
        name2bt = Dict{String,Tuple{Int,Int}}()
        maxn = -1; maxt = 0
        for v in all_variables(md)
            s = name(v)
            parts = split(s, '_')
            if length(parts) == 3 && parts[1] == "x"
                nb = tryparse(Int, parts[2]); tp = tryparse(Int, parts[3])
                if nb !== nothing && tp !== nothing && nb >= 0 && tp >= 1
                    vmap[v] = (nb + 1, tp)
                    name2bt[String(s)] = (nb + 1, tp)
                    maxn = max(maxn, nb); maxt = max(maxt, tp)
                end
            end
        end
        N = max(maxn + 1, 0); T = maxt
        NV = zeros(N, T)
        objf = objective_function(md)
        for (v, c) in objf.terms
            if haskey(vmap, v)
                bt = vmap[v]
                NV[bt[1], bt[2]] += sgn * Float64(c)
            end
        end
        predsets = [Set{Int}() for _ in 1:N]
        rowsA = [Vector{Vector{Float64}}() for _ in 1:T]
        rowsLo = [Float64[] for _ in 1:T]
        rowsHi = [Float64[] for _ in 1:T]
        for (F, S) in list_of_constraint_types(md)
            F <: AffExpr || continue
            for cref in all_constraints(md, F, S)
                co = constraint_object(cref)
                f = co.func; st = co.set
                lo = -Inf; hi = Inf
                if st isa MOI.LessThan
                    hi = Float64(st.upper)
                elseif st isa MOI.GreaterThan
                    lo = Float64(st.lower)
                elseif st isa MOI.EqualTo
                    lo = Float64(st.value); hi = lo
                elseif st isa MOI.Interval
                    lo = Float64(st.lower); hi = Float64(st.upper)
                else
                    continue
                end
                c0 = Float64(f.constant)
                lo -= c0; hi -= c0
                bs = Int[]; ts = Int[]; cs = Float64[]
                for (v, c) in f.terms
                    c == 0 && continue
                    haskey(vmap, v) || continue
                    bt = vmap[v]
                    push!(bs, bt[1]); push!(ts, bt[2]); push!(cs, Float64(c))
                end
                isempty(bs) && continue
                cn = name(cref)
                kind = 0
                if startswith(cn, "c7")
                    kind = 1
                elseif startswith(cn, "c4")
                    kind = 2
                else
                    npos = count(>(0.0), cs)
                    allm1 = all(c -> c > 0 || abs(c + 1.0) < 1e-9, cs)
                    if isempty(cn) && npos == 1 && allm1 && length(cs) >= 2 && hi == 0.0 && lo == -Inf
                        ib = findfirst(>(0.0), cs)
                        dn = length(unique([bs[i] for i in eachindex(bs) if cs[i] < 0]))
                        if abs(cs[ib] - dn) < 1e-9
                            kind = 1
                        end
                    end
                    if kind == 0
                        if all(==(ts[1]), ts)
                            kind = 3
                        elseif all(==(bs[1]), bs)
                            kind = 2
                        end
                    end
                end
                if kind == 1
                    ib = findfirst(>(0.0), cs)
                    ib === nothing && continue
                    l = bs[ib]
                    for i in eachindex(bs)
                        if cs[i] < 0 && bs[i] != l
                            push!(predsets[l], bs[i])
                        end
                    end
                elseif kind == 3
                    t = ts[1]
                    a = zeros(N)
                    for i in eachindex(bs)
                        a[bs[i]] += cs[i]
                    end
                    push!(rowsA[t], a); push!(rowsLo[t], lo); push!(rowsHi[t], hi)
                end
            end
        end
        preds = [sort!(collect(ps)) for ps in predsets]
        succs = [Int[] for _ in 1:N]
        for n in 1:N, p in preds[n]
            push!(succs[p], n)
        end
        indeg = [length(preds[n]) for n in 1:N]
        depth = zeros(Int, N)
        q = [n for n in 1:N if indeg[n] == 0]
        h = 1
        while h <= length(q)
            n = q[h]; h += 1
            for s in succs[n]
                depth[s] = max(depth[s], depth[n] + 1)
                indeg[s] -= 1
                if indeg[s] == 0
                    push!(q, s)
                end
            end
        end
        rowSc = [Float64[] for _ in 1:T]; capk = [Int[] for _ in 1:T]
        u1 = [zeros(N) for _ in 1:T]; u2 = [zeros(N) for _ in 1:T]
        for t in 1:T
            for k in 1:length(rowsA[t])
                a = rowsA[t][k]
                mx = isempty(a) ? 0.0 : maximum(abs, a)
                push!(rowSc[t], mx > 1e-12 ? mx : 1.0)
                hk = rowsHi[t][k]
                if all(>=(0.0), a) && isfinite(hk) && hk > 0 && rowsLo[t][k] <= 0
                    push!(capk[t], k)
                    for n in 1:N
                        r = a[n] / hk
                        u1[t][n] = max(u1[t][n], r); u2[t][n] += r
                    end
                end
            end
        end
        maxabs = (N * T > 0) ? maximum(abs, NV) : 1.0
        isc = 1.0e6 / max(1.0, maxabs)
        pos = [x for x in NV if x > 0]
        NVs = isempty(pos) ? 1.0 : sum(pos) / length(pos)
        return (N=N, T=T, NV=NV, preds=preds, succs=succs, depth=depth, rowsA=rowsA, rowsLo=rowsLo, rowsHi=rowsHi, rowSc=rowSc, capk=capk, u1=u1, u2=u2, isc=isc, NVs=NVs, name2bt=name2bt)
    end

    function mf_maxflow!(V, s, tt, adjStart, adjList, eto, ecap, level, itp, queue, pe)
        flow = 0
        while true
            fill!(level, -1)
            level[s] = 0; qh = 1; qt = 1; queue[1] = s
            while qh <= qt
                v = queue[qh]; qh += 1
                for idx in adjStart[v]:(adjStart[v+1]-1)
                    e = adjList[idx]; w = eto[e]
                    if ecap[e] > 0 && level[w] < 0
                        level[w] = level[v] + 1
                        qt += 1; queue[qt] = w
                    end
                end
            end
            level[tt] < 0 && break
            for v in 1:V
                itp[v] = adjStart[v]
            end
            np = 0; v = s
            while true
                if v == tt
                    f = typemax(Int)
                    for j in 1:np
                        f = min(f, ecap[pe[j]])
                    end
                    for j in 1:np
                        e = pe[j]; ecap[e] -= f
                        r = isodd(e) ? e + 1 : e - 1
                        ecap[r] += f
                    end
                    flow += f
                    np = 0; v = s
                    continue
                end
                advanced = false
                while itp[v] < adjStart[v+1]
                    e = adjList[itp[v]]; w = eto[e]
                    if ecap[e] > 0 && level[w] == level[v] + 1
                        np += 1; pe[np] = e; v = w; advanced = true
                        break
                    end
                    itp[v] += 1
                end
                if !advanced
                    v == s && break
                    level[v] = -1
                    e = pe[np]; np -= 1
                    v = eto[isodd(e) ? e + 1 : e - 1]
                    itp[v] += 1
                end
            end
        end
        return flow
    end

    function mf_reach!(mark, s, adjStart, adjList, eto, ecap, queue)
        fill!(mark, false)
        mark[s] = true; qh = 1; qt = 1; queue[1] = s
        while qh <= qt
            v = queue[qh]; qh += 1
            for idx in adjStart[v]:(adjStart[v+1]-1)
                e = adjList[idx]; w = eto[e]
                if ecap[e] > 0 && !mark[w]
                    mark[w] = true; qt += 1; queue[qt] = w
                end
            end
        end
        return nothing
    end

    function closure_eval!(inset, lam, m, b, u, glob, eto, ecap, nE, adjStart, adjList, level, itp, queue, pe, mark, isc)
        for i in 1:m
            w = (b[i] - lam * u[glob[i]]) * isc
            w = clamp(w, -1.0e12, 1.0e12)
            wi = round(Int, w)
            ecap[2*i-1] = wi > 0 ? wi : 0
            ecap[2*i] = 0
            ecap[2*m+2*i-1] = wi < 0 ? -wi : 0
            ecap[2*m+2*i] = 0
        end
        x = 4*m + 1
        while x < nE
            ecap[x] = BIGC; ecap[x+1] = 0; x += 2
        end
        mf_maxflow!(m + 2, m + 1, m + 2, adjStart, adjList, eto, ecap, level, itp, queue, pe)
        mf_reach!(mark, m + 1, adjStart, adjList, eto, ecap, queue)
        for i in 1:m
            inset[i] = mark[i]
        end
        return nothing
    end

    function fits_set(set, m, glob, A, capk, hi, rho)
        for k in capk
            s = 0.0; a = A[k]
            for i in 1:m
                if set[i]
                    s += a[glob[i]]
                end
            end
            if s > rho * hi[k] + TOL
                return false
            end
        end
        return true
    end

    function rows_ok(Ss, lo, hi, K)
        for k in 1:K
            if Ss[k] > hi[k] + TOL || Ss[k] < lo[k] - TOL
                return false
            end
        end
        return true
    end

    function construct(D, muU, muL, rho, overfill, umode, deadline)
        N = D.N; T = D.T
        P = zeros(Int, N)
        rawS = [zeros(length(D.rowsA[t])) for t in 1:T]
        cnt = zeros(Int, N)
        loc = zeros(Int, N)
        veps = 1e-3 * D.NVs
        for t in 1:T
            time() > deadline && break
            A = D.rowsA[t]; lo = D.rowsLo[t]; hi = D.rowsHi[t]; K = length(A); sc = D.rowSc[t]
            u = umode == 1 ? D.u1[t] : D.u2[t]
            capk = D.capk[t]
            glob = Int[]
            for n in 1:N
                if P[n] == 0
                    push!(glob, n); loc[n] = length(glob)
                else
                    loc[n] = 0
                end
            end
            m = length(glob)
            m == 0 && break
            b = zeros(m)
            for i in 1:m
                n = glob[i]; v = D.NV[n, t]
                for k in 1:K
                    mk = muU[t][k] - muL[t][k]
                    if mk != 0.0
                        v -= mk * A[k][n]
                    end
                end
                b[i] = v
            end
            npe = 0
            for i in 1:m, p in D.preds[glob[i]]
                if P[p] == 0
                    npe += 1
                end
            end
            nE = 4*m + 2*npe
            V = m + 2
            eto = zeros(Int, nE); efrom = zeros(Int, nE); ecap = zeros(Int, nE)
            for i in 1:m
                eto[2*i-1] = i; efrom[2*i-1] = m + 1
                eto[2*i] = m + 1; efrom[2*i] = i
                eto[2*m+2*i-1] = m + 2; efrom[2*m+2*i-1] = i
                eto[2*m+2*i] = i; efrom[2*m+2*i] = m + 2
            end
            e = 4*m
            for i in 1:m
                for p in D.preds[glob[i]]
                    if P[p] == 0
                        j = loc[p]
                        eto[e+1] = j; efrom[e+1] = i
                        eto[e+2] = i; efrom[e+2] = j
                        e += 2
                    end
                end
            end
            deg = zeros(Int, V)
            for x in 1:nE
                deg[efrom[x]] += 1
            end
            adjStart = zeros(Int, V + 1); adjStart[1] = 1
            for v in 1:V
                adjStart[v+1] = adjStart[v] + deg[v]
            end
            fp = adjStart[1:V]
            adjList = zeros(Int, nE)
            for x in 1:nE
                v = efrom[x]; adjList[fp[v]] = x; fp[v] += 1
            end
            level = zeros(Int, V); itp = zeros(Int, V); queue = zeros(Int, V); pe = zeros(Int, V + 1); mark = fill(false, V)
            cl! = (set, lam) -> closure_eval!(set, lam, m, b, u, glob, eto, ecap, nE, adjStart, adjList, level, itp, queue, pe, mark, D.isc)
            cur = fill(false, m)
            cl!(cur, 0.0)
            pit = cur
            if !isempty(capk) && !fits_set(cur, m, glob, A, capk, hi, rho)
                lamhi = 0.0
                for i in 1:m
                    uu = u[glob[i]]
                    if uu > 0 && b[i] > 0
                        lamhi = max(lamhi, b[i] / uu)
                    end
                end
                lamhi = lamhi * 1.001 + 1.0
                hiset = fill(false, m)
                cl!(hiset, lamhi)
                kk = 0
                while !fits_set(hiset, m, glob, A, capk, hi, rho) && kk < 40
                    lamhi *= 2.0; cl!(hiset, lamhi); kk += 1
                end
                loset = copy(cur); lamlo = 0.0
                tmp = fill(false, m)
                for itb in 1:30
                    (lamhi - lamlo) <= 1e-7 * max(1.0, lamhi) && break
                    time() > deadline && break
                    mid = 0.5 * (lamlo + lamhi)
                    cl!(tmp, mid)
                    if fits_set(tmp, m, glob, A, capk, hi, rho)
                        lamhi = mid; copyto!(hiset, tmp)
                    else
                        lamlo = mid; copyto!(loset, tmp)
                    end
                end
                pit = overfill ? loset : hiset
            end
            mem = Int[]
            for i in 1:m
                if pit[i]
                    n = glob[i]; P[n] = t; push!(mem, n)
                end
            end
            for n in mem
                cnt[n] = 0
            end
            for n in mem, p in D.preds[n]
                if P[p] == t
                    cnt[p] += 1
                end
            end
            Ss = zeros(K)
            for n in mem, k in 1:K
                Ss[k] += A[k][n]
            end
            rawS[t] .= Ss
            while !rows_ok(Ss, lo, hi, K)
                V0 = 0.0
                for k in 1:K
                    V0 += (max(0.0, Ss[k] - hi[k]) + max(0.0, lo[k] - Ss[k])) / sc[k]
                end
                bestj = 0; bestsc = -Inf; fbj = 0; fbv = Inf; fcj = 0; fcd = -Inf
                for (j, n) in enumerate(mem)
                    cnt[n] == 0 || continue
                    Vn = 0.0
                    for k in 1:K
                        s2 = Ss[k] - A[k][n]
                        Vn += (max(0.0, s2 - hi[k]) + max(0.0, lo[k] - s2)) / sc[k]
                    end
                    d = V0 - Vn
                    val = D.NV[n, t]
                    if d > 1e-12
                        score = d / (max(val, 0.0) + veps) * (1.0 + 1e-3 * D.depth[n])
                        if score > bestsc
                            bestsc = score; bestj = j
                        end
                    elseif d >= -1e-12
                        if val < fbv
                            fbv = val; fbj = j
                        end
                    else
                        if d > fcd
                            fcd = d; fcj = j
                        end
                    end
                end
                j = bestj > 0 ? bestj : (fbj > 0 ? fbj : fcj)
                j == 0 && break
                n = mem[j]
                P[n] = 0
                for k in 1:K
                    Ss[k] -= A[k][n]
                end
                for p in D.preds[n]
                    if P[p] == t
                        cnt[p] -= 1
                    end
                end
                mem[j] = mem[end]; pop!(mem)
            end
            if !rows_ok(Ss, lo, hi, K)
                for n in mem
                    P[n] = 0
                end
                empty!(mem); fill!(Ss, 0.0)
                rows_ok(Ss, lo, hi, K) || continue
            end
            changed = true; passes = 0
            while changed && passes < 60
                changed = false; passes += 1
                cand = Int[]
                for n in 1:N
                    if P[n] == 0 && D.NV[n, t] > 1e-9
                        ok = true
                        for p in D.preds[n]
                            if P[p] == 0
                                ok = false; break
                            end
                        end
                        ok && push!(cand, n)
                    end
                end
                isempty(cand) && break
                sort!(cand, by = n -> -(D.NV[n, t] / (u[n] + 1e-6)))
                for n in cand
                    ok = true
                    for k in 1:K
                        s2 = Ss[k] + A[k][n]
                        if s2 > hi[k] + TOL || s2 < lo[k] - TOL
                            ok = false; break
                        end
                    end
                    if ok
                        P[n] = t
                        for k in 1:K
                            Ss[k] += A[k][n]
                        end
                        push!(mem, n); changed = true
                    end
                end
            end
            for n in mem
                cnt[n] = 0
            end
            for n in mem, p in D.preds[n]
                if P[p] == t
                    cnt[p] += 1
                end
            end
            changed = true
            while changed
                changed = false
                for j in length(mem):-1:1
                    j > length(mem) && continue
                    n = mem[j]
                    (cnt[n] == 0 && D.NV[n, t] < -1e-9) || continue
                    ok = true
                    for k in 1:K
                        s2 = Ss[k] - A[k][n]
                        if s2 > hi[k] + TOL || s2 < lo[k] - TOL
                            ok = false; break
                        end
                    end
                    ok || continue
                    P[n] = 0
                    for k in 1:K
                        Ss[k] -= A[k][n]
                    end
                    for p in D.preds[n]
                        if P[p] == t
                            cnt[p] -= 1
                        end
                    end
                    mem[j] = mem[end]; pop!(mem)
                    changed = true
                end
            end
        end
        return P, rawS
    end

    function objval(D, P)
        z = 0.0
        for n in 1:D.N
            t = P[n]
            if t > 0
                z += D.NV[n, t]
            end
        end
        return z
    end

    function verify(D, P)
        N = D.N; T = D.T
        for n in 1:N
            t = P[n]
            (t < 0 || t > T) && return false
            t == 0 && continue
            for p in D.preds[n]
                (P[p] == 0 || P[p] > t) && return false
            end
        end
        for t in 1:T
            K = length(D.rowsA[t])
            Ss = zeros(K)
            for n in 1:N
                if P[n] == t
                    for k in 1:K
                        Ss[k] += D.rowsA[t][k][n]
                    end
                end
            end
            rows_ok(Ss, D.rowsLo[t], D.rowsHi[t], K) || return false
        end
        return true
    end

    function to_vars(D, P)
        vars = Dict{String,Float64}()
        for nm in lr.original.variable_names
            s = String(nm)
            bt = get(D.name2bt, s, (0, 0))
            vars[s] = (bt[1] >= 1 && bt[1] <= length(P) && P[bt[1]] == bt[2]) ? 1.0 : 0.0
        end
        return vars
    end

    fallback = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution)
    D = parse_model()
    N = D.N; T = D.T
    total_dead = t_start + max(0.3, 0.88 * budget - 0.4)
    P0 = zeros(Int, N)
    for (nm, val) in feasible_solution
        if Float64(val) > 0.5
            bt = get(D.name2bt, String(nm), (0, 0))
            if bt[1] >= 1 && bt[1] <= N
                P0[bt[1]] = bt[2]
            end
        end
    end
    z0 = objval(D, P0)
    bestP = copy(P0); bestz = z0; found = false
    muU = [zeros(length(D.rowsA[t])) for t in 1:T]
    muL = [zeros(length(D.rowsA[t])) for t in 1:T]
    variants = [(1.0, false, 1), (1.0, true, 1), (1.0, false, 2), (1.0, true, 2), (0.95, false, 1), (0.95, true, 2)]
    cons_dead = t_start + 0.08 * (total_dead - t_start)
    iter = 0
    while time() < cons_dead && iter < 400
        iter += 1
        var = variants[(iter - 1) % length(variants) + 1]
        P, rawS = construct(D, muU, muL, var[1], var[2], var[3], cons_dead)
        z = objval(D, P)
        if z > bestz + 1e-9 && verify(D, P)
            bestP = P; bestz = z; found = true
        end
        alpha = max(0.02, 0.3 * 0.96^(iter - 1))
        for t in 1:T
            for k in 1:length(D.rowsA[t])
                (k in D.capk[t]) && continue
                s = rawS[t][k]; sc = D.rowSc[t][k]
                coef = alpha * D.NVs / sc
                hk = D.rowsHi[t][k]; lk = D.rowsLo[t][k]
                if isfinite(hk)
                    g = clamp((s - hk) / sc, -5.0, 5.0)
                    muU[t][k] = max(0.0, muU[t][k] + coef * g)
                end
                if isfinite(lk)
                    g = clamp((lk - s) / sc, -5.0, 5.0)
                    muL[t][k] = max(0.0, muL[t][k] + coef * g)
                end
            end
        end
    end

    EPS = 1e-6
    CMAX = 30
    maxNV = [T > 0 ? maximum(D.NV[n, :]) : 0.0 for n in 1:N]
    rng = UInt64(88172645463325252)
    function rnd(k::Int)
        rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        return Int((rng >> 33) % UInt64(max(k, 1))) + 1
    end
    function compS(P)
        S = [zeros(length(D.rowsA[t])) for t in 1:T]
        for n in 1:N
            t = P[n]
            if t > 0
                for k in 1:length(D.rowsA[t])
                    S[t][k] += D.rowsA[t][k][n]
                end
            end
        end
        return S
    end
    function lbf(P, n)
        lb = 1
        for p in D.preds[n]
            pp = P[p]
            pp == 0 && return T + 1
            if pp > lb
                lb = pp
            end
        end
        return lb
    end
    function ubf(P, n)
        ub = T; hs = false
        for s in D.succs[n]
            ps = P[s]
            if ps > 0
                hs = true
                if ps < ub
                    ub = ps
                end
            end
        end
        return ub, hs
    end
    function fit1(S, t, n, sg)
        A = D.rowsA[t]; lo = D.rowsLo[t]; hi = D.rowsHi[t]; St = S[t]
        for k in 1:length(A)
            s2 = St[k] + sg * A[k][n]
            if s2 > hi[k] + TOL || s2 < lo[k] - TOL
                return false
            end
        end
        return true
    end
    function fit2(S, t, nin, nout)
        A = D.rowsA[t]; lo = D.rowsLo[t]; hi = D.rowsHi[t]; St = S[t]
        for k in 1:length(A)
            s2 = St[k] + A[k][nin] - A[k][nout]
            if s2 > hi[k] + TOL || s2 < lo[k] - TOL
                return false
            end
        end
        return true
    end
    function app!(S, t, n, sg)
        A = D.rowsA[t]; St = S[t]
        for k in 1:length(A)
            St[k] += sg * A[k][n]
        end
        return nothing
    end

    function pass_single!(P, S, deadline)
        nm = 0
        for n in 1:N
            ((n & 63) == 0 && time() > deadline) && break
            t = P[n]
            lb = lbf(P, n)
            lb > T && continue
            if t == 0
                bt = 0; bv = EPS
                for t2 in lb:T
                    v = D.NV[n, t2]
                    v > bv || continue
                    fit1(S, t2, n, 1.0) || continue
                    bv = v; bt = t2
                end
                if bt > 0
                    P[n] = bt; app!(S, bt, n, 1.0); nm += 1
                end
            else
                fit1(S, t, n, -1.0) || continue
                ub, hs = ubf(P, n)
                cur = D.NV[n, t]; bt = -1; bd = EPS
                if !hs && -cur > bd
                    bt = 0; bd = -cur
                end
                for t2 in lb:ub
                    t2 == t && continue
                    d = D.NV[n, t2] - cur
                    d > bd || continue
                    fit1(S, t2, n, 1.0) || continue
                    bd = d; bt = t2
                end
                if bt >= 0
                    app!(S, t, n, -1.0); P[n] = bt
                    if bt > 0
                        app!(S, bt, n, 1.0)
                    end
                    nm += 1
                end
            end
        end
        return nm
    end

    function pass_swap!(P, S, deadline)
        nm = 0
        byp = [Int[] for _ in 1:T]
        for n in 1:N
            P[n] > 0 && push!(byp[P[n]], n)
        end
        for t1 in 1:(T-1)
            time() > deadline && break
            for n1 in byp[t1]
                P[n1] == t1 || continue
                ub1, hs1 = ubf(P, n1)
                v11 = D.NV[n1, t1]
                done = false
                for t2 in (t1+1):T
                    done && break
                    for n2 in byp[t2]
                        P[n2] == t2 || continue
                        v22 = D.NV[n2, t2]
                        v21 = D.NV[n2, t1]
                        gA = ub1 >= t2 ? D.NV[n1, t2] + v21 - v11 - v22 : -Inf
                        gB = hs1 ? -Inf : v21 - v22 - v11
                        (gA > EPS || gB > EPS) || continue
                        lbf(P, n2) <= t1 || continue
                        (n1 in D.preds[n2]) && continue
                        fit2(S, t1, n2, n1) || continue
                        okA = gA > EPS && fit2(S, t2, n1, n2)
                        okB = gB > EPS && fit1(S, t2, n2, -1.0)
                        if okA && (!okB || gA >= gB)
                            app!(S, t1, n1, -1.0); app!(S, t1, n2, 1.0); app!(S, t2, n2, -1.0); app!(S, t2, n1, 1.0)
                            P[n1] = t2; P[n2] = t1; nm += 1; done = true
                            break
                        elseif okB
                            app!(S, t1, n1, -1.0); app!(S, t1, n2, 1.0); app!(S, t2, n2, -1.0)
                            P[n1] = 0; P[n2] = t1; nm += 1; done = true
                            break
                        end
                    end
                end
            end
        end
        return nm
    end

    function pass_replace!(P, S, deadline)
        nm = 0
        byp = [Int[] for _ in 1:T]
        for n in 1:N
            P[n] > 0 && push!(byp[P[n]], n)
        end
        for n2 in 1:N
            ((n2 & 15) == 0 && time() > deadline) && break
            P[n2] == 0 || continue
            lb2 = lbf(P, n2)
            lb2 > T && continue
            bg = EPS; bt = 0; bn = 0; bt3 = -1
            for t in lb2:T
                v2 = D.NV[n2, t]
                for n1 in byp[t]
                    P[n1] == t || continue
                    base = v2 - D.NV[n1, t]
                    base + max(maxNV[n1], 0.0) > bg || continue
                    fit2(S, t, n2, n1) || continue
                    isp = n1 in D.preds[n2]
                    lb1 = lbf(P, n1)
                    ub1, hs1 = ubf(P, n1)
                    if !hs1 && !isp && base > bg
                        bg = base; bt = t; bn = n1; bt3 = 0
                    end
                    for t3 in lb1:ub1
                        (t3 == t || (isp && t3 > t)) && continue
                        g = base + D.NV[n1, t3]
                        g > bg || continue
                        fit1(S, t3, n1, 1.0) || continue
                        bg = g; bt = t; bn = n1; bt3 = t3
                    end
                end
            end
            if bn > 0
                app!(S, bt, bn, -1.0); app!(S, bt, n2, 1.0); P[n2] = bt; push!(byp[bt], n2)
                P[bn] = bt3
                if bt3 > 0
                    app!(S, bt3, bn, 1.0); push!(byp[bt3], bn)
                end
                nm += 1
            end
        end
        return nm
    end

    function pass_chain!(P, S, deadline)
        nm = 0
        mk = zeros(Int, N); stamp = 0
        placed = Tuple{Int,Int}[]
        for n in 1:N
            ((n & 15) == 0 && time() > deadline) && break
            P[n] == 0 || continue
            maxNV[n] > EPS || continue
            lbf(P, n) > T || continue
            stamp += 1
            C = [n]; mk[n] = stamp; h = 1; okc = true
            while h <= length(C) && okc
                c = C[h]; h += 1
                for p in D.preds[c]
                    if P[p] == 0 && mk[p] != stamp
                        mk[p] = stamp; push!(C, p)
                    end
                end
                if length(C) > CMAX
                    okc = false
                end
            end
            okc || continue
            ubv = 0.0
            for c in C
                ubv += maxNV[c]
            end
            ubv > EPS || continue
            sort!(C, by = c -> D.depth[c])
            lbC = 1
            for c in C, p in D.preds[c]
                if P[p] > lbC
                    lbC = P[p]
                end
            end
            bestg = EPS; bestA = Tuple{Int,Int}[]
            for t in lbC:T
                empty!(placed); g = 0.0; fail = false
                for c in C
                    lbc = lbf(P, c)
                    if lbc > t
                        fail = true; break
                    end
                    bt = 0; bv = -Inf
                    if c == n
                        if fit1(S, t, c, 1.0)
                            bt = t; bv = D.NV[c, t]
                        end
                    else
                        for t3 in lbc:t
                            v = D.NV[c, t3]
                            v > bv || continue
                            fit1(S, t3, c, 1.0) || continue
                            bv = v; bt = t3
                        end
                    end
                    if bt == 0
                        fail = true; break
                    end
                    P[c] = bt; app!(S, bt, c, 1.0); push!(placed, (c, bt)); g += bv
                end
                if !fail && g > bestg
                    bestg = g; bestA = copy(placed)
                end
                for (c, tc) in placed
                    app!(S, tc, c, -1.0); P[c] = 0
                end
            end
            if !isempty(bestA)
                for (c, tc) in bestA
                    P[c] = tc; app!(S, tc, c, 1.0)
                end
                nm += 1
            end
        end
        return nm
    end

    function ls!(P, S, deadline)
        tot = 0
        while time() < deadline
            m = pass_single!(P, S, deadline)
            m += pass_swap!(P, S, deadline)
            m += pass_replace!(P, S, deadline)
            if m == 0
                m += pass_chain!(P, S, deadline)
            end
            tot += m
            m == 0 && break
        end
        return tot
    end

    function perturb!(P, S)
        typ = rnd(3)
        if typ == 1
            k = 2 + rnd(6); done = 0; tries = 0
            while done < k && tries < 20 * k
                tries += 1
                n = rnd(N); t = P[n]
                lb = lbf(P, n)
                lb > T && continue
                if t == 0
                    t2 = lb + rnd(T - lb + 1) - 1
                    if fit1(S, t2, n, 1.0)
                        P[n] = t2; app!(S, t2, n, 1.0); done += 1
                    end
                else
                    ub, hs = ubf(P, n)
                    fit1(S, t, n, -1.0) || continue
                    nw = ub - lb + 1
                    nopt = nw + (hs ? 0 : 1)
                    nopt <= 0 && continue
                    r = rnd(nopt)
                    t2 = r <= nw ? lb + r - 1 : 0
                    t2 == t && continue
                    if t2 == 0 || fit1(S, t2, n, 1.0)
                        app!(S, t, n, -1.0); P[n] = t2
                        if t2 > 0
                            app!(S, t2, n, 1.0)
                        end
                        done += 1
                    end
                end
            end
        elseif typ == 2
            mkb = fill(false, N)
            for attempt in 1:6
                n = rnd(N)
                P[n] > 0 || continue
                cone = [n]; mkb[n] = true; h = 1; okc = true
                while h <= length(cone)
                    c = cone[h]; h += 1
                    for s in D.succs[c]
                        if P[s] > 0 && !mkb[s]
                            mkb[s] = true; push!(cone, s)
                        end
                    end
                    if length(cone) > 40
                        okc = false; break
                    end
                end
                if !okc
                    for c in cone
                        mkb[c] = false
                    end
                    continue
                end
                for c in cone
                    app!(S, P[c], c, -1.0)
                end
                ok = true
                for c in cone
                    t = P[c]
                    if !rows_ok(S[t], D.rowsLo[t], D.rowsHi[t], length(D.rowsA[t]))
                        ok = false; break
                    end
                end
                if ok
                    for c in cone
                        P[c] = 0
                    end
                    break
                else
                    for c in cone
                        app!(S, P[c], c, 1.0)
                    end
                    for c in cone
                        mkb[c] = false
                    end
                end
            end
        else
            if T >= 2
                t = rnd(T - 1)
                lst = [n for n in 1:N if P[n] == t]
                cnt = 0
                for _ in 1:length(lst)
                    cnt >= 4 && break
                    n = lst[rnd(length(lst))]
                    P[n] == t || continue
                    ub, hs = ubf(P, n)
                    ub > t || continue
                    (fit1(S, t, n, -1.0) && fit1(S, t + 1, n, 1.0)) || continue
                    app!(S, t, n, -1.0); app!(S, t + 1, n, 1.0); P[n] = t + 1; cnt += 1
                end
            end
        end
        return nothing
    end

    function rdelta(St, A, lo, hi, sc, nplus, nminus)
        dV = 0.0; dn = 0
        for k in 1:length(A)
            s = St[k]; a = A[k]
            d = 0.0
            if nplus > 0
                d += a[nplus]
            end
            if nminus > 0
                d -= a[nminus]
            end
            s2 = s + d
            v1 = s > hi[k] + TOL ? s - hi[k] : (s < lo[k] - TOL ? lo[k] - s : 0.0)
            v2 = s2 > hi[k] + TOL ? s2 - hi[k] : (s2 < lo[k] - TOL ? lo[k] - s2 : 0.0)
            dV += (v2 - v1) / sc[k]
            dn += (v2 > 0.0 ? 1 : 0) - (v1 > 0.0 ? 1 : 0)
        end
        return dV, dn
    end

    function sa_run(Pstart::Vector{Int}, deadline::Float64, T0f::Float64, Tff::Float64, w0::Float64, seed::Int)
        NVm = D.NV; prd = D.preds; suc = D.succs
        RA = D.rowsA; RL = D.rowsLo; RH = D.rowsHi; RS = D.rowSc
        P = copy(Pstart)
        S = compS(P)
        mem = [Int[] for _ in 1:T]
        pos = zeros(Int, N)
        for n in 1:N
            t = P[n]
            if t > 0
                push!(mem[t], n); pos[n] = length(mem[t])
            end
        end
        function cntviol(Sx)
            c = 0
            for t in 1:T, k in 1:length(RA[t])
                s = Sx[t][k]
                if s > RH[t][k] + TOL || s < RL[t][k] - TOL
                    c += 1
                end
            end
            return c
        end
        nviol = cntviol(S)
        z = objval(D, P)
        bestPl = copy(P); bestzl = nviol == 0 ? z : -Inf
        MULT = UInt64(6364136223846793005); INC = UInt64(1442695040888963407)
        rs = UInt64(seed) * UInt64(2654435761) + UInt64(12345)
        w = w0
        T0 = max(T0f * D.NVs, 1e-9); Tf = max(Tff * D.NVs, 1e-12)
        tb = time(); dur = max(1e-3, deadline - tb)
        temp = T0
        it = 0; infe = 0
        wmin = 0.05 * D.NVs; wmax = 1000.0 * D.NVs
        while true
            it += 1
            if nviol > 0
                infe += 1
            end
            if (it & 255) == 0
                tn = time()
                tn >= deadline && break
                temp = T0 * (Tf / T0)^((tn - tb) / dur)
                if (it & 1023) == 0
                    if infe > 400
                        w = min(w * 1.15, wmax)
                    elseif infe < 30
                        w = max(w * 0.93, wmin)
                    end
                    infe = 0
                end
                if (it & 262143) == 0
                    S = compS(P); nviol = cntviol(S); z = objval(D, P)
                end
            end
            rs = rs * MULT + INC
            n = Int((rs >> 33) % UInt64(N)) + 1
            mv = Int((rs >> 25) & UInt64(0xff))
            rs = rs * MULT + INC
            rr = rs >> 33
            t1 = P[n]
            lb = 1; okp = true
            for p in prd[n]
                pp = P[p]
                if pp == 0
                    okp = false; break
                end
                if pp > lb
                    lb = pp
                end
            end
            okp || continue
            ub = T; hs = false
            for s in suc[n]
                ps = P[s]
                if ps > 0
                    hs = true
                    if ps < ub
                        ub = ps
                    end
                end
            end
            nwin = ub - lb + 1
            if mv < 180 || t1 == 0
                nopt = nwin + (hs ? 0 : 1)
                nopt <= 1 && continue
                r = Int(rr % UInt64(nopt)) + 1
                t2 = r <= nwin ? lb + r - 1 : 0
                t2 == t1 && continue
                dz = (t2 > 0 ? NVm[n, t2] : 0.0) - (t1 > 0 ? NVm[n, t1] : 0.0)
                dV = 0.0; dn = 0
                if t1 > 0
                    a1, b1 = rdelta(S[t1], RA[t1], RL[t1], RH[t1], RS[t1], 0, n)
                    dV += a1; dn += b1
                end
                if t2 > 0
                    a2, b2 = rdelta(S[t2], RA[t2], RL[t2], RH[t2], RS[t2], n, 0)
                    dV += a2; dn += b2
                end
                dF = dz - w * dV
                acc = dF >= 0.0
                if !acc
                    rs = rs * MULT + INC
                    acc = Float64(rs >> 11) * 1.1102230246251565e-16 < exp(dF / temp)
                end
                acc || continue
                if t1 > 0
                    app!(S, t1, n, -1.0)
                    L = mem[t1]; pidx = pos[n]; lst = L[end]; L[pidx] = lst; pos[lst] = pidx; pop!(L); pos[n] = 0
                end
                if t2 > 0
                    app!(S, t2, n, 1.0)
                    push!(mem[t2], n); pos[n] = length(mem[t2])
                end
                P[n] = t2; z += dz; nviol += dn
            else
                nwin <= 1 && continue
                r = Int(rr % UInt64(nwin - 1)) + 1
                t2 = lb + r - 1
                if t2 >= t1
                    t2 += 1
                end
                L2 = mem[t2]
                isempty(L2) && continue
                rs = rs * MULT + INC
                n2 = L2[Int((rs >> 33) % UInt64(length(L2))) + 1]
                ((n2 in prd[n]) || (n in prd[n2])) && continue
                lb2 = 1
                for p in prd[n2]
                    if P[p] > lb2
                        lb2 = P[p]
                    end
                end
                lb2 <= t1 || continue
                ub2 = T
                for s in suc[n2]
                    ps = P[s]
                    if ps > 0 && ps < ub2
                        ub2 = ps
                    end
                end
                ub2 >= t1 || continue
                dz = NVm[n, t2] + NVm[n2, t1] - NVm[n, t1] - NVm[n2, t2]
                a1, b1 = rdelta(S[t1], RA[t1], RL[t1], RH[t1], RS[t1], n2, n)
                a2, b2 = rdelta(S[t2], RA[t2], RL[t2], RH[t2], RS[t2], n, n2)
                dV = a1 + a2; dn = b1 + b2
                dF = dz - w * dV
                acc = dF >= 0.0
                if !acc
                    rs = rs * MULT + INC
                    acc = Float64(rs >> 11) * 1.1102230246251565e-16 < exp(dF / temp)
                end
                acc || continue
                app!(S, t1, n, -1.0); app!(S, t1, n2, 1.0); app!(S, t2, n2, -1.0); app!(S, t2, n, 1.0)
                p1 = pos[n]; p2 = pos[n2]
                mem[t1][p1] = n2; mem[t2][p2] = n; pos[n] = p2; pos[n2] = p1
                P[n] = t2; P[n2] = t1; z += dz; nviol += dn
            end
            if nviol == 0 && z > bestzl + 1e-9
                copyto!(bestPl, P); bestzl = z
            end
        end
        return bestPl, bestzl
    end

    sa_runs = 0; sa_imp = 0; ils_iters = 0; nls = 0
    if N > 0 && T > 0 && time() < total_dead
        Pt = copy(bestP); St = compS(Pt)
        nls += ls!(Pt, St, min(total_dead, time() + 0.05 * max(0.0, total_dead - time())))
        zt = objval(D, Pt)
        if zt > bestz + 1e-9 && verify(D, Pt)
            bestP = copy(Pt); bestz = zt; found = true
        end
        sa_dead = time() + 0.65 * max(0.0, total_dead - time())
        params = ((0.10, 0.001), (0.05, 0.0008), (0.20, 0.001), (0.07, 0.0005))
        nr = clamp(floor(Int, max(0.0, sa_dead - time()) / 2.5), 1, 4)
        for r in 1:nr
            now = time()
            now >= sa_dead && break
            seg = now + (sa_dead - now) / (nr - r + 1)
            pr = params[(r - 1) % length(params) + 1]
            Ps, zs = sa_run(copy(bestP), seg, pr[1], pr[2], D.NVs, 1000 + 7919 * r)
            sa_runs += 1
            if zs > -Inf
                Ss = compS(Ps)
                nls += ls!(Ps, Ss, min(total_dead, time() + max(0.2, 0.05 * max(0.0, total_dead - time()))))
                zq = objval(D, Ps)
                if zq > bestz + 1e-9 && verify(D, Ps)
                    bestP = copy(Ps); bestz = zq; found = true; sa_imp += 1
                end
            end
        end
        Pc = copy(bestP); zc = bestz
        noimp = 0
        thr = 5e-4 * max(abs(bestz), 1.0)
        while time() < total_dead
            ils_iters += 1
            Pn = copy(Pc); Sn = compS(Pn)
            perturb!(Pn, Sn)
            nls += ls!(Pn, Sn, total_dead)
            zn = objval(D, Pn)
            if zn > bestz + 1e-9 && verify(D, Pn)
                bestP = copy(Pn); bestz = zn; found = true; noimp = 0
                Pc = Pn; zc = zn
            else
                noimp += 1
                if zn >= zc - thr && verify(D, Pn)
                    Pc = Pn; zc = zn
                end
                if noimp % 40 == 0
                    Pc = copy(bestP); zc = bestz
                end
            end
        end
    end

    diag = Dict{String,Any}("iterations" => iter, "sa_runs" => sa_runs, "sa_imp" => sa_imp, "ils_iters" => ils_iters, "ls_moves" => nls, "start_obj" => z0, "best_obj" => bestz, "elapsed" => time() - t_start)
    if found && bestz > z0 + 1e-9 && verify(D, bestP)
        return Dict{String,Any}("method" => "agent_generated", "variables" => to_vars(D, bestP), "diagnostics" => diag)
    end
    diag["returned"] = "input"
    return Dict{String,Any}("method" => "agent_generated", "variables" => fallback, "diagnostics" => diag)
end