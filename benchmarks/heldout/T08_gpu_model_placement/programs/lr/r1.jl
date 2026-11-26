function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bcfg = get(primal_cfg, "max_runtime_sec", 30.0)
    bcfg isa Real && (budget = Float64(bcfg))
    deadline = t0 + 0.3 * budget
    model = lr.original.model
    vnames = String[string(x) for x in lr.original.variable_names]
    nodes_found = Int[]
    for nm in vnames
        if startswith(nm, "s_")
            r = tryparse(Int, nm[3:end])
            r === nothing || push!(nodes_found, r)
        end
    end
    n = isempty(nodes_found) ? 0 : maximum(nodes_found)
    if n == 0
        z = Dict{String,Float64}(nm => 0.0 for nm in vnames)
        return Dict{String,Any}("method" => "agent_generated", "variables" => z, "diagnostics" => Dict{String,Any}("note" => "no_nodes"))
    end
    kk = zeros(Int, n)
    for nm in vnames
        if startswith(nm, "b_")
            pr = split(nm, "_")
            if length(pr) == 3
                ii = tryparse(Int, pr[2]); jj = tryparse(Int, pr[3])
                if ii !== nothing && jj !== nothing && 1 <= ii <= n && jj >= 1
                    kk[ii] = max(kk[ii], jj)
                end
            end
        end
    end
    for i in 1:n
        kk[i] = max(kk[i], 1)
    end
    partial = any(nm -> startswith(nm, "cond1_"), vnames)
    cmap = Dict{String,Any}()
    for rec in lr.original.constraint_data
        cmap[string(rec.name)] = rec
    end
    L = 0
    if haskey(cmap, "c1b_1")
        L = round(Int, Float64(cmap["c1b_1"].rhs))
    end
    if L < 1
        sv0 = variable_by_name(model, "s_1")
        if sv0 !== nothing && has_upper_bound(sv0)
            L = round(Int, upper_bound(sv0)) + 1
        end
    end
    L = max(L, 1)
    Tc = [zeros(Float64, kk[i]) for i in 1:n]
    Ssrc = zeros(n); Ssnk = zeros(n); Scc = zeros(n, n)
    conlist = Tuple{String,Vector{Tuple{String,Float64}},Float64}[]
    for (Ft, St) in list_of_constraint_types(model)
        Ft == AffExpr || continue
        for cref in all_constraints(model, Ft, St)
            cn = name(cref)
            fobj = constraint_object(cref).func
            terms = Tuple{String,Float64}[]
            for (v, c) in fobj.terms
                push!(terms, (name(v), Float64(c)))
            end
            push!(conlist, (cn, terms, Float64(fobj.constant)))
            if startswith(cn, "c3_")
                for (vn, c) in terms
                    if startswith(vn, "b_")
                        pr = split(vn, "_")
                        length(pr) == 3 || continue
                        ii = tryparse(Int, pr[2]); jj = tryparse(Int, pr[3])
                        if ii !== nothing && jj !== nothing && 1 <= ii <= n && 1 <= jj <= kk[ii]
                            Tc[ii][jj] = abs(c)
                        end
                    end
                end
            elseif startswith(cn, "c5_")
                pr = split(cn, "_")
                if length(pr) == 3
                    u = tryparse(Int, pr[2]); w = tryparse(Int, pr[3])
                    if u !== nothing && w !== nothing
                        dn = "d_$(u)_$(w)"
                        cp = 0.0
                        for (vn, c) in terms
                            vn == dn && (cp = abs(c))
                        end
                        if u == 0 && 1 <= w <= n
                            Ssrc[w] = cp
                        elseif w == n + 1 && 1 <= u <= n
                            Ssnk[u] = cp
                        elseif 1 <= u <= n && 1 <= w <= n && u != w
                            Scc[u, w] = cp
                        end
                    end
                end
            end
        end
    end
    NN = 2 * n + 2
    function maxflow!(cap::Matrix{Float64})
        Fm = zeros(NN, NN)
        tot = 0.0
        par = zeros(Int, NN)
        q = zeros(Int, NN)
        it = 0
        while it < 100000
            it += 1
            fill!(par, 0); par[1] = 1
            q[1] = 1; qh = 1; qt = 1
            while qh <= qt && par[2] == 0
                u = q[qh]; qh += 1
                for v in 1:NN
                    if par[v] == 0 && cap[u, v] - Fm[u, v] > 1e-9
                        par[v] = u; qt += 1; q[qt] = v
                    end
                end
            end
            par[2] == 0 && break
            dl = Inf; y = 2
            while y != 1
                u = par[y]; dl = min(dl, cap[u, y] - Fm[u, y]); y = u
            end
            y = 2
            while y != 1
                u = par[y]; Fm[u, y] += dl; Fm[y, u] -= dl; y = u
            end
            tot += dl
        end
        return tot, Fm
    end
    function evalflow(ps::Vector{Int}, pj::Vector{Int})
        cap = zeros(NN, NN)
        for i in 1:n
            pj[i] >= 1 || continue
            cap[2+i, 2+n+i] = Tc[i][pj[i]]
            ps[i] == 0 && (cap[1, 2+i] = Ssrc[i])
            ps[i] + pj[i] == L && (cap[2+n+i, 2] = Ssnk[i])
        end
        for i in 1:n
            pj[i] >= 1 || continue
            ei = ps[i] + pj[i]
            for m in 1:n
                (m != i && pj[m] >= 1) || continue
                ok = partial ? (ps[m] <= ei && ps[m] + pj[m] >= ei + 1) : (ps[m] == ei)
                ok && (cap[2+n+i, 2+m] = Scc[i, m])
            end
        end
        tot, Fm = maxflow!(cap)
        return tot, Fm, cap
    end
    function build_solution(ps::Vector{Int}, pj::Vector{Int})
        tot, Fm, cap = evalflow(ps, pj)
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        function sv!(nm, x)
            haskey(vals, nm) && (vals[nm] = Float64(x) + 0.0)
            nothing
        end
        obj = 0.0
        for i in 1:n
            sv!("s_$i", ps[i])
            sv!("b_$(i)_$(pj[i])", 1.0)
            ei = ps[i] + pj[i]
            if ps[i] == 0
                sv!("d_0_$i", 1.0)
                fl = clamp(Fm[1, 2+i], 0.0, cap[1, 2+i])
                sv!("f_0_$i", fl); obj += fl
            end
            if ei == L
                sv!("d_$(i)_$(n+1)", 1.0)
                sv!("f_$(i)_$(n+1)", clamp(Fm[2+n+i, 2], 0.0, cap[2+n+i, 2]))
            end
            for m in 1:n
                m == i && continue
                em = ps[m] + pj[m]
                c1 = ps[m] <= ei; c2 = em >= ei + 1
                ok = partial ? (c1 && c2) : (ps[m] == ei)
                if partial
                    sv!("cond1_$(i)_$(m)", c1 ? 1.0 : 0.0)
                    sv!("cond2_$(i)_$(m)", c2 ? 1.0 : 0.0)
                end
                if ok
                    sv!("d_$(i)_$(m)", 1.0)
                    sv!("f_$(i)_$(m)", clamp(Fm[2+n+i, 2+m], 0.0, cap[2+n+i, 2+m]))
                end
            end
        end
        return vals, obj
    end
    function verify(vals)
        worst = 0.0
        for (cn, terms, cst) in conlist
            rec = get(cmap, cn, nothing)
            rec === nothing && continue
            lhs = cst
            for (vn, c) in terms
                lhs += c * get(vals, vn, 0.0)
            end
            rhs = Float64(rec.rhs); sn = rec.sense
            viol = sn == :leq ? lhs - rhs : (sn == :geq ? rhs - lhs : abs(lhs - rhs))
            worst = max(worst, viol / max(1.0, abs(rhs)))
        end
        return worst
    end
    function pipeline_dp(avail::Vector{Int}, aff)
        path = Tuple{Int,Int,Int}[]
        isempty(avail) && return (0.0, path)
        P = L + 1
        val = fill(-1.0, P, n); afs = zeros(P, n)
        parp = zeros(Int, P, n); pari = zeros(Int, P, n)
        sts = zeros(Int, P, n); stj = zeros(Int, P, n)
        function upd!(e, m, v, a, pp, pi_, s_, j_)
            c = val[e+1, m]
            tl = 1e-9 * max(1.0, abs(v))
            if c < 0 || v > c + tl || (abs(v - c) <= tl && a > afs[e+1, m] + 1e-12)
                val[e+1, m] = v; afs[e+1, m] = a; parp[e+1, m] = pp; pari[e+1, m] = pi_
                sts[e+1, m] = s_; stj[e+1, m] = j_
            end
            nothing
        end
        for m in avail
            Ssrc[m] > 1e-12 || continue
            for jj in 1:min(kk[m], L)
                v = min(Ssrc[m], Tc[m][jj]); v > 1e-12 || continue
                upd!(jj, m, v, aff(0, m, 0, jj), 0, 0, 0, jj)
            end
        end
        used = falses(n)
        for p in 1:(L-1)
            for i in avail
                v0 = val[p+1, i]; v0 > 0 || continue
                fill!(used, false)
                pp = p; ii = i; g = 0
                while ii != 0 && g <= n + 1
                    used[ii] = true
                    np_ = parp[pp+1, ii]; ni = pari[pp+1, ii]
                    pp = np_; ii = ni; g += 1
                end
                a0 = afs[p+1, i]
                for m in avail
                    used[m] && continue
                    lk = Scc[i, m]; lk > 1e-12 || continue
                    vb = min(v0, lk)
                    if partial
                        for e2 in (p+1):min(L, p + kk[m])
                            for jj in (e2 - p):min(kk[m], e2)
                                v = min(vb, Tc[m][jj]); v > 1e-12 || continue
                                s2 = e2 - jj
                                upd!(e2, m, v, a0 + aff(i, m, s2, jj), p, i, s2, jj)
                            end
                        end
                    else
                        for jj in 1:min(kk[m], L - p)
                            v = min(vb, Tc[m][jj]); v > 1e-12 || continue
                            upd!(p + jj, m, v, a0 + aff(i, m, p, jj), p, i, p, jj)
                        end
                    end
                end
            end
        end
        bestv = 0.0; besta = -Inf; bi = 0
        for i in avail
            v0 = val[P, i]; v0 > 0 || continue
            v = min(v0, Ssnk[i]); v > 1e-12 || continue
            tl = 1e-9 * max(1.0, abs(v))
            if bi == 0 || v > bestv + tl || (abs(v - bestv) <= tl && afs[P, i] > besta + 1e-12)
                bestv = v; besta = afs[P, i]; bi = i
            end
        end
        if bi != 0
            pp = L; ii = bi; g = 0
            while ii != 0 && g <= n + 1
                push!(path, (ii, sts[pp+1, ii], stj[pp+1, ii]))
                np_ = parp[pp+1, ii]; ni = pari[pp+1, ii]
                pp = np_; ii = ni; g += 1
            end
            reverse!(path)
            return (bestv, path)
        end
        srt = sort(avail, by = i -> (-kk[i], i))
        pos = 0
        for i in srt
            pos >= L && break
            jj = min(kk[i], L - pos)
            jj >= 1 || continue
            push!(path, (i, pos, jj)); pos += jj
        end
        pos == L || return (0.0, Tuple{Int,Int,Int}[])
        return (0.0, path)
    end
    function attach!(ps::Vector{Int}, pj::Vector{Int}, todo::Vector{Int}, deffn, affn, dl::Float64)
        cur = evalflow(ps, pj)[1]
        for u in todo
            pj[u] = 0
            bestc = (-1, -1); bestf = cur; besta = -Inf
            if time() < dl
                ss = Set{Int}([0]); es = Set{Int}([L])
                for m in 1:n
                    (m != u && pj[m] >= 1) || continue
                    push!(ss, ps[m] + pj[m]); push!(es, ps[m]); push!(es, ps[m] + pj[m])
                    partial && push!(ss, ps[m])
                end
                cl = Tuple{Int,Int}[]
                for jj in 1:min(kk[u], L)
                    for s in ss
                        (s >= 0 && s + jj <= L) && push!(cl, (s, jj))
                    end
                    for e in es
                        s = e - jj
                        (s >= 0 && s + jj <= L) && push!(cl, (s, jj))
                    end
                end
                cl = sort(unique(cl))
                tl = 1e-7 * max(1.0, cur)
                for (s, jj) in cl
                    time() < dl || break
                    ps[u] = s; pj[u] = jj
                    fv = evalflow(ps, pj)[1]
                    a = affn(u, s, jj)
                    if fv > cur + tl && (bestc[1] < 0 || fv > bestf + tl || (abs(fv - bestf) <= tl && a > besta))
                        bestc = (s, jj); bestf = fv; besta = a
                    end
                end
            end
            if bestc[1] >= 0
                ps[u] = bestc[1]; pj[u] = bestc[2]; cur = bestf
            else
                s0, j0 = deffn(u)
                ps[u] = s0; pj[u] = j0
                cur = evalflow(ps, pj)[1]
            end
        end
        return cur
    end
    function todict(x)
        d = Dict{String,Float64}()
        if x isa AbstractDict
            for (kn, v) in x
                (v isa Real && isfinite(v)) && (d[string(kn)] = Float64(v))
            end
        end
        return d
    end
    rawv = todict(get(raw_data, "variables", nothing))
    ag = get(raw_data, "aggregate_primal", nothing)
    aggv = ag isa AbstractDict ? todict(get(ag, "variables", nothing)) : Dict{String,Float64}()
    lrv = isempty(aggv) ? rawv : aggv
    gl(d, nm) = get(d, nm, 0.0)
    sbar = zeros(n); bA = [zeros(kk[i]) for i in 1:n]
    wuse = zeros(n); dA = zeros(n, n); dsrc = zeros(n)
    for i in 1:n
        sbar[i] = gl(lrv, "s_$i")
        for j in 1:kk[i]
            bA[i][j] = gl(lrv, "b_$(i)_$(j)")
        end
        wuse[i] += gl(lrv, "f_0_$i")
        dsrc[i] = gl(lrv, "d_0_$i")
        for m in 1:n
            m == i && continue
            wuse[i] += gl(lrv, "f_$(m)_$(i)")
            dA[m, i] = gl(lrv, "d_$(m)_$(i)")
        end
    end
    wmax = maximum(wuse)
    wn = wmax > 1e-12 ? wuse ./ wmax : zeros(n)
    dualA = zeros(n, n)
    try
        duals = get(raw_data, "dual_variables", nothing)
        rd = lr.relaxed_data
        if duals isa AbstractVector && length(duals) == length(rd)
            for t in 1:length(rd)
                pr = split(string(rd[t].name), "_")
                length(pr) == 3 || continue
                ii = tryparse(Int, pr[2]); mm = tryparse(Int, pr[3])
                (ii !== nothing && mm !== nothing && 1 <= ii <= n && 1 <= mm <= n) || continue
                xv = duals[t]
                (xv isa Real && isfinite(xv)) || continue
                dualA[ii, mm] += abs(Float64(xv))
            end
        end
    catch
    end
    dmx = maximum(dualA)
    dmx > 1e-12 && (dualA ./= dmx)
    pfreq = [Dict{Tuple{Int,Int},Int}() for _ in 1:n]
    niter = 0
    try
        its = get(raw_data, "iterates", nothing)
        if its isa AbstractVector
            for itv in its
                itv isa AbstractDict || continue
                iv = todict(get(itv, "variables", nothing))
                niter += 1
                for i in 1:n
                    jb = 0
                    for j in 1:kk[i]
                        get(iv, "b_$(i)_$(j)", 0.0) > 0.5 && (jb = j)
                    end
                    jb > 0 || continue
                    key = (round(Int, get(iv, "s_$i", 0.0)), jb)
                    pfreq[i][key] = get(pfreq[i], key, 0) + 1
                end
            end
        end
    catch
    end
    nit = max(niter, 1)
    function aff_lr(ip, m, s, jj)
        a = (jj <= kk[m] ? bA[m][jj] : 0.0) + 1.0 / (1.0 + abs(s - sbar[m])) + 0.1 * wn[m] - 5.0
        a += ip == 0 ? dsrc[m] : (dA[ip, m] + 0.5 * dualA[ip, m])
        a += 0.5 * get(pfreq[m], (s, jj), 0) / nit
        return a
    end
    function aff_node(u, s, jj)
        return (jj <= kk[u] ? bA[u][jj] : 0.0) + 1.0 / (1.0 + abs(s - sbar[u])) + 0.5 * get(pfreq[u], (s, jj), 0) / nit
    end
    function lr_place(src::Dict{String,Float64})
        ps = zeros(Int, n); pj = ones(Int, n)
        for i in 1:n
            bj = 1; bv = -Inf
            for j in 1:kk[i]
                v = get(src, "b_$(i)_$(j)", 0.0)
                if v > bv + 1e-12
                    bv = v; bj = j
                end
            end
            bj = min(bj, L)
            ps[i] = clamp(round(Int, get(src, "s_$i", 0.0)), 0, L - bj)
            pj[i] = bj
        end
        return ps, pj
    end
    order = sort(collect(1:n), by = i -> (-wuse[i], sbar[i], i))
    psA, pjA = lr_place(lrv)
    lrdef = u -> (psA[u], pjA[u])
    function build_pipes(multi::Bool)
        ps = zeros(Int, n); pj = zeros(Int, n)
        avail = copy(order)
        np = 0
        while !isempty(avail) && time() < deadline
            bn, path = pipeline_dp(avail, aff_lr)
            isempty(path) && break
            inp = falses(n)
            for (i, s, j) in path
                ps[i] = s; pj[i] = j; inp[i] = true
            end
            avail = [i for i in avail if !inp[i]]
            np += 1
            multi || break
        end
        attach!(ps, pj, avail, lrdef, aff_node, deadline)
        for i in 1:n
            if pj[i] < 1
                ps[i] = psA[i]; pj[i] = pjA[i]
            end
        end
        return ps, pj, np
    end
    cands = Tuple{String,Vector{Int},Vector{Int}}[]
    np1 = 0
    try
        a1, b1, np1 = build_pipes(true)
        push!(cands, ("pipes_multi", a1, b1))
        a2, b2, np2 = build_pipes(false)
        push!(cands, ("pipes_single", a2, b2))
    catch
    end
    push!(cands, ("lr_agg", psA, pjA))
    if !isempty(rawv)
        psR, pjR = lr_place(rawv)
        push!(cands, ("lr_raw", psR, pjR))
    end
    bi = 1; bvl = -1.0
    flows = Dict{String,Any}()
    for t in 1:length(cands)
        cd = cands[t]
        v = evalflow(cd[2], cd[3])[1]
        flows[cd[1]] = v
        if v > bvl + 1e-7 * max(1.0, abs(bvl))
            bvl = v; bi = t
        end
    end
    chosen, ps, pj = cands[bi]
    vals, obj = build_solution(ps, pj)
    viol = verify(vals)
    if viol > 1e-6
        tv, tobj = build_solution(zeros(Int, n), ones(Int, n))
        if verify(tv) <= 1e-6
            vals = tv; obj = tobj; chosen = "trivial"
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("chosen" => chosen, "flow" => obj, "cand_flows" => flows, "pipes" => np1, "violation" => viol, "time" => time() - t0))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bcfg = get(primal_cfg, "max_runtime_sec", 30.0)
    bcfg isa Real && (budget = Float64(bcfg))
    hard_end = t0 + 0.7 * budget - 0.1
    fsd = Dict{String,Float64}()
    for (kn, v) in feasible_solution
        v isa Real && (fsd[string(kn)] = Float64(v))
    end
    keep = Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => Dict{String,Any}("improved" => false))
    result = try
        model = lr.original.model
        vnames = String[string(x) for x in lr.original.variable_names]
        nodes_found = Int[]
        for nm in vnames
            if startswith(nm, "s_")
                r = tryparse(Int, nm[3:end])
                r === nothing || push!(nodes_found, r)
            end
        end
        n = isempty(nodes_found) ? 0 : maximum(nodes_found)
        n == 0 && return keep
        kk = zeros(Int, n)
        for nm in vnames
            if startswith(nm, "b_")
                pr = split(nm, "_")
                if length(pr) == 3
                    ii = tryparse(Int, pr[2]); jj = tryparse(Int, pr[3])
                    if ii !== nothing && jj !== nothing && 1 <= ii <= n && jj >= 1
                        kk[ii] = max(kk[ii], jj)
                    end
                end
            end
        end
        for i in 1:n
            kk[i] = max(kk[i], 1)
        end
        partial = any(nm -> startswith(nm, "cond1_"), vnames)
        cmap = Dict{String,Any}()
        for rec in lr.original.constraint_data
            cmap[string(rec.name)] = rec
        end
        L = 0
        if haskey(cmap, "c1b_1")
            L = round(Int, Float64(cmap["c1b_1"].rhs))
        end
        if L < 1
            sv0 = variable_by_name(model, "s_1")
            if sv0 !== nothing && has_upper_bound(sv0)
                L = round(Int, upper_bound(sv0)) + 1
            end
        end
        L = max(L, 1)
        Tc = [zeros(Float64, kk[i]) for i in 1:n]
        Ssrc = zeros(n); Ssnk = zeros(n); Scc = zeros(n, n)
        conlist = Tuple{String,Vector{Tuple{String,Float64}},Float64}[]
        for (Ft, St) in list_of_constraint_types(model)
            Ft == AffExpr || continue
            for cref in all_constraints(model, Ft, St)
                cn = name(cref)
                fobj = constraint_object(cref).func
                terms = Tuple{String,Float64}[]
                for (v, c) in fobj.terms
                    push!(terms, (name(v), Float64(c)))
                end
                push!(conlist, (cn, terms, Float64(fobj.constant)))
                if startswith(cn, "c3_")
                    for (vn, c) in terms
                        if startswith(vn, "b_")
                            pr = split(vn, "_")
                            length(pr) == 3 || continue
                            ii = tryparse(Int, pr[2]); jj = tryparse(Int, pr[3])
                            if ii !== nothing && jj !== nothing && 1 <= ii <= n && 1 <= jj <= kk[ii]
                                Tc[ii][jj] = abs(c)
                            end
                        end
                    end
                elseif startswith(cn, "c5_")
                    pr = split(cn, "_")
                    if length(pr) == 3
                        u = tryparse(Int, pr[2]); w = tryparse(Int, pr[3])
                        if u !== nothing && w !== nothing
                            dn = "d_$(u)_$(w)"
                            cp = 0.0
                            for (vn, c) in terms
                                vn == dn && (cp = abs(c))
                            end
                            if u == 0 && 1 <= w <= n
                                Ssrc[w] = cp
                            elseif w == n + 1 && 1 <= u <= n
                                Ssnk[u] = cp
                            elseif 1 <= u <= n && 1 <= w <= n && u != w
                                Scc[u, w] = cp
                            end
                        end
                    end
                end
            end
        end
        NN = 2 * n + 2
        function maxflow!(cap::Matrix{Float64})
            Fm = zeros(NN, NN)
            tot = 0.0
            par = zeros(Int, NN)
            q = zeros(Int, NN)
            it = 0
            while it < 100000
                it += 1
                fill!(par, 0); par[1] = 1
                q[1] = 1; qh = 1; qt = 1
                while qh <= qt && par[2] == 0
                    u = q[qh]; qh += 1
                    for v in 1:NN
                        if par[v] == 0 && cap[u, v] - Fm[u, v] > 1e-9
                            par[v] = u; qt += 1; q[qt] = v
                        end
                    end
                end
                par[2] == 0 && break
                dl = Inf; y = 2
                while y != 1
                    u = par[y]; dl = min(dl, cap[u, y] - Fm[u, y]); y = u
                end
                y = 2
                while y != 1
                    u = par[y]; Fm[u, y] += dl; Fm[y, u] -= dl; y = u
                end
                tot += dl
            end
            return tot, Fm
        end
        function evalflow(ps::Vector{Int}, pj::Vector{Int})
            cap = zeros(NN, NN)
            for i in 1:n
                pj[i] >= 1 || continue
                cap[2+i, 2+n+i] = Tc[i][pj[i]]
                ps[i] == 0 && (cap[1, 2+i] = Ssrc[i])
                ps[i] + pj[i] == L && (cap[2+n+i, 2] = Ssnk[i])
            end
            for i in 1:n
                pj[i] >= 1 || continue
                ei = ps[i] + pj[i]
                for m in 1:n
                    (m != i && pj[m] >= 1) || continue
                    ok = partial ? (ps[m] <= ei && ps[m] + pj[m] >= ei + 1) : (ps[m] == ei)
                    ok && (cap[2+n+i, 2+m] = Scc[i, m])
                end
            end
            tot, Fm = maxflow!(cap)
            return tot, Fm, cap
        end
        function build_solution(ps::Vector{Int}, pj::Vector{Int})
            tot, Fm, cap = evalflow(ps, pj)
            vals = Dict{String,Float64}()
            for nm in vnames
                vals[nm] = 0.0
            end
            function sv!(nm, x)
                haskey(vals, nm) && (vals[nm] = Float64(x) + 0.0)
                nothing
            end
            obj = 0.0
            for i in 1:n
                sv!("s_$i", ps[i])
                sv!("b_$(i)_$(pj[i])", 1.0)
                ei = ps[i] + pj[i]
                if ps[i] == 0
                    sv!("d_0_$i", 1.0)
                    fl = clamp(Fm[1, 2+i], 0.0, cap[1, 2+i])
                    sv!("f_0_$i", fl); obj += fl
                end
                if ei == L
                    sv!("d_$(i)_$(n+1)", 1.0)
                    sv!("f_$(i)_$(n+1)", clamp(Fm[2+n+i, 2], 0.0, cap[2+n+i, 2]))
                end
                for m in 1:n
                    m == i && continue
                    em = ps[m] + pj[m]
                    c1 = ps[m] <= ei; c2 = em >= ei + 1
                    ok = partial ? (c1 && c2) : (ps[m] == ei)
                    if partial
                        sv!("cond1_$(i)_$(m)", c1 ? 1.0 : 0.0)
                        sv!("cond2_$(i)_$(m)", c2 ? 1.0 : 0.0)
                    end
                    if ok
                        sv!("d_$(i)_$(m)", 1.0)
                        sv!("f_$(i)_$(m)", clamp(Fm[2+n+i, 2+m], 0.0, cap[2+n+i, 2+m]))
                    end
                end
            end
            return vals, obj
        end
        function verify(vals)
            worst = 0.0
            for (cn, terms, cst) in conlist
                rec = get(cmap, cn, nothing)
                rec === nothing && continue
                lhs = cst
                for (vn, c) in terms
                    lhs += c * get(vals, vn, 0.0)
                end
                rhs = Float64(rec.rhs); sn = rec.sense
                viol = sn == :leq ? lhs - rhs : (sn == :geq ? rhs - lhs : abs(lhs - rhs))
                worst = max(worst, viol / max(1.0, abs(rhs)))
            end
            return worst
        end
        function pipeline_dp(avail::Vector{Int}, aff)
            path = Tuple{Int,Int,Int}[]
            isempty(avail) && return (0.0, path)
            P = L + 1
            val = fill(-1.0, P, n); afs = zeros(P, n)
            parp = zeros(Int, P, n); pari = zeros(Int, P, n)
            sts = zeros(Int, P, n); stj = zeros(Int, P, n)
            function upd!(e, m, v, a, pp, pi_, s_, j_)
                c = val[e+1, m]
                tl = 1e-9 * max(1.0, abs(v))
                if c < 0 || v > c + tl || (abs(v - c) <= tl && a > afs[e+1, m] + 1e-12)
                    val[e+1, m] = v; afs[e+1, m] = a; parp[e+1, m] = pp; pari[e+1, m] = pi_
                    sts[e+1, m] = s_; stj[e+1, m] = j_
                end
                nothing
            end
            for m in avail
                Ssrc[m] > 1e-12 || continue
                for jj in 1:min(kk[m], L)
                    v = min(Ssrc[m], Tc[m][jj]); v > 1e-12 || continue
                    upd!(jj, m, v, aff(0, m, 0, jj), 0, 0, 0, jj)
                end
            end
            used = falses(n)
            for p in 1:(L-1)
                for i in avail
                    v0 = val[p+1, i]; v0 > 0 || continue
                    fill!(used, false)
                    pp = p; ii = i; g = 0
                    while ii != 0 && g <= n + 1
                        used[ii] = true
                        np_ = parp[pp+1, ii]; ni = pari[pp+1, ii]
                        pp = np_; ii = ni; g += 1
                    end
                    a0 = afs[p+1, i]
                    for m in avail
                        used[m] && continue
                        lk = Scc[i, m]; lk > 1e-12 || continue
                        vb = min(v0, lk)
                        if partial
                            for e2 in (p+1):min(L, p + kk[m])
                                for jj in (e2 - p):min(kk[m], e2)
                                    v = min(vb, Tc[m][jj]); v > 1e-12 || continue
                                    s2 = e2 - jj
                                    upd!(e2, m, v, a0 + aff(i, m, s2, jj), p, i, s2, jj)
                                end
                            end
                        else
                            for jj in 1:min(kk[m], L - p)
                                v = min(vb, Tc[m][jj]); v > 1e-12 || continue
                                upd!(p + jj, m, v, a0 + aff(i, m, p, jj), p, i, p, jj)
                            end
                        end
                    end
                end
            end
            bestv = 0.0; besta = -Inf; bi = 0
            for i in avail
                v0 = val[P, i]; v0 > 0 || continue
                v = min(v0, Ssnk[i]); v > 1e-12 || continue
                tl = 1e-9 * max(1.0, abs(v))
                if bi == 0 || v > bestv + tl || (abs(v - bestv) <= tl && afs[P, i] > besta + 1e-12)
                    bestv = v; besta = afs[P, i]; bi = i
                end
            end
            if bi != 0
                pp = L; ii = bi; g = 0
                while ii != 0 && g <= n + 1
                    push!(path, (ii, sts[pp+1, ii], stj[pp+1, ii]))
                    np_ = parp[pp+1, ii]; ni = pari[pp+1, ii]
                    pp = np_; ii = ni; g += 1
                end
                reverse!(path)
                return (bestv, path)
            end
            srt = sort(avail, by = i -> (-kk[i], i))
            pos = 0
            for i in srt
                pos >= L && break
                jj = min(kk[i], L - pos)
                jj >= 1 || continue
                push!(path, (i, pos, jj)); pos += jj
            end
            pos == L || return (0.0, Tuple{Int,Int,Int}[])
            return (0.0, path)
        end
        function attach!(ps::Vector{Int}, pj::Vector{Int}, todo::Vector{Int}, deffn, affn, dl::Float64)
            cur = evalflow(ps, pj)[1]
            for u in todo
                pj[u] = 0
                bestc = (-1, -1); bestf = cur; besta = -Inf
                if time() < dl
                    ss = Set{Int}([0]); es = Set{Int}([L])
                    for m in 1:n
                        (m != u && pj[m] >= 1) || continue
                        push!(ss, ps[m] + pj[m]); push!(es, ps[m]); push!(es, ps[m] + pj[m])
                        partial && push!(ss, ps[m])
                    end
                    cl = Tuple{Int,Int}[]
                    for jj in 1:min(kk[u], L)
                        for s in ss
                            (s >= 0 && s + jj <= L) && push!(cl, (s, jj))
                        end
                        for e in es
                            s = e - jj
                            (s >= 0 && s + jj <= L) && push!(cl, (s, jj))
                        end
                    end
                    cl = sort(unique(cl))
                    tl = 1e-7 * max(1.0, cur)
                    for (s, jj) in cl
                        time() < dl || break
                        ps[u] = s; pj[u] = jj
                        fv = evalflow(ps, pj)[1]
                        a = affn(u, s, jj)
                        if fv > cur + tl && (bestc[1] < 0 || fv > bestf + tl || (abs(fv - bestf) <= tl && a > besta))
                            bestc = (s, jj); bestf = fv; besta = a
                        end
                    end
                end
                if bestc[1] >= 0
                    ps[u] = bestc[1]; pj[u] = bestc[2]; cur = bestf
                else
                    s0, j0 = deffn(u)
                    ps[u] = s0; pj[u] = j0
                    cur = evalflow(ps, pj)[1]
                end
            end
            return cur
        end
        dlr = Ref{Float64}(hard_end)
        ps0v = zeros(Int, n); pj0v = ones(Int, n)
        for i in 1:n
            bj = 1; bv = -Inf
            for j in 1:kk[i]
                v = get(fsd, "b_$(i)_$(j)", 0.0)
                if v > bv + 1e-12
                    bv = v; bj = j
                end
            end
            bj = min(bj, L)
            sx = get(fsd, "s_$i", 0.0)
            isfinite(sx) || (sx = 0.0)
            ps0v[i] = clamp(round(Int, sx), 0, L - bj); pj0v[i] = bj
        end
        orig_obj = 0.0
        for i in 1:n
            orig_obj += get(fsd, "f_0_$i", 0.0)
        end
        start_flow = evalflow(ps0v, pj0v)[1]
        tolf(x) = 1e-7 * max(1.0, abs(x))
        function apply_ch(ps0, pj0, ch)
            qs = copy(ps0); qj = copy(pj0)
            for (u, s, j) in ch
                (1 <= u <= n && 1 <= j <= kk[u] && s >= 0 && s + j <= L) || return nothing
                qs[u] = s; qj[u] = j
            end
            return (qs, qj)
        end
        function eval_group(ps0, pj0, grp, base)
            bv = base; bq = nothing
            for ch in grp
                time() < dlr[] || break
                r = apply_ch(ps0, pj0, ch)
                r === nothing && continue
                v = evalflow(r[1], r[2])[1]
                if v > bv + tolf(bv)
                    bv = v; bq = r
                end
            end
            return bv, bq
        end
        function hill(ps_in::Vector{Int}, pj_in::Vector{Int})
            local ps = copy(ps_in)
            local pj = copy(pj_in)
            local nacc = 0
            while time() < dlr[]
                cur, Fm, cap = evalflow(ps, pj)
                thr = [max(0.0, Fm[2+i, 2+n+i]) for i in 1:n]
                rs = falses(NN); rs[1] = true
                qq = [1]; h = 1
                while h <= length(qq)
                    u = qq[h]; h += 1
                    for v in 1:NN
                        if !rs[v] && cap[u, v] - Fm[u, v] > 1e-9
                            rs[v] = true; push!(qq, v)
                        end
                    end
                end
                isb = falses(n)
                for i in 1:n
                    ii = 2 + i; oo = 2 + n + i
                    (rs[ii] && !rs[oo] && cap[ii, oo] > 0) && (isb[i] = true)
                    (!rs[ii] && cap[1, ii] > 0) && (isb[i] = true)
                    (rs[oo] && !rs[2] && cap[oo, 2] > 0) && (isb[i] = true)
                    for m in 1:n
                        if m != i && cap[oo, 2+m] > 0 && rs[oo] && !rs[2+m]
                            isb[i] = true; isb[m] = true
                        end
                    end
                end
                bl = sort([i for i in 1:n if isb[i]], by = i -> (-thr[i], i))
                rest = sort([i for i in 1:n if !isb[i]], by = i -> (thr[i], i))
                accepted = false
                for b in vcat(bl, rest)
                    time() < dlr[] || break
                    sb = ps[b]; jb = pj[b]; eb = sb + jb
                    pc = copy(ps); jc = copy(pj)
                    affc = (ip, m, s, jj) -> ((pc[m] == s && jc[m] == jj) ? 1.0 : 0.0) - 5.0
                    affn = (u, s, jj) -> ((pc[u] == s && jc[u] == jj) ? 1.0 : 0.0)
                    newq = nothing; newv = cur
                    inR = falses(n); inR[b] = true
                    x = b; g = 0
                    while g < n
                        g += 1
                        bm = 0; bf = 1e-9
                        for m in 1:n
                            m == x && continue
                            fl = Fm[2+n+m, 2+x]
                            if fl > bf
                                bf = fl; bm = m
                            end
                        end
                        (bm == 0 || inR[bm]) && break
                        inR[bm] = true; x = bm
                    end
                    x = b; g = 0
                    while g < n
                        g += 1
                        bm = 0; bf = 1e-9
                        for m in 1:n
                            m == x && continue
                            fl = Fm[2+n+x, 2+m]
                            if fl > bf
                                bf = fl; bm = m
                            end
                        end
                        (bm == 0 || inR[bm]) && break
                        inR[bm] = true; x = bm
                    end
                    for i in 1:n
                        thr[i] <= 1e-9 && (inR[i] = true)
                    end
                    Rord = sort([i for i in 1:n if inR[i]], by = i -> (-thr[i], i))
                    qs = copy(ps); qj = copy(pj)
                    for i in Rord
                        qj[i] = 0
                    end
                    bn, path = pipeline_dp(Rord, affc)
                    inp = falses(n)
                    for (i, s, j) in path
                        qs[i] = s; qj[i] = j; inp[i] = true
                    end
                    remn = [i for i in Rord if !inp[i]]
                    vch = attach!(qs, qj, remn, u -> (pc[u], jc[u]), affn, dlr[])
                    if all(qj .>= 1) && vch > newv + tolf(newv)
                        newv = vch; newq = (qs, qj)
                    end
                    if newq === nothing
                        grp = Vector{Vector{Tuple{Int,Int,Int}}}()
                        ss = Set{Int}([0]); es = Set{Int}([L])
                        for m in 1:n
                            m == b && continue
                            push!(ss, ps[m] + pj[m]); push!(es, ps[m]); push!(es, ps[m] + pj[m])
                            partial && push!(ss, ps[m])
                        end
                        sl = sort(collect(ss)); el = sort(collect(es))
                        for jj in 1:min(kk[b], L)
                            for s in sl
                                push!(grp, [(b, s, jj)])
                            end
                            for e in el
                                push!(grp, [(b, e - jj, jj)])
                            end
                        end
                        v2, q2 = eval_group(ps, pj, grp, cur)
                        if q2 !== nothing
                            newv = v2; newq = q2
                        end
                    end
                    donors = sort([m for m in 1:n if m != b], by = m -> (thr[m], m))
                    if newq === nothing
                        for m in donors
                            time() < dlr[] || break
                            grp = Vector{Vector{Tuple{Int,Int,Int}}}()
                            sm = ps[m]; em = ps[m] + pj[m]
                            push!(grp, [(m, sb, jb)])
                            for jj in 1:kk[m]
                                push!(grp, [(m, sb, jj)]); push!(grp, [(m, eb - jj, jj)])
                            end
                            for xx in (sb+1):(eb-1)
                                push!(grp, [(b, sb, xx - sb), (m, xx, eb - xx)])
                                push!(grp, [(m, sb, xx - sb), (b, xx, eb - xx)])
                            end
                            push!(grp, [(b, sm, pj[m]), (m, sb, jb)])
                            for dd in 1:(jb-1)
                                push!(grp, [(b, sb + dd, jb - dd), (m, sm, sb + dd - sm)])
                                push!(grp, [(b, sb, jb - dd), (m, eb - dd, em - (eb - dd))])
                            end
                            v2, q2 = eval_group(ps, pj, grp, cur)
                            if q2 !== nothing
                                newv = v2; newq = q2
                                break
                            end
                        end
                    end
                    if newq === nothing && isb[b] && jb >= 3
                        dlist = donors[1:min(length(donors), 6)]
                        nd = length(dlist)
                        for a1 in 1:nd, a2 in (a1+1):nd
                            time() < dlr[] || break
                            m1 = dlist[a1]; m2 = dlist[a2]
                            grp = Vector{Vector{Tuple{Int,Int,Int}}}()
                            perms = [(b, m1, m2), (b, m2, m1), (m1, b, m2), (m2, b, m1), (m1, m2, b), (m2, m1, b)]
                            for (p1, p2, p3) in perms
                                for x1 in (sb+1):(eb-2), x2 in (x1+1):(eb-1)
                                    push!(grp, [(p1, sb, x1 - sb), (p2, x1, x2 - x1), (p3, x2, eb - x2)])
                                end
                            end
                            v2, q2 = eval_group(ps, pj, grp, cur)
                            if q2 !== nothing
                                newv = v2; newq = q2
                                break
                            end
                        end
                    end
                    if newq !== nothing
                        ps = newq[1]; pj = newq[2]
                        nacc += 1; accepted = true
                        break
                    end
                end
                accepted || break
            end
            return ps, pj, nacc
        end
        function anneal(s_in::Vector{Int}, j_in::Vector{Int}, f_in::Float64, sa_end::Float64)
            local cs = copy(s_in)
            local cj = copy(j_in)
            local cf = f_in
            local gs = copy(cs)
            local gj = copy(cj)
            local gf = cf
            local st = Ref{UInt64}(0x2545F4914F6CDD1D)
            local nev = 0
            local ncyc = 0
            local cyc_len = max(5000, 1000 * n)
            function rnd()
                xs_ = st[]
                xs_ = xor(xs_, xs_ << 13)
                xs_ = xor(xs_, xs_ >> 7)
                xs_ = xor(xs_, xs_ << 17)
                st[] = xs_
                return Float64(xs_ >> 11) / 9.007199254740992e15
            end
            ri(a, b) = a + min(b - a, floor(Int, rnd() * (b - a + 1)))
            while time() < sa_end
                ncyc += 1
                if ncyc > 1
                    cs = copy(gs); cj = copy(gj); cf = gf
                end
                local T0 = max(gf, 1.0) * (isodd(ncyc) ? 0.03 : 0.08)
                local T1 = max(gf, 1.0) * 0.0005
                local cyb_s = copy(cs)
                local cyb_j = copy(cj)
                local cyb_f = cf
                for itn in 1:cyc_len
                    ((itn & 63) == 0 && time() >= sa_end) && break
                    temp = T0 * (T1 / T0)^((itn - 1) / cyc_len)
                    u = ri(1, n)
                    m = 0
                    if n >= 2
                        m = ri(1, n - 1)
                        m >= u && (m += 1)
                    end
                    ku = min(kk[u], L)
                    osu = cs[u]; oju = cj[u]
                    m2 = 0; osm = 0; ojm = 0
                    r = rnd()
                    if r < 0.25
                        dd = ri(1, 3) * (rnd() < 0.5 ? -1 : 1)
                        cs[u] = osu + dd
                    elseif r < 0.45
                        dd = (rnd() < 0.5 ? -1 : 1) * (rnd() < 0.3 ? 2 : 1)
                        cj[u] = oju + dd
                        if rnd() >= 0.5
                            cs[u] = osu - dd
                        end
                    elseif r < 0.65 && m > 0
                        sm_ = cs[m]; em_ = cs[m] + cj[m]
                        jn = rnd() < 0.5 ? oju : ri(1, ku)
                        jn = min(jn, ku)
                        q = rnd()
                        if q < 0.35
                            cs[u] = em_
                        elseif q < 0.65
                            off = partial ? ri(0, max(0, cj[m] - 1)) : 0
                            cs[u] = sm_ + off - jn
                        elseif q < 0.85
                            cs[u] = em_ - jn
                        else
                            cs[u] = sm_
                        end
                        cj[u] = jn
                    elseif r < 0.82 && m > 0
                        eu = osu + oju
                        nb = 0; nbd = typemax(Int)
                        for w in 1:n
                            w == u && continue
                            dw = abs(cs[w] - eu)
                            if dw < nbd
                                nbd = dw; nb = w
                            end
                        end
                        m2 = (rnd() < 0.6 && nb > 0) ? nb : m
                        osm = cs[m2]; ojm = cj[m2]
                        dd = (rnd() < 0.5 ? -1 : 1) * (rnd() < 0.3 ? 2 : 1)
                        cj[u] = oju + dd
                        cs[m2] = osm + dd; cj[m2] = ojm - dd
                    elseif r < 0.92 && m > 0
                        m2 = m; osm = cs[m]; ojm = cj[m]
                        km = min(kk[m], L)
                        nju = min(ojm, ku); njm = min(oju, km)
                        cs[u] = osm + ojm - nju
                        cj[u] = nju
                        cs[m] = osu + oju - njm
                        cj[m] = njm
                    else
                        cj[u] = ri(1, ku)
                        cs[u] = ri(0, L - cj[u])
                    end
                    okv = (1 <= cj[u] <= ku) && cs[u] >= 0 && cs[u] + cj[u] <= L
                    if okv && m2 > 0
                        okv = (1 <= cj[m2] <= min(kk[m2], L)) && cs[m2] >= 0 && cs[m2] + cj[m2] <= L
                    end
                    same = cs[u] == osu && cj[u] == oju && (m2 == 0 || (cs[m2] == osm && cj[m2] == ojm))
                    if !okv || same
                        cs[u] = osu; cj[u] = oju
                        if m2 > 0
                            cs[m2] = osm; cj[m2] = ojm
                        end
                        continue
                    end
                    v = evalflow(cs, cj)[1]
                    nev += 1
                    if v >= cf || rnd() < exp((v - cf) / temp)
                        cf = v
                        if v > cyb_f + tolf(cyb_f)
                            cyb_s = copy(cs); cyb_j = copy(cj); cyb_f = v
                        end
                        if v > gf + tolf(gf)
                            gs = copy(cs); gj = copy(cj); gf = v
                        end
                    else
                        cs[u] = osu; cj[u] = oju
                        if m2 > 0
                            cs[m2] = osm; cj[m2] = ojm
                        end
                    end
                end
                time() < sa_end || break
                dlr[] = min(sa_end, time() + 1.0)
                hs, hj, _ = hill(cyb_s, cyb_j)
                hf = evalflow(hs, hj)[1]
                if hf > gf + tolf(gf)
                    gs = hs; gj = hj; gf = hf
                end
            end
            return gs, gj, gf, nev, ncyc
        end
        dlr[] = min(hard_end, t0 + 0.12 * budget)
        h1s, h1j, nacc1 = hill(ps0v, pj0v)
        h1f = evalflow(h1s, h1j)[1]
        sa_end = min(hard_end, t0 + 0.62 * budget)
        gs, gj, gf, nev, ncyc = anneal(h1s, h1j, h1f, sa_end)
        dlr[] = hard_end
        h2s, h2j, nacc2 = hill(gs, gj)
        h2f = evalflow(h2s, h2j)[1]
        bS = ps0v; bJ = pj0v; bF = start_flow
        if h1f > bF + tolf(bF)
            bS = h1s; bJ = h1j; bF = h1f
        end
        if gf > bF + tolf(bF)
            bS = gs; bJ = gj; bF = gf
        end
        if h2f > bF + tolf(bF)
            bS = h2s; bJ = h2j; bF = h2f
        end
        if bF > orig_obj + tolf(orig_obj)
            outv, outo = build_solution(bS, bJ)
            outviol = verify(outv)
            if outviol <= 1e-6 && outo > orig_obj + tolf(orig_obj)
                return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("improved" => true, "flow" => outo, "start_flow" => start_flow, "hill1" => h1f, "sa" => gf, "hill2" => h2f, "orig_obj" => orig_obj, "evals" => nev, "cycles" => ncyc, "time" => time() - t0))
            end
        end
        keep["diagnostics"] = Dict{String,Any}("improved" => false, "start_flow" => start_flow, "sa" => gf, "evals" => nev, "cycles" => ncyc)
        keep
    catch
        keep
    end
    return result
end