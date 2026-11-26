function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t_start + 0.2 * budget
    function parse_model(lr)
        model = lr.original.model
        vnames = [String(s) for s in lr.original.variable_names]
        nv = length(vnames)
        name2idx = Dict{String,Int}()
        for i in 1:nv
            name2idx[vnames[i]] = i
        end
        vref = Dict{VariableRef,Int}()
        for v in all_variables(model)
            j = get(name2idx, name(v), 0)
            if j > 0
                vref[v] = j
            end
        end
        sgn = occursin("min", lowercase(string(lr.original.objective_sense))) ? -1.0 : 1.0
        cobj = zeros(nv)
        of = objective_function(model)
        for (v, c) in of.terms
            j = get(vref, v, 0)
            if j > 0
                cobj[j] += Float64(c)
            end
        end
        okp = falses(nv); rb = zeros(Int, nv); rt = zeros(Int, nv); rd = zeros(Int, nv)
        for i in 1:nv
            p = split(vnames[i], '_')
            if length(p) == 4 && p[1] == "b"
                a = tryparse(Int, p[2]); b = tryparse(Int, p[3]); c = tryparse(Int, p[4])
                if a !== nothing && b !== nothing && c !== nothing
                    okp[i] = true; rb[i] = a; rt[i] = b; rd[i] = c
                end
            end
        end
        bl = sort(unique(rb[okp])); tl = sort(unique(rt[okp])); dl = sort(unique(rd[okp]))
        bm = Dict{Int,Int}(); tm = Dict{Int,Int}(); dm = Dict{Int,Int}()
        for (i, x) in enumerate(bl); bm[x] = i; end
        for (i, x) in enumerate(tl); tm[x] = i; end
        for (i, x) in enumerate(dl); dm[x] = i; end
        N = length(bl); T = length(tl); D = length(dl)
        kb = zeros(Int, nv); kt = zeros(Int, nv); kd = zeros(Int, nv)
        vk = zeros(Int, N, T, D)
        for i in 1:nv
            if okp[i]
                kb[i] = bm[rb[i]]; kt[i] = tm[rt[i]]; kd[i] = dm[rd[i]]
                vk[kb[i], kt[i], kd[i]] = i
            end
        end
        val = sgn .* cobj
        rv = Vector{Vector{Int}}(); rc = Vector{Vector{Float64}}(); rs = Int[]; rr = Float64[]
        for (F, S) in list_of_constraint_types(model)
            occursin("AffExpr", string(F)) || continue
            ss = string(S)
            kind = occursin("LessThan", ss) ? 1 : (occursin("GreaterThan", ss) ? 2 : (occursin("EqualTo", ss) ? 3 : (occursin("Interval", ss) ? 4 : 0)))
            kind == 0 && continue
            for cref in all_constraints(model, F, S)
                co = constraint_object(cref)
                f = co.func; st = co.set
                vs = Int[]; cs = Float64[]
                for (v, c) in f.terms
                    j = get(vref, v, 0)
                    if j > 0
                        push!(vs, j); push!(cs, Float64(c))
                    end
                end
                cst = Float64(f.constant)
                if kind == 1
                    push!(rv, vs); push!(rc, cs); push!(rs, 1); push!(rr, Float64(st.upper) - cst)
                elseif kind == 2
                    push!(rv, vs); push!(rc, cs); push!(rs, 2); push!(rr, Float64(st.lower) - cst)
                elseif kind == 3
                    push!(rv, vs); push!(rc, cs); push!(rs, 3); push!(rr, Float64(st.value) - cst)
                else
                    push!(rv, vs); push!(rc, cs); push!(rs, 1); push!(rr, Float64(st.upper) - cst)
                    push!(rv, copy(vs)); push!(rc, copy(cs)); push!(rs, 2); push!(rr, Float64(st.lower) - cst)
                end
            end
        end
        nr = length(rv)
        predsets = [Int[] for _ in 1:N]
        isres = falses(nr)
        for r in 1:nr
            rs[r] == 3 && continue
            vs = rv[r]; cs = rc[r]
            if rs[r] == 1 && abs(rr[r]) < 1e-9
                npos = 0; nneg = 0; posk = 0
                for i in eachindex(cs)
                    if cs[i] > 0
                        npos += 1; posk = vs[i]
                    elseif cs[i] < 0
                        nneg += 1
                    end
                end
                if npos == 1 && nneg >= 1 && kb[posk] > 0
                    l = kb[posk]
                    for i in eachindex(cs)
                        if cs[i] < 0 && kb[vs[i]] > 0 && kb[vs[i]] != l
                            push!(predsets[l], kb[vs[i]])
                        end
                    end
                    continue
                end
            end
            isres[r] = true
        end
        preds = [sort(unique(p)) for p in predsets]
        succs = [Int[] for _ in 1:N]
        for l in 1:N
            for p in preds[l]
                push!(succs[p], l)
            end
        end
        resid = findall(isres); R = length(resid)
        rsense = [rs[r] for r in resid]; rrhs = [rr[r] for r in resid]
        resv = [rv[r] for r in resid]; resc = [rc[r] for r in resid]
        rl = [Int[] for _ in 1:nv]; cl = [Float64[] for _ in 1:nv]
        for (j, r) in enumerate(resid)
            for i in eachindex(rv[r])
                push!(rl[rv[r][i]], j); push!(cl[rv[r][i]], rc[r][i])
            end
        end
        return (nv=nv, vnames=vnames, N=N, T=T, D=D, kb=kb, kt=kt, kd=kd, vk=vk, val=val, rv=rv, rc=rc, rs=rs, rr=rr, preds=preds, succs=succs, R=R, rsense=rsense, rrhs=rrhs, resv=resv, resc=resc, rl=rl, cl=cl, okp=okp)
    end
    function verify_sol(P, per, dst, xbase)
        x = copy(xbase)
        for n in 1:P.N
            x[P.vk[n, per[n], dst[n]]] = 1.0
        end
        for r in eachindex(P.rv)
            a = 0.0
            vs = P.rv[r]; cs = P.rc[r]
            for i in eachindex(vs)
                a += cs[i] * x[vs[i]]
            end
            h = P.rr[r]
            if P.rs[r] == 1
                a > h + 1e-6 && return false
            elseif P.rs[r] == 2
                a < h - 1e-6 && return false
            else
                abs(a - h) > 1e-6 && return false
            end
        end
        return true
    end
    P = parse_model(lr)
    N = P.N; T = P.T; D = P.D
    vk = P.vk; val = P.val; preds = P.preds; succs = P.succs
    R = P.R; rsense = P.rsense; rrhs = P.rrhs; rl = P.rl; cl = P.cl
    xbase = zeros(P.nv)
    function mkout(bper, bdst, diag)
        vars = Dict{String,Float64}()
        for i in 1:P.nv
            vars[P.vnames[i]] = xbase[i]
        end
        for n in 1:length(bper)
            if bper[n] > 0 && bdst[n] > 0 && vk[n, bper[n], bdst[n]] > 0
                vars[P.vnames[vk[n, bper[n], bdst[n]]]] = 1.0
            end
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
    end
    if N == 0 || T == 0 || D == 0
        return mkout(Int[], Int[], Dict{String,Any}("note" => "no blocks"))
    end
    maxv = fill(-Inf, N)
    for n in 1:N, t in 1:T, d in 1:D
        k = vk[n, t, d]
        if k > 0 && val[k] > maxv[n]
            maxv[n] = val[k]
        end
    end
    for n in 1:N
        if !isfinite(maxv[n])
            maxv[n] = 0.0
        end
    end
    capM = fill(Inf, T); wt = zeros(N)
    for r in 1:R
        rsense[r] == 1 || continue
        rrhs[r] > 0 || continue
        vs = P.resv[r]; cs = P.resc[r]
        isempty(vs) && continue
        all(c -> c >= 0, cs) || continue
        all(k -> P.okp[k], vs) || continue
        tt = P.kt[vs[1]]
        all(k -> P.kt[k] == tt, vs) || continue
        dseen = falses(D)
        for k in vs
            dseen[P.kd[k]] = true
        end
        all(dseen) || continue
        capM[tt] = min(capM[tt], rrhs[r])
        for i in eachindex(vs)
            n = P.kb[vs[i]]
            wt[n] = max(wt[n], cs[i])
        end
    end
    indeg = [length(preds[n]) for n in 1:N]
    function topo(key1::Vector{Float64}, key2::Vector{Float64})
        deg = copy(indeg); avail = Int[]
        for n in 1:N
            deg[n] == 0 && push!(avail, n)
        end
        ord = Int[]
        while !isempty(avail)
            bi = 1
            for i in 2:length(avail)
                a = avail[i]; b = avail[bi]
                if key1[a] < key1[b] || (key1[a] == key1[b] && (key2[a] < key2[b] || (key2[a] == key2[b] && a < b)))
                    bi = i
                end
            end
            n = avail[bi]; avail[bi] = avail[end]; pop!(avail)
            push!(ord, n)
            for s in succs[n]
                deg[s] -= 1
                deg[s] == 0 && push!(avail, s)
            end
        end
        if length(ord) < N
            seen = falses(N)
            for n in ord; seen[n] = true; end
            for n in 1:N
                seen[n] || push!(ord, n)
            end
        end
        return ord
    end
    nidx = Float64.(collect(1:N))
    ord0 = topo(zeros(N), nidx)
    lvl = zeros(N)
    for n in ord0
        for p in preds[n]
            lvl[n] = max(lvl[n], lvl[p] + 1.0)
        end
    end
    anc = [BitSet() for _ in 1:N]
    for n in ord0
        for p in preds[n]
            union!(anc[n], anc[p]); push!(anc[n], p)
        end
    end
    desc = [BitSet() for _ in 1:N]
    for n in reverse(ord0)
        for s in succs[n]
            union!(desc[n], desc[s]); push!(desc[n], s)
        end
    end
    pre = zeros(T); suf = zeros(T)
    acc = 0.0
    for t in 1:T
        acc += capM[t]; pre[t] = acc
    end
    acc = 0.0
    for t in T:-1:1
        acc += capM[t]; suf[t] = acc
    end
    Ew = fill(1, N); Lw = fill(T, N)
    for n in 1:N
        ta = wt[n]
        for a in anc[n]; ta += wt[a]; end
        e = T
        for t in 1:T
            if pre[t] >= ta - 1e-6
                e = t; break
            end
        end
        td = wt[n]
        for a in desc[n]; td += wt[a]; end
        l = 1
        for t in T:-1:1
            if suf[t] >= td - 1e-6
                l = t; break
            end
        end
        if e > l
            e = 1; l = T
        end
        Ew[n] = e; Lw[n] = l
    end
    decl = zeros(N)
    for m in 1:N
        b1 = -Inf; bT = -Inf
        for d in 1:D
            k1 = vk[m, 1, d]
            if k1 > 0; b1 = max(b1, val[k1]); end
            k2 = vk[m, T, d]
            if k2 > 0; bT = max(bT, val[k2]); end
        end
        if isfinite(b1) && isfinite(bT) && T > 1
            decl[m] = max(0.0, (b1 - bT) / (T - 1))
        end
    end
    u = zeros(N)
    for n in reverse(ord0)
        s = 0.0
        for c in succs[n]
            s += (decl[c] + u[c]) / max(1, length(preds[c]))
        end
        u[n] = s
    end
    function fits(k, act)
        ks = rl[k]; cs = cl[k]
        for i in eachindex(ks)
            r = ks[i]; c = cs[i]
            if rsense[r] == 1
                if act[r] + c > rrhs[r] + 1e-9
                    return false
                end
            else
                if c < 0 && act[r] + c < rrhs[r] - 1e-9
                    return false
                end
            end
        end
        return true
    end
    function addk!(k, act, sv)
        ks = rl[k]; cs = cl[k]
        for i in eachindex(ks)
            act[ks[i]] += sv * cs[i]
        end
    end
    function adjv(k, n, t, lam, beta)
        s = val[k] - beta * u[n] * (t - 1)
        ks = rl[k]; cs = cl[k]
        for i in eachindex(ks)
            r = ks[i]
            if rsense[r] == 1
                s -= lam[r] * cs[i]
            else
                s += lam[r] * cs[i]
            end
        end
        return s
    end
    function pick(n, lo, hi, mode, lam, beta, act)
        bt = 0; bd = 0; bs = -Inf
        for t in lo:hi
            for d in 1:D
                k = vk[n, t, d]
                k == 0 && continue
                fits(k, act) || continue
                s = mode == 0 ? adjv(k, n, t, lam, beta) : val[k]
                if s > bs
                    bs = s; bt = t; bd = d
                end
            end
            if mode == 1 && bt > 0
                break
            end
        end
        return bt, bd
    end
    function sched!(ord, lam, beta, mode, per, dst, act, rper, ract)
        fill!(per, 0); fill!(dst, 0); fill!(act, 0.0); fill!(rper, 0); fill!(ract, 0.0)
        ok = true; dualv = 0.0
        for n in ord
            if mode == 0
                rpm = 1
                for p in preds[n]; rpm = max(rpm, rper[p]); end
                lo = max(rpm, Ew[n]); hi = Lw[n] >= lo ? Lw[n] : T
                bs = -Inf; bt = 0; bd = 0
                for t in lo:hi, d in 1:D
                    k = vk[n, t, d]
                    k == 0 && continue
                    s = adjv(k, n, t, lam, beta)
                    if s > bs
                        bs = s; bt = t; bd = d
                    end
                end
                if bt == 0
                    for t in rpm:T, d in 1:D
                        k = vk[n, t, d]
                        k == 0 && continue
                        s = adjv(k, n, t, lam, beta)
                        if s > bs
                            bs = s; bt = t; bd = d
                        end
                    end
                end
                if bt > 0
                    rper[n] = bt; dualv += bs; addk!(vk[n, bt, bd], ract, 1.0)
                else
                    rper[n] = T
                end
            end
            ok || continue
            pm = 1
            for p in preds[n]; pm = max(pm, per[p]); end
            lo = max(pm, Ew[n]); hi = Lw[n] >= lo ? Lw[n] : T
            bt, bd = pick(n, lo, hi, mode, lam, beta, act)
            if bt == 0 && hi < T
                bt, bd = pick(n, hi + 1, T, mode, lam, beta, act)
            end
            if bt == 0 && lo > pm
                bt, bd = pick(n, pm, lo - 1, mode, lam, beta, act)
            end
            if bt == 0
                ok = false
                if mode != 0
                    break
                end
                continue
            end
            per[n] = bt; dst[n] = bd; addk!(vk[n, bt, bd], act, 1.0)
        end
        return ok, dualv
    end
    function sched_back!(ord, per, dst, act)
        fill!(per, 0); fill!(dst, 0); fill!(act, 0.0)
        for idx in length(ord):-1:1
            n = ord[idx]
            sm = T
            for s in succs[n]; sm = min(sm, per[s]); end
            bt = 0; bd = 0
            for t in sm:-1:1
                bs = -Inf
                for d in 1:D
                    k = vk[n, t, d]
                    k == 0 && continue
                    if fits(k, act) && val[k] > bs
                        bs = val[k]; bt = t; bd = d
                    end
                end
                bt > 0 && break
            end
            bt == 0 && return false
            per[n] = bt; dst[n] = bd; addk!(vk[n, bt, bd], act, 1.0)
        end
        return true
    end
    per = zeros(Int, N); dst = zeros(Int, N); act = zeros(R); rper = zeros(Int, N); ract = zeros(R)
    best_obj = -Inf; have = false
    best_per = zeros(Int, N); best_dst = zeros(Int, N)
    function consider!()
        o = 0.0
        for n in 1:N
            o += val[vk[n, per[n], dst[n]]]
        end
        if o > best_obj + 1e-9 && verify_sol(P, per, dst, xbase)
            best_obj = o; have = true
            copyto!(best_per, per); copyto!(best_dst, dst)
        end
    end
    orders = Vector{Vector{Int}}()
    push!(orders, topo(lvl, -maxv))
    push!(orders, topo(-maxv ./ max.(wt, 1.0), nidx))
    push!(orders, topo(-(maxv .+ u .* (T - 1)), nidx))
    push!(orders, topo(Float64.(Ew), -maxv))
    push!(orders, topo(lvl, -wt))
    push!(orders, topo(nidx, nidx))
    lam = zeros(R); g = zeros(R)
    for o in orders
        ok, _ = sched!(o, lam, 0.0, 1, per, dst, act, rper, ract)
        ok && consider!()
    end
    if !have
        for o in orders
            if sched_back!(o, per, dst, act)
                consider!()
            end
        end
    end
    combos = Tuple{Int,Float64}[]
    for b in (0.0, 0.5, 1.0)
        for oi in 1:length(orders)
            push!(combos, (oi, b))
        end
    end
    nc = length(combos)
    total_it = 0
    for ci in 1:nc
        oi, beta = combos[ci]
        tnow = time()
        tnow >= deadline && break
        cend = tnow + (deadline - tnow) / (nc - ci + 1)
        fill!(lam, 0.0)
        theta = 2.0; bestdual = Inf; noimp = 0; it = 0
        while it < 300 && time() < cend
            it += 1; total_it += 1
            ok, dualv = sched!(orders[oi], lam, beta, 0, per, dst, act, rper, ract)
            ok && consider!()
            Ld = dualv; gn = 0.0
            for r in 1:R
                if rsense[r] == 1
                    Ld += lam[r] * rrhs[r]; g[r] = ract[r] - rrhs[r]
                else
                    Ld -= lam[r] * rrhs[r]; g[r] = rrhs[r] - ract[r]
                end
                if lam[r] <= 0.0 && g[r] < 0.0
                    g[r] = 0.0
                end
                gn += g[r]^2
            end
            gn < 1e-12 && break
            if Ld < bestdual - 1e-9
                bestdual = Ld; noimp = 0
            else
                noimp += 1
                if noimp >= 5
                    theta *= 0.5; noimp = 0
                end
            end
            lb = have ? best_obj : Ld - 0.05 * abs(Ld) - 1.0
            gap = max(Ld - lb, 1e-3 * max(1.0, abs(Ld)))
            step = theta * gap / gn
            for r in 1:R
                lam[r] = max(0.0, lam[r] + step * g[r])
            end
            theta < 1e-4 && break
        end
    end
    diag = Dict{String,Any}("feasible" => have, "iters" => total_it, "best_obj" => (have ? best_obj : 0.0))
    if !have
        for n in 1:N
            if best_per[n] == 0
                for t in 1:T, d in 1:D
                    if best_per[n] == 0 && vk[n, t, d] > 0
                        best_per[n] = t; best_dst[n] = d
                    end
                end
            end
        end
    end
    return mkout(best_per, best_dst, diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t_start + 0.85 * budget
    dlr = Ref(t_start + 0.25 * budget)
    function parse_model(lr)
        model = lr.original.model
        vnames = [String(s) for s in lr.original.variable_names]
        nv = length(vnames)
        name2idx = Dict{String,Int}()
        for i in 1:nv
            name2idx[vnames[i]] = i
        end
        vref = Dict{VariableRef,Int}()
        for v in all_variables(model)
            j = get(name2idx, name(v), 0)
            if j > 0
                vref[v] = j
            end
        end
        sgn = occursin("min", lowercase(string(lr.original.objective_sense))) ? -1.0 : 1.0
        cobj = zeros(nv)
        of = objective_function(model)
        for (v, c) in of.terms
            j = get(vref, v, 0)
            if j > 0
                cobj[j] += Float64(c)
            end
        end
        okp = falses(nv); rb = zeros(Int, nv); rt = zeros(Int, nv); rd = zeros(Int, nv)
        for i in 1:nv
            p = split(vnames[i], '_')
            if length(p) == 4 && p[1] == "b"
                a = tryparse(Int, p[2]); b = tryparse(Int, p[3]); c = tryparse(Int, p[4])
                if a !== nothing && b !== nothing && c !== nothing
                    okp[i] = true; rb[i] = a; rt[i] = b; rd[i] = c
                end
            end
        end
        bl = sort(unique(rb[okp])); tl = sort(unique(rt[okp])); dl = sort(unique(rd[okp]))
        bm = Dict{Int,Int}(); tm = Dict{Int,Int}(); dm = Dict{Int,Int}()
        for (i, x) in enumerate(bl); bm[x] = i; end
        for (i, x) in enumerate(tl); tm[x] = i; end
        for (i, x) in enumerate(dl); dm[x] = i; end
        N = length(bl); T = length(tl); D = length(dl)
        kb = zeros(Int, nv); kt = zeros(Int, nv); kd = zeros(Int, nv)
        vk = zeros(Int, N, T, D)
        for i in 1:nv
            if okp[i]
                kb[i] = bm[rb[i]]; kt[i] = tm[rt[i]]; kd[i] = dm[rd[i]]
                vk[kb[i], kt[i], kd[i]] = i
            end
        end
        val = sgn .* cobj
        rv = Vector{Vector{Int}}(); rc = Vector{Vector{Float64}}(); rs = Int[]; rr = Float64[]
        for (F, S) in list_of_constraint_types(model)
            occursin("AffExpr", string(F)) || continue
            ss = string(S)
            kind = occursin("LessThan", ss) ? 1 : (occursin("GreaterThan", ss) ? 2 : (occursin("EqualTo", ss) ? 3 : (occursin("Interval", ss) ? 4 : 0)))
            kind == 0 && continue
            for cref in all_constraints(model, F, S)
                co = constraint_object(cref)
                f = co.func; st = co.set
                vs = Int[]; cs = Float64[]
                for (v, c) in f.terms
                    j = get(vref, v, 0)
                    if j > 0
                        push!(vs, j); push!(cs, Float64(c))
                    end
                end
                cst = Float64(f.constant)
                if kind == 1
                    push!(rv, vs); push!(rc, cs); push!(rs, 1); push!(rr, Float64(st.upper) - cst)
                elseif kind == 2
                    push!(rv, vs); push!(rc, cs); push!(rs, 2); push!(rr, Float64(st.lower) - cst)
                elseif kind == 3
                    push!(rv, vs); push!(rc, cs); push!(rs, 3); push!(rr, Float64(st.value) - cst)
                else
                    push!(rv, vs); push!(rc, cs); push!(rs, 1); push!(rr, Float64(st.upper) - cst)
                    push!(rv, copy(vs)); push!(rc, copy(cs)); push!(rs, 2); push!(rr, Float64(st.lower) - cst)
                end
            end
        end
        nr = length(rv)
        predsets = [Int[] for _ in 1:N]
        isres = falses(nr)
        for r in 1:nr
            rs[r] == 3 && continue
            vs = rv[r]; cs = rc[r]
            if rs[r] == 1 && abs(rr[r]) < 1e-9
                npos = 0; nneg = 0; posk = 0
                for i in eachindex(cs)
                    if cs[i] > 0
                        npos += 1; posk = vs[i]
                    elseif cs[i] < 0
                        nneg += 1
                    end
                end
                if npos == 1 && nneg >= 1 && kb[posk] > 0
                    l = kb[posk]
                    for i in eachindex(cs)
                        if cs[i] < 0 && kb[vs[i]] > 0 && kb[vs[i]] != l
                            push!(predsets[l], kb[vs[i]])
                        end
                    end
                    continue
                end
            end
            isres[r] = true
        end
        preds = [sort(unique(p)) for p in predsets]
        succs = [Int[] for _ in 1:N]
        for l in 1:N
            for p in preds[l]
                push!(succs[p], l)
            end
        end
        resid = findall(isres); R = length(resid)
        rsense = [rs[r] for r in resid]; rrhs = [rr[r] for r in resid]
        resv = [rv[r] for r in resid]; resc = [rc[r] for r in resid]
        rl = [Int[] for _ in 1:nv]; cl = [Float64[] for _ in 1:nv]
        for (j, r) in enumerate(resid)
            for i in eachindex(rv[r])
                push!(rl[rv[r][i]], j); push!(cl[rv[r][i]], rc[r][i])
            end
        end
        return (nv=nv, vnames=vnames, N=N, T=T, D=D, kb=kb, kt=kt, kd=kd, vk=vk, val=val, rv=rv, rc=rc, rs=rs, rr=rr, preds=preds, succs=succs, R=R, rsense=rsense, rrhs=rrhs, resv=resv, resc=resc, rl=rl, cl=cl, okp=okp)
    end
    function verify_sol(P, per, dst, xbase)
        x = copy(xbase)
        for n in 1:P.N
            x[P.vk[n, per[n], dst[n]]] = 1.0
        end
        for r in eachindex(P.rv)
            a = 0.0
            vs = P.rv[r]; cs = P.rc[r]
            for i in eachindex(vs)
                a += cs[i] * x[vs[i]]
            end
            h = P.rr[r]
            if P.rs[r] == 1
                a > h + 1e-6 && return false
            elseif P.rs[r] == 2
                a < h - 1e-6 && return false
            else
                abs(a - h) > 1e-6 && return false
            end
        end
        return true
    end
    P = parse_model(lr)
    invars = Dict{String,Float64}()
    for i in 1:P.nv
        invars[P.vnames[i]] = Float64(get(feasible_solution, P.vnames[i], 0.0))
    end
    retin(msg) = Dict{String,Any}("method" => "agent_generated", "variables" => invars, "diagnostics" => Dict{String,Any}("note" => msg))
    N = P.N; T = P.T; D = P.D
    if N == 0 || T == 0 || D == 0
        return retin("no blocks")
    end
    vk = P.vk; val = P.val; preds = P.preds; succs = P.succs
    R = P.R; rsense = P.rsense; rrhs = P.rrhs; rl = P.rl; cl = P.cl; resv = P.resv; resc = P.resc
    xbase = zeros(P.nv)
    for i in 1:P.nv
        if !P.okp[i]
            xbase[i] = invars[P.vnames[i]]
        end
    end
    per = zeros(Int, N); dst = zeros(Int, N)
    for k in 1:P.nv
        P.okp[k] || continue
        if invars[P.vnames[k]] > 0.5
            n = P.kb[k]
            if per[n] != 0
                return retin("multi assignment")
            end
            per[n] = P.kt[k]; dst[n] = P.kd[k]
        end
    end
    if any(x -> x == 0, per)
        return retin("unassigned")
    end
    act = zeros(R)
    function recompute!()
        fill!(act, 0.0)
        for n in 1:N
            k = vk[n, per[n], dst[n]]
            for i in eachindex(rl[k])
                act[rl[k][i]] += cl[k][i]
            end
        end
    end
    recompute!()
    function objf()
        o = 0.0
        for n in 1:N
            o += val[vk[n, per[n], dst[n]]]
        end
        return o
    end
    obj0 = objf()
    function move!(n, t, d)
        k = vk[n, per[n], dst[n]]
        for i in eachindex(rl[k])
            act[rl[k][i]] -= cl[k][i]
        end
        k2 = vk[n, t, d]
        for i in eachindex(rl[k2])
            act[rl[k2][i]] += cl[k2][i]
        end
        per[n] = t; dst[n] = d
    end
    function firstviol()
        for r in 1:R
            if rsense[r] == 1
                act[r] > rrhs[r] + 1e-7 && return r
            else
                act[r] < rrhs[r] - 1e-7 && return r
            end
        end
        return 0
    end
    function coefin(k, r)
        ks = rl[k]
        for i in eachindex(ks)
            if ks[i] == r
                return cl[k][i]
            end
        end
        return 0.0
    end
    moved = Int[]
    md = Ref(3); Bw = Ref(3)
    function chain(depth, gain)
        if time() > dlr[]
            return false
        end
        r = firstviol()
        if r == 0
            return gain > 1e-7
        end
        if depth >= md[]
            return false
        end
        le = rsense[r] == 1
        vs = resv[r]; cs = resc[r]
        cm = Int[]; ct = Int[]; cd = Int[]; closs = Float64[]
        for i in eachindex(vs)
            k = vs[i]
            P.okp[k] || continue
            m = P.kb[k]
            (per[m] == P.kt[k] && dst[m] == P.kd[k]) || continue
            (m in moved) && continue
            c = cs[i]
            (le ? c > 0 : c < 0) || continue
            sm = T
            for s in succs[m]
                sm = min(sm, per[s])
            end
            for t in per[m]:sm, d in 1:D
                (t == per[m] && d == dst[m]) && continue
                k2 = vk[m, t, d]
                k2 == 0 && continue
                c2 = coefin(k2, r)
                (le ? c2 < c - 1e-12 : c2 > c + 1e-12) || continue
                loss = val[k] - val[k2]
                (gain - loss > 1e-7) || continue
                push!(cm, m); push!(ct, t); push!(cd, d); push!(closs, loss)
            end
        end
        isempty(cm) && return false
        ordc = sortperm(closs)
        tried = 0
        cnt = Dict{Int,Int}()
        for j in ordc
            tried >= Bw[] && break
            m = cm[j]
            get(cnt, m, 0) >= 2 && continue
            cnt[m] = get(cnt, m, 0) + 1
            tried += 1
            ot = per[m]; od = dst[m]
            move!(m, ct[j], cd[j])
            push!(moved, m)
            if chain(depth + 1, gain - closs[j])
                return true
            end
            pop!(moved)
            move!(m, ot, od)
        end
        return false
    end
    function precok(n)
        pn = per[n]
        for p in preds[n]
            per[p] > pn && return false
        end
        for s in succs[n]
            per[s] < pn && return false
        end
        return true
    end
    ncommit = Ref(0)
    function pass_single()
        anyimp = false
        for n in 1:N
            time() > dlr[] && break
            pm = 1
            for p in preds[n]; pm = max(pm, per[p]); end
            sm = T
            for s in succs[n]; sm = min(sm, per[s]); end
            k0 = vk[n, per[n], dst[n]]
            gt = Int[]; gd = Int[]; gg = Float64[]
            for t in pm:sm, d in 1:D
                (t == per[n] && d == dst[n]) && continue
                k2 = vk[n, t, d]
                k2 == 0 && continue
                gn = val[k2] - val[k0]
                if gn > 1e-7
                    push!(gt, t); push!(gd, d); push!(gg, gn)
                end
            end
            isempty(gg) && continue
            ot = per[n]; od = dst[n]
            for j in sortperm(gg, rev=true)
                move!(n, gt[j], gd[j])
                empty!(moved); push!(moved, n)
                if chain(0, gg[j])
                    anyimp = true; ncommit[] += 1
                    break
                end
                move!(n, ot, od)
            end
        end
        return anyimp
    end
    function pass_swap()
        imp = false
        for a in 1:N
            time() > dlr[] && break
            for b in (a + 1):N
                per[a] == per[b] && continue
                ta = per[a]; tb = per[b]; da = dst[a]; db = dst[b]
                per[a] = tb; per[b] = ta
                pok = precok(a) && precok(b)
                per[a] = ta; per[b] = tb
                pok || continue
                cur = val[vk[a, ta, da]] + val[vk[b, tb, db]]
                bestg = 1e-7; bda = 0; bdb = 0
                for d1 in 1:D, d2 in 1:D
                    k1 = vk[a, tb, d1]; k2 = vk[b, ta, d2]
                    (k1 == 0 || k2 == 0) && continue
                    gg = val[k1] + val[k2] - cur
                    gg > bestg || continue
                    move!(a, tb, d1); move!(b, ta, d2)
                    ok = firstviol() == 0
                    move!(b, tb, db); move!(a, ta, da)
                    if ok
                        bestg = gg; bda = d1; bdb = d2
                    end
                end
                if bda > 0
                    move!(a, tb, bda); move!(b, ta, bdb)
                    imp = true; ncommit[] += 1
                end
            end
        end
        return imp
    end
    function pass_flip()
        imp = false
        for n in 1:N
            time() > dlr[] && break
            k0 = vk[n, per[n], dst[n]]
            for d in 1:D
                d == dst[n] && continue
                k2 = vk[n, per[n], d]
                k2 == 0 && continue
                if val[k2] - val[k0] > 1e-7
                    od = dst[n]
                    move!(n, per[n], d)
                    if firstviol() == 0
                        k0 = k2; imp = true
                    else
                        move!(n, per[n], od)
                    end
                end
            end
        end
        return imp
    end
    npass = Ref(0)
    function ls!(mind, maxd)
        md[] = mind; Bw[] = mind >= 5 ? 2 : 3
        while time() < dlr[]
            npass[] += 1
            recompute!()
            a1 = pass_single()
            a2 = pass_swap()
            a3 = pass_flip()
            if !(a1 || a2 || a3)
                if md[] < maxd
                    md[] += 1
                    Bw[] = md[] >= 5 ? 2 : 3
                else
                    break
                end
            end
        end
    end
    rstate = Ref(UInt64(0x9E3779B97F4A7C15))
    function rnd(m::Int)
        m <= 1 && return 0
        s = rstate[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        rstate[] = s
        return Int((s >> 33) % UInt64(m))
    end
    rndf() = rnd(1073741824) / 1073741824.0
    ls!(3, 6)
    recompute!()
    aper = copy(per); adst = copy(dst); aobj = objf()
    dlr[] = deadline
    members = [Int[] for _ in 1:T]
    pv = zeros(T)
    function rebuild!()
        for t in 1:T
            empty!(members[t]); pv[t] = 0.0
        end
        for n in 1:N
            push!(members[per[n]], n); pv[per[n]] += val[vk[n, per[n], dst[n]]]
        end
        recompute!()
    end
    function setpd!(n, t, d)
        ot = per[n]; od = dst[n]
        pv[ot] -= val[vk[n, ot, od]]
        if ot != t
            ms = members[ot]
            i = findfirst(==(n), ms)
            ms[i] = ms[end]; pop!(ms)
            push!(members[t], n)
        end
        move!(n, t, d)
        pv[t] += val[vk[n, t, d]]
    end
    rowloc = zeros(Int, R)
    lrows = Int[]
    NODE_LIM = 4000
    nodes = Ref(0); bestv = Ref(-Inf)
    function reopt!(t)
        B = members[t]; m = length(B)
        m == 0 && return true
        empty!(lrows)
        for n in B, d in 1:D
            k = vk[n, t, d]; k == 0 && continue
            for r in rl[k]
                if rowloc[r] == 0
                    push!(lrows, r); rowloc[r] = length(lrows)
                end
            end
        end
        rows = copy(lrows); nr = length(rows)
        spread = zeros(m)
        for i in 1:m
            n = B[i]; mx = -Inf; mn = Inf
            for d in 1:D
                k = vk[n, t, d]; k == 0 && continue
                mx = max(mx, val[k]); mn = min(mn, val[k])
            end
            spread[i] = isfinite(mx) ? mx - mn : 0.0
        end
        bl = B[sortperm(spread, rev=true)]
        V2 = fill(-Inf, m, D)
        C = zeros(m, D, nr)
        base = zeros(nr)
        for j in 1:nr
            base[j] = act[rows[j]]
        end
        for i in 1:m
            n = bl[i]
            k0 = vk[n, t, dst[n]]
            for q in eachindex(rl[k0])
                base[rowloc[rl[k0][q]]] -= cl[k0][q]
            end
            for d in 1:D
                k = vk[n, t, d]; k == 0 && continue
                V2[i, d] = val[k]
                for q in eachindex(rl[k])
                    C[i, d, rowloc[rl[k][q]]] += cl[k][q]
                end
            end
        end
        for r in rows
            rowloc[r] = 0
        end
        smax = zeros(m + 1); sminr = zeros(m + 1, nr); smaxr = zeros(m + 1, nr)
        for i in m:-1:1
            mv = -Inf
            for d in 1:D
                mv = max(mv, V2[i, d])
            end
            smax[i] = smax[i + 1] + (isfinite(mv) ? mv : 0.0)
            for j in 1:nr
                lo = Inf; hi = -Inf
                for d in 1:D
                    V2[i, d] == -Inf && continue
                    lo = min(lo, C[i, d, j]); hi = max(hi, C[i, d, j])
                end
                if !isfinite(lo)
                    lo = 0.0; hi = 0.0
                end
                sminr[i, j] = sminr[i + 1, j] + lo; smaxr[i, j] = smaxr[i + 1, j] + hi
            end
        end
        dord = zeros(Int, m, D)
        for i in 1:m
            p = sortperm(V2[i, :], rev=true)
            for d in 1:D
                dord[i, d] = p[d]
            end
        end
        rh = [rrhs[r] for r in rows]; se = [rsense[r] for r in rows]
        bestch = zeros(Int, m); bestv[] = -Inf
        cur = copy(base)
        v0 = 0.0
        for i in 1:m
            d = dst[bl[i]]; v0 += V2[i, d]
            for j in 1:nr
                cur[j] += C[i, d, j]
            end
        end
        feas0 = true
        for j in 1:nr
            if se[j] == 1
                cur[j] > rh[j] + 1e-7 && (feas0 = false)
            else
                cur[j] < rh[j] - 1e-7 && (feas0 = false)
            end
        end
        if feas0
            bestv[] = v0
            for i in 1:m
                bestch[i] = dst[bl[i]]
            end
        end
        copyto!(cur, base)
        ch = zeros(Int, m)
        nodes[] = 0
        function dfs(i, v)
            nodes[] += 1
            for j in 1:nr
                if se[j] == 1
                    cur[j] + sminr[i, j] > rh[j] + 1e-7 && return
                else
                    cur[j] + smaxr[i, j] < rh[j] - 1e-7 && return
                end
            end
            if i > m
                if v > bestv[] + 1e-9
                    bestv[] = v; copyto!(bestch, ch)
                end
                return
            end
            v + smax[i] <= bestv[] + 1e-9 && return
            nodes[] > NODE_LIM && return
            for q in 1:D
                d = dord[i, q]
                V2[i, d] == -Inf && continue
                ch[i] = d
                for j in 1:nr
                    cur[j] += C[i, d, j]
                end
                dfs(i + 1, v + V2[i, d])
                for j in 1:nr
                    cur[j] -= C[i, d, j]
                end
            end
        end
        dfs(1, 0.0)
        bestv[] == -Inf && return false
        for i in 1:m
            n = bl[i]
            if bestch[i] != dst[n]
                setpd!(n, t, bestch[i])
            end
        end
        return true
    end
    saved_n = Int[]; saved_t = Int[]; saved_d = Int[]
    aff = Int[]
    function revert!()
        for i in eachindex(saved_n)
            n = saved_n[i]
            if per[n] != saved_t[i] || dst[n] != saved_d[i]
                setpd!(n, saved_t[i], saved_d[i])
            end
        end
    end
    function apply_move!(S::Vector{Int}, tg::Vector{Int})
        empty!(aff)
        for i in eachindex(S)
            per[S[i]] in aff || push!(aff, per[S[i]])
            tg[i] in aff || push!(aff, tg[i])
        end
        empty!(saved_n); empty!(saved_t); empty!(saved_d)
        oldv = 0.0
        for t in aff
            oldv += pv[t]
            for n in members[t]
                push!(saved_n, n); push!(saved_t, t); push!(saved_d, dst[n])
            end
        end
        for i in eachindex(S)
            n = S[i]; t = tg[i]
            d = dst[n]
            if vk[n, t, d] == 0
                d = 0
                for dd in 1:D
                    if vk[n, t, dd] > 0
                        d = dd; break
                    end
                end
                if d == 0
                    revert!(); return (false, 0.0)
                end
            end
            setpd!(n, t, d)
        end
        for t in aff
            if !reopt!(t)
                revert!(); return (false, 0.0)
            end
        end
        if firstviol() != 0
            revert!(); return (false, 0.0)
        end
        newv = 0.0
        for t in aff
            newv += pv[t]
        end
        return (true, newv - oldv)
    end
    capS = 8
    stk = Int[]; inS = falses(N)
    function cone(n, t2, cap)
        S = Int[n]; inS[n] = true
        empty!(stk); push!(stk, n)
        ok = true
        earlier = t2 < per[n]
        while !isempty(stk)
            x = pop!(stk)
            nb = earlier ? preds[x] : succs[x]
            for y in nb
                inS[y] && continue
                if (earlier && per[y] > t2) || (!earlier && per[y] < t2)
                    inS[y] = true; push!(S, y); push!(stk, y)
                    if length(S) > cap
                        ok = false; break
                    end
                end
            end
            ok || break
        end
        for y in S
            inS[y] = false
        end
        return ok, S
    end
    function rand_move!()
        if rnd(10) < 6
            n = rnd(N) + 1; t2 = rnd(T) + 1
            t2 == per[n] && return (false, 0.0)
            ok, S = cone(n, t2, capS)
            ok || return (false, 0.0)
            return apply_move!(S, fill(t2, length(S)))
        else
            a = rnd(N) + 1; b = rnd(N) + 1
            (a == b || per[a] == per[b]) && return (false, 0.0)
            ta = per[a]; tb = per[b]
            per[a] = tb; per[b] = ta
            pok = precok(a) && precok(b)
            per[a] = ta; per[b] = tb
            pok || return (false, 0.0)
            return apply_move!([a, b], [tb, ta])
        end
    end
    function hc!()
        nimp = 0
        improved = true
        while improved && time() < deadline
            improved = false
            for n in 1:N
                time() > deadline && break
                for t2 in 1:T
                    t2 == per[n] && continue
                    ok, S = cone(n, t2, capS)
                    ok || continue
                    ok2, dl = apply_move!(S, fill(t2, length(S)))
                    ok2 || continue
                    if dl > 1e-7
                        improved = true; nimp += 1
                    else
                        revert!()
                    end
                end
            end
            for a in 1:N
                time() > deadline && break
                for b in (a + 1):N
                    per[a] == per[b] && continue
                    ta = per[a]; tb = per[b]
                    per[a] = tb; per[b] = ta
                    pok = precok(a) && precok(b)
                    per[a] = ta; per[b] = tb
                    pok || continue
                    ok2, dl = apply_move!([a, b], [tb, ta])
                    ok2 || continue
                    if dl > 1e-7
                        improved = true; nimp += 1
                    else
                        revert!()
                    end
                end
            end
        end
        return nimp
    end
    rebuild!()
    for t in 1:T
        reopt!(t)
    end
    curobj = sum(pv)
    bobj = curobj; bper = copy(per); bdst = copy(dst)
    sumneg = 0.0; nneg = 0
    for it in 1:400
        time() > deadline && break
        ok, dl = rand_move!()
        if ok
            if dl < -1e-9
                sumneg += -dl; nneg += 1
            end
            revert!()
        end
    end
    T0 = nneg > 0 ? 0.3 * sumneg / nneg : max(1.0, 1e-3 * abs(curobj))
    sa_start = time()
    sa_end = sa_start + 0.8 * max(0.0, deadline - sa_start)
    nrounds = 2
    seglen = (sa_end - sa_start) / nrounds
    sa_it = 0; sa_acc = 0; nbest = 0
    for rd in 1:nrounds
        s0 = time()
        s1 = min(sa_end, s0 + seglen)
        s1 <= s0 && break
        if rd > 1
            copyto!(per, bper); copyto!(dst, bdst); rebuild!(); curobj = sum(pv)
        end
        Tr = rd == 1 ? T0 : 0.4 * T0
        while true
            now = time()
            now >= s1 && break
            frac = (now - s0) / (s1 - s0)
            temp = Tr * 0.002^frac
            sa_it += 1
            if sa_it % 5000 == 0
                rebuild!(); curobj = sum(pv)
            end
            ok, dl = rand_move!()
            ok || continue
            if dl >= -1e-9 || rndf() < exp(dl / temp)
                curobj += dl; sa_acc += 1
                if curobj > bobj + 1e-7
                    bobj = curobj; copyto!(bper, per); copyto!(bdst, dst); nbest += 1
                end
            else
                revert!()
            end
        end
    end
    copyto!(per, bper); copyto!(dst, bdst); rebuild!()
    nhc = hc!()
    o1 = sum(pv)
    if o1 > bobj + 1e-7 && firstviol() == 0
        bobj = o1; copyto!(bper, per); copyto!(bdst, dst)
    end
    if time() < deadline
        ls!(2, 4)
        rebuild!()
        for t in 1:T
            reopt!(t)
        end
        o2 = objf()
        if o2 > bobj + 1e-7 && firstviol() == 0
            bobj = o2; copyto!(bper, per); copyto!(bdst, dst)
        end
    end
    function outsol(pp, dd, diag)
        vars = Dict{String,Float64}()
        for i in 1:P.nv
            vars[P.vnames[i]] = xbase[i]
        end
        for n in 1:N
            vars[P.vnames[vk[n, pp[n], dd[n]]]] = 1.0
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
    end
    copyto!(per, bper); copyto!(dst, bdst)
    fobj = objf()
    diag = Dict{String,Any}("obj0" => obj0, "objA" => aobj, "obj1" => fobj, "sa_iters" => sa_it, "sa_acc" => sa_acc, "sa_best" => nbest, "hc" => nhc, "passes" => npass[])
    if fobj > obj0 + 1e-9 && verify_sol(P, bper, bdst, xbase)
        return outsol(bper, bdst, diag)
    end
    if aobj > obj0 + 1e-9 && verify_sol(P, aper, adst, xbase)
        return outsol(aper, adst, diag)
    end
    return retin("no improvement")
end
