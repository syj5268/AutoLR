function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    bv0 = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv0 isa Number
        budget = Float64(bv0)
    end
    deadline = t_start + 0.35 * budget
    tofloat(v) = v isa Number ? Float64(v) : 0.0

    function parse_inst(lrm)
        local model, vnames, N, T, Dn, varinfo, vname, V, Qo, W, G, P, M, R2, TG, wd, gain, preds, succs, topo, tidx
        model = lrm.original.model
        vnames = lrm.original.variable_names
        rxv = r"^b_(-?[0-9]+)_(-?[0-9]+)_(-?[0-9]+)$"
        rawi = Dict{String,NTuple{3,Int}}()
        bset = Set{Int}(); tset = Set{Int}(); dset = Set{Int}()
        for nm in vnames
            m = match(rxv, string(nm))
            m === nothing && continue
            nn = parse(Int, m.captures[1]); tt = parse(Int, m.captures[2]); dd = parse(Int, m.captures[3])
            rawi[string(nm)] = (nn, tt, dd)
            push!(bset, nn); push!(tset, tt); push!(dset, dd)
        end
        blist = sort(collect(bset)); tlist = sort(collect(tset)); dlist = sort(collect(dset))
        N = length(blist); T = length(tlist); Dn = length(dlist)
        bidx = Dict{Int,Int}(); tidx = Dict{Int,Int}(); didx = Dict{Int,Int}()
        for (i, b) in enumerate(blist); bidx[b] = i; end
        for (i, b) in enumerate(tlist); tidx[b] = i; end
        for (i, b) in enumerate(dlist); didx[b] = i; end
        varinfo = Dict{String,NTuple{3,Int}}()
        vname = fill("", N, T, Dn)
        for (nm, tup) in rawi
            a = bidx[tup[1]]; b = tidx[tup[2]]; c = didx[tup[3]]
            varinfo[nm] = (a, b, c)
            vname[a, b, c] = nm
        end
        sgn = occursin("min", lowercase(string(lrm.original.objective_sense))) ? -1.0 : 1.0
        V = zeros(N, T, Dn)
        for (vr, c) in objective_function(model).terms
            info = get(varinfo, name(vr), nothing)
            info === nothing && continue
            V[info[1], info[2], info[3]] += sgn * c
        end
        rhsmap = Dict{String,Float64}()
        try
            for cd in lrm.original.constraint_data
                rhsmap[string(cd.name)] = Float64(cd.rhs)
            end
        catch
        end
        Qo = zeros(N); W = zeros(N); G = zeros(N, T)
        P = fill(Inf, T); M = fill(Inf, T); R2 = zeros(T)
        predsets = [Set{Int}() for _ in 1:N]
        tgt = 0
        rx2 = r"^c2_t(-?[0-9]+)$"; rx3 = r"^c3_t(-?[0-9]+)$"; rx4 = r"^c4_t(-?[0-9]+)$"
        rx6 = r"^c6_l(-?[0-9]+)_t(-?[0-9]+)_d(-?[0-9]+)$"
        t1 = T > 0 ? tlist[1] : 1
        for (F, S) in list_of_constraint_types(model)
            F <: AffExpr || continue
            for cref in all_constraints(model, F, S)
                cn = name(cref)
                (length(cn) >= 4 && startswith(cn, "c")) || continue
                kind = 0; tv = 0; lv = 0
                m6 = match(rx6, cn)
                if m6 !== nothing
                    parse(Int, m6.captures[2]) == t1 || continue
                    lv = parse(Int, m6.captures[1]); kind = 6
                else
                    m2 = match(rx2, cn)
                    if m2 !== nothing
                        kind = 2; tv = parse(Int, m2.captures[1])
                    else
                        m3 = match(rx3, cn)
                        if m3 !== nothing
                            kind = 3; tv = parse(Int, m3.captures[1])
                        else
                            m4 = match(rx4, cn)
                            if m4 !== nothing
                                kind = 4; tv = parse(Int, m4.captures[1])
                            end
                        end
                    end
                end
                kind == 0 && continue
                func = constraint_object(cref).func
                if kind == 6
                    haskey(bidx, lv) || continue
                    li = bidx[lv]
                    for (vr, c) in func.terms
                        c < 0 || continue
                        info = get(varinfo, name(vr), nothing)
                        info === nothing && continue
                        info[1] == li && continue
                        push!(predsets[li], info[1])
                    end
                    continue
                end
                haskey(tidx, tv) || continue
                ti = tidx[tv]
                rhs = NaN
                try
                    rhs = Float64(normalized_rhs(cref))
                catch
                    rhs = get(rhsmap, cn, NaN)
                end
                for (vr, c) in func.terms
                    info = get(varinfo, name(vr), nothing)
                    info === nothing && continue
                    if kind == 2
                        G[info[1], ti] = c
                    elseif kind == 3
                        Qo[info[1]] = c; tgt = info[3]
                    else
                        W[info[1]] = max(W[info[1]], c)
                    end
                end
                if kind == 2
                    R2[ti] = isnan(rhs) ? 0.0 : rhs
                elseif kind == 3
                    P[ti] = isnan(rhs) ? Inf : rhs
                else
                    M[ti] = isnan(rhs) ? Inf : rhs
                end
            end
        end
        TG = tgt > 0 ? tgt : (haskey(didx, 0) ? didx[0] : 1)
        wd = fill(TG, N, T); gain = zeros(N, T)
        for n in 1:N, t in 1:T
            bst = -Inf
            for d in 1:Dn
                d == TG && continue
                if V[n, t, d] > bst
                    bst = V[n, t, d]; wd[n, t] = d
                end
            end
            gain[n, t] = V[n, t, TG] - V[n, t, wd[n, t]]
        end
        preds = [sort(collect(s)) for s in predsets]
        succs = [Int[] for _ in 1:N]
        for l in 1:N, p in preds[l]; push!(succs[p], l); end
        indeg = [length(preds[l]) for l in 1:N]
        topo = Int[]; q = [l for l in 1:N if indeg[l] == 0]; qh = 1
        while qh <= length(q)
            u = q[qh]; qh += 1; push!(topo, u)
            for s in succs[u]
                indeg[s] -= 1
                indeg[s] == 0 && push!(q, s)
            end
        end
        if length(topo) < N
            intopo = falses(N)
            for u in topo; intopo[u] = true; end
            for u in 1:N; intopo[u] || push!(topo, u); end
        end
        return (N = N, T = T, Dn = Dn, varinfo = varinfo, vname = vname, vnames = vnames, V = V, Qo = Qo, W = W, G = G, P = P, M = M, R2 = R2, TG = TG, wd = wd, gain = gain, preds = preds, succs = succs, topo = topo, tidx = tidx)
    end

    inst = parse_inst(lr)
    N = inst.N; T = inst.T; Dn = inst.Dn
    varinfo = inst.varinfo; vname = inst.vname; vnames = inst.vnames
    V = inst.V; Qo = inst.Qo; W = inst.W; G = inst.G; P = inst.P; M = inst.M; R2 = inst.R2
    TG = inst.TG; wd = inst.wd; gain = inst.gain; preds = inst.preds; succs = inst.succs; topo = inst.topo; tidx = inst.tidx
    if N == 0 || T == 0
        zvars = Dict{String,Float64}()
        for nm in vnames; zvars[string(nm)] = 0.0; end
        return Dict{String,Any}("method" => "agent_generated", "variables" => zvars, "diagnostics" => Dict{String,Any}("note" => "no_blocks"))
    end

    mu4 = zeros(T)
    duals = get(raw_data, "dual_variables", nothing)
    rdl = Any[]
    try
        rdl = collect(lr.relaxed_data)
    catch
        rdl = Any[]
    end
    if duals isa AbstractVector
        for i in 1:min(length(duals), length(rdl))
            cnm = ""
            try
                cnm = string(rdl[i].name)
            catch
                cnm = ""
            end
            mm = match(r"^c4_t(-?[0-9]+)$", cnm)
            mm === nothing && continue
            tv = parse(Int, mm.captures[1])
            haskey(tidx, tv) || continue
            mu4[tidx[tv]] = abs(tofloat(duals[i]))
        end
    end

    bval(n, t, ml) = ml ? V[n, t, TG] : V[n, t, wd[n, t]]

    function total_obj(per, mill)
        so = 0.0
        for n in 1:N; so += bval(n, per[n], mill[n]); end
        return so
    end

    function is_feas(per, mill)
        for n in 1:N
            (1 <= per[n] <= T) || return false
            for p in preds[n]
                per[p] <= per[n] || return false
            end
        end
        ld = zeros(T); ore = zeros(T); gr = zeros(T)
        for n in 1:N
            t = per[n]; ld[t] += W[n]
            if mill[n]; ore[t] += Qo[n]; gr[t] += G[n, t]; end
        end
        for t in 1:T
            ld[t] <= M[t] + 1e-9 || return false
            ore[t] <= P[t] + 1e-9 || return false
            gr[t] >= R2[t] - 1e-9 || return false
        end
        return true
    end

    function anc_closure(n0, t, per)
        cl = [n0]; mk = falses(N); mk[n0] = true; i = 1
        while i <= length(cl)
            c = cl[i]; i += 1
            for p in preds[c]
                if per[p] == t && !mk[p]
                    mk[p] = true; push!(cl, p)
                end
            end
        end
        return cl
    end

    function desc_closure(n0, t, per)
        cl = [n0]; mk = falses(N); mk[n0] = true; i = 1
        while i <= length(cl)
            c = cl[i]; i += 1
            for p in succs[c]
                if per[p] == t && !mk[p]
                    mk[p] = true; push!(cl, p)
                end
            end
        end
        return cl
    end

    function opt_mill(t, bl, mill, limit)
        cur = Int[]; co = 0.0; cgr = 0.0; cv = 0.0
        for n in bl
            if mill[n]
                push!(cur, n); co += Qo[n]; cgr += G[n, t]; cv += gain[n, t]
            end
        end
        bestv = Ref(-Inf)
        bestset = cur
        if co <= P[t] + 1e-9 && cgr >= R2[t] - 1e-9
            bestv[] = cv
        end
        if R2[t] <= 1e-9 && 0.0 > bestv[] + 1e-12
            bestv[] = 0.0; bestset = Int[]
        end
        cand = [n for n in bl if gain[n, t] > 1e-12 || G[n, t] > 1e-12]
        keyf(n) = Qo[n] > 1e-12 ? -gain[n, t] / Qo[n] : (gain[n, t] > 0 ? -Inf : Inf)
        sort!(cand, by = keyf)
        k = length(cand)
        cg = [gain[n, t] for n in cand]; cq = [Qo[n] for n in cand]; cG = [G[n, t] for n in cand]
        sufG = zeros(k + 1)
        for j in k:-1:1; sufG[j] = sufG[j + 1] + max(cG[j], 0.0); end
        sel = falses(k); bsel = falses(k); found = Ref(false); nodes = Ref(0)
        Pt = P[t]; Rt = R2[t]
        function ub(i, cap)
            u = 0.0; cc = cap
            for j in i:k
                gj = cg[j]
                gj > 0 || continue
                if cq[j] <= cc + 1e-12
                    u += gj; cc -= cq[j]
                else
                    u += gj * max(cc, 0.0) / cq[j]
                    break
                end
            end
            return u
        end
        function dfs(i, ore, gr, val)
            nodes[] += 1
            nodes[] > limit && return
            if gr >= Rt - 1e-9 && val > bestv[] + 1e-9
                bestv[] = val; bsel .= sel; found[] = true
            end
            i > k && return
            gr + sufG[i] < Rt - 1e-9 && return
            val + ub(i, Pt - ore) <= bestv[] + 1e-9 && return
            if ore + cq[i] <= Pt + 1e-9
                sel[i] = true
                dfs(i + 1, ore + cq[i], gr + cG[i], val + cg[i])
                sel[i] = false
            end
            dfs(i + 1, ore, gr, val)
            return
        end
        if k > 0
            dfs(1, 0.0, 0.0, 0.0)
        end
        if found[]
            bestset = [cand[j] for j in 1:k if bsel[j]]
        end
        return bestv[], bestset
    end

    function optimize_mills!(per, mill)
        for t in 1:T
            bl = [n for n in 1:N if per[n] == t]
            gv, st = opt_mill(t, bl, mill, 50000)
            for n in bl; mill[n] = false; end
            for n in st; mill[n] = true; end
        end
    end

    function mill_repair!(per, mill)
        for t in 1:T
            ml = [n for n in 1:N if per[n] == t && mill[n]]
            ore = 0.0; gr = 0.0
            for n in ml; ore += Qo[n]; gr += G[n, t]; end
            guard = 0
            while !isempty(ml) && (ore > P[t] + 1e-9 || gr < R2[t] - 1e-9) && guard <= N + 1
                guard += 1
                bi = 0; bs = Inf
                if ore > P[t] + 1e-9
                    for (i, n) in enumerate(ml)
                        Qo[n] > 1e-12 || continue
                        sv = gain[n, t] / Qo[n]
                        if sv < bs; bs = sv; bi = i; end
                    end
                else
                    for (i, n) in enumerate(ml)
                        sv = Qo[n] > 1e-12 ? G[n, t] / Qo[n] : 0.0
                        if sv < bs; bs = sv; bi = i; end
                    end
                end
                if bi == 0
                    bi = 1
                end
                nr = ml[bi]
                mill[nr] = false; ore -= Qo[nr]; gr -= G[nr, t]
                deleteat!(ml, bi)
            end
        end
    end

    function repair!(per, mill)
        load = zeros(T)
        for n in 1:N; load[per[n]] += W[n]; end
        for t in 1:(T - 1)
            guard = 0
            while load[t] > M[t] + 1e-9 && guard < 4 * N + 10
                guard += 1
                excess = load[t] - M[t]
                bestcl = Int[]; bsc = Inf; bfit = false
                for n in 1:N
                    (per[n] == t && W[n] > 0) || continue
                    cl = desc_closure(n, t, per)
                    Wc = 0.0; loss = 0.0
                    for c in cl
                        Wc += W[c]
                        loss += bval(c, t, mill[c]) - bval(c, t + 1, mill[c])
                    end
                    fits = load[t + 1] + Wc <= M[t + 1] + 1e-9
                    sc = (loss + mu4[t + 1] * Wc) / max(min(Wc, excess), 1e-9)
                    if isempty(bestcl) || (fits && !bfit) || (fits == bfit && sc < bsc)
                        bestcl = cl; bsc = sc; bfit = fits
                    end
                end
                isempty(bestcl) && break
                for c in bestcl
                    per[c] = t + 1; load[t] -= W[c]; load[t + 1] += W[c]
                end
            end
        end
        guard2 = 0
        while load[T] > M[T] + 1e-9 && guard2 < 4 * N + 10
            guard2 += 1
            excess = load[T] - M[T]
            bestcl = Int[]; bsc = Inf; btp = 0
            for n in 1:N
                (per[n] == T && W[n] > 0) || continue
                cl = anc_closure(n, T, per)
                Wc = 0.0; ext = 1
                for c in cl
                    Wc += W[c]
                    for p in preds[c]
                        if per[p] < T; ext = max(ext, per[p]); end
                    end
                end
                for tp in (T - 1):-1:ext
                    load[tp] + Wc <= M[tp] + 1e-9 || continue
                    loss = 0.0
                    for c in cl; loss += bval(c, T, mill[c]) - bval(c, tp, mill[c]); end
                    sc = (loss + mu4[tp] * Wc) / max(min(Wc, excess), 1e-9)
                    if sc < bsc; bsc = sc; bestcl = cl; btp = tp; end
                end
            end
            btp == 0 && break
            for c in bestcl
                per[c] = btp; load[T] -= W[c]; load[btp] += W[c]
            end
        end
        mill_repair!(per, mill)
        return is_feas(per, mill)
    end

    function decode(vv)
        per = zeros(Int, N); mill = falses(N)
        for (k, v) in vv
            k isa AbstractString || continue
            tofloat(v) > 0.5 || continue
            info = get(varinfo, k, nothing)
            info === nothing && continue
            if per[info[1]] == 0
                per[info[1]] = info[2]; mill[info[1]] = (info[3] == TG)
            end
        end
        for n in topo
            mp = 1
            for p in preds[n]; mp = max(mp, per[p]); end
            if per[n] < mp
                if per[n] == 0; mill[n] = false; end
                per[n] = mp
            end
        end
        return per, mill
    end

    function listsched(prv)
        per = zeros(Int, N); placed = falses(N); npl = zeros(Int, N)
        for t in 1:T
            room = M[t]
            while true
                bn = 0
                for n in 1:N
                    (placed[n] || npl[n] < length(preds[n])) && continue
                    W[n] <= room + 1e-9 || continue
                    if bn == 0 || prv[n] < prv[bn]; bn = n; end
                end
                bn == 0 && break
                placed[bn] = true; per[bn] = t; room -= W[bn]
                for s in succs[bn]; npl[s] += 1; end
            end
        end
        for n in 1:N
            if !placed[n]; per[n] = T; end
        end
        return per, falses(N)
    end

    function build_vars(per, mill)
        vars = Dict{String,Float64}()
        for nm in vnames; vars[string(nm)] = 0.0; end
        for n in 1:N
            d = mill[n] ? TG : wd[n, per[n]]
            nm = vname[n, per[n], d]
            isempty(nm) || (vars[nm] = 1.0)
        end
        return vars
    end

    starts = Any[]
    v0 = get(raw_data, "variables", nothing)
    if v0 isa AbstractDict
        push!(starts, v0)
    end
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector && !isempty(its)
        nits = length(its)
        for j in nits:-1:max(1, nits - 24)
            it = its[j]
            it isa AbstractDict || continue
            vv = get(it, "variables", nothing)
            vv isa AbstractDict && push!(starts, vv)
        end
    end
    seenh = Set{UInt}()
    best_per = Int[]; best_mill = falses(0); best_obj = -Inf
    nfeas = 0; ntried = 0; best_src = -1
    for (si, vv) in enumerate(starts)
        (si > 1 && time() > deadline) && break
        try
            pr0, ml0 = decode(vv)
            hh = hash((pr0, ml0))
            if !(hh in seenh)
                push!(seenh, hh)
                ntried += 1
                if repair!(pr0, ml0)
                    optimize_mills!(pr0, ml0)
                    if is_feas(pr0, ml0)
                        nfeas += 1
                        ob = total_obj(pr0, ml0)
                        if ob > best_obj + 1e-9
                            best_obj = ob; best_per = copy(pr0); best_mill = copy(ml0); best_src = si
                        end
                    end
                end
            end
        catch
        end
    end

    if isempty(best_per)
        ep = fill(-1.0, N)
        ap = get(raw_data, "aggregate_primal", nothing)
        apv = ap isa AbstractDict ? get(ap, "variables", nothing) : nothing
        if apv isa AbstractDict
            num = zeros(N); den = zeros(N)
            for (kk, vv2) in apv
                kk isa AbstractString || continue
                inf2 = get(varinfo, kk, nothing)
                inf2 === nothing && continue
                xx = tofloat(vv2)
                num[inf2[1]] += inf2[2] * xx; den[inf2[1]] += xx
            end
            for n in 1:N
                if den[n] > 1e-9; ep[n] = num[n] / den[n]; end
            end
        end
        if v0 isa AbstractDict
            pz, mz = decode(v0)
            for n in 1:N
                if ep[n] < 0; ep[n] = Float64(pz[n]); end
            end
        end
        tpos = zeros(N)
        for (i2, u) in enumerate(topo); tpos[u] = i2; end
        for n in 1:N
            if ep[n] < 0; ep[n] = 1.0 + (T - 1) * tpos[n] / N; end
        end
        hgt = zeros(N)
        for i3 in N:-1:1
            u = topo[i3]
            mx = 0.0
            for s2 in succs[u]; mx = max(mx, hgt[s2]); end
            hgt[u] = W[u] + mx
        end
        sumW = sum(W)
        prios = [ep .- hgt ./ (sumW + 1.0), -hgt, tpos]
        for (pidx, prv) in enumerate(prios)
            pr1, ml1 = listsched(prv)
            if repair!(pr1, ml1)
                optimize_mills!(pr1, ml1)
                if is_feas(pr1, ml1)
                    best_per = pr1; best_mill = ml1; best_obj = total_obj(pr1, ml1); best_src = -1 - pidx
                    break
                end
            end
        end
        if isempty(best_per)
            pr1, ml1 = listsched(prios[1])
            best_per = pr1; best_mill = ml1; best_obj = total_obj(pr1, ml1); best_src = -100
        end
    end

    outvars = build_vars(best_per, best_mill)
    return Dict{String,Any}("method" => "agent_generated", "variables" => outvars, "diagnostics" => Dict{String,Any}("n_starts" => length(starts), "n_tried" => ntried, "n_feasible" => nfeas, "best_start" => best_src, "objective" => (isfinite(best_obj) ? best_obj : 0.0)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    bv0 = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv0 isa Number
        budget = Float64(bv0)
    end
    deadline = t_start + max(0.05, min(0.8 * budget, budget - 1.5))
    tofloat(v) = v isa Number ? Float64(v) : 0.0
    fallback_vars = Dict{String,Float64}()
    for (k, v) in feasible_solution
        fallback_vars[string(k)] = tofloat(v)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fallback_vars, "diagnostics" => Dict{String,Any}("improved" => false))

    function parse_inst(lrm)
        local model, vnames, N, T, Dn, varinfo, vname, V, Qo, W, G, P, M, R2, TG, wd, gain, preds, succs, topo, tidx
        model = lrm.original.model
        vnames = lrm.original.variable_names
        rxv = r"^b_(-?[0-9]+)_(-?[0-9]+)_(-?[0-9]+)$"
        rawi = Dict{String,NTuple{3,Int}}()
        bset = Set{Int}(); tset = Set{Int}(); dset = Set{Int}()
        for nm in vnames
            m = match(rxv, string(nm))
            m === nothing && continue
            nn = parse(Int, m.captures[1]); tt = parse(Int, m.captures[2]); dd = parse(Int, m.captures[3])
            rawi[string(nm)] = (nn, tt, dd)
            push!(bset, nn); push!(tset, tt); push!(dset, dd)
        end
        blist = sort(collect(bset)); tlist = sort(collect(tset)); dlist = sort(collect(dset))
        N = length(blist); T = length(tlist); Dn = length(dlist)
        bidx = Dict{Int,Int}(); tidx = Dict{Int,Int}(); didx = Dict{Int,Int}()
        for (i, b) in enumerate(blist); bidx[b] = i; end
        for (i, b) in enumerate(tlist); tidx[b] = i; end
        for (i, b) in enumerate(dlist); didx[b] = i; end
        varinfo = Dict{String,NTuple{3,Int}}()
        vname = fill("", N, T, Dn)
        for (nm, tup) in rawi
            a = bidx[tup[1]]; b = tidx[tup[2]]; c = didx[tup[3]]
            varinfo[nm] = (a, b, c)
            vname[a, b, c] = nm
        end
        sgn = occursin("min", lowercase(string(lrm.original.objective_sense))) ? -1.0 : 1.0
        V = zeros(N, T, Dn)
        for (vr, c) in objective_function(model).terms
            info = get(varinfo, name(vr), nothing)
            info === nothing && continue
            V[info[1], info[2], info[3]] += sgn * c
        end
        rhsmap = Dict{String,Float64}()
        try
            for cd in lrm.original.constraint_data
                rhsmap[string(cd.name)] = Float64(cd.rhs)
            end
        catch
        end
        Qo = zeros(N); W = zeros(N); G = zeros(N, T)
        P = fill(Inf, T); M = fill(Inf, T); R2 = zeros(T)
        predsets = [Set{Int}() for _ in 1:N]
        tgt = 0
        rx2 = r"^c2_t(-?[0-9]+)$"; rx3 = r"^c3_t(-?[0-9]+)$"; rx4 = r"^c4_t(-?[0-9]+)$"
        rx6 = r"^c6_l(-?[0-9]+)_t(-?[0-9]+)_d(-?[0-9]+)$"
        t1 = T > 0 ? tlist[1] : 1
        for (F, S) in list_of_constraint_types(model)
            F <: AffExpr || continue
            for cref in all_constraints(model, F, S)
                cn = name(cref)
                (length(cn) >= 4 && startswith(cn, "c")) || continue
                kind = 0; tv = 0; lv = 0
                m6 = match(rx6, cn)
                if m6 !== nothing
                    parse(Int, m6.captures[2]) == t1 || continue
                    lv = parse(Int, m6.captures[1]); kind = 6
                else
                    m2 = match(rx2, cn)
                    if m2 !== nothing
                        kind = 2; tv = parse(Int, m2.captures[1])
                    else
                        m3 = match(rx3, cn)
                        if m3 !== nothing
                            kind = 3; tv = parse(Int, m3.captures[1])
                        else
                            m4 = match(rx4, cn)
                            if m4 !== nothing
                                kind = 4; tv = parse(Int, m4.captures[1])
                            end
                        end
                    end
                end
                kind == 0 && continue
                func = constraint_object(cref).func
                if kind == 6
                    haskey(bidx, lv) || continue
                    li = bidx[lv]
                    for (vr, c) in func.terms
                        c < 0 || continue
                        info = get(varinfo, name(vr), nothing)
                        info === nothing && continue
                        info[1] == li && continue
                        push!(predsets[li], info[1])
                    end
                    continue
                end
                haskey(tidx, tv) || continue
                ti = tidx[tv]
                rhs = NaN
                try
                    rhs = Float64(normalized_rhs(cref))
                catch
                    rhs = get(rhsmap, cn, NaN)
                end
                for (vr, c) in func.terms
                    info = get(varinfo, name(vr), nothing)
                    info === nothing && continue
                    if kind == 2
                        G[info[1], ti] = c
                    elseif kind == 3
                        Qo[info[1]] = c; tgt = info[3]
                    else
                        W[info[1]] = max(W[info[1]], c)
                    end
                end
                if kind == 2
                    R2[ti] = isnan(rhs) ? 0.0 : rhs
                elseif kind == 3
                    P[ti] = isnan(rhs) ? Inf : rhs
                else
                    M[ti] = isnan(rhs) ? Inf : rhs
                end
            end
        end
        TG = tgt > 0 ? tgt : (haskey(didx, 0) ? didx[0] : 1)
        wd = fill(TG, N, T); gain = zeros(N, T)
        for n in 1:N, t in 1:T
            bst = -Inf
            for d in 1:Dn
                d == TG && continue
                if V[n, t, d] > bst
                    bst = V[n, t, d]; wd[n, t] = d
                end
            end
            gain[n, t] = V[n, t, TG] - V[n, t, wd[n, t]]
        end
        preds = [sort(collect(s)) for s in predsets]
        succs = [Int[] for _ in 1:N]
        for l in 1:N, p in preds[l]; push!(succs[p], l); end
        topo = collect(1:N)
        return (N = N, T = T, Dn = Dn, varinfo = varinfo, vname = vname, vnames = vnames, V = V, Qo = Qo, W = W, G = G, P = P, M = M, R2 = R2, TG = TG, wd = wd, gain = gain, preds = preds, succs = succs, topo = topo, tidx = tidx)
    end

    function improve_core()
        inst = parse_inst(lr)
        N = inst.N; T = inst.T
        varinfo = inst.varinfo; vname = inst.vname; vnames = inst.vnames
        V = inst.V; Qo = inst.Qo; W = inst.W; G = inst.G; P = inst.P; M = inst.M; R2 = inst.R2
        TG = inst.TG; wd = inst.wd; gain = inst.gain; preds = inst.preds; succs = inst.succs
        (N == 0 || T == 0) && return fallback
        bval(n, t, ml) = ml ? V[n, t, TG] : V[n, t, wd[n, t]]

        function is_feas(pr, ml)
            for n in 1:N
                (1 <= pr[n] <= T) || return false
                for p in preds[n]
                    pr[p] <= pr[n] || return false
                end
            end
            ld = zeros(T); ore = zeros(T); gr = zeros(T)
            for n in 1:N
                t = pr[n]; ld[t] += W[n]
                if ml[n]; ore[t] += Qo[n]; gr[t] += G[n, t]; end
            end
            for t in 1:T
                ld[t] <= M[t] + 1e-9 || return false
                ore[t] <= P[t] + 1e-9 || return false
                gr[t] >= R2[t] - 1e-9 || return false
            end
            return true
        end

        function opt_mill(t, bl, limit)
            Pt = P[t]; Rt = R2[t]
            cand = Int[]
            for n in bl
                if (gain[n, t] > 1e-12 || G[n, t] > 1e-12) && Qo[n] <= Pt + 1e-9
                    push!(cand, n)
                end
            end
            sort!(cand, by = n -> (Qo[n] > 1e-12 ? -gain[n, t] / Qo[n] : (gain[n, t] > 0 ? -1e30 : 1e30)))
            k = length(cand)
            cg = [gain[n, t] for n in cand]; cq = [Qo[n] for n in cand]; cG = [G[n, t] for n in cand]
            sufG = zeros(k + 1)
            for j in k:-1:1; sufG[j] = sufG[j + 1] + max(cG[j], 0.0); end
            bestv = Ref(Rt <= 1e-9 ? 0.0 : -Inf)
            sel = falses(k); bsel = falses(k); found = Ref(false); nodes = Ref(0)
            function ub(i, cap)
                u = 0.0; cc = cap
                for j in i:k
                    gj = cg[j]
                    gj > 0 || continue
                    if cq[j] <= cc + 1e-12
                        u += gj; cc -= cq[j]
                    else
                        u += gj * max(cc, 0.0) / cq[j]
                        break
                    end
                end
                return u
            end
            function dfs(i, ore, gr, val)
                nodes[] += 1
                nodes[] > limit && return
                if gr >= Rt - 1e-9 && val > bestv[] + 1e-9
                    bestv[] = val; bsel .= sel; found[] = true
                end
                i > k && return
                gr + sufG[i] < Rt - 1e-9 && return
                val + ub(i, Pt - ore) <= bestv[] + 1e-9 && return
                if ore + cq[i] <= Pt + 1e-9
                    sel[i] = true
                    dfs(i + 1, ore + cq[i], gr + cG[i], val + cg[i])
                    sel[i] = false
                end
                dfs(i + 1, ore, gr, val)
                return
            end
            if k > 0
                dfs(1, 0.0, 0.0, 0.0)
            end
            bestset = Int[]
            if found[]
                bestset = [cand[j] for j in 1:k if bsel[j]]
            end
            return bestv[], bestset
        end

        per = zeros(Int, N); mill = falses(N)
        origobj = 0.0
        for (k, v) in feasible_solution
            x = tofloat(v)
            info = get(varinfo, string(k), nothing)
            info === nothing && continue
            origobj += V[info[1], info[2], info[3]] * x
            if x > 0.5 && per[info[1]] == 0
                per[info[1]] = info[2]; mill[info[1]] = (info[3] == TG)
            end
        end
        any(p -> p == 0, per) && return fallback
        is_feas(per, mill) || return fallback
        load = zeros(T)
        for n in 1:N; load[per[n]] += W[n]; end
        blocks_in(t) = [n for n in 1:N if per[n] == t]
        function wbase(t, bl)
            s = 0.0
            for c in bl; s += V[c, t, wd[c, t]]; end
            return s
        end
        pv = zeros(T)
        for t in 1:T
            bl = blocks_in(t)
            curg = 0.0
            for n in bl
                if mill[n]; curg += gain[n, t]; end
            end
            g, s = opt_mill(t, bl, 200000)
            if g > curg + 1e-9
                for n in bl; mill[n] = false; end
                for n in s; mill[n] = true; end
                pv[t] = wbase(t, bl) + g
            else
                pv[t] = wbase(t, bl) + curg
            end
        end
        lim = 20000
        maxS = 12
        scr = zeros(T)
        nmoves = Ref(0)
        rs = Ref(UInt64(0x9E3779B97F4A7C15) ⊻ UInt64(N * 7919 + T * 31 + 7))
        function rnd(k)
            x = rs[]
            x ⊻= x << 13; x ⊻= x >> 7; x ⊻= x << 17
            rs[] = x
            return Int(x % UInt64(max(k, 1))) + 1
        end

        function shift_set(n, tp)
            t = per[n]
            S = [n]
            mk = falses(N); mk[n] = true
            i = 1
            while i <= length(S)
                c = S[i]; i += 1
                if tp < t
                    for p in preds[c]
                        if !mk[p] && per[p] > tp
                            mk[p] = true; push!(S, p)
                        end
                    end
                else
                    for s in succs[c]
                        if !mk[s] && per[s] < tp
                            mk[s] = true; push!(S, s)
                        end
                    end
                end
                length(S) > maxS && return Int[]
            end
            return S
        end

        function try_apply(moved::Vector{Int}, newp::Vector{Int}, force::Bool)
            k = length(moved)
            oldp = [per[c] for c in moved]
            for t in 1:T; scr[t] = load[t]; end
            aff = Int[]
            for i in 1:k
                c = moved[i]
                scr[oldp[i]] -= W[c]; scr[newp[i]] += W[c]
                oldp[i] in aff || push!(aff, oldp[i])
                newp[i] in aff || push!(aff, newp[i])
            end
            for t in aff
                scr[t] <= M[t] + 1e-9 || return 1
            end
            for i in 1:k; per[moved[i]] = newp[i]; end
            ok = true
            for i in 1:k
                c = moved[i]; pc = per[c]
                for p in preds[c]
                    if per[p] > pc; ok = false; break; end
                end
                ok || break
                for s in succs[c]
                    if per[s] < pc; ok = false; break; end
                end
                ok || break
            end
            if !ok
                for i in 1:k; per[moved[i]] = oldp[i]; end
                return 2
            end
            na = length(aff)
            vals = zeros(na); sets = Vector{Vector{Int}}(undef, na); bls = Vector{Vector{Int}}(undef, na)
            newv = 0.0; oldv = 0.0; feas = true
            for j in 1:na
                t = aff[j]
                bl = blocks_in(t)
                g, s = opt_mill(t, bl, lim)
                if !(g > -Inf); feas = false; break; end
                vals[j] = wbase(t, bl) + g; sets[j] = s; bls[j] = bl
                newv += vals[j]; oldv += pv[t]
            end
            if feas && (force || newv > oldv + 1e-7)
                for j in 1:na
                    t = aff[j]
                    for c in bls[j]; mill[c] = false; end
                    for c in sets[j]; mill[c] = true; end
                    pv[t] = vals[j]; load[t] = scr[t]
                end
                return 0
            end
            for i in 1:k; per[moved[i]] = oldp[i]; end
            return 3
        end

        function try_eject(n, tp, force)
            t = per[n]
            S1 = shift_set(n, tp)
            isempty(S1) && return false
            sv = [per[c] for c in S1]
            inS1 = falses(N)
            for c in S1; inS1[c] = true; end
            cands = [m for m in 1:N if per[m] == tp && !inS1[m]]
            isempty(cands) && return false
            nc = length(cands)
            off = force ? rnd(nc) - 1 : 0
            for c in S1; per[c] = tp; end
            for jj in 0:(nc - 1)
                m = cands[mod(jj + off, nc) + 1]
                S2 = shift_set(m, t)
                ok = !isempty(S2)
                if ok
                    for c in S2
                        if inS1[c]; ok = false; break; end
                    end
                end
                if ok
                    for (i, c) in enumerate(S1); per[c] = sv[i]; end
                    moved = vcat(S1, S2)
                    newp = vcat(fill(tp, length(S1)), fill(t, length(S2)))
                    r = try_apply(moved, newp, force)
                    r == 0 && return true
                    for c in S1; per[c] = tp; end
                end
            end
            for (i, c) in enumerate(S1); per[c] = sv[i]; end
            return false
        end

        function local_search(off)
            while time() < deadline
                changed = false
                for ii in 0:(N - 1)
                    time() > deadline && break
                    n = mod(ii + off, N) + 1
                    t = per[n]
                    for dd in 1:(T - 1)
                        moved_flag = false
                        for tp in (t - dd, t + dd)
                            (1 <= tp <= T) || continue
                            S = shift_set(n, tp)
                            isempty(S) && continue
                            r = try_apply(S, fill(tp, length(S)), false)
                            if r == 0
                                moved_flag = true; break
                            elseif r == 1 && dd <= 3
                                if try_eject(n, tp, false)
                                    moved_flag = true; break
                                end
                            end
                        end
                        if moved_flag
                            changed = true; nmoves[] += 1; break
                        end
                    end
                end
                changed || break
            end
            return nothing
        end

        function perturb(k)
            done = 0; tries = 0
            while done < k && tries < 20 * k
                tries += 1
                n = rnd(N); t = per[n]
                tp = t + (rnd(2) == 1 ? -1 : 1) * rnd(2)
                (1 <= tp <= T) || continue
                S = shift_set(n, tp)
                isempty(S) && continue
                r = try_apply(S, fill(tp, length(S)), true)
                if r == 0
                    done += 1
                elseif r == 1
                    if try_eject(n, tp, true)
                        done += 1
                    end
                end
            end
            return done
        end

        local_search(0)
        curobj = sum(pv)
        bper = copy(per); bmill = copy(mill); bload = copy(load); bpv = copy(pv); bestobj = curobj
        iters = 0; nonimp = 0; nbest = 0
        while time() < deadline
            iters += 1
            sper = copy(per); smill = copy(mill); sload = copy(load); spv = copy(pv)
            perturb(1 + rnd(3))
            local_search(rnd(N))
            obj = sum(pv)
            if obj > bestobj + 1e-7
                bestobj = obj; bper = copy(per); bmill = copy(mill); bload = copy(load); bpv = copy(pv)
                nonimp = 0; nbest += 1
            else
                nonimp += 1
            end
            if obj >= curobj - 0.0005 * abs(bestobj)
                curobj = obj
            else
                per .= sper; mill .= smill; load .= sload; pv .= spv
            end
            if nonimp > 0 && nonimp % 50 == 0
                per .= bper; mill .= bmill; load .= bload; pv .= bpv; curobj = bestobj
            end
        end

        newobj = 0.0
        for n in 1:N; newobj += bval(n, bper[n], bmill[n]); end
        if !is_feas(bper, bmill) || newobj <= origobj + 1e-9
            return fallback
        end
        outv = Dict{String,Float64}()
        for nm in vnames; outv[string(nm)] = 0.0; end
        for n in 1:N
            d = bmill[n] ? TG : wd[n, bper[n]]
            nm = vname[n, bper[n], d]
            isempty(nm) || (outv[nm] = 1.0)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("improved" => true, "moves" => nmoves[], "ils_iters" => iters, "best_updates" => nbest, "obj_before" => origobj, "obj_after" => newobj))
    end

    result = fallback
    try
        result = improve_core()
    catch
        result = fallback
    end
    return result
end
