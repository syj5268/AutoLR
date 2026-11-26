function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    hard = t0 + max(0.5, 0.8 * budget)
    m = lr.original.model
    vnames = lr.original.variable_names
    tofl(x) = x isa Number ? Float64(x) : 0.0
    costof = Dict{String,Float64}()
    for (v, c) in objective_function(m).terms
        costof[name(v)] = Float64(c)
    end
    ysite = Dict{String,Tuple{Int,Int}}()
    zinfo = Dict{String,Tuple{Int,Int,Int}}()
    sidx = Dict{String,Int}()
    for nm in vnames
        parts = split(nm, '_')
        if length(parts) == 3 && parts[1] == "y"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3])
            if a1 !== nothing && a2 !== nothing && a1 >= 1 && a2 >= 0
                ysite[nm] = (a1, a2)
            end
        elseif length(parts) == 4 && parts[1] == "z"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3]); a3 = tryparse(Int, parts[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a1 >= 1 && a2 >= 0 && a3 >= 0
                zinfo[nm] = (a1, a2, a3)
            end
        elseif length(parts) == 2 && parts[1] == "s"
            a1 = tryparse(Int, parts[2])
            if a1 !== nothing && a1 >= 1
                sidx[nm] = a1
            end
        end
    end
    S = max(isempty(ysite) ? 0 : maximum(t[1] for t in values(ysite)), isempty(sidx) ? 0 : maximum(values(sidx)))
    P = isempty(zinfo) ? 0 : maximum(t[1] for t in values(zinfo))
    sname = fill("", S)
    for (nm, i) in sidx
        sname[i] = nm
    end
    pl = zeros(Int, P); pr = zeros(Int, P)
    for (F, Sset) in list_of_constraint_types(m)
        F == AffExpr || continue
        for cref in all_constraints(m, F, Sset)
            cn = name(cref)
            isl4 = startswith(cn, "c4_"); isr5 = startswith(cn, "c5_")
            (isl4 || isr5) || continue
            pp = tryparse(Int, cn[4:end])
            (pp === nothing || pp < 1 || pp > P) && continue
            for (v, c) in constraint_object(cref).func.terms
                si = get(sidx, name(v), 0)
                if si > 0
                    if isl4
                        pl[pp] = si
                    else
                        pr[pp] = si
                    end
                end
            end
        end
    end
    for p in 1:P
        (pl[p] == 0 || pr[p] == 0) && error("proteindesign: endpoints of pair $p not found")
    end
    nsig = ones(Int, S)
    for (nm, t) in ysite
        nsig[t[1]] = max(nsig[t[1]], t[2] + 1)
    end
    for (nm, t) in zinfo
        nsig[pl[t[1]]] = max(nsig[pl[t[1]]], t[2] + 1)
        nsig[pr[t[1]]] = max(nsig[pr[t[1]]], t[3] + 1)
    end
    slb = zeros(Int, S); sub = [nsig[i] - 1 for i in 1:S]
    for i in 1:S
        sname[i] == "" && continue
        vr = variable_by_name(m, sname[i])
        vr === nothing && continue
        if has_lower_bound(vr); slb[i] = max(0, ceil(Int, lower_bound(vr) - 1e-6)); end
        if has_upper_bound(vr); sub[i] = min(sub[i], floor(Int, upper_bound(vr) + 1e-6)); end
    end
    siteC = [fill(Inf, nsig[i]) for i in 1:S]
    yname = [fill("", nsig[i]) for i in 1:S]
    for (nm, t) in ysite
        i = t[1]; a = t[2]
        (a < slb[i] || a > sub[i]) && continue
        cc0 = get(costof, nm, 0.0)
        if cc0 < siteC[i][a+1]
            siteC[i][a+1] = cc0; yname[i][a+1] = nm
        end
    end
    pairC = [fill(Inf, nsig[pl[p]], nsig[pr[p]]) for p in 1:P]
    zname = [fill("", nsig[pl[p]], nsig[pr[p]]) for p in 1:P]
    for (nm, t) in zinfo
        p = t[1]; l = t[2]; r = t[3]
        (l < slb[pl[p]] || l > sub[pl[p]] || r < slb[pr[p]] || r > sub[pr[p]]) && continue
        cc0 = get(costof, nm, 0.0)
        if cc0 < pairC[p][l+1, r+1]
            pairC[p][l+1, r+1] = cc0; zname[p][l+1, r+1] = nm
        end
    end
    nb = [Tuple{Int,Int,Bool}[] for _ in 1:S]
    for p in 1:P
        push!(nb[pl[p]], (p, pr[p], true)); push!(nb[pr[p]], (p, pl[p], false))
    end
    dom = [Int[] for _ in 1:S]
    for i in 1:S
        for a in 0:nsig[i]-1
            isfinite(siteC[i][a+1]) && push!(dom[i], a)
        end
    end
    Ytot = 0.0
    for i in 1:S
        f = filter(isfinite, siteC[i])
        isempty(f) || (Ytot += maximum(abs.(f)))
    end
    for p in 1:P
        f = filter(isfinite, vec(pairC[p]))
        isempty(f) || (Ytot += maximum(abs.(f)))
    end
    BIG = 2.0 * Ytot + 1000.0
    spairs = Dict{Tuple{Int,Int},Vector{Int}}()
    for p in 1:P
        pl[p] == pr[p] && continue
        kk = pl[p] < pr[p] ? (pl[p], pr[p]) : (pr[p], pl[p])
        push!(get!(spairs, kk, Int[]), p)
    end
    spkeys = sort(collect(keys(spairs)))
    keymin = Dict{Tuple{Int,Int},Float64}()
    for kk in spkeys
        s0 = 0.0
        for p in spairs[kk]
            f = filter(isfinite, vec(pairC[p]))
            s0 += isempty(f) ? Inf : minimum(f)
        end
        keymin[kk] = s0
    end
    maxn = S > 0 ? maximum(nsig) : 1
    function localc(sig, i, v)
        c = siteC[i][v+1]
        for (p, o, isl) in nb[i]
            c += isl ? pairC[p][v+1, sig[o]+1] : pairC[p][sig[o]+1, v+1]
        end
        return c
    end
    function penc(sig, i, v)
        c = siteC[i][v+1]
        for (p, o, isl) in nb[i]
            x = isl ? pairC[p][v+1, sig[o]+1] : pairC[p][sig[o]+1, v+1]
            c += isfinite(x) ? x : BIG
        end
        return c
    end
    function energy(sig)
        e = 0.0
        for i in 1:S
            e += siteC[i][sig[i]+1]
        end
        for p in 1:P
            e += pairC[p][sig[pl[p]]+1, sig[pr[p]]+1]
        end
        return e
    end
    function nearest(i, x)
        isempty(dom[i]) && return 0
        bv = dom[i][1]; bd = Inf
        for v in dom[i]
            d = abs(v - x)
            if d < bd - 1e-12 || (abs(d - bd) <= 1e-12 && siteC[i][v+1] < siteC[i][bv+1])
                bd = d; bv = v
            end
        end
        return bv
    end
    function pickscore(i, sc, fallback)
        bv = -1; bs = -Inf
        for v in dom[i]
            sv = sc[v+1]
            if sv > bs + 1e-12 || (abs(sv - bs) <= 1e-12 && bv >= 0 && siteC[i][v+1] < siteC[i][bv+1])
                bs = sv; bv = v
            end
        end
        (bv < 0 || bs <= 1e-12) && return fallback
        return bv
    end
    function sig_from_s(d)
        return [nearest(i, sname[i] == "" ? 0.0 : tofl(get(d, sname[i], 0.0))) for i in 1:S]
    end
    function sig_from_vote(d, base)
        sc = [zeros(nsig[i]) for i in 1:S]
        for (k, v) in d
            fv = tofl(v)
            fv > 1e-9 || continue
            ks = string(k)
            zi = get(zinfo, ks, nothing)
            if zi !== nothing
                sc[pl[zi[1]]][zi[2]+1] += fv
            else
                yi = get(ysite, ks, nothing)
                if yi !== nothing
                    sc[yi[1]][yi[2]+1] += fv
                end
            end
        end
        return [pickscore(i, sc[i], base[i]) for i in 1:S]
    end
    function dfs!(sig, nodelimit, deadline)
        order = sortperm(collect(1:S), by = i -> (-length(nb[i]), length(dom[i]), i))
        pos = zeros(Int, S)
        for (k, i) in enumerate(order)
            pos[i] = k
        end
        vals = Vector{Vector{Int}}(undef, S)
        for i in 1:S
            rest = sort(dom[i], by = v -> (siteC[i][v+1], v))
            if 0 <= sig[i] < nsig[i] && isfinite(siteC[i][sig[i]+1])
                vals[i] = vcat([sig[i]], filter(v -> v != sig[i], rest))
            else
                vals[i] = rest
            end
        end
        asg = copy(sig)
        nodes = Ref(0)
        aborted = Ref(false)
        function rec(k)
            k > S && return true
            i = order[k]
            for v in vals[i]
                nodes[] += 1
                if nodes[] > nodelimit || (nodes[] % 1024 == 0 && time() > deadline)
                    aborted[] = true
                end
                aborted[] && return false
                ok = true
                for (p, o, isl) in nb[i]
                    if pos[o] < k
                        c = isl ? pairC[p][v+1, asg[o]+1] : pairC[p][asg[o]+1, v+1]
                        if !isfinite(c)
                            ok = false; break
                        end
                    end
                end
                ok || continue
                asg[i] = v
                rec(k + 1) && return true
            end
            return false
        end
        if rec(1)
            copyto!(sig, asg)
            return true
        end
        return false
    end
    function repair!(sig, nodelimit, deadline)
        for i in 1:S
            if !(0 <= sig[i] < nsig[i]) || !isfinite(siteC[i][sig[i]+1])
                sig[i] = nearest(i, Float64(sig[i]))
            end
        end
        maxit = 40 * S + 200
        lastch = fill(-10, S)
        cc = zeros(Int, S)
        it = 0
        while true
            fill!(cc, 0)
            totc = 0
            for p in 1:P
                if !isfinite(pairC[p][sig[pl[p]]+1, sig[pr[p]]+1])
                    cc[pl[p]] += 1; cc[pr[p]] += 1; totc += 1
                end
            end
            totc == 0 && return true
            it += 1
            it > maxit && break
            bi = 0; bcnt = 0
            for k in 0:S-1
                i = (k + it) % S + 1
                (cc[i] == 0 || it - lastch[i] <= 2) && continue
                if cc[i] > bcnt
                    bcnt = cc[i]; bi = i
                end
            end
            if bi == 0
                for i in 1:S
                    if cc[i] > bcnt
                        bcnt = cc[i]; bi = i
                    end
                end
            end
            bv = sig[bi]; bc = Inf
            for v in dom[bi]
                v == sig[bi] && continue
                c = penc(sig, bi, v)
                if c < bc
                    bc = c; bv = v
                end
            end
            sig[bi] = bv; lastch[bi] = it
        end
        return dfs!(sig, nodelimit, deadline)
    end
    function icm!(sig)
        improved = true; sweeps = 0
        while improved && sweeps < 200
            improved = false; sweeps += 1
            for i in 1:S
                bv = sig[i]; bc = localc(sig, i, sig[i])
                for v in dom[i]
                    c = localc(sig, i, v)
                    if c < bc - 1e-9
                        bc = c; bv = v
                    end
                end
                if bv != sig[i]
                    sig[i] = bv; improved = true
                end
            end
        end
        return sig
    end
    function twosite!(sig, deadline)
        bufi = fill(Inf, maxn); bufj = fill(Inf, maxn)
        anyimp = false; improved = true; rounds = 0
        while improved && rounds < 100 && time() < deadline
            improved = false; rounds += 1
            for kk in spkeys
                i = kk[1]; j = kk[2]
                plist = spairs[kk]
                for a in dom[i]
                    c = siteC[i][a+1]
                    for (p, o, isl) in nb[i]
                        o == j && continue
                        c += isl ? pairC[p][a+1, sig[o]+1] : pairC[p][sig[o]+1, a+1]
                    end
                    bufi[a+1] = c
                end
                minj = Inf
                for b in dom[j]
                    c = siteC[j][b+1]
                    for (p, o, isl) in nb[j]
                        o == i && continue
                        c += isl ? pairC[p][b+1, sig[o]+1] : pairC[p][sig[o]+1, b+1]
                    end
                    bufj[b+1] = c
                    c < minj && (minj = c)
                end
                ai = sig[i]; bj = sig[j]
                cur = bufi[ai+1] + bufj[bj+1]
                for p in plist
                    cur += pl[p] == i ? pairC[p][ai+1, bj+1] : pairC[p][bj+1, ai+1]
                end
                best = cur; ba = ai; bb = bj
                km = keymin[kk]
                for a in dom[i]
                    ca = bufi[a+1]
                    isfinite(ca) || continue
                    ca + minj + km >= best - 1e-9 && continue
                    for b in dom[j]
                        cb = bufj[b+1]
                        isfinite(cb) || continue
                        c = ca + cb
                        c + km >= best - 1e-9 && continue
                        for p in plist
                            c += pl[p] == i ? pairC[p][a+1, b+1] : pairC[p][b+1, a+1]
                        end
                        if c < best - 1e-9
                            best = c; ba = a; bb = b
                        end
                    end
                end
                if best < cur - 1e-9
                    sig[i] = ba; sig[j] = bb; improved = true; anyimp = true
                end
            end
        end
        return anyimp
    end
    function gen_raw()
        raws = Tuple{String,Vector{Int}}[]
        fvd = get(raw_data, "variables", nothing)
        if fvd isa AbstractDict
            b = sig_from_s(fvd)
            push!(raws, ("final_s", b)); push!(raws, ("final_vote", sig_from_vote(fvd, b)))
        end
        ag = get(raw_data, "aggregate_primal", nothing)
        if ag isa AbstractDict
            av = get(ag, "variables", nothing)
            if av isa AbstractDict
                b = sig_from_s(av)
                push!(raws, ("agg_s", b))
                sc = [zeros(nsig[i]) for i in 1:S]
                for (k, v) in av
                    yi = get(ysite, string(k), nothing)
                    yi === nothing && continue
                    sc[yi[1]][yi[2]+1] += tofl(v)
                end
                push!(raws, ("agg_y", [pickscore(i, sc[i], b[i]) for i in 1:S]))
                push!(raws, ("agg_vote", sig_from_vote(av, b)))
            end
        end
        its = get(raw_data, "iterates", nothing)
        if its isa AbstractVector
            for t in length(its):-1:1
                itd = its[t]
                itd isa AbstractDict || continue
                d = get(itd, "variables", nothing)
                d isa AbstractDict || continue
                b = sig_from_s(d)
                push!(raws, ("iter_s", b)); push!(raws, ("iter_vote", sig_from_vote(d, b)))
            end
        end
        return raws
    end
    function build_pool(pdead, hdead)
        raws = gen_raw()
        seen = Set{Vector{Int}}()
        fseen = Set{Vector{Int}}()
        pl0 = Tuple{Float64,Vector{Int},String}[]
        nproc = 0
        for (src, r) in raws
            (nproc > 0 && time() > pdead) && break
            r in seen && continue
            push!(seen, r)
            sg = copy(r)
            nproc += 1
            ok = repair!(sg, 100000, hdead)
            ok || continue
            icm!(sg)
            e = energy(sg)
            isfinite(e) || continue
            sg in fseen && continue
            push!(fseen, sg)
            push!(pl0, (e, sg, src))
        end
        ord = sortperm(collect(1:length(pl0)), by = k -> (pl0[k][1], k))
        return pl0[ord], length(raws), nproc
    end
    function buildsol(sig)
        vars = Dict{String,Float64}()
        for nm in vnames
            vars[nm] = 0.0
        end
        for i in 1:S
            if yname[i][sig[i]+1] != ""
                vars[yname[i][sig[i]+1]] = 1.0
            end
            if sname[i] != ""
                vars[sname[i]] = Float64(sig[i])
            end
        end
        for p in 1:P
            zn = zname[p][sig[pl[p]]+1, sig[pr[p]]+1]
            zn != "" && (vars[zn] = 1.0)
        end
        return vars
    end
    Xpool, Xnraw, Xnproc = build_pool(t0 + 0.35 * budget, hard)
    if isempty(Xpool)
        Xsg = [isempty(dom[i]) ? 0 : dom[i][argmin([siteC[i][v+1] for v in dom[i]])] for i in 1:S]
        Xok = dfs!(Xsg, typemax(Int), t0 + 0.9 * budget)
        Xok || error("proteindesign recovery: no feasible signature vector found")
        icm!(Xsg)
        push!(Xpool, (energy(Xsg), Xsg, "fallback_dfs"))
    end
    Xbest = Xpool[1]
    Xvars = buildsol(Xbest[2])
    return Dict{String,Any}("method" => "agent_generated", "variables" => Xvars,
        "diagnostics" => Dict{String,Any}("n_raw" => Xnraw, "n_processed" => Xnproc, "n_pool" => length(Xpool),
            "best_source" => Xbest[3], "best_energy" => Xbest[1]))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    Xhard = t0 + max(0.2, budget - max(0.8, 0.08 * budget))
    m = lr.original.model
    vnames = lr.original.variable_names
    tofl(x) = x isa Number ? Float64(x) : 0.0
    costof = Dict{String,Float64}()
    for (v, c) in objective_function(m).terms
        costof[name(v)] = Float64(c)
    end
    ysite = Dict{String,Tuple{Int,Int}}()
    zinfo = Dict{String,Tuple{Int,Int,Int}}()
    sidx = Dict{String,Int}()
    for nm in vnames
        parts = split(nm, '_')
        if length(parts) == 3 && parts[1] == "y"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3])
            if a1 !== nothing && a2 !== nothing && a1 >= 1 && a2 >= 0
                ysite[nm] = (a1, a2)
            end
        elseif length(parts) == 4 && parts[1] == "z"
            a1 = tryparse(Int, parts[2]); a2 = tryparse(Int, parts[3]); a3 = tryparse(Int, parts[4])
            if a1 !== nothing && a2 !== nothing && a3 !== nothing && a1 >= 1 && a2 >= 0 && a3 >= 0
                zinfo[nm] = (a1, a2, a3)
            end
        elseif length(parts) == 2 && parts[1] == "s"
            a1 = tryparse(Int, parts[2])
            if a1 !== nothing && a1 >= 1
                sidx[nm] = a1
            end
        end
    end
    S = max(isempty(ysite) ? 0 : maximum(t[1] for t in values(ysite)), isempty(sidx) ? 0 : maximum(values(sidx)))
    P = isempty(zinfo) ? 0 : maximum(t[1] for t in values(zinfo))
    sname = fill("", S)
    for (nm, i) in sidx
        sname[i] = nm
    end
    pl = zeros(Int, P); pr = zeros(Int, P)
    for (F, Sset) in list_of_constraint_types(m)
        F == AffExpr || continue
        for cref in all_constraints(m, F, Sset)
            cn = name(cref)
            isl4 = startswith(cn, "c4_"); isr5 = startswith(cn, "c5_")
            (isl4 || isr5) || continue
            pp = tryparse(Int, cn[4:end])
            (pp === nothing || pp < 1 || pp > P) && continue
            for (v, c) in constraint_object(cref).func.terms
                si = get(sidx, name(v), 0)
                if si > 0
                    if isl4
                        pl[pp] = si
                    else
                        pr[pp] = si
                    end
                end
            end
        end
    end
    for p in 1:P
        (pl[p] == 0 || pr[p] == 0) && error("proteindesign: endpoints of pair $p not found")
    end
    nsig = ones(Int, S)
    for (nm, t) in ysite
        nsig[t[1]] = max(nsig[t[1]], t[2] + 1)
    end
    for (nm, t) in zinfo
        nsig[pl[t[1]]] = max(nsig[pl[t[1]]], t[2] + 1)
        nsig[pr[t[1]]] = max(nsig[pr[t[1]]], t[3] + 1)
    end
    slb = zeros(Int, S); sub = [nsig[i] - 1 for i in 1:S]
    for i in 1:S
        sname[i] == "" && continue
        vr = variable_by_name(m, sname[i])
        vr === nothing && continue
        if has_lower_bound(vr); slb[i] = max(0, ceil(Int, lower_bound(vr) - 1e-6)); end
        if has_upper_bound(vr); sub[i] = min(sub[i], floor(Int, upper_bound(vr) + 1e-6)); end
    end
    siteC = [fill(Inf, nsig[i]) for i in 1:S]
    yname = [fill("", nsig[i]) for i in 1:S]
    for (nm, t) in ysite
        i = t[1]; a = t[2]
        (a < slb[i] || a > sub[i]) && continue
        cc0 = get(costof, nm, 0.0)
        if cc0 < siteC[i][a+1]
            siteC[i][a+1] = cc0; yname[i][a+1] = nm
        end
    end
    pairC = [fill(Inf, nsig[pl[p]], nsig[pr[p]]) for p in 1:P]
    zname = [fill("", nsig[pl[p]], nsig[pr[p]]) for p in 1:P]
    for (nm, t) in zinfo
        p = t[1]; l = t[2]; r = t[3]
        (l < slb[pl[p]] || l > sub[pl[p]] || r < slb[pr[p]] || r > sub[pr[p]]) && continue
        cc0 = get(costof, nm, 0.0)
        if cc0 < pairC[p][l+1, r+1]
            pairC[p][l+1, r+1] = cc0; zname[p][l+1, r+1] = nm
        end
    end
    nb = [Tuple{Int,Int,Bool}[] for _ in 1:S]
    for p in 1:P
        push!(nb[pl[p]], (p, pr[p], true)); push!(nb[pr[p]], (p, pl[p], false))
    end
    dom = [Int[] for _ in 1:S]
    for i in 1:S
        for a in 0:nsig[i]-1
            isfinite(siteC[i][a+1]) && push!(dom[i], a)
        end
    end
    Ytot = 0.0
    for i in 1:S
        f = filter(isfinite, siteC[i])
        isempty(f) || (Ytot += maximum(abs.(f)))
    end
    for p in 1:P
        f = filter(isfinite, vec(pairC[p]))
        isempty(f) || (Ytot += maximum(abs.(f)))
    end
    BIG = 2.0 * Ytot + 1000.0
    spairs = Dict{Tuple{Int,Int},Vector{Int}}()
    for p in 1:P
        pl[p] == pr[p] && continue
        kk = pl[p] < pr[p] ? (pl[p], pr[p]) : (pr[p], pl[p])
        push!(get!(spairs, kk, Int[]), p)
    end
    spkeys = sort(collect(keys(spairs)))
    keymin = Dict{Tuple{Int,Int},Float64}()
    for kk in spkeys
        s0 = 0.0
        for p in spairs[kk]
            f = filter(isfinite, vec(pairC[p]))
            s0 += isempty(f) ? Inf : minimum(f)
        end
        keymin[kk] = s0
    end
    maxn = S > 0 ? maximum(nsig) : 1
    function localc(sig, i, v)
        c = siteC[i][v+1]
        for (p, o, isl) in nb[i]
            c += isl ? pairC[p][v+1, sig[o]+1] : pairC[p][sig[o]+1, v+1]
        end
        return c
    end
    function penc(sig, i, v)
        c = siteC[i][v+1]
        for (p, o, isl) in nb[i]
            x = isl ? pairC[p][v+1, sig[o]+1] : pairC[p][sig[o]+1, v+1]
            c += isfinite(x) ? x : BIG
        end
        return c
    end
    function energy(sig)
        e = 0.0
        for i in 1:S
            e += siteC[i][sig[i]+1]
        end
        for p in 1:P
            e += pairC[p][sig[pl[p]]+1, sig[pr[p]]+1]
        end
        return e
    end
    function nearest(i, x)
        isempty(dom[i]) && return 0
        bv = dom[i][1]; bd = Inf
        for v in dom[i]
            d = abs(v - x)
            if d < bd - 1e-12 || (abs(d - bd) <= 1e-12 && siteC[i][v+1] < siteC[i][bv+1])
                bd = d; bv = v
            end
        end
        return bv
    end
    function pickscore(i, sc, fallback)
        bv = -1; bs = -Inf
        for v in dom[i]
            sv = sc[v+1]
            if sv > bs + 1e-12 || (abs(sv - bs) <= 1e-12 && bv >= 0 && siteC[i][v+1] < siteC[i][bv+1])
                bs = sv; bv = v
            end
        end
        (bv < 0 || bs <= 1e-12) && return fallback
        return bv
    end
    function sig_from_s(d)
        return [nearest(i, sname[i] == "" ? 0.0 : tofl(get(d, sname[i], 0.0))) for i in 1:S]
    end
    function sig_from_vote(d, base)
        sc = [zeros(nsig[i]) for i in 1:S]
        for (k, v) in d
            fv = tofl(v)
            fv > 1e-9 || continue
            ks = string(k)
            zi = get(zinfo, ks, nothing)
            if zi !== nothing
                sc[pl[zi[1]]][zi[2]+1] += fv
            else
                yi = get(ysite, ks, nothing)
                if yi !== nothing
                    sc[yi[1]][yi[2]+1] += fv
                end
            end
        end
        return [pickscore(i, sc[i], base[i]) for i in 1:S]
    end
    function dfs!(sig, nodelimit, deadline)
        order = sortperm(collect(1:S), by = i -> (-length(nb[i]), length(dom[i]), i))
        pos = zeros(Int, S)
        for (k, i) in enumerate(order)
            pos[i] = k
        end
        vals = Vector{Vector{Int}}(undef, S)
        for i in 1:S
            rest = sort(dom[i], by = v -> (siteC[i][v+1], v))
            if 0 <= sig[i] < nsig[i] && isfinite(siteC[i][sig[i]+1])
                vals[i] = vcat([sig[i]], filter(v -> v != sig[i], rest))
            else
                vals[i] = rest
            end
        end
        asg = copy(sig)
        nodes = Ref(0)
        aborted = Ref(false)
        function rec(k)
            k > S && return true
            i = order[k]
            for v in vals[i]
                nodes[] += 1
                if nodes[] > nodelimit || (nodes[] % 1024 == 0 && time() > deadline)
                    aborted[] = true
                end
                aborted[] && return false
                ok = true
                for (p, o, isl) in nb[i]
                    if pos[o] < k
                        c = isl ? pairC[p][v+1, asg[o]+1] : pairC[p][asg[o]+1, v+1]
                        if !isfinite(c)
                            ok = false; break
                        end
                    end
                end
                ok || continue
                asg[i] = v
                rec(k + 1) && return true
            end
            return false
        end
        if rec(1)
            copyto!(sig, asg)
            return true
        end
        return false
    end
    function repair!(sig, nodelimit, deadline)
        for i in 1:S
            if !(0 <= sig[i] < nsig[i]) || !isfinite(siteC[i][sig[i]+1])
                sig[i] = nearest(i, Float64(sig[i]))
            end
        end
        maxit = 40 * S + 200
        lastch = fill(-10, S)
        cc = zeros(Int, S)
        it = 0
        while true
            fill!(cc, 0)
            totc = 0
            for p in 1:P
                if !isfinite(pairC[p][sig[pl[p]]+1, sig[pr[p]]+1])
                    cc[pl[p]] += 1; cc[pr[p]] += 1; totc += 1
                end
            end
            totc == 0 && return true
            it += 1
            it > maxit && break
            bi = 0; bcnt = 0
            for k in 0:S-1
                i = (k + it) % S + 1
                (cc[i] == 0 || it - lastch[i] <= 2) && continue
                if cc[i] > bcnt
                    bcnt = cc[i]; bi = i
                end
            end
            if bi == 0
                for i in 1:S
                    if cc[i] > bcnt
                        bcnt = cc[i]; bi = i
                    end
                end
            end
            bv = sig[bi]; bc = Inf
            for v in dom[bi]
                v == sig[bi] && continue
                c = penc(sig, bi, v)
                if c < bc
                    bc = c; bv = v
                end
            end
            sig[bi] = bv; lastch[bi] = it
        end
        return dfs!(sig, nodelimit, deadline)
    end
    function icm!(sig)
        improved = true; sweeps = 0
        while improved && sweeps < 200
            improved = false; sweeps += 1
            for i in 1:S
                bv = sig[i]; bc = localc(sig, i, sig[i])
                for v in dom[i]
                    c = localc(sig, i, v)
                    if c < bc - 1e-9
                        bc = c; bv = v
                    end
                end
                if bv != sig[i]
                    sig[i] = bv; improved = true
                end
            end
        end
        return sig
    end
    function twosite!(sig, deadline)
        bufi = fill(Inf, maxn); bufj = fill(Inf, maxn)
        anyimp = false; improved = true; rounds = 0
        while improved && rounds < 100 && time() < deadline
            improved = false; rounds += 1
            for kk in spkeys
                i = kk[1]; j = kk[2]
                plist = spairs[kk]
                for a in dom[i]
                    c = siteC[i][a+1]
                    for (p, o, isl) in nb[i]
                        o == j && continue
                        c += isl ? pairC[p][a+1, sig[o]+1] : pairC[p][sig[o]+1, a+1]
                    end
                    bufi[a+1] = c
                end
                minj = Inf
                for b in dom[j]
                    c = siteC[j][b+1]
                    for (p, o, isl) in nb[j]
                        o == i && continue
                        c += isl ? pairC[p][b+1, sig[o]+1] : pairC[p][sig[o]+1, b+1]
                    end
                    bufj[b+1] = c
                    c < minj && (minj = c)
                end
                ai = sig[i]; bj = sig[j]
                cur = bufi[ai+1] + bufj[bj+1]
                for p in plist
                    cur += pl[p] == i ? pairC[p][ai+1, bj+1] : pairC[p][bj+1, ai+1]
                end
                best = cur; ba = ai; bb = bj
                km = keymin[kk]
                for a in dom[i]
                    ca = bufi[a+1]
                    isfinite(ca) || continue
                    ca + minj + km >= best - 1e-9 && continue
                    for b in dom[j]
                        cb = bufj[b+1]
                        isfinite(cb) || continue
                        c = ca + cb
                        c + km >= best - 1e-9 && continue
                        for p in plist
                            c += pl[p] == i ? pairC[p][a+1, b+1] : pairC[p][b+1, a+1]
                        end
                        if c < best - 1e-9
                            best = c; ba = a; bb = b
                        end
                    end
                end
                if best < cur - 1e-9
                    sig[i] = ba; sig[j] = bb; improved = true; anyimp = true
                end
            end
        end
        return anyimp
    end
    function gen_raw()
        raws = Tuple{String,Vector{Int}}[]
        fvd = get(raw_data, "variables", nothing)
        if fvd isa AbstractDict
            b = sig_from_s(fvd)
            push!(raws, ("final_s", b)); push!(raws, ("final_vote", sig_from_vote(fvd, b)))
        end
        ag = get(raw_data, "aggregate_primal", nothing)
        if ag isa AbstractDict
            av = get(ag, "variables", nothing)
            if av isa AbstractDict
                b = sig_from_s(av)
                push!(raws, ("agg_s", b))
                sc = [zeros(nsig[i]) for i in 1:S]
                for (k, v) in av
                    yi = get(ysite, string(k), nothing)
                    yi === nothing && continue
                    sc[yi[1]][yi[2]+1] += tofl(v)
                end
                push!(raws, ("agg_y", [pickscore(i, sc[i], b[i]) for i in 1:S]))
                push!(raws, ("agg_vote", sig_from_vote(av, b)))
            end
        end
        its = get(raw_data, "iterates", nothing)
        if its isa AbstractVector
            for t in length(its):-1:1
                itd = its[t]
                itd isa AbstractDict || continue
                d = get(itd, "variables", nothing)
                d isa AbstractDict || continue
                b = sig_from_s(d)
                push!(raws, ("iter_s", b)); push!(raws, ("iter_vote", sig_from_vote(d, b)))
            end
        end
        return raws
    end
    function build_pool(pdead, hdead)
        raws = gen_raw()
        seen = Set{Vector{Int}}()
        fseen = Set{Vector{Int}}()
        pl0 = Tuple{Float64,Vector{Int},String}[]
        nproc = 0
        for (src, r) in raws
            (nproc > 0 && time() > pdead) && break
            r in seen && continue
            push!(seen, r)
            sg = copy(r)
            nproc += 1
            ok = repair!(sg, 100000, hdead)
            ok || continue
            icm!(sg)
            e = energy(sg)
            isfinite(e) || continue
            sg in fseen && continue
            push!(fseen, sg)
            push!(pl0, (e, sg, src))
        end
        ord = sortperm(collect(1:length(pl0)), by = k -> (pl0[k][1], k))
        return pl0[ord], length(raws), nproc
    end
    function buildsol(sig)
        vars = Dict{String,Float64}()
        for nm in vnames
            vars[nm] = 0.0
        end
        for i in 1:S
            if yname[i][sig[i]+1] != ""
                vars[yname[i][sig[i]+1]] = 1.0
            end
            if sname[i] != ""
                vars[sname[i]] = Float64(sig[i])
            end
        end
        for p in 1:P
            zn = zname[p][sig[pl[p]]+1, sig[pr[p]]+1]
            zn != "" && (vars[zn] = 1.0)
        end
        return vars
    end
    Xinvars = Dict{String,Float64}()
    for (Xk0, Xv0) in feasible_solution
        Xinvars[string(Xk0)] = tofl(Xv0)
    end
    Xin = fill(-1, S)
    for (nm, ia) in ysite
        if get(Xinvars, nm, 0.0) > 0.5
            Xin[ia[1]] = ia[2]
        end
    end
    for i in 1:S
        if Xin[i] < 0 || Xin[i] >= nsig[i]
            Xin[i] = nearest(i, sname[i] == "" ? 0.0 : get(Xinvars, sname[i], 0.0))
        end
    end
    Xinobj = 0.0
    for (nm, cf) in costof
        Xinobj += cf * get(Xinvars, nm, 0.0)
    end
    Xstarts = Vector{Vector{Int}}()
    Xseen = Set{Vector{Int}}()
    if isfinite(energy(Xin))
        Xs = copy(Xin); twosite!(Xs, Xhard)
        push!(Xstarts, Xs); push!(Xseen, Xs)
    end
    Xpool, Xnraw, Xnproc = build_pool(t0 + 0.15 * (Xhard - t0), Xhard)
    for Xe in Xpool
        length(Xstarts) >= 5 && break
        time() > Xhard && break
        Xs = copy(Xe[2]); twosite!(Xs, Xhard)
        Xs in Xseen && continue
        push!(Xstarts, Xs); push!(Xseen, Xs)
    end
    Xns = length(Xstarts)
    if Xns == 0
        return Dict{String,Any}("method" => "agent_generated", "variables" => Xinvars,
            "diagnostics" => Dict{String,Any}("improved" => false, "n_starts" => 0))
    end
    Xfreq = [zeros(nsig[i]) for i in 1:S]
    Xits = get(raw_data, "iterates", nothing)
    if Xits isa AbstractVector
        for Xit in Xits
            Xit isa AbstractDict || continue
            Xd = get(Xit, "variables", nothing)
            Xd isa AbstractDict || continue
            Xb = sig_from_s(Xd)
            for i in 1:S
                Xfreq[i][Xb[i]+1] += 1.0
            end
        end
    end
    Xdis = [sum(Xfreq[i]) > 0 ? 1.0 - maximum(Xfreq[i]) / sum(Xfreq[i]) : 0.0 for i in 1:S]
    Xhasdis = S > 0 && maximum(Xdis) > 0.0
    Xdisorder = sortperm(collect(1:S), by = q -> (-Xdis[q], q))
    Xalt = [sort(copy(dom[q]), by = v -> (-Xfreq[q][v+1], siteC[q][v+1], v)) for q in 1:S]
    Xrng = Ref(UInt64(0x9E3779B97F4A7C15))
    function Xnext(n::Int)
        Xrng[] = Xrng[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        return n <= 1 ? 0 : Int((Xrng[] >> 33) % UInt64(n))
    end
    Xcur = [copy(q) for q in Xstarts]
    XcurE = [energy(q) for q in Xstarts]
    Xtb = [copy(q) for q in Xstarts]
    XtbE = copy(XcurE)
    Xstall = zeros(Int, Xns)
    Xgi = argmin(XtbE)
    Xg = copy(Xtb[Xgi]); XgE = XtbE[Xgi]
    Xiter = 0
    Xkmax = max(1, min(S, max(3, div(S, 3))))
    while time() < Xhard && S > 0
        Xiter += 1
        Xt = (Xiter - 1) % Xns + 1
        Xsg = copy(Xcur[Xt])
        Xk = 1 + Xnext(Xkmax)
        Xuse = (Xiter % 2 == 0) && Xhasdis
        if Xuse
            Xcand = Xdisorder[1:min(S, 2 * Xk + 1)]
        else
            Xle = [siteC[q][Xsg[q]+1] + 0.5 * (localc(Xsg, q, Xsg[q]) - siteC[q][Xsg[q]+1]) for q in 1:S]
            Xcand = sortperm(collect(1:S), by = q -> (-Xle[q], q))[1:min(S, 2 * Xk + 1)]
        end
        Xlst = copy(Xcand)
        for Xr in 1:min(Xk, length(Xlst))
            Xidx = 1 + Xnext(length(Xlst))
            Xi = Xlst[Xidx]
            deleteat!(Xlst, Xidx)
            if Xuse
                Xopts = [v for v in Xalt[Xi] if v != Xsg[Xi]]
                isempty(Xopts) && continue
                Xsg[Xi] = Xopts[1 + Xnext(min(3, length(Xopts)))]
            else
                Xal = Tuple{Float64,Int}[]
                for v in dom[Xi]
                    v == Xsg[Xi] && continue
                    push!(Xal, (penc(Xsg, Xi, v), v))
                end
                isempty(Xal) && continue
                sort!(Xal)
                Xsg[Xi] = Xal[1 + Xnext(min(3, length(Xal)))][2]
            end
        end
        repair!(Xsg, 20000, Xhard) || continue
        icm!(Xsg)
        twosite!(Xsg, Xhard)
        Xe2 = energy(Xsg)
        isfinite(Xe2) || continue
        if Xe2 < XtbE[Xt] - 1e-9
            Xtb[Xt] = copy(Xsg); XtbE[Xt] = Xe2; Xstall[Xt] = 0
            if Xe2 < XgE - 1e-9
                Xg = copy(Xsg); XgE = Xe2
            end
        else
            Xstall[Xt] += 1
        end
        if Xe2 <= XcurE[Xt] + 1e-9 || Xe2 <= XtbE[Xt] + 0.003 * abs(XtbE[Xt])
            Xcur[Xt] = Xsg; XcurE[Xt] = Xe2
        end
        if Xstall[Xt] > 30
            Xcur[Xt] = copy(Xtb[Xt]); XcurE[Xt] = XtbE[Xt]; Xstall[Xt] = 0
        end
    end
    if XgE < Xinobj - 1e-9
        return Dict{String,Any}("method" => "agent_generated", "variables" => buildsol(Xg),
            "diagnostics" => Dict{String,Any}("improved" => true, "n_starts" => Xns, "iterations" => Xiter,
                "input_obj" => Xinobj, "best_energy" => XgE))
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => Xinvars,
        "diagnostics" => Dict{String,Any}("improved" => false, "n_starts" => Xns, "iterations" => Xiter))
end