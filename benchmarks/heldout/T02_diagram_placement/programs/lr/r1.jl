function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    MD = lr.original.model
    vnames = String[string(s) for s in lr.original.variable_names]
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for kk in 1:nv
        vidx[vnames[kk]] = kk
    end
    discset = Set{String}(String[string(s) for s in lr.original.discrete_var_names])
    lb = fill(-Inf, nv); ub = fill(Inf, nv); isdisc = falses(nv)
    for kk in 1:nv
        isdisc[kk] = vnames[kk] in discset
    end
    vmap = Dict{VariableRef,Int}()
    for vr in all_variables(MD)
        kk = get(vidx, name(vr), 0)
        kk == 0 && continue
        vmap[vr] = kk
        if is_binary(vr)
            isdisc[kk] = true; lb[kk] = max(lb[kk], 0.0); ub[kk] = min(ub[kk], 1.0)
        end
        if is_integer(vr)
            isdisc[kk] = true
        end
        if has_lower_bound(vr)
            lb[kk] = max(lb[kk], Float64(lower_bound(vr)))
        end
        if has_upper_bound(vr)
            ub[kk] = min(ub[kk], Float64(upper_bound(vr)))
        end
        if is_fixed(vr)
            lb[kk] = Float64(fix_value(vr)); ub[kk] = lb[kk]
        end
    end
    objsgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    objc = zeros(nv)
    objf = objective_function(MD)
    if objf isa GenericAffExpr
        for (vr, cf) in objf.terms
            kk = get(vmap, vr, 0)
            kk > 0 && (objc[kk] += objsgn * Float64(cf))
        end
    elseif objf isa VariableRef
        kobj = get(vmap, objf, 0)
        kobj > 0 && (objc[kobj] += objsgn)
    end
    ct = Vector{Vector{Int}}(); cc = Vector{Vector{Float64}}(); clo = Float64[]; chi = Float64[]; cnm = String[]
    for (F, S) in list_of_constraint_types(MD)
        F <: GenericAffExpr || continue
        for cref in all_constraints(MD, F, S)
            co = constraint_object(cref)
            fn = co.func; st = co.set
            lo = -Inf; hi = Inf
            if st isa MOI.GreaterThan
                lo = Float64(st.lower)
            elseif st isa MOI.LessThan
                hi = Float64(st.upper)
            elseif st isa MOI.EqualTo
                lo = Float64(st.value); hi = lo
            elseif st isa MOI.Interval
                lo = Float64(st.lower); hi = Float64(st.upper)
            else
                continue
            end
            lo -= Float64(fn.constant); hi -= Float64(fn.constant)
            ts = Int[]; cs = Float64[]
            for (vr, cf) in fn.terms
                kk = get(vmap, vr, 0)
                (kk == 0 || cf == 0) && continue
                push!(ts, kk); push!(cs, Float64(cf))
            end
            push!(ct, ts); push!(cc, cs); push!(clo, lo); push!(chi, hi); push!(cnm, name(cref))
        end
    end
    ncon = length(ct)
    ncont = zeros(Int, ncon)
    discInc = [Int[] for _ in 1:nv]
    singleOf = [Int[] for _ in 1:nv]
    contAff = [Int[] for _ in 1:nv]
    coupling = Int[]
    for ci in 1:ncon
        nc = 0; wl = 0
        for kk in ct[ci]
            if !isdisc[kk]
                nc += 1; wl = kk
            end
        end
        ncont[ci] = nc
        if nc == 0
            for kk in ct[ci]; push!(discInc[kk], ci); end
        elseif nc == 1
            push!(singleOf[wl], ci)
            for kk in ct[ci]; isdisc[kk] && push!(contAff[kk], wl); end
        else
            push!(coupling, ci)
        end
    end
    for kk in 1:nv
        unique!(contAff[kk]); unique!(discInc[kk])
    end
    contVars = Int[kk for kk in 1:nv if !isdisc[kk]]
    discVars = Int[kk for kk in 1:nv if isdisc[kk]]
    x = zeros(nv); val = zeros(nv); Lb = copy(lb); Ub = copy(ub)
    function recomp!(w::Int)
        lw = lb[w]; uw = ub[w]
        for ci in singleOf[w]
            ts = ct[ci]; cs = cc[ci]
            a = 0.0; rest = 0.0
            for q in eachindex(ts)
                kk = ts[q]
                if kk == w
                    a += cs[q]
                else
                    rest += cs[q] * x[kk]
                end
            end
            abs(a) < 1e-15 && continue
            lo = clo[ci]; hi = chi[ci]
            if a > 0
                isfinite(lo) && (lw = max(lw, (lo - rest) / a))
                isfinite(hi) && (uw = min(uw, (hi - rest) / a))
            else
                isfinite(lo) && (uw = min(uw, (lo - rest) / a))
                isfinite(hi) && (lw = max(lw, (hi - rest) / a))
            end
        end
        Lb[w] = lw; Ub[w] = uw
        return nothing
    end
    function recompall!()
        for w in contVars; recomp!(w); end
        return nothing
    end
    function evalobj()
        for w in contVars
            lw = Lb[w]; uw = Ub[w]
            lw > uw + 1e-7 && return Inf
            if objc[w] >= 0
                vv = isfinite(lw) ? lw : (isfinite(uw) ? min(uw, 0.0) : 0.0)
            else
                vv = isfinite(uw) ? uw : (isfinite(lw) ? max(lw, 0.0) : 0.0)
            end
            val[w] = vv
        end
        for ci in coupling
            ts = ct[ci]; cs = cc[ci]
            s = 0.0
            for q in eachindex(ts)
                kk = ts[q]
                s += cs[q] * (isdisc[kk] ? x[kk] : val[kk])
            end
            need = 0.0; dsg = 1.0
            if s < clo[ci] - 1e-9
                need = clo[ci] - s; dsg = 1.0
            elseif s > chi[ci] + 1e-9
                need = s - chi[ci]; dsg = -1.0
            else
                continue
            end
            guard = 0
            while need > 1e-9
                guard += 1
                guard > length(ts) + 2 && return Inf
                bq = 0; br = Inf
                for q in eachindex(ts)
                    kk = ts[q]
                    isdisc[kk] && continue
                    a = cs[q] * dsg
                    room = a > 0 ? Ub[kk] - val[kk] : val[kk] - Lb[kk]
                    room <= 1e-12 && continue
                    rr = (a > 0 ? objc[kk] : -objc[kk]) / abs(a)
                    if rr < br
                        br = rr; bq = q
                    end
                end
                bq == 0 && return Inf
                kk = ts[bq]; a = cs[bq] * dsg
                room = a > 0 ? Ub[kk] - val[kk] : val[kk] - Lb[kk]
                step = min(room, need / abs(a))
                val[kk] += a > 0 ? step : -step
                need -= step * abs(a)
            end
        end
        tot = 0.0
        for kk in discVars; tot += objc[kk] * x[kk]; end
        for w in contVars; tot += objc[w] * val[w]; end
        return tot
    end
    function consok(ci::Int)
        ts = ct[ci]; cs = cc[ci]
        s = 0.0
        for q in eachindex(ts)
            kk = ts[q]
            s += cs[q] * (isdisc[kk] ? x[kk] : val[kk])
        end
        tol = 1e-6 * max(1.0, abs(isfinite(clo[ci]) ? clo[ci] : chi[ci]))
        return s >= clo[ci] - tol && s <= chi[ci] + tol
    end
    function fullcheck()
        for kk in 1:nv
            vv = isdisc[kk] ? x[kk] : val[kk]
            isfinite(vv) || return false
            (vv < lb[kk] - 1e-6 || vv > ub[kk] + 1e-6) && return false
            (isdisc[kk] && abs(vv - round(vv)) > 1e-9) && return false
        end
        for ci in 1:ncon
            consok(ci) || return false
        end
        return true
    end
    function outvars()
        d = Dict{String,Float64}()
        for kk in 1:nv
            vv = isdisc[kk] ? round(x[kk]) : val[kk]
            isfinite(lb[kk]) && (vv = max(vv, lb[kk]))
            isfinite(ub[kk]) && (vv = min(vv, ub[kk]))
            d[vnames[kk]] = vv
        end
        return d
    end
    rowlist = Tuple{Int,Int}[]; collist = Tuple{Int,Int}[]; zlist = Tuple{Int,Int,Int}[]
    for kk in 1:nv
        sn = vnames[kk]
        mt = match(r"^row_(\d+)$", sn)
        if mt !== nothing
            push!(rowlist, (parse(Int, mt.captures[1]), kk)); continue
        end
        mt = match(r"^col_(\d+)$", sn)
        if mt !== nothing
            push!(collist, (parse(Int, mt.captures[1]), kk)); continue
        end
        mt = match(r"^z_(\d+)_(\d+)$", sn)
        if mt !== nothing
            push!(zlist, (parse(Int, mt.captures[1]), parse(Int, mt.captures[2]), kk))
        end
    end
    N = isempty(rowlist) ? 0 : maximum(tt[1] for tt in rowlist)
    P = isempty(zlist) ? 0 : maximum(tt[1] for tt in zlist)
    rv = zeros(Int, N); cv = zeros(Int, N); zv = zeros(Int, P, 4)
    zinfoP = zeros(Int, nv); zinfoK = zeros(Int, nv)
    for tt in rowlist; rv[tt[1]] = tt[2]; end
    for tt in collist; tt[1] <= N && (cv[tt[1]] = tt[2]); end
    for tt in zlist
        if 1 <= tt[2] <= 4
            zv[tt[1], tt[2]] = tt[3]; zinfoP[tt[3]] = tt[1]; zinfoK[tt[3]] = tt[2]
        end
    end
    entAx = zeros(Int, nv); entId = zeros(Int, nv)
    for e in 1:N
        entAx[rv[e]] = 1; entId[rv[e]] = e; entAx[cv[e]] = 2; entId[cv[e]] = e
    end
    plo = zeros(Int, 2, N); phi = zeros(Int, 2, N)
    for e in 1:N, ax in 1:2
        kk = ax == 1 ? rv[e] : cv[e]
        plo[ax, e] = isfinite(lb[kk]) ? ceil(Int, lb[kk] - 1e-9) : -1000000
        phi[ax, e] = isfinite(ub[kk]) ? floor(Int, ub[kk] + 1e-9) : 1000000
    end
    optA = zeros(Int, P, 4); optB = zeros(Int, P, 4); optAx = zeros(Int, P, 4); optG = zeros(Int, P, 4); optC = zeros(Int, P, 4)
    for ci in 1:ncon
        ncont[ci] == 0 || continue
        ts = ct[ci]; cs = cc[ci]
        length(ts) == 3 || continue
        zk = 0; pa = 0; pb = 0; ca = 0.0; cb = 0.0; cz = 0.0; bad = false
        for q in 1:3
            kk = ts[q]
            if zinfoP[kk] > 0
                if zk == 0
                    zk = kk; cz = cs[q]
                else
                    bad = true
                end
            elseif entAx[kk] > 0
                if pa == 0
                    pa = kk; ca = cs[q]
                elseif pb == 0
                    pb = kk; cb = cs[q]
                else
                    bad = true
                end
            else
                bad = true
            end
        end
        (bad || zk == 0 || pa == 0 || pb == 0) && continue
        entAx[pa] == entAx[pb] || continue
        lo = clo[ci]; hi = chi[ci]
        if isfinite(lo) && !isfinite(hi)
            lo = lo
        elseif isfinite(hi) && !isfinite(lo)
            lo = -hi; ca = -ca; cb = -cb; cz = -cz
        else
            continue
        end
        (abs(ca + cb) < 1e-9 && abs(ca) > 1e-9) || continue
        if ca < 0
            pa, pb = pb, pa
            ca, cb = cb, ca
        end
        p = zinfoP[zk]; kz = zinfoK[zk]
        optA[p, kz] = entId[pa]; optB[p, kz] = entId[pb]; optAx[p, kz] = entAx[pa]
        optG[p, kz] = ceil(Int, (lo - cz) / ca - 1e-7); optC[p, kz] = ci
    end
    pI = zeros(Int, P); pJ = zeros(Int, P)
    for p in 1:P
        for kz in 1:4
            optA[p, kz] == 0 && continue
            if kz == 1 || kz == 3
                pJ[p] = optA[p, kz]; pI[p] = optB[p, kz]
            else
                pI[p] = optA[p, kz]; pJ[p] = optB[p, kz]
            end
            break
        end
        for kz in 1:4
            optA[p, kz] != 0 && continue
            optAx[p, kz] = kz <= 2 ? 1 : 2
            if kz == 1 || kz == 3
                optA[p, kz] = pJ[p]; optB[p, kz] = pI[p]
            else
                optA[p, kz] = pI[p]; optB[p, kz] = pJ[p]
            end
            optG[p, kz] = 1
        end
    end
    geff = [max(optG[p, kz], 1) for p in 1:P, kz in 1:4]
    pairsOf = [Int[] for _ in 1:N]
    for p in 1:P
        push!(pairsOf[pI[p]], p); push!(pairsOf[pJ[p]], p)
    end
    edgePair = falses(P)
    for p in 1:P, kz in 1:4
        (zv[p, kz] > 0 && !isempty(contAff[zv[p, kz]])) && (edgePair[p] = true)
    end
    pos = zeros(Int, 2, N); opt = zeros(Int, P)
    function slack(p::Int, kz::Int)
        ax = optAx[p, kz]
        return pos[ax, optA[p, kz]] - pos[ax, optB[p, kz]] - geff[p, kz]
    end
    rawv = get(raw_data, "variables", nothing)
    agg = get(raw_data, "aggregate_primal", nothing)
    aggv = agg isa AbstractDict ? get(agg, "variables", nothing) : nothing
    function getv(d, key::String)
        d isa AbstractDict || return NaN
        vv = get(d, key, nothing)
        vv === nothing && return NaN
        try
            return Float64(vv)
        catch
            return NaN
        end
    end
    initpos = zeros(Int, 2, N); aggc = zeros(N)
    for e in 1:N
        r0 = getv(rawv, vnames[rv[e]])
        (isnan(r0) || !isfinite(r0)) && (r0 = getv(aggv, vnames[rv[e]]))
        (isnan(r0) || !isfinite(r0)) && (r0 = 0.5 * (plo[1, e] + phi[1, e]))
        initpos[1, e] = clamp(round(Int, r0), plo[1, e], phi[1, e])
        c0 = getv(aggv, vnames[cv[e]])
        (isnan(c0) || !isfinite(c0)) && (c0 = getv(rawv, vnames[cv[e]]))
        (isnan(c0) || !isfinite(c0)) && (c0 = 0.5 * (plo[2, e] + phi[2, e]))
        initpos[2, e] = clamp(round(Int, c0), plo[2, e], phi[2, e])
        aggc[e] = c0
    end
    zl = zeros(Int, P)
    for p in 1:P
        bk = 0; bvv = 0.5
        for kz in 1:4
            vv = getv(rawv, vnames[zv[p, kz]])
            if !isnan(vv) && vv > bvv
                bvv = vv; bk = kz
            end
        end
        zl[p] = bk
    end
    dualByName = Dict{String,Float64}()
    try
        dvv = get(raw_data, "dual_variables", nothing)
        rd = lr.relaxed_data
        if dvv !== nothing
            for t in 1:min(length(rd), length(dvv))
                dualByName[string(rd[t].name)] = Float64(dvv[t])
            end
        end
    catch
    end
    lam = zeros(P, 4)
    for p in 1:P, kz in 1:4
        optC[p, kz] > 0 && (lam[p, kz] = get(dualByName, cnm[optC[p, kz]], 0.0))
    end
    for kk in discVars
        vv = getv(rawv, vnames[kk])
        (isnan(vv) || !isfinite(vv)) && (vv = 0.0)
        vv = round(vv)
        isfinite(lb[kk]) && (vv = max(vv, lb[kk]))
        isfinite(ub[kk]) && (vv = min(vv, ub[kk]))
        x[kk] = vv
    end
    function axis_pass!(ax::Int)
        indeg = zeros(Int, N)
        ins = [Int[] for _ in 1:N]; outs = [Int[] for _ in 1:N]
        for p in 1:P
            kz = opt[p]
            (kz == 0 || optAx[p, kz] != ax) && continue
            a = optA[p, kz]; b = optB[p, kz]
            push!(ins[a], p); push!(outs[b], p); indeg[a] += 1
        end
        topo = Int[]; done = falses(N)
        for _ in 1:N
            bst = 0
            for e in 1:N
                (done[e] || indeg[e] > 0) && continue
                if bst == 0 || pos[ax, e] < pos[ax, bst]
                    bst = e
                end
            end
            if bst == 0
                cyc = Int[]
                for p in 1:P
                    kz = opt[p]
                    (kz == 0 || optAx[p, kz] != ax) && continue
                    (!done[optA[p, kz]] && !done[optB[p, kz]]) && push!(cyc, p)
                end
                return false, cyc
            end
            done[bst] = true; push!(topo, bst)
            for p in outs[bst]
                indeg[optA[p, opt[p]]] -= 1
            end
        end
        Ev = zeros(Int, N); Lv = zeros(Int, N); pe = zeros(Int, N); sl = zeros(Int, N)
        for e in topo
            Ev[e] = plo[ax, e]
            for p in ins[e]
                kz = opt[p]
                vv = Ev[optB[p, kz]] + geff[p, kz]
                if vv > Ev[e]
                    Ev[e] = vv; pe[e] = p
                end
            end
        end
        for t in N:-1:1
            e = topo[t]
            Lv[e] = phi[ax, e]
            for p in outs[e]
                kz = opt[p]
                vv = Lv[optA[p, kz]] - geff[p, kz]
                if vv < Lv[e]
                    Lv[e] = vv; sl[e] = p
                end
            end
        end
        for e in topo
            if Ev[e] > Lv[e]
                chain = Int[]
                f = e
                while pe[f] != 0
                    push!(chain, pe[f]); f = optB[pe[f], opt[pe[f]]]
                end
                f = e
                while sl[f] != 0
                    push!(chain, sl[f]); f = optA[sl[f], opt[sl[f]]]
                end
                return false, chain
            end
        end
        for e in topo
            lowb = Ev[e]
            for p in ins[e]
                kz = opt[p]
                lowb = max(lowb, pos[ax, optB[p, kz]] + geff[p, kz])
            end
            pos[ax, e] = clamp(pos[ax, e], lowb, Lv[e])
        end
        return true, Int[]
    end
    nswitch = [0]
    function repair!()
        tabu = falses(P)
        for it in 1:(2 * P + 10)
            okr, fr = axis_pass!(1)
            fax = 1; cands = fr
            if okr
                okc, fc = axis_pass!(2)
                okc && return true
                fax = 2; cands = fc
            end
            oax = 3 - fax
            best = 0; bestk = 0; bests = Inf
            for p in cands
                tabu[p] && continue
                k = opt[p]
                ka = oax == 1 ? 1 : 3
                kb = ka + 1
                da = pos[oax, optA[p, ka]] - pos[oax, optB[p, ka]]
                db = pos[oax, optA[p, kb]] - pos[oax, optB[p, kb]]
                kk2 = da > db ? ka : (db > da ? kb : (geff[p, ka] <= geff[p, kb] ? ka : kb))
                sf = max(0, geff[p, kk2] - (kk2 == ka ? da : db))
                sc = (sf + 1.0) / ((1.0 + abs(lam[p, k])) * max(geff[p, k], 1))
                if sc < bests
                    bests = sc; best = p; bestk = kk2
                end
            end
            best == 0 && return false
            opt[best] = bestk; tabu[best] = true; nswitch[1] += 1
        end
        return false
    end
    function attempt_lr!()
        pos .= initpos
        for p in 1:P
            opt[p] = 0
            kz = zl[p]
            if kz > 0 && optAx[p, kz] == 1 && slack(p, kz) >= 0
                opt[p] = kz
            end
        end
        ordc = sort(collect(1:N), by = e -> (pos[2, e], aggc[e], e))
        rk = zeros(Int, N)
        for t in 1:N; rk[ordc[t]] = t; end
        for p in 1:P
            opt[p] != 0 && continue
            for kz in 1:4
                if optAx[p, kz] == 1 && slack(p, kz) >= 0
                    opt[p] = kz; break
                end
            end
            opt[p] != 0 && continue
            for kz in 1:4
                if optAx[p, kz] == 2 && rk[optA[p, kz]] > rk[optB[p, kz]]
                    opt[p] = kz; break
                end
            end
            opt[p] == 0 && (opt[p] = 3)
        end
        return repair!()
    end
    function attempt_grid!(trans::Bool)
        pos .= initpos
        a1 = trans ? 2 : 1; a2 = 3 - a1
        kg = max(1, ceil(Int, sqrt(N)))
        ordg = sort(collect(1:N), by = e -> (pos[a1, e], pos[a2, e], e))
        gr = zeros(Int, N); gc = zeros(Int, N)
        for t in 1:N; gr[ordg[t]] = div(t - 1, kg); end
        for g in 0:div(max(N - 1, 0), kg)
            mem = Int[e for e in ordg if gr[e] == g]
            sort!(mem, by = e -> (pos[a2, e], e))
            for t in eachindex(mem); gc[mem[t]] = t; end
        end
        for p in 1:P
            i = pI[p]; j = pJ[p]
            opt[p] = 0
            for kz in 1:4
                a = optA[p, kz]; b = optB[p, kz]
                if gr[i] != gr[j]
                    if optAx[p, kz] == a1 && gr[a] > gr[b]
                        opt[p] = kz; break
                    end
                else
                    if optAx[p, kz] == a2 && gc[a] > gc[b]
                        opt[p] = kz; break
                    end
                end
            end
            opt[p] == 0 && (opt[p] = 1)
        end
        for e in 1:N
            pos[a1, e] = plo[a1, e] + gr[e]; pos[a2, e] = plo[a2, e] + gc[e]
        end
        return repair!()
    end
    function install!()
        for e in 1:N
            x[rv[e]] = Float64(pos[1, e]); x[cv[e]] = Float64(pos[2, e])
        end
        for p in 1:P, kz in 1:4
            x[zv[p, kz]] = (kz == opt[p]) ? 1.0 : 0.0
        end
        recompall!()
        ob = evalobj()
        return (isfinite(ob) && fullcheck()), ob
    end
    stage = 0; feas = false; objv = Inf
    for stg in 1:3
        okp = stg == 1 ? attempt_lr!() : attempt_grid!(stg == 3)
        if okp
            fz, ob = install!()
            if fz
                feas = true; objv = ob; stage = stg
                break
            end
        end
    end
    if !feas
        install!()
    end
    diag = Dict{String,Any}("stage" => stage, "feasible" => feas, "switches" => nswitch[1],
        "objective" => isfinite(objv) ? objv * objsgn : -1.0, "time" => time() - tstart)
    return Dict{String,Any}("method" => "agent_generated", "variables" => outvars(), "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = tstart + max(0.0, min(0.9 * budget, budget - 1.0))
    MD = lr.original.model
    vnames = String[string(s) for s in lr.original.variable_names]
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for kk in 1:nv
        vidx[vnames[kk]] = kk
    end
    discset = Set{String}(String[string(s) for s in lr.original.discrete_var_names])
    lb = fill(-Inf, nv); ub = fill(Inf, nv); isdisc = falses(nv)
    for kk in 1:nv
        isdisc[kk] = vnames[kk] in discset
    end
    vmap = Dict{VariableRef,Int}()
    for vr in all_variables(MD)
        kk = get(vidx, name(vr), 0)
        kk == 0 && continue
        vmap[vr] = kk
        if is_binary(vr)
            isdisc[kk] = true; lb[kk] = max(lb[kk], 0.0); ub[kk] = min(ub[kk], 1.0)
        end
        if is_integer(vr)
            isdisc[kk] = true
        end
        if has_lower_bound(vr)
            lb[kk] = max(lb[kk], Float64(lower_bound(vr)))
        end
        if has_upper_bound(vr)
            ub[kk] = min(ub[kk], Float64(upper_bound(vr)))
        end
        if is_fixed(vr)
            lb[kk] = Float64(fix_value(vr)); ub[kk] = lb[kk]
        end
    end
    objsgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
    objc = zeros(nv)
    objf = objective_function(MD)
    if objf isa GenericAffExpr
        for (vr, cf) in objf.terms
            kk = get(vmap, vr, 0)
            kk > 0 && (objc[kk] += objsgn * Float64(cf))
        end
    elseif objf isa VariableRef
        kobj = get(vmap, objf, 0)
        kobj > 0 && (objc[kobj] += objsgn)
    end
    ct = Vector{Vector{Int}}(); cc = Vector{Vector{Float64}}(); clo = Float64[]; chi = Float64[]; cnm = String[]
    for (F, S) in list_of_constraint_types(MD)
        F <: GenericAffExpr || continue
        for cref in all_constraints(MD, F, S)
            co = constraint_object(cref)
            fn = co.func; st = co.set
            lo = -Inf; hi = Inf
            if st isa MOI.GreaterThan
                lo = Float64(st.lower)
            elseif st isa MOI.LessThan
                hi = Float64(st.upper)
            elseif st isa MOI.EqualTo
                lo = Float64(st.value); hi = lo
            elseif st isa MOI.Interval
                lo = Float64(st.lower); hi = Float64(st.upper)
            else
                continue
            end
            lo -= Float64(fn.constant); hi -= Float64(fn.constant)
            ts = Int[]; cs = Float64[]
            for (vr, cf) in fn.terms
                kk = get(vmap, vr, 0)
                (kk == 0 || cf == 0) && continue
                push!(ts, kk); push!(cs, Float64(cf))
            end
            push!(ct, ts); push!(cc, cs); push!(clo, lo); push!(chi, hi); push!(cnm, name(cref))
        end
    end
    ncon = length(ct)
    ncont = zeros(Int, ncon)
    discInc = [Int[] for _ in 1:nv]
    singleOf = [Int[] for _ in 1:nv]
    contAff = [Int[] for _ in 1:nv]
    coupling = Int[]
    for ci in 1:ncon
        nc = 0; wl = 0
        for kk in ct[ci]
            if !isdisc[kk]
                nc += 1; wl = kk
            end
        end
        ncont[ci] = nc
        if nc == 0
            for kk in ct[ci]; push!(discInc[kk], ci); end
        elseif nc == 1
            push!(singleOf[wl], ci)
            for kk in ct[ci]; isdisc[kk] && push!(contAff[kk], wl); end
        else
            push!(coupling, ci)
        end
    end
    for kk in 1:nv
        unique!(contAff[kk]); unique!(discInc[kk])
    end
    contVars = Int[kk for kk in 1:nv if !isdisc[kk]]
    discVars = Int[kk for kk in 1:nv if isdisc[kk]]
    x = zeros(nv); val = zeros(nv); Lb = copy(lb); Ub = copy(ub)
    function recomp!(w::Int)
        lw = lb[w]; uw = ub[w]
        for ci in singleOf[w]
            ts = ct[ci]; cs = cc[ci]
            a = 0.0; rest = 0.0
            for q in eachindex(ts)
                kk = ts[q]
                if kk == w
                    a += cs[q]
                else
                    rest += cs[q] * x[kk]
                end
            end
            abs(a) < 1e-15 && continue
            lo = clo[ci]; hi = chi[ci]
            if a > 0
                isfinite(lo) && (lw = max(lw, (lo - rest) / a))
                isfinite(hi) && (uw = min(uw, (hi - rest) / a))
            else
                isfinite(lo) && (uw = min(uw, (lo - rest) / a))
                isfinite(hi) && (lw = max(lw, (hi - rest) / a))
            end
        end
        Lb[w] = lw; Ub[w] = uw
        return nothing
    end
    function recompall!()
        for w in contVars; recomp!(w); end
        return nothing
    end
    function evalobj()
        for w in contVars
            lw = Lb[w]; uw = Ub[w]
            lw > uw + 1e-7 && return Inf
            if objc[w] >= 0
                vv = isfinite(lw) ? lw : (isfinite(uw) ? min(uw, 0.0) : 0.0)
            else
                vv = isfinite(uw) ? uw : (isfinite(lw) ? max(lw, 0.0) : 0.0)
            end
            val[w] = vv
        end
        for ci in coupling
            ts = ct[ci]; cs = cc[ci]
            s = 0.0
            for q in eachindex(ts)
                kk = ts[q]
                s += cs[q] * (isdisc[kk] ? x[kk] : val[kk])
            end
            need = 0.0; dsg = 1.0
            if s < clo[ci] - 1e-9
                need = clo[ci] - s; dsg = 1.0
            elseif s > chi[ci] + 1e-9
                need = s - chi[ci]; dsg = -1.0
            else
                continue
            end
            guard = 0
            while need > 1e-9
                guard += 1
                guard > length(ts) + 2 && return Inf
                bq = 0; br = Inf
                for q in eachindex(ts)
                    kk = ts[q]
                    isdisc[kk] && continue
                    a = cs[q] * dsg
                    room = a > 0 ? Ub[kk] - val[kk] : val[kk] - Lb[kk]
                    room <= 1e-12 && continue
                    rr = (a > 0 ? objc[kk] : -objc[kk]) / abs(a)
                    if rr < br
                        br = rr; bq = q
                    end
                end
                bq == 0 && return Inf
                kk = ts[bq]; a = cs[bq] * dsg
                room = a > 0 ? Ub[kk] - val[kk] : val[kk] - Lb[kk]
                step = min(room, need / abs(a))
                val[kk] += a > 0 ? step : -step
                need -= step * abs(a)
            end
        end
        tot = 0.0
        for kk in discVars; tot += objc[kk] * x[kk]; end
        for w in contVars; tot += objc[w] * val[w]; end
        return tot
    end
    function consok(ci::Int)
        ts = ct[ci]; cs = cc[ci]
        s = 0.0
        for q in eachindex(ts)
            kk = ts[q]
            s += cs[q] * (isdisc[kk] ? x[kk] : val[kk])
        end
        tol = 1e-6 * max(1.0, abs(isfinite(clo[ci]) ? clo[ci] : chi[ci]))
        return s >= clo[ci] - tol && s <= chi[ci] + tol
    end
    function fullcheck()
        for kk in 1:nv
            vv = isdisc[kk] ? x[kk] : val[kk]
            isfinite(vv) || return false
            (vv < lb[kk] - 1e-6 || vv > ub[kk] + 1e-6) && return false
            (isdisc[kk] && abs(vv - round(vv)) > 1e-9) && return false
        end
        for ci in 1:ncon
            consok(ci) || return false
        end
        return true
    end
    function outvars()
        d = Dict{String,Float64}()
        for kk in 1:nv
            vv = isdisc[kk] ? round(x[kk]) : val[kk]
            isfinite(lb[kk]) && (vv = max(vv, lb[kk]))
            isfinite(ub[kk]) && (vv = min(vv, ub[kk]))
            d[vnames[kk]] = vv
        end
        return d
    end
    rowlist = Tuple{Int,Int}[]; collist = Tuple{Int,Int}[]; zlist = Tuple{Int,Int,Int}[]
    for kk in 1:nv
        sn = vnames[kk]
        mt = match(r"^row_(\d+)$", sn)
        if mt !== nothing
            push!(rowlist, (parse(Int, mt.captures[1]), kk)); continue
        end
        mt = match(r"^col_(\d+)$", sn)
        if mt !== nothing
            push!(collist, (parse(Int, mt.captures[1]), kk)); continue
        end
        mt = match(r"^z_(\d+)_(\d+)$", sn)
        if mt !== nothing
            push!(zlist, (parse(Int, mt.captures[1]), parse(Int, mt.captures[2]), kk))
        end
    end
    N = isempty(rowlist) ? 0 : maximum(tt[1] for tt in rowlist)
    P = isempty(zlist) ? 0 : maximum(tt[1] for tt in zlist)
    rv = zeros(Int, N); cv = zeros(Int, N); zv = zeros(Int, P, 4)
    zinfoP = zeros(Int, nv); zinfoK = zeros(Int, nv)
    for tt in rowlist; rv[tt[1]] = tt[2]; end
    for tt in collist; tt[1] <= N && (cv[tt[1]] = tt[2]); end
    for tt in zlist
        if 1 <= tt[2] <= 4
            zv[tt[1], tt[2]] = tt[3]; zinfoP[tt[3]] = tt[1]; zinfoK[tt[3]] = tt[2]
        end
    end
    entAx = zeros(Int, nv); entId = zeros(Int, nv)
    for e in 1:N
        entAx[rv[e]] = 1; entId[rv[e]] = e; entAx[cv[e]] = 2; entId[cv[e]] = e
    end
    plo = zeros(Int, 2, N); phi = zeros(Int, 2, N)
    for e in 1:N, ax in 1:2
        kk = ax == 1 ? rv[e] : cv[e]
        plo[ax, e] = isfinite(lb[kk]) ? ceil(Int, lb[kk] - 1e-9) : -1000000
        phi[ax, e] = isfinite(ub[kk]) ? floor(Int, ub[kk] + 1e-9) : 1000000
    end
    optA = zeros(Int, P, 4); optB = zeros(Int, P, 4); optAx = zeros(Int, P, 4); optG = zeros(Int, P, 4); optC = zeros(Int, P, 4)
    for ci in 1:ncon
        ncont[ci] == 0 || continue
        ts = ct[ci]; cs = cc[ci]
        length(ts) == 3 || continue
        zk = 0; pa = 0; pb = 0; ca = 0.0; cb = 0.0; cz = 0.0; bad = false
        for q in 1:3
            kk = ts[q]
            if zinfoP[kk] > 0
                if zk == 0
                    zk = kk; cz = cs[q]
                else
                    bad = true
                end
            elseif entAx[kk] > 0
                if pa == 0
                    pa = kk; ca = cs[q]
                elseif pb == 0
                    pb = kk; cb = cs[q]
                else
                    bad = true
                end
            else
                bad = true
            end
        end
        (bad || zk == 0 || pa == 0 || pb == 0) && continue
        entAx[pa] == entAx[pb] || continue
        lo = clo[ci]; hi = chi[ci]
        if isfinite(lo) && !isfinite(hi)
            lo = lo
        elseif isfinite(hi) && !isfinite(lo)
            lo = -hi; ca = -ca; cb = -cb; cz = -cz
        else
            continue
        end
        (abs(ca + cb) < 1e-9 && abs(ca) > 1e-9) || continue
        if ca < 0
            pa, pb = pb, pa
            ca, cb = cb, ca
        end
        p = zinfoP[zk]; kz = zinfoK[zk]
        optA[p, kz] = entId[pa]; optB[p, kz] = entId[pb]; optAx[p, kz] = entAx[pa]
        optG[p, kz] = ceil(Int, (lo - cz) / ca - 1e-7); optC[p, kz] = ci
    end
    pI = zeros(Int, P); pJ = zeros(Int, P)
    for p in 1:P
        for kz in 1:4
            optA[p, kz] == 0 && continue
            if kz == 1 || kz == 3
                pJ[p] = optA[p, kz]; pI[p] = optB[p, kz]
            else
                pI[p] = optA[p, kz]; pJ[p] = optB[p, kz]
            end
            break
        end
        for kz in 1:4
            optA[p, kz] != 0 && continue
            optAx[p, kz] = kz <= 2 ? 1 : 2
            if kz == 1 || kz == 3
                optA[p, kz] = pJ[p]; optB[p, kz] = pI[p]
            else
                optA[p, kz] = pI[p]; optB[p, kz] = pJ[p]
            end
            optG[p, kz] = 1
        end
    end
    geff = [max(optG[p, kz], 1) for p in 1:P, kz in 1:4]
    pairsOf = [Int[] for _ in 1:N]
    for p in 1:P
        push!(pairsOf[pI[p]], p); push!(pairsOf[pJ[p]], p)
    end
    edgePair = falses(P)
    for p in 1:P, kz in 1:4
        (zv[p, kz] > 0 && !isempty(contAff[zv[p, kz]])) && (edgePair[p] = true)
    end
    pos = zeros(Int, 2, N); opt = zeros(Int, P)
    function slack(p::Int, kz::Int)
        ax = optAx[p, kz]
        return pos[ax, optA[p, kz]] - pos[ax, optB[p, kz]] - geff[p, kz]
    end
    fsout = Dict{String,Float64}()
    for (kn, vv) in feasible_solution
        fsout[string(kn)] = Float64(vv)
    end
    function retfs(msg::String)
        return Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => Dict{String,Any}("note" => msg))
    end
    origobj = 0.0
    for kk in 1:nv
        fv = Float64(get(fsout, vnames[kk], 0.0))
        x[kk] = isdisc[kk] ? round(fv) : fv
        origobj += objc[kk] * fv
    end
    for e in 1:N
        pos[1, e] = round(Int, x[rv[e]]); pos[2, e] = round(Int, x[cv[e]])
    end
    for p in 1:P
        bk = 1; bvv = -1.0
        for kz in 1:4
            if x[zv[p, kz]] > bvv
                bvv = x[zv[p, kz]]; bk = kz
            end
        end
        opt[p] = bk
    end
    recompall!()
    cur0 = evalobj()
    if !isfinite(cur0) || !fullcheck()
        return retfs("start_not_reproducible")
    end
    RAD = 400; R2 = 15
    curR = [cur0]
    dl = [deadline]
    es1 = [0]; ax1 = [0]; vs1 = [0]
    es2 = [0, 0]; ax2 = [1, 2]; vs2 = [0, 0]
    es4 = [0, 0, 0, 0]; ax4 = [1, 2, 1, 2]; vs4 = [0, 0, 0, 0]
    chV = Int[]; chOld = Float64[]; chP = Int[]; chPold = Int[]; chE = Int[]; chAx = Int[]; chPos = Int[]
    function clearbuf!()
        empty!(chV); empty!(chOld); empty!(chP); empty!(chPold); empty!(chE); empty!(chAx); empty!(chPos)
        return nothing
    end
    function setvar!(k::Int, v::Float64)
        push!(chV, k); push!(chOld, x[k]); x[k] = v
        return nothing
    end
    function setopt!(p::Int, kz::Int)
        k0 = opt[p]
        push!(chP, p); push!(chPold, k0)
        k0 > 0 && setvar!(zv[p, k0], 0.0)
        setvar!(zv[p, kz], 1.0)
        opt[p] = kz
        return nothing
    end
    function refresh_from!(n0::Int)
        for t in (n0 + 1):length(chV)
            for w in contAff[chV[t]]
                recomp!(w)
            end
        end
        return nothing
    end
    function disc_ok_from(n0::Int)
        for t in (n0 + 1):length(chV)
            for ci in discInc[chV[t]]
                consok(ci) || return false
            end
        end
        return true
    end
    function undo!()
        for t in length(chV):-1:1
            x[chV[t]] = chOld[t]
        end
        for t in length(chP):-1:1
            opt[chP[t]] = chPold[t]
        end
        for t in length(chE):-1:1
            pos[chAx[t], chE[t]] = chPos[t]
        end
        for t in eachindex(chV)
            for w in contAff[chV[t]]
                recomp!(w)
            end
        end
        clearbuf!()
        return nothing
    end
    function try_move!(es::Vector{Int}, axs::Vector{Int}, vs::Vector{Int})
        clearbuf!()
        for t in eachindex(es)
            e = es[t]; ax = axs[t]; v = vs[t]
            (v < plo[ax, e] || v > phi[ax, e]) && return Inf
            push!(chE, e); push!(chAx, ax); push!(chPos, pos[ax, e]); pos[ax, e] = v
            setvar!(ax == 1 ? rv[e] : cv[e], Float64(v))
        end
        for t in eachindex(es)
            for p in pairsOf[es[t]]
                k0 = opt[p]
                (k0 > 0 && slack(p, k0) >= 0) && continue
                bk = 0; bs = typemin(Int)
                for kz in 1:4
                    s = slack(p, kz)
                    if s >= 0 && s > bs
                        bs = s; bk = kz
                    end
                end
                bk == 0 && return Inf
                setopt!(p, bk)
            end
        end
        refresh_from!(0)
        disc_ok_from(0) || return Inf
        ob = evalobj()
        isfinite(ob) || return Inf
        for t in eachindex(es)
            for p in pairsOf[es[t]]
                edgePair[p] || continue
                for kz in 1:4
                    kz == opt[p] && continue
                    slack(p, kz) >= 0 || continue
                    kold = opt[p]
                    n0 = length(chV)
                    setopt!(p, kz)
                    refresh_from!(n0)
                    ob2 = disc_ok_from(n0) ? evalobj() : Inf
                    if ob2 < ob - 1e-12
                        ob = ob2
                    else
                        n1 = length(chV)
                        setopt!(p, kold)
                        refresh_from!(n1)
                    end
                end
            end
        end
        return ob
    end
    function moveA!()
        gain = false
        for p in 1:P
            for kz in 1:4
                kz == opt[p] && continue
                slack(p, kz) >= 0 || continue
                kold = opt[p]
                sold = kold > 0 ? slack(p, kold) : typemin(Int)
                snew = slack(p, kz)
                clearbuf!()
                setopt!(p, kz)
                refresh_from!(0)
                ob = disc_ok_from(0) ? evalobj() : Inf
                if ob < curR[1] - 1e-9
                    curR[1] = ob; gain = true; clearbuf!()
                elseif isfinite(ob) && ob <= curR[1] + 1e-9 && snew > sold
                    curR[1] = ob; clearbuf!()
                else
                    undo!()
                end
            end
        end
        return gain
    end
    function sweep1D!()
        gain = false
        for e in 1:N, ax in 1:2
            time() > dl[1] && return gain
            v0 = pos[ax, e]
            lo_ = max(plo[ax, e], v0 - RAD); hi_ = min(phi[ax, e], v0 + RAD)
            bestv = v0; bo = curR[1]
            for v in lo_:hi_
                v == v0 && continue
                es1[1] = e; ax1[1] = ax; vs1[1] = v
                ob = try_move!(es1, ax1, vs1)
                undo!()
                if ob < bo - 1e-9
                    bo = ob; bestv = v
                end
            end
            if bestv != v0
                es1[1] = e; ax1[1] = ax; vs1[1] = bestv
                ob = try_move!(es1, ax1, vs1)
                if ob < curR[1] - 1e-9
                    curR[1] = ob; clearbuf!(); gain = true
                else
                    undo!()
                end
            end
        end
        return gain
    end
    function sweep2D!()
        gain = false
        for e in 1:N
            time() > dl[1] && return gain
            r0 = pos[1, e]; c0 = pos[2, e]
            rl = max(plo[1, e], r0 - R2); rh = min(phi[1, e], r0 + R2)
            cl = max(plo[2, e], c0 - R2); ch = min(phi[2, e], c0 + R2)
            br = r0; bc = c0; bo = curR[1]
            for rr in rl:rh, cq in cl:ch
                (rr == r0 || cq == c0) && continue
                es2[1] = e; es2[2] = e; vs2[1] = rr; vs2[2] = cq
                ob = try_move!(es2, ax2, vs2)
                undo!()
                if ob < bo - 1e-9
                    bo = ob; br = rr; bc = cq
                end
            end
            if br != r0 || bc != c0
                es2[1] = e; es2[2] = e; vs2[1] = br; vs2[2] = bc
                ob = try_move!(es2, ax2, vs2)
                if ob < curR[1] - 1e-9
                    curR[1] = ob; clearbuf!(); gain = true
                else
                    undo!()
                end
            end
        end
        return gain
    end
    function swaps!()
        gain = false
        for i in 1:N
            time() > dl[1] && return gain
            for j in (i + 1):N
                es4[1] = i; es4[2] = i; es4[3] = j; es4[4] = j
                vs4[1] = pos[1, j]; vs4[2] = pos[2, j]; vs4[3] = pos[1, i]; vs4[4] = pos[2, i]
                ob = try_move!(es4, ax4, vs4)
                if ob < curR[1] - 1e-9
                    curR[1] = ob; clearbuf!(); gain = true
                else
                    undo!()
                end
            end
        end
        return gain
    end
    nbr = [Int[] for _ in 1:N]
    for p in 1:P
        if edgePair[p]
            push!(nbr[pI[p]], pJ[p]); push!(nbr[pJ[p]], pI[p])
        end
    end
    esB = Int[]; axB = Int[]; vsB = Int[]
    function build_block!(bax::Int, thr::Int, upper::Bool, dd::Int)
        empty!(esB); empty!(axB); empty!(vsB)
        for e in 1:N
            if (upper && pos[bax, e] >= thr) || (!upper && pos[bax, e] <= thr)
                push!(esB, e); push!(axB, bax); push!(vsB, pos[bax, e] + dd)
            end
        end
        return length(esB)
    end
    function blockshift!(dmax::Int)
        gain = false
        for bax in 1:2
            tvals = sort(unique(Int[pos[bax, e] for e in 1:N]))
            for thr in tvals
                for upper in (true, false)
                    time() > dl[1] && return gain
                    bo = curR[1]; bd = 0
                    for dd in -dmax:dmax
                        dd == 0 && continue
                        nb = build_block!(bax, thr, upper, dd)
                        nb == 0 && continue
                        ob = try_move!(esB, axB, vsB)
                        undo!()
                        if ob < bo - 1e-9
                            bo = ob; bd = dd
                        end
                    end
                    if bd != 0
                        nb = build_block!(bax, thr, upper, bd)
                        if nb > 0
                            ob = try_move!(esB, axB, vsB)
                            if ob < curR[1] - 1e-9
                                curR[1] = ob; clearbuf!(); gain = true
                            else
                                undo!()
                            end
                        end
                    end
                end
            end
        end
        return gain
    end
    function local_search!(heavy::Bool)
        while time() < dl[1]
            g1 = moveA!()
            g2 = sweep1D!()
            (g1 || g2) && continue
            g4 = swaps!()
            g4 && continue
            g5 = blockshift!(heavy ? 12 : 5)
            g5 && continue
            heavy || break
            g3 = sweep2D!()
            g3 || break
        end
        return nothing
    end
    rng = UInt64[0x9E3779B97F4A7C15]
    function rnd(n::Int)
        rng[1] = rng[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rng[1] >> 33) % UInt64(max(n, 1))) + 1
    end
    function ils!(tend::Float64)
        dl[1] = tend
        local_search!(true)
        bx = copy(x); bp = copy(pos); bop = copy(opt); bobj = curR[1]
        stl = 0; nit = 0
        while time() < tend && N > 0
            nit += 1
            npert = 1 + rnd(2)
            for _ in 1:npert
                for _ in 1:30
                    typ = rnd(4)
                    obp = Inf
                    if typ == 1
                        pe_ = rnd(N); pa_ = rnd(2)
                        pv_ = pos[pa_, pe_]
                        if rnd(2) == 1
                            pv_ = pos[pa_, pe_] + (rnd(2) == 1 ? 1 : -1) * rnd(8)
                        else
                            lo2 = max(plo[pa_, pe_], pos[pa_, pe_] - RAD); hi2 = min(phi[pa_, pe_], pos[pa_, pe_] + RAD)
                            pv_ = lo2 + rnd(hi2 - lo2 + 1) - 1
                        end
                        es1[1] = pe_; ax1[1] = pa_; vs1[1] = pv_
                        obp = try_move!(es1, ax1, vs1)
                    elseif typ == 2
                        pe_ = rnd(N)
                        isempty(nbr[pe_]) && continue
                        fn_ = nbr[pe_][rnd(length(nbr[pe_]))]
                        pa_ = rnd(2); oa_ = 3 - pa_
                        gg = 1
                        for p in pairsOf[pe_]
                            (pI[p] == fn_ || pJ[p] == fn_) || continue
                            for kz in 1:4
                                optAx[p, kz] == pa_ && (gg = max(gg, geff[p, kz]))
                            end
                        end
                        sg = rnd(2) == 1 ? 1 : -1
                        es2[1] = pe_; es2[2] = pe_
                        vs2[pa_] = pos[pa_, fn_] + sg * gg; vs2[oa_] = pos[oa_, fn_]
                        obp = try_move!(es2, ax2, vs2)
                    elseif typ == 3
                        ii = rnd(N); jj = rnd(N)
                        ii == jj && continue
                        es4[1] = ii; es4[2] = ii; es4[3] = jj; es4[4] = jj
                        vs4[1] = pos[1, jj]; vs4[2] = pos[2, jj]; vs4[3] = pos[1, ii]; vs4[4] = pos[2, ii]
                        obp = try_move!(es4, ax4, vs4)
                    else
                        bx_ = rnd(2); th_ = pos[bx_, rnd(N)]; up_ = rnd(2) == 1
                        dd_ = (rnd(2) == 1 ? 1 : -1) * rnd(6)
                        build_block!(bx_, th_, up_, dd_) == 0 && continue
                        obp = try_move!(esB, axB, vsB)
                    end
                    if isfinite(obp)
                        curR[1] = obp; clearbuf!()
                        break
                    else
                        undo!()
                    end
                end
            end
            local_search!(false)
            if curR[1] < bobj - 1e-9
                copyto!(bx, x); copyto!(bp, pos); copyto!(bop, opt); bobj = curR[1]; stl = 0
            else
                stl += 1
                if curR[1] > bobj + 0.015 * abs(bobj) + 1e-9 || stl % 25 == 0
                    copyto!(x, bx); copyto!(pos, bp); copyto!(opt, bop); recompall!(); curR[1] = bobj
                end
            end
        end
        copyto!(x, bx); copyto!(pos, bp); copyto!(opt, bop); recompall!(); curR[1] = bobj
        return nit
    end
    pairIdx = zeros(Int, N, N)
    for p in 1:P
        if pI[p] > 0 && pJ[p] > 0
            pairIdx[pI[p], pJ[p]] = p; pairIdx[pJ[p], pI[p]] = p
        end
    end
    varGrp = zeros(Int, nv)
    grpVars = [Int[] for _ in 1:P]; anchVars = [Int[] for _ in 1:N]
    for w in contVars
        pz = 0; e1 = 0; e2 = 0; multi = false
        for ci in singleOf[w]
            for kk in ct[ci]
                if zinfoP[kk] > 0
                    pz = zinfoP[kk]
                elseif entAx[kk] > 0
                    en = entId[kk]
                    if e1 == 0 || e1 == en
                        e1 = en
                    elseif e2 == 0 || e2 == en
                        e2 = en
                    else
                        multi = true
                    end
                end
            end
        end
        multi && continue
        if pz == 0 && e1 > 0 && e2 > 0
            pz = pairIdx[e1, e2]
        end
        if pz > 0
            push!(grpVars[pz], w); varGrp[w] = pz
        elseif e1 > 0 && e2 == 0
            push!(anchVars[e1], w)
        end
    end
    grpCoup = [Int[] for _ in 1:P]
    for ci in coupling
        g = -1; okc = true
        for kk in ct[ci]
            if isdisc[kk]
                okc = false; break
            end
            gk = varGrp[kk]
            if gk == 0 || (g != -1 && gk != g)
                okc = false; break
            end
            g = gk
        end
        (okc && g > 0) && push!(grpCoup[g], ci)
    end
    isEdge = [!isempty(grpVars[p]) for p in 1:P]
    nbrE = [Int[] for _ in 1:N]
    for p in 1:P
        if isEdge[p] && pI[p] > 0 && pJ[p] > 0
            push!(nbrE[pI[p]], pJ[p]); push!(nbrE[pJ[p]], pI[p])
        end
    end
    spos = zeros(Int, 2, N)
    gval = zeros(nv); Lb2 = zeros(nv); Ub2 = zeros(nv)
    function wbounds(w::Int, p::Int, kz::Int)
        lw = lb[w]; uw = ub[w]
        for ci in singleOf[w]
            ts = ct[ci]; cs = cc[ci]
            a = 0.0; rest = 0.0
            for q in eachindex(ts)
                kk = ts[q]
                if kk == w
                    a += cs[q]
                elseif entAx[kk] > 0
                    rest += cs[q] * spos[entAx[kk], entId[kk]]
                elseif zinfoP[kk] > 0
                    (zinfoP[kk] == p && zinfoK[kk] == kz) && (rest += cs[q])
                else
                    rest += cs[q] * x[kk]
                end
            end
            abs(a) < 1e-15 && continue
            lo = clo[ci]; hi = chi[ci]
            if a > 0
                isfinite(lo) && (lw = max(lw, (lo - rest) / a))
                isfinite(hi) && (uw = min(uw, (hi - rest) / a))
            else
                isfinite(lo) && (uw = min(uw, (lo - rest) / a))
                isfinite(hi) && (lw = max(lw, (hi - rest) / a))
            end
        end
        return lw, uw
    end
    function grpcost(p::Int, kz::Int)
        vs = grpVars[p]
        for w in vs
            l, u = wbounds(w, p, kz)
            l > u + 1e-7 && return Inf
            Lb2[w] = l; Ub2[w] = u
            if objc[w] >= 0
                gval[w] = isfinite(l) ? l : (isfinite(u) ? min(u, 0.0) : 0.0)
            else
                gval[w] = isfinite(u) ? u : (isfinite(l) ? max(l, 0.0) : 0.0)
            end
        end
        for ci in grpCoup[p]
            ts = ct[ci]; cs = cc[ci]
            s = 0.0
            for q in eachindex(ts)
                s += cs[q] * gval[ts[q]]
            end
            need = 0.0; dsg = 1.0
            if s < clo[ci] - 1e-9
                need = clo[ci] - s; dsg = 1.0
            elseif s > chi[ci] + 1e-9
                need = s - chi[ci]; dsg = -1.0
            else
                continue
            end
            guard = 0
            while need > 1e-9
                guard += 1
                guard > length(ts) + 2 && return Inf
                bq = 0; br = Inf
                for q in eachindex(ts)
                    kk = ts[q]
                    a = cs[q] * dsg
                    room = a > 0 ? Ub2[kk] - gval[kk] : gval[kk] - Lb2[kk]
                    room <= 1e-12 && continue
                    rr = (a > 0 ? objc[kk] : -objc[kk]) / abs(a)
                    if rr < br
                        br = rr; bq = q
                    end
                end
                bq == 0 && return Inf
                kk = ts[bq]; a = cs[bq] * dsg
                room = a > 0 ? Ub2[kk] - gval[kk] : gval[kk] - Lb2[kk]
                step = min(room, need / abs(a))
                gval[kk] += a > 0 ? step : -step
                need -= step * abs(a)
            end
        end
        tot = 0.0
        for w in vs
            tot += objc[w] * gval[w]
        end
        return tot
    end
    function sslack(p::Int, kz::Int)
        ax = optAx[p, kz]
        return spos[ax, optA[p, kz]] - spos[ax, optB[p, kz]] - geff[p, kz]
    end
    function anchcost(i::Int)
        s = 0.0
        for w in anchVars[i]
            l, u = wbounds(w, 0, 0)
            l > u + 1e-7 && return Inf
            vv = objc[w] >= 0 ? (isfinite(l) ? l : 0.0) : (isfinite(u) ? u : 0.0)
            s += objc[w] * vv
        end
        return s
    end
    function edgecost(p::Int)
        bc = Inf
        for kz in 1:4
            sslack(p, kz) >= 0 || continue
            g = grpcost(p, kz)
            g < bc && (bc = g)
        end
        return bc
    end
    function sepok(i::Int, f::Int)
        p = pairIdx[i, f]
        p == 0 && return true
        for kz in 1:4
            sslack(p, kz) >= 0 && return true
        end
        return false
    end
    function axrange(ax::Int, e::Int)
        lo_ = plo[ax, e]; hi_ = phi[ax, e]
        if hi_ - lo_ > 160
            mid = div(lo_ + hi_, 2); lo_ = mid - 80; hi_ = mid + 80
        end
        return lo_, hi_
    end
    function run_beam(root::Int, W::Int, C::Int, tlim::Float64)
        placedM = falses(N)
        ordr = Int[root]; placedM[root] = true
        while length(ordr) < N
            bst = 0; bsc = (-1, -1, 0)
            for e in 1:N
                placedM[e] && continue
                np_ = 0
                for f in nbrE[e]
                    placedM[f] && (np_ += 1)
                end
                sc_ = (np_, length(nbrE[e]), -e)
                if bst == 0 || sc_ > bsc
                    bst = e; bsc = sc_
                end
            end
            push!(ordr, bst); placedM[bst] = true
        end
        states = Matrix{Int}[zeros(Int, 2, N)]
        scost = Float64[0.0]
        inSet = falses(N)
        rowsC = Int[]; colsC = Int[]
        topc = zeros(C); topr = zeros(Int, C); topk = zeros(Int, C)
        for t in 1:N
            i = ordr[t]
            plist = ordr[1:(t - 1)]
            nbp = Int[f for f in nbrE[i] if inSet[f]]
            Dm = 3
            for p in pairsOf[i], kz in 1:4
                Dm = max(Dm, geff[p, kz] + 3)
            end
            bcC = Float64[]; bcP = Int[]; bcR = Int[]; bcK = Int[]
            for si in eachindex(states)
                time() > tlim && return nothing
                copyto!(spos, states[si])
                empty!(rowsC); empty!(colsC)
                if isempty(nbp)
                    l1, h1 = axrange(1, i); l2, h2 = axrange(2, i)
                    append!(rowsC, l1:h1); append!(colsC, l2:h2)
                else
                    for f in nbp
                        for dd in -Dm:Dm
                            rr = spos[1, f] + dd
                            (rr >= plo[1, i] && rr <= phi[1, i]) && push!(rowsC, rr)
                            cq = spos[2, f] + dd
                            (cq >= plo[2, i] && cq <= phi[2, i]) && push!(colsC, cq)
                        end
                    end
                    sort!(rowsC); unique!(rowsC); sort!(colsC); unique!(colsC)
                end
                fill!(topc, Inf); fill!(topr, 0); fill!(topk, 0)
                base = scost[si]
                for rr in rowsC, cq in colsC
                    spos[1, i] = rr; spos[2, i] = cq
                    okp = true
                    for f in plist
                        if !sepok(i, f)
                            okp = false; break
                        end
                    end
                    okp || continue
                    cst = base + anchcost(i)
                    cst >= topc[C] && continue
                    for f in nbp
                        cst += edgecost(pairIdx[i, f])
                        cst >= topc[C] && break
                    end
                    cst >= topc[C] && continue
                    q = C
                    while q > 1 && topc[q - 1] > cst
                        topc[q] = topc[q - 1]; topr[q] = topr[q - 1]; topk[q] = topk[q - 1]
                        q -= 1
                    end
                    topc[q] = cst; topr[q] = rr; topk[q] = cq
                end
                for q in 1:C
                    isfinite(topc[q]) || break
                    push!(bcC, topc[q]); push!(bcP, si); push!(bcR, topr[q]); push!(bcK, topk[q])
                end
            end
            isempty(bcC) && return nothing
            ordh = sort(collect(1:length(bcC)), by = h -> (bcC[h], bcP[h], bcR[h], bcK[h]))
            nk = min(W, length(ordh))
            nst = Vector{Matrix{Int}}(undef, nk); ncs = zeros(nk)
            for q in 1:nk
                h = ordh[q]
                m = copy(states[bcP[h]]); m[1, i] = bcR[h]; m[2, i] = bcK[h]
                nst[q] = m; ncs[q] = bcC[h]
            end
            states = nst; scost = ncs
            inSet[i] = true
        end
        return states, scost
    end
    function install_pos!(Pm::Matrix{Int})
        copyto!(pos, Pm); copyto!(spos, Pm)
        for e in 1:N
            x[rv[e]] = Float64(pos[1, e]); x[cv[e]] = Float64(pos[2, e])
        end
        for p in 1:P
            bk = 0
            if isEdge[p]
                bc = Inf
                for kz in 1:4
                    sslack(p, kz) >= 0 || continue
                    g = grpcost(p, kz)
                    if g < bc
                        bc = g; bk = kz
                    end
                end
            end
            if bk == 0
                bs = typemin(Int)
                for kz in 1:4
                    s = sslack(p, kz)
                    if s >= 0 && s > bs
                        bs = s; bk = kz
                    end
                end
            end
            bk == 0 && return Inf
            opt[p] = bk
            for kz in 1:4
                x[zv[p, kz]] = kz == bk ? 1.0 : 0.0
            end
        end
        recompall!()
        ob = evalobj()
        (isfinite(ob) && fullcheck()) || return Inf
        curR[1] = ob
        return ob
    end
    stX = Vector{Vector{Float64}}(); stPos = Vector{Matrix{Int}}(); stOpt = Vector{Vector{Int}}(); stObj = Float64[]
    function save_start!()
        push!(stX, copy(x)); push!(stPos, copy(pos)); push!(stOpt, copy(opt)); push!(stObj, curR[1])
        return nothing
    end
    function load_start!(sx::Int)
        copyto!(x, stX[sx]); copyto!(pos, stPos[sx]); copyto!(opt, stOpt[sx]); recompall!(); curR[1] = evalobj()
        return nothing
    end
    T0 = time(); AV = max(0.0, deadline - T0)
    dl[1] = T0 + 0.12 * AV
    local_search!(true)
    save_start!()
    beamP = Matrix{Int}[]; beamC = Float64[]
    beamEnd = T0 + 0.35 * AV
    nBeamRoots = 0
    if N >= 2 && P > 0
        rootOrd = sort(collect(1:N), by = e -> (-length(nbrE[e]), e))
        for rt in rootOrd
            time() > beamEnd && break
            Bres = run_beam(rt, 48, 4, beamEnd)
            Bres === nothing && continue
            nBeamRoots += 1
            Bst = Bres[1]; Bco = Bres[2]
            for q in 1:min(3, length(Bst))
                push!(beamP, Bst[q]); push!(beamC, Bco[q])
            end
        end
    end
    polEnd = T0 + 0.5 * AV
    nPol = 0
    bordB = sort(collect(1:length(beamC)), by = h -> (beamC[h], h))
    for qb in bordB
        time() > polEnd && break
        obq = install_pos!(beamP[qb])
        isfinite(obq) || continue
        dl[1] = min(polEnd, time() + 0.06 * AV)
        local_search!(true)
        nPol += 1
        save_start!()
    end
    ordS = sort(collect(1:length(stObj)), by = h -> (stObj[h], h))
    selS = Int[]
    for sx in ordS
        isdup = false
        for s2 in selS
            abs(stObj[s2] - stObj[sx]) < 1e-6 && (isdup = true)
        end
        isdup || push!(selS, sx)
        length(selS) >= 3 && break
    end
    nsel = length(selS)
    frS = nsel == 1 ? [1.0] : (nsel == 2 ? [0.6, 0.4] : [0.5, 0.25, 0.25])
    gX = copy(x); gPos = copy(pos); gOpt = copy(opt); gObj = Inf
    Rem = max(0.0, deadline - time())
    tcur = time()
    for qi in 1:nsel
        load_start!(selS[qi])
        if isfinite(curR[1]) && curR[1] < gObj - 1e-9
            copyto!(gX, x); copyto!(gPos, pos); copyto!(gOpt, opt); gObj = curR[1]
        end
        tcur += frS[qi] * Rem
        tendq = qi == nsel ? deadline : min(deadline, tcur)
        ils!(tendq)
        if curR[1] < gObj - 1e-9
            copyto!(gX, x); copyto!(gPos, pos); copyto!(gOpt, opt); gObj = curR[1]
        end
    end
    copyto!(x, gX); copyto!(pos, gPos); copyto!(opt, gOpt)
    recompall!()
    finO = evalobj()
    if isfinite(finO) && finO < origobj - 1e-7 && fullcheck()
        diag = Dict{String,Any}("start_obj" => origobj * objsgn, "final_obj" => finO * objsgn, "beam_roots" => nBeamRoots, "beam_polished" => nPol, "n_starts" => nsel, "time" => time() - tstart)
        return Dict{String,Any}("method" => "agent_generated", "variables" => outvars(), "diagnostics" => diag)
    end
    return retfs("no_improvement")
end