function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    tonum(v) = v isa Number ? Float64(v) : 0.0
    lastvars = get(raw_data, "variables", nothing)
    fixsrc = lastvars
    model = lr.original.model
    vnames = String[string(nm0) for nm0 in lr.original.variable_names]
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for i in 1:nv
        vidx[vnames[i]] = i
    end
    isint = falses(nv)
    lb = fill(-Inf, nv)
    ub = fill(Inf, nv)
    for v in all_variables(model)
        i = get(vidx, name(v), 0)
        i == 0 && continue
        b = is_binary(v)
        isint[i] = b || is_integer(v)
        if has_lower_bound(v)
            lb[i] = Float64(lower_bound(v))
        end
        if has_upper_bound(v)
            ub[i] = Float64(upper_bound(v))
        end
        if b
            lb[i] = max(lb[i], 0.0)
            ub[i] = min(ub[i], 1.0)
        end
    end
    isflip = Bool[isint[i] && lb[i] == 0.0 && ub[i] == 1.0 for i in 1:nv]
    cost = zeros(nv)
    objf = objective_function(model)
    if objf isa GenericAffExpr
        for (v, cf0) in objf.terms
            iv = get(vidx, name(v), 0)
            if iv > 0
                cost[iv] += Float64(cf0)
            end
        end
    elseif objf isa VariableRef
        jv = get(vidx, name(objf), 0)
        if jv > 0
            cost[jv] += 1.0
        end
    end
    ismin = lr.original.objective_sense != :Max
    mcost = ismin ? copy(cost) : -cost
    rlo = Float64[]
    rhi = Float64[]
    rv = Vector{Vector{Int}}()
    rc = Vector{Vector{Float64}}()
    rowof = Dict{String,Int}()
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            fn = co.func
            set0 = co.set
            lo0 = -Inf
            hi0 = Inf
            if hasproperty(set0, :value)
                lo0 = Float64(set0.value)
                hi0 = lo0
            else
                if hasproperty(set0, :lower)
                    lo0 = Float64(set0.lower)
                end
                if hasproperty(set0, :upper)
                    hi0 = Float64(set0.upper)
                end
            end
            (isinf(lo0) && isinf(hi0)) && continue
            k0 = Float64(fn.constant)
            vs = Int[]
            cs = Float64[]
            for (v, a0) in fn.terms
                jj = get(vidx, name(v), 0)
                (jj == 0 || a0 == 0) && continue
                push!(vs, jj)
                push!(cs, Float64(a0))
            end
            push!(rlo, lo0 - k0)
            push!(rhi, hi0 - k0)
            push!(rv, vs)
            push!(rc, cs)
            rowof[name(cref)] = length(rlo)
        end
    end
    nr = length(rlo)
    parent = collect(1:nv)
    function findr(a)
        while parent[a] != a
            parent[a] = parent[parent[a]]
            a = parent[a]
        end
        return a
    end
    for r in 1:nr
        if length(rv[r]) == 2 && rlo[r] == rhi[r] && abs(rlo[r]) < 1e-12
            i1 = rv[r][1]
            i2 = rv[r][2]
            if isflip[i1] && isflip[i2] && abs(rc[r][1] + rc[r][2]) < 1e-12
                ra = findr(i1)
                rb = findr(i2)
                if ra != rb
                    parent[ra] = rb
                end
            end
        end
    end
    compof = zeros(Int, nv)
    members = Vector{Vector{Int}}()
    rootc = Dict{Int,Int}()
    for i in 1:nv
        isflip[i] || continue
        rt = findr(i)
        cid = get(rootc, rt, 0)
        if cid == 0
            push!(members, Int[])
            cid = length(members)
            rootc[rt] = cid
        end
        compof[i] = cid
        push!(members[cid], i)
    end
    nc = length(members)
    fixval = zeros(nv)
    for i in 1:nv
        isflip[i] && continue
        val = 0.0
        if fixsrc isa AbstractDict
            val = tonum(get(fixsrc, vnames[i], 0.0))
        end
        if isint[i]
            val = round(val)
        end
        fixval[i] = clamp(val, lb[i], ub[i])
    end
    crow = [Int[] for _ in 1:nc]
    ccf = [Float64[] for _ in 1:nc]
    rcomp = [Int[] for _ in 1:nr]
    rccf = [Float64[] for _ in 1:nr]
    blo = copy(rlo)
    bhi = copy(rhi)
    mark = zeros(Int, nc)
    acc = zeros(nc)
    touched = Int[]
    for r in 1:nr
        empty!(touched)
        vs = rv[r]
        cs = rc[r]
        for q in eachindex(vs)
            j = vs[q]
            a0 = cs[q]
            cc = compof[j]
            if cc == 0
                blo[r] -= a0 * fixval[j]
                bhi[r] -= a0 * fixval[j]
            else
                if mark[cc] != r
                    mark[cc] = r
                    acc[cc] = 0.0
                    push!(touched, cc)
                end
                acc[cc] += a0
            end
        end
        for cc in touched
            if abs(acc[cc]) > 1e-12
                push!(rcomp[r], cc)
                push!(rccf[r], acc[cc])
                push!(crow[cc], r)
                push!(ccf[cc], acc[cc])
            end
        end
    end
    rcv = copy(mcost)
    duals = get(raw_data, "dual_variables", nothing)
    rdat = lr.relaxed_data
    if duals isa AbstractVector
        for q in 1:min(length(rdat), length(duals))
            lam = tonum(duals[q])
            (lam == 0.0 || !isfinite(lam)) && continue
            rec = rdat[q]
            rr = get(rowof, string(rec.name), 0)
            rr == 0 && continue
            sg = rec.sense
            coef = sg == :geq ? -abs(lam) : (sg == :leq ? abs(lam) : lam)
            vs = rv[rr]
            cs = rc[rr]
            for p in eachindex(vs)
                rcv[vs[p]] += coef * cs[p]
            end
        end
    end
    ccost = zeros(nc)
    crc = zeros(nc)
    for cc in 1:nc
        for j in members[cc]
            ccost[cc] += mcost[j]
            crc[cc] += rcv[j]
        end
    end
    nzc = Float64[abs(z) for z in ccost if abs(z) > 1e-12]
    cscale = isempty(nzc) ? 1.0 : sum(nzc) / length(nzc)
    nzr = Float64[abs(z) for z in crc if abs(z) > 1e-12]
    rscale = isempty(nzr) ? 1.0 : sum(nzr) / length(nzr)
    cn = ccost ./ cscale
    rcn = Float64[clamp(z / rscale, -5.0, 5.0) for z in crc]
    x = fill(false, nc)
    act = zeros(nr)
    w = ones(nr)
    vlist = Int[]
    vpos = zeros(Int, nr)
    tabu = zeros(Int, nc)
    stamp = zeros(Int, nc)
    st = [0, 0]
    objv = [0.0]
    wobj = [0.0]
    beta = [0.0]
    objinc = [0.3]
    rng = UInt64[0x9E3779B97F4A7C15]
    cands = Int[]
    function rnd(n)
        sx = rng[1]
        sx = xor(sx, sx << 13)
        sx = xor(sx, sx >> 7)
        sx = xor(sx, sx << 17)
        rng[1] = sx
        return Int(sx % UInt64(n)) + 1
    end
    function viol(r, a)
        if a < blo[r] - 1e-9
            return blo[r] - a
        elseif a > bhi[r] + 1e-9
            return a - bhi[r]
        end
        return 0.0
    end
    function setv!(r)
        bad = viol(r, act[r]) > 0.0
        if bad && vpos[r] == 0
            push!(vlist, r)
            vpos[r] = length(vlist)
        elseif !bad && vpos[r] != 0
            p = vpos[r]
            lst = vlist[end]
            vlist[p] = lst
            vpos[lst] = p
            pop!(vlist)
            vpos[r] = 0
        end
        return nothing
    end
    function load!(xs)
        for c in 1:nc
            x[c] = xs[c]
        end
        fill!(act, 0.0)
        objv[1] = 0.0
        for c in 1:nc
            if x[c]
                objv[1] += ccost[c]
                cr = crow[c]
                cf = ccf[c]
                for k in eachindex(cr)
                    act[cr[k]] += cf[k]
                end
            end
        end
        for r in vlist
            vpos[r] = 0
        end
        empty!(vlist)
        for r in 1:nr
            if !isempty(rcomp[r])
                setv!(r)
            end
        end
        fill!(tabu, 0)
        return nothing
    end
    function flip!(c)
        dlt = x[c] ? -1.0 : 1.0
        x[c] = !x[c]
        objv[1] += dlt * ccost[c]
        cr = crow[c]
        cf = ccf[c]
        for k in eachindex(cr)
            r = cr[k]
            act[r] += dlt * cf[k]
            setv!(r)
        end
        return nothing
    end
    function score(c)
        dlt = x[c] ? -1.0 : 1.0
        s = 0.0
        cr = crow[c]
        cf = ccf[c]
        for k in eachindex(cr)
            r = cr[k]
            a = act[r]
            s += w[r] * (viol(r, a) - viol(r, a + dlt * cf[k]))
        end
        s -= dlt * (wobj[1] * cn[c] + beta[1] * rcn[c])
        return s
    end
    function feasflip(c)
        dlt = x[c] ? -1.0 : 1.0
        cr = crow[c]
        cf = ccf[c]
        for k in eachindex(cr)
            r = cr[k]
            viol(r, act[r] + dlt * cf[k]) > 0.0 && return false
        end
        return true
    end
    function pick_from_row(r, lstc)
        rcs = rcomp[r]
        rcf = rccf[r]
        m = length(rcs)
        m == 0 && return nothing
        low = act[r] < blo[r]
        kstart = rnd(m)
        cnt = 0
        for t in 0:(m - 1)
            kk = kstart + t
            if kk > m
                kk -= m
            end
            c = rcs[kk]
            dd = x[c] ? -rcf[kk] : rcf[kk]
            if (low && dd > 0.0) || (!low && dd < 0.0)
                if stamp[c] != st[2]
                    stamp[c] = st[2]
                    push!(lstc, c)
                    cnt += 1
                    cnt >= 40 && return nothing
                end
            end
        end
        return nothing
    end
    function step!(objmode)
        st[1] += 1
        st[2] += 1
        it = st[1]
        empty!(cands)
        nvl = length(vlist)
        if nvl > 0
            for t in 1:min(3, nvl)
                pick_from_row(vlist[rnd(nvl)], cands)
            end
        end
        if objmode && nc > 0
            for t in 1:(nvl > 0 ? 8 : 64)
                c = rnd(nc)
                dlt = x[c] ? -1.0 : 1.0
                if dlt * ccost[c] < 0.0 && stamp[c] != st[2]
                    stamp[c] = st[2]
                    push!(cands, c)
                end
            end
        end
        best = 0
        bs = 1e-9
        for c in cands
            tabu[c] > it && continue
            s = score(c)
            if s > bs
                bs = s
                best = c
            end
        end
        if best > 0
            flip!(best)
            tabu[best] = it + 3 + rnd(8)
            return true
        end
        if nvl > 0
            for r in vlist
                w[r] += 1.0
            end
            r0 = vlist[rnd(nvl)]
            st[2] += 1
            empty!(cands)
            pick_from_row(r0, cands)
            best = 0
            bs = -Inf
            bt = 0
            bts = -Inf
            for c in cands
                s = score(c)
                if tabu[c] > it
                    if s > bts
                        bts = s
                        bt = c
                    end
                elseif s > bs
                    bs = s
                    best = c
                end
            end
            if best == 0
                best = bt
            end
            if best > 0
                flip!(best)
                tabu[best] = it + 3 + rnd(8)
            end
        else
            wobj[1] += objinc[1]
        end
        return false
    end
    function descent!(dl)
        changed = true
        while changed
            changed = false
            time() > dl && return nothing
            for c in 1:nc
                dlt = x[c] ? -1.0 : 1.0
                if dlt * ccost[c] < -1e-12 && feasflip(c)
                    flip!(c)
                    changed = true
                end
            end
        end
        return nothing
    end
    function from_dict(dd)
        xs = fill(false, nc)
        for c in 1:nc
            mem = members[c]
            ssum = 0.0
            for j in mem
                ssum += tonum(get(dd, vnames[j], 0.0))
            end
            mm = ssum / length(mem)
            xs[c] = mm > 0.5 + 1e-6 ? true : (mm < 0.5 - 1e-6 ? false : crc[c] < 0.0)
        end
        return xs
    end
    function vals_of(xc)
        vals = zeros(nv)
        for j in 1:nv
            cc = compof[j]
            vals[j] = cc == 0 ? fixval[j] : (xc[cc] ? 1.0 : 0.0)
        end
        return vals
    end
    function feas_vals(vals)
        for r in 1:nr
            vs = rv[r]
            cs = rc[r]
            a = 0.0
            for q in eachindex(vs)
                a += cs[q] * vals[vs[q]]
            end
            (a < rlo[r] - 1e-6 || a > rhi[r] + 1e-6) && return false
        end
        for j in 1:nv
            (vals[j] < lb[j] - 1e-9 || vals[j] > ub[j] + 1e-9) && return false
        end
        return true
    end
    fbx = fill(false, nc)
    fbn = [typemax(Int)]
    function run_feas!(dl, stall)
        bestcnt = length(vlist)
        since = 0
        if bestcnt < fbn[1]
            fbn[1] = bestcnt
            copyto!(fbx, x)
        end
        while !isempty(vlist)
            if st[1] % 16 == 0 && time() > dl
                return false
            end
            step!(false)
            nn = length(vlist)
            if nn < bestcnt
                bestcnt = nn
                since = 0
                if nn < fbn[1]
                    fbn[1] = nn
                    copyto!(fbx, x)
                end
            else
                since += 1
                since > stall && return false
            end
        end
        return true
    end
    srcs = Any[]
    slabs = String[]
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        av = get(ap, "variables", nothing)
        if av isa AbstractDict && !isempty(av)
            push!(srcs, av)
            push!(slabs, "aggregate")
        end
    end
    if lastvars isa AbstractDict
        push!(srcs, lastvars)
        push!(slabs, "last_subproblem")
    end
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector
        nits = length(its)
        lastk = lastvars isa AbstractDict ? nits - 1 : nits
        for q in lastk:-1:1
            itq = its[q]
            itq isa AbstractDict || continue
            ivq = get(itq, "variables", nothing)
            ivq isa AbstractDict || continue
            push!(srcs, ivq)
            push!(slabs, "iterate_" * string(get(itq, "iteration", q)))
        end
    end
    push!(srcs, nothing)
    push!(slabs, "reduced_cost")
    beta[1] = 0.03
    wobj[1] = 0.0
    found = false
    used = "none"
    outx = fill(false, nc)
    rec_dl = t0 + 0.6 * budget
    stall = 40000 + 20 * nc
    nstarts = 0
    for q in eachindex(srcs)
        tq = time()
        tq > rec_dl && break
        src = srcs[q]
        xs = src isa AbstractDict ? from_dict(src) : Bool[crc[c2] < 0.0 for c2 in 1:nc]
        load!(xs)
        fill!(w, 1.0)
        nstarts += 1
        frac = q == 1 ? 0.4 : 0.35
        ok1 = run_feas!(tq + max(0.05, frac * (rec_dl - tq)), stall)
        if ok1 && feas_vals(vals_of(x))
            found = true
            used = slabs[q]
            copyto!(outx, x)
            break
        end
    end
    if !found
        load!(fbx)
        fill!(w, 1.0)
        ok2 = run_feas!(t0 + 0.85 * budget, typemax(Int) - 10)
        if ok2 && feas_vals(vals_of(x))
            found = true
            used = "continued"
            copyto!(outx, x)
        end
    end
    finalv = vals_of(found ? outx : fbx)
    out = Dict{String,Float64}()
    for j in 1:nv
        out[vnames[j]] = finalv[j]
    end
    zobj = nv == 0 ? 0.0 : sum(cost .* finalv)
    diag = Dict{String,Any}("start" => used, "found" => found, "steps" => st[1], "n_components" => nc, "n_starts" => nstarts, "objective" => zobj, "elapsed" => time() - t0)
    return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 10.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    catch
        budget = 10.0
    end
    tonum(v) = v isa Number ? Float64(v) : 0.0
    fsd = Dict{String,Float64}()
    for (kf, vf) in feasible_solution
        fsd[string(kf)] = tonum(vf)
    end
    fixsrc = fsd
    model = lr.original.model
    vnames = String[string(nm0) for nm0 in lr.original.variable_names]
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for i in 1:nv
        vidx[vnames[i]] = i
    end
    isint = falses(nv)
    lb = fill(-Inf, nv)
    ub = fill(Inf, nv)
    for v in all_variables(model)
        i = get(vidx, name(v), 0)
        i == 0 && continue
        b = is_binary(v)
        isint[i] = b || is_integer(v)
        if has_lower_bound(v)
            lb[i] = Float64(lower_bound(v))
        end
        if has_upper_bound(v)
            ub[i] = Float64(upper_bound(v))
        end
        if b
            lb[i] = max(lb[i], 0.0)
            ub[i] = min(ub[i], 1.0)
        end
    end
    isflip = Bool[isint[i] && lb[i] == 0.0 && ub[i] == 1.0 for i in 1:nv]
    cost = zeros(nv)
    objf = objective_function(model)
    if objf isa GenericAffExpr
        for (v, cf0) in objf.terms
            iv = get(vidx, name(v), 0)
            if iv > 0
                cost[iv] += Float64(cf0)
            end
        end
    elseif objf isa VariableRef
        jv = get(vidx, name(objf), 0)
        if jv > 0
            cost[jv] += 1.0
        end
    end
    ismin = lr.original.objective_sense != :Max
    mcost = ismin ? copy(cost) : -cost
    rlo = Float64[]
    rhi = Float64[]
    rv = Vector{Vector{Int}}()
    rc = Vector{Vector{Float64}}()
    rowof = Dict{String,Int}()
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            fn = co.func
            set0 = co.set
            lo0 = -Inf
            hi0 = Inf
            if hasproperty(set0, :value)
                lo0 = Float64(set0.value)
                hi0 = lo0
            else
                if hasproperty(set0, :lower)
                    lo0 = Float64(set0.lower)
                end
                if hasproperty(set0, :upper)
                    hi0 = Float64(set0.upper)
                end
            end
            (isinf(lo0) && isinf(hi0)) && continue
            k0 = Float64(fn.constant)
            vs = Int[]
            cs = Float64[]
            for (v, a0) in fn.terms
                jj = get(vidx, name(v), 0)
                (jj == 0 || a0 == 0) && continue
                push!(vs, jj)
                push!(cs, Float64(a0))
            end
            push!(rlo, lo0 - k0)
            push!(rhi, hi0 - k0)
            push!(rv, vs)
            push!(rc, cs)
            rowof[name(cref)] = length(rlo)
        end
    end
    nr = length(rlo)
    parent = collect(1:nv)
    function findr(a)
        while parent[a] != a
            parent[a] = parent[parent[a]]
            a = parent[a]
        end
        return a
    end
    for r in 1:nr
        if length(rv[r]) == 2 && rlo[r] == rhi[r] && abs(rlo[r]) < 1e-12
            i1 = rv[r][1]
            i2 = rv[r][2]
            if isflip[i1] && isflip[i2] && abs(rc[r][1] + rc[r][2]) < 1e-12
                ra = findr(i1)
                rb = findr(i2)
                if ra != rb
                    parent[ra] = rb
                end
            end
        end
    end
    compof = zeros(Int, nv)
    members = Vector{Vector{Int}}()
    rootc = Dict{Int,Int}()
    for i in 1:nv
        isflip[i] || continue
        rt = findr(i)
        cid = get(rootc, rt, 0)
        if cid == 0
            push!(members, Int[])
            cid = length(members)
            rootc[rt] = cid
        end
        compof[i] = cid
        push!(members[cid], i)
    end
    nc = length(members)
    fixval = zeros(nv)
    for i in 1:nv
        isflip[i] && continue
        val = 0.0
        if fixsrc isa AbstractDict
            val = tonum(get(fixsrc, vnames[i], 0.0))
        end
        if isint[i]
            val = round(val)
        end
        fixval[i] = clamp(val, lb[i], ub[i])
    end
    crow = [Int[] for _ in 1:nc]
    ccf = [Float64[] for _ in 1:nc]
    rcomp = [Int[] for _ in 1:nr]
    rccf = [Float64[] for _ in 1:nr]
    blo = copy(rlo)
    bhi = copy(rhi)
    mark = zeros(Int, nc)
    acc = zeros(nc)
    touched = Int[]
    for r in 1:nr
        empty!(touched)
        vs = rv[r]
        cs = rc[r]
        for q in eachindex(vs)
            j = vs[q]
            a0 = cs[q]
            cc = compof[j]
            if cc == 0
                blo[r] -= a0 * fixval[j]
                bhi[r] -= a0 * fixval[j]
            else
                if mark[cc] != r
                    mark[cc] = r
                    acc[cc] = 0.0
                    push!(touched, cc)
                end
                acc[cc] += a0
            end
        end
        for cc in touched
            if abs(acc[cc]) > 1e-12
                push!(rcomp[r], cc)
                push!(rccf[r], acc[cc])
                push!(crow[cc], r)
                push!(ccf[cc], acc[cc])
            end
        end
    end
    rcv = copy(mcost)
    duals = get(raw_data, "dual_variables", nothing)
    rdat = lr.relaxed_data
    if duals isa AbstractVector
        for q in 1:min(length(rdat), length(duals))
            lam = tonum(duals[q])
            (lam == 0.0 || !isfinite(lam)) && continue
            rec = rdat[q]
            rr = get(rowof, string(rec.name), 0)
            rr == 0 && continue
            sg = rec.sense
            coef = sg == :geq ? -abs(lam) : (sg == :leq ? abs(lam) : lam)
            vs = rv[rr]
            cs = rc[rr]
            for p in eachindex(vs)
                rcv[vs[p]] += coef * cs[p]
            end
        end
    end
    ccost = zeros(nc)
    crc = zeros(nc)
    for cc in 1:nc
        for j in members[cc]
            ccost[cc] += mcost[j]
            crc[cc] += rcv[j]
        end
    end
    nzc = Float64[abs(z) for z in ccost if abs(z) > 1e-12]
    cscale = isempty(nzc) ? 1.0 : sum(nzc) / length(nzc)
    nzr = Float64[abs(z) for z in crc if abs(z) > 1e-12]
    rscale = isempty(nzr) ? 1.0 : sum(nzr) / length(nzr)
    cn = ccost ./ cscale
    rcn = Float64[clamp(z / rscale, -5.0, 5.0) for z in crc]
    x = fill(false, nc)
    act = zeros(nr)
    w = ones(nr)
    vlist = Int[]
    vpos = zeros(Int, nr)
    tabu = zeros(Int, nc)
    stamp = zeros(Int, nc)
    st = [0, 0]
    objv = [0.0]
    wobj = [0.0]
    beta = [0.0]
    objinc = [0.3]
    rng = UInt64[0x9E3779B97F4A7C15]
    cands = Int[]
    function rnd(n)
        sx = rng[1]
        sx = xor(sx, sx << 13)
        sx = xor(sx, sx >> 7)
        sx = xor(sx, sx << 17)
        rng[1] = sx
        return Int(sx % UInt64(n)) + 1
    end
    function viol(r, a)
        if a < blo[r] - 1e-9
            return blo[r] - a
        elseif a > bhi[r] + 1e-9
            return a - bhi[r]
        end
        return 0.0
    end
    function setv!(r)
        bad = viol(r, act[r]) > 0.0
        if bad && vpos[r] == 0
            push!(vlist, r)
            vpos[r] = length(vlist)
        elseif !bad && vpos[r] != 0
            p = vpos[r]
            lst = vlist[end]
            vlist[p] = lst
            vpos[lst] = p
            pop!(vlist)
            vpos[r] = 0
        end
        return nothing
    end
    function load!(xs)
        for c in 1:nc
            x[c] = xs[c]
        end
        fill!(act, 0.0)
        objv[1] = 0.0
        for c in 1:nc
            if x[c]
                objv[1] += ccost[c]
                cr = crow[c]
                cf = ccf[c]
                for k in eachindex(cr)
                    act[cr[k]] += cf[k]
                end
            end
        end
        for r in vlist
            vpos[r] = 0
        end
        empty!(vlist)
        for r in 1:nr
            if !isempty(rcomp[r])
                setv!(r)
            end
        end
        fill!(tabu, 0)
        return nothing
    end
    function flip!(c)
        dlt = x[c] ? -1.0 : 1.0
        x[c] = !x[c]
        objv[1] += dlt * ccost[c]
        cr = crow[c]
        cf = ccf[c]
        for k in eachindex(cr)
            r = cr[k]
            act[r] += dlt * cf[k]
            setv!(r)
        end
        return nothing
    end
    function score(c)
        dlt = x[c] ? -1.0 : 1.0
        s = 0.0
        cr = crow[c]
        cf = ccf[c]
        for k in eachindex(cr)
            r = cr[k]
            a = act[r]
            s += w[r] * (viol(r, a) - viol(r, a + dlt * cf[k]))
        end
        s -= dlt * (wobj[1] * cn[c] + beta[1] * rcn[c])
        return s
    end
    function feasflip(c)
        dlt = x[c] ? -1.0 : 1.0
        cr = crow[c]
        cf = ccf[c]
        for k in eachindex(cr)
            r = cr[k]
            viol(r, act[r] + dlt * cf[k]) > 0.0 && return false
        end
        return true
    end
    function pick_from_row(r, lstc)
        rcs = rcomp[r]
        rcf = rccf[r]
        m = length(rcs)
        m == 0 && return nothing
        low = act[r] < blo[r]
        kstart = rnd(m)
        cnt = 0
        for t in 0:(m - 1)
            kk = kstart + t
            if kk > m
                kk -= m
            end
            c = rcs[kk]
            dd = x[c] ? -rcf[kk] : rcf[kk]
            if (low && dd > 0.0) || (!low && dd < 0.0)
                if stamp[c] != st[2]
                    stamp[c] = st[2]
                    push!(lstc, c)
                    cnt += 1
                    cnt >= 40 && return nothing
                end
            end
        end
        return nothing
    end
    function step!(objmode)
        st[1] += 1
        st[2] += 1
        it = st[1]
        empty!(cands)
        nvl = length(vlist)
        if nvl > 0
            for t in 1:min(3, nvl)
                pick_from_row(vlist[rnd(nvl)], cands)
            end
        end
        if objmode && nc > 0
            for t in 1:(nvl > 0 ? 8 : 64)
                c = rnd(nc)
                dlt = x[c] ? -1.0 : 1.0
                if dlt * ccost[c] < 0.0 && stamp[c] != st[2]
                    stamp[c] = st[2]
                    push!(cands, c)
                end
            end
        end
        best = 0
        bs = 1e-9
        for c in cands
            tabu[c] > it && continue
            s = score(c)
            if s > bs
                bs = s
                best = c
            end
        end
        if best > 0
            flip!(best)
            tabu[best] = it + 3 + rnd(8)
            return true
        end
        if nvl > 0
            for r in vlist
                w[r] += 1.0
            end
            r0 = vlist[rnd(nvl)]
            st[2] += 1
            empty!(cands)
            pick_from_row(r0, cands)
            best = 0
            bs = -Inf
            bt = 0
            bts = -Inf
            for c in cands
                s = score(c)
                if tabu[c] > it
                    if s > bts
                        bts = s
                        bt = c
                    end
                elseif s > bs
                    bs = s
                    best = c
                end
            end
            if best == 0
                best = bt
            end
            if best > 0
                flip!(best)
                tabu[best] = it + 3 + rnd(8)
            end
        else
            wobj[1] += objinc[1]
        end
        return false
    end
    function descent!(dl)
        changed = true
        while changed
            changed = false
            time() > dl && return nothing
            for c in 1:nc
                dlt = x[c] ? -1.0 : 1.0
                if dlt * ccost[c] < -1e-12 && feasflip(c)
                    flip!(c)
                    changed = true
                end
            end
        end
        return nothing
    end
    function from_dict(dd)
        xs = fill(false, nc)
        for c in 1:nc
            mem = members[c]
            ssum = 0.0
            for j in mem
                ssum += tonum(get(dd, vnames[j], 0.0))
            end
            mm = ssum / length(mem)
            xs[c] = mm > 0.5 + 1e-6 ? true : (mm < 0.5 - 1e-6 ? false : crc[c] < 0.0)
        end
        return xs
    end
    function vals_of(xc)
        vals = zeros(nv)
        for j in 1:nv
            cc = compof[j]
            vals[j] = cc == 0 ? fixval[j] : (xc[cc] ? 1.0 : 0.0)
        end
        return vals
    end
    function feas_vals(vals)
        for r in 1:nr
            vs = rv[r]
            cs = rc[r]
            a = 0.0
            for q in eachindex(vs)
                a += cs[q] * vals[vs[q]]
            end
            (a < rlo[r] - 1e-6 || a > rhi[r] + 1e-6) && return false
        end
        for j in 1:nv
            (vals[j] < lb[j] - 1e-9 || vals[j] > ub[j] + 1e-9) && return false
        end
        return true
    end
    origres = Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => Dict{String,Any}("improved" => false))
    if nc == 0 || budget < 0.05
        return origres
    end
    xs0 = from_dict(fsd)
    load!(xs0)
    if !isempty(vlist)
        return origres
    end
    bestx = copy(x)
    bestobj = objv[1]
    deadline = t0 + 0.9 * budget
    descent!(deadline)
    nimp = 0
    if objv[1] < bestobj - 1e-9
        bestobj = objv[1]
        copyto!(bestx, x)
        nimp += 1
    end
    wobj[1] = 1.0
    beta[1] = 0.0
    lastimp = time()
    restart_int = max(0.5, 0.2 * budget)
    nrest = 0
    while true
        if st[1] % 16 == 0
            tn = time()
            tn > deadline && break
            if tn - lastimp > restart_int
                load!(bestx)
                fill!(w, 1.0)
                wobj[1] = 1.0
                lastimp = tn
                nrest += 1
            end
        end
        step!(true)
        if isempty(vlist) && objv[1] < bestobj - 1e-9
            descent!(deadline)
            bestobj = objv[1]
            copyto!(bestx, x)
            lastimp = time()
            nimp += 1
        end
    end
    origv = Float64[get(fsd, vnames[j], 0.0) for j in 1:nv]
    origobj = sum(cost .* origv)
    newv = vals_of(bestx)
    newobj = sum(cost .* newv)
    better = ismin ? newobj < origobj - 1e-9 : newobj > origobj + 1e-9
    if better && feas_vals(newv)
        out = Dict{String,Float64}()
        for j in 1:nv
            out[vnames[j]] = newv[j]
        end
        diag = Dict{String,Any}("improved" => true, "objective" => newobj, "start_objective" => origobj, "improvements" => nimp, "restarts" => nrest, "steps" => st[1])
        return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => diag)
    end
    origres["diagnostics"] = Dict{String,Any}("improved" => false, "steps" => st[1], "restarts" => nrest)
    return origres
end