function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t0 + max(0.05, 0.3 * budget)
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    model = lr.original.model
    vnames = String[String(s) for s in lr.original.variable_names]
    nv = length(vnames)
    name2idx = Dict{String,Int}()
    for j in 1:nv
        name2idx[vnames[j]] = j
    end
    isx = falses(nv)
    isy = falses(nv)
    xk = zeros(Int, nv); xv = zeros(Int, nv); xh = zeros(Int, nv)
    yk = zeros(Int, nv); yv = zeros(Int, nv); yh = zeros(Int, nv); yi = zeros(Int, nv); ya = zeros(Int, nv)
    for j in 1:nv
        parts = split(vnames[j], '_')
        if length(parts) == 4 && parts[1] == "x"
            qx = [tryparse(Int, parts[t]) for t in 2:4]
            if all(z -> z !== nothing && z >= 1, qx)
                isx[j] = true; xk[j] = qx[1]; xv[j] = qx[2]; xh[j] = qx[3]
            end
        elseif length(parts) == 6 && parts[1] == "y"
            qy = [tryparse(Int, parts[t]) for t in 2:6]
            if all(z -> z !== nothing && z >= 1, qy)
                isy[j] = true; yk[j] = qy[1]; yv[j] = qy[2]; yh[j] = qy[3]; yi[j] = qy[4]; ya[j] = qy[5]
            end
        end
    end
    K = max(maximum(xk; init=0), maximum(yk; init=0), 1)
    V = max(maximum(xv; init=0), maximum(yv; init=0), 1)
    H = max(maximum(xh; init=0), maximum(yh; init=0), 1)
    I = max(maximum(yi; init=0), 1)
    Amax = max(maximum(ya; init=0), 1)
    nA = zeros(Int, V)
    xidx = zeros(Int, K, V, H)
    yidx = zeros(Int, K, V, H, I, Amax)
    for j in 1:nv
        if isx[j]
            xidx[xk[j], xv[j], xh[j]] = j
        elseif isy[j]
            yidx[yk[j], yv[j], yh[j], yi[j], ya[j]] = j
            nA[yv[j]] = max(nA[yv[j]], ya[j])
        end
    end
    prof = zeros(nv)
    try
        objf = objective_function(model)
        for (var, cf) in objf.terms
            jv = get(name2idx, name(var), 0)
            if jv > 0
                prof[jv] += sgn * Float64(cf)
            end
        end
    catch
    end
    cdsense = Dict{String,Symbol}()
    cdrhs = Dict{String,Float64}()
    for rec in lr.original.constraint_data
        cdsense[String(rec.name)] = rec.sense
        cdrhs[String(rec.name)] = Float64(rec.rhs)
    end
    rows_vars = Vector{Vector{Int}}()
    rows_coef = Vector{Vector{Float64}}()
    rows_sense = Symbol[]
    rows_rhs = Float64[]
    rows_name = String[]
    for (F, S) in list_of_constraint_types(model)
        isaff = F <: GenericAffExpr
        isvar = F == VariableRef
        (isaff || isvar) || continue
        for cref in all_constraints(model, F, S)
            nmc = ""
            try
                nmc = String(name(cref))
            catch
                nmc = ""
            end
            co = constraint_object(cref)
            sn = :none
            rh = 0.0
            if nmc != "" && haskey(cdsense, nmc)
                sn = cdsense[nmc]; rh = cdrhs[nmc]
            else
                try
                    st_ = co.set
                    if st_ isa MOI.GreaterThan
                        sn = :geq; rh = Float64(st_.lower)
                    elseif st_ isa MOI.LessThan
                        sn = :leq; rh = Float64(st_.upper)
                    elseif st_ isa MOI.EqualTo
                        sn = :eq; rh = Float64(st_.value)
                    end
                catch
                    sn = :none
                end
            end
            sn == :none && continue
            vs = Int[]; cs = Float64[]
            if isaff
                for (var, cf) in co.func.terms
                    jv = get(name2idx, name(var), 0)
                    if jv > 0
                        push!(vs, jv); push!(cs, Float64(cf))
                    end
                end
            else
                jv = get(name2idx, name(co.func), 0)
                if jv > 0
                    push!(vs, jv); push!(cs, 1.0)
                end
            end
            push!(rows_vars, vs); push!(rows_coef, cs); push!(rows_sense, sn); push!(rows_rhs, rh); push!(rows_name, nmc)
        end
    end
    forbidden = falses(nv)
    c3c = Vector{Vector{Float64}}()
    c3sense = Symbol[]; c3rhs = Float64[]; c3names = String[]
    w4v = zeros(nv)
    c4has = falses(I); c4sense = fill(:geq, I); c4rhs = zeros(I)
    c7list = Int[]
    for r in eachindex(rows_vars)
        nmr = rows_name[r]; vs = rows_vars[r]; cs = rows_coef[r]; sn = rows_sense[r]; rh = rows_rhs[r]
        if length(vs) == 1 && abs(cs[1]) > 1e-12
            if sn == :eq && abs(rh) < 1e-12
                forbidden[vs[1]] = true
            elseif sn == :leq && cs[1] > 0 && rh / cs[1] < 1 - 1e-9
                forbidden[vs[1]] = true
            elseif sn == :geq && cs[1] < 0 && rh / cs[1] < 1 - 1e-9
                forbidden[vs[1]] = true
            end
        end
        if startswith(nmr, "c3_")
            row = zeros(I)
            for t in eachindex(vs)
                if isy[vs[t]]; row[yi[vs[t]]] = cs[t]; end
            end
            push!(c3c, row); push!(c3sense, sn); push!(c3rhs, rh); push!(c3names, nmr)
        elseif startswith(nmr, "c4_")
            ii = tryparse(Int, nmr[4:end])
            if ii !== nothing && 1 <= ii <= I
                c4has[ii] = true; c4sense[ii] = sn; c4rhs[ii] = rh
                for t in eachindex(vs)
                    if isy[vs[t]]; w4v[vs[t]] = cs[t]; end
                end
            end
        elseif startswith(nmr, "c7_")
            push!(c7list, r)
        end
    end
    R3 = length(c3c)
    R7 = length(c7list)
    c7c = zeros(R7, K, V, H)
    c7sense = Symbol[rows_sense[r] for r in c7list]
    c7rhs = Float64[rows_rhs[r] for r in c7list]
    for (q, r) in enumerate(c7list)
        vs = rows_vars[r]; cs = rows_coef[r]
        for t in eachindex(vs)
            jv = vs[t]
            if isx[jv]; c7c[q, xk[jv], xv[jv], xh[jv]] = cs[t]; end
        end
    end
    try
        for var in all_variables(model)
            jv = get(name2idx, name(var), 0)
            jv == 0 && continue
            if is_fixed(var) && fix_value(var) < 0.5; forbidden[jv] = true; end
            if has_upper_bound(var) && upper_bound(var) < 0.5; forbidden[jv] = true; end
        end
    catch
    end
    c4scale = max(1.0, maximum(abs, w4v; init=0.0))
    sat(val, sn, rh) = sn == :geq ? (val >= rh - 1e-7) : (sn == :leq ? (val <= rh + 1e-7) : (abs(val - rh) <= 1e-7))
    vio(val, sn, rh) = sn == :geq ? max(0.0, rh - val) : (sn == :leq ? max(0.0, val - rh) : abs(val - rh))
    function c3val(r, cnt)
        local s = 0.0
        for i in 1:I
            s += c3c[r][i] * cnt[i]
        end
        return s
    end
    function feas(cnt, c4s)
        for r in 1:R3
            sat(c3val(r, cnt), c3sense[r], c3rhs[r]) || return false
        end
        for i in 1:I
            if c4has[i] && !sat(c4s[i], c4sense[i], c4rhs[i])
                return false
            end
        end
        return true
    end
    function violation(cnt, c4s)
        local s = 0.0
        for r in 1:R3
            local d = vio(c3val(r, cnt), c3sense[r], c3rhs[r])
            if d > 1e-9; s += d; end
        end
        for i in 1:I
            if c4has[i]
                local d2 = vio(c4s[i], c4sense[i], c4rhs[i])
                if d2 > 1e-9; s += d2 / c4scale; end
            end
        end
        return s
    end
    function c7ok(c7v)
        for q in 1:R7
            sat(c7v[q], c7sense[q], c7rhs[q]) || return false
        end
        return true
    end
    function c7ok_change(c7v, k, vo, ho, vn, hn)
        for q in 1:R7
            sat(c7v[q] - c7c[q, k, vo, ho] + c7c[q, k, vn, hn], c7sense[q], c7rhs[q]) || return false
        end
        return true
    end
    function c7ok_change2(c7v, k1, vo1, ho1, vn1, hn1, k2, vo2, ho2, vn2, hn2)
        for q in 1:R7
            sat(c7v[q] - c7c[q, k1, vo1, ho1] + c7c[q, k1, vn1, hn1] - c7c[q, k2, vo2, ho2] + c7c[q, k2, vn2, hn2], c7sense[q], c7rhs[q]) || return false
        end
        return true
    end
    function yok(k, v, h, i, a)
        local jj = yidx[k, v, h, i, a]
        return (jj > 0 && !forbidden[jj]) ? jj : 0
    end
    function recount!(st)
        local fv = st[1]; local fh = st[2]; local sec = st[3]; local cnt = st[4]; local c4s = st[5]; local c7v = st[6]
        fill!(cnt, 0); fill!(c4s, 0.0); fill!(c7v, 0.0)
        for k in 1:K
            local v = fv[k]; local h = fh[k]
            for q in 1:R7
                c7v[q] += c7c[q, k, v, h]
            end
            for a in 1:nA[v]
                local i = sec[k, a]
                if i > 0
                    local jj = yidx[k, v, h, i, a]
                    cnt[i] += 1; c4s[i] += w4v[jj]
                end
            end
        end
        return st
    end
    function newstate(fvi, fhi)
        local st = (copy(fvi), copy(fhi), zeros(Int, K, Amax), zeros(Int, I), zeros(I), zeros(R7))
        recount!(st)
        return st
    end
    copyst(st) = (copy(st[1]), copy(st[2]), copy(st[3]), copy(st[4]), copy(st[5]), copy(st[6]))
    function slotprof(st, k, a, i)
        i == 0 && return 0.0
        return prof[yidx[k, st[1][k], st[2][k], i, a]]
    end
    function slotchange!(st, k, a, j)
        local v = st[1][k]; local h = st[2][k]; local i0 = st[3][k, a]
        if i0 > 0
            local jo = yidx[k, v, h, i0, a]
            st[4][i0] -= 1; st[5][i0] -= w4v[jo]
        end
        if j > 0
            local jn = yidx[k, v, h, j, a]
            st[4][j] += 1; st[5][j] += w4v[jn]
        end
        st[3][k, a] = j
        return nothing
    end
    function floorprof(st, k)
        local v = st[1][k]; local h = st[2][k]
        local s = 0.0
        local jx = xidx[k, v, h]
        if jx > 0; s += prof[jx]; end
        for a in 1:nA[v]
            local i = st[3][k, a]
            if i > 0; s += prof[yidx[k, v, h, i, a]]; end
        end
        return s
    end
    function stprofit(st)
        local s = 0.0
        for k in 1:K
            s += floorprof(st, k)
        end
        return s
    end
    function clearfloor!(st, k)
        for a in 1:Amax
            if st[3][k, a] != 0
                slotchange!(st, k, a, 0)
            end
        end
        return nothing
    end
    function setfloor!(st, k, v, h, secs)
        local vo = st[1][k]; local ho = st[2][k]
        for q in 1:R7
            st[6][q] += c7c[q, k, v, h] - c7c[q, k, vo, ho]
        end
        st[1][k] = v; st[2][k] = h
        for a in 1:nA[v]
            if secs[a] > 0
                slotchange!(st, k, a, secs[a])
            end
        end
        return nothing
    end
    function bestfill(k, v, h, adj, theta)
        local secs = zeros(Int, Amax)
        local val = 0.0
        for a in 1:nA[v]
            local bi = 0; local bv = 1e-9
            for i in 1:I
                local jj = yok(k, v, h, i, a)
                jj == 0 && continue
                local pv = prof[jj] + theta * adj[i]
                if pv > bv; bv = pv; bi = i; end
            end
            secs[a] = bi
            if bi > 0; val += bv; end
        end
        return val, secs
    end
    function repair!(st, floors, dl)
        local it = 0
        while !feas(st[4], st[5])
            it += 1
            if it > 100000 || time() > dl
                recount!(st); return false
            end
            local vcur = violation(st[4], st[5])
            local bsc = -Inf; local bk = 0; local ba = 0; local bj = -1
            for k in floors
                local v = st[1][k]; local h = st[2][k]
                for a in 1:nA[v]
                    local i0 = st[3][k, a]
                    local p0 = slotprof(st, k, a, i0)
                    for j in 0:I
                        j == i0 && continue
                        if j > 0 && yok(k, v, h, j, a) == 0
                            continue
                        end
                        slotchange!(st, k, a, j)
                        local vn = violation(st[4], st[5])
                        local pj = slotprof(st, k, a, j)
                        slotchange!(st, k, a, i0)
                        if vn < vcur - 1e-12
                            local sc = (pj - p0) / (vcur - vn)
                            if sc > bsc
                                bsc = sc; bk = k; ba = a; bj = j
                            end
                        end
                    end
                end
            end
            if bj < 0
                recount!(st); return false
            end
            slotchange!(st, bk, ba, bj)
        end
        recount!(st)
        return true
    end
    function polish!(st, floors, dl)
        local anyimp = false
        local imp = true
        local passes = 0
        while imp && time() < dl && passes < 1000
            imp = false
            passes += 1
            for k in floors
                local v = st[1][k]; local h = st[2][k]
                for a in 1:nA[v]
                    local i0 = st[3][k, a]
                    local p0 = slotprof(st, k, a, i0)
                    local bj = -1; local bd = 1e-9
                    for j in 0:I
                        j == i0 && continue
                        if j > 0 && yok(k, v, h, j, a) == 0
                            continue
                        end
                        local d = slotprof(st, k, a, j) - p0
                        d > bd || continue
                        slotchange!(st, k, a, j)
                        local ok = feas(st[4], st[5])
                        slotchange!(st, k, a, i0)
                        if ok; bd = d; bj = j; end
                    end
                    if bj >= 0
                        slotchange!(st, k, a, bj)
                        imp = true; anyimp = true
                    end
                end
            end
        end
        recount!(st)
        return anyimp
    end
    function to_vals(st)
        local vals = zeros(nv)
        for k in 1:K
            local v = st[1][k]; local h = st[2][k]
            local jx = xidx[k, v, h]
            if jx > 0; vals[jx] = 1.0; end
            for a in 1:nA[v]
                local i = st[3][k, a]
                if i > 0
                    local jj = yidx[k, v, h, i, a]
                    if jj > 0; vals[jj] = 1.0; end
                end
            end
        end
        return vals
    end
    function full_check(vals)
        for r in eachindex(rows_vars)
            local s = 0.0
            local vs = rows_vars[r]; local cs = rows_coef[r]
            for t in eachindex(vs)
                s += cs[t] * vals[vs[t]]
            end
            local rh = rows_rhs[r]; local sn = rows_sense[r]
            local tl = 1e-6 * max(1.0, abs(rh))
            if sn == :geq
                s < rh - tl && return false
            elseif sn == :leq
                s > rh + tl && return false
            else
                abs(s - rh) > tl && return false
            end
        end
        return true
    end
    function getval(d, key)
        local v0 = get(d, key, 0.0)
        return v0 isa Number ? Float64(v0) : 0.0
    end
    function xchoice(d)
        d isa AbstractDict || return nothing
        local fvc = zeros(Int, K); local fhc = zeros(Int, K)
        for k in 1:K
            local bestv = 1e-6
            for v in 1:V, h in 1:H
                local jx = xidx[k, v, h]
                jx == 0 && continue
                local val = getval(d, vnames[jx])
                if val > bestv
                    bestv = val; fvc[k] = v; fhc[k] = h
                end
            end
            fvc[k] == 0 && return nothing
        end
        return (fvc, fhc)
    end
    function c7of(fvc, fhc)
        local c = zeros(R7)
        for k in 1:K
            for q in 1:R7
                c[q] += c7c[q, k, fvc[k], fhc[k]]
            end
        end
        return c
    end
    function c7viol(c)
        local s = 0.0
        for q in 1:R7
            s += vio(c[q], c7sense[q], c7rhs[q])
        end
        return s
    end
    cands = Any[]
    push!(cands, get(raw_data, "variables", nothing))
    ag = get(raw_data, "aggregate_primal", nothing)
    if ag isa AbstractDict
        push!(cands, get(ag, "variables", nothing))
    end
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector
        for t in length(its):-1:1
            itd = its[t]
            if itd isa AbstractDict
                push!(cands, get(itd, "variables", nothing))
            end
        end
    end
    start = nothing
    src = "none"
    for (ci, d) in enumerate(cands)
        xc = xchoice(d)
        xc === nothing && continue
        if c7ok(c7of(xc[1], xc[2]))
            start = xc; src = "cand" * string(ci); break
        end
    end
    if start === nothing
        fvc = zeros(Int, K); fhc = zeros(Int, K)
        for k in 1:K
            found = false
            for v in 1:V, h in 1:H
                if !found && xidx[k, v, h] > 0
                    fvc[k] = v; fhc[k] = h; found = true
                end
            end
            if !found; fvc[k] = 1; fhc[k] = 1; end
        end
        for pass in 1:100
            cc = c7of(fvc, fhc)
            c7ok(cc) && break
            changed = false
            for k in 1:K
                cc2 = c7of(fvc, fhc)
                cur = c7viol(cc2)
                bvv = 0; bhh = 0; bval = cur - 1e-12
                for v in 1:V, h in 1:H
                    xidx[k, v, h] == 0 && continue
                    tmp = [cc2[q] - c7c[q, k, fvc[k], fhc[k]] + c7c[q, k, v, h] for q in 1:R7]
                    val = c7viol(tmp)
                    if val < bval; bval = val; bvv = v; bhh = h; end
                end
                if bvv > 0; fvc[k] = bvv; fhc[k] = bhh; changed = true; end
            end
            changed || break
        end
        start = (fvc, fhc); src = "greedy_c7"
    end
    fv0 = start[1]; fh0 = start[2]
    adj = zeros(I)
    nmu = 0
    duals = get(raw_data, "dual_variables", nothing)
    if duals isa AbstractVector
        rel = lr.relaxed_data
        for t in 1:min(length(duals), length(rel))
            nmr = ""
            try
                nmr = String(rel[t].name)
            catch
                nmr = ""
            end
            r = findfirst(==(nmr), c3names)
            r === nothing && continue
            dv = duals[t]
            dv isa Number || continue
            mu = abs(Float64(dv))
            sr = c3sense[r] == :leq ? -1.0 : 1.0
            for i in 1:I
                adj[i] += sr * mu * c3c[r][i]
            end
            nmu += 1
        end
    end
    st0 = newstate(fv0, fh0)
    bestst = st0
    bestp = stprofit(st0)
    besttheta = 0.0
    allf = collect(1:K)
    try
        for theta in (1.0, 0.5, 2.0, 0.25, 4.0)
            time() > deadline && break
            pvals = fill(-Inf, K, V, H)
            psecs = Array{Vector{Int},3}(undef, K, V, H)
            for k in 1:K, v in 1:V, h in 1:H
                xidx[k, v, h] == 0 && continue
                pr = bestfill(k, v, h, adj, theta)
                pvals[k, v, h] = pr[1]; psecs[k, v, h] = pr[2]
            end
            fv = copy(fv0); fh = copy(fh0)
            c7v = c7of(fv, fh)
            passes = 0
            changed = true
            while changed && passes < 200 && time() < deadline
                changed = false
                passes += 1
                for k in 1:K
                    bv = pvals[k, fv[k], fh[k]] + 1e-9; bvv = 0; bhh = 0
                    for v in 1:V, h in 1:H
                        pvals[k, v, h] > bv || continue
                        c7ok_change(c7v, k, fv[k], fh[k], v, h) || continue
                        bv = pvals[k, v, h]; bvv = v; bhh = h
                    end
                    if bvv > 0
                        for q in 1:R7
                            c7v[q] += c7c[q, k, bvv, bhh] - c7c[q, k, fv[k], fh[k]]
                        end
                        fv[k] = bvv; fh[k] = bhh; changed = true
                    end
                end
                for k1 in 1:K-1, k2 in k1+1:K
                    (fh[k1] == fh[k2] || fv[k1] == fv[k2]) && continue
                    (xidx[k1, fv[k1], fh[k2]] == 0 || xidx[k2, fv[k2], fh[k1]] == 0) && continue
                    old = pvals[k1, fv[k1], fh[k1]] + pvals[k2, fv[k2], fh[k2]]
                    nw = pvals[k1, fv[k1], fh[k2]] + pvals[k2, fv[k2], fh[k1]]
                    nw > old + 1e-9 || continue
                    c7ok_change2(c7v, k1, fv[k1], fh[k1], fv[k1], fh[k2], k2, fv[k2], fh[k2], fv[k2], fh[k1]) || continue
                    h1 = fh[k1]; h2 = fh[k2]
                    for q in 1:R7
                        c7v[q] += c7c[q, k1, fv[k1], h2] - c7c[q, k1, fv[k1], h1] + c7c[q, k2, fv[k2], h1] - c7c[q, k2, fv[k2], h2]
                    end
                    fh[k1] = h2; fh[k2] = h1; changed = true
                end
            end
            st = newstate(fv, fh)
            for k in 1:K
                secs = psecs[k, fv[k], fh[k]]
                for a in 1:nA[fv[k]]
                    st[3][k, a] = secs[a]
                end
            end
            recount!(st)
            ok = repair!(st, allf, deadline)
            if !ok
                fill!(st[3], 0)
                recount!(st)
            end
            polish!(st, allf, deadline)
            p = stprofit(st)
            if c7ok(st[6]) && feas(st[4], st[5]) && p > bestp + 1e-9
                bestst = st; bestp = p; besttheta = theta
            end
        end
    catch
    end
    vals = to_vals(bestst)
    okcheck = full_check(vals)
    if !okcheck
        vals = to_vals(st0)
        bestp = stprofit(st0)
    end
    vars = Dict{String,Float64}()
    for j in 1:nv
        vars[vnames[j]] = vals[j]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("start_source" => src, "theta" => besttheta, "n_c3_duals" => nmu, "objective" => sgn * bestp, "check_ok" => okcheck))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t0 + max(0.05, 0.72 * budget - 0.3)
    harddl = t0 + max(0.08, 0.8 * budget - 0.2)
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    model = lr.original.model
    vnames = String[String(s) for s in lr.original.variable_names]
    nv = length(vnames)
    name2idx = Dict{String,Int}()
    for j in 1:nv
        name2idx[vnames[j]] = j
    end
    isx = falses(nv)
    isy = falses(nv)
    xk = zeros(Int, nv); xv = zeros(Int, nv); xh = zeros(Int, nv)
    yk = zeros(Int, nv); yv = zeros(Int, nv); yh = zeros(Int, nv); yi = zeros(Int, nv); ya = zeros(Int, nv)
    for j in 1:nv
        parts = split(vnames[j], '_')
        if length(parts) == 4 && parts[1] == "x"
            qx = [tryparse(Int, parts[t]) for t in 2:4]
            if all(z -> z !== nothing && z >= 1, qx)
                isx[j] = true; xk[j] = qx[1]; xv[j] = qx[2]; xh[j] = qx[3]
            end
        elseif length(parts) == 6 && parts[1] == "y"
            qy = [tryparse(Int, parts[t]) for t in 2:6]
            if all(z -> z !== nothing && z >= 1, qy)
                isy[j] = true; yk[j] = qy[1]; yv[j] = qy[2]; yh[j] = qy[3]; yi[j] = qy[4]; ya[j] = qy[5]
            end
        end
    end
    K = max(maximum(xk; init=0), maximum(yk; init=0), 1)
    V = max(maximum(xv; init=0), maximum(yv; init=0), 1)
    H = max(maximum(xh; init=0), maximum(yh; init=0), 1)
    I = max(maximum(yi; init=0), 1)
    Amax = max(maximum(ya; init=0), 1)
    nA = zeros(Int, V)
    xidx = zeros(Int, K, V, H)
    yidx = zeros(Int, K, V, H, I, Amax)
    for j in 1:nv
        if isx[j]
            xidx[xk[j], xv[j], xh[j]] = j
        elseif isy[j]
            yidx[yk[j], yv[j], yh[j], yi[j], ya[j]] = j
            nA[yv[j]] = max(nA[yv[j]], ya[j])
        end
    end
    prof = zeros(nv)
    try
        objf = objective_function(model)
        for (var, cf) in objf.terms
            jv = get(name2idx, name(var), 0)
            if jv > 0
                prof[jv] += sgn * Float64(cf)
            end
        end
    catch
    end
    cdsense = Dict{String,Symbol}()
    cdrhs = Dict{String,Float64}()
    for rec in lr.original.constraint_data
        cdsense[String(rec.name)] = rec.sense
        cdrhs[String(rec.name)] = Float64(rec.rhs)
    end
    rows_vars = Vector{Vector{Int}}()
    rows_coef = Vector{Vector{Float64}}()
    rows_sense = Symbol[]
    rows_rhs = Float64[]
    rows_name = String[]
    for (F, S) in list_of_constraint_types(model)
        isaff = F <: GenericAffExpr
        isvar = F == VariableRef
        (isaff || isvar) || continue
        for cref in all_constraints(model, F, S)
            nmc = ""
            try
                nmc = String(name(cref))
            catch
                nmc = ""
            end
            co = constraint_object(cref)
            sn = :none
            rh = 0.0
            if nmc != "" && haskey(cdsense, nmc)
                sn = cdsense[nmc]; rh = cdrhs[nmc]
            else
                try
                    st_ = co.set
                    if st_ isa MOI.GreaterThan
                        sn = :geq; rh = Float64(st_.lower)
                    elseif st_ isa MOI.LessThan
                        sn = :leq; rh = Float64(st_.upper)
                    elseif st_ isa MOI.EqualTo
                        sn = :eq; rh = Float64(st_.value)
                    end
                catch
                    sn = :none
                end
            end
            sn == :none && continue
            vs = Int[]; cs = Float64[]
            if isaff
                for (var, cf) in co.func.terms
                    jv = get(name2idx, name(var), 0)
                    if jv > 0
                        push!(vs, jv); push!(cs, Float64(cf))
                    end
                end
            else
                jv = get(name2idx, name(co.func), 0)
                if jv > 0
                    push!(vs, jv); push!(cs, 1.0)
                end
            end
            push!(rows_vars, vs); push!(rows_coef, cs); push!(rows_sense, sn); push!(rows_rhs, rh); push!(rows_name, nmc)
        end
    end
    forbidden = falses(nv)
    c3c = Vector{Vector{Float64}}()
    c3sense = Symbol[]; c3rhs = Float64[]; c3names = String[]
    w4v = zeros(nv)
    c4has = falses(I); c4sense = fill(:geq, I); c4rhs = zeros(I)
    c7list = Int[]
    for r in eachindex(rows_vars)
        nmr = rows_name[r]; vs = rows_vars[r]; cs = rows_coef[r]; sn = rows_sense[r]; rh = rows_rhs[r]
        if length(vs) == 1 && abs(cs[1]) > 1e-12
            if sn == :eq && abs(rh) < 1e-12
                forbidden[vs[1]] = true
            elseif sn == :leq && cs[1] > 0 && rh / cs[1] < 1 - 1e-9
                forbidden[vs[1]] = true
            elseif sn == :geq && cs[1] < 0 && rh / cs[1] < 1 - 1e-9
                forbidden[vs[1]] = true
            end
        end
        if startswith(nmr, "c3_")
            row = zeros(I)
            for t in eachindex(vs)
                if isy[vs[t]]; row[yi[vs[t]]] = cs[t]; end
            end
            push!(c3c, row); push!(c3sense, sn); push!(c3rhs, rh); push!(c3names, nmr)
        elseif startswith(nmr, "c4_")
            ii = tryparse(Int, nmr[4:end])
            if ii !== nothing && 1 <= ii <= I
                c4has[ii] = true; c4sense[ii] = sn; c4rhs[ii] = rh
                for t in eachindex(vs)
                    if isy[vs[t]]; w4v[vs[t]] = cs[t]; end
                end
            end
        elseif startswith(nmr, "c7_")
            push!(c7list, r)
        end
    end
    R3 = length(c3c)
    R7 = length(c7list)
    c7c = zeros(R7, K, V, H)
    c7sense = Symbol[rows_sense[r] for r in c7list]
    c7rhs = Float64[rows_rhs[r] for r in c7list]
    for (q, r) in enumerate(c7list)
        vs = rows_vars[r]; cs = rows_coef[r]
        for t in eachindex(vs)
            jv = vs[t]
            if isx[jv]; c7c[q, xk[jv], xv[jv], xh[jv]] = cs[t]; end
        end
    end
    try
        for var in all_variables(model)
            jv = get(name2idx, name(var), 0)
            jv == 0 && continue
            if is_fixed(var) && fix_value(var) < 0.5; forbidden[jv] = true; end
            if has_upper_bound(var) && upper_bound(var) < 0.5; forbidden[jv] = true; end
        end
    catch
    end
    c4scale = max(1.0, maximum(abs, w4v; init=0.0))
    sat(val, sn, rh) = sn == :geq ? (val >= rh - 1e-7) : (sn == :leq ? (val <= rh + 1e-7) : (abs(val - rh) <= 1e-7))
    vio(val, sn, rh) = sn == :geq ? max(0.0, rh - val) : (sn == :leq ? max(0.0, val - rh) : abs(val - rh))
    function c3val(r, cnt)
        local s = 0.0
        for i in 1:I
            s += c3c[r][i] * cnt[i]
        end
        return s
    end
    function feas(cnt, c4s)
        for r in 1:R3
            sat(c3val(r, cnt), c3sense[r], c3rhs[r]) || return false
        end
        for i in 1:I
            if c4has[i] && !sat(c4s[i], c4sense[i], c4rhs[i])
                return false
            end
        end
        return true
    end
    function violation(cnt, c4s)
        local s = 0.0
        for r in 1:R3
            local d = vio(c3val(r, cnt), c3sense[r], c3rhs[r])
            if d > 1e-9; s += d; end
        end
        for i in 1:I
            if c4has[i]
                local d2 = vio(c4s[i], c4sense[i], c4rhs[i])
                if d2 > 1e-9; s += d2 / c4scale; end
            end
        end
        return s
    end
    function c7ok(c7v)
        for q in 1:R7
            sat(c7v[q], c7sense[q], c7rhs[q]) || return false
        end
        return true
    end
    function c7ok_change(c7v, k, vo, ho, vn, hn)
        for q in 1:R7
            sat(c7v[q] - c7c[q, k, vo, ho] + c7c[q, k, vn, hn], c7sense[q], c7rhs[q]) || return false
        end
        return true
    end
    function c7ok_change2(c7v, k1, vo1, ho1, vn1, hn1, k2, vo2, ho2, vn2, hn2)
        for q in 1:R7
            sat(c7v[q] - c7c[q, k1, vo1, ho1] + c7c[q, k1, vn1, hn1] - c7c[q, k2, vo2, ho2] + c7c[q, k2, vn2, hn2], c7sense[q], c7rhs[q]) || return false
        end
        return true
    end
    function yok(k, v, h, i, a)
        local jj = yidx[k, v, h, i, a]
        return (jj > 0 && !forbidden[jj]) ? jj : 0
    end
    function recount!(st)
        local fv = st[1]; local fh = st[2]; local sec = st[3]; local cnt = st[4]; local c4s = st[5]; local c7v = st[6]
        fill!(cnt, 0); fill!(c4s, 0.0); fill!(c7v, 0.0)
        for k in 1:K
            local v = fv[k]; local h = fh[k]
            for q in 1:R7
                c7v[q] += c7c[q, k, v, h]
            end
            for a in 1:nA[v]
                local i = sec[k, a]
                if i > 0
                    local jj = yidx[k, v, h, i, a]
                    cnt[i] += 1; c4s[i] += w4v[jj]
                end
            end
        end
        return st
    end
    function newstate(fvi, fhi)
        local st = (copy(fvi), copy(fhi), zeros(Int, K, Amax), zeros(Int, I), zeros(I), zeros(R7))
        recount!(st)
        return st
    end
    copyst(st) = (copy(st[1]), copy(st[2]), copy(st[3]), copy(st[4]), copy(st[5]), copy(st[6]))
    function slotprof(st, k, a, i)
        i == 0 && return 0.0
        return prof[yidx[k, st[1][k], st[2][k], i, a]]
    end
    function slotchange!(st, k, a, j)
        local v = st[1][k]; local h = st[2][k]; local i0 = st[3][k, a]
        if i0 > 0
            local jo = yidx[k, v, h, i0, a]
            st[4][i0] -= 1; st[5][i0] -= w4v[jo]
        end
        if j > 0
            local jn = yidx[k, v, h, j, a]
            st[4][j] += 1; st[5][j] += w4v[jn]
        end
        st[3][k, a] = j
        return nothing
    end
    function floorprof(st, k)
        local v = st[1][k]; local h = st[2][k]
        local s = 0.0
        local jx = xidx[k, v, h]
        if jx > 0; s += prof[jx]; end
        for a in 1:nA[v]
            local i = st[3][k, a]
            if i > 0; s += prof[yidx[k, v, h, i, a]]; end
        end
        return s
    end
    function stprofit(st)
        local s = 0.0
        for k in 1:K
            s += floorprof(st, k)
        end
        return s
    end
    function repair!(st, floors, dl)
        local it = 0
        while !feas(st[4], st[5])
            it += 1
            if it > 100000 || time() > dl
                recount!(st); return false
            end
            local vcur = violation(st[4], st[5])
            local bsc = -Inf; local bk = 0; local ba = 0; local bj = -1
            for k in floors
                local v = st[1][k]; local h = st[2][k]
                for a in 1:nA[v]
                    local i0 = st[3][k, a]
                    local p0 = slotprof(st, k, a, i0)
                    for j in 0:I
                        j == i0 && continue
                        if j > 0 && yok(k, v, h, j, a) == 0
                            continue
                        end
                        slotchange!(st, k, a, j)
                        local vn = violation(st[4], st[5])
                        local pj = slotprof(st, k, a, j)
                        slotchange!(st, k, a, i0)
                        if vn < vcur - 1e-12
                            local sc = (pj - p0) / (vcur - vn)
                            if sc > bsc
                                bsc = sc; bk = k; ba = a; bj = j
                            end
                        end
                    end
                end
            end
            if bj < 0
                recount!(st); return false
            end
            slotchange!(st, bk, ba, bj)
        end
        recount!(st)
        return true
    end
    function polish!(st, floors, dl)
        local anyimp = false
        local imp = true
        local passes = 0
        while imp && time() < dl && passes < 1000
            imp = false
            passes += 1
            for k in floors
                local v = st[1][k]; local h = st[2][k]
                for a in 1:nA[v]
                    local i0 = st[3][k, a]
                    local p0 = slotprof(st, k, a, i0)
                    local bj = -1; local bd = 1e-9
                    for j in 0:I
                        j == i0 && continue
                        if j > 0 && yok(k, v, h, j, a) == 0
                            continue
                        end
                        local d = slotprof(st, k, a, j) - p0
                        d > bd || continue
                        slotchange!(st, k, a, j)
                        local ok = feas(st[4], st[5])
                        slotchange!(st, k, a, i0)
                        if ok; bd = d; bj = j; end
                    end
                    if bj >= 0
                        slotchange!(st, k, a, bj)
                        imp = true; anyimp = true
                    end
                end
            end
        end
        recount!(st)
        return anyimp
    end
    function to_vals(st)
        local vals = zeros(nv)
        for k in 1:K
            local v = st[1][k]; local h = st[2][k]
            local jx = xidx[k, v, h]
            if jx > 0; vals[jx] = 1.0; end
            for a in 1:nA[v]
                local i = st[3][k, a]
                if i > 0
                    local jj = yidx[k, v, h, i, a]
                    if jj > 0; vals[jj] = 1.0; end
                end
            end
        end
        return vals
    end
    function full_check(vals)
        for r in eachindex(rows_vars)
            local s = 0.0
            local vs = rows_vars[r]; local cs = rows_coef[r]
            for t in eachindex(vs)
                s += cs[t] * vals[vs[t]]
            end
            local rh = rows_rhs[r]; local sn = rows_sense[r]
            local tl = 1e-6 * max(1.0, abs(rh))
            if sn == :geq
                s < rh - tl && return false
            elseif sn == :leq
                s > rh + tl && return false
            else
                abs(s - rh) > tl && return false
            end
        end
        return true
    end
    allf = collect(1:K)
    function pairmove!(st, dl)
        local slots = Tuple{Int,Int}[]
        for k in 1:K
            for a in 1:nA[st[1][k]]
                push!(slots, (k, a))
            end
        end
        for s1 in slots
            time() > dl && return false
            local k1 = s1[1]; local a1 = s1[2]
            local i1 = st[3][k1, a1]
            local p1 = slotprof(st, k1, a1, i1)
            for j1 in 0:I
                j1 == i1 && continue
                if j1 > 0 && yok(k1, st[1][k1], st[2][k1], j1, a1) == 0
                    continue
                end
                local d1 = slotprof(st, k1, a1, j1) - p1
                d1 > 1e-9 || continue
                slotchange!(st, k1, a1, j1)
                for s2 in slots
                    local k2 = s2[1]; local a2 = s2[2]
                    (k2 == k1 && a2 == a1) && continue
                    local i2 = st[3][k2, a2]
                    local p2 = slotprof(st, k2, a2, i2)
                    for j2 in 0:I
                        j2 == i2 && continue
                        if j2 > 0 && yok(k2, st[1][k2], st[2][k2], j2, a2) == 0
                            continue
                        end
                        local d2 = slotprof(st, k2, a2, j2) - p2
                        d1 + d2 > 1e-9 || continue
                        slotchange!(st, k2, a2, j2)
                        if feas(st[4], st[5])
                            recount!(st)
                            if feas(st[4], st[5])
                                return true
                            end
                        end
                        slotchange!(st, k2, a2, i2)
                    end
                end
                slotchange!(st, k1, a1, i1)
            end
        end
        recount!(st)
        return false
    end
    fs = feasible_solution
    basevars = Dict{String,Float64}()
    for j in 1:nv
        bv0 = get(fs, vnames[j], 0.0)
        basevars[vnames[j]] = bv0 isa Number ? Float64(bv0) : 0.0
    end
    baseobj = 0.0
    for j in 1:nv
        baseobj += prof[j] * basevars[vnames[j]]
    end
    result_vars = basevars
    improved = false
    finalobj = baseobj
    nevals = Ref(0)
    nkicks = 0
    symflag = false
    try
        fv = zeros(Int, K); fh = zeros(Int, K)
        for k in 1:K, v in 1:V, h in 1:H
            jx = xidx[k, v, h]
            if jx > 0 && basevars[vnames[jx]] > 0.5
                fv[k] = v; fh[k] = h
            end
        end
        if all(>(0), fv)
            st = newstate(fv, fh)
            for k in 1:K
                for a in 1:nA[fv[k]], i in 1:I
                    jj = yidx[k, fv[k], fh[k], i, a]
                    if jj > 0 && basevars[vnames[jj]] > 0.5
                        st[3][k, a] = i
                    end
                end
            end
            recount!(st)
            if feas(st[4], st[5]) && c7ok(st[6])
                s3 = Float64[c3sense[r] == :geq ? 1.0 : (c3sense[r] == :leq ? -1.0 : 0.0) for r in 1:R3]
                s4 = Float64[c4has[i] ? (c4sense[i] == :geq ? 1.0 : (c4sense[i] == :leq ? -1.0 : 0.0)) : 0.0 for i in 1:I]
                pabs = 0.0; pcnt = 0
                for j in 1:nv
                    if isy[j] && !forbidden[j] && prof[j] != 0.0
                        pabs += abs(prof[j]); pcnt += 1
                    end
                end
                Pscale = pcnt > 0 ? pabs / pcnt : 1.0
                function xprof(k, v, h)
                    local jx2 = xidx[k, v, h]
                    return jx2 > 0 ? prof[jx2] : 0.0
                end
                function pricedconst(lam, mu)
                    local c = 0.0
                    for r in 1:R3
                        c -= s3[r] * lam[r] * c3rhs[r]
                    end
                    for i in 1:I
                        c -= s4[i] * mu[i] * c4rhs[i] / c4scale
                    end
                    return c
                end
                function adj3of(lam)
                    local ad = zeros(I)
                    for r in 1:R3, i in 1:I
                        ad[i] += s3[r] * lam[r] * c3c[r][i]
                    end
                    return ad
                end
                function floorbound(k, v, h, ad, mu)
                    local s = xprof(k, v, h)
                    for a in 1:nA[v]
                        local bv = 0.0
                        for i in 1:I
                            local jj2 = yok(k, v, h, i, a)
                            jj2 == 0 && continue
                            local pv = prof[jj2] + ad[i] + s4[i] * mu[i] * w4v[jj2] / c4scale
                            if pv > bv; bv = pv; end
                        end
                        s += bv
                    end
                    return s
                end
                function pfill!(sx, lam, mu)
                    local ad = adj3of(lam)
                    local L = pricedconst(lam, mu)
                    for k in 1:K
                        local v = sx[1][k]; local h = sx[2][k]
                        L += xprof(k, v, h)
                        for a in 1:Amax
                            sx[3][k, a] = 0
                        end
                        for a in 1:nA[v]
                            local bi = 0; local bv = 1e-9
                            for i in 1:I
                                local jj2 = yok(k, v, h, i, a)
                                jj2 == 0 && continue
                                local pv = prof[jj2] + ad[i] + s4[i] * mu[i] * w4v[jj2] / c4scale
                                if pv > bv; bv = pv; bi = i; end
                            end
                            sx[3][k, a] = bi
                            if bi > 0; L += bv; end
                        end
                    end
                    recount!(sx)
                    return L
                end
                wlam = zeros(R3); wmu = zeros(I)
                function slotopt(fvi, fhi, thr, dl, niter)
                    local st1 = newstate(fvi, fhi)
                    local best = nothing; local bestv = -Inf; local bestL = Inf
                    local bl = zeros(R3); local bm = zeros(I)
                    local lam = zeros(R3); local mu = zeros(I)
                    local lastsig = Int[]
                    local complete = true
                    local alpha = (any(z -> z != 0.0, wlam) || any(z -> z != 0.0, wmu)) ? 0.4 : 1.0
                    for it in 0:niter
                        if time() > dl
                            complete = false; break
                        end
                        if it == 1
                            copyto!(lam, wlam); copyto!(mu, wmu)
                        end
                        local L = pfill!(st1, lam, mu)
                        if L < bestL
                            bestL = L; copyto!(bl, lam); copyto!(bm, mu)
                        end
                        if bestL <= thr + 1e-7
                            complete = false; break
                        end
                        local sig = copy(vec(st1[3]))
                        if sig != lastsig
                            lastsig = sig
                            local cand = copyst(st1)
                            if repair!(cand, allf, dl)
                                polish!(cand, allf, dl)
                                if feas(cand[4], cand[5])
                                    local p = stprofit(cand)
                                    if p > bestv + 1e-9
                                        best = cand; bestv = p
                                    end
                                end
                            end
                        end
                        bestv >= bestL - 1e-7 && break
                        if it >= 1
                            local gn = 0.0
                            local g3 = zeros(R3); local g4 = zeros(I)
                            for r in 1:R3
                                if s3[r] != 0.0
                                    g3[r] = s3[r] * (c3rhs[r] - c3val(r, st1[4])); gn += g3[r]^2
                                end
                            end
                            for i in 1:I
                                if s4[i] != 0.0
                                    g4[i] = s4[i] * (c4rhs[i] - st1[5][i]) / c4scale; gn += g4[i]^2
                                end
                            end
                            gn = sqrt(gn)
                            gn < 1e-12 && break
                            local step = alpha * Pscale / gn
                            for r in 1:R3
                                if s3[r] != 0.0; lam[r] = max(0.0, lam[r] + step * g3[r]); end
                            end
                            for i in 1:I
                                if s4[i] != 0.0; mu[i] = max(0.0, mu[i] + step * g4[i]); end
                            end
                            alpha *= 0.7
                        end
                    end
                    return (best, bestv, bestL, complete, bl, bm)
                end
                function checksym()
                    for k in 2:K, v in 1:V, h in 1:H
                        ((xidx[k, v, h] > 0) == (xidx[1, v, h] > 0)) || return false
                        xprof(k, v, h) == xprof(1, v, h) || return false
                        for q in 1:R7
                            c7c[q, k, v, h] == c7c[q, 1, v, h] || return false
                        end
                        for a in 1:Amax, i in 1:I
                            local j1 = yidx[1, v, h, i, a]; local jk = yidx[k, v, h, i, a]
                            ((j1 > 0) == (jk > 0)) || return false
                            if j1 > 0
                                (prof[j1] == prof[jk] && w4v[j1] == w4v[jk] && forbidden[j1] == forbidden[jk]) || return false
                            end
                        end
                    end
                    return true
                end
                sym = checksym()
                symflag = sym
                cache = Dict{Vector{Int},Any}()
                function cfgkey(fvi, fhi)
                    if sym
                        return sort!([(fvi[k] - 1) * H + fhi[k] for k in 1:K])
                    else
                        return vcat(fvi, fhi)
                    end
                end
                function evalcfg(fvi, fhi, thr, dl)
                    local key = cfgkey(fvi, fhi)
                    local e = get(cache, key, nothing)
                    if e !== nothing
                        if e[4] || e[3] <= thr + 1e-7
                            return e
                        end
                    end
                    nevals[] += 1
                    local res = slotopt(fvi, fhi, thr, dl, 12)
                    cache[key] = res
                    return res
                end
                g0 = fill(-Inf, K, V, H)
                gp = fill(-Inf, K, V, H)
                gpc = Ref(0.0)
                zI = zeros(I)
                for k in 1:K, v in 1:V, h in 1:H
                    xidx[k, v, h] > 0 || continue
                    g0[k, v, h] = floorbound(k, v, h, zI, zI)
                    gp[k, v, h] = g0[k, v, h]
                end
                function setprice!(lam, mu)
                    local ad = adj3of(lam)
                    for k in 1:K, v in 1:V, h in 1:H
                        xidx[k, v, h] > 0 || continue
                        gp[k, v, h] = floorbound(k, v, h, ad, mu)
                    end
                    gpc[] = pricedconst(lam, mu)
                    return nothing
                end
                function refine(sx, dl)
                    local s2 = copyst(sx)
                    polish!(s2, allf, dl)
                    local n = 0
                    while time() < dl && n < 50 && pairmove!(s2, dl)
                        n += 1
                        polish!(s2, allf, dl)
                    end
                    return s2
                end
                function move1(cur, curv, dl)
                    local fv1 = cur[1]; local fh1 = cur[2]
                    local b0 = 0.0; local bp = gpc[]
                    for k in 1:K
                        b0 += g0[k, fv1[k], fh1[k]]; bp += gp[k, fv1[k], fh1[k]]
                    end
                    local lst = Tuple{Float64,Int,Int,Int}[]
                    for k in 1:K, v in 1:V, h in 1:H
                        (v == fv1[k] && h == fh1[k]) && continue
                        xidx[k, v, h] == 0 && continue
                        local ub = min(b0 - g0[k, fv1[k], fh1[k]] + g0[k, v, h], bp - gp[k, fv1[k], fh1[k]] + gp[k, v, h])
                        ub > curv + 1e-7 || continue
                        c7ok_change(cur[6], k, fv1[k], fh1[k], v, h) || continue
                        push!(lst, (ub, k, v, h))
                    end
                    sort!(lst; by = first, rev = true)
                    local bres = nothing; local bv = curv
                    for e in lst
                        time() > dl && break
                        e[1] <= bv + 1e-7 && break
                        local fv2 = copy(fv1); local fh2 = copy(fh1)
                        fv2[e[2]] = e[3]; fh2[e[2]] = e[4]
                        local res = evalcfg(fv2, fh2, bv, dl)
                        if res[1] !== nothing && res[2] > bv + 1e-7
                            bres = res; bv = res[2]
                        end
                    end
                    return bres
                end
                function move2(cur, curv, dl, cap)
                    local fv1 = cur[1]; local fh1 = cur[2]
                    local b0 = 0.0; local bp = gpc[]
                    for k in 1:K
                        b0 += g0[k, fv1[k], fh1[k]]; bp += gp[k, fv1[k], fh1[k]]
                    end
                    local lst = Tuple{Float64,Int,Int,Int,Int,Int,Int}[]
                    for k1 in 1:K-1, k2 in k1+1:K
                        time() > dl && return nothing
                        local o0 = b0 - g0[k1, fv1[k1], fh1[k1]] - g0[k2, fv1[k2], fh1[k2]]
                        local op = bp - gp[k1, fv1[k1], fh1[k1]] - gp[k2, fv1[k2], fh1[k2]]
                        for v1 in 1:V, h1 in 1:H
                            (v1 == fv1[k1] && h1 == fh1[k1]) && continue
                            xidx[k1, v1, h1] == 0 && continue
                            for v2 in 1:V, h2 in 1:H
                                (v2 == fv1[k2] && h2 == fh1[k2]) && continue
                                xidx[k2, v2, h2] == 0 && continue
                                local ub = min(o0 + g0[k1, v1, h1] + g0[k2, v2, h2], op + gp[k1, v1, h1] + gp[k2, v2, h2])
                                ub > curv + 1e-7 || continue
                                c7ok_change2(cur[6], k1, fv1[k1], fh1[k1], v1, h1, k2, fv1[k2], fh1[k2], v2, h2) || continue
                                push!(lst, (ub, k1, v1, h1, k2, v2, h2))
                            end
                        end
                    end
                    sort!(lst; by = first, rev = true)
                    local cnt = 0
                    local seen = Set{Vector{Int}}()
                    for e in lst
                        time() > dl && break
                        e[1] <= curv + 1e-7 && break
                        local fv2 = copy(fv1); local fh2 = copy(fh1)
                        fv2[e[2]] = e[3]; fh2[e[2]] = e[4]; fv2[e[5]] = e[6]; fh2[e[5]] = e[7]
                        local key = cfgkey(fv2, fh2)
                        key in seen && continue
                        push!(seen, key)
                        cnt += 1
                        cnt > cap && break
                        local res = evalcfg(fv2, fh2, curv, dl)
                        if res[1] !== nothing && res[2] > curv + 1e-7
                            return res
                        end
                    end
                    return nothing
                end
                function accept(res, dl)
                    local s = refine(res[1], min(dl, time() + 0.25))
                    setprice!(res[5], res[6])
                    copyto!(wlam, res[5]); copyto!(wmu, res[6])
                    return (s, stprofit(s))
                end
                function localsearch(sx, sv, dl, cap2)
                    local cs = sx; local cv = sv
                    while time() < dl
                        local res = move1(cs, cv, dl)
                        if res === nothing
                            res = move2(cs, cv, dl, cap2)
                        end
                        res === nothing && break
                        local an = accept(res, dl)
                        if an[2] > cv + 1e-7
                            cs = an[1]; cv = an[2]
                        else
                            break
                        end
                    end
                    return (cs, cv)
                end
                seed = Ref{UInt64}(0x9E3779B97F4A7C15)
                function rnd(n)
                    seed[] = seed[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
                    return Int((seed[] >> 33) % UInt64(max(n, 1))) + 1
                end
                function kick(sx)
                    local fv1 = copy(sx[1]); local fh1 = copy(sx[2]); local c7v = copy(sx[6])
                    local nch = rnd(min(3, K))
                    for t in 1:nch
                        local k = rnd(K)
                        local opts = Tuple{Float64,Int,Int}[]
                        for v in 1:V, h in 1:H
                            (v == fv1[k] && h == fh1[k]) && continue
                            xidx[k, v, h] == 0 && continue
                            c7ok_change(c7v, k, fv1[k], fh1[k], v, h) || continue
                            push!(opts, (gp[k, v, h], v, h))
                        end
                        isempty(opts) && continue
                        local o = opts[1]
                        if rnd(2) == 1
                            sort!(opts; by = first, rev = true)
                            o = opts[rnd(min(length(opts), 8))]
                        else
                            o = opts[rnd(length(opts))]
                        end
                        for q in 1:R7
                            c7v[q] += c7c[q, k, o[2], o[3]] - c7c[q, k, fv1[k], fh1[k]]
                        end
                        fv1[k] = o[2]; fh1[k] = o[3]
                    end
                    return (fv1, fh1)
                end
                cA = refine(st, min(deadline, time() + 0.25))
                cur0 = cA; curv0 = stprofit(cA)
                r0 = evalcfg(st[1], st[2], -Inf, deadline)
                if r0[1] !== nothing
                    setprice!(r0[5], r0[6]); copyto!(wlam, r0[5]); copyto!(wmu, r0[6])
                    cB = refine(r0[1], min(deadline, time() + 0.25))
                    if stprofit(cB) > curv0 + 1e-7
                        cur0 = cB; curv0 = stprofit(cB)
                    end
                end
                ls1 = localsearch(cur0, curv0, deadline, 600)
                bestS = ls1[1]; bestV = ls1[2]
                walk = bestS
                stall = 0
                while time() < deadline
                    nkicks += 1
                    kk = kick(walk)
                    rk = evalcfg(kk[1], kk[2], -Inf, deadline)
                    if rk[1] === nothing
                        walk = bestS
                        continue
                    end
                    setprice!(rk[5], rk[6])
                    ls2 = localsearch(rk[1], rk[2], deadline, 120)
                    if ls2[2] > bestV + 1e-7
                        bestS = ls2[1]; bestV = ls2[2]; walk = bestS; stall = 0
                    else
                        stall += 1
                        if ls2[2] >= bestV - 0.003 * abs(bestV) && stall % 4 != 0
                            walk = ls2[1]
                        else
                            walk = bestS
                        end
                    end
                end
                fin = refine(bestS, min(harddl, time() + 1.0))
                if stprofit(fin) < bestV - 1e-9
                    fin = bestS
                end
                vals = to_vals(fin)
                newobj = 0.0
                for j in 1:nv
                    newobj += prof[j] * vals[j]
                end
                if newobj > baseobj + 1e-9 && c7ok(fin[6]) && feas(fin[4], fin[5]) && full_check(vals)
                    nd = Dict{String,Float64}()
                    for j in 1:nv
                        nd[vnames[j]] = vals[j]
                    end
                    result_vars = nd
                    improved = true
                    finalobj = newobj
                end
            end
        end
    catch
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => result_vars, "diagnostics" => Dict{String,Any}("improved" => improved, "evals" => nevals[], "kicks" => nkicks, "sym" => symflag, "base_obj" => sgn * baseobj, "final_obj" => sgn * finalobj))
end
