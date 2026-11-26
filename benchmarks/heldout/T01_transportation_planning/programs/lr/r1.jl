function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    tofl(v) = v isa Number ? Float64(v) : 0.0
    function vio(s::Int, a::Float64, b::Float64)
        if s == 1
            return a > b ? a - b : 0.0
        elseif s == 2
            return a < b ? b - a : 0.0
        end
        return abs(a - b)
    end
    function parse_model(lr)
        m = lr.original.model
        vn = lr.original.variable_names
        n = length(vn)
        vidx = Dict{String,Int}()
        for i in 1:n
            vidx[String(vn[i])] = i
        end
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        cost = zeros(n)
        try
            of = objective_function(m)
            for (v, c) in of.terms
                j = get(vidx, name(v), 0)
                if j > 0
                    cost[j] += sgn * Float64(c)
                end
            end
        catch
        end
        fixv = fill(Int8(-1), n)
        try
            for v in all_variables(m)
                j = get(vidx, name(v), 0)
                j == 0 && continue
                if is_fixed(v)
                    fixv[j] = fix_value(v) > 0.5 ? Int8(1) : Int8(0)
                elseif has_lower_bound(v) && lower_bound(v) > 0.5
                    fixv[j] = Int8(1)
                elseif has_upper_bound(v) && upper_bound(v) < 0.5
                    fixv[j] = Int8(0)
                end
            end
        catch
        end
        rt = Vector{Vector{Tuple{Int,Float64}}}()
        rs = Int[]; rb = Float64[]; rn = String[]
        for (F, S) in list_of_constraint_types(m)
            F <: GenericAffExpr || continue
            for cref in all_constraints(m, F, S)
                obj = constraint_object(cref)
                f = obj.func; st = obj.set
                cst = Float64(f.constant)
                tl = Tuple{Int,Float64}[]
                for (v, c) in f.terms
                    j = get(vidx, name(v), 0)
                    if j > 0 && c != 0
                        push!(tl, (j, Float64(c)))
                    end
                end
                nmc = ""
                try
                    nmc = String(name(cref))
                catch
                    nmc = ""
                end
                if st isa MOI.LessThan
                    push!(rt, tl); push!(rs, 1); push!(rb, Float64(st.upper) - cst); push!(rn, nmc)
                elseif st isa MOI.GreaterThan
                    push!(rt, tl); push!(rs, 2); push!(rb, Float64(st.lower) - cst); push!(rn, nmc)
                elseif st isa MOI.EqualTo
                    push!(rt, tl); push!(rs, 3); push!(rb, Float64(st.value) - cst); push!(rn, nmc)
                elseif st isa MOI.Interval
                    push!(rt, tl); push!(rs, 2); push!(rb, Float64(st.lower) - cst); push!(rn, nmc)
                    push!(rt, tl); push!(rs, 1); push!(rb, Float64(st.upper) - cst); push!(rn, nmc)
                end
            end
        end
        par = collect(1:n)
        function fnd(i)
            while par[i] != i
                par[i] = par[par[i]]
                i = par[i]
            end
            return i
        end
        R0 = length(rt)
        islink = falses(R0)
        for r in 1:R0
            if rs[r] == 3 && length(rt[r]) == 2 && abs(rb[r]) < 1e-12
                a, ca = rt[r][1]; b, cb = rt[r][2]
                if abs(ca + cb) < 1e-12
                    islink[r] = true
                    ra = fnd(a); rb2 = fnd(b)
                    if ra != rb2
                        par[ra] = rb2
                    end
                end
            end
        end
        cid = zeros(Int, n)
        ncl = 0
        for i in 1:n
            r = fnd(i)
            if cid[r] == 0
                ncl += 1
                cid[r] = ncl
            end
        end
        comp = zeros(Int, n)
        for i in 1:n
            comp[i] = cid[fnd(i)]
        end
        cvars = [Int[] for _ in 1:ncl]
        for i in 1:n
            push!(cvars[comp[i]], i)
        end
        ccost = zeros(ncl)
        cfix = fill(Int8(-1), ncl)
        for i in 1:n
            ccost[comp[i]] += cost[i]
            if fixv[i] >= 0
                cfix[comp[i]] = fixv[i]
            end
        end
        rcomp = Vector{Vector{Int}}(); rcoef = Vector{Vector{Float64}}()
        rsense = Int[]; rrhs = Float64[]; rname = String[]
        scratch = zeros(ncl); mark = zeros(Int, ncl)
        stamp = 0
        for r in 1:R0
            islink[r] && continue
            stamp += 1
            lst = Int[]
            for (j, c) in rt[r]
                k = comp[j]
                if mark[k] != stamp
                    mark[k] = stamp; scratch[k] = 0.0; push!(lst, k)
                end
                scratch[k] += c
            end
            cl = Int[]; co = Float64[]
            for k in lst
                if abs(scratch[k]) > 1e-12
                    push!(cl, k); push!(co, scratch[k])
                end
            end
            push!(rcomp, cl); push!(rcoef, co); push!(rsense, rs[r]); push!(rrhs, rb[r]); push!(rname, rn[r])
        end
        RL = length(rsense)
        ccrows = [Int[] for _ in 1:ncl]; cccoef = [Float64[] for _ in 1:ncl]
        for r in 1:RL
            for k in eachindex(rcomp[r])
                push!(ccrows[rcomp[r][k]], r); push!(cccoef[rcomp[r][k]], rcoef[r][k])
            end
        end
        relnames = Set{String}()
        try
            for rec in lr.relaxed_data
                push!(relnames, string(rec.name))
            end
        catch
        end
        isconf = falses(RL)
        rowidx = Dict{String,Int}()
        for r in 1:RL
            if !isempty(rname[r])
                rowidx[rname[r]] = r
                if (rname[r] in relnames || startswith(rname[r], "c3_")) && rsense[r] == 1
                    isconf[r] = true
                end
            end
        end
        if !any(isconf)
            for r in 1:RL
                if rsense[r] == 1 && abs(rrhs[r] - 1.0) < 1e-9 && length(rcoef[r]) >= 2 && all(c -> abs(c - 1.0) < 1e-9, rcoef[r])
                    isconf[r] = true
                end
            end
        end
        return (n=n, nc=ncl, vn=vn, vidx=vidx, comp=comp, cvars=cvars, ccost=ccost, cfix=cfix, rcomp=rcomp, rcoef=rcoef, rsense=rsense, rrhs=rrhs, R=RL, ccrows=ccrows, cccoef=cccoef, isconf=isconf, rowidx=rowidx)
    end
    function compute_act(P, x)
        act = zeros(P.R)
        for r in 1:P.R
            s = 0.0
            cl = P.rcomp[r]; co = P.rcoef[r]
            for k in eachindex(cl)
                if x[cl[k]]
                    s += co[k]
                end
            end
            act[r] = s
        end
        return act
    end
    function is_feas(P, act)
        for r in 1:P.R
            if vio(P.rsense[r], act[r], P.rrhs[r]) > 1e-6
                return false
            end
        end
        return true
    end
    function totviol(P, act)
        s = 0.0
        for r in 1:P.R
            s += vio(P.rsense[r], act[r], P.rrhs[r])
        end
        return s
    end
    function flip!(P, x, act, c)
        sg = x[c] ? -1.0 : 1.0
        rows = P.ccrows[c]; co = P.cccoef[c]
        for t in eachindex(rows)
            act[rows[t]] += sg * co[t]
        end
        x[c] = !x[c]
        return nothing
    end
    function costof(P, x)
        s = 0.0
        for c in 1:P.nc
            if x[c]
                s += P.ccost[c]
            end
        end
        return s
    end
    function greedy_add!(P, x, act, cands)
        for c in cands
            (x[c] || P.cfix[c] >= 0) && continue
            ok = true
            rows = P.ccrows[c]; cc = P.cccoef[c]
            for t in eachindex(rows)
                rr = rows[t]
                if P.rsense[rr] == 1 && cc[t] > 0 && act[rr] + cc[t] > P.rrhs[rr] + 1e-6
                    ok = false
                    break
                end
            end
            if ok
                flip!(P, x, act, c)
            end
        end
        return nothing
    end
    function repair!(P, x, act, w, cvec, cs, dline, maxit)
        RL = P.R
        tabu = zeros(Int, P.nc)
        it = 0
        while true
            br = 0; bv = 0.0
            for r in 1:RL
                v = vio(P.rsense[r], act[r], P.rrhs[r])
                if v > 1e-6
                    sc = w[r] * v
                    if sc > bv
                        bv = sc; br = r
                    end
                end
            end
            br == 0 && return true
            it += 1
            if it > maxit || (it % 16 == 0 && time() > dline)
                return false
            end
            w[br] += 1.0
            vr = vio(P.rsense[br], act[br], P.rrhs[br])
            bc = 0; bs = Inf
            cl = P.rcomp[br]; co = P.rcoef[br]
            for k in eachindex(cl)
                c = cl[k]
                P.cfix[c] >= 0 && continue
                d = x[c] ? -co[k] : co[k]
                vio(P.rsense[br], act[br] + d, P.rrhs[br]) < vr - 1e-9 || continue
                sg = x[c] ? -1.0 : 1.0
                sc = 0.0
                rows = P.ccrows[c]; cc = P.cccoef[c]
                for t in eachindex(rows)
                    rr = rows[t]
                    a0 = act[rr]; a1 = a0 + sg * cc[t]
                    ov = vio(P.rsense[rr], a0, P.rrhs[rr]); nv = vio(P.rsense[rr], a1, P.rrhs[rr])
                    if P.isconf[rr] && ov <= 1e-6 && nv > 1e-6
                        sc += 1000.0
                    end
                    sc += w[rr] * (nv - ov)
                end
                sc += 0.2 * clamp(sg * cvec[c] / cs, -5.0, 5.0)
                if tabu[c] > it
                    sc += 1e5
                end
                if sc < bs
                    bs = sc; bc = c
                end
            end
            if bc == 0
                w[br] += 5.0
                continue
            end
            flip!(P, x, act, bc)
            tabu[bc] = it + 5
        end
    end
    function comp_vals(P, d)
        v = zeros(P.nc)
        d isa AbstractDict || return v
        for (k, val) in d
            j = get(P.vidx, string(k), 0)
            j == 0 && continue
            v[P.comp[j]] += tofl(val)
        end
        for c in 1:P.nc
            v[c] /= length(P.cvars[c])
        end
        return v
    end
    function lag_cost(P, rd, lr)
        rcl = copy(P.ccost)
        dv = get(rd, "dual_variables", nothing)
        dv isa AbstractVector || return rcl
        rel = Any[]
        try
            rel = collect(lr.relaxed_data)
        catch
            return rcl
        end
        for q in 1:min(length(rel), length(dv))
            lam = tofl(dv[q])
            lam == 0.0 && continue
            r = 0
            try
                r = get(P.rowidx, string(rel[q].name), 0)
            catch
                r = 0
            end
            r == 0 && continue
            s = P.rsense[r] == 2 ? -1.0 : 1.0
            cl = P.rcomp[r]; co = P.rcoef[r]
            for k in eachindex(cl)
                rcl[cl[k]] += s * lam * co[k]
            end
        end
        return rcl
    end
    function absmean(v)
        s = 0.0; k = 0
        for a in v
            if abs(a) > 1e-12
                s += abs(a); k += 1
            end
        end
        return k > 0 ? s / k : 1.0
    end
    function drop_conflicts!(P, x, act, pr)
        for r in 1:P.R
            P.isconf[r] || continue
            vio(P.rsense[r], act[r], P.rrhs[r]) > 1e-6 || continue
            cl = P.rcomp[r]; co = P.rcoef[r]
            sel = Int[]
            for k in eachindex(cl)
                if x[cl[k]] && P.cfix[cl[k]] < 0 && co[k] > 0
                    push!(sel, cl[k])
                end
            end
            sort!(sel, by = c -> (pr[c], c))
            for c in sel
                vio(P.rsense[r], act[r], P.rrhs[r]) > 1e-6 || break
                flip!(P, x, act, c)
            end
        end
        return nothing
    end

    P = parse_model(lr)
    NCm = P.nc; RRm = P.R
    rcm = lag_cost(P, raw_data, lr)
    rcsm = absmean(rcm)
    lrsol = comp_vals(P, get(raw_data, "variables", nothing))
    apm = get(raw_data, "aggregate_primal", nothing)
    aggm = copy(lrsol)
    if apm isa AbstractDict && get(apm, "variables", nothing) isa AbstractDict
        aggm = comp_vals(P, apm["variables"])
    end
    itdicts = Any[]
    itsraw = get(raw_data, "iterates", nothing)
    if itsraw isa AbstractVector
        for itm in itsraw
            if itm isa AbstractDict
                vv = get(itm, "variables", nothing)
                if vv isa AbstractDict
                    push!(itdicts, vv)
                end
            end
        end
    end
    nI = length(itdicts)
    Kw = min(50, nI)
    freq = zeros(NCm)
    if Kw > 0
        for q in (nI - Kw + 1):nI
            cvq = comp_vals(P, itdicts[q])
            for c in 1:NCm
                if cvq[c] >= 0.5
                    freq[c] += 1.0
                end
            end
        end
        freq ./= Kw
    else
        for c in 1:NCm
            freq[c] = lrsol[c] >= 0.5 ? 1.0 : 0.0
        end
    end
    wvm = 0.5 .* aggm .+ 0.5 .* freq
    priom = [wvm[c] - 0.1 * clamp(rcm[c] / rcsm, -5.0, 5.0) for c in 1:NCm]
    desirable = [(wvm[c] >= 0.5) || (rcm[c] < 0 && wvm[c] >= 0.2) for c in 1:NCm]
    orderm = sort(collect(1:NCm), by = c -> (-priom[c], c))

    bestx = fill(false, NCm); bestcost = Inf; phase = "none"
    infx = fill(false, NCm); infv = Inf

    x1 = fill(false, NCm)
    for c in 1:NCm
        if P.cfix[c] == 1
            x1[c] = true
        end
    end
    a1 = compute_act(P, x1)
    candm = [c for c in orderm if desirable[c]]
    greedy_add!(P, x1, a1, candm)
    repair!(P, x1, a1, ones(RRm), rcm, rcsm, t0 + 0.22 * budget, typemax(Int))
    a1 = compute_act(P, x1)
    if is_feas(P, a1)
        bestx = copy(x1); bestcost = costof(P, x1); phase = "greedy"
    else
        tv1 = totviol(P, a1)
        if tv1 < infv
            infv = tv1; infx = copy(x1)
        end
    end

    hard = t0 + 0.8 * budget
    sidx = 0
    while true
        if sidx > 0 && (bestcost < Inf || time() > hard)
            break
        end
        if time() > hard
            break
        end
        svv = lrsol
        if sidx == 0
            svv = lrsol
        elseif sidx <= nI
            svv = comp_vals(P, itdicts[nI - sidx + 1])
        elseif sidx == nI + 1
            svv = aggm
        else
            break
        end
        x2 = [svv[c] >= 0.5 for c in 1:NCm]
        for c in 1:NCm
            if P.cfix[c] >= 0
                x2[c] = P.cfix[c] == 1
            end
        end
        a2 = compute_act(P, x2)
        drop_conflicts!(P, x2, a2, priom)
        dlm = bestcost < Inf ? t0 + 0.3 * budget : (sidx == 0 ? t0 + 0.55 * budget : min(hard, time() + max(0.5, 0.08 * budget)))
        repair!(P, x2, a2, ones(RRm), rcm, rcsm, dlm, typemax(Int))
        a2 = compute_act(P, x2)
        if is_feas(P, a2)
            ccv = costof(P, x2)
            if ccv < bestcost
                bestcost = ccv; bestx = copy(x2); phase = sidx == 0 ? "lr_fallback" : "iterate_fallback"
            end
        else
            tv2 = totviol(P, a2)
            if tv2 < infv
                infv = tv2; infx = copy(x2)
            end
        end
        sidx += 1
    end
    xf = bestcost < Inf ? bestx : infx
    varsm = Dict{String,Float64}()
    for i in 1:P.n
        varsm[String(P.vn[i])] = xf[P.comp[i]] ? 1.0 : 0.0
    end
    diagm = Dict{String,Any}("phase" => phase, "feasible" => bestcost < Inf, "cost" => (bestcost < Inf ? bestcost : -1.0), "n_comp" => NCm, "rows" => RRm, "time" => time() - t0)
    return Dict{String,Any}("method" => "agent_generated", "variables" => varsm, "diagnostics" => diagm)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 10.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    catch
        budget = 10.0
    end
    deadline = t0 + 0.93 * budget - 0.1
    tofl(v) = v isa Number ? Float64(v) : 0.0
    vnames = lr.original.variable_names
    passvars = Dict{String,Float64}()
    for nmv in vnames
        passvars[String(nmv)] = tofl(get(feasible_solution, String(nmv), 0.0))
    end
    passthrough = Dict{String,Any}("method" => "agent_generated", "variables" => passvars, "diagnostics" => Dict{String,Any}("improved" => false))
    function vio(s::Int, a::Float64, b::Float64)
        if s == 1
            return a > b ? a - b : 0.0
        elseif s == 2
            return a < b ? b - a : 0.0
        end
        return abs(a - b)
    end
    function parse_model(lr)
        m = lr.original.model
        vn = lr.original.variable_names
        n = length(vn)
        vidx = Dict{String,Int}()
        for i in 1:n
            vidx[String(vn[i])] = i
        end
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        cost = zeros(n)
        try
            of = objective_function(m)
            for (v, c) in of.terms
                j = get(vidx, name(v), 0)
                if j > 0
                    cost[j] += sgn * Float64(c)
                end
            end
        catch
        end
        fixv = fill(Int8(-1), n)
        try
            for v in all_variables(m)
                j = get(vidx, name(v), 0)
                j == 0 && continue
                if is_fixed(v)
                    fixv[j] = fix_value(v) > 0.5 ? Int8(1) : Int8(0)
                elseif has_lower_bound(v) && lower_bound(v) > 0.5
                    fixv[j] = Int8(1)
                elseif has_upper_bound(v) && upper_bound(v) < 0.5
                    fixv[j] = Int8(0)
                end
            end
        catch
        end
        rt = Vector{Vector{Tuple{Int,Float64}}}()
        rs = Int[]; rb = Float64[]; rn = String[]
        for (F, S) in list_of_constraint_types(m)
            F <: GenericAffExpr || continue
            for cref in all_constraints(m, F, S)
                obj = constraint_object(cref)
                f = obj.func; st = obj.set
                cst = Float64(f.constant)
                tl = Tuple{Int,Float64}[]
                for (v, c) in f.terms
                    j = get(vidx, name(v), 0)
                    if j > 0 && c != 0
                        push!(tl, (j, Float64(c)))
                    end
                end
                nmc = ""
                try
                    nmc = String(name(cref))
                catch
                    nmc = ""
                end
                if st isa MOI.LessThan
                    push!(rt, tl); push!(rs, 1); push!(rb, Float64(st.upper) - cst); push!(rn, nmc)
                elseif st isa MOI.GreaterThan
                    push!(rt, tl); push!(rs, 2); push!(rb, Float64(st.lower) - cst); push!(rn, nmc)
                elseif st isa MOI.EqualTo
                    push!(rt, tl); push!(rs, 3); push!(rb, Float64(st.value) - cst); push!(rn, nmc)
                elseif st isa MOI.Interval
                    push!(rt, tl); push!(rs, 2); push!(rb, Float64(st.lower) - cst); push!(rn, nmc)
                    push!(rt, tl); push!(rs, 1); push!(rb, Float64(st.upper) - cst); push!(rn, nmc)
                end
            end
        end
        par = collect(1:n)
        function fnd(i)
            while par[i] != i
                par[i] = par[par[i]]
                i = par[i]
            end
            return i
        end
        R0 = length(rt)
        islink = falses(R0)
        for r in 1:R0
            if rs[r] == 3 && length(rt[r]) == 2 && abs(rb[r]) < 1e-12
                a, ca = rt[r][1]; b, cb = rt[r][2]
                if abs(ca + cb) < 1e-12
                    islink[r] = true
                    ra = fnd(a); rb2 = fnd(b)
                    if ra != rb2
                        par[ra] = rb2
                    end
                end
            end
        end
        cid = zeros(Int, n)
        ncl = 0
        for i in 1:n
            r = fnd(i)
            if cid[r] == 0
                ncl += 1
                cid[r] = ncl
            end
        end
        comp = zeros(Int, n)
        for i in 1:n
            comp[i] = cid[fnd(i)]
        end
        cvars = [Int[] for _ in 1:ncl]
        for i in 1:n
            push!(cvars[comp[i]], i)
        end
        ccost = zeros(ncl)
        cfix = fill(Int8(-1), ncl)
        for i in 1:n
            ccost[comp[i]] += cost[i]
            if fixv[i] >= 0
                cfix[comp[i]] = fixv[i]
            end
        end
        rcomp = Vector{Vector{Int}}(); rcoef = Vector{Vector{Float64}}()
        rsense = Int[]; rrhs = Float64[]; rname = String[]
        scratch = zeros(ncl); mark = zeros(Int, ncl)
        stamp = 0
        for r in 1:R0
            islink[r] && continue
            stamp += 1
            lst = Int[]
            for (j, c) in rt[r]
                k = comp[j]
                if mark[k] != stamp
                    mark[k] = stamp; scratch[k] = 0.0; push!(lst, k)
                end
                scratch[k] += c
            end
            cl = Int[]; co = Float64[]
            for k in lst
                if abs(scratch[k]) > 1e-12
                    push!(cl, k); push!(co, scratch[k])
                end
            end
            push!(rcomp, cl); push!(rcoef, co); push!(rsense, rs[r]); push!(rrhs, rb[r]); push!(rname, rn[r])
        end
        RL = length(rsense)
        ccrows = [Int[] for _ in 1:ncl]; cccoef = [Float64[] for _ in 1:ncl]
        for r in 1:RL
            for k in eachindex(rcomp[r])
                push!(ccrows[rcomp[r][k]], r); push!(cccoef[rcomp[r][k]], rcoef[r][k])
            end
        end
        relnames = Set{String}()
        try
            for rec in lr.relaxed_data
                push!(relnames, string(rec.name))
            end
        catch
        end
        isconf = falses(RL)
        rowidx = Dict{String,Int}()
        for r in 1:RL
            if !isempty(rname[r])
                rowidx[rname[r]] = r
                if (rname[r] in relnames || startswith(rname[r], "c3_")) && rsense[r] == 1
                    isconf[r] = true
                end
            end
        end
        if !any(isconf)
            for r in 1:RL
                if rsense[r] == 1 && abs(rrhs[r] - 1.0) < 1e-9 && length(rcoef[r]) >= 2 && all(c -> abs(c - 1.0) < 1e-9, rcoef[r])
                    isconf[r] = true
                end
            end
        end
        return (n=n, nc=ncl, vn=vn, vidx=vidx, comp=comp, cvars=cvars, ccost=ccost, cfix=cfix, rcomp=rcomp, rcoef=rcoef, rsense=rsense, rrhs=rrhs, R=RL, ccrows=ccrows, cccoef=cccoef, isconf=isconf, rowidx=rowidx)
    end
    function compute_act(P, x)
        act = zeros(P.R)
        for r in 1:P.R
            s = 0.0
            cl = P.rcomp[r]; co = P.rcoef[r]
            for k in eachindex(cl)
                if x[cl[k]]
                    s += co[k]
                end
            end
            act[r] = s
        end
        return act
    end
    function is_feas(P, act)
        for r in 1:P.R
            if vio(P.rsense[r], act[r], P.rrhs[r]) > 1e-6
                return false
            end
        end
        return true
    end
    function flip!(P, x, act, c)
        sg = x[c] ? -1.0 : 1.0
        rows = P.ccrows[c]; co = P.cccoef[c]
        for t in eachindex(rows)
            act[rows[t]] += sg * co[t]
        end
        x[c] = !x[c]
        return nothing
    end
    function costof(P, x)
        s = 0.0
        for c in 1:P.nc
            if x[c]
                s += P.ccost[c]
            end
        end
        return s
    end
    function rows_ok(P, act, c)
        for rr in P.ccrows[c]
            if vio(P.rsense[rr], act[rr], P.rrhs[rr]) > 1e-6
                return false
            end
        end
        return true
    end
    function flip_ok(P, x, act, c)
        sg = x[c] ? -1.0 : 1.0
        rows = P.ccrows[c]; cc = P.cccoef[c]
        for t in eachindex(rows)
            rr = rows[t]
            if vio(P.rsense[rr], act[rr] + sg * cc[t], P.rrhs[rr]) > 1e-6
                return false
            end
        end
        return true
    end
    function greedy_add!(P, x, act, cands)
        for c in cands
            (x[c] || P.cfix[c] >= 0) && continue
            ok = true
            rows = P.ccrows[c]; cc = P.cccoef[c]
            for t in eachindex(rows)
                rr = rows[t]
                if P.rsense[rr] == 1 && cc[t] > 0 && act[rr] + cc[t] > P.rrhs[rr] + 1e-6
                    ok = false
                    break
                end
            end
            if ok
                flip!(P, x, act, c)
            end
        end
        return nothing
    end
    function repair!(P, x, act, w, cvec, cs, dline, maxit)
        RL = P.R
        tabu = zeros(Int, P.nc)
        it = 0
        while true
            br = 0; bv = 0.0
            for r in 1:RL
                v = vio(P.rsense[r], act[r], P.rrhs[r])
                if v > 1e-6
                    sc = w[r] * v
                    if sc > bv
                        bv = sc; br = r
                    end
                end
            end
            br == 0 && return true
            it += 1
            if it > maxit || (it % 16 == 0 && time() > dline)
                return false
            end
            w[br] += 1.0
            vr = vio(P.rsense[br], act[br], P.rrhs[br])
            bc = 0; bs = Inf
            cl = P.rcomp[br]; co = P.rcoef[br]
            for k in eachindex(cl)
                c = cl[k]
                P.cfix[c] >= 0 && continue
                d = x[c] ? -co[k] : co[k]
                vio(P.rsense[br], act[br] + d, P.rrhs[br]) < vr - 1e-9 || continue
                sg = x[c] ? -1.0 : 1.0
                sc = 0.0
                rows = P.ccrows[c]; cc = P.cccoef[c]
                for t in eachindex(rows)
                    rr = rows[t]
                    a0 = act[rr]; a1 = a0 + sg * cc[t]
                    ov = vio(P.rsense[rr], a0, P.rrhs[rr]); nv = vio(P.rsense[rr], a1, P.rrhs[rr])
                    if P.isconf[rr] && ov <= 1e-6 && nv > 1e-6
                        sc += 1000.0
                    end
                    sc += w[rr] * (nv - ov)
                end
                sc += 0.2 * clamp(sg * cvec[c] / cs, -5.0, 5.0)
                if tabu[c] > it
                    sc += 1e5
                end
                if sc < bs
                    bs = sc; bc = c
                end
            end
            if bc == 0
                w[br] += 5.0
                continue
            end
            flip!(P, x, act, bc)
            tabu[bc] = it + 5
        end
    end
    function comp_vals(P, d)
        v = zeros(P.nc)
        d isa AbstractDict || return v
        for (k, val) in d
            j = get(P.vidx, string(k), 0)
            j == 0 && continue
            v[P.comp[j]] += tofl(val)
        end
        for c in 1:P.nc
            v[c] /= length(P.cvars[c])
        end
        return v
    end
    function lag_cost(P, rd, lr)
        rcl = copy(P.ccost)
        dv = get(rd, "dual_variables", nothing)
        dv isa AbstractVector || return rcl
        rel = Any[]
        try
            rel = collect(lr.relaxed_data)
        catch
            return rcl
        end
        for q in 1:min(length(rel), length(dv))
            lam = tofl(dv[q])
            lam == 0.0 && continue
            r = 0
            try
                r = get(P.rowidx, string(rel[q].name), 0)
            catch
                r = 0
            end
            r == 0 && continue
            s = P.rsense[r] == 2 ? -1.0 : 1.0
            cl = P.rcomp[r]; co = P.rcoef[r]
            for k in eachindex(cl)
                rcl[cl[k]] += s * lam * co[k]
            end
        end
        return rcl
    end
    function absmean(v)
        s = 0.0; k = 0
        for a in v
            if abs(a) > 1e-12
                s += abs(a); k += 1
            end
        end
        return k > 0 ? s / k : 1.0
    end
    function descent!(P, x, act, dline)
        improved = true; passes = 0
        while improved && passes < 50 && time() < dline
            improved = false; passes += 1
            for c in 1:P.nc
                P.cfix[c] >= 0 && continue
                dc = x[c] ? -P.ccost[c] : P.ccost[c]
                dc < -1e-9 || continue
                if flip_ok(P, x, act, c)
                    flip!(P, x, act, c)
                    improved = true
                end
            end
            for r in 1:P.R
                P.isconf[r] || continue
                cl = P.rcomp[r]
                for k in eachindex(cl)
                    s = cl[k]
                    (x[s] && P.cfix[s] < 0) || continue
                    for k2 in eachindex(cl)
                        c2 = cl[k2]
                        (x[c2] || P.cfix[c2] >= 0) && continue
                        P.ccost[c2] - P.ccost[s] < -1e-9 || continue
                        flip!(P, x, act, s); flip!(P, x, act, c2)
                        if rows_ok(P, act, s) && rows_ok(P, act, c2)
                            improved = true
                            break
                        else
                            flip!(P, x, act, c2); flip!(P, x, act, s)
                        end
                    end
                end
            end
        end
        return nothing
    end
    function eject!(P, x, act, dline, maxlen3)
        nc = P.nc
        nacc = 0; passes = 0; improved = true
        brk = Int[]; b3 = Int[]
        while improved && passes < 40 && time() < dline
            improved = false; passes += 1
            for c in 1:nc
                if (c & 31) == 0 && time() > dline
                    return nacc
                end
                P.cfix[c] >= 0 && continue
                dc = x[c] ? -P.ccost[c] : P.ccost[c]
                dc < -1e-9 || continue
                flip!(P, x, act, c)
                empty!(brk)
                for rr in P.ccrows[c]
                    if vio(P.rsense[rr], act[rr], P.rrhs[rr]) > 1e-6
                        push!(brk, rr)
                    end
                end
                if isempty(brk)
                    improved = true; nacc += 1
                    continue
                end
                if length(brk) > 2
                    flip!(P, x, act, c)
                    continue
                end
                done = false
                r = brk[1]
                vr = vio(P.rsense[r], act[r], P.rrhs[r])
                cl = P.rcomp[r]; co = P.rcoef[r]
                for k in eachindex(cl)
                    c2 = cl[k]
                    (c2 == c || P.cfix[c2] >= 0) && continue
                    d2 = x[c2] ? -co[k] : co[k]
                    vio(P.rsense[r], act[r] + d2, P.rrhs[r]) < vr - 1e-9 || continue
                    dc2 = x[c2] ? -P.ccost[c2] : P.ccost[c2]
                    flip!(P, x, act, c2)
                    if dc + dc2 < -1e-9 && rows_ok(P, act, c) && rows_ok(P, act, c2)
                        done = true
                        break
                    end
                    empty!(b3)
                    for rr in P.ccrows[c]
                        if vio(P.rsense[rr], act[rr], P.rrhs[rr]) > 1e-6 && !(rr in b3)
                            push!(b3, rr)
                        end
                    end
                    for rr in P.ccrows[c2]
                        if vio(P.rsense[rr], act[rr], P.rrhs[rr]) > 1e-6 && !(rr in b3)
                            push!(b3, rr)
                        end
                    end
                    if length(b3) == 1 && length(P.rcomp[b3[1]]) <= maxlen3
                        r3 = b3[1]
                        v3 = vio(P.rsense[r3], act[r3], P.rrhs[r3])
                        cl3 = P.rcomp[r3]; co3 = P.rcoef[r3]
                        for k3 in eachindex(cl3)
                            c3 = cl3[k3]
                            (c3 == c || c3 == c2 || P.cfix[c3] >= 0) && continue
                            dc3 = x[c3] ? -P.ccost[c3] : P.ccost[c3]
                            dc + dc2 + dc3 < -1e-9 || continue
                            d3 = x[c3] ? -co3[k3] : co3[k3]
                            vio(P.rsense[r3], act[r3] + d3, P.rrhs[r3]) < v3 - 1e-9 || continue
                            flip!(P, x, act, c3)
                            if rows_ok(P, act, c) && rows_ok(P, act, c2) && rows_ok(P, act, c3)
                                done = true
                                break
                            end
                            flip!(P, x, act, c3)
                        end
                    end
                    done && break
                    flip!(P, x, act, c2)
                end
                if done
                    improved = true; nacc += 1
                else
                    flip!(P, x, act, c)
                end
            end
        end
        return nacc
    end
    function polish!(P, x, act, dline)
        xs = copy(x)
        c0 = costof(P, x)
        descent!(P, x, act, dline)
        eject!(P, x, act, dline, 64)
        descent!(P, x, act, dline)
        a2 = compute_act(P, x)
        if is_feas(P, a2) && costof(P, x) <= c0 + 1e-9
            return a2
        end
        copyto!(x, xs)
        return compute_act(P, x)
    end
    function vdelta(P, x, act, viol, w, c)
        sg = x[c] ? -1.0 : 1.0
        s = 0.0
        rows = P.ccrows[c]; cc = P.cccoef[c]
        for t in eachindex(rows)
            rr = rows[t]
            s += w[rr] * (vio(P.rsense[rr], act[rr] + sg * cc[t], P.rrhs[rr]) - viol[rr])
        end
        return s
    end
    function oflip!(P, x, act, viol, vlist, vpos, c)
        sg = x[c] ? -1.0 : 1.0
        rows = P.ccrows[c]; cc = P.cccoef[c]
        for t in eachindex(rows)
            rr = rows[t]
            act[rr] += sg * cc[t]
            nv = vio(P.rsense[rr], act[rr], P.rrhs[rr])
            was = viol[rr] > 1e-6; now = nv > 1e-6
            viol[rr] = nv
            if now && !was
                push!(vlist, rr); vpos[rr] = length(vlist)
            elseif was && !now
                p = vpos[rr]; lz = vlist[end]
                vlist[p] = lz; vpos[lz] = p
                pop!(vlist); vpos[rr] = 0
            end
        end
        x[c] = !x[c]
        return nothing
    end
    function rebuild_viol!(P, act, viol, vlist, vpos)
        empty!(vlist); fill!(vpos, 0)
        for r in 1:P.R
            viol[r] = vio(P.rsense[r], act[r], P.rrhs[r])
            if viol[r] > 1e-6
                push!(vlist, r); vpos[r] = length(vlist)
            end
        end
        return nothing
    end
    function owls(P, xstart, incx, incc, dline, cs, stall, attr, off)
        nc = P.nc; R = P.R
        x = copy(xstart)
        act = compute_act(P, x)
        w = ones(R)
        viol = zeros(R); vpos = zeros(Int, R); vlist = Int[]
        rebuild_viol!(P, act, viol, vlist, vpos)
        curc = costof(P, x)
        bestx = copy(incx); bestc = incc
        tabu = zeros(Int, nc)
        stp = 0; lastimp = 0; nbest = 0; nrest = 0; lastpol = 0
        na = length(attr)
        while true
            stp += 1
            if (stp & 63) == 0 && time() > dline
                break
            end
            dorest = false
            if isempty(vlist)
                if curc < bestc - 1e-9
                    if is_feas(P, compute_act(P, x))
                        bestc = curc; bestx = copy(x); nbest += 1
                    end
                    lastimp = stp
                end
                bc = 0; bs = Inf
                for c in 1:nc
                    (P.cfix[c] >= 0 || tabu[c] > stp) && continue
                    dc = x[c] ? -P.ccost[c] : P.ccost[c]
                    dc < -1e-9 || continue
                    sc = vdelta(P, x, act, viol, w, c) + dc / cs
                    if sc < bs
                        bs = sc; bc = c
                    end
                end
                if bc == 0
                    dorest = true
                else
                    curc += x[bc] ? -P.ccost[bc] : P.ccost[bc]
                    oflip!(P, x, act, viol, vlist, vpos, bc)
                    tabu[bc] = stp + 10 + (bc % 7)
                end
            else
                nv = length(vlist)
                bc = 0; bs = Inf; tc = 0; ts = Inf
                for q in 0:(min(nv, 3) - 1)
                    r = vlist[((stp + q) % nv) + 1]
                    cl = P.rcomp[r]; co = P.rcoef[r]
                    for k in eachindex(cl)
                        c = cl[k]
                        P.cfix[c] >= 0 && continue
                        d = x[c] ? -co[k] : co[k]
                        vio(P.rsense[r], act[r] + d, P.rrhs[r]) < viol[r] - 1e-9 || continue
                        dc = x[c] ? -P.ccost[c] : P.ccost[c]
                        sc = vdelta(P, x, act, viol, w, c) + dc / cs
                        if tabu[c] > stp
                            if sc < ts
                                ts = sc; tc = c
                            end
                        elseif sc < bs
                            bs = sc; bc = c
                        end
                    end
                end
                if bc == 0
                    bc = tc; bs = ts
                end
                if bc == 0 || bs >= -1e-9
                    for r in vlist
                        w[r] += 1.0
                    end
                end
                if bc > 0
                    curc += x[bc] ? -P.ccost[bc] : P.ccost[bc]
                    oflip!(P, x, act, viol, vlist, vpos, bc)
                    tabu[bc] = stp + 3 + (bc % 5)
                end
            end
            if dorest || stp - lastimp > stall
                nrest += 1
                x = copy(bestx)
                act = compute_act(P, x)
                if lastpol != nbest && time() < dline
                    act = polish!(P, x, act, min(dline, time() + 1.0))
                    pc = costof(P, x)
                    if pc < bestc - 1e-9
                        bestc = pc; bestx = copy(x); nbest += 1
                    end
                    lastpol = nbest
                end
                rebuild_viol!(P, act, viol, vlist, vpos)
                fill!(w, 1.0); fill!(tabu, 0)
                curc = costof(P, x)
                lastimp = stp
                if na > 0
                    for tries in 0:(na - 1)
                        c = attr[(((nrest - 1) * 7 + off + tries) % na) + 1]
                        if !x[c]
                            curc += P.ccost[c]
                            oflip!(P, x, act, viol, vlist, vpos, c)
                            tabu[c] = stp + 25
                            break
                        end
                    end
                end
            end
        end
        return bestx, bestc, stp, nbest, nrest
    end

    try
        P = parse_model(lr)
        nc = P.nc; R = P.R
        x = fill(false, nc)
        for c in 1:nc
            s = 0.0
            for i in P.cvars[c]
                s += tofl(get(feasible_solution, String(P.vn[i]), 0.0))
            end
            x[c] = s / length(P.cvars[c]) >= 0.5
        end
        act = compute_act(P, x)
        is_feas(P, act) || return passthrough
        cost0 = costof(P, x)
        rc = lag_cost(P, raw_data, lr)
        rcs = absmean(rc)
        cs = absmean(P.ccost)
        lrsol = comp_vals(P, get(raw_data, "variables", nothing))
        ap = get(raw_data, "aggregate_primal", nothing)
        agg = copy(lrsol)
        if ap isa AbstractDict && get(ap, "variables", nothing) isa AbstractDict
            agg = comp_vals(P, ap["variables"])
        end
        itdicts = Any[]
        itsraw = get(raw_data, "iterates", nothing)
        if itsraw isa AbstractVector
            for it in itsraw
                if it isa AbstractDict
                    v = get(it, "variables", nothing)
                    if v isa AbstractDict
                        push!(itdicts, v)
                    end
                end
            end
        end
        nI = length(itdicts)
        act = polish!(P, x, act, min(deadline, t0 + 0.25 * budget))
        act = compute_act(P, x)
        if !is_feas(P, act)
            return passthrough
        end
        cur = costof(P, x)
        st1 = 0; nb1 = 0; nr1 = 0; nruns = 0
        attr = [c for c in 1:nc if P.cfix[c] < 0 && (rc[c] < 0 || P.ccost[c] < 0)]
        sort!(attr, by = c -> (rc[c], c))
        stall = 3000 + 3 * nc
        tA = time(); avail = deadline - tA
        if avail > 0.3 && nc > 0
            function mkstart(v)
                xs = [v[c] >= 0.5 for c in 1:nc]
                for c in 1:nc
                    if P.cfix[c] >= 0
                        xs[c] = P.cfix[c] == 1
                    end
                end
                return xs
            end
            extra = Vector{Vector{Bool}}()
            push!(extra, mkstart(agg))
            for back in (10, 30, 60, 120, 200)
                q = nI - back
                if q >= 1
                    push!(extra, mkstart(comp_vals(P, itdicts[q])))
                end
            end
            owend = tA + 0.85 * avail
            ridx = 0
            while time() < owend - 0.05
                ridx += 1
                xs0 = if ridx == 1
                    mkstart(lrsol)
                elseif iseven(ridx)
                    copy(x)
                else
                    copy(extra[(div(ridx - 3, 2) % length(extra)) + 1])
                end
                frac = ridx == 1 ? 0.25 : 0.15
                dl = min(owend, time() + frac * avail)
                bx, bcv, s1, b1, r1 = owls(P, xs0, x, cur, dl, cs, stall, attr, ridx * 13)
                st1 += s1; nb1 += b1; nr1 += r1; nruns += 1
                if bcv < cur - 1e-9 && is_feas(P, compute_act(P, bx))
                    x = copy(bx); cur = costof(P, x)
                end
            end
            xsafe = copy(x)
            act = compute_act(P, x)
            act = polish!(P, x, act, deadline)
            act = compute_act(P, x)
            if !is_feas(P, act)
                x = xsafe
                act = compute_act(P, x)
            end
            cur = costof(P, x)
        end
        isseed = falses(R)
        for r in 1:R
            if P.isconf[r] || (P.rsense[r] == 3 && length(P.rcomp[r]) >= 2)
                isseed[r] = true
            end
        end
        seeds = [r for r in 1:R if isseed[r]]
        ns = length(seeds)
        function sort_seeds(P, xx, seeds)
            contrib = Dict{Int,Float64}()
            for r in seeds
                s = 0.0
                for c in P.rcomp[r]
                    if xx[c]
                        s += P.ccost[c]
                    end
                end
                contrib[r] = s
            end
            return sort(seeds, by = r -> (-contrib[r], r))
        end
        sorted = sort_seeds(P, x, seeds)
        mark = zeros(Int, nc)
        ptr = 0; rounds = 0; accepted = 0
        while ns > 0 && time() < deadline
            rounds += 1
            ptr += 1
            if ptr > ns
                ptr = 1
            end
            seed = sorted[ptr]
            kk = 2 + (rounds % 3)
            chosen = Int[seed]
            for c in P.rcomp[seed]
                length(chosen) >= kk && break
                for rr in P.ccrows[c]
                    if isseed[rr] && !(rr in chosen)
                        push!(chosen, rr)
                        length(chosen) >= kk && break
                    end
                end
            end
            F = Int[]
            for rr in chosen
                for c in P.rcomp[rr]
                    if P.cfix[c] < 0 && mark[c] != rounds
                        mark[c] = rounds
                        push!(F, c)
                    end
                end
            end
            isempty(F) && continue
            xs = copy(x); as = copy(act)
            for c in F
                if x[c]
                    flip!(P, x, act, c)
                end
            end
            itv = nI > 0 ? comp_vals(P, itdicts[nI - ((rounds - 1) % nI)]) : agg
            prv = Dict{Int,Float64}()
            for c in F
                prv[c] = 1.0 * itv[c] + 0.5 * agg[c] - 0.5 * clamp(rc[c] / rcs, -5.0, 5.0)
            end
            cands = sort(filter(c -> prv[c] > 0.5, F), by = c -> (-prv[c], c))
            greedy_add!(P, x, act, cands)
            ok = repair!(P, x, act, ones(R), P.ccost, cs, min(deadline, time() + 0.3 + 0.02 * budget), 60 * length(F) + 200)
            if ok
                a2 = compute_act(P, x)
                if is_feas(P, a2)
                    c2 = costof(P, x)
                    if c2 < cur - 1e-9
                        act = a2
                        act = polish!(P, x, act, deadline)
                        act = compute_act(P, x)
                        if is_feas(P, act)
                            cur = costof(P, x)
                            accepted += 1
                            sorted = sort_seeds(P, x, seeds)
                            ptr = 0
                            continue
                        end
                    end
                end
            end
            x = xs; act = as
        end
        actf = compute_act(P, x)
        if is_feas(P, actf) && costof(P, x) < cost0 - 1e-9
            vars = Dict{String,Float64}()
            for i in 1:P.n
                vars[String(P.vn[i])] = x[P.comp[i]] ? 1.0 : 0.0
            end
            diag = Dict{String,Any}("improved" => true, "cost_before" => cost0, "cost_after" => costof(P, x), "owls_steps" => st1, "owls_best" => nb1, "owls_restarts" => nr1, "owls_runs" => nruns, "rounds" => rounds, "accepted" => accepted, "time" => time() - t0)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
        end
        return passthrough
    catch
        return passthrough
    end
end