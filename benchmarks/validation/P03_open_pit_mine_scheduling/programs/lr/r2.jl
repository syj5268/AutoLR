function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    try
        bv = get(primal_cfg, "max_runtime_sec", 30.0)
        if bv isa Real && isfinite(bv) && bv > 0
            budget = Float64(bv)
        end
    catch
    end
    vnames = String[string(s) for s in lr.original.variable_names]
    nv = length(vnames)
    function mkout(x::Vector{Float64}, diag::Dict{String,Any})
        vars = Dict{String,Float64}()
        for j in 1:nv
            vars[vnames[j]] = x[j]
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
    end
    model = lr.original.model
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    name2idx = Dict{String,Int}()
    for j in 1:nv
        name2idx[vnames[j]] = j
    end
    vref2idx = Dict{VariableRef,Int}()
    lbv = fill(-Inf, nv)
    ubv = fill(Inf, nv)
    for v in all_variables(model)
        j = get(name2idx, name(v), 0)
        j == 0 && continue
        vref2idx[v] = j
        if is_binary(v)
            lbv[j] = max(lbv[j], 0.0)
            ubv[j] = min(ubv[j], 1.0)
        end
        if has_lower_bound(v)
            lbv[j] = max(lbv[j], Float64(lower_bound(v)))
        end
        if has_upper_bound(v)
            ubv[j] = min(ubv[j], Float64(upper_bound(v)))
        end
    end
    objc = zeros(nv)
    try
        of = objective_function(model)
        if of isa AffExpr
            for (v, c) in of.terms
                j = get(vref2idx, v, 0)
                if j > 0
                    objc[j] += Float64(c)
                end
            end
        end
    catch
    end
    row_idx = Vector{Vector{Int}}()
    row_coef = Vector{Vector{Float64}}()
    row_sense = Symbol[]
    row_rhs = Float64[]
    row_name = String[]
    for (F, S) in list_of_constraint_types(model)
        F <: AffExpr || continue
        sS = string(S)
        sen = occursin("LessThan", sS) ? :leq : (occursin("GreaterThan", sS) ? :geq : (occursin("EqualTo", sS) ? :eq : :other))
        sen == :other && continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            f = co.func
            rhs = Float64(normalized_rhs(cref)) - Float64(f.constant)
            ii = Int[]
            cc = Float64[]
            for (v, c) in f.terms
                j = get(vref2idx, v, 0)
                if j > 0
                    push!(ii, j)
                    push!(cc, Float64(c))
                end
            end
            push!(row_idx, ii); push!(row_coef, cc); push!(row_sense, sen); push!(row_rhs, rhs); push!(row_name, string(name(cref)))
        end
    end
    function check_x(x::Vector{Float64})
        for j in 1:nv
            if x[j] < lbv[j] - 1e-9 || x[j] > ubv[j] + 1e-9
                return false
            end
        end
        for r in eachindex(row_rhs)
            local s = 0.0
            ii = row_idx[r]
            cc = row_coef[r]
            for k in eachindex(ii)
                s += cc[k] * x[ii[k]]
            end
            rh = row_rhs[r]
            tl = 1e-7 * max(1.0, abs(rh))
            if row_sense[r] == :leq
                s > rh + tl && return false
            elseif row_sense[r] == :geq
                s < rh - tl && return false
            else
                abs(s - rh) > tl && return false
            end
        end
        return true
    end
    xzero = zeros(nv)
    rxv = r"^x_(-?\d+)_(-?\d+)$"
    vbn = zeros(Int, nv)
    vtn = zeros(Int, nv)
    structured = nv > 0
    for j in 1:nv
        m = match(rxv, vnames[j])
        if m === nothing
            structured = false
            break
        end
        a1 = tryparse(Int, m.captures[1])
        a2 = tryparse(Int, m.captures[2])
        if a1 === nothing || a2 === nothing
            structured = false
            break
        end
        vbn[j] = a1
        vtn[j] = a2
    end
    if !structured
        return mkout(xzero, Dict{String,Any}("note" => "unstructured"))
    end
    ubl = sort(unique(vbn))
    upl = sort(unique(vtn))
    bmap = Dict{Int,Int}()
    for i in eachindex(ubl)
        bmap[ubl[i]] = i
    end
    tmap = Dict{Int,Int}()
    for i in eachindex(upl)
        tmap[upl[i]] = i
    end
    nB = length(ubl)
    nT = length(upl)
    bi_of = zeros(Int, nv)
    ti_of = zeros(Int, nv)
    vid = zeros(Int, nB, nT)
    for j in 1:nv
        bi_of[j] = bmap[vbn[j]]
        ti_of[j] = tmap[vtn[j]]
        vid[bi_of[j], ti_of[j]] = j
    end
    NV = zeros(nB, nT)
    for j in 1:nv
        NV[bi_of[j], ti_of[j]] = sgn * objc[j]
    end
    C5 = zeros(nB, nT); C6 = zeros(nB, nT); A2 = zeros(nB, nT); A3 = zeros(nB, nT)
    P = fill(Inf, nT); M = fill(Inf, nT); R2 = fill(Inf, nT); R3 = fill(-Inf, nT)
    predsets = [Int[] for _ in 1:nB]
    rx7 = r"^c7_l(-?\d+)_t(-?\d+)$"
    rxg = r"^c(\d+)_t(-?\d+)$"
    for r in eachindex(row_name)
        nm = row_name[r]
        ii = row_idx[r]
        cc = row_coef[r]
        m7 = match(rx7, nm)
        if m7 !== nothing
            lnum = tryparse(Int, m7.captures[1])
            lnum === nothing && continue
            l = get(bmap, lnum, 0)
            l == 0 && continue
            for k in eachindex(ii)
                if cc[k] < 0
                    p = bi_of[ii[k]]
                    if p != l
                        push!(predsets[l], p)
                    end
                end
            end
            continue
        end
        mg = match(rxg, nm)
        mg === nothing && continue
        gnum = tryparse(Int, mg.captures[1])
        gnum === nothing && continue
        tnum = tryparse(Int, mg.captures[2])
        tnum === nothing && continue
        t = get(tmap, tnum, 0)
        t == 0 && continue
        rh = row_rhs[r]
        if gnum == 2
            R2[t] = rh
            for k in eachindex(ii); A2[bi_of[ii[k]], ti_of[ii[k]]] += cc[k]; end
        elseif gnum == 3
            R3[t] = rh
            for k in eachindex(ii); A3[bi_of[ii[k]], ti_of[ii[k]]] += cc[k]; end
        elseif gnum == 5
            P[t] = rh
            for k in eachindex(ii); C5[bi_of[ii[k]], ti_of[ii[k]]] += cc[k]; end
        elseif gnum == 6
            M[t] = rh
            for k in eachindex(ii); C6[bi_of[ii[k]], ti_of[ii[k]]] += cc[k]; end
        end
    end
    preds = [unique(predsets[l]) for l in 1:nB]
    succs = [Int[] for _ in 1:nB]
    for l in 1:nB, p in preds[l]
        push!(succs[p], l)
    end
    stamp = zeros(Int, nB)
    stampc = [0]
    function cone!(buf::Vector{Int}, b::Int, per::Vector{Int})
        stampc[1] += 1
        local s = stampc[1]
        empty!(buf)
        push!(buf, b)
        stamp[b] = s
        local i = 1
        while i <= length(buf)
            local c = buf[i]
            for p in preds[c]
                if per[p] == 0 && stamp[p] != s
                    stamp[p] = s
                    push!(buf, p)
                end
            end
            i += 1
        end
        return buf
    end
    function build(sc::Matrix{Float64}, ratio::Bool, dl::Float64, per0::Vector{Int}, tstart::Int)
        local per = copy(per0)
        local buf = Int[]; local buf2 = Int[]; local Cl = Int[]
        local mark = zeros(Int, nB)
        local mk = 0
        local tol = 1e-9
        local cands = Tuple{Float64,Int}[]
        for t in max(1, tstart):nT
            local w5 = 0.0; local w6 = 0.0; local w2 = 0.0; local w3 = 0.0
            for b in 1:nB
                if per[b] == t
                    w5 += C5[b,t]; w6 += C6[b,t]; w2 += A2[b,t]; w3 += A3[b,t]
                end
            end
            local rej = falses(nB)
            local Pn = (isfinite(P[t]) && P[t] > 1e-9) ? P[t] : 1.0
            local Mn = (isfinite(M[t]) && M[t] > 1e-9) ? M[t] : 1.0
            while time() < dl
                empty!(cands)
                for b in 1:nB
                    if per[b] != 0 || rej[b] || vid[b,t] == 0 || sc[b,t] <= 0.0
                        continue
                    end
                    cone!(buf, b, per)
                    local val = 0.0; local m5 = 0.0; local m6 = 0.0; local ok = true
                    for c in buf
                        if vid[c,t] == 0
                            ok = false
                            break
                        end
                        val += sc[c,t]; m5 += C5[c,t]; m6 += C6[c,t]
                    end
                    if !ok || w5 + m5 > P[t] + tol || w6 + m6 > M[t] + tol
                        rej[b] = true
                        continue
                    end
                    val <= 1e-9 && continue
                    local pr = ratio ? val / max(m6 / Mn, m5 / Pn, 1e-6) : val
                    push!(cands, (pr, b))
                end
                isempty(cands) && break
                sort!(cands, by = z -> (-z[1], z[2]))
                local K = min(length(cands), 40)
                local accepted = false
                for ci in eachindex(cands)
                    local b = cands[ci][2]
                    cone!(buf, b, per)
                    local d5 = 0.0; local d6 = 0.0; local d2 = 0.0; local d3 = 0.0; local vC = 0.0
                    for c in buf
                        d5 += C5[c,t]; d6 += C6[c,t]; d2 += A2[c,t]; d3 += A3[c,t]; vC += sc[c,t]
                    end
                    if w2 + d2 <= R2[t] + tol && w3 + d3 >= R3[t] - tol
                        for c in buf
                            per[c] = t
                        end
                        w5 += d5; w6 += d6; w2 += d2; w3 += d3
                        accepted = true
                        break
                    end
                    resize!(Cl, length(buf))
                    copyto!(Cl, buf)
                    mk += 1
                    for c in Cl
                        mark[c] = mk
                    end
                    for kk in 1:K
                        kk == ci && continue
                        local d = cands[kk][2]
                        mark[d] == mk && continue
                        cone!(buf2, d, per)
                        local e5 = d5; local e6 = d6; local e2 = d2; local e3 = d3; local ev = vC
                        local okd = true
                        for c in buf2
                            mark[c] == mk && continue
                            if vid[c,t] == 0
                                okd = false
                                break
                            end
                            e5 += C5[c,t]; e6 += C6[c,t]; e2 += A2[c,t]; e3 += A3[c,t]; ev += sc[c,t]
                        end
                        okd || continue
                        if ev > 1e-9 && w5 + e5 <= P[t] + tol && w6 + e6 <= M[t] + tol && w2 + e2 <= R2[t] + tol && w3 + e3 >= R3[t] - tol
                            for c in Cl
                                per[c] = t
                            end
                            for c in buf2
                                per[c] = t
                            end
                            w5 += e5; w6 += e6; w2 += e2; w3 += e3
                            accepted = true
                            break
                        end
                    end
                    accepted && break
                    rej[b] = true
                    time() > dl && break
                end
                accepted || break
            end
        end
        return per
    end
    function per2x(per::Vector{Int})
        local xx = zeros(nv)
        for b in 1:nB
            local t = per[b]
            if t > 0 && vid[b,t] > 0
                xx[vid[b,t]] = 1.0
            end
        end
        return xx
    end
    xr = zeros(nv)
    has_xr = false
    rv = get(raw_data, "variables", nothing)
    if rv isa AbstractDict
        for (k, v) in rv
            j = get(name2idx, string(k), 0)
            if j > 0 && v isa Real
                xr[j] = Float64(v)
                has_xr = true
            end
        end
    end
    duals = Float64[]
    dv = get(raw_data, "dual_variables", nothing)
    if dv isa AbstractVector
        for v in dv
            push!(duals, (v isa Real && isfinite(v)) ? Float64(v) : 0.0)
        end
    end
    relnames = String[]
    try
        for rec in lr.relaxed_data
            push!(relnames, string(rec.name))
        end
    catch
    end
    rowbyname = Dict{String,Int}()
    for r in eachindex(row_name)
        rowbyname[row_name[r]] = r
    end
    nd = min(length(duals), length(relnames))
    s_sign = 1.0
    if has_xr && nd > 0
        ov = get(raw_data, "objective_value", nothing)
        if ov isa Real && isfinite(ov)
            base = 0.0
            for j in 1:nv
                base += objc[j] * xr[j]
            end
            lsum = 0.0
            for i in 1:nd
                r = get(rowbyname, relnames[i], 0)
                r == 0 && continue
                lhs = 0.0
                for k in eachindex(row_idx[r])
                    lhs += row_coef[r][k] * xr[row_idx[r][k]]
                end
                sl = row_sense[r] == :geq ? lhs - row_rhs[r] : row_rhs[r] - lhs
                lsum += duals[i] * sl
            end
            if abs(base - lsum - ov) < abs(base + lsum - ov)
                s_sign = -1.0
            end
        end
    end
    adjv = zeros(nv)
    for i in 1:nd
        mu = duals[i]
        mu == 0.0 && continue
        r = get(rowbyname, relnames[i], 0)
        r == 0 && continue
        dirn = row_sense[r] == :geq ? 1.0 : -1.0
        for k in eachindex(row_idx[r])
            adjv[row_idx[r][k]] += s_sign * mu * dirn * row_coef[r][k]
        end
    end
    aggv = zeros(nv)
    has_agg = false
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        av = get(ap, "variables", nothing)
        if av isa AbstractDict
            for (k, v) in av
                j = get(name2idx, string(k), 0)
                if j > 0 && v isa Real && isfinite(v)
                    aggv[j] = clamp(Float64(v), 0.0, 1.0)
                    has_agg = true
                end
            end
        end
    end
    if !has_agg && has_xr
        for j in 1:nv
            aggv[j] = clamp(xr[j], 0.0, 1.0)
        end
        has_agg = true
    end
    ADJ = zeros(nB, nT); AGG = zeros(nB, nT); aggMass = zeros(nB)
    for j in 1:nv
        b = bi_of[j]; t = ti_of[j]
        ADJ[b,t] = sgn * adjv[j]
        AGG[b,t] = aggv[j]
        aggMass[b] += aggv[j]
    end
    for b in 1:nB
        aggMass[b] = min(aggMass[b], 1.0)
    end
    ssum = 0.0; scnt = 0
    for b in 1:nB, t in 1:nT
        a = abs(NV[b,t])
        if a > 1e-12
            ssum += a; scnt += 1
        end
    end
    scale = scnt > 0 ? ssum / scnt : 1.0
    variants = [(1.0, 0.3, 0.2, true), (1.0, 0.3, 0.2, false), (1.0, 1.0, 0.5, true), (0.5, 0.1, 0.0, true), (0.0, 0.6, 0.3, true), (2.0, 0.3, 0.2, true)]
    rdl = t_start + max(0.3, 0.3 * budget)
    scm = zeros(nB, nT)
    cand_list = Vector{Tuple{Float64,Int,Vector{Float64}}}()
    for vi in eachindex(variants)
        time() > rdl && break
        (aw, be, ga, ra) = variants[vi]
        for b in 1:nB
            pen = (has_agg && aggMass[b] < 1e-6) ? ga * scale : 0.0
            for t in 1:nT
                scm[b,t] = NV[b,t] + aw * ADJ[b,t] + be * scale * (AGG[b,t] + 0.5 * aggMass[b]) - pen
            end
        end
        perv = build(scm, ra, rdl, zeros(Int, nB), 1)
        ov2 = 0.0
        for b in 1:nB
            if perv[b] > 0
                ov2 += NV[b, perv[b]]
            end
        end
        push!(cand_list, (ov2, vi, per2x(perv)))
    end
    if has_xr
        okint = true
        for j in 1:nv
            if abs(xr[j] - round(xr[j])) > 1e-6
                okint = false
                break
            end
        end
        if okint
            xi = round.(xr)
            oi = 0.0
            for j in 1:nv
                oi += sgn * objc[j] * xi[j]
            end
            push!(cand_list, (oi, 0, xi))
        end
    end
    sort!(cand_list, by = c -> (-c[1], c[2]))
    for c in cand_list
        if check_x(c[3])
            nm_ = 0
            for j in 1:nv
                c[3][j] > 0.5 && (nm_ += 1)
            end
            return mkout(c[3], Dict{String,Any}("variant" => c[2], "obj_internal" => c[1], "dual_sign" => s_sign, "n_mined" => nm_, "n_candidates" => length(cand_list)))
        end
    end
    return mkout(xzero, Dict{String,Any}("note" => "fallback_empty"))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 20.0
    try
        bv = get(primal_cfg, "max_runtime_sec", 20.0)
        if bv isa Real && isfinite(bv) && bv > 0
            budget = Float64(bv)
        end
    catch
    end
    vnames = String[string(s) for s in lr.original.variable_names]
    nv = length(vnames)
    fs = Dict{String,Float64}()
    for (k, v) in feasible_solution
        fs[string(k)] = Float64(v)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("improved" => false))
    dl = t_start + max(0.0, 0.85 * budget - 0.3)
    time() > dl && return fallback
    model = lr.original.model
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    name2idx = Dict{String,Int}()
    for j in 1:nv
        name2idx[vnames[j]] = j
    end
    vref2idx = Dict{VariableRef,Int}()
    lbv = fill(-Inf, nv)
    ubv = fill(Inf, nv)
    for v in all_variables(model)
        j = get(name2idx, name(v), 0)
        j == 0 && continue
        vref2idx[v] = j
        if is_binary(v)
            lbv[j] = max(lbv[j], 0.0)
            ubv[j] = min(ubv[j], 1.0)
        end
        if has_lower_bound(v)
            lbv[j] = max(lbv[j], Float64(lower_bound(v)))
        end
        if has_upper_bound(v)
            ubv[j] = min(ubv[j], Float64(upper_bound(v)))
        end
    end
    objc = zeros(nv)
    try
        of = objective_function(model)
        if of isa AffExpr
            for (v, c) in of.terms
                j = get(vref2idx, v, 0)
                if j > 0
                    objc[j] += Float64(c)
                end
            end
        end
    catch
    end
    row_idx = Vector{Vector{Int}}()
    row_coef = Vector{Vector{Float64}}()
    row_sense = Symbol[]
    row_rhs = Float64[]
    row_name = String[]
    for (F, S) in list_of_constraint_types(model)
        F <: AffExpr || continue
        sS = string(S)
        sen = occursin("LessThan", sS) ? :leq : (occursin("GreaterThan", sS) ? :geq : (occursin("EqualTo", sS) ? :eq : :other))
        sen == :other && continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            f = co.func
            rhs = Float64(normalized_rhs(cref)) - Float64(f.constant)
            ii = Int[]
            cc = Float64[]
            for (v, c) in f.terms
                j = get(vref2idx, v, 0)
                if j > 0
                    push!(ii, j)
                    push!(cc, Float64(c))
                end
            end
            push!(row_idx, ii); push!(row_coef, cc); push!(row_sense, sen); push!(row_rhs, rhs); push!(row_name, string(name(cref)))
        end
    end
    function check_x(xx::Vector{Float64})
        for j in 1:nv
            if xx[j] < lbv[j] - 1e-9 || xx[j] > ubv[j] + 1e-9
                return false
            end
        end
        for r in eachindex(row_rhs)
            local s = 0.0
            local ii = row_idx[r]
            local cc = row_coef[r]
            for k in eachindex(ii)
                s += cc[k] * xx[ii[k]]
            end
            local rh = row_rhs[r]
            local tl = 1e-7 * max(1.0, abs(rh))
            if row_sense[r] == :leq
                s > rh + tl && return false
            elseif row_sense[r] == :geq
                s < rh - tl && return false
            else
                abs(s - rh) > tl && return false
            end
        end
        return true
    end
    rxv = r"^x_(-?\d+)_(-?\d+)$"
    vbn = zeros(Int, nv)
    vtn = zeros(Int, nv)
    structured = nv > 0
    for j in 1:nv
        m = match(rxv, vnames[j])
        if m === nothing
            structured = false
            break
        end
        a1 = tryparse(Int, m.captures[1])
        a2 = tryparse(Int, m.captures[2])
        if a1 === nothing || a2 === nothing
            structured = false
            break
        end
        vbn[j] = a1
        vtn[j] = a2
    end
    structured || return fallback
    ubl = sort(unique(vbn))
    upl = sort(unique(vtn))
    bmap = Dict{Int,Int}()
    for i in eachindex(ubl)
        bmap[ubl[i]] = i
    end
    tmap = Dict{Int,Int}()
    for i in eachindex(upl)
        tmap[upl[i]] = i
    end
    nB = length(ubl)
    nT = length(upl)
    bi_of = zeros(Int, nv)
    ti_of = zeros(Int, nv)
    vid = zeros(Int, nB, nT)
    for j in 1:nv
        bi_of[j] = bmap[vbn[j]]
        ti_of[j] = tmap[vtn[j]]
        vid[bi_of[j], ti_of[j]] = j
    end
    NV = zeros(nB, nT)
    for j in 1:nv
        NV[bi_of[j], ti_of[j]] = sgn * objc[j]
    end
    C5 = zeros(nB, nT); C6 = zeros(nB, nT); A2 = zeros(nB, nT); A3 = zeros(nB, nT)
    P = fill(Inf, nT); M = fill(Inf, nT); R2 = fill(Inf, nT); R3 = fill(-Inf, nT)
    predsets = [Int[] for _ in 1:nB]
    rx7 = r"^c7_l(-?\d+)_t(-?\d+)$"
    rxg = r"^c(\d+)_t(-?\d+)$"
    for r in eachindex(row_name)
        nm = row_name[r]
        ii = row_idx[r]
        cc = row_coef[r]
        m7 = match(rx7, nm)
        if m7 !== nothing
            lnum = tryparse(Int, m7.captures[1])
            lnum === nothing && continue
            l = get(bmap, lnum, 0)
            l == 0 && continue
            for k in eachindex(ii)
                if cc[k] < 0
                    p = bi_of[ii[k]]
                    if p != l
                        push!(predsets[l], p)
                    end
                end
            end
            continue
        end
        mg = match(rxg, nm)
        mg === nothing && continue
        gnum = tryparse(Int, mg.captures[1])
        gnum === nothing && continue
        tnum = tryparse(Int, mg.captures[2])
        tnum === nothing && continue
        t = get(tmap, tnum, 0)
        t == 0 && continue
        rh = row_rhs[r]
        if gnum == 2
            R2[t] = rh
            for k in eachindex(ii); A2[bi_of[ii[k]], ti_of[ii[k]]] += cc[k]; end
        elseif gnum == 3
            R3[t] = rh
            for k in eachindex(ii); A3[bi_of[ii[k]], ti_of[ii[k]]] += cc[k]; end
        elseif gnum == 5
            P[t] = rh
            for k in eachindex(ii); C5[bi_of[ii[k]], ti_of[ii[k]]] += cc[k]; end
        elseif gnum == 6
            M[t] = rh
            for k in eachindex(ii); C6[bi_of[ii[k]], ti_of[ii[k]]] += cc[k]; end
        end
    end
    preds = [unique(predsets[l]) for l in 1:nB]
    succs = [Int[] for _ in 1:nB]
    for l in 1:nB, p in preds[l]
        push!(succs[p], l)
    end
    stamp = zeros(Int, nB)
    stampc = [0]
    function cone!(buf::Vector{Int}, b::Int, per::Vector{Int})
        stampc[1] += 1
        local s = stampc[1]
        empty!(buf)
        push!(buf, b)
        stamp[b] = s
        local i = 1
        while i <= length(buf)
            local c = buf[i]
            for p in preds[c]
                if per[p] == 0 && stamp[p] != s
                    stamp[p] = s
                    push!(buf, p)
                end
            end
            i += 1
        end
        return buf
    end
    function desc!(buf::Vector{Int}, b::Int, per::Vector{Int})
        stampc[1] += 1
        local s = stampc[1]
        empty!(buf)
        push!(buf, b)
        stamp[b] = s
        local i = 1
        while i <= length(buf)
            local c = buf[i]
            for q in succs[c]
                if per[q] > 0 && stamp[q] != s
                    stamp[q] = s
                    push!(buf, q)
                end
            end
            i += 1
        end
        return buf
    end
    function valid_per(per::Vector{Int})
        local s5 = zeros(nT); local s6 = zeros(nT); local s2 = zeros(nT); local s3 = zeros(nT)
        for b in 1:nB
            local t = per[b]
            t == 0 && continue
            (t < 0 || t > nT || vid[b,t] == 0) && return false
            for p in preds[b]
                (per[p] == 0 || per[p] > t) && return false
            end
            s5[t] += C5[b,t]; s6[t] += C6[b,t]; s2[t] += A2[b,t]; s3[t] += A3[b,t]
        end
        for t in 1:nT
            s5[t] > P[t] + 1e-7 * max(1.0, abs(P[t])) && return false
            s6[t] > M[t] + 1e-7 * max(1.0, abs(M[t])) && return false
            s2[t] > R2[t] + 1e-7 * max(1.0, abs(R2[t])) && return false
            s3[t] < R3[t] - 1e-7 * max(1.0, abs(R3[t])) && return false
        end
        return true
    end
    function build(sc::Matrix{Float64}, ratio::Bool, dlb::Float64, per0::Vector{Int}, tstart::Int)
        local per = copy(per0)
        local buf = Int[]; local buf2 = Int[]; local Cl = Int[]
        local mark = zeros(Int, nB)
        local mk = 0
        local tol = 1e-9
        local cands = Tuple{Float64,Int}[]
        for t in max(1, tstart):nT
            local w5 = 0.0; local w6 = 0.0; local w2 = 0.0; local w3 = 0.0
            for b in 1:nB
                if per[b] == t
                    w5 += C5[b,t]; w6 += C6[b,t]; w2 += A2[b,t]; w3 += A3[b,t]
                end
            end
            local rej = falses(nB)
            local Pn = (isfinite(P[t]) && P[t] > 1e-9) ? P[t] : 1.0
            local Mn = (isfinite(M[t]) && M[t] > 1e-9) ? M[t] : 1.0
            while time() < dlb
                empty!(cands)
                for b in 1:nB
                    if per[b] != 0 || rej[b] || vid[b,t] == 0 || sc[b,t] <= 0.0
                        continue
                    end
                    cone!(buf, b, per)
                    local val = 0.0; local m5 = 0.0; local m6 = 0.0; local ok = true
                    for c in buf
                        if vid[c,t] == 0
                            ok = false
                            break
                        end
                        for p in preds[c]
                            if per[p] > t
                                ok = false
                                break
                            end
                        end
                        ok || break
                        val += sc[c,t]; m5 += C5[c,t]; m6 += C6[c,t]
                    end
                    if !ok || w5 + m5 > P[t] + tol || w6 + m6 > M[t] + tol
                        rej[b] = true
                        continue
                    end
                    val <= 1e-9 && continue
                    local pr = ratio ? val / max(m6 / Mn, m5 / Pn, 1e-6) : val
                    push!(cands, (pr, b))
                end
                isempty(cands) && break
                sort!(cands, by = z -> (-z[1], z[2]))
                local K = min(length(cands), 40)
                local accepted = false
                for ci in eachindex(cands)
                    local b = cands[ci][2]
                    cone!(buf, b, per)
                    local d5 = 0.0; local d6 = 0.0; local d2 = 0.0; local d3 = 0.0; local vC = 0.0
                    for c in buf
                        d5 += C5[c,t]; d6 += C6[c,t]; d2 += A2[c,t]; d3 += A3[c,t]; vC += sc[c,t]
                    end
                    if w2 + d2 <= R2[t] + tol && w3 + d3 >= R3[t] - tol
                        for c in buf
                            per[c] = t
                        end
                        w5 += d5; w6 += d6; w2 += d2; w3 += d3
                        accepted = true
                        break
                    end
                    resize!(Cl, length(buf))
                    copyto!(Cl, buf)
                    mk += 1
                    for c in Cl
                        mark[c] = mk
                    end
                    for kk in 1:K
                        kk == ci && continue
                        local d = cands[kk][2]
                        mark[d] == mk && continue
                        cone!(buf2, d, per)
                        local e5 = d5; local e6 = d6; local e2 = d2; local e3 = d3; local ev = vC
                        local okd = true
                        for c in buf2
                            mark[c] == mk && continue
                            if vid[c,t] == 0
                                okd = false
                                break
                            end
                            e5 += C5[c,t]; e6 += C6[c,t]; e2 += A2[c,t]; e3 += A3[c,t]; ev += sc[c,t]
                        end
                        okd || continue
                        if ev > 1e-9 && w5 + e5 <= P[t] + tol && w6 + e6 <= M[t] + tol && w2 + e2 <= R2[t] + tol && w3 + e3 >= R3[t] - tol
                            for c in Cl
                                per[c] = t
                            end
                            for c in buf2
                                per[c] = t
                            end
                            w5 += e5; w6 += e6; w2 += e2; w3 += e3
                            accepted = true
                            break
                        end
                    end
                    accepted && break
                    rej[b] = true
                    time() > dlb && break
                end
                accepted || break
            end
        end
        return per
    end
    u5 = zeros(nT); u6 = zeros(nT); g2 = zeros(nT); g3 = zeros(nT)
    function recomp!(per::Vector{Int})
        fill!(u5, 0.0); fill!(u6, 0.0); fill!(g2, 0.0); fill!(g3, 0.0)
        local oo = 0.0
        for b in 1:nB
            local t = per[b]
            t == 0 && continue
            u5[t] += C5[b,t]; u6[t] += C6[b,t]; g2[t] += A2[b,t]; g3[t] += A3[b,t]
            oo += NV[b,t]
        end
        return oo
    end
    ftol = 1e-9
    feas_t(t::Int, d5::Float64, d6::Float64, d2::Float64, d3::Float64) = (u5[t] + d5 <= P[t] + ftol) && (u6[t] + d6 <= M[t] + ftol) && (g2[t] + d2 <= R2[t] + ftol) && (g3[t] + d3 >= R3[t] - ftol)
    function assign!(per::Vector{Int}, b::Int, nt::Int)
        local ot = per[b]
        if ot > 0
            u5[ot] -= C5[b,ot]; u6[ot] -= C6[b,ot]; g2[ot] -= A2[b,ot]; g3[ot] -= A3[b,ot]
        end
        if nt > 0
            u5[nt] += C5[b,nt]; u6[nt] += C6[b,nt]; g2[nt] += A2[b,nt]; g3[nt] += A3[b,nt]
        end
        per[b] = nt
        return nothing
    end
    dd2 = zeros(nT); dd3 = zeros(nT)
    function try_remove!(per::Vector{Int}, b::Int, buf::Vector{Int}, need_gain::Bool)
        desc!(buf, b, per)
        local gain = 0.0
        for c in buf
            gain -= NV[c, per[c]]
        end
        if need_gain && gain <= 1e-7
            return false
        end
        fill!(dd2, 0.0); fill!(dd3, 0.0)
        for c in buf
            local t = per[c]
            dd2[t] -= A2[c,t]; dd3[t] -= A3[c,t]
        end
        for t in 1:nT
            if dd2[t] != 0.0 || dd3[t] != 0.0
                if !(g2[t] + dd2[t] <= R2[t] + ftol && g3[t] + dd3[t] >= R3[t] - ftol)
                    return false
                end
            end
        end
        for c in buf
            assign!(per, c, 0)
        end
        return true
    end
    function shift_cone!(per::Vector{Int}, b::Int, dir::Int, sbuf::Vector{Int})
        local t = per[b]
        t == 0 && return false
        local dst = t + dir
        (dst < 1 || dst > nT) && return false
        stampc[1] += 1
        local s = stampc[1]
        empty!(sbuf)
        push!(sbuf, b)
        stamp[b] = s
        local i = 1
        while i <= length(sbuf)
            local c = sbuf[i]
            vid[c,dst] == 0 && return false
            local nb = dir < 0 ? preds[c] : succs[c]
            for q in nb
                if dir < 0 && per[q] == 0
                    return false
                end
                if per[q] == t && stamp[q] != s
                    stamp[q] = s
                    push!(sbuf, q)
                    length(sbuf) > 20 && return false
                end
            end
            i += 1
        end
        local g = 0.0
        local a5 = 0.0; local a6 = 0.0; local a2 = 0.0; local a3 = 0.0
        local r5 = 0.0; local r6 = 0.0; local r2 = 0.0; local r3 = 0.0
        for c in sbuf
            g += NV[c,dst] - NV[c,t]
            a5 += C5[c,dst]; a6 += C6[c,dst]; a2 += A2[c,dst]; a3 += A3[c,dst]
            r5 += C5[c,t]; r6 += C6[c,t]; r2 += A2[c,t]; r3 += A3[c,t]
        end
        if g > 1e-7 && feas_t(dst, a5, a6, a2, a3) && feas_t(t, -r5, -r6, -r2, -r3)
            for c in sbuf
                assign!(per, c, dst)
            end
            return true
        end
        local bestg = 1e-7; local ba = 0
        for a in 1:nB
            per[a] == dst || continue
            vid[a,t] == 0 && continue
            local ga = g + NV[a,t] - NV[a,dst]
            ga <= bestg && continue
            local ok = true
            if dir < 0
                for q in succs[a]
                    if per[q] > 0 && (per[q] < t || stamp[q] == s)
                        ok = false
                        break
                    end
                end
            else
                for p in preds[a]
                    if per[p] == 0 || per[p] > t || stamp[p] == s
                        ok = false
                        break
                    end
                end
            end
            ok || continue
            if feas_t(dst, a5 - C5[a,dst], a6 - C6[a,dst], a2 - A2[a,dst], a3 - A3[a,dst]) && feas_t(t, -r5 + C5[a,t], -r6 + C6[a,t], -r2 + A2[a,t], -r3 + A3[a,t])
                bestg = ga; ba = a
            end
        end
        if ba > 0
            for c in sbuf
                assign!(per, c, dst)
            end
            assign!(per, ba, t)
            return true
        end
        return false
    end
    function ls!(per::Vector{Int}, dlx::Float64)
        recomp!(per)
        local buf = Int[]
        local improved = true
        while improved && time() < dlx
            improved = false
            for b in 1:nB
                if (b % 8) == 0 && time() > dlx
                    break
                end
                local t = per[b]
                if t == 0
                    local mx = -Inf
                    for tt in 1:nT
                        if vid[b,tt] > 0
                            mx = max(mx, NV[b,tt])
                        end
                    end
                    mx <= 1e-9 && continue
                    cone!(buf, b, per)
                    local tmin = 1
                    for c in buf, p in preds[c]
                        if per[p] > 0
                            tmin = max(tmin, per[p])
                        end
                    end
                    local bestg = 1e-7; local bt = 0
                    for tt in tmin:nT
                        local gs = 0.0; local d5 = 0.0; local d6 = 0.0; local d2 = 0.0; local d3 = 0.0; local okt = true
                        for c in buf
                            if vid[c,tt] == 0
                                okt = false
                                break
                            end
                            gs += NV[c,tt]; d5 += C5[c,tt]; d6 += C6[c,tt]; d2 += A2[c,tt]; d3 += A3[c,tt]
                        end
                        if okt && gs > bestg && feas_t(tt, d5, d6, d2, d3)
                            bestg = gs; bt = tt
                        end
                    end
                    if bt > 0
                        for c in buf
                            assign!(per, c, bt)
                        end
                        improved = true
                    end
                    continue
                end
                local remok = feas_t(t, -C5[b,t], -C6[b,t], -A2[b,t], -A3[b,t])
                local maxp = 1; local okp = true
                for p in preds[b]
                    if per[p] == 0
                        okp = false
                        break
                    end
                    maxp = max(maxp, per[p])
                end
                if okp && remok && maxp < t
                    local bestg = 1e-7; local bt = 0
                    for tt in maxp:(t-1)
                        vid[b,tt] == 0 && continue
                        local gn = NV[b,tt] - NV[b,t]
                        if gn > bestg && feas_t(tt, C5[b,tt], C6[b,tt], A2[b,tt], A3[b,tt])
                            bestg = gn; bt = tt
                        end
                    end
                    if bt > 0
                        assign!(per, b, bt)
                        improved = true
                        continue
                    end
                end
                local mins = nT
                for q in succs[b]
                    if per[q] > 0
                        mins = min(mins, per[q])
                    end
                end
                if remok && mins > t
                    local bestg = 1e-7; local bt = 0
                    for tt in (t+1):mins
                        vid[b,tt] == 0 && continue
                        local gn = NV[b,tt] - NV[b,t]
                        if gn > bestg && feas_t(tt, C5[b,tt], C6[b,tt], A2[b,tt], A3[b,tt])
                            bestg = gn; bt = tt
                        end
                    end
                    if bt > 0
                        assign!(per, b, bt)
                        improved = true
                        continue
                    end
                end
                if try_remove!(per, b, buf, true)
                    improved = true
                    continue
                end
                if shift_cone!(per, b, -1, buf)
                    improved = true
                    continue
                end
                if shift_cone!(per, b, 1, buf)
                    improved = true
                    continue
                end
                local leaf = true
                for q in succs[b]
                    if per[q] > 0
                        leaf = false
                        break
                    end
                end
                if leaf
                    local bestg = 1e-7; local ba = 0
                    for a in 1:nB
                        (per[a] != 0 || vid[a,t] == 0) && continue
                        local gn = NV[a,t] - NV[b,t]
                        gn <= bestg && continue
                        local okp2 = true
                        for p in preds[a]
                            if p == b || per[p] == 0 || per[p] > t
                                okp2 = false
                                break
                            end
                        end
                        okp2 || continue
                        if feas_t(t, C5[a,t] - C5[b,t], C6[a,t] - C6[b,t], A2[a,t] - A2[b,t], A3[a,t] - A3[b,t])
                            bestg = gn; ba = a
                        end
                    end
                    if ba > 0
                        assign!(per, b, 0)
                        assign!(per, ba, t)
                        improved = true
                        continue
                    end
                end
                if t < nT && vid[b,t+1] > 0
                    local bestg = 1e-7; local ba = 0
                    for a in 1:nB
                        per[a] == t + 1 || continue
                        vid[a,t] == 0 && continue
                        local gn = NV[b,t+1] + NV[a,t] - NV[b,t] - NV[a,t+1]
                        gn <= bestg && continue
                        local okp2 = true
                        for p in preds[a]
                            if p == b || per[p] == 0 || per[p] > t
                                okp2 = false
                                break
                            end
                        end
                        okp2 || continue
                        for q in succs[b]
                            if q != a && per[q] > 0 && per[q] < t + 1
                                okp2 = false
                                break
                            end
                        end
                        okp2 || continue
                        if feas_t(t, C5[a,t] - C5[b,t], C6[a,t] - C6[b,t], A2[a,t] - A2[b,t], A3[a,t] - A3[b,t]) && feas_t(t+1, C5[b,t+1] - C5[a,t+1], C6[b,t+1] - C6[a,t+1], A2[b,t+1] - A2[a,t+1], A3[b,t+1] - A3[a,t+1])
                            bestg = gn; ba = a
                        end
                    end
                    if ba > 0
                        assign!(per, b, t + 1)
                        assign!(per, ba, t)
                        improved = true
                        continue
                    end
                end
            end
            recomp!(per)
        end
        return nothing
    end
    per0 = zeros(Int, nB)
    for j in 1:nv
        v = get(fs, vnames[j], 0.0)
        if v > 0.5 && per0[bi_of[j]] == 0
            per0[bi_of[j]] = ti_of[j]
        end
    end
    obj0 = recomp!(per0)
    cur = copy(per0)
    ls!(cur, dl)
    if !valid_per(cur)
        cur = copy(per0)
    end
    bestobj = recomp!(cur)
    best = copy(cur)
    curobj = bestobj
    rs = UInt64[0x9E3779B97F4A7C15]
    function rnd()
        local z = rs[1]
        z = xor(z, z << 13)
        z = xor(z, z >> 7)
        z = xor(z, z << 17)
        rs[1] = z
        return z
    end
    scn = zeros(nB, nT)
    tmpbuf = Int[]
    remq = Int[]
    inrem = falses(nB)
    iter = 0
    nimp = 0
    nwin = 0
    since = 0
    while time() < dl - 0.01
        iter += 1
        cand = copy(cur)
        recomp!(cand)
        mode = iter % 3
        rflag = (div(iter, 3) % 2) == 0
        if mode == 1
            tt0 = 1 + Int(rnd() % UInt64(nT))
            for b in 1:nB
                if cand[b] >= tt0
                    cand[b] = 0
                end
            end
            amp = 0.05 + 0.25 * (Float64(rnd() % UInt64(1000)) / 1000.0)
            for b in 1:nB
                fct = 1.0 + amp * (Float64(rnd() % UInt64(2001)) / 1000.0 - 1.0)
                for t in 1:nT
                    scn[b,t] = NV[b,t] * fct
                end
            end
            cand = build(scn, rflag, dl, cand, tt0)
        elseif mode == 2
            t0 = 1 + Int(rnd() % UInt64(nT))
            t1 = min(nT, t0 + Int(rnd() % UInt64(3)))
            fill!(inrem, false)
            empty!(remq)
            for b in 1:nB
                if cand[b] >= t0 && cand[b] <= t1
                    inrem[b] = true
                    push!(remq, b)
                end
            end
            qi = 1
            while qi <= length(remq)
                cq = remq[qi]
                for q in succs[cq]
                    if cand[q] > 0 && !inrem[q]
                        inrem[q] = true
                        push!(remq, q)
                    end
                end
                qi += 1
            end
            fill!(dd2, 0.0); fill!(dd3, 0.0)
            for cq in remq
                tc = cand[cq]
                if tc > t1
                    dd2[tc] -= A2[cq,tc]; dd3[tc] -= A3[cq,tc]
                end
            end
            okw = true
            for t in (t1+1):nT
                if !(g2[t] + dd2[t] <= R2[t] + ftol && g3[t] + dd3[t] >= R3[t] - ftol)
                    okw = false
                    break
                end
            end
            if okw
                for cq in remq
                    cand[cq] = 0
                end
                nwin += 1
            else
                for b in 1:nB
                    if cand[b] >= t0
                        cand[b] = 0
                    end
                end
            end
            amp = 0.02 + 0.15 * (Float64(rnd() % UInt64(1000)) / 1000.0)
            for b in 1:nB
                fct = 1.0 + amp * (Float64(rnd() % UInt64(2001)) / 1000.0 - 1.0)
                for t in 1:nT
                    scn[b,t] = NV[b,t] * fct
                end
            end
            cand = build(scn, rflag, dl, cand, t0)
        else
            mined = Int[]
            for b in 1:nB
                if cand[b] > 0
                    push!(mined, b)
                end
            end
            if !isempty(mined)
                kq = 1 + Int(rnd() % UInt64(5))
                for _ in 1:kq
                    bq = mined[1 + Int(rnd() % UInt64(length(mined)))]
                    cand[bq] == 0 && continue
                    try_remove!(cand, bq, tmpbuf, false)
                end
            end
        end
        ls!(cand, dl)
        oc = recomp!(cand)
        vok = valid_per(cand)
        frac = clamp((time() - t_start) / max(1e-6, dl - t_start), 0.0, 1.0)
        thr = 0.002 * (1.0 - frac) * max(abs(curobj), 1.0)
        if vok && oc > bestobj + 1e-7
            bestobj = oc
            best = copy(cand)
            cur = copy(cand)
            curobj = oc
            nimp += 1
            since = 0
        else
            since += 1
            if vok && oc >= curobj - thr
                cur = copy(cand)
                curobj = oc
            end
            if since >= 25
                cur = copy(best)
                curobj = bestobj
                since = 0
            end
        end
    end
    if bestobj > obj0 + 1e-7
        xo = zeros(nv)
        for b in 1:nB
            tb = best[b]
            if tb > 0 && vid[b,tb] > 0
                xo[vid[b,tb]] = 1.0
            end
        end
        if check_x(xo)
            vars = Dict{String,Float64}()
            for j in 1:nv
                vars[vnames[j]] = xo[j]
            end
            return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("improved" => true, "iters" => iter, "restart_improvements" => nimp, "window_moves" => nwin, "obj_internal" => bestobj, "obj_start" => obj0))
        end
    end
    return fallback
end