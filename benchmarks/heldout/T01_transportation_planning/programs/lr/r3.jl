function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    bud = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bud isa Real ? Float64(bud) : 30.0
    orig = lr.original
    model = orig.model
    vnames = String[string(s) for s in orig.variable_names]
    n = length(vnames)
    idx = Dict{String,Int}()
    for i in 1:n
        idx[vnames[i]] = i
    end
    lb = zeros(n); ub = ones(n); isbin = trues(n); isint = trues(n)
    vref = Dict{VariableRef,Int}()
    for v in all_variables(model)
        i = get(idx, name(v), 0)
        i == 0 && continue
        vref[v] = i
        bn = is_binary(v); itg = is_integer(v)
        l = bn ? 0.0 : -Inf
        u = bn ? 1.0 : Inf
        if is_fixed(v)
            l = fix_value(v); u = l
        else
            if has_lower_bound(v); l = max(l, lower_bound(v)); end
            if has_upper_bound(v); u = min(u, upper_bound(v)); end
        end
        lb[i] = l; ub[i] = u
        isint[i] = bn || itg
        isbin[i] = bn || (itg && l >= -1e-9 && u <= 1.0 + 1e-9)
    end
    sgn = orig.objective_sense == :Max ? -1.0 : 1.0
    cost = zeros(n)
    objf = objective_function(model)
    if objf isa GenericAffExpr
        for (v, cf) in objf.terms
            i = get(vref, v, 0)
            if i > 0; cost[i] += sgn * cf; end
        end
    elseif objf isa VariableRef
        i0 = get(vref, objf, 0)
        if i0 > 0; cost[i0] += sgn; end
    end
    rv = Vector{Vector{Int}}(); rcs = Vector{Vector{Float64}}(); rlo0 = Float64[]; rhi0 = Float64[]; rnm = String[]
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        sn = string(nameof(S))
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            f = co.func; st = co.set
            c0 = Float64(f.constant)
            lo = -Inf; hi = Inf
            if sn == "LessThan"
                hi = st.upper - c0
            elseif sn == "GreaterThan"
                lo = st.lower - c0
            elseif sn == "EqualTo"
                lo = st.value - c0; hi = lo
            elseif sn == "Interval"
                lo = st.lower - c0; hi = st.upper - c0
            else
                continue
            end
            vs = Int[]; cs = Float64[]
            for (v, cf) in f.terms
                i = get(vref, v, 0)
                (i == 0 || cf == 0.0) && continue
                push!(vs, i); push!(cs, Float64(cf))
            end
            push!(rv, vs); push!(rcs, cs); push!(rlo0, lo); push!(rhi0, hi); push!(rnm, name(cref))
        end
    end
    par = collect(1:n)
    function findp(qx0::Int)
        qroot = qx0
        while par[qroot] != qroot
            par[qroot] = par[par[qroot]]
            qroot = par[qroot]
        end
        return qroot
    end
    for r in eachindex(rv)
        vs = rv[r]; cs = rcs[r]
        if length(vs) == 2 && rlo0[r] == rhi0[r] && abs(rlo0[r]) < 1e-12 && abs(cs[1] + cs[2]) < 1e-12 && isbin[vs[1]] && isbin[vs[2]]
            a = findp(vs[1]); b = findp(vs[2])
            if a != b; par[max(a, b)] = min(a, b); end
        end
    end
    cls = zeros(Int, n)
    cmembers = Vector{Vector{Int}}()
    rootc = Dict{Int,Int}()
    for i in 1:n
        cid = 0
        if isbin[i]
            rt = findp(i)
            cid = get(rootc, rt, 0)
            if cid == 0
                push!(cmembers, Int[]); cid = length(cmembers); rootc[rt] = cid
            end
        else
            push!(cmembers, Int[]); cid = length(cmembers)
        end
        push!(cmembers[cid], i); cls[i] = cid
    end
    nC = length(cmembers)
    cfrozen = falses(nC); cfix = zeros(nC); ccost = zeros(nC)
    for c in 1:nC
        for i in cmembers[c]
            ccost[c] += cost[i]
            if !isbin[i]
                cfrozen[c] = true
            elseif lb[i] > 0.5
                cfrozen[c] = true; cfix[c] = 1.0
            elseif ub[i] < 0.5
                cfrozen[c] = true; cfix[c] = 0.0
            end
        end
    end
    rcl = Vector{Vector{Int}}(); rco = Vector{Vector{Float64}}(); rlo = Float64[]; rhi = Float64[]
    rowof = Dict{String,Int}()
    for r in eachindex(rv)
        acc = Dict{Int,Float64}()
        for k in eachindex(rv[r])
            cid = cls[rv[r][k]]
            acc[cid] = get(acc, cid, 0.0) + rcs[r][k]
        end
        cl = Int[]; cv = Float64[]
        for cid in sort!(collect(keys(acc)))
            val = acc[cid]
            if abs(val) > 1e-12
                push!(cl, cid); push!(cv, val)
            end
        end
        isempty(cl) && continue
        push!(rcl, cl); push!(rco, cv); push!(rlo, rlo0[r]); push!(rhi, rhi0[r])
        if !isempty(rnm[r]); rowof[rnm[r]] = length(rcl); end
    end
    cutl = Int[]; cutv = Float64[]
    for c in 1:nC
        if abs(ccost[c]) > 1e-12
            push!(cutl, c); push!(cutv, ccost[c])
        end
    end
    push!(rcl, cutl); push!(rco, cutv); push!(rlo, -Inf); push!(rhi, Inf)
    R = length(rcl)
    Rcut = R
    cscale = isempty(ccost) ? 1.0 : max(1.0, maximum(abs, ccost))
    cutmul = 1.0 / cscale
    cadjr = [Int[] for _ in 1:nC]; cadjc = [Float64[] for _ in 1:nC]
    for r in 1:R
        for k in eachindex(rcl[r])
            push!(cadjr[rcl[r][k]], r); push!(cadjc[rcl[r][k]], rco[r][k])
        end
    end
    crc = copy(ccost)
    lamrow = zeros(R)
    rdv = get(raw_data, "dual_variables", nothing)
    reld = try
        lr.relaxed_data
    catch
        nothing
    end
    if rdv isa AbstractVector && reld !== nothing
        for k in 1:min(length(rdv), length(reld))
            lamv = rdv[k]
            (lamv isa Real && isfinite(lamv)) || continue
            rec = reld[k]
            rr = get(rowof, string(rec.name), 0)
            rr == 0 && continue
            sg = rec.sense == :geq ? -1.0 : 1.0
            lamrow[rr] = Float64(lamv)
            for k2 in eachindex(rcl[rr])
                crc[rcl[rr][k2]] += sg * Float64(lamv) * rco[rr][k2]
            end
        end
    end
    w0 = ones(R)
    lmax = maximum(abs, lamrow)
    if lmax > 0
        for r in 1:R
            w0[r] = 1.0 + 4.0 * abs(lamrow[r]) / lmax
        end
    end
    rcmax = 0.0
    for c in 1:nC
        if !cfrozen[c]; rcmax = max(rcmax, abs(crc[c])); end
    end
    eta = 0.2 / max(rcmax, 1e-9)
    tolr = 1e-7
    function vio(qr::Int, qa::Float64)::Float64
        if qa > rhi[qr] + tolr
            return qr == Rcut ? 1.0 + (qa - rhi[qr]) * cutmul : qa - rhi[qr]
        elseif qa < rlo[qr] - tolr
            return rlo[qr] - qa
        end
        return 0.0
    end
    function rowacts(xs::Vector{Float64})
        qact = zeros(R)
        for qr in 1:R
            qs = 0.0; qcl = rcl[qr]; qco = rco[qr]
            for qk in eachindex(qcl)
                qs += qco[qk] * xs[qcl[qk]]
            end
            qact[qr] = qs
        end
        return qact
    end
    function feasx(xs::Vector{Float64})
        qact = rowacts(xs)
        for qr in 1:R
            qr == Rcut && continue
            if qact[qr] < rlo[qr] - 1e-6 || qact[qr] > rhi[qr] + 1e-6
                return false
            end
        end
        return true
    end
    function valsof(qd0)
        qv = zeros(n)
        if qd0 isa AbstractDict
            for (qk, qx) in qd0
                qi = get(idx, string(qk), 0)
                if qi > 0 && qx isa Real && isfinite(qx)
                    qv[qi] = Float64(qx)
                end
            end
        end
        return qv
    end
    function classavg(qv::Vector{Float64})
        qavg = zeros(nC)
        for qc in 1:nC
            qm = cmembers[qc]; qsum = 0.0
            for qi in qm
                qsum += qv[qi]
            end
            qavg[qc] = qsum / length(qm)
        end
        return qavg
    end
    function roundclass(qv::Vector{Float64})
        qavg = classavg(qv)
        qxv = zeros(nC)
        for qc in 1:nC
            qxv[qc] = cfrozen[qc] ? cfix[qc] : (qavg[qc] >= 0.5 ? 1.0 : 0.0)
        end
        return qxv
    end
    function todict(xs::Vector{Float64})
        qo = Dict{String,Float64}()
        for qi in 1:n
            qv = xs[cls[qi]]
            if isbin[qi]
                qv = qv >= 0.5 ? 1.0 : 0.0
            end
            qo[vnames[qi]] = qv
        end
        return qo
    end
    function greedyfix!(xs::Vector{Float64})
        qact = rowacts(xs)
        for qpass in 1:3
            for qr in 1:R
                qr == Rcut && continue
                rlo[qr] == -Inf && continue
                qg = 0
                while qg < 100
                    qg += 1
                    qa = qact[qr]
                    qneed = qa < rlo[qr] - tolr ? 1.0 : (qa > rhi[qr] + tolr ? -1.0 : 0.0)
                    qneed == 0.0 && break
                    qb = 0; qbv = Inf
                    qcl = rcl[qr]; qco = rco[qr]
                    for qk in eachindex(qcl)
                        qc = qcl[qk]
                        cfrozen[qc] && continue
                        qdd = 1.0 - 2.0 * xs[qc]
                        qco[qk] * qdd * qneed > 0 || continue
                        qsc = crc[qc] * qdd
                        if qsc < qbv; qbv = qsc; qb = qc; end
                    end
                    qb == 0 && break
                    qd = 1.0 - 2.0 * xs[qb]
                    xs[qb] += qd
                    for qj in eachindex(cadjr[qb])
                        qact[cadjr[qb][qj]] += cadjc[qb][qj] * qd
                    end
                end
            end
        end
        return xs
    end
    function wsearch!(xs::Vector{Float64}, w::Vector{Float64}, dl::Float64, mstall::Int, qseed0::UInt64, qeta::Float64)
        qseed = qseed0
        qact = rowacts(xs)
        qvpos = zeros(Int, R)
        qvl = Int[]
        for qr in 1:R
            if vio(qr, qact[qr]) > 0.0
                push!(qvl, qr); qvpos[qr] = length(qvl)
            end
        end
        qtabu = zeros(Int, nC)
        qbest = copy(xs)
        qbcnt = length(qvl)
        qit = 0
        qst = 0
        while !isempty(qvl)
            qit += 1
            qst += 1
            if (qit & 127) == 0 && time() > dl
                break
            end
            qst > mstall && break
            qseed = qseed * 0x5851f42d4c957f2d + 0x14057b7ef767814f
            qr = qvl[1 + Int((qseed >> 33) % UInt64(length(qvl)))]
            qa = qact[qr]
            qneed = qa < rlo[qr] - tolr ? 1.0 : -1.0
            qcl = rcl[qr]; qco = rco[qr]
            qbs = -Inf; qbc = 0; qts = -Inf; qtc = 0
            for qk in eachindex(qcl)
                qc = qcl[qk]
                cfrozen[qc] && continue
                qd = 1.0 - 2.0 * xs[qc]
                qco[qk] * qd * qneed > 0 || continue
                qs = -qeta * crc[qc] * qd
                qar = cadjr[qc]; qac = cadjc[qc]
                for qj in eachindex(qar)
                    q2 = qar[qj]; qa2 = qact[q2]
                    qs += w[q2] * (vio(q2, qa2) - vio(q2, qa2 + qac[qj] * qd))
                end
                if qtabu[qc] > qit
                    if qs > qts; qts = qs; qtc = qc; end
                else
                    if qs > qbs; qbs = qs; qbc = qc; end
                end
            end
            if qtc != 0 && (qbc == 0 || (qts > 0.0 && qbs <= 0.0))
                qbc = qtc; qbs = qts
            end
            if qbs <= 0.0 || qbc == 0
                for qv in qvl
                    w[qv] += 1.0
                end
            end
            qbc == 0 && continue
            qd = 1.0 - 2.0 * xs[qbc]
            xs[qbc] += qd
            qar = cadjr[qbc]; qac = cadjc[qbc]
            for qj in eachindex(qar)
                q2 = qar[qj]
                qn = qact[q2] + qac[qj] * qd
                qact[q2] = qn
                qbad = vio(q2, qn) > 0.0
                if qbad && qvpos[q2] == 0
                    push!(qvl, q2); qvpos[q2] = length(qvl)
                elseif !qbad && qvpos[q2] != 0
                    qp = qvpos[q2]; ql = qvl[end]
                    qvl[qp] = ql; qvpos[ql] = qp
                    pop!(qvl); qvpos[q2] = 0
                end
            end
            qtabu[qbc] = qit + 4 + Int((qseed >> 50) % 0x0000000000000008)
            if length(qvl) < qbcnt
                qbcnt = length(qvl); copyto!(qbest, xs); qst = 0
            end
        end
        qok = isempty(qvl)
        if !qok
            copyto!(xs, qbest)
        end
        return qok, qseed
    end
    rawv = valsof(get(raw_data, "variables", nothing))
    for c in 1:nC
        if cfrozen[c] && length(cmembers[c]) == 1 && !isbin[cmembers[c][1]]
            i = cmembers[c][1]
            val = clamp(rawv[i], lb[i], ub[i])
            if isint[i]; val = round(val); end
            cfix[c] = isfinite(val) ? val : 0.0
        end
    end
    apd = get(raw_data, "aggregate_primal", nothing)
    aggd = apd isa AbstractDict ? get(apd, "variables", nothing) : nothing
    aggok = aggd isa AbstractDict && !isempty(aggd)
    startagg = zeros(nC)
    if aggok
        aggv = valsof(aggd)
        bl = zeros(n)
        for i in 1:n
            a = aggv[i]
            bl[i] = abs(a - round(a)) <= 1e-6 ? round(a) : 0.6 * a + 0.4 * rawv[i]
        end
        startagg = roundclass(bl)
    else
        startagg = roundclass(rawv)
    end
    itsr = get(raw_data, "iterates", nothing)
    itl = itsr isa AbstractVector ? itsr : Any[]
    nit = length(itl)
    halfdl = t0 + 0.5 * budget
    lastdl = t0 + 0.85 * budget
    w = copy(w0)
    seedv = 0x9e3779b97f4a7c15
    maxstall = max(3000, 4 * nC + R)
    found = false
    bestx = copy(startagg)
    used = "none"
    nstarts = 0
    seen = Set{UInt64}()
    kk = 0
    while !found && time() < halfdl
        xs = Float64[]
        if kk == 0
            xs = copy(startagg)
        elseif kk <= nit
            itr = itl[nit - kk + 1]
            vd = itr isa AbstractDict ? get(itr, "variables", nothing) : nothing
            xs = roundclass(valsof(vd))
        elseif kk == nit + 1
            xs = roundclass(rawv)
        else
            break
        end
        kk += 1
        hx = hash(xs)
        if hx in seen
            continue
        end
        push!(seen, hx)
        ok, sd = wsearch!(xs, w, halfdl, maxstall, seedv, eta)
        seedv = sd
        nstarts += 1
        if ok
            found = true
            bestx = xs
            used = kk == 1 ? "aggregate" : (kk <= nit + 1 ? "iterate" : "subproblem")
        end
    end
    if !found
        xs0 = Float64[cfrozen[c] ? cfix[c] : 0.0 for c in 1:nC]
        greedyfix!(xs0)
        ok2, sd2 = wsearch!(xs0, w, max(lastdl, time() + 0.05), div(typemax(Int), 4), seedv, eta)
        seedv = sd2
        found = ok2
        bestx = xs0
        used = "zero_greedy"
    end
    fe = feasx(bestx)
    return Dict{String,Any}("method" => "agent_generated", "variables" => todict(bestx),
        "diagnostics" => Dict{String,Any}("feasible" => fe, "start" => used, "starts_tried" => nstarts,
            "n_classes" => nC, "objective" => sgn * 1.0 * (sum(ccost[c] * bestx[c] for c in 1:nC; init=0.0)), "elapsed" => time() - t0))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    bud = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bud isa Real ? Float64(bud) : 30.0
    origsol = Dict{String,Float64}()
    for (k, v) in feasible_solution
        origsol[string(k)] = Float64(v)
    end
    orig = lr.original
    model = orig.model
    vnames = String[string(s) for s in orig.variable_names]
    n = length(vnames)
    idx = Dict{String,Int}()
    for i in 1:n
        idx[vnames[i]] = i
    end
    lb = zeros(n); ub = ones(n); isbin = trues(n); isint = trues(n)
    vref = Dict{VariableRef,Int}()
    for v in all_variables(model)
        i = get(idx, name(v), 0)
        i == 0 && continue
        vref[v] = i
        bn = is_binary(v); itg = is_integer(v)
        l = bn ? 0.0 : -Inf
        u = bn ? 1.0 : Inf
        if is_fixed(v)
            l = fix_value(v); u = l
        else
            if has_lower_bound(v); l = max(l, lower_bound(v)); end
            if has_upper_bound(v); u = min(u, upper_bound(v)); end
        end
        lb[i] = l; ub[i] = u
        isint[i] = bn || itg
        isbin[i] = bn || (itg && l >= -1e-9 && u <= 1.0 + 1e-9)
    end
    sgn = orig.objective_sense == :Max ? -1.0 : 1.0
    cost = zeros(n)
    objf = objective_function(model)
    if objf isa GenericAffExpr
        for (v, cf) in objf.terms
            i = get(vref, v, 0)
            if i > 0; cost[i] += sgn * cf; end
        end
    elseif objf isa VariableRef
        i0 = get(vref, objf, 0)
        if i0 > 0; cost[i0] += sgn; end
    end
    rv = Vector{Vector{Int}}(); rcs = Vector{Vector{Float64}}(); rlo0 = Float64[]; rhi0 = Float64[]; rnm = String[]
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        sn = string(nameof(S))
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            f = co.func; st = co.set
            c0 = Float64(f.constant)
            lo = -Inf; hi = Inf
            if sn == "LessThan"
                hi = st.upper - c0
            elseif sn == "GreaterThan"
                lo = st.lower - c0
            elseif sn == "EqualTo"
                lo = st.value - c0; hi = lo
            elseif sn == "Interval"
                lo = st.lower - c0; hi = st.upper - c0
            else
                continue
            end
            vs = Int[]; cs = Float64[]
            for (v, cf) in f.terms
                i = get(vref, v, 0)
                (i == 0 || cf == 0.0) && continue
                push!(vs, i); push!(cs, Float64(cf))
            end
            push!(rv, vs); push!(rcs, cs); push!(rlo0, lo); push!(rhi0, hi); push!(rnm, name(cref))
        end
    end
    par = collect(1:n)
    function findp(qx0::Int)
        qroot = qx0
        while par[qroot] != qroot
            par[qroot] = par[par[qroot]]
            qroot = par[qroot]
        end
        return qroot
    end
    for r in eachindex(rv)
        vs = rv[r]; cs = rcs[r]
        if length(vs) == 2 && rlo0[r] == rhi0[r] && abs(rlo0[r]) < 1e-12 && abs(cs[1] + cs[2]) < 1e-12 && isbin[vs[1]] && isbin[vs[2]]
            a = findp(vs[1]); b = findp(vs[2])
            if a != b; par[max(a, b)] = min(a, b); end
        end
    end
    cls = zeros(Int, n)
    cmembers = Vector{Vector{Int}}()
    rootc = Dict{Int,Int}()
    for i in 1:n
        cid = 0
        if isbin[i]
            rt = findp(i)
            cid = get(rootc, rt, 0)
            if cid == 0
                push!(cmembers, Int[]); cid = length(cmembers); rootc[rt] = cid
            end
        else
            push!(cmembers, Int[]); cid = length(cmembers)
        end
        push!(cmembers[cid], i); cls[i] = cid
    end
    nC = length(cmembers)
    cfrozen = falses(nC); cfix = zeros(nC); ccost = zeros(nC)
    for c in 1:nC
        for i in cmembers[c]
            ccost[c] += cost[i]
            if !isbin[i]
                cfrozen[c] = true
            elseif lb[i] > 0.5
                cfrozen[c] = true; cfix[c] = 1.0
            elseif ub[i] < 0.5
                cfrozen[c] = true; cfix[c] = 0.0
            end
        end
    end
    rcl = Vector{Vector{Int}}(); rco = Vector{Vector{Float64}}(); rlo = Float64[]; rhi = Float64[]
    rowof = Dict{String,Int}()
    for r in eachindex(rv)
        acc = Dict{Int,Float64}()
        for k in eachindex(rv[r])
            cid = cls[rv[r][k]]
            acc[cid] = get(acc, cid, 0.0) + rcs[r][k]
        end
        cl = Int[]; cv = Float64[]
        for cid in sort!(collect(keys(acc)))
            val = acc[cid]
            if abs(val) > 1e-12
                push!(cl, cid); push!(cv, val)
            end
        end
        isempty(cl) && continue
        push!(rcl, cl); push!(rco, cv); push!(rlo, rlo0[r]); push!(rhi, rhi0[r])
        if !isempty(rnm[r]); rowof[rnm[r]] = length(rcl); end
    end
    cutl = Int[]; cutv = Float64[]
    for c in 1:nC
        if abs(ccost[c]) > 1e-12
            push!(cutl, c); push!(cutv, ccost[c])
        end
    end
    push!(rcl, cutl); push!(rco, cutv); push!(rlo, -Inf); push!(rhi, Inf)
    R = length(rcl)
    Rcut = R
    cscale = isempty(ccost) ? 1.0 : max(1.0, maximum(abs, ccost))
    cutmul = 1.0 / cscale
    cadjr = [Int[] for _ in 1:nC]; cadjc = [Float64[] for _ in 1:nC]
    for r in 1:R
        for k in eachindex(rcl[r])
            push!(cadjr[rcl[r][k]], r); push!(cadjc[rcl[r][k]], rco[r][k])
        end
    end
    crc = copy(ccost)
    lamrow = zeros(R)
    relrows = Int[]
    isrel = falses(R)
    rdv = get(raw_data, "dual_variables", nothing)
    reld = try
        lr.relaxed_data
    catch
        nothing
    end
    if reld isa AbstractVector
        for k in 1:length(reld)
            rec = reld[k]
            rr = get(rowof, string(rec.name), 0)
            rr == 0 && continue
            push!(relrows, rr)
            isrel[rr] = true
            if rdv isa AbstractVector && k <= length(rdv)
                lamv = rdv[k]
                if lamv isa Real && isfinite(lamv)
                    sg = rec.sense == :geq ? -1.0 : 1.0
                    lamrow[rr] = Float64(lamv)
                    for k2 in eachindex(rcl[rr])
                        crc[rcl[rr][k2]] += sg * Float64(lamv) * rco[rr][k2]
                    end
                end
            end
        end
    end
    w0 = ones(R)
    lmax = maximum(abs, lamrow)
    if lmax > 0
        for r in 1:R
            w0[r] = 1.0 + 4.0 * abs(lamrow[r]) / lmax
        end
    end
    rcmax = 0.0
    for c in 1:nC
        if !cfrozen[c]; rcmax = max(rcmax, abs(crc[c])); end
    end
    eta = 0.2 / max(rcmax, 1e-9)
    tolr = 1e-7
    freec = Int[c for c in 1:nC if !cfrozen[c]]
    scratchdel = zeros(R)
    function vio(qr::Int, qa::Float64)::Float64
        if qa > rhi[qr] + tolr
            return qr == Rcut ? 1.0 + (qa - rhi[qr]) * cutmul : qa - rhi[qr]
        elseif qa < rlo[qr] - tolr
            return rlo[qr] - qa
        end
        return 0.0
    end
    function rowacts(xs::Vector{Float64})
        qact = zeros(R)
        for qr in 1:R
            qs = 0.0; qcl = rcl[qr]; qco = rco[qr]
            for qk in eachindex(qcl)
                qs += qco[qk] * xs[qcl[qk]]
            end
            qact[qr] = qs
        end
        return qact
    end
    function feasx(xs::Vector{Float64})
        qact = rowacts(xs)
        for qr in 1:R
            qr == Rcut && continue
            if qact[qr] < rlo[qr] - 1e-6 || qact[qr] > rhi[qr] + 1e-6
                return false
            end
        end
        return true
    end
    function valsof(qd0)
        qv = zeros(n)
        if qd0 isa AbstractDict
            for (qk, qx) in qd0
                qi = get(idx, string(qk), 0)
                if qi > 0 && qx isa Real && isfinite(qx)
                    qv[qi] = Float64(qx)
                end
            end
        end
        return qv
    end
    function classavg(qv::Vector{Float64})
        qavg = zeros(nC)
        for qc in 1:nC
            qm = cmembers[qc]; qsum = 0.0
            for qi in qm
                qsum += qv[qi]
            end
            qavg[qc] = qsum / length(qm)
        end
        return qavg
    end
    function roundclass(qv::Vector{Float64})
        qavg = classavg(qv)
        qxv = zeros(nC)
        for qc in 1:nC
            qxv[qc] = cfrozen[qc] ? cfix[qc] : (qavg[qc] >= 0.5 ? 1.0 : 0.0)
        end
        return qxv
    end
    function todict(xs::Vector{Float64})
        qo = Dict{String,Float64}()
        for qi in 1:n
            qv = xs[cls[qi]]
            if isbin[qi]
                qv = qv >= 0.5 ? 1.0 : 0.0
            end
            qo[vnames[qi]] = qv
        end
        return qo
    end
    function objc(xs::Vector{Float64})
        qz = 0.0
        for qc in 1:nC
            qz += ccost[qc] * xs[qc]
        end
        return qz
    end
    function polish!(xs::Vector{Float64}, dl::Float64)
        qact = rowacts(xs)
        qch = true
        qpass = 0
        while qch && qpass < 50 && time() < dl
            qch = false
            qpass += 1
            for qc in 1:nC
                cfrozen[qc] && continue
                qd = 1.0 - 2.0 * xs[qc]
                ccost[qc] * qd < -1e-9 || continue
                qok = true
                qar = cadjr[qc]; qac = cadjc[qc]
                for qj in eachindex(qar)
                    q2 = qar[qj]
                    q2 == Rcut && continue
                    qn = qact[q2] + qac[qj] * qd
                    if qn < rlo[q2] - 1e-9 || qn > rhi[q2] + 1e-9
                        qok = false
                        break
                    end
                end
                if qok
                    xs[qc] += qd
                    for qj in eachindex(qar)
                        qact[qar[qj]] += qac[qj] * qd
                    end
                    qch = true
                end
            end
        end
        return xs
    end
    function polish2!(xs::Vector{Float64}, dl::Float64)
        qact = rowacts(xs)
        qch = true
        qpass = 0
        qcnt = 0
        qmoves = 0
        while qch && qpass < 30
            qch = false
            qpass += 1
            for qa in freec
                qcnt += 1
                if (qcnt & 31) == 0 && time() > dl
                    return qmoves
                end
                qda = 1.0 - 2.0 * xs[qa]
                qar = cadjr[qa]; qac = cadjc[qa]
                qnv = 0; qvr = 0; qvlen = typemax(Int)
                for qj in eachindex(qar)
                    q2 = qar[qj]
                    q2 == Rcut && continue
                    qn = qact[q2] + qac[qj] * qda
                    if qn < rlo[q2] - 1e-9 || qn > rhi[q2] + 1e-9
                        qnv += 1
                        if length(rcl[q2]) < qvlen
                            qvlen = length(rcl[q2]); qvr = q2
                        end
                    end
                end
                if qnv == 0
                    if ccost[qa] * qda < -1e-9
                        xs[qa] += qda
                        for qj in eachindex(qar)
                            qact[qar[qj]] += qac[qj] * qda
                        end
                        qch = true
                        qmoves += 1
                    end
                    continue
                end
                qnv > 3 && continue
                qbestb = 0; qbestg = -1e-9
                for qb in rcl[qvr]
                    (qb == qa || cfrozen[qb]) && continue
                    qdb = 1.0 - 2.0 * xs[qb]
                    qg = ccost[qa] * qda + ccost[qb] * qdb
                    qg < qbestg || continue
                    qbr = cadjr[qb]; qbc = cadjc[qb]
                    for qj in eachindex(qar)
                        scratchdel[qar[qj]] += qac[qj] * qda
                    end
                    for qj in eachindex(qbr)
                        scratchdel[qbr[qj]] += qbc[qj] * qdb
                    end
                    qok = true
                    for qj in eachindex(qar)
                        q2 = qar[qj]
                        q2 == Rcut && continue
                        qn = qact[q2] + scratchdel[q2]
                        if qn < rlo[q2] - 1e-9 || qn > rhi[q2] + 1e-9
                            qok = false
                            break
                        end
                    end
                    if qok
                        for qj in eachindex(qbr)
                            q2 = qbr[qj]
                            q2 == Rcut && continue
                            qn = qact[q2] + scratchdel[q2]
                            if qn < rlo[q2] - 1e-9 || qn > rhi[q2] + 1e-9
                                qok = false
                                break
                            end
                        end
                    end
                    for qj in eachindex(qar)
                        scratchdel[qar[qj]] = 0.0
                    end
                    for qj in eachindex(qbr)
                        scratchdel[qbr[qj]] = 0.0
                    end
                    if qok
                        qbestg = qg; qbestb = qb
                    end
                end
                if qbestb != 0
                    qdb = 1.0 - 2.0 * xs[qbestb]
                    xs[qa] += qda
                    for qj in eachindex(qar)
                        qact[qar[qj]] += qac[qj] * qda
                    end
                    xs[qbestb] += qdb
                    qbr = cadjr[qbestb]; qbc = cadjc[qbestb]
                    for qj in eachindex(qbr)
                        qact[qbr[qj]] += qbc[qj] * qdb
                    end
                    qch = true
                    qmoves += 1
                end
            end
        end
        return qmoves
    end
    function resolve!(xs::Vector{Float64})
        for qr in relrows
            qr == Rcut && continue
            rhi[qr] < Inf || continue
            qcl = rcl[qr]; qco = rco[qr]
            qa = 0.0
            for qk in eachindex(qcl)
                qa += qco[qk] * xs[qcl[qk]]
            end
            qg = 0
            while qa > rhi[qr] + tolr && qg < length(qcl)
                qg += 1
                qb = 0; qbk = 0; qbv = -Inf
                for qk in eachindex(qcl)
                    qc = qcl[qk]
                    (cfrozen[qc] || xs[qc] < 0.5 || qco[qk] <= 0.0) && continue
                    if crc[qc] > qbv
                        qbv = crc[qc]; qb = qc; qbk = qk
                    end
                end
                qb == 0 && break
                xs[qb] = 0.0
                qa -= qco[qbk]
            end
        end
        return xs
    end
    function wsearch!(xs::Vector{Float64}, w::Vector{Float64}, dl::Float64, mstall::Int, qseed0::UInt64, qeta::Float64, capx::Vector{Float64}, capthr::Float64)
        qseed = qseed0
        qact = rowacts(xs)
        qvpos = zeros(Int, R)
        qvl = Int[]
        for qr in 1:R
            if vio(qr, qact[qr]) > 0.0
                push!(qvl, qr); qvpos[qr] = length(qvl)
            end
        end
        capbest = capthr
        if length(qvl) == 1 && qvl[1] == Rcut && qact[Rcut] < capbest - 1e-9
            capbest = qact[Rcut]; copyto!(capx, xs)
        end
        qtabu = zeros(Int, nC)
        qbest = copy(xs)
        qbcnt = length(qvl)
        qit = 0
        qst = 0
        while !isempty(qvl)
            qit += 1
            qst += 1
            if (qit & 127) == 0 && time() > dl
                break
            end
            qst > mstall && break
            qseed = qseed * 0x5851f42d4c957f2d + 0x14057b7ef767814f
            qr = qvl[1 + Int((qseed >> 33) % UInt64(length(qvl)))]
            qa = qact[qr]
            qneed = qa < rlo[qr] - tolr ? 1.0 : -1.0
            qcl = rcl[qr]; qco = rco[qr]
            qbs = -Inf; qbc = 0; qts = -Inf; qtc = 0
            for qk in eachindex(qcl)
                qc = qcl[qk]
                cfrozen[qc] && continue
                qd = 1.0 - 2.0 * xs[qc]
                qco[qk] * qd * qneed > 0 || continue
                qs = -qeta * crc[qc] * qd
                qar = cadjr[qc]; qac = cadjc[qc]
                for qj in eachindex(qar)
                    q2 = qar[qj]; qa2 = qact[q2]
                    qs += w[q2] * (vio(q2, qa2) - vio(q2, qa2 + qac[qj] * qd))
                end
                if qtabu[qc] > qit
                    if qs > qts; qts = qs; qtc = qc; end
                else
                    if qs > qbs; qbs = qs; qbc = qc; end
                end
            end
            if qtc != 0 && (qbc == 0 || (qts > 0.0 && qbs <= 0.0))
                qbc = qtc; qbs = qts
            end
            if qbs <= 0.0 || qbc == 0
                for qv in qvl
                    w[qv] += 1.0
                end
            end
            qbc == 0 && continue
            qd = 1.0 - 2.0 * xs[qbc]
            xs[qbc] += qd
            qar = cadjr[qbc]; qac = cadjc[qbc]
            for qj in eachindex(qar)
                q2 = qar[qj]
                qn = qact[q2] + qac[qj] * qd
                qact[q2] = qn
                qbad = vio(q2, qn) > 0.0
                if qbad && qvpos[q2] == 0
                    push!(qvl, q2); qvpos[q2] = length(qvl)
                elseif !qbad && qvpos[q2] != 0
                    qp = qvpos[q2]; ql = qvl[end]
                    qvl[qp] = ql; qvpos[ql] = qp
                    pop!(qvl); qvpos[q2] = 0
                end
            end
            qtabu[qbc] = qit + 4 + Int((qseed >> 50) % 0x0000000000000008)
            if length(qvl) == 1 && qvl[1] == Rcut && qact[Rcut] < capbest - 1e-9
                capbest = qact[Rcut]; copyto!(capx, xs); qst = 0
            end
            if length(qvl) < qbcnt
                qbcnt = length(qvl); copyto!(qbest, xs); qst = 0
            end
        end
        qok = isempty(qvl)
        if !qok
            copyto!(xs, qbest)
        end
        return qok, qseed, capbest
    end
    fsv = valsof(feasible_solution)
    for c in 1:nC
        if cfrozen[c] && length(cmembers[c]) == 1 && !isbin[cmembers[c][1]]
            i = cmembers[c][1]
            cfix[c] = fsv[i]
        end
    end
    inc = roundclass(fsv)
    dl = t0 + max(0.0, 0.93 * budget - 0.15)
    if !feasx(inc)
        return Dict{String,Any}("method" => "agent_generated", "variables" => origsol,
            "diagnostics" => Dict{String,Any}("note" => "incumbent_not_reproduced"))
    end
    z0 = objc(inc)
    polish!(inc, dl)
    pm0 = polish2!(inc, dl)
    if !feasx(inc)
        inc = roundclass(fsv)
    end
    zinc = objc(inc)
    apd = get(raw_data, "aggregate_primal", nothing)
    aggd = apd isa AbstractDict ? get(apd, "variables", nothing) : nothing
    aggok = aggd isa AbstractDict && !isempty(aggd)
    aggc = aggok ? classavg(valsof(aggd)) : zeros(nC)
    Fr = Int[]
    if aggok
        for c in freec
            if aggc[c] > 1e-6 && aggc[c] < 1.0 - 1e-6
                push!(Fr, c)
            end
        end
    end
    itsr = get(raw_data, "iterates", nothing)
    itl = itsr isa AbstractVector ? itsr : Any[]
    nit = length(itl)
    seedv = 0x2545f4914f6cdd1d
    maxstall = max(2000, 2 * nC)
    epsc = 1e-5
    kr = 0
    nround = 0
    nimp = 0
    nimp_it = 0
    nimp_ins = 0
    itcnt = 0
    pmoves = pm0
    nlate = min(nit, 40)
    insl = Int[c for c in freec if ccost[c] < 0.0]
    sort!(insl, by = c -> (crc[c], c))
    insp = 1
    deltaf = 0.003
    capx = zeros(nC)
    ncap = 0
    nins = 0
    while time() < dl && !isempty(freec)
        xs = copy(inc)
        mode = 0
        tmpfz = 0
        if kr == 1 && !isempty(Fr)
            for c in Fr
                xs[c] = aggc[c] >= 0.5 ? 1.0 : 0.0
            end
            mode = 1
        elseif kr >= 2 && kr % 3 == 2 && nlate > 0
            itr = itl[nit - (itcnt % nlate)]
            itcnt += 1
            vd = itr isa AbstractDict ? get(itr, "variables", nothing) : nothing
            if vd isa AbstractDict
                xs = roundclass(valsof(vd))
                if isodd(itcnt)
                    resolve!(xs)
                end
                mode = 2
            end
        elseif kr >= 2 && kr % 3 == 0 && !isempty(insl)
            cpk = 0; tr = 0
            while tr < length(insl)
                cc = insl[insp]
                insp = insp % length(insl) + 1
                tr += 1
                if inc[cc] < 0.5
                    cpk = cc
                    break
                end
            end
            if cpk != 0
                xs[cpk] = 1.0
                for qj in eachindex(cadjr[cpk])
                    r2 = cadjr[cpk][qj]
                    (isrel[r2] && rhi[r2] < Inf) || continue
                    qcl = rcl[r2]; qco = rco[r2]
                    qa = 0.0
                    for qk in eachindex(qcl)
                        qa += qco[qk] * xs[qcl[qk]]
                    end
                    for qk in eachindex(qcl)
                        qa <= rhi[r2] + tolr && break
                        qc = qcl[qk]
                        (qc == cpk || cfrozen[qc] || xs[qc] < 0.5 || qco[qk] <= 0.0) && continue
                        xs[qc] = 0.0
                        qa -= qco[qk]
                    end
                end
                cfrozen[cpk] = true
                tmpfz = cpk
                mode = 4
                nins += 1
            end
        elseif kr >= 1
            if nit > 0 && !isempty(Fr) && kr >= 2
                itr = itl[nit - ((kr - 2) % nit)]
                vd = itr isa AbstractDict ? get(itr, "variables", nothing) : nothing
                iv = classavg(valsof(vd))
                for c in Fr
                    xs[c] = iv[c] >= 0.5 ? 1.0 : 0.0
                end
            end
            nfl = 1 + (kr % 4)
            for t in 1:nfl
                seedv = seedv * 0x5851f42d4c957f2d + 0x14057b7ef767814f
                cpick = freec[1 + Int((seedv >> 33) % UInt64(length(freec)))]
                xs[cpick] = 1.0 - xs[cpick]
            end
            mode = 3
        end
        zthr = zinc - epsc
        rhi[Rcut] = zinc - max(epsc, deltaf * max(abs(zinc), 1.0))
        wv = copy(w0)
        ok, sd, capb = wsearch!(xs, wv, dl, maxstall, seedv, eta, capx, zthr)
        seedv = sd
        if tmpfz != 0
            cfrozen[tmpfz] = false
        end
        rhi[Rcut] = Inf
        nround += 1
        cand = Float64[]
        if ok && feasx(xs) && objc(xs) < zinc - 1e-9
            cand = copy(xs)
        end
        if capb < zthr && feasx(capx) && objc(capx) < zinc - 1e-9
            if isempty(cand) || objc(capx) < objc(cand) - 1e-9
                cand = copy(capx)
                ncap += 1
            end
        end
        if ok
            deltaf = min(deltaf * 1.5, 0.05)
        elseif isempty(cand)
            deltaf = max(deltaf * 0.85, 0.0005)
        end
        improved = false
        if !isempty(cand)
            xsave = copy(cand)
            polish!(cand, dl)
            pmoves += polish2!(cand, dl)
            if !feasx(cand)
                cand = xsave
            end
            if feasx(cand) && objc(cand) < zinc - 1e-9
                inc = cand
                zinc = objc(cand)
                nimp += 1
                if mode == 2
                    nimp_it += 1
                elseif mode == 4
                    nimp_ins += 1
                end
                improved = true
            end
        end
        kr = improved ? 0 : kr + 1
    end
    rhi[Rcut] = Inf
    if zinc < z0 - 1e-9 && feasx(inc)
        return Dict{String,Any}("method" => "agent_generated", "variables" => todict(inc),
            "diagnostics" => Dict{String,Any}("rounds" => nround, "improvements" => nimp, "iterate_improvements" => nimp_it, "insert_improvements" => nimp_ins, "insert_rounds" => nins, "captures" => ncap, "pair_moves" => pmoves, "z_start" => sgn * z0, "z_final" => sgn * zinc, "elapsed" => time() - t0))
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => origsol,
        "diagnostics" => Dict{String,Any}("rounds" => nround, "improvements" => 0, "z_start" => sgn * z0, "elapsed" => time() - t0))
end