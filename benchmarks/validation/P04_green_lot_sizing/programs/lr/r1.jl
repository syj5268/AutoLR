function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = 30.0
    bv = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv isa Real && isfinite(Float64(bv)) && bv > 0
        budget = Float64(bv)
    end
    EPS = 1e-6
    tofl(x) = (x isa Real && isfinite(Float64(x))) ? Float64(x) : NaN
    pint(s) = (zz_ = tryparse(Int, s); zz_ === nothing ? 0 : zz_)
    model = lr.original.model
    vnames = [string(v) for v in lr.original.variable_names]
    nV = length(vnames)
    vidx = Dict{String,Int}()
    for i in 1:nV
        vidx[vnames[i]] = i
    end
    vkind = zeros(Int, nV); vj = zeros(Int, nV); vt = zeros(Int, nV); vm = zeros(Int, nV)
    for i in 1:nV
        p = split(vnames[i], "_")
        if length(p) == 4 && (p[1] == "X" || p[1] == "Y")
            a1 = pint(p[2]); a2 = pint(p[3]); a3 = pint(p[4])
            if a1 > 0 && a2 > 0 && a3 > 0
                vkind[i] = p[1] == "X" ? 1 : 2
                vj[i] = a1; vt[i] = a2; vm[i] = a3
            end
        elseif length(p) == 3 && p[1] == "I"
            a1 = pint(p[2]); a2 = pint(p[3])
            if a1 > 0 && a2 > 0
                vkind[i] = 3; vj[i] = a1; vt[i] = a2
            end
        elseif length(p) == 2 && p[1] == "P"
            a1 = pint(p[2])
            if a1 > 0
                vkind[i] = 4; vm[i] = a1
            end
        end
    end
    nJ = max(1, maximum(vj; init=0)); nT = max(1, maximum(vt; init=0)); nM = max(1, maximum(vm; init=0))
    xid = zeros(Int, nJ, nT, nM); yid = zeros(Int, nJ, nT, nM); iid = zeros(Int, nJ, nT); pid = zeros(Int, nM)
    for i in 1:nV
        k = vkind[i]
        if k == 1
            xid[vj[i], vt[i], vm[i]] = i
        elseif k == 2
            yid[vj[i], vt[i], vm[i]] = i
        elseif k == 3
            iid[vj[i], vt[i]] = i
        elseif k == 4
            pid[vm[i]] = i
        end
    end
    capable = falses(nJ, nT, nM)
    for j in 1:nJ, t in 1:nT, m in 1:nM
        capable[j, t, m] = xid[j, t, m] > 0 && yid[j, t, m] > 0
    end
    objc = zeros(nV)
    SC = zeros(nJ, nT, nM); PC = zeros(nJ, nT, nM); HC = zeros(nJ, nT); BC = zeros(nM)
    objf = objective_function(model)
    objconst = Float64(objf.constant)
    for (v, c) in objf.terms
        i = get(vidx, name(v), 0)
        i == 0 && continue
        objc[i] += Float64(c)
        k = vkind[i]
        if k == 1
            PC[vj[i], vt[i], vm[i]] += Float64(c)
        elseif k == 2
            SC[vj[i], vt[i], vm[i]] += Float64(c)
        elseif k == 3
            HC[vj[i], vt[i]] += Float64(c)
        elseif k == 4
            BC[vm[i]] += Float64(c)
        end
    end
    PT = zeros(nJ, nT, nM); ST = zeros(nJ, nT, nM); PE = zeros(nJ, nT, nM); SE = zeros(nJ, nT, nM)
    BMa = fill(Inf, nJ, nT, nM); Dm = zeros(nJ, nT); CA = fill(Inf, nM, nT); EM = fill(Inf, nT)
    rows_idx = Vector{Vector{Int}}(); rows_coef = Vector{Vector{Float64}}(); rows_rhs = Float64[]; rows_sense = Int[]
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        sstr = string(S)
        sn = occursin("LessThan", sstr) ? 1 : (occursin("GreaterThan", sstr) ? 2 : (occursin("EqualTo", sstr) ? 3 : 0))
        sn == 0 && continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            rhs = Float64(normalized_rhs(cref))
            ids = Int[]; cfs = Float64[]
            for (v, c) in co.func.terms
                i = get(vidx, name(v), 0)
                i == 0 && continue
                push!(ids, i); push!(cfs, Float64(c))
            end
            push!(rows_idx, ids); push!(rows_coef, cfs); push!(rows_rhs, rhs); push!(rows_sense, sn)
            p = split(name(cref), "_")
            isempty(p) && continue
            if p[1] == "capacity" && length(p) == 3 && sn == 1
                m = pint(p[2]); t = pint(p[3])
                if 1 <= m <= nM && 1 <= t <= nT
                    CA[m, t] = rhs
                end
                for k in eachindex(ids)
                    i = ids[k]
                    if vkind[i] == 1
                        PT[vj[i], vt[i], vm[i]] = cfs[k]
                    elseif vkind[i] == 2
                        ST[vj[i], vt[i], vm[i]] = cfs[k]
                    end
                end
            elseif p[1] == "emission" && length(p) == 2 && sn == 1
                t = pint(p[2])
                if 1 <= t <= nT
                    EM[t] = rhs
                end
                for k in eachindex(ids)
                    i = ids[k]
                    if vkind[i] == 1
                        PE[vj[i], vt[i], vm[i]] = cfs[k]
                    elseif vkind[i] == 2
                        SE[vj[i], vt[i], vm[i]] = cfs[k]
                    end
                end
            elseif p[1] == "balance" && length(p) == 3 && sn == 3
                j = pint(p[2]); t = pint(p[3])
                if 1 <= j <= nJ && 1 <= t <= nT
                    Dm[j, t] = rhs
                end
            elseif p[1] == "bigM" && length(p) == 4 && sn == 1
                a = 0.0; b = 0.0; jj = 0; tt = 0; mm = 0
                for k in eachindex(ids)
                    i = ids[k]
                    if vkind[i] == 1
                        a = cfs[k]; jj = vj[i]; tt = vt[i]; mm = vm[i]
                    elseif vkind[i] == 2
                        b = cfs[k]
                    end
                end
                if jj > 0 && a > 1e-12
                    BMa[jj, tt, mm] = max(0.0, (rhs - b) / a)
                end
            end
        end
    end
    LAM = zeros(nM, nT); MU = zeros(nT)
    dv = get(raw_data, "dual_variables", nothing)
    rdat = lr.relaxed_data
    if dv isa AbstractVector
        for i in 1:min(length(dv), length(rdat))
            val = tofl(dv[i])
            isfinite(val) || continue
            p = split(string(rdat[i].name), "_")
            if p[1] == "capacity" && length(p) == 3
                m = pint(p[2]); t = pint(p[3])
                if 1 <= m <= nM && 1 <= t <= nT
                    LAM[m, t] = abs(val)
                end
            elseif p[1] == "emission" && length(p) == 2
                t = pint(p[2])
                if 1 <= t <= nT
                    MU[t] = abs(val)
                end
            end
        end
    end
    agv = nothing
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        tmpv = get(ap, "variables", nothing)
        if tmpv isa AbstractDict
            agv = tmpv
        end
    end
    lsv = get(raw_data, "variables", nothing)
    if !(lsv isa AbstractDict)
        lsv = nothing
    end
    function getb(nm)
        v = NaN
        if agv !== nothing && haskey(agv, nm)
            v = tofl(agv[nm])
        end
        if !isfinite(v) && lsv !== nothing && haskey(lsv, nm)
            v = tofl(lsv[nm])
        end
        return isfinite(v) ? clamp(v, 0.0, 1.0) : 0.0
    end
    YB = zeros(nJ, nT, nM); PB = zeros(nM)
    for j in 1:nJ, t in 1:nT, m in 1:nM
        capable[j, t, m] && (YB[j, t, m] = getb(vnames[yid[j, t, m]]))
    end
    bought0 = falses(nM)
    for m in 1:nM
        if pid[m] > 0
            PB[m] = getb(vnames[pid[m]])
            bought0[m] = PB[m] > 0.5
        end
    end
    function feas(xv)
        for r in eachindex(rows_rhs)
            ids = rows_idx[r]; cf = rows_coef[r]
            sm = 0.0
            for k in eachindex(ids)
                sm += cf[k] * xv[ids[k]]
            end
            rh = rows_rhs[r]
            tol = 1e-6 * max(1.0, abs(rh))
            sg = rows_sense[r]
            if sg == 1
                sm - rh > tol && return false
            elseif sg == 2
                rh - sm > tol && return false
            else
                abs(sm - rh) > tol && return false
            end
        end
        for i in 1:nV
            (isfinite(xv[i]) && xv[i] >= -1e-9) || return false
        end
        return true
    end
    function assemble(X, Y)
        xv = zeros(nV)
        used = falses(nM)
        for j in 1:nJ, t in 1:nT, m in 1:nM
            capable[j, t, m] || continue
            if Y[j, t, m] && X[j, t, m] > 1e-12
                xv[xid[j, t, m]] = X[j, t, m]; xv[yid[j, t, m]] = 1.0; used[m] = true
            end
        end
        for j in 1:nJ
            cinv = 0.0
            for t in 1:nT
                pr = 0.0
                for m in 1:nM
                    capable[j, t, m] && (pr += xv[xid[j, t, m]])
                end
                cinv = cinv + pr - Dm[j, t]
                cinv < 0.0 && (cinv = 0.0)
                iid[j, t] > 0 && (xv[iid[j, t]] = cinv)
            end
        end
        for m in 1:nM
            (pid[m] > 0 && used[m]) && (xv[pid[m]] = 1.0)
        end
        cost = objconst
        for i in 1:nV
            cost += objc[i] * xv[i]
        end
        return xv, cost
    end
    function prep!(U, fs, uc, j, rc, re, bought, lam, mu, beta)
        for t in 1:nT, m in 1:nM
            U[t, m] = -1.0; fs[t, m] = Inf; uc[t, m] = Inf
            capable[j, t, m] || continue
            ac = rc[m, t] - ST[j, t, m] - EPS
            ae = re[t] - SE[j, t, m] - EPS
            (ac < 0.0 || ae < 0.0) && continue
            q = BMa[j, t, m]
            PT[j, t, m] > 1e-12 && (q = min(q, ac / PT[j, t, m]))
            PE[j, t, m] > 1e-12 && (q = min(q, ae / PE[j, t, m]))
            q <= 1e-9 && continue
            U[t, m] = q
            f = (SC[j, t, m] + lam[m, t] * ST[j, t, m] + mu[t] * SE[j, t, m]) * (1.0 - beta * YB[j, t, m])
            (pid[m] > 0 && !bought[m]) && (f += BC[m])
            fs[t, m] = f
            uc[t, m] = PC[j, t, m] + lam[m, t] * PT[j, t, m] + mu[t] * PE[j, t, m]
        end
        return nothing
    end
    function addlot!(X, Y, rc, re, bought, j, t, m, q)
        if !Y[j, t, m]
            Y[j, t, m] = true
            rc[m, t] -= ST[j, t, m]; re[t] -= SE[j, t, m]
        end
        X[j, t, m] += q
        rc[m, t] -= PT[j, t, m] * q; re[t] -= PE[j, t, m] * q
        pid[m] > 0 && (bought[m] = true)
        return nothing
    end
    function greedy_item!(X, Y, rc, re, bought, j, U, fs, uc)
        B = 0.0
        plan = Tuple{Int,Int,Float64}[]
        for t in nT:-1:1
            B += Dm[j, t]
            B <= 1e-9 && continue
            bm = 0; bcst = Inf; gm = 0; gU = 0.0
            for m in 1:nM
                U[t, m] <= 0.0 && continue
                if U[t, m] >= B
                    c = fs[t, m] + uc[t, m] * B
                    if c < bcst
                        bcst = c; bm = m
                    end
                end
                if U[t, m] > gU
                    gU = U[t, m]; gm = m
                end
            end
            if bm > 0
                push!(plan, (t, bm, B)); B = 0.0
            elseif gm > 0
                push!(plan, (t, gm, gU)); B -= gU
            end
        end
        B > 1e-9 && return false
        for (t, m, q) in plan
            addlot!(X, Y, rc, re, bought, j, t, m, q)
        end
        return true
    end
    function run_seq(order, lam, mu, beta, b0, greedy_all)
        X = zeros(nJ, nT, nM); Y = falses(nJ, nT, nM)
        rc = copy(CA); re = copy(EM); bought = copy(b0)
        U = zeros(nT, nM); fs = zeros(nT, nM); uc = zeros(nT, nM)
        best = zeros(nT + 1); ps = zeros(Int, nT + 1); pm = zeros(Int, nT + 1); ch = zeros(nT)
        for j in order
            prep!(U, fs, uc, j, rc, re, bought, lam, mu, beta)
            done = false
            if !greedy_all
                ch[1] = 0.0
                for t in 2:nT
                    ch[t] = ch[t - 1] + HC[j, t - 1]
                end
                fill!(best, Inf); best[1] = 0.0; fill!(ps, 0); fill!(pm, 0)
                for e in 1:nT
                    if Dm[j, e] <= 1e-12 && best[e] < best[e + 1]
                        best[e + 1] = best[e]; ps[e + 1] = 0; pm[e + 1] = 0
                    end
                    Q = 0.0; W = 0.0
                    for s in e:-1:1
                        Q += Dm[j, s]; W += Dm[j, s] * ch[s]
                        isfinite(best[s]) || continue
                        Q <= 1e-12 && continue
                        hold = W - ch[s] * Q
                        for m in 1:nM
                            U[s, m] < Q - 1e-9 && continue
                            c = best[s] + fs[s, m] + uc[s, m] * Q + hold
                            if c < best[e + 1]
                                best[e + 1] = c; ps[e + 1] = s; pm[e + 1] = m
                            end
                        end
                    end
                end
                if isfinite(best[nT + 1])
                    e = nT
                    while e >= 1
                        s = ps[e + 1]
                        if s == 0
                            e -= 1
                            continue
                        end
                        m = pm[e + 1]
                        Q = 0.0
                        for k in s:e
                            Q += Dm[j, k]
                        end
                        addlot!(X, Y, rc, re, bought, j, s, m, Q)
                        e = s - 1
                    end
                    done = true
                end
            end
            if !done
                done = greedy_item!(X, Y, rc, re, bought, j, U, fs, uc)
            end
            done || return (false, X, Y, j)
        end
        return (true, X, Y, 0)
    end
    function run_inter(lam, mu, beta, b0)
        X = zeros(nJ, nT, nM); Y = falses(nJ, nT, nM)
        rc = copy(CA); re = copy(EM); bought = copy(b0)
        U = zeros(nT, nM); fs = zeros(nT, nM); uc = zeros(nT, nM)
        B = zeros(nJ)
        for t in nT:-1:1
            for j in 1:nJ
                B[j] += Dm[j, t]
            end
            ordt = sort(collect(1:nJ), by = jj -> (-B[jj], jj))
            for j in ordt
                B[j] <= 1e-9 && continue
                prep!(U, fs, uc, j, rc, re, bought, lam, mu, beta)
                bm = 0; bcst = Inf; gm = 0; gU = 0.0
                for m in 1:nM
                    U[t, m] <= 0.0 && continue
                    if U[t, m] >= B[j]
                        c = fs[t, m] + uc[t, m] * B[j]
                        if c < bcst
                            bcst = c; bm = m
                        end
                    end
                    if U[t, m] > gU
                        gU = U[t, m]; gm = m
                    end
                end
                if bm > 0
                    addlot!(X, Y, rc, re, bought, j, t, bm, B[j]); B[j] = 0.0
                elseif gm > 0
                    addlot!(X, Y, rc, re, bought, j, t, gm, gU); B[j] -= gU
                end
            end
        end
        return (all(b -> b <= 1e-9, B), X, Y, 0)
    end
    function evalres(res)
        res[1] || return (false, Float64[], Inf)
        xa, cst = assemble(res[2], res[3])
        return (feas(xa), xa, cst)
    end
    R_ncap = zeros(Int, nJ)
    for j in 1:nJ, m in 1:nM
        any(capable[j, t, m] for t in 1:nT) && (R_ncap[j] += 1)
    end
    R_score = [sum(Dm[j, t] for t in 1:nT) / max(1, R_ncap[j]) for j in 1:nJ]
    R_base = sort(collect(1:nJ), by = jj -> (-R_score[jj], jj))
    R_found = false; R_xv = zeros(nV); R_cost = Inf; R_mode = "none"; R_tries = 0
    R_last = nothing
    R_order = copy(R_base)
    while R_tries < 2 * nJ + 2 && (time() - tstart) < 0.5 * budget
        R_tries += 1
        R_res = run_seq(R_order, LAM, MU, 0.5, bought0, false)
        R_last = R_res
        if R_res[1]
            R_ev = evalres(R_res)
            if R_ev[1]
                R_found = true; R_xv = R_ev[2]; R_cost = R_ev[3]; R_mode = "dp_seq"
            end
            break
        end
        R_fj = R_res[4]
        R_fj == 0 && break
        R_order = vcat([R_fj], filter(x -> x != R_fj, R_order))
    end
    zl = zeros(nM, nT); zm = zeros(nT)
    if !R_found
        R_res2 = run_seq(R_base, zl, zm, 0.0, bought0, false); R_last = R_res2
        R_ev2 = evalres(R_res2)
        if R_ev2[1]
            R_found = true; R_xv = R_ev2[2]; R_cost = R_ev2[3]; R_mode = "dp_noprice"
        end
    end
    if !R_found
        R_res3 = run_seq(R_base, LAM, MU, 0.5, bought0, true); R_last = R_res3
        R_ev3 = evalres(R_res3)
        if R_ev3[1]
            R_found = true; R_xv = R_ev3[2]; R_cost = R_ev3[3]; R_mode = "greedy_seq"
        end
    end
    if !R_found
        R_res4 = run_inter(LAM, MU, 0.5, bought0); R_last = R_res4
        R_ev4 = evalres(R_res4)
        if R_ev4[1]
            R_found = true; R_xv = R_ev4[2]; R_cost = R_ev4[3]; R_mode = "interleaved"
        end
    end
    if !R_found
        R_res5 = run_inter(zl, zm, 0.0, falses(nM)); R_last = R_res5
        R_ev5 = evalres(R_res5)
        if R_ev5[1]
            R_found = true; R_xv = R_ev5[2]; R_cost = R_ev5[3]; R_mode = "interleaved0"
        end
    end
    if !R_found && R_last !== nothing
        R_xv = assemble(R_last[2], R_last[3])[1]
        R_mode = "unverified_fallback"
    end
    R_out = Dict{String,Float64}()
    for i in 1:nV
        R_out[vnames[i]] = R_xv[i]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => R_out,
        "diagnostics" => Dict{String,Any}("mode" => R_mode, "tries" => R_tries, "cost" => (isfinite(R_cost) ? R_cost : -1.0)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = 30.0
    bv = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv isa Real && isfinite(Float64(bv)) && bv > 0
        budget = Float64(bv)
    end
    EPS = 1e-6
    tofl(x) = (x isa Real && isfinite(Float64(x))) ? Float64(x) : NaN
    pint(s) = (zz_ = tryparse(Int, s); zz_ === nothing ? 0 : zz_)
    model = lr.original.model
    vnames = [string(v) for v in lr.original.variable_names]
    nV = length(vnames)
    vidx = Dict{String,Int}()
    for i in 1:nV
        vidx[vnames[i]] = i
    end
    vkind = zeros(Int, nV); vj = zeros(Int, nV); vt = zeros(Int, nV); vm = zeros(Int, nV)
    for i in 1:nV
        p = split(vnames[i], "_")
        if length(p) == 4 && (p[1] == "X" || p[1] == "Y")
            a1 = pint(p[2]); a2 = pint(p[3]); a3 = pint(p[4])
            if a1 > 0 && a2 > 0 && a3 > 0
                vkind[i] = p[1] == "X" ? 1 : 2
                vj[i] = a1; vt[i] = a2; vm[i] = a3
            end
        elseif length(p) == 3 && p[1] == "I"
            a1 = pint(p[2]); a2 = pint(p[3])
            if a1 > 0 && a2 > 0
                vkind[i] = 3; vj[i] = a1; vt[i] = a2
            end
        elseif length(p) == 2 && p[1] == "P"
            a1 = pint(p[2])
            if a1 > 0
                vkind[i] = 4; vm[i] = a1
            end
        end
    end
    nJ = max(1, maximum(vj; init=0)); nT = max(1, maximum(vt; init=0)); nM = max(1, maximum(vm; init=0))
    xid = zeros(Int, nJ, nT, nM); yid = zeros(Int, nJ, nT, nM); iid = zeros(Int, nJ, nT); pid = zeros(Int, nM)
    for i in 1:nV
        k = vkind[i]
        if k == 1
            xid[vj[i], vt[i], vm[i]] = i
        elseif k == 2
            yid[vj[i], vt[i], vm[i]] = i
        elseif k == 3
            iid[vj[i], vt[i]] = i
        elseif k == 4
            pid[vm[i]] = i
        end
    end
    capable = falses(nJ, nT, nM)
    for j in 1:nJ, t in 1:nT, m in 1:nM
        capable[j, t, m] = xid[j, t, m] > 0 && yid[j, t, m] > 0
    end
    objc = zeros(nV)
    SC = zeros(nJ, nT, nM); PC = zeros(nJ, nT, nM); HC = zeros(nJ, nT); BC = zeros(nM)
    objf = objective_function(model)
    objconst = Float64(objf.constant)
    for (v, c) in objf.terms
        i = get(vidx, name(v), 0)
        i == 0 && continue
        objc[i] += Float64(c)
        k = vkind[i]
        if k == 1
            PC[vj[i], vt[i], vm[i]] += Float64(c)
        elseif k == 2
            SC[vj[i], vt[i], vm[i]] += Float64(c)
        elseif k == 3
            HC[vj[i], vt[i]] += Float64(c)
        elseif k == 4
            BC[vm[i]] += Float64(c)
        end
    end
    PT = zeros(nJ, nT, nM); ST = zeros(nJ, nT, nM); PE = zeros(nJ, nT, nM); SE = zeros(nJ, nT, nM)
    BMa = fill(Inf, nJ, nT, nM); Dm = zeros(nJ, nT); CA = fill(Inf, nM, nT); EM = fill(Inf, nT)
    rows_idx = Vector{Vector{Int}}(); rows_coef = Vector{Vector{Float64}}(); rows_rhs = Float64[]; rows_sense = Int[]
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        sstr = string(S)
        sn = occursin("LessThan", sstr) ? 1 : (occursin("GreaterThan", sstr) ? 2 : (occursin("EqualTo", sstr) ? 3 : 0))
        sn == 0 && continue
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            rhs = Float64(normalized_rhs(cref))
            ids = Int[]; cfs = Float64[]
            for (v, c) in co.func.terms
                i = get(vidx, name(v), 0)
                i == 0 && continue
                push!(ids, i); push!(cfs, Float64(c))
            end
            push!(rows_idx, ids); push!(rows_coef, cfs); push!(rows_rhs, rhs); push!(rows_sense, sn)
            p = split(name(cref), "_")
            isempty(p) && continue
            if p[1] == "capacity" && length(p) == 3 && sn == 1
                m = pint(p[2]); t = pint(p[3])
                if 1 <= m <= nM && 1 <= t <= nT
                    CA[m, t] = rhs
                end
                for k in eachindex(ids)
                    i = ids[k]
                    if vkind[i] == 1
                        PT[vj[i], vt[i], vm[i]] = cfs[k]
                    elseif vkind[i] == 2
                        ST[vj[i], vt[i], vm[i]] = cfs[k]
                    end
                end
            elseif p[1] == "emission" && length(p) == 2 && sn == 1
                t = pint(p[2])
                if 1 <= t <= nT
                    EM[t] = rhs
                end
                for k in eachindex(ids)
                    i = ids[k]
                    if vkind[i] == 1
                        PE[vj[i], vt[i], vm[i]] = cfs[k]
                    elseif vkind[i] == 2
                        SE[vj[i], vt[i], vm[i]] = cfs[k]
                    end
                end
            elseif p[1] == "balance" && length(p) == 3 && sn == 3
                j = pint(p[2]); t = pint(p[3])
                if 1 <= j <= nJ && 1 <= t <= nT
                    Dm[j, t] = rhs
                end
            elseif p[1] == "bigM" && length(p) == 4 && sn == 1
                a = 0.0; b = 0.0; jj = 0; tt = 0; mm = 0
                for k in eachindex(ids)
                    i = ids[k]
                    if vkind[i] == 1
                        a = cfs[k]; jj = vj[i]; tt = vt[i]; mm = vm[i]
                    elseif vkind[i] == 2
                        b = cfs[k]
                    end
                end
                if jj > 0 && a > 1e-12
                    BMa[jj, tt, mm] = max(0.0, (rhs - b) / a)
                end
            end
        end
    end
    LAM = zeros(nM, nT); MU = zeros(nT)
    dv = get(raw_data, "dual_variables", nothing)
    rdat = lr.relaxed_data
    if dv isa AbstractVector
        for i in 1:min(length(dv), length(rdat))
            val = tofl(dv[i])
            isfinite(val) || continue
            p = split(string(rdat[i].name), "_")
            if p[1] == "capacity" && length(p) == 3
                m = pint(p[2]); t = pint(p[3])
                if 1 <= m <= nM && 1 <= t <= nT
                    LAM[m, t] = abs(val)
                end
            elseif p[1] == "emission" && length(p) == 2
                t = pint(p[2])
                if 1 <= t <= nT
                    MU[t] = abs(val)
                end
            end
        end
    end
    agv = nothing
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        tmpv = get(ap, "variables", nothing)
        if tmpv isa AbstractDict
            agv = tmpv
        end
    end
    lsv = get(raw_data, "variables", nothing)
    if !(lsv isa AbstractDict)
        lsv = nothing
    end
    function getb(nm)
        v = NaN
        if agv !== nothing && haskey(agv, nm)
            v = tofl(agv[nm])
        end
        if !isfinite(v) && lsv !== nothing && haskey(lsv, nm)
            v = tofl(lsv[nm])
        end
        return isfinite(v) ? clamp(v, 0.0, 1.0) : 0.0
    end
    YB = zeros(nJ, nT, nM)
    for j in 1:nJ, t in 1:nT, m in 1:nM
        capable[j, t, m] && (YB[j, t, m] = getb(vnames[yid[j, t, m]]))
    end
    bought0 = falses(nM)
    for m in 1:nM
        if pid[m] > 0
            bought0[m] = getb(vnames[pid[m]]) > 0.5
        end
    end
    function feas(xv)
        for r in eachindex(rows_rhs)
            ids = rows_idx[r]; cf = rows_coef[r]
            sm = 0.0
            for k in eachindex(ids)
                sm += cf[k] * xv[ids[k]]
            end
            rh = rows_rhs[r]
            tol = 1e-6 * max(1.0, abs(rh))
            sg = rows_sense[r]
            if sg == 1
                sm - rh > tol && return false
            elseif sg == 2
                rh - sm > tol && return false
            else
                abs(sm - rh) > tol && return false
            end
        end
        for i in 1:nV
            (isfinite(xv[i]) && xv[i] >= -1e-9) || return false
        end
        return true
    end
    function assemble(X, Y)
        xv = zeros(nV)
        used = falses(nM)
        for j in 1:nJ, t in 1:nT, m in 1:nM
            capable[j, t, m] || continue
            if Y[j, t, m] && X[j, t, m] > 1e-12
                xv[xid[j, t, m]] = X[j, t, m]; xv[yid[j, t, m]] = 1.0; used[m] = true
            end
        end
        for j in 1:nJ
            cinv = 0.0
            for t in 1:nT
                pr = 0.0
                for m in 1:nM
                    capable[j, t, m] && (pr += xv[xid[j, t, m]])
                end
                cinv = cinv + pr - Dm[j, t]
                cinv < 0.0 && (cinv = 0.0)
                iid[j, t] > 0 && (xv[iid[j, t]] = cinv)
            end
        end
        for m in 1:nM
            (pid[m] > 0 && used[m]) && (xv[pid[m]] = 1.0)
        end
        cost = objconst
        for i in 1:nV
            cost += objc[i] * xv[i]
        end
        return xv, cost
    end
    function usage(X, Y)
        rc = copy(CA); re = copy(EM)
        for j in 1:nJ, t in 1:nT, m in 1:nM
            (capable[j, t, m] && Y[j, t, m]) || continue
            rc[m, t] -= ST[j, t, m] + PT[j, t, m] * X[j, t, m]
            re[t] -= SE[j, t, m] + PE[j, t, m] * X[j, t, m]
        end
        return rc, re
    end
    function prep!(U, fs, uc, j, rc, re, bought, lam, mu, beta)
        for t in 1:nT, m in 1:nM
            U[t, m] = -1.0; fs[t, m] = Inf; uc[t, m] = Inf
            capable[j, t, m] || continue
            ac = rc[m, t] - ST[j, t, m] - EPS
            ae = re[t] - SE[j, t, m] - EPS
            (ac < 0.0 || ae < 0.0) && continue
            q = BMa[j, t, m]
            PT[j, t, m] > 1e-12 && (q = min(q, ac / PT[j, t, m]))
            PE[j, t, m] > 1e-12 && (q = min(q, ae / PE[j, t, m]))
            q <= 1e-9 && continue
            U[t, m] = q
            f = (SC[j, t, m] + lam[m, t] * ST[j, t, m] + mu[t] * SE[j, t, m]) * (1.0 - beta * YB[j, t, m])
            (pid[m] > 0 && !bought[m]) && (f += BC[m])
            fs[t, m] = f
            uc[t, m] = PC[j, t, m] + lam[m, t] * PT[j, t, m] + mu[t] * PE[j, t, m]
        end
        return nothing
    end
    function addlot!(X, Y, rc, re, bought, j, t, m, q)
        if !Y[j, t, m]
            Y[j, t, m] = true
            rc[m, t] -= ST[j, t, m]; re[t] -= SE[j, t, m]
        end
        X[j, t, m] += q
        rc[m, t] -= PT[j, t, m] * q; re[t] -= PE[j, t, m] * q
        pid[m] > 0 && (bought[m] = true)
        return nothing
    end
    function greedy_item!(X, Y, rc, re, bought, j, U, fs, uc)
        B = 0.0
        plan = Tuple{Int,Int,Float64}[]
        for t in nT:-1:1
            B += Dm[j, t]
            B <= 1e-9 && continue
            bm = 0; bcst = Inf; gm = 0; gU = 0.0
            for m in 1:nM
                U[t, m] <= 0.0 && continue
                if U[t, m] >= B
                    c = fs[t, m] + uc[t, m] * B
                    if c < bcst
                        bcst = c; bm = m
                    end
                end
                if U[t, m] > gU
                    gU = U[t, m]; gm = m
                end
            end
            if bm > 0
                push!(plan, (t, bm, B)); B = 0.0
            elseif gm > 0
                push!(plan, (t, gm, gU)); B -= gU
            end
        end
        B > 1e-9 && return false
        for (t, m, q) in plan
            addlot!(X, Y, rc, re, bought, j, t, m, q)
        end
        return true
    end
    WU = zeros(nT, nM); Wfs = zeros(nT, nM); Wuc = zeros(nT, nM)
    Wbest = zeros(nT + 1); Wps = zeros(Int, nT + 1); Wpm = zeros(Int, nT + 1); Wch = zeros(nT)
    LBc = Float64[]; LBb = Float64[]; LBp = Int[]; LBm = Int[]; LBq = Float64[]; LBt = Int[]
    Lcur = Int[]; Lnxt = Int[]; Lkeep = Int[]; LcapPre = zeros(nT + 1)
    LKCAP = 40
    LNUSE = Ref(0)
    function lbl_item(j, U, fs, uc)
        empty!(LBc); empty!(LBb); empty!(LBp); empty!(LBm); empty!(LBq); empty!(LBt)
        LcapPre[1] = 0.0
        for t in 1:nT
            mx = 0.0
            for m in 1:nM
                U[t, m] > mx && (mx = U[t, m])
            end
            LcapPre[t + 1] = LcapPre[t] + mx
        end
        push!(LBc, 0.0); push!(LBb, 0.0); push!(LBp, 0); push!(LBm, 0); push!(LBq, 0.0); push!(LBt, nT + 1)
        empty!(Lcur); push!(Lcur, 1)
        for t in nT:-1:1
            empty!(Lnxt)
            lim = LcapPre[t] + 1e-9
            for li in Lcur
                c0 = LBc[li] + HC[j, t] * LBb[li]
                B = LBb[li] + Dm[j, t]
                if B <= lim
                    push!(LBc, c0); push!(LBb, B); push!(LBp, li); push!(LBm, 0); push!(LBq, 0.0); push!(LBt, t)
                    push!(Lnxt, length(LBc))
                end
                B <= 1e-9 && continue
                for m in 1:nM
                    u = U[t, m]
                    u <= 1e-9 && continue
                    q = 0.0; B2 = 0.0
                    if u >= B
                        q = B; B2 = 0.0
                    else
                        q = u; B2 = B - u
                        B2 <= lim || continue
                    end
                    push!(LBc, c0 + fs[t, m] + uc[t, m] * q); push!(LBb, B2); push!(LBp, li); push!(LBm, m); push!(LBq, q); push!(LBt, t)
                    push!(Lnxt, length(LBc))
                end
            end
            isempty(Lnxt) && return (Inf, 0)
            sort!(Lnxt, by = ii -> (LBb[ii], LBc[ii]))
            empty!(Lkeep)
            bcl = Inf
            for ii in Lnxt
                if LBc[ii] < bcl - 1e-9
                    push!(Lkeep, ii); bcl = LBc[ii]
                end
            end
            empty!(Lcur)
            nk = length(Lkeep)
            if nk <= LKCAP
                append!(Lcur, Lkeep)
            else
                lastp = 0
                for rr in 1:LKCAP
                    pp = 1 + div((rr - 1) * (nk - 1), LKCAP - 1)
                    if pp != lastp
                        push!(Lcur, Lkeep[pp]); lastp = pp
                    end
                end
            end
        end
        bi = 0; bcst = Inf
        for li in Lcur
            if LBb[li] <= 1e-9 && LBc[li] < bcst
                bcst = LBc[li]; bi = li
            end
        end
        return (bcst, bi)
    end
    function dp_item!(X, Y, rc, re, bought, j, lam, mu, beta, forbid)
        U = WU; fs = Wfs; uc = Wuc; best = Wbest; ps = Wps; pm = Wpm; ch = Wch
        prep!(U, fs, uc, j, rc, re, bought, lam, mu, beta)
        if forbid > 0
            for t in 1:nT
                U[t, forbid] = -1.0; fs[t, forbid] = Inf
            end
        end
        ch[1] = 0.0
        for t in 2:nT
            ch[t] = ch[t - 1] + HC[j, t - 1]
        end
        fill!(best, Inf); best[1] = 0.0; fill!(ps, 0); fill!(pm, 0)
        for e in 1:nT
            if Dm[j, e] <= 1e-12 && best[e] < best[e + 1]
                best[e + 1] = best[e]; ps[e + 1] = 0; pm[e + 1] = 0
            end
            Q = 0.0; W = 0.0
            for s in e:-1:1
                Q += Dm[j, s]; W += Dm[j, s] * ch[s]
                isfinite(best[s]) || continue
                Q <= 1e-12 && continue
                hold = W - ch[s] * Q
                for m in 1:nM
                    U[s, m] < Q - 1e-9 && continue
                    c = best[s] + fs[s, m] + uc[s, m] * Q + hold
                    if c < best[e + 1]
                        best[e + 1] = c; ps[e + 1] = s; pm[e + 1] = m
                    end
                end
            end
        end
        zc = best[nT + 1]
        lres = lbl_item(j, U, fs, uc)
        if lres[2] > 0 && isfinite(lres[1]) && lres[1] < zc - 1e-7
            li = lres[2]
            while li > 0 && LBp[li] > 0
                if LBm[li] > 0 && LBq[li] > 1e-12
                    addlot!(X, Y, rc, re, bought, j, LBt[li], LBm[li], LBq[li])
                end
                li = LBp[li]
            end
            LNUSE[] += 1
            return true
        end
        if isfinite(zc)
            e = nT
            while e >= 1
                s = ps[e + 1]
                if s == 0
                    e -= 1
                    continue
                end
                m = pm[e + 1]
                Q = 0.0
                for k in s:e
                    Q += Dm[j, k]
                end
                addlot!(X, Y, rc, re, bought, j, s, m, Q)
                e = s - 1
            end
            return true
        end
        return greedy_item!(X, Y, rc, re, bought, j, U, fs, uc)
    end
    function run_seq(order, lam, mu, beta, b0)
        X = zeros(nJ, nT, nM); Y = falses(nJ, nT, nM)
        rc = copy(CA); re = copy(EM); bought = copy(b0)
        for j in order
            dp_item!(X, Y, rc, re, bought, j, lam, mu, beta, 0) || return (false, X, Y, j)
        end
        return (true, X, Y, 0)
    end
    function absorb!(X, Y)
        rc, re = usage(X, Y)
        ucount = zeros(Int, nM)
        for j in 1:nJ, t in 1:nT, m in 1:nM
            (capable[j, t, m] && Y[j, t, m]) && (ucount[m] += 1)
        end
        Iloc = zeros(nT); Ibase = zeros(nT)
        improved = true; passes = 0
        while improved && passes < 6
            improved = false; passes += 1
            for j in 1:nJ
                setups = Tuple{Int,Int}[]
                for t in 1:nT, m in 1:nM
                    (capable[j, t, m] && Y[j, t, m]) && push!(setups, (t, m))
                end
                sort!(setups, by = x -> (-SC[j, x[1], x[2]], x[1], x[2]))
                for (t, m) in setups
                    Y[j, t, m] || continue
                    Q = X[j, t, m]
                    if Q <= 1e-12
                        Y[j, t, m] = false; X[j, t, m] = 0.0
                        rc[m, t] += ST[j, t, m] + PT[j, t, m] * Q
                        re[t] += SE[j, t, m] + PE[j, t, m] * Q
                        ucount[m] -= 1; improved = true
                        continue
                    end
                    cinv = 0.0
                    for k in 1:nT
                        pr = 0.0
                        for mm in 1:nM
                            (capable[j, k, mm] && Y[j, k, mm]) && (pr += X[j, k, mm])
                        end
                        cinv += pr - Dm[j, k]
                        Ibase[k] = cinv; Iloc[k] = cinv
                    end
                    recv = Tuple{Int,Int}[]
                    for s in 1:nT, mm in 1:nM
                        s == t && continue
                        (capable[j, s, mm] && Y[j, s, mm]) && push!(recv, (s, mm))
                    end
                    isempty(recv) && continue
                    sort!(recv, by = x -> (abs(x[1] - t), x[1] < t ? 1 : 0, x[2]))
                    rq = Q
                    moves = Tuple{Int,Int,Float64}[]
                    for (s, mm) in recv
                        rq <= 1e-12 && break
                        cap = BMa[j, s, mm] - X[j, s, mm]
                        PT[j, s, mm] > 1e-12 && (cap = min(cap, (rc[mm, s] - EPS) / PT[j, s, mm]))
                        PE[j, s, mm] > 1e-12 && (cap = min(cap, (re[s] - EPS) / PE[j, s, mm]))
                        if s > t
                            mi = Inf
                            for k in t:(s - 1)
                                mi = min(mi, Iloc[k])
                            end
                            cap = min(cap, mi)
                        end
                        cap <= 1e-9 && continue
                        q = min(rq, cap)
                        push!(moves, (s, mm, q)); rq -= q
                        if s > t
                            for k in t:(s - 1)
                                Iloc[k] -= q
                            end
                        else
                            for k in s:(t - 1)
                                Iloc[k] += q
                            end
                        end
                    end
                    rq > 1e-12 && continue
                    delta = -SC[j, t, m] - PC[j, t, m] * Q
                    for (s, mm, q) in moves
                        delta += PC[j, s, mm] * q
                    end
                    for k in 1:nT
                        delta += HC[j, k] * (Iloc[k] - Ibase[k])
                    end
                    (pid[m] > 0 && ucount[m] == 1) && (delta -= BC[m])
                    if delta < -1e-7
                        Y[j, t, m] = false; X[j, t, m] = 0.0
                        rc[m, t] += ST[j, t, m] + PT[j, t, m] * Q
                        re[t] += SE[j, t, m] + PE[j, t, m] * Q
                        ucount[m] -= 1
                        for (s, mm, q) in moves
                            X[j, s, mm] += q
                            rc[mm, s] -= PT[j, s, mm] * q
                            re[s] -= PE[j, s, mm] * q
                        end
                        improved = true
                    end
                end
            end
        end
        return nothing
    end
    function clean!(X, Y)
        for j in 1:nJ, t in 1:nT, m in 1:nM
            if !capable[j, t, m] || !Y[j, t, m] || X[j, t, m] <= 1e-12
                Y[j, t, m] = false; X[j, t, m] = 0.0
            end
        end
        return nothing
    end
    function bought_of(X, Y)
        b = falses(nM)
        for j in 1:nJ, t in 1:nT, m in 1:nM
            (capable[j, t, m] && Y[j, t, m] && X[j, t, m] > 1e-12 && pid[m] > 0) && (b[m] = true)
        end
        return b
    end
    function try_reinsert(X, Y, items, order, lam, mu, beta, forbid, forcebuy)
        X2 = copy(X); Y2 = copy(Y)
        for j in items
            for t in 1:nT, m in 1:nM
                X2[j, t, m] = 0.0; Y2[j, t, m] = false
            end
        end
        rc, re = usage(X2, Y2)
        bt = bought_of(X2, Y2)
        forcebuy > 0 && (bt[forcebuy] = true)
        for j in order
            dp_item!(X2, Y2, rc, re, bt, j, lam, mu, beta, forbid) || return (false, X2, Y2)
        end
        return (true, X2, Y2)
    end
    G_ncap = zeros(Int, nJ)
    for j in 1:nJ, m in 1:nM
        any(capable[j, t, m] for t in 1:nT) && (G_ncap[j] += 1)
    end
    G_score = [sum(Dm[j, t] for t in 1:nT) / max(1, G_ncap[j]) for j in 1:nJ]
    G_base = sort(collect(1:nJ), by = jj -> (-G_score[jj], jj))
    ZL = zeros(nM, nT); ZM = zeros(nT)
    function ls!(X, Y, cur, dead)
        npass = 0; improved = true
        while improved && npass < 30 && time() < dead
            improved = false; npass += 1
            for j in G_base
                time() >= dead && break
                r = try_reinsert(X, Y, [j], [j], ZL, ZM, 0.0, 0, 0)
                r[1] || continue
                a = assemble(r[2], r[3])
                if a[2] < cur - 1e-6 && feas(a[1])
                    X = r[2]; Y = r[3]; cur = a[2]; improved = true
                end
            end
            for m in 1:nM
                time() >= dead && break
                pid[m] > 0 || continue
                its = Int[]
                for j in G_base
                    usedj = false
                    for t in 1:nT
                        if capable[j, t, m] && Y[j, t, m] && X[j, t, m] > 1e-12
                            usedj = true
                            break
                        end
                    end
                    usedj && push!(its, j)
                end
                if isempty(its)
                    for j in G_base
                        any(t -> capable[j, t, m], 1:nT) && push!(its, j)
                    end
                    isempty(its) && continue
                    r = try_reinsert(X, Y, its, its, ZL, ZM, 0.0, 0, m)
                else
                    r = try_reinsert(X, Y, its, its, ZL, ZM, 0.0, m, 0)
                end
                r[1] || continue
                a = assemble(r[2], r[3])
                if a[2] < cur - 1e-6 && feas(a[1])
                    X = r[2]; Y = r[3]; cur = a[2]; improved = true
                end
            end
            for a1 in 1:(nJ - 1), b1 in (a1 + 1):nJ
                time() >= dead && break
                ja = G_base[a1]; jb = G_base[b1]
                for od in 1:2
                    ord = od == 1 ? [ja, jb] : [jb, ja]
                    r = try_reinsert(X, Y, ord, ord, ZL, ZM, 0.0, 0, 0)
                    r[1] || continue
                    a = assemble(r[2], r[3])
                    if a[2] < cur - 1e-6 && feas(a[1])
                        X = r[2]; Y = r[3]; cur = a[2]; improved = true
                        break
                    end
                end
            end
        end
        X3 = copy(X); Y3 = copy(Y)
        absorb!(X3, Y3)
        a3 = assemble(X3, Y3)
        if a3[2] < cur - 1e-6 && feas(a3[1])
            X = X3; Y = Y3; cur = a3[2]
        end
        return (X, Y, cur)
    end
    G_rs = Ref{UInt64}(0x9E3779B97F4A7C15)
    function rnd(n)
        G_rs[] = G_rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((G_rs[] >> 33) % UInt64(max(n, 1))) + 1
    end
    G_dead = tstart + max(0.3 * budget, min(0.85 * budget, budget - 1.5))
    G_xin = zeros(nV)
    for i in 1:nV
        zv = tofl(get(feasible_solution, vnames[i], 0.0))
        G_xin[i] = isfinite(zv) ? zv : 0.0
    end
    G_inc_c = objconst
    for i in 1:nV
        G_inc_c += objc[i] * G_xin[i]
    end
    G_best_c = G_inc_c; G_best_x = Float64[]; G_have = false
    G_X0 = zeros(nJ, nT, nM); G_Y0 = falses(nJ, nT, nM); G_inc_b = falses(nM)
    for j in 1:nJ, t in 1:nT, m in 1:nM
        capable[j, t, m] || continue
        if G_xin[yid[j, t, m]] > 0.5
            G_Y0[j, t, m] = true
            G_X0[j, t, m] = max(0.0, G_xin[xid[j, t, m]])
        end
    end
    clean!(G_X0, G_Y0)
    for m in 1:nM
        (pid[m] > 0 && G_xin[pid[m]] > 0.5) && (G_inc_b[m] = true)
    end
    G_BX = copy(G_X0); G_BY = copy(G_Y0)
    G_a0 = assemble(G_X0, G_Y0)
    G_l0 = ls!(G_X0, G_Y0, G_a0[2], G_dead)
    G_a1 = assemble(G_l0[1], G_l0[2])
    if G_a1[2] < G_best_c - 1e-6 && feas(G_a1[1])
        G_best_c = G_a1[2]; G_best_x = G_a1[1]; G_have = true
        G_BX = copy(G_l0[1]); G_BY = copy(G_l0[2])
    end
    G_scs = 0.0; G_scn = 0
    for j in 1:nJ, t in 1:nT, m in 1:nM
        if capable[j, t, m] && SC[j, t, m] > 0
            G_scs += SC[j, t, m]; G_scn += 1
        end
    end
    G_avgsc = G_scn > 0 ? G_scs / G_scn : 1.0
    G_caf = [CA[m, t] for m in 1:nM for t in 1:nT if isfinite(CA[m, t]) && CA[m, t] > 1e-9]
    G_emf = [EM[t] for t in 1:nT if isfinite(EM[t]) && EM[t] > 1e-9]
    G_refc = isempty(G_caf) ? 0.0 : 0.5 * G_avgsc / (sum(G_caf) / length(G_caf))
    G_refe = isempty(G_emf) ? 0.0 : 0.5 * G_avgsc / (sum(G_emf) / length(G_emf))
    G_lam = copy(LAM); G_mu = copy(MU)
    G_betas = [0.5, 0.25, 0.75, 0.0]
    G_k = 0; G_ms = 0; G_nfeas = 0; G_nimp = 0; G_npert = 0
    while time() < G_dead
        G_k += 1
        if G_k % 2 == 1
            G_ms += 1
            G_beta = G_betas[(G_ms - 1) % 4 + 1]
            G_rot = (G_ms - 1) % nJ
            G_order = vcat(G_base[(G_rot + 1):end], G_base[1:G_rot])
            if div(G_ms - 1, nJ) % 2 == 1
                G_order = reverse(G_order)
            end
            G_bsel = (G_ms % 3 == 0) ? falses(nM) : ((G_ms % 3 == 1) ? bought0 : G_inc_b)
            G_res = run_seq(G_order, G_lam, G_mu, G_beta, G_bsel)
            if !G_res[1] && G_res[4] > 0 && time() < G_dead
                G_f = G_res[4]
                G_res = run_seq(vcat([G_f], filter(x -> x != G_f, G_order)), G_lam, G_mu, G_beta, G_bsel)
            end
            if G_res[1]
                G_nfeas += 1
                G_ca = assemble(G_res[2], G_res[3])[2]
                G_lr = ls!(G_res[2], G_res[3], G_ca, G_dead)
                G_aa = assemble(G_lr[1], G_lr[2])
                if G_aa[2] < G_best_c - 1e-6 && feas(G_aa[1])
                    G_best_c = G_aa[2]; G_best_x = G_aa[1]; G_have = true; G_nimp += 1
                    G_BX = copy(G_lr[1]); G_BY = copy(G_lr[2])
                end
            end
            G_rr = usage(G_res[2], G_res[3])
            G_step = 1.0 / sqrt(1.0 + ((G_ms - 1) % 40))
            for m in 1:nM, t in 1:nT
                (isfinite(CA[m, t]) && CA[m, t] > 1e-9) || continue
                util = 1.0 - G_rr[1][m, t] / CA[m, t]
                G_lam[m, t] = max(0.0, G_lam[m, t] + G_step * G_refc * (util - 0.9))
            end
            for t in 1:nT
                (isfinite(EM[t]) && EM[t] > 1e-9) || continue
                util = 1.0 - G_rr[2][t] / EM[t]
                G_mu[t] = max(0.0, G_mu[t] + G_step * G_refe * (util - 0.9))
            end
            if G_ms % 40 == 0
                G_lam = copy(LAM); G_mu = copy(MU)
            end
        else
            G_npert += 1
            nr = min(nJ, 1 + rnd(4))
            perm = collect(1:nJ)
            for i in nJ:-1:2
                k2 = rnd(i)
                perm[i], perm[k2] = perm[k2], perm[i]
            end
            Ssel = perm[1:nr]
            md = rnd(3)
            if md == 1
                lamv = ZL; muv = ZM
            elseif md == 2
                lamv = LAM; muv = MU
            else
                lamv = zeros(nM, nT); muv = zeros(nT)
                for m in 1:nM, t in 1:nT
                    lamv[m, t] = G_refc * (rnd(101) - 1) / 50.0
                end
                for t in 1:nT
                    muv[t] = G_refe * (rnd(101) - 1) / 50.0
                end
            end
            btv = G_betas[rnd(4)]
            r = try_reinsert(G_BX, G_BY, Ssel, Ssel, lamv, muv, btv, 0, 0)
            if r[1]
                c0 = assemble(r[2], r[3])[2]
                G_lr2 = ls!(r[2], r[3], c0, G_dead)
                G_ab = assemble(G_lr2[1], G_lr2[2])
                if G_ab[2] < G_best_c - 1e-6 && feas(G_ab[1])
                    G_best_c = G_ab[2]; G_best_x = G_ab[1]; G_have = true; G_nimp += 1
                    G_BX = copy(G_lr2[1]); G_BY = copy(G_lr2[2])
                end
            end
        end
    end
    G_out = Dict{String,Float64}()
    if G_have
        for i in 1:nV
            G_out[vnames[i]] = G_best_x[i]
        end
    else
        for (kk, vv) in feasible_solution
            G_out[string(kk)] = Float64(vv)
        end
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => G_out,
        "diagnostics" => Dict{String,Any}("iterations" => G_k, "multistarts" => G_ms, "feasible_runs" => G_nfeas, "perturbations" => G_npert, "improvements" => G_nimp,
            "label_plans" => LNUSE[], "improved" => G_have, "cost" => G_best_c, "incoming_cost" => G_inc_c))
end