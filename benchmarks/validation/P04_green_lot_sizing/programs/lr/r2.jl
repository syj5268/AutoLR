function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bv = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv isa Real && isfinite(Float64(bv)) && Float64(bv) > 0
        budget = Float64(bv)
    end
    model = lr.original.model
    vnames = String[string(v) for v in lr.original.variable_names]
    function lastints(s::AbstractString, k::Int)
        parts = split(s, '_')
        n = length(parts)
        if n < k + 1
            return nothing
        end
        out = zeros(Int, k)
        for i in 1:k
            v = tryparse(Int, parts[n - k + i])
            if v === nothing || v < 1
                return nothing
            end
            out[i] = v
        end
        return out
    end
    kinds = Dict{String,NTuple{4,Int}}()
    dims = zeros(Int, 3)
    for nm in vnames
        parts = split(nm, '_')
        p1 = parts[1]
        if (p1 == "X" || p1 == "Y") && length(parts) == 4
            r = lastints(nm, 3)
            r === nothing && continue
            kinds[nm] = (p1 == "X" ? 1 : 2, r[1], r[2], r[3])
            dims[1] = max(dims[1], r[1]); dims[2] = max(dims[2], r[2]); dims[3] = max(dims[3], r[3])
        elseif p1 == "I" && length(parts) == 3
            r = lastints(nm, 2)
            r === nothing && continue
            kinds[nm] = (3, r[1], r[2], 0)
            dims[1] = max(dims[1], r[1]); dims[2] = max(dims[2], r[2])
        elseif p1 == "P" && length(parts) == 2
            r = lastints(nm, 1)
            r === nothing && continue
            kinds[nm] = (4, r[1], 0, 0)
            dims[3] = max(dims[3], r[1])
        end
    end
    nJ = dims[1]; nT = dims[2]; nM = dims[3]
    capm = falses(nJ, nM); purch = falses(nM)
    pc = zeros(nJ, nT, nM); sc = zeros(nJ, nT, nM); pt = zeros(nJ, nT, nM); st = zeros(nJ, nT, nM)
    pe = zeros(nJ, nT, nM); se = zeros(nJ, nT, nM); BMa = fill(1e15, nJ, nT, nM)
    hcm = zeros(nJ, nT); bc = zeros(nM); dem = zeros(nJ, nT)
    ca = fill(1e18, nM, nT); em = fill(1e18, nT)
    for (nm, k) in kinds
        if k[1] == 1
            capm[k[2], k[4]] = true
        elseif k[1] == 4
            purch[k[2]] = true
        end
    end
    of = objective_function(model)
    for (v, c) in of.terms
        k = get(kinds, name(v), nothing)
        k === nothing && continue
        if k[1] == 1
            pc[k[2], k[3], k[4]] = c
        elseif k[1] == 2
            sc[k[2], k[3], k[4]] = c
        elseif k[1] == 3
            hcm[k[2], k[3]] = c
        else
            bc[k[2]] = c
        end
    end
    for (F, S) in list_of_constraint_types(model)
        F == AffExpr || continue
        for cr in all_constraints(model, F, S)
            cn = name(cr)
            isempty(cn) && continue
            if startswith(cn, "capacity_")
                r = lastints(cn, 2)
                (r === nothing || r[1] > nM || r[2] > nT) && continue
                ca[r[1], r[2]] = normalized_rhs(cr)
                for (v, c) in constraint_object(cr).func.terms
                    k = get(kinds, name(v), nothing)
                    k === nothing && continue
                    if k[1] == 1
                        pt[k[2], k[3], k[4]] = c
                    elseif k[1] == 2
                        st[k[2], k[3], k[4]] = c
                    end
                end
            elseif startswith(cn, "emission_")
                r = lastints(cn, 1)
                (r === nothing || r[1] > nT) && continue
                em[r[1]] = normalized_rhs(cr)
                for (v, c) in constraint_object(cr).func.terms
                    k = get(kinds, name(v), nothing)
                    k === nothing && continue
                    if k[1] == 1
                        pe[k[2], k[3], k[4]] = c
                    elseif k[1] == 2
                        se[k[2], k[3], k[4]] = c
                    end
                end
            elseif startswith(cn, "bigM_")
                r = lastints(cn, 3)
                (r === nothing || r[1] > nJ || r[2] > nT || r[3] > nM) && continue
                BMa[r[1], r[2], r[3]] = 0.0
                for (v, c) in constraint_object(cr).func.terms
                    k = get(kinds, name(v), nothing)
                    k === nothing && continue
                    if k[1] == 2
                        BMa[k[2], k[3], k[4]] = max(-c, 0.0)
                    end
                end
            elseif startswith(cn, "balance_")
                r = lastints(cn, 2)
                (r === nothing || r[1] > nJ || r[2] > nT) && continue
                dem[r[1], r[2]] = normalized_rhs(cr)
            end
        end
    end
    lam = zeros(nM, nT); mu = zeros(nT)
    duals = get(raw_data, "dual_variables", nothing)
    rd = lr.relaxed_data
    if duals !== nothing && duals isa AbstractVector
        for i in 1:min(length(rd), length(duals))
            dv = duals[i]
            dv isa Real || continue
            v = abs(Float64(dv))
            isfinite(v) || continue
            cn = string(rd[i].name)
            if startswith(cn, "capacity_")
                r = lastints(cn, 2)
                (r === nothing || r[1] > nM || r[2] > nT) && continue
                lam[r[1], r[2]] = v
            elseif startswith(cn, "emission_")
                r = lastints(cn, 1)
                (r === nothing || r[1] > nT) && continue
                mu[r[1]] = v
            end
        end
    end
    function readvars(src)
        out = Dict{String,Float64}()
        if src isa AbstractDict
            for (k, v) in src
                if v isa Real
                    fv = Float64(v)
                    if isfinite(fv)
                        out[string(k)] = fv
                    end
                end
            end
        end
        return out
    end
    aggv = Dict{String,Float64}()
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        aggv = readvars(get(ap, "variables", nothing))
    end
    if isempty(aggv)
        aggv = readvars(get(raw_data, "variables", nothing))
    end
    aggY = zeros(nJ, nT, nM)
    for (nm, k) in kinds
        if k[1] == 2
            aggY[k[2], k[3], k[4]] = clamp(get(aggv, nm, 0.0), 0.0, 1.0)
        end
    end
    wj = [sum(aggY[j, :, :]) for j in 1:nJ]
    order0 = sort(collect(1:nJ), by = j -> (-wj[j], j))
    sden = [max(1.0, sum(aggY[:, :, m])) for m in 1:nM]
    spc = 0.0; spe = 0.0; spt = 0.0; ncnt = 0
    for j in 1:nJ, m in 1:nM
        capm[j, m] || continue
        for t in 1:nT
            spc += abs(pc[j, t, m]); spe += pe[j, t, m]; spt += pt[j, t, m]; ncnt += 1
        end
    end
    avgpc = ncnt > 0 ? max(spc / ncnt, 1e-3) : 1.0
    avgpe = ncnt > 0 ? max(spe / ncnt, 1e-6) : 1.0
    avgpt = ncnt > 0 ? max(spt / ncnt, 1e-6) : 1.0
    base_mu = 0.25 * avgpc / avgpe
    base_lam = 0.25 * avgpc / avgpt
    tol = 1e-6
    function solve_item(j::Int, rc::Matrix{Float64}, re::Vector{Float64}, lamP::Matrix{Float64}, muP::Vector{Float64}, extra::Vector{Float64}, allowed::BitVector, biasw::Float64)
        qm = fill(-1.0, nT, nM)
        qcap = zeros(nT)
        for t in 1:nT, m in 1:nM
            (capm[j, m] && allowed[m]) || continue
            r1 = rc[m, t] - st[j, t, m] - tol
            r2 = re[t] - se[j, t, m] - tol
            (r1 < 0.0 || r2 < 0.0) && continue
            q = BMa[j, t, m]
            if pt[j, t, m] > 1e-12
                q = min(q, r1 / pt[j, t, m])
            end
            if pe[j, t, m] > 1e-12
                q = min(q, r2 / pe[j, t, m])
            end
            q = max(q, 0.0)
            qm[t, m] = q
            if q > qcap[t]
                qcap[t] = q
            end
        end
        dpd = zeros(nT)
        carry = 0.0
        failp = Int[]
        for t in nT:-1:1
            need = dem[j, t] + carry
            if need > qcap[t]
                push!(failp, t)
                dpd[t] = qcap[t]
                carry = need - qcap[t]
            else
                dpd[t] = need
                carry = 0.0
            end
        end
        if carry > 1e-9
            return (false, Int[], Float64[], failp)
        end
        if nT >= 1
            dpd[1] += carry
        end
        f = fill(Inf, nT + 1)
        f[1] = 0.0
        bs = zeros(Int, nT); bmc = zeros(Int, nT)
        for t in 1:nT
            if dpd[t] <= 1e-12 && f[t] < f[t + 1]
                f[t + 1] = f[t]; bs[t] = 0; bmc[t] = 0
            end
            lot = 0.0; hold = 0.0
            for s in t:-1:1
                hold += lot * hcm[j, s]
                lot += dpd[s]
                dpd[s] <= 1e-12 && continue
                f[s] < Inf || continue
                for m in 1:nM
                    q = qm[s, m]
                    q < 0.0 && continue
                    q < lot - 1e-9 && continue
                    sp = sc[j, s, m] + st[j, s, m] * lamP[m, s] + se[j, s, m] * muP[s] + extra[m]
                    up = pc[j, s, m] + pt[j, s, m] * lamP[m, s] + pe[j, s, m] * muP[s]
                    cost = f[s] + sp + up * lot + hold - biasw * aggY[j, s, m] * (1.0 + abs(sp))
                    if cost < f[t + 1]
                        f[t + 1] = cost; bs[t] = s; bmc[t] = m
                    end
                end
            end
        end
        if !(f[nT + 1] < Inf)
            return (false, Int[], Float64[], failp)
        end
        mach = zeros(Int, nT); qty = zeros(nT)
        tt = nT
        while tt >= 1
            s = bs[tt]
            if s == 0
                tt -= 1
            else
                mach[s] = bmc[tt]; qty[s] = sum(dpd[s:tt]); tt = s - 1
            end
        end
        return (true, mach, qty, failp)
    end
    function commit!(j, mach, qty, X, Ym, rc, re)
        for t in 1:nT
            m = mach[t]
            m == 0 && continue
            X[j, t, m] = qty[t]; Ym[j, t] = m
            rc[m, t] -= pt[j, t, m] * qty[t] + st[j, t, m]
            re[t] -= pe[j, t, m] * qty[t] + se[j, t, m]
        end
    end
    function run_passes(lam0::Matrix{Float64}, mu0::Vector{Float64}, ord0::Vector{Int}, npass::Int, useextra::Bool, dl::Float64)
        lamP = copy(lam0); muP = copy(mu0); order = copy(ord0)
        allowed = trues(nM)
        X = zeros(nJ, nT, nM); Ym = zeros(Int, nJ, nT)
        failed = Int[]
        npu = 0
        for pass in 1:npass
            npu = pass
            fill!(X, 0.0); fill!(Ym, 0)
            rc = copy(ca); re = copy(em)
            bought = falses(nM)
            failed = Int[]
            fps = Vector{Vector{Int}}()
            for j in order
                extra = zeros(nM)
                if useextra
                    for m in 1:nM
                        if purch[m] && !bought[m]
                            extra[m] = bc[m] / sden[m]
                        end
                    end
                end
                ok, mach, qty, fp = solve_item(j, rc, re, lamP, muP, extra, allowed, 1e-6)
                if ok
                    commit!(j, mach, qty, X, Ym, rc, re)
                    for t in 1:nT
                        if mach[t] > 0
                            bought[mach[t]] = true
                        end
                    end
                else
                    push!(failed, j); push!(fps, fp)
                end
            end
            isempty(failed) && break
            (pass == npass || time() > dl) && break
            for ii in 1:length(failed)
                j = failed[ii]
                for t in fps[ii]
                    muP[t] = muP[t] * 1.5 + base_mu
                    for m in 1:nM
                        if capm[j, m]
                            lamP[m, t] = lamP[m, t] * 1.5 + base_lam
                        end
                    end
                end
            end
            order = vcat(failed, [j for j in order if !(j in failed)])
        end
        return (isempty(failed), X, Ym, npu, failed)
    end
    res = run_passes(lam, mu, order0, 12, true, t0 + 0.3 * budget)
    stage = "dual_ww"
    if !res[1]
        ncap = [count(capm[j, :]) for j in 1:nJ]
        orderF = sort(collect(1:nJ), by = j -> (ncap[j], -sum(dem[j, :]), j))
        lamF = fill(10.0 * base_lam, nM, nT); muF = fill(10.0 * base_mu, nT)
        res2 = run_passes(lamF, muF, orderF, 12, false, t0 + 0.5 * budget)
        if res2[1] || length(res2[5]) < length(res[5])
            res = res2
        end
        stage = res[1] ? "fallback" : "partial"
    end
    X = res[2]; Ym = res[3]
    if !res[1]
        for j in res[5], t in 1:nT
            dem[j, t] <= 0.0 && continue
            for m in 1:nM
                if capm[j, m]
                    X[j, t, m] = dem[j, t]; Ym[j, t] = m
                    break
                end
            end
        end
    end
    used = falses(nM)
    for j in 1:nJ, t in 1:nT
        if Ym[j, t] > 0
            used[Ym[j, t]] = true
        end
    end
    Iv = zeros(nJ, nT)
    for j in 1:nJ
        inv = 0.0
        for t in 1:nT
            m = Ym[j, t]
            if m > 0
                inv += X[j, t, m]
            end
            inv -= dem[j, t]
            Iv[j, t] = inv > 0.0 ? inv : 0.0
        end
    end
    vars = Dict{String,Float64}()
    for nm in vnames
        k = get(kinds, nm, nothing)
        if k === nothing
            vr = variable_by_name(model, nm)
            val = 0.0
            if vr !== nothing
                if has_lower_bound(vr) && lower_bound(vr) > 0
                    val = lower_bound(vr)
                elseif has_upper_bound(vr) && upper_bound(vr) < 0
                    val = upper_bound(vr)
                end
            end
            vars[nm] = val
        elseif k[1] == 1
            vars[nm] = Ym[k[2], k[3]] == k[4] ? X[k[2], k[3], k[4]] : 0.0
        elseif k[1] == 2
            vars[nm] = Ym[k[2], k[3]] == k[4] ? 1.0 : 0.0
        elseif k[1] == 3
            vars[nm] = Iv[k[2], k[3]]
        else
            vars[nm] = used[k[2]] ? 1.0 : 0.0
        end
    end
    z = of.constant
    for (v, c) in of.terms
        z += c * get(vars, name(v), 0.0)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("stage" => stage, "passes" => res[4], "n_failed" => length(res[5]), "objective" => z))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 10.0
    bv = get(primal_cfg, "max_runtime_sec", 10.0)
    if bv isa Real && isfinite(Float64(bv)) && Float64(bv) > 0
        budget = Float64(bv)
    end
    deadline = t0 + max(0.05, min(0.93 * budget, budget - 1.2))
    fsd = Dict{String,Float64}()
    for (k, v) in feasible_solution
        if v isa Real
            fsd[string(k)] = Float64(v)
        end
    end
    function keep_input(reason::String)
        return Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => Dict{String,Any}("status" => reason))
    end
    function run_improve()
        model = lr.original.model
        vnames = String[string(v) for v in lr.original.variable_names]
        function lastints(s::AbstractString, k::Int)
            parts = split(s, '_')
            n = length(parts)
            if n < k + 1
                return nothing
            end
            out = zeros(Int, k)
            for i in 1:k
                v = tryparse(Int, parts[n - k + i])
                if v === nothing || v < 1
                    return nothing
                end
                out[i] = v
            end
            return out
        end
        kinds = Dict{String,NTuple{4,Int}}()
        dims = zeros(Int, 3)
        for nm in vnames
            parts = split(nm, '_')
            p1 = parts[1]
            if (p1 == "X" || p1 == "Y") && length(parts) == 4
                r = lastints(nm, 3)
                r === nothing && continue
                kinds[nm] = (p1 == "X" ? 1 : 2, r[1], r[2], r[3])
                dims[1] = max(dims[1], r[1]); dims[2] = max(dims[2], r[2]); dims[3] = max(dims[3], r[3])
            elseif p1 == "I" && length(parts) == 3
                r = lastints(nm, 2)
                r === nothing && continue
                kinds[nm] = (3, r[1], r[2], 0)
                dims[1] = max(dims[1], r[1]); dims[2] = max(dims[2], r[2])
            elseif p1 == "P" && length(parts) == 2
                r = lastints(nm, 1)
                r === nothing && continue
                kinds[nm] = (4, r[1], 0, 0)
                dims[3] = max(dims[3], r[1])
            end
        end
        nJ = dims[1]; nT = dims[2]; nM = dims[3]
        capm = falses(nJ, nM); purch = falses(nM)
        pc = zeros(nJ, nT, nM); sc = zeros(nJ, nT, nM); pt = zeros(nJ, nT, nM); st = zeros(nJ, nT, nM)
        pe = zeros(nJ, nT, nM); se = zeros(nJ, nT, nM); BMa = fill(1e15, nJ, nT, nM)
        hcm = zeros(nJ, nT); bc = zeros(nM); dem = zeros(nJ, nT)
        ca = fill(1e18, nM, nT); em = fill(1e18, nT)
        for (nm, k) in kinds
            if k[1] == 1
                capm[k[2], k[4]] = true
            elseif k[1] == 4
                purch[k[2]] = true
            end
        end
        of = objective_function(model)
        for (v, c) in of.terms
            k = get(kinds, name(v), nothing)
            k === nothing && continue
            if k[1] == 1
                pc[k[2], k[3], k[4]] = c
            elseif k[1] == 2
                sc[k[2], k[3], k[4]] = c
            elseif k[1] == 3
                hcm[k[2], k[3]] = c
            else
                bc[k[2]] = c
            end
        end
        for (F, S) in list_of_constraint_types(model)
            F == AffExpr || continue
            for cr in all_constraints(model, F, S)
                cn = name(cr)
                isempty(cn) && continue
                if startswith(cn, "capacity_")
                    r = lastints(cn, 2)
                    (r === nothing || r[1] > nM || r[2] > nT) && continue
                    ca[r[1], r[2]] = normalized_rhs(cr)
                    for (v, c) in constraint_object(cr).func.terms
                        k = get(kinds, name(v), nothing)
                        k === nothing && continue
                        if k[1] == 1
                            pt[k[2], k[3], k[4]] = c
                        elseif k[1] == 2
                            st[k[2], k[3], k[4]] = c
                        end
                    end
                elseif startswith(cn, "emission_")
                    r = lastints(cn, 1)
                    (r === nothing || r[1] > nT) && continue
                    em[r[1]] = normalized_rhs(cr)
                    for (v, c) in constraint_object(cr).func.terms
                        k = get(kinds, name(v), nothing)
                        k === nothing && continue
                        if k[1] == 1
                            pe[k[2], k[3], k[4]] = c
                        elseif k[1] == 2
                            se[k[2], k[3], k[4]] = c
                        end
                    end
                elseif startswith(cn, "bigM_")
                    r = lastints(cn, 3)
                    (r === nothing || r[1] > nJ || r[2] > nT || r[3] > nM) && continue
                    BMa[r[1], r[2], r[3]] = 0.0
                    for (v, c) in constraint_object(cr).func.terms
                        k = get(kinds, name(v), nothing)
                        k === nothing && continue
                        if k[1] == 2
                            BMa[k[2], k[3], k[4]] = max(-c, 0.0)
                        end
                    end
                elseif startswith(cn, "balance_")
                    r = lastints(cn, 2)
                    (r === nothing || r[1] > nJ || r[2] > nT) && continue
                    dem[r[1], r[2]] = normalized_rhs(cr)
                end
            end
        end
        X = zeros(nJ, nT, nM); Ym = zeros(Int, nJ, nT)
        for (nm, k) in kinds
            if k[1] == 2 && get(fsd, nm, 0.0) > 0.5
                Ym[k[2], k[3]] = k[4]
            end
        end
        for (nm, k) in kinds
            if k[1] == 1 && Ym[k[2], k[3]] == k[4]
                X[k[2], k[3], k[4]] = max(0.0, get(fsd, nm, 0.0))
            end
        end
        rc = copy(ca); re = copy(em)
        function recompute_res!()
            copyto!(rc, ca); copyto!(re, em)
            for j in 1:nJ, t in 1:nT
                m = Ym[j, t]
                m == 0 && continue
                rc[m, t] -= pt[j, t, m] * X[j, t, m] + st[j, t, m]
                re[t] -= pe[j, t, m] * X[j, t, m] + se[j, t, m]
            end
        end
        recompute_res!()
        tol = 1e-6
        ONE = ones(nT, nM)
        lamD = zeros(nM, nT); muD = zeros(nT)
        duals = get(raw_data, "dual_variables", nothing)
        rdd = lr.relaxed_data
        if duals !== nothing && duals isa AbstractVector
            for i in 1:min(length(rdd), length(duals))
                dv = duals[i]
                dv isa Real || continue
                v = abs(Float64(dv))
                isfinite(v) || continue
                cn = string(rdd[i].name)
                if startswith(cn, "capacity_")
                    r = lastints(cn, 2)
                    (r === nothing || r[1] > nM || r[2] > nT) && continue
                    lamD[r[1], r[2]] = v
                elseif startswith(cn, "emission_")
                    r = lastints(cn, 1)
                    (r === nothing || r[1] > nT) && continue
                    muD[r[1]] = v
                end
            end
        end
        hasdual = (sum(lamD) + sum(muD)) > 1e-9
        ZL = zeros(nM, nT); ZM = zeros(nT)
        function solve_item(j::Int, rcv::Matrix{Float64}, rev::Vector{Float64}, allowed::BitVector, sf::Matrix{Float64}, lamP::Matrix{Float64}, muP::Vector{Float64})
            qm = fill(-1.0, nT, nM)
            qcap = zeros(nT)
            for t in 1:nT, m in 1:nM
                (capm[j, m] && allowed[m]) || continue
                r1 = rcv[m, t] - st[j, t, m] - tol
                r2 = rev[t] - se[j, t, m] - tol
                (r1 < 0.0 || r2 < 0.0) && continue
                q = BMa[j, t, m]
                if pt[j, t, m] > 1e-12
                    q = min(q, r1 / pt[j, t, m])
                end
                if pe[j, t, m] > 1e-12
                    q = min(q, r2 / pe[j, t, m])
                end
                q = max(q, 0.0)
                qm[t, m] = q
                if q > qcap[t]
                    qcap[t] = q
                end
            end
            dpd = zeros(nT)
            carry = 0.0
            for t in nT:-1:1
                need = dem[j, t] + carry
                if need > qcap[t]
                    dpd[t] = qcap[t]
                    carry = need - qcap[t]
                else
                    dpd[t] = need
                    carry = 0.0
                end
            end
            if carry > 1e-9
                return (false, Int[], Float64[])
            end
            if nT >= 1
                dpd[1] += carry
            end
            f = fill(Inf, nT + 1)
            f[1] = 0.0
            bs = zeros(Int, nT); bmc = zeros(Int, nT)
            for t in 1:nT
                if dpd[t] <= 1e-12 && f[t] < f[t + 1]
                    f[t + 1] = f[t]; bs[t] = 0; bmc[t] = 0
                end
                lot = 0.0; hold = 0.0
                for s in t:-1:1
                    hold += lot * hcm[j, s]
                    lot += dpd[s]
                    dpd[s] <= 1e-12 && continue
                    f[s] < Inf || continue
                    for m in 1:nM
                        q = qm[s, m]
                        q < 0.0 && continue
                        q < lot - 1e-9 && continue
                        sp = sc[j, s, m] * sf[s, m] + st[j, s, m] * lamP[m, s] + se[j, s, m] * muP[s]
                        up = pc[j, s, m] + pt[j, s, m] * lamP[m, s] + pe[j, s, m] * muP[s]
                        cost = f[s] + sp + up * lot + hold
                        if cost < f[t + 1]
                            f[t + 1] = cost; bs[t] = s; bmc[t] = m
                        end
                    end
                end
            end
            if !(f[nT + 1] < Inf)
                return (false, Int[], Float64[])
            end
            mach = zeros(Int, nT); qty = zeros(nT)
            tt = nT
            while tt >= 1
                s = bs[tt]
                if s == 0
                    tt -= 1
                else
                    mach[s] = bmc[tt]; qty[s] = sum(dpd[s:tt]); tt = s - 1
                end
            end
            return (true, mach, qty)
        end
        function commit!(j, mach, qty)
            for t in 1:nT
                m = mach[t]
                m == 0 && continue
                X[j, t, m] = qty[t]; Ym[j, t] = m
                rc[m, t] -= pt[j, t, m] * qty[t] + st[j, t, m]
                re[t] -= pe[j, t, m] * qty[t] + se[j, t, m]
            end
        end
        function uncommit!(j)
            for t in 1:nT
                m = Ym[j, t]
                m == 0 && continue
                q = X[j, t, m]
                rc[m, t] += pt[j, t, m] * q + st[j, t, m]
                re[t] += pe[j, t, m] * q + se[j, t, m]
                X[j, t, m] = 0.0; Ym[j, t] = 0
            end
        end
        function plan_of(j)
            mach = Ym[j, :]
            qty = zeros(nT)
            for t in 1:nT
                m = mach[t]
                if m > 0
                    qty[t] = X[j, t, m]
                end
            end
            return mach, qty
        end
        function plan_cost(j, mach, qty)
            c = 0.0; inv = 0.0
            for t in 1:nT
                m = mach[t]
                if m > 0
                    c += sc[j, t, m] + pc[j, t, m] * qty[t]
                    inv += qty[t]
                end
                inv -= dem[j, t]
                c += hcm[j, t] * max(inv, 0.0)
            end
            return c
        end
        function usecount()
            cnt = zeros(Int, nM)
            for j in 1:nJ, t in 1:nT
                m = Ym[j, t]
                if m > 0
                    cnt[m] += 1
                end
            end
            return cnt
        end
        function total_cost()
            tot = 0.0
            for j in 1:nJ
                mach, qty = plan_of(j)
                tot += plan_cost(j, mach, qty)
            end
            cnt = usecount()
            for m in 1:nM
                if purch[m] && cnt[m] > 0
                    tot += bc[m]
                end
            end
            return tot
        end
        function resolve_item!(j)
            cnt = usecount()
            oldm, oldq = plan_of(j)
            own = zeros(Int, nM)
            for t in 1:nT
                if oldm[t] > 0
                    own[oldm[t]] += 1
                end
            end
            curc = plan_cost(j, oldm, oldq)
            for m in 1:nM
                if purch[m] && own[m] > 0 && cnt[m] == own[m]
                    curc += bc[m]
                end
            end
            uncommit!(j)
            oth = cnt .- own
            base = BitVector([!purch[m] || oth[m] > 0 for m in 1:nM])
            bst = Inf; bm = Int[]; bq = Float64[]
            variants = [0]
            for m in 1:nM
                if purch[m] && oth[m] == 0 && capm[j, m]
                    push!(variants, m)
                end
            end
            for vv in variants
                al = copy(base)
                if vv > 0
                    al[vv] = true
                end
                ok, mach, qty = solve_item(j, rc, re, al, ONE, ZL, ZM)
                ok || continue
                c = plan_cost(j, mach, qty)
                for m in 1:nM
                    if purch[m] && oth[m] == 0 && any(==(m), mach)
                        c += bc[m]
                    end
                end
                if c < bst
                    bst = c; bm = mach; bq = qty
                end
            end
            if bst < curc - 1e-6
                commit!(j, bm, bq)
                return true
            end
            commit!(j, oldm, oldq)
            return false
        end
        function elim_item!(j::Int)
            anyimp = false
            guard = 0
            while guard < nT
                guard += 1
                oldm, oldq = plan_of(j)
                ss = [t for t in 1:nT if oldm[t] > 0]
                length(ss) <= 1 && break
                cnt = usecount()
                curc = plan_cost(j, oldm, oldq)
                uncommit!(j)
                Iold = zeros(nT)
                inv = 0.0
                for t in 1:nT
                    if oldm[t] > 0
                        inv += oldq[t]
                    end
                    inv -= dem[j, t]
                    Iold[t] = inv
                end
                bestc = curc - 1e-6
                bm = Int[]; bq = Float64[]
                for s in ss
                    m = oldm[s]; q = oldq[s]
                    newm = copy(oldm); newq = copy(oldq)
                    newm[s] = 0; newq[s] = 0.0
                    inc = zeros(nT)
                    env = 0.0; prev = 0.0
                    for t in s:nT
                        r = q - Iold[t]
                        if r > env
                            env = r
                        end
                        inc[t] = env - prev
                        prev = env
                    end
                    ok = true
                    for t in nT:-1:s
                        amt = inc[t]
                        amt <= 1e-12 && continue
                        for k in t:-1:1
                            k == s && continue
                            m2 = newm[k]
                            m2 == 0 && continue
                            sp = BMa[j, k, m2] - newq[k]
                            if pt[j, k, m2] > 1e-12
                                sp = min(sp, (rc[m2, k] - st[j, k, m2] - tol) / pt[j, k, m2] - newq[k])
                            end
                            if pe[j, k, m2] > 1e-12
                                sp = min(sp, (re[k] - se[j, k, m2] - tol) / pe[j, k, m2] - newq[k])
                            end
                            sp <= 1e-12 && continue
                            x = min(amt, sp)
                            newq[k] += x
                            amt -= x
                            amt <= 1e-9 && break
                        end
                        if amt > 1e-9
                            ok = false
                            break
                        end
                    end
                    ok || continue
                    c = plan_cost(j, newm, newq)
                    if purch[m] && cnt[m] == 1
                        c -= bc[m]
                    end
                    if c < bestc
                        bestc = c; bm = newm; bq = newq
                    end
                end
                if !isempty(bm)
                    commit!(j, bm, bq)
                    anyimp = true
                else
                    commit!(j, oldm, oldq)
                    break
                end
            end
            return anyimp
        end
        function close_machine!(m)
            oldtot = total_cost()
            Xs = copy(X); Ys = copy(Ym); rcs = copy(rc); res0 = copy(re)
            S = [j for j in 1:nJ if any(==(m), view(Ym, j, :))]
            S = sort(S, by = j -> (count(capm[j, :]), -sum(dem[j, :]), j))
            for j in S
                uncommit!(j)
            end
            cnt = usecount()
            al = BitVector([mm != m && (!purch[mm] || cnt[mm] > 0) for mm in 1:nM])
            okall = true
            for j in S
                ok, mach, qty = solve_item(j, rc, re, al, ONE, ZL, ZM)
                if !ok
                    okall = false
                    break
                end
                commit!(j, mach, qty)
            end
            if okall
                for j in S
                    elim_item!(j)
                end
            end
            if okall && total_cost() < oldtot - 1e-6
                return true
            end
            copyto!(X, Xs); copyto!(Ym, Ys); copyto!(rc, rcs); copyto!(re, res0)
            return false
        end
        function resolve_pair!(j1, j2)
            oldtot = total_cost()
            Xs = copy(X); Ys = copy(Ym); rcs = copy(rc); res0 = copy(re)
            uncommit!(j1); uncommit!(j2)
            Xb = copy(X); Yb = copy(Ym); rcb = copy(rc); reb = copy(re)
            cnt = usecount()
            alBase = BitVector([!purch[m] || cnt[m] > 0 for m in 1:nM])
            alAll = trues(nM)
            bestTot = oldtot - 1e-6
            found = false
            Xbest = Xs; Ybest = Ys; rcbest = rcs; rebest = res0
            for ord in ((j1, j2), (j2, j1)), al in (alBase, alAll)
                copyto!(X, Xb); copyto!(Ym, Yb); copyto!(rc, rcb); copyto!(re, reb)
                okall = true
                for jj in ord
                    ok, mach, qty = solve_item(jj, rc, re, al, ONE, ZL, ZM)
                    if !ok
                        okall = false
                        break
                    end
                    commit!(jj, mach, qty)
                end
                okall || continue
                elim_item!(j1); elim_item!(j2)
                tt = total_cost()
                if tt < bestTot
                    bestTot = tt; found = true
                    Xbest = copy(X); Ybest = copy(Ym); rcbest = copy(rc); rebest = copy(re)
                end
            end
            copyto!(X, Xbest); copyto!(Ym, Ybest); copyto!(rc, rcbest); copyto!(re, rebest)
            return found
        end
        function check_ok()
            useC = zeros(nM, nT); useE = zeros(nT)
            for j in 1:nJ, t in 1:nT
                m = Ym[j, t]
                m == 0 && continue
                capm[j, m] || return false
                q = X[j, t, m]
                (q < 0.0 || q > BMa[j, t, m] + 1e-7) && return false
                useC[m, t] += pt[j, t, m] * q + st[j, t, m]
                useE[t] += pe[j, t, m] * q + se[j, t, m]
            end
            for m in 1:nM, t in 1:nT
                useC[m, t] > ca[m, t] + 1e-6 && return false
            end
            for t in 1:nT
                useE[t] > em[t] + 1e-6 && return false
            end
            for j in 1:nJ
                inv = 0.0
                for t in 1:nT
                    m = Ym[j, t]
                    if m > 0
                        inv += X[j, t, m]
                    end
                    inv -= dem[j, t]
                    inv < -1e-7 && return false
                end
            end
            return true
        end
        function insert_item!(j::Int, allowAll::Bool, ban::Int, sf::Matrix{Float64}, lamP::Matrix{Float64}, muP::Vector{Float64})
            cnt = usecount()
            base = BitVector([m != ban && (!purch[m] || cnt[m] > 0) for m in 1:nM])
            bst = Inf; bm = Int[]; bq = Float64[]
            ok, mach, qty = solve_item(j, rc, re, base, sf, lamP, muP)
            if ok
                bst = plan_cost(j, mach, qty); bm = mach; bq = qty
            end
            if allowAll || !ok
                for vv in 1:nM
                    (purch[vv] && cnt[vv] == 0 && capm[j, vv] && vv != ban) || continue
                    al = copy(base)
                    al[vv] = true
                    ok2, m2, q2 = solve_item(j, rc, re, al, sf, lamP, muP)
                    ok2 || continue
                    c = plan_cost(j, m2, q2) + (any(==(vv), m2) ? bc[vv] : 0.0)
                    if c < bst
                        bst = c; bm = m2; bq = q2
                    end
                end
            end
            bst < Inf || return false
            commit!(j, bm, bq)
            return true
        end
        rs = Ref{UInt64}(0x9E3779B97F4A7C15)
        function rnd(n::Int)
            n <= 1 && return 1
            rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return Int((rs[] >> 33) % UInt64(n)) + 1
        end
        function rndf()
            rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return Float64(rs[] >> 11) / 9.007199254740992e15
        end
        function shuf!(v)
            for i in length(v):-1:2
                kk = rnd(i)
                v[i], v[kk] = v[kk], v[i]
            end
            return v
        end
        function do_lns()
            curc = total_cost()
            bestc = curc
            bestX = copy(X); bestY = copy(Ym)
            ls0 = time()
            span = max(deadline - ls0, 1e-3)
            since = 0; iters = 0; nacc = 0; nbest = 0
            sf = ones(nT, nM)
            lamW = zeros(nM, nT); muW = zeros(nT)
            perm = collect(1:nJ)
            while time() < deadline && nJ >= 1
                iters += 1; since += 1
                frac = (time() - ls0) / span
                SS = Int[]
                ban = 0
                rr = rnd(100)
                if rr <= 30 || nJ <= 2
                    kk = min(nJ, 1 + rnd(4))
                    shuf!(perm)
                    SS = perm[1:kk]
                elseif rr <= 55
                    j0 = rnd(nJ)
                    ts = [tt for tt in 1:nT if Ym[j0, tt] > 0]
                    if isempty(ts)
                        SS = [j0]
                    else
                        t1 = ts[rnd(length(ts))]
                        m1 = Ym[j0, t1]
                        for jj in 1:nJ
                            for tt in max(1, t1 - 1):min(nT, t1 + 1)
                                if Ym[jj, tt] == m1
                                    push!(SS, jj)
                                    break
                                end
                            end
                        end
                    end
                elseif rr <= 72
                    j0 = rnd(nJ)
                    SS = [j0]
                    for jj in 1:nJ
                        jj == j0 && continue
                        for tt in 1:nT
                            if Ym[j0, tt] > 0 && Ym[jj, tt] == Ym[j0, tt]
                                push!(SS, jj)
                                break
                            end
                        end
                    end
                elseif rr <= 87
                    t1 = rnd(nT)
                    w = rnd(3) - 1
                    for jj in 1:nJ
                        for tt in t1:min(nT, t1 + w)
                            if Ym[jj, tt] > 0
                                push!(SS, jj)
                                break
                            end
                        end
                    end
                else
                    cntm = usecount()
                    ms = [mm for mm in 1:nM if cntm[mm] > 0]
                    if !isempty(ms)
                        m1 = ms[rnd(length(ms))]
                        SS = [jj for jj in 1:nJ if any(==(m1), view(Ym, jj, :))]
                        if length(SS) <= 8 && purch[m1] && rnd(2) == 1
                            ban = m1
                        end
                    end
                end
                if isempty(SS)
                    SS = [rnd(nJ)]
                end
                SS = unique(SS)
                if ban == 0 && length(SS) > 7
                    shuf!(SS)
                    SS = SS[1:7]
                end
                if rnd(3) == 1
                    sort!(SS, by = jj -> (count(view(capm, jj, :)), -sum(view(dem, jj, :)), jj))
                else
                    shuf!(SS)
                end
                if rnd(2) == 1
                    amp = 0.1 + 0.3 * rndf()
                    for tt in 1:nT, mm in 1:nM
                        sf[tt, mm] = 1.0 + amp * (2.0 * rndf() - 1.0)
                    end
                else
                    fill!(sf, 1.0)
                end
                if hasdual && rnd(4) == 1
                    alpha = 0.1 + 0.9 * rndf()
                    for tt in 1:nT
                        muW[tt] = alpha * muD[tt]
                        for mm in 1:nM
                            lamW[mm, tt] = alpha * lamD[mm, tt]
                        end
                    end
                else
                    fill!(lamW, 0.0); fill!(muW, 0.0)
                end
                allowAll = rnd(4) == 1
                olds = [plan_of(jj) for jj in SS]
                for jj in SS
                    uncommit!(jj)
                end
                okall = true
                for jj in SS
                    if !insert_item!(jj, allowAll, ban, sf, lamW, muW)
                        okall = false
                        break
                    end
                end
                acc = false
                if okall
                    for jj in SS
                        elim_item!(jj)
                    end
                    newc = total_cost()
                    thr = 0.004 * max(0.0, 1.0 - frac)
                    if newc <= curc + 1e-9 || newc <= bestc * (1.0 + thr)
                        acc = true
                        curc = newc
                        nacc += 1
                    end
                end
                if !acc
                    for jj in SS
                        uncommit!(jj)
                    end
                    for ii in 1:length(SS)
                        commit!(SS[ii], olds[ii][1], olds[ii][2])
                    end
                end
                recompute_res!()
                if acc && curc < bestc - 1e-6
                    for jj in 1:nJ
                        time() >= deadline && break
                        resolve_item!(jj)
                    end
                    for jj in 1:nJ
                        time() >= deadline && break
                        elim_item!(jj)
                    end
                    recompute_res!()
                    curc = total_cost()
                    bestc = curc
                    copyto!(bestX, X); copyto!(bestY, Ym)
                    since = 0; nbest += 1
                end
                if since > 4000
                    copyto!(X, bestX); copyto!(Ym, bestY); recompute_res!()
                    curc = bestc; since = 0
                end
            end
            copyto!(X, bestX); copyto!(Ym, bestY); recompute_res!()
            return (iters, nacc, nbest)
        end
        rounds = 0; nimp = 0
        while time() < deadline
            rounds += 1
            improved = false
            for j in 1:nJ
                time() >= deadline && break
                if resolve_item!(j)
                    improved = true; nimp += 1
                end
            end
            for j in 1:nJ
                time() >= deadline && break
                if elim_item!(j)
                    improved = true; nimp += 1
                end
            end
            for m in 1:nM
                time() >= deadline && break
                cnt = usecount()
                (purch[m] && cnt[m] > 0) || continue
                if close_machine!(m)
                    improved = true; nimp += 1
                end
            end
            if !improved
                for j1 in 1:nJ, j2 in (j1 + 1):nJ
                    time() >= deadline && break
                    if resolve_pair!(j1, j2)
                        improved = true; nimp += 1
                    end
                end
            end
            improved || break
        end
        recompute_res!()
        lst = (0, 0, 0)
        if time() < deadline
            lst = do_lns()
        end
        if !check_ok()
            return keep_input("check_failed")
        end
        used = falses(nM)
        for j in 1:nJ, t in 1:nT
            if Ym[j, t] > 0
                used[Ym[j, t]] = true
            end
        end
        Iv = zeros(nJ, nT)
        for j in 1:nJ
            inv = 0.0
            for t in 1:nT
                m = Ym[j, t]
                if m > 0
                    inv += X[j, t, m]
                end
                inv -= dem[j, t]
                Iv[j, t] = inv > 0.0 ? inv : 0.0
            end
        end
        vars = Dict{String,Float64}()
        for nm in vnames
            k = get(kinds, nm, nothing)
            if k === nothing
                vars[nm] = get(fsd, nm, 0.0)
            elseif k[1] == 1
                vars[nm] = Ym[k[2], k[3]] == k[4] ? X[k[2], k[3], k[4]] : 0.0
            elseif k[1] == 2
                vars[nm] = Ym[k[2], k[3]] == k[4] ? 1.0 : 0.0
            elseif k[1] == 3
                vars[nm] = Iv[k[2], k[3]]
            else
                vars[nm] = used[k[2]] ? 1.0 : 0.0
            end
        end
        z0 = of.constant; z1 = of.constant
        for (v, c) in of.terms
            nmv = name(v)
            z0 += c * get(fsd, nmv, 0.0)
            z1 += c * get(vars, nmv, 0.0)
        end
        if z1 < z0 - 1e-6
            return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("status" => "improved", "obj_in" => z0, "obj_out" => z1, "moves" => nimp, "rounds" => rounds, "lns_iters" => lst[1], "lns_acc" => lst[2], "lns_best" => lst[3]))
        end
        return keep_input("no_gain")
    end
    try
        return run_improve()
    catch
        return keep_input("exception")
    end
end