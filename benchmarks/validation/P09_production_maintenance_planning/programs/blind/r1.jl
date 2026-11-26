function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    T0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))

    function parse_model(lr)
        model = lr.original.model
        parsed = Dict{VariableRef,Tuple{Int,Int,Int}}()
        namemap = Dict{String,VariableRef}()
        nI = 0; nT = 0
        for v in all_variables(model)
            nm = name(v)
            namemap[nm] = v
            ps = split(nm, '_')
            if length(ps) == 3
                a = tryparse(Int, ps[2]); b = tryparse(Int, ps[3])
                (a === nothing || b === nothing) && continue
                p1 = ps[1]
                k = p1 == "y" ? 1 : p1 == "x" ? 2 : p1 == "I" ? 3 : p1 == "r" ? 4 : p1 == "z" ? 5 : 0
                k == 0 && continue
                parsed[v] = (k, a, b)
                if k != 5
                    nI = max(nI, a)
                end
                nT = max(nT, b)
            elseif length(ps) == 2 && ps[1] == "alpha"
                a = tryparse(Int, ps[2])
                a === nothing && continue
                parsed[v] = (6, a, 0)
                nT = max(nT, a)
            end
        end
        f = zeros(nI, nT); px = zeros(nI, nT); hI = zeros(nI, nT); phi = zeros(nI, nT)
        calpha = zeros(nT); cz = zeros(nT, nT)
        obj = objective_function(model)
        objconst = Float64(obj.constant)
        for (v, c) in obj.terms
            p = get(parsed, v, (0, 0, 0))
            k = p[1]; a = p[2]; b = p[3]
            if k == 1
                f[a,b] += c
            elseif k == 2
                px[a,b] += c
            elseif k == 3
                hI[a,b] += c
            elseif k == 4
                phi[a,b] += c
            elseif k == 5
                cz[a,b] += c
            elseif k == 6
                calpha[a] += c
            end
        end
        d = zeros(nI, nT); K = fill(Inf, nT); rho = zeros(nI, nT); aalpha = zeros(nT); az = zeros(nT, nT)
        M = fill(Inf, nI, nT); windows = Tuple{Int,Int}[]; forced = fill(-1, nT)
        for (F, S) in list_of_constraint_types(model)
            F == AffExpr || continue
            sn = string(S)
            for cref in all_constraints(model, F, S)
                cn = name(cref)
                fn = constraint_object(cref).func
                rhs = normalized_rhs(cref)
                if startswith(cn, "bal_")
                    ps = split(cn, '_')
                    if length(ps) == 3
                        a = tryparse(Int, ps[2]); b = tryparse(Int, ps[3])
                        if a !== nothing && b !== nothing && 1 <= a <= nI && 1 <= b <= nT
                            d[a,b] = rhs
                        end
                    end
                elseif startswith(cn, "cap_")
                    ps = split(cn, '_')
                    b = length(ps) == 2 ? tryparse(Int, ps[2]) : nothing
                    if b !== nothing && 1 <= b <= nT
                        K[b] = rhs
                        for (v, c) in fn.terms
                            p = get(parsed, v, (0, 0, 0))
                            if p[1] == 2
                                rho[p[2],p[3]] += c
                            elseif p[1] == 6
                                aalpha[p[2]] += c
                            elseif p[1] == 5
                                az[p[2],p[3]] += c
                            end
                        end
                    end
                elseif startswith(cn, "setup_link_")
                    cx = 0.0; cy = 0.0; ii = 0; tt = 0
                    for (v, c) in fn.terms
                        p = get(parsed, v, (0, 0, 0))
                        if p[1] == 2
                            cx = c
                        elseif p[1] == 1
                            cy = c; ii = p[2]; tt = p[3]
                        end
                    end
                    if ii > 0 && cx > 0 && cy < 0
                        M[ii,tt] = min(M[ii,tt], (rhs - cy) / cx)
                    end
                elseif startswith(cn, "pm_window")
                    lbw = typemax(Int); ubw = 0
                    for (v, c) in fn.terms
                        p = get(parsed, v, (0, 0, 0))
                        if p[1] == 6
                            lbw = min(lbw, p[2]); ubw = max(ubw, p[2])
                        end
                    end
                    if ubw > 0
                        push!(windows, (lbw, ubw))
                    end
                elseif occursin("EqualTo", sn) && length(fn.terms) == 1
                    for (v, c) in fn.terms
                        p = get(parsed, v, (0, 0, 0))
                        if p[1] == 6 && c != 0
                            forced[p[2]] = (rhs / c) > 0.5 ? 1 : 0
                        end
                    end
                end
            end
        end
        cumh = zeros(nI, nT)
        for i in 1:nI
            acc = 0.0
            for t in 1:nT
                cumh[i,t] = acc
                acc += hI[i,t]
            end
        end
        oi = Int[]; ot = Int[]; pv = Float64[]
        for i in 1:nI, t in 1:nT
            if d[i,t] > 0
                push!(oi, i); push!(ot, t); push!(pv, phi[i,t])
            end
        end
        perm = sortperm(pv, rev=true)
        oi2 = oi[perm]; ot2 = ot[perm]
        return (nI=nI, nT=nT, parsed=parsed, namemap=namemap, f=f, px=px, hI=hI, phi=phi, calpha=calpha, cz=cz, objconst=objconst, d=d, K=K, rho=rho, aalpha=aalpha, az=az, M=M, windows=windows, forced=forced, cumh=cumh, oi=oi2, ot=ot2)
    end

    function maint_of!(D, a, maint, zl)
        last = 0
        for t in 1:D.nT
            if a[t]
                maint[t] = D.aalpha[t]; zl[t] = 0; last = t
            else
                zl[t] = last
                maint[t] = last > 0 ? D.az[last, t] : 0.0
            end
        end
        return nothing
    end

    function fill_pass!(D, Y, rc, x, served)
        oi = D.oi; ot = D.ot
        for k in eachindex(oi)
            i = oi[k]; t = ot[k]
            rem = D.d[i,t] - served[i,t]
            rem <= 1e-9 && continue
            pt = D.phi[i,t]
            for s in t:-1:1
                Y[i,s] || continue
                rh = D.rho[i,s]
                if rh > 0 && rc[s] <= 1e-7
                    continue
                end
                if !(D.px[i,s] + D.cumh[i,t] - D.cumh[i,s] < pt)
                    continue
                end
                amt = rem
                if rh > 0
                    amt = min(amt, rc[s] / rh)
                end
                amt = min(amt, D.M[i,s] - x[i,s])
                amt <= 1e-7 && continue
                x[i,s] += amt; served[i,t] += amt; rem -= amt
                if rh > 0
                    rc[s] -= rh * amt
                end
                rem <= 1e-9 && break
            end
        end
        return nothing
    end

    function allocate!(D, Y, maint, rc, x, served)
        fill!(x, 0.0); fill!(served, 0.0)
        for t in 1:D.nT
            rc[t] = D.K[t] - maint[t]
        end
        fill_pass!(D, Y, rc, x, served)
        return nothing
    end

    function sol_cost(D, x, served, a, zl)
        c = D.objconst
        for i in 1:D.nI
            inv = 0.0
            for t in 1:D.nT
                xv = x[i,t]
                if xv > 0 || D.f[i,t] < 0
                    c += D.f[i,t]
                end
                c += D.px[i,t] * xv
                r = D.d[i,t] - served[i,t]
                r < 0 && (r = 0.0)
                inv = inv + xv + r - D.d[i,t]
                inv < 0 && (inv = 0.0)
                c += D.hI[i,t] * inv + D.phi[i,t] * r
            end
        end
        for t in 1:D.nT
            if a[t]
                c += D.calpha[t]
            elseif zl[t] > 0
                c += D.cz[zl[t], t]
            end
        end
        return c
    end

    function item_dp!(D, i, lam, Ydp, assignS, usage, G, choice, segc)
        nT = D.nT
        G[1] = 0.0
        for s in 1:nT
            segc[s] = 0.0
        end
        cumphi = 0.0
        for t in 1:nT
            dt = D.d[i,t]; pt = D.phi[i,t]
            cumphi += pt * dt
            best = cumphi; bcs = 0
            cht = D.cumh[i,t]
            for s in 1:t
                cs = D.px[i,s] + lam[s] * D.rho[i,s] + cht - D.cumh[i,s]
                segc[s] += (cs < pt ? cs : pt) * dt
                val = G[s] + D.f[i,s] + segc[s]
                if val < best - 1e-9
                    best = val; bcs = s
                end
            end
            G[t+1] = best; choice[t+1] = bcs
        end
        for t in 1:nT
            Ydp[i,t] = false; assignS[i,t] = 0
        end
        tt = nT
        while tt > 0
            s = choice[tt+1]
            s == 0 && break
            Ydp[i,s] = true
            for u in s:tt
                cs = D.px[i,s] + lam[s] * D.rho[i,s] + D.cumh[i,u] - D.cumh[i,s]
                if cs < D.phi[i,u] && D.d[i,u] > 0
                    assignS[i,u] = s
                    usage[s] += D.rho[i,s] * D.d[i,u]
                end
            end
            tt = s - 1
        end
        return G[nT+1]
    end

    function pm_dp!(D, lam, alpha, capcheck::Bool)
        nT = D.nT
        V = fill(Inf, nT + 1); NV = fill(Inf, nT + 1)
        back = zeros(Int, nT + 1, nT)
        V[1] = 0.0
        for t in 1:nT
            fill!(NV, Inf)
            Kt = D.K[t]
            for j in 0:(t-1)
                vj = V[j+1]
                vj == Inf && continue
                if D.forced[t] != 0 && !(j >= 1 && j == t - 1)
                    ok = !capcheck || D.aalpha[t] <= Kt + 1e-9
                    if ok
                        for w in D.windows
                            if w[1] <= t <= w[2] && j >= w[1]
                                ok = false; break
                            end
                        end
                    end
                    if ok
                        val = vj + D.calpha[t] + lam[t] * D.aalpha[t]
                        if val < NV[t+1]
                            NV[t+1] = val; back[t+1, t] = j
                        end
                    end
                end
                if D.forced[t] != 1
                    if j == 0
                        val = vj
                        ok = !capcheck || 0.0 <= Kt + 1e-9
                    else
                        val = vj + D.cz[j,t] + lam[t] * D.az[j,t]
                        ok = !capcheck || D.az[j,t] <= Kt + 1e-9
                    end
                    if ok && val < NV[j+1]
                        NV[j+1] = val; back[j+1, t] = j
                    end
                end
            end
            for w in D.windows
                if w[2] == t
                    for j in 0:min(t, w[1] - 1)
                        NV[j+1] = Inf
                    end
                end
            end
            copyto!(V, NV)
        end
        bj = argmin(V)
        bv = V[bj]
        bv == Inf && return Inf
        st = bj - 1
        fill!(alpha, false)
        for t in nT:-1:1
            if st == t
                alpha[t] = true
            end
            st = back[st+1, t]
        end
        return bv
    end

    function alpha_valid(D, a, maint)
        nT = D.nT
        for t in 1:nT
            if D.forced[t] == 1 && !a[t]
                return false
            end
            if D.forced[t] == 0 && a[t]
                return false
            end
            if t >= 2 && a[t] && a[t-1]
                return false
            end
            if maint[t] > D.K[t] + 1e-9
                return false
            end
        end
        for w in D.windows
            cnt = 0
            for t in w[1]:w[2]
                if a[t]
                    cnt += 1
                end
            end
            cnt == 1 || return false
        end
        return true
    end

    function repair_cs!(D, Ydp, assignS, maint, rc, x, served, ei, eu, ep)
        nT = D.nT; nI = D.nI
        fill!(x, 0.0); fill!(served, 0.0)
        for t in 1:nT
            rc[t] = D.K[t] - maint[t]
        end
        for s in 1:nT
            empty!(ei); empty!(eu); empty!(ep)
            load = 0.0
            for i in 1:nI
                Ydp[i,s] || continue
                for u in s:nT
                    if assignS[i,u] == s
                        push!(ei, i); push!(eu, u); push!(ep, D.phi[i,u])
                        load += D.rho[i,s] * D.d[i,u]
                    end
                end
            end
            isempty(ei) && continue
            perm = sortperm(ep)
            excess = load - max(rc[s], 0.0)
            for k in perm
                i = ei[k]; u = eu[k]; amt = D.d[i,u]; rh = D.rho[i,s]
                cut = 0.0
                if excess > 1e-9 && rh > 0
                    cut = min(amt, excess / rh)
                    excess -= cut * rh
                end
                keep = min(amt - cut, D.M[i,s] - x[i,s])
                if keep <= 1e-7
                    keep = 0.0
                end
                cut = amt - keep
                if keep > 0
                    x[i,s] += keep; served[i,u] += keep
                    rc[s] -= rh * keep
                end
                if cut > 1e-9
                    rem = cut
                    for s2 in (s-1):-1:1
                        Ydp[i,s2] || continue
                        r2 = D.rho[i,s2]
                        if r2 > 0 && rc[s2] <= 1e-7
                            continue
                        end
                        if !(D.px[i,s2] + D.cumh[i,u] - D.cumh[i,s2] < D.phi[i,u])
                            continue
                        end
                        a2 = rem
                        if r2 > 0
                            a2 = min(a2, rc[s2] / r2)
                        end
                        a2 = min(a2, D.M[i,s2] - x[i,s2])
                        a2 <= 1e-7 && continue
                        x[i,s2] += a2; served[i,u] += a2; rem -= a2
                        if r2 > 0
                            rc[s2] -= r2 * a2
                        end
                        rem <= 1e-9 && break
                    end
                end
            end
        end
        fill_pass!(D, Ydp, rc, x, served)
        return nothing
    end

    function subgrad!(D, deadline, theta0, ub0)
        nI = D.nI; nT = D.nT
        lam = zeros(nT); gbuf = zeros(nT); usage = zeros(nT)
        Ydp = fill(false, nI, nT); assignS = zeros(Int, nI, nT)
        G = zeros(nT + 1); choice = zeros(Int, nT + 1); segc = zeros(nT)
        alpha = fill(false, nT); maint = zeros(nT); zl = zeros(Int, nT); rc = zeros(nT)
        x1 = zeros(nI, nT); s1 = zeros(nI, nT); x2 = zeros(nI, nT); s2 = zeros(nI, nT)
        ei = Int[]; eu = Int[]; ep = Float64[]
        bx = zeros(nI, nT); bs = zeros(nI, nT); ba = fill(false, nT); bc = Inf
        theta = theta0; bestL = -Inf; noimp = 0; iter = 0
        while true
            iter += 1
            fill!(usage, 0.0)
            L = 0.0
            for t in 1:nT
                if lam[t] > 0
                    L -= lam[t] * D.K[t]
                end
            end
            for i in 1:nI
                L += item_dp!(D, i, lam, Ydp, assignS, usage, G, choice, segc)
            end
            pv = pm_dp!(D, lam, alpha, true)
            if pv == Inf
                pv = pm_dp!(D, lam, alpha, false)
                pv == Inf && break
            end
            L += pv
            maint_of!(D, alpha, maint, zl)
            for t in 1:nT
                usage[t] += maint[t]
            end
            if alpha_valid(D, alpha, maint)
                repair_cs!(D, Ydp, assignS, maint, rc, x1, s1, ei, eu, ep)
                c1 = sol_cost(D, x1, s1, alpha, zl)
                if c1 < bc - 1e-9
                    bc = c1; bx .= x1; bs .= s1; ba .= alpha
                end
                allocate!(D, Ydp, maint, rc, x2, s2)
                c2 = sol_cost(D, x2, s2, alpha, zl)
                if c2 < bc - 1e-9
                    bc = c2; bx .= x2; bs .= s2; ba .= alpha
                end
            end
            if L > bestL + 1e-9 * max(1.0, abs(bestL))
                bestL = L; noimp = 0
            else
                noimp += 1
                if noimp >= 8
                    theta *= 0.5; noimp = 0
                    if theta < 1e-3
                        theta = theta0
                    end
                end
            end
            time() > deadline && break
            nrm = 0.0
            for t in 1:nT
                g = isfinite(D.K[t]) ? usage[t] - D.K[t] : 0.0
                if lam[t] <= 0 && g < 0
                    g = 0.0
                end
                gbuf[t] = g; nrm += g * g
            end
            nrm < 1e-12 && break
            ub = min(ub0, bc)
            gap = 0.0
            if !isfinite(ub)
                gap = 0.1 * abs(L) + 1.0
            else
                gap = ub - L
                if !(gap > 1e-6 * max(1.0, abs(ub)))
                    gap = 0.01 * max(1.0, abs(ub))
                end
            end
            step = theta * gap / nrm
            for t in 1:nT
                lam[t] = max(0.0, lam[t] + step * gbuf[t])
            end
        end
        return bx, bs, ba, bc, iter, bestL
    end

    function build_vals(D, lr, x, served, a, zl)
        nI = D.nI; nT = D.nT
        Iv = zeros(nI, nT); rv = zeros(nI, nT)
        for i in 1:nI
            inv = 0.0
            for t in 1:nT
                r = D.d[i,t] - served[i,t]
                r < 0 && (r = 0.0)
                rv[i,t] = r
                inv = inv + x[i,t] + r - D.d[i,t]
                inv < 0 && (inv = 0.0)
                Iv[i,t] = inv
            end
        end
        vals = Dict{String,Float64}()
        for nm in lr.original.variable_names
            v = get(D.namemap, nm, nothing)
            val = 0.0
            if v !== nothing && haskey(D.parsed, v)
                p = D.parsed[v]
                k = p[1]; aa = p[2]; bb = p[3]
                if k == 1
                    val = (x[aa,bb] > 0 || D.f[aa,bb] < 0) ? 1.0 : 0.0
                elseif k == 2
                    val = x[aa,bb]
                elseif k == 3
                    val = Iv[aa,bb]
                elseif k == 4
                    val = rv[aa,bb]
                elseif k == 5
                    val = (!a[bb] && zl[bb] == aa) ? 1.0 : 0.0
                elseif k == 6
                    val = a[aa] ? 1.0 : 0.0
                end
            end
            vals[nm] = val
        end
        return vals
    end

    function check_feasible(lr, vals)
        model = lr.original.model
        vv = Dict{VariableRef,Float64}()
        for v in all_variables(model)
            nm = name(v)
            haskey(vals, nm) || return false
            val = Float64(vals[nm])
            isfinite(val) || return false
            if has_lower_bound(v) && val < lower_bound(v) - 1e-9
                return false
            end
            if has_upper_bound(v) && val > upper_bound(v) + 1e-9
                return false
            end
            if is_binary(v) && !(val == 0.0 || val == 1.0)
                return false
            end
            vv[v] = val
        end
        for (F, S) in list_of_constraint_types(model)
            F == AffExpr || continue
            sn = string(S)
            for cref in all_constraints(model, F, S)
                fn = constraint_object(cref).func
                lhs = 0.0
                for (v, c) in fn.terms
                    lhs += c * vv[v]
                end
                rhs = normalized_rhs(cref)
                tol = 1e-6 * max(1.0, abs(rhs))
                if occursin("LessThan", sn)
                    lhs > rhs + tol && return false
                elseif occursin("GreaterThan", sn)
                    lhs < rhs - tol && return false
                elseif occursin("EqualTo", sn)
                    abs(lhs - rhs) > tol && return false
                end
            end
        end
        return true
    end

    let
        DD = parse_model(lr)
        mnI = DD.nI; mnT = DD.nT
        mdl = T0 + max(0.2, min(0.3 * budget, budget - 2.0))
        rbx, rbs, rba, rbc, riters, rbL = subgrad!(DD, mdl, 2.0, Inf)
        mmaint = zeros(mnT); mzl = zeros(Int, mnT)
        if rbc < Inf
            maint_of!(DD, rba, mmaint, mzl)
            mvals = build_vals(DD, lr, rbx, rbs, rba, mzl)
            if check_feasible(lr, mvals)
                return Dict{String,Any}("method" => "agent_generated", "variables" => mvals, "diagnostics" => Dict{String,Any}("iters" => riters, "cost" => rbc, "lagr_bound" => (isfinite(rbL) ? rbL : 0.0)))
            end
        end
        malpha = fill(false, mnT)
        mpv = pm_dp!(DD, zeros(mnT), malpha, true)
        if mpv == Inf
            pm_dp!(DD, zeros(mnT), malpha, false)
        end
        maint_of!(DD, malpha, mmaint, mzl)
        Yall = fill(true, mnI, mnT); mrc = zeros(mnT); mxw = zeros(mnI, mnT); msw = zeros(mnI, mnT)
        allocate!(DD, Yall, mmaint, mrc, mxw, msw)
        mvals2 = build_vals(DD, lr, mxw, msw, malpha, mzl)
        if !check_feasible(lr, mvals2)
            fill!(mxw, 0.0); fill!(msw, 0.0)
            mvals2 = build_vals(DD, lr, mxw, msw, malpha, mzl)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => mvals2, "diagnostics" => Dict{String,Any}("iters" => riters, "fallback" => true))
    end
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    T0 = time()
    avail = Float64(get(primal_cfg, "max_runtime_sec", 20.0))

    lcg(r::UInt64) = r * 0x5851f42d4c957f2d + 0x14057b7ef767814f

    function parse_model(lr)
        model = lr.original.model
        parsed = Dict{VariableRef,Tuple{Int,Int,Int}}()
        namemap = Dict{String,VariableRef}()
        nI = 0; nT = 0
        for v in all_variables(model)
            nm = name(v)
            namemap[nm] = v
            ps = split(nm, '_')
            if length(ps) == 3
                a = tryparse(Int, ps[2]); b = tryparse(Int, ps[3])
                (a === nothing || b === nothing) && continue
                p1 = ps[1]
                k = p1 == "y" ? 1 : p1 == "x" ? 2 : p1 == "I" ? 3 : p1 == "r" ? 4 : p1 == "z" ? 5 : 0
                k == 0 && continue
                parsed[v] = (k, a, b)
                if k != 5
                    nI = max(nI, a)
                end
                nT = max(nT, b)
            elseif length(ps) == 2 && ps[1] == "alpha"
                a = tryparse(Int, ps[2])
                a === nothing && continue
                parsed[v] = (6, a, 0)
                nT = max(nT, a)
            end
        end
        f = zeros(nI, nT); px = zeros(nI, nT); hI = zeros(nI, nT); phi = zeros(nI, nT)
        calpha = zeros(nT); cz = zeros(nT, nT)
        obj = objective_function(model)
        objconst = Float64(obj.constant)
        for (v, c) in obj.terms
            p = get(parsed, v, (0, 0, 0))
            k = p[1]; a = p[2]; b = p[3]
            if k == 1
                f[a,b] += c
            elseif k == 2
                px[a,b] += c
            elseif k == 3
                hI[a,b] += c
            elseif k == 4
                phi[a,b] += c
            elseif k == 5
                cz[a,b] += c
            elseif k == 6
                calpha[a] += c
            end
        end
        d = zeros(nI, nT); K = fill(Inf, nT); rho = zeros(nI, nT); aalpha = zeros(nT); az = zeros(nT, nT)
        M = fill(Inf, nI, nT); windows = Tuple{Int,Int}[]; forced = fill(-1, nT)
        for (F, S) in list_of_constraint_types(model)
            F == AffExpr || continue
            sn = string(S)
            for cref in all_constraints(model, F, S)
                cn = name(cref)
                fn = constraint_object(cref).func
                rhs = normalized_rhs(cref)
                if startswith(cn, "bal_")
                    ps = split(cn, '_')
                    if length(ps) == 3
                        a = tryparse(Int, ps[2]); b = tryparse(Int, ps[3])
                        if a !== nothing && b !== nothing && 1 <= a <= nI && 1 <= b <= nT
                            d[a,b] = rhs
                        end
                    end
                elseif startswith(cn, "cap_")
                    ps = split(cn, '_')
                    b = length(ps) == 2 ? tryparse(Int, ps[2]) : nothing
                    if b !== nothing && 1 <= b <= nT
                        K[b] = rhs
                        for (v, c) in fn.terms
                            p = get(parsed, v, (0, 0, 0))
                            if p[1] == 2
                                rho[p[2],p[3]] += c
                            elseif p[1] == 6
                                aalpha[p[2]] += c
                            elseif p[1] == 5
                                az[p[2],p[3]] += c
                            end
                        end
                    end
                elseif startswith(cn, "setup_link_")
                    cx = 0.0; cy = 0.0; ii = 0; tt = 0
                    for (v, c) in fn.terms
                        p = get(parsed, v, (0, 0, 0))
                        if p[1] == 2
                            cx = c
                        elseif p[1] == 1
                            cy = c; ii = p[2]; tt = p[3]
                        end
                    end
                    if ii > 0 && cx > 0 && cy < 0
                        M[ii,tt] = min(M[ii,tt], (rhs - cy) / cx)
                    end
                elseif startswith(cn, "pm_window")
                    lbw = typemax(Int); ubw = 0
                    for (v, c) in fn.terms
                        p = get(parsed, v, (0, 0, 0))
                        if p[1] == 6
                            lbw = min(lbw, p[2]); ubw = max(ubw, p[2])
                        end
                    end
                    if ubw > 0
                        push!(windows, (lbw, ubw))
                    end
                elseif occursin("EqualTo", sn) && length(fn.terms) == 1
                    for (v, c) in fn.terms
                        p = get(parsed, v, (0, 0, 0))
                        if p[1] == 6 && c != 0
                            forced[p[2]] = (rhs / c) > 0.5 ? 1 : 0
                        end
                    end
                end
            end
        end
        cumh = zeros(nI, nT)
        for i in 1:nI
            acc = 0.0
            for t in 1:nT
                cumh[i,t] = acc
                acc += hI[i,t]
            end
        end
        oi = Int[]; ot = Int[]; pv = Float64[]
        for i in 1:nI, t in 1:nT
            if d[i,t] > 0
                push!(oi, i); push!(ot, t); push!(pv, phi[i,t])
            end
        end
        perm = sortperm(pv, rev=true)
        oi2 = oi[perm]; ot2 = ot[perm]
        return (nI=nI, nT=nT, parsed=parsed, namemap=namemap, f=f, px=px, hI=hI, phi=phi, calpha=calpha, cz=cz, objconst=objconst, d=d, K=K, rho=rho, aalpha=aalpha, az=az, M=M, windows=windows, forced=forced, cumh=cumh, oi=oi2, ot=ot2)
    end

    function maint_of!(D, a, maint, zl)
        last = 0
        for t in 1:D.nT
            if a[t]
                maint[t] = D.aalpha[t]; zl[t] = 0; last = t
            else
                zl[t] = last
                maint[t] = last > 0 ? D.az[last, t] : 0.0
            end
        end
        return nothing
    end

    function fill_pass!(D, Y, rc, x, served)
        oi = D.oi; ot = D.ot
        for k in eachindex(oi)
            i = oi[k]; t = ot[k]
            rem = D.d[i,t] - served[i,t]
            rem <= 1e-9 && continue
            pt = D.phi[i,t]
            for s in t:-1:1
                Y[i,s] || continue
                rh = D.rho[i,s]
                if rh > 0 && rc[s] <= 1e-7
                    continue
                end
                if !(D.px[i,s] + D.cumh[i,t] - D.cumh[i,s] < pt)
                    continue
                end
                amt = rem
                if rh > 0
                    amt = min(amt, rc[s] / rh)
                end
                amt = min(amt, D.M[i,s] - x[i,s])
                amt <= 1e-7 && continue
                x[i,s] += amt; served[i,t] += amt; rem -= amt
                if rh > 0
                    rc[s] -= rh * amt
                end
                rem <= 1e-9 && break
            end
        end
        return nothing
    end

    function allocate!(D, Y, maint, rc, x, served)
        fill!(x, 0.0); fill!(served, 0.0)
        for t in 1:D.nT
            rc[t] = D.K[t] - maint[t]
        end
        fill_pass!(D, Y, rc, x, served)
        return nothing
    end

    function sol_cost(D, x, served, a, zl)
        c = D.objconst
        for i in 1:D.nI
            inv = 0.0
            for t in 1:D.nT
                xv = x[i,t]
                if xv > 0 || D.f[i,t] < 0
                    c += D.f[i,t]
                end
                c += D.px[i,t] * xv
                r = D.d[i,t] - served[i,t]
                r < 0 && (r = 0.0)
                inv = inv + xv + r - D.d[i,t]
                inv < 0 && (inv = 0.0)
                c += D.hI[i,t] * inv + D.phi[i,t] * r
            end
        end
        for t in 1:D.nT
            if a[t]
                c += D.calpha[t]
            elseif zl[t] > 0
                c += D.cz[zl[t], t]
            end
        end
        return c
    end

    function item_dp!(D, i, lam, Ydp, assignS, usage, G, choice, segc)
        nT = D.nT
        G[1] = 0.0
        for s in 1:nT
            segc[s] = 0.0
        end
        cumphi = 0.0
        for t in 1:nT
            dt = D.d[i,t]; pt = D.phi[i,t]
            cumphi += pt * dt
            best = cumphi; bcs = 0
            cht = D.cumh[i,t]
            for s in 1:t
                cs = D.px[i,s] + lam[s] * D.rho[i,s] + cht - D.cumh[i,s]
                segc[s] += (cs < pt ? cs : pt) * dt
                val = G[s] + D.f[i,s] + segc[s]
                if val < best - 1e-9
                    best = val; bcs = s
                end
            end
            G[t+1] = best; choice[t+1] = bcs
        end
        for t in 1:nT
            Ydp[i,t] = false; assignS[i,t] = 0
        end
        tt = nT
        while tt > 0
            s = choice[tt+1]
            s == 0 && break
            Ydp[i,s] = true
            for u in s:tt
                cs = D.px[i,s] + lam[s] * D.rho[i,s] + D.cumh[i,u] - D.cumh[i,s]
                if cs < D.phi[i,u] && D.d[i,u] > 0
                    assignS[i,u] = s
                    usage[s] += D.rho[i,s] * D.d[i,u]
                end
            end
            tt = s - 1
        end
        return G[nT+1]
    end

    function pm_dp!(D, lam, alpha, capcheck::Bool)
        nT = D.nT
        V = fill(Inf, nT + 1); NV = fill(Inf, nT + 1)
        back = zeros(Int, nT + 1, nT)
        V[1] = 0.0
        for t in 1:nT
            fill!(NV, Inf)
            Kt = D.K[t]
            for j in 0:(t-1)
                vj = V[j+1]
                vj == Inf && continue
                if D.forced[t] != 0 && !(j >= 1 && j == t - 1)
                    ok = !capcheck || D.aalpha[t] <= Kt + 1e-9
                    if ok
                        for w in D.windows
                            if w[1] <= t <= w[2] && j >= w[1]
                                ok = false; break
                            end
                        end
                    end
                    if ok
                        val = vj + D.calpha[t] + lam[t] * D.aalpha[t]
                        if val < NV[t+1]
                            NV[t+1] = val; back[t+1, t] = j
                        end
                    end
                end
                if D.forced[t] != 1
                    if j == 0
                        val = vj
                        ok = !capcheck || 0.0 <= Kt + 1e-9
                    else
                        val = vj + D.cz[j,t] + lam[t] * D.az[j,t]
                        ok = !capcheck || D.az[j,t] <= Kt + 1e-9
                    end
                    if ok && val < NV[j+1]
                        NV[j+1] = val; back[j+1, t] = j
                    end
                end
            end
            for w in D.windows
                if w[2] == t
                    for j in 0:min(t, w[1] - 1)
                        NV[j+1] = Inf
                    end
                end
            end
            copyto!(V, NV)
        end
        bj = argmin(V)
        bv = V[bj]
        bv == Inf && return Inf
        st = bj - 1
        fill!(alpha, false)
        for t in nT:-1:1
            if st == t
                alpha[t] = true
            end
            st = back[st+1, t]
        end
        return bv
    end

    function alpha_valid(D, a, maint)
        nT = D.nT
        for t in 1:nT
            if D.forced[t] == 1 && !a[t]
                return false
            end
            if D.forced[t] == 0 && a[t]
                return false
            end
            if t >= 2 && a[t] && a[t-1]
                return false
            end
            if maint[t] > D.K[t] + 1e-9
                return false
            end
        end
        for w in D.windows
            cnt = 0
            for t in w[1]:w[2]
                if a[t]
                    cnt += 1
                end
            end
            cnt == 1 || return false
        end
        return true
    end

    function repair_cs!(D, Ydp, assignS, maint, rc, x, served, ei, eu, ep)
        nT = D.nT; nI = D.nI
        fill!(x, 0.0); fill!(served, 0.0)
        for t in 1:nT
            rc[t] = D.K[t] - maint[t]
        end
        for s in 1:nT
            empty!(ei); empty!(eu); empty!(ep)
            load = 0.0
            for i in 1:nI
                Ydp[i,s] || continue
                for u in s:nT
                    if assignS[i,u] == s
                        push!(ei, i); push!(eu, u); push!(ep, D.phi[i,u])
                        load += D.rho[i,s] * D.d[i,u]
                    end
                end
            end
            isempty(ei) && continue
            perm = sortperm(ep)
            excess = load - max(rc[s], 0.0)
            for k in perm
                i = ei[k]; u = eu[k]; amt = D.d[i,u]; rh = D.rho[i,s]
                cut = 0.0
                if excess > 1e-9 && rh > 0
                    cut = min(amt, excess / rh)
                    excess -= cut * rh
                end
                keep = min(amt - cut, D.M[i,s] - x[i,s])
                if keep <= 1e-7
                    keep = 0.0
                end
                cut = amt - keep
                if keep > 0
                    x[i,s] += keep; served[i,u] += keep
                    rc[s] -= rh * keep
                end
                if cut > 1e-9
                    rem = cut
                    for s2 in (s-1):-1:1
                        Ydp[i,s2] || continue
                        r2 = D.rho[i,s2]
                        if r2 > 0 && rc[s2] <= 1e-7
                            continue
                        end
                        if !(D.px[i,s2] + D.cumh[i,u] - D.cumh[i,s2] < D.phi[i,u])
                            continue
                        end
                        a2 = rem
                        if r2 > 0
                            a2 = min(a2, rc[s2] / r2)
                        end
                        a2 = min(a2, D.M[i,s2] - x[i,s2])
                        a2 <= 1e-7 && continue
                        x[i,s2] += a2; served[i,u] += a2; rem -= a2
                        if r2 > 0
                            rc[s2] -= r2 * a2
                        end
                        rem <= 1e-9 && break
                    end
                end
            end
        end
        fill_pass!(D, Ydp, rc, x, served)
        return nothing
    end

    function subgrad!(D, deadline, theta0, ub0)
        nI = D.nI; nT = D.nT
        lam = zeros(nT); gbuf = zeros(nT); usage = zeros(nT)
        Ydp = fill(false, nI, nT); assignS = zeros(Int, nI, nT)
        G = zeros(nT + 1); choice = zeros(Int, nT + 1); segc = zeros(nT)
        alpha = fill(false, nT); maint = zeros(nT); zl = zeros(Int, nT); rc = zeros(nT)
        x1 = zeros(nI, nT); s1 = zeros(nI, nT); x2 = zeros(nI, nT); s2 = zeros(nI, nT)
        ei = Int[]; eu = Int[]; ep = Float64[]
        bx = zeros(nI, nT); bs = zeros(nI, nT); ba = fill(false, nT); bc = Inf
        theta = theta0; bestL = -Inf; noimp = 0; iter = 0
        while true
            iter += 1
            fill!(usage, 0.0)
            L = 0.0
            for t in 1:nT
                if lam[t] > 0
                    L -= lam[t] * D.K[t]
                end
            end
            for i in 1:nI
                L += item_dp!(D, i, lam, Ydp, assignS, usage, G, choice, segc)
            end
            pv = pm_dp!(D, lam, alpha, true)
            if pv == Inf
                pv = pm_dp!(D, lam, alpha, false)
                pv == Inf && break
            end
            L += pv
            maint_of!(D, alpha, maint, zl)
            for t in 1:nT
                usage[t] += maint[t]
            end
            if alpha_valid(D, alpha, maint)
                repair_cs!(D, Ydp, assignS, maint, rc, x1, s1, ei, eu, ep)
                c1 = sol_cost(D, x1, s1, alpha, zl)
                if c1 < bc - 1e-9
                    bc = c1; bx .= x1; bs .= s1; ba .= alpha
                end
                allocate!(D, Ydp, maint, rc, x2, s2)
                c2 = sol_cost(D, x2, s2, alpha, zl)
                if c2 < bc - 1e-9
                    bc = c2; bx .= x2; bs .= s2; ba .= alpha
                end
            end
            if L > bestL + 1e-9 * max(1.0, abs(bestL))
                bestL = L; noimp = 0
            else
                noimp += 1
                if noimp >= 8
                    theta *= 0.5; noimp = 0
                    if theta < 1e-3
                        theta = theta0
                    end
                end
            end
            time() > deadline && break
            nrm = 0.0
            for t in 1:nT
                g = isfinite(D.K[t]) ? usage[t] - D.K[t] : 0.0
                if lam[t] <= 0 && g < 0
                    g = 0.0
                end
                gbuf[t] = g; nrm += g * g
            end
            nrm < 1e-12 && break
            ub = min(ub0, bc)
            gap = 0.0
            if !isfinite(ub)
                gap = 0.1 * abs(L) + 1.0
            else
                gap = ub - L
                if !(gap > 1e-6 * max(1.0, abs(ub)))
                    gap = 0.01 * max(1.0, abs(ub))
                end
            end
            step = theta * gap / nrm
            for t in 1:nT
                lam[t] = max(0.0, lam[t] + step * gbuf[t])
            end
        end
        return bx, bs, ba, bc, iter, bestL
    end

    function build_vals(D, lr, x, served, a, zl)
        nI = D.nI; nT = D.nT
        Iv = zeros(nI, nT); rv = zeros(nI, nT)
        for i in 1:nI
            inv = 0.0
            for t in 1:nT
                r = D.d[i,t] - served[i,t]
                r < 0 && (r = 0.0)
                rv[i,t] = r
                inv = inv + x[i,t] + r - D.d[i,t]
                inv < 0 && (inv = 0.0)
                Iv[i,t] = inv
            end
        end
        vals = Dict{String,Float64}()
        for nm in lr.original.variable_names
            v = get(D.namemap, nm, nothing)
            val = 0.0
            if v !== nothing && haskey(D.parsed, v)
                p = D.parsed[v]
                k = p[1]; aa = p[2]; bb = p[3]
                if k == 1
                    val = (x[aa,bb] > 0 || D.f[aa,bb] < 0) ? 1.0 : 0.0
                elseif k == 2
                    val = x[aa,bb]
                elseif k == 3
                    val = Iv[aa,bb]
                elseif k == 4
                    val = rv[aa,bb]
                elseif k == 5
                    val = (!a[bb] && zl[bb] == aa) ? 1.0 : 0.0
                elseif k == 6
                    val = a[aa] ? 1.0 : 0.0
                end
            end
            vals[nm] = val
        end
        return vals
    end

    function obj_of(lr, vals)
        obj = objective_function(lr.original.model)
        c = Float64(obj.constant)
        for (v, cf) in obj.terms
            c += cf * Float64(get(vals, name(v), 0.0))
        end
        return c
    end

    function check_feasible(lr, vals)
        model = lr.original.model
        vv = Dict{VariableRef,Float64}()
        for v in all_variables(model)
            nm = name(v)
            haskey(vals, nm) || return false
            val = Float64(vals[nm])
            isfinite(val) || return false
            if has_lower_bound(v) && val < lower_bound(v) - 1e-9
                return false
            end
            if has_upper_bound(v) && val > upper_bound(v) + 1e-9
                return false
            end
            if is_binary(v) && !(val == 0.0 || val == 1.0)
                return false
            end
            vv[v] = val
        end
        for (F, S) in list_of_constraint_types(model)
            F == AffExpr || continue
            sn = string(S)
            for cref in all_constraints(model, F, S)
                fn = constraint_object(cref).func
                lhs = 0.0
                for (v, c) in fn.terms
                    lhs += c * vv[v]
                end
                rhs = normalized_rhs(cref)
                tol = 1e-6 * max(1.0, abs(rhs))
                if occursin("LessThan", sn)
                    lhs > rhs + tol && return false
                elseif occursin("GreaterThan", sn)
                    lhs < rhs - tol && return false
                elseif occursin("EqualTo", sn)
                    abs(lhs - rhs) > tol && return false
                end
            end
        end
        return true
    end

    function build_exact(D)
        nI = D.nI; nT = D.nT
        on = true
        rhoi = ones(nI)
        for i in 1:nI
            r0 = D.rho[i,1]
            if !(r0 > 0)
                on = false
            end
            rhoi[i] = r0 > 0 ? r0 : 1.0
            for t in 1:nT
                if abs(D.rho[i,t] - r0) > 1e-12 * max(1.0, abs(r0)) || D.px[i,t] != 0.0 || D.hI[i,t] != 0.0
                    on = false
                end
            end
        end
        for t in 1:nT
            if !isfinite(D.K[t])
                on = false
            end
        end
        qi = Int[]; qt = Int[]; qD = Float64[]; qw = Float64[]
        for i in 1:nI, t in 1:nT
            if D.d[i,t] > 0 && D.phi[i,t] > 0
                push!(qi, i); push!(qt, t); push!(qD, rhoi[i] * D.d[i,t]); push!(qw, D.phi[i,t] / rhoi[i])
            end
        end
        perm = sortperm(qw, rev=true)
        qi = qi[perm]; qt = qt[perm]; qD = qD[perm]
        nq = max(length(qi), 1)
        return (on=on, qi=qi, qt=qt, qD=qD, rhoi=rhoi, G=zeros(nq, nT), inl=fill(false, nq, nT), flq=[Int[] for s in 1:nT], dead=fill(false, nT), vis=fill(false, nT), par=zeros(Int, nT), viq=zeros(Int, nT), queue=zeros(Int, nT), setarr=zeros(Int, nI, nT), setcnt=zeros(Int, nI))
    end

    function exact_alloc!(D, E, Y, maint, rc, x, served)
        nI = D.nI; nT = D.nT
        G = E.G; inl = E.inl; flq = E.flq; dead = E.dead; vis = E.vis; par = E.par; viq = E.viq; queue = E.queue; setarr = E.setarr; setcnt = E.setcnt
        qi = E.qi; qt = E.qt; qD = E.qD; rhoi = E.rhoi
        tol = 1e-9
        for s in 1:nT
            for q in flq[s]
                G[q,s] = 0.0; inl[q,s] = false
            end
            empty!(flq[s])
            rc[s] = D.K[s] - maint[s]
            if rc[s] < 0
                rc[s] = 0.0
            end
            dead[s] = false
        end
        for i in 1:nI
            c = 0
            for s in 1:nT
                if Y[i,s]
                    c += 1; setarr[i,c] = s
                end
            end
            setcnt[i] = c
        end
        fill!(x, 0.0); fill!(served, 0.0)
        for q in eachindex(qi)
            i = qi[q]; t = qt[q]; R = qD[q]
            nc = setcnt[i]
            nc == 0 && continue
            for k in nc:-1:1
                s = setarr[i,k]
                s > t && continue
                rc[s] <= tol && continue
                a = R < rc[s] ? R : rc[s]
                if !inl[q,s]
                    inl[q,s] = true; push!(flq[s], q)
                end
                G[q,s] += a; rc[s] -= a; R -= a
                R <= tol && break
            end
            while R > tol
                fill!(vis, false)
                tail = 0
                for k in 1:nc
                    s = setarr[i,k]
                    s > t && break
                    dead[s] && continue
                    vis[s] = true; par[s] = 0; tail += 1; queue[tail] = s
                end
                tail == 0 && break
                head = 1; found = 0
                while head <= tail && found == 0
                    s = queue[head]; head += 1
                    for q2 in flq[s]
                        G[q2,s] <= tol && continue
                        i2 = qi[q2]; t2 = qt[q2]
                        for k in 1:setcnt[i2]
                            s2 = setarr[i2,k]
                            s2 > t2 && break
                            (vis[s2] || dead[s2]) && continue
                            vis[s2] = true; par[s2] = s; viq[s2] = q2; tail += 1; queue[tail] = s2
                            if rc[s2] > tol
                                found = s2; break
                            end
                        end
                        found != 0 && break
                    end
                end
                if found == 0
                    for k in 1:tail
                        dead[queue[k]] = true
                    end
                    break
                end
                b = R < rc[found] ? R : rc[found]
                node = found
                while par[node] != 0
                    g = G[viq[node], par[node]]
                    if g < b
                        b = g
                    end
                    node = par[node]
                end
                node = found
                while par[node] != 0
                    q2 = viq[node]; p = par[node]
                    G[q2,p] -= b
                    if !inl[q2,node]
                        inl[q2,node] = true; push!(flq[node], q2)
                    end
                    G[q2,node] += b
                    node = p
                end
                if !inl[q,node]
                    inl[q,node] = true; push!(flq[node], q)
                end
                G[q,node] += b
                rc[found] -= b; R -= b
                b <= tol && break
            end
            sv = (qD[q] - R) / rhoi[i]
            served[i,t] = sv > 0 ? sv : 0.0
        end
        for s in 1:nT
            for q in flq[s]
                g = G[q,s]
                g > 0 || continue
                i = qi[q]
                x[i,s] += g / rhoi[i]
            end
        end
        return nothing
    end

    function evalc!(D, E, Y, a, maint, zl, rc, xw, sw, xe, se, st, ref)
        allocate!(D, Y, maint, rc, xw, sw)
        cg = sol_cost(D, xw, sw, a, zl)
        if E.on
            st[2] += 1.0
            if st[2] <= 300.0 || cg < ref + 1.25 * st[3] + 1e-6
                exact_alloc!(D, E, Y, maint, rc, xe, se)
                ce = sol_cost(D, xe, se, a, zl)
                gp = cg - ce
                if gp > st[3]
                    st[3] = gp
                end
                st[1] += 1.0
                if ce < cg
                    xw .= xe; sw .= se
                    return ce
                end
            end
        end
        return cg
    end

    function clean!(Y, xw, D)
        for i in 1:D.nI, t in 1:D.nT
            Y[i,t] = xw[i,t] > 0 || (Y[i,t] && D.f[i,t] < 0)
        end
        return nothing
    end

    function local_search!(D, E, Yc, ac, curc0, dl, maintc, zlc, maintw, zlw, rc, xw, sw, xe, se, st)
        nI = D.nI; nT = D.nT
        curc = curc0
        maint_of!(D, ac, maintc, zlc)
        epsv = 1e-7
        improved = true
        while improved
            improved = false
            for s in 1:nT, i in 1:nI
                if time() > dl
                    return curc
                end
                if Yc[i,s]
                    Yc[i,s] = false
                    c = evalc!(D, E, Yc, ac, maintc, zlc, rc, xw, sw, xe, se, st, curc)
                    if c < curc - epsv
                        curc = c; clean!(Yc, xw, D); improved = true
                        continue
                    end
                    Yc[i,s] = true
                    moved = false
                    for dd in (-1, 1, -2, 2, -3, 3, -4, 4)
                        s2 = s + dd
                        if s2 < 1 || s2 > nT || Yc[i,s2]
                            continue
                        end
                        Yc[i,s] = false; Yc[i,s2] = true
                        c = evalc!(D, E, Yc, ac, maintc, zlc, rc, xw, sw, xe, se, st, curc)
                        if c < curc - epsv
                            curc = c; clean!(Yc, xw, D); improved = true; moved = true
                            break
                        end
                        Yc[i,s] = true; Yc[i,s2] = false
                    end
                    moved && continue
                    for i2 in 1:nI
                        if i2 == i || Yc[i2,s]
                            continue
                        end
                        Yc[i,s] = false; Yc[i2,s] = true
                        c = evalc!(D, E, Yc, ac, maintc, zlc, rc, xw, sw, xe, se, st, curc)
                        if c < curc - epsv
                            curc = c; clean!(Yc, xw, D); improved = true; moved = true
                            break
                        end
                        Yc[i,s] = true; Yc[i2,s] = false
                    end
                else
                    Yc[i,s] = true
                    c = evalc!(D, E, Yc, ac, maintc, zlc, rc, xw, sw, xe, se, st, curc)
                    if c < curc - epsv
                        curc = c; clean!(Yc, xw, D); improved = true
                    else
                        Yc[i,s] = false
                    end
                end
            end
            for t in 1:nT
                if time() > dl
                    return curc
                end
                (ac[t] && D.forced[t] != 1) || continue
                for dd in (-1, 1, -2, 2, 0)
                    t2 = t + dd
                    if dd != 0 && (t2 < 1 || t2 > nT || ac[t2])
                        continue
                    end
                    ac[t] = false
                    if dd != 0
                        ac[t2] = true
                    end
                    maint_of!(D, ac, maintw, zlw)
                    acc = false
                    if alpha_valid(D, ac, maintw)
                        c = evalc!(D, E, Yc, ac, maintw, zlw, rc, xw, sw, xe, se, st, curc)
                        if c < curc - epsv
                            curc = c; maintc .= maintw; zlc .= zlw; clean!(Yc, xw, D); improved = true; acc = true
                        end
                    end
                    acc && break
                    ac[t] = true
                    if dd != 0
                        ac[t2] = false
                    end
                end
            end
            for t in 1:nT
                if time() > dl
                    return curc
                end
                (!ac[t] && D.forced[t] != 0) || continue
                ac[t] = true
                maint_of!(D, ac, maintw, zlw)
                acc = false
                if alpha_valid(D, ac, maintw)
                    c = evalc!(D, E, Yc, ac, maintw, zlw, rc, xw, sw, xe, se, st, curc)
                    if c < curc - epsv
                        curc = c; maintc .= maintw; zlc .= zlw; clean!(Yc, xw, D); improved = true; acc = true
                    end
                end
                if !acc
                    ac[t] = false
                end
            end
        end
        return curc
    end

    function pick_kth(Y, nI, nT, kth)
        seen = 0
        for s in 1:nT, i in 1:nI
            if Y[i,s]
                seen += 1
                seen == kth && return (i, s)
            end
        end
        return (0, 0)
    end

    function sa_run!(D, E, Yc, ac, aw, dl, Th, Tl, rng0, maintc, zlc, maintw, zlw, rc, xw, sw, xe, se, Ysb, asb, gst)
        nI = D.nI; nT = D.nT
        rng = rng0
        maint_of!(D, ac, maintc, zlc)
        if E.on
            exact_alloc!(D, E, Yc, maintc, rc, xw, sw)
        else
            allocate!(D, Yc, maintc, rc, xw, sw)
        end
        curc = sol_cost(D, xw, sw, ac, zlc)
        clean!(Yc, xw, D)
        bc = curc; Ysb .= Yc; asb .= ac
        t0 = time(); span = max(dl - t0, 1e-3)
        T = Th; it = 0
        while true
            it += 1
            if (it & 31) == 1
                now = time()
                now >= dl && break
                T = Th * (Tl / Th)^((now - t0) / span)
            end
            rng = lcg(rng)
            r = Int((rng >> 33) % UInt64(100))
            pmmove = false
            c1i = 0; c1s = 0; c2i = 0; c2s = 0
            if r < 6
                aw .= ac
                rng = lcg(rng)
                t = Int((rng >> 33) % UInt64(nT)) + 1
                D.forced[t] == -1 || continue
                if aw[t]
                    rng = lcg(rng)
                    op = Int((rng >> 33) % UInt64(5))
                    aw[t] = false
                    if op > 0
                        dd = op <= 2 ? op - 3 : op - 2
                        t2 = t + dd
                        if t2 < 1 || t2 > nT || aw[t2] || D.forced[t2] != -1
                            continue
                        end
                        aw[t2] = true
                    end
                else
                    aw[t] = true
                end
                maint_of!(D, aw, maintw, zlw)
                alpha_valid(D, aw, maintw) || continue
                pmmove = true
            else
                if r < 36 || r >= 56
                    cnt = count(Yc)
                    cnt == 0 && continue
                    rng = lcg(rng)
                    kth = Int((rng >> 33) % UInt64(cnt)) + 1
                    pr = pick_kth(Yc, nI, nT, kth)
                    fi = pr[1]; fs = pr[2]
                    fi == 0 && continue
                    if r < 36
                        Yc[fi,fs] = false; c1i = fi; c1s = fs
                    elseif r < 80
                        rng = lcg(rng)
                        dd = Int((rng >> 33) % UInt64(8))
                        s2 = dd < 4 ? fs - dd - 1 : fs + dd - 3
                        if s2 < 1 || s2 > nT || Yc[fi,s2]
                            continue
                        end
                        Yc[fi,fs] = false; Yc[fi,s2] = true
                        c1i = fi; c1s = fs; c2i = fi; c2s = s2
                    else
                        rng = lcg(rng)
                        i2 = Int((rng >> 33) % UInt64(nI)) + 1
                        if i2 == fi || Yc[i2,fs]
                            continue
                        end
                        Yc[fi,fs] = false; Yc[i2,fs] = true
                        c1i = fi; c1s = fs; c2i = i2; c2s = fs
                    end
                else
                    rng = lcg(rng)
                    ii = Int((rng >> 33) % UInt64(nI)) + 1
                    rng = lcg(rng)
                    ss = Int((rng >> 33) % UInt64(nT)) + 1
                    Yc[ii,ss] && continue
                    Yc[ii,ss] = true; c2i = ii; c2s = ss
                end
            end
            ma = pmmove ? maintw : maintc
            za = pmmove ? zlw : zlc
            aa = pmmove ? aw : ac
            rng = lcg(rng)
            u = (Float64(rng >> 11) + 0.5) / 9.007199254740992e15
            thr = curc - T * log(u)
            allocate!(D, Yc, ma, rc, xw, sw)
            c = sol_cost(D, xw, sw, aa, za)
            acc = false
            if E.on
                if c <= thr + gst[1]
                    exact_alloc!(D, E, Yc, ma, rc, xe, se)
                    ce = sol_cost(D, xe, se, aa, za)
                    gp = c - ce
                    gst[1] = max(gst[1] * 0.998, gp)
                    if ce < c
                        xw .= xe; sw .= se; c = ce
                    end
                    acc = c <= thr
                end
            else
                acc = c <= thr
            end
            if acc
                curc = c
                if pmmove
                    ac .= aw; maintc .= maintw; zlc .= zlw
                end
                clean!(Yc, xw, D)
                if curc < bc - 1e-7
                    bc = curc; Ysb .= Yc; asb .= ac
                end
            else
                if c1i > 0
                    Yc[c1i,c1s] = true
                end
                if c2i > 0
                    Yc[c2i,c2s] = false
                end
            end
        end
        return bc, rng, it
    end

    let
        DD = parse_model(lr)
        mnI = DD.nI; mnT = DD.nT
        EE = build_exact(DD)
        mxe = zeros(mnI, mnT); mse = zeros(mnI, mnT); mst = zeros(3)
        inobj = obj_of(lr, feasible_solution)
        mdl1 = T0 + 0.15 * avail
        mdlE = T0 + 0.86 * avail
        rbx, rbs, rba, rbc, riters, rbL = subgrad!(DD, mdl1, 0.5, inobj)
        mmaintc = zeros(mnT); mzlc = zeros(Int, mnT); mmaintw = zeros(mnT); mzlw = zeros(Int, mnT)
        mrc = zeros(mnT); mxw = zeros(mnI, mnT); msw = zeros(mnI, mnT)
        Yin = fill(false, mnI, mnT); ain = fill(false, mnT)
        for (nm, vr) in DD.namemap
            pp = get(DD.parsed, vr, (0, 0, 0))
            if pp[1] == 1
                Yin[pp[2], pp[3]] = Float64(get(feasible_solution, nm, 0.0)) > 0.5
            elseif pp[1] == 6
                ain[pp[2]] = Float64(get(feasible_solution, nm, 0.0)) > 0.5
            end
        end
        Yb = copy(Yin); ab = copy(ain); bestc = Inf
        maint_of!(DD, ain, mmaintc, mzlc)
        if alpha_valid(DD, ain, mmaintc)
            bestc = evalc!(DD, EE, Yin, ain, mmaintc, mzlc, mrc, mxw, msw, mxe, mse, mst, Inf)
            clean!(Yb, mxw, DD)
        end
        if rbc < Inf
            Ys = fill(false, mnI, mnT)
            for i in 1:mnI, t in 1:mnT
                Ys[i,t] = rbx[i,t] > 0
            end
            maint_of!(DD, rba, mmaintc, mzlc)
            if alpha_valid(DD, rba, mmaintc)
                cc = evalc!(DD, EE, Ys, rba, mmaintc, mzlc, mrc, mxw, msw, mxe, mse, mst, Inf)
                if cc < bestc
                    bestc = cc; clean!(Ys, mxw, DD); Yb .= Ys; ab .= rba
                end
            end
        end
        nls = 0; nsa = 0
        if bestc < Inf
            Yc = copy(Yb); ac = copy(ab)
            mcurc = local_search!(DD, EE, Yc, ac, bestc, min(T0 + 0.32 * avail, mdlE), mmaintc, mzlc, mmaintw, mzlw, mrc, mxw, msw, mxe, mse, mst)
            nls += 1
            if mcurc < bestc - 1e-7
                bestc = mcurc; Yb .= Yc; ab .= ac
            end
            fsum = 0.0; fcnt = 0
            for i in 1:mnI, t in 1:mnT
                if DD.f[i,t] > 0
                    fsum += DD.f[i,t]; fcnt += 1
                end
            end
            fsc = fcnt > 0 ? fsum / fcnt : max(1.0, 1e-4 * abs(bestc))
            Th = 0.03 * fsc; Tl = 0.0005 * fsc
            aw = fill(false, mnT); Ysb = copy(Yb); asb = copy(ab)
            gst = [0.5 * mst[3]]
            rng = UInt64(0x9E3779B97F4A7C15)
            nseg = 3
            for sg in 1:nseg
                now = time()
                now >= mdlE - 0.05 && break
                segT = (mdlE - now) / (nseg - sg + 1)
                Yc .= Yb; ac .= ab
                sbc, rng, its = sa_run!(DD, EE, Yc, ac, aw, now + 0.75 * segT, Th, Tl, rng, mmaintc, mzlc, mmaintw, mzlw, mrc, mxw, msw, mxe, mse, Ysb, asb, gst)
                nsa += its
                Yc .= Ysb; ac .= asb
                lc = local_search!(DD, EE, Yc, ac, sbc, now + segT, mmaintc, mzlc, mmaintw, mzlw, mrc, mxw, msw, mxe, mse, mst)
                nls += 1
                if lc < bestc - 1e-7
                    bestc = lc; Yb .= Yc; ab .= ac
                end
            end
        end
        cands = Tuple{Float64,Dict{String,Float64}}[]
        if bestc < Inf
            maint_of!(DD, ab, mmaintc, mzlc)
            evalc!(DD, EE, Yb, ab, mmaintc, mzlc, mrc, mxw, msw, mxe, mse, mst, Inf)
            v1 = build_vals(DD, lr, mxw, msw, ab, mzlc)
            push!(cands, (obj_of(lr, v1), v1))
        end
        if rbc < Inf
            maint_of!(DD, rba, mmaintc, mzlc)
            v2 = build_vals(DD, lr, rbx, rbs, rba, mzlc)
            push!(cands, (obj_of(lr, v2), v2))
        end
        sort!(cands, by = first)
        for cand in cands
            if cand[1] < inobj - 1e-9 * max(1.0, abs(inobj))
                if check_feasible(lr, cand[2])
                    return Dict{String,Any}("method" => "agent_generated", "variables" => cand[2], "diagnostics" => Dict{String,Any}("iters" => riters, "ls_rounds" => nls, "sa_iters" => nsa, "obj" => cand[1], "input_obj" => inobj, "exact" => EE.on, "n_exact" => mst[1]))
                end
            end
        end
        outv = Dict{String,Float64}()
        for (kk, vv) in feasible_solution
            outv[String(kk)] = Float64(vv)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("iters" => riters, "ls_rounds" => nls, "sa_iters" => nsa, "kept_input" => true))
    end
end