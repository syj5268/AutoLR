function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    function core(lr, cfg)
        t0 = time()
        bud = 30.0
        try
            bud = Float64(get(cfg, "max_runtime_sec", 30.0))
        catch
            bud = 30.0
        end
        budget = max(bud, 0.5)
        orig = lr.original
        model = orig.model
        vnames = String[string(s0) for s0 in orig.variable_names]
        n = length(vnames)
        vidx = Dict{String,Int}()
        for i in 1:n
            vidx[vnames[i]] = i
        end
        vlo = zeros(n); vhi = ones(n)
        for v in all_variables(model)
            iv = get(vidx, name(v), 0)
            iv == 0 && continue
            lo = 0.0; hi = 1.0
            if is_fixed(v)
                lo = fix_value(v); hi = lo
            else
                if has_lower_bound(v); lo = max(lo, lower_bound(v)); end
                if has_upper_bound(v); hi = min(hi, upper_bound(v)); end
            end
            vlo[iv] = max(0.0, ceil(lo - 1e-9)); vhi[iv] = min(1.0, floor(hi + 1e-9))
        end
        ismax = occursin("MAX", uppercase(string(orig.objective_sense)))
        osg = ismax ? -1.0 : 1.0
        icost = zeros(n)
        objf = objective_function(model)
        if objf isa AffExpr
            for (v, c) in objf.terms
                iv = get(vidx, name(v), 0)
                iv > 0 && (icost[iv] += osg * c)
            end
        elseif objf isa VariableRef
            iobj = get(vidx, name(objf), 0)
            iobj > 0 && (icost[iobj] += osg)
        end
        rT = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rL = Float64[]; rH = Float64[]
        for (F, St) in list_of_constraint_types(model)
            F <: AffExpr || continue
            sn = string(St)
            isle = occursin("LessThan", sn); isge = occursin("GreaterThan", sn)
            iseq = occursin("EqualTo", sn); isiv = occursin("Interval", sn)
            (isle || isge || iseq || isiv) || continue
            for cref in all_constraints(model, F, St)
                co = constraint_object(cref)
                f = co.func; s = co.set
                dd = Dict{Int,Float64}()
                for (v, c) in f.terms
                    iv = get(vidx, name(v), 0)
                    iv == 0 && continue
                    dd[iv] = get(dd, iv, 0.0) + c
                end
                cst = f.constant
                lo = -Inf; hi = Inf
                if isle
                    hi = s.upper - cst
                elseif isge
                    lo = s.lower - cst
                elseif iseq
                    lo = s.value - cst; hi = lo
                else
                    lo = s.lower - cst; hi = s.upper - cst
                end
                ks = sort(collect(keys(dd)))
                push!(rT, ks); push!(rC, Float64[dd[q] for q in ks]); push!(rL, lo); push!(rH, hi)
            end
        end
        mo = length(rT)
        par = collect(1:n)
        function uf(a::Int)
            while par[a] != a
                par[a] = par[par[a]]
                a = par[a]
            end
            return a
        end
        islink = falses(mo)
        for r in 1:mo
            if length(rT[r]) == 2 && rL[r] == rH[r] && abs(rL[r]) < 1e-12
                c1 = rC[r][1]; c2 = rC[r][2]
                if abs(c1) > 1e-12 && abs(c1 + c2) < 1e-12
                    islink[r] = true
                    ra = uf(rT[r][1]); rb = uf(rT[r][2])
                    if ra != rb
                        par[max(ra, rb)] = min(ra, rb)
                    end
                end
            end
        end
        cid = zeros(Int, n)
        croot = Dict{Int,Int}()
        cnt = 0
        for i in 1:n
            rt = uf(i)
            kk = get(croot, rt, 0)
            if kk == 0
                cnt += 1; kk = cnt; croot[rt] = kk
            end
            cid[i] = kk
        end
        NC = cnt
        cmem = [Int[] for _ in 1:NC]
        for i in 1:n
            push!(cmem[cid[i]], i)
        end
        ccost = zeros(NC); clo = zeros(NC); chi = ones(NC)
        for i in 1:n
            kk = cid[i]
            ccost[kk] += icost[i]; clo[kk] = max(clo[kk], vlo[i]); chi[kk] = min(chi[kk], vhi[i])
        end
        cfix = Bool[clo[q] >= chi[q] - 1e-9 for q in 1:NC]
        rowk = Vector{Vector{Int}}(); rowa = Vector{Vector{Float64}}(); lo_ = Float64[]; hi_ = Float64[]
        for r in 1:mo
            islink[r] && continue
            dd = Dict{Int,Float64}()
            for j in eachindex(rT[r])
                kk = cid[rT[r][j]]
                dd[kk] = get(dd, kk, 0.0) + rC[r][j]
            end
            ks = sort([q for q in keys(dd) if abs(dd[q]) > 1e-12])
            isempty(ks) && continue
            push!(rowk, ks); push!(rowa, Float64[dd[q] for q in ks]); push!(lo_, rL[r]); push!(hi_, rH[r])
        end
        m = length(rowk)
        colr = [Int[] for _ in 1:NC]; cola = [Float64[] for _ in 1:NC]
        for r in 1:m
            for j in eachindex(rowk[r])
                push!(colr[rowk[r][j]], r); push!(cola[rowk[r][j]], rowa[r][j])
            end
        end
        isbal = falses(m)
        for r in 1:m
            if lo_[r] == hi_[r] && abs(lo_[r]) < 1e-12 && length(rowk[r]) >= 2
                isbal[r] = all(z -> abs(abs(z) - 1.0) < 1e-12, rowa[r]) && any(z -> z > 0, rowa[r]) && any(z -> z < 0, rowa[r])
            end
        end
        cbal = zeros(Int, NC); cbs = zeros(NC); nbal_c = zeros(Int, NC)
        for kk in 1:NC
            for j in eachindex(colr[kk])
                rr = colr[kk][j]
                if isbal[rr]
                    nbal_c[kk] += 1
                    if cbal[kk] == 0
                        cbal[kk] = rr; cbs[kk] = sign(cola[kk][j])
                    end
                end
            end
        end
        maxc = 0.0
        for q in 1:NC
            maxc = max(maxc, abs(ccost[q]))
        end
        epsc = 1e-4 / (maxc + 1.0)
        dlt = zeros(m); mark = zeros(Int, m); stamp = [0]; tl = Int[]
        viol(r, a) = (a < lo_[r] - 1e-9 ? lo_[r] - a : 0.0) + (a > hi_[r] + 1e-9 ? a - hi_[r] : 0.0)
        function comp_act!(act, x)
            for r in 1:m
                s = 0.0; ks = rowk[r]; as = rowa[r]
                for j in eachindex(ks)
                    if x[ks[j]] == 1
                        s += as[j]
                    end
                end
                act[r] = s
            end
            return act
        end
        function nviol(act)
            c = 0
            for r in 1:m
                viol(r, act[r]) > 0 && (c += 1)
            end
            return c
        end
        function prep!(x, mv)
            stamp[1] += 1; st = stamp[1]; empty!(tl)
            for k in mv
                d = x[k] == 1 ? -1.0 : 1.0
                cr = colr[k]; ca = cola[k]
                for j in eachindex(cr)
                    r = cr[j]
                    if mark[r] != st
                        mark[r] = st; dlt[r] = 0.0; push!(tl, r)
                    end
                    dlt[r] += d * ca[j]
                end
            end
            return nothing
        end
        function apply!(x, act, mv)
            prep!(x, mv)
            for r in tl
                act[r] += dlt[r]
            end
            for k in mv
                x[k] = 1 - x[k]
            end
            return nothing
        end
        function mv_cost(x, mv, cv)
            s = 0.0
            for k in mv
                s += x[k] == 1 ? -cv[k] : cv[k]
            end
            return s
        end
        function nowor(act)
            for r in tl
                if viol(r, act[r] + dlt[r]) > viol(r, act[r]) + 1e-12
                    return false
                end
            end
            return true
        end
        function feas_after(act)
            for r in tl
                viol(r, act[r] + dlt[r]) > 0 && return false
            end
            return true
        end
        function gen_moves(x, k)
            mvs = Vector{Vector{Int}}()
            cfix[k] && return mvs
            push!(mvs, [k])
            rb = cbal[k]
            if rb > 0
                sk = cbs[k]; ks = rowk[rb]; as = rowa[rb]
                for j in eachindex(ks)
                    p = ks[j]
                    (p == k || cfix[p]) && continue
                    sp = sign(as[j])
                    if (x[p] == x[k] && sp != sk) || (x[p] != x[k] && sp == sk)
                        push!(mvs, [k, p])
                    end
                end
            end
            return mvs
        end
        function lagrange(tlim)
            utype = zeros(Int, m); bb = zeros(m)
            for r in 1:m
                isbal[r] && continue
                if lo_[r] == hi_[r]
                    utype[r] = 3; bb[r] = lo_[r]
                elseif isfinite(hi_[r]) && !isfinite(lo_[r])
                    utype[r] = 1; bb[r] = hi_[r]
                elseif isfinite(lo_[r]) && !isfinite(hi_[r])
                    utype[r] = 2; bb[r] = lo_[r]
                end
            end
            u = zeros(m); ubest = zeros(m); Lbest = -Inf
            rc = zeros(NC); xs = zeros(Int, NC); g = zeros(m)
            simple = Bool[cbal[k] > 0 && nbal_c[k] == 1 && !cfix[k] for k in 1:NC]
            bpos = Dict{Int,Vector{Int}}(); bneg = Dict{Int,Vector{Int}}()
            for k in 1:NC
                simple[k] || continue
                if cbs[k] > 0
                    push!(get!(bpos, cbal[k], Int[]), k)
                else
                    push!(get!(bneg, cbal[k], Int[]), k)
                end
            end
            brs = sort(unique(vcat(collect(keys(bpos)), collect(keys(bneg)))))
            th = 2.0; noimp = 0
            emp = Int[]
            function setrc!(uu)
                for k in 1:NC
                    s = ccost[k]; cr = colr[k]; ca = cola[k]
                    for j in eachindex(cr)
                        s += uu[cr[j]] * ca[j]
                    end
                    rc[k] = s
                end
            end
            for it in 1:400
                time() > tlim && break
                setrc!(u)
                for k in 1:NC
                    if cfix[k]
                        xs[k] = clo[k] > 0.5 ? 1 : 0
                    elseif simple[k]
                        xs[k] = 0
                    else
                        xs[k] = rc[k] < 0 ? 1 : 0
                    end
                end
                for r in brs
                    P = get(bpos, r, emp); N = get(bneg, r, emp)
                    sort!(P, by = k -> (rc[k], k)); sort!(N, by = k -> (rc[k], k))
                    for i in 1:min(length(P), length(N))
                        if rc[P[i]] + rc[N[i]] < 0
                            xs[P[i]] = 1; xs[N[i]] = 1
                        else
                            break
                        end
                    end
                end
                L = 0.0
                for k in 1:NC
                    xs[k] == 1 && (L += rc[k])
                end
                for r in 1:m
                    utype[r] > 0 && (L -= u[r] * bb[r])
                end
                if L > Lbest + 1e-9
                    Lbest = L; copyto!(ubest, u); noimp = 0
                else
                    noimp += 1
                    if noimp >= 20
                        th *= 0.5; noimp = 0
                    end
                end
                th < 1e-4 && break
                fill!(g, 0.0)
                for k in 1:NC
                    xs[k] == 1 || continue
                    cr = colr[k]; ca = cola[k]
                    for j in eachindex(cr)
                        g[cr[j]] += ca[j]
                    end
                end
                nn = 0.0
                for r in 1:m
                    if utype[r] == 0
                        g[r] = 0.0
                        continue
                    end
                    g[r] -= bb[r]
                    if utype[r] == 1 && u[r] <= 0.0 && g[r] < 0.0
                        g[r] = 0.0
                    end
                    if utype[r] == 2 && u[r] >= 0.0 && g[r] > 0.0
                        g[r] = 0.0
                    end
                    nn += g[r]^2
                end
                nn < 1e-12 && break
                stp = th * max(1.0, 0.05 * abs(L)) / nn
                for r in 1:m
                    utype[r] == 0 && continue
                    u[r] += stp * g[r]
                    if utype[r] == 1
                        u[r] = max(u[r], 0.0)
                    elseif utype[r] == 2
                        u[r] = min(u[r], 0.0)
                    end
                end
            end
            setrc!(Lbest > -Inf ? ubest : u)
            return copy(rc)
        end
        function greedy!(x, act, prio)
            ord = sort(collect(1:NC), by = k -> (prio[k], k))
            cands = Int[]
            for k in ord
                prio[k] >= 0 && break
                (x[k] == 1 || cfix[k]) && continue
                rb = cbal[k]
                if rb == 0
                    mv = [k]
                    prep!(x, mv)
                    nowor(act) && apply!(x, act, mv)
                else
                    sk = cbs[k]; empty!(cands)
                    ks = rowk[rb]; as = rowa[rb]
                    for j in eachindex(ks)
                        p = ks[j]
                        if p != k && !cfix[p] && x[p] == 0 && sign(as[j]) != sk
                            push!(cands, p)
                        end
                    end
                    sort!(cands, by = p -> (prio[p], p))
                    for p in cands
                        prio[k] + prio[p] >= 0 && break
                        mv = [k, p]
                        prep!(x, mv)
                        if nowor(act)
                            apply!(x, act, mv)
                            break
                        end
                    end
                end
            end
        end
        function fillrows!(x, act, fc, tlim)
            for r in 1:m
                guard = 0
                while viol(r, act[r]) > 0 && guard < 30
                    guard += 1
                    time() > tlim && return
                    v0 = viol(r, act[r])
                    bmv = Int[]; bsc = Inf
                    ks = rowk[r]; as = rowa[r]
                    for j in eachindex(ks)
                        k = ks[j]
                        cfix[k] && continue
                        dd = x[k] == 1 ? -as[j] : as[j]
                        helps = (act[r] < lo_[r] - 1e-9 && dd > 0) || (act[r] > hi_[r] + 1e-9 && dd < 0)
                        helps || continue
                        for mv in gen_moves(x, k)
                            prep!(x, mv)
                            v1 = viol(r, act[r] + dlt[r])
                            v1 < v0 - 1e-12 || continue
                            ok = true
                            for q in tl
                                q == r && continue
                                if viol(q, act[q] + dlt[q]) > viol(q, act[q]) + 1e-12
                                    ok = false
                                    break
                                end
                            end
                            ok || continue
                            sc = mv_cost(x, mv, fc)
                            if sc < bsc
                                bsc = sc; bmv = mv
                            end
                        end
                    end
                    isempty(bmv) && break
                    apply!(x, act, bmv)
                end
            end
        end
        function repair!(x, act, fc, tlim, maxit)
            m == 0 && return true
            w = ones(m)
            cur = 1
            it = 0
            while it < maxit
                it += 1
                if (it & 15) == 0 && time() > tlim
                    break
                end
                r = 0
                for t in 0:m-1
                    q = (cur + t - 1) % m + 1
                    if viol(q, act[q]) > 0
                        r = q
                        break
                    end
                end
                r == 0 && return true
                cur = r % m + 1
                bmv = Int[]; bsc = Inf
                ks = rowk[r]; as = rowa[r]
                for j in eachindex(ks)
                    k = ks[j]
                    cfix[k] && continue
                    dd = x[k] == 1 ? -as[j] : as[j]
                    helps = (act[r] < lo_[r] - 1e-9 && dd > 0) || (act[r] > hi_[r] + 1e-9 && dd < 0)
                    helps || continue
                    for mv in gen_moves(x, k)
                        prep!(x, mv)
                        sc = 0.0
                        for q in tl
                            sc += w[q] * (viol(q, act[q] + dlt[q]) - viol(q, act[q]))
                        end
                        sc += epsc * mv_cost(x, mv, fc)
                        if sc < bsc
                            bsc = sc; bmv = mv
                        end
                    end
                end
                if !isempty(bmv) && bsc < -1e-12
                    apply!(x, act, bmv)
                else
                    for q in 1:m
                        viol(q, act[q]) > 0 && (w[q] += 1.0)
                    end
                end
            end
            return nviol(act) == 0
        end
        function descent!(x, act, cv, tlim)
            for pass in 1:30
                imp = false
                for k in 1:NC
                    if (k & 63) == 0 && time() > tlim
                        return
                    end
                    for mv in gen_moves(x, k)
                        mv_cost(x, mv, cv) < -1e-9 || continue
                        prep!(x, mv)
                        if feas_after(act)
                            apply!(x, act, mv)
                            imp = true
                            break
                        end
                    end
                end
                imp || break
            end
        end
        function objc(x)
            s = 0.0
            for k in 1:NC
                x[k] == 1 && (s += ccost[k])
            end
            return s
        end
        function base_x()
            x = zeros(Int, NC)
            for k in 1:NC
                if cfix[k]
                    x[k] = clo[k] > 0.5 ? 1 : 0
                end
            end
            return x
        end
        function to_vars(x)
            d = Dict{String,Float64}()
            for i in 1:n
                d[vnames[i]] = Float64(x[cid[i]])
            end
            return d
        end
        function full_check(vals)
            xv = zeros(n)
            mx = 0.0
            for i in 1:n
                xv[i] = Float64(get(vals, vnames[i], 0.0))
                mx = max(mx, vlo[i] - xv[i], xv[i] - vhi[i])
            end
            for r in 1:mo
                s = 0.0
                ci = rC[r]; ti = rT[r]
                for j in eachindex(ti)
                    s += ci[j] * xv[ti[j]]
                end
                mx = max(mx, rL[r] - s, s - rH[r])
            end
            return mx
        end
        RC = lagrange(t0 + 0.12 * budget)
        X = base_x(); ACT = zeros(m); comp_act!(ACT, X)
        greedy!(X, ACT, RC)
        fillrows!(X, ACT, ccost, t0 + 0.3 * budget)
        OK = repair!(X, ACT, ccost, t0 + 0.55 * budget, typemax(Int))
        if !OK
            X2 = base_x(); ACT2 = zeros(m); comp_act!(ACT2, X2)
            fillrows!(X2, ACT2, ccost, t0 + 0.6 * budget)
            OK2 = repair!(X2, ACT2, ccost, t0 + 0.8 * budget, typemax(Int))
            if OK2 || nviol(ACT2) < nviol(ACT)
                copyto!(X, X2); copyto!(ACT, ACT2); OK = OK2
            end
        end
        if OK
            descent!(X, ACT, ccost, t0 + 0.65 * budget)
            comp_act!(ACT, X)
        end
        VR = to_vars(X)
        MV = full_check(VR)
        return Dict{String,Any}("method" => "agent_generated", "variables" => VR, "diagnostics" => Dict{String,Any}("feasible" => MV <= 1e-6, "objective" => osg * objc(X), "clusters" => NC, "rows" => m))
    end
    return core(lr, primal_cfg)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    function core(lr, cfg, init)
        t0 = time()
        bud = 30.0
        try
            bud = Float64(get(cfg, "max_runtime_sec", 30.0))
        catch
            bud = 30.0
        end
        budget = max(bud, 0.5)
        orig = lr.original
        model = orig.model
        vnames = String[string(s0) for s0 in orig.variable_names]
        n = length(vnames)
        vidx = Dict{String,Int}()
        for i in 1:n
            vidx[vnames[i]] = i
        end
        vlo = zeros(n); vhi = ones(n)
        for v in all_variables(model)
            iv = get(vidx, name(v), 0)
            iv == 0 && continue
            lo = 0.0; hi = 1.0
            if is_fixed(v)
                lo = fix_value(v); hi = lo
            else
                if has_lower_bound(v); lo = max(lo, lower_bound(v)); end
                if has_upper_bound(v); hi = min(hi, upper_bound(v)); end
            end
            vlo[iv] = max(0.0, ceil(lo - 1e-9)); vhi[iv] = min(1.0, floor(hi + 1e-9))
        end
        ismax = occursin("MAX", uppercase(string(orig.objective_sense)))
        osg = ismax ? -1.0 : 1.0
        icost = zeros(n)
        objf = objective_function(model)
        if objf isa AffExpr
            for (v, c) in objf.terms
                iv = get(vidx, name(v), 0)
                iv > 0 && (icost[iv] += osg * c)
            end
        elseif objf isa VariableRef
            iobj = get(vidx, name(objf), 0)
            iobj > 0 && (icost[iobj] += osg)
        end
        rT = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rL = Float64[]; rH = Float64[]
        for (F, St) in list_of_constraint_types(model)
            F <: AffExpr || continue
            sn = string(St)
            isle = occursin("LessThan", sn); isge = occursin("GreaterThan", sn)
            iseq = occursin("EqualTo", sn); isiv = occursin("Interval", sn)
            (isle || isge || iseq || isiv) || continue
            for cref in all_constraints(model, F, St)
                co = constraint_object(cref)
                f = co.func; s = co.set
                dd = Dict{Int,Float64}()
                for (v, c) in f.terms
                    iv = get(vidx, name(v), 0)
                    iv == 0 && continue
                    dd[iv] = get(dd, iv, 0.0) + c
                end
                cst = f.constant
                lo = -Inf; hi = Inf
                if isle
                    hi = s.upper - cst
                elseif isge
                    lo = s.lower - cst
                elseif iseq
                    lo = s.value - cst; hi = lo
                else
                    lo = s.lower - cst; hi = s.upper - cst
                end
                ks = sort(collect(keys(dd)))
                push!(rT, ks); push!(rC, Float64[dd[q] for q in ks]); push!(rL, lo); push!(rH, hi)
            end
        end
        mo = length(rT)
        par = collect(1:n)
        function uf(a::Int)
            while par[a] != a
                par[a] = par[par[a]]
                a = par[a]
            end
            return a
        end
        islink = falses(mo)
        for r in 1:mo
            if length(rT[r]) == 2 && rL[r] == rH[r] && abs(rL[r]) < 1e-12
                c1 = rC[r][1]; c2 = rC[r][2]
                if abs(c1) > 1e-12 && abs(c1 + c2) < 1e-12
                    islink[r] = true
                    ra = uf(rT[r][1]); rb = uf(rT[r][2])
                    if ra != rb
                        par[max(ra, rb)] = min(ra, rb)
                    end
                end
            end
        end
        cid = zeros(Int, n)
        croot = Dict{Int,Int}()
        cnt = 0
        for i in 1:n
            rt = uf(i)
            kk = get(croot, rt, 0)
            if kk == 0
                cnt += 1; kk = cnt; croot[rt] = kk
            end
            cid[i] = kk
        end
        NC = cnt
        cmem = [Int[] for _ in 1:NC]
        for i in 1:n
            push!(cmem[cid[i]], i)
        end
        ccost = zeros(NC); clo = zeros(NC); chi = ones(NC)
        for i in 1:n
            kk = cid[i]
            ccost[kk] += icost[i]; clo[kk] = max(clo[kk], vlo[i]); chi[kk] = min(chi[kk], vhi[i])
        end
        cfix = Bool[clo[q] >= chi[q] - 1e-9 for q in 1:NC]
        rowk = Vector{Vector{Int}}(); rowa = Vector{Vector{Float64}}(); lo_ = Float64[]; hi_ = Float64[]
        for r in 1:mo
            islink[r] && continue
            dd = Dict{Int,Float64}()
            for j in eachindex(rT[r])
                kk = cid[rT[r][j]]
                dd[kk] = get(dd, kk, 0.0) + rC[r][j]
            end
            ks = sort([q for q in keys(dd) if abs(dd[q]) > 1e-12])
            isempty(ks) && continue
            push!(rowk, ks); push!(rowa, Float64[dd[q] for q in ks]); push!(lo_, rL[r]); push!(hi_, rH[r])
        end
        m = length(rowk)
        colr = [Int[] for _ in 1:NC]; cola = [Float64[] for _ in 1:NC]
        for r in 1:m
            for j in eachindex(rowk[r])
                push!(colr[rowk[r][j]], r); push!(cola[rowk[r][j]], rowa[r][j])
            end
        end
        isbal = falses(m)
        for r in 1:m
            if lo_[r] == hi_[r] && abs(lo_[r]) < 1e-12 && length(rowk[r]) >= 2
                isbal[r] = all(z -> abs(abs(z) - 1.0) < 1e-12, rowa[r]) && any(z -> z > 0, rowa[r]) && any(z -> z < 0, rowa[r])
            end
        end
        cbal = zeros(Int, NC); cbs = zeros(NC); nbal_c = zeros(Int, NC)
        for kk in 1:NC
            for j in eachindex(colr[kk])
                rr = colr[kk][j]
                if isbal[rr]
                    nbal_c[kk] += 1
                    if cbal[kk] == 0
                        cbal[kk] = rr; cbs[kk] = sign(cola[kk][j])
                    end
                end
            end
        end
        maxc = 0.0
        for q in 1:NC
            maxc = max(maxc, abs(ccost[q]))
        end
        epsc = 1e-4 / (maxc + 1.0)
        dlt = zeros(m); mark = zeros(Int, m); stamp = [0]; tl = Int[]
        viol(r, a) = (a < lo_[r] - 1e-9 ? lo_[r] - a : 0.0) + (a > hi_[r] + 1e-9 ? a - hi_[r] : 0.0)
        function comp_act!(act, x)
            for r in 1:m
                s = 0.0; ks = rowk[r]; as = rowa[r]
                for j in eachindex(ks)
                    if x[ks[j]] == 1
                        s += as[j]
                    end
                end
                act[r] = s
            end
            return act
        end
        function nviol(act)
            c = 0
            for r in 1:m
                viol(r, act[r]) > 0 && (c += 1)
            end
            return c
        end
        function prep!(x, mv)
            stamp[1] += 1; st = stamp[1]; empty!(tl)
            for k in mv
                d = x[k] == 1 ? -1.0 : 1.0
                cr = colr[k]; ca = cola[k]
                for j in eachindex(cr)
                    r = cr[j]
                    if mark[r] != st
                        mark[r] = st; dlt[r] = 0.0; push!(tl, r)
                    end
                    dlt[r] += d * ca[j]
                end
            end
            return nothing
        end
        function apply!(x, act, mv)
            prep!(x, mv)
            for r in tl
                act[r] += dlt[r]
            end
            for k in mv
                x[k] = 1 - x[k]
            end
            return nothing
        end
        function mv_cost(x, mv, cv)
            s = 0.0
            for k in mv
                s += x[k] == 1 ? -cv[k] : cv[k]
            end
            return s
        end
        function nowor(act)
            for r in tl
                if viol(r, act[r] + dlt[r]) > viol(r, act[r]) + 1e-12
                    return false
                end
            end
            return true
        end
        function feas_after(act)
            for r in tl
                viol(r, act[r] + dlt[r]) > 0 && return false
            end
            return true
        end
        function gen_moves(x, k)
            mvs = Vector{Vector{Int}}()
            cfix[k] && return mvs
            push!(mvs, [k])
            rb = cbal[k]
            if rb > 0
                sk = cbs[k]; ks = rowk[rb]; as = rowa[rb]
                for j in eachindex(ks)
                    p = ks[j]
                    (p == k || cfix[p]) && continue
                    sp = sign(as[j])
                    if (x[p] == x[k] && sp != sk) || (x[p] != x[k] && sp == sk)
                        push!(mvs, [k, p])
                    end
                end
            end
            return mvs
        end
        function lagrange(tlim)
            utype = zeros(Int, m); bb = zeros(m)
            for r in 1:m
                isbal[r] && continue
                if lo_[r] == hi_[r]
                    utype[r] = 3; bb[r] = lo_[r]
                elseif isfinite(hi_[r]) && !isfinite(lo_[r])
                    utype[r] = 1; bb[r] = hi_[r]
                elseif isfinite(lo_[r]) && !isfinite(hi_[r])
                    utype[r] = 2; bb[r] = lo_[r]
                end
            end
            u = zeros(m); ubest = zeros(m); Lbest = -Inf
            rc = zeros(NC); xs = zeros(Int, NC); g = zeros(m)
            simple = Bool[cbal[k] > 0 && nbal_c[k] == 1 && !cfix[k] for k in 1:NC]
            bpos = Dict{Int,Vector{Int}}(); bneg = Dict{Int,Vector{Int}}()
            for k in 1:NC
                simple[k] || continue
                if cbs[k] > 0
                    push!(get!(bpos, cbal[k], Int[]), k)
                else
                    push!(get!(bneg, cbal[k], Int[]), k)
                end
            end
            brs = sort(unique(vcat(collect(keys(bpos)), collect(keys(bneg)))))
            th = 2.0; noimp = 0
            emp = Int[]
            function setrc!(uu)
                for k in 1:NC
                    s = ccost[k]; cr = colr[k]; ca = cola[k]
                    for j in eachindex(cr)
                        s += uu[cr[j]] * ca[j]
                    end
                    rc[k] = s
                end
            end
            for it in 1:400
                time() > tlim && break
                setrc!(u)
                for k in 1:NC
                    if cfix[k]
                        xs[k] = clo[k] > 0.5 ? 1 : 0
                    elseif simple[k]
                        xs[k] = 0
                    else
                        xs[k] = rc[k] < 0 ? 1 : 0
                    end
                end
                for r in brs
                    P = get(bpos, r, emp); N = get(bneg, r, emp)
                    sort!(P, by = k -> (rc[k], k)); sort!(N, by = k -> (rc[k], k))
                    for i in 1:min(length(P), length(N))
                        if rc[P[i]] + rc[N[i]] < 0
                            xs[P[i]] = 1; xs[N[i]] = 1
                        else
                            break
                        end
                    end
                end
                L = 0.0
                for k in 1:NC
                    xs[k] == 1 && (L += rc[k])
                end
                for r in 1:m
                    utype[r] > 0 && (L -= u[r] * bb[r])
                end
                if L > Lbest + 1e-9
                    Lbest = L; copyto!(ubest, u); noimp = 0
                else
                    noimp += 1
                    if noimp >= 20
                        th *= 0.5; noimp = 0
                    end
                end
                th < 1e-4 && break
                fill!(g, 0.0)
                for k in 1:NC
                    xs[k] == 1 || continue
                    cr = colr[k]; ca = cola[k]
                    for j in eachindex(cr)
                        g[cr[j]] += ca[j]
                    end
                end
                nn = 0.0
                for r in 1:m
                    if utype[r] == 0
                        g[r] = 0.0
                        continue
                    end
                    g[r] -= bb[r]
                    if utype[r] == 1 && u[r] <= 0.0 && g[r] < 0.0
                        g[r] = 0.0
                    end
                    if utype[r] == 2 && u[r] >= 0.0 && g[r] > 0.0
                        g[r] = 0.0
                    end
                    nn += g[r]^2
                end
                nn < 1e-12 && break
                stp = th * max(1.0, 0.05 * abs(L)) / nn
                for r in 1:m
                    utype[r] == 0 && continue
                    u[r] += stp * g[r]
                    if utype[r] == 1
                        u[r] = max(u[r], 0.0)
                    elseif utype[r] == 2
                        u[r] = min(u[r], 0.0)
                    end
                end
            end
            setrc!(Lbest > -Inf ? ubest : u)
            return copy(rc)
        end
        function greedy!(x, act, prio)
            ord = sort(collect(1:NC), by = k -> (prio[k], k))
            cands = Int[]
            for k in ord
                prio[k] >= 0 && break
                (x[k] == 1 || cfix[k]) && continue
                rb = cbal[k]
                if rb == 0
                    mv = [k]
                    prep!(x, mv)
                    nowor(act) && apply!(x, act, mv)
                else
                    sk = cbs[k]; empty!(cands)
                    ks = rowk[rb]; as = rowa[rb]
                    for j in eachindex(ks)
                        p = ks[j]
                        if p != k && !cfix[p] && x[p] == 0 && sign(as[j]) != sk
                            push!(cands, p)
                        end
                    end
                    sort!(cands, by = p -> (prio[p], p))
                    for p in cands
                        prio[k] + prio[p] >= 0 && break
                        mv = [k, p]
                        prep!(x, mv)
                        if nowor(act)
                            apply!(x, act, mv)
                            break
                        end
                    end
                end
            end
        end
        function fillrows!(x, act, fc, tlim)
            for r in 1:m
                guard = 0
                while viol(r, act[r]) > 0 && guard < 30
                    guard += 1
                    time() > tlim && return
                    v0 = viol(r, act[r])
                    bmv = Int[]; bsc = Inf
                    ks = rowk[r]; as = rowa[r]
                    for j in eachindex(ks)
                        k = ks[j]
                        cfix[k] && continue
                        dd = x[k] == 1 ? -as[j] : as[j]
                        helps = (act[r] < lo_[r] - 1e-9 && dd > 0) || (act[r] > hi_[r] + 1e-9 && dd < 0)
                        helps || continue
                        for mv in gen_moves(x, k)
                            prep!(x, mv)
                            v1 = viol(r, act[r] + dlt[r])
                            v1 < v0 - 1e-12 || continue
                            ok = true
                            for q in tl
                                q == r && continue
                                if viol(q, act[q] + dlt[q]) > viol(q, act[q]) + 1e-12
                                    ok = false
                                    break
                                end
                            end
                            ok || continue
                            sc = mv_cost(x, mv, fc)
                            if sc < bsc
                                bsc = sc; bmv = mv
                            end
                        end
                    end
                    isempty(bmv) && break
                    apply!(x, act, bmv)
                end
            end
        end
        function repair!(x, act, fc, tlim, maxit)
            m == 0 && return true
            w = ones(m)
            cur = 1
            it = 0
            while it < maxit
                it += 1
                if (it & 15) == 0 && time() > tlim
                    break
                end
                r = 0
                for t in 0:m-1
                    q = (cur + t - 1) % m + 1
                    if viol(q, act[q]) > 0
                        r = q
                        break
                    end
                end
                r == 0 && return true
                cur = r % m + 1
                bmv = Int[]; bsc = Inf
                ks = rowk[r]; as = rowa[r]
                for j in eachindex(ks)
                    k = ks[j]
                    cfix[k] && continue
                    dd = x[k] == 1 ? -as[j] : as[j]
                    helps = (act[r] < lo_[r] - 1e-9 && dd > 0) || (act[r] > hi_[r] + 1e-9 && dd < 0)
                    helps || continue
                    for mv in gen_moves(x, k)
                        prep!(x, mv)
                        sc = 0.0
                        for q in tl
                            sc += w[q] * (viol(q, act[q] + dlt[q]) - viol(q, act[q]))
                        end
                        sc += epsc * mv_cost(x, mv, fc)
                        if sc < bsc
                            bsc = sc; bmv = mv
                        end
                    end
                end
                if !isempty(bmv) && bsc < -1e-12
                    apply!(x, act, bmv)
                else
                    for q in 1:m
                        viol(q, act[q]) > 0 && (w[q] += 1.0)
                    end
                end
            end
            return nviol(act) == 0
        end
        function descent!(x, act, cv, tlim)
            for pass in 1:30
                imp = false
                for k in 1:NC
                    if (k & 63) == 0 && time() > tlim
                        return
                    end
                    for mv in gen_moves(x, k)
                        mv_cost(x, mv, cv) < -1e-9 || continue
                        prep!(x, mv)
                        if feas_after(act)
                            apply!(x, act, mv)
                            imp = true
                            break
                        end
                    end
                end
                imp || break
            end
        end
        function objc(x)
            s = 0.0
            for k in 1:NC
                x[k] == 1 && (s += ccost[k])
            end
            return s
        end
        function base_x()
            x = zeros(Int, NC)
            for k in 1:NC
                if cfix[k]
                    x[k] = clo[k] > 0.5 ? 1 : 0
                end
            end
            return x
        end
        function to_vars(x)
            d = Dict{String,Float64}()
            for i in 1:n
                d[vnames[i]] = Float64(x[cid[i]])
            end
            return d
        end
        function full_check(vals)
            xv = zeros(n)
            mx = 0.0
            for i in 1:n
                xv[i] = Float64(get(vals, vnames[i], 0.0))
                mx = max(mx, vlo[i] - xv[i], xv[i] - vhi[i])
            end
            for r in 1:mo
                s = 0.0
                ci = rC[r]; ti = rT[r]
                for j in eachindex(ti)
                    s += ci[j] * xv[ti[j]]
                end
                mx = max(mx, rL[r] - s, s - rH[r])
            end
            return mx
        end
        hh(k, t) = (((k * 7919 + t * 104729) % 1009) / 1009.0) - 0.5
        bnode = zeros(Int, m); NB = 0
        for r in 1:m
            if isbal[r]
                NB += 1; bnode[r] = NB
            end
        end
        VN = NB + 1
        etail = zeros(Int, NC); ehead = zeros(Int, NC); isedge = falses(NC)
        for k in 1:NC
            cfix[k] && continue
            pr = Int[]; pc = Float64[]
            cr = colr[k]; ca = cola[k]
            for j in eachindex(cr)
                if isbal[cr[j]]
                    push!(pr, cr[j]); push!(pc, ca[j])
                end
            end
            if length(pr) == 1
                if pc[1] > 0
                    ehead[k] = bnode[pr[1]]; etail[k] = VN
                else
                    etail[k] = bnode[pr[1]]; ehead[k] = VN
                end
                isedge[k] = true
            elseif length(pr) == 2 && pc[1] * pc[2] < 0 && pr[1] != pr[2]
                if pc[1] > 0
                    ehead[k] = bnode[pr[1]]; etail[k] = bnode[pr[2]]
                else
                    ehead[k] = bnode[pr[2]]; etail[k] = bnode[pr[1]]
                end
                isedge[k] = true
            end
        end
        HMAX = 12
        DS = fill(Inf, VN, HMAX + 1); PR = zeros(Int, VN, HMAX + 1)
        afrom = Int[]; ato = Int[]; aw = Float64[]; acl = Int[]; aidx = zeros(Int, NC)
        ban = zeros(Int, NC); bst = [0]; ust = zeros(Int, NC); ustc = [0]
        function locok(x, act, k)
            d = x[k] == 1 ? -1.0 : 1.0
            cr = colr[k]; ca = cola[k]
            for j in eachindex(cr)
                r = cr[j]
                (isbal[r] || length(rowk[r]) > 60) && continue
                viol(r, act[r] + d * ca[j]) > 0 && return false
            end
            return true
        end
        function build_arcs!(x, act)
            empty!(afrom); empty!(ato); empty!(aw); empty!(acl); fill!(aidx, 0)
            for k in 1:NC
                isedge[k] || continue
                locok(x, act, k) || continue
                if x[k] == 0
                    push!(afrom, etail[k]); push!(ato, ehead[k]); push!(aw, ccost[k])
                else
                    push!(afrom, ehead[k]); push!(ato, etail[k]); push!(aw, -ccost[k])
                end
                push!(acl, k); aidx[k] = length(acl)
            end
        end
        function find_cycle(sa, H)
            a = afrom[sa]; b = ato[sa]; ws = aw[sa]; ks = acl[sa]
            fill!(DS, Inf)
            DS[b, 1] = 0.0
            cl = Tuple{Float64,Int}[]
            na = length(afrom)
            for h in 1:H
                anyf = false
                for e in 1:na
                    e == sa && continue
                    ban[acl[e]] == bst[1] && continue
                    du = DS[afrom[e], h]
                    du == Inf && continue
                    nd = du + aw[e]
                    tq = ato[e]
                    if nd < DS[tq, h + 1]
                        DS[tq, h + 1] = nd; PR[tq, h + 1] = e; anyf = true
                    end
                end
                anyf || break
                tot = DS[a, h + 1] + ws
                tot < -1e-9 && push!(cl, (tot, h))
            end
            sort!(cl)
            res = Vector{Vector{Int}}()
            for (tv, h2) in cl
                length(res) >= 3 && break
                ustc[1] += 1; us = ustc[1]
                ust[ks] = us
                mv = [ks]; node = a; okc = true
                for lv in h2:-1:1
                    e = PR[node, lv + 1]
                    if e == 0
                        okc = false; break
                    end
                    q = acl[e]
                    if ust[q] == us
                        okc = false; break
                    end
                    ust[q] = us; push!(mv, q); node = afrom[e]
                end
                (okc && node == b) && push!(res, mv)
            end
            return res
        end
        function cyc_improve!(x, act, tlim, H0)
            NB == 0 && return 0
            H = min(H0, HMAX)
            nimp = 0
            for pass in 1:50
                build_arcs!(x, act)
                isempty(acl) && return nimp
                seeds = Int[]
                for e in eachindex(acl)
                    aw[e] < -1e-9 && push!(seeds, acl[e])
                end
                sort!(seeds, by = k -> (x[k] == 1 ? -ccost[k] : ccost[k], k))
                impp = false
                for k in seeds
                    time() > tlim && return nimp
                    sa = aidx[k]
                    sa == 0 && continue
                    aw[sa] < -1e-9 || continue
                    bst[1] += 1
                    done = false
                    for tr in 1:3
                        cands = find_cycle(sa, H)
                        isempty(cands) && break
                        frow = 0; fmv = Int[]
                        for mv in cands
                            mv_cost(x, mv, ccost) < -1e-9 || continue
                            prep!(x, mv)
                            if feas_after(act)
                                apply!(x, act, mv); nimp += 1; done = true
                                break
                            elseif frow == 0
                                for r in tl
                                    if viol(r, act[r] + dlt[r]) > 0
                                        frow = r
                                        break
                                    end
                                end
                                fmv = mv
                            end
                        end
                        done && break
                        frow == 0 && break
                        nbn = 0
                        for q in fmv
                            q == k && continue
                            if frow in colr[q]
                                ban[q] = bst[1]; nbn += 1
                            end
                        end
                        nbn == 0 && break
                    end
                    if done
                        impp = true
                        build_arcs!(x, act)
                    end
                end
                impp || break
            end
            return nimp
        end
        INV = Dict{String,Float64}()
        for (kk, vv) in init
            INV[string(kk)] = Float64(vv)
        end
        nores = Dict{String,Any}("method" => "agent_generated", "variables" => INV, "diagnostics" => Dict{String,Any}("improved" => false))
        X = base_x()
        for K in 1:NC
            cfix[K] && continue
            X[K] = get(INV, vnames[cmem[K][1]], 0.0) > 0.5 ? 1 : 0
        end
        ACT = zeros(m); comp_act!(ACT, X)
        nviol(ACT) == 0 || return nores
        deadline = t0 + 0.92 * budget - 0.1
        OBJ0 = objc(X)
        descent!(X, ACT, ccost, deadline)
        comp_act!(ACT, X)
        nviol(ACT) == 0 || return nores
        XS = copy(X)
        NCYC = cyc_improve!(X, ACT, min(deadline, t0 + 0.35 * budget), 10)
        descent!(X, ACT, ccost, deadline)
        comp_act!(ACT, X)
        if nviol(ACT) != 0
            copyto!(X, XS); comp_act!(ACT, X)
        end
        RC = lagrange(min(deadline, time() + 0.08 * budget))
        BX = copy(X); BACT = copy(ACT); BOBJ = objc(X)
        CX = copy(X); CACT = copy(ACT); COBJ = BOBJ
        COVL = Int[]; BALL = Int[]; CONL = Int[]
        for R in 1:m
            if isbal[R]
                push!(BALL, R)
            elseif isfinite(lo_[R]) && !isfinite(hi_[R])
                push!(COVL, R)
            elseif !isfinite(lo_[R]) && isfinite(hi_[R]) && length(rowk[R]) <= 50
                push!(CONL, R)
            end
        end
        LISTS = [COVL, BALL, CONL]
        CURS = [0, 0, 0]
        SCL = 1e-9
        for K in 1:NC
            SCL += abs(RC[K]) / max(NC, 1)
        end
        MCOST = 1e-9
        for K in 1:NC
            MCOST += abs(ccost[K]) / max(NC, 1)
        end
        ROUND = 0; ACC = 0; NACC = 0; LASTB = 0; LASTR = 0; NRES = 0
        gf = 1.0; cyct = 0.0; lnst0 = time()
        T0 = 0.003 * abs(BOBJ) + 0.3 * MCOST
        while time() < deadline
            ROUND += 1
            if ROUND - max(LASTB, LASTR) > 250
                copyto!(CX, BX); copyto!(CACT, BACT); COBJ = BOBJ
                copyto!(X, CX); copyto!(ACT, CACT)
                LASTR = ROUND; NRES += 1
            end
            if ROUND % 100 == 0
                cyc_improve!(X, ACT, min(deadline, time() + 1.0), 12)
                descent!(X, ACT, ccost, deadline)
                comp_act!(ACT, X)
                if nviol(ACT) == 0
                    ob2 = objc(X)
                    if ob2 < COBJ - 1e-9
                        COBJ = ob2; copyto!(CX, X); copyto!(CACT, ACT)
                    end
                    if ob2 < BOBJ - 1e-9
                        BOBJ = ob2; copyto!(BX, X); copyto!(BACT, ACT); ACC += 1; LASTB = ROUND
                    end
                end
                copyto!(X, CX); copyto!(ACT, CACT)
                time() < deadline || break
            end
            if ROUND % 10 == 0
                el = time() - lnst0
                fr = cyct / max(el, 1e-6)
                if fr > 0.6
                    gf = max(gf * 0.7, 0.01)
                elseif fr < 0.3
                    gf = min(gf * 1.25, 50.0)
                end
            end
            frac = (time() - lnst0) / max(deadline - lnst0, 1e-6)
            TT = frac < 0.8 ? T0 * (1.0 - frac / 0.8) : 0.0
            LI = 0
            for d2 in 0:2
                c = ((ROUND + d2 - 1) % 3) + 1
                if !isempty(LISTS[c])
                    LI = c
                    break
                end
            end
            LI == 0 && break
            LST = LISTS[LI]
            CURS[LI] += 1
            seed = LST[mod(CURS[LI] - 1, length(LST)) + 1]
            sf = min(3, div(ROUND - LASTB, 300))
            nr = 1 + (div(ROUND, 3) % 4)
            cap = 3 + 4 * nr + 6 * sf
            queue = [seed]; seen = Set{Int}([seed]); dest = Int[]; qh = 1
            while qh <= length(queue) && qh <= nr * 3 + 3 * sf && length(dest) < cap
                rq = queue[qh]; qh += 1
                for kq in rowk[rq]
                    if X[kq] == 1 && !cfix[kq] && !(kq in dest)
                        push!(dest, kq)
                        for rq2 in colr[kq]
                            if !(rq2 in seen) && length(rowk[rq2]) <= 40
                                push!(seen, rq2); push!(queue, rq2)
                            end
                        end
                        length(dest) >= cap && break
                    end
                end
            end
            isempty(dest) && continue
            for kq in dest
                X[kq] == 1 && apply!(X, ACT, [kq])
            end
            md = ROUND % 4
            prio = copy(RC); fcv = ccost
            if md == 1
                for kq in 1:NC
                    prio[kq] += 0.5 * SCL * hh(kq, ROUND)
                end
            elseif md == 2
                fcv = copy(ccost)
                for kq in dest
                    prio[kq] = abs(prio[kq]) + SCL + 1.0
                    fcv[kq] += maxc + 1.0
                end
            elseif md == 3
                for kq in 1:NC
                    prio[kq] = ccost[kq] + 0.2 * MCOST * hh(kq, ROUND)
                end
            end
            greedy!(X, ACT, prio)
            fillrows!(X, ACT, fcv, deadline)
            okr = repair!(X, ACT, fcv, min(deadline, time() + 1.0), 4000)
            if okr
                descent!(X, ACT, ccost, deadline)
                comp_act!(ACT, X)
                if nviol(ACT) == 0
                    ob = objc(X)
                    if ob < COBJ + gf * (0.01 * abs(BOBJ) + MCOST)
                        ts = time()
                        cyc_improve!(X, ACT, min(deadline, ts + 0.5), (ROUND % 2 == 0) ? 6 : 10)
                        descent!(X, ACT, ccost, deadline)
                        comp_act!(ACT, X)
                        cyct += time() - ts
                        ob = objc(X)
                    end
                    if nviol(ACT) == 0
                        if ob < BOBJ - 1e-9
                            ACC += 1; BOBJ = ob; copyto!(BX, X); copyto!(BACT, ACT); LASTB = ROUND
                        end
                        if ob <= COBJ + TT + 1e-9
                            COBJ = ob; copyto!(CX, X); copyto!(CACT, ACT); NACC += 1
                        end
                    end
                end
            end
            copyto!(X, CX); copyto!(ACT, CACT)
        end
        BOBJ = objc(BX)
        if BOBJ < OBJ0 - 1e-9
            VR = to_vars(BX)
            if full_check(VR) <= 1e-6
                return Dict{String,Any}("method" => "agent_generated", "variables" => VR, "diagnostics" => Dict{String,Any}("improved" => true, "rounds" => ROUND, "accepted" => ACC, "walk_acc" => NACC, "resets" => NRES, "cyc0" => NCYC, "objective" => osg * BOBJ))
            end
        end
        return nores
    end
    try
        return core(lr, primal_cfg, feasible_solution)
    catch
        fb = Dict{String,Float64}()
        for (kk, vv) in feasible_solution
            fb[string(kk)] = Float64(vv)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => fb, "diagnostics" => Dict{String,Any}("error" => true))
    end
end