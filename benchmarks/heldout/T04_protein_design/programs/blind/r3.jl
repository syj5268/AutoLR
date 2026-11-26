function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t0 + max(0.2, 0.45 * budget)

    function pd_kit(lr)
        orig = lr.original
        model = orig.model
        vnames = String[string(x) for x in orig.variable_names]
        cost = Dict{String,Float64}()
        objf = objective_function(model)
        if objf isa GenericAffExpr
            for (v, c) in objf.terms
                nm = name(v)
                cost[nm] = get(cost, nm, 0.0) + Float64(c)
            end
        end
        vref = Dict{String,VariableRef}()
        for v in all_variables(model)
            vref[name(v)] = v
        end
        yinfo = Dict{String,Tuple{Int,Int}}()
        zinfo = Dict{String,Tuple{Int,Int,Int}}()
        sinfo = Dict{String,Int}()
        ylist = String[]; zlist = String[]
        S = 0; P = 0
        for nm in vnames
            parts = split(nm, '_')
            if length(parts) == 3 && parts[1] == "y"
                i = tryparse(Int, parts[2]); a = tryparse(Int, parts[3])
                if i !== nothing && a !== nothing && i >= 1 && a >= 0
                    yinfo[nm] = (i, a); push!(ylist, nm); S = max(S, i)
                end
            elseif length(parts) == 4 && parts[1] == "z"
                p = tryparse(Int, parts[2]); l = tryparse(Int, parts[3]); r = tryparse(Int, parts[4])
                if p !== nothing && l !== nothing && r !== nothing && p >= 1 && l >= 0 && r >= 0
                    zinfo[nm] = (p, l, r); push!(zlist, nm); P = max(P, p)
                end
            elseif length(parts) == 2 && parts[1] == "s"
                i = tryparse(Int, parts[2])
                if i !== nothing && i >= 1
                    sinfo[nm] = i; S = max(S, i)
                end
            end
        end
        pl = zeros(Int, P); pr = zeros(Int, P)
        for (F, Sset) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, Sset)
                cn = name(cref)
                f = constraint_object(cref).func
                ns = 0; sv = 0; scoef = 0.0; pz = 0; okz = true
                for (v, c) in f.terms
                    vn = name(v)
                    if haskey(sinfo, vn)
                        ns += 1; sv = sinfo[vn]; scoef = Float64(c)
                    elseif haskey(zinfo, vn)
                        qz = zinfo[vn][1]
                        if pz == 0
                            pz = qz
                        elseif pz != qz
                            okz = false
                        end
                    else
                        okz = false
                    end
                end
                (ns == 1 && okz && scoef != 0.0) || continue
                zl = true; zr = true
                for (v, c) in f.terms
                    vn = name(v)
                    if haskey(zinfo, vn)
                        t = zinfo[vn]
                        ratio = -Float64(c) / scoef
                        abs(ratio - t[2]) > 1e-6 && (zl = false)
                        abs(ratio - t[3]) > 1e-6 && (zr = false)
                    end
                end
                pp = pz
                if startswith(cn, "c4_")
                    q = tryparse(Int, cn[4:end]); q !== nothing && (pp = q)
                    (1 <= pp <= P) && (pl[pp] = sv)
                elseif startswith(cn, "c5_")
                    q = tryparse(Int, cn[4:end]); q !== nothing && (pp = q)
                    (1 <= pp <= P) && (pr[pp] = sv)
                elseif 1 <= pp <= P
                    if zl && !zr && pl[pp] == 0
                        pl[pp] = sv
                    elseif zr && !zl && pr[pp] == 0
                        pr[pp] = sv
                    end
                end
            end
        end
        D = ones(Int, S)
        for nm in ylist
            t = yinfo[nm]; D[t[1]] = max(D[t[1]], t[2] + 1)
        end
        for nm in zlist
            t = zinfo[nm]; p = t[1]
            L = pl[p]; R = pr[p]
            (1 <= L <= S) && (D[L] = max(D[L], t[2] + 1))
            (1 <= R <= S) && (D[R] = max(D[R], t[3] + 1))
        end
        sc = Vector{Float64}[fill(Inf, D[i]) for i in 1:S]
        yname = Vector{String}[fill("", D[i]) for i in 1:S]
        for nm in ylist
            t = yinfo[nm]; i = t[1]; a = t[2] + 1
            c = get(cost, nm, 0.0)
            if yname[i][a] == "" || c < sc[i][a]
                sc[i][a] = c; yname[i][a] = nm
            end
        end
        dom0 = Vector{Bool}[fill(false, D[i]) for i in 1:S]
        for i in 1:S
            sn = "s_$i"
            lo = -Inf; hi = Inf; cs = get(cost, sn, 0.0)
            if haskey(vref, sn)
                v = vref[sn]
                has_lower_bound(v) && (lo = lower_bound(v))
                has_upper_bound(v) && (hi = upper_bound(v))
            end
            for a in 1:D[i]
                if yname[i][a] != "" && lo - 1e-9 <= a - 1 && a - 1 <= hi + 1e-9
                    dom0[i][a] = true
                    sc[i][a] += cs * (a - 1)
                end
            end
        end
        M = Matrix{Float64}[zeros(0, 0) for p in 1:P]
        Zn = Matrix{String}[fill("", 0, 0) for p in 1:P]
        pairs = Tuple{Int,Int,Int}[]
        for p in 1:P
            L = pl[p]; R = pr[p]
            if 1 <= L <= S && 1 <= R <= S && L != R
                M[p] = fill(Inf, D[L], D[R]); Zn[p] = fill("", D[L], D[R])
                push!(pairs, (p, L, R))
            end
        end
        for nm in zlist
            t = zinfo[nm]; p = t[1]
            size(M[p], 1) == 0 && continue
            l = t[2] + 1; r = t[3] + 1
            c = get(cost, nm, 0.0)
            if Zn[p][l, r] == "" || c < M[p][l, r]
                M[p][l, r] = c; Zn[p][l, r] = nm
            end
        end
        incJ = Vector{Int}[Int[] for i in 1:S]
        incM = Vector{Matrix{Float64}}[Matrix{Float64}[] for i in 1:S]
        incRev = Vector{Int}[Int[] for i in 1:S]
        for (p, L, R) in pairs
            push!(incJ[L], R); push!(incM[L], M[p])
            push!(incJ[R], L); push!(incM[R], permutedims(M[p]))
            push!(incRev[L], length(incJ[R])); push!(incRev[R], length(incJ[L]))
        end
        changed = true
        while changed
            changed = false
            for i in 1:S
                for a in 1:D[i]
                    dom0[i][a] || continue
                    for k in eachindex(incJ[i])
                        j = incJ[i][k]; Mk = incM[i][k]; sup = false
                        for b in 1:D[j]
                            if dom0[j][b] && Mk[a, b] < Inf
                                sup = true; break
                            end
                        end
                        if !sup
                            dom0[i][a] = false; changed = true; break
                        end
                    end
                end
            end
        end
        halfmin = Vector{Vector{Float64}}[Vector{Float64}[fill(Inf, D[i]) for k in eachindex(incJ[i])] for i in 1:S]
        Tbase = Vector{Float64}[fill(Inf, D[i]) for i in 1:S]
        for i in 1:S
            for k in eachindex(incJ[i])
                j = incJ[i][k]; Mk = incM[i][k]; h = halfmin[i][k]
                for a in 1:D[i]
                    dom0[i][a] || continue
                    m = Inf
                    for b in 1:D[j]
                        if dom0[j][b] && Mk[a, b] < m
                            m = Mk[a, b]
                        end
                    end
                    h[a] = 0.5 * m
                end
            end
            for a in 1:D[i]
                dom0[i][a] || continue
                tv = sc[i][a]
                for k in eachindex(incJ[i])
                    tv += halfmin[i][k][a]
                end
                Tbase[i][a] = tv
            end
        end
        return (S = S, D = D, sc = sc, dom0 = dom0, incJ = incJ, incM = incM, incRev = incRev,
                halfmin = halfmin, Tbase = Tbase, pairs = pairs, M = M, Zn = Zn, yname = yname,
                ylist = ylist, zlist = zlist, vnames = vnames, cost = cost, vref = vref)
    end

    function pd_local(K, asg, i, a)
        v = K.sc[i][a]
        incj = K.incJ[i]; incm = K.incM[i]
        for k in eachindex(incj)
            v += incm[k][a, asg[incj[k]]]
        end
        return v
    end

    function pd_eval(K, asg)
        v = 0.0
        for i in 1:K.S
            v += K.sc[i][asg[i]]
        end
        for (p, L, R) in K.pairs
            v += K.M[p][asg[L], asg[R]]
        end
        return v
    end

    function pd_polish!(K, asg, dl)
        improved = true
        while improved
            improved = false
            time() > dl && break
            for i in 1:K.S
                cur = asg[i]; bv = pd_local(K, asg, i, cur); ba = cur
                for a in 1:K.D[i]
                    (a == cur || !K.dom0[i][a]) && continue
                    v = pd_local(K, asg, i, a)
                    if v < bv - 1e-9
                        bv = v; ba = a
                    end
                end
                if ba != cur
                    asg[i] = ba; improved = true
                end
            end
        end
        return asg
    end

    function pd_search!(K, best_asg::Vector{Int}, best_val0::Float64, dl::Float64, first_only::Bool, do_polish::Bool)
        S = K.S; D = K.D; dom0 = K.dom0; sc = K.sc
        incJ = K.incJ; incM = K.incM; incRev = K.incRev; halfmin = K.halfmin; Tbase = K.Tbase
        asg = zeros(Int, S)
        dom = Vector{Bool}[copy(dom0[i]) for i in 1:S]
        dsz = Int[count(dom[i]) for i in 1:S]
        Delta = Vector{Float64}[zeros(D[i]) for i in 1:S]
        trI = Int[]; trA = Int[]
        bestv = Ref(best_val0); found = Ref(false); stop = Ref(false); nodes = Ref(0)
        if S == 0 || any(x -> x == 0, dsz)
            return (false, best_val0, 0)
        end
        function apply!(i, a, sgn)
            for k in eachindex(incJ[i])
                j = incJ[i][k]; kk = incRev[i][k]
                Mj = incM[j][kk]; hm = halfmin[j][kk]; dj = Delta[j]; d0 = dom0[j]
                for b in 1:D[j]
                    if d0[b]
                        c = Mj[b, a]
                        if c < Inf
                            dj[b] += sgn * (c - hm[b])
                        end
                    end
                end
            end
        end
        function fc!(i, a)
            wipe = false
            for k in eachindex(incJ[i])
                j = incJ[i][k]
                asg[j] == 0 || continue
                Mj = incM[j][incRev[i][k]]; dj = dom[j]
                for b in 1:D[j]
                    if dj[b] && !(Mj[b, a] < Inf)
                        dj[b] = false; dsz[j] -= 1; push!(trI, j); push!(trA, b)
                    end
                end
                dsz[j] == 0 && (wipe = true)
            end
            return wipe
        end
        function undo!(mark)
            while length(trI) > mark
                j = pop!(trI); b = pop!(trA)
                dom[j][b] = true; dsz[j] += 1
            end
        end
        function bound_rest()
            tot = 0.0
            for i in 1:S
                asg[i] == 0 || continue
                m = Inf; di = dom[i]; tb = Tbase[i]; de = Delta[i]
                for b in 1:D[i]
                    if di[b]
                        v = tb[b] + de[b]
                        v < m && (m = v)
                    end
                end
                tot += m
            end
            return tot
        end
        function dfs(nas::Int, fixed::Float64)
            stop[] && return
            nodes[] += 1
            if (nodes[] & 31) == 0 && time() > dl
                stop[] = true
                return
            end
            if nas == S
                pa = copy(asg); v = fixed
                if do_polish
                    pd_polish!(K, pa, dl)
                    v2 = pd_eval(K, pa)
                    if v2 < v
                        v = v2
                    else
                        copyto!(pa, asg)
                    end
                end
                if v < bestv[] - 1e-9
                    bestv[] = v; copyto!(best_asg, pa); found[] = true
                end
                first_only && (stop[] = true)
                return
            end
            bi = 0; bsz = typemax(Int); breg = -1.0; summin = 0.0; bmin = 0.0
            for i in 1:S
                asg[i] == 0 || continue
                m1 = Inf; m2 = Inf; di = dom[i]; tb = Tbase[i]; de = Delta[i]
                for b in 1:D[i]
                    if di[b]
                        v = tb[b] + de[b]
                        if v < m1
                            m2 = m1; m1 = v
                        elseif v < m2
                            m2 = v
                        end
                    end
                end
                summin += m1
                sz = dsz[i]
                reg = m2 < Inf ? m2 - m1 : 1e300
                if sz < bsz || (sz == bsz && reg > breg)
                    bi = i; bsz = sz; breg = reg; bmin = m1
                end
            end
            bi == 0 && return
            if fixed + summin >= bestv[] - 1e-9
                return
            end
            others = summin - bmin
            vals = Int[]; kv = Float64[]
            db = dom[bi]
            for b in 1:D[bi]
                if db[b]
                    push!(vals, b); push!(kv, Tbase[bi][b] + Delta[bi][b])
                end
            end
            ord = sortperm(kv)
            for t in ord
                stop[] && break
                fixed + kv[t] + others >= bestv[] - 1e-9 && break
                a = vals[t]
                newfixed = fixed + sc[bi][a]
                for k in eachindex(incJ[bi])
                    j = incJ[bi][k]
                    if asg[j] != 0
                        newfixed += incM[bi][k][a, asg[j]]
                    end
                end
                mark = length(trI)
                asg[bi] = a
                apply!(bi, a, 1.0)
                wipe = fc!(bi, a)
                if !wipe && newfixed < Inf
                    bnd = newfixed + bound_rest()
                    if bnd < bestv[] - 1e-9
                        dfs(nas + 1, newfixed)
                    end
                end
                apply!(bi, a, -1.0)
                undo!(mark)
                asg[bi] = 0
            end
        end
        dfs(0, 0.0)
        return (found[], bestv[], nodes[])
    end

    function pd_output(K, asg, base)
        vars = Dict{String,Float64}()
        for nm in K.vnames
            vars[nm] = base(nm)
        end
        for nm in K.ylist
            vars[nm] = 0.0
        end
        for nm in K.zlist
            vars[nm] = 0.0
        end
        for i in 1:K.S
            a = asg[i]
            if a >= 1 && a <= K.D[i] && K.yname[i][a] != ""
                vars[K.yname[i][a]] = 1.0
            end
            sn = "s_$i"
            haskey(vars, sn) && (vars[sn] = Float64(a - 1))
        end
        for (p, L, R) in K.pairs
            if asg[L] >= 1 && asg[R] >= 1
                zn = K.Zn[p][asg[L], asg[R]]
                zn != "" && (vars[zn] = 1.0)
            end
        end
        return vars
    end

    K = pd_kit(lr)
    function base0(nm)
        v = get(K.vref, nm, nothing)
        v === nothing && return 0.0
        x = 0.0
        if has_lower_bound(v) && lower_bound(v) > x
            x = ceil(lower_bound(v))
        end
        if has_upper_bound(v) && upper_bound(v) < x
            x = floor(upper_bound(v))
        end
        return x
    end
    best = zeros(Int, K.S)
    found, val, nodes = pd_search!(K, best, Inf, deadline, true, false)
    if !found
        for i in 1:K.S
            ba = 1; bv = Inf
            for a in 1:K.D[i]
                if K.Tbase[i][a] < bv
                    bv = K.Tbase[i][a]; ba = a
                end
            end
            best[i] = ba
        end
    end
    vars = pd_output(K, best, base0)
    diag = Dict{String,Any}("found" => found, "nodes" => nodes, "obj" => (isfinite(val) ? val : -1.0))
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
    dl = t0 + max(0.05, 0.9 * budget - 0.3)

    function pd_kit(lr)
        orig = lr.original
        model = orig.model
        vnames = String[string(x) for x in orig.variable_names]
        cost = Dict{String,Float64}()
        objf = objective_function(model)
        if objf isa GenericAffExpr
            for (v, c) in objf.terms
                nm = name(v)
                cost[nm] = get(cost, nm, 0.0) + Float64(c)
            end
        end
        vref = Dict{String,VariableRef}()
        for v in all_variables(model)
            vref[name(v)] = v
        end
        yinfo = Dict{String,Tuple{Int,Int}}()
        zinfo = Dict{String,Tuple{Int,Int,Int}}()
        sinfo = Dict{String,Int}()
        ylist = String[]; zlist = String[]
        S = 0; P = 0
        for nm in vnames
            parts = split(nm, '_')
            if length(parts) == 3 && parts[1] == "y"
                i = tryparse(Int, parts[2]); a = tryparse(Int, parts[3])
                if i !== nothing && a !== nothing && i >= 1 && a >= 0
                    yinfo[nm] = (i, a); push!(ylist, nm); S = max(S, i)
                end
            elseif length(parts) == 4 && parts[1] == "z"
                p = tryparse(Int, parts[2]); l = tryparse(Int, parts[3]); r = tryparse(Int, parts[4])
                if p !== nothing && l !== nothing && r !== nothing && p >= 1 && l >= 0 && r >= 0
                    zinfo[nm] = (p, l, r); push!(zlist, nm); P = max(P, p)
                end
            elseif length(parts) == 2 && parts[1] == "s"
                i = tryparse(Int, parts[2])
                if i !== nothing && i >= 1
                    sinfo[nm] = i; S = max(S, i)
                end
            end
        end
        pl = zeros(Int, P); pr = zeros(Int, P)
        for (F, Sset) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, Sset)
                cn = name(cref)
                f = constraint_object(cref).func
                ns = 0; sv = 0; scoef = 0.0; pz = 0; okz = true
                for (v, c) in f.terms
                    vn = name(v)
                    if haskey(sinfo, vn)
                        ns += 1; sv = sinfo[vn]; scoef = Float64(c)
                    elseif haskey(zinfo, vn)
                        qz = zinfo[vn][1]
                        if pz == 0
                            pz = qz
                        elseif pz != qz
                            okz = false
                        end
                    else
                        okz = false
                    end
                end
                (ns == 1 && okz && scoef != 0.0) || continue
                zl = true; zr = true
                for (v, c) in f.terms
                    vn = name(v)
                    if haskey(zinfo, vn)
                        t = zinfo[vn]
                        ratio = -Float64(c) / scoef
                        abs(ratio - t[2]) > 1e-6 && (zl = false)
                        abs(ratio - t[3]) > 1e-6 && (zr = false)
                    end
                end
                pp = pz
                if startswith(cn, "c4_")
                    q = tryparse(Int, cn[4:end]); q !== nothing && (pp = q)
                    (1 <= pp <= P) && (pl[pp] = sv)
                elseif startswith(cn, "c5_")
                    q = tryparse(Int, cn[4:end]); q !== nothing && (pp = q)
                    (1 <= pp <= P) && (pr[pp] = sv)
                elseif 1 <= pp <= P
                    if zl && !zr && pl[pp] == 0
                        pl[pp] = sv
                    elseif zr && !zl && pr[pp] == 0
                        pr[pp] = sv
                    end
                end
            end
        end
        D = ones(Int, S)
        for nm in ylist
            t = yinfo[nm]; D[t[1]] = max(D[t[1]], t[2] + 1)
        end
        for nm in zlist
            t = zinfo[nm]; p = t[1]
            L = pl[p]; R = pr[p]
            (1 <= L <= S) && (D[L] = max(D[L], t[2] + 1))
            (1 <= R <= S) && (D[R] = max(D[R], t[3] + 1))
        end
        sc = Vector{Float64}[fill(Inf, D[i]) for i in 1:S]
        yname = Vector{String}[fill("", D[i]) for i in 1:S]
        for nm in ylist
            t = yinfo[nm]; i = t[1]; a = t[2] + 1
            c = get(cost, nm, 0.0)
            if yname[i][a] == "" || c < sc[i][a]
                sc[i][a] = c; yname[i][a] = nm
            end
        end
        dom0 = Vector{Bool}[fill(false, D[i]) for i in 1:S]
        for i in 1:S
            sn = "s_$i"
            lo = -Inf; hi = Inf; cs = get(cost, sn, 0.0)
            if haskey(vref, sn)
                v = vref[sn]
                has_lower_bound(v) && (lo = lower_bound(v))
                has_upper_bound(v) && (hi = upper_bound(v))
            end
            for a in 1:D[i]
                if yname[i][a] != "" && lo - 1e-9 <= a - 1 && a - 1 <= hi + 1e-9
                    dom0[i][a] = true
                    sc[i][a] += cs * (a - 1)
                end
            end
        end
        M = Matrix{Float64}[zeros(0, 0) for p in 1:P]
        Zn = Matrix{String}[fill("", 0, 0) for p in 1:P]
        pairs = Tuple{Int,Int,Int}[]
        for p in 1:P
            L = pl[p]; R = pr[p]
            if 1 <= L <= S && 1 <= R <= S && L != R
                M[p] = fill(Inf, D[L], D[R]); Zn[p] = fill("", D[L], D[R])
                push!(pairs, (p, L, R))
            end
        end
        for nm in zlist
            t = zinfo[nm]; p = t[1]
            size(M[p], 1) == 0 && continue
            l = t[2] + 1; r = t[3] + 1
            c = get(cost, nm, 0.0)
            if Zn[p][l, r] == "" || c < M[p][l, r]
                M[p][l, r] = c; Zn[p][l, r] = nm
            end
        end
        incJ = Vector{Int}[Int[] for i in 1:S]
        incM = Vector{Matrix{Float64}}[Matrix{Float64}[] for i in 1:S]
        incRev = Vector{Int}[Int[] for i in 1:S]
        for (p, L, R) in pairs
            push!(incJ[L], R); push!(incM[L], M[p])
            push!(incJ[R], L); push!(incM[R], permutedims(M[p]))
            push!(incRev[L], length(incJ[R])); push!(incRev[R], length(incJ[L]))
        end
        changed = true
        while changed
            changed = false
            for i in 1:S
                for a in 1:D[i]
                    dom0[i][a] || continue
                    for k in eachindex(incJ[i])
                        j = incJ[i][k]; Mk = incM[i][k]; sup = false
                        for b in 1:D[j]
                            if dom0[j][b] && Mk[a, b] < Inf
                                sup = true; break
                            end
                        end
                        if !sup
                            dom0[i][a] = false; changed = true; break
                        end
                    end
                end
            end
        end
        halfmin = Vector{Vector{Float64}}[Vector{Float64}[fill(Inf, D[i]) for k in eachindex(incJ[i])] for i in 1:S]
        Tbase = Vector{Float64}[fill(Inf, D[i]) for i in 1:S]
        for i in 1:S
            for k in eachindex(incJ[i])
                j = incJ[i][k]; Mk = incM[i][k]; h = halfmin[i][k]
                for a in 1:D[i]
                    dom0[i][a] || continue
                    m = Inf
                    for b in 1:D[j]
                        if dom0[j][b] && Mk[a, b] < m
                            m = Mk[a, b]
                        end
                    end
                    h[a] = 0.5 * m
                end
            end
            for a in 1:D[i]
                dom0[i][a] || continue
                tv = sc[i][a]
                for k in eachindex(incJ[i])
                    tv += halfmin[i][k][a]
                end
                Tbase[i][a] = tv
            end
        end
        return (S = S, D = D, sc = sc, dom0 = dom0, incJ = incJ, incM = incM, incRev = incRev,
                halfmin = halfmin, Tbase = Tbase, pairs = pairs, M = M, Zn = Zn, yname = yname,
                ylist = ylist, zlist = zlist, vnames = vnames, cost = cost, vref = vref)
    end

    function pd_local(K, asg, i, a)
        v = K.sc[i][a]
        incj = K.incJ[i]; incm = K.incM[i]
        for k in eachindex(incj)
            v += incm[k][a, asg[incj[k]]]
        end
        return v
    end

    function pd_eval(K, asg)
        v = 0.0
        for i in 1:K.S
            v += K.sc[i][asg[i]]
        end
        for (p, L, R) in K.pairs
            v += K.M[p][asg[L], asg[R]]
        end
        return v
    end

    function pd_polish!(K, asg, dl)
        improved = true
        while improved
            improved = false
            time() > dl && break
            for i in 1:K.S
                cur = asg[i]; bv = pd_local(K, asg, i, cur); ba = cur
                for a in 1:K.D[i]
                    (a == cur || !K.dom0[i][a]) && continue
                    v = pd_local(K, asg, i, a)
                    if v < bv - 1e-9
                        bv = v; ba = a
                    end
                end
                if ba != cur
                    asg[i] = ba; improved = true
                end
            end
        end
        return asg
    end

    function pd_search!(K, best_asg::Vector{Int}, best_val0::Float64, dl::Float64, first_only::Bool, do_polish::Bool)
        S = K.S; D = K.D; dom0 = K.dom0; sc = K.sc
        incJ = K.incJ; incM = K.incM; incRev = K.incRev; halfmin = K.halfmin; Tbase = K.Tbase
        asg = zeros(Int, S)
        dom = Vector{Bool}[copy(dom0[i]) for i in 1:S]
        dsz = Int[count(dom[i]) for i in 1:S]
        Delta = Vector{Float64}[zeros(D[i]) for i in 1:S]
        trI = Int[]; trA = Int[]
        bestv = Ref(best_val0); found = Ref(false); stop = Ref(false); nodes = Ref(0)
        if S == 0 || any(x -> x == 0, dsz)
            return (false, best_val0, 0)
        end
        function apply!(i, a, sgn)
            for k in eachindex(incJ[i])
                j = incJ[i][k]; kk = incRev[i][k]
                Mj = incM[j][kk]; hm = halfmin[j][kk]; dj = Delta[j]; d0 = dom0[j]
                for b in 1:D[j]
                    if d0[b]
                        c = Mj[b, a]
                        if c < Inf
                            dj[b] += sgn * (c - hm[b])
                        end
                    end
                end
            end
        end
        function fc!(i, a)
            wipe = false
            for k in eachindex(incJ[i])
                j = incJ[i][k]
                asg[j] == 0 || continue
                Mj = incM[j][incRev[i][k]]; dj = dom[j]
                for b in 1:D[j]
                    if dj[b] && !(Mj[b, a] < Inf)
                        dj[b] = false; dsz[j] -= 1; push!(trI, j); push!(trA, b)
                    end
                end
                dsz[j] == 0 && (wipe = true)
            end
            return wipe
        end
        function undo!(mark)
            while length(trI) > mark
                j = pop!(trI); b = pop!(trA)
                dom[j][b] = true; dsz[j] += 1
            end
        end
        function bound_rest()
            tot = 0.0
            for i in 1:S
                asg[i] == 0 || continue
                m = Inf; di = dom[i]; tb = Tbase[i]; de = Delta[i]
                for b in 1:D[i]
                    if di[b]
                        v = tb[b] + de[b]
                        v < m && (m = v)
                    end
                end
                tot += m
            end
            return tot
        end
        function dfs(nas::Int, fixed::Float64)
            stop[] && return
            nodes[] += 1
            if (nodes[] & 31) == 0 && time() > dl
                stop[] = true
                return
            end
            if nas == S
                pa = copy(asg); v = fixed
                if do_polish
                    pd_polish!(K, pa, dl)
                    v2 = pd_eval(K, pa)
                    if v2 < v
                        v = v2
                    else
                        copyto!(pa, asg)
                    end
                end
                if v < bestv[] - 1e-9
                    bestv[] = v; copyto!(best_asg, pa); found[] = true
                end
                first_only && (stop[] = true)
                return
            end
            bi = 0; bsz = typemax(Int); breg = -1.0; summin = 0.0; bmin = 0.0
            for i in 1:S
                asg[i] == 0 || continue
                m1 = Inf; m2 = Inf; di = dom[i]; tb = Tbase[i]; de = Delta[i]
                for b in 1:D[i]
                    if di[b]
                        v = tb[b] + de[b]
                        if v < m1
                            m2 = m1; m1 = v
                        elseif v < m2
                            m2 = v
                        end
                    end
                end
                summin += m1
                sz = dsz[i]
                reg = m2 < Inf ? m2 - m1 : 1e300
                if sz < bsz || (sz == bsz && reg > breg)
                    bi = i; bsz = sz; breg = reg; bmin = m1
                end
            end
            bi == 0 && return
            if fixed + summin >= bestv[] - 1e-9
                return
            end
            others = summin - bmin
            vals = Int[]; kv = Float64[]
            db = dom[bi]
            for b in 1:D[bi]
                if db[b]
                    push!(vals, b); push!(kv, Tbase[bi][b] + Delta[bi][b])
                end
            end
            ord = sortperm(kv)
            for t in ord
                stop[] && break
                fixed + kv[t] + others >= bestv[] - 1e-9 && break
                a = vals[t]
                newfixed = fixed + sc[bi][a]
                for k in eachindex(incJ[bi])
                    j = incJ[bi][k]
                    if asg[j] != 0
                        newfixed += incM[bi][k][a, asg[j]]
                    end
                end
                mark = length(trI)
                asg[bi] = a
                apply!(bi, a, 1.0)
                wipe = fc!(bi, a)
                if !wipe && newfixed < Inf
                    bnd = newfixed + bound_rest()
                    if bnd < bestv[] - 1e-9
                        dfs(nas + 1, newfixed)
                    end
                end
                apply!(bi, a, -1.0)
                undo!(mark)
                asg[bi] = 0
            end
        end
        dfs(0, 0.0)
        return (found[], bestv[], nodes[])
    end

    function pd_output(K, asg, base)
        vars = Dict{String,Float64}()
        for nm in K.vnames
            vars[nm] = base(nm)
        end
        for nm in K.ylist
            vars[nm] = 0.0
        end
        for nm in K.zlist
            vars[nm] = 0.0
        end
        for i in 1:K.S
            a = asg[i]
            if a >= 1 && a <= K.D[i] && K.yname[i][a] != ""
                vars[K.yname[i][a]] = 1.0
            end
            sn = "s_$i"
            haskey(vars, sn) && (vars[sn] = Float64(a - 1))
        end
        for (p, L, R) in K.pairs
            if asg[L] >= 1 && asg[R] >= 1
                zn = K.Zn[p][asg[L], asg[R]]
                zn != "" && (vars[zn] = 1.0)
            end
        end
        return vars
    end

    function pd_objval(K, vars)
        v = 0.0
        for (nm, c) in K.cost
            v += c * get(vars, nm, 0.0)
        end
        return v
    end

    function pd_verify(lr, vars)
        ok = true
        try
            model = lr.original.model
            for (F, Sset) in list_of_constraint_types(model)
                F <: GenericAffExpr || continue
                sstr = string(Sset)
                sense = occursin("EqualTo", sstr) ? 0 : (occursin("LessThan", sstr) ? 1 : (occursin("GreaterThan", sstr) ? 2 : -1))
                sense < 0 && continue
                for cref in all_constraints(model, F, Sset)
                    f = constraint_object(cref).func
                    lhs = Float64(f.constant)
                    for (v, c) in f.terms
                        lhs += Float64(c) * get(vars, name(v), 0.0)
                    end
                    rhs = Float64(normalized_rhs(cref))
                    tol = 1e-6 * max(1.0, abs(rhs))
                    if sense == 0
                        abs(lhs - rhs) > tol && (ok = false)
                    elseif sense == 1
                        lhs > rhs + tol && (ok = false)
                    else
                        lhs < rhs - tol && (ok = false)
                    end
                    ok || break
                end
                ok || break
            end
        catch
            ok = true
        end
        return ok
    end

    fs = Dict{String,Float64}()
    for (k, v) in feasible_solution
        fs[string(k)] = Float64(v)
    end
    function retfs(info)
        return Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("improved" => false, "info" => info))
    end
    K = pd_kit(lr)
    S = K.S
    asg0 = zeros(Int, S)
    for i in 1:S
        sn = "s_$i"
        a = 0
        if haskey(fs, sn)
            a = round(Int, fs[sn]) + 1
        end
        if !(1 <= a <= K.D[i]) || K.yname[i][a] == "" || get(fs, K.yname[i][a], 0.0) < 0.5
            a = 0
            for b in 1:K.D[i]
                if K.yname[i][b] != "" && get(fs, K.yname[i][b], 0.0) > 0.5
                    a = b; break
                end
            end
        end
        asg0[i] = a
    end
    valid = all(x -> x >= 1, asg0)
    if valid
        for i in 1:S
            K.dom0[i][asg0[i]] || (valid = false)
        end
    end
    best = copy(asg0)
    bv = Inf
    if valid
        v0 = pd_eval(K, asg0)
        if v0 < Inf
            pd_polish!(K, best, dl)
            bv = pd_eval(K, best)
        else
            fill!(best, 0)
        end
    else
        fill!(best, 0)
    end
    found, sv, nodes = pd_search!(K, best, bv, dl, false, true)
    if sv < bv
        bv = sv
    end
    if !(bv < Inf) || any(x -> x < 1, best)
        return retfs("no_assignment")
    end
    vars = pd_output(K, best, nm -> get(fs, nm, 0.0))
    newobj = pd_objval(K, vars)
    oldobj = pd_objval(K, fs)
    if newobj < oldobj - 1e-9 && pd_verify(lr, vars)
        diag = Dict{String,Any}("improved" => true, "nodes" => nodes, "obj" => newobj, "start_obj" => oldobj)
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
    end
    return retfs("no_better")
end