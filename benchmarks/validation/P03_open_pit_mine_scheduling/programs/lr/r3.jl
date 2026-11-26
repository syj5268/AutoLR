function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    vnames = lr.original.variable_names
    nvar = length(vnames)
    zerovals = Dict{String,Float64}()
    for i in 1:nvar
        zerovals[string(vnames[i])] = 0.0
    end
    try
        model = lr.original.model
        name2idx = Dict{String,Int}()
        for i in 1:nvar
            name2idx[string(vnames[i])] = i
        end
        rxv = r"^x_(-?\d+)_(-?\d+)$"
        rawb = zeros(Int, nvar); rawt = zeros(Int, nvar); okv = falses(nvar)
        bset = Set{Int}(); tset = Set{Int}()
        for i in 1:nvar
            mm = match(rxv, string(vnames[i]))
            mm === nothing && continue
            rawb[i] = parse(Int, mm.captures[1]); rawt[i] = parse(Int, mm.captures[2])
            okv[i] = true
            push!(bset, rawb[i]); push!(tset, rawt[i])
        end
        allparsed = all(okv)
        blocks = sort(collect(bset)); pers = sort(collect(tset))
        NB = length(blocks); T = length(pers)
        if !allparsed || NB == 0 || T == 0
            return Dict{String,Any}("method"=>"agent_generated","variables"=>zerovals,"diagnostics"=>Dict{String,Any}("fallback"=>"parse"))
        end
        bpos = Dict{Int,Int}(); for k in 1:NB; bpos[blocks[k]] = k; end
        tpos = Dict{Int,Int}(); for k in 1:T; tpos[pers[k]] = k; end
        vB = zeros(Int, nvar); vT = zeros(Int, nvar); X = zeros(Int, NB, T)
        for i in 1:nvar
            vB[i] = bpos[rawb[i]]; vT[i] = tpos[rawt[i]]; X[vB[i], vT[i]] = i
        end
        sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
        nv = zeros(NB, T)
        try
            for (vr, c) in objective_function(model).terms
                i = get(name2idx, name(vr), 0)
                i > 0 && (nv[vB[i], vT[i]] += sgn * Float64(c))
            end
        catch
        end
        cdmap = Dict{String,Any}()
        for rr in lr.original.constraint_data
            cdmap[string(rr.name)] = rr
        end
        rname = String[]; rsense = Symbol[]; rrhs = Float64[]
        rvars = Vector{Vector{Int}}(); rcoef = Vector{Vector{Float64}}()
        for (F, S) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, S)
                nm = name(cref)
                co = constraint_object(cref)
                fn = co.func; st = co.set
                sense = :none; rhs = 0.0
                hu = hasproperty(st, :upper); hl = hasproperty(st, :lower); hv = hasproperty(st, :value)
                if hv
                    sense = :eq; rhs = Float64(st.value) - Float64(fn.constant)
                elseif hu && !hl
                    sense = :leq; rhs = Float64(st.upper) - Float64(fn.constant)
                elseif hl && !hu
                    sense = :geq; rhs = Float64(st.lower) - Float64(fn.constant)
                elseif haskey(cdmap, nm)
                    rr = cdmap[nm]; sense = Symbol(rr.sense); rhs = Float64(rr.rhs)
                end
                sense in (:leq, :geq, :eq) || continue
                vv = Int[]; cc = Float64[]
                for (vr, c) in fn.terms
                    i = get(name2idx, name(vr), 0)
                    i > 0 || continue
                    push!(vv, i); push!(cc, Float64(c))
                end
                push!(rname, nm); push!(rsense, sense); push!(rrhs, rhs); push!(rvars, vv); push!(rcoef, cc)
            end
        end
        nrow = length(rname)
        rxc = r"^c(\d+)_t(-?\d+)$"; rx7 = r"^c7_l(-?\d+)_t(-?\d+)$"
        reskey = Dict{Tuple{Int,Int},Int}()
        for r in 1:nrow
            mm = match(rxc, rname[r]); mm === nothing && continue
            cn = parse(Int, mm.captures[1]); s = rsense[r]
            if (s == :leq || s == :eq) && !haskey(reskey, (cn, 1)); reskey[(cn, 1)] = length(reskey) + 1; end
            if (s == :geq || s == :eq) && !haskey(reskey, (cn, 2)); reskey[(cn, 2)] = length(reskey) + 1; end
        end
        K = length(reskey)
        A = zeros(K, NB, T); R = fill(Inf, K, T)
        predsets = [Set{Int}() for _ in 1:NB]
        for r in 1:nrow
            mm = match(rxc, rname[r])
            if mm !== nothing
                cn = parse(Int, mm.captures[1]); tr = get(tpos, parse(Int, mm.captures[2]), 0)
                tr == 0 && continue
                s = rsense[r]
                for dir in 1:2
                    k = get(reskey, (cn, dir), 0); k == 0 && continue
                    use = dir == 1 ? (s == :leq || s == :eq) : (s == :geq || s == :eq)
                    use || continue
                    sg = dir == 1 ? 1.0 : -1.0
                    R[k, tr] = min(R[k, tr], sg * rrhs[r])
                    for q in 1:length(rvars[r])
                        j = rvars[r][q]
                        A[k, vB[j], vT[j]] += sg * rcoef[r][q]
                    end
                end
                continue
            end
            m7 = match(rx7, rname[r])
            if m7 !== nothing
                l = get(bpos, parse(Int, m7.captures[1]), 0); l == 0 && continue
                sg = rsense[r] == :geq ? -1.0 : 1.0
                for q in 1:length(rvars[r])
                    y = vB[rvars[r][q]]
                    if y != l && sg * rcoef[r][q] < 0
                        push!(predsets[l], y)
                    end
                end
            end
        end
        preds = [sort(collect(s)) for s in predsets]
        succs = [Int[] for _ in 1:NB]
        for l in 1:NB, y in preds[l]
            push!(succs[y], l)
        end
        function verify(xv::Vector{Float64})
            for r in 1:nrow
                act = 0.0
                vv = rvars[r]; cc = rcoef[r]
                for q in 1:length(vv); act += cc[q] * xv[vv[q]]; end
                tl = 1e-6 * max(1.0, abs(rrhs[r]))
                s = rsense[r]
                if s == :leq
                    act > rrhs[r] + tl && return false
                elseif s == :geq
                    act < rrhs[r] - tl && return false
                else
                    abs(act - rrhs[r]) > tl && return false
                end
            end
            return true
        end
        function readmat(d)
            M = zeros(NB, T)
            d isa AbstractDict || return M
            for (k, v) in d
                i = get(name2idx, string(k), 0)
                i > 0 || continue
                xx = 0.0
                try
                    xx = Float64(v)
                catch
                    xx = 0.0
                end
                M[vB[i], vT[i]] = xx
            end
            return M
        end
        agg = zeros(NB, T); aggsrc = "none"
        ap = get(raw_data, "aggregate_primal", nothing)
        if ap isa AbstractDict
            av = get(ap, "variables", nothing)
            if av isa AbstractDict && !isempty(av)
                agg = readmat(av); aggsrc = "aggregate"
            end
        end
        cur = readmat(get(raw_data, "variables", nothing))
        if aggsrc == "none"
            its = get(raw_data, "iterates", nothing)
            if its isa AbstractVector && !isempty(its)
                cnt = 0; acc = zeros(NB, T)
                for it in its
                    it isa AbstractDict || continue
                    iv = get(it, "variables", nothing)
                    iv isa AbstractDict || continue
                    acc .+= readmat(iv); cnt += 1
                end
                if cnt > 0
                    agg = acc ./ cnt; aggsrc = "iterates"
                end
            end
        end
        if aggsrc == "none"
            agg = copy(cur); aggsrc = "current"
        end
        itw = agg
        its2 = get(raw_data, "iterates", nothing)
        if its2 isa AbstractVector && length(its2) >= 2
            nI = length(its2); stI = max(1, nI - max(1, div(nI, 2)) + 1)
            acc2 = zeros(NB, T); c2n = 0
            for ii in stI:nI
                it = its2[ii]
                it isa AbstractDict || continue
                iv = get(it, "variables", nothing)
                iv isa AbstractDict || continue
                acc2 .+= readmat(iv); c2n += 1
            end
            c2n > 0 && (itw = acc2 ./ c2n)
        end
        rowidx = Dict{String,Int}()
        for r in 1:nrow
            isempty(rname[r]) || (rowidx[rname[r]] = r)
        end
        adj = copy(nv)
        nduse = 0
        duals = get(raw_data, "dual_variables", nothing)
        if duals isa AbstractVector
            rel = lr.relaxed_data
            nd = min(length(duals), length(rel))
            for i in 1:nd
                lam = 0.0
                try
                    lam = Float64(duals[i])
                catch
                    lam = 0.0
                end
                (lam == 0.0 || !isfinite(lam)) && continue
                ri = get(rowidx, string(rel[i].name), 0)
                ri == 0 && continue
                s = rsense[ri]
                fac = s == :geq ? abs(lam) : (s == :leq ? -abs(lam) : -lam)
                for q in 1:length(rvars[ri])
                    j = rvars[ri][q]
                    adj[vB[j], vT[j]] += fac * rcoef[ri][q]
                end
                nduse += 1
            end
        end
        TOL = 1e-9
        mk = zeros(Int, NB); stm = Ref(0)
        function cone_of(per::Vector{Int}, n::Int)
            stm[] += 1; s = stm[]
            order = Int[]
            stack = Tuple{Int,Int}[(n, 1)]
            mk[n] = s
            while !isempty(stack)
                x, k = stack[end]
                pl = preds[x]
                if k <= length(pl)
                    stack[end] = (x, k + 1)
                    q = pl[k]
                    if per[q] == 0 && mk[q] != s
                        mk[q] = s
                        push!(stack, (q, 1))
                    end
                else
                    pop!(stack)
                    push!(order, x)
                end
            end
            return order
        end
        function fits(L::Matrix{Float64}, b::Int, p::Int)
            X[b, p] > 0 || return false
            for k in 1:K
                if L[k, p] + A[k, b, p] > R[k, p] + TOL
                    return false
                end
            end
            return true
        end
        function addl!(L::Matrix{Float64}, b::Int, p::Int, sg::Float64)
            for k in 1:K
                L[k, p] += sg * A[k, b, p]
            end
            return nothing
        end
        rec_deadline = t0 + max(0.5, 0.3 * budget)
        function place_cone!(per::Vector{Int}, L::Matrix{Float64}, n::Int, tlo::Int)
            cone = cone_of(per, n)
            for tb in max(tlo, 1):T
                X[n, tb] > 0 || continue
                placed = Int[]
                okA = true
                for a in cone
                    lo = 1
                    for q in preds[a]
                        pq = per[q]
                        if pq > lo; lo = pq; end
                    end
                    if lo > tb; okA = false; break; end
                    best = 0; bv = -Inf
                    if a == n
                        if fits(L, a, tb); best = tb; end
                    else
                        for p in lo:tb
                            if fits(L, a, p) && nv[a, p] > bv + 1e-12
                                best = p; bv = nv[a, p]
                            end
                        end
                    end
                    if best == 0; okA = false; break; end
                    per[a] = best; addl!(L, a, best, 1.0); push!(placed, a)
                end
                okA && return placed
                for a in placed
                    addl!(L, a, per[a], -1.0); per[a] = 0
                end
                okB = true
                for a in cone
                    if X[a, tb] == 0; okB = false; break; end
                    for q in preds[a]
                        if per[q] > tb; okB = false; break; end
                    end
                    okB || break
                end
                if okB
                    for a in cone; addl!(L, a, tb, 1.0); end
                    feas = true
                    for k in 1:K
                        if L[k, tb] > R[k, tb] + TOL; feas = false; end
                    end
                    if feas
                        for a in cone; per[a] = tb; end
                        return copy(cone)
                    else
                        for a in cone; addl!(L, a, tb, -1.0); end
                    end
                end
            end
            return Int[]
        end
        function run_variant(beta::Float64, mode::Int, W::Matrix{Float64})
            per = zeros(Int, NB); L = zeros(K, T)
            target = zeros(Int, NB); prio = zeros(NB)
            for n in 1:NB
                Sn = 1e-6
                for t in 1:T
                    X[n, t] > 0 && (Sn = max(Sn, abs(nv[n, t])))
                end
                mn = 0.0; bt = 0; bw = -1.0; bs = -Inf; ts = 0
                for t in 1:T
                    X[n, t] > 0 || continue
                    w = W[n, t]; mn += w
                    if w > bw; bw = w; bt = t; end
                    sc = adj[n, t] + beta * w * Sn
                    if sc > bs; bs = sc; ts = t; end
                end
                if ts == 0
                    target[n] = 0
                elseif beta > 0 && bw >= 1.0 - 1e-6
                    target[n] = bt; prio[n] = adj[n, bt] + 2.0 * beta * Sn
                elseif bs <= 0 && mn < 0.5
                    target[n] = 0
                else
                    target[n] = ts; prio[n] = bs
                end
            end
            idx = [n for n in 1:NB if target[n] > 0]
            if mode == 1
                sort!(idx, by = n -> (-prio[n], n))
            else
                sort!(idx, by = n -> (target[n], -prio[n], n))
            end
            for n in idx
                time() > rec_deadline && break
                per[n] == 0 || continue
                place_cone!(per, L, n, target[n])
            end
            bnv = fill(-Inf, NB)
            rest = Int[]
            for n in 1:NB
                per[n] == 0 || continue
                m = -Inf
                for t in 1:T
                    X[n, t] > 0 && (m = max(m, nv[n, t]))
                end
                bnv[n] = m
                m > 0 && push!(rest, n)
            end
            sort!(rest, by = n -> (-bnv[n], n))
            for n in rest
                time() > rec_deadline && break
                per[n] == 0 || continue
                pl = place_cone!(per, L, n, 1)
                if !isempty(pl)
                    s = 0.0
                    for a in pl; s += nv[a, per[a]]; end
                    if s <= 0
                        for a in pl
                            addl!(L, a, per[a], -1.0); per[a] = 0
                        end
                    end
                end
            end
            tot = 0.0
            for n in 1:NB
                per[n] > 0 && (tot += nv[n, per[n]])
            end
            return per, tot
        end
        variants = [(1.0, 1, 1), (0.0, 1, 1), (1.0, 2, 1), (3.0, 1, 1), (1.0, 1, 2), (0.3, 1, 1), (3.0, 2, 1), (10.0, 1, 1), (0.3, 2, 1), (0.0, 2, 2), (3.0, 1, 2), (1.0, 1, 3), (3.0, 1, 3), (1.0, 2, 3), (0.3, 1, 3), (2.0, 1, 1), (5.0, 1, 1), (0.1, 1, 1), (2.0, 2, 1), (5.0, 2, 1), (0.1, 2, 1), (3.0, 2, 3), (1.0, 2, 2)]
        bestper = zeros(Int, NB); besttot = -Inf; bestvar = 0
        for vi in 1:length(variants)
            if vi > 1 && time() > rec_deadline
                break
            end
            beta, mode, src = variants[vi]
            W = src == 1 ? agg : (src == 2 ? cur : itw)
            pv, tv = run_variant(beta, mode, W)
            if tv > besttot + 1e-9
                besttot = tv; bestper = pv; bestvar = vi
            end
        end
        xv = zeros(nvar)
        for n in 1:NB
            bestper[n] > 0 && (xv[X[n, bestper[n]]] = 1.0)
        end
        if !verify(xv)
            return Dict{String,Any}("method"=>"agent_generated","variables"=>zerovals,"diagnostics"=>Dict{String,Any}("fallback"=>"verify_failed"))
        end
        vals = Dict{String,Float64}()
        for i in 1:nvar
            vals[string(vnames[i])] = xv[i]
        end
        nmined = count(p -> p > 0, bestper)
        objv = isfinite(besttot) ? sgn * besttot : 0.0
        return Dict{String,Any}("method"=>"agent_generated","variables"=>vals,"diagnostics"=>Dict{String,Any}("variant"=>bestvar,"objective"=>objv,"n_mined"=>nmined,"agg_source"=>aggsrc,"duals_used"=>nduse))
    catch err
        return Dict{String,Any}("method"=>"agent_generated","variables"=>zerovals,"diagnostics"=>Dict{String,Any}("fallback"=>"exception"))
    end
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    vnames = lr.original.variable_names
    nvar = length(vnames)
    fsvals = Dict{String,Float64}()
    for (k, v) in feasible_solution
        xx = 0.0
        try
            xx = Float64(v)
        catch
            xx = 0.0
        end
        fsvals[string(k)] = xx
    end
    for i in 1:nvar
        haskey(fsvals, string(vnames[i])) || (fsvals[string(vnames[i])] = 0.0)
    end
    try
        model = lr.original.model
        name2idx = Dict{String,Int}()
        for i in 1:nvar
            name2idx[string(vnames[i])] = i
        end
        rxv = r"^x_(-?\d+)_(-?\d+)$"
        rawb = zeros(Int, nvar); rawt = zeros(Int, nvar); okv = falses(nvar)
        bset = Set{Int}(); tset = Set{Int}()
        for i in 1:nvar
            mm = match(rxv, string(vnames[i]))
            mm === nothing && continue
            rawb[i] = parse(Int, mm.captures[1]); rawt[i] = parse(Int, mm.captures[2])
            okv[i] = true
            push!(bset, rawb[i]); push!(tset, rawt[i])
        end
        allparsed = all(okv)
        blocks = sort(collect(bset)); pers = sort(collect(tset))
        NB = length(blocks); T = length(pers)
        if !allparsed || NB == 0 || T == 0
            return Dict{String,Any}("method"=>"agent_generated","variables"=>fsvals,"diagnostics"=>Dict{String,Any}("improved"=>false))
        end
        bpos = Dict{Int,Int}(); for k in 1:NB; bpos[blocks[k]] = k; end
        tpos = Dict{Int,Int}(); for k in 1:T; tpos[pers[k]] = k; end
        vB = zeros(Int, nvar); vT = zeros(Int, nvar); X = zeros(Int, NB, T)
        for i in 1:nvar
            vB[i] = bpos[rawb[i]]; vT[i] = tpos[rawt[i]]; X[vB[i], vT[i]] = i
        end
        sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
        nv = zeros(NB, T)
        try
            for (vr, c) in objective_function(model).terms
                i = get(name2idx, name(vr), 0)
                i > 0 && (nv[vB[i], vT[i]] += sgn * Float64(c))
            end
        catch
        end
        cdmap = Dict{String,Any}()
        for rr in lr.original.constraint_data
            cdmap[string(rr.name)] = rr
        end
        rname = String[]; rsense = Symbol[]; rrhs = Float64[]
        rvars = Vector{Vector{Int}}(); rcoef = Vector{Vector{Float64}}()
        for (F, S) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, S)
                nm = name(cref)
                co = constraint_object(cref)
                fn = co.func; st = co.set
                sense = :none; rhs = 0.0
                hu = hasproperty(st, :upper); hl = hasproperty(st, :lower); hv = hasproperty(st, :value)
                if hv
                    sense = :eq; rhs = Float64(st.value) - Float64(fn.constant)
                elseif hu && !hl
                    sense = :leq; rhs = Float64(st.upper) - Float64(fn.constant)
                elseif hl && !hu
                    sense = :geq; rhs = Float64(st.lower) - Float64(fn.constant)
                elseif haskey(cdmap, nm)
                    rr = cdmap[nm]; sense = Symbol(rr.sense); rhs = Float64(rr.rhs)
                end
                sense in (:leq, :geq, :eq) || continue
                vv = Int[]; cc = Float64[]
                for (vr, c) in fn.terms
                    i = get(name2idx, name(vr), 0)
                    i > 0 || continue
                    push!(vv, i); push!(cc, Float64(c))
                end
                push!(rname, nm); push!(rsense, sense); push!(rrhs, rhs); push!(rvars, vv); push!(rcoef, cc)
            end
        end
        nrow = length(rname)
        rxc = r"^c(\d+)_t(-?\d+)$"; rx7 = r"^c7_l(-?\d+)_t(-?\d+)$"
        reskey = Dict{Tuple{Int,Int},Int}()
        for r in 1:nrow
            mm = match(rxc, rname[r]); mm === nothing && continue
            cn = parse(Int, mm.captures[1]); s = rsense[r]
            if (s == :leq || s == :eq) && !haskey(reskey, (cn, 1)); reskey[(cn, 1)] = length(reskey) + 1; end
            if (s == :geq || s == :eq) && !haskey(reskey, (cn, 2)); reskey[(cn, 2)] = length(reskey) + 1; end
        end
        K = length(reskey)
        A = zeros(K, NB, T); R = fill(Inf, K, T)
        predsets = [Set{Int}() for _ in 1:NB]
        for r in 1:nrow
            mm = match(rxc, rname[r])
            if mm !== nothing
                cn = parse(Int, mm.captures[1]); tr = get(tpos, parse(Int, mm.captures[2]), 0)
                tr == 0 && continue
                s = rsense[r]
                for dir in 1:2
                    k = get(reskey, (cn, dir), 0); k == 0 && continue
                    use = dir == 1 ? (s == :leq || s == :eq) : (s == :geq || s == :eq)
                    use || continue
                    sg = dir == 1 ? 1.0 : -1.0
                    R[k, tr] = min(R[k, tr], sg * rrhs[r])
                    for q in 1:length(rvars[r])
                        j = rvars[r][q]
                        A[k, vB[j], vT[j]] += sg * rcoef[r][q]
                    end
                end
                continue
            end
            m7 = match(rx7, rname[r])
            if m7 !== nothing
                l = get(bpos, parse(Int, m7.captures[1]), 0); l == 0 && continue
                sg = rsense[r] == :geq ? -1.0 : 1.0
                for q in 1:length(rvars[r])
                    y = vB[rvars[r][q]]
                    if y != l && sg * rcoef[r][q] < 0
                        push!(predsets[l], y)
                    end
                end
            end
        end
        preds = [sort(collect(s)) for s in predsets]
        succs = [Int[] for _ in 1:NB]
        for l in 1:NB, y in preds[l]
            push!(succs[y], l)
        end
        function verify(xv::Vector{Float64})
            for r in 1:nrow
                act = 0.0
                vv = rvars[r]; cc = rcoef[r]
                for q in 1:length(vv); act += cc[q] * xv[vv[q]]; end
                tl = 1e-6 * max(1.0, abs(rrhs[r]))
                s = rsense[r]
                if s == :leq
                    act > rrhs[r] + tl && return false
                elseif s == :geq
                    act < rrhs[r] - tl && return false
                else
                    abs(act - rrhs[r]) > tl && return false
                end
            end
            return true
        end
        TOL = 1e-9
        per = zeros(Int, NB)
        for n in 1:NB
            for t in 1:T
                i = X[n, t]
                i > 0 || continue
                if get(fsvals, string(vnames[i]), 0.0) > 0.5 && per[n] == 0
                    per[n] = t
                end
            end
        end
        L = zeros(K, T)
        function recompute!()
            fill!(L, 0.0)
            for n in 1:NB
                p = per[n]
                p > 0 || continue
                for k in 1:K
                    L[k, p] += A[k, n, p]
                end
            end
            return nothing
        end
        recompute!()
        obj0 = 0.0
        for n in 1:NB
            per[n] > 0 && (obj0 += nv[n, per[n]])
        end
        cs = zeros(Int, NB); cv = zeros(Int, NB); stc = Ref(0)
        tmk = zeros(Int, T); stt = Ref(0)
        dL = zeros(K, T)
        mk = zeros(Int, NB); stm = Ref(0)
        function eval_change(blks::Vector{Int}, newp::Vector{Int})
            stc[] += 1; sc = stc[]
            for q in 1:length(blks)
                cs[blks[q]] = sc; cv[blks[q]] = newp[q]
            end
            for q in 1:length(blks)
                b = blks[q]; p = newp[q]
                if p > 0
                    X[b, p] > 0 || return (false, 0.0)
                    for y in preds[b]
                        py = cs[y] == sc ? cv[y] : per[y]
                        (py == 0 || py > p) && return (false, 0.0)
                    end
                end
                for s in succs[b]
                    ps = cs[s] == sc ? cv[s] : per[s]
                    if ps > 0 && (p == 0 || p > ps)
                        return (false, 0.0)
                    end
                end
            end
            stt[] += 1; stv = stt[]
            touched = Int[]
            dnv = 0.0
            for q in 1:length(blks)
                b = blks[q]; p = newp[q]; op = per[b]
                op == p && continue
                if op > 0
                    dnv -= nv[b, op]
                    if tmk[op] != stv
                        tmk[op] = stv; push!(touched, op)
                        for k in 1:K; dL[k, op] = 0.0; end
                    end
                    for k in 1:K; dL[k, op] -= A[k, b, op]; end
                end
                if p > 0
                    dnv += nv[b, p]
                    if tmk[p] != stv
                        tmk[p] = stv; push!(touched, p)
                        for k in 1:K; dL[k, p] = 0.0; end
                    end
                    for k in 1:K; dL[k, p] += A[k, b, p]; end
                end
            end
            for tt in touched, k in 1:K
                if dL[k, tt] > 1e-12 && L[k, tt] + dL[k, tt] > R[k, tt] + TOL
                    return (false, dnv)
                end
            end
            return (true, dnv)
        end
        function apply!(blks::Vector{Int}, newp::Vector{Int})
            for q in 1:length(blks)
                b = blks[q]; p = newp[q]; op = per[b]
                op == p && continue
                if op > 0
                    for k in 1:K; L[k, op] -= A[k, b, op]; end
                end
                if p > 0
                    for k in 1:K; L[k, p] += A[k, b, p]; end
                end
                per[b] = p
            end
            return nothing
        end
        function anc_force(b::Int, tp::Int)
            stm[] += 1; s = stm[]
            lst = Int[b]; mk[b] = s; i = 1
            while i <= length(lst)
                x = lst[i]; i += 1
                for q in preds[x]
                    if mk[q] != s && (per[q] == 0 || per[q] > tp)
                        mk[q] = s; push!(lst, q)
                    end
                end
            end
            return lst
        end
        function desc_force(b::Int, tp::Int)
            stm[] += 1; s = stm[]
            lst = Int[b]; mk[b] = s; i = 1
            while i <= length(lst)
                x = lst[i]; i += 1
                for q in succs[x]
                    if mk[q] != s && per[q] > 0 && (tp == 0 || per[q] < tp)
                        mk[q] = s; push!(lst, q)
                    end
                end
            end
            return lst
        end
        deadline = t0 + max(0.0, 0.85 * budget - 0.3)
        capins = 400
        nacc = Ref(0); nsw = Ref(0); passes = Ref(0); ncomp = Ref(0)
        objr = Ref(obj0)
        ovm = zeros(Int, NB); ovs = Ref(0)
        function comp_pass!()
            anyimp = false
            lists = [Int[] for _ in 1:T]
            for n in 1:NB
                per[n] > 0 && push!(lists[per[n]], n)
            end
            for b in 1:NB
                time() >= deadline && break
                tcur = per[b]
                bestd = 1e-7; bestblks = Int[]; bestnp = Int[]
                tmax = tcur == 0 ? T : tcur - 1
                for tp in 1:tmax
                    X[b, tp] > 0 || continue
                    lstb = anc_force(b, tp)
                    (tcur == 0 && length(lstb) > capins) && continue
                    db = 0.0; okx = true
                    for x in lstb
                        if X[x, tp] == 0; okx = false; break; end
                        op = per[x]
                        op > 0 && (db -= nv[x, op])
                        db += nv[x, tp]
                    end
                    (okx && db > 1e-7) || continue
                    ovs[] += 1; so = ovs[]
                    for x in lstb; ovm[x] = so; end
                    t2 = tcur > 0 ? tcur : tp + 1
                    for a in lists[tp]
                        time() >= deadline && break
                        (per[a] == tp && ovm[a] != so) || continue
                        for mode in 1:2
                            lsta = Int[]; pa = 0
                            if mode == 1
                                lsta = desc_force(a, 0); pa = 0
                            else
                                t2 > T && continue
                                X[a, t2] > 0 || continue
                                lsta = desc_force(a, t2); pa = t2
                            end
                            clash = false
                            for x in lsta
                                if ovm[x] == so; clash = true; break; end
                            end
                            clash && continue
                            blks = vcat(lstb, lsta)
                            newp = vcat(fill(tp, length(lstb)), fill(pa, length(lsta)))
                            ok, dd = eval_change(blks, newp)
                            if ok && dd > bestd
                                bestd = dd; bestblks = blks; bestnp = newp
                            end
                        end
                    end
                end
                if !isempty(bestblks)
                    apply!(bestblks, bestnp); objr[] += bestd; anyimp = true; ncomp[] += 1
                end
            end
            return anyimp
        end
        function ls!(usecomp::Bool)
            improved = true
            while improved && time() < deadline
                passes[] += 1
                improved = false
                recompute!()
                for b in 1:NB
                    time() >= deadline && break
                    bestd = 1e-7; bestl = Int[]; bestp = -1
                    tcur = per[b]
                    if tcur > 0
                        lst = desc_force(b, 0)
                        ok1, dd = eval_change(lst, zeros(Int, length(lst)))
                        if ok1 && dd > bestd; bestd = dd; bestl = lst; bestp = 0; end
                        for tp in 1:(tcur - 1)
                            lst = anc_force(b, tp)
                            ok1, dd = eval_change(lst, fill(tp, length(lst)))
                            if ok1 && dd > bestd; bestd = dd; bestl = lst; bestp = tp; end
                        end
                        for tp in (tcur + 1):T
                            lst = desc_force(b, tp)
                            ok1, dd = eval_change(lst, fill(tp, length(lst)))
                            if ok1 && dd > bestd; bestd = dd; bestl = lst; bestp = tp; end
                        end
                    else
                        for tp in 1:T
                            X[b, tp] > 0 || continue
                            lst = anc_force(b, tp)
                            length(lst) > capins && continue
                            ok1, dd = eval_change(lst, fill(tp, length(lst)))
                            if ok1 && dd > bestd; bestd = dd; bestl = lst; bestp = tp; end
                        end
                    end
                    if bestp >= 0 && !isempty(bestl)
                        apply!(bestl, fill(bestp, length(bestl)))
                        objr[] += bestd; improved = true; nacc[] += 1
                    end
                end
                if !improved && time() < deadline
                    recompute!()
                    lists = [Int[] for _ in 1:T]
                    for n in 1:NB
                        per[n] > 0 && push!(lists[per[n]], n)
                    end
                    for dist in 1:(T - 1)
                        for t in 1:(T - dist)
                            t2 = t + dist
                            for a in lists[t]
                                per[a] == t || continue
                                for b2 in lists[t2]
                                    per[a] == t || break
                                    per[b2] == t2 || continue
                                    ok2, dv = eval_change([a, b2], [t2, t])
                                    if ok2 && dv > 1e-7
                                        apply!([a, b2], [t2, t]); objr[] += dv; improved = true; nsw[] += 1
                                    end
                                end
                                time() >= deadline && break
                            end
                            time() >= deadline && break
                        end
                        (improved || time() >= deadline) && break
                    end
                end
                if !improved && usecomp && time() < deadline
                    improved = comp_pass!()
                end
            end
            return nothing
        end
        rs = Ref(xor(0x9E3779B97F4A7C15, UInt64(NB * 131 + T)))
        function rnd(n::Int)
            rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return Int((rs[] >> 33) % UInt64(max(n, 1))) + 1
        end
        function kick!(m::Int)
            done = 0; tries = 0
            while done < m && tries < 60 * m
                tries += 1
                b = rnd(NB)
                typ = rnd(3)
                lst = Int[]; tp = 0
                if per[b] > 0
                    if typ == 1
                        lst = desc_force(b, 0); tp = 0
                    else
                        tp = rnd(T)
                        tp == per[b] && continue
                        lst = tp < per[b] ? anc_force(b, tp) : desc_force(b, tp)
                    end
                else
                    tp = rnd(T)
                    X[b, tp] > 0 || continue
                    lst = anc_force(b, tp)
                    length(lst) > capins && continue
                end
                newp = fill(tp, length(lst))
                ok, dd = eval_change(lst, newp)
                ok || continue
                apply!(lst, newp); objr[] += dd; done += 1
            end
            return nothing
        end
        ls!(true)
        bestper = copy(per); bestobj = objr[]
        noimp = 0; iters = 0; nbest = 0
        while time() < deadline
            iters += 1
            kick!(2 + rnd(6))
            ls!(false)
            if (objr[] > bestobj + 1e-7 || iters % 8 == 0) && time() < deadline
                ls!(true)
            end
            if objr[] > bestobj + 1e-7
                bestobj = objr[]; bestper .= per; noimp = 0; nbest += 1
            else
                noimp += 1
                tolw = 0.002 * max(abs(bestobj), 1.0)
                if objr[] < bestobj - tolw || noimp % 25 == 0
                    per .= bestper; recompute!(); objr[] = bestobj
                end
            end
        end
        per .= bestper
        xv = zeros(nvar)
        for n in 1:NB
            per[n] > 0 && (xv[X[n, per[n]]] = 1.0)
        end
        objn = 0.0
        for n in 1:NB
            per[n] > 0 && (objn += nv[n, per[n]])
        end
        if objn > obj0 + 1e-7 && verify(xv)
            vals = Dict{String,Float64}()
            for i in 1:nvar
                vals[string(vnames[i])] = xv[i]
            end
            return Dict{String,Any}("method"=>"agent_generated","variables"=>vals,"diagnostics"=>Dict{String,Any}("improved"=>true,"objective"=>sgn * objn,"start_objective"=>sgn * obj0,"moves"=>nacc[],"swaps"=>nsw[],"comp"=>ncomp[],"passes"=>passes[],"ils_iters"=>iters,"ils_best"=>nbest))
        end
        return Dict{String,Any}("method"=>"agent_generated","variables"=>fsvals,"diagnostics"=>Dict{String,Any}("improved"=>false,"passes"=>passes[],"ils_iters"=>iters))
    catch err
        return Dict{String,Any}("method"=>"agent_generated","variables"=>fsvals,"diagnostics"=>Dict{String,Any}("improved"=>false,"error"=>true))
    end
end