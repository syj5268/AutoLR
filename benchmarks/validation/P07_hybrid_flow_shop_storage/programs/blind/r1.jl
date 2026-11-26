function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    function parse_model()
        model = lr.original.model
        vnames = String[string(v) for v in lr.original.variable_names]
        nv = length(vnames)
        vidx = Dict{String,Int}()
        for j in 1:nv
            vidx[vnames[j]] = j
        end
        vref = Dict{VariableRef,Int}()
        for v in all_variables(model)
            vref[v] = get(vidx, name(v), 0)
        end
        vtype = zeros(Int, nv); va = zeros(Int, nv); vt = zeros(Int, nv)
        n = 0; nb = 0; T = 0
        for j in 1:nv
            parts = split(vnames[j], "_")
            if length(parts) == 3 && (parts[1] == "x" || parts[1] == "y" || parts[1] == "z")
                a = tryparse(Int, parts[2]); t = tryparse(Int, parts[3])
                (a === nothing || t === nothing) && continue
                vtype[j] = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : 3)
                va[j] = a; vt[j] = t
                T = max(T, t + 1)
                if vtype[j] == 1
                    n = max(n, a)
                else
                    nb = max(nb, a)
                end
            elseif length(parts) == 2 && parts[1] == "Tard"
                a = tryparse(Int, parts[2])
                a === nothing && continue
                vtype[j] = 4; va[j] = a; nb = max(nb, a)
            end
        end
        rows_idx = Vector{Vector{Int}}(); rows_cf = Vector{Vector{Float64}}()
        rows_sense = Symbol[]; rows_rhs = Float64[]
        p = zeros(Int, n); pset = falses(n); cnt7 = zeros(Int, n)
        Nk = [Int[] for _ in 1:nb]
        rho = zeros(Int, nb); bk = zeros(Float64, nb); c14 = zeros(Float64, nb)
        m1 = typemax(Int); m2 = typemax(Int); Om = Inf
        for (F, Sset) in list_of_constraint_types(model)
            F == VariableRef && continue
            for cref in all_constraints(model, F, Sset)
                cobj = constraint_object(cref)
                func = cobj.func; st = cobj.set
                hasproperty(func, :terms) || continue
                idxs = Int[]; cfs = Float64[]
                for (v, c) in func.terms
                    j = get(vref, v, 0)
                    j == 0 && continue
                    push!(idxs, j); push!(cfs, Float64(c))
                end
                cst = hasproperty(func, :constant) ? Float64(func.constant) : 0.0
                sense = :none; rhs = 0.0
                if hasproperty(st, :value)
                    sense = :eq; rhs = Float64(st.value) - cst
                elseif hasproperty(st, :upper) && hasproperty(st, :lower)
                    push!(rows_idx, idxs); push!(rows_cf, cfs); push!(rows_sense, :geq); push!(rows_rhs, Float64(st.lower) - cst)
                    sense = :leq; rhs = Float64(st.upper) - cst
                elseif hasproperty(st, :upper)
                    sense = :leq; rhs = Float64(st.upper) - cst
                elseif hasproperty(st, :lower)
                    sense = :geq; rhs = Float64(st.lower) - cst
                else
                    continue
                end
                push!(rows_idx, idxs); push!(rows_cf, cfs); push!(rows_sense, sense); push!(rows_rhs, rhs)
                parts = split(name(cref), "_")
                tag = parts[1]
                if tag == "c7"
                    m1 = min(m1, floor(Int, rhs + 1e-9))
                    for j in idxs
                        if vtype[j] == 1 && vt[j] == 0 && 1 <= va[j] <= n
                            cnt7[va[j]] += 1
                        end
                    end
                elseif tag == "c10" && length(parts) == 3
                    k = tryparse(Int, parts[2]); i = tryparse(Int, parts[3])
                    if k !== nothing && i !== nothing && 1 <= k <= nb && 1 <= i <= n
                        (i in Nk[k]) || push!(Nk[k], i)
                        p[i] = max(p[i], ceil(Int, rhs - 1e-9)); pset[i] = true
                    end
                elseif tag == "c11"
                    Om = min(Om, rhs)
                    for q in eachindex(idxs)
                        j = idxs[q]
                        if vtype[j] == 3 && cfs[q] > 0 && 1 <= va[j] <= nb
                            bk[va[j]] = max(bk[va[j]], cfs[q])
                        end
                    end
                elseif tag == "c12" && length(parts) == 2
                    t = tryparse(Int, parts[2])
                    m2 = min(m2, floor(Int, rhs + 1e-9))
                    if t !== nothing
                        mint = fill(typemax(Int), nb)
                        for j in idxs
                            if vtype[j] == 2 && 1 <= va[j] <= nb
                                mint[va[j]] = min(mint[va[j]], vt[j])
                            end
                        end
                        for k in 1:nb
                            if mint[k] < typemax(Int)
                                rho[k] = max(rho[k], t - mint[k] + 1)
                            end
                        end
                    end
                elseif tag == "c14" && length(parts) == 2
                    k = tryparse(Int, parts[2])
                    if k !== nothing && 1 <= k <= nb
                        c14[k] = rhs
                    end
                end
            end
        end
        for i in 1:n
            if !pset[i]
                p[i] = max(1, cnt7[i])
            end
        end
        for k in 1:nb
            if rho[k] <= 0
                rho[k] = 1
            end
        end
        if m1 == typemax(Int); m1 = max(n, 1); end
        if m2 == typemax(Int); m2 = max(nb, 1); end
        model_obj = objective_function(model)
        w = zeros(Float64, nb); objcoef = zeros(Float64, nv); objconst = 0.0
        if hasproperty(model_obj, :terms)
            for (v, c) in model_obj.terms
                j = get(vref, v, 0)
                j == 0 && continue
                objcoef[j] += Float64(c)
                if vtype[j] == 4 && 1 <= va[j] <= nb
                    w[va[j]] += Float64(c)
                end
            end
            objconst = hasproperty(model_obj, :constant) ? Float64(model_obj.constant) : 0.0
        end
        d = [Float64(rho[k]) - c14[k] for k in 1:nb]
        jobs = [sort(Nk[k], by = i -> (-p[i], i)) for k in 1:nb]
        work = zeros(Float64, nb)
        for k in 1:nb, i in Nk[k]
            work[k] += p[i]
        end
        return (vnames=vnames, nv=nv, vtype=vtype, va=va, vt=vt, n=n, nb=nb, T=T,
                rows_idx=rows_idx, rows_cf=rows_cf, rows_sense=rows_sense, rows_rhs=rows_rhs,
                p=p, jobs=jobs, rho=rho, bk=bk, c14=c14, d=d, w=w, m1=m1, m2=m2, Om=Om,
                work=work, objcoef=objcoef, objconst=objconst)
    end

    function decode(P, order::Vector{Int})
        T = P.T; n = P.n; nb = P.nb; m1 = P.m1; m2 = P.m2; Om = P.Om
        p = P.p; rho = P.rho; bk = P.bk
        use1 = zeros(Int, T); use2 = zeros(Int, T); stor = zeros(Float64, T)
        s = fill(-1, n); S = fill(-1, nb); f = fill(-1, nb)
        newjobs = Int[]
        for k in order
            jobs = P.jobs[k]
            if isempty(jobs)
                Sk = -1
                for tt in 0:(T-1)
                    fits = true
                    for u in tt:min(tt+rho[k]-1, T-1)
                        if use2[u+1] >= m2; fits = false; break; end
                    end
                    if fits; Sk = tt; break; end
                end
                Sk < 0 && return (ok=false, cost=Inf, s=s, S=S, f=f)
                for u in Sk:min(Sk+rho[k]-1, T-1); use2[u+1] += 1; end
                S[k] = Sk
                continue
            end
            est = 0; placed = false
            while est <= T - 1
                empty!(newjobs)
                ok = true; hard = false
                fk = typemax(Int); Ck = 0; fnew = typemax(Int)
                for i in jobs
                    if s[i] >= 0
                        fk = min(fk, s[i]); Ck = max(Ck, s[i] + p[i]); continue
                    end
                    stt = -1
                    tt = est
                    while tt <= T - 1 - p[i]
                        conflict = -1
                        for u in tt:(tt+p[i]-1)
                            if use1[u+1] >= m1; conflict = u; break; end
                        end
                        if conflict < 0; stt = tt; break; end
                        tt = conflict + 1
                    end
                    if stt < 0; ok = false; hard = true; break; end
                    s[i] = stt
                    for u in stt:(stt+p[i]-1); use1[u+1] += 1; end
                    push!(newjobs, i)
                    fk = min(fk, stt); fnew = min(fnew, stt); Ck = max(Ck, stt + p[i])
                end
                Sk = -1
                if ok
                    tt = Ck
                    while tt <= T - 1
                        conflict = -1
                        for u in tt:min(tt+rho[k]-1, T-1)
                            if use2[u+1] >= m2; conflict = u; break; end
                        end
                        if conflict < 0; Sk = tt; break; end
                        tt = conflict + 1
                    end
                    if Sk < 0; ok = false; hard = true; end
                end
                if ok
                    for u in fk:min(Sk+rho[k]-1, T-1)
                        if stor[u+1] + bk[k] > Om + 1e-6; ok = false; break; end
                    end
                end
                if ok
                    for u in Sk:min(Sk+rho[k]-1, T-1); use2[u+1] += 1; end
                    for u in fk:min(Sk+rho[k]-1, T-1); stor[u+1] += bk[k]; end
                    S[k] = Sk; f[k] = fk; placed = true
                    break
                end
                for i in newjobs
                    for u in s[i]:(s[i]+p[i]-1); use1[u+1] -= 1; end
                    s[i] = -1
                end
                hard && break
                est = (fnew == typemax(Int)) ? est + 1 : max(est + 1, fnew + 1)
            end
            placed || return (ok=false, cost=Inf, s=s, S=S, f=f)
        end
        for i in 1:n
            if s[i] < 0
                stt = -1
                for tt in 0:(T-1)
                    fits = true
                    for u in tt:min(tt+p[i]-1, T-1)
                        if use1[u+1] >= m1; fits = false; break; end
                    end
                    if fits; stt = tt; break; end
                end
                stt < 0 && return (ok=false, cost=Inf, s=s, S=S, f=f)
                s[i] = stt
                for u in stt:min(stt+p[i]-1, T-1); use1[u+1] += 1; end
            end
        end
        cost = 0.0
        for k in 1:nb
            cost += P.w[k] * max(0.0, S[k] + P.c14[k])
        end
        return (ok=true, cost=cost, s=s, S=S, f=f)
    end

    function build(P, r)
        vals = Dict{String,Float64}()
        for j in 1:P.nv
            ty = P.vtype[j]; a = P.va[j]; t = P.vt[j]
            v = 0.0
            if ty == 1
                v = (1 <= a <= P.n && r.s[a] == t) ? 1.0 : 0.0
            elseif ty == 2
                v = (1 <= a <= P.nb && r.S[a] == t) ? 1.0 : 0.0
            elseif ty == 3
                v = (1 <= a <= P.nb && r.f[a] >= 0 && t >= r.f[a]) ? 1.0 : 0.0
            elseif ty == 4
                v = (1 <= a <= P.nb) ? max(0.0, r.S[a] + P.c14[a]) : 0.0
            end
            vals[P.vnames[j]] = v
        end
        return vals
    end

    function check(P, vals)
        xv = [get(vals, P.vnames[j], 0.0) for j in 1:P.nv]
        for q in eachindex(P.rows_idx)
            idx = P.rows_idx[q]; cf = P.rows_cf[q]
            lhs = 0.0
            for e in eachindex(idx)
                lhs += cf[e] * xv[idx[e]]
            end
            sn = P.rows_sense[q]; rhs = P.rows_rhs[q]
            if sn == :leq
                lhs > rhs + 1e-6 && return false
            elseif sn == :geq
                lhs < rhs - 1e-6 && return false
            else
                abs(lhs - rhs) > 1e-6 && return false
            end
        end
        return true
    end

    P = parse_model()
    nb = P.nb
    orders = Vector{Vector{Int}}()
    edd = sort(collect(1:nb), by = k -> (P.d[k], -P.w[k] / max(P.rho[k], 1), k))
    push!(orders, edd)
    push!(orders, sort(collect(1:nb), by = k -> (P.d[k] - P.rho[k] - P.work[k] / max(P.m1, 1), k)))
    push!(orders, sort(collect(1:nb), by = k -> (-P.w[k] / max(P.rho[k], 1), k)))
    push!(orders, collect(1:nb))
    push!(orders, reverse(edd))
    for r in 1:(nb-1)
        push!(orders, vcat(edd[r+1:end], edd[1:r]))
    end
    chosen = nothing; chosen_idx = 0; chosen_cost = Inf
    for (oi, ord) in enumerate(orders)
        r = decode(P, ord)
        if r.ok
            vals = build(P, r)
            if check(P, vals)
                chosen = vals; chosen_idx = oi; chosen_cost = r.cost
                break
            end
        end
    end
    if chosen === nothing
        r = decode(P, edd)
        chosen = build(P, r)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => chosen,
        "diagnostics" => Dict{String,Any}("order_index" => chosen_idx, "cost" => (isfinite(chosen_cost) ? chosen_cost : -1.0)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t0 + 0.85 * budget
    dl1 = t0 + 0.15 * budget
    function parse_model()
        model = lr.original.model
        vnames = String[string(v) for v in lr.original.variable_names]
        nv = length(vnames)
        vidx = Dict{String,Int}()
        for j in 1:nv
            vidx[vnames[j]] = j
        end
        vref = Dict{VariableRef,Int}()
        for v in all_variables(model)
            vref[v] = get(vidx, name(v), 0)
        end
        vtype = zeros(Int, nv); va = zeros(Int, nv); vt = zeros(Int, nv)
        n = 0; nb = 0; T = 0
        for j in 1:nv
            parts = split(vnames[j], "_")
            if length(parts) == 3 && (parts[1] == "x" || parts[1] == "y" || parts[1] == "z")
                a = tryparse(Int, parts[2]); t = tryparse(Int, parts[3])
                (a === nothing || t === nothing) && continue
                vtype[j] = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : 3)
                va[j] = a; vt[j] = t
                T = max(T, t + 1)
                if vtype[j] == 1
                    n = max(n, a)
                else
                    nb = max(nb, a)
                end
            elseif length(parts) == 2 && parts[1] == "Tard"
                a = tryparse(Int, parts[2])
                a === nothing && continue
                vtype[j] = 4; va[j] = a; nb = max(nb, a)
            end
        end
        rows_idx = Vector{Vector{Int}}(); rows_cf = Vector{Vector{Float64}}()
        rows_sense = Symbol[]; rows_rhs = Float64[]
        p = zeros(Int, n); pset = falses(n); cnt7 = zeros(Int, n)
        Nk = [Int[] for _ in 1:nb]
        rho = zeros(Int, nb); bk = zeros(Float64, nb); c14 = zeros(Float64, nb)
        m1 = typemax(Int); m2 = typemax(Int); Om = Inf
        for (F, Sset) in list_of_constraint_types(model)
            F == VariableRef && continue
            for cref in all_constraints(model, F, Sset)
                cobj = constraint_object(cref)
                func = cobj.func; st = cobj.set
                hasproperty(func, :terms) || continue
                idxs = Int[]; cfs = Float64[]
                for (v, c) in func.terms
                    j = get(vref, v, 0)
                    j == 0 && continue
                    push!(idxs, j); push!(cfs, Float64(c))
                end
                cst = hasproperty(func, :constant) ? Float64(func.constant) : 0.0
                sense = :none; rhs = 0.0
                if hasproperty(st, :value)
                    sense = :eq; rhs = Float64(st.value) - cst
                elseif hasproperty(st, :upper) && hasproperty(st, :lower)
                    push!(rows_idx, idxs); push!(rows_cf, cfs); push!(rows_sense, :geq); push!(rows_rhs, Float64(st.lower) - cst)
                    sense = :leq; rhs = Float64(st.upper) - cst
                elseif hasproperty(st, :upper)
                    sense = :leq; rhs = Float64(st.upper) - cst
                elseif hasproperty(st, :lower)
                    sense = :geq; rhs = Float64(st.lower) - cst
                else
                    continue
                end
                push!(rows_idx, idxs); push!(rows_cf, cfs); push!(rows_sense, sense); push!(rows_rhs, rhs)
                parts = split(name(cref), "_")
                tag = parts[1]
                if tag == "c7"
                    m1 = min(m1, floor(Int, rhs + 1e-9))
                    for j in idxs
                        if vtype[j] == 1 && vt[j] == 0 && 1 <= va[j] <= n
                            cnt7[va[j]] += 1
                        end
                    end
                elseif tag == "c10" && length(parts) == 3
                    k = tryparse(Int, parts[2]); i = tryparse(Int, parts[3])
                    if k !== nothing && i !== nothing && 1 <= k <= nb && 1 <= i <= n
                        (i in Nk[k]) || push!(Nk[k], i)
                        p[i] = max(p[i], ceil(Int, rhs - 1e-9)); pset[i] = true
                    end
                elseif tag == "c11"
                    Om = min(Om, rhs)
                    for q in eachindex(idxs)
                        j = idxs[q]
                        if vtype[j] == 3 && cfs[q] > 0 && 1 <= va[j] <= nb
                            bk[va[j]] = max(bk[va[j]], cfs[q])
                        end
                    end
                elseif tag == "c12" && length(parts) == 2
                    t = tryparse(Int, parts[2])
                    m2 = min(m2, floor(Int, rhs + 1e-9))
                    if t !== nothing
                        mint = fill(typemax(Int), nb)
                        for j in idxs
                            if vtype[j] == 2 && 1 <= va[j] <= nb
                                mint[va[j]] = min(mint[va[j]], vt[j])
                            end
                        end
                        for k in 1:nb
                            if mint[k] < typemax(Int)
                                rho[k] = max(rho[k], t - mint[k] + 1)
                            end
                        end
                    end
                elseif tag == "c14" && length(parts) == 2
                    k = tryparse(Int, parts[2])
                    if k !== nothing && 1 <= k <= nb
                        c14[k] = rhs
                    end
                end
            end
        end
        for i in 1:n
            if !pset[i]
                p[i] = max(1, cnt7[i])
            end
        end
        for k in 1:nb
            if rho[k] <= 0
                rho[k] = 1
            end
        end
        if m1 == typemax(Int); m1 = max(n, 1); end
        if m2 == typemax(Int); m2 = max(nb, 1); end
        model_obj = objective_function(model)
        w = zeros(Float64, nb); objcoef = zeros(Float64, nv); objconst = 0.0
        if hasproperty(model_obj, :terms)
            for (v, c) in model_obj.terms
                j = get(vref, v, 0)
                j == 0 && continue
                objcoef[j] += Float64(c)
                if vtype[j] == 4 && 1 <= va[j] <= nb
                    w[va[j]] += Float64(c)
                end
            end
            objconst = hasproperty(model_obj, :constant) ? Float64(model_obj.constant) : 0.0
        end
        d = [Float64(rho[k]) - c14[k] for k in 1:nb]
        jobs = [sort(Nk[k], by = i -> (-p[i], i)) for k in 1:nb]
        work = zeros(Float64, nb)
        for k in 1:nb, i in Nk[k]
            work[k] += p[i]
        end
        return (vnames=vnames, nv=nv, vtype=vtype, va=va, vt=vt, n=n, nb=nb, T=T,
                rows_idx=rows_idx, rows_cf=rows_cf, rows_sense=rows_sense, rows_rhs=rows_rhs,
                p=p, jobs=jobs, rho=rho, bk=bk, c14=c14, d=d, w=w, m1=m1, m2=m2, Om=Om,
                work=work, objcoef=objcoef, objconst=objconst)
    end

    function decode(P, order::Vector{Int})
        T = P.T; n = P.n; nb = P.nb; m1 = P.m1; m2 = P.m2; Om = P.Om
        p = P.p; rho = P.rho; bk = P.bk
        use1 = zeros(Int, T); use2 = zeros(Int, T); stor = zeros(Float64, T)
        s = fill(-1, n); S = fill(-1, nb); f = fill(-1, nb); rel = zeros(Int, nb)
        newjobs = Int[]
        for k in order
            jobs = P.jobs[k]
            if isempty(jobs)
                Sk = -1
                for tt in 0:(T-1)
                    fits = true
                    for u in tt:min(tt+rho[k]-1, T-1)
                        if use2[u+1] >= m2; fits = false; break; end
                    end
                    if fits; Sk = tt; break; end
                end
                Sk < 0 && return (ok=false, cost=Inf, s=s, S=S, f=f, rel=rel)
                for u in Sk:min(Sk+rho[k]-1, T-1); use2[u+1] += 1; end
                S[k] = Sk
                continue
            end
            est = 0; placed = false
            while est <= T - 1
                empty!(newjobs)
                ok = true; hard = false
                fk = typemax(Int); Ck = 0; fnew = typemax(Int)
                for i in jobs
                    if s[i] >= 0
                        fk = min(fk, s[i]); Ck = max(Ck, s[i] + p[i]); continue
                    end
                    stt = -1
                    tt = est
                    while tt <= T - 1 - p[i]
                        conflict = -1
                        for u in tt:(tt+p[i]-1)
                            if use1[u+1] >= m1; conflict = u; break; end
                        end
                        if conflict < 0; stt = tt; break; end
                        tt = conflict + 1
                    end
                    if stt < 0; ok = false; hard = true; break; end
                    s[i] = stt
                    for u in stt:(stt+p[i]-1); use1[u+1] += 1; end
                    push!(newjobs, i)
                    fk = min(fk, stt); fnew = min(fnew, stt); Ck = max(Ck, stt + p[i])
                end
                Sk = -1
                if ok
                    tt = Ck
                    while tt <= T - 1
                        conflict = -1
                        for u in tt:min(tt+rho[k]-1, T-1)
                            if use2[u+1] >= m2; conflict = u; break; end
                        end
                        if conflict < 0; Sk = tt; break; end
                        tt = conflict + 1
                    end
                    if Sk < 0; ok = false; hard = true; end
                end
                if ok
                    for u in fk:min(Sk+rho[k]-1, T-1)
                        if stor[u+1] + bk[k] > Om + 1e-6; ok = false; break; end
                    end
                end
                if ok
                    for u in Sk:min(Sk+rho[k]-1, T-1); use2[u+1] += 1; end
                    for u in fk:min(Sk+rho[k]-1, T-1); stor[u+1] += bk[k]; end
                    S[k] = Sk; f[k] = fk; rel[k] = est; placed = true
                    break
                end
                for i in newjobs
                    for u in s[i]:(s[i]+p[i]-1); use1[u+1] -= 1; end
                    s[i] = -1
                end
                hard && break
                est = (fnew == typemax(Int)) ? est + 1 : max(est + 1, fnew + 1)
            end
            placed || return (ok=false, cost=Inf, s=s, S=S, f=f, rel=rel)
        end
        for i in 1:n
            if s[i] < 0
                stt = -1
                for tt in 0:(T-1)
                    fits = true
                    for u in tt:min(tt+p[i]-1, T-1)
                        if use1[u+1] >= m1; fits = false; break; end
                    end
                    if fits; stt = tt; break; end
                end
                stt < 0 && return (ok=false, cost=Inf, s=s, S=S, f=f, rel=rel)
                s[i] = stt
                for u in stt:min(stt+p[i]-1, T-1); use1[u+1] += 1; end
            end
        end
        cost = 0.0
        for k in 1:nb
            cost += P.w[k] * max(0.0, S[k] + P.c14[k])
        end
        return (ok=true, cost=cost, s=s, S=S, f=f, rel=rel)
    end

    function build(P, r)
        vals = Dict{String,Float64}()
        for j in 1:P.nv
            ty = P.vtype[j]; a = P.va[j]; t = P.vt[j]
            v = 0.0
            if ty == 1
                v = (1 <= a <= P.n && r.s[a] == t) ? 1.0 : 0.0
            elseif ty == 2
                v = (1 <= a <= P.nb && r.S[a] == t) ? 1.0 : 0.0
            elseif ty == 3
                v = (1 <= a <= P.nb && r.f[a] >= 0 && t >= r.f[a]) ? 1.0 : 0.0
            elseif ty == 4
                v = (1 <= a <= P.nb) ? max(0.0, r.S[a] + P.c14[a]) : 0.0
            end
            vals[P.vnames[j]] = v
        end
        return vals
    end

    function check(P, vals)
        xv = [get(vals, P.vnames[j], 0.0) for j in 1:P.nv]
        for q in eachindex(P.rows_idx)
            idx = P.rows_idx[q]; cf = P.rows_cf[q]
            lhs = 0.0
            for e in eachindex(idx)
                lhs += cf[e] * xv[idx[e]]
            end
            sn = P.rows_sense[q]; rhs = P.rows_rhs[q]
            if sn == :leq
                lhs > rhs + 1e-6 && return false
            elseif sn == :geq
                lhs < rhs - 1e-6 && return false
            else
                abs(lhs - rhs) > 1e-6 && return false
            end
        end
        return true
    end

    fs = feasible_solution
    function fallback(reason::String)
        out = Dict{String,Float64}()
        for (kk, vv) in fs
            out[string(kk)] = Float64(vv)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => out,
            "diagnostics" => Dict{String,Any}("improved" => false, "reason" => reason))
    end

    P = parse_model()
    nb = P.nb
    nb < 1 && return fallback("no batches")
    zin = P.objconst
    for j in 1:P.nv
        zin += P.objcoef[j] * Float64(get(fs, P.vnames[j], 0.0))
    end

    cache = Dict{Vector{Int},Float64}()
    function evalord(ord::Vector{Int})
        c = get(cache, ord, NaN)
        if !isnan(c)
            return c, 0
        end
        r = decode(P, ord)
        c = r.ok ? r.cost : Inf
        if length(cache) < 300000
            cache[copy(ord)] = c
        end
        return c, 1
    end

    Sin = zeros(Int, nb)
    for j in 1:P.nv
        if P.vtype[j] == 2 && 1 <= P.va[j] <= nb && Float64(get(fs, P.vnames[j], 0.0)) > 0.5
            Sin[P.va[j]] = P.vt[j]
        end
    end
    ord0 = sort(collect(1:nb), by = k -> (Sin[k], k))
    edd = sort(collect(1:nb), by = k -> (P.d[k], -P.w[k] / max(P.rho[k], 1), k))
    c0, _ = evalord(ord0)
    c1, _ = evalord(edd)
    cur = c1 < c0 ? copy(edd) : copy(ord0)
    curc = min(c0, c1)
    bestord = copy(cur); bestc = curc
    pc = 0; stale = 0; nevals = 2
    while time() < dl1 && bestc > 1e-12 && nb >= 2
        newev = 0
        improved = true
        while improved && time() < dl1
            improved = false
            for i in 1:nb, j in 1:nb
                j == i && continue
                time() > dl1 && break
                cand = copy(cur)
                el = cand[i]
                deleteat!(cand, i)
                insert!(cand, j, el)
                c, nw = evalord(cand)
                newev += nw
                if c < curc - 1e-9
                    cur = cand; curc = c; improved = true
                    break
                end
            end
            if !improved && time() < dl1
                for i in 1:(nb-1), j in (i+1):nb
                    time() > dl1 && break
                    cand = copy(cur)
                    cand[i], cand[j] = cand[j], cand[i]
                    c, nw = evalord(cand)
                    newev += nw
                    if c < curc - 1e-9
                        cur = cand; curc = c; improved = true
                        break
                    end
                end
            end
            if curc < bestc - 1e-12
                bestc = curc; bestord = copy(cur)
            end
        end
        nevals += newev
        if newev == 0
            stale += 1
        else
            stale = 0
        end
        stale > 30 && break
        pc += 1
        cur = copy(bestord)
        len = 2 + (pc % max(1, nb - 1))
        a1 = (pc * 3) % nb + 1
        b1 = min(nb, a1 + len - 1)
        if b1 <= a1
            a1 = max(1, nb - len + 1); b1 = nb
        end
        reverse!(cur, a1, b1)
        c, nw = evalord(cur)
        nevals += nw
        curc = c
        if curc < bestc - 1e-12
            bestc = curc; bestord = copy(cur)
        end
    end

    function phase2(lst0::Vector{Int}, rel0::Vector{Int})
        local qn = P.n
        local qT = P.T
        local qnb = P.nb
        local qp = P.p
        local qrho = P.rho
        local qbk = P.bk
        local qOm = P.Om
        local qm1 = P.m1
        local qm2 = P.m2
        local qw = P.w
        local qc14 = P.c14
        local qd = P.d
        local qbof = zeros(Int, qn)
        local qdup = false
        for k in 1:qnb, i in P.jobs[k]
            if qbof[i] != 0
                qdup = true
            end
            qbof[i] = k
        end
        qdup && return nothing
        local L = length(lst0)
        (L < 2 || L != qn) && return nothing
        local ws = zeros(Int, qn)
        local wS = zeros(Int, qnb)
        local wC = zeros(Int, qnb)
        local wf = zeros(Int, qnb)
        local wu1 = zeros(Int, qT)
        local wu2 = zeros(Int, qT)
        local wocc = zeros(Float64, qT + 1)
        local word = zeros(Int, qnb)
        function sgs!(lst::Vector{Int}, rel::Vector{Int})
            local kq, pq, tq, lim, stq, conf, keyq, bq, costq, violq, accq, skq, eq
            fill!(wu1, 0); fill!(wu2, 0); fill!(wC, 0); fill!(wf, typemax(Int)); fill!(wocc, 0.0)
            for i in lst
                kq = qbof[i]; pq = qp[i]
                tq = kq > 0 ? rel[kq] : 0
                lim = kq > 0 ? qT - 1 - pq : qT - 1
                stq = -1
                while tq <= lim
                    conf = -1
                    for u in tq:min(tq + pq - 1, qT - 1)
                        if wu1[u+1] >= qm1
                            conf = u
                            break
                        end
                    end
                    if conf < 0
                        stq = tq
                        break
                    end
                    tq = conf + 1
                end
                stq < 0 && return (Inf, Inf)
                ws[i] = stq
                for u in stq:min(stq + pq - 1, qT - 1)
                    wu1[u+1] += 1
                end
                if kq > 0
                    wC[kq] = max(wC[kq], stq + pq)
                    wf[kq] = min(wf[kq], stq)
                end
            end
            for k in 1:qnb
                word[k] = k
            end
            for a in 2:qnb
                keyq = word[a]; bq = a - 1
                while bq >= 1 && (wC[keyq] < wC[word[bq]] || (wC[keyq] == wC[word[bq]] && (qd[keyq] < qd[word[bq]] || (qd[keyq] == qd[word[bq]] && qw[keyq] > qw[word[bq]]))))
                    word[bq+1] = word[bq]
                    bq -= 1
                end
                word[bq+1] = keyq
            end
            costq = 0.0
            for k in word
                tq = wC[k]; skq = -1
                while tq <= qT - 1
                    conf = -1
                    for u in tq:min(tq + qrho[k] - 1, qT - 1)
                        if wu2[u+1] >= qm2
                            conf = u
                            break
                        end
                    end
                    if conf < 0
                        skq = tq
                        break
                    end
                    tq = conf + 1
                end
                skq < 0 && return (Inf, Inf)
                wS[k] = skq
                for u in skq:min(skq + qrho[k] - 1, qT - 1)
                    wu2[u+1] += 1
                end
                costq += qw[k] * max(0.0, skq + qc14[k])
                if wf[k] < typemax(Int)
                    eq = min(skq + qrho[k] - 1, qT - 1)
                    wocc[wf[k]+1] += qbk[k]
                    wocc[eq+2] -= qbk[k]
                end
            end
            violq = 0.0; accq = 0.0
            for t in 1:qT
                accq += wocc[t]
                if accq > qOm + 1e-6
                    violq += accq - qOm
                end
            end
            return (violq, costq)
        end
        local cand = zeros(Int, L)
        local candrel = zeros(Int, qnb)
        function mkins!(a::Int, b::Int, src::Vector{Int})
            if a < b
                for q in 1:(a-1); cand[q] = src[q]; end
                for q in a:(b-1); cand[q] = src[q+1]; end
                cand[b] = src[a]
                for q in (b+1):L; cand[q] = src[q]; end
            else
                for q in 1:(b-1); cand[q] = src[q]; end
                cand[b] = src[a]
                for q in (b+1):a; cand[q] = src[q-1]; end
                for q in (a+1):L; cand[q] = src[q]; end
            end
            return nothing
        end
        isbetter(xa, ca, xb, cb) = (xa < xb - 1e-9) || (xa <= xb + 1e-9 && ca < cb - 1e-9)
        function ls!(cl::Vector{Int}, crel::Vector{Int}, cv::Float64, cc::Float64, rot::Int)
            local improved2, a, vq, cq, r0
            improved2 = true
            while improved2
                improved2 = false
                if cv <= 1e-9 && cc <= 1e-12
                    return (cv, cc)
                end
                for aa in 0:(L-1)
                    a = (aa + rot) % L + 1
                    for b in 1:L
                        b == a && continue
                        mkins!(a, b, cl)
                        vq, cq = sgs!(cand, crel)
                        if isbetter(vq, cq, cv, cc)
                            copyto!(cl, cand); cv = vq; cc = cq; improved2 = true
                            break
                        end
                    end
                    time() > deadline && return (cv, cc)
                end
                for k in 1:qnb
                    isempty(P.jobs[k]) && continue
                    r0 = crel[k]
                    for nr in (0, r0 - 4, r0 - 1, r0 + 1, r0 + 4)
                        (nr < 0 || nr == crel[k] || nr > qT - 1) && continue
                        copyto!(candrel, crel); candrel[k] = nr
                        vq, cq = sgs!(cl, candrel)
                        if isbetter(vq, cq, cv, cc)
                            copyto!(crel, candrel); cv = vq; cc = cq; improved2 = true
                        end
                    end
                end
            end
            return (cv, cc)
        end
        local rs = Ref{UInt64}(0x9E3779B97F4A7C15)
        function rnd(m::Int)
            rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return Int((rs[] >> 33) % UInt64(m)) + 1
        end
        local cl = copy(lst0)
        local crel = copy(rel0)
        local cv0, cc0
        cv0, cc0 = sgs!(cl, crel)
        isfinite(cv0) || return nothing
        cv0, cc0 = ls!(cl, crel, cv0, cc0, 0)
        local bestl = copy(cl)
        local bestrel = copy(crel)
        local bv = cv0
        local bc = cc0
        local basel = copy(cl)
        local baserel = copy(crel)
        local basev = cv0
        local basec = cc0
        local it = 0
        local since = 0
        while time() < deadline && !(bv <= 1e-9 && bc <= 1e-12)
            it += 1
            since += 1
            copyto!(cl, basel); copyto!(crel, baserel)
            nsx = 2 + it % 4
            for q in 1:nsx
                mv = rnd(10)
                if mv <= 6
                    a1x = rnd(L); b1x = rnd(L)
                    if a1x != b1x
                        mkins!(a1x, b1x, cl)
                        copyto!(cl, cand)
                    end
                elseif mv <= 8
                    kk = rnd(qnb)
                    blk = Int[]; rst = Int[]
                    for i in cl
                        if qbof[i] == kk
                            push!(blk, i)
                        else
                            push!(rst, i)
                        end
                    end
                    pos = rnd(length(rst) + 1)
                    nl = vcat(rst[1:(pos-1)], blk, rst[pos:end])
                    copyto!(cl, nl)
                else
                    kk = rnd(qnb)
                    crel[kk] = clamp(crel[kk] + rnd(9) - 5, 0, qT - 1)
                end
            end
            vx, cx = sgs!(cl, crel)
            isfinite(vx) || continue
            vx, cx = ls!(cl, crel, vx, cx, it % L)
            if isbetter(vx, cx, bv, bc)
                copyto!(bestl, cl); copyto!(bestrel, crel); bv = vx; bc = cx; since = 0
            end
            if !isbetter(basev, basec, vx, cx)
                copyto!(basel, cl); copyto!(baserel, crel); basev = vx; basec = cx
            elseif since > 0 && since % 30 == 0
                copyto!(basel, bestl); copyto!(baserel, bestrel); basev = bv; basec = bc
            end
        end
        bv <= 1e-9 || return nothing
        vfx, cfx = sgs!(bestl, bestrel)
        (isfinite(vfx) && vfx <= 1e-9) || return nothing
        fout = [wf[k] == typemax(Int) ? -1 : wf[k] for k in 1:qnb]
        return (cost = cfx, s = copy(ws), S = copy(wS), f = fout, iters = it)
    end

    r1 = decode(P, bestord)
    bestcost = r1.ok ? r1.cost : Inf
    res2 = nothing
    if r1.ok && time() < deadline
        lst0 = Int[]
        for k in bestord, i in P.jobs[k]
            push!(lst0, i)
        end
        inb = falses(P.n)
        for i in lst0
            inb[i] = true
        end
        for i in 1:P.n
            inb[i] || push!(lst0, i)
        end
        res2 = phase2(lst0, copy(r1.rel))
    end
    if res2 !== nothing && res2.cost < bestcost - 1e-9 && res2.cost < zin - 1e-7
        vfin = build(P, (s = res2.s, S = res2.S, f = res2.f))
        if check(P, vfin)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vfin,
                "diagnostics" => Dict{String,Any}("improved" => true, "phase" => 2, "cost" => res2.cost, "input_cost" => zin, "iters" => res2.iters))
        end
    end
    if r1.ok && r1.cost < zin - 1e-7
        vfin1 = build(P, r1)
        if check(P, vfin1)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vfin1,
                "diagnostics" => Dict{String,Any}("improved" => true, "phase" => 1, "cost" => r1.cost, "input_cost" => zin, "evals" => nevals))
        end
    end
    return fallback("no improvement")
end