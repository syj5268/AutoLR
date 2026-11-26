function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    model = lr.original.model
    vnames = String[string(v) for v in lr.original.variable_names]
    vidx = Dict{String,Int}()
    for (j, nm) in enumerate(vnames)
        vidx[nm] = j
    end
    n_ = 0; T_ = 0; nb_ = 0
    for nm in vnames
        parts = split(nm, '_')
        if length(parts) == 3 && (parts[1] == "x" || parts[1] == "y" || parts[1] == "z")
            a = tryparse(Int, parts[2]); c = tryparse(Int, parts[3])
            (a === nothing || c === nothing) && continue
            if parts[1] == "x"
                n_ = max(n_, a)
            else
                nb_ = max(nb_, a)
            end
            T_ = max(T_, c + 1)
        elseif length(parts) == 2 && parts[1] == "Tard"
            a = tryparse(Int, parts[2])
            a === nothing || (nb_ = max(nb_, a))
        end
    end
    n = n_; T = T_; nb = nb_
    p = zeros(Int, n); pc7 = zeros(Int, n); p10 = fill(-1, n)
    rho = zeros(Int, nb); bcap = zeros(Float64, nb); r14 = zeros(Float64, nb); w = zeros(Float64, nb)
    members = [Int[] for _ in 1:nb]
    m1_ = 1; m2_ = 1; om_ = Inf; got11 = false
    chk_sense = Symbol[]; chk_rhs = Float64[]; chk_idx = Vector{Vector{Int}}(); chk_coef = Vector{Vector{Float64}}()
    for (F, S) in list_of_constraint_types(model)
        F == AffExpr || continue
        sstr = string(S)
        sense = occursin("LessThan", sstr) ? :leq : (occursin("GreaterThan", sstr) ? :geq : (occursin("EqualTo", sstr) ? :eq : :other))
        sense == :other && continue
        for cref in all_constraints(model, F, S)
            cn = name(cref)
            parts = split(cn, '_')
            g = isempty(parts) ? "" : String(parts[1])
            (g == "c8" || g == "c9") && continue
            func = constraint_object(cref).func
            rhs = Float64(normalized_rhs(cref)) - Float64(func.constant)
            idxs = Int[]; cfs = Float64[]
            do11 = (g == "c11" && !got11)
            for (v, c) in func.terms
                vn = name(v)
                j = get(vidx, vn, 0)
                j == 0 && continue
                push!(idxs, j); push!(cfs, Float64(c))
                if g == "c7"
                    if startswith(vn, "x_") && endswith(vn, "_0")
                        a = tryparse(Int, split(vn, '_')[2])
                        (a !== nothing && 1 <= a <= n) && (pc7[a] += 1)
                    end
                elseif g == "c12"
                    if startswith(vn, "y_") && endswith(vn, "_0")
                        a = tryparse(Int, split(vn, '_')[2])
                        (a !== nothing && 1 <= a <= nb) && (rho[a] += 1)
                    end
                elseif do11 && startswith(vn, "z_")
                    a = tryparse(Int, split(vn, '_')[2])
                    (a !== nothing && 1 <= a <= nb) && (bcap[a] = Float64(c))
                end
            end
            do11 && (got11 = true)
            if g == "c7"
                m1_ = round(Int, rhs)
            elseif g == "c12"
                m2_ = round(Int, rhs)
            elseif g == "c11"
                om_ = rhs
            elseif g == "c14" && length(parts) >= 2
                a = tryparse(Int, parts[2])
                (a !== nothing && 1 <= a <= nb) && (r14[a] = rhs)
            elseif g == "c10" && length(parts) >= 3
                a = tryparse(Int, parts[2]); bb = tryparse(Int, parts[3])
                if a !== nothing && bb !== nothing && 1 <= a <= nb && 1 <= bb <= n
                    push!(members[a], bb); p10[bb] = round(Int, rhs)
                end
            end
            push!(chk_sense, sense); push!(chk_rhs, rhs); push!(chk_idx, idxs); push!(chk_coef, cfs)
        end
    end
    for i in 1:n
        p[i] = p10[i] >= 0 ? p10[i] : pc7[i]
    end
    for k in 1:nb
        rho[k] = max(rho[k], 1)
        unique!(sort!(members[k]))
    end
    M1 = m1_; M2 = m2_; OM = om_
    for (v, c) in objective_function(model).terms
        vn = name(v)
        if startswith(vn, "Tard_")
            a = tryparse(Int, vn[6:end])
            (a !== nothing && 1 <= a <= nb) && (w[a] = Float64(c))
        end
    end
    dd = [rho[k] - r14[k] for k in 1:nb]

    function decode(order::Vector{Int}, mode::Int, jprio::Vector{Float64})
        u1 = zeros(Int, T); u2 = zeros(Int, T); st = zeros(Float64, T)
        start = fill(-1, n); s = fill(-1, nb); f = fill(-1, nb)
        prev_end = 0
        function fits1(i, ts)
            for t in ts:min(ts + p[i] - 1, T - 1)
                u1[t+1] >= M1 && return false
            end
            return true
        end
        function occ1!(i, ts, dl)
            for t in ts:min(ts + p[i] - 1, T - 1)
                u1[t+1] += dl
            end
        end
        for k in order
            t0 = mode == 2 ? prev_end : 0
            jobs = [i for i in members[k] if start[i] < 0]
            sort!(jobs, by = i -> (-p[i], jprio[i], i))
            nj = length(jobs)
            done = false
            while t0 <= T - 1
                tmp = fill(-1, nj)
                okp = true
                for q in 1:nj
                    i = jobs[q]
                    ts = -1
                    for tt in t0:(T - 1 - p[i])
                        if fits1(i, tt)
                            ts = tt; break
                        end
                    end
                    if ts < 0
                        okp = false; break
                    end
                    tmp[q] = ts; occ1!(i, ts, 1)
                end
                if !okp
                    for q in 1:nj
                        tmp[q] >= 0 && occ1!(jobs[q], tmp[q], -1)
                    end
                    break
                end
                fk = -1; C = 0
                for q in 1:nj
                    fk = fk < 0 ? tmp[q] : min(fk, tmp[q]); C = max(C, tmp[q] + p[jobs[q]])
                end
                for i in members[k]
                    if start[i] >= 0
                        fk = fk < 0 ? start[i] : min(fk, start[i]); C = max(C, start[i] + p[i])
                    end
                end
                sk = -1
                for ss in C:(T - 1)
                    okk = true
                    for t in ss:min(ss + rho[k] - 1, T - 1)
                        if u2[t+1] >= M2
                            okk = false; break
                        end
                    end
                    if okk
                        sk = ss; break
                    end
                end
                if sk < 0
                    for q in 1:nj
                        occ1!(jobs[q], tmp[q], -1)
                    end
                    break
                end
                blocked = -1
                if fk >= 0 && bcap[k] > 0
                    e = min(sk + rho[k] - 1, T - 1)
                    for t in fk:e
                        if st[t+1] + bcap[k] > OM + 1e-7
                            blocked = t
                        end
                    end
                end
                if blocked >= 0
                    for q in 1:nj
                        occ1!(jobs[q], tmp[q], -1)
                    end
                    t0 = max(t0 + 1, blocked + 1)
                    continue
                end
                if mode == 1 && nj > 0
                    for q in 1:nj
                        occ1!(jobs[q], tmp[q], -1)
                    end
                    newt = fill(-1, nj)
                    okj = true
                    for q in 1:nj
                        i = jobs[q]
                        ts = -1
                        for tt in (sk - p[i]):-1:t0
                            if fits1(i, tt)
                                ts = tt; break
                            end
                        end
                        if ts < 0
                            okj = false; break
                        end
                        newt[q] = ts; occ1!(i, ts, 1)
                    end
                    if okj
                        fk2 = -1
                        for q in 1:nj
                            fk2 = fk2 < 0 ? newt[q] : min(fk2, newt[q])
                        end
                        for i in members[k]
                            if start[i] >= 0
                                fk2 = fk2 < 0 ? start[i] : min(fk2, start[i])
                            end
                        end
                        if fk2 >= 0 && bcap[k] > 0
                            for t in fk2:min(sk + rho[k] - 1, T - 1)
                                if st[t+1] + bcap[k] > OM + 1e-7
                                    okj = false; break
                                end
                            end
                        end
                        if okj
                            tmp = newt; fk = fk2
                        end
                    end
                    if !okj
                        for q in 1:nj
                            newt[q] >= 0 && occ1!(jobs[q], newt[q], -1)
                        end
                        for q in 1:nj
                            occ1!(jobs[q], tmp[q], 1)
                        end
                    end
                end
                for q in 1:nj
                    start[jobs[q]] = tmp[q]
                end
                s[k] = sk; f[k] = fk
                for t in sk:min(sk + rho[k] - 1, T - 1)
                    u2[t+1] += 1
                end
                if fk >= 0
                    for t in fk:min(sk + rho[k] - 1, T - 1)
                        st[t+1] += bcap[k]
                    end
                end
                done = true
                break
            end
            done || return nothing
            prev_end = max(prev_end, s[k] + rho[k])
        end
        for i in 1:n
            if start[i] < 0
                ts = -1
                for tt in 0:(T - 1)
                    if fits1(i, tt)
                        ts = tt; break
                    end
                end
                ts < 0 && return nothing
                start[i] = ts; occ1!(i, ts, 1)
            end
        end
        obj = 0.0; comp = 0.0
        for k in 1:nb
            s[k] < 0 && return nothing
            obj += w[k] * max(0.0, s[k] + r14[k]); comp += s[k] + rho[k]
        end
        return (obj, comp, start, s, f)
    end
    better(a, b) = a[1] < b[1] - 1e-9 || (abs(a[1] - b[1]) <= 1e-9 && a[2] < b[2] - 1e-9)
    function build(sol)
        start = sol[3]; s = sol[4]; f = sol[5]
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for i in 1:n
            nm = "x_$(i)_$(start[i])"
            haskey(vals, nm) && (vals[nm] = 1.0)
        end
        for k in 1:nb
            nm = "y_$(k)_$(s[k])"
            haskey(vals, nm) && (vals[nm] = 1.0)
            if f[k] >= 0
                for t in f[k]:(T - 1)
                    nz = "z_$(k)_$(t)"
                    haskey(vals, nz) && (vals[nz] = 1.0)
                end
            end
            nt = "Tard_$(k)"
            haskey(vals, nt) && (vals[nt] = max(0.0, s[k] + r14[k]))
        end
        return vals
    end
    function check(vals)
        xv = [get(vals, nm, 0.0) for nm in vnames]
        for c in eachindex(chk_sense)
            lhs = 0.0
            idx = chk_idx[c]; cf = chk_coef[c]
            for q in eachindex(idx)
                lhs += cf[q] * xv[idx[q]]
            end
            r = chk_rhs[c]; sn = chk_sense[c]
            if sn == :leq
                lhs > r + 1e-6 && return false
            elseif sn == :geq
                lhs < r - 1e-6 && return false
            else
                abs(lhs - r) > 1e-6 && return false
            end
        end
        return true
    end

    function todict(x)
        out = Dict{String,Float64}()
        if x isa AbstractDict
            for (kk, vv) in x
                try
                    out[string(kk)] = Float64(vv)
                catch
                end
            end
        end
        return out
    end
    function expectations(vals)
        Es = fill(NaN, nb); Ex = fill(NaN, n)
        for k in 1:nb
            num = 0.0; den = 0.0
            for t in 0:(T - 1)
                v = get(vals, "y_$(k)_$(t)", 0.0)
                if v > 1e-9
                    num += t * v; den += v
                end
            end
            den > 1e-6 && (Es[k] = num / den)
        end
        for i in 1:n
            num = 0.0; den = 0.0
            for t in 0:(T - 1)
                v = get(vals, "x_$(i)_$(t)", 0.0)
                if v > 1e-9
                    num += t * v; den += v
                end
            end
            den > 1e-6 && (Ex[i] = num / den)
        end
        return Es, Ex
    end
    function make_order(Es, Ex)
        Ef = fill(Float64(T), nb)
        for k in 1:nb
            for i in members[k]
                isnan(Ex[i]) || (Ef[k] = min(Ef[k], Ex[i]))
            end
        end
        key = [isnan(Es[k]) ? Float64(T) + dd[k] : Es[k] for k in 1:nb]
        return sort(collect(1:nb), by = k -> (round(key[k], digits=6), round(Ef[k], digits=6), -w[k] / max(dd[k], 1.0), k))
    end

    srcs = Tuple{String,Dict{String,Float64}}[]
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        push!(srcs, ("aggregate", todict(get(ap, "variables", nothing))))
    end
    push!(srcs, ("raw_variables", todict(get(raw_data, "variables", nothing))))
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector && !isempty(its)
        for q in length(its):-1:max(1, length(its) - 2)
            it = its[q]
            it isa AbstractDict || continue
            push!(srcs, ("iterate_$(q)", todict(get(it, "variables", nothing))))
        end
    end
    cands = Tuple{String,Vector{Int},Vector{Float64}}[]
    defjp = Float64[Float64(T) for _ in 1:n]
    for (lab, src) in srcs
        isempty(src) && continue
        Es, Ex = expectations(src)
        count(!isnan, Es) == 0 && continue
        jp = [isnan(Ex[i]) ? Float64(T) : Ex[i] for i in 1:n]
        isempty(cands) && (defjp = jp)
        push!(cands, (lab, make_order(Es, Ex), jp))
    end
    push!(cands, ("edd", sort(collect(1:nb), by = k -> (dd[k], -w[k], k)), defjp))
    for modeset in ((0, 1), (2,))
        for (lab, ord, jp) in cands
            best = nothing; bm = -1
            for mode in modeset
                r = decode(ord, mode, jp)
                r === nothing && continue
                if best === nothing || better(r, best)
                    best = r; bm = mode
                end
            end
            if best !== nothing
                vals = build(best)
                if check(vals)
                    return Dict{String,Any}("method" => "agent_generated", "variables" => vals,
                        "diagnostics" => Dict{String,Any}("source" => lab, "mode" => bm, "obj" => best[1], "time" => time() - tstart))
                end
            end
        end
    end
    raw = todict(get(raw_data, "variables", nothing))
    vals = Dict{String,Float64}()
    for nm in vnames
        vals[nm] = get(raw, nm, 0.0)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("source" => "none"))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = 20.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    catch
    end
    deadline = tstart + 0.8 * budget - 0.3
    fs = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fs[string(kk)] = Float64(vv)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fs, "diagnostics" => Dict{String,Any}("improved" => false))
    try
    model = lr.original.model
    vnames = String[string(v) for v in lr.original.variable_names]
    vidx = Dict{String,Int}()
    for (j, nm) in enumerate(vnames)
        vidx[nm] = j
    end
    n_ = 0; T_ = 0; nb_ = 0
    for nm in vnames
        parts = split(nm, '_')
        if length(parts) == 3 && (parts[1] == "x" || parts[1] == "y" || parts[1] == "z")
            a = tryparse(Int, parts[2]); c = tryparse(Int, parts[3])
            (a === nothing || c === nothing) && continue
            if parts[1] == "x"
                n_ = max(n_, a)
            else
                nb_ = max(nb_, a)
            end
            T_ = max(T_, c + 1)
        elseif length(parts) == 2 && parts[1] == "Tard"
            a = tryparse(Int, parts[2])
            a === nothing || (nb_ = max(nb_, a))
        end
    end
    n = n_; T = T_; nb = nb_
    p = zeros(Int, n); pc7 = zeros(Int, n); p10 = fill(-1, n)
    rho = zeros(Int, nb); bcap = zeros(Float64, nb); r14 = zeros(Float64, nb); w = zeros(Float64, nb)
    members = [Int[] for _ in 1:nb]
    m1_ = 1; m2_ = 1; om_ = Inf; got11 = false
    chk_sense = Symbol[]; chk_rhs = Float64[]; chk_idx = Vector{Vector{Int}}(); chk_coef = Vector{Vector{Float64}}()
    for (F, S) in list_of_constraint_types(model)
        F == AffExpr || continue
        sstr = string(S)
        sense = occursin("LessThan", sstr) ? :leq : (occursin("GreaterThan", sstr) ? :geq : (occursin("EqualTo", sstr) ? :eq : :other))
        sense == :other && continue
        for cref in all_constraints(model, F, S)
            cn = name(cref)
            parts = split(cn, '_')
            g = isempty(parts) ? "" : String(parts[1])
            (g == "c8" || g == "c9") && continue
            func = constraint_object(cref).func
            rhs = Float64(normalized_rhs(cref)) - Float64(func.constant)
            idxs = Int[]; cfs = Float64[]
            do11 = (g == "c11" && !got11)
            for (v, c) in func.terms
                vn = name(v)
                j = get(vidx, vn, 0)
                j == 0 && continue
                push!(idxs, j); push!(cfs, Float64(c))
                if g == "c7"
                    if startswith(vn, "x_") && endswith(vn, "_0")
                        a = tryparse(Int, split(vn, '_')[2])
                        (a !== nothing && 1 <= a <= n) && (pc7[a] += 1)
                    end
                elseif g == "c12"
                    if startswith(vn, "y_") && endswith(vn, "_0")
                        a = tryparse(Int, split(vn, '_')[2])
                        (a !== nothing && 1 <= a <= nb) && (rho[a] += 1)
                    end
                elseif do11 && startswith(vn, "z_")
                    a = tryparse(Int, split(vn, '_')[2])
                    (a !== nothing && 1 <= a <= nb) && (bcap[a] = Float64(c))
                end
            end
            do11 && (got11 = true)
            if g == "c7"
                m1_ = round(Int, rhs)
            elseif g == "c12"
                m2_ = round(Int, rhs)
            elseif g == "c11"
                om_ = rhs
            elseif g == "c14" && length(parts) >= 2
                a = tryparse(Int, parts[2])
                (a !== nothing && 1 <= a <= nb) && (r14[a] = rhs)
            elseif g == "c10" && length(parts) >= 3
                a = tryparse(Int, parts[2]); bb = tryparse(Int, parts[3])
                if a !== nothing && bb !== nothing && 1 <= a <= nb && 1 <= bb <= n
                    push!(members[a], bb); p10[bb] = round(Int, rhs)
                end
            end
            push!(chk_sense, sense); push!(chk_rhs, rhs); push!(chk_idx, idxs); push!(chk_coef, cfs)
        end
    end
    for i in 1:n
        p[i] = p10[i] >= 0 ? p10[i] : pc7[i]
    end
    for k in 1:nb
        rho[k] = max(rho[k], 1)
        unique!(sort!(members[k]))
    end
    M1 = m1_; M2 = m2_; OM = om_
    objf = objective_function(model)
    for (v, c) in objf.terms
        vn = name(v)
        if startswith(vn, "Tard_")
            a = tryparse(Int, vn[6:end])
            (a !== nothing && 1 <= a <= nb) && (w[a] = Float64(c))
        end
    end
    dd = [rho[k] - r14[k] for k in 1:nb]

    function decode(order::Vector{Int}, mode::Int, jprio::Vector{Float64})
        u1 = zeros(Int, T); u2 = zeros(Int, T); st = zeros(Float64, T)
        start = fill(-1, n); s = fill(-1, nb); f = fill(-1, nb)
        prev_end = 0
        function fits1(i, ts)
            for t in ts:min(ts + p[i] - 1, T - 1)
                u1[t+1] >= M1 && return false
            end
            return true
        end
        function occ1!(i, ts, dl)
            for t in ts:min(ts + p[i] - 1, T - 1)
                u1[t+1] += dl
            end
        end
        for k in order
            t0 = mode == 2 ? prev_end : 0
            jobs = [i for i in members[k] if start[i] < 0]
            sort!(jobs, by = i -> (-p[i], jprio[i], i))
            nj = length(jobs)
            done = false
            while t0 <= T - 1
                tmp = fill(-1, nj)
                okp = true
                for q in 1:nj
                    i = jobs[q]
                    ts = -1
                    for tt in t0:(T - 1 - p[i])
                        if fits1(i, tt)
                            ts = tt; break
                        end
                    end
                    if ts < 0
                        okp = false; break
                    end
                    tmp[q] = ts; occ1!(i, ts, 1)
                end
                if !okp
                    for q in 1:nj
                        tmp[q] >= 0 && occ1!(jobs[q], tmp[q], -1)
                    end
                    break
                end
                fk = -1; C = 0
                for q in 1:nj
                    fk = fk < 0 ? tmp[q] : min(fk, tmp[q]); C = max(C, tmp[q] + p[jobs[q]])
                end
                for i in members[k]
                    if start[i] >= 0
                        fk = fk < 0 ? start[i] : min(fk, start[i]); C = max(C, start[i] + p[i])
                    end
                end
                sk = -1
                for ss in C:(T - 1)
                    okk = true
                    for t in ss:min(ss + rho[k] - 1, T - 1)
                        if u2[t+1] >= M2
                            okk = false; break
                        end
                    end
                    if okk
                        sk = ss; break
                    end
                end
                if sk < 0
                    for q in 1:nj
                        occ1!(jobs[q], tmp[q], -1)
                    end
                    break
                end
                blocked = -1
                if fk >= 0 && bcap[k] > 0
                    e = min(sk + rho[k] - 1, T - 1)
                    for t in fk:e
                        if st[t+1] + bcap[k] > OM + 1e-7
                            blocked = t
                        end
                    end
                end
                if blocked >= 0
                    for q in 1:nj
                        occ1!(jobs[q], tmp[q], -1)
                    end
                    t0 = max(t0 + 1, blocked + 1)
                    continue
                end
                if mode == 1 && nj > 0
                    for q in 1:nj
                        occ1!(jobs[q], tmp[q], -1)
                    end
                    newt = fill(-1, nj)
                    okj = true
                    for q in 1:nj
                        i = jobs[q]
                        ts = -1
                        for tt in (sk - p[i]):-1:t0
                            if fits1(i, tt)
                                ts = tt; break
                            end
                        end
                        if ts < 0
                            okj = false; break
                        end
                        newt[q] = ts; occ1!(i, ts, 1)
                    end
                    if okj
                        fk2 = -1
                        for q in 1:nj
                            fk2 = fk2 < 0 ? newt[q] : min(fk2, newt[q])
                        end
                        for i in members[k]
                            if start[i] >= 0
                                fk2 = fk2 < 0 ? start[i] : min(fk2, start[i])
                            end
                        end
                        if fk2 >= 0 && bcap[k] > 0
                            for t in fk2:min(sk + rho[k] - 1, T - 1)
                                if st[t+1] + bcap[k] > OM + 1e-7
                                    okj = false; break
                                end
                            end
                        end
                        if okj
                            tmp = newt; fk = fk2
                        end
                    end
                    if !okj
                        for q in 1:nj
                            newt[q] >= 0 && occ1!(jobs[q], newt[q], -1)
                        end
                        for q in 1:nj
                            occ1!(jobs[q], tmp[q], 1)
                        end
                    end
                end
                for q in 1:nj
                    start[jobs[q]] = tmp[q]
                end
                s[k] = sk; f[k] = fk
                for t in sk:min(sk + rho[k] - 1, T - 1)
                    u2[t+1] += 1
                end
                if fk >= 0
                    for t in fk:min(sk + rho[k] - 1, T - 1)
                        st[t+1] += bcap[k]
                    end
                end
                done = true
                break
            end
            done || return nothing
            prev_end = max(prev_end, s[k] + rho[k])
        end
        for i in 1:n
            if start[i] < 0
                ts = -1
                for tt in 0:(T - 1)
                    if fits1(i, tt)
                        ts = tt; break
                    end
                end
                ts < 0 && return nothing
                start[i] = ts; occ1!(i, ts, 1)
            end
        end
        obj = 0.0; comp = 0.0
        for k in 1:nb
            s[k] < 0 && return nothing
            obj += w[k] * max(0.0, s[k] + r14[k]); comp += s[k] + rho[k]
        end
        return (obj, comp, start, s, f)
    end
    better(a, b) = a[1] < b[1] - 1e-9 || (abs(a[1] - b[1]) <= 1e-9 && a[2] < b[2] - 1e-9)
    function build(sol)
        start = sol[3]; s = sol[4]; f = sol[5]
        vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        for i in 1:n
            nm = "x_$(i)_$(start[i])"
            haskey(vals, nm) && (vals[nm] = 1.0)
        end
        for k in 1:nb
            nm = "y_$(k)_$(s[k])"
            haskey(vals, nm) && (vals[nm] = 1.0)
            if f[k] >= 0
                for t in f[k]:(T - 1)
                    nz = "z_$(k)_$(t)"
                    haskey(vals, nz) && (vals[nz] = 1.0)
                end
            end
            nt = "Tard_$(k)"
            haskey(vals, nt) && (vals[nt] = max(0.0, s[k] + r14[k]))
        end
        return vals
    end
    function check(vals)
        xv = [get(vals, nm, 0.0) for nm in vnames]
        for c in eachindex(chk_sense)
            lhs = 0.0
            idx = chk_idx[c]; cf = chk_coef[c]
            for q in eachindex(idx)
                lhs += cf[q] * xv[idx[q]]
            end
            r = chk_rhs[c]; sn = chk_sense[c]
            if sn == :leq
                lhs > r + 1e-6 && return false
            elseif sn == :geq
                lhs < r - 1e-6 && return false
            else
                abs(lhs - r) > 1e-6 && return false
            end
        end
        return true
    end

    base_obj = Float64(objf.constant)
    for (v, c) in objf.terms
        base_obj += Float64(c) * get(fs, name(v), 0.0)
    end
    sfs = fill(Float64(T), nb)
    for k in 1:nb
        for t in 0:(T - 1)
            if get(fs, "y_$(k)_$(t)", 0.0) > 0.5
                sfs[k] = t; break
            end
        end
    end
    jp = fill(Float64(T), n)
    for i in 1:n
        for t in 0:(T - 1)
            if get(fs, "x_$(i)_$(t)", 0.0) > 0.5
                jp[i] = t; break
            end
        end
    end
    function evalo(ord)
        r0 = decode(ord, 0, jp)
        r1 = decode(ord, 1, jp)
        r0 === nothing && return r1
        r1 === nothing && return r0
        return better(r1, r0) ? r1 : r0
    end
    function lsearch(ord0, sc0)
        cur = copy(ord0); cursc = sc0
        while time() < deadline
            imp = false
            for i in 1:nb-1
                time() > deadline && break
                cand = copy(cur); cand[i], cand[i+1] = cand[i+1], cand[i]
                r = evalo(cand)
                if r !== nothing && better(r, cursc)
                    cur = cand; cursc = r; imp = true; break
                end
            end
            if !imp
                for i in 1:nb-1, j in (i+2):nb
                    time() > deadline && break
                    cand = copy(cur); cand[i], cand[j] = cand[j], cand[i]
                    r = evalo(cand)
                    if r !== nothing && better(r, cursc)
                        cur = cand; cursc = r; imp = true; break
                    end
                end
            end
            if !imp
                for i in 1:nb, j in 1:nb
                    (i == j || abs(i - j) == 1) && continue
                    time() > deadline && break
                    cand = copy(cur); xx = cand[i]; deleteat!(cand, i); insert!(cand, j, xx)
                    r = evalo(cand)
                    if r !== nothing && better(r, cursc)
                        cur = cand; cursc = r; imp = true; break
                    end
                end
            end
            imp || break
        end
        return cur, cursc
    end
    starts = Vector{Vector{Int}}()
    push!(starts, sort(collect(1:nb), by = k -> (sfs[k], k)))
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict && get(ap, "variables", nothing) isa AbstractDict
        av = ap["variables"]
        Es = fill(Float64(T), nb)
        for k in 1:nb
            num = 0.0; den = 0.0
            for t in 0:(T - 1)
                v = 0.0
                try
                    v = Float64(get(av, "y_$(k)_$(t)", 0.0))
                catch
                end
                if v > 1e-9
                    num += t * v; den += v
                end
            end
            den > 1e-6 && (Es[k] = num / den)
        end
        push!(starts, sort(collect(1:nb), by = k -> (Es[k], -w[k] / max(dd[k], 1.0), k)))
    end
    push!(starts, sort(collect(1:nb), by = k -> (dd[k], -w[k], k)))
    push!(starts, sort(collect(1:nb), by = k -> (dd[k] - rho[k], -w[k], k)))
    push!(starts, sort(collect(1:nb), by = k -> (-w[k] / max(dd[k], 1.0), k)))
    best = nothing; bestord = Int[]
    nls = 0
    for ord in starts
        time() > deadline && break
        r = evalo(ord)
        r === nothing && continue
        o2, r2 = lsearch(ord, r)
        nls += 1
        if best === nothing || better(r2, best)
            best = r2; bestord = o2
        end
    end
    nperm = 0
    if nb <= 8 && nb >= 2 && time() < deadline
        a = collect(1:nb)
        while true
            time() > deadline && break
            r = evalo(a)
            nperm += 1
            if r !== nothing && (best === nothing || better(r, best))
                best = r; bestord = copy(a)
            end
            i = nb - 1
            while i >= 1 && a[i] >= a[i+1]
                i -= 1
            end
            i < 1 && break
            j = nb
            while a[j] <= a[i]
                j -= 1
            end
            a[i], a[j] = a[j], a[i]
            reverse!(a, i + 1, nb)
        end
    end

    # ---------------- phase 2: job-level iterated local search (penalized storage) ----------------
    bof = zeros(Int, n)
    for k in 1:nb
        for i in members[k]
            bof[i] = k
        end
    end
    function sgs(list::Vector{Int})
        u1 = zeros(Int, T)
        start = fill(-1, n)
        ssum = 0.0
        for i in list
            ts = -1; tt = 0; lim = T - 1 - p[i]
            while tt <= lim
                ok = true
                for t in tt:(tt + p[i] - 1)
                    if u1[t+1] >= M1
                        ok = false; tt = t + 1; break
                    end
                end
                if ok
                    ts = tt; break
                end
            end
            ts < 0 && return nothing
            start[i] = ts; ssum += ts
            for t in ts:(ts + p[i] - 1)
                u1[t+1] += 1
            end
        end
        C = zeros(Int, nb)
        for i in 1:n
            k = bof[i]
            if k > 0
                C[k] = max(C[k], start[i] + p[i])
            end
        end
        bord = sort(collect(1:nb), by = k -> (C[k], -w[k] / max(rho[k], 1), k))
        u2 = zeros(Int, T); s = fill(-1, nb)
        for k in bord
            ss = C[k]; fnd = -1
            while ss <= T - 1
                ok = true
                for t in ss:min(ss + rho[k] - 1, T - 1)
                    if u2[t+1] >= M2
                        ok = false; ss = t + 1; break
                    end
                end
                if ok
                    fnd = ss; break
                end
            end
            fnd < 0 && return nothing
            s[k] = fnd
            for t in fnd:min(fnd + rho[k] - 1, T - 1)
                u2[t+1] += 1
            end
        end
        ordj = sort(collect(1:n), by = i -> (-start[i], i))
        for i in ordj
            k = bof[i]
            k == 0 && continue
            for t in start[i]:(start[i] + p[i] - 1)
                u1[t+1] -= 1
            end
            hi = min(s[k] - p[i], T - 1 - p[i])
            ts = start[i]
            tt = hi
            while tt > start[i]
                ok = true
                for t in tt:(tt + p[i] - 1)
                    if u1[t+1] >= M1
                        ok = false; break
                    end
                end
                if ok
                    ts = tt; break
                end
                tt -= 1
            end
            start[i] = ts
            for t in ts:(ts + p[i] - 1)
                u1[t+1] += 1
            end
        end
        f = fill(-1, nb)
        for i in 1:n
            k = bof[i]
            if k > 0
                f[k] = f[k] < 0 ? start[i] : min(f[k], start[i])
            end
        end
        st = zeros(Float64, T)
        for k in 1:nb
            (f[k] >= 0 && bcap[k] > 0) || continue
            for t in f[k]:min(s[k] + rho[k] - 1, T - 1)
                st[t+1] += bcap[k]
            end
        end
        ov = 0.0
        for t in 1:T
            if st[t] > OM + 1e-7
                ov += st[t] - OM
            end
        end
        obj = 0.0; sec = 0.0
        for k in 1:nb
            obj += w[k] * max(0.0, s[k] + r14[k]); sec += w[k] * s[k]
        end
        pen = ov > 0 ? 1e9 + 1e6 * ov + obj : obj
        return (pen, sec + 1e-3 * ssum, start, s, f)
    end
    seed = UInt64(0x9E3779B97F4A7C15)
    function rnd(m::Int)
        seed = seed * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((seed >> 33) % UInt64(max(m, 1))) + 1
    end
    p2n = 0
    function ls2(cur0::Vector{Int}, cs0)
        cur = cur0; cursc = cs0
        improved = true
        while improved && time() < deadline
            improved = false
            for a in 1:n
                time() > deadline && break
                for bpos in 1:n
                    bpos == a && continue
                    cand = copy(cur); xx = cand[a]; deleteat!(cand, a); insert!(cand, bpos, xx)
                    r = sgs(cand); p2n += 1
                    if r !== nothing && better(r, cursc)
                        cur = cand; cursc = r; improved = true; break
                    end
                end
            end
        end
        return cur, cursc
    end
    mkl(stv) = sort(collect(1:n), by = i -> (Float64(stv[i]), -p[i], i))
    lists = Vector{Vector{Int}}()
    best !== nothing && push!(lists, mkl(best[3]))
    push!(lists, mkl(jp))
    if ap isa AbstractDict && get(ap, "variables", nothing) isa AbstractDict
        av2 = ap["variables"]
        ex = fill(Float64(T), n)
        for i in 1:n
            num = 0.0; den = 0.0
            for t in 0:(T - 1)
                v = 0.0
                try
                    v = Float64(get(av2, "x_$(i)_$(t)", 0.0))
                catch
                end
                if v > 1e-9
                    num += t * v; den += v
                end
            end
            den > 1e-6 && (ex[i] = num / den)
        end
        push!(lists, mkl(ex))
    end
    p2best = nothing; p2list = Int[]
    nils = 0
    if n >= 2
        for L in lists
            time() > deadline && break
            r = sgs(L)
            r === nothing && continue
            c, cs = ls2(L, r)
            if p2best === nothing || better(cs, p2best)
                p2best = cs; p2list = copy(c)
            end
        end
        if p2best !== nothing
            cur = copy(p2list)
            W = 8
            while time() < deadline
                cand = copy(cur)
                if rnd(4) == 1 && nb >= 1
                    kk = rnd(nb)
                    sh = rnd(2 * W + 1) - W - 1
                    js = [i for i in cand if bof[i] == kk]
                    for i in js
                        a = findfirst(==(i), cand)
                        a === nothing && continue
                        bpos = clamp(a + sh, 1, n)
                        deleteat!(cand, a); insert!(cand, bpos, i)
                    end
                else
                    np = 1 + rnd(3)
                    for _ in 1:np
                        a = rnd(n)
                        bpos = rnd(2) == 1 ? clamp(a + rnd(2 * W + 1) - W - 1, 1, n) : rnd(n)
                        xx = cand[a]; deleteat!(cand, a); insert!(cand, bpos, xx)
                    end
                end
                r = sgs(cand)
                r === nothing && continue
                c, cs = ls2(cand, r)
                nils += 1
                if better(cs, p2best)
                    p2best = cs; p2list = copy(c)
                end
                thr = p2best[1] < 1e9 ? p2best[1] * 1.02 + 1e-9 : p2best[1] + 1e-9
                if cs[1] <= thr
                    cur = c
                else
                    cur = copy(p2list)
                end
            end
        end
    end

    finals = Any[]
    best !== nothing && push!(finals, best)
    (p2best !== nothing && p2best[1] < 1e9) && push!(finals, p2best)
    sort!(finals, by = c -> c[1])
    for c in finals
        c[1] < base_obj - 1e-9 || continue
        vals = build(c)
        if check(vals)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vals,
                "diagnostics" => Dict{String,Any}("improved" => true, "obj" => c[1], "base_obj" => base_obj, "n_ls" => nls, "n_perm" => nperm, "p2_evals" => p2n, "n_ils" => nils, "p2_obj" => (p2best === nothing ? -1.0 : p2best[1])))
        end
    end
    return fallback
    catch
        return fallback
    end
end