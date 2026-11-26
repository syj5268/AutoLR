function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    T0 = time()
    BUDGET = 30.0
    if haskey(primal_cfg, "max_runtime_sec")
        try
            BUDGET = Float64(primal_cfg["max_runtime_sec"])
        catch
            BUDGET = 30.0
        end
    end
    DEADLINE = T0 + max(0.2, 0.3 * BUDGET)
    model = lr.original.model
    vnames = lr.original.variable_names
    SGN = lr.original.objective_sense == :Min ? -1.0 : 1.0
    function pname(nm::AbstractString)::NTuple{4,Int}
        local parts = split(nm, '_')
        local np = length(parts)
        (np == 3 || np == 4) || return (0, 0, 0, 0)
        local tp = parts[1]
        local code = tp == "x" ? 1 : (tp == "y" ? 2 : (tp == "z" ? 3 : (tp == "w" ? 4 : 0)))
        code == 0 && return (0, 0, 0, 0)
        if code == 2
            np == 3 || return (0, 0, 0, 0)
        else
            np == 4 || return (0, 0, 0, 0)
        end
        local a = tryparse(Int, parts[2])
        local b = tryparse(Int, parts[3])
        (a === nothing || b === nothing) && return (0, 0, 0, 0)
        local c3 = 0
        if np == 4
            local cc = tryparse(Int, parts[4])
            cc === nothing && return (0, 0, 0, 0)
            c3 = cc + 1
        end
        return (code, a + 1, b + 1, c3)
    end
    vinfo = NTuple{4,Int}[pname(String(nm)) for nm in vnames]
    function getdims()
        local a = 0; local b = 0; local c = 0
        for t in vinfo
            if t[1] == 1
                a = max(a, t[2], t[3]); b = max(b, t[4])
            elseif t[1] == 2
                a = max(a, t[2], t[3])
            elseif t[1] >= 3
                a = max(a, t[2]); b = max(b, t[3]); c = max(c, t[4])
            end
        end
        return (a, b, c)
    end
    DIMS = getdims()
    nI = DIMS[1]; nP = max(DIMS[2], 1); nK = max(DIMS[3], 1)
    if nI == 0
        return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(nm) => 0.0 for nm in vnames), "diagnostics" => Dict{String,Any}("error" => "no_dims"))
    end
    vmap = Dict{VariableRef,NTuple{4,Int}}()
    for v in all_variables(model)
        vmap[v] = pname(name(v))
    end
    cx = zeros(nI, nI, nP); cy = zeros(nI, nI); cz = zeros(nI, nP, nK); cw = zeros(nI, nP, nK)
    OBJF = objective_function(model)
    OBJC = SGN * Float64(OBJF.constant)
    for (v, coef) in OBJF.terms
        t = get(vmap, v, (0, 0, 0, 0))
        cf = SGN * Float64(coef)
        if t[1] == 1
            cx[t[2], t[3], t[4]] += cf
        elseif t[1] == 2
            cy[t[2], t[3]] += cf
        elseif t[1] == 3
            cz[t[2], t[3], t[4]] += cf
        elseif t[1] == 4
            cw[t[2], t[3], t[4]] += cf
        end
    end
    sA = zeros(nI, nP, nK)
    capw = fill(-1.0, nI, nP)
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            cn = name(cref)
            isd = startswith(cn, "c4d_") || startswith(cn, "c4b_")
            isf = startswith(cn, "c4f_")
            (isd || isf) || continue
            fn = constraint_object(cref).func
            if isd
                kk = 0
                for (v, coef) in fn.terms
                    tt = get(vmap, v, (0, 0, 0, 0))
                    if tt[1] == 3 || tt[1] == 4
                        kk = tt[4]
                    end
                end
                kk == 0 && continue
                for (v, coef) in fn.terms
                    tt = get(vmap, v, (0, 0, 0, 0))
                    if tt[1] == 1
                        sA[tt[2], tt[4], kk] = abs(Float64(coef))
                    end
                end
            else
                for (v, coef) in fn.terms
                    tt = get(vmap, v, (0, 0, 0, 0))
                    if tt[1] == 1 && tt[2] != tt[3]
                        capw[tt[2], tt[4]] = abs(Float64(coef))
                    end
                end
            end
        end
    end
    rhsd = Dict{String,Float64}()
    for rec in lr.original.constraint_data
        rhsd[String(rec.name)] = Float64(rec.rhs)
    end
    dm = fill(Inf, nI, nP, nK)
    for i in 1:nI, p in 1:nP, k in 1:nK
        key = string("c4c_", i - 1, "_", p - 1, "_", k - 1)
        if haskey(rhsd, key)
            dm[i, p, k] = max(0.0, rhsd[key])
        end
    end
    Acap = fill(Inf, nI)
    Bl = fill(nI, nI)
    for i in 1:nI
        ka = string("c4f_", i - 1)
        haskey(rhsd, ka) && (Acap[i] = rhsd[ka])
        kb = string("c4g_", i - 1)
        haskey(rhsd, kb) && (Bl[i] = max(0, Int(floor(rhsd[kb] + 1e-9))))
    end
    for i in 1:nI, p in 1:nP
        if capw[i, p] < 0.0
            capw[i, p] = sum(sA[i, p, k] for k in 1:nK)
        end
    end
    dest = zeros(Int, nI, nP); W = zeros(nI, nP, nK); lc = zeros(Int, nI, nI); nl = zeros(Int, nI); used = zeros(nI)
    keepD = [i for i in 1:nI, p in 1:nP]
    function setfromdest!(D::Matrix{Int})
        fill!(W, 0.0); fill!(lc, 0); fill!(nl, 0); fill!(used, 0.0)
        for i in 1:nI, p in 1:nP
            local j = D[i, p]
            dest[i, p] = j
            for k in 1:nK
                W[j, p, k] += sA[i, p, k]
            end
            if j != i
                if lc[i, j] == 0
                    nl[i] += 1
                end
                lc[i, j] += 1
                used[i] += capw[i, p]
            end
        end
        return nothing
    end
    function dcell(j::Int, p::Int, i::Int, sg::Float64)::Float64
        local tot = 0.0
        @inbounds for k in 1:nK
            local sv = sA[i, p, k]
            sv == 0.0 && continue
            local wo = W[j, p, k]
            local wn = wo + sg * sv
            tot += cw[j, p, k] * (sg * sv)
            local czv = cz[j, p, k]
            if czv > 0.0
                local dd = dm[j, p, k]
                tot += czv * (min(dd, wn) - min(dd, wo))
            end
        end
        return tot
    end
    function gain(i::Int, p::Int, b::Int)::Float64
        local a = dest[i, p]
        a == b && return 0.0
        local g = dcell(b, p, i, 1.0) + dcell(a, p, i, -1.0) + cx[i, b, p] - cx[i, a, p]
        if b != i && lc[i, b] == 0
            g += cy[i, b]
        end
        if a != i && lc[i, a] == 1
            g -= cy[i, a]
        end
        return g
    end
    function canmove(i::Int, p::Int, b::Int)::Bool
        local a = dest[i, p]
        a == b && return true
        local nu = used[i] - (a != i ? capw[i, p] : 0.0) + (b != i ? capw[i, p] : 0.0)
        nu > Acap[i] + 1e-7 && return false
        if b != i && lc[i, b] == 0
            local nn = nl[i] - ((a != i && lc[i, a] == 1) ? 1 : 0) + 1
            nn > Bl[i] && return false
        end
        return true
    end
    function applymove!(i::Int, p::Int, b::Int)
        local a = dest[i, p]
        a == b && return nothing
        for k in 1:nK
            local sv = sA[i, p, k]
            W[a, p, k] -= sv
            W[b, p, k] += sv
        end
        if a != i
            lc[i, a] -= 1
            if lc[i, a] == 0
                nl[i] -= 1
            end
            used[i] -= capw[i, p]
        end
        if b != i
            if lc[i, b] == 0
                nl[i] += 1
            end
            lc[i, b] += 1
            used[i] += capw[i, p]
        end
        dest[i, p] = b
        return nothing
    end
    function totalobj()::Float64
        local o = OBJC
        for j in 1:nI, p in 1:nP, k in 1:nK
            local wv = W[j, p, k]
            o += cw[j, p, k] * wv
            if cz[j, p, k] > 0.0
                o += cz[j, p, k] * min(dm[j, p, k], wv)
            end
        end
        for i in 1:nI, p in 1:nP
            o += cx[i, dest[i, p], p]
        end
        for i in 1:nI, j in 1:nI
            if i != j && lc[i, j] > 0
                o += cy[i, j]
            end
        end
        return o
    end
    function buildvars()::Dict{String,Float64}
        local vals = Dict{String,Float64}()
        for idx in 1:length(vnames)
            local t = vinfo[idx]
            local v = 0.0
            if t[1] == 1
                v = dest[t[2], t[4]] == t[3] ? 1.0 : 0.0
            elseif t[1] == 2
                v = (t[2] != t[3] && lc[t[2], t[3]] > 0) ? 1.0 : 0.0
            elseif t[1] == 3
                v = cz[t[2], t[3], t[4]] > 0.0 ? min(dm[t[2], t[3], t[4]], W[t[2], t[3], t[4]]) : 0.0
            elseif t[1] == 4
                v = W[t[2], t[3], t[4]]
            end
            vals[String(vnames[idx])] = v
        end
        return vals
    end
    lam = zeros(nI)
    mu = zeros(nI, nI, nP)
    duals = get(raw_data, "dual_variables", nothing)
    if duals !== nothing
        try
            for (kq, rec) in enumerate(lr.relaxed_data)
                kq > length(duals) && break
                dv = duals[kq]
                dv === nothing && continue
                val = Float64(dv)
                prts = split(String(rec.name), '_')
                if prts[1] == "c4f" && length(prts) == 2
                    ii = tryparse(Int, prts[2])
                    if ii !== nothing && 1 <= ii + 1 <= nI
                        lam[ii + 1] = max(0.0, val)
                    end
                elseif prts[1] == "c4h" && length(prts) == 4
                    ia = tryparse(Int, prts[2]); ib = tryparse(Int, prts[3]); ic = tryparse(Int, prts[4])
                    if ia !== nothing && ib !== nothing && ic !== nothing && 1 <= ia + 1 <= nI && 1 <= ib + 1 <= nI && 1 <= ic + 1 <= nP
                        mu[ia + 1, ib + 1, ic + 1] = max(0.0, val)
                    end
                end
            end
        catch
        end
    end
    agg = zeros(nI, nI, nP)
    function loadx!(src)
        try
            for (nmv, val) in src
                local tq = pname(String(nmv))
                if tq[1] == 1 && tq[2] != tq[3] && tq[2] <= nI && tq[3] <= nI && tq[4] <= nP
                    agg[tq[2], tq[3], tq[4]] = Float64(val)
                end
            end
        catch
        end
        return nothing
    end
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        av = get(ap, "variables", nothing)
        if av isa AbstractDict
            loadx!(av)
        end
    end
    if sum(agg) <= 0.0
        rv = get(raw_data, "variables", nothing)
        if rv isa AbstractDict
            loadx!(rv)
        end
    end
    gmus = 0.0; gmun = 0
    for v in mu
        if v > 0.0
            gmus += v; gmun += 1
        end
    end
    gmu = gmun > 0 ? gmus / gmun : 0.0
    bonus = zeros(nI, nI)
    for i in 1:nI, j in 1:nI
        i == j && continue
        ms = 0.0; mb = 0.0
        for p in 1:nP
            ms += agg[i, j, p]; mb += mu[i, j, p]
        end
        bonus[i, j] = ms * max(mb / nP, gmu)
    end
    function commit!(i::Int, j::Int, lsc::Float64)::Int
        local cand = Tuple{Float64,Int}[]
        for p in 1:nP
            dest[i, p] == i || continue
            local cp = capw[i, p]
            cp <= 0.0 && continue
            local g = gain(i, p, j)
            g > 1e-9 || continue
            push!(cand, ((g - lsc * lam[i] * cp + mu[i, j, p]) / cp, p))
        end
        sort!(cand, by = x -> (-x[1], x[2]))
        local cnt = 0
        for (rt, p) in cand
            if canmove(i, p, j) && gain(i, p, j) > 1e-9
                applymove!(i, p, j)
                cnt += 1
            end
        end
        return cnt
    end
    function construct!(lsc::Float64)
        setfromdest!(keepD)
        local blocked = falses(nI, nI)
        while time() < DEADLINE
            local bsc = -Inf; local braw = -Inf; local bi = 0; local bj = 0
            for i in 1:nI
                nl[i] >= Bl[i] && continue
                local rem = Acap[i] - used[i]
                for j in 1:nI
                    (j == i || lc[i, j] > 0 || blocked[i, j]) && continue
                    local sc = 0.0; local rw = 0.0
                    for p in 1:nP
                        dest[i, p] == i || continue
                        local cp = capw[i, p]
                        (cp <= 0.0 || cp > rem + 1e-7) && continue
                        local g = gain(i, p, j)
                        g > 1e-9 || continue
                        rw += g
                        sc += max(0.0, g - lsc * lam[i] * cp)
                    end
                    rw > 1e-9 || continue
                    sc += bonus[i, j]
                    if sc > bsc + 1e-12 || (sc >= bsc - 1e-12 && rw > braw)
                        bsc = sc; braw = rw; bi = i; bj = j
                    end
                end
            end
            bi == 0 && break
            local moved = commit!(bi, bj, lsc)
            if moved == 0
                blocked[bi, bj] = true
            end
        end
        return nothing
    end
    setfromdest!(keepD)
    bestD = copy(keepD)
    bestObj = totalobj()
    bestVar = -1.0
    for lsc in (1.0, 0.5, 0.25, 2.0)
        time() > DEADLINE && break
        construct!(lsc)
        ov = totalobj()
        if ov > bestObj + 1e-9
            bestObj = ov
            bestD .= dest
            bestVar = lsc
        end
    end
    setfromdest!(bestD)
    vals = buildvars()
    diag = Dict{String,Any}("variant_lambda_scale" => bestVar, "objective" => SGN * bestObj, "n_links" => sum(nl), "time" => time() - T0)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    T0 = time()
    BUDGET = 30.0
    if haskey(primal_cfg, "max_runtime_sec")
        try
            BUDGET = Float64(primal_cfg["max_runtime_sec"])
        catch
            BUDGET = 30.0
        end
    end
    DEADLINE = T0 + max(0.1, 0.9 * BUDGET - 0.6)
    FALLBACK = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution)
    model = lr.original.model
    vnames = lr.original.variable_names
    SGN = lr.original.objective_sense == :Min ? -1.0 : 1.0
    function pname(nm::AbstractString)::NTuple{4,Int}
        local parts = split(nm, '_')
        local np = length(parts)
        (np == 3 || np == 4) || return (0, 0, 0, 0)
        local tp = parts[1]
        local code = tp == "x" ? 1 : (tp == "y" ? 2 : (tp == "z" ? 3 : (tp == "w" ? 4 : 0)))
        code == 0 && return (0, 0, 0, 0)
        if code == 2
            np == 3 || return (0, 0, 0, 0)
        else
            np == 4 || return (0, 0, 0, 0)
        end
        local a = tryparse(Int, parts[2])
        local b = tryparse(Int, parts[3])
        (a === nothing || b === nothing) && return (0, 0, 0, 0)
        local c3 = 0
        if np == 4
            local cc = tryparse(Int, parts[4])
            cc === nothing && return (0, 0, 0, 0)
            c3 = cc + 1
        end
        return (code, a + 1, b + 1, c3)
    end
    vinfo = NTuple{4,Int}[pname(String(nm)) for nm in vnames]
    function getdims()
        local a = 0; local b = 0; local c = 0
        for t in vinfo
            if t[1] == 1
                a = max(a, t[2], t[3]); b = max(b, t[4])
            elseif t[1] == 2
                a = max(a, t[2], t[3])
            elseif t[1] >= 3
                a = max(a, t[2]); b = max(b, t[3]); c = max(c, t[4])
            end
        end
        return (a, b, c)
    end
    DIMS = getdims()
    nI = DIMS[1]; nP = max(DIMS[2], 1); nK = max(DIMS[3], 1)
    if nI < 2
        return Dict{String,Any}("method" => "agent_generated", "variables" => FALLBACK, "diagnostics" => Dict{String,Any}("note" => "no_dims"))
    end
    vmap = Dict{VariableRef,NTuple{4,Int}}()
    for v in all_variables(model)
        vmap[v] = pname(name(v))
    end
    cx = zeros(nI, nI, nP); cy = zeros(nI, nI); cz = zeros(nI, nP, nK); cw = zeros(nI, nP, nK)
    OBJF = objective_function(model)
    OBJC = SGN * Float64(OBJF.constant)
    inobj = OBJC
    for (v, coef) in OBJF.terms
        t = get(vmap, v, (0, 0, 0, 0))
        cf = SGN * Float64(coef)
        inobj += cf * Float64(get(feasible_solution, name(v), 0.0))
        if t[1] == 1
            cx[t[2], t[3], t[4]] += cf
        elseif t[1] == 2
            cy[t[2], t[3]] += cf
        elseif t[1] == 3
            cz[t[2], t[3], t[4]] += cf
        elseif t[1] == 4
            cw[t[2], t[3], t[4]] += cf
        end
    end
    sA = zeros(nI, nP, nK)
    capw = fill(-1.0, nI, nP)
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            cn = name(cref)
            isd = startswith(cn, "c4d_") || startswith(cn, "c4b_")
            isf = startswith(cn, "c4f_")
            (isd || isf) || continue
            fn = constraint_object(cref).func
            if isd
                kk = 0
                for (v, coef) in fn.terms
                    tt = get(vmap, v, (0, 0, 0, 0))
                    if tt[1] == 3 || tt[1] == 4
                        kk = tt[4]
                    end
                end
                kk == 0 && continue
                for (v, coef) in fn.terms
                    tt = get(vmap, v, (0, 0, 0, 0))
                    if tt[1] == 1
                        sA[tt[2], tt[4], kk] = abs(Float64(coef))
                    end
                end
            else
                for (v, coef) in fn.terms
                    tt = get(vmap, v, (0, 0, 0, 0))
                    if tt[1] == 1 && tt[2] != tt[3]
                        capw[tt[2], tt[4]] = abs(Float64(coef))
                    end
                end
            end
        end
    end
    rhsd = Dict{String,Float64}()
    for rec in lr.original.constraint_data
        rhsd[String(rec.name)] = Float64(rec.rhs)
    end
    dm = fill(Inf, nI, nP, nK)
    for i in 1:nI, p in 1:nP, k in 1:nK
        key = string("c4c_", i - 1, "_", p - 1, "_", k - 1)
        if haskey(rhsd, key)
            dm[i, p, k] = max(0.0, rhsd[key])
        end
    end
    Acap = fill(Inf, nI)
    Bl = fill(nI, nI)
    for i in 1:nI
        ka = string("c4f_", i - 1)
        haskey(rhsd, ka) && (Acap[i] = rhsd[ka])
        kb = string("c4g_", i - 1)
        haskey(rhsd, kb) && (Bl[i] = max(0, Int(floor(rhsd[kb] + 1e-9))))
    end
    for i in 1:nI, p in 1:nP
        if capw[i, p] < 0.0
            capw[i, p] = sum(sA[i, p, k] for k in 1:nK)
        end
    end
    dest = zeros(Int, nI, nP); W = zeros(nI, nP, nK); lc = zeros(Int, nI, nI); nl = zeros(Int, nI); used = zeros(nI)
    function setfromdest!(D::Matrix{Int})
        fill!(W, 0.0); fill!(lc, 0); fill!(nl, 0); fill!(used, 0.0)
        for i in 1:nI, p in 1:nP
            local j = D[i, p]
            dest[i, p] = j
            for k in 1:nK
                W[j, p, k] += sA[i, p, k]
            end
            if j != i
                if lc[i, j] == 0
                    nl[i] += 1
                end
                lc[i, j] += 1
                used[i] += capw[i, p]
            end
        end
        return nothing
    end
    function dcell(j::Int, p::Int, i::Int, sg::Float64)::Float64
        local tot = 0.0
        @inbounds for k in 1:nK
            local sv = sA[i, p, k]
            sv == 0.0 && continue
            local wo = W[j, p, k]
            local wn = wo + sg * sv
            tot += cw[j, p, k] * (sg * sv)
            local czv = cz[j, p, k]
            if czv > 0.0
                local dd = dm[j, p, k]
                tot += czv * (min(dd, wn) - min(dd, wo))
            end
        end
        return tot
    end
    function gain(i::Int, p::Int, b::Int)::Float64
        local a = dest[i, p]
        a == b && return 0.0
        local g = dcell(b, p, i, 1.0) + dcell(a, p, i, -1.0) + cx[i, b, p] - cx[i, a, p]
        if b != i && lc[i, b] == 0
            g += cy[i, b]
        end
        if a != i && lc[i, a] == 1
            g -= cy[i, a]
        end
        return g
    end
    function canmove(i::Int, p::Int, b::Int)::Bool
        local a = dest[i, p]
        a == b && return true
        local nu = used[i] - (a != i ? capw[i, p] : 0.0) + (b != i ? capw[i, p] : 0.0)
        nu > Acap[i] + 1e-7 && return false
        if b != i && lc[i, b] == 0
            local nn = nl[i] - ((a != i && lc[i, a] == 1) ? 1 : 0) + 1
            nn > Bl[i] && return false
        end
        return true
    end
    function applymove!(i::Int, p::Int, b::Int)
        local a = dest[i, p]
        a == b && return nothing
        for k in 1:nK
            local sv = sA[i, p, k]
            W[a, p, k] -= sv
            W[b, p, k] += sv
        end
        if a != i
            lc[i, a] -= 1
            if lc[i, a] == 0
                nl[i] -= 1
            end
            used[i] -= capw[i, p]
        end
        if b != i
            if lc[i, b] == 0
                nl[i] += 1
            end
            lc[i, b] += 1
            used[i] += capw[i, p]
        end
        dest[i, p] = b
        return nothing
    end
    function totalobj()::Float64
        local o = OBJC
        for j in 1:nI, p in 1:nP, k in 1:nK
            local wv = W[j, p, k]
            o += cw[j, p, k] * wv
            if cz[j, p, k] > 0.0
                o += cz[j, p, k] * min(dm[j, p, k], wv)
            end
        end
        for i in 1:nI, p in 1:nP
            o += cx[i, dest[i, p], p]
        end
        for i in 1:nI, j in 1:nI
            if i != j && lc[i, j] > 0
                o += cy[i, j]
            end
        end
        return o
    end
    function buildvars()::Dict{String,Float64}
        local vals = Dict{String,Float64}()
        for idx in 1:length(vnames)
            local t = vinfo[idx]
            local v = 0.0
            if t[1] == 1
                v = dest[t[2], t[4]] == t[3] ? 1.0 : 0.0
            elseif t[1] == 2
                v = (t[2] != t[3] && lc[t[2], t[3]] > 0) ? 1.0 : 0.0
            elseif t[1] == 3
                v = cz[t[2], t[3], t[4]] > 0.0 ? min(dm[t[2], t[3], t[4]], W[t[2], t[3], t[4]]) : 0.0
            elseif t[1] == 4
                v = W[t[2], t[3], t[4]]
            end
            vals[String(vnames[idx])] = v
        end
        return vals
    end
    D0 = [i for i in 1:nI, p in 1:nP]
    for idx in 1:length(vnames)
        tq = vinfo[idx]
        if tq[1] == 1
            vv = Float64(get(feasible_solution, vnames[idx], 0.0))
            if vv > 0.5
                D0[tq[2], tq[4]] = tq[3]
            end
        end
    end
    setfromdest!(D0)
    okstate = true
    for i in 1:nI
        if used[i] > Acap[i] + 1e-6 || nl[i] > Bl[i]
            okstate = false
        end
    end
    if !okstate
        return Dict{String,Any}("method" => "agent_generated", "variables" => FALLBACK, "diagnostics" => Dict{String,Any}("note" => "input_state_unparsed"))
    end
    Cmax = 0
    for i in 1:nI
        if isfinite(Acap[i])
            Cmax = max(Cmax, Int(floor(max(Acap[i], 0.0) + 1e-7)))
        end
    end
    Cdp = min(Cmax, 200000)
    dpv = zeros(Cdp + 1)
    keepT = falses(nP, Cdp + 1)
    cwt = zeros(Int, nP); cgn = zeros(nP); cpr = zeros(Int, nP); sel = falses(nP)
    rowbuf = zeros(Int, nP)
    ownl = zeros(nP)
    rs = Ref{UInt64}(xor(0x9E3779B97F4A7C15, UInt64(nI * 1000003 + nP * 101 + nK)))
    function rnd()::UInt64
        local x = rs[]
        x = xor(x, x << 13); x = xor(x, x >> 7); x = xor(x, x << 17)
        rs[] = x
        return x
    end
    rndint(n::Int)::Int = Int(rnd() % UInt64(n)) + 1
    rndf()::Float64 = Float64(rnd() >> 11) * (1.0 / 9007199254740992.0)
    function moveg!(i::Int, p::Int, b::Int)::Float64
        local g = gain(i, p, b)
        applymove!(i, p, b)
        return g
    end
    function clearstore!(i::Int)::Float64
        local t = 0.0
        for p in 1:nP
            if dest[i, p] != i
                t += moveg!(i, p, i)
            end
        end
        return t
    end
    function plan(i::Int, j::Int, thr::Float64, doapply::Bool, useown::Bool)::Float64
        local rem = Acap[i] - used[i]
        local linkc = lc[i, j] == 0 ? cy[i, j] : 0.0
        local n = 0
        local ub = linkc
        local sw = 0
        for p in 1:nP
            dest[i, p] == i || continue
            local cpw = capw[i, p]
            cpw > rem + 1e-7 && continue
            local g = useown ? (dcell(j, p, i, 1.0) + ownl[p] + cx[i, j, p]) : (gain(i, p, j) - linkc)
            g > 1e-9 || continue
            ub += g
            n += 1
            cpr[n] = p
            cgn[n] = g
            cwt[n] = cpw <= 1e-9 ? 0 : Int(ceil(cpw - 1e-9))
            sw += cwt[n]
        end
        n == 0 && return -Inf
        ub <= thr && return -Inf
        for q in 1:n
            sel[q] = false
        end
        local val = linkc
        if !isfinite(rem) || Float64(sw) <= rem + 1e-7
            for q in 1:n
                sel[q] = true
                val += cgn[q]
            end
        else
            local C = max(0, Int(floor(rem + 1e-7)))
            if C <= Cdp
                for c in 0:C
                    dpv[c + 1] = 0.0
                end
                for q in 1:n
                    local wq = cwt[q]
                    local gq = cgn[q]
                    for c in C:-1:wq
                        local nv = dpv[c - wq + 1] + gq
                        if nv > dpv[c + 1] + 1e-12
                            dpv[c + 1] = nv
                            keepT[q, c + 1] = true
                        else
                            keepT[q, c + 1] = false
                        end
                    end
                    for c in 0:min(wq - 1, C)
                        keepT[q, c + 1] = false
                    end
                end
                local cc = C
                for q in n:-1:1
                    if keepT[q, cc + 1]
                        sel[q] = true
                        cc -= cwt[q]
                    end
                end
            else
                local ord = sortperm([cgn[q] / max(Float64(cwt[q]), 1e-9) for q in 1:n], rev = true)
                local rr = C
                for q in ord
                    if cwt[q] <= rr
                        sel[q] = true
                        rr -= cwt[q]
                    end
                end
            end
            for q in 1:n
                sel[q] && (val += cgn[q])
            end
        end
        doapply || return val
        local selp = Int[]
        for q in 1:n
            sel[q] && push!(selp, cpr[q])
        end
        local tot = 0.0
        for p in selp
            if canmove(i, p, j)
                tot += moveg!(i, p, j)
            end
        end
        return tot
    end
    function reopt_store!(i::Int)::Float64
        local tot = clearstore!(i)
        for p in 1:nP
            ownl[p] = dcell(i, p, i, -1.0) - cx[i, i, p]
        end
        for rep in 1:Bl[i]
            local bv = 1e-9; local bj = 0
            for j in 1:nI
                j == i && continue
                (lc[i, j] > 0 || nl[i] < Bl[i]) || continue
                local v = plan(i, j, bv, false, true)
                if v > bv
                    bv = v; bj = j
                end
            end
            bj == 0 && break
            tot += plan(i, bj, -Inf, true, true)
        end
        return tot
    end
    function descent!(tabu::Int)
        local passes = 0
        while time() < DEADLINE
            passes += 1
            local anyimp = false
            local st = Int(rnd() % UInt64(nI))
            for q in 0:(nI - 1)
                time() >= DEADLINE && break
                local i = mod(st + q, nI) + 1
                i == tabu && continue
                for p in 1:nP
                    rowbuf[p] = dest[i, p]
                end
                local g = reopt_store!(i)
                if g > 1e-7
                    anyimp = true
                else
                    clearstore!(i)
                    for p in 1:nP
                        if rowbuf[p] != i
                            applymove!(i, p, rowbuf[p])
                        end
                    end
                end
            end
            anyimp || break
            passes > 60 && break
        end
        return nothing
    end
    function shuf!(v::Vector{Int})
        for a in length(v):-1:2
            local b = rndint(a)
            local tmp = v[a]; v[a] = v[b]; v[b] = tmp
        end
        return v
    end
    function randdest(i::Int)::Int
        local j = rndint(nI - 1)
        if j >= i
            j += 1
        end
        return j
    end
    function maindest(i::Int)::Int
        local bj = 0; local bc = 0
        for j in 1:nI
            if j != i && lc[i, j] > bc
                bc = lc[i, j]; bj = j
            end
        end
        return bj
    end
    descent!(0)
    curObj = totalobj()
    bestObj = curObj
    bestD = copy(dest)
    saveD = copy(dest)
    T0s = 1e-4 * abs(bestObj) + 1e-6
    tstart = time()
    span = max(DEADLINE - tstart, 1e-6)
    iter = 0; sinceBest = 0; nimp = 0; nacc = 0; nrestart = 0; nswap = 0
    RESTART = 30 + 5 * nI
    canship = Int[i for i in 1:nI if Bl[i] > 0]
    while time() < DEADLINE
        iter += 1
        saveD .= dest
        saveObj = curObj
        typ = mod(iter, 5)
        tabu = 0
        if typ == 1
            recv = Int[]
            for j in 1:nI
                for i in 1:nI
                    if i != j && lc[i, j] > 0
                        push!(recv, j)
                        break
                    end
                end
            end
            if isempty(recv)
                typ = 0
            else
                jr = recv[rndint(length(recv))]
                S = Int[jr]
                for i in 1:nI
                    if i != jr && lc[i, jr] > 0
                        push!(S, i)
                    end
                end
                for i in S
                    clearstore!(i)
                end
                shuf!(S)
                for i in S
                    reopt_store!(i)
                end
            end
        end
        if typ == 4
            sh = Int[i for i in 1:nI if nl[i] > 0]
            if length(sh) < 2
                typ = 0
            else
                a1 = sh[rndint(length(sh))]
                a2 = sh[rndint(length(sh))]
                if a1 == a2
                    typ = 0
                else
                    j1 = maindest(a1); j2 = maindest(a2)
                    if j1 == j2 || j1 == 0 || j2 == 0
                        typ = 0
                    else
                        clearstore!(a1); clearstore!(a2)
                        if j2 != a1 && Bl[a1] > 0
                            plan(a1, j2, -Inf, true, false)
                        end
                        if j1 != a2 && Bl[a2] > 0
                            plan(a2, j1, -Inf, true, false)
                        end
                        tabu = a1
                        nswap += 1
                    end
                end
            end
        end
        if (typ == 2 || typ == 3) && isempty(canship)
            typ = 0
        end
        if typ == 0
            k = min(nI, 2 + Int(rnd() % UInt64(3)))
            S = Int[]
            while length(S) < k
                cnd = rndint(nI)
                (cnd in S) || push!(S, cnd)
            end
            for i in S
                clearstore!(i)
            end
            for i in S
                reopt_store!(i)
            end
        elseif typ == 2 || typ == 3
            i = canship[rndint(length(canship))]
            j = randdest(i)
            clearstore!(i)
            plan(i, j, -Inf, true, false)
            tabu = i
            if typ == 3
                S = Int[]
                for i2 in 1:nI
                    if i2 != i && i2 != j && lc[i2, j] > 0
                        push!(S, i2)
                    end
                end
                for i2 in S
                    clearstore!(i2)
                end
                shuf!(S)
                for i2 in S
                    reopt_store!(i2)
                end
            else
                i3 = rndint(nI)
                if i3 != i
                    reopt_store!(i3)
                end
            end
        end
        descent!(tabu)
        curObj = totalobj()
        if curObj > bestObj + 1e-7
            bestObj = curObj
            bestD .= dest
            sinceBest = 0
            nimp += 1
        else
            sinceBest += 1
        end
        frac = (time() - tstart) / span
        T = T0s * max(0.0, 1.0 - frac) + 1e-9
        if curObj >= saveObj - 1e-9 || rndf() < exp((curObj - saveObj) / T)
            nacc += 1
        else
            setfromdest!(saveD)
            curObj = saveObj
        end
        if sinceBest > RESTART
            setfromdest!(bestD)
            curObj = bestObj
            sinceBest = 0
            nrestart += 1
        end
    end
    setfromdest!(bestD)
    fobj = totalobj()
    diag = Dict{String,Any}("ils_iters" => iter, "improvements" => nimp, "accepted" => nacc, "restarts" => nrestart, "swaps" => nswap, "objective" => SGN * fobj, "input_objective" => SGN * inobj, "time" => time() - T0)
    if fobj > inobj + 1e-6
        return Dict{String,Any}("method" => "agent_generated", "variables" => buildvars(), "diagnostics" => diag)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => FALLBACK, "diagnostics" => diag)
end