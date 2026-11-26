function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bv = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv isa Real
        budget = Float64(bv)
    end
    deadline = t0 + 0.5 * budget
    function body()
        model = lr.original.model
        allv = all_variables(model)
        nv = length(allv)
        vref = Dict{VariableRef,Int}()
        vname = Vector{String}(undef, nv)
        nameidx = Dict{String,Int}()
        for i in 1:nv
            vref[allv[i]] = i
            vname[i] = name(allv[i])
            nameidx[vname[i]] = i
        end
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        mincost = zeros(nv)
        objf = objective_function(model)
        if objf isa GenericAffExpr
            for (v, c) in objf.terms
                haskey(vref, v) && (mincost[vref[v]] += sgn * Float64(c))
            end
        end
        lbv = fill(-Inf, nv)
        ubv = fill(Inf, nv)
        isint = falses(nv)
        for i in 1:nv
            v = allv[i]
            has_lower_bound(v) && (lbv[i] = lower_bound(v))
            has_upper_bound(v) && (ubv[i] = upper_bound(v))
            if is_binary(v)
                isint[i] = true
                lbv[i] = max(lbv[i], 0.0)
                ubv[i] = min(ubv[i], 1.0)
            elseif is_integer(v)
                isint[i] = true
            end
        end
        lvl = zeros(Int, nv)
        for i in 1:nv
            nm = vname[i]
            if startswith(nm, "y_") || startswith(nm, "x_")
                lvl[i] = 0
            elseif startswith(nm, "dist_")
                lvl[i] = 3
            elseif startswith(nm, "age_group_min_") || startswith(nm, "vio_gender_") || startswith(nm, "both_rooms_")
                lvl[i] = 2
            else
                lvl[i] = 1
            end
        end
        maxlvl = 3
        rterms = Vector{Vector{Tuple{Int,Float64}}}()
        rsense = Int[]
        rrhs = Float64[]
        for (F, Sset) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, Sset)
                co = constraint_object(cref)
                f = co.func
                st = co.set
                terms = Tuple{Int,Float64}[]
                for (v, c) in f.terms
                    (c == 0 || !haskey(vref, v)) && continue
                    push!(terms, (vref[v], Float64(c)))
                end
                cst = Float64(f.constant)
                if st isa MOI.LessThan
                    push!(rterms, terms); push!(rsense, -1); push!(rrhs, Float64(st.upper) - cst)
                elseif st isa MOI.GreaterThan
                    push!(rterms, terms); push!(rsense, 1); push!(rrhs, Float64(st.lower) - cst)
                elseif st isa MOI.EqualTo
                    push!(rterms, terms); push!(rsense, 0); push!(rrhs, Float64(st.value) - cst)
                elseif st isa MOI.Interval
                    push!(rterms, terms); push!(rsense, 1); push!(rrhs, Float64(st.lower) - cst)
                    push!(rterms, terms); push!(rsense, -1); push!(rrhs, Float64(st.upper) - cst)
                end
            end
        end
        nr = length(rterms)
        rtarget = zeros(Int, nr)
        var_rows = [Int[] for _ in 1:nv]
        aux_rows = [Int[] for _ in 1:nv]
        for k in 1:nr
            bt = 0
            bl = 0
            for (i, c) in rterms[k]
                push!(var_rows[i], k)
                if lvl[i] > bl
                    bl = lvl[i]
                    bt = i
                end
            end
            rtarget[k] = bt
            bt > 0 && push!(aux_rows[bt], k)
        end
        auxby = [Int[] for _ in 1:maxlvl]
        for i in 1:nv
            lvl[i] > 0 && push!(auxby[lvl[i]], i)
        end
        val = zeros(nv)
        stamp = zeros(Int, nv)
        stampc = Ref(0)
        dirty = [Int[] for _ in 1:maxlvl]
        undo_i = Int[]
        undo_v = Float64[]
        function compute_aux(t::Int)
            lo = lbv[t]
            hi = ubv[t]
            for k in aux_rows[t]
                ct = 0.0
                rest = 0.0
                for (i, c) in rterms[k]
                    if i == t
                        ct += c
                    else
                        rest += c * val[i]
                    end
                end
                ct == 0.0 && continue
                b = (rrhs[k] - rest) / ct
                s = rsense[k]
                if s == 0
                    return isint[t] ? round(b) + 0.0 : b
                elseif (s == -1) == (ct > 0)
                    hi = min(hi, b)
                else
                    lo = max(lo, b)
                end
            end
            if mincost[t] < 0 && isfinite(hi)
                return isint[t] ? floor(hi + 1e-7) + 0.0 : hi
            end
            v = isfinite(lo) ? lo : (isfinite(hi) ? min(0.0, hi) : 0.0)
            return isint[t] ? ceil(v - 1e-7) + 0.0 : v
        end
        function mark!(i::Int)
            s0 = stampc[]
            for k in var_rows[i]
                t = rtarget[k]
                (t == 0 || t == i) && continue
                if stamp[t] != s0
                    stamp[t] = s0
                    push!(dirty[lvl[t]], t)
                end
            end
        end
        function apply!(chi::Vector{Int}, chv::Vector{Float64})
            stampc[] += 1
            for L in 1:maxlvl
                empty!(dirty[L])
            end
            d = 0.0
            for j in eachindex(chi)
                i = chi[j]
                v = chv[j]
                old = val[i]
                old == v && continue
                push!(undo_i, i); push!(undo_v, old)
                val[i] = v
                d += mincost[i] * (v - old)
                mark!(i)
            end
            for L in 1:maxlvl
                lst = dirty[L]
                q = 1
                while q <= length(lst)
                    t = lst[q]
                    q += 1
                    nvv = compute_aux(t)
                    old = val[t]
                    if nvv != old
                        push!(undo_i, t); push!(undo_v, old)
                        val[t] = nvv
                        d += mincost[t] * (nvv - old)
                        mark!(t)
                    end
                end
            end
            return d
        end
        function undo_to!(m::Int)
            while length(undo_i) > m
                i = pop!(undo_i)
                val[i] = pop!(undo_v)
            end
        end
        function commit!()
            empty!(undo_i)
            empty!(undo_v)
        end
        function row_ok(k::Int)
            lhs = 0.0
            for (i, c) in rterms[k]
                lhs += c * val[i]
            end
            tol = 1e-6 * max(1.0, abs(rrhs[k]))
            s = rsense[k]
            s == -1 && return lhs <= rrhs[k] + tol
            s == 1 && return lhs >= rrhs[k] - tol
            return abs(lhs - rrhs[k]) <= tol
        end
        function full_ok()
            for k in 1:nr
                row_ok(k) || return false
            end
            for i in 1:nv
                (val[i] < lbv[i] - 1e-9 || val[i] > ubv[i] + 1e-9) && return false
                (isint[i] && abs(val[i] - round(val[i])) > 1e-9) && return false
            end
            return true
        end
        function prim_ok(chi::Vector{Int}, req_eq::Bool)
            for i in chi
                for k in var_rows[i]
                    rtarget[k] == 0 || continue
                    (!req_eq && rsense[k] == 0) && continue
                    row_ok(k) || return false
                end
            end
            return true
        end
        function close_all!()
            for L in 1:maxlvl
                for i in auxby[L]
                    val[i] = compute_aux(i)
                end
            end
        end
        function objval()
            z = 0.0
            for i in 1:nv
                z += mincost[i] * val[i]
            end
            return z
        end
        function dget(d, nm)
            d isa AbstractDict || return 0.0
            v = get(d, nm, nothing)
            return v isa Real ? Float64(v) : 0.0
        end
        function mkvars()
            out = Dict{String,Float64}()
            for i in 1:nv
                v = val[i]
                isint[i] && (v = round(v))
                v = min(max(v, lbv[i]), ubv[i]) + 0.0
                out[vname[i]] = v
            end
            for nm in lr.original.variable_names
                haskey(out, string(nm)) || (out[string(nm)] = 0.0)
            end
            return out
        end
        yinfo = Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}()
        xinfo = Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}()
        yidx = Dict{Tuple{Int,Int,Int},Int}()
        xidx = Dict{Tuple{Int,Int,Int},Int}()
        xshift = Dict{Int,Int}()
        yshift = Dict{Int,Int}()
        for i in 1:nv
            lvl[i] == 0 || continue
            parts = split(vname[i], '_')
            length(parts) == 4 || continue
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3]); c = tryparse(Int, parts[4])
            (a === nothing || b === nothing || c === nothing) && continue
            if parts[1] == "y"
                push!(get!(yinfo, (a, c), Tuple{Int,Int}[]), (b, i))
                yidx[(a, b, c)] = i
                yshift[i] = c
            elseif parts[1] == "x"
                push!(get!(xinfo, (a, c), Tuple{Int,Int}[]), (b, i))
                xidx[(a, b, c)] = i
                xshift[i] = c
            end
        end
        for vv in values(yinfo)
            sort!(vv)
        end
        for vv in values(xinfo)
            sort!(vv)
        end
        early = sort(unique([kk[2] for kk in keys(yinfo)]))
        shifts = sort(unique([kk[2] for kk in keys(xinfo)]))
        pats_y = Dict{Int,Vector{Int}}(s1 => Int[] for s1 in early)
        for kk in keys(yinfo)
            push!(pats_y[kk[2]], kk[1])
        end
        for s1 in early
            sort!(pats_y[s1])
        end
        pats_x = Dict{Int,Vector{Int}}(t1 => Int[] for t1 in shifts)
        for kk in keys(xinfo)
            push!(pats_x[kk[2]], kk[1])
        end
        for t1 in shifts
            sort!(pats_x[t1])
        end
        sroom_map = Dict{Int,Int}()
        for k in 1:nr
            length(rterms[k]) == 3 || continue
            xs = 0
            ys = 0
            for (i, c) in rterms[k]
                haskey(xshift, i) && (xs = xshift[i])
                haskey(yshift, i) && (ys = yshift[i])
            end
            (xs > 0 && ys > 0 && !haskey(sroom_map, xs)) && (sroom_map[xs] = ys)
        end
        sroom(tt) = haskey(sroom_map, tt) ? sroom_map[tt] : tt - mod(tt - 1, 3)
        function room_of(p::Int, s::Int)
            v = get(yinfo, (p, s), nothing)
            v === nothing && return 0
            for (r, i) in v
                val[i] > 0.5 && return r
            end
            return 0
        end
        function nurse_of(p::Int, t::Int)
            v = get(xinfo, (p, t), nothing)
            v === nothing && return 0
            for (n, i) in v
                val[i] > 0.5 && return n
            end
            return 0
        end
        rawvars = get(raw_data, "variables", nothing)
        aggd = get(raw_data, "aggregate_primal", nothing)
        aggvars = aggd isa AbstractDict ? get(aggd, "variables", nothing) : nothing
        aggv = zeros(nv)
        rawv = zeros(nv)
        for i in 1:nv
            lvl[i] == 0 || continue
            aggv[i] = dget(aggvars, vname[i])
            rawv[i] = dget(rawvars, vname[i])
        end
        src = "aggregate"
        if !any(a1 -> a1 != 0.0, aggv)
            its = get(raw_data, "iterates", nothing)
            cnt = 0
            if its isa AbstractVector
                for it in its
                    it isa AbstractDict || continue
                    vs = get(it, "variables", nothing)
                    vs isa AbstractDict || continue
                    cnt += 1
                    for (k1, v1) in vs
                        j1 = get(nameidx, string(k1), 0)
                        (j1 > 0 && v1 isa Real) && (aggv[j1] += Float64(v1))
                    end
                end
            end
            if cnt > 0
                aggv ./= cnt
                src = "iterates"
            else
                aggv .= rawv
                src = "raw"
            end
        end
        function maxcost(prefix::String)
            mc = 0.0
            for i in 1:nv
                startswith(vname[i], prefix) && (mc = max(mc, abs(mincost[i])))
            end
            return mc
        end
        Wy = 0.5 * max(maxcost("trans_"), maxcost("vio_gender_"), maxcost("y_"), 1e-3)
        Wx = 0.5 * max(maxcost("in_room_"), maxcost("ever_assigned_"), 1e-3)
        function construct!()
            for i in 1:nv
                val[i] = lvl[i] == 0 ? min(max(0.0, lbv[i]), ubv[i]) : 0.0
            end
            close_all!()
            commit!()
            for s in early
                time() > deadline && return false
                pl = pats_y[s]
                conf = Dict{Int,Float64}()
                for p in pl
                    conf[p] = maximum(aggv[i] for (r, i) in yinfo[(p, s)])
                end
                order = sort(pl, by = p -> (-conf[p], p))
                failed = false
                for p in order
                    best = -Inf
                    bi = 0
                    for (r, i) in yinfo[(p, s)]
                        m = length(undo_i)
                        d = apply!([i], [1.0])
                        ok = prim_ok([i], false)
                        undo_to!(m)
                        ok || continue
                        scv = Wy * (aggv[i] + 0.1 * rawv[i]) - d
                        if scv > best + 1e-12
                            best = scv
                            bi = i
                        end
                    end
                    if bi == 0
                        failed = true
                        break
                    end
                    apply!([bi], [1.0])
                    commit!()
                end
                if failed
                    chi = Int[]
                    chv = Float64[]
                    for p in pl
                        for (r, i) in yinfo[(p, s)]
                            push!(chi, i)
                            push!(chv, rawv[i] > 0.5 ? 1.0 : 0.0)
                        end
                    end
                    apply!(chi, chv)
                    commit!()
                end
            end
            for t in shifts
                time() > deadline && return false
                sr = sroom(t)
                blocks = Dict{Int,Vector{Int}}()
                for p in pats_x[t]
                    r = room_of(p, sr)
                    push!(get!(blocks, r > 0 ? r : -p, Int[]), p)
                end
                keysb = sort(collect(keys(blocks)), by = kb -> (-length(blocks[kb]), kb))
                for kb in keysb
                    blk = blocks[kb]
                    nset = Int[]
                    for (n, i) in xinfo[(blk[1], t)]
                        all(p -> haskey(xidx, (p, n, t)), blk) && push!(nset, n)
                    end
                    if isempty(nset)
                        for p in blk
                            best = -Inf
                            bi = 0
                            for (n, i) in xinfo[(p, t)]
                                m = length(undo_i)
                                d = apply!([i], [1.0])
                                undo_to!(m)
                                scv = Wx * (aggv[i] + 0.1 * rawv[i]) - d
                                if scv > best + 1e-12
                                    best = scv
                                    bi = i
                                end
                            end
                            bi > 0 && apply!([bi], [1.0])
                            commit!()
                        end
                    else
                        best = -Inf
                        bn = nset[1]
                        for n in nset
                            chi = [xidx[(p, n, t)] for p in blk]
                            m = length(undo_i)
                            d = apply!(chi, ones(length(chi)))
                            undo_to!(m)
                            scv = -d
                            for i in chi
                                scv += Wx * (aggv[i] + 0.1 * rawv[i])
                            end
                            if scv > best + 1e-12
                                best = scv
                                bn = n
                            end
                        end
                        chi = [xidx[(p, bn, t)] for p in blk]
                        apply!(chi, ones(length(chi)))
                        commit!()
                    end
                end
            end
            close_all!()
            commit!()
            return full_ok()
        end
        built = false
        try
            built = construct!()
        catch
            built = false
        end
        tag = "construct"
        if !built
            tag = "raw_closure"
            for i in 1:nv
                if lvl[i] == 0
                    rv = isint[i] ? round(rawv[i]) : rawv[i]
                    val[i] = min(max(rv, lbv[i]), ubv[i])
                else
                    val[i] = 0.0
                end
            end
            close_all!()
            commit!()
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => mkvars(), "diagnostics" => Dict{String,Any}("build" => tag, "guide" => src, "objective" => objval() * sgn, "feasible_check" => full_ok()))
    end
    return body()
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    bv = get(primal_cfg, "max_runtime_sec", 30.0)
    if bv isa Real
        budget = Float64(bv)
    end
    deadline = t0 + max(0.0, 0.85 * budget - 0.3)
    fsvars = Dict{String,Float64}()
    for (k0, v0) in feasible_solution
        fsvars[string(k0)] = v0 isa Real ? Float64(v0) : 0.0
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fsvars, "diagnostics" => Dict{String,Any}("improved" => false))
    function body()
        model = lr.original.model
        allv = all_variables(model)
        nv = length(allv)
        vref = Dict{VariableRef,Int}()
        vname = Vector{String}(undef, nv)
        nameidx = Dict{String,Int}()
        for i in 1:nv
            vref[allv[i]] = i
            vname[i] = name(allv[i])
            nameidx[vname[i]] = i
        end
        sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
        mincost = zeros(nv)
        objf = objective_function(model)
        if objf isa GenericAffExpr
            for (v, c) in objf.terms
                haskey(vref, v) && (mincost[vref[v]] += sgn * Float64(c))
            end
        end
        lbv = fill(-Inf, nv)
        ubv = fill(Inf, nv)
        isint = falses(nv)
        for i in 1:nv
            v = allv[i]
            has_lower_bound(v) && (lbv[i] = lower_bound(v))
            has_upper_bound(v) && (ubv[i] = upper_bound(v))
            if is_binary(v)
                isint[i] = true
                lbv[i] = max(lbv[i], 0.0)
                ubv[i] = min(ubv[i], 1.0)
            elseif is_integer(v)
                isint[i] = true
            end
        end
        lvl = zeros(Int, nv)
        for i in 1:nv
            nm = vname[i]
            if startswith(nm, "y_") || startswith(nm, "x_")
                lvl[i] = 0
            elseif startswith(nm, "dist_")
                lvl[i] = 3
            elseif startswith(nm, "age_group_min_") || startswith(nm, "vio_gender_") || startswith(nm, "both_rooms_")
                lvl[i] = 2
            else
                lvl[i] = 1
            end
        end
        maxlvl = 3
        rterms = Vector{Vector{Tuple{Int,Float64}}}()
        rsense = Int[]
        rrhs = Float64[]
        for (F, Sset) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, Sset)
                co = constraint_object(cref)
                f = co.func
                st = co.set
                terms = Tuple{Int,Float64}[]
                for (v, c) in f.terms
                    (c == 0 || !haskey(vref, v)) && continue
                    push!(terms, (vref[v], Float64(c)))
                end
                cst = Float64(f.constant)
                if st isa MOI.LessThan
                    push!(rterms, terms); push!(rsense, -1); push!(rrhs, Float64(st.upper) - cst)
                elseif st isa MOI.GreaterThan
                    push!(rterms, terms); push!(rsense, 1); push!(rrhs, Float64(st.lower) - cst)
                elseif st isa MOI.EqualTo
                    push!(rterms, terms); push!(rsense, 0); push!(rrhs, Float64(st.value) - cst)
                elseif st isa MOI.Interval
                    push!(rterms, terms); push!(rsense, 1); push!(rrhs, Float64(st.lower) - cst)
                    push!(rterms, terms); push!(rsense, -1); push!(rrhs, Float64(st.upper) - cst)
                end
            end
        end
        nr = length(rterms)
        rtarget = zeros(Int, nr)
        var_rows = [Int[] for _ in 1:nv]
        aux_rows = [Int[] for _ in 1:nv]
        for k in 1:nr
            bt = 0
            bl = 0
            for (i, c) in rterms[k]
                push!(var_rows[i], k)
                if lvl[i] > bl
                    bl = lvl[i]
                    bt = i
                end
            end
            rtarget[k] = bt
            bt > 0 && push!(aux_rows[bt], k)
        end
        auxby = [Int[] for _ in 1:maxlvl]
        for i in 1:nv
            lvl[i] > 0 && push!(auxby[lvl[i]], i)
        end
        val = zeros(nv)
        stamp = zeros(Int, nv)
        stampc = Ref(0)
        dirty = [Int[] for _ in 1:maxlvl]
        undo_i = Int[]
        undo_v = Float64[]
        function compute_aux(t::Int)
            lo = lbv[t]
            hi = ubv[t]
            for k in aux_rows[t]
                ct = 0.0
                rest = 0.0
                for (i, c) in rterms[k]
                    if i == t
                        ct += c
                    else
                        rest += c * val[i]
                    end
                end
                ct == 0.0 && continue
                b = (rrhs[k] - rest) / ct
                s = rsense[k]
                if s == 0
                    return isint[t] ? round(b) + 0.0 : b
                elseif (s == -1) == (ct > 0)
                    hi = min(hi, b)
                else
                    lo = max(lo, b)
                end
            end
            if mincost[t] < 0 && isfinite(hi)
                return isint[t] ? floor(hi + 1e-7) + 0.0 : hi
            end
            v = isfinite(lo) ? lo : (isfinite(hi) ? min(0.0, hi) : 0.0)
            return isint[t] ? ceil(v - 1e-7) + 0.0 : v
        end
        function mark!(i::Int)
            s0 = stampc[]
            for k in var_rows[i]
                t = rtarget[k]
                (t == 0 || t == i) && continue
                if stamp[t] != s0
                    stamp[t] = s0
                    push!(dirty[lvl[t]], t)
                end
            end
        end
        function apply!(chi::Vector{Int}, chv::Vector{Float64})
            stampc[] += 1
            for L in 1:maxlvl
                empty!(dirty[L])
            end
            d = 0.0
            for j in eachindex(chi)
                i = chi[j]
                v = chv[j]
                old = val[i]
                old == v && continue
                push!(undo_i, i); push!(undo_v, old)
                val[i] = v
                d += mincost[i] * (v - old)
                mark!(i)
            end
            for L in 1:maxlvl
                lst = dirty[L]
                q = 1
                while q <= length(lst)
                    t = lst[q]
                    q += 1
                    nvv = compute_aux(t)
                    old = val[t]
                    if nvv != old
                        push!(undo_i, t); push!(undo_v, old)
                        val[t] = nvv
                        d += mincost[t] * (nvv - old)
                        mark!(t)
                    end
                end
            end
            return d
        end
        function undo_to!(m::Int)
            while length(undo_i) > m
                i = pop!(undo_i)
                val[i] = pop!(undo_v)
            end
        end
        function commit!()
            empty!(undo_i)
            empty!(undo_v)
        end
        function row_ok(k::Int)
            lhs = 0.0
            for (i, c) in rterms[k]
                lhs += c * val[i]
            end
            tol = 1e-6 * max(1.0, abs(rrhs[k]))
            s = rsense[k]
            s == -1 && return lhs <= rrhs[k] + tol
            s == 1 && return lhs >= rrhs[k] - tol
            return abs(lhs - rrhs[k]) <= tol
        end
        function full_ok()
            for k in 1:nr
                row_ok(k) || return false
            end
            for i in 1:nv
                (val[i] < lbv[i] - 1e-9 || val[i] > ubv[i] + 1e-9) && return false
                (isint[i] && abs(val[i] - round(val[i])) > 1e-9) && return false
            end
            return true
        end
        function prim_ok(chi::Vector{Int}, req_eq::Bool)
            for i in chi
                for k in var_rows[i]
                    rtarget[k] == 0 || continue
                    (!req_eq && rsense[k] == 0) && continue
                    row_ok(k) || return false
                end
            end
            return true
        end
        function close_all!()
            for L in 1:maxlvl
                for i in auxby[L]
                    val[i] = compute_aux(i)
                end
            end
        end
        function objval()
            z = 0.0
            for i in 1:nv
                z += mincost[i] * val[i]
            end
            return z
        end
        function dget(d, nm)
            d isa AbstractDict || return 0.0
            v = get(d, nm, nothing)
            return v isa Real ? Float64(v) : 0.0
        end
        function mkvars()
            out = Dict{String,Float64}()
            for i in 1:nv
                v = val[i]
                isint[i] && (v = round(v))
                v = min(max(v, lbv[i]), ubv[i]) + 0.0
                out[vname[i]] = v
            end
            for nm in lr.original.variable_names
                haskey(out, string(nm)) || (out[string(nm)] = 0.0)
            end
            return out
        end
        yinfo = Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}()
        xinfo = Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}()
        yidx = Dict{Tuple{Int,Int,Int},Int}()
        xidx = Dict{Tuple{Int,Int,Int},Int}()
        xshift = Dict{Int,Int}()
        yshift = Dict{Int,Int}()
        for i in 1:nv
            lvl[i] == 0 || continue
            parts = split(vname[i], '_')
            length(parts) == 4 || continue
            a = tryparse(Int, parts[2]); b = tryparse(Int, parts[3]); c = tryparse(Int, parts[4])
            (a === nothing || b === nothing || c === nothing) && continue
            if parts[1] == "y"
                push!(get!(yinfo, (a, c), Tuple{Int,Int}[]), (b, i))
                yidx[(a, b, c)] = i
                yshift[i] = c
            elseif parts[1] == "x"
                push!(get!(xinfo, (a, c), Tuple{Int,Int}[]), (b, i))
                xidx[(a, b, c)] = i
                xshift[i] = c
            end
        end
        for vv in values(yinfo)
            sort!(vv)
        end
        for vv in values(xinfo)
            sort!(vv)
        end
        early = sort(unique([kk[2] for kk in keys(yinfo)]))
        shifts = sort(unique([kk[2] for kk in keys(xinfo)]))
        pats_y = Dict{Int,Vector{Int}}(s1 => Int[] for s1 in early)
        for kk in keys(yinfo)
            push!(pats_y[kk[2]], kk[1])
        end
        for s1 in early
            sort!(pats_y[s1])
        end
        pats_x = Dict{Int,Vector{Int}}(t1 => Int[] for t1 in shifts)
        for kk in keys(xinfo)
            push!(pats_x[kk[2]], kk[1])
        end
        for t1 in shifts
            sort!(pats_x[t1])
        end
        sroom_map = Dict{Int,Int}()
        for k in 1:nr
            length(rterms[k]) == 3 || continue
            xs = 0
            ys = 0
            for (i, c) in rterms[k]
                haskey(xshift, i) && (xs = xshift[i])
                haskey(yshift, i) && (ys = yshift[i])
            end
            (xs > 0 && ys > 0 && !haskey(sroom_map, xs)) && (sroom_map[xs] = ys)
        end
        sroom(tt) = haskey(sroom_map, tt) ? sroom_map[tt] : tt - mod(tt - 1, 3)
        function room_of(p::Int, s::Int)
            v = get(yinfo, (p, s), nothing)
            v === nothing && return 0
            for (r, i) in v
                val[i] > 0.5 && return r
            end
            return 0
        end
        function nurse_of(p::Int, t::Int)
            v = get(xinfo, (p, t), nothing)
            v === nothing && return 0
            for (n, i) in v
                val[i] > 0.5 && return n
            end
            return 0
        end
        for i in 1:nv
            if lvl[i] == 0
                x0 = dget(fsvars, vname[i])
                val[i] = isint[i] ? round(x0) : x0
            end
        end
        close_all!()
        commit!()
        full_ok() || return fallback
        fsobj = 0.0
        for i in 1:nv
            fsobj += mincost[i] * dget(fsvars, vname[i])
        end
        cur = Ref(objval())
        Nmax = 0
        for vv in values(xinfo), (n1, i1) in vv
            Nmax = max(Nmax, n1)
        end
        cntv = zeros(Int, max(Nmax, 1))
        nurses_t = Dict{Int,Vector{Int}}()
        for t1 in shifts
            ns1 = Set{Int}()
            for p1 in pats_x[t1], (n1, i1) in xinfo[(p1, t1)]
                push!(ns1, n1)
            end
            nurses_t[t1] = sort(collect(ns1))
        end
        day_shifts = Dict{Int,Vector{Int}}(s1 => Int[] for s1 in early)
        for t1 in shifts
            sr1 = sroom(t1)
            haskey(day_shifts, sr1) && push!(day_shifts[sr1], t1)
        end
        function pick_nurse(t::Int, s::Int, r::Int, e1::Int, e2::Int, dflt::Int)
            fill!(cntv, 0)
            for q in pats_x[t]
                (q == e1 || q == e2) && continue
                room_of(q, s) == r || continue
                n = nurse_of(q, t)
                n > 0 && (cntv[n] += 1)
            end
            bn = dflt
            bc = 0
            for n in 1:length(cntv)
                if cntv[n] > bc
                    bc = cntv[n]
                    bn = n
                end
            end
            return bn
        end
        function try_move!(chi::Vector{Int}, chv::Vector{Float64})
            m = length(undo_i)
            d = apply!(chi, chv)
            if d < -1e-7 && prim_ok(chi, true)
                cur[] += d
                commit!()
                return true
            end
            undo_to!(m)
            return false
        end
        function force_move!(chi::Vector{Int}, chv::Vector{Float64})
            m = length(undo_i)
            d = apply!(chi, chv)
            if prim_ok(chi, true)
                cur[] += d
                commit!()
                return true
            end
            undo_to!(m)
            return false
        end
        function relocate_ch(p::Int, s::Int, r2::Int)
            r = room_of(p, s)
            (r == 0 || r == r2 || !haskey(yidx, (p, r2, s))) && return nothing
            chi = [yidx[(p, r, s)], yidx[(p, r2, s)]]
            chv = [0.0, 1.0]
            for t in day_shifts[s]
                haskey(xinfo, (p, t)) || continue
                cn = nurse_of(p, t)
                nn = pick_nurse(t, s, r2, p, 0, cn)
                if cn > 0 && nn != cn && haskey(xidx, (p, nn, t))
                    push!(chi, xidx[(p, cn, t)]); push!(chv, 0.0)
                    push!(chi, xidx[(p, nn, t)]); push!(chv, 1.0)
                end
            end
            return (chi, chv)
        end
        function swap_ch(p::Int, q::Int, s::Int)
            rp = room_of(p, s)
            rq = room_of(q, s)
            (rp == 0 || rq == 0 || rp == rq) && return nothing
            (haskey(yidx, (p, rq, s)) && haskey(yidx, (q, rp, s))) || return nothing
            chi = [yidx[(p, rp, s)], yidx[(p, rq, s)], yidx[(q, rq, s)], yidx[(q, rp, s)]]
            chv = [0.0, 1.0, 0.0, 1.0]
            for t in day_shifts[s]
                hp = haskey(xinfo, (p, t))
                hq = haskey(xinfo, (q, t))
                np_ = hp ? nurse_of(p, t) : 0
                nq_ = hq ? nurse_of(q, t) : 0
                if hp && np_ > 0
                    nn = pick_nurse(t, s, rq, p, q, nq_ > 0 ? nq_ : np_)
                    if nn != np_ && haskey(xidx, (p, nn, t))
                        push!(chi, xidx[(p, np_, t)]); push!(chv, 0.0)
                        push!(chi, xidx[(p, nn, t)]); push!(chv, 1.0)
                    end
                end
                if hq && nq_ > 0
                    nn = pick_nurse(t, s, rp, p, q, np_ > 0 ? np_ : nq_)
                    if nn != nq_ && haskey(xidx, (q, nn, t))
                        push!(chi, xidx[(q, nq_, t)]); push!(chv, 0.0)
                        push!(chi, xidx[(q, nn, t)]); push!(chv, 1.0)
                    end
                end
            end
            return (chi, chv)
        end
        function blocks_at(t::Int)
            sr = sroom(t)
            bl = Dict{Tuple{Int,Int},Vector{Int}}()
            for p in pats_x[t]
                push!(get!(bl, (nurse_of(p, t), room_of(p, sr)), Int[]), p)
            end
            return bl
        end
        function block_ch!(chi::Vector{Int}, chv::Vector{Float64}, blk::Vector{Int}, n1::Int, n2::Int, t::Int)
            for p in blk
                (haskey(xidx, (p, n2, t)) && haskey(xidx, (p, n1, t))) || return false
                push!(chi, xidx[(p, n1, t)]); push!(chv, 0.0)
                push!(chi, xidx[(p, n2, t)]); push!(chv, 1.0)
            end
            return true
        end
        function block_pass(t::Int)
            any_imp = false
            while time() < deadline
                bl = blocks_at(t)
                bk = sort(collect(keys(bl)))
                imp = false
                for b in bk
                    for n2 in nurses_t[t]
                        n2 == b[1] && continue
                        time() > deadline && return any_imp
                        chi = Int[]
                        chv = Float64[]
                        block_ch!(chi, chv, bl[b], b[1], n2, t) || continue
                        if try_move!(chi, chv)
                            imp = true
                            break
                        end
                    end
                    imp && break
                end
                if !imp
                    for a in 1:length(bk), c in (a + 1):length(bk)
                        bk[a][1] == bk[c][1] && continue
                        time() > deadline && return any_imp
                        chi = Int[]
                        chv = Float64[]
                        block_ch!(chi, chv, bl[bk[a]], bk[a][1], bk[c][1], t) || continue
                        block_ch!(chi, chv, bl[bk[c]], bk[c][1], bk[a][1], t) || continue
                        if try_move!(chi, chv)
                            imp = true
                            break
                        end
                    end
                end
                imp || break
                any_imp = true
            end
            return any_imp
        end
        enum_cap = 1000
        function enum_pass(t::Int)
            ns = nurses_t[t]
            length(ns) <= 1 && return false
            sr = sroom(t)
            rb = Dict{Int,Vector{Int}}()
            for p in pats_x[t]
                r = room_of(p, sr)
                push!(get!(rb, r > 0 ? r : -p, Int[]), p)
            end
            rk = sort(collect(keys(rb)))
            m = length(rk)
            m == 0 && return false
            allowed = Vector{Vector{Int}}(undef, m)
            total = 1
            for j in 1:m
                blk = rb[rk[j]]
                al = Int[]
                for n in ns
                    all(p -> haskey(xidx, (p, n, t)), blk) && push!(al, n)
                end
                isempty(al) && return false
                allowed[j] = al
                total *= length(al)
                total > enum_cap && return false
            end
            idx = ones(Int, m)
            bestd = -1e-7
            bestc = Int[]
            cnt = 0
            while true
                cnt += 1
                if (cnt & 15) == 0 && time() > deadline
                    break
                end
                chi = Int[]
                chv = Float64[]
                for j in 1:m
                    a = allowed[j][idx[j]]
                    for p in rb[rk[j]]
                        cn = nurse_of(p, t)
                        if cn != a
                            if cn > 0
                                push!(chi, xidx[(p, cn, t)]); push!(chv, 0.0)
                            end
                            push!(chi, xidx[(p, a, t)]); push!(chv, 1.0)
                        end
                    end
                end
                if !isempty(chi)
                    mm = length(undo_i)
                    d = apply!(chi, chv)
                    ok = prim_ok(chi, true)
                    undo_to!(mm)
                    if ok && d < bestd
                        bestd = d
                        bestc = copy(idx)
                    end
                end
                j = 1
                while j <= m
                    idx[j] += 1
                    idx[j] <= length(allowed[j]) && break
                    idx[j] = 1
                    j += 1
                end
                j > m && break
            end
            isempty(bestc) && return false
            chi = Int[]
            chv = Float64[]
            for j in 1:m
                a = allowed[j][bestc[j]]
                for p in rb[rk[j]]
                    cn = nurse_of(p, t)
                    if cn != a
                        if cn > 0
                            push!(chi, xidx[(p, cn, t)]); push!(chv, 0.0)
                        end
                        push!(chi, xidx[(p, a, t)]); push!(chv, 1.0)
                    end
                end
            end
            isempty(chi) && return false
            return try_move!(chi, chv)
        end
        function room_pass(s::Int)
            any_imp = false
            pl = pats_y[s]
            for p in pl
                for (r2, i) in yinfo[(p, s)]
                    time() > deadline && return any_imp
                    ch = relocate_ch(p, s, r2)
                    ch === nothing && continue
                    try_move!(ch[1], ch[2]) && (any_imp = true)
                end
                for q in pl
                    q > p || continue
                    time() > deadline && return any_imp
                    ch = swap_ch(p, q, s)
                    ch === nothing && continue
                    try_move!(ch[1], ch[2]) && (any_imp = true)
                end
            end
            return any_imp
        end
        function local_search!(eset::Vector{Int})
            improved = true
            while improved && time() < deadline
                improved = false
                for s in early
                    time() > deadline && return
                    room_pass(s) && (improved = true)
                end
                for t in shifts
                    time() > deadline && return
                    block_pass(t) && (improved = true)
                end
                if !improved
                    for t in eset
                        time() > deadline && return
                        enum_pass(t) && (improved = true)
                    end
                end
            end
        end
        rng = Ref(UInt64(0x9E3779B97F4A7C15))
        function rnd(n::Int)
            rng[] = rng[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return Int((rng[] >> 33) % UInt64(n)) + 1
        end
        function perturb!()
            touched = Int[]
            kk = 1 + rnd(3)
            for _ in 1:kk
                mv = rnd(3)
                if mv <= 2 && !isempty(early)
                    s = early[rnd(length(early))]
                    pl = pats_y[s]
                    isempty(pl) && continue
                    p = pl[rnd(length(pl))]
                    ch = nothing
                    if mv == 1
                        rooms = yinfo[(p, s)]
                        ch = relocate_ch(p, s, rooms[rnd(length(rooms))][1])
                    else
                        q = pl[rnd(length(pl))]
                        ch = q == p ? nothing : swap_ch(p, q, s)
                    end
                    if ch !== nothing && force_move!(ch[1], ch[2])
                        append!(touched, day_shifts[s])
                    end
                elseif !isempty(shifts)
                    t = shifts[rnd(length(shifts))]
                    bl = blocks_at(t)
                    bk = sort(collect(keys(bl)))
                    isempty(bk) && continue
                    b = bk[rnd(length(bk))]
                    ns = nurses_t[t]
                    isempty(ns) && continue
                    n2 = ns[rnd(length(ns))]
                    n2 == b[1] && continue
                    chi = Int[]
                    chv = Float64[]
                    if block_ch!(chi, chv, bl[b], b[1], n2, t) && force_move!(chi, chv)
                        push!(touched, t)
                    end
                end
            end
            return sort(unique(touched))
        end
        local_search!(shifts)
        bestval = copy(val)
        bestobj = cur[]
        iters = 0
        while time() < deadline
            iters += 1
            ts = perturb!()
            local_search!(ts)
            if cur[] < bestobj - 1e-9
                bestobj = cur[]
                copyto!(bestval, val)
            elseif cur[] > bestobj + 1e-9
                copyto!(val, bestval)
                cur[] = bestobj
            end
            commit!()
        end
        copyto!(val, bestval)
        close_all!()
        commit!()
        fobj = objval()
        if fobj < fsobj - 1e-7 && full_ok()
            return Dict{String,Any}("method" => "agent_generated", "variables" => mkvars(), "diagnostics" => Dict{String,Any}("improved" => true, "objective" => fobj * sgn, "start_objective" => fsobj * sgn, "ils_iters" => iters))
        end
        return fallback
    end
    try
        return body()
    catch
        return fallback
    end
end