function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    if haskey(primal_cfg, "max_runtime_sec")
        bv0 = primal_cfg["max_runtime_sec"]
        if bv0 isa Number
            budget = Float64(bv0)
        end
    end
    rec_deadline = t_start + 0.35 * budget
    mdl = lr.original.model
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    vnames = lr.original.variable_names
    info = Dict{String,NTuple{4,Int}}()
    nmx = 0
    pmx = 0
    kmx = 0
    for nm0 in vnames
        nmq = String(nm0)
        parts = split(nmq, '_')
        if length(parts) == 4 && (parts[1] == "x" || parts[1] == "z" || parts[1] == "w")
            a1 = tryparse(Int, parts[2])
            b1 = tryparse(Int, parts[3])
            c1 = tryparse(Int, parts[4])
            if a1 === nothing || b1 === nothing || c1 === nothing
                continue
            end
            if parts[1] == "x"
                info[nmq] = (1, a1 + 1, b1 + 1, c1 + 1)
                nmx = max(nmx, a1 + 1, b1 + 1)
                pmx = max(pmx, c1 + 1)
            else
                info[nmq] = (parts[1] == "z" ? 3 : 4, a1 + 1, b1 + 1, c1 + 1)
                nmx = max(nmx, a1 + 1)
                pmx = max(pmx, b1 + 1)
                kmx = max(kmx, c1 + 1)
            end
        elseif length(parts) == 3 && parts[1] == "y"
            a1 = tryparse(Int, parts[2])
            b1 = tryparse(Int, parts[3])
            if a1 === nothing || b1 === nothing
                continue
            end
            info[nmq] = (2, a1 + 1, b1 + 1, 0)
            nmx = max(nmx, a1 + 1, b1 + 1)
        end
    end
    n = nmx
    P = pmx
    K = max(kmx, 1)
    vinfo = Dict{VariableRef,NTuple{4,Int}}()
    for v in all_variables(mdl)
        tv = get(info, name(v), nothing)
        if tv !== nothing
            vinfo[v] = tv
        end
    end
    S3 = zeros(n, P, K)
    dd = fill(Inf, n, P, K)
    cz = zeros(n, P, K)
    cw = zeros(n, P, K)
    cx = zeros(n, n, P)
    cy = zeros(n, n)
    wt = fill(-1.0, n, P)
    Acap = fill(Inf, n)
    Bl = fill(n, n)
    objf = objective_function(mdl)
    for (v, cf) in objf.terms
        tv = get(vinfo, v, nothing)
        tv === nothing && continue
        cc = sgn * cf
        if tv[1] == 1
            cx[tv[2], tv[3], tv[4]] += cc
        elseif tv[1] == 2
            cy[tv[2], tv[3]] += cc
        elseif tv[1] == 3
            cz[tv[2], tv[3], tv[4]] += cc
        else
            cw[tv[2], tv[3], tv[4]] += cc
        end
    end
    for (Ft, St) in list_of_constraint_types(mdl)
        fs = string(Ft)
        ss = string(St)
        isle = occursin("LessThan", ss)
        iseq = occursin("EqualTo", ss)
        (isle || iseq) || continue
        if occursin("AffExpr", fs)
            for cref in all_constraints(mdl, Ft, St)
                cn = name(cref)
                if startswith(cn, "c4h") || startswith(cn, "c4b") || startswith(cn, "c4e")
                    continue
                end
                co = constraint_object(cref)
                fn = co.func
                st = co.set
                rhs = (isle ? Float64(st.upper) : Float64(st.value)) - Float64(fn.constant)
                nx = 0; ny = 0; nz = 0; nw = 0; nother = 0
                wtup = (0, 0, 0, 0); wcoef = 0.0; ztup = (0, 0, 0, 0); zcoef = 0.0
                for (v, cf) in fn.terms
                    tt = get(vinfo, v, nothing)
                    if tt === nothing
                        nother += 1
                    elseif tt[1] == 1
                        nx += 1
                    elseif tt[1] == 2
                        ny += 1
                    elseif tt[1] == 3
                        nz += 1
                        ztup = tt
                        zcoef = cf
                    else
                        nw += 1
                        wtup = tt
                        wcoef = cf
                    end
                end
                nother > 0 && continue
                if iseq && nw == 1 && nz == 0 && ny == 0 && wcoef != 0.0
                    for (v, cf) in fn.terms
                        tt = vinfo[v]
                        if tt[1] == 1
                            S3[tt[2], wtup[3], wtup[4]] = -cf / wcoef
                        end
                    end
                elseif isle && nx > 0 && ny == 0 && nz == 0 && nw == 0
                    ii = 0
                    for (v, cf) in fn.terms
                        tt = vinfo[v]
                        ii = tt[2]
                        if tt[2] != tt[3]
                            wt[tt[2], tt[4]] = max(wt[tt[2], tt[4]], cf)
                        end
                    end
                    if ii > 0
                        Acap[ii] = min(Acap[ii], rhs)
                    end
                elseif isle && ny > 0 && nx == 0 && nz == 0 && nw == 0
                    ii = 0
                    for (v, cf) in fn.terms
                        ii = vinfo[v][2]
                    end
                    if ii > 0
                        bb = rhs < n ? Int(floor(rhs + 1e-9)) : n
                        Bl[ii] = min(Bl[ii], bb)
                    end
                elseif isle && nz == 1 && nx == 0 && ny == 0 && nw == 0 && zcoef > 0.0
                    dd[ztup[2], ztup[3], ztup[4]] = min(dd[ztup[2], ztup[3], ztup[4]], rhs / zcoef)
                end
            end
        elseif occursin("VariableRef", fs) && isle
            for cref in all_constraints(mdl, Ft, St)
                co = constraint_object(cref)
                tt = get(vinfo, co.func, nothing)
                if tt !== nothing && tt[1] == 3
                    dd[tt[2], tt[3], tt[4]] = min(dd[tt[2], tt[3], tt[4]], Float64(co.set.upper))
                end
            end
        end
    end
    for a in 1:n, p in 1:P
        if wt[a, p] < 0.0
            wt[a, p] = sum(S3[a, p, k] for k in 1:K)
        end
    end
    function gval(i::Int, p::Int, k::Int, R::Float64)
        local c0 = cz[i, p, k]
        return (c0 > 0.0 ? c0 * min(dd[i, p, k], R) : 0.0) + cw[i, p, k] * R
    end
    function mdelta(recv::Array{Float64,3}, a::Int, p::Int, fr::Int, to::Int)
        fr == to && return 0.0
        local dl = cx[a, to, p] - cx[a, fr, p]
        for k in 1:K
            local sv = S3[a, p, k]
            sv == 0.0 && continue
            local R1 = recv[fr, p, k]
            local R2 = recv[to, p, k]
            dl += gval(fr, p, k, R1 - sv) - gval(fr, p, k, R1) + gval(to, p, k, R2 + sv) - gval(to, p, k, R2)
        end
        return dl
    end
    function compute_recv!(recv::Array{Float64,3}, dest::Matrix{Int})
        fill!(recv, 0.0)
        for a in 1:n, p in 1:P
            local j0 = dest[a, p]
            for k in 1:K
                recv[j0, p, k] += S3[a, p, k]
            end
        end
        return recv
    end
    function domove!(recv::Array{Float64,3}, dest::Matrix{Int}, a::Int, p::Int, to::Int)
        local fr = dest[a, p]
        fr == to && return nothing
        for k in 1:K
            recv[fr, p, k] -= S3[a, p, k]
            recv[to, p, k] += S3[a, p, k]
        end
        dest[a, p] = to
        return nothing
    end
    function total_obj(dest::Matrix{Int}, recv::Array{Float64,3})
        local val = 0.0
        for i in 1:n, p in 1:P, k in 1:K
            val += gval(i, p, k, recv[i, p, k])
        end
        local used = falses(n, n)
        for a in 1:n, p in 1:P
            local j0 = dest[a, p]
            val += cx[a, j0, p]
            if j0 != a
                used[a, j0] = true
            end
        end
        for a in 1:n, j in 1:n
            if used[a, j]
                val += cy[a, j]
            end
        end
        return val
    end
    xv = zeros(n, n, P)
    yv = zeros(n, n)
    function seed_dest(dct)
        fill!(xv, 0.0)
        fill!(yv, 0.0)
        for (kk, vv) in dct
            local tt = get(info, string(kk), nothing)
            tt === nothing && continue
            local val = vv isa Number ? Float64(vv) : 0.0
            if tt[1] == 1
                xv[tt[2], tt[3], tt[4]] = val
            elseif tt[1] == 2
                yv[tt[2], tt[3]] = val
            end
        end
        local dest = zeros(Int, n, P)
        for a in 1:n, p in 1:P
            local bj = a
            local bvv = xv[a, a, p]
            for j in 1:n
                j == a && continue
                if xv[a, j, p] > bvv + 1e-9
                    bvv = xv[a, j, p]
                    bj = j
                end
            end
            dest[a, p] = bj
        end
        return dest
    end
    function repair(d0::Matrix{Int}, yvl::Matrix{Float64}, mode::Int)
        local dest = copy(d0)
        local recv = zeros(n, P, K)
        compute_recv!(recv, dest)
        local score = zeros(n)
        local has = falses(n)
        for i in 1:n
            fill!(score, 0.0)
            fill!(has, false)
            for p in 1:P
                local j0 = dest[i, p]
                j0 == i && continue
                has[j0] = true
                score[j0] += mode == 1 ? wt[i, p] : -mdelta(recv, i, p, j0, i)
            end
            local cands = Int[]
            for j in 1:n
                if has[j] && (mode == 1 || score[j] > 1e-9)
                    push!(cands, j)
                end
            end
            sort!(cands, by = j -> (-score[j], -yvl[i, j], j))
            local keep = falses(n)
            for t in 1:min(Bl[i], length(cands))
                keep[cands[t]] = true
            end
            for p in 1:P
                local j1 = dest[i, p]
                if j1 != i && !keep[j1]
                    domove!(recv, dest, i, p, i)
                end
            end
            local outs = 0.0
            for p in 1:P
                if dest[i, p] != i
                    outs += wt[i, p]
                end
            end
            while outs > Acap[i] + 1e-9
                local bp = 0
                local br = Inf
                for p in 1:P
                    local j2 = dest[i, p]
                    (j2 == i || wt[i, p] <= 0.0) && continue
                    local gg = -mdelta(recv, i, p, j2, i)
                    local ratio = gg / wt[i, p]
                    if ratio < br
                        br = ratio
                        bp = p
                    end
                end
                bp == 0 && break
                outs -= wt[i, bp]
                domove!(recv, dest, i, bp, i)
            end
        end
        return dest, recv
    end
    function build_vals(dest::Matrix{Int})
        local recv = zeros(n, P, K)
        compute_recv!(recv, dest)
        local used = falses(n, n)
        for a in 1:n, p in 1:P
            if dest[a, p] != a
                used[a, dest[a, p]] = true
            end
        end
        local vals = Dict{String,Float64}()
        for nm1 in vnames
            local nmv = String(nm1)
            local tt = get(info, nmv, nothing)
            if tt === nothing
                local vr = variable_by_name(mdl, nmv)
                local v0 = 0.0
                if vr !== nothing
                    if has_lower_bound(vr)
                        v0 = max(v0, lower_bound(vr))
                    end
                    if has_upper_bound(vr)
                        v0 = min(v0, upper_bound(vr))
                    end
                    if is_integer(vr) || is_binary(vr)
                        v0 = round(v0)
                    end
                end
                vals[nmv] = v0
            elseif tt[1] == 1
                vals[nmv] = dest[tt[2], tt[4]] == tt[3] ? 1.0 : 0.0
            elseif tt[1] == 2
                vals[nmv] = used[tt[2], tt[3]] ? 1.0 : 0.0
            elseif tt[1] == 3
                local Rz = recv[tt[2], tt[3], tt[4]]
                vals[nmv] = cz[tt[2], tt[3], tt[4]] > 0.0 ? max(0.0, min(dd[tt[2], tt[3], tt[4]], Rz)) : 0.0
            else
                vals[nmv] = recv[tt[2], tt[3], tt[4]]
            end
        end
        return vals
    end
    seed_dicts = Any[]
    rv = get(raw_data, "variables", nothing)
    if rv isa AbstractDict
        push!(seed_dicts, rv)
    end
    ag = get(raw_data, "aggregate_primal", nothing)
    if ag isa AbstractDict
        agv = get(ag, "variables", nothing)
        if agv isa AbstractDict
            push!(seed_dicts, agv)
        end
    end
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector
        ncount = 0
        for idx in length(its):-1:1
            ncount >= 30 && break
            itd = its[idx]
            itd isa AbstractDict || continue
            ivd = get(itd, "variables", nothing)
            ivd isa AbstractDict || continue
            push!(seed_dicts, ivd)
            ncount += 1
        end
    end
    best_dest = zeros(Int, 0, 0)
    best_val = -Inf
    best_seed = 0
    best_mode = 0
    nseeds = 0
    seen = Set{UInt}()
    for si in 1:length(seed_dicts)
        if si > 2 && time() > rec_deadline
            break
        end
        d0 = seed_dest(seed_dicts[si])
        yl = copy(yv)
        hd = hash(d0)
        if hd in seen
            continue
        end
        push!(seen, hd)
        nseeds += 1
        for mode in 1:2
            dst, rcv = repair(d0, yl, mode)
            val = total_obj(dst, rcv)
            if val > best_val + 1e-9
                best_val = val
                best_dest = dst
                best_seed = si
                best_mode = mode
            end
        end
    end
    if size(best_dest, 1) == 0
        best_dest = zeros(Int, n, P)
        for a in 1:n, p in 1:P
            best_dest[a, p] = a
        end
        rc0 = zeros(n, P, K)
        compute_recv!(rc0, best_dest)
        best_val = total_obj(best_dest, rc0)
    end
    vals = build_vals(best_dest)
    diag = Dict{String,Any}("n_seeds" => nseeds, "best_seed" => best_seed, "best_mode" => best_mode, "objective" => sgn * best_val, "time" => time() - t_start)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = 30.0
    if haskey(primal_cfg, "max_runtime_sec")
        bv0 = primal_cfg["max_runtime_sec"]
        if bv0 isa Number
            budget = Float64(bv0)
        end
    end
    deadline = t_start + max(0.0, 0.85 * budget - 0.4)
    fs_out = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fs_out[string(kk)] = Float64(vv)
    end
    mdl = lr.original.model
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    vnames = lr.original.variable_names
    info = Dict{String,NTuple{4,Int}}()
    nmx = 0
    pmx = 0
    kmx = 0
    for nm0 in vnames
        nmq = String(nm0)
        parts = split(nmq, '_')
        if length(parts) == 4 && (parts[1] == "x" || parts[1] == "z" || parts[1] == "w")
            a1 = tryparse(Int, parts[2])
            b1 = tryparse(Int, parts[3])
            c1 = tryparse(Int, parts[4])
            if a1 === nothing || b1 === nothing || c1 === nothing
                continue
            end
            if parts[1] == "x"
                info[nmq] = (1, a1 + 1, b1 + 1, c1 + 1)
                nmx = max(nmx, a1 + 1, b1 + 1)
                pmx = max(pmx, c1 + 1)
            else
                info[nmq] = (parts[1] == "z" ? 3 : 4, a1 + 1, b1 + 1, c1 + 1)
                nmx = max(nmx, a1 + 1)
                pmx = max(pmx, b1 + 1)
                kmx = max(kmx, c1 + 1)
            end
        elseif length(parts) == 3 && parts[1] == "y"
            a1 = tryparse(Int, parts[2])
            b1 = tryparse(Int, parts[3])
            if a1 === nothing || b1 === nothing
                continue
            end
            info[nmq] = (2, a1 + 1, b1 + 1, 0)
            nmx = max(nmx, a1 + 1, b1 + 1)
        end
    end
    n = nmx
    P = pmx
    K = max(kmx, 1)
    function keep_input(reason::String)
        return Dict{String,Any}("method" => "agent_generated", "variables" => fs_out, "diagnostics" => Dict{String,Any}("result" => reason))
    end
    if n == 0 || P == 0
        return keep_input("no_structure")
    end
    vinfo = Dict{VariableRef,NTuple{4,Int}}()
    for v in all_variables(mdl)
        tv = get(info, name(v), nothing)
        if tv !== nothing
            vinfo[v] = tv
        end
    end
    S3 = zeros(n, P, K)
    dd = fill(Inf, n, P, K)
    cz = zeros(n, P, K)
    cw = zeros(n, P, K)
    cx = zeros(n, n, P)
    cy = zeros(n, n)
    wt = fill(-1.0, n, P)
    Acap = fill(Inf, n)
    Bl = fill(n, n)
    objf = objective_function(mdl)
    base_true = 0.0
    for (v, cf) in objf.terms
        base_true += sgn * cf * get(fs_out, name(v), 0.0)
        tv = get(vinfo, v, nothing)
        tv === nothing && continue
        cc = sgn * cf
        if tv[1] == 1
            cx[tv[2], tv[3], tv[4]] += cc
        elseif tv[1] == 2
            cy[tv[2], tv[3]] += cc
        elseif tv[1] == 3
            cz[tv[2], tv[3], tv[4]] += cc
        else
            cw[tv[2], tv[3], tv[4]] += cc
        end
    end
    for (Ft, St) in list_of_constraint_types(mdl)
        fs = string(Ft)
        ss = string(St)
        isle = occursin("LessThan", ss)
        iseq = occursin("EqualTo", ss)
        (isle || iseq) || continue
        if occursin("AffExpr", fs)
            for cref in all_constraints(mdl, Ft, St)
                cn = name(cref)
                if startswith(cn, "c4h") || startswith(cn, "c4b") || startswith(cn, "c4e")
                    continue
                end
                co = constraint_object(cref)
                fn = co.func
                st = co.set
                rhs = (isle ? Float64(st.upper) : Float64(st.value)) - Float64(fn.constant)
                nx = 0; ny = 0; nz = 0; nw = 0; nother = 0
                wtup = (0, 0, 0, 0); wcoef = 0.0; ztup = (0, 0, 0, 0); zcoef = 0.0
                for (v, cf) in fn.terms
                    tt = get(vinfo, v, nothing)
                    if tt === nothing
                        nother += 1
                    elseif tt[1] == 1
                        nx += 1
                    elseif tt[1] == 2
                        ny += 1
                    elseif tt[1] == 3
                        nz += 1
                        ztup = tt
                        zcoef = cf
                    else
                        nw += 1
                        wtup = tt
                        wcoef = cf
                    end
                end
                nother > 0 && continue
                if iseq && nw == 1 && nz == 0 && ny == 0 && wcoef != 0.0
                    for (v, cf) in fn.terms
                        tt = vinfo[v]
                        if tt[1] == 1
                            S3[tt[2], wtup[3], wtup[4]] = -cf / wcoef
                        end
                    end
                elseif isle && nx > 0 && ny == 0 && nz == 0 && nw == 0
                    ii = 0
                    for (v, cf) in fn.terms
                        tt = vinfo[v]
                        ii = tt[2]
                        if tt[2] != tt[3]
                            wt[tt[2], tt[4]] = max(wt[tt[2], tt[4]], cf)
                        end
                    end
                    if ii > 0
                        Acap[ii] = min(Acap[ii], rhs)
                    end
                elseif isle && ny > 0 && nx == 0 && nz == 0 && nw == 0
                    ii = 0
                    for (v, cf) in fn.terms
                        ii = vinfo[v][2]
                    end
                    if ii > 0
                        bb = rhs < n ? Int(floor(rhs + 1e-9)) : n
                        Bl[ii] = min(Bl[ii], bb)
                    end
                elseif isle && nz == 1 && nx == 0 && ny == 0 && nw == 0 && zcoef > 0.0
                    dd[ztup[2], ztup[3], ztup[4]] = min(dd[ztup[2], ztup[3], ztup[4]], rhs / zcoef)
                end
            end
        elseif occursin("VariableRef", fs) && isle
            for cref in all_constraints(mdl, Ft, St)
                co = constraint_object(cref)
                tt = get(vinfo, co.func, nothing)
                if tt !== nothing && tt[1] == 3
                    dd[tt[2], tt[3], tt[4]] = min(dd[tt[2], tt[3], tt[4]], Float64(co.set.upper))
                end
            end
        end
    end
    for a in 1:n, p in 1:P
        if wt[a, p] < 0.0
            wt[a, p] = sum(S3[a, p, k] for k in 1:K)
        end
    end
    EPS = 1e-7
    LIM = 20000
    function gval(i::Int, p::Int, k::Int, R::Float64)
        local c0 = cz[i, p, k]
        return (c0 > 0.0 ? c0 * min(dd[i, p, k], R) : 0.0) + cw[i, p, k] * R
    end
    function mdelta(recv::Array{Float64,3}, a::Int, p::Int, fr::Int, to::Int)
        fr == to && return 0.0
        local dl = cx[a, to, p] - cx[a, fr, p]
        for k in 1:K
            local sv = S3[a, p, k]
            sv == 0.0 && continue
            local R1 = recv[fr, p, k]
            local R2 = recv[to, p, k]
            dl += gval(fr, p, k, R1 - sv) - gval(fr, p, k, R1) + gval(to, p, k, R2 + sv) - gval(to, p, k, R2)
        end
        return dl
    end
    function compute_recv!(recv::Array{Float64,3}, dst::Matrix{Int})
        fill!(recv, 0.0)
        for a in 1:n, p in 1:P
            local j0 = dst[a, p]
            for k in 1:K
                recv[j0, p, k] += S3[a, p, k]
            end
        end
        return recv
    end
    function total_obj(dst::Matrix{Int}, recv::Array{Float64,3})
        local val = 0.0
        for i in 1:n, p in 1:P, k in 1:K
            val += gval(i, p, k, recv[i, p, k])
        end
        local used = falses(n, n)
        for a in 1:n, p in 1:P
            local j0 = dst[a, p]
            val += cx[a, j0, p]
            if j0 != a
                used[a, j0] = true
            end
        end
        for a in 1:n, j in 1:n
            if used[a, j]
                val += cy[a, j]
            end
        end
        return val
    end
    dest = zeros(Int, n, P)
    bx = fill(-1.0, n, P)
    for (kk, vv) in fs_out
        tv = get(info, kk, nothing)
        if tv !== nothing && tv[1] == 1 && vv > bx[tv[2], tv[4]]
            bx[tv[2], tv[4]] = vv
            dest[tv[2], tv[4]] = tv[3]
        end
    end
    for a in 1:n, p in 1:P
        if dest[a, p] == 0
            dest[a, p] = a
        end
    end
    recv = zeros(n, P, K)
    cnt = zeros(Int, n, n)
    nl = zeros(Int, n)
    outv = zeros(n)
    function set_state!(dsrc::Matrix{Int})
        copyto!(dest, dsrc)
        compute_recv!(recv, dest)
        fill!(cnt, 0)
        fill!(nl, 0)
        fill!(outv, 0.0)
        for a in 1:n, p in 1:P
            local j0 = dest[a, p]
            if j0 != a
                if cnt[a, j0] == 0
                    nl[a] += 1
                end
                cnt[a, j0] += 1
                outv[a] += wt[a, p]
            end
        end
        return nothing
    end
    set_state!(copy(dest))
    for a in 1:n
        if outv[a] > Acap[a] + 1e-6 || nl[a] > Bl[a]
            return keep_input("input_not_reconstructible")
        end
    end
    function apply!(a::Int, p::Int, to::Int)
        local fr = dest[a, p]
        fr == to && return nothing
        for k in 1:K
            recv[fr, p, k] -= S3[a, p, k]
            recv[to, p, k] += S3[a, p, k]
        end
        if fr != a
            cnt[a, fr] -= 1
            if cnt[a, fr] == 0
                nl[a] -= 1
            end
            outv[a] -= wt[a, p]
        end
        if to != a
            if cnt[a, to] == 0
                nl[a] += 1
            end
            cnt[a, to] += 1
            outv[a] += wt[a, p]
        end
        dest[a, p] = to
        return nothing
    end
    capvals = [isfinite(Acap[a]) ? min(LIM, Int(floor(max(Acap[a], 0.0) + 1e-9))) : 0 for a in 1:n]
    Cmax = maximum(capvals)
    dpv = zeros(Cmax + 1)
    takeb = falses(P, Cmax + 1)
    itp = zeros(Int, P)
    itw = zeros(Int, P)
    itwr = zeros(P)
    itv = zeros(P)
    selb = falses(P)
    bestsel = falses(P)
    remb = zeros(Int, P)
    ubarr = zeros(n)
    rs = Ref{UInt64}(UInt64(0x9E3779B97F4A7C15) + UInt64(n) * UInt64(1000003) + UInt64(P) * UInt64(7919) + UInt64(K))
    function rnd(m::Int)
        m <= 1 && return 0
        rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rs[] >> 33) % UInt64(m))
    end
    function knap!(sel::BitVector, m::Int, res::Float64)
        fill!(sel, false)
        local sw = 0.0
        local sv = 0.0
        for t in 1:m
            sw += itwr[t]
            sv += itv[t]
        end
        if !isfinite(res) || sw <= res + 1e-9
            for t in 1:m
                sel[itp[t]] = true
            end
            return sv
        end
        res < 0.0 && return 0.0
        local Cr = floor(res + 1e-9)
        local f = 1.0
        local C = 0
        if Cr > LIM
            f = Cr / LIM
            C = LIM
        else
            C = Int(Cr)
        end
        C = min(C, Cmax)
        for t in 1:m
            local wv = f == 1.0 ? ceil(itwr[t] - 1e-9) : ceil(itwr[t] / f)
            itw[t] = Int(max(wv, 0.0))
        end
        for c in 0:C
            dpv[c + 1] = 0.0
        end
        for t in 1:m
            local w = itw[t]
            local v = itv[t]
            for c in C:-1:0
                takeb[t, c + 1] = false
                if c >= w
                    local nv = dpv[c - w + 1] + v
                    if nv > dpv[c + 1] + 1e-12
                        dpv[c + 1] = nv
                        takeb[t, c + 1] = true
                    end
                end
            end
        end
        local cc = C
        local tot = 0.0
        for t in m:-1:1
            if takeb[t, cc + 1]
                sel[itp[t]] = true
                cc -= itw[t]
                tot += itv[t]
            end
        end
        return tot
    end
    function gather!(i::Int, j::Int)
        local m = 0
        for p in 1:P
            dest[i, p] == i || continue
            local v = mdelta(recv, i, p, i, j)
            if v > 1e-12
                m += 1
                itp[m] = p
                itv[m] = v
                itwr[m] = wt[i, p]
            end
        end
        return m
    end
    function reopt_slot(i::Int, j0::Int)
        local m0 = 0
        if j0 != 0
            for p in 1:P
                if dest[i, p] == j0
                    m0 += 1
                    remb[m0] = p
                end
            end
            for t in 1:m0
                apply!(i, remb[t], i)
            end
        end
        local origv = 0.0
        if j0 != 0 && m0 > 0
            for t in 1:m0
                origv += mdelta(recv, i, remb[t], i, j0)
            end
            origv += cy[i, j0]
        end
        local res = Acap[i] - outv[i]
        local bestv = origv
        local bestj = -1
        if 0.0 > bestv + EPS
            bestv = 0.0
            bestj = 0
        end
        for j in 1:n
            (j == i || cnt[i, j] > 0) && continue
            local m = gather!(i, j)
            m == 0 && continue
            local ub = cy[i, j]
            for t in 1:m
                ub += itv[t]
            end
            ub <= bestv + EPS && continue
            local val = knap!(selb, m, res) + cy[i, j]
            if val > bestv + EPS && any(selb)
                bestv = val
                bestj = j
                copyto!(bestsel, selb)
            end
        end
        if bestj == -1
            for t in 1:m0
                apply!(i, remb[t], j0)
            end
            return 0.0
        end
        if bestj > 0
            for p in 1:P
                if bestsel[p]
                    apply!(i, p, bestj)
                end
            end
        end
        return bestv - origv
    end
    function best_resp(i::Int)
        Bl[i] <= 0 && return 0.0
        local gsum = 0.0
        local sl = Int[]
        for j in 1:n
            if j != i && cnt[i, j] > 0
                push!(sl, j)
            end
        end
        if nl[i] < Bl[i]
            push!(sl, 0)
        end
        for j0 in sl
            if j0 == 0
                nl[i] < Bl[i] || continue
            else
                cnt[i, j0] > 0 || continue
            end
            gsum += reopt_slot(i, j0)
        end
        return gsum
    end
    function pair_scan!()
        local found = 0
        for p in 1:P
            time() >= deadline && break
            for a in 1:n
                local fr1 = dest[a, p]
                for to1 in 1:n
                    to1 == fr1 && continue
                    (to1 == a || cnt[a, to1] > 0) || continue
                    local no1 = outv[a] + (to1 != a ? wt[a, p] : 0.0) - (fr1 != a ? wt[a, p] : 0.0)
                    no1 > Acap[a] + 1e-9 && continue
                    local d1 = mdelta(recv, a, p, fr1, to1)
                    if d1 > EPS
                        apply!(a, p, to1)
                        found += 1
                        break
                    end
                    apply!(a, p, to1)
                    local bc = 0
                    local bt = 0
                    local bd = EPS - d1
                    for c in 1:n
                        c == a && continue
                        local fr2 = dest[c, p]
                        for to2 in 1:n
                            to2 == fr2 && continue
                            (to2 == c || cnt[c, to2] > 0) || continue
                            (fr2 == fr1 || fr2 == to1 || to2 == fr1 || to2 == to1) || continue
                            local no2 = outv[c] + (to2 != c ? wt[c, p] : 0.0) - (fr2 != c ? wt[c, p] : 0.0)
                            no2 > Acap[c] + 1e-9 && continue
                            local d2 = mdelta(recv, c, p, fr2, to2)
                            if d2 > bd
                                bd = d2
                                bc = c
                                bt = to2
                            end
                        end
                    end
                    if bc > 0
                        apply!(bc, p, bt)
                        found += 1
                        break
                    else
                        apply!(a, p, fr1)
                    end
                end
            end
        end
        return found
    end
    function descent!()
        local nm = 0
        while time() < deadline
            local imp = false
            for i in 1:n
                time() >= deadline && break
                local g = best_resp(i)
                if g > EPS
                    imp = true
                    nm += 1
                end
            end
            if !imp && time() < deadline
                local f = pair_scan!()
                if f > 0
                    imp = true
                    nm += f
                end
            end
            imp || break
        end
        return nm
    end
    function perturb!(i::Int)
        Bl[i] <= 0 && return nothing
        local links = Int[]
        for j in 1:n
            if j != i && cnt[i, j] > 0
                push!(links, j)
            end
        end
        local j0 = 0
        if !isempty(links)
            j0 = links[rnd(length(links)) + 1]
            for p in 1:P
                if dest[i, p] == j0
                    apply!(i, p, i)
                end
            end
        end
        nl[i] >= Bl[i] && return nothing
        rnd(5) == 0 && return nothing
        local cands = Int[]
        for j in 1:n
            if j != i && j != j0 && cnt[i, j] == 0
                local m = gather!(i, j)
                local ub = 0.0
                for t in 1:m
                    ub += itv[t]
                end
                ubarr[j] = ub
                if m > 0
                    push!(cands, j)
                end
            end
        end
        isempty(cands) && return nothing
        sort!(cands, by = j -> (-ubarr[j], j))
        local jn = cands[rnd(min(6, length(cands))) + 1]
        local m2 = gather!(i, jn)
        m2 == 0 && return nothing
        knap!(selb, m2, Acap[i] - outv[i])
        for p in 1:P
            if selb[p]
                apply!(i, p, jn)
            end
        end
        return nothing
    end
    best_obj = -Inf
    best_dest = copy(dest)
    cur_obj = -Inf
    prev = copy(dest)
    iters = 0
    nbest = 0
    nmoves = 0
    errflag = false
    try
        nmoves += descent!()
        cur_obj = total_obj(dest, recv)
        best_obj = cur_obj
        copyto!(best_dest, dest)
        T0 = 3e-4 * max(abs(cur_obj), 1.0)
        last_best_it = 0
        t_ils = time()
        while time() < deadline
            iters += 1
            copyto!(prev, dest)
            npert = 1 + rnd(2)
            i1 = rnd(n) + 1
            perturb!(i1)
            if npert == 2
                rel = Int[]
                for c in 1:n
                    if c != i1 && (cnt[c, i1] > 0 || cnt[i1, c] > 0)
                        push!(rel, c)
                    end
                end
                if !isempty(rel) && rnd(2) == 0
                    perturb!(rel[rnd(length(rel)) + 1])
                else
                    perturb!(rnd(n) + 1)
                end
            end
            nmoves += descent!()
            newobj = total_obj(dest, recv)
            frac = (time() - t_ils) / max(deadline - t_ils, 1e-6)
            Tcur = T0 * max(0.0, 1.0 - frac)
            if newobj > best_obj + 1e-6
                best_obj = newobj
                copyto!(best_dest, dest)
                last_best_it = iters
                nbest += 1
            end
            if newobj >= cur_obj - Tcur
                cur_obj = newobj
            else
                set_state!(prev)
            end
            if iters - last_best_it > 300
                set_state!(best_dest)
                cur_obj = best_obj
                last_best_it = iters
            end
        end
    catch
        errflag = true
    end
    if best_obj == -Inf
        return keep_input(errflag ? "search_error" : "no_search")
    end
    set_state!(best_dest)
    final_obj = total_obj(dest, recv)
    used = falses(n, n)
    outc = zeros(n)
    for a in 1:n, p in 1:P
        j0 = dest[a, p]
        if j0 != a
            used[a, j0] = true
            outc[a] += wt[a, p]
        end
    end
    for a in 1:n
        nla = 0
        for j in 1:n
            if used[a, j]
                nla += 1
            end
        end
        if outc[a] > Acap[a] + 1e-6 || nla > Bl[a]
            return keep_input("final_check_failed")
        end
    end
    if !(final_obj > base_true + 1e-6)
        return keep_input("no_improvement")
    end
    vals = Dict{String,Float64}()
    for nm1 in vnames
        nmv = String(nm1)
        tt = get(info, nmv, nothing)
        if tt === nothing
            vals[nmv] = get(fs_out, nmv, 0.0)
        elseif tt[1] == 1
            vals[nmv] = dest[tt[2], tt[4]] == tt[3] ? 1.0 : 0.0
        elseif tt[1] == 2
            vals[nmv] = used[tt[2], tt[3]] ? 1.0 : 0.0
        elseif tt[1] == 3
            Rz = recv[tt[2], tt[3], tt[4]]
            vals[nmv] = cz[tt[2], tt[3], tt[4]] > 0.0 ? max(0.0, min(dd[tt[2], tt[3], tt[4]], Rz)) : 0.0
        else
            vals[nmv] = recv[tt[2], tt[3], tt[4]]
        end
    end
    diag = Dict{String,Any}("result" => "improved", "n_moves" => nmoves, "ils_iters" => iters, "n_best" => nbest, "err" => errflag, "objective" => sgn * final_obj, "input_objective" => sgn * base_true, "time" => time() - t_start)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
end