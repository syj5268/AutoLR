function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    cfg = Dict{String,Any}()
    for (kk, vv) in primal_cfg
        cfg[String(kk)] = vv
    end
    cfg["__recover_mode"] = true
    try
        return generated_primal_improvement(lr, raw_data, Dict{String,Float64}(); optimizer=optimizer, primal_cfg=cfg)
    catch err
        vars = Dict{String,Float64}()
        for nm in lr.original.variable_names
            p = split(nm, "_")
            if p[1] == "b" && length(p) == 3 && p[3] == "1"
                vars[nm] = 1.0
            else
                vars[nm] = 0.0
            end
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("fallback" => "zero_flow"))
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
    recover_mode = get(primal_cfg, "__recover_mode", false) === true
    deadline = t0 + (recover_mode ? 0.3 : 0.88) * budget
    vnames = lr.original.variable_names
    fs_out = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fs_out[String(kk)] = Float64(vv)
    end
    try
        model = lr.original.model
        vref = Dict{String,Any}()
        for v in all_variables(model)
            vref[name(v)] = v
        end
        n0 = 0
        kraw = Dict{Int,Int}()
        part0 = false
        for nm in vnames
            p = split(nm, "_")
            if p[1] == "s" && length(p) == 2
                i = tryparse(Int, p[2])
                if i !== nothing
                    n0 = max(n0, i)
                end
            elseif p[1] == "b" && length(p) == 3
                i = tryparse(Int, p[2]); j = tryparse(Int, p[3])
                if i !== nothing && j !== nothing
                    kraw[i] = max(get(kraw, i, 0), j)
                end
            elseif p[1] == "cond1" || p[1] == "cond2"
                part0 = true
            end
        end
        if n0 == 0
            error("no nodes")
        end
        nn = n0
        part = part0
        L0 = 1
        if haskey(vref, "s_1") && has_upper_bound(vref["s_1"])
            L0 = round(Int, upper_bound(vref["s_1"])) + 1
        end
        LL = max(L0, 1)
        kr = [max(get(kraw, i, 1), 1) for i in 1:nn]
        kk = [min(kr[i], LL) for i in 1:nn]
        Tm = zeros(nn, maximum(kr))
        Ssrc = zeros(nn); Ssnk = zeros(nn); Scc = zeros(nn, nn)
        for (Ft, St) in list_of_constraint_types(model)
            Ft == VariableRef && continue
            for cref in all_constraints(model, Ft, St)
                func = constraint_object(cref).func
                func isa GenericAffExpr || continue
                nf = 0; nb = 0; nd = 0; no = 0
                tl = Any[]
                for (vr, c) in func.terms
                    p = split(name(vr), "_")
                    if p[1] == "f"
                        nf += 1
                    elseif p[1] == "b"
                        nb += 1
                    elseif p[1] == "d"
                        nd += 1
                    else
                        no += 1
                    end
                    push!(tl, (p, Float64(c)))
                end
                if nf == 1 && nd == 1 && nb == 0 && no == 0
                    for (p, c) in tl
                        if p[1] == "d" && length(p) == 3
                            u = tryparse(Int, p[2]); w = tryparse(Int, p[3])
                            (u === nothing || w === nothing) && continue
                            if u == 0 && 1 <= w <= nn
                                Ssrc[w] = abs(c)
                            elseif w == nn + 1 && 1 <= u <= nn
                                Ssnk[u] = abs(c)
                            elseif 1 <= u <= nn && 1 <= w <= nn
                                Scc[u, w] = abs(c)
                            end
                        end
                    end
                elseif nb > 0 && nf > 0 && nd == 0 && no == 0
                    for (p, c) in tl
                        if p[1] == "b" && length(p) == 3
                            i = tryparse(Int, p[2]); j = tryparse(Int, p[3])
                            (i === nothing || j === nothing) && continue
                            if 1 <= i <= nn && 1 <= j <= size(Tm, 2)
                                Tm[i, j] = abs(c)
                            end
                        end
                    end
                end
            end
        end
        NN = 2 * nn + 2
        cap = zeros(NN, NN); Fm = zeros(NN, NN)
        parent = zeros(Int, NN); queue = zeros(Int, NN)
        sp = zeros(Int, nn); jp = ones(Int, nn)
        bsp = zeros(Int, nn); bjp = ones(Int, nn)
        curv = Ref(0.0)
        inn(i) = 2 + i
        outn(i) = 2 + nn + i
        function valid(i, l)
            ei = sp[i] + jp[i]
            if part
                return sp[l] <= ei && ei < sp[l] + jp[l]
            else
                return sp[l] == ei
            end
        end
        function evalflow()
            fill!(cap, 0.0); fill!(Fm, 0.0)
            for i in 1:nn
                cap[inn(i), outn(i)] = Tm[i, jp[i]]
                if sp[i] == 0
                    cap[1, inn(i)] = Ssrc[i]
                end
                if sp[i] + jp[i] == LL
                    cap[outn(i), 2] = Ssnk[i]
                end
                for l in 1:nn
                    if l != i && valid(i, l)
                        cap[outn(i), inn(l)] = Scc[i, l]
                    end
                end
            end
            total = 0.0
            while true
                fill!(parent, 0)
                parent[1] = 1
                head = 1; tail = 1; queue[1] = 1
                while head <= tail && parent[2] == 0
                    u = queue[head]; head += 1
                    for w in 1:NN
                        if parent[w] == 0
                            r = cap[u, w] - Fm[u, w]
                            if r > 1e-9 * (1.0 + abs(cap[u, w]))
                                parent[w] = u; tail += 1; queue[tail] = w
                            end
                        end
                    end
                end
                parent[2] == 0 && break
                delta = Inf
                x = 2
                while x != 1
                    u = parent[x]; delta = min(delta, cap[u, x] - Fm[u, x]); x = u
                end
                x = 2
                while x != 1
                    u = parent[x]; Fm[u, x] += delta; Fm[x, u] -= delta; x = u
                end
                total += delta
            end
            return total
        end
        function build_sol()
            evalflow()
            sol = Dict{String,Float64}()
            for nm in vnames
                sol[nm] = 0.0
            end
            obj = 0.0
            for i in 1:nn
                ei = sp[i] + jp[i]
                key = "s_$(i)"
                if haskey(sol, key); sol[key] = Float64(sp[i]); end
                key = "b_$(i)_$(jp[i])"
                if haskey(sol, key); sol[key] = 1.0; end
                if sp[i] == 0
                    key = "d_0_$(i)"
                    if haskey(sol, key); sol[key] = 1.0; end
                    key = "f_0_$(i)"
                    fv = clamp(Fm[1, inn(i)], 0.0, cap[1, inn(i)])
                    if haskey(sol, key); sol[key] = fv; obj += fv; end
                end
                if ei == LL
                    key = "d_$(i)_$(nn + 1)"
                    if haskey(sol, key); sol[key] = 1.0; end
                    key = "f_$(i)_$(nn + 1)"
                    if haskey(sol, key); sol[key] = clamp(Fm[outn(i), 2], 0.0, cap[outn(i), 2]); end
                end
                for l in 1:nn
                    l == i && continue
                    if part
                        c1 = sp[l] <= ei
                        c2 = sp[l] + jp[l] >= ei + 1
                        key = "cond1_$(i)_$(l)"
                        if haskey(sol, key); sol[key] = c1 ? 1.0 : 0.0; end
                        key = "cond2_$(i)_$(l)"
                        if haskey(sol, key); sol[key] = c2 ? 1.0 : 0.0; end
                    end
                    if valid(i, l)
                        key = "d_$(i)_$(l)"
                        if haskey(sol, key); sol[key] = 1.0; end
                        key = "f_$(i)_$(l)"
                        if haskey(sol, key); sol[key] = clamp(Fm[outn(i), inn(l)], 0.0, cap[outn(i), inn(l)]); end
                    end
                end
            end
            return sol, obj
        end
        function tryacc()
            v = evalflow()
            if v > curv[] + 1e-9 * max(1.0, curv[])
                curv[] = v
                copyto!(bsp, sp); copyto!(bjp, jp)
                return true
            else
                copyto!(sp, bsp); copyto!(jp, bjp)
                return false
            end
        end
        if recover_mode
            assigned = falses(nn)
            nlanes = 0
            while time() < deadline
                taus = Float64[]
                for i in 1:nn
                    assigned[i] && continue
                    for j in 1:kk[i]
                        if Tm[i, j] > 0
                            push!(taus, Tm[i, j])
                        end
                    end
                end
                isempty(taus) && break
                taus = sort(unique(taus), rev=true)
                found = false
                for tau in taus
                    lst = Tuple{Int,Int}[]
                    for i in 1:nn
                        assigned[i] && continue
                        c = 0
                        for j in 1:kk[i]
                            if Tm[i, j] >= tau
                                c = j
                            end
                        end
                        c > 0 && push!(lst, (c, i))
                    end
                    sort!(lst, by = x -> (-x[1], -Tm[x[2], x[1]], x[2]))
                    acc = 0
                    sel = Tuple{Int,Int}[]
                    for x in lst
                        push!(sel, x); acc += x[1]
                        acc >= LL && break
                    end
                    if acc >= LL
                        pool = copy(sel)
                        ordered = [popfirst!(pool)]
                        while !isempty(pool)
                            prev = ordered[end][2]
                            bi = 1; bv = -1.0
                            for q in 1:length(pool)
                                sv = Scc[prev, pool[q][2]]
                                if sv > bv
                                    bv = sv; bi = q
                                end
                            end
                            push!(ordered, pool[bi]); deleteat!(pool, bi)
                        end
                        pos = 0
                        for x in ordered
                            pos >= LL && continue
                            i = x[2]
                            jj = min(x[1], LL - pos)
                            sp[i] = pos; jp[i] = jj; assigned[i] = true
                            pos += jj
                        end
                        found = true
                        nlanes += 1
                        break
                    end
                end
                found || break
            end
            for i in 1:nn
                assigned[i] && continue
                time() > deadline && break
                bv = evalflow()
                bs = sp[i]; bj = jp[i]
                for s in 0:LL-1, j in 1:min(kk[i], LL - s)
                    sp[i] = s; jp[i] = j
                    v = evalflow()
                    if v > bv + 1e-9 * max(1.0, bv)
                        bv = v; bs = s; bj = j
                    end
                    time() > deadline && break
                end
                sp[i] = bs; jp[i] = bj
            end
            sol, obj = build_sol()
            return Dict{String,Any}("method" => "agent_generated", "variables" => sol, "diagnostics" => Dict{String,Any}("flow" => obj, "lanes" => nlanes))
        end
        base = 0.0
        for i in 1:nn
            sp[i] = round(Int, get(fs_out, "s_$(i)", 0.0))
            best = 1; bvv = -1.0
            for j in 1:kr[i]
                v = get(fs_out, "b_$(i)_$(j)", 0.0)
                if v > bvv
                    bvv = v; best = j
                end
            end
            jp[i] = best
            base += get(fs_out, "f_0_$(i)", 0.0)
        end
        ok = true
        for i in 1:nn
            if sp[i] < 0 || jp[i] > kk[i] || sp[i] + jp[i] > LL
                ok = false
            end
        end
        if !ok
            return Dict{String,Any}("method" => "agent_generated", "variables" => fs_out, "diagnostics" => Dict{String,Any}("note" => "unparsed_start"))
        end
        copyto!(bsp, sp); copyto!(bjp, jp)
        curv[] = evalflow()
        timeup = false
        improved = true
        npass = 0
        while improved && !timeup
            improved = false
            npass += 1
            for i in 1:nn, l in 1:nn
                timeup && break
                i == l && continue
                sp[i] + jp[i] == sp[l] || continue
                ji0 = jp[i]; jl0 = jp[l]; sl0 = sp[l]
                for dl in (-(ji0 - 1)):(jl0 - 1)
                    dl == 0 && continue
                    nji = ji0 + dl; njl = jl0 - dl
                    (nji < 1 || nji > kk[i] || njl < 1 || njl > kk[l]) && continue
                    jp[i] = nji; sp[l] = sl0 + dl; jp[l] = njl
                    if tryacc()
                        improved = true
                        break
                    end
                    if time() > deadline
                        timeup = true
                        break
                    end
                end
            end
            for i in 1:nn, l in 1:nn
                timeup && break
                i == l && continue
                ji0 = jp[i]
                ji0 < 2 && continue
                si0 = sp[i]; ei0 = si0 + ji0
                for a in 1:ji0-1
                    if ei0 - (si0 + a) <= kk[l]
                        jp[i] = a; sp[l] = si0 + a; jp[l] = ei0 - (si0 + a)
                        if tryacc()
                            improved = true
                            break
                        end
                    end
                    if a <= kk[l]
                        sp[l] = si0; jp[l] = a; sp[i] = si0 + a; jp[i] = ji0 - a
                        if tryacc()
                            improved = true
                            break
                        end
                    end
                    if time() > deadline
                        timeup = true
                        break
                    end
                end
            end
            for i in 1:nn-1, l in i+1:nn
                timeup && break
                (sp[i] == sp[l] && jp[i] == jp[l]) && continue
                (jp[l] <= kk[i] && jp[i] <= kk[l]) || continue
                si = sp[i]; ji = jp[i]
                sp[i] = sp[l]; jp[i] = jp[l]; sp[l] = si; jp[l] = ji
                if tryacc()
                    improved = true
                end
                if time() > deadline
                    timeup = true
                end
            end
            for i in 1:nn
                timeup && break
                s0 = sp[i]; j0 = jp[i]
                for s in 0:LL-1, j in 1:min(kk[i], LL - s)
                    (s == s0 && j == j0) && continue
                    sp[i] = s; jp[i] = j
                    if tryacc()
                        improved = true
                        break
                    end
                    if time() > deadline
                        timeup = true
                        break
                    end
                end
            end
        end
        copyto!(sp, bsp); copyto!(jp, bjp)
        if curv[] > base + 1e-7 * max(1.0, abs(base))
            sol, obj = build_sol()
            if obj > base + 1e-9 * max(1.0, abs(base))
                return Dict{String,Any}("method" => "agent_generated", "variables" => sol, "diagnostics" => Dict{String,Any}("flow" => obj, "base" => base, "passes" => npass))
            end
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => fs_out, "diagnostics" => Dict{String,Any}("note" => "no_improvement", "passes" => npass))
    catch err
        if recover_mode
            rethrow(err)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => fs_out, "diagnostics" => Dict{String,Any}("note" => "exception"))
    end
end
