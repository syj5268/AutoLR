function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    rec_deadline = t0 + 0.25 * budget
    hard_deadline = t0 + 0.6 * budget
    fval(x) = x isa Number ? Float64(x) : 0.0
    m = lr.original.model
    vnames = lr.original.variable_names
    objc = Dict{String,Float64}()
    for (v, c) in objective_function(m).terms
        k = name(v); objc[k] = get(objc, k, 0.0) + Float64(c)
    end
    yrec = Tuple{Int,Int,String}[]
    zrec = Tuple{Int,Int,Int,String}[]
    svar = Dict{Int,String}()
    for nm in vnames
        parts = split(nm, '_')
        if length(parts) == 3 && parts[1] == "y"
            i = tryparse(Int, parts[2]); a = tryparse(Int, parts[3])
            (i === nothing || a === nothing || i < 1 || a < 0) && continue
            push!(yrec, (i, a, nm))
        elseif length(parts) == 4 && parts[1] == "z"
            p = tryparse(Int, parts[2]); l = tryparse(Int, parts[3]); r = tryparse(Int, parts[4])
            (p === nothing || l === nothing || r === nothing || p < 1 || l < 0 || r < 0) && continue
            push!(zrec, (p, l, r, nm))
        elseif length(parts) == 2 && parts[1] == "s"
            i = tryparse(Int, parts[2])
            (i === nothing || i < 1) && continue
            svar[i] = nm
        end
    end
    S = 0
    for t in yrec; S = max(S, t[1]); end
    for k in keys(svar); S = max(S, k); end
    P = 0
    for t in zrec; P = max(P, t[1]); end
    maxsig = fill(-1, S)
    for t in yrec; maxsig[t[1]] = max(maxsig[t[1]], t[2]); end
    scost = [fill(Inf, maxsig[i] + 1) for i in 1:S]
    yname = [fill("", maxsig[i] + 1) for i in 1:S]
    for (i, a, nm) in yrec
        c = get(objc, nm, 0.0)
        if yname[i][a+1] == "" || c < scost[i][a+1]
            scost[i][a+1] = c; yname[i][a+1] = nm
        end
    end
    labels = [Int[a for a in 0:maxsig[i] if yname[i][a+1] != ""] for i in 1:S]
    pl = zeros(Int, P); pr = zeros(Int, P)
    for (F, Sset) in list_of_constraint_types(m)
        F <: AffExpr || continue
        for cref in all_constraints(m, F, Sset)
            cn = name(cref)
            isleft = startswith(cn, "c4_"); isright = startswith(cn, "c5_")
            (isleft || isright) || continue
            p = tryparse(Int, cn[4:end])
            (p === nothing || p < 1 || p > P) && continue
            f = constraint_object(cref).func
            for (v, c) in f.terms
                vn = name(v)
                if startswith(vn, "s_")
                    si = tryparse(Int, vn[3:end])
                    if si !== nothing
                        if isleft
                            pl[p] = si
                        else
                            pr[p] = si
                        end
                    end
                end
            end
        end
    end
    maxl = fill(-1, P); maxr = fill(-1, P)
    for (p, l, r, nm) in zrec; maxl[p] = max(maxl[p], l); maxr[p] = max(maxr[p], r); end
    pcost = [fill(Inf, maxl[p] + 1, maxr[p] + 1) for p in 1:P]
    zname = [fill("", maxl[p] + 1, maxr[p] + 1) for p in 1:P]
    for (p, l, r, nm) in zrec
        c = get(objc, nm, 0.0)
        if zname[p][l+1, r+1] == "" || c < pcost[p][l+1, r+1]
            pcost[p][l+1, r+1] = c; zname[p][l+1, r+1] = nm
        end
    end
    vp = [p for p in 1:P if 1 <= pl[p] <= S && 1 <= pr[p] <= S]
    inc = [Tuple{Int,Bool,Int}[] for _ in 1:S]
    for p in vp
        push!(inc[pl[p]], (p, true, pr[p])); push!(inc[pr[p]], (p, false, pl[p]))
    end
    function pcf(p::Int, a::Int, b::Int)
        M = pcost[p]
        (a >= 0 && b >= 0 && a < size(M, 1) && b < size(M, 2)) || return Inf
        return M[a+1, b+1]
    end
    function labcost(L::Vector{Int})
        c = 0.0
        for i in 1:S
            isempty(labels[i]) && continue
            c += scost[i][L[i]+1]
        end
        for p in vp
            c += pcf(p, L[pl[p]], L[pr[p]])
        end
        return c
    end
    lamsite = zeros(S)
    duals = get(raw_data, "dual_variables", nothing)
    rd = lr.relaxed_data
    if duals isa AbstractVector && length(duals) == length(rd)
        for k in 1:length(rd)
            rn = string(rd[k].name)
            startswith(rn, "c4_") || continue
            p = tryparse(Int, rn[4:end])
            (p === nothing || p < 1 || p > P) && continue
            (1 <= pl[p] <= S) || continue
            lamsite[pl[p]] += fval(duals[k])
        end
    end
    function snap(i::Int, v::Int)
        isempty(labels[i]) && return 0
        best = labels[i][1]; bd = abs(best - v)
        for a in labels[i]
            d = abs(a - v)
            if d < bd; bd = d; best = a; end
        end
        return best
    end
    function lab_from(d)
        L = zeros(Int, S)
        for i in 1:S
            lab = -1; bv = 0.5
            for a in labels[i]
                v = fval(get(d, yname[i][a+1], 0.0))
                if v > bv; bv = v; lab = a; end
            end
            if lab < 0
                sv = haskey(svar, i) ? fval(get(d, svar[i], 0.0)) : 0.0
                isfinite(sv) || (sv = 0.0)
                lab = snap(i, round(Int, sv))
            end
            L[i] = lab
        end
        return L
    end
    aggy = [zeros(maxsig[i] + 1) for i in 1:S]
    agg = get(raw_data, "aggregate_primal", nothing)
    aggv = nothing
    if agg isa AbstractDict
        av = get(agg, "variables", nothing)
        if av isa AbstractDict; aggv = av; end
    end
    if aggv !== nothing
        for i in 1:S, a in labels[i]
            aggy[i][a+1] = fval(get(aggv, yname[i][a+1], 0.0))
        end
    end
    Lagg = zeros(Int, S)
    for i in 1:S
        isempty(labels[i]) && continue
        b = labels[i][1]
        for a in labels[i]
            if aggy[i][a+1] > aggy[i][b+1] + 1e-12 || (abs(aggy[i][a+1] - aggy[i][b+1]) <= 1e-12 && scost[i][a+1] < scost[i][b+1])
                b = a
            end
        end
        Lagg[i] = b
    end
    function repair(L0::Vector{Int})
        L = copy(L0)
        conf = zeros(Int, S); miss = falses(P); nconf = 0
        for p in vp
            if isinf(pcf(p, L[pl[p]], L[pr[p]]))
                miss[p] = true; conf[pl[p]] += 1; conf[pr[p]] += 1; nconf += 1
            end
        end
        tabu = Dict{Tuple{Int,Int},Int}()
        last = 0; step = 0; maxsteps = 40 * S + 200
        while nconf > 0 && step < maxsteps
            step += 1
            bi = 0; bc = 0
            for i in 1:S
                i == last && continue
                if conf[i] > bc; bc = conf[i]; bi = i; end
            end
            if bi == 0
                if last > 0 && conf[last] > 0
                    bi = last
                else
                    break
                end
            end
            i = bi
            bb = -1; bnc = typemax(Int); badj = Inf; btab = true
            for b in labels[i]
                b == L[i] && continue
                tb = get(tabu, (i, b), 0) >= step
                nc = 0; adj = scost[i][b+1] - lamsite[i] * b
                for (p, isl, j) in inc[i]
                    c = isl ? pcf(p, b, L[j]) : pcf(p, L[j], b)
                    if isinf(c)
                        nc += 1
                    else
                        adj += c
                    end
                end
                better = false
                if bb < 0
                    better = true
                elseif btab && !tb
                    better = true
                elseif btab == tb
                    better = (nc < bnc) || (nc == bnc && adj < badj - 1e-12)
                end
                if better; bb = b; bnc = nc; badj = adj; btab = tb; end
            end
            if bb < 0
                last = i
                continue
            end
            old = L[i]
            tabu[(i, old)] = step + 3 + (step % 4)
            L[i] = bb
            for (p, isl, j) in inc[i]
                nmz = isinf(pcf(p, L[pl[p]], L[pr[p]]))
                if nmz != miss[p]
                    miss[p] = nmz
                    dd = nmz ? 1 : -1
                    conf[pl[p]] += dd; conf[pr[p]] += dd; nconf += dd
                end
            end
            last = i
        end
        return nconf == 0 ? L : nothing
    end
    function bt_search(deadline::Float64)
        aggmax = [isempty(aggy[i]) ? 0.0 : maximum(aggy[i]) for i in 1:S]
        order = sort(collect(1:S), by = i -> (-length(inc[i]), -aggmax[i], i))
        doms0 = [sort(copy(labels[i]), by = a -> (-aggy[i][a+1], scost[i][a+1], a)) for i in 1:S]
        asg = fill(-1, S)
        function dfs(k::Int, doms::Vector{Vector{Int}})
            time() > deadline && return false
            k > S && return true
            i = order[k]
            if isempty(labels[i])
                return dfs(k + 1, doms)
            end
            for a in doms[i]
                nd = [copy(dd) for dd in doms]
                ok = true
                for (p, isl, j) in inc[i]
                    asg[j] >= 0 && continue
                    filter!(b -> isfinite(isl ? pcf(p, a, b) : pcf(p, b, a)), nd[j])
                    if isempty(nd[j]); ok = false; break; end
                end
                ok || continue
                asg[i] = a
                dfs(k + 1, nd) && return true
                asg[i] = -1
            end
            return false
        end
        found = dfs(1, doms0)
        if !found; return nothing; end
        R = copy(asg)
        for i in 1:S; if R[i] < 0; R[i] = isempty(labels[i]) ? 0 : labels[i][1]; end; end
        return R
    end
    cands = Vector{Vector{Int}}(); srcs = String[]
    seen = Set{Vector{Int}}()
    function addc(L::Vector{Int}, s::String)
        if !(L in seen)
            push!(seen, L); push!(cands, L); push!(srcs, s)
        end
        return nothing
    end
    rv = get(raw_data, "variables", nothing)
    if rv isa AbstractDict; addc(lab_from(rv), "subproblem"); end
    if aggv !== nothing; addc(Lagg, "aggregate"); end
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector
        for k in length(its):-1:1
            itk = its[k]
            itk isa AbstractDict || continue
            v = get(itk, "variables", nothing)
            v isa AbstractDict || continue
            addc(lab_from(v), "iterate")
        end
    end
    best = nothing; bestc = Inf; bsrc = "none"; nfeas = 0; ntried = 0
    for k in eachindex(cands)
        if time() > rec_deadline && best !== nothing; break; end
        if time() > hard_deadline; break; end
        ntried += 1
        R = repair(cands[k])
        R === nothing && continue
        nfeas += 1
        c = labcost(R)
        if c < bestc - 1e-9; bestc = c; best = R; bsrc = srcs[k]; end
    end
    if best === nothing
        R = bt_search(t0 + 0.8 * budget)
        if R !== nothing; best = R; bestc = labcost(R); bsrc = "backtrack"; end
    end
    if best === nothing
        best = isempty(cands) ? Lagg : cands[1]; bsrc = "unrepaired"
    end
    vars = Dict{String,Float64}()
    for nm in vnames; vars[nm] = 0.0; end
    for i in 1:S
        isempty(labels[i]) && continue
        a = best[i]
        vars[yname[i][a+1]] = 1.0
        if haskey(svar, i); vars[svar[i]] = Float64(a); end
    end
    for p in vp
        a = best[pl[p]]; b = best[pr[p]]
        M = zname[p]
        if a >= 0 && b >= 0 && a < size(M, 1) && b < size(M, 2) && M[a+1, b+1] != ""
            vars[M[a+1, b+1]] = 1.0
        end
    end
    diag = Dict{String,Any}("n_candidates" => length(cands), "n_tried" => ntried, "n_feasible" => nfeas, "best_source" => bsrc, "best_cost" => (isfinite(bestc) ? bestc : -1.0))
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    deadline = t0 + max(0.0, 0.85 * budget - 0.1)
    fval(x) = x isa Number ? Float64(x) : 0.0
    m = lr.original.model
    vnames = lr.original.variable_names
    fs = feasible_solution
    base = Dict{String,Float64}()
    for nm in vnames; base[nm] = fval(get(fs, nm, 0.0)); end
    nochange(msg) = Dict{String,Any}("method" => "agent_generated", "variables" => base, "diagnostics" => Dict{String,Any}("improved" => false, "note" => msg))
    objc = Dict{String,Float64}()
    for (v, c) in objective_function(m).terms
        k = name(v); objc[k] = get(objc, k, 0.0) + Float64(c)
    end
    yrec = Tuple{Int,Int,String}[]
    zrec = Tuple{Int,Int,Int,String}[]
    svar = Dict{Int,String}()
    for nm in vnames
        parts = split(nm, '_')
        if length(parts) == 3 && parts[1] == "y"
            i = tryparse(Int, parts[2]); a = tryparse(Int, parts[3])
            (i === nothing || a === nothing || i < 1 || a < 0) && continue
            push!(yrec, (i, a, nm))
        elseif length(parts) == 4 && parts[1] == "z"
            p = tryparse(Int, parts[2]); l = tryparse(Int, parts[3]); r = tryparse(Int, parts[4])
            (p === nothing || l === nothing || r === nothing || p < 1 || l < 0 || r < 0) && continue
            push!(zrec, (p, l, r, nm))
        elseif length(parts) == 2 && parts[1] == "s"
            i = tryparse(Int, parts[2])
            (i === nothing || i < 1) && continue
            svar[i] = nm
        end
    end
    S = 0
    for t in yrec; S = max(S, t[1]); end
    for k in keys(svar); S = max(S, k); end
    P = 0
    for t in zrec; P = max(P, t[1]); end
    (S == 0 || P == 0) && return nochange("no_structure")
    maxsig = fill(-1, S)
    for t in yrec; maxsig[t[1]] = max(maxsig[t[1]], t[2]); end
    scost = [fill(Inf, maxsig[i] + 1) for i in 1:S]
    yname = [fill("", maxsig[i] + 1) for i in 1:S]
    for (i, a, nm) in yrec
        c = get(objc, nm, 0.0)
        if yname[i][a+1] == "" || c < scost[i][a+1]
            scost[i][a+1] = c; yname[i][a+1] = nm
        end
    end
    labels = [Int[a for a in 0:maxsig[i] if yname[i][a+1] != ""] for i in 1:S]
    pl = zeros(Int, P); pr = zeros(Int, P)
    for (F, Sset) in list_of_constraint_types(m)
        F <: AffExpr || continue
        for cref in all_constraints(m, F, Sset)
            cn = name(cref)
            isleft = startswith(cn, "c4_"); isright = startswith(cn, "c5_")
            (isleft || isright) || continue
            p = tryparse(Int, cn[4:end])
            (p === nothing || p < 1 || p > P) && continue
            f = constraint_object(cref).func
            for (v, c) in f.terms
                vn = name(v)
                if startswith(vn, "s_")
                    si = tryparse(Int, vn[3:end])
                    if si !== nothing
                        if isleft
                            pl[p] = si
                        else
                            pr[p] = si
                        end
                    end
                end
            end
        end
    end
    maxl = fill(-1, P); maxr = fill(-1, P)
    for (p, l, r, nm) in zrec; maxl[p] = max(maxl[p], l); maxr[p] = max(maxr[p], r); end
    pcost = [fill(Inf, maxl[p] + 1, maxr[p] + 1) for p in 1:P]
    zname = [fill("", maxl[p] + 1, maxr[p] + 1) for p in 1:P]
    for (p, l, r, nm) in zrec
        c = get(objc, nm, 0.0)
        if zname[p][l+1, r+1] == "" || c < pcost[p][l+1, r+1]
            pcost[p][l+1, r+1] = c; zname[p][l+1, r+1] = nm
        end
    end
    vp = [p for p in 1:P if 1 <= pl[p] <= S && 1 <= pr[p] <= S]
    length(vp) == P || return nochange("endpoints_unparsed")
    inc = [Tuple{Int,Bool,Int}[] for _ in 1:S]
    for p in vp
        push!(inc[pl[p]], (p, true, pr[p])); push!(inc[pr[p]], (p, false, pl[p]))
    end
    function pcf(p::Int, a::Int, b::Int)
        M = pcost[p]
        (a >= 0 && b >= 0 && a < size(M, 1) && b < size(M, 2)) || return Inf
        return M[a+1, b+1]
    end
    function labcost(L::Vector{Int})
        c = 0.0
        for i in 1:S
            isempty(labels[i]) && continue
            c += scost[i][L[i]+1]
        end
        for p in vp
            c += pcf(p, L[pl[p]], L[pr[p]])
        end
        return c
    end
    function snap(i::Int, v::Int)
        isempty(labels[i]) && return 0
        best = labels[i][1]; bd = abs(best - v)
        for a in labels[i]
            d = abs(a - v)
            if d < bd; bd = d; best = a; end
        end
        return best
    end
    L0 = zeros(Int, S)
    for i in 1:S
        lab = -1; bv = 0.5
        for a in labels[i]
            v = fval(get(fs, yname[i][a+1], 0.0))
            if v > bv; bv = v; lab = a; end
        end
        if lab < 0
            sv = haskey(svar, i) ? fval(get(fs, svar[i], 0.0)) : 0.0
            isfinite(sv) || (sv = 0.0)
            lab = snap(i, round(Int, sv))
        end
        L0[i] = lab
    end
    for i in 1:S
        isempty(labels[i]) && return nochange("empty_site")
    end
    c0 = labcost(L0)
    isfinite(c0) || return nochange("labeling_infeasible")
    pm = 0.0
    for p in 1:P
        for x in pcost[p]
            if isfinite(x); pm = max(pm, abs(x)); end
        end
    end
    smx = 0.0
    for i in 1:S
        for x in scost[i]
            if isfinite(x); smx = max(smx, abs(x)); end
        end
    end
    W = 2.0 * pm + 2.0 * smx + 1.0
    pcur = zeros(P); missp = falses(P)
    function resync!(L::Vector{Int})
        pen = 0.0; nm = 0
        for i in 1:S; pen += scost[i][L[i]+1]; end
        for p in vp
            c = pcf(p, L[pl[p]], L[pr[p]])
            if isinf(c)
                pcur[p] = W; missp[p] = true; nm += 1
            else
                pcur[p] = c; missp[p] = false
            end
            pen += pcur[p]
        end
        return pen, nm
    end
    tabu = [zeros(Int, maxsig[i] + 1) for i in 1:S]
    L = copy(L0)
    pen, nmiss = resync!(L)
    bestL = copy(L0); bestcost = c0
    it = 0; stall = 0; kick = 0; nimp = 0; nomove = 0
    stall_lim = 200 + 20 * S
    tb0 = max(3, min(15, div(S, 2) + 2))
    while time() < deadline
        it += 1
        bestd = Inf; bi = 0; bb = -1; bdm = 0
        for i in 1:S
            labs = labels[i]
            length(labs) <= 1 && continue
            li = L[i]; ci = scost[i][li+1]
            for b in labs
                b == li && continue
                d = scost[i][b+1] - ci; dm = 0
                for (p, isl, j) in inc[i]
                    c = isl ? pcf(p, b, L[j]) : pcf(p, L[j], b)
                    if isinf(c); c = W; dm += 1; end
                    if missp[p]; dm -= 1; end
                    d += c - pcur[p]
                end
                if tabu[i][b+1] >= it
                    (nmiss + dm == 0 && pen + d < bestcost - 1e-9) || continue
                end
                if d < bestd - 1e-12
                    bestd = d; bi = i; bb = b; bdm = dm
                end
            end
        end
        if bi == 0
            nomove += 1
            nomove > 2 && break
            for t in tabu; fill!(t, 0); end
            continue
        end
        nomove = 0
        old = L[bi]
        tabu[bi][old+1] = it + tb0 + (it % 3)
        L[bi] = bb
        for (p, isl, j) in inc[bi]
            c = pcf(p, L[pl[p]], L[pr[p]])
            if isinf(c)
                pcur[p] = W; missp[p] = true
            else
                pcur[p] = c; missp[p] = false
            end
        end
        pen += bestd; nmiss += bdm
        if it % 1000 == 0
            pen, nmiss = resync!(L)
        end
        improved = false
        if nmiss == 0 && pen < bestcost - 1e-9
            c = labcost(L)
            if c < bestcost - 1e-9
                bestcost = c; bestL = copy(L); improved = true; nimp += 1
            end
        end
        if improved
            stall = 0
        else
            stall += 1
        end
        if stall > stall_lim
            kick += 1
            L = copy(bestL)
            nk = 2 + kick % max(1, div(S, 3))
            for jj in 1:nk
                i = mod(kick * 7 + jj * 13, S) + 1
                nl = length(labels[i]); nl <= 1 && continue
                L[i] = labels[i][mod(kick * 5 + jj * 3 + L[i], nl) + 1]
            end
            pen, nmiss = resync!(L)
            for t in tabu; fill!(t, 0); end
            stall = 0
        end
    end
    if !(bestcost < c0 - 1e-9) || !isfinite(labcost(bestL))
        r = nochange("no_improvement")
        r["diagnostics"]["iterations"] = it
        return r
    end
    vars = copy(base)
    for t in yrec; vars[t[3]] = 0.0; end
    for t in zrec; vars[t[4]] = 0.0; end
    for i in 1:S
        a = bestL[i]
        vars[yname[i][a+1]] = 1.0
        if haskey(svar, i); vars[svar[i]] = Float64(a); end
    end
    for p in vp
        a = bestL[pl[p]]; b = bestL[pr[p]]
        vars[zname[p][a+1, b+1]] = 1.0
    end
    diag = Dict{String,Any}("improved" => true, "initial_cost" => c0, "best_cost" => bestcost, "iterations" => it, "kicks" => kick, "n_improvements" => nimp)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end