function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    function pa_engine(lrm, cfg, incoming)
        t_start = time()
        budget = 30.0
        if haskey(cfg, "max_runtime_sec")
            budget = Float64(cfg["max_runtime_sec"])
        end
        model = lrm.original.model
        allv = all_variables(model)
        nvar = length(allv)
        vidx = Dict{VariableRef,Int}()
        vnames = Vector{String}(undef, nvar)
        for (i, v) in enumerate(allv)
            vidx[v] = i
            vnames[i] = name(v)
        end
        vlb = zeros(Int, nvar)
        vub = ones(Int, nvar)
        for (i, v) in enumerate(allv)
            lv = 0.0
            uv = 1.0
            if is_fixed(v)
                lv = fix_value(v)
                uv = lv
            else
                if has_lower_bound(v)
                    lv = max(lv, lower_bound(v))
                end
                if has_upper_bound(v)
                    uv = min(uv, upper_bound(v))
                end
            end
            vlb[i] = clamp(Int(ceil(lv - 1e-9)), 0, 1)
            vub[i] = clamp(Int(floor(uv + 1e-9)), 0, 1)
        end
        sgn = lrm.original.objective_sense == :Max ? -1.0 : 1.0
        cost = zeros(nvar)
        objf = objective_function(model)
        objconst = 0.0
        if objf isa GenericAffExpr
            for (v, c) in objf.terms
                cost[vidx[v]] += sgn * c
            end
            objconst = Float64(objf.constant)
        elseif objf isa VariableRef
            cost[vidx[objf]] += sgn
        end
        ovars = Vector{Vector{Int}}()
        ocoef = Vector{Vector{Float64}}()
        olo = Float64[]
        ohi = Float64[]
        for (F, St) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, St)
                co = constraint_object(cref)
                fn = co.func
                st_ = co.set
                lo_ = -Inf
                hi_ = Inf
                if st_ isa MOI.LessThan
                    hi_ = Float64(st_.upper)
                elseif st_ isa MOI.GreaterThan
                    lo_ = Float64(st_.lower)
                elseif st_ isa MOI.EqualTo
                    lo_ = Float64(st_.value)
                    hi_ = lo_
                elseif st_ isa MOI.Interval
                    lo_ = Float64(st_.lower)
                    hi_ = Float64(st_.upper)
                else
                    continue
                end
                lo_ -= fn.constant
                hi_ -= fn.constant
                vs_ = Int[]
                cs_ = Float64[]
                for (v, c) in fn.terms
                    if c != 0.0
                        push!(vs_, vidx[v])
                        push!(cs_, Float64(c))
                    end
                end
                push!(ovars, vs_)
                push!(ocoef, cs_)
                push!(olo, lo_)
                push!(ohi, hi_)
            end
        end
        mrows = length(ovars)
        par = collect(1:nvar)
        function findr(a::Int)
            while par[a] != a
                par[a] = par[par[a]]
                a = par[a]
            end
            return a
        end
        for k in 1:mrows
            if length(ovars[k]) == 2 && olo[k] == ohi[k] && abs(olo[k]) < 1e-12
                c1 = ocoef[k][1]
                c2 = ocoef[k][2]
                if abs(c1 + c2) <= 1e-12 * max(1.0, abs(c1)) && ovars[k][1] != ovars[k][2]
                    ra = findr(ovars[k][1])
                    rb = findr(ovars[k][2])
                    if ra != rb
                        if ra < rb
                            par[rb] = ra
                        else
                            par[ra] = rb
                        end
                    end
                end
            end
        end
        sid = zeros(Int, nvar)
        rootmap = zeros(Int, nvar)
        scnt = [0]
        for i in 1:nvar
            rt = findr(i)
            if rootmap[rt] == 0
                scnt[1] += 1
                rootmap[rt] = scnt[1]
            end
            sid[i] = rootmap[rt]
        end
        NS = scnt[1]
        slb = zeros(Int, NS)
        sub = ones(Int, NS)
        scost = zeros(NS)
        for i in 1:nvar
            jj = sid[i]
            slb[jj] = max(slb[jj], vlb[i])
            sub[jj] = min(sub[jj], vub[i])
            scost[jj] += cost[i]
        end
        for jj in 1:NS
            if slb[jj] > sub[jj]
                sub[jj] = slb[jj]
            end
        end
        Rv = Vector{Vector{Int}}()
        Rc = Vector{Vector{Float64}}()
        Rlo = Float64[]
        Rhi = Float64[]
        accv = zeros(NS)
        markv = zeros(Int, NS)
        touched = Int[]
        for k in 1:mrows
            empty!(touched)
            ov = ovars[k]
            oc = ocoef[k]
            for t in eachindex(ov)
                jj = sid[ov[t]]
                if markv[jj] != k
                    markv[jj] = k
                    accv[jj] = 0.0
                    push!(touched, jj)
                end
                accv[jj] += oc[t]
            end
            nv_ = Int[]
            nc_ = Float64[]
            for jj in touched
                if abs(accv[jj]) > 1e-12
                    push!(nv_, jj)
                    push!(nc_, accv[jj])
                end
            end
            isempty(nv_) && continue
            push!(Rv, nv_)
            push!(Rc, nc_)
            push!(Rlo, olo[k])
            push!(Rhi, ohi[k])
        end
        NR0 = length(Rv)
        cutv = Int[]
        cutc = Float64[]
        for jj in 1:NS
            if scost[jj] != 0.0
                push!(cutv, jj)
                push!(cutc, scost[jj])
            end
        end
        push!(Rv, cutv)
        push!(Rc, cutc)
        push!(Rlo, -Inf)
        push!(Rhi, Inf)
        NRT = NR0 + 1
        colr = [Int[] for _ in 1:NS]
        cola = [Float64[] for _ in 1:NS]
        for rr in 1:NRT
            for t in eachindex(Rv[rr])
                push!(colr[Rv[rr][t]], rr)
                push!(cola[Rv[rr][t]], Rc[rr][t])
            end
        end
        x = zeros(Int, NS)
        copyto!(x, slb)
        act = zeros(NRT)
        w = ones(NRT)
        vpos = zeros(Int, NRT)
        vlist = Int[]
        nvo = [0]
        cc = [0.0]
        stepc = [0]
        tabu = zeros(Int, NS)
        bestx = copy(x)
        bestc = [Inf]
        havebest = [false]
        usecut = [false]
        tol = 1e-9
        ow = 1.0
        wf = 1.15
        wmax = 1e12
        tenure = 10
        epsc = 1e-4
        nzc = [abs(c) for c in scost if c != 0.0]
        w0 = isempty(nzc) ? 1.0 : max(1.0, sum(nzc) / length(nzc))
        violof(r::Int, a::Float64) = a > Rhi[r] + tol ? a - Rhi[r] : (a < Rlo[r] - tol ? Rlo[r] - a : 0.0)
        function setstatus!(r::Int)
            local isv = violof(r, act[r]) > 0.0
            if isv
                if vpos[r] == 0
                    push!(vlist, r)
                    vpos[r] = length(vlist)
                    if r <= NR0
                        nvo[1] += 1
                    end
                end
            else
                if vpos[r] != 0
                    local p = vpos[r]
                    local lastr = vlist[end]
                    vlist[p] = lastr
                    vpos[lastr] = p
                    pop!(vlist)
                    vpos[r] = 0
                    if r <= NR0
                        nvo[1] -= 1
                    end
                end
            end
            return nothing
        end
        function recompute!()
            fill!(act, 0.0)
            local cx = 0.0
            for j in 1:NS
                if x[j] == 1
                    cx += scost[j]
                    local cr = colr[j]
                    local ca = cola[j]
                    for t in eachindex(cr)
                        act[cr[t]] += ca[t]
                    end
                end
            end
            cc[1] = cx
            fill!(vpos, 0)
            empty!(vlist)
            nvo[1] = 0
            for r in 1:NRT
                setstatus!(r)
            end
            return nothing
        end
        function flip!(j::Int)
            local d = x[j] == 1 ? -1.0 : 1.0
            x[j] = 1 - x[j]
            cc[1] += d * scost[j]
            local cr = colr[j]
            local ca = cola[j]
            for t in eachindex(cr)
                local r = cr[t]
                act[r] += d * ca[t]
                setstatus!(r)
            end
            return nothing
        end
        function delta(j::Int)
            local d = x[j] == 1 ? -1.0 : 1.0
            local s = ow * d * scost[j]
            local cr = colr[j]
            local ca = cola[j]
            for t in eachindex(cr)
                local r = cr[t]
                local a0 = act[r]
                s += w[r] * (violof(r, a0 + d * ca[t]) - violof(r, a0))
            end
            return s
        end
        function verify(xs::Vector{Int})
            for i in 1:nvar
                local v = xs[sid[i]]
                if v < vlb[i] || v > vub[i]
                    return false
                end
            end
            for k in 1:mrows
                local a = 0.0
                local ov = ovars[k]
                local oc = ocoef[k]
                for t in eachindex(ov)
                    a += oc[t] * xs[sid[ov[t]]]
                end
                if a > ohi[k] + 1e-7 || a < olo[k] - 1e-7
                    return false
                end
            end
            return true
        end
        function tryrecord!()
            local cex = 0.0
            for j in 1:NS
                if x[j] == 1
                    cex += scost[j]
                end
            end
            cc[1] = cex
            if cex < bestc[1] - 1e-7
                if verify(x)
                    copyto!(bestx, x)
                    bestc[1] = cex
                    havebest[1] = true
                    if usecut[1]
                        Rhi[NRT] = cex - epsc
                        setstatus!(NRT)
                    end
                    return true
                else
                    recompute!()
                end
            end
            return false
        end
        function search!(maxsteps::Int, deadline::Float64)
            local improved = false
            local localopt = false
            for it in 1:maxsteps
                stepc[1] += 1
                local st = stepc[1]
                if (it & 31) == 0 && time() > deadline
                    break
                end
                if nvo[1] == 0 && cc[1] < bestc[1] - 1e-7
                    if tryrecord!()
                        improved = true
                    end
                end
                if isempty(vlist)
                    local gj = 0
                    local gd = -1e-9
                    for j2 in 1:NS
                        if slb[j2] == sub[j2] || tabu[j2] > st
                            continue
                        end
                        local dl2 = delta(j2)
                        if dl2 < gd
                            gd = dl2
                            gj = j2
                        end
                    end
                    if gj == 0
                        localopt = true
                        break
                    end
                    flip!(gj)
                    tabu[gj] = st + tenure
                    continue
                end
                local nvl = length(vlist)
                local r = vlist[1 + mod(st * 2654435761, nvl)]
                local a0 = act[r]
                local needup = a0 < Rlo[r] - tol
                local vs = Rv[r]
                local cs = Rc[r]
                local bj = 0
                local bd = Inf
                local bcs = Inf
                local tj = 0
                local td = Inf
                for t in eachindex(vs)
                    local j = vs[t]
                    if slb[j] == sub[j]
                        continue
                    end
                    local d = x[j] == 1 ? -1.0 : 1.0
                    local mv = d * cs[t]
                    if needup
                        if mv <= 0.0
                            continue
                        end
                    else
                        if mv >= 0.0
                            continue
                        end
                    end
                    local dl = delta(j)
                    if tabu[j] > st
                        if dl < td
                            td = dl
                            tj = j
                        end
                    else
                        local oc_ = d * scost[j]
                        if dl < bd - 1e-12 || (dl <= bd + 1e-12 && oc_ < bcs)
                            bd = dl
                            bj = j
                            bcs = oc_
                        end
                    end
                end
                if bj == 0 || (tj != 0 && td < -1e-9 && td < bd - 1e-9)
                    if tj != 0
                        bj = tj
                        bd = td
                    end
                end
                if bj == 0
                    w[r] = min(w[r] * wf, wmax)
                    continue
                end
                if bd >= -1e-12
                    for q in vlist
                        w[q] = min(w[q] * wf, wmax)
                    end
                end
                flip!(bj)
                tabu[bj] = st + tenure + mod(st, 3)
            end
            return improved, localopt
        end
        function mkvals(xs::Vector{Int})
            local vals = Dict{String,Float64}()
            for i in 1:nvar
                vals[vnames[i]] = Float64(xs[sid[i]])
            end
            for nm in lrm.original.variable_names
                if !haskey(vals, nm)
                    vals[nm] = 0.0
                end
            end
            return vals
        end
        copyto!(x, slb)
        recompute!()
        negs = [jj for jj in 1:NS if scost[jj] < 0.0 && slb[jj] < sub[jj] && x[jj] == 0]
        sort!(negs, by = jj -> (scost[jj], jj))
        for jj in negs
            okg = true
            crr = colr[jj]
            caa = cola[jj]
            for t in eachindex(crr)
                rr = crr[t]
                if rr <= NR0 && Rlo[rr] == -Inf && act[rr] + caa[t] > Rhi[rr] + tol
                    okg = false
                    break
                end
            end
            if okg
                flip!(jj)
            end
        end
        fill!(w, w0)
        w[NRT] = 1.0
        hard_dl = t_start + 0.85 * budget
        soft_dl = t_start + 0.35 * budget
        restart_dl = t_start + 0.45 * budget
        restarted = false
        while true
            nowt = time()
            curdl = soft_dl
            if havebest[1]
                if nowt > soft_dl
                    break
                end
                curdl = soft_dl
            else
                if !restarted && nowt > restart_dl
                    restarted = true
                    copyto!(x, slb)
                    recompute!()
                    fill!(w, w0)
                    w[NRT] = 1.0
                end
                if nowt > hard_dl
                    break
                end
                curdl = restarted ? hard_dl : restart_dl
            end
            imp_, lo_ = search!(20000, curdl)
            if lo_ && havebest[1]
                break
            end
        end
        resx = havebest[1] ? bestx : x
        diag = Dict{String,Any}("feasible" => havebest[1], "steps" => stepc[1], "n_super" => NS)
        if havebest[1]
            diag["objective"] = sgn * bestc[1] + objconst
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => mkvals(resx), "diagnostics" => diag)
    end
    return pa_engine(lr, primal_cfg, nothing)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    function pa_engine(lrm, cfg, incoming)
        t_start = time()
        budget = 30.0
        if haskey(cfg, "max_runtime_sec")
            budget = Float64(cfg["max_runtime_sec"])
        end
        model = lrm.original.model
        allv = all_variables(model)
        nvar = length(allv)
        vidx = Dict{VariableRef,Int}()
        vnames = Vector{String}(undef, nvar)
        for (i, v) in enumerate(allv)
            vidx[v] = i
            vnames[i] = name(v)
        end
        vlb = zeros(Int, nvar)
        vub = ones(Int, nvar)
        for (i, v) in enumerate(allv)
            lv = 0.0
            uv = 1.0
            if is_fixed(v)
                lv = fix_value(v)
                uv = lv
            else
                if has_lower_bound(v)
                    lv = max(lv, lower_bound(v))
                end
                if has_upper_bound(v)
                    uv = min(uv, upper_bound(v))
                end
            end
            vlb[i] = clamp(Int(ceil(lv - 1e-9)), 0, 1)
            vub[i] = clamp(Int(floor(uv + 1e-9)), 0, 1)
        end
        sgn = lrm.original.objective_sense == :Max ? -1.0 : 1.0
        cost = zeros(nvar)
        objf = objective_function(model)
        objconst = 0.0
        if objf isa GenericAffExpr
            for (v, c) in objf.terms
                cost[vidx[v]] += sgn * c
            end
            objconst = Float64(objf.constant)
        elseif objf isa VariableRef
            cost[vidx[objf]] += sgn
        end
        ovars = Vector{Vector{Int}}()
        ocoef = Vector{Vector{Float64}}()
        olo = Float64[]
        ohi = Float64[]
        for (F, St) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, St)
                co = constraint_object(cref)
                fn = co.func
                st_ = co.set
                lo_ = -Inf
                hi_ = Inf
                if st_ isa MOI.LessThan
                    hi_ = Float64(st_.upper)
                elseif st_ isa MOI.GreaterThan
                    lo_ = Float64(st_.lower)
                elseif st_ isa MOI.EqualTo
                    lo_ = Float64(st_.value)
                    hi_ = lo_
                elseif st_ isa MOI.Interval
                    lo_ = Float64(st_.lower)
                    hi_ = Float64(st_.upper)
                else
                    continue
                end
                lo_ -= fn.constant
                hi_ -= fn.constant
                vs_ = Int[]
                cs_ = Float64[]
                for (v, c) in fn.terms
                    if c != 0.0
                        push!(vs_, vidx[v])
                        push!(cs_, Float64(c))
                    end
                end
                push!(ovars, vs_)
                push!(ocoef, cs_)
                push!(olo, lo_)
                push!(ohi, hi_)
            end
        end
        mrows = length(ovars)
        par = collect(1:nvar)
        function findr(a::Int)
            while par[a] != a
                par[a] = par[par[a]]
                a = par[a]
            end
            return a
        end
        for k in 1:mrows
            if length(ovars[k]) == 2 && olo[k] == ohi[k] && abs(olo[k]) < 1e-12
                c1 = ocoef[k][1]
                c2 = ocoef[k][2]
                if abs(c1 + c2) <= 1e-12 * max(1.0, abs(c1)) && ovars[k][1] != ovars[k][2]
                    ra = findr(ovars[k][1])
                    rb = findr(ovars[k][2])
                    if ra != rb
                        if ra < rb
                            par[rb] = ra
                        else
                            par[ra] = rb
                        end
                    end
                end
            end
        end
        sid = zeros(Int, nvar)
        rootmap = zeros(Int, nvar)
        scnt = [0]
        for i in 1:nvar
            rt = findr(i)
            if rootmap[rt] == 0
                scnt[1] += 1
                rootmap[rt] = scnt[1]
            end
            sid[i] = rootmap[rt]
        end
        NS = scnt[1]
        slb = zeros(Int, NS)
        sub = ones(Int, NS)
        scost = zeros(NS)
        for i in 1:nvar
            jj = sid[i]
            slb[jj] = max(slb[jj], vlb[i])
            sub[jj] = min(sub[jj], vub[i])
            scost[jj] += cost[i]
        end
        for jj in 1:NS
            if slb[jj] > sub[jj]
                sub[jj] = slb[jj]
            end
        end
        Rv = Vector{Vector{Int}}()
        Rc = Vector{Vector{Float64}}()
        Rlo = Float64[]
        Rhi = Float64[]
        accv = zeros(NS)
        markv = zeros(Int, NS)
        touched = Int[]
        for k in 1:mrows
            empty!(touched)
            ov = ovars[k]
            oc = ocoef[k]
            for t in eachindex(ov)
                jj = sid[ov[t]]
                if markv[jj] != k
                    markv[jj] = k
                    accv[jj] = 0.0
                    push!(touched, jj)
                end
                accv[jj] += oc[t]
            end
            nv_ = Int[]
            nc_ = Float64[]
            for jj in touched
                if abs(accv[jj]) > 1e-12
                    push!(nv_, jj)
                    push!(nc_, accv[jj])
                end
            end
            isempty(nv_) && continue
            push!(Rv, nv_)
            push!(Rc, nc_)
            push!(Rlo, olo[k])
            push!(Rhi, ohi[k])
        end
        NR0 = length(Rv)
        cutv = Int[]
        cutc = Float64[]
        for jj in 1:NS
            if scost[jj] != 0.0
                push!(cutv, jj)
                push!(cutc, scost[jj])
            end
        end
        push!(Rv, cutv)
        push!(Rc, cutc)
        push!(Rlo, -Inf)
        push!(Rhi, Inf)
        NRT = NR0 + 1
        colr = [Int[] for _ in 1:NS]
        cola = [Float64[] for _ in 1:NS]
        for rr in 1:NRT
            for t in eachindex(Rv[rr])
                push!(colr[Rv[rr][t]], rr)
                push!(cola[Rv[rr][t]], Rc[rr][t])
            end
        end
        x = zeros(Int, NS)
        copyto!(x, slb)
        act = zeros(NRT)
        w = ones(NRT)
        vpos = zeros(Int, NRT)
        vlist = Int[]
        nvo = [0]
        cc = [0.0]
        stepc = [0]
        tabu = zeros(Int, NS)
        bestx = copy(x)
        bestc = [Inf]
        havebest = [false]
        usecut = [false]
        roundbx = copy(x)
        roundbc = [Inf]
        trackround = [false]
        tol = 1e-9
        ow = 1.0
        wf = 1.15
        wmax = 1e12
        tenure = 10
        epsc = 1e-4
        nzc = [abs(c) for c in scost if c != 0.0]
        w0 = isempty(nzc) ? 1.0 : max(1.0, sum(nzc) / length(nzc))
        violof(r::Int, a::Float64) = a > Rhi[r] + tol ? a - Rhi[r] : (a < Rlo[r] - tol ? Rlo[r] - a : 0.0)
        function setstatus!(r::Int)
            local isv = violof(r, act[r]) > 0.0
            if isv
                if vpos[r] == 0
                    push!(vlist, r)
                    vpos[r] = length(vlist)
                    if r <= NR0
                        nvo[1] += 1
                    end
                end
            else
                if vpos[r] != 0
                    local p = vpos[r]
                    local lastr = vlist[end]
                    vlist[p] = lastr
                    vpos[lastr] = p
                    pop!(vlist)
                    vpos[r] = 0
                    if r <= NR0
                        nvo[1] -= 1
                    end
                end
            end
            return nothing
        end
        function recompute!()
            fill!(act, 0.0)
            local cx = 0.0
            for j in 1:NS
                if x[j] == 1
                    cx += scost[j]
                    local cr = colr[j]
                    local ca = cola[j]
                    for t in eachindex(cr)
                        act[cr[t]] += ca[t]
                    end
                end
            end
            cc[1] = cx
            fill!(vpos, 0)
            empty!(vlist)
            nvo[1] = 0
            for r in 1:NRT
                setstatus!(r)
            end
            return nothing
        end
        function flip!(j::Int)
            local d = x[j] == 1 ? -1.0 : 1.0
            x[j] = 1 - x[j]
            cc[1] += d * scost[j]
            local cr = colr[j]
            local ca = cola[j]
            for t in eachindex(cr)
                local r = cr[t]
                act[r] += d * ca[t]
                setstatus!(r)
            end
            return nothing
        end
        function delta(j::Int)
            local d = x[j] == 1 ? -1.0 : 1.0
            local s = ow * d * scost[j]
            local cr = colr[j]
            local ca = cola[j]
            for t in eachindex(cr)
                local r = cr[t]
                local a0 = act[r]
                s += w[r] * (violof(r, a0 + d * ca[t]) - violof(r, a0))
            end
            return s
        end
        function verify(xs::Vector{Int})
            for i in 1:nvar
                local v = xs[sid[i]]
                if v < vlb[i] || v > vub[i]
                    return false
                end
            end
            for k in 1:mrows
                local a = 0.0
                local ov = ovars[k]
                local oc = ocoef[k]
                for t in eachindex(ov)
                    a += oc[t] * xs[sid[ov[t]]]
                end
                if a > ohi[k] + 1e-7 || a < olo[k] - 1e-7
                    return false
                end
            end
            return true
        end
        function tryrecord!()
            local cex = 0.0
            for j in 1:NS
                if x[j] == 1
                    cex += scost[j]
                end
            end
            cc[1] = cex
            if cex < bestc[1] - 1e-7
                if verify(x)
                    copyto!(bestx, x)
                    bestc[1] = cex
                    havebest[1] = true
                    if usecut[1]
                        Rhi[NRT] = cex - epsc
                        setstatus!(NRT)
                    end
                    return true
                else
                    recompute!()
                end
            end
            return false
        end
        function search!(maxsteps::Int, deadline::Float64)
            local improved = false
            local localopt = false
            for it in 1:maxsteps
                stepc[1] += 1
                local st = stepc[1]
                if (it & 31) == 0 && time() > deadline
                    break
                end
                if nvo[1] == 0
                    if cc[1] < bestc[1] - 1e-7
                        if tryrecord!()
                            improved = true
                        end
                    elseif trackround[1] && cc[1] > bestc[1] + 1e-6 && cc[1] < roundbc[1] - 1e-7
                        roundbc[1] = cc[1]
                        copyto!(roundbx, x)
                    end
                end
                if isempty(vlist)
                    local gj = 0
                    local gd = -1e-9
                    for j2 in 1:NS
                        if slb[j2] == sub[j2] || tabu[j2] > st
                            continue
                        end
                        local dl2 = delta(j2)
                        if dl2 < gd
                            gd = dl2
                            gj = j2
                        end
                    end
                    if gj == 0
                        localopt = true
                        break
                    end
                    flip!(gj)
                    tabu[gj] = st + tenure
                    continue
                end
                local nvl = length(vlist)
                local r = vlist[1 + mod(st * 2654435761, nvl)]
                local a0 = act[r]
                local needup = a0 < Rlo[r] - tol
                local vs = Rv[r]
                local cs = Rc[r]
                local bj = 0
                local bd = Inf
                local bcs = Inf
                local tj = 0
                local td = Inf
                for t in eachindex(vs)
                    local j = vs[t]
                    if slb[j] == sub[j]
                        continue
                    end
                    local d = x[j] == 1 ? -1.0 : 1.0
                    local mv = d * cs[t]
                    if needup
                        if mv <= 0.0
                            continue
                        end
                    else
                        if mv >= 0.0
                            continue
                        end
                    end
                    local dl = delta(j)
                    if tabu[j] > st
                        if dl < td
                            td = dl
                            tj = j
                        end
                    else
                        local oc_ = d * scost[j]
                        if dl < bd - 1e-12 || (dl <= bd + 1e-12 && oc_ < bcs)
                            bd = dl
                            bj = j
                            bcs = oc_
                        end
                    end
                end
                if bj == 0 || (tj != 0 && td < -1e-9 && td < bd - 1e-9)
                    if tj != 0
                        bj = tj
                        bd = td
                    end
                end
                if bj == 0
                    w[r] = min(w[r] * wf, wmax)
                    continue
                end
                if bd >= -1e-12
                    for q in vlist
                        w[q] = min(w[q] * wf, wmax)
                    end
                end
                flip!(bj)
                tabu[bj] = st + tenure + mod(st, 3)
            end
            return improved, localopt
        end
        function mkvals(xs::Vector{Int})
            local vals = Dict{String,Float64}()
            for i in 1:nvar
                vals[vnames[i]] = Float64(xs[sid[i]])
            end
            for nm in lrm.original.variable_names
                if !haskey(vals, nm)
                    vals[nm] = 0.0
                end
            end
            return vals
        end
        x0 = zeros(Int, NS)
        copyto!(x0, slb)
        for i in 1:nvar
            vv = Float64(get(incoming, vnames[i], 0.0))
            x0[sid[i]] = clamp(round(Int, vv), slb[sid[i]], sub[sid[i]])
        end
        incc = 0.0
        for i in 1:nvar
            incc += cost[i] * Float64(get(incoming, vnames[i], 0.0))
        end
        copyto!(x, x0)
        if verify(x0)
            copyto!(bestx, x0)
            c0 = 0.0
            for jj in 1:NS
                if x0[jj] == 1
                    c0 += scost[jj]
                end
            end
            bestc[1] = c0
            havebest[1] = true
            usecut[1] = true
            Rhi[NRT] = c0 - epsc
        end
        initc = bestc[1]
        fill!(w, w0)
        w[NRT] = 1.0
        Elist = [rr for rr in 1:NR0 if Rlo[rr] > -Inf]
        imp_deadline = t_start + 0.92 * budget
        curx = copy(x0)
        if havebest[1]
            copyto!(curx, bestx)
        end
        kround = 0
        fails = 0
        nimp = 0
        nacc = 0
        while time() < imp_deadline
            copyto!(x, curx)
            recompute!()
            for rr in 1:NRT
                base = rr == NRT ? 1.0 : w0
                w[rr] = max(base, w[rr] * 0.5)
            end
            nb = 0
            if kround > 0 && !isempty(Elist)
                nb = min(1 + div(fails, 40), 8, length(Elist))
                s0 = mod((kround - 1) * 7, length(Elist))
                for b in 0:(nb - 1)
                    rr = Elist[1 + mod(s0 + b, length(Elist))]
                    for jj in Rv[rr]
                        if x[jj] == 1 && slb[jj] < sub[jj]
                            flip!(jj)
                            tabu[jj] = stepc[1] + tenure
                        end
                    end
                end
            end
            roundbc[1] = Inf
            trackround[1] = havebest[1]
            imp, lo2 = search!(1500 + 300 * nb, imp_deadline)
            trackround[1] = false
            if imp
                fails = 0
                nimp += 1
                copyto!(curx, bestx)
            else
                fails += 1
                if havebest[1] && mod(fails, 60) == 0
                    copyto!(curx, bestx)
                elseif havebest[1] && fails >= 8 && roundbc[1] < Inf
                    thr = min(0.03, 0.005 * (1.0 + fails / 40.0)) * max(abs(bestc[1]), w0)
                    if roundbc[1] <= bestc[1] + thr
                        copyto!(curx, roundbx)
                        nacc += 1
                    end
                end
            end
            kround += 1
        end
        diag = Dict{String,Any}("rounds" => kround, "improvements" => nimp, "accepts" => nacc, "steps" => stepc[1])
        if havebest[1] && bestc[1] < incc - 1e-7 && bestc[1] < initc - 1e-7 && verify(bestx)
            diag["objective"] = sgn * bestc[1] + objconst
            return Dict{String,Any}("method" => "agent_generated", "variables" => mkvals(bestx), "diagnostics" => diag)
        end
        outv = Dict{String,Float64}()
        for (kk, vv) in incoming
            outv[String(kk)] = Float64(vv)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => diag)
    end
    try
        return pa_engine(lr, primal_cfg, feasible_solution)
    catch
        outv2 = Dict{String,Float64}()
        for (kk, vv) in feasible_solution
            outv2[String(kk)] = Float64(vv)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => outv2, "diagnostics" => Dict{String,Any}("error" => true))
    end
end