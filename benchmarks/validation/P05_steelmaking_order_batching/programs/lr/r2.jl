function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    mdl = lr.original.model
    vnames = lr.original.variable_names
    sgnv = lr.original.objective_sense == :Max ? -1.0 : 1.0
    nameset = Set{String}(String.(vnames))
    oi_map = Dict{Int,Int}()
    lj_map = Dict{Int,Int}()
    pI = Int[]; pJ = Int[]; pX = String[]; pZ = String[]
    pairidx = Dict{String,Int}()
    lotY = Dict{Int,String}()
    rxx = r"^x_(\d+)_(\d+)$"
    ryy = r"^y_(\d+)$"
    for nm0 in vnames
        nm = String(nm0)
        mt = match(rxx, nm)
        if mt !== nothing
            a1 = parse(Int, mt.captures[1]); a2 = parse(Int, mt.captures[2])
            oo = get!(() -> length(oi_map) + 1, oi_map, a1)
            lq = get!(() -> length(lj_map) + 1, lj_map, a2)
            push!(pI, oo); push!(pJ, lq); push!(pX, nm)
            zn = string("z_", mt.captures[1], "_", mt.captures[2])
            push!(pZ, (zn in nameset) ? zn : "")
            pairidx[nm] = length(pI)
            continue
        end
        mt2 = match(ryy, nm)
        if mt2 !== nothing
            lq = get!(() -> length(lj_map) + 1, lj_map, parse(Int, mt2.captures[1]))
            lotY[lq] = nm
        end
    end
    np = length(pI); nO = length(oi_map); nL = length(lj_map)
    yname = fill("", nL)
    for (lq, nm) in lotY
        yname[lq] = nm
    end
    zpair = Dict{String,Int}()
    for kk in 1:np
        pZ[kk] != "" && (zpair[pZ[kk]] = kk)
    end
    ylot = Dict{String,Int}()
    for lq in 1:nL
        yname[lq] != "" && (ylot[yname[lq]] = lq)
    end
    vref = Dict{String,VariableRef}()
    for vr in all_variables(mdl)
        vref[name(vr)] = vr
    end
    wT = fill(Inf, nO)
    for kk in 1:np
        vr = get(vref, pX[kk], nothing)
        if vr !== nothing && has_upper_bound(vr)
            wT[pI[kk]] = min(wT[pI[kk]], upper_bound(vr))
        end
    end
    yub = fill(Inf, nL)
    for lq in 1:nL
        yname[lq] == "" && continue
        vr = get(vref, yname[lq], nothing)
        (vr !== nothing && has_upper_bound(vr)) && (yub[lq] = upper_bound(vr))
    end
    objf = objective_function(mdl)
    ecost = zeros(np); zc = zeros(np); cy = zeros(nL)
    objconst = (objf isa GenericAffExpr) ? sgnv * Float64(objf.constant) : 0.0
    if objf isa GenericAffExpr
        for (vt, cf) in objf.terms
            nmv = name(vt)
            kk = get(pairidx, nmv, 0)
            if kk > 0
                ecost[kk] += sgnv * cf
                continue
            end
            kz = get(zpair, nmv, 0)
            if kz > 0
                zc[kz] += sgnv * cf
                continue
            end
            lq = get(ylot, nmv, 0)
            lq > 0 && (cy[lq] += sgnv * cf)
        end
    end
    wminp = zeros(np); wmaxp = fill(Inf, np); Tcap = fill(Inf, nL); Pref = Ref(-1)
    for (Ft, St) in list_of_constraint_types(mdl)
        Ft <: GenericAffExpr || continue
        for cref in all_constraints(mdl, Ft, St)
            co = constraint_object(cref)
            fn = co.func; st = co.set
            rhs = 0.0; sg = 0.0
            if st isa MOI.LessThan
                rhs = Float64(st.upper); sg = 1.0
            elseif st isa MOI.GreaterThan
                rhs = Float64(st.lower); sg = -1.0
            elseif st isa MOI.EqualTo
                rhs = Float64(st.value); sg = 0.0
            else
                continue
            end
            rhs -= Float64(fn.constant)
            nx = 0; nz = 0; ny = 0; kx = 0; kzz = 0; ly = 0; cx = 0.0; czz = 0.0; cyv = 0.0; xo = -1; sameo = true
            for (vt, cf) in fn.terms
                nmv = name(vt)
                kk = get(pairidx, nmv, 0)
                if kk > 0
                    nx += 1; kx = kk; cx = Float64(cf)
                    if xo < 0
                        xo = pI[kk]
                    elseif xo != pI[kk]
                        sameo = false
                    end
                    continue
                end
                kz = get(zpair, nmv, 0)
                if kz > 0
                    nz += 1; kzz = kz; czz = Float64(cf)
                    continue
                end
                lq = get(ylot, nmv, 0)
                if lq > 0
                    ny += 1; ly = lq; cyv = Float64(cf)
                end
            end
            if nx == 1 && nz == 1 && ny == 0 && kx == kzz && sg != 0.0
                aa = czz * sg; bb = cx * sg
                if aa > 0 && bb < 0
                    wminp[kx] = max(wminp[kx], aa / (-bb))
                elseif aa < 0 && bb > 0
                    wmaxp[kx] = min(wmaxp[kx], -aa / bb)
                end
            elseif nx >= 1 && ny == 1 && nz == 0 && sg != 0.0
                aa = cyv * sg; bb = cx * sg
                (bb > 0 && aa < 0) && (Tcap[ly] = min(Tcap[ly], -aa / bb))
            elseif nx == 0 && nz == 0 && ny >= 1 && sg == 0.0 && cyv != 0.0
                Pref[] = round(Int, rhs / cyv)
            elseif nx >= 1 && nz == 0 && ny == 0 && sameo && sg != 0.0
                bb = cx * sg
                bb > 0 && (wT[xo] = min(wT[xo], rhs * sg / bb))
            end
        end
    end
    for kk in 1:np
        if !isfinite(wmaxp[kk])
            wmaxp[kk] = isfinite(wT[pI[kk]]) ? max(wT[pI[kk]], 1e-6) : 1e6
        end
        wminp[kk] = min(wminp[kk], wmaxp[kk])
    end
    for oo in 1:nO
        isfinite(wT[oo]) || (wT[oo] = 0.0)
    end
    totw = sum(wT) + 1.0
    for lq in 1:nL
        isfinite(Tcap[lq]) || (Tcap[lq] = totw)
    end
    opairs = [Int[] for _ in 1:nO]
    lpairs = [Int[] for _ in 1:nL]
    for kk in 1:np
        push!(opairs[pI[kk]], kk); push!(lpairs[pJ[kk]], kk)
    end
    function snapdown(v::Float64, k::Int)
        v <= 1e-9 && return 0.0
        zz = ceil(v / wmaxp[k] - 1e-9)
        zz * wminp[k] <= v + 1e-9 && return v
        return max(0.0, (zz - 1.0) * wmaxp[k])
    end
    zval(v::Float64, k::Int) = v <= 1e-9 ? 0.0 : max(1.0, ceil(v / wmaxp[k] - 1e-9))
    function objval(x, y)
        s = objconst
        for k in 1:np
            s += ecost[k] * x[k]
            zc[k] != 0.0 && (s += zc[k] * zval(x[k], k))
        end
        for l in 1:nL
            s += cy[l] * y[l]
        end
        return s
    end
    function check_sol(x, y)
        (Pref[] >= 0 && sum(y) != Pref[]) && return false
        for l in 1:nL
            (y[l] < 0 || y[l] > yub[l]) && return false
        end
        ld = zeros(nL); us = zeros(nO)
        for k in 1:np
            v = x[k]
            (v < -1e-9 || v > wT[pI[k]] + 1e-7) && return false
            if v > 1e-9
                zz = zval(v, k)
                (zz * wminp[k] <= v + 1e-7 && zz * wmaxp[k] >= v - 1e-7) || return false
            end
            ld[pJ[k]] += v; us[pI[k]] += v
        end
        for l in 1:nL
            ld[l] <= Tcap[l] * y[l] + 1e-6 || return false
        end
        for o in 1:nO
            us[o] <= wT[o] + 1e-6 || return false
        end
        return true
    end
    function build_out(x, y)
        out = Dict{String,Float64}()
        for nm0 in vnames
            nmv = String(nm0)
            vr = get(vref, nmv, nothing)
            dv = 0.0
            if vr !== nothing
                if has_lower_bound(vr) && lower_bound(vr) > 0.0
                    dv = lower_bound(vr)
                elseif has_upper_bound(vr) && upper_bound(vr) < 0.0
                    dv = upper_bound(vr)
                end
                if is_integer(vr) || is_binary(vr)
                    dv = ceil(dv - 1e-9)
                end
            end
            out[nmv] = dv
        end
        for k in 1:np
            xv = x[k] <= 1e-9 ? 0.0 : min(x[k], wT[pI[k]])
            out[pX[k]] = xv
            pZ[k] != "" && (out[pZ[k]] = zval(xv, k))
        end
        for l in 1:nL
            yname[l] != "" && (out[yname[l]] = Float64(y[l]))
        end
        return out
    end
    function greedy_fill!(x, y, load, used, pw)
        bk = zeros(Int, nO)
        pr = fill(-Inf, nO)
        function ev(o::Int)
            r = wT[o] - used[o] - 1e-7
            b1 = 0.0; b2 = 0.0; kb = 0
            if r > 1e-9
                for k in opairs[o]
                    e = ecost[k]
                    e >= b2 && continue
                    l = pJ[k]
                    y[l] <= 0 && continue
                    fr = Tcap[l] * y[l] - load[l] - 1e-7
                    fr <= 1e-9 && continue
                    nv = snapdown(x[k] + min(r, fr), k)
                    nv <= x[k] + 1e-9 && continue
                    if e < b1
                        b2 = b1; b1 = e; kb = k
                    else
                        b2 = e
                    end
                end
            end
            bk[o] = kb
            pr[o] = kb == 0 ? -Inf : (b2 - b1) + pw[o]
            return nothing
        end
        for o in 1:nO
            ev(o)
        end
        guard = 0
        while guard < 50000000
            guard += 1
            bo = 0; bp = -Inf
            for o in 1:nO
                if pr[o] > bp
                    bp = pr[o]; bo = o
                end
            end
            bo == 0 && break
            k = bk[bo]; l = pJ[k]
            r = wT[bo] - used[bo] - 1e-7
            fr = Tcap[l] * y[l] - load[l] - 1e-7
            nv = snapdown(x[k] + min(r, fr), k)
            if nv > x[k] + 1e-9
                d = nv - x[k]
                x[k] = nv; used[bo] += d; load[l] += d
            end
            ev(bo)
            for k2 in lpairs[l]
                ev(pI[k2])
            end
        end
        return nothing
    end
    lam = zeros(nO)
    duals_ = get(raw_data, "dual_variables", nothing)
    if duals_ isa AbstractVector
        rdat = lr.relaxed_data
        rc2 = r"^c2_order_weight_(\d+)$"
        for idx in 1:min(length(rdat), length(duals_))
            mt = match(rc2, string(rdat[idx].name))
            mt === nothing && continue
            oo = get(oi_map, parse(Int, mt.captures[1]), 0)
            dvv = duals_[idx]
            (oo > 0 && dvv isa Number) && (lam[oo] = abs(Float64(dvv)))
        end
    end
    toF(v) = v isa Number ? Float64(v) : 0.0
    itv = zeros(nL); wsum = 0.0; n_it = 0
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector
        for (tt, it) in enumerate(its)
            it isa AbstractDict || continue
            vs = get(it, "variables", nothing)
            vs isa AbstractDict || continue
            for lq in 1:nL
                yname[lq] == "" && continue
                itv[lq] += tt * toF(get(vs, yname[lq], 0.0))
            end
            wsum += tt; n_it += 1
        end
    end
    if wsum <= 0.0
        lvv = get(raw_data, "variables", nothing)
        if lvv isa AbstractDict
            for lq in 1:nL
                yname[lq] == "" && continue
                itv[lq] = toF(get(lvv, yname[lq], 0.0))
            end
            wsum = 1.0
        end
    end
    agv = zeros(nL); hasag = false
    agp = get(raw_data, "aggregate_primal", nothing)
    if agp isa AbstractDict
        avv = get(agp, "variables", nothing)
        if avv isa AbstractDict
            for lq in 1:nL
                yname[lq] == "" && continue
                agv[lq] = toF(get(avv, yname[lq], 0.0))
            end
            hasag = true
        end
    end
    votes = zeros(nL)
    if wsum > 0.0 && hasag
        votes .= 0.5 .* itv ./ wsum .+ 0.5 .* agv
    elseif wsum > 0.0
        votes .= itv ./ wsum
    elseif hasag
        votes .= agv
    end
    votes .= max.(votes, 0.0)
    if Pref[] < 0
        Pref[] = max(0, round(Int, sum(votes)))
    end
    att = zeros(nL)
    for lq in 1:nL
        s_ = 0.0
        for kk in lpairs[lq]
            ecost[kk] < 0 && (s_ += -ecost[kk] * min(wT[pI[kk]], Tcap[lq]))
        end
        att[lq] = s_ - cy[lq]
    end
    amin = nL > 0 ? minimum(att) : 0.0
    amax = nL > 0 ? maximum(att) : 0.0
    attn = [(att[lq] - amin) / (amax - amin + 1e-9) for lq in 1:nL]
    Ptar = max(Pref[], 0)
    sv = sum(votes)
    if sv > 1e-9
        votes .*= Ptar / sv
    end
    yr = zeros(Int, nL)
    for lq in 1:nL
        yname[lq] == "" && continue
        yr[lq] = Int(min(floor(votes[lq] + 1e-9), yub[lq]))
    end
    remc = Ptar - sum(yr)
    keyv = [yname[lq] == "" ? -Inf : (votes[lq] - yr[lq]) + 1e-4 * attn[lq] for lq in 1:nL]
    ordl = sortperm(keyv, rev = true)
    progress = true
    while remc > 0 && progress
        progress = false
        for lq in ordl
            remc <= 0 && break
            (yname[lq] == "" || yr[lq] + 1 > yub[lq]) && continue
            yr[lq] += 1; remc -= 1; progress = true
        end
    end
    while remc < 0
        chg = false
        for lq in reverse(ordl)
            remc >= 0 && break
            yr[lq] > 0 || continue
            yr[lq] -= 1; remc += 1; chg = true
        end
        chg || break
    end
    xr = zeros(np); ldr = zeros(nL); usr = zeros(nO)
    greedy_fill!(xr, yr, ldr, usr, lam)
    okf = check_sol(xr, yr)
    if !okf
        fill!(xr, 0.0)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => build_out(xr, yr), "diagnostics" => Dict{String,Any}("n_iterates" => n_it, "has_aggregate" => hasag, "objective" => sgnv * objval(xr, yr), "greedy_ok" => okf, "time" => time() - t_start))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    dl = t_start + max(0.05, 0.8 * budget - 0.7)
    mdl = lr.original.model
    vnames = lr.original.variable_names
    sgnv = lr.original.objective_sense == :Max ? -1.0 : 1.0
    nameset = Set{String}(String.(vnames))
    oi_map = Dict{Int,Int}()
    lj_map = Dict{Int,Int}()
    pI = Int[]; pJ = Int[]; pX = String[]; pZ = String[]
    pairidx = Dict{String,Int}()
    lotY = Dict{Int,String}()
    rxx = r"^x_(\d+)_(\d+)$"
    ryy = r"^y_(\d+)$"
    for nm0 in vnames
        nm = String(nm0)
        mt = match(rxx, nm)
        if mt !== nothing
            a1 = parse(Int, mt.captures[1]); a2 = parse(Int, mt.captures[2])
            oo = get!(() -> length(oi_map) + 1, oi_map, a1)
            lq = get!(() -> length(lj_map) + 1, lj_map, a2)
            push!(pI, oo); push!(pJ, lq); push!(pX, nm)
            zn = string("z_", mt.captures[1], "_", mt.captures[2])
            push!(pZ, (zn in nameset) ? zn : "")
            pairidx[nm] = length(pI)
            continue
        end
        mt2 = match(ryy, nm)
        if mt2 !== nothing
            lq = get!(() -> length(lj_map) + 1, lj_map, parse(Int, mt2.captures[1]))
            lotY[lq] = nm
        end
    end
    np = length(pI); nO = length(oi_map); nL = length(lj_map)
    yname = fill("", nL)
    for (lq, nm) in lotY
        yname[lq] = nm
    end
    zpair = Dict{String,Int}()
    for kk in 1:np
        pZ[kk] != "" && (zpair[pZ[kk]] = kk)
    end
    ylot = Dict{String,Int}()
    for lq in 1:nL
        yname[lq] != "" && (ylot[yname[lq]] = lq)
    end
    vref = Dict{String,VariableRef}()
    for vr in all_variables(mdl)
        vref[name(vr)] = vr
    end
    wT = fill(Inf, nO)
    for kk in 1:np
        vr = get(vref, pX[kk], nothing)
        if vr !== nothing && has_upper_bound(vr)
            wT[pI[kk]] = min(wT[pI[kk]], upper_bound(vr))
        end
    end
    yub = fill(Inf, nL)
    for lq in 1:nL
        yname[lq] == "" && continue
        vr = get(vref, yname[lq], nothing)
        (vr !== nothing && has_upper_bound(vr)) && (yub[lq] = upper_bound(vr))
    end
    objf = objective_function(mdl)
    ecost = zeros(np); zc = zeros(np); cy = zeros(nL)
    objconst = (objf isa GenericAffExpr) ? sgnv * Float64(objf.constant) : 0.0
    if objf isa GenericAffExpr
        for (vt, cf) in objf.terms
            nmv = name(vt)
            kk = get(pairidx, nmv, 0)
            if kk > 0
                ecost[kk] += sgnv * cf
                continue
            end
            kz = get(zpair, nmv, 0)
            if kz > 0
                zc[kz] += sgnv * cf
                continue
            end
            lq = get(ylot, nmv, 0)
            lq > 0 && (cy[lq] += sgnv * cf)
        end
    end
    wminp = zeros(np); wmaxp = fill(Inf, np); Tcap = fill(Inf, nL); Pref = Ref(-1)
    for (Ft, St) in list_of_constraint_types(mdl)
        Ft <: GenericAffExpr || continue
        for cref in all_constraints(mdl, Ft, St)
            co = constraint_object(cref)
            fn = co.func; st = co.set
            rhs = 0.0; sg = 0.0
            if st isa MOI.LessThan
                rhs = Float64(st.upper); sg = 1.0
            elseif st isa MOI.GreaterThan
                rhs = Float64(st.lower); sg = -1.0
            elseif st isa MOI.EqualTo
                rhs = Float64(st.value); sg = 0.0
            else
                continue
            end
            rhs -= Float64(fn.constant)
            nx = 0; nz = 0; ny = 0; kx = 0; kzz = 0; ly = 0; cx = 0.0; czz = 0.0; cyv = 0.0; xo = -1; sameo = true
            for (vt, cf) in fn.terms
                nmv = name(vt)
                kk = get(pairidx, nmv, 0)
                if kk > 0
                    nx += 1; kx = kk; cx = Float64(cf)
                    if xo < 0
                        xo = pI[kk]
                    elseif xo != pI[kk]
                        sameo = false
                    end
                    continue
                end
                kz = get(zpair, nmv, 0)
                if kz > 0
                    nz += 1; kzz = kz; czz = Float64(cf)
                    continue
                end
                lq = get(ylot, nmv, 0)
                if lq > 0
                    ny += 1; ly = lq; cyv = Float64(cf)
                end
            end
            if nx == 1 && nz == 1 && ny == 0 && kx == kzz && sg != 0.0
                aa = czz * sg; bb = cx * sg
                if aa > 0 && bb < 0
                    wminp[kx] = max(wminp[kx], aa / (-bb))
                elseif aa < 0 && bb > 0
                    wmaxp[kx] = min(wmaxp[kx], -aa / bb)
                end
            elseif nx >= 1 && ny == 1 && nz == 0 && sg != 0.0
                aa = cyv * sg; bb = cx * sg
                (bb > 0 && aa < 0) && (Tcap[ly] = min(Tcap[ly], -aa / bb))
            elseif nx == 0 && nz == 0 && ny >= 1 && sg == 0.0 && cyv != 0.0
                Pref[] = round(Int, rhs / cyv)
            elseif nx >= 1 && nz == 0 && ny == 0 && sameo && sg != 0.0
                bb = cx * sg
                bb > 0 && (wT[xo] = min(wT[xo], rhs * sg / bb))
            end
        end
    end
    for kk in 1:np
        if !isfinite(wmaxp[kk])
            wmaxp[kk] = isfinite(wT[pI[kk]]) ? max(wT[pI[kk]], 1e-6) : 1e6
        end
        wminp[kk] = min(wminp[kk], wmaxp[kk])
    end
    for oo in 1:nO
        isfinite(wT[oo]) || (wT[oo] = 0.0)
    end
    totw = sum(wT) + 1.0
    for lq in 1:nL
        isfinite(Tcap[lq]) || (Tcap[lq] = totw)
    end
    opairs = [Int[] for _ in 1:nO]
    lpairs = [Int[] for _ in 1:nL]
    for kk in 1:np
        push!(opairs[pI[kk]], kk); push!(lpairs[pJ[kk]], kk)
    end
    function feas(v::Float64, k::Int)
        v < -1e-9 && return false
        v <= 1e-9 && return true
        v > wT[pI[k]] + 1e-9 && return false
        zz = ceil(v / wmaxp[k] - 1e-9)
        return zz * wminp[k] <= v + 1e-9
    end
    function snapdown(v::Float64, k::Int)
        v <= 1e-9 && return 0.0
        zz = ceil(v / wmaxp[k] - 1e-9)
        zz * wminp[k] <= v + 1e-9 && return v
        return max(0.0, (zz - 1.0) * wmaxp[k])
    end
    zval(v::Float64, k::Int) = v <= 1e-9 ? 0.0 : max(1.0, ceil(v / wmaxp[k] - 1e-9))
    function bvals!(c::Vector{Float64}, k::Int, vlo::Float64, vhi::Float64, base::Float64, sgn::Float64)
        (vhi < vlo || !isfinite(vhi) || !isfinite(vlo)) && return nothing
        if vlo <= 0.0 <= vhi
            push!(c, sgn * (0.0 - base))
        end
        for w in (wminp[k], wmaxp[k])
            (w > 1e-9 && isfinite(w)) || continue
            m0 = max(1, floor(Int, vlo / w))
            m1 = min(floor(Int, vhi / w) + 1, m0 + 5000)
            for mm in m0:m1
                v = mm * w
                (v >= vlo - 1e-12 && v <= vhi + 1e-12) && push!(c, sgn * (v - base))
            end
        end
        return nothing
    end
    function bestdelta(xa::Float64, ka::Int, xb::Float64, kb::Int, lo0::Float64, hi::Float64, largest::Bool)
        lo = max(lo0, 1e-9)
        hi < lo && return -1.0
        c = Float64[lo, hi]
        ka > 0 && bvals!(c, ka, xa - hi, xa - lo, xa, -1.0)
        kb > 0 && bvals!(c, kb, xb + lo, xb + hi, xb, 1.0)
        sort!(c, rev = largest)
        for d0 in c
            (d0 < lo - 1e-12 || d0 > hi + 1e-12) && continue
            d = min(max(d0, lo), hi)
            (ka == 0 || feas(xa - d, ka)) || continue
            (kb == 0 || feas(xb + d, kb)) && return d
        end
        return -1.0
    end
    function apply!(x, load, used, ka::Int, kb::Int, o::Int, d::Float64)
        if ka > 0
            x[ka] -= d
            x[ka] < 1e-9 && (x[ka] = 0.0)
            load[pJ[ka]] -= d
        else
            used[o] += d
        end
        if kb > 0
            x[kb] += d
            load[pJ[kb]] += d
        else
            used[o] -= d
        end
        return nothing
    end
    function recompute!(x, load, used)
        fill!(load, 0.0); fill!(used, 0.0)
        for k in 1:np
            load[pJ[k]] += x[k]; used[pI[k]] += x[k]
        end
        return nothing
    end
    function objval(x, y)
        s = objconst
        for k in 1:np
            s += ecost[k] * x[k]
            zc[k] != 0.0 && (s += zc[k] * zval(x[k], k))
        end
        for l in 1:nL
            s += cy[l] * y[l]
        end
        return s
    end
    function check_sol(x, y)
        (Pref[] >= 0 && sum(y) != Pref[]) && return false
        for l in 1:nL
            (y[l] < 0 || y[l] > yub[l]) && return false
        end
        ld = zeros(nL); us = zeros(nO)
        for k in 1:np
            v = x[k]
            (v < -1e-9 || v > wT[pI[k]] + 1e-7) && return false
            if v > 1e-9
                zz = zval(v, k)
                (zz * wminp[k] <= v + 1e-7 && zz * wmaxp[k] >= v - 1e-7) || return false
            end
            ld[pJ[k]] += v; us[pI[k]] += v
        end
        for l in 1:nL
            ld[l] <= Tcap[l] * y[l] + 1e-6 || return false
        end
        for o in 1:nO
            us[o] <= wT[o] + 1e-6 || return false
        end
        return true
    end
    function build_out(x, y)
        out = Dict{String,Float64}()
        for nm0 in vnames
            nmv = String(nm0)
            vr = get(vref, nmv, nothing)
            dv = 0.0
            if vr !== nothing
                if has_lower_bound(vr) && lower_bound(vr) > 0.0
                    dv = lower_bound(vr)
                elseif has_upper_bound(vr) && upper_bound(vr) < 0.0
                    dv = upper_bound(vr)
                end
                if is_integer(vr) || is_binary(vr)
                    dv = ceil(dv - 1e-9)
                end
            end
            out[nmv] = dv
        end
        for k in 1:np
            xv = x[k] <= 1e-9 ? 0.0 : min(x[k], wT[pI[k]])
            out[pX[k]] = xv
            pZ[k] != "" && (out[pZ[k]] = zval(xv, k))
        end
        for l in 1:nL
            yname[l] != "" && (out[yname[l]] = Float64(y[l]))
        end
        return out
    end
    function greedy_fill!(x, y, load, used, pw)
        bk = zeros(Int, nO)
        pr = fill(-Inf, nO)
        function ev(o::Int)
            r = wT[o] - used[o] - 1e-7
            b1 = 0.0; b2 = 0.0; kb = 0
            if r > 1e-9
                for k in opairs[o]
                    e = ecost[k]
                    e >= b2 && continue
                    l = pJ[k]
                    y[l] <= 0 && continue
                    fr = Tcap[l] * y[l] - load[l] - 1e-7
                    fr <= 1e-9 && continue
                    nv = snapdown(x[k] + min(r, fr), k)
                    nv <= x[k] + 1e-9 && continue
                    if e < b1
                        b2 = b1; b1 = e; kb = k
                    else
                        b2 = e
                    end
                end
            end
            bk[o] = kb
            pr[o] = kb == 0 ? -Inf : (b2 - b1) + pw[o]
            return nothing
        end
        for o in 1:nO
            ev(o)
        end
        guard = 0
        while guard < 50000000
            guard += 1
            bo = 0; bp = -Inf
            for o in 1:nO
                if pr[o] > bp
                    bp = pr[o]; bo = o
                end
            end
            bo == 0 && break
            k = bk[bo]; l = pJ[k]
            r = wT[bo] - used[bo] - 1e-7
            fr = Tcap[l] * y[l] - load[l] - 1e-7
            nv = snapdown(x[k] + min(r, fr), k)
            if nv > x[k] + 1e-9
                d = nv - x[k]
                x[k] = nv; used[bo] += d; load[l] += d
            end
            ev(bo)
            for k2 in lpairs[l]
                ev(pI[k2])
            end
        end
        return nothing
    end
    function move_pass!(x, y, load, used, dlim::Float64, tgt::Int)
        gain = 0.0
        olist = tgt == 0 ? collect(1:nO) : unique([pI[k] for k in lpairs[tgt]])
        cnt = 0
        for o in olist
            cnt += 1
            ((cnt & 7) == 0 && time() > dlim) && break
            srcs = Int[0]
            for k in opairs[o]
                x[k] > 1e-9 && push!(srcs, k)
            end
            for ka in srcs
                ea = ka == 0 ? 0.0 : ecost[ka]
                for kb in opairs[o]
                    kb == ka && continue
                    lb = pJ[kb]
                    (tgt != 0 && lb != tgt) && continue
                    y[lb] <= 0 && continue
                    eb = ecost[kb]
                    eb >= ea - 1e-9 && continue
                    avail = ka == 0 ? (wT[o] - used[o] - 1e-7) : x[ka]
                    avail <= 1e-9 && break
                    xa = ka == 0 ? 0.0 : x[ka]
                    fr = Tcap[lb] * y[lb] - load[lb] - 1e-7
                    hi = min(avail, fr)
                    d = hi > 1e-9 ? bestdelta(xa, ka, x[kb], kb, 1e-9, hi, true) : -1.0
                    if d > 1e-9
                        apply!(x, load, used, ka, kb, o, d)
                        gain += d * (ea - eb)
                        continue
                    end
                    fr0 = max(fr, 0.0)
                    avail > fr0 + 1e-6 || continue
                    d1 = bestdelta(xa, ka, x[kb], kb, fr0 + 1e-6, avail, true)
                    d1 > 0 || continue
                    need = d1 - fr0
                    g1 = d1 * (ea - eb)
                    bg = 1e-7; bv = 0; bc = -1; bd = 0.0
                    for kv in lpairs[lb]
                        xv = x[kv]
                        (xv <= 1e-9 || xv < need - 1e-9) && continue
                        ov = pI[kv]
                        ov == o && continue
                        evv = ecost[kv]
                        if g1 + need * evv > bg
                            d2 = bestdelta(xv, kv, 0.0, 0, need, xv, false)
                            if d2 > 0
                                gg = g1 + d2 * evv
                                if gg > bg
                                    bg = gg; bv = kv; bc = 0; bd = d2
                                end
                            end
                        end
                        for kc in opairs[ov]
                            lc = pJ[kc]
                            (lc == lb || y[lc] <= 0) && continue
                            df = evv - ecost[kc]
                            ubv = df >= 0 ? g1 + xv * df : g1 + need * df
                            ubv <= bg && continue
                            frc = Tcap[lc] * y[lc] - load[lc] - 1e-7
                            (ka > 0 && lc == pJ[ka]) && (frc += d1)
                            frc < need && continue
                            d2 = bestdelta(xv, kv, x[kc], kc, need, min(xv, frc), false)
                            if d2 > 0
                                gg = g1 + d2 * df
                                if gg > bg
                                    bg = gg; bv = kv; bc = kc; bd = d2
                                end
                            end
                        end
                    end
                    if bv > 0
                        apply!(x, load, used, ka, kb, o, d1)
                        apply!(x, load, used, bv, bc, pI[bv], bd)
                        gain += bg
                    end
                end
            end
        end
        return gain
    end
    function eval_swap(x, y, load, used, a::Int, b::Int, dlim::Float64, pw)
        xs = copy(x); ys = copy(y); ld = copy(load); us = copy(used)
        ys[a] -= 1; ys[b] += 1
        capa = Tcap[a] * ys[a] - 1e-7
        it_ = 0
        while ld[a] > capa + 1e-12 && it_ < 100000
            it_ += 1
            kbst = 0; ebst = -Inf
            for k in lpairs[a]
                if xs[k] > 1e-9 && ecost[k] > ebst
                    ebst = ecost[k]; kbst = k
                end
            end
            kbst == 0 && break
            excess = ld[a] - capa
            d = bestdelta(xs[kbst], kbst, 0.0, 0, min(excess, xs[kbst]), xs[kbst], false)
            d <= 0 && (d = xs[kbst])
            apply!(xs, ld, us, kbst, 0, pI[kbst], d)
        end
        ld[a] > Tcap[a] * ys[a] + 1e-9 && return (Inf, xs, ys, ld, us)
        greedy_fill!(xs, ys, ld, us, pw)
        move_pass!(xs, ys, ld, us, dlim, b)
        greedy_fill!(xs, ys, ld, us, pw)
        dlt = cy[b] - cy[a]
        for k in 1:np
            dlt += ecost[k] * (xs[k] - x[k])
        end
        return (dlt, xs, ys, ld, us)
    end
    function estimates(x, y, load, used)
        mc = zeros(nO); mamt = zeros(nO)
        for o in 1:nO
            r = wT[o] - used[o]
            if r > 1e-6
                mamt[o] = r
            else
                w = -Inf; amt = 0.0
                for k in opairs[o]
                    if x[k] > 1e-9 && ecost[k] > w
                        w = ecost[k]; amt = x[k]
                    end
                end
                if isfinite(w)
                    mc[o] = w; mamt[o] = amt
                end
            end
        end
        esta = fill(Inf, nL)
        for l in 1:nL
            (yname[l] == "" || y[l] + 1 > yub[l]) && continue
            gl = Tuple{Float64,Float64}[]
            for k in lpairs[l]
                o = pI[k]; g = mc[o] - ecost[k]
                (g > 1e-9 && mamt[o] > 1e-9) && push!(gl, (g, mamt[o]))
            end
            sort!(gl, rev = true)
            capl = Tcap[l]; s = 0.0
            for (g, am) in gl
                capl <= 0 && break
                t = min(am, capl); s += g * t; capl -= t
            end
            esta[l] = cy[l] - s
        end
        estr = fill(Inf, nL)
        for l in 1:nL
            y[l] >= 1 || continue
            excess = load[l] - Tcap[l] * (y[l] - 1)
            lost = 0.0
            if excess > 0
                ks = [k for k in lpairs[l] if x[k] > 1e-9]
                sort!(ks, by = k -> -ecost[k])
                for k in ks
                    excess <= 0 && break
                    t = min(x[k], excess); lost += -ecost[k] * t; excess -= t
                end
            end
            estr[l] = lost - cy[l]
        end
        return estr, esta
    end
    function swap_round!(x, y, load, used, dlim::Float64, pw, Ks)
        estr, esta = estimates(x, y, load, used)
        remL = [l for l in sortperm(estr) if isfinite(estr[l])]
        addL = [l for l in sortperm(esta) if isfinite(esta[l])]
        tried = Set{Tuple{Int,Int}}()
        for K in Ks
            cand = Tuple{Float64,Int,Int}[]
            for a in remL[1:min(K, length(remL))], b in addL[1:min(K, length(addL))]
                (a == b || ((a, b) in tried)) && continue
                push!(cand, (estr[a] + esta[b], a, b))
            end
            sort!(cand)
            for (_, a, b) in cand
                time() > dlim && return false
                push!(tried, (a, b))
                res = eval_swap(x, y, load, used, a, b, dlim, pw)
                if res[1] < -1e-6
                    copyto!(x, res[2]); copyto!(y, res[3]); copyto!(load, res[4]); copyto!(used, res[5])
                    return true
                end
            end
            (K >= length(remL) && K >= length(addL)) && break
        end
        return false
    end
    zerow = zeros(nO)
    function local_search!(x, y, load, used, dlim::Float64, Ks)
        ns = 0
        while time() < dlim
            for rep in 1:100
                ob = objval(x, y)
                move_pass!(x, y, load, used, dlim, 0)
                greedy_fill!(x, y, load, used, zerow)
                recompute!(x, load, used)
                (ob - objval(x, y) < 1e-6 || time() > dlim) && break
            end
            time() > dlim && break
            swap_round!(x, y, load, used, dlim, zerow, Ks) || break
            recompute!(x, load, used)
            ns += 1
        end
        return ns
    end
    xi = zeros(np); yi = zeros(Int, nL)
    for kk in 1:np
        vv = get(feasible_solution, pX[kk], 0.0)
        xi[kk] = vv isa Number ? Float64(vv) : 0.0
    end
    for lq in 1:nL
        yname[lq] == "" && continue
        vv = get(feasible_solution, yname[lq], 0.0)
        yi[lq] = vv isa Number ? round(Int, vv) : 0
    end
    if Pref[] < 0
        Pref[] = sum(yi)
    end
    ldi = zeros(nL); usi = zeros(nO)
    recompute!(xi, ldi, usi)
    obj0 = objval(xi, yi)
    xin = copy(xi); yin = copy(yi)
    nsw = local_search!(xi, yi, ldi, usi, dl, (6, 15, 40, 100000))
    t_p1 = time() - t_start
    if check_sol(xi, yi)
        xb = copy(xi); yb = copy(yi)
    else
        xb = copy(xin); yb = copy(yin)
    end
    objb = objval(xb, yb)
    rs = Ref{UInt64}(0x2545F4914F6CDD1D)
    function nextr(n::Int)
        rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rs[] >> 33) % UInt64(max(n, 1))) + 1
    end
    xc = copy(xb); yc = copy(yb); ldc = zeros(nL); usc = zeros(nO)
    n_ils = 0; n_acc = 0
    while time() < dl - 0.05
        n_ils += 1
        copyto!(xc, xb); copyto!(yc, yb); recompute!(xc, ldc, usc)
        nm = 1 + (n_ils - 1) % 3
        for t in 1:nm
            time() > dl && break
            estr, esta = estimates(xc, yc, ldc, usc)
            remL = [l for l in sortperm(estr) if isfinite(estr[l])]
            addL = [l for l in sortperm(esta) if isfinite(esta[l])]
            (isempty(remL) || isempty(addL)) && break
            a = remL[nextr(min(20, length(remL)))]
            b = addL[nextr(min(20, length(addL)))]
            a == b && continue
            res = eval_swap(xc, yc, ldc, usc, a, b, dl, zerow)
            isfinite(res[1]) || continue
            copyto!(xc, res[2]); copyto!(yc, res[3]); copyto!(ldc, res[4]); copyto!(usc, res[5])
        end
        recompute!(xc, ldc, usc)
        time() > dl && break
        local_search!(xc, yc, ldc, usc, dl, (6, 15, 40))
        ov = objval(xc, yc)
        if ov < objb - 1e-6 && check_sol(xc, yc)
            copyto!(xb, xc); copyto!(yb, yc); objb = ov; n_acc += 1
        end
    end
    if objb < obj0 - 1e-9 && check_sol(xb, yb)
        return Dict{String,Any}("method" => "agent_generated", "variables" => build_out(xb, yb), "diagnostics" => Dict{String,Any}("obj_in" => sgnv * obj0, "obj_out" => sgnv * objb, "swaps" => nsw, "phase1_time" => t_p1, "ils_iters" => n_ils, "ils_accepted" => n_acc))
    end
    fsv = Dict{String,Float64}(String(kq) => Float64(vq) for (kq, vq) in feasible_solution)
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsv, "diagnostics" => Dict{String,Any}("obj_in" => sgnv * obj0, "improved" => false, "swaps" => nsw, "ils_iters" => n_ils))
end