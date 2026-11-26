function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    orig = lr.original
    model = orig.model
    vnames = orig.variable_names
    nv = length(vnames)
    vidx = Dict{String,Int}()
    for k in 1:nv
        vidx[vnames[k]] = k
    end
    vrefk = Dict{VariableRef,Int}()
    lbv = zeros(nv)
    ubv = fill(Inf, nv)
    for vr in all_variables(model)
        kk = get(vidx, name(vr), 0)
        kk == 0 && continue
        vrefk[vr] = kk
        if has_lower_bound(vr)
            lbv[kk] = lower_bound(vr)
        end
        if has_upper_bound(vr)
            ubv[kk] = upper_bound(vr)
        end
        if is_binary(vr)
            lbv[kk] = max(lbv[kk], 0.0)
            ubv[kk] = min(ubv[kk], 1.0)
        end
    end
    objf = objective_function(model)
    objconst = Float64(objf.constant)
    coef = zeros(nv)
    for (vr, cv) in objf.terms
        kk = get(vrefk, vr, 0)
        if kk > 0
            coef[kk] += cv
        end
    end
    vkind = zeros(Int, nv)
    xmap = Dict{Tuple{Int,Int},Int}()
    zmap = Dict{Tuple{Int,Int},Int}()
    ymap = Dict{Int,Int}()
    for k in 1:nv
        parts = split(vnames[k], '_')
        if length(parts) == 3 && (parts[1] == "x" || parts[1] == "z")
            ii = tryparse(Int, parts[2]); jj = tryparse(Int, parts[3])
            (ii === nothing || jj === nothing) && continue
            if parts[1] == "x"
                xmap[(ii, jj)] = k; vkind[k] = 1
            else
                zmap[(ii, jj)] = k
            end
        elseif length(parts) == 2 && parts[1] == "y"
            jj = tryparse(Int, parts[2])
            jj === nothing && continue
            ymap[jj] = k; vkind[k] = 3
        end
    end
    plist = sort(collect(keys(xmap)))
    ordnums = sort(unique(Int[pp[1] for pp in plist]))
    lotnums = sort(unique(vcat(Int[pp[2] for pp in plist], collect(keys(ymap)))))
    oid = Dict{Int,Int}()
    for (t, o) in enumerate(ordnums)
        oid[o] = t
    end
    lid = Dict{Int,Int}()
    for (t, o) in enumerate(lotnums)
        lid[o] = t
    end
    nO = length(ordnums); nL = length(lotnums); nA = length(plist)
    arc_o = Int[oid[pp[1]] for pp in plist]
    arc_l = Int[lid[pp[2]] for pp in plist]
    arc_x = Int[xmap[pp] for pp in plist]
    arc_z = Int[get(zmap, pp, 0) for pp in plist]
    lot_y = Int[get(ymap, ln, 0) for ln in lotnums]
    varc = zeros(Int, nv); vlot = zeros(Int, nv)
    for a in 1:nA
        varc[arc_x[a]] = a
        if arc_z[a] > 0
            varc[arc_z[a]] = a; vkind[arc_z[a]] = 2
        end
    end
    for l in 1:nL
        if lot_y[l] > 0
            vlot[lot_y[l]] = l
        end
    end
    acost = Float64[coef[arc_x[a]] for a in 1:nA]
    ycoef = Float64[lot_y[l] > 0 ? coef[lot_y[l]] : 0.0 for l in 1:nL]
    wminA = zeros(nA); wmaxA = fill(Inf, nA); ocap = fill(Inf, nO); Tl = fill(NaN, nL)
    Pval = -1
    for (F, Sset) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, Sset)
            co = constraint_object(cref)
            fn = co.func; st = co.set
            sg = 0.0; rhs = 0.0
            if st isa MOI.LessThan
                sg = 1.0; rhs = Float64(st.upper)
            elseif st isa MOI.GreaterThan
                sg = -1.0; rhs = Float64(st.lower)
            elseif st isa MOI.EqualTo
                sg = 0.0; rhs = Float64(st.value)
            else
                continue
            end
            rhs -= Float64(fn.constant)
            nx = 0; nz = 0; ny = 0; nn = 0
            ax0 = 0.0; axsame = true; az = 0.0; ay = 0.0; xa = 0; za = 0; yl = 0; xo = 0; sameo = true
            for (vr, cv) in fn.terms
                kk = get(vrefk, vr, 0)
                kd = kk > 0 ? vkind[kk] : 0
                if kd == 1
                    nx += 1
                    if nx == 1
                        ax0 = cv
                    elseif abs(cv - ax0) > 1e-12
                        axsame = false
                    end
                    xa = varc[kk]
                    if xo == 0
                        xo = arc_o[xa]
                    elseif xo != arc_o[xa]
                        sameo = false
                    end
                elseif kd == 2
                    nz += 1; az = cv; za = varc[kk]
                elseif kd == 3
                    ny += 1; ay = cv; yl = vlot[kk]
                else
                    nn += 1
                end
            end
            nn > 0 && continue
            if nx == 1 && nz == 1 && ny == 0 && sg != 0.0 && xa == za && xa > 0
                axn = sg * ax0; azn = sg * az
                if azn > 0 && axn < 0
                    wminA[xa] = max(wminA[xa], azn / (-axn))
                elseif azn < 0 && axn > 0
                    wmaxA[xa] = min(wmaxA[xa], (-azn) / axn)
                end
            elseif nx == 0 && nz == 0 && ny >= 1 && sg == 0.0
                Pval = round(Int, rhs)
            elseif nx >= 1 && ny == 1 && nz == 0 && sg != 0.0 && axsame && yl > 0
                axn = sg * ax0; ayn = sg * ay
                if axn > 0 && ayn < 0
                    tv = -ayn / axn
                    Tl[yl] = isnan(Tl[yl]) ? tv : min(Tl[yl], tv)
                end
            elseif nx >= 1 && ny == 0 && nz == 0 && sameo && axsame && sg != 0.0 && xo > 0
                axn = sg * ax0
                if axn > 0
                    ocap[xo] = min(ocap[xo], sg * rhs / axn)
                end
            end
        end
    end
    Tg = 0.0
    for l in 1:nL
        if !isnan(Tl[l])
            Tg = max(Tg, Tl[l])
        end
    end
    for l in 1:nL
        if isnan(Tl[l])
            Tl[l] = Tg
        end
        if lot_y[l] == 0
            Tl[l] = 0.0
        end
    end
    acap = zeros(nA)
    for a in 1:nA
        u = ubv[arc_x[a]]
        oc = ocap[arc_o[a]]
        if isfinite(oc)
            u = min(u, oc)
        end
        if arc_z[a] > 0 && isfinite(ubv[arc_z[a]]) && isfinite(wmaxA[a])
            u = min(u, wmaxA[a] * floor(ubv[arc_z[a]]))
        end
        if !isfinite(u)
            u = 1e6
        end
        if isfinite(wmaxA[a]) && wmaxA[a] <= 1e-12
            u = 0.0; wmaxA[a] = 1.0
        end
        acap[a] = max(0.0, u)
        if !isfinite(wmaxA[a])
            wmaxA[a] = max(acap[a], 1.0)
        end
    end
    ordArcs = [Int[] for _ in 1:nO]
    lotArcs = [Int[] for _ in 1:nL]
    for a in 1:nA
        push!(ordArcs[arc_o[a]], a); push!(lotArcs[arc_l[a]], a)
    end
    for o in 1:nO
        if !isfinite(ocap[o])
            ss = 0.0
            for a in ordArcs[o]
                ss += acap[a]
            end
            ocap[o] = ss
        end
    end
    function fdown(a::Int, xin::Float64)
        local wmn = wminA[a]
        local wmx = wmaxA[a]
        if xin <= 1e-9 || xin < wmn - 1e-9
            return (0.0, 0)
        end
        local zz = max(1, ceil(Int, xin / wmx - 1e-9))
        if zz * wmn <= xin + 1e-9
            local xx = min(xin, zz * wmx)
            xx = max(xx, zz * wmn)
            return (xx, zz)
        end
        zz -= 1
        if zz <= 0
            return (0.0, 0)
        end
        return (zz * wmx, zz)
    end
    negarcs = Int[a for a in 1:nA if acost[a] < -1e-12]
    sort!(negarcs, by = q -> (acost[q], q))
    function greedy_fill!(xv::Vector{Float64}, ol::Vector{Float64}, ll::Vector{Float64}, Uc::Vector{Float64})
        for pass in 1:3
            local changed = false
            for a in negarcs
                local o = arc_o[a]
                local l = arc_l[a]
                local room = min(Uc[l] - ll[l], ocap[o] - ol[o], acap[a] - xv[a])
                room <= 1e-9 && continue
                local res = fdown(a, xv[a] + room)
                local d = res[1] - xv[a]
                if d > 1e-9
                    xv[a] = res[1]; ol[o] += d; ll[l] += d; changed = true
                end
            end
            changed || break
        end
        return nothing
    end
    srcd = Dict{String,Float64}()
    srcname = "none"
    agp = get(raw_data, "aggregate_primal", nothing)
    if agp isa AbstractDict
        avv = get(agp, "variables", nothing)
        if avv isa AbstractDict && !isempty(avv)
            for (kk, vv) in avv
                if vv isa Real
                    srcd[string(kk)] = Float64(vv)
                end
            end
            srcname = "aggregate"
        end
    end
    if isempty(srcd)
        rvv = get(raw_data, "variables", nothing)
        if rvv isa AbstractDict
            for (kk, vv) in rvv
                if vv isa Real
                    srcd[string(kk)] = Float64(vv)
                end
            end
            srcname = "subproblem"
        end
    end
    yraw = zeros(nL)
    yv = zeros(Int, nL)
    yub = fill(div(typemax(Int), 4), nL)
    for l in 1:nL
        lot_y[l] == 0 && continue
        yraw[l] = get(srcd, vnames[lot_y[l]], 0.0)
        ubk = ubv[lot_y[l]]
        if isfinite(ubk)
            yub[l] = floor(Int, ubk + 1e-9)
        end
        ylo = max(0, ceil(Int, lbv[lot_y[l]] - 1e-9))
        yv[l] = clamp(round(Int, yraw[l]), ylo, max(ylo, yub[l]))
    end
    dem = zeros(nL)
    for a in 1:nA
        if acost[a] < 0
            dem[arc_l[a]] += acap[a]
        end
    end
    if Pval >= 0
        guard = 0
        while sum(yv) > Pval && guard < 1000000
            guard += 1
            bl = 0; bkey = (Inf, Inf)
            for l in 1:nL
                (lot_y[l] > 0 && yv[l] > 0) || continue
                key = (yraw[l] - yv[l], -ycoef[l])
                if bl == 0 || key < bkey
                    bl = l; bkey = key
                end
            end
            bl == 0 && break
            yv[bl] -= 1
        end
        while sum(yv) < Pval && guard < 2000000
            guard += 1
            bl = 0; bkey = (-Inf, -Inf)
            for l in 1:nL
                (lot_y[l] > 0 && yv[l] < yub[l]) || continue
                key = (yraw[l] - yv[l], (Tl[l] > 0 ? dem[l] / Tl[l] : 0.0) - yv[l])
                if bl == 0 || key > bkey
                    bl = l; bkey = key
                end
            end
            bl == 0 && break
            yv[bl] += 1
        end
    end
    U = Float64[Tl[l] * yv[l] for l in 1:nL]
    xv = zeros(nA)
    for a in 1:nA
        xv[a] = clamp(get(srcd, vnames[arc_x[a]], 0.0), 0.0, acap[a])
    end
    ol = zeros(nO); ll = zeros(nL)
    for a in 1:nA
        ol[arc_o[a]] += xv[a]; ll[arc_l[a]] += xv[a]
    end
    for l in 1:nL
        if ll[l] > U[l] + 1e-9
            ex = ll[l] - U[l]
            for a in sort(lotArcs[l], by = q -> (-acost[q], q))
                ex <= 1e-12 && break
                xv[a] <= 0.0 && continue
                r = min(xv[a], ex)
                xv[a] -= r; ex -= r; ll[l] -= r; ol[arc_o[a]] -= r
            end
        end
    end
    ncut = 0
    for o in 1:nO
        if ol[o] > ocap[o] + 1e-9
            ex = ol[o] - ocap[o]
            for a in sort(ordArcs[o], by = q -> (-acost[q], q))
                ex <= 1e-12 && break
                xv[a] <= 0.0 && continue
                ncut += 1
                if xv[a] - ex >= wminA[a]
                    xv[a] -= ex; ll[arc_l[a]] -= ex; ol[o] -= ex; ex = 0.0
                else
                    r = xv[a]; xv[a] = 0.0; ll[arc_l[a]] -= r; ol[o] -= r; ex -= r
                end
            end
        end
    end
    for a in 1:nA
        rd = fdown(a, xv[a])
        xv[a] = rd[1]
    end
    fill!(ol, 0.0); fill!(ll, 0.0)
    for a in 1:nA
        ol[arc_o[a]] += xv[a]; ll[arc_l[a]] += xv[a]
    end
    greedy_fill!(xv, ol, ll, U)
    vals = Dict{String,Float64}()
    for a in 1:nA
        rd = fdown(a, xv[a])
        vals[vnames[arc_x[a]]] = rd[1]
        if arc_z[a] > 0
            vals[vnames[arc_z[a]]] = Float64(rd[2])
        end
    end
    for l in 1:nL
        if lot_y[l] > 0
            vals[vnames[lot_y[l]]] = Float64(yv[l])
        end
    end
    for k in 1:nv
        nm = vnames[k]
        if !haskey(vals, nm)
            v0 = 0.0
            if isfinite(lbv[k])
                v0 = max(v0, lbv[k])
            end
            if isfinite(ubv[k])
                v0 = min(v0, ubv[k])
            end
            vals[nm] = v0
        end
    end
    ob = objconst
    for k in 1:nv
        ob += coef[k] * vals[vnames[k]]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("source" => srcname, "n_orders" => nO, "n_lots" => nL, "n_cut_arcs" => ncut, "objective" => ob))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    hard = t0 + max(0.3, 0.92 * budget - 0.5)
    fsvals = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fsvals[string(kk)] = Float64(vv)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fsvals, "diagnostics" => Dict{String,Any}("improved" => false))
    try
        orig = lr.original
        model = orig.model
        vnames = orig.variable_names
        nv = length(vnames)
        vidx = Dict{String,Int}()
        for k in 1:nv
            vidx[vnames[k]] = k
        end
        vrefk = Dict{VariableRef,Int}()
        lbv = zeros(nv)
        ubv = fill(Inf, nv)
        for vr in all_variables(model)
            kk = get(vidx, name(vr), 0)
            kk == 0 && continue
            vrefk[vr] = kk
            if has_lower_bound(vr)
                lbv[kk] = lower_bound(vr)
            end
            if has_upper_bound(vr)
                ubv[kk] = upper_bound(vr)
            end
            if is_binary(vr)
                lbv[kk] = max(lbv[kk], 0.0)
                ubv[kk] = min(ubv[kk], 1.0)
            end
        end
        objf = objective_function(model)
        objconst = Float64(objf.constant)
        coef = zeros(nv)
        for (vr, cv) in objf.terms
            kk = get(vrefk, vr, 0)
            if kk > 0
                coef[kk] += cv
            end
        end
        vkind = zeros(Int, nv)
        xmap = Dict{Tuple{Int,Int},Int}()
        zmap = Dict{Tuple{Int,Int},Int}()
        ymap = Dict{Int,Int}()
        for k in 1:nv
            parts = split(vnames[k], '_')
            if length(parts) == 3 && (parts[1] == "x" || parts[1] == "z")
                ii = tryparse(Int, parts[2]); jj = tryparse(Int, parts[3])
                (ii === nothing || jj === nothing) && continue
                if parts[1] == "x"
                    xmap[(ii, jj)] = k; vkind[k] = 1
                else
                    zmap[(ii, jj)] = k
                end
            elseif length(parts) == 2 && parts[1] == "y"
                jj = tryparse(Int, parts[2])
                jj === nothing && continue
                ymap[jj] = k; vkind[k] = 3
            end
        end
        plist = sort(collect(keys(xmap)))
        ordnums = sort(unique(Int[pp[1] for pp in plist]))
        lotnums = sort(unique(vcat(Int[pp[2] for pp in plist], collect(keys(ymap)))))
        oid = Dict{Int,Int}()
        for (t, o) in enumerate(ordnums)
            oid[o] = t
        end
        lid = Dict{Int,Int}()
        for (t, o) in enumerate(lotnums)
            lid[o] = t
        end
        nO = length(ordnums); nL = length(lotnums); nA = length(plist)
        arc_o = Int[oid[pp[1]] for pp in plist]
        arc_l = Int[lid[pp[2]] for pp in plist]
        arc_x = Int[xmap[pp] for pp in plist]
        arc_z = Int[get(zmap, pp, 0) for pp in plist]
        lot_y = Int[get(ymap, ln, 0) for ln in lotnums]
        varc = zeros(Int, nv); vlot = zeros(Int, nv)
        for a in 1:nA
            varc[arc_x[a]] = a
            if arc_z[a] > 0
                varc[arc_z[a]] = a; vkind[arc_z[a]] = 2
            end
        end
        for l in 1:nL
            if lot_y[l] > 0
                vlot[lot_y[l]] = l
            end
        end
        acost = Float64[coef[arc_x[a]] for a in 1:nA]
        ycoef = Float64[lot_y[l] > 0 ? coef[lot_y[l]] : 0.0 for l in 1:nL]
        wminA = zeros(nA); wmaxA = fill(Inf, nA); ocap = fill(Inf, nO); Tl = fill(NaN, nL)
        Pval = -1
        for (F, Sset) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, Sset)
                co = constraint_object(cref)
                fn = co.func; st = co.set
                sg = 0.0; rhs = 0.0
                if st isa MOI.LessThan
                    sg = 1.0; rhs = Float64(st.upper)
                elseif st isa MOI.GreaterThan
                    sg = -1.0; rhs = Float64(st.lower)
                elseif st isa MOI.EqualTo
                    sg = 0.0; rhs = Float64(st.value)
                else
                    continue
                end
                rhs -= Float64(fn.constant)
                nx = 0; nz = 0; ny = 0; nn = 0
                ax0 = 0.0; axsame = true; az = 0.0; ay = 0.0; xa = 0; za = 0; yl = 0; xo = 0; sameo = true
                for (vr, cv) in fn.terms
                    kk = get(vrefk, vr, 0)
                    kd = kk > 0 ? vkind[kk] : 0
                    if kd == 1
                        nx += 1
                        if nx == 1
                            ax0 = cv
                        elseif abs(cv - ax0) > 1e-12
                            axsame = false
                        end
                        xa = varc[kk]
                        if xo == 0
                            xo = arc_o[xa]
                        elseif xo != arc_o[xa]
                            sameo = false
                        end
                    elseif kd == 2
                        nz += 1; az = cv; za = varc[kk]
                    elseif kd == 3
                        ny += 1; ay = cv; yl = vlot[kk]
                    else
                        nn += 1
                    end
                end
                nn > 0 && continue
                if nx == 1 && nz == 1 && ny == 0 && sg != 0.0 && xa == za && xa > 0
                    axn = sg * ax0; azn = sg * az
                    if azn > 0 && axn < 0
                        wminA[xa] = max(wminA[xa], azn / (-axn))
                    elseif azn < 0 && axn > 0
                        wmaxA[xa] = min(wmaxA[xa], (-azn) / axn)
                    end
                elseif nx == 0 && nz == 0 && ny >= 1 && sg == 0.0
                    Pval = round(Int, rhs)
                elseif nx >= 1 && ny == 1 && nz == 0 && sg != 0.0 && axsame && yl > 0
                    axn = sg * ax0; ayn = sg * ay
                    if axn > 0 && ayn < 0
                        tv = -ayn / axn
                        Tl[yl] = isnan(Tl[yl]) ? tv : min(Tl[yl], tv)
                    end
                elseif nx >= 1 && ny == 0 && nz == 0 && sameo && axsame && sg != 0.0 && xo > 0
                    axn = sg * ax0
                    if axn > 0
                        ocap[xo] = min(ocap[xo], sg * rhs / axn)
                    end
                end
            end
        end
        Tg = 0.0
        for l in 1:nL
            if !isnan(Tl[l])
                Tg = max(Tg, Tl[l])
            end
        end
        for l in 1:nL
            if isnan(Tl[l])
                Tl[l] = Tg
            end
            if lot_y[l] == 0
                Tl[l] = 0.0
            end
        end
        acap = zeros(nA)
        for a in 1:nA
            u = ubv[arc_x[a]]
            oc = ocap[arc_o[a]]
            if isfinite(oc)
                u = min(u, oc)
            end
            if arc_z[a] > 0 && isfinite(ubv[arc_z[a]]) && isfinite(wmaxA[a])
                u = min(u, wmaxA[a] * floor(ubv[arc_z[a]]))
            end
            if !isfinite(u)
                u = 1e6
            end
            if isfinite(wmaxA[a]) && wmaxA[a] <= 1e-12
                u = 0.0; wmaxA[a] = 1.0
            end
            acap[a] = max(0.0, u)
            if !isfinite(wmaxA[a])
                wmaxA[a] = max(acap[a], 1.0)
            end
        end
        ordArcs = [Int[] for _ in 1:nO]
        lotArcs = [Int[] for _ in 1:nL]
        for a in 1:nA
            push!(ordArcs[arc_o[a]], a); push!(lotArcs[arc_l[a]], a)
        end
        for o in 1:nO
            if !isfinite(ocap[o])
                ss = 0.0
                for a in ordArcs[o]
                    ss += acap[a]
                end
                ocap[o] = ss
            end
        end
        function fdown(a::Int, xin::Float64)
            local wmn = wminA[a]
            local wmx = wmaxA[a]
            if xin <= 1e-9 || xin < wmn - 1e-9
                return (0.0, 0)
            end
            local zz = max(1, ceil(Int, xin / wmx - 1e-9))
            if zz * wmn <= xin + 1e-9
                local xx = min(xin, zz * wmx)
                xx = max(xx, zz * wmn)
                return (xx, zz)
            end
            zz -= 1
            if zz <= 0
                return (0.0, 0)
            end
            return (zz * wmx, zz)
        end
        function fup(a::Int, xin::Float64)
            local wmn = wminA[a]
            local wmx = wmaxA[a]
            if xin <= wmn
                return wmn > 0 ? (wmn, 1) : fdown(a, xin)
            end
            local zz = max(1, ceil(Int, xin / wmx - 1e-9))
            if zz * wmn <= xin + 1e-9
                return (max(xin, zz * wmn), zz)
            end
            return (zz * wmn, zz)
        end
        function fupv(a::Int, v::Float64)::Float64
            v <= 1e-9 && return 0.0
            local wmn = wminA[a]
            local wmx = wmaxA[a]
            local k = max(1, ceil(Int, v / wmx - 1e-9))
            if k * wmn <= v + 1e-9
                return v
            end
            return k * wmn
        end
        negarcs = Int[a for a in 1:nA if acost[a] < -1e-12]
        sort!(negarcs, by = q -> (acost[q], q))
        function greedy_fill!(xv::Vector{Float64}, ol::Vector{Float64}, ll::Vector{Float64}, Uc::Vector{Float64})
            for pass in 1:3
                local changed = false
                for a in negarcs
                    local o = arc_o[a]
                    local l = arc_l[a]
                    local room = min(Uc[l] - ll[l], ocap[o] - ol[o], acap[a] - xv[a])
                    room <= 1e-9 && continue
                    local res = fdown(a, xv[a] + room)
                    local d = res[1] - xv[a]
                    if d > 1e-9
                        xv[a] = res[1]; ol[o] += d; ll[l] += d; changed = true
                    end
                end
                changed || break
            end
            return nothing
        end
        function pair_best(a1::Int, x1::Float64, a2::Int, x2::Float64, Rs::Float64, A2::Float64)
            local c1 = acost[a1]
            local c2 = acost[a2]
            local bd = Inf
            local bx1 = x1
            local bx2 = x2
            for k in 1:4
                local need = 0.0
                if k == 1
                    need = fupv(a2, x2 + 1e-6) - x2 - Rs
                elseif k == 2
                    need = fdown(a2, x2 + A2)[1] - x2 - Rs
                elseif k == 3
                    need = x1
                else
                    x2 > 1e-9 || continue
                    local kk = max(1, ceil(Int, x2 / wmaxA[a2] - 1e-9))
                    need = min(kk * wmaxA[a2], x2 + A2) - x2 - Rs
                end
                need = max(need, 0.0)
                need > x1 + 1e-9 && continue
                local x1n = need >= x1 - 1e-9 ? 0.0 : fdown(a1, x1 - need)[1]
                local d1 = x1 - x1n
                local av = min(A2, Rs + d1)
                av > 1e-9 || continue
                local x2n = fdown(a2, x2 + av)[1]
                local d2 = x2n - x2
                d2 > 1e-9 || continue
                local nd = max(0.0, d2 - Rs)
                local x1t = nd >= x1 - 1e-9 ? 0.0 : fdown(a1, x1 - nd)[1]
                if x1t > x1n && x1 - x1t + Rs >= d2
                    x1n = x1t; d1 = x1 - x1n
                end
                local dl = c2 * d2 - c1 * d1
                if dl < bd
                    bd = dl; bx1 = x1n; bx2 = x2n
                end
            end
            return (bd, bx1, bx2)
        end
        function refine!(xv::Vector{Float64}, yvv::Vector{Int}, tlim::Float64)::Int
            local Uc = Float64[Tl[l] * yvv[l] for l in 1:nL]
            local ol = zeros(nO)
            local ll = zeros(nL)
            for a in 1:nA
                ol[arc_o[a]] += xv[a]; ll[arc_l[a]] += xv[a]
            end
            local nmv = 0
            for pass in 1:100
                time() > tlim && break
                greedy_fill!(xv, ol, ll, Uc)
                local imp = false
                for l in 1:nL
                    time() > tlim && break
                    Uc[l] > 1e-9 || continue
                    for a1 in lotArcs[l]
                        local x1 = xv[a1]
                        x1 > 1e-9 || continue
                        local o1 = arc_o[a1]
                        local Rs = max(0.0, Uc[l] - ll[l])
                        local bd = -1e-6
                        local b2 = 0
                        local bx1 = 0.0
                        local bx2 = 0.0
                        local b3 = 0
                        local bx3 = 0.0
                        for a2 in lotArcs[l]
                            (a2 != a1 && acost[a2] < -1e-12) || continue
                            local o2 = arc_o[a2]
                            local x2 = xv[a2]
                            local A2 = min(acap[a2] - x2, ocap[o2] - ol[o2])
                            A2 > 1e-9 || continue
                            local pr = pair_best(a1, x1, a2, x2, Rs, A2)
                            isfinite(pr[1]) || continue
                            local d1 = x1 - pr[2]
                            local c3 = 0
                            local x3b = 0.0
                            local d3v = 0.0
                            if d1 > 1e-9
                                local rmo = ocap[o1] - ol[o1] + d1
                                for a3 in ordArcs[o1]
                                    (a3 != a1 && acost[a3] < -1e-12) || continue
                                    local l3 = arc_l[a3]
                                    local x3 = xv[a3]
                                    local av = min(acap[a3] - x3, Uc[l3] - ll[l3], rmo)
                                    av > 1e-9 || continue
                                    local x3n = fdown(a3, x3 + av)[1]
                                    local dv = acost[a3] * (x3n - x3)
                                    if dv < d3v
                                        d3v = dv; c3 = a3; x3b = x3n
                                    end
                                end
                            end
                            local tot = pr[1] + d3v
                            if tot < bd
                                bd = tot; b2 = a2; bx1 = pr[2]; bx2 = pr[3]; b3 = c3; bx3 = x3b
                            end
                        end
                        if b2 > 0
                            local d1 = xv[a1] - bx1
                            xv[a1] = bx1; ol[o1] -= d1; ll[l] -= d1
                            local d2 = bx2 - xv[b2]
                            xv[b2] = bx2; ol[arc_o[b2]] += d2; ll[l] += d2
                            if b3 > 0
                                local d3 = bx3 - xv[b3]
                                xv[b3] = bx3; ol[o1] += d3; ll[arc_l[b3]] += d3
                            end
                            nmv += 1; imp = true
                        end
                    end
                end
                for o in 1:nO
                    time() > tlim && break
                    for a1 in ordArcs[o]
                        local x1 = xv[a1]
                        x1 > 1e-9 || continue
                        local l1 = arc_l[a1]
                        local Rs = max(0.0, ocap[o] - ol[o])
                        local bd = -1e-6
                        local b2 = 0
                        local bx1 = 0.0
                        local bx2 = 0.0
                        local b3 = 0
                        local bx3 = 0.0
                        for a2 in ordArcs[o]
                            (a2 != a1 && acost[a2] < -1e-12) || continue
                            local l2 = arc_l[a2]
                            local x2 = xv[a2]
                            local A2 = min(acap[a2] - x2, Uc[l2] - ll[l2])
                            A2 > 1e-9 || continue
                            local pr = pair_best(a1, x1, a2, x2, Rs, A2)
                            isfinite(pr[1]) || continue
                            local d1 = x1 - pr[2]
                            local c3 = 0
                            local x3b = 0.0
                            local d3v = 0.0
                            if d1 > 1e-9
                                local rml = Uc[l1] - ll[l1] + d1
                                for a3 in lotArcs[l1]
                                    (a3 != a1 && acost[a3] < -1e-12) || continue
                                    local o3 = arc_o[a3]
                                    local x3 = xv[a3]
                                    local av = min(acap[a3] - x3, ocap[o3] - ol[o3], rml)
                                    av > 1e-9 || continue
                                    local x3n = fdown(a3, x3 + av)[1]
                                    local dv = acost[a3] * (x3n - x3)
                                    if dv < d3v
                                        d3v = dv; c3 = a3; x3b = x3n
                                    end
                                end
                            end
                            local tot = pr[1] + d3v
                            if tot < bd
                                bd = tot; b2 = a2; bx1 = pr[2]; bx2 = pr[3]; b3 = c3; bx3 = x3b
                            end
                        end
                        if b2 > 0
                            local d1 = xv[a1] - bx1
                            xv[a1] = bx1; ol[o] -= d1; ll[l1] -= d1
                            local d2 = bx2 - xv[b2]
                            xv[b2] = bx2; ol[o] += d2; ll[arc_l[b2]] += d2
                            if b3 > 0
                                local d3 = bx3 - xv[b3]
                                xv[b3] = bx3; ol[arc_o[b3]] += d3; ll[l1] += d3
                            end
                            nmv += 1; imp = true
                        end
                    end
                end
                imp || break
            end
            return nmv
        end
        fsobj = objconst
        for k in 1:nv
            fsobj += coef[k] * get(fsvals, vnames[k], 0.0)
        end
        yub = fill(div(typemax(Int), 4), nL)
        yv = zeros(Int, nL)
        for l in 1:nL
            if lot_y[l] > 0
                yv[l] = max(0, round(Int, get(fsvals, vnames[lot_y[l]], 0.0)))
                if isfinite(ubv[lot_y[l]])
                    yub[l] = floor(Int, ubv[lot_y[l]] + 1e-9)
                end
            end
        end
        yfs = copy(yv)
        U = Float64[Tl[l] * yv[l] for l in 1:nL]
        nN = nO + nL + 2
        SN = 1
        TN = nN
        eto = Int[]; ecap = Float64[]; ecost = Float64[]
        adj = [Int[] for _ in 1:nN]
        function adde!(uu::Int, vv::Int, cc::Float64, ww::Float64)
            push!(eto, vv); push!(ecap, cc); push!(ecost, ww); push!(adj[uu], length(eto))
            push!(eto, uu); push!(ecap, 0.0); push!(ecost, -ww); push!(adj[vv], length(eto))
            return length(eto) - 1
        end
        revE(e::Int) = isodd(e) ? e + 1 : e - 1
        es = Int[adde!(SN, 1 + o, ocap[o], 0.0) for o in 1:nO]
        ea = Int[adde!(1 + arc_o[a], 1 + nO + arc_l[a], acap[a], acost[a]) for a in 1:nA]
        el = Int[adde!(1 + nO + l, TN, U[l], 0.0) for l in 1:nL]
        ecap0 = copy(ecap)
        dist = fill(Inf, nN); pe = zeros(Int, nN); plen = zeros(Int, nN); inq = falses(nN); qb = zeros(Int, nN + 1)
        function spfa!(src::Int, allow_st::Bool, allow_ts::Bool)::Int
            for w0 in 1:nN
                dist[w0] = Inf; pe[w0] = 0; plen[w0] = 0; inq[w0] = false
            end
            dist[src] = 0.0
            local qh = 1
            local qt = 2
            qb[1] = src; inq[src] = true
            local cnt = 0
            while qh != qt
                local uu = qb[qh]
                qh = qh == nN + 1 ? 1 : qh + 1
                inq[uu] = false
                local du = dist[uu]
                for e in adj[uu]
                    ecap[e] > 1e-9 || continue
                    local vv = eto[e]
                    vv == src && continue
                    local nd = du + ecost[e]
                    if nd < dist[vv] - 1e-12
                        dist[vv] = nd; pe[vv] = e; plen[vv] = plen[uu] + 1
                        plen[vv] > nN && return vv
                        if !inq[vv]
                            inq[vv] = true; qb[qt] = vv; qt = qt == nN + 1 ? 1 : qt + 1
                        end
                    end
                end
                if allow_st && uu == SN && src != TN && du < dist[TN] - 1e-12
                    dist[TN] = du; pe[TN] = -1; plen[TN] = plen[uu] + 1
                    if !inq[TN]
                        inq[TN] = true; qb[qt] = TN; qt = qt == nN + 1 ? 1 : qt + 1
                    end
                end
                if allow_ts && uu == TN && src != SN && du < dist[SN] - 1e-12
                    dist[SN] = du; pe[SN] = -2; plen[SN] = plen[uu] + 1
                    if !inq[SN]
                        inq[SN] = true; qb[qt] = SN; qt = qt == nN + 1 ? 1 : qt + 1
                    end
                end
                cnt += 1
                if (cnt & 255) == 0 && time() > hard
                    return -1
                end
            end
            return 0
        end
        function spfa_rev!()::Int
            for w0 in 1:nN
                dist[w0] = Inf; pe[w0] = 0; plen[w0] = 0; inq[w0] = false
            end
            dist[TN] = 0.0
            local qh = 1
            local qt = 2
            qb[1] = TN; inq[TN] = true
            local cnt = 0
            while qh != qt
                local uu = qb[qh]
                qh = qh == nN + 1 ? 1 : qh + 1
                inq[uu] = false
                local du = dist[uu]
                for e in adj[uu]
                    local r = revE(e)
                    ecap[r] > 1e-9 || continue
                    local ww = eto[e]
                    ww == TN && continue
                    local nd = du + ecost[r]
                    if nd < dist[ww] - 1e-12
                        dist[ww] = nd; pe[ww] = r; plen[ww] = plen[uu] + 1
                        plen[ww] > nN && return ww
                        if !inq[ww]
                            inq[ww] = true; qb[qt] = ww; qt = qt == nN + 1 ? 1 : qt + 1
                        end
                    end
                end
                if uu == TN && du < dist[SN] - 1e-12
                    dist[SN] = du; pe[SN] = -1; plen[SN] = plen[uu] + 1
                    if !inq[SN]
                        inq[SN] = true; qb[qt] = SN; qt = qt == nN + 1 ? 1 : qt + 1
                    end
                end
                cnt += 1
                if (cnt & 255) == 0 && time() > hard
                    return -1
                end
            end
            return 0
        end
        function path_bott(dst::Int, src::Int, b0::Float64)::Float64
            local bv = b0
            local v = dst
            local stp = 0
            while v != src
                local e = pe[v]
                if e == -1
                    v = SN
                elseif e == -2
                    v = TN
                elseif e <= 0
                    return -1.0
                else
                    bv = min(bv, ecap[e]); v = eto[revE(e)]
                end
                stp += 1
                stp > nN + 2 && return -1.0
            end
            return bv
        end
        function push_path!(dst::Int, src::Int, bt::Float64)
            local v = dst
            local stp = 0
            while v != src
                local e = pe[v]
                if e == -1
                    v = SN
                elseif e == -2
                    v = TN
                else
                    ecap[e] -= bt; ecap[revE(e)] += bt; v = eto[revE(e)]
                end
                stp += 1
                stp > nN + 2 && break
            end
            return nothing
        end
        function ssp!()::Bool
            local guard = 0
            while time() < hard
                guard += 1
                guard > 1000000 && return false
                local r = spfa!(SN, false, false)
                r != 0 && return false
                (dist[TN] < -1e-9) || return true
                local bt = path_bott(TN, SN, Inf)
                bt > 1e-9 || return false
                push_path!(TN, SN, bt)
            end
            return false
        end
        function remove_charge!(a::Int)::Bool
            local lnd = 1 + nO + a
            local ee = el[a]
            local newU = U[a] - Tl[a]
            local fa = ecap[ee + 1]
            if fa > newU + 1e-9
                local ex = fa - newU
                ecap[ee + 1] = newU; ecap[ee] = 0.0
                local it = 0
                while ex > 1e-9
                    it += 1
                    it > 100000 && return false
                    local r = spfa!(lnd, true, false)
                    r != 0 && return false
                    isfinite(dist[TN]) || return false
                    local bt = path_bott(TN, lnd, ex)
                    bt > 1e-12 || return false
                    push_path!(TN, lnd, bt)
                    ex -= bt
                end
            else
                ecap[ee] = newU - fa
            end
            U[a] = newU
            return true
        end
        function add_charge!(b::Int)::Bool
            local lnd = 1 + nO + b
            local ee = el[b]
            U[b] += Tl[b]; ecap[ee] += Tl[b]
            local it = 0
            while ecap[ee] > 1e-9
                it += 1
                it > 100000 && break
                local r = spfa!(TN, false, true)
                r != 0 && return false
                dist[lnd] < -1e-9 || break
                local bt = path_bott(lnd, TN, ecap[ee])
                bt > 1e-12 || break
                push_path!(lnd, TN, bt)
                ecap[ee] -= bt; ecap[ee + 1] += bt
            end
            return true
        end
        function flowcost()::Float64
            local s = 0.0
            for a in 1:nA
                s += acost[a] * ecap[ea[a] + 1]
            end
            for l in 1:nL
                s += ycoef[l] * yv[l]
            end
            return s
        end
        costorder = sortperm(acost)
        function candidate_from_flow()
            local xv = zeros(nA)
            for a in 1:nA
                xv[a] = clamp(ecap[ea[a] + 1], 0.0, acap[a])
            end
            local Uc = Float64[Tl[l] * yv[l] for l in 1:nL]
            local ol = zeros(nO)
            local ll = zeros(nL)
            for a in 1:nA
                ol[arc_o[a]] += xv[a]; ll[arc_l[a]] += xv[a]
            end
            for a in costorder
                local x0 = xv[a]
                x0 <= 0.0 && continue
                local o = arc_o[a]
                local l = arc_l[a]
                if x0 <= 1e-9
                    xv[a] = 0.0; ol[o] -= x0; ll[l] -= x0
                    continue
                end
                local rd = fdown(a, x0)
                abs(rd[1] - x0) <= 1e-9 && continue
                local ru = fup(a, x0)
                local du = ru[1] - x0
                if acost[a] < 0 && ru[1] <= acap[a] && ol[o] + du <= ocap[o] && ll[l] + du <= Uc[l]
                    xv[a] = ru[1]; ol[o] += du; ll[l] += du
                else
                    local dd = x0 - rd[1]
                    xv[a] = rd[1]; ol[o] -= dd; ll[l] -= dd
                end
            end
            greedy_fill!(xv, ol, ll, Uc)
            return xv
        end
        function make_and_check(xv::Vector{Float64}, yvv::Vector{Int})
            local vals = Dict{String,Float64}()
            local ol = zeros(nO)
            local ll = zeros(nL)
            local ok = true
            for a in 1:nA
                local rd = fdown(a, xv[a])
                local xx = rd[1]
                local zz = rd[2]
                if xx < -1e-9 || xx > acap[a] + 1e-7
                    ok = false
                end
                if wminA[a] * zz > xx + 1e-7 || xx > wmaxA[a] * zz + 1e-7
                    ok = false
                end
                vals[vnames[arc_x[a]]] = xx
                if arc_z[a] > 0
                    vals[vnames[arc_z[a]]] = Float64(zz)
                end
                ol[arc_o[a]] += xx; ll[arc_l[a]] += xx
            end
            for o in 1:nO
                if ol[o] > ocap[o] + 1e-6
                    ok = false
                end
            end
            local sy = 0
            for l in 1:nL
                if ll[l] > Tl[l] * yvv[l] + 1e-6 || yvv[l] < 0 || yvv[l] > yub[l]
                    ok = false
                end
                sy += yvv[l]
                if lot_y[l] > 0
                    vals[vnames[lot_y[l]]] = Float64(yvv[l])
                end
            end
            if Pval >= 0 && sy != Pval
                ok = false
            end
            local ob = objconst
            for k in 1:nv
                local nm = vnames[k]
                if !haskey(vals, nm)
                    vals[nm] = get(fsvals, nm, 0.0)
                end
                ob += coef[k] * vals[nm]
            end
            return (vals, ok, ob)
        end
        best = fsvals
        bestobj = fsobj
        improved = false
        bestX = Float64[]
        bestY = Int[]
        ssp_ok = ssp!()
        xc0 = candidate_from_flow()
        c0 = make_and_check(xc0, copy(yv))
        if c0[2] && c0[3] < bestobj - 1e-9
            best = c0[1]; bestobj = c0[3]; improved = true; bestX = xc0; bestY = copy(yv)
        end
        curcost = flowcost()
        fs_flowcost = curcost
        lp_flowcost = 1e30
        start_used = "feasible"
        lp_tried = false
        if Pval > 0 && time() < t0 + 0.45 * (hard - t0)
            snapE = copy(ecap); snapU = copy(U); snapY = copy(yv)
            copyto!(ecap, ecap0)
            bigc = 1.0
            for o in 1:nO
                bigc += ocap[o]
            end
            for l in 1:nL
                okl = lot_y[l] > 0 && Tl[l] > 0
                capl = okl ? min(bigc, Tl[l] * Float64(min(yub[l], 1000000))) : 0.0
                ecap[el[l]] = capl; ecap[el[l] + 1] = 0.0
                qu = okl ? ycoef[l] / Tl[l] : 0.0
                ecost[el[l]] = qu; ecost[el[l] + 1] = -qu
            end
            ysum = 0.0
            lpok = true
            gd = 0
            while ysum < Pval - 1e-9
                gd += 1
                if gd > 1000000 || time() > hard
                    lpok = false
                    break
                end
                rr = spfa!(SN, false, false)
                if rr != 0
                    lpok = false
                    break
                end
                dist[TN] < -1e-9 || break
                bt = path_bott(TN, SN, Inf)
                bt > 1e-9 || break
                e = pe[TN]
                e > 0 || break
                lq = eto[revE(e)] - 1 - nO
                (lq >= 1 && lq <= nL && Tl[lq] > 0) || break
                bt = min(bt, (Pval - ysum) * Tl[lq])
                bt > 1e-12 || break
                push_path!(TN, SN, bt)
                ysum += bt / Tl[lq]
            end
            loads = Float64[ecap[el[l] + 1] for l in 1:nL]
            for l in 1:nL
                ecost[el[l]] = 0.0; ecost[el[l] + 1] = 0.0
            end
            ylp = zeros(Int, nL)
            frl = fill(-Inf, nL)
            elig = Int[]
            for l in 1:nL
                (lot_y[l] > 0 && Tl[l] > 0) || continue
                push!(elig, l)
                vq = loads[l] / Tl[l]
                ylp[l] = min(yub[l], max(0, floor(Int, vq + 1e-6)))
                frl[l] = vq - ylp[l]
            end
            sort!(elig, by = q -> (-frl[q], ycoef[q], q))
            sy = sum(ylp)
            pg = 0
            while sy < Pval && !isempty(elig) && pg < 1000
                pg += 1
                added = false
                for l in elig
                    sy >= Pval && break
                    if ylp[l] < yub[l]
                        ylp[l] += 1; sy += 1; added = true
                    end
                end
                added || break
            end
            if lpok && sy == Pval && ylp != snapY && time() < hard - 1.0
                lp_tried = true
                copyto!(ecap, ecap0)
                for l in 1:nL
                    U[l] = Tl[l] * ylp[l]
                    ecap[el[l]] = U[l]; ecap[el[l] + 1] = 0.0
                end
                copyto!(yv, ylp)
                ssp!()
                lp_flowcost = flowcost()
            end
            if lp_tried && lp_flowcost < curcost - 1e-7
                curcost = lp_flowcost
                start_used = "lp"
                xc1 = candidate_from_flow()
                c1 = make_and_check(xc1, copy(yv))
                if c1[2] && c1[3] < bestobj - 1e-9
                    best = c1[1]; bestobj = c1[3]; improved = true; bestX = xc1; bestY = copy(yv)
                end
            else
                copyto!(ecap, snapE); copyto!(U, snapU); copyto!(yv, snapY)
            end
        end
        nmoves = 0
        nevals = 0
        reserve = clamp(0.1 * (hard - t0), 0.6, 3.0)
        lsend = hard - reserve
        K = 10
        tabu = Set{Tuple{Int,Int}}()
        savedbuf = similar(ecap)
        while time() < lsend
            rr1 = spfa!(TN, false, true)
            rr1 != 0 && break
            dT = copy(dist)
            rr2 = spfa_rev!()
            rr2 != 0 && break
            dR = copy(dist)
            remv = fill(-Inf, nL)
            addv = fill(-Inf, nL)
            for l in 1:nL
                (lot_y[l] > 0 && Tl[l] > 0) || continue
                lnn = 1 + nO + l
                if yv[l] < yub[l]
                    g = isfinite(dT[lnn]) ? max(0.0, -dT[lnn]) : 0.0
                    addv[l] = Tl[l] * g - ycoef[l]
                end
                if yv[l] >= 1
                    fl = ecap[el[l] + 1]
                    exc = max(0.0, fl - (U[l] - Tl[l]))
                    rrv = isfinite(dR[lnn]) ? max(0.0, dR[lnn]) : 1e6
                    remv[l] = ycoef[l] - exc * rrv
                end
            end
            As = sort(Int[l for l in 1:nL if remv[l] > -Inf], by = q -> (-remv[q], q))
            Bs = sort(Int[l for l in 1:nL if addv[l] > -Inf], by = q -> (-addv[q], q))
            KA = min(K, length(As)); KB = min(K, length(Bs))
            cands = Tuple{Int,Int}[]
            for i1 in 1:KA, i2 in 1:KB
                if As[i1] != Bs[i2]
                    push!(cands, (As[i1], Bs[i2]))
                end
            end
            isempty(cands) && break
            sort!(cands, by = pr -> (-(remv[pr[1]] + addv[pr[2]]), pr[1], pr[2]))
            found = false
            for pr in cands
                time() > lsend && break
                pr in tabu && continue
                aa = pr[1]; bq = pr[2]
                copyto!(savedbuf, ecap)
                Ua = U[aa]; Ub = U[bq]
                nevals += 1
                ok1 = remove_charge!(aa)
                ok2 = false
                if ok1
                    yv[aa] -= 1
                    ok2 = add_charge!(bq)
                    yv[bq] += 1
                end
                nc = (ok1 && ok2) ? flowcost() : Inf
                if nc < curcost - 1e-7
                    curcost = nc; nmoves += 1; found = true
                    empty!(tabu)
                    xcn = candidate_from_flow()
                    cnd = make_and_check(xcn, copy(yv))
                    if cnd[2] && cnd[3] < bestobj - 1e-9
                        best = cnd[1]; bestobj = cnd[3]; improved = true; bestX = xcn; bestY = copy(yv)
                    end
                    break
                else
                    copyto!(ecap, savedbuf)
                    U[aa] = Ua; U[bq] = Ub
                    if ok1
                        yv[aa] += 1; yv[bq] -= 1
                    end
                    push!(tabu, pr)
                end
            end
            if found
                K = 10
            else
                K >= nL && break
                K = min(nL, K * 3)
            end
        end
        nref = 0
        refined_gain = 0.0
        cl = Tuple{Vector{Float64},Vector{Int}}[]
        if !isempty(bestX)
            push!(cl, (copy(bestX), copy(bestY)))
        end
        if (isempty(bestY) || yv != bestY) && time() < hard - 0.05
            push!(cl, (candidate_from_flow(), copy(yv)))
        end
        xfs = Float64[clamp(get(fsvals, vnames[arc_x[a]], 0.0), 0.0, acap[a]) for a in 1:nA]
        push!(cl, (xfs, copy(yfs)))
        ncl = length(cl)
        for ci in 1:ncl
            tnow = time()
            tnow > hard && break
            tl = tnow + (hard - tnow) / (ncl - ci + 1)
            xr = cl[ci][1]
            yr = cl[ci][2]
            nref += refine!(xr, yr, tl)
            cr = make_and_check(xr, yr)
            if cr[2] && cr[3] < bestobj - 1e-9
                refined_gain += bestobj - cr[3]
                best = cr[1]; bestobj = cr[3]; improved = true
            end
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => best, "diagnostics" => Dict{String,Any}("improved" => improved, "flow_optimal" => ssp_ok, "moves" => nmoves, "evals" => nevals, "objective" => bestobj, "start" => start_used, "lp_tried" => lp_tried, "fs_flowcost" => fs_flowcost, "refine_moves" => nref, "refined_gain" => refined_gain))
    catch err
        return fallback
    end
end