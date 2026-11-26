function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    T0 = time()
    BUD = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    FT = 1e-7
    function dh_build(lrm)
        mdl = lrm.original.model
        vnames = lrm.original.variable_names
        nv = length(vnames)
        pos = Dict{String,Int}()
        for j in 1:nv
            pos[String(vnames[j])] = j
        end
        pint(z) = (w = tryparse(Int, z); w === nothing ? -1 : w)
        xraw = NTuple{4,Int}[]
        yraw = NTuple{6,Int}[]
        nK = 0; nV = 0; nH = 0; nI = 0
        for j in 1:nv
            pp = split(String(vnames[j]), '_')
            if length(pp) == 4 && pp[1] == "x"
                k = pint(pp[2]); v = pint(pp[3]); h = pint(pp[4])
                (k >= 1 && v >= 1 && h >= 1) || continue
                push!(xraw, (j, k, v, h))
                nK = max(nK, k); nV = max(nV, v); nH = max(nH, h)
            elseif length(pp) == 6 && pp[1] == "y"
                k = pint(pp[2]); v = pint(pp[3]); h = pint(pp[4]); i = pint(pp[5]); a = pint(pp[6])
                (k >= 1 && v >= 1 && h >= 1 && i >= 1 && a >= 1) || continue
                push!(yraw, (j, k, v, h, i, a))
                nK = max(nK, k); nV = max(nV, v); nH = max(nH, h); nI = max(nI, i)
            end
        end
        pidx = Dict{Tuple{Int,Int},Int}()
        for r in yraw; pidx[(r[3], r[6])] = 0; end
        prs = sort(collect(keys(pidx)))
        nS = length(prs)
        for s in 1:nS; pidx[prs[s]] = s; end
        slots_of = [Int[] for _ in 1:nV]
        for s in 1:nS; push!(slots_of[prs[s][1]], s); end
        slotcfg = Int[prs[s][1] for s in 1:nS]
        xpos = zeros(Int, nK, nV, nH)
        for r in xraw; xpos[r[2], r[3], r[4]] = r[1]; end
        ypos = zeros(Int, nK, max(nH, 1), max(nI, 1), max(nS, 1))
        yj = Int[]; yk = Int[]; yh = Int[]; yi = Int[]; ys = Int[]
        for r in yraw
            s = pidx[(r[3], r[6])]
            ypos[r[2], r[4], r[5], s] = r[1]
            push!(yj, r[1]); push!(yk, r[2]); push!(yh, r[4]); push!(yi, r[5]); push!(ys, s)
        end
        idxmap = Dict{Int64,Int}()
        vrefs = Vector{Any}(nothing, nv)
        for vr in all_variables(mdl)
            j = get(pos, name(vr), 0)
            if j > 0
                idxmap[index(vr).value] = j
                vrefs[j] = vr
            end
        end
        sgn = occursin("min", lowercase(string(lrm.original.objective_sense))) ? -1.0 : 1.0
        prof = zeros(nv)
        ofn = objective_function(mdl)
        if ofn isa VariableRef
            j = get(idxmap, index(ofn).value, 0)
            j > 0 && (prof[j] += sgn)
        elseif ofn isa AffExpr
            for (vr, a) in ofn.terms
                j = get(idxmap, index(vr).value, 0)
                j > 0 && (prof[j] += sgn * Float64(a))
            end
        end
        forb = falses(nv)
        for j in 1:nv
            vr = vrefs[j]
            vr === nothing && continue
            if has_upper_bound(vr) && upper_bound(vr) < 0.5
                forb[j] = true
            end
        end
        rI = Vector{Vector{Int}}(); rA = Vector{Vector{Float64}}(); rS = Int[]; rB = Float64[]
        for (F, SS) in list_of_constraint_types(mdl)
            for cref in all_constraints(mdl, F, SS)
                co = constraint_object(cref)
                fn = co.func; cset = co.set
                lo = -Inf; up = Inf
                if hasproperty(cset, :value)
                    lo = Float64(cset.value); up = lo
                else
                    hasproperty(cset, :lower) && (lo = Float64(cset.lower))
                    hasproperty(cset, :upper) && (up = Float64(cset.upper))
                end
                (lo == -Inf && up == Inf) && continue
                if fn isa VariableRef
                    j = get(idxmap, index(fn).value, 0)
                    (j > 0 && up < 0.5) && (forb[j] = true)
                    continue
                end
                fn isa AffExpr || continue
                ids = Int[]; cs = Float64[]
                for (vr, a) in fn.terms
                    a == 0 && continue
                    j = get(idxmap, index(vr).value, 0)
                    j == 0 && continue
                    push!(ids, j); push!(cs, Float64(a))
                end
                c0 = Float64(fn.constant)
                if lo == up
                    push!(rI, ids); push!(rA, cs); push!(rS, 0); push!(rB, lo - c0)
                else
                    if lo > -Inf
                        push!(rI, ids); push!(rA, cs); push!(rS, 1); push!(rB, lo - c0)
                    end
                    if up < Inf
                        push!(rI, ids); push!(rA, cs); push!(rS, -1); push!(rB, up - c0)
                    end
                end
            end
        end
        xflag = falses(nv); yflag = falses(nv)
        for r in xraw; xflag[r[1]] = true; end
        for r in yraw; yflag[r[1]] = true; end
        cI = Vector{Vector{Int}}(); cA = Vector{Vector{Float64}}(); cS = Int[]; cB = Float64[]; csc = Float64[]
        colrows = [Tuple{Int,Float64}[] for _ in 1:nv]
        xonly = Bool[]
        for r in eachindex(rI)
            ids = rI[r]; cs = rA[r]; n = length(ids)
            n == 0 && continue
            if n == 1
                a = cs[1]; b = rB[r]; j = ids[1]
                if rS[r] == 0
                    abs(b / a) < 0.5 && (forb[j] = true)
                elseif rS[r] == -1
                    (a > 0 && b / a < 0.5) && (forb[j] = true)
                else
                    (a < 0 && b / a < 0.5) && (forb[j] = true)
                end
                continue
            end
            isc1 = rS[r] == 0 && abs(rB[r] - 1.0) < 1e-9
            if isc1
                for t in 1:n
                    if !(xflag[ids[t]] && abs(cs[t] - 1.0) < 1e-12)
                        isc1 = false
                        break
                    end
                end
            end
            isc1 && continue
            isc2 = rS[r] == -1 && abs(rB[r]) < 1e-9
            if isc2
                nx = 0
                for t in 1:n
                    if xflag[ids[t]] && abs(cs[t] + 1.0) < 1e-12
                        nx += 1
                    elseif !(yflag[ids[t]] && abs(cs[t] - 1.0) < 1e-12)
                        isc2 = false
                        break
                    end
                end
                isc2 = isc2 && nx == 1
            end
            isc2 && continue
            sg = rS[r] == -1 ? -1.0 : 1.0
            q = length(cI) + 1
            push!(cI, copy(ids)); push!(cA, sg .* cs); push!(cS, rS[r] == 0 ? 0 : 1); push!(cB, sg * rB[r])
            mx = 0.0; hx = false; hy = false
            for t in 1:n
                j = ids[t]; a = sg * cs[t]
                push!(colrows[j], (q, a))
                mx = max(mx, abs(a))
                xflag[j] && (hx = true)
                xflag[j] || (hy = true)
            end
            push!(csc, mx > 0 ? mx : 1.0)
            push!(xonly, hx && !hy)
        end
        opts = [Tuple{Int,Int}[] for _ in 1:nK]
        for k in 1:nK, v in 1:nV, h in 1:nH
            j = xpos[k, v, h]
            (j > 0 && !forb[j]) && push!(opts[k], (v, h))
        end
        xr = findall(xonly)
        return (nv = nv, vnames = vnames, K = nK, V = nV, H = nH, I = nI, S = nS, slots_of = slots_of, slotcfg = slotcfg,
                xpos = xpos, ypos = ypos, prof = prof, forb = forb, rI = rI, rA = rA, rS = rS, rB = rB,
                R = length(cI), cI = cI, cA = cA, cS = cS, cB = cB, csc = csc, colrows = colrows, xr = xr, opts = opts,
                yj = yj, yk = yk, yh = yh, yi = yi, ys = ys)
    end
    vio(D, r, a) = D.cS[r] == 0 ? abs(a - D.cB[r]) : max(0.0, D.cB[r] - a)
    function isfeas(D, act)
        for r in 1:D.R
            vio(D, r, act[r]) > FT && return false
        end
        return true
    end
    st_new(D) = (fv = ones(Int, D.K), fh = ones(Int, D.K), sec = zeros(Int, D.K, max(D.S, 1)), act = zeros(D.R), pr = [0.0])
    function st_recompute!(D, st)
        fill!(st.act, 0.0)
        p = 0.0
        for k in 1:D.K
            v = st.fv[k]; h = st.fh[k]
            (v < 1 || h < 1) && continue
            j = D.xpos[k, v, h]
            if j > 0
                p += D.prof[j]
                for (r, a) in D.colrows[j]; st.act[r] += a; end
            end
            for s in D.slots_of[v]
                i = st.sec[k, s]
                if i > 0
                    jy = D.ypos[k, h, i, s]
                    if jy > 0
                        p += D.prof[jy]
                        for (r, a) in D.colrows[jy]; st.act[r] += a; end
                    end
                end
            end
        end
        st.pr[1] = p
        return nothing
    end
    function alw(D, k, h, i, s)
        j = D.ypos[k, h, i, s]
        return j > 0 && !D.forb[j]
    end
    function to_vals(D, st)
        vals = zeros(D.nv)
        for k in 1:D.K
            j = D.xpos[k, st.fv[k], st.fh[k]]
            j > 0 && (vals[j] = 1.0)
            for s in D.slots_of[st.fv[k]]
                i = st.sec[k, s]
                if i > 0
                    jy = D.ypos[k, st.fh[k], i, s]
                    jy > 0 && (vals[jy] = 1.0)
                end
            end
        end
        return vals
    end
    function verify_all(D, vals)
        for r in eachindex(D.rI)
            a = 0.0
            ids = D.rI[r]; cs = D.rA[r]
            for t in eachindex(ids); a += cs[t] * vals[ids[t]]; end
            sn = D.rS[r]; b = D.rB[r]
            if sn == 0
                abs(a - b) > 1e-6 && return false
            elseif sn == 1
                a < b - 1e-6 && return false
            else
                a > b + 1e-6 && return false
            end
        end
        for j in 1:D.nv
            (D.forb[j] && vals[j] > 0.5) && return false
        end
        return true
    end
    function repair_x!(D, st, pvf, dl)
        isempty(D.xr) && return true
        ax = zeros(D.R); tmp = zeros(D.R)
        for k in 1:D.K
            for (r, a) in D.colrows[D.xpos[k, st.fv[k], st.fh[k]]]; ax[r] += a; end
        end
        function xv(z)
            t = 0.0
            for r in D.xr; t += vio(D, r, z[r]) / D.csc[r]; end
            return t
        end
        function xfe(z)
            for r in D.xr
                vio(D, r, z[r]) > FT && return false
            end
            return true
        end
        for it in 1:(6 * D.K + 10)
            xfe(ax) && return true
            time() > dl && return false
            cur = xv(ax)
            best = Inf; bk = 0; bv = 0; bh = 0
            for k in 1:D.K
                jo = D.xpos[k, st.fv[k], st.fh[k]]
                pc = pvf[k, st.fv[k], st.fh[k]]
                for (v, h) in D.opts[k]
                    (v == st.fv[k] && h == st.fh[k]) && continue
                    jn = D.xpos[k, v, h]
                    copyto!(tmp, ax)
                    for (r, a) in D.colrows[jo]; tmp[r] -= a; end
                    for (r, a) in D.colrows[jn]; tmp[r] += a; end
                    red = cur - xv(tmp)
                    red > 1e-12 || continue
                    sc = (pc - pvf[k, v, h]) / red
                    if sc < best
                        best = sc; bk = k; bv = v; bh = h
                    end
                end
            end
            if bk > 0
                jo = D.xpos[bk, st.fv[bk], st.fh[bk]]; jn = D.xpos[bk, bv, bh]
                for (r, a) in D.colrows[jo]; ax[r] -= a; end
                for (r, a) in D.colrows[jn]; ax[r] += a; end
                st.fv[bk] = bv; st.fh[bk] = bh
                continue
            end
            pb = Inf; q1 = 0; q2 = 0; v1b = 0; h1b = 0; v2b = 0; h2b = 0
            for k1 in 1:(D.K - 1)
                time() > dl && return false
                jo1 = D.xpos[k1, st.fv[k1], st.fh[k1]]
                pc1 = pvf[k1, st.fv[k1], st.fh[k1]]
                for (v1, h1) in D.opts[k1]
                    (v1 == st.fv[k1] && h1 == st.fh[k1]) && continue
                    jn1 = D.xpos[k1, v1, h1]
                    for k2 in (k1 + 1):D.K
                        jo2 = D.xpos[k2, st.fv[k2], st.fh[k2]]
                        pc2 = pvf[k2, st.fv[k2], st.fh[k2]]
                        for (v2, h2) in D.opts[k2]
                            (v2 == st.fv[k2] && h2 == st.fh[k2]) && continue
                            jn2 = D.xpos[k2, v2, h2]
                            copyto!(tmp, ax)
                            for (r, a) in D.colrows[jo1]; tmp[r] -= a; end
                            for (r, a) in D.colrows[jn1]; tmp[r] += a; end
                            for (r, a) in D.colrows[jo2]; tmp[r] -= a; end
                            for (r, a) in D.colrows[jn2]; tmp[r] += a; end
                            red = cur - xv(tmp)
                            red > 1e-12 || continue
                            sc = (pc1 - pvf[k1, v1, h1] + pc2 - pvf[k2, v2, h2]) / red
                            if sc < pb
                                pb = sc; q1 = k1; q2 = k2; v1b = v1; h1b = h1; v2b = v2; h2b = h2
                            end
                        end
                    end
                end
            end
            q1 == 0 && return false
            for (kq, vq, hq) in ((q1, v1b, h1b), (q2, v2b, h2b))
                jo = D.xpos[kq, st.fv[kq], st.fh[kq]]; jn = D.xpos[kq, vq, hq]
                for (r, a) in D.colrows[jo]; ax[r] -= a; end
                for (r, a) in D.colrows[jn]; ax[r] += a; end
                st.fv[kq] = vq; st.fh[kq] = hq
            end
        end
        return xfe(ax)
    end
    function rec_main()
        D = dh_build(lr)
        if D.K == 0 || any(isempty, D.opts)
            vz = Dict{String,Float64}()
            for j in 1:D.nv; vz[String(D.vnames[j])] = 0.0; end
            return Dict{String,Any}("method" => "agent_generated", "variables" => vz, "diagnostics" => Dict{String,Any}("note" => "structure"))
        end
        dl = T0 + max(0.5, 0.25 * BUD)
        pot = fill(-Inf, D.K, D.V, D.H)
        for k in 1:D.K
            for (v, h) in D.opts[k]
                val = D.prof[D.xpos[k, v, h]]
                for s in D.slots_of[v]
                    b = 0.0
                    for i in 1:D.I
                        if alw(D, k, h, i, s)
                            pj = D.prof[D.ypos[k, h, i, s]]
                            pj > b && (b = pj)
                        end
                    end
                    val += b
                end
                pot[k, v, h] = val
            end
        end
        starts = Vector{Vector{Tuple{Int,Int}}}()
        s1 = Tuple{Int,Int}[]
        for k in 1:D.K
            bo = D.opts[k][1]; bv = -Inf
            for o in D.opts[k]
                if pot[k, o[1], o[2]] > bv
                    bv = pot[k, o[1], o[2]]; bo = o
                end
            end
            push!(s1, bo)
        end
        push!(starts, s1)
        for hh in 1:D.H
            sv = Tuple{Int,Int}[]
            for k in 1:D.K
                bo = s1[k]; bv = -Inf
                for o in D.opts[k]
                    o[2] == hh || continue
                    if pot[k, o[1], o[2]] > bv
                        bv = pot[k, o[1], o[2]]; bo = o
                    end
                end
                push!(sv, bo)
            end
            push!(starts, sv)
        end
        sc = Tuple{Int,Int}[]
        for k in 1:D.K
            hh = ((k - 1) % max(D.H, 1)) + 1
            bo = s1[k]; bv = -Inf
            for o in D.opts[k]
                o[2] == hh || continue
                if pot[k, o[1], o[2]] > bv
                    bv = pot[k, o[1], o[2]]; bo = o
                end
            end
            push!(sc, bo)
        end
        push!(starts, sc)
        push!(starts, [D.opts[k][1] for k in 1:D.K])
        st = st_new(D); okx = false
        for sv in starts
            for k in 1:D.K; st.fv[k] = sv[k][1]; st.fh[k] = sv[k][2]; end
            if repair_x!(D, st, pot, dl)
                okx = true
                break
            end
        end
        fill!(st.sec, 0)
        st_recompute!(D, st)
        vals = to_vals(D, st)
        fe = verify_all(D, vals)
        vd = Dict{String,Float64}()
        for j in 1:D.nv; vd[String(D.vnames[j])] = vals[j]; end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vd, "diagnostics" => Dict{String,Any}("xfeasible" => okx, "verified" => fe))
    end
    return rec_main()
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    T0 = time()
    BUD = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    FT = 1e-7
    function dh_build(lrm)
        mdl = lrm.original.model
        vnames = lrm.original.variable_names
        nv = length(vnames)
        pos = Dict{String,Int}()
        for j in 1:nv
            pos[String(vnames[j])] = j
        end
        pint(z) = (w = tryparse(Int, z); w === nothing ? -1 : w)
        xraw = NTuple{4,Int}[]
        yraw = NTuple{6,Int}[]
        nK = 0; nV = 0; nH = 0; nI = 0
        for j in 1:nv
            pp = split(String(vnames[j]), '_')
            if length(pp) == 4 && pp[1] == "x"
                k = pint(pp[2]); v = pint(pp[3]); h = pint(pp[4])
                (k >= 1 && v >= 1 && h >= 1) || continue
                push!(xraw, (j, k, v, h))
                nK = max(nK, k); nV = max(nV, v); nH = max(nH, h)
            elseif length(pp) == 6 && pp[1] == "y"
                k = pint(pp[2]); v = pint(pp[3]); h = pint(pp[4]); i = pint(pp[5]); a = pint(pp[6])
                (k >= 1 && v >= 1 && h >= 1 && i >= 1 && a >= 1) || continue
                push!(yraw, (j, k, v, h, i, a))
                nK = max(nK, k); nV = max(nV, v); nH = max(nH, h); nI = max(nI, i)
            end
        end
        pidx = Dict{Tuple{Int,Int},Int}()
        for r in yraw; pidx[(r[3], r[6])] = 0; end
        prs = sort(collect(keys(pidx)))
        nS = length(prs)
        for s in 1:nS; pidx[prs[s]] = s; end
        slots_of = [Int[] for _ in 1:nV]
        for s in 1:nS; push!(slots_of[prs[s][1]], s); end
        slotcfg = Int[prs[s][1] for s in 1:nS]
        xpos = zeros(Int, nK, nV, nH)
        for r in xraw; xpos[r[2], r[3], r[4]] = r[1]; end
        ypos = zeros(Int, nK, max(nH, 1), max(nI, 1), max(nS, 1))
        yj = Int[]; yk = Int[]; yh = Int[]; yi = Int[]; ys = Int[]
        for r in yraw
            s = pidx[(r[3], r[6])]
            ypos[r[2], r[4], r[5], s] = r[1]
            push!(yj, r[1]); push!(yk, r[2]); push!(yh, r[4]); push!(yi, r[5]); push!(ys, s)
        end
        idxmap = Dict{Int64,Int}()
        vrefs = Vector{Any}(nothing, nv)
        for vr in all_variables(mdl)
            j = get(pos, name(vr), 0)
            if j > 0
                idxmap[index(vr).value] = j
                vrefs[j] = vr
            end
        end
        sgn = occursin("min", lowercase(string(lrm.original.objective_sense))) ? -1.0 : 1.0
        prof = zeros(nv)
        ofn = objective_function(mdl)
        if ofn isa VariableRef
            j = get(idxmap, index(ofn).value, 0)
            j > 0 && (prof[j] += sgn)
        elseif ofn isa AffExpr
            for (vr, a) in ofn.terms
                j = get(idxmap, index(vr).value, 0)
                j > 0 && (prof[j] += sgn * Float64(a))
            end
        end
        forb = falses(nv)
        for j in 1:nv
            vr = vrefs[j]
            vr === nothing && continue
            if has_upper_bound(vr) && upper_bound(vr) < 0.5
                forb[j] = true
            end
        end
        rI = Vector{Vector{Int}}(); rA = Vector{Vector{Float64}}(); rS = Int[]; rB = Float64[]
        for (F, SS) in list_of_constraint_types(mdl)
            for cref in all_constraints(mdl, F, SS)
                co = constraint_object(cref)
                fn = co.func; cset = co.set
                lo = -Inf; up = Inf
                if hasproperty(cset, :value)
                    lo = Float64(cset.value); up = lo
                else
                    hasproperty(cset, :lower) && (lo = Float64(cset.lower))
                    hasproperty(cset, :upper) && (up = Float64(cset.upper))
                end
                (lo == -Inf && up == Inf) && continue
                if fn isa VariableRef
                    j = get(idxmap, index(fn).value, 0)
                    (j > 0 && up < 0.5) && (forb[j] = true)
                    continue
                end
                fn isa AffExpr || continue
                ids = Int[]; cs = Float64[]
                for (vr, a) in fn.terms
                    a == 0 && continue
                    j = get(idxmap, index(vr).value, 0)
                    j == 0 && continue
                    push!(ids, j); push!(cs, Float64(a))
                end
                c0 = Float64(fn.constant)
                if lo == up
                    push!(rI, ids); push!(rA, cs); push!(rS, 0); push!(rB, lo - c0)
                else
                    if lo > -Inf
                        push!(rI, ids); push!(rA, cs); push!(rS, 1); push!(rB, lo - c0)
                    end
                    if up < Inf
                        push!(rI, ids); push!(rA, cs); push!(rS, -1); push!(rB, up - c0)
                    end
                end
            end
        end
        xflag = falses(nv); yflag = falses(nv)
        for r in xraw; xflag[r[1]] = true; end
        for r in yraw; yflag[r[1]] = true; end
        cI = Vector{Vector{Int}}(); cA = Vector{Vector{Float64}}(); cS = Int[]; cB = Float64[]; csc = Float64[]
        colrows = [Tuple{Int,Float64}[] for _ in 1:nv]
        xonly = Bool[]
        for r in eachindex(rI)
            ids = rI[r]; cs = rA[r]; n = length(ids)
            n == 0 && continue
            if n == 1
                a = cs[1]; b = rB[r]; j = ids[1]
                if rS[r] == 0
                    abs(b / a) < 0.5 && (forb[j] = true)
                elseif rS[r] == -1
                    (a > 0 && b / a < 0.5) && (forb[j] = true)
                else
                    (a < 0 && b / a < 0.5) && (forb[j] = true)
                end
                continue
            end
            isc1 = rS[r] == 0 && abs(rB[r] - 1.0) < 1e-9
            if isc1
                for t in 1:n
                    if !(xflag[ids[t]] && abs(cs[t] - 1.0) < 1e-12)
                        isc1 = false
                        break
                    end
                end
            end
            isc1 && continue
            isc2 = rS[r] == -1 && abs(rB[r]) < 1e-9
            if isc2
                nx = 0
                for t in 1:n
                    if xflag[ids[t]] && abs(cs[t] + 1.0) < 1e-12
                        nx += 1
                    elseif !(yflag[ids[t]] && abs(cs[t] - 1.0) < 1e-12)
                        isc2 = false
                        break
                    end
                end
                isc2 = isc2 && nx == 1
            end
            isc2 && continue
            sg = rS[r] == -1 ? -1.0 : 1.0
            q = length(cI) + 1
            push!(cI, copy(ids)); push!(cA, sg .* cs); push!(cS, rS[r] == 0 ? 0 : 1); push!(cB, sg * rB[r])
            mx = 0.0; hx = false; hy = false
            for t in 1:n
                j = ids[t]; a = sg * cs[t]
                push!(colrows[j], (q, a))
                mx = max(mx, abs(a))
                xflag[j] && (hx = true)
                xflag[j] || (hy = true)
            end
            push!(csc, mx > 0 ? mx : 1.0)
            push!(xonly, hx && !hy)
        end
        opts = [Tuple{Int,Int}[] for _ in 1:nK]
        for k in 1:nK, v in 1:nV, h in 1:nH
            j = xpos[k, v, h]
            (j > 0 && !forb[j]) && push!(opts[k], (v, h))
        end
        xr = findall(xonly)
        return (nv = nv, vnames = vnames, K = nK, V = nV, H = nH, I = nI, S = nS, slots_of = slots_of, slotcfg = slotcfg,
                xpos = xpos, ypos = ypos, prof = prof, forb = forb, rI = rI, rA = rA, rS = rS, rB = rB,
                R = length(cI), cI = cI, cA = cA, cS = cS, cB = cB, csc = csc, colrows = colrows, xr = xr, opts = opts,
                yj = yj, yk = yk, yh = yh, yi = yi, ys = ys)
    end
    vio(D, r, a) = D.cS[r] == 0 ? abs(a - D.cB[r]) : max(0.0, D.cB[r] - a)
    function isfeas(D, act)
        for r in 1:D.R
            vio(D, r, act[r]) > FT && return false
        end
        return true
    end
    st_new(D) = (fv = ones(Int, D.K), fh = ones(Int, D.K), sec = zeros(Int, D.K, max(D.S, 1)), act = zeros(D.R), pr = [0.0])
    st_copy(st) = (fv = copy(st.fv), fh = copy(st.fh), sec = copy(st.sec), act = copy(st.act), pr = [st.pr[1]])
    function st_assign!(d, s)
        copyto!(d.fv, s.fv); copyto!(d.fh, s.fh); copyto!(d.sec, s.sec); copyto!(d.act, s.act); d.pr[1] = s.pr[1]
        return nothing
    end
    function st_recompute!(D, st)
        fill!(st.act, 0.0)
        p = 0.0
        for k in 1:D.K
            v = st.fv[k]; h = st.fh[k]
            (v < 1 || h < 1) && continue
            j = D.xpos[k, v, h]
            if j > 0
                p += D.prof[j]
                for (r, a) in D.colrows[j]; st.act[r] += a; end
            end
            for s in D.slots_of[v]
                i = st.sec[k, s]
                if i > 0
                    jy = D.ypos[k, h, i, s]
                    if jy > 0
                        p += D.prof[jy]
                        for (r, a) in D.colrows[jy]; st.act[r] += a; end
                    end
                end
            end
        end
        st.pr[1] = p
        return nothing
    end
    function alw(D, k, h, i, s)
        j = D.ypos[k, h, i, s]
        return j > 0 && !D.forb[j]
    end
    function to_vals(D, st)
        vals = zeros(D.nv)
        for k in 1:D.K
            j = D.xpos[k, st.fv[k], st.fh[k]]
            j > 0 && (vals[j] = 1.0)
            for s in D.slots_of[st.fv[k]]
                i = st.sec[k, s]
                if i > 0
                    jy = D.ypos[k, st.fh[k], i, s]
                    jy > 0 && (vals[jy] = 1.0)
                end
            end
        end
        return vals
    end
    function verify_all(D, vals)
        for r in eachindex(D.rI)
            a = 0.0
            ids = D.rI[r]; cs = D.rA[r]
            for t in eachindex(ids); a += cs[t] * vals[ids[t]]; end
            sn = D.rS[r]; b = D.rB[r]
            if sn == 0
                abs(a - b) > 1e-6 && return false
            elseif sn == 1
                a < b - 1e-6 && return false
            else
                a > b + 1e-6 && return false
            end
        end
        for j in 1:D.nv
            (D.forb[j] && vals[j] > 0.5) && return false
        end
        return true
    end
    function lp_max(c::Vector{Float64}, M::Matrix{Float64}, b::Vector{Float64})
        m, n = size(M)
        W = n + m + 1
        Tb = zeros(m + 1, W)
        for j in 1:n, i in 1:m; Tb[i, j] = M[i, j]; end
        for i in 1:m; Tb[i, n + i] = 1.0; Tb[i, W] = max(0.0, b[i]); end
        for j in 1:n; Tb[m + 1, j] = -c[j]; end
        basis = collect((n + 1):(n + m))
        fcol = zeros(m + 1)
        bland = false; degen = 0
        maxit = 30 * (m + n) + 200
        for it in 1:maxit
            e = 0
            if bland
                for j in 1:(n + m)
                    if Tb[m + 1, j] < -1e-9
                        e = j
                        break
                    end
                end
            else
                mn = -1e-9
                for j in 1:(n + m)
                    if Tb[m + 1, j] < mn
                        mn = Tb[m + 1, j]; e = j
                    end
                end
            end
            e == 0 && break
            lv = 0; br = Inf
            for i in 1:m
                a = Tb[i, e]
                if a > 1e-9
                    r = Tb[i, W] / a
                    if r < br - 1e-12 || (r <= br + 1e-12 && lv > 0 && basis[i] < basis[lv])
                        br = r; lv = i
                    end
                end
            end
            lv == 0 && break
            if br < 1e-12
                degen += 1
                degen > 40 && (bland = true)
            else
                degen = 0
            end
            pv = Tb[lv, e]
            for j in 1:W; Tb[lv, j] /= pv; end
            for i in 1:(m + 1); fcol[i] = Tb[i, e]; end
            fcol[lv] = 0.0
            for j in 1:W
                pj = Tb[lv, j]
                pj == 0.0 && continue
                for i in 1:(m + 1)
                    Tb[i, j] -= fcol[i] * pj
                end
            end
            for i in 1:m
                Tb[i, W] < 0.0 && (Tb[i, W] = 0.0)
            end
            basis[lv] = e
        end
        z = zeros(n)
        for i in 1:m
            basis[i] <= n && (z[basis[i]] = max(0.0, Tb[i, W]))
        end
        obj = 0.0
        for j in 1:n; obj += c[j] * z[j]; end
        return (obj, z)
    end
    function typesearch(D, st0, psc, tA, tB, info)
        R = D.R; H = D.H; I = D.I; K = D.K
        (K == 0 || I == 0 || H == 0 || D.S == 0) && return nothing
        hasy = falses(R)
        for t in eachindex(D.yj)
            for (r, a) in D.colrows[D.yj[t]]
                hasy[r] = true
            end
        end
        yrl = findall(hasy); NY = length(yrl)
        for r in yrl
            D.cS[r] == 1 || return nothing
        end
        rpos = zeros(Int, R)
        for q in 1:NY; rpos[yrl[q]] = q; end
        grp = zeros(Int, K, D.S)
        sigd = Dict{Vector{Float64},Int}()
        gP = Matrix{Float64}[]; gO = BitMatrix[]; gA = Array{Float64,3}[]
        for k in 1:K, s in 1:D.S
            pm = zeros(H, I); okm = falses(H, I); am = zeros(H, I, NY); sig = Float64[]
            for h in 1:H, i in 1:I
                if alw(D, k, h, i, s)
                    j = D.ypos[k, h, i, s]
                    pm[h, i] = D.prof[j]; okm[h, i] = true
                    for (r, a) in D.colrows[j]
                        q = rpos[r]
                        q > 0 && (am[h, i, q] += a)
                    end
                    push!(sig, 1.0); push!(sig, D.prof[j])
                    for q in 1:NY; push!(sig, am[h, i, q]); end
                else
                    push!(sig, 0.0)
                end
            end
            g = get(sigd, sig, 0)
            if g == 0
                push!(gP, pm); push!(gO, okm); push!(gA, am)
                g = length(gP); sigd[sig] = g
            end
            grp[k, s] = g
        end
        G = length(gP); NT = G * H
        tau(g, h) = (g - 1) * H + h
        PT = zeros(NT, I); OT = falses(NT, I); AT = zeros(NT, I, NY)
        for g in 1:G, h in 1:H
            t = tau(g, h)
            for i in 1:I
                PT[t, i] = gP[g][h, i]; OT[t, i] = gO[g][h, i]
                for q in 1:NY; AT[t, i, q] = gA[g][h, i, q]; end
            end
        end
        BY = Float64[D.cB[r] for r in yrl]
        scq = Float64[D.csc[r] for r in yrl]
        ncnt = zeros(Int, NT); xa = zeros(R)
        nonyr = findall(.!hasy)
        function setx!(ov)
            fill!(xa, 0.0); fill!(ncnt, 0); xp = 0.0
            for k in 1:K
                v, h = D.opts[k][ov[k]]
                j = D.xpos[k, v, h]
                xp += D.prof[j]
                for (r, a) in D.colrows[j]; xa[r] += a; end
                for s in D.slots_of[v]; ncnt[tau(grp[k, s], h)] += 1; end
            end
            for r in nonyr
                vio(D, r, xa[r]) > FT && return (false, xp)
            end
            for q in 1:NY
                xa[yrl[q]] - BY[q] < -1e-7 && return (false, xp)
            end
            return (true, xp)
        end
        function lpval(ov)
            okx, xp = setx!(ov)
            okx || return (-Inf, Int[], Int[], Float64[], xp)
            vt = Int[]; vi = Int[]; atl = Int[]
            for t in 1:NT
                ncnt[t] > 0 || continue
                push!(atl, t)
                for i in 1:I
                    if OT[t, i]
                        push!(vt, t); push!(vi, i)
                    end
                end
            end
            n = length(vt)
            n == 0 && return (xp, vt, vi, Float64[], xp)
            m = NY + length(atl)
            M = zeros(m, n); bb = zeros(m); cc = zeros(n)
            trow = zeros(Int, NT)
            for u in eachindex(atl)
                trow[atl[u]] = NY + u; bb[NY + u] = Float64(ncnt[atl[u]])
            end
            for q in 1:NY; bb[q] = max(0.0, xa[yrl[q]] - BY[q]); end
            for u in 1:n
                t = vt[u]; i = vi[u]
                cc[u] = PT[t, i]
                for q in 1:NY; M[q, u] = -AT[t, i, q]; end
                M[trow[t], u] = 1.0
            end
            obj, z = lp_max(cc, M, bb)
            return (obj + xp, vt, vi, z, xp)
        end
        function intsolve(ov, dl)
            val, vt, vi, z, xp = lpval(ov)
            val == -Inf && return (-Inf, zeros(Int, NT, I))
            Z = zeros(Int, NT, I)
            for u in eachindex(vt)
                Z[vt[u], vi[u]] = max(0, floor(Int, z[u] + 1e-6))
            end
            fr = copy(ncnt)
            for t in 1:NT
                for i in 1:I; fr[t] -= Z[t, i]; end
                ii = 1
                while fr[t] < 0 && ii <= I
                    if Z[t, ii] > 0
                        Z[t, ii] -= 1; fr[t] += 1
                    else
                        ii += 1
                    end
                end
            end
            ya = zeros(NY)
            for q in 1:NY; ya[q] = xa[yrl[q]]; end
            for t in 1:NT, i in 1:I
                Z[t, i] > 0 || continue
                for q in 1:NY; ya[q] += Z[t, i] * AT[t, i, q]; end
            end
            dlt(t, a, b, q) = (b > 0 ? AT[t, b, q] : 0.0) - (a > 0 ? AT[t, a, q] : 0.0)
            function vyd(t, a, b)
                s = 0.0
                for q in 1:NY
                    s += max(0.0, BY[q] - ya[q] - dlt(t, a, b, q)) / scq[q]
                end
                return s
            end
            function feasy()
                for q in 1:NY
                    ya[q] < BY[q] - FT && return false
                end
                return true
            end
            avail(t, a) = a == 0 ? fr[t] : Z[t, a]
            pv(t, i) = i == 0 ? 0.0 : PT[t, i]
            function apply!(t, a, b)
                if a == 0
                    fr[t] -= 1
                else
                    Z[t, a] -= 1
                end
                if b == 0
                    fr[t] += 1
                else
                    Z[t, b] += 1
                end
                for q in 1:NY; ya[q] += dlt(t, a, b, q); end
                return nothing
            end
            actl = findall(x -> x > 0, ncnt)
            nrep = 0
            while !feasy()
                cvv = vyd(1, 0, 0)
                nrep += 1
                bk = Inf; bt = 0; ba = 0; bb = 0
                if nrep <= 5000
                    for t in actl, a in 0:I, b in 0:I
                        a == b && continue
                        avail(t, a) >= 1 || continue
                        (b > 0 && !OT[t, b]) && continue
                        red = cvv - vyd(t, a, b)
                        red > 1e-12 || continue
                        sc = (pv(t, a) - pv(t, b)) / red
                        if sc < bk
                            bk = sc; bt = t; ba = a; bb = b
                        end
                    end
                end
                if bt == 0
                    fill!(Z, 0); copyto!(fr, ncnt)
                    for q in 1:NY; ya[q] = xa[yrl[q]]; end
                    break
                end
                apply!(bt, ba, bb)
            end
            mt = Int[]; ma = Int[]; mb = Int[]; mp = Float64[]
            while time() < dl
                bg = 1e-9; bt = 0; ba = 0; bb = 0
                for t in actl, a in 0:I, b in 0:I
                    a == b && continue
                    avail(t, a) >= 1 || continue
                    (b > 0 && !OT[t, b]) && continue
                    dp = pv(t, b) - pv(t, a)
                    dp > bg || continue
                    okm = true
                    for q in 1:NY
                        if ya[q] + dlt(t, a, b, q) < BY[q] - FT
                            okm = false
                            break
                        end
                    end
                    if okm
                        bg = dp; bt = t; ba = a; bb = b
                    end
                end
                if bt > 0
                    apply!(bt, ba, bb)
                    continue
                end
                empty!(mt); empty!(ma); empty!(mb); empty!(mp)
                for t in actl, a in 0:I, b in 0:I
                    a == b && continue
                    avail(t, a) >= 1 || continue
                    (b > 0 && !OT[t, b]) && continue
                    push!(mt, t); push!(ma, a); push!(mb, b); push!(mp, pv(t, b) - pv(t, a))
                end
                MM = length(mt)
                iu = 0; iw = 0
                for u in 1:MM
                    ((u & 63) == 0 && time() > dl) && break
                    tu = mt[u]; au = ma[u]; du = mb[u]
                    for w in (u + 1):MM
                        gp = mp[u] + mp[w]
                        gp > bg || continue
                        tw = mt[w]; aw = ma[w]; dw = mb[w]
                        if tu == tw
                            (au == dw && du == aw) && continue
                            (au == aw && avail(tu, au) < 2) && continue
                        end
                        okm = true
                        for q in 1:NY
                            if ya[q] + dlt(tu, au, du, q) + dlt(tw, aw, dw, q) < BY[q] - FT
                                okm = false
                                break
                            end
                        end
                        if okm
                            bg = gp; iu = u; iw = w
                        end
                    end
                end
                iu == 0 && break
                apply!(mt[iu], ma[iu], mb[iu]); apply!(mt[iw], ma[iw], mb[iw])
            end
            feasy() || return (-Inf, Z)
            pz = xp
            for t in 1:NT, i in 1:I; pz += Z[t, i] * PT[t, i]; end
            return (pz, Z)
        end
        oidx = zeros(Int, K, D.V, H)
        for k in 1:K
            for q in eachindex(D.opts[k])
                o = D.opts[k][q]
                oidx[k, o[1], o[2]] = q
            end
        end
        ov0 = zeros(Int, K)
        for k in 1:K
            ov0[k] = oidx[k, st0.fv[k], st0.fh[k]]
            ov0[k] == 0 && return nothing
        end
        cache = Dict{Vector{Int},Float64}()
        tv = Float64[]; tk = Vector{Vector{Int}}(); L = 30
        function pushtop!(val, ov)
            val == -Inf && return nothing
            for q in eachindex(tk)
                tk[q] == ov && return nothing
            end
            if length(tv) < L
                push!(tv, val); push!(tk, copy(ov))
            else
                mi = argmin(tv)
                val > tv[mi] || return nothing
                tv[mi] = val; tk[mi] = copy(ov)
            end
            return nothing
        end
        nlp = [0]
        function lpc(ov)
            vv = get(cache, ov, NaN)
            isnan(vv) || return vv
            vv = lpval(ov)[1]
            nlp[1] += 1
            cache[copy(ov)] = vv
            pushtop!(vv, ov)
            return vv
        end
        rs = UInt64[0x2545F4914F6CDD1D]
        function nxt()
            rs[1] = rs[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return rs[1]
        end
        rnd() = Float64(nxt() >> 11) * (1.0 / 9007199254740992.0)
        rint(n) = Int((nxt() >> 33) % UInt64(n)) + 1
        cur = copy(ov0); cv = lpc(cur)
        cv == -Inf && return nothing
        bv = cv; bov = copy(cur); nb = copy(cur)
        nit = 0
        for k in 1:K; nit += length(D.slots_of[D.opts[k][cur[k]][1]]); end
        scl = max(psc, abs(cv) / max(1, nit))
        Ts = scl; Te = 0.01 * scl
        tst = time(); T = Ts; it = 0
        while true
            it += 1
            tn = time()
            tn >= tA && break
            if (it & 7) == 0
                T = Ts * (Te / Ts)^((tn - tst) / max(1e-9, tA - tst))
            end
            copyto!(nb, cur)
            u = rnd()
            k1 = rint(K)
            if u < 0.45 || K == 1
                nb[k1] = rint(length(D.opts[k1]))
            elseif u < 0.65
                h1 = D.opts[k1][cur[k1]][2]
                q = oidx[k1, rint(D.V), h1]
                q == 0 && continue
                nb[k1] = q
            elseif u < 0.85
                k2 = rint(K)
                k2 == k1 && (k2 = k1 % K + 1)
                nb[k1] = rint(length(D.opts[k1])); nb[k2] = rint(length(D.opts[k2]))
            else
                k2 = rint(K)
                k2 == k1 && (k2 = k1 % K + 1)
                o1 = D.opts[k1][cur[k1]]; o2 = D.opts[k2][cur[k2]]
                o1[2] == o2[2] && continue
                q1 = oidx[k1, o1[1], o2[2]]; q2 = oidx[k2, o2[1], o1[2]]
                (q1 == 0 || q2 == 0) && continue
                nb[k1] = q1; nb[k2] = q2
            end
            nb == cur && continue
            nvl = lpc(nb)
            nvl == -Inf && continue
            d = nvl - cv
            if d >= 0.0 || rnd() < exp(d / T)
                copyto!(cur, nb); cv = nvl
                if cv > bv + 1e-9
                    bv = cv; copyto!(bov, cur)
                end
            end
            if it % 3000 == 0
                copyto!(cur, bov); cv = bv
            end
        end
        thc = tA + 0.3 * max(0.0, tB - tA)
        improved = true
        while improved && time() < thc
            improved = false
            for k in 1:K
                for q in eachindex(D.opts[k])
                    q == bov[k] && continue
                    copyto!(nb, bov); nb[k] = q
                    nvl = lpc(nb)
                    if nvl > bv + 1e-9
                        bv = nvl; copyto!(bov, nb); improved = true
                    end
                end
                time() > thc && break
            end
        end
        isempty(tv) && return nothing
        ordr = sortperm(tv, rev = true)
        bP = -Inf; bZ = zeros(Int, NT, I); bO = copy(ov0); nint = 0
        for cix in eachindex(ordr)
            q = ordr[cix]
            (cix > 1 && time() > tB) && break
            pz, Zr = intsolve(tk[q], cix == 1 ? max(tB, time() + 0.3) : tB)
            nint += 1
            if pz > bP + 1e-9
                bP = pz; bZ = Zr; bO = copy(tk[q])
            end
        end
        info["lp_evals"] = nlp[1]; info["lp_best"] = bv; info["n_int"] = nint; info["types"] = NT
        bP == -Inf && return nothing
        info["int_best"] = bP
        ns = st_new(D)
        rem = copy(bZ)
        for k in 1:K
            v, h = D.opts[k][bO[k]]
            ns.fv[k] = v; ns.fh[k] = h
            for s in D.slots_of[v]
                t = tau(grp[k, s], h)
                for i in 1:I
                    if rem[t, i] > 0
                        rem[t, i] -= 1; ns.sec[k, s] = i
                        break
                    end
                end
            end
        end
        st_recompute!(D, ns)
        return ns
    end
    function imp_main()
        dli = T0 + max(0.0, 0.85 * BUD - 0.3)
        orig = Dict{String,Float64}()
        for (kk, vv) in feasible_solution
            orig[String(kk)] = Float64(vv)
        end
        fbk() = Dict{String,Any}("method" => "agent_generated", "variables" => orig, "diagnostics" => Dict{String,Any}("improved" => false))
        D = dh_build(lr)
        (D.K == 0 || D.S == 0 || any(isempty, D.opts)) && return fbk()
        vals0 = zeros(D.nv)
        for j in 1:D.nv; vals0[j] = get(orig, String(D.vnames[j]), 0.0); end
        st = st_new(D)
        for k in 1:D.K
            cnt = 0
            for (v, h) in D.opts[k]
                if vals0[D.xpos[k, v, h]] > 0.5
                    cnt += 1; st.fv[k] = v; st.fh[k] = h
                end
            end
            cnt == 1 || return fbk()
        end
        for t in eachindex(D.yj)
            vals0[D.yj[t]] > 0.5 || continue
            kq = D.yk[t]; sq = D.ys[t]
            (D.slotcfg[sq] == st.fv[kq] && D.yh[t] == st.fh[kq] && st.sec[kq, sq] == 0) || return fbk()
            st.sec[kq, sq] = D.yi[t]
        end
        st_recompute!(D, st)
        isfeas(D, st.act) || return fbk()
        chk = to_vals(D, st)
        for j in 1:D.nv
            abs(chk[j] - vals0[j]) > 1e-6 && return fbk()
        end
        pr0 = st.pr[1]
        R = D.R
        psum = 0.0; pcnt = 0
        for t in eachindex(D.yj)
            j = D.yj[t]
            if !D.forb[j] && D.prof[j] > 0
                psum += D.prof[j]; pcnt += 1
            end
        end
        psc = pcnt > 0 ? psum / pcnt : 1.0
        info = Dict{String,Any}()
        tA = T0 + 0.40 * BUD; tB = T0 + 0.50 * BUD
        ns = nothing
        try
            ns = typesearch(D, st, psc, tA, tB, info)
        catch
            ns = nothing
            info["ts_err"] = 1
        end
        if ns !== nothing
            if isfeas(D, ns.act) && ns.pr[1] > st.pr[1] + 1e-9
                st_assign!(st, ns)
                info["ts_used"] = 1
            end
        end
        best = st_copy(st)
        om = fill(psc, R)
        omin = 0.2 * psc; omax = 1e4 * psc
        function pen(a)
            t = 0.0
            for r in 1:R
                t += om[r] * vio(D, r, a[r]) / D.csc[r]
            end
            return t
        end
        function addv!(a, j, sg)
            j == 0 && return nothing
            for (r, c) in D.colrows[j]
                a[r] += sg * c
            end
            return nothing
        end
        pf(j) = j > 0 ? D.prof[j] : 0.0
        rs = UInt64[0x9E3779B97F4A7C15]
        function nxt()
            rs[1] = rs[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
            return rs[1]
        end
        rnd() = Float64(nxt() >> 11) * (1.0 / 9007199254740992.0)
        rint(n) = Int((nxt() >> 33) % UInt64(n)) + 1
        function polish!(ps, pdl)
            mk = Int[]; ms = Int[]; mi = Int[]; mdp = Float64[]; mdv = Vector{Vector{Float64}}()
            while time() < pdl
                empty!(mk); empty!(ms); empty!(mi); empty!(mdp); empty!(mdv)
                for kp in 1:D.K
                    hp = ps.fh[kp]
                    for sp in D.slots_of[ps.fv[kp]]
                        csec = ps.sec[kp, sp]
                        jop = csec > 0 ? D.ypos[kp, hp, csec, sp] : 0
                        for inew in 0:D.I
                            inew == csec && continue
                            (inew > 0 && !alw(D, kp, hp, inew, sp)) && continue
                            jnp = inew > 0 ? D.ypos[kp, hp, inew, sp] : 0
                            dvp = zeros(R)
                            addv!(dvp, jop, -1.0); addv!(dvp, jnp, 1.0)
                            push!(mk, kp); push!(ms, sp); push!(mi, inew)
                            push!(mdp, pf(jnp) - pf(jop))
                            push!(mdv, dvp)
                        end
                    end
                end
                MM = length(mk)
                bgp = 1e-9; bap = 0; bbp = 0
                for a in 1:MM
                    mdp[a] > bgp || continue
                    da = mdv[a]; okp = true
                    for r in 1:R
                        if vio(D, r, ps.act[r] + da[r]) > FT
                            okp = false
                            break
                        end
                    end
                    if okp
                        bgp = mdp[a]; bap = a
                    end
                end
                if bap == 0
                    for a in 1:MM
                        time() > pdl && break
                        da = mdv[a]
                        for b in (a + 1):MM
                            gp = mdp[a] + mdp[b]
                            gp > bgp || continue
                            (mk[a] == mk[b] && ms[a] == ms[b]) && continue
                            db = mdv[b]; okp = true
                            for r in 1:R
                                if vio(D, r, ps.act[r] + da[r] + db[r]) > FT
                                    okp = false
                                    break
                                end
                            end
                            if okp
                                bgp = gp; bap = a; bbp = b
                            end
                        end
                    end
                end
                bap == 0 && break
                qsp = bbp == 0 ? [bap] : [bap, bbp]
                for qq in qsp
                    ps.sec[mk[qq], ms[qq]] = mi[qq]
                    dq = mdv[qq]
                    for r in 1:R; ps.act[r] += dq[r]; end
                    ps.pr[1] += mdp[qq]
                end
            end
            st_recompute!(D, ps)
            return nothing
        end
        cur = st_copy(st)
        curpen = pen(cur.act)
        tmp = zeros(R)
        nmax = 1
        for v in 1:D.V; nmax = max(nmax, length(D.slots_of[v])); end
        nsec = zeros(Int, nmax)
        Ts = 0.3 * psc; Te = 0.002 * psc
        tsa = time()
        tot = max(0.0, dli - tsa)
        ncyc = 6
        cyclen = 0.88 * tot / ncyc
        it = 0; nacc = 0; cycd = 0
        for cyc in 1:ncyc
            time() >= dli && break
            cycd += 1
            if cyc > 1
                st_assign!(cur, best)
                fill!(om, psc)
                curpen = pen(cur.act)
            end
            cst = time(); cend = min(cst + cyclen, dli)
            T = Ts
            while true
                it += 1
                if (it & 127) == 0
                    tn = time()
                    tn >= cend && break
                    fr = (tn - cst) / max(1e-9, cend - cst)
                    T = Ts * (Te / Ts)^fr
                end
                if it % 1000 == 0
                    st_recompute!(D, cur)
                    if isfeas(D, cur.act)
                        for r in 1:R; om[r] = max(omin, om[r] * 0.95); end
                    else
                        for r in 1:R
                            vio(D, r, cur.act[r]) > FT && (om[r] = min(omax, om[r] * 1.25))
                        end
                    end
                    curpen = pen(cur.act)
                end
                u = rnd()
                accepted = false
                if u < 0.6
                    k = rint(D.K); h = cur.fh[k]; sl = D.slots_of[cur.fv[k]]
                    isempty(sl) && continue
                    s = sl[rint(length(sl))]
                    ci = cur.sec[k, s]; ni = rint(D.I + 1) - 1
                    ni == ci && continue
                    (ni > 0 && !alw(D, k, h, ni, s)) && continue
                    jo = ci > 0 ? D.ypos[k, h, ci, s] : 0
                    jn = ni > 0 ? D.ypos[k, h, ni, s] : 0
                    copyto!(tmp, cur.act)
                    addv!(tmp, jo, -1.0); addv!(tmp, jn, 1.0)
                    dp = pf(jn) - pf(jo)
                    np = pen(tmp)
                    d = dp - (np - curpen)
                    if d >= 0.0 || rnd() < exp(d / T)
                        cur.sec[k, s] = ni
                        copyto!(cur.act, tmp); cur.pr[1] += dp; curpen = np
                        accepted = true
                    end
                elseif u < 0.92
                    k1 = rint(D.K); sl1 = D.slots_of[cur.fv[k1]]
                    k2 = rint(D.K); sl2 = D.slots_of[cur.fv[k2]]
                    (isempty(sl1) || isempty(sl2)) && continue
                    s1 = sl1[rint(length(sl1))]; s2 = sl2[rint(length(sl2))]
                    i1 = cur.sec[k1, s1]; i2 = cur.sec[k2, s2]
                    i1 == i2 && continue
                    h1 = cur.fh[k1]; h2 = cur.fh[k2]
                    (i2 > 0 && !alw(D, k1, h1, i2, s1)) && continue
                    (i1 > 0 && !alw(D, k2, h2, i1, s2)) && continue
                    a1 = i1 > 0 ? D.ypos[k1, h1, i1, s1] : 0
                    b1 = i2 > 0 ? D.ypos[k1, h1, i2, s1] : 0
                    a2 = i2 > 0 ? D.ypos[k2, h2, i2, s2] : 0
                    b2 = i1 > 0 ? D.ypos[k2, h2, i1, s2] : 0
                    copyto!(tmp, cur.act)
                    addv!(tmp, a1, -1.0); addv!(tmp, b1, 1.0); addv!(tmp, a2, -1.0); addv!(tmp, b2, 1.0)
                    dp = pf(b1) + pf(b2) - pf(a1) - pf(a2)
                    np = pen(tmp)
                    d = dp - (np - curpen)
                    if d >= 0.0 || rnd() < exp(d / T)
                        cur.sec[k1, s1] = i2; cur.sec[k2, s2] = i1
                        copyto!(cur.act, tmp); cur.pr[1] += dp; curpen = np
                        accepted = true
                    end
                else
                    k = rint(D.K); op = D.opts[k]
                    o = op[rint(length(op))]
                    v = o[1]; h = o[2]
                    ov = cur.fv[k]; oh = cur.fh[k]
                    copyto!(tmp, cur.act)
                    dp = 0.0
                    jo = D.xpos[k, ov, oh]
                    dp -= pf(jo); addv!(tmp, jo, -1.0)
                    for s in D.slots_of[ov]
                        i = cur.sec[k, s]
                        if i > 0
                            j = D.ypos[k, oh, i, s]
                            dp -= pf(j); addv!(tmp, j, -1.0)
                        end
                    end
                    jn = D.xpos[k, v, h]
                    dp += pf(jn); addv!(tmp, jn, 1.0)
                    sl = D.slots_of[v]
                    pc = pen(tmp)
                    for q in eachindex(sl)
                        s = sl[q]
                        bi = 0; bm = 0.0; bpen = pc
                        for i in 1:D.I
                            alw(D, k, h, i, s) || continue
                            j = D.ypos[k, h, i, s]
                            addv!(tmp, j, 1.0); pn = pen(tmp); addv!(tmp, j, -1.0)
                            m = D.prof[j] - (pn - pc)
                            if m > bm + 1e-12
                                bm = m; bi = i; bpen = pn
                            end
                        end
                        nsec[q] = bi
                        if bi > 0
                            j = D.ypos[k, h, bi, s]
                            addv!(tmp, j, 1.0); dp += D.prof[j]; pc = bpen
                        end
                    end
                    np = pen(tmp)
                    d = dp - (np - curpen)
                    if d >= 0.0 || rnd() < exp(d / T)
                        for s in D.slots_of[ov]; cur.sec[k, s] = 0; end
                        cur.fv[k] = v; cur.fh[k] = h
                        for q in eachindex(sl); cur.sec[k, sl[q]] = nsec[q]; end
                        copyto!(cur.act, tmp); cur.pr[1] += dp; curpen = np
                        accepted = true
                    end
                end
                if accepted
                    nacc += 1
                    if cur.pr[1] > best.pr[1] + 1e-9 && isfeas(D, cur.act)
                        st_assign!(best, cur)
                    end
                end
            end
            st_recompute!(D, best)
            pb = st_copy(best)
            polish!(pb, min(dli + 0.5, time() + max(0.1, 0.03 * tot)))
            if isfeas(D, pb.act) && pb.pr[1] > best.pr[1] + 1e-9
                st_assign!(best, pb)
            end
        end
        st_recompute!(D, best)
        if best.pr[1] > pr0 + 1e-9 && isfeas(D, best.act)
            vals = to_vals(D, best)
            if verify_all(D, vals)
                vd = Dict{String,Float64}()
                for j in 1:D.nv; vd[String(D.vnames[j])] = vals[j]; end
                return Dict{String,Any}("method" => "agent_generated", "variables" => vd, "diagnostics" => Dict{String,Any}("improved" => true, "iters" => it, "accepted" => nacc, "cycles" => cycd, "gain" => best.pr[1] - pr0, "ts" => info))
            end
        end
        return fbk()
    end
    return imp_main()
end