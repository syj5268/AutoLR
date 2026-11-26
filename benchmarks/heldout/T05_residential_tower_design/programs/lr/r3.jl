function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    deadline = t0 + 0.3 * budget
    m = lr.original.model
    vnames = lr.original.variable_names
    n = length(vnames)
    vidx = Dict{String,Int}()
    for j in 1:n
        vidx[vnames[j]] = j
    end
    refidx = Dict{VariableRef,Int}()
    forced = falses(n)
    for vr in all_variables(m)
        j = get(vidx, name(vr), 0)
        j == 0 && continue
        refidx[vr] = j
        if has_upper_bound(vr) && upper_bound(vr) < 0.5
            forced[j] = true
        end
    end
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    prof = zeros(n)
    try
        of = objective_function(m)
        for (vr, c) in of.terms
            j = get(refidx, vr, 0)
            j > 0 && (prof[j] += sgn * Float64(c))
        end
    catch
    end
    isx = falses(n); isy = falses(n)
    xk = zeros(Int, n); xv = zeros(Int, n); xh = zeros(Int, n)
    yk = zeros(Int, n); yv = zeros(Int, n); yh = zeros(Int, n); yi = zeros(Int, n); ya = zeros(Int, n)
    for j in 1:n
        p = split(vnames[j], '_')
        if length(p) == 4 && p[1] == "x"
            q = [tryparse(Int, p[t]) for t in 2:4]
            if all(z -> z !== nothing && z > 0, q)
                isx[j] = true; xk[j] = q[1]; xv[j] = q[2]; xh[j] = q[3]
            end
        elseif length(p) == 6 && p[1] == "y"
            q = [tryparse(Int, p[t]) for t in 2:6]
            if all(z -> z !== nothing && z > 0, q)
                isy[j] = true; yk[j] = q[1]; yv[j] = q[2]; yh[j] = q[3]; yi[j] = q[4]; ya[j] = q[5]
            end
        end
    end
    K = n > 0 ? max(maximum(xk), maximum(yk)) : 0
    V = n > 0 ? max(maximum(xv), maximum(yv)) : 0
    H = n > 0 ? max(maximum(xh), maximum(yh)) : 0
    I = n > 0 ? maximum(yi) : 0
    Amax = n > 0 ? maximum(ya) : 0
    K1 = max(K, 1); V1 = max(V, 1); H1 = max(H, 1); I1 = max(I, 1); A1 = max(Amax, 1)
    xid = zeros(Int, K1, V1, H1)
    yid = zeros(Int, K1, V1, H1, I1, A1)
    nA = zeros(Int, V1)
    for j in 1:n
        if isx[j]
            xid[xk[j], xv[j], xh[j]] = j
        elseif isy[j]
            yid[yk[j], yv[j], yh[j], yi[j], ya[j]] = j
            nA[yv[j]] = max(nA[yv[j]], ya[j])
        end
    end
    rlo = Float64[]; rhi = Float64[]; rterms = Vector{Vector{Tuple{Int,Float64}}}(); rcoup = Bool[]
    for (F, St) in list_of_constraint_types(m)
        F <: GenericAffExpr || continue
        for cref in all_constraints(m, F, St)
            co = constraint_object(cref)
            s = co.set
            lo = -Inf; hi = Inf
            if s isa MOI.EqualTo
                lo = s.value; hi = s.value
            elseif s isa MOI.GreaterThan
                lo = s.lower
            elseif s isa MOI.LessThan
                hi = s.upper
            elseif s isa MOI.Interval
                lo = s.lower; hi = s.upper
            else
                continue
            end
            f = co.func
            lo -= f.constant; hi -= f.constant
            terms = Tuple{Int,Float64}[]
            for (vr, c) in f.terms
                j = get(refidx, vr, 0)
                (j == 0 || c == 0.0) && continue
                push!(terms, (j, Float64(c)))
            end
            nmr = name(cref)
            coup = true
            if startswith(nmr, "c1_") || startswith(nmr, "c2_")
                coup = false
            elseif isempty(terms)
                coup = false
            elseif length(terms) == 1
                (j1, c1) = terms[1]
                if lo <= 1e-9 && hi >= -1e-9
                    if !(lo - 1e-9 <= c1 <= hi + 1e-9)
                        forced[j1] = true
                    end
                    coup = false
                end
            end
            push!(rlo, lo); push!(rhi, hi); push!(rterms, terms); push!(rcoup, coup)
        end
    end
    nr = length(rlo)
    colr = [Tuple{Int,Float64}[] for _ in 1:n]
    rsc = ones(nr)
    for r in 1:nr
        rcoup[r] || continue
        mx = 0.0
        for (j, c) in rterms[r]
            push!(colr[j], (r, c)); mx = max(mx, abs(c))
        end
        rsc[r] = mx > 0 ? 1.0 / mx : 1.0
    end
    val = zeros(n); act = zeros(nr); nbad = Ref(0); tv = Ref(0.0)
    fv = zeros(Int, K1); fh = zeros(Int, K1); sec = zeros(Int, K1, A1)
    function rviol(r::Int, a::Float64)::Float64
        if a < rlo[r] - 1e-7
            return (rlo[r] - a) * rsc[r]
        elseif a > rhi[r] + 1e-7
            return (a - rhi[r]) * rsc[r]
        end
        return 0.0
    end
    function flip!(j::Int, nv::Float64)
        d = nv - val[j]
        d == 0.0 && return nothing
        val[j] = nv
        for (r, c) in colr[j]
            o = act[r]; w = o + c * d
            vo = rviol(r, o); vn = rviol(r, w)
            tv[] += vn - vo
            nbad[] += (vn > 0.0 ? 1 : 0) - (vo > 0.0 ? 1 : 0)
            act[r] = w
        end
        return nothing
    end
    function recompute!()
        nb = 0; t = 0.0
        for r in 1:nr
            rcoup[r] || continue
            s = 0.0
            for (j, c) in rterms[r]
                s += c * val[j]
            end
            act[r] = s
            vv = rviol(r, s)
            t += vv
            vv > 0.0 && (nb += 1)
        end
        nbad[] = nb; tv[] = t
        return nothing
    end
    function fullcheck()::Bool
        for r in 1:nr
            s = 0.0
            for (j, c) in rterms[r]
                s += c * val[j]
            end
            (s < rlo[r] - 1e-6 || s > rhi[r] + 1e-6) && return false
        end
        for j in 1:n
            forced[j] && val[j] > 0.5 && return false
        end
        return true
    end
    adm(k::Int, v::Int, h::Int, i::Int, a::Int) = (yid[k, v, h, i, a] > 0 && !forced[yid[k, v, h, i, a]])
    py(k::Int, v::Int, h::Int, i::Int, a::Int) = i == 0 ? 0.0 : prof[yid[k, v, h, i, a]]
    function set_floor!(k::Int, v::Int, h::Int)
        flip!(xid[k, v, h], 1.0); fv[k] = v; fh[k] = h
        return nothing
    end
    function clear_floor!(k::Int)
        v = fv[k]; h = fh[k]
        v == 0 && return nothing
        for a in 1:nA[v]
            i = sec[k, a]
            if i > 0
                flip!(yid[k, v, h, i, a], 0.0); sec[k, a] = 0
            end
        end
        flip!(xid[k, v, h], 0.0); fv[k] = 0; fh[k] = 0
        return nothing
    end
    function set_slot!(k::Int, a::Int, i::Int)
        v = fv[k]; h = fh[k]; o = sec[k, a]
        o == i && return nothing
        o > 0 && flip!(yid[k, v, h, o, a], 0.0)
        i > 0 && flip!(yid[k, v, h, i, a], 1.0)
        sec[k, a] = i
        return nothing
    end
    function mkout(note::String)
        out = Dict{String,Float64}()
        objv = 0.0
        for j in 1:n
            xval = (isx[j] || isy[j]) ? (val[j] > 0.5 ? 1.0 : 0.0) : val[j]
            out[vnames[j]] = xval
            objv += prof[j] * xval
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => out,
            "diagnostics" => Dict{String,Any}("note" => note, "objective" => sgn * objv))
    end
    function readvec(d)
        vv = zeros(n); got = false
        if d isa AbstractDict
            got = true
            for (nm, x) in d
                j = get(vidx, string(nm), 0)
                if j > 0 && x isa Real
                    vv[j] = Float64(x)
                end
            end
        end
        return vv, got
    end
    cur, hascur = readvec(get(raw_data, "variables", nothing))
    ap = get(raw_data, "aggregate_primal", nothing)
    agg, hasagg = readvec(ap isa AbstractDict ? get(ap, "variables", nothing) : nothing)
    freq = zeros(n); wsum = 0.0; nit = 0
    lastit = zeros(n); haslast = false
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector && !isempty(its)
        L = length(its)
        for p in 1:L
            it = its[p]
            it isa AbstractDict || continue
            ivs = get(it, "variables", nothing)
            ivs isa AbstractDict || continue
            w = (p / L)^2
            for (nm, x) in ivs
                j = get(vidx, string(nm), 0)
                (j > 0 && x isa Real) && (freq[j] += w * Float64(x))
            end
            wsum += w; nit += 1
            if p == L
                fill!(lastit, 0.0)
                for (nm, x) in ivs
                    j = get(vidx, string(nm), 0)
                    (j > 0 && x isa Real) && (lastit[j] = Float64(x))
                end
                haslast = true
            end
        end
        if wsum > 0
            for j in 1:n
                freq[j] /= wsum
            end
        end
    end
    sc = zeros(n)
    for j in 1:n
        if hasagg && nit > 0
            sc[j] = 0.5 * agg[j] + 0.5 * freq[j]
        elseif hasagg
            sc[j] = hascur ? 0.7 * agg[j] + 0.3 * cur[j] : agg[j]
        elseif nit > 0
            sc[j] = freq[j]
        else
            sc[j] = cur[j]
        end
    end
    ok_struct = K > 0 && V > 0 && H > 0 && I > 0
    if ok_struct
        for k in 1:K
            any(xid[k, v, h] > 0 for v in 1:V, h in 1:H) || (ok_struct = false)
        end
    end
    if !ok_struct
        for j in 1:n
            val[j] = cur[j]
        end
        return mkout("no_structure")
    end
    function load_x!(vec::Vector{Float64})::Bool
        for k in 1:K
            clear_floor!(k)
        end
        ch = zeros(Int, K, 2)
        for k in 1:K
            bs = 0.5
            for v in 1:V, h in 1:H
                j = xid[k, v, h]
                if j > 0 && vec[j] > bs
                    bs = vec[j]; ch[k, 1] = v; ch[k, 2] = h
                end
            end
            ch[k, 1] == 0 && return false
        end
        for k in 1:K
            set_floor!(k, ch[k, 1], ch[k, 2])
        end
        recompute!()
        return nbad[] == 0
    end
    for k in 1:K
        bs = -Inf; bv = 0; bh = 0
        for v in 1:V, h in 1:H
            j = xid[k, v, h]
            j == 0 && continue
            s = sc[j] + 1e-6 * cur[j]
            if s > bs
                bs = s; bv = v; bh = h
            end
        end
        set_floor!(k, bv, bh)
    end
    recompute!()
    c7moves = 0
    while nbad[] > 0 && c7moves < 20 * K + 20 && time() < deadline
        base = tv[]; bkey = Inf; bk = 0; bv = 0; bh = 0
        for pass in 1:2
            for k in 1:K, v in 1:V, h in 1:H
                j = xid[k, v, h]
                (j == 0 || (v == fv[k] && h == fh[k])) && continue
                (pass == 1 && v != fv[k]) && continue
                j0 = xid[k, fv[k], fh[k]]
                flip!(j0, 0.0); flip!(j, 1.0)
                nv = tv[]
                flip!(j, 0.0); flip!(j0, 1.0)
                red = base - nv
                red > 1e-9 || continue
                key = (sc[j0] - sc[j]) / red
                if key < bkey
                    bkey = key; bk = k; bv = v; bh = h
                end
            end
            bk > 0 && break
        end
        bk == 0 && break
        clear_floor!(bk); set_floor!(bk, bv, bh)
        c7moves += 1
    end
    phase = "vote"
    if nbad[] > 0
        okx = false
        if hascur
            okx = load_x!(cur); okx && (phase = "x_subproblem")
        end
        if !okx && haslast
            okx = load_x!(lastit); okx && (phase = "x_lastiter")
        end
        if !okx && hasagg
            okx = load_x!(agg); okx && (phase = "x_aggregate")
        end
    end
    for k in 1:K
        v = fv[k]; h = fh[k]
        v == 0 && continue
        for a in 1:nA[v]
            bi = 0; bs = 0.5
            for i in 1:I
                adm(k, v, h, i, a) || continue
                s = sc[yid[k, v, h, i, a]]
                if s > bs + 1e-12
                    bs = s; bi = i
                end
            end
            bi > 0 && set_slot!(k, a, bi)
        end
    end
    rmoves = 0
    while nbad[] > 0 && time() < deadline
        base = tv[]; bkey = Inf; bk = 0; ba = 0; bi = -1
        for k in 1:K
            v = fv[k]; h = fh[k]
            v == 0 && continue
            for a in 1:nA[v]
                o = sec[k, a]; po = py(k, v, h, o, a)
                for i in 0:I
                    i == o && continue
                    (i > 0 && !adm(k, v, h, i, a)) && continue
                    set_slot!(k, a, i); nv = tv[]; set_slot!(k, a, o)
                    red = base - nv
                    red > 1e-9 || continue
                    key = (po - py(k, v, h, i, a)) / red
                    if key < bkey
                        bkey = key; bk = k; ba = a; bi = i
                    end
                end
            end
        end
        bk == 0 && break
        set_slot!(bk, ba, bi); rmoves += 1
    end
    if nbad[] > 0
        for k in 1:K
            fv[k] == 0 && continue
            for a in 1:nA[fv[k]]
                set_slot!(k, a, 0)
            end
        end
        phase = phase * "_ycleared"
    end
    recompute!()
    if !(nbad[] == 0 && fullcheck())
        if hascur && load_x!(cur) && fullcheck()
            return mkout("fallback_cur_x")
        end
        if haslast && load_x!(lastit) && fullcheck()
            return mkout("fallback_last_x")
        end
    end
    return mkout(phase)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = 30.0
    try
        budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    catch
        budget = 30.0
    end
    orig = Dict{String,Float64}()
    for (nm, x) in feasible_solution
        orig[string(nm)] = Float64(x)
    end
    function wrap(note::String)
        return Dict{String,Any}("method" => "agent_generated", "variables" => orig,
            "diagnostics" => Dict{String,Any}("note" => note))
    end
    m = lr.original.model
    vnames = lr.original.variable_names
    n = length(vnames)
    vidx = Dict{String,Int}()
    for j in 1:n
        vidx[vnames[j]] = j
    end
    refidx = Dict{VariableRef,Int}()
    forced = falses(n)
    for vr in all_variables(m)
        j = get(vidx, name(vr), 0)
        j == 0 && continue
        refidx[vr] = j
        if has_upper_bound(vr) && upper_bound(vr) < 0.5
            forced[j] = true
        end
    end
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    prof = zeros(n)
    try
        of = objective_function(m)
        for (vr, c) in of.terms
            j = get(refidx, vr, 0)
            j > 0 && (prof[j] += sgn * Float64(c))
        end
    catch
    end
    isx = falses(n); isy = falses(n)
    xk = zeros(Int, n); xv = zeros(Int, n); xh = zeros(Int, n)
    yk = zeros(Int, n); yv = zeros(Int, n); yh = zeros(Int, n); yi = zeros(Int, n); ya = zeros(Int, n)
    for j in 1:n
        p = split(vnames[j], '_')
        if length(p) == 4 && p[1] == "x"
            q = [tryparse(Int, p[t]) for t in 2:4]
            if all(z -> z !== nothing && z > 0, q)
                isx[j] = true; xk[j] = q[1]; xv[j] = q[2]; xh[j] = q[3]
            end
        elseif length(p) == 6 && p[1] == "y"
            q = [tryparse(Int, p[t]) for t in 2:6]
            if all(z -> z !== nothing && z > 0, q)
                isy[j] = true; yk[j] = q[1]; yv[j] = q[2]; yh[j] = q[3]; yi[j] = q[4]; ya[j] = q[5]
            end
        end
    end
    K = n > 0 ? max(maximum(xk), maximum(yk)) : 0
    V = n > 0 ? max(maximum(xv), maximum(yv)) : 0
    H = n > 0 ? max(maximum(xh), maximum(yh)) : 0
    I = n > 0 ? maximum(yi) : 0
    Amax = n > 0 ? maximum(ya) : 0
    (K > 0 && V > 0 && H > 0 && I > 0) || return wrap("no_structure")
    K1 = max(K, 1); V1 = max(V, 1); H1 = max(H, 1); I1 = max(I, 1); A1 = max(Amax, 1)
    xid = zeros(Int, K1, V1, H1)
    yid = zeros(Int, K1, V1, H1, I1, A1)
    nA = zeros(Int, V1)
    for j in 1:n
        if isx[j]
            xid[xk[j], xv[j], xh[j]] = j
        elseif isy[j]
            yid[yk[j], yv[j], yh[j], yi[j], ya[j]] = j
            nA[yv[j]] = max(nA[yv[j]], ya[j])
        end
    end
    rlo = Float64[]; rhi = Float64[]; rterms = Vector{Vector{Tuple{Int,Float64}}}(); rcoup = Bool[]
    for (F, St) in list_of_constraint_types(m)
        F <: GenericAffExpr || continue
        for cref in all_constraints(m, F, St)
            co = constraint_object(cref)
            s = co.set
            lo = -Inf; hi = Inf
            if s isa MOI.EqualTo
                lo = s.value; hi = s.value
            elseif s isa MOI.GreaterThan
                lo = s.lower
            elseif s isa MOI.LessThan
                hi = s.upper
            elseif s isa MOI.Interval
                lo = s.lower; hi = s.upper
            else
                continue
            end
            f = co.func
            lo -= f.constant; hi -= f.constant
            terms = Tuple{Int,Float64}[]
            for (vr, c) in f.terms
                j = get(refidx, vr, 0)
                (j == 0 || c == 0.0) && continue
                push!(terms, (j, Float64(c)))
            end
            nmr = name(cref)
            coup = true
            if startswith(nmr, "c1_") || startswith(nmr, "c2_")
                coup = false
            elseif isempty(terms)
                coup = false
            elseif length(terms) == 1
                (j1, c1) = terms[1]
                if lo <= 1e-9 && hi >= -1e-9
                    if !(lo - 1e-9 <= c1 <= hi + 1e-9)
                        forced[j1] = true
                    end
                    coup = false
                end
            end
            push!(rlo, lo); push!(rhi, hi); push!(rterms, terms); push!(rcoup, coup)
        end
    end
    nr = length(rlo)
    colr = [Tuple{Int,Float64}[] for _ in 1:n]
    rsc = ones(nr)
    for r in 1:nr
        rcoup[r] || continue
        mx = 0.0
        for (j, c) in rterms[r]
            push!(colr[j], (r, c)); mx = max(mx, abs(c))
        end
        rsc[r] = mx > 0 ? 1.0 / mx : 1.0
    end
    val = zeros(n); act = zeros(nr); nbad = Ref(0); tv = Ref(0.0)
    fv = zeros(Int, K1); fh = zeros(Int, K1); sec = zeros(Int, K1, A1)
    function rviol(r::Int, a::Float64)::Float64
        if a < rlo[r] - 1e-7
            return (rlo[r] - a) * rsc[r]
        elseif a > rhi[r] + 1e-7
            return (a - rhi[r]) * rsc[r]
        end
        return 0.0
    end
    function flip!(j::Int, nv::Float64)
        d = nv - val[j]
        d == 0.0 && return nothing
        val[j] = nv
        for (r, c) in colr[j]
            o = act[r]; w = o + c * d
            vo = rviol(r, o); vn = rviol(r, w)
            tv[] += vn - vo
            nbad[] += (vn > 0.0 ? 1 : 0) - (vo > 0.0 ? 1 : 0)
            act[r] = w
        end
        return nothing
    end
    function recompute!()
        nb = 0; t = 0.0
        for r in 1:nr
            rcoup[r] || continue
            s = 0.0
            for (j, c) in rterms[r]
                s += c * val[j]
            end
            act[r] = s
            vv = rviol(r, s)
            t += vv
            vv > 0.0 && (nb += 1)
        end
        nbad[] = nb; tv[] = t
        return nothing
    end
    function fullcheck()::Bool
        for r in 1:nr
            s = 0.0
            for (j, c) in rterms[r]
                s += c * val[j]
            end
            (s < rlo[r] - 1e-6 || s > rhi[r] + 1e-6) && return false
        end
        for j in 1:n
            forced[j] && val[j] > 0.5 && return false
        end
        return true
    end
    adm(k::Int, v::Int, h::Int, i::Int, a::Int) = (yid[k, v, h, i, a] > 0 && !forced[yid[k, v, h, i, a]])
    py(k::Int, v::Int, h::Int, i::Int, a::Int) = i == 0 ? 0.0 : prof[yid[k, v, h, i, a]]
    function set_floor!(k::Int, v::Int, h::Int)
        flip!(xid[k, v, h], 1.0); fv[k] = v; fh[k] = h
        return nothing
    end
    function clear_floor!(k::Int)
        v = fv[k]; h = fh[k]
        v == 0 && return nothing
        for a in 1:nA[v]
            i = sec[k, a]
            if i > 0
                flip!(yid[k, v, h, i, a], 0.0); sec[k, a] = 0
            end
        end
        flip!(xid[k, v, h], 0.0); fv[k] = 0; fh[k] = 0
        return nothing
    end
    function set_slot!(k::Int, a::Int, i::Int)
        v = fv[k]; h = fh[k]; o = sec[k, a]
        o == i && return nothing
        o > 0 && flip!(yid[k, v, h, o, a], 0.0)
        i > 0 && flip!(yid[k, v, h, i, a], 1.0)
        sec[k, a] = i
        return nothing
    end
    for j in 1:n
        val[j] = get(orig, vnames[j], 0.0)
        if isx[j] || isy[j]
            val[j] = val[j] > 0.5 ? 1.0 : 0.0
        end
    end
    for j in 1:n
        if isx[j] && val[j] > 0.5
            k = xk[j]
            fv[k] != 0 && return wrap("bad_x")
            fv[k] = xv[j]; fh[k] = xh[j]
        end
    end
    any(fv[k] == 0 for k in 1:K) && return wrap("bad_x")
    for j in 1:n
        if isy[j] && val[j] > 0.5
            k = yk[j]
            (yv[j] != fv[k] || yh[j] != fh[k] || sec[k, ya[j]] != 0) && return wrap("bad_y")
            sec[k, ya[j]] = yi[j]
        end
    end
    recompute!()
    nbad[] > 0 && return wrap("start_infeasible")
    obj0 = 0.0
    for j in 1:n
        obj0 += prof[j] * val[j]
    end
    function floor_profit(k::Int)::Float64
        v = fv[k]; h = fh[k]
        s = prof[xid[k, v, h]]
        for a in 1:nA[v]
            s += py(k, v, h, sec[k, a], a)
        end
        return s
    end
    function repair_floor!(k::Int, dl::Float64, addonly::Bool)::Bool
        v = fv[k]; h = fh[k]
        while nbad[] > 0
            time() > dl && return false
            base = tv[]; bkey = Inf; ba = 0; bi = -1
            for a in 1:nA[v]
                o = sec[k, a]
                (addonly && o != 0) && continue
                po = py(k, v, h, o, a)
                for i in 0:I
                    i == o && continue
                    (addonly && i == 0) && continue
                    (i > 0 && !adm(k, v, h, i, a)) && continue
                    set_slot!(k, a, i); nv = tv[]; set_slot!(k, a, o)
                    red = base - nv
                    red > 1e-9 || continue
                    key = (po - py(k, v, h, i, a)) / red
                    if key < bkey
                        bkey = key; ba = a; bi = i
                    end
                end
            end
            ba == 0 && return false
            set_slot!(k, ba, bi)
        end
        return true
    end
    function slot_pass!(k::Int)::Bool
        v = fv[k]; h = fh[k]; imp = false
        for a in 1:nA[v]
            o = sec[k, a]; bp = py(k, v, h, o, a); bi = o
            for i in 0:I
                i == o && continue
                (i > 0 && !adm(k, v, h, i, a)) && continue
                pn = py(k, v, h, i, a)
                pn > bp + 1e-9 || continue
                set_slot!(k, a, i); okk = nbad[] == 0; set_slot!(k, a, o)
                if okk
                    bp = pn; bi = i
                end
            end
            if bi != o
                set_slot!(k, a, bi); imp = true
            end
        end
        return imp
    end
    function build_add!(k::Int, dl::Float64)::Bool
        v = fv[k]; h = fh[k]
        repair_floor!(k, dl, true) || return false
        cands = Tuple{Float64,Int,Int}[]
        for a in 1:nA[v], i in 1:I
            adm(k, v, h, i, a) || continue
            p = py(k, v, h, i, a)
            p > 1e-9 && push!(cands, (p, a, i))
        end
        sort!(cands, by = c -> -c[1])
        function addpass!()
            ch = true
            while ch
                ch = false
                for (p, a, i) in cands
                    sec[k, a] != 0 && continue
                    set_slot!(k, a, i)
                    if nbad[] == 0
                        ch = true
                    else
                        set_slot!(k, a, 0)
                    end
                end
            end
            return nothing
        end
        addpass!()
        tries = 0
        for (p, a, i) in cands
            time() > dl && break
            sec[k, a] != 0 && continue
            tries += 1
            tries > 40 && break
            set_slot!(k, a, i)
            nbad[] == 0 && continue
            bp = -Inf; ba2 = 0; bi2 = 0
            for a2 in 1:nA[v]
                (a2 == a || sec[k, a2] != 0) && continue
                for i2 in 1:I
                    adm(k, v, h, i2, a2) || continue
                    p2 = py(k, v, h, i2, a2)
                    (p + p2 > 1e-9 && p2 > bp) || continue
                    set_slot!(k, a2, i2); okk = nbad[] == 0; set_slot!(k, a2, 0)
                    if okk
                        bp = p2; ba2 = a2; bi2 = i2
                    end
                end
            end
            if ba2 > 0
                set_slot!(k, ba2, bi2)
                addpass!()
            else
                set_slot!(k, a, 0)
            end
        end
        nbad[] == 0 || return false
        slot_pass!(k)
        return nbad[] == 0
    end
    function build_fill!(k::Int, dl::Float64)::Bool
        v = fv[k]; h = fh[k]
        for a in 1:nA[v]
            bi = 0; bp = 1e-9
            for i in 1:I
                adm(k, v, h, i, a) || continue
                p = py(k, v, h, i, a)
                if p > bp
                    bp = p; bi = i
                end
            end
            bi > 0 && set_slot!(k, a, bi)
        end
        repair_floor!(k, dl, false) || return false
        slot_pass!(k)
        return nbad[] == 0
    end
    function floor_reopt!(k::Int, dl::Float64)::Bool
        v0 = fv[k]; h0 = fh[k]
        old = [sec[k, a] for a in 1:nA[v0]]
        p0 = floor_profit(k)
        clear_floor!(k)
        bestp = p0 + 1e-7; bv = 0; bh = 0; bsec = Int[]
        for v in 1:V, h in 1:H
            xid[k, v, h] == 0 && continue
            time() > dl && break
            for b in 1:2
                set_floor!(k, v, h)
                okb = b == 1 ? build_add!(k, dl) : build_fill!(k, dl)
                if okb && nbad[] == 0
                    p = floor_profit(k)
                    if p > bestp
                        bestp = p; bv = v; bh = h; bsec = [sec[k, a] for a in 1:nA[v]]
                    end
                end
                clear_floor!(k)
            end
        end
        if bv > 0
            set_floor!(k, bv, bh)
            for a in 1:nA[bv]
                set_slot!(k, a, bsec[a])
            end
            return true
        else
            set_floor!(k, v0, h0)
            for a in 1:nA[v0]
                set_slot!(k, a, old[a])
            end
            return false
        end
    end
    function polish2!(dl::Float64)::Bool
        imp = false
        for k in 1:K
            v = fv[k]; h = fh[k]
            for a in 1:nA[v]
                time() > dl && return imp
                for i in 0:I
                    o = sec[k, a]
                    i == o && continue
                    (i > 0 && !adm(k, v, h, i, a)) && continue
                    d1 = py(k, v, h, i, a) - py(k, v, h, o, a)
                    d1 > 1e-9 || continue
                    set_slot!(k, a, i)
                    if nbad[] == 0
                        imp = true
                        continue
                    end
                    bgain = 1e-9; bk2 = 0; ba2 = 0; bi2 = -1
                    for k2 in 1:K
                        v2 = fv[k2]; h2 = fh[k2]
                        for a2 in 1:nA[v2]
                            (k2 == k && a2 == a) && continue
                            o2 = sec[k2, a2]; po2 = py(k2, v2, h2, o2, a2)
                            for i2 in 0:I
                                i2 == o2 && continue
                                (i2 > 0 && !adm(k2, v2, h2, i2, a2)) && continue
                                d = d1 + py(k2, v2, h2, i2, a2) - po2
                                d > bgain || continue
                                set_slot!(k2, a2, i2); okk = nbad[] == 0; set_slot!(k2, a2, o2)
                                if okk
                                    bgain = d; bk2 = k2; ba2 = a2; bi2 = i2
                                end
                            end
                        end
                    end
                    if bk2 > 0
                        set_slot!(bk2, ba2, bi2); imp = true
                    else
                        set_slot!(k, a, o)
                    end
                end
            end
        end
        return imp
    end
    function total_obj()::Float64
        s = 0.0
        for k in 1:K
            s += floor_profit(k)
        end
        return s
    end
    snapshot() = (copy(fv), copy(fh), copy(sec))
    function restore!(snp)
        for k in 1:K
            clear_floor!(k)
        end
        for k in 1:K
            set_floor!(k, snp[1][k], snp[2][k])
        end
        for k in 1:K
            for a in 1:nA[snp[1][k]]
                set_slot!(k, a, snp[3][k, a])
            end
        end
        recompute!()
        return nothing
    end
    function clear_all_y!()
        for k in 1:K
            v = fv[k]
            v == 0 && continue
            for a in 1:nA[v]
                set_slot!(k, a, 0)
            end
        end
        return nothing
    end
    function all_slot_passes!(dl::Float64)
        while time() < dl
            ch = false
            for k in 1:K
                slot_pass!(k) && (ch = true)
            end
            ch || break
        end
        return nothing
    end
    function local_search!(dl::Float64)
        while time() < dl
            anyimp = false
            recompute!()
            nbad[] > 0 && break
            for k in 1:K
                time() >= dl && break
                if floor_reopt!(k, dl)
                    anyimp = true
                end
            end
            o1 = total_obj()
            all_slot_passes!(dl)
            if total_obj() > o1 + 1e-9
                anyimp = true
            end
            if time() < dl && polish2!(dl)
                anyimp = true
            end
            anyimp || break
        end
        return nothing
    end
    function global_repair!(dl::Float64)::Bool
        while nbad[] > 0
            time() > dl && return false
            base = tv[]; bkey = Inf; bk = 0; ba = 0; bi = -1
            for k in 1:K
                v = fv[k]; h = fh[k]
                for a in 1:nA[v]
                    o = sec[k, a]; po = py(k, v, h, o, a)
                    for i in 0:I
                        i == o && continue
                        (i > 0 && !adm(k, v, h, i, a)) && continue
                        set_slot!(k, a, i); nv = tv[]; set_slot!(k, a, o)
                        red = base - nv
                        red > 1e-9 || continue
                        key = (po - py(k, v, h, i, a)) / red
                        if key < bkey
                            bkey = key; bk = k; ba = a; bi = i
                        end
                    end
                end
            end
            bk == 0 && return false
            set_slot!(bk, ba, bi)
        end
        return true
    end
    function global_add!(dl::Float64)::Bool
        clear_all_y!()
        nbad[] == 0 || return false
        cands = Tuple{Float64,Int,Int,Int}[]
        for k in 1:K
            v = fv[k]; h = fh[k]
            for a in 1:nA[v], i in 1:I
                adm(k, v, h, i, a) || continue
                p = py(k, v, h, i, a)
                p > 1e-9 && push!(cands, (p, k, a, i))
            end
        end
        sort!(cands, by = c -> -c[1])
        function gaddpass!()
            ch = true
            while ch
                ch = false
                for (p, k, a, i) in cands
                    sec[k, a] != 0 && continue
                    set_slot!(k, a, i)
                    if nbad[] == 0
                        ch = true
                    else
                        set_slot!(k, a, 0)
                    end
                end
            end
            return nothing
        end
        gaddpass!()
        tries = 0
        for (p, k, a, i) in cands
            time() > dl && break
            sec[k, a] != 0 && continue
            tries += 1
            tries > 200 && break
            set_slot!(k, a, i)
            nbad[] == 0 && continue
            bp = -Inf; bk2 = 0; ba2 = 0; bi2 = 0
            for k2 in 1:K
                v2 = fv[k2]; h2 = fh[k2]
                for a2 in 1:nA[v2]
                    ((k2 == k && a2 == a) || sec[k2, a2] != 0) && continue
                    for i2 in 1:I
                        adm(k2, v2, h2, i2, a2) || continue
                        p2 = py(k2, v2, h2, i2, a2)
                        (p + p2 > 1e-9 && p2 > bp) || continue
                        set_slot!(k2, a2, i2); okk = nbad[] == 0; set_slot!(k2, a2, 0)
                        if okk
                            bp = p2; bk2 = k2; ba2 = a2; bi2 = i2
                        end
                    end
                end
            end
            if bk2 > 0
                set_slot!(bk2, ba2, bi2)
                gaddpass!()
            else
                set_slot!(k, a, 0)
            end
        end
        return nbad[] == 0
    end
    function global_fill!(dl::Float64)::Bool
        clear_all_y!()
        for k in 1:K
            v = fv[k]; h = fh[k]
            for a in 1:nA[v]
                bi = 0; bp = 1e-9
                for i in 1:I
                    adm(k, v, h, i, a) || continue
                    p = py(k, v, h, i, a)
                    if p > bp
                        bp = p; bi = i
                    end
                end
                bi > 0 && set_slot!(k, a, bi)
            end
        end
        return global_repair!(dl)
    end
    function global_build!(dl::Float64)::Bool
        gbS = nothing; bo = -Inf
        if global_add!(dl) && nbad[] == 0
            all_slot_passes!(dl)
            time() < dl && polish2!(dl)
            if nbad[] == 0
                bo = total_obj(); gbS = snapshot()
            end
        end
        if time() < dl
            if global_fill!(dl) && nbad[] == 0
                all_slot_passes!(dl)
                time() < dl && polish2!(dl)
                if nbad[] == 0 && total_obj() > bo + 1e-9
                    bo = total_obj(); gbS = snapshot()
                end
            end
        end
        if gbS === nothing
            clear_all_y!(); recompute!()
            return nbad[] == 0
        end
        restore!(gbS)
        return nbad[] == 0
    end
    rs = Ref(xor(0x9E3779B97F4A7C15, UInt64(n + 7919 * K)))
    function rnd(mm::Int)::Int
        rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rs[] >> 33) % UInt64(mm)) + 1
    end
    function perturb!()::Bool
        clear_all_y!()
        typ = rnd(4)
        if typ == 1 && K >= 2 && H >= 2
            k1 = rnd(K); k2 = rnd(K)
            k1 == k2 && return false
            h1 = fh[k1]; h2 = fh[k2]; v1 = fv[k1]; v2 = fv[k2]
            h1 == h2 && return false
            (xid[k1, v1, h2] > 0 && xid[k2, v2, h1] > 0) || return false
            clear_floor!(k1); clear_floor!(k2)
            set_floor!(k1, v1, h2); set_floor!(k2, v2, h1)
        else
            nf = typ == 4 ? min(2, K) : 1
            for t in 1:nf
                k = rnd(K); v = rnd(V)
                h = typ == 3 ? fh[k] : rnd(H)
                xid[k, v, h] > 0 || return false
                (v == fv[k] && h == fh[k]) && return false
                clear_floor!(k); set_floor!(k, v, h)
            end
        end
        recompute!()
        return nbad[] == 0
    end
    function agg_bb(dlB::Float64, inc0::Float64)
        gopts = Tuple{Int,Int}[]
        for v in 1:V, h in 1:H
            okx = true
            for k in 1:K
                jx = xid[k, v, h]
                if jx == 0 || forced[jx]
                    okx = false
                end
            end
            okx && push!(gopts, (v, h))
        end
        gnz = length(gopts)
        gnz == 0 && return (nothing, inc0, 0, false, "no_opts")
        gsig(jv::Int) = join([string(rc[1], "=", rc[2]) for rc in sort(colr[jv])], ",")
        for (v, h) in gopts
            s1 = gsig(xid[1, v, h])
            for k in 2:K
                (gsig(xid[k, v, h]) == s1 && prof[xid[k, v, h]] == prof[xid[1, v, h]]) || return (nothing, inc0, 0, false, "asym_x")
            end
        end
        function gysig(kq::Int, vq::Int, hq::Int, aq::Int)::String
            parts = String[string(hq)]
            for iq in 1:I
                jq = yid[kq, vq, hq, iq, aq]
                if jq == 0 || forced[jq]
                    push!(parts, "n")
                else
                    push!(parts, string(prof[jq], "|", gsig(jq)))
                end
            end
            return join(parts, ";")
        end
        gtkey = Dict{String,Int}(); gtypeh = Int[]; gtrep = Tuple{Int,Int,Int}[]
        gtmap = zeros(Int, V1, H1, A1)
        for (v, h) in gopts, a in 1:nA[v]
            sk = gysig(1, v, h, a)
            for k in 2:K
                gysig(k, v, h, a) == sk || return (nothing, inc0, 0, false, "asym_y")
            end
            tt = get(gtkey, sk, 0)
            if tt == 0
                push!(gtypeh, h); push!(gtrep, (v, h, a)); tt = length(gtypeh); gtkey[sk] = tt
            end
            gtmap[v, h, a] = tt
        end
        gnt = length(gtypeh)
        gct = Int[]; gci = Int[]; gcj = Int[]
        for tt in 1:gnt
            (v, h, a) = gtrep[tt]
            for i in 1:I
                jq = yid[1, v, h, i, a]
                (jq == 0 || forced[jq]) && continue
                push!(gct, tt); push!(gci, i); push!(gcj, jq)
            end
        end
        gnc = length(gct); gnv = gnz + gnc
        gobj = zeros(gnv)
        for o in 1:gnz
            gobj[o] = prof[xid[1, gopts[o][1], gopts[o][2]]]
        end
        for q in 1:gnc
            gobj[gnz + q] = prof[gcj[q]]
        end
        gcrows = [r for r in 1:nr if rcoup[r]]
        grpos = zeros(Int, nr)
        for (pq, r) in enumerate(gcrows)
            grpos[r] = pq
        end
        gncr = length(gcrows)
        gCm = zeros(gncr, gnv)
        for o in 1:gnz
            for (r, c) in colr[xid[1, gopts[o][1], gopts[o][2]]]
                grpos[r] > 0 && (gCm[grpos[r], o] += c)
            end
        end
        for q in 1:gnc
            for (r, c) in colr[gcj[q]]
                grpos[r] > 0 && (gCm[grpos[r], gnz + q] += c)
            end
        end
        growsA = Vector{Vector{Float64}}(); gsense = Int[]; grhs = Float64[]
        e1 = zeros(gnv)
        for o in 1:gnz
            e1[o] = 1.0
        end
        push!(growsA, e1); push!(gsense, 3); push!(grhs, Float64(K))
        for pq in 1:gncr
            r = gcrows[pq]
            lo = rlo[r]; hi = rhi[r]
            if isfinite(lo) && isfinite(hi) && abs(lo - hi) < 1e-12
                push!(growsA, gCm[pq, :]); push!(gsense, 3); push!(grhs, lo)
            else
                if isfinite(lo)
                    push!(growsA, gCm[pq, :]); push!(gsense, 2); push!(grhs, lo)
                end
                if isfinite(hi)
                    push!(growsA, gCm[pq, :]); push!(gsense, 1); push!(grhs, hi)
                end
            end
        end
        for tt in 1:gnt
            row = zeros(gnv)
            for q in 1:gnc
                gct[q] == tt && (row[gnz + q] = 1.0)
            end
            for o in 1:gnz
                (v, h) = gopts[o]
                h == gtypeh[tt] || continue
                cn = 0
                for a in 1:nA[v]
                    gtmap[v, h, a] == tt && (cn += 1)
                end
                row[o] = -Float64(cn)
            end
            push!(growsA, row); push!(gsense, 1); push!(grhs, 0.0)
        end
        gm0 = length(growsA)
        gA0 = zeros(gnv, gm0)
        for r in 1:gm0
            for jj in 1:gnv
                gA0[jj, r] = growsA[r][jj]
            end
        end
        gint = all(c -> abs(c - round(c)) < 1e-9, gobj)
        function lpsolve(lb::Vector{Float64}, ub::Vector{Float64})
            Lb = Int[]
            for jj in 1:gnv
                ub[jj] < Inf && push!(Lb, jj)
            end
            Lm = gm0 + length(Lb)
            Lrhs = zeros(Lm); Lsen = zeros(Int, Lm); Lsg = ones(Lm)
            for rr in 1:gm0
                sv = grhs[rr]
                for jj in 1:gnv
                    av = gA0[jj, rr]
                    av != 0.0 && (sv -= av * lb[jj])
                end
                Lrhs[rr] = sv; Lsen[rr] = gsense[rr]
            end
            for qq in 1:length(Lb)
                rr = gm0 + qq
                Lrhs[rr] = ub[Lb[qq]] - lb[Lb[qq]]; Lsen[rr] = 1
                Lrhs[rr] < -1e-9 && return (false, -Inf, Float64[], 0)
            end
            Lns = 0; Lna = 0
            for rr in 1:Lm
                if Lsen[rr] == 1
                    if Lrhs[rr] < -1e-9
                        Lsg[rr] = -1.0; Lrhs[rr] = -Lrhs[rr]; Lsen[rr] = 2
                    end
                elseif Lsen[rr] == 2
                    if Lrhs[rr] <= 1e-9
                        Lsg[rr] = -1.0; Lrhs[rr] = -Lrhs[rr]; Lsen[rr] = 1
                    end
                elseif Lrhs[rr] < 0.0
                    Lsg[rr] = -1.0; Lrhs[rr] = -Lrhs[rr]
                end
                Lrhs[rr] < 0.0 && (Lrhs[rr] = 0.0)
                Lsen[rr] != 3 && (Lns += 1)
                Lsen[rr] != 1 && (Lna += 1)
            end
            Lnc = gnv + Lns + Lna; LR = Lnc + 1
            LT = zeros(LR, Lm); Lbas = zeros(Int, Lm); Lart = falses(Lnc)
            cs = gnv; ca = gnv + Lns
            for rr in 1:Lm
                if rr <= gm0
                    gg = Lsg[rr]
                    for jj in 1:gnv
                        av = gA0[jj, rr]
                        av != 0.0 && (LT[jj, rr] = gg * av)
                    end
                else
                    LT[Lb[rr - gm0], rr] = 1.0
                end
                LT[LR, rr] = Lrhs[rr]
                if Lsen[rr] == 1
                    cs += 1; LT[cs, rr] = 1.0; Lbas[rr] = cs
                elseif Lsen[rr] == 2
                    cs += 1; LT[cs, rr] = -1.0
                    ca += 1; LT[ca, rr] = 1.0; Lbas[rr] = ca; Lart[ca] = true
                else
                    ca += 1; LT[ca, rr] = 1.0; Lbas[rr] = ca; Lart[ca] = true
                end
            end
            Lrow0 = zeros(LR)
            function Lpiv!(pr::Int, pe::Int)
                pv = LT[pe, pr]
                for jj in 1:LR
                    LT[jj, pr] /= pv
                end
                for ii in 1:Lm
                    ii == pr && continue
                    fq = LT[pe, ii]
                    fq == 0.0 && continue
                    for jj in 1:LR
                        LT[jj, ii] -= fq * LT[jj, pr]
                    end
                    LT[pe, ii] = 0.0
                end
                f0 = Lrow0[pe]
                if f0 != 0.0
                    for jj in 1:LR
                        Lrow0[jj] -= f0 * LT[jj, pr]
                    end
                    Lrow0[pe] = 0.0
                end
                Lbas[pr] = pe
                return nothing
            end
            function Lsetobj!(cost::Vector{Float64})
                for jj in 1:LR
                    Lrow0[jj] = jj <= Lnc ? cost[jj] : 0.0
                end
                for rr in 1:Lm
                    cb = cost[Lbas[rr]]
                    cb == 0.0 && continue
                    for jj in 1:LR
                        Lrow0[jj] -= cb * LT[jj, rr]
                    end
                end
                return nothing
            end
            function Lsimplex!(lim::Int)::Int
                itn = 0; maxit = 10 * (Lm + Lnc) + 100; bl = 2 * (Lm + Lnc)
                while true
                    itn += 1
                    itn > maxit && return 2
                    pe = 0
                    if itn <= bl
                        bval = 1e-9
                        for jj in 1:lim
                            if Lrow0[jj] > bval
                                bval = Lrow0[jj]; pe = jj
                            end
                        end
                    else
                        for jj in 1:lim
                            if Lrow0[jj] > 1e-9
                                pe = jj; break
                            end
                        end
                    end
                    pe == 0 && return 0
                    pr = 0; brt = Inf; bbs = typemax(Int)
                    for ii in 1:Lm
                        av = LT[pe, ii]
                        av > 1e-9 || continue
                        qv = max(LT[LR, ii], 0.0) / av
                        if qv < brt - 1e-12 || (qv <= brt + 1e-12 && Lbas[ii] < bbs)
                            brt = qv; pr = ii; bbs = Lbas[ii]
                        end
                    end
                    pr == 0 && return 1
                    Lpiv!(pr, pe)
                end
            end
            if Lna > 0
                cost1 = zeros(Lnc)
                for jj in 1:Lnc
                    Lart[jj] && (cost1[jj] = -1.0)
                end
                Lsetobj!(cost1)
                Lsimplex!(Lnc) == 2 && return (false, -Inf, Float64[], 1)
                Lrow0[LR] > 1e-6 && return (false, -Inf, Float64[], 0)
                for rr in 1:Lm
                    Lart[Lbas[rr]] || continue
                    for jj in 1:(gnv + Lns)
                        if abs(LT[jj, rr]) > 1e-7
                            Lpiv!(rr, jj); break
                        end
                    end
                end
            end
            cost2 = zeros(Lnc)
            for jj in 1:gnv
                cost2[jj] = gobj[jj]
            end
            Lsetobj!(cost2)
            lst = Lsimplex!(gnv + Lns)
            lst != 0 && return (false, -Inf, Float64[], 1)
            lxs = copy(lb)
            for rr in 1:Lm
                bq = Lbas[rr]
                bq <= gnv && (lxs[bq] += LT[LR, rr])
            end
            lv = -Lrow0[LR]
            for jj in 1:gnv
                lv += gobj[jj] * lb[jj]
            end
            return (true, lv, lxs, 0)
        end
        function gapply!(lx::Vector{Float64})::Bool
            for kk in 1:K
                clear_floor!(kk)
            end
            kf = 0
            for o in 1:gnz
                cn = round(Int, lx[o])
                for _ in 1:cn
                    kf += 1
                    kf > K && return false
                    set_floor!(kf, gopts[o][1], gopts[o][2])
                end
            end
            kf == K || return false
            for tt in 1:gnt
                sl = Tuple{Int,Int}[]
                for kk in 1:K, aa in 1:nA[fv[kk]]
                    gtmap[fv[kk], fh[kk], aa] == tt && push!(sl, (kk, aa))
                end
                ps = 1
                for q in 1:gnc
                    gct[q] == tt || continue
                    cn = round(Int, lx[gnz + q])
                    for _ in 1:cn
                        ps > length(sl) && return false
                        set_slot!(sl[ps][1], sl[ps][2], gci[q]); ps += 1
                    end
                end
            end
            recompute!()
            return nbad[] == 0 && fullcheck()
        end
        ginc = inc0; gbest = nothing; gnodes = 0; gdone = false; gfail = 0
        gtol = gint ? 0.5 : 1e-6
        gstack = Vector{Tuple{Vector{Float64},Vector{Float64},Float64}}()
        push!(gstack, (zeros(gnv), fill(Inf, gnv), Inf))
        while true
            if isempty(gstack)
                gdone = true; break
            end
            time() > dlB && break
            (nlb, nub, pb) = pop!(gstack)
            pb <= ginc + gtol && continue
            (lok, lbnd, lx, lfail) = lpsolve(nlb, nub)
            gnodes += 1
            gfail += lfail
            lok || continue
            eb = gint ? floor(lbnd + 1e-6) : lbnd
            eb <= ginc + gtol && continue
            bj = 0; bd = 1e-6
            for jj in 1:gnz
                fr = lx[jj] - floor(lx[jj]); dd = min(fr, 1.0 - fr)
                if dd > bd
                    bd = dd; bj = jj
                end
            end
            if bj == 0
                for jj in (gnz + 1):gnv
                    fr = lx[jj] - floor(lx[jj]); dd = min(fr, 1.0 - fr)
                    if dd > bd
                        bd = dd; bj = jj
                    end
                end
            end
            if bj == 0
                ov2 = 0.0
                for jj in 1:gnv
                    ov2 += gobj[jj] * round(lx[jj])
                end
                if ov2 > ginc + 1e-6 && gapply!(lx)
                    tob = total_obj()
                    if tob > ginc + 1e-6
                        ginc = tob; gbest = snapshot()
                    end
                end
                continue
            end
            fl = floor(lx[bj]); fr = lx[bj] - fl
            dlb = copy(nlb); dub = copy(nub); dub[bj] = fl
            ulb = copy(nlb); uub = copy(nub); ulb[bj] = fl + 1.0
            if fr >= 0.5
                push!(gstack, (dlb, dub, eb)); push!(gstack, (ulb, uub, eb))
            else
                push!(gstack, (ulb, uub, eb)); push!(gstack, (dlb, dub, eb))
            end
        end
        return (gbest, ginc, gnodes, gdone && gfail == 0, "ok")
    end
    dl_main = t0 + 0.85 * budget
    dlA = t0 + 0.12 * budget
    s0 = snapshot()
    local_search!(dlA)
    recompute!()
    if nbad[] > 0
        restore!(s0)
    end
    bestsnap = snapshot(); bestobj = total_obj()
    if time() < dlA
        global_build!(dlA)
        local_search!(dlA)
        recompute!()
        if nbad[] == 0 && total_obj() > bestobj + 1e-9
            bestsnap = snapshot(); bestobj = total_obj()
        end
    end
    restore!(bestsnap)
    bbnote = "none"; bbn = 0; bbdone = false
    try
        bbr = agg_bb(t0 + 0.6 * budget, bestobj)
        bbn = bbr[3]; bbnote = bbr[5]; bbdone = bbr[4]
        if bbr[1] !== nothing
            restore!(bbr[1])
            if nbad[] == 0 && fullcheck() && total_obj() > bestobj + 1e-9
                bestsnap = snapshot(); bestobj = total_obj(); bbnote = "improved"
            end
        end
    catch
        bbnote = "error"; bbdone = false
    end
    restore!(bestsnap)
    curS = bestsnap; curobj = bestobj
    stall = 0; iters = 0; fails = 0; nimp = 0
    while !bbdone && time() < dl_main
        restore!(curS)
        if !perturb!()
            fails += 1
            fails > 200000 && break
            continue
        end
        iters += 1
        global_build!(dl_main)
        local_search!(dl_main)
        recompute!()
        nbad[] > 0 && continue
        ov = total_obj()
        if ov > bestobj + 1e-9
            bestsnap = snapshot(); bestobj = ov; curS = bestsnap; curobj = ov; stall = 0; nimp += 1
        elseif ov >= curobj - 0.002 * abs(bestobj)
            curS = snapshot(); curobj = ov; stall += 1
        else
            stall += 1
        end
        if stall >= 25
            curS = bestsnap; curobj = bestobj; stall = 0
        end
    end
    restore!(bestsnap)
    recompute!()
    obj1 = 0.0
    for j in 1:n
        obj1 += prof[j] * val[j]
    end
    if nbad[] == 0 && fullcheck() && obj1 > obj0 + 1e-9
        outv = Dict{String,Float64}()
        for j in 1:n
            outv[vnames[j]] = (isx[j] || isy[j]) ? (val[j] > 0.5 ? 1.0 : 0.0) : val[j]
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => outv,
            "diagnostics" => Dict{String,Any}("obj_start" => sgn * obj0, "obj_end" => sgn * obj1, "ils_iters" => iters, "ils_improvements" => nimp, "bb_nodes" => bbn, "bb_note" => bbnote, "bb_done" => bbdone))
    end
    return wrap("no_improvement")
end