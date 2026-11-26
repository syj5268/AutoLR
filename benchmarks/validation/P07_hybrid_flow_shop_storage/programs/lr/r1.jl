function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    bval = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bval isa Real ? Float64(bval) : 30.0
    deadline = t_start + 0.25 * budget
    model = lr.original.model
    vnames = String[String(v) for v in lr.original.variable_names]
    vinfo = Dict{String,Tuple{Int,Int,Int}}()
    nR = Ref(0); nbR = Ref(0); TR = Ref(0)
    for nm in vnames
        ps = split(nm, '_')
        if length(ps) == 3 && (ps[1] == "x" || ps[1] == "y" || ps[1] == "z")
            a = tryparse(Int, ps[2]); c = tryparse(Int, ps[3])
            if a !== nothing && c !== nothing
                kd = ps[1] == "x" ? 1 : (ps[1] == "y" ? 2 : 3)
                vinfo[nm] = (kd, a, c)
                if kd == 1
                    nR[] = max(nR[], a)
                else
                    nbR[] = max(nbR[], a)
                end
                TR[] = max(TR[], c + 1)
            end
        elseif length(ps) == 2 && ps[1] == "Tard"
            a2 = tryparse(Int, ps[2])
            if a2 !== nothing
                vinfo[nm] = (4, a2, 0)
                nbR[] = max(nbR[], a2)
            end
        end
    end
    n = nR[]; nb = nbR[]; T = TR[]
    rhs = Dict{String,Float64}()
    for cd in lr.original.constraint_data
        rhs[String(cd.name)] = Float64(cd.rhs)
    end
    p = zeros(Int, n); Nk = [Int[] for _ in 1:nb]; inbatch = falses(n)
    for (nm, v) in rhs
        startswith(nm, "c10_") || continue
        ps = split(nm, '_')
        length(ps) == 3 || continue
        k = tryparse(Int, ps[2]); i = tryparse(Int, ps[3])
        (k === nothing || i === nothing) && continue
        (1 <= k <= nb && 1 <= i <= n) || continue
        push!(Nk[k], i); p[i] = max(0, round(Int, v)); inbatch[i] = true
    end
    for k in 1:nb
        sort!(Nk[k]); unique!(Nk[k])
    end
    m1 = max(1, round(Int, get(rhs, "c7_0", 1.0)))
    m2 = max(1, round(Int, get(rhs, "c12_0", 1.0)))
    Omega = get(rhs, "c11_0", 1.0e18)
    b = zeros(nb); maxtau = fill(-1, nb); ct14 = ones(nb); r14 = zeros(nb)
    cy14 = [zeros(max(T, 1)) for _ in 1:nb]; pc7 = zeros(Int, n)
    n11 = "c11_$(T-1)"; n7 = "c7_$(T-1)"
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(model, F, S)
            nm = name(cref)
            is14 = startswith(nm, "c14_")
            (nm == n11 || nm == n7 || is14) || continue
            k14 = is14 ? tryparse(Int, nm[5:end]) : nothing
            fn = constraint_object(cref).func
            for (v, c) in fn.terms
                inf = get(vinfo, name(v), nothing)
                inf === nothing && continue
                if nm == n11
                    if inf[1] == 3
                        b[inf[2]] = c
                    elseif inf[1] == 2
                        maxtau[inf[2]] = max(maxtau[inf[2]], inf[3])
                    end
                elseif nm == n7
                    if inf[1] == 1
                        pc7[inf[2]] += 1
                    end
                elseif k14 !== nothing && 1 <= k14 <= nb
                    if inf[1] == 4
                        ct14[k14] = c
                    elseif inf[1] == 2 && inf[2] == k14
                        cy14[k14][inf[3]+1] = c
                    end
                end
            end
            if k14 !== nothing && 1 <= k14 <= nb
                r14[k14] = get(rhs, nm, 0.0)
            end
        end
    end
    rho = [maxtau[k] >= 0 ? (T - 1 - maxtau[k]) : T for k in 1:nb]
    for i in 1:n
        if !inbatch[i]
            p[i] = pc7[i]
        end
    end
    w = zeros(nb)
    try
        of = objective_function(model)
        for (v, c) in of.terms
            inf = get(vinfo, name(v), nothing)
            if inf !== nothing && inf[1] == 4
                w[inf[2]] += c
            end
        end
    catch
    end
    wr = [w[k] / max(rho[k], 1) for k in 1:nb]
    dd = [rho[k] - r14[k] for k in 1:nb]
    tardf(k, y) = ct14[k] != 0.0 ? max(0.0, (r14[k] - cy14[k][y+1]) / ct14[k]) : 0.0

    function decode(border::Vector{Int}, jord::Vector{Vector{Int}}, jit::Bool, seqmode::Bool)
        u1 = zeros(Int, T); u2 = zeros(Int, T); st = zeros(T)
        s = zeros(Int, n); ys = zeros(Int, nb)
        lastend = 0
        for k in border
            jobs = jord[k]; rk = rho[k]; bk = b[k]; nj = length(jobs)
            r = seqmode ? lastend : 0
            done = false
            while r <= T - 1
                tmp = copy(u1); ss = zeros(Int, nj)
                ok = true; f = T; C = 0
                for q in 1:nj
                    i = jobs[q]; pj = p[i]; t = r; found = -1
                    while t + pj <= T - 1
                        good = true
                        for u in t:(t + pj - 1)
                            if tmp[u+1] >= m1
                                good = false; t = u + 1; break
                            end
                        end
                        if good
                            found = t; break
                        end
                    end
                    if found < 0
                        ok = false; break
                    end
                    for u in found:(found + pj - 1); tmp[u+1] += 1; end
                    ss[q] = found; f = min(f, found); C = max(C, found + pj)
                end
                ok || break
                y = seqmode ? max(C, lastend) : C
                yf = -1
                while y <= T - 1
                    good = true
                    for u in y:min(y + rk - 1, T - 1)
                        if u2[u+1] >= m2
                            good = false; y = u + 1; break
                        end
                    end
                    if good
                        yf = y; break
                    end
                end
                yf < 0 && break
                if jit && nj > 0
                    tmp2 = copy(u1); ss2 = zeros(Int, nj); ok2 = true; f2 = T
                    for q in 1:nj
                        i = jobs[q]; pj = p[i]; t = yf - pj; found = -1
                        while t >= r
                            good = true
                            for u in (t + pj - 1):-1:t
                                if tmp2[u+1] >= m1
                                    good = false; t = u - pj; break
                                end
                            end
                            if good
                                found = t; break
                            end
                        end
                        if found < 0
                            ok2 = false; break
                        end
                        for u in found:(found + pj - 1); tmp2[u+1] += 1; end
                        ss2[q] = found; f2 = min(f2, found)
                    end
                    if ok2
                        tmp = tmp2; ss = ss2; f = f2
                    end
                end
                viol = -1
                if nj > 0
                    for u in f:min(yf + rk - 1, T - 1)
                        if st[u+1] + bk > Omega + 1e-7
                            viol = u
                        end
                    end
                end
                if viol >= 0
                    r = viol + 1
                    continue
                end
                u1 = tmp
                for u in yf:min(yf + rk - 1, T - 1); u2[u+1] += 1; end
                if nj > 0
                    for u in f:min(yf + rk - 1, T - 1); st[u+1] += bk; end
                end
                for q in 1:nj; s[jobs[q]] = ss[q]; end
                ys[k] = yf; lastend = yf + rk
                done = true
                break
            end
            done || return (false, Inf, s, ys)
        end
        for i in 1:n
            inbatch[i] && continue
            pj = p[i]; t = 0; found = -1
            while t <= T - 1
                good = true
                for u in t:min(t + pj - 1, T - 1)
                    if u1[u+1] >= m1
                        good = false; t = u + 1; break
                    end
                end
                if good
                    found = t; break
                end
            end
            found < 0 && return (false, Inf, s, ys)
            for u in found:min(found + pj - 1, T - 1); u1[u+1] += 1; end
            s[i] = found
        end
        obj = 0.0
        for k in 1:nb; obj += w[k] * tardf(k, ys[k]); end
        return (true, obj, s, ys)
    end

    function build(s::Vector{Int}, ys::Vector{Int})
        vars = Dict{String,Float64}()
        for nm in vnames; vars[nm] = 0.0; end
        for i in 1:n
            nm = "x_$(i)_$(s[i])"
            haskey(vars, nm) && (vars[nm] = 1.0)
        end
        for k in 1:nb
            nm = "y_$(k)_$(ys[k])"
            haskey(vars, nm) && (vars[nm] = 1.0)
            if !isempty(Nk[k])
                f = T
                for i in Nk[k]; f = min(f, s[i]); end
                for t in f:(T - 1)
                    nz = "z_$(k)_$(t)"
                    haskey(vars, nz) && (vars[nz] = 1.0)
                end
            end
            ntd = "Tard_$(k)"
            haskey(vars, ntd) && (vars[ntd] = tardf(k, ys[k]))
        end
        return vars
    end

    function keys_from(vars)
        jn = zeros(n); jd = zeros(n); yn = zeros(nb); yd = zeros(nb)
        for (nm, val) in vars
            val isa Real || continue
            v = Float64(val)
            v > 1e-9 || continue
            inf = get(vinfo, String(nm), nothing)
            inf === nothing && continue
            if inf[1] == 1
                jn[inf[2]] += v * inf[3]; jd[inf[2]] += v
            elseif inf[1] == 2
                yn[inf[2]] += v * inf[3]; yd[inf[2]] += v
            end
        end
        jk = [jd[i] > 1e-9 ? jn[i] / jd[i] : NaN for i in 1:n]
        yk = [yd[k] > 1e-9 ? yn[k] / yd[k] : NaN for k in 1:nb]
        return jk, yk
    end

    function fill_keys(jk0::Vector{Float64}, yk0::Vector{Float64})
        jk = copy(jk0); yk = copy(yk0)
        for k in 1:nb
            if isnan(yk[k])
                m = -1.0
                for i in Nk[k]
                    if !isnan(jk[i]); m = max(m, jk[i] + p[i]); end
                end
                yk[k] = m >= 0 ? m : Float64(T)
            end
        end
        for k in 1:nb
            for i in Nk[k]
                if isnan(jk[i]); jk[i] = max(0.0, yk[k] - p[i]); end
            end
        end
        for i in 1:n
            if isnan(jk[i]); jk[i] = Float64(T); end
        end
        fk = zeros(nb)
        for k in 1:nb
            if isempty(Nk[k])
                fk[k] = yk[k]
            else
                m = Inf
                for i in Nk[k]; m = min(m, jk[i]); end
                fk[k] = m
            end
        end
        return jk, yk, fk
    end

    bestR = Ref(Inf); bestS = Ref(zeros(Int, n)); bestY = Ref(zeros(Int, nb)); ndec = Ref(0)
    seen = Set{UInt64}()
    function try_order!(o::Vector{Int}, jk::Vector{Float64})
        jl = [sort(Nk[k]; by = i -> (jk[i], -p[i], i)) for k in 1:nb]
        jp = [sort(Nk[k]; by = i -> (-p[i], jk[i], i)) for k in 1:nb]
        for jord in (jl, jp), jit in (false, true)
            h = hash((o, jord, jit))
            h in seen && continue
            push!(seen, h)
            ok, obj, s, ys = decode(o, jord, jit, false)
            ndec[] += 1
            if ok && obj < bestR[] - 1e-12
                bestR[] = obj; bestS[] = s; bestY[] = ys
            end
        end
    end
    function lists_from!(jk0::Vector{Float64}, yk0::Vector{Float64})
        jk, yk, fk = fill_keys(jk0, yk0)
        o1 = sort(collect(1:nb); by = k -> (yk[k], fk[k], -wr[k], k))
        o2 = sort(collect(1:nb); by = k -> (fk[k], yk[k], -wr[k], k))
        try_order!(o1, jk); try_order!(o2, jk)
        return jk, yk
    end

    rel = lr.relaxed_data
    nrel = length(rel)
    relkind = zeros(Int, nrel); relt = zeros(Int, nrel)
    for idx in 1:nrel
        nm = String(rel[idx].name); ps = split(nm, '_')
        if length(ps) == 2
            t = tryparse(Int, ps[2])
            if t !== nothing && 0 <= t <= T - 1
                if ps[1] == "c11"
                    relkind[idx] = 11; relt[idx] = t
                elseif ps[1] == "c7"
                    relkind[idx] = 7; relt[idx] = t
                end
            end
        end
    end
    function lam_from(idxs, vals)
        l11 = zeros(T); l7 = zeros(T)
        for j in 1:min(length(idxs), length(vals))
            (idxs[j] isa Real && vals[j] isa Real) || continue
            q = Int(idxs[j])
            (1 <= q <= nrel) || continue
            v = abs(Float64(vals[j]))
            if relkind[q] == 11
                l11[relt[q]+1] += v
            elseif relkind[q] == 7
                l7[relt[q]+1] += v
            end
        end
        return l11, l7
    end
    function mult_lists!(l11::Vector{Float64}, l7::Vector{Float64}, jk0::Vector{Float64}, yk0::Vector{Float64})
        jk, yk, fk = fill_keys(jk0, yk0)
        cong = zeros(nb)
        for k in 1:nb
            ye = clamp(round(Int, yk[k]), 0, T - 1)
            fs = clamp(round(Int, fk[k]), 0, T - 1)
            c = 0.0
            if !isempty(Nk[k])
                for t in fs:min(ye + rho[k] - 1, T - 1)
                    c += l11[t+1] * b[k]
                end
            end
            for i in Nk[k]
                si = clamp(round(Int, jk[i]), 0, T - 1)
                for t in si:min(si + p[i] - 1, T - 1)
                    c += l7[t+1]
                end
            end
            cong[k] = c
        end
        cm = maximum(cong; init = 0.0)
        cn = cm > 1e-12 ? cong ./ cm : zeros(nb)
        wm = maximum(wr; init = 0.0)
        wn = wm > 1e-12 ? wr ./ wm : ones(nb)
        for beta in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0), sg in (1.0, -1.0)
            (beta == 0.0 && sg < 0.0) && continue
            sc = [-wn[k] + sg * beta * cn[k] for k in 1:nb]
            o = sort(collect(1:nb); by = k -> (sc[k], yk[k], k))
            try_order!(o, jk)
        end
        for theta in (0.25, 1.0), beta in (0.0, 0.5, 1.0)
            sc2 = [yk[k] / max(T, 1) - 0.2 * theta * wn[k] + 0.2 * beta * cn[k] for k in 1:nb]
            o = sort(collect(1:nb); by = k -> (sc2[k], k))
            try_order!(o, jk)
        end
    end

    jk_f = fill(NaN, n); yk_f = fill(NaN, nb)
    nits = 0
    try
        rv = get(raw_data, "variables", nothing)
        havef = false
        if rv isa AbstractDict
            jk_f, yk_f = keys_from(rv)
            lists_from!(jk_f, yk_f)
            havef = true
        end
        ap = get(raw_data, "aggregate_primal", nothing)
        ja = fill(NaN, n); ya = fill(NaN, nb); havea = false
        if ap isa AbstractDict
            av = get(ap, "variables", nothing)
            if av isa AbstractDict
                ja, ya = keys_from(av)
                lists_from!(ja, ya)
                havea = true
                if !havef
                    jk_f = ja; yk_f = ya
                end
            end
        end
        dv = get(raw_data, "dual_variables", nothing)
        if dv isa AbstractVector && length(dv) > 0
            l11, l7 = lam_from(collect(1:length(dv)), dv)
            mult_lists!(l11, l7, jk_f, yk_f)
            if havea && havef
                mult_lists!(l11, l7, ja, ya)
            end
        end
        its = get(raw_data, "iterates", nothing)
        if its isa AbstractVector
            for idx in length(its):-1:1
                time() > deadline && break
                it = its[idx]
                it isa AbstractDict || continue
                iv = get(it, "variables", nothing)
                iv isa AbstractDict || continue
                jk, yk = keys_from(iv)
                jk2, yk2 = lists_from!(jk, yk)
                nits += 1
                if nits <= 25
                    di = get(it, "dual_index", nothing); dvv = get(it, "dual_value", nothing)
                    if di isa AbstractVector && dvv isa AbstractVector && length(di) > 0
                        l11, l7 = lam_from(di, dvv)
                        mult_lists!(l11, l7, jk2, yk2)
                    end
                end
            end
        end
    catch
    end
    if !isfinite(bestR[])
        jk0, yk0, fk0 = fill_keys(jk_f, yk_f)
        oL = sort(collect(1:nb); by = k -> (yk0[k], k))
        oE = sort(collect(1:nb); by = k -> (dd[k], -wr[k], k))
        try_order!(oL, jk0)
        try_order!(oE, jk0)
        jpl = [sort(Nk[k]; by = i -> (-p[i], i)) for k in 1:nb]
        for o in (oL, oE)
            isfinite(bestR[]) && break
            ok, obj, s, ys = decode(o, jpl, false, true)
            if ok
                bestR[] = obj; bestS[] = s; bestY[] = ys
            end
        end
    end
    vars = build(bestS[], bestY[])
    diag = Dict{String,Any}("decodes" => ndec[], "iterates_used" => nits, "best_obj" => (isfinite(bestR[]) ? bestR[] : -1.0))
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    bval = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bval isa Real ? Float64(bval) : 30.0
    deadline = t_start + 0.7 * budget - 0.2
    fsvars = Dict{String,Float64}()
    for (kk, vv) in feasible_solution
        fsvars[String(kk)] = Float64(vv)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fsvars, "diagnostics" => Dict{String,Any}("improved" => false))
    try
        model = lr.original.model
        vnames = String[String(v) for v in lr.original.variable_names]
        vinfo = Dict{String,Tuple{Int,Int,Int}}()
        nR = Ref(0); nbR = Ref(0); TR = Ref(0)
        for nm in vnames
            ps = split(nm, '_')
            if length(ps) == 3 && (ps[1] == "x" || ps[1] == "y" || ps[1] == "z")
                a = tryparse(Int, ps[2]); c = tryparse(Int, ps[3])
                if a !== nothing && c !== nothing
                    kd = ps[1] == "x" ? 1 : (ps[1] == "y" ? 2 : 3)
                    vinfo[nm] = (kd, a, c)
                    if kd == 1
                        nR[] = max(nR[], a)
                    else
                        nbR[] = max(nbR[], a)
                    end
                    TR[] = max(TR[], c + 1)
                end
            elseif length(ps) == 2 && ps[1] == "Tard"
                a2 = tryparse(Int, ps[2])
                if a2 !== nothing
                    vinfo[nm] = (4, a2, 0)
                    nbR[] = max(nbR[], a2)
                end
            end
        end
        n = nR[]; nb = nbR[]; T = TR[]
        rhs = Dict{String,Float64}()
        for cd in lr.original.constraint_data
            rhs[String(cd.name)] = Float64(cd.rhs)
        end
        p = zeros(Int, n); Nk = [Int[] for _ in 1:nb]; inbatch = falses(n)
        for (nm, v) in rhs
            startswith(nm, "c10_") || continue
            ps = split(nm, '_')
            length(ps) == 3 || continue
            k = tryparse(Int, ps[2]); i = tryparse(Int, ps[3])
            (k === nothing || i === nothing) && continue
            (1 <= k <= nb && 1 <= i <= n) || continue
            push!(Nk[k], i); p[i] = max(0, round(Int, v)); inbatch[i] = true
        end
        for k in 1:nb
            sort!(Nk[k]); unique!(Nk[k])
        end
        m1 = max(1, round(Int, get(rhs, "c7_0", 1.0)))
        m2 = max(1, round(Int, get(rhs, "c12_0", 1.0)))
        Omega = get(rhs, "c11_0", 1.0e18)
        b = zeros(nb); maxtau = fill(-1, nb); ct14 = ones(nb); r14 = zeros(nb)
        cy14 = [zeros(max(T, 1)) for _ in 1:nb]; pc7 = zeros(Int, n)
        n11 = "c11_$(T-1)"; n7 = "c7_$(T-1)"
        for (F, S) in list_of_constraint_types(model)
            F <: GenericAffExpr || continue
            for cref in all_constraints(model, F, S)
                nm = name(cref)
                is14 = startswith(nm, "c14_")
                (nm == n11 || nm == n7 || is14) || continue
                k14 = is14 ? tryparse(Int, nm[5:end]) : nothing
                fn = constraint_object(cref).func
                for (v, c) in fn.terms
                    inf = get(vinfo, name(v), nothing)
                    inf === nothing && continue
                    if nm == n11
                        if inf[1] == 3
                            b[inf[2]] = c
                        elseif inf[1] == 2
                            maxtau[inf[2]] = max(maxtau[inf[2]], inf[3])
                        end
                    elseif nm == n7
                        if inf[1] == 1
                            pc7[inf[2]] += 1
                        end
                    elseif k14 !== nothing && 1 <= k14 <= nb
                        if inf[1] == 4
                            ct14[k14] = c
                        elseif inf[1] == 2 && inf[2] == k14
                            cy14[k14][inf[3]+1] = c
                        end
                    end
                end
                if k14 !== nothing && 1 <= k14 <= nb
                    r14[k14] = get(rhs, nm, 0.0)
                end
            end
        end
        rho = [maxtau[k] >= 0 ? (T - 1 - maxtau[k]) : T for k in 1:nb]
        for i in 1:n
            if !inbatch[i]
                p[i] = pc7[i]
            end
        end
        w = zeros(nb)
        try
            of = objective_function(model)
            for (v, c) in of.terms
                inf = get(vinfo, name(v), nothing)
                if inf !== nothing && inf[1] == 4
                    w[inf[2]] += c
                end
            end
        catch
        end
        wr = [w[k] / max(rho[k], 1) for k in 1:nb]
        tardf(k, y) = ct14[k] != 0.0 ? max(0.0, (r14[k] - cy14[k][y+1]) / ct14[k]) : 0.0

        function decode(border::Vector{Int}, jord::Vector{Vector{Int}}, jit::Bool, seqmode::Bool)
            u1 = zeros(Int, T); u2 = zeros(Int, T); st = zeros(T)
            s = zeros(Int, n); ys = zeros(Int, nb)
            lastend = 0
            for k in border
                jobs = jord[k]; rk = rho[k]; bk = b[k]; nj = length(jobs)
                r = seqmode ? lastend : 0
                done = false
                while r <= T - 1
                    tmp = copy(u1); ss = zeros(Int, nj)
                    ok = true; f = T; C = 0
                    for q in 1:nj
                        i = jobs[q]; pj = p[i]; t = r; found = -1
                        while t + pj <= T - 1
                            good = true
                            for u in t:(t + pj - 1)
                                if tmp[u+1] >= m1
                                    good = false; t = u + 1; break
                                end
                            end
                            if good
                                found = t; break
                            end
                        end
                        if found < 0
                            ok = false; break
                        end
                        for u in found:(found + pj - 1); tmp[u+1] += 1; end
                        ss[q] = found; f = min(f, found); C = max(C, found + pj)
                    end
                    ok || break
                    y = seqmode ? max(C, lastend) : C
                    yf = -1
                    while y <= T - 1
                        good = true
                        for u in y:min(y + rk - 1, T - 1)
                            if u2[u+1] >= m2
                                good = false; y = u + 1; break
                            end
                        end
                        if good
                            yf = y; break
                        end
                    end
                    yf < 0 && break
                    if jit && nj > 0
                        tmp2 = copy(u1); ss2 = zeros(Int, nj); ok2 = true; f2 = T
                        for q in 1:nj
                            i = jobs[q]; pj = p[i]; t = yf - pj; found = -1
                            while t >= r
                                good = true
                                for u in (t + pj - 1):-1:t
                                    if tmp2[u+1] >= m1
                                        good = false; t = u - pj; break
                                    end
                                end
                                if good
                                    found = t; break
                                end
                            end
                            if found < 0
                                ok2 = false; break
                            end
                            for u in found:(found + pj - 1); tmp2[u+1] += 1; end
                            ss2[q] = found; f2 = min(f2, found)
                        end
                        if ok2
                            tmp = tmp2; ss = ss2; f = f2
                        end
                    end
                    viol = -1
                    if nj > 0
                        for u in f:min(yf + rk - 1, T - 1)
                            if st[u+1] + bk > Omega + 1e-7
                                viol = u
                            end
                        end
                    end
                    if viol >= 0
                        r = viol + 1
                        continue
                    end
                    u1 = tmp
                    for u in yf:min(yf + rk - 1, T - 1); u2[u+1] += 1; end
                    if nj > 0
                        for u in f:min(yf + rk - 1, T - 1); st[u+1] += bk; end
                    end
                    for q in 1:nj; s[jobs[q]] = ss[q]; end
                    ys[k] = yf; lastend = yf + rk
                    done = true
                    break
                end
                done || return (false, Inf, s, ys)
            end
            for i in 1:n
                inbatch[i] && continue
                pj = p[i]; t = 0; found = -1
                while t <= T - 1
                    good = true
                    for u in t:min(t + pj - 1, T - 1)
                        if u1[u+1] >= m1
                            good = false; t = u + 1; break
                        end
                    end
                    if good
                        found = t; break
                    end
                end
                found < 0 && return (false, Inf, s, ys)
                for u in found:min(found + pj - 1, T - 1); u1[u+1] += 1; end
                s[i] = found
            end
            obj = 0.0
            for k in 1:nb; obj += w[k] * tardf(k, ys[k]); end
            return (true, obj, s, ys)
        end

        function build(s::Vector{Int}, ys::Vector{Int})
            vars = Dict{String,Float64}()
            for nm in vnames; vars[nm] = 0.0; end
            for i in 1:n
                nm = "x_$(i)_$(s[i])"
                haskey(vars, nm) && (vars[nm] = 1.0)
            end
            for k in 1:nb
                nm = "y_$(k)_$(ys[k])"
                haskey(vars, nm) && (vars[nm] = 1.0)
                if !isempty(Nk[k])
                    f = T
                    for i in Nk[k]; f = min(f, s[i]); end
                    for t in f:(T - 1)
                        nz = "z_$(k)_$(t)"
                        haskey(vars, nz) && (vars[nz] = 1.0)
                    end
                end
                ntd = "Tard_$(k)"
                haskey(vars, ntd) && (vars[ntd] = tardf(k, ys[k]))
            end
            return vars
        end

        function keys_from(vars)
            jn = zeros(n); jd = zeros(n); yn = zeros(nb); yd = zeros(nb)
            for (nm, val) in vars
                val isa Real || continue
                v = Float64(val)
                v > 1e-9 || continue
                inf = get(vinfo, String(nm), nothing)
                inf === nothing && continue
                if inf[1] == 1
                    jn[inf[2]] += v * inf[3]; jd[inf[2]] += v
                elseif inf[1] == 2
                    yn[inf[2]] += v * inf[3]; yd[inf[2]] += v
                end
            end
            jk = [jd[i] > 1e-9 ? jn[i] / jd[i] : NaN for i in 1:n]
            yk = [yd[k] > 1e-9 ? yn[k] / yd[k] : NaN for k in 1:nb]
            return jk, yk
        end

        function fill_keys(jk0::Vector{Float64}, yk0::Vector{Float64})
            jk = copy(jk0); yk = copy(yk0)
            for k in 1:nb
                if isnan(yk[k])
                    m = -1.0
                    for i in Nk[k]
                        if !isnan(jk[i]); m = max(m, jk[i] + p[i]); end
                    end
                    yk[k] = m >= 0 ? m : Float64(T)
                end
            end
            for k in 1:nb
                for i in Nk[k]
                    if isnan(jk[i]); jk[i] = max(0.0, yk[k] - p[i]); end
                end
            end
            for i in 1:n
                if isnan(jk[i]); jk[i] = Float64(T); end
            end
            fk = zeros(nb)
            for k in 1:nb
                if isempty(Nk[k])
                    fk[k] = yk[k]
                else
                    m = Inf
                    for i in Nk[k]; m = min(m, jk[i]); end
                    fk[k] = m
                end
            end
            return jk, yk, fk
        end

        function compact(s0c::Vector{Int}, y0c::Vector{Int})
            s = copy(s0c); ys = copy(y0c)
            u1 = zeros(Int, T); u2 = zeros(Int, T); st = zeros(T)
            for i in 1:n
                for u in s[i]:min(s[i] + p[i] - 1, T - 1); u1[u+1] += 1; end
            end
            fb = fill(T, nb)
            for k in 1:nb
                for u in ys[k]:min(ys[k] + rho[k] - 1, T - 1); u2[u+1] += 1; end
                if !isempty(Nk[k])
                    f = T
                    for i in Nk[k]; f = min(f, s[i]); end
                    fb[k] = f
                    for u in f:min(ys[k] + rho[k] - 1, T - 1); st[u+1] += b[k]; end
                end
            end
            for rd in 1:30
                changed = false
                ordk = sort(collect(1:nb); by = k -> (ys[k], k))
                for k in ordk
                    jobs = Nk[k]; rk = rho[k]
                    C = 0
                    for i in jobs; C = max(C, s[i] + p[i]); end
                    if !isempty(jobs)
                        for i in jobs
                            (s[i] + p[i] == C && p[i] > 0) || continue
                            si = s[i]; pj = p[i]
                            for u in si:(si + pj - 1); u1[u+1] -= 1; end
                            nt = si
                            for t in 0:(si - 1)
                                good = true
                                for u in t:(t + pj - 1)
                                    if u1[u+1] >= m1
                                        good = false; break
                                    end
                                end
                                if good && t < fb[k]
                                    for u in t:(fb[k] - 1)
                                        if st[u+1] + b[k] > Omega + 1e-7
                                            good = false; break
                                        end
                                    end
                                end
                                if good
                                    nt = t; break
                                end
                            end
                            for u in nt:(nt + pj - 1); u1[u+1] += 1; end
                            if nt < fb[k]
                                for u in nt:(fb[k] - 1); st[u+1] += b[k]; end
                                fb[k] = nt
                            end
                            s[i] = nt
                        end
                        C = 0
                        for i in jobs; C = max(C, s[i] + p[i]); end
                    end
                    yk = ys[k]
                    for u in yk:min(yk + rk - 1, T - 1); u2[u+1] -= 1; end
                    ny = yk
                    for t in C:(yk - 1)
                        good = true
                        for u in t:min(t + rk - 1, T - 1)
                            if u2[u+1] >= m2
                                good = false; break
                            end
                        end
                        if good
                            ny = t; break
                        end
                    end
                    for u in ny:min(ny + rk - 1, T - 1); u2[u+1] += 1; end
                    if ny < yk
                        if !isempty(jobs)
                            for u in (ny + rk):min(yk + rk - 1, T - 1); st[u+1] -= b[k]; end
                        end
                        ys[k] = ny; changed = true
                    end
                end
                for k in 1:nb
                    jobs = Nk[k]
                    isempty(jobs) && continue
                    for i in sort(jobs; by = j -> (-s[j], j))
                        si = s[i]; pj = p[i]
                        pj > 0 || continue
                        for u in si:(si + pj - 1); u1[u+1] -= 1; end
                        nt = si
                        for t in (ys[k] - pj):-1:(si + 1)
                            good = true
                            for u in t:(t + pj - 1)
                                if u1[u+1] >= m1
                                    good = false; break
                                end
                            end
                            if good
                                nt = t; break
                            end
                        end
                        for u in nt:(nt + pj - 1); u1[u+1] += 1; end
                        s[i] = nt
                    end
                    f = T
                    for i in jobs; f = min(f, s[i]); end
                    if f > fb[k]
                        for u in fb[k]:(f - 1); st[u+1] -= b[k]; end
                        fb[k] = f
                    end
                end
                changed || break
            end
            return s, ys
        end

        s0 = zeros(Int, n); y0 = zeros(Int, nb)
        for (nm, v) in fsvars
            v > 0.5 || continue
            inf = get(vinfo, nm, nothing)
            inf === nothing && continue
            if inf[1] == 1
                s0[inf[2]] = inf[3]
            elseif inf[1] == 2
                y0[inf[2]] = inf[3]
            end
        end
        fs_obj = sum((w[k] * get(fsvars, "Tard_$(k)", 0.0) for k in 1:nb); init = 0.0)
        bestObj = Ref(fs_obj); bestS = Ref(copy(s0)); bestY = Ref(copy(y0)); bestDec = Ref(Inf)

        function consider!(s::Vector{Int}, ys::Vector{Int})
            cs, cy = compact(s, ys)
            obj = 0.0
            for k in 1:nb; obj += w[k] * tardf(k, cy[k]); end
            if obj < bestObj[] - 1e-9
                bestObj[] = obj; bestS[] = cs; bestY[] = cy
            end
        end
        function evalsol(bor::Vector{Int}, jo::Vector{Vector{Int}}, jt::Bool)
            ok, obj, s, ys = decode(bor, jo, jt, false)
            sc = ok ? obj + 1e-6 * sum(ys) : Inf
            if ok && obj < bestDec[] - 1e-9
                bestDec[] = obj
                consider!(s, ys)
            end
            return (ok, obj, s, ys, sc)
        end
        rv = get(raw_data, "variables", nothing)
        jkL = rv isa AbstractDict ? fill_keys(keys_from(rv)...)[1] : Float64.(s0)
        jlr = [sort(Nk[k]; by = i -> (jkL[i], -p[i], i)) for k in 1:nb]
        jlpt = [sort(Nk[k]; by = i -> (-p[i], jkL[i], i)) for k in 1:nb]
        pool = Vector{Tuple{Float64,Vector{Int},Vector{Vector{Int}},Bool}}()
        seen = Set{UInt64}()
        function add_order!(o::Vector{Int}, jk::Vector{Float64})
            jl = [sort(Nk[k]; by = i -> (jk[i], -p[i], i)) for k in 1:nb]
            jp = [sort(Nk[k]; by = i -> (-p[i], jk[i], i)) for k in 1:nb]
            for jord in (jl, jp), jit in (false, true)
                h = hash((o, jord, jit))
                h in seen && continue
                push!(seen, h)
                r = evalsol(o, jord, jit)
                r[1] && push!(pool, (r[5], o, jord, jit))
            end
        end
        function lists_pool!(jk0::Vector{Float64}, yk0::Vector{Float64})
            jk, yk, fk = fill_keys(jk0, yk0)
            o1 = sort(collect(1:nb); by = k -> (yk[k], fk[k], -wr[k], k))
            o2 = sort(collect(1:nb); by = k -> (fk[k], yk[k], -wr[k], k))
            add_order!(o1, jk); add_order!(o2, jk)
        end
        function descent(bor::Vector{Int}, jo::Vector{Vector{Int}}, jt::Bool, sc::Float64)
            cb = bor; cj = jo; cjt = jt; csc = sc
            improved = true
            while improved && time() < deadline
                improved = false
                for a in 1:nb
                    for c in 1:nb
                        a == c && continue
                        nbr = copy(cb); xx = nbr[a]; deleteat!(nbr, a); insert!(nbr, c, xx)
                        r = evalsol(nbr, cj, cjt)
                        if r[1] && r[5] < csc - 1e-12
                            cb = nbr; csc = r[5]; improved = true; break
                        end
                    end
                    improved && break
                    time() > deadline && break
                end
                if !improved
                    for k in 1:nb
                        length(cj[k]) >= 2 || continue
                        alt = cj[k] == jlr[k] ? jlpt[k] : jlr[k]
                        alt == cj[k] && continue
                        nj = copy(cj); nj[k] = alt
                        r = evalsol(cb, nj, cjt)
                        if r[1] && r[5] < csc - 1e-12
                            cj = nj; csc = r[5]; improved = true; break
                        end
                    end
                end
                if !improved
                    r = evalsol(cb, cj, !cjt)
                    if r[1] && r[5] < csc - 1e-12
                        cjt = !cjt; csc = r[5]; improved = true
                    end
                end
            end
            return (cb, cj, cjt, csc)
        end

        consider!(s0, y0)
        lists_pool!(Float64.(s0), Float64.(y0))
        if rv isa AbstractDict
            lists_pool!(keys_from(rv)...)
        end
        ap = get(raw_data, "aggregate_primal", nothing)
        if ap isa AbstractDict
            av = get(ap, "variables", nothing)
            if av isa AbstractDict
                lists_pool!(keys_from(av)...)
            end
        end
        its = get(raw_data, "iterates", nothing)
        if its isa AbstractVector
            cnt = 0
            for idx in length(its):-1:1
                (cnt >= 40 || time() > t_start + 0.25 * budget) && break
                it = its[idx]
                it isa AbstractDict || continue
                iv = get(it, "variables", nothing)
                iv isa AbstractDict || continue
                lists_pool!(keys_from(iv)...)
                cnt += 1
            end
        end
        sort!(pool; by = e -> e[1])
        cur = Vector{Tuple{Vector{Int},Vector{Vector{Int}},Bool,Float64}}()
        chosen = Set{UInt64}()
        for e in pool
            length(cur) >= 3 && break
            hb = hash(e[2])
            hb in chosen && continue
            push!(chosen, hb)
            push!(cur, (e[2], e[3], e[4], e[1]))
        end
        if length(cur) < 3
            for e in pool
                length(cur) >= 3 && break
                any(q -> q[2] == e[2] && q[3] == e[3] && q[3] == e[3] && q[4] == e[4], cur) && continue
                push!(cur, (e[2], e[3], e[4], e[1]))
            end
        end
        rngs = Ref(UInt64(0x2545f4914f6cdd1d))
        function rnd(m::Int)
            rngs[] = rngs[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
            return Int((rngs[] >> 33) % UInt64(max(m, 1))) + 1
        end
        for q in 1:length(cur)
            time() > deadline && break
            cb, cj, cjt, csc = cur[q]
            cur[q] = descent(cb, cj, cjt, csc)
        end
        iter = 0
        while time() < deadline && bestObj[] > 1e-9 && !isempty(cur) && nb >= 1
            iter += 1
            q = (iter - 1) % length(cur) + 1
            cb, cj, cjt, csc = cur[q]
            nbor = copy(cb); njord = cj; njit = cjt
            nmv = rnd(2)
            for _ in 1:nmv
                mt = rnd(5)
                if mt == 1 && nb >= 2
                    a = rnd(nb); c = rnd(nb)
                    xx = nbor[a]; deleteat!(nbor, a); insert!(nbor, c, xx)
                elseif mt == 2 && nb >= 2
                    a = rnd(nb); c = rnd(nb)
                    if a > c
                        a, c = c, a
                    end
                    reverse!(nbor, a, c)
                elseif mt == 3
                    k = rnd(nb); L = length(njord[k])
                    if L >= 2
                        njord = copy(njord); vv = copy(njord[k])
                        a = rnd(L); c = rnd(L)
                        vv[a], vv[c] = vv[c], vv[a]
                        njord[k] = vv
                    end
                elseif mt == 4
                    k = rnd(nb)
                    njord = copy(njord)
                    njord[k] = (njord[k] == jlr[k]) ? jlpt[k] : jlr[k]
                else
                    njit = !njit
                end
            end
            r = evalsol(nbor, njord, njit)
            r[1] || continue
            res = descent(nbor, njord, njit, r[5])
            if res[4] <= csc + 1e-12
                cur[q] = res
            end
        end
        if bestObj[] < fs_obj - 1e-9
            vars = build(bestS[], bestY[])
            diag = Dict{String,Any}("improved" => true, "obj" => bestObj[], "start_obj" => fs_obj, "iters" => iter, "pool" => length(pool))
            return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
        end
        return fallback
    catch
        return fallback
    end
end