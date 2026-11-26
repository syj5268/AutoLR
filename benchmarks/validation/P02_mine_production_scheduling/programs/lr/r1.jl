function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    bcfg = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bcfg isa Number ? Float64(bcfg) : 30.0
    model = lr.original.model
    vnames = lr.original.variable_names
    parsed = Dict{String,NTuple{3,Int}}()
    for nm in vnames
        sp = split(String(nm), "_")
        if length(sp) == 4 && sp[1] == "b"
            pa = tryparse(Int, sp[2]); pb = tryparse(Int, sp[3]); pc = tryparse(Int, sp[4])
            if pa !== nothing && pb !== nothing && pc !== nothing && pa >= 0 && pb >= 1 && pc >= 0
                parsed[String(nm)] = (pa + 1, pb, pc + 1)
            end
        end
    end
    N = isempty(parsed) ? 0 : maximum(q3[1] for q3 in values(parsed))
    T = isempty(parsed) ? 0 : maximum(q3[2] for q3 in values(parsed))
    D = isempty(parsed) ? 0 : maximum(q3[3] for q3 in values(parsed))
    if N == 0 || T == 0
        return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(a) => 0.0 for a in vnames), "diagnostics" => Dict{String,Any}())
    end
    kname = Dict{NTuple{3,Int},String}()
    for (nm, kk) in parsed
        kname[kk] = nm
    end
    sgn = lr.original.objective_sense == :Max ? 1.0 : -1.0
    V = zeros(N, T, D)
    for (v, c) in objective_function(model).terms
        kk = get(parsed, name(v), nothing)
        kk === nothing && continue
        V[kk[1], kk[2], kk[3]] += sgn * Float64(c)
    end
    W = zeros(N, T); Q = zeros(N, T); G = zeros(N, T)
    Mcap = fill(Inf, T); Pcap = fill(Inf, T); Grhs = fill(-Inf, T)
    millr = Ref(1)
    predset = [Set{Int}() for _ in 1:N]
    for (F, S) in list_of_constraint_types(model)
        F == AffExpr || continue
        for cref in all_constraints(model, F, S)
            cn = name(cref)
            isc6 = startswith(cn, "c6_l")
            isc2 = startswith(cn, "c2_t"); isc3 = startswith(cn, "c3_t"); isc4 = startswith(cn, "c4_t")
            (isc6 || isc2 || isc3 || isc4) || continue
            co = constraint_object(cref)
            st = co.set
            if isc6
                pos = Int[]; neg = Int[]
                for (v, c) in co.func.terms
                    kk = get(parsed, name(v), nothing)
                    kk === nothing && continue
                    if c > 0
                        push!(pos, kk[1])
                    elseif c < 0
                        push!(neg, kk[1])
                    end
                end
                for l in pos, y in neg
                    y != l && push!(predset[l], y)
                end
                continue
            end
            tt = tryparse(Int, cn[5:end])
            (tt === nothing || tt < 1 || tt > T) && continue
            if isc4
                hasproperty(st, :upper) && (Mcap[tt] = min(Mcap[tt], Float64(st.upper)))
                for (v, c) in co.func.terms
                    kk = get(parsed, name(v), nothing)
                    kk === nothing && continue
                    W[kk[1], tt] = max(W[kk[1], tt], Float64(c))
                end
            elseif isc3
                hasproperty(st, :upper) && (Pcap[tt] = min(Pcap[tt], Float64(st.upper)))
                for (v, c) in co.func.terms
                    kk = get(parsed, name(v), nothing)
                    kk === nothing && continue
                    Q[kk[1], tt] = max(Q[kk[1], tt], Float64(c))
                    millr[] = kk[3]
                end
            else
                s2 = 1.0
                if hasproperty(st, :lower)
                    Grhs[tt] = Float64(st.lower)
                elseif hasproperty(st, :upper)
                    Grhs[tt] = -Float64(st.upper); s2 = -1.0
                else
                    continue
                end
                for (v, c) in co.func.terms
                    kk = get(parsed, name(v), nothing)
                    kk === nothing && continue
                    G[kk[1], tt] += s2 * Float64(c)
                end
            end
        end
    end
    mill = millr[]
    preds = [sort!(collect(predset[n])) for n in 1:N]
    succs = [Int[] for _ in 1:N]
    for n in 1:N, y in preds[n]
        push!(succs[y], n)
    end
    Wmax = [maximum(W[n, :]) for n in 1:N]
    Vw = fill(-1e15, N, T); wdest = fill(mill, N, T)
    for n in 1:N, t in 1:T, d in 1:D
        d == mill && continue
        if V[n, t, d] > Vw[n, t]
            Vw[n, t] = V[n, t, d]; wdest[n, t] = d
        end
    end
    lam2 = zeros(T); lam3 = zeros(T); lam4 = zeros(T)
    hasdual = false
    duals = get(raw_data, "dual_variables", nothing)
    rd = lr.relaxed_data
    if duals isa AbstractVector
        for i in 1:min(length(duals), length(rd))
            dv = duals[i]
            dv isa Number || continue
            cn = string(rd[i].name)
            length(cn) < 5 && continue
            tt = tryparse(Int, cn[5:end])
            (tt === nothing || tt < 1 || tt > T) && continue
            val = abs(Float64(dv))
            isfinite(val) || continue
            if startswith(cn, "c2_t")
                lam2[tt] = val
            elseif startswith(cn, "c3_t")
                lam3[tt] = val
            elseif startswith(cn, "c4_t")
                lam4[tt] = val
            else
                continue
            end
            val > 0 && (hasdual = true)
        end
    end
    tLR = zeros(Int, N)
    rv = get(raw_data, "variables", nothing)
    if rv isa AbstractDict
        for (nm, x) in rv
            x isa Number || continue
            Float64(x) > 0.5 || continue
            kk = get(parsed, string(nm), nothing)
            kk === nothing && continue
            tLR[kk[1]] = kk[2]
        end
    end
    aggX = zeros(N, T)
    aggok = false
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        av = get(ap, "variables", nothing)
        if av isa AbstractDict
            for (nm, x) in av
                x isa Number || continue
                kk = get(parsed, string(nm), nothing)
                kk === nothing && continue
                xf = Float64(x)
                isfinite(xf) || continue
                aggX[kk[1], kk[2]] += xf
                xf > 0 && (aggok = true)
            end
        end
    end
    tAgg = zeros(N); aggS = zeros(N, T)
    for n in 1:N
        sw = 0.0; st_ = 0.0
        for t in 1:T
            sw += aggX[n, t]; st_ += t * aggX[n, t]
        end
        if sw > 1e-9
            tAgg[n] = st_ / sw
            for t in 1:T
                aggS[n, t] = aggX[n, t] / sw
            end
        end
    end
    indeg = [length(preds[n]) for n in 1:N]
    topo = [n for n in 1:N if indeg[n] == 0]
    hd = 1
    while hd <= length(topo)
        n = topo[hd]; hd += 1
        for s in succs[n]
            indeg[s] -= 1
            indeg[s] == 0 && push!(topo, s)
        end
    end
    if length(topo) < N
        seenb = falses(N)
        for n in topo
            seenb[n] = true
        end
        for n in 1:N
            seenb[n] || push!(topo, n)
        end
    end
    desc = zeros(N)
    for i in length(topo):-1:1
        n = topo[i]
        s = 0.0
        for c in succs[n]
            s += 1.0 + desc[c]
        end
        desc[n] = min(s, Float64(N))
    end
    futcap = zeros(T)
    for t in (T - 1):-1:1
        futcap[t] = futcap[t + 1] + Mcap[t + 1]
    end
    wbar = sum(Wmax) / N
    function adjA(l2::Vector{Float64}, l3::Vector{Float64}, l4::Vector{Float64})
        A = zeros(N, T)
        for n in 1:N, t in 1:T
            mv = V[n, t, mill] - l3[t] * Q[n, t] + l2[t] * G[n, t]
            A[n, t] = max(Vw[n, t], mv) - l4[t] * W[n, t]
        end
        return A
    end
    function closure_pref(A::Matrix{Float64})
        pr = zeros(N)
        for n in 1:N
            bt = 1; bv2 = A[n, 1]
            for t in 2:T
                if A[n, t] > bv2 + 1e-12
                    bv2 = A[n, t]; bt = t
                end
            end
            pr[n] = bt
        end
        for i in length(topo):-1:1
            n = topo[i]
            for s in succs[n]
                pr[s] < pr[n] && (pr[n] = pr[s])
            end
        end
        return pr
    end
    function make_pref(mode::Int, A::Matrix{Float64})
        pr = closure_pref(A)
        for n in 1:N
            a = tLR[n] > 0 ? Float64(tLR[n]) : 0.0
            g = tAgg[n]
            if mode == 0
                if a > 0
                    pr[n] = a
                elseif g > 0
                    pr[n] = g
                end
            elseif mode == 1
                if g > 0
                    pr[n] = g
                elseif a > 0
                    pr[n] = a
                end
            elseif mode == 3
                if a > 0 && g > 0
                    pr[n] = 0.5 * (a + g)
                elseif a > 0
                    pr[n] = a
                elseif g > 0
                    pr[n] = g
                end
            end
        end
        return pr
    end
    function build(A::Matrix{Float64}, pref::Vector{Float64}, margin::Float64, fillmax::Bool, packmode::Int)
        Af = fill(-Inf, N, T)
        for n in 1:N
            mx = -Inf
            for t in T:-1:1
                Af[n, t] = mx
                mx = max(mx, A[n, t])
            end
        end
        per = zeros(Int, N)
        npd = [length(preds[n]) for n in 1:N]
        avail = [n for n in 1:N if npd[n] == 0]
        tonU = sum(Wmax)
        for t in 1:T
            load = 0.0
            need = t < T ? tonU - futcap[t] + margin * (T - t) : Inf
            while !isempty(avail)
                bi = 0; bk = -Inf
                forced = fillmax || load < need - 1e-9
                for i in eachindex(avail)
                    nn = avail[i]
                    w = W[nn, t]
                    load + w > Mcap[t] + 1e-9 && continue
                    gain = t < T ? A[nn, t] - Af[nn, t] : 0.0
                    key = -Inf
                    if pref[nn] <= t + 1e-9
                        key = 3e12 + gain
                    elseif gain > 0
                        key = 2e12 + gain
                    elseif forced
                        if packmode == 1
                            key = 1e12 + 1e3 * w + 1e-3 * gain
                        elseif packmode == 2
                            key = 1e12 + 1e3 * desc[nn] + 1e-3 * gain
                        else
                            key = 1e12 + gain
                        end
                    end
                    if key > bk
                        bk = key; bi = i
                    end
                end
                bi == 0 && break
                n = avail[bi]
                deleteat!(avail, bi)
                per[n] = t; load += W[n, t]; tonU -= Wmax[n]
                for s in succs[n]
                    npd[s] -= 1
                    npd[s] == 0 && push!(avail, s)
                end
            end
        end
        any(==(0), per) && return nothing
        return per
    end
    function dest_opt(lst::Vector{Int}, t::Int)
        k = length(lst)
        x = falses(k)
        gm = zeros(k)
        base = 0.0
        for i in 1:k
            n = lst[i]
            base += Vw[n, t]
            gm[i] = V[n, t, mill] - Vw[n, t]
        end
        P = Pcap[t]; R = Grhs[t]
        cand = [i for i in 1:k if gm[i] > 1e-12]
        sort!(cand, by = i -> -gm[i] / max(Q[lst[i], t], 1e-6))
        cap = 0.0; gr = 0.0
        for i in cand
            q = Q[lst[i], t]
            if cap + q <= P + 1e-9
                x[i] = true; cap += q; gr += G[lst[i], t]
            end
        end
        while gr < R - 1e-9
            wi = 0; wv = Inf
            for i in 1:k
                if x[i] && G[lst[i], t] < 0
                    r = gm[i] / (-G[lst[i], t])
                    if r < wv
                        wv = r; wi = i
                    end
                end
            end
            wi == 0 && break
            x[wi] = false; cap -= Q[lst[wi], t]; gr -= G[lst[wi], t]
        end
        if gr < R - 1e-9
            fill!(x, false); cap = 0.0; gr = 0.0
        end
        for i in cand
            x[i] && continue
            q = Q[lst[i], t]; g = G[lst[i], t]
            if cap + q <= P + 1e-9 && gr + g >= R - 1e-9
                x[i] = true; cap += q; gr += g
            end
        end
        it = 0
        while it < 30
            it += 1
            bd = 1e-9; bi = 0; bj = 0
            for j in cand
                x[j] && continue
                qj = Q[lst[j], t]; gj = G[lst[j], t]
                if gm[j] > bd && cap + qj <= P + 1e-9 && gr + gj >= R - 1e-9
                    bd = gm[j]; bi = 0; bj = j
                end
                for i in 1:k
                    x[i] || continue
                    dd = gm[j] - gm[i]
                    dd > bd || continue
                    if cap - Q[lst[i], t] + qj <= P + 1e-9 && gr - G[lst[i], t] + gj >= R - 1e-9
                        bd = dd; bi = i; bj = j
                    end
                end
            end
            bj == 0 && break
            if bi > 0
                x[bi] = false; cap -= Q[lst[bi], t]; gr -= G[lst[bi], t]
            end
            x[bj] = true; cap += Q[lst[bj], t]; gr += G[lst[bj], t]
        end
        c0 = 0.0; g0 = 0.0; gv0 = 0.0
        for i in 1:k
            if x[i]
                c0 += Q[lst[i], t]; g0 += G[lst[i], t]; gv0 += gm[i]
            end
        end
        c2l = [i for i in 1:k if (gm[i] > 1e-12 || G[lst[i], t] > 1e-12) && Q[lst[i], t] <= P + 1e-9]
        mm = length(c2l)
        if mm > 0 && mm <= 26
            sort!(c2l, by = i -> -gm[i] / max(Q[lst[i], t], 1e-6))
            gmo = [gm[i] for i in c2l]; qo = [Q[lst[i], t] for i in c2l]; go = [G[lst[i], t] for i in c2l]
            bestv = Ref((c0 <= P + 1e-9 && g0 >= R - 1e-9) ? gv0 : -Inf)
            bestsel = falses(mm); sel = falses(mm); have = Ref(false); nodes = Ref(0)
            function dfs(j::Int, cp::Float64, gg::Float64, cur::Float64)
                nodes[] += 1
                if gg >= R - 1e-9 && cur > bestv[] + 1e-9
                    bestv[] = cur; copyto!(bestsel, sel); have[] = true
                end
                (j > mm || nodes[] > 5000) && return
                remc = P - cp; bnd = cur
                for jj in j:mm
                    gq = gmo[jj]
                    gq <= 0 && continue
                    if qo[jj] <= remc
                        bnd += gq; remc -= qo[jj]
                    else
                        bnd += gq * remc / qo[jj]
                        break
                    end
                end
                bnd <= bestv[] + 1e-9 && return
                if cp + qo[j] <= P + 1e-9
                    sel[j] = true
                    dfs(j + 1, cp + qo[j], gg + go[j], cur + gmo[j])
                    sel[j] = false
                end
                dfs(j + 1, cp, gg, cur)
                return
            end
            dfs(1, 0.0, 0.0, 0.0)
            if have[]
                fill!(x, false)
                for jj in 1:mm
                    bestsel[jj] && (x[c2l[jj]] = true)
                end
            end
        end
        tot = base
        for i in 1:k
            x[i] && (tot += gm[i])
        end
        return tot, x
    end
    function eval_sched(per::Vector{Int})
        lists = [Int[] for _ in 1:T]
        for n in 1:N
            push!(lists[per[n]], n)
        end
        tot = 0.0
        mf = falses(N)
        for t in 1:T
            vt, xt = dest_opt(lists[t], t)
            tot += vt
            for i in eachindex(xt)
                xt[i] && (mf[lists[t][i]] = true)
            end
        end
        return tot, mf
    end
    function verify(per::Vector{Int}, mf)
        for n in 1:N
            (per[n] < 1 || per[n] > T) && return false
        end
        for n in 1:N, y in preds[n]
            per[y] > per[n] && return false
        end
        ld = zeros(T); pcap_ = zeros(T); grd = zeros(T)
        for n in 1:N
            t = per[n]
            ld[t] += W[n, t]
            if mf[n]
                pcap_[t] += Q[n, t]; grd[t] += G[n, t]
            end
        end
        for t in 1:T
            ld[t] > Mcap[t] + 1e-6 && return false
            pcap_[t] > Pcap[t] + 1e-6 && return false
            grd[t] < Grhs[t] - 1e-6 && return false
        end
        return true
    end
    function to_vars(per::Vector{Int}, mf)
        vars = Dict{String,Float64}()
        for nm in vnames
            vars[String(nm)] = 0.0
        end
        for n in 1:N
            t = per[n]
            d = mf[n] ? mill : wdest[n, t]
            nm = get(kname, (n, t, d), nothing)
            nm === nothing || (vars[nm] = 1.0)
        end
        return vars
    end
    A0 = adjA(lam2, lam3, lam4)
    if !hasdual && aggok
        scaleV0 = sum(abs, V) / max(length(V), 1)
        for n in 1:N, t in 1:T
            A0[n, t] += 0.5 * scaleV0 * aggS[n, t]
        end
    end
    hasLR = any(>(0), tLR)
    pmode = hasdual ? (hasLR ? 0 : (aggok ? 1 : 2)) : (aggok ? 1 : (hasLR ? 0 : 2))
    pref0 = make_pref(pmode, A0)
    cfgs = [(0.0, false, 0), (0.5 * wbar, false, 0), (wbar, false, 0), (2.0 * wbar, false, 0), (4.0 * wbar, false, 0), (0.0, true, 0), (0.0, true, 1), (0.0, true, 2)]
    rbest = zeros(Int, N); rbv = -Inf; rbmf = falses(N); rcfg = 0
    prefsets = [pref0, make_pref(2, A0), zeros(N)]
    for (pi_, prf) in enumerate(prefsets)
        rcfg > 0 && break
        for (ci, cf) in enumerate(cfgs)
            (rcfg > 0 && time() - tstart > 0.3 * budget) && break
            pp = build(A0, prf, cf[1], cf[2], cf[3])
            pp === nothing && continue
            vv, mmf = eval_sched(pp)
            verify(pp, mmf) || continue
            if vv > rbv
                rbv = vv; rbest = pp; rbmf = mmf; rcfg = pi_ * 10 + ci
            end
        end
    end
    if rcfg == 0
        fper = zeros(Int, N); ldx = zeros(T); tc = 1
        for n in topo
            while tc < T && ldx[tc] + W[n, tc] > Mcap[tc] + 1e-9
                tc += 1
            end
            fper[n] = tc; ldx[tc] += W[n, tc]
        end
        rbv, rbmf = eval_sched(fper)
        rbest = fper
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => to_vars(rbest, rbmf), "diagnostics" => Dict{String,Any}("value" => isfinite(rbv) ? sgn * rbv : 0.0, "config" => rcfg, "hasdual" => hasdual, "pref_mode" => pmode))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    bcfg = get(primal_cfg, "max_runtime_sec", 30.0)
    budget = bcfg isa Number ? Float64(bcfg) : 30.0
    model = lr.original.model
    vnames = lr.original.variable_names
    fallback_ret = Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(a) => Float64(b) for (a, b) in feasible_solution), "diagnostics" => Dict{String,Any}("improved" => false))
    parsed = Dict{String,NTuple{3,Int}}()
    for nm in vnames
        sp = split(String(nm), "_")
        if length(sp) == 4 && sp[1] == "b"
            pa = tryparse(Int, sp[2]); pb = tryparse(Int, sp[3]); pc = tryparse(Int, sp[4])
            if pa !== nothing && pb !== nothing && pc !== nothing && pa >= 0 && pb >= 1 && pc >= 0
                parsed[String(nm)] = (pa + 1, pb, pc + 1)
            end
        end
    end
    N = isempty(parsed) ? 0 : maximum(q3[1] for q3 in values(parsed))
    T = isempty(parsed) ? 0 : maximum(q3[2] for q3 in values(parsed))
    D = isempty(parsed) ? 0 : maximum(q3[3] for q3 in values(parsed))
    (N == 0 || T == 0) && return fallback_ret
    kname = Dict{NTuple{3,Int},String}()
    for (nm, kk) in parsed
        kname[kk] = nm
    end
    sgn = lr.original.objective_sense == :Max ? 1.0 : -1.0
    V = zeros(N, T, D)
    for (v, c) in objective_function(model).terms
        kk = get(parsed, name(v), nothing)
        kk === nothing && continue
        V[kk[1], kk[2], kk[3]] += sgn * Float64(c)
    end
    W = zeros(N, T); Q = zeros(N, T); G = zeros(N, T)
    Mcap = fill(Inf, T); Pcap = fill(Inf, T); Grhs = fill(-Inf, T)
    millr = Ref(1)
    predset = [Set{Int}() for _ in 1:N]
    for (F, S) in list_of_constraint_types(model)
        F == AffExpr || continue
        for cref in all_constraints(model, F, S)
            cn = name(cref)
            isc6 = startswith(cn, "c6_l")
            isc2 = startswith(cn, "c2_t"); isc3 = startswith(cn, "c3_t"); isc4 = startswith(cn, "c4_t")
            (isc6 || isc2 || isc3 || isc4) || continue
            co = constraint_object(cref)
            st = co.set
            if isc6
                pos = Int[]; neg = Int[]
                for (v, c) in co.func.terms
                    kk = get(parsed, name(v), nothing)
                    kk === nothing && continue
                    if c > 0
                        push!(pos, kk[1])
                    elseif c < 0
                        push!(neg, kk[1])
                    end
                end
                for l in pos, y in neg
                    y != l && push!(predset[l], y)
                end
                continue
            end
            tt = tryparse(Int, cn[5:end])
            (tt === nothing || tt < 1 || tt > T) && continue
            if isc4
                hasproperty(st, :upper) && (Mcap[tt] = min(Mcap[tt], Float64(st.upper)))
                for (v, c) in co.func.terms
                    kk = get(parsed, name(v), nothing)
                    kk === nothing && continue
                    W[kk[1], tt] = max(W[kk[1], tt], Float64(c))
                end
            elseif isc3
                hasproperty(st, :upper) && (Pcap[tt] = min(Pcap[tt], Float64(st.upper)))
                for (v, c) in co.func.terms
                    kk = get(parsed, name(v), nothing)
                    kk === nothing && continue
                    Q[kk[1], tt] = max(Q[kk[1], tt], Float64(c))
                    millr[] = kk[3]
                end
            else
                s2 = 1.0
                if hasproperty(st, :lower)
                    Grhs[tt] = Float64(st.lower)
                elseif hasproperty(st, :upper)
                    Grhs[tt] = -Float64(st.upper); s2 = -1.0
                else
                    continue
                end
                for (v, c) in co.func.terms
                    kk = get(parsed, name(v), nothing)
                    kk === nothing && continue
                    G[kk[1], tt] += s2 * Float64(c)
                end
            end
        end
    end
    mill = millr[]
    preds = [sort!(collect(predset[n])) for n in 1:N]
    succs = [Int[] for _ in 1:N]
    for n in 1:N, y in preds[n]
        push!(succs[y], n)
    end
    Wmax = [maximum(W[n, :]) for n in 1:N]
    Vw = fill(-1e15, N, T); wdest = fill(mill, N, T)
    for n in 1:N, t in 1:T, d in 1:D
        d == mill && continue
        if V[n, t, d] > Vw[n, t]
            Vw[n, t] = V[n, t, d]; wdest[n, t] = d
        end
    end
    lam2 = zeros(T); lam3 = zeros(T); lam4 = zeros(T)
    hasdual = false
    duals = get(raw_data, "dual_variables", nothing)
    rd = lr.relaxed_data
    if duals isa AbstractVector
        for i in 1:min(length(duals), length(rd))
            dv = duals[i]
            dv isa Number || continue
            cn = string(rd[i].name)
            length(cn) < 5 && continue
            tt = tryparse(Int, cn[5:end])
            (tt === nothing || tt < 1 || tt > T) && continue
            val = abs(Float64(dv))
            isfinite(val) || continue
            if startswith(cn, "c2_t")
                lam2[tt] = val
            elseif startswith(cn, "c3_t")
                lam3[tt] = val
            elseif startswith(cn, "c4_t")
                lam4[tt] = val
            else
                continue
            end
            val > 0 && (hasdual = true)
        end
    end
    tLR = zeros(Int, N)
    rv = get(raw_data, "variables", nothing)
    if rv isa AbstractDict
        for (nm, x) in rv
            x isa Number || continue
            Float64(x) > 0.5 || continue
            kk = get(parsed, string(nm), nothing)
            kk === nothing && continue
            tLR[kk[1]] = kk[2]
        end
    end
    aggX = zeros(N, T)
    aggok = false
    ap = get(raw_data, "aggregate_primal", nothing)
    if ap isa AbstractDict
        av = get(ap, "variables", nothing)
        if av isa AbstractDict
            for (nm, x) in av
                x isa Number || continue
                kk = get(parsed, string(nm), nothing)
                kk === nothing && continue
                xf = Float64(x)
                isfinite(xf) || continue
                aggX[kk[1], kk[2]] += xf
                xf > 0 && (aggok = true)
            end
        end
    end
    tAgg = zeros(N); aggS = zeros(N, T)
    for n in 1:N
        sw = 0.0; st_ = 0.0
        for t in 1:T
            sw += aggX[n, t]; st_ += t * aggX[n, t]
        end
        if sw > 1e-9
            tAgg[n] = st_ / sw
            for t in 1:T
                aggS[n, t] = aggX[n, t] / sw
            end
        end
    end
    indeg = [length(preds[n]) for n in 1:N]
    topo = [n for n in 1:N if indeg[n] == 0]
    hd = 1
    while hd <= length(topo)
        n = topo[hd]; hd += 1
        for s in succs[n]
            indeg[s] -= 1
            indeg[s] == 0 && push!(topo, s)
        end
    end
    if length(topo) < N
        seenb = falses(N)
        for n in topo
            seenb[n] = true
        end
        for n in 1:N
            seenb[n] || push!(topo, n)
        end
    end
    desc = zeros(N)
    for i in length(topo):-1:1
        n = topo[i]
        s = 0.0
        for c in succs[n]
            s += 1.0 + desc[c]
        end
        desc[n] = min(s, Float64(N))
    end
    futcap = zeros(T)
    for t in (T - 1):-1:1
        futcap[t] = futcap[t + 1] + Mcap[t + 1]
    end
    wbar = sum(Wmax) / N
    function adjA(l2::Vector{Float64}, l3::Vector{Float64}, l4::Vector{Float64})
        A = zeros(N, T)
        for n in 1:N, t in 1:T
            mv = V[n, t, mill] - l3[t] * Q[n, t] + l2[t] * G[n, t]
            A[n, t] = max(Vw[n, t], mv) - l4[t] * W[n, t]
        end
        return A
    end
    function closure_pref(A::Matrix{Float64})
        pr = zeros(N)
        for n in 1:N
            bt = 1; bv2 = A[n, 1]
            for t in 2:T
                if A[n, t] > bv2 + 1e-12
                    bv2 = A[n, t]; bt = t
                end
            end
            pr[n] = bt
        end
        for i in length(topo):-1:1
            n = topo[i]
            for s in succs[n]
                pr[s] < pr[n] && (pr[n] = pr[s])
            end
        end
        return pr
    end
    function make_pref(mode::Int, A::Matrix{Float64})
        pr = closure_pref(A)
        for n in 1:N
            a = tLR[n] > 0 ? Float64(tLR[n]) : 0.0
            g = tAgg[n]
            if mode == 0
                if a > 0
                    pr[n] = a
                elseif g > 0
                    pr[n] = g
                end
            elseif mode == 1
                if g > 0
                    pr[n] = g
                elseif a > 0
                    pr[n] = a
                end
            elseif mode == 3
                if a > 0 && g > 0
                    pr[n] = 0.5 * (a + g)
                elseif a > 0
                    pr[n] = a
                elseif g > 0
                    pr[n] = g
                end
            end
        end
        return pr
    end
    function build(A::Matrix{Float64}, pref::Vector{Float64}, margin::Float64, fillmax::Bool, packmode::Int)
        Af = fill(-Inf, N, T)
        for n in 1:N
            mx = -Inf
            for t in T:-1:1
                Af[n, t] = mx
                mx = max(mx, A[n, t])
            end
        end
        per = zeros(Int, N)
        npd = [length(preds[n]) for n in 1:N]
        avail = [n for n in 1:N if npd[n] == 0]
        tonU = sum(Wmax)
        for t in 1:T
            load = 0.0
            need = t < T ? tonU - futcap[t] + margin * (T - t) : Inf
            while !isempty(avail)
                bi = 0; bk = -Inf
                forced = fillmax || load < need - 1e-9
                for i in eachindex(avail)
                    nn = avail[i]
                    w = W[nn, t]
                    load + w > Mcap[t] + 1e-9 && continue
                    gain = t < T ? A[nn, t] - Af[nn, t] : 0.0
                    key = -Inf
                    if pref[nn] <= t + 1e-9
                        key = 3e12 + gain
                    elseif gain > 0
                        key = 2e12 + gain
                    elseif forced
                        if packmode == 1
                            key = 1e12 + 1e3 * w + 1e-3 * gain
                        elseif packmode == 2
                            key = 1e12 + 1e3 * desc[nn] + 1e-3 * gain
                        else
                            key = 1e12 + gain
                        end
                    end
                    if key > bk
                        bk = key; bi = i
                    end
                end
                bi == 0 && break
                n = avail[bi]
                deleteat!(avail, bi)
                per[n] = t; load += W[n, t]; tonU -= Wmax[n]
                for s in succs[n]
                    npd[s] -= 1
                    npd[s] == 0 && push!(avail, s)
                end
            end
        end
        any(==(0), per) && return nothing
        return per
    end
    function dest_opt(lst::Vector{Int}, t::Int)
        k = length(lst)
        x = falses(k)
        gm = zeros(k)
        base = 0.0
        for i in 1:k
            n = lst[i]
            base += Vw[n, t]
            gm[i] = V[n, t, mill] - Vw[n, t]
        end
        P = Pcap[t]; R = Grhs[t]
        cand = [i for i in 1:k if gm[i] > 1e-12]
        sort!(cand, by = i -> -gm[i] / max(Q[lst[i], t], 1e-6))
        cap = 0.0; gr = 0.0
        for i in cand
            q = Q[lst[i], t]
            if cap + q <= P + 1e-9
                x[i] = true; cap += q; gr += G[lst[i], t]
            end
        end
        while gr < R - 1e-9
            wi = 0; wv = Inf
            for i in 1:k
                if x[i] && G[lst[i], t] < 0
                    r = gm[i] / (-G[lst[i], t])
                    if r < wv
                        wv = r; wi = i
                    end
                end
            end
            wi == 0 && break
            x[wi] = false; cap -= Q[lst[wi], t]; gr -= G[lst[wi], t]
        end
        if gr < R - 1e-9
            fill!(x, false); cap = 0.0; gr = 0.0
        end
        for i in cand
            x[i] && continue
            q = Q[lst[i], t]; g = G[lst[i], t]
            if cap + q <= P + 1e-9 && gr + g >= R - 1e-9
                x[i] = true; cap += q; gr += g
            end
        end
        it = 0
        while it < 30
            it += 1
            bd = 1e-9; bi = 0; bj = 0
            for j in cand
                x[j] && continue
                qj = Q[lst[j], t]; gj = G[lst[j], t]
                if gm[j] > bd && cap + qj <= P + 1e-9 && gr + gj >= R - 1e-9
                    bd = gm[j]; bi = 0; bj = j
                end
                for i in 1:k
                    x[i] || continue
                    dd = gm[j] - gm[i]
                    dd > bd || continue
                    if cap - Q[lst[i], t] + qj <= P + 1e-9 && gr - G[lst[i], t] + gj >= R - 1e-9
                        bd = dd; bi = i; bj = j
                    end
                end
            end
            bj == 0 && break
            if bi > 0
                x[bi] = false; cap -= Q[lst[bi], t]; gr -= G[lst[bi], t]
            end
            x[bj] = true; cap += Q[lst[bj], t]; gr += G[lst[bj], t]
        end
        c0 = 0.0; g0 = 0.0; gv0 = 0.0
        for i in 1:k
            if x[i]
                c0 += Q[lst[i], t]; g0 += G[lst[i], t]; gv0 += gm[i]
            end
        end
        c2l = [i for i in 1:k if (gm[i] > 1e-12 || G[lst[i], t] > 1e-12) && Q[lst[i], t] <= P + 1e-9]
        mm = length(c2l)
        if mm > 0 && mm <= 26
            sort!(c2l, by = i -> -gm[i] / max(Q[lst[i], t], 1e-6))
            gmo = [gm[i] for i in c2l]; qo = [Q[lst[i], t] for i in c2l]; go = [G[lst[i], t] for i in c2l]
            bestv = Ref((c0 <= P + 1e-9 && g0 >= R - 1e-9) ? gv0 : -Inf)
            bestsel = falses(mm); sel = falses(mm); have = Ref(false); nodes = Ref(0)
            function dfs(j::Int, cp::Float64, gg::Float64, cur::Float64)
                nodes[] += 1
                if gg >= R - 1e-9 && cur > bestv[] + 1e-9
                    bestv[] = cur; copyto!(bestsel, sel); have[] = true
                end
                (j > mm || nodes[] > 5000) && return
                remc = P - cp; bnd = cur
                for jj in j:mm
                    gq = gmo[jj]
                    gq <= 0 && continue
                    if qo[jj] <= remc
                        bnd += gq; remc -= qo[jj]
                    else
                        bnd += gq * remc / qo[jj]
                        break
                    end
                end
                bnd <= bestv[] + 1e-9 && return
                if cp + qo[j] <= P + 1e-9
                    sel[j] = true
                    dfs(j + 1, cp + qo[j], gg + go[j], cur + gmo[j])
                    sel[j] = false
                end
                dfs(j + 1, cp, gg, cur)
                return
            end
            dfs(1, 0.0, 0.0, 0.0)
            if have[]
                fill!(x, false)
                for jj in 1:mm
                    bestsel[jj] && (x[c2l[jj]] = true)
                end
            end
        end
        tot = base
        for i in 1:k
            x[i] && (tot += gm[i])
        end
        return tot, x
    end
    dcache = Dict{UInt64,Float64}()
    function dval(lst::Vector{Int}, t::Int)
        sl = sort(lst)
        hh = hash(sl, UInt64(t))
        cv = get(dcache, hh, NaN)
        isnan(cv) || return cv
        vl = dest_opt(sl, t)[1]
        length(dcache) > 2000000 && empty!(dcache)
        dcache[hh] = vl
        return vl
    end
    function eval_sched(per::Vector{Int})
        lists = [Int[] for _ in 1:T]
        for n in 1:N
            push!(lists[per[n]], n)
        end
        tot = 0.0
        mf = falses(N)
        for t in 1:T
            vt, xt = dest_opt(lists[t], t)
            tot += vt
            for i in eachindex(xt)
                xt[i] && (mf[lists[t][i]] = true)
            end
        end
        return tot, mf
    end
    function verify(per::Vector{Int}, mf)
        for n in 1:N
            (per[n] < 1 || per[n] > T) && return false
        end
        for n in 1:N, y in preds[n]
            per[y] > per[n] && return false
        end
        ld = zeros(T); pcap_ = zeros(T); grd = zeros(T)
        for n in 1:N
            t = per[n]
            ld[t] += W[n, t]
            if mf[n]
                pcap_[t] += Q[n, t]; grd[t] += G[n, t]
            end
        end
        for t in 1:T
            ld[t] > Mcap[t] + 1e-6 && return false
            pcap_[t] > Pcap[t] + 1e-6 && return false
            grd[t] < Grhs[t] - 1e-6 && return false
        end
        return true
    end
    function to_vars(per::Vector{Int}, mf)
        vars = Dict{String,Float64}()
        for nm in vnames
            vars[String(nm)] = 0.0
        end
        for n in 1:N
            t = per[n]
            d = mf[n] ? mill : wdest[n, t]
            nm = get(kname, (n, t, d), nothing)
            nm === nothing || (vars[nm] = 1.0)
        end
        return vars
    end
    function prec_ok(per::Vector{Int}, n::Int)
        for y in preds[n]
            per[y] > per[n] && return false
        end
        for s in succs[n]
            per[s] < per[n] && return false
        end
        return true
    end
    function polish(per0::Vector{Int}, dl::Float64)
        per = copy(per0)
        lists = [Int[] for _ in 1:T]
        for n in 1:N
            push!(lists[per[n]], n)
        end
        load = zeros(T)
        for n in 1:N
            load[per[n]] += W[n, per[n]]
        end
        pv = [dval(lists[t], t) for t in 1:T]
        improved = true
        while improved && time() < dl
            improved = false
            for n in 1:N
                time() > dl && break
                p = per[n]
                lo = 1
                for y in preds[n]
                    lo = max(lo, per[y])
                end
                hi = T
                for s in succs[n]
                    hi = min(hi, per[s])
                end
                (lo == hi && lo == p) && continue
                lp = [z for z in lists[p] if z != n]
                vp = dval(lp, p)
                bq = 0; bd = 1e-7; bvq = 0.0
                for q in lo:hi
                    q == p && continue
                    load[q] + W[n, q] > Mcap[q] + 1e-9 && continue
                    vq = dval(vcat(lists[q], n), q)
                    dlt = vp + vq - pv[p] - pv[q]
                    if dlt > bd
                        bd = dlt; bq = q; bvq = vq
                    end
                end
                if bq > 0
                    lists[p] = lp
                    lists[bq] = vcat(lists[bq], n)
                    load[p] -= W[n, p]; load[bq] += W[n, bq]
                    pv[p] = vp; pv[bq] = bvq; per[n] = bq
                    improved = true
                end
            end
            for n in 1:N
                time() > dl && break
                for m in (n + 1):N
                    p = per[n]; q = per[m]
                    (p == q || abs(p - q) > 2) && continue
                    load[p] - W[n, p] + W[m, p] > Mcap[p] + 1e-9 && continue
                    load[q] - W[m, q] + W[n, q] > Mcap[q] + 1e-9 && continue
                    per[n] = q; per[m] = p
                    ok = prec_ok(per, n) && prec_ok(per, m)
                    per[n] = p; per[m] = q
                    ok || continue
                    lp = [z for z in lists[p] if z != n]; push!(lp, m)
                    lq = [z for z in lists[q] if z != m]; push!(lq, n)
                    vp = dval(lp, p); vq = dval(lq, q)
                    if vp + vq - pv[p] - pv[q] > 1e-7
                        lists[p] = lp; lists[q] = lq
                        load[p] += W[m, p] - W[n, p]; load[q] += W[n, q] - W[m, q]
                        pv[p] = vp; pv[q] = vq
                        per[n] = q; per[m] = p
                        improved = true
                    end
                end
            end
        end
        return per
    end
    rstate = Ref(UInt64(0x9E3779B97F4A7C15))
    function rnext()
        xs = rstate[]
        xs = xor(xs, xs << 13); xs = xor(xs, xs >> 7); xs = xor(xs, xs << 17)
        rstate[] = xs
        return xs
    end
    rint(kq::Int) = Int(rnext() % UInt64(kq)) + 1
    runif() = Float64(rnext() >> 11) / 9007199254740992.0
    ovf(t::Int, l::Float64) = max(0.0, l - Mcap[t] - 1e-9)
    function sa_run(per0::Vector{Int}, dl::Float64, T0::Float64, Tend::Float64, mu0::Float64)
        strict = !(mu0 > 0 && isfinite(mu0))
        mu = strict ? 0.0 : mu0
        per = copy(per0)
        lists = [Int[] for _ in 1:T]
        for n in 1:N
            push!(lists[per[n]], n)
        end
        load = zeros(T)
        for n in 1:N
            load[per[n]] += W[n, per[n]]
        end
        pv = [dval(lists[t], t) for t in 1:T]
        cur = sum(pv)
        tv = 0.0
        for t in 1:T
            tv += ovf(t, load[t])
        end
        bp = copy(per); bv = tv <= 0.0 ? cur : -Inf
        ts = time(); span = max(dl - ts, 1e-3)
        temp = T0
        cnt = 0
        mk = falses(N)
        aff = falses(T)
        nls = [Int[] for _ in 1:T]
        nv = zeros(T)
        nl = zeros(T)
        while true
            cnt += 1
            if (cnt & 31) == 0
                tn = time()
                tn >= dl && break
                temp = T0 * (Tend / T0)^((tn - ts) / span)
                if !strict
                    tv = 0.0
                    for t in 1:T
                        tv += ovf(t, load[t])
                    end
                    mu = tv > 0 ? min(mu * 1.002, 20.0 * mu0) : max(mu * 0.999, 0.5 * mu0)
                end
            end
            moved = false
            r = runif()
            n = rint(N); p = per[n]
            if r < 0.6
                lo = 1
                for y in preds[n]
                    lo = max(lo, per[y])
                end
                hi = T
                for s in succs[n]
                    hi = min(hi, per[s])
                end
                lo >= hi && continue
                q = lo + rint(hi - lo + 1) - 1
                q == p && continue
                if r < 0.3
                    nlp = load[p] - W[n, p]; nlq = load[q] + W[n, q]
                    dpen = ovf(p, nlp) + ovf(q, nlq) - ovf(p, load[p]) - ovf(q, load[q])
                    (strict && dpen > 0) && continue
                    lp = [z for z in lists[p] if z != n]
                    lq = vcat(lists[q], n)
                    vp = dval(lp, p); vq = dval(lq, q)
                    dlt = vp + vq - pv[p] - pv[q]
                    dobj = dlt - mu * dpen
                    if dobj >= 0 || runif() < exp(dobj / temp)
                        lists[p] = lp; lists[q] = lq
                        load[p] = nlp; load[q] = nlq
                        pv[p] = vp; pv[q] = vq; per[n] = q; cur += dlt; tv += dpen
                        moved = true
                    end
                else
                    isempty(lists[q]) && continue
                    m = lists[q][rint(length(lists[q]))]
                    per[n] = q; per[m] = p
                    ok = prec_ok(per, n) && prec_ok(per, m)
                    per[n] = p; per[m] = q
                    ok || continue
                    nlp = load[p] - W[n, p] + W[m, p]; nlq = load[q] - W[m, q] + W[n, q]
                    dpen = ovf(p, nlp) + ovf(q, nlq) - ovf(p, load[p]) - ovf(q, load[q])
                    (strict && dpen > 0) && continue
                    lp = [z for z in lists[p] if z != n]; push!(lp, m)
                    lq = [z for z in lists[q] if z != m]; push!(lq, n)
                    vp = dval(lp, p); vq = dval(lq, q)
                    dlt = vp + vq - pv[p] - pv[q]
                    dobj = dlt - mu * dpen
                    if dobj >= 0 || runif() < exp(dobj / temp)
                        lists[p] = lp; lists[q] = lq
                        load[p] = nlp; load[q] = nlq
                        pv[p] = vp; pv[q] = vq; per[n] = q; per[m] = p; cur += dlt; tv += dpen
                        moved = true
                    end
                end
            else
                earlier = r < 0.8
                q = 0
                if earlier
                    p == 1 && continue
                    q = runif() < 0.5 ? p - 1 : rint(p - 1)
                else
                    p == T && continue
                    q = runif() < 0.5 ? p + 1 : p + rint(T - p)
                end
                S = [n]; mk[n] = true; hq = 1
                while hq <= length(S) && length(S) <= 15
                    bb = S[hq]; hq += 1
                    for y in (earlier ? preds[bb] : succs[bb])
                        if !mk[y] && (earlier ? per[y] > q : per[y] < q)
                            mk[y] = true; push!(S, y)
                        end
                    end
                end
                if length(S) > 15
                    for bb in S
                        mk[bb] = false
                    end
                    continue
                end
                fill!(aff, false); aff[q] = true
                for bb in S
                    aff[per[bb]] = true
                end
                for t in 1:T
                    aff[t] && (nl[t] = load[t])
                end
                for bb in S
                    nl[per[bb]] -= W[bb, per[bb]]; nl[q] += W[bb, q]
                end
                dpen = 0.0
                for t in 1:T
                    aff[t] && (dpen += ovf(t, nl[t]) - ovf(t, load[t]))
                end
                if strict && dpen > 0
                    for bb in S
                        mk[bb] = false
                    end
                    continue
                end
                dlt = 0.0
                for t in 1:T
                    aff[t] || continue
                    if t == q
                        nls[t] = vcat(lists[t], S)
                    else
                        nls[t] = [z for z in lists[t] if !mk[z]]
                    end
                    nv[t] = dval(nls[t], t)
                    dlt += nv[t] - pv[t]
                end
                for bb in S
                    mk[bb] = false
                end
                dobj = dlt - mu * dpen
                if dobj >= 0 || runif() < exp(dobj / temp)
                    for bb in S
                        per[bb] = q
                    end
                    for t in 1:T
                        aff[t] || continue
                        lists[t] = nls[t]; pv[t] = nv[t]; load[t] = nl[t]
                    end
                    cur += dlt; tv += dpen
                    moved = true
                end
            end
            if moved && cur > bv + 1e-7
                feas = true
                for t in 1:T
                    if load[t] > Mcap[t] + 1e-9
                        feas = false
                        break
                    end
                end
                if feas
                    bv = cur; copyto!(bp, per)
                end
            end
        end
        return bp, bv, cnt
    end
    deadline = tstart + max(0.05, 0.88 * budget - 0.25)
    iper = zeros(Int, N); imf = falses(N); ival = 0.0
    for (nm, x) in feasible_solution
        x isa Number || continue
        Float64(x) > 0.5 || continue
        kk = get(parsed, string(nm), nothing)
        kk === nothing && continue
        iper[kk[1]] = kk[2]; imf[kk[1]] = (kk[3] == mill)
        ival += V[kk[1], kk[2], kk[3]]
    end
    any(==(0), iper) && return fallback_ret
    bper = copy(iper); bmf = copy(imf); bval = ival; changed = false
    seen = Set{UInt64}()
    push!(seen, hash(iper))
    p1 = polish(iper, tstart + 0.08 * (deadline - tstart))
    v1, mf1 = eval_sched(p1)
    if verify(p1, mf1) && v1 > bval + 1e-7
        bper = p1; bmf = mf1; bval = v1; changed = true
    end
    pB = tstart + 0.25 * (deadline - tstart)
    scales = (1.0, 0.5, 1.5, 0.0, 0.75, 1.25, 2.0, 0.25)
    icfgs = [(0.0, false, 0), (wbar, false, 0), (2.0 * wbar, false, 0), (0.0, true, 0), (0.0, true, 1)]
    scaleV = sum(abs, V) / max(length(V), 1)
    iterk = 0; ncand = 0
    while time() < pB
        iterk += 1
        (iterk - ncand > 300) && break
        rnd = div(iterk - 1, length(scales))
        sc = scales[(iterk - 1) % length(scales) + 1]
        ep = min(0.6, 0.15 * rnd)
        l2 = [lam2[t] * sc * (1.0 + ep * sin(1.3 * iterk + 0.7 * t)) for t in 1:T]
        l3 = [lam3[t] * sc * (1.0 + ep * sin(2.1 * iterk + 1.1 * t + 1.0)) for t in 1:T]
        l4 = [lam4[t] * sc * (1.0 + ep * cos(0.9 * iterk + 1.7 * t + 2.0)) for t in 1:T]
        Ak = adjA(l2, l3, l4)
        beta = aggok ? 0.25 * ((iterk + rnd) % 3) : 0.0
        if beta > 0
            for n in 1:N, t in 1:T
                Ak[n, t] += beta * scaleV * aggS[n, t]
            end
        end
        mode = (iterk - 1 + rnd) % 4
        prf = make_pref(mode, Ak)
        if rnd > 0
            for n in 1:N
                prf[n] += 0.5 * ep * sin(1.9 * n + 0.37 * iterk)
            end
        end
        cnd = nothing
        for cf in icfgs
            time() > pB && break
            pp = build(Ak, prf, cf[1], cf[2], cf[3])
            if pp !== nothing
                cnd = pp
                break
            end
        end
        cnd === nothing && continue
        hc = hash(cnd)
        hc in seen && continue
        push!(seen, hc)
        ncand += 1
        sub = min(pB, time() + max(0.2, 0.1 * (pB - time())))
        pcand = polish(cnd, sub)
        vc, mfc = eval_sched(pcand)
        if verify(pcand, mfc) && vc > bval + 1e-7
            bper = pcand; bmf = mfc; bval = vc; changed = true
        end
    end
    blkv = 0.0
    for n in 1:N
        mv = -Inf
        for t in 1:T
            mv = max(mv, Vw[n, t], V[n, t, mill])
        end
        isfinite(mv) && (blkv += abs(mv))
    end
    vpt = max(blkv / max(sum(Wmax), 1e-9), 1e-6)
    pC = deadline - 0.06 * (deadline - tstart)
    scaleT = max(abs(bval) / N, 1.0)
    tC = time()
    sa_it = 0
    cyc_mu = (Inf, 1.0 * vpt, 2.0 * vpt, Inf)
    cyc_T = (0.3, 0.2, 0.1, 0.05)
    ncyc = 4
    if pC > tC + 0.05
        for cyc in 1:ncyc
            dlc = tC + cyc * (pC - tC) / ncyc
            time() >= dlc && continue
            sp_, sv_, nit = sa_run(bper, dlc, cyc_T[cyc] * scaleT, 0.002 * scaleT, Float64(cyc_mu[cyc]))
            sa_it += nit
            vc, mfc = eval_sched(sp_)
            if verify(sp_, mfc) && vc > bval + 1e-7
                bper = sp_; bmf = mfc; bval = vc; changed = true
            end
        end
    end
    if time() < deadline - 0.01
        pd = polish(bper, deadline)
        vd, mfd = eval_sched(pd)
        if verify(pd, mfd) && vd > bval + 1e-7
            bper = pd; bmf = mfd; bval = vd; changed = true
        end
    end
    if changed && verify(bper, bmf) && bval > ival + 1e-7
        return Dict{String,Any}("method" => "agent_generated", "variables" => to_vars(bper, bmf), "diagnostics" => Dict{String,Any}("improved" => true, "value" => sgn * bval, "start_value" => sgn * ival, "candidates" => ncand, "sa_iters" => sa_it))
    end
    return fallback_ret
end