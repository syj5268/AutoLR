function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    mdl = lr.original.model
    allv = all_variables(mdl)
    nv = length(allv)
    vpos = Dict{VariableRef,Int}()
    for ii in 1:nv
        vpos[allv[ii]] = ii
    end
    vnm = String[name(allv[ii]) for ii in 1:nv]
    vinfo = Tuple{Int,Int,Int}[(0, 0, 0) for _ in 1:nv]
    nN = 0; nT = 0; nD = 0
    for ii in 1:nv
        ss = vnm[ii]
        startswith(ss, "b_") || continue
        pp = split(ss, '_')
        length(pp) == 4 || continue
        a1 = tryparse(Int, pp[2]); a2 = tryparse(Int, pp[3]); a3 = tryparse(Int, pp[4])
        (a1 === nothing || a2 === nothing || a3 === nothing) && continue
        (a1 >= 0 && a2 >= 1 && a3 >= 0) || continue
        vinfo[ii] = (a1 + 1, a2, a3 + 1)
        nN = max(nN, a1 + 1); nT = max(nT, a2); nD = max(nD, a3 + 1)
    end
    N = nN; T = max(nT, 1); D = max(nD, 1)
    vid = zeros(Int, N, T, D)
    for ii in 1:nv
        q = vinfo[ii]
        q[1] > 0 && (vid[q[1], q[2], q[3]] = ii)
    end
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    V = zeros(N, T, D)
    for (vr, cf) in objective_function(mdl).terms
        q = vinfo[vpos[vr]]
        q[1] > 0 && (V[q[1], q[2], q[3]] += sgn * cf)
    end
    Qo = zeros(N); Wt = zeros(N); marg = zeros(N, T)
    Pc = fill(Inf, T); Mc = fill(Inf, T); tg0 = 1
    predset = [Set{Int}() for _ in 1:N]
    cidx = Vector{Vector{Int}}(); ccoef = Vector{Vector{Float64}}(); csen = Int[]; crhs = Float64[]
    for (FF, SS) in list_of_constraint_types(mdl)
        FF <: GenericAffExpr || continue
        sen = SS <: MOI.LessThan ? 1 : (SS <: MOI.GreaterThan ? -1 : (SS <: MOI.EqualTo ? 0 : 2))
        sen == 2 && continue
        for cr in all_constraints(mdl, FF, SS)
            fn = constraint_object(cr).func
            rhs = Float64(normalized_rhs(cr))
            ii_ = Int[]; cc_ = Float64[]
            for (vr, cf) in fn.terms
                push!(ii_, vpos[vr]); push!(cc_, Float64(cf))
            end
            push!(cidx, ii_); push!(ccoef, cc_); push!(csen, sen); push!(crhs, rhs)
            nm = name(cr)
            if length(nm) > 4 && (startswith(nm, "c2_t") || startswith(nm, "c3_t") || startswith(nm, "c4_t"))
                tt = tryparse(Int, nm[5:end])
                (tt === nothing || tt < 1 || tt > T) && continue
                kind = nm[2]
                for kk in eachindex(ii_)
                    q = vinfo[ii_[kk]]
                    q[1] > 0 || continue
                    if kind == '2'
                        marg[q[1], tt] = cc_[kk]; tg0 = q[3]
                    elseif kind == '3'
                        Qo[q[1]] = cc_[kk]; tg0 = q[3]
                    else
                        Wt[q[1]] = max(Wt[q[1]], cc_[kk])
                    end
                end
                kind == '3' && (Pc[tt] = rhs)
                kind == '4' && (Mc[tt] = rhs)
            elseif startswith(nm, "c6_")
                lb = 0
                for kk in eachindex(ii_)
                    cc_[kk] > 0 && (lb = vinfo[ii_[kk]][1])
                end
                if lb > 0
                    for kk in eachindex(ii_)
                        if cc_[kk] < 0
                            pb = vinfo[ii_[kk]][1]
                            (pb > 0 && pb != lb) && push!(predset[lb], pb)
                        end
                    end
                end
            end
        end
    end
    tgt = tg0
    preds = [sort!(collect(predset[nb])) for nb in 1:N]
    succ = [Int[] for _ in 1:N]
    for nb in 1:N
        for pb in preds[nb]
            push!(succ[pb], nb)
        end
    end
    npred = [length(preds[nb]) for nb in 1:N]
    wd = fill(tgt, N, T); wv = fill(-Inf, N, T)
    for nb in 1:N, tt in 1:T, dd in 1:D
        if (dd != tgt || D == 1) && V[nb, tt, dd] > wv[nb, tt]
            wv[nb, tt] = V[nb, tt, dd]; wd[nb, tt] = dd
        end
    end
    indeg0 = copy(npred)
    topo = Int[]
    for nb in 1:N
        indeg0[nb] == 0 && push!(topo, nb)
    end
    head0 = 1
    while head0 <= length(topo)
        x0 = topo[head0]
        head0 += 1
        for sb in succ[x0]
            indeg0[sb] -= 1
            indeg0[sb] == 0 && push!(topo, sb)
        end
    end
    if length(topo) < N
        inT = falses(N)
        for x1 in topo; inT[x1] = true; end
        for nb in 1:N; inT[nb] || push!(topo, nb); end
    end
    totW = sum(Wt; init=0.0)
    maxW = max(maximum(Wt; init=0.0), 1e-9)

    hsh(a, b) = (hv = sin(12.9898 * a + 78.233 * b) * 43758.5453; hv - floor(hv))

    function chk(xv::Vector{Float64})
        for kc in eachindex(csen)
            sacc = 0.0
            idxs = cidx[kc]; cfs = ccoef[kc]
            for jj in eachindex(idxs)
                sacc += cfs[jj] * xv[idxs[jj]]
            end
            r = crhs[kc]; tol = 1e-6 * max(1.0, abs(r))
            if csen[kc] == 1
                sacc > r + tol && return false
            elseif csen[kc] == -1
                sacc < r - tol && return false
            else
                abs(sacc - r) > tol && return false
            end
        end
        return true
    end

    function buildx(per::Vector{Int}, dst::Vector{Int})
        xv = zeros(nv)
        for nb in 1:N
            iv = vid[nb, per[nb], dst[nb]]
            iv > 0 && (xv[iv] = 1.0)
        end
        return xv
    end

    function outdict(xv::Vector{Float64}, dg::Dict{String,Any})
        vals = Dict{String,Float64}()
        for ii in 1:nv
            vals[vnm[ii]] = xv[ii]
        end
        for nm2 in lr.original.variable_names
            haskey(vals, String(nm2)) || (vals[String(nm2)] = 0.0)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => dg)
    end

    function destopt(S::Vector{Int}, tt::Int)
        k = length(S)
        dv = zeros(Int, k)
        k == 0 && return (0.0, dv)
        base = 0.0
        gn = zeros(k); qo = zeros(k); mgv = zeros(k)
        for i in 1:k
            nb = S[i]
            base += wv[nb, tt]
            gn[i] = V[nb, tt, tgt] - wv[nb, tt]
            qo[i] = Qo[nb]; mgv[i] = marg[nb, tt]
        end
        cap = Pc[tt]
        inm = falses(k)
        ore = 0.0; mg = 0.0
        key = zeros(k)
        for i in 1:k
            key[i] = qo[i] > 1e-12 ? gn[i] / qo[i] : (gn[i] > 0 ? Inf : -Inf)
        end
        ord = sortperm(key, rev=true)
        for i in ord
            gn[i] > 0 || continue
            if ore + qo[i] <= cap + 1e-9
                inm[i] = true; ore += qo[i]; mg += mgv[i]
            end
        end
        it = 0
        while mg < -1e-9 && it < 2 * k + 5
            it += 1
            bi = 0; bc = Inf; badd = false
            for i in 1:k
                if inm[i] && mgv[i] < 0
                    c = gn[i] / (-mgv[i])
                    if c < bc; bc = c; bi = i; badd = false; end
                elseif !inm[i] && mgv[i] > 0 && ore + qo[i] <= cap + 1e-9
                    c = -gn[i] / mgv[i]
                    if c < bc; bc = c; bi = i; badd = true; end
                end
            end
            bi == 0 && break
            if badd
                inm[bi] = true; ore += qo[bi]; mg += mgv[bi]
            else
                inm[bi] = false; ore -= qo[bi]; mg -= mgv[bi]
            end
        end
        if mg < -1e-9
            for i in 1:k
                if inm[i] && mgv[i] < 0
                    inm[i] = false; ore -= qo[i]; mg -= mgv[i]
                end
            end
        end
        rounds = 0
        improved = true
        while improved && rounds < 100
            improved = false; rounds += 1
            for j in 1:k
                if !inm[j] && gn[j] > 1e-12 && ore + qo[j] <= cap + 1e-9 && mg + mgv[j] >= -1e-9
                    inm[j] = true; ore += qo[j]; mg += mgv[j]; improved = true
                end
            end
            for i in 1:k
                if inm[i] && gn[i] < -1e-12 && mg - mgv[i] >= -1e-9
                    inm[i] = false; ore -= qo[i]; mg -= mgv[i]; improved = true
                end
            end
            bd = 1e-9; bi = 0; bj = 0
            for i in 1:k
                inm[i] || continue
                for j in 1:k
                    inm[j] && continue
                    d0 = gn[j] - gn[i]
                    d0 > bd || continue
                    ore - qo[i] + qo[j] <= cap + 1e-9 || continue
                    mg - mgv[i] + mgv[j] >= -1e-9 || continue
                    bd = d0; bi = i; bj = j
                end
            end
            if bi > 0
                inm[bi] = false; inm[bj] = true
                ore += qo[bj] - qo[bi]; mg += mgv[bj] - mgv[bi]; improved = true
            end
        end
        val = base
        for i in 1:k
            if inm[i]
                val += gn[i]; dv[i] = tgt
            else
                dv[i] = wd[S[i], tt]
            end
        end
        return (val, dv)
    end

    function schedule(pr::Matrix{Float64}, sf::Float64, defer::Bool)
        per = zeros(Int, N)
        npend = copy(npred)
        load = zeros(T)
        remW = Ref(totW)
        function addb!(nb, tt)
            per[nb] = tt; load[tt] += Wt[nb]; remW[] -= Wt[nb]
            for sb in succ[nb]; npend[sb] -= 1; end
        end
        function remb!(nb)
            tt = per[nb]; per[nb] = 0; load[tt] -= Wt[nb]; remW[] += Wt[nb]
            for sb in succ[nb]; npend[sb] += 1; end
        end
        for tt in 1:T
            if tt == T
                for nb in topo
                    per[nb] == 0 && addb!(nb, T)
                end
                break
            end
            capRest = 0.0
            for s2 in (tt + 1):T; capRest += Mc[s2]; end
            while true
                best = 0; bp = -Inf
                for nb in 1:N
                    (per[nb] == 0 && npend[nb] == 0) || continue
                    load[tt] + Wt[nb] <= Mc[tt] + 1e-9 || continue
                    (defer && pr[nb, tt] < 0 && remW[] <= sf * capRest) && continue
                    if pr[nb, tt] > bp
                        bp = pr[nb, tt]; best = nb
                    end
                end
                best == 0 && break
                addb!(best, tt)
            end
            if remW[] > sf * capRest
                iter = 0
                while iter < 4 * N + 10
                    iter += 1
                    while true
                        best = 0; bw = -1.0
                        for nb in 1:N
                            (per[nb] == 0 && npend[nb] == 0) || continue
                            load[tt] + Wt[nb] <= Mc[tt] + 1e-9 || continue
                            if Wt[nb] > bw; bw = Wt[nb]; best = nb; end
                        end
                        best == 0 && break
                        addb!(best, tt)
                    end
                    remW[] <= sf * capRest && break
                    elig = Int[]
                    for cb in 1:N
                        (per[cb] == 0 && npend[cb] == 0) && push!(elig, cb)
                    end
                    ba = 0; bc = 0; bdw = 1e-9
                    for aa in 1:N
                        per[aa] == tt || continue
                        ok = true
                        for sb in succ[aa]
                            if per[sb] == tt
                                ok = false; break
                            end
                        end
                        ok || continue
                        for cb in elig
                            dw = Wt[cb] - Wt[aa]
                            (dw > bdw && load[tt] + dw <= Mc[tt] + 1e-9) || continue
                            (aa in preds[cb]) && continue
                            bdw = dw; ba = aa; bc = cb
                        end
                    end
                    ba == 0 && break
                    remb!(ba); addb!(bc, tt)
                end
            end
        end
        return per
    end

    function repair!(per::Vector{Int})
        load = zeros(T)
        for nb in 1:N; load[per[nb]] += Wt[nb]; end
        iter = 0
        while load[T] > Mc[T] + 1e-9 && iter < 4 * N + 10
            iter += 1
            moved = false
            for nb in topo
                per[nb] == T || continue
                lo = 1
                for pb in preds[nb]; lo = max(lo, per[pb]); end
                for tt in (T - 1):-1:lo
                    if load[tt] + Wt[nb] <= Mc[tt] + 1e-9
                        per[nb] = tt; load[tt] += Wt[nb]; load[T] -= Wt[nb]; moved = true
                        break
                    end
                end
                moved && break
            end
            moved && continue
            bn = 0; ba = 0; bdw = 1e-9
            for nb in 1:N
                per[nb] == T || continue
                Wt[nb] > 1e-12 || continue
                lo = 1
                for pb in preds[nb]; lo = max(lo, per[pb]); end
                for aa in 1:N
                    ta = per[aa]
                    (ta < T && ta >= lo) || continue
                    dw = Wt[nb] - Wt[aa]
                    dw > bdw || continue
                    load[ta] + dw <= Mc[ta] + 1e-9 || continue
                    ok = true
                    for sb in succ[aa]
                        if per[sb] != T
                            ok = false; break
                        end
                    end
                    ok || continue
                    (aa in preds[nb]) && continue
                    bdw = dw; bn = nb; ba = aa
                end
            end
            bn == 0 && break
            ta = per[ba]
            per[bn] = ta; per[ba] = T
            load[ta] += Wt[bn] - Wt[ba]; load[T] += Wt[ba] - Wt[bn]
        end
        return load[T] <= Mc[T] + 1e-9
    end

    function evaluate(per::Vector{Int})
        mem = [Int[] for _ in 1:T]
        for nb in 1:N; push!(mem[per[nb]], nb); end
        dst = zeros(Int, N); pv = zeros(T); tot = 0.0
        for tt in 1:T
            vv, dv = destopt(mem[tt], tt)
            pv[tt] = vv; tot += vv
            for jj in eachindex(mem[tt]); dst[mem[tt][jj]] = dv[jj]; end
        end
        return (tot, dst, mem, pv)
    end

    function make_pr(alpha::Float64, posonly::Bool, beta::Float64, gamma::Float64, eps::Float64, kseed::Int)
        pr = zeros(N, T)
        vb = zeros(N)
        rtopo = reverse(topo)
        for tt in 1:T
            for nb in 1:N
                bv = -Inf
                for dd in 1:D; bv = max(bv, V[nb, tt, dd]); end
                vb[nb] = bv
            end
            w = copy(vb)
            for nb in rtopo
                acc = 0.0
                for sb in succ[nb]
                    c0 = w[sb] / npred[sb]
                    acc += posonly ? max(c0, 0.0) : c0
                end
                w[nb] = vb[nb] + alpha * acc
            end
            sc = 0.0
            for nb in 1:N
                pr[nb, tt] = w[nb] / max(Wt[nb], 1.0)^beta
                sc += abs(pr[nb, tt])
            end
            sc = sc / max(N, 1) + 1e-9
            for nb in 1:N
                pr[nb, tt] += gamma * sc * (tt / T) * (Wt[nb] / maxW)
                eps > 0 && (pr[nb, tt] += eps * sc * 2.0 * (hsh(nb, kseed) - 0.5))
            end
        end
        return pr
    end

    function variant(k::Int)
        if k < 24
            al = (0.7, 0.5, 0.85, 0.3, 0.95, 0.0)[k % 6 + 1]
            po = div(k, 6) % 2 == 1
            be = div(k, 12) % 2 == 1 ? 0.5 : 0.0
            return (al, po, be, 0.0, 0.0, 0.99, true)
        end
        al = 0.15 + 0.84 * hsh(k, 1)
        po = hsh(k, 2) < 0.4
        h3 = hsh(k, 3)
        be = h3 < 0.6 ? 0.0 : (h3 < 0.85 ? 0.5 : 1.0)
        ga = hsh(k, 4) < 0.5 ? 0.0 : 0.6 * hsh(k, 5)
        ep = 0.02 + 0.3 * hsh(k, 6)
        sf = 0.9 + 0.1 * hsh(k, 7)
        de = hsh(k, 8) < 0.75
        return (al, po, be, ga, ep, sf, de)
    end

    function run_variant(k::Int)
        local per
        if k < 0
            pr = zeros(N, T)
            for nb in 1:N, tt in 1:T; pr[nb, tt] = Wt[nb]; end
            per = schedule(pr, 0.0, false)
        else
            vr = variant(k)
            pr = make_pr(vr[1], vr[2], vr[3], vr[4], vr[5], k)
            per = schedule(pr, vr[6], vr[7])
        end
        repair!(per) || return nothing
        ev = evaluate(per)
        return (ev[1], per, ev[2], ev[3], ev[4])
    end

    m_best = nothing
    m_bestv = -Inf
    m_soft = tstart + 0.12 * budget
    m_last = tstart + 0.8 * budget
    m_k = -1
    while true
        m_now = time()
        m_now > m_last && break
        (m_best !== nothing && (m_now > m_soft || m_k > 23)) && break
        m_res = run_variant(m_k)
        m_k += 1
        if m_res !== nothing
            if m_res[1] > m_bestv
                m_x = buildx(m_res[2], m_res[3])
                if chk(m_x)
                    m_bestv = m_res[1]; m_best = m_x
                end
            end
        end
    end
    if m_best === nothing
        m_fb = schedule(Float64[Wt[nb] for nb in 1:N, tt in 1:T], 0.0, false)
        repair!(m_fb)
        m_ev = evaluate(m_fb)
        m_best = buildx(m_fb, m_ev[2])
    end
    return outdict(m_best, Dict{String,Any}("variants" => m_k + 1, "obj" => (isfinite(m_bestv) ? sgn * m_bestv : 0.0)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    mdl = lr.original.model
    allv = all_variables(mdl)
    nv = length(allv)
    vpos = Dict{VariableRef,Int}()
    for ii in 1:nv
        vpos[allv[ii]] = ii
    end
    vnm = String[name(allv[ii]) for ii in 1:nv]
    vinfo = Tuple{Int,Int,Int}[(0, 0, 0) for _ in 1:nv]
    nN = 0; nT = 0; nD = 0
    for ii in 1:nv
        ss = vnm[ii]
        startswith(ss, "b_") || continue
        pp = split(ss, '_')
        length(pp) == 4 || continue
        a1 = tryparse(Int, pp[2]); a2 = tryparse(Int, pp[3]); a3 = tryparse(Int, pp[4])
        (a1 === nothing || a2 === nothing || a3 === nothing) && continue
        (a1 >= 0 && a2 >= 1 && a3 >= 0) || continue
        vinfo[ii] = (a1 + 1, a2, a3 + 1)
        nN = max(nN, a1 + 1); nT = max(nT, a2); nD = max(nD, a3 + 1)
    end
    N = nN; T = max(nT, 1); D = max(nD, 1)
    vid = zeros(Int, N, T, D)
    for ii in 1:nv
        q = vinfo[ii]
        q[1] > 0 && (vid[q[1], q[2], q[3]] = ii)
    end
    sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
    V = zeros(N, T, D)
    for (vr, cf) in objective_function(mdl).terms
        q = vinfo[vpos[vr]]
        q[1] > 0 && (V[q[1], q[2], q[3]] += sgn * cf)
    end
    Qo = zeros(N); Wt = zeros(N); marg = zeros(N, T)
    Pc = fill(Inf, T); Mc = fill(Inf, T); tg0 = 1
    predset = [Set{Int}() for _ in 1:N]
    cidx = Vector{Vector{Int}}(); ccoef = Vector{Vector{Float64}}(); csen = Int[]; crhs = Float64[]
    for (FF, SS) in list_of_constraint_types(mdl)
        FF <: GenericAffExpr || continue
        sen = SS <: MOI.LessThan ? 1 : (SS <: MOI.GreaterThan ? -1 : (SS <: MOI.EqualTo ? 0 : 2))
        sen == 2 && continue
        for cr in all_constraints(mdl, FF, SS)
            fn = constraint_object(cr).func
            rhs = Float64(normalized_rhs(cr))
            ii_ = Int[]; cc_ = Float64[]
            for (vr, cf) in fn.terms
                push!(ii_, vpos[vr]); push!(cc_, Float64(cf))
            end
            push!(cidx, ii_); push!(ccoef, cc_); push!(csen, sen); push!(crhs, rhs)
            nm = name(cr)
            if length(nm) > 4 && (startswith(nm, "c2_t") || startswith(nm, "c3_t") || startswith(nm, "c4_t"))
                tt = tryparse(Int, nm[5:end])
                (tt === nothing || tt < 1 || tt > T) && continue
                kind = nm[2]
                for kk in eachindex(ii_)
                    q = vinfo[ii_[kk]]
                    q[1] > 0 || continue
                    if kind == '2'
                        marg[q[1], tt] = cc_[kk]; tg0 = q[3]
                    elseif kind == '3'
                        Qo[q[1]] = cc_[kk]; tg0 = q[3]
                    else
                        Wt[q[1]] = max(Wt[q[1]], cc_[kk])
                    end
                end
                kind == '3' && (Pc[tt] = rhs)
                kind == '4' && (Mc[tt] = rhs)
            elseif startswith(nm, "c6_")
                lb = 0
                for kk in eachindex(ii_)
                    cc_[kk] > 0 && (lb = vinfo[ii_[kk]][1])
                end
                if lb > 0
                    for kk in eachindex(ii_)
                        if cc_[kk] < 0
                            pb = vinfo[ii_[kk]][1]
                            (pb > 0 && pb != lb) && push!(predset[lb], pb)
                        end
                    end
                end
            end
        end
    end
    tgt = tg0
    preds = [sort!(collect(predset[nb])) for nb in 1:N]
    succ = [Int[] for _ in 1:N]
    for nb in 1:N
        for pb in preds[nb]
            push!(succ[pb], nb)
        end
    end
    npred = [length(preds[nb]) for nb in 1:N]
    wd = fill(tgt, N, T); wv = fill(-Inf, N, T)
    for nb in 1:N, tt in 1:T, dd in 1:D
        if (dd != tgt || D == 1) && V[nb, tt, dd] > wv[nb, tt]
            wv[nb, tt] = V[nb, tt, dd]; wd[nb, tt] = dd
        end
    end
    indeg0 = copy(npred)
    topo = Int[]
    for nb in 1:N
        indeg0[nb] == 0 && push!(topo, nb)
    end
    head0 = 1
    while head0 <= length(topo)
        x0 = topo[head0]
        head0 += 1
        for sb in succ[x0]
            indeg0[sb] -= 1
            indeg0[sb] == 0 && push!(topo, sb)
        end
    end
    if length(topo) < N
        inT = falses(N)
        for x1 in topo; inT[x1] = true; end
        for nb in 1:N; inT[nb] || push!(topo, nb); end
    end
    totW = sum(Wt; init=0.0)
    maxW = max(maximum(Wt; init=0.0), 1e-9)

    hsh(a, b) = (hv = sin(12.9898 * a + 78.233 * b) * 43758.5453; hv - floor(hv))

    function chk(xv::Vector{Float64})
        for kc in eachindex(csen)
            sacc = 0.0
            idxs = cidx[kc]; cfs = ccoef[kc]
            for jj in eachindex(idxs)
                sacc += cfs[jj] * xv[idxs[jj]]
            end
            r = crhs[kc]; tol = 1e-6 * max(1.0, abs(r))
            if csen[kc] == 1
                sacc > r + tol && return false
            elseif csen[kc] == -1
                sacc < r - tol && return false
            else
                abs(sacc - r) > tol && return false
            end
        end
        return true
    end

    function buildx(per::Vector{Int}, dst::Vector{Int})
        xv = zeros(nv)
        for nb in 1:N
            iv = vid[nb, per[nb], dst[nb]]
            iv > 0 && (xv[iv] = 1.0)
        end
        return xv
    end

    function outdict(xv::Vector{Float64}, dg::Dict{String,Any})
        vals = Dict{String,Float64}()
        for ii in 1:nv
            vals[vnm[ii]] = xv[ii]
        end
        for nm2 in lr.original.variable_names
            haskey(vals, String(nm2)) || (vals[String(nm2)] = 0.0)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => dg)
    end

    function destopt(S::Vector{Int}, tt::Int)
        k = length(S)
        dv = zeros(Int, k)
        k == 0 && return (0.0, dv)
        base = 0.0
        gn = zeros(k); qo = zeros(k); mgv = zeros(k)
        for i in 1:k
            nb = S[i]
            base += wv[nb, tt]
            gn[i] = V[nb, tt, tgt] - wv[nb, tt]
            qo[i] = Qo[nb]; mgv[i] = marg[nb, tt]
        end
        cap = Pc[tt]
        cand = Int[]
        for i in 1:k
            if (gn[i] > 1e-12 || mgv[i] > 1e-12) && qo[i] <= cap + 1e-9
                push!(cand, i)
            end
        end
        nc = length(cand)
        if nc <= 11
            ore = 0.0; mg = 0.0; vl = 0.0; mask = 0
            bval = 0.0; bmask = 0
            for it in 1:((1 << nc) - 1)
                bt = trailing_zeros(it)
                i = cand[bt + 1]
                if (mask >> bt) & 1 == 1
                    mask = xor(mask, 1 << bt); ore -= qo[i]; mg -= mgv[i]; vl -= gn[i]
                else
                    mask = xor(mask, 1 << bt); ore += qo[i]; mg += mgv[i]; vl += gn[i]
                end
                if vl > bval + 1e-12 && ore <= cap + 1e-9 && mg >= -1e-9
                    bval = vl; bmask = mask
                end
            end
            for i in 1:k; dv[i] = wd[S[i], tt]; end
            for c in 1:nc
                if (bmask >> (c - 1)) & 1 == 1
                    dv[cand[c]] = tgt
                end
            end
            return (base + bval, dv)
        end
        inm = falses(k)
        ore = 0.0; mg = 0.0
        key = zeros(k)
        for i in 1:k
            key[i] = qo[i] > 1e-12 ? gn[i] / qo[i] : (gn[i] > 0 ? Inf : -Inf)
        end
        ord = sortperm(key, rev=true)
        for i in ord
            gn[i] > 0 || continue
            if ore + qo[i] <= cap + 1e-9
                inm[i] = true; ore += qo[i]; mg += mgv[i]
            end
        end
        it = 0
        while mg < -1e-9 && it < 2 * k + 5
            it += 1
            bi = 0; bc = Inf; badd = false
            for i in 1:k
                if inm[i] && mgv[i] < 0
                    c = gn[i] / (-mgv[i])
                    if c < bc; bc = c; bi = i; badd = false; end
                elseif !inm[i] && mgv[i] > 0 && ore + qo[i] <= cap + 1e-9
                    c = -gn[i] / mgv[i]
                    if c < bc; bc = c; bi = i; badd = true; end
                end
            end
            bi == 0 && break
            if badd
                inm[bi] = true; ore += qo[bi]; mg += mgv[bi]
            else
                inm[bi] = false; ore -= qo[bi]; mg -= mgv[bi]
            end
        end
        if mg < -1e-9
            for i in 1:k
                if inm[i] && mgv[i] < 0
                    inm[i] = false; ore -= qo[i]; mg -= mgv[i]
                end
            end
        end
        rounds = 0
        improved = true
        while improved && rounds < 100
            improved = false; rounds += 1
            for j in 1:k
                if !inm[j] && gn[j] > 1e-12 && ore + qo[j] <= cap + 1e-9 && mg + mgv[j] >= -1e-9
                    inm[j] = true; ore += qo[j]; mg += mgv[j]; improved = true
                end
            end
            for i in 1:k
                if inm[i] && gn[i] < -1e-12 && mg - mgv[i] >= -1e-9
                    inm[i] = false; ore -= qo[i]; mg -= mgv[i]; improved = true
                end
            end
            bd = 1e-9; bi = 0; bj = 0
            for i in 1:k
                inm[i] || continue
                for j in 1:k
                    inm[j] && continue
                    d0 = gn[j] - gn[i]
                    d0 > bd || continue
                    ore - qo[i] + qo[j] <= cap + 1e-9 || continue
                    mg - mgv[i] + mgv[j] >= -1e-9 || continue
                    bd = d0; bi = i; bj = j
                end
            end
            if bi > 0
                inm[bi] = false; inm[bj] = true
                ore += qo[bj] - qo[bi]; mg += mgv[bj] - mgv[bi]; improved = true
            end
        end
        val = base
        for i in 1:k
            if inm[i]
                val += gn[i]; dv[i] = tgt
            else
                dv[i] = wd[S[i], tt]
            end
        end
        return (val, dv)
    end

    function schedule(pr::Matrix{Float64}, sf::Float64, defer::Bool)
        per = zeros(Int, N)
        npend = copy(npred)
        load = zeros(T)
        remW = Ref(totW)
        function addb!(nb, tt)
            per[nb] = tt; load[tt] += Wt[nb]; remW[] -= Wt[nb]
            for sb in succ[nb]; npend[sb] -= 1; end
        end
        function remb!(nb)
            tt = per[nb]; per[nb] = 0; load[tt] -= Wt[nb]; remW[] += Wt[nb]
            for sb in succ[nb]; npend[sb] += 1; end
        end
        for tt in 1:T
            if tt == T
                for nb in topo
                    per[nb] == 0 && addb!(nb, T)
                end
                break
            end
            capRest = 0.0
            for s2 in (tt + 1):T; capRest += Mc[s2]; end
            while true
                best = 0; bp = -Inf
                for nb in 1:N
                    (per[nb] == 0 && npend[nb] == 0) || continue
                    load[tt] + Wt[nb] <= Mc[tt] + 1e-9 || continue
                    (defer && pr[nb, tt] < 0 && remW[] <= sf * capRest) && continue
                    if pr[nb, tt] > bp
                        bp = pr[nb, tt]; best = nb
                    end
                end
                best == 0 && break
                addb!(best, tt)
            end
            if remW[] > sf * capRest
                iter = 0
                while iter < 4 * N + 10
                    iter += 1
                    while true
                        best = 0; bw = -1.0
                        for nb in 1:N
                            (per[nb] == 0 && npend[nb] == 0) || continue
                            load[tt] + Wt[nb] <= Mc[tt] + 1e-9 || continue
                            if Wt[nb] > bw; bw = Wt[nb]; best = nb; end
                        end
                        best == 0 && break
                        addb!(best, tt)
                    end
                    remW[] <= sf * capRest && break
                    elig = Int[]
                    for cb in 1:N
                        (per[cb] == 0 && npend[cb] == 0) && push!(elig, cb)
                    end
                    ba = 0; bc = 0; bdw = 1e-9
                    for aa in 1:N
                        per[aa] == tt || continue
                        ok = true
                        for sb in succ[aa]
                            if per[sb] == tt
                                ok = false; break
                            end
                        end
                        ok || continue
                        for cb in elig
                            dw = Wt[cb] - Wt[aa]
                            (dw > bdw && load[tt] + dw <= Mc[tt] + 1e-9) || continue
                            (aa in preds[cb]) && continue
                            bdw = dw; ba = aa; bc = cb
                        end
                    end
                    ba == 0 && break
                    remb!(ba); addb!(bc, tt)
                end
            end
        end
        return per
    end

    function repair!(per::Vector{Int})
        load = zeros(T)
        for nb in 1:N; load[per[nb]] += Wt[nb]; end
        iter = 0
        while load[T] > Mc[T] + 1e-9 && iter < 4 * N + 10
            iter += 1
            moved = false
            for nb in topo
                per[nb] == T || continue
                lo = 1
                for pb in preds[nb]; lo = max(lo, per[pb]); end
                for tt in (T - 1):-1:lo
                    if load[tt] + Wt[nb] <= Mc[tt] + 1e-9
                        per[nb] = tt; load[tt] += Wt[nb]; load[T] -= Wt[nb]; moved = true
                        break
                    end
                end
                moved && break
            end
            moved && continue
            bn = 0; ba = 0; bdw = 1e-9
            for nb in 1:N
                per[nb] == T || continue
                Wt[nb] > 1e-12 || continue
                lo = 1
                for pb in preds[nb]; lo = max(lo, per[pb]); end
                for aa in 1:N
                    ta = per[aa]
                    (ta < T && ta >= lo) || continue
                    dw = Wt[nb] - Wt[aa]
                    dw > bdw || continue
                    load[ta] + dw <= Mc[ta] + 1e-9 || continue
                    ok = true
                    for sb in succ[aa]
                        if per[sb] != T
                            ok = false; break
                        end
                    end
                    ok || continue
                    (aa in preds[nb]) && continue
                    bdw = dw; bn = nb; ba = aa
                end
            end
            bn == 0 && break
            ta = per[ba]
            per[bn] = ta; per[ba] = T
            load[ta] += Wt[bn] - Wt[ba]; load[T] += Wt[ba] - Wt[bn]
        end
        return load[T] <= Mc[T] + 1e-9
    end

    function evaluate(per::Vector{Int})
        mem = [Int[] for _ in 1:T]
        for nb in 1:N; push!(mem[per[nb]], nb); end
        dst = zeros(Int, N); pv = zeros(T); tot = 0.0
        for tt in 1:T
            vv, dv = destopt(mem[tt], tt)
            pv[tt] = vv; tot += vv
            for jj in eachindex(mem[tt]); dst[mem[tt][jj]] = dv[jj]; end
        end
        return (tot, dst, mem, pv)
    end

    function make_pr(alpha::Float64, posonly::Bool, beta::Float64, gamma::Float64, eps::Float64, kseed::Int)
        pr = zeros(N, T)
        vb = zeros(N)
        rtopo = reverse(topo)
        for tt in 1:T
            for nb in 1:N
                bv = -Inf
                for dd in 1:D; bv = max(bv, V[nb, tt, dd]); end
                vb[nb] = bv
            end
            w = copy(vb)
            for nb in rtopo
                acc = 0.0
                for sb in succ[nb]
                    c0 = w[sb] / npred[sb]
                    acc += posonly ? max(c0, 0.0) : c0
                end
                w[nb] = vb[nb] + alpha * acc
            end
            sc = 0.0
            for nb in 1:N
                pr[nb, tt] = w[nb] / max(Wt[nb], 1.0)^beta
                sc += abs(pr[nb, tt])
            end
            sc = sc / max(N, 1) + 1e-9
            for nb in 1:N
                pr[nb, tt] += gamma * sc * (tt / T) * (Wt[nb] / maxW)
                eps > 0 && (pr[nb, tt] += eps * sc * 2.0 * (hsh(nb, kseed) - 0.5))
            end
        end
        return pr
    end

    function variant(k::Int)
        if k < 24
            al = (0.7, 0.5, 0.85, 0.3, 0.95, 0.0)[k % 6 + 1]
            po = div(k, 6) % 2 == 1
            be = div(k, 12) % 2 == 1 ? 0.5 : 0.0
            return (al, po, be, 0.0, 0.0, 0.99, true)
        end
        al = 0.15 + 0.84 * hsh(k, 1)
        po = hsh(k, 2) < 0.4
        h3 = hsh(k, 3)
        be = h3 < 0.6 ? 0.0 : (h3 < 0.85 ? 0.5 : 1.0)
        ga = hsh(k, 4) < 0.5 ? 0.0 : 0.6 * hsh(k, 5)
        ep = 0.02 + 0.3 * hsh(k, 6)
        sf = 0.9 + 0.1 * hsh(k, 7)
        de = hsh(k, 8) < 0.75
        return (al, po, be, ga, ep, sf, de)
    end

    function run_variant(k::Int)
        local per
        if k < 0
            pr = zeros(N, T)
            for nb in 1:N, tt in 1:T; pr[nb, tt] = Wt[nb]; end
            per = schedule(pr, 0.0, false)
        else
            vr = variant(k)
            pr = make_pr(vr[1], vr[2], vr[3], vr[4], vr[5], k)
            per = schedule(pr, vr[6], vr[7])
        end
        repair!(per) || return nothing
        ev = evaluate(per)
        return (ev[1], per, ev[2], ev[3], ev[4])
    end

    function fullls!(per::Vector{Int}, dst::Vector{Int}, mem::Vector{Vector{Int}}, pv::Vector{Float64}, dl::Float64, useswap::Bool)
        load = zeros(T)
        for nb in 1:N; load[per[nb]] += Wt[nb]; end
        improved = true
        while improved && time() < dl
            improved = false
            for nb in 1:N
                time() > dl && break
                a = per[nb]
                lo = 1
                for pb in preds[nb]; lo = max(lo, per[pb]); end
                hi = T
                for sb in succ[nb]; hi = min(hi, per[sb]); end
                lo >= hi && continue
                Sa = Int[]
                for x1 in mem[a]
                    x1 != nb && push!(Sa, x1)
                end
                va, da = destopt(Sa, a)
                bdel = 1e-7; bb = 0; bvb = 0.0; bdb = Int[]
                for b2 in lo:hi
                    b2 == a && continue
                    load[b2] + Wt[nb] <= Mc[b2] + 1e-9 || continue
                    Sb2 = vcat(mem[b2], nb)
                    vb2, db2 = destopt(Sb2, b2)
                    del2 = va + vb2 - pv[a] - pv[b2]
                    if del2 > bdel
                        bdel = del2; bb = b2; bvb = vb2; bdb = db2
                    end
                end
                bb == 0 && continue
                Sb = vcat(mem[bb], nb)
                mem[a] = Sa; mem[bb] = Sb; pv[a] = va; pv[bb] = bvb
                for jj in eachindex(Sa); dst[Sa[jj]] = da[jj]; end
                for jj in eachindex(Sb); dst[Sb[jj]] = bdb[jj]; end
                load[a] -= Wt[nb]; load[bb] += Wt[nb]; per[nb] = bb
                improved = true
            end
            useswap || continue
            for a in 1:(T - 1)
                for b in (a + 1):T
                    time() > dl && break
                    again = true
                    while again && time() < dl
                        again = false
                        Ma = mem[a]; Mb = mem[b]
                        loj = zeros(Int, length(Mb))
                        for jj in eachindex(Mb)
                            l0 = 1
                            for pb in preds[Mb[jj]]; l0 = max(l0, per[pb]); end
                            loj[jj] = l0
                        end
                        for ii in eachindex(Ma)
                            time() > dl && break
                            i = Ma[ii]
                            hi_i = T
                            for sb in succ[i]; hi_i = min(hi_i, per[sb]); end
                            hi_i >= b || continue
                            for jj in eachindex(Mb)
                                j = Mb[jj]
                                loj[jj] <= a || continue
                                dW = Wt[j] - Wt[i]
                                load[a] + dW <= Mc[a] + 1e-9 || continue
                                load[b] - dW <= Mc[b] + 1e-9 || continue
                                (i in preds[j]) && continue
                                Sa = copy(Ma); Sa[ii] = j
                                Sb = copy(Mb); Sb[jj] = i
                                va, da = destopt(Sa, a)
                                vb, db = destopt(Sb, b)
                                if va + vb > pv[a] + pv[b] + 1e-7
                                    mem[a] = Sa; mem[b] = Sb; pv[a] = va; pv[b] = vb
                                    for q in eachindex(Sa); dst[Sa[q]] = da[q]; end
                                    for q in eachindex(Sb); dst[Sb[q]] = db[q]; end
                                    per[i] = b; per[j] = a
                                    load[a] += dW; load[b] -= dW
                                    again = true; improved = true
                                    break
                                end
                            end
                            again && break
                        end
                    end
                end
            end
        end
        return sum(pv)
    end

    function perturb!(per::Vector{Int}, it::Int)
        load = zeros(T)
        for nb in 1:N; load[per[nb]] += Wt[nb]; end
        nmv = 2 + it % 5
        done = 0; tries = 0
        while done < nmv && tries < 40 * nmv
            tries += 1
            sd = it * 977 + tries * 13
            h1 = hsh(sd, 1.7); h2 = hsh(sd, 2.9); h3 = hsh(sd, 4.3)
            i = min(N, 1 + floor(Int, h1 * N))
            if h3 < 0.5
                a = per[i]
                lo = 1
                for pb in preds[i]; lo = max(lo, per[pb]); end
                hi = T
                for sb in succ[i]; hi = min(hi, per[sb]); end
                lo >= hi && continue
                cands = Int[]
                for b2 in lo:hi
                    (b2 != a && load[b2] + Wt[i] <= Mc[b2] + 1e-9) && push!(cands, b2)
                end
                isempty(cands) && continue
                b2 = cands[min(length(cands), 1 + floor(Int, h2 * length(cands)))]
                load[a] -= Wt[i]; load[b2] += Wt[i]; per[i] = b2
                done += 1
            else
                j = min(N, 1 + floor(Int, h2 * N))
                per[i] == per[j] && continue
                x = per[i] < per[j] ? i : j
                y = per[i] < per[j] ? j : i
                a = per[x]; b = per[y]
                hx = T
                for sb in succ[x]; hx = min(hx, per[sb]); end
                hx >= b || continue
                ly = 1
                for pb in preds[y]; ly = max(ly, per[pb]); end
                ly <= a || continue
                (x in preds[y]) && continue
                dW = Wt[y] - Wt[x]
                (load[a] + dW <= Mc[a] + 1e-9 && load[b] - dW <= Mc[b] + 1e-9) || continue
                per[x] = b; per[y] = a; load[a] += dW; load[b] -= dW
                done += 1
            end
        end
        return done
    end

    rs = Ref{UInt64}(0x9E3779B97F4A7C15)
    function rnd()
        x = rs[]
        x = xor(x, x << 13); x = xor(x, x >> 7); x = xor(x, x << 17)
        rs[] = x
        return Float64(x >> 11) * (1.0 / 9007199254740992.0)
    end
    rint(n::Int) = min(n, 1 + floor(Int, rnd() * n))
    mk = zeros(Int, N)
    mkc = Ref(0)

    function sarun!(per::Vector{Int}, mem::Vector{Vector{Int}}, pv::Vector{Float64}, load::Vector{Float64}, T0::Float64, T1::Float64, dl::Float64, calibN::Int)
        curv = sum(pv); bestv = curv; bestper = copy(per)
        negs = Float64[]
        t0 = time(); span = max(dl - t0, 1e-6)
        temp = T0
        X = Int[]; Y = Int[]
        iter = 0
        function precok(a::Int, b::Int)
            for m in X; per[m] = b; end
            for m in Y; per[m] = a; end
            ok = true
            for lst in (X, Y), m in lst
                pm = per[m]
                for p in preds[m]
                    if per[p] > pm; ok = false; break; end
                end
                ok || break
                for s in succ[m]
                    if per[s] < pm; ok = false; break; end
                end
                ok || break
            end
            for m in X; per[m] = a; end
            for m in Y; per[m] = b; end
            return ok
        end
        while true
            iter += 1
            if (iter & 63) == 0
                nw = time()
                nw >= dl && break
                temp = T0 * (T1 / T0)^((nw - t0) / span)
            end
            if calibN > 0 && (length(negs) >= calibN || iter > 200 * calibN)
                break
            end
            i = rint(N); a = per[i]
            empty!(X); empty!(Y)
            r = rnd(); b = 0
            if r < 0.7
                lo = 1
                for pb in preds[i]; lo = max(lo, per[pb]); end
                hi = T
                for sb in succ[i]; hi = min(hi, per[sb]); end
                lo >= hi && continue
                k = rint(hi - lo); b = lo + k - 1
                b >= a && (b += 1)
                push!(X, i)
            else
                dir = r < 0.85 ? -1 : 1
                b = a + dir
                (b < 1 || b > T) && continue
                push!(X, i)
                q = 1; big = false
                while q <= length(X)
                    m = X[q]; q += 1
                    nbrs = dir < 0 ? preds[m] : succ[m]
                    for p in nbrs
                        if per[p] == a && !(p in X)
                            push!(X, p)
                            if length(X) > 10; big = true; break; end
                        end
                    end
                    big && break
                end
                big && continue
            end
            wX = 0.0
            for m in X; wX += Wt[m]; end
            fitsNo = load[b] + wX <= Mc[b] + 1e-9
            found = false
            if (!fitsNo || rnd() < 0.5) && !isempty(mem[b])
                Mb = mem[b]; nmb = length(Mb)
                for tr in 1:6
                    j = Mb[rint(nmb)]
                    dW = wX - Wt[j]
                    (load[b] + dW <= Mc[b] + 1e-9 && load[a] - dW <= Mc[a] + 1e-9) || continue
                    push!(Y, j)
                    if precok(a, b)
                        found = true; break
                    end
                    empty!(Y)
                end
            end
            if !found
                fitsNo || continue
                empty!(Y)
                precok(a, b) || continue
            end
            mkc[] += 1; cc = mkc[]
            for m in X; mk[m] = cc; end
            for m in Y; mk[m] = cc; end
            Sa = Int[]
            for m in mem[a]; mk[m] != cc && push!(Sa, m); end
            append!(Sa, Y)
            Sb = Int[]
            for m in mem[b]; mk[m] != cc && push!(Sb, m); end
            append!(Sb, X)
            va = destopt(Sa, a)[1]; vb = destopt(Sb, b)[1]
            del = va + vb - pv[a] - pv[b]
            if calibN > 0
                del < -1e-9 && push!(negs, -del)
                continue
            end
            if del >= 0 || rnd() < exp(del / temp)
                mem[a] = Sa; mem[b] = Sb; pv[a] = va; pv[b] = vb
                dW2 = 0.0
                for m in X; per[m] = b; dW2 += Wt[m]; end
                for m in Y; per[m] = a; dW2 -= Wt[m]; end
                load[a] -= dW2; load[b] += dW2
                curv = sum(pv)
                if curv > bestv + 1e-7
                    bestv = curv; copyto!(bestper, per)
                end
            end
        end
        return (bestv, bestper, iter, negs)
    end

    m_dl = tstart + max(0.05, min(0.92 * budget, budget - 1.0))
    m_xin = zeros(nv)
    for ii in 1:nv
        m_xin[ii] = Float64(get(feasible_solution, vnm[ii], 0.0))
    end
    m_inval = 0.0
    for (vr, cf) in objective_function(mdl).terms
        m_inval += sgn * cf * m_xin[vpos[vr]]
    end
    m_per0 = zeros(Int, N); m_dst0 = zeros(Int, N)
    for ii in 1:nv
        q = vinfo[ii]
        if q[1] > 0 && m_xin[ii] > 0.5
            m_per0[q[1]] = q[2]; m_dst0[q[1]] = q[3]
        end
    end
    m_best = nothing
    m_pool = Any[]
    function pushpool!(r)
        for q in m_pool
            abs(q[1] - r[1]) < 1e-6 && return
        end
        push!(m_pool, r)
        sort!(m_pool, by = z -> -z[1])
        length(m_pool) > 3 && pop!(m_pool)
        return
    end
    if N > 0 && all(p -> p > 0, m_per0)
        m_mem = [Int[] for _ in 1:T]
        for nb in 1:N; push!(m_mem[m_per0[nb]], nb); end
        m_pv = zeros(T)
        for tt in 1:T
            vin = 0.0
            for nb in m_mem[tt]; vin += V[nb, tt, m_dst0[nb]]; end
            vo, dvv = destopt(m_mem[tt], tt)
            if vo > vin + 1e-9
                m_pv[tt] = vo
                for jj in eachindex(m_mem[tt]); m_dst0[m_mem[tt][jj]] = dvv[jj]; end
            else
                m_pv[tt] = vin
            end
        end
        fullls!(m_per0, m_dst0, m_mem, m_pv, m_dl, true)
        m_best = (sum(m_pv), copy(m_per0), copy(m_dst0), m_mem, copy(m_pv))
    end
    m_tB = tstart + 0.08 * (m_dl - tstart)
    m_k = -1
    while N > 0 && time() < m_tB
        r1 = run_variant(m_k)
        m_k += 1
        r1 === nothing && continue
        fullls!(r1[2], r1[3], r1[4], r1[5], m_dl, false)
        pushpool!((sum(r1[5]), r1[2], r1[3], r1[4], r1[5]))
    end
    for q in m_pool
        time() >= m_dl && break
        fullls!(q[2], q[3], q[4], q[5], m_dl, true)
        vq = sum(q[5])
        if m_best === nothing || vq > m_best[1] + 1e-9
            m_best = (vq, copy(q[2]), copy(q[3]), q[4], copy(q[5]))
        end
    end
    m_sa = 0
    m_tS = tstart + 0.75 * (m_dl - tstart)
    if m_best !== nothing && N > 0 && time() < m_tS - 0.05
        sper = copy(m_best[2])
        sev = evaluate(sper)
        smem = sev[3]; spv = sev[4]
        sload = zeros(T)
        for nb in 1:N; sload[sper[nb]] += Wt[nb]; end
        cal = sarun!(sper, smem, spv, sload, 1.0, 1.0, m_tS, 300)
        negs = cal[4]
        T0 = 1e-3 * abs(sum(spv)) + 1.0
        if !isempty(negs)
            sort!(negs)
            T0 = max(negs[div(length(negs) + 1, 2)], 1e-6)
        end
        tnow = time()
        tmid = tnow + 0.6 * max(m_tS - tnow, 0.0)
        r1s = sarun!(sper, smem, spv, sload, T0, T0 * 1e-3, tmid, 0)
        m_sa += r1s[3]
        bper = r1s[2]; bv = r1s[1]
        sper2 = copy(bper)
        sev2 = evaluate(sper2)
        smem2 = sev2[3]; spv2 = sev2[4]
        sload2 = zeros(T)
        for nb in 1:N; sload2[sper2[nb]] += Wt[nb]; end
        r2s = sarun!(sper2, smem2, spv2, sload2, 0.3 * T0, 0.3e-3 * T0, m_tS, 0)
        m_sa += r2s[3]
        if r2s[1] > bv
            bper = r2s[2]; bv = r2s[1]
        end
        fper = copy(bper)
        fev = evaluate(fper)
        fullls!(fper, fev[2], fev[3], fev[4], m_dl, true)
        fv = sum(fev[4])
        if fv > m_best[1] + 1e-9
            m_best = (fv, copy(fper), copy(fev[2]), fev[3], copy(fev[4]))
        end
    end
    m_it = 0
    if m_best !== nothing && N > 0
        curper = copy(m_best[2]); curv = m_best[1]
        noimp = 0
        while time() < m_dl
            m_it += 1
            per2 = copy(curper)
            perturb!(per2, m_it)
            ev = evaluate(per2)
            fullls!(per2, ev[2], ev[3], ev[4], m_dl, true)
            v2 = sum(ev[4])
            if v2 > m_best[1] + 1e-7
                m_best = (v2, copy(per2), copy(ev[2]), ev[3], copy(ev[4]))
                curper = per2; curv = v2; noimp = 0
            else
                noimp += 1
                tau = 0.002 * abs(m_best[1])
                if v2 >= curv - tau
                    curper = per2; curv = v2
                end
                if noimp % 25 == 0
                    curper = copy(m_best[2]); curv = m_best[1]
                end
            end
        end
    end
    if m_best !== nothing && m_best[1] > m_inval + 1e-7
        m_x = buildx(m_best[2], m_best[3])
        if chk(m_x)
            return outdict(m_x, Dict{String,Any}("restarts" => m_k + 1, "ils" => m_it, "sa" => m_sa, "obj" => sgn * m_best[1], "input_obj" => sgn * m_inval))
        end
    end
    m_out = Dict{String,Float64}()
    for (k2, v2) in feasible_solution
        m_out[String(k2)] = Float64(v2)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => m_out, "diagnostics" => Dict{String,Any}("restarts" => m_k + 1, "ils" => m_it, "sa" => m_sa, "kept_input" => true))
end
