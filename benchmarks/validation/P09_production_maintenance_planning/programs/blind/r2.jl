function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    tend = t0 + max(0.3, 0.3 * budget)
    m = lr.original.model
    vnames = lr.original.variable_names
    function vkey(nm::AbstractString)
        p = split(nm, '_')
        if length(p) == 3
            a = tryparse(Int, p[2]); b = tryparse(Int, p[3])
            (a === nothing || b === nothing) && return (0, 0, 0)
            p[1] == "y" && return (1, a, b)
            p[1] == "x" && return (2, a, b)
            p[1] == "I" && return (3, a, b)
            p[1] == "r" && return (4, a, b)
            p[1] == "z" && return (6, a, b)
        elseif length(p) == 2 && p[1] == "alpha"
            a = tryparse(Int, p[2])
            a === nothing && return (0, 0, 0)
            return (5, a, 0)
        end
        return (0, 0, 0)
    end
    ni = 0; nt = 0
    keys_ = Vector{Tuple{Int,Int,Int}}(undef, length(vnames))
    for (q, nm) in enumerate(vnames)
        kk = vkey(nm); keys_[q] = kk
        if 1 <= kk[1] <= 4
            ni = max(ni, kk[2]); nt = max(nt, kk[3])
        elseif kk[1] == 5
            nt = max(nt, kk[2])
        elseif kk[1] == 6
            nt = max(nt, kk[3])
        end
    end
    f = zeros(ni, nt); pc = zeros(ni, nt); hc = zeros(ni, nt); phi = zeros(ni, nt)
    d = zeros(ni, nt); M = fill(-1.0, ni, nt); rho = zeros(ni, nt)
    K = fill(1e18, nt); dpr = zeros(nt); cpr = zeros(nt)
    zc = zeros(nt, nt); zk = zeros(nt, nt)
    fix1 = fill(false, nt); fix0 = fill(false, nt)
    wins = Tuple{Int,Int}[]
    for (v, c) in objective_function(m).terms
        kk = vkey(name(v))
        if kk[1] == 1; f[kk[2], kk[3]] += c
        elseif kk[1] == 2; pc[kk[2], kk[3]] += c
        elseif kk[1] == 3; hc[kk[2], kk[3]] += c
        elseif kk[1] == 4; phi[kk[2], kk[3]] += c
        elseif kk[1] == 5; cpr[kk[2]] += c
        elseif kk[1] == 6; zc[kk[2], kk[3]] += c
        end
    end
    for (F, S) in list_of_constraint_types(m)
        F == AffExpr || continue
        for cref in all_constraints(m, F, S)
            co = constraint_object(cref)
            st = co.set
            rhs = 0.0; iseq = false
            if st isa MOI.EqualTo
                rhs = st.value; iseq = true
            elseif st isa MOI.LessThan
                rhs = st.upper
            elseif st isa MOI.GreaterThan
                rhs = st.lower
            else
                continue
            end
            cn = name(cref)
            fn = co.func
            if startswith(cn, "bal_")
                p = split(cn, '_')
                if length(p) == 3
                    a = tryparse(Int, p[2]); b = tryparse(Int, p[3])
                    if a !== nothing && b !== nothing && 1 <= a <= ni && 1 <= b <= nt
                        d[a, b] = rhs
                    end
                end
            elseif startswith(cn, "cap_")
                b = tryparse(Int, cn[5:end])
                if b !== nothing && 1 <= b <= nt
                    K[b] = rhs
                    for (v, c) in fn.terms
                        kk = vkey(name(v))
                        if kk[1] == 2
                            rho[kk[2], b] += c
                        elseif kk[1] == 5
                            dpr[b] += c
                        elseif kk[1] == 6
                            zk[kk[2], b] += c
                        end
                    end
                end
            elseif startswith(cn, "setup_link_")
                p = split(cn, '_')
                if length(p) == 4
                    a = tryparse(Int, p[3]); b = tryparse(Int, p[4])
                    if a !== nothing && b !== nothing && 1 <= a <= ni && 1 <= b <= nt
                        for (v, c) in fn.terms
                            kk = vkey(name(v))
                            if kk[1] == 1
                                M[a, b] = -c
                            end
                        end
                    end
                end
            elseif startswith(cn, "pm_window_")
                lo = typemax(Int); hi = 0
                for (v, c) in fn.terms
                    kk = vkey(name(v))
                    if kk[1] == 5
                        lo = min(lo, kk[2]); hi = max(hi, kk[2])
                    end
                end
                if hi >= lo
                    push!(wins, (lo, hi))
                end
            elseif iseq && length(fn.terms) == 1
                for (v, c) in fn.terms
                    kk = vkey(name(v))
                    if kk[1] == 5 && abs(c) > 1e-12
                        val = (rhs - fn.constant) / c
                        if abs(val - 1.0) < 1e-6
                            fix1[kk[2]] = true
                        elseif abs(val) < 1e-6
                            fix0[kk[2]] = true
                        end
                    end
                end
            end
        end
    end
    for i in 1:ni, t in 1:nt
        if M[i, t] < 0.0
            s = 0.0
            for kk in t:nt; s += d[i, kk]; end
            M[i, t] = s
        end
    end
    winAt = [Int[] for _ in 1:nt]; endAt = [Int[] for _ in 1:nt]
    for (w, lh) in enumerate(wins)
        lo, hi = lh
        for t in max(lo, 1):min(hi, nt); push!(winAt[t], w); end
        if 1 <= hi <= nt; push!(endAt[hi], w); end
    end
    function maint_dp(lam::Vector{Float64}, capchk::Bool)
        INF = Inf
        V = fill(INF, nt, nt + 1)
        Pj = zeros(Int, nt, nt + 1)
        if !fix0[1] && (!capchk || dpr[1] <= K[1] + 1e-9)
            V[1, 2] = cpr[1] + lam[1] * dpr[1]
        end
        if !fix1[1]; V[1, 1] = 0.0; end
        for w in endAt[1]
            lo = wins[w][1]
            for j in 0:min(lo - 1, nt); V[1, j + 1] = INF; end
        end
        for t in 2:nt
            for j in 0:(t - 1)
                v = V[t - 1, j + 1]
                v < INF || continue
                if !fix1[t]
                    if j == 0
                        if v < V[t, 1]; V[t, 1] = v; Pj[t, 1] = 0; end
                    elseif !capchk || zk[j, t] <= K[t] + 1e-9
                        nv = v + zc[j, t] + lam[t] * zk[j, t]
                        if nv < V[t, j + 1]; V[t, j + 1] = nv; Pj[t, j + 1] = j; end
                    end
                end
                if !fix0[t] && j != t - 1 && (!capchk || dpr[t] <= K[t] + 1e-9)
                    ok = true
                    for w in winAt[t]
                        if j >= wins[w][1]; ok = false; break; end
                    end
                    if ok
                        nv = v + cpr[t] + lam[t] * dpr[t]
                        if nv < V[t, t + 1]; V[t, t + 1] = nv; Pj[t, t + 1] = j; end
                    end
                end
            end
            for w in endAt[t]
                lo = wins[w][1]
                for j in 0:min(lo - 1, nt); V[t, j + 1] = INF; end
            end
        end
        bj = -1; bv = INF
        for j in 0:nt
            if V[nt, j + 1] < bv; bv = V[nt, j + 1]; bj = j; end
        end
        al = fill(false, nt)
        if bj < 0; return (al, INF); end
        j = bj
        for t in nt:-1:1
            if j == t; al[t] = true; end
            if t > 1; j = Pj[t, j + 1]; end
        end
        return (al, bv)
    end
    function maint_eval(al::Vector{Bool})
        use = zeros(nt); cost = 0.0; last = 0
        for t in 1:nt
            if al[t]
                use[t] = dpr[t]; cost += cpr[t]; last = t
            elseif last >= 1
                use[t] = zk[last, t]; cost += zc[last, t]
            end
        end
        return use, cost
    end
    function item_dp!(Yr::Matrix{Bool}, Xr::Matrix{Float64}, i::Int, lam::Vector{Float64})
        Fv = zeros(nt + 1); ch = zeros(Int, nt)
        segc = zeros(nt, nt)
        for s in 1:nt
            u = pc[i, s] + lam[s] * rho[i, s]
            Hc = 0.0; acc = f[i, s]
            for tau in s:nt
                if tau > s; Hc += hc[i, tau - 1]; end
                acc += min(u + Hc, phi[i, tau]) * d[i, tau]
                segc[s, tau] = acc
            end
        end
        for t in 1:nt
            bv = Fv[t] + phi[i, t] * d[i, t]; bs = 0
            for s in 1:t
                v = Fv[s] + segc[s, t]
                if v < bv - 1e-12; bv = v; bs = s; end
            end
            Fv[t + 1] = bv; ch[t] = bs
        end
        t = nt
        while t >= 1
            s = ch[t]
            if s == 0
                t -= 1
            else
                Yr[i, s] = true
                u = pc[i, s] + lam[s] * rho[i, s]; Hc = 0.0
                for tau in s:t
                    if tau > s; Hc += hc[i, tau - 1]; end
                    if u + Hc < phi[i, tau]; Xr[i, s] += d[i, tau]; end
                end
                t = s - 1
            end
        end
        return Fv[nt + 1]
    end
    G = zeros(ni, nt, nt)
    ordl = Tuple{Float64,Int,Int,Int,Int}[]
    for i in 1:ni, s in 1:nt
        Hc = 0.0
        for tau in s:nt
            if tau > s; Hc += hc[i, tau - 1]; end
            gn = phi[i, tau] - pc[i, s] - Hc
            G[i, s, tau] = gn
            (d[i, tau] > 1e-12 && gn > 1e-9) || continue
            rh = rho[i, s]
            sc = rh > 1e-12 ? gn / rh : gn * 1e6
            push!(ordl, (-sc, tau - s, i, s, tau))
        end
    end
    sort!(ordl)
    nO = length(ordl)
    oI = [c[3] for c in ordl]; oS = [c[4] for c in ordl]; oT = [c[5] for c in ordl]; oSc = [-c[1] for c in ordl]
    function repair(al::Vector{Bool}, Y::Matrix{Bool})
        use, mcost = maint_eval(al)
        Rc = zeros(nt)
        for t in 1:nt; Rc[t] = max(0.0, K[t] - use[t]); end
        dem = copy(d)
        xc = zeros(ni, nt)
        for i in 1:ni, s in 1:nt
            if Y[i, s]; xc[i, s] = M[i, s]; end
        end
        rI = Int[]; rS = Int[]; rT = Int[]; rA = Float64[]
        perS = [Int[] for _ in 1:nt]
        failed = fill(false, nt)
        for k in 1:nO
            i = oI[k]; s = oS[k]
            Y[i, s] || continue
            tau = oT[k]
            dem[i, tau] > 1e-9 || continue
            xc[i, s] > 1e-9 || continue
            rh = rho[i, s]
            want = min(dem[i, tau], xc[i, s])
            if rh > 1e-12 && !failed[s] && Rc[s] < rh * want - 1e-9
                need = rh * want - Rc[s]
                need0 = need
                sc = oSc[k]
                for rr in perS[s]
                    need <= 1e-9 && break
                    a = rA[rr]
                    a > 1e-9 || continue
                    j = rI[rr]; tj = rT[rr]
                    rj = rho[j, s]
                    rj > 1e-12 || continue
                    for s2 in tj:-1:1
                        s2 == s && continue
                        (Y[j, s2] && xc[j, s2] > 1e-9 && Rc[s2] > 1e-9) || continue
                        g2 = G[j, s2, tj]
                        g2 > 1e-9 || continue
                        loss = G[j, s, tj] - g2
                        if loss > 1e-12 && loss / rj >= sc; continue; end
                        r2 = rho[j, s2]
                        q = min(a, xc[j, s2], need / rj)
                        if r2 > 1e-12; q = min(q, Rc[s2] / r2); end
                        q > 1e-9 || continue
                        rA[rr] -= q; a -= q
                        push!(rI, j); push!(rS, s2); push!(rT, tj); push!(rA, q); push!(perS[s2], length(rA))
                        xc[j, s] += q; xc[j, s2] -= q
                        Rc[s] += rj * q
                        Rc[s2] = max(0.0, Rc[s2] - r2 * q)
                        need -= rj * q
                        (a <= 1e-9 || need <= 1e-9) && break
                    end
                end
                if need >= need0 - 1e-9; failed[s] = true; end
            end
            amt = want
            if rh > 1e-12; amt = min(amt, Rc[s] / rh); end
            amt > 1e-9 || continue
            dem[i, tau] -= amt; xc[i, s] -= amt
            if rh > 1e-12; Rc[s] = max(0.0, Rc[s] - rh * amt); end
            push!(rI, i); push!(rS, s); push!(rT, tau); push!(rA, amt); push!(perS[s], length(rA))
        end
        X = zeros(ni, nt); sv = zeros(ni, nt)
        for rr in eachindex(rA)
            a = rA[rr]
            a > 0.0 || continue
            X[rI[rr], rS[rr]] += a; sv[rI[rr], rT[rr]] += a
        end
        Y2 = copy(Y)
        Iv = zeros(ni, nt); Rr = zeros(ni, nt)
        obj = mcost
        for i in 1:ni
            prev = 0.0
            for t in 1:nt
                if Y2[i, t] && X[i, t] <= 1e-9; Y2[i, t] = false; X[i, t] = 0.0; end
                cv = prev + X[i, t] - sv[i, t]
                if cv < 0.0; cv = 0.0; end
                Iv[i, t] = cv
                Rr[i, t] = max(0.0, d[i, t] - sv[i, t])
                prev = cv
                obj += (Y2[i, t] ? f[i, t] : 0.0) + pc[i, t] * X[i, t] + hc[i, t] * cv + phi[i, t] * Rr[i, t]
            end
        end
        return (obj, al, Y2, X, Iv, Rr)
    end
    function build(al, Y, X, Iv, Rr)
        last = zeros(Int, nt); lp = 0
        for t in 1:nt
            last[t] = lp
            if al[t]; lp = t; end
        end
        vd = Dict{String,Float64}()
        for (q, nm) in enumerate(vnames)
            kk = keys_[q]; v = 0.0
            if kk[1] == 1
                v = Y[kk[2], kk[3]] ? 1.0 : 0.0
            elseif kk[1] == 2
                v = X[kk[2], kk[3]]
            elseif kk[1] == 3
                v = Iv[kk[2], kk[3]]
            elseif kk[1] == 4
                v = Rr[kk[2], kk[3]]
            elseif kk[1] == 5
                v = al[kk[2]] ? 1.0 : 0.0
            elseif kk[1] == 6
                j = kk[2]; t = kk[3]
                v = (!al[t] && last[t] == j) ? 1.0 : 0.0
            end
            vd[nm] = v
        end
        return vd
    end
    function valid_al(al::Vector{Bool})
        for t in 1:nt
            if al[t] && fix0[t]; return false; end
            if !al[t] && fix1[t]; return false; end
            if t > 1 && al[t] && al[t - 1]; return false; end
        end
        for (lo, hi) in wins
            c = 0
            for t in max(lo, 1):min(hi, nt); c += al[t] ? 1 : 0; end
            c == 1 || return false
        end
        use, _ = maint_eval(al)
        for t in 1:nt
            use[t] <= K[t] + 1e-9 || return false
        end
        return true
    end
    function ls(cur0, tlim)
        lc = cur0
        improved = true
        while improved && time() < tlim
            improved = false
            for i in 1:ni, s in 1:nt
                time() >= tlim && break
                Y = lc[3]; al = lc[2]
                Y[i, s] || continue
                Yt = copy(Y); Yt[i, s] = false
                rt = repair(al, Yt)
                if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; continue; end
                moved = false
                for ds in (-1, 1, -2, 2, -3, 3, -4, 4)
                    s2 = s + ds
                    (1 <= s2 <= nt) || continue
                    Y[i, s2] && continue
                    Yt = copy(Y); Yt[i, s] = false; Yt[i, s2] = true
                    rt = repair(al, Yt)
                    if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; moved = true; break; end
                end
                moved && continue
                for j in 1:ni
                    j == i && continue
                    Y[j, s] && continue
                    Yt = copy(Y); Yt[i, s] = false; Yt[j, s] = true
                    rt = repair(al, Yt)
                    if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; break; end
                end
            end
            for i in 1:ni, s in 1:nt
                time() >= tlim && break
                Y = lc[3]
                Y[i, s] && continue
                Yt = copy(Y); Yt[i, s] = true
                rt = repair(lc[2], Yt)
                if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; end
            end
            for t in 1:nt
                time() >= tlim && break
                al = lc[2]
                cands = Vector{Vector{Bool}}()
                if al[t]
                    for dl in (-2, -1, 1, 2)
                        t2 = t + dl
                        (1 <= t2 <= nt) || continue
                        al[t2] && continue
                        a2 = copy(al); a2[t] = false; a2[t2] = true; push!(cands, a2)
                    end
                    a2 = copy(al); a2[t] = false; push!(cands, a2)
                else
                    a2 = copy(al); a2[t] = true; push!(cands, a2)
                end
                for a2 in cands
                    valid_al(a2) || continue
                    rt = repair(a2, lc[3])
                    if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; break; end
                end
            end
        end
        return lc
    end
    best = Ref{Any}(nothing)
    function lagr!(lam::Vector{Float64}, tlim::Float64, dopol::Bool, ptime::Float64)
        theta = 2.0; nimp = 0; bestL = -Inf
        prevY = fill(false, 0, 0); prevAl = fill(false, 0)
        it = 0
        while it < 3 || time() < tlim
            it += 1
            al, mv = maint_dp(lam, true)
            if !isfinite(mv); al, mv = maint_dp(lam, false); end
            Yr = fill(false, ni, nt); Xr = zeros(ni, nt)
            L = mv
            for i in 1:ni; L += item_dp!(Yr, Xr, i, lam); end
            for t in 1:nt; L -= lam[t] * K[t]; end
            use, _ = maint_eval(al)
            g = zeros(nt)
            for t in 1:nt
                sg = use[t] - K[t]
                for i in 1:ni; sg += rho[i, t] * Xr[i, t]; end
                g[t] = sg
            end
            if L > bestL + 1e-9 * max(1.0, abs(bestL))
                bestL = L; nimp = 0
            else
                nimp += 1
                if nimp >= 8; theta *= 0.5; nimp = 0; end
            end
            if theta < 1e-4; theta = 1.0; end
            if Yr != prevY || al != prevAl
                rt = repair(al, Yr)
                if rt[1] < best[][1] - 1e-9
                    if dopol; rt = ls(rt, min(tlim, time() + ptime)); end
                    best[] = rt
                end
                prevY = Yr; prevAl = al
            end
            nrm = 0.0
            for t in 1:nt
                gt = (lam[t] <= 0.0 && g[t] < 0.0) ? 0.0 : g[t]
                g[t] = gt; nrm += gt * gt
            end
            nrm < 1e-12 && break
            UB = best[][1]
            gap = max(UB - L, 1e-6 * max(1.0, abs(UB)))
            step = theta * gap / nrm
            for t in 1:nt; lam[t] = max(0.0, lam[t] + step * g[t]); end
        end
        return bestL
    end
    al0, mv0 = maint_dp(zeros(nt), true)
    if !isfinite(mv0); al0, mv0 = maint_dp(zeros(nt), false); end
    best[] = repair(al0, fill(false, ni, nt))
    lamv = zeros(nt)
    bl = lagr!(lamv, tend, true, 0.4)
    rb = best[]
    vout = build(rb[2], rb[3], rb[4], rb[5], rb[6])
    return Dict{String,Any}("method" => "agent_generated", "variables" => vout, "diagnostics" => Dict{String,Any}("obj" => Float64(rb[1]), "lb" => (isfinite(bl) ? bl : 0.0)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    tend = t0 + max(0.2, 0.9 * budget - 0.5)
    m = lr.original.model
    vnames = lr.original.variable_names
    function vkey(nm::AbstractString)
        p = split(nm, '_')
        if length(p) == 3
            a = tryparse(Int, p[2]); b = tryparse(Int, p[3])
            (a === nothing || b === nothing) && return (0, 0, 0)
            p[1] == "y" && return (1, a, b)
            p[1] == "x" && return (2, a, b)
            p[1] == "I" && return (3, a, b)
            p[1] == "r" && return (4, a, b)
            p[1] == "z" && return (6, a, b)
        elseif length(p) == 2 && p[1] == "alpha"
            a = tryparse(Int, p[2])
            a === nothing && return (0, 0, 0)
            return (5, a, 0)
        end
        return (0, 0, 0)
    end
    ni = 0; nt = 0
    keys_ = Vector{Tuple{Int,Int,Int}}(undef, length(vnames))
    for (q, nm) in enumerate(vnames)
        kk = vkey(nm); keys_[q] = kk
        if 1 <= kk[1] <= 4
            ni = max(ni, kk[2]); nt = max(nt, kk[3])
        elseif kk[1] == 5
            nt = max(nt, kk[2])
        elseif kk[1] == 6
            nt = max(nt, kk[3])
        end
    end
    f = zeros(ni, nt); pc = zeros(ni, nt); hc = zeros(ni, nt); phi = zeros(ni, nt)
    d = zeros(ni, nt); M = fill(-1.0, ni, nt); rho = zeros(ni, nt)
    K = fill(1e18, nt); dpr = zeros(nt); cpr = zeros(nt)
    zc = zeros(nt, nt); zk = zeros(nt, nt)
    fix1 = fill(false, nt); fix0 = fill(false, nt)
    wins = Tuple{Int,Int}[]
    for (v, c) in objective_function(m).terms
        kk = vkey(name(v))
        if kk[1] == 1; f[kk[2], kk[3]] += c
        elseif kk[1] == 2; pc[kk[2], kk[3]] += c
        elseif kk[1] == 3; hc[kk[2], kk[3]] += c
        elseif kk[1] == 4; phi[kk[2], kk[3]] += c
        elseif kk[1] == 5; cpr[kk[2]] += c
        elseif kk[1] == 6; zc[kk[2], kk[3]] += c
        end
    end
    for (F, S) in list_of_constraint_types(m)
        F == AffExpr || continue
        for cref in all_constraints(m, F, S)
            co = constraint_object(cref)
            st = co.set
            rhs = 0.0; iseq = false
            if st isa MOI.EqualTo
                rhs = st.value; iseq = true
            elseif st isa MOI.LessThan
                rhs = st.upper
            elseif st isa MOI.GreaterThan
                rhs = st.lower
            else
                continue
            end
            cn = name(cref)
            fn = co.func
            if startswith(cn, "bal_")
                p = split(cn, '_')
                if length(p) == 3
                    a = tryparse(Int, p[2]); b = tryparse(Int, p[3])
                    if a !== nothing && b !== nothing && 1 <= a <= ni && 1 <= b <= nt
                        d[a, b] = rhs
                    end
                end
            elseif startswith(cn, "cap_")
                b = tryparse(Int, cn[5:end])
                if b !== nothing && 1 <= b <= nt
                    K[b] = rhs
                    for (v, c) in fn.terms
                        kk = vkey(name(v))
                        if kk[1] == 2
                            rho[kk[2], b] += c
                        elseif kk[1] == 5
                            dpr[b] += c
                        elseif kk[1] == 6
                            zk[kk[2], b] += c
                        end
                    end
                end
            elseif startswith(cn, "setup_link_")
                p = split(cn, '_')
                if length(p) == 4
                    a = tryparse(Int, p[3]); b = tryparse(Int, p[4])
                    if a !== nothing && b !== nothing && 1 <= a <= ni && 1 <= b <= nt
                        for (v, c) in fn.terms
                            kk = vkey(name(v))
                            if kk[1] == 1
                                M[a, b] = -c
                            end
                        end
                    end
                end
            elseif startswith(cn, "pm_window_")
                lo = typemax(Int); hi = 0
                for (v, c) in fn.terms
                    kk = vkey(name(v))
                    if kk[1] == 5
                        lo = min(lo, kk[2]); hi = max(hi, kk[2])
                    end
                end
                if hi >= lo
                    push!(wins, (lo, hi))
                end
            elseif iseq && length(fn.terms) == 1
                for (v, c) in fn.terms
                    kk = vkey(name(v))
                    if kk[1] == 5 && abs(c) > 1e-12
                        val = (rhs - fn.constant) / c
                        if abs(val - 1.0) < 1e-6
                            fix1[kk[2]] = true
                        elseif abs(val) < 1e-6
                            fix0[kk[2]] = true
                        end
                    end
                end
            end
        end
    end
    for i in 1:ni, t in 1:nt
        if M[i, t] < 0.0
            s = 0.0
            for kk in t:nt; s += d[i, kk]; end
            M[i, t] = s
        end
    end
    function maint_eval(al::Vector{Bool})
        use = zeros(nt); cost = 0.0; last = 0
        for t in 1:nt
            if al[t]
                use[t] = dpr[t]; cost += cpr[t]; last = t
            elseif last >= 1
                use[t] = zk[last, t]; cost += zc[last, t]
            end
        end
        return use, cost
    end
    G = zeros(ni, nt, nt)
    ordl = Tuple{Float64,Int,Int,Int,Int}[]
    for i in 1:ni, s in 1:nt
        Hc = 0.0
        for tau in s:nt
            if tau > s; Hc += hc[i, tau - 1]; end
            gn = phi[i, tau] - pc[i, s] - Hc
            G[i, s, tau] = gn
            (d[i, tau] > 1e-12 && gn > 1e-9) || continue
            rh = rho[i, s]
            sc = rh > 1e-12 ? gn / rh : gn * 1e6
            push!(ordl, (-sc, tau - s, i, s, tau))
        end
    end
    sort!(ordl)
    nO = length(ordl)
    oI = [c[3] for c in ordl]; oS = [c[4] for c in ordl]; oT = [c[5] for c in ordl]
    Fb = zeros(ni, nt, nt); mtb = zeros(Int, ni, nt)
    visb = fill(false, nt); parb = zeros(Int, nt); parjb = zeros(Int, nt); qb = zeros(Int, nt)
    function repair(al::Vector{Bool}, Y::Matrix{Bool})
        use, mcost = maint_eval(al)
        Rc = zeros(nt)
        for t in 1:nt; Rc[t] = max(0.0, K[t] - use[t]); end
        dem = copy(d)
        FF = Fb; fill!(FF, 0.0)
        mt = mtb; fill!(mt, 0)
        dead = fill(false, nt)
        vis = visb; par = parb; parj = parjb; queue = qb
        for k in 1:nO
            i = oI[k]; s = oS[k]
            Y[i, s] || continue
            tau = oT[k]
            dem[i, tau] > 1e-9 || continue
            rh = rho[i, s]
            want = dem[i, tau]
            if rh > 1e-12 && !dead[s] && Rc[s] < rh * want - 1e-9
                need = rh * want - Rc[s]
                guard = 0
                while need > 1e-9 && guard < 4 * nt + 20
                    guard += 1
                    fill!(vis, false); vis[s] = true
                    head = 1; tail = 1; queue[1] = s; found = 0
                    while head <= tail && found == 0
                        pp = queue[head]; head += 1
                        for jj in 1:ni
                            mj = mt[jj, pp]
                            mj > 0 || continue
                            rj = rho[jj, pp]
                            rj > 1e-12 || continue
                            for qq in 1:mj
                                (qq == pp || vis[qq] || !Y[jj, qq]) && continue
                                abs(rho[jj, qq] - rj) <= 1e-12 * max(1.0, rj) || continue
                                ok = false
                                for tp in max(pp, qq):mj
                                    if FF[jj, pp, tp] > 1e-12 && G[jj, qq, tp] >= G[jj, pp, tp] - 1e-9
                                        ok = true; break
                                    end
                                end
                                ok || continue
                                vis[qq] = true; par[qq] = pp; parj[qq] = jj
                                if Rc[qq] > 1e-7
                                    found = qq; break
                                end
                                if !dead[qq]
                                    tail += 1; queue[tail] = qq
                                end
                            end
                            found != 0 && break
                        end
                    end
                    if found == 0
                        for idx in 1:tail; dead[queue[idx]] = true; end
                        break
                    end
                    ba = min(need, Rc[found])
                    q = found
                    while q != s
                        p = par[q]; j = parj[q]
                        av = 0.0
                        for tp in max(p, q):mt[j, p]
                            if FF[j, p, tp] > 1e-12 && G[j, q, tp] >= G[j, p, tp] - 1e-9
                                av += FF[j, p, tp]
                            end
                        end
                        ba = min(ba, av * rho[j, p])
                        q = p
                    end
                    ba > 1e-12 || break
                    if dead[found]; fill!(dead, false); end
                    Rc[found] = max(0.0, Rc[found] - ba)
                    q = found
                    while q != s
                        p = par[q]; j = parj[q]
                        u = ba / rho[j, p]
                        for tp in max(p, q):mt[j, p]
                            u > 1e-14 || break
                            fv = FF[j, p, tp]
                            if fv > 1e-12 && G[j, q, tp] >= G[j, p, tp] - 1e-9
                                mv = min(fv, u)
                                FF[j, p, tp] = fv - mv
                                FF[j, q, tp] += mv
                                u -= mv
                                if tp > mt[j, q]; mt[j, q] = tp; end
                            end
                        end
                        mm = mt[j, p]
                        while mm > 0 && FF[j, p, mm] <= 1e-12; mm -= 1; end
                        mt[j, p] = mm
                        q = p
                    end
                    Rc[s] += ba
                    need -= ba
                end
            end
            amt = want
            if rh > 1e-12; amt = min(amt, Rc[s] / rh); end
            amt > 1e-9 || continue
            if dead[s]; fill!(dead, false); end
            dem[i, tau] -= amt
            if rh > 1e-12; Rc[s] = max(0.0, Rc[s] - rh * amt); end
            FF[i, s, tau] += amt
            if tau > mt[i, s]; mt[i, s] = tau; end
        end
        X = zeros(ni, nt); sv = zeros(ni, nt)
        for i in 1:ni, s in 1:nt
            mt[i, s] > 0 || continue
            for tau in s:mt[i, s]
                a = FF[i, s, tau]
                a > 0.0 || continue
                X[i, s] += a; sv[i, tau] += a
            end
        end
        Y2 = copy(Y)
        Iv = zeros(ni, nt); Rr = zeros(ni, nt)
        obj = mcost
        for i in 1:ni
            prev = 0.0
            for t in 1:nt
                if Y2[i, t] && X[i, t] <= 1e-9; Y2[i, t] = false; X[i, t] = 0.0; end
                cv = prev + X[i, t] - sv[i, t]
                if cv < 0.0; cv = 0.0; end
                Iv[i, t] = cv
                Rr[i, t] = max(0.0, d[i, t] - sv[i, t])
                prev = cv
                obj += (Y2[i, t] ? f[i, t] : 0.0) + pc[i, t] * X[i, t] + hc[i, t] * cv + phi[i, t] * Rr[i, t]
            end
        end
        return (obj, al, Y2, X, Iv, Rr)
    end
    function build(al, Y, X, Iv, Rr)
        last = zeros(Int, nt); lp = 0
        for t in 1:nt
            last[t] = lp
            if al[t]; lp = t; end
        end
        vd = Dict{String,Float64}()
        for (q, nm) in enumerate(vnames)
            kk = keys_[q]; v = 0.0
            if kk[1] == 1
                v = Y[kk[2], kk[3]] ? 1.0 : 0.0
            elseif kk[1] == 2
                v = X[kk[2], kk[3]]
            elseif kk[1] == 3
                v = Iv[kk[2], kk[3]]
            elseif kk[1] == 4
                v = Rr[kk[2], kk[3]]
            elseif kk[1] == 5
                v = al[kk[2]] ? 1.0 : 0.0
            elseif kk[1] == 6
                j = kk[2]; t = kk[3]
                v = (!al[t] && last[t] == j) ? 1.0 : 0.0
            end
            vd[nm] = v
        end
        return vd
    end
    function feas(vd)
        for (F_, S_) in list_of_constraint_types(m)
            F_ == AffExpr || continue
            for cref in all_constraints(m, F_, S_)
                co = constraint_object(cref)
                fn = co.func; st = co.set
                v = fn.constant
                for (var, c) in fn.terms
                    v += c * get(vd, name(var), 0.0)
                end
                if st isa MOI.EqualTo
                    abs(v - st.value) <= 1e-6 * max(1.0, abs(st.value)) || return false
                elseif st isa MOI.LessThan
                    v <= st.upper + 1e-6 * max(1.0, abs(st.upper)) || return false
                elseif st isa MOI.GreaterThan
                    v >= st.lower - 1e-6 * max(1.0, abs(st.lower)) || return false
                end
            end
        end
        for (_, v) in vd
            (isfinite(v) && v >= -1e-9) || return false
        end
        return true
    end
    function valid_al(al::Vector{Bool})
        for t in 1:nt
            if al[t] && fix0[t]; return false; end
            if !al[t] && fix1[t]; return false; end
            if t > 1 && al[t] && al[t - 1]; return false; end
        end
        for (lo, hi) in wins
            c = 0
            for t in max(lo, 1):min(hi, nt); c += al[t] ? 1 : 0; end
            c == 1 || return false
        end
        use, _ = maint_eval(al)
        for t in 1:nt
            use[t] <= K[t] + 1e-9 || return false
        end
        return true
    end
    function ls(cur0, tlim)
        lc = cur0
        improved = true
        while improved && time() < tlim
            improved = false
            for i in 1:ni, s in 1:nt
                time() >= tlim && break
                Y = lc[3]; al = lc[2]
                Y[i, s] || continue
                Yt = copy(Y); Yt[i, s] = false
                rt = repair(al, Yt)
                if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; continue; end
                moved = false
                for ds in (-1, 1, -2, 2, -3, 3, -4, 4)
                    s2 = s + ds
                    (1 <= s2 <= nt) || continue
                    Y[i, s2] && continue
                    Yt = copy(Y); Yt[i, s] = false; Yt[i, s2] = true
                    rt = repair(al, Yt)
                    if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; moved = true; break; end
                end
                moved && continue
                for j in 1:ni
                    j == i && continue
                    Y[j, s] && continue
                    Yt = copy(Y); Yt[i, s] = false; Yt[j, s] = true
                    rt = repair(al, Yt)
                    if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; break; end
                end
            end
            for i in 1:ni, s in 1:nt
                time() >= tlim && break
                Y = lc[3]
                Y[i, s] && continue
                Yt = copy(Y); Yt[i, s] = true
                rt = repair(lc[2], Yt)
                if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; end
            end
            for t in 1:nt
                time() >= tlim && break
                al = lc[2]
                cands = Vector{Vector{Bool}}()
                if al[t]
                    for dl in (-2, -1, 1, 2)
                        t2 = t + dl
                        (1 <= t2 <= nt) || continue
                        al[t2] && continue
                        a2 = copy(al); a2[t] = false; a2[t2] = true; push!(cands, a2)
                    end
                    a2 = copy(al); a2[t] = false; push!(cands, a2)
                else
                    a2 = copy(al); a2[t] = true; push!(cands, a2)
                end
                for a2 in cands
                    valid_al(a2) || continue
                    rt = repair(a2, lc[3])
                    if rt[1] < lc[1] - 1e-7; lc = rt; improved = true; break; end
                end
            end
        end
        return lc
    end
    sd = Ref{UInt64}(0x2545F4914F6CDD1D)
    function rnd(n::Int)
        xx = sd[]
        xx = xx * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        sd[] = xx
        return Int((xx >> 33) % UInt64(max(n, 1))) + 1
    end
    function kick(c)
        al = copy(c[2]); Y = copy(c[3])
        typ = rnd(6)
        act = [(i, s) for i in 1:ni, s in 1:nt if Y[i, s]]
        if typ == 1
            nk = rnd(3)
            for _ in 1:nk
                isempty(act) && break
                p = rnd(length(act)); i, s = act[p]; Y[i, s] = false; deleteat!(act, p)
            end
        elseif typ == 2
            for _ in 1:rnd(2)
                isempty(act) && break
                p = rnd(length(act)); i, s = act[p]; deleteat!(act, p)
                Y[i, s] = false
                s2 = min(nt, max(1, s + rnd(9) - 5))
                Y[i, s2] = true
            end
        elseif typ == 3
            for _ in 1:rnd(2)
                isempty(act) && break
                p = rnd(length(act)); i, s = act[p]; deleteat!(act, p)
                Y[i, s] = false
                Y[rnd(ni), s] = true
            end
        elseif typ == 4
            for _ in 1:rnd(2)
                Y[rnd(ni), rnd(nt)] = true
            end
            if !isempty(act)
                p = rnd(length(act)); i, s = act[p]; Y[i, s] = false
            end
        elseif typ == 5
            for _ in 1:12
                t = rnd(nt)
                al[t] || continue
                t2 = t + rnd(5) - 3
                (t2 != t && 1 <= t2 <= nt && !al[t2]) || continue
                a2 = copy(al); a2[t] = false; a2[t2] = true
                if valid_al(a2); al = a2; break; end
            end
            if !isempty(act)
                p = rnd(length(act)); i, s = act[p]; Y[i, s] = false
            end
        else
            if nt >= 2
                s0 = rnd(nt - 1)
                for i in 1:ni; Y[i, s0] = false; Y[i, s0 + 1] = false; end
            end
        end
        return repair(al, Y)
    end
    fs = feasible_solution
    fobj = 0.0
    for (v, c) in objective_function(m).terms
        fobj += c * Float64(get(fs, name(v), 0.0))
    end
    alf = fill(false, nt); Yf = fill(false, ni, nt)
    for (q, nm) in enumerate(vnames)
        kk = keys_[q]
        if kk[1] == 5
            alf[kk[2]] = Float64(get(fs, nm, 0.0)) > 0.5
        elseif kk[1] == 1
            Yf[kk[2], kk[3]] = Float64(get(fs, nm, 0.0)) > 0.5
        end
    end
    c0 = repair(alf, Yf)
    startx = c0[1]
    c0 = ls(c0, tend)
    bestc = c0; curc = c0; nimp = 0; iters = 0
    while time() < tend
        iters += 1
        nc = kick(curc)
        nc = ls(nc, tend)
        if nc[1] < bestc[1] - 1e-7
            bestc = nc; nimp = 0
        else
            nimp += 1
        end
        if nc[1] < curc[1] + 5e-4 * abs(curc[1])
            curc = nc
        end
        if nimp >= 15
            curc = bestc; nimp = 0
        end
    end
    rbest = bestc
    if rbest[1] < fobj - 1e-6 * max(1.0, abs(fobj))
        vout = build(rbest[2], rbest[3], rbest[4], rbest[5], rbest[6])
        if feas(vout)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vout, "diagnostics" => Dict{String,Any}("obj" => Float64(rbest[1]), "start_obj" => fobj, "exact_start" => Float64(startx), "ils_iters" => iters))
        end
    end
    out = Dict{String,Float64}()
    for (kname, v) in fs
        out[String(kname)] = Float64(v)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("obj" => fobj, "improved" => false, "ils_iters" => iters))
end