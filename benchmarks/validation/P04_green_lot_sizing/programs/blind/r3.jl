function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    cfg = Dict{String,Any}("max_runtime_sec" => budget, "__agent_mode" => "recover")
    return generated_primal_improvement(lr, raw_data, Dict{String,Float64}(); optimizer=optimizer, primal_cfg=cfg)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    is_rec = string(get(primal_cfg, "__agent_mode", "")) == "recover"
    model = lr.original.model
    vnames = String[string(v) for v in lr.original.variable_names]
    vinfo = Dict{String,NTuple{4,Int}}()
    nj0 = 0
    nt0 = 0
    nm0 = 0
    for v in vnames
        p = split(v, "_")
        if length(p) == 4 && (p[1] == "X" || p[1] == "Y")
            a = tryparse(Int, p[2]); b = tryparse(Int, p[3]); c = tryparse(Int, p[4])
            if a !== nothing && b !== nothing && c !== nothing && a > 0 && b > 0 && c > 0
                vinfo[v] = (p[1] == "X" ? 1 : 2, a, b, c)
                nj0 = max(nj0, a); nt0 = max(nt0, b); nm0 = max(nm0, c)
            end
        elseif length(p) == 3 && p[1] == "I"
            a = tryparse(Int, p[2]); b = tryparse(Int, p[3])
            if a !== nothing && b !== nothing && a > 0 && b > 0
                vinfo[v] = (3, a, b, 0)
                nj0 = max(nj0, a); nt0 = max(nt0, b)
            end
        elseif length(p) == 2 && p[1] == "P"
            a = tryparse(Int, p[2])
            if a !== nothing && a > 0
                vinfo[v] = (4, 0, 0, a)
                nm0 = max(nm0, a)
            end
        end
    end
    NJ = nj0
    NT = nt0
    NM = max(nm0, 1)
    if NJ == 0 || NT == 0
        zz = Dict{String,Float64}()
        for v in vnames; zz[v] = 0.0; end
        if !is_rec
            for (kk, vv) in feasible_solution; zz[string(kk)] = Float64(vv); end
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => zz, "diagnostics" => Dict{String,Any}("note" => "empty"))
    end
    capable = fill(false, NJ, NM)
    purch = fill(false, NM)
    SC = zeros(NJ, NT, NM); PC = zeros(NJ, NT, NM); ST = zeros(NJ, NT, NM); PT = zeros(NJ, NT, NM)
    SE = zeros(NJ, NT, NM); PE = zeros(NJ, NT, NM); BMa = fill(Inf, NJ, NT, NM)
    CA = fill(Inf, NM, NT); EM = fill(Inf, NT); DD = zeros(NJ, NT); HC = zeros(NJ, NT); BC = zeros(NM)
    for (v, k) in vinfo
        if k[1] == 1
            capable[k[2], k[4]] = true
        elseif k[1] == 4
            purch[k[4]] = true
        end
    end
    objterms_n = String[]
    objterms_c = Float64[]
    objf = objective_function(model)
    for (var, c) in objf.terms
        nmv = name(var)
        push!(objterms_n, nmv); push!(objterms_c, Float64(c))
        k = get(vinfo, nmv, nothing)
        k === nothing && continue
        if k[1] == 1
            PC[k[2], k[3], k[4]] = c
        elseif k[1] == 2
            SC[k[2], k[3], k[4]] = c
        elseif k[1] == 3
            HC[k[2], k[3]] = c
        else
            BC[k[4]] = c
        end
    end
    rhsmap = Dict{String,Float64}()
    for rec in lr.original.constraint_data
        rhsmap[string(rec.name)] = Float64(rec.rhs)
    end
    rows_n = Vector{Vector{String}}()
    rows_c = Vector{Vector{Float64}}()
    rows_r = Float64[]
    rows_s = Int[]
    for (F, S) in list_of_constraint_types(model)
        F <: GenericAffExpr || continue
        sS = string(S)
        sg = occursin("LessThan", sS) ? 1 : (occursin("GreaterThan", sS) ? 2 : (occursin("EqualTo", sS) ? 3 : 0))
        sg == 0 && continue
        for cref in all_constraints(model, F, S)
            cn = name(cref)
            co = constraint_object(cref)
            rhs = get(rhsmap, cn, NaN)
            if isnan(rhs)
                rhs = try
                    Float64(MOI.constant(co.set))
                catch
                    NaN
                end
            end
            isnan(rhs) && continue
            tn = String[]; tc = Float64[]
            for (var, c) in co.func.terms
                push!(tn, name(var)); push!(tc, Float64(c))
            end
            push!(rows_n, tn); push!(rows_c, tc); push!(rows_r, rhs); push!(rows_s, sg)
            p = split(cn, "_")
            if p[1] == "capacity" && length(p) == 3
                m = tryparse(Int, p[2]); t = tryparse(Int, p[3])
                (m === nothing || t === nothing) && continue
                (1 <= m <= NM && 1 <= t <= NT) || continue
                CA[m, t] = rhs
                for q in eachindex(tn)
                    k = get(vinfo, tn[q], nothing)
                    k === nothing && continue
                    if k[1] == 1
                        PT[k[2], k[3], k[4]] = tc[q]
                    elseif k[1] == 2
                        ST[k[2], k[3], k[4]] = tc[q]
                    end
                end
            elseif p[1] == "emission" && length(p) == 2
                t = tryparse(Int, p[2])
                t === nothing && continue
                (1 <= t <= NT) || continue
                EM[t] = rhs
                for q in eachindex(tn)
                    k = get(vinfo, tn[q], nothing)
                    k === nothing && continue
                    if k[1] == 1
                        PE[k[2], k[3], k[4]] = tc[q]
                    elseif k[1] == 2
                        SE[k[2], k[3], k[4]] = tc[q]
                    end
                end
            elseif p[1] == "bigM" && length(p) == 4
                a = tryparse(Int, p[2]); b = tryparse(Int, p[3]); c3 = tryparse(Int, p[4])
                (a === nothing || b === nothing || c3 === nothing) && continue
                (1 <= a <= NJ && 1 <= b <= NT && 1 <= c3 <= NM) || continue
                cx = 0.0; cy = 0.0
                for q in eachindex(tn)
                    k = get(vinfo, tn[q], nothing)
                    k === nothing && continue
                    if k[1] == 1
                        cx = tc[q]
                    elseif k[1] == 2
                        cy = tc[q]
                    end
                end
                if cx > 1e-12 && sg == 1
                    BMa[a, b, c3] = max(0.0, (rhs - cy) / cx)
                end
            elseif p[1] == "balance" && length(p) == 3
                a = tryparse(Int, p[2]); b = tryparse(Int, p[3])
                (a === nothing || b === nothing) && continue
                (1 <= a <= NJ && 1 <= b <= NT) || continue
                DD[a, b] = rhs
            end
        end
    end
    DC = zeros(NJ, NT)
    for j in 1:NJ
        s = 0.0
        for t in 1:NT
            s += DD[j, t]
            DC[j, t] = s
        end
    end
    ncap = [count(m -> capable[j, m], 1:NM) for j in 1:NJ]
    PL = [m for m in 1:NM if purch[m]]

    function nxt!(rs::Vector{UInt64}, n::Int)
        rs[1] = rs[1] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        return Int((rs[1] >> 33) % UInt64(max(n, 1))) + 1
    end
    function shuf!(v::Vector{Int}, rs::Vector{UInt64})
        for i in length(v):-1:2
            q = nxt!(rs, i)
            v[i], v[q] = v[q], v[i]
        end
        return v
    end
    function apply!(Cr::Matrix{Float64}, Er::Vector{Float64}, A::Matrix{Int}, B::Matrix{Float64}, j::Int, sgn::Float64)
        for t in 1:NT
            m = A[j, t]
            m == 0 && continue
            x = B[j, t]
            Cr[m, t] -= sgn * (ST[j, t, m] + PT[j, t, m] * x)
            Er[t] -= sgn * (SE[j, t, m] + PE[j, t, m] * x)
        end
        return nothing
    end
    function plan_cost(A::Matrix{Int}, B::Matrix{Float64}, j::Int)
        c = 0.0
        inv = 0.0
        for t in 1:NT
            m = A[j, t]
            if m > 0
                c += SC[j, t, m] + PC[j, t, m] * B[j, t]
                inv += B[j, t]
            end
            inv -= DD[j, t]
            if inv < 0.0
                inv = 0.0
            end
            c += HC[j, t] * inv
        end
        return c
    end
    function purch_cost(A::Matrix{Int})
        usedm = fill(false, NM)
        for j in 1:NJ, t in 1:NT
            m = A[j, t]
            if m > 0
                usedm[m] = true
            end
        end
        s = 0.0
        for m in 1:NM
            if purch[m] && usedm[m]
                s += BC[m]
            end
        end
        return s
    end
    function total_of(A::Matrix{Int}, B::Matrix{Float64})
        s = 0.0
        for j in 1:NJ
            s += plan_cost(A, B, j)
        end
        return s + purch_cost(A)
    end
    function item_dp(j::Int, Cr::Matrix{Float64}, Er::Vector{Float64}, al::Vector{Bool}, extra::Vector{Float64}, K::Int, mode::Int)
        pm = zeros(Int, NT)
        px = zeros(Float64, NT)
        Dtot = DC[j, NT]
        if Dtot <= 1e-12
            return (true, pm, px)
        end
        cms = [Int[] for _ in 1:NT]
        cmx = [Float64[] for _ in 1:NT]
        cfx = [Float64[] for _ in 1:NT]
        cun = [Float64[] for _ in 1:NT]
        cmax = zeros(NT)
        for t in 1:NT
            for m in 1:NM
                (capable[j, m] && al[m]) || continue
                lim = min(BMa[j, t, m] - 1e-9, Dtot)
                rc = Cr[m, t] - ST[j, t, m] - 1e-6
                rc < 0 && continue
                if PT[j, t, m] > 1e-12
                    lim = min(lim, rc / PT[j, t, m])
                end
                re = Er[t] - SE[j, t, m] - 1e-6
                re < 0 && continue
                if PE[j, t, m] > 1e-12
                    lim = min(lim, re / PE[j, t, m])
                end
                lim <= 1e-9 && continue
                push!(cms[t], m)
                push!(cmx[t], lim)
                if mode == 1
                    push!(cfx[t], SC[j, t, m])
                    push!(cun[t], PC[j, t, m])
                else
                    ia = (isfinite(CA[m, t]) && CA[m, t] > 0) ? 1.0 / CA[m, t] : 0.0
                    ie = (isfinite(EM[t]) && EM[t] > 0) ? 1.0 / EM[t] : 0.0
                    push!(cfx[t], ST[j, t, m] * ia + SE[j, t, m] * ie + 1e-9 * SC[j, t, m])
                    push!(cun[t], PT[j, t, m] * ia + PE[j, t, m] * ie + 1e-9 * PC[j, t, m])
                end
                cmax[t] = max(cmax[t], lim)
            end
        end
        vals = Float64[0.0]
        flg = Bool[true]
        for t in 1:NT
            push!(vals, DC[j, t]); push!(flg, true)
        end
        Kk = max(K, 2)
        dl = Dtot / Kk
        for q in 1:(Kk - 1)
            push!(vals, q * dl); push!(flg, false)
        end
        for e in extra
            if e > 1e-9 && e < Dtot
                push!(vals, e); push!(flg, false)
            end
        end
        pr = sortperm(vals)
        G = Float64[]
        GF = Bool[]
        for q in pr
            v = vals[q]
            v > Dtot && continue
            if isempty(G)
                push!(G, v); push!(GF, flg[q])
            elseif v - G[end] <= 1e-7
                if flg[q] && !GF[end]
                    G[end] = v
                    GF[end] = true
                end
            else
                push!(G, v); push!(GF, flg[q])
            end
        end
        n = length(G)
        f = fill(Inf, n)
        f[1] = 0.0
        g = fill(Inf, n)
        bp = zeros(Int, NT, n)
        bmc = zeros(Int, NT, n)
        for t in 1:NT
            fill!(g, Inf)
            Dt = DC[j, t]
            h = mode == 1 ? HC[j, t] : 1e-7
            lo = searchsortedfirst(G, Dt - 1e-9)
            ms = cms[t]; mxs = cmx[t]; fxs = cfx[t]; uns = cun[t]
            nc = length(ms)
            mxa = cmax[t]
            for i in 1:n
                fi = f[i]
                fi == Inf && continue
                Gi = G[i]
                if i >= lo
                    c = fi + h * max(0.0, Gi - Dt)
                    if c < g[i]
                        g[i] = c; bp[t, i] = i; bmc[t, i] = 0
                    end
                end
                nc == 0 && continue
                for i2 in max(i + 1, lo):n
                    x = G[i2] - Gi
                    x > mxa + 1e-9 && break
                    bcst = Inf
                    bmm = 0
                    for q in 1:nc
                        if x <= mxs[q] + 1e-9
                            cc = fxs[q] + uns[q] * x
                            if cc < bcst
                                bcst = cc; bmm = ms[q]
                            end
                        end
                    end
                    bmm == 0 && continue
                    c = fi + bcst + h * max(0.0, G[i2] - Dt)
                    if c < g[i2]
                        g[i2] = c; bp[t, i2] = i; bmc[t, i2] = bmm
                    end
                end
            end
            f, g = g, f
        end
        if !(f[n] < Inf)
            return (false, pm, px)
        end
        i = n
        for t in NT:-1:1
            ip = bp[t, i]
            m = bmc[t, i]
            if m > 0
                pm[t] = m
                px[t] = G[i] - G[ip]
            end
            i = ip
        end
        return (true, pm, px)
    end
    function build_once(order::Vector{Int}, al::Vector{Bool}, mode::Int, K::Int)
        Cr = copy(CA)
        Er = copy(EM)
        A = zeros(Int, NJ, NT)
        B = zeros(NJ, NT)
        for pos in eachindex(order)
            jj = order[pos]
            okk, pm, px = item_dp(jj, Cr, Er, al, Float64[], K, mode)
            if !okk
                return (false, A, B, pos)
            end
            for tt in 1:NT
                A[jj, tt] = pm[tt]; B[jj, tt] = px[tt]
            end
            apply!(Cr, Er, A, B, jj, 1.0)
        end
        return (true, A, B, 0)
    end
    function build_rep(order0::Vector{Int}, al::Vector{Bool}, mode::Int, K::Int, dlt::Float64)
        order = copy(order0)
        for att in 1:(2 * NJ + 5)
            okk, A, B, pos = build_once(order, al, mode, K)
            okk && return (true, A, B)
            (time() > dlt || pos <= 1) && break
            jj = order[pos]
            deleteat!(order, pos)
            pushfirst!(order, jj)
        end
        return (false, zeros(Int, NJ, NT), zeros(NJ, NT))
    end
    function l4l(al::Vector{Bool})
        A = zeros(Int, NJ, NT)
        B = zeros(NJ, NT)
        pad = 1e-5
        for t in 1:NT
            items = Int[j for j in 1:NJ if DD[j, t] > 1e-12]
            opts = Dict{Int,Vector{Int}}()
            mneed = Dict{Int,Float64}()
            for j in items
                o = Int[]
                mn = Inf
                for m in 1:NM
                    (capable[j, m] && al[m]) || continue
                    BMa[j, t, m] >= DD[j, t] - 1e-9 || continue
                    push!(o, m)
                    ia = (isfinite(CA[m, t]) && CA[m, t] > 0) ? 1.0 / CA[m, t] : 0.0
                    ie = (isfinite(EM[t]) && EM[t] > 0) ? 1.0 / EM[t] : 0.0
                    mn = min(mn, (ST[j, t, m] + PT[j, t, m] * DD[j, t]) * ia + (SE[j, t, m] + PE[j, t, m] * DD[j, t]) * ie)
                end
                isempty(o) && return (false, A, B)
                opts[j] = o
                mneed[j] = mn
            end
            okt = false
            for rule in 1:4
                Crt = Float64[CA[m, t] for m in 1:NM]
                Ert = EM[t]
                asg = zeros(Int, NJ)
                ord = copy(items)
                if rule == 1 || rule == 3
                    sort!(ord, by = j -> (length(opts[j]), -mneed[j], j))
                else
                    sort!(ord, by = j -> (-mneed[j], j))
                end
                failed = false
                for j in ord
                    d = DD[j, t]
                    best = 0
                    bs = Inf
                    for m in opts[j]
                        uc = ST[j, t, m] + PT[j, t, m] * d + pad
                        ue = SE[j, t, m] + PE[j, t, m] * d + pad
                        (uc <= Crt[m] && ue <= Ert) || continue
                        scr = 0.0
                        if rule <= 2
                            scr = uc / max(Crt[m], 1e-9) + ue / max(Ert, 1e-9)
                        else
                            scr = ((isfinite(CA[m, t]) && CA[m, t] > 0) ? uc / CA[m, t] : 0.0) + ((isfinite(EM[t]) && EM[t] > 0) ? ue / EM[t] : 0.0)
                        end
                        scr += 1e-9 * (SC[j, t, m] + PC[j, t, m] * d)
                        if scr < bs
                            bs = scr; best = m
                        end
                    end
                    if best == 0
                        for m in opts[j]
                            best != 0 && break
                            ucj = ST[j, t, m] + PT[j, t, m] * d + pad
                            uej = SE[j, t, m] + PE[j, t, m] * d + pad
                            for k in items
                                asg[k] == m || continue
                                dk = DD[k, t]
                                uck = ST[k, t, m] + PT[k, t, m] * dk + pad
                                uek = SE[k, t, m] + PE[k, t, m] * dk + pad
                                for m2 in opts[k]
                                    m2 == m && continue
                                    uck2 = ST[k, t, m2] + PT[k, t, m2] * dk + pad
                                    uek2 = SE[k, t, m2] + PE[k, t, m2] * dk + pad
                                    uck2 <= Crt[m2] || continue
                                    E2 = Ert + uek - uek2
                                    (Crt[m] + uck >= ucj && E2 >= uej) || continue
                                    Crt[m] += uck
                                    Crt[m2] -= uck2
                                    Ert = E2
                                    asg[k] = m2
                                    best = m
                                    break
                                end
                                best != 0 && break
                            end
                        end
                    end
                    if best == 0
                        failed = true
                        break
                    end
                    Crt[best] -= ST[j, t, best] + PT[j, t, best] * d + pad
                    Ert -= SE[j, t, best] + PE[j, t, best] * d + pad
                    asg[j] = best
                end
                if !failed
                    for j in items
                        A[j, t] = asg[j]
                        B[j, t] = DD[j, t]
                    end
                    okt = true
                    break
                end
            end
            okt || return (false, A, B)
        end
        return (true, A, B)
    end
    function build_res(order::Vector{Int}, al::Vector{Bool}, K::Int, RA::Matrix{Int}, RB::Matrix{Float64})
        pad = 1e-5
        Cr = copy(CA)
        Er = copy(EM)
        A = zeros(Int, NJ, NT)
        B = zeros(NJ, NT)
        for j in 1:NJ, t in 1:NT
            m = RA[j, t]
            m == 0 && continue
            Cr[m, t] -= ST[j, t, m] + PT[j, t, m] * RB[j, t] + pad
            Er[t] -= SE[j, t, m] + PE[j, t, m] * RB[j, t] + pad
        end
        for jj in order
            for t in 1:NT
                m = RA[jj, t]
                m == 0 && continue
                Cr[m, t] += ST[jj, t, m] + PT[jj, t, m] * RB[jj, t] + pad
                Er[t] += SE[jj, t, m] + PE[jj, t, m] * RB[jj, t] + pad
            end
            okk, pm, px = item_dp(jj, Cr, Er, al, Float64[], K, 1)
            if okk
                for t in 1:NT
                    A[jj, t] = pm[t]; B[jj, t] = px[t]
                end
            else
                for t in 1:NT
                    A[jj, t] = RA[jj, t]; B[jj, t] = RB[jj, t]
                end
            end
            apply!(Cr, Er, A, B, jj, 1.0)
        end
        return (A, B)
    end
    function build_out(A::Matrix{Int}, B::Matrix{Float64})
        out = Dict{String,Float64}()
        for v in vnames
            out[v] = 0.0
        end
        usedm = fill(false, NM)
        for j in 1:NJ
            inv = 0.0
            for t in 1:NT
                m = A[j, t]
                xv = 0.0
                if m > 0
                    xv = B[j, t]
                    usedm[m] = true
                    kx = "X_$(j)_$(t)_$(m)"
                    ky = "Y_$(j)_$(t)_$(m)"
                    if haskey(out, kx)
                        out[kx] = xv
                    end
                    if haskey(out, ky)
                        out[ky] = 1.0
                    end
                end
                inv = inv + xv - DD[j, t]
                if inv < 0.0
                    inv = 0.0
                end
                ki = "I_$(j)_$(t)"
                if haskey(out, ki)
                    out[ki] = inv
                end
            end
        end
        for m in 1:NM
            if purch[m] && usedm[m]
                kp = "P_$(m)"
                if haskey(out, kp)
                    out[kp] = 1.0
                end
            end
        end
        return out
    end
    function check_out(out::Dict{String,Float64})
        worst = 0.0
        for r in eachindex(rows_r)
            lhs = 0.0
            tn = rows_n[r]
            tc = rows_c[r]
            for q in eachindex(tn)
                lhs += tc[q] * get(out, tn[q], 0.0)
            end
            rh = rows_r[r]
            sg = rows_s[r]
            vv = sg == 1 ? lhs - rh : (sg == 2 ? rh - lhs : abs(lhs - rh))
            worst = max(worst, vv)
        end
        return worst
    end
    function obj_of(dct)
        s = 0.0
        for q in eachindex(objterms_n)
            s += objterms_c[q] * Float64(get(dct, objterms_n[q], 0.0))
        end
        return s
    end

    if is_rec
        let
            rdead = tstart + 0.4 * budget
            ord0 = collect(1:NJ)
            sort!(ord0, by = j -> (ncap[j], -DC[j, NT], j))
            ord1 = collect(1:NJ)
            sort!(ord1, by = j -> (-DC[j, NT], j))
            cands = Vector{Vector{Bool}}()
            push!(cands, fill(true, NM))
            np = length(PL)
            if np > 0 && np <= 4
                masks = collect(0:(2^np - 2))
                sort!(masks, by = mk -> (sum(Float64[((mk >> (q - 1)) & 1) == 1 ? BC[PL[q]] : 0.0 for q in 1:np]), mk))
                for mk in masks
                    a = fill(true, NM)
                    for q in 1:np
                        a[PL[q]] = ((mk >> (q - 1)) & 1) == 1
                    end
                    push!(cands, a)
                end
            elseif np > 4
                ordp = sort(PL, by = m -> (BC[m] / (1 + count(jj -> capable[jj, m], 1:NJ)), m))
                for k in 0:(np - 1)
                    a = fill(true, NM)
                    for q in 1:np
                        a[ordp[q]] = q <= k
                    end
                    push!(cands, a)
                end
                for q in 1:np
                    a = fill(true, NM)
                    a[ordp[q]] = false
                    push!(cands, a)
                end
            end
            results = Vector{Tuple{Float64,Matrix{Int},Matrix{Float64}}}()
            ntried = 0
            nl4l = 0
            for ci in eachindex(cands)
                al = cands[ci]
                if ci > 1 && time() > rdead
                    break
                end
                ntried += 1
                okL, RA, RB = l4l(al)
                if okL
                    nl4l += 1
                    push!(results, (total_of(RA, RB), RA, RB))
                    for od in (ord0, ord1)
                        if ci > 1 && time() > tstart + 0.6 * budget
                            break
                        end
                        A1, B1 = build_res(od, al, 160, RA, RB)
                        push!(results, (total_of(A1, B1), A1, B1))
                    end
                else
                    dlt = ci == 1 ? tstart + 0.6 * budget : rdead
                    okk, A, B = build_rep(ord0, al, 1, 160, dlt)
                    if !okk
                        okk, A, B = build_rep(ord0, al, 2, 160, dlt)
                    end
                    okk || continue
                    push!(results, (total_of(A, B), A, B))
                end
            end
            if isempty(results)
                okk, A, B = build_rep(ord0, fill(true, NM), 2, 400, tstart + 0.85 * budget)
                if okk
                    push!(results, (total_of(A, B), A, B))
                end
            end
            sort!(results, by = r -> r[1])
            for r in results
                out = build_out(r[2], r[3])
                if check_out(out) <= 1e-6
                    return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("phase" => "recovery", "obj" => obj_of(out), "tried" => ntried, "l4l_ok" => nl4l, "feasible_builds" => length(results)))
                end
            end
            out = isempty(results) ? build_out(zeros(Int, NJ, NT), zeros(NJ, NT)) : build_out(results[1][2], results[1][3])
            return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("phase" => "recovery_fallback", "tried" => ntried, "l4l_ok" => nl4l))
        end
    end

    let
        fsd = Dict{String,Float64}()
        for (kk, vv) in feasible_solution
            fsd[string(kk)] = Float64(vv)
        end
        fs_obj = obj_of(fsd)
        PM = zeros(Int, NJ, NT)
        PX = zeros(NJ, NT)
        for j in 1:NJ, t in 1:NT, m in 1:NM
            capable[j, m] || continue
            yv = get(fsd, "Y_$(j)_$(t)_$(m)", 0.0)
            xv = get(fsd, "X_$(j)_$(t)_$(m)", 0.0)
            if yv > 0.5 && xv > 1e-12 && PM[j, t] == 0
                PM[j, t] = m
                PX[j, t] = xv
            end
        end
        Cr = copy(CA)
        Er = copy(EM)
        for j in 1:NJ
            apply!(Cr, Er, PM, PX, j, 1.0)
        end
        icost = [plan_cost(PM, PX, j) for j in 1:NJ]
        cur = sum(icost) + purch_cost(PM)
        start_obj = cur
        bestA = copy(PM)
        bestB = copy(PX)
        bestv = cur
        function reload_best!()
            copyto!(PM, bestA)
            copyto!(PX, bestB)
            copyto!(Cr, CA)
            copyto!(Er, EM)
            for j in 1:NJ
                apply!(Cr, Er, PM, PX, j, 1.0)
            end
            for j in 1:NJ
                icost[j] = plan_cost(PM, PX, j)
            end
            return sum(icost) + purch_cost(PM)
        end
        lstart = time()
        dead = tstart + max(0.0, 0.9 * budget - 0.2)
        span = max(1e-3, dead - lstart)
        sc0 = max(abs(start_obj), 1.0)
        T0 = 0.003 * sc0
        Tend = 2e-5 * sc0
        lastbest_t = time()
        phase2 = false
        nrest = 0
        nbest = 0
        rs = UInt64[0x9e3779b97f4a7c15]
        Ks = [160, 240, 120, 320, 200]
        it = 0
        nacc = 0
        while time() < dead
            it += 1
            nowt = time()
            frac = (nowt - lstart) / span
            if !phase2 && frac >= 0.85
                phase2 = true
                cur = reload_best!()
            elseif !phase2 && nowt - lastbest_t > 0.1 * span && cur > bestv + 1e-7
                cur = reload_best!()
                lastbest_t = nowt
                nrest += 1
            end
            temp = phase2 ? 0.0 : T0 * (Tend / T0)^min(frac / 0.85, 1.0)
            kind = it % 6
            cyc = it ÷ 6
            usedv = fill(false, NM)
            for j in 1:NJ, t in 1:NT
                if PM[j, t] > 0
                    usedv[PM[j, t]] = true
                end
            end
            al = Vector{Bool}(undef, NM)
            for m in 1:NM
                al[m] = !purch[m] || usedv[m]
            end
            R = Int[]
            if kind == 0
                push!(R, (cyc % NJ) + 1)
            elseif kind == 2
                ml = [m for m in 1:NM if usedv[m]]
                if !isempty(ml)
                    m0 = ml[(cyc % length(ml)) + 1]
                    for j in 1:NJ
                        for t in 1:NT
                            if PM[j, t] == m0
                                push!(R, j)
                                break
                            end
                        end
                    end
                end
            elseif kind == 3
                w = max(2, NT ÷ 4)
                ts = (cyc % NT) + 1
                te = min(NT, ts + w - 1)
                for j in 1:NJ
                    for t in ts:te
                        if PM[j, t] > 0
                            push!(R, j)
                            break
                        end
                    end
                end
                shuf!(R, rs)
                lim = 2 + nxt!(rs, 4)
                if length(R) > lim
                    resize!(R, lim)
                end
            elseif kind == 4 && !isempty(PL)
                if cyc % 2 == 0
                    cl = [m for m in PL if usedv[m]]
                    if !isempty(cl)
                        m0 = cl[nxt!(rs, length(cl))]
                        al[m0] = false
                        for j in 1:NJ
                            for t in 1:NT
                                if PM[j, t] == m0
                                    push!(R, j)
                                    break
                                end
                            end
                        end
                    end
                else
                    op = [m for m in PL if !usedv[m]]
                    if !isempty(op)
                        m0 = op[nxt!(rs, length(op))]
                        al[m0] = true
                        for j in 1:NJ
                            if capable[j, m0]
                                push!(R, j)
                            end
                        end
                    end
                end
            end
            if isempty(R)
                j0 = nxt!(rs, NJ)
                push!(R, j0)
                kmax = kind == 5 ? 2 + nxt!(rs, 4) : nxt!(rs, 2)
                c1 = Int[]
                for t in 1:NT
                    m0 = PM[j0, t]
                    m0 == 0 && continue
                    for j2 in 1:NJ
                        if j2 != j0 && PM[j2, t] == m0 && !(j2 in c1)
                            push!(c1, j2)
                        end
                    end
                end
                c2 = Int[]
                for j2 in 1:NJ
                    (j2 == j0 || j2 in c1) && continue
                    for m in 1:NM
                        if capable[j0, m] && capable[j2, m]
                            push!(c2, j2)
                            break
                        end
                    end
                end
                shuf!(c1, rs)
                shuf!(c2, rs)
                for j2 in vcat(c1, c2)
                    length(R) > kmax && break
                    push!(R, j2)
                end
            end
            om = cyc % 3
            if om == 0
                sort!(R, by = j -> (-icost[j], j))
            elseif om == 1
                sort!(R, by = j -> (ncap[j], -DC[j, NT], j))
            else
                shuf!(R, rs)
            end
            oA = PM[R, :]
            oB = PX[R, :]
            oc = icost[R]
            oCr = copy(Cr)
            oEr = copy(Er)
            for j in R
                apply!(Cr, Er, PM, PX, j, -1.0)
            end
            for j in R, t in 1:NT
                PM[j, t] = 0
                PX[j, t] = 0.0
            end
            K = Ks[((it ÷ 11) % length(Ks)) + 1]
            ok = true
            for qi in eachindex(R)
                j = R[qi]
                ext = Float64[]
                cum = 0.0
                for t in 1:NT
                    if oA[qi, t] > 0
                        cum += oB[qi, t]
                        push!(ext, cum)
                    end
                end
                fok, pm, px = item_dp(j, Cr, Er, al, ext, K, 1)
                if !fok
                    ok = false
                    break
                end
                for t in 1:NT
                    PM[j, t] = pm[t]
                    PX[j, t] = px[t]
                end
                apply!(Cr, Er, PM, PX, j, 1.0)
                icost[j] = plan_cost(PM, PX, j)
            end
            nv = ok ? sum(icost) + purch_cost(PM) : Inf
            acc = false
            if ok
                if nv < cur - 1e-7
                    acc = true
                elseif temp > 0.0 && isfinite(nv)
                    u = (nxt!(rs, 1000000) - 0.5) / 1.0e6
                    acc = u < exp(-(nv - cur) / temp)
                end
            end
            if acc
                cur = nv
                nacc += 1
                if cur < bestv - 1e-7
                    bestv = cur
                    copyto!(bestA, PM)
                    copyto!(bestB, PX)
                    lastbest_t = time()
                    nbest += 1
                end
            else
                for qi in eachindex(R)
                    j = R[qi]
                    for t in 1:NT
                        PM[j, t] = oA[qi, t]
                        PX[j, t] = oB[qi, t]
                    end
                    icost[j] = oc[qi]
                end
                copyto!(Cr, oCr)
                copyto!(Er, oEr)
            end
        end
        out = build_out(bestA, bestB)
        viol = check_out(out)
        nobj = obj_of(out)
        diag = Dict{String,Any}("phase" => "lns_sa", "iters" => it, "accepted" => nacc, "best_updates" => nbest, "restarts" => nrest, "start_obj" => start_obj, "new_obj" => nobj, "input_obj" => fs_obj, "viol" => viol)
        if viol <= 1e-6 && nobj < fs_obj - 1e-7
            return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => diag)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => diag)
    end
end