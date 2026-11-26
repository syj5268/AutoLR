function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    mdl = lr.original.model
    vnames = [String(x) for x in lr.original.variable_names]
    function parse_all()
        local ids = Int[]
        for nm in vnames
            if startswith(nm, "s_")
                local id = tryparse(Int, nm[3:end])
                id === nothing || push!(ids, id)
            end
        end
        local nn = isempty(ids) ? 0 : maximum(ids)
        local Lub = 0
        if nn >= 1
            local v1 = variable_by_name(mdl, "s_1")
            if v1 !== nothing && has_upper_bound(v1)
                Lub = round(Int, upper_bound(v1)) + 1
            end
        end
        local Lrhs = 0
        for rec in lr.original.constraint_data
            if startswith(string(rec.name), "c1b_")
                Lrhs = round(Int, rec.rhs)
                break
            end
        end
        local LL = Lub > 0 ? Lub : max(Lrhs, 1)
        local kk = zeros(Int, nn)
        for nm in vnames
            if startswith(nm, "b_")
                local p = split(nm, "_")
                length(p) == 3 || continue
                local ii = tryparse(Int, p[2])
                local jj = tryparse(Int, p[3])
                (ii === nothing || jj === nothing) && continue
                (1 <= ii <= nn) && (kk[ii] = max(kk[ii], jj))
            end
        end
        for i in 1:nn
            kk[i] = max(kk[i], 1)
        end
        local km = nn > 0 ? maximum(kk) : 1
        local TT = zeros(nn, km)
        local Sa = zeros(nn)
        local Sb = zeros(nn)
        local Sc = zeros(nn, nn)
        for (F, Sset) in list_of_constraint_types(mdl)
            F <: AffExpr || continue
            for c in all_constraints(mdl, F, Sset)
                local cn = name(c)
                local isc3 = startswith(cn, "c3_")
                local isc5 = startswith(cn, "c5_")
                (isc3 || isc5) || continue
                local fn = constraint_object(c).func
                local sg = 1.0
                for (v, cf) in fn.terms
                    if startswith(name(v), "f_")
                        sg = cf > 0 ? 1.0 : -1.0
                        break
                    end
                end
                if isc3
                    local i3 = tryparse(Int, cn[4:end])
                    (i3 === nothing || i3 < 1 || i3 > nn) && continue
                    for (v, cf) in fn.terms
                        local vn = name(v)
                        if startswith(vn, "b_")
                            local p = split(vn, "_")
                            length(p) == 3 || continue
                            local ii = tryparse(Int, p[2])
                            local jj = tryparse(Int, p[3])
                            (ii === nothing || jj === nothing) && continue
                            if ii == i3 && 1 <= jj <= km
                                TT[i3, jj] = max(-cf * sg, 0.0)
                            end
                        end
                    end
                else
                    local p = split(cn, "_")
                    length(p) == 3 || continue
                    local u = tryparse(Int, p[2])
                    local w = tryparse(Int, p[3])
                    (u === nothing || w === nothing) && continue
                    local cp = 0.0
                    for (v, cf) in fn.terms
                        if startswith(name(v), "d_")
                            cp = -cf * sg
                        end
                    end
                    cp = max(cp, 0.0)
                    if u == 0 && 1 <= w <= nn
                        Sa[w] = cp
                    elseif w == nn + 1 && 1 <= u <= nn
                        Sb[u] = cp
                    elseif 1 <= u <= nn && 1 <= w <= nn && u != w
                        Sc[u, w] = cp
                    end
                end
            end
        end
        local pin = any(startswith(nm, "cond1_") for nm in vnames)
        return nn, LL, kk, TT, Sa, Sb, Sc, pin
    end
    n, L, k, T, Ssrc, Ssnk, Scc, partial = parse_all()
    function maxflow(sv::Vector{Int}, jv::Vector{Int})
        local V = 2 * n + 2
        local cap = zeros(V, V)
        for i in 1:n
            local ei = sv[i] + jv[i]
            if sv[i] == 0 && Ssrc[i] > 0
                cap[1, 1 + i] = Ssrc[i]
            end
            cap[1 + i, 1 + n + i] = max(T[i, jv[i]], 0.0)
            if ei == L && Ssnk[i] > 0
                cap[1 + n + i, V] = Ssnk[i]
            end
            for q in 1:n
                (q == i || Scc[i, q] <= 0) && continue
                local ok = partial ? (sv[q] <= ei && sv[q] + jv[q] >= ei + 1) : (sv[q] == ei)
                ok && (cap[1 + n + i, 1 + q] = Scc[i, q])
            end
        end
        local fl = zeros(V, V)
        local tot = 0.0
        local par = zeros(Int, V)
        local que = zeros(Int, V)
        while true
            fill!(par, 0)
            par[1] = 1
            local hd = 1
            local tl = 1
            que[1] = 1
            local found = false
            while hd <= tl && !found
                local u = que[hd]
                hd += 1
                for v in 1:V
                    if par[v] == 0 && cap[u, v] - fl[u, v] + fl[v, u] > 1e-9
                        par[v] = u
                        tl += 1
                        que[tl] = v
                        if v == V
                            found = true
                            break
                        end
                    end
                end
            end
            found || break
            local dl = Inf
            local x = V
            while x != 1
                local u = par[x]
                dl = min(dl, cap[u, x] - fl[u, x] + fl[x, u])
                x = u
            end
            x = V
            while x != 1
                local u = par[x]
                local c = min(dl, fl[x, u])
                fl[x, u] -= c
                fl[u, x] += dl - c
                x = u
            end
            tot += dl
        end
        return tot, fl
    end
    function build_solution(sv::Vector{Int}, jv::Vector{Int})
        local res = maxflow(sv, jv)
        local tot = res[1]
        local fl = res[2]
        local V = 2 * n + 2
        local vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        setv(nm, x) = (haskey(vals, nm) && (vals[nm] = Float64(x)); nothing)
        for i in 1:n
            setv("s_$(i)", Float64(sv[i]))
            setv("b_$(i)_$(jv[i])", 1.0)
            local ei = sv[i] + jv[i]
            local x = fl[1, 1 + i]
            if x > 0
                setv("f_0_$(i)", x)
                setv("d_0_$(i)", 1.0)
            end
            x = fl[1 + n + i, V]
            if x > 0
                setv("f_$(i)_$(n + 1)", x)
                setv("d_$(i)_$(n + 1)", 1.0)
            end
            for q in 1:n
                q == i && continue
                x = fl[1 + n + i, 1 + q]
                if x > 0
                    setv("f_$(i)_$(q)", x)
                    setv("d_$(i)_$(q)", 1.0)
                end
                if partial
                    setv("cond1_$(i)_$(q)", sv[q] <= ei ? 1.0 : 0.0)
                    setv("cond2_$(i)_$(q)", sv[q] + jv[q] >= ei + 1 ? 1.0 : 0.0)
                end
            end
        end
        return tot, vals
    end
    if n == 0
        g_vz = Dict{String,Float64}(nm => 0.0 for nm in vnames)
        return Dict{String,Any}("method" => "agent_generated", "variables" => g_vz, "diagnostics" => Dict{String,Any}())
    end
    taus = sort(unique([T[i, j] for i in 1:n for j in 1:k[i] if T[i, j] > 0]), rev=true)
    function mm_of(i, tau)
        for j in k[i]:-1:1
            if T[i, j] > 0 && T[i, j] >= tau
                return j
            end
        end
        return 0
    end
    function place(seq::Bool, tau0::Float64)
        local sv = zeros(Int, n)
        local jv = ones(Int, n)
        local used = falses(n)
        while true
            local tau = tau0
            if seq
                tau = -1.0
                for t in taus
                    local tt = 0
                    for i in 1:n
                        used[i] || (tt += mm_of(i, t))
                    end
                    if tt >= L
                        tau = t
                        break
                    end
                end
                tau < 0 && break
            end
            local mmv = zeros(Int, n)
            local avail = Int[]
            for i in 1:n
                if !used[i]
                    mmv[i] = mm_of(i, tau)
                    mmv[i] > 0 && push!(avail, i)
                end
            end
            (isempty(avail) || sum(mmv[avail]) < L) && break
            sort!(avail, by = a -> (-mmv[a], a))
            local bin = [avail[1]]
            local cov = mmv[avail[1]]
            deleteat!(avail, 1)
            while cov < L
                local need = L - cov
                local bp = 0
                for p in eachindex(avail)
                    if mmv[avail[p]] >= need && (bp == 0 || mmv[avail[p]] < mmv[avail[bp]])
                        bp = p
                    end
                end
                bp == 0 && (bp = 1)
                push!(bin, avail[bp])
                cov += mmv[avail[bp]]
                deleteat!(avail, bp)
            end
            for a in bin
                used[a] = true
            end
            local nb = length(bin)
            local jb = [mmv[a] for a in bin]
            local excess = cov - L
            local idxs = sortperm(jb, rev=true)
            for p in idxs
                excess <= 0 && break
                local a = bin[p]
                local cur = jb[p]
                local target = max(1, cur - excess)
                local newj = cur
                for jj in target:cur
                    if T[a, jj] >= tau
                        newj = jj
                        break
                    end
                end
                excess -= cur - newj
                jb[p] = newj
            end
            if excess > 0
                for p in idxs
                    excess <= 0 && break
                    local r = min(excess, jb[p] - 1)
                    jb[p] -= r
                    excess -= r
                end
            end
            local bestord = collect(1:nb)
            local bestbn = -1.0
            for st in 1:nb
                local ord = [st]
                local usd = falses(nb)
                usd[st] = true
                for _ in 2:nb
                    local lst = bin[ord[end]]
                    local bq = 0
                    local bv = -1.0
                    for q in 1:nb
                        if !usd[q] && Scc[lst, bin[q]] > bv
                            bv = Scc[lst, bin[q]]
                            bq = q
                        end
                    end
                    push!(ord, bq)
                    usd[bq] = true
                end
                local bn = Ssrc[bin[ord[1]]]
                for t in 1:nb-1
                    bn = min(bn, Scc[bin[ord[t]], bin[ord[t + 1]]])
                end
                bn = min(bn, Ssnk[bin[ord[end]]])
                if bn > bestbn
                    bestbn = bn
                    bestord = ord
                end
            end
            local pos = 0
            for p in bestord
                sv[bin[p]] = pos
                jv[bin[p]] = jb[p]
                pos += jb[p]
            end
        end
        return sv, jv
    end
    g_dl = t_start + 0.3 * budget
    g_sv = zeros(Int, n)
    g_jv = ones(Int, n)
    g_best = maxflow(g_sv, g_jv)[1]
    g_ncand = 0
    for g_mode in 0:length(taus)
        (time() > g_dl && g_mode > 1) && break
        g_res = g_mode == 0 ? place(true, 0.0) : place(false, taus[g_mode])
        g_f = maxflow(g_res[1], g_res[2])[1]
        g_ncand += 1
        if g_f > g_best + 1e-9
            g_best = g_f
            g_sv = g_res[1]
            g_jv = g_res[2]
        end
    end
    g_out = build_solution(g_sv, g_jv)
    return Dict{String,Any}("method" => "agent_generated", "variables" => g_out[2], "diagnostics" => Dict{String,Any}("flow" => g_out[1], "n_nodes" => n, "L" => L, "partial" => partial, "candidates" => g_ncand))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    mdl = lr.original.model
    vnames = [String(x) for x in lr.original.variable_names]
    fs = Dict{String,Float64}(String(a) => Float64(b) for (a, b) in feasible_solution)
    orig_ret() = Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(fs), "diagnostics" => Dict{String,Any}("improved" => false))
    function parse_all()
        local ids = Int[]
        for nm in vnames
            if startswith(nm, "s_")
                local id = tryparse(Int, nm[3:end])
                id === nothing || push!(ids, id)
            end
        end
        local nn = isempty(ids) ? 0 : maximum(ids)
        local Lub = 0
        if nn >= 1
            local v1 = variable_by_name(mdl, "s_1")
            if v1 !== nothing && has_upper_bound(v1)
                Lub = round(Int, upper_bound(v1)) + 1
            end
        end
        local Lrhs = 0
        for rec in lr.original.constraint_data
            if startswith(string(rec.name), "c1b_")
                Lrhs = round(Int, rec.rhs)
                break
            end
        end
        local LL = Lub > 0 ? Lub : max(Lrhs, 1)
        local kk = zeros(Int, nn)
        for nm in vnames
            if startswith(nm, "b_")
                local p = split(nm, "_")
                length(p) == 3 || continue
                local ii = tryparse(Int, p[2])
                local jj = tryparse(Int, p[3])
                (ii === nothing || jj === nothing) && continue
                (1 <= ii <= nn) && (kk[ii] = max(kk[ii], jj))
            end
        end
        for i in 1:nn
            kk[i] = max(kk[i], 1)
        end
        local km = nn > 0 ? maximum(kk) : 1
        local TT = zeros(nn, km)
        local Sa = zeros(nn)
        local Sb = zeros(nn)
        local Sc = zeros(nn, nn)
        for (F, Sset) in list_of_constraint_types(mdl)
            F <: AffExpr || continue
            for c in all_constraints(mdl, F, Sset)
                local cn = name(c)
                local isc3 = startswith(cn, "c3_")
                local isc5 = startswith(cn, "c5_")
                (isc3 || isc5) || continue
                local fn = constraint_object(c).func
                local sg = 1.0
                for (v, cf) in fn.terms
                    if startswith(name(v), "f_")
                        sg = cf > 0 ? 1.0 : -1.0
                        break
                    end
                end
                if isc3
                    local i3 = tryparse(Int, cn[4:end])
                    (i3 === nothing || i3 < 1 || i3 > nn) && continue
                    for (v, cf) in fn.terms
                        local vn = name(v)
                        if startswith(vn, "b_")
                            local p = split(vn, "_")
                            length(p) == 3 || continue
                            local ii = tryparse(Int, p[2])
                            local jj = tryparse(Int, p[3])
                            (ii === nothing || jj === nothing) && continue
                            if ii == i3 && 1 <= jj <= km
                                TT[i3, jj] = max(-cf * sg, 0.0)
                            end
                        end
                    end
                else
                    local p = split(cn, "_")
                    length(p) == 3 || continue
                    local u = tryparse(Int, p[2])
                    local w = tryparse(Int, p[3])
                    (u === nothing || w === nothing) && continue
                    local cp = 0.0
                    for (v, cf) in fn.terms
                        if startswith(name(v), "d_")
                            cp = -cf * sg
                        end
                    end
                    cp = max(cp, 0.0)
                    if u == 0 && 1 <= w <= nn
                        Sa[w] = cp
                    elseif w == nn + 1 && 1 <= u <= nn
                        Sb[u] = cp
                    elseif 1 <= u <= nn && 1 <= w <= nn && u != w
                        Sc[u, w] = cp
                    end
                end
            end
        end
        local pin = any(startswith(nm, "cond1_") for nm in vnames)
        return nn, LL, kk, TT, Sa, Sb, Sc, pin
    end
    n, L, k, T, Ssrc, Ssnk, Scc, partial = parse_all()
    n == 0 && return orig_ret()
    function maxflow(sv::Vector{Int}, jv::Vector{Int})
        local V = 2 * n + 2
        local cap = zeros(V, V)
        for i in 1:n
            local ei = sv[i] + jv[i]
            if sv[i] == 0 && Ssrc[i] > 0
                cap[1, 1 + i] = Ssrc[i]
            end
            cap[1 + i, 1 + n + i] = max(T[i, jv[i]], 0.0)
            if ei == L && Ssnk[i] > 0
                cap[1 + n + i, V] = Ssnk[i]
            end
            for q in 1:n
                (q == i || Scc[i, q] <= 0) && continue
                local ok = partial ? (sv[q] <= ei && sv[q] + jv[q] >= ei + 1) : (sv[q] == ei)
                ok && (cap[1 + n + i, 1 + q] = Scc[i, q])
            end
        end
        local fl = zeros(V, V)
        local tot = 0.0
        local par = zeros(Int, V)
        local que = zeros(Int, V)
        while true
            fill!(par, 0)
            par[1] = 1
            local hd = 1
            local tl = 1
            que[1] = 1
            local found = false
            while hd <= tl && !found
                local u = que[hd]
                hd += 1
                for v in 1:V
                    if par[v] == 0 && cap[u, v] - fl[u, v] + fl[v, u] > 1e-9
                        par[v] = u
                        tl += 1
                        que[tl] = v
                        if v == V
                            found = true
                            break
                        end
                    end
                end
            end
            found || break
            local dl = Inf
            local x = V
            while x != 1
                local u = par[x]
                dl = min(dl, cap[u, x] - fl[u, x] + fl[x, u])
                x = u
            end
            x = V
            while x != 1
                local u = par[x]
                local c = min(dl, fl[x, u])
                fl[x, u] -= c
                fl[u, x] += dl - c
                x = u
            end
            tot += dl
        end
        return tot, fl
    end
    function build_solution(sv::Vector{Int}, jv::Vector{Int})
        local res = maxflow(sv, jv)
        local tot = res[1]
        local fl = res[2]
        local V = 2 * n + 2
        local vals = Dict{String,Float64}()
        for nm in vnames
            vals[nm] = 0.0
        end
        setv(nm, x) = (haskey(vals, nm) && (vals[nm] = Float64(x)); nothing)
        for i in 1:n
            setv("s_$(i)", Float64(sv[i]))
            setv("b_$(i)_$(jv[i])", 1.0)
            local ei = sv[i] + jv[i]
            local x = fl[1, 1 + i]
            if x > 0
                setv("f_0_$(i)", x)
                setv("d_0_$(i)", 1.0)
            end
            x = fl[1 + n + i, V]
            if x > 0
                setv("f_$(i)_$(n + 1)", x)
                setv("d_$(i)_$(n + 1)", 1.0)
            end
            for q in 1:n
                q == i && continue
                x = fl[1 + n + i, 1 + q]
                if x > 0
                    setv("f_$(i)_$(q)", x)
                    setv("d_$(i)_$(q)", 1.0)
                end
                if partial
                    setv("cond1_$(i)_$(q)", sv[q] <= ei ? 1.0 : 0.0)
                    setv("cond2_$(i)_$(q)", sv[q] + jv[q] >= ei + 1 ? 1.0 : 0.0)
                end
            end
        end
        return tot, vals
    end
    function ev(sv::Vector{Int}, jv::Vector{Int})
        local r = maxflow(sv, jv)
        local fl = r[2]
        local cnt = 0
        for i in 1:n
            local fi = fl[1 + i, 1 + n + i]
            if fi > 1e-9 && fi >= T[i, jv[i]] - 1e-7
                cnt += 1
            end
        end
        return (r[1], -cnt)
    end
    better(a, b) = a[1] > b[1] + 1e-7 || (a[1] >= b[1] - 1e-9 && a[2] > b[2])
    function gen_moves(i::Int, sv::Vector{Int}, jv::Vector{Int})
        local mv = NTuple{6,Int}[]
        local s0 = sv[i]
        local j0 = jv[i]
        local ei = s0 + j0
        vld(a, sa, ja) = (1 <= ja <= k[a] && sa >= 0 && sa + ja <= L)
        function addm(a, sa, ja, b2, sb, jb)
            vld(a, sa, ja) || return nothing
            (b2 == 0 || vld(b2, sb, jb)) || return nothing
            (sa == sv[a] && ja == jv[a] && (b2 == 0 || (sb == sv[b2] && jb == jv[b2]))) && return nothing
            push!(mv, (a, sa, ja, b2, sb, jb))
            return nothing
        end
        for q in 1:n
            q == i && continue
            if sv[q] == ei
                for dd in (1, -1, 2, -2, 3, -3)
                    addm(i, s0, j0 + dd, q, sv[q] + dd, jv[q] - dd)
                end
            end
            if sv[q] + jv[q] == s0
                for dd in (1, -1, 2, -2, 3, -3)
                    addm(q, sv[q], jv[q] + dd, i, s0 + dd, j0 - dd)
                end
            end
        end
        for jn in 1:k[i]
            jn == j0 && continue
            addm(i, s0, jn, 0, 0, 0)
            addm(i, ei - jn, jn, 0, 0, 0)
        end
        for q in 1:n
            q == i && continue
            addm(i, sv[q], jv[q], 0, 0, 0)
        end
        for sn in (s0 - 1, s0 + 1, 0, L - j0)
            addm(i, sn, j0, 0, 0, 0)
        end
        for q in 1:n
            q == i && continue
            addm(i, sv[q] + jv[q], j0, 0, 0, 0)
            addm(i, sv[q], j0, 0, 0, 0)
            addm(i, sv[q] + jv[q] - j0, j0, 0, 0, 0)
        end
        for q in 1:n
            q == i && continue
            addm(i, sv[q], jv[q], q, s0, j0)
        end
        addm(i, 0, 1, 0, 0, 0)
        return mv
    end
    function local_search!(sv::Vector{Int}, jv::Vector{Int}, cur, dl::Float64)
        local sc = cur
        local improved = true
        local ts = copy(sv)
        local tj = copy(jv)
        while improved
            improved = false
            for i in 1:n
                time() > dl && return sc
                local mv = gen_moves(i, sv, jv)
                for c in mv
                    time() > dl && return sc
                    copyto!(ts, sv)
                    copyto!(tj, jv)
                    ts[c[1]] = c[2]
                    tj[c[1]] = c[3]
                    if c[4] != 0
                        ts[c[4]] = c[5]
                        tj[c[4]] = c[6]
                    end
                    local nsc = ev(ts, tj)
                    if better(nsc, sc)
                        copyto!(sv, ts)
                        copyto!(jv, tj)
                        sc = nsc
                        improved = true
                        break
                    end
                end
            end
        end
        return sc
    end
    g_sv = zeros(Int, n)
    g_jv = ones(Int, n)
    for gi in 1:n
        g_sv[gi] = round(Int, get(fs, "s_$(gi)", 0.0))
        for gj in 1:k[gi]
            if get(fs, "b_$(gi)_$(gj)", 0.0) > 0.5
                g_jv[gi] = gj
            end
        end
        g_jv[gi] = clamp(g_jv[gi], 1, k[gi])
        g_sv[gi] = clamp(g_sv[gi], 0, max(L - g_jv[gi], 0))
    end
    g_base = sum(get(fs, "f_0_$(gi)", 0.0) for gi in 1:n)
    g_dl = t_start + budget - max(0.5, 0.1 * budget)
    g_sc = ev(g_sv, g_jv)
    if time() < g_dl
        g_sc = local_search!(g_sv, g_jv, g_sc, g_dl)
    end
    rs = Ref{UInt64}(UInt64(0x2545F4914F6CDD1D))
    function nextr()
        rs[] = rs[] * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        return Int((rs[] >> 33) % UInt64(1000003))
    end
    g_iter = 0
    while time() < g_dl
        g_ts = copy(g_sv)
        g_tj = copy(g_jv)
        g_nk = 1 + nextr() % 3
        for _ in 1:g_nk
            g_i = 1 + nextr() % n
            g_mv = gen_moves(g_i, g_ts, g_tj)
            isempty(g_mv) && continue
            g_c = g_mv[1 + nextr() % length(g_mv)]
            g_ts[g_c[1]] = g_c[2]
            g_tj[g_c[1]] = g_c[3]
            if g_c[4] != 0
                g_ts[g_c[4]] = g_c[5]
                g_tj[g_c[4]] = g_c[6]
            end
        end
        g_s2 = ev(g_ts, g_tj)
        g_s2 = local_search!(g_ts, g_tj, g_s2, g_dl)
        if better(g_s2, g_sc)
            g_sc = g_s2
            g_sv = g_ts
            g_jv = g_tj
        end
        g_iter += 1
    end
    if g_sc[1] > g_base + 1e-7
        g_out = build_solution(g_sv, g_jv)
        if g_out[1] > g_base + 1e-7
            return Dict{String,Any}("method" => "agent_generated", "variables" => g_out[2], "diagnostics" => Dict{String,Any}("improved" => true, "flow" => g_out[1], "base" => g_base, "ils_iters" => g_iter))
        end
    end
    return orig_ret()
end