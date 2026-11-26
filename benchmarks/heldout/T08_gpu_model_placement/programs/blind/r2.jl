function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    m = lr.original.model
    vnames = lr.original.variable_names
    zvals = Dict{String,Float64}()
    for nm in vnames
        pp = split(nm, "_")
        zvals[nm] = (length(pp) == 3 && pp[1] == "b" && pp[3] == "1") ? 1.0 : 0.0
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => zvals, "diagnostics" => Dict{String,Any}("fallback" => true))
    try
        function toint(str)
            r = 0
            for ch in str
                r = 10 * r + (Int(ch) - 48)
            end
            return r
        end
        n = 0
        L = 0
        kk = Dict{Int,Int}()
        for vr in all_variables(m)
            nm = name(vr)
            pp = split(nm, "_")
            if length(pp) == 2 && pp[1] == "s"
                ii = toint(pp[2])
                n = max(n, ii)
                if has_upper_bound(vr)
                    L = max(L, round(Int, upper_bound(vr)) + 1)
                end
            elseif length(pp) == 3 && pp[1] == "b"
                ii = toint(pp[2])
                jj = toint(pp[3])
                n = max(n, ii)
                kk[ii] = max(get(kk, ii, 0), jj)
            end
        end
        if L <= 0
            cdat = lr.original.constraint_data
            for rec in (cdat isa AbstractDict ? values(cdat) : cdat)
                if startswith(String(rec.name), "c1b_")
                    L = max(L, round(Int, rec.rhs))
                end
            end
        end
        (n >= 1 && L >= 1) || error("bad instance")
        partial = any(nm -> startswith(nm, "cond1_"), vnames)
        kvec = [max(1, get(kk, i, 1)) for i in 1:n]
        kmax = maximum(kvec)
        T = zeros(n, kmax)
        Ssrc = zeros(n)
        Ssnk = zeros(n)
        Scc = zeros(n, n)
        for (F, Sset) in list_of_constraint_types(m)
            F <: AffExpr || continue
            for cr in all_constraints(m, F, Sset)
                cn = name(cr)
                if startswith(cn, "c3_")
                    ii = toint(cn[4:end])
                    (1 <= ii <= n) || continue
                    for (vr, cf) in constraint_object(cr).func.terms
                        qq = split(name(vr), "_")
                        if length(qq) == 3 && qq[1] == "b"
                            jj = toint(qq[3])
                            if 1 <= jj <= kmax
                                T[ii, jj] = abs(cf)
                            end
                        end
                    end
                elseif startswith(cn, "c5_")
                    qq = split(cn, "_")
                    length(qq) == 3 || continue
                    u = toint(qq[2])
                    w = toint(qq[3])
                    sval = 0.0
                    for (vr, cf) in constraint_object(cr).func.terms
                        if startswith(name(vr), "d_")
                            sval = abs(cf)
                        end
                    end
                    if u == 0 && 1 <= w <= n
                        Ssrc[w] = sval
                    elseif w == n + 1 && 1 <= u <= n
                        Ssnk[u] = sval
                    elseif 1 <= u <= n && 1 <= w <= n
                        Scc[u, w] = sval
                    end
                end
            end
        end
        function valid_cc(xs, xj, i, j)
            ei = xs[i] + xj[i]
            if partial
                return xs[j] <= ei && xs[j] + xj[j] >= ei + 1
            else
                return xs[j] == ei
            end
        end
        function maxflow(xs::Vector{Int}, xj::Vector{Int})
            NN = 2 * n + 2
            srcn = 1
            snkn = NN
            head = zeros(Int, NN)
            nxt = Int[]
            tov = Int[]
            rc = Float64[]
            ekind = Int[]
            eu = Int[]
            ev = Int[]
            ecap = Float64[]
            function addarc(a, b, c, kd, uu, ww)
                push!(tov, b); push!(rc, c); push!(nxt, head[a]); head[a] = length(tov)
                push!(tov, a); push!(rc, 0.0); push!(nxt, head[b]); head[b] = length(tov)
                push!(ekind, kd); push!(eu, uu); push!(ev, ww); push!(ecap, c)
                return nothing
            end
            for i in 1:n
                if xs[i] == 0 && Ssrc[i] > 0
                    addarc(srcn, 1 + i, Ssrc[i], 1, 0, i)
                end
                tc = T[i, xj[i]]
                if tc > 0
                    addarc(1 + i, 1 + n + i, tc, 2, i, i)
                end
                if xs[i] + xj[i] == L && Ssnk[i] > 0
                    addarc(1 + n + i, snkn, Ssnk[i], 4, i, n + 1)
                end
            end
            for i in 1:n, j in 1:n
                i == j && continue
                if Scc[i, j] > 0 && valid_cc(xs, xj, i, j)
                    addarc(1 + n + i, 1 + j, Scc[i, j], 3, i, j)
                end
            end
            level = fill(-1, NN)
            itp = zeros(Int, NN)
            queue = zeros(Int, NN)
            function dfs(x::Int, fl::Float64)::Float64
                x == snkn && return fl
                while itp[x] != 0
                    ed2 = itp[x]
                    y2 = tov[ed2]
                    if rc[ed2] > 1e-9 && level[y2] == level[x] + 1
                        dd = dfs(y2, min(fl, rc[ed2]))
                        if dd > 0.0
                            rc[ed2] -= dd
                            re = isodd(ed2) ? ed2 + 1 : ed2 - 1
                            rc[re] += dd
                            return dd
                        end
                    end
                    itp[x] = nxt[ed2]
                end
                return 0.0
            end
            while true
                fill!(level, -1)
                level[srcn] = 0
                qh = 1
                qt = 1
                queue[1] = srcn
                while qh <= qt
                    x = queue[qh]
                    qh += 1
                    ed = head[x]
                    while ed != 0
                        y = tov[ed]
                        if rc[ed] > 1e-9 && level[y] < 0
                            level[y] = level[x] + 1
                            qt += 1
                            queue[qt] = y
                        end
                        ed = nxt[ed]
                    end
                end
                level[snkn] < 0 && break
                for x in 1:NN
                    itp[x] = head[x]
                end
                while true
                    pushed = dfs(srcn, Inf)
                    pushed <= 0.0 && break
                end
            end
            nf = length(ekind)
            flows = zeros(nf)
            total = 0.0
            for q in 1:nf
                flows[q] = max(0.0, ecap[q] - rc[2 * q - 1])
                if ekind[q] == 1
                    total += flows[q]
                end
            end
            reach = [level[x] >= 0 for x in 1:NN]
            return (total, flows, ekind, eu, ev, ecap, reach)
        end
        function build_solution(xs::Vector{Int}, xj::Vector{Int})
            bres = maxflow(xs, xj)
            bvals = Dict{String,Float64}()
            for nm in vnames
                bvals[nm] = 0.0
            end
            function putv(nm, xv)
                if haskey(bvals, nm)
                    bvals[nm] = Float64(xv)
                end
                return nothing
            end
            for i in 1:n
                ei = xs[i] + xj[i]
                putv("s_$(i)", xs[i])
                putv("b_$(i)_$(xj[i])", 1.0)
                putv("d_0_$(i)", xs[i] == 0 ? 1.0 : 0.0)
                putv("d_$(i)_$(n + 1)", ei == L ? 1.0 : 0.0)
            end
            for i in 1:n, j in 1:n
                i == j && continue
                ei = xs[i] + xj[i]
                ej = xs[j] + xj[j]
                putv("d_$(i)_$(j)", valid_cc(xs, xj, i, j) ? 1.0 : 0.0)
                if partial
                    putv("cond1_$(i)_$(j)", xs[j] <= ei ? 1.0 : 0.0)
                    putv("cond2_$(i)_$(j)", ej >= ei + 1 ? 1.0 : 0.0)
                end
            end
            bfl = bres[2]; bk = bres[3]; bu = bres[4]; bw = bres[5]
            for q in eachindex(bfl)
                if bk[q] == 1
                    putv("f_0_$(bw[q])", bfl[q])
                elseif bk[q] == 3
                    putv("f_$(bu[q])_$(bw[q])", bfl[q])
                elseif bk[q] == 4
                    putv("f_$(bu[q])_$(n + 1)", bfl[q])
                end
            end
            return bvals, bres[1]
        end
        function sweep(order, jv0, tailend)
            ssv = zeros(Int, n)
            sjv = copy(jv0)
            pos = 0
            chain = Int[]
            for i in order
                jj = min(jv0[i], L)
                if pos + jj >= L
                    if partial
                        ssv[i] = L - jj
                        sjv[i] = jj
                    else
                        ssv[i] = pos
                        sjv[i] = L - pos
                    end
                    pos = 0
                    empty!(chain)
                else
                    ssv[i] = pos
                    sjv[i] = jj
                    pos += jj
                    push!(chain, i)
                end
            end
            if tailend && !isempty(chain)
                qpos = L
                for i in reverse(chain)
                    ssv[i] = qpos - sjv[i]
                    qpos = ssv[i]
                end
            end
            return ssv, sjv
        end
        tv = sort!(unique([T[i, j] for i in 1:n for j in 1:kvec[i] if T[i, j] > 0]), rev = true)
        if length(tv) > 200
            idx = unique(round.(Int, range(1, length(tv), length = 200)))
            tv = tv[idx]
        end
        cands = Vector{Vector{Int}}()
        for tau in tv
            jv0 = zeros(Int, n)
            for i in 1:n
                jb = 0
                for j in 1:kvec[i]
                    if T[i, j] >= tau
                        jb = j
                    end
                end
                if jb == 0
                    jb = argmax([T[i, j] for j in 1:kvec[i]])
                end
                jv0[i] = jb
            end
            push!(cands, jv0)
        end
        push!(cands, [argmax([T[i, j] * j for j in 1:kvec[i]]) for i in 1:n])
        push!(cands, [argmax([T[i, j] for j in 1:kvec[i]]) for i in 1:n])
        push!(cands, copy(kvec))
        unique!(cands)
        best_sv = zeros(Int, n)
        best_jv = ones(Int, n)
        bestv = maxflow(best_sv, best_jv)[1]
        tlim = t0 + 0.15 * budget
        for jv0 in cands
            time() > tlim && break
            o1 = sort(collect(1:n), by = i -> (-T[i, jv0[i]], i))
            o2 = sort(collect(1:n), by = i -> (-jv0[i], -T[i, jv0[i]], i))
            o3 = sort(collect(1:n), by = i -> (-T[i, jv0[i]] * jv0[i], i))
            for o in (o1, o2, o3), tl in (false, true)
                csv, cjv = sweep(o, jv0, tl)
                cv = maxflow(csv, cjv)[1]
                if cv > bestv + 1e-9 * max(1.0, abs(bestv))
                    bestv = cv
                    best_sv = csv
                    best_jv = cjv
                end
            end
        end
        fvals, fval = build_solution(best_sv, best_jv)
        return Dict{String,Any}("method" => "agent_generated", "variables" => fvals, "diagnostics" => Dict{String,Any}("flow" => fval, "partial" => partial, "L" => L, "n" => n))
    catch err
    end
    return fallback
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t0 + max(0.05, 0.85 * budget - 1.0)
    fsol = Dict{String,Float64}()
    for (kname, kval) in feasible_solution
        fsol[String(kname)] = Float64(kval)
    end
    fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fsol, "diagnostics" => Dict{String,Any}("improved" => false))
    m = lr.original.model
    vnames = lr.original.variable_names
    try
        function toint(str)
            r = 0
            for ch in str
                r = 10 * r + (Int(ch) - 48)
            end
            return r
        end
        n = 0
        L = 0
        kk = Dict{Int,Int}()
        for vr in all_variables(m)
            nm = name(vr)
            pp = split(nm, "_")
            if length(pp) == 2 && pp[1] == "s"
                ii = toint(pp[2])
                n = max(n, ii)
                if has_upper_bound(vr)
                    L = max(L, round(Int, upper_bound(vr)) + 1)
                end
            elseif length(pp) == 3 && pp[1] == "b"
                ii = toint(pp[2])
                jj = toint(pp[3])
                n = max(n, ii)
                kk[ii] = max(get(kk, ii, 0), jj)
            end
        end
        if L <= 0
            cdat = lr.original.constraint_data
            for rec in (cdat isa AbstractDict ? values(cdat) : cdat)
                if startswith(String(rec.name), "c1b_")
                    L = max(L, round(Int, rec.rhs))
                end
            end
        end
        (n >= 1 && L >= 1) || error("bad instance")
        partial = any(nm -> startswith(nm, "cond1_"), vnames)
        kvec = [max(1, get(kk, i, 1)) for i in 1:n]
        kmax = maximum(kvec)
        T = zeros(n, kmax)
        Ssrc = zeros(n)
        Ssnk = zeros(n)
        Scc = zeros(n, n)
        for (F, Sset) in list_of_constraint_types(m)
            F <: AffExpr || continue
            for cr in all_constraints(m, F, Sset)
                cn = name(cr)
                if startswith(cn, "c3_")
                    ii = toint(cn[4:end])
                    (1 <= ii <= n) || continue
                    for (vr, cf) in constraint_object(cr).func.terms
                        qq = split(name(vr), "_")
                        if length(qq) == 3 && qq[1] == "b"
                            jj = toint(qq[3])
                            if 1 <= jj <= kmax
                                T[ii, jj] = abs(cf)
                            end
                        end
                    end
                elseif startswith(cn, "c5_")
                    qq = split(cn, "_")
                    length(qq) == 3 || continue
                    u = toint(qq[2])
                    w = toint(qq[3])
                    sval = 0.0
                    for (vr, cf) in constraint_object(cr).func.terms
                        if startswith(name(vr), "d_")
                            sval = abs(cf)
                        end
                    end
                    if u == 0 && 1 <= w <= n
                        Ssrc[w] = sval
                    elseif w == n + 1 && 1 <= u <= n
                        Ssnk[u] = sval
                    elseif 1 <= u <= n && 1 <= w <= n
                        Scc[u, w] = sval
                    end
                end
            end
        end
        function valid_cc(xs, xj, i, j)
            ei = xs[i] + xj[i]
            if partial
                return xs[j] <= ei && xs[j] + xj[j] >= ei + 1
            else
                return xs[j] == ei
            end
        end
        function maxflow(xs::Vector{Int}, xj::Vector{Int})
            NN = 2 * n + 2
            srcn = 1
            snkn = NN
            head = zeros(Int, NN)
            nxt = Int[]
            tov = Int[]
            rc = Float64[]
            ekind = Int[]
            eu = Int[]
            ev = Int[]
            ecap = Float64[]
            function addarc(a, b, c, kd, uu, ww)
                push!(tov, b); push!(rc, c); push!(nxt, head[a]); head[a] = length(tov)
                push!(tov, a); push!(rc, 0.0); push!(nxt, head[b]); head[b] = length(tov)
                push!(ekind, kd); push!(eu, uu); push!(ev, ww); push!(ecap, c)
                return nothing
            end
            for i in 1:n
                if xs[i] == 0 && Ssrc[i] > 0
                    addarc(srcn, 1 + i, Ssrc[i], 1, 0, i)
                end
                tc = T[i, xj[i]]
                if tc > 0
                    addarc(1 + i, 1 + n + i, tc, 2, i, i)
                end
                if xs[i] + xj[i] == L && Ssnk[i] > 0
                    addarc(1 + n + i, snkn, Ssnk[i], 4, i, n + 1)
                end
            end
            for i in 1:n, j in 1:n
                i == j && continue
                if Scc[i, j] > 0 && valid_cc(xs, xj, i, j)
                    addarc(1 + n + i, 1 + j, Scc[i, j], 3, i, j)
                end
            end
            level = fill(-1, NN)
            itp = zeros(Int, NN)
            queue = zeros(Int, NN)
            function dfs(x::Int, fl::Float64)::Float64
                x == snkn && return fl
                while itp[x] != 0
                    ed2 = itp[x]
                    y2 = tov[ed2]
                    if rc[ed2] > 1e-9 && level[y2] == level[x] + 1
                        dd = dfs(y2, min(fl, rc[ed2]))
                        if dd > 0.0
                            rc[ed2] -= dd
                            re = isodd(ed2) ? ed2 + 1 : ed2 - 1
                            rc[re] += dd
                            return dd
                        end
                    end
                    itp[x] = nxt[ed2]
                end
                return 0.0
            end
            while true
                fill!(level, -1)
                level[srcn] = 0
                qh = 1
                qt = 1
                queue[1] = srcn
                while qh <= qt
                    x = queue[qh]
                    qh += 1
                    ed = head[x]
                    while ed != 0
                        y = tov[ed]
                        if rc[ed] > 1e-9 && level[y] < 0
                            level[y] = level[x] + 1
                            qt += 1
                            queue[qt] = y
                        end
                        ed = nxt[ed]
                    end
                end
                level[snkn] < 0 && break
                for x in 1:NN
                    itp[x] = head[x]
                end
                while true
                    pushed = dfs(srcn, Inf)
                    pushed <= 0.0 && break
                end
            end
            nf = length(ekind)
            flows = zeros(nf)
            total = 0.0
            for q in 1:nf
                flows[q] = max(0.0, ecap[q] - rc[2 * q - 1])
                if ekind[q] == 1
                    total += flows[q]
                end
            end
            reach = [level[x] >= 0 for x in 1:NN]
            return (total, flows, ekind, eu, ev, ecap, reach)
        end
        function build_solution(xs::Vector{Int}, xj::Vector{Int})
            bres = maxflow(xs, xj)
            bvals = Dict{String,Float64}()
            for nm in vnames
                bvals[nm] = 0.0
            end
            function putv(nm, xv)
                if haskey(bvals, nm)
                    bvals[nm] = Float64(xv)
                end
                return nothing
            end
            for i in 1:n
                ei = xs[i] + xj[i]
                putv("s_$(i)", xs[i])
                putv("b_$(i)_$(xj[i])", 1.0)
                putv("d_0_$(i)", xs[i] == 0 ? 1.0 : 0.0)
                putv("d_$(i)_$(n + 1)", ei == L ? 1.0 : 0.0)
            end
            for i in 1:n, j in 1:n
                i == j && continue
                ei = xs[i] + xj[i]
                ej = xs[j] + xj[j]
                putv("d_$(i)_$(j)", valid_cc(xs, xj, i, j) ? 1.0 : 0.0)
                if partial
                    putv("cond1_$(i)_$(j)", xs[j] <= ei ? 1.0 : 0.0)
                    putv("cond2_$(i)_$(j)", ej >= ei + 1 ? 1.0 : 0.0)
                end
            end
            bfl = bres[2]; bk = bres[3]; bu = bres[4]; bw = bres[5]
            for q in eachindex(bfl)
                if bk[q] == 1
                    putv("f_0_$(bw[q])", bfl[q])
                elseif bk[q] == 3
                    putv("f_$(bu[q])_$(bw[q])", bfl[q])
                elseif bk[q] == 4
                    putv("f_$(bu[q])_$(n + 1)", bfl[q])
                end
            end
            return bvals, bres[1]
        end
        sv = zeros(Int, n)
        jv = ones(Int, n)
        for i in 1:n
            sv[i] = round(Int, get(fsol, "s_$(i)", 0.0))
            bb = -1.0
            for j in 1:kvec[i]
                xb = get(fsol, "b_$(i)_$(j)", 0.0)
                if xb > bb
                    bb = xb
                    jv[i] = j
                end
            end
        end
        for i in 1:n
            if sv[i] < 0 || sv[i] + jv[i] > L
                return fallback
            end
        end
        z0 = 0.0
        for i in 1:n
            z0 += get(fsol, "f_0_$(i)", 0.0)
        end
        tol(xx) = 1e-7 * max(1.0, abs(xx))
        okmove(i, s, j) = (1 <= j <= kvec[i]) && (0 <= s) && (s <= L - 1) && (s + j <= L)
        function trymove(i, s, j)
            os = sv[i]
            oj = jv[i]
            sv[i] = s
            jv[i] = j
            tval = maxflow(sv, jv)[1]
            sv[i] = os
            jv[i] = oj
            return tval
        end
        function gen_moves(gres)
            gfl = gres[2]; gk = gres[3]; gu = gres[4]; gw = gres[5]; reach = gres[7]
            mv = Set{Tuple{Int,Int,Int}}()
            function addm(i, s, j)
                if okmove(i, s, j) && !(s == sv[i] && j == jv[i])
                    push!(mv, (i, s, j))
                end
                return nothing
            end
            ee = [sv[i] + jv[i] for i in 1:n]
            nflow = zeros(n)
            for q in eachindex(gk)
                if gk[q] == 2
                    nflow[gu[q]] = gfl[q]
                end
            end
            cutl = Set{Int}()
            for i in 1:n
                inr = reach[1 + i]
                outr = reach[1 + n + i]
                if inr && !outr
                    push!(cutl, sv[i]); push!(cutl, ee[i])
                    for jj in 1:kvec[i]
                        addm(i, sv[i], jj)
                        addm(i, ee[i] - jj, jj)
                    end
                end
                if !inr && sv[i] > 0
                    for jj in 1:kvec[i]
                        addm(i, 0, jj)
                    end
                end
                if outr && ee[i] < L
                    push!(cutl, ee[i])
                    for jj in 1:kvec[i]
                        addm(i, L - jj, jj)
                    end
                    addm(i, sv[i], L - sv[i])
                end
            end
            for i in 1:n, j in 1:n
                i == j && continue
                (reach[1 + n + i] && !reach[1 + j]) || continue
                Scc[i, j] > 0 || continue
                if !valid_cc(sv, jv, i, j)
                    push!(cutl, ee[i])
                    for jj in 1:kvec[j]
                        addm(j, ee[i], jj)
                    end
                    if partial
                        if sv[j] <= ee[i]
                            for jj in (ee[i] - sv[j] + 1):kvec[j]
                                addm(j, sv[j], jj)
                            end
                        end
                        if ee[j] > ee[i]
                            for s2 in max(0, ee[j] - kvec[j]):ee[i]
                                addm(j, s2, ee[j] - s2)
                            end
                        end
                    end
                    lo = sv[j]
                    hi = partial ? ee[j] - 1 : sv[j]
                    for et in lo:hi
                        addm(i, sv[i], et - sv[i])
                        addm(i, et - jv[i], jv[i])
                    end
                end
            end
            for q in eachindex(gk)
                gk[q] == 3 || continue
                i = gu[q]
                j = gw[q]
                (reach[1 + n + i] && !reach[1 + j]) || continue
                push!(cutl, ee[i])
                for w in 1:n
                    (w != j && w != i && reach[1 + n + w]) || continue
                    addm(j, ee[w], jv[j])
                    if partial
                        addm(j, ee[w], ee[j] - ee[w])
                    end
                end
            end
            under = [u for u in 1:n if T[u, jv[u]] <= 0 || nflow[u] < 0.5 * T[u, jv[u]]]
            sort!(under, by = u -> (nflow[u], u))
            cl = sort!(collect(cutl))
            for u in under, c in cl, jj in 1:kvec[u]
                addm(u, c, jj)
                addm(u, c - jj, jj)
            end
            return sort!(collect(mv)), nflow
        end
        res = maxflow(sv, jv)
        curv = res[1]
        iters = 0
        nlook = 0
        while time() < deadline
            res = maxflow(sv, jv)
            curv = res[1]
            moves, nflow = gen_moves(res)
            bestv = curv
            bestm = (0, 0, 0)
            for (i, s, j) in moves
                time() > deadline && break
                tv1 = trymove(i, s, j)
                if tv1 > bestv + tol(bestv)
                    bestv = tv1
                    bestm = (i, s, j)
                end
            end
            plateau = Tuple{Int,Int,Int,Float64}[]
            if bestm[1] == 0
                for i in 1:n, s in 0:(L - 1), j in 1:kvec[i]
                    (s + j <= L) || continue
                    (s == sv[i] && j == jv[i]) && continue
                    time() > deadline && break
                    tv2 = trymove(i, s, j)
                    if tv2 > bestv + tol(bestv)
                        bestv = tv2
                        bestm = (i, s, j)
                    elseif tv2 >= curv - tol(curv)
                        push!(plateau, (i, s, j, tv2))
                    end
                end
            end
            if bestm[1] != 0
                sv[bestm[1]] = bestm[2]
                jv[bestm[1]] = bestm[3]
                iters += 1
                continue
            end
            found = false
            sort!(plateau, by = t -> (nflow[t[1]] / max(T[t[1], jv[t[1]]], 1e-9), -t[4], t[1], t[2], t[3]))
            for (i1, s1, j1, v1) in plateau
                time() > deadline && break
                os1 = sv[i1]
                oj1 = jv[i1]
                sv[i1] = s1
                jv[i1] = j1
                res2 = maxflow(sv, jv)
                mv2, nf2 = gen_moves(res2)
                b2v = curv
                b2m = (0, 0, 0)
                for (i2, s2, j2) in mv2
                    i2 == i1 && continue
                    time() > deadline && break
                    tv3 = trymove(i2, s2, j2)
                    if tv3 > b2v + tol(b2v)
                        b2v = tv3
                        b2m = (i2, s2, j2)
                    end
                end
                if b2m[1] != 0
                    sv[b2m[1]] = b2m[2]
                    jv[b2m[1]] = b2m[3]
                    found = true
                    nlook += 1
                    break
                end
                sv[i1] = os1
                jv[i1] = oj1
            end
            found || break
        end
        curv = maxflow(sv, jv)[1]
        if curv > z0 + tol(z0)
            fvals, fval = build_solution(sv, jv)
            return Dict{String,Any}("method" => "agent_generated", "variables" => fvals, "diagnostics" => Dict{String,Any}("improved" => true, "flow" => fval, "start_flow" => z0, "iters" => iters, "lookahead" => nlook))
        end
    catch err
    end
    return fallback
end