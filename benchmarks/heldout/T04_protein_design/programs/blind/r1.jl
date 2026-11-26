function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t0 + 0.5 * budget
    function parse_pd()
        m = lr.original.model
        vnames = lr.original.variable_names
        obj = Dict{String,Float64}()
        for (v, c) in objective_function(m).terms
            nm = name(v)
            obj[nm] = get(obj, nm, 0.0) + Float64(c)
        end
        vref = Dict{String,VariableRef}()
        for v in all_variables(m)
            vref[name(v)] = v
        end
        snames = Dict{Int,String}()
        yrec = Tuple{Int,Int,String}[]
        zrec = Tuple{Int,Int,Int,String}[]
        for nm in vnames
            parts = split(nm, "_")
            if length(parts) == 2 && parts[1] == "s"
                i = tryparse(Int, parts[2])
                i === nothing || (snames[i] = nm)
            elseif length(parts) == 3 && parts[1] == "y"
                i = tryparse(Int, parts[2]); a = tryparse(Int, parts[3])
                (i === nothing || a === nothing) || push!(yrec, (i, a, nm))
            elseif length(parts) == 4 && parts[1] == "z"
                p = tryparse(Int, parts[2]); l = tryparse(Int, parts[3]); r = tryparse(Int, parts[4])
                (p === nothing || l === nothing || r === nothing) || push!(zrec, (p, l, r, nm))
            end
        end
        S = isempty(snames) ? 0 : maximum(keys(snames))
        sname = [get(snames, i, "") for i in 1:S]
        ymax = fill(-1, S)
        for (i, a, nm) in yrec
            if 1 <= i <= S
                ymax[i] = max(ymax[i], a)
            end
        end
        nsig = zeros(Int, S); slo = zeros(Int, S)
        for i in 1:S
            ns = ymax[i] + 1
            if sname[i] != "" && haskey(vref, sname[i])
                v = vref[sname[i]]
                if has_upper_bound(v)
                    ns = floor(Int, upper_bound(v) + 1e-6) + 1
                end
                if has_lower_bound(v)
                    slo[i] = max(0, ceil(Int, lower_bound(v) - 1e-6))
                end
            end
            nsig[i] = max(ns, 1)
        end
        sc = [fill(Inf, nsig[i]) for i in 1:S]
        yname = [fill("", nsig[i]) for i in 1:S]
        for (i, a, nm) in yrec
            if 1 <= i <= S && slo[i] <= a < nsig[i]
                sc[i][a+1] = get(obj, nm, 0.0)
                yname[i][a+1] = nm
            end
        end
        P = 0
        for t in zrec
            P = max(P, t[1])
        end
        pl = zeros(Int, P); pr = zeros(Int, P)
        for (F, Sset) in list_of_constraint_types(m)
            F == AffExpr || continue
            for cref in all_constraints(m, F, Sset)
                cn = name(cref)
                is4 = startswith(cn, "c4_"); is5 = startswith(cn, "c5_")
                (is4 || is5) || continue
                p = tryparse(Int, cn[4:end])
                (p === nothing || p < 1 || p > P) && continue
                for (v, c) in constraint_object(cref).func.terms
                    vn = name(v)
                    if startswith(vn, "s_")
                        j = tryparse(Int, vn[3:end])
                        if j !== nothing && 1 <= j <= S && abs(c) > 1e-12
                            if is4
                                pl[p] = j
                            else
                                pr[p] = j
                            end
                        end
                    end
                end
            end
        end
        for p in 1:P
            (pl[p] == 0 || pr[p] == 0) && error("proteindesign heuristic: pair endpoints not found")
        end
        pc = [fill(Inf, nsig[pl[p]], nsig[pr[p]]) for p in 1:P]
        zn = [fill("", nsig[pl[p]], nsig[pr[p]]) for p in 1:P]
        for (p, l, r, nm) in zrec
            (1 <= p <= P) || continue
            if 0 <= l < nsig[pl[p]] && 0 <= r < nsig[pr[p]]
                cst = get(obj, nm, 0.0)
                if zn[p][l+1, r+1] == "" || cst < pc[p][l+1, r+1]
                    pc[p][l+1, r+1] = cst; zn[p][l+1, r+1] = nm
                end
            end
        end
        U = [copy(sc[i]) for i in 1:S]
        edict = Dict{Tuple{Int,Int},Int}()
        eu = Int[]; ev = Int[]; W = Matrix{Float64}[]
        for p in 1:P
            l = pl[p]; r = pr[p]
            if l == r
                for a in 1:nsig[l]
                    U[l][a] += pc[p][a, a]
                end
                continue
            end
            u = min(l, r); v = max(l, r)
            e = get(edict, (u, v), 0)
            if e == 0
                push!(eu, u); push!(ev, v); push!(W, zeros(nsig[u], nsig[v]))
                e = length(eu); edict[(u, v)] = e
            end
            M = W[e]
            if l == u
                for a in 1:nsig[u], b in 1:nsig[v]
                    M[a, b] += pc[p][a, b]
                end
            else
                for a in 1:nsig[u], b in 1:nsig[v]
                    M[a, b] += pc[p][b, a]
                end
            end
        end
        nbr = [Tuple{Int,Bool}[] for _ in 1:S]
        for e in eachindex(eu)
            push!(nbr[eu[e]], (e, true)); push!(nbr[ev[e]], (e, false))
        end
        return (S=S, nsig=nsig, sname=sname, yname=yname, P=P, pl=pl, pr=pr, zn=zn, U=U, eu=eu, ev=ev, W=W, nbr=nbr, obj=obj)
    end
    function build_vals(pd, xx)
        vals = Dict{String,Float64}()
        for nm in lr.original.variable_names
            vals[nm] = 0.0
        end
        for i in 1:pd.S
            pd.sname[i] != "" && (vals[pd.sname[i]] = Float64(xx[i] - 1))
            yn = pd.yname[i][xx[i]]
            yn != "" && (vals[yn] = 1.0)
        end
        for p in 1:pd.P
            zz = pd.zn[p][xx[pd.pl[p]], xx[pd.pr[p]]]
            zz != "" && (vals[zz] = 1.0)
        end
        return vals
    end
    pd = parse_pd()
    S = pd.S; nsig = pd.nsig; U = pd.U; W = pd.W; eu = pd.eu; ev = pd.ev; nbr = pd.nbr
    x = zeros(Int, S)
    dom = [[isfinite(U[i][a]) for a in 1:nsig[i]] for i in 1:S]
    trail = Tuple{Int,Int}[]
    nodes = 0
    timed_out = false
    function lcost(i, a)
        c = U[i][a]
        for (e, isU) in nbr[i]
            if isU
                j = ev[e]
                x[j] != 0 && (c += W[e][a, x[j]])
            else
                j = eu[e]
                x[j] != 0 && (c += W[e][x[j], a])
            end
        end
        return c
    end
    function dfs(depth)
        depth > S && return true
        bi = 0; bc = typemax(Int); bdeg = -1
        for i in 1:S
            x[i] != 0 && continue
            c = count(dom[i])
            if c < bc || (c == bc && length(nbr[i]) > bdeg)
                bi = i; bc = c; bdeg = length(nbr[i])
            end
        end
        bc == 0 && return false
        i = bi
        cands = Tuple{Int,Float64}[]
        for a in 1:nsig[i]
            dom[i][a] && push!(cands, (a, lcost(i, a)))
        end
        sort!(cands, by = t -> (t[2], t[1]))
        for (a, c) in cands
            nodes += 1
            if (nodes % 256 == 0) && time() > deadline
                timed_out = true
                return false
            end
            isfinite(c) || continue
            mark = length(trail)
            x[i] = a
            ok = true
            for (e, isU) in nbr[i]
                j = isU ? ev[e] : eu[e]
                x[j] != 0 && continue
                M = W[e]; cnt = 0
                dj = dom[j]
                for b in 1:nsig[j]
                    dj[b] || continue
                    w = isU ? M[a, b] : M[b, a]
                    if isfinite(w)
                        cnt += 1
                    else
                        dj[b] = false; push!(trail, (j, b))
                    end
                end
                if cnt == 0
                    ok = false; break
                end
            end
            if ok && dfs(depth + 1)
                return true
            end
            while length(trail) > mark
                (jj, bb) = pop!(trail)
                dom[jj][bb] = true
            end
            x[i] = 0
            timed_out && return false
        end
        return false
    end
    found = S == 0 ? true : dfs(1)
    if !found
        fill!(x, 0)
        for i in 1:S
            ba = 1; bv = Inf
            for a in 1:nsig[i]
                c = isfinite(U[i][a]) ? U[i][a] : 1e15
                for (e, isU) in nbr[i]
                    j = isU ? ev[e] : eu[e]
                    x[j] == 0 && continue
                    w = isU ? W[e][a, x[j]] : W[e][x[j], a]
                    c += isfinite(w) ? w : 1e12
                end
                if c < bv
                    bv = c; ba = a
                end
            end
            x[i] = ba
        end
    end
    tot = 0.0
    for i in 1:S
        tot += U[i][x[i]]
    end
    for e in eachindex(eu)
        tot += W[e][x[eu[e]], x[ev[e]]]
    end
    vals = build_vals(pd, x)
    diag = Dict{String,Any}("found" => found, "dfs_nodes" => nodes, "timed_out" => timed_out)
    isfinite(tot) && (diag["objective"] = tot)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t0 = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = t0 + max(0.05, 0.85 * budget - 0.5)
    function fallback(msg)
        vv = Dict{String,Float64}()
        for (k, v) in feasible_solution
            vv[String(k)] = Float64(v)
        end
        return Dict{String,Any}("method" => "agent_generated", "variables" => vv, "diagnostics" => Dict{String,Any}("improved" => false, "note" => msg))
    end
    function parse_pd()
        m = lr.original.model
        vnames = lr.original.variable_names
        obj = Dict{String,Float64}()
        for (v, c) in objective_function(m).terms
            nm = name(v)
            obj[nm] = get(obj, nm, 0.0) + Float64(c)
        end
        vref = Dict{String,VariableRef}()
        for v in all_variables(m)
            vref[name(v)] = v
        end
        snames = Dict{Int,String}()
        yrec = Tuple{Int,Int,String}[]
        zrec = Tuple{Int,Int,Int,String}[]
        for nm in vnames
            parts = split(nm, "_")
            if length(parts) == 2 && parts[1] == "s"
                i = tryparse(Int, parts[2])
                i === nothing || (snames[i] = nm)
            elseif length(parts) == 3 && parts[1] == "y"
                i = tryparse(Int, parts[2]); a = tryparse(Int, parts[3])
                (i === nothing || a === nothing) || push!(yrec, (i, a, nm))
            elseif length(parts) == 4 && parts[1] == "z"
                p = tryparse(Int, parts[2]); l = tryparse(Int, parts[3]); r = tryparse(Int, parts[4])
                (p === nothing || l === nothing || r === nothing) || push!(zrec, (p, l, r, nm))
            end
        end
        S = isempty(snames) ? 0 : maximum(keys(snames))
        sname = [get(snames, i, "") for i in 1:S]
        ymax = fill(-1, S)
        for (i, a, nm) in yrec
            if 1 <= i <= S
                ymax[i] = max(ymax[i], a)
            end
        end
        nsig = zeros(Int, S); slo = zeros(Int, S)
        for i in 1:S
            ns = ymax[i] + 1
            if sname[i] != "" && haskey(vref, sname[i])
                v = vref[sname[i]]
                if has_upper_bound(v)
                    ns = floor(Int, upper_bound(v) + 1e-6) + 1
                end
                if has_lower_bound(v)
                    slo[i] = max(0, ceil(Int, lower_bound(v) - 1e-6))
                end
            end
            nsig[i] = max(ns, 1)
        end
        sc = [fill(Inf, nsig[i]) for i in 1:S]
        yname = [fill("", nsig[i]) for i in 1:S]
        for (i, a, nm) in yrec
            if 1 <= i <= S && slo[i] <= a < nsig[i]
                sc[i][a+1] = get(obj, nm, 0.0)
                yname[i][a+1] = nm
            end
        end
        P = 0
        for t in zrec
            P = max(P, t[1])
        end
        pl = zeros(Int, P); pr = zeros(Int, P)
        for (F, Sset) in list_of_constraint_types(m)
            F == AffExpr || continue
            for cref in all_constraints(m, F, Sset)
                cn = name(cref)
                is4 = startswith(cn, "c4_"); is5 = startswith(cn, "c5_")
                (is4 || is5) || continue
                p = tryparse(Int, cn[4:end])
                (p === nothing || p < 1 || p > P) && continue
                for (v, c) in constraint_object(cref).func.terms
                    vn = name(v)
                    if startswith(vn, "s_")
                        j = tryparse(Int, vn[3:end])
                        if j !== nothing && 1 <= j <= S && abs(c) > 1e-12
                            if is4
                                pl[p] = j
                            else
                                pr[p] = j
                            end
                        end
                    end
                end
            end
        end
        for p in 1:P
            (pl[p] == 0 || pr[p] == 0) && error("proteindesign heuristic: pair endpoints not found")
        end
        pc = [fill(Inf, nsig[pl[p]], nsig[pr[p]]) for p in 1:P]
        zn = [fill("", nsig[pl[p]], nsig[pr[p]]) for p in 1:P]
        for (p, l, r, nm) in zrec
            (1 <= p <= P) || continue
            if 0 <= l < nsig[pl[p]] && 0 <= r < nsig[pr[p]]
                cst = get(obj, nm, 0.0)
                if zn[p][l+1, r+1] == "" || cst < pc[p][l+1, r+1]
                    pc[p][l+1, r+1] = cst; zn[p][l+1, r+1] = nm
                end
            end
        end
        U = [copy(sc[i]) for i in 1:S]
        edict = Dict{Tuple{Int,Int},Int}()
        eu = Int[]; ev = Int[]; W = Matrix{Float64}[]
        for p in 1:P
            l = pl[p]; r = pr[p]
            if l == r
                for a in 1:nsig[l]
                    U[l][a] += pc[p][a, a]
                end
                continue
            end
            u = min(l, r); v = max(l, r)
            e = get(edict, (u, v), 0)
            if e == 0
                push!(eu, u); push!(ev, v); push!(W, zeros(nsig[u], nsig[v]))
                e = length(eu); edict[(u, v)] = e
            end
            M = W[e]
            if l == u
                for a in 1:nsig[u], b in 1:nsig[v]
                    M[a, b] += pc[p][a, b]
                end
            else
                for a in 1:nsig[u], b in 1:nsig[v]
                    M[a, b] += pc[p][b, a]
                end
            end
        end
        nbr = [Tuple{Int,Bool}[] for _ in 1:S]
        for e in eachindex(eu)
            push!(nbr[eu[e]], (e, true)); push!(nbr[ev[e]], (e, false))
        end
        return (S=S, nsig=nsig, sname=sname, yname=yname, P=P, pl=pl, pr=pr, zn=zn, U=U, eu=eu, ev=ev, W=W, nbr=nbr, obj=obj)
    end
    function build_vals(pd, xx)
        vals = Dict{String,Float64}()
        for nm in lr.original.variable_names
            vals[nm] = 0.0
        end
        for i in 1:pd.S
            pd.sname[i] != "" && (vals[pd.sname[i]] = Float64(xx[i] - 1))
            yn = pd.yname[i][xx[i]]
            yn != "" && (vals[yn] = 1.0)
        end
        for p in 1:pd.P
            zz = pd.zn[p][xx[pd.pl[p]], xx[pd.pr[p]]]
            zz != "" && (vals[zz] = 1.0)
        end
        return vals
    end
    function search()
        pd = parse_pd()
        S = pd.S
        S == 0 && return nothing
        nsig = pd.nsig; U = pd.U; W = pd.W; eu = pd.eu; ev = pd.ev; nbr = pd.nbr
        nE = length(eu)
        obj0 = 0.0
        for (nm, c) in pd.obj
            obj0 += c * Float64(get(feasible_solution, nm, 0.0))
        end
        tot = 0.0
        for i in 1:S
            mx = 0.0
            for c in U[i]
                isfinite(c) && (mx = max(mx, abs(c)))
            end
            tot += mx
        end
        for e in 1:nE
            mx = 0.0
            for c in W[e]
                isfinite(c) && (mx = max(mx, abs(c)))
            end
            tot += mx
        end
        BIG = 10.0 * tot + 1e6
        Up = [[isfinite(c) ? c : BIG for c in U[i]] for i in 1:S]
        Wp = [map(c -> isfinite(c) ? c : BIG, W[e]) for e in 1:nE]
        allowed = [[isfinite(c) for c in U[i]] for i in 1:S]
        x = zeros(Int, S)
        for i in 1:S
            sv = pd.sname[i] == "" ? 0.0 : Float64(get(feasible_solution, pd.sname[i], 0.0))
            x[i] = clamp(round(Int, sv) + 1, 1, nsig[i])
        end
        function true_energy(xx)
            t = 0.0
            for i in 1:S
                t += U[i][xx[i]]
            end
            for e in 1:nE
                t += W[e][xx[eu[e]], xx[ev[e]]]
            end
            return t
        end
        xb = copy(x)
        Eb = [true_energy(x)]
        L = [zeros(nsig[i]) for i in 1:S]
        Ecur = [0.0]
        T = [zeros(Int, nsig[i]) for i in 1:S]
        itc = [0]
        function build!()
            for i in 1:S
                copyto!(L[i], Up[i])
            end
            E = 0.0
            for i in 1:S
                E += Up[i][x[i]]
            end
            for e in 1:nE
                u = eu[e]; v = ev[e]; M = Wp[e]; xu = x[u]; xv = x[v]
                Lu = L[u]; Lv = L[v]
                for a in 1:nsig[u]
                    Lu[a] += M[a, xv]
                end
                for b in 1:nsig[v]
                    Lv[b] += M[xu, b]
                end
                E += M[xu, xv]
            end
            Ecur[1] = E
            return nothing
        end
        function move!(i, a)
            old = x[i]
            old == a && return nothing
            Ecur[1] += L[i][a] - L[i][old]
            for (e, isU) in nbr[i]
                M = Wp[e]
                if isU
                    j = ev[e]; Lj = L[j]
                    for b in 1:nsig[j]
                        Lj[b] += M[a, b] - M[old, b]
                    end
                else
                    j = eu[e]; Lj = L[j]
                    for b in 1:nsig[j]
                        Lj[b] += M[b, a] - M[b, old]
                    end
                end
            end
            x[i] = a
            return nothing
        end
        function try_best!()
            if Ecur[1] < Eb[1] - 1e-7
                te = true_energy(x)
                if te < Eb[1] - 1e-7
                    Eb[1] = te
                    copyto!(xb, x)
                end
            end
            return nothing
        end
        function icm!(frozen)
            while true
                ch = false
                for i in 1:S
                    i == frozen && continue
                    Li = L[i]; xi = x[i]; bv = Li[xi]; ba = xi; al = allowed[i]
                    for a in 1:nsig[i]
                        if al[a] && Li[a] < bv - 1e-9
                            bv = Li[a]; ba = a
                        end
                    end
                    if ba != xi
                        move!(i, ba); ch = true
                    end
                end
                ch || break
                time() > deadline && break
            end
            return nothing
        end
        function pairdesc!()
            anyimp = false
            for e in 1:nE
                u = eu[e]; v = ev[e]; M = Wp[e]; xu = x[u]; xv = x[v]
                Lu = L[u]; Lv = L[v]; alu = allowed[u]; alv = allowed[v]
                base = Lu[xu] + Lv[xv] - M[xu, xv]
                bd = -1e-9; ba = 0; bb = 0
                for a in 1:nsig[u]
                    alu[a] || continue
                    Au = Lu[a] - M[a, xv] - base
                    for b in 1:nsig[v]
                        alv[b] || continue
                        d = Au + Lv[b] - M[xu, b] + M[a, b]
                        if d < bd
                            bd = d; ba = a; bb = b
                        end
                    end
                end
                if ba != 0
                    move!(u, ba); move!(v, bb); anyimp = true
                end
            end
            return anyimp
        end
        function localsearch!(frozen)
            icm!(frozen)
            while time() < deadline
                icm!(0)
                pairdesc!() || break
            end
            try_best!()
            return nothing
        end
        tenure_base = 3 + S ÷ 4
        function tabu!(maxNoImp)
            bestRun = Ecur[1]
            since = 0
            while since < maxNoImp
                time() > deadline && break
                itc[1] += 1
                it = itc[1]
                bd = Inf; m1 = 0; a1 = 0; m2 = 0; a2 = 0
                E0 = Ecur[1]
                asp = bestRun - 1e-9 - E0
                for i in 1:S
                    Li = L[i]; xi = x[i]; base = Li[xi]; Ti = T[i]; al = allowed[i]
                    for a in 1:nsig[i]
                        (a == xi || !al[a]) && continue
                        d = Li[a] - base
                        d < bd || continue
                        (Ti[a] > it && !(d < asp)) && continue
                        bd = d; m1 = i; a1 = a; m2 = 0; a2 = 0
                    end
                end
                for e in 1:nE
                    u = eu[e]; v = ev[e]; M = Wp[e]; xu = x[u]; xv = x[v]
                    Lu = L[u]; Lv = L[v]; alu = allowed[u]; alv = allowed[v]; Tu = T[u]; Tv = T[v]
                    base = Lu[xu] + Lv[xv] - M[xu, xv]
                    for a in 1:nsig[u]
                        (a == xu || !alu[a]) && continue
                        Au = Lu[a] - M[a, xv] - base
                        tu = Tu[a] > it
                        for b in 1:nsig[v]
                            (b == xv || !alv[b]) && continue
                            d = Au + Lv[b] - M[xu, b] + M[a, b]
                            d < bd || continue
                            ((tu || Tv[b] > it) && !(d < asp)) && continue
                            bd = d; m1 = u; a1 = a; m2 = v; a2 = b
                        end
                    end
                end
                m1 == 0 && break
                ten = tenure_base + (it % 4)
                o1 = x[m1]
                move!(m1, a1)
                T[m1][o1] = it + ten
                if m2 != 0
                    o2 = x[m2]
                    move!(m2, a2)
                    T[m2][o2] = it + ten
                end
                if Ecur[1] < bestRun - 1e-9
                    bestRun = Ecur[1]; since = 0
                    try_best!()
                else
                    since += 1
                end
            end
            return nothing
        end
        maxNoImp = 100 + 10 * S
        build!()
        localsearch!(0)
        tabu!(maxNoImp)
        nst = sum(nsig)
        nalt = 0
        for i in 1:S
            nalt += count(allowed[i]) - 1
        end
        restarts = 0
        k = 0
        maxextra = max(1, S ÷ 3)
        while nalt > 0 && time() < deadline
            k += 1
            rnd = (k - 1) ÷ nst
            idx = (k - 1) % nst
            i = 1; r = idx
            while r >= nsig[i]
                r -= nsig[i]; i += 1
            end
            a = r + 1
            (!allowed[i][a] || (rnd == 0 && a == xb[i])) && continue
            copyto!(x, xb)
            build!()
            move!(i, a)
            nextra = min(rnd, maxextra)
            for t in 1:nextra
                j = 1 + ((k * 7919 + t * 104729 + rnd * 31) % S)
                j == i && continue
                c = 1 + ((k * 15485863 + t * 32452843) % nsig[j])
                allowed[j][c] && move!(j, c)
            end
            icm!(i)
            localsearch!(0)
            tabu!(maxNoImp)
            restarts += 1
        end
        if isfinite(Eb[1]) && Eb[1] < obj0 - 1e-6
            vals = build_vals(pd, xb)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => Dict{String,Any}("improved" => true, "objective" => Eb[1], "start_objective" => obj0, "restarts" => restarts, "tabu_iters" => itc[1]))
        end
        return nothing
    end
    res = try
        search()
    catch err
        nothing
    end
    res === nothing && return fallback("no_improvement")
    return res
end