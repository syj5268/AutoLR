function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = tstart + max(0.3, 0.25 * budget)
    orig = lr.original
    model = orig.model
    vnames = String[string(s) for s in orig.variable_names]
    nv = length(vnames)
    vio(s::Int, rhs::Float64, a::Float64) = s == 0 ? abs(a - rhs) : (s == 1 ? max(0.0, a - rhs) : max(0.0, rhs - a))
    idx = Dict{String,Int}()
    for j in 1:nv
        idx[vnames[j]] = j
    end
    vref_idx = Dict{VariableRef,Int}()
    for vr in all_variables(model)
        jv = get(idx, name(vr), 0)
        if jv > 0
            vref_idx[vr] = jv
        end
    end
    lbv = zeros(nv)
    ubv = ones(nv)
    for (vr, jv) in vref_idx
        if is_binary(vr)
            lbv[jv] = has_lower_bound(vr) ? max(0.0, lower_bound(vr)) : 0.0
            ubv[jv] = has_upper_bound(vr) ? min(1.0, upper_bound(vr)) : 1.0
        else
            lbv[jv] = has_lower_bound(vr) ? lower_bound(vr) : -Inf
            ubv[jv] = has_upper_bound(vr) ? upper_bound(vr) : Inf
        end
        if is_fixed(vr)
            lbv[jv] = fix_value(vr)
            ubv[jv] = fix_value(vr)
        end
    end
    cobj = zeros(nv)
    objf = objective_function(model)
    if objf isa AffExpr
        for (vr, cf) in objf.terms
            jo = get(vref_idx, vr, 0)
            if jo > 0
                cobj[jo] += Float64(cf)
            end
        end
    elseif objf isa VariableRef
        jo1 = get(vref_idx, objf, 0)
        if jo1 > 0
            cobj[jo1] += 1.0
        end
    end
    sgn = orig.objective_sense == :Min ? -1.0 : 1.0
    prof = sgn .* cobj
    rterms = Vector{Vector{Tuple{Int,Float64}}}()
    rsense = Int[]
    rrhs = Float64[]
    rname = String[]
    for (F, S) in list_of_constraint_types(model)
        if !(S <: MOI.EqualTo || S <: MOI.LessThan || S <: MOI.GreaterThan)
            continue
        end
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            f = co.func
            st = co.set
            tm = Tuple{Int,Float64}[]
            cst = 0.0
            okf = true
            if f isa VariableRef
                jf = get(vref_idx, f, 0)
                if jf == 0
                    okf = false
                else
                    push!(tm, (jf, 1.0))
                end
            elseif f isa AffExpr
                for (vr, cf) in f.terms
                    jf2 = get(vref_idx, vr, 0)
                    if jf2 == 0
                        okf = false
                    else
                        push!(tm, (jf2, Float64(cf)))
                    end
                end
                cst = Float64(f.constant)
            else
                okf = false
            end
            okf || continue
            if st isa MOI.EqualTo
                push!(rsense, 0); push!(rrhs, Float64(st.value) - cst)
            elseif st isa MOI.LessThan
                push!(rsense, 1); push!(rrhs, Float64(st.upper) - cst)
            else
                push!(rsense, 2); push!(rrhs, Float64(st.lower) - cst)
            end
            push!(rterms, tm)
            push!(rname, name(cref))
        end
    end
    nRow = length(rterms)
    forb = falses(nv)
    coup = Int[]
    for r in 1:nRow
        tm = rterms[r]
        if length(tm) == 0
            continue
        end
        if length(tm) == 1
            j1, c1 = tm[1]
            ok0 = vio(rsense[r], rrhs[r], 0.0) <= 1e-9
            ok1 = vio(rsense[r], rrhs[r], c1) <= 1e-9
            if ok0
                if !ok1
                    forb[j1] = true
                end
                continue
            end
            push!(coup, r)
            continue
        end
        rn = rname[r]
        if startswith(rn, "c1_") || startswith(rn, "c2_")
            continue
        end
        push!(coup, r)
    end
    nR = length(coup)
    cs = Int[]
    cr = Float64[]
    vrows = [Tuple{Int,Float64}[] for _ in 1:nv]
    nsc = ones(nR)
    for ri in 1:nR
        r = coup[ri]
        push!(cs, rsense[r]); push!(cr, rrhs[r])
        sm = 0.0; cn = 0
        for (j, c) in rterms[r]
            if c != 0.0
                push!(vrows[j], (ri, c)); sm += abs(c); cn += 1
            end
        end
        nsc[ri] = (cn > 0 && sm > 0) ? cn / sm : 1.0
    end
    isx = falses(nv); isy = falses(nv)
    xinf = zeros(Int, nv, 3); yinf = zeros(Int, nv, 5)
    Kt = 0; Vt = 0; Ht = 0; It = 0; At = 0
    for j in 1:nv
        pr = split(vnames[j], '_')
        if length(pr) == 4 && pr[1] == "x"
            q1 = tryparse(Int, pr[2]); q2 = tryparse(Int, pr[3]); q3 = tryparse(Int, pr[4])
            if q1 !== nothing && q2 !== nothing && q3 !== nothing && q1 > 0 && q2 > 0 && q3 > 0
                isx[j] = true; xinf[j, 1] = q1; xinf[j, 2] = q2; xinf[j, 3] = q3
                Kt = max(Kt, q1); Vt = max(Vt, q2); Ht = max(Ht, q3)
            end
        elseif length(pr) == 6 && pr[1] == "y"
            qs = [tryparse(Int, pr[t]) for t in 2:6]
            if all(z -> z !== nothing && z > 0, qs)
                isy[j] = true
                for t in 1:5
                    yinf[j, t] = qs[t]
                end
                Kt = max(Kt, yinf[j, 1]); Vt = max(Vt, yinf[j, 2]); Ht = max(Ht, yinf[j, 3]); It = max(It, yinf[j, 4]); At = max(At, yinf[j, 5])
            end
        end
    end
    K = Kt; V = Vt; H = Ht; I = It; A = At
    xid = zeros(Int, max(K, 1), max(V, 1), max(H, 1))
    yid = zeros(Int, max(K, 1), max(V, 1), max(H, 1), max(I, 1), max(A, 1))
    nApt = zeros(Int, max(V, 1))
    for j in 1:nv
        if isx[j]
            xid[xinf[j, 1], xinf[j, 2], xinf[j, 3]] = j
        elseif isy[j]
            yid[yinf[j, 1], yinf[j, 2], yinf[j, 3], yinf[j, 4], yinf[j, 5]] = j
            nApt[yinf[j, 2]] = max(nApt[yinf[j, 2]], yinf[j, 5])
        end
    end
    allow = [(!forb[j]) && ubv[j] >= 1.0 - 1e-9 && lbv[j] <= 1e-9 for j in 1:nv]
    zeroout = Dict{String,Float64}()
    for j in 1:nv
        zeroout[vnames[j]] = isfinite(lbv[j]) ? max(lbv[j], min(0.0, ubv[j])) : min(0.0, ubv[j])
    end
    if K == 0 || V == 0 || H == 0
        return Dict{String,Any}("method" => "agent_generated", "variables" => zeroout, "diagnostics" => Dict{String,Any}("note" => "no structure"))
    end
    optk = Vector{Vector{Tuple{Int,Int}}}(undef, K)
    cx = Vector{Vector{Vector{Float64}}}(undef, K)
    potk = Vector{Vector{Float64}}(undef, K)
    for k in 1:K
        ol = Tuple{Int,Int}[]; cl = Vector{Float64}[]; pl = Float64[]
        for v in 1:V, h in 1:H
            jx = xid[k, v, h]
            (jx == 0 || !allow[jx]) && continue
            cv = zeros(nR)
            for (r, c) in vrows[jx]
                cv[r] += c
            end
            pt = prof[jx]
            for a in 1:nApt[v]
                bp = 0.0
                for i in 1:I
                    jy = yid[k, v, h, i, a]
                    if jy > 0 && allow[jy] && prof[jy] > bp
                        bp = prof[jy]
                    end
                end
                pt += bp
            end
            push!(ol, (v, h)); push!(cl, cv); push!(pl, pt)
        end
        optk[k] = ol; cx[k] = cl; potk[k] = pl
    end
    if any(isempty, optk)
        return Dict{String,Any}("method" => "agent_generated", "variables" => zeroout, "diagnostics" => Dict{String,Any}("note" => "empty options"))
    end
    sufmax = zeros(nR, K + 1); sufmin = zeros(nR, K + 1)
    for k in K:-1:1
        for r in 1:nR
            mx = -Inf; mn = Inf
            for cv in cx[k]
                mx = max(mx, cv[r]); mn = min(mn, cv[r])
            end
            sufmax[r, k] = sufmax[r, k + 1] + mx
            sufmin[r, k] = sufmin[r, k + 1] + mn
        end
    end
    choice = zeros(Int, K)
    bestc = ones(Int, K)
    flags = zeros(Int, 3)
    actd = zeros(nR)
    function dfs(kk::Int)::Bool
        flags[3] += 1
        if (flags[3] & 255) == 0 && (time() > deadline || flags[3] > 3000000)
            flags[2] = 1
        end
        flags[2] == 1 && return false
        if kk > K
            for r in 1:nR
                if vio(cs[r], cr[r], actd[r]) > 1e-7
                    return false
                end
            end
            copyto!(bestc, choice)
            flags[1] = 1
            return true
        end
        for r in 1:nR
            if cs[r] != 1 && actd[r] + sufmax[r, kk] < cr[r] - 1e-7
                return false
            end
            if cs[r] != 2 && actd[r] + sufmin[r, kk] > cr[r] + 1e-7
                return false
            end
        end
        local no = length(optk[kk])
        local scv = zeros(no)
        for o in 1:no
            local tt = 0.0
            local cvv = cx[kk][o]
            for r in 1:nR
                tt += vio(cs[r], cr[r], actd[r] + cvv[r]) * nsc[r]
            end
            scv[o] = tt
        end
        local pk = potk[kk]
        local kys = [(scv[o], -pk[o], o) for o in 1:no]
        local ordv = sortperm(kys)
        for o in ordv
            local cw = cx[kk][o]
            for r in 1:nR
                actd[r] += cw[r]
            end
            choice[kk] = o
            local res = dfs(kk + 1)
            for r in 1:nR
                actd[r] -= cw[r]
            end
            res && return true
            flags[2] == 1 && return false
        end
        return false
    end
    dfs(1)
    if flags[1] == 0
        cur = ones(Int, K)
        av = zeros(nR)
        for k in 1:K
            av .+= cx[k][1]
        end
        tmpv = zeros(nR)
        for pass in 1:100000
            time() > tstart + 0.6 * budget && break
            cv0 = 0.0
            for r in 1:nR
                cv0 += vio(cs[r], cr[r], av[r]) * nsc[r]
            end
            cv0 <= 1e-9 && break
            bk = 0; bo = 0; bv = cv0
            for k in 1:K, o in 1:length(optk[k])
                o == cur[k] && continue
                tt2 = 0.0
                for r in 1:nR
                    tt2 += vio(cs[r], cr[r], av[r] - cx[k][cur[k]][r] + cx[k][o][r]) * nsc[r]
                end
                if tt2 < bv - 1e-12
                    bv = tt2; bk = k; bo = o
                end
            end
            bk == 0 && break
            for r in 1:nR
                av[r] = av[r] - cx[bk][cur[bk]][r] + cx[bk][bo][r]
            end
            cur[bk] = bo
        end
        copyto!(bestc, cur)
    end
    vals = zeros(nv)
    for j in 1:nv
        vals[j] = zeroout[vnames[j]]
    end
    for k in 1:K
        (v, h) = optk[k][bestc[k]]
        vals[xid[k, v, h]] = 1.0
    end
    rows_ok = true
    for r in 1:nRow
        acc = 0.0
        for (j, c) in rterms[r]
            acc += c * vals[j]
        end
        if vio(rsense[r], rrhs[r], acc) > 1e-6
            rows_ok = false
            break
        end
    end
    out = Dict{String,Float64}()
    for j in 1:nv
        out[vnames[j]] = vals[j]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("dfs_found" => flags[1] == 1, "nodes" => flags[3], "rows_ok" => rows_ok, "coupling_rows" => nR))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = tstart + max(0.2, 0.8 * budget - 2.0)
    orig = lr.original
    model = orig.model
    vnames = String[string(s) for s in orig.variable_names]
    nv = length(vnames)
    fsd = Dict{String,Float64}()
    for nm in vnames
        fsd[nm] = Float64(get(feasible_solution, nm, 0.0))
    end
    retin(msg::String, its::Int) = Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => Dict{String,Any}("improved" => false, "note" => msg, "iterations" => its))
    vio(s::Int, rhs::Float64, a::Float64) = s == 0 ? abs(a - rhs) : (s == 1 ? max(0.0, a - rhs) : max(0.0, rhs - a))
    idx = Dict{String,Int}()
    for j in 1:nv
        idx[vnames[j]] = j
    end
    vref_idx = Dict{VariableRef,Int}()
    for vr in all_variables(model)
        jv = get(idx, name(vr), 0)
        if jv > 0
            vref_idx[vr] = jv
        end
    end
    lbv = zeros(nv)
    ubv = ones(nv)
    for (vr, jv) in vref_idx
        if is_binary(vr)
            lbv[jv] = has_lower_bound(vr) ? max(0.0, lower_bound(vr)) : 0.0
            ubv[jv] = has_upper_bound(vr) ? min(1.0, upper_bound(vr)) : 1.0
        else
            lbv[jv] = has_lower_bound(vr) ? lower_bound(vr) : -Inf
            ubv[jv] = has_upper_bound(vr) ? upper_bound(vr) : Inf
        end
        if is_fixed(vr)
            lbv[jv] = fix_value(vr)
            ubv[jv] = fix_value(vr)
        end
    end
    cobj = zeros(nv)
    objf = objective_function(model)
    if objf isa AffExpr
        for (vr, cf) in objf.terms
            jo = get(vref_idx, vr, 0)
            if jo > 0
                cobj[jo] += Float64(cf)
            end
        end
    elseif objf isa VariableRef
        jo1 = get(vref_idx, objf, 0)
        if jo1 > 0
            cobj[jo1] += 1.0
        end
    end
    sgn = orig.objective_sense == :Min ? -1.0 : 1.0
    prof = sgn .* cobj
    rterms = Vector{Vector{Tuple{Int,Float64}}}()
    rsense = Int[]
    rrhs = Float64[]
    rname = String[]
    for (F, S) in list_of_constraint_types(model)
        if !(S <: MOI.EqualTo || S <: MOI.LessThan || S <: MOI.GreaterThan)
            continue
        end
        for cref in all_constraints(model, F, S)
            co = constraint_object(cref)
            f = co.func
            st = co.set
            tm = Tuple{Int,Float64}[]
            cst = 0.0
            okf = true
            if f isa VariableRef
                jf = get(vref_idx, f, 0)
                if jf == 0
                    okf = false
                else
                    push!(tm, (jf, 1.0))
                end
            elseif f isa AffExpr
                for (vr, cf) in f.terms
                    jf2 = get(vref_idx, vr, 0)
                    if jf2 == 0
                        okf = false
                    else
                        push!(tm, (jf2, Float64(cf)))
                    end
                end
                cst = Float64(f.constant)
            else
                okf = false
            end
            okf || continue
            if st isa MOI.EqualTo
                push!(rsense, 0); push!(rrhs, Float64(st.value) - cst)
            elseif st isa MOI.LessThan
                push!(rsense, 1); push!(rrhs, Float64(st.upper) - cst)
            else
                push!(rsense, 2); push!(rrhs, Float64(st.lower) - cst)
            end
            push!(rterms, tm)
            push!(rname, name(cref))
        end
    end
    nRow = length(rterms)
    forb = falses(nv)
    coup = Int[]
    for r in 1:nRow
        tm = rterms[r]
        if length(tm) == 0
            continue
        end
        if length(tm) == 1
            j1, c1 = tm[1]
            ok0 = vio(rsense[r], rrhs[r], 0.0) <= 1e-9
            ok1 = vio(rsense[r], rrhs[r], c1) <= 1e-9
            if ok0
                if !ok1
                    forb[j1] = true
                end
                continue
            end
            push!(coup, r)
            continue
        end
        rn = rname[r]
        if startswith(rn, "c1_") || startswith(rn, "c2_")
            continue
        end
        push!(coup, r)
    end
    nR = length(coup)
    cs = Int[]
    cr = Float64[]
    vrows = [Tuple{Int,Float64}[] for _ in 1:nv]
    nsc = ones(nR)
    for ri in 1:nR
        r = coup[ri]
        push!(cs, rsense[r]); push!(cr, rrhs[r])
        sm = 0.0; cn = 0
        for (j, c) in rterms[r]
            if c != 0.0
                push!(vrows[j], (ri, c)); sm += abs(c); cn += 1
            end
        end
        nsc[ri] = (cn > 0 && sm > 0) ? cn / sm : 1.0
    end
    isx = falses(nv); isy = falses(nv)
    xinf = zeros(Int, nv, 3); yinf = zeros(Int, nv, 5)
    Kt = 0; Vt = 0; Ht = 0; It = 0; At = 0
    for j in 1:nv
        pr = split(vnames[j], '_')
        if length(pr) == 4 && pr[1] == "x"
            q1 = tryparse(Int, pr[2]); q2 = tryparse(Int, pr[3]); q3 = tryparse(Int, pr[4])
            if q1 !== nothing && q2 !== nothing && q3 !== nothing && q1 > 0 && q2 > 0 && q3 > 0
                isx[j] = true; xinf[j, 1] = q1; xinf[j, 2] = q2; xinf[j, 3] = q3
                Kt = max(Kt, q1); Vt = max(Vt, q2); Ht = max(Ht, q3)
            end
        elseif length(pr) == 6 && pr[1] == "y"
            qs = [tryparse(Int, pr[t]) for t in 2:6]
            if all(z -> z !== nothing && z > 0, qs)
                isy[j] = true
                for t in 1:5
                    yinf[j, t] = qs[t]
                end
                Kt = max(Kt, yinf[j, 1]); Vt = max(Vt, yinf[j, 2]); Ht = max(Ht, yinf[j, 3]); It = max(It, yinf[j, 4]); At = max(At, yinf[j, 5])
            end
        end
    end
    K = Kt; V = Vt; H = Ht; I = It; A = At
    if K == 0 || V == 0 || H == 0 || I == 0 || A == 0
        return retin("no structure", 0)
    end
    xid = zeros(Int, K, V, H)
    yid = zeros(Int, K, V, H, I, A)
    nApt = zeros(Int, V)
    for j in 1:nv
        if isx[j]
            xid[xinf[j, 1], xinf[j, 2], xinf[j, 3]] = j
        elseif isy[j]
            yid[yinf[j, 1], yinf[j, 2], yinf[j, 3], yinf[j, 4], yinf[j, 5]] = j
            nApt[yinf[j, 2]] = max(nApt[yinf[j, 2]], yinf[j, 5])
        end
    end
    allow = [(!forb[j]) && ubv[j] >= 1.0 - 1e-9 && lbv[j] <= 1e-9 for j in 1:nv]
    val = zeros(nv)
    for j in 1:nv
        val[j] = fsd[vnames[j]]
    end
    dv = zeros(Int, K); dh = zeros(Int, K)
    for k in 1:K, v in 1:V, h in 1:H
        jx = xid[k, v, h]
        if jx > 0 && val[jx] > 0.5
            dv[k] = v; dh[k] = h
        end
    end
    if any(==(0), dv)
        return retin("no design", 0)
    end
    sec = zeros(Int, K, A)
    for k in 1:K
        v = dv[k]; h = dh[k]
        for a in 1:nApt[v], i in 1:I
            jy = yid[k, v, h, i, a]
            if jy > 0 && val[jy] > 0.5
                sec[k, a] = i
            end
        end
    end
    sord = Array{Vector{Int},3}(undef, K, V, H)
    for k in 1:K, v in 1:V, h in 1:H
        n = nApt[v]
        nb = zeros(n)
        for a in 1:n
            bp = 0.0
            for i in 1:I
                jy = yid[k, v, h, i, a]
                if jy > 0 && allow[jy] && prof[jy] > bp
                    bp = prof[jy]
                end
            end
            nb[a] = -bp
        end
        sord[k, v, h] = sortperm(nb)
    end
    sp = 0.0; cp = 0
    for j in 1:nv
        if isy[j] && allow[j] && prof[j] > 0
            sp += prof[j]; cp += 1
        end
    end
    pbar = cp > 0 ? sp / cp : 1.0
    w0 = zeros(nR)
    for r in 1:nR
        w0[r] = 0.5 * pbar * nsc[r]
    end
    wmin = w0 .* 1e-3
    wmax = w0 .* 1e3
    function penall(av::Vector{Float64}, dd::Vector{Float64}, ww::Vector{Float64}, css::Vector{Int}, crr::Vector{Float64})
        local pn = 0.0
        local mxv = 0.0
        for r_ in 1:length(av)
            local q_ = vio(css[r_], crr[r_], av[r_] + dd[r_])
            pn += ww[r_] * q_
            if q_ > mxv
                mxv = q_
            end
        end
        return pn, mxv
    end
    function addv!(av::Vector{Float64}, jj::Int, sg::Float64)
        for (r_, c_) in vrows[jj]
            av[r_] += sg * c_
        end
        return nothing
    end
    function calc_state!(av::Vector{Float64}, bd::Vector{Int}, bh::Vector{Int}, bs::Matrix{Int})
        fill!(av, 0.0)
        local pp = 0.0
        for k_ in 1:K
            local v_ = bd[k_]
            local h_ = bh[k_]
            local jx_ = xid[k_, v_, h_]
            pp += prof[jx_]
            for (r_, c_) in vrows[jx_]
                av[r_] += c_
            end
            for a_ in 1:nApt[v_]
                local s_ = bs[k_, a_]
                if s_ > 0
                    local jy_ = yid[k_, v_, h_, s_, a_]
                    pp += prof[jy_]
                    for (r_, c_) in vrows[jy_]
                        av[r_] += c_
                    end
                end
            end
        end
        return pp
    end
    function build_vals(bd::Vector{Int}, bh::Vector{Int}, bs::Matrix{Int})
        local vals_ = zeros(nv)
        for k_ in 1:K
            local v_ = bd[k_]
            local h_ = bh[k_]
            vals_[xid[k_, v_, h_]] = 1.0
            for a_ in 1:nApt[v_]
                local s_ = bs[k_, a_]
                if s_ > 0
                    vals_[yid[k_, v_, h_, s_, a_]] = 1.0
                end
            end
        end
        return vals_
    end
    function exact_ok(vals_::Vector{Float64})
        for r_ in 1:nRow
            local acc_ = 0.0
            for (j_, c_) in rterms[r_]
                acc_ += c_ * vals_[j_]
            end
            if vio(rsense[r_], rrhs[r_], acc_) > 1e-6
                return false
            end
        end
        for j_ in 1:nv
            if vals_[j_] < lbv[j_] - 1e-9 || vals_[j_] > ubv[j_] + 1e-9
                return false
            end
        end
        return true
    end
    tol = 1e-7
    zr = zeros(nR)
    d = zeros(nR)
    b2 = zeros(nR)
    basev = zeros(nR)
    tmpact = zeros(nR)
    act = zeros(nR)
    P = calc_state!(act, dv, dh, sec)
    Pin = P
    bestP = P
    bdv = copy(dv); bdh = copy(dh); bsec = copy(sec)
    w = copy(w0)
    tabS = zeros(Int, K, A, I + 1)
    tabF = zeros(Int, K, V, H)
    slk = zeros(Int, K * A); sla = zeros(Int, K * A)
    fillv = zeros(Int, A); bfill = zeros(Int, A)
    iter = 0; lastImp = 0; nrest = 0; nbest = 0
    swapCap = 30000
    restartLen = 1500
    while time() < deadline
        iter += 1
        if iter % 100 == 0
            P = calc_state!(act, dv, dh, sec)
        end
        curpen, curmv = penall(act, zr, w, cs, cr)
        bestGain = -Inf
        mt = 0; m1 = 0; m2 = 0; m3 = 0
        nmoves = 0
        for k in 1:K
            v = dv[k]; h = dh[k]
            for a in 1:nApt[v]
                s0 = sec[k, a]
                jo = s0 > 0 ? yid[k, v, h, s0, a] : 0
                for s1 in 0:I
                    s1 == s0 && continue
                    jn = 0
                    if s1 > 0
                        jn = yid[k, v, h, s1, a]
                        (jn == 0 || !allow[jn]) && continue
                    end
                    fill!(d, 0.0)
                    dp = 0.0
                    if jo > 0
                        dp -= prof[jo]
                        for (r, c) in vrows[jo]
                            d[r] -= c
                        end
                    end
                    if jn > 0
                        dp += prof[jn]
                        for (r, c) in vrows[jn]
                            d[r] += c
                        end
                    end
                    nmoves += 1
                    np, mv = penall(act, d, w, cs, cr)
                    gain = dp - (np - curpen)
                    tb = tabS[k, a, s1 + 1] > iter
                    asp = mv <= tol && P + dp > bestP + 1e-9
                    if (!tb || asp) && gain > bestGain + 1e-12
                        bestGain = gain; mt = 1; m1 = k; m2 = a; m3 = s1
                    end
                end
            end
        end
        ns = 0
        for k in 1:K
            for a in 1:nApt[dv[k]]
                ns += 1
                slk[ns] = k; sla[ns] = a
            end
        end
        cnt = 0
        if ns >= 2
            p0 = iter % ns
            for pp in 0:(ns - 1)
                cnt > swapCap && break
                p = (pp + p0) % ns + 1
                k1 = slk[p]; a1 = sla[p]; sA = sec[k1, a1]; v1 = dv[k1]; h1 = dh[k1]
                for q in (p + 1):ns
                    k2 = slk[q]; a2 = sla[q]; sB = sec[k2, a2]
                    sA == sB && continue
                    v2 = dv[k2]; h2 = dh[k2]
                    j1n = 0
                    if sB > 0
                        j1n = yid[k1, v1, h1, sB, a1]
                        (j1n == 0 || !allow[j1n]) && continue
                    end
                    j2n = 0
                    if sA > 0
                        j2n = yid[k2, v2, h2, sA, a2]
                        (j2n == 0 || !allow[j2n]) && continue
                    end
                    j1o = sA > 0 ? yid[k1, v1, h1, sA, a1] : 0
                    j2o = sB > 0 ? yid[k2, v2, h2, sB, a2] : 0
                    cnt += 1
                    fill!(d, 0.0)
                    dp = 0.0
                    if j1o > 0
                        dp -= prof[j1o]
                        for (r, c) in vrows[j1o]
                            d[r] -= c
                        end
                    end
                    if j2o > 0
                        dp -= prof[j2o]
                        for (r, c) in vrows[j2o]
                            d[r] -= c
                        end
                    end
                    if j1n > 0
                        dp += prof[j1n]
                        for (r, c) in vrows[j1n]
                            d[r] += c
                        end
                    end
                    if j2n > 0
                        dp += prof[j2n]
                        for (r, c) in vrows[j2n]
                            d[r] += c
                        end
                    end
                    nz = abs(dp) > 1e-12
                    if !nz
                        for r in 1:nR
                            if abs(d[r]) > 1e-12
                                nz = true
                                break
                            end
                        end
                    end
                    nz || continue
                    nmoves += 1
                    np, mv = penall(act, d, w, cs, cr)
                    gain = dp - (np - curpen)
                    tb = tabS[k1, a1, sB + 1] > iter || tabS[k2, a2, sA + 1] > iter
                    asp = mv <= tol && P + dp > bestP + 1e-9
                    if (!tb || asp) && gain > bestGain + 1e-12
                        bestGain = gain; mt = 2; m1 = p; m2 = q
                    end
                end
            end
        end
        for k in 1:K
            fv0 = dv[k]; fh0 = dh[k]
            copyto!(basev, act)
            fjx0 = xid[k, fv0, fh0]
            fp0 = prof[fjx0]
            for (r, c) in vrows[fjx0]
                basev[r] -= c
            end
            for a in 1:nApt[fv0]
                s = sec[k, a]
                if s > 0
                    jy0 = yid[k, fv0, fh0, s, a]
                    fp0 += prof[jy0]
                    for (r, c) in vrows[jy0]
                        basev[r] -= c
                    end
                end
            end
            for v in 1:V, h in 1:H
                jx = xid[k, v, h]
                (jx == 0 || !allow[jx]) && continue
                tb = tabF[k, v, h] > iter
                copyto!(b2, basev)
                npf = prof[jx]
                for (r, c) in vrows[jx]
                    b2[r] += c
                end
                n = nApt[v]
                for a in 1:n
                    fillv[a] = 0
                end
                for a in sord[k, v, h]
                    bg = 0.0; bs = 0
                    for i in 1:I
                        jy = yid[k, v, h, i, a]
                        (jy == 0 || !allow[jy]) && continue
                        g = prof[jy]
                        for (r, c) in vrows[jy]
                            g -= w[r] * (vio(cs[r], cr[r], b2[r] + c) - vio(cs[r], cr[r], b2[r]))
                        end
                        if g > bg + 1e-12
                            bg = g; bs = i
                        end
                    end
                    if bs > 0
                        fillv[a] = bs
                        jyb = yid[k, v, h, bs, a]
                        npf += prof[jyb]
                        for (r, c) in vrows[jyb]
                            b2[r] += c
                        end
                    end
                end
                if v == fv0 && h == fh0
                    same = true
                    for a in 1:n
                        if fillv[a] != sec[k, a]
                            same = false
                            break
                        end
                    end
                    same && continue
                end
                nmoves += 1
                np, mv = penall(b2, zr, w, cs, cr)
                dp = npf - fp0
                gain = dp - (np - curpen)
                asp = mv <= tol && P + dp > bestP + 1e-9
                if (!tb || asp) && gain > bestGain + 1e-12
                    bestGain = gain; mt = 3; m1 = k; m2 = v; m3 = h
                    for a in 1:n
                        bfill[a] = fillv[a]
                    end
                end
            end
        end
        if nmoves == 0
            break
        end
        if mt == 0
            fill!(tabS, 0); fill!(tabF, 0)
            continue
        end
        tenS = 4 + iter % 6
        tenF = 5 + iter % 5 + div(K, 3)
        if mt == 1
            kk = m1; aa = m2; sn = m3; vv = dv[kk]; hh = dh[kk]; so = sec[kk, aa]
            if so > 0
                jj = yid[kk, vv, hh, so, aa]; P -= prof[jj]; addv!(act, jj, -1.0)
            end
            if sn > 0
                jj = yid[kk, vv, hh, sn, aa]; P += prof[jj]; addv!(act, jj, 1.0)
            end
            sec[kk, aa] = sn
            tabS[kk, aa, so + 1] = iter + tenS
        elseif mt == 2
            ka = slk[m1]; aA = sla[m1]; kb = slk[m2]; aB = sla[m2]
            sa = sec[ka, aA]; sb = sec[kb, aB]
            va = dv[ka]; ha = dh[ka]; vb = dv[kb]; hb = dh[kb]
            if sa > 0
                jj = yid[ka, va, ha, sa, aA]; P -= prof[jj]; addv!(act, jj, -1.0)
                jj = yid[kb, vb, hb, sa, aB]; P += prof[jj]; addv!(act, jj, 1.0)
            end
            if sb > 0
                jj = yid[kb, vb, hb, sb, aB]; P -= prof[jj]; addv!(act, jj, -1.0)
                jj = yid[ka, va, ha, sb, aA]; P += prof[jj]; addv!(act, jj, 1.0)
            end
            sec[ka, aA] = sb; sec[kb, aB] = sa
            tabS[ka, aA, sa + 1] = iter + tenS
            tabS[kb, aB, sb + 1] = iter + tenS
        else
            kk = m1; ov = dv[kk]; oh = dh[kk]
            jj = xid[kk, ov, oh]; P -= prof[jj]; addv!(act, jj, -1.0)
            for aa in 1:nApt[ov]
                so = sec[kk, aa]
                if so > 0
                    jj = yid[kk, ov, oh, so, aa]; P -= prof[jj]; addv!(act, jj, -1.0)
                end
                sec[kk, aa] = 0
            end
            if !(m2 == ov && m3 == oh)
                tabF[kk, ov, oh] = iter + tenF
            end
            dv[kk] = m2; dh[kk] = m3
            jj = xid[kk, m2, m3]; P += prof[jj]; addv!(act, jj, 1.0)
            for aa in 1:nApt[m2]
                sn = bfill[aa]
                sec[kk, aa] = sn
                if sn > 0
                    jj = yid[kk, m2, m3, sn, aa]; P += prof[jj]; addv!(act, jj, 1.0)
                end
            end
        end
        pen2, mv2 = penall(act, zr, w, cs, cr)
        if mv2 <= tol
            if P > bestP + 1e-9
                Pc = calc_state!(tmpact, dv, dh, sec)
                okc = true
                for r in 1:nR
                    if vio(cs[r], cr[r], tmpact[r]) > tol
                        okc = false
                        break
                    end
                end
                copyto!(act, tmpact)
                P = Pc
                if okc && Pc > bestP + 1e-9
                    bestP = Pc
                    copyto!(bdv, dv); copyto!(bdh, dh); copyto!(bsec, sec)
                    lastImp = iter
                    nbest += 1
                end
            end
            for r in 1:nR
                w[r] = max(wmin[r], w[r] * 0.9)
            end
        else
            for r in 1:nR
                if vio(cs[r], cr[r], act[r]) > tol
                    w[r] = min(wmax[r], w[r] * 1.15)
                end
            end
        end
        if iter - lastImp > restartLen
            nrest += 1
            copyto!(dv, bdv); copyto!(dh, bdh); copyto!(sec, bsec)
            P = calc_state!(act, dv, dh, sec)
            fac = (0.25, 1.0, 0.5, 2.0)[nrest % 4 + 1]
            for r in 1:nR
                w[r] = w0[r] * fac
            end
            fill!(tabS, 0); fill!(tabF, 0)
            lastImp = iter
        end
    end
    if bestP > Pin + 1e-9
        vals = build_vals(bdv, bdh, bsec)
        if exact_ok(vals)
            on = 0.0; oi = 0.0
            for j in 1:nv
                on += cobj[j] * vals[j]
                oi += cobj[j] * fsd[vnames[j]]
            end
            if sgn * (on - oi) > 1e-9
                outv = Dict{String,Float64}()
                for j in 1:nv
                    outv[vnames[j]] = vals[j]
                end
                return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("improved" => true, "iterations" => iter, "objective" => on, "restarts" => nrest, "best_updates" => nbest))
            end
        end
    end
    return retin("no improvement", iter)
end