function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    orig = lr.original
    mdl = orig.model
    vnames = String[String(s) for s in orig.variable_names]
    nv = length(vnames)
    sgn = orig.objective_sense == :Min ? -1.0 : 1.0
    nameidx = Dict{String,Int}()
    for i in 1:nv
        nameidx[vnames[i]] = i
    end
    braw = zeros(Int, nv); traw = zeros(Int, nv); draw = zeros(Int, nv)
    okparse = nv > 0
    for i in 1:nv
        parts = split(vnames[i], "_")
        if length(parts) >= 3
            a = tryparse(Int, parts[end-2]); b = tryparse(Int, parts[end-1]); c = tryparse(Int, parts[end])
            if a === nothing || b === nothing || c === nothing
                okparse = false
            else
                braw[i] = a; traw[i] = b; draw[i] = c
            end
        else
            okparse = false
        end
    end
    if !okparse
        return Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(s => 0.0 for s in vnames), "diagnostics" => Dict{String,Any}("error" => "parse"))
    end
    bmin = minimum(braw); tmin = minimum(traw); dmin = minimum(draw)
    bnum = braw .- bmin .+ 1; tnum = traw .- tmin .+ 1; dnum = draw .- dmin .+ 1
    N = maximum(bnum); T = maximum(tnum); D = maximum(dnum)
    vid = zeros(Int, N, T, D)
    for i in 1:nv
        vid[bnum[i], tnum[i], dnum[i]] = i
    end
    val = zeros(N, T, D)
    objf = objective_function(mdl)
    for (v, c) in objf.terms
        j = get(nameidx, name(v), 0)
        j == 0 && continue
        val[bnum[j], tnum[j], dnum[j]] += sgn * Float64(c)
    end
    vrows = [Tuple{Int,Float64}[] for _ in 1:nv]
    rlo = Float64[]; rhi = Float64[]
    preds = [Int[] for _ in 1:N]
    chk_idx = Vector{Vector{Int}}(); chk_c = Vector{Vector{Float64}}(); chk_lo = Float64[]; chk_hi = Float64[]
    for (F, S) in list_of_constraint_types(mdl)
        F == AffExpr || continue
        for cref in all_constraints(mdl, F, S)
            co = constraint_object(cref)
            f = co.func; st = co.set
            lo = -Inf; hi = Inf
            if hasproperty(st, :lower) && hasproperty(st, :upper)
                lo = Float64(st.lower); hi = Float64(st.upper)
            elseif hasproperty(st, :lower)
                lo = Float64(st.lower)
            elseif hasproperty(st, :upper)
                hi = Float64(st.upper)
            elseif hasproperty(st, :value)
                lo = Float64(st.value); hi = lo
            else
                continue
            end
            cst = Float64(f.constant)
            lo -= cst; hi -= cst
            idx = Int[]; cf = Float64[]
            for (v, c) in f.terms
                c == 0 && continue
                j = get(nameidx, name(v), 0)
                j == 0 && continue
                push!(idx, j); push!(cf, Float64(c))
            end
            push!(chk_idx, idx); push!(chk_c, cf); push!(chk_lo, lo); push!(chk_hi, hi)
            isempty(idx) && continue
            lo == hi && continue
            npos = count(c -> c > 0, cf)
            if lo == -Inf && npos == 1 && length(cf) >= 2 && hi <= 1e-9
                k = findfirst(c -> c > 0, cf)
                l = bnum[idx[k]]
                for q in eachindex(idx)
                    q == k && continue
                    p = bnum[idx[q]]
                    if p != l && !(p in preds[l])
                        push!(preds[l], p)
                    end
                end
                continue
            end
            t1 = tnum[idx[1]]
            if all(j -> tnum[j] == t1, idx)
                push!(rlo, lo); push!(rhi, hi); r = length(rlo)
                for q in eachindex(idx)
                    push!(vrows[idx[q]], (r, cf[q]))
                end
            end
        end
    end
    succs = [Int[] for _ in 1:N]
    for l in 1:N
        for p in preds[l]
            push!(succs[p], l)
        end
    end
    nr = length(rlo)
    act = zeros(nr); dlt = zeros(nr); mark = falses(nr); touched = Int[]
    function addd!(i::Int, s::Float64)
        for (r, c) in vrows[i]
            if !mark[r]
                mark[r] = true; push!(touched, r)
            end
            dlt[r] += s * c
        end
        return nothing
    end
    function feas()
        for r in touched
            a = act[r] + dlt[r]
            if a > rhi[r] + 1e-7 || a < rlo[r] - 1e-7
                return false
            end
        end
        return true
    end
    function clear!()
        for r in touched
            dlt[r] = 0.0; mark[r] = false
        end
        empty!(touched)
        return nothing
    end
    function apply!()
        for r in touched
            act[r] += dlt[r]
        end
        clear!()
        return nothing
    end
    per = zeros(Int, N); dst = zeros(Int, N)
    function reset_state!()
        fill!(per, 0); fill!(dst, 0); fill!(act, 0.0); clear!()
        return nothing
    end
    maxval = fill(-Inf, N)
    wt = zeros(N)
    dorder = Vector{Vector{Int}}(undef, N)
    for n in 1:N
        for d in 1:D
            i = vid[n, 1, d]
            i == 0 && continue
            maxval[n] = max(maxval[n], val[n, 1, d])
            s = 0.0
            for (r, c) in vrows[i]
                if c > 0 && rhi[r] < Inf
                    s += c
                end
            end
            wt[n] = max(wt[n], s)
        end
        if maxval[n] == -Inf
            maxval[n] = 0.0
        end
        dorder[n] = sort(collect(1:D); by = d -> (vid[n, 1, d] == 0 ? 1000000 : length(vrows[vid[n, 1, d]]), -val[n, 1, d], d))
    end
    function topo(prio::Vector{Float64}, forward::Bool)
        indeg = forward ? [length(preds[n]) for n in 1:N] : [length(succs[n]) for n in 1:N]
        avail = Int[n for n in 1:N if indeg[n] == 0]
        order = Int[]; done = falses(N)
        while !isempty(avail)
            bi = 1
            for k in 2:length(avail)
                a = avail[k]; b = avail[bi]
                if prio[a] > prio[b] || (prio[a] == prio[b] && a < b)
                    bi = k
                end
            end
            n = avail[bi]; deleteat!(avail, bi)
            push!(order, n); done[n] = true
            for s in (forward ? succs[n] : preds[n])
                indeg[s] -= 1
                if indeg[s] == 0
                    push!(avail, s)
                end
            end
        end
        if length(order) < N
            for n in 1:N
                done[n] || push!(order, n)
            end
        end
        return order
    end
    function place_forward(order::Vector{Int})
        reset_state!()
        for n in order
            lo = 1
            for p in preds[n]
                per[p] == 0 && return false
                lo = max(lo, per[p])
            end
            placed = false
            for t in lo:T, d in dorder[n]
                i = vid[n, t, d]
                i == 0 && continue
                addd!(i, 1.0)
                if feas()
                    apply!(); per[n] = t; dst[n] = d; placed = true
                    break
                end
                clear!()
            end
            placed || return false
        end
        return true
    end
    function place_backward(order::Vector{Int})
        reset_state!()
        for n in order
            hi = T
            for s in succs[n]
                per[s] == 0 && return false
                hi = min(hi, per[s])
            end
            placed = false
            for t in hi:-1:1, d in dorder[n]
                i = vid[n, t, d]
                i == 0 && continue
                addd!(i, 1.0)
                if feas()
                    apply!(); per[n] = t; dst[n] = d; placed = true
                    break
                end
                clear!()
            end
            placed || return false
        end
        return true
    end
    function place_serial()
        reset_state!()
        nplaced = 0
        for t in 1:T
            while true
                bestn = 0; bestd = 0; bw = -Inf
                for n in 1:N
                    per[n] != 0 && continue
                    el = true
                    for p in preds[n]
                        if per[p] == 0 || per[p] > t
                            el = false; break
                        end
                    end
                    el || continue
                    wt[n] > bw || continue
                    for d in dorder[n]
                        i = vid[n, t, d]
                        i == 0 && continue
                        addd!(i, 1.0); ok = feas(); clear!()
                        if ok
                            bestn = n; bestd = d; bw = wt[n]
                            break
                        end
                    end
                end
                bestn == 0 && break
                addd!(vid[bestn, t, bestd], 1.0); apply!(); per[bestn] = t; dst[bestn] = bestd; nplaced += 1
            end
        end
        return nplaced == N
    end
    function upgrade!()
        for t in 1:T
            changed = true
            while changed
                changed = false
                lst = Tuple{Float64,Int,Int}[]
                for n in 1:N
                    per[n] == t || continue
                    for d in 1:D
                        d == dst[n] && continue
                        vid[n, t, d] == 0 && continue
                        g = val[n, t, d] - val[n, t, dst[n]]
                        g > 1e-9 && push!(lst, (g, n, d))
                    end
                end
                sort!(lst, rev = true)
                for (g, n, d) in lst
                    g2 = val[n, t, d] - val[n, t, dst[n]]
                    g2 > 1e-9 || continue
                    addd!(vid[n, t, dst[n]], -1.0); addd!(vid[n, t, d], 1.0)
                    if feas()
                        apply!(); dst[n] = d; changed = true
                    else
                        clear!()
                    end
                end
            end
        end
        return nothing
    end
    function curobj()
        s = 0.0
        for n in 1:N
            s += val[n, per[n], dst[n]]
        end
        return s
    end
    function fullcheck(x::Vector{Float64})
        for k in eachindex(chk_lo)
            s = 0.0
            ix = chk_idx[k]; cc = chk_c[k]
            for q in eachindex(ix)
                s += cc[q] * x[ix[q]]
            end
            if s < chk_lo[k] - 1e-6 || s > chk_hi[k] + 1e-6
                return false
            end
        end
        return true
    end
    order0 = topo(zeros(N), true)
    depth = zeros(Int, N)
    for n in order0
        dp = 0
        for p in preds[n]
            dp = max(dp, depth[p])
        end
        depth[n] = dp + 1
    end
    BIG = 2.0 * (maximum(abs.(maxval)) + 1.0)
    prios = Vector{Vector{Float64}}()
    push!(prios, copy(maxval))
    push!(prios, [-Float64(n) for n in 1:N])
    push!(prios, [-depth[n] * BIG + maxval[n] for n in 1:N])
    push!(prios, copy(wt))
    push!(prios, [maxval[n] / max(wt[n], 1e-6) for n in 1:N])
    cands = Vector{Tuple{Float64,Vector{Int},Vector{Int},String}}()
    for (k, pr) in enumerate(prios)
        ord = topo(pr, true)
        if place_forward(ord)
            upgrade!()
            push!(cands, (curobj(), copy(per), copy(dst), string("fwd", k)))
        end
        time() - tstart > 0.25 * budget && break
    end
    if isempty(cands) || time() - tstart < 0.25 * budget
        bprios = Vector{Vector{Float64}}()
        push!(bprios, [-maxval[n] for n in 1:N])
        push!(bprios, [Float64(depth[n]) * BIG - maxval[n] for n in 1:N])
        for (k, pr) in enumerate(bprios)
            ord = topo(pr, false)
            if place_backward(ord)
                upgrade!()
                push!(cands, (curobj(), copy(per), copy(dst), string("bwd", k)))
            end
        end
    end
    if isempty(cands)
        if place_serial()
            upgrade!()
            push!(cands, (curobj(), copy(per), copy(dst), "serial"))
        end
    end
    if isempty(cands)
        reset_state!()
        for n in order0
            lo = 1
            for p in preds[n]
                lo = max(lo, per[p])
            end
            per[n] = lo
            dd = dorder[n][1]
            for d in dorder[n]
                if vid[n, lo, d] != 0
                    dd = d; break
                end
            end
            dst[n] = dd
        end
        push!(cands, (curobj(), copy(per), copy(dst), "fallback"))
    end
    sort!(cands, by = c -> -c[1])
    chosen = 1
    xs = zeros(nv)
    for k in eachindex(cands)
        x = zeros(nv)
        pk = cands[k][2]; dk = cands[k][3]
        for n in 1:N
            i = vid[n, pk[n], dk[n]]
            i > 0 && (x[i] = 1.0)
        end
        if fullcheck(x) || k == length(cands)
            if fullcheck(x)
                chosen = k; xs = x
                break
            end
            if k == length(cands)
                p1 = cands[1][2]; d1 = cands[1][3]
                xs = zeros(nv)
                for n in 1:N
                    i = vid[n, p1[n], d1[n]]
                    i > 0 && (xs[i] = 1.0)
                end
                chosen = 1
            end
        end
    end
    vars = Dict{String,Float64}()
    for i in 1:nv
        vars[vnames[i]] = xs[i]
    end
    diag = Dict{String,Any}("obj" => sgn * cands[chosen][1], "source" => cands[chosen][4], "ncands" => length(cands), "time" => time() - tstart)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    tstart = time()
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    deadline = tstart + max(0.0, 0.9 * budget - 0.4)
    orig = lr.original
    mdl = orig.model
    vnames = String[String(s) for s in orig.variable_names]
    nv = length(vnames)
    fsol = Dict{String,Float64}()
    for s in vnames
        fsol[s] = Float64(get(feasible_solution, s, 0.0))
    end
    unchanged = Dict{String,Any}("method" => "agent_generated", "variables" => fsol, "diagnostics" => Dict{String,Any}("improved" => false))
    sgn = orig.objective_sense == :Min ? -1.0 : 1.0
    nameidx = Dict{String,Int}()
    for i in 1:nv
        nameidx[vnames[i]] = i
    end
    braw = zeros(Int, nv); traw = zeros(Int, nv); draw = zeros(Int, nv)
    okparse = nv > 0
    for i in 1:nv
        parts = split(vnames[i], "_")
        if length(parts) >= 3
            a = tryparse(Int, parts[end-2]); b = tryparse(Int, parts[end-1]); c = tryparse(Int, parts[end])
            if a === nothing || b === nothing || c === nothing
                okparse = false
            else
                braw[i] = a; traw[i] = b; draw[i] = c
            end
        else
            okparse = false
        end
    end
    okparse || return unchanged
    bmin = minimum(braw); tmin = minimum(traw); dmin = minimum(draw)
    bnum = braw .- bmin .+ 1; tnum = traw .- tmin .+ 1; dnum = draw .- dmin .+ 1
    N = maximum(bnum); T = maximum(tnum); D = maximum(dnum)
    vid = zeros(Int, N, T, D)
    for i in 1:nv
        vid[bnum[i], tnum[i], dnum[i]] = i
    end
    val = zeros(N, T, D)
    objf = objective_function(mdl)
    for (v, c) in objf.terms
        j = get(nameidx, name(v), 0)
        j == 0 && continue
        val[bnum[j], tnum[j], dnum[j]] += sgn * Float64(c)
    end
    vrows = [Tuple{Int,Float64}[] for _ in 1:nv]
    rlo = Float64[]; rhi = Float64[]
    preds = [Int[] for _ in 1:N]
    chk_idx = Vector{Vector{Int}}(); chk_c = Vector{Vector{Float64}}(); chk_lo = Float64[]; chk_hi = Float64[]
    for (F, S) in list_of_constraint_types(mdl)
        F == AffExpr || continue
        for cref in all_constraints(mdl, F, S)
            co = constraint_object(cref)
            f = co.func; st = co.set
            lo = -Inf; hi = Inf
            if hasproperty(st, :lower) && hasproperty(st, :upper)
                lo = Float64(st.lower); hi = Float64(st.upper)
            elseif hasproperty(st, :lower)
                lo = Float64(st.lower)
            elseif hasproperty(st, :upper)
                hi = Float64(st.upper)
            elseif hasproperty(st, :value)
                lo = Float64(st.value); hi = lo
            else
                continue
            end
            cst = Float64(f.constant)
            lo -= cst; hi -= cst
            idx = Int[]; cf = Float64[]
            for (v, c) in f.terms
                c == 0 && continue
                j = get(nameidx, name(v), 0)
                j == 0 && continue
                push!(idx, j); push!(cf, Float64(c))
            end
            push!(chk_idx, idx); push!(chk_c, cf); push!(chk_lo, lo); push!(chk_hi, hi)
            isempty(idx) && continue
            lo == hi && continue
            npos = count(c -> c > 0, cf)
            if lo == -Inf && npos == 1 && length(cf) >= 2 && hi <= 1e-9
                k = findfirst(c -> c > 0, cf)
                l = bnum[idx[k]]
                for q in eachindex(idx)
                    q == k && continue
                    p = bnum[idx[q]]
                    if p != l && !(p in preds[l])
                        push!(preds[l], p)
                    end
                end
                continue
            end
            t1 = tnum[idx[1]]
            if all(j -> tnum[j] == t1, idx)
                push!(rlo, lo); push!(rhi, hi); r = length(rlo)
                for q in eachindex(idx)
                    push!(vrows[idx[q]], (r, cf[q]))
                end
            end
        end
    end
    succs = [Int[] for _ in 1:N]
    for l in 1:N
        for p in preds[l]
            push!(succs[p], l)
        end
    end
    nr = length(rlo)
    act = zeros(nr); dlt = zeros(nr); mark = falses(nr); touched = Int[]
    function addd!(i::Int, s::Float64)
        for (r, c) in vrows[i]
            if !mark[r]
                mark[r] = true; push!(touched, r)
            end
            dlt[r] += s * c
        end
        return nothing
    end
    function feas()
        for r in touched
            a = act[r] + dlt[r]
            if a > rhi[r] + 1e-7 || a < rlo[r] - 1e-7
                return false
            end
        end
        return true
    end
    function clear!()
        for r in touched
            dlt[r] = 0.0; mark[r] = false
        end
        empty!(touched)
        return nothing
    end
    function apply!()
        for r in touched
            act[r] += dlt[r]
        end
        clear!()
        return nothing
    end
    function fullcheck(x::Vector{Float64})
        for k in eachindex(chk_lo)
            s = 0.0
            ix = chk_idx[k]; cc = chk_c[k]
            for q in eachindex(ix)
                s += cc[q] * x[ix[q]]
            end
            if s < chk_lo[k] - 1e-6 || s > chk_hi[k] + 1e-6
                return false
            end
        end
        return true
    end
    per = zeros(Int, N); dst = zeros(Int, N)
    for i in 1:nv
        if fsol[vnames[i]] > 0.5
            n = bnum[i]
            per[n] != 0 && return unchanged
            per[n] = tnum[i]; dst[n] = dnum[i]
        end
    end
    any(p -> p == 0, per) && return unchanged
    function recompute!()
        fill!(act, 0.0)
        for n in 1:N
            for (r, c) in vrows[vid[n, per[n], dst[n]]]
                act[r] += c
            end
        end
        return nothing
    end
    recompute!()
    for r in 1:nr
        if act[r] > rhi[r] + 1e-6 || act[r] < rlo[r] - 1e-6
            return unchanged
        end
    end
    function curobj()
        s = 0.0
        for n in 1:N
            s += val[n, per[n], dst[n]]
        end
        return s
    end
    obj0 = curobj()
    win_lo = zeros(Int, N); win_hi = zeros(Int, N)
    members = [Int[] for _ in 1:T]
    inA = falses(N)
    Alist = Int[]
    bestch = Tuple{Int,Int,Int}[]
    maxchain = 80
    rng = Ref(UInt64(0x9E3779B97F4A7C15))
    function rnd(k::Int)
        rng[] = rng[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
        return Int((rng[] >> 33) % UInt64(max(k, 1))) + 1
    end
    function local_search!()
        it = 0
        while time() < deadline
            it += 1
            if it % 100 == 0
                recompute!()
            end
            for t in 1:T
                empty!(members[t])
            end
            for n in 1:N
                push!(members[per[n]], n)
                lo = 1
                for p in preds[n]
                    lo = max(lo, per[p])
                end
                hi = T
                for s in succs[n]
                    hi = min(hi, per[s])
                end
                win_lo[n] = lo; win_hi[n] = hi
            end
            bestg = 1e-6
            empty!(bestch)
            for n in 1:N
                t0 = per[n]; d0 = dst[n]; v0 = val[n, t0, d0]; i0 = vid[n, t0, d0]
                for t in win_lo[n]:win_hi[n], d in 1:D
                    (t == t0 && d == d0) && continue
                    i1 = vid[n, t, d]
                    i1 == 0 && continue
                    g = val[n, t, d] - v0
                    g > 0 || continue
                    if g > bestg
                        addd!(i0, -1.0); addd!(i1, 1.0)
                        ok = feas(); clear!()
                        if ok
                            bestg = g; empty!(bestch); push!(bestch, (n, t, d))
                            continue
                        end
                    end
                    for tt in (t == t0 ? (t,) : (t, t0))
                        for b in members[tt]
                            b == n && continue
                            tb = per[b]; db0 = dst[b]
                            for db in 1:D
                                db == db0 && continue
                                vid[b, tb, db] == 0 && continue
                                gb = val[b, tb, db] - val[b, tb, db0]
                                g + gb > bestg || continue
                                addd!(i0, -1.0); addd!(i1, 1.0)
                                addd!(vid[b, tb, db0], -1.0); addd!(vid[b, tb, db], 1.0)
                                ok = feas(); clear!()
                                if ok
                                    bestg = g + gb; empty!(bestch); push!(bestch, (n, t, d)); push!(bestch, (b, tb, db))
                                end
                            end
                        end
                    end
                end
            end
            time() > deadline && break
            for a in 1:N
                if a % 16 == 0 && time() > deadline
                    break
                end
                ta = per[a]
                for b in (a + 1):N
                    tb = per[b]
                    ta == tb && continue
                    (tb >= win_lo[a] && tb <= win_hi[a] && ta >= win_lo[b] && ta <= win_hi[b]) || continue
                    (b in preds[a] || a in preds[b]) && continue
                    for da in 1:D, db in 1:D
                        (vid[a, tb, da] == 0 || vid[b, ta, db] == 0) && continue
                        g = val[a, tb, da] - val[a, ta, dst[a]] + val[b, ta, db] - val[b, tb, dst[b]]
                        g > bestg || continue
                        addd!(vid[a, ta, dst[a]], -1.0); addd!(vid[a, tb, da], 1.0)
                        addd!(vid[b, tb, dst[b]], -1.0); addd!(vid[b, ta, db], 1.0)
                        ok = feas(); clear!()
                        if ok
                            bestg = g; empty!(bestch); push!(bestch, (a, tb, da)); push!(bestch, (b, ta, db))
                        end
                    end
                end
            end
            for dir in 1:2
                for n in 1:N
                    if n % 16 == 0 && time() > deadline
                        break
                    end
                    t0 = per[n]
                    trange = dir == 1 ? ((win_lo[n] - 1):-1:1) : ((win_hi[n] + 1):T)
                    for tp in trange
                        empty!(Alist); push!(Alist, n); inA[n] = true
                        k = 1
                        while k <= length(Alist) && length(Alist) <= maxchain
                            x = Alist[k]; k += 1
                            if dir == 1
                                for p in preds[x]
                                    if !inA[p] && per[p] > tp
                                        inA[p] = true; push!(Alist, p)
                                    end
                                end
                            else
                                for s in succs[x]
                                    if !inA[s] && per[s] < tp
                                        inA[s] = true; push!(Alist, s)
                                    end
                                end
                            end
                        end
                        for x in Alist
                            inA[x] = false
                        end
                        length(Alist) > maxchain && break
                        gbase = 0.0; okv = true
                        for x in Alist
                            x == n && continue
                            if vid[x, tp, dst[x]] == 0
                                okv = false; break
                            end
                            gbase += val[x, tp, dst[x]] - val[x, per[x], dst[x]]
                        end
                        okv || continue
                        for d in 1:D
                            vid[n, tp, d] == 0 && continue
                            g = gbase + val[n, tp, d] - val[n, t0, dst[n]]
                            g > bestg || continue
                            for x in Alist
                                dx = x == n ? d : dst[x]
                                addd!(vid[x, per[x], dst[x]], -1.0); addd!(vid[x, tp, dx], 1.0)
                            end
                            ok = feas(); clear!()
                            if ok
                                bestg = g; empty!(bestch)
                                for x in Alist
                                    push!(bestch, (x, tp, x == n ? d : dst[x]))
                                end
                            end
                        end
                    end
                end
            end
            if isempty(bestch) && time() < deadline
                for a in 1:N
                    if a % 8 == 0 && time() > deadline
                        break
                    end
                    ta = per[a]; da0 = dst[a]; ia0 = vid[a, ta, da0]
                    for t2 in win_lo[a]:win_hi[a]
                        t2 == ta && continue
                        mem = members[t2]; mm = length(mem)
                        for ib in 1:(mm - 1)
                            b = mem[ib]; db = dst[b]
                            (ta >= win_lo[b] && ta <= win_hi[b]) || continue
                            (b in preds[a] || a in preds[b]) && continue
                            ibn = vid[b, ta, db]
                            ibn == 0 && continue
                            gb = val[b, ta, db] - val[b, t2, db]
                            for ic in (ib + 1):mm
                                c = mem[ic]; dc = dst[c]
                                (ta >= win_lo[c] && ta <= win_hi[c]) || continue
                                (c in preds[a] || a in preds[c] || c in preds[b] || b in preds[c]) && continue
                                icn = vid[c, ta, dc]
                                icn == 0 && continue
                                gbc = gb + val[c, ta, dc] - val[c, t2, dc]
                                for da in 1:D
                                    ia1 = vid[a, t2, da]
                                    ia1 == 0 && continue
                                    g = gbc + val[a, t2, da] - val[a, ta, da0]
                                    g > bestg || continue
                                    addd!(ia0, -1.0); addd!(ia1, 1.0)
                                    addd!(vid[b, t2, db], -1.0); addd!(ibn, 1.0)
                                    addd!(vid[c, t2, dc], -1.0); addd!(icn, 1.0)
                                    ok = feas(); clear!()
                                    if ok
                                        bestg = g; empty!(bestch)
                                        push!(bestch, (a, t2, da)); push!(bestch, (b, ta, db)); push!(bestch, (c, ta, dc))
                                    end
                                end
                            end
                        end
                    end
                end
            end
            isempty(bestch) && break
            for (n, t, d) in bestch
                addd!(vid[n, per[n], dst[n]], -1.0); addd!(vid[n, t, d], 1.0)
            end
            apply!()
            for (n, t, d) in bestch
                per[n] = t; dst[n] = d
            end
        end
        return nothing
    end
    lastS = [Int[] for _ in 1:T]
    nlimit = 30000
    function destopt!(t::Int)
        D <= 1 && return false
        S = Int[]
        for n in 1:N
            per[n] == t && push!(S, n)
        end
        ms = length(S)
        ms == 0 && return false
        S == lastS[t] && return false
        lastS[t] = copy(S)
        rmap = Dict{Int,Int}(); rl = Int[]
        for n in S, d in 1:D
            i = vid[n, t, d]
            i == 0 && continue
            for (r, c) in vrows[i]
                if !haskey(rmap, r)
                    push!(rl, r); rmap[r] = length(rl)
                end
            end
        end
        nR = length(rl)
        al = Float64[act[r] for r in rl]
        lol = Float64[rlo[r] for r in rl]; hil = Float64[rhi[r] for r in rl]
        for n in S
            for (r, c) in vrows[vid[n, t, dst[n]]]
                al[rmap[r]] -= c
            end
        end
        coef = zeros(ms, D, max(nR, 1))
        opts = Vector{Vector{Int}}(undef, ms)
        spread = zeros(ms)
        for j in 1:ms
            n = S[j]
            od = Int[]
            for d in 1:D
                i = vid[n, t, d]
                i == 0 && continue
                push!(od, d)
                for (r, c) in vrows[i]
                    coef[j, d, rmap[r]] += c
                end
            end
            sort!(od, by = dd -> (-val[n, t, dd], dd))
            opts[j] = od
            spread[j] = isempty(od) ? 0.0 : val[n, t, od[1]] - val[n, t, od[end]]
        end
        ord = sort(collect(1:ms), by = j -> (-spread[j], j))
        remmin = zeros(ms + 1, max(nR, 1)); remmax = zeros(ms + 1, max(nR, 1)); vb = zeros(ms + 1)
        for k in ms:-1:1
            j = ord[k]; n = S[j]
            mv = -Inf
            for d in opts[j]
                mv = max(mv, val[n, t, d])
            end
            vb[k] = vb[k + 1] + (mv == -Inf ? 0.0 : mv)
            for r in 1:nR
                mn = Inf; mx = -Inf
                for d in opts[j]
                    mn = min(mn, coef[j, d, r]); mx = max(mx, coef[j, d, r])
                end
                if mn == Inf
                    mn = 0.0; mx = 0.0
                end
                remmin[k, r] = remmin[k + 1, r] + mn
                remmax[k, r] = remmax[k + 1, r] + mx
            end
        end
        inc = 0.0
        bestas = zeros(Int, ms); cur = zeros(Int, ms)
        for k in 1:ms
            n = S[ord[k]]
            inc += val[n, t, dst[n]]
            bestas[k] = dst[n]
        end
        bestv = Ref(inc); nodes = Ref(0)
        function dfs(k::Int, v::Float64)
            nodes[] += 1
            if k > ms
                if v > bestv[] + 1e-9
                    bestv[] = v; copyto!(bestas, cur)
                end
                return nothing
            end
            nodes[] > nlimit && return nothing
            v + vb[k] <= bestv[] + 1e-9 && return nothing
            j = ord[k]; n = S[j]
            for d in opts[j]
                for r in 1:nR
                    al[r] += coef[j, d, r]
                end
                ok = true
                for r in 1:nR
                    if al[r] + remmin[k + 1, r] > hil[r] + 1e-7 || al[r] + remmax[k + 1, r] < lol[r] - 1e-7
                        ok = false; break
                    end
                end
                if ok
                    cur[k] = d
                    dfs(k + 1, v + val[n, t, d])
                end
                for r in 1:nR
                    al[r] -= coef[j, d, r]
                end
            end
            return nothing
        end
        dfs(1, 0.0)
        bestv[] > inc + 1e-9 || return false
        nch = 0
        for k in 1:ms
            n = S[ord[k]]; d = bestas[k]
            d == dst[n] && continue
            addd!(vid[n, t, dst[n]], -1.0); addd!(vid[n, t, d], 1.0)
            nch += 1
        end
        nch == 0 && return false
        if feas()
            apply!()
            for k in 1:ms
                dst[S[ord[k]]] = bestas[k]
            end
            return true
        end
        clear!()
        return false
    end
    function destopt_all!()
        ch = false
        for t in 1:T
            time() > deadline && break
            if destopt!(t)
                ch = true
            end
        end
        return ch
    end
    function polish!()
        local_search!()
        for rep in 1:3
            time() > deadline && break
            destopt_all!() || break
            local_search!()
        end
        return nothing
    end
    function perturb!(kk::Int)
        done = 0; att = 0
        while done < kk && att < 60 * kk
            att += 1
            n = rnd(N)
            if D > 1 && rnd(3) == 1
                d = rnd(D)
                d == dst[n] && continue
                i1 = vid[n, per[n], d]
                i1 == 0 && continue
                addd!(vid[n, per[n], dst[n]], -1.0); addd!(i1, 1.0)
                if feas()
                    apply!(); dst[n] = d; done += 1
                else
                    clear!()
                end
                continue
            end
            tp = rnd(T)
            tp == per[n] && continue
            earlier = tp < per[n]
            empty!(Alist); push!(Alist, n); inA[n] = true
            k2 = 1
            while k2 <= length(Alist) && length(Alist) <= maxchain
                x = Alist[k2]; k2 += 1
                if earlier
                    for p in preds[x]
                        if !inA[p] && per[p] > tp
                            inA[p] = true; push!(Alist, p)
                        end
                    end
                else
                    for s in succs[x]
                        if !inA[s] && per[s] < tp
                            inA[s] = true; push!(Alist, s)
                        end
                    end
                end
            end
            for x in Alist
                inA[x] = false
            end
            length(Alist) > maxchain && continue
            dn = rnd(D)
            okv = true
            for x in Alist
                dx = x == n ? dn : dst[x]
                if vid[x, tp, dx] == 0
                    okv = false; break
                end
            end
            okv || continue
            for x in Alist
                dx = x == n ? dn : dst[x]
                addd!(vid[x, per[x], dst[x]], -1.0); addd!(vid[x, tp, dx], 1.0)
            end
            if feas()
                apply!()
                for x in Alist
                    if x == n
                        dst[x] = dn
                    end
                    per[x] = tp
                end
                done += 1
            else
                clear!()
            end
        end
        return nothing
    end
    polish!()
    recompute!()
    bper = copy(per); bdst = copy(dst); bobj = curobj()
    cper = copy(per); cdst = copy(dst); cobj = bobj
    nils = 0; noimp = 0; nbest = 0
    while time() < deadline
        nils += 1
        perturb!(1 + rnd(4))
        polish!()
        recompute!()
        o = curobj()
        if o > bobj + 1e-9
            copyto!(bper, per); copyto!(bdst, dst); bobj = o; noimp = 0; nbest += 1
        else
            noimp += 1
        end
        frac = clamp((time() - tstart) / max(deadline - tstart, 1e-6), 0.0, 1.0)
        thr = 0.004 * abs(bobj) * (1.0 - frac)
        if noimp > 0 && noimp % 150 == 0
            copyto!(per, bper); copyto!(dst, bdst); recompute!()
            copyto!(cper, per); copyto!(cdst, dst); cobj = bobj
        elseif o >= cobj - thr
            copyto!(cper, per); copyto!(cdst, dst); cobj = o
        else
            copyto!(per, cper); copyto!(dst, cdst); recompute!()
        end
    end
    if bobj > obj0 + 1e-9
        x = zeros(nv)
        for n in 1:N
            x[vid[n, bper[n], bdst[n]]] = 1.0
        end
        if fullcheck(x)
            vars = Dict{String,Float64}()
            for i in 1:nv
                vars[vnames[i]] = x[i]
            end
            diag = Dict{String,Any}("improved" => true, "obj_before" => sgn * obj0, "obj_after" => sgn * bobj, "ils_iters" => nils, "best_updates" => nbest)
            return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
        end
    end
    return unchanged
end