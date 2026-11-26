function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 t_begin = time()
 budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
 vnames = lr.original.variable_names
 nvar = length(vnames)
 result_vars = Dict{String,Float64}(vnames[i] => 0.0 for i in 1:nvar)
 diag = Dict{String,Any}()
 try
  model = lr.original.model
  sense_max = lr.original.objective_sense != :Min
  vidx = Dict{String,Int}()
  for i in 1:nvar
   vidx[vnames[i]] = i
  end
  vref_idx = Dict{VariableRef,Int}()
  for v in all_variables(model)
   local ii = get(vidx, name(v), 0)
   if ii > 0
    vref_idx[v] = ii
   end
  end
  rawb = zeros(Int, nvar)
  rawt = zeros(Int, nvar)
  okv = falses(nvar)
  for i in 1:nvar
   local parts = split(vnames[i], '_')
   if length(parts) >= 3
    local bb = tryparse(Int, parts[end-1])
    local tt = tryparse(Int, parts[end])
    if bb !== nothing && tt !== nothing
     rawb[i] = bb
     rawt[i] = tt
     okv[i] = true
    end
   end
  end
  bvals = sort(unique([rawb[i] for i in 1:nvar if okv[i]]))
  tvals = sort(unique([rawt[i] for i in 1:nvar if okv[i]]))
  N = length(bvals)
  T = length(tvals)
  if N == 0 || T == 0
   error("no structure")
  end
  bpos = Dict{Int,Int}()
  for k in 1:N
   bpos[bvals[k]] = k
  end
  tpos = Dict{Int,Int}()
  for k in 1:T
   tpos[tvals[k]] = k
  end
  vb = zeros(Int, nvar)
  vt = zeros(Int, nvar)
  xv = zeros(Int, N, T)
  for i in 1:nvar
   if okv[i]
    vb[i] = bpos[rawb[i]]
    vt[i] = tpos[rawt[i]]
    xv[vb[i], vt[i]] = i
   end
  end
  NV = zeros(N, T)
  objf = objective_function(model)
  for (v, c) in objf.terms
   local ii = get(vref_idx, v, 0)
   if ii > 0 && okv[ii]
    NV[vb[ii], vt[ii]] += sense_max ? Float64(c) : -Float64(c)
   end
  end
  allv = Vector{Vector{Int}}()
  allc = Vector{Vector{Float64}}()
  alllo = Float64[]
  allhi = Float64[]
  for (FF, SS) in list_of_constraint_types(model)
   FF <: GenericAffExpr || continue
   for cref in all_constraints(model, FF, SS)
    local co = constraint_object(cref)
    local f = co.func
    local s = co.set
    local vs = Int[]
    local cs = Float64[]
    for (v, c) in f.terms
     local ii = get(vref_idx, v, 0)
     if ii == 0
      error("unknown variable")
     end
     push!(vs, ii)
     push!(cs, Float64(c))
    end
    local cst = Float64(f.constant)
    local lo = -Inf
    local hi = Inf
    if s isa MOI.LessThan
     hi = Float64(s.upper) - cst
    elseif s isa MOI.GreaterThan
     lo = Float64(s.lower) - cst
    elseif s isa MOI.EqualTo
     lo = Float64(s.value) - cst
     hi = lo
    elseif s isa MOI.Interval
     lo = Float64(s.lower) - cst
     hi = Float64(s.upper) - cst
    else
     continue
    end
    push!(allv, vs)
    push!(allc, cs)
    push!(alllo, lo)
    push!(allhi, hi)
   end
  end
  predsets = [Int[] for _ in 1:N]
  predseen = [Set{Int}() for _ in 1:N]
  blocked = falses(N)
  for b in 1:N
   for t in 1:T
    if xv[b, t] == 0
     blocked[b] = true
    end
   end
  end
  pr_coef = Vector{Vector{Float64}}()
  pr_rhs = Float64[]
  pr_t = Int[]
  unhandled = 0
  for r in eachindex(allv)
   local vs = allv[r]
   local cs = allc[r]
   local lo = alllo[r]
   local hi = allhi[r]
   isempty(vs) && continue
   local allok = true
   for ii in vs
    if !okv[ii]
     allok = false
    end
   end
   if !allok
    unhandled += 1
    continue
   end
   local npos = 0
   local ipos = 0
   local allneg1 = true
   for k in eachindex(vs)
    if cs[k] > 1e-12
     npos += 1
     ipos = k
    elseif abs(cs[k] + 1.0) > 1e-9
     allneg1 = false
    end
   end
   if npos == 1 && allneg1 && length(vs) >= 2 && lo == -Inf && abs(hi) < 1e-9
    local l = vb[vs[ipos]]
    local distinct = Set{Int}()
    for k in eachindex(vs)
     k == ipos && continue
     local p = vb[vs[k]]
     if p != l
      push!(distinct, p)
      if !(p in predseen[l])
       push!(predseen[l], p)
       push!(predsets[l], p)
      end
     end
    end
    if cs[ipos] > length(distinct) + 1e-9
     blocked[l] = true
    end
    continue
   end
   local b0 = vb[vs[1]]
   local sameb = true
   local allone = true
   for k in eachindex(vs)
    if vb[vs[k]] != b0
     sameb = false
    end
    if abs(cs[k] - 1.0) > 1e-12
     allone = false
    end
   end
   if sameb && allone && hi >= 1.0 - 1e-9 && lo <= 1e-9
    continue
   end
   local t0r = vt[vs[1]]
   local samet = true
   for ii in vs
    if vt[ii] != t0r
     samet = false
    end
   end
   if samet
    if hi < Inf
     local cf = zeros(N)
     for k in eachindex(vs)
      cf[vb[vs[k]]] += cs[k]
     end
     push!(pr_coef, cf)
     push!(pr_rhs, hi)
     push!(pr_t, t0r)
    end
    if lo > -Inf
     local cf2 = zeros(N)
     for k in eachindex(vs)
      cf2[vb[vs[k]]] -= cs[k]
     end
     push!(pr_coef, cf2)
     push!(pr_rhs, -lo)
     push!(pr_t, t0r)
    end
    continue
   end
   unhandled += 1
  end
  nr = length(pr_rhs)
  rows_of = [Int[] for _ in 1:T]
  for r in 1:nr
   push!(rows_of[pr_t[r]], r)
  end
  pr_scale = zeros(nr)
  tolr = zeros(nr)
  for r in 1:nr
   local sc = abs(pr_rhs[r])
   for v in pr_coef[r]
    sc = max(sc, abs(v))
   end
   pr_scale[r] = max(sc, 1e-9)
   tolr[r] = 1e-10 * max(1.0, sc)
  end
  succs = [Int[] for _ in 1:N]
  for b in 1:N
   for p in predsets[b]
    push!(succs[p], b)
   end
  end
  indeg = [length(predsets[b]) for b in 1:N]
  depth = zeros(Int, N)
  order = Int[]
  queue = [b for b in 1:N if indeg[b] == 0]
  qh = 1
  while qh <= length(queue)
   local b = queue[qh]
   qh += 1
   push!(order, b)
   for s in succs[b]
    depth[s] = max(depth[s], depth[b] + 1)
    indeg[s] -= 1
    if indeg[s] == 0
     push!(queue, s)
    end
   end
  end
  inorder = falses(N)
  for b in order
   inorder[b] = true
  end
  for b in 1:N
   if !inorder[b]
    blocked[b] = true
   end
  end
  D = maximum(depth)
  bestv = [maximum(NV[b, t] for t in 1:T) for b in 1:N]
  vmin = minimum(bestv)
  vmax = maximum(bestv)
  vn = [(bestv[b] - vmin) / (vmax - vmin + 1e-9) for b in 1:N]
  function fits_add(b::Int, t::Int, load::Vector{Float64})
   xv[b, t] == 0 && return false
   for r in rows_of[t]
    if load[r] + pr_coef[r][b] > pr_rhs[r] + tolr[r]
     return false
    end
   end
   return true
  end
  function fits_remove(b::Int, t::Int, load::Vector{Float64})
   for r in rows_of[t]
    if load[r] - pr_coef[r][b] > pr_rhs[r] + tolr[r]
     return false
    end
   end
   return true
  end
  function objval(per::Vector{Int})
   local s = 0.0
   for b in 1:N
    if per[b] > 0
     s += NV[b, per[b]]
    end
   end
   return s
  end
  function per_to_x(per::Vector{Int})
   local xval = zeros(nvar)
   for b in 1:N
    if per[b] > 0
     xval[xv[b, per[b]]] = 1.0
    end
   end
   return xval
  end
  function check_all(xval::Vector{Float64})
   for r in eachindex(allv)
    local s = 0.0
    local vs = allv[r]
    local cs = allc[r]
    for k in eachindex(vs)
     s += cs[k] * xval[vs[k]]
    end
    if s > allhi[r] + 1e-6 || s < alllo[r] - 1e-6
     return false
    end
   end
   return true
  end
  function greedy_fill(tgt::Vector{Int}, key::Vector{Float64})
   local per = zeros(Int, N)
   local load = zeros(nr)
   local left = zeros(Int, N)
   for b in 1:N
    left[b] = length(predsets[b])
   end
   for t in 1:T
    local cand = Int[]
    for b in 1:N
     if per[b] == 0 && !blocked[b] && tgt[b] >= 1 && tgt[b] <= t && left[b] == 0
      push!(cand, b)
     end
    end
    sort!(cand, by = bb -> key[bb])
    while !isempty(cand)
     local added = false
     local newc = Int[]
     for b in cand
      per[b] != 0 && continue
      if fits_add(b, t, load)
       for r in rows_of[t]
        load[r] += pr_coef[r][b]
       end
       per[b] = t
       added = true
       for s in succs[b]
        left[s] -= 1
        if left[s] == 0 && per[s] == 0 && !blocked[s] && tgt[s] >= 1 && tgt[s] <= t
         push!(newc, s)
        end
       end
      end
     end
     added || break
     local nc = Int[]
     for b in cand
      if per[b] == 0
       push!(nc, b)
      end
     end
     append!(nc, newc)
     sort!(nc, by = bb -> key[bb])
     cand = nc
    end
   end
   return (per, load)
  end
  function prune!(per::Vector{Int}, load::Vector{Float64})
   local ns = zeros(Int, N)
   for b in 1:N
    if per[b] > 0
     for p in predsets[b]
      ns[p] += 1
     end
    end
   end
   local stack = Int[]
   for b in N:-1:1
    if per[b] > 0 && ns[b] == 0 && NV[b, per[b]] < 0
     push!(stack, b)
    end
   end
   while !isempty(stack)
    local b = pop!(stack)
    local p = per[b]
    (p == 0 || ns[b] > 0 || NV[b, p] >= 0) && continue
    fits_remove(b, p, load) || continue
    for r in rows_of[p]
     load[r] -= pr_coef[r][b]
    end
    per[b] = 0
    for q in predsets[b]
     ns[q] -= 1
     if ns[q] == 0 && per[q] > 0 && NV[q, per[q]] < 0
      push!(stack, q)
     end
    end
   end
   return nothing
  end
  function ls_improve!(per::Vector{Int}, load::Vector{Float64}, dl::Float64, maxsw::Int)
   local sw = 0
   local gain = 0.0
   while sw < maxsw && time() < dl
    sw += 1
    local improved = false
    for b in order
     local p = per[b]
     if p > 0
      local emin = 1
      for q in predsets[b]
       emin = max(emin, per[q])
      end
      local smax = T
      local hass = false
      for s in succs[b]
       if per[s] > 0
        hass = true
        smax = min(smax, per[s])
       end
      end
      fits_remove(b, p, load) || continue
      local bg = 1e-9
      local bt = -1
      if !hass && -NV[b, p] > bg
       bg = -NV[b, p]
       bt = 0
      end
      for t in emin:smax
       t == p && continue
       local g = NV[b, t] - NV[b, p]
       if g > bg && fits_add(b, t, load)
        bg = g
        bt = t
       end
      end
      if bt >= 0
       for r in rows_of[p]
        load[r] -= pr_coef[r][b]
       end
       per[b] = bt
       if bt > 0
        for r in rows_of[bt]
         load[r] += pr_coef[r][b]
        end
       end
       improved = true
       gain += bg
      end
     elseif !blocked[b]
      local emin2 = 1
      local okp = true
      for q in predsets[b]
       if per[q] == 0
        okp = false
        break
       end
       emin2 = max(emin2, per[q])
      end
      okp || continue
      local bg2 = 1e-9
      local bt2 = 0
      for t in emin2:T
       local g = NV[b, t]
       if g > bg2 && fits_add(b, t, load)
        bg2 = g
        bt2 = t
       end
      end
      if bt2 > 0
       per[b] = bt2
       for r in rows_of[bt2]
        load[r] += pr_coef[r][b]
       end
       improved = true
       gain += bg2
      end
     end
    end
    improved || break
   end
   return gain
  end
  function make_closure_solver(nn::Int, au::Vector{Int}, av::Vector{Int})
   local srcn = nn + 1
   local snkn = nn + 2
   local nnodes = nn + 2
   local na = length(au)
   local m = na + 2 * nn
   local eto = zeros(Int, 2 * m)
   local efrom = zeros(Int, 2 * m)
   for k in 1:na
    eto[2k-1] = av[k]
    efrom[2k-1] = au[k]
    eto[2k] = au[k]
    efrom[2k] = av[k]
   end
   for i in 1:nn
    local k1 = na + i
    eto[2k1-1] = i
    efrom[2k1-1] = srcn
    eto[2k1] = srcn
    efrom[2k1] = i
    local k2 = na + nn + i
    eto[2k2-1] = snkn
    efrom[2k2-1] = i
    eto[2k2] = i
    efrom[2k2] = snkn
   end
   local adjstart = zeros(Int, nnodes + 1)
   for e in 1:(2*m)
    adjstart[efrom[e] + 1] += 1
   end
   adjstart[1] = 1
   for u in 1:nnodes
    adjstart[u + 1] += adjstart[u]
   end
   local fillp = adjstart[1:nnodes]
   local adj = zeros(Int, 2 * m)
   for e in 1:(2*m)
    local uu = efrom[e]
    adj[fillp[uu]] = e
    fillp[uu] += 1
   end
   local cap = zeros(2 * m)
   local level = zeros(Int, nnodes)
   local qq = zeros(Int, nnodes)
   local itp = zeros(Int, nnodes)
   local pathE = zeros(Int, nnodes + 1)
   function solve(w::Vector{Float64})
    local totw = 0.0
    for i in 1:nn
     totw += abs(w[i])
    end
    local INFC = 2.0 * totw + 1.0
    local epsv = 1e-12 * max(1.0, totw)
    for k in 1:na
     cap[2k-1] = INFC
     cap[2k] = 0.0
    end
    for i in 1:nn
     local k1 = na + i
     cap[2k1-1] = max(w[i], 0.0)
     cap[2k1] = 0.0
     local k2 = na + nn + i
     cap[2k2-1] = max(-w[i], 0.0)
     cap[2k2] = 0.0
    end
    while true
     fill!(level, -1)
     level[srcn] = 0
     local qh2 = 1
     local qt2 = 1
     qq[1] = srcn
     while qh2 <= qt2
      local u1 = qq[qh2]
      qh2 += 1
      for j in adjstart[u1]:(adjstart[u1+1]-1)
       local e1 = adj[j]
       local v1 = eto[e1]
       if level[v1] < 0 && cap[e1] > epsv
        level[v1] = level[u1] + 1
        qt2 += 1
        qq[qt2] = v1
       end
      end
     end
     level[snkn] < 0 && break
     for u in 1:nnodes
      itp[u] = adjstart[u]
     end
     local dep = 0
     local uc = srcn
     while true
      if uc == snkn
       local fl = Inf
       for d in 1:dep
        fl = min(fl, cap[pathE[d]])
       end
       for d in 1:dep
        local e2 = pathE[d]
        cap[e2] -= fl
        local re = isodd(e2) ? e2 + 1 : e2 - 1
        cap[re] += fl
       end
       dep = 0
       uc = srcn
       continue
      end
      local adv = false
      while itp[uc] < adjstart[uc+1]
       local e3 = adj[itp[uc]]
       local v3 = eto[e3]
       if cap[e3] > epsv && level[v3] == level[uc] + 1
        dep += 1
        pathE[dep] = e3
        uc = v3
        adv = true
        break
       end
       itp[uc] += 1
      end
      if !adv
       if uc == srcn
        break
       end
       level[uc] = -1
       local e4 = pathE[dep]
       dep -= 1
       uc = efrom[e4]
       itp[uc] += 1
      end
     end
    end
    fill!(level, -1)
    level[srcn] = 0
    local qh3 = 1
    local qt3 = 1
    qq[1] = srcn
    while qh3 <= qt3
     local u5 = qq[qh3]
     qh3 += 1
     for j in adjstart[u5]:(adjstart[u5+1]-1)
      local e5 = adj[j]
      local v5 = eto[e5]
      if level[v5] < 0 && cap[e5] > epsv
       level[v5] = 0
       qt3 += 1
       qq[qt3] = v5
      end
     end
    end
    local inC = falses(nn)
    for i in 1:nn
     inC[i] = level[i] >= 0
    end
    return inC
   end
   return solve
  end
  deadline = t_begin + 0.3 * budget
  tau = zeros(N)
  for r in 1:nr
   if pr_rhs[r] > 0 && all(cc -> cc >= 0, pr_coef[r])
    for b in 1:N
     tau[b] = max(tau[b], pr_coef[r][b] / pr_rhs[r])
    end
   end
  end
  au = Int[]
  av = Int[]
  for b in 1:N
   for p in predsets[b]
    push!(au, b)
    push!(av, p)
   end
  end
  solve1 = make_closure_solver(N, au, av)
  sumpos = 1.0
  for b in 1:N
   sumpos += max(bestv[b], 0.0)
  end
  mu_max = 0.0
  for b in 1:N
   if !blocked[b] && bestv[b] > 0 && tau[b] > 0
    mu_max = max(mu_max, bestv[b] / tau[b])
   end
  end
  K = max(3 * T, 24)
  pb = zeros(Int, N)
  inprev = falses(N)
  w1 = zeros(N)
  npits = 0
  for k in 1:K
   local mu = mu_max * (1.0 - k / K)^2
   for b in 1:N
    w1[b] = blocked[b] ? -sumpos : bestv[b] - mu * tau[b]
   end
   local inC1 = solve1(w1)
   local grew = false
   for b in 1:N
    if (inC1[b] || inprev[b]) && pb[b] == 0
     pb[b] = k
     grew = true
    end
    inprev[b] = inprev[b] || inC1[b]
   end
   if grew
    npits += 1
   end
   if time() > deadline
    break
   end
  end
  best_per = zeros(Int, N)
  best_obj = 0.0
  tgt1 = [pb[b] > 0 ? 1 : 0 for b in 1:N]
  keyA = Float64[pb[b] * (D + 2) + depth[b] + 0.49 * (1.0 - vn[b]) for b in 1:N]
  keyB = Float64[depth[b] + 0.49 * (1.0 - vn[b]) for b in 1:N]
  for kv in (keyA, keyB)
   local res = greedy_fill(tgt1, kv)
   local per = res[1]
   local load = res[2]
   prune!(per, load)
   ls_improve!(per, load, deadline, 30)
   local val = objval(per)
   if val > best_obj + 1e-9
    best_obj = val
    best_per = per
   end
   if time() > deadline
    break
   end
  end
  xval = per_to_x(best_per)
  if check_all(xval)
   result_vars = Dict{String,Float64}(vnames[i] => xval[i] for i in 1:nvar)
   diag["objective_internal"] = best_obj
  else
   diag["check_failed"] = true
  end
  diag["pits"] = npits
  diag["unhandled_rows"] = unhandled
 catch err
  diag["error"] = first(sprint(showerror, err), 300)
 end
 return Dict{String,Any}("method" => "agent_generated", "variables" => result_vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 t_begin = time()
 budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
 vnames = lr.original.variable_names
 nvar = length(vnames)
 result_vars = Dict{String,Float64}(vnames[i] => Float64(get(feasible_solution, vnames[i], 0.0)) for i in 1:nvar)
 diag = Dict{String,Any}()
 try
  model = lr.original.model
  sense_max = lr.original.objective_sense != :Min
  vidx = Dict{String,Int}()
  for i in 1:nvar
   vidx[vnames[i]] = i
  end
  vref_idx = Dict{VariableRef,Int}()
  for v in all_variables(model)
   local ii = get(vidx, name(v), 0)
   if ii > 0
    vref_idx[v] = ii
   end
  end
  rawb = zeros(Int, nvar)
  rawt = zeros(Int, nvar)
  okv = falses(nvar)
  for i in 1:nvar
   local parts = split(vnames[i], '_')
   if length(parts) >= 3
    local bb = tryparse(Int, parts[end-1])
    local tt = tryparse(Int, parts[end])
    if bb !== nothing && tt !== nothing
     rawb[i] = bb
     rawt[i] = tt
     okv[i] = true
    end
   end
  end
  bvals = sort(unique([rawb[i] for i in 1:nvar if okv[i]]))
  tvals = sort(unique([rawt[i] for i in 1:nvar if okv[i]]))
  N = length(bvals)
  T = length(tvals)
  if N == 0 || T == 0
   error("no structure")
  end
  bpos = Dict{Int,Int}()
  for k in 1:N
   bpos[bvals[k]] = k
  end
  tpos = Dict{Int,Int}()
  for k in 1:T
   tpos[tvals[k]] = k
  end
  vb = zeros(Int, nvar)
  vt = zeros(Int, nvar)
  xv = zeros(Int, N, T)
  for i in 1:nvar
   if okv[i]
    vb[i] = bpos[rawb[i]]
    vt[i] = tpos[rawt[i]]
    xv[vb[i], vt[i]] = i
   end
  end
  NV = zeros(N, T)
  objf = objective_function(model)
  for (v, c) in objf.terms
   local ii = get(vref_idx, v, 0)
   if ii > 0 && okv[ii]
    NV[vb[ii], vt[ii]] += sense_max ? Float64(c) : -Float64(c)
   end
  end
  allv = Vector{Vector{Int}}()
  allc = Vector{Vector{Float64}}()
  alllo = Float64[]
  allhi = Float64[]
  for (FF, SS) in list_of_constraint_types(model)
   FF <: GenericAffExpr || continue
   for cref in all_constraints(model, FF, SS)
    local co = constraint_object(cref)
    local f = co.func
    local s = co.set
    local vs = Int[]
    local cs = Float64[]
    for (v, c) in f.terms
     local ii = get(vref_idx, v, 0)
     if ii == 0
      error("unknown variable")
     end
     push!(vs, ii)
     push!(cs, Float64(c))
    end
    local cst = Float64(f.constant)
    local lo = -Inf
    local hi = Inf
    if s isa MOI.LessThan
     hi = Float64(s.upper) - cst
    elseif s isa MOI.GreaterThan
     lo = Float64(s.lower) - cst
    elseif s isa MOI.EqualTo
     lo = Float64(s.value) - cst
     hi = lo
    elseif s isa MOI.Interval
     lo = Float64(s.lower) - cst
     hi = Float64(s.upper) - cst
    else
     continue
    end
    push!(allv, vs)
    push!(allc, cs)
    push!(alllo, lo)
    push!(allhi, hi)
   end
  end
  predsets = [Int[] for _ in 1:N]
  predseen = [Set{Int}() for _ in 1:N]
  blocked = falses(N)
  for b in 1:N
   for t in 1:T
    if xv[b, t] == 0
     blocked[b] = true
    end
   end
  end
  pr_coef = Vector{Vector{Float64}}()
  pr_rhs = Float64[]
  pr_t = Int[]
  unhandled = 0
  for r in eachindex(allv)
   local vs = allv[r]
   local cs = allc[r]
   local lo = alllo[r]
   local hi = allhi[r]
   isempty(vs) && continue
   local allok = true
   for ii in vs
    if !okv[ii]
     allok = false
    end
   end
   if !allok
    unhandled += 1
    continue
   end
   local npos = 0
   local ipos = 0
   local allneg1 = true
   for k in eachindex(vs)
    if cs[k] > 1e-12
     npos += 1
     ipos = k
    elseif abs(cs[k] + 1.0) > 1e-9
     allneg1 = false
    end
   end
   if npos == 1 && allneg1 && length(vs) >= 2 && lo == -Inf && abs(hi) < 1e-9
    local l = vb[vs[ipos]]
    local distinct = Set{Int}()
    for k in eachindex(vs)
     k == ipos && continue
     local p = vb[vs[k]]
     if p != l
      push!(distinct, p)
      if !(p in predseen[l])
       push!(predseen[l], p)
       push!(predsets[l], p)
      end
     end
    end
    if cs[ipos] > length(distinct) + 1e-9
     blocked[l] = true
    end
    continue
   end
   local b0 = vb[vs[1]]
   local sameb = true
   local allone = true
   for k in eachindex(vs)
    if vb[vs[k]] != b0
     sameb = false
    end
    if abs(cs[k] - 1.0) > 1e-12
     allone = false
    end
   end
   if sameb && allone && hi >= 1.0 - 1e-9 && lo <= 1e-9
    continue
   end
   local t0r = vt[vs[1]]
   local samet = true
   for ii in vs
    if vt[ii] != t0r
     samet = false
    end
   end
   if samet
    if hi < Inf
     local cf = zeros(N)
     for k in eachindex(vs)
      cf[vb[vs[k]]] += cs[k]
     end
     push!(pr_coef, cf)
     push!(pr_rhs, hi)
     push!(pr_t, t0r)
    end
    if lo > -Inf
     local cf2 = zeros(N)
     for k in eachindex(vs)
      cf2[vb[vs[k]]] -= cs[k]
     end
     push!(pr_coef, cf2)
     push!(pr_rhs, -lo)
     push!(pr_t, t0r)
    end
    continue
   end
   unhandled += 1
  end
  nr = length(pr_rhs)
  rows_of = [Int[] for _ in 1:T]
  for r in 1:nr
   push!(rows_of[pr_t[r]], r)
  end
  pr_scale = zeros(nr)
  tolr = zeros(nr)
  for r in 1:nr
   local sc = abs(pr_rhs[r])
   for v in pr_coef[r]
    sc = max(sc, abs(v))
   end
   pr_scale[r] = max(sc, 1e-9)
   tolr[r] = 1e-10 * max(1.0, sc)
  end
  succs = [Int[] for _ in 1:N]
  for b in 1:N
   for p in predsets[b]
    push!(succs[p], b)
   end
  end
  indeg = [length(predsets[b]) for b in 1:N]
  depth = zeros(Int, N)
  order = Int[]
  queue = [b for b in 1:N if indeg[b] == 0]
  qh = 1
  while qh <= length(queue)
   local b = queue[qh]
   qh += 1
   push!(order, b)
   for s in succs[b]
    depth[s] = max(depth[s], depth[b] + 1)
    indeg[s] -= 1
    if indeg[s] == 0
     push!(queue, s)
    end
   end
  end
  inorder = falses(N)
  for b in order
   inorder[b] = true
  end
  for b in 1:N
   if !inorder[b]
    blocked[b] = true
   end
  end
  D = maximum(depth)
  bestv = [maximum(NV[b, t] for t in 1:T) for b in 1:N]
  vmin = minimum(bestv)
  vmax = maximum(bestv)
  vn = [(bestv[b] - vmin) / (vmax - vmin + 1e-9) for b in 1:N]
  function fits_add(b::Int, t::Int, load::Vector{Float64})
   xv[b, t] == 0 && return false
   for r in rows_of[t]
    if load[r] + pr_coef[r][b] > pr_rhs[r] + tolr[r]
     return false
    end
   end
   return true
  end
  function fits_remove(b::Int, t::Int, load::Vector{Float64})
   for r in rows_of[t]
    if load[r] - pr_coef[r][b] > pr_rhs[r] + tolr[r]
     return false
    end
   end
   return true
  end
  function compute_load(per::Vector{Int})
   local load = zeros(nr)
   for b in 1:N
    local p = per[b]
    if p > 0
     for r in rows_of[p]
      load[r] += pr_coef[r][b]
     end
    end
   end
   return load
  end
  function objval(per::Vector{Int})
   local s = 0.0
   for b in 1:N
    if per[b] > 0
     s += NV[b, per[b]]
    end
   end
   return s
  end
  function per_to_x(per::Vector{Int})
   local xval = zeros(nvar)
   for b in 1:N
    if per[b] > 0
     xval[xv[b, per[b]]] = 1.0
    end
   end
   return xval
  end
  function check_all(xval::Vector{Float64})
   for r in eachindex(allv)
    local s = 0.0
    local vs = allv[r]
    local cs = allc[r]
    for k in eachindex(vs)
     s += cs[k] * xval[vs[k]]
    end
    if s > allhi[r] + 1e-6 || s < alllo[r] - 1e-6
     return false
    end
   end
   return true
  end
  function greedy_fill(tgt::Vector{Int}, key::Vector{Float64})
   local per = zeros(Int, N)
   local load = zeros(nr)
   local left = zeros(Int, N)
   for b in 1:N
    left[b] = length(predsets[b])
   end
   for t in 1:T
    local cand = Int[]
    for b in 1:N
     if per[b] == 0 && !blocked[b] && tgt[b] >= 1 && tgt[b] <= t && left[b] == 0
      push!(cand, b)
     end
    end
    sort!(cand, by = bb -> key[bb])
    while !isempty(cand)
     local added = false
     local newc = Int[]
     for b in cand
      per[b] != 0 && continue
      if fits_add(b, t, load)
       for r in rows_of[t]
        load[r] += pr_coef[r][b]
       end
       per[b] = t
       added = true
       for s in succs[b]
        left[s] -= 1
        if left[s] == 0 && per[s] == 0 && !blocked[s] && tgt[s] >= 1 && tgt[s] <= t
         push!(newc, s)
        end
       end
      end
     end
     added || break
     local nc = Int[]
     for b in cand
      if per[b] == 0
       push!(nc, b)
      end
     end
     append!(nc, newc)
     sort!(nc, by = bb -> key[bb])
     cand = nc
    end
   end
   return (per, load)
  end
  function prune!(per::Vector{Int}, load::Vector{Float64})
   local ns = zeros(Int, N)
   for b in 1:N
    if per[b] > 0
     for p in predsets[b]
      ns[p] += 1
     end
    end
   end
   local stack = Int[]
   for b in N:-1:1
    if per[b] > 0 && ns[b] == 0 && NV[b, per[b]] < 0
     push!(stack, b)
    end
   end
   while !isempty(stack)
    local b = pop!(stack)
    local p = per[b]
    (p == 0 || ns[b] > 0 || NV[b, p] >= 0) && continue
    fits_remove(b, p, load) || continue
    for r in rows_of[p]
     load[r] -= pr_coef[r][b]
    end
    per[b] = 0
    for q in predsets[b]
     ns[q] -= 1
     if ns[q] == 0 && per[q] > 0 && NV[q, per[q]] < 0
      push!(stack, q)
     end
    end
   end
   return nothing
  end
  function ls_improve!(per::Vector{Int}, load::Vector{Float64}, dl::Float64, maxsw::Int)
   local sw = 0
   local gain = 0.0
   while sw < maxsw && time() < dl
    sw += 1
    local improved = false
    for b in order
     local p = per[b]
     if p > 0
      local emin = 1
      for q in predsets[b]
       emin = max(emin, per[q])
      end
      local smax = T
      local hass = false
      for s in succs[b]
       if per[s] > 0
        hass = true
        smax = min(smax, per[s])
       end
      end
      fits_remove(b, p, load) || continue
      local bg = 1e-9
      local bt = -1
      if !hass && -NV[b, p] > bg
       bg = -NV[b, p]
       bt = 0
      end
      for t in emin:smax
       t == p && continue
       local g = NV[b, t] - NV[b, p]
       if g > bg && fits_add(b, t, load)
        bg = g
        bt = t
       end
      end
      if bt >= 0
       for r in rows_of[p]
        load[r] -= pr_coef[r][b]
       end
       per[b] = bt
       if bt > 0
        for r in rows_of[bt]
         load[r] += pr_coef[r][b]
        end
       end
       improved = true
       gain += bg
      end
     elseif !blocked[b]
      local emin2 = 1
      local okp = true
      for q in predsets[b]
       if per[q] == 0
        okp = false
        break
       end
       emin2 = max(emin2, per[q])
      end
      okp || continue
      local bg2 = 1e-9
      local bt2 = 0
      for t in emin2:T
       local g = NV[b, t]
       if g > bg2 && fits_add(b, t, load)
        bg2 = g
        bt2 = t
       end
      end
      if bt2 > 0
       per[b] = bt2
       for r in rows_of[bt2]
        load[r] += pr_coef[r][b]
       end
       improved = true
       gain += bg2
      end
     end
    end
    improved || break
   end
   return gain
  end
  mark = zeros(Int, N)
  stampv = [0]
  mv_b = Int[]
  mv_t = Int[]
  oldt = zeros(Int, N + 2)
  dlt = zeros(nr)
  function collect_up!(b::Int, t::Int, per::Vector{Int})
   empty!(mv_b)
   empty!(mv_t)
   stampv[1] += 1
   local st = stampv[1]
   mark[b] = st
   push!(mv_b, b)
   push!(mv_t, t)
   local h = 1
   while h <= length(mv_b)
    local x = mv_b[h]
    h += 1
    for q in predsets[x]
     if mark[q] != st && (per[q] == 0 || per[q] > t)
      mark[q] = st
      push!(mv_b, q)
      push!(mv_t, t)
     end
    end
   end
   return nothing
  end
  function collect_down!(b::Int, t::Int, per::Vector{Int})
   empty!(mv_b)
   empty!(mv_t)
   stampv[1] += 1
   local st = stampv[1]
   mark[b] = st
   push!(mv_b, b)
   push!(mv_t, t)
   local h = 1
   while h <= length(mv_b)
    local x = mv_b[h]
    h += 1
    for s in succs[x]
     if mark[s] != st && per[s] > 0 && (t == 0 || per[s] < t)
      mark[s] = st
      push!(mv_b, s)
      push!(mv_t, t)
     end
    end
   end
   return nothing
  end
  function eval_move!(per::Vector{Int}, load::Vector{Float64}, apply::Bool, thr::Float64)
   local n = length(mv_b)
   local g = 0.0
   for k in 1:n
    local b = mv_b[k]
    local nt = mv_t[k]
    local ot = per[b]
    if nt > 0
     if blocked[b] || xv[b, nt] == 0
      return -Inf
     end
     g += NV[b, nt]
    end
    if ot > 0
     g -= NV[b, ot]
    end
   end
   if !(g > thr)
    return -Inf
   end
   for k in 1:n
    oldt[k] = per[mv_b[k]]
    per[mv_b[k]] = mv_t[k]
   end
   local ok = true
   for k in 1:n
    local b = mv_b[k]
    local t = per[b]
    if t > 0
     for q in predsets[b]
      local pq = per[q]
      if pq == 0 || pq > t
       ok = false
       break
      end
     end
    end
    ok || break
    for s in succs[b]
     local ps = per[s]
     if ps > 0 && (t == 0 || ps < t)
      ok = false
      break
     end
    end
    ok || break
   end
   if ok
    for k in 1:n
     local b = mv_b[k]
     local ot = oldt[k]
     local nt = mv_t[k]
     ot == nt && continue
     if ot > 0
      for r in rows_of[ot]
       dlt[r] -= pr_coef[r][b]
      end
     end
     if nt > 0
      for r in rows_of[nt]
       dlt[r] += pr_coef[r][b]
      end
     end
    end
    for k in 1:n
     for tt in (oldt[k], mv_t[k])
      tt > 0 || continue
      for r in rows_of[tt]
       if dlt[r] > 0.0 && load[r] + dlt[r] > pr_rhs[r] + tolr[r]
        ok = false
       end
      end
     end
    end
    if ok && apply
     for k in 1:n
      for tt in (oldt[k], mv_t[k])
       tt > 0 || continue
       for r in rows_of[tt]
        load[r] += dlt[r]
        dlt[r] = 0.0
       end
      end
     end
    end
    for k in 1:n
     for tt in (oldt[k], mv_t[k])
      tt > 0 || continue
      for r in rows_of[tt]
       dlt[r] = 0.0
      end
     end
    end
   end
   if !ok || !apply
    for k in 1:n
     per[mv_b[k]] = oldt[k]
    end
   end
   return ok ? g : -Inf
  end
  function cone_ls!(per::Vector{Int}, load::Vector{Float64}, dl::Float64, maxpass::Int)
   local pass = 0
   local tot = 0.0
   while pass < maxpass && time() < dl
    pass += 1
    local improved = false
    for b in order
     if time() >= dl
      break
     end
     local p = per[b]
     if p == 0 && blocked[b]
      continue
     end
     local bg = 1e-7
     local bk = 0
     local bt = -1
     if p > 0
      for t in 1:(p - 1)
       collect_up!(b, t, per)
       local g = eval_move!(per, load, false, bg)
       if g > bg
        bg = g
        bk = 1
        bt = t
       end
      end
      for tt in (p + 1):(T + 1)
       local t2 = tt > T ? 0 : tt
       collect_down!(b, t2, per)
       local g = eval_move!(per, load, false, bg)
       if g > bg
        bg = g
        bk = 2
        bt = t2
       end
      end
     else
      for t in 1:T
       collect_up!(b, t, per)
       local g = eval_move!(per, load, false, bg)
       if g > bg
        bg = g
        bk = 1
        bt = t
       end
      end
     end
     if bk > 0
      if bk == 1
       collect_up!(b, bt, per)
      else
       collect_down!(b, bt, per)
      end
      local gf = eval_move!(per, load, true, -Inf)
      if gf > -Inf
       tot += gf
       improved = true
      end
     end
    end
    improved || break
   end
   return tot
  end
  function swap_ls!(per::Vector{Int}, load::Vector{Float64}, dl::Float64)
   local tot = 0.0
   local improved = true
   local rounds = 0
   while improved && time() < dl && rounds < 50
    rounds += 1
    improved = false
    for a in 1:N
     if time() >= dl
      break
     end
     local p = per[a]
     p > 0 || continue
     for b in 1:N
      b == a && continue
      local q = per[b]
      q == p && continue
      if q == 0 && blocked[b]
       continue
      end
      local gs = NV[b, p] - NV[a, p]
      if q > 0
       gs += NV[a, q] - NV[b, q]
      end
      gs > 1e-7 || continue
      empty!(mv_b)
      empty!(mv_t)
      push!(mv_b, a)
      push!(mv_t, q)
      push!(mv_b, b)
      push!(mv_t, p)
      local gg = eval_move!(per, load, true, 1e-7)
      if gg > -Inf
       tot += gg
       improved = true
       p = per[a]
       p > 0 || break
      end
     end
    end
   end
   return tot
  end
  wp = zeros(Int, N)
  wl = zeros(nr)
  function force_adv!(per::Vector{Int}, load::Vector{Float64}, b::Int, t::Int, force::Bool)
   collect_up!(b, t, per)
   local g = 0.0
   for k in eachindex(mv_b)
    local x = mv_b[k]
    if blocked[x] || xv[x, t] == 0
     return -Inf
    end
    g += NV[x, t]
    local ot = per[x]
    if ot > 0
     g -= NV[x, ot]
    end
   end
   if !force && g <= 1e-7
    return -Inf
   end
   copyto!(wp, per)
   copyto!(wl, load)
   for k in eachindex(mv_b)
    local x = mv_b[k]
    local ot = wp[x]
    if ot > 0
     for r in rows_of[ot]
      wl[r] -= pr_coef[r][x]
     end
    end
    for r in rows_of[t]
     wl[r] += pr_coef[r][x]
    end
    wp[x] = t
   end
   local guard = 0
   for u in t:T
    while true
     local v0 = 0.0
     for r in rows_of[u]
      local e = wl[r] - pr_rhs[r]
      if e > tolr[r]
       v0 += e / pr_scale[r]
      end
     end
     v0 > 0.0 || break
     guard += 1
     if guard > 4 * N
      return -Inf
     end
     if !force && g <= 1e-7
      return -Inf
     end
     local bx = 0
     local bsc = Inf
     local bdrop = false
     for x in 1:N
      wp[x] == u || continue
      x == b && continue
      local sat = false
      local anys = false
      for s in succs[x]
       local ps = wp[s]
       if ps > 0
        anys = true
        if ps <= u
         sat = true
         break
        end
       end
      end
      sat && continue
      local v1 = 0.0
      for r in rows_of[u]
       local e = wl[r] - pr_coef[r][x] - pr_rhs[r]
       if e > tolr[r]
        v1 += e / pr_scale[r]
       end
      end
      local red = v0 - v1
      red > 1e-12 || continue
      if u < T
       local sc = (NV[x, u] - NV[x, u + 1]) / red
       if sc < bsc
        bsc = sc
        bx = x
        bdrop = false
       end
      end
      if !anys
       local sc2 = NV[x, u] / red
       if sc2 < bsc
        bsc = sc2
        bx = x
        bdrop = true
       end
      end
     end
     bx == 0 && return -Inf
     g -= NV[bx, u]
     for r in rows_of[u]
      wl[r] -= pr_coef[r][bx]
     end
     if bdrop
      wp[bx] = 0
     else
      wp[bx] = u + 1
      g += NV[bx, u + 1]
      for r in rows_of[u + 1]
       wl[r] += pr_coef[r][bx]
      end
     end
    end
   end
   return g
  end
  function eject_ls!(per::Vector{Int}, load::Vector{Float64}, dl::Float64)
   local tot = 0.0
   local improved = true
   local passes = 0
   while improved && passes < 20 && time() < dl
    passes += 1
    improved = false
    for b in order
     if time() >= dl
      break
     end
     local p = per[b]
     p == 1 && continue
     if p == 0 && blocked[b]
      continue
     end
     local tlo = p == 0 ? 1 : max(1, p - 3)
     local thi = p == 0 ? T : p - 1
     local bg = 1e-7
     local bt = 0
     for t in tlo:thi
      local g = force_adv!(per, load, b, t, false)
      if g > bg
       bg = g
       bt = t
      end
     end
     if bt > 0
      local g2 = force_adv!(per, load, b, bt, false)
      if g2 > 1e-7
       copyto!(per, wp)
       copyto!(load, wl)
       tot += g2
       improved = true
      end
     end
    end
   end
   return tot
  end
  function make_closure_solver(nn::Int, au::Vector{Int}, av::Vector{Int})
   local srcn = nn + 1
   local snkn = nn + 2
   local nnodes = nn + 2
   local na = length(au)
   local m = na + 2 * nn
   local eto = zeros(Int, 2 * m)
   local efrom = zeros(Int, 2 * m)
   for k in 1:na
    eto[2k-1] = av[k]
    efrom[2k-1] = au[k]
    eto[2k] = au[k]
    efrom[2k] = av[k]
   end
   for i in 1:nn
    local k1 = na + i
    eto[2k1-1] = i
    efrom[2k1-1] = srcn
    eto[2k1] = srcn
    efrom[2k1] = i
    local k2 = na + nn + i
    eto[2k2-1] = snkn
    efrom[2k2-1] = i
    eto[2k2] = i
    efrom[2k2] = snkn
   end
   local adjstart = zeros(Int, nnodes + 1)
   for e in 1:(2*m)
    adjstart[efrom[e] + 1] += 1
   end
   adjstart[1] = 1
   for u in 1:nnodes
    adjstart[u + 1] += adjstart[u]
   end
   local fillp = adjstart[1:nnodes]
   local adj = zeros(Int, 2 * m)
   for e in 1:(2*m)
    local uu = efrom[e]
    adj[fillp[uu]] = e
    fillp[uu] += 1
   end
   local cap = zeros(2 * m)
   local level = zeros(Int, nnodes)
   local qq = zeros(Int, nnodes)
   local itp = zeros(Int, nnodes)
   local pathE = zeros(Int, nnodes + 1)
   function solve(w::Vector{Float64})
    local totw = 0.0
    for i in 1:nn
     totw += abs(w[i])
    end
    local INFC = 2.0 * totw + 1.0
    local epsv = 1e-12 * max(1.0, totw)
    for k in 1:na
     cap[2k-1] = INFC
     cap[2k] = 0.0
    end
    for i in 1:nn
     local k1 = na + i
     cap[2k1-1] = max(w[i], 0.0)
     cap[2k1] = 0.0
     local k2 = na + nn + i
     cap[2k2-1] = max(-w[i], 0.0)
     cap[2k2] = 0.0
    end
    while true
     fill!(level, -1)
     level[srcn] = 0
     local qh2 = 1
     local qt2 = 1
     qq[1] = srcn
     while qh2 <= qt2
      local u1 = qq[qh2]
      qh2 += 1
      for j in adjstart[u1]:(adjstart[u1+1]-1)
       local e1 = adj[j]
       local v1 = eto[e1]
       if level[v1] < 0 && cap[e1] > epsv
        level[v1] = level[u1] + 1
        qt2 += 1
        qq[qt2] = v1
       end
      end
     end
     level[snkn] < 0 && break
     for u in 1:nnodes
      itp[u] = adjstart[u]
     end
     local dep = 0
     local uc = srcn
     while true
      if uc == snkn
       local fl = Inf
       for d in 1:dep
        fl = min(fl, cap[pathE[d]])
       end
       for d in 1:dep
        local e2 = pathE[d]
        cap[e2] -= fl
        local re = isodd(e2) ? e2 + 1 : e2 - 1
        cap[re] += fl
       end
       dep = 0
       uc = srcn
       continue
      end
      local adv = false
      while itp[uc] < adjstart[uc+1]
       local e3 = adj[itp[uc]]
       local v3 = eto[e3]
       if cap[e3] > epsv && level[v3] == level[uc] + 1
        dep += 1
        pathE[dep] = e3
        uc = v3
        adv = true
        break
       end
       itp[uc] += 1
      end
      if !adv
       if uc == srcn
        break
       end
       level[uc] = -1
       local e4 = pathE[dep]
       dep -= 1
       uc = efrom[e4]
       itp[uc] += 1
      end
     end
    end
    fill!(level, -1)
    level[srcn] = 0
    local qh3 = 1
    local qt3 = 1
    qq[1] = srcn
    while qh3 <= qt3
     local u5 = qq[qh3]
     qh3 += 1
     for j in adjstart[u5]:(adjstart[u5+1]-1)
      local e5 = adj[j]
      local v5 = eto[e5]
      if level[v5] < 0 && cap[e5] > epsv
       level[v5] = 0
       qt3 += 1
       qq[qt3] = v5
      end
     end
    end
    local inC = falses(nn)
    for i in 1:nn
     inC[i] = level[i] >= 0
    end
    return inC
   end
   return solve
  end
  t_ls0 = t_begin + 0.08 * budget
  t_sg = t_begin + 0.45 * budget
  t_end = t_begin + 0.88 * budget
  per0 = zeros(Int, N)
  for i in 1:nvar
   if okv[i] && Float64(get(feasible_solution, vnames[i], 0.0)) > 0.5
    per0[vb[i]] = vt[i]
   end
  end
  init_obj = objval(per0)
  best_per = copy(per0)
  best_load = compute_load(best_per)
  ls_improve!(best_per, best_load, t_ls0, 50)
  cone_ls!(best_per, best_load, t_ls0, 100)
  eject_ls!(best_per, best_load, t_ls0)
  best_load = compute_load(best_per)
  best_obj = objval(best_per)
  nn2 = N * T
  au2 = Int[]
  av2 = Int[]
  for b in 1:N
   for t in 1:T
    local nd = (b - 1) * T + t
    if t < T
     push!(au2, nd)
     push!(av2, nd + 1)
    end
    for p in predsets[b]
     push!(au2, nd)
     push!(av2, (p - 1) * T + t)
    end
   end
  end
  solve2 = make_closure_solver(nn2, au2, av2)
  BIG = 1.0
  for v in NV
   BIG += abs(v)
  end
  lam = zeros(nr)
  w2 = zeros(nn2)
  cmat = zeros(N, T + 1)
  tgt = zeros(Int, N)
  gvec = zeros(nr)
  keyv = zeros(N)
  UB = Inf
  theta = 1.0
  noimp = 0
  iters = 0
  nimpr = 0
  while time() < t_sg
   iters += 1
   for b in 1:N
    for t in 1:T
     local cv = NV[b, t]
     if blocked[b]
      cv = -BIG
     else
      for r in rows_of[t]
       if lam[r] != 0.0
        cv -= lam[r] * pr_coef[r][b] / pr_scale[r]
       end
      end
     end
     cmat[b, t] = cv
    end
    cmat[b, T + 1] = 0.0
    for t in 1:T
     w2[(b - 1) * T + t] = cmat[b, t] - cmat[b, t + 1]
    end
   end
   local inC2 = solve2(w2)
   local L = 0.0
   for b in 1:N
    tgt[b] = 0
    for t in 1:T
     if inC2[(b - 1) * T + t]
      tgt[b] = t
      break
     end
    end
    if tgt[b] > 0
     L += cmat[b, tgt[b]]
    end
   end
   for r in 1:nr
    L += lam[r] * pr_rhs[r] / pr_scale[r]
   end
   if L < UB - 1e-9 * max(1.0, abs(L))
    UB = L
    noimp = 0
   else
    noimp += 1
   end
   local norm2 = 0.0
   for r in 1:nr
    local lhs = 0.0
    local cfr = pr_coef[r]
    local tr = pr_t[r]
    for b in 1:N
     if tgt[b] == tr
      lhs += cfr[b]
     end
    end
    local g = (lhs - pr_rhs[r]) / pr_scale[r]
    if lam[r] <= 0.0 && g < 0.0
     g = 0.0
    end
    gvec[r] = g
    norm2 += g * g
   end
   for b in 1:N
    keyv[b] = tgt[b] * (D + 2) + depth[b] + 0.49 * (1.0 - vn[b])
   end
   local res = greedy_fill(tgt, keyv)
   local per = res[1]
   local load = res[2]
   prune!(per, load)
   ls_improve!(per, load, t_sg, 3)
   cone_ls!(per, load, t_sg, 2)
   local val = objval(per)
   if val > best_obj + 1e-9
    best_obj = val
    best_per = per
    best_load = compute_load(per)
    nimpr += 1
   end
   if norm2 < 1e-14
    break
   end
   local gapL = L - best_obj
   if gapL <= 1e-9 * max(1.0, abs(best_obj))
    break
   end
   local step = theta * gapL / norm2
   for r in 1:nr
    lam[r] = max(0.0, lam[r] + step * gvec[r])
   end
   if noimp >= 4
    theta *= 0.6
    noimp = 0
   end
   if theta < 1e-3
    theta = 0.5
   end
  end
  for rep in 1:50
   time() < t_end || break
   local g1 = cone_ls!(best_per, best_load, t_end, 1000)
   local g2 = swap_ls!(best_per, best_load, t_end)
   local g3 = eject_ls!(best_per, best_load, t_end)
   (g1 + g2 + g3) > 1e-7 || break
  end
  best_load = compute_load(best_per)
  best_obj = objval(best_per)
  seedv = UInt64[0x9E3779B97F4A7C15]
  function rnd(n::Int)
   local x = seedv[1]
   x = xor(x, x << 13)
   x = xor(x, x >> 7)
   x = xor(x, x << 17)
   seedv[1] = x
   return Int(x % UInt64(n)) + 1
  end
  nils = 0
  nils_imp = 0
  cur = copy(best_per)
  cl = copy(best_load)
  t_ils0 = time()
  noim = 0
  while time() < t_end
   nils += 1
   local trial = copy(cur)
   local tl = copy(cl)
   local kp = 1 + rnd(3)
   for j in 1:kp
    local b = rnd(N)
    local p = trial[b]
    if blocked[b] && p == 0
     continue
    end
    local mode = rnd(3)
    if mode == 1 && p != 1
     local tt = p == 0 ? rnd(T) : p - rnd(min(p - 1, 3))
     local gg = force_adv!(trial, tl, b, tt, true)
     if gg > -Inf
      copyto!(trial, wp)
      copyto!(tl, wl)
     end
    elseif p > 0
     if rnd(4) == 1 && p > 1
      collect_up!(b, p - rnd(min(p - 1, 3)), trial)
     else
      local nt = p + rnd(3)
      if nt > T
       nt = 0
      end
      collect_down!(b, nt, trial)
     end
     eval_move!(trial, tl, true, -Inf)
    else
     collect_up!(b, rnd(T), trial)
     eval_move!(trial, tl, true, -Inf)
    end
   end
   cone_ls!(trial, tl, t_end, 100)
   swap_ls!(trial, tl, t_end)
   eject_ls!(trial, tl, t_end)
   cone_ls!(trial, tl, t_end, 100)
   local v = objval(trial)
   local frac = (time() - t_ils0) / max(t_end - t_ils0, 1e-6)
   local thr = 0.002 * abs(best_obj) * max(0.0, 1.0 - frac)
   if v > best_obj + 1e-9
    best_obj = v
    best_per = copy(trial)
    best_load = compute_load(trial)
    cur = trial
    cl = compute_load(trial)
    noim = 0
    nils_imp += 1
   else
    noim += 1
    if v >= best_obj - thr
     cur = trial
     cl = compute_load(trial)
    end
    if noim >= 25
     cur = copy(best_per)
     cl = copy(best_load)
     noim = 0
    end
   end
  end
  best_obj = objval(best_per)
  diag["iters"] = iters
  diag["improvements"] = nimpr
  diag["ils"] = nils
  diag["ils_improvements"] = nils_imp
  diag["init_obj"] = init_obj
  diag["best_obj"] = best_obj
  if isfinite(UB)
   diag["lagr_bound"] = UB
  end
  if best_obj > init_obj + 1e-9
   local xval = per_to_x(best_per)
   if check_all(xval)
    result_vars = Dict{String,Float64}(vnames[i] => xval[i] for i in 1:nvar)
   else
    diag["check_failed"] = true
   end
  end
 catch err
  diag["error"] = first(sprint(showerror, err), 300)
 end
 return Dict{String,Any}("method" => "agent_generated", "variables" => result_vars, "diagnostics" => diag)
end
