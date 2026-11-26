function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 t0 = time()
 budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
 deadline = t0 + max(0.3, 0.45 * budget)
 hard_deadline = t0 + max(0.5, 0.8 * budget)
 TOL = 1e-7
 model = lr.original.model
 vnames = lr.original.variable_names
 nv = length(vnames)
 idx = Dict{String,Int}()
 for i in 1:nv
  idx[vnames[i]] = i
 end
 lov = zeros(Int, nv)
 hiv = ones(Int, nv)
 for v in all_variables(model)
  i = get(idx, name(v), 0)
  i == 0 && continue
  lo = 0
  hi = 1
  if is_fixed(v)
   fv = round(Int, fix_value(v))
   lo = fv
   hi = fv
  else
   if has_lower_bound(v)
    lo = max(lo, ceil(Int, lower_bound(v) - 1e-9))
   end
   if has_upper_bound(v)
    hi = min(hi, floor(Int, upper_bound(v) + 1e-9))
   end
  end
  lov[i] = lo
  hiv[i] = hi
 end
 sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
 cvec = zeros(nv)
 objf = objective_function(model)
 if objf isa VariableRef
  i0 = get(idx, name(objf), 0)
  i0 > 0 && (cvec[i0] += 1.0)
 elseif objf isa GenericAffExpr
  for (v, a) in objf.terms
   i = get(idx, name(v), 0)
   i > 0 && (cvec[i] += Float64(a))
  end
 end
 rv = Vector{Vector{Int}}()
 rc = Vector{Vector{Float64}}()
 rl = Float64[]
 rh = Float64[]
 for (F, S) in list_of_constraint_types(model)
  F == VariableRef && continue
  for cref in all_constraints(model, F, S)
   co = constraint_object(cref)
   f = co.func
   st = co.set
   f isa GenericAffExpr || continue
   lo = -Inf
   hi = Inf
   if st isa MOI.LessThan
    hi = Float64(st.upper)
   elseif st isa MOI.GreaterThan
    lo = Float64(st.lower)
   elseif st isa MOI.EqualTo
    lo = Float64(st.value)
    hi = lo
   elseif st isa MOI.Interval
    lo = Float64(st.lower)
    hi = Float64(st.upper)
   else
    continue
   end
   cst = Float64(f.constant)
   lo -= cst
   hi -= cst
   vs = Int[]
   cs = Float64[]
   for (v, a) in f.terms
    i = get(idx, name(v), 0)
    (i == 0 || a == 0) && continue
    push!(vs, i)
    push!(cs, Float64(a))
   end
   push!(rv, vs); push!(rc, cs); push!(rl, lo); push!(rh, hi)
  end
 end
 par = collect(1:nv)
 function fnd(x::Int)
  while par[x] != x
   par[x] = par[par[x]]
   x = par[x]
  end
  return x
 end
 for k in eachindex(rv)
  if length(rv[k]) == 2 && rl[k] == 0.0 && rh[k] == 0.0 && abs(rc[k][1] + rc[k][2]) < 1e-12
   a = fnd(rv[k][1])
   b = fnd(rv[k][2])
   if a != b
    par[max(a, b)] = min(a, b)
   end
  end
 end
 cid = zeros(Int, nv)
 clm = Vector{Vector{Int}}()
 for i in 1:nv
  r = fnd(i)
  if cid[r] == 0
   push!(clm, Int[])
   cid[r] = length(clm)
  end
  cid[i] = cid[r]
  push!(clm[cid[i]], i)
 end
 ncl = length(clm)
 ccost = zeros(ncl)
 cfix = fill(-1, ncl)
 for c in 1:ncl
  for i in clm[c]
   ccost[c] += sgn * cvec[i]
   if hiv[i] <= 0
    cfix[c] = 0
   elseif lov[i] >= 1 && cfix[c] < 0
    cfix[c] = 1
   end
  end
 end
 tmpv = zeros(ncl)
 seen = zeros(Int, ncl)
 rcl = Vector{Vector{Int}}()
 rco = Vector{Vector{Float64}}()
 rlo = Float64[]
 rhi = Float64[]
 for k in eachindex(rv)
  lst = Int[]
  for j in eachindex(rv[k])
   c = cid[rv[k][j]]
   if seen[c] != k
    seen[c] = k
    tmpv[c] = 0.0
    push!(lst, c)
   end
   tmpv[c] += rc[k][j]
  end
  cl = Int[]
  cf = Float64[]
  for c in lst
   if abs(tmpv[c]) > 1e-12
    push!(cl, c)
    push!(cf, tmpv[c])
   end
  end
  isempty(cl) && continue
  push!(rcl, cl); push!(rco, cf); push!(rlo, rl[k]); push!(rhi, rh[k])
 end
 nr = length(rcl)
 ccr = [Int[] for _ in 1:ncl]
 cca = [Float64[] for _ in 1:ncl]
 for r in 1:nr
  for j in eachindex(rcl[r])
   push!(ccr[rcl[r][j]], r)
   push!(cca[rcl[r][j]], rco[r][j])
  end
 end
 xs = fill(false, ncl)
 act = zeros(nr)
 viol(r::Int, a::Float64) = a < rlo[r] - TOL ? (rlo[r] - a) : (a > rhi[r] + TOL ? (a - rhi[r]) : 0.0)
 function flip!(c::Int)
  s = xs[c] ? -1.0 : 1.0
  rows = ccr[c]
  co = cca[c]
  for j in eachindex(rows)
   act[rows[j]] += s * co[j]
  end
  xs[c] = !xs[c]
  return nothing
 end
 stamp = zeros(Int, nr)
 basev = zeros(nr)
 touched = Int[]
 lockst = zeros(Int, ncl)
 trail = Int[]
 mid = [0]
 nodes = [0]
 prm = [6, 3, 300, 40]
 function mflip!(c::Int)
  m = mid[1]
  for r in ccr[c]
   if stamp[r] != m
    stamp[r] = m
    basev[r] = viol(r, act[r])
    push!(touched, r)
   end
  end
  flip!(c)
  lockst[c] = m
  push!(trail, c)
  return nothing
 end
 function undo_to!(len::Int)
  while length(trail) > len
   c = pop!(trail)
   flip!(c)
   lockst[c] = 0
  end
  return nothing
 end
 function begin_move!()
  mid[1] += 1
  empty!(touched)
  empty!(trail)
  nodes[1] = 0
  return nothing
 end
 function worst_row()
  best = 0
  bex = 1e-9
  for r in touched
   e = viol(r, act[r]) - basev[r]
   if e > bex
    bex = e
    best = r
   end
  end
  return best
 end
 function repair!(depth::Int)::Bool
  r = worst_row()
  r == 0 && return true
  depth <= 0 && return false
  nodes[1] >= prm[3] && return false
  m = mid[1]
  needup = act[r] < rlo[r]
  cands = Tuple{Float64,Float64,Int}[]
  rcr = rcl[r]
  rcf = rco[r]
  for k in eachindex(rcr)
   c = rcr[k]
   (lockst[c] == m || cfix[c] >= 0) && continue
   ch = xs[c] ? -rcf[k] : rcf[k]
   (needup ? ch > 0 : ch < 0) || continue
   s = xs[c] ? -1.0 : 1.0
   dv = 0.0
   rows = ccr[c]
   co = cca[c]
   for j in eachindex(rows)
    r2 = rows[j]
    a2 = act[r2]
    v0 = viol(r2, a2)
    b = stamp[r2] == m ? basev[r2] : v0
    dv += max(0.0, viol(r2, a2 + s * co[j]) - b) - max(0.0, v0 - b)
   end
   push!(cands, (dv, s * ccost[c], c))
  end
  isempty(cands) && return false
  sort!(cands)
  L = length(trail)
  nb = min(prm[2], length(cands))
  for q in 1:nb
   c = cands[q][3]
   nodes[1] += 1
   mflip!(c)
   repair!(depth - 1) && return true
   undo_to!(L)
   nodes[1] >= prm[3] && return false
  end
  return false
 end
 function try_fix!(r::Int, mk::Vector{Int}, mval::Int, dl::Float64)::Bool
  needup = act[r] < rlo[r]
  cands = Tuple{Int,Float64,Int}[]
  rcr = rcl[r]
  rcf = rco[r]
  for k in eachindex(rcr)
   c = rcr[k]
   cfix[c] >= 0 && continue
   ch = xs[c] ? -rcf[k] : rcf[k]
   (needup ? ch > 0 : ch < 0) || continue
   push!(cands, (mk[c] == mval ? 1 : 0, (xs[c] ? -1.0 : 1.0) * ccost[c], c))
  end
  sort!(cands)
  tried = 0
  for q in eachindex(cands)
   c = cands[q][3]
   (tried >= prm[4] || time() > dl) && break
   tried += 1
   begin_move!()
   mflip!(c)
   if repair!(prm[1]) && viol(r, act[r]) < basev[r] - 1e-9
    return true
   end
   undo_to!(0)
  end
  return false
 end
 function objc()
  s = 0.0
  for c in 1:ncl
   xs[c] && (s += ccost[c])
  end
  return s
 end
 for c in 1:ncl
  if cfix[c] == 1
   flip!(c)
  end
 end
 mk0 = zeros(Int, ncl)
 prm[1] = 8
 prm[2] = 4
 prm[3] = 1500
 prm[4] = 60
 function fix_passes!(dl::Float64, npass::Int)::Bool
  for pass in 1:npass
   V = Int[]
   for r in 1:nr
    viol(r, act[r]) > 0 && push!(V, r)
   end
   isempty(V) && return true
   sort!(V, by = r -> (length(rcl[r]), r))
   prog = false
   for r in V
    time() > dl && break
    while viol(r, act[r]) > 0 && time() < dl
     if try_fix!(r, mk0, -1, dl)
      prog = true
     else
      break
     end
    end
   end
   (!prog || time() > dl) && break
  end
  for r in 1:nr
   viol(r, act[r]) > 0 && return false
  end
  return true
 end
 feas = fix_passes!(deadline, 8)
 fjsteps = 0
 if !feas
  w = ones(nr)
  while time() < hard_deadline
   V = Int[]
   for r in 1:nr
    viol(r, act[r]) > 0 && push!(V, r)
   end
   isempty(V) && break
   fjsteps += 1
   r = V[(fjsteps - 1) % length(V) + 1]
   needup = act[r] < rlo[r]
   bc = 0
   bs = Inf
   bt = Inf
   rcr = rcl[r]
   rcf = rco[r]
   for k in eachindex(rcr)
    c = rcr[k]
    cfix[c] >= 0 && continue
    ch = xs[c] ? -rcf[k] : rcf[k]
    (needup ? ch > 0 : ch < 0) || continue
    s = xs[c] ? -1.0 : 1.0
    sc = 0.0
    rows = ccr[c]
    co = cca[c]
    for j in eachindex(rows)
     r2 = rows[j]
     a2 = act[r2]
     sc += w[r2] * (viol(r2, a2 + s * co[j]) - viol(r2, a2))
    end
    tb = s * ccost[c]
    if sc < bs - 1e-12 || (abs(sc - bs) <= 1e-12 && tb < bt)
     bs = sc
     bt = tb
     bc = c
    end
   end
   if bc > 0 && bs < -1e-12
    flip!(bc)
   else
    for r2 in V
     w[r2] += 1.0
    end
   end
   if fjsteps % 300 == 0
    fix_passes!(hard_deadline, 1)
   end
  end
  feas = fix_passes!(hard_deadline, 3)
 end
 vals = Dict{String,Float64}()
 for i in 1:nv
  vals[vnames[i]] = xs[cid[i]] ? 1.0 : 0.0
 end
 diag = Dict{String,Any}("feasible" => feas, "clusters" => ncl, "rows" => nr, "fj_steps" => fjsteps, "obj" => sgn * objc())
 return Dict{String,Any}("method" => "agent_generated", "variables" => vals, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 t0 = time()
 budget = Float64(get(primal_cfg, "max_runtime_sec", 15.0))
 deadline = t0 + max(0.2, budget - max(0.8, 0.1 * budget))
 TOL = 1e-7
 model = lr.original.model
 vnames = lr.original.variable_names
 nv = length(vnames)
 idx = Dict{String,Int}()
 for i in 1:nv
  idx[vnames[i]] = i
 end
 lov = zeros(Int, nv)
 hiv = ones(Int, nv)
 for v in all_variables(model)
  i = get(idx, name(v), 0)
  i == 0 && continue
  lo = 0
  hi = 1
  if is_fixed(v)
   fv = round(Int, fix_value(v))
   lo = fv
   hi = fv
  else
   if has_lower_bound(v)
    lo = max(lo, ceil(Int, lower_bound(v) - 1e-9))
   end
   if has_upper_bound(v)
    hi = min(hi, floor(Int, upper_bound(v) + 1e-9))
   end
  end
  lov[i] = lo
  hiv[i] = hi
 end
 sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
 cvec = zeros(nv)
 objf = objective_function(model)
 if objf isa VariableRef
  i0 = get(idx, name(objf), 0)
  i0 > 0 && (cvec[i0] += 1.0)
 elseif objf isa GenericAffExpr
  for (v, a) in objf.terms
   i = get(idx, name(v), 0)
   i > 0 && (cvec[i] += Float64(a))
  end
 end
 rv = Vector{Vector{Int}}()
 rc = Vector{Vector{Float64}}()
 rl = Float64[]
 rh = Float64[]
 for (F, S) in list_of_constraint_types(model)
  F == VariableRef && continue
  for cref in all_constraints(model, F, S)
   co = constraint_object(cref)
   f = co.func
   st = co.set
   f isa GenericAffExpr || continue
   lo = -Inf
   hi = Inf
   if st isa MOI.LessThan
    hi = Float64(st.upper)
   elseif st isa MOI.GreaterThan
    lo = Float64(st.lower)
   elseif st isa MOI.EqualTo
    lo = Float64(st.value)
    hi = lo
   elseif st isa MOI.Interval
    lo = Float64(st.lower)
    hi = Float64(st.upper)
   else
    continue
   end
   cst = Float64(f.constant)
   lo -= cst
   hi -= cst
   vs = Int[]
   cs = Float64[]
   for (v, a) in f.terms
    i = get(idx, name(v), 0)
    (i == 0 || a == 0) && continue
    push!(vs, i)
    push!(cs, Float64(a))
   end
   push!(rv, vs); push!(rc, cs); push!(rl, lo); push!(rh, hi)
  end
 end
 par = collect(1:nv)
 function fnd(x::Int)
  while par[x] != x
   par[x] = par[par[x]]
   x = par[x]
  end
  return x
 end
 for k in eachindex(rv)
  if length(rv[k]) == 2 && rl[k] == 0.0 && rh[k] == 0.0 && abs(rc[k][1] + rc[k][2]) < 1e-12
   a = fnd(rv[k][1])
   b = fnd(rv[k][2])
   if a != b
    par[max(a, b)] = min(a, b)
   end
  end
 end
 cid = zeros(Int, nv)
 clm = Vector{Vector{Int}}()
 for i in 1:nv
  r = fnd(i)
  if cid[r] == 0
   push!(clm, Int[])
   cid[r] = length(clm)
  end
  cid[i] = cid[r]
  push!(clm[cid[i]], i)
 end
 ncl = length(clm)
 ccost = zeros(ncl)
 cfix = fill(-1, ncl)
 for c in 1:ncl
  for i in clm[c]
   ccost[c] += sgn * cvec[i]
   if hiv[i] <= 0
    cfix[c] = 0
   elseif lov[i] >= 1 && cfix[c] < 0
    cfix[c] = 1
   end
  end
 end
 tmpv = zeros(ncl)
 seen = zeros(Int, ncl)
 rcl = Vector{Vector{Int}}()
 rco = Vector{Vector{Float64}}()
 rlo = Float64[]
 rhi = Float64[]
 for k in eachindex(rv)
  lst = Int[]
  for j in eachindex(rv[k])
   c = cid[rv[k][j]]
   if seen[c] != k
    seen[c] = k
    tmpv[c] = 0.0
    push!(lst, c)
   end
   tmpv[c] += rc[k][j]
  end
  cl = Int[]
  cf = Float64[]
  for c in lst
   if abs(tmpv[c]) > 1e-12
    push!(cl, c)
    push!(cf, tmpv[c])
   end
  end
  isempty(cl) && continue
  push!(rcl, cl); push!(rco, cf); push!(rlo, rl[k]); push!(rhi, rh[k])
 end
 nr = length(rcl)
 ccr = [Int[] for _ in 1:ncl]
 cca = [Float64[] for _ in 1:ncl]
 for r in 1:nr
  for j in eachindex(rcl[r])
   push!(ccr[rcl[r][j]], r)
   push!(cca[rcl[r][j]], rco[r][j])
  end
 end
 xs = fill(false, ncl)
 act = zeros(nr)
 viol(r::Int, a::Float64) = a < rlo[r] - TOL ? (rlo[r] - a) : (a > rhi[r] + TOL ? (a - rhi[r]) : 0.0)
 function flip!(c::Int)
  s = xs[c] ? -1.0 : 1.0
  rows = ccr[c]
  co = cca[c]
  for j in eachindex(rows)
   act[rows[j]] += s * co[j]
  end
  xs[c] = !xs[c]
  return nothing
 end
 stamp = zeros(Int, nr)
 basev = zeros(nr)
 touched = Int[]
 lockst = zeros(Int, ncl)
 trail = Int[]
 mid = [0]
 nodes = [0]
 prm = [6, 3, 300, 40]
 rmark = zeros(Int, ncl)
 fval = [-1]
 tgt = [0]
 bestd = [0.0]
 btrail = Int[]
 nlim = [250]
 rng = [UInt64(0x9E3779B97F4A7C15)]
 function nextr(n::Int)::Int
  rng[1] = rng[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
  return Int((rng[1] >> 33) % UInt64(n)) + 1
 end
 function mflip!(c::Int)
  m = mid[1]
  for r in ccr[c]
   if stamp[r] != m
    stamp[r] = m
    basev[r] = viol(r, act[r])
    push!(touched, r)
   end
  end
  flip!(c)
  lockst[c] = m
  push!(trail, c)
  return nothing
 end
 function undo_to!(len::Int)
  while length(trail) > len
   c = pop!(trail)
   flip!(c)
   lockst[c] = 0
  end
  return nothing
 end
 function begin_move!()
  mid[1] += 1
  empty!(touched)
  empty!(trail)
  nodes[1] = 0
  return nothing
 end
 function worst_row()
  best = 0
  bex = 1e-9
  for r in touched
   e = viol(r, act[r]) - basev[r]
   if e > bex
    bex = e
    best = r
   end
  end
  return best
 end
 function repair!(depth::Int)::Bool
  r = worst_row()
  r == 0 && return true
  depth <= 0 && return false
  nodes[1] >= prm[3] && return false
  m = mid[1]
  needup = act[r] < rlo[r]
  cands = Tuple{Float64,Float64,Int}[]
  rcr = rcl[r]
  rcf = rco[r]
  for k in eachindex(rcr)
   c = rcr[k]
   (lockst[c] == m || cfix[c] >= 0) && continue
   ch = xs[c] ? -rcf[k] : rcf[k]
   (needup ? ch > 0 : ch < 0) || continue
   s = xs[c] ? -1.0 : 1.0
   dv = 0.0
   rows = ccr[c]
   co = cca[c]
   for j in eachindex(rows)
    r2 = rows[j]
    a2 = act[r2]
    v0 = viol(r2, a2)
    b = stamp[r2] == m ? basev[r2] : v0
    dv += max(0.0, viol(r2, a2 + s * co[j]) - b) - max(0.0, v0 - b)
   end
   push!(cands, (dv, s * ccost[c], c))
  end
  isempty(cands) && return false
  sort!(cands)
  L = length(trail)
  nb = min(prm[2], length(cands))
  for q in 1:nb
   c = cands[q][3]
   nodes[1] += 1
   mflip!(c)
   repair!(depth - 1) && return true
   undo_to!(L)
   nodes[1] >= prm[3] && return false
  end
  return false
 end
 function rbest!(depth::Int, curd::Float64)
  r = worst_row()
  if r == 0
   t = tgt[1]
   if curd < bestd[1] - 1e-9 && (t == 0 || viol(t, act[t]) < basev[t] - 1e-9)
    bestd[1] = curd
    empty!(btrail)
    append!(btrail, trail)
   end
   return nothing
  end
  depth <= 0 && return nothing
  nodes[1] >= nlim[1] && return nothing
  m = mid[1]
  needup = act[r] < rlo[r]
  cands = Tuple{Float64,Float64,Int}[]
  rcr = rcl[r]
  rcf = rco[r]
  fv = fval[1]
  for k in eachindex(rcr)
   c = rcr[k]
   (lockst[c] == m || cfix[c] >= 0) && continue
   (fv > 0 && !xs[c] && rmark[c] == fv) && continue
   ch = xs[c] ? -rcf[k] : rcf[k]
   (needup ? ch > 0 : ch < 0) || continue
   s = xs[c] ? -1.0 : 1.0
   dv = 0.0
   rows = ccr[c]
   co = cca[c]
   for j in eachindex(rows)
    r2 = rows[j]
    a2 = act[r2]
    v0 = viol(r2, a2)
    b = stamp[r2] == m ? basev[r2] : v0
    dv += max(0.0, viol(r2, a2 + s * co[j]) - b) - max(0.0, v0 - b)
   end
   push!(cands, (dv, s * ccost[c], c))
  end
  isempty(cands) && return nothing
  sort!(cands)
  L = length(trail)
  nb = min(prm[2], length(cands))
  ext = 0
  if length(cands) > nb
   mc = Inf
   for q in 1:nb
    mc = min(mc, cands[q][2])
   end
   for q in (nb + 1):length(cands)
    if cands[q][2] < mc - 1e-9
     mc = cands[q][2]
     ext = q
    end
   end
  end
  ntot = nb + (ext > 0 ? 1 : 0)
  for qq in 1:ntot
   q = qq <= nb ? qq : ext
   c = cands[q][3]
   d = cands[q][2]
   nodes[1] += 1
   mflip!(c)
   rbest!(depth - 1, curd + d)
   undo_to!(L)
   nodes[1] >= nlim[1] && return nothing
  end
  return nothing
 end
 function try_fix!(r::Int, mk::Vector{Int}, mval::Int, dl::Float64)::Bool
  needup = act[r] < rlo[r]
  cands = Tuple{Int,Float64,Int}[]
  rcr = rcl[r]
  rcf = rco[r]
  for k in eachindex(rcr)
   c = rcr[k]
   cfix[c] >= 0 && continue
   ch = xs[c] ? -rcf[k] : rcf[k]
   (needup ? ch > 0 : ch < 0) || continue
   push!(cands, (mk[c] == mval ? 1 : 0, (xs[c] ? -1.0 : 1.0) * ccost[c], c))
  end
  sort!(cands)
  tried = 0
  for q in eachindex(cands)
   c = cands[q][3]
   (tried >= prm[4] || time() > dl) && break
   tried += 1
   begin_move!()
   mflip!(c)
   if repair!(prm[1]) && viol(r, act[r]) < basev[r] - 1e-9
    return true
   end
   undo_to!(0)
  end
  return false
 end
 function try_fix_best!(r::Int, itc::Int, dl::Float64)::Bool
  needup = act[r] < rlo[r]
  cands = Tuple{Float64,Int}[]
  rcr = rcl[r]
  rcf = rco[r]
  for k in eachindex(rcr)
   c = rcr[k]
   cfix[c] >= 0 && continue
   (!xs[c] && rmark[c] == itc) && continue
   ch = xs[c] ? -rcf[k] : rcf[k]
   (needup ? ch > 0 : ch < 0) || continue
   push!(cands, ((xs[c] ? -1.0 : 1.0) * ccost[c], c))
  end
  isempty(cands) && return false
  sort!(cands)
  bestd[1] = Inf
  empty!(btrail)
  fval[1] = itc
  tgt[1] = r
  oldn = nlim[1]
  nlim[1] = 150
  K = min(6, length(cands))
  for q in 1:K
   time() > dl && break
   begin_move!()
   c = cands[q][2]
   mflip!(c)
   rbest!(prm[1], cands[q][1])
   undo_to!(0)
  end
  nlim[1] = oldn
  fval[1] = -1
  ok = false
  if !isempty(btrail)
   tr = copy(btrail)
   begin_move!()
   for c in tr
    mflip!(c)
   end
   if worst_row() == 0 && viol(r, act[r]) < basev[r] - 1e-9
    ok = true
   else
    undo_to!(0)
   end
  end
  tgt[1] = 0
  return ok
 end
 function objc()
  s = 0.0
  for c in 1:ncl
   xs[c] && (s += ccost[c])
  end
  return s
 end
 function vals_feasible(val::Vector{Float64})
  for k in eachindex(rv)
   s = 0.0
   for j in eachindex(rv[k])
    s += rc[k][j] * val[rv[k][j]]
   end
   (s < rl[k] - 1e-6 || s > rh[k] + 1e-6) && return false
  end
  return true
 end
 function try_flip_best!(c::Int)::Bool
  begin_move!()
  bestd[1] = -1e-9
  empty!(btrail)
  tgt[1] = 0
  fval[1] = -1
  s = xs[c] ? -1.0 : 1.0
  mflip!(c)
  rbest!(prm[1], s * ccost[c])
  undo_to!(0)
  isempty(btrail) && return false
  tr = copy(btrail)
  begin_move!()
  for c2 in tr
   mflip!(c2)
  end
  worst_row() == 0 && return true
  undo_to!(0)
  return false
 end
 function global_pass!(dl::Float64)
  gl = Tuple{Float64,Int}[]
  for c in 1:ncl
   cfix[c] >= 0 && continue
   g = xs[c] ? -ccost[c] : ccost[c]
   g < -1e-9 && push!(gl, (g, c))
  end
  sort!(gl)
  n = 0
  for q in eachindex(gl)
   time() > dl && break
   c = gl[q][2]
   gnow = xs[c] ? -ccost[c] : ccost[c]
   gnow < -1e-9 || continue
   try_flip_best!(c) && (n += 1)
  end
  return n
 end
 retin() = Dict{String,Any}("method" => "agent_generated", "variables" => Dict{String,Float64}(String(k) => Float64(v) for (k, v) in feasible_solution), "diagnostics" => Dict{String,Any}("improved" => false))
 consistent = true
 for c in 1:ncl
  v1 = get(feasible_solution, vnames[clm[c][1]], 0.0) > 0.5
  for i in clm[c]
   if (get(feasible_solution, vnames[i], 0.0) > 0.5) != v1
    consistent = false
   end
  end
  xs[c] = v1
  if cfix[c] >= 0 && ((cfix[c] == 1) != v1)
   consistent = false
  end
 end
 consistent || return retin()
 for c in 1:ncl
  if xs[c]
   for j in eachindex(ccr[c])
    act[ccr[c][j]] += cca[c][j]
   end
  end
 end
 for r in 1:nr
  if viol(r, act[r]) > 0
   consistent = false
   break
  end
 end
 consistent || return retin()
 startobj = objc()
 curobj = startobj
 bestobj = startobj
 bestx = copy(xs)
 besta = copy(act)
 prm[1] = 6
 prm[2] = 3
 prm[3] = 300
 prm[4] = 40
 if time() < deadline
  global_pass!(deadline)
  curobj = objc()
  if curobj < bestobj - 1e-9
   bestobj = curobj
   copyto!(bestx, xs)
   copyto!(besta, act)
  end
 end
 N = Int[]
 RS = Int[]
 cand = Int[]
 sel = Int[]
 cmark = zeros(Int, ncl)
 rowmark = zeros(Int, nr)
 xsave = copy(xs)
 asave = copy(act)
 geRows = Int[]
 eqRows = Int[]
 for r in 1:nr
  if isfinite(rlo[r]) && !isfinite(rhi[r])
   push!(geRows, r)
  elseif rlo[r] == rhi[r] && length(rcl[r]) >= 2
   push!(eqRows, r)
  end
 end
 it = 0
 pge = 0
 peq = 0
 phc = 0
 stagn = 0
 lastglobal = 0
 nacc = 0
 while time() < deadline
  it += 1
  itc = it
  typ = itc % 4
  kk = 1 + div(stagn, 150) % 3
  empty!(N)
  if typ == 0 && !isempty(geRows)
   for q in 1:kk
    pge = pge % length(geRows) + 1
    for c in rcl[geRows[pge]]
     if xs[c] && cfix[c] < 0 && rmark[c] != itc
      rmark[c] = itc
      push!(N, c)
     end
    end
   end
  elseif typ == 1 && !isempty(eqRows)
   for q in 1:kk
    peq = peq % length(eqRows) + 1
    for c in rcl[eqRows[peq]]
     if xs[c] && cfix[c] < 0 && rmark[c] != itc
      rmark[c] = itc
      push!(N, c)
     end
    end
   end
  elseif typ == 3
   empty!(sel)
   for c in 1:ncl
    (xs[c] && cfix[c] < 0) && push!(sel, c)
   end
   if !isempty(sel)
    lim = 4 * kk + 2
    for q in 1:kk
     c0 = sel[nextr(length(sel))]
     if rmark[c0] != itc
      rmark[c0] = itc
      push!(N, c0)
     end
     for r in ccr[c0]
      length(rcl[r]) > 60 && continue
      for c in rcl[r]
       if xs[c] && cfix[c] < 0 && rmark[c] != itc && length(N) < lim
        rmark[c] = itc
        push!(N, c)
       end
      end
     end
    end
   end
  else
   empty!(sel)
   for c in 1:ncl
    (xs[c] && cfix[c] < 0) && push!(sel, c)
   end
   if !isempty(sel)
    sort!(sel, by = c -> (-ccost[c], c))
    for q in 1:(2 * kk)
     phc = phc % length(sel) + 1
     c = sel[phc]
     if rmark[c] != itc
      rmark[c] = itc
      push!(N, c)
     end
    end
   end
  end
  if isempty(N)
   stagn += 1
   continue
  end
  copyto!(xsave, xs)
  copyto!(asave, act)
  empty!(RS)
  for c in N
   flip!(c)
   for r in ccr[c]
    if rowmark[r] != itc
     rowmark[r] = itc
     push!(RS, r)
    end
   end
  end
  for rnd in 1:3
   anyv = false
   for r in RS
    while viol(r, act[r]) > 0 && time() < deadline
     (try_fix_best!(r, itc, deadline) || try_fix!(r, rmark, itc, deadline)) || break
    end
    if viol(r, act[r]) > 0
     anyv = true
    end
   end
   anyv || break
  end
  feas = true
  for r in RS
   if viol(r, act[r]) > 0
    feas = false
    break
   end
  end
  if feas
   empty!(cand)
   for r in RS
    length(rcl[r]) > 150 && continue
    for c in rcl[r]
     if !xs[c] && cfix[c] < 0 && ccost[c] < 0 && cmark[c] != itc
      cmark[c] = itc
      push!(cand, c)
     end
    end
   end
   sort!(cand, by = c -> (rmark[c] == itc ? 1 : 0, ccost[c], c))
   cnt = 0
   for c in cand
    (cnt >= 60 || time() > deadline) && break
    xs[c] && continue
    cnt += 1
    try_flip_best!(c)
   end
   for r in 1:nr
    if viol(r, act[r]) > 0
     feas = false
     break
    end
   end
  end
  newobj = objc()
  frac = (time() - t0) / max(deadline - t0, 1e-6)
  thr = 5e-4 * max(abs(bestobj), 1.0) * max(0.0, 1.0 - frac)
  if feas && newobj <= curobj + thr
   curobj = newobj
   nacc += 1
   if newobj < bestobj - 1e-9
    bestobj = newobj
    copyto!(bestx, xs)
    copyto!(besta, act)
    stagn = 0
   else
    stagn += 1
   end
  else
   copyto!(xs, xsave)
   copyto!(act, asave)
   stagn += 1
  end
  if stagn > 0 && stagn % 500 == 0
   copyto!(xs, bestx)
   copyto!(act, besta)
   curobj = bestobj
  end
  if it - lastglobal >= 300 && time() < deadline
   lastglobal = it
   global_pass!(deadline)
   curobj = objc()
   if curobj < bestobj - 1e-9
    bestobj = curobj
    copyto!(bestx, xs)
    copyto!(besta, act)
    stagn = 0
   end
  end
 end
 copyto!(xs, bestx)
 val = zeros(nv)
 for i in 1:nv
  val[i] = xs[cid[i]] ? 1.0 : 0.0
 end
 if bestobj < startobj - 1e-9 && vals_feasible(val)
  out = Dict{String,Float64}()
  for i in 1:nv
   out[vnames[i]] = val[i]
  end
  diag = Dict{String,Any}("improved" => true, "iters" => it, "accepted" => nacc, "start_obj" => sgn * startobj, "best_obj" => sgn * bestobj)
  return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => diag)
 end
 return retin()
end