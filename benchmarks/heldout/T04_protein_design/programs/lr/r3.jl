function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 t0 = time()
 budget = 30.0
 try
  budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
 catch
 end
 model = lr.original.model
 vnames = lr.original.variable_names
 tofloat(v) = v isa Number ? Float64(v) : 0.0
 objc = Dict{String,Float64}()
 for (v, c) in objective_function(model).terms
  nm = name(v); objc[nm] = get(objc, nm, 0.0) + Float64(c)
 end
 yrec = Tuple{String,Int,Int}[]; zrec = Tuple{String,Int,Int,Int}[]; sidx = Dict{Int,String}()
 for nm in vnames
  parts = split(nm, "_")
  if length(parts) == 3 && parts[1] == "y"
   i = tryparse(Int, parts[2]); a = tryparse(Int, parts[3])
   (i === nothing || a === nothing) && continue
   push!(yrec, (nm, i, a))
  elseif length(parts) == 4 && parts[1] == "z"
   p = tryparse(Int, parts[2]); l = tryparse(Int, parts[3]); r = tryparse(Int, parts[4])
   (p === nothing || l === nothing || r === nothing) && continue
   push!(zrec, (nm, p, l, r))
  elseif length(parts) == 2 && parts[1] == "s"
   i = tryparse(Int, parts[2])
   i === nothing || (sidx[i] = nm)
  end
 end
 S = 0
 for t in yrec; S = max(S, t[2]); end
 for k in keys(sidx); S = max(S, k); end
 nsig = ones(Int, S)
 for t in yrec; nsig[t[2]] = max(nsig[t[2]], t[3] + 1); end
 ycost = [fill(Inf, nsig[i]) for i in 1:S]
 yname = [fill("", nsig[i]) for i in 1:S]
 ymap = Dict{String,Tuple{Int,Int}}()
 for (nm, i, a) in yrec
  (i >= 1 && a >= 0) || continue
  c = get(objc, nm, 0.0)
  ymap[nm] = (i, a + 1)
  if c < ycost[i][a+1]; ycost[i][a+1] = c; yname[i][a+1] = nm; end
 end
 P = 0
 for t in zrec; P = max(P, t[2]); end
 L = zeros(Int, P); R = zeros(Int, P)
 for (F, Sset) in list_of_constraint_types(model)
  F == AffExpr || continue
  for cref in all_constraints(model, F, Sset)
   cn = name(cref)
   isc4 = startswith(cn, "c4_"); isc5 = startswith(cn, "c5_")
   (isc4 || isc5) || continue
   p = tryparse(Int, cn[4:end])
   p === nothing && continue
   (1 <= p <= P) || continue
   f = constraint_object(cref).func
   for (v, c) in f.terms
    vn = name(v)
    if startswith(vn, "s_") && c != 0
     i = tryparse(Int, vn[3:end])
     (i === nothing || i < 1 || i > S) && continue
     if isc4; L[p] = i; else; R[p] = i; end
    end
   end
  end
 end
 validp = [L[p] >= 1 && R[p] >= 1 && L[p] != R[p] for p in 1:P]
 pc = Vector{Matrix{Float64}}(undef, P); pn = Vector{Matrix{String}}(undef, P)
 zcheap = fill("", P); zcheapc = fill(Inf, P)
 for p in 1:P
  if validp[p]
   pc[p] = fill(Inf, nsig[L[p]], nsig[R[p]]); pn[p] = fill("", nsig[L[p]], nsig[R[p]])
  else
   pc[p] = zeros(0, 0); pn[p] = fill("", 0, 0)
  end
 end
 for (nm, p, l, r) in zrec
  (1 <= p <= P) || continue
  c = get(objc, nm, 0.0)
  if c < zcheapc[p]; zcheapc[p] = c; zcheap[p] = nm; end
  validp[p] || continue
  M = pc[p]
  (l >= 0 && r >= 0 && l + 1 <= size(M, 1) && r + 1 <= size(M, 2)) || continue
  if c < M[l+1, r+1]; M[l+1, r+1] = c; pn[p][l+1, r+1] = nm; end
 end
 inc = [Tuple{Int,Bool}[] for _ in 1:S]
 for p in 1:P
  validp[p] || continue
  push!(inc[L[p]], (p, true)); push!(inc[R[p]], (p, false))
 end
 function sitecost(x, i, a)
  local e = ycost[i][a]
  local c = 0
  local v
  for (p, isl) in inc[i]
   v = isl ? pc[p][a, x[R[p]]] : pc[p][x[L[p]], a]
   if isinf(v); c += 1; else; e += v; end
  end
  return c, e
 end
 function total(x)
  local e = 0.0
  local c = 0
  local v
  for i in 1:S; e += ycost[i][x[i]]; end
  for p in 1:P
   validp[p] || continue
   v = pc[p][x[L[p]], x[R[p]]]
   if isinf(v); c += 1; else; e += v; end
  end
  return c, e
 end
 function repair(xin::Vector{Int}, deadline::Float64)
  local x = copy(xin)
  local nconf, bestx, bestc, tabu, tenure, maxit, it, mark, bi, ba, bdc, bde, c0, e0, c, e, dc, de, dummy
  nconf, dummy = total(x)
  bestx = copy(x); bestc = nconf
  nconf == 0 && return bestx, 0
  tabu = zeros(Int, S)
  tenure = max(2, min(10, S ÷ 3))
  maxit = 100 * S + 2000
  it = 0
  mark = falses(S)
  while nconf > 0 && it < maxit
   it += 1
   if it % 20 == 0 && time() > deadline; break; end
   fill!(mark, false)
   for p in 1:P
    validp[p] || continue
    if isinf(pc[p][x[L[p]], x[R[p]]]); mark[L[p]] = true; mark[R[p]] = true; end
   end
   bi = 0; ba = 0; bdc = typemax(Int); bde = Inf
   for i in 1:S
    mark[i] || continue
    c0, e0 = sitecost(x, i, x[i])
    for a in 1:nsig[i]
     (a == x[i] || !isfinite(ycost[i][a])) && continue
     c, e = sitecost(x, i, a)
     dc = c - c0
     if tabu[i] > it && !(nconf + dc < bestc); continue; end
     de = e - e0
     if dc < bdc || (dc == bdc && de < bde)
      bdc = dc; bde = de; bi = i; ba = a
     end
    end
   end
   if bi == 0
    fill!(tabu, 0); continue
   end
   x[bi] = ba; nconf += bdc
   tabu[bi] = it + tenure + (it % 3)
   if nconf < bestc; bestc = nconf; bestx = copy(x); end
  end
  return bestx, bestc
 end
 function dfs_fill(score, deadline)
  local order, pos, vals, x, ptr, depth, nodes, i, a, ok, j, v
  order = sort(collect(1:S), by = q -> (-length(inc[q]), q))
  pos = zeros(Int, S)
  for (k, q) in enumerate(order); pos[q] = k; end
  vals = [sort([b for b in 1:nsig[q] if isfinite(ycost[q][b])], by = b -> (-score[q][b], ycost[q][b])) for q in 1:S]
  x = ones(Int, S)
  ptr = zeros(Int, S)
  depth = 1; nodes = 0
  while depth >= 1 && depth <= S
   i = order[depth]
   ptr[depth] += 1
   if ptr[depth] > length(vals[i]); ptr[depth] = 0; depth -= 1; continue; end
   a = vals[i][ptr[depth]]
   ok = true
   for (p, isl) in inc[i]
    j = isl ? R[p] : L[p]
    pos[j] < depth || continue
    v = isl ? pc[p][a, x[j]] : pc[p][x[j], a]
    if isinf(v); ok = false; break; end
   end
   nodes += 1
   if nodes % 1000 == 0 && time() > deadline; return nothing; end
   if ok; x[i] = a; depth += 1; end
  end
  return depth > S ? x : nothing
 end
 function build(x)
  local vals = Dict{String,Float64}()
  local nm
  for q in vnames; vals[q] = 0.0; end
  for i in 1:S
   nm = yname[i][x[i]]
   nm != "" && (vals[nm] = 1.0)
   haskey(sidx, i) && (vals[sidx[i]] = Float64(x[i] - 1))
  end
  for p in 1:P
   if validp[p]
    nm = pn[p][x[L[p]], x[R[p]]]
    if nm != ""; vals[nm] = 1.0; elseif zcheap[p] != ""; vals[zcheap[p]] = 1.0; end
   elseif zcheap[p] != ""
    vals[zcheap[p]] = 1.0
   end
  end
  return vals
 end
 score = [zeros(nsig[i]) for i in 1:S]
 agg = get(raw_data, "aggregate_primal", nothing)
 if agg isa AbstractDict
  av = get(agg, "variables", nothing)
  if av isa AbstractDict
   for (k, v) in av
    t = get(ymap, string(k), nothing)
    t === nothing && continue
    score[t[1]][t[2]] += tofloat(v)
   end
  end
 end
 its = get(raw_data, "iterates", nothing)
 nit = 0
 if its isa AbstractVector
  nvalid = count(q -> q isa AbstractDict && get(q, "variables", nothing) isa AbstractDict, its)
  if nvalid > 0
   for itr in its
    itr isa AbstractDict || continue
    d = get(itr, "variables", nothing)
    d isa AbstractDict || continue
    nit += 1
    for (k, v) in d
     t = get(ymap, string(k), nothing)
     t === nothing && continue
     tofloat(v) > 0.5 && (score[t[1]][t[2]] += 1.0 / nvalid)
    end
   end
  end
 end
 rv = get(raw_data, "variables", nothing)
 if rv isa AbstractDict
  for (k, v) in rv
   t = get(ymap, string(k), nothing)
   t === nothing && continue
   tofloat(v) > 0.5 && (score[t[1]][t[2]] += 0.5)
  end
 end
 x0 = ones(Int, S)
 for i in 1:S
  ba0 = 0; bs0 = -Inf; bc0 = Inf
  for a in 1:nsig[i]
   isfinite(ycost[i][a]) || continue
   sv = score[i][a]
   if sv > bs0 + 1e-12 || (abs(sv - bs0) <= 1e-12 && ycost[i][a] < bc0)
    ba0 = a; bs0 = sv; bc0 = ycost[i][a]
   end
  end
  x0[i] = ba0 == 0 ? 1 : ba0
 end
 xr, cr = repair(x0, t0 + max(0.3, 0.15 * budget))
 used_dfs = false
 if cr > 0
  xd = dfs_fill(score, t0 + max(0.5, 0.35 * budget))
  if xd !== nothing; xr = xd; cr = 0; used_dfs = true; end
 end
 outvals = build(xr)
 cc, ee = total(xr)
 diag = Dict{String,Any}("conflicts" => cc, "energy" => (isfinite(ee) ? ee : -1.0), "used_dfs" => used_dfs, "n_sites" => S, "n_pairs" => P, "n_iterates" => nit)
 return Dict{String,Any}("method" => "agent_generated", "variables" => outvals, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 t0 = time()
 budget = 20.0
 try
  budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
 catch
 end
 deadline = t0 + max(0.05, 0.75 * budget - 0.5)
 fsin = Dict{String,Float64}()
 for (k, v) in feasible_solution; fsin[string(k)] = Float64(v); end
 noimp = Dict{String,Any}("method" => "agent_generated", "variables" => fsin, "diagnostics" => Dict{String,Any}("improved" => false))
 model = lr.original.model
 vnames = lr.original.variable_names
 tofloat(v) = v isa Number ? Float64(v) : 0.0
 objc = Dict{String,Float64}()
 for (v, c) in objective_function(model).terms
  nm = name(v); objc[nm] = get(objc, nm, 0.0) + Float64(c)
 end
 yrec = Tuple{String,Int,Int}[]; zrec = Tuple{String,Int,Int,Int}[]; sidx = Dict{Int,String}()
 for nm in vnames
  parts = split(nm, "_")
  if length(parts) == 3 && parts[1] == "y"
   i = tryparse(Int, parts[2]); a = tryparse(Int, parts[3])
   (i === nothing || a === nothing) && continue
   push!(yrec, (nm, i, a))
  elseif length(parts) == 4 && parts[1] == "z"
   p = tryparse(Int, parts[2]); l = tryparse(Int, parts[3]); r = tryparse(Int, parts[4])
   (p === nothing || l === nothing || r === nothing) && continue
   push!(zrec, (nm, p, l, r))
  elseif length(parts) == 2 && parts[1] == "s"
   i = tryparse(Int, parts[2])
   i === nothing || (sidx[i] = nm)
  end
 end
 S = 0
 for t in yrec; S = max(S, t[2]); end
 for k in keys(sidx); S = max(S, k); end
 S == 0 && return noimp
 nsig = ones(Int, S)
 for t in yrec; nsig[t[2]] = max(nsig[t[2]], t[3] + 1); end
 ycost = [fill(Inf, nsig[i]) for i in 1:S]
 yname = [fill("", nsig[i]) for i in 1:S]
 ymap = Dict{String,Tuple{Int,Int}}()
 for (nm, i, a) in yrec
  (i >= 1 && a >= 0) || continue
  c = get(objc, nm, 0.0)
  ymap[nm] = (i, a + 1)
  if c < ycost[i][a+1]; ycost[i][a+1] = c; yname[i][a+1] = nm; end
 end
 P = 0
 for t in zrec; P = max(P, t[2]); end
 L = zeros(Int, P); R = zeros(Int, P)
 for (F, Sset) in list_of_constraint_types(model)
  F == AffExpr || continue
  for cref in all_constraints(model, F, Sset)
   cn = name(cref)
   isc4 = startswith(cn, "c4_"); isc5 = startswith(cn, "c5_")
   (isc4 || isc5) || continue
   p = tryparse(Int, cn[4:end])
   p === nothing && continue
   (1 <= p <= P) || continue
   f = constraint_object(cref).func
   for (v, c) in f.terms
    vn = name(v)
    if startswith(vn, "s_") && c != 0
     i = tryparse(Int, vn[3:end])
     (i === nothing || i < 1 || i > S) && continue
     if isc4; L[p] = i; else; R[p] = i; end
    end
   end
  end
 end
 validp = [L[p] >= 1 && R[p] >= 1 && L[p] != R[p] for p in 1:P]
 all(validp) || return noimp
 pc = Vector{Matrix{Float64}}(undef, P); pn = Vector{Matrix{String}}(undef, P)
 for p in 1:P
  pc[p] = fill(Inf, nsig[L[p]], nsig[R[p]]); pn[p] = fill("", nsig[L[p]], nsig[R[p]])
 end
 for (nm, p, l, r) in zrec
  (1 <= p <= P) || continue
  c = get(objc, nm, 0.0)
  M = pc[p]
  (l >= 0 && r >= 0 && l + 1 <= size(M, 1) && r + 1 <= size(M, 2)) || continue
  if c < M[l+1, r+1]; M[l+1, r+1] = c; pn[p][l+1, r+1] = nm; end
 end
 for p in 1:P
  any(isfinite, pc[p]) || return noimp
 end
 inc = [Tuple{Int,Bool}[] for _ in 1:S]
 for p in 1:P
  push!(inc[L[p]], (p, true)); push!(inc[R[p]], (p, false))
 end
 function sitecost(x, i, a)
  local e = ycost[i][a]
  local c = 0
  local v
  for (p, isl) in inc[i]
   v = isl ? pc[p][a, x[R[p]]] : pc[p][x[L[p]], a]
   if isinf(v); c += 1; else; e += v; end
  end
  return c, e
 end
 function total(x)
  local e = 0.0
  local c = 0
  local v
  for i in 1:S; e += ycost[i][x[i]]; end
  for p in 1:P
   v = pc[p][x[L[p]], x[R[p]]]
   if isinf(v); c += 1; else; e += v; end
  end
  return c, e
 end
 function repair(xin::Vector{Int}, dl::Float64)
  local x = copy(xin)
  local nconf, bestx, bestc, tabu, tenure, maxit, it, mark, bi, ba, bdc, bde, c0, e0, c, e, dc, de, dummy
  nconf, dummy = total(x)
  bestx = copy(x); bestc = nconf
  nconf == 0 && return bestx, 0
  tabu = zeros(Int, S)
  tenure = max(2, min(10, S ÷ 3))
  maxit = 100 * S + 2000
  it = 0
  mark = falses(S)
  while nconf > 0 && it < maxit
   it += 1
   if it % 20 == 0 && time() > dl; break; end
   fill!(mark, false)
   for p in 1:P
    if isinf(pc[p][x[L[p]], x[R[p]]]); mark[L[p]] = true; mark[R[p]] = true; end
   end
   bi = 0; ba = 0; bdc = typemax(Int); bde = Inf
   for i in 1:S
    mark[i] || continue
    c0, e0 = sitecost(x, i, x[i])
    for a in 1:nsig[i]
     (a == x[i] || !isfinite(ycost[i][a])) && continue
     c, e = sitecost(x, i, a)
     dc = c - c0
     if tabu[i] > it && !(nconf + dc < bestc); continue; end
     de = e - e0
     if dc < bdc || (dc == bdc && de < bde)
      bdc = dc; bde = de; bi = i; ba = a
     end
    end
   end
   if bi == 0
    fill!(tabu, 0); continue
   end
   x[bi] = ba; nconf += bdc
   tabu[bi] = it + tenure + (it % 3)
   if nconf < bestc; bestc = nconf; bestx = copy(x); end
  end
  return bestx, bestc
 end
 function local_search!(x::Vector{Int}, dl::Float64)
  local improved, c0, e0, ba, be, c, e, between, Ei, Ej, curv, bt, bai, bbj, t, o
  improved = true
  while improved
   time() > dl && return
   improved = false
   for i in 1:S
    c0, e0 = sitecost(x, i, x[i])
    c0 == 0 || continue
    ba = x[i]; be = e0
    for a in 1:nsig[i]
     (a == x[i] || !isfinite(ycost[i][a])) && continue
     c, e = sitecost(x, i, a)
     c == 0 || continue
     if e < be - 1e-9; be = e; ba = a; end
    end
    if ba != x[i]; x[i] = ba; improved = true; end
   end
   improved && continue
   for i in 1:S-1
    time() > dl && return
    for j in i+1:S
     between = Tuple{Int,Bool}[]
     for (p, isl) in inc[i]
      o = isl ? R[p] : L[p]
      o == j && push!(between, (p, isl))
     end
     isempty(between) && continue
     Ei = fill(Inf, nsig[i]); Ej = fill(Inf, nsig[j])
     for a in 1:nsig[i]
      isfinite(ycost[i][a]) || continue
      e = ycost[i][a]
      for (p, isl) in inc[i]
       o = isl ? R[p] : L[p]
       o == j && continue
       e += isl ? pc[p][a, x[R[p]]] : pc[p][x[L[p]], a]
      end
      Ei[a] = e
     end
     for b in 1:nsig[j]
      isfinite(ycost[j][b]) || continue
      e = ycost[j][b]
      for (p, isl) in inc[j]
       o = isl ? R[p] : L[p]
       o == i && continue
       e += isl ? pc[p][b, x[R[p]]] : pc[p][x[L[p]], b]
      end
      Ej[b] = e
     end
     curv = Ei[x[i]] + Ej[x[j]]
     for (p, il) in between
      curv += il ? pc[p][x[i], x[j]] : pc[p][x[j], x[i]]
     end
     bt = curv; bai = x[i]; bbj = x[j]
     for a in 1:nsig[i]
      isfinite(Ei[a]) || continue
      for b in 1:nsig[j]
       isfinite(Ej[b]) || continue
       t = Ei[a] + Ej[b]
       for (p, il) in between
        t += il ? pc[p][a, b] : pc[p][b, a]
       end
       if t < bt - 1e-9; bt = t; bai = a; bbj = b; end
      end
     end
     if bai != x[i] || bbj != x[j]
      x[i] = bai; x[j] = bbj; improved = true
     end
    end
   end
  end
 end
 function build(x)
  local vals = Dict{String,Float64}()
  local nm
  for q in vnames; vals[q] = 0.0; end
  for i in 1:S
   nm = yname[i][x[i]]
   nm != "" && (vals[nm] = 1.0)
   haskey(sidx, i) && (vals[sidx[i]] = Float64(x[i] - 1))
  end
  for p in 1:P
   nm = pn[p][x[L[p]], x[R[p]]]
   nm != "" && (vals[nm] = 1.0)
  end
  return vals
 end
 inobj = 0.0
 for (k, v) in fsin; inobj += get(objc, k, 0.0) * v; end
 score = [zeros(nsig[i]) for i in 1:S]
 agg = get(raw_data, "aggregate_primal", nothing)
 if agg isa AbstractDict
  av = get(agg, "variables", nothing)
  if av isa AbstractDict
   for (k, v) in av
    t = get(ymap, string(k), nothing)
    t === nothing && continue
    score[t[1]][t[2]] += tofloat(v)
   end
  end
 end
 itdicts = Any[]
 its = get(raw_data, "iterates", nothing)
 if its isa AbstractVector
  for itr in its
   itr isa AbstractDict || continue
   d = get(itr, "variables", nothing)
   d isa AbstractDict || continue
   push!(itdicts, d)
  end
 end
 nv = length(itdicts)
 for d in itdicts
  for (k, v) in d
   t = get(ymap, string(k), nothing)
   t === nothing && continue
   tofloat(v) > 0.5 && (score[t[1]][t[2]] += 1.0 / nv)
  end
 end
 rv = get(raw_data, "variables", nothing)
 if rv isa AbstractDict
  for (k, v) in rv
   t = get(ymap, string(k), nothing)
   t === nothing && continue
   tofloat(v) > 0.5 && (score[t[1]][t[2]] += 0.5)
  end
 end
 rank = [sort([a for a in 1:nsig[i] if isfinite(ycost[i][a])], by = a -> (-score[i][a], ycost[i][a])) for i in 1:S]
 any(isempty, rank) && return noimp
 xarg = [rank[i][1] for i in 1:S]
 function seed_from(d)
  local x = zeros(Int, S)
  local t
  for (k, v) in d
   t = get(ymap, string(k), nothing)
   t === nothing && continue
   if tofloat(v) > 0.5 && isfinite(ycost[t[1]][t[2]]); x[t[1]] = t[2]; end
  end
  for i in 1:S; x[i] == 0 && (x[i] = xarg[i]); end
  return x
 end
 xs = zeros(Int, S)
 for (k, v) in fsin
  t = get(ymap, k, nothing)
  t === nothing && continue
  v > 0.5 && (xs[t[1]] = t[2])
 end
 for i in 1:S
  if xs[i] == 0 || !isfinite(ycost[i][xs[i]])
   sv = haskey(sidx, i) ? round(Int, get(fsin, sidx[i], -1.0)) + 1 : 0
   xs[i] = (1 <= sv <= nsig[i] && isfinite(ycost[i][sv])) ? sv : xarg[i]
  end
 end
 cs0, _ = total(xs)
 if cs0 > 0
  xs, cs0 = repair(xs, deadline)
 end
 bestsol = copy(xs); bestene = Inf; bestok = false
 if cs0 == 0
  local_search!(bestsol, deadline)
  cc1, ee1 = total(bestsol)
  if cc1 == 0; bestene = ee1; bestok = true; end
 end
 seeds = Vector{Vector{Int}}()
 seen = Set{Vector{Int}}()
 push!(seeds, copy(xarg)); push!(seen, copy(xarg))
 if rv isa AbstractDict
  sx = seed_from(rv)
  if !(sx in seen); push!(seeds, sx); push!(seen, sx); end
 end
 for k in nv:-1:1
  sx = seed_from(itdicts[k])
  if !(sx in seen); push!(seeds, sx); push!(seen, sx); end
 end
 seed_dl = t0 + 0.45 * (deadline - t0)
 nseeds = 0
 for sx in seeds
  time() > seed_dl && break
  xr, cr = repair(sx, seed_dl)
  cr == 0 || continue
  nseeds += 1
  local_search!(xr, deadline)
  cc2, ee2 = total(xr)
  if cc2 == 0 && ee2 < bestene - 1e-9
   bestsol = copy(xr); bestene = ee2; bestok = true
  end
 end
 rng = Ref{UInt64}(0x2545F4914F6CDD1D)
 function rnd(n::Int)
  rng[] = rng[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
  return Int((rng[] >> 33) % UInt64(max(n, 1))) + 1
 end
 npert = 0
 if bestok
  cursol = copy(bestsol); curene = bestene; stall = 0
  while time() < deadline
   npert += 1
   xn = copy(cursol)
   kk = min(S, 1 + rnd(max(2, S ÷ 4)))
   for _ in 1:kk
    ii = rnd(S)
    opts = rank[ii]
    if rnd(2) == 1
     xn[ii] = opts[rnd(min(3, length(opts)))]
    else
     xn[ii] = opts[rnd(length(opts))]
    end
   end
   xr, cr = repair(xn, deadline)
   if cr != 0
    stall += 1
    continue
   end
   local_search!(xr, deadline)
   cc3, ee3 = total(xr)
   if cc3 == 0 && ee3 < curene - 1e-9; cursol = copy(xr); curene = ee3; end
   if cc3 == 0 && ee3 < bestene - 1e-9
    bestsol = copy(xr); bestene = ee3; stall = 0
   else
    stall += 1
   end
   if stall > 30; cursol = copy(bestsol); curene = bestene; stall = 0; end
  end
 end
 if bestok && bestene < inobj - 1e-6
  cc4, _ = total(bestsol)
  if cc4 == 0
   diag = Dict{String,Any}("improved" => true, "energy" => bestene, "input_obj" => inobj, "seeds" => nseeds, "perturb_iters" => npert)
   return Dict{String,Any}("method" => "agent_generated", "variables" => build(bestsol), "diagnostics" => diag)
  end
 end
 return noimp
end