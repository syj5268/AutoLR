function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t0 = time()
  budget = 30.0
  try
    budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  catch
    budget = 30.0
  end
  deadline = t0 + max(0.3, 0.25 * budget)
  orig = lr.original
  model = orig.model
  vnames = [String(s) for s in orig.variable_names]
  nv = length(vnames)
  pos = Dict{String,Int}()
  for j in 1:nv
    pos[vnames[j]] = j
  end
  ismax = orig.objective_sense == :Max
  gain = zeros(nv)
  try
    of = objective_function(model)
    for (vr, c) in of.terms
      j = get(pos, name(vr), 0)
      j > 0 && (gain[j] += ismax ? Float64(c) : -Float64(c))
    end
  catch
  end
  forbid = falses(nv)
  for vr in all_variables(model)
    j = get(pos, name(vr), 0)
    j == 0 && continue
    if is_fixed(vr)
      fix_value(vr) < 0.5 && (forbid[j] = true)
    elseif has_upper_bound(vr)
      upper_bound(vr) < 0.5 && (forbid[j] = true)
    end
  end
  typ = zeros(Int, nv); vk = zeros(Int, nv); vv = zeros(Int, nv); vh = zeros(Int, nv); vi = zeros(Int, nv); va = zeros(Int, nv)
  for j in 1:nv
    parts = split(vnames[j], '_')
    if length(parts) == 4 && parts[1] == "x"
      nums = [tryparse(Int, parts[q]) for q in 2:4]
      any(z -> z === nothing, nums) && continue
      typ[j] = 1; vk[j] = nums[1]; vv[j] = nums[2]; vh[j] = nums[3]
    elseif length(parts) == 6 && parts[1] == "y"
      nums = [tryparse(Int, parts[q]) for q in 2:6]
      any(z -> z === nothing, nums) && continue
      typ[j] = 2; vk[j] = nums[1]; vv[j] = nums[2]; vh[j] = nums[3]; vi[j] = nums[4]; va[j] = nums[5]
    end
  end
  K = maximum(vk; init=0); V = maximum(vv; init=0); H = maximum(vh; init=0); I = maximum(vi; init=0)
  slotset = [Int[] for _ in 1:V]
  for j in 1:nv
    typ[j] == 2 && push!(slotset[vv[j]], va[j])
  end
  slots = [sort(unique(s)) for s in slotset]
  P = max(1, maximum(length.(slots); init=0))
  slotpos = [Dict{Int,Int}(slots[v][p] => p for p in eachindex(slots[v])) for v in 1:V]
  xarr = zeros(Int, K, V, H)
  yarr = zeros(Int, K, V, H, max(I, 1), P)
  for j in 1:nv
    if typ[j] == 1
      xarr[vk[j], vv[j], vh[j]] = j
    elseif typ[j] == 2
      yarr[vk[j], vv[j], vh[j], vi[j], slotpos[vv[j]][va[j]]] = j
    end
  end
  rowviol(sg, r, a) = sg == 1 ? max(0.0, r - a) : (sg == -1 ? max(0.0, a - r) : abs(a - r))
  rterms = Vector{Vector{Tuple{Int,Float64}}}(); rsense = Int[]; rrhs = Float64[]
  for (F, S) in list_of_constraint_types(model)
    F <: GenericAffExpr || continue
    for cref in all_constraints(model, F, S)
      co = constraint_object(cref); f = co.func; st = co.set
      sg = 0; r = 0.0
      if st isa MOI.EqualTo
        sg = 0; r = Float64(st.value)
      elseif st isa MOI.LessThan
        sg = -1; r = Float64(st.upper)
      elseif st isa MOI.GreaterThan
        sg = 1; r = Float64(st.lower)
      else
        continue
      end
      r -= Float64(f.constant)
      tl = Tuple{Int,Float64}[]
      for (vr, c) in f.terms
        j = get(pos, name(vr), 0)
        (j > 0 && c != 0) && push!(tl, (j, Float64(c)))
      end
      push!(rterms, tl); push!(rsense, sg); push!(rrhs, r)
    end
  end
  nr = length(rterms)
  nxf = zeros(Int, K)
  for k in 1:K, v in 1:V, h in 1:H
    xarr[k, v, h] > 0 && (nxf[k] += 1)
  end
  gidx = Int[]
  for q in 1:nr
    tl = rterms[q]
    isempty(tl) && continue
    if length(tl) == 1
      rowviol(rsense[q], rrhs[q], tl[1][2]) > 1e-9 && (forbid[tl[1][1]] = true)
      continue
    end
    j1 = tl[1][1]
    if rsense[q] == 0 && abs(rrhs[q] - 1) < 1e-9 && all(t -> typ[t[1]] == 1 && vk[t[1]] == vk[j1] && t[2] == 1.0, tl) && length(tl) == nxf[vk[j1]]
      continue
    end
    xs = [t for t in tl if typ[t[1]] == 1]
    if rsense[q] == -1 && abs(rrhs[q]) < 1e-9 && length(xs) == 1 && xs[1][2] < 0
      xj = xs[1][1]
      ys = [t for t in tl if typ[t[1]] != 1]
      if all(t -> typ[t[1]] == 2 && t[2] > 0 && t[2] <= -xs[1][2] + 1e-12 && vk[t[1]] == vk[xj] && vv[t[1]] == vv[xj] && vh[t[1]] == vh[xj] && va[t[1]] == va[ys[1][1]], ys)
        continue
      end
    end
    push!(gidx, q)
  end
  G = length(gidx)
  gsense = rsense[gidx]; grhs = rrhs[gidx]
  gcoef = [Tuple{Int,Float64}[] for _ in 1:nv]
  xonly = falses(G)
  for g in 1:G
    q = gidx[g]
    xonly[g] = all(t -> typ[t[1]] == 1, rterms[q])
    for (j, c) in rterms[q]
      push!(gcoef[j], (g, c))
    end
  end
  function addv!(a, j, s)
    for (g, c) in gcoef[j]
      a[g] += s * c
    end
    nothing
  end
  function vio(a)
    t = 0.0
    for g in 1:G
      t += rowviol(gsense[g], grhs[g], a[g])
    end
    t
  end
  function xviol(a)
    t = 0.0
    for g in 1:G
      xonly[g] && (t += rowviol(gsense[g], grhs[g], a[g]))
    end
    t
  end
  xok(a) = xviol(a) <= 1e-7
  function floorapply!(a, k, v, h, sv, s)
    pr = 0.0
    xj = xarr[k, v, h]
    if xj > 0
      addv!(a, xj, s); pr += gain[xj]
    end
    for p in eachindex(sv)
      i = sv[p]
      i == 0 && continue
      yj = yarr[k, v, h, i, p]
      yj == 0 && continue
      addv!(a, yj, s); pr += gain[yj]
    end
    pr
  end
  function evalst(fv, fh, sec)
    a = zeros(G); pr = 0.0
    for k in 1:K
      pr += floorapply!(a, k, fv[k], fh[k], sec[k], 1.0)
    end
    a, pr
  end
  function bestsec(k, v, h, p)
    bi = 0; bg = 1e-12
    for i in 1:I
      yj = yarr[k, v, h, i, p]
      (yj == 0 || forbid[yj]) && continue
      if gain[yj] > bg
        bg = gain[yj]; bi = i
      end
    end
    bi
  end
  function yrepair!(ks, vs, hs, svs, a, tlim)
    tmp = zeros(G)
    V0 = vio(a)
    nsl = 0
    for q in eachindex(ks)
      nsl += length(svs[q])
    end
    dp = 0.0
    it = 0
    while V0 > 1e-7 && it < 6 * nsl + 10 && time() < tlim
      it += 1
      bq = 0; bp = 0; bi = -1; bkey = -Inf; bdg = 0.0
      for q in eachindex(ks)
        k = ks[q]; v = vs[q]; h = hs[q]; sv = svs[q]
        for p in eachindex(sv)
          cur = sv[p]
          cj = cur == 0 ? 0 : yarr[k, v, h, cur, p]
          for ni in 0:I
            ni == cur && continue
            nj = 0
            if ni > 0
              nj = yarr[k, v, h, ni, p]
              (nj == 0 || forbid[nj]) && continue
            end
            copyto!(tmp, a)
            dg = 0.0
            if cj > 0
              addv!(tmp, cj, -1.0); dg -= gain[cj]
            end
            if nj > 0
              addv!(tmp, nj, 1.0); dg += gain[nj]
            end
            red = V0 - vio(tmp)
            red > 1e-9 || continue
            key = red / (max(-dg, 0.0) + 1.0) + 1e-12 * dg
            if key > bkey
              bkey = key; bq = q; bp = p; bi = ni; bdg = dg
            end
          end
        end
      end
      bi < 0 && break
      kk = ks[bq]; v2 = vs[bq]; h2 = hs[bq]
      cur2 = svs[bq][bp]
      if cur2 > 0 && yarr[kk, v2, h2, cur2, bp] > 0
        addv!(a, yarr[kk, v2, h2, cur2, bp], -1.0)
      end
      bi > 0 && addv!(a, yarr[kk, v2, h2, bi, bp], 1.0)
      svs[bq][bp] = bi
      dp += bdg
      V0 = vio(a)
    end
    (V0 <= 1e-7, dp)
  end
  function tovals(fv, fh, sec)
    vals = zeros(nv)
    for k in 1:K
      xj = xarr[k, fv[k], fh[k]]
      xj > 0 && (vals[xj] = 1.0)
      for p in eachindex(sec[k])
        i = sec[k][p]
        i == 0 && continue
        yj = yarr[k, fv[k], fh[k], i, p]
        yj > 0 && (vals[yj] = 1.0)
      end
    end
    vals
  end
  function fullcheck(vals)
    for q in 1:nr
      s = 0.0
      for (j, c) in rterms[q]
        s += c * vals[j]
      end
      rowviol(rsense[q], rrhs[q], s) > 1e-6 && return false
    end
    true
  end
  function extract(vals)
    fv = zeros(Int, K); fh = zeros(Int, K); sec = Vector{Vector{Int}}(undef, K)
    for k in 1:K
      bv = 0; bh = 0; bval = -Inf
      for v in 1:V, h in 1:H
        xj = xarr[k, v, h]
        xj == 0 && continue
        if vals[xj] > bval + 1e-12
          bval = vals[xj]; bv = v; bh = h
        end
      end
      bv == 0 && return nothing
      fv[k] = bv; fh[k] = bh
      sv = zeros(Int, length(slots[bv]))
      thr = max(0.5 * bval, 1e-6)
      for p in eachindex(sv)
        bi = 0; bb = 0.0
        for i in 1:I
          yj = yarr[k, bv, bh, i, p]
          yj == 0 && continue
          if vals[yj] > bb + 1e-12
            bb = vals[yj]; bi = i
          end
        end
        (bi > 0 && bb >= thr - 1e-9) && (sv[p] = bi)
      end
      sec[k] = sv
    end
    (fv, fh, sec)
  end
  function xrepair!(fv, fh, sec, a)
    tmp = zeros(G)
    for it in 1:(4 * K + 20)
      cx = xviol(a)
      cx <= 1e-7 && return true
      bkey = (-1.0, -Inf, -Inf); bk = 0; bv = 0; bh = 0; bs = Int[]
      for k in 1:K, v in 1:V, h in 1:H
        (v == fv[k] && h == fh[k]) && continue
        xarr[k, v, h] == 0 && continue
        copyto!(tmp, a)
        floorapply!(tmp, k, fv[k], fh[k], sec[k], -1.0)
        ns = zeros(Int, length(slots[v]))
        if v == fv[k]
          for p in eachindex(ns)
            i = sec[k][p]
            i == 0 && continue
            yj = yarr[k, v, h, i, p]
            ns[p] = (yj > 0 && !forbid[yj]) ? i : bestsec(k, v, h, p)
          end
        end
        pr = floorapply!(tmp, k, v, h, ns, 1.0)
        red = cx - xviol(tmp)
        red > 1e-9 || continue
        key = (v == fv[k] ? 1.0 : 0.0, red, pr)
        if key > bkey
          bkey = key; bk = k; bv = v; bh = h; bs = ns
        end
      end
      bk == 0 && return false
      floorapply!(a, bk, fv[bk], fh[bk], sec[bk], -1.0)
      fv[bk] = bv; fh[bk] = bh; sec[bk] = bs
      floorapply!(a, bk, bv, bh, bs, 1.0)
    end
    xviol(a) <= 1e-7
  end
  function process(st)
    fv, fh, sec = st
    for k in 1:K
      sv = sec[k]
      for p in eachindex(sv)
        i = sv[p]
        i == 0 && continue
        yj = yarr[k, fv[k], fh[k], i, p]
        if yj == 0 || forbid[yj]
          sv[p] = bestsec(k, fv[k], fh[k], p)
        end
      end
    end
    a, _ = evalst(fv, fh, sec)
    if !xok(a)
      xrepair!(fv, fh, sec, a) || return nothing
    end
    ok, _ = yrepair!(collect(1:K), fv, fh, sec, a, deadline + 0.1 * budget)
    if !ok
      for k in 1:K
        fill!(sec[k], 0)
      end
    end
    a2, pr = evalst(fv, fh, sec)
    vio(a2) <= 1e-7 || return nothing
    (fv, fh, sec, pr)
  end
  function vals_from(d)
    d isa AbstractDict || return nothing
    vals = zeros(nv)
    for (n, x) in d
      j = get(pos, string(n), 0)
      j == 0 && continue
      xv = 0.0
      try
        xv = Float64(x)
      catch
        xv = 0.0
      end
      vals[j] = xv
    end
    vals
  end
  seen = Set{UInt}()
  results = Any[]
  function consider(vals, src)
    vals === nothing && return nothing
    st = extract(vals)
    st === nothing && return nothing
    hk = hash((st[1], st[2], st[3]))
    hk in seen && return nothing
    push!(seen, hk)
    r = process(st)
    r === nothing && return nothing
    push!(results, (r[4], r[1], r[2], r[3], src))
    nothing
  end
  pool0 = nothing
  rv = get(raw_data, "variables", nothing)
  if rv !== nothing
    pool0 = vals_from(rv)
    consider(pool0, "current")
  end
  ag = get(raw_data, "aggregate_primal", nothing)
  if ag isa AbstractDict
    consider(vals_from(get(ag, "variables", nothing)), "aggregate")
  end
  its = get(raw_data, "iterates", nothing)
  itlist = its isa AbstractVector ? its : Any[]
  for idx in length(itlist):-1:1
    time() > deadline && break
    it = itlist[idx]
    it isa AbstractDict || continue
    consider(vals_from(get(it, "variables", nothing)), "iterate")
  end
  if isempty(results)
    base = pool0 === nothing ? nothing : extract(pool0)
    if base === nothing
      fv = zeros(Int, K); fh = zeros(Int, K)
      for k in 1:K
        done = false
        for v in 1:V, h in 1:H
          if !done && xarr[k, v, h] > 0
            fv[k] = v; fh[k] = h; done = true
          end
        end
      end
      base = (fv, fh, [zeros(Int, length(slots[fv[k]])) for k in 1:K])
    end
    bfv, bfh, bsec = base
    for k in 1:K
      fill!(bsec[k], 0)
    end
    a, _ = evalst(bfv, bfh, bsec)
    xok(a) || xrepair!(bfv, bfh, bsec, a)
    push!(results, (0.0, bfv, bfh, bsec, "fallback"))
  end
  sort!(results, by = r -> -r[1])
  chosen = nothing
  for r in results
    vals = tovals(r[2], r[3], r[4])
    if fullcheck(vals)
      chosen = (r, vals)
      break
    end
  end
  if chosen === nothing
    r = results[1]
    chosen = (r, tovals(r[2], r[3], r[4]))
  end
  out = Dict{String,Float64}()
  for j in 1:nv
    out[vnames[j]] = chosen[2][j]
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("n_feasible_candidates" => length(results), "source" => string(chosen[1][5]), "obj" => Float64(chosen[1][1]), "global_rows" => G))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t0 = time()
  budget = 20.0
  try
    budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
  catch
    budget = 20.0
  end
  deadline = t0 + max(0.05, 0.78 * budget - 0.3)
  orig = lr.original
  model = orig.model
  vnames = [String(s) for s in orig.variable_names]
  nv = length(vnames)
  fsd = Dict{String,Float64}()
  for (n, x) in feasible_solution
    fsd[string(n)] = Float64(x)
  end
  for j in 1:nv
    haskey(fsd, vnames[j]) || (fsd[vnames[j]] = 0.0)
  end
  fallback() = Dict{String,Any}("method" => "agent_generated", "variables" => fsd, "diagnostics" => Dict{String,Any}("improved" => false))
  pos = Dict{String,Int}()
  for j in 1:nv
    pos[vnames[j]] = j
  end
  ismax = orig.objective_sense == :Max
  gain = zeros(nv)
  try
    of = objective_function(model)
    for (vr, c) in of.terms
      j = get(pos, name(vr), 0)
      j > 0 && (gain[j] += ismax ? Float64(c) : -Float64(c))
    end
  catch
  end
  forbid = falses(nv)
  for vr in all_variables(model)
    j = get(pos, name(vr), 0)
    j == 0 && continue
    if is_fixed(vr)
      fix_value(vr) < 0.5 && (forbid[j] = true)
    elseif has_upper_bound(vr)
      upper_bound(vr) < 0.5 && (forbid[j] = true)
    end
  end
  typ = zeros(Int, nv); vk = zeros(Int, nv); vv = zeros(Int, nv); vh = zeros(Int, nv); vi = zeros(Int, nv); va = zeros(Int, nv)
  for j in 1:nv
    parts = split(vnames[j], '_')
    if length(parts) == 4 && parts[1] == "x"
      nums = [tryparse(Int, parts[q]) for q in 2:4]
      any(z -> z === nothing, nums) && continue
      typ[j] = 1; vk[j] = nums[1]; vv[j] = nums[2]; vh[j] = nums[3]
    elseif length(parts) == 6 && parts[1] == "y"
      nums = [tryparse(Int, parts[q]) for q in 2:6]
      any(z -> z === nothing, nums) && continue
      typ[j] = 2; vk[j] = nums[1]; vv[j] = nums[2]; vh[j] = nums[3]; vi[j] = nums[4]; va[j] = nums[5]
    end
  end
  K = maximum(vk; init=0); V = maximum(vv; init=0); H = maximum(vh; init=0); I = maximum(vi; init=0)
  (K == 0 || V == 0 || H == 0) && return fallback()
  slotset = [Int[] for _ in 1:V]
  for j in 1:nv
    typ[j] == 2 && push!(slotset[vv[j]], va[j])
  end
  slots = [sort(unique(s)) for s in slotset]
  P = max(1, maximum(length.(slots); init=0))
  slotpos = [Dict{Int,Int}(slots[v][p] => p for p in eachindex(slots[v])) for v in 1:V]
  xarr = zeros(Int, K, V, H)
  yarr = zeros(Int, K, V, H, max(I, 1), P)
  for j in 1:nv
    if typ[j] == 1
      xarr[vk[j], vv[j], vh[j]] = j
    elseif typ[j] == 2
      yarr[vk[j], vv[j], vh[j], vi[j], slotpos[vv[j]][va[j]]] = j
    end
  end
  rowviol(sg, r, a) = sg == 1 ? max(0.0, r - a) : (sg == -1 ? max(0.0, a - r) : abs(a - r))
  rterms = Vector{Vector{Tuple{Int,Float64}}}(); rsense = Int[]; rrhs = Float64[]; rnames = String[]
  for (F, S) in list_of_constraint_types(model)
    F <: GenericAffExpr || continue
    for cref in all_constraints(model, F, S)
      co = constraint_object(cref); f = co.func; st = co.set
      sg = 0; r = 0.0
      if st isa MOI.EqualTo
        sg = 0; r = Float64(st.value)
      elseif st isa MOI.LessThan
        sg = -1; r = Float64(st.upper)
      elseif st isa MOI.GreaterThan
        sg = 1; r = Float64(st.lower)
      else
        continue
      end
      r -= Float64(f.constant)
      tl = Tuple{Int,Float64}[]
      for (vr, c) in f.terms
        j = get(pos, name(vr), 0)
        (j > 0 && c != 0) && push!(tl, (j, Float64(c)))
      end
      rn = ""
      try
        rn = String(name(cref))
      catch
        rn = ""
      end
      push!(rterms, tl); push!(rsense, sg); push!(rrhs, r); push!(rnames, rn)
    end
  end
  nr = length(rterms)
  nxf = zeros(Int, K)
  for k in 1:K, v in 1:V, h in 1:H
    xarr[k, v, h] > 0 && (nxf[k] += 1)
  end
  gidx = Int[]
  for q in 1:nr
    tl = rterms[q]
    isempty(tl) && continue
    if length(tl) == 1
      rowviol(rsense[q], rrhs[q], tl[1][2]) > 1e-9 && (forbid[tl[1][1]] = true)
      continue
    end
    j1 = tl[1][1]
    if rsense[q] == 0 && abs(rrhs[q] - 1) < 1e-9 && all(t -> typ[t[1]] == 1 && vk[t[1]] == vk[j1] && t[2] == 1.0, tl) && length(tl) == nxf[vk[j1]]
      continue
    end
    xs = [t for t in tl if typ[t[1]] == 1]
    if rsense[q] == -1 && abs(rrhs[q]) < 1e-9 && length(xs) == 1 && xs[1][2] < 0
      xj = xs[1][1]
      ys = [t for t in tl if typ[t[1]] != 1]
      if all(t -> typ[t[1]] == 2 && t[2] > 0 && t[2] <= -xs[1][2] + 1e-12 && vk[t[1]] == vk[xj] && vv[t[1]] == vv[xj] && vh[t[1]] == vh[xj] && va[t[1]] == va[ys[1][1]], ys)
        continue
      end
    end
    push!(gidx, q)
  end
  G = length(gidx)
  gsense = rsense[gidx]; grhs = rrhs[gidx]
  gcoef = [Tuple{Int,Float64}[] for _ in 1:nv]
  xonly = falses(G)
  for g in 1:G
    q = gidx[g]
    xonly[g] = all(t -> typ[t[1]] == 1, rterms[q])
    for (j, c) in rterms[q]
      push!(gcoef[j], (g, c))
    end
  end
  function addv!(a, j, s)
    for (g, c) in gcoef[j]
      a[g] += s * c
    end
    nothing
  end
  function vio(a)
    t = 0.0
    for g in 1:G
      t += rowviol(gsense[g], grhs[g], a[g])
    end
    t
  end
  function xviol(a)
    t = 0.0
    for g in 1:G
      xonly[g] && (t += rowviol(gsense[g], grhs[g], a[g]))
    end
    t
  end
  xok(a) = xviol(a) <= 1e-7
  function floorapply!(a, k, v, h, sv, s)
    pr = 0.0
    xj = xarr[k, v, h]
    if xj > 0
      addv!(a, xj, s); pr += gain[xj]
    end
    for p in eachindex(sv)
      i = sv[p]
      i == 0 && continue
      yj = yarr[k, v, h, i, p]
      yj == 0 && continue
      addv!(a, yj, s); pr += gain[yj]
    end
    pr
  end
  function evalst(fv, fh, sec)
    a = zeros(G); pr = 0.0
    for k in 1:K
      pr += floorapply!(a, k, fv[k], fh[k], sec[k], 1.0)
    end
    a, pr
  end
  function yrepair!(ks, vs, hs, svs, a, tlim)
    tmp = zeros(G)
    V0 = vio(a)
    nsl = 0
    for q in eachindex(ks)
      nsl += length(svs[q])
    end
    dp = 0.0
    it = 0
    while V0 > 1e-7 && it < 6 * nsl + 10 && time() < tlim
      it += 1
      bq = 0; bp = 0; bi = -1; bkey = -Inf; bdg = 0.0
      for q in eachindex(ks)
        k = ks[q]; v = vs[q]; h = hs[q]; sv = svs[q]
        for p in eachindex(sv)
          cur = sv[p]
          cj = cur == 0 ? 0 : yarr[k, v, h, cur, p]
          for ni in 0:I
            ni == cur && continue
            nj = 0
            if ni > 0
              nj = yarr[k, v, h, ni, p]
              (nj == 0 || forbid[nj]) && continue
            end
            copyto!(tmp, a)
            dg = 0.0
            if cj > 0
              addv!(tmp, cj, -1.0); dg -= gain[cj]
            end
            if nj > 0
              addv!(tmp, nj, 1.0); dg += gain[nj]
            end
            red = V0 - vio(tmp)
            red > 1e-9 || continue
            key = red / (max(-dg, 0.0) + 1.0) + 1e-12 * dg
            if key > bkey
              bkey = key; bq = q; bp = p; bi = ni; bdg = dg
            end
          end
        end
      end
      bi < 0 && break
      kk = ks[bq]; v2 = vs[bq]; h2 = hs[bq]
      cur2 = svs[bq][bp]
      if cur2 > 0 && yarr[kk, v2, h2, cur2, bp] > 0
        addv!(a, yarr[kk, v2, h2, cur2, bp], -1.0)
      end
      bi > 0 && addv!(a, yarr[kk, v2, h2, bi, bp], 1.0)
      svs[bq][bp] = bi
      dp += bdg
      V0 = vio(a)
    end
    (V0 <= 1e-7, dp)
  end
  function greedyadd!(ks, vs, hs, svs, a, cands, tmp)
    V0 = vio(a); dp = 0.0
    for pass in 1:(I + 2)
      added = false
      for c in cands
        q = c[2]; p = c[3]
        svs[q][p] != 0 && continue
        yj = yarr[ks[q], vs[q], hs[q], c[4], p]
        copyto!(tmp, a); addv!(tmp, yj, 1.0)
        V1 = vio(tmp)
        if V1 <= V0 + 1e-9
          copyto!(a, tmp); V0 = V1; svs[q][p] = c[4]; dp += c[1]; added = true
        end
      end
      added || break
    end
    dp
  end
  function tovals(fv, fh, sec)
    vals = zeros(nv)
    for k in 1:K
      xj = xarr[k, fv[k], fh[k]]
      xj > 0 && (vals[xj] = 1.0)
      for p in eachindex(sec[k])
        i = sec[k][p]
        i == 0 && continue
        yj = yarr[k, fv[k], fh[k], i, p]
        yj > 0 && (vals[yj] = 1.0)
      end
    end
    vals
  end
  function fullcheck(vals)
    for q in 1:nr
      s = 0.0
      for (j, c) in rterms[q]
        s += c * vals[j]
      end
      rowviol(rsense[q], rrhs[q], s) > 1e-6 && return false
    end
    true
  end
  function extract(vals)
    fv = zeros(Int, K); fh = zeros(Int, K); sec = Vector{Vector{Int}}(undef, K)
    for k in 1:K
      bv = 0; bh = 0; bval = -Inf
      for v in 1:V, h in 1:H
        xj = xarr[k, v, h]
        xj == 0 && continue
        if vals[xj] > bval + 1e-12
          bval = vals[xj]; bv = v; bh = h
        end
      end
      bv == 0 && return nothing
      fv[k] = bv; fh[k] = bh
      sv = zeros(Int, length(slots[bv]))
      for p in eachindex(sv)
        bi = 0; bb = 0.0
        for i in 1:I
          yj = yarr[k, bv, bh, i, p]
          yj == 0 && continue
          if vals[yj] > bb + 1e-12
            bb = vals[yj]; bi = i
          end
        end
        (bi > 0 && bb >= 0.5) && (sv[p] = bi)
      end
      sec[k] = sv
    end
    (fv, fh, sec)
  end
  fsv = zeros(nv)
  for j in 1:nv
    fsv[j] = fsd[vnames[j]]
  end
  fsobj = sum(gain .* fsv)
  stt = extract(fsv)
  stt === nothing && return fallback()
  fv, fh, sec = stt
  a0, p0 = evalst(fv, fh, sec)
  vio(a0) <= 1e-7 || return fallback()
  act = a0
  prof = Ref(p0)
  ubf = fill(-Inf, K, V, H)
  for k in 1:K, v in 1:V, h in 1:H
    xj = xarr[k, v, h]
    xj == 0 && continue
    u = gain[xj]
    for p in 1:length(slots[v])
      m = 0.0
      for i in 1:I
        yj = yarr[k, v, h, i, p]
        (yj == 0 || forbid[yj]) && continue
        m = max(m, gain[yj])
      end
      u += m
    end
    ubf[k, v, h] = u
  end
  function refill(fl, vs, hs, abase)
    nf = length(fl)
    a = copy(abase); pr = 0.0
    for q in 1:nf
      xj = xarr[fl[q], vs[q], hs[q]]
      xj == 0 && return nothing
      addv!(a, xj, 1.0); pr += gain[xj]
    end
    xok(a) || return nothing
    cands = Tuple{Float64,Int,Int,Int}[]
    for q in 1:nf
      k = fl[q]; v = vs[q]; h = hs[q]
      for p in 1:length(slots[v]), i in 1:I
        yj = yarr[k, v, h, i, p]
        (yj > 0 && !forbid[yj] && gain[yj] > 1e-12) && push!(cands, (gain[yj], q, p, i))
      end
    end
    sort!(cands, by = c -> -c[1])
    tmp = zeros(G)
    bestp = -Inf; bests = nothing; besta = nothing
    for variant in 1:2
      ns = [zeros(Int, length(slots[vs[q]])) for q in 1:nf]
      b = copy(a); pp = pr
      if variant == 2
        for c in cands
          ns[c[2]][c[3]] != 0 && continue
          ns[c[2]][c[3]] = c[4]
          addv!(b, yarr[fl[c[2]], vs[c[2]], hs[c[2]], c[4], c[3]], 1.0)
          pp += c[1]
        end
      else
        pp += greedyadd!(fl, vs, hs, ns, b, cands, tmp)
      end
      if vio(b) > 1e-7
        ok, dp = yrepair!(fl, vs, hs, ns, b, deadline)
        ok || continue
        pp += dp
        pp += greedyadd!(fl, vs, hs, ns, b, cands, tmp)
      end
      if pp > bestp
        bestp = pp; bests = ns; besta = b
      end
    end
    bests === nothing && return nothing
    return (bests, besta, bestp)
  end
  function try_floors(fl)
    nf = length(fl)
    abase = copy(act)
    oldp = 0.0
    for k in fl
      oldp += floorapply!(abase, k, fv[k], fh[k], sec[k], -1.0)
    end
    chs = [Tuple{Int,Int,Float64}[] for _ in 1:nf]
    for q in 1:nf, v in 1:V, h in 1:H
      xarr[fl[q], v, h] > 0 && push!(chs[q], (v, h, ubf[fl[q], v, h]))
    end
    combos = Tuple{Float64,Int,Int}[]
    if nf == 1
      for c in eachindex(chs[1])
        chs[1][c][3] > oldp + 1e-6 && push!(combos, (chs[1][c][3], c, 0))
      end
    else
      for c1 in eachindex(chs[1]), c2 in eachindex(chs[2])
        u = chs[1][c1][3] + chs[2][c2][3]
        u > oldp + 1e-6 && push!(combos, (u, c1, c2))
      end
    end
    sort!(combos, by = c -> -c[1])
    bestp = oldp + 1e-6; best = nothing
    tmpx = zeros(G)
    for cb in combos
      cb[1] <= bestp && break
      time() > deadline && break
      c1 = cb[2]; c2 = cb[3]
      vs = nf == 1 ? [chs[1][c1][1]] : [chs[1][c1][1], chs[2][c2][1]]
      hs = nf == 1 ? [chs[1][c1][2]] : [chs[1][c1][2], chs[2][c2][2]]
      copyto!(tmpx, abase)
      for q in 1:nf
        addv!(tmpx, xarr[fl[q], vs[q], hs[q]], 1.0)
      end
      xok(tmpx) || continue
      r = refill(fl, vs, hs, abase)
      r === nothing && continue
      if r[3] > bestp
        bestp = r[3]; best = (vs, hs, r[1])
      end
    end
    best === nothing && return false
    ofv = copy(fv); ofh = copy(fh); osec = [copy(s) for s in sec]
    for q in 1:nf
      k = fl[q]; fv[k] = best[1][q]; fh[k] = best[2][q]; sec[k] = best[3][q]
    end
    a2, pr2 = evalst(fv, fh, sec)
    if vio(a2) > 1e-7 || pr2 <= prof[] + 1e-9
      for k in 1:K
        fv[k] = ofv[k]; fh[k] = ofh[k]; sec[k] = osec[k]
      end
      return false
    end
    copyto!(act, a2); prof[] = pr2
    true
  end
  function feasd(dvs, m1, m2)
    for g in 1:G
      x = act[g] + dvs[m1][g] + (m2 > 0 ? dvs[m2][g] : 0.0)
      rowviol(gsense[g], grhs[g], x) > 1e-7 && return false
    end
    true
  end
  function rebalance!()
    anyimp = false
    while time() < deadline
      mk = Int[]; mp = Int[]; mi = Int[]; mdg = Float64[]; dvs = Vector{Vector{Float64}}()
      for k in 1:K
        v = fv[k]; h = fh[k]; sv = sec[k]
        for p in eachindex(sv)
          cur = sv[p]
          cj = cur == 0 ? 0 : yarr[k, v, h, cur, p]
          for ni in 0:I
            ni == cur && continue
            nj = 0
            if ni > 0
              nj = yarr[k, v, h, ni, p]
              (nj == 0 || forbid[nj]) && continue
            end
            d = zeros(G); dg = 0.0
            if cj > 0
              addv!(d, cj, -1.0); dg -= gain[cj]
            end
            if nj > 0
              addv!(d, nj, 1.0); dg += gain[nj]
            end
            push!(mk, k); push!(mp, p); push!(mi, ni); push!(mdg, dg); push!(dvs, d)
          end
        end
      end
      M = length(mk)
      b1 = 0; b2 = 0; bd = 1e-6
      for m in 1:M
        if mdg[m] > bd && feasd(dvs, m, 0)
          b1 = m; bd = mdg[m]
        end
      end
      if b1 == 0
        ord = sortperm(mdg, rev = true)
        for m1 in ord
          mdg[m1] <= 1e-6 && break
          time() > deadline && break
          for m2 in 1:M
            (mk[m2] == mk[m1] && mp[m2] == mp[m1]) && continue
            s = mdg[m1] + mdg[m2]
            s > bd || continue
            if feasd(dvs, m1, m2)
              b1 = m1; b2 = m2; bd = s
            end
          end
          b1 > 0 && break
        end
      end
      b1 == 0 && break
      osec = [copy(s) for s in sec]
      sec[mk[b1]][mp[b1]] = mi[b1]
      b2 > 0 && (sec[mk[b2]][mp[b2]] = mi[b2])
      a2, pr2 = evalst(fv, fh, sec)
      if vio(a2) > 1e-7 || pr2 <= prof[] + 1e-9
        for k in 1:K
          sec[k] = osec[k]
        end
        break
      end
      copyto!(act, a2); prof[] = pr2; anyimp = true
    end
    anyimp
  end
  function ppa(k)
    pr = 0.0; c = 0
    for p in eachindex(sec[k])
      i = sec[k][p]
      i == 0 && continue
      yj = yarr[k, fv[k], fh[k], i, p]
      yj == 0 && continue
      pr += gain[yj]; c += 1
    end
    pr / max(c, 1)
  end
  nimpR = Ref(0); roundsR = Ref(0)
  function localopt!()
    while time() < deadline
      roundsR[] += 1
      imp = false
      order = sort(collect(1:K), by = k -> ppa(k))
      for k in order
        time() >= deadline && break
        if try_floors([k])
          imp = true; nimpR[] += 1
        end
      end
      rebalance!() && (imp = true)
      if K >= 2 && time() < deadline
        prs = Tuple{Float64,Int,Int}[]
        for k1 in 1:K-1, k2 in k1+1:K
          push!(prs, (ppa(k1) + ppa(k2), k1, k2))
        end
        sort!(prs)
        for pq in prs
          time() >= deadline && break
          if try_floors([pq[2], pq[3]])
            imp = true; nimpR[] += 1
          end
        end
        rebalance!() && (imp = true)
      end
      imp || break
    end
    nothing
  end
  yrows = [g for g in 1:G if !xonly[g]]
  rsc = ones(G)
  Lam = 1.0
  for j in 1:nv
    typ[j] == 2 && !forbid[j] && (Lam = max(Lam, gain[j]))
    for (g, c) in gcoef[j]
      rsc[g] = max(rsc[g], abs(c))
    end
  end
  lamLR = zeros(G)
  try
    rd = lr.relaxed_data
    dvv = get(raw_data, "dual_variables", nothing)
    if dvv isa AbstractVector && length(dvv) == length(rd)
      dmap = Dict{String,Float64}()
      for q in eachindex(rd)
        dmap[string(rd[q].name)] = abs(Float64(dvv[q]))
      end
      for g in 1:G
        lamLR[g] = get(dmap, rnames[gidx[g]], 0.0)
      end
    end
  catch
    fill!(lamLR, 0.0)
  end
  function xfeas(fvv, fhv)
    a = zeros(G)
    for k in 1:K
      xj = xarr[k, fvv[k], fhv[k]]
      xj == 0 && return false
      addv!(a, xj, 1.0)
    end
    xok(a)
  end
  function globalfill(fvv, fhv, lam0, iters)
    a = zeros(G); pr = 0.0
    for k in 1:K
      xj = xarr[k, fvv[k], fhv[k]]
      xj == 0 && return nothing
      addv!(a, xj, 1.0); pr += gain[xj]
    end
    xok(a) || return nothing
    ks = collect(1:K)
    cands = Tuple{Float64,Int,Int,Int}[]
    for k in 1:K
      v = fvv[k]; h = fhv[k]
      for p in 1:length(slots[v]), i in 1:I
        yj = yarr[k, v, h, i, p]
        (yj > 0 && !forbid[yj] && gain[yj] > 1e-12) && push!(cands, (gain[yj], k, p, i))
      end
    end
    sort!(cands, by = c -> -c[1])
    lam = copy(lam0)
    tmp = zeros(G)
    d = zeros(G)
    bestp = -Inf; bests = nothing
    th = 0.6
    for it in 1:iters
      time() > deadline && break
      ns = [zeros(Int, length(slots[fvv[k]])) for k in 1:K]
      b = copy(a); pp = pr
      for k in 1:K
        v = fvv[k]; h = fhv[k]
        for p in eachindex(ns[k])
          bi = 0; bsc = 0.0
          for i in 1:I
            yj = yarr[k, v, h, i, p]
            (yj == 0 || forbid[yj]) && continue
            s = gain[yj]
            for (g, c) in gcoef[yj]
              xonly[g] && continue
              s += gsense[g] == -1 ? -lam[g] * c : lam[g] * c
            end
            if s > bsc + 1e-12
              bsc = s; bi = i
            end
          end
          if bi > 0
            yj = yarr[k, v, h, bi, p]
            ns[k][p] = bi; addv!(b, yj, 1.0); pp += gain[yj]
          end
        end
      end
      fill!(d, 0.0)
      for g in yrows
        d[g] = gsense[g] == -1 ? b[g] - grhs[g] : grhs[g] - b[g]
      end
      ok = true
      if vio(b) > 1e-7
        ok, dp = yrepair!(ks, fvv, fhv, ns, b, deadline)
        ok && (pp += dp)
      end
      if ok
        pp += greedyadd!(ks, fvv, fhv, ns, b, cands, tmp)
        if pp > bestp + 1e-9
          bestp = pp; bests = [copy(s) for s in ns]
        end
      end
      for g in yrows
        nl = lam[g] + th * Lam / rsc[g] * d[g] / (abs(d[g]) + rsc[g])
        lam[g] = gsense[g] == 0 ? nl : max(0.0, nl)
      end
      th *= 0.88
    end
    bests === nothing && return nothing
    (bests, bestp)
  end
  snap() = (copy(fv), copy(fh), [copy(s) for s in sec], copy(act), prof[])
  function restore!(s)
    copyto!(fv, s[1]); copyto!(fh, s[2])
    for k in 1:K
      sec[k] = copy(s[3][k])
    end
    copyto!(act, s[4]); prof[] = s[5]
    nothing
  end
  function adoptfill!(lam0, iters)
    r = globalfill(fv, fh, lam0, iters)
    r === nothing && return false
    a2, pr2 = evalst(fv, fh, r[1])
    vio(a2) <= 1e-7 || return false
    for k in 1:K
      sec[k] = r[1][k]
    end
    copyto!(act, a2); prof[] = pr2
    true
  end
  bestR = Ref{Any}(nothing)
  nkick = Ref(0); nkimp = Ref(0)
  try
    localopt!()
    bestR[] = snap()
    for lam0 in (zeros(G), lamLR)
      time() > deadline && break
      if adoptfill!(lam0, 40)
        localopt!()
        prof[] > bestR[][5] + 1e-9 && (bestR[] = snap())
      end
      restore!(bestR[])
    end
    idx = 0
    while time() < deadline
      bs = bestR[]
      alts = Tuple{Float64,Int,Int,Int}[]
      for k in 1:K, v in 1:V, h in 1:H
        xarr[k, v, h] == 0 && continue
        (v == fv[k] && h == fh[k]) && continue
        push!(alts, (ubf[k, fv[k], fh[k]] - ubf[k, v, h], k, v, h))
      end
      isempty(alts) && break
      sort!(alts)
      na = length(alts)
      idx += 1
      ch = Tuple{Int,Int,Int}[]
      if idx <= na
        push!(ch, (alts[idx][2], alts[idx][3], alts[idx][4]))
      else
        L = min(na, 80)
        m = idx - na
        b = 2
        while div(b * (b - 1), 2) < m
          b += 1
        end
        b > L && break
        a = m - div((b - 1) * (b - 2), 2)
        alts[a][2] == alts[b][2] && continue
        push!(ch, (alts[a][2], alts[a][3], alts[a][4]))
        push!(ch, (alts[b][2], alts[b][3], alts[b][4]))
      end
      nkick[] += 1
      for c in ch
        fv[c[1]] = c[2]; fh[c[1]] = c[3]; sec[c[1]] = zeros(Int, length(slots[c[2]]))
      end
      if !xfeas(fv, fh)
        okx = false
        for k2 in 1:K
          okx && break
          any(c -> c[1] == k2, ch) && continue
          oh = fh[k2]
          for h2 in 1:H
            (h2 == oh || xarr[k2, fv[k2], h2] == 0) && continue
            fh[k2] = h2
            if xfeas(fv, fh)
              okx = true
              break
            end
          end
          okx || (fh[k2] = oh)
        end
        if !okx
          restore!(bs)
          continue
        end
      end
      if !adoptfill!(lamLR, 25)
        restore!(bs)
        continue
      end
      localopt!()
      if prof[] > bs[5] + 1e-9
        bestR[] = snap(); nkimp[] += 1; idx = 0
      else
        restore!(bs)
      end
    end
  catch
  end
  bestR[] !== nothing && restore!(bestR[])
  vals = tovals(fv, fh, sec)
  newobj = sum(gain .* vals)
  if newobj > fsobj + 1e-9 && fullcheck(vals)
    out = Dict{String,Float64}()
    for j in 1:nv
      out[vnames[j]] = vals[j]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("improved" => true, "rounds" => roundsR[], "n_lns_improvements" => nimpR[], "kicks" => nkick[], "kick_improvements" => nkimp[], "start_obj" => fsobj, "obj" => newobj))
  end
  return fallback()
end