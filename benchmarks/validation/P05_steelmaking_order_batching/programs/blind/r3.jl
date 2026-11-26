function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t0 = time()
  budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  m = lr.original.model
  sg = lr.original.objective_sense == :Max ? -1.0 : 1.0
  allv = all_variables(m)
  nv = length(allv)
  vnm = String[name(v) for v in allv]
  vidx = Dict{VariableRef,Int}()
  for k in 1:nv
    vidx[allv[k]] = k
  end
  kind = zeros(Int, nv); vi = zeros(Int, nv); vj = zeros(Int, nv)
  for k in 1:nv
    parts = split(vnm[k], '_')
    if length(parts) == 3 && (parts[1] == "x" || parts[1] == "z")
      p1 = tryparse(Int, parts[2]); p2 = tryparse(Int, parts[3])
      if p1 !== nothing && p2 !== nothing
        kind[k] = parts[1] == "x" ? 1 : 2
        vi[k] = p1; vj[k] = p2
      end
    elseif length(parts) == 2 && parts[1] == "y"
      p3 = tryparse(Int, parts[2])
      if p3 !== nothing
        kind[k] = 3; vj[k] = p3
      end
    end
  end
  nO = maximum([vi[k] for k in 1:nv if kind[k] == 1]; init=0)
  nL = maximum([vj[k] for k in 1:nv if kind[k] != 0]; init=0)
  aI = Int[]; aJ = Int[]; axk = Int[]
  arcof = Dict{Tuple{Int,Int},Int}()
  for k in 1:nv
    if kind[k] == 1
      push!(aI, vi[k]); push!(aJ, vj[k]); push!(axk, k)
      arcof[(vi[k], vj[k])] = length(aI)
    end
  end
  nA = length(aI)
  azk = zeros(Int, nA)
  for k in 1:nv
    if kind[k] == 2
      aa = get(arcof, (vi[k], vj[k]), 0)
      aa > 0 && (azk[aa] = k)
    end
  end
  arcofv = zeros(Int, nv)
  for aa in 1:nA; arcofv[axk[aa]] = aa; end
  yk = zeros(Int, nL)
  for k in 1:nv; kind[k] == 3 && (yk[vj[k]] = k); end
  objf = objective_function(m, AffExpr)
  vcoef = zeros(nv)
  for (v, cf) in objf.terms; vcoef[vidx[v]] += cf; end
  Kraw = objf.constant
  Kc = sg * Kraw
  g = [-sg * vcoef[axk[aa]] for aa in 1:nA]
  qT = [yk[j] > 0 ? sg * vcoef[yk[j]] : 0.0 for j in 1:nL]
  arcub = [has_upper_bound(allv[axk[aa]]) ? upper_bound(allv[axk[aa]]) : Inf for aa in 1:nA]
  wmn = zeros(nA); wmx = fill(1e12, nA); Tj = zeros(nL); ordcap = fill(Inf, nO); Pv = [0]
  for (F, S) in list_of_constraint_types(m)
    F == AffExpr || continue
    ss = string(S)
    sen = occursin("LessThan", ss) ? 1 : (occursin("GreaterThan", ss) ? -1 : (occursin("EqualTo", ss) ? 0 : 2))
    sen == 2 && continue
    for cr in all_constraints(m, F, S)
      co = constraint_object(cr)
      sgn = sen == -1 ? -1.0 : 1.0
      rhs = sgn * normalized_rhs(cr)
      nx = 0; nz = 0; ny = 0; cx = 0.0; cz = 0.0; cy = 0.0; kx = 0; ky = 0; od = -1; same = true; ntm = 0
      for (v, cf) in co.func.terms
        kk = vidx[v]; tk = kind[kk]; c1 = sgn * cf; ntm += 1
        if tk == 1
          nx += 1; cx = c1; kx = kk
          if od == -1
            od = vi[kk]
          elseif od != vi[kk]
            same = false
          end
        elseif tk == 2
          nz += 1; cz = c1
        elseif tk == 3
          ny += 1; cy = c1; ky = kk
        end
      end
      nx + nz + ny == ntm || continue
      if sen != 0 && nx == 1 && nz == 1 && ny == 0
        aa = arcofv[kx]
        if cx > 0 && cz < 0
          wmx[aa] = min(wmx[aa], -cz / cx)
        elseif cx < 0 && cz > 0
          wmn[aa] = max(wmn[aa], cz / (-cx))
        end
      elseif sen != 0 && ny == 1 && nz == 0 && cy < 0
        Tj[vj[ky]] = (nx > 0 && cx > 0) ? -cy / cx : -cy
      elseif sen == 0 && ny >= 1 && nx == 0 && nz == 0 && cy != 0
        Pv[1] = round(Int, rhs / cy)
      elseif sen != 0 && nx >= 1 && ny == 0 && nz == 0 && same && cx > 0
        if nx == 1
          aa = arcofv[kx]; arcub[aa] = min(arcub[aa], rhs / cx)
        else
          ordcap[od] = min(ordcap[od], rhs / cx)
        end
      end
    end
  end
  P = Pv[1]
  ord_arcs = [Int[] for _ in 1:nO]; lot_arcs = [Int[] for _ in 1:nL]
  for aa in 1:nA; push!(ord_arcs[aI[aa]], aa); push!(lot_arcs[aJ[aa]], aa); end
  for i in 1:nO
    if !isfinite(ordcap[i])
      mx = 0.0
      for aa in ord_arcs[i]; mx = max(mx, isfinite(arcub[aa]) ? arcub[aa] : 1e9); end
      ordcap[i] = mx
    end
  end
  ubE = [max(0.0, min(isfinite(arcub[aa]) ? arcub[aa] : 1e9, ordcap[aI[aa]])) for aa in 1:nA]
  oasc = [sort(copy(ord_arcs[i]), by = aa -> g[aa]) for i in 1:nO]
  gdesc = sort([aa for aa in 1:nA if g[aa] > 1e-12], by = aa -> -g[aa])
  function snap(a::Int, v::Float64)
    v <= 1e-9 && return 0.0
    local lo = wmn[a]; local hi = wmx[a]
    v < lo - 1e-9 && return 0.0
    local zz = ceil(v / hi - 1e-12)
    zz < 1.0 && (zz = 1.0)
    zz * lo <= v + 1e-9 && return v
    return zz - 1.0 >= 1.0 ? (zz - 1.0) * hi : 0.0
  end
  function zval(a::Int, v::Float64)
    v <= 1e-12 && return 0.0
    local zz = ceil(v / wmx[a] - 1e-12)
    return max(zz, 1.0)
  end
  function verify(xv::Vector{Float64}, yv::Vector{Int})
    sum(yv) == P || return false
    local lo2 = zeros(nL); local se2 = zeros(nO)
    for aa in 1:nA
      local v = xv[aa]
      (v < -1e-9 || v > arcub[aa] + 1e-7) && return false
      local zz = zval(aa, v)
      (zz * wmn[aa] > v + 1e-6 || v > zz * wmx[aa] + 1e-6) && return false
      lo2[aJ[aa]] += v; se2[aI[aa]] += v
    end
    for j in 1:nL
      (yv[j] < 0 || lo2[j] > Tj[j] * yv[j] + 1e-6) && return false
      (yk[j] == 0 && yv[j] != 0) && return false
    end
    for i in 1:nO; se2[i] > ordcap[i] + 1e-6 && return false; end
    return true
  end
  rr = zeros(nA); sl = [Int[] for _ in 1:nL]; ptr = ones(Int, nL); usd = zeros(nL); nm = zeros(nL)
  function chargeval(j::Int, commit::Bool, xL_::Vector{Float64})
    local capr = Tj[j]; local val = 0.0; local pp = ptr[j]; local uu = usd[j]; local lst = sl[j]
    while capr > 1e-12 && pp <= length(lst)
      local aa = lst[pp]; local w = ubE[aa] - uu; local tk = min(w, capr)
      val += tk * rr[aa]; capr -= tk
      commit && (xL_[aa] += tk)
      if tk >= w - 1e-12
        pp += 1; uu = 0.0
      else
        uu += tk
      end
    end
    if commit
      ptr[j] = pp; usd[j] = uu
    end
    return val - qT[j]
  end
  function lagr!(lm::Vector{Float64}, yL_::Vector{Int}, xL_::Vector{Float64})
    fill!(xL_, 0.0); fill!(yL_, 0)
    for aa in 1:nA; rr[aa] = g[aa] - lm[aI[aa]]; end
    for j in 1:nL
      local lst = sl[j]; empty!(lst)
      for aa in lot_arcs[j]; rr[aa] > 1e-12 && push!(lst, aa); end
      sort!(lst, by = aa -> -rr[aa])
      ptr[j] = 1; usd[j] = 0.0
      nm[j] = yk[j] > 0 ? chargeval(j, false, xL_) : -Inf
    end
    local tot2 = 0.0
    for _ in 1:P
      local bj = 0; local bv = -Inf
      for j in 1:nL
        if nm[j] > bv
          bv = nm[j]; bj = j
        end
      end
      bj == 0 && break
      chargeval(bj, true, xL_); yL_[bj] += 1; tot2 += bv
      nm[bj] = chargeval(bj, false, xL_)
    end
    local Lv = Kc - tot2
    for i in 1:nO; lm[i] > 0 && (Lv -= lm[i] * ordcap[i]); end
    return Lv
  end
  ld = zeros(nL); sv = zeros(nO)
  function repair!(yv::Vector{Int}, xr_::Vector{Float64}, fromL::Bool, xL_::Vector{Float64})
    if fromL
      copyto!(xr_, xL_)
    else
      fill!(xr_, 0.0)
    end
    fill!(ld, 0.0); fill!(sv, 0.0)
    for aa in 1:nA
      if xr_[aa] > 0
        ld[aJ[aa]] += xr_[aa]; sv[aI[aa]] += xr_[aa]
      end
    end
    for i in 1:nO
      local ex = sv[i] - ordcap[i]
      if ex > 1e-9
        for aa in oasc[i]
          ex <= 1e-12 && break
          xr_[aa] <= 0 && continue
          local r2 = min(xr_[aa], ex)
          xr_[aa] -= r2; ld[aJ[aa]] -= r2; sv[i] -= r2; ex -= r2
        end
      end
    end
    for aa in 1:nA
      if xr_[aa] > 0
        local nv2 = snap(aa, xr_[aa]); local d2 = xr_[aa] - nv2
        if d2 != 0.0
          xr_[aa] = nv2; ld[aJ[aa]] -= d2; sv[aI[aa]] -= d2
        end
      elseif xr_[aa] < 0
        xr_[aa] = 0.0
      end
    end
    for aa in gdesc
      local i2 = aI[aa]; local j2 = aJ[aa]
      local d3 = min(ordcap[i2] - sv[i2], Tj[j2] * yv[j2] - ld[j2], ubE[aa] - xr_[aa])
      if d3 > 1e-9
        local nv3 = snap(aa, xr_[aa] + d3)
        if nv3 > xr_[aa] + 1e-12
          local dd3 = nv3 - xr_[aa]
          xr_[aa] = nv3; ld[j2] += dd3; sv[i2] += dd3
        end
      end
    end
    local cc = Kc
    for j in 1:nL; cc += qT[j] * yv[j]; end
    for aa in 1:nA; cc -= g[aa] * xr_[aa]; end
    return cc
  end
  yb = zeros(Int, nL); xb = zeros(nA)
  jf = 0; bq = Inf
  for j in 1:nL
    if yk[j] > 0 && qT[j] < bq
      bq = qT[j]; jf = j
    end
  end
  jf > 0 && (yb[jf] = P)
  yfb = copy(yb)
  bestc = Kc + (jf > 0 ? qT[jf] * P : 0.0)
  lam = zeros(nO); yL = zeros(Int, nL); xL = zeros(nA); xr = zeros(nA); sub = zeros(nO)
  tdead = t0 + 0.35 * budget
  theta = 2.0; bestLB = -Inf; noimp = 0; it = 0
  while P > 0 && it < 4000 && (time() < tdead || (it == 0 && time() < t0 + 0.7 * budget))
    it += 1
    Lv = lagr!(lam, yL, xL)
    if Lv > bestLB + 1e-9 * max(1.0, abs(Lv))
      bestLB = Lv; noimp = 0
    else
      noimp += 1
      if noimp >= 20
        theta *= 0.5; noimp = 0
      end
    end
    if sum(yL) == P
      for mode in (true, false)
        c = repair!(yL, xr, mode, xL)
        if c < bestc - 1e-9
          bestc = c; copyto!(xb, xr); copyto!(yb, yL)
        end
      end
    end
    fill!(sub, 0.0)
    for aa in 1:nA; xL[aa] > 0 && (sub[aI[aa]] += xL[aa]); end
    nrm = 0.0
    for i in 1:nO
      sub[i] -= ordcap[i]
      (lam[i] <= 0.0 && sub[i] < 0.0) && (sub[i] = 0.0)
      nrm += sub[i]^2
    end
    nrm < 1e-12 && break
    gp = max(bestc - Lv, 1e-6 * max(1.0, abs(bestc)))
    st = theta * gp / nrm
    for i in 1:nO; lam[i] = max(0.0, lam[i] + st * sub[i]); end
    theta < 1e-4 && break
  end
  if !verify(xb, yb)
    fill!(xb, 0.0); copyto!(yb, yfb)
    bestc = Kc + (jf > 0 ? qT[jf] * P : 0.0)
  end
  vals = Dict{String,Float64}()
  for k in 1:nv
    if kind[k] == 0
      lbv = has_lower_bound(allv[k]) ? lower_bound(allv[k]) : 0.0
      ubv = has_upper_bound(allv[k]) ? upper_bound(allv[k]) : Inf
      vals[vnm[k]] = clamp(0.0, lbv, ubv)
    else
      vals[vnm[k]] = 0.0
    end
  end
  for aa in 1:nA
    xv = min(max(xb[aa], 0.0), arcub[aa])
    vals[vnm[axk[aa]]] = xv
    azk[aa] > 0 && (vals[vnm[azk[aa]]] = zval(aa, xv))
  end
  for j in 1:nL; yk[j] > 0 && (vals[vnm[yk[j]]] = Float64(yb[j])); end
  for nm_ in lr.original.variable_names
    haskey(vals, nm_) || (vals[nm_] = 0.0)
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => vals,
    "diagnostics" => Dict{String,Any}("iters" => it, "cost" => bestc, "best_lb" => (isfinite(bestLB) ? bestLB : 0.0)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t0 = time()
  budget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
  deadline = t0 + budget - max(1.0, 0.08 * budget)
  fs = feasible_solution
  inputres = Dict{String,Any}("method" => "agent_generated",
    "variables" => Dict{String,Float64}(string(kq) => Float64(vq) for (kq, vq) in fs),
    "diagnostics" => Dict{String,Any}("note" => "input_returned"))
  m = lr.original.model
  sg = lr.original.objective_sense == :Max ? -1.0 : 1.0
  allv = all_variables(m)
  nv = length(allv)
  vnm = String[name(v) for v in allv]
  vidx = Dict{VariableRef,Int}()
  for k in 1:nv
    vidx[allv[k]] = k
  end
  kind = zeros(Int, nv); vi = zeros(Int, nv); vj = zeros(Int, nv)
  for k in 1:nv
    parts = split(vnm[k], '_')
    if length(parts) == 3 && (parts[1] == "x" || parts[1] == "z")
      p1 = tryparse(Int, parts[2]); p2 = tryparse(Int, parts[3])
      if p1 !== nothing && p2 !== nothing
        kind[k] = parts[1] == "x" ? 1 : 2
        vi[k] = p1; vj[k] = p2
      end
    elseif length(parts) == 2 && parts[1] == "y"
      p3 = tryparse(Int, parts[2])
      if p3 !== nothing
        kind[k] = 3; vj[k] = p3
      end
    end
  end
  nO = maximum([vi[k] for k in 1:nv if kind[k] == 1]; init=0)
  nL = maximum([vj[k] for k in 1:nv if kind[k] != 0]; init=0)
  aI = Int[]; aJ = Int[]; axk = Int[]
  arcof = Dict{Tuple{Int,Int},Int}()
  for k in 1:nv
    if kind[k] == 1
      push!(aI, vi[k]); push!(aJ, vj[k]); push!(axk, k)
      arcof[(vi[k], vj[k])] = length(aI)
    end
  end
  nA = length(aI)
  azk = zeros(Int, nA)
  for k in 1:nv
    if kind[k] == 2
      aa = get(arcof, (vi[k], vj[k]), 0)
      aa > 0 && (azk[aa] = k)
    end
  end
  arcofv = zeros(Int, nv)
  for aa in 1:nA; arcofv[axk[aa]] = aa; end
  yk = zeros(Int, nL)
  for k in 1:nv; kind[k] == 3 && (yk[vj[k]] = k); end
  objf = objective_function(m, AffExpr)
  vcoef = zeros(nv)
  for (v, cf) in objf.terms; vcoef[vidx[v]] += cf; end
  Kraw = objf.constant
  Kc = sg * Kraw
  g = [-sg * vcoef[axk[aa]] for aa in 1:nA]
  qT = [yk[j] > 0 ? sg * vcoef[yk[j]] : 0.0 for j in 1:nL]
  arcub = [has_upper_bound(allv[axk[aa]]) ? upper_bound(allv[axk[aa]]) : Inf for aa in 1:nA]
  wmn = zeros(nA); wmx = fill(1e12, nA); Tj = zeros(nL); ordcap = fill(Inf, nO); Pv = [0]
  for (F, S) in list_of_constraint_types(m)
    F == AffExpr || continue
    ss = string(S)
    sen = occursin("LessThan", ss) ? 1 : (occursin("GreaterThan", ss) ? -1 : (occursin("EqualTo", ss) ? 0 : 2))
    sen == 2 && continue
    for cr in all_constraints(m, F, S)
      co = constraint_object(cr)
      sgn = sen == -1 ? -1.0 : 1.0
      rhs = sgn * normalized_rhs(cr)
      nx = 0; nz = 0; ny = 0; cx = 0.0; cz = 0.0; cy = 0.0; kx = 0; ky = 0; od = -1; same = true; ntm = 0
      for (v, cf) in co.func.terms
        kk = vidx[v]; tk = kind[kk]; c1 = sgn * cf; ntm += 1
        if tk == 1
          nx += 1; cx = c1; kx = kk
          if od == -1
            od = vi[kk]
          elseif od != vi[kk]
            same = false
          end
        elseif tk == 2
          nz += 1; cz = c1
        elseif tk == 3
          ny += 1; cy = c1; ky = kk
        end
      end
      nx + nz + ny == ntm || continue
      if sen != 0 && nx == 1 && nz == 1 && ny == 0
        aa = arcofv[kx]
        if cx > 0 && cz < 0
          wmx[aa] = min(wmx[aa], -cz / cx)
        elseif cx < 0 && cz > 0
          wmn[aa] = max(wmn[aa], cz / (-cx))
        end
      elseif sen != 0 && ny == 1 && nz == 0 && cy < 0
        Tj[vj[ky]] = (nx > 0 && cx > 0) ? -cy / cx : -cy
      elseif sen == 0 && ny >= 1 && nx == 0 && nz == 0 && cy != 0
        Pv[1] = round(Int, rhs / cy)
      elseif sen != 0 && nx >= 1 && ny == 0 && nz == 0 && same && cx > 0
        if nx == 1
          aa = arcofv[kx]; arcub[aa] = min(arcub[aa], rhs / cx)
        else
          ordcap[od] = min(ordcap[od], rhs / cx)
        end
      end
    end
  end
  P = Pv[1]
  ord_arcs = [Int[] for _ in 1:nO]; lot_arcs = [Int[] for _ in 1:nL]
  for aa in 1:nA; push!(ord_arcs[aI[aa]], aa); push!(lot_arcs[aJ[aa]], aa); end
  for i in 1:nO
    if !isfinite(ordcap[i])
      mx = 0.0
      for aa in ord_arcs[i]; mx = max(mx, isfinite(arcub[aa]) ? arcub[aa] : 1e9); end
      ordcap[i] = mx
    end
  end
  ubE = [max(0.0, min(isfinite(arcub[aa]) ? arcub[aa] : 1e9, ordcap[aI[aa]])) for aa in 1:nA]
  lDesc = [sort([aa for aa in lot_arcs[j] if g[aa] > 1e-12], by = aa -> -g[aa]) for j in 1:nL]
  lAsc = [sort(copy(lot_arcs[j]), by = aa -> g[aa]) for j in 1:nL]
  oDesc = [sort(copy(ord_arcs[i]), by = aa -> -g[aa]) for i in 1:nO]
  oAsc = [sort(copy(ord_arcs[i]), by = aa -> g[aa]) for i in 1:nO]
  function snap(a::Int, v::Float64)
    v <= 1e-9 && return 0.0
    local lo = wmn[a]; local hi = wmx[a]
    v < lo - 1e-9 && return 0.0
    local zz = ceil(v / hi - 1e-12)
    zz < 1.0 && (zz = 1.0)
    zz * lo <= v + 1e-9 && return v
    return zz - 1.0 >= 1.0 ? (zz - 1.0) * hi : 0.0
  end
  function zval(a::Int, v::Float64)
    v <= 1e-12 && return 0.0
    local zz = ceil(v / wmx[a] - 1e-12)
    return max(zz, 1.0)
  end
  function verify(xv::Vector{Float64}, yv::Vector{Int})
    sum(yv) == P || return false
    local lo2 = zeros(nL); local se2 = zeros(nO)
    for aa in 1:nA
      local v = xv[aa]
      (v < -1e-9 || v > arcub[aa] + 1e-7) && return false
      local zz = zval(aa, v)
      (zz * wmn[aa] > v + 1e-6 || v > zz * wmx[aa] + 1e-6) && return false
      lo2[aJ[aa]] += v; se2[aI[aa]] += v
    end
    for j in 1:nL
      (yv[j] < 0 || lo2[j] > Tj[j] * yv[j] + 1e-6) && return false
      (yk[j] == 0 && yv[j] != 0) && return false
    end
    for i in 1:nO; se2[i] > ordcap[i] + 1e-6 && return false; end
    return true
  end
  rr = zeros(nA); sl = [Int[] for _ in 1:nL]; ptr = ones(Int, nL); usd = zeros(nL); nm = zeros(nL)
  function chargeval(j::Int, commit::Bool, xL_::Vector{Float64})
    local capr = Tj[j]; local val = 0.0; local pp = ptr[j]; local uu = usd[j]; local lst = sl[j]
    while capr > 1e-12 && pp <= length(lst)
      local aa = lst[pp]; local w = ubE[aa] - uu; local tk = min(w, capr)
      val += tk * rr[aa]; capr -= tk
      commit && (xL_[aa] += tk)
      if tk >= w - 1e-12
        pp += 1; uu = 0.0
      else
        uu += tk
      end
    end
    if commit
      ptr[j] = pp; usd[j] = uu
    end
    return val - qT[j]
  end
  function lagr!(lm::Vector{Float64}, yL_::Vector{Int}, xL_::Vector{Float64})
    fill!(xL_, 0.0); fill!(yL_, 0)
    for aa in 1:nA; rr[aa] = g[aa] - lm[aI[aa]]; end
    for j in 1:nL
      local lst = sl[j]; empty!(lst)
      for aa in lot_arcs[j]; rr[aa] > 1e-12 && push!(lst, aa); end
      sort!(lst, by = aa -> -rr[aa])
      ptr[j] = 1; usd[j] = 0.0
      nm[j] = yk[j] > 0 ? chargeval(j, false, xL_) : -Inf
    end
    local tot2 = 0.0
    for _ in 1:P
      local bj = 0; local bv = -Inf
      for j in 1:nL
        if nm[j] > bv
          bv = nm[j]; bj = j
        end
      end
      bj == 0 && break
      chargeval(bj, true, xL_); yL_[bj] += 1; tot2 += bv
      nm[bj] = chargeval(bj, false, xL_)
    end
    local Lv = Kc - tot2
    for i in 1:nO; lm[i] > 0 && (Lv -= lm[i] * ordcap[i]); end
    return Lv
  end
  x = zeros(nA); y = zeros(Int, nL)
  for aa in 1:nA; x[aa] = Float64(get(fs, vnm[axk[aa]], 0.0)); end
  for j in 1:nL; yk[j] > 0 && (y[j] = round(Int, Float64(get(fs, vnm[yk[j]], 0.0)))); end
  load = zeros(nL); served = zeros(nO)
  for aa in 1:nA; load[aJ[aa]] += x[aa]; served[aI[aa]] += x[aa]; end
  cost = [Kc]
  for j in 1:nL; cost[1] += qT[j] * y[j]; end
  for aa in 1:nA; cost[1] -= g[aa] * x[aa]; end
  cost_in = cost[1]
  (time() > deadline || P <= 0) && return inputres
  lam = zeros(nO); lamB = zeros(nO); yL = zeros(Int, nL); xL = zeros(nA); sub = zeros(nO)
  tl = min(deadline, t0 + min(0.08 * budget, 2.0))
  theta = 2.0; bestLB = -Inf; noimp = 0; itl = 0
  while itl < 400 && (itl == 0 || time() < tl)
    itl += 1
    Lv = lagr!(lam, yL, xL)
    if Lv > bestLB + 1e-9 * max(1.0, abs(Lv))
      bestLB = Lv; noimp = 0; copyto!(lamB, lam)
    else
      noimp += 1
      if noimp >= 20
        theta *= 0.5; noimp = 0
      end
    end
    fill!(sub, 0.0)
    for aa in 1:nA; xL[aa] > 0 && (sub[aI[aa]] += xL[aa]); end
    nrm = 0.0
    for i in 1:nO
      sub[i] -= ordcap[i]
      (lam[i] <= 0.0 && sub[i] < 0.0) && (sub[i] = 0.0)
      nrm += sub[i]^2
    end
    nrm < 1e-12 && break
    gp = max(cost[1] - Lv, 1e-6 * max(1.0, abs(cost[1])))
    st = theta * gp / nrm
    for i in 1:nO; lam[i] = max(0.0, lam[i] + st * sub[i]); end
    theta < 1e-4 && break
  end
  lagr!(lamB, yL, xL)
  logA = Int[]; logV = Float64[]
  function setx!(a::Int, v::Float64)
    push!(logA, a); push!(logV, x[a])
    local dlt = v - x[a]
    x[a] = v; load[aJ[a]] += dlt; served[aI[a]] += dlt; cost[1] -= g[a] * dlt
    nothing
  end
  function sety!(j::Int, v::Int)
    push!(logA, -j); push!(logV, Float64(y[j]))
    cost[1] += qT[j] * (v - y[j]); y[j] = v
    nothing
  end
  function revert!(mk::Int)
    while length(logA) > mk
      local ab = pop!(logA); local ov = pop!(logV)
      if ab > 0
        local dl = ov - x[ab]
        x[ab] = ov; load[aJ[ab]] += dl; served[aI[ab]] += dl; cost[1] -= g[ab] * dl
      else
        local jj = -ab; local oy = round(Int, ov)
        cost[1] += qT[jj] * (oy - y[jj]); y[jj] = oy
      end
    end
    nothing
  end
  function clearlog!()
    empty!(logA); empty!(logV)
    nothing
  end
  slk(j::Int) = Tj[j] * y[j] - load[j]
  remo(i::Int) = ordcap[i] - served[i]
  function insert_best!(i::Int, lim::Float64, excl::Int)
    local tt = 0.0
    for a in oDesc[i]
      g[a] <= 1e-12 && break
      lim - tt <= 1e-9 && break
      remo(i) <= 1e-9 && break
      aJ[a] == excl && continue
      local dd = min(lim - tt, remo(i), slk(aJ[a]), ubE[a] - x[a])
      if dd > 1e-9
        local nv2 = snap(a, x[a] + dd)
        if nv2 > x[a] + 1e-12
          tt += nv2 - x[a]; setx!(a, nv2)
        end
      end
    end
    return tt
  end
  function fill_lot!(j::Int)
    for a in lDesc[j]
      local s2 = slk(j)
      s2 <= 1e-9 && break
      local dd = min(s2, remo(aI[a]), ubE[a] - x[a])
      if dd > 1e-9
        local nv2 = snap(a, x[a] + dd)
        nv2 > x[a] + 1e-12 && setx!(a, nv2)
      end
    end
    nothing
  end
  function shrink_lot!(j::Int, out::Vector{Int})
    for a in lAsc[j]
      local ex = load[j] - Tj[j] * y[j]
      ex <= 1e-9 && break
      x[a] <= 1e-12 && continue
      local nv2 = snap(a, max(0.0, x[a] - ex))
      push!(out, aI[a]); setx!(a, nv2)
    end
    nothing
  end
  function pull!(j::Int, lots2::Vector{Int})
    for c in lDesc[j]
      slk(j) <= 1e-9 && break
      local i = aI[c]
      for a in oAsc[i]
        g[a] >= g[c] - 1e-12 && break
        x[a] <= 1e-12 && continue
        local dd = min(x[a], slk(j), ubE[c] - x[c])
        dd <= 1e-9 && break
        local nvc = snap(c, x[c] + dd)
        local mv = nvc - x[c]
        mv <= 1e-9 && continue
        local nva = snap(a, max(0.0, x[a] - mv))
        local dlt = -g[c] * mv + g[a] * (x[a] - nva)
        if dlt < -1e-9
          setx!(c, nvc); setx!(a, nva); push!(lots2, aJ[a])
        end
      end
    end
    nothing
  end
  function eject_try!(b::Int, a0::Int, a2::Int, dt::Float64)
    local mk = length(logA); local c0 = cost[1]; local k = aJ[b]
    if a2 > 0
      local need = dt - slk(k)
      if need > 1e-9
        setx!(a2, snap(a2, max(0.0, x[a2] - need)))
      end
    end
    local dd = min(dt, slk(k))
    if dd > 1e-9
      local nvb = snap(b, x[b] + dd)
      if nvb > x[b] + 1e-9
        local mv = nvb - x[b]
        setx!(b, nvb)
        if a0 > 0
          setx!(a0, snap(a0, max(0.0, x[a0] - mv)))
          fill_lot!(aJ[a0])
        end
        if a2 > 0
          insert_best!(aI[a2], Inf, k)
        end
      end
    end
    if cost[1] < c0 - 1e-7
      clearlog!()
      return true
    end
    revert!(mk)
    return false
  end
  function eject_pass!()
    for i in 1:nO
      time() > deadline && return nothing
      for b in oDesc[i]
        g[b] <= 1e-12 && break
        local k = aJ[b]
        local room = ubE[b] - x[b]
        room <= 1e-9 && continue
        local done = false
        for si in 0:length(ord_arcs[i])
          done && break
          local a0 = si == 0 ? 0 : ord_arcs[i][si]
          local srcav = 0.0
          if a0 == 0
            srcav = remo(i)
          else
            (a0 == b || x[a0] <= 1e-12 || g[a0] >= g[b] - 1e-12) && continue
            srcav = x[a0]
          end
          srcav <= 1e-9 && continue
          local dt = min(srcav, ubE[b] - x[b])
          dt <= 1e-9 && continue
          if slk(k) > 1e-9
            done = eject_try!(b, a0, 0, dt)
          end
          if !done && slk(k) < dt - 1e-9
            for a2 in lAsc[k]
              g[a2] >= g[b] - 1e-12 && break
              (a2 == b || x[a2] <= 1e-12) && continue
              if eject_try!(b, a0, a2, dt)
                done = true
                break
              end
            end
          end
        end
      end
    end
    nothing
  end
  av = zeros(nL); rv = zeros(nL)
  function Fval(j::Int, C::Float64)
    local vv = 0.0; local cc = C
    for a in sl[j]
      cc <= 1e-12 && break
      local tk = min(ubE[a], cc)
      vv += tk * rr[a]; cc -= tk
    end
    return vv
  end
  function compute_avrv!()
    for j in 1:nL
      if yk[j] > 0
        local base = Fval(j, Tj[j] * y[j])
        av[j] = Fval(j, Tj[j] * (y[j] + 1)) - base - qT[j]
        rv[j] = y[j] >= 1 ? base - Fval(j, Tj[j] * (y[j] - 1)) - qT[j] : Inf
      else
        av[j] = -Inf; rv[j] = Inf
      end
    end
    nothing
  end
  function transfer_try!(fa::Int, tb::Int)
    local mk = length(logA); local c0 = cost[1]
    sety!(fa, y[fa] - 1); sety!(tb, y[tb] + 1)
    local outo = Int[]
    shrink_lot!(fa, outo)
    fill_lot!(tb)
    local lots2 = Int[]
    pull!(tb, lots2)
    for i in outo; insert_best!(i, Inf, fa); end
    for j2 in lots2; fill_lot!(j2); end
    if cost[1] < c0 - 1e-7
      clearlog!()
      return true
    end
    revert!(mk)
    return false
  end
  function transfer_pass!(K::Int)
    local anyimp = false
    while time() < deadline
      compute_avrv!()
      local fr = sort([j for j in 1:nL if yk[j] > 0 && y[j] >= 1], by = j -> rv[j])
      local tos = sort([j for j in 1:nL if yk[j] > 0], by = j -> -av[j])
      fr = fr[1:min(K, length(fr))]; tos = tos[1:min(K, length(tos))]
      local prs = Tuple{Int,Int}[]
      for fa in fr, tb in tos
        fa != tb && push!(prs, (fa, tb))
      end
      sort!(prs, by = pq -> -(av[pq[2]] - rv[pq[1]]))
      local acc = false
      for pq in prs
        time() > deadline && break
        if transfer_try!(pq[1], pq[2])
          acc = true
          break
        end
      end
      acc || break
      anyimp = true
    end
    return anyimp
  end
  function ls!(Kcap::Int, Kstart::Int)
    local Kq = min(Kstart, Kcap)
    local rd = 0
    while time() < deadline
      rd += 1
      local cst = cost[1]
      for j in 1:nL
        slk(j) > 1e-9 && fill_lot!(j)
      end
      clearlog!()
      for j in 1:nL
        time() > deadline && break
        if slk(j) > 1e-9
          local lts = Int[]
          pull!(j, lts)
          for j2 in lts; fill_lot!(j2); end
        end
      end
      clearlog!()
      eject_pass!()
      clearlog!()
      transfer_pass!(Kq)
      clearlog!()
      if cost[1] < cst - 1e-7
        continue
      elseif Kq < Kcap
        Kq = min(Kcap, 2 * Kq)
      else
        break
      end
    end
    return rd
  end
  rounds = ls!(nL, min(8, nL))
  function exact_cost()
    local cc = Kc
    for j in 1:nL; cc += qT[j] * y[j]; end
    for aa in 1:nA; cc -= g[aa] * x[aa]; end
    return cc
  end
  cost[1] = exact_cost()
  xb = copy(x); yb = copy(y); cb = [cost[1]]
  if !verify(xb, yb)
    cb[1] = Inf
  end
  function restore_from!(xs::Vector{Float64}, ys::Vector{Int})
    copyto!(x, xs); copyto!(y, ys)
    fill!(load, 0.0); fill!(served, 0.0)
    for aa in 1:nA; load[aJ[aa]] += x[aa]; served[aI[aa]] += x[aa]; end
    cost[1] = exact_cost()
    clearlog!()
    nothing
  end
  function full_restore!()
    restore_from!(xb, yb)
    nothing
  end
  function flow_solve!()
    local NK = nO + nL + 2
    local eto = Int[]; local ecap = Float64[]; local ecst = Float64[]
    local adj = [Int[] for _ in 1:NK]
    function adde!(u_::Int, v_::Int, cp_::Float64, cs_::Float64)
      push!(eto, v_); push!(ecap, cp_); push!(ecst, cs_); push!(adj[u_], length(eto))
      push!(eto, u_); push!(ecap, 0.0); push!(ecst, -cs_); push!(adj[v_], length(eto))
      return length(eto) - 1
    end
    local aedge = zeros(Int, nA)
    local pot = zeros(NK)
    for i in 1:nO
      ordcap[i] > 1e-9 && adde!(1, 1 + i, ordcap[i], 0.0)
    end
    for a in 1:nA
      local jj = aJ[a]
      if g[a] > 1e-12 && y[jj] > 0 && ubE[a] > 1e-9 && ordcap[aI[a]] > 1e-9
        aedge[a] = adde!(1 + aI[a], 1 + nO + jj, ubE[a], -g[a])
        pot[1 + nO + jj] = min(pot[1 + nO + jj], -g[a])
      end
    end
    for jj in 1:nL
      (y[jj] > 0 && Tj[jj] > 0) && adde!(1 + nO + jj, NK, Tj[jj] * y[jj], 0.0)
    end
    local mk2 = 0.0
    for jj in 1:nL; mk2 = min(mk2, pot[1 + nO + jj]); end
    pot[NK] = mk2
    local hd = Float64[]; local hn = Int[]
    function hpush!(d_::Float64, v_::Int)
      push!(hd, d_); push!(hn, v_)
      local c_ = length(hd)
      while c_ > 1
        local p_ = c_ >> 1
        if hd[p_] > hd[c_]
          local td = hd[p_]; hd[p_] = hd[c_]; hd[c_] = td
          local tn = hn[p_]; hn[p_] = hn[c_]; hn[c_] = tn
          c_ = p_
        else
          break
        end
      end
      nothing
    end
    function hpop!()
      local d_ = hd[1]; local v_ = hn[1]
      local ldd = pop!(hd); local lvv = pop!(hn)
      local n_ = length(hd)
      if n_ > 0
        hd[1] = ldd; hn[1] = lvv
        local c_ = 1
        while true
          local l_ = 2 * c_; local s_ = c_
          (l_ <= n_ && hd[l_] < hd[s_]) && (s_ = l_)
          (l_ + 1 <= n_ && hd[l_ + 1] < hd[s_]) && (s_ = l_ + 1)
          s_ == c_ && break
          local td = hd[s_]; hd[s_] = hd[c_]; hd[c_] = td
          local tn = hn[s_]; hn[s_] = hn[c_]; hn[c_] = tn
          c_ = s_
        end
      end
      return (d_, v_)
    end
    local dist = fill(Inf, NK); local pred = zeros(Int, NK); local dn = falses(NK)
    local naug = 0; local maxaug = 20 * (NK + nA)
    while naug < maxaug
      time() > deadline && break
      fill!(dist, Inf); fill!(dn, false); empty!(hd); empty!(hn)
      dist[1] = 0.0; hpush!(0.0, 1)
      while !isempty(hd)
        local pr = hpop!(); local du = pr[1]; local u = pr[2]
        dn[u] && continue
        dn[u] = true
        u == NK && break
        for e in adj[u]
          ecap[e] > 1e-9 || continue
          local w = eto[e]
          dn[w] && continue
          local rc = ecst[e] + pot[u] - pot[w]
          rc < 0.0 && (rc = 0.0)
          local nd = du + rc
          if nd < dist[w] - 1e-12
            dist[w] = nd; pred[w] = e; hpush!(nd, w)
          end
        end
      end
      isfinite(dist[NK]) || break
      local dK = dist[NK]
      for w in 1:NK
        pot[w] += min(dist[w], dK)
      end
      pot[NK] - pot[1] < -1e-9 || break
      local delta = Inf; local w2 = NK
      while w2 != 1
        local e = pred[w2]; delta = min(delta, ecap[e]); w2 = eto[isodd(e) ? e + 1 : e - 1]
      end
      (delta > 1e-12 && isfinite(delta)) || break
      w2 = NK
      while w2 != 1
        local e = pred[w2]; local re = isodd(e) ? e + 1 : e - 1
        ecap[e] -= delta; ecap[re] += delta; w2 = eto[re]
      end
      naug += 1
    end
    for a in 1:nA
      local fv = aedge[a] > 0 ? ecap[aedge[a] + 1] : 0.0
      fv < 1e-9 && (fv = 0.0)
      x[a] = min(fv, ubE[a], arcub[a])
    end
    fill!(load, 0.0); fill!(served, 0.0)
    for a in 1:nA; load[aJ[a]] += x[a]; served[aI[a]] += x[a]; end
    cost[1] = exact_cost()
    clearlog!()
    for a in 1:nA
      if x[a] > 0.0
        local nv2 = snap(a, x[a])
        nv2 != x[a] && setx!(a, nv2)
      end
    end
    for i in 1:nO
      local ex = served[i] - ordcap[i]
      if ex > 1e-9
        for a in oAsc[i]
          ex <= 1e-12 && break
          x[a] <= 0.0 && continue
          local nv3 = snap(a, max(0.0, x[a] - ex))
          local d3 = x[a] - nv3
          setx!(a, nv3); ex -= d3
        end
      end
    end
    for jj in 1:nL
      if load[jj] - Tj[jj] * y[jj] > 1e-9
        shrink_lot!(jj, Int[])
      end
    end
    for jj in 1:nL
      slk(jj) > 1e-9 && fill_lot!(jj)
    end
    clearlog!()
    return naug
  end
  rs = UInt64[0x2545F4914F6CDD1D]
  function rnd(n::Int)
    rs[1] = rs[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
    return Int((rs[1] >> 33) % UInt64(max(n, 1))) + 1
  end
  function kick!(kt::Int)
    if kt == 1
      compute_avrv!()
      local fr = sort([j for j in 1:nL if yk[j] > 0 && y[j] >= 1], by = j -> rv[j])
      local tos = sort([j for j in 1:nL if yk[j] > 0], by = j -> -av[j])
      (isempty(fr) || isempty(tos)) && return nothing
      local nf = rnd(4) == 1 ? length(fr) : min(12, length(fr))
      local nt = rnd(4) == 1 ? length(tos) : min(12, length(tos))
      local fa = fr[rnd(nf)]
      local tb = tos[rnd(nt)]
      fa == tb && return nothing
      sety!(fa, y[fa] - 1); sety!(tb, y[tb] + 1)
      local outo = Int[]
      shrink_lot!(fa, outo)
      fill_lot!(tb)
      local lots2 = Int[]
      pull!(tb, lots2)
      for i in outo; insert_best!(i, Inf, fa); end
      for j2 in lots2; fill_lot!(j2); end
    else
      local cand = [j for j in 1:nL if load[j] > 1e-9]
      isempty(cand) && return nothing
      local j = cand[rnd(length(cand))]
      local outo = Int[]
      for a in lot_arcs[j]
        if x[a] > 1e-12 && rnd(2) == 1
          setx!(a, 0.0); push!(outo, aI[a])
        end
      end
      for i in outo; insert_best!(i, Inf, j); end
      fill_lot!(j)
    end
    clearlog!()
    nothing
  end
  xc = copy(xb); yc = copy(yb); ccur = [cb[1]]
  npol = [0]; tfl = [0.0]; polgain = [0.0]
  function polish!()
    local t1 = time()
    restore_from!(xb, yb)
    flow_solve!()
    ls!(min(nL, 12), min(4, nL))
    local cn = exact_cost()
    npol[1] += 1
    if cn < cb[1] - 1e-7 && verify(x, y)
      polgain[1] += cb[1] - cn
      cb[1] = cn; copyto!(xb, x); copyto!(yb, y)
    end
    restore_from!(xb, yb)
    copyto!(xc, xb); copyto!(yc, yb); ccur[1] = cb[1]
    tfl[1] = time() - t1
    nothing
  end
  fstat = zeros(Int, 3); fgain = [0.0]
  function fix_from_x!()
    fill!(load, 0.0); fill!(served, 0.0)
    for a in 1:nA; load[aJ[a]] += x[a]; served[aI[a]] += x[a]; end
    cost[1] = exact_cost()
    clearlog!()
    for a in 1:nA
      if x[a] > 0.0
        local nv2 = snap(a, x[a])
        nv2 != x[a] && setx!(a, nv2)
      end
    end
    for i in 1:nO
      local ex = served[i] - ordcap[i]
      if ex > 1e-9
        for a in oAsc[i]
          ex <= 1e-12 && break
          x[a] <= 0.0 && continue
          local nv3 = snap(a, max(0.0, x[a] - ex))
          local d3 = x[a] - nv3
          setx!(a, nv3); ex -= d3
        end
      end
    end
    for jj in 1:nL
      if load[jj] - Tj[jj] * y[jj] > 1e-9
        shrink_lot!(jj, Int[])
      end
    end
    for jj in 1:nL
      slk(jj) > 1e-9 && fill_lot!(jj)
    end
    clearlog!()
    nothing
  end
  function fluid_phase!(fend::Float64, y0::Vector{Int})
    local NK = nO + nL + 1
    local tN = NK
    local eto = Int[]; local ecap = Float64[]; local ecst = Float64[]
    local adjl = [Int[] for _ in 1:NK]
    local aedge = zeros(Int, nA); local ledge = zeros(Int, nL)
    for i in 1:nO
      if ordcap[i] > 1e-9
        push!(eto, tN); push!(ecap, 1e12); push!(ecst, 0.0); push!(adjl[i], length(eto))
        push!(eto, i); push!(ecap, ordcap[i]); push!(ecst, 0.0); push!(adjl[tN], length(eto))
      end
    end
    for a in 1:nA
      if g[a] > 1e-12 && ubE[a] > 1e-9 && ordcap[aI[a]] > 1e-9 && yk[aJ[a]] > 0
        local u = aI[a]; local v = nO + aJ[a]
        push!(eto, v); push!(ecap, ubE[a]); push!(ecst, -g[a]); push!(adjl[u], length(eto))
        aedge[a] = length(eto)
        push!(eto, u); push!(ecap, 0.0); push!(ecst, g[a]); push!(adjl[v], length(eto))
      end
    end
    for j in 1:nL
      if yk[j] > 0
        push!(eto, tN); push!(ecap, 0.0); push!(ecst, 0.0); push!(adjl[nO + j], length(eto))
        ledge[j] = length(eto)
        push!(eto, nO + j); push!(ecap, 0.0); push!(ecst, 0.0); push!(adjl[tN], length(eto))
      end
    end
    local off = ones(Int, NK + 1)
    for u in 1:NK
      off[u + 1] = off[u] + length(adjl[u])
    end
    local adjv = zeros(Int, off[NK + 1] - 1)
    for u in 1:NK
      local lst = adjl[u]
      for q in 1:length(lst)
        adjv[off[u] + q - 1] = lst[q]
      end
    end
    local pot = zeros(NK)
    for a in 1:nA
      if aedge[a] > 0
        local v = nO + aJ[a]
        pot[v] = min(pot[v], -g[a])
      end
    end
    local Ls = [j for j in 1:nL if ledge[j] > 0]
    local fhd = Float64[]; local fhn = Int[]
    local fdist = fill(Inf, NK); local fpred = zeros(Int, NK); local fdn = falses(NK)
    local fab = [false]; local Fcur = [0.0]; local capL = zeros(nL)
    local yF = zeros(Int, nL)
    local A = zeros(nL); local R = fill(Inf, nL)
    local pe = Tuple{Float64,Int,Int}[]
    local cE = copy(ecap); local cP = copy(pot); local cC = copy(capL); local cF = [0.0]
    local kE = copy(ecap); local kP = copy(pot); local kC = copy(capL); local kY = copy(yF); local kA = copy(A); local kR = copy(R)
    function fpush!(d_::Float64, v_::Int)
      push!(fhd, d_); push!(fhn, v_)
      local c_ = length(fhd)
      while c_ > 1
        local p_ = c_ >> 1
        if fhd[p_] > fhd[c_]
          local td = fhd[p_]; fhd[p_] = fhd[c_]; fhd[c_] = td
          local tn = fhn[p_]; fhn[p_] = fhn[c_]; fhn[c_] = tn
          c_ = p_
        else
          break
        end
      end
      nothing
    end
    function fpop!()
      local d_ = fhd[1]; local v_ = fhn[1]
      local ldd = pop!(fhd); local lvv = pop!(fhn)
      local n_ = length(fhd)
      if n_ > 0
        fhd[1] = ldd; fhn[1] = lvv
        local c_ = 1
        while true
          local l_ = 2 * c_; local s_ = c_
          (l_ <= n_ && fhd[l_] < fhd[s_]) && (s_ = l_)
          (l_ + 1 <= n_ && fhd[l_ + 1] < fhd[s_]) && (s_ = l_ + 1)
          s_ == c_ && break
          local td = fhd[s_]; fhd[s_] = fhd[c_]; fhd[c_] = td
          local tn = fhn[s_]; fhn[s_] = fhn[c_]; fhn[c_] = tn
          c_ = s_
        end
      end
      return (d_, v_)
    end
    function dijk!(src::Int, dst::Int, ex::Int)
      fill!(fdist, Inf); fill!(fdn, false); empty!(fhd); empty!(fhn)
      fdist[src] = 0.0; fpush!(0.0, src)
      while !isempty(fhd)
        local pr = fpop!(); local du = pr[1]; local u = pr[2]
        fdn[u] && continue
        fdn[u] = true
        u == dst && break
        local pu = pot[u]
        for kk in off[u]:(off[u + 1] - 1)
          local e = adjv[kk]
          ecap[e] > 1e-9 || continue
          (ex > 0 && (e == ex || e == ex + 1)) && continue
          local w = eto[e]
          fdn[w] && continue
          local rc = ecst[e] + pu - pot[w]
          rc < 0.0 && (rc = 0.0)
          local nd = du + rc
          if nd < fdist[w] - 1e-12
            fdist[w] = nd; fpred[w] = e; fpush!(nd, w)
          end
        end
      end
      return fdn[dst] ? fdist[dst] : Inf
    end
    function potupd!(D::Float64)
      for v in 1:NK
        local dv = fdist[v]
        pot[v] += dv < D ? dv : D
      end
      nothing
    end
    function augpath!(src::Int, dst::Int, lim::Float64)
      local dl = lim; local w = dst; local tc = 0.0
      while w != src
        local e = fpred[w]
        ecap[e] < dl && (dl = ecap[e])
        tc += ecst[e]
        w = eto[isodd(e) ? e + 1 : e - 1]
      end
      if dl > 1e-12
        w = dst
        while w != src
          local e = fpred[w]; local re = isodd(e) ? e + 1 : e - 1
          ecap[e] -= dl; ecap[re] += dl; w = eto[re]
        end
      end
      return (dl, tc)
    end
    function incr!(j::Int, amt::Float64)
      local e = ledge[j]; local b = nO + j
      capL[j] += amt
      ecap[e] += amt
      local gd = 0
      while ecap[e] > 1e-9
        gd += 1
        if gd > 20000 || time() > fend
          fab[1] = true; return nothing
        end
        local rc = pot[b] - pot[tN]
        rc >= -1e-10 && break
        local dd = dijk!(tN, b, e)
        if !(dd < Inf)
          ecap[e] = 0.0; break
        end
        local cc = rc + dd
        if cc >= -1e-10
          potupd!(min(dd, -rc)); break
        end
        potupd!(dd)
        local rt = augpath!(tN, b, ecap[e])
        local dl = rt[1]
        if dl <= 1e-12
          fab[1] = true; return nothing
        end
        ecap[e] -= dl; ecap[e + 1] += dl
        Fcur[1] += rt[2] * dl
      end
      return nothing
    end
    function decr!(j::Int, amt::Float64)
      local e = ledge[j]; local b = nO + j
      local f = ecap[e + 1]
      local nc = max(0.0, capL[j] - amt)
      capL[j] = nc
      if f <= nc + 1e-9
        ecap[e] = min(ecap[e], max(0.0, nc - f))
        return true
      end
      local E = f - nc
      ecap[e] = 0.0; ecap[e + 1] = nc
      local gd = 0
      while E > 1e-9
        gd += 1
        if gd > 20000 || time() > fend
          fab[1] = true; return false
        end
        local dd = dijk!(b, tN, 0)
        dd < Inf || return false
        potupd!(dd)
        local rt = augpath!(b, tN, E)
        local dl = rt[1]
        dl <= 1e-12 && return false
        E -= dl; Fcur[1] += rt[2] * dl
      end
      return true
    end
    function commit!()
      copyto!(cE, ecap); copyto!(cP, pot); copyto!(cC, capL); cF[1] = Fcur[1]
      nothing
    end
    function rollback!()
      copyto!(ecap, cE); copyto!(pot, cP); copyto!(capL, cC); Fcur[1] = cF[1]
      nothing
    end
    function evadd(j::Int)
      local f0 = Fcur[1]
      incr!(j, Tj[j])
      local dv = fab[1] ? Inf : Fcur[1] - f0 + qT[j]
      rollback!()
      return dv
    end
    function evrem(j::Int)
      local f0 = Fcur[1]
      local ok = decr!(j, Tj[j])
      local dv = (fab[1] || !ok) ? Inf : Fcur[1] - f0 - qT[j]
      rollback!()
      return dv
    end
    function evpair(a2::Int, b2::Int)
      local f0 = Fcur[1]
      local ok = decr!(a2, Tj[a2])
      if ok && !fab[1]
        incr!(b2, Tj[b2])
      end
      if !ok || fab[1]
        rollback!()
        return Inf
      end
      local dv = Fcur[1] - f0 + qT[b2] - qT[a2]
      if dv < -1e-6
        yF[a2] -= 1; yF[b2] += 1; commit!()
      else
        rollback!()
      end
      return dv
    end
    function yls!(tlim::Float64, Kp::Int, initcomp::Bool, recomp::Bool)
      local needc = initcomp; local outd = false; local nac = 0
      while time() < tlim && !fab[1]
        if needc
          for j in Ls
            (time() > tlim || fab[1]) && return nac
            A[j] = evadd(j)
            R[j] = yF[j] >= 1 ? evrem(j) : Inf
          end
          needc = false; outd = false
        end
        empty!(pe)
        for a2 in Ls
          (yF[a2] >= 1 && R[a2] < Inf) || continue
          for b2 in Ls
            b2 == a2 && continue
            local es = A[b2] + R[a2]
            es < -1e-7 && push!(pe, (es, a2, b2))
          end
        end
        sort!(pe)
        local acc = false
        for kq in 1:min(Kp, length(pe))
          (time() > tlim || fab[1]) && break
          local a2 = pe[kq][2]; local b2 = pe[kq][3]
          yF[a2] >= 1 || continue
          local dv = evpair(a2, b2)
          if dv < -1e-6
            acc = true; nac += 1; fstat[1] += 1
            A[a2] = evadd(a2); R[a2] = yF[a2] >= 1 ? evrem(a2) : Inf
            A[b2] = evadd(b2); R[b2] = evrem(b2)
            outd = true
            break
          end
        end
        if !acc
          if outd && recomp
            needc = true
          else
            break
          end
        end
      end
      return nac
    end
    for j in Ls
      if y0[j] > 0
        incr!(j, Tj[j] * y0[j]); yF[j] = y0[j]
        fab[1] && return (false, zeros(nA), zeros(Int, nL))
      end
    end
    sum(yF) == P || return (false, zeros(nA), zeros(Int, nL))
    commit!()
    local fy0 = Fcur[1]
    for j in Ls; fy0 += qT[j] * yF[j]; end
    length(Ls) >= 2 && yls!(fend, 40, true, true)
    while length(Ls) >= 2 && time() < fend && !fab[1]
      copyto!(kE, ecap); copyto!(kP, pot); copyto!(kC, capL); copyto!(kY, yF); copyto!(kA, A); copyto!(kR, R)
      local kF = Fcur[1]
      local fyo = Fcur[1]
      for j in Ls; fyo += qT[j] * yF[j]; end
      local okk = true
      local nkk = 1 + rnd(2)
      for _ in 1:nkk
        local frl = [j for j in Ls if yF[j] >= 1]
        isempty(frl) && break
        sort!(frl, by = j -> R[j])
        local tol = sort(Ls, by = j -> A[j])
        local fa = frl[rnd(min(10, length(frl)))]
        local tb = tol[rnd(min(10, length(tol)))]
        fa == tb && continue
        local ok2 = decr!(fa, Tj[fa])
        if ok2 && !fab[1]
          incr!(tb, Tj[tb])
        end
        if !ok2 || fab[1]
          okk = false
          break
        end
        yF[fa] -= 1; yF[tb] += 1
        R[fa] = Inf; A[tb] = Inf
      end
      if okk && !fab[1]
        commit!()
        yls!(fend, 25, false, false)
      end
      local fyn = Fcur[1]
      for j in Ls; fyn += qT[j] * yF[j]; end
      if okk && !fab[1] && fyn < fyo - 1e-6
        fstat[2] += 1
        yls!(fend, 40, true, true)
      else
        copyto!(ecap, kE); copyto!(pot, kP); copyto!(capL, kC); copyto!(yF, kY); copyto!(A, kA); copyto!(R, kR); Fcur[1] = kF
        commit!()
      end
      fstat[3] += 1
    end
    rollback!()
    local fy1 = Fcur[1]
    for j in Ls; fy1 += qT[j] * yF[j]; end
    fgain[1] = fy0 - fy1
    local xo = zeros(nA)
    for a in 1:nA
      if aedge[a] > 0
        local fv = ecap[aedge[a] + 1]
        xo[a] = fv < 1e-9 ? 0.0 : min(fv, ubE[a], arcub[a])
      end
    end
    return (true, xo, copy(yF))
  end
  nils = 0; nacc = 0; sinceimp = 0; pending = true; lastpol = time()
  try
    if isfinite(cb[1]) && time() < deadline - 0.5
      polish!(); lastpol = time(); pending = false
    end
    if isfinite(cb[1]) && time() < deadline - 1.0
      local ftend = time() + 0.55 * (deadline - time())
      local fres = fluid_phase!(ftend, copy(yb))
      if fres[1] && sum(fres[3]) == P
        copyto!(x, fres[2]); copyto!(y, fres[3])
        fix_from_x!()
        ls!(min(nL, 12), min(4, nL))
        local cn2 = exact_cost()
        cost[1] = cn2
        if cn2 < cb[1] - 1e-7 && verify(x, y)
          cb[1] = cn2; copyto!(xb, x); copyto!(yb, y)
        end
      end
      restore_from!(xb, yb); copyto!(xc, xb); copyto!(yc, yb); ccur[1] = cb[1]
      lastpol = time(); pending = false
    end
    while time() < deadline && isfinite(cb[1])
      remt = deadline - time()
      if pending && remt > 1.2 * tfl[1] + 0.05 && (time() - lastpol >= max(5.0 * tfl[1], 0.08 * budget) || remt < 3.0 * tfl[1] + 0.5)
        polish!(); lastpol = time(); pending = false
        continue
      end
      nils += 1
      nk = rnd(2)
      for _ in 1:nk
        kick!(rnd(2))
      end
      kc = (nils % 10 == 0) ? min(nL, 48) : min(nL, 12)
      ls!(kc, min(4, nL))
      cnew = exact_cost()
      frac = max(0.0, (deadline - time()) / max(budget, 1e-9))
      thr = 0.0015 * abs(cb[1]) * frac
      if cnew < cb[1] - 1e-7 && verify(x, y)
        cb[1] = cnew; copyto!(xb, x); copyto!(yb, y); nacc += 1
        copyto!(xc, x); copyto!(yc, y); ccur[1] = cnew
        cost[1] = cnew; clearlog!()
        sinceimp = 0; pending = true
      else
        sinceimp += 1
        if (cnew < ccur[1] - 1e-7 || cnew < cb[1] + thr) && verify(x, y)
          copyto!(xc, x); copyto!(yc, y); ccur[1] = cnew
          cost[1] = cnew; clearlog!()
        else
          restore_from!(xc, yc)
        end
        if sinceimp % 40 == 0
          restore_from!(xb, yb); copyto!(xc, xb); copyto!(yc, yb); ccur[1] = cb[1]
        end
      end
    end
  catch err
  end
  full_restore!()
  verify(x, y) || return inputres
  vals = Dict{String,Float64}()
  for k in 1:nv
    vals[vnm[k]] = Float64(get(fs, vnm[k], 0.0))
  end
  for aa in 1:nA
    xv = min(max(x[aa], 0.0), arcub[aa])
    vals[vnm[axk[aa]]] = xv
    azk[aa] > 0 && (vals[vnm[azk[aa]]] = zval(aa, xv))
  end
  for j in 1:nL; yk[j] > 0 && (vals[vnm[yk[j]]] = Float64(y[j])); end
  for nm_ in lr.original.variable_names
    haskey(vals, nm_) || (vals[nm_] = 0.0)
  end
  objF = Kraw; objI = Kraw
  for k in 1:nv
    if vcoef[k] != 0.0
      objF += vcoef[k] * vals[vnm[k]]
      objI += vcoef[k] * Float64(get(fs, vnm[k], 0.0))
    end
  end
  if sg * objF < sg * objI - 1e-9
    return Dict{String,Any}("method" => "agent_generated", "variables" => vals,
      "diagnostics" => Dict{String,Any}("rounds" => rounds, "lagr_iters" => itl, "ils_iters" => nils, "ils_acc" => nacc, "npol" => npol[1], "polgain" => polgain[1], "tpol" => tfl[1], "fl_moves" => fstat[1], "fl_ilsacc" => fstat[2], "fl_ils" => fstat[3], "fl_gain" => fgain[1], "obj" => objF, "obj_in" => objI))
  end
  return inputres
end