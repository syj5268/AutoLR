function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 function _kern(lr, cfg, mode::Symbol, insol)
  t0 = time()
  budget = 30.0
  if haskey(cfg, "max_runtime_sec")
   bbq = tryparse(Float64, string(cfg["max_runtime_sec"]))
   if bbq !== nothing
    budget = bbq
   end
  end
  deadline = mode == :recover ? t0 + max(0.5, 0.4 * budget) : t0 + max(0.2 * budget, min(0.84 * budget, budget - 4.0))
  mdl = lr.original.model
  vnames = lr.original.variable_names
  nv = length(vnames)
  vidx = Dict{String,Int}()
  for i in 1:nv
   vidx[string(vnames[i])] = i
  end
  ref2i = Dict{VariableRef,Int}()
  binv = falses(nv)
  for v in all_variables(mdl)
   k = get(vidx, name(v), 0)
   if k > 0
    ref2i[v] = k
    if is_binary(v)
     binv[k] = true
    end
   end
  end
  objc = zeros(nv)
  for (v, c) in objective_function(mdl).terms
   k = get(ref2i, v, 0)
   if k > 0
    objc[k] += c
   end
  end
  prefs = [("vio_fair_shift_", 12, 3), ("vio_fair_", 13, 2), ("vio_gender_", 5, 2), ("vio_skill_", 9, 2), ("vio_load_", 11, 2), ("f_in_room_", 3, 2), ("m_in_room_", 4, 2), ("in_room_", 14, 3), ("age_group_max_", 7, 2), ("age_group_min_", 8, 2), ("ever_assigned_", 10, 2), ("both_rooms_", 16, 4), ("trans_", 6, 2), ("dist_", 15, 2), ("y_", 1, 3), ("x_", 2, 3)]
  vkind = zeros(Int, nv)
  vtup = [Int[] for _ in 1:nv]
  for i in 1:nv
   nm = string(vnames[i])
   for (pf, kd, ln) in prefs
    if startswith(nm, pf)
     parts = split(nm[length(pf)+1:end], '_')
     tv = Int[]
     for tq in parts
      q = tryparse(Int, tq)
      if q === nothing
       break
      end
      push!(tv, q)
     end
     if length(tv) == ln && length(parts) == ln
      okk = kd == 6 ? (tv[1] >= 1 && tv[2] >= 0) : all(z -> z >= 1, tv)
      if okk
       vkind[i] = kd
       vtup[i] = tv
      end
     end
     break
    end
   end
  end
  dP = 1; dR = 1; dN = 1; dS = 1
  for i in 1:nv
   kd = vkind[i]; tv = vtup[i]
   if kd == 1
    dP = max(dP, tv[1]); dR = max(dR, tv[2]); dS = max(dS, tv[3])
   elseif kd == 2
    dP = max(dP, tv[1]); dN = max(dN, tv[2]); dS = max(dS, tv[3])
   elseif kd == 14
    dN = max(dN, tv[1]); dR = max(dR, tv[2]); dS = max(dS, tv[3])
   elseif kd == 11 || kd == 15
    dN = max(dN, tv[1]); dS = max(dS, tv[2])
   elseif kd == 3 || kd == 4 || kd == 5 || kd == 7 || kd == 8
    dR = max(dR, tv[1]); dS = max(dS, tv[2])
   elseif kd == 10
    dP = max(dP, tv[1]); dN = max(dN, tv[2])
   elseif kd == 12
    dN = max(dN, tv[1], tv[2]); dS = max(dS, tv[3])
   elseif kd == 13
    dN = max(dN, tv[1], tv[2])
   elseif kd == 16
    dN = max(dN, tv[1]); dR = max(dR, tv[2], tv[3]); dS = max(dS, tv[4])
   elseif kd == 6 || kd == 9
    dP = max(dP, tv[1]); dS = max(dS, tv[2])
   end
  end
  nP = dP; nR = dR; nN = dN; S = dS
  yI = zeros(Int, nP, nR, S); xI = zeros(Int, nP, nN, S)
  onE = falses(nP, S); onW = falses(nP, S); works = falses(nN, S)
  eqc = zeros(nP, nR, S); agxc = zeros(nR, S); agnc = zeros(nR, S); vgc = zeros(nR, S)
  skc = zeros(nP, S); evc = zeros(nP, nN); vlc = zeros(nN, S)
  fsc = zeros(nN, nN, S); fc = zeros(nN, nN); irc = zeros(nN, nR, S); dc = zeros(nN, S)
  t0c = zeros(nP); tpc = zeros(nP, S)
  for i in 1:nv
   kd = vkind[i]
   kd == 0 && continue
   tv = vtup[i]; c = objc[i]
   if kd == 1
    yI[tv[1], tv[2], tv[3]] = i; onE[tv[1], tv[3]] = true; eqc[tv[1], tv[2], tv[3]] = c
   elseif kd == 2
    xI[tv[1], tv[2], tv[3]] = i; onW[tv[1], tv[3]] = true
   elseif kd == 5
    vgc[tv[1], tv[2]] = c
   elseif kd == 6
    if tv[2] == 0
     t0c[tv[1]] = c
    elseif tv[2] + 1 <= S
     tpc[tv[1], tv[2] + 1] = c
    end
   elseif kd == 7
    agxc[tv[1], tv[2]] = c
   elseif kd == 8
    agnc[tv[1], tv[2]] = c
   elseif kd == 9
    skc[tv[1], tv[2]] = c
   elseif kd == 10
    evc[tv[1], tv[2]] = c
   elseif kd == 11
    vlc[tv[1], tv[2]] = c; works[tv[1], tv[2]] = true
   elseif kd == 12
    fsc[tv[1], tv[2], tv[3]] = c
   elseif kd == 13
    fc[tv[1], tv[2]] = c
   elseif kd == 14
    irc[tv[1], tv[2], tv[3]] = c; works[tv[1], tv[3]] = true
   elseif kd == 15
    dc[tv[1], tv[2]] = c; works[tv[1], tv[2]] = true
   end
  end
  rN = String[]; rG = Int[]; rS = Int[]; rR = Float64[]
  rV = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}()
  for (F, St) in list_of_constraint_types(mdl)
   F <: GenericAffExpr || continue
   for cref in all_constraints(mdl, F, St)
    co = constraint_object(cref)
    st = co.set
    sense = 0; rhs = 0.0
    if st isa MOI.LessThan
     sense = 1; rhs = Float64(st.upper)
    elseif st isa MOI.GreaterThan
     sense = 2; rhs = Float64(st.lower)
    elseif st isa MOI.EqualTo
     sense = 3; rhs = Float64(st.value)
    end
    sense == 0 && continue
    fn = co.func
    rhs -= Float64(fn.constant)
    vs = Int[]; cs = Float64[]
    for (v, c) in fn.terms
     k = get(ref2i, v, 0)
     if k > 0
      push!(vs, k); push!(cs, Float64(c))
     end
    end
    nm = name(cref)
    g = 0
    if startswith(nm, "c")
     us = findfirst(isequal('_'), nm)
     if us !== nothing && us > 2
      q = tryparse(Int, nm[2:us-1])
      if q !== nothing
       g = q
      end
     end
    end
    push!(rN, nm); push!(rG, g); push!(rS, sense); push!(rR, rhs); push!(rV, vs); push!(rC, cs)
   end
  end
  nrow = length(rG)
  byG = [Int[] for _ in 1:30]
  for ri in 1:nrow
   if 1 <= rG[ri] <= 30
    push!(byG[rG[ri]], ri)
   end
  end
  bedsF = fill(Inf, nR)
  for ri in byG[11]
   rr = 0
   for v in rV[ri]
    if vkind[v] == 1
     rr = vtup[v][2]; break
    end
   end
   if rr == 0
    parts = split(rN[ri], '_')
    if length(parts) >= 2
     q = tryparse(Int, parts[2])
     if q !== nothing
      rr = q
     end
    end
   end
   if 1 <= rr <= nR
    bedsF[rr] = min(bedsF[rr], rR[ri])
   end
  end
  beds = [isfinite(bedsF[r]) ? max(0, floor(Int, bedsF[r] + 1e-9)) : nP for r in 1:nR]
  age = zeros(nP); female = falses(nP)
  for ri in byG[16]
   vs = rV[ri]
   for j in eachindex(vs)
    if vkind[vs[j]] == 1
     age[vtup[vs[j]][1]] = abs(rC[ri][j])
    end
   end
  end
  for ri in byG[12]
   pp = 0; fem = false
   for v in rV[ri]
    if vkind[v] == 1
     pp = vtup[v][1]
    elseif vkind[v] == 3
     fem = true
    end
   end
   if pp > 0 && fem
    female[pp] = true
   end
  end
  bad0 = falses(nP, nR)
  for ri in byG[15]
   for v in rV[ri]
    if vkind[v] == 1
     bad0[vtup[v][1], vtup[v][2]] = true
    end
   end
  end
  prev0 = zeros(Int, nP)
  for p in 1:nP
   if any(bad0[p, r] for r in 1:nR)
    cnd = [r for r in 1:nR if !bad0[p, r]]
    if length(cnd) == 1
     prev0[p] = cnd[1]
    end
   end
  end
  hasSk = falses(nP, S); qual = falses(nP, nN, S)
  for ri in byG[21]
   pp = 0; ss = 0
   for v in rV[ri]
    if vkind[v] == 9
     pp = vtup[v][1]; ss = vtup[v][2]
    end
   end
   if pp == 0
    for v in rV[ri]
     if vkind[v] == 2
      pp = vtup[v][1]; ss = vtup[v][3]; break
     end
    end
   end
   (pp == 0 || ss < 1 || ss > S) && continue
   hasSk[pp, ss] = true
   for v in rV[ri]
    if vkind[v] == 2
     qual[pp, vtup[v][2], ss] = true
    end
   end
  end
  nprev = falses(nP, nN)
  for ri in byG[22]
   if rS[ri] == 3 && length(rV[ri]) == 1 && vkind[rV[ri][1]] == 10
    tv = vtup[rV[ri][1]]
    nprev[tv[1], tv[2]] = true
   end
  end
  wl = zeros(nP, S); maxl = zeros(nN, S)
  for ri in byG[23]
   nn = 0; ss = 0
   for v in rV[ri]
    if vkind[v] == 11
     nn = vtup[v][1]; ss = vtup[v][2]
    end
   end
   nn == 0 && continue
   maxl[nn, ss] = rR[ri]
   vs = rV[ri]
   for j in eachindex(vs)
    if vkind[vs[j]] == 2
     wl[vtup[vs[j]][1], ss] = rC[ri][j]
    end
   end
  end
  wI = zeros(nR, nN, S); wB = zeros(nR, nR, nN, S)
  for ri in byG[28]
   cd = 0.0; nn = 0; ss = 0
   vs = rV[ri]
   for j in eachindex(vs)
    if vkind[vs[j]] == 15
     cd = rC[ri][j]; nn = vtup[vs[j]][1]; ss = vtup[vs[j]][2]
    end
   end
   (nn == 0 || cd == 0.0) && continue
   for j in eachindex(vs)
    kv = vkind[vs[j]]; tv = vtup[vs[j]]
    if kv == 14
     wI[tv[2], nn, ss] += -rC[ri][j] / cd
    elseif kv == 16
     wB[tv[2], tv[3], nn, ss] += -rC[ri][j] / cd
    end
   end
  end
  NsL = [[n for n in 1:nN if works[n, s]] for s in 1:S]
  opcT = zeros(nR, S)
  for t in 1:S
   isempty(NsL[t]) && continue
   for r in 1:nR
    opcT[r, t] = minimum([irc[n, r, t] + dc[n, t] * wI[r, n, t] for n in NsL[t]])
   end
  end
  stages = [([12], [3, 4], false), ([13], [5], false), ([14, 15], [6], false), ([16], [7], false), ([17, 18, 19], [8], true), ([22], [10], false), ([21], [9], false), ([23], [11], false), ([24], [12], false), ([25], [13], false), ([26], [14], false), ([27], [16], false), ([28], [15], false)]
  stRows = Vector{Vector{Tuple{Int,Int}}}()
  stMax = Bool[]
  for (grs, kds, mx) in stages
   lst = Tuple{Int,Int}[]
   for g in grs, ri in byG[g]
    vs = rV[ri]
    for j in eachindex(vs)
     if vkind[vs[j]] in kds
      push!(lst, (ri, j)); break
     end
    end
   end
   push!(stRows, lst); push!(stMax, mx)
  end
  vals = zeros(nv); lbv = zeros(nv); ubv = fill(Inf, nv); touched = falses(nv)
  function build!(room, nurse)
   fill!(vals, 0.0)
   for p in 1:nP, s in 1:S
    if onE[p, s] && room[p, s] > 0
     local i1 = yI[p, room[p, s], s]
     if i1 > 0
      vals[i1] = 1.0
     end
    end
    if onW[p, s] && nurse[p, s] > 0
     local i2 = xI[p, nurse[p, s], s]
     if i2 > 0
      vals[i2] = 1.0
     end
    end
   end
   for st in eachindex(stRows)
    local tl = Int[]
    for (ri, tj) in stRows[st]
     local vs = rV[ri]
     local cs = rC[ri]
     local tg = vs[tj]
     local ct = cs[tj]
     ct == 0.0 && continue
     if !touched[tg]
      touched[tg] = true; lbv[tg] = 0.0; ubv[tg] = Inf; push!(tl, tg)
     end
     local A = 0.0
     for j in eachindex(vs)
      j == tj && continue
      A += cs[j] * vals[vs[j]]
     end
     local bnd = (rR[ri] - A) / ct
     local sn = rS[ri]
     if sn == 3
      lbv[tg] = max(lbv[tg], bnd); ubv[tg] = min(ubv[tg], bnd)
     elseif (sn == 1 && ct < 0) || (sn == 2 && ct > 0)
      lbv[tg] = max(lbv[tg], bnd)
     else
      ubv[tg] = min(ubv[tg], bnd)
     end
    end
    for tg in tl
     touched[tg] = false
     local v = stMax[st] ? (isfinite(ubv[tg]) ? max(0.0, ubv[tg]) : 0.0) : max(0.0, lbv[tg])
     if binv[tg]
      v = v > 1e-6 ? 1.0 : 0.0
     end
     vals[tg] = v
    end
   end
   local ob = 0.0
   for i in 1:nv
    ob += objc[i] * vals[i]
   end
   return ob
  end
  function violation()
   local worst = 0.0
   for ri in 1:nrow
    local A = 0.0
    local vs = rV[ri]
    local cs = rC[ri]
    for j in eachindex(vs)
     A += cs[j] * vals[vs[j]]
    end
    local sn = rS[ri]
    local b = rR[ri]
    local vv = sn == 1 ? A - b : (sn == 2 ? b - A : abs(A - b))
    if vv > worst
     worst = vv
    end
   end
   return worst
  end
  Lb = zeros(nN); relb = zeros(nN); crb = zeros(Int, nN, nR); Tb = zeros(nN)
  function opt_shift!(s, room, nurse, dl, force)
   local ps = [p for p in 1:nP if onW[p, s] && any(xI[p, n, s] > 0 for n in NsL[s])]
   isempty(ps) && return false
   local ns = NsL[s]
   local e = s - (s - 1) % 3
   local np = length(ps)
   local prm = [onE[ps[i], e] ? room[ps[i], e] : 0 for i in 1:np]
   local alw = [[n for n in ns if xI[ps[i], n, s] > 0] for i in 1:np]
   local cntx = zeros(Int, np, nN)
   for i in 1:np, s2 in 1:S
    s2 == s && continue
    local n2 = nurse[ps[i], s2]
    if n2 > 0
     cntx[i, n2] += 1
    end
   end
   local Tex = zeros(nN)
   for p in 1:nP, s2 in 1:S
    s2 == s && continue
    local n3 = nurse[p, s2]
    if n3 > 0 && maxl[n3, s2] > 0
     Tex[n3] += wl[p, s2] / maxl[n3, s2]
    end
   end
   function sobj(av)
    fill!(Lb, 0.0); fill!(crb, 0)
    local c = 0.0
    for i in 1:np
     local n = av[i]
     n == 0 && continue
     local p = ps[i]
     Lb[n] += wl[p, s]
     if prm[i] > 0
      crb[n, prm[i]] += 1
     end
     if hasSk[p, s] && !qual[p, n, s]
      c += skc[p, s]
     end
     if !nprev[p, n] && cntx[i, n] == 0
      c += evc[p, n]
     end
    end
    for n in ns
     local ml = maxl[n, s]
     if Lb[n] > ml
      c += vlc[n, s] * (Lb[n] - ml)
     end
     relb[n] = ml > 0 ? Lb[n] / ml : 0.0
     local d = dc[n, s]
     for r in 1:nR
      crb[n, r] > 0 || continue
      c += irc[n, r, s] + d * wI[r, n, s]
      if d != 0.0
       for r2 in 1:nR
        if r2 != r && crb[n, r2] > 0
         c += d * wB[r, r2, n, s]
        end
       end
      end
     end
    end
    for n in ns, n2 in ns
     local df = relb[n] - relb[n2]
     if df > 0
      c += fsc[n, n2, s] * df
     end
    end
    for n in 1:nN
     Tb[n] = Tex[n]
    end
    for n in ns
     Tb[n] += relb[n]
    end
    for n in 1:nN, n2 in 1:nN
     local df2 = Tb[n] - Tb[n2]
     if df2 > 0
      c += fc[n, n2] * df2
     end
    end
    return c
   end
   local cur = [nurse[ps[i], s] for i in 1:np]
   local valid0 = true
   for i in 1:np
    if !(cur[i] in alw[i])
     cur[i] = alw[i][1]; valid0 = false
    end
   end
   local curc0 = sobj(cur)
   local rooms_here = unique(prm)
   local blocks = [[i for i in 1:np if prm[i] == r] for r in rooms_here]
   local nb = length(blocks)
   local bal = [[n for n in ns if all(n in alw[i] for i in bl)] for bl in blocks]
   function pls!(av, acst)
    local it = 0
    local improved = true
    while improved && it < 30 && time() < dl
     improved = false
     it += 1
     for i in 1:np
      local old = av[i]
      for n in alw[i]
       n == old && continue
       av[i] = n
       local c = sobj(av)
       if c < acst - 1e-9
        acst = c; old = n; improved = true
       else
        av[i] = old
       end
      end
     end
     for b in 1:nb
      local bl = blocks[b]
      for n1 in unique([av[i] for i in bl])
       local mv = [i for i in bl if av[i] == n1]
       for n2 in bal[b]
        n2 == n1 && continue
        for i in mv
         av[i] = n2
        end
        local c = sobj(av)
        if c < acst - 1e-9
         acst = c; improved = true
         break
        else
         for i in mv
          av[i] = n1
         end
        end
       end
      end
     end
     if np <= 40
      for i in 1:np-1, j in i+1:np
       av[i] == av[j] && continue
       (av[j] in alw[i] && av[i] in alw[j]) || continue
       local ai = av[i]
       av[i] = av[j]; av[j] = ai
       local c = sobj(av)
       if c < acst - 1e-9
        acst = c; improved = true
       else
        av[j] = av[i]; av[i] = ai
       end
      end
     end
    end
    return acst
   end
   local best = copy(cur)
   local bestc = curc0
   local a = zeros(Int, np)
   if !any(isempty, bal)
    local tot = 1.0
    for b in 1:nb
     tot *= length(bal[b])
    end
    if tot <= 20000
     local idx = ones(Int, nb)
     local cnt = 0
     while true
      for b in 1:nb, i in blocks[b]
       a[i] = bal[b][idx[b]]
      end
      local c = sobj(a)
      if c < bestc - 1e-9
       bestc = c; best .= a
      end
      cnt += 1
      if (cnt & 255) == 0 && time() > dl
       break
      end
      local bq = 1
      while bq <= nb
       idx[bq] += 1
       if idx[bq] <= length(bal[bq])
        break
       end
       idx[bq] = 1
       bq += 1
      end
      bq > nb && break
     end
    else
     local ldv = [sum(wl[ps[i], s] for i in bl) for bl in blocks]
     local ord = sortperm(ldv, rev = true)
     fill!(a, 0)
     for b in ord
      local bcst = Inf
      local bn = bal[b][1]
      for n in bal[b]
       for i in blocks[b]
        a[i] = n
       end
       local c = sobj(a)
       if c < bcst - 1e-12
        bcst = c; bn = n
       end
      end
      for i in blocks[b]
       a[i] = bn
      end
     end
     local ac = sobj(a)
     local imp = true
     while imp && time() < dl
      imp = false
      for b in 1:nb
       local old = a[blocks[b][1]]
       for n in bal[b]
        n == old && continue
        for i in blocks[b]
         a[i] = n
        end
        local c = sobj(a)
        if c < ac - 1e-9
         ac = c; old = n; imp = true
        else
         for i in blocks[b]
          a[i] = old
         end
        end
       end
      end
     end
     if ac < bestc - 1e-9
      bestc = ac; best .= a
     end
    end
   end
   local c1 = pls!(best, bestc)
   local alt = copy(cur)
   local c2 = pls!(alt, curc0)
   local fin = c1 <= c2 ? best : alt
   local fcst = min(c1, c2)
   if force || !valid0 || fcst < curc0 - 1e-9
    for i in 1:np
     nurse[ps[i], s] = fin[i]
    end
    return true
   end
   return false
  end
  function construct_rooms!(room)
   for s in 1:3:S
    local pd = [p for p in 1:nP if onE[p, s]]
    local used = zeros(Int, nR)
    local nF = zeros(Int, nR)
    local nM = zeros(Int, nR)
    local mxA = fill(-Inf, nR)
    local mnA = fill(Inf, nR)
    local done = falses(nP)
    local prv = zeros(Int, nP)
    for p in pd
     if s == 1
      prv[p] = prev0[p]
     elseif s >= 4 && onE[p, s - 3]
      prv[p] = room[p, s - 3]
     end
    end
    for p in pd
     local pr = prv[p]
     if pr > 0 && used[pr] < beds[pr]
      used[pr] += 1; room[p, s] = pr; done[p] = true
      if female[p]
       nF[pr] += 1
      else
       nM[pr] += 1
      end
      mxA[pr] = max(mxA[pr], age[p]); mnA[pr] = min(mnA[pr], age[p])
     end
    end
    local rest = [p for p in pd if !done[p]]
    sort!(rest, by = p -> (-age[p], p))
    for p in rest
     local bc = Inf
     local br = 0
     for r in 1:nR
      used[r] < beds[r] || continue
      local cc = eqc[p, r, s]
      if s == 1
       if bad0[p, r]
        cc += t0c[p]
       end
      elseif prv[p] > 0 && prv[p] != r
       cc += tpc[p, s]
      end
      if used[r] == 0
       for k in 0:2
        if s + k <= S && onW[p, s + k]
         cc += opcT[r, s + k]
        end
       end
      else
       if female[p] ? (nM[r] > 0 && nF[r] == 0) : (nF[r] > 0 && nM[r] == 0)
        cc += vgc[r, s]
       end
       cc += agxc[r, s] * (max(mxA[r], age[p]) - mxA[r]) + agnc[r, s] * (min(mnA[r], age[p]) - mnA[r])
      end
      if cc < bc - 1e-12
       bc = cc; br = r
      end
     end
     if br == 0
      local bslack = typemax(Int)
      for r in 1:nR
       if used[r] - beds[r] < bslack
        bslack = used[r] - beds[r]; br = r
       end
      end
     end
     used[br] += 1; room[p, s] = br
     if female[p]
      nF[br] += 1
     else
      nM[br] += 1
     end
     mxA[br] = max(mxA[br], age[p]); mnA[br] = min(mnA[br], age[p])
    end
   end
   return nothing
  end
  room = zeros(Int, nP, S); nurse = zeros(Int, nP, S)
  construct_rooms!(room)
  for s in 1:S
   opt_shift!(s, room, nurse, deadline, true)
  end
  fobj = build!(room, nurse)
  viol = violation()
  out = Dict{String,Float64}()
  for i in 1:nv
   out[vnames[i]] = vals[i]
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("improved" => false, "obj" => fobj, "viol" => viol))
 end
 return _kern(lr, primal_cfg, :recover, nothing)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 function _kern(lr, cfg, mode::Symbol, insol)
  t0 = time()
  budget = 30.0
  if haskey(cfg, "max_runtime_sec")
   bbq = tryparse(Float64, string(cfg["max_runtime_sec"]))
   if bbq !== nothing
    budget = bbq
   end
  end
  deadline = t0 + max(0.2 * budget, min(0.9 * budget, budget - 3.0))
  mdl = lr.original.model
  vnames = lr.original.variable_names
  nv = length(vnames)
  vidx = Dict{String,Int}()
  for i in 1:nv
   vidx[string(vnames[i])] = i
  end
  ref2i = Dict{VariableRef,Int}()
  binv = falses(nv)
  for v in all_variables(mdl)
   k = get(vidx, name(v), 0)
   if k > 0
    ref2i[v] = k
    if is_binary(v)
     binv[k] = true
    end
   end
  end
  objc = zeros(nv)
  for (v, c) in objective_function(mdl).terms
   k = get(ref2i, v, 0)
   if k > 0
    objc[k] += c
   end
  end
  prefs = [("vio_fair_shift_", 12, 3), ("vio_fair_", 13, 2), ("vio_gender_", 5, 2), ("vio_skill_", 9, 2), ("vio_load_", 11, 2), ("f_in_room_", 3, 2), ("m_in_room_", 4, 2), ("in_room_", 14, 3), ("age_group_max_", 7, 2), ("age_group_min_", 8, 2), ("ever_assigned_", 10, 2), ("both_rooms_", 16, 4), ("trans_", 6, 2), ("dist_", 15, 2), ("y_", 1, 3), ("x_", 2, 3)]
  vkind = zeros(Int, nv)
  vtup = [Int[] for _ in 1:nv]
  for i in 1:nv
   nm = string(vnames[i])
   for (pf, kd, ln) in prefs
    if startswith(nm, pf)
     parts = split(nm[length(pf)+1:end], '_')
     tv = Int[]
     for tq in parts
      q = tryparse(Int, tq)
      if q === nothing
       break
      end
      push!(tv, q)
     end
     if length(tv) == ln && length(parts) == ln
      okk = kd == 6 ? (tv[1] >= 1 && tv[2] >= 0) : all(z -> z >= 1, tv)
      if okk
       vkind[i] = kd
       vtup[i] = tv
      end
     end
     break
    end
   end
  end
  dP = 1; dR = 1; dN = 1; dS = 1
  for i in 1:nv
   kd = vkind[i]; tv = vtup[i]
   if kd == 1
    dP = max(dP, tv[1]); dR = max(dR, tv[2]); dS = max(dS, tv[3])
   elseif kd == 2
    dP = max(dP, tv[1]); dN = max(dN, tv[2]); dS = max(dS, tv[3])
   elseif kd == 14
    dN = max(dN, tv[1]); dR = max(dR, tv[2]); dS = max(dS, tv[3])
   elseif kd == 11 || kd == 15
    dN = max(dN, tv[1]); dS = max(dS, tv[2])
   elseif kd == 3 || kd == 4 || kd == 5 || kd == 7 || kd == 8
    dR = max(dR, tv[1]); dS = max(dS, tv[2])
   elseif kd == 10
    dP = max(dP, tv[1]); dN = max(dN, tv[2])
   elseif kd == 12
    dN = max(dN, tv[1], tv[2]); dS = max(dS, tv[3])
   elseif kd == 13
    dN = max(dN, tv[1], tv[2])
   elseif kd == 16
    dN = max(dN, tv[1]); dR = max(dR, tv[2], tv[3]); dS = max(dS, tv[4])
   elseif kd == 6 || kd == 9
    dP = max(dP, tv[1]); dS = max(dS, tv[2])
   end
  end
  nP = dP; nR = dR; nN = dN; S = dS
  yI = zeros(Int, nP, nR, S); xI = zeros(Int, nP, nN, S)
  onE = falses(nP, S); onW = falses(nP, S); works = falses(nN, S)
  eqc = zeros(nP, nR, S); agxc = zeros(nR, S); agnc = zeros(nR, S); vgc = zeros(nR, S)
  skc = zeros(nP, S); evc = zeros(nP, nN); vlc = zeros(nN, S)
  fsc = zeros(nN, nN, S); fc = zeros(nN, nN); irc = zeros(nN, nR, S); dc = zeros(nN, S)
  t0c = zeros(nP); tpc = zeros(nP, S)
  for i in 1:nv
   kd = vkind[i]
   kd == 0 && continue
   tv = vtup[i]; c = objc[i]
   if kd == 1
    yI[tv[1], tv[2], tv[3]] = i; onE[tv[1], tv[3]] = true; eqc[tv[1], tv[2], tv[3]] = c
   elseif kd == 2
    xI[tv[1], tv[2], tv[3]] = i; onW[tv[1], tv[3]] = true
   elseif kd == 5
    vgc[tv[1], tv[2]] = c
   elseif kd == 6
    if tv[2] == 0
     t0c[tv[1]] = c
    elseif tv[2] + 1 <= S
     tpc[tv[1], tv[2] + 1] = c
    end
   elseif kd == 7
    agxc[tv[1], tv[2]] = c
   elseif kd == 8
    agnc[tv[1], tv[2]] = c
   elseif kd == 9
    skc[tv[1], tv[2]] = c
   elseif kd == 10
    evc[tv[1], tv[2]] = c
   elseif kd == 11
    vlc[tv[1], tv[2]] = c; works[tv[1], tv[2]] = true
   elseif kd == 12
    fsc[tv[1], tv[2], tv[3]] = c
   elseif kd == 13
    fc[tv[1], tv[2]] = c
   elseif kd == 14
    irc[tv[1], tv[2], tv[3]] = c; works[tv[1], tv[3]] = true
   elseif kd == 15
    dc[tv[1], tv[2]] = c; works[tv[1], tv[2]] = true
   end
  end
  rN = String[]; rG = Int[]; rS = Int[]; rR = Float64[]
  rV = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}()
  for (F, St) in list_of_constraint_types(mdl)
   F <: GenericAffExpr || continue
   for cref in all_constraints(mdl, F, St)
    co = constraint_object(cref)
    st = co.set
    sense = 0; rhs = 0.0
    if st isa MOI.LessThan
     sense = 1; rhs = Float64(st.upper)
    elseif st isa MOI.GreaterThan
     sense = 2; rhs = Float64(st.lower)
    elseif st isa MOI.EqualTo
     sense = 3; rhs = Float64(st.value)
    end
    sense == 0 && continue
    fn = co.func
    rhs -= Float64(fn.constant)
    vs = Int[]; cs = Float64[]
    for (v, c) in fn.terms
     k = get(ref2i, v, 0)
     if k > 0
      push!(vs, k); push!(cs, Float64(c))
     end
    end
    nm = name(cref)
    g = 0
    if startswith(nm, "c")
     us = findfirst(isequal('_'), nm)
     if us !== nothing && us > 2
      q = tryparse(Int, nm[2:us-1])
      if q !== nothing
       g = q
      end
     end
    end
    push!(rN, nm); push!(rG, g); push!(rS, sense); push!(rR, rhs); push!(rV, vs); push!(rC, cs)
   end
  end
  nrow = length(rG)
  byG = [Int[] for _ in 1:30]
  for ri in 1:nrow
   if 1 <= rG[ri] <= 30
    push!(byG[rG[ri]], ri)
   end
  end
  bedsF = fill(Inf, nR)
  for ri in byG[11]
   rr = 0
   for v in rV[ri]
    if vkind[v] == 1
     rr = vtup[v][2]; break
    end
   end
   if rr == 0
    parts = split(rN[ri], '_')
    if length(parts) >= 2
     q = tryparse(Int, parts[2])
     if q !== nothing
      rr = q
     end
    end
   end
   if 1 <= rr <= nR
    bedsF[rr] = min(bedsF[rr], rR[ri])
   end
  end
  beds = [isfinite(bedsF[r]) ? max(0, floor(Int, bedsF[r] + 1e-9)) : nP for r in 1:nR]
  age = zeros(nP); female = falses(nP)
  for ri in byG[16]
   vs = rV[ri]
   for j in eachindex(vs)
    if vkind[vs[j]] == 1
     age[vtup[vs[j]][1]] = abs(rC[ri][j])
    end
   end
  end
  for ri in byG[12]
   pp = 0; fem = false
   for v in rV[ri]
    if vkind[v] == 1
     pp = vtup[v][1]
    elseif vkind[v] == 3
     fem = true
    end
   end
   if pp > 0 && fem
    female[pp] = true
   end
  end
  bad0 = falses(nP, nR)
  for ri in byG[15]
   for v in rV[ri]
    if vkind[v] == 1
     bad0[vtup[v][1], vtup[v][2]] = true
    end
   end
  end
  prev0 = zeros(Int, nP)
  for p in 1:nP
   if any(bad0[p, r] for r in 1:nR)
    cnd = [r for r in 1:nR if !bad0[p, r]]
    if length(cnd) == 1
     prev0[p] = cnd[1]
    end
   end
  end
  hasSk = falses(nP, S); qual = falses(nP, nN, S)
  for ri in byG[21]
   pp = 0; ss = 0
   for v in rV[ri]
    if vkind[v] == 9
     pp = vtup[v][1]; ss = vtup[v][2]
    end
   end
   if pp == 0
    for v in rV[ri]
     if vkind[v] == 2
      pp = vtup[v][1]; ss = vtup[v][3]; break
     end
    end
   end
   (pp == 0 || ss < 1 || ss > S) && continue
   hasSk[pp, ss] = true
   for v in rV[ri]
    if vkind[v] == 2
     qual[pp, vtup[v][2], ss] = true
    end
   end
  end
  nprev = falses(nP, nN)
  for ri in byG[22]
   if rS[ri] == 3 && length(rV[ri]) == 1 && vkind[rV[ri][1]] == 10
    tv = vtup[rV[ri][1]]
    nprev[tv[1], tv[2]] = true
   end
  end
  wl = zeros(nP, S); maxl = zeros(nN, S)
  for ri in byG[23]
   nn = 0; ss = 0
   for v in rV[ri]
    if vkind[v] == 11
     nn = vtup[v][1]; ss = vtup[v][2]
    end
   end
   nn == 0 && continue
   maxl[nn, ss] = rR[ri]
   vs = rV[ri]
   for j in eachindex(vs)
    if vkind[vs[j]] == 2
     wl[vtup[vs[j]][1], ss] = rC[ri][j]
    end
   end
  end
  wI = zeros(nR, nN, S); wB = zeros(nR, nR, nN, S)
  for ri in byG[28]
   cd = 0.0; nn = 0; ss = 0
   vs = rV[ri]
   for j in eachindex(vs)
    if vkind[vs[j]] == 15
     cd = rC[ri][j]; nn = vtup[vs[j]][1]; ss = vtup[vs[j]][2]
    end
   end
   (nn == 0 || cd == 0.0) && continue
   for j in eachindex(vs)
    kv = vkind[vs[j]]; tv = vtup[vs[j]]
    if kv == 14
     wI[tv[2], nn, ss] += -rC[ri][j] / cd
    elseif kv == 16
     wB[tv[2], tv[3], nn, ss] += -rC[ri][j] / cd
    end
   end
  end
  NsL = [[n for n in 1:nN if works[n, s]] for s in 1:S]
  opcT = zeros(nR, S)
  for t in 1:S
   isempty(NsL[t]) && continue
   for r in 1:nR
    opcT[r, t] = minimum([irc[n, r, t] + dc[n, t] * wI[r, n, t] for n in NsL[t]])
   end
  end
  stages = [([12], [3, 4], false), ([13], [5], false), ([14, 15], [6], false), ([16], [7], false), ([17, 18, 19], [8], true), ([22], [10], false), ([21], [9], false), ([23], [11], false), ([24], [12], false), ([25], [13], false), ([26], [14], false), ([27], [16], false), ([28], [15], false)]
  stRows = Vector{Vector{Tuple{Int,Int}}}()
  stMax = Bool[]
  for (grs, kds, mx) in stages
   lst = Tuple{Int,Int}[]
   for g in grs, ri in byG[g]
    vs = rV[ri]
    for j in eachindex(vs)
     if vkind[vs[j]] in kds
      push!(lst, (ri, j)); break
     end
    end
   end
   push!(stRows, lst); push!(stMax, mx)
  end
  vals = zeros(nv); lbv = zeros(nv); ubv = fill(Inf, nv); touched = falses(nv)
  function build!(room, nurse)
   fill!(vals, 0.0)
   for p in 1:nP, s in 1:S
    if onE[p, s] && room[p, s] > 0
     local i1 = yI[p, room[p, s], s]
     if i1 > 0
      vals[i1] = 1.0
     end
    end
    if onW[p, s] && nurse[p, s] > 0
     local i2 = xI[p, nurse[p, s], s]
     if i2 > 0
      vals[i2] = 1.0
     end
    end
   end
   for st in eachindex(stRows)
    local tl = Int[]
    for (ri, tj) in stRows[st]
     local vs = rV[ri]
     local cs = rC[ri]
     local tg = vs[tj]
     local ct = cs[tj]
     ct == 0.0 && continue
     if !touched[tg]
      touched[tg] = true; lbv[tg] = 0.0; ubv[tg] = Inf; push!(tl, tg)
     end
     local A = 0.0
     for j in eachindex(vs)
      j == tj && continue
      A += cs[j] * vals[vs[j]]
     end
     local bnd = (rR[ri] - A) / ct
     local sn = rS[ri]
     if sn == 3
      lbv[tg] = max(lbv[tg], bnd); ubv[tg] = min(ubv[tg], bnd)
     elseif (sn == 1 && ct < 0) || (sn == 2 && ct > 0)
      lbv[tg] = max(lbv[tg], bnd)
     else
      ubv[tg] = min(ubv[tg], bnd)
     end
    end
    for tg in tl
     touched[tg] = false
     local v = stMax[st] ? (isfinite(ubv[tg]) ? max(0.0, ubv[tg]) : 0.0) : max(0.0, lbv[tg])
     if binv[tg]
      v = v > 1e-6 ? 1.0 : 0.0
     end
     vals[tg] = v
    end
   end
   local ob = 0.0
   for i in 1:nv
    ob += objc[i] * vals[i]
   end
   return ob
  end
  function violation()
   local worst = 0.0
   for ri in 1:nrow
    local A = 0.0
    local vs = rV[ri]
    local cs = rC[ri]
    for j in eachindex(vs)
     A += cs[j] * vals[vs[j]]
    end
    local sn = rS[ri]
    local b = rR[ri]
    local vv = sn == 1 ? A - b : (sn == 2 ? b - A : abs(A - b))
    if vv > worst
     worst = vv
    end
   end
   return worst
  end
  Lb = zeros(nN); relb = zeros(nN); crb = zeros(Int, nN, nR); Tb = zeros(nN)
  function opt_shift!(s, room, nurse, dl, force)
   local ps = [p for p in 1:nP if onW[p, s] && any(xI[p, n, s] > 0 for n in NsL[s])]
   isempty(ps) && return false
   local ns = NsL[s]
   local e = s - (s - 1) % 3
   local np = length(ps)
   local prm = [onE[ps[i], e] ? room[ps[i], e] : 0 for i in 1:np]
   local alw = [[n for n in ns if xI[ps[i], n, s] > 0] for i in 1:np]
   local cntx = zeros(Int, np, nN)
   for i in 1:np, s2 in 1:S
    s2 == s && continue
    local n2 = nurse[ps[i], s2]
    if n2 > 0
     cntx[i, n2] += 1
    end
   end
   local Tex = zeros(nN)
   for p in 1:nP, s2 in 1:S
    s2 == s && continue
    local n3 = nurse[p, s2]
    if n3 > 0 && maxl[n3, s2] > 0
     Tex[n3] += wl[p, s2] / maxl[n3, s2]
    end
   end
   function sobj(av)
    fill!(Lb, 0.0); fill!(crb, 0)
    local c = 0.0
    for i in 1:np
     local n = av[i]
     n == 0 && continue
     local p = ps[i]
     Lb[n] += wl[p, s]
     if prm[i] > 0
      crb[n, prm[i]] += 1
     end
     if hasSk[p, s] && !qual[p, n, s]
      c += skc[p, s]
     end
     if !nprev[p, n] && cntx[i, n] == 0
      c += evc[p, n]
     end
    end
    for n in ns
     local ml = maxl[n, s]
     if Lb[n] > ml
      c += vlc[n, s] * (Lb[n] - ml)
     end
     relb[n] = ml > 0 ? Lb[n] / ml : 0.0
     local d = dc[n, s]
     for r in 1:nR
      crb[n, r] > 0 || continue
      c += irc[n, r, s] + d * wI[r, n, s]
      if d != 0.0
       for r2 in 1:nR
        if r2 != r && crb[n, r2] > 0
         c += d * wB[r, r2, n, s]
        end
       end
      end
     end
    end
    for n in ns, n2 in ns
     local df = relb[n] - relb[n2]
     if df > 0
      c += fsc[n, n2, s] * df
     end
    end
    for n in 1:nN
     Tb[n] = Tex[n]
    end
    for n in ns
     Tb[n] += relb[n]
    end
    for n in 1:nN, n2 in 1:nN
     local df2 = Tb[n] - Tb[n2]
     if df2 > 0
      c += fc[n, n2] * df2
     end
    end
    return c
   end
   local cur = [nurse[ps[i], s] for i in 1:np]
   local valid0 = true
   for i in 1:np
    if !(cur[i] in alw[i])
     cur[i] = alw[i][1]; valid0 = false
    end
   end
   local curc0 = sobj(cur)
   local rooms_here = unique(prm)
   local blocks = [[i for i in 1:np if prm[i] == r] for r in rooms_here]
   local nb = length(blocks)
   local bal = [[n for n in ns if all(n in alw[i] for i in bl)] for bl in blocks]
   function pls!(av, acst)
    local it = 0
    local improved = true
    while improved && it < 30 && time() < dl
     improved = false
     it += 1
     for i in 1:np
      local old = av[i]
      for n in alw[i]
       n == old && continue
       av[i] = n
       local c = sobj(av)
       if c < acst - 1e-9
        acst = c; old = n; improved = true
       else
        av[i] = old
       end
      end
     end
     for b in 1:nb
      local bl = blocks[b]
      for n1 in unique([av[i] for i in bl])
       local mv = [i for i in bl if av[i] == n1]
       for n2 in bal[b]
        n2 == n1 && continue
        for i in mv
         av[i] = n2
        end
        local c = sobj(av)
        if c < acst - 1e-9
         acst = c; improved = true
         break
        else
         for i in mv
          av[i] = n1
         end
        end
       end
      end
     end
     if np <= 40
      for i in 1:np-1, j in i+1:np
       av[i] == av[j] && continue
       (av[j] in alw[i] && av[i] in alw[j]) || continue
       local ai = av[i]
       av[i] = av[j]; av[j] = ai
       local c = sobj(av)
       if c < acst - 1e-9
        acst = c; improved = true
       else
        av[j] = av[i]; av[i] = ai
       end
      end
     end
    end
    return acst
   end
   local best = copy(cur)
   local bestc = curc0
   local a = zeros(Int, np)
   if !any(isempty, bal)
    local tot = 1.0
    for b in 1:nb
     tot *= length(bal[b])
    end
    if tot <= 20000
     local idx = ones(Int, nb)
     local cnt = 0
     while true
      for b in 1:nb, i in blocks[b]
       a[i] = bal[b][idx[b]]
      end
      local c = sobj(a)
      if c < bestc - 1e-9
       bestc = c; best .= a
      end
      cnt += 1
      if (cnt & 255) == 0 && time() > dl
       break
      end
      local bq = 1
      while bq <= nb
       idx[bq] += 1
       if idx[bq] <= length(bal[bq])
        break
       end
       idx[bq] = 1
       bq += 1
      end
      bq > nb && break
     end
    else
     local ldv = [sum(wl[ps[i], s] for i in bl) for bl in blocks]
     local ord = sortperm(ldv, rev = true)
     fill!(a, 0)
     for b in ord
      local bcst = Inf
      local bn = bal[b][1]
      for n in bal[b]
       for i in blocks[b]
        a[i] = n
       end
       local c = sobj(a)
       if c < bcst - 1e-12
        bcst = c; bn = n
       end
      end
      for i in blocks[b]
       a[i] = bn
      end
     end
     local ac = sobj(a)
     local imp = true
     while imp && time() < dl
      imp = false
      for b in 1:nb
       local old = a[blocks[b][1]]
       for n in bal[b]
        n == old && continue
        for i in blocks[b]
         a[i] = n
        end
        local c = sobj(a)
        if c < ac - 1e-9
         ac = c; old = n; imp = true
        else
         for i in blocks[b]
          a[i] = old
         end
        end
       end
      end
     end
     if ac < bestc - 1e-9
      bestc = ac; best .= a
     end
    end
   end
   local c1 = pls!(best, bestc)
   local alt = copy(cur)
   local c2 = pls!(alt, curc0)
   local fin = c1 <= c2 ? best : alt
   local fcst = min(c1, c2)
   if force || !valid0 || fcst < curc0 - 1e-9
    for i in 1:np
     nurse[ps[i], s] = fin[i]
    end
    return true
   end
   return false
  end
  function day_cands(s, room, K, dl, nodeLim)
   local pd = [p for p in 1:nP if onE[p, s]]
   local mm = length(pd)
   local cands = Vector{Vector{Int}}()
   if mm == 0 || sum(beds) < mm
    return pd, cands
   end
   local ic = zeros(mm, nR)
   for i in 1:mm
    local p = pd[i]
    for r in 1:nR
     local cc = eqc[p, r, s]
     if s == 1
      if bad0[p, r]
       cc += t0c[p]
      end
     elseif s >= 4 && onE[p, s - 3] && room[p, s - 3] != r
      cc += tpc[p, s]
     end
     if s + 3 <= S && onE[p, s + 3] && room[p, s + 3] != r
      cc += tpc[p, s + 3]
     end
     ic[i, r] = cc
    end
   end
   local onk = falses(mm, 3)
   for i in 1:mm, k in 0:2
    if s + k <= S && onW[pd[i], s + k]
     onk[i, k + 1] = true
    end
   end
   local ord = sortperm([maximum(ic[i, :]) - minimum(ic[i, :]) for i in 1:mm], rev = true)
   local suf = zeros(mm + 1)
   for dd in mm:-1:1
    suf[dd] = suf[dd + 1] + minimum(ic[ord[dd], :])
   end
   local rord = [sortperm(ic[i, :]) for i in 1:mm]
   local used = zeros(Int, nR)
   local nF = zeros(Int, nR)
   local nM = zeros(Int, nR)
   local mxA = fill(-Inf, nR)
   local mnA = fill(Inf, nR)
   local occ = zeros(Int, nR, 3)
   local asg = zeros(Int, mm)
   local topc = Float64[]
   local nodes = Ref(0)
   local stopf = Ref(false)
   function rcost(r)
    used[r] == 0 && return 0.0
    local c = agxc[r, s] * mxA[r] + agnc[r, s] * mnA[r]
    if nF[r] > 0 && nM[r] > 0
     c += vgc[r, s]
    end
    for k in 1:3
     if occ[r, k] > 0 && s + k - 1 <= S
      c += opcT[r, s + k - 1]
     end
    end
    return c
   end
   function dfs(dd, partial)
    nodes[] += 1
    if dd > mm
     local pos = searchsortedfirst(topc, partial)
     insert!(topc, pos, partial)
     insert!(cands, pos, copy(asg))
     if length(topc) > K
      pop!(topc); pop!(cands)
     end
     return nothing
    end
    if stopf[] || nodes[] > nodeLim || ((nodes[] & 1023) == 0 && time() > dl)
     stopf[] = true
     return nothing
    end
    local i = ord[dd]
    local p = pd[i]
    for r in rord[i]
     used[r] >= beds[r] && continue
     local before = rcost(r)
     local om = mxA[r]
     local onv = mnA[r]
     used[r] += 1
     if female[p]
      nF[r] += 1
     else
      nM[r] += 1
     end
     mxA[r] = max(om, age[p]); mnA[r] = min(onv, age[p])
     for k in 1:3
      if onk[i, k]
       occ[r, k] += 1
      end
     end
     local np2 = partial + ic[i, r] + rcost(r) - before
     local thr = length(topc) < K ? Inf : topc[end]
     if np2 + suf[dd + 1] < thr - 1e-9
      asg[i] = r
      dfs(dd + 1, np2)
     end
     used[r] -= 1
     if female[p]
      nF[r] -= 1
     else
      nM[r] -= 1
     end
     mxA[r] = om; mnA[r] = onv
     for k in 1:3
      if onk[i, k]
       occ[r, k] -= 1
      end
     end
     stopf[] && return nothing
    end
    return nothing
   end
   dfs(1, 0.0)
   return pd, cands
  end
  room = zeros(Int, nP, S); nurse = zeros(Int, nP, S)
  for p in 1:nP, s in 1:S
   if onE[p, s]
    for r in 1:nR
     ii = yI[p, r, s]
     if ii > 0 && Float64(get(insol, vnames[ii], 0.0)) > 0.5
      room[p, s] = r
     end
    end
   end
   if onW[p, s]
    for n in 1:nN
     ii = xI[p, n, s]
     if ii > 0 && Float64(get(insol, vnames[ii], 0.0)) > 0.5
      nurse[p, s] = n
     end
    end
   end
  end
  complete = true
  for p in 1:nP, s in 1:S
   if (onE[p, s] && room[p, s] == 0) || (onW[p, s] && nurse[p, s] == 0)
    complete = false
   end
  end
  if complete
   function lsearch!(room, nurse, cobj, K0, Kmax, dl, dmask, smask, pmask, maxpass)
    local Kc, improved, pdv, cands, oldR, se, oldN, nob, oldc, sh, oldv, linked, feas, bq, bsc, ee, rp, sc, npass
    Kc = K0
    npass = 0
    while time() < dl
     npass += 1
     improved = false
     for s in 1:3:S
      dmask[s] || continue
      time() > dl && break
      pdv, cands = day_cands(s, room, Kc, dl, 200000)
      isempty(cands) && continue
      oldR = [room[p, s] for p in pdv]
      se = min(s + 2, S)
      oldN = nurse[:, s:se]
      for cand in cands
       time() > dl && break
       all(cand[i] == oldR[i] for i in eachindex(pdv)) && continue
       for i in eachindex(pdv)
        room[pdv[i], s] = cand[i]
       end
       for t in s:se
        opt_shift!(t, room, nurse, dl, false)
       end
       nob = build!(room, nurse)
       if nob < cobj - 1e-7
        cobj = nob; improved = true
        break
       else
        for i in eachindex(pdv)
         room[pdv[i], s] = oldR[i]
        end
        nurse[:, s:se] .= oldN
       end
      end
     end
     for s in 1:S
      smask[s] || continue
      time() > dl && break
      oldc = nurse[:, s]
      if opt_shift!(s, room, nurse, dl, false)
       nob = build!(room, nurse)
       if nob < cobj - 1e-7
        cobj = nob; improved = true
       else
        nurse[:, s] .= oldc
       end
      end
     end
     for p in 1:nP
      pmask[p] || continue
      time() > dl && break
      for n in 1:nN
       (nprev[p, n] || evc[p, n] <= 0.0) && continue
       sh = [s for s in 1:S if nurse[p, s] == n]
       isempty(sh) && continue
       oldv = nurse[p, :]
       linked = [nprev[p, q] || (q != n && any(nurse[p, s2] == q for s2 in 1:S)) for q in 1:nN]
       feas = true
       for s in sh
        bq = 0; bsc = Inf
        ee = s - (s - 1) % 3
        rp = onE[p, ee] ? room[p, ee] : 0
        for q in NsL[s]
         (q == n || xI[p, q, s] == 0) && continue
         sc = linked[q] ? 0.0 : evc[p, q]
         if rp > 0 && any(nurse[p2, s] == q && onE[p2, ee] && room[p2, ee] == rp for p2 in 1:nP)
          sc -= 0.5 * irc[q, rp, s] + 1e-6
         end
         if sc < bsc
          bsc = sc; bq = q
         end
        end
        if bq == 0
         feas = false
         break
        end
        nurse[p, s] = bq
       end
       if feas
        nob = build!(room, nurse)
        if nob < cobj - 1e-7
         cobj = nob; improved = true
         continue
        end
       end
       nurse[p, :] .= oldv
      end
     end
     if !improved
      Kc >= Kmax && break
      Kc = min(Kmax, 2 * Kc + 4)
     end
     npass >= maxpass && break
    end
    return cobj
   end
   allD = trues(S); allP = trues(nP)
   curobj = build!(room, nurse)
   curobj = lsearch!(room, nurse, curobj, 6, 48, deadline, allD, allD, allP, 1000000)
   bestR = copy(room); bestN = copy(nurse); bestobj = curobj
   curR = copy(room); curN = copy(nurse); cobjI = curobj
   PE = Tuple{Int,Int}[]
   for p in 1:nP, s in 1:3:S
    if onE[p, s]
     push!(PE, (p, s))
    end
   end
   PW = Tuple{Int,Int}[]
   for p in 1:nP, s in 1:S
    if onW[p, s] && count(n -> xI[p, n, s] > 0, NsL[s]) >= 2
     push!(PW, (p, s))
    end
   end
   rs = Ref(UInt64(0x2545F4914F6CDD1D))
   function rnd(m)
    rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
    return Int((rs[] >> 33) % UInt64(max(m, 1))) + 1
   end
   dmask = falses(S); smask = falses(S); pmask = falses(nP)
   itI = 0; stall = 0; tS = time(); span = max(1e-3, deadline - tS)
   while time() < deadline && (!isempty(PE) || !isempty(PW))
    itI += 1
    fill!(dmask, false); fill!(smask, false); fill!(pmask, false)
    nmv = rnd(2 + min(3, div(stall, 60)))
    dayset = falses(S)
    for mv in 1:nmv
     kind = rnd(10)
     if kind <= 5 && !isempty(PE)
      (p, s) = PE[rnd(length(PE))]
      r0 = room[p, s]
      r = rnd(nR)
      (r == r0 || beds[r] == 0) && continue
      tlist = [s]
      t = s + 3
      while t <= S && onE[p, t] && room[p, t] == r0
       push!(tlist, t); t += 3
      end
      if rnd(2) == 1
       t = s - 3
       while t >= 1 && onE[p, t] && room[p, t] == r0
        push!(tlist, t); t -= 3
       end
      end
      pmask[p] = true
      for t2 in tlist
       occ = [q for q in 1:nP if onE[q, t2] && room[q, t2] == r]
       if length(occ) >= beds[r]
        q = occ[rnd(length(occ))]
        room[q, t2] = r0
        pmask[q] = true
       end
       room[p, t2] = r
       dmask[t2] = true
       if t2 - 3 >= 1
        dmask[t2 - 3] = true
       end
       if t2 + 3 <= S
        dmask[t2 + 3] = true
       end
       for k2 in 0:2
        if t2 + k2 <= S
         dayset[t2 + k2] = true
         smask[t2 + k2] = true
        end
       end
      end
     elseif kind <= 7 && !isempty(PE)
      (p, s) = PE[rnd(length(PE))]
      rp0 = room[p, s]
      qs = [q for q in 1:nP if q != p && onE[q, s] && room[q, s] != rp0]
      isempty(qs) && continue
      q = qs[rnd(length(qs))]
      rq0 = room[q, s]
      pmask[p] = true; pmask[q] = true
      t = s
      while t <= S && onE[p, t] && onE[q, t] && room[p, t] == rp0 && room[q, t] == rq0
       room[p, t] = rq0; room[q, t] = rp0
       dmask[t] = true
       if t - 3 >= 1
        dmask[t - 3] = true
       end
       if t + 3 <= S
        dmask[t + 3] = true
       end
       for k2 in 0:2
        if t + k2 <= S
         dayset[t + k2] = true
         smask[t + k2] = true
        end
       end
       t += 3
      end
     elseif !isempty(PW)
      (p, s) = PW[rnd(length(PW))]
      al = [n for n in NsL[s] if xI[p, n, s] > 0 && n != nurse[p, s]]
      isempty(al) && continue
      n = al[rnd(length(al))]
      e = s - (s - 1) % 3
      smask[s] = true
      dmask[e] = true
      pmask[p] = true
      if rnd(2) == 1
       if onE[p, e]
        rp = room[p, e]
        for q in 1:nP
         if onW[q, s] && onE[q, e] && room[q, e] == rp && xI[q, n, s] > 0
          nurse[q, s] = n
          pmask[q] = true
         end
        end
       end
      end
      nurse[p, s] = n
     end
    end
    for t2 in 1:S
     if dayset[t2]
      opt_shift!(t2, room, nurse, deadline, false)
     end
    end
    nob = build!(room, nurse)
    nob = lsearch!(room, nurse, nob, 4, 8, deadline, dmask, smask, pmask, 3)
    if nob < bestobj - 1e-7
     nob = lsearch!(room, nurse, nob, 4, 8, deadline, allD, allD, allP, 1000000)
    end
    frac = (time() - tS) / span
    thr = 0.003 * abs(bestobj) * max(0.0, 1.0 - frac)
    if nob < bestobj - 1e-7
     bestobj = nob; bestR .= room; bestN .= nurse; stall = 0
     cobjI = nob; curR .= room; curN .= nurse
    else
     stall += 1
     if nob < cobjI + thr
      cobjI = nob; curR .= room; curN .= nurse
     else
      room .= curR; nurse .= curN
     end
     if stall % 150 == 0
      room .= bestR; nurse .= bestN; curR .= bestR; curN .= bestN; cobjI = bestobj
     end
    end
   end
   room .= bestR; nurse .= bestN
  end
  out = Dict{String,Float64}()
  inobj = 0.0
  for i in 1:nv
   inobj += objc[i] * Float64(get(insol, vnames[i], 0.0))
  end
  fobj = Inf
  viol = Inf
  if complete
   fobj = build!(room, nurse)
   viol = violation()
  end
  if !complete || viol > 1e-6 || !(fobj < inobj - 1e-9)
   for (kk, vv) in insol
    out[string(kk)] = Float64(vv)
   end
   for i in 1:nv
    if !haskey(out, vnames[i])
     out[vnames[i]] = 0.0
    end
   end
   return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("improved" => false, "obj" => inobj))
  end
  for i in 1:nv
   out[vnames[i]] = vals[i]
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => out, "diagnostics" => Dict{String,Any}("improved" => true, "obj" => fobj, "viol" => viol))
 end
 return _kern(lr, primal_cfg, :improve, feasible_solution)
end