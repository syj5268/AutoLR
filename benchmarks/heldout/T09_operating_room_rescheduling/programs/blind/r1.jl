function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 t0 = time()
 budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
 stop = t0 + max(0.05, 0.4 * budget)
 model = lr.original.model
 vars = all_variables(model)
 nv = length(vars)
 vidx = Dict{VariableRef,Int}()
 vnm = Vector{String}(undef, nv)
 for i0 in 1:nv
  vidx[vars[i0]] = i0
  vnm[i0] = name(vars[i0])
 end
 pint(str) = (pv = tryparse(Int, str); pv === nothing ? 0 : pv)
 nQ0 = 0; nB0 = 0; nK0 = 0; nS0 = 0; nR0 = 0; oP0 = 0
 xlist = Tuple{Int,Int,Int,Int}[]
 zlist = Tuple{Int,Int,Int}[]
 flist = Tuple{Int,String,Int}[]
 for i0 in 1:nv
  nm0 = vnm[i0]
  if startswith(nm0, "x_")
   ps0 = split(nm0, "_")
   if length(ps0) == 4
    q1 = pint(ps0[2]); b1 = pint(ps0[3]); k1 = pint(ps0[4])
    if q1 > 0 && b1 > 0 && k1 > 0
     push!(xlist, (i0, q1, b1, k1))
     nQ0 = max(nQ0, q1); nB0 = max(nB0, b1); nK0 = max(nK0, k1)
     continue
    end
   end
  elseif startswith(nm0, "z_")
   ps0 = split(nm0, "_")
   if length(ps0) == 3
    p1 = pint(ps0[2]); p2 = pint(ps0[3])
    if p1 > 0 && p2 > 0
     push!(zlist, (i0, p1, p2))
     continue
    end
   end
  end
  if nm0 == "oPACU"
   oP0 = i0
   continue
  end
  br0 = findfirst(isequal('['), nm0)
  if br0 !== nothing && br0 > 1 && endswith(nm0, "]")
   id0 = pint(nm0[br0+1:end-1])
   if id0 > 0
    f0 = String(nm0[1:br0-1])
    push!(flist, (i0, f0, id0))
    if f0 == "s" || f0 == "g" || f0 == "cPACU"
     nQ0 = max(nQ0, id0)
    elseif f0 == "sS" || f0 == "eS" || f0 == "i"
     nS0 = max(nS0, id0)
    elseif f0 == "cB" || f0 == "oB"
     nB0 = max(nB0, id0)
    elseif f0 == "cR" || f0 == "oR"
     nR0 = max(nR0, id0)
    end
   end
  end
 end
 NQ = nQ0; NB = nB0; NK = nK0; NR = nR0; OPV = oP0
 KD = max(NK, 1)
 xvar = zeros(Int, NQ, NB, KD)
 xq = zeros(Int, nv); xb = zeros(Int, nv)
 for (i1, q1, b1, k1) in xlist
  xvar[q1, b1, k1] = i1; xq[i1] = q1; xb[i1] = b1
 end
 sv = zeros(Int, NQ); gv = zeros(Int, NQ); cPv = zeros(Int, NQ)
 cBv = zeros(Int, NB); oBv = zeros(Int, NB); cRv = zeros(Int, NR); oRv = zeros(Int, NR)
 cRid = zeros(Int, nv)
 for (i1, f1, id1) in flist
  if f1 == "s" && id1 <= NQ
   sv[id1] = i1
  elseif f1 == "g" && id1 <= NQ
   gv[id1] = i1
  elseif f1 == "cPACU" && id1 <= NQ
   cPv[id1] = i1
  elseif f1 == "cB" && id1 <= NB
   cBv[id1] = i1
  elseif f1 == "oB" && id1 <= NB
   oBv[id1] = i1
  elseif f1 == "cR" && id1 <= NR
   cRv[id1] = i1; cRid[i1] = id1
  elseif f1 == "oR" && id1 <= NR
   oRv[id1] = i1
  end
 end
 sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
 objf = objective_function(model)
 cvec = zeros(nv)
 for (v1, c1) in objf.terms
  cvec[vidx[v1]] += Float64(c1)
 end
 OBJC = Float64(objf.constant)
 SB = zeros(NB); EB = fill(1e12, NB); OmaxB = fill(Inf, NB); room = ones(Int, NB)
 ER = fill(1e12, NR); OmaxR = fill(Inf, NR); pac = [1e12, Inf]
 endlim = zeros(NQ, NB); allowed = trues(NQ, NB)
 D = zeros(NQ); dur = zeros(NQ); Sold = zeros(NQ); surg = zeros(Int, NQ)
 Tpre = zeros(NQ); Aop = zeros(NQ); busyc = zeros(NQ)
 rinds = Vector{Vector{Int}}(); rcoef = Vector{Vector{Float64}}(); rlo = Float64[]; rhi = Float64[]
 for (Fty, Sty) in list_of_constraint_types(model)
  Fty == AffExpr || continue
  for cref in all_constraints(model, Fty, Sty)
   co0 = constraint_object(cref)
   st0 = co0.set
   lo0 = -Inf; hi0 = Inf
   if st0 isa MOI.LessThan
    hi0 = Float64(st0.upper)
   elseif st0 isa MOI.GreaterThan
    lo0 = Float64(st0.lower)
   elseif st0 isa MOI.EqualTo
    lo0 = Float64(st0.value); hi0 = lo0
   elseif st0 isa MOI.Interval
    lo0 = Float64(st0.lower); hi0 = Float64(st0.upper)
   else
    continue
   end
   fn0 = co0.func
   cs0 = Float64(fn0.constant)
   lo0 -= cs0; hi0 -= cs0
   inds0 = Int[]; cfs0 = Float64[]
   for (v1, c1) in fn0.terms
    push!(inds0, vidx[v1]); push!(cfs0, Float64(c1))
   end
   push!(rinds, inds0); push!(rcoef, cfs0); push!(rlo, lo0); push!(rhi, hi0)
   ps0 = split(name(cref), "_")
   tg = ps0[1]; np0 = length(ps0)
   a2 = np0 >= 2 ? pint(ps0[2]) : 0
   a3 = np0 >= 3 ? pint(ps0[3]) : 0
   if tg == "c3" && np0 == 3
    if 1 <= a3 <= NQ && 1 <= a2 <= NB
     allowed[a3, a2] = false
    end
   elseif tg == "c6" || tg == "c10" || tg == "c15" || tg == "c21" || tg == "c11" || tg == "c13" || tg == "c14" || tg == "c12"
    for t1 in eachindex(inds0)
     ix = inds0[t1]
     qx = xq[ix]
     qx > 0 || continue
     cf = cfs0[t1]
     if tg == "c6"
      SB[xb[ix]] = lo0 - cf
     elseif tg == "c10"
      endlim[qx, xb[ix]] = hi0 - cf
     elseif tg == "c15"
      D[qx] = -cf
     elseif tg == "c21"
      dur[qx] = -cf
     elseif tg == "c11"
      Sold[qx] = cf
     elseif tg == "c13"
      Aop[qx] = -cf
     elseif tg == "c14"
      busyc[qx] = cf
     elseif tg == "c12"
      if np0 == 3 && qx == a3
       surg[qx] = a2
       Tpre[qx] = hi0 - cf
      end
     end
    end
   elseif tg == "c18" && 1 <= a2 <= NB
    for ix in inds0
     if cRid[ix] > 0
      room[a2] = cRid[ix]
     end
    end
   elseif tg == "c16" && 1 <= a2 <= NB
    EB[a2] = -lo0
   elseif tg == "c17" && 1 <= a2 <= NB
    OmaxB[a2] = hi0
   elseif tg == "c19" && 1 <= a2 <= NR
    ER[a2] = -lo0
   elseif tg == "c20" && 1 <= a2 <= NR
    OmaxR[a2] = hi0
   elseif tg == "c22"
    pac[1] = -lo0
   elseif tg == "c23"
    pac[2] = hi0
   end
  end
 end
 nS1 = nS0
 for q1 in 1:NQ
  nS1 = max(nS1, surg[q1])
 end
 NS = nS1
 sSv = zeros(Int, NS); eSv = zeros(Int, NS); iv = zeros(Int, NS)
 for (i1, f1, id1) in flist
  if id1 <= NS
   if f1 == "sS"
    sSv[id1] = i1
   elseif f1 == "eS"
    eSv[id1] = i1
   elseif f1 == "i"
    iv[id1] = i1
   end
  end
 end
 TS = [busyc[q1] - (Aop[q1] - Tpre[q1]) for q1 in 1:NQ]
 elect = [gv[q1] > 0 for q1 in 1:NQ]
 for q1 in 1:NQ, b1 in 1:NB
  if NK == 0 || xvar[q1, b1, 1] == 0
   allowed[q1, b1] = false
  end
 end
 sp_list = [Int[] for _ in 1:NS]
 for q1 in 1:NQ
  if surg[q1] > 0
   push!(sp_list[surg[q1]], q1)
  end
 end
 cx = zeros(NQ, NB, KD)
 for (i1, q1, b1, k1) in xlist
  cx[q1, b1, k1] = sgn * cvec[i1]
 end
 wcoef(jx) = jx > 0 ? sgn * cvec[jx] : 0.0
 ws = [wcoef(sv[q1]) for q1 in 1:NQ]; wg = [wcoef(gv[q1]) for q1 in 1:NQ]; wcP = [wcoef(cPv[q1]) for q1 in 1:NQ]
 wcB = [wcoef(cBv[b1]) for b1 in 1:NB]; woB = [wcoef(oBv[b1]) for b1 in 1:NB]
 wcR = [wcoef(cRv[r1]) for r1 in 1:NR]; woR = [wcoef(oRv[r1]) for r1 in 1:NR]
 wsS = [wcoef(sSv[s1]) for s1 in 1:NS]; weS = [wcoef(eSv[s1]) for s1 in 1:NS]; wi = [wcoef(iv[s1]) for s1 in 1:NS]
 woP = wcoef(OPV)
 EPf = pac[1]; OMPf = pac[2]
 sbuf = zeros(NQ); ordv = zeros(Int, NQ); blkof = zeros(Int, NQ)
 ptrb = zeros(Int, NB); ready = zeros(NB); surAv = fill(-Inf, max(NS, 1), NB); roomC = zeros(max(NR, 1))
 lbv = [has_lower_bound(v1) ? lower_bound(v1) : -Inf for v1 in vars]
 ubv = [has_upper_bound(v1) ? upper_bound(v1) : Inf for v1 in vars]
 isbin = [is_binary(v1) for v1 in vars]
 function simulate!(seq::Vector{Vector{Int}})
  total = 0
  for q in 1:NQ
   sbuf[q] = 0.0; ordv[q] = 0; blkof[q] = 0
  end
  for b in 1:NB
   ptrb[b] = 1; ready[b] = SB[b]; total += length(seq[b])
   for q in seq[b]
    blkof[q] = b
   end
  end
  fill!(surAv, -Inf)
  cnt = 0
  while cnt < total
   bb = 0; bs = Inf
   for b in 1:NB
    sq = seq[b]
    if ptrb[b] <= length(sq)
     q = sq[ptrb[b]]
     st = ready[b]
     sg = surg[q]
     if sg > 0
      for b2 in 1:NB
       if b2 != b
        a = surAv[sg, b2] - Tpre[q]
        if a > st
         st = a
        end
       end
      end
     end
     if st < bs
      bs = st; bb = b
     end
    end
   end
   q = seq[bb][ptrb[bb]]
   if bs > endlim[q, bb] + 1e-9
    return (false, Inf)
   end
   sbuf[q] = bs; cnt += 1; ordv[q] = cnt
   ready[bb] = bs + D[q] + 1e-7
   sg = surg[q]
   if sg > 0
    e = bs + Aop[q] + TS[q] + 1e-7
    if e > surAv[sg, bb]
     surAv[sg, bb] = e
    end
   end
   ptrb[bb] += 1
  end
  c = 0.0
  fill!(roomC, 0.0)
  for b in 1:NB
   sq = seq[b]
   cb = 0.0
   for k in eachindex(sq)
    q = sq[k]
    c += cx[q, b, k]
    f = sbuf[q] + D[q]
    if f > cb
     cb = f
    end
   end
   ob = max(0.0, cb - EB[b])
   if ob > OmaxB[b] + 1e-9
    return (false, Inf)
   end
   c += wcB[b] * cb + woB[b] * ob
   r = room[b]
   if 1 <= r <= NR && cb > roomC[r]
    roomC[r] = cb
   end
  end
  for r in 1:NR
   orr = max(0.0, roomC[r] - ER[r])
   if orr > OmaxR[r] + 1e-9
    return (false, Inf)
   end
   c += wcR[r] * roomC[r] + woR[r] * orr
  end
  pm = 0.0
  for q in 1:NQ
   if blkof[q] > 0
    cp = sbuf[q] + dur[q]
    if cp > pm
     pm = cp
    end
    c += wcP[q] * cp + ws[q] * sbuf[q]
    if elect[q]
     c += wg[q] * max(0.0, sbuf[q] - Sold[q])
    end
   end
  end
  op = max(0.0, pm - EPf)
  if op > OMPf + 1e-9
   return (false, Inf)
  end
  c += woP * op
  for sg in 1:NS
   mn = Inf; mx = -Inf; bz = 0.0; anyp = false
   for p in sp_list[sg]
    if blkof[p] > 0
     anyp = true
     mn = min(mn, sbuf[p] + Tpre[p]); mx = max(mx, sbuf[p] + Aop[p]); bz += busyc[p]
    end
   end
   if anyp
    c += wsS[sg] * mn + weS[sg] * mx + wi[sg] * max(0.0, mx - mn - bz)
   end
  end
  return (true, c)
 end
 function build_vals(seq::Vector{Vector{Int}})
  res = simulate!(seq)
  val = zeros(nv)
  if !res[1]
   return (false, val)
  end
  for b in 1:NB
   sq = seq[b]
   for k in eachindex(sq)
    val[xvar[sq[k], b, k]] = 1.0
   end
  end
  pm = 0.0
  for q in 1:NQ
   sc = blkof[q] > 0
   if sv[q] > 0
    val[sv[q]] = sc ? sbuf[q] : 0.0
   end
   if gv[q] > 0
    val[gv[q]] = sc ? max(0.0, sbuf[q] - Sold[q]) : 0.0
   end
   cp = sc ? sbuf[q] + dur[q] : 0.0
   if cPv[q] > 0
    val[cPv[q]] = cp
   end
   pm = max(pm, cp)
  end
  fill!(roomC, 0.0)
  for b in 1:NB
   cb = 0.0
   for q in seq[b]
    cb = max(cb, sbuf[q] + D[q])
   end
   if cBv[b] > 0
    val[cBv[b]] = cb
   end
   if oBv[b] > 0
    val[oBv[b]] = max(0.0, cb - EB[b])
   end
   r = room[b]
   if 1 <= r <= NR && cb > roomC[r]
    roomC[r] = cb
   end
  end
  for r in 1:NR
   if cRv[r] > 0
    val[cRv[r]] = roomC[r]
   end
   if oRv[r] > 0
    val[oRv[r]] = max(0.0, roomC[r] - ER[r])
   end
  end
  if OPV > 0
   val[OPV] = max(0.0, pm - EPf)
  end
  for sg in 1:NS
   mn = Inf; mx = -Inf; bz = 0.0; anyp = false
   for p in sp_list[sg]
    if blkof[p] > 0
     anyp = true
     mn = min(mn, sbuf[p] + Tpre[p]); mx = max(mx, sbuf[p] + Aop[p]); bz += busyc[p]
    end
   end
   if !anyp
    mn = 0.0; mx = 0.0
   end
   if sSv[sg] > 0
    val[sSv[sg]] = mn
   end
   if eSv[sg] > 0
    val[eSv[sg]] = mx
   end
   if iv[sg] > 0
    val[iv[sg]] = anyp ? max(0.0, mx - mn - bz) : 0.0
   end
  end
  for (i, p, pp) in zlist
   ok1 = p <= NQ && pp <= NQ && blkof[p] > 0 && blkof[pp] > 0 && ordv[p] < ordv[pp]
   val[i] = ok1 ? 1.0 : 0.0
  end
  return (true, val)
 end
 function validate(val)
  for i in 1:nv
   x = val[i]
   if !isfinite(x) || x < lbv[i] - 1e-9 || x > ubv[i] + 1e-9
    return false
   end
   if isbin[i] && !(x == 0.0 || x == 1.0)
    return false
   end
  end
  for r in eachindex(rinds)
   ii = rinds[r]; cc = rcoef[r]
   act = 0.0
   for t in eachindex(ii)
    act += cc[t] * val[ii[t]]
   end
   if act < rlo[r] - 1e-6 || act > rhi[r] + 1e-6
    return false
   end
  end
  return true
 end
 objval(val) = sum(cvec[j] * val[j] for j in 1:nv; init = 0.0) + OBJC
 function to_dict(val)
  d = Dict{String,Float64}()
  for i in 1:nv
   d[vnm[i]] = val[i]
  end
  for nm in lr.original.variable_names
   if !haskey(d, String(nm))
    d[String(nm)] = 0.0
   end
  end
  return d
 end
 rseq = [Int[] for _ in 1:NB]
 rcur = simulate!(rseq)[2]
 rben = fill(Inf, NQ)
 for q1 in 1:NQ
  for b1 in 1:NB
   if allowed[q1, b1]
    rben[q1] = min(rben[q1], cx[q1, b1, 1])
   end
  end
 end
 rorder = [q1 for q1 in 1:NQ if isfinite(rben[q1])]
 sort!(rorder, by = q1 -> (rben[q1], q1))
 rins = 0
 for q1 in rorder
  time() > stop && break
  bd = -1e-9; bb1 = 0; bp1 = 0
  for b1 in 1:NB
   (allowed[q1, b1] && length(rseq[b1]) < NK) || continue
   for pos1 in 1:length(rseq[b1])+1
    insert!(rseq[b1], pos1, q1)
    tr = simulate!(rseq)
    deleteat!(rseq[b1], pos1)
    if tr[1] && tr[2] - rcur < bd
     bd = tr[2] - rcur; bb1 = b1; bp1 = pos1
    end
   end
  end
  if bb1 > 0
   insert!(rseq[bb1], bp1, q1)
   rcur = simulate!(rseq)[2]
   rins += 1
  end
 end
 rb = build_vals(rseq)
 rval = rb[2]
 rgood = rb[1] && validate(rval)
 if !rgood
  rb = build_vals([Int[] for _ in 1:NB])
  rval = rb[2]
  rins = 0
 end
 return Dict{String,Any}("method" => "agent_generated", "variables" => to_dict(rval), "diagnostics" => Dict{String,Any}("scheduled" => rins, "greedy_valid" => rgood, "obj" => objval(rval)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
 t0 = time()
 budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
 stop = t0 + max(0.05, 0.85 * budget - 0.3)
 model = lr.original.model
 vars = all_variables(model)
 nv = length(vars)
 vidx = Dict{VariableRef,Int}()
 vnm = Vector{String}(undef, nv)
 for i0 in 1:nv
  vidx[vars[i0]] = i0
  vnm[i0] = name(vars[i0])
 end
 pint(str) = (pv = tryparse(Int, str); pv === nothing ? 0 : pv)
 nQ0 = 0; nB0 = 0; nK0 = 0; nS0 = 0; nR0 = 0; oP0 = 0
 xlist = Tuple{Int,Int,Int,Int}[]
 zlist = Tuple{Int,Int,Int}[]
 flist = Tuple{Int,String,Int}[]
 for i0 in 1:nv
  nm0 = vnm[i0]
  if startswith(nm0, "x_")
   ps0 = split(nm0, "_")
   if length(ps0) == 4
    q1 = pint(ps0[2]); b1 = pint(ps0[3]); k1 = pint(ps0[4])
    if q1 > 0 && b1 > 0 && k1 > 0
     push!(xlist, (i0, q1, b1, k1))
     nQ0 = max(nQ0, q1); nB0 = max(nB0, b1); nK0 = max(nK0, k1)
     continue
    end
   end
  elseif startswith(nm0, "z_")
   ps0 = split(nm0, "_")
   if length(ps0) == 3
    p1 = pint(ps0[2]); p2 = pint(ps0[3])
    if p1 > 0 && p2 > 0
     push!(zlist, (i0, p1, p2))
     continue
    end
   end
  end
  if nm0 == "oPACU"
   oP0 = i0
   continue
  end
  br0 = findfirst(isequal('['), nm0)
  if br0 !== nothing && br0 > 1 && endswith(nm0, "]")
   id0 = pint(nm0[br0+1:end-1])
   if id0 > 0
    f0 = String(nm0[1:br0-1])
    push!(flist, (i0, f0, id0))
    if f0 == "s" || f0 == "g" || f0 == "cPACU"
     nQ0 = max(nQ0, id0)
    elseif f0 == "sS" || f0 == "eS" || f0 == "i"
     nS0 = max(nS0, id0)
    elseif f0 == "cB" || f0 == "oB"
     nB0 = max(nB0, id0)
    elseif f0 == "cR" || f0 == "oR"
     nR0 = max(nR0, id0)
    end
   end
  end
 end
 NQ = nQ0; NB = nB0; NK = nK0; NR = nR0; OPV = oP0
 KD = max(NK, 1)
 xvar = zeros(Int, NQ, NB, KD)
 xq = zeros(Int, nv); xb = zeros(Int, nv)
 for (i1, q1, b1, k1) in xlist
  xvar[q1, b1, k1] = i1; xq[i1] = q1; xb[i1] = b1
 end
 sv = zeros(Int, NQ); gv = zeros(Int, NQ); cPv = zeros(Int, NQ)
 cBv = zeros(Int, NB); oBv = zeros(Int, NB); cRv = zeros(Int, NR); oRv = zeros(Int, NR)
 cRid = zeros(Int, nv)
 for (i1, f1, id1) in flist
  if f1 == "s" && id1 <= NQ
   sv[id1] = i1
  elseif f1 == "g" && id1 <= NQ
   gv[id1] = i1
  elseif f1 == "cPACU" && id1 <= NQ
   cPv[id1] = i1
  elseif f1 == "cB" && id1 <= NB
   cBv[id1] = i1
  elseif f1 == "oB" && id1 <= NB
   oBv[id1] = i1
  elseif f1 == "cR" && id1 <= NR
   cRv[id1] = i1; cRid[i1] = id1
  elseif f1 == "oR" && id1 <= NR
   oRv[id1] = i1
  end
 end
 sgn = lr.original.objective_sense == :Max ? -1.0 : 1.0
 objf = objective_function(model)
 cvec = zeros(nv)
 for (v1, c1) in objf.terms
  cvec[vidx[v1]] += Float64(c1)
 end
 OBJC = Float64(objf.constant)
 SB = zeros(NB); EB = fill(1e12, NB); OmaxB = fill(Inf, NB); room = ones(Int, NB)
 ER = fill(1e12, NR); OmaxR = fill(Inf, NR); pac = [1e12, Inf]
 endlim = zeros(NQ, NB); allowed = trues(NQ, NB)
 D = zeros(NQ); dur = zeros(NQ); Sold = zeros(NQ); surg = zeros(Int, NQ)
 Tpre = zeros(NQ); Aop = zeros(NQ); busyc = zeros(NQ)
 rinds = Vector{Vector{Int}}(); rcoef = Vector{Vector{Float64}}(); rlo = Float64[]; rhi = Float64[]
 for (Fty, Sty) in list_of_constraint_types(model)
  Fty == AffExpr || continue
  for cref in all_constraints(model, Fty, Sty)
   co0 = constraint_object(cref)
   st0 = co0.set
   lo0 = -Inf; hi0 = Inf
   if st0 isa MOI.LessThan
    hi0 = Float64(st0.upper)
   elseif st0 isa MOI.GreaterThan
    lo0 = Float64(st0.lower)
   elseif st0 isa MOI.EqualTo
    lo0 = Float64(st0.value); hi0 = lo0
   elseif st0 isa MOI.Interval
    lo0 = Float64(st0.lower); hi0 = Float64(st0.upper)
   else
    continue
   end
   fn0 = co0.func
   cs0 = Float64(fn0.constant)
   lo0 -= cs0; hi0 -= cs0
   inds0 = Int[]; cfs0 = Float64[]
   for (v1, c1) in fn0.terms
    push!(inds0, vidx[v1]); push!(cfs0, Float64(c1))
   end
   push!(rinds, inds0); push!(rcoef, cfs0); push!(rlo, lo0); push!(rhi, hi0)
   ps0 = split(name(cref), "_")
   tg = ps0[1]; np0 = length(ps0)
   a2 = np0 >= 2 ? pint(ps0[2]) : 0
   a3 = np0 >= 3 ? pint(ps0[3]) : 0
   if tg == "c3" && np0 == 3
    if 1 <= a3 <= NQ && 1 <= a2 <= NB
     allowed[a3, a2] = false
    end
   elseif tg == "c6" || tg == "c10" || tg == "c15" || tg == "c21" || tg == "c11" || tg == "c13" || tg == "c14" || tg == "c12"
    for t1 in eachindex(inds0)
     ix = inds0[t1]
     qx = xq[ix]
     qx > 0 || continue
     cf = cfs0[t1]
     if tg == "c6"
      SB[xb[ix]] = lo0 - cf
     elseif tg == "c10"
      endlim[qx, xb[ix]] = hi0 - cf
     elseif tg == "c15"
      D[qx] = -cf
     elseif tg == "c21"
      dur[qx] = -cf
     elseif tg == "c11"
      Sold[qx] = cf
     elseif tg == "c13"
      Aop[qx] = -cf
     elseif tg == "c14"
      busyc[qx] = cf
     elseif tg == "c12"
      if np0 == 3 && qx == a3
       surg[qx] = a2
       Tpre[qx] = hi0 - cf
      end
     end
    end
   elseif tg == "c18" && 1 <= a2 <= NB
    for ix in inds0
     if cRid[ix] > 0
      room[a2] = cRid[ix]
     end
    end
   elseif tg == "c16" && 1 <= a2 <= NB
    EB[a2] = -lo0
   elseif tg == "c17" && 1 <= a2 <= NB
    OmaxB[a2] = hi0
   elseif tg == "c19" && 1 <= a2 <= NR
    ER[a2] = -lo0
   elseif tg == "c20" && 1 <= a2 <= NR
    OmaxR[a2] = hi0
   elseif tg == "c22"
    pac[1] = -lo0
   elseif tg == "c23"
    pac[2] = hi0
   end
  end
 end
 nS1 = nS0
 for q1 in 1:NQ
  nS1 = max(nS1, surg[q1])
 end
 NS = nS1
 sSv = zeros(Int, NS); eSv = zeros(Int, NS); iv = zeros(Int, NS)
 for (i1, f1, id1) in flist
  if id1 <= NS
   if f1 == "sS"
    sSv[id1] = i1
   elseif f1 == "eS"
    eSv[id1] = i1
   elseif f1 == "i"
    iv[id1] = i1
   end
  end
 end
 TS = [busyc[q1] - (Aop[q1] - Tpre[q1]) for q1 in 1:NQ]
 elect = [gv[q1] > 0 for q1 in 1:NQ]
 for q1 in 1:NQ, b1 in 1:NB
  if NK == 0 || xvar[q1, b1, 1] == 0
   allowed[q1, b1] = false
  end
 end
 sp_list = [Int[] for _ in 1:NS]
 for q1 in 1:NQ
  if surg[q1] > 0
   push!(sp_list[surg[q1]], q1)
  end
 end
 cx = zeros(NQ, NB, KD)
 for (i1, q1, b1, k1) in xlist
  cx[q1, b1, k1] = sgn * cvec[i1]
 end
 wcoef(jx) = jx > 0 ? sgn * cvec[jx] : 0.0
 ws = [wcoef(sv[q1]) for q1 in 1:NQ]; wg = [wcoef(gv[q1]) for q1 in 1:NQ]; wcP = [wcoef(cPv[q1]) for q1 in 1:NQ]
 wcB = [wcoef(cBv[b1]) for b1 in 1:NB]; woB = [wcoef(oBv[b1]) for b1 in 1:NB]
 wcR = [wcoef(cRv[r1]) for r1 in 1:NR]; woR = [wcoef(oRv[r1]) for r1 in 1:NR]
 wsS = [wcoef(sSv[s1]) for s1 in 1:NS]; weS = [wcoef(eSv[s1]) for s1 in 1:NS]; wi = [wcoef(iv[s1]) for s1 in 1:NS]
 woP = wcoef(OPV)
 EPf = pac[1]; OMPf = pac[2]
 sbuf = zeros(NQ); ordv = zeros(Int, NQ); blkof = zeros(Int, NQ)
 ptrb = zeros(Int, NB); ready = zeros(NB); surAv = fill(-Inf, max(NS, 1), NB); roomC = zeros(max(NR, 1))
 lbv = [has_lower_bound(v1) ? lower_bound(v1) : -Inf for v1 in vars]
 ubv = [has_upper_bound(v1) ? upper_bound(v1) : Inf for v1 in vars]
 isbin = [is_binary(v1) for v1 in vars]
 tbuf = zeros(NQ); prvq = zeros(Int, NQ); nxtq = zeros(Int, NQ); candv = Float64[]
 useshift = Ref(true)
 function evalc(seq::Vector{Vector{Int}}, tm::Vector{Float64})
  c = 0.0
  fill!(roomC, 0.0)
  for b in 1:NB
   sq = seq[b]
   cb = 0.0
   for k in eachindex(sq)
    q = sq[k]
    if tm[q] > endlim[q, b] + 1e-9
     return (false, Inf)
    end
    c += cx[q, b, k]
    f = tm[q] + D[q]
    if f > cb
     cb = f
    end
   end
   ob = max(0.0, cb - EB[b])
   if ob > OmaxB[b] + 1e-9
    return (false, Inf)
   end
   c += wcB[b] * cb + woB[b] * ob
   r = room[b]
   if 1 <= r <= NR && cb > roomC[r]
    roomC[r] = cb
   end
  end
  for r in 1:NR
   orr = max(0.0, roomC[r] - ER[r])
   if orr > OmaxR[r] + 1e-9
    return (false, Inf)
   end
   c += wcR[r] * roomC[r] + woR[r] * orr
  end
  pm = 0.0
  for q in 1:NQ
   if blkof[q] > 0
    cp = tm[q] + dur[q]
    if cp > pm
     pm = cp
    end
    c += wcP[q] * cp + ws[q] * tm[q]
    if elect[q]
     c += wg[q] * max(0.0, tm[q] - Sold[q])
    end
   end
  end
  op = max(0.0, pm - EPf)
  if op > OMPf + 1e-9
   return (false, Inf)
  end
  c += woP * op
  for sg in 1:NS
   mn = Inf; mx = -Inf; bz = 0.0; anyp = false
   for p in sp_list[sg]
    if blkof[p] > 0
     anyp = true
     mn = min(mn, tm[p] + Tpre[p]); mx = max(mx, tm[p] + Aop[p]); bz += busyc[p]
    end
   end
   if anyp
    c += wsS[sg] * mn + weS[sg] * mx + wi[sg] * max(0.0, mx - mn - bz)
   end
  end
  return (true, c)
 end
 function simulate!(seq::Vector{Vector{Int}})
  total = 0
  for q in 1:NQ
   sbuf[q] = 0.0; ordv[q] = 0; blkof[q] = 0
  end
  for b in 1:NB
   ptrb[b] = 1; ready[b] = SB[b]; total += length(seq[b])
   for q in seq[b]
    blkof[q] = b
   end
  end
  fill!(surAv, -Inf)
  cnt = 0
  while cnt < total
   bb = 0; bs = Inf
   for b in 1:NB
    sq = seq[b]
    if ptrb[b] <= length(sq)
     q = sq[ptrb[b]]
     st = ready[b]
     sg = surg[q]
     if sg > 0
      for b2 in 1:NB
       if b2 != b
        a = surAv[sg, b2] - Tpre[q]
        if a > st
         st = a
        end
       end
      end
     end
     if st < bs
      bs = st; bb = b
     end
    end
   end
   q = seq[bb][ptrb[bb]]
   if bs > endlim[q, bb] + 1e-9
    return (false, Inf)
   end
   sbuf[q] = bs; cnt += 1; ordv[q] = cnt
   ready[bb] = bs + D[q] + 1e-7
   sg = surg[q]
   if sg > 0
    e = bs + Aop[q] + TS[q] + 1e-7
    if e > surAv[sg, bb]
     surAv[sg, bb] = e
    end
   end
   ptrb[bb] += 1
  end
  return evalc(seq, sbuf)
 end
 function propag!(ops::Vector{Int}, q::Int, d::Float64)
  for j in ops
   tbuf[j] = sbuf[j]
  end
  s0 = sbuf[q]
  tbuf[q] = s0 + d
  for j in ops
   (j == q || sbuf[j] <= s0) && continue
   lb = tbuf[j]
   p = prvq[j]
   if p > 0
    v = tbuf[p] + D[p] + 1e-7
    if v > lb
     lb = v
    end
   end
   sg = surg[j]
   if sg > 0
    bj = blkof[j]; stj = sbuf[j] + Tpre[j]
    for i in sp_list[sg]
     if i != j && blkof[i] > 0 && blkof[i] != bj && sbuf[i] + Tpre[i] < stj
      v = tbuf[i] + Aop[i] + TS[i] - Tpre[j] + 1e-7
      if v > lb
       lb = v
      end
     end
    end
   end
   tbuf[j] = lb
  end
  return nothing
 end
 function shiftopt!(seq::Vector{Vector{Int}}, cur0::Float64)
  cur = cur0
  ops = Int[]
  for b in 1:NB
   sq = seq[b]
   for k in eachindex(sq)
    q = sq[k]
    push!(ops, q)
    prvq[q] = k > 1 ? sq[k-1] : 0
    nxtq[q] = k < length(sq) ? sq[k+1] : 0
   end
  end
  length(ops) <= 1 && return cur
  sort!(ops, by = j -> sbuf[j])
  passes = 0
  improved = true
  while improved && passes < 6
   improved = false
   passes += 1
   opl = copy(ops)
   for q in opl
    bq = blkof[q]
    hi = endlim[q, bq] - sbuf[q]
    hi > 1e-6 || continue
    empty!(candv)
    nq = nxtq[q]
    if nq > 0
     push!(candv, sbuf[nq] - sbuf[q] - D[q] - 1e-7)
    end
    sg = surg[q]
    if sg > 0
     myst = sbuf[q] + Tpre[q]
     mn2 = Inf
     for j in sp_list[sg]
      (j != q && blkof[j] > 0) || continue
      st = sbuf[j] + Tpre[j]
      if st > myst && blkof[j] != bq
       push!(candv, st - (sbuf[q] + Aop[q] + TS[q]) - 1e-7)
      end
      if st < mn2
       mn2 = st
      end
     end
     if mn2 < Inf && mn2 > myst
      push!(candv, mn2 - myst)
     end
    end
    if elect[q] && Sold[q] > sbuf[q]
     push!(candv, Sold[q] - sbuf[q])
    end
    push!(candv, hi)
    bd = 0.0; bc = cur
    for d in candv
     (d > 1e-6 && d <= hi + 1e-9) || continue
     propag!(ops, q, d)
     r = evalc(seq, tbuf)
     if r[1] && r[2] < bc - 1e-9
      bc = r[2]; bd = d
     end
    end
    if bd > 0.0
     propag!(ops, q, bd)
     for j in ops
      sbuf[j] = tbuf[j]
     end
     cur = bc
     improved = true
     sort!(ops, by = j -> sbuf[j])
    end
   end
  end
  return cur
 end
 function fullcost!(seq::Vector{Vector{Int}})
  r = simulate!(seq)
  if !r[1] || !useshift[]
   return r
  end
  return (true, shiftopt!(seq, r[2]))
 end
 function build_vals(seq::Vector{Vector{Int}})
  res = fullcost!(seq)
  val = zeros(nv)
  if !res[1]
   return (false, val)
  end
  for b in 1:NB
   sq = seq[b]
   for k in eachindex(sq)
    val[xvar[sq[k], b, k]] = 1.0
   end
  end
  pm = 0.0
  for q in 1:NQ
   sc = blkof[q] > 0
   if sv[q] > 0
    val[sv[q]] = sc ? sbuf[q] : 0.0
   end
   if gv[q] > 0
    val[gv[q]] = sc ? max(0.0, sbuf[q] - Sold[q]) : 0.0
   end
   cp = sc ? sbuf[q] + dur[q] : 0.0
   if cPv[q] > 0
    val[cPv[q]] = cp
   end
   pm = max(pm, cp)
  end
  fill!(roomC, 0.0)
  for b in 1:NB
   cb = 0.0
   for q in seq[b]
    cb = max(cb, sbuf[q] + D[q])
   end
   if cBv[b] > 0
    val[cBv[b]] = cb
   end
   if oBv[b] > 0
    val[oBv[b]] = max(0.0, cb - EB[b])
   end
   r = room[b]
   if 1 <= r <= NR && cb > roomC[r]
    roomC[r] = cb
   end
  end
  for r in 1:NR
   if cRv[r] > 0
    val[cRv[r]] = roomC[r]
   end
   if oRv[r] > 0
    val[oRv[r]] = max(0.0, roomC[r] - ER[r])
   end
  end
  if OPV > 0
   val[OPV] = max(0.0, pm - EPf)
  end
  for sg in 1:NS
   mn = Inf; mx = -Inf; bz = 0.0; anyp = false
   for p in sp_list[sg]
    if blkof[p] > 0
     anyp = true
     mn = min(mn, sbuf[p] + Tpre[p]); mx = max(mx, sbuf[p] + Aop[p]); bz += busyc[p]
    end
   end
   if !anyp
    mn = 0.0; mx = 0.0
   end
   if sSv[sg] > 0
    val[sSv[sg]] = mn
   end
   if eSv[sg] > 0
    val[eSv[sg]] = mx
   end
   if iv[sg] > 0
    val[iv[sg]] = anyp ? max(0.0, mx - mn - bz) : 0.0
   end
  end
  for (i, p, pp) in zlist
   ok1 = false
   if p <= NQ && pp <= NQ && blkof[p] > 0 && blkof[pp] > 0
    a1 = sbuf[p] + Tpre[p]; a2 = sbuf[pp] + Tpre[pp]
    ok1 = a1 < a2 || (a1 == a2 && p < pp)
   end
   val[i] = ok1 ? 1.0 : 0.0
  end
  return (true, val)
 end
 function validate(val)
  for i in 1:nv
   x = val[i]
   if !isfinite(x) || x < lbv[i] - 1e-9 || x > ubv[i] + 1e-9
    return false
   end
   if isbin[i] && !(x == 0.0 || x == 1.0)
    return false
   end
  end
  for r in eachindex(rinds)
   ii = rinds[r]; cc = rcoef[r]
   act = 0.0
   for t in eachindex(ii)
    act += cc[t] * val[ii[t]]
   end
   if act < rlo[r] - 1e-6 || act > rhi[r] + 1e-6
    return false
   end
  end
  return true
 end
 objval(val) = sum(cvec[j] * val[j] for j in 1:nv; init = 0.0) + OBJC
 function to_dict(val)
  d = Dict{String,Float64}()
  for i in 1:nv
   d[vnm[i]] = val[i]
  end
  for nm in lr.original.variable_names
   if !haskey(d, String(nm))
    d[String(nm)] = 0.0
   end
  end
  return d
 end
 function fallback(reason)
  dd = Dict{String,Float64}()
  for (kk, vv) in feasible_solution
   dd[String(kk)] = Float64(vv)
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => dd, "diagnostics" => Dict{String,Any}("note" => reason))
 end
 rngst = Ref{UInt64}(0x9E3779B97F4A7C15)
 function rnext()
  rngst[] = rngst[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
  return rngst[] >> 33
 end
 rint(n) = Int(rnext() % UInt64(n)) + 1
 runif() = Float64(rnext()) / 2147483648.0
 copyseq(sq0) = [copy(v) for v in sq0]
 canq = [any(allowed[q1, b1] for b1 in 1:NB) for q1 in 1:NQ]
 lstop = Ref(t0 + 0.8 * (stop - t0))
 function unsched(seq)
  ins = falses(NQ)
  for b in 1:NB
   for q in seq[b]
    ins[q] = true
   end
  end
  return [q for q in 1:NQ if canq[q] && !ins[q]]
 end
 function locate(seq, q)
  for b in 1:NB
   sq = seq[b]
   for k in eachindex(sq)
    if sq[k] == q
     return (b, k)
    end
   end
  end
  return (0, 0)
 end
 function recreate!(seq, mode)
  pend = unsched(seq)
  res = simulate!(seq)
  if !res[1]
   return (false, Inf)
  end
  cur = res[2]
  while !isempty(pend) && time() < lstop[]
   bq = 0; bbk = 0; bpos = 0; bkey = Inf
   for qi in eachindex(pend)
    time() >= lstop[] && break
    q = pend[qi]
    d1 = Inf; d2 = 0.0; b1 = 0; p1 = 0
    for b in 1:NB
     if allowed[q, b] && length(seq[b]) < NK
      for pos in 1:length(seq[b])+1
       insert!(seq[b], pos, q)
       r2 = simulate!(seq)
       deleteat!(seq[b], pos)
       if r2[1]
        d = r2[2] - cur
        if d < d1
         d2 = min(d2, d1); d1 = d; b1 = b; p1 = pos
        elseif d < d2
         d2 = d
        end
       end
      end
     end
    end
    if b1 > 0 && d1 < -1e-9
     key = mode == 1 ? d1 * (1.0 + 0.15 * runif()) : -(d2 - d1) + 1e-6 * d1
     if key < bkey
      bkey = key; bq = qi; bbk = b1; bpos = p1
     end
    end
   end
   if bq == 0
    break
   end
   insert!(seq[bbk], bpos, pend[bq])
   deleteat!(pend, bq)
   r3 = simulate!(seq)
   if !r3[1]
    return (false, Inf)
   end
   cur = r3[2]
  end
  return (true, cur)
 end
 function ruin!(seq, op0)
  schq = Int[]
  for b in 1:NB
   append!(schq, seq[b])
  end
  isempty(schq) && return 0
  rem = falses(NQ)
  op = op0
  sgs = Int[]
  if op == 2
   for q in schq
    if surg[q] > 0 && !(surg[q] in sgs)
     push!(sgs, surg[q])
    end
   end
   if isempty(sgs)
    op = 1
   end
  end
  if op == 1
   cand = [b for b in 1:NB if !isempty(seq[b])]
   bsel = cand[rint(length(cand))]
   for q in seq[bsel]
    rem[q] = true
   end
  elseif op == 2
   sg = sgs[rint(length(sgs))]
   for q in schq
    if surg[q] == sg
     rem[q] = true
    end
   end
  elseif op == 3
   simulate!(seq)
   q0 = schq[rint(length(schq))]
   w = 60.0 + 120.0 * runif()
   lo = sbuf[q0] - w * runif(); hi = lo + w
   for q in schq
    if sbuf[q] >= lo && sbuf[q] <= hi
     rem[q] = true
    end
   end
  else
   base = simulate!(seq)[2]
   scores = zeros(length(schq))
   for j in eachindex(schq)
    q = schq[j]
    b0, k0 = locate(seq, q)
    deleteat!(seq[b0], k0)
    r2 = simulate!(seq)
    insert!(seq[b0], k0, q)
    sc0 = r2[1] ? r2[2] - base : 1e18
    scores[j] = sc0 + 0.3 * abs(sc0) * runif() + 1e-3 * runif()
   end
   kk = min(length(schq), 1 + rint(3))
   idx = sortperm(scores)
   for j in 1:kk
    rem[schq[idx[j]]] = true
   end
  end
  for b in 1:NB
   filter!(qq -> !rem[qq], seq[b])
  end
  return count(rem)
 end
 function polish!(seq, cur0)
  cur = cur0
  improved = true
  rounds = 0
  while improved && time() < lstop[] && rounds < 30
   improved = false
   rounds += 1
   for b in 1:NB
    sq = seq[b]
    for k in 1:length(sq)-1
     sq[k], sq[k+1] = sq[k+1], sq[k]
     r2 = simulate!(seq)
     if r2[1] && r2[2] < cur - 1e-9
      cur = r2[2]; improved = true
     else
      sq[k], sq[k+1] = sq[k+1], sq[k]
     end
    end
   end
   time() >= lstop[] && break
   schq = Int[]
   for b in 1:NB
    append!(schq, seq[b])
   end
   for q in schq
    time() >= lstop[] && break
    b0, k0 = locate(seq, q)
    b0 == 0 && continue
    deleteat!(seq[b0], k0)
    bc = cur; bb = b0; bp = k0
    r2 = simulate!(seq)
    if r2[1] && r2[2] < bc - 1e-9
     bc = r2[2]; bb = 0; bp = 0
    end
    for b in 1:NB
     if allowed[q, b] && length(seq[b]) < NK
      for pos in 1:length(seq[b])+1
       (b == b0 && pos == k0) && continue
       insert!(seq[b], pos, q)
       r3 = simulate!(seq)
       deleteat!(seq[b], pos)
       if r3[1] && r3[2] < bc - 1e-9
        bc = r3[2]; bb = b; bp = pos
       end
      end
     end
    end
    if bb > 0
     insert!(seq[bb], bp, q)
    end
    if bc < cur - 1e-9
     cur = bc; improved = true
    end
   end
   time() >= lstop[] && break
   uns = unsched(seq)
   for u in uns
    time() >= lstop[] && break
    done = false
    for b in 1:NB
     done && break
     allowed[u, b] || continue
     sq = seq[b]
     for k in eachindex(sq)
      q = sq[k]
      sq[k] = u
      r2 = simulate!(seq)
      if r2[1] && r2[2] < cur - 1e-9
       cur = r2[2]; improved = true; done = true
       break
      else
       sq[k] = q
      end
     end
    end
   end
   time() >= lstop[] && break
   r4 = recreate!(seq, 1)
   if r4[1] && r4[2] < cur - 1e-9
    cur = r4[2]; improved = true
   end
  end
  return cur
 end
 function rpolish!(seq, cur0)
  cur = cur0
  improved = true
  rounds = 0
  while improved && time() < stop && rounds < 50
   improved = false
   rounds += 1
   for b in 1:NB
    sq = seq[b]
    for k in 1:length(sq)-1
     time() >= stop && break
     sq[k], sq[k+1] = sq[k+1], sq[k]
     r2 = fullcost!(seq)
     if r2[1] && r2[2] < cur - 1e-9
      cur = r2[2]; improved = true
     else
      sq[k], sq[k+1] = sq[k+1], sq[k]
     end
    end
   end
   time() >= stop && break
   schq = Int[]
   for b in 1:NB
    append!(schq, seq[b])
   end
   for q in schq
    time() >= stop && break
    b0, k0 = locate(seq, q)
    b0 == 0 && continue
    deleteat!(seq[b0], k0)
    bc = cur; bb = b0; bp = k0
    r2 = fullcost!(seq)
    if r2[1] && r2[2] < bc - 1e-9
     bc = r2[2]; bb = 0; bp = 0
    end
    for b in 1:NB
     if allowed[q, b] && length(seq[b]) < NK
      for pos in 1:length(seq[b])+1
       (b == b0 && pos == k0) && continue
       insert!(seq[b], pos, q)
       r3 = fullcost!(seq)
       deleteat!(seq[b], pos)
       if r3[1] && r3[2] < bc - 1e-9
        bc = r3[2]; bb = b; bp = pos
       end
      end
     end
    end
    if bb > 0
     insert!(seq[bb], bp, q)
    end
    if bc < cur - 1e-9
     cur = bc; improved = true
    end
   end
   time() >= stop && break
   for b1 in 1:NB
    time() >= stop && break
    for k1 in eachindex(seq[b1])
     time() >= stop && break
     for b2 in b1+1:NB
      for k2 in eachindex(seq[b2])
       q1 = seq[b1][k1]; q2 = seq[b2][k2]
       (allowed[q1, b2] && allowed[q2, b1]) || continue
       seq[b1][k1] = q2; seq[b2][k2] = q1
       r2 = fullcost!(seq)
       if r2[1] && r2[2] < cur - 1e-9
        cur = r2[2]; improved = true
       else
        seq[b1][k1] = q1; seq[b2][k2] = q2
       end
      end
     end
    end
   end
   time() >= stop && break
   uns = unsched(seq)
   for u in uns
    time() >= stop && break
    bb = 0; bp = 0; bmode = 0; bc = cur
    for b in 1:NB
     allowed[u, b] || continue
     sq = seq[b]
     if length(sq) < NK
      for pos in 1:length(sq)+1
       insert!(sq, pos, u)
       r2 = fullcost!(seq)
       deleteat!(sq, pos)
       if r2[1] && r2[2] < bc - 1e-9
        bc = r2[2]; bb = b; bp = pos; bmode = 1
       end
      end
     end
     for k in eachindex(sq)
      q = sq[k]
      sq[k] = u
      r2 = fullcost!(seq)
      sq[k] = q
      if r2[1] && r2[2] < bc - 1e-9
       bc = r2[2]; bb = b; bp = k; bmode = 2
      end
     end
    end
    if bmode == 1
     insert!(seq[bb], bp, u)
    elseif bmode == 2
     seq[bb][bp] = u
    end
    if bmode > 0
     cur = bc; improved = true
    end
   end
  end
  return cur
 end
 inval = zeros(nv)
 for i1 in 1:nv
  inval[i1] = Float64(get(feasible_solution, vnm[i1], 0.0))
 end
 inobj = sgn * objval(inval)
 if NB == 0 || NQ == 0 || NK == 0
  return fallback("degenerate")
 end
 mseq = [Int[] for _ in 1:NB]
 tmpk = [Tuple{Int,Int}[] for _ in 1:NB]
 seenq = falses(NQ)
 for (i1, q1, b1, k1) in xlist
  if inval[i1] > 0.5 && !seenq[q1] && allowed[q1, b1]
   seenq[q1] = true
   push!(tmpk[b1], (k1, q1))
  end
 end
 for b1 in 1:NB
  sort!(tmpk[b1])
  for pr in tmpk[b1]
   if length(mseq[b1]) < NK
    push!(mseq[b1], pr[2])
   end
  end
 end
 if !simulate!(mseq)[1]
  mseq = [Int[] for _ in 1:NB]
 end
 mres = recreate!(mseq, 1)
 if !mres[1]
  mseq = [Int[] for _ in 1:NB]
  mres = recreate!(mseq, 1)
 end
 if !mres[1]
  return fallback("noinit")
 end
 mcur = polish!(mseq, mres[2])
 mbest = copyseq(mseq); mbestc = mcur
 r0 = fullcost!(mseq)
 rbest = copyseq(mseq); rbc = r0[1] ? r0[2] : Inf
 miter = 0; macc = 0; mimp = 0; mnoimp = 0; rimp = 0
 while time() < lstop[]
  miter += 1
  mtrial = copyseq(mseq)
  ruin!(mtrial, rint(4))
  mres2 = recreate!(mtrial, rint(2))
  if mres2[1]
   mc = mres2[2]
   rc = fullcost!(mtrial)
   if rc[1] && rc[2] < rbc - 1e-9
    rbest = copyseq(mtrial); rbc = rc[2]; rimp += 1
   end
   if mc < mbestc - 1e-9
    mbest = copyseq(mtrial); mbestc = mc; mimp += 1; mnoimp = 0
   else
    mnoimp += 1
   end
   if mc <= mbestc + 0.003 * max(1.0, abs(OBJC + sgn * mbestc))
    mseq = mtrial; mcur = mc; macc += 1
   end
  else
   mnoimp += 1
  end
  if miter % 8 == 0 && time() < lstop[]
   mcur = polish!(mseq, mcur)
   if mcur < mbestc - 1e-9
    mbest = copyseq(mseq); mbestc = mcur; mnoimp = 0
   end
   rc = fullcost!(mseq)
   if rc[1] && rc[2] < rbc - 1e-9
    rbest = copyseq(mseq); rbc = rc[2]; rimp += 1
   end
  end
  if mnoimp > 80
   mseq = copyseq(mbest); mcur = mbestc; mnoimp = 0
  end
 end
 rcf = fullcost!(mbest)
 if rcf[1] && rcf[2] < rbc - 1e-9
  rbest = copyseq(mbest); rbc = rcf[2]
 end
 if isfinite(rbc)
  rbc = rpolish!(rbest, rbc)
 end
 mb = build_vals(rbest)
 ok = mb[1] && validate(mb[2])
 shifted = true
 if !ok
  useshift[] = false
  shifted = false
  mb = build_vals(mbest)
  ok = mb[1] && validate(mb[2])
 end
 if ok
  bobj = sgn * objval(mb[2])
  if bobj < inobj - 1e-7
   return Dict{String,Any}("method" => "agent_generated", "variables" => to_dict(mb[2]), "diagnostics" => Dict{String,Any}("iters" => miter, "accepted" => macc, "improvements" => mimp, "refined_improvements" => rimp, "shifted" => shifted, "obj" => objval(mb[2]), "input_obj" => objval(inval)))
  end
 end
 return fallback("no_improvement")
end