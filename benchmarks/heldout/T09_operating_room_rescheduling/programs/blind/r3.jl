function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  T_START = time()
  BUDGET = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  MDL = lr.original.model
  SGN = lr.original.objective_sense == :Max ? -1.0 : 1.0
  allv = all_variables(MDL)
  nV = length(allv)
  vidx = Dict{VariableRef,Int}()
  for ii in 1:nV
    vidx[allv[ii]] = ii
  end
  vnames = String[name(vv) for vv in allv]
  lbv = Float64[has_lower_bound(vv) ? lower_bound(vv) : -Inf for vv in allv]
  ubv = Float64[has_upper_bound(vv) ? upper_bound(vv) : Inf for vv in allv]
  intv = Bool[is_binary(vv) || is_integer(vv) for vv in allv]
  for ii in 1:nV
    if is_binary(allv[ii])
      lbv[ii] = max(lbv[ii], 0.0)
      ubv[ii] = min(ubv[ii], 1.0)
    end
  end
  xlist = NTuple{4,Int}[]
  zlist = NTuple{3,Int}[]
  brk = Dict{String,Vector{Tuple{Int,Int}}}()
  scal = Dict{String,Int}()
  for ii in 1:nV
    nm = vnames[ii]
    if startswith(nm, "x_")
      pr = split(nm, '_')
      if length(pr) == 4
        a1 = tryparse(Int, pr[2]); a2 = tryparse(Int, pr[3]); a3 = tryparse(Int, pr[4])
        if a1 !== nothing && a2 !== nothing && a3 !== nothing
          push!(xlist, (a1, a2, a3, ii))
          continue
        end
      end
    end
    if startswith(nm, "z_")
      pr = split(nm, '_')
      if length(pr) == 3
        a1 = tryparse(Int, pr[2]); a2 = tryparse(Int, pr[3])
        if a1 !== nothing && a2 !== nothing
          push!(zlist, (a1, a2, ii))
          continue
        end
      end
    end
    lb_ = findfirst(isequal('['), nm)
    if lb_ !== nothing && endswith(nm, "]")
      a1 = tryparse(Int, nm[lb_+1:end-1])
      if a1 !== nothing
        push!(get!(brk, nm[1:lb_-1], Tuple{Int,Int}[]), (a1, ii))
        continue
      end
    end
    scal[nm] = ii
  end
  nQ = maximum(tt[1] for tt in xlist)
  nB = maximum(tt[2] for tt in xlist)
  nK = maximum(tt[3] for tt in xlist)
  xid = zeros(Int, nQ, nB, nK)
  for tt in xlist
    xid[tt[1], tt[2], tt[3]] = tt[4]
  end
  function idvec(key::String, n0::Int)
    L = get(brk, key, Tuple{Int,Int}[])
    n = n0
    for tt in L
      n = max(n, tt[1])
    end
    out = zeros(Int, n)
    for tt in L
      out[tt[1]] = tt[2]
    end
    return out
  end
  sid = idvec("s", nQ)
  gid = idvec("g", 0)
  nP = length(gid)
  sSid = idvec("sS", 0)
  nS = length(sSid)
  eSid = idvec("eS", nS)
  iid = idvec("i", nS)
  cBid = idvec("cB", nB)
  oBid = idvec("oB", nB)
  cRid = idvec("cR", 0)
  nR = length(cRid)
  oRid = idvec("oR", nR)
  cPid = idvec("cPACU", nQ)
  oPid = get(scal, "oPACU", 0)
  rterms = Vector{Vector{Tuple{Int,Float64}}}()
  rlo = Float64[]
  rhi = Float64[]
  rowof = Dict{String,Int}()
  for (FF, SS) in list_of_constraint_types(MDL)
    FF <: GenericAffExpr || continue
    for cref in all_constraints(MDL, FF, SS)
      co = constraint_object(cref)
      st = co.set
      cst = Float64(co.func.constant)
      lo_ = -Inf
      hi_ = Inf
      if st isa MOI.LessThan
        hi_ = Float64(st.upper) - cst
      elseif st isa MOI.GreaterThan
        lo_ = Float64(st.lower) - cst
      elseif st isa MOI.EqualTo
        lo_ = Float64(st.value) - cst
        hi_ = lo_
      elseif st isa MOI.Interval
        lo_ = Float64(st.lower) - cst
        hi_ = Float64(st.upper) - cst
      else
        continue
      end
      tv = Tuple{Int,Float64}[]
      for (vv, cc) in co.func.terms
        push!(tv, (vidx[vv], Float64(cc)))
      end
      push!(rterms, tv)
      push!(rlo, lo_)
      push!(rhi, hi_)
      rowof[name(cref)] = length(rterms)
    end
  end
  function rc(ri::Int, vi::Int)
    (ri == 0 || vi == 0) && return 0.0
    acc = 0.0
    for (j, c) in rterms[ri]
      if j == vi
        acc += c
      end
    end
    return acc
  end
  rowget(nmx::String) = get(rowof, nmx, 0)
  Qb = [falses(nQ) for _ in 1:nB]
  SB = zeros(nB)
  D = zeros(nQ)
  for bi in 1:nB, qi in 1:nQ
    r6 = rowget("c6_$(bi)_$(qi)")
    r6 == 0 && continue
    Qb[bi][qi] = true
    SB[bi] = max(SB[bi], -rc(r6, xid[qi, bi, 1]))
    r15 = rowget("c15_$(bi)_$(qi)_1")
    if r15 > 0
      D[qi] = max(D[qi], -rc(r15, xid[qi, bi, 1]))
    end
  end
  lst = fill(-Inf, nQ, nB)
  for qi in 1:nQ
    r10 = rowget("c10_$(qi)")
    for bi in 1:nB
      Qb[bi][qi] || continue
      lst[qi, bi] = r10 > 0 ? -rc(r10, xid[qi, bi, 1]) : Inf
    end
  end
  EB = fill(Inf, nB)
  OmaxB = fill(Inf, nB)
  for bi in 1:nB
    r16 = rowget("c16_$(bi)")
    r16 > 0 && (EB[bi] = -rlo[r16])
    r17 = rowget("c17_$(bi)")
    r17 > 0 && (OmaxB[bi] = rhi[r17])
  end
  roomof = zeros(Int, nB)
  for bi in 1:nB
    for qi in 1:nQ
      Qb[bi][qi] || continue
      r18 = rowget("c18_$(bi)_$(qi)_1")
      r18 == 0 && continue
      for rr in 1:nR
        if rc(r18, cRid[rr]) > 0.5
          roomof[bi] = rr
        end
      end
      break
    end
  end
  ER = fill(Inf, nR)
  OmaxR = fill(Inf, nR)
  for rr in 1:nR
    r19 = rowget("c19_$(rr)")
    r19 > 0 && (ER[rr] = -rlo[r19])
    r20 = rowget("c20_$(rr)")
    r20 > 0 && (OmaxR[rr] = rhi[r20])
  end
  EP = rowget("c22_1") > 0 ? -rlo[rowget("c22_1")] : Inf
  OmaxP = rowget("c23") > 0 ? rhi[rowget("c23")] : Inf
  Pcap = EP + OmaxP
  PT = zeros(nQ)
  for qi in 1:nQ
    r21 = rowget("c21_$(qi)")
    r21 == 0 && continue
    for bi in 1:nB
      if Qb[bi][qi]
        PT[qi] = -rc(r21, xid[qi, bi, 1])
        break
      end
    end
  end
  Sold = zeros(nP)
  for pp_ in 1:nP
    r11 = rowget("c11_$(pp_)")
    r11 > 0 && (Sold[pp_] = rc(r11, xid[pp_, 1, 1]))
  end
  SP = zeros(Int, nP)
  Tpre = zeros(nP)
  TPO = zeros(nP)
  TSO = zeros(nP)
  c12hi = fill(Inf, nP)
  for sg_ in 1:nS
    r14 = rowget("c14_$(sg_)")
    for pp_ in 1:nP
      r12 = rowget("c12_$(sg_)_$(pp_)")
      r12 == 0 && continue
      SP[pp_] = sg_
      c12hi[pp_] = rhi[r12]
      Tpre[pp_] = rhi[r12] - rc(r12, xid[pp_, 1, 1])
      r13 = rowget("c13_$(sg_)_$(pp_)")
      r13 > 0 && (TPO[pp_] = -rc(r13, xid[pp_, 1, 1]))
      r14 > 0 && (TSO[pp_] = rc(r14, xid[pp_, 1, 1]))
    end
  end
  surgP = [Int[] for _ in 1:nS]
  for pp_ in 1:nP
    SP[pp_] > 0 && push!(surgP[SP[pp_]], pp_)
  end
  Qblist = [findall(Qb[bi]) for bi in 1:nB]
  Bq = [[bi for bi in 1:nB if Qb[bi][qi]] for qi in 1:nQ]
  roomBlocks = [[bi for bi in 1:nB if roomof[bi] == rr] for rr in 1:nR]
  cBcap = [EB[bi] + OmaxB[bi] for bi in 1:nB]
  cRcap = [ER[rr] + OmaxR[rr] for rr in 1:nR]
  rcap = [roomof[bi] > 0 ? cRcap[roomof[bi]] : Inf for bi in 1:nB]
  scap = fill(Inf, nQ)
  for qi in 1:nQ
    for bi in Bq[qi]
      scap[qi] = min(scap[qi], cBcap[bi], rcap[bi])
    end
  end
  OC = zeros(nV)
  OBJF = objective_function(MDL)
  OCON = Float64(OBJF.constant)
  for (vv, cc) in OBJF.terms
    OC[vidx[vv]] += Float64(cc)
  end
  ocv(i::Int) = i > 0 ? OC[i] : 0.0
  wx = zeros(nQ, nB, nK)
  for qi in 1:nQ, bi in 1:nB, ki in 1:nK
    wx[qi, bi, ki] = ocv(xid[qi, bi, ki])
  end
  ws = [ocv(sid[qi]) for qi in 1:nQ]
  wg = [ocv(gid[pp_]) for pp_ in 1:nP]
  wsS = [ocv(sSid[sg_]) for sg_ in 1:nS]
  weS = [ocv(eSid[sg_]) for sg_ in 1:nS]
  wi = [ocv(iid[sg_]) for sg_ in 1:nS]
  wcB = [ocv(cBid[bi]) for bi in 1:nB]
  woB = [ocv(oBid[bi]) for bi in 1:nB]
  wcR = [ocv(cRid[rr]) for rr in 1:nR]
  woR = [ocv(oRid[rr]) for rr in 1:nR]
  wcP = [ocv(cPid[qi]) for qi in 1:nQ]
  woP = ocv(oPid)
  wz = Float64[OC[tt[3]] for tt in zlist]
  hasz = any(x_ -> x_ != 0.0, wz)
  idleW = any(x_ -> x_ > 0.0, wi)
  sl = [Tuple{Float64,Float64,Int}[] for _ in 1:nS]
  ptr = zeros(Int, nB)
  ready = zeros(nB)
  cbbuf = zeros(nB)
  cand = Float64[]
  svbuf = zeros(nK + 1)
  function earliest(q::Int, b::Int, r0::Float64)
    t = max(r0, SB[b])
    if q <= nP && SP[q] > 0
      L = sl[SP[q]]
      a = Tpre[q]
      w = TSO[q]
      changed = true
      while changed
        changed = false
        for e in L
          e[3] == b && continue
          if t + a + w > e[1] + 1e-9 && e[2] > t + a + 1e-9
            t = e[2] - a
            changed = true
          end
        end
      end
    end
    return t
  end
  function timing!(seqs::Vector{Vector{Int}}, s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int})
    fill!(s, 0.0)
    fill!(blk, 0)
    fill!(pos, 0)
    total = 0
    for b in 1:nB
      sq = seqs[b]
      for k in eachindex(sq)
        blk[sq[k]] = b
        pos[sq[k]] = k
      end
      total += length(sq)
      ptr[b] = 1
      ready[b] = SB[b]
    end
    for g in 1:nS
      empty!(sl[g])
    end
    for step in 1:total
      bestt = Inf
      bb = 0
      for b in 1:nB
        ptr[b] <= length(seqs[b]) || continue
        tb_ = earliest(seqs[b][ptr[b]], b, ready[b])
        if tb_ < bestt - 1e-12
          bestt = tb_
          bb = b
        end
      end
      bb == 0 && return false
      q = seqs[bb][ptr[bb]]
      t = bestt
      if t > lst[q, bb] + 1e-9 || t + D[q] > cBcap[bb] + 1e-9 || t + D[q] > rcap[bb] + 1e-9 || t > scap[q] + 1e-9 || t + PT[q] > Pcap + 1e-9
        return false
      end
      s[q] = t
      ready[bb] = t + D[q]
      ptr[bb] += 1
      if q <= nP && SP[q] > 0
        push!(sl[SP[q]], (t + Tpre[q], t + Tpre[q] + TSO[q], bb))
      end
    end
    return true
  end
  function surgvals(sg::Int, s::Vector{Float64}, blk::Vector{Int})
    sSv = Inf
    eSv = 0.0
    busy = 0.0
    anyp = false
    for p in surgP[sg]
      if blk[p] > 0
        sSv = min(sSv, s[p] + Tpre[p])
        eSv = max(eSv, s[p] + TPO[p])
        busy += TSO[p]
        anyp = true
      else
        sSv = min(sSv, s[p] + c12hi[p])
        eSv = max(eSv, s[p])
      end
    end
    if !anyp
      sSv = 0.0
    end
    sSv = max(sSv, 0.0)
    return (sSv, eSv, max(0.0, eSv - sSv - busy))
  end
  function zval(p::Int, p2::Int, s::Vector{Float64}, blk::Vector{Int})
    a1 = blk[p] > 0 ? s[p] + Tpre[p] : -1.0
    a2 = blk[p2] > 0 ? s[p2] + Tpre[p2] : -1.0
    return a1 <= a2 ? 1.0 : 0.0
  end
  function score(s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int})
    obj = OCON
    mxcP = 0.0
    for q in 1:nQ
      b = blk[q]
      cp = s[q]
      if b > 0
        obj += wx[q, b, pos[q]]
        cp += PT[q]
      end
      obj += ws[q] * s[q] + wcP[q] * cp
      mxcP = max(mxcP, cp)
    end
    obj += woP * max(0.0, mxcP - EP)
    for p in 1:nP
      obj += wg[p] * (blk[p] > 0 ? max(0.0, s[p] - Sold[p]) : max(0.0, s[p]))
    end
    for sg in 1:nS
      sv = surgvals(sg, s, blk)
      obj += wsS[sg] * sv[1] + weS[sg] * sv[2] + wi[sg] * sv[3]
    end
    for b in 1:nB
      cb = 0.0
      for q in Qblist[b]
        cb = max(cb, s[q] + (blk[q] == b ? D[q] : 0.0))
      end
      cbbuf[b] = cb
      obj += wcB[b] * cb + woB[b] * max(0.0, cb - EB[b])
    end
    for r in 1:nR
      cr = 0.0
      for b in roomBlocks[r]
        cr = max(cr, cbbuf[b])
      end
      obj += wcR[r] * cr + woR[r] * max(0.0, cr - ER[r])
    end
    if hasz
      for zi in eachindex(zlist)
        obj += wz[zi] * zval(zlist[zi][1], zlist[zi][2], s, blk)
      end
    end
    return SGN * obj
  end
  function idlecost(s::Vector{Float64}, blk::Vector{Int})
    acc = 0.0
    for sg in 1:nS
      sv = surgvals(sg, s, blk)
      acc += max(wi[sg], 0.0) * sv[3]
    end
    return acc
  end
  function maxshift(seqs::Vector{Vector{Int}}, b::Int, k1::Int, k2::Int, s::Vector{Float64}, blk::Vector{Int})
    sq = seqs[b]
    md = Inf
    if k2 < length(sq)
      md = min(md, s[sq[k2 + 1]] - (s[sq[k2]] + D[sq[k2]]))
    end
    for k in k1:k2
      q = sq[k]
      md = min(md, lst[q, b] - s[q], cBcap[b] - D[q] - s[q], rcap[b] - D[q] - s[q], scap[q] - s[q], Pcap - PT[q] - s[q])
      if q <= nP && SP[q] > 0
        for p2 in surgP[SP[q]]
          b2 = blk[p2]
          (b2 == 0 || b2 == b) && continue
          if s[p2] + Tpre[p2] > s[q] + Tpre[q]
            md = min(md, s[p2] + Tpre[p2] - (s[q] + Tpre[q] + TSO[q]))
          end
        end
      end
    end
    return md
  end
  function delaypass!(seqs::Vector{Vector{Int}}, s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int}, cur::Float64, iters::Int)
    idleW || return cur
    for it in 1:iters
      imp = false
      for b in 1:nB
        sq = seqs[b]
        L = length(sq)
        for k1 in L:-1:1
          for mode in 1:2
            k2 = mode == 1 ? k1 : L
            (mode == 2 && k2 == k1) && continue
            useful = false
            for k in k1:k2
              p = sq[k]
              (p <= nP && SP[p] > 0) || continue
              others = 0
              first_ = true
              for p2 in surgP[SP[p]]
                (p2 == p || blk[p2] == 0) && continue
                others += 1
                if s[p2] + Tpre[p2] < s[p] + Tpre[p] - 1e-9
                  first_ = false
                end
              end
              if first_ && others > 0
                useful = true
              end
            end
            useful || continue
            md = maxshift(seqs, b, k1, k2, s, blk)
            md > 1e-7 || continue
            empty!(cand)
            isfinite(md) && push!(cand, md)
            for k in k1:k2
              p = sq[k]
              (p <= nP && SP[p] > 0) || continue
              push!(cand, Sold[p] - s[p])
              for p2 in surgP[SP[p]]
                (p2 == p || blk[p2] == 0) && continue
                push!(cand, s[p2] + Tpre[p2] - s[p] - Tpre[p])
                push!(cand, s[p2] + TPO[p2] - s[p] - TPO[p])
              end
            end
            bestd = 0.0
            bestv = cur
            for d in cand
              (d > 1e-7 && d <= md) || continue
              for k in k1:k2
                svbuf[k] = s[sq[k]]
                s[sq[k]] += d
              end
              v = score(s, blk, pos)
              for k in k1:k2
                s[sq[k]] = svbuf[k]
              end
              if v < bestv - 1e-9
                bestv = v
                bestd = d
              end
            end
            if bestd > 0.0
              for k in k1:k2
                s[sq[k]] += bestd
              end
              cur = bestv
              imp = true
            end
          end
        end
      end
      imp || break
    end
    return cur
  end
  function assemble(s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int})
    val = zeros(nV)
    mxcP = 0.0
    for q in 1:nQ
      b = blk[q]
      if b > 0
        val[xid[q, b, pos[q]]] = 1.0
      end
      sid[q] > 0 && (val[sid[q]] = s[q])
      cp = s[q] + (b > 0 ? PT[q] : 0.0)
      cPid[q] > 0 && (val[cPid[q]] = cp)
      mxcP = max(mxcP, cp)
    end
    oPid > 0 && (val[oPid] = max(0.0, mxcP - EP))
    for p in 1:nP
      gid[p] > 0 && (val[gid[p]] = (blk[p] > 0 ? max(0.0, s[p] - Sold[p]) : max(0.0, s[p])))
    end
    for sg in 1:nS
      sv = surgvals(sg, s, blk)
      sSid[sg] > 0 && (val[sSid[sg]] = sv[1])
      eSid[sg] > 0 && (val[eSid[sg]] = sv[2])
      iid[sg] > 0 && (val[iid[sg]] = sv[3])
    end
    for b in 1:nB
      cb = 0.0
      for q in Qblist[b]
        cb = max(cb, s[q] + (blk[q] == b ? D[q] : 0.0))
      end
      cbbuf[b] = cb
      cBid[b] > 0 && (val[cBid[b]] = cb)
      oBid[b] > 0 && (val[oBid[b]] = max(0.0, cb - EB[b]))
    end
    for r in 1:nR
      cr = 0.0
      for b in roomBlocks[r]
        cr = max(cr, cbbuf[b])
      end
      cRid[r] > 0 && (val[cRid[r]] = cr)
      oRid[r] > 0 && (val[oRid[r]] = max(0.0, cr - ER[r]))
    end
    for zi in eachindex(zlist)
      val[zlist[zi][3]] = zval(zlist[zi][1], zlist[zi][2], s, blk)
    end
    return val
  end
  function checkval(val::Vector{Float64})
    for i in 1:nV
      x0 = val[i]
      isfinite(x0) || return false
      (x0 < lbv[i] - 1e-7 || x0 > ubv[i] + 1e-7) && return false
      (intv[i] && abs(x0 - round(x0)) > 1e-9) && return false
    end
    for ri in eachindex(rterms)
      acc = 0.0
      for (j, c) in rterms[ri]
        acc += c * val[j]
      end
      (acc < rlo[ri] - 1e-6 || acc > rhi[ri] + 1e-6) && return false
    end
    return true
  end
  function todict(val::Vector{Float64})
    dd = Dict{String,Float64}()
    for i in 1:nV
      dd[vnames[i]] = val[i]
    end
    for nm in lr.original.variable_names
      haskey(dd, String(nm)) || (dd[String(nm)] = 0.0)
    end
    return dd
  end
  gseqs = [Int[] for _ in 1:nB]
  gS = zeros(nQ); gB = zeros(Int, nQ); gP = zeros(Int, nQ)
  tS = zeros(nQ); tB = zeros(Int, nQ); tP = zeros(Int, nQ)
  timing!(gseqs, gS, gB, gP)
  gsc = score(gS, gB, gP)
  gorder = [qi for qi in 1:nQ if !isempty(Bq[qi])]
  gkey = zeros(nQ)
  for qi in gorder
    gkey[qi] = maximum(-wx[qi, bi, 1] for bi in Bq[qi]) / max(D[qi], 1e-6)
  end
  sort!(gorder, by = qi -> (-gkey[qi], qi))
  tdead = T_START + 0.3 * BUDGET
  for pass in 1:2
    for qi in gorder
      time() > tdead && break
      gB[qi] > 0 && continue
      bestsc = gsc
      bestb = 0
      bestk = 0
      for bi in Bq[qi]
        Lb = length(gseqs[bi])
        Lb >= nK && continue
        for kk in 1:(Lb + 1)
          insert!(gseqs[bi], kk, qi)
          if timing!(gseqs, tS, tB, tP)
            sc = score(tS, tB, tP)
            if sc < bestsc - 1e-9
              bestsc = sc
              bestb = bi
              bestk = kk
            end
          end
          deleteat!(gseqs[bi], kk)
        end
      end
      if bestb > 0
        insert!(gseqs[bestb], bestk, qi)
        gsc = bestsc
        timing!(gseqs, gS, gB, gP)
      end
    end
  end
  rval = zeros(nV)
  rok = false
  nsch = 0
  if timing!(gseqs, gS, gB, gP)
    gsc = delaypass!(gseqs, gS, gB, gP, score(gS, gB, gP), 3)
    rval = assemble(gS, gB, gP)
    rok = checkval(rval)
    nsch = count(x_ -> x_ > 0, gB)
  end
  if !rok
    zseqs = [Int[] for _ in 1:nB]
    timing!(zseqs, tS, tB, tP)
    rval = assemble(tS, tB, tP)
    nsch = 0
  end
  robj = OCON + sum(OC .* rval)
  return Dict{String,Any}("method" => "agent_generated", "variables" => todict(rval), "diagnostics" => Dict{String,Any}("scheduled" => nsch, "objective" => robj, "greedy_ok" => rok))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  T_START = time()
  BUDGET = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  MDL = lr.original.model
  SGN = lr.original.objective_sense == :Max ? -1.0 : 1.0
  allv = all_variables(MDL)
  nV = length(allv)
  vidx = Dict{VariableRef,Int}()
  for ii in 1:nV
    vidx[allv[ii]] = ii
  end
  vnames = String[name(vv) for vv in allv]
  lbv = Float64[has_lower_bound(vv) ? lower_bound(vv) : -Inf for vv in allv]
  ubv = Float64[has_upper_bound(vv) ? upper_bound(vv) : Inf for vv in allv]
  intv = Bool[is_binary(vv) || is_integer(vv) for vv in allv]
  for ii in 1:nV
    if is_binary(allv[ii])
      lbv[ii] = max(lbv[ii], 0.0)
      ubv[ii] = min(ubv[ii], 1.0)
    end
  end
  xlist = NTuple{4,Int}[]
  zlist = NTuple{3,Int}[]
  brk = Dict{String,Vector{Tuple{Int,Int}}}()
  scal = Dict{String,Int}()
  for ii in 1:nV
    nm = vnames[ii]
    if startswith(nm, "x_")
      pr = split(nm, '_')
      if length(pr) == 4
        a1 = tryparse(Int, pr[2]); a2 = tryparse(Int, pr[3]); a3 = tryparse(Int, pr[4])
        if a1 !== nothing && a2 !== nothing && a3 !== nothing
          push!(xlist, (a1, a2, a3, ii))
          continue
        end
      end
    end
    if startswith(nm, "z_")
      pr = split(nm, '_')
      if length(pr) == 3
        a1 = tryparse(Int, pr[2]); a2 = tryparse(Int, pr[3])
        if a1 !== nothing && a2 !== nothing
          push!(zlist, (a1, a2, ii))
          continue
        end
      end
    end
    lb_ = findfirst(isequal('['), nm)
    if lb_ !== nothing && endswith(nm, "]")
      a1 = tryparse(Int, nm[lb_+1:end-1])
      if a1 !== nothing
        push!(get!(brk, nm[1:lb_-1], Tuple{Int,Int}[]), (a1, ii))
        continue
      end
    end
    scal[nm] = ii
  end
  nQ = maximum(tt[1] for tt in xlist)
  nB = maximum(tt[2] for tt in xlist)
  nK = maximum(tt[3] for tt in xlist)
  xid = zeros(Int, nQ, nB, nK)
  for tt in xlist
    xid[tt[1], tt[2], tt[3]] = tt[4]
  end
  function idvec(key::String, n0::Int)
    L = get(brk, key, Tuple{Int,Int}[])
    n = n0
    for tt in L
      n = max(n, tt[1])
    end
    out = zeros(Int, n)
    for tt in L
      out[tt[1]] = tt[2]
    end
    return out
  end
  sid = idvec("s", nQ)
  gid = idvec("g", 0)
  nP = length(gid)
  sSid = idvec("sS", 0)
  nS = length(sSid)
  eSid = idvec("eS", nS)
  iid = idvec("i", nS)
  cBid = idvec("cB", nB)
  oBid = idvec("oB", nB)
  cRid = idvec("cR", 0)
  nR = length(cRid)
  oRid = idvec("oR", nR)
  cPid = idvec("cPACU", nQ)
  oPid = get(scal, "oPACU", 0)
  rterms = Vector{Vector{Tuple{Int,Float64}}}()
  rlo = Float64[]
  rhi = Float64[]
  rowof = Dict{String,Int}()
  for (FF, SS) in list_of_constraint_types(MDL)
    FF <: GenericAffExpr || continue
    for cref in all_constraints(MDL, FF, SS)
      co = constraint_object(cref)
      st = co.set
      cst = Float64(co.func.constant)
      lo_ = -Inf
      hi_ = Inf
      if st isa MOI.LessThan
        hi_ = Float64(st.upper) - cst
      elseif st isa MOI.GreaterThan
        lo_ = Float64(st.lower) - cst
      elseif st isa MOI.EqualTo
        lo_ = Float64(st.value) - cst
        hi_ = lo_
      elseif st isa MOI.Interval
        lo_ = Float64(st.lower) - cst
        hi_ = Float64(st.upper) - cst
      else
        continue
      end
      tv = Tuple{Int,Float64}[]
      for (vv, cc) in co.func.terms
        push!(tv, (vidx[vv], Float64(cc)))
      end
      push!(rterms, tv)
      push!(rlo, lo_)
      push!(rhi, hi_)
      rowof[name(cref)] = length(rterms)
    end
  end
  function rc(ri::Int, vi::Int)
    (ri == 0 || vi == 0) && return 0.0
    acc = 0.0
    for (j, c) in rterms[ri]
      if j == vi
        acc += c
      end
    end
    return acc
  end
  rowget(nmx::String) = get(rowof, nmx, 0)
  Qb = [falses(nQ) for _ in 1:nB]
  SB = zeros(nB)
  D = zeros(nQ)
  for bi in 1:nB, qi in 1:nQ
    r6 = rowget("c6_$(bi)_$(qi)")
    r6 == 0 && continue
    Qb[bi][qi] = true
    SB[bi] = max(SB[bi], -rc(r6, xid[qi, bi, 1]))
    r15 = rowget("c15_$(bi)_$(qi)_1")
    if r15 > 0
      D[qi] = max(D[qi], -rc(r15, xid[qi, bi, 1]))
    end
  end
  lst = fill(-Inf, nQ, nB)
  for qi in 1:nQ
    r10 = rowget("c10_$(qi)")
    for bi in 1:nB
      Qb[bi][qi] || continue
      lst[qi, bi] = r10 > 0 ? -rc(r10, xid[qi, bi, 1]) : Inf
    end
  end
  EB = fill(Inf, nB)
  OmaxB = fill(Inf, nB)
  for bi in 1:nB
    r16 = rowget("c16_$(bi)")
    r16 > 0 && (EB[bi] = -rlo[r16])
    r17 = rowget("c17_$(bi)")
    r17 > 0 && (OmaxB[bi] = rhi[r17])
  end
  roomof = zeros(Int, nB)
  for bi in 1:nB
    for qi in 1:nQ
      Qb[bi][qi] || continue
      r18 = rowget("c18_$(bi)_$(qi)_1")
      r18 == 0 && continue
      for rr in 1:nR
        if rc(r18, cRid[rr]) > 0.5
          roomof[bi] = rr
        end
      end
      break
    end
  end
  ER = fill(Inf, nR)
  OmaxR = fill(Inf, nR)
  for rr in 1:nR
    r19 = rowget("c19_$(rr)")
    r19 > 0 && (ER[rr] = -rlo[r19])
    r20 = rowget("c20_$(rr)")
    r20 > 0 && (OmaxR[rr] = rhi[r20])
  end
  EP = rowget("c22_1") > 0 ? -rlo[rowget("c22_1")] : Inf
  OmaxP = rowget("c23") > 0 ? rhi[rowget("c23")] : Inf
  Pcap = EP + OmaxP
  PT = zeros(nQ)
  for qi in 1:nQ
    r21 = rowget("c21_$(qi)")
    r21 == 0 && continue
    for bi in 1:nB
      if Qb[bi][qi]
        PT[qi] = -rc(r21, xid[qi, bi, 1])
        break
      end
    end
  end
  Sold = zeros(nP)
  for pp_ in 1:nP
    r11 = rowget("c11_$(pp_)")
    r11 > 0 && (Sold[pp_] = rc(r11, xid[pp_, 1, 1]))
  end
  SP = zeros(Int, nP)
  Tpre = zeros(nP)
  TPO = zeros(nP)
  TSO = zeros(nP)
  c12hi = fill(Inf, nP)
  for sg_ in 1:nS
    r14 = rowget("c14_$(sg_)")
    for pp_ in 1:nP
      r12 = rowget("c12_$(sg_)_$(pp_)")
      r12 == 0 && continue
      SP[pp_] = sg_
      c12hi[pp_] = rhi[r12]
      Tpre[pp_] = rhi[r12] - rc(r12, xid[pp_, 1, 1])
      r13 = rowget("c13_$(sg_)_$(pp_)")
      r13 > 0 && (TPO[pp_] = -rc(r13, xid[pp_, 1, 1]))
      r14 > 0 && (TSO[pp_] = rc(r14, xid[pp_, 1, 1]))
    end
  end
  surgP = [Int[] for _ in 1:nS]
  for pp_ in 1:nP
    SP[pp_] > 0 && push!(surgP[SP[pp_]], pp_)
  end
  Qblist = [findall(Qb[bi]) for bi in 1:nB]
  Bq = [[bi for bi in 1:nB if Qb[bi][qi]] for qi in 1:nQ]
  roomBlocks = [[bi for bi in 1:nB if roomof[bi] == rr] for rr in 1:nR]
  cBcap = [EB[bi] + OmaxB[bi] for bi in 1:nB]
  cRcap = [ER[rr] + OmaxR[rr] for rr in 1:nR]
  rcap = [roomof[bi] > 0 ? cRcap[roomof[bi]] : Inf for bi in 1:nB]
  scap = fill(Inf, nQ)
  for qi in 1:nQ
    for bi in Bq[qi]
      scap[qi] = min(scap[qi], cBcap[bi], rcap[bi])
    end
  end
  OC = zeros(nV)
  OBJF = objective_function(MDL)
  OCON = Float64(OBJF.constant)
  for (vv, cc) in OBJF.terms
    OC[vidx[vv]] += Float64(cc)
  end
  ocv(i::Int) = i > 0 ? OC[i] : 0.0
  wx = zeros(nQ, nB, nK)
  for qi in 1:nQ, bi in 1:nB, ki in 1:nK
    wx[qi, bi, ki] = ocv(xid[qi, bi, ki])
  end
  ws = [ocv(sid[qi]) for qi in 1:nQ]
  wg = [ocv(gid[pp_]) for pp_ in 1:nP]
  wsS = [ocv(sSid[sg_]) for sg_ in 1:nS]
  weS = [ocv(eSid[sg_]) for sg_ in 1:nS]
  wi = [ocv(iid[sg_]) for sg_ in 1:nS]
  wcB = [ocv(cBid[bi]) for bi in 1:nB]
  woB = [ocv(oBid[bi]) for bi in 1:nB]
  wcR = [ocv(cRid[rr]) for rr in 1:nR]
  woR = [ocv(oRid[rr]) for rr in 1:nR]
  wcP = [ocv(cPid[qi]) for qi in 1:nQ]
  woP = ocv(oPid)
  wz = Float64[OC[tt[3]] for tt in zlist]
  hasz = any(x_ -> x_ != 0.0, wz)
  idleW = any(x_ -> x_ > 0.0, wi)
  sl = [Tuple{Float64,Float64,Int}[] for _ in 1:nS]
  ptr = zeros(Int, nB)
  ready = zeros(nB)
  cbbuf = zeros(nB)
  cand = Float64[]
  svbuf = zeros(nK + 1)
  function earliest(q::Int, b::Int, r0::Float64)
    t = max(r0, SB[b])
    if q <= nP && SP[q] > 0
      L = sl[SP[q]]
      a = Tpre[q]
      w = TSO[q]
      changed = true
      while changed
        changed = false
        for e in L
          e[3] == b && continue
          if t + a + w > e[1] + 1e-9 && e[2] > t + a + 1e-9
            t = e[2] - a
            changed = true
          end
        end
      end
    end
    return t
  end
  function timing!(seqs::Vector{Vector{Int}}, s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int})
    fill!(s, 0.0)
    fill!(blk, 0)
    fill!(pos, 0)
    total = 0
    for b in 1:nB
      sq = seqs[b]
      for k in eachindex(sq)
        blk[sq[k]] = b
        pos[sq[k]] = k
      end
      total += length(sq)
      ptr[b] = 1
      ready[b] = SB[b]
    end
    for g in 1:nS
      empty!(sl[g])
    end
    for step in 1:total
      bestt = Inf
      bb = 0
      for b in 1:nB
        ptr[b] <= length(seqs[b]) || continue
        tb_ = earliest(seqs[b][ptr[b]], b, ready[b])
        if tb_ < bestt - 1e-12
          bestt = tb_
          bb = b
        end
      end
      bb == 0 && return false
      q = seqs[bb][ptr[bb]]
      t = bestt
      if t > lst[q, bb] + 1e-9 || t + D[q] > cBcap[bb] + 1e-9 || t + D[q] > rcap[bb] + 1e-9 || t > scap[q] + 1e-9 || t + PT[q] > Pcap + 1e-9
        return false
      end
      s[q] = t
      ready[bb] = t + D[q]
      ptr[bb] += 1
      if q <= nP && SP[q] > 0
        push!(sl[SP[q]], (t + Tpre[q], t + Tpre[q] + TSO[q], bb))
      end
    end
    return true
  end
  function surgvals(sg::Int, s::Vector{Float64}, blk::Vector{Int})
    sSv = Inf
    eSv = 0.0
    busy = 0.0
    anyp = false
    for p in surgP[sg]
      if blk[p] > 0
        sSv = min(sSv, s[p] + Tpre[p])
        eSv = max(eSv, s[p] + TPO[p])
        busy += TSO[p]
        anyp = true
      else
        sSv = min(sSv, s[p] + c12hi[p])
        eSv = max(eSv, s[p])
      end
    end
    if !anyp
      sSv = 0.0
    end
    sSv = max(sSv, 0.0)
    return (sSv, eSv, max(0.0, eSv - sSv - busy))
  end
  function zval(p::Int, p2::Int, s::Vector{Float64}, blk::Vector{Int})
    a1 = blk[p] > 0 ? s[p] + Tpre[p] : -1.0
    a2 = blk[p2] > 0 ? s[p2] + Tpre[p2] : -1.0
    return a1 <= a2 ? 1.0 : 0.0
  end
  function score(s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int})
    obj = OCON
    mxcP = 0.0
    for q in 1:nQ
      b = blk[q]
      cp = s[q]
      if b > 0
        obj += wx[q, b, pos[q]]
        cp += PT[q]
      end
      obj += ws[q] * s[q] + wcP[q] * cp
      mxcP = max(mxcP, cp)
    end
    obj += woP * max(0.0, mxcP - EP)
    for p in 1:nP
      obj += wg[p] * (blk[p] > 0 ? max(0.0, s[p] - Sold[p]) : max(0.0, s[p]))
    end
    for sg in 1:nS
      sv = surgvals(sg, s, blk)
      obj += wsS[sg] * sv[1] + weS[sg] * sv[2] + wi[sg] * sv[3]
    end
    for b in 1:nB
      cb = 0.0
      for q in Qblist[b]
        cb = max(cb, s[q] + (blk[q] == b ? D[q] : 0.0))
      end
      cbbuf[b] = cb
      obj += wcB[b] * cb + woB[b] * max(0.0, cb - EB[b])
    end
    for r in 1:nR
      cr = 0.0
      for b in roomBlocks[r]
        cr = max(cr, cbbuf[b])
      end
      obj += wcR[r] * cr + woR[r] * max(0.0, cr - ER[r])
    end
    if hasz
      for zi in eachindex(zlist)
        obj += wz[zi] * zval(zlist[zi][1], zlist[zi][2], s, blk)
      end
    end
    return SGN * obj
  end
  function idlecost(s::Vector{Float64}, blk::Vector{Int})
    acc = 0.0
    for sg in 1:nS
      sv = surgvals(sg, s, blk)
      acc += max(wi[sg], 0.0) * sv[3]
    end
    return acc
  end
  function maxshift(seqs::Vector{Vector{Int}}, b::Int, k1::Int, k2::Int, s::Vector{Float64}, blk::Vector{Int})
    sq = seqs[b]
    md = Inf
    if k2 < length(sq)
      md = min(md, s[sq[k2 + 1]] - (s[sq[k2]] + D[sq[k2]]))
    end
    for k in k1:k2
      q = sq[k]
      md = min(md, lst[q, b] - s[q], cBcap[b] - D[q] - s[q], rcap[b] - D[q] - s[q], scap[q] - s[q], Pcap - PT[q] - s[q])
      if q <= nP && SP[q] > 0
        for p2 in surgP[SP[q]]
          b2 = blk[p2]
          (b2 == 0 || b2 == b) && continue
          if s[p2] + Tpre[p2] > s[q] + Tpre[q]
            md = min(md, s[p2] + Tpre[p2] - (s[q] + Tpre[q] + TSO[q]))
          end
        end
      end
    end
    return md
  end
  function delaypass!(seqs::Vector{Vector{Int}}, s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int}, cur::Float64, iters::Int)
    idleW || return cur
    for it in 1:iters
      imp = false
      for b in 1:nB
        sq = seqs[b]
        L = length(sq)
        for k1 in L:-1:1
          for mode in 1:2
            k2 = mode == 1 ? k1 : L
            (mode == 2 && k2 == k1) && continue
            useful = false
            for k in k1:k2
              p = sq[k]
              (p <= nP && SP[p] > 0) || continue
              others = 0
              first_ = true
              for p2 in surgP[SP[p]]
                (p2 == p || blk[p2] == 0) && continue
                others += 1
                if s[p2] + Tpre[p2] < s[p] + Tpre[p] - 1e-9
                  first_ = false
                end
              end
              if first_ && others > 0
                useful = true
              end
            end
            useful || continue
            md = maxshift(seqs, b, k1, k2, s, blk)
            md > 1e-7 || continue
            empty!(cand)
            isfinite(md) && push!(cand, md)
            for k in k1:k2
              p = sq[k]
              (p <= nP && SP[p] > 0) || continue
              push!(cand, Sold[p] - s[p])
              for p2 in surgP[SP[p]]
                (p2 == p || blk[p2] == 0) && continue
                push!(cand, s[p2] + Tpre[p2] - s[p] - Tpre[p])
                push!(cand, s[p2] + TPO[p2] - s[p] - TPO[p])
              end
            end
            bestd = 0.0
            bestv = cur
            for d in cand
              (d > 1e-7 && d <= md) || continue
              for k in k1:k2
                svbuf[k] = s[sq[k]]
                s[sq[k]] += d
              end
              v = score(s, blk, pos)
              for k in k1:k2
                s[sq[k]] = svbuf[k]
              end
              if v < bestv - 1e-9
                bestv = v
                bestd = d
              end
            end
            if bestd > 0.0
              for k in k1:k2
                s[sq[k]] += bestd
              end
              cur = bestv
              imp = true
            end
          end
        end
      end
      imp || break
    end
    return cur
  end
  function assemble(s::Vector{Float64}, blk::Vector{Int}, pos::Vector{Int})
    val = zeros(nV)
    mxcP = 0.0
    for q in 1:nQ
      b = blk[q]
      if b > 0
        val[xid[q, b, pos[q]]] = 1.0
      end
      sid[q] > 0 && (val[sid[q]] = s[q])
      cp = s[q] + (b > 0 ? PT[q] : 0.0)
      cPid[q] > 0 && (val[cPid[q]] = cp)
      mxcP = max(mxcP, cp)
    end
    oPid > 0 && (val[oPid] = max(0.0, mxcP - EP))
    for p in 1:nP
      gid[p] > 0 && (val[gid[p]] = (blk[p] > 0 ? max(0.0, s[p] - Sold[p]) : max(0.0, s[p])))
    end
    for sg in 1:nS
      sv = surgvals(sg, s, blk)
      sSid[sg] > 0 && (val[sSid[sg]] = sv[1])
      eSid[sg] > 0 && (val[eSid[sg]] = sv[2])
      iid[sg] > 0 && (val[iid[sg]] = sv[3])
    end
    for b in 1:nB
      cb = 0.0
      for q in Qblist[b]
        cb = max(cb, s[q] + (blk[q] == b ? D[q] : 0.0))
      end
      cbbuf[b] = cb
      cBid[b] > 0 && (val[cBid[b]] = cb)
      oBid[b] > 0 && (val[oBid[b]] = max(0.0, cb - EB[b]))
    end
    for r in 1:nR
      cr = 0.0
      for b in roomBlocks[r]
        cr = max(cr, cbbuf[b])
      end
      cRid[r] > 0 && (val[cRid[r]] = cr)
      oRid[r] > 0 && (val[oRid[r]] = max(0.0, cr - ER[r]))
    end
    for zi in eachindex(zlist)
      val[zlist[zi][3]] = zval(zlist[zi][1], zlist[zi][2], s, blk)
    end
    return val
  end
  function checkval(val::Vector{Float64})
    for i in 1:nV
      x0 = val[i]
      isfinite(x0) || return false
      (x0 < lbv[i] - 1e-7 || x0 > ubv[i] + 1e-7) && return false
      (intv[i] && abs(x0 - round(x0)) > 1e-9) && return false
    end
    for ri in eachindex(rterms)
      acc = 0.0
      for (j, c) in rterms[ri]
        acc += c * val[j]
      end
      (acc < rlo[ri] - 1e-6 || acc > rhi[ri] + 1e-6) && return false
    end
    return true
  end
  function todict(val::Vector{Float64})
    dd = Dict{String,Float64}()
    for i in 1:nV
      dd[vnames[i]] = val[i]
    end
    for nm in lr.original.variable_names
      haskey(dd, String(nm)) || (dd[String(nm)] = 0.0)
    end
    return dd
  end
  fsol = feasible_solution
  inobj = OCON
  for ii in 1:nV
    inobj += OC[ii] * Float64(get(fsol, vnames[ii], 0.0))
  end
  inscore = SGN * inobj
  cseqs = [Int[] for _ in 1:nB]
  for bi in 1:nB
    tmpk = Tuple{Int,Int}[]
    for qi in 1:nQ, ki in 1:nK
      xi = xid[qi, bi, ki]
      xi > 0 || continue
      if Float64(get(fsol, vnames[xi], 0.0)) > 0.5
        push!(tmpk, (ki, qi))
      end
    end
    sort!(tmpk)
    cseqs[bi] = [tt[2] for tt in tmpk]
  end
  curSeq = [copy(v_) for v_ in cseqs]
  curS = zeros(nQ); curB = zeros(Int, nQ); curP = zeros(Int, nQ)
  if !timing!(curSeq, curS, curB, curP)
    curSeq = [Int[] for _ in 1:nB]
    timing!(curSeq, curS, curB, curP)
  end
  curSc = delaypass!(curSeq, curS, curB, curP, score(curS, curB, curP), 2)
  bestSeq = [copy(v_) for v_ in curSeq]
  bestSc = curSc
  elist = [qi for qi in 1:nQ if !isempty(Bq[qi])]
  rngst = UInt64[0x2545F4914F6CDD1D]
  function rnd(n::Int)
    rngst[1] = rngst[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
    return Int((rngst[1] >> 33) % UInt64(n)) + 1
  end
  function rnd01()
    rngst[1] = rngst[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
    return Float64(rngst[1] >> 11) / 9007199254740992.0
  end
  tbase = 0.0
  for qi in elist
    tbase += abs(wx[qi, Bq[qi][1], 1])
  end
  tbase = isempty(elist) ? 1.0 : max(tbase / length(elist), 1e-3)
  T0 = 0.3 * tbase
  T1 = 0.002 * tbase
  newS = zeros(nQ); newB = zeros(Int, nQ); newP = zeros(Int, nQ)
  unl = Int[]
  asl = Int[]
  tend = T_START + max(0.0, 0.85 * BUDGET - 0.8)
  tst = time()
  iter = 0
  lastimp = 0
  while !isempty(elist)
    tnow = time()
    tnow >= tend && break
    iter += 1
    frac = (tnow - tst) / max(tend - tst, 1e-6)
    Tc = T0 * (T1 / T0)^frac
    empty!(unl)
    empty!(asl)
    for qi in elist
      if curB[qi] > 0
        push!(asl, qi)
      else
        push!(unl, qi)
      end
    end
    newSeq = [copy(v_) for v_ in curSeq]
    mv = rnd(100)
    okm = false
    if mv <= 20
      if !isempty(unl)
        q1 = unl[rnd(length(unl))]
        bl = Bq[q1]
        b1 = bl[rnd(length(bl))]
        if length(newSeq[b1]) < nK
          insert!(newSeq[b1], rnd(length(newSeq[b1]) + 1), q1)
          okm = true
        end
      end
    elseif mv <= 30
      if !isempty(asl)
        q1 = asl[rnd(length(asl))]
        deleteat!(newSeq[curB[q1]], curP[q1])
        okm = true
      end
    elseif mv <= 55
      if !isempty(asl)
        q1 = asl[rnd(length(asl))]
        b1 = curB[q1]
        deleteat!(newSeq[b1], curP[q1])
        bl = Bq[q1]
        b2 = bl[rnd(length(bl))]
        if length(newSeq[b2]) < nK
          k2_ = rnd(length(newSeq[b2]) + 1)
          if !(b2 == b1 && k2_ == curP[q1])
            insert!(newSeq[b2], k2_, q1)
            okm = true
          end
        end
      end
    elseif mv <= 75
      if length(asl) >= 2
        q1 = asl[rnd(length(asl))]
        q2 = asl[rnd(length(asl))]
        if q1 != q2
          b1 = curB[q1]
          b2 = curB[q2]
          if b1 == b2 || (Qb[b2][q1] && Qb[b1][q2])
            newSeq[b1][curP[q1]] = q2
            newSeq[b2][curP[q2]] = q1
            okm = true
          end
        end
      end
    elseif mv <= 88
      if !isempty(asl) && !isempty(unl)
        q1 = asl[rnd(length(asl))]
        q2 = unl[rnd(length(unl))]
        b1 = curB[q1]
        if Qb[b1][q2]
          newSeq[b1][curP[q1]] = q2
          okm = true
        end
      end
    else
      b1 = rnd(nB)
      L1 = length(newSeq[b1])
      if L1 >= 2
        i1 = rnd(L1)
        i2 = rnd(L1)
        if i1 != i2
          reverse!(newSeq[b1], min(i1, i2), max(i1, i2))
          okm = true
        end
      end
    end
    okm || continue
    timing!(newSeq, newS, newB, newP) || continue
    sc0 = score(newS, newB, newP)
    if SGN > 0 && sc0 - idlecost(newS, newB) >= curSc + 12.0 * Tc
      continue
    end
    nsc = delaypass!(newSeq, newS, newB, newP, sc0, 1)
    dlt = nsc - curSc
    if dlt <= 0.0 || rnd01() < exp(-dlt / Tc)
      curSeq = newSeq
      copyto!(curS, newS)
      copyto!(curB, newB)
      copyto!(curP, newP)
      curSc = nsc
      if curSc < bestSc - 1e-9
        bestSc = curSc
        bestSeq = [copy(v_) for v_ in curSeq]
        lastimp = iter
      end
    end
    if iter - lastimp > 20000
      curSeq = [copy(v_) for v_ in bestSeq]
      timing!(curSeq, curS, curB, curP)
      curSc = delaypass!(curSeq, curS, curB, curP, score(curS, curB, curP), 1)
      lastimp = iter
    end
  end
  fS = zeros(nQ); fB = zeros(Int, nQ); fP = zeros(Int, nQ)
  if timing!(bestSeq, fS, fB, fP)
    delaypass!(bestSeq, fS, fB, fP, score(fS, fB, fP), 3)
    fval = assemble(fS, fB, fP)
    if checkval(fval)
      fobj = OCON + sum(OC .* fval)
      if SGN * fobj < inscore - 1e-7
        return Dict{String,Any}("method" => "agent_generated", "variables" => todict(fval), "diagnostics" => Dict{String,Any}("iters" => iter, "objective" => fobj, "incoming_objective" => inobj, "improved" => true))
      end
    end
  end
  outv = Dict{String,Float64}()
  for (kx, vx) in fsol
    outv[String(kx)] = Float64(vx)
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("iters" => iter, "improved" => false))
end