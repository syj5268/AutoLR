function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  T0 = time()
  budget = let b = get(primal_cfg, "max_runtime_sec", 30.0); b isa Real ? Float64(b) : 30.0 end
  model = lr.original.model
  vnames = lr.original.variable_names
  nV = length(vnames)
  vidx = Dict{String,Int}()
  for i in 1:nV
    vidx[vnames[i]] = i
  end
  cvec = zeros(nV)
  for (v, c) in objective_function(model).terms
    k = get(vidx, name(v), 0)
    k > 0 && (cvec[k] += c)
  end
  lbv = fill(-Inf, nV); ubv = fill(Inf, nV); binv = falses(nV)
  for v in all_variables(model)
    k = get(vidx, name(v), 0)
    k == 0 && continue
    if is_binary(v)
      binv[k] = true; lbv[k] = 0.0; ubv[k] = 1.0
    end
    has_lower_bound(v) && (lbv[k] = max(lbv[k], lower_bound(v)))
    has_upper_bound(v) && (ubv[k] = min(ubv[k], upper_bound(v)))
  end
  prefs = ["vio_fair_shift_", "vio_fair_", "vio_gender_", "vio_skill_", "vio_load_", "age_group_max_", "age_group_min_", "f_in_room_", "m_in_room_", "in_room_", "both_rooms_", "ever_assigned_", "trans_", "dist_", "x_", "y_"]
  pcode = [7, 8, 14, 10, 6, 15, 16, 12, 13, 3, 4, 9, 11, 5, 2, 1]
  pnk = [3, 2, 2, 2, 2, 2, 2, 2, 2, 3, 4, 2, 2, 2, 3, 3]
  vkind = zeros(Int, nV)
  vkey = [Int[] for _ in 1:nV]
  for i in 1:nV
    nm = vnames[i]
    for j in eachindex(prefs)
      startswith(nm, prefs[j]) || continue
      toks = split(nm[length(prefs[j])+1:end], "_")
      ks = Int[]
      for t in toks
        q = tryparse(Int, t)
        q === nothing && break
        push!(ks, q)
      end
      if length(toks) == pnk[j] && length(ks) == pnk[j]
        vkind[i] = pcode[j]; vkey[i] = ks
      end
      break
    end
  end
  mP = 1; mN = 1; mR = 1; mS = 3
  for i in 1:nV
    k = vkind[i]; kk = vkey[i]
    if k == 1
      mP = max(mP, kk[1]); mR = max(mR, kk[2]); mS = max(mS, kk[3])
    elseif k == 2
      mP = max(mP, kk[1]); mN = max(mN, kk[2]); mS = max(mS, kk[3])
    elseif k == 3
      mN = max(mN, kk[1]); mR = max(mR, kk[2]); mS = max(mS, kk[3])
    elseif k == 9
      mP = max(mP, kk[1]); mN = max(mN, kk[2])
    elseif k == 5 || k == 6
      mN = max(mN, kk[1]); mS = max(mS, kk[2])
    elseif k >= 12
      mR = max(mR, kk[1]); mS = max(mS, kk[2])
    end
  end
  maxP = mP; maxN = mN; maxR = mR; S = mS
  yid = zeros(Int, maxP, maxR, S); xid = zeros(Int, maxP, maxN, S); inid = zeros(Int, maxN, maxR, S)
  bid = zeros(Int, maxN, maxR, maxR, S); did = zeros(Int, maxN, S); vlid = zeros(Int, maxN, S)
  fsid = zeros(Int, maxN, maxN, S); fgid = zeros(Int, maxN, maxN); evid = zeros(Int, maxP, maxN)
  vsid = zeros(Int, maxP, S); trid = zeros(Int, maxP, S + 1)
  fid = zeros(Int, maxR, S); mid = zeros(Int, maxR, S); vgid = zeros(Int, maxR, S); axid = zeros(Int, maxR, S); anid = zeros(Int, maxR, S)
  idarr = Dict{Int,Any}(1 => yid, 2 => xid, 3 => inid, 4 => bid, 5 => did, 6 => vlid, 7 => fsid, 8 => fgid, 9 => evid, 10 => vsid, 12 => fid, 13 => mid, 14 => vgid, 15 => axid, 16 => anid)
  for i in 1:nV
    k = vkind[i]
    k == 0 && continue
    kk = vkey[i]
    if k == 11
      if checkbounds(Bool, trid, kk[1], kk[2] + 1)
        trid[kk[1], kk[2] + 1] = i
      else
        vkind[i] = 0
      end
    else
      A = idarr[k]
      if checkbounds(Bool, A, kk...)
        A[kk...] = i
      else
        vkind[i] = 0
      end
    end
  end
  ridx = Vector{Vector{Int}}(); rcf = Vector{Vector{Float64}}(); rsen = Int[]; rrhs = Float64[]; rtag = String[]
  for (F, St) in list_of_constraint_types(model)
    F <: GenericAffExpr || continue
    for cref in all_constraints(model, F, St)
      co = constraint_object(cref)
      st = co.set
      sn = st isa MOI.LessThan ? 1 : (st isa MOI.GreaterThan ? -1 : (st isa MOI.EqualTo ? 0 : 99))
      sn == 99 && continue
      fn = co.func
      id = Int[]; cf = Float64[]
      for (v, c) in fn.terms
        k = get(vidx, name(v), 0)
        if k > 0
          push!(id, k); push!(cf, c)
        end
      end
      push!(ridx, id); push!(rcf, cf); push!(rsen, sn); push!(rrhs, MOI.constant(st) - fn.constant)
      nm = name(cref)
      u = findfirst('_', nm)
      push!(rtag, u === nothing ? nm : nm[1:u-1])
    end
  end
  cap = fill(1e9, maxR, S); female = fill(-1, maxP)
  c15set = [Int[] for _ in 1:maxP]; c15s = zeros(Int, maxP)
  age16 = zeros(maxP, maxR, S); c17cy = zeros(maxP, maxR, S); c17rhs = fill(Inf, maxP, maxR, S); c17a = ones(maxP, maxR, S)
  c18c = zeros(maxR, S); c18rhs = fill(Inf, maxR, S); c18a = ones(maxR, S)
  qual = falses(maxP, maxN, S); fixedEv = falses(maxP, maxN)
  wl = zeros(maxP, S); ml = zeros(maxN, S)
  dbc = zeros(maxN, maxR, maxR, S); dic = zeros(maxN, maxR, S); d0 = zeros(maxN, S)
  for i in eachindex(rtag)
    tg = rtag[i]; id = ridx[i]; cf = rcf[i]
    if tg == "c11"
      for j in eachindex(id)
        if vkind[id[j]] == 1 && cf[j] > 0
          kk = vkey[id[j]]; cap[kk[2], kk[3]] = rrhs[i] / cf[j]; break
        end
      end
    elseif tg == "c12"
      p = 0; g = -1
      for j in eachindex(id)
        kd = vkind[id[j]]
        kd == 1 && (p = vkey[id[j]][1])
        kd == 12 && (g = 1)
        kd == 13 && (g = 0)
      end
      (p > 0 && g >= 0) && (female[p] = g)
    elseif tg == "c15"
      for j in eachindex(id)
        if vkind[id[j]] == 1
          kk = vkey[id[j]]; push!(c15set[kk[1]], kk[2]); c15s[kk[1]] = kk[3]
        end
      end
    elseif tg == "c16" || tg == "c17"
      a = 0.0; cy = 0.0; kk = Int[]
      for j in eachindex(id)
        kd = vkind[id[j]]
        (kd == 15 || kd == 16) && (a = cf[j])
        kd == 1 && (cy = cf[j]; kk = vkey[id[j]])
      end
      if length(kk) == 3 && a != 0
        if tg == "c16"
          age16[kk[1], kk[2], kk[3]] = (rrhs[i] - cy) / a
        elseif a > 0
          c17cy[kk[1], kk[2], kk[3]] = cy; c17rhs[kk[1], kk[2], kk[3]] = rrhs[i]; c17a[kk[1], kk[2], kk[3]] = a
        end
      end
    elseif tg == "c18"
      a = 0.0; cy = 0.0; rs = Int[]
      for j in eachindex(id)
        kd = vkind[id[j]]
        kd == 16 && (a = cf[j]; rs = vkey[id[j]])
        kd == 1 && (cy = cf[j])
      end
      if length(rs) == 2 && a > 0
        c18c[rs[1], rs[2]] = cy; c18rhs[rs[1], rs[2]] = rrhs[i]; c18a[rs[1], rs[2]] = a
      end
    elseif tg == "c21"
      for j in eachindex(id)
        if vkind[id[j]] == 2
          kk = vkey[id[j]]; qual[kk[1], kk[2], kk[3]] = true
        end
      end
    elseif tg == "c22"
      if length(id) == 1 && vkind[id[1]] == 9 && rsen[i] == 0 && rrhs[i] / cf[1] > 0.5
        kk = vkey[id[1]]; fixedEv[kk[1], kk[2]] = true
      end
    elseif tg == "c23"
      ns = Int[]
      for j in eachindex(id)
        vkind[id[j]] == 6 && (ns = vkey[id[j]])
      end
      if length(ns) == 2
        ml[ns[1], ns[2]] = rrhs[i]
        for j in eachindex(id)
          if vkind[id[j]] == 2
            kk = vkey[id[j]]; wl[kk[1], kk[3]] = cf[j]
          end
        end
      end
    elseif tg == "c28"
      a = 0.0; ns = Int[]
      for j in eachindex(id)
        vkind[id[j]] == 5 && (a = cf[j]; ns = vkey[id[j]])
      end
      if a != 0 && length(ns) == 2
        d0[ns[1], ns[2]] = rrhs[i] / a
        for j in eachindex(id)
          kd = vkind[id[j]]; kk = vkey[id[j]]
          kd == 4 && (dbc[kk[1], kk[2], kk[3], kk[4]] = -cf[j] / a)
          kd == 3 && (dic[kk[1], kk[2], kk[3]] = -cf[j] / a)
        end
      end
    end
  end
  earlyS = sort(unique(Int[vkey[i][3] for i in 1:nV if vkind[i] == 1]))
  roomS = sort(unique(vcat(earlyS, Int[vkey[i][2] for i in 1:nV if vkind[i] == 15])))
  earlyPat = [Int[] for _ in 1:S]
  for s in earlyS, p in 1:maxP
    for r in 1:maxR
      if yid[p, r, s] > 0
        push!(earlyPat[s], p); break
      end
    end
  end
  patsS = [Int[] for _ in 1:S]; nursS = [Int[] for _ in 1:S]
  for s in 1:S
    for p in 1:maxP
      for n in 1:maxN
        if xid[p, n, s] > 0
          push!(patsS[s], p); break
        end
      end
    end
    for n in 1:maxN
      hx = vlid[n, s] > 0
      if !hx
        for p in 1:maxP
          if xid[p, n, s] > 0
            hx = true; break
          end
        end
      end
      hx && push!(nursS[s], n)
    end
  end
  sroom(s) = s - mod(s - 1, 3)
  trL = [Int[] for _ in 1:maxP]
  for p in 1:maxP, s in 0:S
    trid[p, s + 1] > 0 && push!(trL[p], s)
  end
  rlw = zeros(maxP, maxN, S)
  for p in 1:maxP, n in 1:maxN, s in 1:S
    (xid[p, n, s] > 0 && ml[n, s] > 0) && (rlw[p, n, s] = wl[p, s] / ml[n, s])
  end
  incost = zeros(maxN, maxR, S); bcost = zeros(maxN, maxR, maxR, S)
  for n in 1:maxN, s in 1:S
    wd = did[n, s] > 0 ? cvec[did[n, s]] : 0.0
    for r in 1:maxR
      incost[n, r, s] = (inid[n, r, s] > 0 ? cvec[inid[n, r, s]] : 0.0) + wd * dic[n, r, s]
      for rp in 1:maxR
        bcost[n, r, rp, s] = (bid[n, r, rp, s] > 0 ? cvec[bid[n, r, rp, s]] : 0.0) + wd * dbc[n, r, rp, s]
      end
    end
  end
  function tval(p, s, roomOf)
    if s == 0
      c15s[p] > 0 || return 0.0
      return (roomOf[p, c15s[p]] in c15set[p]) ? 1.0 : 0.0
    end
    rn = s + 1 <= S ? roomOf[p, s + 1] : 0
    ro = s - 2 >= 1 ? roomOf[p, s - 2] : 0
    return (rn > 0 && rn != ro) ? 1.0 : 0.0
  end
  function roomvals(r, s, roomOf)
    cnt = 0; hf = false; hm = false; amax = 0.0; ub = Inf; eq = 0.0
    for p in earlyPat[s]
      iny = roomOf[p, s] == r
      if iny
        cnt += 1
        if female[p] == 1
          hf = true
        elseif female[p] == 0
          hm = true
        end
        amax = max(amax, age16[p, r, s])
        yid[p, r, s] > 0 && (eq += cvec[yid[p, r, s]])
      end
      if c17rhs[p, r, s] < Inf
        ub = min(ub, (c17rhs[p, r, s] - c17cy[p, r, s] * (iny ? 1.0 : 0.0)) / c17a[p, r, s])
      end
    end
    if c18rhs[r, s] < Inf
      ub = min(ub, (c18rhs[r, s] - c18c[r, s] * cnt) / c18a[r, s])
    end
    amin = max(0.0, min(ub, amax))
    return amax, amin, hf, hm, ((hf && hm) ? 1.0 : 0.0), cnt, eq
  end
  function derive(roomOf, nurseOf)
    val = zeros(nV)
    for s in earlyS, p in earlyPat[s]
      r = roomOf[p, s]
      (r > 0 && yid[p, r, s] > 0) && (val[yid[p, r, s]] = 1.0)
    end
    for s in roomS, r in 1:maxR
      amax, amin, hf, hm, vg, cnt, eq = roomvals(r, s, roomOf)
      axid[r, s] > 0 && (val[axid[r, s]] = amax)
      anid[r, s] > 0 && (val[anid[r, s]] = amin)
      fid[r, s] > 0 && (val[fid[r, s]] = hf ? 1.0 : 0.0)
      mid[r, s] > 0 && (val[mid[r, s]] = hm ? 1.0 : 0.0)
      vgid[r, s] > 0 && (val[vgid[r, s]] = vg)
    end
    for p in 1:maxP, s in trL[p]
      val[trid[p, s + 1]] = tval(p, s, roomOf)
    end
    evf = copy(fixedEv); rel = zeros(maxN, S); ld = zeros(maxN, S); inr = falses(maxN, maxR, S)
    for s in 1:S
      sr = sroom(s)
      for p in patsS[s]
        n = nurseOf[p, s]
        n == 0 && continue
        xid[p, n, s] > 0 && (val[xid[p, n, s]] = 1.0)
        evf[p, n] = true
        ld[n, s] += wl[p, s]; rel[n, s] += rlw[p, n, s]
        vsid[p, s] > 0 && (val[vsid[p, s]] = qual[p, n, s] ? 0.0 : 1.0)
        if sr >= 1
          r = roomOf[p, sr]
          r > 0 && (inr[n, r, s] = true)
        end
      end
    end
    for p in 1:maxP, n in 1:maxN
      evid[p, n] > 0 && (val[evid[p, n]] = evf[p, n] ? 1.0 : 0.0)
    end
    Rt = zeros(maxN)
    for n in 1:maxN, s in 1:S
      vlid[n, s] > 0 || continue
      val[vlid[n, s]] = max(0.0, ld[n, s] - ml[n, s])
      Rt[n] += rel[n, s]
    end
    for n in 1:maxN, n2 in 1:maxN, s in 1:S
      f = fsid[n, n2, s]
      f > 0 && (val[f] = max(0.0, rel[n, s] - rel[n2, s]))
    end
    for n in 1:maxN, n2 in 1:maxN
      f = fgid[n, n2]
      f > 0 && (val[f] = max(0.0, Rt[n] - Rt[n2]))
    end
    for n in 1:maxN, s in 1:S
      dsum = d0[n, s]
      for r in 1:maxR
        inid[n, r, s] > 0 && (val[inid[n, r, s]] = inr[n, r, s] ? 1.0 : 0.0)
        inr[n, r, s] && (dsum += dic[n, r, s])
        for rp in 1:maxR
          bb = inr[n, r, s] && inr[n, rp, s]
          bid[n, r, rp, s] > 0 && (val[bid[n, r, rp, s]] = bb ? 1.0 : 0.0)
          bb && (dsum += dbc[n, r, rp, s])
        end
      end
      did[n, s] > 0 && (val[did[n, s]] = dsum)
    end
    return val
  end
  function isfeas(val)
    for i in eachindex(rsen)
      lhs = 0.0
      id = ridx[i]; cf = rcf[i]
      for j in eachindex(id)
        lhs += cf[j] * val[id[j]]
      end
      tol = 1e-6 * max(1.0, abs(rrhs[i]))
      sn = rsen[i]
      if sn == 1
        lhs <= rrhs[i] + tol || return false
      elseif sn == -1
        lhs >= rrhs[i] - tol || return false
      else
        abs(lhs - rrhs[i]) <= tol || return false
      end
    end
    for k in 1:nV
      (val[k] >= lbv[k] - 1e-9 && val[k] <= ubv[k] + 1e-9) || return false
    end
    return true
  end
  function mkout(val, diag)
    vars = Dict{String,Float64}()
    for k in 1:nV
      v = val[k]
      binv[k] && (v = v > 0.5 ? 1.0 : 0.0)
      v = min(max(v, lbv[k]), ubv[k])
      vars[vnames[k]] = v
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
  end
  src = Dict{String,Float64}()
  curv = Dict{String,Float64}()
  ap = get(raw_data, "aggregate_primal", nothing)
  if ap isa AbstractDict
    av = get(ap, "variables", nothing)
    if av isa AbstractDict
      for (k, v) in av
        v isa Real && (src[string(k)] = Float64(v))
      end
    end
  end
  rv = get(raw_data, "variables", nothing)
  if rv isa AbstractDict
    for (k, v) in rv
      v isa Real && (curv[string(k)] = Float64(v))
    end
  end
  useagg = !isempty(src)
  aY = zeros(maxP, maxR, S); aX = zeros(maxP, maxN, S)
  for k in 1:nV
    kd = vkind[k]
    (kd == 1 || kd == 2) || continue
    v = useagg ? get(src, vnames[k], 0.0) : get(curv, vnames[k], 0.0)
    kk = vkey[k]
    if kd == 1
      aY[kk[1], kk[2], kk[3]] = v
    else
      aX[kk[1], kk[2], kk[3]] = v
    end
  end
  mass = Dict{NTuple{4,Int},Float64}()
  try
    dv = get(raw_data, "dual_variables", nothing)
    rdl = lr.relaxed_data
    if dv isa AbstractVector
      for j in 1:min(length(dv), length(rdl))
        nmj = string(rdl[j].name)
        startswith(nmj, "c26_") || continue
        toks = split(nmj, "_")
        length(toks) == 5 || continue
        q1 = tryparse(Int, toks[2]); q2 = tryparse(Int, toks[3]); q3 = tryparse(Int, toks[4]); q4 = tryparse(Int, toks[5])
        (q1 === nothing || q2 === nothing || q3 === nothing || q4 === nothing) && continue
        dj = dv[j]
        dj isa Real || continue
        mass[(q1, q2, q3, q4)] = abs(Float64(dj))
      end
    end
  catch
  end
  wT = 0.0; wG = 0.0; wA = 0.0; wE = 0.0; wInS = 0.0; nIn = 0; wEv = 0.0
  for k in 1:nV
    kd = vkind[k]
    if kd == 11
      wT = max(wT, cvec[k])
    elseif kd == 14
      wG = max(wG, cvec[k])
    elseif kd == 15
      wA = max(wA, cvec[k])
    elseif kd == 1
      wE = max(wE, cvec[k])
    elseif kd == 3
      wInS += cvec[k]; nIn += 1
    elseif kd == 9
      wEv = max(wEv, cvec[k])
    end
  end
  kap = 0.5 * ((nIn > 0 ? wInS / nIn : 0.0) + wEv) + 1e-3
  agmx = -Inf; agmn = Inf
  for k in 1:nV
    if vkind[k] == 1
      kk = vkey[k]; a = age16[kk[1], kk[2], kk[3]]
      agmx = max(agmx, a); agmn = min(agmn, a)
    end
  end
  span = agmx > agmn ? agmx - agmn : 1.0
  Wn = max(wT + wG + wA * span + wE, 1e-9)
  function buildsol!(roomOf, nurseOf)
    cntA = zeros(Int, maxR); hfA = falses(maxR); hmA = falses(maxR); amxA = zeros(maxR); amnA = zeros(maxR)
    for s in earlyS
      pl = earlyPat[s]
      isempty(pl) && continue
      fill!(cntA, 0); fill!(hfA, false); fill!(hmA, false)
      conf = zeros(length(pl))
      for j in eachindex(pl)
        p = pl[j]; b1 = -1.0; b2 = -1.0
        for r in 1:maxR
          yid[p, r, s] > 0 || continue
          v = aY[p, r, s]
          if v > b1
            b2 = b1; b1 = v
          elseif v > b2
            b2 = v
          end
        end
        conf[j] = b1 - max(b2, 0.0)
      end
      ord = sort(collect(1:length(pl)), by = j -> (-conf[j], pl[j]))
      for j in ord
        p = pl[j]
        prev = 0; wtp = 0.0
        if c15s[p] == s && !isempty(c15set[p])
          for r in 1:maxR
            if yid[p, r, s] > 0 && !(r in c15set[p])
              prev = r; break
            end
          end
          wtp = trid[p, 1] > 0 ? cvec[trid[p, 1]] : wT
        elseif s - 3 >= 1 && roomOf[p, s - 3] > 0
          prev = roomOf[p, s - 3]
          wtp = trid[p, s] > 0 ? cvec[trid[p, s]] : 0.0
        end
        best = 0; bs = -Inf
        for r in 1:maxR
          yid[p, r, s] > 0 || continue
          cntA[r] + 1 <= cap[r, s] + 1e-9 || continue
          pen = cvec[yid[p, r, s]]
          (prev > 0 && r != prev) && (pen += wtp)
          if female[p] == 1 && hmA[r] && !hfA[r]
            pen += wG
          elseif female[p] == 0 && hfA[r] && !hmA[r]
            pen += wG
          end
          if cntA[r] > 0
            a = age16[p, r, s]
            pen += wA * (max(0.0, a - amxA[r]) + max(0.0, amnA[r] - a))
          end
          sc = aY[p, r, s] - 0.5 * pen / Wn
          if sc > bs + 1e-12
            bs = sc; best = r
          end
        end
        if best == 0
          for r in 1:maxR
            if yid[p, r, s] > 0 && (best == 0 || cntA[r] < cntA[best])
              best = r
            end
          end
        end
        best == 0 && continue
        roomOf[p, s] = best
        a = age16[p, best, s]
        if cntA[best] == 0
          amxA[best] = a; amnA[best] = a
        else
          amxA[best] = max(amxA[best], a); amnA[best] = min(amnA[best], a)
        end
        cntA[best] += 1
        female[p] == 1 && (hfA[best] = true)
        female[p] == 0 && (hmA[best] = true)
      end
    end
    ld = zeros(maxN); rl = zeros(maxN); inr = falses(maxN, maxR); everA = copy(fixedEv); RtotA = zeros(maxN)
    function bscore(n, r, B, s)
      c = 0.0; swl = 0.0; srl = 0.0; gx = 0.0; gm = 0.0
      for p in B
        xid[p, n, s] > 0 || return Inf
        swl += wl[p, s]; srl += rlw[p, n, s]
        (vsid[p, s] > 0 && !qual[p, n, s]) && (c += cvec[vsid[p, s]])
        (evid[p, n] > 0 && !everA[p, n]) && (c += cvec[evid[p, n]])
        gx += aX[p, n, s]
        r > 0 && (gm += get(mass, (p, n, r, s), 0.0))
      end
      if vlid[n, s] > 0
        c += cvec[vlid[n, s]] * (max(0.0, ld[n] + swl - ml[n, s]) - max(0.0, ld[n] - ml[n, s]))
      end
      nr = rl[n] + srl; nR = RtotA[n] + srl
      for n2 in 1:maxN
        n2 == n && continue
        f = fsid[n, n2, s]
        f > 0 && (c += cvec[f] * (max(0.0, nr - rl[n2]) - max(0.0, rl[n] - rl[n2])))
        f = fsid[n2, n, s]
        f > 0 && (c += cvec[f] * (max(0.0, rl[n2] - nr) - max(0.0, rl[n2] - rl[n])))
        g = fgid[n, n2]
        g > 0 && (c += cvec[g] * (max(0.0, nR - RtotA[n2]) - max(0.0, RtotA[n] - RtotA[n2])))
        g = fgid[n2, n]
        g > 0 && (c += cvec[g] * (max(0.0, RtotA[n2] - nR) - max(0.0, RtotA[n2] - RtotA[n])))
      end
      if r > 0 && !inr[n, r]
        c += incost[n, r, s]
        for rp in 1:maxR
          inr[n, rp] && (c += bcost[n, r, rp, s] + bcost[n, rp, r, s])
        end
      end
      return c - kap * gx - gm
    end
    for s in 1:S
      pl = patsS[s]
      isempty(pl) && continue
      nl = nursS[s]; sr = sroom(s)
      fill!(ld, 0.0); fill!(rl, 0.0); fill!(inr, false)
      blocks = Tuple{Int,Vector{Int}}[]
      for r in 1:maxR
        B = Int[p for p in pl if sr >= 1 && roomOf[p, sr] == r]
        isempty(B) || push!(blocks, (r, B))
      end
      for p in pl
        (sr >= 1 && roomOf[p, sr] > 0) || push!(blocks, (0, [p]))
      end
      sort!(blocks, by = bk -> (-sum(wl[q, s] for q in bk[2]), bk[1]))
      for (r, B) in blocks
        bn = 0; bc = Inf
        for n in nl
          c = bscore(n, r, B, s)
          if c < bc - 1e-12
            bc = c; bn = n
          end
        end
        groups = Tuple{Int,Vector{Int}}[]
        if bn > 0
          push!(groups, (bn, B))
        else
          for p in B
            pn = 0; pc = Inf
            for n in nl
              c = bscore(n, r, [p], s)
              if c < pc - 1e-12
                pc = c; pn = n
              end
            end
            if pn == 0
              for n in 1:maxN
                if xid[p, n, s] > 0
                  pn = n; break
                end
              end
            end
            pn > 0 && push!(groups, (pn, [p]))
          end
        end
        for (n, G) in groups
          for p in G
            nurseOf[p, s] = n
            everA[p, n] = true
            ld[n] += wl[p, s]; rl[n] += rlw[p, n, s]
            r > 0 && (inr[n, r] = true)
          end
        end
      end
      for n in nl
        vlid[n, s] > 0 && (RtotA[n] += rl[n])
      end
    end
    return nothing
  end
  roomOf = zeros(Int, maxP, S); nurseOf = zeros(Int, maxP, S)
  built = false
  try
    buildsol!(roomOf, nurseOf)
    built = true
  catch
    built = false
  end
  ok = false; obj = 0.0; val = zeros(nV)
  if built
    val = derive(roomOf, nurseOf)
    ok = isfeas(val)
    obj = sum(cvec .* val)
  end
  if !ok
    for alt in (curv, src)
      isempty(alt) && continue
      r2 = zeros(Int, maxP, S); n2 = zeros(Int, maxP, S); bYv = fill(-1.0, maxP, S); bXv = fill(-1.0, maxP, S)
      for k in 1:nV
        kd = vkind[k]
        (kd == 1 || kd == 2) || continue
        v = get(alt, vnames[k], 0.0); kk = vkey[k]
        if kd == 1
          v > bYv[kk[1], kk[3]] && (bYv[kk[1], kk[3]] = v; r2[kk[1], kk[3]] = kk[2])
        else
          v > bXv[kk[1], kk[3]] && (bXv[kk[1], kk[3]] = v; n2[kk[1], kk[3]] = kk[2])
        end
      end
      val2 = derive(r2, n2)
      if isfeas(val2)
        return mkout(val2, Dict{String,Any}("fallback" => true, "obj" => sum(cvec .* val2)))
      end
    end
  end
  return mkout(val, Dict{String,Any}("obj" => obj, "feasible_check" => ok, "used_aggregate" => useagg, "n_mass" => length(mass), "secs" => time() - T0))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  T0 = time()
  budget = let b = get(primal_cfg, "max_runtime_sec", 30.0); b isa Real ? Float64(b) : 30.0 end
  model = lr.original.model
  vnames = lr.original.variable_names
  nV = length(vnames)
  vidx = Dict{String,Int}()
  for i in 1:nV
    vidx[vnames[i]] = i
  end
  cvec = zeros(nV)
  for (v, c) in objective_function(model).terms
    k = get(vidx, name(v), 0)
    k > 0 && (cvec[k] += c)
  end
  lbv = fill(-Inf, nV); ubv = fill(Inf, nV); binv = falses(nV)
  for v in all_variables(model)
    k = get(vidx, name(v), 0)
    k == 0 && continue
    if is_binary(v)
      binv[k] = true; lbv[k] = 0.0; ubv[k] = 1.0
    end
    has_lower_bound(v) && (lbv[k] = max(lbv[k], lower_bound(v)))
    has_upper_bound(v) && (ubv[k] = min(ubv[k], upper_bound(v)))
  end
  fsval = zeros(nV)
  for k in 1:nV
    v = get(feasible_solution, vnames[k], 0.0)
    fsval[k] = v isa Real ? Float64(v) : 0.0
  end
  fsobj = sum(cvec .* fsval)
  function retfs(msg)
    vars = Dict{String,Float64}()
    for k in 1:nV
      vars[vnames[k]] = fsval[k]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("note" => msg, "obj" => fsobj))
  end
  prefs = ["vio_fair_shift_", "vio_fair_", "vio_gender_", "vio_skill_", "vio_load_", "age_group_max_", "age_group_min_", "f_in_room_", "m_in_room_", "in_room_", "both_rooms_", "ever_assigned_", "trans_", "dist_", "x_", "y_"]
  pcode = [7, 8, 14, 10, 6, 15, 16, 12, 13, 3, 4, 9, 11, 5, 2, 1]
  pnk = [3, 2, 2, 2, 2, 2, 2, 2, 2, 3, 4, 2, 2, 2, 3, 3]
  vkind = zeros(Int, nV)
  vkey = [Int[] for _ in 1:nV]
  for i in 1:nV
    nm = vnames[i]
    for j in eachindex(prefs)
      startswith(nm, prefs[j]) || continue
      toks = split(nm[length(prefs[j])+1:end], "_")
      ks = Int[]
      for t in toks
        q = tryparse(Int, t)
        q === nothing && break
        push!(ks, q)
      end
      if length(toks) == pnk[j] && length(ks) == pnk[j]
        vkind[i] = pcode[j]; vkey[i] = ks
      end
      break
    end
  end
  mP = 1; mN = 1; mR = 1; mS = 3
  for i in 1:nV
    k = vkind[i]; kk = vkey[i]
    if k == 1
      mP = max(mP, kk[1]); mR = max(mR, kk[2]); mS = max(mS, kk[3])
    elseif k == 2
      mP = max(mP, kk[1]); mN = max(mN, kk[2]); mS = max(mS, kk[3])
    elseif k == 3
      mN = max(mN, kk[1]); mR = max(mR, kk[2]); mS = max(mS, kk[3])
    elseif k == 9
      mP = max(mP, kk[1]); mN = max(mN, kk[2])
    elseif k == 5 || k == 6
      mN = max(mN, kk[1]); mS = max(mS, kk[2])
    elseif k >= 12
      mR = max(mR, kk[1]); mS = max(mS, kk[2])
    end
  end
  maxP = mP; maxN = mN; maxR = mR; S = mS
  yid = zeros(Int, maxP, maxR, S); xid = zeros(Int, maxP, maxN, S); inid = zeros(Int, maxN, maxR, S)
  bid = zeros(Int, maxN, maxR, maxR, S); did = zeros(Int, maxN, S); vlid = zeros(Int, maxN, S)
  fsid = zeros(Int, maxN, maxN, S); fgid = zeros(Int, maxN, maxN); evid = zeros(Int, maxP, maxN)
  vsid = zeros(Int, maxP, S); trid = zeros(Int, maxP, S + 1)
  fid = zeros(Int, maxR, S); mid = zeros(Int, maxR, S); vgid = zeros(Int, maxR, S); axid = zeros(Int, maxR, S); anid = zeros(Int, maxR, S)
  idarr = Dict{Int,Any}(1 => yid, 2 => xid, 3 => inid, 4 => bid, 5 => did, 6 => vlid, 7 => fsid, 8 => fgid, 9 => evid, 10 => vsid, 12 => fid, 13 => mid, 14 => vgid, 15 => axid, 16 => anid)
  for i in 1:nV
    k = vkind[i]
    k == 0 && continue
    kk = vkey[i]
    if k == 11
      if checkbounds(Bool, trid, kk[1], kk[2] + 1)
        trid[kk[1], kk[2] + 1] = i
      else
        vkind[i] = 0
      end
    else
      A = idarr[k]
      if checkbounds(Bool, A, kk...)
        A[kk...] = i
      else
        vkind[i] = 0
      end
    end
  end
  ridx = Vector{Vector{Int}}(); rcf = Vector{Vector{Float64}}(); rsen = Int[]; rrhs = Float64[]; rtag = String[]
  for (F, St) in list_of_constraint_types(model)
    F <: GenericAffExpr || continue
    for cref in all_constraints(model, F, St)
      co = constraint_object(cref)
      st = co.set
      sn = st isa MOI.LessThan ? 1 : (st isa MOI.GreaterThan ? -1 : (st isa MOI.EqualTo ? 0 : 99))
      sn == 99 && continue
      fn = co.func
      id = Int[]; cf = Float64[]
      for (v, c) in fn.terms
        k = get(vidx, name(v), 0)
        if k > 0
          push!(id, k); push!(cf, c)
        end
      end
      push!(ridx, id); push!(rcf, cf); push!(rsen, sn); push!(rrhs, MOI.constant(st) - fn.constant)
      nm = name(cref)
      u = findfirst('_', nm)
      push!(rtag, u === nothing ? nm : nm[1:u-1])
    end
  end
  cap = fill(1e9, maxR, S); female = fill(-1, maxP)
  c15set = [Int[] for _ in 1:maxP]; c15s = zeros(Int, maxP)
  age16 = zeros(maxP, maxR, S); c17cy = zeros(maxP, maxR, S); c17rhs = fill(Inf, maxP, maxR, S); c17a = ones(maxP, maxR, S)
  c18c = zeros(maxR, S); c18rhs = fill(Inf, maxR, S); c18a = ones(maxR, S)
  qual = falses(maxP, maxN, S); fixedEv = falses(maxP, maxN)
  wl = zeros(maxP, S); ml = zeros(maxN, S)
  dbc = zeros(maxN, maxR, maxR, S); dic = zeros(maxN, maxR, S); d0 = zeros(maxN, S)
  for i in eachindex(rtag)
    tg = rtag[i]; id = ridx[i]; cf = rcf[i]
    if tg == "c11"
      for j in eachindex(id)
        if vkind[id[j]] == 1 && cf[j] > 0
          kk = vkey[id[j]]; cap[kk[2], kk[3]] = rrhs[i] / cf[j]; break
        end
      end
    elseif tg == "c12"
      p = 0; g = -1
      for j in eachindex(id)
        kd = vkind[id[j]]
        kd == 1 && (p = vkey[id[j]][1])
        kd == 12 && (g = 1)
        kd == 13 && (g = 0)
      end
      (p > 0 && g >= 0) && (female[p] = g)
    elseif tg == "c15"
      for j in eachindex(id)
        if vkind[id[j]] == 1
          kk = vkey[id[j]]; push!(c15set[kk[1]], kk[2]); c15s[kk[1]] = kk[3]
        end
      end
    elseif tg == "c16" || tg == "c17"
      a = 0.0; cy = 0.0; kk = Int[]
      for j in eachindex(id)
        kd = vkind[id[j]]
        (kd == 15 || kd == 16) && (a = cf[j])
        kd == 1 && (cy = cf[j]; kk = vkey[id[j]])
      end
      if length(kk) == 3 && a != 0
        if tg == "c16"
          age16[kk[1], kk[2], kk[3]] = (rrhs[i] - cy) / a
        elseif a > 0
          c17cy[kk[1], kk[2], kk[3]] = cy; c17rhs[kk[1], kk[2], kk[3]] = rrhs[i]; c17a[kk[1], kk[2], kk[3]] = a
        end
      end
    elseif tg == "c18"
      a = 0.0; cy = 0.0; rs = Int[]
      for j in eachindex(id)
        kd = vkind[id[j]]
        kd == 16 && (a = cf[j]; rs = vkey[id[j]])
        kd == 1 && (cy = cf[j])
      end
      if length(rs) == 2 && a > 0
        c18c[rs[1], rs[2]] = cy; c18rhs[rs[1], rs[2]] = rrhs[i]; c18a[rs[1], rs[2]] = a
      end
    elseif tg == "c21"
      for j in eachindex(id)
        if vkind[id[j]] == 2
          kk = vkey[id[j]]; qual[kk[1], kk[2], kk[3]] = true
        end
      end
    elseif tg == "c22"
      if length(id) == 1 && vkind[id[1]] == 9 && rsen[i] == 0 && rrhs[i] / cf[1] > 0.5
        kk = vkey[id[1]]; fixedEv[kk[1], kk[2]] = true
      end
    elseif tg == "c23"
      ns = Int[]
      for j in eachindex(id)
        vkind[id[j]] == 6 && (ns = vkey[id[j]])
      end
      if length(ns) == 2
        ml[ns[1], ns[2]] = rrhs[i]
        for j in eachindex(id)
          if vkind[id[j]] == 2
            kk = vkey[id[j]]; wl[kk[1], kk[3]] = cf[j]
          end
        end
      end
    elseif tg == "c28"
      a = 0.0; ns = Int[]
      for j in eachindex(id)
        vkind[id[j]] == 5 && (a = cf[j]; ns = vkey[id[j]])
      end
      if a != 0 && length(ns) == 2
        d0[ns[1], ns[2]] = rrhs[i] / a
        for j in eachindex(id)
          kd = vkind[id[j]]; kk = vkey[id[j]]
          kd == 4 && (dbc[kk[1], kk[2], kk[3], kk[4]] = -cf[j] / a)
          kd == 3 && (dic[kk[1], kk[2], kk[3]] = -cf[j] / a)
        end
      end
    end
  end
  earlyS = sort(unique(Int[vkey[i][3] for i in 1:nV if vkind[i] == 1]))
  roomS = sort(unique(vcat(earlyS, Int[vkey[i][2] for i in 1:nV if vkind[i] == 15])))
  earlyPat = [Int[] for _ in 1:S]
  for s in earlyS, p in 1:maxP
    for r in 1:maxR
      if yid[p, r, s] > 0
        push!(earlyPat[s], p); break
      end
    end
  end
  patsS = [Int[] for _ in 1:S]; nursS = [Int[] for _ in 1:S]
  for s in 1:S
    for p in 1:maxP
      for n in 1:maxN
        if xid[p, n, s] > 0
          push!(patsS[s], p); break
        end
      end
    end
    for n in 1:maxN
      hx = vlid[n, s] > 0
      if !hx
        for p in 1:maxP
          if xid[p, n, s] > 0
            hx = true; break
          end
        end
      end
      hx && push!(nursS[s], n)
    end
  end
  sroom(s) = s - mod(s - 1, 3)
  trL = [Int[] for _ in 1:maxP]
  for p in 1:maxP, s in 0:S
    trid[p, s + 1] > 0 && push!(trL[p], s)
  end
  rlw = zeros(maxP, maxN, S)
  for p in 1:maxP, n in 1:maxN, s in 1:S
    (xid[p, n, s] > 0 && ml[n, s] > 0) && (rlw[p, n, s] = wl[p, s] / ml[n, s])
  end
  incost = zeros(maxN, maxR, S); bcost = zeros(maxN, maxR, maxR, S)
  for n in 1:maxN, s in 1:S
    wd = did[n, s] > 0 ? cvec[did[n, s]] : 0.0
    for r in 1:maxR
      incost[n, r, s] = (inid[n, r, s] > 0 ? cvec[inid[n, r, s]] : 0.0) + wd * dic[n, r, s]
      for rp in 1:maxR
        bcost[n, r, rp, s] = (bid[n, r, rp, s] > 0 ? cvec[bid[n, r, rp, s]] : 0.0) + wd * dbc[n, r, rp, s]
      end
    end
  end
  function tval(p, s, roomOf)
    if s == 0
      c15s[p] > 0 || return 0.0
      return (roomOf[p, c15s[p]] in c15set[p]) ? 1.0 : 0.0
    end
    rn = s + 1 <= S ? roomOf[p, s + 1] : 0
    ro = s - 2 >= 1 ? roomOf[p, s - 2] : 0
    return (rn > 0 && rn != ro) ? 1.0 : 0.0
  end
  function roomvals(r, s, roomOf)
    cnt = 0; hf = false; hm = false; amax = 0.0; ub = Inf; eq = 0.0
    for p in earlyPat[s]
      iny = roomOf[p, s] == r
      if iny
        cnt += 1
        if female[p] == 1
          hf = true
        elseif female[p] == 0
          hm = true
        end
        amax = max(amax, age16[p, r, s])
        yid[p, r, s] > 0 && (eq += cvec[yid[p, r, s]])
      end
      if c17rhs[p, r, s] < Inf
        ub = min(ub, (c17rhs[p, r, s] - c17cy[p, r, s] * (iny ? 1.0 : 0.0)) / c17a[p, r, s])
      end
    end
    if c18rhs[r, s] < Inf
      ub = min(ub, (c18rhs[r, s] - c18c[r, s] * cnt) / c18a[r, s])
    end
    amin = max(0.0, min(ub, amax))
    return amax, amin, hf, hm, ((hf && hm) ? 1.0 : 0.0), cnt, eq
  end
  function derive(roomOf, nurseOf)
    val = zeros(nV)
    for s in earlyS, p in earlyPat[s]
      r = roomOf[p, s]
      (r > 0 && yid[p, r, s] > 0) && (val[yid[p, r, s]] = 1.0)
    end
    for s in roomS, r in 1:maxR
      amax, amin, hf, hm, vg, cnt, eq = roomvals(r, s, roomOf)
      axid[r, s] > 0 && (val[axid[r, s]] = amax)
      anid[r, s] > 0 && (val[anid[r, s]] = amin)
      fid[r, s] > 0 && (val[fid[r, s]] = hf ? 1.0 : 0.0)
      mid[r, s] > 0 && (val[mid[r, s]] = hm ? 1.0 : 0.0)
      vgid[r, s] > 0 && (val[vgid[r, s]] = vg)
    end
    for p in 1:maxP, s in trL[p]
      val[trid[p, s + 1]] = tval(p, s, roomOf)
    end
    evf = copy(fixedEv); rel = zeros(maxN, S); ld = zeros(maxN, S); inr = falses(maxN, maxR, S)
    for s in 1:S
      sr = sroom(s)
      for p in patsS[s]
        n = nurseOf[p, s]
        n == 0 && continue
        xid[p, n, s] > 0 && (val[xid[p, n, s]] = 1.0)
        evf[p, n] = true
        ld[n, s] += wl[p, s]; rel[n, s] += rlw[p, n, s]
        vsid[p, s] > 0 && (val[vsid[p, s]] = qual[p, n, s] ? 0.0 : 1.0)
        if sr >= 1
          r = roomOf[p, sr]
          r > 0 && (inr[n, r, s] = true)
        end
      end
    end
    for p in 1:maxP, n in 1:maxN
      evid[p, n] > 0 && (val[evid[p, n]] = evf[p, n] ? 1.0 : 0.0)
    end
    Rt = zeros(maxN)
    for n in 1:maxN, s in 1:S
      vlid[n, s] > 0 || continue
      val[vlid[n, s]] = max(0.0, ld[n, s] - ml[n, s])
      Rt[n] += rel[n, s]
    end
    for n in 1:maxN, n2 in 1:maxN, s in 1:S
      f = fsid[n, n2, s]
      f > 0 && (val[f] = max(0.0, rel[n, s] - rel[n2, s]))
    end
    for n in 1:maxN, n2 in 1:maxN
      f = fgid[n, n2]
      f > 0 && (val[f] = max(0.0, Rt[n] - Rt[n2]))
    end
    for n in 1:maxN, s in 1:S
      dsum = d0[n, s]
      for r in 1:maxR
        inid[n, r, s] > 0 && (val[inid[n, r, s]] = inr[n, r, s] ? 1.0 : 0.0)
        inr[n, r, s] && (dsum += dic[n, r, s])
        for rp in 1:maxR
          bb = inr[n, r, s] && inr[n, rp, s]
          bid[n, r, rp, s] > 0 && (val[bid[n, r, rp, s]] = bb ? 1.0 : 0.0)
          bb && (dsum += dbc[n, r, rp, s])
        end
      end
      did[n, s] > 0 && (val[did[n, s]] = dsum)
    end
    return val
  end
  function isfeas(val)
    for i in eachindex(rsen)
      lhs = 0.0
      id = ridx[i]; cf = rcf[i]
      for j in eachindex(id)
        lhs += cf[j] * val[id[j]]
      end
      tol = 1e-6 * max(1.0, abs(rrhs[i]))
      sn = rsen[i]
      if sn == 1
        lhs <= rrhs[i] + tol || return false
      elseif sn == -1
        lhs >= rrhs[i] - tol || return false
      else
        abs(lhs - rrhs[i]) <= tol || return false
      end
    end
    for k in 1:nV
      (val[k] >= lbv[k] - 1e-9 && val[k] <= ubv[k] + 1e-9) || return false
    end
    return true
  end
  function mkout(val, diag)
    vars = Dict{String,Float64}()
    for k in 1:nV
      v = val[k]
      binv[k] && (v = v > 0.5 ? 1.0 : 0.0)
      v = min(max(v, lbv[k]), ubv[k])
      vars[vnames[k]] = v
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
  end
  deadline = T0 + max(0.05, 0.88 * budget - 0.2)
  E3 = NTuple{3,Int}
  try
    roomOf = zeros(Int, maxP, S); nurseOf = zeros(Int, maxP, S)
    for k in 1:nV
      kd = vkind[k]
      (kd == 1 || kd == 2) || continue
      fsval[k] > 0.5 || continue
      kk = vkey[k]
      if kd == 1
        roomOf[kk[1], kk[3]] = kk[2]
      else
        nurseOf[kk[1], kk[3]] = kk[2]
      end
    end
    for s in earlyS, p in earlyPat[s]
      roomOf[p, s] == 0 && return retfs("incomplete_rooms")
    end
    for s in 1:S, p in patsS[s]
      nurseOf[p, s] == 0 && return retfs("incomplete_nurses")
    end
    pS = [Int[] for _ in 1:maxP]
    for s in 1:S, p in patsS[s]
      push!(pS[p], s)
    end
    relS = zeros(maxN, S); Rtot = zeros(maxN); shc = zeros(S); trc = zeros(maxP); evc = zeros(maxP)
    cntR = zeros(Int, maxR, S)
    loadb = zeros(maxN); relb = zeros(maxN); inrb = falses(maxN, maxR)
    function roomcost(r, s)
      amax, amin, hf, hm, vg, cnt, eq = roomvals(r, s, roomOf)
      c = eq
      axid[r, s] > 0 && (c += cvec[axid[r, s]] * amax)
      anid[r, s] > 0 && (c += cvec[anid[r, s]] * amin)
      (fid[r, s] > 0 && hf) && (c += cvec[fid[r, s]])
      (mid[r, s] > 0 && hm) && (c += cvec[mid[r, s]])
      vgid[r, s] > 0 && (c += cvec[vgid[r, s]] * vg)
      return c
    end
    function transcost(p)
      c = 0.0
      for s in trL[p]
        c += cvec[trid[p, s + 1]] * tval(p, s, roomOf)
      end
      return c
    end
    function evcost(p)
      c = 0.0
      for n in 1:maxN
        e = evid[p, n]
        (e == 0 || cvec[e] == 0.0) && continue
        if fixedEv[p, n]
          c += cvec[e]; continue
        end
        for s in pS[p]
          if nurseOf[p, s] == n
            c += cvec[e]; break
          end
        end
      end
      return c
    end
    function shiftcost!(s)
      nl = nursS[s]
      for n in nl
        loadb[n] = 0.0; relb[n] = 0.0
        for r in 1:maxR
          inrb[n, r] = false
        end
      end
      c = 0.0
      sr = sroom(s)
      for p in patsS[s]
        n = nurseOf[p, s]
        n == 0 && continue
        loadb[n] += wl[p, s]; relb[n] += rlw[p, n, s]
        (vsid[p, s] > 0 && !qual[p, n, s]) && (c += cvec[vsid[p, s]])
        if sr >= 1
          r = roomOf[p, sr]
          r > 0 && (inrb[n, r] = true)
        end
      end
      for n in nl
        vlid[n, s] > 0 && (c += cvec[vlid[n, s]] * max(0.0, loadb[n] - ml[n, s]))
        for r in 1:maxR
          inrb[n, r] || continue
          c += incost[n, r, s]
          for rp in 1:maxR
            inrb[n, rp] && (c += bcost[n, r, rp, s])
          end
        end
      end
      for n in nl, n2 in nl
        f = fsid[n, n2, s]
        f > 0 && (c += cvec[f] * max(0.0, relb[n] - relb[n2]))
      end
      for n in nl
        vlid[n, s] > 0 && (Rtot[n] += relb[n] - relS[n, s])
        relS[n, s] = relb[n]
      end
      return c
    end
    function fairG()
      c = 0.0
      for n in 1:maxN, n2 in 1:maxN
        f = fgid[n, n2]
        f > 0 && (c += cvec[f] * max(0.0, Rtot[n] - Rtot[n2]))
      end
      return c
    end
    function fullinit!()
      fill!(relS, 0.0); fill!(Rtot, 0.0); fill!(cntR, 0)
      for s in earlyS, p in earlyPat[s]
        r = roomOf[p, s]
        r > 0 && (cntR[r, s] += 1)
      end
      tot = 0.0
      for s in roomS, r in 1:maxR
        tot += roomcost(r, s)
      end
      for s in 1:S
        shc[s] = shiftcost!(s); tot += shc[s]
      end
      for p in 1:maxP
        trc[p] = transcost(p); evc[p] = evcost(p); tot += trc[p] + evc[p]
      end
      return tot + fairG()
    end
    cur = Ref(0.0)
    cur[] = fullinit!()
    function try_move(rch::Vector{NTuple{3,Int}}, nch::Vector{NTuple{3,Int}}, thr::Float64)
      (isempty(rch) && isempty(nch)) && return (false, Inf)
      rs = Tuple{Int,Int}[]; trp = Int[]; ts = Int[]; evp = Int[]
      for (p, s, r) in rch
        (r >= 1 && r <= maxR && yid[p, r, s] > 0) || return (false, Inf)
        push!(rs, (roomOf[p, s], s)); push!(rs, (r, s)); push!(trp, p)
        for t in s:min(S, s + 2)
          sroom(t) == s && push!(ts, t)
        end
      end
      for (p, s, n) in nch
        (n >= 1 && n <= maxN && xid[p, n, s] > 0) || return (false, Inf)
        push!(ts, s); push!(evp, p)
      end
      unique!(rs); unique!(trp); unique!(ts); unique!(evp)
      hasN = !isempty(nch)
      oldc = 0.0
      for (r, s) in rs
        oldc += roomcost(r, s)
      end
      for p in trp
        oldc += trc[p]
      end
      for t in ts
        oldc += shc[t]
      end
      for p in evp
        oldc += evc[p]
      end
      hasN && (oldc += fairG())
      oldR = zeros(Int, length(rch)); oldN = zeros(Int, length(nch))
      for j in eachindex(rch)
        p = rch[j][1]; s = rch[j][2]; r = rch[j][3]
        oldR[j] = roomOf[p, s]
        cntR[roomOf[p, s], s] -= 1; roomOf[p, s] = r; cntR[r, s] += 1
      end
      ok = true
      for (r, s) in rs
        cntR[r, s] > cap[r, s] + 1e-9 && (ok = false)
      end
      if !ok
        for j in length(rch):-1:1
          p = rch[j][1]; s = rch[j][2]; r = rch[j][3]
          cntR[r, s] -= 1; roomOf[p, s] = oldR[j]; cntR[oldR[j], s] += 1
        end
        return (false, Inf)
      end
      for j in eachindex(nch)
        p = nch[j][1]; s = nch[j][2]
        oldN[j] = nurseOf[p, s]
        nurseOf[p, s] = nch[j][3]
      end
      newc = 0.0
      for (r, s) in rs
        newc += roomcost(r, s)
      end
      ntr = zeros(length(trp)); nsh = zeros(length(ts)); nev = zeros(length(evp))
      for j in eachindex(trp)
        ntr[j] = transcost(trp[j]); newc += ntr[j]
      end
      for j in eachindex(ts)
        nsh[j] = shiftcost!(ts[j]); newc += nsh[j]
      end
      for j in eachindex(evp)
        nev[j] = evcost(evp[j]); newc += nev[j]
      end
      hasN && (newc += fairG())
      d = newc - oldc
      if d < thr
        for j in eachindex(trp)
          trc[trp[j]] = ntr[j]
        end
        for j in eachindex(ts)
          shc[ts[j]] = nsh[j]
        end
        for j in eachindex(evp)
          evc[evp[j]] = nev[j]
        end
        cur[] += d
        return (true, d)
      end
      for j in length(nch):-1:1
        nurseOf[nch[j][1], nch[j][2]] = oldN[j]
      end
      for j in length(rch):-1:1
        p = rch[j][1]; s = rch[j][2]; r = rch[j][3]
        cntR[r, s] -= 1; roomOf[p, s] = oldR[j]; cntR[oldR[j], s] += 1
      end
      for t in ts
        shiftcost!(t)
      end
      return (false, d)
    end
    function swapch(s, n1, n2)
      ch = E3[]
      for q in patsS[s]
        nq = nurseOf[q, s]
        if nq == n1
          xid[q, n2, s] > 0 || return E3[]
          push!(ch, (q, s, n2))
        elseif nq == n2
          xid[q, n1, s] > 0 || return E3[]
          push!(ch, (q, s, n1))
        end
      end
      return ch
    end
    function followch(p, s, r2)
      ch = E3[]
      for t in s:min(S, s + 2)
        sroom(t) == s || continue
        nurseOf[p, t] > 0 || continue
        n = 0
        for q in patsS[t]
          if q != p && roomOf[q, s] == r2 && nurseOf[q, t] > 0
            n = nurseOf[q, t]; break
          end
        end
        (n > 0 && n != nurseOf[p, t] && xid[p, n, t] > 0) && push!(ch, (p, t, n))
      end
      return ch
    end
    function nswapday(p, q, s)
      ch = E3[]
      for t in s:min(S, s + 2)
        sroom(t) == s || continue
        np = nurseOf[p, t]; nq = nurseOf[q, t]
        (np > 0 && nq > 0 && np != nq) || continue
        (xid[p, nq, t] > 0 && xid[q, np, t] > 0) || continue
        push!(ch, (p, t, nq)); push!(ch, (q, t, np))
      end
      return ch
    end
    function roomswapch(s, r1, r2)
      ch = E3[]
      for p in earlyPat[s]
        r = roomOf[p, s]
        if r == r1
          yid[p, r2, s] > 0 || return E3[]
          push!(ch, (p, s, r2))
        elseif r == r2
          yid[p, r1, s] > 0 || return E3[]
          push!(ch, (p, s, r1))
        end
      end
      return ch
    end
    ecap = 1500.0
    function enumshift!(s, dl)
      pl = patsS[s]; nl = nursS[s]; sr = sroom(s)
      (isempty(pl) || length(nl) < 2) && return false
      blks = Vector{Vector{Int}}()
      for r in 1:maxR
        B = Int[p for p in pl if sr >= 1 && roomOf[p, sr] == r]
        isempty(B) || push!(blks, B)
      end
      for p in pl
        (sr >= 1 && roomOf[p, sr] > 0) || push!(blks, [p])
      end
      nb = length(blks)
      nb >= 2 || return false
      cands = Vector{Vector{Int}}()
      pr = 1.0
      for B in blks
        cc = Int[n for n in nl if all(p -> xid[p, n, s] > 0, B)]
        isempty(cc) && return false
        push!(cands, cc); pr *= length(cc)
      end
      bestd = -1e-9; bestch = E3[]
      if pr <= ecap
        idx = ones(Int, nb)
        cnt = 0
        while true
          cnt += 1
          (cnt % 32 == 0 && time() > dl) && break
          ch = E3[]
          for b in 1:nb
            n = cands[b][idx[b]]
            for p in blks[b]
              nurseOf[p, s] != n && push!(ch, (p, s, n))
            end
          end
          if !isempty(ch)
            a, d = try_move(E3[], ch, -Inf)
            if d < bestd
              bestd = d; bestch = ch
            end
          end
          k = 1
          while k <= nb
            idx[k] += 1
            idx[k] <= length(cands[k]) && break
            idx[k] = 1
            k += 1
          end
          k > nb && break
        end
      else
        for b1 in 1:nb, b2 in (b1 + 1):nb
          time() > dl && break
          for n1 in cands[b1], n2 in cands[b2]
            ch = E3[]
            for p in blks[b1]
              nurseOf[p, s] != n1 && push!(ch, (p, s, n1))
            end
            for p in blks[b2]
              nurseOf[p, s] != n2 && push!(ch, (p, s, n2))
            end
            isempty(ch) && continue
            a, d = try_move(E3[], ch, -Inf)
            if d < bestd
              bestd = d; bestch = ch
            end
          end
        end
      end
      isempty(bestch) && return false
      return try_move(E3[], bestch, -1e-9)[1]
    end
    function ls!(dl)
      improved = true
      while improved && time() < dl
        improved = false
        for s in 1:S
          time() > dl && return nothing
          sr = sroom(s); nl = nursS[s]; pl = patsS[s]
          isempty(pl) && continue
          for r in 1:maxR
            B = Int[p for p in pl if roomOf[p, sr] == r]
            isempty(B) && continue
            for n2 in nl
              all(p -> nurseOf[p, s] == n2, B) && continue
              all(p -> xid[p, n2, s] > 0, B) || continue
              ch = E3[(p, s, n2) for p in B if nurseOf[p, s] != n2]
              try_move(E3[], ch, -1e-9)[1] && (improved = true)
            end
          end
          for n1 in nl
            B = Int[p for p in pl if nurseOf[p, s] == n1]
            isempty(B) && continue
            for n2 in nl
              n2 == n1 && continue
              all(p -> xid[p, n2, s] > 0, B) || continue
              if try_move(E3[], E3[(p, s, n2) for p in B], -1e-9)[1]
                improved = true; break
              end
            end
          end
          for a in 1:length(nl), b in (a + 1):length(nl)
            ch = swapch(s, nl[a], nl[b])
            isempty(ch) && continue
            try_move(E3[], ch, -1e-9)[1] && (improved = true)
          end
          for p in pl, n2 in nl
            (n2 != nurseOf[p, s] && xid[p, n2, s] > 0) || continue
            try_move(E3[], E3[(p, s, n2)], -1e-9)[1] && (improved = true)
          end
          enumshift!(s, dl) && (improved = true)
        end
        for p in 1:maxP
          time() > dl && return nothing
          isempty(pS[p]) && continue
          nset = unique(Int[nurseOf[p, s] for s in pS[p]])
          for n1 in nset, n2 in 1:maxN
            n2 == n1 && continue
            ch = E3[(p, s, n2) for s in pS[p] if nurseOf[p, s] == n1 && xid[p, n2, s] > 0]
            length(ch) >= 2 || continue
            try_move(E3[], ch, -1e-9)[1] && (improved = true)
          end
        end
        for s in earlyS
          time() > dl && return nothing
          pl = earlyPat[s]
          for p in pl, r2 in 1:maxR
            (r2 != roomOf[p, s] && yid[p, r2, s] > 0) || continue
            if try_move(E3[(p, s, r2)], E3[], -1e-9)[1]
              improved = true
            else
              fc = followch(p, s, r2)
              isempty(fc) || (try_move(E3[(p, s, r2)], fc, -1e-9)[1] && (improved = true))
            end
          end
          for a in 1:length(pl), b in (a + 1):length(pl)
            p = pl[a]; q = pl[b]; rp = roomOf[p, s]; rq = roomOf[q, s]
            (rp != rq && yid[p, rq, s] > 0 && yid[q, rp, s] > 0) || continue
            rc = E3[(p, s, rq), (q, s, rp)]
            if try_move(rc, E3[], -1e-9)[1]
              improved = true
            else
              nc = nswapday(p, q, s)
              isempty(nc) || (try_move(rc, nc, -1e-9)[1] && (improved = true))
            end
          end
          for r1 in 1:maxR, r2 in (r1 + 1):maxR
            ch = roomswapch(s, r1, r2)
            isempty(ch) && continue
            try_move(ch, E3[], -1e-9)[1] && (improved = true)
          end
        end
        for p in 1:maxP
          time() > dl && return nothing
          dp = Int[s for s in earlyS if roomOf[p, s] > 0]
          length(dp) >= 2 || continue
          for k in 1:length(dp), r2 in 1:maxR
            for side in 1:2
              rg = side == 1 ? (k:length(dp)) : (1:k)
              ch = E3[(p, dp[t], r2) for t in rg if roomOf[p, dp[t]] != r2]
              length(ch) >= 2 || continue
              if try_move(ch, E3[], -1e-9)[1]
                improved = true
              else
                fc = E3[]
                for t in rg
                  append!(fc, followch(p, dp[t], r2))
                end
                isempty(fc) || (try_move(ch, fc, -1e-9)[1] && (improved = true))
              end
            end
          end
        end
      end
      return nothing
    end
    seed = Ref(UInt64(0x2545F4914F6CDD1D))
    function rnd(k)
      seed[] = seed[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
      return Int((seed[] >> 33) % UInt64(max(k, 1))) + 1
    end
    function rnd01()
      seed[] = seed[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
      return (Float64(seed[] >> 11) + 1.0) / 9007199254740993.0
    end
    function rand_move()
      rc = E3[]; nc = E3[]
      m = rnd(100)
      if m <= 50
        s = rnd(S); pl = patsS[s]; nl = nursS[s]
        (isempty(pl) || isempty(nl)) && return rc, nc
        p = pl[rnd(length(pl))]; n1 = nurseOf[p, s]
        n2 = nl[rnd(length(nl))]
        if m <= 25
          (n2 != n1 && xid[p, n2, s] > 0) && push!(nc, (p, s, n2))
        elseif m <= 38
          sr = sroom(s); rr = roomOf[p, sr]
          for q in pl
            if (rr > 0 ? roomOf[q, sr] == rr : q == p) && nurseOf[q, s] != n2
              xid[q, n2, s] > 0 || return E3[], E3[]
              push!(nc, (q, s, n2))
            end
          end
        elseif m <= 44
          n2 != n1 && (nc = swapch(s, n1, n2))
        else
          if n2 != n1
            for q in pl
              if nurseOf[q, s] == n1
                xid[q, n2, s] > 0 || return E3[], E3[]
                push!(nc, (q, s, n2))
              end
            end
          end
        end
      elseif m <= 60
        p = rnd(maxP); sl = pS[p]
        isempty(sl) && return rc, nc
        s0 = sl[rnd(length(sl))]; n1 = nurseOf[p, s0]
        n2 = 0
        if rnd(2) == 1
          cnd = Int[]
          for s in sl
            nurseOf[p, s] != n1 && push!(cnd, nurseOf[p, s])
          end
          for n in 1:maxN
            (fixedEv[p, n] && n != n1) && push!(cnd, n)
          end
          isempty(cnd) || (n2 = cnd[rnd(length(cnd))])
        end
        if n2 == 0
          nl = nursS[s0]
          isempty(nl) && return rc, nc
          n2 = nl[rnd(length(nl))]
        end
        n2 == n1 && return rc, nc
        for s in sl
          (nurseOf[p, s] == n1 && xid[p, n2, s] > 0) && push!(nc, (p, s, n2))
        end
      elseif m <= 92
        isempty(earlyS) && return rc, nc
        s = earlyS[rnd(length(earlyS))]; pl = earlyPat[s]
        isempty(pl) && return rc, nc
        p = pl[rnd(length(pl))]
        if m <= 76
          r2 = rnd(maxR)
          (r2 != roomOf[p, s] && yid[p, r2, s] > 0) || return rc, nc
          rnd(2) == 1 && (nc = followch(p, s, r2))
          push!(rc, (p, s, r2))
        elseif m <= 87
          q = pl[rnd(length(pl))]
          rp = roomOf[p, s]; rq = roomOf[q, s]
          (rp != rq && yid[p, rq, s] > 0 && yid[q, rp, s] > 0) || return rc, nc
          push!(rc, (p, s, rq)); push!(rc, (q, s, rp))
          rnd(2) == 1 && (nc = nswapday(p, q, s))
        else
          r1 = rnd(maxR); r2 = rnd(maxR)
          r1 != r2 && (rc = roomswapch(s, r1, r2))
        end
      else
        p = rnd(maxP)
        dp = Int[s for s in earlyS if roomOf[p, s] > 0]
        length(dp) >= 2 || return rc, nc
        k = rnd(length(dp)); r2 = rnd(maxR)
        rg = rnd(2) == 1 ? (k:length(dp)) : (1:k)
        for t in rg
          s = dp[t]
          roomOf[p, s] == r2 && continue
          yid[p, r2, s] > 0 || return E3[], E3[]
          push!(rc, (p, s, r2))
        end
        if !isempty(rc) && rnd(2) == 1
          for t in rg
            append!(nc, followch(p, dp[t], r2))
          end
        end
      end
      return rc, nc
    end
    ls!(deadline)
    bestR = copy(roomOf); bestN = copy(nurseOf); bestv = cur[]
    dsum = 0.0; dn = 0
    for _ in 1:400
      time() > deadline && break
      rc, nc = rand_move()
      (isempty(rc) && isempty(nc)) && continue
      a, d = try_move(rc, nc, -Inf)
      (isfinite(d) && d > 1e-9) && (dsum += d; dn += 1)
    end
    Tst = dn > 0 ? 0.3 * dsum / dn : 1.0
    Tend = Tst * 0.003
    saEnd = deadline - 0.04 * max(budget, 1.0)
    tS = time()
    L = max(0.0, saEnd - tS)
    ncy = 4; nmv = 0; nacc = 0; nlsimp = 0
    for c in 1:ncy
      ce = tS + c * L / ncy
      time() >= ce && continue
      copyto!(roomOf, bestR); copyto!(nurseOf, bestN)
      cur[] = fullinit!(); bestv = cur[]
      cs = time()
      saE = cs + 0.85 * (ce - cs)
      T = Tst; it = 0
      while true
        it += 1
        if it % 64 == 1
          now = time()
          now >= saE && break
          fr = (now - cs) / max(saE - cs, 1e-9)
          T = Tst * (Tend / Tst)^fr
        end
        rc, nc = rand_move()
        (isempty(rc) && isempty(nc)) && continue
        thr = -T * log(rnd01())
        nmv += 1
        a, d = try_move(rc, nc, thr)
        if a
          nacc += 1
          if cur[] < bestv - 1e-9
            bestv = cur[]; copyto!(bestR, roomOf); copyto!(bestN, nurseOf)
          end
        end
      end
      copyto!(roomOf, bestR); copyto!(nurseOf, bestN)
      cur[] = fullinit!()
      ls!(min(ce, deadline))
      if cur[] < bestv - 1e-9
        nlsimp += 1
        bestv = cur[]; copyto!(bestR, roomOf); copyto!(bestN, nurseOf)
      end
    end
    copyto!(roomOf, bestR); copyto!(nurseOf, bestN)
    cur[] = fullinit!()
    ls!(deadline)
    val = derive(roomOf, nurseOf)
    obj = sum(cvec .* val)
    if obj < fsobj - 1e-9 && isfeas(val)
      return mkout(val, Dict{String,Any}("obj_in" => fsobj, "obj_out" => obj, "moves" => nmv, "accepted" => nacc, "ls_improved_cycles" => nlsimp, "T0" => Tst))
    end
    return retfs("no_improvement")
  catch
    return retfs("exception")
  end
end