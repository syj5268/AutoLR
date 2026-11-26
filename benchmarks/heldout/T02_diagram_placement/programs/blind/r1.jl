function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  tstart = time()
  budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  model = lr.original.model
  vnames = String[string(s) for s in lr.original.variable_names]
  nV = length(vnames)
  vidx = Dict{String,Int}()
  for q in 1:nV
    vidx[vnames[q]] = q
  end
  vref = Dict{String,VariableRef}()
  for vr in all_variables(model)
    vref[name(vr)] = vr
  end
  vkind = fill("", nV)
  vi1 = zeros(Int, nV)
  vi2 = zeros(Int, nV)
  Nv = 0
  Pv = 0
  Ev = 0
  for q in 1:nV
    ps = split(vnames[q], '_')
    vkind[q] = String(ps[1])
    if length(ps) >= 2
      vi1[q] = something(tryparse(Int, ps[2]), 0)
    end
    if length(ps) >= 3
      vi2[q] = something(tryparse(Int, ps[3]), 0)
    end
    if vkind[q] == "row"
      Nv = max(Nv, vi1[q])
    elseif vkind[q] == "z"
      Pv = max(Pv, vi1[q])
    elseif vkind[q] == "drow" || vkind[q] == "dcol"
      Ev = max(Ev, vi1[q])
    end
  end
  N = Nv
  P = Pv
  E = Ev
  posq = zeros(Int, 2, N)
  devq = zeros(Int, 2, N)
  zq = zeros(Int, P, 4)
  dq = zeros(Int, 2, E)
  for q in 1:nV
    kd = vkind[q]
    b1 = vi1[q]
    b2 = vi2[q]
    if kd == "row" && 1 <= b1 <= N
      posq[1, b1] = q
    elseif kd == "col" && 1 <= b1 <= N
      posq[2, b1] = q
    elseif kd == "crow" && 1 <= b1 <= N
      devq[1, b1] = q
    elseif kd == "ccol" && 1 <= b1 <= N
      devq[2, b1] = q
    elseif kd == "z" && 1 <= b1 <= P && 1 <= b2 <= 4
      zq[b1, b2] = q
    elseif kd == "drow" && 1 <= b1 <= E
      dq[1, b1] = q
    elseif kd == "dcol" && 1 <= b1 <= E
      dq[2, b1] = q
    end
  end
  vlo = fill(-Inf, nV)
  vhi = fill(Inf, nV)
  for q in 1:nV
    vr = get(vref, vnames[q], nothing)
    vr === nothing && continue
    if is_binary(vr)
      vlo[q] = 0.0
      vhi[q] = 1.0
    end
    if has_lower_bound(vr)
      vlo[q] = max(vlo[q], Float64(lower_bound(vr)))
    end
    if has_upper_bound(vr)
      vhi[q] = min(vhi[q], Float64(upper_bound(vr)))
    end
  end
  lbA = zeros(Int, 2, N)
  ubA = zeros(Int, 2, N)
  for ax in 1:2, i in 1:N
    q = posq[ax, i]
    lbA[ax, i] = (q > 0 && isfinite(vlo[q])) ? ceil(Int, vlo[q] - 1e-9) : -100000
    ubA[ax, i] = (q > 0 && isfinite(vhi[q])) ? floor(Int, vhi[q] + 1e-9) : 100000
  end
  objf = objective_function(model)
  ocoef = zeros(nV)
  for (vr, cf) in objf.terms
    q = get(vidx, name(vr), 0)
    if q > 0
      ocoef[q] += Float64(cf)
    end
  end
  oconst = Float64(objf.constant)
  chk = Tuple{Vector{Int},Vector{Float64},Float64,Float64}[]
  optax = zeros(Int, P, 4)
  optb = zeros(Int, P, 4)
  opta = zeros(Int, P, 4)
  optg = zeros(P, 4)
  erows = [[NTuple{6,Float64}[] for e in 1:E] for ax in 1:2]
  ezrows = [[NTuple{4,Float64}[] for e in 1:E] for ax in 1:2]
  dub = fill(Inf, 2, E)
  c9rows = [NTuple{3,Float64}[] for e in 1:E]
  arows = [[NTuple{3,Float64}[] for i in 1:N] for ax in 1:2]
  c3ref = Ref(-Inf)
  eu = zeros(Int, E)
  ev = zeros(Int, E)
  for (FF, SS) in list_of_constraint_types(model)
    FF <: GenericAffExpr || continue
    for cref in all_constraints(model, FF, SS)
      co = constraint_object(cref)
      st = co.set
      lo = -Inf
      hi = Inf
      if hasproperty(st, :lower)
        lo = Float64(st.lower)
      end
      if hasproperty(st, :upper)
        hi = Float64(st.upper)
      end
      if hasproperty(st, :value)
        lo = Float64(st.value)
        hi = lo
      end
      fn = co.func
      idxs = Int[]
      cfs = Float64[]
      for (vr, cf) in fn.terms
        q = get(vidx, name(vr), 0)
        if q > 0
          push!(idxs, q)
          push!(cfs, Float64(cf))
        end
      end
      lo -= fn.constant
      hi -= fn.constant
      push!(chk, (idxs, cfs, lo, hi))
      ps = split(name(cref), '_')
      tag = String(ps[1])
      sg = isfinite(lo) ? 1.0 : -1.0
      rhs = isfinite(lo) ? lo : -hi
      id2 = length(ps) >= 2 ? something(tryparse(Int, ps[2]), 0) : 0
      id3 = length(ps) >= 3 ? something(tryparse(Int, ps[3]), 0) : 0
      if (tag == "c5" || tag == "c6") && 1 <= id2 <= P && (id3 == 1 || id3 == 2)
        k = tag == "c5" ? id3 : id3 + 2
        cz = 0.0
        bb = 0
        aa = 0
        axx = tag == "c5" ? 1 : 2
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "z"
            cz += c
          elseif vkind[q] == "row" || vkind[q] == "col"
            axx = vkind[q] == "row" ? 1 : 2
            if c > 0
              aa = vi1[q]
            else
              bb = vi1[q]
            end
          end
        end
        optax[id2, k] = axx
        optb[id2, k] = bb
        opta[id2, k] = aa
        optg[id2, k] = rhs - cz
      elseif (tag == "c10" || tag == "c11") && 1 <= id2 <= E
        ax = tag == "c10" ? 1 : 2
        cd = 0.0
        e1 = 0
        a1 = 0.0
        e2 = 0
        a2 = 0.0
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "drow" || vkind[q] == "dcol"
            cd += c
          elseif vkind[q] == "row" || vkind[q] == "col"
            if e1 == 0
              e1 = vi1[q]
              a1 = c
            else
              e2 = vi1[q]
              a2 = c
            end
          end
        end
        if cd > 1e-12
          push!(erows[ax][id2], (rhs, cd, Float64(e1), a1, Float64(e2), a2))
          if e1 > 0 && e2 > 0 && eu[id2] == 0
            eu[id2] = e1
            ev[id2] = e2
          end
        end
      elseif (tag == "c12" || tag == "c13") && 1 <= id2 <= E
        ax = tag == "c12" ? 1 : 2
        cd = 0.0
        cz = 0.0
        zp = 0
        zk = 0
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "drow" || vkind[q] == "dcol"
            cd += c
          elseif vkind[q] == "z"
            cz += c
            zp = vi1[q]
            zk = vi2[q]
          end
        end
        if cd > 1e-12
          push!(ezrows[ax][id2], (Float64(zp), Float64(zk), (rhs - cz) / cd, rhs / cd))
        end
      elseif (tag == "c14" || tag == "c15") && 1 <= id2 <= E
        ax = tag == "c14" ? 1 : 2
        cd = 0.0
        for t in eachindex(idxs)
          q = idxs[t]
          if vkind[q] == "drow" || vkind[q] == "dcol"
            cd += cfs[t]
          end
        end
        if cd > 1e-12 && isfinite(hi)
          dub[ax, id2] = min(dub[ax, id2], hi / cd)
        elseif cd < -1e-12 && isfinite(lo)
          dub[ax, id2] = min(dub[ax, id2], lo / cd)
        end
      elseif tag == "c9" && 1 <= id2 <= E
        cr = 0.0
        cc = 0.0
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "drow"
            cr += c
          elseif vkind[q] == "dcol"
            cc += c
          end
        end
        push!(c9rows[id2], (rhs, cr, cc))
      elseif (tag == "c1" || tag == "c2") && 1 <= id2 <= N
        ax = tag == "c1" ? 1 : 2
        cc = 0.0
        a = 0.0
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "crow" || vkind[q] == "ccol"
            cc += c
          elseif vkind[q] == "row" || vkind[q] == "col"
            a += c
          end
        end
        if cc > 1e-12
          push!(arows[ax][id2], (rhs, cc, a))
        end
      elseif tag == "c3"
        c3ref[] = max(c3ref[], rhs)
      end
    end
  end
  c3lb = c3ref[]
  gint = zeros(Int, P, 4)
  for p in 1:P, k in 1:4
    gint[p, k] = ceil(Int, optg[p, k] - 1e-7)
  end
  wd = zeros(2, E)
  for ax in 1:2, e in 1:E
    if dq[ax, e] > 0
      wd[ax, e] = ocoef[dq[ax, e]]
    end
  end
  wa = zeros(2, N)
  wref = Ref(Inf)
  sref = Ref(0)
  for ax in 1:2, i in 1:N
    if devq[ax, i] > 0
      wa[ax, i] = ocoef[devq[ax, i]]
      if wa[ax, i] < wref[]
        wref[] = wa[ax, i]
        sref[] = devq[ax, i]
      end
    end
  end
  wmin = isfinite(wref[]) ? wref[] : 0.0
  slackq = sref[]
  anchor = zeros(2, N)
  for ax in 1:2, i in 1:N
    sacc = 0.0
    cnt = 0
    for (r, cc, a) in arows[ax][i]
      if abs(a) > 1e-12
        sacc += r / a
        cnt += 1
      end
    end
    anchor[ax, i] = cnt > 0 ? sacc / cnt : 0.5 * (lbA[ax, i] + ubA[ax, i])
  end
  pent = zeros(Int, P, 2)
  for p in 1:P, k in 1:4
    if pent[p, 1] == 0 && optax[p, k] > 0 && optb[p, k] > 0 && opta[p, k] > 0
      pent[p, 1] = min(optb[p, k], opta[p, k])
      pent[p, 2] = max(optb[p, k], opta[p, k])
    end
  end
  pairOf = Dict{Tuple{Int,Int},Int}()
  pairsOf = [Int[] for i in 1:N]
  for p in 1:P
    if pent[p, 1] > 0
      pairOf[(pent[p, 1], pent[p, 2])] = p
      push!(pairsOf[pent[p, 1]], p)
      push!(pairsOf[pent[p, 2]], p)
    end
  end
  inc = [Int[] for i in 1:N]
  epl = Int[]
  for e in 1:E
    if eu[e] > 0 && ev[e] > 0
      push!(inc[eu[e]], e)
      if ev[e] != eu[e]
        push!(inc[ev[e]], e)
      end
      pe = get(pairOf, (min(eu[e], ev[e]), max(eu[e], ev[e])), 0)
      if pe > 0 && !(pe in epl)
        push!(epl, pe)
      end
    end
  end
  function devval(ax::Int, i::Int, x::Int)
    local vv = 0.0
    for (r, cc, a) in arows[ax][i]
      vv = max(vv, (r - a * x) / cc)
    end
    return vv
  end
  function dlb(e::Int, ax::Int, pos::Matrix{Int}, kz::Vector{Int})
    local vv = 0.0
    for (r, cd, f1, a1, f2, a2) in erows[ax][e]
      local ss = r
      if f1 > 0.5
        ss -= a1 * pos[ax, Int(f1)]
      end
      if f2 > 0.5
        ss -= a2 * pos[ax, Int(f2)]
      end
      vv = max(vv, ss / cd)
    end
    for (zp, zk, l1, l0) in ezrows[ax][e]
      local zpi = Int(zp)
      vv = max(vv, (zpi > 0 && kz[zpi] == Int(zk)) ? l1 : l0)
    end
    return vv
  end
  function ecost(e::Int, pos::Matrix{Int}, kz::Vector{Int})
    local dr = dlb(e, 1, pos, kz)
    local dc = dlb(e, 2, pos, kz)
    for (r, cr, cc) in c9rows[e]
      local s = r - cr * dr - cc * dc
      if s > 1e-12
        local rfirst = cr > 1e-12 && (cc <= 1e-12 || wd[1, e] / cr <= wd[2, e] / cc)
        if rfirst
          local ad1 = min(s / cr, max(0.0, dub[1, e] - dr))
          dr += ad1
          s -= cr * ad1
          if s > 1e-12
            if cc > 1e-12
              dc += s / cc
            else
              dr += s / cr
            end
          end
        elseif cc > 1e-12
          local ad2 = min(s / cc, max(0.0, dub[2, e] - dc))
          dc += ad2
          s -= cc * ad2
          if s > 1e-12
            if cr > 1e-12
              dr += s / cr
            else
              dc += s / cc
            end
          end
        end
      end
    end
    if dr > dub[1, e] + 1e-9 || dc > dub[2, e] + 1e-9
      return (Inf, dr, dc)
    end
    return (wd[1, e] * dr + wd[2, e] * dc, dr, dc)
  end
  function anchorcost(pos::Matrix{Int})
    local tot = 0.0
    local sdv = 0.0
    for ax in 1:2, i in 1:N
      local d = devval(ax, i, pos[ax, i])
      tot += wa[ax, i] * d
      sdv += d
    end
    return tot + wmin * max(0.0, c3lb - sdv)
  end
  function localcost(i::Int, ax::Int, x::Int, pos::Matrix{Int}, kz::Vector{Int}, sdo::Float64)
    local old = pos[ax, i]
    pos[ax, i] = x
    local cst = 0.0
    for e in inc[i]
      cst += ecost(e, pos, kz)[1]
    end
    local d = devval(ax, i, x)
    cst += wa[ax, i] * d + wmin * max(0.0, c3lb - (sdo + d))
    pos[ax, i] = old
    return cst
  end
  function build_graph(kz::Vector{Int}, ax::Int)
    local succ = [Int[] for _ in 1:N]
    local sgp = [Int[] for _ in 1:N]
    local spp = [Int[] for _ in 1:N]
    local pred = [Int[] for _ in 1:N]
    local pgp = [Int[] for _ in 1:N]
    local indeg = zeros(Int, N)
    for p in 1:P
      local k = kz[p]
      (k < 1 || k > 4) && continue
      optax[p, k] == ax || continue
      local b = optb[p, k]
      local a = opta[p, k]
      (b < 1 || a < 1) && continue
      local g = gint[p, k]
      push!(succ[b], a)
      push!(sgp[b], g)
      push!(spp[b], p)
      push!(pred[a], b)
      push!(pgp[a], g)
      indeg[a] += 1
    end
    local order = Int[]
    for i in 1:N
      if indeg[i] == 0
        push!(order, i)
      end
    end
    local head = 1
    while head <= length(order)
      local i = order[head]
      head += 1
      for s in succ[i]
        indeg[s] -= 1
        if indeg[s] == 0
          push!(order, s)
        end
      end
    end
    return (succ, sgp, spp, pred, pgp, order)
  end
  function est_par(G, ax::Int)
    local succ = G[1]
    local sgp = G[2]
    local spp = G[3]
    local order = G[6]
    local est = [lbA[ax, i] for i in 1:N]
    local par = zeros(Int, N)
    for i in order
      for t in eachindex(succ[i])
        local s = succ[i][t]
        local v = est[i] + sgp[i][t]
        if v > est[s]
          est[s] = v
          par[s] = spp[i][t]
        end
      end
    end
    local lst = [ubA[ax, i] for i in 1:N]
    for i in reverse(order)
      for t in eachindex(succ[i])
        lst[i] = min(lst[i], lst[succ[i][t]] - sgp[i][t])
      end
    end
    return (est, par, lst)
  end
  function decode(kz::Vector{Int}, target::Matrix{Int}, maxsw::Int)
    local pos = zeros(Int, 2, N)
    local G1 = build_graph(kz, 1)
    local G2 = build_graph(kz, 2)
    if length(G1[6]) < N || length(G2[6]) < N
      return (false, Inf, pos)
    end
    for ax in 1:2
      local G = ax == 1 ? G1 : G2
      local r3 = est_par(G, ax)
      local lst = r3[3]
      for i in 1:N
        if r3[1][i] > lst[i]
          return (false, Inf, pos)
        end
      end
      local pred = G[4]
      local pgp = G[5]
      for i in G[6]
        local lo = lbA[ax, i]
        for t in eachindex(pred[i])
          lo = max(lo, pos[ax, pred[i][t]] + pgp[i][t])
        end
        pos[ax, i] = clamp(target[ax, i], lo, lst[i])
      end
    end
    local sd = 0.0
    for ax in 1:2, i in 1:N
      sd += devval(ax, i, pos[ax, i])
    end
    for sw in 1:maxsw
      local improved = false
      for ax in 1:2
        local G = ax == 1 ? G1 : G2
        local succ = G[1]
        local sgp = G[2]
        local pred = G[4]
        local pgp = G[5]
        for i in 1:N
          local lo = lbA[ax, i]
          local hi = ubA[ax, i]
          for t in eachindex(pred[i])
            lo = max(lo, pos[ax, pred[i][t]] + pgp[i][t])
          end
          for t in eachindex(succ[i])
            hi = min(hi, pos[ax, succ[i][t]] - sgp[i][t])
          end
          local x0 = pos[ax, i]
          local sdo = sd - devval(ax, i, x0)
          local bx = x0
          local bf = localcost(i, ax, x0, pos, kz, sdo)
          for dir in (-1, 1)
            local x = bx
            while true
              local xn = x + dir
              (xn < lo || xn > hi) && break
              local fv = localcost(i, ax, xn, pos, kz, sdo)
              if fv < bf - 1e-9
                bf = fv
                bx = xn
                x = xn
              else
                break
              end
            end
          end
          if bx != x0
            pos[ax, i] = bx
            sd = sdo + devval(ax, i, bx)
            improved = true
          end
        end
      end
      improved || break
    end
    local tot = 0.0
    for e in 1:E
      tot += ecost(e, pos, kz)[1]
    end
    tot += anchorcost(pos)
    return (isfinite(tot), tot, pos)
  end
  function build_sol(kz::Vector{Int}, pos::Matrix{Int})
    local vals = zeros(nV)
    for q in 1:nV
      vals[q] = isfinite(vlo[q]) ? vlo[q] : 0.0
    end
    local sdv = 0.0
    for ax in 1:2, i in 1:N
      if posq[ax, i] > 0
        vals[posq[ax, i]] = Float64(pos[ax, i])
      end
      local d = devval(ax, i, pos[ax, i])
      sdv += d
      if devq[ax, i] > 0
        vals[devq[ax, i]] = d
      end
    end
    if sdv < c3lb && slackq > 0
      vals[slackq] += c3lb - sdv
    end
    for p in 1:P, k in 1:4
      if zq[p, k] > 0
        vals[zq[p, k]] = kz[p] == k ? 1.0 : 0.0
      end
    end
    for e in 1:E
      local rr = ecost(e, pos, kz)
      if dq[1, e] > 0
        vals[dq[1, e]] = rr[2]
      end
      if dq[2, e] > 0
        vals[dq[2, e]] = rr[3]
      end
    end
    return vals
  end
  function maxviol(vals::Vector{Float64})
    local mv = 0.0
    for (idxs, cfs, lo, hi) in chk
      local s = 0.0
      for t in eachindex(idxs)
        s += cfs[t] * vals[idxs[t]]
      end
      mv = max(mv, lo - s, s - hi)
    end
    for q in 1:nV
      mv = max(mv, vlo[q] - vals[q], vals[q] - vhi[q])
    end
    return mv
  end
  function objval(vals::Vector{Float64})
    local s = oconst
    for q in 1:nV
      s += ocoef[q] * vals[q]
    end
    return s
  end
  tgt = zeros(Int, 2, N)
  for ax in 1:2, i in 1:N
    tgt[ax, i] = clamp(round(Int, anchor[ax, i]), lbA[ax, i], ubA[ax, i])
  end
  rankA = zeros(Int, 2, N)
  for ax in 1:2
    ordv = sort(collect(1:N), by = i -> (anchor[ax, i], i))
    for t in 1:N
      rankA[ax, ordv[t]] = t
    end
  end
  function kfor(p::Int, ax::Int, fst::Int)
    for k in 1:4
      if optax[p, k] == ax && optb[p, k] == fst
        return k
      end
    end
    for k in 1:4
      if optax[p, k] == ax
        return k
      end
    end
    return 1
  end
  function orient(p::Int, ax::Int)
    local i = pent[p, 1]
    local j = pent[p, 2]
    if i == 0
      return 1
    end
    return kfor(p, ax, rankA[ax, i] < rankA[ax, j] ? i : j)
  end
  function quickfeas(kz::Vector{Int})
    for ax in 1:2
      local G = build_graph(kz, ax)
      if length(G[6]) < N
        return false
      end
      local r3 = est_par(G, ax)
      for i in 1:N
        if r3[1][i] > r3[3][i]
          return false
        end
      end
    end
    return true
  end
  cands = Vector{Vector{Int}}()
  kz1 = zeros(Int, P)
  for p in 1:P
    if pent[p, 1] == 0
      kz1[p] = 1
    else
      i = pent[p, 1]
      j = pent[p, 2]
      drr = abs(anchor[1, i] - anchor[1, j])
      dcc = abs(anchor[2, i] - anchor[2, j])
      kz1[p] = orient(p, drr >= dcc ? 1 : 2)
    end
  end
  flips = zeros(Int, P)
  for it in 1:(6 * P + 20)
    changed = false
    stuck = false
    for ax in 1:2
      G = build_graph(kz1, ax)
      if length(G[6]) < N
        stuck = true
        break
      end
      r3 = est_par(G, ax)
      est = r3[1]
      par = r3[2]
      worst = 0
      wv = 0
      for i in 1:N
        if est[i] - ubA[ax, i] > wv
          wv = est[i] - ubA[ax, i]
          worst = i
        end
      end
      worst == 0 && continue
      path = Int[]
      v = worst
      guard = 0
      while par[v] != 0 && guard <= N
        pp = par[v]
        push!(path, pp)
        v = pent[pp, 1] == v ? pent[pp, 2] : pent[pp, 1]
        guard += 1
      end
      if isempty(path)
        stuck = true
        break
      end
      bp = path[1]
      for pp in path
        if flips[pp] < flips[bp]
          bp = pp
        end
      end
      flips[bp] += 1
      kz1[bp] = orient(bp, 3 - ax)
      changed = true
      break
    end
    (changed && !stuck) || break
    time() - tstart > 0.2 * budget && break
  end
  if quickfeas(kz1)
    push!(cands, copy(kz1))
  end
  for bax in 1:2
    oax = 3 - bax
    ordv = sort(collect(1:N), by = i -> rankA[bax, i])
    for m in 1:max(N, 1)
      band = zeros(Int, N)
      slot = zeros(Int, N)
      for t in 1:N
        band[ordv[t]] = div(t - 1, m)
      end
      nb = div(max(N - 1, 0), m)
      for b in 0:nb
        mem = [i for i in ordv if band[i] == b]
        sort!(mem, by = i -> rankA[oax, i])
        for t in eachindex(mem)
          slot[mem[t]] = t
        end
      end
      kzg = zeros(Int, P)
      for p in 1:P
        i = pent[p, 1]
        j = pent[p, 2]
        if i == 0
          kzg[p] = 1
        elseif band[i] != band[j]
          kzg[p] = kfor(p, bax, band[i] < band[j] ? i : j)
        else
          kzg[p] = kfor(p, oax, slot[i] < slot[j] ? i : j)
        end
      end
      if quickfeas(kzg)
        push!(cands, kzg)
      end
      time() - tstart > 0.3 * budget && break
    end
  end
  bestc = Inf
  bestv = Float64[]
  for kc in cands
    rr = decode(kc, tgt, 40)
    if rr[1] && rr[2] < bestc
      vals = build_sol(kc, rr[3])
      if maxviol(vals) <= 1e-6
        bestc = rr[2]
        bestv = vals
      end
    end
    time() - tstart > 0.5 * budget && !isempty(bestv) && break
  end
  if isempty(bestv)
    bestv = build_sol(kz1, tgt)
  end
  vars = Dict{String,Float64}()
  for q in 1:nV
    vars[vnames[q]] = bestv[q]
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("n_candidates" => length(cands), "objective" => objval(bestv)))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  tstart = time()
  budget = Float64(get(primal_cfg, "max_runtime_sec", 10.0))
  deadline = tstart + max(0.05, min(0.9 * budget, budget - 0.75))
  fs = feasible_solution
  fsout = Dict{String,Float64}()
  for (kk, vv) in fs
    fsout[string(kk)] = Float64(vv)
  end
  model = lr.original.model
  vnames = String[string(s) for s in lr.original.variable_names]
  nV = length(vnames)
  vidx = Dict{String,Int}()
  for q in 1:nV
    vidx[vnames[q]] = q
  end
  vref = Dict{String,VariableRef}()
  for vr in all_variables(model)
    vref[name(vr)] = vr
  end
  vkind = fill("", nV)
  vi1 = zeros(Int, nV)
  vi2 = zeros(Int, nV)
  Nv = 0
  Pv = 0
  Ev = 0
  for q in 1:nV
    ps = split(vnames[q], '_')
    vkind[q] = String(ps[1])
    if length(ps) >= 2
      vi1[q] = something(tryparse(Int, ps[2]), 0)
    end
    if length(ps) >= 3
      vi2[q] = something(tryparse(Int, ps[3]), 0)
    end
    if vkind[q] == "row"
      Nv = max(Nv, vi1[q])
    elseif vkind[q] == "z"
      Pv = max(Pv, vi1[q])
    elseif vkind[q] == "drow" || vkind[q] == "dcol"
      Ev = max(Ev, vi1[q])
    end
  end
  N = Nv
  P = Pv
  E = Ev
  posq = zeros(Int, 2, N)
  devq = zeros(Int, 2, N)
  zq = zeros(Int, P, 4)
  dq = zeros(Int, 2, E)
  for q in 1:nV
    kd = vkind[q]
    b1 = vi1[q]
    b2 = vi2[q]
    if kd == "row" && 1 <= b1 <= N
      posq[1, b1] = q
    elseif kd == "col" && 1 <= b1 <= N
      posq[2, b1] = q
    elseif kd == "crow" && 1 <= b1 <= N
      devq[1, b1] = q
    elseif kd == "ccol" && 1 <= b1 <= N
      devq[2, b1] = q
    elseif kd == "z" && 1 <= b1 <= P && 1 <= b2 <= 4
      zq[b1, b2] = q
    elseif kd == "drow" && 1 <= b1 <= E
      dq[1, b1] = q
    elseif kd == "dcol" && 1 <= b1 <= E
      dq[2, b1] = q
    end
  end
  vlo = fill(-Inf, nV)
  vhi = fill(Inf, nV)
  for q in 1:nV
    vr = get(vref, vnames[q], nothing)
    vr === nothing && continue
    if is_binary(vr)
      vlo[q] = 0.0
      vhi[q] = 1.0
    end
    if has_lower_bound(vr)
      vlo[q] = max(vlo[q], Float64(lower_bound(vr)))
    end
    if has_upper_bound(vr)
      vhi[q] = min(vhi[q], Float64(upper_bound(vr)))
    end
  end
  lbA = zeros(Int, 2, N)
  ubA = zeros(Int, 2, N)
  for ax in 1:2, i in 1:N
    q = posq[ax, i]
    lbA[ax, i] = (q > 0 && isfinite(vlo[q])) ? ceil(Int, vlo[q] - 1e-9) : -100000
    ubA[ax, i] = (q > 0 && isfinite(vhi[q])) ? floor(Int, vhi[q] + 1e-9) : 100000
  end
  objf = objective_function(model)
  ocoef = zeros(nV)
  for (vr, cf) in objf.terms
    q = get(vidx, name(vr), 0)
    if q > 0
      ocoef[q] += Float64(cf)
    end
  end
  oconst = Float64(objf.constant)
  chk = Tuple{Vector{Int},Vector{Float64},Float64,Float64}[]
  optax = zeros(Int, P, 4)
  optb = zeros(Int, P, 4)
  opta = zeros(Int, P, 4)
  optg = zeros(P, 4)
  erows = [[NTuple{6,Float64}[] for e in 1:E] for ax in 1:2]
  ezrows = [[NTuple{4,Float64}[] for e in 1:E] for ax in 1:2]
  dub = fill(Inf, 2, E)
  c9rows = [NTuple{3,Float64}[] for e in 1:E]
  arows = [[NTuple{3,Float64}[] for i in 1:N] for ax in 1:2]
  c3ref = Ref(-Inf)
  eu = zeros(Int, E)
  ev = zeros(Int, E)
  for (FF, SS) in list_of_constraint_types(model)
    FF <: GenericAffExpr || continue
    for cref in all_constraints(model, FF, SS)
      co = constraint_object(cref)
      st = co.set
      lo = -Inf
      hi = Inf
      if hasproperty(st, :lower)
        lo = Float64(st.lower)
      end
      if hasproperty(st, :upper)
        hi = Float64(st.upper)
      end
      if hasproperty(st, :value)
        lo = Float64(st.value)
        hi = lo
      end
      fn = co.func
      idxs = Int[]
      cfs = Float64[]
      for (vr, cf) in fn.terms
        q = get(vidx, name(vr), 0)
        if q > 0
          push!(idxs, q)
          push!(cfs, Float64(cf))
        end
      end
      lo -= fn.constant
      hi -= fn.constant
      push!(chk, (idxs, cfs, lo, hi))
      ps = split(name(cref), '_')
      tag = String(ps[1])
      sg = isfinite(lo) ? 1.0 : -1.0
      rhs = isfinite(lo) ? lo : -hi
      id2 = length(ps) >= 2 ? something(tryparse(Int, ps[2]), 0) : 0
      id3 = length(ps) >= 3 ? something(tryparse(Int, ps[3]), 0) : 0
      if (tag == "c5" || tag == "c6") && 1 <= id2 <= P && (id3 == 1 || id3 == 2)
        k = tag == "c5" ? id3 : id3 + 2
        cz = 0.0
        bb = 0
        aa = 0
        axx = tag == "c5" ? 1 : 2
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "z"
            cz += c
          elseif vkind[q] == "row" || vkind[q] == "col"
            axx = vkind[q] == "row" ? 1 : 2
            if c > 0
              aa = vi1[q]
            else
              bb = vi1[q]
            end
          end
        end
        optax[id2, k] = axx
        optb[id2, k] = bb
        opta[id2, k] = aa
        optg[id2, k] = rhs - cz
      elseif (tag == "c10" || tag == "c11") && 1 <= id2 <= E
        ax = tag == "c10" ? 1 : 2
        cd = 0.0
        e1 = 0
        a1 = 0.0
        e2 = 0
        a2 = 0.0
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "drow" || vkind[q] == "dcol"
            cd += c
          elseif vkind[q] == "row" || vkind[q] == "col"
            if e1 == 0
              e1 = vi1[q]
              a1 = c
            else
              e2 = vi1[q]
              a2 = c
            end
          end
        end
        if cd > 1e-12
          push!(erows[ax][id2], (rhs, cd, Float64(e1), a1, Float64(e2), a2))
          if e1 > 0 && e2 > 0 && eu[id2] == 0
            eu[id2] = e1
            ev[id2] = e2
          end
        end
      elseif (tag == "c12" || tag == "c13") && 1 <= id2 <= E
        ax = tag == "c12" ? 1 : 2
        cd = 0.0
        cz = 0.0
        zp = 0
        zk = 0
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "drow" || vkind[q] == "dcol"
            cd += c
          elseif vkind[q] == "z"
            cz += c
            zp = vi1[q]
            zk = vi2[q]
          end
        end
        if cd > 1e-12
          push!(ezrows[ax][id2], (Float64(zp), Float64(zk), (rhs - cz) / cd, rhs / cd))
        end
      elseif (tag == "c14" || tag == "c15") && 1 <= id2 <= E
        ax = tag == "c14" ? 1 : 2
        cd = 0.0
        for t in eachindex(idxs)
          q = idxs[t]
          if vkind[q] == "drow" || vkind[q] == "dcol"
            cd += cfs[t]
          end
        end
        if cd > 1e-12 && isfinite(hi)
          dub[ax, id2] = min(dub[ax, id2], hi / cd)
        elseif cd < -1e-12 && isfinite(lo)
          dub[ax, id2] = min(dub[ax, id2], lo / cd)
        end
      elseif tag == "c9" && 1 <= id2 <= E
        cr = 0.0
        cc = 0.0
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "drow"
            cr += c
          elseif vkind[q] == "dcol"
            cc += c
          end
        end
        push!(c9rows[id2], (rhs, cr, cc))
      elseif (tag == "c1" || tag == "c2") && 1 <= id2 <= N
        ax = tag == "c1" ? 1 : 2
        cc = 0.0
        a = 0.0
        for t in eachindex(idxs)
          q = idxs[t]
          c = sg * cfs[t]
          if vkind[q] == "crow" || vkind[q] == "ccol"
            cc += c
          elseif vkind[q] == "row" || vkind[q] == "col"
            a += c
          end
        end
        if cc > 1e-12
          push!(arows[ax][id2], (rhs, cc, a))
        end
      elseif tag == "c3"
        c3ref[] = max(c3ref[], rhs)
      end
    end
  end
  c3lb = c3ref[]
  gint = zeros(Int, P, 4)
  for p in 1:P, k in 1:4
    gint[p, k] = ceil(Int, optg[p, k] - 1e-7)
  end
  wd = zeros(2, E)
  for ax in 1:2, e in 1:E
    if dq[ax, e] > 0
      wd[ax, e] = ocoef[dq[ax, e]]
    end
  end
  wa = zeros(2, N)
  wref = Ref(Inf)
  sref = Ref(0)
  for ax in 1:2, i in 1:N
    if devq[ax, i] > 0
      wa[ax, i] = ocoef[devq[ax, i]]
      if wa[ax, i] < wref[]
        wref[] = wa[ax, i]
        sref[] = devq[ax, i]
      end
    end
  end
  wmin = isfinite(wref[]) ? wref[] : 0.0
  slackq = sref[]
  anchor = zeros(2, N)
  for ax in 1:2, i in 1:N
    sacc = 0.0
    cnt = 0
    for (r, cc, a) in arows[ax][i]
      if abs(a) > 1e-12
        sacc += r / a
        cnt += 1
      end
    end
    anchor[ax, i] = cnt > 0 ? sacc / cnt : 0.5 * (lbA[ax, i] + ubA[ax, i])
  end
  pent = zeros(Int, P, 2)
  for p in 1:P, k in 1:4
    if pent[p, 1] == 0 && optax[p, k] > 0 && optb[p, k] > 0 && opta[p, k] > 0
      pent[p, 1] = min(optb[p, k], opta[p, k])
      pent[p, 2] = max(optb[p, k], opta[p, k])
    end
  end
  pairOf = Dict{Tuple{Int,Int},Int}()
  pairsOf = [Int[] for i in 1:N]
  for p in 1:P
    if pent[p, 1] > 0
      pairOf[(pent[p, 1], pent[p, 2])] = p
      push!(pairsOf[pent[p, 1]], p)
      push!(pairsOf[pent[p, 2]], p)
    end
  end
  inc = [Int[] for i in 1:N]
  epl = Int[]
  for e in 1:E
    if eu[e] > 0 && ev[e] > 0
      push!(inc[eu[e]], e)
      if ev[e] != eu[e]
        push!(inc[ev[e]], e)
      end
      pe = get(pairOf, (min(eu[e], ev[e]), max(eu[e], ev[e])), 0)
      if pe > 0 && !(pe in epl)
        push!(epl, pe)
      end
    end
  end
  function devval(ax::Int, i::Int, x::Int)
    local vv = 0.0
    for (r, cc, a) in arows[ax][i]
      vv = max(vv, (r - a * x) / cc)
    end
    return vv
  end
  function dlb(e::Int, ax::Int, pos::Matrix{Int}, kz::Vector{Int})
    local vv = 0.0
    for (r, cd, f1, a1, f2, a2) in erows[ax][e]
      local ss = r
      if f1 > 0.5
        ss -= a1 * pos[ax, Int(f1)]
      end
      if f2 > 0.5
        ss -= a2 * pos[ax, Int(f2)]
      end
      vv = max(vv, ss / cd)
    end
    for (zp, zk, l1, l0) in ezrows[ax][e]
      local zpi = Int(zp)
      vv = max(vv, (zpi > 0 && kz[zpi] == Int(zk)) ? l1 : l0)
    end
    return vv
  end
  function ecost(e::Int, pos::Matrix{Int}, kz::Vector{Int})
    local dr = dlb(e, 1, pos, kz)
    local dc = dlb(e, 2, pos, kz)
    for (r, cr, cc) in c9rows[e]
      local s = r - cr * dr - cc * dc
      if s > 1e-12
        local rfirst = cr > 1e-12 && (cc <= 1e-12 || wd[1, e] / cr <= wd[2, e] / cc)
        if rfirst
          local ad1 = min(s / cr, max(0.0, dub[1, e] - dr))
          dr += ad1
          s -= cr * ad1
          if s > 1e-12
            if cc > 1e-12
              dc += s / cc
            else
              dr += s / cr
            end
          end
        elseif cc > 1e-12
          local ad2 = min(s / cc, max(0.0, dub[2, e] - dc))
          dc += ad2
          s -= cc * ad2
          if s > 1e-12
            if cr > 1e-12
              dr += s / cr
            else
              dc += s / cc
            end
          end
        end
      end
    end
    if dr > dub[1, e] + 1e-9 || dc > dub[2, e] + 1e-9
      return (Inf, dr, dc)
    end
    return (wd[1, e] * dr + wd[2, e] * dc, dr, dc)
  end
  function anchorcost(pos::Matrix{Int})
    local tot = 0.0
    local sdv = 0.0
    for ax in 1:2, i in 1:N
      local d = devval(ax, i, pos[ax, i])
      tot += wa[ax, i] * d
      sdv += d
    end
    return tot + wmin * max(0.0, c3lb - sdv)
  end
  function localcost(i::Int, ax::Int, x::Int, pos::Matrix{Int}, kz::Vector{Int}, sdo::Float64)
    local old = pos[ax, i]
    pos[ax, i] = x
    local cst = 0.0
    for e in inc[i]
      cst += ecost(e, pos, kz)[1]
    end
    local d = devval(ax, i, x)
    cst += wa[ax, i] * d + wmin * max(0.0, c3lb - (sdo + d))
    pos[ax, i] = old
    return cst
  end
  function build_graph(kz::Vector{Int}, ax::Int)
    local succ = [Int[] for _ in 1:N]
    local sgp = [Int[] for _ in 1:N]
    local spp = [Int[] for _ in 1:N]
    local pred = [Int[] for _ in 1:N]
    local pgp = [Int[] for _ in 1:N]
    local indeg = zeros(Int, N)
    for p in 1:P
      local k = kz[p]
      (k < 1 || k > 4) && continue
      optax[p, k] == ax || continue
      local b = optb[p, k]
      local a = opta[p, k]
      (b < 1 || a < 1) && continue
      local g = gint[p, k]
      push!(succ[b], a)
      push!(sgp[b], g)
      push!(spp[b], p)
      push!(pred[a], b)
      push!(pgp[a], g)
      indeg[a] += 1
    end
    local order = Int[]
    for i in 1:N
      if indeg[i] == 0
        push!(order, i)
      end
    end
    local head = 1
    while head <= length(order)
      local i = order[head]
      head += 1
      for s in succ[i]
        indeg[s] -= 1
        if indeg[s] == 0
          push!(order, s)
        end
      end
    end
    return (succ, sgp, spp, pred, pgp, order)
  end
  function est_par(G, ax::Int)
    local succ = G[1]
    local sgp = G[2]
    local spp = G[3]
    local order = G[6]
    local est = [lbA[ax, i] for i in 1:N]
    local par = zeros(Int, N)
    for i in order
      for t in eachindex(succ[i])
        local s = succ[i][t]
        local v = est[i] + sgp[i][t]
        if v > est[s]
          est[s] = v
          par[s] = spp[i][t]
        end
      end
    end
    local lst = [ubA[ax, i] for i in 1:N]
    for i in reverse(order)
      for t in eachindex(succ[i])
        lst[i] = min(lst[i], lst[succ[i][t]] - sgp[i][t])
      end
    end
    return (est, par, lst)
  end
  function decode(kz::Vector{Int}, target::Matrix{Int}, maxsw::Int)
    local pos = zeros(Int, 2, N)
    local G1 = build_graph(kz, 1)
    local G2 = build_graph(kz, 2)
    if length(G1[6]) < N || length(G2[6]) < N
      return (false, Inf, pos)
    end
    for ax in 1:2
      local G = ax == 1 ? G1 : G2
      local r3 = est_par(G, ax)
      local lst = r3[3]
      for i in 1:N
        if r3[1][i] > lst[i]
          return (false, Inf, pos)
        end
      end
      local pred = G[4]
      local pgp = G[5]
      for i in G[6]
        local lo = lbA[ax, i]
        for t in eachindex(pred[i])
          lo = max(lo, pos[ax, pred[i][t]] + pgp[i][t])
        end
        pos[ax, i] = clamp(target[ax, i], lo, lst[i])
      end
    end
    local sd = 0.0
    for ax in 1:2, i in 1:N
      sd += devval(ax, i, pos[ax, i])
    end
    for sw in 1:maxsw
      local improved = false
      for ax in 1:2
        local G = ax == 1 ? G1 : G2
        local succ = G[1]
        local sgp = G[2]
        local pred = G[4]
        local pgp = G[5]
        for i in 1:N
          local lo = lbA[ax, i]
          local hi = ubA[ax, i]
          for t in eachindex(pred[i])
            lo = max(lo, pos[ax, pred[i][t]] + pgp[i][t])
          end
          for t in eachindex(succ[i])
            hi = min(hi, pos[ax, succ[i][t]] - sgp[i][t])
          end
          local x0 = pos[ax, i]
          local sdo = sd - devval(ax, i, x0)
          local bx = x0
          local bf = localcost(i, ax, x0, pos, kz, sdo)
          for dir in (-1, 1)
            local x = bx
            while true
              local xn = x + dir
              (xn < lo || xn > hi) && break
              local fv = localcost(i, ax, xn, pos, kz, sdo)
              if fv < bf - 1e-9
                bf = fv
                bx = xn
                x = xn
              else
                break
              end
            end
          end
          if bx != x0
            pos[ax, i] = bx
            sd = sdo + devval(ax, i, bx)
            improved = true
          end
        end
      end
      improved || break
    end
    local tot = 0.0
    for e in 1:E
      tot += ecost(e, pos, kz)[1]
    end
    tot += anchorcost(pos)
    return (isfinite(tot), tot, pos)
  end
  function build_sol(kz::Vector{Int}, pos::Matrix{Int})
    local vals = zeros(nV)
    for q in 1:nV
      vals[q] = isfinite(vlo[q]) ? vlo[q] : 0.0
    end
    local sdv = 0.0
    for ax in 1:2, i in 1:N
      if posq[ax, i] > 0
        vals[posq[ax, i]] = Float64(pos[ax, i])
      end
      local d = devval(ax, i, pos[ax, i])
      sdv += d
      if devq[ax, i] > 0
        vals[devq[ax, i]] = d
      end
    end
    if sdv < c3lb && slackq > 0
      vals[slackq] += c3lb - sdv
    end
    for p in 1:P, k in 1:4
      if zq[p, k] > 0
        vals[zq[p, k]] = kz[p] == k ? 1.0 : 0.0
      end
    end
    for e in 1:E
      local rr = ecost(e, pos, kz)
      if dq[1, e] > 0
        vals[dq[1, e]] = rr[2]
      end
      if dq[2, e] > 0
        vals[dq[2, e]] = rr[3]
      end
    end
    return vals
  end
  function maxviol(vals::Vector{Float64})
    local mv = 0.0
    for (idxs, cfs, lo, hi) in chk
      local s = 0.0
      for t in eachindex(idxs)
        s += cfs[t] * vals[idxs[t]]
      end
      mv = max(mv, lo - s, s - hi)
    end
    for q in 1:nV
      mv = max(mv, vlo[q] - vals[q], vals[q] - vhi[q])
    end
    return mv
  end
  function objval(vals::Vector{Float64})
    local s = oconst
    for q in 1:nV
      s += ocoef[q] * vals[q]
    end
    return s
  end
  fvals = zeros(nV)
  for q in 1:nV
    fvals[q] = get(fsout, vnames[q], 0.0)
  end
  fobj = objval(fvals)
  fail_out = Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => Dict{String,Any}("improved" => false))
  if P == 0 || N == 0
    return fail_out
  end
  kz0 = zeros(Int, P)
  for p in 1:P
    bk = 1
    bv = -Inf
    for k in 1:4
      if zq[p, k] > 0 && fvals[zq[p, k]] > bv
        bv = fvals[zq[p, k]]
        bk = k
      end
    end
    kz0[p] = bk
  end
  tgt0 = zeros(Int, 2, N)
  for ax in 1:2, i in 1:N
    q = posq[ax, i]
    tgt0[ax, i] = q > 0 ? round(Int, fvals[q]) : clamp(round(Int, anchor[ax, i]), lbA[ax, i], ubA[ax, i])
  end
  rs = Ref{UInt64}(0x2545F4914F6CDD1D)
  function rnd()
    rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
    return Float64(rs[] >> 11) / 9007199254740992.0
  end
  function randi(n::Int)
    return min(n, 1 + floor(Int, rnd() * n))
  end
  function pickpair()
    local r = rnd()
    if r < 0.4 && !isempty(epl)
      return epl[randi(length(epl))]
    elseif r < 0.75 && E > 0
      local e = randi(E)
      local ie = rnd() < 0.5 ? eu[e] : ev[e]
      if ie > 0 && !isempty(pairsOf[ie])
        return pairsOf[ie][randi(length(pairsOf[ie]))]
      end
    end
    return randi(P)
  end
  function mutate!(kz::Vector{Int}, p::Int)
    local k = kz[p]
    for tries in 1:6
      local nk2 = randi(3)
      if nk2 >= k
        nk2 += 1
      end
      if nk2 <= 4 && optax[p, nk2] > 0
        kz[p] = nk2
        return true
      end
    end
    return false
  end
  wpos = Float64[]
  for ax in 1:2, e in 1:E
    if wd[ax, e] > 0
      push!(wpos, wd[ax, e])
    end
  end
  wbar = isempty(wpos) ? 1.0 : sum(wpos) / length(wpos)
  epair = zeros(Int, E)
  for e in 1:E
    if eu[e] > 0 && ev[e] > 0
      epair[e] = get(pairOf, (min(eu[e], ev[e]), max(eu[e], ev[e])), 0)
    end
  end
  kzp = ones(Int, P)
  function psat(p::Int, k::Int, pos::Matrix{Int})
    local ax = optax[p, k]
    ax < 1 && return false
    local a = opta[p, k]
    local b = optb[p, k]
    (a < 1 || b < 1) && return false
    return pos[ax, a] - pos[ax, b] >= gint[p, k]
  end
  function pfeas(p::Int, pos::Matrix{Int})
    pent[p, 1] == 0 && return true
    for k in 1:4
      if psat(p, k, pos)
        return true
      end
    end
    return false
  end
  function pedge(e::Int, pos::Matrix{Int})
    local pe = epair[e]
    if pe == 0
      return ecost(e, pos, kzp)[1]
    end
    local old = kzp[pe]
    local bst = Inf
    for k in 1:4
      if psat(pe, k, pos)
        kzp[pe] = k
        local c = ecost(e, pos, kzp)[1]
        if c < bst
          bst = c
        end
      end
    end
    kzp[pe] = old
    return bst
  end
  function relk(x::Int, y::Int, ax::Int, sgn::Int)
    local p = get(pairOf, (min(x, y), max(x, y)), 0)
    p == 0 && return 0
    local bb = sgn > 0 ? y : x
    local aa = sgn > 0 ? x : y
    for k in 1:4
      if optax[p, k] == ax && optb[p, k] == bb && opta[p, k] == aa
        return gint[p, k]
      end
    end
    return 0
  end
  nbr = [Int[] for i in 1:N]
  nbe = [Int[] for i in 1:N]
  for e in 1:E
    if eu[e] > 0 && ev[e] > 0 && eu[e] != ev[e]
      push!(nbr[eu[e]], ev[e])
      push!(nbe[eu[e]], e)
      push!(nbr[ev[e]], eu[e])
      push!(nbe[ev[e]], e)
    end
  end
  function sideof(e::Int, x::Int, y::Int)
    local seen = falses(N)
    seen[x] = true
    local qq = Int[x]
    local h = 1
    while h <= length(qq)
      local a = qq[h]
      h += 1
      for t in eachindex(nbr[a])
        if nbe[a][t] != e && !seen[nbr[a][t]]
          seen[nbr[a][t]] = true
          push!(qq, nbr[a][t])
        end
      end
    end
    return seen[y] ? Int[x] : qq
  end
  sideU = [Int[] for e in 1:E]
  sideV = [Int[] for e in 1:E]
  for e in 1:E
    if eu[e] > 0 && ev[e] > 0 && eu[e] != ev[e]
      sideU[e] = sideof(e, eu[e], ev[e])
      sideV[e] = sideof(e, ev[e], eu[e])
    end
  end
  function kzfrom(pos::Matrix{Int})
    local kz = copy(kzp)
    for p in 1:P
      pent[p, 1] == 0 && continue
      if !(1 <= kz[p] <= 4) || !psat(p, kz[p], pos)
        for k in 1:4
          if psat(p, k, pos)
            kz[p] = k
            break
          end
        end
      end
    end
    for e in 1:E
      local pe = epair[e]
      pe == 0 && continue
      local bk = kz[pe]
      local bcv = Inf
      for k in 1:4
        if psat(pe, k, pos)
          kz[pe] = k
          local c = ecost(e, pos, kz)[1]
          if c < bcv
            bcv = c
            bk = k
          end
        end
      end
      kz[pe] = bk
    end
    return kz
  end
  total = deadline - tstart
  bbdl = tstart + 0.3 * total
  pm = zeros(Int, N, N)
  for p in 1:P
    if pent[p, 1] > 0
      pm[pent[p, 1], pent[p, 2]] = p
      pm[pent[p, 2], pent[p, 1]] = p
    end
  end
  validE = falses(E)
  for e in 1:E
    validE[e] = eu[e] > 0 && ev[e] > 0 && eu[e] != ev[e]
  end
  candA = [Int[] for e in 1:E]
  candB = [Int[] for e in 1:E]
  candC = [Float64[] for e in 1:E]
  lbE = zeros(E)
  candok = E > 0 && N >= 2
  sp = zeros(Int, 2, N)
  for e in 1:E
    candok || break
    validE[e] || continue
    if time() > bbdl
      candok = false
      break
    end
    uq = eu[e]
    vq = ev[e]
    pq = epair[e]
    gm = 0
    if pq > 0
      for k in 1:4
        gm = max(gm, gint[pq, k])
      end
    end
    W = min(40, gm + 14)
    lstq = Tuple{Float64,Int,Int,Int}[]
    for a in (-W):W, b in (-W):W
      sp[1, uq] = 0
      sp[2, uq] = 0
      sp[1, vq] = a
      sp[2, vq] = b
      cq = pedge(e, sp)
      if isfinite(cq)
        push!(lstq, (cq, abs(a) + abs(b), a, b))
      end
    end
    if isempty(lstq)
      candok = false
      break
    end
    sort!(lstq)
    nkq = min(length(lstq), 800)
    for t in 1:nkq
      push!(candC[e], lstq[t][1])
      push!(candA[e], lstq[t][3])
      push!(candB[e], lstq[t][4])
    end
    lbE[e] = lstq[1][1]
  end
  degE = zeros(Int, N)
  for e in 1:E
    if validE[e]
      degE[eu[e]] += 1
      degE[ev[e]] += 1
    end
  end
  rnk = zeros(Int, N)
  bord = Int[]
  while length(bord) < N
    rt = 0
    for i in 1:N
      if rnk[i] == 0 && (rt == 0 || degE[i] > degE[rt])
        rt = i
      end
    end
    push!(bord, rt)
    rnk[rt] = length(bord)
    hq = length(bord)
    while hq <= length(bord)
      aq = bord[hq]
      hq += 1
      nbq = Int[]
      for w in nbr[aq]
        if rnk[w] == 0 && !(w in nbq)
          push!(nbq, w)
        end
      end
      sort!(nbq, by = w -> (-degE[w], w))
      for w in nbq
        push!(bord, w)
        rnk[w] = length(bord)
      end
    end
  end
  closeT = zeros(Int, E)
  closeL = [Int[] for t in 1:N]
  for e in 1:E
    if validE[e]
      closeT[e] = max(rnk[eu[e]], rnk[ev[e]])
      push!(closeL[closeT[e]], e)
    end
  end
  pare = zeros(Int, N)
  for t in 2:N
    vq = bord[t]
    bwq = 0
    beq = 0
    for e in closeL[t]
      wq = eu[e] == vq ? ev[e] : eu[e]
      if beq == 0 || rnk[wq] < bwq
        bwq = rnk[wq]
        beq = e
      end
    end
    pare[t] = beq
  end
  remLB = zeros(N)
  othLB = zeros(N)
  for t in 1:N
    sq = 0.0
    for e in 1:E
      if validE[e] && closeT[e] > t
        sq += lbE[e]
      end
    end
    remLB[t] = sq
    for e in closeL[t]
      if e != pare[t]
        othLB[t] += lbE[e]
      end
    end
  end
  spl = Tuple{Int,Int,Int}[]
  for a in -30:30, b in -30:30
    if abs(a) + abs(b) <= 30
      push!(spl, (abs(a) + abs(b), a, b))
    end
  end
  sort!(spl)
  spA = [s3[2] for s3 in spl]
  spB = [s3[3] for s3 in spl]
  tgtA = zeros(Int, 2, N)
  for ax in 1:2, i in 1:N
    tgtA[ax, i] = clamp(round(Int, anchor[ax, i]), lbA[ax, i], ubA[ax, i])
  end
  bw = zeros(Int, 2, N)
  tl = zeros(Int, 2, N + 1)
  th = zeros(Int, 2, N + 1)
  tl[1, 1] = -100000000
  tl[2, 1] = -100000000
  th[1, 1] = 100000000
  th[2, 1] = 100000000
  aLB = (isfinite(c3lb) && c3lb > 0) ? wmin * c3lb : 0.0
  kcapR = Ref(3)
  bbpos = zeros(Int, 2, N)
  bbbest = Ref(Inf)
  bbnodes = Ref(0)
  bbtout = Ref(false)
  bshift = zeros(Int, 2)
  bwork = zeros(Int, 2, N)
  function bbleaf(curv::Float64)
    for ax in 1:2
      local lo3 = tl[ax, N + 1]
      local hi3 = th[ax, N + 1]
      local acc0 = 0.0
      for i in 1:N
        acc0 += anchor[ax, i] - bw[ax, i]
      end
      local s0 = round(Int, acc0 / N)
      local lo4 = max(lo3, s0 - 150)
      local hi4 = min(hi3, s0 + 150)
      if lo4 > hi4
        lo4 = clamp(s0, lo3, hi3)
        hi4 = lo4
      end
      local bs = lo4
      local bv = Inf
      for s in lo4:hi4
        local acc = 0.0
        for i in 1:N
          acc += wa[ax, i] * devval(ax, i, bw[ax, i] + s)
        end
        if acc < bv - 1e-12
          bv = acc
          bs = s
        end
      end
      bshift[ax] = bs
    end
    for i in 1:N
      bwork[1, i] = bw[1, i] + bshift[1]
      bwork[2, i] = bw[2, i] + bshift[2]
    end
    local tot = curv + anchorcost(bwork)
    if tot < bbbest[] - 1e-9
      bbbest[] = tot
      bbpos .= bwork
    end
    return nothing
  end
  function bbdfs(t::Int, curv::Float64)
    bbnodes[] += 1
    if bbtout[]
      return nothing
    end
    if (bbnodes[] & 63) == 0 && time() > bbdl
      bbtout[] = true
      return nothing
    end
    if t > N
      bbleaf(curv)
      return nothing
    end
    local v = bord[t]
    local e0 = pare[t]
    local u = 0
    local sg = 1
    local ncand = length(spA)
    if e0 > 0
      u = eu[e0] == v ? ev[e0] : eu[e0]
      sg = ev[e0] == v ? 1 : -1
      ncand = min(length(candC[e0]), kcapR[])
    end
    local restLB = remLB[t] + othLB[t]
    local nplaced = 0
    local isoCap = t == 1 ? 1 : min(kcapR[], 40)
    for c in 1:ncand
      local cc = 0.0
      local x = 0
      local y = 0
      if e0 > 0
        cc = candC[e0][c]
        if curv + cc + restLB + aLB >= bbbest[] - 1e-9
          break
        end
        x = bw[1, u] + sg * candA[e0][c]
        y = bw[2, u] + sg * candB[e0][c]
      else
        if nplaced >= isoCap
          break
        end
        x = tgtA[1, v] + spA[c]
        y = tgtA[2, v] + spB[c]
      end
      local nl1 = max(tl[1, t], lbA[1, v] - x)
      local nh1 = min(th[1, t], ubA[1, v] - x)
      local nl2 = max(tl[2, t], lbA[2, v] - y)
      local nh2 = min(th[2, t], ubA[2, v] - y)
      if nl1 > nh1 || nl2 > nh2
        continue
      end
      bw[1, v] = x
      bw[2, v] = y
      local ok = true
      for s in 1:(t - 1)
        local p = pm[v, bord[s]]
        if p > 0 && !pfeas(p, bw)
          ok = false
          break
        end
      end
      ok || continue
      nplaced += 1
      local nc = curv + cc
      for e in closeL[t]
        e == e0 && continue
        local ce = pedge(e, bw)
        if !isfinite(ce)
          ok = false
          break
        end
        nc += ce
      end
      ok || continue
      if nc + remLB[t] + aLB >= bbbest[] - 1e-9
        continue
      end
      tl[1, t + 1] = nl1
      th[1, t + 1] = nh1
      tl[2, t + 1] = nl2
      th[2, t + 1] = nh2
      bbdfs(t + 1, nc)
      if bbtout[]
        return nothing
      end
    end
    return nothing
  end
  if candok
    for kc in (3, 6, 12, 25, 50, 100, 200, 400, 800)
      kcapR[] = kc
      bbdfs(1, 0.0)
      bbtout[] && break
      mxl = 0
      for e in 1:E
        mxl = max(mxl, length(candC[e]))
      end
      kc >= mxl && break
    end
  end
  bbfound = isfinite(bbbest[])
  best = copy(kz0)
  bestpos = copy(tgt0)
  bestc = Inf
  iters = 0
  nacc = 0
  r0 = decode(kz0, tgt0, 60)
  zsk = kz0
  zsr = r0
  if bbfound
    kzB = kzfrom(bbpos)
    rB = decode(kzB, bbpos, 60)
    if rB[1] && (!r0[1] || rB[2] < r0[2])
      zsk = kzB
      zsr = rB
    end
  end
  zdl = min(deadline, time() + 0.15 * total)
  if zsr[1]
    cur = copy(zsk)
    curpos = zsr[3]
    curc = zsr[2]
    best = copy(cur)
    bestpos = copy(curpos)
    bestc = curc
    T0 = wbar
    T1 = 0.01 * wbar
    ts = time()
    since = 0
    while true
      tn = time()
      tn >= zdl && break
      iters += 1
      frac = (tn - ts) / max(1e-9, zdl - ts)
      Tc = T0 * (T1 / T0)^frac
      nk = copy(cur)
      p1 = pickpair()
      mutate!(nk, p1)
      if rnd() < 0.25
        ie = rnd() < 0.5 ? pent[p1, 1] : pent[p1, 2]
        if ie > 0 && !isempty(pairsOf[ie])
          p2 = pairsOf[ie][randi(length(pairsOf[ie]))]
          if p2 != p1
            mutate!(nk, p2)
          end
        end
      end
      if nk != cur
        rr = decode(nk, curpos, 30)
        if rr[1] && (rr[2] <= curc || rnd() < exp(-(rr[2] - curc) / Tc))
          cur = nk
          curpos = rr[3]
          curc = rr[2]
          nacc += 1
          if curc < bestc - 1e-9
            best = copy(cur)
            bestpos = copy(curpos)
            bestc = curc
            since = 0
          end
        end
      end
      since += 1
      if since > max(3000, 40 * P)
        cur = copy(best)
        curpos = copy(bestpos)
        curc = bestc
        since = 0
      end
    end
  end
  for p in 1:P
    kzp[p] = (1 <= best[p] <= 4) ? best[p] : 1
  end
  cpos = zeros(Int, 2, N)
  ecur = zeros(E)
  enew = zeros(E)
  dcur = zeros(2, N)
  sdr = [0.0]
  function setstate!()
    local tot = 0.0
    for e in 1:E
      ecur[e] = pedge(e, cpos)
      tot += ecur[e]
    end
    local sdv = 0.0
    for ax in 1:2, i in 1:N
      dcur[ax, i] = devval(ax, i, cpos[ax, i])
      sdv += dcur[ax, i]
      tot += wa[ax, i] * dcur[ax, i]
    end
    sdr[1] = sdv
    return tot + wmin * max(0.0, c3lb - sdv)
  end
  function startok()
    for ax in 1:2, i in 1:N
      if cpos[ax, i] < lbA[ax, i] || cpos[ax, i] > ubA[ax, i]
        return false
      end
    end
    for p in 1:P
      if !pfeas(p, cpos)
        return false
      end
    end
    return true
  end
  function transpolish!(pos::Matrix{Int})
    for ax in 1:2
      local lo2 = -100000000
      local hi2 = 100000000
      for i in 1:N
        lo2 = max(lo2, lbA[ax, i] - pos[ax, i])
        hi2 = min(hi2, ubA[ax, i] - pos[ax, i])
      end
      lo2 = max(lo2, -300)
      hi2 = min(hi2, 300)
      local bs = 0
      local bv = anchorcost(pos)
      for s in lo2:hi2
        s == 0 && continue
        for i in 1:N
          pos[ax, i] += s
        end
        local vq = anchorcost(pos)
        for i in 1:N
          pos[ax, i] -= s
        end
        if vq < bv - 1e-9
          bv = vq
          bs = s
        end
      end
      for i in 1:N
        pos[ax, i] += bs
      end
    end
    return pos
  end
  bpos = zeros(Int, 2, N)
  bcost = Inf
  psok = false
  starts = Matrix{Int}[]
  if isfinite(bestc)
    push!(starts, copy(bestpos))
  end
  if bbfound
    push!(starts, copy(bbpos))
  end
  push!(starts, copy(tgt0))
  for st0 in starts
    cpos .= st0
    if startok()
      cst = setstate!()
      if isfinite(cst) && cst < bcost
        bcost = cst
        bpos .= cpos
        psok = true
      end
    end
  end
  pit = 0
  pacc = 0
  if psok
    mv = Int[]
    sv = zeros(Int, 2, N)
    affE = Int[]
    stamp = zeros(Int, E)
    stc = 0
    T0p = 0.8 * wbar
    T1p = 0.003 * wbar
    psStart = time()
    totalT = deadline - psStart
    ncyc = max(1, min(12, floor(Int, totalT / 1.5)))
    for cyc in 1:ncyc
      cs = time()
      ce = min(deadline, psStart + totalT * cyc / ncyc)
      cs >= ce - 1e-3 && continue
      cpos .= bpos
      pc = setstate!()
      Tc = T0p
      while true
        pit += 1
        if (pit & 127) == 0
          tn = time()
          tn >= ce && break
          Tc = T0p * (T1p / T0p)^((tn - cs) / (ce - cs))
        end
        empty!(mv)
        if rnd() < 0.04
          ax = randi(2)
          dl = rnd() < 0.5 ? 1 : -1
          for i2 in 1:N
            push!(mv, i2)
            sv[1, i2] = cpos[1, i2]
            sv[2, i2] = cpos[2, i2]
            cpos[ax, i2] += dl
          end
        else
          r = rnd()
          if r < 0.25
            i = randi(N)
            ax = randi(2)
            dl = randi(4)
            if rnd() < 0.5
              dl = -dl
            end
            push!(mv, i)
            sv[1, i] = cpos[1, i]
            sv[2, i] = cpos[2, i]
            cpos[ax, i] += dl
          elseif r < 0.47
            i = randi(N)
            push!(mv, i)
            sv[1, i] = cpos[1, i]
            sv[2, i] = cpos[2, i]
            if isempty(nbr[i])
              cpos[1, i] = lbA[1, i] + randi(ubA[1, i] - lbA[1, i] + 1) - 1
              cpos[2, i] = lbA[2, i] + randi(ubA[2, i] - lbA[2, i] + 1) - 1
            else
              j = nbr[i][randi(length(nbr[i]))]
              ax = randi(2)
              sgn = rnd() < 0.5 ? 1 : -1
              dd = max(1, relk(i, j, ax, sgn)) + (rnd() < 0.6 ? 0 : randi(2))
              cpos[ax, i] = cpos[ax, j] + sgn * dd
              cpos[3 - ax, i] = cpos[3 - ax, j] + (rnd() < 0.5 ? 0 : randi(5) - 3)
            end
          elseif r < 0.67
            if E > 0
              e = randi(E)
              if !isempty(sideU[e])
                if rnd() < 0.5
                  S = sideU[e]
                  x = eu[e]
                  y = ev[e]
                else
                  S = sideV[e]
                  x = ev[e]
                  y = eu[e]
                end
                ax = randi(2)
                d1 = 0
                d2 = 0
                if rnd() < 0.4
                  d1 = randi(3) * (rnd() < 0.5 ? 1 : -1)
                else
                  sgn = rnd() < 0.5 ? 1 : -1
                  dd = max(1, relk(x, y, ax, sgn)) + (rnd() < 0.6 ? 0 : randi(2))
                  d1 = cpos[ax, y] + sgn * dd - cpos[ax, x]
                  d2 = cpos[3 - ax, y] + (rnd() < 0.5 ? 0 : randi(5) - 3) - cpos[3 - ax, x]
                end
                if d1 != 0 || d2 != 0
                  for i2 in S
                    push!(mv, i2)
                    sv[1, i2] = cpos[1, i2]
                    sv[2, i2] = cpos[2, i2]
                    cpos[ax, i2] += d1
                    cpos[3 - ax, i2] += d2
                  end
                end
              end
            end
          elseif r < 0.79
            i = randi(N)
            j = randi(N)
            if i != j
              push!(mv, i)
              push!(mv, j)
              sv[1, i] = cpos[1, i]
              sv[2, i] = cpos[2, i]
              sv[1, j] = cpos[1, j]
              sv[2, j] = cpos[2, j]
              cpos[1, i] = sv[1, j]
              cpos[2, i] = sv[2, j]
              cpos[1, j] = sv[1, i]
              cpos[2, j] = sv[2, i]
            end
          elseif r < 0.90
            i = randi(N)
            dl1 = randi(5) - 3
            dl2 = randi(5) - 3
            if dl1 != 0 || dl2 != 0
              push!(mv, i)
              sv[1, i] = cpos[1, i]
              sv[2, i] = cpos[2, i]
              cpos[1, i] += dl1
              cpos[2, i] += dl2
            end
          else
            i = randi(N)
            push!(mv, i)
            sv[1, i] = cpos[1, i]
            sv[2, i] = cpos[2, i]
            cpos[1, i] = lbA[1, i] + randi(ubA[1, i] - lbA[1, i] + 1) - 1
            cpos[2, i] = lbA[2, i] + randi(ubA[2, i] - lbA[2, i] + 1) - 1
          end
        end
        isempty(mv) && continue
        ok = true
        for i2 in mv
          if cpos[1, i2] < lbA[1, i2] || cpos[1, i2] > ubA[1, i2] || cpos[2, i2] < lbA[2, i2] || cpos[2, i2] > ubA[2, i2]
            ok = false
            break
          end
        end
        if ok
          for i2 in mv
            for p in pairsOf[i2]
              if !pfeas(p, cpos)
                ok = false
                break
              end
            end
            ok || break
          end
        end
        dlt = 0.0
        if ok
          stc += 1
          empty!(affE)
          for i2 in mv
            for e2 in inc[i2]
              if stamp[e2] != stc
                stamp[e2] = stc
                push!(affE, e2)
              end
            end
          end
          for e2 in affE
            cv = pedge(e2, cpos)
            if !isfinite(cv)
              ok = false
              break
            end
            enew[e2] = cv
            dlt += cv - ecur[e2]
          end
        end
        if ok
          sdn = sdr[1]
          for i2 in mv
            for ax2 in 1:2
              dn = devval(ax2, i2, cpos[ax2, i2])
              dlt += wa[ax2, i2] * (dn - dcur[ax2, i2])
              sdn += dn - dcur[ax2, i2]
            end
          end
          dlt += wmin * (max(0.0, c3lb - sdn) - max(0.0, c3lb - sdr[1]))
          if dlt <= 1e-12 || rnd() < exp(-dlt / Tc)
            for e2 in affE
              ecur[e2] = enew[e2]
            end
            for i2 in mv
              for ax2 in 1:2
                dcur[ax2, i2] = devval(ax2, i2, cpos[ax2, i2])
              end
            end
            sdr[1] = sdn
            pc += dlt
            pacc += 1
            if pc < bcost - 1e-9
              bcost = pc
              bpos .= cpos
            end
          else
            ok = false
          end
        end
        if !ok
          for i2 in mv
            cpos[1, i2] = sv[1, i2]
            cpos[2, i2] = sv[2, i2]
          end
        end
      end
    end
  end
  if psok && isfinite(bcost)
    transpolish!(bpos)
    cpos .= bpos
    bcost = setstate!()
  end
  outs = Vector{Vector{Float64}}()
  if psok && isfinite(bcost)
    push!(outs, build_sol(kzfrom(bpos), bpos))
  end
  if isfinite(bestc)
    push!(outs, build_sol(best, bestpos))
  end
  if bbfound
    push!(outs, build_sol(kzfrom(bbpos), bbpos))
  end
  bvals = Float64[]
  bo = fobj - 1e-7
  for vals in outs
    if maxviol(vals) <= 1e-6
      ov = objval(vals)
      if ov < bo
        bo = ov
        bvals = vals
      end
    end
  end
  if !isempty(bvals)
    vars = Dict{String,Float64}()
    for q in 1:nV
      vars[vnames[q]] = bvals[q]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("improved" => true, "z_iters" => iters, "pos_iters" => pit, "pos_acc" => pacc, "bb_nodes" => bbnodes[], "bb_obj" => (bbfound ? bbbest[] : -1.0), "objective" => bo, "start_objective" => fobj))
  end
  return fail_out
end