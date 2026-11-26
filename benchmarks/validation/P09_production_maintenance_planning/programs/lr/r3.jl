function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  tstart = time()
  budget = 30.0
  bv0 = get(primal_cfg, "max_runtime_sec", 30.0)
  if bv0 isa Real && bv0 > 0
    budget = Float64(bv0)
  end
  function p167core(lr, raw_data, feas, mode::Symbol, tstart::Float64, budget::Float64)
    orig = lr.original
    model = orig.model
    sgn = orig.objective_sense == :Max ? -1.0 : 1.0
    vnames = String[string(v) for v in orig.variable_names]
    nV = length(vnames)
    vidx = Dict{String,Int}()
    for k in 1:nV
      vidx[vnames[k]] = k
    end
    function pidx(nm::AbstractString, pre::String, n::Int)
      local parts, out, vv
      startswith(nm, pre) || return Int[]
      parts = split(nm[(length(pre)+1):end], "_")
      length(parts) == n || return Int[]
      out = Int[]
      for p in parts
        vv = tryparse(Int, p)
        vv === nothing && return Int[]
        push!(out, vv)
      end
      return out
    end
    function gv(src, nm::String)
      local vv
      src isa AbstractDict || return 0.0
      vv = get(src, nm, 0.0)
      return vv isa Real ? Float64(vv) : 0.0
    end
    kind = zeros(Int, nV); a1 = zeros(Int, nV); a2 = zeros(Int, nV)
    pres = (("y_", 2, 1), ("x_", 2, 2), ("I_", 2, 3), ("r_", 2, 4), ("alpha_", 1, 5), ("z_", 2, 6))
    for k in 1:nV
      for (pr, n, kd) in pres
        pv = pidx(vnames[k], pr, n)
        if !isempty(pv)
          kind[k] = kd; a1[k] = pv[1]; a2[k] = pv[end]
          break
        end
      end
    end
    nI = maximum(vcat(0, [kind[k] == 1 ? a1[k] : 0 for k in 1:nV]))
    T = maximum(vcat(0, [(kind[k] == 1 || kind[k] == 5) ? a2[k] : 0 for k in 1:nV]))
    yv = zeros(Int, nI, T); xv = zeros(Int, nI, T); Iv = zeros(Int, nI, T); rv = zeros(Int, nI, T)
    av = zeros(Int, T); zv = zeros(Int, T, T)
    for k in 1:nV
      kd = kind[k]; i1 = a1[k]; t1 = a2[k]
      if 1 <= kd <= 4
        if 1 <= i1 <= nI && 1 <= t1 <= T
          if kd == 1
            yv[i1, t1] = k
          elseif kd == 2
            xv[i1, t1] = k
          elseif kd == 3
            Iv[i1, t1] = k
          else
            rv[i1, t1] = k
          end
        end
      elseif kd == 5
        if 1 <= t1 <= T
          av[t1] = k
        end
      elseif kd == 6
        if 1 <= i1 <= T && 1 <= t1 <= T
          zv[i1, t1] = k
        end
      end
    end
    objc = zeros(nV)
    ofn = objective_function(model)
    for (vr, cf) in ofn.terms
      kk = get(vidx, name(vr), 0)
      if kk > 0
        objc[kk] += sgn * cf
      end
    end
    f = zeros(nI, T); pc = zeros(nI, T); hc = zeros(nI, T); phi = zeros(nI, T)
    aC = zeros(T); zC = zeros(T, T)
    for i in 1:nI, t in 1:T
      yv[i, t] > 0 && (f[i, t] = objc[yv[i, t]])
      xv[i, t] > 0 && (pc[i, t] = objc[xv[i, t]])
      Iv[i, t] > 0 && (hc[i, t] = objc[Iv[i, t]])
      rv[i, t] > 0 && (phi[i, t] = objc[rv[i, t]])
    end
    for t in 1:T
      av[t] > 0 && (aC[t] = objc[av[t]])
      for j in 1:T
        zv[j, t] > 0 && (zC[j, t] = objc[zv[j, t]])
      end
    end
    rI = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rS = Int[]; rR = Float64[]
    d = zeros(nI, T); rub = fill(-1.0, nI, T); Mb = fill(-1.0, nI, T)
    K = fill(Inf, T); acap = zeros(T); zcap = zeros(T, T); rho = zeros(nI, T)
    wins = Tuple{Int,Int}[]; forbidPrev = fill(false, T)
    for (F, S) in list_of_constraint_types(model)
      F <: JuMP.GenericAffExpr || continue
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        fn = co.func; st = co.set
        sense = 0; rhs = 0.0
        if st isa JuMP.MOI.LessThan
          sense = 1; rhs = Float64(st.upper)
        elseif st isa JuMP.MOI.GreaterThan
          sense = 2; rhs = Float64(st.lower)
        elseif st isa JuMP.MOI.EqualTo
          sense = 3; rhs = Float64(st.value)
        else
          continue
        end
        rhs -= Float64(fn.constant)
        ids = Int[]; cs = Float64[]
        for (vr, cf) in fn.terms
          kk = get(vidx, name(vr), 0)
          if kk > 0
            push!(ids, kk); push!(cs, Float64(cf))
          end
        end
        push!(rI, ids); push!(rC, cs); push!(rS, sense); push!(rR, rhs)
        cn = name(cref)
        if startswith(cn, "cap_")
          pv = pidx(cn, "cap_", 1)
          if length(pv) == 1 && 1 <= pv[1] <= T
            tt = pv[1]
            K[tt] = rhs
            for q in eachindex(ids)
              k = ids[q]
              if kind[k] == 2 && 1 <= a1[k] <= nI && 1 <= a2[k] <= T
                rho[a1[k], a2[k]] += cs[q]
              elseif kind[k] == 5 && 1 <= a2[k] <= T
                acap[a2[k]] += cs[q]
              elseif kind[k] == 6 && 1 <= a1[k] <= T && 1 <= a2[k] <= T
                zcap[a1[k], a2[k]] += cs[q]
              end
            end
          end
        elseif startswith(cn, "bal_")
          pv = pidx(cn, "bal_", 2)
          if length(pv) == 2 && 1 <= pv[1] <= nI && 1 <= pv[2] <= T
            d[pv[1], pv[2]] = rhs
          end
        elseif startswith(cn, "setup_link_")
          pv = pidx(cn, "setup_link_", 2)
          if length(pv) == 2 && 1 <= pv[1] <= nI && 1 <= pv[2] <= T
            cy = 0.0; cx = 0.0
            for q in eachindex(ids)
              kind[ids[q]] == 1 && (cy += cs[q])
              kind[ids[q]] == 2 && (cx += cs[q])
            end
            if cx > 0 && cy < 0
              Mb[pv[1], pv[2]] = -cy / cx
            end
          end
        elseif startswith(cn, "shortage_")
          pv = pidx(cn, "shortage_", 2)
          if length(pv) == 2 && 1 <= pv[1] <= nI && 1 <= pv[2] <= T && sense == 1
            rub[pv[1], pv[2]] = rhs
          end
        elseif !isempty(ids) && all(kind[k] == 5 for k in ids)
          ts = [a2[k] for k in ids]
          unit = all(c -> abs(c - 1.0) < 1e-9, cs)
          if sense == 3 && unit && abs(rhs - 1.0) < 1e-9
            push!(wins, (minimum(ts), maximum(ts)))
          elseif sense == 1 && unit && length(ids) == 2 && abs(rhs - 1.0) < 1e-9
            lo = min(ts[1], ts[2]); hi = max(ts[1], ts[2])
            if hi == lo + 1
              forbidPrev[hi] = true
            end
          end
        end
      end
    end
    for i in 1:nI, t in 1:T
      if rub[i, t] < 0
        rub[i, t] = d[i, t]
      end
      if Mb[i, t] < 0
        Mb[i, t] = sum(max(d[i, u], 0.0) for u in t:T) + 1.0
      end
    end
    Hc = zeros(nI, T + 1)
    for i in 1:nI, t in 1:T
      Hc[i, t + 1] = Hc[i, t] + hc[i, t]
    end
    di0 = Int[]; dt0 = Int[]; dk0 = Float64[]
    for i in 1:nI, t in 1:T
      if d[i, t] > 1e-9
        push!(di0, i); push!(dt0, t); push!(dk0, phi[i, t])
      end
    end
    perm = sortperm(collect(1:length(dk0)); by = q -> (-dk0[q], dt0[q], di0[q]))
    oi = di0[perm]; ot = dt0[perm]; nD = length(oi)
    lam = zeros(T)
    dvs = get(raw_data, "dual_variables", nothing)
    if dvs isa AbstractVector
      rdl = lr.relaxed_data
      for q in 1:min(length(dvs), length(rdl))
        pv = pidx(string(rdl[q].name), "cap_", 1)
        if length(pv) == 1 && 1 <= pv[1] <= T
          dq = dvs[q]
          if dq isa Real && isfinite(dq)
            lam[pv[1]] = abs(Float64(dq))
          end
        end
      end
    end
    xb = zeros(nI, T); sb = zeros(nI, T); capR = zeros(T); Mr = zeros(nI, T)
    cand = zeros(Int, max(T, 1)); candc = zeros(max(T, 1))
    function allocp!(y::Matrix{Bool}, cap::Vector{Float64}, md::Int)
      local cost, i, t, rem, ph, nc, s, uc, pos, lim
      fill!(xb, 0.0); fill!(sb, 0.0)
      copyto!(capR, cap); copyto!(Mr, Mb)
      cost = 0.0
      for q in 1:nD
        i = oi[q]; t = ot[q]
        rem = d[i, t]; ph = phi[i, t]
        nc = 0
        for u in 1:t
          s = md == 1 ? (t - u + 1) : u
          y[i, s] || continue
          Mr[i, s] > 1e-9 || continue
          (rho[i, s] > 1e-12 && capR[s] <= 1e-9) && continue
          uc = pc[i, s] + Hc[i, t] - Hc[i, s]
          uc < ph - 1e-12 || continue
          nc += 1
          pos = nc
          while pos > 1 && candc[pos - 1] > uc + 1e-12
            cand[pos] = cand[pos - 1]; candc[pos] = candc[pos - 1]; pos -= 1
          end
          cand[pos] = s; candc[pos] = uc
        end
        for c in 1:nc
          rem <= 1e-9 && break
          s = cand[c]
          lim = min(rem, Mr[i, s])
          if rho[i, s] > 1e-12
            lim = min(lim, capR[s] / rho[i, s])
          end
          lim <= 1e-9 && continue
          xb[i, s] += lim; sb[i, t] += lim; Mr[i, s] -= lim
          if rho[i, s] > 1e-12
            capR[s] = max(0.0, capR[s] - lim * rho[i, s])
          end
          rem -= lim
          cost += lim * candc[c]
        end
        cost += ph * max(rem, 0.0)
      end
      for i2 in 1:nI, s2 in 1:T
        if y[i2, s2] && (xb[i2, s2] > 1e-9 || f[i2, s2] < 0.0)
          cost += f[i2, s2]
        end
      end
      return cost
    end
    function scoreboth(y::Matrix{Bool}, cap::Vector{Float64})
      local c1, c2
      c1 = allocp!(y, cap, 1)
      c2 = allocp!(y, cap, 2)
      return c1 <= c2 ? (c1, 1) : (c2, 2)
    end
    dlist = Vector{Vector{Int}}(undef, nI)
    lastD = zeros(Int, nI)
    for i in 1:nI
      tsl = Int[]
      for t in 1:T
        d[i, t] > 1e-9 && push!(tsl, t)
      end
      sort!(tsl; by = t -> (-phi[i, t], t))
      dlist[i] = tsl
      lastD[i] = isempty(tsl) ? 0 : maximum(tsl)
    end
    Rres = zeros(T); ucap = zeros(8); Sbuf = zeros(Int, 8)
    topM = 5
    topc = fill(Inf, topM); topn = zeros(Int, topM); topS = zeros(Int, topM, 8)
    rowbak = fill(false, max(T, 1))
    function evalItem(i::Int, ns::Int)
      local cost, need, s, uc, take
      cost = 0.0
      for k in 1:ns
        s = Sbuf[k]
        cost += f[i, s]
        ucap[k] = rho[i, s] > 1e-12 ? min(Mb[i, s], Rres[s] / rho[i, s]) : Mb[i, s]
      end
      for t in dlist[i]
        need = d[i, t]
        for k in ns:-1:1
          need <= 1e-9 && break
          s = Sbuf[k]
          s <= t || continue
          ucap[k] <= 1e-9 && continue
          uc = pc[i, s] + Hc[i, t] - Hc[i, s]
          uc < phi[i, t] - 1e-12 || continue
          take = min(need, ucap[k])
          ucap[k] -= take; need -= take
          cost += take * uc
        end
        cost += phi[i, t] * max(need, 0.0)
      end
      return cost
    end
    function recS!(ns::Int, c::Float64)
      local pos
      c < topc[topM] || return nothing
      pos = topM
      while pos > 1 && topc[pos - 1] > c
        topc[pos] = topc[pos - 1]; topn[pos] = topn[pos - 1]
        for k in 1:8
          topS[pos, k] = topS[pos - 1, k]
        end
        pos -= 1
      end
      topc[pos] = c; topn[pos] = ns
      for k in 1:8
        topS[pos, k] = k <= ns ? Sbuf[k] : 0
      end
      return nothing
    end
    function enumS!(i::Int, ns::Int, st::Int, L::Int, mk::Int)
      for s in st:L
        Sbuf[ns + 1] = s
        recS!(ns + 1, evalItem(i, ns + 1))
        if ns + 1 < mk
          enumS!(i, ns + 1, s + 1, L, mk)
        end
      end
      return nothing
    end
    function itemreopt!(Y::Matrix{Bool}, capv::Vector{Float64}, md::Int, cur::Float64, fxc::Float64, dlim::Float64)
      local imp, cnt, L, mk, bc, bq, bm, cc, m2, same
      imp = false
      for i in 1:nI
        time() > dlim && break
        L = lastD[i]
        L >= 1 || continue
        allocp!(Y, capv, md)
        for s in 1:T
          Rres[s] = capR[s] + (rho[i, s] > 1e-12 ? rho[i, s] * xb[i, s] : 0.0)
        end
        cnt = 0
        for s in 1:T
          rowbak[s] = Y[i, s]
          Y[i, s] && (cnt += 1)
        end
        mk = min(4, max(3, cnt + 1), L)
        while mk > 1 && binomial(L, mk) > 40000
          mk -= 1
        end
        fill!(topc, Inf); fill!(topn, 0)
        recS!(0, evalItem(i, 0))
        enumS!(i, 0, 1, L, mk)
        bc = cur; bq = 0; bm = md
        for q in 1:topM
          isfinite(topc[q]) || break
          for s in 1:T
            Y[i, s] = false
          end
          for k in 1:topn[q]
            Y[i, topS[q, k]] = true
          end
          same = true
          for s in 1:T
            if Y[i, s] != rowbak[s]
              same = false
              break
            end
          end
          same && continue
          cc, m2 = scoreboth(Y, capv)
          cc += fxc
          if cc < bc - 1e-6
            bc = cc; bq = q; bm = m2
          end
        end
        for s in 1:T
          Y[i, s] = rowbak[s]
        end
        if bq > 0
          for s in 1:T
            Y[i, s] = false
          end
          for k in 1:topn[bq]
            Y[i, topS[bq, k]] = true
          end
          cur = bc; md = bm; imp = true
        end
      end
      return cur, md, imp
    end
    function loads(alpha::Vector{Int})
      local capv, fxc, ok, lastpm, load, cc
      capv = zeros(T); fxc = 0.0; ok = true; lastpm = 0
      for t in 1:T
        load = 0.0
        if alpha[t] == 1
          load = acap[t]; fxc += aC[t]; lastpm = t
        elseif lastpm >= 1
          load = zcap[lastpm, t]; fxc += zC[lastpm, t]
        end
        cc = K[t] - load
        if cc < -1e-9
          ok = false
        end
        capv[t] = max(0.0, cc - 1e-6)
      end
      return capv, fxc, ok
    end
    function alphavalid(alpha::Vector{Int})
      local sm
      for (lo, hi) in wins
        sm = 0
        for t in lo:hi
          sm += alpha[t]
        end
        sm == 1 || return false
      end
      for t in 2:T
        if forbidPrev[t] && alpha[t] + alpha[t - 1] > 1
          return false
        end
      end
      return true
    end
    function alphaDP(mu::Vector{Float64}, bonus::Vector{Float64}, chk::Bool)
      local BIG, V, W, par, vcur, load0, cc, ok, bj, bvv, alpha, jj
      BIG = 1e300
      V = fill(BIG, T + 1); V[1] = 0.0
      W = fill(BIG, T + 1)
      par = zeros(Int, T, T + 1)
      for t in 1:T
        fill!(W, BIG)
        for j in 0:(t - 1)
          vcur = V[j + 1]
          vcur >= BIG && continue
          load0 = j >= 1 ? zcap[j, t] : 0.0
          if !chk || load0 <= K[t] + 1e-9
            cc = vcur + (j >= 1 ? zC[j, t] : 0.0) + mu[t] * load0
            if cc < W[j + 1]
              W[j + 1] = cc; par[t, j + 1] = j
            end
          end
          ok = !chk || acap[t] <= K[t] + 1e-9
          if ok && forbidPrev[t] && j >= 1 && j == t - 1
            ok = false
          end
          if ok
            for (lo, hi) in wins
              if lo <= t <= hi && j >= lo
                ok = false
                break
              end
            end
          end
          if ok
            cc = vcur + aC[t] + mu[t] * acap[t] - bonus[t]
            if cc < W[t + 1]
              W[t + 1] = cc; par[t, t + 1] = j
            end
          end
        end
        for (lo, hi) in wins
          if hi == t
            for nj in 0:(lo - 1)
              W[nj + 1] = BIG
            end
          end
        end
        copyto!(V, W)
      end
      bj = -1; bvv = BIG
      for j in 0:T
        if V[j + 1] < bvv
          bvv = V[j + 1]; bj = j
        end
      end
      bj < 0 && return Int[]
      alpha = zeros(Int, T)
      jj = bj
      for t in T:-1:1
        if jj == t
          alpha[t] = 1
        end
        jj = par[t, jj + 1]
      end
      return alpha
    end
    function ymat(src, thr::Float64)
      local Yc
      Yc = fill(false, nI, T)
      for i in 1:nI, t in 1:T
        if yv[i, t] > 0 && gv(src, vnames[yv[i, t]]) > thr
          Yc[i, t] = true
        end
      end
      return Yc
    end
    function buildsol(alpha::Vector{Int}, y::Matrix{Bool}, cap::Vector{Float64}, md::Int)
      local vals, stock, xx, yy, rr, lastpm
      allocp!(y, cap, md)
      vals = zeros(nV)
      for i in 1:nI
        stock = 0.0
        for t in 1:T
          xx = xb[i, t]
          yy = (xx > 1e-9 || (y[i, t] && f[i, t] < 0.0)) ? 1.0 : 0.0
          if yy == 0.0
            xx = 0.0
          end
          rr = max(0.0, d[i, t] - sb[i, t])
          stock = stock + xx + rr - d[i, t]
          if stock < 0.0
            stock = 0.0
          end
          yv[i, t] > 0 && (vals[yv[i, t]] = yy)
          xv[i, t] > 0 && (vals[xv[i, t]] = xx)
          rv[i, t] > 0 && (vals[rv[i, t]] = rr)
          Iv[i, t] > 0 && (vals[Iv[i, t]] = stock)
        end
      end
      lastpm = 0
      for t in 1:T
        av[t] > 0 && (vals[av[t]] = Float64(alpha[t]))
        if alpha[t] == 1
          lastpm = t
        elseif lastpm >= 1 && zv[lastpm, t] > 0
          vals[zv[lastpm, t]] = 1.0
        end
      end
      return vals
    end
    function rowsok(vals::Vector{Float64})
      local lhs, ids, cs, rhs, tol, vio
      for q in eachindex(rS)
        lhs = 0.0; ids = rI[q]; cs = rC[q]
        for p in eachindex(ids)
          lhs += cs[p] * vals[ids[p]]
        end
        rhs = rR[q]; tol = 1e-6 * (1.0 + abs(rhs))
        vio = rS[q] == 1 ? lhs - rhs : (rS[q] == 2 ? rhs - lhs : abs(lhs - rhs))
        vio > tol && return false
      end
      for k in 1:nV
        if 2 <= kind[k] <= 4 && vals[k] < -1e-9
          return false
        end
      end
      return true
    end
    function localsearch!(A::Vector{Int}, Y::Matrix{Bool}, dlim::Float64)
      local capv, fxc, ok, cur, md, improved, cc, m2, accepted, cap2, fx2, ok2, okr
      capv, fxc, ok = loads(A)
      cur, md = scoreboth(Y, capv)
      cur += fxc
      improved = true
      while improved && time() < dlim
        improved = false
        allocp!(Y, capv, md)
        for i in 1:nI, s in 1:T
          if Y[i, s] && xb[i, s] <= 1e-9 && f[i, s] >= 0.0
            Y[i, s] = false
          end
        end
        cur, md = scoreboth(Y, capv)
        cur += fxc
        cc, m2, okr = itemreopt!(Y, capv, md, cur, fxc, dlim)
        if okr
          cur = cc; md = m2; improved = true
        end
        for i in 1:nI, s in 1:T
          Y[i, s] || continue
          time() > dlim && break
          Y[i, s] = false
          cc, m2 = scoreboth(Y, capv)
          cc += fxc
          if cc < cur - 1e-6
            cur = cc; md = m2; improved = true
          else
            Y[i, s] = true
          end
        end
        for s in 1:T, i in 1:nI
          (Y[i, s] || capv[s] <= 1e-6) && continue
          time() > dlim && break
          Y[i, s] = true
          cc, m2 = scoreboth(Y, capv)
          cc += fxc
          if cc < cur - 1e-6
            cur = cc; md = m2; improved = true
          else
            Y[i, s] = false
          end
        end
        for i in 1:nI, s in 1:T
          Y[i, s] || continue
          time() > dlim && break
          for s2 in max(1, s - 3):min(T, s + 3)
            (s2 == s || Y[i, s2]) && continue
            Y[i, s] = false; Y[i, s2] = true
            cc, m2 = scoreboth(Y, capv)
            cc += fxc
            if cc < cur - 1e-6
              cur = cc; md = m2; improved = true
              break
            else
              Y[i, s] = true; Y[i, s2] = false
            end
          end
        end
        for a in 1:T
          time() > dlim && break
          A[a] == 1 || continue
          for b in max(1, a - 3):min(T, a + 3)
            (b == a || A[b] == 1) && continue
            A[a] = 0; A[b] = 1
            accepted = false
            if alphavalid(A)
              cap2, fx2, ok2 = loads(A)
              if ok2
                cc, m2 = scoreboth(Y, cap2)
                cc += fx2
                if cc < cur - 1e-6
                  cur = cc; md = m2; capv = cap2; fxc = fx2; improved = true; accepted = true
                end
              end
            end
            accepted && break
            A[a] = 1; A[b] = 0
          end
        end
        for a in 1:T
          time() > dlim && break
          A[a] = 1 - A[a]
          accepted = false
          if alphavalid(A)
            cap2, fx2, ok2 = loads(A)
            if ok2
              cc, m2 = scoreboth(Y, cap2)
              cc += fx2
              if cc < cur - 1e-6
                cur = cc; md = m2; capv = cap2; fxc = fx2; improved = true; accepted = true
              end
            end
          end
          if !accepted
            A[a] = 1 - A[a]
          end
        end
        if !improved
          for s in 1:T, i in 1:nI
            Y[i, s] || continue
            time() > dlim && break
            for j in 1:nI
              (j == i || Y[j, s]) && continue
              Y[i, s] = false; Y[j, s] = true
              cc, m2 = scoreboth(Y, capv)
              cc += fxc
              if cc < cur - 1e-6
                cur = cc; md = m2; improved = true
                break
              else
                Y[i, s] = true; Y[j, s] = false
              end
            end
          end
        end
      end
      return cur
    end
    rawv = get(raw_data, "variables", nothing)
    agg = get(raw_data, "aggregate_primal", nothing)
    agv = agg isa AbstractDict ? get(agg, "variables", nothing) : nothing
    agA = zeros(T); laA = zeros(T)
    for t in 1:T
      if av[t] > 0
        agA[t] = gv(agv, vnames[av[t]]); laA[t] = gv(rawv, vnames[av[t]])
      end
    end
    zmax = vec(maximum(abs.(zcap), dims = 1))
    bigb = 1e3 * (1.0 + sum(abs.(aC)) + sum(abs.(zC)) + sum(lam .* (abs.(acap) .+ zmax)))
    alist = Vector{Vector{Int}}()
    zT = zeros(T)
    for (mu, bo) in ((lam, zT), (lam, bigb .* (agA .- 0.5)), (lam, bigb .* (laA .- 0.5)), (lam .* 2.0, zT), (lam .* 0.5, zT))
      an = alphaDP(mu, bo, true)
      if !isempty(an) && alphavalid(an) && !(an in alist)
        push!(alist, an)
      end
    end
    if isempty(alist)
      an0 = alphaDP(lam, zT, false)
      push!(alist, isempty(an0) ? zeros(Int, T) : an0)
    end
    ylist = Vector{Matrix{Bool}}()
    for (src, thr) in ((agv, 0.5), (agv, 1e-6), (rawv, 0.5), (agv, 0.25))
      Yc = ymat(src, thr)
      if !(Yc in ylist)
        push!(ylist, Yc)
      end
    end
    its = get(raw_data, "iterates", nothing)
    if its isa AbstractVector && !isempty(its)
      cntm = zeros(nI, T); nit = 0
      for q in max(1, length(its) - 49):length(its)
        itq = its[q]
        itq isa AbstractDict || continue
        ivs = get(itq, "variables", nothing)
        ivs isa AbstractDict || continue
        nit += 1
        for i in 1:nI, t in 1:T
          if yv[i, t] > 0 && gv(ivs, vnames[yv[i, t]]) > 0.5
            cntm[i, t] += 1.0
          end
        end
      end
      if nit > 0
        Ycf = Matrix{Bool}(cntm ./ nit .>= 0.5)
        if !(Ycf in ylist)
          push!(ylist, Ycf)
        end
      end
    end
    bestA = alist[1]; bestY = ylist[1]; bestC = Inf
    for an2 in alist
      capA, fxA, okA = loads(an2)
      for Yc2 in ylist
        cA, mA = scoreboth(Yc2, capA)
        cA += fxA
        if cA < bestC
          bestC = cA; bestA = an2; bestY = Yc2
        end
      end
    end
    Arec = copy(bestA); Yrec = copy(bestY)
    estc = localsearch!(Arec, Yrec, tstart + 0.25 * budget)
    capF, fxF, okF = loads(Arec)
    cF, mdF = scoreboth(Yrec, capF)
    valsR = buildsol(Arec, Yrec, capF, mdF)
    selfok = rowsok(valsR)
    if !selfok
      vals2 = buildsol(Arec, fill(false, nI, T), capF, 1)
      if rowsok(vals2)
        valsR = vals2
      end
    end
    outv = Dict{String,Float64}()
    for k in 1:nV
      outv[vnames[k]] = valsR[k]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("n_alpha_cands" => length(alist), "n_y_cands" => length(ylist), "est_cost" => estc, "self_check" => selfok, "n_pm" => sum(Arec)))
  end
  return p167core(lr, raw_data, Dict{String,Float64}(), :recover, tstart, budget)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  tstart = time()
  budget = 30.0
  bv0 = get(primal_cfg, "max_runtime_sec", 30.0)
  if bv0 isa Real && bv0 > 0
    budget = Float64(bv0)
  end
  function p167core(lr, raw_data, feas, tstart::Float64, budget::Float64)
    orig = lr.original
    model = orig.model
    sgn = orig.objective_sense == :Max ? -1.0 : 1.0
    vnames = String[string(v) for v in orig.variable_names]
    nV = length(vnames)
    vidx = Dict{String,Int}()
    for k in 1:nV
      vidx[vnames[k]] = k
    end
    function pidx(nm::AbstractString, pre::String, n::Int)
      local parts, out, vv
      startswith(nm, pre) || return Int[]
      parts = split(nm[(length(pre)+1):end], "_")
      length(parts) == n || return Int[]
      out = Int[]
      for p in parts
        vv = tryparse(Int, p)
        vv === nothing && return Int[]
        push!(out, vv)
      end
      return out
    end
    function gv(src, nm::String)
      local vv
      src isa AbstractDict || return 0.0
      vv = get(src, nm, 0.0)
      return vv isa Real ? Float64(vv) : 0.0
    end
    kind = zeros(Int, nV); a1 = zeros(Int, nV); a2 = zeros(Int, nV)
    pres = (("y_", 2, 1), ("x_", 2, 2), ("I_", 2, 3), ("r_", 2, 4), ("alpha_", 1, 5), ("z_", 2, 6))
    for k in 1:nV
      for (pr, n, kd) in pres
        pv = pidx(vnames[k], pr, n)
        if !isempty(pv)
          kind[k] = kd; a1[k] = pv[1]; a2[k] = pv[end]
          break
        end
      end
    end
    nI = maximum(vcat(0, [kind[k] == 1 ? a1[k] : 0 for k in 1:nV]))
    T = maximum(vcat(0, [(kind[k] == 1 || kind[k] == 5) ? a2[k] : 0 for k in 1:nV]))
    yv = zeros(Int, nI, T); xv = zeros(Int, nI, T); Iv = zeros(Int, nI, T); rv = zeros(Int, nI, T)
    av = zeros(Int, T); zv = zeros(Int, T, T)
    for k in 1:nV
      kd = kind[k]; i1 = a1[k]; t1 = a2[k]
      if 1 <= kd <= 4
        if 1 <= i1 <= nI && 1 <= t1 <= T
          if kd == 1
            yv[i1, t1] = k
          elseif kd == 2
            xv[i1, t1] = k
          elseif kd == 3
            Iv[i1, t1] = k
          else
            rv[i1, t1] = k
          end
        end
      elseif kd == 5
        if 1 <= t1 <= T
          av[t1] = k
        end
      elseif kd == 6
        if 1 <= i1 <= T && 1 <= t1 <= T
          zv[i1, t1] = k
        end
      end
    end
    objc = zeros(nV)
    ofn = objective_function(model)
    for (vr, cf) in ofn.terms
      kk = get(vidx, name(vr), 0)
      if kk > 0
        objc[kk] += sgn * cf
      end
    end
    f = zeros(nI, T); pc = zeros(nI, T); hc = zeros(nI, T); phi = zeros(nI, T)
    aC = zeros(T); zC = zeros(T, T)
    for i in 1:nI, t in 1:T
      yv[i, t] > 0 && (f[i, t] = objc[yv[i, t]])
      xv[i, t] > 0 && (pc[i, t] = objc[xv[i, t]])
      Iv[i, t] > 0 && (hc[i, t] = objc[Iv[i, t]])
      rv[i, t] > 0 && (phi[i, t] = objc[rv[i, t]])
    end
    for t in 1:T
      av[t] > 0 && (aC[t] = objc[av[t]])
      for j in 1:T
        zv[j, t] > 0 && (zC[j, t] = objc[zv[j, t]])
      end
    end
    rI = Vector{Vector{Int}}(); rC = Vector{Vector{Float64}}(); rS = Int[]; rR = Float64[]
    d = zeros(nI, T); rub = fill(-1.0, nI, T); Mb = fill(-1.0, nI, T)
    K = fill(Inf, T); acap = zeros(T); zcap = zeros(T, T); rho = zeros(nI, T)
    wins = Tuple{Int,Int}[]; forbidPrev = fill(false, T)
    for (F, S) in list_of_constraint_types(model)
      F <: JuMP.GenericAffExpr || continue
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        fn = co.func; st = co.set
        sense = 0; rhs = 0.0
        if st isa JuMP.MOI.LessThan
          sense = 1; rhs = Float64(st.upper)
        elseif st isa JuMP.MOI.GreaterThan
          sense = 2; rhs = Float64(st.lower)
        elseif st isa JuMP.MOI.EqualTo
          sense = 3; rhs = Float64(st.value)
        else
          continue
        end
        rhs -= Float64(fn.constant)
        ids = Int[]; cs = Float64[]
        for (vr, cf) in fn.terms
          kk = get(vidx, name(vr), 0)
          if kk > 0
            push!(ids, kk); push!(cs, Float64(cf))
          end
        end
        push!(rI, ids); push!(rC, cs); push!(rS, sense); push!(rR, rhs)
        cn = name(cref)
        if startswith(cn, "cap_")
          pv = pidx(cn, "cap_", 1)
          if length(pv) == 1 && 1 <= pv[1] <= T
            tt = pv[1]
            K[tt] = rhs
            for q in eachindex(ids)
              k = ids[q]
              if kind[k] == 2 && 1 <= a1[k] <= nI && 1 <= a2[k] <= T
                rho[a1[k], a2[k]] += cs[q]
              elseif kind[k] == 5 && 1 <= a2[k] <= T
                acap[a2[k]] += cs[q]
              elseif kind[k] == 6 && 1 <= a1[k] <= T && 1 <= a2[k] <= T
                zcap[a1[k], a2[k]] += cs[q]
              end
            end
          end
        elseif startswith(cn, "bal_")
          pv = pidx(cn, "bal_", 2)
          if length(pv) == 2 && 1 <= pv[1] <= nI && 1 <= pv[2] <= T
            d[pv[1], pv[2]] = rhs
          end
        elseif startswith(cn, "setup_link_")
          pv = pidx(cn, "setup_link_", 2)
          if length(pv) == 2 && 1 <= pv[1] <= nI && 1 <= pv[2] <= T
            cy = 0.0; cx = 0.0
            for q in eachindex(ids)
              kind[ids[q]] == 1 && (cy += cs[q])
              kind[ids[q]] == 2 && (cx += cs[q])
            end
            if cx > 0 && cy < 0
              Mb[pv[1], pv[2]] = -cy / cx
            end
          end
        elseif startswith(cn, "shortage_")
          pv = pidx(cn, "shortage_", 2)
          if length(pv) == 2 && 1 <= pv[1] <= nI && 1 <= pv[2] <= T && sense == 1
            rub[pv[1], pv[2]] = rhs
          end
        elseif !isempty(ids) && all(kind[k] == 5 for k in ids)
          ts = [a2[k] for k in ids]
          unit = all(c -> abs(c - 1.0) < 1e-9, cs)
          if sense == 3 && unit && abs(rhs - 1.0) < 1e-9
            push!(wins, (minimum(ts), maximum(ts)))
          elseif sense == 1 && unit && length(ids) == 2 && abs(rhs - 1.0) < 1e-9
            lo = min(ts[1], ts[2]); hi = max(ts[1], ts[2])
            if hi == lo + 1
              forbidPrev[hi] = true
            end
          end
        end
      end
    end
    for i in 1:nI, t in 1:T
      if rub[i, t] < 0
        rub[i, t] = d[i, t]
      end
      if Mb[i, t] < 0
        Mb[i, t] = sum(max(d[i, u], 0.0) for u in t:T) + 1.0
      end
    end
    Hc = zeros(nI, T + 1)
    for i in 1:nI, t in 1:T
      Hc[i, t + 1] = Hc[i, t] + hc[i, t]
    end
    di0 = Int[]; dt0 = Int[]; dk0 = Float64[]
    for i in 1:nI, t in 1:T
      if d[i, t] > 1e-9
        push!(di0, i); push!(dt0, t); push!(dk0, phi[i, t])
      end
    end
    perm = sortperm(collect(1:length(dk0)); by = q -> (-dk0[q], dt0[q], di0[q]))
    oi = di0[perm]; ot = dt0[perm]; nD = length(oi)
    xb = zeros(nI, T); sb = zeros(nI, T); capR = zeros(T); Mr = zeros(nI, T)
    cand = zeros(Int, max(T, 1)); candc = zeros(max(T, 1))
    function allocp!(y::Matrix{Bool}, cap::Vector{Float64}, md::Int)
      local cost, i, t, rem, ph, nc, s, uc, pos, lim
      fill!(xb, 0.0); fill!(sb, 0.0)
      copyto!(capR, cap); copyto!(Mr, Mb)
      cost = 0.0
      for q in 1:nD
        i = oi[q]; t = ot[q]
        rem = d[i, t]; ph = phi[i, t]
        nc = 0
        for u in 1:t
          s = md == 1 ? (t - u + 1) : u
          y[i, s] || continue
          Mr[i, s] > 1e-9 || continue
          (rho[i, s] > 1e-12 && capR[s] <= 1e-9) && continue
          uc = pc[i, s] + Hc[i, t] - Hc[i, s]
          uc < ph - 1e-12 || continue
          nc += 1
          pos = nc
          while pos > 1 && candc[pos - 1] > uc + 1e-12
            cand[pos] = cand[pos - 1]; candc[pos] = candc[pos - 1]; pos -= 1
          end
          cand[pos] = s; candc[pos] = uc
        end
        for c in 1:nc
          rem <= 1e-9 && break
          s = cand[c]
          lim = min(rem, Mr[i, s])
          if rho[i, s] > 1e-12
            lim = min(lim, capR[s] / rho[i, s])
          end
          lim <= 1e-9 && continue
          xb[i, s] += lim; sb[i, t] += lim; Mr[i, s] -= lim
          if rho[i, s] > 1e-12
            capR[s] = max(0.0, capR[s] - lim * rho[i, s])
          end
          rem -= lim
          cost += lim * candc[c]
        end
        cost += ph * max(rem, 0.0)
      end
      for i2 in 1:nI, s2 in 1:T
        if y[i2, s2] && (xb[i2, s2] > 1e-9 || f[i2, s2] < 0.0)
          cost += f[i2, s2]
        end
      end
      return cost
    end
    function scoreboth(y::Matrix{Bool}, cap::Vector{Float64})
      local c1, c2
      c1 = allocp!(y, cap, 1)
      c2 = allocp!(y, cap, 2)
      return c1 <= c2 ? (c1, 1) : (c2, 2)
    end
    dlist = Vector{Vector{Int}}(undef, nI)
    lastD = zeros(Int, nI)
    for i in 1:nI
      tsl = Int[]
      for t in 1:T
        d[i, t] > 1e-9 && push!(tsl, t)
      end
      sort!(tsl; by = t -> (-phi[i, t], t))
      dlist[i] = tsl
      lastD[i] = isempty(tsl) ? 0 : maximum(tsl)
    end
    Rres = zeros(T); ucap = zeros(8); Sbuf = zeros(Int, 8)
    topM = 5
    topc = fill(Inf, topM); topn = zeros(Int, topM); topS = zeros(Int, topM, 8)
    rowbak = fill(false, max(T, 1))
    function evalItem(i::Int, ns::Int)
      local cost, need, s, uc, take
      cost = 0.0
      for k in 1:ns
        s = Sbuf[k]
        cost += f[i, s]
        ucap[k] = rho[i, s] > 1e-12 ? min(Mb[i, s], Rres[s] / rho[i, s]) : Mb[i, s]
      end
      for t in dlist[i]
        need = d[i, t]
        for k in ns:-1:1
          need <= 1e-9 && break
          s = Sbuf[k]
          s <= t || continue
          ucap[k] <= 1e-9 && continue
          uc = pc[i, s] + Hc[i, t] - Hc[i, s]
          uc < phi[i, t] - 1e-12 || continue
          take = min(need, ucap[k])
          ucap[k] -= take; need -= take
          cost += take * uc
        end
        cost += phi[i, t] * max(need, 0.0)
      end
      return cost
    end
    function recS!(ns::Int, c::Float64)
      local pos
      c < topc[topM] || return nothing
      pos = topM
      while pos > 1 && topc[pos - 1] > c
        topc[pos] = topc[pos - 1]; topn[pos] = topn[pos - 1]
        for k in 1:8
          topS[pos, k] = topS[pos - 1, k]
        end
        pos -= 1
      end
      topc[pos] = c; topn[pos] = ns
      for k in 1:8
        topS[pos, k] = k <= ns ? Sbuf[k] : 0
      end
      return nothing
    end
    function enumS!(i::Int, ns::Int, st::Int, L::Int, mk::Int)
      for s in st:L
        Sbuf[ns + 1] = s
        recS!(ns + 1, evalItem(i, ns + 1))
        if ns + 1 < mk
          enumS!(i, ns + 1, s + 1, L, mk)
        end
      end
      return nothing
    end
    function itemreopt!(Y::Matrix{Bool}, capv::Vector{Float64}, md::Int, cur::Float64, fxc::Float64, dlim::Float64)
      local imp, cnt, L, mk, bc, bq, bm, cc, m2, same
      imp = false
      for i in 1:nI
        time() > dlim && break
        L = lastD[i]
        L >= 1 || continue
        allocp!(Y, capv, md)
        for s in 1:T
          Rres[s] = capR[s] + (rho[i, s] > 1e-12 ? rho[i, s] * xb[i, s] : 0.0)
        end
        cnt = 0
        for s in 1:T
          rowbak[s] = Y[i, s]
          Y[i, s] && (cnt += 1)
        end
        mk = min(4, max(3, cnt + 1), L)
        while mk > 1 && binomial(L, mk) > 40000
          mk -= 1
        end
        fill!(topc, Inf); fill!(topn, 0)
        recS!(0, evalItem(i, 0))
        enumS!(i, 0, 1, L, mk)
        bc = cur; bq = 0; bm = md
        for q in 1:topM
          isfinite(topc[q]) || break
          for s in 1:T
            Y[i, s] = false
          end
          for k in 1:topn[q]
            Y[i, topS[q, k]] = true
          end
          same = true
          for s in 1:T
            if Y[i, s] != rowbak[s]
              same = false
              break
            end
          end
          same && continue
          cc, m2 = scoreboth(Y, capv)
          cc += fxc
          if cc < bc - 1e-6
            bc = cc; bq = q; bm = m2
          end
        end
        for s in 1:T
          Y[i, s] = rowbak[s]
        end
        if bq > 0
          for s in 1:T
            Y[i, s] = false
          end
          for k in 1:topn[bq]
            Y[i, topS[bq, k]] = true
          end
          cur = bc; md = bm; imp = true
        end
      end
      return cur, md, imp
    end
    function loads(alpha::Vector{Int})
      local capv, fxc, ok, lastpm, load, cc
      capv = zeros(T); fxc = 0.0; ok = true; lastpm = 0
      for t in 1:T
        load = 0.0
        if alpha[t] == 1
          load = acap[t]; fxc += aC[t]; lastpm = t
        elseif lastpm >= 1
          load = zcap[lastpm, t]; fxc += zC[lastpm, t]
        end
        cc = K[t] - load
        if cc < -1e-9
          ok = false
        end
        capv[t] = max(0.0, cc - 1e-6)
      end
      return capv, fxc, ok
    end
    function alphavalid(alpha::Vector{Int})
      local sm
      for (lo, hi) in wins
        sm = 0
        for t in lo:hi
          sm += alpha[t]
        end
        sm == 1 || return false
      end
      for t in 2:T
        if forbidPrev[t] && alpha[t] + alpha[t - 1] > 1
          return false
        end
      end
      return true
    end
    function buildsol(alpha::Vector{Int}, y::Matrix{Bool}, cap::Vector{Float64}, md::Int)
      local vals, stock, xx, yy, rr, lastpm
      allocp!(y, cap, md)
      vals = zeros(nV)
      for i in 1:nI
        stock = 0.0
        for t in 1:T
          xx = xb[i, t]
          yy = (xx > 1e-9 || (y[i, t] && f[i, t] < 0.0)) ? 1.0 : 0.0
          if yy == 0.0
            xx = 0.0
          end
          rr = max(0.0, d[i, t] - sb[i, t])
          stock = stock + xx + rr - d[i, t]
          if stock < 0.0
            stock = 0.0
          end
          yv[i, t] > 0 && (vals[yv[i, t]] = yy)
          xv[i, t] > 0 && (vals[xv[i, t]] = xx)
          rv[i, t] > 0 && (vals[rv[i, t]] = rr)
          Iv[i, t] > 0 && (vals[Iv[i, t]] = stock)
        end
      end
      lastpm = 0
      for t in 1:T
        av[t] > 0 && (vals[av[t]] = Float64(alpha[t]))
        if alpha[t] == 1
          lastpm = t
        elseif lastpm >= 1 && zv[lastpm, t] > 0
          vals[zv[lastpm, t]] = 1.0
        end
      end
      return vals
    end
    function rowsok(vals::Vector{Float64})
      local lhs, ids, cs, rhs, tol, vio
      for q in eachindex(rS)
        lhs = 0.0; ids = rI[q]; cs = rC[q]
        for p in eachindex(ids)
          lhs += cs[p] * vals[ids[p]]
        end
        rhs = rR[q]; tol = 1e-6 * (1.0 + abs(rhs))
        vio = rS[q] == 1 ? lhs - rhs : (rS[q] == 2 ? rhs - lhs : abs(lhs - rhs))
        vio > tol && return false
      end
      for k in 1:nV
        if 2 <= kind[k] <= 4 && vals[k] < -1e-9
          return false
        end
      end
      return true
    end
    function localsearch!(A::Vector{Int}, Y::Matrix{Bool}, dlim::Float64)
      local capv, fxc, ok, cur, md, improved, cc, m2, accepted, cap2, fx2, ok2, okr
      capv, fxc, ok = loads(A)
      cur, md = scoreboth(Y, capv)
      cur += fxc
      improved = true
      while improved && time() < dlim
        improved = false
        allocp!(Y, capv, md)
        for i in 1:nI, s in 1:T
          if Y[i, s] && xb[i, s] <= 1e-9 && f[i, s] >= 0.0
            Y[i, s] = false
          end
        end
        cur, md = scoreboth(Y, capv)
        cur += fxc
        cc, m2, okr = itemreopt!(Y, capv, md, cur, fxc, dlim)
        if okr
          cur = cc; md = m2; improved = true
        end
        for i in 1:nI, s in 1:T
          Y[i, s] || continue
          time() > dlim && break
          Y[i, s] = false
          cc, m2 = scoreboth(Y, capv)
          cc += fxc
          if cc < cur - 1e-6
            cur = cc; md = m2; improved = true
          else
            Y[i, s] = true
          end
        end
        for s in 1:T, i in 1:nI
          (Y[i, s] || capv[s] <= 1e-6) && continue
          time() > dlim && break
          Y[i, s] = true
          cc, m2 = scoreboth(Y, capv)
          cc += fxc
          if cc < cur - 1e-6
            cur = cc; md = m2; improved = true
          else
            Y[i, s] = false
          end
        end
        for i in 1:nI, s in 1:T
          Y[i, s] || continue
          time() > dlim && break
          for s2 in max(1, s - 3):min(T, s + 3)
            (s2 == s || Y[i, s2]) && continue
            Y[i, s] = false; Y[i, s2] = true
            cc, m2 = scoreboth(Y, capv)
            cc += fxc
            if cc < cur - 1e-6
              cur = cc; md = m2; improved = true
              break
            else
              Y[i, s] = true; Y[i, s2] = false
            end
          end
        end
        for a in 1:T
          time() > dlim && break
          A[a] == 1 || continue
          for b in max(1, a - 3):min(T, a + 3)
            (b == a || A[b] == 1) && continue
            A[a] = 0; A[b] = 1
            accepted = false
            if alphavalid(A)
              cap2, fx2, ok2 = loads(A)
              if ok2
                cc, m2 = scoreboth(Y, cap2)
                cc += fx2
                if cc < cur - 1e-6
                  cur = cc; md = m2; capv = cap2; fxc = fx2; improved = true; accepted = true
                end
              end
            end
            accepted && break
            A[a] = 1; A[b] = 0
          end
        end
        for a in 1:T
          time() > dlim && break
          A[a] = 1 - A[a]
          accepted = false
          if alphavalid(A)
            cap2, fx2, ok2 = loads(A)
            if ok2
              cc, m2 = scoreboth(Y, cap2)
              cc += fx2
              if cc < cur - 1e-6
                cur = cc; md = m2; capv = cap2; fxc = fx2; improved = true; accepted = true
              end
            end
          end
          if !accepted
            A[a] = 1 - A[a]
          end
        end
        if !improved
          for s in 1:T, i in 1:nI
            Y[i, s] || continue
            time() > dlim && break
            for j in 1:nI
              (j == i || Y[j, s]) && continue
              Y[i, s] = false; Y[j, s] = true
              cc, m2 = scoreboth(Y, capv)
              cc += fxc
              if cc < cur - 1e-6
                cur = cc; md = m2; improved = true
                break
              else
                Y[i, s] = true; Y[j, s] = false
              end
            end
          end
        end
      end
      return cur
    end
    A0 = zeros(Int, T)
    for t in 1:T
      if av[t] > 0
        A0[t] = gv(feas, vnames[av[t]]) > 0.5 ? 1 : 0
      end
    end
    Y0 = fill(false, nI, T)
    for i in 1:nI, t in 1:T
      if yv[i, t] > 0 && gv(feas, vnames[yv[i, t]]) > 0.5
        Y0[i, t] = true
      end
    end
    fobj = 0.0
    for k in 1:nV
      fobj += objc[k] * gv(feas, vnames[k])
    end
    dlim = tstart + 0.8 * budget - 0.3
    endL = tstart + 0.7 * budget - 0.3
    c0 = localsearch!(A0, Y0, tstart + 0.3 * budget)
    bA = copy(A0); bY = copy(Y0); bC = c0
    cA = copy(bA); cY = copy(bY)
    ccap, cfx, cok = loads(cA)
    cur, curm = scoreboth(cY, ccap)
    cur += cfx
    Lh = 150
    Lhist = fill(cur, Lh)
    rref = Ref{UInt64}(0x9E3779B97F4A7C15)
    function nxt(n::Int)
      local s
      s = rref[]
      s = xor(s, s << 13)
      s = xor(s, s >> 7)
      s = xor(s, s << 17)
      rref[] = s
      return Int(s % UInt64(max(n, 1))) + 1
    end
    openI = Int[]; openS = Int[]
    it = 0; lastimp = 0; nacc = 0; nrest = 0
    A2 = copy(cA)
    while time() < endL && nI > 0 && T > 0
      it += 1
      if it % 400 == 0
        allocp!(cY, ccap, curm)
        for i in 1:nI, s in 1:T
          if cY[i, s] && xb[i, s] <= 1e-9 && f[i, s] >= 0.0
            cY[i, s] = false
          end
        end
        cur, curm = scoreboth(cY, ccap)
        cur += cfx
      end
      if it - lastimp > 25000
        cA = copy(bA); cY = copy(bY)
        ccap, cfx, cok = loads(cA)
        cur, curm = scoreboth(cY, ccap)
        cur += cfx
        cc0, cm0, ok0 = itemreopt!(cY, ccap, curm, cur, cfx, endL)
        if ok0
          cur = cc0; curm = cm0
          if cur < bC - 1e-6
            bC = cur; bA = copy(cA); bY = copy(cY)
          end
        end
        fill!(Lhist, cur)
        lastimp = it; nrest += 1
      end
      empty!(openI); empty!(openS)
      for s in 1:T, i in 1:nI
        if cY[i, s]
          push!(openI, i); push!(openS, s)
        end
      end
      no = length(openI)
      mv = nxt(100)
      if no == 0
        mv = 30
      end
      ci1 = 0; cs1 = 0; ci2 = 0; cs2 = 0
      amove = false
      if mv <= 25
        q = nxt(no); ci1 = openI[q]; cs1 = openS[q]
      elseif mv <= 45
        ci1 = nxt(nI); cs1 = nxt(T)
        cY[ci1, cs1] && continue
      elseif mv <= 70
        q = nxt(no); ci1 = openI[q]; cs1 = openS[q]
        ci2 = ci1
        if nxt(5) == 1
          cs2 = nxt(T)
        else
          cs2 = cs1 + nxt(11) - 6
        end
        (cs2 < 1 || cs2 > T || cs2 == cs1) && continue
        cY[ci2, cs2] && continue
      elseif mv <= 85
        q = nxt(no); ci1 = openI[q]; cs1 = openS[q]
        ci2 = nxt(nI); cs2 = cs1
        (ci2 == ci1 || cY[ci2, cs2]) && continue
      elseif mv <= 93
        q = nxt(no); ci1 = openI[q]; cs1 = openS[q]
        ci2 = nxt(nI); cs2 = nxt(T)
        ((ci2 == ci1 && cs2 == cs1) || cY[ci2, cs2]) && continue
      else
        amove = true
      end
      cc = 0.0; m2 = 1
      cap2 = ccap; fx2 = cfx
      if amove
        copyto!(A2, cA)
        a = nxt(T)
        if A2[a] == 1 && nxt(3) != 1
          b = a + (nxt(2) == 1 ? -1 : 1) * nxt(3)
          (b < 1 || b > T) && continue
          A2[b] == 1 && continue
          A2[a] = 0; A2[b] = 1
        else
          A2[a] = 1 - A2[a]
        end
        alphavalid(A2) || continue
        cap2, fx2, ok2 = loads(A2)
        ok2 || continue
        cc, m2 = scoreboth(cY, cap2)
        cc += fx2
      else
        if mv <= 25
          cY[ci1, cs1] = false
        elseif mv <= 45
          cY[ci1, cs1] = true
        else
          cY[ci1, cs1] = false; cY[ci2, cs2] = true
        end
        cc, m2 = scoreboth(cY, ccap)
        cc += cfx
      end
      v = it % Lh + 1
      if cc <= cur + 1e-9 || cc <= Lhist[v]
        cur = cc; curm = m2; nacc += 1
        if amove
          copyto!(cA, A2); ccap = cap2; cfx = fx2
        end
      elseif !amove
        if mv <= 25
          cY[ci1, cs1] = true
        elseif mv <= 45
          cY[ci1, cs1] = false
        else
          cY[ci1, cs1] = true; cY[ci2, cs2] = false
        end
      end
      Lhist[v] = cur
      if cur < bC - 1e-6
        bC = cur; bA = copy(cA); bY = copy(cY); lastimp = it
      end
    end
    pA = copy(bA); pY = copy(bY)
    pc2 = localsearch!(pA, pY, dlim)
    if pc2 < bC - 1e-6
      bC = pc2; bA = pA; bY = pY
    end
    capF, fxF, okF = loads(bA)
    cF, mdF = scoreboth(bY, capF)
    valsI = buildsol(bA, bY, capF, mdF)
    nobj = sum(objc .* valsI)
    if okF && rowsok(valsI) && nobj < fobj - 1e-7 * max(1.0, abs(fobj))
      outv = Dict{String,Float64}()
      for k in 1:nV
        outv[vnames[k]] = valsI[k]
      end
      return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("improved" => true, "iters" => it, "accepted" => nacc, "restarts" => nrest, "obj" => nobj / sgn, "start_obj" => fobj / sgn))
    end
    return nothing
  end
  res = try
    p167core(lr, raw_data, feasible_solution, tstart, budget)
  catch
    nothing
  end
  if res isa Dict{String,Any}
    return res
  end
  outF = Dict{String,Float64}()
  for (kn, kv) in feasible_solution
    outF[string(kn)] = Float64(kv)
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => outF, "diagnostics" => Dict{String,Any}("improved" => false))
end