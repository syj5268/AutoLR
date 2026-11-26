function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t0 = time()
  budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  model = lr.original.model
  sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
  vtyp = Dict{VariableRef,Int}()
  vidx = Dict{VariableRef,NTuple{3,Int}}()
  nameinfo = Dict{String,NTuple{4,Int}}()
  mx = zeros(Int, 3)
  for vr in all_variables(model)
    nm = name(vr)
    parts = split(nm, '_')
    length(parts) < 3 && continue
    ids = Int[]
    okp = true
    for q in 2:length(parts)
      val = tryparse(Int, parts[q])
      if val === nothing || val < 0
        okp = false
        break
      end
      push!(ids, val + 1)
    end
    okp || continue
    tp = parts[1]
    tt = 0
    tup = (0, 0, 0)
    if tp == "x" && length(ids) == 3
      tt = 1
      mx[1] = max(mx[1], ids[1], ids[2]); mx[2] = max(mx[2], ids[3])
      tup = (ids[1], ids[2], ids[3])
    elseif tp == "y" && length(ids) == 2
      tt = 2
      mx[1] = max(mx[1], ids[1], ids[2])
      tup = (ids[1], ids[2], 0)
    elseif (tp == "z" || tp == "w") && length(ids) == 3
      tt = tp == "z" ? 3 : 4
      mx[1] = max(mx[1], ids[1]); mx[2] = max(mx[2], ids[2]); mx[3] = max(mx[3], ids[3])
      tup = (ids[1], ids[2], ids[3])
    end
    tt == 0 && continue
    vtyp[vr] = tt
    vidx[vr] = tup
    nameinfo[nm] = (tt, tup[1], tup[2], tup[3])
  end
  n = mx[1]; P = mx[2]; K = max(mx[3], 1)
  s = zeros(n, P, K); d = fill(Inf, n, P, K); a = zeros(n, P, K); hh = zeros(n, P, K)
  tc = zeros(n, n, P); A = fill(Inf, n); B = fill(n, n)
  objf = objective_function(model)
  for (vr, cf) in objf.terms
    tt = get(vtyp, vr, 0)
    tt == 0 && continue
    ix = vidx[vr]
    cc = sgn * cf
    if tt == 1
      tc[ix[1], ix[2], ix[3]] -= cc
    elseif tt == 3
      a[ix[1], ix[2], ix[3]] += cc
    elseif tt == 4
      hh[ix[1], ix[2], ix[3]] -= cc
    end
  end
  for (F, S) in list_of_constraint_types(model)
    if F == AffExpr
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        st = co.set
        kind = 0
        rhs = 0.0
        if hasproperty(st, :value)
          kind = 1; rhs = Float64(st.value)
        elseif hasproperty(st, :upper) && !hasproperty(st, :lower)
          kind = 2; rhs = Float64(st.upper)
        end
        kind == 0 && continue
        fn = co.func
        nx = 0; ny = 0; nz = 0; nw = 0
        wv = 0.0; wix = (0, 0, 0); zc = 0.0; zix = (0, 0, 0); xix = (0, 0, 0); yix = (0, 0, 0)
        for (vr, cf) in fn.terms
          tt = get(vtyp, vr, 0)
          if tt == 1
            nx += 1; xix = vidx[vr]
          elseif tt == 2
            ny += 1; yix = vidx[vr]
          elseif tt == 3
            nz += 1; zc = cf; zix = vidx[vr]
          elseif tt == 4
            nw += 1; wv = cf; wix = vidx[vr]
          end
        end
        if kind == 1 && nw == 1 && nz == 0 && ny == 0 && wv != 0.0
          for (vr, cf) in fn.terms
            if get(vtyp, vr, 0) == 1
              ix = vidx[vr]
              s[ix[1], ix[3], wix[3]] = -cf / wv
            end
          end
        elseif kind == 2 && nz == 1 && nx == 0 && ny == 0 && nw == 0 && zc > 0
          d[zix[1], zix[2], zix[3]] = min(d[zix[1], zix[2], zix[3]], rhs / zc)
        elseif kind == 2 && nx > 0 && ny == 0 && nz == 0 && nw == 0
          A[xix[1]] = min(A[xix[1]], rhs)
        elseif kind == 2 && ny > 0 && nx == 0 && nz == 0 && nw == 0
          B[yix[1]] = min(B[yix[1]], floor(Int, rhs + 1e-9))
        end
      end
    elseif F == VariableRef
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        st = co.set
        if hasproperty(st, :upper) && !hasproperty(st, :lower)
          vr = co.func
          if get(vtyp, vr, 0) == 3
            ix = vidx[vr]
            d[ix[1], ix[2], ix[3]] = min(d[ix[1], ix[2], ix[3]], Float64(st.upper))
          end
        end
      end
    end
  end
  Ssum = zeros(n, P)
  for ii in 1:n, pp in 1:P, kk in 1:K
    Ssum[ii, pp] += s[ii, pp, kk]
  end
  wint = [max(0, ceil(Int, Ssum[ii, pp] - 1e-9)) for ii in 1:n, pp in 1:P]
  dest = [ii for ii in 1:n, pp in 1:P]
  inb = copy(s)
  cnt = zeros(Int, n, n)
  npart = zeros(Int, n)
  load = zeros(n)
  fval = function (i::Int, p::Int, k::Int, q::Float64)
    local ai = a[i, p, k]
    return (ai > 0.0 ? ai * min(d[i, p, k], q) : 0.0) - hh[i, p, k] * q
  end
  mdelta = function (i::Int, p::Int, v::Int)
    local u = dest[i, p]
    u == v && return 0.0
    local dl = tc[i, u, p] - tc[i, v, p]
    for k in 1:K
      local sk = s[i, p, k]
      sk == 0.0 && continue
      local qu = inb[u, p, k]
      local qv = inb[v, p, k]
      dl += fval(u, p, k, qu - sk) - fval(u, p, k, qu) + fval(v, p, k, qv + sk) - fval(v, p, k, qv)
    end
    return dl
  end
  amove! = function (i::Int, p::Int, v::Int)
    local u = dest[i, p]
    u == v && return 0.0
    local dl = mdelta(i, p, v)
    for k in 1:K
      local sk = s[i, p, k]
      inb[u, p, k] -= sk
      inb[v, p, k] += sk
    end
    if u != i
      cnt[i, u] -= 1
      if cnt[i, u] == 0
        npart[i] -= 1
      end
      load[i] -= Ssum[i, p]
    end
    if v != i
      cnt[i, v] += 1
      if cnt[i, v] == 1
        npart[i] += 1
      end
      load[i] += Ssum[i, p]
    end
    dest[i, p] = v
    return dl
  end
  knap = function (vals::Vector{Float64}, wts::Vector{Int}, cap::Int)
    local m = length(vals)
    local sel = falses(m)
    local tw = 0
    local tv = 0.0
    for q in 1:m
      if vals[q] > 1e-12
        tw += wts[q]; tv += vals[q]
      end
    end
    if tw <= cap
      for q in 1:m
        sel[q] = vals[q] > 1e-12
      end
      return tv, sel
    end
    cap < 0 && return 0.0, sel
    if m * (cap + 1) <= 3000000
      local dp = zeros(cap + 1)
      local keep = falses(m, cap + 1)
      for q in 1:m
        local vq = vals[q]
        vq <= 1e-12 && continue
        local wq = wts[q]
        wq > cap && continue
        for c in cap:-1:wq
          local nv = dp[c - wq + 1] + vq
          if nv > dp[c + 1]
            dp[c + 1] = nv
            keep[q, c + 1] = true
          end
        end
      end
      local c2 = cap
      for q in m:-1:1
        if keep[q, c2 + 1]
          sel[q] = true
          c2 -= wts[q]
        end
      end
      return dp[cap + 1], sel
    else
      local ratio = [wts[q] > 0 ? vals[q] / wts[q] : Inf for q in 1:m]
      local ord = sortperm(ratio, rev=true, alg=MergeSort)
      local rmn = cap
      local tot = 0.0
      for q in ord
        if vals[q] > 1e-12 && wts[q] <= rmn
          sel[q] = true; rmn -= wts[q]; tot += vals[q]
        end
      end
      return tot, sel
    end
  end
  capof = function (i::Int)
    local r = A[i] - load[i]
    return r >= 1.0e8 ? 100000000 : max(-1, floor(Int, r + 1e-7))
  end
  stateobj = function ()
    local tot = 0.0
    for i in 1:n, p in 1:P
      tot -= tc[i, dest[i, p], p]
      for k in 1:K
        tot += fval(i, p, k, inb[i, p, k])
      end
    end
    return tot
  end
  buildvars = function ()
    local vars = Dict{String,Float64}()
    for nm0 in lr.original.variable_names
      local nm = String(nm0)
      local info = get(nameinfo, nm, (0, 0, 0, 0))
      local tt = info[1]
      if tt == 1
        vars[nm] = dest[info[2], info[4]] == info[3] ? 1.0 : 0.0
      elseif tt == 2
        vars[nm] = cnt[info[2], info[3]] > 0 ? 1.0 : 0.0
      elseif tt == 3
        local q = inb[info[2], info[3], info[4]]
        vars[nm] = a[info[2], info[3], info[4]] > 0.0 ? max(0.0, min(d[info[2], info[3], info[4]], q)) : 0.0
      elseif tt == 4
        vars[nm] = max(0.0, inb[info[2], info[3], info[4]])
      else
        vars[nm] = 0.0
      end
    end
    return vars
  end
  pi_ = Int[]; pj_ = Int[]; pv_ = Float64[]
  vals0 = zeros(P); wts0 = zeros(Int, P)
  for ii in 1:n
    B[ii] <= 0 && continue
    time() - t0 > 0.3 * budget && break
    for jj in 1:n
      jj == ii && continue
      for pp in 1:P
        if Ssum[ii, pp] > 0.0
          vals0[pp] = mdelta(ii, pp, jj); wts0[pp] = wint[ii, pp]
        else
          vals0[pp] = 0.0; wts0[pp] = 0
        end
      end
      vv, _ = knap(vals0, wts0, capof(ii))
      if vv > 1e-9
        push!(pi_, ii); push!(pj_, jj); push!(pv_, vv)
      end
    end
  end
  order = sortperm(pv_, rev=true, alg=MergeSort)
  nmoves = 0
  cand = Int[]
  for oi in order
    ii = pi_[oi]; jj = pj_[oi]
    npart[ii] >= B[ii] && continue
    cnt[ii, jj] > 0 && continue
    empty!(cand)
    for pp in 1:P
      if dest[ii, pp] == ii && Ssum[ii, pp] > 0.0
        push!(cand, pp)
      end
    end
    isempty(cand) && continue
    cv = Float64[mdelta(ii, pp, jj) for pp in cand]
    cw = Int[wint[ii, pp] for pp in cand]
    vv, sel = knap(cv, cw, capof(ii))
    vv <= 1e-9 && continue
    applied = Int[]
    for q in eachindex(cand)
      if sel[q]
        amove!(ii, cand[q], jj); push!(applied, cand[q])
      end
    end
    if load[ii] > A[ii] + 1e-7 || npart[ii] > B[ii]
      for pp in applied
        amove!(ii, pp, ii)
      end
    else
      nmoves += length(applied)
    end
  end
  vars = buildvars()
  return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("n_pairs_positive" => length(pv_), "n_moves" => nmoves, "obj_est" => stateobj()))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t0 = time()
  budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  deadline = t0 + max(0.05, 0.905 * budget - 0.5)
  pdeadline = t0 + max(0.1, 0.95 * budget - 0.6)
  fallback = Dict{String,Float64}()
  for (kk, vv) in feasible_solution
    fallback[string(kk)] = Float64(vv)
  end
  model = lr.original.model
  sgn = lr.original.objective_sense == :Min ? -1.0 : 1.0
  vtyp = Dict{VariableRef,Int}()
  vidx = Dict{VariableRef,NTuple{3,Int}}()
  nameinfo = Dict{String,NTuple{4,Int}}()
  mx = zeros(Int, 3)
  for vr in all_variables(model)
    nm = name(vr)
    parts = split(nm, '_')
    length(parts) < 3 && continue
    ids = Int[]
    okp = true
    for q in 2:length(parts)
      val = tryparse(Int, parts[q])
      if val === nothing || val < 0
        okp = false
        break
      end
      push!(ids, val + 1)
    end
    okp || continue
    tp = parts[1]
    tt = 0
    tup = (0, 0, 0)
    if tp == "x" && length(ids) == 3
      tt = 1
      mx[1] = max(mx[1], ids[1], ids[2]); mx[2] = max(mx[2], ids[3])
      tup = (ids[1], ids[2], ids[3])
    elseif tp == "y" && length(ids) == 2
      tt = 2
      mx[1] = max(mx[1], ids[1], ids[2])
      tup = (ids[1], ids[2], 0)
    elseif (tp == "z" || tp == "w") && length(ids) == 3
      tt = tp == "z" ? 3 : 4
      mx[1] = max(mx[1], ids[1]); mx[2] = max(mx[2], ids[2]); mx[3] = max(mx[3], ids[3])
      tup = (ids[1], ids[2], ids[3])
    end
    tt == 0 && continue
    vtyp[vr] = tt
    vidx[vr] = tup
    nameinfo[nm] = (tt, tup[1], tup[2], tup[3])
  end
  n = mx[1]; P = mx[2]; K = max(mx[3], 1)
  if n < 2 || P < 1
    return Dict{String,Any}("method" => "agent_generated", "variables" => fallback, "diagnostics" => Dict{String,Any}("note" => "trivial"))
  end
  s = zeros(n, P, K); d = fill(Inf, n, P, K); a = zeros(n, P, K); hh = zeros(n, P, K)
  tc = zeros(n, n, P); A = fill(Inf, n); B = fill(n, n)
  objf = objective_function(model)
  for (vr, cf) in objf.terms
    tt = get(vtyp, vr, 0)
    tt == 0 && continue
    ix = vidx[vr]
    cc = sgn * cf
    if tt == 1
      tc[ix[1], ix[2], ix[3]] -= cc
    elseif tt == 3
      a[ix[1], ix[2], ix[3]] += cc
    elseif tt == 4
      hh[ix[1], ix[2], ix[3]] -= cc
    end
  end
  for (F, S) in list_of_constraint_types(model)
    if F == AffExpr
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        st = co.set
        kind = 0
        rhs = 0.0
        if hasproperty(st, :value)
          kind = 1; rhs = Float64(st.value)
        elseif hasproperty(st, :upper) && !hasproperty(st, :lower)
          kind = 2; rhs = Float64(st.upper)
        end
        kind == 0 && continue
        fn = co.func
        nx = 0; ny = 0; nz = 0; nw = 0
        wv = 0.0; wix = (0, 0, 0); zc = 0.0; zix = (0, 0, 0); xix = (0, 0, 0); yix = (0, 0, 0)
        for (vr, cf) in fn.terms
          tt = get(vtyp, vr, 0)
          if tt == 1
            nx += 1; xix = vidx[vr]
          elseif tt == 2
            ny += 1; yix = vidx[vr]
          elseif tt == 3
            nz += 1; zc = cf; zix = vidx[vr]
          elseif tt == 4
            nw += 1; wv = cf; wix = vidx[vr]
          end
        end
        if kind == 1 && nw == 1 && nz == 0 && ny == 0 && wv != 0.0
          for (vr, cf) in fn.terms
            if get(vtyp, vr, 0) == 1
              ix = vidx[vr]
              s[ix[1], ix[3], wix[3]] = -cf / wv
            end
          end
        elseif kind == 2 && nz == 1 && nx == 0 && ny == 0 && nw == 0 && zc > 0
          d[zix[1], zix[2], zix[3]] = min(d[zix[1], zix[2], zix[3]], rhs / zc)
        elseif kind == 2 && nx > 0 && ny == 0 && nz == 0 && nw == 0
          A[xix[1]] = min(A[xix[1]], rhs)
        elseif kind == 2 && ny > 0 && nx == 0 && nz == 0 && nw == 0
          B[yix[1]] = min(B[yix[1]], floor(Int, rhs + 1e-9))
        end
      end
    elseif F == VariableRef
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        st = co.set
        if hasproperty(st, :upper) && !hasproperty(st, :lower)
          vr = co.func
          if get(vtyp, vr, 0) == 3
            ix = vidx[vr]
            d[ix[1], ix[2], ix[3]] = min(d[ix[1], ix[2], ix[3]], Float64(st.upper))
          end
        end
      end
    end
  end
  Ssum = zeros(n, P)
  for ii in 1:n, pp in 1:P, kk in 1:K
    Ssum[ii, pp] += s[ii, pp, kk]
  end
  dest = [ii for ii in 1:n, pp in 1:P]
  for (nm, info) in nameinfo
    if info[1] == 1 && get(fallback, nm, 0.0) > 0.5
      dest[info[2], info[4]] = info[3]
    end
  end
  inb = zeros(n, P, K)
  cnt = zeros(Int, n, n)
  npart = zeros(Int, n)
  load = zeros(n)
  rebuild! = function ()
    fill!(inb, 0.0); fill!(cnt, 0); fill!(npart, 0); fill!(load, 0.0)
    for i in 1:n, p in 1:P
      local v = dest[i, p]
      for k in 1:K
        inb[v, p, k] += s[i, p, k]
      end
      if v != i
        cnt[i, v] += 1
        if cnt[i, v] == 1
          npart[i] += 1
        end
        load[i] += Ssum[i, p]
      end
    end
    return nothing
  end
  fval = function (i::Int, p::Int, k::Int, q::Float64)
    local ai = a[i, p, k]
    return (ai > 0.0 ? ai * min(d[i, p, k], q) : 0.0) - hh[i, p, k] * q
  end
  mdelta = function (i::Int, p::Int, v::Int)
    local u = dest[i, p]
    u == v && return 0.0
    local dl = tc[i, u, p] - tc[i, v, p]
    for k in 1:K
      local sk = s[i, p, k]
      sk == 0.0 && continue
      local qu = inb[u, p, k]
      local qv = inb[v, p, k]
      dl += fval(u, p, k, qu - sk) - fval(u, p, k, qu) + fval(v, p, k, qv + sk) - fval(v, p, k, qv)
    end
    return dl
  end
  amove! = function (i::Int, p::Int, v::Int)
    local u = dest[i, p]
    u == v && return 0.0
    local dl = mdelta(i, p, v)
    for k in 1:K
      local sk = s[i, p, k]
      inb[u, p, k] -= sk
      inb[v, p, k] += sk
    end
    if u != i
      cnt[i, u] -= 1
      if cnt[i, u] == 0
        npart[i] -= 1
      end
      load[i] -= Ssum[i, p]
    end
    if v != i
      cnt[i, v] += 1
      if cnt[i, v] == 1
        npart[i] += 1
      end
      load[i] += Ssum[i, p]
    end
    dest[i, p] = v
    return dl
  end
  stateobj = function ()
    local tot = 0.0
    for i in 1:n, p in 1:P
      tot -= tc[i, dest[i, p], p]
      for k in 1:K
        tot += fval(i, p, k, inb[i, p, k])
      end
    end
    return tot
  end
  buildvars = function ()
    local vars = Dict{String,Float64}()
    for nm0 in lr.original.variable_names
      local nm = String(nm0)
      local info = get(nameinfo, nm, (0, 0, 0, 0))
      local tt = info[1]
      if tt == 1
        vars[nm] = dest[info[2], info[4]] == info[3] ? 1.0 : 0.0
      elseif tt == 2
        vars[nm] = cnt[info[2], info[3]] > 0 ? 1.0 : 0.0
      elseif tt == 3
        local q = inb[info[2], info[3], info[4]]
        vars[nm] = a[info[2], info[3], info[4]] > 0.0 ? max(0.0, min(d[info[2], info[3], info[4]], q)) : 0.0
      elseif tt == 4
        vars[nm] = max(0.0, inb[info[2], info[3], info[4]])
      else
        vars[nm] = get(fallback, nm, 0.0)
      end
    end
    return vars
  end
  fillship! = function (buf::Vector{Int}, i::Int)
    empty!(buf)
    for p in 1:P
      if dest[i, p] != i
        push!(buf, p)
      end
    end
    return length(buf)
  end
  fillkept! = function (buf::Vector{Int}, i::Int)
    empty!(buf)
    for p in 1:P
      if dest[i, p] == i && Ssum[i, p] > 0.0
        push!(buf, p)
      end
    end
    return length(buf)
  end
  fillto! = function (buf::Vector{Int}, i::Int, u::Int)
    empty!(buf)
    for p in 1:P
      if dest[i, p] == u
        push!(buf, p)
      end
    end
    return length(buf)
  end
  jI = Int[]; jP = Int[]; jU = Int[]
  jmove! = function (i::Int, p::Int, v::Int)
    push!(jI, i); push!(jP, p); push!(jU, dest[i, p])
    return amove!(i, p, v)
  end
  rng = UInt64[0x2545F4914F6CDD1D]
  nextu = function ()
    rng[1] = rng[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
    return rng[1]
  end
  rint = function (m::Int)
    return Int((nextu() >> 33) % UInt64(m)) + 1
  end
  rfl = function ()
    return Float64(nextu() >> 11) / 9007199254740992.0
  end
  rebuild!()
  initok = true
  for ii in 1:n
    if load[ii] > A[ii] + 1e-6 || npart[ii] > B[ii]
      initok = false
    end
  end
  if !initok
    return Dict{String,Any}("method" => "agent_generated", "variables" => fallback, "diagnostics" => Dict{String,Any}("note" => "input_state_mismatch"))
  end
  objIn = 0.0
  for (vr, cf) in objf.terms
    objIn += sgn * cf * get(fallback, name(vr), 0.0)
  end
  wint = [max(0, ceil(Int, Ssum[ii, pp] - 1e-9)) for ii in 1:n, pp in 1:P]
  capi = zeros(Int, n)
  for ii in 1:n
    twi = 0
    for pp in 1:P
      twi += wint[ii, pp]
    end
    capi[ii] = A[ii] >= twi ? twi : max(-1, floor(Int, A[ii] + 1e-7))
  end
  capmax = max(0, maximum(capi))
  dpb = zeros(capmax + 1)
  keepb = falses(P, capmax + 1)
  kvals = zeros(P); kw = zeros(Int, P); ksel = falses(P)
  obuf = zeros(Int, P); rbuf = zeros(P)
  knapdp = function (cap::Int)
    fill!(ksel, false)
    local tw = 0
    local tv = 0.0
    for q in 1:P
      if kvals[q] > 1e-12
        tw += kw[q]; tv += kvals[q]
      end
    end
    if tw <= cap
      for q in 1:P
        ksel[q] = kvals[q] > 1e-12
      end
      return tv
    end
    cap < 0 && return 0.0
    local cc = min(cap, capmax)
    for c in 1:(cc + 1)
      dpb[c] = 0.0
    end
    for q in 1:P
      for c in 1:(cc + 1)
        keepb[q, c] = false
      end
      local vq = kvals[q]
      vq <= 1e-12 && continue
      local wq = kw[q]
      wq > cc && continue
      for c in cc:-1:wq
        local nv = dpb[c - wq + 1] + vq
        if nv > dpb[c + 1]
          dpb[c + 1] = nv
          keepb[q, c + 1] = true
        end
      end
    end
    local c2 = cc
    for q in P:-1:1
      if keepb[q, c2 + 1]
        ksel[q] = true
        c2 -= kw[q]
      end
    end
    return dpb[cc + 1]
  end
  refill! = function (i::Int, v::Int, exact::Bool)
    local dl = 0.0
    for p in 1:P
      if dest[i, p] != i
        dl += jmove!(i, p, i)
      end
    end
    for p in 1:P
      kw[p] = wint[i, p]
      kvals[p] = Ssum[i, p] > 0.0 ? mdelta(i, p, v) : 0.0
    end
    if exact
      knapdp(capi[i])
      for p in 1:P
        if ksel[p]
          dl += jmove!(i, p, v)
        end
      end
    else
      local m = 0
      for p in 1:P
        kvals[p] > 1e-12 || continue
        local rt = kw[p] > 0 ? kvals[p] / kw[p] : Inf
        m += 1
        local pos = m
        while pos > 1 && rbuf[pos - 1] < rt
          rbuf[pos] = rbuf[pos - 1]; obuf[pos] = obuf[pos - 1]; pos -= 1
        end
        rbuf[pos] = rt; obuf[pos] = p
      end
      local remc = capi[i]
      for t in 1:m
        local pq = obuf[t]
        if kw[pq] <= remc
          dl += jmove!(i, pq, v)
          remc -= kw[pq]
        end
      end
    end
    return dl
  end
  bestresp! = function (i::Int)
    B[i] <= 0 && return 0.0
    empty!(jI); empty!(jP); empty!(jU)
    local dlh = 0.0
    for p in 1:P
      if dest[i, p] != i
        dlh += jmove!(i, p, i)
      end
    end
    local curval = -dlh
    local bestv = 0
    local bv = 0.0
    for p in 1:P
      kw[p] = wint[i, p]
    end
    for v in 1:n
      v == i && continue
      for p in 1:P
        kvals[p] = Ssum[i, p] > 0.0 ? mdelta(i, p, v) : 0.0
      end
      local val = knapdp(capi[i])
      if val > bv + 1e-12
        bv = val; bestv = v
      end
    end
    if bv > curval + 1e-9
      if bestv > 0
        for p in 1:P
          kvals[p] = Ssum[i, p] > 0.0 ? mdelta(i, p, bestv) : 0.0
        end
        knapdp(capi[i])
        for p in 1:P
          if ksel[p]
            amove!(i, p, bestv)
          end
        end
      end
      return dlh + bv
    end
    for t in length(jI):-1:1
      amove!(jI[t], jP[t], jU[t])
    end
    return 0.0
  end
  L = min(n - 1, 8)
  cl = zeros(Int, n, max(L, 1))
  scv = zeros(n)
  for i0 in 1:n
    for v0 in 1:n
      if v0 == i0
        scv[v0] = -Inf
        continue
      end
      tot0 = 0.0
      for p0 in 1:P
        Ssum[i0, p0] <= 0.0 && continue
        dl0 = tc[i0, i0, p0] - tc[i0, v0, p0]
        for k0 in 1:K
          sk0 = s[i0, p0, k0]
          sk0 == 0.0 && continue
          qv0 = s[v0, p0, k0]
          dl0 += fval(i0, p0, k0, 0.0) - fval(i0, p0, k0, sk0) + fval(v0, p0, k0, qv0 + sk0) - fval(v0, p0, k0, qv0)
        end
        if dl0 > 0.0
          tot0 += dl0
        end
      end
      scv[v0] = tot0
    end
    ordv = sortperm(scv, rev=true, alg=MergeSort)
    for t0i in 1:L
      cl[i0, t0i] = ordv[t0i]
    end
  end
  shbuf = Int[]
  pickv = function (i::Int)
    if L > 0 && rfl() < 0.65
      return cl[i, rint(L)]
    end
    local vq = rint(n - 1)
    if vq >= i
      vq += 1
    end
    return vq
  end
  pickpart = function (i::Int)
    if npart[i] > 0 && (npart[i] >= B[i] || rfl() < 0.8)
      local lnq = fillship!(shbuf, i)
      return dest[i, shbuf[rint(lnq)]]
    end
    return pickv(i)
  end
  samp = 0.0
  ns = 0
  for t in 1:600
    i = rint(n); p = rint(P)
    Ssum[i, p] <= 0.0 && continue
    v = i
    if dest[i, p] == i
      v = rint(n - 1)
      if v >= i
        v += 1
      end
    end
    dl = abs(mdelta(i, p, v))
    if dl > 1e-9
      samp += dl; ns += 1
    end
  end
  avg = ns > 0 ? samp / ns : 1.0
  T0 = 0.3 * avg
  Tend = 0.003 * avg
  shipped = Int[]; kept = Int[]; moved1 = Int[]; moved2 = Int[]; tch = Int[]; cand2 = Int[]
  cur = 0.0
  best = 0.0
  bestDest = copy(dest)
  T = T0
  tstart = time()
  span = max(1e-3, deadline - tstart)
  iter = 0
  while true
    iter += 1
    if (iter & 255) == 0
      tn = time()
      tn >= deadline && break
      fr = (tn - tstart) / span
      T = T0 * (Tend / T0)^fr
    end
    empty!(jI); empty!(jP); empty!(jU); empty!(tch)
    mt = rint(100)
    dl = 0.0
    if mt <= 26
      i = rint(n); p = rint(P)
      Ssum[i, p] <= 0.0 && continue
      if dest[i, p] != i
        dl += jmove!(i, p, i)
      else
        B[i] <= 0 && continue
        v = pickpart(i)
        dl += jmove!(i, p, v)
      end
      push!(tch, i)
    elseif mt <= 37
      i = rint(n)
      npart[i] == 0 && continue
      ln = fillship!(shipped, i)
      u = dest[i, shipped[rint(ln)]]
      v = pickv(i)
      v == u && continue
      fillto!(moved1, i, u)
      for p in moved1
        dl += jmove!(i, p, v)
      end
      for p in moved1
        if mdelta(i, p, i) > 1e-12
          dl += jmove!(i, p, i)
        end
      end
      push!(tch, i)
    elseif mt <= 52
      i = rint(n)
      npart[i] == 0 && continue
      ln = fillship!(shipped, i)
      lk = fillkept!(kept, i)
      lk == 0 && continue
      p1 = shipped[rint(ln)]; p2 = kept[rint(lk)]
      u = dest[i, p1]
      dl += jmove!(i, p1, i)
      dl += jmove!(i, p2, u)
      push!(tch, i)
    elseif mt <= 61
      i1 = rint(n)
      npart[i1] == 0 && continue
      i2 = rint(n - 1)
      if i2 >= i1
        i2 += 1
      end
      npart[i2] == 0 && continue
      l1 = fillship!(shipped, i1)
      u1 = dest[i1, shipped[rint(l1)]]
      l2 = fillship!(kept, i2)
      u2 = dest[i2, kept[rint(l2)]]
      (u1 == u2 || u2 == i1 || u1 == i2) && continue
      fillto!(moved1, i1, u1)
      fillto!(moved2, i2, u2)
      for p in moved1
        dl += jmove!(i1, p, u2)
      end
      for p in moved2
        dl += jmove!(i2, p, u1)
      end
      push!(tch, i1); push!(tch, i2)
    elseif mt <= 77
      i = rint(n); p = rint(P)
      Ssum[i, p] <= 0.0 && continue
      ci = i
      clen = 0
      while true
        jn = 0
        if dest[ci, p] != ci
          jn = dest[ci, p]
          dl += jmove!(ci, p, ci)
        else
          B[ci] <= 0 && break
          vv = pickpart(ci)
          dl += jmove!(ci, p, vv)
          jn = vv
        end
        push!(tch, ci)
        clen += 1
        clen >= 4 && break
        (jn == 0 || Ssum[jn, p] <= 0.0 || (jn in tch)) && break
        if clen >= 2 && rfl() < 0.5
          break
        end
        ci = jn
      end
      isempty(tch) && continue
    elseif mt <= 86
      i1 = rint(n)
      npart[i1] == 0 && continue
      ln = fillship!(shipped, i1)
      p = shipped[rint(ln)]
      v = dest[i1, p]
      empty!(cand2)
      for q2 in 1:n
        (q2 == i1 || q2 == v) && continue
        B[q2] <= 0 && continue
        dest[q2, p] == q2 || continue
        Ssum[q2, p] > 0.0 || continue
        (cnt[q2, v] > 0 || npart[q2] < B[q2]) || continue
        push!(cand2, q2)
      end
      isempty(cand2) && continue
      i2 = cand2[rint(length(cand2))]
      dl += jmove!(i1, p, i1)
      dl += jmove!(i2, p, v)
      push!(tch, i1); push!(tch, i2)
    else
      i = rint(n)
      B[i] <= 0 && continue
      v = 0
      if npart[i] > 0 && rfl() < 0.3
        ln = fillship!(shipped, i)
        v = dest[i, shipped[rint(ln)]]
      else
        v = pickv(i)
      end
      dl += refill!(i, v, mt >= 99)
      push!(tch, i)
    end
    ok = true
    for tq in tch
      if load[tq] > A[tq] + 1e-7 || npart[tq] > B[tq]
        ok = false
        break
      end
    end
    acc = ok && (dl >= 0.0 || (T > 0.0 && rfl() < exp(dl / T)))
    if acc
      cur += dl
      if cur > best + 1e-9
        best = cur
        copyto!(bestDest, dest)
      end
    else
      for t in length(jI):-1:1
        amove!(jI[t], jP[t], jU[t])
      end
    end
  end
  copyto!(dest, bestDest)
  rebuild!()
  nbr = 0
  npass = 0
  while time() < pdeadline && npass < 100
    npass += 1
    impr = false
    for i in 1:n
      time() >= pdeadline && break
      g = bestresp!(i)
      if g > 1e-9
        impr = true
        nbr += 1
      end
    end
    for i in 1:n, p in 1:P
      Ssum[i, p] <= 0.0 && continue
      if dest[i, p] != i
        if mdelta(i, p, i) > 1e-9
          amove!(i, p, i)
          impr = true
        end
      else
        fillship!(shipped, i)
        for q in shipped
          u = dest[i, q]
          if load[i] + Ssum[i, p] <= A[i] + 1e-7 && mdelta(i, p, u) > 1e-9
            amove!(i, p, u)
            impr = true
            break
          end
        end
      end
    end
    impr || break
  end
  feasok = true
  for ii in 1:n
    if load[ii] > A[ii] + 1e-7 || npart[ii] > B[ii]
      feasok = false
    end
  end
  fobj = stateobj()
  if feasok && fobj > objIn + 1e-7
    vars = buildvars()
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("iters" => iter, "gain" => fobj - objIn, "br_moves" => nbr))
  end
  return Dict{String,Any}("method" => "agent_generated", "variables" => fallback, "diagnostics" => Dict{String,Any}("iters" => iter, "gain" => 0.0))
end