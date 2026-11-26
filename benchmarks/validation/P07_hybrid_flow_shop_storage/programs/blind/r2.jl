function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t0 = time()
  budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  model = lr.original.model
  vnames = [String(sx) for sx in lr.original.variable_names]
  nv = length(vnames)
  vidx = Dict{String,Int}()
  for j in 1:nv
    vidx[vnames[j]] = j
  end
  kind = zeros(Int, nv); a1 = zeros(Int, nv); a2 = zeros(Int, nv)
  n0 = 0; nb0 = 0; T0 = 0
  for j in 1:nv
    parts = split(vnames[j], '_')
    if length(parts) == 3 && (parts[1] == "x" || parts[1] == "y" || parts[1] == "z")
      u = tryparse(Int, parts[2]); v = tryparse(Int, parts[3])
      (u === nothing || v === nothing) && continue
      (u < 1 || v < 0) && continue
      kind[j] = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : 3)
      a1[j] = u; a2[j] = v
      if kind[j] == 1
        n0 = max(n0, u)
      else
        nb0 = max(nb0, u)
      end
      T0 = max(T0, v + 1)
    elseif length(parts) == 2 && parts[1] == "Tard"
      u = tryparse(Int, parts[2])
      (u === nothing || u < 1) && continue
      kind[j] = 4; a1[j] = u; nb0 = max(nb0, u)
    end
  end
  NN = n0; NB = nb0; TT = T0
  xidx = zeros(Int, NN, TT); yidx = zeros(Int, NB, TT); zidx = zeros(Int, NB, TT); tidx = zeros(Int, NB)
  for j in 1:nv
    if kind[j] == 1
      xidx[a1[j], a2[j]+1] = j
    elseif kind[j] == 2
      yidx[a1[j], a2[j]+1] = j
    elseif kind[j] == 3
      zidx[a1[j], a2[j]+1] = j
    elseif kind[j] == 4
      tidx[a1[j]] = j
    end
  end
  vref = Dict{VariableRef,Int}()
  for v in all_variables(model)
    j = get(vidx, name(v), 0)
    if j > 0
      vref[v] = j
    end
  end
  rows_idx = Vector{Vector{Int}}(); rows_cf = Vector{Vector{Float64}}(); rows_lo = Float64[]; rows_hi = Float64[]
  p = zeros(Int, NN); pcnt = zeros(Int, NN); Nk = [Int[] for _ in 1:NB]
  rcnt = zeros(Int, NB); c14lo = fill(NaN, NB); bb = zeros(Float64, NB); w = zeros(Float64, NB)
  m1v = 1; m2v = 1; omv = Inf
  for (F, S) in list_of_constraint_types(model)
    F == AffExpr || continue
    for cref in all_constraints(model, F, S)
      co = constraint_object(cref)
      f = co.func; st = co.set
      lo = -Inf; hi = Inf
      if st isa MOI.LessThan
        hi = Float64(st.upper)
      elseif st isa MOI.GreaterThan
        lo = Float64(st.lower)
      elseif st isa MOI.EqualTo
        lo = Float64(st.value); hi = lo
      elseif st isa MOI.Interval
        lo = Float64(st.lower); hi = Float64(st.upper)
      else
        continue
      end
      lo -= f.constant; hi -= f.constant
      ids = Int[]; cfs = Float64[]; okr = true
      for (v, c) in f.terms
        j = get(vref, v, 0)
        if j == 0
          okr = false
        else
          push!(ids, j); push!(cfs, Float64(c))
        end
      end
      if okr
        push!(rows_idx, ids); push!(rows_cf, cfs); push!(rows_lo, lo); push!(rows_hi, hi)
      end
      parts = split(name(cref), '_')
      tag = parts[1]
      if tag == "c7"
        m1v = round(Int, hi)
        for q in eachindex(ids)
          j = ids[q]
          if kind[j] == 1 && a2[j] == 0 && cfs[q] != 0
            pcnt[a1[j]] += 1
          end
        end
      elseif tag == "c12"
        m2v = round(Int, hi)
        for q in eachindex(ids)
          j = ids[q]
          if kind[j] == 2 && a2[j] == 0 && cfs[q] != 0
            rcnt[a1[j]] += 1
          end
        end
      elseif tag == "c11"
        omv = hi
        for q in eachindex(ids)
          j = ids[q]
          if kind[j] == 3 && cfs[q] != 0
            bb[a1[j]] = cfs[q]
          end
        end
      elseif tag == "c10" && length(parts) == 3
        kk = tryparse(Int, parts[2]); ii = tryparse(Int, parts[3])
        if kk !== nothing && ii !== nothing && 1 <= kk <= NB && 1 <= ii <= NN
          p[ii] = round(Int, lo); push!(Nk[kk], ii)
        end
      elseif tag == "c14" && length(parts) == 2
        kk = tryparse(Int, parts[2])
        if kk !== nothing && 1 <= kk <= NB
          c14lo[kk] = lo
        end
      end
    end
  end
  for i in 1:NN
    if p[i] <= 0
      p[i] = max(pcnt[i], 1)
    end
  end
  rho = [max(rcnt[k], 1) for k in 1:NB]
  dd = [isnan(c14lo[k]) ? 0.0 : rho[k] - c14lo[k] for k in 1:NB]
  for (v, c) in objective_function(model).terms
    j = get(vref, v, 0)
    if j > 0 && kind[j] == 4
      w[a1[j]] = Float64(c)
    end
  end
  for k in 1:NB
    Nk[k] = sort(unique(Nk[k]))
  end
  M1 = m1v; M2 = m2v; OM = omv
  jobbatch = zeros(Int, NN)
  for k in 1:NB
    for i in Nk[k]
      if jobbatch[i] == 0
        jobbatch[i] = k
      end
    end
  end
  base_jobs = [Int[] for _ in 1:NB]
  for k in 1:NB
    for i in Nk[k]
      if jobbatch[i] == k
        push!(base_jobs[k], i)
      end
    end
  end
  free_jobs = [i for i in 1:NN if jobbatch[i] == 0]
  use1 = zeros(Int, TT); use2 = zeros(Int, TT); stor = zeros(Float64, TT)
  S1 = fill(-1, NN); Y = fill(-1, NB)
  function find2(kb::Int, y0::Int, ymx::Int)
    yc = y0
    while yc <= ymx
      blk = -1
      for tq in yc:min(yc + rho[kb] - 1, TT - 1)
        if use2[tq+1] >= M2
          blk = tq; break
        end
      end
      blk < 0 && return yc
      yc = blk + 1
    end
    return -1
  end
  function place1(ij::Int, Lq::Int, tlim::Int)
    pjb = p[ij]; tc = Lq
    while tc + pjb <= tlim
      blk = -1
      for tq in tc:(tc + pjb - 1)
        if use1[tq+1] >= M1
          blk = tq; break
        end
      end
      blk < 0 && return tc
      tc = blk + 1
    end
    return -1
  end
  function decode!(border::Vector{Int}, jord::Vector{Vector{Int}}, seq::Bool)::Float64
    fill!(use1, 0); fill!(use2, 0); fill!(stor, 0.0); fill!(S1, -1); fill!(Y, -1)
    prev_end = 0
    for k in border
      jobsb = jord[k]
      if isempty(jobsb)
        yyb = find2(k, seq ? min(prev_end, TT) : 0, TT - 1)
        yyb < 0 && return Inf
        for tq in yyb:min(yyb + rho[k] - 1, TT - 1)
          use2[tq+1] += 1
        end
        Y[k] = yyb; prev_end = yyb + rho[k]
        continue
      end
      Lb = seq ? prev_end : 0
      while true
        Lb > TT - 1 && return Inf
        for i in jobsb
          stb = place1(i, Lb, TT - 1)
          stb < 0 && return Inf
          S1[i] = stb
          for tq in stb:(stb + p[i] - 1)
            use1[tq+1] += 1
          end
        end
        sb = TT; Cb = 0
        for i in jobsb
          sb = min(sb, S1[i]); Cb = max(Cb, S1[i] + p[i])
        end
        tdb = -1
        for tq in sb:(TT - 1)
          if stor[tq+1] + bb[k] > OM + 1e-7
            tdb = tq; break
          end
        end
        yyb = -1
        if tdb < 0 || tdb > Cb + rho[k] - 1
          ymaxb = tdb < 0 ? TT - 1 : min(TT - 1, tdb - rho[k])
          yyb = find2(k, Cb, ymaxb)
        end
        if yyb < 0
          tdb < 0 && return Inf
          for i in jobsb
            for tq in S1[i]:(S1[i] + p[i] - 1)
              use1[tq+1] -= 1
            end
            S1[i] = -1
          end
          Lb = tdb + 1
          continue
        end
        for tq in yyb:min(yyb + rho[k] - 1, TT - 1)
          use2[tq+1] += 1
        end
        for tq in sb:min(yyb + rho[k] - 1, TT - 1)
          stor[tq+1] += bb[k]
        end
        Y[k] = yyb; prev_end = yyb + rho[k]
        break
      end
    end
    for i in free_jobs
      stb = place1(i, 0, TT)
      stb < 0 && return Inf
      S1[i] = stb
      for tq in stb:(stb + p[i] - 1)
        use1[tq+1] += 1
      end
    end
    objd = 0.0
    for k in 1:NB
      Y[k] < 0 && return Inf
      objd += w[k] * max(0.0, Y[k] + rho[k] - dd[k])
    end
    return objd
  end
  function build_vals()
    bv = zeros(Float64, nv)
    for i in 1:NN
      if S1[i] >= 0 && xidx[i, S1[i]+1] > 0
        bv[xidx[i, S1[i]+1]] = 1.0
      end
    end
    for k in 1:NB
      if Y[k] >= 0
        if yidx[k, Y[k]+1] > 0
          bv[yidx[k, Y[k]+1]] = 1.0
        end
        if tidx[k] > 0
          bv[tidx[k]] = max(0.0, Y[k] + rho[k] - dd[k])
        end
      end
      sz = TT
      for i in Nk[k]
        if S1[i] >= 0
          sz = min(sz, S1[i])
        end
      end
      for tq in sz:(TT - 1)
        if zidx[k, tq+1] > 0
          bv[zidx[k, tq+1]] = 1.0
        end
      end
    end
    return bv
  end
  function check_rows(bv::Vector{Float64})
    for r in eachindex(rows_idx)
      idr = rows_idx[r]; cfr = rows_cf[r]; acc = 0.0
      for q in eachindex(idr)
        acc += cfr[q] * bv[idr[q]]
      end
      (acc < rows_lo[r] - 1e-6 || acc > rows_hi[r] + 1e-6) && return false
    end
    return true
  end
  function mk_out(bv::Vector{Float64}, diag::Dict{String,Any})
    dv = Dict{String,Float64}()
    for j in 1:nv
      dv[vnames[j]] = bv[j]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => dv, "diagnostics" => diag)
  end
  function rule_orders()
    sumP = zeros(Float64, NB)
    for kq in 1:NB
      for iq in Nk[kq]
        sumP[kq] += p[iq]
      end
    end
    procv = [sumP[kq] / max(M1, 1) + rho[kq] for kq in 1:NB]
    wp = [max(w[kq], 1e-6) for kq in 1:NB]
    keyl = Vector{Vector{Float64}}()
    push!(keyl, copy(dd))
    push!(keyl, procv ./ wp)
    push!(keyl, dd ./ wp)
    push!(keyl, dd .- procv)
    push!(keyl, (dd .- procv) ./ wp)
    push!(keyl, dd .- rho)
    push!(keyl, copy(sumP))
    push!(keyl, (dd .- rho) ./ wp)
    rl = Vector{Vector{Int}}()
    for kv in keyl
      ov = sortperm(kv)
      (ov in rl) || push!(rl, ov)
    end
    pbar = NB > 0 ? sum(procv) / NB : 1.0
    for Kq in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
      remq = collect(1:NB); ov = Int[]; tcur = 0.0
      while !isempty(remq)
        bi = 1; bvv = -Inf
        for q in eachindex(remq)
          kq = remq[q]
          vq = wp[kq] / max(procv[kq], 1e-6) * exp(-max(dd[kq] - procv[kq] - tcur, 0.0) / (Kq * max(pbar, 1e-6)))
          if vq > bvv
            bvv = vq; bi = q
          end
        end
        kq = remq[bi]; push!(ov, kq); deleteat!(remq, bi)
        tcur += max(sumP[kq] / max(M1, 1), rho[kq] / max(M2, 1))
      end
      (ov in rl) || push!(rl, ov)
    end
    return rl
  end
  function job_orders(rule::Int)
    jo = Vector{Vector{Int}}(undef, NB)
    for kq in 1:NB
      jo[kq] = rule == 1 ? sort(base_jobs[kq], by = iq -> (-p[iq], iq)) : sort(base_jobs[kq], by = iq -> (p[iq], iq))
    end
    return jo
  end
  ords = rule_orders()
  cands = Tuple{Float64,Int,Int,Bool}[]
  for oi in eachindex(ords), jr in 1:2, sq in (false, true)
    push!(cands, (decode!(ords[oi], job_orders(jr), sq), oi, jr, sq))
  end
  sort!(cands)
  for cnd in cands
    cnd[1] == Inf && break
    time() - t0 > 0.9 * budget && break
    decode!(ords[cnd[2]], job_orders(cnd[3]), cnd[4])
    vv = build_vals()
    if check_rows(vv)
      return mk_out(vv, Dict{String,Any}("obj" => cnd[1], "rule" => cnd[2], "jobrule" => cnd[3], "seq" => cnd[4], "n_rules" => length(ords)))
    end
  end
  fb = zeros(Float64, nv)
  for i in 1:NN
    if TT > 0 && xidx[i, 1] > 0
      fb[xidx[i, 1]] = 1.0
    end
  end
  for k in 1:NB
    if TT > 0 && yidx[k, 1] > 0
      fb[yidx[k, 1]] = 1.0
    end
  end
  return mk_out(fb, Dict{String,Any}("fallback" => true))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t0 = time()
  budget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
  model = lr.original.model
  vnames = [String(sx) for sx in lr.original.variable_names]
  nv = length(vnames)
  vidx = Dict{String,Int}()
  for j in 1:nv
    vidx[vnames[j]] = j
  end
  kind = zeros(Int, nv); a1 = zeros(Int, nv); a2 = zeros(Int, nv)
  n0 = 0; nb0 = 0; T0 = 0
  for j in 1:nv
    parts = split(vnames[j], '_')
    if length(parts) == 3 && (parts[1] == "x" || parts[1] == "y" || parts[1] == "z")
      u = tryparse(Int, parts[2]); v = tryparse(Int, parts[3])
      (u === nothing || v === nothing) && continue
      (u < 1 || v < 0) && continue
      kind[j] = parts[1] == "x" ? 1 : (parts[1] == "y" ? 2 : 3)
      a1[j] = u; a2[j] = v
      if kind[j] == 1
        n0 = max(n0, u)
      else
        nb0 = max(nb0, u)
      end
      T0 = max(T0, v + 1)
    elseif length(parts) == 2 && parts[1] == "Tard"
      u = tryparse(Int, parts[2])
      (u === nothing || u < 1) && continue
      kind[j] = 4; a1[j] = u; nb0 = max(nb0, u)
    end
  end
  NN = n0; NB = nb0; TT = T0
  xidx = zeros(Int, NN, TT); yidx = zeros(Int, NB, TT); zidx = zeros(Int, NB, TT); tidx = zeros(Int, NB)
  for j in 1:nv
    if kind[j] == 1
      xidx[a1[j], a2[j]+1] = j
    elseif kind[j] == 2
      yidx[a1[j], a2[j]+1] = j
    elseif kind[j] == 3
      zidx[a1[j], a2[j]+1] = j
    elseif kind[j] == 4
      tidx[a1[j]] = j
    end
  end
  vref = Dict{VariableRef,Int}()
  for v in all_variables(model)
    j = get(vidx, name(v), 0)
    if j > 0
      vref[v] = j
    end
  end
  rows_idx = Vector{Vector{Int}}(); rows_cf = Vector{Vector{Float64}}(); rows_lo = Float64[]; rows_hi = Float64[]
  p = zeros(Int, NN); pcnt = zeros(Int, NN); Nk = [Int[] for _ in 1:NB]
  rcnt = zeros(Int, NB); c14lo = fill(NaN, NB); bb = zeros(Float64, NB); w = zeros(Float64, NB)
  m1v = 1; m2v = 1; omv = Inf
  for (F, S) in list_of_constraint_types(model)
    F == AffExpr || continue
    for cref in all_constraints(model, F, S)
      co = constraint_object(cref)
      f = co.func; st = co.set
      lo = -Inf; hi = Inf
      if st isa MOI.LessThan
        hi = Float64(st.upper)
      elseif st isa MOI.GreaterThan
        lo = Float64(st.lower)
      elseif st isa MOI.EqualTo
        lo = Float64(st.value); hi = lo
      elseif st isa MOI.Interval
        lo = Float64(st.lower); hi = Float64(st.upper)
      else
        continue
      end
      lo -= f.constant; hi -= f.constant
      ids = Int[]; cfs = Float64[]; okr = true
      for (v, c) in f.terms
        j = get(vref, v, 0)
        if j == 0
          okr = false
        else
          push!(ids, j); push!(cfs, Float64(c))
        end
      end
      if okr
        push!(rows_idx, ids); push!(rows_cf, cfs); push!(rows_lo, lo); push!(rows_hi, hi)
      end
      parts = split(name(cref), '_')
      tag = parts[1]
      if tag == "c7"
        m1v = round(Int, hi)
        for q in eachindex(ids)
          j = ids[q]
          if kind[j] == 1 && a2[j] == 0 && cfs[q] != 0
            pcnt[a1[j]] += 1
          end
        end
      elseif tag == "c12"
        m2v = round(Int, hi)
        for q in eachindex(ids)
          j = ids[q]
          if kind[j] == 2 && a2[j] == 0 && cfs[q] != 0
            rcnt[a1[j]] += 1
          end
        end
      elseif tag == "c11"
        omv = hi
        for q in eachindex(ids)
          j = ids[q]
          if kind[j] == 3 && cfs[q] != 0
            bb[a1[j]] = cfs[q]
          end
        end
      elseif tag == "c10" && length(parts) == 3
        kk = tryparse(Int, parts[2]); ii = tryparse(Int, parts[3])
        if kk !== nothing && ii !== nothing && 1 <= kk <= NB && 1 <= ii <= NN
          p[ii] = round(Int, lo); push!(Nk[kk], ii)
        end
      elseif tag == "c14" && length(parts) == 2
        kk = tryparse(Int, parts[2])
        if kk !== nothing && 1 <= kk <= NB
          c14lo[kk] = lo
        end
      end
    end
  end
  for i in 1:NN
    if p[i] <= 0
      p[i] = max(pcnt[i], 1)
    end
  end
  rho = [max(rcnt[k], 1) for k in 1:NB]
  dd = [isnan(c14lo[k]) ? 0.0 : rho[k] - c14lo[k] for k in 1:NB]
  for (v, c) in objective_function(model).terms
    j = get(vref, v, 0)
    if j > 0 && kind[j] == 4
      w[a1[j]] = Float64(c)
    end
  end
  for k in 1:NB
    Nk[k] = sort(unique(Nk[k]))
  end
  M1 = m1v; M2 = m2v; OM = omv
  jobbatch = zeros(Int, NN)
  for k in 1:NB
    for i in Nk[k]
      if jobbatch[i] == 0
        jobbatch[i] = k
      end
    end
  end
  base_jobs = [Int[] for _ in 1:NB]
  for k in 1:NB
    for i in Nk[k]
      if jobbatch[i] == k
        push!(base_jobs[k], i)
      end
    end
  end
  free_jobs = [i for i in 1:NN if jobbatch[i] == 0]
  use1 = zeros(Int, TT); use2 = zeros(Int, TT); stor = zeros(Float64, TT)
  S1 = fill(-1, NN); Y = fill(-1, NB)
  function find2(kb::Int, y0::Int, ymx::Int)
    yc = y0
    while yc <= ymx
      blk = -1
      for tq in yc:min(yc + rho[kb] - 1, TT - 1)
        if use2[tq+1] >= M2
          blk = tq; break
        end
      end
      blk < 0 && return yc
      yc = blk + 1
    end
    return -1
  end
  function place1(ij::Int, Lq::Int, tlim::Int)
    pjb = p[ij]; tc = Lq
    while tc + pjb <= tlim
      blk = -1
      for tq in tc:(tc + pjb - 1)
        if use1[tq+1] >= M1
          blk = tq; break
        end
      end
      blk < 0 && return tc
      tc = blk + 1
    end
    return -1
  end
  function decode!(border::Vector{Int}, jord::Vector{Vector{Int}}, seq::Bool)::Float64
    fill!(use1, 0); fill!(use2, 0); fill!(stor, 0.0); fill!(S1, -1); fill!(Y, -1)
    prev_end = 0
    for k in border
      jobsb = jord[k]
      if isempty(jobsb)
        yyb = find2(k, seq ? min(prev_end, TT) : 0, TT - 1)
        yyb < 0 && return Inf
        for tq in yyb:min(yyb + rho[k] - 1, TT - 1)
          use2[tq+1] += 1
        end
        Y[k] = yyb; prev_end = yyb + rho[k]
        continue
      end
      Lb = seq ? prev_end : 0
      while true
        Lb > TT - 1 && return Inf
        for i in jobsb
          stb = place1(i, Lb, TT - 1)
          stb < 0 && return Inf
          S1[i] = stb
          for tq in stb:(stb + p[i] - 1)
            use1[tq+1] += 1
          end
        end
        sb = TT; Cb = 0
        for i in jobsb
          sb = min(sb, S1[i]); Cb = max(Cb, S1[i] + p[i])
        end
        tdb = -1
        for tq in sb:(TT - 1)
          if stor[tq+1] + bb[k] > OM + 1e-7
            tdb = tq; break
          end
        end
        yyb = -1
        if tdb < 0 || tdb > Cb + rho[k] - 1
          ymaxb = tdb < 0 ? TT - 1 : min(TT - 1, tdb - rho[k])
          yyb = find2(k, Cb, ymaxb)
        end
        if yyb < 0
          tdb < 0 && return Inf
          for i in jobsb
            for tq in S1[i]:(S1[i] + p[i] - 1)
              use1[tq+1] -= 1
            end
            S1[i] = -1
          end
          Lb = tdb + 1
          continue
        end
        for tq in yyb:min(yyb + rho[k] - 1, TT - 1)
          use2[tq+1] += 1
        end
        for tq in sb:min(yyb + rho[k] - 1, TT - 1)
          stor[tq+1] += bb[k]
        end
        Y[k] = yyb; prev_end = yyb + rho[k]
        break
      end
    end
    for i in free_jobs
      stb = place1(i, 0, TT)
      stb < 0 && return Inf
      S1[i] = stb
      for tq in stb:(stb + p[i] - 1)
        use1[tq+1] += 1
      end
    end
    objd = 0.0
    for k in 1:NB
      Y[k] < 0 && return Inf
      objd += w[k] * max(0.0, Y[k] + rho[k] - dd[k])
    end
    return objd
  end
  function build_vals()
    bv = zeros(Float64, nv)
    for i in 1:NN
      if S1[i] >= 0 && xidx[i, S1[i]+1] > 0
        bv[xidx[i, S1[i]+1]] = 1.0
      end
    end
    for k in 1:NB
      if Y[k] >= 0
        if yidx[k, Y[k]+1] > 0
          bv[yidx[k, Y[k]+1]] = 1.0
        end
        if tidx[k] > 0
          bv[tidx[k]] = max(0.0, Y[k] + rho[k] - dd[k])
        end
      end
      sz = TT
      for i in Nk[k]
        if S1[i] >= 0
          sz = min(sz, S1[i])
        end
      end
      for tq in sz:(TT - 1)
        if zidx[k, tq+1] > 0
          bv[zidx[k, tq+1]] = 1.0
        end
      end
    end
    return bv
  end
  function check_rows(bv::Vector{Float64})
    for r in eachindex(rows_idx)
      idr = rows_idx[r]; cfr = rows_cf[r]; acc = 0.0
      for q in eachindex(idr)
        acc += cfr[q] * bv[idr[q]]
      end
      (acc < rows_lo[r] - 1e-6 || acc > rows_hi[r] + 1e-6) && return false
    end
    return true
  end
  function mk_out(bv::Vector{Float64}, diag::Dict{String,Any})
    dv = Dict{String,Float64}()
    for j in 1:nv
      dv[vnames[j]] = bv[j]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => dv, "diagnostics" => diag)
  end
  function rule_orders()
    sumP = zeros(Float64, NB)
    for kq in 1:NB
      for iq in Nk[kq]
        sumP[kq] += p[iq]
      end
    end
    procv = [sumP[kq] / max(M1, 1) + rho[kq] for kq in 1:NB]
    wp = [max(w[kq], 1e-6) for kq in 1:NB]
    keyl = Vector{Vector{Float64}}()
    push!(keyl, copy(dd))
    push!(keyl, procv ./ wp)
    push!(keyl, dd ./ wp)
    push!(keyl, dd .- procv)
    push!(keyl, (dd .- procv) ./ wp)
    push!(keyl, dd .- rho)
    push!(keyl, copy(sumP))
    push!(keyl, (dd .- rho) ./ wp)
    rl = Vector{Vector{Int}}()
    for kv in keyl
      ov = sortperm(kv)
      (ov in rl) || push!(rl, ov)
    end
    pbar = NB > 0 ? sum(procv) / NB : 1.0
    for Kq in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
      remq = collect(1:NB); ov = Int[]; tcur = 0.0
      while !isempty(remq)
        bi = 1; bvv = -Inf
        for q in eachindex(remq)
          kq = remq[q]
          vq = wp[kq] / max(procv[kq], 1e-6) * exp(-max(dd[kq] - procv[kq] - tcur, 0.0) / (Kq * max(pbar, 1e-6)))
          if vq > bvv
            bvv = vq; bi = q
          end
        end
        kq = remq[bi]; push!(ov, kq); deleteat!(remq, bi)
        tcur += max(sumP[kq] / max(M1, 1), rho[kq] / max(M2, 1))
      end
      (ov in rl) || push!(rl, ov)
    end
    return rl
  end
  function job_orders(rule::Int)
    jo = Vector{Vector{Int}}(undef, NB)
    for kq in 1:NB
      jo[kq] = rule == 1 ? sort(base_jobs[kq], by = iq -> (-p[iq], iq)) : sort(base_jobs[kq], by = iq -> (p[iq], iq))
    end
    return jo
  end
  function keys_from(bord::Vector{Int}, jordx::Vector{Vector{Int}})
    bkx = zeros(Float64, NB); jkx = zeros(Float64, NN)
    for q in eachindex(bord)
      bkx[bord[q]] = Float64(q)
    end
    for kq in 1:NB
      jl = jordx[kq]
      for q in eachindex(jl)
        jkx[jl[q]] = Float64(q)
      end
    end
    return bkx, jkx
  end
  function keys_decode(bkx::Vector{Float64}, jkx::Vector{Float64})
    bo = sortperm(bkx)
    jo = Vector{Vector{Int}}(undef, NB)
    for kq in 1:NB
      bj = base_jobs[kq]
      jo[kq] = bj[sortperm(jkx[bj])]
    end
    return decode!(bo, jo, false)
  end
  fv = zeros(Float64, nv)
  for j in 1:nv
    fv[j] = Float64(get(feasible_solution, vnames[j], 0.0))
  end
  of = objective_function(model)
  inc = Float64(of.constant)
  for (v, c) in of.terms
    j = get(vref, v, 0)
    if j > 0
      inc += c * fv[j]
    end
  end
  if inc <= 1e-9 || NB == 0 || TT == 0
    return mk_out(fv, Dict{String,Any}("improved" => false, "incumbent" => inc))
  end
  S1f = zeros(Int, NN); Yf = zeros(Int, NB)
  for i in 1:NN
    for tq in 0:(TT - 1)
      if xidx[i, tq+1] > 0 && fv[xidx[i, tq+1]] > 0.5
        S1f[i] = tq
      end
    end
  end
  for k in 1:NB
    for tq in 0:(TT - 1)
      if yidx[k, tq+1] > 0 && fv[yidx[k, tq+1]] > 0.5
        Yf[k] = tq
      end
    end
  end
  border_f = sortperm(Yf)
  jord_f = [sort(base_jobs[kq], by = iq -> (S1f[iq], iq)) for kq in 1:NB]
  bk0, jk0 = keys_from(border_f, jord_f)
  ob0 = keys_decode(bk0, jk0)
  ords = rule_orders()
  for oi in eachindex(ords), jr in 1:2
    bkc, jkc = keys_from(ords[oi], job_orders(jr))
    obc = keys_decode(bkc, jkc)
    if obc < ob0
      bk0 = bkc; jk0 = jkc; ob0 = obc
    end
  end
  deadline = t0 + max(0.05, 0.85 * budget - 0.25)
  best_obj = inc; best_vals = zeros(Float64, 0); have_best = false
  bestb = copy(bk0); bestj = copy(jk0); bestkobj = ob0
  if ob0 < inc - 1e-9
    keys_decode(bk0, jk0)
    vv0 = build_vals()
    if check_rows(vv0)
      best_obj = ob0; best_vals = vv0; have_best = true
    end
  end
  cur_b = copy(bk0); cur_j = copy(jk0); cur = ob0
  Tz = 0.05 * max(inc, 1.0)
  multi = [kq for kq in 1:NB if length(base_jobs[kq]) >= 2]
  rs = Ref(UInt64(0x2545F4914F6CDD1D))
  function nextu()
    rs[] = rs[] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
    return Float64(rs[] >> 11) / 9007199254740992.0
  end
  randi(mq::Int) = min(mq, 1 + floor(Int, nextu() * mq))
  gauss() = (nextu() + nextu() + nextu() - 1.5) * 2.0
  iter = 0; last_imp = 0; nacc = 0
  canmove = NB >= 2 || !isempty(multi)
  while canmove && time() < deadline
    iter += 1
    frac = clamp((time() - t0) / max(deadline - t0, 1e-6), 0.0, 1.0)
    temp = Tz * 0.001^frac
    nbk = copy(cur_b); njk = copy(cur_j)
    r = nextu()
    if NB >= 2 && (isempty(multi) || r < 0.6)
      if nextu() < 0.5
        a = randi(NB); b2 = randi(NB - 1)
        if b2 >= a
          b2 += 1
        end
        nbk[a], nbk[b2] = nbk[b2], nbk[a]
      else
        a = randi(NB)
        nbk[a] += 1.5 * gauss()
      end
    else
      kq = multi[randi(length(multi))]; jb = base_jobs[kq]
      if nextu() < 0.6
        a = randi(length(jb)); b2 = randi(length(jb) - 1)
        if b2 >= a
          b2 += 1
        end
        ia = jb[a]; ib = jb[b2]
        njk[ia], njk[ib] = njk[ib], njk[ia]
      else
        ia = jb[randi(length(jb))]
        njk[ia] += 2.0 * gauss()
      end
    end
    val = keys_decode(nbk, njk)
    if val < Inf
      if val <= cur || nextu() < exp(-(val - cur) / temp)
        cur_b = nbk; cur_j = njk; cur = val; nacc += 1
        if val < best_obj - 1e-9
          vv = build_vals()
          if check_rows(vv)
            best_obj = val; best_vals = vv; have_best = true
            bestb = copy(nbk); bestj = copy(njk); bestkobj = val; last_imp = iter
          end
        elseif val < bestkobj - 1e-9
          bestb = copy(nbk); bestj = copy(njk); bestkobj = val; last_imp = iter
        end
      end
    end
    if iter - last_imp > 4000
      cur_b = copy(bestb); cur_j = copy(bestj); cur = bestkobj
      last_imp = iter
    end
  end
  diag = Dict{String,Any}("improved" => have_best, "incumbent" => inc, "best" => best_obj, "iters" => iter, "accepted" => nacc)
  if have_best
    return mk_out(best_vals, diag)
  end
  return mk_out(fv, diag)
end