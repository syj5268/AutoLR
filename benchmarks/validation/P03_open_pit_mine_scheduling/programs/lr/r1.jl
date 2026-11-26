function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t_start = time()
  budget = 30.0
  mb = get(primal_cfg, "max_runtime_sec", 30.0)
  if mb isa Number && isfinite(Float64(mb)) && Float64(mb) > 0
    budget = Float64(mb)
  end
  hard_deadline = t_start + 0.4 * budget
  function parse_lr(lrm)
    orig = lrm.original
    model = orig.model
    vnames = [String(v) for v in orig.variable_names]
    nv = length(vnames)
    name2idx = Dict{String,Int}()
    for i in 1:nv
      name2idx[vnames[i]] = i
    end
    vb = zeros(Int, nv); vt = zeros(Int, nv)
    Nb = 0; T = 0
    for i in 1:nv
      parts = split(vnames[i], '_')
      if length(parts) >= 3
        b = tryparse(Int, parts[end-1]); t = tryparse(Int, parts[end])
        if b !== nothing && t !== nothing && b >= 0 && t >= 1
          vb[i] = b + 1; vt[i] = t
          Nb = max(Nb, b + 1); T = max(T, t)
        end
      end
    end
    vid = zeros(Int, Nb, T)
    for i in 1:nv
      if vb[i] > 0
        vid[vb[i], vt[i]] = i
      end
    end
    objc = zeros(nv)
    of = objective_function(model)
    if of isa AffExpr
      for (v, c) in of.terms
        j = get(name2idx, name(v), 0)
        if j > 0
          objc[j] += Float64(c)
        end
      end
    end
    sgn = orig.objective_sense == :Min ? -1.0 : 1.0
    NVm = zeros(Nb, T)
    for i in 1:nv
      if vb[i] > 0
        NVm[vb[i], vt[i]] = sgn * objc[i]
      end
    end
    rows_idx = Vector{Vector{Int}}(); rows_coef = Vector{Vector{Float64}}()
    rows_rhs = Float64[]; rows_sense = Symbol[]; rows_name = String[]
    for (F, S) in list_of_constraint_types(model)
      F == VariableRef && continue
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        f = co.func
        f isa AffExpr || continue
        st = co.set
        idxs = Int[]; cfs = Float64[]
        for (v, c) in f.terms
          j = get(name2idx, name(v), 0)
          j == 0 && continue
          push!(idxs, j); push!(cfs, Float64(c))
        end
        cst = Float64(f.constant)
        nm = String(name(cref))
        hasU = hasproperty(st, :upper); hasL = hasproperty(st, :lower)
        if hasU
          push!(rows_idx, idxs); push!(rows_coef, cfs); push!(rows_rhs, Float64(st.upper) - cst); push!(rows_sense, :leq); push!(rows_name, nm)
        end
        if hasL
          push!(rows_idx, idxs); push!(rows_coef, cfs); push!(rows_rhs, Float64(st.lower) - cst); push!(rows_sense, :geq); push!(rows_name, nm)
        end
        if !hasU && !hasL && hasproperty(st, :value)
          push!(rows_idx, idxs); push!(rows_coef, cfs); push!(rows_rhs, Float64(st.value) - cst); push!(rows_sense, :eq); push!(rows_name, nm)
        end
      end
    end
    A2 = zeros(Nb, T); A3 = zeros(Nb, T); A5 = zeros(Nb, T); A6 = zeros(Nb, T)
    R2 = fill(Inf, T); R3 = fill(-Inf, T); R5 = fill(Inf, T); R6 = fill(Inf, T)
    predsets = [Set{Int}() for _ in 1:Nb]
    rowdict = Dict{String,Int}()
    for r in eachindex(rows_idx)
      nm = rows_name[r]
      haskey(rowdict, nm) || (rowdict[nm] = r)
      idxs = rows_idx[r]; cfs = rows_coef[r]
      isempty(idxs) && continue
      sg = rows_sense[r]
      is2 = startswith(nm, "c2_"); is3 = startswith(nm, "c3_"); is5 = startswith(nm, "c5_"); is6 = startswith(nm, "c6_")
      if is2 || is3 || is5 || is6
        sg == :eq && continue
        f = is3 ? (sg == :geq ? 1.0 : -1.0) : (sg == :leq ? 1.0 : -1.0)
        t = vt[idxs[1]]
        t == 0 && continue
        A = is2 ? A2 : (is5 ? A5 : (is3 ? A3 : A6))
        for k in eachindex(idxs)
          j = idxs[k]
          if vb[j] > 0
            A[vb[j], vt[j]] += f * cfs[k]
          end
        end
        if is2
          R2[t] = f * rows_rhs[r]
        elseif is5
          R5[t] = f * rows_rhs[r]
        elseif is3
          R3[t] = f * rows_rhs[r]
        else
          R6[t] = f * rows_rhs[r]
        end
      elseif startswith(nm, "c7_")
        lb = 0
        for k in eachindex(idxs)
          if cfs[k] > 0 && vb[idxs[k]] > 0
            lb = vb[idxs[k]]
          end
        end
        lb == 0 && continue
        for k in eachindex(idxs)
          j = idxs[k]
          if cfs[k] < 0 && vb[j] > 0 && vb[j] != lb
            push!(predsets[lb], vb[j])
          end
        end
      end
    end
    preds = [sort!(collect(s)) for s in predsets]
    succs = [Int[] for _ in 1:Nb]
    for b in 1:Nb
      for p in preds[b]
        push!(succs[p], b)
      end
    end
    return (vnames=vnames, nv=nv, vb=vb, vt=vt, vid=vid, Nb=Nb, T=T, NVm=NVm, rows_idx=rows_idx, rows_coef=rows_coef, rows_rhs=rows_rhs, rows_sense=rows_sense, rowdict=rowdict, A2=A2, A3=A3, A5=A5, A6=A6, R2=R2, R3=R3, R5=R5, R6=R6, preds=preds, succs=succs)
  end
  function feas_check(P, xv)
    for r in eachindex(P.rows_idx)
      idx = P.rows_idx[r]; cf = P.rows_coef[r]
      s = 0.0
      for k in eachindex(idx)
        s += cf[k] * xv[idx[k]]
      end
      rh = P.rows_rhs[r]; sg = P.rows_sense[r]
      tl = 1e-6 * max(1.0, abs(rh))
      if sg == :leq
        s > rh + tl && return false
      elseif sg == :geq
        s < rh - tl && return false
      else
        abs(s - rh) > tl && return false
      end
    end
    return true
  end
  P = parse_lr(lr)
  nv = P.nv; Nb = P.Nb; T = P.T; vb = P.vb; vt = P.vt; vid = P.vid; NVm = P.NVm
  A2 = P.A2; A3 = P.A3; A5 = P.A5; A6 = P.A6; R2 = P.R2; R3 = P.R3; R5 = P.R5; R6 = P.R6
  preds = P.preds; succs = P.succs
  tol = 1e-7
  zero_sol = Dict{String,Float64}(P.vnames[i] => 0.0 for i in 1:nv)
  if Nb == 0 || T == 0
    return Dict{String,Any}("method" => "agent_generated", "variables" => zero_sol, "diagnostics" => Dict{String,Any}("note" => "unparsed"))
  end
  Slag = copy(NVm)
  nused = 0
  duals = get(raw_data, "dual_variables", nothing)
  relaxed = lr.relaxed_data
  if duals isa AbstractVector
    for i in 1:min(length(duals), length(relaxed))
      dv = duals[i]
      dv isa Number || continue
      lam = Float64(dv)
      (lam == 0.0 || !isfinite(lam)) && continue
      r = get(P.rowdict, string(relaxed[i].name), 0)
      r == 0 && continue
      nused += 1
      sg = P.rows_sense[r]; idx = P.rows_idx[r]; cf = P.rows_coef[r]
      for k in eachindex(idx)
        j = idx[k]
        vb[j] == 0 && continue
        adj = sg == :geq ? abs(lam) * cf[k] : (sg == :leq ? -abs(lam) * cf[k] : -lam * cf[k])
        Slag[vb[j], vt[j]] += adj
      end
    end
  end
  xd = nothing
  ap = get(raw_data, "aggregate_primal", nothing)
  if ap isa AbstractDict && haskey(ap, "variables") && ap["variables"] isa AbstractDict
    xd = ap["variables"]
  elseif haskey(raw_data, "variables") && raw_data["variables"] isa AbstractDict
    xd = raw_data["variables"]
  end
  XB = zeros(Nb, T)
  if xd !== nothing
    for i in 1:nv
      vb[i] == 0 && continue
      v = get(xd, P.vnames[i], nothing)
      if v isa Number && isfinite(Float64(v))
        XB[vb[i], vt[i]] = clamp(Float64(v), 0.0, 1.0)
      end
    end
  end
  Ks = 0.0; Kn = 0
  for b in 1:Nb
    m = maximum(NVm[b, :])
    if m > 0
      Ks += m; Kn += 1
    end
  end
  K = Kn > 0 ? Ks / Kn : 1.0
  function wt(b, t)
    r5 = (isfinite(R5[t]) && R5[t] > 1e-9) ? max(A5[b, t], 0.0) / R5[t] : 0.0
    r6 = (isfinite(R6[t]) && R6[t] > 1e-9) ? max(A6[b, t], 0.0) / R6[t] : 0.0
    return 1e-3 + max(r5, r6)
  end
  function tox(per)
    xv = zeros(nv)
    for b in 1:Nb
      if per[b] > 0 && vid[b, per[b]] > 0
        xv[vid[b, per[b]]] = 1.0
      end
    end
    return xv
  end
  function objv(per)
    s = 0.0
    for b in 1:Nb
      if per[b] > 0
        s += NVm[b, per[b]]
      end
    end
    return s
  end
  function build(sc)
    per = zeros(Int, Nb)
    unmet = [length(preds[b]) for b in 1:Nb]
    function look(b, t, depth)
      v = 0.0; w = 0.0
      for l in succs[b]
        unmet[l] -= 1
      end
      for l in succs[b]
        if unmet[l] == 0 && per[l] == 0
          sl = sc[l, t]
          if sl > 0
            v += sl; w += wt(l, t)
          elseif depth > 1
            v2, w2 = look(l, t, depth - 1)
            if sl + v2 > 0
              v += sl + v2; w += wt(l, t) + w2
            end
          end
        end
      end
      for l in succs[b]
        unmet[l] += 1
      end
      return v, w
    end
    for t in 1:T
      l2 = 0.0; l3 = 0.0; l5 = 0.0; l6 = 0.0
      while time() < hard_deadline
        best = 0; bestpri = -Inf
        for b in 1:Nb
          (per[b] == 0 && unmet[b] == 0 && vid[b, t] > 0) || continue
          a2 = A2[b, t]; a3 = A3[b, t]; a5 = A5[b, t]; a6 = A6[b, t]
          (l5 + a5 <= R5[t] + tol && l6 + a6 <= R6[t] + tol && l2 + a2 <= R2[t] + tol && l3 + a3 >= R3[t] - tol) || continue
          s = sc[b, t]; w = wt(b, t)
          pri = -Inf
          if s > 1e-9
            pri = s / w
          else
            v, w2 = look(b, t, 2)
            if s + v > 1e-9
              pri = (s + v) / (w + w2)
            end
          end
          if pri > bestpri
            bestpri = pri; best = b
          end
        end
        best == 0 && break
        per[best] = t
        l2 += A2[best, t]; l3 += A3[best, t]; l5 += A5[best, t]; l6 += A6[best, t]
        for l in succs[best]
          unmet[l] -= 1
        end
      end
    end
    return per
  end
  blends = [(1.0, 0.0), (0.0, 1.0), (1.0, 0.5), (0.5, 0.25), (1.0, 1.0)]
  best_per = zeros(Int, Nb); bestval = 0.0; best_blend = 0
  vals = Float64[]
  for (bi, ab) in enumerate(blends)
    if bi > 1 && time() > hard_deadline
      break
    end
    al = ab[1]; be = ab[2]
    sc = al .* Slag .+ (1.0 - al) .* NVm .+ (be * K) .* XB
    per = build(sc)
    v = objv(per)
    push!(vals, v)
    if v > bestval + 1e-9 && feas_check(P, tox(per))
      bestval = v; best_per = per; best_blend = bi
    end
  end
  xv = tox(best_per)
  vars = Dict{String,Float64}(P.vnames[i] => xv[i] for i in 1:nv)
  diag = Dict{String,Any}("blend_values" => vals, "best_blend" => best_blend, "n_duals_used" => nused, "objective" => bestval)
  return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  t_start = time()
  budget = 30.0
  mb = get(primal_cfg, "max_runtime_sec", 30.0)
  if mb isa Number && isfinite(Float64(mb)) && Float64(mb) > 0
    budget = Float64(mb)
  end
  deadline = t_start + max(0.05, 0.85 * budget - 0.15)
  dl = [deadline]
  function parse_lr(lrm)
    orig = lrm.original
    model = orig.model
    vnames = [String(v) for v in orig.variable_names]
    nv = length(vnames)
    name2idx = Dict{String,Int}()
    for i in 1:nv
      name2idx[vnames[i]] = i
    end
    vb = zeros(Int, nv); vt = zeros(Int, nv)
    Nb = 0; T = 0
    for i in 1:nv
      parts = split(vnames[i], '_')
      if length(parts) >= 3
        b = tryparse(Int, parts[end-1]); t = tryparse(Int, parts[end])
        if b !== nothing && t !== nothing && b >= 0 && t >= 1
          vb[i] = b + 1; vt[i] = t
          Nb = max(Nb, b + 1); T = max(T, t)
        end
      end
    end
    vid = zeros(Int, Nb, T)
    for i in 1:nv
      if vb[i] > 0
        vid[vb[i], vt[i]] = i
      end
    end
    objc = zeros(nv)
    of = objective_function(model)
    if of isa AffExpr
      for (v, c) in of.terms
        j = get(name2idx, name(v), 0)
        if j > 0
          objc[j] += Float64(c)
        end
      end
    end
    sgn = orig.objective_sense == :Min ? -1.0 : 1.0
    NVm = zeros(Nb, T)
    for i in 1:nv
      if vb[i] > 0
        NVm[vb[i], vt[i]] = sgn * objc[i]
      end
    end
    rows_idx = Vector{Vector{Int}}(); rows_coef = Vector{Vector{Float64}}()
    rows_rhs = Float64[]; rows_sense = Symbol[]; rows_name = String[]
    for (F, S) in list_of_constraint_types(model)
      F == VariableRef && continue
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        f = co.func
        f isa AffExpr || continue
        st = co.set
        idxs = Int[]; cfs = Float64[]
        for (v, c) in f.terms
          j = get(name2idx, name(v), 0)
          j == 0 && continue
          push!(idxs, j); push!(cfs, Float64(c))
        end
        cst = Float64(f.constant)
        nm = String(name(cref))
        hasU = hasproperty(st, :upper); hasL = hasproperty(st, :lower)
        if hasU
          push!(rows_idx, idxs); push!(rows_coef, cfs); push!(rows_rhs, Float64(st.upper) - cst); push!(rows_sense, :leq); push!(rows_name, nm)
        end
        if hasL
          push!(rows_idx, idxs); push!(rows_coef, cfs); push!(rows_rhs, Float64(st.lower) - cst); push!(rows_sense, :geq); push!(rows_name, nm)
        end
        if !hasU && !hasL && hasproperty(st, :value)
          push!(rows_idx, idxs); push!(rows_coef, cfs); push!(rows_rhs, Float64(st.value) - cst); push!(rows_sense, :eq); push!(rows_name, nm)
        end
      end
    end
    A2 = zeros(Nb, T); A3 = zeros(Nb, T); A5 = zeros(Nb, T); A6 = zeros(Nb, T)
    R2 = fill(Inf, T); R3 = fill(-Inf, T); R5 = fill(Inf, T); R6 = fill(Inf, T)
    predsets = [Set{Int}() for _ in 1:Nb]
    rowdict = Dict{String,Int}()
    for r in eachindex(rows_idx)
      nm = rows_name[r]
      haskey(rowdict, nm) || (rowdict[nm] = r)
      idxs = rows_idx[r]; cfs = rows_coef[r]
      isempty(idxs) && continue
      sg = rows_sense[r]
      is2 = startswith(nm, "c2_"); is3 = startswith(nm, "c3_"); is5 = startswith(nm, "c5_"); is6 = startswith(nm, "c6_")
      if is2 || is3 || is5 || is6
        sg == :eq && continue
        f = is3 ? (sg == :geq ? 1.0 : -1.0) : (sg == :leq ? 1.0 : -1.0)
        t = vt[idxs[1]]
        t == 0 && continue
        A = is2 ? A2 : (is5 ? A5 : (is3 ? A3 : A6))
        for k in eachindex(idxs)
          j = idxs[k]
          if vb[j] > 0
            A[vb[j], vt[j]] += f * cfs[k]
          end
        end
        if is2
          R2[t] = f * rows_rhs[r]
        elseif is5
          R5[t] = f * rows_rhs[r]
        elseif is3
          R3[t] = f * rows_rhs[r]
        else
          R6[t] = f * rows_rhs[r]
        end
      elseif startswith(nm, "c7_")
        lb = 0
        for k in eachindex(idxs)
          if cfs[k] > 0 && vb[idxs[k]] > 0
            lb = vb[idxs[k]]
          end
        end
        lb == 0 && continue
        for k in eachindex(idxs)
          j = idxs[k]
          if cfs[k] < 0 && vb[j] > 0 && vb[j] != lb
            push!(predsets[lb], vb[j])
          end
        end
      end
    end
    preds = [sort!(collect(s)) for s in predsets]
    succs = [Int[] for _ in 1:Nb]
    for b in 1:Nb
      for p in preds[b]
        push!(succs[p], b)
      end
    end
    return (vnames=vnames, nv=nv, vb=vb, vt=vt, vid=vid, Nb=Nb, T=T, NVm=NVm, rows_idx=rows_idx, rows_coef=rows_coef, rows_rhs=rows_rhs, rows_sense=rows_sense, rowdict=rowdict, A2=A2, A3=A3, A5=A5, A6=A6, R2=R2, R3=R3, R5=R5, R6=R6, preds=preds, succs=succs)
  end
  function feas_check(P, xv)
    for r in eachindex(P.rows_idx)
      idx = P.rows_idx[r]; cf = P.rows_coef[r]
      s = 0.0
      for k in eachindex(idx)
        s += cf[k] * xv[idx[k]]
      end
      rh = P.rows_rhs[r]; sg = P.rows_sense[r]
      tl = 1e-6 * max(1.0, abs(rh))
      if sg == :leq
        s > rh + tl && return false
      elseif sg == :geq
        s < rh - tl && return false
      else
        abs(s - rh) > tl && return false
      end
    end
    return true
  end
  P = parse_lr(lr)
  nv = P.nv; Nb = P.Nb; T = P.T; vb = P.vb; vt = P.vt; vid = P.vid; NVm = P.NVm
  A2 = P.A2; A3 = P.A3; A5 = P.A5; A6 = P.A6; R2 = P.R2; R3 = P.R3; R5 = P.R5; R6 = P.R6
  preds = P.preds; succs = P.succs
  tol = 1e-7
  fb_vars = Dict{String,Float64}()
  for i in 1:nv
    v = get(feasible_solution, P.vnames[i], 0.0)
    fb_vars[P.vnames[i]] = v isa Number ? Float64(v) : 0.0
  end
  fallback = Dict{String,Any}("method" => "agent_generated", "variables" => fb_vars, "diagnostics" => Dict{String,Any}("improved" => false))
  (Nb == 0 || T == 0) && return fallback
  per = zeros(Int, Nb)
  for i in 1:nv
    if fb_vars[P.vnames[i]] > 0.5
      vb[i] == 0 && return fallback
      per[vb[i]] != 0 && return fallback
      per[vb[i]] = vt[i]
    end
  end
  function tox(pp)
    xv = zeros(nv)
    for b in 1:Nb
      if pp[b] > 0 && vid[b, pp[b]] > 0
        xv[vid[b, pp[b]]] = 1.0
      end
    end
    return xv
  end
  function objv(pp)
    s = 0.0
    for b in 1:Nb
      if pp[b] > 0
        s += NVm[b, pp[b]]
      end
    end
    return s
  end
  feas_check(P, tox(per)) || return fallback
  initval = objv(per)
  L2 = zeros(T); L3 = zeros(T); L5 = zeros(T); L6 = zeros(T)
  for b in 1:Nb
    t = per[b]
    if t > 0
      L2[t] += A2[b, t]; L3[t] += A3[b, t]; L5[t] += A5[b, t]; L6[t] += A6[b, t]
    end
  end
  valf(b, t) = t > 0 ? NVm[b, t] : 0.0
  function pok(t)
    t == 0 && return true
    return L5[t] <= R5[t] + tol && L6[t] <= R6[t] + tol && L2[t] <= R2[t] + tol && L3[t] >= R3[t] - tol
  end
  function precok(b)
    t = per[b]
    if t > 0
      for p in preds[b]
        tp = per[p]
        (tp == 0 || tp > t) && return false
      end
      for s in succs[b]
        ts = per[s]
        (ts > 0 && ts < t) && return false
      end
    else
      for s in succs[b]
        per[s] > 0 && return false
      end
    end
    return true
  end
  function apply!(bs, ts)
    n = length(bs)
    olds = Vector{Int}(undef, n)
    for k in 1:n
      b = bs[k]; o = per[b]; olds[k] = o; nt = ts[k]
      if o > 0
        L2[o] -= A2[b, o]; L3[o] -= A3[b, o]; L5[o] -= A5[b, o]; L6[o] -= A6[b, o]
      end
      if nt > 0
        L2[nt] += A2[b, nt]; L3[nt] += A3[b, nt]; L5[nt] += A5[b, nt]; L6[nt] += A6[b, nt]
      end
      per[b] = nt
    end
    ok = true
    for k in 1:n
      if !(pok(olds[k]) && pok(ts[k]))
        ok = false; break
      end
    end
    if ok
      for k in 1:n
        if !precok(bs[k])
          ok = false; break
        end
      end
    end
    if !ok
      for k in n:-1:1
        b = bs[k]; o = olds[k]; nt = ts[k]
        if nt > 0
          L2[nt] -= A2[b, nt]; L3[nt] -= A3[b, nt]; L5[nt] -= A5[b, nt]; L6[nt] -= A6[b, nt]
        end
        if o > 0
          L2[o] += A2[b, o]; L3[o] += A3[b, o]; L5[o] += A5[b, o]; L6[o] += A6[b, o]
        end
        per[b] = o
      end
    end
    return ok
  end
  function pass_single()
    imp = false
    ct = Int[]; cg = Float64[]
    for b in 1:Nb
      time() > dl[1] && return imp
      o = per[b]; cv = valf(b, o)
      lo = 1; pk = true
      for p in preds[b]
        tp = per[p]
        if tp == 0
          pk = false; break
        end
        lo = max(lo, tp)
      end
      hi = T; hs = false
      for s in succs[b]
        ts = per[s]
        if ts > 0
          hs = true; hi = min(hi, ts)
        end
      end
      empty!(ct); empty!(cg)
      if !hs && o != 0 && -cv > 1e-9
        push!(ct, 0); push!(cg, -cv)
      end
      if pk
        for t in lo:hi
          (t == o || vid[b, t] == 0) && continue
          g = NVm[b, t] - cv
          if g > 1e-9
            push!(ct, t); push!(cg, g)
          end
        end
      end
      isempty(ct) && continue
      ordl = sortperm(cg, rev=true)
      for k in ordl
        if apply!([b], [ct[k]])
          imp = true; break
        end
      end
    end
    return imp
  end
  stamp = zeros(Int, Nb)
  stv = [0]
  maxcone = 60
  function pass_cone()
    imp = false
    cone = Int[]
    for b in 1:Nb
      time() > dl[1] && return imp
      o = per[b]
      tmax = o == 0 ? T : o - 1
      for tt in 1:tmax
        vid[b, tt] == 0 && continue
        stv[1] += 1; st = stv[1]
        empty!(cone); push!(cone, b); stamp[b] = st
        k = 1; big = false
        while k <= length(cone)
          m = cone[k]; k += 1
          for p in preds[m]
            if stamp[p] != st && (per[p] == 0 || per[p] > tt)
              stamp[p] = st; push!(cone, p)
              if length(cone) > maxcone
                big = true; break
              end
            end
          end
          big && break
        end
        big && continue
        length(cone) == 1 && continue
        g = 0.0; okv = true
        for m in cone
          if vid[m, tt] == 0
            okv = false; break
          end
          g += NVm[m, tt] - valf(m, per[m])
        end
        (okv && g > 1e-9) || continue
        if apply!(copy(cone), fill(tt, length(cone)))
          imp = true; break
        end
      end
    end
    return imp
  end
  function pass_pair()
    imp = false
    inT = Int[]
    for t in 1:T
      empty!(inT)
      for b in 1:Nb
        per[b] == t && push!(inT, b)
      end
      for c in 1:Nb
        time() > dl[1] && return imp
        oc = per[c]
        (oc == t || vid[c, t] == 0) && continue
        gc = NVm[c, t] - valf(c, oc)
        gc > 1e-9 || continue
        okc = true
        for p in preds[c]
          tp = per[p]
          if tp == 0 || tp > t
            okc = false; break
          end
        end
        okc || continue
        for s in succs[c]
          ts = per[s]
          if ts > 0 && ts < t
            okc = false; break
          end
        end
        okc || continue
        done = false
        for b in inT
          (b == c || per[b] != t) && continue
          vbt = NVm[b, t]
          hi = T; hs = false
          for s in succs[b]
            ts = per[s]
            if ts > 0
              hs = true; hi = min(hi, ts)
            end
          end
          if !hs && gc - vbt > 1e-9
            if apply!([b, c], [0, t])
              done = true; break
            end
          end
          for t2 in (t + 1):hi
            vid[b, t2] == 0 && continue
            if gc + NVm[b, t2] - vbt > 1e-9
              if apply!([b, c], [t2, t])
                done = true; break
              end
            end
          end
          done && break
        end
        if done
          imp = true
          empty!(inT)
          for b in 1:Nb
            per[b] == t && push!(inT, b)
          end
        end
      end
    end
    return imp
  end
  function pass_swap()
    imp = false
    for b in 1:Nb
      time() > dl[1] && return imp
      per[b] == 0 && continue
      for c in (b + 1):Nb
        tb = per[b]; tc = per[c]
        (tb == 0 || tc == 0 || tc == tb) && continue
        (vid[b, tc] == 0 || vid[c, tb] == 0) && continue
        g = NVm[b, tc] + NVm[c, tb] - NVm[b, tb] - NVm[c, tc]
        g > 1e-9 || continue
        if apply!([b, c], [tc, tb])
          imp = true
        end
      end
    end
    return imp
  end
  function local_search!()
    while time() < dl[1]
      i1 = pass_single()
      i2 = pass_cone()
      i3 = pass_pair()
      i4 = pass_swap()
      (i1 || i2 || i3 || i4) || break
    end
  end
  gtol = 1e-9
  function gv(t)
    vv = 0.0
    if isfinite(R2[t])
      vv += max(0.0, L2[t] - R2[t])
    end
    if isfinite(R3[t])
      vv += max(0.0, R3[t] - L3[t])
    end
    return vv
  end
  function recomputeL!()
    fill!(L2, 0.0); fill!(L3, 0.0); fill!(L5, 0.0); fill!(L6, 0.0)
    for b in 1:Nb
      t = per[b]
      if t > 0
        L2[t] += A2[b, t]; L3[t] += A3[b, t]; L5[t] += A5[b, t]; L6[t] += A6[b, t]
      end
    end
  end
  function rm!(b)
    o = per[b]
    o == 0 && return
    L2[o] -= A2[b, o]; L3[o] -= A3[b, o]; L5[o] -= A5[b, o]; L6[o] -= A6[b, o]
    per[b] = 0
  end
  function add!(b, t)
    L2[t] += A2[b, t]; L3[t] += A3[b, t]; L5[t] += A5[b, t]; L6[t] += A6[b, t]
    per[b] = t
  end
  function canins(b, t)
    vid[b, t] == 0 && return false
    (L5[t] + A5[b, t] <= R5[t] + tol && L6[t] + A6[b, t] <= R6[t] + tol) || return false
    v0 = gv(t)
    L2[t] += A2[b, t]; L3[t] += A3[b, t]
    v1 = gv(t)
    L2[t] -= A2[b, t]; L3[t] -= A3[b, t]
    return v1 <= v0 + gtol
  end
  rngs = UInt64[xor(0x9E3779B97F4A7C15, UInt64(Nb * 7919 + T))]
  function rnd()
    x = rngs[1]
    x = xor(x, x << 13)
    x = xor(x, x >> 7)
    x = xor(x, x << 17)
    rngs[1] = x
    return Float64(x >> 11) / 9007199254740992.0
  end
  rndint(n) = min(n, 1 + floor(Int, rnd() * n))
  stamp2 = zeros(Int, Nb); stv2 = [0]
  clos = Int[]
  function closure!(b)
    stv2[1] += 1; st = stv2[1]
    empty!(clos); push!(clos, b); stamp2[b] = st
    k = 1
    while k <= length(clos)
      m = clos[k]; k += 1
      for s in succs[m]
        if per[s] > 0 && stamp2[s] != st
          stamp2[s] = st; push!(clos, s)
        end
      end
    end
    return clos
  end
  function ruin!()
    mined = Int[]
    for b in 1:Nb
      per[b] > 0 && push!(mined, b)
    end
    nmn = length(mined)
    nmn == 0 && return 0
    cap = max(8, ceil(Int, 0.2 * nmn))
    r = rnd(); nrem = 0
    if r < 0.5
      k = rndint(3)
      for _ in 1:k
        for tries in 1:6
          b = mined[rndint(nmn)]
          per[b] == 0 && continue
          cl = closure!(b)
          if length(cl) <= cap
            for m in cl
              rm!(m); nrem += 1
            end
            break
          end
        end
      end
    else
      t = rndint(T)
      seeds = Int[]
      pr = r < 0.8 ? 1.0 : 0.5
      for b in mined
        if per[b] == t && rnd() < pr
          push!(seeds, b)
        end
      end
      for b in seeds
        per[b] == 0 && continue
        cl = closure!(b)
        for m in cl
          rm!(m); nrem += 1
        end
      end
    end
    return nrem
  end
  conev = Int[]; placed = Int[]
  maxc = 80
  function insert_cone!(b)
    stv2[1] += 1; st = stv2[1]
    empty!(conev); push!(conev, b); stamp2[b] = st
    k = 1
    while k <= length(conev)
      m = conev[k]; k += 1
      for p in preds[m]
        if per[p] == 0 && stamp2[p] != st
          stamp2[p] = st; push!(conev, p)
          length(conev) > maxc && return false
        end
      end
    end
    empty!(placed); gain = 0.0; fail = false
    progress = true
    while progress && per[b] == 0 && !fail
      progress = false
      for m in conev
        per[m] == 0 || continue
        lo = 1; ready = true
        for p in preds[m]
          tp = per[p]
          if tp == 0
            ready = false; break
          end
          lo = max(lo, tp)
        end
        ready || continue
        tb = 0
        if m == b
          bv = -Inf
          for t in lo:T
            if NVm[m, t] > bv && canins(m, t)
              bv = NVm[m, t]; tb = t
            end
          end
        else
          for t in lo:T
            if canins(m, t)
              tb = t; break
            end
          end
        end
        if tb == 0
          fail = true; break
        end
        add!(m, tb); push!(placed, m); gain += NVm[m, tb]
        progress = true
      end
    end
    if fail || per[b] == 0 || gain <= 1e-9
      for m in placed
        rm!(m)
      end
      return false
    end
    return true
  end
  candb = Int[]; cands = Float64[]
  function recreate!(noise)
    for pass in 1:2
      empty!(candb); empty!(cands)
      for b in 1:Nb
        per[b] == 0 || continue
        m = -Inf
        for t in 1:T
          if vid[b, t] > 0 && NVm[b, t] > m
            m = NVm[b, t]
          end
        end
        m > 1e-9 || continue
        push!(candb, b); push!(cands, m * (1.0 + noise * (2.0 * rnd() - 1.0)))
      end
      isempty(candb) && return
      ordr = sortperm(cands, rev=true)
      any_ins = false
      for k in ordr
        time() > dl[1] && return
        b = candb[k]
        per[b] == 0 || continue
        if insert_cone!(b)
          any_ins = true
        end
      end
      any_ins || return
    end
  end
  local_search!()
  lsper = copy(per); lsval = objv(per)
  pool = Vector{Vector{Int}}(); poolv = Float64[]
  function pool_add!(pp, val)
    for k in eachindex(poolv)
      abs(poolv[k] - val) < 1e-6 && return
    end
    if length(poolv) < 5
      push!(pool, copy(pp)); push!(poolv, val)
    else
      km = argmin(poolv)
      if val > poolv[km]
        pool[km] = copy(pp); poolv[km] = val
      end
    end
    return
  end
  level = zeros(Int, Nb)
  indeg = [length(preds[b]) for b in 1:Nb]
  topo = Int[]
  qq = Int[]
  for b in 1:Nb
    indeg[b] == 0 && push!(qq, b)
  end
  qi = 1
  while qi <= length(qq)
    bq0 = qq[qi]; qi += 1
    push!(topo, bq0)
    for s in succs[bq0]
      level[s] = max(level[s], level[bq0] + 1)
      indeg[s] -= 1
      indeg[s] == 0 && push!(qq, s)
    end
  end
  dag_ok = length(topo) == Nb
  NN = Nb * T
  src = NN + 1; snk = NN + 2; nn = NN + 2
  eto = Int[]; ecap = Float64[]; enext = Int[]; ehead = zeros(Int, nn)
  function adde!(uu, vv, cc)
    push!(eto, vv); push!(ecap, cc); push!(enext, ehead[uu]); ehead[uu] = length(eto)
    push!(eto, uu); push!(ecap, 0.0); push!(enext, ehead[vv]); ehead[vv] = length(eto)
    return length(eto) - 1
  end
  revE(e) = isodd(e) ? e + 1 : e - 1
  INFC = 1e15
  srcE = zeros(Int, NN); snkE = zeros(Int, NN); infE = Int[]
  if dag_ok
    for b in 1:Nb, t in 1:T
      uu = (b - 1) * T + t
      srcE[uu] = adde!(src, uu, 0.0)
      snkE[uu] = adde!(uu, snk, 0.0)
      t < T && push!(infE, adde!(uu, uu + 1, INFC))
      for p in preds[b]
        push!(infE, adde!(uu, (p - 1) * T + t, INFC))
      end
    end
  end
  lev = zeros(Int, nn); itr = zeros(Int, nn); bq = zeros(Int, nn); stk = zeros(Int, nn + 1)
  function bfs!()
    fill!(lev, -1); lev[src] = 0; h = 1; tl = 1; bq[1] = src
    while h <= tl
      u = bq[h]; h += 1
      e = ehead[u]
      while e != 0
        v = eto[e]
        if lev[v] < 0 && ecap[e] > 1e-9
          lev[v] = lev[u] + 1; tl += 1; bq[tl] = v
        end
        e = enext[e]
      end
    end
    return lev[snk] >= 0
  end
  function augment!()
    depth = 0; u = src
    while true
      if u == snk
        f = INFC
        for i in 1:depth
          cq = ecap[stk[i]]
          if cq < f
            f = cq
          end
        end
        for i in 1:depth
          e = stk[i]; ecap[e] -= f; ecap[revE(e)] += f
        end
        return f
      end
      adv = false
      while itr[u] != 0
        e = itr[u]; v = eto[e]
        if ecap[e] > 1e-9 && lev[v] == lev[u] + 1
          depth += 1; stk[depth] = e; u = v; adv = true
          break
        end
        itr[u] = enext[e]
      end
      if !adv
        depth == 0 && return 0.0
        lev[u] = -2
        e = stk[depth]; depth -= 1
        u = eto[revE(e)]
        itr[u] = enext[e]
      end
    end
  end
  function maxflow!(tlim)
    while bfs!()
      copyto!(itr, ehead)
      while augment!() > 0.0
      end
      time() > tlim && break
    end
    bfs!()
    return nothing
  end
  tau = fill(T + 1, Nb)
  cand = Int[]
  gpp = zeros(Int, Nb); H2 = zeros(T); H3 = zeros(T); H5 = zeros(T); H6 = zeros(T)
  function set_cand!()
    empty!(cand)
    for b in 1:Nb
      tau[b] <= T && push!(cand, b)
    end
    sort!(cand, by = b -> (tau[b], level[b], -NVm[b, tau[b]]))
    return
  end
  function greedy!(slack)
    fill!(gpp, 0); fill!(H2, 0.0); fill!(H3, 0.0); fill!(H5, 0.0); fill!(H6, 0.0)
    for t in 1:T
      changed = true
      while changed
        changed = false
        for b in cand
          gpp[b] == 0 || continue
          tau[b] <= t + slack || continue
          vid[b, t] > 0 || continue
          ok = true
          for p in preds[b]
            tp = gpp[p]
            if tp == 0 || tp > t
              ok = false; break
            end
          end
          ok || continue
          a2 = A2[b, t]; a3 = A3[b, t]; a5 = A5[b, t]; a6 = A6[b, t]
          (H5[t] + a5 <= R5[t] + tol && H6[t] + a6 <= R6[t] + tol && H2[t] + a2 <= R2[t] + tol && H3[t] + a3 >= R3[t] - tol) || continue
          gpp[b] = t
          H2[t] += a2; H3[t] += a3; H5[t] += a5; H6[t] += a6
          changed = true
        end
      end
    end
    for k in length(topo):-1:1
      b = topo[k]; t = gpp[b]
      t > 0 || continue
      NVm[b, t] < 0 || continue
      hs = false
      for s in succs[b]
        if gpp[s] > 0
          hs = true; break
        end
      end
      hs && continue
      if H3[t] - A3[b, t] >= R3[t] - tol && H2[t] - A2[b, t] <= R2[t] + tol
        gpp[b] = 0
        H2[t] -= A2[b, t]; H3[t] -= A3[b, t]; H5[t] -= A5[b, t]; H6[t] -= A6[b, t]
      end
    end
    sv = 0.0
    for b in 1:Nb
      if gpp[b] > 0
        sv += NVm[b, gpp[b]]
      end
    end
    return sv
  end
  lag_iters = 0; lag_best_dual = Inf; nagg = 0
  LB = max(initval, lsval)
  apr = get(raw_data, "aggregate_primal", nothing)
  xda = nothing
  if apr isa AbstractDict && haskey(apr, "variables") && apr["variables"] isa AbstractDict
    xda = apr["variables"]
  end
  if xda !== nothing && dag_ok
    mass = zeros(Nb); etm = zeros(Nb)
    for i in 1:nv
      vb[i] == 0 && continue
      xv0 = get(xda, P.vnames[i], 0.0)
      if xv0 isa Number
        fv = Float64(xv0)
        if isfinite(fv) && fv > 1e-9
          mass[vb[i]] += fv; etm[vb[i]] += fv * vt[i]
        end
      end
    end
    for thr in (0.5, 0.2)
      for b in 1:Nb
        tau[b] = mass[b] >= thr ? clamp(round(Int, etm[b] / mass[b]), 1, T) : T + 1
      end
      set_cand!()
      gv0 = greedy!(T)
      pool_add!(gpp, gv0); LB = max(LB, gv0); nagg += 1
    end
  end
  mu5 = zeros(T); mu6 = zeros(T); la2 = zeros(T); la3 = zeros(T)
  S2 = zeros(T); S3 = zeros(T); S5 = zeros(T); S6 = zeros(T)
  Cm = zeros(Nb, T)
  theta = 1.0; stall = 0
  lag_end = time() + 0.28 * max(0.0, deadline - time())
  if dag_ok
    while time() < lag_end && lag_iters < 400
      lag_iters += 1
      cst = 0.0
      for t in 1:T
        isfinite(R5[t]) && (cst += mu5[t] * R5[t])
        isfinite(R6[t]) && (cst += mu6[t] * R6[t])
        isfinite(R2[t]) && (cst += la2[t] * R2[t])
        isfinite(R3[t]) && (cst -= la3[t] * R3[t])
      end
      for b in 1:Nb, t in 1:T
        Cm[b, t] = vid[b, t] > 0 ? NVm[b, t] - mu5[t] * A5[b, t] - mu6[t] * A6[b, t] - la2[t] * A2[b, t] + la3[t] * A3[b, t] : -1e9
      end
      for e in infE
        ecap[e] = INFC; ecap[e + 1] = 0.0
      end
      for b in 1:Nb, t in 1:T
        uu = (b - 1) * T + t
        w = Cm[b, t] - (t < T ? Cm[b, t + 1] : 0.0)
        e1 = srcE[uu]; ecap[e1] = max(w, 0.0); ecap[e1 + 1] = 0.0
        e2 = snkE[uu]; ecap[e2] = max(-w, 0.0); ecap[e2 + 1] = 0.0
      end
      maxflow!(deadline)
      cv = 0.0
      for b in 1:Nb
        tb = T + 1
        for t in 1:T
          if lev[(b - 1) * T + t] >= 0
            tb = t; break
          end
        end
        tau[b] = tb
        tb <= T && (cv += Cm[b, tb])
      end
      dval = cv + cst
      set_cand!()
      for slack in (T, 0, 1)
        gval = greedy!(slack)
        pool_add!(gpp, gval)
        LB = max(LB, gval)
      end
      fill!(S2, 0.0); fill!(S3, 0.0); fill!(S5, 0.0); fill!(S6, 0.0)
      for b in 1:Nb
        tb = tau[b]
        tb <= T || continue
        S2[tb] += A2[b, tb]; S3[tb] += A3[b, tb]; S5[tb] += A5[b, tb]; S6[tb] += A6[b, tb]
      end
      if dval < lag_best_dual - 1e-7 * abs(dval)
        lag_best_dual = dval; stall = 0
      else
        stall += 1
        if stall >= 6
          theta = max(0.005, theta * 0.5); stall = 0
        end
      end
      nrm = 0.0
      for t in 1:T
        if isfinite(R5[t])
          g = S5[t] - R5[t]
          (mu5[t] > 0 || g > 0) && (nrm += g * g)
        end
        if isfinite(R6[t])
          g = S6[t] - R6[t]
          (mu6[t] > 0 || g > 0) && (nrm += g * g)
        end
        if isfinite(R2[t])
          g = S2[t] - R2[t]
          (la2[t] > 0 || g > 0) && (nrm += g * g)
        end
        if isfinite(R3[t])
          g = R3[t] - S3[t]
          (la3[t] > 0 || g > 0) && (nrm += g * g)
        end
      end
      nrm < 1e-12 && break
      gapd = max(dval - LB, 1e-4 * abs(dval) + 1e-6)
      stp = theta * gapd / nrm
      for t in 1:T
        isfinite(R5[t]) && (mu5[t] = max(0.0, mu5[t] + stp * (S5[t] - R5[t])))
        isfinite(R6[t]) && (mu6[t] = max(0.0, mu6[t] + stp * (S6[t] - R6[t])))
        isfinite(R2[t]) && (la2[t] = max(0.0, la2[t] + stp * (S2[t] - R2[t])))
        isfinite(R3[t]) && (la3[t] = max(0.0, la3[t] + stp * (R3[t] - S3[t])))
      end
    end
  end
  bestper = copy(lsper); bestval = lsval
  pord = sortperm(poolv, rev=true)
  nls = 0
  pool_best = isempty(poolv) ? -1.0 : maximum(poolv)
  for k in pord
    time() > deadline - 0.25 * (deadline - t_start) && break
    copyto!(per, pool[k]); recomputeL!()
    okp = true
    for t in 1:T
      if !pok(t)
        okp = false; break
      end
    end
    if okp
      for b in 1:Nb
        if !precok(b)
          okp = false; break
        end
      end
    end
    okp || continue
    dl[1] = min(deadline, time() + 0.07 * (deadline - t_start))
    local_search!()
    dl[1] = deadline
    nls += 1
    pv = objv(per)
    if pv > bestval + 1e-9
      bestval = pv; copyto!(bestper, per)
    end
  end
  dl[1] = deadline
  copyto!(per, bestper); recomputeL!()
  curper = copy(per); curval = bestval
  ils_start = time(); iters = 0; nacc = 0; nimp = 0; ninf = 0
  span = max(1e-6, deadline - ils_start)
  while time() < deadline
    iters += 1
    ruin!()
    recreate!(0.3)
    okf = true
    for t in 1:T
      if !pok(t)
        okf = false; break
      end
    end
    if !okf
      ninf += 1
      copyto!(per, curper); recomputeL!()
      continue
    end
    local_search!()
    iv = objv(per)
    if iv > bestval + 1e-9
      bestval = iv; copyto!(bestper, per); nimp += 1
    end
    frac = (time() - ils_start) / span
    thr2 = 0.002 * abs(bestval) * max(0.0, 1.0 - frac)
    if iv >= curval - 1e-9 || iv >= bestval - thr2
      copyto!(curper, per); curval = iv; nacc += 1
    else
      copyto!(per, curper); recomputeL!()
    end
  end
  copyto!(per, bestper)
  xv = tox(per)
  newval = objv(per)
  diag = Dict{String,Any}("improved" => true, "initial" => initval, "final" => newval, "ls_value" => lsval, "lag_iters" => lag_iters, "lag_best_dual" => (isfinite(lag_best_dual) ? lag_best_dual : -1.0), "pool_best" => pool_best, "pool_ls" => nls, "agg_greedy" => nagg, "ils_iters" => iters, "ils_improvements" => nimp, "ils_infeasible" => ninf)
  if newval > initval + 1e-9 && feas_check(P, xv)
    vars = Dict{String,Float64}(P.vnames[i] => xv[i] for i in 1:nv)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => diag)
  end
  copyto!(per, lsper)
  xv = tox(per)
  v2 = objv(per)
  if v2 > initval + 1e-9 && feas_check(P, xv)
    vars = Dict{String,Float64}(P.vnames[i] => xv[i] for i in 1:nv)
    return Dict{String,Any}("method" => "agent_generated", "variables" => vars, "diagnostics" => Dict{String,Any}("improved" => true, "initial" => initval, "final" => v2))
  end
  return fallback
end
