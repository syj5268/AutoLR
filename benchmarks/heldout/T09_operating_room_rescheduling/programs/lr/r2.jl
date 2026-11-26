function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  vnames_all = String[String(n) for n in lr.original.variable_names]
  try
    orig = lr.original
    model = orig.model
    vnames = vnames_all
    nV = length(vnames)
    vidx = Dict{String,Int}()
    for i in 1:nV
      vidx[vnames[i]] = i
    end
    refidx = Dict{VariableRef,Int}()
    lbv = fill(-Inf, nV)
    ubv = fill(Inf, nV)
    isbin = falses(nV)
    isint = falses(nV)
    for v in all_variables(model)
      i = get(vidx, name(v), 0)
      i == 0 && continue
      refidx[v] = i
      has_lower_bound(v) && (lbv[i] = Float64(lower_bound(v)))
      has_upper_bound(v) && (ubv[i] = Float64(upper_bound(v)))
      if is_fixed(v)
        lbv[i] = Float64(fix_value(v)); ubv[i] = lbv[i]
      end
      if is_binary(v)
        isbin[i] = true
        lbv[i] = max(lbv[i], 0.0)
        ubv[i] = min(ubv[i], 1.0)
      elseif is_integer(v)
        isint[i] = true
      end
    end
    basevals = zeros(nV)
    for i in 1:nV
      vb = min(max(0.0, lbv[i]), ubv[i])
      if (isbin[i] || isint[i]) && vb != round(vb)
        vb = lbv[i] > 0 ? ceil(vb) : floor(vb)
      end
      basevals[i] = vb
    end
    sgnobj = orig.objective_sense == :Max ? -1.0 : 1.0
    cobj = zeros(nV)
    oc = [0.0]
    ofun = objective_function(model)
    if ofun isa GenericAffExpr
      oc[1] = Float64(ofun.constant)
      for (v, c) in ofun.terms
        jv = get(refidx, v, 0)
        jv > 0 && (cobj[jv] += Float64(c))
      end
    elseif ofun isa VariableRef
      jo = get(refidx, ofun, 0)
      jo > 0 && (cobj[jo] += 1.0)
    end
    objterms = [jt for jt in 1:nV if cobj[jt] != 0.0]
    rI = Vector{Vector{Int}}()
    rC = Vector{Vector{Float64}}()
    rS = Int[]
    rR = Float64[]
    rN = String[]
    for (F, S) in list_of_constraint_types(model)
      isaff = F <: GenericAffExpr
      (isaff || F == VariableRef) || continue
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        fn_ = co.func
        cs = co.set
        sstr = string(typeof(cs))
        sense = 0
        rhs = 0.0
        if occursin("LessThan", sstr)
          sense = 1; rhs = Float64(cs.upper)
        elseif occursin("GreaterThan", sstr)
          sense = 2; rhs = Float64(cs.lower)
        elseif occursin("EqualTo", sstr)
          sense = 3; rhs = Float64(cs.value)
        else
          continue
        end
        ii = Int[]
        cc = Float64[]
        if isaff
          rhs -= Float64(fn_.constant)
          for (v, c) in fn_.terms
            j = get(refidx, v, 0)
            j == 0 && continue
            push!(ii, j); push!(cc, Float64(c))
          end
        else
          j = get(refidx, fn_, 0)
          j == 0 && continue
          push!(ii, j); push!(cc, 1.0)
        end
        push!(rI, ii); push!(rC, cc); push!(rS, sense); push!(rR, rhs)
        push!(rN, string(name(cref)))
      end
    end
    nRows = length(rS)
    xinfo = Dict{Int,NTuple{3,Int}}()
    zlist = NTuple{3,Int}[]
    isxz = falses(nV)
    dims = [0, 0, 0]
    for i in 1:nV
      ps = split(vnames[i], "_")
      if length(ps) == 4 && ps[1] == "x"
        a1 = tryparse(Int, ps[2]); a2 = tryparse(Int, ps[3]); a3 = tryparse(Int, ps[4])
        (a1 === nothing || a2 === nothing || a3 === nothing) && continue
        (a1 > 0 && a2 > 0 && a3 > 0) || continue
        xinfo[i] = (a1, a2, a3)
        isxz[i] = true
        dims[1] = max(dims[1], a1); dims[2] = max(dims[2], a2); dims[3] = max(dims[3], a3)
      elseif length(ps) == 3 && ps[1] == "z"
        a1 = tryparse(Int, ps[2]); a2 = tryparse(Int, ps[3])
        (a1 === nothing || a2 === nothing) && continue
        push!(zlist, (a1, a2, i))
        isxz[i] = true
      end
    end
    nQ = dims[1]; nB = dims[2]; nK = dims[3]
    xa = zeros(Int, nQ, nB, nK)
    for (ix, tq) in xinfo
      xa[tq[1], tq[2], tq[3]] = ix
    end
    tagrows = Dict{String,Vector{Int}}()
    rids = [Int[] for _ in 1:nRows]
    for r in 1:nRows
      ps = split(rN[r], "_")
      length(ps) >= 1 || continue
      okp = true
      idl = Int[]
      for tt in 2:length(ps)
        pv = tryparse(Int, ps[tt])
        if pv === nothing
          okp = false
          break
        end
        push!(idl, pv)
      end
      okp || continue
      rids[r] = idl
      push!(get!(tagrows, String(ps[1]), Int[]), r)
    end
    trows(tg) = get(tagrows, tg, Int[])
    rsg(r) = rS[r] == 1 ? -1.0 : 1.0
    inQ(q) = 1 <= q <= nQ
    inB(b) = 1 <= b <= nB
    sgmax = [0]
    for tg in ("c12", "c13", "c14")
      for r in trows(tg)
        idl = rids[r]
        isempty(idl) || (sgmax[1] = max(sgmax[1], idl[1]))
      end
    end
    nSg = sgmax[1]
    sSof = zeros(Int, nSg); eSof = zeros(Int, nSg); idof = zeros(Int, nSg)
    sidx = zeros(Int, nQ); gidx = zeros(Int, nQ); cPidx = zeros(Int, nQ)
    D = zeros(nQ); Pd = zeros(nQ); Sold = zeros(nQ)
    Tpre = zeros(nQ); TpreO = zeros(nQ); Lwin = zeros(nQ); surg = zeros(Int, nQ)
    elig = falses(nQ, nB)
    S_B = zeros(nB); E_B = fill(Inf, nB); Omb = fill(Inf, nB)
    cBidx = zeros(Int, nB); oBidx = zeros(Int, nB); cRofb = zeros(Int, nB)
    pac = [Inf, Inf]
    oPi = [0]
    for r in trows("c10")
      idl = rids[r]
      (length(idl) == 1 && inQ(idl[1])) || continue
      for j in rI[r]
        isxz[j] || (sidx[idl[1]] = j)
      end
    end
    for r in trows("c15")
      idl = rids[r]
      length(idl) == 3 || continue
      b = idl[1]; q = idl[2]
      (inQ(q) && inB(b)) || continue
      elig[q, b] = true
      sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          xi = get(xinfo, j, (0, 0, 0))
          xi[1] == q && (D[q] = -c)
        elseif j != sidx[q]
          cBidx[b] = j
        end
      end
    end
    for r in trows("c18")
      idl = rids[r]
      length(idl) == 3 || continue
      b = idl[1]; q = idl[2]
      (inQ(q) && inB(b)) || continue
      for j in rI[r]
        (isxz[j] || j == sidx[q]) && continue
        cRofb[b] = j
      end
    end
    for r in trows("c21")
      idl = rids[r]
      (length(idl) == 1 && inQ(idl[1])) || continue
      q = idl[1]; sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          Pd[q] = -c
        elseif j != sidx[q]
          cPidx[q] = j
        end
      end
    end
    for r in trows("c11")
      idl = rids[r]
      (length(idl) == 1 && inQ(idl[1])) || continue
      q = idl[1]; sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          Sold[q] = c
        elseif j != sidx[q]
          gidx[q] = j
        end
      end
    end
    for r in trows("c12")
      idl = rids[r]
      length(idl) == 2 || continue
      sgid = idl[1]; q = idl[2]
      (inQ(q) && 1 <= sgid <= nSg) || continue
      sgn = rsg(r); xc = NaN
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          xc = c
        elseif j != sidx[q]
          sSof[sgid] = j
        end
      end
      surg[q] = sgid
      isnan(xc) || (Tpre[q] = -sgn * rR[r] + xc)
    end
    for r in trows("c13")
      idl = rids[r]
      length(idl) == 2 || continue
      sgid = idl[1]; q = idl[2]
      (inQ(q) && 1 <= sgid <= nSg) || continue
      sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          TpreO[q] = -c
        elseif j != sidx[q]
          eSof[sgid] = j
        end
      end
    end
    for r in trows("c14")
      idl = rids[r]
      length(idl) == 1 || continue
      sgid = idl[1]
      1 <= sgid <= nSg || continue
      sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          xi = get(xinfo, j, (0, 0, 0))
          inQ(xi[1]) && (Lwin[xi[1]] = c)
        elseif j != sSof[sgid] && j != eSof[sgid]
          idof[sgid] = j
        end
      end
    end
    for r in trows("c6")
      idl = rids[r]
      length(idl) == 2 || continue
      b = idl[1]; q = idl[2]
      (inQ(q) && inB(b)) || continue
      elig[q, b] = true
      sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]
        isxz[j] && (S_B[b] = max(S_B[b], -sgn * rC[r][t]))
      end
    end
    for r in trows("c16")
      idl = rids[r]
      (length(idl) == 1 && inB(idl[1])) || continue
      b = idl[1]; sgn = rsg(r)
      E_B[b] = -sgn * rR[r]
      for j in rI[r]
        (isxz[j] || j == cBidx[b]) && continue
        oBidx[b] = j
      end
    end
    for r in trows("c17")
      idl = rids[r]
      (length(idl) == 1 && inB(idl[1])) || continue
      Omb[idl[1]] = -rsg(r) * rR[r]
    end
    roomvars = sort(unique([jr for jr in cRofb if jr > 0]))
    nR = length(roomvars)
    roomOf = [cRofb[b] > 0 ? something(findfirst(==(cRofb[b]), roomvars), 0) : 0 for b in 1:nB]
    roomE = fill(Inf, nR); roomOm = fill(Inf, nR); roomO = zeros(Int, nR)
    for r in trows("c19")
      sgn = rsg(r)
      rix = 0; oj = 0
      for j in rI[r]
        fr = findfirst(==(j), roomvars)
        if fr !== nothing
          rix = fr
        elseif !isxz[j]
          oj = j
        end
      end
      rix > 0 || continue
      roomE[rix] = -sgn * rR[r]
      roomO[rix] = oj
    end
    for r in trows("c20")
      length(rI[r]) == 1 || continue
      fr = findfirst(==(rI[r][1]), roomO)
      fr === nothing && continue
      roomOm[fr] = -rsg(r) * rR[r]
    end
    for r in trows("c22")
      idl = rids[r]
      (length(idl) == 1 && inQ(idl[1])) || continue
      q = idl[1]
      pac[1] = -rsg(r) * rR[r]
      for j in rI[r]
        (isxz[j] || j == cPidx[q]) && continue
        oPi[1] = j
      end
    end
    for r in trows("c23")
      pac[2] = -rsg(r) * rR[r]
    end
    Qb = [[q for q in 1:nQ if elig[q, b]] for b in 1:nB]
    eligB = [[b for b in 1:nB if elig[q, b]] for q in 1:nQ]
    surgpat = [[p for p in 1:nQ if surg[p] == sgid] for sgid in 1:nSg]
    function earliest(q::Int, b::Int, tb::Float64, sint::Vector{Vector{Tuple{Float64,Float64,Int}}})
      t = tb
      sq = surg[q]
      if sq > 0
        pre = Tpre[q]
        L = Lwin[q]
        it = 0
        changed = true
        while changed && it < 2000
          changed = false
          it += 1
          for iv in sint[sq]
            iv[3] == b && continue
            ws = t + pre
            if ws < iv[2] - 1e-9 && ws + L > iv[1] + 1e-9
              t = iv[2] - pre
              changed = true
            end
          end
        end
      end
      return t
    end
    function feasq(q::Int, b::Int, t::Float64)
      t + D[q] <= E_B[b] + 1e-9 || return false
      t + Pd[q] <= pac[1] + pac[2] + 1e-9 || return false
      for b2 in eligB[q]
        vv = b2 == b ? t + D[q] : t
        vv <= E_B[b2] + Omb[b2] + 1e-9 || return false
        ri = roomOf[b2]
        if ri > 0
          vv <= roomE[ri] + roomOm[ri] + 1e-9 || return false
        end
      end
      return true
    end
    function score(vv::Vector{Float64})
      acc = oc[1]
      for jt in objterms
        acc += cobj[jt] * vv[jt]
      end
      return sgnobj * acc
    end
    function buildvals(kept::Vector{Vector{Int}}, st::Vector{Float64}, blk::Vector{Int})
      vals = copy(basevals)
      for b in 1:min(nB, length(kept))
        for (k, q) in enumerate(kept[b])
          k <= nK || continue
          jx = xa[q, b, k]
          jx > 0 && (vals[jx] = 1.0)
        end
      end
      sv = zeros(nQ)
      for q in 1:nQ
        blk[q] > 0 && (sv[q] = st[q])
      end
      maxcP = 0.0
      for q in 1:nQ
        sidx[q] > 0 && (vals[sidx[q]] = sv[q])
        if gidx[q] > 0
          vals[gidx[q]] = blk[q] > 0 ? max(0.0, sv[q] - Sold[q]) : 0.0
        end
        cpv = max(0.0, sv[q] + (blk[q] > 0 ? Pd[q] : 0.0))
        cPidx[q] > 0 && (vals[cPidx[q]] = cpv)
        maxcP = max(maxcP, cpv)
      end
      oPi[1] > 0 && (vals[oPi[1]] = max(0.0, maxcP - pac[1]))
      cBv = zeros(nB)
      for b in 1:nB
        cmax = 0.0
        for q in Qb[b]
          cmax = max(cmax, sv[q] + (blk[q] == b ? D[q] : 0.0))
        end
        cBv[b] = cmax
        cBidx[b] > 0 && (vals[cBidx[b]] = cmax)
        oBidx[b] > 0 && (vals[oBidx[b]] = max(0.0, cmax - E_B[b]))
      end
      for ri in 1:nR
        cmax = 0.0
        for b in 1:nB
          roomOf[b] == ri && (cmax = max(cmax, cBv[b]))
        end
        vals[roomvars[ri]] = cmax
        roomO[ri] > 0 && (vals[roomO[ri]] = max(0.0, cmax - roomE[ri]))
      end
      for sgid in 1:nSg
        ss = Inf; ee = 0.0; busy = 0.0; hasp = false
        for p in surgpat[sgid]
          blk[p] > 0 || continue
          hasp = true
          ss = min(ss, sv[p] + Tpre[p])
          ee = max(ee, sv[p] + TpreO[p])
          busy += Lwin[p]
        end
        if !hasp
          ss = 0.0; ee = 0.0
        end
        ss = max(ss, 0.0)
        sSof[sgid] > 0 && (vals[sSof[sgid]] = ss)
        eSof[sgid] > 0 && (vals[eSof[sgid]] = ee)
        idof[sgid] > 0 && (vals[idof[sgid]] = max(0.0, ee - ss - busy))
      end
      for (p, pp, jz) in zlist
        zv = 0.0
        if inQ(p) && inQ(pp) && blk[p] > 0 && blk[pp] > 0 && blk[p] != blk[pp]
          zv = (sv[p] + Tpre[p] <= sv[pp] + Tpre[pp]) ? 1.0 : 0.0
        end
        vals[jz] = zv
      end
      return vals
    end
    function decode(seqs::Vector{Vector{Int}})
      ptr = ones(Int, nB)
      btime = copy(S_B)
      kept = [Int[] for _ in 1:nB]
      st = zeros(nQ)
      blk = zeros(Int, nQ)
      sint = [Tuple{Float64,Float64,Int}[] for _ in 1:max(nSg, 1)]
      nb2 = min(nB, length(seqs))
      guard = 0
      while guard < 1000000
        guard += 1
        bb = 0
        bt = Inf
        for b in 1:nb2
          ptr[b] <= length(seqs[b]) || continue
          q = seqs[b][ptr[b]]
          t = inQ(q) ? earliest(q, b, btime[b], sint) : btime[b]
          if t < bt
            bt = t
            bb = b
          end
        end
        bb == 0 && break
        q = seqs[bb][ptr[bb]]
        ptr[bb] += 1
        inQ(q) || continue
        blk[q] == 0 || continue
        elig[q, bb] || continue
        length(kept[bb]) < nK || continue
        feasq(q, bb, bt) || continue
        st[q] = bt
        blk[q] = bb
        push!(kept[bb], q)
        btime[bb] = bt + D[q]
        if surg[q] > 0
          ws = bt + Tpre[q]
          push!(sint[surg[q]], (ws, ws + Lwin[q], bb))
        end
      end
      vals = buildvals(kept, st, blk)
      return kept, score(vals), vals
    end
    function checkvals(vv::Vector{Float64})
      nviol = 0
      fname = ""
      for r in 1:nRows
        acc = 0.0
        ii = rI[r]; cc = rC[r]
        for t in eachindex(ii)
          acc += cc[t] * vv[ii[t]]
        end
        rhs = rR[r]
        tol = 1e-7 + 1e-9 * abs(rhs)
        bad = (rS[r] == 1 && acc > rhs + tol) || (rS[r] == 2 && acc < rhs - tol) || (rS[r] == 3 && abs(acc - rhs) > tol)
        if bad
          nviol += 1
          nviol == 1 && (fname = rN[r])
        end
      end
      for i in 1:nV
        x = vv[i]
        if !isfinite(x) || x < lbv[i] - 1e-9 || x > ubv[i] + 1e-9 || ((isbin[i] || isint[i]) && abs(x - round(x)) > 1e-9)
          nviol += 1
          nviol == 1 && (fname = vnames[i])
        end
      end
      return nviol, fname
    end
    function rawval(d, nm::String)
      d isa AbstractDict || return 0.0
      vv = get(d, nm, nothing)
      return vv isa Real ? Float64(vv) : 0.0
    end
    function seqs_from(d, mode::Int)
      d isa AbstractDict || return [Int[] for _ in 1:nB], 0
      cand = [Tuple{Float64,Float64,Int}[] for _ in 1:nB]
      cnt = 0
      for q in 1:nQ
        isempty(eligB[q]) && continue
        sq = sidx[q] > 0 ? rawval(d, vnames[sidx[q]]) : 0.0
        bb = 0; pos = 0.0
        if mode == 1
          bestv = -1.0
          for b in eligB[q], k in 1:nK
            jj = xa[q, b, k]
            jj == 0 && continue
            vv = rawval(d, vnames[jj])
            if vv >= 0.5 && vv > bestv
              bestv = vv; bb = b; pos = Float64(k)
            end
          end
        else
          tot = 0.0; bestv = 0.0
          for b in eligB[q]
            sb = 0.0; pk = 0.0
            for k in 1:nK
              jj = xa[q, b, k]
              jj == 0 && continue
              vv = max(0.0, rawval(d, vnames[jj]))
              sb += vv; pk += k * vv
            end
            tot += sb
            if sb > bestv + 1e-12
              bestv = sb; bb = b; pos = pk / sb
            end
          end
          tot >= 0.5 || (bb = 0)
        end
        bb == 0 && continue
        push!(cand[bb], (pos, sq, q))
        cnt += 1
      end
      out = [Int[] for _ in 1:nB]
      for b in 1:nB
        sort!(cand[b])
        out[b] = [c3[3] for c3 in cand[b]]
      end
      return out, cnt
    end
    rvd = get(raw_data, "variables", nothing)
    seqs0, nas0 = seqs_from(rvd, 1)
    src = "subproblem"
    if nas0 == 0
      apd = get(raw_data, "aggregate_primal", nothing)
      apv = apd isa AbstractDict ? get(apd, "variables", nothing) : nothing
      sagg, nagg = seqs_from(apv, 2)
      if nagg > 0
        seqs0 = sagg; nas0 = nagg; src = "aggregate"
      end
    end
    kept0, sc0, vals0 = decode(seqs0)
    nv0, fn0 = checkvals(vals0)
    if nv0 > 0
      src = src * "_fallback_empty"
      vals0 = buildvals([Int[] for _ in 1:nB], zeros(nQ), zeros(Int, nQ))
      nve, _ = checkvals(vals0)
      nve > 0 && (vals0 = copy(basevals))
    end
    outv = Dict{String,Float64}()
    for i in 1:nV
      outv[vnames[i]] = vals0[i]
    end
    nask = sum(length(kv) for kv in kept0; init=0)
    return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("source" => src, "lr_assigned" => nas0, "decoded_assigned" => nask, "objective" => sgnobj * sc0, "check_violations" => nv0, "first_violation" => fn0))
  catch err
    vz = Dict{String,Float64}()
    for n in vnames_all
      vz[n] = 0.0
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => vz, "diagnostics" => Dict{String,Any}("error" => first(sprint(showerror, err), 200)))
  end
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
  tstart_imp = time()
  vnames_all = String[String(n) for n in lr.original.variable_names]
  fsout = Dict{String,Float64}()
  for (kf, vf) in feasible_solution
    fsout[string(kf)] = Float64(vf)
  end
  try
    orig = lr.original
    model = orig.model
    vnames = vnames_all
    nV = length(vnames)
    vidx = Dict{String,Int}()
    for i in 1:nV
      vidx[vnames[i]] = i
    end
    refidx = Dict{VariableRef,Int}()
    lbv = fill(-Inf, nV)
    ubv = fill(Inf, nV)
    isbin = falses(nV)
    isint = falses(nV)
    for v in all_variables(model)
      i = get(vidx, name(v), 0)
      i == 0 && continue
      refidx[v] = i
      has_lower_bound(v) && (lbv[i] = Float64(lower_bound(v)))
      has_upper_bound(v) && (ubv[i] = Float64(upper_bound(v)))
      if is_fixed(v)
        lbv[i] = Float64(fix_value(v)); ubv[i] = lbv[i]
      end
      if is_binary(v)
        isbin[i] = true
        lbv[i] = max(lbv[i], 0.0)
        ubv[i] = min(ubv[i], 1.0)
      elseif is_integer(v)
        isint[i] = true
      end
    end
    basevals = zeros(nV)
    for i in 1:nV
      vb = min(max(0.0, lbv[i]), ubv[i])
      if (isbin[i] || isint[i]) && vb != round(vb)
        vb = lbv[i] > 0 ? ceil(vb) : floor(vb)
      end
      basevals[i] = vb
    end
    sgnobj = orig.objective_sense == :Max ? -1.0 : 1.0
    cobj = zeros(nV)
    oc = [0.0]
    ofun = objective_function(model)
    if ofun isa GenericAffExpr
      oc[1] = Float64(ofun.constant)
      for (v, c) in ofun.terms
        jv = get(refidx, v, 0)
        jv > 0 && (cobj[jv] += Float64(c))
      end
    elseif ofun isa VariableRef
      jo = get(refidx, ofun, 0)
      jo > 0 && (cobj[jo] += 1.0)
    end
    objterms = [jt for jt in 1:nV if cobj[jt] != 0.0]
    rI = Vector{Vector{Int}}()
    rC = Vector{Vector{Float64}}()
    rS = Int[]
    rR = Float64[]
    rN = String[]
    for (F, S) in list_of_constraint_types(model)
      isaff = F <: GenericAffExpr
      (isaff || F == VariableRef) || continue
      for cref in all_constraints(model, F, S)
        co = constraint_object(cref)
        fn_ = co.func
        cs = co.set
        sstr = string(typeof(cs))
        sense = 0
        rhs = 0.0
        if occursin("LessThan", sstr)
          sense = 1; rhs = Float64(cs.upper)
        elseif occursin("GreaterThan", sstr)
          sense = 2; rhs = Float64(cs.lower)
        elseif occursin("EqualTo", sstr)
          sense = 3; rhs = Float64(cs.value)
        else
          continue
        end
        ii = Int[]
        cc = Float64[]
        if isaff
          rhs -= Float64(fn_.constant)
          for (v, c) in fn_.terms
            j = get(refidx, v, 0)
            j == 0 && continue
            push!(ii, j); push!(cc, Float64(c))
          end
        else
          j = get(refidx, fn_, 0)
          j == 0 && continue
          push!(ii, j); push!(cc, 1.0)
        end
        push!(rI, ii); push!(rC, cc); push!(rS, sense); push!(rR, rhs)
        push!(rN, string(name(cref)))
      end
    end
    nRows = length(rS)
    xinfo = Dict{Int,NTuple{3,Int}}()
    zlist = NTuple{3,Int}[]
    isxz = falses(nV)
    dims = [0, 0, 0]
    for i in 1:nV
      ps = split(vnames[i], "_")
      if length(ps) == 4 && ps[1] == "x"
        a1 = tryparse(Int, ps[2]); a2 = tryparse(Int, ps[3]); a3 = tryparse(Int, ps[4])
        (a1 === nothing || a2 === nothing || a3 === nothing) && continue
        (a1 > 0 && a2 > 0 && a3 > 0) || continue
        xinfo[i] = (a1, a2, a3)
        isxz[i] = true
        dims[1] = max(dims[1], a1); dims[2] = max(dims[2], a2); dims[3] = max(dims[3], a3)
      elseif length(ps) == 3 && ps[1] == "z"
        a1 = tryparse(Int, ps[2]); a2 = tryparse(Int, ps[3])
        (a1 === nothing || a2 === nothing) && continue
        push!(zlist, (a1, a2, i))
        isxz[i] = true
      end
    end
    nQ = dims[1]; nB = dims[2]; nK = dims[3]
    xa = zeros(Int, nQ, nB, nK)
    for (ix, tq) in xinfo
      xa[tq[1], tq[2], tq[3]] = ix
    end
    tagrows = Dict{String,Vector{Int}}()
    rids = [Int[] for _ in 1:nRows]
    for r in 1:nRows
      ps = split(rN[r], "_")
      length(ps) >= 1 || continue
      okp = true
      idl = Int[]
      for tt in 2:length(ps)
        pv = tryparse(Int, ps[tt])
        if pv === nothing
          okp = false
          break
        end
        push!(idl, pv)
      end
      okp || continue
      rids[r] = idl
      push!(get!(tagrows, String(ps[1]), Int[]), r)
    end
    trows(tg) = get(tagrows, tg, Int[])
    rsg(r) = rS[r] == 1 ? -1.0 : 1.0
    inQ(q) = 1 <= q <= nQ
    inB(b) = 1 <= b <= nB
    sgmax = [0]
    for tg in ("c12", "c13", "c14")
      for r in trows(tg)
        idl = rids[r]
        isempty(idl) || (sgmax[1] = max(sgmax[1], idl[1]))
      end
    end
    nSg = sgmax[1]
    sSof = zeros(Int, nSg); eSof = zeros(Int, nSg); idof = zeros(Int, nSg)
    sidx = zeros(Int, nQ); gidx = zeros(Int, nQ); cPidx = zeros(Int, nQ)
    D = zeros(nQ); Pd = zeros(nQ); Sold = zeros(nQ)
    Tpre = zeros(nQ); TpreO = zeros(nQ); Lwin = zeros(nQ); surg = zeros(Int, nQ)
    elig = falses(nQ, nB)
    S_B = zeros(nB); E_B = fill(Inf, nB); Omb = fill(Inf, nB)
    cBidx = zeros(Int, nB); oBidx = zeros(Int, nB); cRofb = zeros(Int, nB)
    pac = [Inf, Inf]
    oPi = [0]
    for r in trows("c10")
      idl = rids[r]
      (length(idl) == 1 && inQ(idl[1])) || continue
      for j in rI[r]
        isxz[j] || (sidx[idl[1]] = j)
      end
    end
    for r in trows("c15")
      idl = rids[r]
      length(idl) == 3 || continue
      b = idl[1]; q = idl[2]
      (inQ(q) && inB(b)) || continue
      elig[q, b] = true
      sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          xi = get(xinfo, j, (0, 0, 0))
          xi[1] == q && (D[q] = -c)
        elseif j != sidx[q]
          cBidx[b] = j
        end
      end
    end
    for r in trows("c18")
      idl = rids[r]
      length(idl) == 3 || continue
      b = idl[1]; q = idl[2]
      (inQ(q) && inB(b)) || continue
      for j in rI[r]
        (isxz[j] || j == sidx[q]) && continue
        cRofb[b] = j
      end
    end
    for r in trows("c21")
      idl = rids[r]
      (length(idl) == 1 && inQ(idl[1])) || continue
      q = idl[1]; sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          Pd[q] = -c
        elseif j != sidx[q]
          cPidx[q] = j
        end
      end
    end
    for r in trows("c11")
      idl = rids[r]
      (length(idl) == 1 && inQ(idl[1])) || continue
      q = idl[1]; sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          Sold[q] = c
        elseif j != sidx[q]
          gidx[q] = j
        end
      end
    end
    for r in trows("c12")
      idl = rids[r]
      length(idl) == 2 || continue
      sgid = idl[1]; q = idl[2]
      (inQ(q) && 1 <= sgid <= nSg) || continue
      sgn = rsg(r); xc = NaN
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          xc = c
        elseif j != sidx[q]
          sSof[sgid] = j
        end
      end
      surg[q] = sgid
      isnan(xc) || (Tpre[q] = -sgn * rR[r] + xc)
    end
    for r in trows("c13")
      idl = rids[r]
      length(idl) == 2 || continue
      sgid = idl[1]; q = idl[2]
      (inQ(q) && 1 <= sgid <= nSg) || continue
      sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          TpreO[q] = -c
        elseif j != sidx[q]
          eSof[sgid] = j
        end
      end
    end
    for r in trows("c14")
      idl = rids[r]
      length(idl) == 1 || continue
      sgid = idl[1]
      1 <= sgid <= nSg || continue
      sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]; c = sgn * rC[r][t]
        if isxz[j]
          xi = get(xinfo, j, (0, 0, 0))
          inQ(xi[1]) && (Lwin[xi[1]] = c)
        elseif j != sSof[sgid] && j != eSof[sgid]
          idof[sgid] = j
        end
      end
    end
    for r in trows("c6")
      idl = rids[r]
      length(idl) == 2 || continue
      b = idl[1]; q = idl[2]
      (inQ(q) && inB(b)) || continue
      elig[q, b] = true
      sgn = rsg(r)
      for t in eachindex(rI[r])
        j = rI[r][t]
        isxz[j] && (S_B[b] = max(S_B[b], -sgn * rC[r][t]))
      end
    end
    for r in trows("c16")
      idl = rids[r]
      (length(idl) == 1 && inB(idl[1])) || continue
      b = idl[1]; sgn = rsg(r)
      E_B[b] = -sgn * rR[r]
      for j in rI[r]
        (isxz[j] || j == cBidx[b]) && continue
        oBidx[b] = j
      end
    end
    for r in trows("c17")
      idl = rids[r]
      (length(idl) == 1 && inB(idl[1])) || continue
      Omb[idl[1]] = -rsg(r) * rR[r]
    end
    roomvars = sort(unique([jr for jr in cRofb if jr > 0]))
    nR = length(roomvars)
    roomOf = [cRofb[b] > 0 ? something(findfirst(==(cRofb[b]), roomvars), 0) : 0 for b in 1:nB]
    roomE = fill(Inf, nR); roomOm = fill(Inf, nR); roomO = zeros(Int, nR)
    for r in trows("c19")
      sgn = rsg(r)
      rix = 0; oj = 0
      for j in rI[r]
        fr = findfirst(==(j), roomvars)
        if fr !== nothing
          rix = fr
        elseif !isxz[j]
          oj = j
        end
      end
      rix > 0 || continue
      roomE[rix] = -sgn * rR[r]
      roomO[rix] = oj
    end
    for r in trows("c20")
      length(rI[r]) == 1 || continue
      fr = findfirst(==(rI[r][1]), roomO)
      fr === nothing && continue
      roomOm[fr] = -rsg(r) * rR[r]
    end
    for r in trows("c22")
      idl = rids[r]
      (length(idl) == 1 && inQ(idl[1])) || continue
      q = idl[1]
      pac[1] = -rsg(r) * rR[r]
      for j in rI[r]
        (isxz[j] || j == cPidx[q]) && continue
        oPi[1] = j
      end
    end
    for r in trows("c23")
      pac[2] = -rsg(r) * rR[r]
    end
    Qb = [[q for q in 1:nQ if elig[q, b]] for b in 1:nB]
    eligB = [[b for b in 1:nB if elig[q, b]] for q in 1:nQ]
    surgpat = [[p for p in 1:nQ if surg[p] == sgid] for sgid in 1:nSg]
    reward = zeros(nQ)
    for (ix, tq) in xinfo
      reward[tq[1]] = max(reward[tq[1]], -sgnobj * cobj[ix])
    end
    qorder = sort(collect(1:nQ), by = qq -> (-reward[qq], qq))
    function earliest(q::Int, b::Int, tb::Float64, sint::Vector{Vector{Tuple{Float64,Float64,Int}}})
      t = tb
      sq = surg[q]
      if sq > 0
        pre = Tpre[q]
        L = Lwin[q]
        it = 0
        changed = true
        while changed && it < 2000
          changed = false
          it += 1
          for iv in sint[sq]
            iv[3] == b && continue
            ws = t + pre
            if ws < iv[2] - 1e-9 && ws + L > iv[1] + 1e-9
              t = iv[2] - pre
              changed = true
            end
          end
        end
      end
      return t
    end
    function feasq(q::Int, b::Int, t::Float64)
      t + D[q] <= E_B[b] + 1e-9 || return false
      t + Pd[q] <= pac[1] + pac[2] + 1e-9 || return false
      for b2 in eligB[q]
        vv = b2 == b ? t + D[q] : t
        vv <= E_B[b2] + Omb[b2] + 1e-9 || return false
        ri = roomOf[b2]
        if ri > 0
          vv <= roomE[ri] + roomOm[ri] + 1e-9 || return false
        end
      end
      return true
    end
    function score(vv::Vector{Float64})
      acc = oc[1]
      for jt in objterms
        acc += cobj[jt] * vv[jt]
      end
      return sgnobj * acc
    end
    function buildvals(kept::Vector{Vector{Int}}, st::Vector{Float64}, blk::Vector{Int})
      vals = copy(basevals)
      for b in 1:min(nB, length(kept))
        for (k, q) in enumerate(kept[b])
          k <= nK || continue
          jx = xa[q, b, k]
          jx > 0 && (vals[jx] = 1.0)
        end
      end
      sv = zeros(nQ)
      for q in 1:nQ
        blk[q] > 0 && (sv[q] = st[q])
      end
      maxcP = 0.0
      for q in 1:nQ
        sidx[q] > 0 && (vals[sidx[q]] = sv[q])
        if gidx[q] > 0
          vals[gidx[q]] = blk[q] > 0 ? max(0.0, sv[q] - Sold[q]) : 0.0
        end
        cpv = max(0.0, sv[q] + (blk[q] > 0 ? Pd[q] : 0.0))
        cPidx[q] > 0 && (vals[cPidx[q]] = cpv)
        maxcP = max(maxcP, cpv)
      end
      oPi[1] > 0 && (vals[oPi[1]] = max(0.0, maxcP - pac[1]))
      cBv = zeros(nB)
      for b in 1:nB
        cmax = 0.0
        for q in Qb[b]
          cmax = max(cmax, sv[q] + (blk[q] == b ? D[q] : 0.0))
        end
        cBv[b] = cmax
        cBidx[b] > 0 && (vals[cBidx[b]] = cmax)
        oBidx[b] > 0 && (vals[oBidx[b]] = max(0.0, cmax - E_B[b]))
      end
      for ri in 1:nR
        cmax = 0.0
        for b in 1:nB
          roomOf[b] == ri && (cmax = max(cmax, cBv[b]))
        end
        vals[roomvars[ri]] = cmax
        roomO[ri] > 0 && (vals[roomO[ri]] = max(0.0, cmax - roomE[ri]))
      end
      for sgid in 1:nSg
        ss = Inf; ee = 0.0; busy = 0.0; hasp = false
        for p in surgpat[sgid]
          blk[p] > 0 || continue
          hasp = true
          ss = min(ss, sv[p] + Tpre[p])
          ee = max(ee, sv[p] + TpreO[p])
          busy += Lwin[p]
        end
        if !hasp
          ss = 0.0; ee = 0.0
        end
        ss = max(ss, 0.0)
        sSof[sgid] > 0 && (vals[sSof[sgid]] = ss)
        eSof[sgid] > 0 && (vals[eSof[sgid]] = ee)
        idof[sgid] > 0 && (vals[idof[sgid]] = max(0.0, ee - ss - busy))
      end
      for (p, pp, jz) in zlist
        zv = 0.0
        if inQ(p) && inQ(pp) && blk[p] > 0 && blk[pp] > 0 && blk[p] != blk[pp]
          zv = (sv[p] + Tpre[p] <= sv[pp] + Tpre[pp]) ? 1.0 : 0.0
        end
        vals[jz] = zv
      end
      return vals
    end
    function decode2(seqs::Vector{Vector{Int}}, rel::Vector{Float64})
      hasrel = length(rel) == nQ
      ptr = ones(Int, nB)
      btime = copy(S_B)
      kept = [Int[] for _ in 1:nB]
      st = zeros(nQ)
      blk = zeros(Int, nQ)
      sint = [Tuple{Float64,Float64,Int}[] for _ in 1:max(nSg, 1)]
      nb2 = min(nB, length(seqs))
      guard = 0
      while guard < 1000000
        guard += 1
        bb = 0
        bt = Inf
        for b in 1:nb2
          ptr[b] <= length(seqs[b]) || continue
          q = seqs[b][ptr[b]]
          t = btime[b]
          if inQ(q)
            hasrel && (t = max(t, rel[q]))
            t = earliest(q, b, t, sint)
          end
          if t < bt
            bt = t
            bb = b
          end
        end
        bb == 0 && break
        q = seqs[bb][ptr[bb]]
        ptr[bb] += 1
        inQ(q) || continue
        blk[q] == 0 || continue
        elig[q, bb] || continue
        length(kept[bb]) < nK || continue
        feasq(q, bb, bt) || continue
        st[q] = bt
        blk[q] = bb
        push!(kept[bb], q)
        btime[bb] = bt + D[q]
        if surg[q] > 0
          ws = bt + Tpre[q]
          push!(sint[surg[q]], (ws, ws + Lwin[q], bb))
        end
      end
      vals = buildvals(kept, st, blk)
      return kept, score(vals), vals
    end
    decode(seqs::Vector{Vector{Int}}) = decode2(seqs, Float64[])
    function checkvals(vv::Vector{Float64})
      nviol = 0
      fname = ""
      for r in 1:nRows
        acc = 0.0
        ii = rI[r]; cc = rC[r]
        for t in eachindex(ii)
          acc += cc[t] * vv[ii[t]]
        end
        rhs = rR[r]
        tol = 1e-7 + 1e-9 * abs(rhs)
        bad = (rS[r] == 1 && acc > rhs + tol) || (rS[r] == 2 && acc < rhs - tol) || (rS[r] == 3 && abs(acc - rhs) > tol)
        if bad
          nviol += 1
          nviol == 1 && (fname = rN[r])
        end
      end
      for i in 1:nV
        x = vv[i]
        if !isfinite(x) || x < lbv[i] - 1e-9 || x > ubv[i] + 1e-9 || ((isbin[i] || isint[i]) && abs(x - round(x)) > 1e-9)
          nviol += 1
          nviol == 1 && (fname = vnames[i])
        end
      end
      return nviol, fname
    end
    budv = get(primal_cfg, "max_runtime_sec", nothing)
    bud = budv isa Real ? Float64(budv) : 30.0
    dl = [tstart_imp + max(0.2, 0.72 * bud - 1.0)]
    timeup() = time() > dl[1]
    invals = copy(basevals)
    for i in 1:nV
      fv = get(feasible_solution, vnames[i], nothing)
      fv isa Real && (invals[i] = Float64(fv))
    end
    inscore = score(invals)
    tmpq = [Tuple{Int,Int}[] for _ in 1:nB]
    for q in 1:nQ, b in 1:nB, k in 1:nK
      jj = xa[q, b, k]
      (jj > 0 && invals[jj] >= 0.5) && push!(tmpq[b], (k, q))
    end
    seqin = [Int[] for _ in 1:nB]
    for b in 1:nB
      sort!(tmpq[b])
      seqin[b] = [kq[2] for kq in tmpq[b]]
    end
    cpS(SS) = [copy(v) for v in SS]
    curS = Ref{Vector{Vector{Int}}}([Int[] for _ in 1:nB])
    curO = Ref(Inf)
    nev = [0]
    function attempt(ns::Vector{Vector{Int}})
      nev[1] += 1
      k2, o2, _ = decode(ns)
      if o2 < curO[] - 1e-7
        curS[] = k2
        curO[] = o2
        return true
      end
      return false
    end
    function blkpos(S)
      bo = zeros(Int, nQ)
      for b in 1:nB, i in eachindex(S[b])
        bo[S[b][i]] = b
      end
      return bo
    end
    function mv_insert()
      S = curS[]
      bo = blkpos(S)
      for q in qorder
        bo[q] == 0 || continue
        for b in eligB[q]
          length(S[b]) < nK || continue
          for pos in 1:length(S[b]) + 1
            timeup() && return false
            ns = cpS(S)
            insert!(ns[b], pos, q)
            attempt(ns) && return true
          end
        end
      end
      return false
    end
    function mv_replace()
      S = curS[]
      bo = blkpos(S)
      for b in 1:nB, i in eachindex(S[b])
        for u in qorder
          (bo[u] == 0 && elig[u, b]) || continue
          timeup() && return false
          ns = cpS(S)
          ns[b][i] = u
          attempt(ns) && return true
        end
      end
      return false
    end
    function mv_relocate()
      S = curS[]
      for b in 1:nB, i in eachindex(S[b])
        q = S[b][i]
        base = cpS(S)
        deleteat!(base[b], i)
        for b2 in eligB[q]
          (b2 != b && length(base[b2]) >= nK) && continue
          for pos in 1:length(base[b2]) + 1
            (b2 == b && pos == i) && continue
            timeup() && return false
            ns = cpS(base)
            insert!(ns[b2], pos, q)
            attempt(ns) && return true
          end
        end
      end
      return false
    end
    function mv_swap()
      S = curS[]
      lst = Tuple{Int,Int}[]
      for b in 1:nB, i in eachindex(S[b])
        push!(lst, (b, i))
      end
      for a in 1:length(lst), c in a+1:length(lst)
        b1, i1 = lst[a]
        b2, i2 = lst[c]
        q1 = S[b1][i1]; q2 = S[b2][i2]
        (elig[q1, b2] && elig[q2, b1]) || continue
        timeup() && return false
        ns = cpS(S)
        ns[b1][i1] = q2
        ns[b2][i2] = q1
        attempt(ns) && return true
      end
      return false
    end
    function mv_remove()
      S = curS[]
      for b in 1:nB, i in eachindex(S[b])
        timeup() && return false
        ns = cpS(S)
        deleteat!(ns[b], i)
        attempt(ns) && return true
      end
      return false
    end
    function localsearch()
      while !timeup()
        mv_insert() && continue
        mv_replace() && continue
        mv_relocate() && continue
        mv_swap() && continue
        mv_remove() && continue
        break
      end
      return nothing
    end
    rng = [0x9E3779B97F4A7C15]
    function nextr(n::Int)
      rng[1] = rng[1] * 0x5851F42D4C957F2D + 0x14057B7EF767814F
      return Int((rng[1] >> 33) % UInt64(max(n, 1))) + 1
    end
    k0, o0, _ = decode(seqin)
    startscore = o0
    curS[] = k0
    curO[] = o0
    localsearch()
    bestS = Ref(curS[])
    bestO = Ref(curO[])
    nkick = [0]
    while !timeup()
      KS = cpS(bestS[])
      nmv = 1 + nextr(3)
      for _ in 1:nmv
        lst2 = Tuple{Int,Int}[]
        for b in 1:nB, i in eachindex(KS[b])
          push!(lst2, (b, i))
        end
        isempty(lst2) && break
        b1, i1 = lst2[nextr(length(lst2))]
        q1 = KS[b1][i1]
        el = eligB[q1]
        isempty(el) && continue
        b2 = el[nextr(length(el))]
        if nextr(2) == 1 && (b2 == b1 || length(KS[b2]) < nK)
          deleteat!(KS[b1], i1)
          insert!(KS[b2], nextr(length(KS[b2]) + 1), q1)
        else
          isempty(KS[b2]) && continue
          i2 = nextr(length(KS[b2]))
          q2 = KS[b2][i2]
          elig[q2, b1] || continue
          KS[b1][i1] = q2
          KS[b2][i2] = q1
        end
      end
      kk2, oo2, _ = decode(KS)
      curS[] = kk2
      curO[] = oo2
      localsearch()
      if curO[] < bestO[] - 1e-7
        bestS[] = curS[]
        bestO[] = curO[]
      end
      nkick[1] += 1
    end
    dl[1] = tstart_imp + max(0.3, 0.8 * bud - 0.5)
    pS = Ref(cpS(bestS[]))
    pR = Ref(zeros(nQ))
    pk0, pO0, pv0 = decode2(pS[], pR[])
    pS[] = pk0
    pO = Ref(pO0)
    pV = Ref(pv0)
    npol = [0]
    nacc = [0]
    pprog = true
    while pprog && !timeup()
      pprog = false
      PS = pS[]
      pbo = blkpos(PS)
      pst = zeros(nQ)
      for q in 1:nQ
        (pbo[q] > 0 && sidx[q] > 0) && (pst[q] = pV[][sidx[q]])
      end
      pcands = Tuple{Int,Float64}[]
      for q in 1:nQ
        pbo[q] > 0 || continue
        pR[][q] > 0 && push!(pcands, (q, 0.0))
        if gidx[q] > 0 && Sold[q] > pst[q] + 1e-7
          push!(pcands, (q, Sold[q]))
        end
        sq = surg[q]
        sq > 0 || continue
        for p in surgpat[sq]
          (p != q && pbo[p] > 0 && pbo[p] != pbo[q]) || continue
          wsp = pst[p] + Tpre[p]
          for cv in (wsp + Lwin[p] - Tpre[q], wsp - Lwin[q] - Tpre[q])
            cv > pst[q] + 1e-7 && push!(pcands, (q, cv))
          end
        end
      end
      for (q, cv) in pcands
        timeup() && break
        nr = copy(pR[])
        nr[q] = cv
        qk2, qo2, qv2 = decode2(pS[], nr)
        npol[1] += 1
        if qo2 < pO[] - 1e-7
          pS[] = qk2; pR[] = nr; pO[] = qo2; pV[] = qv2
          nacc[1] += 1
          pprog = true
          break
        end
      end
    end
    res_vals = invals
    improved = false
    finO = inscore
    if pO[] < bestO[] - 1e-9 && pO[] < inscore - 1e-7
      nvp, _ = checkvals(pV[])
      if nvp == 0
        res_vals = pV[]
        improved = true
        finO = pO[]
      end
    end
    if !improved && bestO[] < inscore - 1e-7
      _, _, bvv = decode(bestS[])
      nvb, _ = checkvals(bvv)
      if nvb == 0
        res_vals = bvv
        improved = true
        finO = bestO[]
      end
    end
    diag = Dict{String,Any}("improved" => improved, "input_objective" => sgnobj * inscore, "decoded_start" => sgnobj * startscore, "best_objective" => sgnobj * finO, "evals" => nev[1], "kicks" => nkick[1], "polish_evals" => npol[1], "polish_moves" => nacc[1])
    if !improved
      return Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => diag)
    end
    outv = Dict{String,Float64}()
    for i in 1:nV
      outv[vnames[i]] = res_vals[i]
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => diag)
  catch err
    return Dict{String,Any}("method" => "agent_generated", "variables" => fsout, "diagnostics" => Dict{String,Any}("error" => first(sprint(showerror, err), 200)))
  end
end