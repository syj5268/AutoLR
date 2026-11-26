function generated_primal_recovery(lr::LagrangianModel, raw_data::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    tbudget = Float64(get(primal_cfg, "max_runtime_sec", 30.0))
    rec_deadline = t_start + max(0.5, 0.3 * tbudget)
    mdl = lr.original.model
    osgn = lr.original.objective_sense == :Max ? 1.0 : -1.0
    function parse_model(m, sg)
        vinfo = Dict{VariableRef,NTuple{4,Int}}()
        nS = 0
        nP = 0
        nK = 0
        for v in all_variables(m)
            parts = split(name(v), '_')
            length(parts) < 3 && continue
            tag = parts[1]
            if tag == "y" && length(parts) == 3
                a1 = tryparse(Int, parts[2]); b1 = tryparse(Int, parts[3])
                (a1 === nothing || b1 === nothing) && continue
                vinfo[v] = (2, a1 + 1, b1 + 1, 0)
                nS = max(nS, a1 + 1, b1 + 1)
            elseif (tag == "x" || tag == "z" || tag == "w") && length(parts) == 4
                a1 = tryparse(Int, parts[2]); b1 = tryparse(Int, parts[3]); c1 = tryparse(Int, parts[4])
                (a1 === nothing || b1 === nothing || c1 === nothing) && continue
                if tag == "x"
                    vinfo[v] = (1, a1 + 1, b1 + 1, c1 + 1)
                    nS = max(nS, a1 + 1, b1 + 1); nP = max(nP, c1 + 1)
                else
                    vinfo[v] = (tag == "z" ? 3 : 4, a1 + 1, b1 + 1, c1 + 1)
                    nS = max(nS, a1 + 1); nP = max(nP, b1 + 1); nK = max(nK, c1 + 1)
                end
            end
        end
        nS = max(nS, 1); nP = max(nP, 1); nK = max(nK, 1)
        sArr = zeros(nS, nP, nK)
        dArr = fill(Inf, nS, nP, nK)
        zArr = zeros(nS, nP, nK)
        wArr = zeros(nS, nP, nK)
        xArr = zeros(nS, nS, nP)
        cArr = fill(NaN, nS, nP)
        aArr = fill(Inf, nS)
        bArr = zeros(Int, nS)
        ofun = objective_function(m)
        for (v, cf) in ofun.terms
            vi = get(vinfo, v, (0, 0, 0, 0))
            if vi[1] == 1
                xArr[vi[2], vi[3], vi[4]] += sg * cf
            elseif vi[1] == 3
                zArr[vi[2], vi[3], vi[4]] += sg * cf
            elseif vi[1] == 4
                wArr[vi[2], vi[3], vi[4]] += sg * cf
            end
        end
        for (F, S) in list_of_constraint_types(m)
            F == AffExpr || continue
            isle = S == MOI.LessThan{Float64}
            iseq = S == MOI.EqualTo{Float64}
            (isle || iseq) || continue
            for cref in all_constraints(m, F, S)
                co = constraint_object(cref)
                fn = co.func
                rhs = MOI.constant(co.set) - fn.constant
                cx = 0; cy = 0; cz = 0; cw = 0
                for (v, cf) in fn.terms
                    tt = get(vinfo, v, (0, 0, 0, 0))[1]
                    if tt == 1
                        cx += 1
                    elseif tt == 2
                        cy += 1
                    elseif tt == 3
                        cz += 1
                    elseif tt == 4
                        cw += 1
                    end
                end
                if iseq
                    if cw == 1 && cy == 0 && cz == 0 && cx > 0
                        wcf = 0.0; wk = 0; wp = 0
                        for (v, cf) in fn.terms
                            vi = get(vinfo, v, (0, 0, 0, 0))
                            if vi[1] == 4
                                wcf = cf; wp = vi[3]; wk = vi[4]
                            end
                        end
                        if wcf != 0.0
                            for (v, cf) in fn.terms
                                vi = get(vinfo, v, (0, 0, 0, 0))
                                if vi[1] == 1 && vi[4] == wp
                                    sArr[vi[2], wp, wk] = -cf / wcf
                                end
                            end
                        end
                    end
                else
                    if cz == 1 && cx == 0 && cy == 0 && cw == 0
                        for (v, cf) in fn.terms
                            vi = get(vinfo, v, (0, 0, 0, 0))
                            if vi[1] == 3 && cf > 0
                                dArr[vi[2], vi[3], vi[4]] = min(dArr[vi[2], vi[3], vi[4]], rhs / cf)
                            end
                        end
                    elseif cx > 0 && cy == 0 && cz == 0 && cw == 0
                        src1 = 0
                        for (v, cf) in fn.terms
                            vi = get(vinfo, v, (0, 0, 0, 0))
                            if vi[1] == 1 && vi[2] != vi[3]
                                src1 = vi[2]
                                cArr[vi[2], vi[4]] = cf
                            end
                        end
                        if src1 > 0
                            aArr[src1] = min(aArr[src1], rhs)
                        end
                    elseif cy > 0 && cx == 0 && cz == 0 && cw == 0
                        src2 = 0; mc = 0.0
                        for (v, cf) in fn.terms
                            vi = get(vinfo, v, (0, 0, 0, 0))
                            if vi[1] == 2
                                src2 = vi[2]; mc = max(mc, cf)
                            end
                        end
                        if src2 > 0 && mc > 0
                            bArr[src2] = max(0, floor(Int, min(rhs / mc + 1e-9, Float64(nS))))
                        end
                    end
                end
            end
        end
        for (v, vi) in vinfo
            if vi[1] == 3 && has_upper_bound(v)
                dArr[vi[2], vi[3], vi[4]] = min(dArr[vi[2], vi[3], vi[4]], upper_bound(v))
            end
        end
        for i in 1:nS, p in 1:nP
            if isnan(cArr[i, p])
                tot = 0.0
                for k in 1:nK
                    tot += sArr[i, p, k]
                end
                cArr[i, p] = tot
            end
        end
        return (n=nS, np=nP, nk=nK, s=sArr, d=dArr, zc=zArr, wc=wArr, xc=xArr, capc=cArr, A=aArr, B=bArr)
    end
    PD = parse_model(mdl, osgn)
    N = PD.n
    NP = PD.np
    NK = PD.nk
    SS = PD.s
    DD = PD.d
    ZC = PD.zc
    WC = PD.wc
    XC = PD.xc
    CAPC = PD.capc
    AC = PD.A
    BC = PD.B
    fv(j, p, k, wv) = (ZC[j, p, k] > 0.0 ? ZC[j, p, k] * min(DD[j, p, k], wv) : 0.0) + WC[j, p, k] * wv
    function fullobj(st)
        o = 0.0
        for j in 1:N, p in 1:NP, k in 1:NK
            o += fv(j, p, k, st.w[j, p, k])
        end
        for i in 1:N, p in 1:NP
            o += XC[i, st.dest[i, p], p]
        end
        return o
    end
    function buildstate(dsrc)
        dst = Matrix{Int}(undef, N, NP)
        wa = zeros(N, NP, NK); ca = zeros(N); la = zeros(Int, N, N); na = zeros(Int, N)
        for i in 1:N, p in 1:NP
            j = dsrc[i, p]
            dst[i, p] = j
            for k in 1:NK
                wa[j, p, k] += SS[i, p, k]
            end
            if j != i
                ca[i] += CAPC[i, p]
                la[i, j] += 1
                if la[i, j] == 1
                    na[i] += 1
                end
            end
        end
        stn = (dest=dst, w=wa, cap=ca, lk=la, nl=na, obj=[0.0])
        stn.obj[1] = fullobj(stn)
        return stn
    end
    function movedelta(st, i, p, b)
        a0 = st.dest[i, p]
        a0 == b && return 0.0
        g = XC[i, b, p] - XC[i, a0, p]
        wst = st.w
        for k in 1:NK
            sv = SS[i, p, k]
            sv == 0.0 && continue
            wa = wst[a0, p, k]; wb = wst[b, p, k]
            g += fv(a0, p, k, wa - sv) - fv(a0, p, k, wa) + fv(b, p, k, wb + sv) - fv(b, p, k, wb)
        end
        return g
    end
    function apply!(st, i, p, b)
        a0 = st.dest[i, p]
        a0 == b && return nothing
        st.obj[1] += movedelta(st, i, p, b)
        wst = st.w
        for k in 1:NK
            sv = SS[i, p, k]
            if sv != 0.0
                wst[a0, p, k] -= sv
                wst[b, p, k] += sv
            end
        end
        if a0 != i
            st.cap[i] -= CAPC[i, p]
            st.lk[i, a0] -= 1
            if st.lk[i, a0] == 0
                st.nl[i] -= 1
            end
        end
        if b != i
            st.cap[i] += CAPC[i, p]
            st.lk[i, b] += 1
            if st.lk[i, b] == 1
                st.nl[i] += 1
            end
        end
        st.dest[i, p] = b
        return nothing
    end
    function evalcand!(st, i, p, cb, cbb, cpr, lam)
        cb[i, p] = -Inf; cbb[i, p] = 0; cpr[i, p] = -Inf
        st.dest[i, p] == i || return nothing
        c0 = CAPC[i, p]
        st.cap[i] + c0 <= AC[i] + 1e-7 || return nothing
        canlink = st.nl[i] < BC[i]
        wst = st.w
        home = -XC[i, i, p]
        anys = false
        for k in 1:NK
            sv = SS[i, p, k]
            sv == 0.0 && continue
            anys = true
            wh = wst[i, p, k]
            home += fv(i, p, k, wh - sv) - fv(i, p, k, wh)
        end
        anys || return nothing
        b1 = -Inf; b2 = -Inf; bb = 0
        for b in 1:N
            b == i && continue
            (canlink || st.lk[i, b] > 0) || continue
            g = home + XC[i, b, p]
            for k in 1:NK
                sv = SS[i, p, k]
                sv == 0.0 && continue
                wb = wst[b, p, k]
                g += fv(b, p, k, wb + sv) - fv(b, p, k, wb)
            end
            if g > b1
                b2 = b1; b1 = g; bb = b
            elseif g > b2
                b2 = g
            end
        end
        bb == 0 && return nothing
        cb[i, p] = b1; cbb[i, p] = bb
        cpr[i, p] = b1 + lam * (b1 - max(b2, 0.0))
        return nothing
    end
    function recreate!(st, Rv, lam, cb, cbb, cpr, dl)
        for i in Rv, p in 1:NP
            evalcand!(st, i, p, cb, cbb, cpr, lam)
        end
        cnt = 0
        while true
            bi = 0; bp = 0; bv = -Inf
            for i in Rv, p in 1:NP
                if cb[i, p] > 1e-9 && cpr[i, p] > bv
                    bv = cpr[i, p]; bi = i; bp = p
                end
            end
            bi == 0 && break
            apply!(st, bi, bp, cbb[bi, bp])
            for i in Rv
                evalcand!(st, i, bp, cb, cbb, cpr, lam)
            end
            for p in 1:NP
                p == bp && continue
                evalcand!(st, bi, p, cb, cbb, cpr, lam)
            end
            cnt += 1
            if (cnt & 7) == 0 && time() > dl
                break
            end
        end
        return cnt
    end
    function build_output(st)
        vals = Dict{String,Float64}()
        for nm in lr.original.variable_names
            pr = split(nm, '_')
            val = 0.0
            if length(pr) == 4 && (pr[1] == "x" || pr[1] == "z" || pr[1] == "w")
                a1 = tryparse(Int, pr[2]); b1 = tryparse(Int, pr[3]); c1 = tryparse(Int, pr[4])
                if a1 !== nothing && b1 !== nothing && c1 !== nothing
                    a1 += 1; b1 += 1; c1 += 1
                    if pr[1] == "x"
                        if 1 <= a1 <= N && 1 <= c1 <= NP
                            val = st.dest[a1, c1] == b1 ? 1.0 : 0.0
                        end
                    elseif 1 <= a1 <= N && 1 <= b1 <= NP && 1 <= c1 <= NK
                        wv = st.w[a1, b1, c1]
                        if pr[1] == "w"
                            val = wv
                        else
                            val = ZC[a1, b1, c1] > 0.0 ? max(0.0, min(DD[a1, b1, c1], wv)) : 0.0
                        end
                    end
                end
            elseif length(pr) == 3 && pr[1] == "y"
                a1 = tryparse(Int, pr[2]); b1 = tryparse(Int, pr[3])
                if a1 !== nothing && b1 !== nothing
                    a1 += 1; b1 += 1
                    if 1 <= a1 <= N && 1 <= b1 <= N && a1 != b1
                        val = st.lk[a1, b1] > 0 ? 1.0 : 0.0
                    end
                end
            end
            vals[nm] = val
        end
        return vals
    end
    cbA = fill(-Inf, N, NP)
    cbbA = zeros(Int, N, NP)
    cprA = fill(-Inf, N, NP)
    stR = buildstate([i for i in 1:N, p in 1:NP])
    recreate!(stR, collect(1:N), 0.0, cbA, cbbA, cprA, rec_deadline)
    fin = buildstate(stR.dest)
    return Dict{String,Any}("method" => "agent_generated", "variables" => build_output(fin), "diagnostics" => Dict{String,Any}("obj" => osgn * fin.obj[1]))
end

function generated_primal_improvement(lr::LagrangianModel, raw_data::Dict, feasible_solution::Dict; optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict{String,Any}
    t_start = time()
    tbudget = Float64(get(primal_cfg, "max_runtime_sec", 20.0))
    imp_deadline = t_start + max(0.2, 0.88 * tbudget - 0.3)
    mdl = lr.original.model
    osgn = lr.original.objective_sense == :Max ? 1.0 : -1.0
    function parse_model(m, sg)
        vinfo = Dict{VariableRef,NTuple{4,Int}}()
        nS = 0
        nP = 0
        nK = 0
        for v in all_variables(m)
            parts = split(name(v), '_')
            length(parts) < 3 && continue
            tag = parts[1]
            if tag == "y" && length(parts) == 3
                a1 = tryparse(Int, parts[2]); b1 = tryparse(Int, parts[3])
                (a1 === nothing || b1 === nothing) && continue
                vinfo[v] = (2, a1 + 1, b1 + 1, 0)
                nS = max(nS, a1 + 1, b1 + 1)
            elseif (tag == "x" || tag == "z" || tag == "w") && length(parts) == 4
                a1 = tryparse(Int, parts[2]); b1 = tryparse(Int, parts[3]); c1 = tryparse(Int, parts[4])
                (a1 === nothing || b1 === nothing || c1 === nothing) && continue
                if tag == "x"
                    vinfo[v] = (1, a1 + 1, b1 + 1, c1 + 1)
                    nS = max(nS, a1 + 1, b1 + 1); nP = max(nP, c1 + 1)
                else
                    vinfo[v] = (tag == "z" ? 3 : 4, a1 + 1, b1 + 1, c1 + 1)
                    nS = max(nS, a1 + 1); nP = max(nP, b1 + 1); nK = max(nK, c1 + 1)
                end
            end
        end
        nS = max(nS, 1); nP = max(nP, 1); nK = max(nK, 1)
        sArr = zeros(nS, nP, nK)
        dArr = fill(Inf, nS, nP, nK)
        zArr = zeros(nS, nP, nK)
        wArr = zeros(nS, nP, nK)
        xArr = zeros(nS, nS, nP)
        cArr = fill(NaN, nS, nP)
        aArr = fill(Inf, nS)
        bArr = zeros(Int, nS)
        ofun = objective_function(m)
        for (v, cf) in ofun.terms
            vi = get(vinfo, v, (0, 0, 0, 0))
            if vi[1] == 1
                xArr[vi[2], vi[3], vi[4]] += sg * cf
            elseif vi[1] == 3
                zArr[vi[2], vi[3], vi[4]] += sg * cf
            elseif vi[1] == 4
                wArr[vi[2], vi[3], vi[4]] += sg * cf
            end
        end
        for (F, S) in list_of_constraint_types(m)
            F == AffExpr || continue
            isle = S == MOI.LessThan{Float64}
            iseq = S == MOI.EqualTo{Float64}
            (isle || iseq) || continue
            for cref in all_constraints(m, F, S)
                co = constraint_object(cref)
                fn = co.func
                rhs = MOI.constant(co.set) - fn.constant
                cx = 0; cy = 0; cz = 0; cw = 0
                for (v, cf) in fn.terms
                    tt = get(vinfo, v, (0, 0, 0, 0))[1]
                    if tt == 1
                        cx += 1
                    elseif tt == 2
                        cy += 1
                    elseif tt == 3
                        cz += 1
                    elseif tt == 4
                        cw += 1
                    end
                end
                if iseq
                    if cw == 1 && cy == 0 && cz == 0 && cx > 0
                        wcf = 0.0; wk = 0; wp = 0
                        for (v, cf) in fn.terms
                            vi = get(vinfo, v, (0, 0, 0, 0))
                            if vi[1] == 4
                                wcf = cf; wp = vi[3]; wk = vi[4]
                            end
                        end
                        if wcf != 0.0
                            for (v, cf) in fn.terms
                                vi = get(vinfo, v, (0, 0, 0, 0))
                                if vi[1] == 1 && vi[4] == wp
                                    sArr[vi[2], wp, wk] = -cf / wcf
                                end
                            end
                        end
                    end
                else
                    if cz == 1 && cx == 0 && cy == 0 && cw == 0
                        for (v, cf) in fn.terms
                            vi = get(vinfo, v, (0, 0, 0, 0))
                            if vi[1] == 3 && cf > 0
                                dArr[vi[2], vi[3], vi[4]] = min(dArr[vi[2], vi[3], vi[4]], rhs / cf)
                            end
                        end
                    elseif cx > 0 && cy == 0 && cz == 0 && cw == 0
                        src1 = 0
                        for (v, cf) in fn.terms
                            vi = get(vinfo, v, (0, 0, 0, 0))
                            if vi[1] == 1 && vi[2] != vi[3]
                                src1 = vi[2]
                                cArr[vi[2], vi[4]] = cf
                            end
                        end
                        if src1 > 0
                            aArr[src1] = min(aArr[src1], rhs)
                        end
                    elseif cy > 0 && cx == 0 && cz == 0 && cw == 0
                        src2 = 0; mc = 0.0
                        for (v, cf) in fn.terms
                            vi = get(vinfo, v, (0, 0, 0, 0))
                            if vi[1] == 2
                                src2 = vi[2]; mc = max(mc, cf)
                            end
                        end
                        if src2 > 0 && mc > 0
                            bArr[src2] = max(0, floor(Int, min(rhs / mc + 1e-9, Float64(nS))))
                        end
                    end
                end
            end
        end
        for (v, vi) in vinfo
            if vi[1] == 3 && has_upper_bound(v)
                dArr[vi[2], vi[3], vi[4]] = min(dArr[vi[2], vi[3], vi[4]], upper_bound(v))
            end
        end
        for i in 1:nS, p in 1:nP
            if isnan(cArr[i, p])
                tot = 0.0
                for k in 1:nK
                    tot += sArr[i, p, k]
                end
                cArr[i, p] = tot
            end
        end
        return (n=nS, np=nP, nk=nK, s=sArr, d=dArr, zc=zArr, wc=wArr, xc=xArr, capc=cArr, A=aArr, B=bArr)
    end
    PD = parse_model(mdl, osgn)
    N = PD.n
    NP = PD.np
    NK = PD.nk
    SS = PD.s
    DD = PD.d
    ZC = PD.zc
    WC = PD.wc
    XC = PD.xc
    CAPC = PD.capc
    AC = PD.A
    BC = PD.B
    fv(j, p, k, wv) = (ZC[j, p, k] > 0.0 ? ZC[j, p, k] * min(DD[j, p, k], wv) : 0.0) + WC[j, p, k] * wv
    function fullobj(st)
        o = 0.0
        for j in 1:N, p in 1:NP, k in 1:NK
            o += fv(j, p, k, st.w[j, p, k])
        end
        for i in 1:N, p in 1:NP
            o += XC[i, st.dest[i, p], p]
        end
        return o
    end
    function buildstate(dsrc)
        dst = Matrix{Int}(undef, N, NP)
        wa = zeros(N, NP, NK); ca = zeros(N); la = zeros(Int, N, N); na = zeros(Int, N)
        for i in 1:N, p in 1:NP
            j = dsrc[i, p]
            dst[i, p] = j
            for k in 1:NK
                wa[j, p, k] += SS[i, p, k]
            end
            if j != i
                ca[i] += CAPC[i, p]
                la[i, j] += 1
                if la[i, j] == 1
                    na[i] += 1
                end
            end
        end
        stn = (dest=dst, w=wa, cap=ca, lk=la, nl=na, obj=[0.0])
        stn.obj[1] = fullobj(stn)
        return stn
    end
    function copystate!(ta, tb)
        copyto!(ta.dest, tb.dest); copyto!(ta.w, tb.w); copyto!(ta.cap, tb.cap)
        copyto!(ta.lk, tb.lk); copyto!(ta.nl, tb.nl); ta.obj[1] = tb.obj[1]
        return nothing
    end
    function movedelta(st, i, p, b)
        a0 = st.dest[i, p]
        a0 == b && return 0.0
        g = XC[i, b, p] - XC[i, a0, p]
        wst = st.w
        for k in 1:NK
            sv = SS[i, p, k]
            sv == 0.0 && continue
            wa = wst[a0, p, k]; wb = wst[b, p, k]
            g += fv(a0, p, k, wa - sv) - fv(a0, p, k, wa) + fv(b, p, k, wb + sv) - fv(b, p, k, wb)
        end
        return g
    end
    function apply!(st, i, p, b)
        a0 = st.dest[i, p]
        a0 == b && return nothing
        st.obj[1] += movedelta(st, i, p, b)
        wst = st.w
        for k in 1:NK
            sv = SS[i, p, k]
            if sv != 0.0
                wst[a0, p, k] -= sv
                wst[b, p, k] += sv
            end
        end
        if a0 != i
            st.cap[i] -= CAPC[i, p]
            st.lk[i, a0] -= 1
            if st.lk[i, a0] == 0
                st.nl[i] -= 1
            end
        end
        if b != i
            st.cap[i] += CAPC[i, p]
            st.lk[i, b] += 1
            if st.lk[i, b] == 1
                st.nl[i] += 1
            end
        end
        st.dest[i, p] = b
        return nothing
    end
    function evalcand!(st, i, p, cb, cbb, cpr, lam)
        cb[i, p] = -Inf; cbb[i, p] = 0; cpr[i, p] = -Inf
        st.dest[i, p] == i || return nothing
        c0 = CAPC[i, p]
        st.cap[i] + c0 <= AC[i] + 1e-7 || return nothing
        canlink = st.nl[i] < BC[i]
        wst = st.w
        home = -XC[i, i, p]
        anys = false
        for k in 1:NK
            sv = SS[i, p, k]
            sv == 0.0 && continue
            anys = true
            wh = wst[i, p, k]
            home += fv(i, p, k, wh - sv) - fv(i, p, k, wh)
        end
        anys || return nothing
        b1 = -Inf; b2 = -Inf; bb = 0
        for b in 1:N
            b == i && continue
            (canlink || st.lk[i, b] > 0) || continue
            g = home + XC[i, b, p]
            for k in 1:NK
                sv = SS[i, p, k]
                sv == 0.0 && continue
                wb = wst[b, p, k]
                g += fv(b, p, k, wb + sv) - fv(b, p, k, wb)
            end
            if g > b1
                b2 = b1; b1 = g; bb = b
            elseif g > b2
                b2 = g
            end
        end
        bb == 0 && return nothing
        cb[i, p] = b1; cbb[i, p] = bb
        cpr[i, p] = b1 + lam * (b1 - max(b2, 0.0))
        return nothing
    end
    function recreate!(st, Rv, lam, cb, cbb, cpr, dl)
        for i in Rv, p in 1:NP
            evalcand!(st, i, p, cb, cbb, cpr, lam)
        end
        cnt = 0
        while true
            bi = 0; bp = 0; bv = -Inf
            for i in Rv, p in 1:NP
                if cb[i, p] > 1e-9 && cpr[i, p] > bv
                    bv = cpr[i, p]; bi = i; bp = p
                end
            end
            bi == 0 && break
            apply!(st, bi, bp, cbb[bi, bp])
            for i in Rv
                evalcand!(st, i, bp, cb, cbb, cpr, lam)
            end
            for p in 1:NP
                p == bp && continue
                evalcand!(st, bi, p, cb, cbb, cpr, lam)
            end
            cnt += 1
            if (cnt & 7) == 0 && time() > dl
                break
            end
        end
        return cnt
    end
    function build_output(st)
        vals = Dict{String,Float64}()
        for nm in lr.original.variable_names
            pr = split(nm, '_')
            val = 0.0
            if length(pr) == 4 && (pr[1] == "x" || pr[1] == "z" || pr[1] == "w")
                a1 = tryparse(Int, pr[2]); b1 = tryparse(Int, pr[3]); c1 = tryparse(Int, pr[4])
                if a1 !== nothing && b1 !== nothing && c1 !== nothing
                    a1 += 1; b1 += 1; c1 += 1
                    if pr[1] == "x"
                        if 1 <= a1 <= N && 1 <= c1 <= NP
                            val = st.dest[a1, c1] == b1 ? 1.0 : 0.0
                        end
                    elseif 1 <= a1 <= N && 1 <= b1 <= NP && 1 <= c1 <= NK
                        wv = st.w[a1, b1, c1]
                        if pr[1] == "w"
                            val = wv
                        else
                            val = ZC[a1, b1, c1] > 0.0 ? max(0.0, min(DD[a1, b1, c1], wv)) : 0.0
                        end
                    end
                end
            elseif length(pr) == 3 && pr[1] == "y"
                a1 = tryparse(Int, pr[2]); b1 = tryparse(Int, pr[3])
                if a1 !== nothing && b1 !== nothing
                    a1 += 1; b1 += 1
                    if 1 <= a1 <= N && 1 <= b1 <= N && a1 != b1
                        val = st.lk[a1, b1] > 0 ? 1.0 : 0.0
                    end
                end
            end
            vals[nm] = val
        end
        return vals
    end
    function rnd!(rg, mm)
        rg[1] = rg[1] * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        return Int((rg[1] >> 33) % UInt64(mm)) + 1
    end
    cbA = fill(-Inf, N, NP)
    cbbA = zeros(Int, N, NP)
    cprA = fill(-Inf, N, NP)
    curd = zeros(Int, NP)
    hl = zeros(NP)
    gm = zeros(N, NP)
    avail = fill(true, NP)
    usedj = fill(false, N)
    newd = zeros(Int, NP)
    items = zeros(Int, NP)
    selc = fill(false, NP)
    selb = fill(false, NP)
    unl = fill(false, N)
    capint = zeros(Int, N)
    wtp = zeros(Int, N, NP)
    for i in 1:N
        if !isfinite(AC[i])
            unl[i] = true
        else
            capv = AC[i] + 1e-7
            allint = true
            for p in 1:NP
                if abs(CAPC[i, p] - round(CAPC[i, p])) > 1e-9
                    allint = false
                end
            end
            gs = (allint && capv <= 4000.0) ? 1.0 : max(capv / 4000.0, 1e-9)
            capint[i] = capv < 0 ? -1 : floor(Int, capv / gs + 1e-9)
            for p in 1:NP
                wtp[i, p] = gs == 1.0 ? max(0, ceil(Int, CAPC[i, p] - 1e-9)) : max(0, ceil(Int, CAPC[i, p] / gs - 1e-12))
            end
        end
    end
    maxc = max(1, maximum(capint) + 1)
    dp = zeros(maxc + 1)
    keep = fill(false, NP, maxc + 1)
    function knap(i, j, n, cap)
        for c in 0:cap
            dp[c + 1] = 0.0
        end
        for t in 1:n
            p = items[t]; wt = wtp[i, p]; g = gm[j, p]
            for c in cap:-1:0
                if c >= wt
                    v = dp[c - wt + 1] + g
                    if v > dp[c + 1]
                        dp[c + 1] = v; keep[t, c + 1] = true
                    else
                        keep[t, c + 1] = false
                    end
                else
                    keep[t, c + 1] = false
                end
            end
        end
        fill!(selc, false)
        c = cap
        for t in n:-1:1
            if keep[t, c + 1]
                p = items[t]
                selc[p] = true
                c -= wtp[i, p]
            end
        end
        return dp[cap + 1]
    end
    function br!(st, i, strict)
        BC[i] <= 0 && return false
        ob = st.obj[1]
        for p in 1:NP
            curd[p] = st.dest[i, p]
        end
        for p in 1:NP
            if curd[p] != i
                apply!(st, i, p, i)
            end
        end
        curval = ob - st.obj[1]
        wst = st.w
        for p in 1:NP
            h0 = -XC[i, i, p]
            for k in 1:NK
                sv = SS[i, p, k]
                sv == 0.0 && continue
                wh = wst[i, p, k]
                h0 += fv(i, p, k, wh - sv) - fv(i, p, k, wh)
            end
            hl[p] = h0
        end
        for j in 1:N
            j == i && continue
            for p in 1:NP
                g = hl[p] + XC[i, j, p]
                anys = false
                for k in 1:NK
                    sv = SS[i, p, k]
                    sv == 0.0 && continue
                    anys = true
                    wb = wst[j, p, k]
                    g += fv(j, p, k, wb + sv) - fv(j, p, k, wb)
                end
                gm[j, p] = anys ? g : -Inf
            end
        end
        for p in 1:NP
            avail[p] = true
            newd[p] = i
        end
        fill!(usedj, false)
        capR = capint[i]
        ul = unl[i]
        newval = 0.0
        for t in 1:min(BC[i], N - 1)
            bestv = 1e-9
            bestj = 0
            for j in 1:N
                (j == i || usedj[j]) && continue
                ub = 0.0
                wsum = 0
                n = 0
                for p in 1:NP
                    if avail[p] && gm[j, p] > 1e-9 && (ul || wtp[i, p] <= capR)
                        n += 1
                        items[n] = p
                        ub += gm[j, p]
                        wsum += wtp[i, p]
                    end
                end
                (n == 0 || ub <= bestv) && continue
                if ul || wsum <= capR
                    bestv = ub
                    bestj = j
                    fill!(selb, false)
                    for q in 1:n
                        selb[items[q]] = true
                    end
                else
                    val = knap(i, j, n, capR)
                    if val > bestv
                        bestv = val
                        bestj = j
                        copyto!(selb, selc)
                    end
                end
            end
            bestj == 0 && break
            usedj[bestj] = true
            newval += bestv
            for p in 1:NP
                if selb[p]
                    newd[p] = bestj
                    avail[p] = false
                    capR -= wtp[i, p]
                end
            end
        end
        thr = strict ? 1e-7 : -1e-9
        if newval > curval + thr
            for p in 1:NP
                if newd[p] != i
                    apply!(st, i, p, newd[p])
                end
            end
            if st.cap[i] > AC[i] + 1e-7 || st.nl[i] > BC[i]
                for p in 1:NP
                    apply!(st, i, p, curd[p])
                end
                return false
            end
            return newval > curval + 1e-7
        end
        for p in 1:NP
            if curd[p] != i
                apply!(st, i, p, curd[p])
            end
        end
        return false
    end
    function bcd!(st, dl)
        improved = true
        while improved
            improved = false
            for i in 1:N
                time() > dl && return nothing
                if br!(st, i, true)
                    improved = true
                end
            end
        end
        return nothing
    end
    fs = feasible_solution
    zin = 0.0
    for (v, cf) in objective_function(mdl).terms
        zin += osgn * cf * Float64(get(fs, name(v), 0.0))
    end
    dd0 = [i for i in 1:N, p in 1:NP]
    for i in 1:N, p in 1:NP, j in 1:N
        if Float64(get(fs, string("x_", i - 1, "_", j - 1, "_", p - 1), 0.0)) > 0.5
            dd0[i, p] = j
        end
    end
    stC = buildstate(dd0)
    okst = true
    for i in 1:N
        if stC.cap[i] > AC[i] + 1e-6 || stC.nl[i] > BC[i]
            okst = false
        end
    end
    if !okst
        stC = buildstate([i for i in 1:N, p in 1:NP])
        recreate!(stC, collect(1:N), 0.0, cbA, cbbA, cprA, imp_deadline)
    end
    bcd!(stC, imp_deadline)
    stB = buildstate(stC.dest)
    stW = buildstate(stC.dest)
    rng = UInt64[0x2545f4914f6cdd1d]
    T0 = 0.001 * max(abs(stC.obj[1]), 1.0)
    qmax = max(2, min(N, 2 + div(N, 8)))
    lamv = [0.0, 0.5, 1.0]
    smark = zeros(Int, N)
    dmark = zeros(Int, N)
    Rl = Int[]
    function clearout!(st, i)
        for p in 1:NP
            if st.dest[i, p] != i
                apply!(st, i, p, i)
            end
        end
        return nothing
    end
    function addsrc!(st, i, it)
        if smark[i] != it
            smark[i] = it
            push!(Rl, i)
        end
        clearout!(st, i)
        return nothing
    end
    iter = 0
    lastimp = 0
    lns_start = time()
    span = max(1e-3, imp_deadline - lns_start)
    while true
        tnow = time()
        tnow >= imp_deadline && break
        iter += 1
        frac = min(1.0, (tnow - lns_start) / span)
        thr = T0 * (1.0 - frac)
        copystate!(stW, stC)
        empty!(Rl)
        q = rnd!(rng, qmax)
        dt = rnd!(rng, 3)
        if dt == 1
            for _ in 1:(q + 1)
                addsrc!(stW, rnd!(rng, N), iter)
            end
        elseif dt == 2
            for _ in 1:q
                j0 = rnd!(rng, N)
                dmark[j0] == iter && continue
                dmark[j0] = iter
                for i in 1:N
                    i == j0 && continue
                    hit = false
                    for p in 1:NP
                        if stW.dest[i, p] == j0
                            apply!(stW, i, p, i)
                            hit = true
                        end
                    end
                    if hit && smark[i] != iter
                        smark[i] = iter
                        push!(Rl, i)
                    end
                end
                if smark[j0] != iter
                    smark[j0] = iter
                    push!(Rl, j0)
                end
            end
        else
            i0 = rnd!(rng, N)
            j0 = 0
            for p in 1:NP
                if stW.dest[i0, p] != i0
                    j0 = stW.dest[i0, p]
                    break
                end
            end
            if j0 == 0
                j0 = rnd!(rng, N)
            end
            addsrc!(stW, i0, iter)
            for i in 1:N
                i == j0 && continue
                for p in 1:NP
                    if stW.dest[i, p] == j0
                        addsrc!(stW, i, iter)
                        break
                    end
                end
            end
            addsrc!(stW, j0, iter)
            for _ in 1:(q - 1)
                addsrc!(stW, rnd!(rng, N), iter)
            end
        end
        nR = length(Rl)
        for t in nR:-1:2
            u = rnd!(rng, t)
            Rl[t], Rl[u] = Rl[u], Rl[t]
        end
        if rnd!(rng, 3) <= 2
            for i in Rl
                br!(stW, i, false)
            end
            for i in Rl
                br!(stW, i, true)
            end
            recreate!(stW, Rl, 0.0, cbA, cbbA, cprA, imp_deadline)
        else
            recreate!(stW, Rl, lamv[rnd!(rng, 3)], cbA, cbbA, cprA, imp_deadline)
            for i in Rl
                br!(stW, i, true)
            end
        end
        if stW.obj[1] > stB.obj[1] + 1e-9
            bcd!(stW, imp_deadline)
        end
        if stW.obj[1] >= stC.obj[1] - thr
            copystate!(stC, stW)
        end
        if stC.obj[1] > stB.obj[1] + 1e-9
            copystate!(stB, stC)
            lastimp = iter
        elseif iter - lastimp > 300
            copystate!(stC, stB)
            lastimp = iter
        end
    end
    fin = buildstate(stB.dest)
    okf = true
    for i in 1:N
        if fin.cap[i] > AC[i] + 1e-6 || fin.nl[i] > BC[i]
            okf = false
        end
    end
    if okf && fin.obj[1] > zin + 1e-7
        return Dict{String,Any}("method" => "agent_generated", "variables" => build_output(fin), "diagnostics" => Dict{String,Any}("iters" => iter, "obj" => osgn * fin.obj[1], "input_obj" => osgn * zin))
    end
    outv = Dict{String,Float64}()
    for (kk, vv) in fs
        outv[String(kk)] = Float64(vv)
    end
    return Dict{String,Any}("method" => "agent_generated", "variables" => outv, "diagnostics" => Dict{String,Any}("iters" => iter, "improved" => false))
end