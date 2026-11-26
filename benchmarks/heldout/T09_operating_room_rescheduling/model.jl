using NPZ

function load_T09_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    nP = Int(raw["n_elective"])
    nI = Int(raw["n_nonelective"])
    nK = Int(raw["n_positions"])
    M  = Float64(raw["big_M"])
    m_w = Float64.(raw["m_w"])

    block_room = Int.(raw["block_room"]) .+ 1
    nB = length(block_room)
    nR = length(raw["E_R"])
    nS = length(raw["surgeon_spec"])

    P = collect(1:nP)
    I = collect(nP+1:nP+nI)
    Q = collect(1:nP+nI)
    B = collect(1:nB)
    R = collect(1:nR)
    SG = collect(1:nS)
    K = collect(1:nK)

    Q_b_arr = raw["Q_b"]
    Q_b = Dict(b => Set(q for q in Q if Q_b_arr[q, b] != 0) for b in B)

    vec(key) = Float64.(raw[key])
    return Dict{String, Any}(
        "P" => P, "I" => I, "Q" => Q, "B" => B, "R" => R, "SG" => SG, "K" => K,
        "M" => M, "m_w" => m_w,
        "room_of" => Dict(b => block_room[b] for b in B),
        "S_B" => vec("S_B"), "E_B" => vec("E_B"), "O_max_b" => vec("O_max_b"),
        "E_R" => vec("E_R"), "O_max_r" => vec("O_max_r"),
        "E_PACU" => Float64(raw["E_PACU"]), "O_max_PACU" => Float64(raw["O_max_PACU"]),
        "S_P" => Dict(p => Int(raw["surgeon_of_p"][p]) + 1 for p in P),
        "S_old" => Dict(p => Float64(raw["S_old"][p]) for p in P),
        "Q_b" => Q_b,
        "U" => vec("U"), "T_pre" => vec("T_pre"), "T_O" => vec("T_O"),
        "T_post" => vec("T_post"), "T_pacu" => vec("T_pacu"), "T_cl" => vec("T_cl"),
        "T_S" => vec("T_S"),
    )
end

function build_T09_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    P  = data["P"]
    I  = data["I"]
    Q  = data["Q"]
    B  = data["B"]
    R  = data["R"]
    SG = data["SG"]
    K  = data["K"]
    M  = data["M"]
    m_w = data["m_w"]
    room_of = data["room_of"]
    S_B, E_B, O_max_b = data["S_B"], data["E_B"], data["O_max_b"]
    E_R, O_max_r = data["E_R"], data["O_max_r"]
    E_PACU, O_max_PACU = data["E_PACU"], data["O_max_PACU"]
    S_P   = data["S_P"]
    S_old = data["S_old"]
    Q_b   = data["Q_b"]
    U, T_pre, T_O = data["U"], data["T_pre"], data["T_O"]
    T_post, T_pacu, T_cl, T_S = data["T_post"], data["T_pacu"], data["T_cl"], data["T_S"]

    D = Dict(q => T_pre[q] + T_O[q] + T_post[q] + T_cl[q] for q in Q)
    Qbs = Dict(b => [q for q in Q if q in Q_b[b]] for b in B)
    pairs = [(p, pp) for p in P for pp in P if pp != p && S_P[p] == S_P[pp]]
    nK = length(K)

    model = optimizer !== nothing ? Model(optimizer) : Model()

    x = @variable(model, [q=Q, b=B, k=K], Bin, base_name = name_constraints ? "x" : "")
    z = Dict(pr => @variable(model, binary=true) for pr in pairs)
    s     = @variable(model, [q=Q], lower_bound=0.0, base_name = name_constraints ? "s" : "")
    g     = @variable(model, [p=P], lower_bound=0.0, base_name = name_constraints ? "g" : "")
    sS    = @variable(model, [sg=SG], lower_bound=0.0, base_name = name_constraints ? "sS" : "")
    eS    = @variable(model, [sg=SG], lower_bound=0.0, base_name = name_constraints ? "eS" : "")
    idle  = @variable(model, [sg=SG], lower_bound=0.0, base_name = name_constraints ? "i" : "")
    cB    = @variable(model, [b=B], lower_bound=0.0, base_name = name_constraints ? "cB" : "")
    oB    = @variable(model, [b=B], lower_bound=0.0, base_name = name_constraints ? "oB" : "")
    cR    = @variable(model, [r=R], lower_bound=0.0, base_name = name_constraints ? "cR" : "")
    oR    = @variable(model, [r=R], lower_bound=0.0, base_name = name_constraints ? "oR" : "")
    cP    = @variable(model, [q=Q], lower_bound=0.0, base_name = name_constraints ? "cPACU" : "")
    oP    = @variable(model, lower_bound=0.0, base_name = name_constraints ? "oPACU" : "")

    if name_constraints
        for q in Q, b in B, k in K
            set_name(x[q, b, k], "x_$(q)_$(b)_$(k)")
        end
        for (p, pp) in pairs
            set_name(z[(p, pp)], "z_$(p)_$(pp)")
        end
    end

    assigned(q) = sum(x[q, b, k] for b in B for k in K)
    inblock(q, b) = sum(x[q, b, k] for k in K)

    t1 = sum(U[q] - sum(U[q] * x[q, b, k] for b in B for k in K) for q in Q)
    t2 = sum(U[p] * g[p] for p in P)
    t3 = sum(oB[b] for b in B)
    t4 = sum(idle[sg] for sg in SG)
    t5 = isempty(I) ? 0.0 : sum(U[q] * s[q] for q in I)
    @objective(model, Min, m_w[1] * t1 + m_w[2] * t2 + m_w[3] * t3 + m_w[4] * t4 + m_w[5] * t5)

    c2_refs     = Any[]
    c3_refs     = Any[]
    c4_refs     = Any[]
    c5_refs     = Any[]
    c6_refs     = Any[]
    c7_refs     = Any[]
    c8_refs     = Any[]
    c9_refs     = Any[]
    c10_refs    = Any[]
    c11_refs    = Any[]
    c12_refs    = Any[]
    c13_refs    = Any[]
    c14_refs    = Any[]
    c15_refs    = Any[]
    c16_refs    = Any[]
    c17_refs    = Any[]
    c18_refs    = Any[]
    c19_refs    = Any[]
    c20_refs    = Any[]
    c21_refs    = Any[]
    c22_refs    = Any[]
    c23_refs    = Any[]

    for b in B, q in Q
        if q in Q_b[b]

            cname = name_constraints ? "c2_$(b)_$(q)" : ""
            ref = @constraint(model, inblock(q, b) <= 1, base_name=cname)
            push!(c2_refs, ref)

            cname = name_constraints ? "c6_$(b)_$(q)" : ""
            ref = @constraint(model, s[q] >= S_B[b] * inblock(q, b), base_name=cname)
            push!(c6_refs, ref)
        else

            cname = name_constraints ? "c3_$(b)_$(q)" : ""
            ref = @constraint(model, inblock(q, b) == 0, base_name=cname)
            push!(c3_refs, ref)
        end
    end

    for q in Q
        cname = name_constraints ? "c2_$(q)" : ""
        ref = @constraint(model, assigned(q) <= 1, base_name=cname)
        push!(c2_refs, ref)
    end

    for b in B, k in K

        cname = name_constraints ? "c4_$(b)_$(k)" : ""
        ref = @constraint(model, sum(x[q, b, k] for q in Qbs[b]) <= 1, base_name=cname)
        push!(c4_refs, ref)

        k <= nK - 1 || continue

        cname = name_constraints ? "c5_$(b)_$(k)" : ""
        ref = @constraint(model,
            sum(x[q, b, k] for q in Qbs[b]) >= sum(x[q, b, k + 1] for q in Qbs[b]),
            base_name=cname)
        push!(c5_refs, ref)

        for q in Qbs[b], qq in Qbs[b]
            qq == q && continue
            cname = name_constraints ? "c7_$(b)_$(q)_$(qq)_$(k)" : ""
            ref = @constraint(model,
                s[qq] >= s[q] + D[q] - M * (2 - x[q, b, k] - x[qq, b, k + 1]),
                base_name=cname)
            push!(c7_refs, ref)
        end
    end

    for (p, pp) in pairs, b in B, bb in B
        bb == b && continue
        act = M * (2 - inblock(p, b) - inblock(pp, bb))

        cname = name_constraints ? "c8_$(p)_$(pp)_$(b)_$(bb)" : ""
        ref = @constraint(model,
            s[pp] + T_pre[pp] + act >= s[p] + T_pre[p] + T_O[p] + T_S[p] - M * (1 - z[(p, pp)]),
            base_name=cname)
        push!(c8_refs, ref)

        cname = name_constraints ? "c9_$(p)_$(pp)_$(b)_$(bb)" : ""
        ref = @constraint(model,
            s[p] + T_pre[p] + act >= s[pp] + T_pre[pp] + T_O[pp] + T_S[pp] - M * z[(p, pp)],
            base_name=cname)
        push!(c9_refs, ref)
    end

    for q in Q

        cname = name_constraints ? "c10_$(q)" : ""
        ref = @constraint(model,
            s[q] <= sum((E_B[b] - D[q]) * x[q, b, k] for b in B for k in K),
            base_name=cname)
        push!(c10_refs, ref)

        cname = name_constraints ? "c21_$(q)" : ""
        ref = @constraint(model,
            cP[q] >= s[q] + (T_pre[q] + T_O[q] + T_post[q] + T_pacu[q]) * assigned(q),
            base_name=cname)
        push!(c21_refs, ref)

        cname = name_constraints ? "c22_$(q)" : ""
        ref = @constraint(model, oP >= cP[q] - E_PACU, base_name=cname)
        push!(c22_refs, ref)
    end

    for p in P
        cname = name_constraints ? "c11_$(p)" : ""
        ref = @constraint(model, g[p] >= s[p] - S_old[p] * assigned(p), base_name=cname)
        push!(c11_refs, ref)
    end

    for sg in SG
        Ps = [p for p in P if S_P[p] == sg]
        for p in Ps

            cname = name_constraints ? "c12_$(sg)_$(p)" : ""
            ref = @constraint(model,
                sS[sg] <= s[p] + T_pre[p] + M * (1 - assigned(p)),
                base_name=cname)
            push!(c12_refs, ref)

            cname = name_constraints ? "c13_$(sg)_$(p)" : ""
            ref = @constraint(model,
                eS[sg] >= s[p] + (T_pre[p] + T_O[p]) * assigned(p),
                base_name=cname)
            push!(c13_refs, ref)
        end

        busy = isempty(Ps) ? 0.0 : sum((T_S[p] + T_O[p]) * x[p, b, k] for b in B for k in K for p in Ps)
        cname = name_constraints ? "c14_$(sg)" : ""
        ref = @constraint(model, idle[sg] >= (eS[sg] - sS[sg]) - busy, base_name=cname)
        push!(c14_refs, ref)
    end

    for b in B
        for q in Qbs[b], k in K

            cname = name_constraints ? "c15_$(b)_$(q)_$(k)" : ""
            ref = @constraint(model, cB[b] >= s[q] + D[q] * x[q, b, k], base_name=cname)
            push!(c15_refs, ref)

            cname = name_constraints ? "c18_$(b)_$(q)_$(k)" : ""
            ref = @constraint(model, cR[room_of[b]] >= s[q] + D[q] * x[q, b, k], base_name=cname)
            push!(c18_refs, ref)
        end

        cname = name_constraints ? "c16_$(b)" : ""
        ref = @constraint(model, oB[b] >= cB[b] - E_B[b], base_name=cname)
        push!(c16_refs, ref)

        cname = name_constraints ? "c17_$(b)" : ""
        ref = @constraint(model, oB[b] <= O_max_b[b], base_name=cname)
        push!(c17_refs, ref)
    end

    for r in R

        cname = name_constraints ? "c19_$(r)" : ""
        ref = @constraint(model, oR[r] >= cR[r] - E_R[r], base_name=cname)
        push!(c19_refs, ref)

        cname = name_constraints ? "c20_$(r)" : ""
        ref = @constraint(model, oR[r] <= O_max_r[r], base_name=cname)
        push!(c20_refs, ref)
    end

    cname = name_constraints ? "c23" : ""
    ref = @constraint(model, oP <= O_max_PACU, base_name=cname)
    push!(c23_refs, ref)

    groups = Dict{Symbol, Vector{Any}}(
        :c2     => c2_refs,
        :c3     => c3_refs,
        :c4     => c4_refs,
        :c5     => c5_refs,
        :c6     => c6_refs,
        :c7     => c7_refs,
        :c8     => c8_refs,
        :c9     => c9_refs,
        :c10    => c10_refs,
        :c11    => c11_refs,
        :c12    => c12_refs,
        :c13    => c13_refs,
        :c14    => c14_refs,
        :c15    => c15_refs,
        :c16    => c16_refs,
        :c17    => c17_refs,
        :c18    => c18_refs,
        :c19    => c19_refs,
        :c20    => c20_refs,
        :c21    => c21_refs,
        :c22    => c22_refs,
        :c23    => c23_refs,
    )

    return model, groups
end

register_benchmark!("T09", load_T09_npz, build_T09_model)
