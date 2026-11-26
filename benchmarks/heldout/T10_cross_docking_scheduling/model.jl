using NPZ

function load_T10_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    t_of = Float64.(raw["t_of"])
    t_fd = Float64.(raw["t_fd"])
    c_of = Float64.(raw["c_of"])
    c_fd = Float64.(raw["c_fd"])
    Lvec = Float64.(raw["L"])
    ell  = Float64.(raw["ell"])
    box_ship = Int.(raw["box_ship"]) .+ 1
    box_dest = Int.(raw["box_dest"]) .+ 1
    ship_sup = Int.(raw["ship_sup"]) .+ 1
    UT  = Float64.(raw["UT"])
    ST  = Float64.(raw["ST"])
    LT  = Float64.(raw["LT"])
    tau = Float64.(raw["tau"])
    nW_f = Int(raw["n_trucks_per_f"])

    nF = size(t_of, 2)
    nD = size(t_fd, 2)
    nK = length(UT)
    nB = size(ell, 1)

    F  = collect(1:nF)
    D  = collect(1:nD)
    K  = collect(1:nK)
    Bx = collect(1:nB)
    AX = collect(1:3)
    W_f = Dict(f => collect((f - 1) * nW_f + 1:f * nW_f) for f in F)
    W   = collect(1:nF * nW_f)

    B_k = Dict(k => [i for i in Bx if box_ship[i] == k] for k in K)
    B_d = Dict(d => [i for i in Bx if box_dest[i] == d] for d in D)

    u = Dict((i, f) => t_of[ship_sup[box_ship[i]], f] + UT[box_ship[i]] + ST[box_ship[i]]
             for i in Bx for f in F)
    Tbig = Dict((d, f, w) => max(0.0, maximum(LT[w] + u[(i, f)] for i in Bx) + t_fd[f, d] - tau[d])
                for d in D for f in F for w in W_f[f])

    return Dict{String, Any}(
        "F" => F, "D" => D, "K" => K, "B" => Bx, "AX" => AX, "W" => W, "W_f" => W_f,
        "B_k" => B_k, "B_d" => B_d, "ship_sup" => ship_sup,
        "t_fd" => t_fd, "c_of" => c_of, "c_fd" => c_fd, "L" => Lvec, "ell" => ell,
        "LT" => LT, "tau" => tau, "u" => u, "T" => Tbig, "R" => Float64(raw["R"]),
    )
end

function build_T10_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    F, D, K, Bx, AX, W, W_f = data["F"], data["D"], data["K"], data["B"], data["AX"], data["W"], data["W_f"]
    B_k, B_d, ship_sup = data["B_k"], data["B_d"], data["ship_sup"]
    t_fd, c_of, c_fd   = data["t_fd"], data["c_of"], data["c_fd"]
    L, ell, LT, tau    = data["L"], data["ell"], data["LT"], data["tau"]
    u, Tbig, R         = data["u"], data["T"], data["R"]

    PAIRS = [(i, j) for i in Bx for j in Bx if i < j]

    model = optimizer !== nothing ? Model(optimizer) : Model()

    nm(s) = name_constraints ? s : ""
    Delta = @variable(model, [k=K, f=F], Bin, base_name=nm("Delta"))
    p     = @variable(model, [i=Bx, w=W], Bin, base_name=nm("p"))
    v     = @variable(model, [w=W, d=D], Bin, base_name=nm("v"))
    mw    = @variable(model, [w=W], lower_bound=0.0, base_name=nm("m"))
    e     = @variable(model, [w=W, d=D], lower_bound=0.0, base_name=nm("e"))
    x     = @variable(model, [i=Bx, a=AX], lower_bound=0.0, base_name=nm("x"))
    ra    = @variable(model, [(i, j) in PAIRS, a=AX], Bin, base_name=nm("r_after"))
    rb    = @variable(model, [(i, j) in PAIRS, a=AX], Bin, base_name=nm("r_before"))

    @objective(model, Min,
        sum(c_of[ship_sup[k], f] * Delta[k, f] for k in K for f in F)
        + sum(c_fd[f, d] * v[w, d] for f in F for w in W_f[f] for d in D)
        + R * sum(e[w, d] for w in W for d in D)
    )

    groups = Dict{Symbol, Vector{Any}}(g => Any[] for g in
                                       (:c2, :c3, :c4, :c5, :c6, :c7, :c8, :c9, :c10, :c11))
    cn(s) = name_constraints ? s : ""

    for k in K
        push!(groups[:c2], @constraint(model, sum(Delta[k, f] for f in F) == 1, base_name=cn("c2_$(k)")))
    end

    for f in F, k in K, i in B_k[k]
        push!(groups[:c3], @constraint(model, Delta[k, f] == sum(p[i, w] for w in W_f[f]),
                                       base_name=cn("c3_$(f)_$(k)_$(i)")))
    end

    for d in D, i in B_d[d], w in W
        push!(groups[:c4], @constraint(model, v[w, d] >= p[i, w], base_name=cn("c4_$(d)_$(i)_$(w)")))
    end

    for w in W
        push!(groups[:c5], @constraint(model, sum(v[w, d] for d in D) <= 1, base_name=cn("c5_$(w)")))
    end

    for f in F, w in W_f[f], i in Bx
        push!(groups[:c6], @constraint(model, mw[w] >= (LT[w] + u[(i, f)]) * p[i, w],
                                       base_name=cn("c6_$(f)_$(w)_$(i)")))
    end

    for d in D, f in F, w in W_f[f]
        push!(groups[:c7], @constraint(model,
            mw[w] + t_fd[f, d] - tau[d] - (1 - v[w, d]) * Tbig[(d, f, w)] <= e[w, d],
            base_name=cn("c7_$(d)_$(f)_$(w)")))
    end

    for (i, j) in PAIRS, a in AX
        push!(groups[:c8], @constraint(model, x[i, a] + ell[i, a] <= x[j, a] + (1 - rb[(i, j), a]) * L[a],
                                       base_name=cn("c8_$(i)_$(j)_$(a)")))
        push!(groups[:c9], @constraint(model, x[j, a] + ell[j, a] <= x[i, a] + (1 - ra[(i, j), a]) * L[a],
                                       base_name=cn("c9_$(i)_$(j)_$(a)")))
    end

    for (i, j) in PAIRS, w in W
        push!(groups[:c10], @constraint(model,
            sum(rb[(i, j), a] + ra[(i, j), a] for a in AX) >= p[i, w] + p[j, w] - 1,
            base_name=cn("c10_$(i)_$(j)_$(w)")))
    end

    for i in Bx, a in AX
        push!(groups[:c11], @constraint(model, x[i, a] <= L[a] - ell[i, a], base_name=cn("c11_$(i)_$(a)")))
    end

    return model, groups
end

register_benchmark!("T10", load_T10_npz, build_T10_model)
