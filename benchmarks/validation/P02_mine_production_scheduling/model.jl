using NPZ

function load_P02_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    N        = Int(raw["N"])
    T        = Int(raw["T"])
    D        = Int(raw["D"])
    target_d = Int(raw["target_d"])

    blocks     = collect(0:(N - 1))
    periods    = collect(1:T)
    proc_types = collect(0:(D - 1))

    Q_o_arr   = raw["Q_o"]
    Q_w_arr   = raw["Q_w"]
    g_arr     = raw["g"]
    L_g_arr   = raw["L_g"]
    P_max_arr = raw["P_max"]
    M_max_arr = raw["M_max"]
    V_arr     = raw["V"]
    pred_edges_arr = raw["pred_edges"]

    Q_o   = Dict(n => Float64(Q_o_arr[n+1])   for n in blocks)
    Q_w   = Dict(n => Float64(Q_w_arr[n+1])   for n in blocks)
    g     = Dict(n => Float64(g_arr[n+1])     for n in blocks)

    L_g   = Dict(t => Float64(L_g_arr[t])     for t in periods)
    P_max = Dict(t => Float64(P_max_arr[t])   for t in periods)
    M_max = Dict(t => Float64(M_max_arr[t])   for t in periods)

    V = Dict(
        (n, t, d) => Float64(V_arr[n+1, t, d+1])
        for n in blocks for t in periods for d in proc_types
    )

    Pred = Dict{Int, Vector{Int}}(n => Int[] for n in blocks)
    n_edges = size(pred_edges_arr, 1)
    for e in 1:n_edges
        l = Int(pred_edges_arr[e, 1])
        p = Int(pred_edges_arr[e, 2])
        push!(Pred[l], p)
    end

    return Dict{String, Any}(
        "blocks" => blocks, "periods" => periods, "proc_types" => proc_types,
        "target_d" => target_d,
        "Q_o" => Q_o, "Q_w" => Q_w, "g" => g,
        "L_g" => L_g, "P_max" => P_max, "M_max" => M_max,
        "V" => V, "Pred" => Pred,
    )
end

function build_P02_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    blocks     = data["blocks"]
    periods    = data["periods"]
    proc_types = data["proc_types"]
    target_d   = data["target_d"]
    Q_o        = data["Q_o"]
    Q_w        = data["Q_w"]
    g          = data["g"]
    L_g        = data["L_g"]
    P_max      = data["P_max"]
    M_max      = data["M_max"]
    V          = data["V"]
    Pred       = data["Pred"]

    model = optimizer !== nothing ? Model(optimizer) : Model()

    @variable(model, b[blocks, periods, proc_types], Bin)

    if name_constraints
        for n in blocks, t in periods, d in proc_types
            set_name(b[n, t, d], "b_$(n)_$(t)_$(d)")
        end
    end

    @objective(model, Max,
        sum(V[n, t, d] * b[n, t, d] for n in blocks for t in periods for d in proc_types)
    )

    c2_refs = Any[]
    for t in periods
        cname = name_constraints ? "c2_t$(t)" : ""
        ref = @constraint(model,
            sum((g[n] - L_g[t]) * Q_o[n] * b[n, t, target_d] for n in blocks) >= 0,
            base_name=cname)
        push!(c2_refs, ref)
    end

    c3_refs = Any[]
    for t in periods
        cname = name_constraints ? "c3_t$(t)" : ""
        ref = @constraint(model,
            sum(Q_o[n] * b[n, t, target_d] for n in blocks) <= P_max[t],
            base_name=cname)
        push!(c3_refs, ref)
    end

    c4_refs = Any[]
    for t in periods
        cname = name_constraints ? "c4_t$(t)" : ""
        ref = @constraint(model,
            sum((Q_o[n] + Q_w[n]) * b[n, t, d] for n in blocks for d in proc_types) <= M_max[t],
            base_name=cname)
        push!(c4_refs, ref)
    end

    c5_refs = Any[]
    for n in blocks
        cname = name_constraints ? "c5_n$(n)" : ""
        ref = @constraint(model,
            sum(b[n, t, d] for t in periods for d in proc_types) == 1,
            base_name=cname)
        push!(c5_refs, ref)
    end

    c6_refs = Any[]
    for l in blocks
        preds = Pred[l]
        isempty(preds) && continue
        Y = length(preds)
        for t in periods, d in proc_types
            cname = name_constraints ? "c6_l$(l)_t$(t)_d$(d)" : ""
            ref = @constraint(model,
                Y * b[l, t, d] -
                sum(b[y, r, d_] for y in preds for r in 1:t for d_ in proc_types) <= 0,
                base_name=cname)
            push!(c6_refs, ref)
        end
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c2 => c2_refs,
        :c3 => c3_refs,
        :c4 => c4_refs,
        :c5 => c5_refs,
        :c6 => c6_refs,
    )

    return model, groups
end

register_benchmark!("P02", load_P02_npz, build_P02_model)
