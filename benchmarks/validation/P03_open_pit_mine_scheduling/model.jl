using NPZ

function load_P03_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    N = Int(raw["N"])
    T = Int(raw["T"])

    blocks  = collect(0:(N - 1))
    periods = collect(1:T)

    Q_o_arr   = raw["Q_o"]
    Q_w_arr   = raw["Q_w"]
    g_arr     = raw["g"]
    PI_arr    = raw["PI"]
    G_min_arr = raw["G_min"]
    G_max_arr = raw["G_max"]
    P_max_arr = raw["P_max"]
    M_max_arr = raw["M_max"]
    NV_arr    = raw["NV"]
    pred_edges_arr = raw["pred_edges"]

    Q_o   = Dict(n => Float64(Q_o_arr[n+1])   for n in blocks)
    Q_w   = Dict(n => Float64(Q_w_arr[n+1])   for n in blocks)
    g     = Dict(n => Float64(g_arr[n+1])     for n in blocks)
    PI    = Dict(n => Float64(PI_arr[n+1])    for n in blocks)

    G_min = Dict(t => Float64(G_min_arr[t])   for t in periods)
    G_max = Dict(t => Float64(G_max_arr[t])   for t in periods)
    P_max = Dict(t => Float64(P_max_arr[t])   for t in periods)
    M_max = Dict(t => Float64(M_max_arr[t])   for t in periods)

    NV = Dict((n, t) => Float64(NV_arr[n+1, t]) for n in blocks for t in periods)

    Pred = Dict{Int, Vector{Int}}(n => Int[] for n in blocks)
    n_edges = size(pred_edges_arr, 1)
    for e in 1:n_edges
        l = Int(pred_edges_arr[e, 1])
        p = Int(pred_edges_arr[e, 2])
        push!(Pred[l], p)
    end

    return Dict{String, Any}(
        "blocks" => blocks, "periods" => periods,
        "Q_o" => Q_o, "Q_w" => Q_w, "g" => g, "PI" => PI,
        "G_min" => G_min, "G_max" => G_max,
        "P_max" => P_max, "M_max" => M_max,
        "NV" => NV, "Pred" => Pred,
    )
end

function build_P03_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    blocks  = data["blocks"]
    periods = data["periods"]
    Q_o     = data["Q_o"]
    Q_w     = data["Q_w"]
    g       = data["g"]
    G_min   = data["G_min"]
    G_max   = data["G_max"]
    P_max   = data["P_max"]
    M_max   = data["M_max"]
    NV      = data["NV"]
    Pred    = data["Pred"]

    model = optimizer !== nothing ? Model(optimizer) : Model()

    @variable(model, x[blocks, periods], Bin)

    if name_constraints
        for n in blocks, t in periods
            set_name(x[n, t], "x_$(n)_$(t)")
        end
    end

    @objective(model, Max,
        sum(NV[n, t] * x[n, t] for n in blocks for t in periods)
    )

    c2_refs = Any[]
    for t in periods
        cname = name_constraints ? "c2_t$(t)" : ""
        ref = @constraint(model,
            sum((g[n] - G_max[t]) * Q_o[n] * x[n, t] for n in blocks) <= 0,
            base_name=cname)
        push!(c2_refs, ref)
    end

    c3_refs = Any[]
    for t in periods
        cname = name_constraints ? "c3_t$(t)" : ""
        ref = @constraint(model,
            sum((g[n] - G_min[t]) * Q_o[n] * x[n, t] for n in blocks) >= 0,
            base_name=cname)
        push!(c3_refs, ref)
    end

    c4_refs = Any[]
    for n in blocks
        cname = name_constraints ? "c4_n$(n)" : ""
        ref = @constraint(model,
            sum(x[n, t] for t in periods) <= 1,
            base_name=cname)
        push!(c4_refs, ref)
    end

    c5_refs = Any[]
    for t in periods
        cname = name_constraints ? "c5_t$(t)" : ""
        ref = @constraint(model,
            sum(Q_o[n] * x[n, t] for n in blocks) <= P_max[t],
            base_name=cname)
        push!(c5_refs, ref)
    end

    c6_refs = Any[]
    for t in periods
        cname = name_constraints ? "c6_t$(t)" : ""
        ref = @constraint(model,
            sum((Q_o[n] + Q_w[n]) * x[n, t] for n in blocks) <= M_max[t],
            base_name=cname)
        push!(c6_refs, ref)
    end

    c7_refs = Any[]
    for l in blocks
        preds = Pred[l]
        isempty(preds) && continue
        Y = length(preds)
        for t in periods
            cname = name_constraints ? "c7_l$(l)_t$(t)" : ""
            ref = @constraint(model,
                Y * x[l, t] - sum(x[y, r] for y in preds for r in 1:t) <= 0,
                base_name=cname)
            push!(c7_refs, ref)
        end
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c2 => c2_refs,
        :c3 => c3_refs,
        :c4 => c4_refs,
        :c5 => c5_refs,
        :c6 => c6_refs,
        :c7 => c7_refs,
    )

    return model, groups
end

register_benchmark!("P03", load_P03_npz, build_P03_model)
