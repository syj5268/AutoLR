using JuMP
using NPZ

function load_P05_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    num_orders = Int(raw["num_orders"])
    num_lots   = Int(raw["num_lots"])
    T          = Float64(raw["T"])
    P          = Int(raw["P"])

    wT      = vec(Float64.(raw["wT"]))
    wmin    = vec(Float64.(raw["wmin"]))
    wmax    = vec(Float64.(raw["wmax"]))
    p       = vec(Float64.(raw["p"]))
    grade_j = vec(Int.(raw["grade_j"]))
    width_j = vec(Int.(raw["width_j"]))
    q       = vec(Float64.(raw["q"]))
    c       = Matrix{Float64}(raw["c"])
    admissible = Matrix{Int}(raw["admissible"])

    N = 1:num_orders
    M = 1:num_lots

    Mi = Dict(i => [j for j in M if admissible[i, j] == 1] for i in N)
    Nj = Dict(j => [i for i in N if admissible[i, j] == 1] for j in M)

    return Dict{String, Any}(
        "num_orders" => num_orders,
        "num_lots" => num_lots,
        "T" => T,
        "P" => P,
        "N" => collect(N),
        "M" => collect(M),
        "wT" => wT,
        "wmin" => wmin,
        "wmax" => wmax,
        "p" => p,
        "grade_j" => grade_j,
        "width_j" => width_j,
        "q" => q,
        "c" => c,
        "admissible" => admissible,
        "Mi" => Mi,
        "Nj" => Nj
    )
end

function build_P05_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    N, M = data["N"], data["M"]
    T, P = data["T"], data["P"]
    wT, wmin, wmax = data["wT"], data["wmin"], data["wmax"]
    p, grade_j, width_j, q = data["p"], data["grade_j"], data["width_j"], data["q"]
    c, admissible = data["c"], data["admissible"]
    Mi, Nj = data["Mi"], data["Nj"]

    model = optimizer !== nothing ? Model(optimizer) : Model()

    x = Dict()
    z = Dict()
    for j in M
        for i in Nj[j]
            x_name = name_constraints ? "x_$(i)_$(j)" : ""
            z_name = name_constraints ? "z_$(i)_$(j)" : ""
            x[(i, j)] = @variable(model, lower_bound=0.0, upper_bound=wT[i], base_name=x_name)
            z[(i, j)] = @variable(model, integer=true, lower_bound=0.0, base_name=z_name)
        end
    end

    y = Dict()
    for j in M
        y_name = name_constraints ? "y_$(j)" : ""
        y[j] = @variable(model, integer=true, lower_bound=0.0, base_name=y_name)
    end

    @objective(model, Min,
        sum(c[i, j] * x[(i, j)] for j in M for i in Nj[j])
      + sum(q[j] * (T * y[j] - sum(x[(i, j)] for i in Nj[j])) for j in M)
      + sum(p[i] * (wT[i] - sum(x[(i, j)] for j in Mi[i])) for i in N)
    )

    c2_refs = Any[]
    c3_refs = Any[]
    c4_lb_refs = Any[]
    c4_ub_refs = Any[]
    c5_refs = Any[]
    c6_refs = Any[]

    for i in N
        cname = name_constraints ? "c2_order_weight_$(i)" : ""
        ref = @constraint(model, sum(x[(i, j)] for j in Mi[i]) <= wT[i], base_name=cname)
        push!(c2_refs, ref)
    end

    for j in M
        cname = name_constraints ? "c3_lot_capacity_$(j)" : ""
        ref = @constraint(model, sum(x[(i, j)] for i in Nj[j]) <= T * y[j], base_name=cname)
        push!(c3_refs, ref)
    end

    for j in M, i in Nj[j]
        cname = name_constraints ? "c4_lb_link_$(i)_$(j)" : ""
        ref = @constraint(model, wmin[i] * z[(i, j)] <= x[(i, j)], base_name=cname)
        push!(c4_lb_refs, ref)
    end

    for j in M, i in Nj[j]
        cname = name_constraints ? "c4_ub_link_$(i)_$(j)" : ""
        ref = @constraint(model, x[(i, j)] <= wmax[i] * z[(i, j)], base_name=cname)
        push!(c4_ub_refs, ref)
    end

    let
        cname = name_constraints ? "c5_total_charges" : ""
        ref = @constraint(model, sum(y[j] for j in M) == P, base_name=cname)
        push!(c5_refs, ref)
    end

    for j in M, i in Nj[j]
        cname = name_constraints ? "c6_xub_$(i)_$(j)" : ""
        ref = @constraint(model, x[(i, j)] <= wT[i], base_name=cname)
        push!(c6_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c2 => c2_refs,
        :c3 => c3_refs,
        :c4_lb => c4_lb_refs,
        :c4_ub => c4_ub_refs,
        :c5 => c5_refs,
        :c6 => c6_refs,
    )

    return model, groups
end

register_benchmark!("P05", load_P05_npz, build_P05_model)
