using NPZ

function load_T03_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    data = Dict{String, Any}("N" => Int(raw["n_samples"]))
    for k in ("M", "cost_P1", "cost_P2", "cost_Base", "rhs_res", "rhs_qual")
        data[k] = Float64(raw[k])
    end
    for k in ("fit_A", "fit_B", "fit_C", "fit_D", "obj_aux1", "obj_aux2", "obj_bin", "w_res", "w_qual")
        data[k] = Float64.(raw[k])
        length(data[k]) == data["N"] || error("T03 model.jl: $k has length $(length(data[k])) != N")
    end
    return data
end

function build_T03_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    N = data["N"]; M = data["M"]
    A = data["fit_A"]; B = data["fit_B"]; C = data["fit_C"]; D = data["fit_D"]

    model = optimizer !== nothing ? Model(optimizer) : Model()
    nm(s) = name_constraints ? s : ""

    P1   = @variable(model, lower_bound = 0.0, base_name = nm("P1"))
    P2   = @variable(model, lower_bound = 0.0, base_name = nm("P2"))
    Base = @variable(model, lower_bound = 0.0, base_name = nm("Base"))
    E1   = @variable(model, [i = 1:N], lower_bound = 0.0, base_name = nm("E1"))
    E2   = @variable(model, [i = 1:N], lower_bound = 0.0, base_name = nm("E2"))
    Aux1 = @variable(model, [i = 1:N], lower_bound = 0.0, base_name = nm("Aux1"))
    Aux2 = @variable(model, [i = 1:N], lower_bound = 0.0, base_name = nm("Aux2"))
    bin  = @variable(model, [i = 1:N], Bin, base_name = nm("Bin"))

    if name_constraints
        for i in 1:N
            set_name(E1[i], "E1_$(i)"); set_name(E2[i], "E2_$(i)")
            set_name(Aux1[i], "Aux1_$(i)"); set_name(Aux2[i], "Aux2_$(i)")
            set_name(bin[i], "Bin_$(i)")
        end
    end

    @objective(model, Min,
        data["cost_P1"] * P1 + data["cost_P2"] * P2 + data["cost_Base"] * Base
        + sum(E1[i] + E2[i] + data["obj_aux1"][i] * Aux1[i] + data["obj_aux2"][i] * Aux2[i]
              + data["obj_bin"][i] * bin[i] for i in 1:N)
    )

    refs = Dict{Int, Vector{Any}}(g => Any[] for g in 1:7)

    push!(refs[1], @constraint(model, sum(data["w_res"][i] * bin[i] for i in 1:N) <= data["rhs_res"], base_name = nm("c1")))
    push!(refs[2], @constraint(model, sum(data["w_qual"][i] * bin[i] for i in 1:N) <= data["rhs_qual"], base_name = nm("c2")))

    for i in 1:N

        push!(refs[3], @constraint(model,
            -A[i] * P1 + A[i] * P2 + Base + E1[i] + B[i] * Aux1[i] - B[i] * Aux2[i] + C[i] * bin[i] >= D[i],
            base_name = nm("c3_$(i)")))
        push!(refs[4], @constraint(model,
            A[i] * P1 - A[i] * P2 + Base + E2[i] - B[i] * Aux1[i] + B[i] * Aux2[i] - C[i] * bin[i] >= -D[i],
            base_name = nm("c4_$(i)")))

        for (t, P, Aux) in ((1, P1, Aux1), (2, P2, Aux2))
            push!(refs[5], @constraint(model, P - Aux[i] + M * bin[i] <= M, base_name = nm("c5_$(i)_$(t)")))
            push!(refs[6], @constraint(model, -P + Aux[i] <= 0, base_name = nm("c6_$(i)_$(t)")))
            push!(refs[7], @constraint(model, Aux[i] - M * bin[i] <= 0, base_name = nm("c7_$(i)_$(t)")))
        end
    end

    groups = Dict{Symbol, Vector{Any}}(Symbol("c$(g)") => refs[g] for g in 1:7)

    return model, groups
end

register_benchmark!("T03", load_T03_npz, build_T03_model)
