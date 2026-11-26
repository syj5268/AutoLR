using NPZ

function load_T05_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    I = Int(raw["n_sectors"]); J = Int(raw["n_areas"]); H = Int(raw["n_owners"])
    size(raw["profit"]) == (I, J, H) || error("T05 model.jl: profit shape $(size(raw["profit"])) != ($I, $J, $H)")
    V = Int(raw["n_configs"])
    slot_config = Int.(raw["slot_config"])
    slots_of_config = [findall(==(v), slot_config) for v in 1:V]

    return Dict{String, Any}(
        "K" => Int(raw["n_floors"]), "I" => I, "H" => H, "V" => V,
        "area_values" => Float64.(raw["area_values"]),
        "slot_config" => slot_config, "slot_apartment" => Int.(raw["slot_apartment"]),
        "slot_area" => Int.(raw["slot_area"]), "slots_of_config" => slots_of_config,
        "apartments_per_config" => Int.(raw["apartments_per_config"]),
        "profit" => Float64.(raw["profit"]), "min_area" => Float64.(raw["min_area"]),
        "min_sector_pct" => Float64.(raw["min_sector_pct"]), "min_avg_area" => Float64.(raw["min_avg_area"]),
        "min_owner_pct" => Float64.(raw["min_owner_pct"]),
        "corp" => Int(raw["corporation_owner"]), "free" => Int(raw["free_sector"]),
    )
end

function build_T05_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    K = data["K"]; I = data["I"]; H = data["H"]; V = data["V"]
    slot_config = data["slot_config"]; slot_apartment = data["slot_apartment"]; slot_area = data["slot_area"]
    slots_of_config = data["slots_of_config"]; nA = data["apartments_per_config"]
    area = data["area_values"]; p = data["profit"]; m = data["min_area"]
    b = data["min_sector_pct"]; s = data["min_avg_area"]; o = data["min_owner_pct"]
    corp = data["corp"]; free = data["free"]
    S = length(slot_config)

    model = optimizer !== nothing ? Model(optimizer) : Model()
    nm(str) = name_constraints ? str : ""

    x = @variable(model, [k = 1:K, v = 1:V, h = 1:H], Bin, base_name = nm("x"))
    y = @variable(model, [k = 1:K, h = 1:H, i = 1:I, t = 1:S], Bin, base_name = nm("y"))

    if name_constraints
        for k in 1:K, v in 1:V, h in 1:H
            set_name(x[k, v, h], "x_$(k)_$(v)_$(h)")
        end
        for k in 1:K, h in 1:H, i in 1:I, t in 1:S
            set_name(y[k, h, i, t], "y_$(k)_$(slot_config[t])_$(h)_$(i)_$(slot_apartment[t])")
        end
    end
    a_area(t) = area[slot_area[t]]

    @objective(model, Max, sum(p[i, slot_area[t], h] * y[k, h, i, t] for k in 1:K, h in 1:H, i in 1:I, t in 1:S))

    refs = Dict{Int, Vector{Any}}(g => Any[] for g in 1:7)

    for k in 1:K
        push!(refs[1], @constraint(model, sum(x[k, v, h] for v in 1:V, h in 1:H) == 1, base_name = nm("c1_$(k)")))
    end

    for k in 1:K, v in 1:V, h in 1:H, t in slots_of_config[v]
        push!(refs[2], @constraint(model, sum(y[k, h, i, t] for i in 1:I) <= x[k, v, h],
                                   base_name = nm("c2_$(k)_$(v)_$(h)_$(slot_apartment[t])")))
    end

    total_y = sum(y)
    for i in 1:I
        push!(refs[3], @constraint(model, sum(y[k, h, i, t] for k in 1:K, h in 1:H, t in 1:S) - b[i] * total_y >= 0,
                                   base_name = nm("c3_$(i)")))
    end

    for i in 1:I
        push!(refs[4], @constraint(model, sum((a_area(t) - s[i]) * y[k, h, i, t] for k in 1:K, h in 1:H, t in 1:S) >= 0,
                                   base_name = nm("c4_$(i)")))
    end

    for k in 1:K, h in 1:H, i in 1:I, t in 1:S
        a_area(t) < m[i, h] || continue
        push!(refs[5], @constraint(model, y[k, h, i, t] == 0,
                                   base_name = nm("c5_$(k)_$(slot_config[t])_$(h)_$(i)_$(slot_apartment[t])")))
    end

    for k in 1:K, t in 1:S
        push!(refs[6], @constraint(model, y[k, corp, free, t] == 0,
                                   base_name = nm("c6_$(k)_$(slot_config[t])_$(slot_apartment[t])")))
    end

    total_apts = sum(nA[v] * x[k, v, h] for k in 1:K, v in 1:V, h in 1:H)
    for h in 1:H
        push!(refs[7], @constraint(model, sum(nA[v] * x[k, v, h] for k in 1:K, v in 1:V) - o[h] * total_apts >= 0,
                                   base_name = nm("c7_$(h)")))
    end

    groups = Dict{Symbol, Vector{Any}}(Symbol("c$(g)") => refs[g] for g in 1:7)

    return model, groups
end

register_benchmark!("T05", load_T05_npz, build_T05_model)
