using NPZ

function _T01_grouped(mat, n::Int, value)
    out = [Any[] for _ in 1:n]
    for r in 1:size(mat, 1)
        g = Int(mat[r, 1])
        1 <= g <= n || error("T01 model.jl: group index $g out of 1..$n")
        push!(out[g], value(r))
    end
    any(isempty, out) && error("T01 model.jl: a group has no members")
    return out
end

function load_T01_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    D = Int(raw["n_decisions"])
    cost = Float64.(raw["cost"])

    lp = raw["link_pairs"]
    link_pairs = [(Int(lp[k, 1]), Int(lp[k, 2])) for k in 1:size(lp, 1)]

    bm = raw["balance_members"]
    balance = _T01_grouped(bm, Int(raw["n_balance_groups"]), r -> (Int(bm[r, 2]), Int(bm[r, 3])))
    cm = raw["conflict_members"]
    conflict = _T01_grouped(cm, Int(raw["n_conflict_groups"]), r -> Int(cm[r, 2]))
    coverage_min = Float64.(raw["coverage_min"])
    gm = raw["coverage_members"]
    coverage = _T01_grouped(gm, length(coverage_min), r -> Int(gm[r, 2]))
    cap_max = Float64.(raw["cap_max"])
    km = raw["cap_members"]
    caps = _T01_grouped(km, length(cap_max), r -> Int(km[r, 2]))
    mix_share = Float64.(raw["mix_share"])
    mt = raw["mix_terms"]
    mix = _T01_grouped(mt, length(mix_share), r -> (Int(mt[r, 2]), Int(mt[r, 3])))
    gen_sense = Int.(raw["gen_sense"])
    gen_rhs = Float64.(raw["gen_rhs"])
    gt = raw["gen_terms"]; gc = raw["gen_coef"]
    generic = _T01_grouped(gt, length(gen_sense), r -> (Int(gt[r, 2]), Float64(gc[r])))

    return Dict{String, Any}(
        "D" => D, "cost" => cost, "link_pairs" => link_pairs,
        "balance" => balance, "conflict" => conflict,
        "coverage" => coverage, "coverage_min" => coverage_min,
        "caps" => caps, "cap_max" => cap_max,
        "mix" => mix, "mix_share" => mix_share,
        "generic" => generic, "gen_sense" => gen_sense, "gen_rhs" => gen_rhs,
    )
end

function build_T01_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    D = data["D"]
    cost = data["cost"]
    coverage_min = data["coverage_min"]; cap_max = data["cap_max"]; mix_share = data["mix_share"]
    gen_sense = data["gen_sense"]; gen_rhs = data["gen_rhs"]

    model = optimizer !== nothing ? Model(optimizer) : Model()
    nm(s) = name_constraints ? s : ""

    x = @variable(model, [d = 1:D], Bin, base_name = nm("x"))
    if name_constraints
        for d in 1:D
            set_name(x[d], "x_$(d)")
        end
    end

    @objective(model, Min, sum(cost[d] * x[d] for d in 1:D))

    refs = Dict{Int, Vector{Any}}(g => Any[] for g in 1:7)

    for (k, (a, b)) in enumerate(data["link_pairs"])
        push!(refs[1], @constraint(model, x[a] - x[b] == 0, base_name = nm("c1_$(k)")))
    end

    for (g, terms) in enumerate(data["balance"])
        push!(refs[2], @constraint(model, sum(s * x[d] for (d, s) in terms) == 0, base_name = nm("c2_$(g)")))
    end

    for (g, ds) in enumerate(data["conflict"])
        push!(refs[3], @constraint(model, sum(x[d] for d in ds) <= 1, base_name = nm("c3_$(g)")))
    end

    for (g, ds) in enumerate(data["coverage"])
        push!(refs[4], @constraint(model, sum(x[d] for d in ds) >= coverage_min[g], base_name = nm("c4_$(g)")))
    end

    for (k, ds) in enumerate(data["caps"])
        push!(refs[5], @constraint(model, sum(x[d] for d in ds) <= cap_max[k], base_name = nm("c5_$(k)")))
    end

    for (k, terms) in enumerate(data["mix"])
        push!(refs[6], @constraint(model, sum((f - mix_share[k]) * x[d] for (d, f) in terms) <= 0,
                                   base_name = nm("c6_$(k)")))
    end

    for (q, terms) in enumerate(data["generic"])
        expr = sum(cf * x[d] for (d, cf) in terms)
        ref = if gen_sense[q] == 0
            @constraint(model, expr <= gen_rhs[q], base_name = nm("c7_$(q)"))
        elseif gen_sense[q] == 1
            @constraint(model, expr >= gen_rhs[q], base_name = nm("c7_$(q)"))
        else
            @constraint(model, expr == gen_rhs[q], base_name = nm("c7_$(q)"))
        end
        push!(refs[7], ref)
    end

    groups = Dict{Symbol, Vector{Any}}(Symbol("c$(g)") => refs[g] for g in 1:7)

    return model, groups
end

register_benchmark!("T01", load_T01_npz, build_T01_model)
