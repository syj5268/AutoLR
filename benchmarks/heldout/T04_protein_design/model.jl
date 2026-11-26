using NPZ

function load_T04_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    S = Int(raw["n_sites"])
    P = Int(raw["n_pairs"])
    pl   = Int.(raw["pair_left"])
    pr   = Int.(raw["pair_right"])
    nsig = Int.(raw["n_sig"])

    ss = Int.(raw["site_opt_site"]); sg = Int.(raw["site_opt_sig"]); sc = Float64.(raw["site_opt_cost"])
    pp = Int.(raw["pair_opt_pair"]); ls = Int.(raw["pair_opt_lsig"]); rs = Int.(raw["pair_opt_rsig"])
    pc = Float64.(raw["pair_opt_cost"])

    all(1 .<= ss .<= S) && all(0 .<= sg .< nsig[ss]) || error("T04 model.jl: local record index out of range")
    all(1 .<= pp .<= P) && all(0 .<= ls .< nsig[pl[pp]]) && all(0 .<= rs .< nsig[pr[pp]]) ||
        error("T04 model.jl: interaction record index out of range")

    by_site = [Int[] for _ in 1:S]
    by_pair = [Int[] for _ in 1:P]
    for k in eachindex(ss); push!(by_site[ss[k]], k); end
    for k in eachindex(pp); push!(by_pair[pp[k]], k); end
    any(isempty, by_pair) && error("T04 model.jl: a pair has no interaction record")

    return Dict{String, Any}(
        "S" => S, "P" => P, "pair_left" => pl, "pair_right" => pr, "n_sig" => nsig,
        "site_opt_site" => ss, "site_opt_sig" => sg, "site_opt_cost" => sc,
        "pair_opt_pair" => pp, "pair_opt_lsig" => ls, "pair_opt_rsig" => rs, "pair_opt_cost" => pc,
        "by_site" => by_site, "by_pair" => by_pair,
    )
end

function build_T04_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    S = data["S"]; P = data["P"]
    pl = data["pair_left"]; pr = data["pair_right"]; nsig = data["n_sig"]
    ss = data["site_opt_site"]; sg = data["site_opt_sig"]; sc = data["site_opt_cost"]
    pp = data["pair_opt_pair"]; ls = data["pair_opt_lsig"]; rs = data["pair_opt_rsig"]; pc = data["pair_opt_cost"]
    by_site = data["by_site"]; by_pair = data["by_pair"]
    A = length(ss); B = length(pp)

    model = optimizer !== nothing ? Model(optimizer) : Model()

    y = @variable(model, [k = 1:A], Bin, base_name = name_constraints ? "y" : "")
    z = @variable(model, [k = 1:B], Bin, base_name = name_constraints ? "z" : "")
    s = @variable(model, [i = 1:S], Int, lower_bound = 0, upper_bound = nsig[i] - 1,
                  base_name = name_constraints ? "s" : "")

    if name_constraints
        for k in 1:A
            set_name(y[k], "y_$(ss[k])_$(sg[k])")
        end
        for k in 1:B
            set_name(z[k], "z_$(pp[k])_$(ls[k])_$(rs[k])")
        end
        for i in 1:S
            set_name(s[i], "s_$(i)")
        end
    end

    @objective(model, Min, sum(sc[k] * y[k] for k in 1:A) + sum(pc[k] * z[k] for k in 1:B))

    c1_refs = Any[]
    c2_refs = Any[]
    c3_refs = Any[]
    c4_refs = Any[]
    c5_refs = Any[]

    for i in 1:S
        ref = @constraint(model, sum(y[k] for k in by_site[i]) == 1,
                          base_name = name_constraints ? "c1_$(i)" : "")
        push!(c1_refs, ref)
    end

    for p in 1:P
        ref = @constraint(model, sum(z[k] for k in by_pair[p]) == 1,
                          base_name = name_constraints ? "c2_$(p)" : "")
        push!(c2_refs, ref)
    end

    for i in 1:S
        ref = @constraint(model, sum(sg[k] * y[k] for k in by_site[i]) == s[i],
                          base_name = name_constraints ? "c3_$(i)" : "")
        push!(c3_refs, ref)
    end

    for p in 1:P
        r4 = @constraint(model, sum(ls[k] * z[k] for k in by_pair[p]) == s[pl[p]],
                         base_name = name_constraints ? "c4_$(p)" : "")
        r5 = @constraint(model, sum(rs[k] * z[k] for k in by_pair[p]) == s[pr[p]],
                         base_name = name_constraints ? "c5_$(p)" : "")
        push!(c4_refs, r4)
        push!(c5_refs, r5)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c1 => c1_refs,
        :c2 => c2_refs,
        :c3 => c3_refs,
        :c4 => c4_refs,
        :c5 => c5_refs,
    )

    return model, groups
end

register_benchmark!("T04", load_T04_npz, build_T04_model)
