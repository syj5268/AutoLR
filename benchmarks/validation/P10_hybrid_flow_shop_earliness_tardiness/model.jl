using NPZ

function load_P10_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    N = Int(raw["N"])
    S = Int(raw["S"])
    L = Int(raw["L"])

    p_arr = raw["p"]
    s_arr = raw["s"]
    M_arr = raw["M"]
    d_arr = raw["d"]
    alpha_arr = raw["alpha"]
    beta_arr = raw["beta"]

    I = 1:N
    J = 1:S
    T = 1:L
    J_minus = 1:(S - 1)

    p = Dict((j, i) => Int(p_arr[j, i]) for j in J for i in I)
    s = Dict((j, i) => Int(s_arr[j, i]) for j in J for i in I)
    M = Dict(j => Int(M_arr[j]) for j in J)
    d = Dict(i => Int(d_arr[i]) for i in I)
    alpha = Dict(i => Float64(alpha_arr[i]) for i in I)
    beta = Dict(i => Float64(beta_arr[i]) for i in I)

    return Dict{String, Any}(
        "N" => N,
        "S" => S,
        "L" => L,
        "I" => collect(I),
        "J" => collect(J),
        "J_minus" => collect(J_minus),
        "T" => collect(T),
        "p" => p,
        "s" => s,
        "M" => M,
        "d" => d,
        "alpha" => alpha,
        "beta" => beta,
    )
end

function build_P10_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    N = data["N"]
    S = data["S"]
    L = data["L"]
    I = data["I"]
    J = data["J"]
    J_minus = data["J_minus"]
    T = data["T"]
    p = data["p"]
    s = data["s"]
    M = data["M"]
    d = data["d"]
    alpha = data["alpha"]
    beta = data["beta"]

    model = optimizer !== nothing ? Model(optimizer) : Model()

    c = Dict()
    e = Dict()
    t = Dict()
    delta = Dict()

    for i in I, j in J
        c[(i, j)] = @variable(model, lower_bound=0.0)
    end
    for i in I
        e[i] = @variable(model, lower_bound=0.0)
        t[i] = @variable(model, lower_bound=0.0)
    end
    for j in J, i in I, l in T
        delta[(j, i, l)] = @variable(model, binary=true)
    end

    if name_constraints
        for i in I, j in J
            set_name(c[(i, j)], "c_$(i)_$(j)")
        end
        for i in I
            set_name(e[i], "e_$(i)")
            set_name(t[i], "t_$(i)")
        end
        for j in J, i in I, l in T
            set_name(delta[(j, i, l)], "delta_$(j)_$(i)_$(l)")
        end
    end

    @objective(model, Min,
        sum(alpha[i] * e[i] + beta[i] * t[i] for i in I)
    )

    c2_refs = Any[]
    c3_refs = Any[]
    c4_refs = Any[]
    c5_refs = Any[]
    c6_refs = Any[]
    c7_refs = Any[]
    c8_refs = Any[]
    c9_refs = Any[]
    c10_refs = Any[]
    c11_refs = Any[]

    for i in I
        cname = name_constraints ? "c2_$(i)" : ""
        ref = @constraint(model, e[i] >= 0, base_name=cname)
        push!(c2_refs, ref)
    end

    for i in I
        cname = name_constraints ? "c3_$(i)" : ""
        ref = @constraint(model, e[i] >= d[i] - c[(i, S)], base_name=cname)
        push!(c3_refs, ref)
    end

    for i in I
        cname = name_constraints ? "c4_$(i)" : ""
        ref = @constraint(model, t[i] >= 0, base_name=cname)
        push!(c4_refs, ref)
    end

    for i in I
        cname = name_constraints ? "c5_$(i)" : ""
        ref = @constraint(model, t[i] >= c[(i, S)] - d[i], base_name=cname)
        push!(c5_refs, ref)
    end

    for j in J, l in T
        cname = name_constraints ? "c6_$(j)_$(l)" : ""
        ref = @constraint(model, sum(delta[(j, i, l)] for i in I) <= M[j], base_name=cname)
        push!(c6_refs, ref)
    end

    for i in I, l in T
        cname = name_constraints ? "c7_$(i)_$(l)" : ""
        ref = @constraint(model, sum(delta[(j, i, l)] for j in J) <= 1, base_name=cname)
        push!(c7_refs, ref)
    end

    for i in I, j in J_minus
        cname = name_constraints ? "c8_$(i)_$(j)" : ""
        ref = @constraint(model, c[(i, j)] <= c[(i, j + 1)] - p[(j + 1, i)], base_name=cname)
        push!(c8_refs, ref)
    end

    for i in I, j in J
        cname = name_constraints ? "c9_$(i)_$(j)" : ""
        ref = @constraint(model, sum(delta[(j, i, l)] for l in T) == p[(j, i)] + s[(j, i)], base_name=cname)
        push!(c9_refs, ref)
    end

    for i in I, j in J, l in T
        cname = name_constraints ? "c10_$(i)_$(j)_$(l)" : ""
        ref = @constraint(model, l * delta[(j, i, l)] <= c[(i, j)], base_name=cname)
        push!(c10_refs, ref)
    end

    for i in I, j in J, l in T
        cname = name_constraints ? "c11_$(i)_$(j)_$(l)" : ""
        ref = @constraint(model, c[(i, j)] - p[(j, i)] - s[(j, i)] + 1 <= l + L * (1 - delta[(j, i, l)]), base_name=cname)
        push!(c11_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c2 => c2_refs,
        :c3 => c3_refs,
        :c4 => c4_refs,
        :c5 => c5_refs,
        :c6 => c6_refs,
        :c7 => c7_refs,
        :c8 => c8_refs,
        :c9 => c9_refs,
        :c10 => c10_refs,
        :c11 => c11_refs,
    )

    return model, groups
end

register_benchmark!("P10", load_P10_npz, build_P10_model)
