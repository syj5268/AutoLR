using NPZ

function load_P01_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    n_items   = Int(raw["n_items"])
    n_periods = Int(raw["n_periods"])

    I = 1:n_items
    T = 1:n_periods

    p_arr = raw["p"]
    h_arr = raw["h"]
    s_arr = raw["s"]
    C_arr = raw["C"]
    d_arr = raw["d"]

    p = Dict(i => Int(p_arr[i]) for i in I)
    h = Dict(i => Int(h_arr[i]) for i in I)
    s = Dict(i => Int(s_arr[i]) for i in I)
    C = Dict(t => Int(C_arr[t]) for t in T)
    d = Dict((i, t) => Int(d_arr[i, t]) for i in I for t in T)

    return Dict{String, Any}(
        "I" => collect(I), "T" => collect(T),
        "p" => p, "h" => h, "s" => s, "C" => C, "d" => d,
        "n_items" => n_items, "n_periods" => n_periods,
    )
end

function build_P01_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    I = data["I"]
    T = data["T"]
    p = data["p"]
    h = data["h"]
    s = data["s"]
    C = data["C"]
    d = data["d"]

    n_periods = length(T)
    M_i = Dict(i => max(sum(d[i, t] for t in T), 1) for i in I)

    model = optimizer !== nothing ? Model(optimizer) : Model()

    x   = @variable(model, [i=I, t=T], lower_bound=0.0,
                    base_name = name_constraints ? "x" : "")
    Inv = @variable(model, [i=I, t=0:n_periods], lower_bound=0.0,
                    base_name = name_constraints ? "Inv" : "")
    y   = @variable(model, [i=I, t=T], Bin,
                    base_name = name_constraints ? "y" : "")

    if name_constraints
        for i in I, t in T
            set_name(x[i, t],   "x_$(i)_$(t)")
            set_name(y[i, t],   "y_$(i)_$(t)")
        end
        for i in I, t in 0:n_periods
            set_name(Inv[i, t], "Inv_$(i)_$(t)")
        end
    end

    @objective(model, Min,
        sum(p[i] * x[i, t] + h[i] * Inv[i, t] + s[i] * y[i, t]
            for i in I for t in T)
    )

    c2_refs = Any[]
    c3_refs = Any[]
    c4_refs = Any[]
    c6_refs = Any[]
    c6_init_refs = Any[]
    c6_term_refs = Any[]

    for i in I, t in T
        cname = name_constraints ? "c2_$(i)_$(t)" : ""
        ref = @constraint(model,
            Inv[i, t-1] + x[i, t] - Inv[i, t] == d[i, t],
            base_name=cname)
        push!(c2_refs, ref)
    end

    for t in T
        cname = name_constraints ? "c3_$(t)" : ""
        ref = @constraint(model,
            sum(x[i, t] for i in I) <= C[t],
            base_name=cname)
        push!(c3_refs, ref)
    end

    for i in I, t in T
        cname = name_constraints ? "c4_$(i)_$(t)" : ""
        ref = @constraint(model, x[i, t] <= M_i[i] * y[i, t], base_name=cname)
        push!(c4_refs, ref)
    end

    for i in I
        ref_init = @constraint(model, Inv[i, 0] == 0,
                               base_name = name_constraints ? "c6_init_$(i)" : "")
        ref_term = @constraint(model, Inv[i, n_periods] == 0,
                               base_name = name_constraints ? "c6_term_$(i)" : "")
        push!(c6_refs, ref_init)
        push!(c6_refs, ref_term)
        push!(c6_init_refs, ref_init)
        push!(c6_term_refs, ref_term)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c2 => c2_refs,
        :c3 => c3_refs,
        :c4 => c4_refs,
        :c6 => c6_refs,

        :c6_init => c6_init_refs,
        :c6_term => c6_term_refs,
    )

    return model, groups
end

register_benchmark!("P01", load_P01_npz, build_P01_model)
