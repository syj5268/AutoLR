using NPZ

function load_T06_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    n        = Int(raw["n"])
    n_trucks = Int(raw["n_trucks"])
    U        = Int(raw["U"])
    P        = Float64(raw["P"])
    Q        = Float64(raw["Q"])
    H        = Float64(raw["H"])

    d_arr      = raw["d"]
    t_arr      = raw["t"]
    tprime_arr = raw["tprime"]

    v0   = 0
    vend = n + 1
    V    = 0:n+1
    Vs   = 1:n
    M    = 1:n
    K    = 1:n_trucks

    d      = Dict(j => Float64(d_arr[j]) for j in M)
    t      = Dict((i, j) => Float64(t_arr[i+1, j+1]) for i in V for j in V if i != j)
    tprime = Dict((i, j) => Float64(tprime_arr[i, j]) for i in Vs for j in M)

    return Dict{String, Any}(
        "V" => collect(V), "Vs" => collect(Vs), "M" => collect(M), "K" => collect(K),
        "v0" => v0, "vend" => vend,
        "n" => n, "U" => U, "P" => P, "Q" => Q, "H" => H,
        "d" => d, "t" => t, "tprime" => tprime,
    )
end

function build_T06_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    V    = data["V"]
    Vs   = data["Vs"]
    M    = data["M"]
    K    = data["K"]
    v0   = data["v0"]
    vend = data["vend"]
    U    = data["U"]
    P    = data["P"]
    Q    = data["Q"]
    H    = data["H"]
    d      = data["d"]
    t      = data["t"]
    tprime = data["tprime"]

    model = optimizer !== nothing ? Model(optimizer) : Model()

    x     = @variable(model, [i=V, j=V, k=K; i != j], Bin,
                      base_name = name_constraints ? "x" : "")
    y     = @variable(model, [i=Vs, k=K], Bin,
                      base_name = name_constraints ? "y" : "")
    z     = @variable(model, [i=Vs, j=M], Bin,
                      base_name = name_constraints ? "z" : "")
    delta = @variable(model, [i=Vs, j=M, k=K], Bin,
                      base_name = name_constraints ? "delta" : "")
    a     = @variable(model, [i=V, k=K], lower_bound=0.0,
                      base_name = name_constraints ? "a" : "")
    w     = @variable(model, [i=Vs], lower_bound=0.0,
                      base_name = name_constraints ? "w" : "")

    if name_constraints
        for i in V, j in V, k in K
            i != j && set_name(x[i, j, k], "x_$(i)_$(j)_$(k)")
        end
        for i in Vs, k in K
            set_name(y[i, k], "y_$(i)_$(k)")
        end
        for i in Vs, j in M
            set_name(z[i, j], "z_$(i)_$(j)")
            for k in K
                set_name(delta[i, j, k], "delta_$(i)_$(j)_$(k)")
            end
        end
        for i in V, k in K
            set_name(a[i, k], "a_$(i)_$(k)")
        end
        for i in Vs
            set_name(w[i], "w_$(i)")
        end
    end

    @objective(model, Min, sum(a[i, k] for k in K for i in V if i != v0))

    c2a_refs  = Any[]
    c2b_refs  = Any[]
    c3a_refs  = Any[]
    c3b_refs  = Any[]
    c4_refs   = Any[]
    c5_refs   = Any[]
    c6_refs   = Any[]
    c7_refs   = Any[]
    c8_refs   = Any[]
    c9_refs   = Any[]
    c10a_refs = Any[]
    c10b_refs = Any[]
    c10c_refs = Any[]
    c10d_refs = Any[]
    c11_refs  = Any[]
    c12_refs  = Any[]
    c13a_refs = Any[]
    c13b_refs = Any[]
    c14_refs  = Any[]

    for k in K
        cname = name_constraints ? "c2a_$(k)" : ""
        ref = @constraint(model, sum(x[i, v0, k] for i in Vs) == 0, base_name=cname)
        push!(c2a_refs, ref)
    end

    for k in K
        cname = name_constraints ? "c2b_$(k)" : ""
        ref = @constraint(model, sum(x[v0, j, k] for j in Vs) == 1, base_name=cname)
        push!(c2b_refs, ref)
    end

    for k in K
        cname = name_constraints ? "c3a_$(k)" : ""
        ref = @constraint(model, sum(x[i, vend, k] for i in Vs) == 1, base_name=cname)
        push!(c3a_refs, ref)
    end

    for k in K
        cname = name_constraints ? "c3b_$(k)" : ""
        ref = @constraint(model, sum(x[vend, j, k] for j in Vs) == 0, base_name=cname)
        push!(c3b_refs, ref)
    end

    for i in Vs
        cname = name_constraints ? "c4_$(i)" : ""
        ref = @constraint(model,
            sum(x[i, j, k] for k in K for j in V if j != i) == 1,
            base_name=cname)
        push!(c4_refs, ref)
    end

    for j in Vs, k in K
        cname = name_constraints ? "c5_$(j)_$(k)" : ""
        ref = @constraint(model,
            sum(x[i, j, k] for i in V if i != j) == sum(x[j, i, k] for i in V if i != j),
            base_name=cname)
        push!(c5_refs, ref)
    end

    for j in Vs, k in K
        cname = name_constraints ? "c6_$(j)_$(k)" : ""
        ref = @constraint(model,
            sum(x[i, j, k] for i in V if i != j) == y[j, k],
            base_name=cname)
        push!(c6_refs, ref)
    end

    for i in Vs, j in M
        cname = name_constraints ? "c7_$(i)_$(j)" : ""
        ref = @constraint(model, z[i, j] <= sum(y[i, k] for k in K), base_name=cname)
        push!(c7_refs, ref)
    end

    for i in Vs
        cname = name_constraints ? "c8_$(i)" : ""
        ref = @constraint(model,
            sum(z[i, j] for j in M) == sum(y[i, k] for k in K),
            base_name=cname)
        push!(c8_refs, ref)
    end

    for j in M
        cname = name_constraints ? "c9_$(j)" : ""
        ref = @constraint(model, sum(z[i, j] for i in Vs) == 1, base_name=cname)
        push!(c9_refs, ref)
    end

    for i in Vs, j in M, k in K
        sfx = "$(i)_$(j)_$(k)"

        ref = @constraint(model, delta[i, j, k] <= y[i, k],
                          base_name = name_constraints ? "c10a_$(sfx)" : "")
        push!(c10a_refs, ref)

        ref = @constraint(model, delta[i, j, k] <= z[i, j],
                          base_name = name_constraints ? "c10b_$(sfx)" : "")
        push!(c10b_refs, ref)

        ref = @constraint(model, delta[i, j, k] >= y[i, k] + z[i, j] - 1,
                          base_name = name_constraints ? "c10c_$(sfx)" : "")
        push!(c10c_refs, ref)
    end

    for k in K
        cname = name_constraints ? "c10d_$(k)" : ""
        ref = @constraint(model,
            sum(d[j] * delta[i, j, k] for i in Vs for j in M) <= Q,
            base_name=cname)
        push!(c10d_refs, ref)
    end

    for i in Vs
        cname = name_constraints ? "c11_$(i)" : ""
        ref = @constraint(model, sum(d[j] * z[i, j] for j in M) <= U * P, base_name=cname)
        push!(c11_refs, ref)
    end

    for i in V, j in V, k in K
        (i == vend || j == v0 || j == i) && continue
        w_i = i == v0 ? 0.0 : w[i]
        cname = name_constraints ? "c12_$(i)_$(j)_$(k)" : ""
        ref = @constraint(model,
            a[j, k] >= a[i, k] + w_i + t[i, j] - H * (1 - x[i, j, k]),
            base_name=cname)
        push!(c12_refs, ref)
    end

    for i in Vs, k in K
        cname = name_constraints ? "c13a_$(i)_$(k)" : ""
        ref = @constraint(model, a[i, k] <= H * y[i, k], base_name=cname)
        push!(c13a_refs, ref)
    end

    for k in K
        cname = name_constraints ? "c13b_$(k)" : ""
        ref = @constraint(model, a[v0, k] == 0, base_name=cname)
        push!(c13b_refs, ref)
    end

    for i in Vs, j in M
        cname = name_constraints ? "c14_$(i)_$(j)" : ""
        ref = @constraint(model, w[i] >= 2 * tprime[i, j] * z[i, j], base_name=cname)
        push!(c14_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c2a  => c2a_refs,
        :c2b  => c2b_refs,
        :c3a  => c3a_refs,
        :c3b  => c3b_refs,
        :c4   => c4_refs,
        :c5   => c5_refs,
        :c6   => c6_refs,
        :c7   => c7_refs,
        :c8   => c8_refs,
        :c9   => c9_refs,
        :c10a => c10a_refs,
        :c10b => c10b_refs,
        :c10c => c10c_refs,
        :c10d => c10d_refs,
        :c11  => c11_refs,
        :c12  => c12_refs,
        :c13a => c13a_refs,
        :c13b => c13b_refs,
        :c14  => c14_refs,
    )

    return model, groups
end

register_benchmark!("T06", load_T06_npz, build_T06_model)
