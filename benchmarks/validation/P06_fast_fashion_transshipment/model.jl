using NPZ

function load_P06_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    n_stores   = Int(raw["n_stores"])
    n_products = Int(raw["n_products"])
    n_sizes    = Int(raw["n_sizes"])

    I = 0:(n_stores   - 1)
    P = 0:(n_products - 1)
    K = Dict(p => collect(0:(n_sizes - 1)) for p in P)

    s_arr = raw["s"]
    d_arr = raw["d"]
    r_arr = raw["r"]
    c_arr = raw["c"]
    h_arr = raw["h"]
    A_arr = raw["A"]
    B_arr = raw["B"]

    s = Dict((i, p, k) => Int(s_arr[i+1, p+1, k+1]) for i in I for p in P for k in K[p])
    d = Dict((i, p, k) => Int(d_arr[i+1, p+1, k+1]) for i in I for p in P for k in K[p])
    r = Dict(p => Float64(r_arr[p+1]) for p in P)
    c = Dict(p => Float64(c_arr[p+1]) for p in P)
    h = Dict(p => Float64(h_arr[p+1]) for p in P)
    A = Dict(i => Float64(A_arr[i+1]) for i in I)
    B = Dict(i => Int(B_arr[i+1]) for i in I)

    return Dict{String, Any}(
        "I" => collect(I), "P" => collect(P), "K" => K,
        "r" => r, "c" => c, "h" => h,
        "s" => s, "d" => d, "A" => A, "B" => B,
    )
end

function build_P06_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    I, P, K = data["I"], data["P"], data["K"]
    r, c, h  = data["r"], data["c"], data["h"]
    s, d     = data["s"], data["d"]
    A, B     = data["A"], data["B"]

    model = if optimizer !== nothing
        Model(optimizer)
    else
        Model()
    end

    x = @variable(model, [i=I, j=I, p=P], Bin,
                  base_name = name_constraints ? "x" : "")
    y = @variable(model,
                  [i=I, j=I; i != j], Bin,
                  base_name = name_constraints ? "y" : "")
    z = @variable(model,
                  [i=I, p=P, k=K[p]], lower_bound=0.0,
                  base_name = name_constraints ? "z" : "")
    w = @variable(model,
                  [i=I, p=P, k=K[p]], lower_bound=0.0,
                  base_name = name_constraints ? "w" : "")

    if name_constraints
        for i in I, j in I, p in P
            set_name(x[i, j, p], "x_$(i)_$(j)_$(p)")
        end
        for i in I, j in I
            i == j && continue
            set_name(y[i, j], "y_$(i)_$(j)")
        end
        for i in I, p in P, k in K[p]
            set_name(z[i, p, k], "z_$(i)_$(p)_$(k)")
            set_name(w[i, p, k], "w_$(i)_$(p)_$(k)")
        end
    end

    @objective(model, Max,
        sum(r[p] * z[i, p, k]           for i in I for p in P for k in K[p])
      - sum(c[p] * s[i, p, k] * x[i, j, p]
            for i in I for j in I if j != i for p in P for k in K[p])
      - sum(h[p] * (w[i, p, k] - z[i, p, k])
            for i in I for p in P for k in K[p])
    )

    c4b_refs = Any[]
    c4c_refs = Any[]
    c4d_refs = Any[]
    c4e_refs = Any[]
    c4f_refs = Any[]
    c4g_refs = Any[]
    c4h_refs = Any[]

    for i in I, p in P, k in K[p]
        cname = name_constraints ? "c4b_$(i)_$(p)_$(k)" : ""
        ref = @constraint(model,
            z[i, p, k] <= sum(s[j, p, k] * x[j, i, p] for j in I),
            base_name = cname)
        push!(c4b_refs, ref)

        cname = name_constraints ? "c4c_$(i)_$(p)_$(k)" : ""
        ref = @constraint(model, z[i, p, k] <= d[i, p, k], base_name=cname)
        push!(c4c_refs, ref)

        cname = name_constraints ? "c4d_$(i)_$(p)_$(k)" : ""
        ref = @constraint(model,
            w[i, p, k] == sum(x[j, i, p] * s[j, p, k] for j in I),
            base_name=cname)
        push!(c4d_refs, ref)
    end

    for i in I, p in P
        cname = name_constraints ? "c4e_$(i)_$(p)" : ""
        ref = @constraint(model,
            sum(x[i, j, p] for j in I) == 1,
            base_name=cname)
        push!(c4e_refs, ref)
    end

    for i in I
        cname = name_constraints ? "c4f_$(i)" : ""
        ref = @constraint(model,
            sum(s[i, p, k] * x[i, j, p]
                for j in I if j != i for p in P for k in K[p]) <= A[i],
            base_name=cname)
        push!(c4f_refs, ref)

        cname = name_constraints ? "c4g_$(i)" : ""
        ref = @constraint(model,
            sum(y[i, j] for j in I if j != i) <= B[i],
            base_name=cname)
        push!(c4g_refs, ref)
    end

    for i in I, j in I, p in P
        i == j && continue
        cname = name_constraints ? "c4h_$(i)_$(j)_$(p)" : ""
        ref = @constraint(model, x[i, j, p] <= y[i, j], base_name=cname)
        push!(c4h_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c4b => c4b_refs,
        :c4c => c4c_refs,
        :c4d => c4d_refs,
        :c4e => c4e_refs,
        :c4f => c4f_refs,
        :c4g => c4g_refs,
        :c4h => c4h_refs,
    )

    return model, groups
end

register_benchmark!("P06", load_P06_npz, build_P06_model)
