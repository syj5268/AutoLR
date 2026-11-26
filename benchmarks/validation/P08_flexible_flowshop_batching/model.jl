using JuMP
using NPZ

function load_P08_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    n   = Int(raw["n"])
    n_b = Int(raw["n_b"])
    M   = Int(raw["M"])
    B   = Int(raw["B"])
    T_val = Int(raw["T"])

    N = 1:n
    K = 1:n_b
    times = 0:(T_val - 1)

    p_arr = raw["p"]
    rho_arr = raw["rho"]
    b_arr = raw["b"]
    d_arr = raw["d"]
    w_arr = raw["w"]
    batch_jobs = raw["batch_jobs"]

    p   = Dict(i => Int(p_arr[i]) for i in N)
    rho = Dict(k => Int(rho_arr[k]) for k in K)
    b   = Dict(k => Int(b_arr[k]) for k in K)
    d   = Dict(k => Int(d_arr[k]) for k in K)
    w   = Dict(k => Float64(w_arr[k]) for k in K)

    N_k = Dict{Int, Vector{Int}}()
    for k in K
        N_k[k] = Int[]
        for i in N
            if Int(batch_jobs[k, i]) == 1
                push!(N_k[k], i)
            end
        end
    end

    return Dict{String, Any}(
        "n" => n, "n_b" => n_b, "M" => M, "B" => B, "T" => T_val,
        "N" => collect(N), "K" => collect(K), "times" => collect(times),
        "N_k" => N_k, "p" => p, "rho" => rho, "b" => b, "d" => d, "w" => w
    )
end

function build_P08_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    N, K, times = data["N"], data["K"], data["times"]
    p, rho, b, d, w = data["p"], data["rho"], data["b"], data["d"], data["w"]
    M, B, N_k = data["M"], data["B"], data["N_k"]

    model = if optimizer !== nothing
        Model(optimizer)
    else
        Model()
    end

    x = @variable(model, [i=N, t=times], Bin, base_name = name_constraints ? "x" : "")
    y = @variable(model, [k=K, t=times], Bin, base_name = name_constraints ? "y" : "")
    z = @variable(model, [k=K, t=times], Bin, base_name = name_constraints ? "z" : "")
    tard = @variable(model, [k=K], lower_bound=0.0, base_name = name_constraints ? "Tard" : "")

    if name_constraints
        for i in N, t in times
            set_name(x[i, t], "x_$(i)_$(t)")
        end
        for k in K, t in times
            set_name(y[k, t], "y_$(k)_$(t)")
            set_name(z[k, t], "z_$(k)_$(t)")
        end
        for k in K
            set_name(tard[k], "Tard_$(k)")
        end
    end

    @objective(model, Min, sum(w[k] * tard[k] for k in K))

    c5_refs = Any[]
    c6_refs = Any[]
    c7_refs = Any[]
    c8_refs = Any[]
    c9_refs = Any[]
    c10_refs = Any[]
    c11_refs = Any[]
    c12_refs = Any[]
    c13_refs = Any[]

    for i in N
        cname = name_constraints ? "c5_$(i)" : ""
        ref = @constraint(model, sum(x[i, t] for t in times) == 1, base_name=cname)
        push!(c5_refs, ref)
    end

    for t in times
        cname = name_constraints ? "c6_$(t)" : ""
        ref = @constraint(model,
            sum(x[i, tau] for i in N for tau in max(0, t - p[i] + 1):t) <= M,
            base_name=cname)
        push!(c6_refs, ref)
    end

    for k in K
        Nk_size = length(N_k[k])
        for t in times
            cname = name_constraints ? "c7_$(k)_$(t)" : ""
            ref = @constraint(model,
                sum(x[i, tau] for i in N_k[k] for tau in 0:t) - z[k, t] * Nk_size <= 0,
                base_name=cname)
            push!(c7_refs, ref)
        end
    end

    for k in K
        for t in times
            cname = name_constraints ? "c8_$(k)_$(t)" : ""
            ref = @constraint(model,
                sum(x[i, tau] for i in N_k[k] for tau in 0:t) - z[k, t] >= 0,
                base_name=cname)
            push!(c8_refs, ref)
        end
    end

    for k in K
        for i in N_k[k]
            cname = name_constraints ? "c9_$(k)_$(i)" : ""
            ref = @constraint(model,
                sum(t * (y[k, t] - x[i, t]) for t in times) >= p[i],
                base_name=cname)
            push!(c9_refs, ref)
        end
    end

    for t in times
        cname = name_constraints ? "c10_$(t)" : ""
        ref = @constraint(model,
            sum(
                b[k] * (
                    z[k, t] -
                    (t - rho[k] >= 0 ? sum(y[k, tau] for tau in 0:(t - rho[k])) : 0.0)
                )
                for k in K
            ) <= B,
            base_name=cname)
        push!(c10_refs, ref)
    end

    for t in times
        cname = name_constraints ? "c11_$(t)" : ""
        ref = @constraint(model,
            sum(y[k, tau] for k in K for tau in max(0, t - rho[k] + 1):t) <= 1,
            base_name=cname)
        push!(c11_refs, ref)
    end

    for k in K
        cname = name_constraints ? "c12_$(k)" : ""
        ref = @constraint(model, sum(y[k, t] for t in times) == 1, base_name=cname)
        push!(c12_refs, ref)
    end

    for k in K
        cname = name_constraints ? "c13_$(k)" : ""
        ref = @constraint(model,
            tard[k] >= sum(t * y[k, t] for t in times) + rho[k] - d[k],
            base_name=cname)
        push!(c13_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c5 => c5_refs,
        :c6 => c6_refs,
        :c7 => c7_refs,
        :c8 => c8_refs,
        :c9 => c9_refs,
        :c10 => c10_refs,
        :c11 => c11_refs,
        :c12 => c12_refs,
        :c13 => c13_refs,
    )

    return model, groups
end

register_benchmark!("P08", load_P08_npz, build_P08_model)
