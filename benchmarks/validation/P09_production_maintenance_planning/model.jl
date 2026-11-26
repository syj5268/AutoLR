using JuMP
using NPZ

function load_P09_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    n_items = Int(raw["n_items"])
    N = Int(raw["N"])
    tau = Int(raw["tau"])
    T_val = Int(raw["T"])
    n_star = Int(raw["n_star"])
    T_PM = Int(raw["T_PM"])
    k = Int(raw["k"])
    NPM = Int(raw["NPM"])
    C_r = Float64(raw["C_r"])
    C_p = Float64(raw["C_p"])

    P = 1:n_items
    H = 1:N

    rho = Float64.(raw["rho"])
    K = Float64.(raw["K"])
    delta_p = Float64.(raw["delta_p"])
    delta_r = Float64.(raw["delta_r"])
    delta_pr = Float64.(raw["delta_pr"])
    C_pr = Float64.(raw["C_pr"])

    d = Int.(raw["d"])
    f = Float64.(raw["f"])
    p_cost = Float64.(raw["p_cost"])
    h = Float64.(raw["h"])
    phi = Float64.(raw["phi"])

    NB_arr = Float64.(raw["NB_arr"])

    return Dict{String, Any}(
        "n_items" => n_items, "N" => N, "tau" => tau, "T" => T_val,
        "n_star" => n_star, "T_PM" => T_PM, "k" => k, "NPM" => NPM,
        "C_r" => C_r, "C_p" => C_p,
        "P" => collect(P), "H" => collect(H),
        "rho" => rho, "K" => K, "delta_p" => delta_p, "delta_r" => delta_r,
        "delta_pr" => delta_pr, "C_pr" => C_pr,
        "d" => d, "f" => f, "p_cost" => p_cost, "h" => h, "phi" => phi,
        "NB_arr" => NB_arr
    )
end

function build_P09_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    P, H, N = data["P"], data["H"], data["N"]
    k, NPM, n_star = data["k"], data["NPM"], data["n_star"]

    d, K, f, p_cost, h, phi = data["d"], data["K"], data["f"], data["p_cost"], data["h"], data["phi"]
    C_r, rho, delta_r, delta_pr, C_pr = data["C_r"], data["rho"], data["delta_r"], data["delta_pr"], data["C_pr"]
    NB_arr = data["NB_arr"]

    model = if optimizer !== nothing
        Model(optimizer)
    else
        Model()
    end

    y = @variable(model, [i=P, t=H], Bin, base_name = name_constraints ? "y" : "")
    x = @variable(model, [i=P, t=H], lower_bound=0.0, base_name = name_constraints ? "x" : "")
    I_var = @variable(model, [i=P, t=H], lower_bound=0.0, base_name = name_constraints ? "I" : "")
    r = @variable(model, [i=P, t=H], lower_bound=0.0, base_name = name_constraints ? "r" : "")
    alpha = @variable(model, [t=H], Bin, base_name = name_constraints ? "alpha" : "")

    z = Dict{Tuple{Int, Int}, VariableRef}()
    for t in H, j in 1:(t-1)
        z[j, t] = @variable(model, binary=true, base_name = name_constraints ? "z_$(j)_$(t)" : "")
    end

    if name_constraints
        for i in P, t in H
            set_name(y[i, t], "y_$(i)_$(t)")
            set_name(x[i, t], "x_$(i)_$(t)")
            set_name(I_var[i, t], "I_$(i)_$(t)")
            set_name(r[i, t], "r_$(i)_$(t)")
        end
        for t in H
            set_name(alpha[t], "alpha_$(t)")
        end
    end

    @objective(model, Min,
        sum(
            f[i, t] * y[i, t] +
            p_cost[i, t] * x[i, t] +
            h[i, t] * I_var[i, t] +
            phi[i, t] * r[i, t]
            for i in P, t in H
        ) +
        sum(
            C_pr[t] * alpha[t] +
            C_r * sum(NB_arr[t - j + 1] * z[j, t] for j in 1:(t - 1))
            for t in 2:N
        ) +
        C_pr[1] * alpha[1]
    )

    c8_refs = Any[]
    c9_1_refs = Any[]
    c9_2_refs = Any[]
    c10_refs = Any[]
    c11_refs = Any[]
    c12_refs = Any[]
    c13_refs = Any[]
    c14_refs = Any[]
    c15_refs = Any[]
    c16_refs = Any[]
    c20_refs = Any[]

    for i in P
        cname = name_constraints ? "bal_$(i)_1" : ""
        ref = @constraint(model, x[i, 1] + r[i, 1] - I_var[i, 1] == d[i, 1], base_name=cname)
        push!(c8_refs, ref)
        for t in 2:N
            cname = name_constraints ? "bal_$(i)_$(t)" : ""
            ref = @constraint(model, x[i, t] + r[i, t] + I_var[i, t - 1] - I_var[i, t] == d[i, t], base_name=cname)
            push!(c8_refs, ref)
        end
    end

    for t in 2:N
        cname = name_constraints ? "cap_$(t)" : ""
        ref = @constraint(model,
            sum(rho[i] * x[i, t] for i in P) +
            delta_pr[t] * alpha[t] +
            delta_r[t] * sum(NB_arr[t - j + 1] * z[j, t] for j in 1:(t - 1)) <= K[t],
            base_name=cname)
        push!(c9_1_refs, ref)
    end

    begin
        cname = name_constraints ? "cap_1" : ""
        ref = @constraint(model,
            sum(rho[i] * x[i, 1] for i in P) + delta_pr[1] * alpha[1] <= K[1],
            base_name=cname)
        push!(c9_2_refs, ref)
    end

    for i in P, t in H
        cname = name_constraints ? "setup_link_$(i)_$(t)" : ""
        M_it = sum(d[i, kk] for kk in t:N)
        ref = @constraint(model, x[i, t] <= M_it * y[i, t], base_name=cname)
        push!(c10_refs, ref)
    end

    for i in P, t in H
        cname = name_constraints ? "shortage_$(i)_$(t)" : ""
        ref = @constraint(model, r[i, t] <= d[i, t], base_name=cname)
        push!(c11_refs, ref)
    end

    for p_idx in 1:NPM
        cname = name_constraints ? "pm_window_$(p_idx)" : ""
        lb = p_idx * n_star + 1 - k
        ub = p_idx * n_star + 1 + k
        ref = @constraint(model, sum(alpha[t] for t in lb:ub) == 1, base_name=cname)
        push!(c12_refs, ref)
    end

    for t in 2:N
        cname = name_constraints ? "no_consecutive_pm_$(t)" : ""
        ref = @constraint(model, alpha[t] + alpha[t - 1] <= 1, base_name=cname)
        push!(c13_refs, ref)
    end

    for t in H, j in 1:(t - 1), kk in (j + 1):t
        cname = name_constraints ? "z_up1_$(j)_$(t)_$(kk)" : ""
        ref = @constraint(model, z[j, t] <= 1 - alpha[kk], base_name=cname)
        push!(c14_refs, ref)
    end

    for t in H, j in 1:(t - 1)
        cname = name_constraints ? "z_up2_$(j)_$(t)" : ""
        ref = @constraint(model, z[j, t] <= alpha[j], base_name=cname)
        push!(c15_refs, ref)
    end

    for t in H, j in 1:(t - 1)
        cname = name_constraints ? "z_low_$(j)_$(t)" : ""
        ref = @constraint(model,
            z[j, t] >= sum(1 - alpha[kk] for kk in (j + 1):t) + alpha[j] - (t - j),
            base_name=cname)
        push!(c16_refs, ref)
    end

    begin
        cname = name_constraints ? "alpha1_fixed" : ""
        ref = @constraint(model, alpha[1] == 1, base_name=cname)
        push!(c20_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c8 => c8_refs,
        Symbol("c9.1") => c9_1_refs,
        Symbol("c9.2") => c9_2_refs,
        :c10 => c10_refs,
        :c11 => c11_refs,
        :c12 => c12_refs,
        :c13 => c13_refs,
        :c14 => c14_refs,
        :c15 => c15_refs,
        :c16 => c16_refs,
        :c20 => c20_refs,
    )

    return model, groups
end

register_benchmark!("P09", load_P09_npz, build_P09_model)
