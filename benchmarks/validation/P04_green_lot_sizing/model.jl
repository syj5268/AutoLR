using NPZ

function load_P04_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    nT = Int(raw["nT"])
    nJ = Int(raw["nJ"])
    nM = Int(raw["nM"])

    is_purchasable = raw["is_purchasable"]
    cap_matrix = raw["cap_matrix"]

    d_arr = raw["d"]
    hc_arr = raw["hc"]
    bc_arr = raw["bc"]
    sc_arr = raw["sc"]
    st_arr = raw["st"]
    pc_arr = raw["pc"]
    pt_arr = raw["pt"]
    pe_arr = raw["pe"]
    se_arr = raw["se"]
    ca_arr = raw["ca"]
    em_arr = raw["em"]
    BM_arr = raw["BM"]

    T = collect(1:nT)
    J = collect(1:nJ)
    M = collect(1:nM)

    M_tilde = Set{Int}()
    for m in M
        if is_purchasable[m] == 1
            push!(M_tilde, m)
        end
    end

    M_j = Dict{Int, Set{Int}}()
    for j in J
        capable = Set{Int}()
        for m in M
            if cap_matrix[j, m] == 1
                push!(capable, m)
            end
        end
        M_j[j] = capable
    end

    J_m = Dict{Int, Set{Int}}()
    for m in M
        items = Set{Int}()
        for j in J
            if cap_matrix[j, m] == 1
                push!(items, j)
            end
        end
        J_m[m] = items
    end

    d = Dict{Tuple{Int, Int}, Float64}()
    hc = Dict{Int, Float64}()
    bc = Dict{Int, Float64}()
    sc = Dict{Tuple{Int, Int, Int}, Float64}()
    st = Dict{Tuple{Int, Int, Int}, Float64}()
    pc = Dict{Tuple{Int, Int, Int}, Float64}()
    pt = Dict{Tuple{Int, Int, Int}, Float64}()
    pe = Dict{Tuple{Int, Int, Int}, Float64}()
    se = Dict{Tuple{Int, Int, Int}, Float64}()
    ca = Dict{Tuple{Int, Int}, Float64}()
    em = Dict{Int, Float64}()
    BM = Dict{Tuple{Int, Int, Int}, Float64}()

    for j in J
        hc[j] = Float64(hc_arr[j])
        for t in T
            d[(j, t)] = Float64(d_arr[j, t])
        end
    end

    for m in M
        if m in M_tilde
            bc[m] = Float64(bc_arr[m])
        end
        for t in T
            ca[(m, t)] = Float64(ca_arr[m, t])
        end
    end

    for t in T
        em[t] = Float64(em_arr[t])
    end

    for j in J
        for t in T
            for m in M_j[j]
                sc[(j, t, m)] = Float64(sc_arr[j, t, m])
                st[(j, t, m)] = Float64(st_arr[j, t, m])
                pc[(j, t, m)] = Float64(pc_arr[j, t, m])
                pt[(j, t, m)] = Float64(pt_arr[j, t, m])
                pe[(j, t, m)] = Float64(pe_arr[j, t, m])
                se[(j, t, m)] = Float64(se_arr[j, t, m])
                BM[(j, t, m)] = Float64(BM_arr[j, t, m])
            end
        end
    end

    return Dict{String, Any}(
        "T" => T, "J" => J, "M" => M, "M_tilde" => M_tilde, "M_j" => M_j, "J_m" => J_m,
        "d" => d, "hc" => hc, "bc" => bc, "sc" => sc, "st" => st, "pc" => pc,
        "pt" => pt, "pe" => pe, "se" => se, "ca" => ca, "em" => em, "BM" => BM
    )
end

function build_P04_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    T, J, M = data["T"], data["J"], data["M"]
    M_tilde, M_j, J_m = data["M_tilde"], data["M_j"], data["J_m"]
    d, hc, bc = data["d"], data["hc"], data["bc"]
    sc, st, pc = data["sc"], data["st"], data["pc"]
    pt, pe, se = data["pt"], data["pe"], data["se"]
    ca, em, BM = data["ca"], data["em"], data["BM"]

    model = optimizer !== nothing ? Model(optimizer) : Model()

    X = Dict()
    Y = Dict()
    for j in J, t in T, m in M_j[j]
        X[(j, t, m)] = @variable(model, lower_bound=0.0)
        Y[(j, t, m)] = @variable(model, binary=true)
        if name_constraints
            set_name(X[(j, t, m)], "X_$(j)_$(t)_$(m)")
            set_name(Y[(j, t, m)], "Y_$(j)_$(t)_$(m)")
        end
    end

    I_var = Dict()
    for j in J, t in T
        I_var[(j, t)] = @variable(model, lower_bound=0.0)
        if name_constraints
            set_name(I_var[(j, t)], "I_$(j)_$(t)")
        end
    end

    P = Dict()
    for m in M_tilde
        P[m] = @variable(model, binary=true)
        if name_constraints
            set_name(P[m], "P_$(m)")
        end
    end

    @objective(model, Min,
        sum(sc[(j, t, m)] * Y[(j, t, m)] + pc[(j, t, m)] * X[(j, t, m)]
            for j in J for t in T for m in M_j[j])
      + sum(hc[j] * I_var[(j, t)] for j in J for t in T)
      + sum(bc[m] * P[m] for m in M_tilde)
    )

    I0 = Dict(j => 0.0 for j in J)

    c2_refs = Any[]
    c3_refs = Any[]
    c4_refs = Any[]
    c5_refs = Any[]
    c6_refs = Any[]
    c7_refs = Any[]

    for j in J, t in T
        prev_inv = (t == 1) ? I0[j] : I_var[(j, t-1)]
        cname = name_constraints ? "balance_$(j)_$(t)" : ""
        ref = @constraint(model,
            sum(X[(j, t, m)] for m in M_j[j]) + prev_inv - I_var[(j, t)] == d[(j, t)],
            base_name=cname)
        push!(c2_refs, ref)
    end

    for t in T, m in M
        cname = name_constraints ? "capacity_$(m)_$(t)" : ""
        ref = @constraint(model,
            sum(pt[(j, t, m)] * X[(j, t, m)] + st[(j, t, m)] * Y[(j, t, m)] for j in J_m[m]) <= ca[(m, t)],
            base_name=cname)
        push!(c3_refs, ref)
    end

    for t in T
        cname = name_constraints ? "emission_$(t)" : ""
        ref = @constraint(model,
            sum(pe[(j, t, m)] * X[(j, t, m)] + se[(j, t, m)] * Y[(j, t, m)] for j in J for m in M_j[j]) <= em[t],
            base_name=cname)
        push!(c4_refs, ref)
    end

    for j in J, t in T, m in M_j[j]
        cname = name_constraints ? "bigM_$(j)_$(t)_$(m)" : ""
        ref = @constraint(model,
            X[(j, t, m)] <= BM[(j, t, m)] * Y[(j, t, m)],
            base_name=cname)
        push!(c5_refs, ref)
    end

    for j in J, t in T
        cname = name_constraints ? "one_machine_$(j)_$(t)" : ""
        ref = @constraint(model,
            sum(Y[(j, t, m)] for m in M_j[j]) <= 1,
            base_name=cname)
        push!(c6_refs, ref)
    end

    for j in J, t in T, m in M_j[j]
        if m in M_tilde
            cname = name_constraints ? "purchase_link_$(j)_$(t)_$(m)" : ""
            ref = @constraint(model,
                Y[(j, t, m)] <= P[m],
                base_name=cname)
            push!(c7_refs, ref)
        end
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c2 => c2_refs,
        :c3 => c3_refs,
        :c4 => c4_refs,
        :c5 => c5_refs,
        :c6 => c6_refs,
        :c7 => c7_refs,
    )

    return model, groups
end

register_benchmark!("P04", load_P04_npz, build_P04_model)
