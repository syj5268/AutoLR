using NPZ

function load_T08_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    L        = Int(raw["n_layers"])
    k_arr    = raw["k"]
    T_arr    = raw["T"]
    S_src    = raw["S_src"]
    S_snk    = raw["S_snk"]
    S_cc     = raw["S_cc"]

    n    = length(k_arr)
    C    = 1:n
    SRC  = 0
    SNK  = n + 1

    k = Dict(i => Int(k_arr[i]) for i in C)
    T = Dict((i, j) => Float64(T_arr[i, j]) for i in C for j in 1:k[i])

    S = Dict{Tuple{Int, Int}, Float64}()
    for i in C
        S[(SRC, i)] = Float64(S_src[i])
        S[(i, SNK)] = Float64(S_snk[i])
    end
    for i in C, j in C
        i != j && (S[(i, j)] = Float64(S_cc[i, j]))
    end

    E    = vcat([[(SRC, i), (i, SNK)] for i in C]...)
    E_cc = [(i, j) for i in C for j in C if i != j]

    return Dict{String, Any}(
        "L" => L, "C" => collect(C), "SRC" => SRC, "SNK" => SNK,
        "k" => k, "T" => T, "S" => S,
        "E" => vcat(E, E_cc), "E_cc" => E_cc,
        "partial_inference" => raw["partial_inference"] == 1,
    )
end

function build_T08_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    L    = data["L"]
    C    = data["C"]
    SRC  = data["SRC"]
    SNK  = data["SNK"]
    k    = data["k"]
    T    = data["T"]
    S    = data["S"]
    E    = data["E"]
    E_cc = data["E_cc"]
    partial_inference = data["partial_inference"]

    model = optimizer !== nothing ? Model(optimizer) : Model()

    s = Dict(i => @variable(model, integer=true, lower_bound=0, upper_bound=L - 1) for i in C)
    b = Dict((i, j) => @variable(model, binary=true) for i in C for j in 1:k[i])
    f = Dict(a => @variable(model, lower_bound=0.0) for a in E)
    d = Dict(a => @variable(model, binary=true) for a in E)
    cond1 = Dict(a => @variable(model, binary=true) for a in (partial_inference ? E_cc : []))
    cond2 = Dict(a => @variable(model, binary=true) for a in (partial_inference ? E_cc : []))

    if name_constraints
        for i in C
            set_name(s[i], "s_$(i)")
            for j in 1:k[i]
                set_name(b[(i, j)], "b_$(i)_$(j)")
            end
        end
        for (u, v) in E
            set_name(f[(u, v)], "f_$(u)_$(v)")
            set_name(d[(u, v)], "d_$(u)_$(v)")
        end
        for (u, v) in keys(cond1)
            set_name(cond1[(u, v)], "cond1_$(u)_$(v)")
            set_name(cond2[(u, v)], "cond2_$(u)_$(v)")
        end
    end

    e = Dict(i => @expression(model, s[i] + sum(j * b[(i, j)] for j in 1:k[i])) for i in C)

    in_edges  = Dict(i => [a for a in E if a[2] == i] for i in C)
    out_edges = Dict(i => [a for a in E if a[1] == i] for i in C)

    @objective(model, Max, sum(f[(SRC, i)] for i in C))

    c1a_refs   = Any[]
    c1b_refs   = Any[]
    c2_refs    = Any[]
    c3_refs    = Any[]
    c4a_refs   = Any[]
    c4b_refs   = Any[]
    c4c_refs   = Any[]
    c4d_refs   = Any[]
    c4e_refs   = Any[]
    c4np1_refs = Any[]
    c4np2_refs = Any[]
    c5_refs    = Any[]

    for i in C
        cname = name_constraints ? "c1a_$(i)" : ""
        ref = @constraint(model, sum(b[(i, j)] for j in 1:k[i]) == 1, base_name=cname)
        push!(c1a_refs, ref)
    end

    for i in C
        cname = name_constraints ? "c1b_$(i)" : ""
        ref = @constraint(model, e[i] <= L, base_name=cname)
        push!(c1b_refs, ref)
    end

    for i in C
        cname = name_constraints ? "c2_$(i)" : ""
        ref = @constraint(model,
            sum(f[a] for a in in_edges[i]) == sum(f[a] for a in out_edges[i]),
            base_name=cname)
        push!(c2_refs, ref)
    end

    for i in C
        cname = name_constraints ? "c3_$(i)" : ""
        ref = @constraint(model,
            sum(f[a] for a in in_edges[i]) <= sum(T[(i, j)] * b[(i, j)] for j in 1:k[i]),
            base_name=cname)
        push!(c3_refs, ref)
    end

    for i in C
        cname = name_constraints ? "c4a_$(i)" : ""
        ref = @constraint(model, s[i] <= L * (1 - d[(SRC, i)]), base_name=cname)
        push!(c4a_refs, ref)
    end

    for i in C
        cname = name_constraints ? "c4b_$(i)" : ""
        ref = @constraint(model, L * d[(i, SNK)] <= e[i], base_name=cname)
        push!(c4b_refs, ref)
    end

    for (i, j) in E_cc
        if partial_inference

            cname = name_constraints ? "c4c_$(i)_$(j)" : ""
            ref = @constraint(model, (L + 1) * (1 - cond1[(i, j)]) >= s[j] - e[i], base_name=cname)
            push!(c4c_refs, ref)

            cname = name_constraints ? "c4d_$(i)_$(j)" : ""
            ref = @constraint(model, e[j] - e[i] >= 1 - (L + 1) * (1 - cond2[(i, j)]), base_name=cname)
            push!(c4d_refs, ref)

            cname = name_constraints ? "c4e_$(i)_$(j)" : ""
            ref = @constraint(model, d[(i, j)] <= 0.5 * cond1[(i, j)] + 0.5 * cond2[(i, j)], base_name=cname)
            push!(c4e_refs, ref)
        else

            cname = name_constraints ? "c4np1_$(i)_$(j)" : ""
            ref = @constraint(model, L * d[(i, j)] <= L + s[j] - e[i], base_name=cname)
            push!(c4np1_refs, ref)

            cname = name_constraints ? "c4np2_$(i)_$(j)" : ""
            ref = @constraint(model, L * d[(i, j)] <= L - s[j] + e[i], base_name=cname)
            push!(c4np2_refs, ref)
        end
    end

    for a in E
        cname = name_constraints ? "c5_$(a[1])_$(a[2])" : ""
        ref = @constraint(model, f[a] <= S[a] * d[a], base_name=cname)
        push!(c5_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c1a => c1a_refs,
        :c1b => c1b_refs,
        :c2  => c2_refs,
        :c3  => c3_refs,
        :c4a => c4a_refs,
        :c4b => c4b_refs,
        :c5  => c5_refs,
    )
    if partial_inference
        groups[:c4c] = c4c_refs
        groups[:c4d] = c4d_refs
        groups[:c4e] = c4e_refs
    else
        groups[:c4np1] = c4np1_refs
        groups[:c4np2] = c4np2_refs
    end

    return model, groups
end

register_benchmark!("T08", load_T08_npz, build_T08_model)
