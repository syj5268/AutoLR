using NPZ

function load_T02_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    N = Int(raw["n_entities"])
    P = Int(raw["n_pairs"])
    E = Int(raw["n_edges"])
    size(raw["pair_gap"]) == (P, 4) || error("T02 model.jl: pair_gap shape $(size(raw["pair_gap"])) != ($P, 4)")
    size(raw["edge_dist_ub"]) == (E, 2) || error("T02 model.jl: edge_dist_ub shape != ($E, 2)")

    return Dict{String, Any}(
        "N" => N, "P" => P, "E" => E,
        "center_weight" => Float64(raw["center_weight"]), "center_sum_lb" => Float64(raw["center_sum_lb"]),
        "row_min" => Int.(raw["row_min"]), "row_max" => Int.(raw["row_max"]),
        "col_min" => Int.(raw["col_min"]), "col_max" => Int.(raw["col_max"]),
        "anchor_row" => Float64.(raw["anchor_row"]), "anchor_col" => Float64.(raw["anchor_col"]),
        "pair_i" => Int.(raw["pair_i"]), "pair_j" => Int.(raw["pair_j"]), "pair_gap" => Float64.(raw["pair_gap"]),
        "edge_u" => Int.(raw["edge_u"]), "edge_v" => Int.(raw["edge_v"]),
        "edge_weight" => Float64.(raw["edge_weight"]), "manhattan_lb" => Float64.(raw["manhattan_lb"]),
        "edge_rhs_v_minus_u" => Float64.(raw["edge_rhs_v_minus_u"]),
        "edge_rhs_u_minus_v" => Float64.(raw["edge_rhs_u_minus_v"]),
        "edge_min_axis_dist" => Float64.(raw["edge_min_axis_dist"]),
        "edge_dist_ub" => Float64.(raw["edge_dist_ub"]),
    )
end

_T02_big_m(gap, max_i, min_j) = max(0.0, gap + max_i - min_j)

function build_T02_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    N = data["N"]; P = data["P"]; E = data["E"]
    rmin = data["row_min"]; rmax = data["row_max"]; cmin = data["col_min"]; cmax = data["col_max"]
    arow = data["anchor_row"]; acol = data["anchor_col"]
    pi_ = data["pair_i"]; pj_ = data["pair_j"]; gap = data["pair_gap"]
    eu = data["edge_u"]; ev = data["edge_v"]; ew = data["edge_weight"]; mlb = data["manhattan_lb"]
    rhs1 = data["edge_rhs_v_minus_u"]; rhs2 = data["edge_rhs_u_minus_v"]
    mind = data["edge_min_axis_dist"]; dub = data["edge_dist_ub"]

    model = optimizer !== nothing ? Model(optimizer) : Model()
    nm(s) = name_constraints ? s : ""

    row  = @variable(model, [i = 1:N], Int, lower_bound = rmin[i], upper_bound = rmax[i], base_name = nm("row"))
    col  = @variable(model, [i = 1:N], Int, lower_bound = cmin[i], upper_bound = cmax[i], base_name = nm("col"))
    crow = @variable(model, [i = 1:N], lower_bound = 0.0, base_name = nm("crow"))
    ccol = @variable(model, [i = 1:N], lower_bound = 0.0, base_name = nm("ccol"))
    z    = @variable(model, [p = 1:P, k = 1:4], Bin, base_name = nm("z"))
    drow = @variable(model, [e = 1:E], lower_bound = 0.0, base_name = nm("drow"))
    dcol = @variable(model, [e = 1:E], lower_bound = 0.0, base_name = nm("dcol"))

    if name_constraints
        for i in 1:N
            set_name(row[i], "row_$(i)"); set_name(col[i], "col_$(i)")
            set_name(crow[i], "crow_$(i)"); set_name(ccol[i], "ccol_$(i)")
        end
        for p in 1:P, k in 1:4
            set_name(z[p, k], "z_$(p)_$(k)")
        end
        for e in 1:E
            set_name(drow[e], "drow_$(e)"); set_name(dcol[e], "dcol_$(e)")
        end
    end

    @objective(model, Min,
        sum(ew[e] * (drow[e] + dcol[e]) for e in 1:E)
        + data["center_weight"] * sum(crow[i] + ccol[i] for i in 1:N)
    )

    refs = Dict{Int, Vector{Any}}(g => Any[] for g in 1:15)

    for i in 1:N
        push!(refs[1], @constraint(model, crow[i] >= row[i] - arow[i], base_name = nm("c1_$(i)_1")))
        push!(refs[1], @constraint(model, crow[i] >= arow[i] - row[i], base_name = nm("c1_$(i)_2")))
        push!(refs[2], @constraint(model, ccol[i] >= col[i] - acol[i], base_name = nm("c2_$(i)_1")))
        push!(refs[2], @constraint(model, ccol[i] >= acol[i] - col[i], base_name = nm("c2_$(i)_2")))
    end
    push!(refs[3], @constraint(model, sum(crow[i] + ccol[i] for i in 1:N) >= data["center_sum_lb"], base_name = nm("c3")))

    pair_of = Dict{Tuple{Int, Int}, Tuple{Int, Bool}}()
    for p in 1:P
        i, j = pi_[p], pj_[p]
        pair_of[(i, j)] = (p, true)
        pair_of[(j, i)] = (p, false)
        push!(refs[4], @constraint(model, z[p, 1] + z[p, 2] + z[p, 3] + z[p, 4] == 1, base_name = nm("c4_$(p)")))
        M = _T02_big_m(gap[p, 1], rmax[i], rmin[j])
        push!(refs[5], @constraint(model, row[j] - row[i] >= gap[p, 1] - M * (1 - z[p, 1]), base_name = nm("c5_$(p)_1")))
        M = _T02_big_m(gap[p, 2], rmax[j], rmin[i])
        push!(refs[5], @constraint(model, row[i] - row[j] >= gap[p, 2] - M * (1 - z[p, 2]), base_name = nm("c5_$(p)_2")))
        M = _T02_big_m(gap[p, 3], cmax[i], cmin[j])
        push!(refs[6], @constraint(model, col[j] - col[i] >= gap[p, 3] - M * (1 - z[p, 3]), base_name = nm("c6_$(p)_1")))
        M = _T02_big_m(gap[p, 4], cmax[j], cmin[i])
        push!(refs[6], @constraint(model, col[i] - col[j] >= gap[p, 4] - M * (1 - z[p, 4]), base_name = nm("c6_$(p)_2")))
    end
    length(pair_of) == 2P || error("T02 model.jl: pairs are not unique")

    before(a, b, axis) = (t = pair_of[(a, b)];
                          z[t[1], axis == :row ? (t[2] ? 1 : 2) : (t[2] ? 3 : 4)])
    for a in 1:N, b in (a + 1):N, c in (b + 1):N
        push!(refs[7], @constraint(model, before(a, b, :row) + before(b, c, :row) + before(c, a, :row) <= 2,
                                   base_name = nm("c7_$(a)_$(b)_$(c)_1")))
        push!(refs[7], @constraint(model, before(a, c, :row) + before(c, b, :row) + before(b, a, :row) <= 2,
                                   base_name = nm("c7_$(a)_$(b)_$(c)_2")))
        push!(refs[8], @constraint(model, before(a, b, :col) + before(b, c, :col) + before(c, a, :col) <= 2,
                                   base_name = nm("c8_$(a)_$(b)_$(c)_1")))
        push!(refs[8], @constraint(model, before(a, c, :col) + before(c, b, :col) + before(b, a, :col) <= 2,
                                   base_name = nm("c8_$(a)_$(b)_$(c)_2")))
    end

    for e in 1:E
        u, v = eu[e], ev[e]
        p = pair_of[(u, v)][1]
        push!(refs[9],  @constraint(model, drow[e] + dcol[e] >= mlb[e], base_name = nm("c9_$(e)")))
        push!(refs[10], @constraint(model, drow[e] + row[v] - row[u] >= rhs1[e, 1], base_name = nm("c10_$(e)_1")))
        push!(refs[10], @constraint(model, drow[e] + row[u] - row[v] >= rhs2[e, 1], base_name = nm("c10_$(e)_2")))
        push!(refs[11], @constraint(model, dcol[e] + col[v] - col[u] >= rhs1[e, 2], base_name = nm("c11_$(e)_1")))
        push!(refs[11], @constraint(model, dcol[e] + col[u] - col[v] >= rhs2[e, 2], base_name = nm("c11_$(e)_2")))
        push!(refs[12], @constraint(model, drow[e] >= mind[e, 1] * z[p, 1], base_name = nm("c12_$(e)_1")))
        push!(refs[12], @constraint(model, drow[e] >= mind[e, 1] * z[p, 2], base_name = nm("c12_$(e)_2")))
        push!(refs[13], @constraint(model, dcol[e] >= mind[e, 2] * z[p, 3], base_name = nm("c13_$(e)_1")))
        push!(refs[13], @constraint(model, dcol[e] >= mind[e, 2] * z[p, 4], base_name = nm("c13_$(e)_2")))
        push!(refs[14], @constraint(model, drow[e] <= dub[e, 1], base_name = nm("c14_$(e)")))
        push!(refs[15], @constraint(model, dcol[e] <= dub[e, 2], base_name = nm("c15_$(e)")))
    end

    groups = Dict{Symbol, Vector{Any}}(Symbol("c$(g)") => refs[g] for g in 1:15)

    return model, groups
end

register_benchmark!("T02", load_T02_npz, build_T02_model)
