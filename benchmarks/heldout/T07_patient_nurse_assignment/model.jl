using NPZ

function load_T07_npz(path::String)::Dict{String, Any}
    raw = npzread(path)

    D = Int(raw["n_days"])
    S = 3 * D
    SHIFTS  = collect(1:S)
    S_early = [s for s in SHIFTS if s % 3 == 1]
    S_late  = [s for s in SHIFTS if s % 3 == 2]
    S_night = [s for s in SHIFTS if s % 3 == 0]

    num_beds_arr = raw["num_beds"]
    E_room_arr   = raw["E_room"]
    dist_rr_arr  = raw["dist_rr"]
    dist_ar_arr  = raw["dist_ar"]
    works_arr    = raw["works"]
    max_load_arr = raw["max_load"]
    N_prev_arr   = raw["N_prev"]
    skill_req_arr = raw["skill_req"]
    w_load_arr   = raw["w_load"]
    E_pat_arr    = raw["E_pat"]

    R = collect(1:length(num_beds_arr))
    A = collect(1:size(dist_ar_arr, 1))
    E = collect(1:size(E_room_arr, 2))
    N = collect(1:length(raw["skill_level"]))
    P = collect(1:length(raw["ad_shift"]))

    ad_shift  = Dict(p => Int(raw["ad_shift"][p])  for p in P)
    di_shift  = Dict(p => Int(raw["di_shift"][p])  for p in P)
    on_ward(p, s) = ad_shift[p] <= s <= di_shift[p]

    S_n = Dict(n => [s for s in SHIFTS if works_arr[n, s] == 1] for n in N)

    return Dict{String, Any}(
        "S" => S, "SHIFTS" => SHIFTS,
        "S_early" => S_early, "S_late" => S_late, "S_night" => S_night,
        "R" => R, "A" => A, "E" => E, "N" => N, "P" => P,
        "num_beds"  => Dict(r => Int(num_beds_arr[r]) for r in R),
        "E_room"    => Dict(r => Set(e for e in E if E_room_arr[r, e] == 1) for r in R),
        "dist_rr"   => Dict((r, rp) => Float64(dist_rr_arr[r, rp]) for r in R for rp in R),
        "dist_ar"   => Dict((a, r) => Float64(dist_ar_arr[a, r]) for a in A for r in R),
        "walk_circ" => Dict(s => Float64(raw["walk_circ"][s]) for s in SHIFTS),
        "walk_star" => Dict(s => Float64(raw["walk_star"][s]) for s in SHIFTS),
        "skill_level" => Dict(n => Int(raw["skill_level"][n]) for n in N),
        "S_n"       => S_n,
        "max_load"  => Dict((n, s) => Float64(max_load_arr[n, s]) for n in N for s in S_n[n]),
        "ad_shift"  => ad_shift,
        "di_shift"  => di_shift,
        "age_group" => Dict(p => Int(raw["age_group"][p]) for p in P),
        "female"    => Dict(p => raw["female"][p] == 1 for p in P),
        "y_prev"    => Dict(p => Int(raw["y_prev"][p]) + 1 for p in P if raw["y_prev"][p] >= 0),
        "N_prev"    => Dict(p => Set(n for n in N if N_prev_arr[p, n] == 1) for p in P),
        "skill_req" => Dict((p, s) => Int(skill_req_arr[p, s])
                            for p in P for s in SHIFTS if skill_req_arr[p, s] >= 0),
        "w_load"    => Dict((p, s) => Float64(w_load_arr[p, s])
                            for p in P for s in SHIFTS if on_ward(p, s)),
        "E_pat"     => Dict((p, s) => Set(e for e in E if E_pat_arr[p, s, e] == 1)
                            for p in P for s in S_early if on_ward(p, s)),
        "w"         => Float64.(raw["w"]),
    )
end

function _T07_vars!(model, keys, name::String, binary::Bool, name_constraints::Bool)
    vars = Dict{Any, VariableRef}()
    for k in keys
        v = binary ? @variable(model, binary=true) : @variable(model, lower_bound=0.0)
        name_constraints && set_name(v, "$(name)_$(join(k, "_"))")
        vars[k] = v
    end
    return vars
end

function build_T07_model(data::Dict{String, Any};
                         name_constraints::Bool=true,
                         optimizer=nothing)
    S       = data["S"]
    SHIFTS  = data["SHIFTS"]
    S_early = data["S_early"]
    S_late  = data["S_late"]
    S_night = data["S_night"]
    R = data["R"]
    A = data["A"]
    N = data["N"]
    P = data["P"]
    num_beds    = data["num_beds"]
    E_room      = data["E_room"]
    dist_rr     = data["dist_rr"]
    dist_ar     = data["dist_ar"]
    walk_circ   = data["walk_circ"]
    walk_star   = data["walk_star"]
    skill_level = data["skill_level"]
    S_n         = data["S_n"]
    max_load    = data["max_load"]
    ad_shift    = data["ad_shift"]
    di_shift    = data["di_shift"]
    age_group   = data["age_group"]
    female      = data["female"]
    y_prev      = data["y_prev"]
    N_prev      = data["N_prev"]
    skill_req   = data["skill_req"]
    w_load      = data["w_load"]
    E_pat       = data["E_pat"]
    w           = data["w"]

    on_ward(p, s) = ad_shift[p] <= s <= di_shift[p]
    S_day = vcat(S_early, S_late)

    model = optimizer !== nothing ? Model(optimizer) : Model()

    PS_early   = [(p, s) for p in P for s in S_early if on_ward(p, s)]
    trans_idx  = [(p, s) for p in P for s in vcat([0], S_night)
                  if s != S && ad_shift[p] <= s <= di_shift[p] - 1]
    x_idx      = [(p, n, s) for p in P for n in N for s in S_n[n] if on_ward(p, s)]
    skill_idx  = [(p, s) for p in P for s in S_day if on_ward(p, s) && skill_req[(p, s)] >= 1]
    NS         = [(n, s) for n in N for s in S_n[n]]
    fair_s_idx = [(n, n2, s) for n in N for n2 in N for s in S_n[n] if s in S_n[n2]]

    y          = _T07_vars!(model, [(p, r, s) for (p, s) in PS_early for r in R], "y", true, name_constraints)
    f_in_room  = _T07_vars!(model, [(r, s) for r in R for s in S_early], "f_in_room", true, name_constraints)
    m_in_room  = _T07_vars!(model, [(r, s) for r in R for s in S_early], "m_in_room", true, name_constraints)
    vio_gender = _T07_vars!(model, [(r, s) for r in R for s in S_early], "vio_gender", true, name_constraints)
    trans      = _T07_vars!(model, trans_idx, "trans", true, name_constraints)
    ag_max     = _T07_vars!(model, [(r, s) for r in R for s in S_early], "age_group_max", false, name_constraints)
    ag_min     = _T07_vars!(model, [(r, s) for r in R for s in S_early], "age_group_min", false, name_constraints)
    x          = _T07_vars!(model, x_idx, "x", true, name_constraints)
    vio_skill  = _T07_vars!(model, skill_idx, "vio_skill", true, name_constraints)
    ever       = _T07_vars!(model, [(p, n) for p in P for n in N], "ever_assigned", true, name_constraints)
    vio_load   = _T07_vars!(model, NS, "vio_load", false, name_constraints)
    vio_fair_s = _T07_vars!(model, fair_s_idx, "vio_fair_shift", false, name_constraints)
    vio_fair   = _T07_vars!(model, [(n, n2) for n in N for n2 in N], "vio_fair", false, name_constraints)
    in_room    = _T07_vars!(model, [(n, r, s) for (n, s) in NS for r in R], "in_room", true, name_constraints)
    dist       = _T07_vars!(model, NS, "dist", false, name_constraints)
    both       = _T07_vars!(model, [(n, r, rp, s) for (n, s) in NS for r in R for rp in R],
                            "both_rooms", true, name_constraints)

    obj = AffExpr(0.0)

    for v in values(trans)
        add_to_expression!(obj, w[1], v)
    end

    for r in R, s in S_early
        add_to_expression!(obj, w[2], ag_max[(r, s)])
        add_to_expression!(obj, -w[2], ag_min[(r, s)])
    end

    for v in values(vio_gender)
        add_to_expression!(obj, w[3], v)
    end

    for (p, s) in PS_early, r in R
        isempty(setdiff(E_pat[(p, s)], E_room[r])) || add_to_expression!(obj, w[4], y[(p, r, s)])
    end

    for p in P, n in N
        n in N_prev[p] || add_to_expression!(obj, w[5], ever[(p, n)])
    end

    for v in values(vio_skill)
        add_to_expression!(obj, w[6], v)
    end

    for v in Iterators.flatten((values(vio_load), values(vio_fair), values(vio_fair_s)))
        add_to_expression!(obj, w[7], v)
    end

    for v in values(in_room)
        add_to_expression!(obj, w[8], v)
    end

    for v in values(dist)
        add_to_expression!(obj, w[9], v)
    end
    @objective(model, Min, obj)

    c10_refs  = Any[]
    c11_refs  = Any[]
    c12_refs  = Any[]
    c13_refs  = Any[]
    c14_refs  = Any[]
    c15_refs  = Any[]
    c16_refs  = Any[]
    c17_refs  = Any[]
    c18_refs  = Any[]
    c19_refs  = Any[]
    c20_refs  = Any[]
    c21_refs  = Any[]
    c22_refs  = Any[]
    c23_refs  = Any[]
    c24_refs  = Any[]
    c25_refs  = Any[]
    c26_refs  = Any[]
    c27_refs  = Any[]
    c28_refs  = Any[]

    for (p, s) in PS_early
        cname = name_constraints ? "c10_$(p)_$(s)" : ""
        ref = @constraint(model, sum(y[(p, r, s)] for r in R) == 1, base_name=cname)
        push!(c10_refs, ref)
    end

    for r in R, s in S_early
        cname = name_constraints ? "c11_$(r)_$(s)" : ""
        ref = @constraint(model,
            sum(y[(p, r, s)] for p in P if on_ward(p, s)) <= num_beds[r],
            base_name=cname)
        push!(c11_refs, ref)
    end

    for (p, s) in PS_early, r in R
        cname = name_constraints ? "c12_$(p)_$(r)_$(s)" : ""
        in_room_g = female[p] ? f_in_room[(r, s)] : m_in_room[(r, s)]
        ref = @constraint(model, y[(p, r, s)] <= in_room_g, base_name=cname)
        push!(c12_refs, ref)
    end

    for r in R, s in S_early
        cname = name_constraints ? "c13_$(r)_$(s)" : ""
        ref = @constraint(model,
            f_in_room[(r, s)] + m_in_room[(r, s)] <= 1 + vio_gender[(r, s)],
            base_name=cname)
        push!(c13_refs, ref)
    end

    for p in P, s in S_night
        (s != S && ad_shift[p] <= s <= di_shift[p] - 1) || continue
        for r in R
            cname = name_constraints ? "c14_$(p)_$(r)_$(s)" : ""
            ref = @constraint(model,
                y[(p, r, s + 1)] - y[(p, r, s - 2)] <= trans[(p, s)],
                base_name=cname)
            push!(c14_refs, ref)
        end
    end

    for p in P
        ad_shift[p] == 0 || continue
        for r in R
            r == y_prev[p] && continue
            cname = name_constraints ? "c15_$(p)_$(r)" : ""
            ref = @constraint(model, y[(p, r, 1)] <= trans[(p, 0)], base_name=cname)
            push!(c15_refs, ref)
        end
    end

    for (p, s) in PS_early, r in R

        cname = name_constraints ? "c16_$(p)_$(r)_$(s)" : ""
        ref = @constraint(model, ag_max[(r, s)] >= age_group[p] * y[(p, r, s)], base_name=cname)
        push!(c16_refs, ref)

        cname = name_constraints ? "c17_$(p)_$(r)_$(s)" : ""
        ref = @constraint(model,
            ag_min[(r, s)] <= age_group[p] + 12 * (1 - y[(p, r, s)]),
            base_name=cname)
        push!(c17_refs, ref)
    end

    for r in R, s in S_early

        cname = name_constraints ? "c18_$(r)_$(s)" : ""
        ref = @constraint(model,
            ag_min[(r, s)] <= 12 * sum(y[(p, r, s)] for p in P if on_ward(p, s)),
            base_name=cname)
        push!(c18_refs, ref)

        cname = name_constraints ? "c19_$(r)_$(s)" : ""
        ref = @constraint(model, ag_min[(r, s)] <= ag_max[(r, s)], base_name=cname)
        push!(c19_refs, ref)
    end

    for p in P, s in SHIFTS
        on_ward(p, s) || continue
        cname = name_constraints ? "c20_$(p)_$(s)" : ""
        ref = @constraint(model,
            sum(x[(p, n, s)] for n in N if s in S_n[n]) == 1,
            base_name=cname)
        push!(c20_refs, ref)
    end

    for (p, s) in skill_idx
        cname = name_constraints ? "c21_$(p)_$(s)" : ""
        ref = @constraint(model,
            sum(x[(p, n, s)] for n in N if s in S_n[n] && skill_level[n] >= skill_req[(p, s)])
            == 1 - vio_skill[(p, s)],
            base_name=cname)
        push!(c21_refs, ref)
    end

    for (p, n, s) in x_idx
        cname = name_constraints ? "c22_$(p)_$(n)_$(s)" : ""
        ref = @constraint(model, x[(p, n, s)] <= ever[(p, n)], base_name=cname)
        push!(c22_refs, ref)
    end

    for p in P, n in N
        cname = name_constraints ? "c22_$(p)_$(n)" : ""
        if n in N_prev[p]
            ref = @constraint(model, ever[(p, n)] == 1, base_name=cname)
        else
            ref = @constraint(model,
                ever[(p, n)] <= sum(x[(p, n, s)] for s in S_n[n] if on_ward(p, s)),
                base_name=cname)
        end
        push!(c22_refs, ref)
    end

    rel = Dict{Any, AffExpr}()
    for (n, s) in NS
        e = AffExpr(0.0)
        for p in P
            on_ward(p, s) && add_to_expression!(e, w_load[(p, s)] / max_load[(n, s)], x[(p, n, s)])
        end
        rel[(n, s)] = e
    end

    for (n, s) in NS
        cname = name_constraints ? "c23_$(n)_$(s)" : ""
        ref = @constraint(model,
            sum(w_load[(p, s)] * x[(p, n, s)] for p in P if on_ward(p, s))
            <= max_load[(n, s)] + vio_load[(n, s)],
            base_name=cname)
        push!(c23_refs, ref)
    end

    for (n, n2, s) in fair_s_idx
        cname = name_constraints ? "c24_$(n)_$(n2)_$(s)" : ""
        ref = @constraint(model, rel[(n, s)] <= rel[(n2, s)] + vio_fair_s[(n, n2, s)], base_name=cname)
        push!(c24_refs, ref)
    end

    for n in N, n2 in N
        cname = name_constraints ? "c25_$(n)_$(n2)" : ""
        ref = @constraint(model,
            sum(rel[(n, s)] for s in S_n[n]) <= sum(rel[(n2, s)] for s in S_n[n2]) + vio_fair[(n, n2)],
            base_name=cname)
        push!(c25_refs, ref)
    end

    for (p, n, s) in x_idx, r in R
        s_room = s in S_early ? s : (s in S_late ? s - 1 : s - 2)
        cname = name_constraints ? "c26_$(p)_$(n)_$(r)_$(s)" : ""
        ref = @constraint(model, in_room[(n, r, s)] >= x[(p, n, s)] + y[(p, r, s_room)] - 1, base_name=cname)
        push!(c26_refs, ref)
    end

    for (n, s) in NS, r in R, rp in R
        cname = name_constraints ? "c27_$(n)_$(r)_$(rp)_$(s)" : ""
        ref = @constraint(model,
            both[(n, r, rp, s)] >= in_room[(n, r, s)] + in_room[(n, rp, s)] - 1,
            base_name=cname)
        push!(c27_refs, ref)
    end

    for (n, s) in NS
        cname = name_constraints ? "c28_$(n)_$(s)" : ""
        ref = @constraint(model,
            dist[(n, s)] == walk_circ[s] * 0.5 * sum(both[(n, r, rp, s)] * dist_rr[(r, rp)]
                                                     for r in R for rp in R if rp != r)
                            + walk_star[s] * sum(in_room[(n, r, s)] * dist_ar[(a, r)]
                                                 for a in A for r in R),
            base_name=cname)
        push!(c28_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :c10  => c10_refs,
        :c11  => c11_refs,
        :c12  => c12_refs,
        :c13  => c13_refs,
        :c14  => c14_refs,
        :c15  => c15_refs,
        :c16  => c16_refs,
        :c17  => c17_refs,
        :c18  => c18_refs,
        :c19  => c19_refs,
        :c20  => c20_refs,
        :c21  => c21_refs,
        :c22  => c22_refs,
        :c23  => c23_refs,
        :c24  => c24_refs,
        :c25  => c25_refs,
        :c26  => c26_refs,
        :c27  => c27_refs,
        :c28  => c28_refs,
    )

    return model, groups
end

register_benchmark!("T07", load_T07_npz, build_T07_model)
