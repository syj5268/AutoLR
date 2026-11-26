function relax_indices_for_families(mi::ModelInfo, groups::AbstractDict,
                                    raw_families::AbstractVector)::Vector{Int}
    requested = Set(String(x) for x in raw_families)
    isempty(requested) && error("relaxation.families.names must not be empty")
    keys_by_name = Dict(String(key) => key for key in keys(groups))
    missing = sort(collect(setdiff(requested, Set(keys(keys_by_name)))))
    isempty(missing) || error(
        "Unknown relaxation constraint groups: $(join(missing, ", "))")

    name_to_idx = Dict(cd.name => cd.index for cd in mi.constraint_data)
    indices = Int[]
    for family in requested
        for cref in groups[keys_by_name[family]]
            cname = name(cref)
            haskey(name_to_idx, cname) || error(
                "Constraint group $family contains an unindexed row: $cname")
            push!(indices, name_to_idx[cname])
        end
    end
    return sort(unique(indices))
end

function expert_group_keys(relax_ids::AbstractVector, groups::AbstractDict)::Vector{Symbol}
    resolved = Symbol[]
    unknown = String[]
    for raw in relax_ids
        id = string(raw)
        prefixed, plain = Symbol("c$(id)"), Symbol(id)
        if haskey(groups, prefixed)
            push!(resolved, prefixed)
        elseif haskey(groups, plain)
            push!(resolved, plain)
        else
            push!(unknown, id)
        end
    end
    isempty(unknown) || error(
        "expert_relaxation.json: relaxed_constraints id(s) $(join(repr.(unknown), ", ")) match no " *
        "model.jl group key. An id is looked up as the key \"c<id>\" first (\"3\" -> c3), then as the " *
        "key itself (\"capacity\"). Valid group keys: $(join(sort(string.(collect(keys(groups)))), ", ")).")
    return unique(resolved)
end

function validate_expected_relaxed_rows(relaxation_cfg::AbstractDict,
                                        indices::AbstractVector{<:Integer})::Nothing
    expected = get(relaxation_cfg, "expected_relaxed_rows", nothing)
    expected === nothing && return nothing
    expected_rows = Int(expected)
    length(indices) == expected_rows || error(
        "Relaxation family row-count mismatch: expected $expected_rows, got $(length(indices))")
    return nothing
end


function detect_decomposition(lr::LagrangianModel)::DecompositionInfo
    model = lr.working_model
    all_vars = JuMP.all_variables(model)
    remaining_crefs = _collect_all_affine_constraints(model)

    n_vars = length(all_vars)
    n_cons = length(remaining_crefs)

    if n_vars == 0
        return _single_block(all_vars, remaining_crefs)
    end

    var_to_idx = Dict{VariableRef, Int}(v => i for (i, v) in enumerate(all_vars))

    parent = collect(1:n_vars)
    function find(x)
        while parent[x] != x; parent[x] = parent[parent[x]]; x = parent[x] end
        return x
    end
    function unite(x, y)
        px, py = find(x), find(y)
        if px != py; parent[px] = py end
    end

    con_var_map = Vector{Vector{Int}}(undef, n_cons)
    for (ci, cref) in enumerate(remaining_crefs)
        con_obj = constraint_object(cref)
        con_obj.func isa AffExpr || continue
        vidxs = Int[]
        for (var, _) in con_obj.func.terms
            haskey(var_to_idx, var) || continue
            vi = var_to_idx[var]
            push!(vidxs, vi)
        end
        con_var_map[ci] = vidxs
        for i in 2:length(vidxs)
            unite(vidxs[1], vidxs[i])
        end
    end

    comp_to_vars = Dict{Int, Vector{Int}}()
    for i in 1:n_vars
        r = find(i)
        push!(get!(comp_to_vars, r, Int[]), i)
    end

    n_blocks = length(comp_to_vars)
    if n_blocks <= 1
        return _single_block(all_vars, remaining_crefs)
    end

    comp_ids = sort(collect(keys(comp_to_vars)))
    comp_to_block = Dict(r => i for (i, r) in enumerate(comp_ids))

    var_to_block = Dict{Int, Tuple{Int, Int}}()
    block_vars = [comp_to_vars[r] for r in comp_ids]
    for (bid, vidxs) in enumerate(block_vars)
        for (li, gi) in enumerate(vidxs)
            var_to_block[gi] = (bid, li)
        end
    end

    block_cons = [Int[] for _ in 1:n_blocks]
    for (ci, cref) in enumerate(remaining_crefs)
        vidxs = get(con_var_map, ci, Int[])
        if isempty(vidxs)
            push!(block_cons[1], ci)
        else
            r = find(vidxs[1])
            bid = comp_to_block[r]
            push!(block_cons[bid], ci)
        end
    end

    obj_func = objective_function(model)
    var_obj_coefs = Dict{Int, Float64}()
    if obj_func isa AffExpr
        for (var, coef) in obj_func.terms
            haskey(var_to_idx, var) || continue
            var_obj_coefs[var_to_idx[var]] = coef
        end
    end

    dual_contributions_by_var = Dict{Int, Vector{Tuple{Int, Float64}}}()
    for (dual_idx, vexpr) in enumerate(lr.relaxed_violation_exprs)
        for (var, coef) in vexpr.terms
            haskey(var_to_idx, var) || continue
            vi = var_to_idx[var]
            push!(get!(dual_contributions_by_var, vi, Tuple{Int, Float64}[]),
                  (dual_idx, coef))
        end
    end

    blocks = SubproblemBlock[]
    for bid in 1:n_blocks
        vidxs = block_vars[bid]
        vnames = [name(all_vars[gi]) for gi in vidxs]
        cidxs  = block_cons[bid]

        obj_coefs = Dict{Int, Float64}()
        dual_contribs = Tuple{Int, Int, Float64}[]
        for (li, gi) in enumerate(vidxs)
            haskey(var_obj_coefs, gi) && (obj_coefs[li] = var_obj_coefs[gi])
            for (dual_idx, coef) in get(dual_contributions_by_var, gi, Tuple{Int,Float64}[])
                push!(dual_contribs, (dual_idx, li, coef))
            end
        end

        push!(blocks, SubproblemBlock(bid, vidxs, vnames, cidxs, obj_coefs, dual_contribs))
    end

    identical_groups = Dict(bid => [bid] for bid in 1:n_blocks)
    unique_block_ids = collect(1:n_blocks)

    return DecompositionInfo(
        blocks, n_blocks, identical_groups, unique_block_ids,
        Dict{Int, JuMP.Model}(), Dict{Int, Vector{VariableRef}}(),
        var_to_block, true
    )
end

function _single_block(all_vars, remaining_crefs)::DecompositionInfo
    n_vars = length(all_vars)
    vidxs = collect(1:n_vars)
    vnames = [name(v) for v in all_vars]
    cidxs  = collect(1:length(remaining_crefs))
    block = SubproblemBlock(1, vidxs, vnames, cidxs,
                            Dict{Int,Float64}(), Tuple{Int,Int,Float64}[])
    return DecompositionInfo(
        [block], 1, Dict(1=>[1]), [1],
        Dict{Int,JuMP.Model}(), Dict{Int,Vector{VariableRef}}(),
        Dict(i=>(1,i) for i in 1:n_vars), false
    )
end


function detect_identical_blocks!(decomp::DecompositionInfo, lr::LagrangianModel)
    sig_to_group = Dict{Tuple, Vector{Int}}()
    for block in decomp.blocks
        sig = _subproblem_structural_signature(block, lr)
        push!(get!(sig_to_group, sig, Int[]), block.block_id)
    end

    identical_groups = Dict{Int, Vector{Int}}()
    unique_block_ids = Int[]
    for (_, members) in sig_to_group
        rep = minimum(members)
        identical_groups[rep] = sort(members)
        push!(unique_block_ids, rep)
    end
    sort!(unique_block_ids)

    decomp.identical_groups = identical_groups
    decomp.unique_block_ids = unique_block_ids
    return nothing
end
