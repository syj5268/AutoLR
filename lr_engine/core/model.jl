using JSON


function get_constraint_sense(::Type{S})::Symbol where S
    if S <: MOI.EqualTo
        return :eq
    elseif S <: MOI.LessThan
        return :leq
    elseif S <: MOI.GreaterThan
        return :geq
    else
        return :unknown
    end
end

function get_constraint_violation_expr(model::JuMP.Model, cref)
    con_obj = constraint_object(cref)
    func_expr = con_obj.func
    rhs = _extract_rhs(con_obj.set)

    violation = func_expr - rhs
    return violation
end


function analyze_model(model::JuMP.Model; filepath::String="")::ModelInfo
    obj_sense_moi = objective_sense(model)
    obj_sym = if obj_sense_moi == MOI.MIN_SENSE; :Min
              elseif obj_sense_moi == MOI.MAX_SENSE; :Max
              else :Min end
    vars   = JuMP.all_variables(model)
    vnames = [name(v) for v in vars]

    binary_cnt = integer_cnt = continuous_cnt = free_cnt = fixed_cnt = 0
    discrete_names = Set{String}()
    for v in vars
        vn = name(v)
        if is_fixed(v)
            fixed_cnt += 1
        elseif is_binary(v)
            binary_cnt += 1
            !isempty(vn) && push!(discrete_names, vn)
        elseif is_integer(v)
            integer_cnt += 1
            !isempty(vn) && push!(discrete_names, vn)
        elseif !has_lower_bound(v) && !has_upper_bound(v)
            free_cnt += 1
        else
            continuous_cnt += 1
        end
    end

    constraint_data_list = ConstraintData[]
    con_idx = 0
    ctypes = list_of_constraint_types(model)
    sorted_ctypes = sort(ctypes, by=x -> string(x))
    for (F, S) in sorted_ctypes
        F <: GenericAffExpr || continue
        sense = get_constraint_sense(S)
        sense == :unknown && continue
        for cref in all_constraints(model, F, S)
            con_idx += 1
            cname = name(cref)
            isempty(cname) && (cname = "c_$(con_idx)")
            con_obj = constraint_object(cref)
            n_vars_c = con_obj.func isa AffExpr ? length(con_obj.func.terms) : 0
            rhs = _extract_rhs(con_obj.set)
            push!(constraint_data_list, ConstraintData(
                con_idx, cname, sense, Float64(rhs), n_vars_c
            ))
        end
    end

    return ModelInfo(
        model, filepath, obj_sym,
        vars, vnames,
        binary_cnt, integer_cnt, continuous_cnt, free_cnt, fixed_cnt,
        discrete_names, constraint_data_list
    )
end


function analyze_structure(mi::ModelInfo)::Dict{String, Any}
    result = Dict{String, Any}()

    result["objective_sense"] = mi.objective_sense == :Min ? "minimize" : "maximize"

    result["num_variables"] = length(mi.all_variables)
    result["binary_count"] = mi.binary_count
    result["integer_count"] = mi.integer_count
    result["continuous_count"] = mi.continuous_count
    result["free_count"] = mi.free_count
    result["fixed_count"] = mi.fixed_count

    result["num_constraints"] = length(mi.constraint_data)

    eq_count = count(cd -> cd.sense == :eq, mi.constraint_data)
    ineq_count = count(cd -> cd.sense != :eq, mi.constraint_data)
    result["equality_count"] = eq_count
    result["inequality_count"] = ineq_count

    return result
end


function setup_lagrangian(mi::ModelInfo, relax_config::RelaxByIndices;
                          optimizer=nothing)::LagrangianModel
    relax_indices = _determine_relax_indices(mi, relax_config)

    if isempty(relax_indices)
        @warn "Nothing to relax based on the provided configuration."
    end

    relaxed_cdata = ConstraintData[]
    for cd in mi.constraint_data
        if cd.index in relax_indices
            push!(relaxed_cdata, cd)
        end
    end

    working = copy_model(mi.model)[1]
    if optimizer !== nothing
        set_optimizer(working, optimizer)
    end

    working_crefs = _collect_all_affine_constraints(working)

    relaxed_items = Tuple{ConstraintData, Any}[]
    for cd in relaxed_cdata
        idx = cd.index
        if idx > length(working_crefs)
            @warn "Constraint index $idx is out of range for the working model."
            continue
        end
        push!(relaxed_items, (cd, working_crefs[idx]))
    end

    let
        var_to_relax_cons = Dict{String, Set{Int}}()
        for (relax_id, (_cd, cref)) in enumerate(relaxed_items)
            is_valid(working, cref) || continue
            con_obj = constraint_object(cref)
            con_obj.func isa AffExpr || continue
            for (var, _) in con_obj.func.terms
                vn = name(var)
                if !haskey(var_to_relax_cons, vn)
                    var_to_relax_cons[vn] = Set{Int}()
                end
                push!(var_to_relax_cons[vn], relax_id)
            end
        end

        var_total_cons = Dict{String, Int}()
        for cref in working_crefs
            con_obj = constraint_object(cref)
            con_obj.func isa AffExpr || continue
            for (var, _) in con_obj.func.terms
                vn = name(var)
                var_total_cons[vn] = get(var_total_cons, vn, 0) + 1
            end
        end

        fr_vars = VariableRef[]
        for v in JuMP.all_variables(working)
            is_binary(v) && continue
            has_lower_bound(v) && continue
            vn = name(v)
            relax_cons = get(var_to_relax_cons, vn, Set{Int}())
            isempty(relax_cons) && continue
            total = get(var_total_cons, vn, 0)
            length(relax_cons) < total && continue
            push!(fr_vars, v)
        end

        isempty(fr_vars) && @goto fr_done

        substituted = Set{VariableRef}()
        max_passes = length(fr_vars) + 1
        for _pass in 1:max_passes
            progress = false
            for v in fr_vars
                v in substituted && continue
                vn = name(v)
                relax_cons = var_to_relax_cons[vn]

                fresh_crefs = _collect_all_affine_constraints(working)

                subst_cref = nothing
                subst_expr = nothing
                for cref in fresh_crefs
                    is_valid(working, cref) || continue
                    con_obj = constraint_object(cref)
                    con_obj.func isa AffExpr || continue
                    con_obj.set isa MOI.EqualTo || continue
                    coef_j = get(con_obj.func.terms, v, 0.0)
                    iszero(coef_j) && continue
                    ok = true
                    for (var2, _) in con_obj.func.terms
                        var2 == v && continue
                        if !is_binary(var2) && !has_lower_bound(var2) && !is_fixed(var2)
                            ok = false; break
                        end
                    end
                    ok || continue
                    rhs = con_obj.set.value
                    expr = AffExpr((rhs - con_obj.func.constant) / coef_j)
                    for (var2, coef2) in con_obj.func.terms
                        var2 == v && continue
                        add_to_expression!(expr, -coef2 / coef_j, var2)
                    end
                    subst_cref = cref
                    subst_expr = expr
                    break
                end

                subst_cref === nothing && continue

                obj = objective_function(working)
                if haskey(obj.terms, v)
                    cv = obj.terms[v]
                    delete!(obj.terms, v)
                    add_to_expression!(obj, cv, subst_expr)
                    set_objective_function(working, obj)
                end

                for cref2 in fresh_crefs
                    cref2 == subst_cref && continue
                    is_valid(working, cref2) || continue
                    con2 = constraint_object(cref2)
                    con2.func isa AffExpr || continue
                    cv2 = get(con2.func.terms, v, 0.0)
                    iszero(cv2) && continue
                    for (var3, c3) in subst_expr.terms
                        old_c = normalized_coefficient(cref2, var3)
                        set_normalized_coefficient(cref2, var3, old_c + cv2 * c3)
                    end
                    if !iszero(subst_expr.constant)
                        set_normalized_rhs(cref2, normalized_rhs(cref2) - cv2 * subst_expr.constant)
                    end
                    set_normalized_coefficient(cref2, v, 0.0)
                end

                delete(working, subst_cref)
                fix(v, 0.0; force=true)

                push!(substituted, v)
                progress = true
                @warn "FR variable '$vn' substituted out. " *
                      "Variable eliminated from model to prevent unbounded subproblem."

                filter!(item -> begin
                    _cd, cref_item = item
                    is_valid(working, cref_item)
                end, relaxed_items)
            end
            !progress && break
        end

        for v in fr_vars
            v in substituted && continue
            vn = name(v)
            @error "FR variable '$vn' could not be substituted out (no suitable equality " *
                   "constraint found after $max_passes passes). " *
                   "Subproblem may be unbounded."
        end

        working_crefs = _collect_all_affine_constraints(working)

        @label fr_done
    end

    violation_exprs = AffExpr[]
    crefs_to_delete = []
    relaxed_cdata_valid = ConstraintData[]
    seen_relaxed_crefs = Set{String}()

    for (cd, cref) in relaxed_items
        is_valid(working, cref) || continue

        cref_key = string(JuMP.index(cref))
        if cref_key in seen_relaxed_crefs
            continue
        end
        push!(seen_relaxed_crefs, cref_key)

        viol_expr = get_constraint_violation_expr(working, cref)
        push!(violation_exprs, viol_expr)
        push!(relaxed_cdata_valid, cd)
        push!(crefs_to_delete, cref)
    end
    relaxed_cdata = relaxed_cdata_valid

    for cref in crefs_to_delete
        is_valid(working, cref) || continue
        delete(working, cref)
    end

    let remaining_crefs_after = _collect_all_affine_constraints(working)
        vars_in_remaining = Set{String}()
        for cref in remaining_crefs_after
            con_obj = constraint_object(cref)
            if con_obj.func isa AffExpr
                for (var, _) in con_obj.func.terms
                    push!(vars_in_remaining, name(var))
                end
            end
        end

        for v in JuMP.all_variables(working)
            (!is_binary(v) && !has_lower_bound(v) && !is_fixed(v)) || continue
            if !(name(v) in vars_in_remaining)
                @error "FR variable '$(name(v))' has no remaining constraints after relaxation " *
                       "and was NOT caught by the protection logic. " *
                       "The subproblem will be unbounded. Please report this as a bug."
            end
        end
    end

    original_obj = objective_function(working)  

    n_dual = length(violation_exprs)

    return LagrangianModel(
        mi,
        working,
        relaxed_cdata,
        violation_exprs,
        original_obj,
        n_dual,
        nothing
    )
end

function _determine_relax_indices(mi::ModelInfo, config::RelaxByIndices)::Vector{Int}
    return sort(unique(config.indices))
end

function _determine_relax_indices(mi::ModelInfo, config::RelaxByGroups)::Vector{Int}
    name_to_idx = Dict(cd.name => cd.index for cd in mi.constraint_data)
    idxs = Int[]
    for key in config.group_keys
        haskey(config.groups, key) || continue
        for cref in config.groups[key]
            cname = name(cref)
            haskey(name_to_idx, cname) && push!(idxs, name_to_idx[cname])
        end
    end
    return sort(unique(idxs))
end

function setup_lagrangian(mi::ModelInfo, relax_config::RelaxByGroups;
                          optimizer=nothing)::LagrangianModel
    indices = _determine_relax_indices(mi, relax_config)
    return setup_lagrangian(mi, RelaxByIndices(indices); optimizer=optimizer)
end


function build_block_models!(decomp::DecompositionInfo, lr::LagrangianModel; optimizer=nothing)
    model = lr.working_model
    all_vars = JuMP.all_variables(model)
    remaining_crefs = _collect_all_affine_constraints(model)

    var_ref_to_idx = Dict{VariableRef, Int}()
    for (i, v) in enumerate(all_vars)
        var_ref_to_idx[v] = i
    end

    for rep_id in decomp.unique_block_ids
        block = decomp.blocks[rep_id]

        if optimizer !== nothing
            block_model = Model(optimizer)
        else
            block_model = Model()
        end
        set_silent(block_model)

        global_to_local = Dict{Int, Int}()
        for (li, gi) in enumerate(block.var_indices)
            global_to_local[gi] = li
        end

        n_local = length(block.var_indices)
        local_vars = Vector{VariableRef}(undef, n_local)

        for (li, gi) in enumerate(block.var_indices)
            orig_var = all_vars[gi]
            vn = name(orig_var)

            if is_binary(orig_var)
                local_vars[li] = @variable(block_model, binary=true, base_name=vn)
            elseif is_integer(orig_var)
                local_vars[li] = @variable(block_model, integer=true, base_name=vn)
            else
                local_vars[li] = @variable(block_model, base_name=vn)
            end

            if is_fixed(orig_var)
                fix(local_vars[li], fix_value(orig_var); force=true)
            else
                if has_lower_bound(orig_var)
                    set_lower_bound(local_vars[li], lower_bound(orig_var))
                end
                if has_upper_bound(orig_var)
                    set_upper_bound(local_vars[li], upper_bound(orig_var))
                end
            end
        end

        for con_k in block.constraint_indices
            cref = remaining_crefs[con_k]
            con_obj = constraint_object(cref)
            func = con_obj.func
            set = con_obj.set

            if func isa AffExpr
                local_expr = AffExpr(func.constant)
                for (var, coef) in func.terms
                    if haskey(var_ref_to_idx, var)
                        gi = var_ref_to_idx[var]
                        if haskey(global_to_local, gi)
                            li = global_to_local[gi]
                            add_to_expression!(local_expr, coef, local_vars[li])
                        end
                    end
                end

                if set isa MOI.LessThan
                    @constraint(block_model, local_expr <= set.upper)
                elseif set isa MOI.GreaterThan
                    @constraint(block_model, local_expr >= set.lower)
                elseif set isa MOI.EqualTo
                    @constraint(block_model, local_expr == set.value)
                end
            end
        end

        if isempty(block.constraint_indices)
            for li in 1:n_local
                lv = local_vars[li]
                if !is_binary(lv) && !is_fixed(lv) && !has_lower_bound(lv)
                    orig_vn = name(all_vars[block.var_indices[li]])
                    @error "Block $rep_id: FR variable '$orig_vn' has no block constraints " *
                           "and no lower bound. This should have been prevented by the " *
                           "FR-protection logic in setup_lagrangian. Subproblem will be unbounded."
                end
            end
        end

        @objective(block_model, Min, AffExpr(0.0))

        decomp.block_models[rep_id] = block_model
        decomp.block_local_vars[rep_id] = local_vars
    end

    return nothing
end

function setup_decomposition!(lr::LagrangianModel; optimizer=nothing)
    decomp = detect_decomposition(lr)

    if !decomp.is_decomposed
        @info "Decomposition: single block detected, using monolithic solve."
        lr.decomposition = nothing
        return nothing
    end

    detect_identical_blocks!(decomp, lr)
    build_block_models!(decomp, lr; optimizer=optimizer)

    lr.decomposition = decomp

    @info "Decomposition detected: $(decomp.n_blocks) blocks, $(length(decomp.unique_block_ids)) unique"
    for (rep_id, members) in decomp.identical_groups
        block = decomp.blocks[rep_id]
        @info "  Group (rep=$rep_id): $(length(members)) blocks, $(length(block.var_indices)) vars, $(length(block.constraint_indices)) constraints each"
    end

    return nothing
end

function _fingerprint_groups_for_bids(
    decomp::DecompositionInfo, member_ids::Vector{Int}, dual_vars::Vector{Float64}, obj_sense::Symbol
)::Dict{Vector{Tuple{Int,Float64}}, Vector{Int}}
    obj_fingerprint_groups = Dict{Vector{Tuple{Int, Float64}}, Vector{Int}}()
    for bid in member_ids
        block = decomp.blocks[bid]
        obj_coefs = Dict{Int, Float64}()
        for (li, coef) in block.obj_coefficients
            obj_coefs[li] = get(obj_coefs, li, 0.0) + coef
        end
        for (dual_idx, li, coef) in block.dual_contributions
            penalty_coef = dual_vars[dual_idx] * coef
            if obj_sense == :Min
                obj_coefs[li] = get(obj_coefs, li, 0.0) + penalty_coef
            else
                obj_coefs[li] = get(obj_coefs, li, 0.0) - penalty_coef
            end
        end
        fingerprint = sort([(li, coef) for (li, coef) in obj_coefs], by=x->x[1])
        if !haskey(obj_fingerprint_groups, fingerprint)
            obj_fingerprint_groups[fingerprint] = Int[]
        end
        push!(obj_fingerprint_groups[fingerprint], bid)
    end
    return obj_fingerprint_groups
end

mutable struct _ParallelSolveState
    n_workers::Int
    solver_type::String
    owner::Vector{Int}
    rep_of::Vector{Int}
    envs::Vector{Any}
    models::Dict{Int, Tuple{JuMP.Model, Vector{VariableRef}}}
end

const _PARALLEL_STATES = WeakKeyDict{DecompositionInfo, _ParallelSolveState}()
const _PARALLEL_STATES_LOCK = ReentrantLock()

function _assign_owners(weights::AbstractVector{<:Real}, n_workers::Integer)::Vector{Int}
    owner = zeros(Int, length(weights))
    load = zeros(Float64, max(1, n_workers))
    for i in sortperm(weights; rev=true)
        w = argmin(load)
        owner[i] = w
        load[w] += weights[i]
    end
    return owner
end

function _parallel_state!(decomp::DecompositionInfo, solver_type::String)::_ParallelSolveState
    lock(_PARALLEL_STATES_LOCK) do
        state = get(_PARALLEL_STATES, decomp, nothing)
        n_workers = Threads.nthreads()
        if state === nothing || state.n_workers != n_workers || state.solver_type != solver_type
            weights = [length(b.var_indices) + length(b.constraint_indices) for b in decomp.blocks]
            rep_of = collect(1:decomp.n_blocks)
            for (rep_id, member_ids) in decomp.identical_groups
                for bid in member_ids
                    rep_of[bid] = rep_id
                end
            end
            state = _ParallelSolveState(n_workers, solver_type, _assign_owners(weights, n_workers),
                                        rep_of, Any[nothing for _ in 1:n_workers],
                                        Dict{Int, Tuple{JuMP.Model, Vector{VariableRef}}}())
            for (rep_id, model) in decomp.block_models
                state.models[rep_id] = (model, decomp.block_local_vars[rep_id])
            end
            _PARALLEL_STATES[decomp] = state
        end
        return state
    end
end

function _worker_optimizer(state::_ParallelSolveState, worker::Int)
    if lowercase(state.solver_type) == "gurobi"
        if state.envs[worker] === nothing
            state.envs[worker] = Gurobi.Env()
        end
        env = state.envs[worker]
        return optimizer_with_attributes(() -> Gurobi.Optimizer(env), "OutputFlag" => 0, "Threads" => 1)
    end
    return _get_optimizer(state.solver_type)
end

function _model_for_block!(state::_ParallelSolveState, decomp::DecompositionInfo, bid::Int)
    haskey(state.models, bid) && return state.models[bid]
    rep_id = state.rep_of[bid]
    template = decomp.block_models[rep_id]
    model, refmap = copy_model(template)
    set_optimizer(model, _worker_optimizer(state, state.owner[bid]))
    set_silent(model)
    local_vars = [refmap[v] for v in decomp.block_local_vars[rep_id]]
    state.models[bid] = (model, local_vars)
    return state.models[bid]
end

function _solve_subproblem_decomposed_parallel!(
    lr::LagrangianModel, dual_vars::Vector{Float64}, decomp::DecompositionInfo;
    time_limit_sec::Union{Nothing, Real}=nothing, solver_type::String="gurobi",
)::Tuple{Float64, Vector{Float64}, Dict}
    obj_sense = lr.original.objective_sense

    constant = lr.original_obj_expr.constant
    for i in 1:lr.n_dual
        if obj_sense == :Min
            constant += dual_vars[i] * lr.relaxed_violation_exprs[i].constant
        else
            constant -= dual_vars[i] * lr.relaxed_violation_exprs[i].constant
        end
    end

    task_reps = Int[]
    task_fingerprints = Vector{Tuple{Int,Float64}}[]
    task_groups = Vector{Int}[]
    task_structural_digests = String[]
    task_structural_multiplicities = Int[]
    for (rep_id, member_ids) in sort!(collect(decomp.identical_groups), by=first)
        groups = _fingerprint_groups_for_bids(decomp, member_ids, dual_vars, obj_sense)
        digest = _subproblem_structural_digest(
            _subproblem_structural_signature(decomp.blocks[rep_id], lr),
        )
        for (fingerprint, block_group) in sort!(collect(groups), by=pair -> repr(first(pair)))
            push!(task_reps, rep_id)
            push!(task_fingerprints, fingerprint)
            push!(task_groups, sort(block_group))
            push!(task_structural_digests, digest)
            push!(task_structural_multiplicities, length(member_ids))
        end
    end
    n_tasks = length(task_reps)

    state = _parallel_state!(decomp, solver_type)
    task_block = [rep in group ? rep : first(group) for (rep, group) in zip(task_reps, task_groups)]
    task_model = [_model_for_block!(state, decomp, bid) for bid in task_block]
    worker_tasks = [Int[] for _ in 1:state.n_workers]
    for i in sortperm([length(decomp.blocks[b].var_indices) + length(decomp.blocks[b].constraint_indices)
                       for b in task_block]; rev=true)
        push!(worker_tasks[state.owner[task_block[i]]], i)
    end

    deadline = time_limit_sec === nothing ? nothing : time() + Float64(time_limit_sec)

    task_status = fill("", n_tasks)
    task_kind = fill("", n_tasks)
    task_obj_val = fill(NaN, n_tasks)
    task_is_bound = fill(false, n_tasks)
    task_abs_gap = fill(0.0, n_tasks)
    task_local_vals = Vector{Vector{Float64}}(undef, n_tasks)
    task_solve_sec = Vector{Union{Nothing,Float64}}(undef, n_tasks)
    fill!(task_solve_sec, nothing)

    solve_task = function (i::Int)
        rep_id = task_reps[i]
        fingerprint = task_fingerprints[i]
        local_vars_template = decomp.block_local_vars[rep_id]
        n_local = length(local_vars_template)

        remaining = deadline === nothing ? nothing : deadline - time()
        if remaining !== nothing && remaining <= 0.0
            task_kind[i] = "no_budget"
            task_status[i] = "TIME_LIMIT"
            return nothing
        end

        block_model, local_vars = task_model[i]

        block_obj_expr = AffExpr(0.0)
        for (li, coef) in fingerprint
            add_to_expression!(block_obj_expr, coef, local_vars[li])
        end
        if obj_sense == :Min
            @objective(block_model, Min, block_obj_expr)
        else
            @objective(block_model, Max, block_obj_expr)
        end

        set_time_limit_sec(block_model, remaining === nothing ? nothing : max(remaining, 0.0))
        started_ns = time_ns()
        optimize!(block_model)
        task_solve_sec[i] = Float64(time_ns() - started_ns) / 1.0e9

        status = termination_status(block_model)
        task_status[i] = string(status)
        is_unbounded_status = status == MOI.DUAL_INFEASIBLE || status == MOI.INFEASIBLE_OR_UNBOUNDED
        raw_obj_val = has_values(block_model) ? objective_value(block_model) : NaN
        is_unbounded_val = isfinite(raw_obj_val) ? false : (obj_sense == :Min ? raw_obj_val == -Inf : raw_obj_val == Inf)

        if is_unbounded_status || is_unbounded_val
            task_kind[i] = "unbounded"
        elseif !has_values(block_model)
            task_kind[i] = status == MOI.INFEASIBLE ? "infeasible" : (status == MOI.TIME_LIMIT ? "timeout" : "other")
        else
            task_obj_val[i] = status == MOI.OPTIMAL ? objective_value(block_model) : objective_bound(block_model)
            task_is_bound[i] = status != MOI.OPTIMAL
            status == MOI.OPTIMAL && (task_abs_gap[i] = _proven_optimal_abs_gap(block_model))
            task_local_vals[i] = Float64[value(local_vars[li]) for li in 1:n_local]
        end
        return nothing
    end

    @sync for tasks in worker_tasks
        isempty(tasks) && continue
        Threads.@spawn foreach(solve_task, tasks)
    end

    task_log = _new_subproblem_task_log()
    for i in 1:n_tasks
        _record_subproblem_task!(task_log, _subproblem_task_observation(
            structural_digest=task_structural_digests[i],
            structural_multiplicity=task_structural_multiplicities[i],
            objective_multiplicity=length(task_groups[i]),
            solve_sec=task_solve_sec[i],
            termination=_subproblem_termination(task_kind[i], task_is_bound[i]),
            is_bound=task_is_bound[i],
            execution_mode="parallel",
        ))
    end
    all_var_values = Dict{String, Float64}()
    total_block_obj = 0.0
    solver_status = "OPTIMAL"
    any_block_is_bound = false
    total_abs_gap = 0.0
    n_actual_solves = task_log["total_actual_solves"]

    for i in 1:n_tasks
        kind = task_kind[i]
        if kind == "unbounded"
            sorted_coefs = sort(collect(task_fingerprints[i]), by=x -> x[2])
            n_show = min(5, length(sorted_coefs))
            @warn "Block(s) $(task_groups[i]) unbounded (status=$(task_status[i])). Lagrangian subproblem is unbounded." *
                  " Top negative obj coefs: $(sorted_coefs[1:n_show])"
            unbounded_obj = obj_sense == :Min ? -Inf : Inf
            raw_data = Dict{String, Any}(
                "solver_status" => task_status[i], "variables" => Dict{String, Float64}(),
                "objective_value" => unbounded_obj, "subgradient" => zeros(Float64, lr.n_dual),
                "dual_variables" => copy(dual_vars),
                "subproblem_failure_kind" => "unbounded",
            )
            return (unbounded_obj, zeros(Float64, lr.n_dual), _attach_subproblem_task_log!(raw_data, task_log))
        elseif kind == "timeout" || kind == "other" || kind == "no_budget"
            @warn "Block(s) $(task_groups[i]) found no feasible solution (status=$(task_status[i])). Lagrangian subproblem failed."
            failed_obj = obj_sense == :Min ? -Inf : Inf
            raw_data = Dict{String, Any}(
                "solver_status" => task_status[i], "variables" => Dict{String, Float64}(),
                "objective_value" => failed_obj, "subgradient" => zeros(Float64, lr.n_dual),
                "dual_variables" => copy(dual_vars),
                "subproblem_failure_kind" => kind == "no_budget" ? "timeout" : kind,
            )
            return (failed_obj, zeros(Float64, lr.n_dual), _attach_subproblem_task_log!(raw_data, task_log))
        end

        rep_id = task_reps[i]
        n_local = length(decomp.block_local_vars[rep_id])
        block_obj_val = kind == "infeasible" ? 0.0 : task_obj_val[i]
        local_vals = kind == "infeasible" ? zeros(n_local) : task_local_vals[i]
        any_block_is_bound |= task_is_bound[i]
        kind == "infeasible" || (total_abs_gap += length(task_groups[i]) * task_abs_gap[i])

        for bid_copy in task_groups[i]
            block_copy = decomp.blocks[bid_copy]
            total_block_obj += block_obj_val
            for (li, gi) in enumerate(block_copy.var_indices)
                vn = block_copy.var_names[li]
                if !isempty(vn)
                    all_var_values[vn] = local_vals[li]
                end
            end
        end
    end

    dual_obj = total_block_obj + constant
    subgradient = zeros(Float64, lr.n_dual)
    for i in 1:lr.n_dual
        g_i = lr.relaxed_violation_exprs[i].constant
        for (var, coef) in lr.relaxed_violation_exprs[i].terms
            vn = name(var)
            if haskey(all_var_values, vn)
                g_i += coef * all_var_values[vn]
            end
        end
        subgradient[i] = g_i
    end

    raw_data = Dict{String, Any}()
    raw_data["solver_status"] = solver_status
    raw_data["variables"] = all_var_values
    raw_data["objective_value"] = dual_obj
    raw_data["subgradient"] = subgradient
    raw_data["dual_variables"] = copy(dual_vars)
    raw_data["dual_obj_is_bound"] = any_block_is_bound
    raw_data["dual_obj_abs_gap"] = total_abs_gap
    raw_data["decomposition_stats"] = Dict{String, Any}(
        "n_blocks" => decomp.n_blocks,
        "n_unique" => length(decomp.unique_block_ids),
        "n_solves" => n_actual_solves,
    )
    _attach_subproblem_task_log!(raw_data, task_log)

    return (dual_obj, subgradient, raw_data)
end

function solve_subproblem_decomposed!(lr::LagrangianModel, dual_vars::Vector{Float64},
                                      decomp::DecompositionInfo;
                                      time_limit_sec::Union{Nothing, Real}=nothing,
                                      parallel::Bool=false,
                                      solver_type::String="gurobi")::Tuple{Float64, Vector{Float64}, Dict}
    if parallel
        return _solve_subproblem_decomposed_parallel!(lr, dual_vars, decomp;
                                                       time_limit_sec=time_limit_sec, solver_type=solver_type)
    end

    obj_sense = lr.original.objective_sense

    constant = lr.original_obj_expr.constant
    for i in 1:lr.n_dual
        if obj_sense == :Min
            constant += dual_vars[i] * lr.relaxed_violation_exprs[i].constant
        else
            constant -= dual_vars[i] * lr.relaxed_violation_exprs[i].constant
        end
    end

    total_block_obj = 0.0
    block_solutions = Dict{Int, Tuple{Float64, Vector{Float64}}}()
    all_var_values = Dict{String, Float64}()
    solver_status = "OPTIMAL"

    n_actual_solves = 0
    task_log = _new_subproblem_task_log()
    any_block_is_bound = false
    total_abs_gap = 0.0
    remaining_budget = time_limit_sec === nothing ? nothing : Float64(time_limit_sec)

    for (rep_id, member_ids) in sort!(collect(decomp.identical_groups), by=first)
        block_model = decomp.block_models[rep_id]
        local_vars = decomp.block_local_vars[rep_id]
        n_local = length(local_vars)
        structural_digest = _subproblem_structural_digest(
            _subproblem_structural_signature(decomp.blocks[rep_id], lr),
        )

        obj_fingerprint_groups = _fingerprint_groups_for_bids(decomp, member_ids, dual_vars, obj_sense)

        for (fingerprint, block_group) in sort!(collect(obj_fingerprint_groups), by=pair -> repr(first(pair)))
            sort!(block_group)
            bid = block_group[1]
            block = decomp.blocks[bid]

            block_obj_expr = AffExpr(0.0)
            for (li, coef) in fingerprint
                add_to_expression!(block_obj_expr, coef, local_vars[li])
            end

            if obj_sense == :Min
                @objective(block_model, Min, block_obj_expr)
            else
                @objective(block_model, Max, block_obj_expr)
            end

            if remaining_budget !== nothing && remaining_budget <= 0.0
                @warn "Block $bid: no subproblem time budget left for this iteration (time_limit_sec=$time_limit_sec exhausted by earlier blocks)."
                failed_obj = obj_sense == :Min ? -Inf : Inf
                raw_data = Dict{String, Any}(
                    "solver_status" => "TIME_LIMIT",
                    "variables" => Dict{String, Float64}(),
                    "objective_value" => failed_obj,
                    "subgradient" => zeros(Float64, lr.n_dual),
                    "dual_variables" => copy(dual_vars),
                    "subproblem_failure_kind" => "timeout"
                )
                _record_subproblem_task!(task_log, _subproblem_task_observation(
                    structural_digest=structural_digest,
                    structural_multiplicity=length(member_ids),
                    objective_multiplicity=length(block_group),
                    solve_sec=nothing,
                    termination="no_budget",
                    is_bound=false,
                    execution_mode="serial",
                ))
                return (failed_obj, zeros(Float64, lr.n_dual), _attach_subproblem_task_log!(raw_data, task_log))
            end
            if remaining_budget !== nothing
                set_time_limit_sec(block_model, remaining_budget)
            end
            started_ns = time_ns()
            optimize!(block_model)
            solve_sec = Float64(time_ns() - started_ns) / 1.0e9
            n_actual_solves += 1
            if remaining_budget !== nothing
                remaining_budget -= solve_sec
            end

            status = termination_status(block_model)
            is_unbounded_status = status == MOI.DUAL_INFEASIBLE || status == MOI.INFEASIBLE_OR_UNBOUNDED
            raw_obj_val = has_values(block_model) ? objective_value(block_model) : NaN
            is_unbounded_val = isfinite(raw_obj_val) ? false : (obj_sense == :Min ? raw_obj_val == -Inf : raw_obj_val == Inf)
            task_kind = if is_unbounded_status || is_unbounded_val
                "unbounded"
            elseif !has_values(block_model)
                status == MOI.INFEASIBLE ? "infeasible" : (status == MOI.TIME_LIMIT ? "timeout" : "other")
            else
                ""
            end
            task_is_bound = task_kind == "" && status != MOI.OPTIMAL
            _record_subproblem_task!(task_log, _subproblem_task_observation(
                structural_digest=structural_digest,
                structural_multiplicity=length(member_ids),
                objective_multiplicity=length(block_group),
                solve_sec=solve_sec,
                termination=_subproblem_termination(task_kind, task_is_bound),
                is_bound=task_is_bound,
                execution_mode="serial",
            ))

            if !has_values(block_model) || is_unbounded_status || is_unbounded_val
                solver_status = string(status)
                if is_unbounded_status || is_unbounded_val
                    sorted_coefs = sort(collect(fingerprint), by=x->x[2])
                    n_show = min(5, length(sorted_coefs))
                    @warn "Block $bid is unbounded (status=$status, obj=$raw_obj_val). Lagrangian subproblem is unbounded." *
                          " Top negative obj coefs: $(sorted_coefs[1:n_show])"
                    unbounded_obj = obj_sense == :Min ? -Inf : Inf
                    raw_data = Dict{String, Any}(
                        "solver_status" => string(status),
                        "variables" => Dict{String, Float64}(),
                        "objective_value" => unbounded_obj,
                        "subgradient" => zeros(Float64, lr.n_dual),
                        "dual_variables" => copy(dual_vars),
                        "subproblem_failure_kind" => "unbounded"
                    )
                    return (unbounded_obj, zeros(Float64, lr.n_dual), _attach_subproblem_task_log!(raw_data, task_log))
                elseif status == MOI.INFEASIBLE
                    for bid_copy in block_group
                        block_solutions[bid_copy] = (0.0, zeros(n_local))
                    end
                    continue
                else
                    @warn "Block $bid found no feasible solution before its time limit (status=$status). Lagrangian subproblem failed."
                    failed_obj = obj_sense == :Min ? -Inf : Inf
                    failure_kind = status == MOI.TIME_LIMIT ? "timeout" : "other"
                    raw_data = Dict{String, Any}(
                        "solver_status" => string(status),
                        "variables" => Dict{String, Float64}(),
                        "objective_value" => failed_obj,
                        "subgradient" => zeros(Float64, lr.n_dual),
                        "dual_variables" => copy(dual_vars),
                        "subproblem_failure_kind" => failure_kind
                    )
                    return (failed_obj, zeros(Float64, lr.n_dual), _attach_subproblem_task_log!(raw_data, task_log))
                end
            end

            if status == MOI.OPTIMAL
                block_obj_val = objective_value(block_model)
                total_abs_gap += length(block_group) * _proven_optimal_abs_gap(block_model)
            else
                block_obj_val = objective_bound(block_model)
                any_block_is_bound = true
            end

            local_vals = Float64[value(local_vars[li]) for li in 1:n_local]

            for bid_copy in block_group
                block_copy = decomp.blocks[bid_copy]
                total_block_obj += block_obj_val
                block_solutions[bid_copy] = (block_obj_val, local_vals)

                for (li, gi) in enumerate(block_copy.var_indices)
                    vn = block_copy.var_names[li]
                    if !isempty(vn)
                        all_var_values[vn] = local_vals[li]
                    end
                end
            end
        end
    end

    dual_obj = total_block_obj + constant

    subgradient = zeros(Float64, lr.n_dual)
    for i in 1:lr.n_dual
        g_i = lr.relaxed_violation_exprs[i].constant

        for (var, coef) in lr.relaxed_violation_exprs[i].terms
            vn = name(var)
            if haskey(all_var_values, vn)
                g_i += coef * all_var_values[vn]
            end
        end

        subgradient[i] = g_i
    end

    raw_data = Dict{String, Any}()
    raw_data["solver_status"] = solver_status
    raw_data["variables"] = all_var_values
    raw_data["objective_value"] = dual_obj
    raw_data["subgradient"] = subgradient
    raw_data["dual_variables"] = copy(dual_vars)
    raw_data["dual_obj_is_bound"] = any_block_is_bound
    raw_data["dual_obj_abs_gap"] = total_abs_gap
    raw_data["decomposition_stats"] = Dict{String, Any}(
        "n_blocks" => decomp.n_blocks,
        "n_unique" => length(decomp.unique_block_ids),
        "n_solves" => n_actual_solves
    )
    _attach_subproblem_task_log!(raw_data, task_log)

    return (dual_obj, subgradient, raw_data)
end

function solve_subproblem!(lr::LagrangianModel, dual_vars::Vector{Float64};
                           time_limit_sec::Union{Nothing, Real}=nothing,
                           parallel::Bool=false,
                           solver_type::String="gurobi",
                           report_unbounded::Bool=false)::Tuple{Float64, Vector{Float64}, Dict}
    if length(dual_vars) != lr.n_dual
        error("The number of dual variables ($(length(dual_vars))) does not match the number of relaxed constraints ($(lr.n_dual)).")
    end

    if lr.decomposition !== nothing && lr.decomposition.is_decomposed
        return solve_subproblem_decomposed!(lr, dual_vars, lr.decomposition;
                                            time_limit_sec=time_limit_sec, parallel=parallel, solver_type=solver_type)
    end

    model = lr.working_model

    obj_sense = lr.original.objective_sense

    lagrangian_penalty = AffExpr(0.0)
    for i in 1:lr.n_dual
        add_to_expression!(lagrangian_penalty, dual_vars[i], lr.relaxed_violation_exprs[i])
    end

    if obj_sense == :Min
        lagrangian_obj = lr.original_obj_expr + lagrangian_penalty
        @objective(model, Min, lagrangian_obj)
    else
        lagrangian_obj = lr.original_obj_expr - lagrangian_penalty
        @objective(model, Max, lagrangian_obj)
    end

    if time_limit_sec !== nothing
        set_time_limit_sec(model, Float64(time_limit_sec))
    end
    optimize!(model)

    status = termination_status(model)
    raw_data = Dict{String, Any}()
    raw_data["solver_status"] = string(status)

    dual_obj = NaN
    subgradient = zeros(Float64, lr.n_dual)

    unbounded_status = status == MOI.DUAL_INFEASIBLE || status == MOI.INFEASIBLE_OR_UNBOUNDED
    if has_values(model) && !(report_unbounded && unbounded_status)
        is_proven_optimal = status == MOI.OPTIMAL
        dual_obj = is_proven_optimal ? objective_value(model) : objective_bound(model)
        raw_data["dual_obj_is_bound"] = !is_proven_optimal
        raw_data["dual_obj_abs_gap"] = is_proven_optimal ? _proven_optimal_abs_gap(model) : 0.0

        var_values = Dict{String, Float64}()
        for v in JuMP.all_variables(model)
            vn = name(v)
            if !isempty(vn)
                var_values[vn] = value(v)
            end
        end
        raw_data["variables"] = var_values
        raw_data["objective_value"] = dual_obj

        for i in 1:lr.n_dual
            subgradient[i] = value(lr.relaxed_violation_exprs[i])
        end
    else
        is_unbounded = status == MOI.DUAL_INFEASIBLE || status == MOI.INFEASIBLE_OR_UNBOUNDED
        failure_kind = is_unbounded ? "unbounded" : (status == MOI.TIME_LIMIT ? "timeout" : "other")
        @warn "No solution found for the subproblem. Status: $status (kind=$failure_kind)"
        dual_obj = obj_sense == :Min ? -Inf : Inf
        raw_data["variables"] = Dict{String, Float64}()
        raw_data["objective_value"] = dual_obj
        raw_data["subproblem_failure_kind"] = failure_kind
    end

    raw_data["subgradient"] = subgradient
    raw_data["dual_variables"] = copy(dual_vars)

    if lr.original.objective_sense == :Min
        @objective(model, Min, lr.original_obj_expr)
    else
        @objective(model, Max, lr.original_obj_expr)
    end
    return (dual_obj, subgradient, raw_data)
end

function _proven_optimal_abs_gap(model)::Float64
    g = try
        abs(objective_value(model) - objective_bound(model))
    catch
        0.0
    end
    return isfinite(g) ? g : 0.0
end

function _eval_affexpr(expr::AffExpr, val_map::Dict)::Float64
    total = expr.constant
    for (var, coef) in expr.terms
        total += coef * get(val_map, name(var), 0.0)
    end
    return total
end

function _set_violation(lhs::Float64, set)::Float64
    if set isa MOI.LessThan
        return max(0.0, lhs - set.upper)
    elseif set isa MOI.GreaterThan
        return max(0.0, set.lower - lhs)
    elseif set isa MOI.EqualTo
        return abs(lhs - set.value)
    else
        return 0.0
    end
end

function _check_original_feasibility(mi::ModelInfo, var_values::Dict;
                                     tol::Float64=1e-6)::Tuple{Bool, Float64}
    is_feasible = true
    total_violation = 0.0

    for (F, S) in list_of_constraint_types(mi.model)
        F <: GenericAffExpr || continue
        for cref in all_constraints(mi.model, F, S)
            con_obj = constraint_object(cref)
            lhs = _eval_affexpr(con_obj.func, var_values)
            viol = _set_violation(lhs, con_obj.set)
            if viol > tol
                is_feasible = false
                total_violation += viol
            end
        end
    end

    return is_feasible, total_violation
end

function recover_primal(lr::LagrangianModel, raw_data::Dict;
                        optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict
    t0 = time()
    result = _recover_primal_dispatch(lr, raw_data;
                                      optimizer=optimizer, primal_cfg=primal_cfg)
    result["recovery_wall_sec"] = time() - t0
    return result
end

const PRIMAL_RECOVERY_METHODS = ("feasibility_jump", "fj_xbar", "xbar_rins_rens", "agent_generated")

function _recover_primal_dispatch(lr::LagrangianModel, raw_data::Dict;
                                  optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict
    method = lowercase(string(get(primal_cfg, "method", "feasibility_jump")))
    if method == "feasibility_jump"
        return _recover_primal_fj(lr, raw_data; primal_cfg=primal_cfg)
    elseif method == "xbar_rins_rens"
        return _recover_primal_xbar(lr, raw_data; optimizer=optimizer,
                                    primal_cfg=Dict{String,Any}(primal_cfg))
    elseif method == "fj_xbar"
        return _recover_primal_fj_xbar(lr, raw_data; optimizer=optimizer,
                                       primal_cfg=primal_cfg)
    elseif method == "agent_generated"
        if !isdefined(@__MODULE__, :_recover_primal_agent_generated)
            error("primal_recovery.method=agent_generated requires the generated recovery adapter. " *
                  "Include primal_heuristic/julia/candidate_validation.jl and " *
                  "generated_recovery.jl.")
        end
        return Base.invokelatest(_recover_primal_agent_generated, lr, raw_data;
                                 optimizer=optimizer, primal_cfg=primal_cfg)
    end
    error("Unknown primal_recovery.method \"$method\": expected one of " *
          join(PRIMAL_RECOVERY_METHODS, ", "))
end


function aggregate_primal_signals(x_t::AbstractDict, xbar::AbstractDict,
                                  discrete_names; tol::Float64=1e-6,
                                  max_names::Int=400)::Dict{String,Any}
    n_disc = 0; n_int = 0; n_agree = 0
    open_closed = String[]; closed_open = String[]; fractional = String[]
    for name in discrete_names
        (haskey(x_t, name) && haskey(xbar, name)) || continue
        a = Float64(x_t[name]); b = Float64(xbar[name])
        n_disc += 1
        if abs(b - round(b)) <= tol
            n_int += 1
            abs(round(b) - round(a)) <= tol && (n_agree += 1)
        else
            push!(fractional, name)
        end
        if a > 0.5 && b < 0.05
            push!(open_closed, name)
        elseif a < 0.5 && b > 0.95
            push!(closed_open, name)
        end
    end
    sort!(open_closed); sort!(closed_open); sort!(fractional)
    cap(v) = length(v) > max_names ? v[1:max_names] : v
    return Dict{String,Any}(
        "n_discrete" => n_disc,
        "integral_share" => n_disc == 0 ? 0.0 : n_int / n_disc,
        "agreement_share_on_integral" => n_int == 0 ? 0.0 : n_agree / n_int,
        "n_open_consensus_closed" => length(open_closed),
        "n_closed_consensus_open" => length(closed_open),
        "n_fractional" => length(fractional),
        "open_consensus_closed" => cap(open_closed),
        "closed_consensus_open" => cap(closed_open),
        "fractional" => cap(fractional),
    )
end

function _recover_primal_fj(lr::LagrangianModel, raw_data::Dict;
                            primal_cfg=Dict{String,Any}())::Dict
    if !isdefined(@__MODULE__, :FeasibilityJump)
        error("primal_recovery.method=feasibility_jump requires the FeasibilityJump module. " *
              "Include lr_engine/feasibility_jump/FeasibilityJump.jl as run_lr.jl does.")
    end

    result = Dict{String, Any}()
    result["method"] = "feasibility_jump"
    result["solver_status"] = get(raw_data, "solver_status", "UNKNOWN")

    var_values = get(raw_data, "variables", Dict{String, Float64}())
    names = lr.original.variable_names
    sense = lr.original.objective_sense

    p = FeasibilityJump.cached_problem(lr.original.model)
    run = _fj_run_state(lr)
    if !run.aligned
        _fj_check_alignment(names, p)
        run.aligned = true
    end
    run.n_calls += 1
    call_idx = run.n_calls

    timeout = Float64(get(primal_cfg, "fj_timeout", 1.0))
    x0 = isempty(var_values) ? nothing :
         Float64[isempty(nm) ? 0.0 : Float64(get(var_values, nm, 0.0)) for nm in names]

    if Bool(get(primal_cfg, "fj_skip_unchanged_seed", true))
        x0_key = x0 === nothing ? nothing :
            Float64[p.integer[j] ? round(clamp(x0[j], p.lb[j], p.ub[j])) :
                    round(x0[j]; digits=6) for j in eachindex(x0)]
        key = hash(x0_key)
        if key == run.last_key
            return _fj_skipped_result!(result, "unchanged_seed", var_values, sense)
        end
        run.last_key = key
    end

    fj_max_total = get(primal_cfg, "fj_max_total_effort", nothing)
    fj_max_stall = get(primal_cfg, "fj_max_stall_effort", nothing)
    seed = Int(get(primal_cfg, "fj_seed", 0)) + (call_idx - 1)
    res = FeasibilityJump.feasibility_jump(p;
        x0 = x0,
        timeout = timeout,
        seed = seed,
        decay = Float64(get(primal_cfg, "fj_decay", 1.0)),
        max_total_effort = fj_max_total === nothing ? nothing : Float64(fj_max_total),
        max_stall_effort = fj_max_stall === nothing ? nothing : Float64(fj_max_stall),
        stop_after_first = Bool(get(primal_cfg, "fj_stop_after_first", false)),
        feas_tol = Float64(get(primal_cfg, "fj_feas_tol", 1.0e-6)))

    result["is_feasible"] = res.found
    result["feasibility_gap"] = res.found ? 0.0 : Inf
    result["objective_value"] = res.objective
    result["is_optimal"] = false
    result["variables"] = res.found ?
        Dict{String, Float64}(names[i] => res.solution[i]
                              for i in eachindex(names) if !isempty(names[i])) :
        var_values
    result["wall_time_sec"] = res.wall_time_sec
    result["fj_stats"] = Dict{String, Any}(
        "n_solutions" => res.n_solutions,
        "n_rejected" => res.n_rejected,
        "n_not_improving" => res.n_not_improving,
        "total_effort" => res.total_effort,
        "n_bumps" => res.n_bumps,
        "n_weight_rescales" => res.n_weight_rescales,
        "setup_time_sec" => res.setup_time_sec,
        "wall_time_sec" => res.wall_time_sec,
        "terminated_by" => String(res.terminated_by),
        "seed" => seed,
    )
    return result
end

function _recover_primal_fj_xbar(lr::LagrangianModel, raw_data::Dict;
                                 optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict
    xbar_cfg = Dict{String,Any}(primal_cfg)
    xbar_cfg["xbar_allow_release_all"] = false
    xbar_cfg["xbar_mode"] = "auto"

    inc = get(raw_data, "incumbent", nothing)
    inc_vars = inc isa AbstractDict ? get(inc, "variables", nothing) : nothing
    has_incumbent = inc_vars isa AbstractDict && !isempty(inc_vars)

    local result::Dict
    stage = ""
    if has_incumbent
        result = _recover_primal_xbar(lr, raw_data; optimizer=optimizer, primal_cfg=xbar_cfg)
        stage = "xbar_rins"
    else
        t_fj = time()
        fj_cfg = primal_cfg
        budget = get(raw_data, "time_budget_sec", nothing)
        if budget isa Real
            margin = Float64(get(primal_cfg, "xbar_budget_margin_sec", 0.5))
            fj_cfg = Dict{String,Any}(primal_cfg)
            fj_cfg["fj_timeout"] = max(0.0, min(Float64(get(primal_cfg, "fj_timeout", 1.0)),
                                                Float64(budget) - margin))
        end
        if fj_cfg isa Dict && get(fj_cfg, "fj_timeout", 1.0) <= 0.0
            result = Dict{String,Any}(
                "method" => "feasibility_jump", "is_feasible" => false,
                "is_optimal" => false, "skipped" => "no_time_budget",
                "objective_value" => lr.original.objective_sense == :Min ? Inf : -Inf,
                "variables" => get(raw_data, "variables", Dict{String,Float64}()))
            result["inner_method"] = "feasibility_jump"
            result["method"] = "fj_xbar"
            result["fj_xbar_stage"] = "skipped"
            result["fj_xbar_skipped_stage"] = "fj"
            return result
        end
        result = _recover_primal_fj(lr, raw_data; primal_cfg=fj_cfg)
        stage = "fj"
        ap = get(raw_data, "aggregate_primal", nothing)
        xbar = ap isa AbstractDict ? get(ap, "variables", nothing) : nothing
        if !get(result, "is_feasible", false) && xbar isa AbstractDict && !isempty(xbar)
            fj_result = result
            fallback_raw = raw_data
            budget = get(raw_data, "time_budget_sec", nothing)
            if budget isa Real
                fallback_raw = copy(raw_data)
                fallback_raw["time_budget_sec"] = Float64(budget) - (time() - t_fj)
            end
            result = _recover_primal_xbar(lr, fallback_raw; optimizer=optimizer,
                                          primal_cfg=xbar_cfg)
            stage = "xbar_rens_fallback"
            haskey(fj_result, "fj_stats") && (result["fj_stats"] = fj_result["fj_stats"])
            haskey(fj_result, "skipped") && (result["fj_skipped"] = fj_result["skipped"])
        end
    end
    result["inner_method"] = get(result, "method", "")
    result["method"] = "fj_xbar"
    result["fj_xbar_stage"] = haskey(result, "skipped") ? "skipped" : stage
    haskey(result, "skipped") && (result["fj_xbar_skipped_stage"] = stage)
    return result
end

mutable struct _FJRunState
    lr_ref::WeakRef
    n_calls::Int
    last_key::UInt64
    aligned::Bool
end

const _FJ_RUN = Ref{Union{Nothing, _FJRunState}}(nothing)

function _fj_run_state(lr::LagrangianModel)::_FJRunState
    st = _FJ_RUN[]
    if st === nothing || st.lr_ref.value !== lr
        st = _FJRunState(WeakRef(lr), 0, UInt64(0), false)
        _FJ_RUN[] = st
    end
    return st
end

function _fj_check_alignment(names::Vector{String}, p)
    ok = length(names) == length(p.var_names) &&
         all(i -> FeasibilityJump.var_key(names[i], i) == p.var_names[i], eachindex(names))
    ok || error("FJ: the order/names of lr.original.variable_names and FJProblem.var_names " *
                "do not match (n=$(length(names)) vs $(length(p.var_names))) — " *
                "x0 and the returned solution would be mapped to the wrong variables")
    return nothing
end

function _fj_skipped_result!(result::Dict{String, Any}, reason::String, var_values,
                             sense::Symbol)::Dict{String, Any}
    result["skipped"] = reason
    result["is_feasible"] = false
    result["feasibility_gap"] = Inf
    result["objective_value"] = sense == :Max ? -Inf : Inf
    result["is_optimal"] = false
    result["variables"] = var_values
    result["wall_time_sec"] = 0.0
    result["fj_stats"] = Dict{String, Any}("skipped" => reason)
    return result
end

function _compute_objective_from_vars(mi::ModelInfo, var_values::Dict)::Float64
    obj_func = objective_function(mi.model)

    if obj_func isa AffExpr
        total = obj_func.constant
        for (var, coef) in obj_func.terms
            vn = name(var)
            if haskey(var_values, vn)
                total += coef * var_values[vn]
            end
        end
        return total
    else
        @warn "The objective is not of type AffExpr. Returning the default."
        return Inf
    end
end
