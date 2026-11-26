using LinearAlgebra
using Printf

const _BUNDLE_MOI = MathOptInterface


struct MasterQPFailure <: Exception
    message::String
end
Base.showerror(io::IO, e::MasterQPFailure) = print(io, "MasterQPFailure: ", e.message)


mutable struct BundleCut
    id::Int
    point::Vector{Float64}
    value::Float64
    grad::Vector{Float64}
    dual_obj::Float64
    violation::Vector{Float64}
    raw_data::Dict{String, Any}
    original_objective::Union{Nothing, Float64}
    component_values::Vector{Float64}
    component_grads::Vector{Vector{Float64}}
    component_original_objectives::Vector{Float64}
    component_violations::Vector{Vector{Float64}}
    component_variables::Vector{Dict{String, Float64}}
    inactive_age::Int
    last_activity::Float64
    is_aggregate::Bool
end

mutable struct AggregateBundleMaster
    model::Model
    d::Vector{VariableRef}
    eta::VariableRef
    cut_refs::Dict{Int, ConstraintRef}
    center::Vector{Float64}
    center_value::Float64
    proximity_weight::Float64
end

mutable struct DisaggregateBundleMaster
    model::Model
    d::Vector{VariableRef}
    eta::Vector{VariableRef}
    cut_refs::Dict{Tuple{Int, Int}, ConstraintRef}
    n_comp::Int
    center::Vector{Float64}
    proximity_weight::Float64
end


function _bundle_auto_dual_box(lr_model::LagrangianModel)
    n = lr_model.n_dual
    lo = fill(-Inf, n); hi = fill(Inf, n)
    stats = Dict{String, Any}("enabled" => true, "n_rows_boxed" => 0, "n_vars_single_row" => 0,
                              "n_vars_multi_row_skipped" => 0, "n_vars_candidates" => 0, "n_inconsistent_rows" => 0)
    n == 0 && return lo, hi, stats
    is_min = lr_model.original.objective_sense == :Min

    in_remaining = Set{VariableRef}()
    for (F, S) in list_of_constraint_types(lr_model.working_model)
        F == VariableRef && continue
        for cref in all_constraints(lr_model.working_model, F, S)
            func = try
                constraint_object(cref).func
            catch
                nothing
            end
            if func isa AffExpr
                for v in keys(func.terms); push!(in_remaining, v); end
            elseif func isa QuadExpr
                for v in keys(func.aff.terms); push!(in_remaining, v); end
                for (pair, _) in func.terms; push!(in_remaining, pair.a); push!(in_remaining, pair.b); end
            elseif func isa AbstractVector
                for f in func
                    f isa AffExpr || continue
                    for v in keys(f.terms); push!(in_remaining, v); end
                end
            end
        end
    end

    occurrences = Dict{VariableRef, Vector{Tuple{Int, Float64}}}()
    for i in 1:n
        for (v, a) in lr_model.relaxed_violation_exprs[i].terms
            a == 0.0 && continue
            push!(get!(occurrences, v, Tuple{Int, Float64}[]), (i, a))
        end
    end
    obj_coef = lr_model.original_obj_expr.terms

    boxed_rows = Set{Int}()
    for (v, occ) in occurrences
        v in in_remaining && continue
        is_binary(v) && continue
        is_fixed(v) && continue
        has_lb = has_lower_bound(v); has_ub = has_upper_bound(v)
        (has_lb && has_ub) && continue
        stats["n_vars_candidates"] += 1
        if length(occ) > 1
            stats["n_vars_multi_row_skipped"] += 1
            continue
        end
        stats["n_vars_single_row"] += 1
        i, a = occ[1]
        c = get(obj_coef, v, 0.0)
        s_ = is_min ? 1.0 : -1.0
        need_ge = false; need_le = false
        if !has_ub
            is_min ? (need_ge = true) : (need_le = true)
        end
        if !has_lb
            is_min ? (need_le = true) : (need_ge = true)
        end
        root = -c / (s_ * a)
        slope_pos = (s_ * a) > 0
        if need_ge
            slope_pos ? (lo[i] = max(lo[i], root)) : (hi[i] = min(hi[i], root))
        end
        if need_le
            slope_pos ? (hi[i] = min(hi[i], root)) : (lo[i] = max(lo[i], root))
        end
        push!(boxed_rows, i)
    end
    for i in boxed_rows
        if lo[i] > hi[i] + 1e-9
            stats["n_inconsistent_rows"] += 1
            lo[i] = -Inf; hi[i] = Inf
        end
    end
    stats["n_rows_boxed"] = count(i -> isfinite(lo[i]) || isfinite(hi[i]), boxed_rows)
    return lo, hi, stats
end

function _bundle_dual_bounds(bundle_cfg::AbstractDict, relaxed_data::Vector{ConstraintData}, n::Int)
    lo = fill(-Inf, n); hi = fill(Inf, n)
    for i in 1:min(n, length(relaxed_data))
        if relaxed_data[i].sense == :leq
            lo[i] = 0.0
        elseif relaxed_data[i].sense == :geq
            hi[i] = 0.0
        end
    end
    ub = _bundle_upper_bounds(bundle_cfg, n)
    if ub !== nothing
        for i in 1:n
            b = abs(Float64(ub isa AbstractVector ? ub[i] : ub))
            lo[i] = max(lo[i], -b); hi[i] = min(hi[i], b)
        end
    end
    box = get(bundle_cfg, "_auto_dual_box", nothing)
    if box !== nothing
        blo, bhi = box
        if length(blo) == n
            for i in 1:n
                new_lo = max(lo[i], blo[i]); new_hi = min(hi[i], bhi[i])
                new_lo > new_hi && continue
                lo[i] = new_lo; hi[i] = new_hi
            end
        end
    end
    return lo, hi
end

function _bundle_project_duals(dual_vars::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64})::Vector{Float64}
    projected = copy(dual_vars)
    for i in eachindex(projected)
        projected[i] = clamp(projected[i], lo[i], hi[i])
    end
    return projected
end


function _bundle_cfg(config::AbstractDict)::AbstractDict
    return get(config, "bundle", Dict())
end

function _bundle_model_type(config::AbstractDict)::String
    raw = lowercase(string(get(_bundle_cfg(config), "model", "disaggregate")))
    if raw in ("aggregate", "disaggregate")
        return raw
    end
    @warn "Unknown bundle.model=$raw. Using disaggregate."
    return "disaggregate"
end

function _bundle_master_optimizer(config::AbstractDict)
    bundle_cfg = _bundle_cfg(config)
    solver_type = lowercase(string(get(bundle_cfg, "master_solver_type",
                                  get(get(config, "subproblem_solver", Dict()), "solver_type", "gurobi"))))
    time_limit = get(bundle_cfg, "master_time_limit_sec", 5.0)

    if solver_type == "gurobi"
        attrs = Pair{String, Any}[
            "OutputFlag" => 0,
            "Threads" => 1,
        ]
        if time_limit !== nothing
            push!(attrs, "TimeLimit" => Float64(time_limit))
        end
        try
            return optimizer_with_attributes(Gurobi.Optimizer, attrs...)
        catch err
            @warn "Gurobi master optimizer unavailable ($err). Falling back to HiGHS."
        end
    end

    highs_attrs = Pair{String, Any}[
        "output_flag" => false,
        "random_seed" => 0,
        "threads" => 1,
    ]
    if time_limit !== nothing
        push!(highs_attrs, "time_limit" => Float64(time_limit))
    end
    return optimizer_with_attributes(HiGHS.Optimizer, highs_attrs...)
end

function _bundle_upper_bounds(bundle_cfg::AbstractDict, n::Int)
    raw = get(bundle_cfg, "dual_upper_bounds", nothing)
    raw === nothing && return nothing
    if raw isa AbstractVector
        if length(raw) != n
            @warn "bundle dual_upper_bounds length $(length(raw)) != n_dual=$n. Ignoring upper bounds."
            return nothing
        end
        return Float64.(raw)
    end
    return Float64(raw)
end

function _bundle_cut_activity_tolerance(bundle_cfg::AbstractDict)::Float64
    raw = get(bundle_cfg, "cut_activity_tolerance", 1e-8)
    tol = Float64(raw)
    if !(isfinite(tol) && tol >= 0.0)
        @warn "Invalid bundle cut_activity_tolerance=$raw. Using 1e-8."
        return 1e-8
    end
    return tol
end

function _bundle_optimality_threshold(eps_stop::Float64, center_value::Float64)::Float64
    return eps_stop * (1.0 + abs(center_value))
end

function _bundle_eta_lower_bound(bundle_cfg::AbstractDict, values::Vector{Float64},
                                 affines_at_center::Vector{Float64})::Float64
    raw = get(bundle_cfg, "eta_lower_bound", nothing)
    if raw !== nothing
        return Float64(raw)
    end

    scale = 1.0
    for v in Iterators.flatten((values, affines_at_center))
        if isfinite(v)
            scale = max(scale, abs(v))
        end
    end
    factor = Float64(get(bundle_cfg, "eta_lower_bound_scale", 100.0))
    if !(isfinite(factor) && factor > 0.0)
        @warn "Invalid bundle eta_lower_bound_scale=$factor. Using 100."
        factor = 100.0
    end
    return -factor * scale
end

function _bundle_cut_value_range(cuts::Vector{BundleCut})
    values = [cut.value for cut in cuts if isfinite(cut.value)]
    isempty(values) && return (NaN, NaN)
    return (minimum(values), maximum(values))
end

function _bundle_master_fallback_enabled(bundle_cfg::AbstractDict)::Bool
    raw = get(bundle_cfg, "master_fallback", true)
    return raw == true
end

function _bundle_cut_aggregation_enabled(bundle_cfg::AbstractDict)::Bool
    raw = get(bundle_cfg, "cut_aggregation", true)
    return raw == true
end

function _bundle_master_fallback_max_iterations(bundle_cfg::AbstractDict)::Int
    return max(20, Int(get(bundle_cfg, "master_fallback_max_iterations", 500)))
end

function _bundle_master_fallback_tolerance(bundle_cfg::AbstractDict)::Float64
    raw = get(bundle_cfg, "master_fallback_tolerance", 1e-7)
    tol = Float64(raw)
    if !(isfinite(tol) && tol > 0.0)
        @warn "Invalid bundle master_fallback_tolerance=$raw. Using 1e-7."
        return 1e-7
    end
    return tol
end


function _bundle_initial_proximity_weight(bundle_cfg::AbstractDict)::Union{Float64, Nothing}
    raw = get(bundle_cfg, "initial_proximity_weight", nothing)
    (raw === nothing || (raw isa AbstractString && lowercase(raw) == "auto")) && return nothing

    u = try
        Float64(raw)
    catch
        @warn "Invalid bundle.initial_proximity_weight=$raw. Using auto."
        return nothing
    end
    if !(isfinite(u) && u > 0.0)
        @warn "Invalid bundle.initial_proximity_weight=$raw (expected > 0). Using auto."
        return nothing
    end
    return u
end

function _bundle_auto_initial_weight(lr_model::LagrangianModel, subgradient::Vector{Float64},
                                     bundle_cfg::AbstractDict)
    floor_u = Float64(get(bundle_cfg, "auto_proximity_floor", 1.0))
    obj_coef = lr_model.original_obj_expr.terms
    ratios = Float64[]
    for expr in lr_model.relaxed_violation_exprs
        for (v, a) in expr.terms
            a == 0.0 && continue
            c = get(obj_coef, v, 0.0)
            c == 0.0 && continue
            push!(ratios, abs(c) / abs(a))
        end
    end
    price_scale = if isempty(ratios)
        nothing
    else
        sorted = sort(ratios); n = length(sorted)
        isodd(n) ? sorted[(n + 1) ÷ 2] : 0.5 * (sorted[n ÷ 2] + sorted[n ÷ 2 + 1])
    end
    g_inf = isempty(subgradient) ? 0.0 : maximum(abs, subgradient)
    u_raw = price_scale !== nothing && price_scale > 0 ? g_inf / price_scale : floor_u
    u = max(floor_u, isfinite(u_raw) ? u_raw : floor_u)
    stats = Dict{String, Any}("mode" => "auto", "price_scale" => price_scale, "subgradient_inf_norm" => g_inf,
                              "n_priced_terms" => length(ratios), "floor" => floor_u, "initial_weight" => u)
    return u, stats
end

function _bundle_minimum_proximity_weight(bundle_cfg::AbstractDict, initial_weight::Float64)::Float64
    raw = get(bundle_cfg, "minimum_proximity_weight", max(1e-10, 1e-10 * initial_weight))
    u_min = Float64(raw)
    if !(isfinite(u_min) && u_min > 0.0)
        @warn "Invalid bundle minimum proximity weight $raw. Using 1e-10 * initial weight."
        return max(1e-10, 1e-10 * initial_weight)
    end
    return min(u_min, initial_weight)
end

function _bundle_proximity_update_enabled(bundle_cfg::AbstractDict)::Bool
    raw = get(bundle_cfg, "proximity_update", true)
    return raw == true
end

function _bundle_weight_decrease_threshold(bundle_cfg::AbstractDict, serious_step_m::Float64)::Float64
    raw = get(bundle_cfg, "weight_decrease_threshold", 0.75)
    mR = Float64(raw)
    if !(isfinite(mR) && mR > serious_step_m && mR < 1.0)
        adjusted = min(0.999999, max(serious_step_m + 1e-6, 0.75))
        @warn "Invalid bundle weight_decrease_threshold=$raw. Using $adjusted."
        return adjusted
    end
    return mR
end

function _bundle_proximity_inertia_threshold(bundle_cfg::AbstractDict)::Int
    raw = get(bundle_cfg, "proximity_inertia_threshold", 3)
    threshold = try
        Int(raw)
    catch
        -1
    end
    if threshold < 1
        @warn "Invalid bundle proximity_inertia_threshold=$raw. Using 3."
        return 3
    end
    return threshold
end

function _bundle_proximity_clamp_factor(bundle_cfg::AbstractDict)::Float64
    raw = get(bundle_cfg, "proximity_clamp_factor", 10.0)
    factor = Float64(raw)
    if !(isfinite(factor) && factor > 1.0)
        @warn "Invalid bundle proximity_clamp_factor=$raw. Using 10.0."
        return 10.0
    end
    return factor
end

function _bundle_proximity_halving_factor(bundle_cfg::AbstractDict)::Float64
    raw = get(bundle_cfg, "proximity_halving_factor", 2.0)
    factor = Float64(raw)
    if !(isfinite(factor) && factor > 1.0)
        @warn "Invalid bundle proximity_halving_factor=$raw. Using 2.0."
        return 2.0
    end
    return factor
end


function _bundle_objective_value(dual_obj::Float64, is_min_problem::Bool)::Float64
    return is_min_problem ? -dual_obj : dual_obj
end

function _bundle_subgradient(subgradient::Vector{Float64})::Vector{Float64}
    return -subgradient
end

function _bundle_project_start(dual_vars::Vector{Float64}, lr_model::LagrangianModel,
                               bundle_cfg::AbstractDict)::Vector{Float64}
    lo, hi = _bundle_dual_bounds(bundle_cfg, lr_model.relaxed_data, length(dual_vars))
    return _bundle_project_duals(dual_vars, lo, hi)
end


function _bundle_interpolation_weight(current_weight::Float64, actual_change::Float64,
                                      predicted_descent::Float64)::Float64
    if !(isfinite(current_weight) && current_weight > 0.0 &&
         isfinite(actual_change) && isfinite(predicted_descent) &&
         predicted_descent < -eps(Float64))
        return current_weight
    end
    return 2.0 * current_weight * (1.0 - actual_change / predicted_descent)
end

function _bundle_linearization_error(center::Vector{Float64}, center_value::Float64,
                                     trial_point::Vector{Float64}, trial_value::Float64,
                                     trial_grad::Vector{Float64})::Float64
    lin_value = trial_value + dot(trial_grad, center - trial_point)
    return max(0.0, center_value - lin_value)
end

function _aggregate_model_stats(cuts::Vector{BundleCut}, weights::Vector{Float64},
                                center::Vector{Float64}, center_value::Float64)
    n = length(center)
    aggregate_grad = zeros(Float64, n)
    aggregate_value = 0.0
    for (cut, w) in zip(cuts, weights)
        w <= 1e-12 && continue
        aggregate_grad .+= w .* cut.grad
        aggregate_value += w * (cut.value + dot(cut.grad, center - cut.point))
    end
    return norm(aggregate_grad), max(0.0, center_value - aggregate_value)
end

function _disaggregate_model_stats(cuts::Vector{BundleCut}, weights_by_comp,
                                   center::Vector{Float64}, center_value::Float64)
    n = length(center)
    aggregate_grad = zeros(Float64, n)
    aggregate_value = 0.0
    for c in eachindex(weights_by_comp)
        weights = weights_by_comp[c]
        for (cut, w) in zip(cuts, weights)
            w <= 1e-12 && continue
            grad = cut.component_grads[c]
            aggregate_grad .+= w .* grad
            aggregate_value += w * (cut.component_values[c] + dot(grad, center - cut.point))
        end
    end
    return norm(aggregate_grad), max(0.0, center_value - aggregate_value)
end

function _bundle_model_stats(cuts::Vector{BundleCut}, weights, model_type::String,
                             center::Vector{Float64}, center_value::Float64)
    if model_type == "disaggregate"
        return _disaggregate_model_stats(cuts, weights, center, center_value)
    end
    return _aggregate_model_stats(cuts, Vector{Float64}(weights), center, center_value)
end

function _update_proximity_weight(current_weight::Float64, variation_estimate::Float64,
                                  proximity_counter::Int; serious::Bool,
                                  actual_change::Float64, predicted_descent::Float64,
                                  aggregate_grad_norm::Float64, aggregate_error::Float64,
                                  linearization_error::Float64, serious_step_m::Float64,
                                  weight_decrease_m::Float64,
                                  minimum_weight::Float64, update_enabled::Bool,
                                  inertia_threshold::Int=3,
                                  clamp_factor::Float64=10.0,
                                  halving_factor::Float64=2.0)
    if !update_enabled
        return current_weight, variation_estimate, proximity_counter, false
    end

    interpolation_weight = _bundle_interpolation_weight(
        current_weight,
        actual_change,
        predicted_descent,
    )
    interpolation_weight = max(interpolation_weight, minimum_weight)

    if serious
        u = current_weight
        strong_descent = actual_change <= weight_decrease_m * predicted_descent
        if strong_descent && proximity_counter > 0
            u = interpolation_weight
        elseif proximity_counter > inertia_threshold
            u = current_weight / halving_factor
        end

        pre_clamp = min(u, current_weight)
        clamp_floor = current_weight / clamp_factor
        clamped = clamp_floor > pre_clamp
        new_weight = max(pre_clamp, clamp_floor, minimum_weight)
        new_variation = max(variation_estimate, -2.0 * predicted_descent)
        new_counter = max(proximity_counter + 1, 1)
        if new_weight != current_weight
            new_counter = 1
        end
        return new_weight, new_variation, new_counter, clamped
    end

    new_variation = min(variation_estimate, aggregate_grad_norm + aggregate_error)
    u = current_weight
    should_increase = linearization_error > max(new_variation, -10.0 * predicted_descent)
    if should_increase && proximity_counter < -inertia_threshold
        u = interpolation_weight
    end

    pre_clamp = max(u, current_weight)
    clamp_ceiling = clamp_factor * current_weight
    clamped = pre_clamp > clamp_ceiling
    new_weight = min(pre_clamp, clamp_ceiling)
    new_weight = max(new_weight, minimum_weight)
    new_counter = min(proximity_counter - 1, -1)
    if new_weight != current_weight
        new_counter = -1
    end
    return new_weight, new_variation, new_counter, clamped
end


function _variables_from_raw(raw_data::Dict{String, Any})::Dict{String, Float64}
    vars = get(raw_data, "variables", Dict{String, Float64}())
    result = Dict{String, Float64}()
    for (k, v) in vars
        if v isa Real
            result[string(k)] = Float64(v)
        end
    end
    return result
end

function _safe_original_objective(lr_model::LagrangianModel, vars::Dict{String, Float64})
    try
        return _compute_objective_from_vars(lr_model.original, vars)
    catch
        return nothing
    end
end

function _component_count(lr_model::LagrangianModel, model_type::String)::Int
    if model_type == "disaggregate" &&
       lr_model.decomposition !== nothing &&
       lr_model.decomposition.is_decomposed
        return lr_model.decomposition.n_blocks
    end
    return 1
end

function _name_to_block_id(lr_model::LagrangianModel)::Dict{String, Int}
    mapping = Dict{String, Int}()
    if lr_model.decomposition === nothing
        return mapping
    end
    for block in lr_model.decomposition.blocks
        for vn in block.var_names
            if !isempty(vn)
                mapping[vn] = block.block_id
            end
        end
    end
    return mapping
end

function _compute_component_data(lr_model::LagrangianModel, dual_vars::Vector{Float64},
                                 raw_data::Dict{String, Any}, is_min_problem::Bool,
                                 model_type::String)
    vars = _variables_from_raw(raw_data)
    n_dual = lr_model.n_dual
    n_comp = _component_count(lr_model, model_type)
    dual_component_values = zeros(Float64, n_comp)
    component_original_objectives = zeros(Float64, n_comp)
    component_violations = [zeros(Float64, n_dual) for _ in 1:n_comp]
    component_variables = [Dict{String, Float64}() for _ in 1:n_comp]

    if n_comp == 1
        dual_obj = Float64(get(raw_data, "objective_value", NaN))
        dual_component_values[1] = dual_obj
        original_obj = _safe_original_objective(lr_model, vars)
        component_original_objectives[1] = original_obj === nothing ? NaN : original_obj
        component_violations[1] = Float64.(get(raw_data, "subgradient", zeros(Float64, n_dual)))
        component_variables[1] = vars
    else
        decomp = lr_model.decomposition
        name_to_block = _name_to_block_id(lr_model)

        obj_sense = lr_model.original.objective_sense
        constant = lr_model.original_obj_expr.constant
        for i in 1:n_dual
            if obj_sense == :Min
                constant += dual_vars[i] * lr_model.relaxed_violation_exprs[i].constant
            else
                constant -= dual_vars[i] * lr_model.relaxed_violation_exprs[i].constant
            end
            component_violations[1][i] += lr_model.relaxed_violation_exprs[i].constant
        end
        dual_component_values[1] += constant
        component_original_objectives[1] += lr_model.original_obj_expr.constant

        for block in decomp.blocks
            bid = block.block_id
            for vn in block.var_names
                if haskey(vars, vn)
                    component_variables[bid][vn] = vars[vn]
                end
            end
            for (li, coef) in block.obj_coefficients
                vn = block.var_names[li]
                if haskey(vars, vn)
                    component_original_objectives[bid] += coef * vars[vn]
                    dual_component_values[bid] += coef * vars[vn]
                    component_variables[bid][vn] = vars[vn]
                end
            end
            for (dual_idx, li, coef) in block.dual_contributions
                vn = block.var_names[li]
                if haskey(vars, vn)
                    penalty_coef = dual_vars[dual_idx] * coef
                    if obj_sense == :Min
                        dual_component_values[bid] += penalty_coef * vars[vn]
                    else
                        dual_component_values[bid] -= penalty_coef * vars[vn]
                    end
                    component_variables[bid][vn] = vars[vn]
                end
            end
        end

        for i in 1:n_dual
            for (var, coef) in lr_model.relaxed_violation_exprs[i].terms
                vn = name(var)
                if haskey(vars, vn)
                    bid = get(name_to_block, vn, 1)
                    component_violations[bid][i] += coef * vars[vn]
                end
            end
        end
    end

    component_values = is_min_problem ? -dual_component_values : dual_component_values
    component_grads = [-component_violations[i] for i in 1:n_comp]
    return component_values, component_grads, component_original_objectives, component_violations, component_variables
end

function _make_bundle_cut(id::Int, lr_model::LagrangianModel, dual_vars::Vector{Float64},
                          dual_obj::Float64, subgradient::Vector{Float64},
                          raw_data::Dict{String, Any}, is_min_problem::Bool,
                          model_type::String)::BundleCut
    vars = _variables_from_raw(raw_data)
    component_values, component_grads, component_original_objectives,
        component_violations, component_variables =
        _compute_component_data(lr_model, dual_vars, raw_data, is_min_problem, model_type)

    return BundleCut(
        id,
        copy(dual_vars),
        _bundle_objective_value(dual_obj, is_min_problem),
        _bundle_subgradient(Vector{Float64}(subgradient)),
        dual_obj,
        Vector{Float64}(subgradient),
        raw_data,
        _safe_original_objective(lr_model, vars),
        component_values,
        component_grads,
        component_original_objectives,
        component_violations,
        component_variables,
        0,
        0.0,
        false
    )
end

function _make_aggregate_cut(id::Int, cuts::Vector{BundleCut}, weights, model_type::String,
                             center::Vector{Float64}, n_dual::Int)::Union{Nothing, BundleCut}
    isempty(cuts) && return nothing
    n_comp = length(cuts[1].component_values)
    component_values = zeros(Float64, n_comp)
    component_grads = [zeros(Float64, n_dual) for _ in 1:n_comp]
    component_original_objectives = zeros(Float64, n_comp)
    component_violations = [zeros(Float64, n_dual) for _ in 1:n_comp]
    component_variables = [Dict{String, Float64}() for _ in 1:n_comp]
    aggregate_variables = Dict{String, Float64}()
    total_weight = 0.0

    if model_type == "disaggregate"
        length(weights) == n_comp || return nothing
        for c in 1:n_comp
            comp_weights = weights[c]
            for j in 1:min(length(cuts), length(comp_weights))
                w = Float64(comp_weights[j])
                w <= 1e-12 && continue
                cut = cuts[j]
                total_weight += w
                component_values[c] += w * _component_affine_at_center(cut, c, center)
                component_grads[c] .+= w .* cut.component_grads[c]
                obj = cut.component_original_objectives[c]
                if isfinite(obj)
                    component_original_objectives[c] += w * obj
                end
                component_violations[c] .+= w .* cut.component_violations[c]
                for (vn, v) in cut.component_variables[c]
                    component_variables[c][vn] = get(component_variables[c], vn, 0.0) + w * v
                end
            end
        end
        for c in 1:n_comp
            merge!(aggregate_variables, component_variables[c])
        end
    else
        agg_weights = Vector{Float64}(weights)
        for j in 1:min(length(cuts), length(agg_weights))
            w = agg_weights[j]
            w <= 1e-12 && continue
            cut = cuts[j]
            total_weight += w
            component_values[1] += w * _cut_affine_at_center(cut, center)
            component_grads[1] .+= w .* cut.grad
            if cut.original_objective !== nothing && isfinite(cut.original_objective)
                component_original_objectives[1] += w * cut.original_objective
            end
            component_violations[1] .+= w .* cut.violation
            vars = _variables_from_raw(cut.raw_data)
            for (vn, v) in vars
                aggregate_variables[vn] = get(aggregate_variables, vn, 0.0) + w * v
            end
        end
        component_variables[1] = aggregate_variables
    end

    total_weight > 1e-12 || return nothing

    value = sum(component_values)
    grad = zeros(Float64, n_dual)
    violation = zeros(Float64, n_dual)
    for c in 1:n_comp
        grad .+= component_grads[c]
        violation .+= component_violations[c]
    end
    (isfinite(value) && all(isfinite, grad)) || return nothing

    original_objective = sum(component_original_objectives)

    return BundleCut(
        id,
        copy(center),
        value,
        grad,
        NaN,
        violation,
        Dict{String, Any}("variables" => aggregate_variables, "aggregate" => true),
        isfinite(original_objective) ? original_objective : nothing,
        component_values,
        component_grads,
        component_original_objectives,
        component_violations,
        component_variables,
        0,
        1.0,
        true
    )
end


function _reset_variable_bounds!(x::VariableRef)
    if has_lower_bound(x)
        delete_lower_bound(x)
    end
    if has_upper_bound(x)
        delete_upper_bound(x)
    end
    return nothing
end

function _set_direction_bounds!(d::Vector{VariableRef}, center::Vector{Float64},
                                lo::Vector{Float64}, hi::Vector{Float64})
    for i in eachindex(d)
        _reset_variable_bounds!(d[i])
        isfinite(lo[i]) && set_lower_bound(d[i], lo[i] - center[i])
        isfinite(hi[i]) && set_upper_bound(d[i], hi[i] - center[i])
    end
    return nothing
end

function _cut_affine_at_center(cut::BundleCut, center::Vector{Float64})::Float64
    return cut.value + dot(cut.grad, center - cut.point)
end

function _component_affine_at_center(cut::BundleCut, component::Int,
                                     center::Vector{Float64})::Float64
    grad = cut.component_grads[component]
    return cut.component_values[component] + dot(grad, center - cut.point)
end

function _set_cut_rhs!(ref::ConstraintRef, rhs::Float64)
    set_normalized_rhs(ref, rhs)
    return ref
end

function _positive_duals(refs)
    vals = Float64[]
    for c in refs
        d = try
            dual(c)
        catch
            0.0
        end
        push!(vals, max(0.0, Float64(d)))
    end
    s = sum(vals)
    if s <= 1e-9 && !isempty(vals)
        fill!(vals, 1.0 / length(vals))
    elseif s > 0.0
        vals ./= s
    end
    return vals
end

function _cut_offsets(cuts::Vector{BundleCut})::Vector{Float64}
    return [cut.value - dot(cut.grad, cut.point) for cut in cuts]
end

function _aggregate_master_dual_eval(cuts::Vector{BundleCut}, offsets::Vector{Float64},
                                     weights::Vector{Float64}, center::Vector{Float64},
                                     lr_model::LagrangianModel, bundle_cfg::AbstractDict,
                                     proximity_weight::Float64)
    n = length(center)
    aggregate_grad = zeros(Float64, n)
    linear_value = 0.0
    for (j, w) in enumerate(weights)
        w <= 0.0 && continue
        aggregate_grad .+= w .* cuts[j].grad
        linear_value += w * offsets[j]
    end

    trial = center .- aggregate_grad ./ proximity_weight
    y = _bundle_project_start(trial, lr_model, bundle_cfg)
    prox = 0.5 * proximity_weight * sum((y[i] - center[i])^2 for i in eachindex(center))
    affines = [offsets[j] + dot(cuts[j].grad, y) for j in eachindex(cuts)]

    dual_value = linear_value + dot(aggregate_grad, y) + prox
    master_objective = maximum(affines) + prox
    return dual_value, master_objective, y, affines
end

function _simplex_vertex_line_search(cuts::Vector{BundleCut}, offsets::Vector{Float64},
                                     weights::Vector{Float64}, vertex_idx::Int,
                                     center::Vector{Float64}, lr_model::LagrangianModel,
                                     bundle_cfg::AbstractDict, proximity_weight::Float64)
    left = 0.0
    right = 1.0
    for _ in 1:32
        g1 = left + (right - left) / 3.0
        g2 = right - (right - left) / 3.0
        w1 = (1.0 - g1) .* weights
        w2 = (1.0 - g2) .* weights
        w1[vertex_idx] += g1
        w2[vertex_idx] += g2
        q1, _, _, _ = _aggregate_master_dual_eval(
            cuts, offsets, w1, center, lr_model, bundle_cfg, proximity_weight
        )
        q2, _, _, _ = _aggregate_master_dual_eval(
            cuts, offsets, w2, center, lr_model, bundle_cfg, proximity_weight
        )
        if q1 < q2
            left = g1
        else
            right = g2
        end
    end
    return 0.5 * (left + right)
end

function _solve_aggregate_master_fallback(cuts::Vector{BundleCut}, center::Vector{Float64},
                                          lr_model::LagrangianModel,
                                          bundle_cfg::AbstractDict,
                                          proximity_weight::Float64,
                                          failed_status)
    m = length(cuts)
    weights = fill(1.0 / m, m)
    offsets = _cut_offsets(cuts)
    max_iter = _bundle_master_fallback_max_iterations(bundle_cfg)
    tol = _bundle_master_fallback_tolerance(bundle_cfg)
    y_val = copy(center)
    model_value = Inf

    for _ in 1:max_iter
        dual_value, _, y, affines = _aggregate_master_dual_eval(
            cuts, offsets, weights, center, lr_model, bundle_cfg, proximity_weight
        )
        y_val = y
        model_value = maximum(affines)
        vertex_idx = argmax(affines)
        gap = affines[vertex_idx] - dot(weights, affines)
        if gap <= tol * (1.0 + abs(dual_value))
            break
        end
        gamma = _simplex_vertex_line_search(
            cuts, offsets, weights, vertex_idx, center, lr_model, bundle_cfg, proximity_weight
        )
        weights .*= (1.0 - gamma)
        weights[vertex_idx] += gamma
    end

    s = sum(weights)
    if s > 0.0
        weights ./= s
    end
    _, _, y_val, affines = _aggregate_master_dual_eval(
        cuts, offsets, weights, center, lr_model, bundle_cfg, proximity_weight
    )
    model_value = maximum(affines)
    @warn "Aggregate bundle master QP failed with status=$failed_status; used projected simplex fallback."
    return y_val, model_value, weights, "FALLBACK_PROJECTED_SIMPLEX($failed_status)"
end


function _aggregate_direction_cut!(master::AggregateBundleMaster, cut::BundleCut,
                                   center::Vector{Float64}, center_value::Float64)
    rhs = _cut_affine_at_center(cut, center) - center_value
    ref = @constraint(master.model,
        master.eta - sum(cut.grad[i] * master.d[i] for i in eachindex(master.d)) >= rhs
    )
    master.cut_refs[cut.id] = ref
    return ref
end

function _update_aggregate_master_objective!(master::AggregateBundleMaster,
                                             proximity_weight::Float64)
    @objective(master.model, Min,
        master.eta + 0.5 * proximity_weight * sum(master.d[i]^2 for i in eachindex(master.d))
    )
    master.proximity_weight = proximity_weight
    return nothing
end

function _sync_aggregate_master!(master::AggregateBundleMaster, cuts::Vector{BundleCut},
                                 center::Vector{Float64}, center_value::Float64,
                                 lr_model::LagrangianModel, bundle_cfg::AbstractDict,
                                 proximity_weight::Float64)
    lo, hi = _bundle_dual_bounds(bundle_cfg, lr_model.relaxed_data, length(center))
    _set_direction_bounds!(master.d, center, lo, hi)
    _update_aggregate_master_objective!(master, proximity_weight)

    cut_values = [cut.value for cut in cuts]
    cut_affines_at_center = [_cut_affine_at_center(cut, center) for cut in cuts]
    eta_lb = _bundle_eta_lower_bound(bundle_cfg, cut_values, cut_affines_at_center)
    set_lower_bound(master.eta, eta_lb - center_value)

    active_ids = Set(cut.id for cut in cuts)
    for (id, ref) in collect(master.cut_refs)
        if !(id in active_ids)
            if is_valid(master.model, ref)
                delete(master.model, ref)
            end
            delete!(master.cut_refs, id)
        end
    end

    for cut in cuts
        rhs = _cut_affine_at_center(cut, center) - center_value
        ref = get(master.cut_refs, cut.id, nothing)
        if ref === nothing || !is_valid(master.model, ref)
            _aggregate_direction_cut!(master, cut, center, center_value)
        else
            _set_cut_rhs!(ref, rhs)
        end
    end

    master.center = copy(center)
    master.center_value = center_value
    return master
end

function _create_aggregate_master(cuts::Vector{BundleCut}, center::Vector{Float64},
                                  center_value::Float64,
                                  lr_model::LagrangianModel, config::AbstractDict,
                                  proximity_weight::Float64)::AggregateBundleMaster
    n = length(center)
    model = Model(_bundle_master_optimizer(config))
    set_silent(model)
    @variable(model, d[1:n])
    @variable(model, eta)

    master = AggregateBundleMaster(
        model,
        VariableRef[d[i] for i in 1:n],
        eta,
        Dict{Int, ConstraintRef}(),
        copy(center),
        center_value,
        proximity_weight,
    )
    return _sync_aggregate_master!(master, cuts, center, center_value,
                                   lr_model, _bundle_cfg(config), proximity_weight)
end

function _solve_aggregate_master(cuts::Vector{BundleCut}, center::Vector{Float64},
                                 center_value::Float64,
                                 lr_model::LagrangianModel, config::AbstractDict,
                                 proximity_weight::Float64,
                                 master_state::Union{Nothing, AggregateBundleMaster}=nothing;
                                 time_log::Union{Nothing, Vector{Float64}}=nothing)
    bundle_cfg = _bundle_cfg(config)
    master = master_state === nothing ?
        _create_aggregate_master(cuts, center, center_value, lr_model, config, proximity_weight) :
        _sync_aggregate_master!(master_state, cuts, center, center_value,
                                lr_model, bundle_cfg, proximity_weight)

    solve_start = time()
    optimize!(master.model)
    time_log !== nothing && push!(time_log, time() - solve_start)

    status = termination_status(master.model)
    if status != _BUNDLE_MOI.OPTIMAL && status != _BUNDLE_MOI.LOCALLY_SOLVED
        if _bundle_master_fallback_enabled(bundle_cfg)
            y_val, model_value, weights, fallback_status = _solve_aggregate_master_fallback(
                cuts, center, lr_model, bundle_cfg, proximity_weight, status
            )
            return y_val, model_value, weights, fallback_status, master
        end
        value_min, value_max = _bundle_cut_value_range(cuts)
        throw(MasterQPFailure("Aggregate bundle master QP failed with status=$status " *
              "(cuts=$(length(cuts)), n_dual=$(length(center)), u=$proximity_weight, " *
              "eta_lb=$(lower_bound(master.eta)), center_norm=$(norm(center)), " *
              "cut_value_range=($value_min, $value_max))"))
    end

    d_val = Float64[value(master.d[i]) for i in eachindex(master.d)]
    y_val = _bundle_project_start(center .+ d_val, lr_model, bundle_cfg)
    model_value = center_value + Float64(value(master.eta))
    cut_refs = ConstraintRef[master.cut_refs[cut.id] for cut in cuts]
    weights = _positive_duals(cut_refs)
    return y_val, model_value, weights, string(status), master
end

function _disaggregate_direction_cut!(master::DisaggregateBundleMaster, cut::BundleCut,
                                      component::Int, center::Vector{Float64})
    rhs = _component_affine_at_center(cut, component, center)
    grad = cut.component_grads[component]
    ref = @constraint(master.model,
        master.eta[component] - sum(grad[i] * master.d[i] for i in eachindex(master.d)) >= rhs
    )
    master.cut_refs[(cut.id, component)] = ref
    return ref
end

function _update_disaggregate_master_objective!(master::DisaggregateBundleMaster,
                                                proximity_weight::Float64)
    @objective(master.model, Min,
        sum(master.eta[c] for c in 1:master.n_comp) +
        0.5 * proximity_weight * sum(master.d[i]^2 for i in eachindex(master.d))
    )
    master.proximity_weight = proximity_weight
    return nothing
end

function _sync_disaggregate_master!(master::DisaggregateBundleMaster, cuts::Vector{BundleCut},
                                    center::Vector{Float64}, lr_model::LagrangianModel,
                                    bundle_cfg::AbstractDict, proximity_weight::Float64)
    lo, hi = _bundle_dual_bounds(bundle_cfg, lr_model.relaxed_data, length(center))
    _set_direction_bounds!(master.d, center, lo, hi)
    _update_disaggregate_master_objective!(master, proximity_weight)

    for c in 1:master.n_comp
        cut_values = [cut.component_values[c] for cut in cuts]
        cut_affines_at_center = [_component_affine_at_center(cut, c, center) for cut in cuts]
        set_lower_bound(master.eta[c],
                        _bundle_eta_lower_bound(bundle_cfg, cut_values, cut_affines_at_center))
    end

    active_ids = Set(cut.id for cut in cuts)
    for ((id, c), ref) in collect(master.cut_refs)
        if !(id in active_ids)
            if is_valid(master.model, ref)
                delete(master.model, ref)
            end
            delete!(master.cut_refs, (id, c))
        end
    end

    for cut in cuts
        for c in 1:master.n_comp
            ref = get(master.cut_refs, (cut.id, c), nothing)
            if ref === nothing || !is_valid(master.model, ref)
                _disaggregate_direction_cut!(master, cut, c, center)
            else
                _set_cut_rhs!(ref, _component_affine_at_center(cut, c, center))
            end
        end
    end

    master.center = copy(center)
    return master
end

function _create_disaggregate_master(cuts::Vector{BundleCut}, center::Vector{Float64},
                                     lr_model::LagrangianModel, config::AbstractDict,
                                     proximity_weight::Float64)::DisaggregateBundleMaster
    n = length(center)
    n_comp = length(cuts[1].component_values)
    model = Model(_bundle_master_optimizer(config))
    set_silent(model)
    @variable(model, d[1:n])
    @variable(model, eta[1:n_comp])

    master = DisaggregateBundleMaster(
        model,
        VariableRef[d[i] for i in 1:n],
        VariableRef[eta[c] for c in 1:n_comp],
        Dict{Tuple{Int, Int}, ConstraintRef}(),
        n_comp,
        copy(center),
        proximity_weight,
    )
    return _sync_disaggregate_master!(master, cuts, center, lr_model,
                                      _bundle_cfg(config), proximity_weight)
end

function _extract_disaggregate_solution(master::DisaggregateBundleMaster,
                                        cuts::Vector{BundleCut}, center::Vector{Float64},
                                        lr_model::LagrangianModel, bundle_cfg::AbstractDict)
    d_val = Float64[value(master.d[i]) for i in eachindex(master.d)]
    y_val = _bundle_project_start(center .+ d_val, lr_model, bundle_cfg)
    model_value = sum(Float64(value(master.eta[c])) for c in 1:master.n_comp)
    weights_by_comp = [
        _positive_duals(ConstraintRef[master.cut_refs[(cut.id, c)] for cut in cuts])
        for c in 1:master.n_comp
    ]
    return y_val, model_value, weights_by_comp
end

function _solve_disaggregate_master(cuts::Vector{BundleCut}, center::Vector{Float64},
                                    lr_model::LagrangianModel, config::AbstractDict,
                                    proximity_weight::Float64,
                                    master_state::Union{Nothing, DisaggregateBundleMaster}=nothing;
                                    time_log::Union{Nothing, Vector{Float64}}=nothing)
    n = length(center)
    n_comp = length(cuts[1].component_values)
    bundle_cfg = _bundle_cfg(config)

    master = if master_state === nothing || master_state.n_comp != n_comp
        _create_disaggregate_master(cuts, center, lr_model, config, proximity_weight)
    else
        _sync_disaggregate_master!(master_state, cuts, center, lr_model,
                                   bundle_cfg, proximity_weight)
    end

    solve_start = time()
    optimize!(master.model)
    time_log !== nothing && push!(time_log, time() - solve_start)

    status = termination_status(master.model)

    if status != _BUNDLE_MOI.OPTIMAL && status != _BUNDLE_MOI.LOCALLY_SOLVED
        rebuild_start = time()
        master = _create_disaggregate_master(cuts, center, lr_model, config, proximity_weight)
        optimize!(master.model)
        time_log !== nothing && push!(time_log, time() - rebuild_start)
        rebuild_status = termination_status(master.model)
        if rebuild_status == _BUNDLE_MOI.OPTIMAL || rebuild_status == _BUNDLE_MOI.LOCALLY_SOLVED
            @warn "Disaggregate bundle master QP failed with status=$status; rebuilt master succeeded."
            y_val, model_value, weights_by_comp =
                _extract_disaggregate_solution(master, cuts, center, lr_model, bundle_cfg)
            return y_val, model_value, weights_by_comp, "REBUILT($status)", master
        end

        if _bundle_master_fallback_enabled(bundle_cfg)
            y_val, model_value, weights, fallback_status = _solve_aggregate_master_fallback(
                cuts, center, lr_model, bundle_cfg, proximity_weight, rebuild_status
            )
            weights_by_comp = [copy(weights) for _ in 1:n_comp]
            return y_val, model_value, weights_by_comp, fallback_status, nothing
        end

        value_min, value_max = _bundle_cut_value_range(cuts)
        throw(MasterQPFailure("Disaggregate bundle master QP failed with status=$rebuild_status " *
              "(cuts=$(length(cuts)), n_dual=$n, n_comp=$n_comp, u=$proximity_weight, " *
              "center_norm=$(norm(center)), cut_value_range=($value_min, $value_max))"))
    end

    y_val, model_value, weights_by_comp =
        _extract_disaggregate_solution(master, cuts, center, lr_model, bundle_cfg)
    return y_val, model_value, weights_by_comp, string(status), master
end


function _bundle_cut_activities(cuts::Vector{BundleCut}, weights, model_type::String)::Vector{Float64}
    activities = zeros(Float64, length(cuts))
    if model_type == "disaggregate"
        for comp_weights in weights
            for i in 1:min(length(cuts), length(comp_weights))
                activities[i] = max(activities[i], abs(Float64(comp_weights[i])))
            end
        end
    else
        aggregate_weights = Vector{Float64}(weights)
        for i in 1:min(length(cuts), length(aggregate_weights))
            activities[i] = abs(aggregate_weights[i])
        end
    end
    return activities
end

function _update_cut_activity!(cuts::Vector{BundleCut}, weights, model_type::String,
                               activity_tolerance::Float64)
    activities = _bundle_cut_activities(cuts, weights, model_type)
    for (cut, activity) in zip(cuts, activities)
        cut.last_activity = activity
        if activity > activity_tolerance
            cut.inactive_age = 0
        else
            cut.inactive_age += 1
        end
    end
    return cuts
end

function _least_useful_cut_index(cuts::Vector{BundleCut})::Int
    last_candidate = max(1, length(cuts) - 1)
    drop_idx = 0
    for i in 1:last_candidate
        candidate = cuts[i]
        candidate.is_aggregate && continue
        if drop_idx == 0
            drop_idx = i
            continue
        end
        incumbent = cuts[drop_idx]
        if candidate.inactive_age > incumbent.inactive_age ||
           (candidate.inactive_age == incumbent.inactive_age &&
            candidate.last_activity < incumbent.last_activity)
            drop_idx = i
        end
    end
    return drop_idx == 0 ? 1 : drop_idx
end

function _compress_and_prune_bundle!(cuts::Vector{BundleCut}, max_bundle_size::Int,
                                     weights, model_type::String,
                                     center::Vector{Float64}, next_cut_id::Int;
                                     aggregation_enabled::Bool=true)::Int
    length(cuts) <= max_bundle_size && return next_cut_id

    if aggregation_enabled
        n_weighted = model_type == "disaggregate" ?
            (isempty(weights) ? 0 : minimum(length(w) for w in weights)) :
            length(weights)
        n_weighted = min(n_weighted, length(cuts))
        if n_weighted >= 1
            aggregate_cut = _make_aggregate_cut(
                next_cut_id, cuts[1:n_weighted], weights, model_type, center, length(center)
            )
            if aggregate_cut !== nothing
                for cut in cuts
                    cut.is_aggregate = false
                end
                insert!(cuts, length(cuts), aggregate_cut)
                next_cut_id += 1
            end
        end
    end

    while length(cuts) > max_bundle_size
        deleteat!(cuts, _least_useful_cut_index(cuts))
    end
    return next_cut_id
end


function _weighted_sum_variables(cuts::Vector{BundleCut}, weights::Vector{Float64})::Dict{String, Float64}
    result = Dict{String, Float64}()
    for (cut, w) in zip(cuts, weights)
        w <= 1e-10 && continue
        vars = _variables_from_raw(cut.raw_data)
        for (name, value) in vars
            result[name] = get(result, name, 0.0) + w * value
        end
    end
    return result
end

function _bundle_replay_state(raw_data::Dict, multipliers::Vector{Float64},
                              subgradient::Vector{Float64}, dual_obj::Float64,
                              iteration::Int, aggregate_primal;
                              discrete_names=String[])::Dict{String,Any}
    state = Dict{String,Any}(
        "iteration" => iteration,
        "variables" => Dict{String,Float64}(
            string(k) => Float64(v)
            for (k, v) in get(raw_data, "variables", Dict{String,Float64}())),
        "dual_variables" => copy(multipliers),
        "subgradient" => copy(subgradient),
        "objective_value" => dual_obj,
        "solver_status" => string(get(raw_data, "solver_status", "UNKNOWN")),
        "dual_obj_is_bound" => Bool(get(raw_data, "dual_obj_is_bound", false)),
    )
    if aggregate_primal !== nothing
        state["aggregate_primal"] = Dict{String,Any}(
            "variables" => Dict{String,Float64}(
                string(k) => Float64(v)
                for (k, v) in get(aggregate_primal, "variables", Dict{String,Float64}())),
            "relaxed_violation" => copy(get(aggregate_primal, "relaxed_violation", Float64[])),
            "total_relaxed_violation" => get(aggregate_primal, "total_relaxed_violation", nothing),
            "objective_estimate" => get(aggregate_primal, "objective_estimate", nothing),
        )
        state["aggregate_primal"]["signals"] = aggregate_primal_signals(
            state["variables"], state["aggregate_primal"]["variables"], discrete_names)
    end
    return state
end

function _relaxed_solution_summary(solution::Dict{String,Any}, iteration::Int,
                                   discrete_names::AbstractSet{String})::Dict{String,Any}
    variables = get(solution, "variables", Dict{String,Float64}())
    n_discrete = 0
    n_fractional = 0
    for name in discrete_names
        haskey(variables, name) || continue
        value = Float64(variables[name])
        n_discrete += 1
        if abs(value - round(value)) > 1e-6
            n_fractional += 1
        end
    end
    n_active = length(get(solution, "weights", Dict{String,Any}()))
    for (_, per_component) in get(solution, "component_weights", Dict{String,Any}())
        n_active += length(per_component)
    end
    return Dict{String,Any}(
        "iteration" => iteration,
        "model" => get(solution, "model", ""),
        "n_active_cuts" => n_active,
        "n_discrete" => n_discrete,
        "n_fractional" => n_fractional,
        "fractional_share" => n_discrete == 0 ? 0.0 : n_fractional / n_discrete,
        "total_relaxed_violation" => get(solution, "total_relaxed_violation", nothing),
        "objective_estimate" => get(solution, "objective_estimate", nothing),
    )
end

function _aggregate_relaxed_solution(lr_model::LagrangianModel, cuts::Vector{BundleCut},
                                     weights::Vector{Float64})
    variables = _weighted_sum_variables(cuts, weights)
    n_dual = lr_model.n_dual
    relaxed_violation = zeros(Float64, n_dual)
    weighted_original = 0.0
    have_original = false
    active_weights = Dict{String, Float64}()

    for (cut, w) in zip(cuts, weights)
        w <= 1e-10 && continue
        active_weights[string(cut.id)] = w
        relaxed_violation .+= w .* cut.violation
        if cut.original_objective !== nothing && isfinite(cut.original_objective)
            weighted_original += w * cut.original_objective
            have_original = true
        end
    end

    return Dict{String, Any}(
        "model" => "aggregate",
        "variables" => variables,
        "weights" => active_weights,
        "objective_estimate" => have_original ? weighted_original : nothing,
        "relaxed_violation" => relaxed_violation,
        "total_relaxed_violation" => sum(abs.(relaxed_violation)),
    )
end

function _disaggregate_relaxed_solution(lr_model::LagrangianModel, cuts::Vector{BundleCut},
                                        weights_by_comp::Vector{Vector{Float64}})
    n_comp = length(weights_by_comp)
    n_dual = lr_model.n_dual
    variables = Dict{String, Float64}()
    relaxed_violation = zeros(Float64, n_dual)
    weighted_original = 0.0
    have_original = false
    component_weights = Dict{String, Any}()

    for c in 1:n_comp
        active = Dict{String, Float64}()
        for (j, cut) in enumerate(cuts)
            w = weights_by_comp[c][j]
            w <= 1e-10 && continue
            active[string(cut.id)] = w
            for (name, value) in cut.component_variables[c]
                variables[name] = get(variables, name, 0.0) + w * value
            end
            relaxed_violation .+= w .* cut.component_violations[c]
            obj = cut.component_original_objectives[c]
            if isfinite(obj)
                weighted_original += w * obj
                have_original = true
            end
        end
        component_weights[string(c)] = active
    end

    return Dict{String, Any}(
        "model" => "disaggregate",
        "variables" => variables,
        "component_weights" => component_weights,
        "objective_estimate" => have_original ? weighted_original : nothing,
        "relaxed_violation" => relaxed_violation,
        "total_relaxed_violation" => sum(abs.(relaxed_violation)),
    )
end


function _bundle_bound_improved(is_min_problem::Bool, candidate, incumbent)::Bool
    return is_min_problem ? (candidate > incumbent) : (candidate < incumbent)
end

function _bundle_remaining_time(t_start::Float64, term_cfg::AbstractDict)::Union{Nothing, Float64}
    max_time = get(term_cfg, "max_time_sec", nothing)
    max_time === nothing && return nothing
    return max(1.0, Float64(max_time) - (time() - t_start))
end

function _bundle_unbounded_variables(lr_model, multipliers::AbstractVector{<:Real}, is_min_problem::Bool)
    cost = Dict{VariableRef, Float64}()
    for (v, c) in lr_model.original_obj_expr.terms
        cost[v] = get(cost, v, 0.0) + c
    end
    sign = is_min_problem ? 1.0 : -1.0
    for i in 1:min(lr_model.n_dual, length(multipliers))
        lambda = Float64(multipliers[i])
        lambda == 0.0 && continue
        for (v, a) in lr_model.relaxed_violation_exprs[i].terms
            cost[v] = get(cost, v, 0.0) + sign * lambda * a
        end
    end
    hits = Tuple{Int, String}[]
    for (v, c) in cost
        abs(c) <= 1e-12 && continue
        (is_binary(v) || is_fixed(v)) && continue
        goes_up = is_min_problem ? c < 0 : c > 0
        (goes_up ? has_upper_bound(v) : has_lower_bound(v)) && continue
        idx = JuMP.index(v).value
        label = name(v)
        push!(hits, (idx, isempty(label) ? "#$(idx)" : label))
    end
    sort!(hits)
    return String[label for (_, label) in hits]
end

function _bundle_report_unbounded_variables(lr_model, multipliers::AbstractVector{<:Real}, is_min_problem::Bool;
                                            limit::Int=20)
    found = try
        _bundle_unbounded_variables(lr_model, multipliers, is_min_problem)
    catch err
        @warn "Could not list the unbounded variables: $(sprint(showerror, err))"
        String[]
    end
    if isempty(found)
        println("Unbounded subproblem: no variable with a nonzero Lagrangian cost lacks a bound in its " *
                "improving direction; a combination of variables is unbounded along the remaining constraints.")
    else
        more = length(found) > limit ? ", ... ($(length(found)) in all)" : ""
        println("Unbounded subproblem: variables with a nonzero Lagrangian cost and no bound in the " *
                "improving direction ($(length(found))): $(join(found[1:min(end, limit)], ", "))$(more). " *
                "Give them bounds in model.jl, or keep a constraint that bounds them.")
    end
    return Dict{String, Any}("names" => found[1:min(end, limit)], "count" => length(found))
end

function _bundle_initial_unbounded_result(lr_model, center, raw_data, is_min_problem::Bool, t_start::Float64,
                                          instance_path, model_type, best_primal::Float64,
                                          subproblem_time_history, dual_obj_is_bound_history,
                                          subproblem_telemetry, dual_box_stats)
    status = get(raw_data, "solver_status", "UNKNOWN")
    @warn "Bundle method: the first Lagrangian subproblem is unbounded (status=$status): the dualized rows " *
          "were the only bound on some variables, so this relaxation gives no Lagrangian bound " *
          "(termination_reason = subproblem_unbounded)."
    unbounded = _bundle_report_unbounded_variables(lr_model, center, is_min_problem)
    println("AUTOLR_PHASE: bundle_loop_done")
    println("AUTOLR_PHASE: primal_recovery_done")
    has_primal = is_min_problem ? (best_primal < Inf) : (best_primal > -Inf)
    decomposition_info = if lr_model.decomposition !== nothing && lr_model.decomposition.is_decomposed
        d = lr_model.decomposition
        Dict{String,Any}(
            "is_decomposed" => true,
            "n_blocks" => d.n_blocks,
            "n_unique_blocks" => length(d.unique_block_ids),
            "block_summary" => join(["Group(rep=$(rep)): $(length(members)) blocks" for (rep, members) in d.identical_groups], "; ")
        )
    else
        Dict{String,Any}("is_decomposed" => false, "n_blocks" => 1, "n_unique_blocks" => 1)
    end
    return Dict(
        "status" => "ok",
        "lr_method" => "bundle",
        "objective_sense" => is_min_problem ? "Min" : "Max",
        "termination_reason" => "subproblem_unbounded",
        "best_dual_value" => nothing,
        "best_primal_value" => has_primal ? best_primal : nothing,
        "recovered_best_primal" => nothing,
        "gap" => nothing,
        "last_violation" => nothing,
        "iters" => 0,
        "wall_time_sec" => time() - t_start,
        "instance" => instance_path,
        "dual_history" => Float64[],
        "final_dual_variables" => center,
        "primal_history" => Float64[],
        "recovered_primal_history" => Union{Nothing,Float64}[],
        "primal_recovery_history" => Any[],
        "best_dual_history" => Float64[],
        "violation_history" => Float64[],
        "subproblem_time_history" => subproblem_time_history,
        "subproblem_telemetry" => finalize_subproblem_telemetry(subproblem_telemetry, lr_model),
        "dual_obj_is_bound_history" => dual_obj_is_bound_history,
        "proximity_clamp_hit" => false,
        "dual_box" => dual_box_stats,
        "iter_time_history" => Float64[],
        "decomposition_info" => decomposition_info,
        "unbounded_variables" => unbounded,
        "bundle" => Dict{String,Any}(
            "model" => model_type,
            "bundle_objective_history" => Float64[],
            "predicted_descent_history" => Float64[],
            "proximity_weight_history" => Float64[],
            "proximity_counter_history" => Int[],
            "initial_proximity_weight" => nothing,
            "initial_proximity_weight_source" => nothing,
            "final_proximity_weight" => nothing,
            "step_type_history" => String[],
            "best_dual_variables" => nothing,
            "best_dual_iteration" => nothing,
            "master_status" => "not_run",
            "master_time_history" => Float64[],
            "relaxed_convexified_solution" => nothing,
            "best_relaxed_convexified_solution" => nothing,
            "best_relaxed_solution_iteration" => nothing,
            "relaxed_solution_history" => Dict{String,Any}[],
            "captured_states_path" => nothing,
            "n_captured_states" => 0,
            "final_primal_recovery_source" => "none",
            "final_primal_recovery_source_iteration" => nothing,
            "final_primal_recovery" => nothing,
        ),
    )
end


const RELAXATION_STRATEGIES = ("expert", "families", "agent")

function run_bundle_relaxation(config::AbstractDict)
    instance_path = config["instance_path"]

    relaxation_cfg = get(config, "relaxation", Dict())
    solver_cfg = get(config, "subproblem_solver", Dict())
    multiplier_cfg = get(config, "multiplier_init", Dict())
    primal_cfg = get(config, "primal_recovery", Dict())
    term_cfg = get(config, "termination", Dict())
    bundle_cfg = _bundle_cfg(config)

    verbose = get(config, "verbose", true)
    log_freq = get(config, "log_frequency", 100)

    solver_type_str = get(solver_cfg, "solver_type", "gurobi")
    optimizer = _get_optimizer(solver_type_str)
    subproblem_parallel = get(solver_cfg, "parallel", false) == true

    haskey(relaxation_cfg, "strategy") ||
        error("relaxation.strategy is required: one of $(join(RELAXATION_STRATEGIES, ", "))")
    requested_relax_strategy = lowercase(string(relaxation_cfg["strategy"]))

    model_info = nothing
    relax_config = nothing

    if requested_relax_strategy == "expert"
        paper_id = string(config["paper_id"])
        paper_json_path = string(config["paper_json_path"])
        paper_json = JSON.parsefile(paper_json_path; dicttype=Dict{String, Any})
        relax_ids = String[string(rc["id"]) for rc in paper_json["relaxed_constraints"]]

        verbose && println("Expert mode: paper=$paper_id, relaxing constraints: $relax_ids")

        name_constraints = get(config, "name_constraints", true)
        jmodel, groups = build_paper_model(paper_id, instance_path;
                                           name_constraints=name_constraints,
                                           optimizer=optimizer)

        model_info  = analyze_model(jmodel; filepath=instance_path)
        relax_syms  = expert_group_keys(relax_ids, groups)
        relax_config = RelaxByGroups(relax_syms, groups)
        relax_strategy = "expert"

    elseif requested_relax_strategy == "families"
        paper_id = string(config["paper_id"])
        family_cfg = get(relaxation_cfg, "families", Dict{String,Any}())
        raw_families = get(family_cfg, "names", Any[])
        raw_families isa AbstractVector ||
            error("relaxation.families.names must be a list")
        name_constraints = get(config, "name_constraints", true)
        name_constraints || error("family relaxation requires name_constraints=true")
        jmodel, groups = build_paper_model(paper_id, instance_path;
                                           name_constraints=true,
                                           optimizer=optimizer)
        model_info = analyze_model(jmodel; filepath=instance_path)
        indices = relax_indices_for_families(model_info, groups, raw_families)
        validate_expected_relaxed_rows(relaxation_cfg, indices)
        relax_config = RelaxByIndices(indices)
        relax_strategy = "families"
        verbose && println("Family mode: paper=$paper_id, families=$(raw_families), rows=$(length(indices))")

    elseif requested_relax_strategy == "agent"
        paper_id = string(config["paper_id"])
        agent_cfg = get(relaxation_cfg, "agent", Dict{String,Any}())
        raw_indices = get(agent_cfg, "indices", Int[])
        indices = Int[Int(x) for x in raw_indices]
        name_constraints = get(config, "name_constraints", true)
        jmodel, _ = build_paper_model(paper_id, instance_path;
                                       name_constraints=name_constraints,
                                       optimizer=optimizer)
        model_info   = analyze_model(jmodel; filepath=instance_path)
        relax_config = RelaxByIndices(sort(unique(indices)))
        relax_strategy = "agent"

    else
        error("Unknown relaxation.strategy \"$requested_relax_strategy\": expected one of " *
              join(RELAXATION_STRATEGIES, ", "))
    end

    lr_model = setup_lagrangian(model_info, relax_config; optimizer=optimizer)
    is_min_problem = model_info.objective_sense == :Min

    setup_decomposition!(lr_model; optimizer=optimizer)

    println("AUTOLR_PHASE: model_setup_done")

    n_dual_vars = lr_model.n_dual

    model_type = _bundle_model_type(config)
    if model_type == "disaggregate" &&
       !(lr_model.decomposition !== nothing && lr_model.decomposition.is_decomposed)
        @warn "bundle.model=disaggregate requested but no decomposition is available. Falling back to aggregate."
        model_type = "aggregate"
    end

    max_bundle_size = max(2, Int(get(bundle_cfg, "max_bundle_size", n_dual_vars + 2)))
    capture_states_path = get(config, "capture_states_path", nothing)
    capture_states_path = capture_states_path === nothing ? nothing : String(capture_states_path)
    captured_states = Vector{Dict{String,Any}}()
    eps_stop = Float64(get(bundle_cfg, "optimality_tolerance", 1e-5))
    serious_step_m = Float64(get(bundle_cfg, "serious_step_threshold", 0.1))
    serious_step_m = min(max(serious_step_m, 1e-6), 0.999999)
    proximity_update_enabled = _bundle_proximity_update_enabled(bundle_cfg)
    weight_decrease_m = _bundle_weight_decrease_threshold(bundle_cfg, serious_step_m)
    cut_activity_tolerance = _bundle_cut_activity_tolerance(bundle_cfg)
    cut_aggregation_enabled = _bundle_cut_aggregation_enabled(bundle_cfg)
    proximity_inertia_threshold = _bundle_proximity_inertia_threshold(bundle_cfg)
    proximity_clamp_factor = _bundle_proximity_clamp_factor(bundle_cfg)
    proximity_halving_factor = _bundle_proximity_halving_factor(bundle_cfg)

    if get(term_cfg, "max_time_sec", nothing) === nothing
        @warn "termination.max_time_sec is not set; bundle stops only on its own optimality criterion and may run indefinitely."
    end

    t_start = time()
    init_duals = initialize_dual_variables(n_dual_vars, multiplier_cfg)
    dual_box_stats = Dict{String, Any}("enabled" => false)
    if get(bundle_cfg, "auto_dual_box", true) === true
        box_lo, box_hi, dual_box_stats = _bundle_auto_dual_box(lr_model)
        if !haskey(config, "bundle") || !(config["bundle"] isa AbstractDict)
            config["bundle"] = Dict{String, Any}()
        end
        config["bundle"]["_auto_dual_box"] = (box_lo, box_hi)
        bundle_cfg = _bundle_cfg(config)
        if dual_box_stats["n_rows_boxed"] > 0 || dual_box_stats["n_vars_multi_row_skipped"] > 0
            @info "Bundle dual box: $(dual_box_stats["n_rows_boxed"]) of $(n_dual_vars) multipliers boxed " *
                  "($(dual_box_stats["n_vars_single_row"]) slack-like variables; " *
                  "$(dual_box_stats["n_vars_multi_row_skipped"]) multi-row variables left unboxed)."
        end
    elseif haskey(config, "bundle") && config["bundle"] isa AbstractDict
        delete!(config["bundle"], "_auto_dual_box")
        bundle_cfg = _bundle_cfg(config)
    end
    center = _bundle_project_start(init_duals, lr_model, bundle_cfg)

    best_primal = is_min_problem ? Inf : -Inf
    recovered_primal = is_min_problem ? Inf : -Inf
    recovered_primal_variables = nothing

    primal_enabled = get(primal_cfg, "enabled", false)
    primal_freq = get(primal_cfg, "frequency", 10)
    primal_method = lowercase(string(get(primal_cfg, "method", "feasibility_jump")))
    primal_already_optimal = false
    weak_duality_violated = false

    subproblem_time_history = Float64[]
    subproblem_telemetry = new_subproblem_telemetry()
    master_time_history = Float64[]
    iter_time_history = Float64[]
    dual_obj_is_bound_history = Bool[]
    any_proximity_clamp_hit = false

    report_unbounded = get(config, "report_initial_unbounded", false) == true
    t_sub = time()
    dual_obj, subgradient, raw_data = solve_subproblem!(lr_model, center;
        time_limit_sec=_bundle_remaining_time(t_start, term_cfg), parallel=subproblem_parallel, solver_type=solver_type_str,
        report_unbounded=report_unbounded)
    raw_data["iteration"] = 0
    initial_subproblem_wall_sec = time() - t_sub
    raw_data["subproblem_phase_wall_sec"] = initial_subproblem_wall_sec
    record_subproblem_iteration!(subproblem_telemetry, raw_data, 0)
    push!(subproblem_time_history, initial_subproblem_wall_sec)
    push!(dual_obj_is_bound_history, get(raw_data, "dual_obj_is_bound", false))
    if !isfinite(dual_obj)
        if get(raw_data, "subproblem_failure_kind", "other") == "unbounded" && report_unbounded
            return _bundle_initial_unbounded_result(
                lr_model, center, raw_data, is_min_problem, t_start, instance_path, model_type,
                best_primal, subproblem_time_history, dual_obj_is_bound_history,
                subproblem_telemetry, dual_box_stats)
        end
        error("Bundle method: initial subproblem solve failed (status=$(get(raw_data, "solver_status", "UNKNOWN"))).")
    end

    center_value = _bundle_objective_value(dual_obj, is_min_problem)
    center_dual_obj = dual_obj
    best_bundle_value = center_value
    best_dual = dual_obj
    best_center = copy(center)
    best_dual_raw_data = deepcopy(raw_data)
    best_dual_iteration = 0
    best_dual_abs_gap = Float64(get(raw_data, "dual_obj_abs_gap", 0.0))
    proximity_weight_cfg = _bundle_initial_proximity_weight(bundle_cfg)
    proximity_stats = Dict{String, Any}("mode" => "config", "initial_weight" => proximity_weight_cfg)
    if proximity_weight_cfg === nothing
        proximity_weight, proximity_stats = _bundle_auto_initial_weight(lr_model, subgradient, bundle_cfg)
        price_scale = proximity_stats["price_scale"]
        price_text = price_scale === nothing ? "none (u = floor)" : string(round(price_scale; sigdigits=4))
        @info "Bundle initial proximity weight (auto): u = $(round(proximity_weight; sigdigits=4)) " *
              "(‖g₀‖∞ = $(round(proximity_stats["subgradient_inf_norm"]; sigdigits=4)), price scale = $(price_text))"
    else
        proximity_weight = proximity_weight_cfg
    end
    minimum_proximity_weight = _bundle_minimum_proximity_weight(bundle_cfg, proximity_weight)
    initial_proximity_weight = proximity_weight

    if verbose
        analysis = analyze_structure(model_info)
        update_label = proximity_update_enabled ? "adaptive u_k" : "fixed u_k"

        println("="^70)
        println("General Lagrangian Relaxation Framework")
        println("="^70)
        println("Instance: $instance_path")
        println("\nModel Structure:")
        println("  Variables: $(analysis["num_variables"]) (binary=$(analysis["binary_count"]), integer=$(analysis["integer_count"]), continuous=$(analysis["continuous_count"]), fixed=$(analysis["fixed_count"]), free=$(analysis["free_count"]))")
        println("  Constraints: $(analysis["num_constraints"]) (eq=$(analysis["equality_count"]), ineq=$(analysis["inequality_count"]))")
        if lr_model.decomposition !== nothing && lr_model.decomposition.is_decomposed
            d = lr_model.decomposition
            println("  Decomposition: $(d.n_blocks) independent blocks detected")
            println("  Unique block structures: $(length(d.unique_block_ids))")
            for (rep_id, members) in d.identical_groups
                b = d.blocks[rep_id]
                println("    Group (rep=$(rep_id)): $(length(members)) blocks, $(length(b.var_indices)) vars, $(length(b.constraint_indices)) constraints")
            end
        else
            println("  Decomposition: monolithic (no block structure detected)")
        end
        println("  Dual variables (from relaxation): $n_dual_vars")
        println("\nConfiguration:")
        println("  Relaxation strategy: $relax_strategy")
        println("  LR method: bundle ($model_type, $update_label)")
        println("  Bundle model: $model_type")
        println("  Bundle initial u_k: $proximity_weight")
        println("  Bundle minimum u_k: $minimum_proximity_weight")
        println("  Bundle proximity update: $proximity_update_enabled")
        println("  Serious step threshold: $serious_step_m")
        println("  Weight decrease threshold: $weight_decrease_m")
        println("  Bundle optimality tolerance: $eps_stop")
        println("  Cut activity tolerance: $cut_activity_tolerance")
        println("  Max bundle size: $max_bundle_size")
        println("  Cut aggregation: $cut_aggregation_enabled")
        println("  Subproblem solver: $solver_type_str")
        println("  Time limit: ", something(get(term_cfg, "max_time_sec", nothing), "none (runs until convergence)"))
        println("  Multiplier init: ", get(multiplier_cfg, "method", "zero"))
        println("="^70)
    end

    cuts = BundleCut[
        _make_bundle_cut(1, lr_model, center, dual_obj, subgradient, raw_data, is_min_problem, model_type)
    ]
    next_cut_id = 2

    dual_history = Float64[dual_obj]
    primal_history = Float64[best_primal]
    push!(iter_time_history, time() - t_start)
    recovered_primal_history = Union{Nothing,Float64}[nothing]
    primal_recovery_history = Any[]
    best_dual_history = Float64[best_dual]
    bundle_objective_history = Float64[center_value]
    violation_history = Float64[sum(abs.(subgradient))]
    predicted_descent_history = Float64[]
    proximity_weight_history = Float64[proximity_weight]
    proximity_counter_history = Int[0]
    step_type_history = String[]
    final_weights = model_type == "aggregate" ? Float64[1.0] : [Float64[1.0] for _ in 1:length(cuts[1].component_values)]
    final_weight_cuts = copy(cuts)
    master_status = "not_run"
    best_relaxed_solution = nothing
    best_relaxed_solution_iteration = 0
    latest_relaxed_solution = nothing
    relaxed_solution_history = Vector{Dict{String,Any}}()
    discrete_names = lr_model.original.discrete_var_names
    variation_estimate = Inf
    proximity_counter = 0
    aggregate_master_state = nothing
    disaggregate_master_state = nothing
    unbounded_variables = nothing
    term_reason = ""
    k = 0
    dual_stall_count = 0

    while true
        k += 1
        iteration_recovered_primal = nothing

        pre_terminate, pre_reason = _check_time_limit(t_start, term_cfg)
        if pre_terminate
            term_reason = pre_reason
            break
        end

        current_center = copy(center)
        current_center_value = center_value
        current_weight = proximity_weight
        candidate = current_center
        model_value = current_center_value
        if model_type == "disaggregate"
            candidate, model_value, final_weights, master_status, disaggregate_master_state =
                _solve_disaggregate_master(cuts, current_center, lr_model, config, current_weight,
                                           disaggregate_master_state;
                                           time_log=master_time_history)
        else
            candidate, model_value, final_weights, master_status, aggregate_master_state =
                _solve_aggregate_master(cuts, current_center, current_center_value,
                                        lr_model, config,
                                        current_weight, aggregate_master_state;
                                        time_log=master_time_history)
        end
        final_weight_cuts = copy(cuts)

        predicted_descent = model_value - current_center_value
        push!(predicted_descent_history, predicted_descent)

        optimality_threshold = _bundle_optimality_threshold(eps_stop, current_center_value)
        if predicted_descent >= -optimality_threshold
            term_reason = "bundle_optimality"
            break
        end

        t_sub = time()
        trial_dual_obj, trial_subgradient, trial_raw_data = solve_subproblem!(lr_model, candidate;
            time_limit_sec=_bundle_remaining_time(t_start, term_cfg), parallel=subproblem_parallel, solver_type=solver_type_str,
            report_unbounded=report_unbounded)
        trial_raw_data["iteration"] = k
        trial_subproblem_wall_sec = time() - t_sub
        trial_raw_data["subproblem_phase_wall_sec"] = trial_subproblem_wall_sec
        record_subproblem_iteration!(subproblem_telemetry, trial_raw_data, k)
        push!(subproblem_time_history, trial_subproblem_wall_sec)
        push!(dual_obj_is_bound_history, get(trial_raw_data, "dual_obj_is_bound", false))
        if !isfinite(trial_dual_obj)
            failure_kind = get(trial_raw_data, "subproblem_failure_kind", "other")
            term_reason = failure_kind in ("unbounded", "timeout") ? "subproblem_$(failure_kind)" : "subproblem_failed"
            box_lo_dbg, box_hi_dbg = _bundle_dual_bounds(bundle_cfg, lr_model.relaxed_data, length(candidate))
            n_outside_box = count(i -> candidate[i] < box_lo_dbg[i] - 1e-9 || candidate[i] > box_hi_dbg[i] + 1e-9, eachindex(candidate))
            @warn "Bundle method: subproblem solve failed at iteration $k (status=$(get(trial_raw_data, "solver_status", "UNKNOWN")), kind=$failure_kind). " *
                  "candidate λ range [$(minimum(candidate)), $(maximum(candidate))], $(n_outside_box) of $(length(candidate)) multipliers outside their box."
            if failure_kind == "unbounded"
                unbounded_variables = _bundle_report_unbounded_variables(lr_model, candidate, is_min_problem)
            end
            break
        end
        trial_value = _bundle_objective_value(trial_dual_obj, is_min_problem)
        trial_violation = sum(abs.(trial_subgradient))

        dual_improved = _bundle_bound_improved(is_min_problem, trial_dual_obj, best_dual)
        if dual_improved
            best_dual = trial_dual_obj
            best_bundle_value = trial_value
            best_center = copy(candidate)
            best_dual_raw_data = deepcopy(trial_raw_data)
            best_dual_iteration = k
            best_dual_abs_gap = Float64(get(trial_raw_data, "dual_obj_abs_gap", 0.0))
            dual_stall_count = 0
        else
            dual_stall_count += 1
        end

        actual_change = trial_value - current_center_value
        aggregate_grad_norm, aggregate_error = _bundle_model_stats(
            cuts,
            final_weights,
            model_type,
            current_center,
            current_center_value,
        )
        trial_grad = _bundle_subgradient(Vector{Float64}(trial_subgradient))
        linearization_error = _bundle_linearization_error(
            current_center,
            current_center_value,
            candidate,
            trial_value,
            trial_grad,
        )

        serious = trial_value <= current_center_value + serious_step_m * predicted_descent
        if serious
            center = copy(candidate)
            center_value = trial_value
            center_dual_obj = trial_dual_obj
            push!(step_type_history, "serious")

            candidate_solution = model_type == "disaggregate" ?
                _disaggregate_relaxed_solution(lr_model, final_weight_cuts, final_weights) :
                _aggregate_relaxed_solution(lr_model, final_weight_cuts, final_weights)
            if best_relaxed_solution === nothing ||
               candidate_solution["total_relaxed_violation"] <=
               best_relaxed_solution["total_relaxed_violation"]
                best_relaxed_solution = candidate_solution
                best_relaxed_solution_iteration = k
            end
            latest_relaxed_solution = candidate_solution
            push!(relaxed_solution_history,
                  _relaxed_solution_summary(candidate_solution, k, discrete_names))
        else
            push!(step_type_history, "null")
        end

        if capture_states_path !== nothing
            push!(captured_states,
                  _bundle_replay_state(trial_raw_data, candidate, trial_subgradient,
                                       trial_dual_obj, k, latest_relaxed_solution;
                                       discrete_names=discrete_names))
            captured_states[end]["dual_bound_so_far"] = best_dual
        end

        _update_cut_activity!(cuts, final_weights, model_type, cut_activity_tolerance)
        subproblem_hit_time_limit = get(trial_raw_data, "dual_obj_is_bound", false)
        if !subproblem_hit_time_limit
            push!(cuts, _make_bundle_cut(next_cut_id, lr_model, candidate, trial_dual_obj,
                                         trial_subgradient, trial_raw_data, is_min_problem, model_type))
            next_cut_id += 1
        end
        next_cut_id = _compress_and_prune_bundle!(
            cuts, max_bundle_size, final_weights, model_type, current_center, next_cut_id;
            aggregation_enabled=cut_aggregation_enabled,
        )
        proximity_weight, variation_estimate, proximity_counter, clamp_hit = _update_proximity_weight(
            current_weight,
            variation_estimate,
            proximity_counter;
            serious=serious,
            actual_change=actual_change,
            predicted_descent=predicted_descent,
            aggregate_grad_norm=aggregate_grad_norm,
            aggregate_error=aggregate_error,
            linearization_error=linearization_error,
            serious_step_m=serious_step_m,
            weight_decrease_m=weight_decrease_m,
            minimum_weight=minimum_proximity_weight,
            update_enabled=proximity_update_enabled,
            inertia_threshold=proximity_inertia_threshold,
            clamp_factor=proximity_clamp_factor,
            halving_factor=proximity_halving_factor,
        )
        any_proximity_clamp_hit |= clamp_hit

        if primal_enabled && !primal_already_optimal &&
           primal_freq >= 1 && (k % primal_freq == 0 || k == 1)
            recovery_raw_data = _attach_recovery_context!(
                copy(trial_raw_data), recovered_primal, recovered_primal_variables,
                best_dual, _recovery_time_budget(t_start, term_cfg))
            if latest_relaxed_solution !== nothing
                ap = copy(latest_relaxed_solution)
                ap["signals"] = aggregate_primal_signals(
                    get(trial_raw_data, "variables", Dict{String,Float64}()),
                    get(ap, "variables", Dict{String,Float64}()), discrete_names)
                recovery_raw_data["aggregate_primal"] = ap
            end
            primal_result = recover_primal(lr_model, recovery_raw_data;
                                           optimizer=optimizer, primal_cfg=primal_cfg)
            if primal_result isa Dict
                record = Dict{String,Any}("iteration" => k)
                for key in PRIMAL_RECOVERY_RECORD_KEYS
                    haskey(primal_result, key) && (record[key] = primal_result[key])
                end
                push!(primal_recovery_history, record)
            end

            if primal_result !== nothing && haskey(primal_result, "objective_value")
                primal_val = primal_result["objective_value"]
                is_feasible = get(primal_result, "is_feasible", false)
                if is_feasible && isfinite(primal_val)
                    iteration_recovered_primal = Float64(primal_val)
                end

                primal_improved = is_min_problem ? (primal_val < best_primal) : (primal_val > best_primal)
                if is_feasible && primal_improved
                    best_primal = primal_val
                end
                if is_feasible && (is_min_problem ? primal_val < recovered_primal : primal_val > recovered_primal)
                    recovered_primal = primal_val
                    recovered_primal_variables = get(primal_result, "variables", nothing)
                end

                if get(primal_result, "is_optimal", false)
                    primal_already_optimal = true
                    if verbose
                        println("  " * "="^60)
                        @printf("  [PRIMAL] *** OPTIMAL *** iter=%d  primal=%.2f\n", k, primal_val)
                        println("  " * "="^60)
                    end
                end
            end
        end

        primal_is_finite = is_min_problem ? (best_primal < Inf) : (best_primal > -Inf)
        if primal_is_finite && !weak_duality_violated
            wd_violated = _weak_duality_violated(is_min_problem, best_dual, best_primal, best_dual_abs_gap)
            if is_min_problem && wd_violated
                @error "[Weak Duality Violated] Iter $k: best_dual=$(round(best_dual, digits=4)) > best_primal=$(round(best_primal, digits=4)) (Min problem). Check primal recovery or subproblem correctness."
                weak_duality_violated = true
                term_reason = "weak_duality_violated"
                break
            elseif !is_min_problem && wd_violated
                @error "[Weak Duality Violated] Iter $k: best_dual=$(round(best_dual, digits=4)) < best_primal=$(round(best_primal, digits=4)) (Max problem). Check primal recovery or subproblem correctness."
                weak_duality_violated = true
                term_reason = "weak_duality_violated"
                break
            end
        end

        push!(dual_history, trial_dual_obj)
        push!(primal_history, best_primal)
        push!(iter_time_history, time() - t_start)
        push!(recovered_primal_history, iteration_recovered_primal)
        push!(best_dual_history, best_dual)
        push!(bundle_objective_history, trial_value)
        push!(violation_history, trial_violation)
        push!(proximity_weight_history, proximity_weight)
        push!(proximity_counter_history, proximity_counter)

        if verbose && (k % log_freq == 0 || k == 1)
            @printf("Iter %5d: dual=%10.2f, primal=%10.2f, best_dual=%10.2f, pred=%10.4g, viol=%8.2f, u=%10.4g, step=%s\n",
                    k, trial_dual_obj, best_primal, best_dual, predicted_descent,
                    trial_violation, proximity_weight, step_type_history[end])
        end

        if subproblem_hit_time_limit
            term_reason = "subproblem_time_limit_no_cut"
            break
        end

        should_terminate, reason = _check_time_limit(t_start, term_cfg)
        if should_terminate
            term_reason = reason
            break
        end

        stall_limit = get(term_cfg, "dual_stall_iterations", nothing)
        if stall_limit !== nothing && dual_stall_count >= Int(stall_limit)
            term_reason = "dual_stall"
            break
        end
    end

    println("AUTOLR_PHASE: bundle_loop_done")

    wall_time = time() - t_start
    relaxed_solution = if model_type == "disaggregate"
        _disaggregate_relaxed_solution(lr_model, final_weight_cuts, final_weights)
    else
        _aggregate_relaxed_solution(lr_model, final_weight_cuts, final_weights)
    end
    if best_relaxed_solution === nothing ||
       relaxed_solution["total_relaxed_violation"] <=
       best_relaxed_solution["total_relaxed_violation"]
        best_relaxed_solution = relaxed_solution
        best_relaxed_solution_iteration = k
    end
    push!(relaxed_solution_history,
          _relaxed_solution_summary(relaxed_solution, k, discrete_names))

    if capture_states_path !== nothing
        mkpath(dirname(abspath(capture_states_path)))
        open(capture_states_path, "w") do io
            JSON.print(io, Dict{String,Any}("states" => captured_states))
        end
        @info "Captured $(length(captured_states)) LR states to $capture_states_path"
    end

    final_primal_result = nothing
    final_primal_recovery_index = length(dual_history)
    final_primal_recovery_time_sec = time() - t_start
    final_primal_source = "none"
    final_primal_source_iteration = nothing
    if get(primal_cfg, "at_end", false)
        final_raw_data = if best_relaxed_solution !== nothing
            final_primal_source = "best_relaxed"
            final_primal_source_iteration = best_relaxed_solution_iteration
            best_relaxed_solution
        else
            nothing
        end
        if primal_method in ("xbar_rins_rens", "fj_xbar", "agent_generated")
            ap_src = best_relaxed_solution !== nothing ? best_relaxed_solution : relaxed_solution
            final_primal_source = "best_dual+best_relaxed"
            final_primal_source_iteration = best_relaxed_solution !== nothing ?
                best_relaxed_solution_iteration : k
            final_raw_data = _attach_recovery_context!(
                copy(best_dual_raw_data), recovered_primal, recovered_primal_variables,
                best_dual, nothing)
            ap = copy(ap_src)
            ap["signals"] = aggregate_primal_signals(
                get(best_dual_raw_data, "variables", Dict{String,Float64}()),
                get(ap, "variables", Dict{String,Float64}()), discrete_names)
            final_raw_data["aggregate_primal"] = ap
        end
        end_cfg = copy(primal_cfg)
        if haskey(primal_cfg, "fj_final_timeout")
            end_cfg["fj_timeout"] = primal_cfg["fj_final_timeout"]
        end
        if haskey(primal_cfg, "xbar_final_time_limit")
            end_cfg["xbar_time_limit"] = primal_cfg["xbar_final_time_limit"]
        end
        if final_raw_data !== nothing
            final_primal_result = recover_primal(lr_model, final_raw_data;
                                                 optimizer=optimizer, primal_cfg=end_cfg)
        end
        final_primal_recovery_time_sec = time() - t_start
        if final_primal_result !== nothing && haskey(final_primal_result, "objective_value")
            final_primal_val = final_primal_result["objective_value"]
            if get(final_primal_result, "is_feasible", false) &&
               (is_min_problem ? (final_primal_val < best_primal) : (final_primal_val > best_primal))
                best_primal = final_primal_val
            end
            if get(final_primal_result, "is_feasible", false) &&
               (is_min_problem ? (final_primal_val < recovered_primal) : (final_primal_val > recovered_primal))
                recovered_primal = final_primal_val
                recovered_primal_variables = get(final_primal_result, "variables", nothing)
            end
            if verbose
                println("  [PRIMAL@END] method=$(get(final_primal_result, "method", "?")) " *
                        "source=$(final_primal_source) " *
                        "feasible=$(get(final_primal_result, "is_feasible", false)) " *
                        "obj=$(final_primal_val) best_primal=$(best_primal)")
            end
        end
    end
    println("AUTOLR_PHASE: primal_recovery_done")

    gap = nothing
    if is_min_problem
        if best_primal < Inf && best_dual > -Inf
            gap = abs(best_primal - best_dual) / max(abs(best_primal), 1e-6)
        end
    else
        if best_primal > -Inf && best_dual < Inf
            gap = abs(best_dual - best_primal) / max(abs(best_primal), 1e-6)
        end
    end

    if verbose
        println("\n" * "="^70)
        println("Optimization completed")
        println("  LR method: bundle")
        println("  Bundle model: $model_type")
        println("  Termination reason: $term_reason")
        println("  Iterations: $k")
        println("  Wall time: $(round(wall_time, digits=2))s")
        println("  Objective sense: $(is_min_problem ? "minimize" : "maximize")")
        println("  Best dual value: $(round(best_dual, digits=2))")
        primal_available = is_min_problem ? (best_primal < Inf) : (best_primal > -Inf)
        if primal_available
            println("  Best primal value: $(round(best_primal, digits=2))")
            if gap !== nothing
                println("  Gap: $(round(gap * 100, digits=2))%")
            end
        end
        println("  Center dual value: $(round(center_dual_obj, digits=2))")
        println("  Final bundle u_k: $(round(proximity_weight, sigdigits=6))")
        println("  Relaxed convexified total violation: $(round(relaxed_solution["total_relaxed_violation"], digits=6))")
        println("="^70)
    end

    final_primal_recovery = if final_primal_result === nothing
        nothing
    else
        d = Dict{String, Any}(k2 => v2 for (k2, v2) in final_primal_result if k2 != "variables")
        d["iteration_index"] = final_primal_recovery_index
        d["time_sec"] = final_primal_recovery_time_sec
        d
    end

    result = Dict(
        "status" => "ok",
        "lr_method" => "bundle",
        "objective_sense" => is_min_problem ? "Min" : "Max",
        "termination_reason" => term_reason,
        "best_dual_value" => best_dual,
        "best_primal_value" => (is_min_problem ? (best_primal < Inf) : (best_primal > -Inf)) ? best_primal : nothing,
        "recovered_best_primal" => isfinite(recovered_primal) ? recovered_primal : nothing,
        "gap" => gap,
        "last_violation" => isempty(violation_history) ? nothing : violation_history[end],
        "iters" => k,
        "wall_time_sec" => wall_time,
        "instance" => instance_path,
        "dual_history" => dual_history,
        "final_dual_variables" => center,
        "primal_history" => primal_history,
        "recovered_primal_history" => recovered_primal_history,
        "primal_recovery_history" => primal_recovery_history,
        "best_dual_history" => best_dual_history,
        "violation_history" => violation_history,
        "subproblem_time_history" => subproblem_time_history,
        "subproblem_telemetry" => finalize_subproblem_telemetry(subproblem_telemetry, lr_model),
        "dual_obj_is_bound_history" => dual_obj_is_bound_history,
        "proximity_clamp_hit" => any_proximity_clamp_hit,
        "dual_box" => dual_box_stats,
        "iter_time_history" => iter_time_history,
        "decomposition_info" => if lr_model.decomposition !== nothing && lr_model.decomposition.is_decomposed
            d = lr_model.decomposition
            Dict{String,Any}(
                "is_decomposed" => true,
                "n_blocks" => d.n_blocks,
                "n_unique_blocks" => length(d.unique_block_ids),
                "block_summary" => join(["Group(rep=$(rep)): $(length(members)) blocks" for (rep, members) in d.identical_groups], "; ")
            )
        else
            Dict{String,Any}("is_decomposed" => false, "n_blocks" => 1, "n_unique_blocks" => 1)
        end,
        "bundle" => Dict{String,Any}(
            "model" => model_type,
            "bundle_objective_history" => bundle_objective_history,
            "predicted_descent_history" => predicted_descent_history,
            "proximity_weight_history" => proximity_weight_history,
            "proximity_counter_history" => proximity_counter_history,
            "initial_proximity_weight" => initial_proximity_weight,
            "initial_proximity_weight_source" => proximity_stats,
            "final_proximity_weight" => proximity_weight,
            "step_type_history" => step_type_history,
            "best_dual_variables" => best_center,
            "best_dual_iteration" => best_dual_iteration,
            "master_status" => master_status,
            "master_time_history" => master_time_history,
            "relaxed_convexified_solution" => relaxed_solution,
            "best_relaxed_convexified_solution" => best_relaxed_solution,
            "best_relaxed_solution_iteration" => best_relaxed_solution_iteration,
            "relaxed_solution_history" => relaxed_solution_history,
            "captured_states_path" => capture_states_path,
            "n_captured_states" => length(captured_states),
            "final_primal_recovery_source" => final_primal_source,
            "final_primal_recovery_source_iteration" => final_primal_source_iteration,
            "final_primal_recovery" => final_primal_recovery,
        ),
    )
    if unbounded_variables !== nothing
        result["unbounded_variables"] = unbounded_variables
    end
    return result
end
