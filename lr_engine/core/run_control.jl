function initialize_dual_variables(n::Int, init_config::AbstractDict)
    method = lowercase(string(get(init_config, "method", "zero")))
    method == "zero" ||
        error("Unknown multiplier_init.method \"$method\": only \"zero\" is supported")
    return zeros(Float64, n)
end

function _check_time_limit(t_start, term_config::AbstractDict)
    max_time = get(term_config, "max_time_sec", nothing)
    if max_time !== nothing && (time() - t_start) >= max_time
        return true, "time_limit"
    end
    return false, ""
end

function _weak_duality_violated(is_min_problem::Bool, best_dual::Real, best_primal::Real,
                                dual_abs_gap::Real=0.0)::Bool
    tol = 1e-6 * max(1.0, abs(best_primal)) + max(Float64(dual_abs_gap), 0.0)
    return is_min_problem ? best_dual > best_primal + tol : best_dual < best_primal - tol
end

function _recovery_time_budget(t_start, term_config::AbstractDict)
    max_time = get(term_config, "max_time_sec", nothing)
    max_time === nothing && return nothing
    return Float64(max_time) - (time() - t_start)
end

function _attach_recovery_context!(raw::AbstractDict, incumbent_obj, incumbent_vars,
                                   dual_bound, budget)
    if incumbent_vars !== nothing && incumbent_obj !== nothing && isfinite(incumbent_obj)
        raw["incumbent"] = Dict{String,Any}("variables" => incumbent_vars,
                                            "objective_value" => incumbent_obj)
    end
    raw["dual_bound"] = dual_bound
    budget === nothing || (raw["time_budget_sec"] = budget)
    return raw
end

const PRIMAL_RECOVERY_RECORD_KEYS = (
    "method", "is_feasible", "objective_value", "recovery_wall_sec", "skipped",
    "release_level", "ladder_stop", "time_limit_sec", "neighbourhood", "attempts",
    "fj_xbar_stage", "fj_xbar_skipped_stage", "fj_skipped")
