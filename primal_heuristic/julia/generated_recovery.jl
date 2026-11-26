const GENERATED_RECOVERY_FUNCTION = Ref{Any}(nothing)
const GENERATED_IMPROVEMENT_FUNCTION = Ref{Any}(nothing)

function register_generated_recovery!(fn)
    fn isa Function || error("register_generated_recovery! expects a Function, got $(typeof(fn))")
    GENERATED_RECOVERY_FUNCTION[] = fn
    return nothing
end

function register_generated_improvement!(fn)
    fn isa Function || error("register_generated_improvement! expects a Function, got $(typeof(fn))")
    GENERATED_IMPROVEMENT_FUNCTION[] = fn
    return nothing
end

function clear_generated_improvement!()
    GENERATED_IMPROVEMENT_FUNCTION[] = nothing
    return nothing
end


const _AGENT_MSG_LIMIT = 4000

_truncate_text(s::AbstractString, limit::Int=_AGENT_MSG_LIMIT) =
    length(s) <= limit ? String(s) : String(first(s, limit)) * " …[truncated]"

function _safe_error_message(e)::String
    msg = try
        sprint(showerror, e)
    catch
        try
            string(typeof(e))
        catch
            "unprintable exception"
        end
    end
    return _truncate_text(msg)
end

function _safe_stacktrace(bt)::String
    txt = try
        Base.invokelatest(sprint, Base.show_backtrace, bt)
    catch
        "stacktrace unavailable"
    end
    return _truncate_text(txt, 6000)
end

function _json_sanitize(x; depth::Int=0)
    depth > 8 && return "…[max depth]"
    if x === nothing || x isa Bool || x isa String
        return x
    elseif x isa Real
        xf = Float64(x)
        return isfinite(xf) ? x : string(x)
    elseif x isa Symbol
        return string(x)
    elseif x isa AbstractDict
        out = Dict{String,Any}()
        for (k, v) in x
            length(out) >= 200 && break
            out[string(k)] = _json_sanitize(v; depth=depth + 1)
        end
        return out
    elseif x isa AbstractVector || x isa Tuple
        return Any[_json_sanitize(v; depth=depth + 1) for v in Iterators.take(x, 500)]
    else
        return _truncate_text(try string(x) catch; "unprintable" end, 500)
    end
end

function _candidate_schema_error(candidate)::Union{Nothing,String}
    candidate isa AbstractDict ||
        return "candidate must return a Dict, got $(typeof(candidate))"
    haskey(candidate, "variables") ||
        return "candidate return value has no \"variables\" key"
    vars = candidate["variables"]
    vars isa AbstractDict ||
        return "candidate[\"variables\"] must be a Dict, got $(typeof(vars))"
    if haskey(candidate, "diagnostics") && !(candidate["diagnostics"] isa AbstractDict)
        return "candidate[\"diagnostics\"] must be a Dict, got $(typeof(candidate["diagnostics"]))"
    end
    return nothing
end

function _classify_validation_failure(validation::AbstractDict)::String
    isempty(get(validation, "missing_variables", [])) || return "missing_variables"
    isempty(get(validation, "unknown_variables", [])) || return "unknown_variables"
    isempty(get(validation, "non_finite_variables", [])) || return "non_finite_value"
    isempty(get(validation, "domain_violations", [])) || return "domain_violation"
    isempty(get(validation, "bound_violations", [])) || return "bound_violation"
    get(validation, "n_violated_constraints", 0) > 0 && return "semantic_infeasibility"
    get(validation, "objective_error", nothing) === nothing || return "objective_evaluation_failure"
    return "semantic_infeasibility"
end

function _apply_snapped!(variables::AbstractDict, validation::AbstractDict)
    snapped = get(validation, "snapped_values", nothing)
    if snapped isa AbstractDict
        for (k, v) in snapped
            variables[k] = v
        end
    end
    delete!(validation, "snapped_values")
    return variables
end

function _discrete_hamming(mi::ModelInfo, a::AbstractDict, b::AbstractDict)::Int
    n = 0
    for vn in mi.discrete_var_names
        va = get(a, vn, 0.0)
        vb = get(b, vn, 0.0)
        (va isa Real && vb isa Real) || (n += 1; continue)
        abs(Float64(va) - Float64(vb)) > 0.5 && (n += 1)
    end
    return n
end

function _validated_incumbent(val_mi::ModelInfo, raw_data::AbstractDict)
    inc = get(raw_data, "incumbent", nothing)
    inc isa AbstractDict || return nothing
    vars = get(inc, "variables", nothing)
    vars isa AbstractDict || return nothing
    validation = validate_primal_candidate(val_mi, vars)
    validation["is_feasible"] === true || return nothing
    inc_vars = Dict{String,Float64}(string(k) => Float64(v) for (k, v) in vars)
    _apply_snapped!(inc_vars, validation)
    return inc_vars, Float64(validation["objective_value"])
end


function _improvement_time_limit(primal_cfg::AbstractDict)
    raw = get(primal_cfg, "improvement_max_runtime_sec",
              get(primal_cfg, "max_runtime_sec", nothing))
    raw === nothing && return nothing
    limit = try
        Float64(raw)
    catch
        return nothing
    end
    return isfinite(limit) && limit >= 0.0 ? limit : nothing
end

function _improvement_skipped(; available::Bool, reason::String,
                              failure_kind=nothing)::Dict{String,Any}
    return Dict{String,Any}(
        "available" => available,
        "attempted" => false,
        "ok" => failure_kind === nothing,
        "accepted" => false,
        "status" => "skipped",
        "reason" => reason,
        "failure_kind" => failure_kind,
        "runtime_sec" => 0.0,
        "baseline_objective" => nothing,
        "objective_value" => nothing,
        "validation" => nothing,
        "candidate_diagnostics" => Dict{String,Any}(),
    )
end

function _improvement_exception_feedback(e)::Dict{String,Any}
    return Dict{String,Any}(
        "available" => true,
        "attempted" => true,
        "ok" => false,
        "accepted" => false,
        "status" => "failed",
        "reason" => "runtime_exception",
        "failure_kind" => "runtime_exception",
        "runtime_sec" => 0.0,
        "method" => "agent_generated_improvement",
        "baseline_objective" => nothing,
        "objective_value" => nothing,
        "validation" => nothing,
        "candidate_diagnostics" => Dict{String,Any}(),
        "message" => _safe_error_message(e),
        "exception_type" => string(typeof(e)),
        "stacktrace" => _safe_stacktrace(catch_backtrace()),
    )
end

function _run_generated_improvement(
        lr::LagrangianModel, raw_data::Dict, start_variables::AbstractDict,
        baseline::Float64; start_source::String="repair",
        repair_variables=nothing, optimizer=nothing,
        primal_cfg=Dict{String,Any}(),
        validate_mi::Union{Nothing,ModelInfo}=nothing)::Dict{String,Any}
    fn = GENERATED_IMPROVEMENT_FUNCTION[]
    fn === nothing && return _improvement_skipped(
        available=false, reason="not_available")

    isfinite(baseline) || return _improvement_skipped(
        available=true, reason="repair_objective_unavailable",
        failure_kind="repair_unavailable")
    val_mi = validate_mi === nothing ? lr.original : validate_mi
    objective_sense = val_mi.objective_sense
    feedback = Dict{String,Any}(
        "available" => true,
        "attempted" => true,
        "ok" => false,
        "accepted" => false,
        "status" => "failed",
        "reason" => nothing,
        "failure_kind" => nothing,
        "runtime_sec" => 0.0,
        "method" => "agent_generated_improvement",
        "start_source" => start_source,
        "baseline_objective" => baseline,
        "objective_value" => nothing,
        "hamming_from_repair" => nothing,
        "validation" => nothing,
        "candidate_diagnostics" => Dict{String,Any}(),
    )

    feasible_solution = deepcopy(start_variables)
    improvement_raw = deepcopy(raw_data)
    improvement_cfg = deepcopy(primal_cfg)
    limit = _improvement_time_limit(improvement_cfg)
    t0 = time()
    local candidate
    try
        candidate = Base.invokelatest(fn, lr, improvement_raw, feasible_solution;
                                      optimizer=optimizer, primal_cfg=improvement_cfg)
    catch e
        feedback["runtime_sec"] = time() - t0
        feedback["failure_kind"] = "runtime_exception"
        feedback["reason"] = "exception"
        feedback["message"] = _safe_error_message(e)
        feedback["exception_type"] = string(typeof(e))
        feedback["stacktrace"] = _safe_stacktrace(catch_backtrace())
        return feedback
    end
    elapsed = time() - t0
    feedback["runtime_sec"] = elapsed

    if limit !== nothing && elapsed > limit
        feedback["failure_kind"] = "timeout"
        feedback["reason"] = "postcall_timeout"
        feedback["message"] = "improvement call took " *
                               "$(round(elapsed, digits=3))s > limit $(limit)s"
        return feedback
    end

    schema_err = _candidate_schema_error(candidate)
    if schema_err !== nothing
        feedback["failure_kind"] = "invalid_return_schema"
        feedback["reason"] = "invalid_return_schema"
        feedback["message"] = schema_err
        return feedback
    end
    feedback["candidate_diagnostics"] = _json_sanitize(
        get(candidate, "diagnostics", Dict{String,Any}()))
    feedback["method"] = string(get(candidate, "method",
                                      "agent_generated_improvement"))

    candidate_variables = deepcopy(candidate["variables"])
    validation = validate_primal_candidate(val_mi, candidate_variables)
    _apply_snapped!(candidate_variables, validation)
    feedback["validation"] = validation
    repair_variables isa AbstractDict && (feedback["hamming_from_repair"] =
        _discrete_hamming(val_mi, candidate_variables, repair_variables))
    if validation["is_feasible"] !== true
        feedback["failure_kind"] = _classify_validation_failure(validation)
        feedback["reason"] = "candidate_infeasible"
        feedback["message"] = "deterministic validator rejected improvement " *
                               "candidate (total_violation=$(validation["total_violation"]))"
        return feedback
    end

    candidate_objective = Float64(validation["objective_value"])
    feedback["objective_value"] = candidate_objective
    strictly_better = objective_sense == :Min ? candidate_objective < baseline :
                                                candidate_objective > baseline
    if strictly_better
        feedback["ok"] = true
        feedback["accepted"] = true
        feedback["status"] = "accepted"
        feedback["reason"] = "strictly_better"
        feedback["variables"] = candidate_variables
    else
        feedback["ok"] = true
        feedback["accepted"] = false
        feedback["status"] = "rejected"
        feedback["reason"] = "no_improvement"
    end
    return feedback
end

const _LR_BLIND_KEYS = ("incumbent", "iteration")

_lr_blind_view(raw_data::AbstractDict) = Dict{String,Any}(
    string(k) => v for (k, v) in raw_data if string(k) in _LR_BLIND_KEYS)

const _HARNESS_ONLY_KEYS = ("dual_bound", "subgradient")

function _lr_program_view(raw_data::AbstractDict)::Dict{String,Any}
    view = Dict{String,Any}(string(k) => v for (k, v) in raw_data
                            if !(string(k) in _HARNESS_ONLY_KEYS))
    ap = get(view, "aggregate_primal", nothing)
    if ap isa AbstractDict
        view["aggregate_primal"] = Dict{String,Any}(
            string(k) => v for (k, v) in ap if string(k) != "signals")
    end
    return view
end

function run_generated_candidate(lr::LagrangianModel, raw_data::Dict;
                                 optimizer=nothing,
                                 primal_cfg=Dict{String,Any}(),
                                 validate_mi::Union{Nothing,ModelInfo}=nothing,
                                 lr_blind::Bool=false,
                                 harness_inputs::Bool=false,
                                 call_cap_sec::Union{Nothing,Float64}=nothing
                                 )::Dict{String,Any}
    candidate_data = lr_blind ? _lr_blind_view(raw_data) :
                     harness_inputs ? raw_data : _lr_program_view(raw_data)
    out = Dict{String,Any}(
        "ok" => false,
        "stage" => "call",
        "failure_kind" => nothing,
        "runtime_sec" => 0.0,
        "repair_runtime_sec" => 0.0,
        "improvement_runtime_sec" => 0.0,
        "validation" => nothing,
        "improvement" => _improvement_skipped(
            available=false, reason="repair_not_available"),
        "improvement_start_source" => nothing,
        "improvement_objective_raw" => nothing,
        "improvement_accepted" => false,
        "hamming_from_repair" => nothing,
        "method" => "agent_generated",
        "diagnostics" => Dict{String,Any}(),
        "exception_type" => nothing,
        "message" => nothing,
        "stacktrace" => nothing,
    )

    fn = GENERATED_RECOVERY_FUNCTION[]
    if fn === nothing
        out["failure_kind"] = "runtime_exception"
        out["message"] = "no generated recovery function registered " *
                         "(call register_generated_recovery! first)"
        return out
    end

    val_mi = validate_mi === nothing ? lr.original : validate_mi

    repair_variables = nothing
    local candidate
    repair_cfg = deepcopy(primal_cfg)
    repair_input = deepcopy(candidate_data)
    t0 = time()
    call_ok = try
        candidate = Base.invokelatest(fn, lr, repair_input;
                                      optimizer=optimizer, primal_cfg=repair_cfg)
        true
    catch e
        out["failure_kind"] = "runtime_exception"
        out["exception_type"] = string(typeof(e))
        out["message"] = _safe_error_message(e)
        out["stacktrace"] = _safe_stacktrace(catch_backtrace())
        false
    end
    out["repair_runtime_sec"] = time() - t0
    out["runtime_sec"] = out["repair_runtime_sec"]

    schema_err = call_ok ? _candidate_schema_error(candidate) : nothing
    if schema_err !== nothing
        out["stage"] = "schema"
        out["failure_kind"] = "invalid_return_schema"
        out["message"] = schema_err
    elseif call_ok
        out["method"] = string(get(candidate, "method", "agent_generated"))
        out["diagnostics"] = _json_sanitize(get(candidate, "diagnostics", Dict{String,Any}()))
        repair_variables = deepcopy(candidate["variables"])
        validation = validate_primal_candidate(val_mi, repair_variables)
        _apply_snapped!(repair_variables, validation)
        out["variables"] = repair_variables
        out["stage"] = "validation"
        out["validation"] = validation

        if validation["is_feasible"] === true
            out["ok"] = true
            out["repair_variables"] = repair_variables
        else
            out["failure_kind"] = _classify_validation_failure(validation)
            out["message"] = "deterministic validator rejected candidate " *
                             "(total_violation=$(validation["total_violation"]))"
        end
    end

    repair_ok = out["ok"] === true
    start_vars, start_obj, start_source = nothing, NaN, "repair"
    if repair_ok
        start_vars = repair_variables
        start_obj = Float64(out["validation"]["objective_value"])
    end
    incumbent = _validated_incumbent(val_mi, raw_data)
    if incumbent !== nothing
        inc_vars, inc_obj = incumbent
        inc_better = start_vars === nothing ||
                     (val_mi.objective_sense == :Min ? inc_obj < start_obj :
                                                       inc_obj > start_obj)
        if inc_better
            start_vars, start_obj, start_source = inc_vars, inc_obj, "incumbent"
        end
    end
    start_vars === nothing && return out

    improvement_cfg = primal_cfg
    if call_cap_sec !== nothing
        left = call_cap_sec - Float64(out["repair_runtime_sec"])
        if left <= 0.0
            out["improvement"] = _improvement_skipped(
                available=GENERATED_IMPROVEMENT_FUNCTION[] !== nothing,
                reason="no_time_left")
            return out
        end
        improvement_cfg = Dict{String,Any}(string(k) => v for (k, v) in primal_cfg)
        improvement_cfg["max_runtime_sec"] = left
        improvement_cfg["improvement_max_runtime_sec"] = left
    end

    improvement = try
        _run_generated_improvement(
            lr, candidate_data, start_vars, start_obj;
            start_source=start_source,
            repair_variables=repair_variables isa AbstractDict ?
                             repair_variables : nothing,
            optimizer=optimizer, primal_cfg=improvement_cfg, validate_mi=validate_mi)
    catch e
        _improvement_exception_feedback(e)
    end
    out["improvement"] = improvement
    out["improvement_runtime_sec"] = Float64(
        get(improvement, "runtime_sec", 0.0))
    if get(improvement, "attempted", false) === true
        out["improvement_start_source"] = start_source
    end
    out["improvement_objective_raw"] = get(improvement, "objective_value", nothing)
    out["hamming_from_repair"] = get(improvement, "hamming_from_repair", nothing)
    accepted = get(improvement, "accepted", false) === true &&
               haskey(improvement, "variables")
    out["improvement_accepted"] = accepted
    if accepted
        if repair_ok
            out["variables"] = improvement["variables"]
            out["validation"] = improvement["validation"]
        else
            out["improvement_variables"] = improvement["variables"]
            out["improvement_validation"] = improvement["validation"]
        end
        delete!(improvement, "variables")
    end
    out["runtime_sec"] = time() - t0
    return out
end


function _recover_primal_agent_generated(lr::LagrangianModel, raw_data::Dict;
                                         optimizer=nothing,
                                         primal_cfg=Dict{String,Any}())::Dict
    rd = Dict{String,Any}(string(k) => v for (k, v) in raw_data)
    get!(rd, "variables", Dict{String,Float64}())
    get!(rd, "solver_status", "UNKNOWN")
    get!(rd, "objective_value", NaN)
    get!(rd, "subgradient", zeros(Float64, lr.n_dual))
    get!(rd, "dual_variables", zeros(Float64, lr.n_dual))
    get!(rd, "iteration", 0)

    cfg = Dict{String,Any}(string(k) => v for (k, v) in primal_cfg)
    blind = pop!(cfg, "lr_blind", false) === true
    run = run_generated_candidate(lr, rd; optimizer=optimizer, primal_cfg=cfg,
                                  lr_blind=blind)
    validation = run["validation"]
    is_feasible = run["ok"] === true
    if !is_feasible && haskey(run, "improvement_variables")
        validation = run["improvement_validation"]
        is_feasible = true
    end
    sense_inf = lr.original.objective_sense == :Min ? Inf : -Inf

    gap = Inf
    obj = sense_inf
    if validation !== nothing
        tv = validation["total_violation"]
        gap = tv isa Real ? Float64(tv) : Inf
        if is_feasible
            obj = Float64(validation["objective_value"])
            gap = 0.0
        end
    end

    variables = haskey(run, "improvement_variables") ? run["improvement_variables"] :
                haskey(run, "variables") ? run["variables"] :
                get(raw_data, "variables", Dict{String,Float64}())

    diagnostics = Dict{String,Any}(
        "validation" => validation === nothing ? nothing : _json_sanitize(validation),
        "stage" => run["stage"],
        "failure_kind" => run["failure_kind"],
        "candidate_runtime_sec" => run["runtime_sec"],
        "repair_runtime_sec" => run["repair_runtime_sec"],
        "improvement_runtime_sec" => run["improvement_runtime_sec"],
        "improvement" => _json_sanitize(run["improvement"]),
    )
    if run["diagnostics"] isa AbstractDict && !isempty(run["diagnostics"])
        diagnostics = merge(Dict{String,Any}(run["diagnostics"]), diagnostics)
    end

    return Dict{String,Any}(
        "method" => run["method"],
        "solver_status" => get(raw_data, "solver_status", "UNKNOWN"),
        "is_feasible" => is_feasible,
        "feasibility_gap" => gap,
        "objective_value" => obj,
        "is_optimal" => false,
        "variables" => variables,
        "diagnostics" => diagnostics,
    )
end
