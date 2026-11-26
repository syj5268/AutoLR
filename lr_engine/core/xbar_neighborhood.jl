const XBAR_RENS_MINFIXINGRATE = 0.5
const XBAR_RINS_MINFIXINGRATE = 0.3
const XBAR_MINIMPROVE = 0.01
const XBAR_INTEGRALITY_TOL = 1e-5
const XBAR_FEASIBILITY_TOL = 1e-6

function xbar_rens_fixings(xbar::AbstractDict, discrete_names;
                           tol::Float64=XBAR_INTEGRALITY_TOL, binarybounds::Bool=true)
    fixed = Dict{String,Float64}()
    bounds = Dict{String,Tuple{Float64,Float64}}()
    n = 0
    for name in discrete_names
        haskey(xbar, name) || continue
        n += 1
        v = Float64(xbar[name])
        if abs(v - round(v)) <= tol
            fixed[String(name)] = floor(v + 0.5)
        elseif binarybounds
            bounds[String(name)] = (floor(v), ceil(v))
        end
    end
    return fixed, bounds, n
end

function xbar_rins_fixings(xbar::AbstractDict, incumbent::AbstractDict, discrete_names;
                           tol::Float64=XBAR_INTEGRALITY_TOL)
    fixed = Dict{String,Float64}()
    n = 0
    for name in discrete_names
        (haskey(xbar, name) && haskey(incumbent, name)) || continue
        n += 1
        a = Float64(xbar[name])
        b = round(Float64(incumbent[name]))
        abs(a - b) <= tol && (fixed[String(name)] = b)
    end
    return fixed, n
end

function xbar_cutoff(sense::Symbol, incumbent_obj, dual_bound;
                     minimprove::Float64=XBAR_MINIMPROVE, eps::Float64=1e-6)
    (incumbent_obj === nothing || !isfinite(incumbent_obj)) && return nothing
    ub = Float64(incumbent_obj)
    has_bound = dual_bound !== nothing && isfinite(dual_bound)
    if sense == :Min
        gap = has_bound ? min(ub - Float64(dual_bound), abs(ub)) : abs(ub)
        return min(ub - eps, ub - minimprove * gap)
    end
    gap = has_bound ? min(Float64(dual_bound) - ub, abs(ub)) : abs(ub)
    return max(ub + eps, ub + minimprove * gap)
end

function _xbar_submip_build(lr::LagrangianModel; optimizer, cutoff=nothing,
                            start_values=nothing, submip_params=nothing)::Dict{String,Any}
    model, _ = copy_model(lr.original.model)
    set_optimizer(model, optimizer)
    set_silent(model)
    is_gurobi = try
        occursin("gurobi", lowercase(solver_name(model)))
    catch
        false
    end
    params = submip_params === nothing ?
        (is_gurobi ? Dict{String,Any}("MIPFocus" => 1) : Dict{String,Any}()) : submip_params
    for (k, v) in params
        try
            set_attribute(model, String(k), v)
        catch e
            @warn "xbar sub-MIP: optimizer rejected parameter $k=$v ($(sprint(showerror, e)))"
        end
    end
    cutoff_mode = "none"
    if cutoff !== nothing
        if is_gurobi
            set_attribute(model, "Cutoff", Float64(cutoff))
            cutoff_mode = "solver_parameter"
        else
            obj = objective_function(model)
            if lr.original.objective_sense == :Min
                @constraint(model, obj <= cutoff)
            else
                @constraint(model, obj >= cutoff)
            end
            cutoff_mode = "constraint"
        end
    end
    vars = Dict{String,VariableRef}()
    orig = Dict{String,NTuple{3,Any}}()
    for v in all_variables(model)
        nm = name(v)
        vars[nm] = v
        orig[nm] = (is_fixed(v) ? fix_value(v) : nothing,
                    has_lower_bound(v) ? lower_bound(v) : nothing,
                    has_upper_bound(v) ? upper_bound(v) : nothing)
        if start_values !== nothing && haskey(start_values, nm)
            set_start_value(v, Float64(start_values[nm]))
        end
    end
    return Dict{String,Any}("model" => model, "vars" => vars, "orig" => orig,
                            "touched" => Set{String}(), "cutoff_mode" => cutoff_mode)
end

function _xbar_submip_set_neighbourhood!(sub::Dict{String,Any}, fixed::AbstractDict,
                                         bounds::AbstractDict)
    vars = sub["vars"]; orig = sub["orig"]
    for nm in sub["touched"]
        v = vars[nm]
        is_fixed(v) && unfix(v)
        fv, lb, ub = orig[nm]
        if fv !== nothing
            fix(v, fv; force=true)
            continue
        end
        lb === nothing ? (has_lower_bound(v) && delete_lower_bound(v)) : set_lower_bound(v, lb)
        ub === nothing ? (has_upper_bound(v) && delete_upper_bound(v)) : set_upper_bound(v, ub)
    end
    touched = Set{String}()
    for (nm, val) in fixed
        haskey(vars, nm) || continue
        fix(vars[nm], val; force=true)
        push!(touched, nm)
    end
    for (nm, (lb, ub)) in bounds
        (haskey(vars, nm) && !haskey(fixed, nm)) || continue
        _, olb, oub = orig[nm]
        olb === nothing || (lb = max(lb, olb))
        oub === nothing || (ub = min(ub, oub))
        set_lower_bound(vars[nm], lb)
        set_upper_bound(vars[nm], ub)
        push!(touched, nm)
    end
    sub["touched"] = touched
    return sub
end

function _xbar_submip_optimize!(sub::Dict{String,Any}, time_limit::Float64)::Dict{String,Any}
    model = sub["model"]
    set_time_limit_sec(model, max(time_limit, 0.01))
    t0 = time()
    optimize!(model)
    wall = time() - t0
    status = termination_status(model)
    if has_values(model) && primal_status(model) == MOI.FEASIBLE_POINT
        return Dict{String,Any}(
            "variables" => Dict{String,Float64}(name(v) => value(v) for v in all_variables(model)),
            "objective_value" => objective_value(model),
            "status" => string(status), "wall_time_sec" => wall)
    end
    return Dict{String,Any}("variables" => nothing, "objective_value" => nothing,
                            "status" => string(status), "wall_time_sec" => wall)
end

function _xbar_snap_and_validate(mi::ModelInfo, vars::AbstractDict;
                                 int_tol::Float64=XBAR_INTEGRALITY_TOL,
                                 tol::Float64=XBAR_FEASIBILITY_TOL)
    snapped = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in vars)
    int_viol = 0.0
    for nm in mi.discrete_var_names
        haskey(snapped, nm) || continue
        x = snapped[nm]; r = round(x)
        abs(x - r) <= int_tol ? (snapped[nm] = r) : (int_viol += abs(x - r))
    end
    bound_viol = 0.0
    for v in all_variables(mi.model)
        nm = name(v)
        haskey(snapped, nm) || continue
        x = snapped[nm]
        lb = is_fixed(v) ? fix_value(v) : (has_lower_bound(v) ? lower_bound(v) : (is_binary(v) ? 0.0 : -Inf))
        ub = is_fixed(v) ? fix_value(v) : (has_upper_bound(v) ? upper_bound(v) : (is_binary(v) ? 1.0 : Inf))
        viol = max(lb - x, x - ub, 0.0)
        viol > tol && (bound_viol += viol)
    end
    rows_ok, row_viol = _check_original_feasibility(mi, snapped; tol=tol)
    feasible = rows_ok && int_viol == 0.0 && bound_viol == 0.0
    return feasible, snapped, Dict{String,Any}(
        "rows" => row_viol, "integrality" => int_viol, "bounds" => bound_viol)
end

const _XBAR_LAST_NEIGHBOURHOOD = Ref{UInt64}(0)

function _recover_primal_xbar(lr::LagrangianModel, raw_data::Dict;
                              optimizer=nothing, primal_cfg=Dict{String,Any}())::Dict
    t_call = time()
    sense = lr.original.objective_sense
    result = Dict{String,Any}(
        "method" => "xbar_rins_rens", "is_feasible" => false, "is_optimal" => false,
        "objective_value" => sense == :Min ? Inf : -Inf,
        "variables" => get(raw_data, "variables", Dict{String,Float64}()))

    ap = get(raw_data, "aggregate_primal", nothing)
    xbar = ap isa AbstractDict ? get(ap, "variables", nothing) : nothing
    if !(xbar isa AbstractDict) || isempty(xbar)
        result["skipped"] = "no_aggregate_primal"
        return result
    end
    if optimizer === nothing
        result["skipped"] = "no_optimizer"
        return result
    end

    x_t = get(raw_data, "variables", Dict{String,Float64}())
    incumbent = get(raw_data, "incumbent", nothing)
    inc_vars = incumbent isa AbstractDict ? get(incumbent, "variables", nothing) : nothing
    inc_obj = incumbent isa AbstractDict ? get(incumbent, "objective_value", nothing) : nothing
    dual_bound = get(raw_data, "dual_bound", nothing)
    names = lr.original.discrete_var_names

    mode = lowercase(string(get(primal_cfg, "xbar_mode", "auto")))
    time_limit = Float64(get(primal_cfg, "xbar_time_limit",
                             get(primal_cfg, "max_runtime_sec", 5.0)))
    minimprove = Float64(get(primal_cfg, "xbar_minimprove", XBAR_MINIMPROVE))
    enforce_rate = Bool(get(primal_cfg, "xbar_enforce_minfixingrate", true))
    int_tol = Float64(get(primal_cfg, "xbar_integrality_tol", XBAR_INTEGRALITY_TOL))
    release_all_cfg = get(primal_cfg, "xbar_allow_release_all", false)
    allow_release_all = release_all_cfg == "until_incumbent" ?
        !(inc_vars isa AbstractDict) : Bool(release_all_cfg)
    enforce_rate_escalated = Bool(get(primal_cfg, "xbar_enforce_minfixingrate_on_escalation", false))
    submip_params = get(primal_cfg, "xbar_submip_params", nothing)
    use_rins = mode == "rins" || (mode == "auto" && inc_vars isa AbstractDict)
    if mode == "rins" && !(inc_vars isa AbstractDict)
        result["skipped"] = "rins_without_incumbent"
        return result
    end
    budget = get(raw_data, "time_budget_sec", nothing)
    if budget !== nothing
        margin = Float64(get(primal_cfg, "xbar_budget_margin_sec", 0.5))
        time_limit = min(time_limit, Float64(budget) - margin)
        result["time_limit_sec"] = time_limit
        if time_limit <= 0.05
            result["skipped"] = "no_time_budget"
            return result
        end
    end

    key = hash((objectid(lr), hash(xbar), inc_obj))
    if key == _XBAR_LAST_NEIGHBOURHOOD[]
        result["skipped"] = "unchanged_neighbourhood"
        return result
    end
    _XBAR_LAST_NEIGHBOURHOOD[] = key

    if use_rins
        fixed, n = xbar_rins_fixings(xbar, inc_vars, names; tol=int_tol)
        bounds = Dict{String,Tuple{Float64,Float64}}()
        minrate = Float64(get(primal_cfg, "xbar_rins_minfixingrate", XBAR_RINS_MINFIXINGRATE))
        start = inc_vars
        result["method"] = "xbar_rins"
    else
        fixed, bounds, n = xbar_rens_fixings(
            xbar, names; tol=int_tol,
            binarybounds=Bool(get(primal_cfg, "xbar_binarybounds", true)))
        minrate = Float64(get(primal_cfg, "xbar_rens_minfixingrate", XBAR_RENS_MINFIXINGRATE))
        start = x_t
        result["method"] = "xbar_rens"
    end
    rate = length(fixed) / max(n, 1)
    cutoff = xbar_cutoff(sense, inc_obj, dual_bound; minimprove=minimprove)
    result["neighbourhood"] = Dict{String,Any}(
        "n_discrete" => n, "n_fixed" => length(fixed), "fixingrate" => rate,
        "n_bounded" => length(bounds), "cutoff" => cutoff,
        "incumbent_objective" => inc_obj, "dual_bound" => dual_bound)
    if enforce_rate && rate < minrate
        result["skipped"] = "fixingrate_below_min"
        return result
    end

    disagreements = Set{String}()
    signals = ap isa AbstractDict ? get(ap, "signals", nothing) : nothing
    if signals isa AbstractDict
        for k in ("open_consensus_closed", "closed_consensus_open")
            for nm in get(signals, k, String[])
                push!(disagreements, String(nm))
            end
        end
    end
    if isempty(disagreements)
        for (nm, v) in fixed
            haskey(x_t, nm) && abs(Float64(x_t[nm]) - v) > 0.5 && push!(disagreements, nm)
        end
    end
    released = Dict{String,Float64}(p for p in fixed if !(p.first in disagreements))
    no_fix = Dict{String,Float64}()
    no_bounds = Dict{String,Tuple{Float64,Float64}}()
    levels = Tuple{String,Dict{String,Float64},Dict{String,Tuple{Float64,Float64}}}[
        ("fixed", fixed, bounds)]
    if !use_rins
        length(released) < length(fixed) && push!(levels, ("release_disagreements", released, bounds))
        allow_release_all && push!(levels, ("release_all", no_fix, no_bounds))
    end

    deadline = t_call + time_limit
    attempts = Any[]
    sub = nothing
    stop = "no_rung_tried"
    for (i, (label, fx, bd)) in enumerate(levels)
        if i > 1 && enforce_rate && enforce_rate_escalated &&
           length(fx) / max(n, 1) < minrate
            stop = "rung_below_minfixingrate"
            break
        end
        if deadline - time() <= 0.05
            stop = "budget_exhausted"
            break
        end
        if sub === nothing
            sub = _xbar_submip_build(lr; optimizer=optimizer, cutoff=cutoff,
                                     start_values=start, submip_params=submip_params)
            result["neighbourhood"]["cutoff_mode"] = sub["cutoff_mode"]
        end
        _xbar_submip_set_neighbourhood!(sub, fx, bd)
        remaining = deadline - time()
        if remaining <= 0.05
            stop = "budget_exhausted"
            break
        end
        out = _xbar_submip_optimize!(sub, remaining)
        attempt = Dict{String,Any}("level" => label, "n_fixed" => length(fx),
                                   "status" => out["status"],
                                   "wall_time_sec" => out["wall_time_sec"])
        push!(attempts, attempt)
        vars = out["variables"]
        if vars !== nothing
            feasible, snapped, violation = _xbar_snap_and_validate(lr.original, vars; int_tol=int_tol)
            attempt["validator_violation"] = sum(values(violation))
            attempt["validator_violation_detail"] = violation
            if feasible
                result["is_feasible"] = true
                result["objective_value"] = _compute_objective_from_vars(lr.original, snapped)
                result["variables"] = snapped
                result["release_level"] = label
                stop = "feasible"
                break
            end
            stop = "validator_rejected"
            break
        end
        status = out["status"]
        if use_rins
            stop = "rins_no_escalation"
            break
        elseif !(status in ("INFEASIBLE", "INFEASIBLE_OR_UNBOUNDED"))
            stop = "status_" * status
            break
        elseif cutoff !== nothing
            stop = "infeasible_under_cutoff"
            break
        end
        stop = i < length(levels) ? "escalate" :
               (allow_release_all ? "ladder_exhausted" : "release_all_disabled")
    end
    result["attempts"] = attempts
    result["ladder_stop"] = stop
    return result
end
