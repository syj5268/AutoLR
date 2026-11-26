import Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "..", "..", "lr_engine")); io=devnull)

using JSON
using JuMP
using Gurobi
using SHA

const _LR_DIR = normpath(joinpath(@__DIR__, "..", "..", "lr_engine"))

using HiGHS
include(joinpath(_LR_DIR, "core", "types.jl"))
include(joinpath(_LR_DIR, "core", "constraint_utils.jl"))
include(joinpath(_LR_DIR, "core", "subproblem_identity.jl"))
include(joinpath(_LR_DIR, "core", "subproblem_telemetry.jl"))
include(joinpath(_LR_DIR, "core", "model.jl"))
include(joinpath(_LR_DIR, "core", "xbar_neighborhood.jl"))
include(joinpath(_LR_DIR, "core", "relaxation_analysis.jl"))
include(joinpath(_LR_DIR, "core", "paper_registry.jl"))
include(joinpath(_LR_DIR, "feasibility_jump", "FeasibilityJump.jl"))
include(joinpath(@__DIR__, "candidate_validation.jl"))
include(joinpath(@__DIR__, "generated_recovery.jl"))


const _OUT_STRING_LIMIT = 8000

function _output_sanitize(x; depth::Int=0)
    depth > 12 && return "…[max depth]"
    if x === nothing || x isa Bool
        return x
    elseif x isa String
        return length(x) <= _OUT_STRING_LIMIT ? x :
               String(first(x, _OUT_STRING_LIMIT)) * " …[truncated]"
    elseif x isa Real
        xf = Float64(x)
        return isfinite(xf) ? x : string(xf)
    elseif x isa Symbol
        return string(x)
    elseif x isa AbstractDict
        return Dict{String,Any}(string(k) => _output_sanitize(v; depth=depth + 1)
                                for (k, v) in x)
    elseif x isa AbstractVector || x isa Tuple
        return Any[_output_sanitize(v; depth=depth + 1) for v in x]
    else
        return _truncate_text(try string(x) catch; "unprintable" end, 500)
    end
end

function _write_output(output_path::String, result::Dict{String,Any})
    mkpath(dirname(abspath(output_path)))
    tmp = output_path * ".tmp"
    open(tmp, "w") do io
        JSON.print(io, _output_sanitize(result), 2)
    end
    mv(tmp, output_path; force=true)
    return nothing
end

function _optional_path(cfg::AbstractDict, key::String)
    value = get(cfg, key, nothing)
    value === nothing && return nothing
    path = String(value)
    isempty(strip(path)) && return nothing
    return path
end

function _read_json_object(path::String)::Dict{String,Any}
    isfile(path) || error("state file not found: $path")
    parsed = JSON.parsefile(path; dicttype=Dict{String,Any})
    parsed isa AbstractDict || error("state file must contain a JSON object: $path")
    return Dict{String,Any}(string(k) => v for (k, v) in parsed)
end

function _state_float(value, field::String)::Float64
    if value isa Real
        return Float64(value)
    elseif value isa String
        lowered = lowercase(strip(value))
        lowered == "inf" && return Inf
        lowered == "+inf" && return Inf
        lowered == "-inf" && return -Inf
        lowered == "nan" && return NaN
    end
    error("state field '$field' must be numeric, got $(typeof(value))")
end

function _state_float_vector(value, field::String)::Vector{Float64}
    value isa AbstractVector ||
        error("state field '$field' must be an array, got $(typeof(value))")
    return [_state_float(v, "$field[$i]") for (i, v) in enumerate(value)]
end

function _state_float_dict(value, field::String)::Dict{String,Float64}
    value isa AbstractDict ||
        error("state field '$field' must be an object, got $(typeof(value))")
    return Dict{String,Float64}(
        string(k) => _state_float(v, "$field.$(string(k))") for (k, v) in value)
end

function _state_iteration(value, field::String)::Int
    iv = _state_float(value, field)
    isfinite(iv) && iv == round(iv) ||
        error("state field '$field' must be a finite integer, got $value")
    return Int(round(iv))
end

function _normalize_replay_state(raw_state, index::Int)::Dict{String,Any}
    raw_state isa AbstractDict ||
        error("replay state $index must be a JSON object")
    state = Dict{String,Any}(string(k) => v for (k, v) in raw_state)
    for key in ("variables", "dual_variables", "subgradient",
                "iteration", "objective_value", "solver_status")
        haskey(state, key) ||
            error("replay state $index is missing '$key'")
    end
    state["variables"] = _state_float_dict(state["variables"],
                                            "states[$index].variables")
    state["dual_variables"] = _state_float_vector(
        state["dual_variables"], "states[$index].dual_variables")
    state["subgradient"] = _state_float_vector(
        state["subgradient"], "states[$index].subgradient")
    state["iteration"] = _state_iteration(state["iteration"],
                                            "states[$index].iteration")
    state["objective_value"] = _state_float(
        state["objective_value"], "states[$index].objective_value")
    state["solver_status"] = String(state["solver_status"])
    if haskey(state, "aggregate_primal")
        state["aggregate_primal"] = _normalize_aggregate_primal(
            state["aggregate_primal"], index)
    end
    if haskey(state, "iterates")
        state["iterates"] = _normalize_iterates(state["iterates"], index)
    end
    return state
end

function _normalize_iterates(raw, index::Int)::Vector{Dict{String,Any}}
    raw isa AbstractVector ||
        error("replay state $index iterates must be a JSON array")
    out = Vector{Dict{String,Any}}(undef, length(raw))
    for (j, item) in enumerate(raw)
        item isa AbstractDict ||
            error("replay state $index iterates[$j] must be a JSON object")
        it = Dict{String,Any}(string(k) => v for (k, v) in item)
        field = "states[$index].iterates[$j]"
        it["iteration"] = _state_iteration(get(it, "iteration", nothing), "$field.iteration")
        it["lagrangian_value"] = _state_float(get(it, "lagrangian_value", NaN),
                                              "$field.lagrangian_value")
        it["variables"] = _state_float_dict(get(it, "variables", Dict()), "$field.variables")
        it["dual_index"] = Int[Int(x) for x in get(it, "dual_index", Any[])]
        it["dual_value"] = _state_float_vector(get(it, "dual_value", Any[]),
                                               "$field.dual_value")
        length(it["dual_index"]) == length(it["dual_value"]) ||
            error("$field: dual_index and dual_value differ in length")
        out[j] = it
    end
    return out
end

function _normalize_aggregate_primal(raw, index::Int)::Dict{String,Any}
    raw isa AbstractDict ||
        error("replay state $index aggregate_primal must be a JSON object")
    out = Dict{String,Any}(string(k) => v for (k, v) in raw)
    haskey(out, "variables") ||
        error("replay state $index aggregate_primal is missing 'variables'")
    out["variables"] = _state_float_dict(
        out["variables"], "states[$index].aggregate_primal.variables")
    if haskey(out, "relaxed_violation")
        out["relaxed_violation"] = _state_float_vector(
            out["relaxed_violation"],
            "states[$index].aggregate_primal.relaxed_violation")
    end
    for key in ("total_relaxed_violation", "objective_estimate")
        if haskey(out, key) && out[key] !== nothing
            out[key] = _state_float(
                out[key], "states[$index].aggregate_primal.$key")
        end
    end
    if haskey(out, "signals") && out["signals"] isa AbstractDict
        sig = Dict{String,Any}(string(k) => v for (k, v) in out["signals"])
        for key in ("open_consensus_closed", "closed_consensus_open", "fractional")
            haskey(sig, key) && (sig[key] = String[string(x) for x in sig[key]])
        end
        for key in ("integral_share", "agreement_share_on_integral")
            haskey(sig, key) && (sig[key] = Float64(sig[key]))
        end
        out["signals"] = sig
    end
    return out
end

function _load_replay_states(path::String, expected_count::Int)::Vector{Dict{String,Any}}
    payload = _read_json_object(path)
    haskey(payload, "states") || error("replay state file has no 'states' array")
    raw_states = payload["states"]
    raw_states isa AbstractVector ||
        error("replay state file 'states' must be an array")
    length(raw_states) == expected_count ||
        error("replay state count $(length(raw_states)) does not match " *
              "config iterations $expected_count")
    return [_normalize_replay_state(raw_states[i], i)
            for i in eachindex(raw_states)]
end

function _improvement_entry_facts!(entry::Dict{String,Any}, run::AbstractDict)
    entry["improvement_start_source"] = get(run, "improvement_start_source", nothing)
    entry["improvement_objective_raw"] = get(run, "improvement_objective_raw", nothing)
    entry["improvement_accepted"] = get(run, "improvement_accepted", false) === true
    entry["hamming_from_repair"] = get(run, "hamming_from_repair", nothing)
    return entry
end

_lr_blind(cfg::AbstractDict)::Bool = get(cfg, "lr_blind", false) === true

function _replay_total_budget(cfg::AbstractDict)::Float64
    raw = get(cfg, "replay_total_budget_sec", nothing)
    raw isa Real || error("replay_total_budget_sec must be a number, got $(repr(raw))")
    budget = Float64(raw)
    isfinite(budget) && budget > 0.0 ||
        error("replay_total_budget_sec must be finite and > 0, got $budget")
    return budget
end

_candidate_optimizer(cfg::AbstractDict)::Bool =
    get(cfg, "candidate_optimizer", false) === true

function _budget_row(k::Int, dual_obj::Float64, status::String,
                     cumulative::Float64, message::String)::Dict{String,Any}
    return Dict{String,Any}(
        "iteration" => k,
        "ok" => nothing,
        "status" => status,
        "stage" => "budget",
        "failure_kind" => nothing,
        "runtime_sec" => 0.0,
        "repair_runtime_sec" => 0.0,
        "improvement_runtime_sec" => 0.0,
        "call_recovery_sec" => 0.0,
        "cumulative_recovery_sec" => cumulative,
        "improvement" => nothing,
        "dual_objective" => dual_obj,
        "method" => nothing,
        "message" => message,
        "exception_type" => nothing,
        "stacktrace" => nothing,
        "candidate_diagnostics" => Dict{String,Any}(),
        "validation" => nothing,
        "objective_value" => nothing,
    )
end

function _trim_validation(validation; max_items::Int=50)
    validation isa AbstractDict || return validation
    out = Dict{String,Any}(string(k) => v for (k, v) in validation)
    for key in ("missing_variables", "unknown_variables", "non_finite_variables",
                "domain_violations", "bound_violations", "violated_constraints")
        if haskey(out, key) && out[key] isa AbstractVector && length(out[key]) > max_items
            out[key * "_total"] = length(out[key])
            out[key] = out[key][1:max_items]
        end
    end
    return out
end


function _timed_is_better(candidate::Float64, incumbent::Float64,
                           objective_sense::Symbol)::Bool
    isfinite(candidate) || return false
    isfinite(incumbent) || return true
    return objective_sense == :Min ? candidate < incumbent : candidate > incumbent
end

const REQUIRED_FUNCTION_NAME = "generated_primal_recovery"
const OPTIONAL_IMPROVEMENT_FUNCTION_NAME = "generated_primal_improvement"

function _has_parse_error(ex)::Bool
    ex isa Expr || return false
    (ex.head == :error || ex.head == :incomplete) && return true
    return any(_has_parse_error, ex.args)
end

function _function_def_name(ex::Expr)
    sig = ex.args[1]
    while sig isa Expr
        if sig.head == :call
            sig = sig.args[1]
        elseif sig.head in (:where, :(::))
            sig = sig.args[1]
        else
            return nothing
        end
    end
    return sig isa Symbol ? sig : nothing
end

function _unwrap_doc(item)
    if item isa Expr && item.head == :macrocall && length(item.args) >= 4 &&
       ((item.args[1] isa GlobalRef && item.args[1].name == Symbol("@doc")) ||
        item.args[1] == Symbol("@doc") ||
        item.args[1] == GlobalRef(Core, Symbol("@doc")))
        return item.args[end]
    end
    return item
end

function _check_toplevel_structure(parsed::Expr)::Tuple{Bool,String}
    fnames = String[]
    for raw_item in parsed.args
        raw_item isa LineNumberNode && continue
        item = _unwrap_doc(raw_item)
        if item isa Expr && item.head == :function
            nm = _function_def_name(item)
            push!(fnames, nm === nothing ? "<anonymous>" : string(nm))
        elseif item isa Expr && item.head == :(=) &&
               item.args[1] isa Expr && item.args[1].head in (:call, :where)
            nm = _function_def_name(item)
            push!(fnames, nm === nothing ? "<anonymous>" : string(nm))
        else
            desc = _truncate_text(string(item), 200)
            return false, "top-level statement other than a function definition found: $desc"
        end
    end
    allowed = (REQUIRED_FUNCTION_NAME, OPTIONAL_IMPROVEMENT_FUNCTION_NAME)
    unknown = [name for name in fnames if !(name in allowed)]
    isempty(unknown) || return false,
        "top-level function name(s) not allowed: " * join(unknown, ", ")
    n_recovery = count(==(REQUIRED_FUNCTION_NAME), fnames)
    n_improvement = count(==(OPTIONAL_IMPROVEMENT_FUNCTION_NAME), fnames)
    n_recovery == 1 || return false,
        "expected exactly one top-level $(REQUIRED_FUNCTION_NAME), found $n_recovery"
    n_improvement <= 1 || return false,
        "expected at most one top-level $(OPTIONAL_IMPROVEMENT_FUNCTION_NAME), " *
        "found $n_improvement"
    return true, ""
end


function _make_optimizer(solver::String)
    s = lowercase(solver)
    if s == "gurobi"
        return optimizer_with_attributes(Gurobi.Optimizer,
                                         "OutputFlag" => 0, "Threads" => 1)
    elseif s in ("highs", "")
        return optimizer_with_attributes(HiGHS.Optimizer,
                                         "output_flag" => false,
                                         "random_seed" => 0,
                                         "threads" => 1)
    else
        error("Unsupported smoke solver '$solver' (highs|gurobi)")
    end
end

function _build_model_info(cfg::Dict{String,Any}, optimizer)
    paper_id = String(cfg["paper_id"])
    npz_path = String(cfg["instance_path"])
    model_jl = String(cfg["model_jl_path"])

    isfile(npz_path) || error("instance NPZ not found: $npz_path")
    isfile(model_jl) || error("model builder file not found: $model_jl")

    Base.include(Main, abspath(model_jl))

    haskey(PAPER_REGISTRY, paper_id) ||
        error("paper_id '$paper_id' not registered after including $model_jl. " *
              "Registered: $(join(sort(collect(keys(PAPER_REGISTRY))), ", "))")

    model, groups = Base.invokelatest(build_paper_model, paper_id, npz_path;
                                      name_constraints=true, optimizer=optimizer)
    mi = analyze_model(model; filepath=npz_path)
    return mi, groups
end

function _groups_summary(groups)::Dict{String,Any}
    return Dict{String,Any}(string(k) => length(v) for (k, v) in groups)
end

function _resolve_relax_keys(groups, raw_keys)::Vector{Symbol}
    available = Set(string(k) for k in keys(groups))
    resolved = Symbol[]
    missing = String[]
    for rk in raw_keys
        ks = string(rk)
        if ks in available
            push!(resolved, Symbol(ks))
        else
            push!(missing, ks)
        end
    end
    if !isempty(missing)
        error("relaxation group key(s) not found in model builder groups: " *
              join(missing, ", ") * ". Available: " *
              join(sort(collect(available)), ", "))
    end
    isempty(resolved) && error("relax_group_keys is empty")
    return resolved
end

function _setup_lr(cfg::Dict{String,Any})
    optimizer = _make_optimizer(String(get(cfg, "solver", "highs")))
    mi, groups = _build_model_info(cfg, optimizer)
    relax_syms = _resolve_relax_keys(groups, get(cfg, "relax_group_keys", Any[]))
    relax_config = RelaxByGroups(relax_syms, groups)
    lr_model = setup_lagrangian(mi, relax_config; optimizer=optimizer)
    lr_model.n_dual > 0 || error("relaxation produced 0 dual variables")
    return lr_model, mi, groups, relax_syms
end

function _best_primal_bound(previous::Float64, current::Float64,
                            objective_sense::Symbol)::Float64
    return objective_sense == :Min ? min(previous, current) :
           max(previous, current)
end

function _best_dual_bound(previous::Float64, current::Float64,
                          objective_sense::Symbol)::Float64
    return objective_sense == :Min ? max(previous, current) :
           min(previous, current)
end

function _relative_bound_gap(best_primal::Float64,
                             best_dual::Float64)::Union{Nothing,Float64}
    (isfinite(best_primal) && isfinite(best_dual)) || return nothing
    return abs(best_primal - best_dual) / max(abs(best_primal), 1.0e-12)
end


function run_probe(cfg::Dict{String,Any})::Dict{String,Any}
    t0 = time()
    optimizer = _make_optimizer(String(get(cfg, "solver", "highs")))
    mi, groups = _build_model_info(cfg, optimizer)
    return Dict{String,Any}(
        "status" => "ok",
        "mode" => "probe",
        "paper_id" => String(cfg["paper_id"]),
        "instance_path" => String(cfg["instance_path"]),
        "groups" => _groups_summary(groups),
        "group_keys" => sort([string(k) for k in keys(groups)]),
        "n_variables" => length(mi.all_variables),
        "n_binary" => mi.binary_count,
        "n_integer" => mi.integer_count,
        "n_continuous" => mi.continuous_count,
        "n_free" => mi.free_count,
        "n_fixed" => mi.fixed_count,
        "n_constraints" => length(mi.constraint_data),
        "objective_sense" => string(mi.objective_sense),
        "variable_name_sample" => mi.variable_names[1:min(20, end)],
        "build_time_sec" => time() - t0,
    )
end


const _EVIDENCE_TOL = 1e-6
const _EVIDENCE_TOP_CHANGES = 15

function _evidence_mult_stats(v::Vector{Float64})
    all(iszero, v) && return "all zero"
    return Dict{String,Any}(
        "n_nonzero" => count(x -> abs(x) > 0.0, v),
        "min" => minimum(v),
        "max" => maximum(v),
        "mean" => sum(v) / length(v),
    )
end

const _EVIDENCE_TOP_ROWS = 5

function _evidence_viol_by_group(subgrad::Vector{Float64},
                                 relaxed_data::Vector{ConstraintData},
                                 name_to_group::Dict{String,String},
                                 group_keys::Vector{String})
    acc = Dict{String,Dict{String,Any}}(
        gk => Dict{String,Any}("n_violated" => 0, "total" => 0.0)
        for gk in group_keys)
    rows = Dict{String,Vector{Tuple{Float64,String,String}}}(
        gk => Tuple{Float64,String,String}[] for gk in group_keys)
    for i in eachindex(subgrad)
        i <= length(relaxed_data) || continue
        cd = relaxed_data[i]
        g = subgrad[i]
        viol = cd.sense == :leq ? max(0.0, g) :
               cd.sense == :geq ? max(0.0, -g) : abs(g)
        viol > _EVIDENCE_TOL || continue
        gk = get(name_to_group, cd.name, nothing)
        gk === nothing && continue
        acc[gk]["n_violated"] += 1
        acc[gk]["total"] += viol
        push!(rows[gk], (viol, cd.name, string(cd.sense)))
    end
    for gk in group_keys
        entries = rows[gk]
        n = length(entries)
        acc[gk]["max"] = n == 0 ? 0.0 : maximum(t -> t[1], entries)
        acc[gk]["mean"] = n == 0 ? 0.0 : acc[gk]["total"] / n
        sort!(entries, by = t -> (-t[1], t[2]))
        acc[gk]["top_rows"] = [
            Dict{String,Any}("name" => t[2], "sense" => t[3], "violation" => t[1])
            for t in entries[1:min(_EVIDENCE_TOP_ROWS, n)]]
    end
    return acc
end

function _evidence_solution_change(varnames::Vector{String},
                                   vars1::AbstractDict, varsK::AbstractDict)
    changed = Tuple{Float64,String,Float64,Float64}[]
    for vn in varnames
        v1 = Float64(get(vars1, vn, 0.0))
        vK = Float64(get(varsK, vn, 0.0))
        d = abs(v1 - vK)
        d > _EVIDENCE_TOL && push!(changed, (d, vn, v1, vK))
    end
    sort!(changed, by = t -> (-t[1], t[2]))
    top = [Dict{String,Any}("name" => t[2], "iter_1" => t[3], "iter_K" => t[4])
           for t in changed[1:min(_EVIDENCE_TOP_CHANGES, end)]]
    return Dict{String,Any}(
        "n_variables" => length(varnames),
        "n_changed" => length(changed),
        "top_changes" => top,
    )
end

function _evidence_error(phase::String, message::String; stacktrace=nothing)
    out = Dict{String,Any}(
        "status" => "error",
        "mode" => "evidence_from_states",
        "phase" => phase,
        "message" => message,
    )
    stacktrace === nothing || (out["stacktrace"] = stacktrace)
    return out
end

function run_evidence_from_states(cfg::Dict{String,Any})::Dict{String,Any}
    t0 = time()
    path = get(cfg, "replay_states_path", nothing)
    path === nothing &&
        return _evidence_error("config", "replay_states_path is required")

    local lr_model, mi, groups, relax_syms
    try
        lr_model, mi, groups, relax_syms = _setup_lr(cfg)
    catch e
        return _evidence_error("setup", _safe_error_message(e);
                               stacktrace=_safe_stacktrace(catch_backtrace()))
    end

    local states
    try
        payload = _read_json_object(String(path))
        haskey(payload, "states") || error("state file has no 'states' array")
        raw = payload["states"]
        (raw isa AbstractVector && !isempty(raw)) ||
            error("state file 'states' must be a non-empty array")
        states = [_normalize_replay_state(raw[i], i) for i in eachindex(raw)]
    catch e
        return _evidence_error("states", _safe_error_message(e);
                               stacktrace=_safe_stacktrace(catch_backtrace()))
    end
    K = length(states)
    for st in states
        length(st["dual_variables"]) == lr_model.n_dual ||
            return _evidence_error("states",
                "state dual length $(length(st["dual_variables"])) does not " *
                "match model n_dual $(lr_model.n_dual)")
    end

    group_keys = sort([string(s) for s in relax_syms])
    name_to_group = Dict{String,String}()
    for s in relax_syms
        for cref in groups[s]
            name_to_group[name(cref)] = string(s)
        end
    end

    first, last = states[1], states[end]
    trajectory = Float64[Float64(st["objective_value"]) for st in states]
    v1 = _evidence_viol_by_group(first["subgradient"], lr_model.relaxed_data,
                                 name_to_group, group_keys)
    vK = _evidence_viol_by_group(last["subgradient"], lr_model.relaxed_data,
                                 name_to_group, group_keys)
    evidence = Dict{String,Any}(
        "iterations_run" => K,
        "source" => "replayed_states",
        "state_iterations" => [Int(st["iteration"]) for st in states],
        "dual_objective_trajectory" => trajectory,
        "multipliers" => Dict{String,Any}(
            "n_dual" => lr_model.n_dual,
            "iter_1" => _evidence_mult_stats(first["dual_variables"]),
            "iter_K" => _evidence_mult_stats(last["dual_variables"])),
        "violation_by_group" => Dict{String,Any}(
            gk => Dict{String,Any}("iter_1" => v1[gk], "iter_K" => vK[gk])
            for gk in group_keys),
        "solution_change" => _evidence_solution_change(
            mi.variable_names, first["variables"], last["variables"]),
    )
    n_with_aggregate = count(st -> haskey(st, "aggregate_primal"), states)
    evidence["aggregate_primal_states"] = n_with_aggregate
    function _signals_of(st)
        haskey(st, "aggregate_primal") || return nothing
        ap = st["aggregate_primal"]
        sig = get(ap, "signals", nothing)
        sig === nothing && (sig = aggregate_primal_signals(
            st["variables"], ap["variables"], mi.discrete_var_names))
        return Dict{String,Any}(k => sig[k] for k in
            ("n_discrete", "integral_share", "agreement_share_on_integral",
             "n_open_consensus_closed", "n_closed_consensus_open", "n_fractional")
            if haskey(sig, k))
    end
    s1 = _signals_of(first); sK = _signals_of(last)
    if s1 !== nothing || sK !== nothing
        evidence["aggregate_primal_summary"] = Dict{String,Any}(
            "iter_1" => s1, "iter_K" => sK,
            "meaning" => "integral_share: fraction of discrete coordinates where the aggregate primal is integral; agreement_share_on_integral: fraction of those matching the LR state; open_consensus_closed: LR state has 1 where the aggregate primal is ~0; closed_consensus_open: the reverse.")
    end
    return Dict{String,Any}(
        "status" => "ok",
        "mode" => "evidence_from_states",
        "evidence" => evidence,
        "setup" => Dict{String,Any}(
            "relax_group_keys" => group_keys,
            "n_dual" => lr_model.n_dual,
            "solver" => String(get(cfg, "solver", "highs")),
            "replay_states_path" => String(path)),
        "total_time_sec" => time() - t0,
    )
end


const _BEHAVIOR_SUPPORT_CAP = 2000

function _behavior_fingerprint(mi::ModelInfo, variables)::Dict{String,Any}
    support = String[]
    for vn in mi.variable_names
        (vn in mi.discrete_var_names) || continue
        v = get(variables, vn, 0.0)
        r = round(Float64(v))
        r == 0.0 && continue
        push!(support, "$(vn)=$(Int(r))")
    end
    sort!(support)

    full_parts = String[]
    sizehint!(full_parts, length(mi.variable_names))
    for vn in mi.variable_names
        v = round(Float64(get(variables, vn, 0.0)); digits=6)
        v == 0.0 && (v = 0.0)
        push!(full_parts, string(v))
    end

    out = Dict{String,Any}(
        "support_hash" => bytes2hex(sha256(join(support, "|"))),
        "full_hash" => bytes2hex(sha256(join(full_parts, "|"))),
        "n_support" => length(support),
    )
    if length(support) <= _BEHAVIOR_SUPPORT_CAP
        out["support"] = support
    else
        out["support_omitted"] = true
    end
    return out
end


function _failed_result(cfg, failure_kind, phase, message; extra...)
    result = Dict{String,Any}(
        "status" => "failed",
        "mode" => "smoke",
        "failure_kind" => failure_kind,
        "phase" => phase,
        "message" => message,
        "n_iterations_requested" => Int(get(cfg, "iterations", 10)),
        "n_iterations_completed" => 0,
        "iterations" => Any[],
        "failure" => nothing,
    )
    for (k, v) in extra
        result[string(k)] = v
    end
    return result
end

const WARMUP_CAP_SEC = 3.0

function _run_replay_states(cfg::Dict{String,Any},
                            lr_model::LagrangianModel,
                            mi::ModelInfo,
                            mi_validate::ModelInfo,
                            relax_syms::Vector{Symbol},
                            states::Vector{Dict{String,Any}},
                            state_path::String,
                            t_start::Float64,
                            total_budget::Float64)::Dict{String,Any}
    n_iterations = length(states)
    objective_sense = lr_model.original.objective_sense
    best_primal = objective_sense == :Min ? Inf : -Inf
    best_dual = objective_sense == :Min ? -Inf : Inf
    iterations = Any[]
    failure = nothing
    completed = 0
    replay_incumbent = nothing
    replay_incumbent_obj = objective_sense == :Min ? Inf : -Inf
    seen_dual = objective_sense == :Min ? -Inf : Inf
    cumulative = 0.0
    n_called = 0
    n_skipped_budget = 0
    n_over_cap = 0
    best_found_cumulative = nothing
    best_found_iteration = nothing
    call_optimizer = _candidate_optimizer(cfg) ?
        _make_optimizer(String(get(cfg, "solver", "highs"))) : nothing

    warmup = nothing
    if !isempty(states)
        warm_raw = deepcopy(states[1])
        recorded = pop!(warm_raw, "dual_bound_so_far", nothing)
        warm_dual = Float64(warm_raw["objective_value"])
        warm_raw["dual_bound"] = recorded isa Real && isfinite(recorded) ?
            _best_dual_bound(warm_dual, Float64(recorded), objective_sense) : warm_dual
        warm_cap = min(total_budget / n_iterations, WARMUP_CAP_SEC)
        warm_cfg = Dict{String,Any}("max_runtime_sec" => warm_cap,
                                    "improvement_max_runtime_sec" => warm_cap)
        t_warm = time()
        warm_kind = try
            warm = run_generated_candidate(lr_model, warm_raw;
                                           optimizer=call_optimizer, primal_cfg=warm_cfg,
                                           validate_mi=mi_validate,
                                           lr_blind=_lr_blind(cfg),
            harness_inputs=_candidate_optimizer(cfg), call_cap_sec=warm_cap)
            warm["failure_kind"]
        catch e
            "warmup_exception: " * _safe_error_message(e)
        end
        _XBAR_LAST_NEIGHBOURHOOD[] = UInt64(0)
        _FJ_RUN[] = nothing
        warmup = Dict{String,Any}("iteration" => states[1]["iteration"],
                                  "wall_sec" => time() - t_warm,
                                  "failure_kind" => warm_kind)
    end

    for (position, state) in enumerate(states)
        raw_data = deepcopy(state)
        k = Int(raw_data["iteration"])
        dual_obj = Float64(raw_data["objective_value"])
        isfinite(dual_obj) &&
            (seen_dual = _best_dual_bound(seen_dual, dual_obj, objective_sense))
        recorded = pop!(raw_data, "dual_bound_so_far", nothing)
        if recorded isa Real && isfinite(recorded)
            seen_dual = _best_dual_bound(seen_dual, Float64(recorded), objective_sense)
        end
        if replay_incumbent !== nothing
            raw_data["incumbent"] = Dict{String,Any}(
                "variables" => deepcopy(replay_incumbent),
                "objective_value" => replay_incumbent_obj)
        end
        raw_data["dual_bound"] = seen_dual

        if total_budget - cumulative <= 0.0
            n_skipped_budget += 1
            completed += 1
            push!(iterations, _budget_row(
                k, dual_obj, "skipped_budget", cumulative,
                "total recovery budget $(total_budget)s spent before this state"))
            continue
        end
        cap = (total_budget - cumulative) / (n_iterations - position + 1)
        call_cfg = Dict{String,Any}("max_runtime_sec" => cap,
                                    "improvement_max_runtime_sec" => cap)

        run = run_generated_candidate(lr_model, raw_data;
                                      optimizer=call_optimizer, primal_cfg=call_cfg,
                                      validate_mi=mi_validate,
                                      lr_blind=_lr_blind(cfg),
            harness_inputs=_candidate_optimizer(cfg), call_cap_sec=cap)
        call_sec = Float64(run["repair_runtime_sec"]) +
                   Float64(run["improvement_runtime_sec"])
        repair_behavior = haskey(run, "repair_variables") ?
            _behavior_fingerprint(mi_validate, run["repair_variables"]) : nothing
        cumulative += call_sec
        n_called += 1
        if call_sec > cap
            n_over_cap += 1
            completed += 1
            row = _budget_row(
                k, dual_obj, "over_cap", cumulative,
                "call took $(round(call_sec, digits=3))s > its cap " *
                "$(round(cap, digits=3))s; result discarded")
            row["runtime_sec"] = run["runtime_sec"]
            row["repair_runtime_sec"] = run["repair_runtime_sec"]
            row["improvement_runtime_sec"] = run["improvement_runtime_sec"]
            row["call_recovery_sec"] = call_sec
            row["call_cap_sec"] = cap
            row["discarded_failure_kind"] = run["failure_kind"]
            row["had_incumbent"] = haskey(raw_data, "incumbent")
            repair_behavior === nothing || (row["repair_behavior"] = repair_behavior)
            push!(iterations, row)
            continue
        end
        entry = Dict{String,Any}(
            "iteration" => k,
            "ok" => run["ok"],
            "stage" => run["stage"],
            "failure_kind" => run["failure_kind"],
            "runtime_sec" => run["runtime_sec"],
            "repair_runtime_sec" => run["repair_runtime_sec"],
            "improvement_runtime_sec" => run["improvement_runtime_sec"],
            "improvement" => run["improvement"],
            "dual_objective" => dual_obj,
            "method" => run["method"],
            "message" => run["message"],
            "exception_type" => run["exception_type"],
            "stacktrace" => run["stacktrace"],
            "candidate_diagnostics" => run["diagnostics"],
            "validation" => _trim_validation(run["validation"]),
            "objective_value" => (run["ok"] && run["validation"] !== nothing) ?
                                 run["validation"]["objective_value"] : nothing,
            "status" => "called",
            "call_recovery_sec" => call_sec,
            "cumulative_recovery_sec" => cumulative,
            "call_cap_sec" => cap,
        )

        if entry["ok"] === true && haskey(run, "variables")
            entry["behavior"] = _behavior_fingerprint(mi_validate, run["variables"])
        end
        repair_behavior === nothing || (entry["repair_behavior"] = repair_behavior)
        _improvement_entry_facts!(entry, run)
        entry["had_incumbent"] = haskey(raw_data, "incumbent")

        new_vars, new_val = if entry["ok"] === true && haskey(run, "variables")
            run["variables"], run["validation"]
        elseif haskey(run, "improvement_variables")
            run["improvement_variables"], run["improvement_validation"]
        else
            nothing, nothing
        end
        if new_vars !== nothing && new_val !== nothing &&
           new_val["objective_value"] isa Real
            obj_new = Float64(new_val["objective_value"])
            if _timed_is_better(obj_new, replay_incumbent_obj, objective_sense)
                replay_incumbent = Dict{String,Float64}(
                    string(kk) => Float64(vv) for (kk, vv) in new_vars)
                replay_incumbent_obj = obj_new
                best_found_cumulative = cumulative
                best_found_iteration = k
            end
        end

        if entry["ok"] === true
            completed += 1
            current_primal = Float64(entry["objective_value"])
            best_primal = _best_primal_bound(best_primal, current_primal,
                                             objective_sense)
            if isfinite(dual_obj)
                best_dual = _best_dual_bound(best_dual, dual_obj, objective_sense)
            end
            entry["current_primal_bound"] = current_primal
            entry["best_primal_bound"] = best_primal
            entry["best_dual_bound"] = best_dual
            entry["relative_gap"] = _relative_bound_gap(best_primal, best_dual)
        elseif failure === nothing
            failure = entry
        end
        push!(iterations, entry)
    end

    passed = failure === nothing && completed == n_iterations
    return Dict{String,Any}(
        "status" => passed ? "passed" : "failed",
        "mode" => "smoke",
        "phase" => passed ? "done" : "deterministic_candidate_validation",
        "failure_kind" => failure === nothing ? nothing : failure["failure_kind"],
        "message" => failure === nothing ? nothing : failure["message"],
        "n_iterations_requested" => n_iterations,
        "n_iterations_completed" => completed,
        "state_source" => "replay",
        "replay_states_path" => state_path,
        "replay_total_budget_sec" => total_budget,
        "cumulative_recovery_sec" => cumulative,
        "n_states_called" => n_called,
        "n_states_skipped_budget" => n_skipped_budget,
        "n_states_over_cap" => n_over_cap,
        "warmup" => warmup,
        "best_incumbent_objective" => isfinite(replay_incumbent_obj) ?
                                      replay_incumbent_obj : nothing,
        "best_found_cumulative_sec" => best_found_cumulative,
        "best_found_iteration" => best_found_iteration,
        "best_primal_bound" => isfinite(best_primal) ? best_primal : nothing,
        "best_dual_bound" => isfinite(best_dual) ? best_dual : nothing,
        "relative_gap" => _relative_bound_gap(best_primal, best_dual),
        "iterations" => iterations,
        "failure" => failure,
        "setup" => Dict{String,Any}(
            "relax_group_keys" => [string(s) for s in relax_syms],
            "n_dual" => lr_model.n_dual,
            "n_variables" => length(mi.all_variables),
            "objective_sense" => string(mi.objective_sense),
            "solver" => String(get(cfg, "solver", "highs")),
        ),
        "total_time_sec" => time() - t_start,
    )
end

function _describe_parse_error(code::AbstractString)::String
    lines = split(code, '\n')
    first_error(s) = begin
        ex = try Meta.parseall(s) catch e; return _safe_error_message(e) end
        ex isa Expr || return nothing
        for a in ex.args
            a isa Expr && a.head == :error && return string(a.args[1])
        end
        nothing
    end
    for i in eachindex(lines)
        msg = first_error(join(view(lines, 1:i), '\n'))
        msg === nothing && continue
        lo = max(1, i - 2)
        context = join(("$(lpad(j, 5)): $(lines[j])" for j in lo:i), '\n')
        return "Julia parse error at line $(i): $(msg)\n$(context)"
    end
    return "candidate code contains Julia parse errors (location not isolated)"
end

function run_smoke(cfg::Dict{String,Any})::Dict{String,Any}
    t_start = time()
    candidate_path = String(cfg["candidate_path"])
    n_iterations = Int(get(cfg, "iterations", 10))
    replay_path = _optional_path(cfg, "replay_states_path")
    replay_path === nothing &&
        return _failed_result(cfg, "invalid_config", "config",
                              "replay_states_path is required")
    replay_budget = try
        _replay_total_budget(cfg)
    catch e
        return _failed_result(cfg, "invalid_config", "config",
                              _safe_error_message(e))
    end

    replay_states = try
        _load_replay_states(replay_path, n_iterations)
    catch e
        return _failed_result(cfg, "invalid_config", "replay_states",
                              _safe_error_message(e);
                              replay_states_path=replay_path)
    end

    isfile(candidate_path) ||
        return _failed_result(cfg, "julia_include", "candidate_load",
                              "candidate file not found: $candidate_path")

    code = read(candidate_path, String)
    parsed = try
        Meta.parseall(code)
    catch e
        return _failed_result(cfg, "julia_parse", "candidate_parse",
                              _safe_error_message(e))
    end
    if _has_parse_error(parsed)
        return _failed_result(cfg, "julia_parse", "candidate_parse",
                              _describe_parse_error(code))
    end

    ok, msg = _check_toplevel_structure(parsed)
    ok || return _failed_result(cfg, "julia_parse", "candidate_structure", msg)

    try
        Base.include(Main, abspath(candidate_path))
    catch e
        return _failed_result(cfg, "julia_include", "candidate_include",
                              _safe_error_message(e);
                              stacktrace=_safe_stacktrace(catch_backtrace()))
    end
    fn_sym = Symbol(REQUIRED_FUNCTION_NAME)
    if !Base.invokelatest(isdefined, Main, fn_sym)
        return _failed_result(cfg, "julia_include", "candidate_include",
                              "$(REQUIRED_FUNCTION_NAME) is not defined after include")
    end
    register_generated_recovery!(Base.invokelatest(getglobal, Main, fn_sym))
    clear_generated_improvement!()
    improvement_sym = Symbol(OPTIONAL_IMPROVEMENT_FUNCTION_NAME)
    if Base.invokelatest(isdefined, Main, improvement_sym)
        improvement_fn = Base.invokelatest(getglobal, Main, improvement_sym)
        improvement_fn isa Function ||
            return _failed_result(
                cfg, "julia_include", "candidate_include",
                "$(OPTIONAL_IMPROVEMENT_FUNCTION_NAME) is not a Function")
        register_generated_improvement!(improvement_fn)
    end

    local lr_model, mi, mi_validate, groups, relax_syms
    try
        lr_model, mi, groups, relax_syms = _setup_lr(cfg)
        mi_validate, _ = _build_model_info(cfg, nothing)
    catch e
        return Dict{String,Any}(
            "status" => "error",
            "mode" => "smoke",
            "phase" => "setup",
            "failure_kind" => nothing,
            "message" => _safe_error_message(e),
            "stacktrace" => _safe_stacktrace(catch_backtrace()),
            "n_iterations_requested" => n_iterations,
            "n_iterations_completed" => 0,
            "iterations" => Any[],
            "failure" => nothing,
        )
    end

    for (i, state) in enumerate(replay_states)
        length(state["dual_variables"]) == lr_model.n_dual ||
            return _failed_result(
                cfg, "invalid_config", "replay_states",
                "replay state $i dual_variables length " *
                "$(length(state["dual_variables"])) does not match " *
                "n_dual $(lr_model.n_dual)";
                replay_states_path=replay_path)
        length(state["subgradient"]) == lr_model.n_dual ||
            return _failed_result(
                cfg, "invalid_config", "replay_states",
                "replay state $i subgradient length " *
                "$(length(state["subgradient"])) does not match " *
                "n_dual $(lr_model.n_dual)";
                replay_states_path=replay_path)
    end
    return _run_replay_states(cfg, lr_model, mi, mi_validate, relax_syms,
                              replay_states, replay_path, t_start, replay_budget)
end


function main()
    if length(ARGS) < 1
        println(stderr, "Usage: julia smoke_runner.jl <smoke_config.json>")
        exit(64)
    end
    cfg_path = ARGS[1]
    cfg = JSON.parsefile(cfg_path; dicttype=Dict{String,Any})
    output_path = String(cfg["output_path"])

    result = try
        mode = lowercase(String(get(cfg, "mode", "smoke")))
        if mode == "probe"
            run_probe(cfg)
        elseif mode == "evidence_from_states"
            run_evidence_from_states(cfg)
        elseif mode == "smoke"
            run_smoke(cfg)
        else
            Dict{String,Any}("status" => "error", "phase" => "config",
                             "message" => "unknown mode '$mode'")
        end
    catch e
        Dict{String,Any}(
            "status" => "error",
            "phase" => "unhandled",
            "message" => _safe_error_message(e),
            "stacktrace" => _safe_stacktrace(catch_backtrace()),
        )
    end

    _write_output(output_path, result)

    status = get(result, "status", "error")
    if status in ("ok", "passed")
        exit(0)
    elseif status == "failed"
        exit(3)
    else
        exit(2)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
