const SUBPROBLEM_TELEMETRY_SCHEMA_VERSION = 2
const MAX_SUBPROBLEM_TASK_RECORDS = 10_000
const _SUBPROBLEM_TERMINATIONS = (
    "optimal",
    "bound",
    "infeasible",
    "timeout",
    "unbounded",
    "other",
    "no_budget",
)
const _SUBPROBLEM_EXECUTION_MODES = ("serial", "parallel")

function _subproblem_termination(kind::String, is_bound::Bool)::String
    kind == "" && return is_bound ? "bound" : "optimal"
    kind in _SUBPROBLEM_TERMINATIONS && return kind
    return "other"
end

function _subproblem_task_observation(;
    structural_digest::String,
    structural_multiplicity::Int,
    objective_multiplicity::Int,
    solve_sec::Union{Nothing,Real},
    termination::String,
    is_bound::Bool,
    execution_mode::String,
)::Dict{String,Any}
    length(structural_digest) == 64 || throw(ArgumentError("structural digest must contain 64 hexadecimal characters"))
    structural_digest == lowercase(structural_digest) || throw(ArgumentError("structural digest must be lowercase"))
    all(isxdigit, structural_digest) || throw(ArgumentError("structural digest must be hexadecimal"))
    structural_multiplicity > 0 || throw(ArgumentError("structural multiplicity must be positive"))
    0 < objective_multiplicity <= structural_multiplicity ||
        throw(ArgumentError("objective multiplicity must be positive and no larger than structural multiplicity"))
    termination in _SUBPROBLEM_TERMINATIONS || throw(ArgumentError("unknown subproblem termination category"))
    execution_mode in _SUBPROBLEM_EXECUTION_MODES || throw(ArgumentError("unknown subproblem execution mode"))

    duration = if solve_sec === nothing
        termination == "no_budget" || throw(ArgumentError("only no-budget tasks may omit solve duration"))
        nothing
    else
        solve_sec isa Bool && throw(ArgumentError("solve duration must be numeric"))
        value = Float64(solve_sec)
        isfinite(value) && value >= 0.0 || throw(ArgumentError("solve duration must be finite and nonnegative"))
        termination != "no_budget" || throw(ArgumentError("no-budget tasks cannot report a solve duration"))
        value
    end
    is_bound == (termination == "bound") ||
        throw(ArgumentError("is_bound must agree with the bound termination category"))

    return Dict{String,Any}(
        "structural_digest" => structural_digest,
        "structural_multiplicity" => structural_multiplicity,
        "objective_multiplicity" => objective_multiplicity,
        "solve_sec" => duration,
        "termination" => termination,
        "is_bound" => is_bound,
        "execution_mode" => execution_mode,
    )
end

function _new_subproblem_task_log()::Dict{String,Any}
    return Dict{String,Any}(
        "tasks" => Vector{Dict{String,Any}}(),
        "tasks_truncated" => 0,
        "total_actual_solves" => 0,
        "total_block_occurrences" => 0,
        "total_task_solve_sec" => 0.0,
        "termination_counts" => Dict(category => 0 for category in _SUBPROBLEM_TERMINATIONS),
        "groups" => Dict{String,Dict{String,Any}}(),
    )
end

function _record_subproblem_task!(log::Dict{String,Any}, observation::Dict{String,Any})
    tasks = log["tasks"]
    if length(tasks) < MAX_SUBPROBLEM_TASK_RECORDS
        push!(tasks, observation)
    else
        log["tasks_truncated"] += 1
    end

    digest = observation["structural_digest"]
    objective_multiplicity = observation["objective_multiplicity"]
    duration = observation["solve_sec"]
    termination = observation["termination"]
    log["total_block_occurrences"] += objective_multiplicity
    log["termination_counts"][termination] += 1

    groups = log["groups"]
    group = get!(groups, digest) do
        Dict{String,Any}(
            "structural_digest" => digest,
            "structural_multiplicity" => observation["structural_multiplicity"],
            "planned_task_count" => 0,
            "actual_solve_count" => 0,
            "total_block_occurrences" => 0,
            "total_task_solve_sec" => 0.0,
            "solve_seconds" => Float64[],
            "termination_counts" => Dict(category => 0 for category in _SUBPROBLEM_TERMINATIONS),
        )
    end
    group["structural_multiplicity"] == observation["structural_multiplicity"] ||
        throw(ArgumentError("structural multiplicity changed for one digest"))
    group["planned_task_count"] += 1
    group["total_block_occurrences"] += objective_multiplicity
    group["termination_counts"][termination] += 1

    if duration !== nothing
        log["total_actual_solves"] += 1
        log["total_task_solve_sec"] += duration
        group["actual_solve_count"] += 1
        group["total_task_solve_sec"] += duration
        push!(group["solve_seconds"], duration)
    end
    return observation
end

function _attach_subproblem_task_log!(raw_data::Dict{String,Any}, log::Dict{String,Any})
    raw_data["subproblem_tasks"] = log["tasks"]
    raw_data["tasks_truncated"] = log["tasks_truncated"]
    raw_data["subproblem_task_aggregates"] = Dict{String,Any}(
        "total_actual_solves" => log["total_actual_solves"],
        "total_block_occurrences" => log["total_block_occurrences"],
        "total_task_solve_sec" => log["total_task_solve_sec"],
        "termination_counts" => log["termination_counts"],
        "groups" => [log["groups"][digest] for digest in sort!(collect(keys(log["groups"])))],
    )
    return raw_data
end

function new_subproblem_telemetry()::Dict{String,Any}
    return Dict{String,Any}(
        "schema_version" => SUBPROBLEM_TELEMETRY_SCHEMA_VERSION,
        "iterations_observed" => 0,
        "observed_iteration_indices" => Int[],
        "tasks" => Vector{Dict{String,Any}}(),
        "tasks_truncated" => 0,
        "total_actual_solves" => 0,
        "total_block_occurrences" => 0,
        "total_task_solve_sec" => 0.0,
        "total_phase_wall_sec" => 0.0,
        "termination_counts" => Dict(category => 0 for category in _SUBPROBLEM_TERMINATIONS),
        "groups" => Dict{String,Dict{String,Any}}(),
    )
end

function _finite_nonnegative_telemetry_number(value, field::String)::Float64
    value isa Bool && throw(ArgumentError("$field must be numeric"))
    number = Float64(value)
    isfinite(number) && number >= 0.0 || throw(ArgumentError("$field must be finite and nonnegative"))
    return number
end

function _nonnegative_telemetry_count(value, field::String)::Int
    value isa Bool && throw(ArgumentError("$field must be an integer"))
    value isa Integer || throw(ArgumentError("$field must be an integer"))
    value >= 0 || throw(ArgumentError("$field must be nonnegative"))
    return Int(value)
end

function record_subproblem_iteration!(
    telemetry::Dict{String,Any}, raw_data::Dict{String,Any}, iteration_index::Int,
)
    aggregates = get(raw_data, "subproblem_task_aggregates", nothing)
    aggregates isa AbstractDict || return telemetry
    iteration_index >= 0 || throw(ArgumentError("iteration index must be nonnegative"))
    iteration_index in telemetry["observed_iteration_indices"] &&
        throw(ArgumentError("subproblem telemetry iteration $iteration_index was already recorded"))

    raw_tasks = get(raw_data, "subproblem_tasks", nothing)
    raw_tasks isa AbstractVector || throw(ArgumentError("subproblem_tasks must be a vector"))
    raw_truncated = _nonnegative_telemetry_count(get(raw_data, "tasks_truncated", 0), "tasks_truncated")
    retained = telemetry["tasks"]
    capacity = max(0, MAX_SUBPROBLEM_TASK_RECORDS - length(retained))
    retained_count = min(capacity, length(raw_tasks))
    for task in raw_tasks[1:retained_count]
        task isa AbstractDict || throw(ArgumentError("subproblem task must be a dictionary"))
        with_iteration = Dict{String,Any}(string(key) => value for (key, value) in task)
        with_iteration["iteration_index"] = iteration_index
        push!(retained, with_iteration)
    end
    telemetry["tasks_truncated"] += raw_truncated + length(raw_tasks) - retained_count

    total_actual_solves = _nonnegative_telemetry_count(
        get(aggregates, "total_actual_solves", nothing), "total_actual_solves",
    )
    total_block_occurrences = _nonnegative_telemetry_count(
        get(aggregates, "total_block_occurrences", nothing), "total_block_occurrences",
    )
    total_task_solve_sec = _finite_nonnegative_telemetry_number(
        get(aggregates, "total_task_solve_sec", nothing), "total_task_solve_sec",
    )
    phase_wall_sec = _finite_nonnegative_telemetry_number(
        get(raw_data, "subproblem_phase_wall_sec", 0.0), "subproblem_phase_wall_sec",
    )
    telemetry["iterations_observed"] += 1
    push!(telemetry["observed_iteration_indices"], iteration_index)
    telemetry["total_actual_solves"] += total_actual_solves
    telemetry["total_block_occurrences"] += total_block_occurrences
    telemetry["total_task_solve_sec"] += total_task_solve_sec
    telemetry["total_phase_wall_sec"] += phase_wall_sec

    termination_counts = get(aggregates, "termination_counts", nothing)
    termination_counts isa AbstractDict || throw(ArgumentError("termination_counts must be a dictionary"))
    for category in _SUBPROBLEM_TERMINATIONS
        telemetry["termination_counts"][category] += _nonnegative_telemetry_count(
            get(termination_counts, category, 0), "termination_counts.$category",
        )
    end

    raw_groups = get(aggregates, "groups", nothing)
    raw_groups isa AbstractVector || throw(ArgumentError("subproblem aggregate groups must be a vector"))
    destination_groups = telemetry["groups"]
    for source in raw_groups
        source isa AbstractDict || throw(ArgumentError("subproblem aggregate group must be a dictionary"))
        digest = String(get(source, "structural_digest", ""))
        length(digest) == 64 && all(isxdigit, digest) || throw(ArgumentError("aggregate group digest is invalid"))
        structural_multiplicity = _nonnegative_telemetry_count(
            get(source, "structural_multiplicity", nothing), "structural_multiplicity",
        )
        structural_multiplicity > 0 || throw(ArgumentError("structural multiplicity must be positive"))
        destination = get!(destination_groups, digest) do
            Dict{String,Any}(
                "structural_digest" => digest,
                "structural_multiplicity" => structural_multiplicity,
                "planned_task_count" => 0,
                "actual_solve_count" => 0,
                "total_block_occurrences" => 0,
                "total_task_solve_sec" => 0.0,
                "solve_seconds" => Float64[],
                "termination_counts" => Dict(category => 0 for category in _SUBPROBLEM_TERMINATIONS),
            )
        end
        destination["structural_multiplicity"] == structural_multiplicity ||
            throw(ArgumentError("structural multiplicity changed for one digest"))
        for count_field in ("planned_task_count", "actual_solve_count", "total_block_occurrences")
            destination[count_field] += _nonnegative_telemetry_count(
                get(source, count_field, nothing), count_field,
            )
        end
        destination["total_task_solve_sec"] += _finite_nonnegative_telemetry_number(
            get(source, "total_task_solve_sec", nothing), "group total_task_solve_sec",
        )
        solve_seconds = get(source, "solve_seconds", nothing)
        solve_seconds isa AbstractVector || throw(ArgumentError("group solve_seconds must be a vector"))
        append!(destination["solve_seconds"], [
            _finite_nonnegative_telemetry_number(value, "group solve_seconds") for value in solve_seconds
        ])
        source_terminations = get(source, "termination_counts", nothing)
        source_terminations isa AbstractDict || throw(ArgumentError("group termination_counts must be a dictionary"))
        for category in _SUBPROBLEM_TERMINATIONS
            destination["termination_counts"][category] += _nonnegative_telemetry_count(
                get(source_terminations, category, 0), "group termination_counts.$category",
            )
        end
    end
    return telemetry
end

function _representative_constraint_names(lr::LagrangianModel)::Dict{String,Vector{String}}
    decomp = lr.decomposition
    decomp === nothing && return Dict{String,Vector{String}}()
    remaining_crefs = _collect_all_affine_constraints(lr.working_model)
    names_by_digest = Dict{String,Vector{String}}()
    for representative_id in decomp.unique_block_ids
        block = decomp.blocks[representative_id]
        all(index -> 1 <= index <= length(remaining_crefs), block.constraint_indices) || continue
        constraint_names = sort([name(remaining_crefs[index]) for index in block.constraint_indices])
        any(isempty, constraint_names) && continue
        digest = _subproblem_structural_digest(
            _subproblem_structural_signature(block, lr),
        )
        get!(names_by_digest, digest, constraint_names)
    end
    return names_by_digest
end

function finalize_subproblem_telemetry(telemetry::Dict{String,Any}, lr_or_decomp)::Dict{String,Any}
    lr = lr_or_decomp isa LagrangianModel ? lr_or_decomp : nothing
    decomp = lr === nothing ? lr_or_decomp : lr.decomposition
    constraint_names_by_digest = lr === nothing ?
        Dict{String,Vector{String}}() : _representative_constraint_names(lr)
    nearest_rank(values::Vector{Float64}, percentile::Float64) = begin
        isempty(values) && return nothing
        ordered = sort(copy(values))
        rank = max(1, ceil(Int, percentile * length(ordered)))
        ordered[rank]
    end
    all_solve_seconds = Float64[]
    groups = Dict{String,Any}[]
    for digest in sort!(collect(keys(telemetry["groups"])))
        source = telemetry["groups"][digest]
        durations = source["solve_seconds"]
        append!(all_solve_seconds, durations)
        push!(groups, Dict{String,Any}(
            "structural_digest" => source["structural_digest"],
            "constraint_names" => get(
                constraint_names_by_digest,
                source["structural_digest"],
                nothing,
            ),
            "structural_multiplicity" => source["structural_multiplicity"],
            "planned_task_count" => source["planned_task_count"],
            "actual_solve_count" => source["actual_solve_count"],
            "total_block_occurrences" => source["total_block_occurrences"],
            "total_task_solve_sec" => source["total_task_solve_sec"],
            "median_subproblem_solve_sec" => nearest_rank(durations, 0.5),
            "p90_subproblem_solve_sec" => nearest_rank(durations, 0.9),
            "max_subproblem_solve_sec" => isempty(durations) ? nothing : maximum(durations),
            "termination_counts" => deepcopy(source["termination_counts"]),
        ))
    end
    return Dict{String,Any}(
        "schema_version" => SUBPROBLEM_TELEMETRY_SCHEMA_VERSION,
        "iterations_observed" => telemetry["iterations_observed"],
        "n_subproblems" => decomp === nothing ? nothing : decomp.n_blocks,
        "n_unique_subproblems" => decomp === nothing ? nothing : length(decomp.unique_block_ids),
        "total_actual_solves" => telemetry["total_actual_solves"],
        "total_block_occurrences" => telemetry["total_block_occurrences"],
        "total_task_solve_sec" => telemetry["total_task_solve_sec"],
        "total_phase_wall_sec" => telemetry["total_phase_wall_sec"],
        "median_subproblem_solve_sec" => nearest_rank(all_solve_seconds, 0.5),
        "p90_subproblem_solve_sec" => nearest_rank(all_solve_seconds, 0.9),
        "max_subproblem_solve_sec" => isempty(all_solve_seconds) ? nothing : maximum(all_solve_seconds),
        "termination_counts" => deepcopy(telemetry["termination_counts"]),
        "tasks" => deepcopy(telemetry["tasks"]),
        "tasks_truncated" => telemetry["tasks_truncated"],
        "groups" => groups,
    )
end
