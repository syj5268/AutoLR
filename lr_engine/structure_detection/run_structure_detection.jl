import Pkg


const STRUCTURE_DETECTION_DIR = @__DIR__
const LR_DIR = dirname(STRUCTURE_DETECTION_DIR)
const REPO_ROOT = normpath(joinpath(LR_DIR, ".."))
const ALGORITHM_DIR = joinpath(STRUCTURE_DETECTION_DIR, "algorithm")
const EXPERIMENTS_DIR = joinpath(REPO_ROOT, "results")
const LAMBDA_SCORE = 5.0

Pkg.activate(LR_DIR; io=devnull)

using JSON
using Printf
using Dates

using HiGHS
include(joinpath(LR_DIR, "core", "types.jl"))
include(joinpath(LR_DIR, "core", "constraint_utils.jl"))
include(joinpath(LR_DIR, "core", "subproblem_identity.jl"))
include(joinpath(LR_DIR, "core", "subproblem_telemetry.jl"))
include(joinpath(LR_DIR, "core", "model.jl"))
include(joinpath(LR_DIR, "core", "relaxation_analysis.jl"))
include(joinpath(ALGORITHM_DIR, "incidence.jl"))
include(joinpath(ALGORITHM_DIR, "hmetis.jl"))
include(joinpath(LR_DIR, "core", "paper_registry.jl"))
include(joinpath(REPO_ROOT, "benchmarks", "registry.jl"))

function to_dict(x)
    return x
end
function to_dict(x::Dict)
    return Dict{String,Any}(string(k) => to_dict(v) for (k, v) in x)
end
function to_dict(x::AbstractVector)
    return [to_dict(v) for v in x]
end

function _write_json(path::String, payload::Dict{String,Any})
    mkpath(dirname(path))
    open(path, "w") do io
        JSON.print(io, payload, 2)
    end
end

function _timestamp()
    return Dates.format(now(), "yyyymmdd_HHMMSS")
end

function _under_experiments_dir(path::String)::String
    expanded = expanduser(path)
    isabspath(expanded) && return expanded
    normalized = normpath(expanded)
    for prefix in ("results/", "results\\")
        startswith(normalized, prefix) && return joinpath(REPO_ROOT, normalized)
    end
    return joinpath(EXPERIMENTS_DIR, normalized)
end

function _default_structure_out_dir(config_paths::Vector{String})::String
    stems = [splitext(basename(path))[1] for path in config_paths]
    label = isempty(stems) ? "run" : join(stems, "_")
    return joinpath(EXPERIMENTS_DIR, "structure", "$(label)_$(_timestamp())")
end

function _parse_cli_args(raw_args::Vector{String})
    args = copy(raw_args)
    out_dir = nothing
    out_idx = findfirst(==("--out-dir"), args)
    if out_idx !== nothing
        out_idx == length(args) && error("--out-dir requires a directory argument.")
        out_dir = args[out_idx + 1]
        deleteat!(args, out_idx:out_idx + 1)
    elseif !isempty(args) && !endswith(lowercase(args[1]), ".json")
        out_dir = args[1]
        deleteat!(args, 1)
    end
    isempty(args) && error("At least one config_path is required.")
    resolved_out = out_dir === nothing ? _default_structure_out_dir(args) : _under_experiments_dir(string(out_dir))
    return resolved_out, args
end

const _CONFIG_DIR = Ref{String}(REPO_ROOT)

function _resolve_lr_relative_path(raw::Any)
    path = expanduser(string(raw))
    isabspath(path) && return path
    for base in (_CONFIG_DIR[], REPO_ROOT)
        candidate = normpath(joinpath(base, path))
        ispath(candidate) && return candidate
    end
    return normpath(joinpath(_CONFIG_DIR[], path))
end

function _normalize_config_paths!(config::Dict{String,Any})
    if haskey(config, "instance_path")
        config["instance_path"] = _resolve_lr_relative_path(config["instance_path"])
    end
    if haskey(config, "paper_json_path")
        config["paper_json_path"] = _resolve_lr_relative_path(config["paper_json_path"])
    end
    return config
end

function _constraint_index_map(model::JuMP.Model)::Dict{Any,Int}
    crefs = _collect_all_affine_constraints(model)
    return Dict(cref => idx for (idx, cref) in enumerate(crefs))
end

function _expert_indices(config::Dict{String,Any}, groups::Dict, model::JuMP.Model)::Vector{Int}
    paper_json = JSON.parsefile(string(config["paper_json_path"]); dicttype=Dict{String,Any})
    relax_ids = String[string(row["id"]) for row in paper_json["relaxed_constraints"]]
    relax_syms = expert_group_keys(relax_ids, groups)
    cref_to_idx = _constraint_index_map(model)
    indices = Int[]
    for group_key in relax_syms
        for cref in groups[group_key]
            haskey(cref_to_idx, cref) && push!(indices, cref_to_idx[cref])
        end
    end
    return sort(unique(indices))
end

function _component_metrics(inc::IncidenceMatrix, border_1idx::Vector{Int})
    border = Set(border_1idx)
    active_rows = [idx for idx in 1:inc.n_constraints if !(idx in border)]
    isempty(active_rows) && return (0, 0, 0.0)

    uf = UnionFind(inc.n_variables)
    active_vars = Set{Int}()
    for con_idx in active_rows
        vars = inc.vars_in_con[con_idx]
        isempty(vars) && continue
        union!(active_vars, vars)
        for idx in 2:length(vars)
            uf_union!(uf, vars[1], vars[idx])
        end
    end
    isempty(active_vars) && return (0, 0, 0.0)

    component_sizes = Dict{Int,Int}()
    component_edges = Dict{Int,Int}()
    for var_idx in active_vars
        root = uf_find!(uf, var_idx)
        component_sizes[root] = get(component_sizes, root, 0) + 1
    end
    for con_idx in active_rows
        vars = inc.vars_in_con[con_idx]
        isempty(vars) && continue
        root = uf_find!(uf, vars[1])
        component_edges[root] = get(component_edges, root, 0) + length(vars)
    end

    total_edges = sum(values(component_edges))
    quality_q = 0.0
    if total_edges > 0
        for edge_count in values(component_edges)
            ratio = edge_count / total_edges
            quality_q += ratio * (1.0 - ratio)
        end
    end
    return (length(component_sizes), maximum(values(component_sizes)), quality_q)
end

function _candidate_entry(inc::IncidenceMatrix, id::String, border_1idx::Vector{Int}, generator::String, description::String; lambda_score::Float64=5.0)::Dict{String,Any}
    border = sort(unique([idx for idx in border_1idx if 1 <= idx <= inc.n_constraints]))
    n_blocks, largest_block_size, quality_q = _component_metrics(inc, border)
    border_quality_p = exp(-lambda_score * length(border) / max(1, inc.n_constraints))
    score = quality_q * border_quality_p
    return Dict{String,Any}(
        "id" => id,
        "constraint_indices_1idx" => border,
        "constraint_indices" => border,
        "constraint_names" => [inc.con_names[idx] for idx in border],
        "n_border_constraints" => length(border),
        "score" => score,
        "goodness_score" => score,
        "quality_q" => quality_q,
        "border_quality_p" => border_quality_p,
        "n_blocks" => n_blocks,
        "largest_block_size" => largest_block_size,
        "is_decomposable" => n_blocks >= 2,
        "generator" => generator,
        "description" => description,
    )
end

function _graph_payload(model::JuMP.Model, model_info::ModelInfo, inc::IncidenceMatrix, instance_path::String)::Dict{String,Any}
    vars = JuMP.all_variables(model)
    var_to_idx = Dict(var => idx for (idx, var) in enumerate(vars))
    matrix_entries = Vector{Vector{Any}}()
    for (con_idx, cref) in enumerate(_collect_all_affine_constraints(model))
        con_obj = constraint_object(cref)
        if con_obj.func isa AffExpr
            for (var, coef) in con_obj.func.terms
                haskey(var_to_idx, var) && push!(matrix_entries, Any[con_idx, var_to_idx[var], Float64(coef)])
            end
        end
    end

    obj_coefficients = zeros(Float64, length(vars))
    obj_func = objective_function(model)
    if obj_func isa AffExpr
        for (var, coef) in obj_func.terms
            haskey(var_to_idx, var) && (obj_coefficients[var_to_idx[var]] = Float64(coef))
        end
    end
    if model_info.objective_sense == :Max
        obj_coefficients = -obj_coefficients
    end

    return Dict{String,Any}(
        "instance_path" => instance_path,
        "n_constraints" => inc.n_constraints,
        "n_variables" => inc.n_variables,
        "objective_sense" => model_info.objective_sense == :Min ? "minimize" : "maximize",
        "con_rhs" => inc.con_rhs,
        "con_senses" => [string(sense) for sense in inc.con_senses],
        "con_types" => fill("GENERAL_LINEAR", length(model_info.constraint_data)),
        "con_names" => inc.con_names,
        "var_names" => inc.var_names,
        "var_is_binary" => inc.var_is_binary,
        "var_is_integer" => inc.var_is_integer,
        "obj_coefficients" => obj_coefficients,
        "matrix_entries" => matrix_entries,
        "vars_in_con" => inc.vars_in_con,
    )
end

function _method_payload(instance_path::String, method::String, graph_path::String, candidates::Vector{Dict{String,Any}}, metadata::Dict{String,Any}, selected_label_id::String)::Dict{String,Any}
    experts = Dict{String,Any}()
    for candidate in candidates
        experts[string(candidate["id"])] = Dict(k => v for (k, v) in candidate if k != "id")
    end
    return Dict{String,Any}(
        "instance_path" => instance_path,
        "method" => method,
        "graph_json" => basename(graph_path),
        "selected_label_id" => selected_label_id,
        "experts" => experts,
        "candidates" => candidates,
        "metadata" => metadata,
    )
end

function _expert_candidates(config::Dict{String,Any}, groups::Dict, model::JuMP.Model, inc::IncidenceMatrix, lambda_score::Float64)
    border = _expert_indices(config, groups, model)
    candidate = _candidate_entry(inc, "expert", border, "expert", "Relaxed constraints specified by the paper JSON."; lambda_score=lambda_score)
    return ([candidate], "expert")
end

function _hmetis_candidates(config::Dict{String,Any}, inc::IncidenceMatrix, lambda_score::Float64)
    cfg = get(get(config, "relaxation", Dict{String,Any}()), "hmetis", Dict{String,Any}())
    max_partitions = Int(get(cfg, "max_partitions", 8))
    ptype = String(get(cfg, "ptype", "rb"))
    ufactor = Float64(get(cfg, "ufactor", 5.0))
    hmetis_bin_raw = get(cfg, "hmetis_bin", nothing)
    hmetis_bin = hmetis_bin_raw === nothing ? nothing : String(hmetis_bin_raw)
    raw_candidates = run_hmetis(inc; hmetis_bin=hmetis_bin, max_partitions=max_partitions, ptype=ptype, ufactor=ufactor)
    candidates = Dict{String,Any}[]
    for (offset, border) in enumerate(raw_candidates)
        k = offset + 1
        push!(candidates, _candidate_entry(inc, @sprintf("hmetis_k%02d", k), border, "hmetis", "hMETIS row-hypergraph partition candidate."; lambda_score=lambda_score))
    end
    isempty(candidates) && push!(candidates, _candidate_entry(inc, "hmetis_none", Int[], "hmetis", "hMETIS returned no candidate."; lambda_score=lambda_score))
    return (candidates, string(candidates[1]["id"]))
end

function _agent_candidates(config::Dict{String,Any}, inc::IncidenceMatrix, lambda_score::Float64)
    agent_cfg = get(get(config, "relaxation", Dict{String,Any}()), "agent", Dict{String,Any}())
    indices = sort(unique(Int[Int(x) for x in get(agent_cfg, "indices", Int[])]))
    candidate = _candidate_entry(inc, "agent", indices, "agent", "Constraint indices supplied directly by config."; lambda_score=lambda_score)
    return ([candidate], "agent")
end

raw_args = copy(ARGS)
filter!(arg -> arg != "--skip-python", raw_args)

if isempty(raw_args)
    println("Usage: julia lr_engine/structure_detection/run_structure_detection.jl [--out-dir out_dir] <config_path> [<config_path> ...]")
    println("Example: julia lr_engine/structure_detection/run_structure_detection.jl benchmarks/validation/P01_capacitated_lot_sizing/lr_config.json")
    exit(1)
end

out_dir, config_paths = _parse_cli_args(raw_args)
mkpath(out_dir)

graph_path = joinpath(out_dir, "graphs.json")
method_candidates = Dict{String,Tuple{Vector{Dict{String,Any}},String,Dict{String,Any}}}()
instance_path_ref = Ref{Union{Nothing,String}}(nothing)

for cfg_path in config_paths
    _CONFIG_DIR[] = dirname(abspath(cfg_path))
    config = _normalize_config_paths!(to_dict(JSON.parse(read(cfg_path, String); dicttype=Dict{String,Any})))
    paper_id = string(config["paper_id"])
    instance_path = string(config["instance_path"])
    if instance_path_ref[] !== nothing && instance_path_ref[] != instance_path
        error("All configs in one run must point to the same instance_path.")
    end
    instance_path_ref[] = instance_path

    name_constraints = get(config, "name_constraints", true)
    model, groups = build_paper_model(paper_id, instance_path; name_constraints=name_constraints)
    model_info = analyze_model(model; filepath=instance_path)
    inc = extract_incidence(model)
    lambda_score = LAMBDA_SCORE

    if !isfile(graph_path)
        _write_json(graph_path, _graph_payload(model, model_info, inc, instance_path))
    end

    strategy = lowercase(string(get(get(config, "relaxation", Dict{String,Any}()), "strategy", "expert")))
    candidates, selected_id = if strategy == "expert"
        _expert_candidates(config, groups, model, inc, lambda_score)
    elseif strategy == "hmetis"
        _hmetis_candidates(config, inc, lambda_score)
    elseif strategy == "agent"
        _agent_candidates(config, inc, lambda_score)
    else
        error("Unsupported structure detection strategy for benchmark output: $(strategy)")
    end

    method_name = strategy == "hmetis" ? "hMETIS" : strategy
    metadata = Dict{String,Any}(
        "config_path" => cfg_path,
        "lambda_score" => lambda_score,
        "n_candidates" => length(candidates),
        "selected_label_id" => selected_id,
    )
    method_candidates[method_name] = (candidates, selected_id, metadata)

    legacy_payload = Dict{String,Any}(
        "instance_path" => instance_path,
        "config_path" => cfg_path,
        "treatment_id" => splitext(basename(cfg_path))[1],
        "n_relaxed_constraints" => length(candidates[1]["constraint_indices_1idx"]),
        "relaxed_constraint_indices" => candidates[1]["constraint_indices_1idx"],
        "incidence_plots" => Dict{String,Any}(),
    )
    _write_json(joinpath(out_dir, "$(splitext(basename(cfg_path))[1])_incidence.json"), legacy_payload)
end

instance_path_ref[] === nothing && error("No config was processed.")

for (method_name, (candidates, selected_id, metadata)) in method_candidates
    file_method = method_name == "hMETIS" ? "hMETIS" : method_name
    labels_path = joinpath(out_dir, "labels_$(file_method).json")
    _write_json(labels_path, _method_payload(string(instance_path_ref[]), method_name, graph_path, candidates, metadata, selected_id))
    println("Wrote labels: $(labels_path)")
end

println("Structure detection run written to: $(out_dir)")
