import Pkg
Pkg.activate(@__DIR__; io=devnull)

using JSON
using Dates
using Printf

using HiGHS
include(joinpath("core", "types.jl"))
include(joinpath("core", "constraint_utils.jl"))
include(joinpath("core", "subproblem_identity.jl"))
include(joinpath("core", "subproblem_telemetry.jl"))
include(joinpath("core", "model.jl"))
include(joinpath("core", "xbar_neighborhood.jl"))
include(joinpath("core", "relaxation_analysis.jl"))
include(joinpath("core", "run_control.jl"))
include(joinpath("solvers", "solver_config.jl"))
include(joinpath("feasibility_jump", "FeasibilityJump.jl"))
include(joinpath("..", "primal_heuristic", "julia", "candidate_validation.jl"))
include(joinpath("..", "primal_heuristic", "julia", "generated_recovery.jl"))
include(joinpath("algorithms", "bundle.jl"))
include("lagrangian_relaxation.jl")
include(joinpath("core", "paper_registry.jl"))
include(joinpath(@__DIR__, "..", "benchmarks", "registry.jl"))

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const EXPERIMENTS_DIR = joinpath(REPO_ROOT, "results")

function _timestamp()
    return Dates.format(now(), "yyyymmdd_HHMMSS")
end

function _under_experiments(path::String)::String
    expanded = expanduser(path)
    isabspath(expanded) && return expanded
    normalized = normpath(expanded)
    for prefix in ("results/", "results\\")
        startswith(normalized, prefix) && return joinpath(REPO_ROOT, normalized)
    end
    return joinpath(EXPERIMENTS_DIR, normalized)
end

function _default_result_path(cfg_path::String)::String
    stem = splitext(basename(cfg_path))[1]
    return joinpath(EXPERIMENTS_DIR, "lr", "$(stem)_$(_timestamp())", "result.json")
end

const _CONFIG_DIR = Ref{String}(REPO_ROOT)

function _resolve_lr_relative_path(raw)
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

if length(ARGS) < 1
    println("Usage: julia lr_engine/run_lr.jl <config_path> [result_path]")
    println("Example: julia lr_engine/run_lr.jl benchmarks/validation/P01_capacitated_lot_sizing/lr_config.json")
    exit(1)
end

cfg_path = ARGS[1]
_CONFIG_DIR[] = dirname(abspath(cfg_path))
res_path = length(ARGS) >= 2 ? _under_experiments(ARGS[2]) : _default_result_path(cfg_path)

cfg_raw = JSON.parse(read(cfg_path, String); dicttype=Dict{String, Any})

function to_dict(x)
    return x
end
function to_dict(x::Dict)
    return Dict{String,Any}(string(k) => to_dict(v) for (k,v) in x)
end
function to_dict(x::AbstractVector)
    return [to_dict(v) for v in x]
end

cfg = to_dict(cfg_raw)
_normalize_config_paths!(cfg)

let pr_cfg = get(cfg, "primal_recovery", Dict{String,Any}())
    gen_file = get(pr_cfg, "generated_file", nothing)
    if gen_file !== nothing
        gen_path = isabspath(string(gen_file)) ? string(gen_file) :
                   normpath(joinpath(REPO_ROOT, string(gen_file)))
        isfile(gen_path) || error("primal_recovery.generated_file not found: $gen_path")
        Base.include(Main, gen_path)
        Base.invokelatest(isdefined, Main, :generated_primal_recovery) ||
            error("generated_primal_recovery is not defined in $gen_path")
        register_generated_recovery!(Base.invokelatest(getglobal, Main, :generated_primal_recovery))
        clear_generated_improvement!()
        if Base.invokelatest(isdefined, Main, :generated_primal_improvement)
            improvement_fn = Base.invokelatest(
                getglobal, Main, :generated_primal_improvement)
            improvement_fn isa Function ||
                error("generated_primal_improvement is not a Function in $gen_path")
            register_generated_improvement!(improvement_fn)
            println("Generated primal improvement loaded: $gen_path")
        end
        println("Generated primal recovery loaded: $gen_path")
    end
end

result = run_lagrangian_relaxation(cfg)

function sanitize_for_json(x)
    if x isa Float64 && !isfinite(x)
        return nothing
    elseif x isa Dict
        return Dict(k => sanitize_for_json(v) for (k, v) in x)
    elseif x isa AbstractVector
        return [sanitize_for_json(v) for v in x]
    else
        return x
    end
end

mkpath(dirname(res_path))
open(res_path, "w") do io
    JSON.print(io, sanitize_for_json(result), 2)
end

println("LR result written to: $(res_path)")
