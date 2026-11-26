import Pkg
Pkg.activate(@__DIR__; io=devnull)

using JSON
using JuMP
using MathOptInterface

const MOI = MathOptInterface

function requested_help(args::Vector{String})::Bool
    return any(arg -> arg == "--help" || arg == "-h", args)
end

function solver_version(solver::String)::String
    try
        if solver == "gurobi"
            a = Ref{Cint}(); b = Ref{Cint}(); c = Ref{Cint}()
            ccall((:GRBversion, Gurobi.libgurobi), Cvoid,
                  (Ptr{Cint}, Ptr{Cint}, Ptr{Cint}), a, b, c)
            return string(a[], ".", b[], ".", c[])
        elseif solver == "highs"
            return string(Highs_version())
        end
    catch
        return "unknown"
    end
    return "unknown"
end


function requested_solver(args::Vector{String})::Union{Nothing, String}
    requested_help(args) && return nothing
    for arg in args
        if startswith(arg, "--solver=")
            return lowercase(split(arg, "=", limit=2)[2])
        end
    end
    return "gurobi"
end

const SOLVER_FOR_THIS_RUN = requested_solver(ARGS)

if SOLVER_FOR_THIS_RUN == "gurobi"
    try
        @eval using Gurobi
    catch e
        error("Solver package Gurobi is not available. Install it or pass --solver=highs. Original error: $e")
    end
elseif SOLVER_FOR_THIS_RUN == "highs"
    try
        @eval using HiGHS
    catch e
        error("Solver package HiGHS is not available. Install it or pass --solver=gurobi. Original error: $e")
    end
elseif SOLVER_FOR_THIS_RUN !== nothing
    error("Unsupported solver '$(SOLVER_FOR_THIS_RUN)'. Supported solvers: gurobi, highs.")
end

function usage()
    println("""
    Usage:
      julia solve_npz.jl <npz_path> <result_json> [options]

    Options:
      --paper-id=P01        Override the benchmark id. By default the id in the benchmark.json
                            of the benchmark folder that holds the npz file.
      --solver=gurobi       Solver package to use: gurobi or highs. Default: gurobi.
      --time-limit=3600     Solver time limit in seconds. Default: 3600.
      --threads=1           Solver thread count when supported. Default: 1.
      --verbose             Show solver output. Default: false.
      --name-constraints    Name variables/constraints in paper builder. Default: true.
      --no-name-constraints Disable names in paper builder.
      --help                Show this message.
    """)
end

function parse_args(args::Vector{String})::Dict{String, Any}
    opts = Dict{String, Any}(
        "paper_id" => nothing,
        "solver" => "gurobi",
        "time_limit" => 300.0,
        "threads" => 1,
        "verbose" => false,
        "name_constraints" => true,
    )
    positional = String[]

    for arg in args
        if arg == "--help" || arg == "-h"
            opts["help"] = true
        elseif startswith(arg, "--paper-id=")
            opts["paper_id"] = split(arg, "=", limit=2)[2]
        elseif startswith(arg, "--solver=")
            opts["solver"] = lowercase(split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--time-limit=")
            opts["time_limit"] = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--threads=")
            opts["threads"] = parse(Int, split(arg, "=", limit=2)[2])
        elseif arg == "--verbose"
            opts["verbose"] = true
        elseif arg == "--name-constraints"
            opts["name_constraints"] = true
        elseif arg == "--no-name-constraints"
            opts["name_constraints"] = false
        elseif startswith(arg, "--")
            error("Unknown option: $arg")
        else
            push!(positional, arg)
        end
    end

    opts["positional"] = positional
    return opts
end

function normalize_paper_id(paper_id::AbstractString)::String
    id = String(strip(paper_id))
    isempty(id) && error("paper id is empty")
    return id
end

function infer_paper_id(npz_path::String)::String
    dir = dirname(abspath(npz_path))
    while dirname(dir) != dir
        meta = joinpath(dir, "benchmark.json")
        isfile(meta) && return string(JSON.parsefile(meta)["id"])
        dir = dirname(dir)
    end
    error("Could not infer the benchmark id of $npz_path: no benchmark.json in a folder above it. " *
          "Pass --paper-id=<id> (e.g. --paper-id=P01).")
end

function include_registered_papers!()
    include(joinpath(@__DIR__, "core", "paper_registry.jl"))
    include(joinpath(@__DIR__, "..", "benchmarks", "registry.jl"))
end

function make_optimizer(solver::String; time_limit::Float64, threads::Int, verbose::Bool)
    if solver == "gurobi"
        optimizer_constructor = () -> Gurobi.Optimizer()
        attrs = Pair{String, Any}[
            "TimeLimit" => time_limit,
            "Threads" => threads,
        ]
        if !verbose
            push!(attrs, "OutputFlag" => 0)
        end
        return optimizer_with_attributes(optimizer_constructor, attrs...)
    elseif solver == "highs"
        optimizer_constructor = () -> HiGHS.Optimizer()
        return optimizer_with_attributes(
            optimizer_constructor,
            "time_limit" => time_limit,
            "threads" => threads,
            "output_flag" => verbose,
        )
    else
        error("Unsupported solver '$solver'. Supported solvers: gurobi, highs.")
    end
end

function objective_sense_string(model::JuMP.Model)::String
    sense = objective_sense(model)
    if sense == MOI.MIN_SENSE
        return "Min"
    elseif sense == MOI.MAX_SENSE
        return "Max"
    else
        return "Feasibility"
    end
end

function num_constraints(model::JuMP.Model)::Int
    total = 0
    for (F, S) in list_of_constraint_types(model)
        total += length(all_constraints(model, F, S))
    end
    return total
end

function try_value(f)
    try
        return f()
    catch
        return nothing
    end
end

function compute_lp_gap_percent(lp_obj, reference)
    (lp_obj === nothing || reference === nothing) && return nothing
    (isfinite(lp_obj) && isfinite(reference)) || return nothing
    reference == 0 && return nothing
    return abs(lp_obj - reference) / abs(reference) * 100
end

function solve_lp_relaxation!(model::JuMP.Model)
    lp = Dict{String, Any}(
        "lp_termination_status" => nothing,
        "lp_objective_value" => nothing,
        "lp_solve_time_sec" => nothing,
    )
    undo = nothing
    try
        undo = relax_integrality(model)
        lp_start_time = time()
        optimize!(model)
        lp["lp_solve_time_sec"] = time() - lp_start_time
        lp["lp_termination_status"] = string(termination_status(model))
        lp["lp_objective_value"] = has_values(model) ? try_value(() -> objective_value(model)) : nothing
    catch e
        lp["lp_error"] = sprint(showerror, e)
    finally
        undo === nothing || try_value(undo)
    end
    return lp
end

function sanitize_for_json(x)
    if x isa AbstractFloat && !isfinite(x)
        return nothing
    elseif x isa Dict
        return Dict(string(k) => sanitize_for_json(v) for (k, v) in x)
    elseif x isa AbstractVector
        return [sanitize_for_json(v) for v in x]
    else
        return x
    end
end

include_registered_papers!()

function main()
    total_start_time = time()

    opts = parse_args(ARGS)
    if get(opts, "help", false)
        usage()
        return
    end

    positional = opts["positional"]
    if length(positional) != 2
        usage()
        error("Expected <npz_path> and <result_json>.")
    end

    npz_path = positional[1]
    result_path = positional[2]
    isfile(npz_path) || error("NPZ file not found: $npz_path")

    paper_id = opts["paper_id"] === nothing ? infer_paper_id(npz_path) : normalize_paper_id(opts["paper_id"])
    if !haskey(PAPER_REGISTRY, paper_id)
        supported = join(sort(collect(keys(PAPER_REGISTRY))), ", ")
        error("No registered builder for paper_id '$paper_id'. Registered paper ids: $supported")
    end

    solver = opts["solver"]
    time_limit = Float64(opts["time_limit"])
    threads = Int(opts["threads"])
    verbose = Bool(opts["verbose"])
    name_constraints = Bool(opts["name_constraints"])

    optimizer = make_optimizer(solver; time_limit=time_limit, threads=threads, verbose=verbose)

    println("Building the $paper_id model from $npz_path")
    build_start_time = time()
    model, groups = build_paper_model(
        paper_id,
        npz_path;
        name_constraints=name_constraints,
        optimizer=optimizer,
    )
    model_build_time = time() - build_start_time

    n_vars = length(all_variables(model))
    n_cons = num_constraints(model)
    group_counts = Dict(string(k) => length(v) for (k, v) in groups)

    println("Solving with $solver for time_limit=$(time_limit)s, threads=$threads")
    start_time = time()
    optimize!(model)
    solve_time = time() - start_time
    total_wall_time = time() - total_start_time

    has_solution = has_values(model)
    term_status = termination_status(model)
    mip_primal_status = string(primal_status(model))
    mip_dual_status = string(dual_status(model))
    mip_objective = has_solution ? try_value(() -> objective_value(model)) : nothing
    mip_bound = try_value(() -> objective_bound(model))
    mip_relative_gap = try_value(() -> relative_gap(model))

    println("Solving LP relaxation")
    lp_result = solve_lp_relaxation!(model)
    lp_gap_reference = term_status == MOI.OPTIMAL ? "objective_value" : "objective_bound"
    reference_value = term_status == MOI.OPTIMAL ? mip_objective : mip_bound
    lp_gap_percent = compute_lp_gap_percent(lp_result["lp_objective_value"], reference_value)

    result = Dict{String, Any}(
        "status" => "ok",
        "paper_id" => paper_id,
        "instance" => npz_path,
        "solver" => solver,
        "solver_version" => solver_version(solver),
        "time_limit_sec" => time_limit,
        "threads" => threads,
        "wall_time_sec" => solve_time,
        "solve_time_sec" => solve_time,
        "model_build_time_sec" => model_build_time,
        "total_wall_time_sec" => total_wall_time,
        "objective_sense" => objective_sense_string(model),
        "termination_status" => string(term_status),
        "primal_status" => mip_primal_status,
        "dual_status" => mip_dual_status,
        "has_solution" => has_solution,
        "objective_value" => mip_objective,
        "objective_bound" => mip_bound,
        "relative_gap" => mip_relative_gap,
        "num_variables" => n_vars,
        "num_constraints" => n_cons,
        "group_counts" => group_counts,
    )
    merge!(result, lp_result)
    result["lp_gap_percent"] = lp_gap_percent
    result["lp_gap_reference"] = lp_gap_reference

    result_dir = dirname(result_path)
    if !isempty(result_dir)
        mkpath(result_dir)
    end
    open(result_path, "w") do io
        JSON.print(io, sanitize_for_json(result), 2)
    end

    println("Done. termination_status=$(result["termination_status"]), objective_value=$(result["objective_value"])")
    if term_status == MOI.OPTIMAL
        println("Optimal total_wall_time_sec=$(result["total_wall_time_sec"])")
    end
    println("Wrote result: $result_path")
end

main()
