import Pkg

const LR_ROOT = normpath(joinpath(@__DIR__, ".."))
Pkg.activate(LR_ROOT; io=devnull)

using Test
using JuMP
using HiGHS
using MathOptInterface
const TEST_MOI = MathOptInterface

include(joinpath(LR_ROOT, "core", "types.jl"))
include(joinpath(LR_ROOT, "core", "constraint_utils.jl"))
include(joinpath(LR_ROOT, "core", "subproblem_identity.jl"))
include(joinpath(LR_ROOT, "core", "subproblem_telemetry.jl"))
include(joinpath(LR_ROOT, "core", "model.jl"))
include(joinpath(LR_ROOT, "core", "relaxation_analysis.jl"))
include(joinpath(LR_ROOT, "core", "run_control.jl"))
include(joinpath(LR_ROOT, "solvers", "solver_config.jl"))
include(joinpath(LR_ROOT, "algorithms", "bundle.jl"))
include(joinpath(LR_ROOT, "core", "paper_registry.jl"))

include("test_subproblem_identity.jl")
include("test_subproblem_telemetry.jl")
include("test_parallel_persistent.jl")
include("test_paper_registry.jl")
include("test_bundle_unbounded.jl")
