import Pkg
const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
Pkg.activate(joinpath(REPO_ROOT, "lr_engine"); io=devnull)

using JSON
using JuMP
const MOI = JuMP.MOI

include(joinpath(REPO_ROOT, "lr_engine", "core", "constraint_utils.jl"))
include(joinpath(REPO_ROOT, "lr_engine", "core", "paper_registry.jl"))

model_file, paper_id, npz, out = ARGS[1], ARGS[2], ARGS[3], ARGS[4]
include(model_file)
haskey(PAPER_REGISTRY, paper_id) ||
    error("model.jl did not call register_benchmark!(\"$paper_id\", ...); registered: $(collect(keys(PAPER_REGISTRY)))")

t0 = time()
model, groups = build_paper_model(paper_id, npz; name_constraints=true)
build_sec = time() - t0

function describe_groups(model, groups)
    all_cons = _collect_all_affine_constraints(model)
    in_group = Set{Any}()
    group_out = Dict{String,Any}()
    duplicates = 0
    for (key, refs) in groups
        names = String[]
        for ref in refs
            ref in in_group && (duplicates += 1)
            push!(in_group, ref)
            push!(names, name(ref))
        end
        group_out[string(key)] = Dict("rows" => length(refs), "names" => names)
    end
    ungrouped = [name(c) for c in all_cons if !(c in in_group)]
    return all_cons, group_out, duplicates, ungrouped
end
all_cons, group_out, duplicates, ungrouped = describe_groups(model, groups)

vars = all_variables(model)
payload = Dict(
    "paper_id" => paper_id,
    "instance" => npz,
    "build_sec" => build_sec,
    "n_variables" => length(vars),
    "n_binary" => count(is_binary, vars),
    "n_integer" => count(is_integer, vars),
    "n_constraints" => length(all_cons),
    "objective_sense" => string(objective_sense(model)),
    "groups" => group_out,
    "rows_in_several_groups" => duplicates,
    "ungrouped_constraints" => length(ungrouped),
    "ungrouped_sample" => ungrouped[1:min(end, 10)],
    "unnamed_constraints" => count(c -> isempty(name(c)), all_cons),
)
open(out, "w") do io
    JSON.print(io, payload)
end
