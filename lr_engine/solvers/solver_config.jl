using HiGHS
using Gurobi

function _get_optimizer(solver_type::String, time_limit::Union{Nothing,Real}=nothing)
    if lowercase(solver_type) == "gurobi"
        attrs = Pair{String,Any}["OutputFlag" => 0, "Threads" => 1]
        time_limit !== nothing && push!(attrs, "TimeLimit" => Float64(time_limit))
        return optimizer_with_attributes(Gurobi.Optimizer, attrs...)
    elseif lowercase(solver_type) == "highs"
        attrs = Pair{String,Any}["output_flag" => false, "random_seed" => 0, "threads" => 1]
        time_limit !== nothing && push!(attrs, "time_limit" => Float64(time_limit))
        return optimizer_with_attributes(HiGHS.Optimizer, attrs...)
    end
    error("Unknown subproblem_solver.solver_type \"$solver_type\": expected \"gurobi\" or \"highs\"")
end
