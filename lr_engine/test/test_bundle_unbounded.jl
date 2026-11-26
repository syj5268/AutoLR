load_tst_unbounded_npz(path) = (; n=2)

function build_tst_unbounded_model(data; name_constraints=true, optimizer=nothing)
    model = optimizer === nothing ? Model() : Model(optimizer)
    set_silent(model)
    @variable(model, x[1:data.n])
    @variable(model, 0 <= y[1:data.n] <= 5)
    demand = [@constraint(model, x[i] + y[i] >= 1, base_name = name_constraints ? "demand_$(i)" : "")
              for i in 1:data.n]
    cap = [@constraint(model, x[i] <= 10 + y[i], base_name = name_constraints ? "cap_$(i)" : "")
           for i in 1:data.n]
    @objective(model, Min, sum(x) + 2 * sum(y))
    return model, Dict{Symbol, Vector{Any}}(:demand => demand, :cap => cap)
end

register_benchmark!("tst_unbounded", load_tst_unbounded_npz, build_tst_unbounded_model)

function _unbounded_config(relax::Vector{String}; report::Bool=true)
    return Dict{String, Any}(
        "report_initial_unbounded" => report,
        "paper_id" => "tst_unbounded", "instance_path" => "unused.npz", "algorithm" => "bundle",
        "relaxation" => Dict{String, Any}("strategy" => "families",
                                          "families" => Dict{String, Any}("names" => relax)),
        "subproblem_solver" => Dict{String, Any}("solver_type" => "highs"),
        "multiplier_init" => Dict{String, Any}("method" => "zero"),
        "termination" => Dict{String, Any}("max_time_sec" => 5.0),
        "primal_recovery" => Dict{String, Any}("enabled" => false),
        "verbose" => false,
    )
end

@testset "first subproblem unbounded: a result, not an error" begin
    result = run_bundle_relaxation(_unbounded_config(["demand"]))
    @test result["status"] == "ok"
    @test_throws ErrorException run_bundle_relaxation(_unbounded_config(["demand"]; report=false))
    @test result["termination_reason"] == "subproblem_unbounded"
    @test result["best_dual_value"] === nothing
    @test isempty(result["dual_history"]) && isempty(result["iter_time_history"])
    @test result["iters"] == 0
    @test length(result["subproblem_time_history"]) == 1
    @test result["unbounded_variables"]["names"] == ["x[1]", "x[2]"]
    @test result["unbounded_variables"]["count"] == 2
    normal = run_bundle_relaxation(_unbounded_config(["cap"]))
    @test normal["termination_reason"] != "subproblem_unbounded"
    @test isfinite(normal["best_dual_value"])
    @test issubset(setdiff(keys(normal), ["unbounded_variables"]), keys(result))
    @test issubset(keys(normal["bundle"]), keys(result["bundle"]))
end

@testset "unbounded variable names fall back to the index" begin
    model = Model()
    @variable(model, a)
    v = @variable(model)
    @variable(model, 0 <= b)
    @objective(model, Min, a + v + b)
    lr = (; original_obj_expr=objective_function(model), n_dual=0, relaxed_violation_exprs=AffExpr[])
    @test _bundle_unbounded_variables(lr, Float64[], true) == ["a", "#$(JuMP.index(v).value)"]
    @test _bundle_unbounded_variables(lr, Float64[], false) == ["a", "#$(JuMP.index(v).value)", "b"]
end

load_tst_unbounded_one_block_npz(path) = (; n=3)

function build_tst_unbounded_one_block_model(data; name_constraints=true, optimizer=nothing)
    model = optimizer === nothing ? Model() : Model(optimizer)
    set_silent(model)
    @variable(model, x[1:data.n])
    @variable(model, 0 <= y[1:data.n] <= 5, Int)
    demand = [@constraint(model, x[i] + y[i] >= 1, base_name = name_constraints ? "demand_$(i)" : "")
              for i in 1:data.n]
    cap = [@constraint(model, x[i] <= 10 + y[i], base_name = name_constraints ? "cap_$(i)" : "")
           for i in 1:data.n]
    link = [@constraint(model, sum(y) <= 8, base_name = name_constraints ? "link_1" : "")]
    @objective(model, Min, sum(x) + 2 * sum(y))
    return model, Dict{Symbol, Vector{Any}}(:demand => demand, :cap => cap, :link => link)
end

register_benchmark!("tst_unbounded_one_block", load_tst_unbounded_one_block_npz,
                    build_tst_unbounded_one_block_model)

const _GUROBI_LICENSED = try
    Gurobi.Env()
    true
catch
    false
end

@testset "first subproblem unbounded on one block (Gurobi)" begin
    if !_GUROBI_LICENSED
        @info "Skipped: no Gurobi license"
        @test_skip false
    else
        config(report) = merge(_unbounded_config(["demand"]; report=report), Dict{String, Any}(
            "paper_id" => "tst_unbounded_one_block",
            "subproblem_solver" => Dict{String, Any}("solver_type" => "gurobi")))
        result = run_bundle_relaxation(config(true))
        @test result["termination_reason"] == "subproblem_unbounded"
        @test result["best_dual_value"] === nothing
        @test result["unbounded_variables"]["names"] == ["x[1]", "x[2]", "x[3]"]
        @test_throws Exception run_bundle_relaxation(config(false))
    end
end
