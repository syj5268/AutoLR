@testset "task observations are closed and bounded" begin
    digest = repeat("a", 64)
    observation = _subproblem_task_observation(
        structural_digest=digest,
        structural_multiplicity=2,
        objective_multiplicity=2,
        solve_sec=0.25,
        termination="optimal",
        is_bound=false,
        execution_mode="serial",
    )
    @test observation["structural_digest"] == digest
    @test observation["solve_sec"] == 0.25
    @test_throws ArgumentError _subproblem_task_observation(
        structural_digest=digest,
        structural_multiplicity=2,
        objective_multiplicity=2,
        solve_sec=nothing,
        termination="optimal",
        is_bound=false,
        execution_mode="serial",
    )

    log = _new_subproblem_task_log()
    for _ in 1:(MAX_SUBPROBLEM_TASK_RECORDS + 2)
        _record_subproblem_task!(log, observation)
    end
    @test length(log["tasks"]) == MAX_SUBPROBLEM_TASK_RECORDS
    @test log["tasks_truncated"] == 2
    @test log["total_actual_solves"] == MAX_SUBPROBLEM_TASK_RECORDS + 2
    @test log["total_block_occurrences"] == 2 * (MAX_SUBPROBLEM_TASK_RECORDS + 2)

    no_budget = _subproblem_task_observation(
        structural_digest=digest,
        structural_multiplicity=2,
        objective_multiplicity=1,
        solve_sec=nothing,
        termination="no_budget",
        is_bound=false,
        execution_mode="serial",
    )
    no_budget_log = _new_subproblem_task_log()
    _record_subproblem_task!(no_budget_log, no_budget)
    @test no_budget_log["total_actual_solves"] == 0
    @test no_budget_log["total_block_occurrences"] == 1
end

function _solved_two_block_fixture(; objective_2::Float64=1.0, parallel::Bool=false)
    lr = _two_block_lr(objective_2=objective_2)
    decomposition = detect_decomposition(lr)
    detect_identical_blocks!(decomposition, lr)
    build_block_models!(decomposition, lr; optimizer=HiGHS.Optimizer)
    lr.decomposition = decomposition
    _, _, raw = solve_subproblem_decomposed!(
        lr,
        Float64[],
        decomposition;
        parallel=parallel,
        solver_type="highs",
    )
    return lr, raw
end

function _solved_two_block_raw(; objective_2::Float64=1.0, parallel::Bool=false)
    _, raw = _solved_two_block_fixture(objective_2=objective_2, parallel=parallel)
    return raw
end

@testset "final telemetry links bottlenecks to representative constraints" begin
    lr, raw = _solved_two_block_fixture()
    telemetry = new_subproblem_telemetry()
    record_subproblem_iteration!(telemetry, raw, 0)

    constraint_names = try
        final = finalize_subproblem_telemetry(telemetry, lr)
        get(final["groups"][1], "constraint_names", nothing)
    catch
        nothing
    end

    @test constraint_names == ["left_constraint"]
end

@testset "actual-solve telemetry follows numerical reuse" begin
    serial = _solved_two_block_raw()
    serial_tasks = serial["subproblem_tasks"]
    @test length(serial_tasks) == 1
    @test serial["decomposition_stats"]["n_solves"] == 1
    @test serial_tasks[1]["structural_multiplicity"] == 2
    @test serial_tasks[1]["objective_multiplicity"] == 2
    @test serial_tasks[1]["solve_sec"] >= 0.0
    @test serial_tasks[1]["termination"] == "optimal"
    @test serial_tasks[1]["is_bound"] === false
    @test serial_tasks[1]["execution_mode"] == "serial"
    @test length(serial_tasks[1]["structural_digest"]) == 64

    split = _solved_two_block_raw(objective_2=2.0)
    @test length(split["subproblem_tasks"]) == 2
    @test split["decomposition_stats"]["n_solves"] == 2
    @test all(task["objective_multiplicity"] == 1 for task in split["subproblem_tasks"])
end

@testset "parallel telemetry has the same closed semantics" begin
    parallel = _solved_two_block_raw(parallel=true)
    tasks = parallel["subproblem_tasks"]
    @test length(tasks) == 1
    @test tasks[1]["structural_multiplicity"] == 2
    @test tasks[1]["objective_multiplicity"] == 2
    @test tasks[1]["solve_sec"] >= 0.0
    @test tasks[1]["termination"] == "optimal"
    @test tasks[1]["execution_mode"] == "parallel"
end

@testset "cross-iteration telemetry preserves exact aggregates" begin
    digest = repeat("b", 64)
    sampled_task = _subproblem_task_observation(
        structural_digest=digest,
        structural_multiplicity=4,
        objective_multiplicity=2,
        solve_sec=0.1,
        termination="optimal",
        is_bound=false,
        execution_mode="parallel",
    )
    raw = Dict{String,Any}(
        "subproblem_tasks" => [sampled_task],
        "tasks_truncated" => 2,
        "subproblem_phase_wall_sec" => 0.2,
        "subproblem_task_aggregates" => Dict{String,Any}(
            "total_actual_solves" => 3,
            "total_block_occurrences" => 4,
            "total_task_solve_sec" => 0.6,
            "termination_counts" => Dict(category => (category == "optimal" ? 3 : 0) for category in _SUBPROBLEM_TERMINATIONS),
            "groups" => [Dict{String,Any}(
                "structural_digest" => digest,
                "structural_multiplicity" => 4,
                "planned_task_count" => 3,
                "actual_solve_count" => 3,
                "total_block_occurrences" => 4,
                "total_task_solve_sec" => 0.6,
                "solve_seconds" => [0.1, 0.2, 0.3],
                "termination_counts" => Dict(category => (category == "optimal" ? 3 : 0) for category in _SUBPROBLEM_TERMINATIONS),
            )],
        ),
    )

    telemetry = new_subproblem_telemetry()
    record_subproblem_iteration!(telemetry, raw, 3)
    final = finalize_subproblem_telemetry(telemetry, nothing)
    @test final["schema_version"] == 2
    @test final["iterations_observed"] == 1
    @test final["total_actual_solves"] == 3
    @test final["total_block_occurrences"] == 4
    @test final["total_task_solve_sec"] == 0.6
    @test final["total_phase_wall_sec"] == 0.2
    @test final["tasks_truncated"] == 2
    @test length(final["tasks"]) == 1
    @test final["tasks"][1]["iteration_index"] == 3
    @test !haskey(final["groups"][1], "solve_seconds")
    @test final["groups"][1]["median_subproblem_solve_sec"] == 0.2
    @test final["groups"][1]["p90_subproblem_solve_sec"] == 0.3
    @test final["groups"][1]["max_subproblem_solve_sec"] == 0.3
    @test final["median_subproblem_solve_sec"] == 0.2
    @test final["p90_subproblem_solve_sec"] == 0.3
    @test final["max_subproblem_solve_sec"] == 0.3

    encoded = JSON.json(final)
    decoded = JSON.parse(encoded)
    @test decoded["total_actual_solves"] == 3
    @test !occursin("NaN", encoded)
    @test !occursin("Inf", encoded)
end
