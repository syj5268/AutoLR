function _decomposed(lr; parallel::Bool)
    d = detect_decomposition(lr)
    detect_identical_blocks!(d, lr)
    build_block_models!(d, lr; optimizer=HiGHS.Optimizer)
    lr.decomposition = d
    return d
end

@testset "owners are assigned largest first to the least-loaded worker" begin
    @test _assign_owners([10, 1, 1, 1], 2) == [1, 2, 2, 2]
    @test _assign_owners([5, 5, 5, 5], 4) |> sort == [1, 2, 3, 4]
    @test _assign_owners(Int[], 3) == Int[]
end

@testset "parallel path on persistent models matches serial" begin
    for (o1, o2) in ((-1.0, -1.0), (-1.0, -2.0), (-3.0, 1.0))
        lr_s = _two_block_lr(objective_1=o1, objective_2=o2)
        ds = _decomposed(lr_s; parallel=false)
        obj_s, g_s, _ = solve_subproblem_decomposed!(lr_s, Float64[], ds; solver_type="highs")

        lr_p = _two_block_lr(objective_1=o1, objective_2=o2)
        dp = _decomposed(lr_p; parallel=true)
        for _ in 1:3
            obj_p, g_p, raw_p = solve_subproblem_decomposed!(lr_p, Float64[], dp; parallel=true,
                                                              solver_type="highs")
            @test obj_p ≈ obj_s
            @test g_p ≈ g_s
            @test raw_p["subproblem_tasks"][1]["execution_mode"] == "parallel"
        end
    end
end

@testset "a diverging group member gets one model, made once" begin
    lr = _two_block_lr(objective_1=-1.0, objective_2=-2.0)
    d = _decomposed(lr; parallel=true)
    solve_subproblem_decomposed!(lr, Float64[], d; parallel=true, solver_type="highs")
    state = _PARALLEL_STATES[d]
    models_after_first = Dict(k => objectid(v[1]) for (k, v) in state.models)
    @test length(models_after_first) == 2
    solve_subproblem_decomposed!(lr, Float64[], d; parallel=true, solver_type="highs")
    @test Dict(k => objectid(v[1]) for (k, v) in state.models) == models_after_first
    rep = only(keys(d.block_models))
    @test objectid(state.models[rep][1]) == objectid(d.block_models[rep])
end
