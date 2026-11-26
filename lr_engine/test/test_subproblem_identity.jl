function _two_block_lr(;
    coefficient_1::Float64=2.0,
    coefficient_2::Float64=2.0,
    sense_1::Symbol=:leq,
    sense_2::Symbol=:leq,
    rhs_1::Float64=5.0,
    rhs_2::Float64=5.0,
    category_1::Symbol=:continuous,
    category_2::Symbol=:continuous,
    lower_1::Union{Nothing,Float64}=0.0,
    lower_2::Union{Nothing,Float64}=0.0,
    upper_1::Union{Nothing,Float64}=10.0,
    upper_2::Union{Nothing,Float64}=10.0,
    objective_1::Float64=1.0,
    objective_2::Float64=1.0,
    interval_lower_1::Float64=1.0,
    interval_lower_2::Float64=1.0,
)
    model = Model()
    @variable(model, x[1:2])
    set_name(x[1], "left_global_101")
    set_name(x[2], "right_global_909")

    for (variable, category, lower, upper) in (
        (x[1], category_1, lower_1, upper_1),
        (x[2], category_2, lower_2, upper_2),
    )
        category == :binary && set_binary(variable)
        category == :integer && set_integer(variable)
        lower !== nothing && set_lower_bound(variable, lower)
        upper !== nothing && set_upper_bound(variable, upper)
    end

    function add_constraint(variable, coefficient, sense, rhs, constraint_name)
        cref = if sense == :leq
            @constraint(model, coefficient * variable <= rhs)
        elseif sense == :geq
            @constraint(model, coefficient * variable >= rhs)
        elseif sense == :interval
            interval_lower = variable == x[1] ? interval_lower_1 : interval_lower_2
            @constraint(model, coefficient * variable in MOI.Interval(interval_lower, rhs))
        else
            @constraint(model, coefficient * variable == rhs)
        end
        set_name(cref, constraint_name)
    end
    add_constraint(x[1], coefficient_1, sense_1, rhs_1, "left_constraint")
    add_constraint(x[2], coefficient_2, sense_2, rhs_2, "right_constraint")
    @objective(model, Min, objective_1 * x[1] + objective_2 * x[2])

    variables = all_variables(model)
    original = ModelInfo(
        model,
        "",
        :Min,
        variables,
        name.(variables),
        count(is_binary, variables),
        count(is_integer, variables),
        count(v -> !is_binary(v) && !is_integer(v), variables),
        0,
        0,
        Set{String}(),
        ConstraintData[],
    )
    return LagrangianModel(
        original,
        model,
        ConstraintData[],
        AffExpr[],
        objective_function(model),
        0,
        nothing,
    )
end

function _identity_groups(lr::LagrangianModel)
    decomposition = detect_decomposition(lr)
    @test decomposition.n_blocks == 2
    detect_identical_blocks!(decomposition, lr)
    return sort(collect(values(decomposition.identical_groups)), by=first)
end

function _identity_signatures(lr::LagrangianModel)
    decomposition = detect_decomposition(lr)
    return [
        _subproblem_structural_signature(block, lr)
        for block in decomposition.blocks
    ]
end

@testset "identical blocks require the complete local model" begin
    @test _identity_groups(_two_block_lr()) == [[1, 2]]
    @test _identity_groups(_two_block_lr(coefficient_2=3.0)) == [[1], [2]]

    @test _identity_groups(_two_block_lr(sense_2=:geq)) == [[1], [2]]
    @test _identity_groups(_two_block_lr(rhs_2=6.0)) == [[1], [2]]
    @test _identity_groups(_two_block_lr(category_2=:integer)) == [[1], [2]]
    @test _identity_groups(_two_block_lr(lower_2=1.0)) == [[1], [2]]
    @test _identity_groups(_two_block_lr(upper_2=9.0)) == [[1], [2]]

    @test _identity_groups(_two_block_lr(sense_1=:interval, sense_2=:interval)) == [[1, 2]]
    @test _identity_groups(_two_block_lr(
        sense_1=:interval,
        sense_2=:interval,
        interval_lower_2=2.0,
    )) == [[1], [2]]
end

@testset "structural digests are stable" begin
    same = _identity_signatures(_two_block_lr())
    changed = _identity_signatures(_two_block_lr(coefficient_2=3.0))
    left_digest = _subproblem_structural_digest(same[1])
    @test left_digest == _subproblem_structural_digest(same[2])
    @test left_digest != _subproblem_structural_digest(changed[2])
    @test length(left_digest) == 64
    @test all(isxdigit, left_digest)
end

@testset "objective identity includes the current dual penalty" begin
    left = SubproblemBlock(1, [1], ["left"], [1], Dict(1 => 1.0), [(1, 1, 1.0)])
    right = SubproblemBlock(2, [2], ["right"], [2], Dict(1 => 1.0), [(1, 1, -1.0)])
    decomposition = DecompositionInfo(
        [left, right],
        2,
        Dict(1 => [1, 2]),
        [1],
        Dict{Int,JuMP.Model}(),
        Dict{Int,Vector{VariableRef}}(),
        Dict(1 => (1, 1), 2 => (2, 1)),
        true,
    )

    @test collect(values(_fingerprint_groups_for_bids(decomposition, [1, 2], [0.0], :Min))) == [[1, 2]]
    split_groups = sort(collect(values(_fingerprint_groups_for_bids(decomposition, [1, 2], [1.0], :Min))), by=first)
    @test split_groups == [[1], [2]]
end
