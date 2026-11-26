using JuMP
using MathOptInterface
const MOI = MathOptInterface


struct ConstraintData
    index::Int
    name::String
    sense::Symbol
    rhs::Float64
    n_vars::Int
end

struct ModelInfo
    model::JuMP.Model
    filepath::String
    objective_sense::Symbol
    all_variables::Vector{VariableRef}
    variable_names::Vector{String}
    binary_count::Int
    integer_count::Int
    continuous_count::Int
    free_count::Int
    fixed_count::Int
    discrete_var_names::Set{String}
    constraint_data::Vector{ConstraintData}
end

struct RelaxByIndices
    indices::Vector{Int}
end

struct RelaxByGroups
    group_keys::Vector{Symbol}
    groups::Dict
end


struct SubproblemBlock
    block_id::Int
    var_indices::Vector{Int}
    var_names::Vector{String}
    constraint_indices::Vector{Int}
    obj_coefficients::Dict{Int, Float64}
    dual_contributions::Vector{Tuple{Int, Int, Float64}}
end

mutable struct DecompositionInfo
    blocks::Vector{SubproblemBlock}
    n_blocks::Int
    identical_groups::Dict{Int, Vector{Int}}
    unique_block_ids::Vector{Int}
    block_models::Dict{Int, JuMP.Model}
    block_local_vars::Dict{Int, Vector{VariableRef}}
    var_to_block::Dict{Int, Tuple{Int, Int}}
    is_decomposed::Bool
end


mutable struct LagrangianModel
    original::ModelInfo
    working_model::JuMP.Model
    relaxed_data::Vector{ConstraintData}
    relaxed_violation_exprs::Vector{AffExpr}
    original_obj_expr::AffExpr
    n_dual::Int
    decomposition::Union{Nothing, DecompositionInfo}
end
