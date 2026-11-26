using JuMP
using MathOptInterface
const MOI_SD = MathOptInterface

struct IncidenceMatrix
    n_constraints::Int
    n_variables::Int
    vars_in_con::Vector{Vector{Int}}
    cons_of_var::Vector{Vector{Int}}
    con_senses::Vector{Symbol}
    con_rhs::Vector{Float64}
    var_is_binary::Vector{Bool}
    var_is_integer::Vector{Bool}
    var_names::Vector{String}
    con_names::Vector{String}
end

mutable struct UnionFind
    parent::Vector{Int}
    rank::Vector{Int}
end
UnionFind(n::Int) = UnionFind(collect(1:n), zeros(Int, n))
function uf_find!(uf::UnionFind, x::Int)::Int
    while uf.parent[x] != x
        uf.parent[x] = uf.parent[uf.parent[x]]
        x = uf.parent[x]
    end
    return x
end
function uf_union!(uf::UnionFind, x::Int, y::Int)
    rx, ry = uf_find!(uf, x), uf_find!(uf, y)
    rx == ry && return
    if uf.rank[rx] < uf.rank[ry]; uf.parent[rx] = ry
    elseif uf.rank[rx] > uf.rank[ry]; uf.parent[ry] = rx
    else uf.parent[ry] = rx; uf.rank[rx] += 1 end
end

function _sd_get_sense(S::Type)::Symbol
    S <: MOI_SD.EqualTo    && return :eq
    S <: MOI_SD.LessThan   && return :leq
    S <: MOI_SD.GreaterThan && return :geq
    return :unknown
end

function extract_incidence(model::JuMP.Model)::IncidenceMatrix
    vars      = JuMP.all_variables(model)
    var_names = [name(v) for v in vars]
    N         = length(vars)
    var_to_col = Dict{VariableRef, Int}(v => i for (i, v) in enumerate(vars))

    var_is_bin = [is_binary(v) for v in vars]
    var_is_int = [is_integer(v) for v in vars]

    vars_in_con = Vector{Vector{Int}}()
    cons_of_var = [Int[] for _ in 1:N]
    con_senses  = Symbol[]
    con_rhs     = Float64[]
    con_names   = String[]

    sorted_ctypes = sort(list_of_constraint_types(model), by=x -> string(x))
    con_idx = 0
    for (F, S) in sorted_ctypes
        F <: GenericAffExpr || continue
        sense = _sd_get_sense(S)
        sense == :unknown && continue
        for cref in all_constraints(model, F, S)
            con_idx += 1
            cname = name(cref)
            isempty(cname) && (cname = "c_$(con_idx)")
            con_obj = constraint_object(cref)
            cols = Int[]
            if con_obj.func isa AffExpr
                for (var, _) in con_obj.func.terms
                    haskey(var_to_col, var) || continue
                    ci = var_to_col[var]
                    push!(cols, ci)
                    push!(cons_of_var[ci], con_idx)
                end
            end
            sort!(unique!(cols))
            rhs_val = if S <: MOI_SD.EqualTo; con_obj.set.value
                      elseif S <: MOI_SD.LessThan; con_obj.set.upper
                      elseif S <: MOI_SD.GreaterThan; con_obj.set.lower
                      else 0.0 end
            push!(vars_in_con, cols)
            push!(con_senses, sense)
            push!(con_rhs, Float64(rhs_val))
            push!(con_names, cname)
        end
    end

    return IncidenceMatrix(
        con_idx, N,
        vars_in_con, cons_of_var,
        con_senses, con_rhs,
        var_is_bin, var_is_int,
        var_names, con_names,
    )
end
