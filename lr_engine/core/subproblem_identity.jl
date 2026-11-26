using SHA

function _identity_float(value)::Float64
    number = Float64(value)
    isfinite(number) || throw(ArgumentError("subproblem identity requires finite model data"))
    return iszero(number) ? 0.0 : number
end

function _identity_bound(variable::VariableRef, side::Symbol)
    present = side == :lower ? has_lower_bound(variable) : has_upper_bound(variable)
    present || return side == :lower ? (:negative_infinity,) : (:positive_infinity,)
    value = side == :lower ? lower_bound(variable) : upper_bound(variable)
    return (:finite, _identity_float(value))
end

function _identity_variable(variable::VariableRef)
    if is_fixed(variable)
        return (:fixed, _identity_float(fix_value(variable)))
    end
    category = is_binary(variable) ? :binary : (is_integer(variable) ? :integer : :continuous)
    return (category, _identity_bound(variable, :lower), _identity_bound(variable, :upper))
end

function _identity_constraint_set(set)
    if set isa MOI.LessThan
        return (:less_than, _identity_float(set.upper))
    elseif set isa MOI.GreaterThan
        return (:greater_than, _identity_float(set.lower))
    elseif set isa MOI.EqualTo
        return (:equal_to, _identity_float(set.value))
    elseif set isa MOI.Interval
        return (
            :interval,
            _identity_float(set.lower),
            _identity_float(set.upper),
        )
    end
    throw(ArgumentError("unsupported subproblem constraint set"))
end

function _identity_local_interval_constraints(
    model::JuMP.Model,
    variable_to_local::Dict{VariableRef,Int},
)::Vector{Tuple}
    signatures = Tuple[]
    ctypes = sort(list_of_constraint_types(model), by=x -> string(x))
    for (F, S) in ctypes
        F <: GenericAffExpr || continue
        S <: MOI.Interval || continue
        for cref in all_constraints(model, F, S)
            object = constraint_object(cref)
            object.func isa AffExpr || throw(ArgumentError("subproblem constraint must be affine"))
            variables = collect(keys(object.func.terms))
            local_flags = [haskey(variable_to_local, variable) for variable in variables]
            any(local_flags) || continue
            all(local_flags) || throw(ArgumentError("interval constraint crosses subproblem blocks"))
            push!(signatures, _identity_constraint(cref, variable_to_local))
        end
    end
    return signatures
end

function _identity_constraint(cref, variable_to_local::Dict{VariableRef,Int})
    object = constraint_object(cref)
    object.func isa AffExpr || throw(ArgumentError("subproblem constraint must be affine"))
    terms = Tuple{Int,Float64}[]
    for (variable, coefficient) in object.func.terms
        local_index = get(variable_to_local, variable, 0)
        local_index > 0 || throw(ArgumentError("constraint references a variable outside its block"))
        push!(terms, (local_index, _identity_float(coefficient)))
    end
    sort!(terms, by=first)
    return (
        _identity_constraint_set(object.set),
        _identity_float(object.func.constant),
        Tuple(terms),
    )
end

function _subproblem_structural_signature(block::SubproblemBlock, lr::LagrangianModel)::Tuple
    try
        all_variables = JuMP.all_variables(lr.working_model)
        constraints = _collect_all_affine_constraints(lr.working_model)
        local_variables = [all_variables[index] for index in block.var_indices]
        variable_to_local = Dict(variable => index for (index, variable) in enumerate(local_variables))
        variable_signature = Tuple[_identity_variable(variable) for variable in local_variables]
        constraint_signature = Tuple[
            _identity_constraint(constraints[index], variable_to_local)
            for index in block.constraint_indices
        ]
        append!(constraint_signature, _identity_local_interval_constraints(
            lr.working_model,
            variable_to_local,
        ))
        context = SHA.SHA2_256_CTX()
        _update_subproblem_digest!(context, (variable_signature, constraint_signature))
        return (:subproblem_identity_v2, bytes2hex(SHA.digest!(context)))
    catch error
        error isa InterruptException && rethrow()
        return (:invalid_subproblem_identity, block.block_id)
    end
end

function _update_subproblem_digest!(context, value)
    stack = Any[value]
    while !isempty(stack)
        item = pop!(stack)
        if item isa Tuple
            SHA.update!(context, codeunits("T$(length(item));"))
            for index in length(item):-1:1
                push!(stack, item[index])
            end
        elseif item isa AbstractVector
            SHA.update!(context, codeunits("V$(length(item));"))
            for index in length(item):-1:1
                push!(stack, item[index])
            end
        elseif item isa Symbol
            SHA.update!(context, codeunits("S$(item);"))
        elseif item isa AbstractString
            SHA.update!(context, codeunits("s$(item);"))
        elseif item isa Bool
            SHA.update!(context, codeunits("B$(item);"))
        elseif item isa Integer
            SHA.update!(context, codeunits("I$(item);"))
        elseif item isa AbstractFloat
            SHA.update!(context, codeunits("F$(bitstring(Float64(item)));"))
        else
            SHA.update!(context, codeunits("O$(item);"))
        end
    end
    return context
end

function _subproblem_structural_digest(signature::Tuple)::String
    context = SHA.SHA2_256_CTX()
    _update_subproblem_digest!(context, signature)
    return bytes2hex(SHA.digest!(context))
end
