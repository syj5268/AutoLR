function _collect_all_affine_constraints(model::JuMP.Model)
    crefs = []
    ctypes = list_of_constraint_types(model)
    sorted_ctypes = sort(ctypes, by=x -> string(x))
    for (F, S) in sorted_ctypes
        F <: GenericAffExpr || continue
        if S <: MOI.EqualTo || S <: MOI.LessThan || S <: MOI.GreaterThan
            append!(crefs, all_constraints(model, F, S))
        end
    end
    return crefs
end


function _extract_rhs(set)::Float64
    if set isa MOI.EqualTo
        return set.value
    elseif set isa MOI.LessThan
        return set.upper
    elseif set isa MOI.GreaterThan
        return set.lower
    else
        return 0.0
    end
end
