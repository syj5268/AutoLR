using JuMP
using MathOptInterface

function _validator_sense_rhs(set)
    if set isa MOI.LessThan
        return "leq", Float64(set.upper)
    elseif set isa MOI.GreaterThan
        return "geq", Float64(set.lower)
    elseif set isa MOI.EqualTo
        return "eq", Float64(set.value)
    else
        return "unknown", 0.0
    end
end

function validate_primal_candidate(mi::ModelInfo, candidate_variables;
                                   tol::Float64=1e-6,
                                   int_tol::Float64=1e-5,
                                   max_reported_violations::Int=200)::Dict{String,Any}
    result = Dict{String,Any}(
        "is_feasible" => false,
        "objective_value" => nothing,
        "total_violation" => 0.0,
        "missing_variables" => String[],
        "unknown_variables" => String[],
        "non_finite_variables" => String[],
        "domain_violations" => Any[],
        "bound_violations" => Any[],
        "violated_constraints" => Any[],
        "n_violated_constraints" => 0,
        "violated_constraints_truncated" => false,
        "objective_error" => nothing,
        "error" => nothing,
        "tolerance" => tol,
        "integrality_tolerance" => int_tol,
        "snapped_values" => Dict{String,Float64}(),
        "n_snapped" => 0,
    )

    if !(candidate_variables isa AbstractDict)
        result["error"] = "candidate variables is not a dictionary " *
                          "(got $(typeof(candidate_variables)))"
        result["total_violation"] = Inf
        return result
    end

    vals = Dict{String,Float64}()
    non_finite = String[]
    present = Set{String}()
    for (k, v) in candidate_variables
        ks = string(k)
        push!(present, ks)
        if v isa Real && isfinite(Float64(v))
            vals[ks] = Float64(v)
        else
            push!(non_finite, ks)
        end
    end
    sort!(non_finite)
    result["non_finite_variables"] = non_finite

    known = Set{String}(mi.variable_names)
    missing_vars = sort([vn for vn in mi.variable_names if !isempty(vn) && !(vn in present)])
    unknown_vars = sort([k for k in present if !(k in known)])
    result["missing_variables"] = missing_vars
    result["unknown_variables"] = unknown_vars

    structural_ok = isempty(missing_vars) && isempty(unknown_vars) && isempty(non_finite)
    if !structural_ok
        result["total_violation"] = Inf
        return result
    end

    snapped = Dict{String,Float64}()
    for v in mi.all_variables
        vn = name(v)
        (isempty(vn) || is_fixed(v)) && continue
        (is_binary(v) || is_integer(v)) || continue
        x = vals[vn]
        r = round(x)
        if r != x && abs(x - r) <= int_tol
            vals[vn] = r
            snapped[vn] = r
        end
    end
    result["snapped_values"] = snapped
    result["n_snapped"] = length(snapped)

    total_violation = 0.0

    domain_violations = Any[]
    bound_violations = Any[]
    for v in mi.all_variables
        vn = name(v)
        isempty(vn) && continue
        x = vals[vn]

        if is_fixed(v)
            fv = fix_value(v)
            if abs(x - fv) > tol
                push!(bound_violations, Dict{String,Any}(
                    "variable" => vn, "kind" => "fixed",
                    "value" => x, "bound" => fv,
                    "violation" => abs(x - fv)))
                total_violation += abs(x - fv)
            end
            continue
        end

        if is_binary(v)
            r = round(x)
            if abs(x - r) > tol || !(r == 0.0 || r == 1.0)
                push!(domain_violations, Dict{String,Any}(
                    "variable" => vn, "kind" => "binary", "value" => x,
                    "violation" => min(abs(x - 0.0), abs(x - 1.0))))
                total_violation += min(abs(x - 0.0), abs(x - 1.0))
            end
        elseif is_integer(v)
            r = round(x)
            if abs(x - r) > tol
                push!(domain_violations, Dict{String,Any}(
                    "variable" => vn, "kind" => "integer", "value" => x,
                    "violation" => abs(x - r)))
                total_violation += abs(x - r)
            end
        end

        if has_lower_bound(v)
            lb = lower_bound(v)
            if x < lb - tol
                push!(bound_violations, Dict{String,Any}(
                    "variable" => vn, "kind" => "lower", "value" => x,
                    "bound" => lb, "violation" => lb - x))
                total_violation += lb - x
            end
        end
        if has_upper_bound(v)
            ub = upper_bound(v)
            if x > ub + tol
                push!(bound_violations, Dict{String,Any}(
                    "variable" => vn, "kind" => "upper", "value" => x,
                    "bound" => ub, "violation" => x - ub))
                total_violation += x - ub
            end
        end
    end
    result["domain_violations"] = domain_violations
    result["bound_violations"] = bound_violations

    violated = Any[]
    n_violated = 0
    con_idx = 0
    for (F, S) in sort(list_of_constraint_types(mi.model), by=x -> string(x))
        F <: GenericAffExpr || continue
        for cref in all_constraints(mi.model, F, S)
            con_idx += 1
            con_obj = constraint_object(cref)
            con_obj.func isa AffExpr || continue
            lhs = _eval_affexpr(con_obj.func, vals)
            viol = _set_violation(lhs, con_obj.set)
            if viol > tol
                n_violated += 1
                total_violation += viol
                if length(violated) < max_reported_violations
                    sense_str, rhs = _validator_sense_rhs(con_obj.set)
                    cname = name(cref)
                    isempty(cname) && (cname = "c_$(con_idx)")
                    push!(violated, Dict{String,Any}(
                        "name" => cname, "sense" => sense_str,
                        "lhs" => lhs, "rhs" => rhs, "violation" => viol))
                end
            end
        end
    end
    result["violated_constraints"] = violated
    result["n_violated_constraints"] = n_violated
    result["violated_constraints_truncated"] = n_violated > length(violated)
    result["total_violation"] = total_violation

    obj_val = nothing
    try
        computed = _compute_objective_from_vars(mi, vals)
        if isfinite(computed)
            obj_val = computed
        else
            result["objective_error"] = "objective evaluated to non-finite value ($computed)"
        end
    catch e
        result["objective_error"] = "objective evaluation raised: " * sprint(showerror, e)
    end

    semantically_feasible = isempty(domain_violations) &&
                            isempty(bound_violations) &&
                            n_violated == 0
    result["is_feasible"] = semantically_feasible && obj_val !== nothing
    result["objective_value"] = result["is_feasible"] ? obj_val : nothing

    return result
end
