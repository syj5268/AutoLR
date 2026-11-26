module FeasibilityJump
using Libdl
using SparseArrays
using LinearAlgebra: dot
using JuMP
const MOI = JuMP.MOI

export feasibility_jump, ensure_built!, extract_problem, FJProblem, row_norms,
       cached_problem, var_key

include(normpath(joinpath(@__DIR__, "..", "core", "constraint_utils.jl")))


const _LIB_EXT = Sys.isapple() ? "dylib" : "so"

_lib_path() = joinpath(@__DIR__, "libfj." * _LIB_EXT)

function ensure_built!()
    lib = _lib_path()
    srcs = [joinpath(@__DIR__, f)
            for f in ("feasibilityjump.hh", "fj_shim.cc", "build.sh")]
    stale = isfile(lib) && any(s -> isfile(s) && mtime(s) > mtime(lib), srcs)
    if !isfile(lib) || stale
        @info "FeasibilityJump: compiling the library (build.sh)" *
              (stale ? " — sources are newer than the library" : "")
        run(`bash $(joinpath(@__DIR__, "build.sh"))`)
        isfile(lib) || error("$lib was not created after running build.sh")
    end
    return lib
end

struct _Handles
    create::Ptr{Cvoid}
    add_var::Ptr{Cvoid}
    add_constraint::Ptr{Cvoid}
    solve::Ptr{Cvoid}
    destroy::Ptr{Cvoid}
    get_stats::Ptr{Cvoid}
    set_incumbent::Ptr{Cvoid}
    set_objective_weight_growth::Ptr{Cvoid}
end

const _HANDLES = Ref{Union{_Handles, Nothing}}(nothing)

function _handles()::_Handles
    h = _HANDLES[]
    h === nothing || return h
    dl = Libdl.dlopen(ensure_built!())
    h = _Handles(Libdl.dlsym(dl, :fj_create),
                 Libdl.dlsym(dl, :fj_add_var),
                 Libdl.dlsym(dl, :fj_add_constraint),
                 Libdl.dlsym(dl, :fj_solve),
                 Libdl.dlsym(dl, :fj_destroy),
                 Libdl.dlsym(dl, :fj_get_stats),
                 Libdl.dlsym(dl, :fj_set_incumbent),
                 Libdl.dlsym(dl, :fj_set_objective_weight_growth))
    _HANDLES[] = h
    return h
end


mutable struct _SolveState
    deadline::Float64
    stop_after_first::Bool
    feas_tol::Float64
    max_total_effort::Float64
    max_stall_effort::Float64
    c::Vector{Float64}
    At::SparseMatrixCSC{Float64, Int}
    b::Vector{Float64}
    senses::Vector{Symbol}
    lb::Vector{Float64}
    ub::Vector{Float64}
    integer::Vector{Bool}
    sense_max::Bool
    found::Bool
    best_obj::Float64
    best_sol::Vector{Float64}
    n_solutions::Int
    n_rejected::Int
    n_not_improving::Int
    last_total_effort::Int
    terminated_by::Symbol
end

function _verify_solution(st::_SolveState, x::Vector{Float64})::Bool
    tol = st.feas_tol
    n = length(x)
    for j in 1:n
        if st.integer[j]
            abs(x[j] - round(x[j])) <= tol || return false
            x[j] = round(x[j])
        end
        x[j] >= st.lb[j] - tol || return false
        x[j] <= st.ub[j] + tol || return false
    end
    rv = rowvals(st.At)
    nz = nonzeros(st.At)
    for i in 1:length(st.b)
        lhs = 0.0
        for k in nzrange(st.At, i)
            lhs += nz[k] * x[rv[k]]
        end
        s = st.senses[i]
        viol = s === :leq ? lhs - st.b[i] :
               s === :geq ? st.b[i] - lhs :
               abs(lhs - st.b[i])
        viol <= tol || return false
    end
    return true
end

const _CB_TERMINATE = Cint(1)
const _CB_REJECT = Cint(2)

function _solve_callback(obj::Cdouble, sol::Ptr{Cdouble}, n::Cint,
                         total_effort::Cint, stall_effort::Cint,
                         user::Ptr{Cvoid})::Cint
    st = unsafe_pointer_to_objref(user)::_SolveState
    st.last_total_effort = Int(total_effort)
    flag = Cint(0)
    if sol != C_NULL
        x = copy(unsafe_wrap(Array, sol, Int(n)))
        if _verify_solution(st, x)
            true_obj = dot(st.c, x)
            better = st.sense_max ? (true_obj > st.best_obj) : (true_obj < st.best_obj)
            if better
                st.found = true
                st.best_obj = true_obj
                st.best_sol = x
                st.n_solutions += 1
                if st.stop_after_first
                    st.terminated_by = :stop_after_first
                    return _CB_TERMINATE
                end
            else
                st.n_not_improving += 1
                flag = _CB_REJECT
            end
        else
            st.n_rejected += 1
            flag = _CB_REJECT
        end
    end
    if total_effort >= st.max_total_effort
        st.terminated_by = :max_effort
        return flag | _CB_TERMINATE
    end
    if stall_effort >= st.max_stall_effort
        st.terminated_by = :effort_stall
        return flag | _CB_TERMINATE
    end
    if time() >= st.deadline
        st.terminated_by = :timeout
        return flag | _CB_TERMINATE
    end
    return flag
end


const _SENSE_CODE = Dict{Symbol, Cint}(:eq => 0, :leq => 1, :geq => 2)

_trivial_row_ok(s::Symbol, rhs::Float64, tol::Float64) =
    s === :leq ? (0.0 <= rhs + tol) :
    s === :geq ? (0.0 >= rhs - tol) :
    (abs(rhs) <= tol)

function row_norms(A::AbstractMatrix{<:Real})::Vector{Float64}
    At = SparseMatrixCSC{Float64, Int}(sparse(transpose(A)))
    return _row_norms_t(At, size(A, 1))
end

function _row_norms_t(At::SparseMatrixCSC{Float64, Int}, m::Int)::Vector{Float64}
    nz = nonzeros(At)
    return Float64[isempty(nzrange(At, i)) ? 0.0 :
                   maximum(k -> abs(nz[k]), nzrange(At, i))
                   for i in 1:m]
end

function feasibility_jump(c::AbstractVector{<:Real},
                          A::AbstractMatrix{<:Real},
                          b::AbstractVector{<:Real},
                          senses::AbstractVector{Symbol},
                          lb::AbstractVector{<:Real},
                          ub::AbstractVector{<:Real},
                          integer::AbstractVector{Bool};
                          sense::Symbol = :Min,
                          timeout::Real = 10.0,
                          seed::Integer = 0,
                          verbosity::Integer = 0,
                          decay::Real = 1.0,
                          relax_continuous::Bool = false,
                          x0::Union{Nothing, AbstractVector{<:Real}} = nothing,
                          stop_after_first::Bool = false,
                          max_total_effort::Union{Nothing, Real} = nothing,
                          max_stall_effort::Union{Nothing, Real} = nothing,
                          inf_bound::Real = 1.0e9,
                          feas_tol::Real = 1.0e-5,
                          constraint_weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
                          weight_update::Symbol = :additive,
                          gamma::Real = 1.2,
                          m_cap::Real = 1.0e6,
                          row_normalize::Bool = false,
                          objective_cutoff::Union{Nothing, Real} = nothing,
                          objective_weight::Real = 0.0,
                          objective_weight_growth::Symbol = :additive,
                          _At::Union{Nothing, SparseMatrixCSC{Float64, Int}} = nothing)
    t0 = time()
    n = length(c)
    m = length(b)
    size(A) == (m, n) ||
        throw(DimensionMismatch("A must be $(m)×$(n) (got $(size(A)))"))
    length(lb) == n && length(ub) == n && length(integer) == n ||
        throw(DimensionMismatch("c/lb/ub/integer must have the same length"))
    length(senses) == m ||
        throw(DimensionMismatch("senses must have the same length as b"))
    sense in (:Min, :Max) || throw(ArgumentError("sense must be :Min or :Max"))
    all(haskey(_SENSE_CODE, s) for s in senses) ||
        throw(ArgumentError("elements of senses must be :leq/:geq/:eq"))
    (x0 === nothing || length(x0) == n) ||
        throw(DimensionMismatch("x0 length must equal the number of variables"))
    weight_update in (:additive, :multiplicative) ||
        throw(ArgumentError("weight_update must be :additive or :multiplicative"))
    objective_weight_growth in (:additive, :geometric) ||
        throw(ArgumentError("objective_weight_growth must be :additive or :geometric"))
    (objective_weight_growth === :additive || weight_update === :multiplicative) ||
        throw(ArgumentError("objective_weight_growth=:geometric " *
                            "can only be used with weight_update=:multiplicative"))
    if constraint_weights !== nothing
        length(constraint_weights) == m ||
            throw(DimensionMismatch("constraint_weights length must equal the number of constraints m"))
        all(w -> isfinite(w) && w > 0, constraint_weights) ||
            throw(ArgumentError("constraint_weights must all be finite positive numbers"))
    end

    csign = sense === :Max ? -1.0 : 1.0
    cvec = Float64[Float64(v) for v in c]
    lbc = Float64[max(Float64(v), -Float64(inf_bound)) for v in lb]
    ubc = Float64[min(Float64(v), Float64(inf_bound)) for v in ub]
    bvec = Float64[Float64(v) for v in b]
    At = _At !== nothing ? _At : SparseMatrixCSC{Float64, Int}(sparse(transpose(A)))
    size(At) == (n, m) || throw(DimensionMismatch("_At must be the transpose of A"))

    best0 = objective_cutoff !== nothing ? Float64(objective_cutoff) :
            (sense === :Max ? -Inf : Inf)
    st = _SolveState(Inf, stop_after_first, Float64(feas_tol),
                     max_total_effort === nothing ? Inf : Float64(max_total_effort),
                     max_stall_effort === nothing ? Inf : Float64(max_stall_effort),
                     cvec, At, bvec, collect(senses), lbc, ubc, collect(integer),
                     sense === :Max,
                     false, best0, Float64[], 0, 0, 0, 0, :exhausted)

    h = _handles()
    solver = ccall(h.create, Ptr{Cvoid},
                   (Cint, Cint, Cdouble, Cint, Cdouble, Cdouble),
                   seed, verbosity, decay,
                   weight_update === :multiplicative ? 1 : 0,
                   Float64(gamma), Float64(m_cap))
    n_bumps = Ref{Clonglong}(0)
    n_weight_rescales = Ref{Clonglong}(0)
    n_reports_rejected = Ref{Clonglong}(0)
    t_solve = t0
    try
        if objective_cutoff !== nothing || objective_weight != 0
            ccall(h.set_incumbent, Cvoid, (Ptr{Cvoid}, Cdouble, Cdouble), solver,
                  objective_cutoff === nothing ? Inf : csign * Float64(objective_cutoff),
                  Float64(objective_weight))
        end
        if objective_weight_growth === :geometric
            ccall(h.set_objective_weight_growth, Cvoid, (Ptr{Cvoid}, Cint), solver, 1)
        end
        for j in 1:n
            ccall(h.add_var, Cint, (Ptr{Cvoid}, Cint, Cdouble, Cdouble, Cdouble),
                  solver, integer[j] ? 1 : 0, lbc[j], ubc[j], csign * cvec[j])
        end

        rv = rowvals(At)
        nz = nonzeros(At)
        for i in 1:m
            r = nzrange(At, i)
            if isempty(r)
                _trivial_row_ok(senses[i], bvec[i], Float64(feas_tol)) && continue
                @warn "Constraint $i: all coefficients are 0 but the right-hand side contradicts it — the problem is infeasible"
                return (found = false,
                        objective = sense === :Max ? -Inf : Inf,
                        solution = Float64[], n_solutions = 0, n_rejected = 0,
                        total_effort = 0,
                        n_bumps = 0, n_weight_rescales = 0,
                        n_not_improving = 0, n_reports_rejected = 0,
                        setup_time_sec = time() - t0,
                        wall_time_sec = time() - t0,
                        terminated_by = :infeasible_row)
            end
            idxs = Cint[rv[k] - 1 for k in r]
            coeffs = Float64[nz[k] for k in r]
            rhs_i = bvec[i]
            if row_normalize
                α = maximum(abs, coeffs)
                if α > 0
                    coeffs ./= α
                    rhs_i /= α
                end
            end
            w_i = constraint_weights === nothing ? 1.0 :
                  Float64(constraint_weights[i])
            ccall(h.add_constraint, Cint,
                  (Ptr{Cvoid}, Cint, Cdouble, Cint, Ptr{Cint}, Ptr{Cdouble}, Cint,
                   Cdouble),
                  solver, _SENSE_CODE[senses[i]], rhs_i,
                  length(idxs), idxs, coeffs, relax_continuous ? 1 : 0, w_i)
        end

        cb = @cfunction(_solve_callback, Cint,
                        (Cdouble, Ptr{Cdouble}, Cint, Cint, Cint, Ptr{Cvoid}))
        init = x0 === nothing ? Float64[] :
               Float64[integer[j] ? round(clamp(Float64(x0[j]), lbc[j], ubc[j])) :
                       clamp(Float64(x0[j]), lbc[j], ubc[j]) for j in 1:n]
        t_solve = time()
        st.deadline = t_solve + Float64(timeout)
        GC.@preserve st init begin
            ccall(h.solve, Cvoid, (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cvoid}, Ptr{Cvoid}),
                  solver, x0 === nothing ? C_NULL : pointer(init),
                  cb, pointer_from_objref(st))
        end
        ccall(h.get_stats, Cvoid,
              (Ptr{Cvoid}, Ptr{Clonglong}, Ptr{Clonglong}, Ptr{Clonglong}),
              solver, n_bumps, n_weight_rescales, n_reports_rejected)
    finally
        ccall(h.destroy, Cvoid, (Ptr{Cvoid},), solver)
    end

    if st.n_rejected > 0
        @warn "FeasibilityJump: $(st.n_rejected) solution(s) reported by FJ failed re-verification and " *
              "were discarded (numerical error in the upstream incremental computation; reduce inf_bound or " *
              "check variables with large bounds)" maxlog = 1
    end

    return (found = st.found,
            objective = st.found ? st.best_obj : (sense === :Max ? -Inf : Inf),
            solution = st.best_sol,
            n_solutions = st.n_solutions,
            n_rejected = st.n_rejected,
            total_effort = st.last_total_effort,
            n_bumps = Int(n_bumps[]),
            n_weight_rescales = Int(n_weight_rescales[]),
            n_not_improving = st.n_not_improving,
            n_reports_rejected = Int(n_reports_rejected[]),
            setup_time_sec = t_solve - t0,
            wall_time_sec = time() - t0,
            terminated_by = st.terminated_by)
end


_moi_sense(::MOI.EqualTo{Float64}) = :eq
_moi_sense(::MOI.LessThan{Float64}) = :leq
_moi_sense(::MOI.GreaterThan{Float64}) = :geq

var_key(nm::AbstractString, i::Int)::String = isempty(nm) ? "x[$i]" : String(nm)
_var_key(v::VariableRef, i::Int) = var_key(name(v), i)

struct FJProblem
    c::Vector{Float64}
    A::SparseMatrixCSC{Float64, Int}
    b::Vector{Float64}
    senses::Vector{Symbol}
    lb::Vector{Float64}
    ub::Vector{Float64}
    integer::Vector{Bool}
    sense::Symbol
    obj_offset::Float64
    var_names::Vector{String}
    row_names::Vector{String}
    At::SparseMatrixCSC{Float64, Int}
    row_norm::Vector{Float64}
end

function FJProblem(c, A, b, senses, lb, ub, integer, sense, obj_offset,
                   var_names, row_names)
    At = SparseMatrixCSC{Float64, Int}(sparse(transpose(A)))
    return FJProblem(c, A, b, senses, lb, ub, integer, sense, obj_offset,
                     var_names, row_names, At, _row_norms_t(At, size(A, 1)))
end

function extract_problem(model::JuMP.Model)::FJProblem
    vars = all_variables(model)
    n = length(vars)
    vidx = Dict{VariableRef, Int}(v => i for (i, v) in enumerate(vars))

    lb = fill(-Inf, n)
    ub = fill(Inf, n)
    intv = fill(false, n)
    for (i, v) in enumerate(vars)
        if is_fixed(v)
            lb[i] = ub[i] = fix_value(v)
        else
            has_lower_bound(v) && (lb[i] = lower_bound(v))
            has_upper_bound(v) && (ub[i] = upper_bound(v))
        end
        if is_binary(v)
            lb[i] = max(lb[i], 0.0)
            ub[i] = min(ub[i], 1.0)
            intv[i] = true
        elseif is_integer(v)
            intv[i] = true
        end
    end

    obj_sense = objective_sense(model) == MOI.MAX_SENSE ? :Max : :Min
    f = objective_function(model)
    f isa Union{VariableRef, AffExpr} ||
        throw(ArgumentError("FJ supports only linear objectives (got $(typeof(f)))"))
    af = convert(AffExpr, f)
    c = zeros(n)
    for (coef, v) in linear_terms(af)
        c[vidx[v]] += coef
    end
    obj_offset = af.constant

    crefs = _collect_all_affine_constraints(model)
    m = length(crefs)
    Is = Int[]
    Js = Int[]
    Vs = Float64[]
    b = zeros(m)
    senses = Vector{Symbol}(undef, m)
    row_names = Vector{String}(undef, m)
    for (i, cref) in enumerate(crefs)
        co = constraint_object(cref)
        senses[i] = _moi_sense(co.set)
        b[i] = _extract_rhs(co.set) - co.func.constant
        cn = name(cref)
        row_names[i] = isempty(cn) ? "c_$i" : cn
        for (coef, v) in linear_terms(co.func)
            push!(Is, i)
            push!(Js, vidx[v])
            push!(Vs, coef)
        end
    end
    A = sparse(Is, Js, Vs, m, n)

    var_names = String[_var_key(v, i) for (i, v) in enumerate(vars)]
    return FJProblem(c, A, b, senses, lb, ub, intv, obj_sense, obj_offset,
                     var_names, row_names)
end

row_norms(p::FJProblem) = p.row_norm

function feasibility_jump(p::FJProblem; objective_cutoff = nothing, kwargs...)
    cutoff = objective_cutoff === nothing ? nothing :
             Float64(objective_cutoff) - p.obj_offset
    res = feasibility_jump(p.c, p.A, p.b, p.senses, p.lb, p.ub, p.integer;
                           sense = p.sense, objective_cutoff = cutoff, _At = p.At,
                           kwargs...)
    variables = res.found ?
        Dict{String, Float64}(p.var_names[i] => res.solution[i]
                              for i in eachindex(p.var_names)) :
        Dict{String, Float64}()
    objective = res.found ? res.objective + p.obj_offset : res.objective
    return (; res..., objective, variables)
end

const _PROBLEM_CACHE_MAX = 4
const _PROBLEM_CACHE = Pair{JuMP.Model, FJProblem}[]

function cached_problem(model::JuMP.Model)::FJProblem
    i = findfirst(kv -> kv.first === model, _PROBLEM_CACHE)
    if i !== nothing
        kv = _PROBLEM_CACHE[i]
        deleteat!(_PROBLEM_CACHE, i)
        push!(_PROBLEM_CACHE, kv)
        return kv.second
    end
    p = extract_problem(model)
    push!(_PROBLEM_CACHE, model => p)
    length(_PROBLEM_CACHE) > _PROBLEM_CACHE_MAX && popfirst!(_PROBLEM_CACHE)
    return p
end

function feasibility_jump(model::JuMP.Model; cache::Bool = false, kwargs...)
    p = cache ? cached_problem(model) : extract_problem(model)
    return feasibility_jump(p; kwargs...)
end

end
