"""
__ID__ -- __NAME__

Template example: capacitated facility location (CFL).  Replace the loader and
the builder with your own formulation, keeping the conventions below.

Sets and data (from the npz written by generator/generate.py)
  I = 1:n_facilities, J = 1:n_customers
  f[i] fixed opening cost, c[i,j] cost of serving customer j from i,
  d[j] demand, s[i] capacity

Variables
  y[i] in {0,1}   facility i is open
  x[i,j] in [0,1] share of customer j served by facility i

Model
  min  sum_i f[i] y[i] + sum_{i,j} c[i,j] x[i,j]
  s.t. demand:     sum_i x[i,j] == 1               for j in J
       capacity:   sum_j d[j] x[i,j] <= s[i] y[i]  for i in I
       open_serve: x[i,j] <= y[i]                  for i in I, j in J

Conventions AutoLR relies on (see docs/new_formulation.md)
  * Function names carry the benchmark id (load___ID___npz, build___ID___model):
    every model.jl is included into the same Julia session.
  * One constraint FAMILY = one key of `groups` = one constraint-name prefix.
    Each row is added by a JuMP constraint macro inside a `for` loop over the
    family's index sets, named "<key>_<i>_<j>..." through `base_name` (see the
    builder below).  The LLM reads exactly that: the constraint expression,
    the `for` header and the objective.
  * A family key is a lower-case name whose last `_` part is not an index-like
    token: `demand`, `capacity`, `flow_balance`, `c3` are fine; `cap_t1` is not.
  * Bounds and integrality belong on @variable, not in constraints.
  * Every constraint belongs to exactly one group.
"""

using NPZ

function load___ID___npz(path::String)::Dict{String, Any}
    raw = npzread(path)
    n_fac = Int(raw["n_facilities"])
    n_cus = Int(raw["n_customers"])
    return Dict{String, Any}(
        "I" => collect(1:n_fac),
        "J" => collect(1:n_cus),
        "f" => Float64.(raw["f"]),            # (n_facilities,)
        "c" => Float64.(raw["c"]),            # (n_facilities, n_customers)
        "d" => Float64.(raw["d"]),            # (n_customers,)
        "s" => Float64.(raw["s"]),            # (n_facilities,)
    )
end

function build___ID___model(data::Dict{String, Any};
                            name_constraints::Bool=true,
                            optimizer=nothing)
    I, J = data["I"], data["J"]
    f, c, d, s = data["f"], data["c"], data["d"], data["s"]

    model = optimizer === nothing ? Model() : Model(optimizer)

    y = @variable(model, [i in I], Bin, base_name = name_constraints ? "y" : "")
    x = @variable(model, [i in I, j in J], lower_bound = 0.0, upper_bound = 1.0,
                  base_name = name_constraints ? "x" : "")

    @objective(model, Min,
        sum(f[i] * y[i] for i in I) + sum(c[i, j] * x[i, j] for i in I for j in J))

    demand_refs = Any[]
    capacity_refs = Any[]
    open_serve_refs = Any[]

    # every customer is served
    for j in J
        cname = name_constraints ? "demand_$(j)" : ""
        ref = @constraint(model, sum(x[i, j] for i in I) == 1, base_name = cname)
        push!(demand_refs, ref)
    end

    # an open facility serves at most its capacity
    for i in I
        cname = name_constraints ? "capacity_$(i)" : ""
        ref = @constraint(model, sum(d[j] * x[i, j] for j in J) <= s[i] * y[i], base_name = cname)
        push!(capacity_refs, ref)
    end

    # only an open facility serves
    for i in I, j in J
        cname = name_constraints ? "open_serve_$(i)_$(j)" : ""
        ref = @constraint(model, x[i, j] <= y[i], base_name = cname)
        push!(open_serve_refs, ref)
    end

    groups = Dict{Symbol, Vector{Any}}(
        :demand => demand_refs,
        :capacity => capacity_refs,
        :open_serve => open_serve_refs,
    )
    return model, groups
end

register_benchmark!("__ID__", load___ID___npz, build___ID___model)
