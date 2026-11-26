using Pkg
Pkg.activate(normpath(joinpath(@__DIR__, ".."));
             io = devnull)

using JuMP
using SparseArrays

include(joinpath(@__DIR__, "FeasibilityJump.jl"))
using .FeasibilityJump

const FAILURES = String[]

function check(name::String, ok::Bool, detail::String = "")
    println("[", ok ? "PASS" : "FAIL", "] ", name,
            isempty(detail) ? "" : " — $detail")
    ok || push!(FAILURES, name)
    return ok
end

isint(v; tol = 1e-6) = abs(v - round(v)) <= tol

println("=== 1. Small MILPs (array interface) ===")

res = feasibility_jump([1.0, 2.0], [1.0 1.0], [1.0], [:leq],
                       [0.0, 0.0], [1.0, 1.0], [true, true];
                       sense = :Max, timeout = 3.0)
feas_a = res.found &&
         res.solution[1] + res.solution[2] <= 1.0 + 1e-5 &&
         all(isint, res.solution)
check("(a) binary knapsack: feasible solution found", feas_a,
      "obj=$(res.objective), x=$(res.solution), " *
      "$(res.n_solutions) solution(s), terminated_by=$(res.terminated_by)")
check("(a) optimum (obj=2) reached", res.found && isapprox(res.objective, 2.0; atol = 1e-6),
      "obj=$(res.objective)")

res = feasibility_jump([1.0, 1.0], [1.0 1.0], [3.0], [:eq],
                       [0.0, 0.0], [5.0, 5.0], [true, true];
                       timeout = 3.0)
check("(b) equality constraint: feasible solution (obj=3) found",
      res.found && isapprox(res.objective, 3.0; atol = 1e-6) &&
      isapprox(res.solution[1] + res.solution[2], 3.0; atol = 1e-6) &&
      all(isint, res.solution),
      "obj=$(res.objective), x=$(res.solution)")

res = feasibility_jump([1.0], zeros(1, 1), [1.0], [:geq],
                       [0.0], [1.0], [true]; timeout = 3.0)
check("(c) trivially infeasible row detected",
      !res.found && res.terminated_by == :infeasible_row,
      "terminated_by=$(res.terminated_by)")

res = feasibility_jump([1.0, 1.0], [1.0 1.0; 1.0 -1.0], [3.0, 1.0], [:eq, :eq],
                       [0.0, 0.0], [5.0, 5.0], [true, true];
                       timeout = 3.0, x0 = [2.0, 1.0], stop_after_first = true)
check("(d) x0 warm start + stop_after_first",
      res.found && res.terminated_by == :stop_after_first &&
      isapprox(res.solution, [2.0, 1.0]; atol = 1e-6),
      "x=$(res.solution), terminated_by=$(res.terminated_by), " *
      "wall=$(round(res.wall_time_sec; digits=3))s")

res = feasibility_jump([0.0, 1.0],
                       [-1.5 1.0; 1.5 1.0], [-1.0, 2.0], [:geq, :geq],
                       [0.0, 0.0], [1.0, Inf], [true, false];
                       timeout = 3.0)
feas_e = res.found &&
         (-1.5 * res.solution[1] + res.solution[2] >= -1.0 - 1e-5) &&
         (1.5 * res.solution[1] + res.solution[2] >= 2.0 - 1e-5)
check("(e) mixed with an Inf-bound continuous variable", feas_e,
      "obj=$(res.objective), x=$(res.solution)")

res = feasibility_jump([1.0, 2.0], [1.0 1.0], [1.0], [:leq],
                       [0.0, 0.0], [1.0, 1.0], [true, true];
                       sense = :Max, timeout = 60.0, max_stall_effort = 1_000_000)
check("(f) effort_stall termination", res.found && res.terminated_by == :effort_stall,
      "terminated_by=$(res.terminated_by), effort=$(res.total_effort), " *
      "wall=$(round(res.wall_time_sec; digits=2))s")

res2 = feasibility_jump([1.0, 2.0], [1.0 1.0], [1.0], [:leq],
                        [0.0, 0.0], [1.0, 1.0], [true, true];
                        sense = :Max, timeout = 60.0, max_stall_effort = 1_000_000)
check("(g) effort termination is deterministic (identical twice)",
      res.solution == res2.solution && res.total_effort == res2.total_effort &&
      res.objective == res2.objective,
      "effort=$(res.total_effort) vs $(res2.total_effort)")

println()
println("=== 1b. Warm-start extension API ===")

res_none = feasibility_jump([1.0, 2.0], [1.0 1.0], [1.0], [:leq],
                            [0.0, 0.0], [1.0, 1.0], [true, true];
                            sense = :Max, timeout = 60.0,
                            max_total_effort = 500_000)
res_ones = feasibility_jump([1.0, 2.0], [1.0 1.0], [1.0], [:leq],
                            [0.0, 0.0], [1.0, 1.0], [true, true];
                            sense = :Max, timeout = 60.0,
                            max_total_effort = 500_000,
                            constraint_weights = [1.0])
check("(h) ŵ≡1 injected == not injected (bit-identical)",
      res_none.solution == res_ones.solution &&
      res_none.objective == res_ones.objective &&
      res_none.total_effort == res_ones.total_effort,
      "effort=$(res_none.total_effort) vs $(res_ones.total_effort)")

check("(i) weights of wrong length rejected",
      try
          feasibility_jump([1.0], ones(1, 1), [1.0], [:leq],
                           [0.0], [1.0], [true];
                           constraint_weights = [1.0, 2.0])
          false
      catch e
          e isa DimensionMismatch
      end)
check("(i) non-positive weights rejected",
      try
          feasibility_jump([1.0], ones(1, 1), [1.0], [:leq],
                           [0.0], [1.0], [true];
                           constraint_weights = [0.0])
          false
      catch e
          e isa ArgumentError
      end)

_inf_args = ([1.0, 1.0, 1.0],
             [1.0 1.0 1.0; 1.0 -1.0 0.0; 0.0 1.0 -1.0],
             [5.0, 3.0, 2.0], [:eq, :eq, :eq],
             [0.0, 0.0, 0.0], [10.0, 10.0, 10.0], [true, true, true])

res = feasibility_jump(_inf_args...; timeout = 60.0, max_total_effort = 500_000)
check("(j) n_bumps instrumentation (additive)", res.n_bumps > 0,
      "n_bumps=$(res.n_bumps), rescales=$(res.n_weight_rescales)")

res = feasibility_jump(_inf_args...; timeout = 60.0, max_total_effort = 500_000,
                       constraint_weights = [5.0, 1.0, 2.5],
                       weight_update = :multiplicative, gamma = 1.2)
check("(k) multiplicative + injected ŵ runs", res.n_bumps > 0,
      "n_bumps=$(res.n_bumps), terminated_by=$(res.terminated_by)")

res = feasibility_jump(_inf_args...; timeout = 60.0, max_total_effort = 500_000,
                       weight_update = :multiplicative, gamma = 2.0, m_cap = 4.0)
check("(l) m_cap saturation renormalization instrumentation", res.n_weight_rescales >= 1,
      "n_weight_rescales=$(res.n_weight_rescales), n_bumps=$(res.n_bumps)")

res = feasibility_jump([1.0, 1.0], [1.0 1.0], [3.0], [:eq],
                       [0.0, 0.0], [5.0, 5.0], [true, true];
                       timeout = 60.0, max_total_effort = 500_000,
                       constraint_weights = [3.0],
                       weight_update = :multiplicative)
check("(m) multiplicative mode: feasible solution found",
      res.found && isapprox(res.objective, 3.0; atol = 1e-6),
      "obj=$(res.objective), x=$(res.solution)")

println()
println("=== 1c. Row normalization ===")

A_test = [2.0 -4.0 0.0; 0.0 0.0 0.0; 1e6 0.5 0.0]
check("(n) row_norms values", row_norms(A_test) == [4.0, 0.0, 1e6],
      "α=$(row_norms(A_test))")

let ok = true
    for (a, b, λ, x) in (([2.0, -4.0], 3.0, 0.7, [1.5, -0.25]),
                         ([1e6, 0.5], 2e6, 1e-3, [1.9, 3.0]),
                         ([-0.01, 0.02], -0.005, 12.0, [0.4, 0.8]))
        α = maximum(abs, a)
        ã = a ./ α; b̃ = b / α; λ̃ = λ * α
        lhs = λ * (sum(a .* x) - b)
        rhs = λ̃ * (sum(ã .* x) - b̃)
        ok &= isapprox(lhs, rhs; rtol = 1e-12)
    end
    check("(o) λ(ax−b) == λ̃(ãx−b̃) (scale invariance)", ok)
end

_scaled_args = ([1.0, 1.0], [1e6 1e6], [3e6], [:eq],
                [0.0, 0.0], [5.0, 5.0], [true, true])
res_raw = feasibility_jump(_scaled_args...; timeout = 60.0,
                           max_total_effort = 500_000)
res_norm = feasibility_jump(_scaled_args...; timeout = 60.0,
                            max_total_effort = 500_000, row_normalize = true)
check("(p) large-coefficient row: solution found with normalization off",
      res_raw.found && isapprox(res_raw.objective, 3.0; atol = 1e-6),
      "obj=$(res_raw.objective)")
check("(p) large-coefficient row: solution found with normalization on (re-verified on original data)",
      res_norm.found && isapprox(res_norm.objective, 3.0; atol = 1e-6),
      "obj=$(res_norm.objective), x=$(res_norm.solution)")

res_norm2 = feasibility_jump(_scaled_args...; timeout = 60.0,
                             max_total_effort = 500_000, row_normalize = true)
check("(q) normalization determinism",
      res_norm.solution == res_norm2.solution &&
      res_norm.total_effort == res_norm2.total_effort)

res = feasibility_jump(_scaled_args...; timeout = 60.0,
                       max_total_effort = 500_000, row_normalize = true,
                       constraint_weights = [4.0],
                       weight_update = :multiplicative)
check("(r) normalization + ŵ + multiplicative combined",
      res.found && isapprox(res.objective, 3.0; atol = 1e-6),
      "obj=$(res.objective)")

println()
println("=== 2. Real instance P01 lot sizing (JuMP interface) ===")

repo_root = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(repo_root, "lr_engine", "core", "paper_registry.jl"))
p01_dir = joinpath(repo_root, "benchmarks", "validation", "P01_capacitated_lot_sizing")
include(joinpath(p01_dir, "model.jl"))

npz_path = joinpath(@__DIR__, "fixtures", "P01_small_10x24.npz")
@assert isfile(npz_path) "Test instance not found: $npz_path"
println("Instance: ", basename(npz_path))

model, _groups = build_paper_model("P01", npz_path)
println("$(num_variables(model)) variables")

res = feasibility_jump(model; timeout = 30.0, seed = 0)
check("P01: feasible solution found", res.found,
      "obj=$(res.objective), $(res.n_solutions) solution(s) ($(res.n_rejected) rejected), " *
      "wall=$(round(res.wall_time_sec; digits=1))s, terminated_by=$(res.terminated_by)")

if res.found
    point = Dict(zip(all_variables(model), res.solution))
    report = primal_feasibility_report(model, point)
    maxviol = isempty(report) ? 0.0 : maximum(values(report))
    check("P01: primal_feasibility_report violation ≤ 1e-4", maxviol <= 1e-4,
          "max violation = $maxviol ($(length(report)) entries)")
    check("P01: objective ≥ optimum (192655)", res.objective >= 192655 - 1e-6,
          "obj = $(res.objective)")
    check("P01: variables Dict returned",
          length(res.variables) == num_variables(model) &&
          haskey(res.variables, "y_1_1"),
          "y_1_1 = $(get(res.variables, "y_1_1", missing))")
end

println()
if isempty(FAILURES)
    println("All tests PASS")
else
    println("Failed tests: ", join(FAILURES, ", "))
    exit(1)
end
