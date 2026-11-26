# FeasibilityJump — Julia wrapper

A wrapper that makes the C++ reference implementation of Feasibility Jump (FJ), a
**primal heuristic that quickly finds feasible solutions** of MILPs, usable from Julia.

- Algorithm: Luteberget & Sartor, *Feasibility Jump: an LP-free Lagrangian MIP
  heuristic*, Math. Prog. Computation (2023). Winner of the MIP 2022 Computational
  Competition.
- Upstream code: <https://github.com/SINTEF/feasibilityjump>
  (commit `b74f4aa`, 2022-10-13, MIT license — see `LICENSE.feasibilityjump`)
- `feasibilityjump.hh` is the upstream header plus optional extensions (per-row initial
  weights, a multiplicative weight update, saturation renormalization, instrumentation
  counters). With the default settings it behaves as upstream.

FJ is not an exact solver: it is a local search that "jumps" one variable at a time
in the direction that reduces constraint violation, so its purpose is to **produce
feasible solutions quickly**. It gives no optimality guarantee, and failing to find a
solution does not prove infeasibility.

## Use in the paper

FJ is called in two places, and neither affects Dual AUC:

- once after every Phase 1 LR run, outside the 120 s budget, from the aggregate
  primal point with the smallest violation of the relaxed rows
  (`primal_recovery: {enabled: false, at_end: true, method: "feasibility_jump",
  fj_final_timeout: 60}` in
  [`relaxation_design/configs/base.json`](../../relaxation_design/configs/base.json));
- in the FJ+$`\bar x`$-RINS baseline of the primal-heuristic experiment (Section 5):
  FJ with seed 0, decay 1.0 and the call's time limit, stopped at its first feasible
  solution, which $\bar x$-RINS then improves (`fj_xbar` in
  [`primal_heuristic/artifacts.py`](../../primal_heuristic/artifacts.py)).

The weight extensions are off in both.

## Files

| File | Role |
|---|---|
| `feasibilityjump.hh` | the algorithm (upstream + optional extensions). Compare with upstream commit `b74f4aa` to see this repository's changes |
| `fj_shim.cc` | adapter wrapping the C++ class in C functions (for Julia `ccall`) |
| `build.sh` | compiles `feasibilityjump.hh` + `fj_shim.cc` into `libfj.dylib` (macOS) / `libfj.so` (Linux) |
| `FeasibilityJump.jl` | Julia module — automatic build (recompiles when a source is newer than the library) + array/JuMP interfaces + solution re-verification |
| `test_fj.jl` | tests — small MILPs, the weight API, and a small P01 instance |
| `LICENSE.feasibilityjump` | copy of the upstream MIT license |

## Build

Nothing to do — the first call to `feasibility_jump()` runs `build.sh` automatically
if the library is missing. To build manually:

```bash
bash lr_engine/feasibility_jump/build.sh
```

Requirements: a C++17 compiler (Xcode Command Line Tools on macOS, g++ on Linux).
The compiled `libfj.*` is machine code, so it is built on each machine and is not
committed (it is in `.gitignore`).

## Usage

JuMP is required, so run it in the `lr_engine` environment.

```julia
using Pkg; Pkg.activate("lr_engine")
include("lr_engine/feasibility_jump/FeasibilityJump.jl")
using .FeasibilityJump
```

### (1) JuMP model interface

```julia
include("lr_engine/core/paper_registry.jl")
include("benchmarks/validation/P01_capacitated_lot_sizing/model.jl")
model, groups = build_paper_model("P01",
    "benchmarks/validation/P01_capacitated_lot_sizing/instances/medium/P01_75_90_0.90_1.npz")

res = feasibility_jump(model; timeout = 30.0)

res.found        # whether a feasible solution was found
res.objective    # its objective value
res.variables    # Dict("y_1_1" => 1.0, ...) variable name → value
res.solution     # vector of values in all_variables(model) order
```

### (2) Array interface

```julia
# min/max c'x  s.t.  Ax {≤,≥,=} b,  lb ≤ x ≤ ub,  x_j ∈ ℤ if integer[j]
res = feasibility_jump(c, A, b, senses, lb, ub, integer;
                       sense = :Min, timeout = 10.0)
```

- `A`: m×n matrix (dense or sparse), `senses`: vector of `:leq`/`:geq`/`:eq`
- for variables without bounds pass `±Inf` (handled internally)

### Main keyword arguments

| Keyword | Default | Description |
|---|---|---|
| `timeout` | `10.0` | time limit (s). Required, since FJ has no termination of its own |
| `seed` | `0` | random seed. If no solution is found, retrying with another seed often helps |
| `decay` | `1.0` | constraint weight decay. The upstream CLI's `-e` option is `0.999` |
| `x0` | `nothing` | initial values (e.g. an LR subproblem solution). Used after bound clamping and integer rounding |
| `stop_after_first` | `false` | stop at the first feasible solution |
| `max_total_effort` | `nothing` | cap on FJ's total internal work (effort). Deterministic — the same seed gives the same result on any machine. ≤1e9 recommended (int limit) |
| `max_stall_effort` | `nothing` | effort cap since the last improvement (upstream CLI default 1e8) |
| `relax_continuous` | `false` | relax continuous variables to their bounds and search only integer variables |
| `inf_bound` | `1e9` | stand-in value for ±Inf bounds (see "Numerical safeguards") |
| `feas_tol` | `1e-5` | re-verification tolerance. Integer coordinates are rounded, then bounds, constraints and objective are evaluated on the rounded x |
| `objective_cutoff` | `nothing` | objective of an external incumbent — only strictly better solutions are reported |
| `objective_weight` | `0.0` | initial FJ objectiveWeight (upstream: 0) |
| `objective_weight_growth` | `:additive` | `:geometric` makes objectiveWeight grow by γ as well. Only with `:multiplicative` |
| `constraint_weights` | `nothing` | per-row initial weights ŵ. If not given, all 1.0 (upstream behavior) |
| `weight_update` | `:additive` | GLS weight update: `:additive` (upstream, w += inc) / `:multiplicative` (w ×= γ) |
| `gamma` | `1.2` | growth rate of the `:multiplicative` mode |
| `m_cap` | `1e6` | saturation limit of m = w/ŵ in `:multiplicative` mode (renormalized when exceeded) |

The return value also includes `n_bumps` (local minima reached), `n_weight_rescales`,
`n_solutions` (solutions that passed verification), `n_rejected` (solutions discarded
by verification), `wall_time_sec` and `terminated_by`.

For repeated calls on one model, `feasibility_jump(model; cache=true, ...)` keeps the
extracted problem, or `p = extract_problem(model)` extracts it once and
`feasibility_jump(p; ...)` reuses it.

## LR primal recovery (optional)

The LR engine can call FJ for a primal bound during or after a run
([`../core/model.jl`](../core/model.jl), `recover_primal`). The paper's runs keep the
in-loop recovery off and use only the `at_end` call above. The `primal_recovery` block
of an LR config controls it:

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | in-loop primal recovery on or off |
| `method` | `"feasibility_jump"` | `"feasibility_jump"` uses FJ; `"fj_xbar"` is the FJ+$`\bar x`$-RINS baseline; `"xbar_rins_rens"` is $\bar x$-RINS/RENS; `"agent_generated"` runs a generated program (`generated_file`) |
| `frequency` | `10` | in-loop recovery period. `1` = every iteration, `0` = in-loop off |
| `at_end` | `false` | (bundle only) one recovery from the aggregate primal after the loop ends; runs even when `enabled` is `false` |
| `fj_timeout` | `1.0` | FJ time limit per call (s) |
| `fj_final_timeout` | — | timeout of the `at_end` recovery (defaults to `fj_timeout`) |
| `fj_seed` | `0` | FJ seed; call k uses `fj_seed + k` |
| `fj_decay` | `1.0` | FJ weight decay |
| `fj_feas_tol` | `1e-6` | re-verification tolerance |
| `fj_stop_after_first` | `false` | stop at the first feasible solution |
| `fj_skip_unchanged_seed` | `true` | skip a call whose input equals the previous call's |
| `fj_max_total_effort` / `fj_max_stall_effort` | — | deterministic effort caps (see above) |

x0 is the LR solution the call receives (the subproblem solution in the loop, the
aggregate primal at the end). FJ runs with ŵ ≡ 1 and the additive update. Every
reported solution is re-verified on the original data.

## Numerical safeguards (where this wrapper differs from the upstream CLI)

Upstream FJ updates constraint left-hand sides and objective values incrementally.
When a variable passes through a very large value (the stand-in for an infinite bound,
e.g. 1e20), the rounding error at that magnitude stays in the incremental state and a
solution that violates constraints can be reported as feasible. This wrapper therefore:

1. Clamps ±Inf bounds to **1e9** instead of 1e20 (adjustable with `inf_bound`).
   Increase it for problems whose solution values can exceed 1e9.
2. **Re-verifies every solution FJ reports against the original data** (bounds,
   integrality, constraints) and recomputes the objective, so a solution returned with
   `found=true` has always passed verification. A rejected solution (failed
   verification, or a true objective that is not an improvement) is signaled to C++
   through bit 2 of the callback return value, which restores FJ's `bestObjective`;
   reports are then blocked for `max(nnz, n)·2^k` effort (k = consecutive rejections,
   at most 10) so the same solution is not reported again at every step.
3. Upstream leaves `Problem::nNonzeros` and `nBumps` uninitialized, so the shim's
   `fj_create` constructs the solver with placement new on zero-filled memory. This
   keeps effort-based termination deterministic.

## Algorithm limitations

- **Cases unreachable by jump moves**: FJ only jumps to a value that satisfies some
  constraint with the other variables fixed. For example, the unique solution (2,1) of
  `x1+x2==3, x1-x2==1, x integer` is never reached from a cold start. Providing `x0`
  helps in such cases.
- Performance varies with the seed and `decay`; the upstream CLI runs several settings
  in parallel.
- Only linear objectives and scalar affine constraints (`==`, `<=`, `>=`) are
  supported.
- The `timeout` of the first call includes Julia compilation time; treat the first call
  as a warm-up when timeouts are very short.

## Tests

```bash
julia lr_engine/feasibility_jump/test_fj.jl
```

Covers small MILPs (inequality, equality, `:Max`, infeasible, warm start, infinite
bounds), the weight API (ŵ ≡ 1 gives the same result as no weights, input validation,
saturation renormalization), row normalization, and a small P01
instance whose solution is checked independently with
`JuMP.primal_feasibility_report`.
