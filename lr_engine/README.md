# LR engine (Julia)

The shared computational environment of AutoLR (paper, Section 3 and the
appendix "Modular LR engine"): given a MILP and a set of constraint rows to
dualize, it builds the Lagrangian subproblem, solves the Lagrangian dual, and
records the dual-bound trajectory that Dual AUC integrates. The subproblem
solver and the dual method are the same for every candidate relaxation.

```bash
julia --project=lr_engine -e 'using Pkg; Pkg.instantiate()'     # once
julia -t auto lr_engine/run_lr.jl <config.json> [result.json]  # one LR run
julia lr_engine/solve_npz.jl <instance.npz> <out.json> --time-limit=120 --threads=0   # Gurobi reference
julia lr_engine/structure_detection/run_structure_detection.jl --out-dir <dir> <config.json>
```

Without a result path, `run_lr.jl` writes
`results/lr/<config stem>_<timestamp>/result.json`; relative result paths are
written under `results/`, and relative paths inside a config are resolved
against the config file's folder, then the repository root. The result's fields
and every `termination_reason` are explained in
[`docs/outputs.md`](../docs/outputs.md#one-lr-run-run_lrjl). A run prints the
decomposition (one `Group (rep=…)` line per group of identical subproblem
blocks), `AUTOLR_PHASE:` markers that the Python runner uses to report where a
stalled run stopped, and, with `"verbose": true`, an iteration log.

| Path | Content |
|---|---|
| `run_lr.jl` | entry point: loads every benchmark model (`benchmarks/registry.jl`), runs one LR, writes the result JSON |
| `lagrangian_relaxation.jl` | checks `algorithm` (only `bundle`, the default) and runs the bundle method |
| `algorithms/bundle.jl` | proximal bundle method (disaggregate model with aggregate fallback), bound tracking, LR state capture for Phase 3, at-end primal heuristic call |
| `core/model.jl` | relaxation set-up from a strategy, subproblem decomposition into connected blocks, primal-heuristic dispatch |
| `core/relaxation_analysis.jl` | relaxation strategies: `expert` (each `expert_relaxation.json` id is the group key `c<id>` if that exists, else `<id>` itself; an unknown id is an error), `families` (group keys), `agent` (row indices). A config must name one |
| `core/run_control.jl` | zero multipliers, the time limit, the weak-duality check and the context passed to a primal heuristic |
| `core/subproblem_identity.jl`, `subproblem_telemetry.jl` | reuse of identical blocks, per-call timing |
| `core/xbar_neighborhood.jl` | x̄-RINS/RENS baseline (sub-MIP around the bundle aggregate x̄) |
| `core/paper_registry.jl` | `register_benchmark!` (alias `register_paper!`) / `build_paper_model`: the benchmark registry. Every `model.jl` shares one Julia session, so it refuses a loader or builder already registered under another id, and `build_paper_model` refuses a benchmark whose loader or builder another file has redefined (name them `load_<id>_npz`, `build_<id>_model`) |
| `solvers/solver_config.jl` | Gurobi / HiGHS optimizer construction |
| `solve_npz.jl` | direct Gurobi solve of an instance: the reference $U_I$ and the difficulty level |
| `structure_detection/` | constraint–variable incidence, connected-component blocks, the structural preview (block count, relaxed-row share), hMETIS partitioning (`algorithm/hmetis.jl`, binary not included) |
| `feasibility_jump/` | Feasibility Jump (MIT, C++ via a small shim, built on first use) for the FJ+x̄-RINS baseline |
| `Project.toml`, `Manifest.toml` | pinned environment, including `Gurobi_jll = 13.0.1` |

## Config keys used by the paper's protocol

```json
{
  "paper_id": "P04",
  "instance_path": "instances/medium/<file>.npz",
  "algorithm": "bundle",
  "relaxation": {"strategy": "families", "families": {"names": ["c3", "c4", "c6"]}},
  "subproblem_solver": {"solver_type": "gurobi", "parallel": true},
  "multiplier_init": {"method": "zero"},
  "termination": {"max_time_sec": 120},
  "primal_recovery": {"enabled": false}
}
```

`solver_type` defaults to `gurobi`; `highs` is the other choice.
`"parallel": true` solves the blocks of a decomposed subproblem in parallel, one
Julia thread per core, Gurobi 1 thread per block. The threads come from
`julia -t auto`; a Julia started without `-t` has one thread and solves the
blocks one after another. Dual AUC is timed, so run nothing else meanwhile.

`primal_recovery: {"at_end": true, "method": "agent_generated", "generated_file": "<program.jl>"}`
calls a generated primal heuristic once on the final LR state
(`tools/autolr.py apply` does this).

`"report_initial_unbounded": true` (bundle) writes a result when the first
subproblem is unbounded (`termination_reason` `subproblem_unbounded`,
`best_dual_value` null, empty histories, `iters` 0, `unbounded_variables`)
instead of stopping the run with an error. `tools/autolr.py score`, `apply` and
`tools/check_benchmark.py --lr` set it; the benchmarks' `lr_config.json` files
and Phase 1 do not ([`docs/outputs.md`](../docs/outputs.md#one-lr-run-run_lrjl)).
