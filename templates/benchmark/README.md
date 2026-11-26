# __NAME__

Benchmark id `__ID__`, created from `templates/benchmark` (capacitated facility
location example). Replace this text with a description of your problem.

## Formulation

Write the MILP here (sets, parameters, variables, objective, constraints) and
list the constraint families -- the keys of `groups` in `model.jl`:

| Key in `model.jl` | Constraint | Role |
|---|---|---|
| `demand` | $\sum_i x_{ij} = 1,\ j \in J$ | every customer is served |
| `capacity` | $\sum_j d_j x_{ij} \le s_i y_i,\ i \in I$ | capacity of an open facility |
| `open_serve` | $x_{ij} \le y_i,\ i \in I, j \in J$ | only open facilities serve |

## Files

- `benchmark.json` -- id, name, objective sense, selected relaxations (group
  keys); optionally `"instances": {"medium": [...], "hard": [...]}` to fix the
  instance files (without it, every npz in `instances/<level>/` is used)
- `model.jl` -- npz loader and JuMP model builder (the formulation AutoLR reads)
- `generator/generate.py` -- instance generator -> `instances/{medium,hard}/`
  (`--out-dir DIR` writes to `DIR/<level>/` instead)
- `lr_config.json` -- one LR run: `julia -t auto lr_engine/run_lr.jl <this folder>/lr_config.json`
- `expert_relaxation.json` -- an optional known relaxation (not shown to AutoLR;
  each id names the group key `c<id>` if it exists, else `<id>`)

## Instances

The example instances (`medium`: 30 facilities x 120 customers, `hard`: 50 x 200)
are smoke-test sizes: Gurobi solves both levels to optimality in a few seconds
(medium in under one), so they show that the pipeline runs end to end, not that
LR pays off.
Run Phases 1 and 2 on them with `--quick` (`python tools/autolr.py phase1 __ID__ --quick`,
then `phase2 __ID__ --quick`; Phase 3 costs about $7 with or without `--quick`),
then replace them with instances that leave Gurobi a gap after 120 s
(`python tools/check_benchmark.py __ID__ --gurobi`, which warns as long as every
instance solves to a ~0 % gap within seconds).

See `docs/new_formulation.md` for the workflow.
