# Reading the results

Everything a run writes goes under `results/` (git-ignored). This page says
where each phase puts its output and which fields answer the usual questions:
*what did the agent propose, why, how did it score, what was selected, and what
does the generated heuristic achieve?*

```
results/
  lr/<config stem>_<timestamp>/result.json   julia -t auto lr_engine/run_lr.jl <config> (no result path)
  structure/<id>/<level>/<npz stem without "<id>_">/   per-instance facts shared by every run
    graphs.json                           constraint names -> families and row counts
    labels_expert.json                    the published relaxation's rows and blocks (if any)
    labels_hMETIS.json                    hMETIS candidates (run_hmetis.py)
    direct_solve.json                     Gurobi 120 s reference: objective_value = U_I
  relaxation_design/<study>/              Phase 1 and Phase 2
    <policy>_<instance key>_r<r>/attempt_001/
      experiment_state.json               everything about one search run (below)
      agent/autolr_lr/<id>/formulation/   the formulation map the Stage 2 agent built
      agent/autolr_lr/<id>/rounds/round_NNN/  one Stage 2 round: context, shortlist, proposal, selection, observation
      lr/<id>/<candidate>/<kind>_<label>/ one LR trial: config.json, result.json, run.log
      structure/<id>/<candidate>/         structural preview of one candidate (labels_agent.json)
    cache/<id>/<npz stem>/                evaluation cache shared by all runs of an instance
      init_pool_<label>.json              the frozen initial pool of one replicate
    _finals/finals_<id>.json              Phase 2 selection
    zstar.json                            Phase 2 of tools/autolr.py: z* as families and group keys
    llm.json                              the LLM of the study's LLM runs: model, endpoint, reasoning effort
  primal_heuristic/<study>/<id>/<relaxation>/   Phase 3 (<relaxation> = autolr or expert)
    captures/<instance key>/bundle_states/    the frozen LR terminal states s_I
    lr/r<k>/generated_repair_improvement_<timestamp>.jl   the program P*
    lr/r<k>/generation/                   the plan, every candidate program, its checks and LLM usage (manifest.json)
    lr/r<k>/generation_summary.json       status of the generation
    lr/r<k>/evaluation/<hard instance key>/agent/replay/replay_result.json
    blind/r<k>/...                        the same for the LR-blind program (--variants lr,blind)
    baselines/<hard instance key>/{fj_xbar,xbar_strict}/replay/replay_result.json   (with --baselines)
  primal_heuristic/<study>/summary.{json,md}    gaps of every method on the hard instances
  primal_heuristic/<study>_groups_<keys>/<id>/autolr/...   phase3 --relaxation <group keys or families>
  apply/<id>/<tag>/<npz stem>[__<program stem>].json   tools/autolr.py apply
    <same name>.config.json               its LR config
  score/<id>/<tag>/<level>_<T>s[_i<positions>]/   tools/autolr.py score
    <npz stem>/config.json, result.json, run.log   one LR run per instance
    summary.json                          Dual AUC per instance and the mean
```

**Study names.** `tools/autolr.py` names the study `autolr_<id>`, plus
`_t<T>` when the LR budget $T$ is not 120 s or `--search-budget` is set, plus
`_b<N>` for `--search-budget N` ("." in $T$ becomes "p"); `--llm gpt` appends
`_gpt`, and a `--model` other than the default appends `_m-<model>` (the model
name in lower case, other characters as `-`: `Qwen/Qwen3-32B` → `_m-qwen-qwen3-32b`;
the exact model, endpoint and reasoning effort are in the study's `llm.json`).
`--quick` gives `autolr_<id>_t30_b4`. Phase 1, Phase 2 and Phase 3 use
the same name under `relaxation_design/` and `primal_heuristic/`;
`phase3 --relaxation` with group keys or family names writes to
`<study>_groups_<keys>/`, apart from the study's $z^\ast$ results.
`experiments/relaxation_design/run_policies.sh` uses `phase1` (`phase1_gpt`) and
`experiments/primal_heuristic/run_split.py` uses `split`.

In Phase 3 paths, `lr/` is the **LR-aware** program (the one that reads the LR
state; $P^\ast$) and `blind/` the LR-blind ablation, not the LR engine.

<a id="relaxation-tags"></a>**Relaxation tags.** `apply` and `score` name their result directory `<tag>`
after the relaxation run: `expert`; `autolr__<keys>` for the $z^\ast$ in
`benchmark.json`; `<study>__<keys>` for the $z^\ast$ of a study's `zstar.json`
(e.g. `autolr_P04__c3-c4-c6`); `groups__<keys>` for group keys or family names
given on the command line. `<keys>` is the group keys run, joined by `-` (a list
longer than 60 characters is cut and ends with a hash of the full list), so two
relaxations never share a directory.

## Terms

| Term | Meaning |
|---|---|
| benchmark id (`paper_id`) | the id of a benchmark: its label for the paper's benchmarks (`P01`, `T01`, ...), your own id for your benchmark. It prefixes npz files and result paths and keys the Julia model registry. |
| instance key | `<id>__<level>__<npz stem>`, e.g. `P01__medium__P01_75_90_0.90_1` |
| constraint family | all rows that share a constraint-name prefix in `model.jl` (`capacity_3`, `capacity_7` → `capacity`); the unit AutoLR relaxes or keeps |
| group key | a key of the `groups` dict returned by `model.jl`; how the LR engine is told which rows to dualize (`relaxation.families.names`, `benchmark.json` relaxations). It may differ from the family name: P04's group `c3` holds family `capacity`. |
| mask / relaxation `z` | the set of families to dualize; written as a list of family names, or as a 0/1 tuple over the sorted family names |
| `family_000k` | the opaque id the Stage 2 agent uses for the k-th family in alphabetical order of family names (P01: `family_0002` = `c3`); `formulation/formulation_map.json` gives each id's relation and the agent's title |
| policy | `p1_random_random`, `p2_random_bo`, `p3_llm_bo`, `p4_llm_llm` (initialization × Stage 2 search); `p4_llm_llm` is the Relaxation Design Agent. With `--llm gpt`: `p3_gpt_bo`, `p4_gpt_gpt` |
| Dual AUC (`dual_auc_score`) | the time average over the LR budget T of the best bound found so far, divided by U_I and clipped to [0, 1], counting 0 before the first bound; higher is better; exact definition in [Dual AUC](#dual-auc) |
| U_I | the reference objective: the incumbent of a 120 s all-core Gurobi run (`direct_solve.json`) |

## Dual AUC

`compute_dual_auc` in
[`relaxation_design/autolr/core/metrics.py`](../relaxation_design/autolr/core/metrics.py)
computes the Dual AUC of one LR run from its `result.json`. Phase 1 scores
every candidate with it (`dual_auc_score`, `evaluation.summary.score`), Phase 2
compares its means, and `tools/autolr.py score` reports it (`dual_auc`).

Notation: $T$ is the LR budget (`termination.max_time_sec`, 120 s in the
paper's protocol) and $U_I$ the reference objective of the instance. Iteration
$k = 0, 1, \dots$ of the run certifies the Lagrangian bound $b_k$
(`dual_history[k]`, the dual value at that iteration's multipliers; $k = 0$ is
the first subproblem solve, at zero multipliers) at time $t_k$
(`iter_time_history[k]`, seconds since the LR method started; Julia start-up,
model building and structure detection are not counted).

1. **Iterations that count.** An iteration counts if it started at or before
   $T$ (it starts at the previous iteration's $t_k$, the first one at 0), so
   the last one may end a little after $T$. Iterations whose value is not
   finite are skipped.
2. **The bound curve $b(t)$ on $[0, T]$.**
   - Before the first bound ($t < t_0$) there is no bound.
   - From $t_k$ to $t_{k+1}$, $b(t)$ is the best bound certified by
     iterations $0, \dots, k$ (the highest for `Min`, the lowest for `Max`).
     A null step of the bundle method can return a weaker bound than an
     earlier iteration; it does not lower $b(t)$.
   - From the last counted iteration to $T$, $b(t)$ stays at the best bound
     of all counted iterations (this is `final_dual_bound`).
   - Times are clipped to $T$: a bound certified after $T$ adds no area, but
     it still counts for `final_dual_bound`.
3. **Normalization by $U_I$**, value by value:
   - `Min`: $\min(1, \max(0, b / U_I))$, so a negative bound counts as 0;
   - `Max`: $\min(1, U_I / b)$ if $b > 0$, else 0;
   - $U_I < 0$: the objective and every bound are negated, and the rule of the
     other sense applies.

   The interval before the first bound, $[0, t_0)$, counts as 0.
4. **Dual AUC** $= \frac{1}{T} \int_0^T (\text{normalized } b(t))\, dt$, in
   [0, 1]; higher is better.

A run without a counted finite bound, a failed LR run (`status` not `ok`, or a
`run_lr.jl` that stops with an error and writes no result) and a run that ends
with `weak_duality_violated` have no Dual AUC: `score` reports 0 and counts it
in the mean, Phase 1 records the candidate as failed (`score` null), and the analysis
scripts (`select_relaxation.py`, `dual_auc_best_so_far.py`) count it as 0.
Without a usable $U_I$ (no reference, or $U_I = 0$), `normalized_dual_auc` is
null and `score` reports no Dual AUC; Phase 1's `dual_auc_score` then falls
back to the unnormalized area ($\int_0^T b\,dt$ for `Min`, $-\int_0^T b\,dt$
for `Max`, with $[0, t_0)$ filled by a value $10(|b_0| + 1)$ worse than
$b_0$), which is not comparable across instances.

The **best-so-far** curves of `experiments/relaxation_design/plot_all.py` and
`dual_auc_best_so_far.py` (the paper's figure "Best Dual AUC found so far") are
a different quantity: after each evaluated candidate of a search run, the
highest Dual AUC among the candidates evaluated so far. Each point of such a
curve is a Dual AUC as defined above.

## One LR run (`run_lr.jl`)

`julia -t auto lr_engine/run_lr.jl <config.json> [result.json]` writes
`results/lr/<config stem>_<YYYYmmdd_HHMMSS>/result.json` unless a result path
is given (a relative one is written under `results/`). The same file is the
`result.json` of a Phase 1 trial, of `score` and of `apply`. Its main fields:

| Field | Meaning |
|---|---|
| `status` | `ok` when the run finished |
| `lr_method`, `objective_sense` | `bundle`; `Min` or `Max` |
| `termination_reason` | why the run stopped (below) |
| `best_dual_value` | the best Lagrangian bound (lower bound for `Min`, upper bound for `Max`) |
| `best_primal_value`, `gap` | best feasible objective found during the run, if any, and the relative gap to the bound |
| `iters`, `wall_time_sec` | iterations and elapsed seconds |
| `dual_history`, `iter_time_history` | the bound of every iteration and the second it arrived: what [Dual AUC](#dual-auc) integrates |
| `best_dual_history`, `subproblem_time_history` | best bound so far at every iteration (Dual AUC recomputes this running best from `dual_history`), and the subproblem time of every iteration |
| `decomposition_info` | `n_blocks`, `n_unique_blocks`, `block_summary`: the subproblem's independent blocks |
| `final_dual_variables` | the multipliers at the end |
| `bundle` | bundle details, e.g. `final_primal_recovery` when a program $P^\ast$ ran at the end |
| `unbounded_variables` | only when a subproblem is unbounded (bundle method): `names`, the first 20 variables (JuMP names, `#<index>` when unnamed) with a nonzero Lagrangian cost and no bound in their improving direction, and their `count`. A diagnosis, not a proof: a constraint kept in the subproblem may still bound them |

`termination_reason`:

| Value | Meaning |
|---|---|
| `time_limit` | the budget `termination.max_time_sec` ($T$) ran out: the normal end of a run under the paper's protocol |
| `subproblem_time_limit_no_cut` | the last subproblem solve was stopped by the end of the budget; its bound counts, and the run ends (subproblems slow compared with $T$) |
| `bundle_optimality` | the bundle method predicts no further improvement: the dual is solved before $T$ |
| `subproblem_unbounded` | a subproblem is unbounded (the dualized rows were the only bound on some variables; `unbounded_variables` names them); no bound from it, the bounds before it count. At the first subproblem: see below |
| `subproblem_timeout` | a subproblem reached its time limit without any solution; no bound from it, the bounds before it count |
| `subproblem_failed` | a subproblem solve failed for another reason; no bound from it, the bounds before it count |
| `weak_duality_violated` | the bound crossed a known feasible objective, so it is not a valid bound; scored as a failure (Dual AUC 0) |
| `dual_stall` | the best bound did not improve for `termination.dual_stall_iterations` iterations (not set in the paper's protocol) |

**An unbounded first subproblem** (at zero multipliers, before any bound) ends
a run with `subproblem_unbounded` only when the config sets
`"report_initial_unbounded": true`, as `score`, `apply` and
`check_benchmark.py --lr` do: the result then has `best_dual_value` null, empty
histories, `iters` 0 and `unbounded_variables`, and scores 0. Without the flag
(a direct `run_lr.jl` with a benchmark's `lr_config.json`, and Phase 1) the run
stops with an error (`initial subproblem solve failed`) and writes no result;
Phase 1 records the trial as a subproblem failure (`subproblem_failure`, Dual
AUC 0).

## Phase 1: one search run

`experiment_state.json` → `instances[<id>]` holds the run. Its useful fields:

| Field | What it tells you |
|---|---|
| `candidate_order` | candidates in the order they were evaluated: `c001_llm`… (Stage 1), `s2r01_llm`… (Stage 2 rounds) |
| `candidates[c].selected_families` | the mask, as family names (Stage 1) or `family_000k` ids (Stage 2) |
| `candidates[c].origins[0].reasoning` | the LLM's rationale for proposing it (Stage 1) or for selecting it (Stage 2) |
| `candidates[c].structure`, `n_relaxed_constraints` | the structural preview (`n_blocks`, `largest_block_size`) and the number of dualized rows |
| `candidates[c].evaluation.summary.score` | its Dual AUC (also `best_final_dual_bound`, `status`) |
| `candidates[c].evaluation.runs[0]` | the LR trial: `termination_reason`, `iters`, `wall_time_sec`, `best_dual_value_reported`, `result_path` |
| `stage2.rounds[r]` | per round: `families`, `dual_auc_score`, `outcome`, `reasoning`; `stage2.stop_reason` says why the search ended |
| `direct_solve` | the reference: `objective_value` (U_I), `relative_gap` |
| `errors` | everything that failed, by category — e.g. `subproblem_failure` (a subproblem failed before any result was written, as an unbounded first subproblem does) or `subproblem_unbounded` (a subproblem became unbounded later in the run; the bounds before it count) |

The final mask of a run is its highest-scoring candidate. A quick table:

```python
import json, sys
state = json.load(open(sys.argv[1]))            # .../attempt_001/experiment_state.json
inst = next(iter(state["instances"].values()))
for cid in inst["candidate_order"]:
    c = inst["candidates"][cid]
    fams = sum((v for v in (c.get("selected_families") or {}).values()), [])
    print(f"{cid:<12} {(c['evaluation'].get('summary') or {}).get('score') or 0:6.3f}"
          f"  blocks={c['structure'].get('n_blocks')}  {fams}")
```

Stage 2 artifacts (`agent/autolr_lr/<id>/rounds/round_NNN/`): `context.json`
(the round's metric definitions and remaining budget), `shortlist.json` and `proposal.json` (the
proposed masks with previews), `selection.json` (the chosen mask and the
reason), `observation.json` (its measured result).

## Phase 2: the selected relaxation

`_finals/finals_<id>.json` (written by `select_relaxation.py`):

| Field | Meaning |
|---|---|
| `rule` | `majority`, `highest_mean_dual_auc` or `no_positive_dual_auc` |
| `selected.families`, `selected.votes` | z* as family names, and how many runs ended with it |
| `compositions[*]` | every final mask (`families`) with its `votes` and, when measured, its Dual AUC on each medium instance (`scores`) and the `mean` |

`zstar.json` (written by `tools/autolr.py phase2`; `phase3`, `apply` and
`score` take $z^\ast$ from it):

| Field | Meaning |
|---|---|
| `families`, `groups` | z* as family names and as the `model.jl` group keys passed to the LR engine (`null` when no relaxation was selected) |
| `rule`, `votes`, `runs` | the Phase 2 rule that decided, the runs ending with z*, and the number of runs |
| `benchmark`, `label`, `study`, `finals` | which benchmark and study, and the `finals_<id>.json` it was read from |
| `policy`, `arm`, `llm`, `model`, `reps`, `trial_sec`, `search_budget` | the Phase 1 settings whose runs were used (`model` is null for policies 1 and 2, which call no LLM) |
| `created` | when it was written |

With `--write`, `phase2` also stores `groups` in `benchmark.json` as
`relaxations.autolr` (for the paper's benchmarks only with `--write --force`).

## Phase 3: the primal heuristic

- **The program** — `lr/r<k>/generated_repair_improvement_<timestamp>.jl` defines
  `generated_primal_recovery` (repair) and `generated_primal_improvement`. It is
  plain Julia that never calls a solver; `tools/autolr.py apply ... --program <file>` runs it.
- **How it was made** — `lr/r<k>/generation/` holds the LLM exchanges
  (`history_plan_*`, `history_propose_<k>_*`, `history_correct_*`,
  `history_revise_<k>_*` request/response files), every implementation and
  revision (`program_*.jl`, `candidate_*.jl`) with its replays on the medium
  instances and its verifier verdict; `manifest.json` lists the candidates, why
  each was kept or rejected, and the LLM usage and estimated cost (`llm_usage`).
- **How it performs** — `summary.json` has one row per method and hard
  instance (`objective`, `gap_percent` to the Gurobi reference, `lr_gap` to the
  LR bound, `dual_bound`, `best_at_sec`); `summary.md` averages them per
  benchmark, relaxation, level and method (first column "Benchmark"), with the
  number of calls that found a feasible solution;
  `experiments/primal_heuristic/repair_vs_final.py` splits the gap into the
  repair step and the improvement step.

## `tools/autolr.py apply`

`results/apply/<id>/<tag>/<npz stem>[__<program stem>].json` (`<tag>`: see
[Relaxation tags](#relaxation-tags); `--output` sets another path) is the LR engine's
result (fields above): `best_dual_value` (the bound), `iters`,
`termination_reason`, and with a program `bundle.final_primal_recovery`
(`is_feasible`, `objective_value`, `recovery_wall_sec`). The LR config is kept
next to it as `<same name>.config.json`. `autolr_apply` records what produced
the result:

| Field | Meaning |
|---|---|
| `benchmark`, `instance` | the benchmark id and the npz file |
| `relaxation`, `groups`, `source` | what was asked for (`autolr`, `expert` or the names given), the group keys run, and where they came from |
| `study` | the study whose `zstar.json` gave `autolr`, else null |
| `program`, `recovery_sec` | the program $P^\ast$ and the time limit of its call (null without `--program`) |
| `config`, `seconds`, `created` | the LR config file, the LR budget, and when it was written |

The command prints the bound, the unbounded variables if a subproblem was
unbounded, and with a feasible $P^\ast$ solution the primal–dual gap.

## `tools/autolr.py score`

`results/score/<id>/<tag>/<level>_<T>s[_i<positions>]/` (`<tag>`: see
[Relaxation tags](#relaxation-tags); "." in $T$ becomes "p"; `_i1-3` when `--instances`
picks positions 1 and 3 rather than the whole level) holds one folder per
instance (`config.json`, `result.json`, `run.log` with the output of
`run_lr.jl`) and `summary.json`:

| Field | Meaning |
|---|---|
| `relaxation_spec` (also `relaxation`), `groups`, `source`, `study` | what was asked for (`expert`, `autolr` or the names given), the group keys run, where they came from (`benchmark.json`, a `zstar.json`, or the option), and the study whose `zstar.json` gave `autolr` (else null) |
| `level`, `horizon_sec` | the instances and the LR budget $T$ (= Dual AUC horizon) |
| `instance_subset`, `instance_positions`, `full_level`, `n_level_instances`, `mean_covers` | the npz names and 1-based positions scored with `--instances` (both null for the whole level), whether the whole level was scored, its number of instances, and what the mean covers, in words |
| `instances[*]` | per instance: `dual_auc`, `final_dual_bound`, `reference_U_I`, `bound_ratio` (final bound / U_I), `first_bound_time_sec`, `iters`, `wall_time_sec`, `termination_reason`, `failure` (why the run scored 0, else null), `partial` (the run stopped on a subproblem failure; the bounds until then count), `result` (null when `run_lr.jl` wrote none), `log` |
| `mean_dual_auc` | the mean Dual AUC over the instances, a failed one counted as 0 (`null` when an instance has no Gurobi incumbent) |
| `failed_instances` | `instance` and `failure` of every run that scored 0 |

A failed LR run (no result; no bound within $T$, e.g. an unbounded first
subproblem; `weak_duality_violated`) scores 0, as in Phase 1; `score` marks it
(`FAILED (scored 0)`), says why, and goes on with the other instances. Dual AUC is time-integrated, so a repeated measurement varies
slightly with machine speed and load.
