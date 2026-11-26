# P10 · Hybrid flow-shop scheduling with earliness/tardiness

Jobs pass through the same ordered sequence of stages, and each stage has a number of parallel machines. Processing is nonpreemptive, and a job occupies a stage for its processing plus setup time. The objective is to minimize the weighted earliness and tardiness of job completions relative to their due dates. The model is time-indexed, with occupancy variables for each job, stage and time term.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Ding, X., Liu, C., Zhu, J., & Li, D. (2014). Lagrangian Relaxation Algorithms for Hybrid Flow-Shop with Earliness/Tardiness Scheduling Problems. In *Proceedings of the 11th World Congress on Intelligent Control and Automation* (pp. 1257–1260). [doi:10.1109/WCICA.2014.7052900](https://doi.org/10.1109/WCICA.2014.7052900) |
| Type / sense | SC (scheduling), minimization |
| Constraint families | $m_{\mathrm{model}} = 10$; search space: $\lvert\mathcal Z\rvert$ = 847 relaxations of at most $k_{\max} = 6$ families |
| Expert relaxation | `c8`: stage precedence $c_{ij}\le c_{i,j+1}-p_{i,j+1}$ |
| AutoLR relaxation | `c6`: stage machine capacity $\sum_i\delta_{ij\ell}\le M_j$ |

## Formulation

Notation follows the source model (Supplementary, "Benchmark P10").

### Sets and parameters

- $\mathcal I=\lbrace 1,\ldots,N\rbrace$: jobs. $\mathcal J=\lbrace 1,\ldots,S\rbrace$: stages, and $\mathcal J^-=\lbrace 1,\ldots,S-1\rbrace$ the nonfinal stages.
- $\mathcal T=\lbrace 1,\ldots,L\rbrace$: discrete time terms, with $L=\max\lbrace 1,\ \sum_{i}\sum_{j}(p_{ij}+s_{ij})\rbrace$.
- $p_{ij}$, $s_{ij}$: processing and setup time of job $i$ at stage $j$.
- $d_i$: due date; $\alpha_i$, $\beta_i$: earliness and tardiness penalties.
- $M_j$: number of machines at stage $j$.

### Decision variables

- $c_{ij}\ge 0$: completion time of job $i$ at stage $j$.
- $e_i\ge 0$, $t_i\ge 0$: earliness and tardiness of job $i$.
- $\delta_{ij\ell}\in\lbrace 0,1\rbrace$: job $i$ occupies stage $j$ in time term $\ell$.

### MILP

$$
\min\ \sum_{i\in\mathcal I}\left(\alpha_i e_i+\beta_i t_i\right) \qquad \text{(1)}
$$

$$
e_i\ge 0 \qquad i\in\mathcal I \qquad \text{(2)}
$$

$$
e_i\ge d_i-c_{iS} \qquad i\in\mathcal I \qquad \text{(3)}
$$

$$
t_i\ge 0 \qquad i\in\mathcal I \qquad \text{(4)}
$$

$$
t_i\ge c_{iS}-d_i \qquad i\in\mathcal I \qquad \text{(5)}
$$

$$
\sum_{i\in\mathcal I}\delta_{ij\ell}\le M_j \qquad j\in\mathcal J,\ \ell\in\mathcal T \qquad \text{(6)}
$$

$$
\sum_{j\in\mathcal J}\delta_{ij\ell}\le 1 \qquad i\in\mathcal I,\ \ell\in\mathcal T \qquad \text{(7)}
$$

$$
c_{ij}\le c_{i,j+1}-p_{i,j+1} \qquad i\in\mathcal I,\ j\in\mathcal J^- \qquad \text{(8)}
$$

$$
\sum_{\ell\in\mathcal T}\delta_{ij\ell}=p_{ij}+s_{ij} \qquad i\in\mathcal I,\ j\in\mathcal J \qquad \text{(9)}
$$

$$
\ell\ \delta_{ij\ell}\le c_{ij} \qquad i\in\mathcal I,\ j\in\mathcal J,\ \ell\in\mathcal T \qquad \text{(10)}
$$

$$
c_{ij}-p_{ij}-s_{ij}+1\le \ell+L\left(1-\delta_{ij\ell}\right) \qquad i\in\mathcal I,\ j\in\mathcal J,\ \ell\in\mathcal T \qquad \text{(11)}
$$

## Constraint families

| Key in `model.jl` | Equation | Role | Expert | AutoLR |
|---|---|---|:-:|:-:|
| `c2` | (2) | earliness nonnegativity, written as a row | | |
| `c3` | (3) | earliness definition | | |
| `c4` | (4) | tardiness nonnegativity, written as a row | | |
| `c5` | (5) | tardiness definition | | |
| `c6` | (6) | machine capacity of each stage in each time term; the only family that couples different jobs | | ✓ |
| `c7` | (7) | a job occupies at most one stage per time term | | |
| `c8` | (8) | stage precedence of each job | ✓ | |
| `c9` | (9) | occupancy equals processing plus setup time | | |
| `c10` | (10) | completion time is at least every occupied time term | | |
| `c11` | (11) | occupied terms lie in the window of $p_{ij}+s_{ij}$ terms ending at $c_{ij}$ | | |

In `model.jl`, `c2` and `c4` are explicit rows $e_i\ge 0$ and $t_i\ge 0$, in addition to the variables' lower bounds, so they count as families. In `model.jl`, processing times are indexed by (stage, job), as in `p[(j+1, i)]` in `c8`.

## Relaxations

### Expert (published)

The source paper relaxes the precedence constraints (8), stating that they are the only family coupling different stages. It then solves the resulting parallel-machine subproblems, one per stage, by the dynamic program of Lee and Uzsoy. The benchmark takes (8) as the expert relaxation, as stated in the paper (see also `expert_relaxation.json`).

### AutoLR

AutoLR dualizes only `c6`, machine capacity. This exposes a per-job decomposition in the generic MILP engine: 8 blocks on an 8-job medium instance. The relaxation is the final one of 6 of the 9 medium-instance LLM–LLM runs, which is a majority.

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k=2,\dots,8$ parts (imbalance factor 5) and keeps the partition with the fewest border rows. On P10 its partition coincides with the AutoLR relaxation on the instance shown below. It beats the expert relaxation on every instance and comes within 0.002 of the final LLM–LLM relaxations on every instance. Mean Dual AUC is 0.961 (medium) and 0.971 (hard), against 0.564 / 0.000 for the expert and 0.961 / 0.972 for the final LLM–LLM runs.

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). AutoLR is selected on medium instances and reused unchanged on hard instances.

| Metric | Expert | AutoLR |
|---|--:|--:|
| Dual AUC, medium | 0.564 | **0.961** |
| Dual AUC, hard | 0.000 | **0.971** |
| Dualized rows, medium (%) | 0.5 | 5.0 |
| Blocks, medium | 1 | 8 |
| LR bound gap, medium (%) (LP: 100.0) | 26.0 | **1.9** |
| LR bound gap, hard (%) (LP: 100.0) | no bound | **0.5** |
| First bound, hard (s) | >120 | **1.5** |
| Converged, hard | 0/3 | 3/3 |
| Bundle iterations, hard | 0 | 18 |
| Bound term $B$ / time loss $D$ / $S=B-D$, hard | 0 / 0 / 0 | 0.995 / 0.024 / 0.971 |

Bound gaps are measured against the 120 s Gurobi incumbent. The LP column uses the optimal LP-relaxation bound of the original formulation.

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2820 | 0.2275 | 0.9664 | 0.9179 | 0.8464 | **0.9668** | **0.9668** |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 16 relaxed rows and 1 block. Dual AUC 0.530 | 144 relaxed rows and 8 blocks. Dual AUC 0.976 | Same as AutoLR. |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent; negative values improve on that incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 1.14 / −0.20 | 27.02 / 2.09 | fail | −0.52 / **−0.52** |

The generated programs use contiguous-slot list scheduling, a due-date timing pass, and swap and insertion search. The LR-aware programs take the job order from the slot mass of $\bar x$, which the paper describes as LR-derived job orders with timing optimization. In the paper's diagnostic replay on a hard instance (Section 5), later repair calls themselves recover strong feasible solutions, and dual-bound progress nearly closes the gap to the retained incumbent.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 8 jobs (3 stages, 1 machine per stage), common due date 20% of horizon | `instances/medium/P10_8_3_1_dd0p2_{1,2,3}.npz` | 0.00–4.95 |
| Hard | 10 jobs (3 stages, 1 machine per stage), common due date 30% of horizon | `instances/hard/P10_10_3_1_dd0p3_{1,2,3}.npz` | 25.91–29.57 |

The gaps come from the paper's reference solve (Gurobi on all cores, 120 s); 0.00 means Gurobi proved optimality.

### Generator

Summary of `generator/p10.py` and `generator/generate_p10.py`. The generation rules are published in the source paper. Values the paper does not specify (number of machines, due dates) are drawn at random, and continuous random draws in the paper are replaced by integer draws so that integrality holds. Levels are defined with Gurobi defaults on the generation machine:

- **Hard:** MIP gap ≥ 3% at 120 s.
- **Medium:** gap ≥ 1% at 60 s and < 3% at 120 s.

With the paper's rules, every size scanned (up to 50 jobs, 2–3 stages, 1–3 machines) solved to optimality within 6 s. Both levels therefore deviate in two ways:

- There is one machine per stage (`max_machines = 1`), below the paper's maximum-machine values of 2 and 3.
- Every job gets a common due date $\mathrm{round}(dd\cdot L)$, with $dd=0.2$ (medium) or $0.3$ (hard), via `common_due_date_fraction` in `generate_instance()`; this rule is not in the paper. The per-job due dates are still drawn, so the other values are the same as without the common due date.

Each level fixes one setting (`LEVELS` in `generate_p10.py`), and the instances of a level differ only in their random draws. Most instances either solve to optimality or stay above a 20% gap, so in practice a medium instance is one that proves optimality between 60 s and 120 s. The slowest medium instance (64.7 s) is the closest to a threshold.

The shipped npz files are the paper's instances and the reference for all results. The generator draws new instances of the same distribution, one per level and seed given with `--seeds` (required). Run from the repository root. The script resolves its paths from its own location, so it also runs from `generator/` or any other directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. Output goes to `generated/<level>/` in this benchmark folder, named `..._s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

```bash
python benchmarks/validation/P10_hybrid_flow_shop_earliness_tardiness/generator/generate_p10.py --level medium hard --seeds <your seeds>            # write npz files
python benchmarks/validation/P10_hybrid_flow_shop_earliness_tardiness/generator/generate_p10.py --level medium hard --seeds <your seeds> --verify   # also re-solve with Gurobi (~2 min each)
```

The generator needs `numpy` and `gurobipy`. `p10.py` imports `gurobipy` at module level, although generating the data does not solve any model, so a Gurobi license is needed only for `--verify`. Existing files are kept unless `--force` is given.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, family count, expert/AutoLR family keys, instance lists), read by `benchmarks/registry.py`. |
| `model.jl` | NPZ loader `load_P10_npz` and JuMP builder `build_P10_model`, which returns `(model, groups)` with keys `c2`–`c11`. It is registered with `register_benchmark!("P10", ...)`. |
| `expert_relaxation.json` | The published relaxation (8), with location in the paper, reason, decomposition effect, and noted ambiguities. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P10_hybrid_flow_shop_earliness_tardiness/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p10.py` | Data generator (`generate_instance`, `to_arrays`) and a gurobipy reference model (`build_model`). |
| `generator/generate_p10.py` | CLI that writes new medium and hard instances (`--level`, `--seeds`, `--verify`, `--dry-run`, `--force`). |
| `instances/medium/`, `instances/hard/` | The three npz instances of each level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
