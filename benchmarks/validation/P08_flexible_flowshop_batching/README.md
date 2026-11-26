# P08 · Batch processing in a flexible flowshop

Jobs are partitioned into predefined batches. Each job is processed on one of $M$ identical machines at stage 1, and each batch is then processed as a whole on a single stage-2 machine. A batch occupies a shared buffer of limited capacity from the start of its first job until it finishes stage 2. The objective is to minimize the total weighted tardiness of the batches. The model is time-indexed.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Gu, H., Memar, J., & Zinder, Y. (2018). Scheduling Batch Processing in Flexible Flowshop with Job Dependent Buffer Requirements: Lagrangian Relaxation Approach. In *WALCOM: Algorithms and Computation* (Lecture Notes in Computer Science, Vol. 10755, pp. 119–131). Springer. [doi:10.1007/978-3-319-75172-6_11](https://doi.org/10.1007/978-3-319-75172-6_11) |
| Type / sense | SC (scheduling), minimization |
| Constraint families | $m_{\mathrm{model}} = 9$; search space: $\lvert\mathcal Z\rvert$ = 381 relaxations of at most $k_{\max} = 5$ families |
| Expert relaxation | `c6`, `c10`, `c11`: stage-1 machine capacity, buffer capacity, single stage-2 machine |
| AutoLR relaxation | `c8`, `c10`, `c11`, `c12`: lower $z$ link, buffer capacity, single stage-2 machine, one stage-2 start per batch |

> **Note.** The medium-selected AutoLR relaxation leaves a single block that returns no bound within 120 s on any hard instance. The paper's primal-heuristic experiment (Phase 3) therefore uses the **expert** relaxation for P08 instead of the AutoLR relaxation.

## Formulation

Notation follows the source model (Supplementary, "Benchmark P08").

### Sets and parameters

- $N=\lbrace 1,\ldots,n\rbrace$: jobs. $K=\lbrace 1,\ldots,n_b\rbrace$: predefined batches. $N_k\subseteq N$: jobs of batch $k$.
- $M$: number of identical parallel machines at stage 1; stage 2 has one machine.
- $p_i$: stage-1 processing time of job $i$; $\rho_k$: stage-2 processing time of batch $k$.
- $d_k$, $w_k$, $b_k$: due date, weight and buffer requirement of batch $k$; $B$: total buffer capacity.
- $H=\lbrace 0,\ldots,T-1\rbrace$: discrete time, with the horizon

$$
T=\left\lceil \sum_{k\in K}\rho_k+\frac{1}{M}\sum_{i\in N}p_i+\left(1-\frac{1}{M}\right)\sum_{k\in K}\max_{i\in N_k}p_i \right\rceil
$$

### Decision variables

- $x_{it}\in\lbrace 0,1\rbrace$: job $i$ starts on stage 1 at time $t$.
- $y_{kt}\in\lbrace 0,1\rbrace$: batch $k$ starts on stage 2 at time $t$.
- $z_{kt}\in\lbrace 0,1\rbrace$: at least one job of batch $k$ has started on stage 1 by time $t$.
- $T_k\ge 0$: tardiness of batch $k$.

### MILP

$$
\min\ \sum_{k\in K} w_k T_k
$$

$$
\sum_{t\in H} x_{it} = 1 \qquad i\in N \qquad \text{(5)}
$$

$$
\sum_{i\in N}\ \sum_{\tau=\max\lbrace 0,\ t-p_i+1\rbrace}^{t} x_{i\tau} \le M \qquad t\in H \qquad \text{(6)}
$$

$$
\sum_{i\in N_k}\sum_{\tau=0}^{t} x_{i\tau} - \lvert N_k\rvert\ z_{kt} \le 0 \qquad k\in K,\ t\in H \qquad \text{(7)}
$$

$$
\sum_{i\in N_k}\sum_{\tau=0}^{t} x_{i\tau} - z_{kt} \ge 0 \qquad k\in K,\ t\in H \qquad \text{(8)}
$$

$$
\sum_{t\in H} t\left(y_{kt}-x_{it}\right) \ge p_i \qquad k\in K,\ i\in N_k \qquad \text{(9)}
$$

$$
\sum_{k\in K} b_k\left(z_{kt}-\sum_{\tau=0}^{t-\rho_k} y_{k\tau}\right) \le B \qquad t\in H \qquad \text{(10)}
$$

$$
\sum_{k\in K}\ \sum_{\tau=\max\lbrace 0,\ t-\rho_k+1\rbrace}^{t} y_{k\tau} \le 1 \qquad t\in H \qquad \text{(11)}
$$

$$
\sum_{t\in H} y_{kt} = 1 \qquad k\in K \qquad \text{(12)}
$$

$$
T_k \ge \sum_{t\in H} t\ y_{kt} + \rho_k - d_k \qquad k\in K \qquad \text{(13)}
$$

$$
T_k\ge 0,\quad x_{it},\ y_{kt},\ z_{kt}\in\lbrace 0,1\rbrace \qquad i\in N,\ k\in K,\ t\in H
$$

In (10), the inner sum is empty, and therefore 0, when $t \lt \rho_k$.

## Constraint families

| Key in `model.jl` | Equation | Role | Expert | AutoLR |
|---|---|---|:-:|:-:|
| `c5` | (5) | each job starts exactly once on stage 1 | | |
| `c6` | (6) | stage-1 machine capacity per time period (couples all jobs) | ✓ | |
| `c7` | (7) | upper link: $z_{kt}=1$ once any job of batch $k$ has started | | |
| `c8` | (8) | lower link: $z_{kt}=0$ until a job of batch $k$ has started | | ✓ |
| `c9` | (9) | a batch starts stage 2 only after all its jobs finish stage 1 | | |
| `c10` | (10) | shared buffer capacity per time period (couples all batches) | ✓ | ✓ |
| `c11` | (11) | at most one batch on the stage-2 machine at any time (couples all batches) | ✓ | ✓ |
| `c12` | (12) | each batch starts exactly once on stage 2 | | ✓ |
| `c13` | (13) | tardiness lower bound | | |

$T_k\ge 0$ is a variable lower bound in `model.jl`, and the domains are not a family. The model is the single-stage-2-machine counterpart of [P07](../P07_hybrid_flow_shop_storage/), and its family keys are shifted by one: `c6`/`c10`/`c11` here correspond to `c7`/`c11`/`c12` there.

## Relaxations

### Expert (published)

The paper dualizes (6), (10) and (11), the only rows that create resource competition across batches. The problem then decomposes into independent per-batch subproblems, each solved by a dynamic-programming recursion. No alternative relaxation is compared in the paper (`expert_relaxation.json`).

### AutoLR

AutoLR dualizes `c8`, `c10`, `c11` and `c12`. It shares the buffer and stage-2 families with the expert relaxation but keeps the stage-1 capacity (6) as a hard constraint. Instead, it dualizes the lower $z$ link (8) and the stage-2 assignment rows (12). This leaves one block where the expert relaxation leaves five.

There is no majority among the nine medium-instance LLM–LLM runs: 1 of 9 ends with this relaxation. It is therefore the final relaxation with the highest mean Dual AUC over the three medium instances. On hard instances its single block does not finish within the 120 s budget on any instance, so these runs return no bound and score 0, against 0.480 for the expert relaxation.

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k=2,\dots,8$ parts (imbalance factor 5) and keeps the partition with the fewest border rows. The border rows are dualized, and they need not form whole families. On P08 the runs finish normally but end with bounds weaker than the expert relaxation's. Mean Dual AUC is 0.115 (medium) and 0.218 (hard), against 0.245 / 0.480 for the expert and 0.352 / 0.556 for the final LLM–LLM runs.

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). AutoLR is selected on medium instances and reused unchanged on hard instances.

| Metric | Expert | AutoLR |
|---|--:|--:|
| Dual AUC, medium | 0.245 | **0.346** |
| Dual AUC, hard | **0.480** | 0.000 |
| Dualized rows, medium (%) | 21.7 | 50.9 |
| Blocks, medium | 5 | 1 |
| LR bound gap, medium (%) (LP: 81.7) | 70.7 | **57.2** |
| LR bound gap, hard (%) (LP: 55.8) | **41.9** | no bound |
| First bound, hard (s) | **2.7** | >120 |
| Converged, hard | 1/3 | 0/3 |
| Bundle iterations, hard | 57 | 0 |
| Bound term $B$ / time loss $D$ / $S=B-D$, hard | 0.581 / 0.101 / 0.480 | 0 / 0 / 0 |

Bound gaps are measured against the 120 s Gurobi incumbent. The LP column uses the optimal LP-relaxation bound of the original formulation.

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3625 | 0.1911 | 0.3983 | 0.3405 | 0.4076 | **0.4837** | 0.4540 |

On P08, LLM–BO ends above LLM–LLM.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 357 relaxed rows and 5 blocks. Dual AUC 0.152 | 838 relaxed rows and 1 block. Dual AUC 0.259 | 1,143 relaxed rows and 2 blocks. Dual AUC 0.000 |

### Primal heuristics (Phase 3)

These results use the expert relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent; negative values improve on that incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 11.22 / **−1.79** | 7.27 / **−1.79** | fail | fail |

The generated programs use a longest-job-first decoder with a buffer check, followed by permutation search or full enumeration. The LR-aware programs order batches and jobs by their expected starts under $\bar x$.

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 40 jobs (5 batches, $M=5$, buffer type 1) | `instances/medium/P08_40_5_5_1_{1,2,3}.npz` | 0.00 |
| Hard | 45 jobs (5 batches, $M=5$, buffer type 1) | `instances/hard/P08_45_5_5_1_{1,2,3}.npz` | 8.60–27.08 |

The gaps come from the paper's reference solve (Gurobi on all cores, 120 s); 0.00 means Gurobi proved optimality on every medium instance.

### Generator

Summary of `generator/p08.py` and `generator/generate_p08.py`. The source paper describes its instance-generation method. Levels are defined with Gurobi defaults on the generation machine:

- **Hard:** an incumbent is found and the MIP gap is ≥ 3% at 120 s.
- **Medium:** gap ≥ 1% at 60 s (no incumbent yet at 60 s also counts) and < 3% at 120 s.

Both levels follow the paper's rules with 5 predefined batches, 5 stage-1 machines and buffer type 1 ($B=b_{\max}$) (`LEVELS` in `generate_p08.py`); only the number of jobs differs between the levels, and the instances of a level differ only in their random draws. Most instances of this model either solve to optimality or stay above a 5% gap, so in practice a medium instance is one that proves optimality (or nearly so) between 60 s and 120 s. At 40 jobs, random instances split roughly evenly between easy and hard. The slowest medium instance (68.6 s) is the closest to a threshold.

The shipped npz files are the paper's instances and the reference for all results. The generator draws new instances of the same distribution, one per level and seed given with `--seeds` (required). Run from the repository root. The script resolves its paths from its own location, so it also runs from `generator/` or any other directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. Output goes to `generated/<level>/` in this benchmark folder, named `..._s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

```bash
python benchmarks/validation/P08_flexible_flowshop_batching/generator/generate_p08.py --level medium hard --seeds <your seeds>            # write npz files
python benchmarks/validation/P08_flexible_flowshop_batching/generator/generate_p08.py --level medium hard --seeds <your seeds> --verify   # also re-solve with Gurobi (~2 min each)
```

The generator needs `numpy` and `gurobipy`. `p08.py` imports `gurobipy` at module level, although generating the data does not solve any model, so a Gurobi license is needed only for `--verify`. Existing files are kept unless `--force` is given.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, family count, expert/AutoLR family keys, instance lists), read by `benchmarks/registry.py`. |
| `model.jl` | NPZ loader `load_P08_npz` and JuMP builder `build_P08_model`, which returns `(model, groups)`. It is registered with `register_benchmark!("P08", ...)`. |
| `expert_relaxation.json` | The published relaxation, with each relaxed constraint, its location in the paper, the stated reason, the decomposition effect, and noted ambiguities. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P08_flexible_flowshop_batching/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p08.py` | Data generator (`generate_instance`, `to_arrays`) and a gurobipy reference model (`build_model`). |
| `generator/generate_p08.py` | CLI that writes new medium and hard instances (`--level`, `--seeds`, `--verify`, `--dry-run`, `--force`). |
| `instances/medium/`, `instances/hard/` | The three npz instances of each level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
