# P07 · Two-stage hybrid flow shop with limited storage

Jobs are partitioned into predefined batches. Each job is processed individually on one of $m_1$ identical machines at stage 1, and each batch is then processed as a whole on one of $m_2$ identical machines at stage 2. A batch occupies a shared storage area of limited capacity from the start of its first job until it finishes stage 2. The objective is to minimize the total weighted tardiness of the batches. The model is time-indexed.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Gu, H., Memar, J., & Zinder, Y. (2019). Improved Lagrangian Relaxation Based Optimization Procedure for Scheduling with Storage. *IFAC-PapersOnLine*, 52(13), 100–105. [doi:10.1016/j.ifacol.2019.11.159](https://doi.org/10.1016/j.ifacol.2019.11.159) |
| Type / sense | SC (scheduling), minimization |
| Constraint families | $m_{\mathrm{model}} = 9$; search space: $\lvert\mathcal Z\rvert$ = 381 relaxations of at most $k_{\max} = 5$ families |
| Expert relaxation | `c7`, `c11`, `c12`: stage-1 machine capacity, storage capacity, stage-2 machine capacity |
| AutoLR relaxation | `c7`, `c8`, `c9`, `c11`, `c12`: the expert families plus both batch-start links of $z$ |

## Formulation

Notation follows the source model (Supplementary, "Benchmark P07").

### Sets and parameters

- $N=\lbrace 1,\ldots,n\rbrace$: jobs. $\mathcal B=\lbrace 1,\ldots,n_b\rbrace$: batches. $N_k\subseteq N$: jobs of batch $k$; the sets $N_k$ partition $N$.
- $m_1$, $m_2$: numbers of identical parallel machines at stages 1 and 2.
- $p_i$: stage-1 processing time of job $i$; $\rho_k$: stage-2 processing time of batch $k$.
- $d_k$, $w_k$, $b(k)$: due date, tardiness weight and storage requirement of batch $k$; $\Omega$: storage capacity.
- Time is integer and starts at 0. $\mathcal T=\lbrace 0,\ldots,T-1\rbrace$, with the horizon

$$
T=\left\lceil \sum_{k\in\mathcal B}\rho_k+\frac{1}{m_1}\sum_{i\in N}p_i+\left(1-\frac{1}{m_1}\right)\sum_{k\in\mathcal B}\max_{i\in N_k}p_i \right\rceil \qquad \text{(1)}
$$

The source states this bound without rounding; the generator rounds it up and stores `T` in the npz.

### Decision variables

- $x_{it}\in\lbrace 0,1\rbrace$: job $i$ starts on stage 1 at time $t$.
- $y_{kt}\in\lbrace 0,1\rbrace$: batch $k$ starts on stage 2 at time $t$.
- $z_{kt}\in\lbrace 0,1\rbrace$: at least one job of batch $k$ has started on stage 1 by time $t$, so the batch occupies storage.
- $T_k\ge 0$: tardiness of batch $k$ (not the horizon $T$).

### MILP

$$
\min\ \sum_{k\in\mathcal B} w_k T_k
$$

$$
\sum_{t\in\mathcal T} x_{it} = 1 \qquad i\in N \qquad \text{(6)}
$$

$$
\sum_{i\in N}\ \sum_{\tau=\max\lbrace 0,\ t-p_i+1\rbrace}^{t} x_{i\tau} \le m_1 \qquad t\in\mathcal T \qquad \text{(7)}
$$

$$
\sum_{i\in N_k}\sum_{\tau=0}^{t} x_{i\tau} - \lvert N_k\rvert\ z_{kt} \le 0 \qquad k\in\mathcal B,\ t\in\mathcal T \qquad \text{(8)}
$$

$$
\sum_{i\in N_k}\sum_{\tau=0}^{t} x_{i\tau} - z_{kt} \ge 0 \qquad k\in\mathcal B,\ t\in\mathcal T \qquad \text{(9)}
$$

$$
\sum_{t\in\mathcal T} t\left(y_{kt}-x_{it}\right) \ge p_i \qquad k\in\mathcal B,\ i\in N_k \qquad \text{(10)}
$$

$$
\sum_{k\in\mathcal B} b(k)\left(z_{kt}-\sum_{\tau=0}^{t-\rho_k} y_{k\tau}\right) \le \Omega \qquad t\in\mathcal T \qquad \text{(11)}
$$

$$
\sum_{k\in\mathcal B}\ \sum_{\tau=\max\lbrace 0,\ t-\rho_k+1\rbrace}^{t} y_{k\tau} \le m_2 \qquad t\in\mathcal T \qquad \text{(12)}
$$

$$
\sum_{t\in\mathcal T} y_{kt} = 1 \qquad k\in\mathcal B \qquad \text{(13)}
$$

$$
T_k \ge \sum_{t\in\mathcal T} t\ y_{kt} + \rho_k - d_k,\quad T_k\ge 0 \qquad k\in\mathcal B \qquad \text{(14)}
$$

$$
x_{it},\ y_{kt},\ z_{kt}\in\lbrace 0,1\rbrace,\quad T_k\in\mathbb R_+ \qquad \text{(15)}
$$

In (11), the inner sum is empty, and therefore 0, when $t \lt \rho_k$.

## Constraint families

| Key in `model.jl` | Equation | Role | Expert | AutoLR |
|---|---|---|:-:|:-:|
| `c6` | (6) | each job starts exactly once on stage 1 | | |
| `c7` | (7) | stage-1 machine capacity per time period (couples all jobs) | ✓ | ✓ |
| `c8` | (8) | upper link: $z_{kt}=1$ once any job of batch $k$ has started | | ✓ |
| `c9` | (9) | lower link: $z_{kt}=0$ until a job of batch $k$ has started | | ✓ |
| `c10` | (10) | a batch starts stage 2 only after all its jobs finish stage 1 | | |
| `c11` | (11) | shared storage capacity per time period (couples all batches) | ✓ | ✓ |
| `c12` | (12) | stage-2 machine capacity per time period (couples all batches) | ✓ | ✓ |
| `c13` | (13) | each batch starts exactly once on stage 2 | | |
| `c14` | (14) | tardiness definition | | |

In `model.jl`, $T_k\ge 0$ is a variable lower bound and is not part of the `c14` rows. The domains (15) are not a family.

## Relaxations

### Expert (published)

The paper dualizes (7), (11) and (12), three time-indexed shared-resource rows. The relaxed problem then decomposes into independent per-batch subproblems, each solved by the dynamic program of the related batch-processing study by the same authors (Gu, Memar, Zinder 2018; see [P08](../P08_flexible_flowshop_batching/)). No alternative relaxation is compared in the paper (`expert_relaxation.json`).

### AutoLR

AutoLR dualizes the three expert families plus the two batch-start links `c8` and `c9`. It is the final relaxation of all 9 medium-instance LLM–LLM runs (9/9 votes).

This relaxation is a superset of the expert families. Both leave 6 blocks on the medium instances. AutoLR dualizes most rows (94.9% on medium instances).

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k=2,\dots,8$ parts (imbalance factor 5) and keeps the partition with the fewest border rows. The border rows are dualized, and they need not form whole families. On P07 the runs finish normally but end with bounds weaker than the expert relaxation's. Mean Dual AUC is 0.305 (medium) and 0.067 (hard), against 0.634 / 0.562 for the expert and 0.705 / 0.678 for the final LLM–LLM runs.

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). AutoLR is selected on medium instances and reused unchanged on hard instances.

| Metric | Expert | AutoLR |
|---|--:|--:|
| Dual AUC, medium | 0.634 | **0.705** |
| Dual AUC, hard | 0.562 | **0.678** |
| Dualized rows, medium (%) | 19.0 | 94.9 |
| Blocks, medium | 6 | 6 |
| LR bound gap, medium (%) (LP: 34.6) | **23.2** | 23.3 |
| LR bound gap, hard (%) (LP: 32.4) | 24.7 | **24.6** |
| First bound, hard (s) | 3.6 | **2.1** |
| Converged, hard | 1/3 | 3/3 |
| Bundle iterations, hard | 47 | 49 |
| Bound term $B$ / time loss $D$ / $S=B-D$, hard | 0.753 / 0.191 / 0.562 | 0.754 / 0.076 / 0.678 |

Bound gaps are measured against the 120 s Gurobi incumbent. The LP column uses the optimal LP-relaxation bound of the original formulation.

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5983 | 0.4031 | 0.5983 | 0.5385 | 0.6112 | 0.6716 | **0.6914** |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 393 relaxed rows and 6 blocks. Dual AUC 0.661 | 1,965 relaxed rows and 6 blocks. Dual AUC 0.742 | 1,187 relaxed rows and 8 blocks. Dual AUC 0.351 |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 8.80 / **1.09** | 21.69 / 1.23 | >100 / 42.76 | fail |

The generated programs run a time-indexed batch scheduler under the storage limit, with permutation swaps and insertions. The LR-aware programs order batches by their expected stage-2 start under $\bar x$, and one program uses $\lambda$ as time prices.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 45 jobs (6 batches, $m_1=5$, $m_2=2$) | `instances/medium/P07_45_6_5_2_{1,2,3}.npz` | 0.00–14.64 |
| Hard | 50 jobs (6 batches, $m_1=5$, $m_2=2$) | `instances/hard/P07_50_6_5_2_{1,2,3}.npz` | 16.06–20.38 |

The gaps come from the paper's reference solve (Gurobi on all cores, 120 s); 0.00 means Gurobi proved optimality.

### Generator

Summary of `generator/p07.py` and `generator/generate_p07.py`. The source paper describes its instance-generation method. Levels are defined with Gurobi defaults on the generation machine:

- **Hard:** MIP gap ≥ 3% at 120 s.
- **Medium:** gap ≥ 1% at 60 s and < 3% at 120 s.

Both levels follow the paper's rules with storage multiplier $h=2$ ($\Omega = h\cdot b_{\max}$), 6 predefined batches, $m_1=5$ and $m_2=2$ (`LEVELS` in `generate_p07.py`); only the number of jobs differs between the levels, and the instances of a level differ only in their random draws. Most instances of this model either solve to optimality or stay above a 10% gap, so in practice a medium instance is one that proves optimality between 60 s and 120 s. On the generation machine the medium instances solved in 70–114 s, and the hard instances ended at a 12.9–23.5% gap. The slowest medium instance (113.9 s) is close to the threshold, so the medium level should be re-checked first if the machine or Gurobi version changes.

The shipped npz files are the paper's instances and the reference for all results. The generator draws new instances of the same distribution, one per level and seed given with `--seeds` (required). Run from the repository root. The script resolves its paths from its own location, so it also runs from `generator/` or any other directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. Output goes to `generated/<level>/` in this benchmark folder, named `..._s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

```bash
python benchmarks/validation/P07_hybrid_flow_shop_storage/generator/generate_p07.py --level medium hard --seeds <your seeds>            # write npz files
python benchmarks/validation/P07_hybrid_flow_shop_storage/generator/generate_p07.py --level medium hard --seeds <your seeds> --verify   # also re-solve with Gurobi (~2 min each)
```

The generator needs `numpy` and `gurobipy`. `p07.py` imports `gurobipy` at module level, although generating the data does not solve any model, so a Gurobi license is needed only for `--verify`. Existing files are kept unless `--force` is given.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, family count, expert/AutoLR family keys, instance lists), read by `benchmarks/registry.py`. |
| `model.jl` | NPZ loader `load_P07_npz` and JuMP builder `build_P07_model`, which returns `(model, groups)`. It is registered with `register_benchmark!("P07", ...)`. |
| `expert_relaxation.json` | The published relaxation, with each relaxed constraint, its location in the paper, the stated reason, the decomposition effect, and noted ambiguities (batch index range in (8)–(10), empty sum in (11), rounding of (1)). |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P07_hybrid_flow_shop_storage/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p07.py` | Data generator (`generate_instance`, `to_arrays`) and a gurobipy reference model (`build_model`). |
| `generator/generate_p07.py` | CLI that writes new medium and hard instances (`--level`, `--seeds`, `--verify`, `--dry-run`, `--force`). |
| `instances/medium/`, `instances/hard/` | The three npz instances of each level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
