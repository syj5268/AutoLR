# P03 · Long-term production scheduling in an open-pit mine

This benchmark chooses the period in which each block of an open-pit mine is mined, if it is mined at all. The goal is to maximize uncertainty-weighted discounted value while respecting lower and upper bounds on the mill grade, processing and mining capacities, and slope (precedence) rules.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Tolouei, K., Moosavi, E., Bangian Tabrizi, A. H., Afzal, P., & Aghajani Bazzazi, A. (2021). An Optimisation Approach for Uncertainty-Based Long-Term Production Scheduling in Open-Pit Mines Using Meta-Heuristic Algorithms. *International Journal of Mining, Reclamation and Environment*, 35(2), 115–140. [doi:10.1080/17480930.2020.1773119](https://doi.org/10.1080/17480930.2020.1773119) |
| Type / sense | MI (mining), maximization |
| Constraint families | $m_{\text{model}}=6$; search space: $\lvert\mathcal Z\rvert$ = 56 relaxations of at most $k_{\max} = 4$ families |
| Expert relaxation | `c3`, `c5`, `c6`: grade lower bound (3), processing capacity (5), mining capacity (6) |
| AutoLR relaxation | `c3`, `c7`: grade lower bound (3) and slope precedence (8) |

## Formulation

The model is the uncertainty-aware long-term production scheduling problem (LTPSP) of Tolouei et al. (2021), as given in the paper's supplementary material.

### Sets and parameters

- $n = 1,\dots,N$: blocks; $t = 1,\dots,T$: periods. For a target block $k$, its overlying blocks are indexed $y = 1,\dots,Y_k$.
- $NV_n^t$: net value of mining block $n$ in period $t$; $r$: per-period discount rate.
- $g_n$: average grade; $O_n$, $W_n$: ore and waste tonnage.
- $G_{\max}$, $G_{\min}$: maximum and minimum average grade of the ore sent to the mill in a period.
- $PC_{\max}$: processing capacity; $MC_{\max}$: mining capacity.
- $PI_n$: indicator-kriging probability index of block $n$, used by the uncertainty-based objective.

In the npz files, `NV[n,t]` already includes the discount factor and $PI_n$. `G_min`, `G_max`, `P_max` and `M_max` are stored per period; the generator sets them to the same value in every period.

### Decision variables

- $X_n^t\in\lbrace 0,1\rbrace$ is 1 if block $n$ is mined in period $t$.

### MILP

$$\max\quad Z=\sum_{n=1}^{N}\sum_{t=1}^{T}\frac{NV_n^t}{(1+r)^t}X_n^t \qquad \text{(1)}$$

$$\max\quad Z'=\sum_{n=1}^{N}\sum_{t=1}^{T}\frac{NV_n^t}{(1+r)^t}PI_n X_n^t$$

$$\sum_{n=1}^{N}(g_n-G_{\max})O_n X_n^t\le 0 \qquad \forall t \qquad \text{(2)}$$

$$\sum_{n=1}^{N}(g_n-G_{\min})O_n X_n^t\ge 0 \qquad \forall t \qquad \text{(3)}$$

$$\sum_{t=1}^{T}X_n^t\le 1 \qquad \forall n \qquad \text{(4)}$$

$$\sum_{n=1}^{N}O_n X_n^t\le PC_{\max} \qquad \forall t \qquad \text{(5)}$$

$$\sum_{n=1}^{N}(O_n+W_n)X_n^t\le MC_{\max} \qquad \forall t \qquad \text{(6)}$$

$$Y_k X_k^t-\sum_{y=1}^{Y_k}\sum_{r=1}^{t}X_y^r\le 0 \qquad \forall k,\ \forall t \qquad \text{(8)}$$

The instances use the uncertainty-based objective $Z'$ with discount factor $(1+r)^{-(t-1)}$. This scales the objective by the constant $1+r$ and leaves the optimal schedules and all reported ratios unchanged. The slope constraint is (8) in the numbering above, while `model.jl` names it `c7` (see the note below).

## Constraint families

| Key in `model.jl` | Equation | Role | Expert | AutoLR |
|---|---|---|:-:|:-:|
| `c2` | (2) grade upper bound, one row per period | Maximum mill grade | | |
| `c3` | (3) grade lower bound, one row per period | Minimum mill grade; couples all blocks in a period | ✓ | ✓ |
| `c4` | (4) reserve, one row per block | Each block mined at most once | | |
| `c5` | (5) processing capacity, one row per period | Couples ore blocks within a period | ✓ | |
| `c6` | (6) mining capacity, one row per period | Couples all blocks within a period | ✓ | |
| `c7` | (8) slope precedence, one row per (block, period) | 45-degree rule linking a block to its overlying blocks | | ✓ |

- **Numbering.** `model.jl` numbers the slope family `c7` in its group key, its constraint names (`c7_l…_t…`) and `benchmark.json`. The paper's supplementary formulation and its relaxation tables label the same constraint (8). They are the same rows: on the medium instance below, AutoLR's 3,852 relaxed rows are the 12 rows of `c3` plus 3,840 rows of `c7`, which is 320 non-surface blocks × 12 periods.
- The binary domain of $X$ is not a family.

## Relaxations

### Expert (published)

Tolouei et al. relax (3), (5) and (6). The source paper splits the relaxed problem into sub-problems solved by dynamic programming. `expert_relaxation.json` also notes that the other grade-blending constraint, (2), is not relaxed.

In the AutoLR engine, the expert relaxation dualizes 36 rows (0.8 % of all rows) and leaves a single block. That block is solved as a generic MILP.

### AutoLR

AutoLR dualizes the grade lower bound `c3` and the slope precedence `c7`, keeping the capacities. This removes 90.2 % of the rows on the medium instances and still leaves a single block.

- **Selection.** No composition reached a majority: this one ended 3 of the 9 medium-instance LLM–LLM runs. It was chosen as the final composition with the highest mean Dual AUC over the three medium instances, and is reused unchanged on the hard instances.

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k = 2,\dots,8$ parts (imbalance factor 5) and dualizes the border rows of the partition with the fewest of them. On the medium instance below, it dualizes 816 rows and leaves 2 blocks, with Dual AUC 0.709. On two of the hard instances, the first bound arrives only after 100 to 122 seconds.

| | hMETIS | Expert | LLM–LLM (final, mean) |
|---|---:|---:|---:|
| Mean Dual AUC, medium | 0.796 | 0.733 | 0.888 |
| Mean Dual AUC, hard | 0.233 | 0.143 | 0.892 |

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). All runs use the same bundle engine with generic Gurobi MILP subproblems. Bound gaps are measured against the 120 s Gurobi incumbent. In the table, the bound term $B$ is the normalized bound the run reaches and the time loss $D$ is the area it loses before its first bound and while its best bound climbs to $B$, so Dual AUC $= B - D$. A superscript ¹ means that only one of the three hard instances contributes.

| Metric | Expert | AutoLR |
|---|---:|---:|
| Dual AUC, medium (mean of 3) | 0.733 | 0.887 |
| Dual AUC, hard (mean of 3) | 0.143 | 0.889 |
| Dualized rows / blocks, medium | 0.8 % / 1 | 90.2 % / 1 |
| LR bound gap, medium (LP gap 11.4 %) | 22.9 % | 11.4 % |
| LR bound gap, hard (LP gap 10.7 %) | 32.9 %¹ | 10.7 % |
| Bundle iterations, hard | 1 | 126 |
| Time to first bound, hard | 51.8 s¹ | 1.9 s |
| Converged (bundle stopping test), hard | 0/3 | 1/3 |
| Bound term $B$ / time loss $D$, hard | 0.251 / 0.108 | 0.904 / 0.015 |

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.4378 | 0.8067 | 0.8692 | 0.8884 | 0.8876 | 0.8890 | 0.8896 |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 36 relaxed rows and 1 block. Dual AUC 0.771 | 3,852 relaxed rows and 1 block. Dual AUC 0.872 | 816 relaxed rows and 2 blocks. Dual AUC 0.709 |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent; negative values improve on that incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 15.66 / −0.54 | 2.40 / **−0.62** | 33.47 / 30.97 | fail |

The generated programs use topological list scheduling, delay or drop a block together with all its successors, and search by insertion and successor-set moves. The LR-aware programs adjust the block values by $\lambda$ plus a bonus from $\bar x$. The LR-blind programs relax the expert rows and run their own subgradient method with maximum-closure pits, so they rebuild the published decomposition from the formulation alone.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 8×8×6 blocks (384 blocks), T = 12 | `P03_8_8_6_T12_medium_1.npz`, `P03_8_8_6_T12_medium_2.npz`, `P03_8_8_6_T12_medium_3.npz` | 1.82–2.50 |
| Hard | 12×12×6 blocks (864 blocks), T = 12 | `P03_12_12_6_T12_medium_1.npz`, `P03_12_12_6_T12_medium_2.npz`, `P03_12_12_6_T12_medium_3.npz` | 4.67–8.20 |

Gaps are the range over the three instances of a 120 s Gurobi run on all cores, as reported in the paper. The `medium` in the file names is the grade-tightness setting, not the level.

### Generator

These notes summarize `generator/p03.py` and `generator/generate_p03.py`.

- **Synthetic data.** The source paper gives the model, 12 periods and a 10 % discount rate, but not how its 4,750-block synthetic data set was built. The generator therefore uses its own rules and no real mine data:
  - The orebody is built from Gaussian clusters, and grade is a cluster-weighted synthetic field.
  - $PI_n$ comes from a heuristic based on the distance to the nearest waste block.
  - NPV follows a synthetic price/cost rule.
  - Slope precedence uses the 3×3 neighborhood one layer above.
  - $G_{\min} = 0.85 \times$ and $G_{\max} = 1.2 \times$ the global average grade (grade tightness `medium`).
- **Not implemented.** The generator implements neither kriging/indicator simulation nor the source paper's LR-BA/PSO multiplier updates.
- **Levels.** The levels were defined with Gurobi defaults on the generation machine:
  - *Hard*: MIP gap ≥ 3 % at 120 s.
  - *Medium*: MIP gap ≥ 1 % at 60 s and < 3 % at 120 s.

  Both levels use T = 12 and tightness `medium` (`LEVELS` in `generate_p03.py`), and the instances of a level differ only in their random draws. Difficulty grows steadily with grid size.

The shipped npz files are the paper's instances and the reference for all results. To generate new instances of the same distribution, run from the repository root:

```bash
python benchmarks/validation/P03_open_pit_mine_scheduling/generator/generate_p03.py --level medium --seeds <your seeds>        # or: --level hard medium
```

- **Paths.** The script resolves its paths from its own location, so it can be run from any directory (for example `cd generator && python generate_p03.py --level medium --seeds 1001 1002 1003`). It finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed.
- **Requirements.** `numpy` and `gurobipy`, which the generator modules import when they load, and a Gurobi license for the solves (`--verify`).
- **Output location.** Files are written to `generated/<level>/` in this benchmark folder, one per seed, named `..._s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.
- **Options.**
  - `--seeds`: random seeds of the new instances, one file per level and seed (required).
  - `--verify`: re-solves each instance with Gurobi (about 2 min per instance).
  - `--force`: overwrites existing files.
  - `--dry-run`: only prints file names.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, number of families, expert and AutoLR family keys, instance lists). |
| `model.jl` | `load_P03_npz` (npz loader) and `build_P03_model` (JuMP builder returning `(model, groups)`), registered as `"P03"`. |
| `expert_relaxation.json` | The published relaxation, with location in the source paper, reasons, decomposition effect and noted ambiguities. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P03_open_pit_mine_scheduling/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p03.py` | Data rules (`generate_instance_p03`, `to_arrays`) and a Gurobi reference model. |
| `generator/generate_p03.py` | Command-line script that writes the npz files. |
| `instances/medium/`, `instances/hard/` | Three npz instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
