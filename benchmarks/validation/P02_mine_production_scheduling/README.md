# P02 · Constrained long-term production scheduling

This benchmark schedules the extraction of the blocks of an open-pit mine over several periods. Every block must be extracted exactly once and sent either to the mill or to the waste dump. The goal is to maximize discounted value while respecting a minimum mill grade, processing and mining capacities, and slope (precedence) rules.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Moosavi, E., Gholamnejad, J., Ataee-pour, M., & Khorram, E. (2014). Improvement of Lagrangian Relaxation Performance for Open Pit Mines Constrained Long-Term Production Scheduling Problem. *Journal of Central South University*, 21, 2848–2856. [doi:10.1007/s11771-014-2250-7](https://doi.org/10.1007/s11771-014-2250-7) |
| Type / sense | MI (mining), maximization |
| Constraint families | $m_{\text{model}}=5$; search space: $\lvert\mathcal Z\rvert$ = 25 relaxations of at most $k_{\max} = 3$ families |
| Expert relaxation | `c2`, `c3`, `c4`: grade blending (2), processing capacity (3), mining capacity (4) |
| AutoLR relaxation | `c2`, `c3`, `c4`: the same as Expert |

## Formulation

The model is the constrained long-term production scheduling problem (CLTPSP) of Moosavi et al. (2014), as given in the paper's supplementary material.

### Sets and parameters

- $\mathcal N=\lbrace 1,\dots,N\rbrace$: blocks; $\mathcal T=\lbrace 1,\dots,T\rbrace$: periods; $\mathcal D=\lbrace 1,\dots,D\rbrace$: processing types (destinations).
- $p$: the mill (target) type. The instances use $D = 2$ (mill and waste dump), and the mill is `target_d = 0` in the 0-indexed npz.
- $\operatorname{Pred}(l)$: predecessor (overlying) blocks of block $l$; $Y_l = \lvert\operatorname{Pred}(l)\rvert$.
- $V_{ntd}$: discounted net present value of sending block $n$ to type $d$ in period $t$.
- $Q_n^o, Q_n^w$: ore and waste tonnage; $g_n$: average grade.
- $L_g^t$: lower bound on the mill grade; $P_{\max}^t$: ore-processing capacity; $M_{\max}^t$: total mining (ore plus waste) capacity.

### Decision variables

- $b_{ntd}\in\lbrace 0,1\rbrace$ is 1 if block $n$ is extracted in period $t$ and sent to type $d$. There are no other variables.

### MILP

$$\max_{b}\quad \sum_{n\in\mathcal N}\sum_{t\in\mathcal T}\sum_{d\in\mathcal D} V_{ntd}b_{ntd} \qquad \text{(1)}$$

$$\sum_{n\in\mathcal N}(g_n-L_g^t)Q_n^o b_{ntp}\ge 0 \qquad \forall t\in\mathcal T \qquad \text{(2)}$$

$$\sum_{n\in\mathcal N}Q_n^o b_{ntp}\le P_{\max}^t \qquad \forall t\in\mathcal T \qquad \text{(3)}$$

$$\sum_{n\in\mathcal N}\sum_{d\in\mathcal D}(Q_n^o+Q_n^w)b_{ntd}\le M_{\max}^t \qquad \forall t\in\mathcal T \qquad \text{(4)}$$

$$\sum_{t\in\mathcal T}\sum_{d\in\mathcal D}b_{ntd}=1 \qquad \forall n\in\mathcal N \qquad \text{(5)}$$

$$Y_l b_{ltd}-\sum_{y\in\operatorname{Pred}(l)}\sum_{r\in\mathcal T:\ r\le t}\sum_{d'\in\mathcal D}b_{yrd'}\le 0 \qquad \forall l\in\mathcal N,\ t\in\mathcal T,\ d\in\mathcal D \text{ with } Y_l>0 \qquad \text{(6)}$$

Numbers (1)–(6) follow the source model and the `model.jl` keys `c2`–`c6`. The source paper states its Lagrangian relaxation on a special-structure reformulation and attaches multipliers to its constraints (4), (8) and (9). There, (8) is the grade-blending row and (9) the processing-capacity row, which correspond to `c2` and `c3` here (see `expert_relaxation.json`, which also notes inconsistent index notation in the source).

## Constraint families

| Key in `model.jl` | Equation | Role | Expert | AutoLR |
|---|---|---|:-:|:-:|
| `c2` | (2) grade blending, one row per period | Minimum mill grade; couples all blocks sent to the mill in a period | ✓ | ✓ |
| `c3` | (3) processing capacity, one row per period | Couples ore blocks within a period | ✓ | ✓ |
| `c4` | (4) mining capacity, one row per period | Couples all blocks within a period | ✓ | ✓ |
| `c5` | (5) reserve, one row per block | Each block extracted exactly once | | |
| `c6` | (6) slope precedence, one row per (block, period, type) | 45-degree rule linking a block to its overlying blocks | | |

The binary domain of $b$ is not a family.

## Relaxations

### Expert (published)

Moosavi et al. relax (2), (3) and (4). On a medium instance this relaxation dualizes 24 rows (1.7 % of all rows, three rows for each of the 8 periods) and leaves a single block.

### AutoLR

AutoLR selects the same three families, `c2`, `c3` and `c4`. No composition reached a majority: this one ended 3 of the 9 medium-instance LLM–LLM runs. It was chosen because it has the highest mean Dual AUC over the three medium instances among the final compositions. It is then reused unchanged on the hard instances.

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k = 2,\dots,8$ parts (imbalance factor 5) and dualizes the border rows of the partition with the fewest of them. On the medium instance shown below, it dualizes 184 rows and leaves 2 blocks, with Dual AUC 0.765, the same as Expert on that instance.

| | hMETIS | Expert | LLM–LLM (final, mean) |
|---|---:|---:|---:|
| Mean Dual AUC, medium | 0.789 | 0.783 | 0.789 |
| Mean Dual AUC, hard | 0.701 | 0.697 | 0.709 |

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). All runs use the same bundle engine with generic Gurobi MILP subproblems. Bound gaps are measured against the 120 s Gurobi incumbent.

| Metric | Expert | AutoLR |
|---|---:|---:|
| Dual AUC, medium (mean of 3) | 0.783 | 0.783 |
| Dual AUC, hard (mean of 3) | 0.697 | 0.697 |
| Dualized rows / blocks, medium | 1.7 % / 1 | 1.7 % / 1 |
| LR bound gap, medium (LP gap 26.5 %) | 24.9 % | 24.9 % |
| LR bound gap, hard (LP gap 43.5 %) | 43.4 % | 43.4 % |
| Bundle iterations, hard | 32 | 32 |
| Time to first bound, hard | 1.5 s | 1.5 s |
| Converged (bundle stopping test), hard | 1/3 | 1/3 |

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.7398 | 0.7362 | 0.7426 | 0.7488 | 0.7452 | 0.7491 | 0.7490 |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 24 relaxed rows and 1 block. Dual AUC 0.765 | Same as Expert | 184 relaxed rows and 2 blocks. Dual AUC 0.765 |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 38.62 / **0.85** | 23.37 / 2.06 | >100 / 5.25 | fail |

The generated programs sweep the periods in precedence-feasible order, solve a mill or waste knapsack per period, and search by block shifts and swaps. The LR-aware programs price the blocks by $\lambda$ and rank them by their period mass in $\bar x$, $x(\lambda)$ and the iterates. The LR-blind programs pack waste in topological order and select mill blocks greedily.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 2×5×9 blocks (90 blocks), T = 8, D = 2 | `P02_2_5_9_T8_D2_high_1.npz`, `P02_2_5_9_T8_D2_high_2.npz`, `P02_2_5_9_T8_D2_high_3.npz` | 0.00–3.83 |
| Hard | 2×5×10 blocks (100 blocks), T = 8, D = 2 | `P02_2_5_10_T8_D2_high_1.npz`, `P02_2_5_10_T8_D2_high_2.npz`, `P02_2_5_10_T8_D2_high_3.npz` | 10.97–25.95 |

Gaps are the range over the three instances of a 120 s Gurobi run on all cores, as reported in the paper. A gap of 0.00 means that Gurobi proved optimality.

### Generator

These notes summarize `generator/p02.py` and `generator/generate_p02.py`.

- **Synthetic data.** The source paper gives the model and mentions a 150-block synthetic set and a 6,770-block mine, but not how the data were generated. All data rules are therefore this generator's own design:
  - The blocks lie on an `nx × ny × nz` grid.
  - The orebody comes from Gaussian clusters, with synthetic grades and tonnages and a price–cost NPV.
  - Slope precedence follows a 45-degree rule: a block needs the 3×3 neighborhood one layer above.
  - The mill grade bound is $L_g = 0.95 \times$ the global average grade (grade tightness `high`).
- **Levels.** The levels were defined with Gurobi defaults on the generation machine:
  - *Hard*: MIP gap ≥ 3 % at 120 s.
  - *Medium*: MIP gap ≥ 1 % at 60 s and < 3 % at 120 s.

  Both levels use T = 8, D = 2 and tightness `high`. Hard is one layer deeper than medium (nz = 10 vs 9), and the instances of a level differ only in their random draws (`LEVELS` in `generate_p02.py`). Thin, deep grids proved much harder than flat ones with the same block count.

The shipped npz files are the paper's instances and the reference for all results. To generate new instances of the same distribution, run from the repository root:

```bash
python benchmarks/validation/P02_mine_production_scheduling/generator/generate_p02.py --level medium --seeds <your seeds>        # or: --level hard medium
```

- **Paths.** The script resolves its paths from its own location, so it can be run from any directory (for example `cd generator && python generate_p02.py --level medium --seeds 1001 1002 1003`). It finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed.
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
| `model.jl` | `load_P02_npz` (npz loader) and `build_P02_model` (JuMP builder returning `(model, groups)`), registered as `"P02"`. |
| `expert_relaxation.json` | The published relaxation, with location in the source paper, reasons, decomposition effect and noted ambiguities (reformulated equation numbers, index notation). |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P02_mine_production_scheduling/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p02.py` | Data rules (`generate_instance`, `to_arrays`) and a Gurobi reference model. |
| `generator/generate_p02.py` | Command-line script that writes the npz files. |
| `instances/medium/`, `instances/hard/` | Three npz instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
