# P01 · Capacitated multi-item lot sizing

Several products share one production resource whose capacity is limited in every period. For each product and period, the model decides whether to set up and how much to produce, so that demand is met from production and inventory at minimum production, holding and setup cost.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Gao, Z., Li, D., Wang, D., & Yu, Z. (2024). Lagrange Relaxation for the Capacitated Multi-Item Lot-Sizing Problem. *Applied Sciences*, 14(15), 6517. [doi:10.3390/app14156517](https://doi.org/10.3390/app14156517) |
| Type / sense | LS (lot sizing), minimization |
| Constraint families | $m_{\text{model}}=5$; search space: $\lvert\mathcal Z\rvert$ = 25 relaxations of at most $k_{\max} = 3$ families |
| Expert relaxation | `c3`: period capacity (3) |
| AutoLR relaxation | `c3`: period capacity (3), the same as Expert |

## Formulation

The model follows the capacitated lot-sizing problem (CLSP) of Gao et al. (2024), as given in the paper's supplementary material.

### Sets and parameters

- $I$: products; $T$: periods.
- $p_{it}$: unit production cost; $h_{it}$: unit holding cost; $s_{it}$: setup cost; $d_{it}$: demand.
- $a_i$: capacity used per unit of product $i$; $C_t$: capacity of period $t$; $M$: a large linking constant.

In the instances and in `model.jl`, the costs depend only on the item ($p_i$, $h_i$, $s_i$; npz arrays `p`, `h`, `s`). The capacity use is $a_i = 1$, so the capacity row is $\sum_i x_{it} \le C_t$. The linking constant is item-specific: $M_i = \max(\sum_t d_{it}, 1)$.

### Decision variables

- $x_{it} \ge 0$: production quantity of product $i$ in period $t$.
- $I_{it} \ge 0$: end-of-period inventory. This is not the product set $I$; in `model.jl` it is `Inv[i,t]`, defined for $t = 0,\dots,\lvert T\rvert$.
- $y_{it} \in \lbrace 0,1\rbrace$: setup indicator.

### MILP

$$\min\quad z=\sum_{t=1}^{T}\sum_{i=1}^{I}\left(p_{it}x_{it}+h_{it}I_{it}+s_{it}y_{it}\right) \qquad \text{(1)}$$

$$I_{i,t-1}+x_{it}-I_{it}=d_{it} \qquad \forall i\in I,\ t\in T \qquad \text{(2)}$$

$$\sum_{i\in I}a_i x_{it}\le C_t \qquad \forall t\in T \qquad \text{(3)}$$

$$x_{it}\le M y_{it} \qquad \forall i\in I,\ t\in T \qquad \text{(4)}$$

$$I_{i0}=0,\qquad I_{iT}=0 \qquad \forall i\in I \qquad \text{(6)}$$

$$x_{it}\ge 0,\quad I_{it}\ge 0,\quad y_{it}\in\lbrace 0,1\rbrace \qquad \forall i\in I,\ t\in T$$

The numbers (2), (3), (4) and (6) are the source-paper constraint numbers that `model.jl` uses for its family keys.

## Constraint families

| Key in `model.jl` | Equation | Role | Expert | AutoLR |
|---|---|---|:-:|:-:|
| `c2` | (2) inventory balance | Links consecutive periods of one product | | |
| `c3` | (3) capacity, one row per period | The only family that couples several products within a period | ✓ | ✓ |
| `c4` | (4) setup linking $x_{it} \le M_i y_{it}$ | Production only in setup periods | | |
| `c6_init` | (6) $I_{i0}=0$ | Initial inventory | | |
| `c6_term` | (6) $I_{iT}=0$ | Terminal inventory | | |

- `groups` also contains `c6`, an alias that bundles `c6_init` and `c6_term`. AutoLR builds its family space from the constraint names (`c2_…`, `c3_…`, `c4_…`, `c6_init_…`, `c6_term_…`), so the space has the five families above. That is why $m_{\text{model}} = 5$.
- Nonnegativity and the binary domain of $y$ are variable bounds and domains. They are not families and are never dualized.

## Relaxations

### Expert (published)

Gao et al. relax the capacity constraints (3), the only family that couples several products within a period. Relaxing them splits the problem into independent single-item uncapacitated lot-sizing subproblems, which the source paper solves by dynamic programming. In the AutoLR engine, the same subproblems are solved as generic MILPs by Gurobi. On a medium instance, this relaxation dualizes 90 rows (0.7 % of all rows) and leaves 75 blocks.

### AutoLR

AutoLR selects `c3` alone, which reproduces the expert relaxation. All nine medium-instance LLM–LLM runs (three replicates on each of the three medium instances) end with this composition, so it is selected by majority vote. It is then reused unchanged on the hard instances.

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k = 2,\dots,8$ parts (imbalance factor 5) and keeps the partition with the fewest border rows; those rows are dualized. On P01 this partition coincides with the expert relaxation. Its mean Dual AUC is 0.975 on the medium instances and 0.951 on the hard ones, identical to Expert.

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). All runs use the same bundle engine with generic Gurobi MILP subproblems. Bound gaps are measured against the 120 s Gurobi incumbent.

| Metric | Expert | AutoLR |
|---|---:|---:|
| Dual AUC, medium (mean of 3) | 0.975 | 0.975 |
| Dual AUC, hard (mean of 3) | 0.951 | 0.951 |
| Dualized rows / blocks, medium | 0.7 % / 75 | 0.7 % / 75 |
| LR bound gap, medium (LP gap 61.3 %) | 0.2 % | 0.2 % |
| LR bound gap, hard (LP gap 59.5 %) | 2.2 % | 2.2 % |
| Bundle iterations, hard | 28 | 28 |
| Time to first bound, hard | 3.1 s | 3.1 s |
| Converged (bundle stopping test), hard | 3/3 | 3/3 |

The next table gives the mean Dual AUC of each search policy over the six instances (supplementary benchmark-level results):

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.9626 | 0.6693 | 0.9626 | 0.9597 | 0.8363 | 0.9626 | 0.9626 |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 90 relaxed rows and 75 blocks. Dual AUC 0.975 | Same as Expert | Same as Expert |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent; negative values improve on that incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 5.92 / **−1.90** | 1.53 / −1.48 | fail | fail |

The generated programs shift capacity overflow to earlier periods, solve Wagner–Whitin DPs, and search by merging and splitting lots. The LR-aware programs repair $x(\lambda)$, $\bar x$ and recent iterates, price the DP by $\lambda$ and seed it with the setups of $\bar x$. The LR-blind programs start lot-for-lot or from Dixon–Silver, relax the expert rows and run their own subgradient method, so they rebuild the published decomposition from the formulation alone.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 75 items, 90 periods | `P01_75_90_0.90_1.npz`, `P01_75_90_0.90_2.npz`, `P01_75_90_0.90_3.npz` | 0.12–0.27 |
| Hard | 100 items, 100 periods | `P01_100_100_0.90_1.npz`, `P01_100_100_0.90_2.npz`, `P01_100_100_0.90_3.npz` | 1.53–3.06 |

Gaps are the range over the three instances of a 120 s Gurobi run on all cores, as reported in the paper.

### Generator

These notes summarize `generator/p01.py` and `generator/generate_p01.py`.

- **Data rules.** The source paper describes its instance-generation method, and `p01.py` follows it:
  - Item costs are drawn as $p_i \sim U\lbrace 1..8\rbrace$, $h_i \sim U\lbrace 1..4\rbrace$ and $s_i \sim U\lbrace 100..2000\rbrace$, and demand as $d_{it} \sim U\lbrace 0..100\rbrace$.
  - Raw capacities $C_t \sim U\lbrace 800..2000\rbrace$ are scaled so that total demand divided by total capacity equals the target utilization (0.90 here).
  - Capacity is then raised wherever cumulative demand would exceed cumulative capacity.
- **Levels.** The levels were defined with Gurobi defaults on the generation machine:
  - *Hard*: MIP gap ≥ 3 % at 120 s.
  - *Medium*: MIP gap ≥ 1 % at 60 s and < 3 % at 120 s.

  Each level fixes one size and utilization 0.90 (`LEVELS` in `generate_p01.py`); the instances of a level differ only in their random draws. The level criteria were checked with default threads, so those gaps differ from the all-core gaps above.

The shipped npz files are the paper's instances and the reference for all results. To generate new instances of the same distribution, run from the repository root:

```bash
python benchmarks/validation/P01_capacitated_lot_sizing/generator/generate_p01.py --level medium --seeds <your seeds>        # or: --level hard medium
```

- **Paths.** The script resolves its paths from its own location, so it can be run from any directory (for example `cd generator && python generate_p01.py --level medium --seeds 1001 1002 1003`). It finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed.
- **Requirements.** `numpy` and `gurobipy`, which the generator modules import when they load, and a Gurobi license for the solves (`--verify`).
- **Output location.** Files are written to `generated/<level>/` in this benchmark folder, one per seed, named `..._s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.
- **Options.**
  - `--seeds`: random seeds of the new instances, one file per level and seed (required).
  - `--verify`: re-solves each instance with Gurobi to check the level criteria (about 2 min per instance).
  - `--force`: overwrites existing files.
  - `--dry-run`: only prints file names.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, number of families, expert and AutoLR family keys, instance lists). |
| `model.jl` | `load_P01_npz` (npz loader) and `build_P01_model` (JuMP builder returning `(model, groups)`), registered as `"P01"`. |
| `expert_relaxation.json` | The published relaxation, with its constraint, location in the source paper, reason, decomposition effect and noted ambiguities. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P01_capacitated_lot_sizing/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p01.py` | Data rules (`generate_instance`, `to_arrays`) and a Gurobi reference model. |
| `generator/generate_p01.py` | Command-line script that writes the npz files. |
| `instances/medium/`, `instances/hard/` | Three npz instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
