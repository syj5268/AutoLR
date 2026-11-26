# P05 · Order batching in steelmaking and continuous casting

This benchmark groups customer orders into charge lots, each a steel-grade/casting-width combination, for steelmaking and continuous casting. It decides how much of each order goes to each admissible lot, in whole slabs, and how many charges each lot uses, with a fixed total number of charges. The goal is to minimize assignment cost, lot holding cost and penalties for unfilled orders.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Tang, L., Wang, G., Liu, J., & Liu, J. (2011). A Combination of Lagrangian Relaxation and Column Generation for Order Batching in Steelmaking and Continuous-Casting Production. *Naval Research Logistics*, 58(4), 370–388. [doi:10.1002/nav.20452](https://doi.org/10.1002/nav.20452) |
| Type / sense | SC (scheduling), minimization |
| Constraint families | $m_{\text{model}}=6$; search space: $\lvert\mathcal Z\rvert$ = 56 relaxations of at most $k_{\max} = 4$ families |
| Expert relaxation | `c2`: order-weight (assignment) rows (2) |
| AutoLR relaxation | `c2`, `c4_lb`: order-weight rows (2) and the lower slab-weight link (4) |

## Formulation

The model is the order-batching MILP of Tang et al. (2011), as given in the paper's supplementary material.

### Sets and parameters

- $N=\lbrace 1,\dots,n\rbrace$: customer orders; $M=\lbrace 1,\dots,m\rbrace$: charge-lot types.
- $M_i\subseteq M$: admissible lots of order $i$; $N_j=\lbrace i\in N: j\in M_i\rbrace$.
- Variables indexed by $(i,j)$ exist only for $(i,j)\in\mathcal A=\lbrace (i,j): j\in M_i\rbrace$. The npz stores this set as the matrix `admissible`.
- $w_i^T$: desired order weight; $w_i^{\min}$, $w_i^{\max}$: slab-weight bounds.
- $T$: charge weight; $P$: number of available charges.
- $c_{ij}$: assignment cost; $q_j$: lot holding cost; $p_i$: penalty for unfilled order weight.

### Decision variables

- $x_{ij}\ge 0$: weight of order-$`i`$ slabs assigned to lot $j$.
- $z_{ij}\in\mathbb Z_{\ge 0}$: number of those slabs.
- $y_j\in\mathbb Z_{\ge 0}$: number of charges in lot $j$.

### MILP

$$\min\quad \sum_{j\in M}\sum_{i\in N_j}c_{ij}x_{ij}+\sum_{j\in M}q_j\left(Ty_j-\sum_{i\in N_j}x_{ij}\right)+\sum_{i\in N}p_i\left(w_i^T-\sum_{j\in M_i}x_{ij}\right) \qquad \text{(1)}$$

$$\sum_{j\in M_i}x_{ij}\le w_i^T \qquad i\in N \qquad \text{(2)}$$

$$\sum_{i\in N_j}x_{ij}\le Ty_j \qquad j\in M \qquad \text{(3)}$$

$$w_i^{\min}z_{ij}\le x_{ij} \qquad (i,j)\in\mathcal A \qquad \text{(4-lb)}$$

$$x_{ij}\le w_i^{\max}z_{ij} \qquad (i,j)\in\mathcal A \qquad \text{(4-ub)}$$

$$\sum_{j\in M}y_j=P \qquad \text{(5)}$$

$$x_{ij}\le w_i^T \qquad (i,j)\in\mathcal A \qquad \text{(6)}$$

$$x_{ij}\ge 0,\quad z_{ij}\in\mathbb Z_{\ge 0} \quad (i,j)\in\mathcal A;\qquad y_j\in\mathbb Z_{\ge 0} \quad j\in M$$

In the supplementary formulation, the integrality conditions on $z$ and $y$ are (7) and (8).

## Constraint families

| Key in `model.jl` | Constraint names | Equation | Role | Expert | AutoLR |
|---|---|---|---|:-:|:-:|
| `c2` | `c2_order_weight_i` | (2) order weight, one row per order | The only family that sums an order's assignments across several lots | ✓ | ✓ |
| `c3` | `c3_lot_capacity_j` | (3) lot capacity, one row per lot | Assigned weight fits the lot's charges | | |
| `c4_lb` | `c4_lb_link_i_j` | (4) lower slab-weight link | $x_{ij}\ge w_i^{\min}z_{ij}$ | | ✓ |
| `c4_ub` | `c4_ub_link_i_j` | (4) upper slab-weight link | $x_{ij}\le w_i^{\max}z_{ij}$ | | |
| `c5` | `c5_total_charges` | (5) total charges, a single row | Couples all lots through the charge count | | |
| `c6` | `c6_xub_i_j` | (6) per-pair upper bound | $x_{ij}\le w_i^T$ | | |

- Source equation (4) is split into two families, `c4_lb` and `c4_ub`. AutoLR builds its family space from the constraint base names in the second column.
- `model.jl` also sets $x_{ij}\le w_i^T$ as a variable bound, so `c6` duplicates a bound.
- Integrality and nonnegativity are domains, not families.

## Relaxations

### Expert (published)

Tang et al. dualize the order-weight rows (2), with one multiplier per order. Family (2) is the only family that sums an order's assignment variables across several lots. Relaxing it makes the remaining constraints lot-local for fixed charge counts, which gives the paper's charge-lot decomposition: one lower-level subproblem per charge lot and a higher-level problem over $y$.

In the generic engine, the expert relaxation dualizes 500 rows (1.1 % of the rows) on a medium instance and leaves a single block.

### AutoLR

AutoLR additionally dualizes the lower slab-weight link `c4_lb`.

- **Selection.** All 9 medium-instance LLM–LLM runs end with this composition, a majority. It is reused unchanged on the hard instances.
- **Structure.** The relaxation is a superset of the expert one. It dualizes 33.9 % of the rows and still leaves a single block.

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k = 2,\dots,8$ parts (imbalance factor 5) and dualizes the border rows of the partition with the fewest of them. On P05, dualizing the border rows gives no positive bound on any of the six instances (the subproblem is unbounded, or its bound stays far below zero), so Dual AUC is 0.000 at both levels, against 0.820 and 0.778 for Expert.

On the medium instance below, the partition dualizes 205 rows and creates 6,356 blocks. Its bound gap exceeds 100 %, where the expert relaxation reaches 5.3 % on that instance.

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). All runs use the same bundle engine with generic Gurobi MILP subproblems. Bound gaps are measured against the 120 s Gurobi incumbent. In the table, the bound term $B$ is the normalized bound the run reaches and the time loss $D$ is the area it loses before its first bound and while its best bound climbs to $B$, so Dual AUC $= B - D$.

| Metric | Expert | AutoLR |
|---|---:|---:|
| Dual AUC, medium (mean of 3) | 0.820 | 0.896 |
| Dual AUC, hard (mean of 3) | 0.778 | 0.871 |
| Dualized rows / blocks, medium | 1.1 % / 1 | 33.9 % / 1 |
| LR bound gap, medium (LP gap 13.1 %) | 5.1 % | 5.1 % |
| LR bound gap, hard (LP gap 17.4 %) | 8.0 % | 7.7 % |
| Bundle iterations, hard | 126 | 217 |
| Time to first bound, hard | 2.8 s | 1.6 s |
| Converged (bundle stopping test), hard | 0/3 | 0/3 |
| Bound term $B$ / time loss $D$, hard | 0.920 / 0.142 | 0.923 / 0.052 |

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.7989 | 0.4394 | 0.7990 | 0.8724 | 0.7316 | 0.8580 | 0.8832 |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 500 relaxed rows and 1 block. Dual AUC 0.822 | 14,820 relaxed rows and 1 block. Dual AUC 0.895 | 205 relaxed rows and 6,356 blocks. Dual AUC 0.000 |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 36.22 / 5.86 | 16.12 / 3.90 | >100 / **0.65** | fail |

The generated programs distribute the charges, round them to the semicontinuous weights, transport orders to lots, and search by charge moves. The LR-aware programs vote charge vectors over the iterates and combine them with $\bar x$ and $x(\lambda)$. The LR-blind programs relax the order-weight rows `c2` of the expert relaxation and run their own subgradient method, so they rebuild the published decomposition from the formulation alone.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 500 orders, penalty ×1.5 | `P05_500_15_1.00_ps1p5_1.npz`, `P05_500_15_1.00_ps1p5_2.npz`, `P05_500_15_1.00_ps1p5_3.npz` | 1.78–2.30 |
| Hard | 400 orders, penalty ×2 | `P05_400_15_1.00_ps2_1.npz`, `P05_400_15_1.00_ps2_2.npz`, `P05_400_15_1.00_ps2_3.npz` | 3.72–4.03 |

Both levels use 15 steel grades and $\gamma = 1.0$. The hard level has fewer orders than the medium one but heavier unfilled-order penalties. Gaps are the range over the three instances of a 120 s Gurobi run on all cores, as reported in the paper.

### Generator

These notes summarize `generator/p05.py` and `generator/generate_p05.py`.

- **Data rules.** The generator follows the source paper's experimental setup, plus a stress test that is not in the paper. The paper explains that it was needed because Gurobi solved every scanned instance size quickly under the original rules.
  - The capacity factor $\gamma$ (weight of the available charges over the total desired weight) is raised to 1.0, from the paper's 0.75–0.85.
  - The unfilled-order penalties $p_i$ are multiplied by `penalty_scale`: ×1.5 for medium and ×2 for hard. The scale is applied after all random draws, so every other value is the same as without scaling. A scale of 1.0 reproduces the paper's rules.
- **Levels.** The levels were defined with Gurobi defaults on the generation machine:
  - *Hard*: an incumbent is found and the MIP gap is ≥ 3 % at 120 s.
  - *Medium*: MIP gap ≥ 1 % at 60 s and < 3 % at 120 s.

  Each level fixes one setting (`LEVELS` in `generate_p05.py`), and the instances of a level differ only in their random draws. In a size scan with penalty ×2 (one random instance per size), the 120 s gap was 4.439 % for 400 orders, 4.185 % for 450, 2.189 % for 500 and 3.144 % for 550, so more orders did not mean a harder instance.

The shipped npz files are the paper's instances and the reference for all results. To generate new instances of the same distribution, run from the repository root:

```bash
python benchmarks/validation/P05_steelmaking_order_batching/generator/generate_p05.py --level medium --seeds <your seeds>        # or: --level hard medium
```

- **Paths.** The script resolves its paths from its own location, so it can be run from any directory (for example `cd generator && python generate_p05.py --level medium --seeds 1001 1002 1003`). It finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed.
- **Requirements.** `numpy` and `gurobipy`, which the generator modules import when they load, and a Gurobi license for the solves (`--verify`).
- **Output location.** Files are written to `generated/<level>/` in this benchmark folder, one per seed, as `P05_{orders}_{grades}_{gamma}_ps{scale}_s{seed}.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.
- **Options.**
  - `--seeds`: random seeds of the new instances, one file per level and seed (required).
  - `--verify`: re-solves each instance with Gurobi (about 2 min per instance).
  - `--force`: overwrites existing files.
  - `--dry-run`: only prints file names.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, number of families, expert and AutoLR family keys, instance lists). |
| `model.jl` | `load_P05_npz` (npz loader) and `build_P05_model` (JuMP builder returning `(model, groups)`), registered as `"P05"`. |
| `expert_relaxation.json` | The published relaxation, with location in the source paper, reason, decomposition effect and noted ambiguities. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P05_steelmaking_order_batching/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p05.py` | Data rules (`generate_instance`, `to_arrays`) and a Gurobi reference model. |
| `generator/generate_p05.py` | Command-line script that writes the npz files. |
| `instances/medium/`, `instances/hard/` | Three npz instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
