# T02 · Diagram entity placement with non-overlap and anchoring

An automated diagram layout places entities on a discrete 2D grid. No two entities may overlap, so each pair is ordered along the row axis or the column axis. Connected entities should stay close, and entities should stay near their anchors. The model has integer coordinates, binary ordering variables and continuous distance and deviation variables.

| | |
|---|---|
| Set | Held-out (no published LR relaxation; the fixed reference is the minimum-border hMETIS partition) |
| Source | `graphdraw-mainerd` from MIPLIB-NL: Z. Li, H. Lu, T. Wei, Y. Chen, W. Liu, Y. Lan, F. Zhang, Z. Wen, *Constructing Industrial-Scale Optimization Modeling Benchmark*, Proc. 43rd International Conference on Machine Learning, PMLR 306, pp. 68993–69036, 2026 ([OpenReview](https://openreview.net/forum?id=0Q7adIsv6p)) |
| Sense | minimization |
| Constraint families | m = 15; search space: \|Z\| = 22,818 relaxations of at most k_max = 8 families |
| AutoLR relaxation | `c6`, `c8`, `c9`: column gaps, column consistency of entity triples and the Manhattan lower bound. There was no majority (†). |

## Formulation

### Sets and parameters

| Symbol | Meaning |
|---|---|
| $\mathcal N$ | entities |
| $\mathcal P$ | unordered entity pairs $(i,j)$ with $i < j$; $\vec{\mathcal P}$: ordered pairs $(i,j)$ with $i \ne j$ |
| $\mathcal E$ | edges $e=(u,v)$ |
| $\mathcal A$ | axes $\lbrace \mathrm{row}, \mathrm{col} \rbrace$ |
| $L^a_i, U^a_i, A^a_i$ | coordinate window and anchor of entity $i$ on axis $a$ |
| $g^a_{ij}$ | minimum gap on axis $a$ when $i$ is placed before $j$ |
| $w_e, \rho_e$ | weight and Manhattan lower bound of edge $e$ |
| $r^{a,+}_e, r^{a,-}_e$ | linearization right-hand sides of edge $e$ on axis $a$ |
| $\mu^a_e, \bar d^a_e$ | minimum distance of edge $e$ when its pair is separated on $a$, and distance bound |
| $\beta, \Gamma$ | centering weight; lower bound on the total anchor deviation |
| $M^a_{ij}$ | $\max(0, g^a_{ij} + U^a_i - L^a_j)$ |

### Decision variables

- $\mathrm{row}_i \in \lbrace L^{\mathrm{row}}_i, \dots, U^{\mathrm{row}}_i \rbrace$ and $\mathrm{col}_i \in \lbrace L^{\mathrm{col}}_i, \dots, U^{\mathrm{col}}_i \rbrace$: integer coordinates of entity $i$.
- $z^a_{ij} \in \lbrace 0,1 \rbrace$: one iff $i$ is placed before $j$ on axis $a$.
- $d^a_e \ge 0$: axis distance of edge $e$. $c^a_i \ge 0$: anchor deviation of entity $i$.

The source model states the gap and minimum-distance conditions as indicator constraints on $z$. They are replaced by the equivalent big-M rows C5–C6 and by C12–C13 below, which are exact because $d^a_e \ge 0$.

### MILP

$$\min \sum_{e \in \mathcal E} w_e \left(d^{\mathrm{row}}_e + d^{\mathrm{col}}_e\right) + \beta \sum_{i \in \mathcal N} \left(c^{\mathrm{row}}_i + c^{\mathrm{col}}_i\right)$$

$$c^{\mathrm{row}}_i \ge \mathrm{row}_i - A^{\mathrm{row}}_i, \quad c^{\mathrm{row}}_i \ge A^{\mathrm{row}}_i - \mathrm{row}_i, \quad i \in \mathcal N \qquad \text{(C1)}$$

$$c^{\mathrm{col}}_i \ge \mathrm{col}_i - A^{\mathrm{col}}_i, \quad c^{\mathrm{col}}_i \ge A^{\mathrm{col}}_i - \mathrm{col}_i, \quad i \in \mathcal N \qquad \text{(C2)}$$

$$\sum_{i \in \mathcal N} \left(c^{\mathrm{row}}_i + c^{\mathrm{col}}_i\right) \ge \Gamma \qquad \text{(C3)}$$

$$z^{\mathrm{row}}_{ij} + z^{\mathrm{row}}_{ji} + z^{\mathrm{col}}_{ij} + z^{\mathrm{col}}_{ji} = 1, \quad (i,j) \in \mathcal P \qquad \text{(C4)}$$

$$\mathrm{row}_j - \mathrm{row}_i \ge g^{\mathrm{row}}_{ij} - M^{\mathrm{row}}_{ij} \left(1 - z^{\mathrm{row}}_{ij}\right), \quad (i,j) \in \vec{\mathcal P} \qquad \text{(C5)}$$

$$\mathrm{col}_j - \mathrm{col}_i \ge g^{\mathrm{col}}_{ij} - M^{\mathrm{col}}_{ij} \left(1 - z^{\mathrm{col}}_{ij}\right), \quad (i,j) \in \vec{\mathcal P} \qquad \text{(C6)}$$

$$z^{\mathrm{row}}_{uv} + z^{\mathrm{row}}_{vw} + z^{\mathrm{row}}_{wu} \le 2, \quad z^{\mathrm{row}}_{uw} + z^{\mathrm{row}}_{wv} + z^{\mathrm{row}}_{vu} \le 2, \quad u < v < w \in \mathcal N \qquad \text{(C7)}$$

$$z^{\mathrm{col}}_{uv} + z^{\mathrm{col}}_{vw} + z^{\mathrm{col}}_{wu} \le 2, \quad z^{\mathrm{col}}_{uw} + z^{\mathrm{col}}_{wv} + z^{\mathrm{col}}_{vu} \le 2, \quad u < v < w \in \mathcal N \qquad \text{(C8)}$$

$$d^{\mathrm{row}}_e + d^{\mathrm{col}}_e \ge \rho_e, \quad e \in \mathcal E \qquad \text{(C9)}$$

$$d^{\mathrm{row}}_e + (\mathrm{row}_v - \mathrm{row}_u) \ge r^{\mathrm{row},+}_e, \quad d^{\mathrm{row}}_e + (\mathrm{row}_u - \mathrm{row}_v) \ge r^{\mathrm{row},-}_e, \quad e \in \mathcal E \qquad \text{(C10)}$$

$$d^{\mathrm{col}}_e + (\mathrm{col}_v - \mathrm{col}_u) \ge r^{\mathrm{col},+}_e, \quad d^{\mathrm{col}}_e + (\mathrm{col}_u - \mathrm{col}_v) \ge r^{\mathrm{col},-}_e, \quad e \in \mathcal E \qquad \text{(C11)}$$

$$d^{\mathrm{row}}_e \ge \mu^{\mathrm{row}}_e z^{\mathrm{row}}_{uv}, \quad d^{\mathrm{row}}_e \ge \mu^{\mathrm{row}}_e z^{\mathrm{row}}_{vu}, \quad e \in \mathcal E \qquad \text{(C12)}$$

$$d^{\mathrm{col}}_e \ge \mu^{\mathrm{col}}_e z^{\mathrm{col}}_{uv}, \quad d^{\mathrm{col}}_e \ge \mu^{\mathrm{col}}_e z^{\mathrm{col}}_{vu}, \quad e \in \mathcal E \qquad \text{(C13)}$$

$$d^{\mathrm{row}}_e \le \bar d^{\mathrm{row}}_e, \quad e \in \mathcal E \qquad \text{(C14)}$$

$$d^{\mathrm{col}}_e \le \bar d^{\mathrm{col}}_e, \quad e \in \mathcal E \qquad \text{(C15)}$$

## Constraint families

Equation tags C1–C15 match the `model.jl` keys `c1`–`c15`; the text below uses the keys.

`c4` chooses one relative position for each pair, and `c5` and `c6` enforce it through big-M terms, so `c4`–`c6` together keep the entities from overlapping. In `model.jl`, `z[p,k]` stores, for pair `p = (i,j)` with `i < j`, `k = 1`: row i before j, `2`: row j before i, `3`: col i before j, `4`: col j before i.

| Key in `model.jl` | Paper name / equation | Role | AutoLR |
|---|---|---|---|
| `c1` | C1, row anchor deviation (2 rows per entity) | defines $c^{\mathrm{row}}_i$ | kept |
| `c2` | C2, column anchor deviation (2 rows per entity) | defines $c^{\mathrm{col}}_i$ | kept |
| `c3` | C3, total anchor deviation (1 row) | lower bound on the total deviation | kept |
| `c4` | C4, pair choice | one of four relative positions per pair | kept |
| `c5` | C5, row gap (big-M, 2 rows per pair) | non-overlap along rows | kept |
| `c6` | C6, column gap (big-M, 2 rows per pair) | non-overlap along columns | **relaxed** |
| `c7` | C7, row consistency of triples (2 rows per triple) | ordering consistency | kept |
| `c8` | C8, column consistency of triples (2 rows per triple) | ordering consistency | **relaxed** |
| `c9` | C9, Manhattan lower bound on an edge length | edge distance | **relaxed** |
| `c10` | C10, row edge distance | edge distance | kept |
| `c11` | C11, column edge distance | edge distance | kept |
| `c12` | C12, row minimum distance of a separated pair | edge distance | kept |
| `c13` | C13, column minimum distance of a separated pair | edge distance | kept |
| `c14` | C14, row distance upper bound | edge distance | kept |
| `c15` | C15, column distance upper bound | edge distance | kept |

## Relaxations

### AutoLR

AutoLR dualizes `c6`, `c8` and `c9`. **† No majority.** The nine medium LLM–LLM runs end with eight different relaxations, all of which relax `c5` or `c6`. AutoLR therefore takes `c6`+`c8`+`c9`, the final relaxation of two runs, because it has the highest mean medium-instance Dual AUC among these final relaxations, 0.0003 above `c3`+`c6`+`c14`. The retained subproblem is a single block (100% of the variables).

### Structure-only baseline (hMETIS)

The hMETIS candidate relaxes all rows of `c3`, `c4` and `c9` and leaves two blocks, with 50% of the variables in the largest. Its subproblem becomes unbounded after one or two bounds.

## Analysis

The paper's appendix discusses these results.

| Metric | hMETIS | AutoLR (`c6`+`c8`+`c9`) |
|---|---|---|
| Dualized rows, medium (%) | 7.0 | 38.5 |
| Blocks, medium | 2 | 1 |
| Dual AUC, medium | 0.059 | **0.852** |
| Dual AUC, hard | 0.056 | **0.827** |
| Bound gap, medium (%) (LP: 15.8) | 94.1 | **14.0** |
| Bound gap, hard (%) (LP: 19.5) | 94.3 | **16.5** |
| Bundle iterations, hard (mean) | 1 | 4 |
| First bound, hard (s) | 1.4 | **1.2** |
| Converged, hard | 0/3 | 3/3 |

Each entry averages the three instances of its level. A bound gap compares the best LR bound found within 120 s with the 120 s Gurobi incumbent, and the LP gap uses the optimal LP-relaxation bound. Bold marks the better value.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best bound | Largest block |
|---|---|---|---|---|---|---|
| AutoLR | Medium | 0.848–0.854 | 1.1 | 0.856–0.862 | 0.856–0.862 | 100% |
| | Hard | 0.794–0.852 | 1.2 | 0.802–0.860 | 0.802–0.860 | 100% |
| | Hard, own runs | 0.792–0.851 | 1.1–1.8 | 0.802–0.860 | 0.802–0.860 | 100% |
| hMETIS | Medium | 0.056–0.062 | 1.6 | 0.052–0.063 | 0.057–0.063 | 50% |
| | Hard | 0.054–0.061 | 1.4 | 0.054–0.061 | 0.054–0.061 | 50% |
| LP | Medium | | | | 0.838–0.846 | |
| | Hard | | | | 0.773–0.832 | |

Each entry is a range over instances. Bounds are normalized by the reference value, as in Dual AUC. "Own runs" are the final relaxations of the nine LLM–LLM runs started on the hard instances.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|---|---|---|---|---|---|---|
| Random–Random | 0.785 | 0.832 | +0.047 | 0 | 0 | 0/18 | — |
| Random–BO | 0.785 | 0.836 | **+0.050** | 2 | 0 | 2/18 | 13.5 (12–15) |
| LLM–BO | **0.832** | **0.838** | +0.006 | 0 | 0 | 0/18 | — |
| LLM–LLM | **0.832** | **0.838** | +0.006 | **5** | 0 | **5/18** | 23 (10–27) |

"Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR (`c6`+`c8`+`c9`) | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 248 relaxed rows and 1 block; Dual AUC 0.853 | 45 relaxed rows and 2 blocks; Dual AUC 0.057 |

### Primal heuristics (Phase 3)

On the hard instances, one 30 s call of the generated programs reaches a mean final gap to the 120 s Gurobi incumbent of 1.64% (LR-aware) and 0.93% (LR-blind), after repair gaps above 100% and of 64.81%; FJ+$`\bar x`$-RINS stays above 100% and $\bar x$-RINS/RENS finds no feasible solution. The programs place the entities greedily on grid cells at exact edge and anchor cost, complete the separation and distance variables exactly, and improve by entity-reinsertion LNS and iterated local search; the LR-aware ones pull the placement toward the coordinates of $\bar x$ and $x(\lambda)$, penalize it by the multipliers of `c6`, and take the pair options from $\bar x$ and the iterate frequencies. The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 9 entities | `T02_e9_1.npz`, `T02_e9_2.npz`, `T02_e9_3.npz` | 0.00–0.01 |
| Hard | 14–15 entities | `T02_e15_1.npz`, `T02_e15_2.npz`, `T02_e14_3.npz` | 3.77–11.43 |

The gap is the range of MIP gaps after a 120 s Gurobi run on all cores. A gap of 0.00 means that Gurobi proved optimality. File names encode `e<entities>_<instance number>`.

### Generator

MIPLIB-NL gives no data-generation rule, so `generator/t02.py::generate_instance` reads the MIPLIB-NL problem–data pair `dataset/graphdraw-mainerd/` (`instance.json` and `data/entities.csv`, `pairs.csv`, `edges.csv`, `edge_distance_params.csv`) the same way the reference `solve.py` does. It then builds sub-instances from that data:

- **Full data.** 31 entities, 465 pairs and 33 edges, giving 2,050 variables (62 integer, 1,860 binary) and 20,793 constraints, of which 17,980 are the triple rows `c7`/`c8`. The MIPLIB optimum is 38,842.
- **Indicator linearization.** Each indicator row of the reference model is linearized one-to-one as shown above, with $M$ computed from the coordinate windows, so the feasible set is unchanged.
- **Sub-instances.** `n_entities` and `seed` draw a random connected sub-diagram. Starting from a random entity, entities are added at random along edges attached to the entities already chosen, or at random when no such edge exists. Windows, anchors, pair gaps, the edges between the chosen entities and their distance parameters are kept, and only the indices are renumbered. $\Gamma$ (`center_sum_lb`) is scaled by `n_entities / 31` and rounded. The triple rows ($4\binom{n}{3}$) dominate the size.
- **Selection criteria** (Gurobi 13, default parameters, 28 threads). Hard: 120 s gap of 3–10% and at most 10,000 variables and constraints. Medium: 60 s gap of at least 1%, 120 s gap below 3%, and at most 5,000 variables and constraints.

**External data (not shipped).** The generator needs the MIPLIB-NL `dataset/graphdraw-mainerd/` directory from the MIPLIB-NL benchmark (Li et al., 2026). Download MIPLIB-NL and set `MIPLIB_NL_DIR` to the folder that contains `dataset/graphdraw-mainerd/instance.json`; the generator then reads `$MIPLIB_NL_DIR/dataset/graphdraw-mainerd`. Without the variable it falls back to `MIPLIB-NL/dataset/graphdraw-mainerd` in the repository root. `--data-dir` overrides both and takes the `dataset/graphdraw-mainerd` folder itself.

**New instances.** The shipped npz files are the paper's instances and the reference for all results. The generator draws new sub-diagrams of the same distribution: `LEVELS` in `generate_t02.py` holds the settings of each level (9 entities for medium; 14 and 15 entities for hard), and `--seeds` gives the random seeds, one file per setting and seed.

```bash
# from the repository root; needs numpy, gurobipy (t02.py imports gurobipy) and a Gurobi license
export MIPLIB_NL_DIR=/path/to/MIPLIB-NL    # the folder that contains dataset/graphdraw-mainerd/instance.json
python benchmarks/heldout/T02_diagram_placement/generator/generate_t02.py --level medium --seeds <your seeds>   # or: --level hard medium
# add --verify to check the gap criteria with Gurobi (120 s per instance)
```

The script resolves its paths from its own location, so it can be run from any directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. It writes to `generated/<level>/` in this benchmark folder, as `T02_e<entities>_s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. Existing files are kept unless `--force` is given. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, family count, AutoLR relaxation `["c6", "c8", "c9"]`, instance list. |
| `model.jl` | `load_T02_npz` and `build_T02_model`, which return `(model, groups)` with keys `:c1`–`:c15`; registered as `"T02"`. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c6", "c8", "c9"]}}`. `instance_path` (`instances/medium/T02_e9_2.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T02_diagram_placement/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t02.py` (reader and sub-diagram builder), `generate_t02.py` (CLI). |
| `instances/medium/`, `instances/hard/` | Three `.npz` instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/` | Generated Phase 3 programs: `lr/r1.jl`–`r3.jl` (LR-aware agent), `blind/r1.jl`–`r3.jl` (LR-blind agent), one per generation. |
