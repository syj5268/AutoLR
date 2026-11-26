# T01 · Transportation planning with consistency and policy rules

A transportation provider selects a consistent set of discrete choices, each of which commits to an option, a linkage or an activity segment with a net cost (an expense or a profit credit). Synchronization, balance, conflict, coverage, cardinality, share and generic rules restrict which choices can be combined. The model is a pure binary MILP.

| | |
|---|---|
| Set | Held-out (no published LR relaxation; the fixed reference is the minimum-border hMETIS partition) |
| Source | `bab1` from MIPLIB-NL: Z. Li, H. Lu, T. Wei, Y. Chen, W. Liu, Y. Lan, F. Zhang, Z. Wen, *Constructing Industrial-Scale Optimization Modeling Benchmark*, Proc. 43rd International Conference on Machine Learning, PMLR 306, pp. 68993–69036, 2026 ([OpenReview](https://openreview.net/forum?id=0Q7adIsv6p)) |
| Sense | minimization |
| Constraint families | m = 7; search space: \|Z\| = 98 relaxations of at most k_max = 4 families |
| AutoLR relaxation | `c3`: the conflict groups, which allow at most one decision per group |

## Formulation

### Sets and parameters

| Symbol | Meaning |
|---|---|
| $\mathcal D$ | choices (decisions) $d$, each with net cost $c_d$ (positive: expense, negative: profit credit) |
| $\mathcal L$ | synchronization links $(a_\ell, b_\ell)$ |
| $\mathcal B$ | balance groups; group $g$ has a positive side $\mathcal D^+_g$ and a negative side $\mathcal D^-_g$ |
| $\mathcal C$ | conflict groups |
| $\mathcal G$ | coverage groups with minima $m_g$ |
| $\mathcal K$ | cap groups with maxima $\bar n_k$ |
| $\mathcal M$ | policy dimensions with maximum shares $\sigma_k$ and attribute flags $f_{kd} \in \lbrace 0,1 \rbrace$ |
| $\mathcal Q$ | generic rows with coefficients $\alpha_{qd}$, sense $\bowtie_q \in \lbrace \ge, =, \le \rbrace$ and right-hand side $b_q$ |
| $\mathcal D_i$ | member choices of group $i$ |

### Decision variables

$x_d \in \lbrace 0,1 \rbrace$ equals one iff choice $d$ is selected.

### MILP

$$\min \sum_{d \in \mathcal D} c_d x_d$$

$$x_{a_\ell} = x_{b_\ell}, \quad \ell \in \mathcal L \qquad \text{(C1)}$$

$$\sum_{d \in \mathcal D^+_g} x_d = \sum_{d \in \mathcal D^-_g} x_d, \quad g \in \mathcal B \qquad \text{(C2)}$$

$$\sum_{d \in \mathcal D_c} x_d \le 1, \quad c \in \mathcal C \qquad \text{(C3)}$$

$$\sum_{d \in \mathcal D_g} x_d \ge m_g, \quad g \in \mathcal G \qquad \text{(C4)}$$

$$\sum_{d \in \mathcal D_k} x_d \le \bar n_k, \quad k \in \mathcal K \qquad \text{(C5)}$$

$$\sum_{d \in \mathcal D_k} (f_{kd} - \sigma_k) x_d \le 0, \quad k \in \mathcal M \qquad \text{(C6)}$$

$$\sum_{d \in \mathcal D_q} \alpha_{qd} x_d \bowtie_q b_q, \quad q \in \mathcal Q \qquad \text{(C7)}$$

$$x_d \in \lbrace 0,1 \rbrace, \quad d \in \mathcal D$$

## Constraint families

Equation tags C1–C7 match the `model.jl` keys `c1`–`c7`; the text below uses the keys.

`c1` and `c2` group the binary choices into connected components, and the remaining families couple different components. A component collects the decisions tied together by the link-pair and balance-group equalities.

| Key in `model.jl` | Paper name / equation | Role | AutoLR |
|---|---|---|---|
| `c1` | C1, link pairs | keep two copies of a decision equal (within a component) | kept |
| `c2` | C2, balance groups | positive side equals negative side (within a component) | kept |
| `c3` | C3, conflict groups | at most one decision per group (couples components) | **relaxed** |
| `c4` | C4, coverage minimums | couples components | kept |
| `c5` | C5, cardinality caps | couples components | kept |
| `c6` | C6, share limits | couples components | kept |
| `c7` | C7, generic linear rows (own sense per row) | couples components | kept |

## Relaxations

### AutoLR

AutoLR dualizes `c3`. It was selected by majority: `c3` is the final relaxation of 7 of the 9 medium LLM–LLM runs, and the other two runs end with `c2`+`c5` and `c2`+`c6`. `c3` makes up, on average, 68% of the rows on the medium instances and 62% on the hard ones. The retained subproblem stays a single block (100% of the variables).

### Structure-only baseline (hMETIS)

The hMETIS candidate does not follow the families. It relaxes the 4 rows of `c6`, 4 to 7 of the 52 rows of `c4` and 4 of the 46 rows of `c7` (12 to 15 rows in total) on both the medium and the hard instances. The subproblem splits into two or three blocks, and the largest holds 49–57% of the variables.

## Analysis

The paper's appendix discusses these results.

| Metric | hMETIS | AutoLR (`c3`) |
|---|---|---|
| Dualized rows, medium (%) | 0.3 | 68.2 |
| Blocks, medium | 2.3 | 1 |
| Dual AUC, medium | **0.802** | 0.685 |
| Dual AUC, hard | **0.841** | 0.733 |
| Bound gap, medium (%) (LP: >100) | **21.1** | 43.1 |
| Bound gap, hard (%) (LP: >100) | **15.2** | 31.7 |
| Bundle iterations, hard (mean) | 21 | 4 |
| First bound, hard (s) | **2.2** | 4.2 |
| Converged, hard | 3/3 | 3/3 |

Each entry averages the three instances of its level. A bound gap compares the best LR bound found within 120 s with the 120 s Gurobi incumbent, and the LP gap uses the optimal LP-relaxation bound. Blocks count the connected components that contain retained constraints. Bold marks the better value.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best bound | Largest block |
|---|---|---|---|---|---|---|
| AutoLR (`c3`) | Medium | 0.616–0.734 | 1.2–4.7 | 0.621–0.747 | 0.642–0.748 | 100% |
| | Hard | 0.718–0.762 | 1.7–8.9 | 0.729–0.777 | 0.729–0.777 | 100% |
| | Hard, own runs | 0.718–0.762 | 1.7–8.9 | 0.729–0.777 | 0.729–0.777 | 100% |
| hMETIS | Medium | 0.784–0.812 | 1.7–2.7 | 0.534–0.620 | 0.802–0.840 | 49–57% |
| | Hard | 0.823–0.859 | 1.8–2.4 | 0.627–0.638 | 0.853–0.882 | 53–56% |
| LP | Medium | | | | 0.293–0.408 | |
| | Hard | | | | 0.370–0.406 | |

Each entry is a range over instances. Bounds are normalized by the reference value, as in Dual AUC. "Own runs" are the final relaxations of the nine LLM–LLM runs started on the hard instances. The other AutoLR rows use the relaxation selected on the medium instances.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|---|---|---|---|---|---|---|
| Random–Random | 0.514 | 0.563 | +0.049 | 2 | 2 | 0/16 | — |
| Random–BO | 0.514 | 0.672 | **+0.158** | 13 | 2 | 11/16 | 9 (3–11) |
| LLM–BO | **0.599** | 0.661 | +0.062 | 12 | **8** | 4/10 | 1.5 (1–6) |
| LLM–LLM | **0.599** | **0.698** | +0.099 | **16** | **8** | **8/10** | 3 (1–5) |

"Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR (`c3`) | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 2,948 relaxed rows and 1 block; Dual AUC 0.734 | 12 relaxed rows and 2 blocks; Dual AUC 0.812 |

### Primal heuristics (Phase 3)

On the hard instances, one 30 s call of the generated programs reaches a mean final gap to the 120 s Gurobi incumbent of 27.34% (LR-aware) and 41.69% (LR-blind), after repair gaps above 100% for both; FJ+$`\bar x`$-RINS stays above 100% and $\bar x$-RINS/RENS finds no feasible solution. On one hard instance the Gurobi incumbent itself violates a constraint by $1.7\times10^{-6}$, above the verifier tolerance of $10^{-6}$. The programs merge the binary choices linked by `c1` into components, repair by a weighted feasibility jump over component flips, and improve by tabu search with compensating flips and ejection chains; the LR-aware ones repair $x(\lambda)$, the least-violated iterates and the rounded $\bar x$, weight the flips by the multipliers of `c3` and restart from the iterates. The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 80 components | `T01_c80_cs1200_1.npz`, `T01_c80_cs1200_2.npz`, `T01_c80_cs1200_3.npz` | 0.00–2.74 |
| Hard | 180–200 components | `T01_c200_cs1200_1.npz`, `T01_c180_cs1200_2.npz`, `T01_c180_cs1200_3.npz` | 4.17–6.35 |

The gap is the range of MIP gaps after a 120 s Gurobi run on all cores. A gap of 0.00 means that Gurobi proved optimality. File names encode `c<components>_cs<cost shift>_<instance number>`.

### Generator

MIPLIB-NL gives no data-generation rule, so `generator/t01.py::generate_instance` reads the MIPLIB-NL problem–data pair `dataset/bab1/` (`instance.json` and `data/*.csv`) the same way the reference `solve.py` does. It then builds sub-instances from that data:

- **Full data.** 61,152 binary decisions. Rows per family: c1 23,296, c2 588, c3 12,138, c4 52, c5 1,260, c6 4 (dense) and c7 46 (dense). The MIPLIB optimum is −218,764.885.
- **Components.** `n_components` and `seed` keep a random subset of the 364 components formed by the link pairs and balance groups. The 53 components used by a stored reference solution (`bab1_reference_solution.json`, which attains the MIPLIB optimum) are always kept, so every sub-instance is feasible. Cap rows with a maximum of 0 fix 50,816 decisions, and these decisions are removed.
- **Restriction.** Removed decisions are fixed to 0, and the conflict, coverage, cap, mix and generic rows keep their remaining members. Rows left without members, single-member conflict rows and cap rows that always hold are dropped. The right-hand sides of generic `>=` and `=` rows are scaled by the remaining share of the row's coefficient sum, and `<=` rows keep theirs.
- **Conflict rows.** The conflict rows of a sub-instance are replaced by a greedy clique cover of the conflict graph. The set of binary solutions is unchanged, and the cover has about a third of the rows (9,069 → 2,693 at 80 components).
- **Cost shift.** `cost_shift = 1200` is added to every decision cost. Without it, even 200-component sub-instances solve within 40 s. Shifts of 1,000–1,200 make the instances hard, and a shift of 1,500 makes them easier again.
- **Selection criteria** (Gurobi 13, default parameters, 28 threads). Hard: 120 s gap of 3–10% and at most 10,000 variables and constraints. Medium: 60 s gap of at least 1%, 120 s gap below 3%, and at most 5,000 variables and constraints.

**External data (not shipped).** The generator needs the MIPLIB-NL `dataset/bab1/` directory from the MIPLIB-NL benchmark (Li et al., 2026). Download MIPLIB-NL and set `MIPLIB_NL_DIR` to the folder that contains `dataset/bab1/instance.json`; the generator then reads `$MIPLIB_NL_DIR/dataset/bab1`. Without the variable it falls back to `MIPLIB-NL/dataset/bab1` in the repository root. `--data-dir` overrides both and takes the `dataset/bab1` folder itself.

**New instances.** The shipped npz files are the paper's instances and the reference for all results. The generator draws new sub-instances of the same distribution: `LEVELS` in `generate_t01.py` holds the settings of each level (80 components for medium; 180 and 200 components for hard, all with cost shift 1,200), and `--seeds` gives the random seeds, one file per setting and seed.

```bash
# from the repository root; needs numpy, gurobipy (t01.py imports gurobipy) and a Gurobi license
export MIPLIB_NL_DIR=/path/to/MIPLIB-NL    # the folder that contains dataset/bab1/instance.json
python benchmarks/heldout/T01_transportation_planning/generator/generate_t01.py --level medium --seeds <your seeds>   # or: --level hard medium
# add --verify to check the gap criteria with Gurobi (120 s per instance)
```

The script resolves its paths from its own location, so it can be run from any directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. It writes to `generated/<level>/` in this benchmark folder, as `T01_c<components>_cs<cost shift>_s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. Existing files are kept unless `--force` is given. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, family count, AutoLR relaxation `["c3"]`, instance list. |
| `model.jl` | `load_T01_npz` and `build_T01_model`, which return `(model, groups)` with keys `:c1`–`:c7`; registered as `"T01"`. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c3"]}}`. `instance_path` (`instances/medium/T01_c80_cs1200_1.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T01_transportation_planning/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t01.py` (reader and sub-instance builder), `generate_t01.py` (CLI), `bab1_reference_solution.json`. |
| `instances/medium/`, `instances/hard/` | Three `.npz` instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/` | Generated Phase 3 programs: `lr/r1.jl`–`r3.jl` (LR-aware agent), `blind/r1.jl`–`r3.jl` (LR-blind agent), one per generation. |
