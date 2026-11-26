# T03 · Robust linear regression with outlier exclusion

A robust linear-regression fit may exclude samples as outliers, subject to a resource budget and a quality budget on the exclusion decisions. The products of the global regression parameters with the binary exclusion decisions are linearized by big-M rows. **Under the LR protocol no relaxation is selected for this benchmark: every candidate scores zero Dual AUC on the medium instances.**

| | |
|---|---|
| Set | Held-out (no published LR relaxation; the fixed reference is the minimum-border hMETIS partition) |
| Source | `neos-3754480-nidda` from MIPLIB-NL: Z. Li, H. Lu, T. Wei, Y. Chen, W. Liu, Y. Lan, F. Zhang, Z. Wen, *Constructing Industrial-Scale Optimization Modeling Benchmark*, Proc. 43rd International Conference on Machine Learning, PMLR 306, pp. 68993–69036, 2026 ([OpenReview](https://openreview.net/forum?id=0Q7adIsv6p)) |
| Sense | minimization |
| Constraint families | m = 7; search space: \|Z\| = 98 relaxations of at most k_max = 4 families |
| AutoLR relaxation | none (`relaxations.autolr` is `null`), because every candidate scores 0 on the medium instances |

## Formulation

### Sets and parameters

| Symbol | Meaning |
|---|---|
| $\mathcal S = \lbrace 1, \dots, N \rbrace$ | samples |
| $c_1, c_2, c_0$ | costs of the global parameter components $P_1, P_2$ and of the baseline $P_0$ |
| $A_i, B_i, C_i, D_i$ | coefficients and right-hand side of the fitting rows of sample $i$ |
| $f^1_i, f^2_i, f^0_i$ | objective charges on the auxiliary variables of sample $i$ and for excluding it |
| $w^{\mathrm{res}}_i, w^{\mathrm{qual}}_i$ | resource and quality weights of sample $i$ |
| $R^{\mathrm{res}}, R^{\mathrm{qual}}$ | resource and quality limits |
| $M$ | big-M constant ($M = 300$ in the shipped instances) |

### Decision variables

- $P_1, P_2, P_0 \ge 0$: global parameter (split into a positive and a negative component) and baseline. They have no upper bound.
- $e^1_i, e^2_i \ge 0$: errors of the lower and upper fitting rows of sample $i$.
- $`\mathrm{Aux}_{1,i}, \mathrm{Aux}_{2,i} \ge 0`$: auxiliary variables that stand for $`P_1 \mathrm{Bin}_i`$ and $`P_2 \mathrm{Bin}_i`$.
- $\mathrm{Bin}_i \in \lbrace 0,1 \rbrace$: one iff sample $i$ is excluded as an outlier.

### MILP

$$\min \quad c_1 P_1 + c_2 P_2 + c_0 P_0 + \sum_{i \in \mathcal S} \left(e^1_i + e^2_i + f^1_i \mathrm{Aux}_{1,i} + f^2_i \mathrm{Aux}_{2,i} + f^0_i \mathrm{Bin}_i\right)$$

$$\sum_{i \in \mathcal S} w^{\mathrm{res}}_i \mathrm{Bin}_i \le R^{\mathrm{res}} \qquad \text{(C1)}$$

$$\sum_{i \in \mathcal S} w^{\mathrm{qual}}_i \mathrm{Bin}_i \le R^{\mathrm{qual}} \qquad \text{(C2)}$$

$$P_0 - A_i P_1 + A_i P_2 + e^1_i + B_i \left(\mathrm{Aux}_{1,i} - \mathrm{Aux}_{2,i}\right) + C_i \mathrm{Bin}_i \ge D_i, \quad i \in \mathcal S \qquad \text{(C3)}$$

$$P_0 + A_i P_1 - A_i P_2 + e^2_i - B_i \left(\mathrm{Aux}_{1,i} - \mathrm{Aux}_{2,i}\right) - C_i \mathrm{Bin}_i \ge -D_i, \quad i \in \mathcal S \qquad \text{(C4)}$$

$$P_t - \mathrm{Aux}_{t,i} + M \mathrm{Bin}_i \le M, \quad i \in \mathcal S,\ t \in \lbrace 1,2 \rbrace \qquad \text{(C5)}$$

$$\mathrm{Aux}_{t,i} \le P_t, \quad i \in \mathcal S,\ t \in \lbrace 1,2 \rbrace \qquad \text{(C6)}$$

$$\mathrm{Aux}_{t,i} \le M \mathrm{Bin}_i, \quad i \in \mathcal S,\ t \in \lbrace 1,2 \rbrace \qquad \text{(C7)}$$

$$\mathrm{Bin}_i \in \lbrace 0,1 \rbrace, \quad P_1, P_2, P_0, e^1_i, e^2_i, \mathrm{Aux}_{1,i}, \mathrm{Aux}_{2,i} \ge 0$$

## Constraint families

Equation tags C1–C7 match the `model.jl` keys `c1`–`c7`; the text below uses the keys.

`c5`–`c7` set $`\mathrm{Aux}_{t,i} = P_t \mathrm{Bin}_i`$. With $`\mathrm{Bin}_i = 0`$, `c7` forces $`\mathrm{Aux}_{t,i} = 0`$, and with $`\mathrm{Bin}_i = 1`$, `c5` and `c6` force $`\mathrm{Aux}_{t,i} = P_t`$. `c5` and `c7` are the only upper bounds on $`P_1`$ and $`P_2`$.

| Key in `model.jl` | Paper name / equation | Role | AutoLR |
|---|---|---|---|
| `c1` | C1, resource limit (1 row) | budget on the exclusion decisions | — |
| `c2` | C2, quality limit (1 row) | budget on the exclusion decisions | — |
| `c3` | C3, lower fitting row (1 per sample) | fit error | — |
| `c4` | C4, upper fitting row (1 per sample) | fit error | — |
| `c5` | C5, big-M row $P_t - \mathrm{Aux}_{t,i} + M\mathrm{Bin}_i \le M$ (2 per sample) | linearization; with C7, the only upper bound on $P_1, P_2$ | — |
| `c6` | C6, $\mathrm{Aux}_{t,i} \le P_t$ (2 per sample) | linearization | — |
| `c7` | C7, $\mathrm{Aux}_{t,i} \le M\mathrm{Bin}_i$ (2 per sample) | linearization; with C5, the only upper bound on $P_1, P_2$ | — |

## Relaxations

### AutoLR

**No relaxation is selected.** Phase 2 of AutoLR selects nothing when no run reaches a positive Dual AUC on the medium instances, and on T03 every candidate scores 0 there.

### Structure-only baseline (hMETIS)

On the medium instances, the hMETIS candidate relaxes `c1`, `c2`, 76 of the 98 rows of `c3` and `c4`, and 24 rows each of `c5` and `c6`, and it keeps every row of `c7`. On the hard instances it relaxes the same families in different proportions: on average 70% of `c3`, 76% of `c4` and 9% each of `c5` and `c6`. On the medium instances this gives 126 relaxed rows and 13 blocks, with 55% of the variables in the largest block (66% on the hard instances). Its subproblem becomes unbounded at the first step of the bundle method on all six instances, and hMETIS scores 0 everywhere.

## Analysis

The paper's appendix discusses these results.

| Metric | hMETIS | AutoLR |
|---|---|---|
| Dualized rows, medium (%) | 32.0 | — |
| Blocks, medium | 13 | — |
| Dual AUC, medium | 0.000 | 0.000 |
| Dual AUC, hard | 0.000 | 0.000 |
| Bound gap, medium (%) (LP: >100) | >100 | — |
| Bound gap, hard (%) (LP: >100) | >100 | — |
| Bundle iterations, hard (mean) | 1 | — |
| First bound, hard (s) | 1.6 | — |
| Converged, hard | 0/3 | — |

Each entry averages the three instances of its level. A dash means that no relaxation was selected; the AutoLR Dual AUC then counts as 0.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best bound | Largest block |
|---|---|---|---|---|---|---|
| AutoLR | Medium | 0.000 | — | — | — | — |
| | Hard, own runs | 0.518–0.559 | 1.0–1.4 | −3.24 to −2.87 | 0.588–0.673 | 80–100% |
| hMETIS | Medium | 0.000 | — | — | — | 55% |
| | Hard | 0.000 | — | — | — | 66% |
| LP | Medium | | | | −1.81 to −1.73 | |
| | Hard | | | | −1.08 to −0.81 | |

Each entry is a range over instances. Bounds are normalized by the reference value, as in Dual AUC. "Own runs" are the final relaxations of the four LLM–LLM runs started on the hard instances that score above 0. The other five runs score 0. The hMETIS subproblem becomes unbounded at the first iteration.

**Policy comparison** (hard instances).

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|---|---|---|---|---|---|---|
| Random–Random | 0.000 | 0.000 | +0.000 | 0 | 0 | 0/9 | — |
| Random–BO | 0.000 | **0.536** | **+0.536** | **9** | 0 | **9/9** | 4 (1–11) |
| LLM–BO | 0.000 | **0.536** | **+0.536** | 6 | 0 | 6/9 | 8 (5–8) |
| LLM–LLM | 0.000 | 0.238 | +0.238 | 4 | 0 | 4/9 | 10 (5–11) |

"Reached" and "In pool" count the 9 hard runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence of the hMETIS relaxation on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems. There is no AutoLR panel, because no relaxation was selected.

| AutoLR | hMETIS |
|:-:|:-:|
| No relaxation selected: every candidate scores zero on the medium instances. | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
|  | 126 relaxed rows and 13 blocks; Dual AUC 0.000 |

### Primal heuristics (Phase 3)

T03 is not part of the primal-heuristic study (Section 5): it has no selected relaxation $z^\ast$.

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 49 samples | `T03_n49_m300_1.npz`, `T03_n49_m300_2.npz`, `T03_n49_m300_3.npz` | 0.00 |
| Hard | 75–80 samples | `T03_n80_m300_1.npz`, `T03_n75_m300_2.npz`, `T03_n75_m300_3.npz` | 4.41–7.71 |

The gap is the range of MIP gaps after a 120 s Gurobi run on all cores. A gap of 0.00 means that Gurobi proved optimality. File names encode `n<samples>_m<big-M>_<instance number>`.

### Generator

MIPLIB-NL gives no data-generation rule, so `generator/t03.py::generate_instance` reads the MIPLIB-NL problem–data pair `dataset/neos-3754480-nidda/` (`instance.json` and `data/fitting_constraints_coeffs.csv`, `objective_function_coeffs.csv`, `global_constraints_weights.csv`) the same way the reference `solve.py` does. It then builds sub-instances from that data:

- **Full data.** 50 samples with $M = 10{,}000$, giving 253 variables and 402 constraints (c1 1, c2 1, c3 50, c4 50, c5 100, c6 100, c7 100). The MIPLIB optimum is 12,941.73838.
- **Sample subsets.** `n_samples` and `seed` keep a random subset of the samples, in CSV order. The aggregate parameters shrink with the data: $c_1, c_2$ by the kept share of $\sum_i A_i$, $R^{\mathrm{qual}}$ by the kept share of $\sum_i w^{\mathrm{qual}}_i$, and $c_0$ by `n_samples / 50`. $R^{\mathrm{res}} = 0$ and $M$ are unchanged.
- **Bootstrap.** With `n_samples > 50`, data rows are drawn with replacement, and every coefficient of a drawn row except its resource weight is multiplied by one common factor drawn from $U(0.8, 1.2)$.
- **Big-M.** `big_m` replaces $M$. Smaller values make the instance easier.
- **Hard set.** With at most the 50 original samples, no hard instance could be built: the big-M lower bound stays strongly negative and then jumps at the end of the search, so the 120 s gap is either 0 or above 20%. The hard set therefore uses bootstrap samples (75–80) with $M = 300$, and the size limit for hard instances is 30,000.
- **Selection criteria** (Gurobi 13, default parameters, 28 threads). Hard: 120 s gap of 3–10%. Medium: 60 s gap of at least 1%, 120 s gap below 3%, and at most 5,000 variables and constraints.

**External data (not shipped).** The generator needs the MIPLIB-NL `dataset/neos-3754480-nidda/` directory from the MIPLIB-NL benchmark (Li et al., 2026). Download MIPLIB-NL and set `MIPLIB_NL_DIR` to the folder that contains `dataset/neos-3754480-nidda/instance.json`; the generator then reads `$MIPLIB_NL_DIR/dataset/neos-3754480-nidda`. Without the variable it falls back to `MIPLIB-NL/dataset/neos-3754480-nidda` in the repository root. `--data-dir` overrides both and takes the `dataset/neos-3754480-nidda` folder itself.

**New instances.** The shipped npz files are the paper's instances and the reference for all results. The generator draws new instances of the same distribution: `LEVELS` in `generate_t03.py` holds the settings of each level (subsets of 49 samples with $M = 300$ for medium; bootstrap samples of 75 and of 80 with $M = 300$ for hard), and `--seeds` gives the random seeds, one file per setting and seed.

```bash
# from the repository root; needs numpy, gurobipy (t03.py imports gurobipy) and a Gurobi license
export MIPLIB_NL_DIR=/path/to/MIPLIB-NL    # the folder that contains dataset/neos-3754480-nidda/instance.json
python benchmarks/heldout/T03_robust_regression/generator/generate_t03.py --level medium --seeds <your seeds>   # or: --level hard medium
# add --verify to check the gap criteria with Gurobi (120 s per instance)
```

The script resolves its paths from its own location, so it can be run from any directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. It writes to `generated/<level>/` in this benchmark folder, as `T03_n<samples>_m<big-M>_s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. Existing files are kept unless `--force` is given. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, family count, AutoLR relaxation `null`, instance list. |
| `model.jl` | `load_T03_npz` and `build_T03_model`, which return `(model, groups)` with keys `:c1`–`:c7`; registered as `"T03"`. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "families", "families": {"names": []}}`: the list is empty because no relaxation was selected for this benchmark, and the engine refuses an empty list, so put `model.jl` family keys into `relaxation.families.names` before running. `instance_path` (`instances/medium/T03_n49_m300_1.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T03_robust_regression/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t03.py` (reader and sub-instance builder), `generate_t03.py` (CLI). |
| `instances/medium/`, `instances/hard/` | Three `.npz` instances each. |
| `figures/` | The figures above, from the paper: an hMETIS incidence plot and best-so-far search trajectories. |
