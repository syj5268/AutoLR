# T04 · Molecular redesign as state and interaction selection

A molecular redesign task assigns each interacting unit one microstate signature and selects one interaction record for each pair of units. Each selected record must match the signatures of its two units, and the total stability score (energy) is minimized.

| | |
|---|---|
| Set | Held-out (no published LR relaxation; the fixed reference is the minimum-border hMETIS partition) |
| Source | `proteindesign122trx11p8` from MIPLIB-NL: Z. Li, H. Lu, T. Wei, Y. Chen, W. Liu, Y. Lan, F. Zhang, Z. Wen, *Constructing Industrial-Scale Optimization Modeling Benchmark*, Proc. 43rd International Conference on Machine Learning, PMLR 306, pp. 68993–69036, 2026 ([OpenReview](https://openreview.net/forum?id=0Q7adIsv6p)) |
| Sense | minimization |
| Constraint families | m = 5; search space: \|Z\| = 25 relaxations of at most k_max = 3 families |
| AutoLR relaxation | `c4`: the left-endpoint link between each pair's interaction record and its left unit |

## Formulation

### Sets and parameters

| Symbol | Meaning |
|---|---|
| $\mathcal U$ | units (called *sites* in `model.jl` and the generator) |
| $\mathcal P$ | pairs of interacting units; pair $p$ joins $\mathrm{left}(p)$ and $\mathrm{right}(p)$ |
| $\mathcal O_u$ | catalog of local records of unit $u$ (one per microstate) |
| $\mathcal R_p$ | catalog of interaction records of pair $p$ |
| $e_o, e_r$ | energy of a record (the sum of its base and adjustment terms) |
| $K_u$ | number of signatures of unit $u$; they are sorted and ranked $0, \dots, K_u - 1$ |
| $\sigma_o$ | rank of local record $o$ |
| $\sigma^{\mathrm{left}}_r, \sigma^{\mathrm{right}}_r$ | ranks of the left and right endpoint signatures of interaction record $r$ |

### Decision variables

- $x^{\mathrm{site}}_o \in \lbrace 0,1 \rbrace$: one iff local record $o$ is selected (`y` in `model.jl`).
- $x^{\mathrm{pair}}_r \in \lbrace 0,1 \rbrace$: one iff interaction record $r$ is selected (`z` in `model.jl`).
- $s_u \in \lbrace 0, \dots, K_u - 1 \rbrace$: integer signature rank selected at unit $u$.

### MILP

$$\min \sum_{u \in \mathcal U} \sum_{o \in \mathcal O_u} e_o x^{\mathrm{site}}_o + \sum_{p \in \mathcal P} \sum_{r \in \mathcal R_p} e_r x^{\mathrm{pair}}_r$$

$$\sum_{o \in \mathcal O_u} x^{\mathrm{site}}_o = 1, \quad u \in \mathcal U \qquad \text{(C1)}$$

$$\sum_{r \in \mathcal R_p} x^{\mathrm{pair}}_r = 1, \quad p \in \mathcal P \qquad \text{(C2)}$$

$$\sum_{o \in \mathcal O_u} \sigma_o x^{\mathrm{site}}_o = s_u, \quad u \in \mathcal U \qquad \text{(C3)}$$

$$\sum_{r \in \mathcal R_p} \sigma^{\mathrm{left}}_r x^{\mathrm{pair}}_r = s_{\mathrm{left}(p)}, \quad p \in \mathcal P \qquad \text{(C4)}$$

$$\sum_{r \in \mathcal R_p} \sigma^{\mathrm{right}}_r x^{\mathrm{pair}}_r = s_{\mathrm{right}(p)}, \quad p \in \mathcal P \qquad \text{(C5)}$$

$$x^{\mathrm{site}}_o, x^{\mathrm{pair}}_r \in \lbrace 0,1 \rbrace, \quad s_u \in \lbrace 0, \dots, K_u - 1 \rbrace$$

## Constraint families

Equation tags C1–C5 match the `model.jl` keys `c1`–`c5`; the text below uses the keys.

The signature ranks $s$ are the only variables that units and pairs share, and `c4` and `c5` are the only rows that link them: `c4` ties each pair to its left unit and `c5` to its right unit. Every instance has 11 units and 55 pairs, one for every two units.

| Key in `model.jl` | Paper name / equation | Role | AutoLR |
|---|---|---|---|
| `c1` | C1, one local record per unit (11 rows) | unit choice | kept |
| `c2` | C2, one interaction record per pair (55 rows) | pair choice | kept |
| `c3` | C3, link of the chosen local record to the rank $s_u$ (11 rows) | unit rank | kept |
| `c4` | C4, left endpoint match (55 rows) | links pair $p$ to $\mathrm{left}(p)$ | **relaxed** |
| `c5` | C5, right endpoint match (55 rows) | links pair $p$ to $\mathrm{right}(p)$ | kept |

## Relaxations

### AutoLR

AutoLR dualizes `c4`, the final relaxation of all nine medium LLM–LLM runs. Each unit forms one block with the pairs whose right endpoint it is, which gives 11 blocks with 17–18% of the variables in the largest.

### Structure-only baseline (hMETIS)

The hMETIS candidate relaxes `c2`, `c4` and `c5` (165 rows on a medium instance) and leaves 11 blocks, with less than 1% of the variables in the largest. The bundle method converges only to the LP bound, in 11 to 15 iterations and 10 to 22 s, after a first bound at 1.6 to 1.7 s.

## Analysis

The paper's appendix discusses these results.

| Metric | hMETIS | AutoLR (`c4`) |
|---|---|---|
| Dualized rows, medium (%) | 88.2 | 29.4 |
| Blocks, medium | 11 | 11 |
| Dual AUC, medium | 0.542 | **0.671** |
| Dual AUC, hard | 0.594 | **0.735** |
| Bound gap, medium (%) (LP: 43.3) | 43.3 | **32.1** |
| Bound gap, hard (%) (LP: 36.3) | 36.3 | **25.5** |
| Bundle iterations, hard (mean) | 12 | 21 |
| First bound, hard (s) | 1.7 | **1.5** |
| Converged, hard | 3/3 | 3/3 |

Each entry averages the three instances of its level. A bound gap compares the best LR bound found within 120 s with the 120 s Gurobi incumbent, and the LP gap uses the optimal LP-relaxation bound. Blocks count the connected components that contain retained constraints. Bold marks the better value.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best bound | Largest block |
|---|---|---|---|---|---|---|
| AutoLR (`c4`) | Medium | 0.653–0.690 | 1.5 | 0.616–0.651 | 0.661–0.699 | 17–18% |
| | Hard | 0.715–0.747 | 1.5–1.6 | 0.684–0.708 | 0.724–0.757 | 18% |
| | Hard, own runs | 0.723–0.747 | 1.5–1.6 | 0.691–0.708 | 0.733–0.757 | 18% |
| hMETIS | Medium | 0.529–0.558 | 1.6–1.7 | 0.160–0.170 | 0.554–0.584 | <1% |
| | Hard | 0.582–0.601 | 1.7 | 0.183–0.193 | 0.626–0.643 | <1% |
| LP | Medium | | | | 0.554–0.584 | |
| | Hard | | | | 0.626–0.643 | |

Each entry is a range over instances. Bounds are normalized by the reference value, as in Dual AUC. "Own runs" are the final relaxations of the nine LLM–LLM runs started on the hard instances.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|---|---|---|---|---|---|---|
| Random–Random | 0.671 | 0.698 | +0.027 | 8 | 2 | 6/16 | 3 (1–6) |
| Random–BO | 0.671 | 0.700 | **+0.030** | 12 | 2 | 10/16 | 5.5 (1–7) |
| LLM–BO | **0.699** | 0.701 | +0.001 | 12 | **10** | 2/8 | 5 (5–5) |
| LLM–LLM | **0.699** | **0.704** | +0.005 | **18** | **10** | **8/8** | 1 (1–1) |

"Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR (`c4`) | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 55 relaxed rows and 11 blocks; Dual AUC 0.669 | 165 relaxed rows and 11 blocks; Dual AUC 0.539 |

### Primal heuristics (Phase 3)

On the hard instances, one 30 s call of the generated programs reaches a mean final gap to the 120 s Gurobi incumbent of −0.75% with both the LR-aware and the LR-blind programs, that is, better than the incumbent, after repair gaps of 10.91% and 4.62%; FJ+$`\bar x`$-RINS reaches 37.90% on the two of three instances where it finds a feasible solution, and $\bar x$-RINS/RENS finds none. The programs assign each unit a signature, repair missing pair records by min-conflict moves, and improve by single-unit descent, two-unit moves and tabu search; the LR-aware ones start from labelings taken from $x(\lambda)$, the argmax of $\bar x$ and all iterates, and break ties by the multipliers of `c4`. The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 11 states | `T04_si11_st11_n60_p60_rf0p7_1.npz`, `..._2.npz`, `..._3.npz` | 0.00 |
| Hard | 13 states | `T04_si11_st13_n60_p60_1.npz`, `..._2.npz`, `..._3.npz` | 5.56–6.98 |

The gap is the range of MIP gaps after a 120 s Gurobi run on all cores. A gap of 0.00 means that Gurobi proved optimality. File names encode `si<sites>_st<states per site>_n<energy noise>_p<penalty>[_rf<record fraction>]_<instance number>`. All instances keep the 11 sites (units) and 55 pairs, and the levels differ in the number of states (signatures) kept per site.

### Generator

MIPLIB-NL gives no data-generation rule, so `generator/t04.py::generate_instance` reads the MIPLIB-NL problem–data pair `dataset/proteindesign122trx11p8/` (`instance.json` and `data/energy_terms.csv`, `sites.csv`, `pairs.csv`, `site_options.csv`, `pair_options.csv`) the same way the reference `solve.py` does. It then builds sub-instances from that data:

- **Full data.** 11 sites, each with 48 states (signatures), and 55 site pairs, each with 48 × 48 = 2,304 interaction records. This gives 127,259 variables (127,248 binary, 11 integer) and 187 constraints (c1 11, c2 55, c3 11, c4 55, c5 55). The MIPLIB optimum is 1747. Record energies are integers (base term plus adjustment term).
- **Sub-instances.** `n_sites`, `n_states` and `seed` keep a random subset of the sites and of each kept site's signatures. The records and energies between kept signatures are unchanged, and ranks are recomputed within the kept set. The presets use all 11 sites, with 13 states (hard) and 11 states (medium).
- **Energy perturbation.** `energy_noise = 60` adds an integer drawn from $U(0, 60)$ to every non-penalty record energy. `penalty = 60` replaces the energies of the roughly 24,897 "forbidden" records (energy ≥ 1000).
- **Dropped records.** `record_frac` keeps each interaction record with this probability: 1.0 for hard, 0.7 for medium. A dropped record makes its signature combination infeasible for its pair.
- **Why the perturbations.** With the original energies, sub-instances with at most 10,000 variables solve within 2 s, because the allowed energies (21–24) are almost flat. Difficulty is driven by the number of sites. With all records kept, the instances tried with at most 5,000 variables (11 sites × 9 states, 10 × 10) all solved within 55 s and missed the medium criterion. The medium level therefore drops 30% of the records.
- **Selection criteria** (Gurobi 13, default parameters, 28 threads). Hard: 120 s gap of 3–10% and at most 10,000 variables and constraints. Medium: 60 s gap of at least 1%, 120 s gap below 3%, and at most 5,000 variables and constraints.

**External data (not shipped).** The generator needs the MIPLIB-NL `dataset/proteindesign122trx11p8/` directory from the MIPLIB-NL benchmark (Li et al., 2026). Download MIPLIB-NL and set `MIPLIB_NL_DIR` to the folder that contains `dataset/proteindesign122trx11p8/instance.json`; the generator then reads `$MIPLIB_NL_DIR/dataset/proteindesign122trx11p8`. Without the variable it falls back to `MIPLIB-NL/dataset/proteindesign122trx11p8` in the repository root. `--data-dir` overrides both and takes the `dataset/proteindesign122trx11p8` folder itself.

**New instances.** The shipped npz files are the paper's instances and the reference for all results. The generator draws new sub-instances of the same distribution: `LEVELS` in `generate_t04.py` holds the settings of each level (the presets above), and `--seeds` gives the random seeds, one file per level and seed.

```bash
# from the repository root; needs numpy, gurobipy (t04.py imports gurobipy) and a Gurobi license
export MIPLIB_NL_DIR=/path/to/MIPLIB-NL    # the folder that contains dataset/proteindesign122trx11p8/instance.json
python benchmarks/heldout/T04_protein_design/generator/generate_t04.py --level medium --seeds <your seeds>   # or: --level hard medium
# add --verify to check the gap criteria with Gurobi (120 s per instance)
```

The script resolves its paths from its own location, so it can be run from any directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. It writes to `generated/<level>/` in this benchmark folder, with names ending in `_s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. Existing files are kept unless `--force` is given. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, family count, AutoLR relaxation `["c4"]`, instance list. |
| `model.jl` | `load_T04_npz` and `build_T04_model`, which return `(model, groups)` with keys `:c1`–`:c5`; registered as `"T04"`. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c4"]}}`. `instance_path` (`instances/medium/T04_si11_st11_n60_p60_rf0p7_1.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T04_protein_design/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t04.py` (reader and sub-instance builder), `generate_t04.py` (CLI). |
| `instances/medium/`, `instances/hard/` | Three `.npz` instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/` | Generated Phase 3 programs: `lr/r1.jl`–`r3.jl` (LR-aware agent), `blind/r1.jl`–`r3.jl` (LR-blind agent), one per generation. |
