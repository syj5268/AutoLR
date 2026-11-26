# T05 · Residential tower design with sector and ownership quotas

A real estate developer designs a residential tower. For each floor it chooses an apartment configuration and a single owner, and it assigns each apartment on the floor to a sector (social, middle or free). The goal is to maximize profit under sector-share, area and ownership restrictions. The model is a pure binary MILP.

| | |
|---|---|
| Set | Held-out (no published LR relaxation; the fixed reference is the minimum-border hMETIS partition) |
| Source | `dutch_housing_problem` ("inefficient model") from the LLMs-For-Optimization-Reformulations repository: N. Ferchtandiker, *Generating Efficient Optimization Formulations Using Large Language Models*, Master's thesis, University of Amsterdam, 2025 |
| Sense | maximization |
| Constraint families | m = 7; search space: \|Z\| = 98 relaxations of at most k_max = 4 families |
| AutoLR relaxation | `c3`, `c6`: the minimum sector share and the exclusion of corporations from free-sector apartments |

## Formulation

### Sets and parameters

| Symbol | Meaning |
|---|---|
| $I$ | sectors $\lbrace \text{social}, \text{middle}, \text{free} \rbrace$ |
| $J$ | apartment areas |
| $H$ | owners $\lbrace \text{corporation}, \text{investor}, \text{private} \rbrace$ |
| $V$ | floor configurations; $A_v$ is the set of apartments of configuration $v$ |
| $K$ | floors |
| $p_{ijh}$ | profit for sector $i$, area $j$ and owner $h$ |
| $m_{ih}$ | minimum area for sector $i$ and owner $h$ |
| $b_i$ | minimum share of apartments in sector $i$ |
| $s_i$ | minimum average area for sector $i$ |
| $o_h$ | minimum ownership share for owner $h$ |
| $j_{v,a}$ | area of apartment $a \in A_v$ |
| $n_v$ | number of apartments in configuration $v$, i.e. the size of $A_v$ |

### Decision variables

- $x_{kvh} \in \lbrace 0,1 \rbrace$: one iff floor $k$ uses configuration $v$ and owner $h$.
- $y_{kvhia} \in \lbrace 0,1 \rbrace$: one iff apartment $a \in A_v$ on floor $k$ (configuration $v$, owner $h$) is assigned to sector $i$. `model.jl` stores it as `y[k,h,i,t]`, where the apartment slot `t` determines $(v, a)$.

### MILP

$$\max \sum_{k \in K} \sum_{v \in V} \sum_{h \in H} \sum_{i \in I} \sum_{a \in A_v} p_{i j_{v,a} h} y_{kvhia}$$

$$\sum_{v \in V} \sum_{h \in H} x_{kvh} = 1, \quad k \in K \qquad \text{(C1)}$$

$$\sum_{i \in I} y_{kvhia} \le x_{kvh}, \quad k \in K,\ v \in V,\ h \in H,\ a \in A_v \qquad \text{(C2)}$$

$$\sum_{k,v,h} \sum_{a \in A_v} y_{kvhia} \ge b_i \sum_{k,v,h} \sum_{i' \in I} \sum_{a \in A_v} y_{kvhi'a}, \quad i \in I \qquad \text{(C3)}$$

$$\sum_{k,v,h} \sum_{a \in A_v} j_{v,a} y_{kvhia} \ge s_i \sum_{k,v,h} \sum_{a \in A_v} y_{kvhia}, \quad i \in I \qquad \text{(C4)}$$

$$y_{kvhia} = 0, \quad k, v, h, i, a \in A_v \text{ with } j_{v,a} < m_{ih} \qquad \text{(C5)}$$

$$y_{kvh_{\text{corp}}i_{\text{free}}a} = 0, \quad k, v, a \in A_v \qquad \text{(C6)}$$

$$\sum_{k \in K} \sum_{v \in V} n_v x_{kvh} \ge o_h \sum_{k \in K} \sum_{v \in V} \sum_{h' \in H} n_v x_{kvh'}, \quad h \in H \qquad \text{(C7)}$$

$$x_{kvh}, y_{kvhia} \in \lbrace 0,1 \rbrace$$

Labels C1–C7 follow the order of the constraints in the paper and match the `model.jl` keys `c1`–`c7`, which the text below uses. The paper refers to these families by equation number.

## Constraint families

`c3`, `c4` and `c7` sum over all floors, so they link different floors. `c5` and `c6` only fix variables to zero.

| Key in `model.jl` | Paper name / equation | Role | AutoLR |
|---|---|---|---|
| `c1` | C1, one configuration and owner per floor | per floor | kept |
| `c2` | C2, link of the apartments to the chosen configuration | per floor | kept |
| `c3` | C3, minimum sector share (1 row per sector) | links floors | **relaxed** |
| `c4` | C4, minimum average area per sector (1 row per sector) | links floors | kept |
| `c5` | C5, minimum area per sector and owner | fixes variables | kept |
| `c6` | C6, no free-sector apartments for corporations | fixes variables | **relaxed** |
| `c7` | C7, minimum ownership share (1 row per owner) | links floors | kept |

## Relaxations

### AutoLR

AutoLR dualizes `c3` and `c6`. It was selected by majority: `c3`+`c6` is the final relaxation of six of the nine medium LLM–LLM runs, and the other three end with `c3` alone. The retained subproblem is one block for the whole building (100% of the variables).

### Structure-only baseline (hMETIS)

The hMETIS candidate relaxes `c3`, `c4` and `c7`, together with the `c1` row of one floor. Each of the other four floors of a medium instance then forms one block, and the floor whose `c1` row is relaxed splits into 45 blocks, which gives 49 blocks in total. The largest block holds 20% of the variables on the medium instances and 14% on the hard ones. The bundle method converges in 15 iterations within 4.4 s, but only to the LP bound.

## Analysis

The paper's appendix discusses these results.

| Metric | hMETIS | AutoLR (`c3`+`c6`) |
|---|---|---|
| Dualized rows, medium (%) | 0.3 | 16.3 |
| Blocks, medium | 49 | 1 |
| Dual AUC, medium | 0.879 | **0.928** |
| Dual AUC, hard | **0.908** | 0.740 |
| Bound gap, medium (%) (LP: 10.4) | 10.4 | **5.3** |
| Bound gap, hard (%) (LP: 6.6) | **6.6** | 50.8 |
| Bundle iterations, hard (mean) | 18 | 10 |
| First bound, hard (s) | 1.7 | **1.2** |
| Converged, hard | 3/3 | 1/3 |

Each entry averages the three instances of its level. A bound gap compares the best LR bound found within 120 s with the 120 s Gurobi incumbent, and the LP gap uses the optimal LP-relaxation bound. Blocks count the connected components that contain retained constraints. Bold marks the better value.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best bound | Largest block |
|---|---|---|---|---|---|---|
| AutoLR (`c3`+`c6`) | Medium | 0.924–0.931 | 1.2 | 0.33–0.35 | 0.948–0.953 | 100% |
| | Hard | 0.409–0.909 | 1.2 | 0.31–0.33 | 0.414–0.962 | 100% |
| | Hard, own runs | 0.938–0.944 | 1.1–1.2 | 0.31–0.81 | 0.954–0.960 | 100% |
| hMETIS | Medium | 0.871–0.884 | 1.7 | 0.07–0.08 | 0.898–0.910 | 20% |
| | Hard | 0.904–0.913 | 1.7 | 0.09–0.10 | 0.934–0.943 | 14% |
| LP | Medium | | | | 0.898–0.910 | |
| | Hard | | | | 0.934–0.943 | |

Each entry is a range over instances. Bounds are normalized as in Dual AUC; for this maximization problem that is the reference value divided by the bound. "Own runs" are the final relaxations of the nine LLM–LLM runs started on the hard instances. The other AutoLR rows use the relaxation selected on the medium instances.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|---|---|---|---|---|---|---|
| Random–Random | 0.871 | 0.919 | +0.048 | 5 | 2 | 3/16 | 3 (3–4) |
| Random–BO | 0.871 | 0.926 | **+0.055** | 8 | 2 | 6/16 | 6 (2–10) |
| LLM–BO | **0.930** | 0.934 | +0.005 | 12 | **3** | 9/15 | 3 (2–9) |
| LLM–LLM | **0.930** | **0.936** | +0.006 | **18** | **3** | **15/15** | 7 (1–11) |

"Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR (`c3`+`c6`) | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 603 relaxed rows and 1 block; Dual AUC 0.924 | 10 relaxed rows and 49 blocks; Dual AUC 0.883 |

### Primal heuristics (Phase 3)

On the hard instances, one 30 s call of the generated programs reaches a mean final gap to the 120 s Gurobi incumbent of 0.27% (LR-aware) and 0.12% (LR-blind), after repair gaps of 67.10% and 66.74%; FJ+$`\bar x`$-RINS ends at 35.96% after a repair gap of 64.20%, and $\bar x$-RINS/RENS at 40.50%. The programs choose a (configuration, owner) pair per floor and a sector per slot, repair `c3`–`c7` greedily, aggregate interchangeable floors and slots exactly, and improve by iterated local search over floors; the LR-aware ones take floor and sector votes from $\bar x$, $x(\lambda)$ and the iterates and price the fills by the multipliers of `c3`. The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 5 floors, cost 290 | `T05_f5_c290_inv0p85_free0p15_1.npz`, `..._2.npz`, `..._3.npz` | 0.00–0.95 |
| Hard | 7 floors, cost 300 | `T05_f7_c300_inv0p85_free0p15_1.npz`, `..._2.npz`, `..._3.npz` | 2.54–4.68 |

The gap is the range of MIP gaps after a 120 s Gurobi run on all cores. A gap of 0.00 means that Gurobi proved optimality. File names encode `f<floors>_c<construction cost per m²>_inv<investor profit factor>_free<minimum free-sector share>_<instance number>`.

### Generator

The generator is self-contained and needs no external data. `generator/t05.py::generate_instance` ports the source repository's `data_generator.py` (from `src/datasets/dutch_housing_problem/`) with the same sequence of random calls, and seed 42 reproduces that repository's `large_data.json` exactly. It then adds options to build harder instances:

- **Source data.** 15 floor configurations (two of the parts a–e), with 4–12 apartments each and 120 apartment slots in total. The number of floors is drawn from 23, 40 or 56 (56 for seed 42). Profit $p_{ijh}$ = base(sector) × (1 + 0.5 · area ratio) × owner factor + $U(-1000, 1000)$.
- **`n_floors`.** Overrides the number of floors (5 for medium, 7 for hard). The random draw is still made, so all other data are the same as without the override.
- **`cost_per_area`.** Subtracts a construction cost per m² from every profit, $p_{ijh} \leftarrow p_{ijh} - c \cdot j$, so $p$ becomes a net profit (290 for medium, 300 for hard).
- **`owner_factor`.** Sets the investor profit factor to 0.85, below the private factor of 0.9, so that the investor ownership share binds.
- **`min_sector_pct`.** Sets the minimum free-sector share to 0.15.
- **Why the options.** With the original data, neither difficulty criterion can be met. Four floors is the largest size within a 5,000 size limit, and all 4-floor instances solve within 2 s. Even 6–8 floors leave a 120 s gap of only 0.3–0.9%.
- **Selection criteria** (Gurobi 13, default parameters, 28 threads). Hard: 120 s gap of 3–10% and at most 10,000 variables and constraints. Medium: 60 s gap of at least 1% and 120 s gap below 3%, with a size limit of 20,000, since 5 floors already give 5,625 variables and 3,704 constraints. Hard instances (7 floors) have 7,875 variables and 5,182 constraints.

**New instances.** The shipped npz files are the paper's instances and the reference for all results. The generator draws new instances of the same distribution: `LEVELS` in `generate_t05.py` holds the settings of each level (the options above), and `--seeds` gives the random seeds, one file per level and seed.

```bash
# from the repository root; needs numpy, gurobipy (t05.py imports gurobipy) and a Gurobi license
python benchmarks/heldout/T05_residential_tower_design/generator/generate_t05.py --level medium --seeds <your seeds>   # or: --level hard medium
# add --verify to check the gap criteria with Gurobi (120 s per instance)
```

The script resolves its paths from its own location, so it can be run from any directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. It writes to `generated/<level>/` in this benchmark folder, with names ending in `_s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. Existing files are kept unless `--force` is given. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, family count, AutoLR relaxation `["c3", "c6"]`, instance list. |
| `model.jl` | `load_T05_npz` and `build_T05_model`, which return `(model, groups)` with keys `:c1`–`:c7`; registered as `"T05"`. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c3", "c6"]}}`. `instance_path` (`instances/medium/T05_f5_c290_inv0p85_free0p15_1.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T05_residential_tower_design/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t05.py` (port of the source generator, plus options), `generate_t05.py` (CLI). |
| `instances/medium/`, `instances/hard/` | Three `.npz` instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/` | Generated Phase 3 programs: `lr/r1.jl`–`r3.jl` (LR-aware agent), `blind/r1.jl`–`r3.jl` (LR-blind agent), one per generation. |
