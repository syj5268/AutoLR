# T06 · Two-echelon truck and drone routing for post-disaster relief

Trucks carry relief supplies and drones from a depot to satellites; at each visited satellite, drones launched in parallel deliver the demand of one victim-cluster centroid while the truck waits for their return. The objective is the sum of the arrival times of the trucks at the satellites and at the end depot.

| | |
|---|---|
| Set | Held-out (no published LR relaxation) |
| Source | Nguyen, D. V. A., Piplani, R., Gunawan, A. (2026). A Two-Echelon Covering Tour Vehicle Routing Problem with Drones for Post-Disaster Relief. *arXiv preprint* arXiv:2609.38227. [doi:10.48550/arXiv.2609.38227](https://doi.org/10.48550/arXiv.2609.38227) |
| Sense | minimization |
| Constraint families | $m=19$; search space: $\lvert\mathcal Z\rvert$ = 354,521 relaxations of at most $k_{\max} = 10$ families |
| AutoLR relaxation | `c10a`, `c10c`, `c10d`: two of the three families linearizing $\delta=yz$, and truck capacity (selected without a majority) |

## Formulation

The MILP of Sect. 3.2 of the source paper (the 2E-CTVRP). Equation tags are the source paper's numbers, which are also the family keys in `model.jl`.

### Sets and parameters
- $V=\lbrace v_0\rbrace\cup V_s\cup\lbrace v_{n+1}\rbrace$: truck nodes, with satellites $V_s=\lbrace v_1,\dots,v_n\rbrace$ and the start and end copies $v_0$, $v_{n+1}$ of the depot.
- $M=\lbrace\mu_1,\dots,\mu_n\rbrace$: cluster centroids; $\mathcal K$: homogeneous trucks.
- $Q$: truck capacity; $d_j$: demand of centroid $\mu_j$; at most $U$ drones with payload capacity $P$ are launched from a satellite.
- $t_{ij}$: truck travel time from $v_i$ to $v_j$; $t'_{ij}$: one-way drone flight time from satellite $v_i$ to centroid $\mu_j$.
- $H=(n+1)\max_{i\ne j}t_{ij}+\sum_{i\in V_s}2\max_{j\in M}t'_{ij}$: big-M constant.

### Decision variables
- $x^k_{ij}\in\lbrace 0,1\rbrace$: truck $k$ traverses arc $(v_i,v_j)$, $i\ne j$; $y^k_i\in\lbrace 0,1\rbrace$: truck $k$ visits satellite $v_i$.
- $z_{ij}\in\lbrace 0,1\rbrace$: centroid $\mu_j$ is served from satellite $v_i$; $\delta^k_{ij}\in\lbrace 0,1\rbrace$: both $y^k_i$ and $z_{ij}$ equal one.
- $a^k_i\ge 0$: arrival time of truck $k$ at $v_i$; $w_i\ge 0$: waiting time at satellite $v_i$, with $w_0=0$.

### MILP

$$\min\ \sum_{k\in\mathcal K}\sum_{v_i\in V\setminus\lbrace v_0\rbrace}a^k_i \qquad \text{(1)}$$

$$\sum_{v_i\in V_s}x^k_{i0}=0,\qquad \sum_{v_j\in V_s}x^k_{0j}=1 \qquad \forall k\in\mathcal K \qquad \text{(2a, 2b)}$$

$$\sum_{v_i\in V_s}x^k_{i,n+1}=1,\qquad \sum_{v_j\in V_s}x^k_{n+1,j}=0 \qquad \forall k\in\mathcal K \qquad \text{(3a, 3b)}$$

$$\sum_{k\in\mathcal K}\sum_{v_j\in V\setminus\lbrace v_i\rbrace}x^k_{ij}=1 \qquad \forall v_i\in V_s \qquad \text{(4)}$$

$$\sum_{v_i\in V\setminus\lbrace v_j\rbrace}x^k_{ij}=\sum_{v_i\in V\setminus\lbrace v_j\rbrace}x^k_{ji} \qquad \forall v_j\in V_s,\ k\in\mathcal K \qquad \text{(5)}$$

$$\sum_{v_i\in V\setminus\lbrace v_j\rbrace}x^k_{ij}=y^k_j \qquad \forall v_j\in V_s,\ k\in\mathcal K \qquad \text{(6)}$$

$$z_{ij}\le\sum_{k\in\mathcal K}y^k_i \qquad \forall v_i\in V_s,\ \mu_j\in M \qquad \text{(7)}$$

$$\sum_{\mu_j\in M}z_{ij}=\sum_{k\in\mathcal K}y^k_i \qquad \forall v_i\in V_s \qquad \text{(8)}$$

$$\sum_{v_i\in V_s}z_{ij}=1 \qquad \forall \mu_j\in M \qquad \text{(9)}$$

$$\delta^k_{ij}\le y^k_i,\qquad \delta^k_{ij}\le z_{ij},\qquad \delta^k_{ij}\ge y^k_i+z_{ij}-1 \qquad \forall v_i\in V_s,\ \mu_j\in M,\ k\in\mathcal K \qquad \text{(10a-10c)}$$

$$\sum_{v_i\in V_s}\sum_{\mu_j\in M}d_j\delta^k_{ij}\le Q \qquad \forall k\in\mathcal K \qquad \text{(10d)}$$

$$\sum_{\mu_j\in M}d_jz_{ij}\le UP \qquad \forall v_i\in V_s \qquad \text{(11)}$$

$$a^k_j\ge a^k_i+w_i+t_{ij}-H(1-x^k_{ij}) \qquad \forall v_i\in V\setminus\lbrace v_{n+1}\rbrace,\ v_j\in V\setminus\lbrace v_0,v_i\rbrace,\ k\in\mathcal K \qquad \text{(12)}$$

$$a^k_i\le Hy^k_i \quad \forall v_i\in V_s,\ k\in\mathcal K;\qquad a^k_0=0 \quad \forall k\in\mathcal K \qquad \text{(13a, 13b)}$$

$$w_i\ge 2t'_{ij}z_{ij} \qquad \forall v_i\in V_s,\ \mu_j\in M \qquad \text{(14)}$$

$$x^k_{ij},y^k_i,z_{ij},\delta^k_{ij}\in\lbrace 0,1\rbrace,\qquad a^k_i,w_i\ge 0 \qquad \text{(15-18c)}$$

The fleet is homogeneous, so the source's truck travel times $t^k_{ij}$ do not depend on $k$ and are written $t_{ij}$.

## Constraint families

The paper's appendix numbers the families C1–C19 in the order below; this README uses the `model.jl` keys.

| Key in `model.jl` | Equation | Appendix label | Role | AutoLR | hMETIS (hard) |
|---|---|---|---|:-:|:-:|
| `c2a` | (2a) | C1 | no truck returns to the start depot | | |
| `c2b` | (2b) | C2 | each truck leaves the start depot once | | |
| `c3a` | (3a) | C3 | each truck enters the end depot once | | |
| `c3b` | (3b) | C4 | no truck leaves the end depot | | |
| `c4` | (4) | C5 | each satellite is left by exactly one truck (links trucks) | | |
| `c5` | (5) | C6 | flow conservation | | |
| `c6` | (6) | C7 | truck visit indicator | | 0.89 |
| `c7` | (7) | C8 | assignment only to visited satellites (links trucks) | | |
| `c8` | (8) | C9 | one centroid per visited satellite (links trucks) | | |
| `c9` | (9) | C10 | each centroid assigned once | | ✓ |
| `c10a` | (10a) | C11 | linearization $\delta\le y$ | ✓ | |
| `c10b` | (10b) | C12 | linearization $\delta\le z$ | | |
| `c10c` | (10c) | C13 | linearization $\delta\ge y+z-1$ | ✓ | |
| `c10d` | (10d) | C14 | truck capacity | ✓ | ✓ |
| `c11` | (11) | C15 | drone capacity per satellite (never binding) | | |
| `c12` | (12) | C16 | arrival-time propagation with big-M $H$ (links trucks through $w_i$) | | |
| `c13a` | (13a) | C17 | arrival time only at visited satellites | | 0.89 |
| `c13b` | (13b) | C18 | start time at the depot | | |
| `c14` | (14) | C19 | waiting time = drone round trip | | 0.89 |

hMETIS (hard) gives the mean share of rows dualized by the hMETIS partition on the hard instances; ✓ marks a family relaxed without a reported share.

## Relaxations

### AutoLR
AutoLR dualizes `c10a` and `c10c`, two of the three families of the linearization of $\delta=yz$, and the truck capacity `c10d`. No mask ended a majority of the nine LLM–LLM runs on the medium instances, so the final mask with the highest mean medium-instance Dual AUC was selected. The retained subproblem is one block with 99% of the variables. On the hard instances, its first subproblem does not finish within the 120 s budget. Because no selected relaxation attains a positive hard-instance Dual AUC, T06 (together with T03) is excluded from the paper's primal-heuristic experiment.

### Structure-only baseline (hMETIS)
The fixed reference is the minimum-border hMETIS partition (Bergner et al., 2015, *Math. Program.* 149:391–424), which may dualize individual rows of a family. It relaxes all or most rows of `c6` together with `c13a` and `c14`, which separates the visits, the assignment and $\delta$ from the routing and leaves the routes and arrival times of all trucks in a block of 55–58% of the variables. On the hard instances it also relaxes `c9` and `c10d`.

## Analysis

The paper's appendix discusses these results.

Dual AUC averages, over the 120 s LR budget, the ratio of the best Lagrangian bound found so far to the reference value (the 120 s Gurobi incumbent). The ratio counts as 0 before the first bound and while that bound is negative ([definition](../../../docs/outputs.md#dual-auc)).

| Metric | hMETIS | AutoLR |
|---|--:|--:|
| Dualized rows, medium (%) | 9.5 | 38.6 |
| Blocks, medium | 2 | 1 |
| Bound gap, medium (%; LP 100.0) | 18.8 | **1.6** |
| Dual AUC, medium | 0.799 | **0.959** |
| Dual AUC, hard | 0.000 | 0.000 |
| First bound, hard (s) | >120 | >120 |
| Bound gap, hard (%; LP 100.0) | — | — |
| Bundle iterations / converged, hard | 0 / 0 of 3 | 0 / 0 of 3 |

Bound gaps are against the 120 s Gurobi incumbent; — means no finite bound within the budget.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best | Largest block |
|---|---|--:|--:|--:|--:|--:|
| AutoLR | Medium | 0.951–0.973 | 2.9–3.3 | 0.977–0.996 | 0.977–0.996 | 99% |
| | Hard | 0.000 | >120 | 0.560–0.587 | — | 99% |
| | Hard, own runs, 7 of 9 | 0.352–0.666 | 1.2–1.8 | 0.357–0.476 | 0.357–0.704 | 57–99% |
| | Hard, own runs, 2 of 9 | 0.000 | >120 | 0.451–0.499 | — | 99% |
| hMETIS | Medium | 0.774–0.845 | 1.9–2.0 | 0.787–0.859 | 0.787–0.859 | 55% |
| | Hard | 0.000 | >120 | 0.468–0.493 | — | 58% |
| LP | Medium / hard | | | | 0.000 / 0.000 | |
| Gurobi, 2 s | Medium / hard | | | | 0.479–0.523 / 0.386–0.410 | |
| Gurobi, 120 s | Medium / hard | | | | 1.000 / 0.570–0.582 | |

Ranges over the instances; bounds are divided by the reference value. "Own runs" are the final relaxations of the nine LLM–LLM runs on the hard instances themselves; the other AutoLR rows use the medium-selected relaxation. A dash marks a first bound after the budget, which Dual AUC counts as 0.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|--:|--:|--:|:-:|:-:|:-:|:-:|
| Random–Random | 0.250 | 0.450 | +0.200 | 0 | 0 | 0/18 | — |
| Random–BO | 0.250 | 0.480 | **+0.230** | **2** | 0 | **2/18** | 12 (11–13) |
| LLM–BO | **0.445** | 0.479 | +0.034 | **2** | 0 | **2/18** | 5.5 (1–10) |
| LLM–LLM | **0.445** | **0.628** | +0.183 | **2** | 0 | **2/18** | 11.5 (6–17) |

"Pool best" and "Final" are the best Dual AUC in the initial pool and at the end of the run, averaged over the 18 runs (three replicates on each of the six instances); "Gain" is their difference. "Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 495 relaxed rows and 1 block; Dual AUC 0.951 | 122 relaxed rows and 2 blocks; Dual AUC 0.774 |

### Primal heuristics (Phase 3)

T06 is not part of the primal-heuristic study (Section 5): its AutoLR relaxation reaches no LR iteration within 120 s on the hard instances.

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 7 satellites | `T06_10_07_2_1.npz`, `T06_10_07_2_2.npz`, `T06_10_07_2_3.npz` | 0.00 |
| Hard | 9 satellites | `T06_10_09_2_1.npz`, `T06_10_09_2_2.npz`, `T06_10_09_2_3.npz` | 41.80–42.97 |

File names follow the source's set naming `T06_{nc}_{n}_{fleet}`, followed by the instance number. Gaps are the paper's 120 s Gurobi runs on all cores.

### Generator

`generator/t06.py` implements the benchmark generator of Sect. 5.1 of the source paper: an affected circle of radius 1000 units (10 km), $nc=10$ victim clusters with radii and victim counts from the paper, victim demand $U[0,25]$, a depot 2000–3000 units to the right of the area, $n_1$ satellites on the radius-1000 circle and $n_2$ on the radius-1200 circle, centroids by k-means, Manhattan truck times at 40 km/h, Euclidean drone times, $P=1000$, and the small-truck fleet ($Q=3500$). Choices the paper does not fix are assumptions: the satellite arc ($\pm 75^\circ$ around the depot direction), drone speed $v_d=60$ km/h from the paper's range, the smallest $U$ with $(D/n)/(UP)\le 0.45$ and $\max_j d_j\le UP$, and the smallest truck count $K$ with $D/(KQ)\le 0.82$ for which the demands can be packed into $K$ loads. Medium uses $n=7$ ($n_1=4$, $n_2=3$), hard $n=9$ ($n_1=5$, $n_2=4$) (`LEVELS` in `generate_t06.py`); the instances of a level differ only in their random draws. The levels follow the Gurobi gap: hard means a gap of at least 3% at 120 s; medium means at least 1% at 60 s and below 3% at 120 s. The centroids come from scikit-learn's `KMeans` (`n_init=10`, `random_state=0`), whose result can depend on the scikit-learn version, so the shipped NPZ files are the reference.

The shipped NPZ files are the paper's instances. To generate new instances of the same distribution (requires `numpy`, `scikit-learn`, `gurobipy` and a Gurobi license; run from the repository root):

```bash
python benchmarks/heldout/T06_truck_drone_routing/generator/generate_t06.py --level medium hard --seeds <your seeds>
```

The script resolves its paths from its own location, so it can be run from any directory and needs no import-path setup. It writes one file per level and seed to `generated/{medium,hard}/` in this benchmark folder (`--out-dir DIR`: to `DIR/{medium,hard}/`), named `T06_{nc}_{n}_{fleet}_s<seed>.npz`, and keeps existing files unless `--force` is given; `--verify` re-checks the gap criteria with Gurobi (about 2 min per instance), and `--dry-run` prints the file names only. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, number of families, AutoLR relaxation, instance lists. |
| `model.jl` | `load_T06_npz` and `build_T06_model`; returns the JuMP model and the `groups` dict of the 19 families. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c10a", "c10c", "c10d"]}}`. `instance_path` (`instances/medium/T06_10_07_2_2.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T06_truck_drone_routing/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t06.py` (instance generator), `generate_t06.py` (level driver). |
| `instances/{medium,hard}/` | Three NPZ instances per level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
