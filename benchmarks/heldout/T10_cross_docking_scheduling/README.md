# T10 · Network scheduling with cross-docking and loading constraints

Suppliers send shipments of boxes through cross-docks, where the boxes are sorted and loaded into trucks that each deliver to one destination; the boxes in a truck must fit without overlap. The total transportation and delay cost is minimized.

| | |
|---|---|
| Set | Held-out (no published LR relaxation) |
| Source | Castellucci, P. B., Costa, A. M., Toledo, F. (2021). Network scheduling problem with cross-docking and loading constraints. *Computers & Operations Research* 132:105271. |
| Sense | minimization |
| Constraint families | $m=10$; search space: $\lvert\mathcal Z\rvert$ = 847 relaxations of at most $k_{\max} = 6$ families |
| AutoLR relaxation | `c5`, `c10`: one destination per truck, and the separation of two boxes in the same truck (selected without a majority) |

## Formulation

The NSCD model (1)–(11) of Sect. 3 of the source paper. Equation tags are the source paper's numbers, which are also the family keys in `model.jl`.

### Sets and parameters
- $\mathcal O$, $\mathcal F$, $\mathcal D$: suppliers, cross-docks and destinations; $\mathcal K_o$: shipments leaving supplier $o$, $\mathcal K=\bigcup_o\mathcal K_o$; $\mathcal B_k$: boxes of shipment $k$, $\mathcal B=\bigcup_k\mathcal B_k$; $\mathcal B_d\subseteq\mathcal B$: boxes demanded by destination $d$.
- $\mathcal W_f$: trucks of cross-dock $f$, $\mathcal W=\bigcup_f\mathcal W_f$; every truck has length $L_a$ along axis $a\in\mathcal A=\lbrace 1,2,3\rbrace$ and loading time $LT_w$; box $i$ has length $\ell_{ia}$ along axis $a$.
- $c_{ij}$, $t_{ij}$: cost and time from a supplier (cross-dock) $i$ to a cross-dock (destination) $j$; $\tau_d$: deadline of destination $d$; $R$: penalty per unit of delay.
- $u_{if}=t_{of}+UT_k+ST_k$: time from which box $i$ of shipment $k\in\mathcal K_o$ is available for loading at cross-dock $f$, with unloading and sorting times $UT_k$, $ST_k$.
- $T_{dfw}=\max\lbrace 0,\max_{i\in\mathcal B}(LT_w+u_{if})+t_{fd}-\tau_d\rbrace$: big-M constant of the lateness constraint.

### Decision variables
- $\Delta_{kf}\in\lbrace 0,1\rbrace$: shipment $k$ is sent to cross-dock $f$; $p_{iw}\in\lbrace 0,1\rbrace$: box $i$ is loaded into truck $w$; $v_{wd}\in\lbrace 0,1\rbrace$: truck $w$ serves destination $d$.
- $m_w\ge 0$: time at which truck $w$ is ready for departure; $e_{wd}\ge 0$: its lateness at destination $d$; $x_{ia}\ge 0$: position of box $i$ along axis $a$.
- $`r^{\mathrm b}_{ija},r^{\mathrm a}_{ija}\in\lbrace 0,1\rbrace`$ for boxes $i\lt j$: box $i$ is placed before or after box $j$ along axis $a$.

### MILP

$$\min\ \sum_{o\in\mathcal O}\sum_{k\in\mathcal K_o}\sum_{f\in\mathcal F}c_{of}\Delta_{kf}+\sum_{f\in\mathcal F}\sum_{w\in\mathcal W_f}\sum_{d\in\mathcal D}c_{fd}v_{wd}+R\sum_{w\in\mathcal W}\sum_{d\in\mathcal D}e_{wd} \qquad \text{(1)}$$

$$\sum_{f\in\mathcal F}\Delta_{kf}=1 \qquad \forall k\in\mathcal K \qquad \text{(2)}$$

$$\Delta_{kf}=\sum_{w\in\mathcal W_f}p_{iw} \qquad \forall f\in\mathcal F,\ k\in\mathcal K,\ i\in\mathcal B_k \qquad \text{(3)}$$

$$v_{wd}\ge p_{iw} \qquad \forall d\in\mathcal D,\ i\in\mathcal B_d,\ w\in\mathcal W \qquad \text{(4)}$$

$$\sum_{d\in\mathcal D}v_{wd}\le 1 \qquad \forall w\in\mathcal W \qquad \text{(5)}$$

$$m_w\ge(LT_w+u_{if})p_{iw} \qquad \forall f\in\mathcal F,\ w\in\mathcal W_f,\ i\in\mathcal B \qquad \text{(6)}$$

$$m_w+t_{fd}-\tau_d-(1-v_{wd})T_{dfw}\le e_{wd} \qquad \forall d\in\mathcal D,\ f\in\mathcal F,\ w\in\mathcal W_f \qquad \text{(7)}$$

$$x_{ia}+\ell_{ia}\le x_{ja}+(1-r^{\mathrm b}_{ija})L_a \qquad \forall i,j\in\mathcal B,\ i\lt j,\ a\in\mathcal A \qquad \text{(8)}$$

$$x_{ja}+\ell_{ja}\le x_{ia}+(1-r^{\mathrm a}_{ija})L_a \qquad \forall i,j\in\mathcal B,\ i\lt j,\ a\in\mathcal A \qquad \text{(9)}$$

$$\sum_{a\in\mathcal A}(r^{\mathrm b}_{ija}+r^{\mathrm a}_{ija})\ge p_{iw}+p_{jw}-1 \qquad \forall i,j\in\mathcal B,\ i\lt j,\ w\in\mathcal W \qquad \text{(10)}$$

$$x_{ia}\le L_a-\ell_{ia} \qquad \forall i\in\mathcal B,\ a\in\mathcal A \qquad \text{(11)}$$

$$\Delta_{kf},p_{iw},v_{wd},r^{\mathrm b}_{ija},r^{\mathrm a}_{ija}\in\lbrace 0,1\rbrace,\qquad m_w,e_{wd},x_{ia}\ge 0$$

The source paper leaves the truck index of (10) unquantified and calls $T_{dfw}$ only a sufficiently large number; here (10) is imposed for every truck and $T_{dfw}$ is set to the value above, which is large enough to allow $e_{wd}=0$ whenever $v_{wd}=0$ and $m_w$ takes its least feasible value.

## Constraint families

| Key in `model.jl` | Equation | Role | AutoLR | hMETIS (hard) |
|---|---|---|:-:|:-:|
| `c2` | (2) | each shipment to exactly one cross-dock | | |
| `c3` | (3) | boxes of a shipment loaded on trucks of its cross-dock | | 0.52 |
| `c4` | (4) | a truck serves the destination of its boxes | | 0.23 |
| `c5` | (5) | each truck to at most one destination | ✓ | 0.03 |
| `c6` | (6) | truck ready time | | 0.23 |
| `c7` | (7) | lateness, big-M $T_{dfw}$ | | 0.05 |
| `c8` | (8) | loading: box $i$ before box $j$ along axis $a$, big-M | | 0.41 |
| `c9` | (9) | loading: box $j$ before box $i$ along axis $a$, big-M | | 0.41 |
| `c10` | (10) | loading: two boxes in the same truck are separated | ✓ | 0.43 |
| `c11` | (11) | loading: box inside the truck | | |

The paper's appendix labels these families C2–C11 after the equations. hMETIS (hard) gives the mean share of rows dualized by the hMETIS partition on the hard instances. The positions $x_{ia}$ and the order variables $r_{ija}$ are defined per box rather than per truck, so the loading rows link all trucks.

## Relaxations

### AutoLR
AutoLR dualizes `c5` and `c10`. No mask ended a majority of the nine LLM–LLM runs on the medium instances, so the final mask with the highest mean medium-instance Dual AUC was selected. It leaves an assignment block of 27–29% of the variables and one loading block per axis.

### Structure-only baseline (hMETIS)
The fixed reference is the minimum-border hMETIS partition (Bergner et al., 2015, *Math. Program.* 149:391–424), which may dualize individual rows of a family. It relaxes about 40% of the rows of `c8` and `c9` and about half of `c10`, together with parts of the assignment rows `c3`, `c4` and `c6`, and leaves blocks of up to 55% of the variables.

## Analysis

The paper's appendix discusses these results.

Dual AUC averages, over the 120 s LR budget, the ratio of the best Lagrangian bound found so far to the reference value (the 120 s Gurobi incumbent). The ratio counts as 0 before the first bound and while that bound is negative ([definition](../../../docs/outputs.md#dual-auc)).

| Metric | hMETIS | AutoLR |
|---|--:|--:|
| Dualized rows, medium (%) | 40.1 | 55.1 |
| Blocks, medium | 3 | 4 |
| Bound gap, medium (%; LP 23.7) | 57.0 | **10.3** |
| Dual AUC, medium | 0.423 | **0.885** |
| Dual AUC, hard | 0.782 | **0.905** |
| First bound, hard (s) | **1.6** | **1.6** |
| Bound gap, hard (%; LP 18.6) | 19.7 | **8.3** |
| Bundle iterations / converged, hard | 26 / 2 of 3 | 1 / 1 of 3 |

Bound gaps are against the 120 s Gurobi incumbent.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best | Largest block |
|---|---|--:|--:|--:|--:|--:|
| AutoLR | Medium | 0.848–0.955 | 1.6 | 0.860–0.968 | 0.860–0.968 | 28–29% |
| | Hard | 0.881–0.937 | 1.6 | 0.893–0.950 | 0.893–0.950 | 27–28% |
| | Hard, own runs | 0.881–0.937 | 1.6 | 0.893–0.950 | 0.893–0.950 | 27–28% |
| hMETIS | Medium | 0.315–0.505 | 1.6–1.7 | 0.317–0.457 | 0.319–0.516 | 55% |
| | Hard | 0.542–0.905 | 1.6–1.7 | 0.529–0.910 | 0.550–0.950 | 55% |
| LP | Medium / hard | | | | 0.568–0.863 / 0.640–0.910 | |
| Gurobi, 2 s | Medium / hard | | | | 0.860–0.968 / 0.893–0.950 | |
| Gurobi, 120 s | Medium / hard | | | | 0.968–1.000 / 0.893–0.950 | |

Ranges over the instances; bounds are divided by the reference value. "Own runs" are the final relaxations of the nine LLM–LLM runs on the hard instances themselves; the other AutoLR rows use the medium-selected relaxation.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|--:|--:|--:|:-:|:-:|:-:|:-:|
| Random–Random | 0.823 | 0.894 | **+0.071** | 1 | 0 | 1/18 | 9 (9–9) |
| Random–BO | 0.823 | 0.894 | **+0.071** | **8** | 0 | **8/18** | 3.5 (1–6) |
| LLM–BO | **0.895** | **0.895** | +0.000 | 0 | 0 | 0/18 | — |
| LLM–LLM | **0.895** | **0.895** | +0.000 | 0 | 0 | 0/18 | — |

"Pool best" and "Final" are the best Dual AUC in the initial pool and at the end of the run, averaged over the 18 runs (three replicates on each of the six instances); "Gain" is their difference. "Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 3,010 relaxed rows and 4 blocks; Dual AUC 0.851 | 2,178 relaxed rows and 2 blocks; Dual AUC 0.315 |

### Primal heuristics (Phase 3)

On the hard instances, one 30 s call of the generated programs reaches a mean final gap to the 120 s Gurobi incumbent of 0.53% (LR-aware) and 0.29% (LR-blind), after repair gaps of 0.86% and 0.29%; FJ+$`\bar x`$-RINS stays above 100% and $\bar x$-RINS/RENS finds no feasible solution. The programs assign shipments to docks, pack each dock and destination by extreme-point or shelf 3D packing, and improve by LNS over trucks, docks and shipments; the LR-aware ones score docks by reduced costs, the multipliers of `c5` and `c10` and $\bar x$, and take box co-location from the iterates. The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 8 nodes, 25 boxes | `T10_8_25_1.npz`, `T10_8_25_2.npz`, `T10_8_25_3.npz` | 0.00–3.23 |
| Hard | 10 nodes, 25 boxes | `T10_10_25_1.npz`, `T10_10_25_2.npz`, `T10_10_25_3.npz` | 5.05–10.74 |

File names are `T10_{nodes}_{boxes}`, followed by the instance number. Both levels have 2 cross-docks. Gaps are the paper's 120 s Gurobi runs on all cores.

### Generator

`generator/t10.py` follows the instance generation of Sect. 5.1 of the source paper: nodes in the plane in the style of the Augerat A set (`t10.py` draws distinct integer coordinates in $[0,100]^2$), between 2 cross-docks and 20% of the nodes, random roles for the other nodes, a random supplier and destination for each box such that every supplier and destination has a box, unit velocity (times are Euclidean distances), unloading, sorting and loading times equal to one third of the minimum distance between two nodes, and the deadline rule for $\tau_d$. Not given in the paper and assumed: the truck dimensions $L=(587,233,220)$ and three box types with sides between $0.2L_a$ and $0.5L_a$ (no rotation), shipments formed by splitting each supplier's boxes into one or two, $\lvert\mathcal W_f\rvert=\sum_d\lceil\lvert\mathcal B_d\rvert/8\rceil+1$ trucks per cross-dock (so every instance is feasible), costs $c_{ij}=t_{ij}$, the delay penalty $R=10$, and $T_{dfw}$ as above. The levels differ in the number of nodes (`LEVELS` in `generate_t10.py`), and the instances of a level differ only in their random draws. The levels follow the Gurobi gap: hard means a gap of at least 3% at 120 s; medium means at least 1% at 60 s and below 3% at 120 s.

The shipped NPZ files are the paper's instances and the reference for all results. To generate new instances of the same distribution (requires `numpy`, `gurobipy` and a Gurobi license; run from the repository root):

```bash
python benchmarks/heldout/T10_cross_docking_scheduling/generator/generate_t10.py --level medium hard --seeds <your seeds>
```

The script resolves its paths from its own location, so it can be run from any directory and needs no import-path setup. It writes one file per level and seed to `generated/{medium,hard}/` in this benchmark folder (`--out-dir DIR`: to `DIR/{medium,hard}/`), named `T10_{nodes}_{boxes}_s<seed>.npz`, and keeps existing files unless `--force` is given; `--verify` re-checks the gap criteria with Gurobi, and `--dry-run` prints the file names only. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, number of families, AutoLR relaxation, instance lists. |
| `model.jl` | `load_T10_npz` and `build_T10_model`; returns the JuMP model and the `groups` dict of the 10 families. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c5", "c10"]}}`. `instance_path` (`instances/medium/T10_8_25_2.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T10_cross_docking_scheduling/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t10.py` (instance generator), `generate_t10.py` (level driver). |
| `instances/{medium,hard}/` | Three NPZ instances per level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/` | Generated Phase 3 programs: `lr/r1.jl`–`r3.jl` (LR-aware agent), `blind/r1.jl`–`r3.jl` (LR-blind agent), one per generation. |
