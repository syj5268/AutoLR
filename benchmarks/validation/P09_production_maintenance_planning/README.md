# P09 · Integrated production and preventive-maintenance planning

A single capacitated production line makes several items over a finite horizon and may leave demand unmet at a shortage cost. Preventive maintenance (PM) must be scheduled once in each of a set of periodic time windows. PM and the expected corrective maintenance, which grows with the time since the last PM, consume production capacity. The objective is to minimize setup, production, holding, shortage and maintenance costs.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Alaoui-Selsouli, M., Mohafid, A., & Najid, N. M. (2012). Lagrangian Relaxation Based Heuristic for an Integrated Production and Maintenance Planning Problem. *International Journal of Production Research*, 50(13), 3630–3642. [doi:10.1080/00207543.2012.671586](https://doi.org/10.1080/00207543.2012.671586) |
| Type / sense | LS (lot sizing), minimization |
| Constraint families | $m_{\mathrm{model}} = 9$; search space: $\lvert\mathcal Z\rvert$ = 381 relaxations of at most $k_{\max} = 5$ families |
| Expert relaxation | `c9.1`, `c9.2`: resource capacity (periods $2,\ldots,N$ and period 1) |
| AutoLR relaxation | `c9.1`, `c9.2`, `c13`, `c14`, `c15`: capacity, no PM in consecutive periods, and both $z$ upper bounds |

## Formulation

Notation follows the source model (Supplementary, "Benchmark P09"). The equation numbers are the source paper's numbers, which `model.jl` also uses.

### Sets and parameters

- $P$: items. $H=\lbrace 1,\ldots,N\rbrace$: periods of length $\tau$; the horizon is $T=N\tau$.
- $d_{it}$: demand; $K(t)$: available capacity; $\rho_i$: processing time of item $i$.
- $f_{it}$, $p_{it}$, $h_{it}$, $\phi_{it}$: setup cost, unit production cost, end-of-period unit holding cost, unit shortage cost.
- $C_p$, $C_r$: preventive- and corrective-maintenance action costs.
- $\theta_p(t)$, $\theta_r(t)$: expected capacity consumed by preventive and corrective maintenance. In the npz files these are `delta_p` and `delta_r`.
- $NB(q)=\int_0^q r(u)\ du$: expected number of failures $q$ periods after the last PM.
- For a period with PM: $C_{pr}(t)=C_p+C_r\ NB(1)$ and $\theta_{pr}(t)=\theta_p(t)+\theta_r(t)\ NB(1)$.
- PM windows: $`T^{\ast}_{PM}=n^{\ast}\tau`$, half-width $k=\lfloor (n^{\ast}-1)/2\rfloor$, and $`N_{PM}=[T-(k+1)\tau]/T^{\ast}_{PM}`$ windows. Window $p$ contains the periods $[pn^{\ast}+1-k,\ pn^{\ast}+1+k]\cap H$.

### Decision variables

- $y_{it}\in\lbrace 0,1\rbrace$: setup of item $i$ in period $t$.
- $x_{it}\ge 0$: production; $I_{it}\ge 0$: end-of-period inventory; $r_{it}\ge 0$: shortage.
- $\alpha_t\in\lbrace 0,1\rbrace$: PM at the beginning of period $t$.
- $z_{jt}\in\lbrace 0,1\rbrace$ for $j=1,\ldots,t-1$: the last PM before (or at the start of) period $t$ was in period $j$.

### MILP

$$
\min\ Z=\sum_{i\in P}\sum_{t\in H}\left(f_{it}y_{it}+p_{it}x_{it}+h_{it}I_{it}+\phi_{it}r_{it}\right)+\sum_{t=2}^{N}\left[C_{pr}(t)\alpha_t+C_r\sum_{j=1}^{t-1}NB(t-j+1)\ z_{jt}\right]+C_{pr}(1)\ \alpha_1
$$

$$
x_{it}+r_{it}+I_{i,t-1}-I_{it}=d_{it} \qquad i\in P,\ t\in H,\quad I_{i0}=0 \qquad \text{(8)}
$$

$$
\sum_{i\in P}\rho_i x_{it}+\theta_{pr}(t)\ \alpha_t+\theta_r(t)\sum_{j=1}^{t-1}NB(t-j+1)\ z_{jt}\le K(t) \qquad t=2,\ldots,N \qquad \text{(9.1)}
$$

$$
\sum_{i\in P}\rho_i x_{i1}+\theta_{pr}(1)\ \alpha_1\le K(1) \qquad \text{(9.2)}
$$

$$
x_{it}\le\left(\sum_{q=t}^{N}d_{iq}\right)y_{it} \qquad i\in P,\ t\in H \qquad \text{(10)}
$$

$$
r_{it}\le d_{it} \qquad i\in P,\ t\in H \qquad \text{(11)}
$$

$$
\sum_{t=pn^{\ast}+1-k}^{pn^{\ast}+1+k}\alpha_t=1 \qquad p=1,\ldots,N_{PM} \qquad \text{(12)}
$$

$$
\alpha_t+\alpha_{t-1}\le 1 \qquad t=2,\ldots,N \qquad \text{(13)}
$$

$$
z_{jt}\le 1-\alpha_\ell \qquad t\in H,\ j=1,\ldots,t-1,\ \ell=j+1,\ldots,t \qquad \text{(14)}
$$

$$
z_{jt}\le\alpha_j \qquad t\in H,\ j=1,\ldots,t-1 \qquad \text{(15)}
$$

$$
z_{jt}\ge\sum_{\ell=j+1}^{t}\left(1-\alpha_\ell\right)+\alpha_j-(t-j) \qquad t\in H,\ j=1,\ldots,t-1 \qquad \text{(16)}
$$

$$
\alpha_1=1 \qquad \text{(20)}
$$

$$
x_{it},\ I_{it},\ r_{it}\ge 0,\quad y_{it}\in\lbrace 0,1\rbrace,\quad \alpha_t\in\lbrace 0,1\rbrace,\quad z_{jt}\in\lbrace 0,1\rbrace
$$

The Supplementary writes (9.1) and (9.2) as a single capacity family over $t\in H$; for $t=1$ the $z$ sum is empty.

## Constraint families

`build_P09_model` returns 11 `groups` keys. The relaxation search groups rows by constraint-name prefix (`family_of` in `relaxation_design/llm/common.py`), which gives $m_{\mathrm{model}}=9$ families, the families every P09 search in the paper ran over. The paper's supplementary also counts 9, but lists the two $z$ upper bounds (14) and (15) as separate families and does not list `alpha1_fixed` (20). Two pairs of keys always switch together:

- `c9.1` and `c9.2`: both are named `cap_*`.
- `c14` and `c15`: they are named `z_up1_*` and `z_up2_*`, and both reduce to the family `z`.

| Key in `model.jl` | Equation | Role | Search family | Expert | AutoLR |
|---|---|---|---|:-:|:-:|
| `c8` | (8) | inventory balance with shortage | `bal` | | |
| `c9.1` | (9.1) | capacity in periods $2,\ldots,N$ (production + PM + expected CM) | `cap` | ✓ | ✓ |
| `c9.2` | (9.2) | capacity in period 1 | `cap` | ✓ | ✓ |
| `c10` | (10) | production–setup link | `setup_link` | | |
| `c11` | (11) | shortage upper bound | `shortage` | | |
| `c12` | (12) | exactly one PM in each window | `pm_window` | | |
| `c13` | (13) | no PM in two consecutive periods | `no_consecutive_pm` | | ✓ |
| `c14` | (14) | $z$ upper bound 1: no PM between $j$ and $t$ | `z` | | ✓ |
| `c15` | (15) | $z$ upper bound 2: PM in period $j$ | `z` | | ✓ |
| `c16` | (16) | $z$ lower bound | `z_low` | | |
| `c20` | (20) | PM in period 1 ($\alpha_1=1$) | `alpha1_fixed` | | |

The variable domains are not families. On the medium instance shown below, the expert relaxation dualizes 30 rows and the AutoLR relaxation 4,989.

## Relaxations

### Expert (published)

The paper's Lagrangian heuristic dualizes the resource-capacity rows (9.1)–(9.2), the only rows that contain the cross-item production-time sum. Relaxing them yields single-item uncapacitated lot-sizing subproblems with time windows and shortage cost. These are solved by a dynamic-programming-based heuristic (Aksen, Altınkemer, Chand 2003, *EJOR* 147(3), 558–566, [doi:10.1016/S0377-2217(02)00331-4](https://doi.org/10.1016/S0377-2217(02)00331-4)). The paper's text calls these "capacity constraints (10)", a numbering slip noted in `expert_relaxation.json`. No alternative relaxation is compared.

### AutoLR

AutoLR dualizes capacity together with the no-consecutive-PM rows (13) and both $z$ upper bounds (14)–(15). These are 3 of the 9 search families: `cap`, `no_consecutive_pm` and `z`. The relaxation is the final one of 6 of the 9 medium-instance LLM–LLM runs, which is a majority.

The relaxation is a superset of the expert families. Both retain 22 blocks on medium instances.

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k=2,\dots,8$ parts (imbalance factor 5) and keeps the partition with the fewest border rows. On P09 its partition coincides with the expert relaxation. Mean Dual AUC is 0.961 (medium) and 0.943 (hard), the same as the expert, against 0.965 / 0.949 for the final LLM–LLM runs.

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). AutoLR is selected on medium instances and reused unchanged on hard instances.

| Metric | Expert | AutoLR |
|---|--:|--:|
| Dual AUC, medium | 0.961 | **0.965** |
| Dual AUC, hard | 0.943 | **0.949** |
| Dualized rows, medium (%) | 0.4 | 68.1 |
| Blocks, medium | 22 | 22 |
| LR bound gap, medium (%) (LP: 22.3) | **1.3** | **1.3** |
| LR bound gap, hard (%) (LP: 23.8) | **2.9** | **2.9** |
| First bound, hard (s) | 1.8 | **1.7** |
| Converged, hard | 3/3 | 3/3 |
| Bundle iterations, hard | 26 | 23 |
| Bound term $B$ / time loss $D$ / $S=B-D$, hard | 0.971 / 0.028 / 0.943 | 0.971 / 0.023 / 0.949 |

Bound gaps are measured against the 120 s Gurobi incumbent. The LP column uses the optimal LP-relaxation bound of the original formulation.

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.9523 | 0.7707 | 0.9523 | 0.9473 | 0.8900 | 0.9557 | **0.9571** |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 30 relaxed rows and 22 blocks. Dual AUC 0.960 | 4,989 relaxed rows and 22 blocks. Dual AUC 0.964 | Same as Expert. |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 2.06 / 0.64 | 1.32 / 0.75 | 54.13 / **0.59** | 0.71 / 0.71 |

The generated programs plan maintenance by DP, allocate capacity greedily by shortage cost, and apply local search. The LR-aware programs take maintenance and setup candidates from $\bar x$, $x(\lambda)$ and the iterates. The LR-blind programs relax the expert rows and run their own subgradient method, so they rebuild the published decomposition from the formulation alone.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 21 items (30 periods) | `instances/medium/P09_21_30_0.95_I3_f50000_p0_h0_{1,2,3}.npz` | 0.80–1.10 |
| Hard | 30 items (30 periods) | `instances/hard/P09_30_30_0.95_I3_f50000_p0_h0_{1,2,3}.npz` | 3.95–5.18 |

The gaps come from the paper's reference solve (Gurobi on all cores, 120 s).

### Generator

Summary of `generator/p09.py` and `generator/generate_p09.py`. The source paper describes its instance-generation method. Levels are defined with Gurobi defaults on the generation machine:

- **Hard:** an incumbent is found and the MIP gap is ≥ 3% at 120 s.
- **Medium:** gap ≥ 1% at 60 s and < 3% at 120 s.

Both levels use 30 periods, capacity tightness 0.95 ($K(t)$ is the lot-for-lot expected load divided by 0.95) and shortage-cost class I3 ($\phi_{it}$ drawn from $[20,140]$). They also apply a cost stress test that is not in the paper, because all scanned sizes were otherwise solved quickly: the setup cost is 50,000 instead of 30, and the unit production and holding costs are 0 instead of 10 and 5. These costs are constants, so the random draws are the same as under the paper's costs. Each level fixes the number of items (`LEVELS` in `generate_p09.py`), and the instances of a level differ only in their random draws. Every solve runs to the time limit and the gap shrinks slowly between 60 s and 120 s, so the level is similar across instances and not very sensitive to machine load. A 24-item hard size was rejected because its gaps (2.4–3.5%) sat too close to the threshold.

The shipped npz files are the paper's instances and the reference for all results. The generator draws new instances of the same distribution, one per level and seed given with `--seeds` (required). Run from the repository root. The script resolves its paths from its own location, so it also runs from `generator/` or any other directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. Output goes to `generated/<level>/` in this benchmark folder, named `..._s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

```bash
python benchmarks/validation/P09_production_maintenance_planning/generator/generate_p09.py --level medium hard --seeds <your seeds>            # write npz files
python benchmarks/validation/P09_production_maintenance_planning/generator/generate_p09.py --level medium hard --seeds <your seeds> --verify   # also re-solve with Gurobi (~2 min each)
```

The generator needs `numpy` and `gurobipy`. `p09.py` imports `gurobipy` at module level, although generating the data does not solve any model, so a Gurobi license is needed only for `--verify`. Existing files are kept unless `--force` is given.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, family count, expert/AutoLR family keys, instance lists), read by `benchmarks/registry.py`. |
| `model.jl` | NPZ loader `load_P09_npz` and JuMP builder `build_P09_model`, which returns `(model, groups)` with keys `c8`, `c9.1`, `c9.2`, `c10`–`c16` and `c20`. It is registered with `register_benchmark!("P09", ...)`. |
| `expert_relaxation.json` | The published relaxation (9.1) and (9.2), with location in the paper, reason, decomposition effect, and noted ambiguities. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P09_production_maintenance_planning/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p09.py` | Data generator (`generate_instance`, `to_arrays`) and a gurobipy reference model (`build_model`). |
| `generator/generate_p09.py` | CLI that writes new medium and hard instances (`--level`, `--seeds`, `--verify`, `--dry-run`, `--force`). |
| `instances/medium/`, `instances/hard/` | The three npz instances of each level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
