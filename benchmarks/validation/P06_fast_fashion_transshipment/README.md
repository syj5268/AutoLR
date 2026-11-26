# P06 · Capacity-constrained fast-fashion transshipment

A fast-fashion retailer rebalances stock across its stores. For every store and product it either keeps all sizes of the product at the store or ships all of them to one other store, subject to an outbound SKU capacity per store and a limit on the number of destination stores per store. The objective is to maximize sales revenue minus transfer and holding costs.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Naderi, S., Kilic, K., & Dasci, A. (2020). A Deterministic Model for the Transshipment Problem of a Fast Fashion Retailer under Capacity Constraints. *International Journal of Production Economics*, 227, 107687. [doi:10.1016/j.ijpe.2020.107687](https://doi.org/10.1016/j.ijpe.2020.107687) |
| Type / sense | LS (lot sizing), maximization |
| Constraint families | $m_{\mathrm{model}} = 7$; search space: $\lvert\mathcal Z\rvert$ = 98 relaxations of at most $k_{\max} = 4$ families |
| Expert relaxation | `c4b`, `c4h`: sales ≤ received stock (z–x link) and transfer ≤ connection (x–y link) |
| AutoLR relaxation | `c4f`, `c4g`, `c4h`: outbound SKU capacity, connection-count limit, and transfer ≤ connection |

## Formulation

Notation follows the source model (Supplementary, "Benchmark P06").

### Sets and parameters

- $I$: stores (indices $i,j$); $P$: products ($p$); $K_p$: sizes of product $p$ ($k$). A SKU is a triple $(i,p,k)$.
- $s_{ipk}$: initial stock of size $k$ of product $p$ at store $i$; $d_{ipk}$: demand.
- $r_p$: unit net sales revenue; $c_p$: unit transfer cost; $h_p$: unit holding cost.
- $A_i$: outbound SKU capacity of store $i$; $B_i$: maximum number of destination stores that $i$ may ship to.

### Decision variables

- $x_{ijp}\in\lbrace 0,1\rbrace$: all sizes of product $p$ are sent from store $i$ to store $j$ ($j=i$ means the product stays at its origin).
- $y_{ij}\in\lbrace 0,1\rbrace$, $j\ne i$: the directed store pair $(i,j)$ is connected.
- $z_{ipk}\ge 0$: sales of SKU $(i,p,k)$; $w_{ipk}\ge 0$: its post-transfer stock.

### MILP

$$
\max\ \Pi = \sum_{i\in I}\sum_{p\in P}\sum_{k\in K_p} r_p z_{ipk} - \sum_{i\in I}\sum_{j\in I,\ j\ne i}\sum_{p\in P}\sum_{k\in K_p} c_p s_{ipk} x_{ijp} - \sum_{i\in I}\sum_{p\in P}\sum_{k\in K_p} h_p\left(w_{ipk}-z_{ipk}\right) \qquad \text{(4a)}
$$

$$
z_{ipk} \le \sum_{j\in I} s_{jpk}\ x_{jip} \qquad i\in I,\ p\in P,\ k\in K_p \qquad \text{(4b)}
$$

$$
z_{ipk} \le d_{ipk} \qquad i\in I,\ p\in P,\ k\in K_p \qquad \text{(4c)}
$$

$$
w_{ipk} = \sum_{j\in I} s_{jpk}\ x_{jip} \qquad i\in I,\ p\in P,\ k\in K_p \qquad \text{(4d)}
$$

$$
\sum_{j\in I} x_{ijp} = 1 \qquad i\in I,\ p\in P \qquad \text{(4e)}
$$

$$
\sum_{j\in I,\ j\ne i}\ \sum_{p\in P}\sum_{k\in K_p} s_{ipk}\ x_{ijp} \le A_i \qquad i\in I \qquad \text{(4f)}
$$

$$
\sum_{j\in I,\ j\ne i} y_{ij} \le B_i \qquad i\in I \qquad \text{(4g)}
$$

$$
x_{ijp} \le y_{ij} \qquad i,j\in I,\ j\ne i,\ p\in P \qquad \text{(4h)}
$$

$$
x_{ijp}\in\lbrace 0,1\rbrace,\quad y_{ij}\in\lbrace 0,1\rbrace\ (j\ne i),\quad z_{ipk}\ge 0,\quad w_{ipk}\ge 0
$$

## Constraint families

`build_P06_model` returns one `groups` entry per equation (4b)–(4h):

| Key in `model.jl` | Equation | Role | Expert | AutoLR |
|---|---|---|:-:|:-:|
| `c4b` | (4b) $z_{ipk}\le\sum_j s_{jpk}x_{jip}$ | sales limited by received stock (links $z$ and $x$) | ✓ | |
| `c4c` | (4c) $z_{ipk}\le d_{ipk}$ | sales limited by demand | | |
| `c4d` | (4d) $w_{ipk}=\sum_j s_{jpk}x_{jip}$ | post-transfer stock | | |
| `c4e` | (4e) $\sum_j x_{ijp}=1$ | single-destination policy: each product of a store goes to one place | | |
| `c4f` | (4f) | outbound SKU capacity $A_i$ of each store | | ✓ |
| `c4g` | (4g) $\sum_{j\ne i}y_{ij}\le B_i$ | connection-count limit of each store | | ✓ |
| `c4h` | (4h) $x_{ijp}\le y_{ij}$ | transfer only over a connected pair (links $x$ and $y$) | ✓ | ✓ |

The variable domains are variable bounds and integrality, not families. On the medium instance shown below, the expert relaxation dualizes 11,600 rows and the AutoLR relaxation 7,640.

## Relaxations

### Expert (published)

The source paper relaxes (4b) and (4h) as the complicating constraints: (4b) links sales to received stock, and (4h) links transfer decisions to connection decisions. Relaxing both separates the model into three types of standard subproblems: one solvable by inspection, a per-store knapsack problem, and a generalized-assignment-type problem. The paper does not compare alternative relaxations (`expert_relaxation.json`).

### AutoLR

AutoLR dualizes `c4f`, `c4g` and `c4h`: outbound capacity, connection capacity and shipment linking. It is the final relaxation of 5 of the 9 medium-instance LLM–LLM runs (3 replicates × 3 instances), which is a majority. It shares (4h) with the expert relaxation but keeps (4b) as a hard constraint and dualizes the two per-store capacity families (4f), (4g) instead. This gives far fewer blocks than the expert relaxation (20 against 4,021 on medium instances).

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k=2,\dots,8$ parts (imbalance factor 5) and keeps the partition with the fewest border rows. The border rows are dualized, and they need not form whole families. On P06 this partition beats the expert relaxation on every instance: mean Dual AUC is 0.905 (medium) and 0.859 (hard), against 0.820 / 0.522 for the expert and 0.932 / 0.867 for the final LLM–LLM runs.

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). AutoLR is selected on medium instances and reused unchanged on hard instances.

| Metric | Expert | AutoLR |
|---|--:|--:|
| Dual AUC, medium | 0.820 | **0.942** |
| Dual AUC, hard | 0.522 | **0.840** |
| Dualized rows, medium (%) | 57.9 | 38.1 |
| Blocks, medium | 4,021 | 20 |
| LR bound gap, medium (%) (LP: 11.4) | 14.8 | **2.6** |
| LR bound gap, hard (%) (LP: 45.7) | 59.0 | **10.5** |
| First bound, hard (s) | **2.7** | 5.6 |
| Converged, hard | 0/3 | 0/3 |
| Bundle iterations, hard | 25 | 27 |
| Bound term $B$ / time loss $D$ / $S=B-D$, hard | 0.629 / 0.107 / 0.522 | 0.906 / 0.066 / 0.840 |

Bound gaps are measured against the 120 s Gurobi incumbent. The LP column uses the optimal LP-relaxation bound of the original formulation.

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.6708 | 0.6893 | 0.8496 | 0.8592 | 0.8116 | 0.8673 | **0.8994** |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 11,600 relaxed rows and 4,021 blocks. Dual AUC 0.821 | 7,640 relaxed rows and 20 blocks. Dual AUC 0.936 | 440 relaxed rows and 20 blocks. Dual AUC 0.914 |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 9.46 / 1.76 | 10.98 / **1.17** | fail | fail |

The generated programs compute the exact sales effect of each move, solve a 0/1 knapsack DP per store, and apply toggle, swap and partner-search moves. The LR-aware programs seed from $x(\lambda)$, the rounded $\bar x$ and the iterates, and price best responses by $\lambda$.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 20 stores (20 products × 10 sizes) | `instances/medium/P06_20_20_10_high_af1_bf0p1_{1,2,3}.npz` | 1.89–2.14 |
| Hard | 25 stores (20 products × 10 sizes), holding cost × 200 | `instances/hard/P06_25_20_10_high_af1_bf0p1_hs200_{1,2,3}.npz` | 8.24–10.89 |

The gaps come from the paper's reference solve (Gurobi on all cores, 120 s).

### Generator

Summary of `generator/p06.py` and `generator/generate_p06.py`. The source paper specifies its instance-generation procedure in detail. Levels are defined with Gurobi defaults on the generation machine:

- **Hard:** MIP gap ≥ 3% at 120 s.
- **Medium:** gap ≥ 1% at 60 s and < 3% at 120 s.

Each level fixes one size and setting (`LEVELS` in `generate_p06.py`), and the instances of a level differ only in their random draws. The paper's rules (capacity tightness `high`, i.e. $A_i$ and $B_i$ at 2/3 of their unconstrained maxima) gave gaps below 1% for every size up to 44,157 variables, so both levels deviate from them:

- The capacity fractions are split. The outbound fraction for $A_i$ is 1.0 (`af1`), and the connection fraction for $B_i$ is 0.1 (`bf0p1`), which allows one connection per store at 20 stores.
- Hard instances additionally scale the holding cost by 200 (`hs200`), so that $h_p=r_p$. $A_i$ and $B_i$ are still computed with the paper's $h_p$.

All other rules are unchanged. On the generation machine, medium instances have 16,380 variables and 20,040 constraints, and hard instances have 23,100 variables and 27,550 constraints. Unlike some other benchmarks, the gap changes little between 60 s and 120 s.

The shipped npz files are the paper's instances and the reference for all results. The generator draws new instances of the same distribution, one per level and seed given with `--seeds` (required). Run from the repository root. The script resolves its paths from its own location, so it also runs from `generator/` or any other directory, and it finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed. Output goes to `generated/<level>/` in this benchmark folder, named `..._s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

```bash
python benchmarks/validation/P06_fast_fashion_transshipment/generator/generate_p06.py --level medium hard --seeds <your seeds>            # write npz files
python benchmarks/validation/P06_fast_fashion_transshipment/generator/generate_p06.py --level medium hard --seeds <your seeds> --verify   # also re-solve with Gurobi (~2 min each)
```

This generator needs `numpy` and a working Gurobi installation (`gurobipy` and a license). It solves one transportation LP per SKU to compute the unconstrained maxima behind $A_i$ and $B_i$. Existing files are kept unless `--force` is given, and `--dry-run` only prints file names.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, family count, expert/AutoLR family keys, instance lists), read by `benchmarks/registry.py`. |
| `model.jl` | NPZ loader `load_P06_npz` and JuMP builder `build_P06_model`, which returns `(model, groups)`. It is registered with `register_benchmark!("P06", ...)`. |
| `expert_relaxation.json` | The published relaxation, with each relaxed constraint, its location in the paper, the stated reason, the decomposition effect, and noted ambiguities. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P06_fast_fashion_transshipment/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p06.py` | Data generator (`generate_instance`, `to_arrays`) and a gurobipy reference model (`build_model`). |
| `generator/generate_p06.py` | CLI that writes new medium and hard instances (`--level`, `--seeds`, `--verify`, `--dry-run`, `--force`). |
| `instances/medium/`, `instances/hard/` | The three npz instances of each level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
