# T08 · Language-model placement on heterogeneous GPUs via max-flow

A large language model with $L$ layers is served on a cluster of heterogeneous GPU nodes, each holding a contiguous range of layers. Requests enter at a coordinator, pass through nodes that hold consecutive layers and return to the coordinator; the placement maximizes the serving throughput, computed as the maximum flow from a source to a sink.

| | |
|---|---|
| Set | Held-out (no published LR relaxation) |
| Source | Mei, Y., Zhuang, Y., Miao, X., Yang, J., Jia, Z., Vinayak, R. (2025). Helix: Serving Large Language Models over Heterogeneous GPUs and Network via Max-Flow. In *Proc. 30th ACM Int. Conf. on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, Vol. 1, pp. 586–602. [doi:10.1145/3669940.3707215](https://doi.org/10.1145/3669940.3707215) |
| Sense | maximization |
| Constraint families | $m_{\text{model}}=10$; search space: $\lvert\mathcal Z\rvert$ = 847 relaxations of at most $k_{\max} = 6$ families |
| AutoLR relaxation | `c4c`, `c4d`: the two layer conditions $\mathrm{cond}^1$ and $\mathrm{cond}^2$ of a compute-to-compute connection |

## Formulation

The model-placement MILP of Sect. 4.4 (Tables 5 and 6) of the source paper, in the variant that allows partial inference: a node may pass requests to a node whose layer range overlaps its own. Every connection in $\mathcal E$ is kept, rather than pruning slow ones as the source does to speed up its solver. Equation tags are the source's labels (Constraint-1 to Constraint-5), which are also the family keys in `model.jl`.

### Sets and parameters
- $\mathcal C=\lbrace 1,\dots,n\rbrace$: compute nodes; the coordinator acts as the source $\mathrm{src}$ and the sink $\mathrm{snk}$.
- $\mathcal E=\mathcal E^{\mathrm{cc}}\cup\lbrace(\mathrm{src},i),(i,\mathrm{snk})\mid i\in\mathcal C\rbrace$ with $\mathcal E^{\mathrm{cc}}=\lbrace(i,j)\mid i,j\in\mathcal C,\ i\ne j\rbrace$: connections.
- $L$: number of layers; $k_i$: maximum number of layers node $i$ can hold; $T_{i,j}$: tokens per second node $i$ processes when holding $j$ layers; $S_{u,v}$: capacity of connection $(u,v)$ in tokens per second.

### Decision variables
- $s_i\in\lbrace 0,\dots,L-1\rbrace$: first layer held by node $i$; $b^j_i\in\lbrace 0,1\rbrace$: node $i$ holds $j$ layers. Node $i$ holds the layers $s_i,\dots,e_i-1$ with end layer $e_i=s_i+\sum_{j=1}^{k_i}j\ b^j_i$, a linear expression rather than a variable.
- $f_{u,v}\ge 0$: flow on connection $(u,v)\in\mathcal E$; $d_{u,v}\in\lbrace 0,1\rbrace$: the connection is valid, that is, it links consecutive layers.
- $\mathrm{cond}^1_{i,j},\mathrm{cond}^2_{i,j}\in\lbrace 0,1\rbrace$ for $(i,j)\in\mathcal E^{\mathrm{cc}}$: may equal one only if $s_j\le e_i$ and $e_i\lt e_j$, respectively.

### MILP

$$\max\ \sum_{i\in\mathcal C}f_{\mathrm{src},i} \qquad \text{(OBJ)}$$

$$\sum_{j=1}^{k_i}b^j_i=1 \qquad \forall i\in\mathcal C \qquad \text{(C1a)}$$

$$s_i+\sum_{j=1}^{k_i}j\ b^j_i\le L \qquad \forall i\in\mathcal C \qquad \text{(C1b)}$$

$$f_{\mathrm{src},i}+\sum_{j\in\mathcal C\setminus\lbrace i\rbrace}f_{j,i}=f_{i,\mathrm{snk}}+\sum_{j\in\mathcal C\setminus\lbrace i\rbrace}f_{i,j} \qquad \forall i\in\mathcal C \qquad \text{(C2)}$$

$$f_{\mathrm{src},i}+\sum_{j\in\mathcal C\setminus\lbrace i\rbrace}f_{j,i}\le\sum_{j=1}^{k_i}T_{i,j}b^j_i \qquad \forall i\in\mathcal C \qquad \text{(C3)}$$

$$s_i\le L(1-d_{\mathrm{src},i}) \qquad \forall i\in\mathcal C \qquad \text{(C4a)}$$

$$L\ d_{i,\mathrm{snk}}\le e_i \qquad \forall i\in\mathcal C \qquad \text{(C4b)}$$

$$(L+1)(1-\mathrm{cond}^1_{i,j})\ge s_j-e_i \qquad \forall (i,j)\in\mathcal E^{\mathrm{cc}} \qquad \text{(C4c)}$$

$$e_j-e_i\ge 1-(L+1)(1-\mathrm{cond}^2_{i,j}) \qquad \forall (i,j)\in\mathcal E^{\mathrm{cc}} \qquad \text{(C4d)}$$

$$d_{i,j}\le 0.5\ \mathrm{cond}^1_{i,j}+0.5\ \mathrm{cond}^2_{i,j} \qquad \forall (i,j)\in\mathcal E^{\mathrm{cc}} \qquad \text{(C4e)}$$

$$f_{u,v}\le S_{u,v}d_{u,v} \qquad \forall (u,v)\in\mathcal E \qquad \text{(C5)}$$

$$s_i\in\lbrace 0,\dots,L-1\rbrace,\qquad b^j_i,d_{u,v},\mathrm{cond}^1_{i,j},\mathrm{cond}^2_{i,j}\in\lbrace 0,1\rbrace,\qquad f_{u,v}\ge 0$$

## Constraint families

`model.jl` also implements the source's no-partial-inference constraints (`c4np1`, `c4np2`) in place of `c4c`–`c4e` when an instance sets `partial_inference = 0`; all shipped instances set it to 1, which gives the 10 families below. The paper's appendix numbers them C1–C10 in this order, which differs from the source labels used as equation tags; this README uses the `model.jl` keys.

| Key in `model.jl` | Equation | Appendix label | Role | AutoLR | hMETIS (hard) |
|---|---|---|---|:-:|:-:|
| `c1a` | (C1a) | C1 | each node holds one layer count | | |
| `c1b` | (C1b) | C2 | end layer within the model | | |
| `c2` | (C2) | C3 | flow conservation | | ✓ |
| `c3` | (C3) | C4 | inference throughput | | 0.25 |
| `c4a` | (C4a) | C5 | source edge only to nodes starting at layer 0 | | |
| `c4b` | (C4b) | C6 | sink edge only from nodes ending at layer $L$ | | |
| `c4c` | (C4c) | C7 | layer condition $\mathrm{cond}^1$: $s_j\le e_i$ | ✓ | 0.54 |
| `c4d` | (C4d) | C8 | layer condition $\mathrm{cond}^2$: $e_i\lt e_j$ | ✓ | 0.54 |
| `c4e` | (C4e) | C9 | link validity | | |
| `c5` | (C5) | C10 | transmission throughput | | |

hMETIS (hard) gives the mean share of rows dualized by the hMETIS partition on the hard instances; ✓ marks a family relaxed without a reported share.

## Relaxations

### AutoLR
AutoLR dualizes `c4c` and `c4d`, with which seven of the nine LLM–LLM runs on the medium instances end (a majority); the final relaxations of the nine runs score within 0.002 of each other on two of the three medium instances. The relaxation keeps one block with all variables.

### Structure-only baseline (hMETIS)
The fixed reference is the minimum-border hMETIS partition (Bergner et al., 2015, *Math. Program.* 149:391–424), which may dualize individual rows of a family. It relaxes all of `c2` together with about half of the rows of `c4c` and `c4d`, and on the hard instances also some rows of `c3`, leaving 2 blocks whose largest holds 53–55% of the variables.

## Analysis

The paper's appendix discusses these results.

Dual AUC averages, over the 120 s LR budget, the ratio between the reference value (the 120 s Gurobi incumbent) and the best Lagrangian bound found so far. The ratio counts as 0 before the first bound ([definition](../../../docs/outputs.md#dual-auc)). T08 maximizes, so every bound below is the reference value divided by the Lagrangian bound.

| Metric | hMETIS | AutoLR |
|---|--:|--:|
| Dualized rows, medium (%) | 24.6 | 37.5 |
| Blocks, medium | 2 | 1 |
| Bound gap, medium (%; LP >100) | >100 | >100 |
| Dual AUC, medium | 0.022 | **0.046** |
| Dual AUC, hard | 0.031 | **0.065** |
| First bound, hard (s) | 1.6 | **1.0** |
| Bound gap, hard (%; LP >100) | >100 | >100 |
| Bundle iterations / converged, hard | 20 / 3 of 3 | 6 / 3 of 3 |

Bound gaps are against the 120 s Gurobi incumbent.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best | Largest block |
|---|---|--:|--:|--:|--:|--:|
| AutoLR | Medium | 0.046–0.047 | 1.4 | 0.046–0.047 | 0.046–0.047 | 100% |
| | Hard | 0.063–0.066 | 1.0 | 0.063–0.067 | 0.063–0.067 | 100% |
| | Hard, own runs | 0.063–0.066 | 1.0 | 0.063–0.067 | 0.063–0.067 | 100% |
| hMETIS | Medium | 0.022 | 1.6 | 0.022–0.023 | 0.022–0.023 | 53% |
| | Hard | 0.030–0.032 | 1.5–1.6 | 0.000 | 0.031–0.032 | 55% |
| LP | Medium / hard | | | | 0.022–0.023 / 0.031–0.032 | |
| Gurobi, 2 s | Medium / hard | | | | 0.083 / 0.084–0.091 | |
| Gurobi, 120 s | Medium / hard | | | | 1.000 / 0.244–0.257 | |

Ranges over the instances; bounds are the reference value divided by the bound. "Own runs" are the final relaxations of the nine LLM–LLM runs on the hard instances themselves; the other AutoLR rows use the medium-selected relaxation.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|--:|--:|--:|:-:|:-:|:-:|:-:|
| Random–Random | 0.038 | 0.049 | +0.012 | 3 | 0 | 3/18 | 1 (1–1) |
| Random–BO | 0.038 | 0.055 | **+0.018** | 6 | 0 | **6/18** | 2 (1–5) |
| LLM–BO | **0.058** | **0.058** | +0.000 | **7** | **7** | 0/11 | — |
| LLM–LLM | **0.058** | **0.058** | +0.000 | **7** | **7** | 0/11 | — |

"Pool best" and "Final" are the best Dual AUC in the initial pool and at the end of the run, averaged over the 18 runs (three replicates on each of the six instances); "Gain" is their difference. "Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 84 relaxed rows and 1 block; Dual AUC 0.047 | 55 relaxed rows and 2 blocks; Dual AUC 0.022 |

### Primal heuristics (Phase 3)

On the hard instances, one 30 s call of the generated programs reaches a mean final gap to the 120 s Gurobi incumbent of 1.21% (LR-aware) and 2.72% (LR-blind), after repair gaps of 45.86% and 3.62%; the generic FJ+$`\bar x`$-RINS and $\bar x$-RINS/RENS baselines find no feasible solution. The programs build layer-covering pipeline chains, score them by exact maximum flow and improve by annealing and min-cut-guided moves; the LR-aware ones take node orders and layer counts from $\bar x$ and the iterates, with ties broken by the multipliers of `c4d`. The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 7 GPUs, 42 layers | `T08_7_42_1.npz`, `T08_7_42_2.npz`, `T08_7_42_3.npz` | 0.00 |
| Hard | 8 GPUs, 30 layers | `T08_8_30_1.npz`, `T08_8_30_2.npz`, `T08_8_30_3.npz` | 288.94–309.52 |

File names are `T08_{n_nodes}_{L}`, followed by the instance number. Gaps are the paper's 120 s Gurobi runs on all cores. The LP relaxation can split the layer placement fractionally, so the Gurobi bound stays far above the optimum and the gap stays at hundreds of percent until optimality is proven.

### Generator

`generator/t08.py` builds a scaled-down version of the geo-distributed cluster of Sect. 6.2 of the source paper. The cluster is the first $n$ nodes of a 6-node cluster (A100, L4, T4, T4, L4, T4 in regions 0, 1, 1, 1, 2, 2), repeated as often as needed. From the paper: $`k_i=\lfloor 0.5\ \mathrm{VRAM}_i/\text{layer memory}\rfloor`$ (half of the VRAM stores parameters), connection capacities $`S_{u,v}`$ = bandwidth / 8 / transmission size with 4 bytes (one token) on source and sink edges and 16 KB (one activation) between compute nodes, and bandwidths of 10 Gb/s within a region and about 100 Mb/s between regions (drawn from $U[50,200]$ Mb/s per direction, the range of the paper's Table 7). The profiled throughputs are not in the paper and are assumed: $`T_{i,j}=\tau_i/j`$ with $\tau$ = 3000, 2000, 1000 tok/s for A100, L4, T4 times $U[0.9,1.1]$, and a layer memory of 1.65 GB, which gives $k$ = 12, 7, 4. Intra-region bandwidths are also scaled by $U[0.9,1.1]$. The levels differ in the number of nodes and layers (`LEVELS` in `generate_t08.py`), and the instances of a level differ only in their random draws. The levels follow the Gurobi gap: hard means a gap of at least 3% at 120 s; medium means at least 1% at 60 s and below 3% at 120 s.

The shipped NPZ files are the paper's instances and the reference for all results. To generate new instances of the same distribution (requires `numpy`, `gurobipy` and a Gurobi license; run from the repository root):

```bash
python benchmarks/heldout/T08_gpu_model_placement/generator/generate_t08.py --level medium hard --seeds <your seeds>
```

The script resolves its paths from its own location, so it can be run from any directory and needs no import-path setup. It writes one file per level and seed to `generated/{medium,hard}/` in this benchmark folder (`--out-dir DIR`: to `DIR/{medium,hard}/`), named `T08_{n_nodes}_{L}_s<seed>.npz`, and keeps existing files unless `--force` is given; `--verify` re-checks the gap criteria with Gurobi (about 2 min per instance), and `--dry-run` prints the file names only. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, number of families, AutoLR relaxation, instance lists. |
| `model.jl` | `load_T08_npz` and `build_T08_model`; returns the JuMP model and the `groups` dict of the 10 families. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c4c", "c4d"]}}`. `instance_path` (`instances/medium/T08_7_42_1.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T08_gpu_model_placement/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t08.py` (instance generator), `generate_t08.py` (level driver). |
| `instances/{medium,hard}/` | Three NPZ instances per level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/` | Generated Phase 3 programs: `lr/r1.jl`–`r3.jl` (LR-aware agent), `blind/r1.jl`–`r3.jl` (LR-blind agent), one per generation. |
