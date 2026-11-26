# P04 · Green capacitated multi-item lot sizing with parallel machines

This benchmark plans the production of several items on nonidentical parallel machines over a horizon. It decides setups, production quantities and inventories, and which optional machines to purchase. The goal is to minimize setup, production, holding and purchase cost under machine-time capacities and a per-period carbon-emission limit.

| | |
|---|---|
| Set | Validation (published LR benchmark) |
| Source | Wu, T., Xiao, F., Zhang, C., He, Y., & Liang, Z. (2018). The Green Capacitated Multi-Item Lot Sizing Problem with Parallel Machines. *Computers & Operations Research*, 98, 149–164. [doi:10.1016/j.cor.2018.05.024](https://doi.org/10.1016/j.cor.2018.05.024) |
| Type / sense | LS (lot sizing), minimization |
| Constraint families | $m_{\text{model}}=6$; search space: $\lvert\mathcal Z\rvert$ = 56 relaxations of at most $k_{\max} = 4$ families |
| Expert relaxation | `c3`, `c4`, `c7`: machine-time capacity (3), emission limit (4), purchase link (7) |
| AutoLR relaxation | `c3`, `c4`, `c6`: machine-time capacity (3), emission limit (4), one machine per item-period (6) |

## Formulation

The model is the green lot-sizing problem with nonidentical parallel machines (GLS-NM) of Wu et al. (2018), as given in the paper's supplementary material.

### Sets and parameters

- $T$: periods; $J$: items; $M$: machines.
- $\widetilde M\subseteq M$: machines that may be purchased.
- $M_j\subseteq M$: machines able to produce item $j$; $J_m=\lbrace j\in J: m\in M_j\rbrace$.
- For $j\in J$, $t\in T$, $m\in M_j$:
  - $d_{jt}$: gross demand;
  - $sc_{jt}^m$, $st_{jt}^m$: setup cost and setup time;
  - $pc_{jt}^m$, $pt_{jt}^m$: unit production cost and unit production time;
  - $pe_{jt}^m$, $se_{jt}^m$: unit production emission and setup emission.
- $hc_j$: unit holding cost; $bc^m$: purchase cost of $m\in\widetilde M$; $ca_t^m$: machine-time capacity; $em_t$: emission limit of period $t$.
- $BM_{jt}^m$: production upper bound that links production to setup. The generator computes it and stores it in the npz:

$$BM_{jt}^{m}=\min\left\lbrace \sum_{q=t}^{\lvert T\rvert}d_{jq},\ \max\left(0,\frac{ca_t^{m}-st_{jt}^{m}}{pt_{jt}^{m}}\right),\ \max\left(0,\frac{em_t-se_{jt}^{m}}{pe_{jt}^{m}}\right)\right\rbrace$$

### Decision variables

- $X_{jt}^m\ge 0$: production of item $j$ on machine $m$ in period $t$.
- $I_{jt}\ge 0$: end-of-period inventory, with $I_{j0}=0$.
- $Y_{jt}^m\in\lbrace 0,1\rbrace$: machine selection and setup.
- $P^m\in\lbrace 0,1\rbrace$: purchase of machine $m\in\widetilde M$.

### MILP

$$\min\quad \sum_{j\in J}\sum_{t\in T}\sum_{m\in M_j}\left(sc_{jt}^{m}Y_{jt}^{m}+pc_{jt}^{m}X_{jt}^{m}\right)+\sum_{j\in J}\sum_{t\in T}hc_j I_{jt}+\sum_{m\in\widetilde M}bc^{m}P^{m} \qquad \text{(1)}$$

$$\sum_{m\in M_j}X_{jt}^{m}+I_{j,t-1}-I_{jt}=d_{jt} \qquad \forall j\in J,\ t\in T \qquad \text{(2)}$$

$$\sum_{j\in J_m}pt_{jt}^{m}X_{jt}^{m}+\sum_{j\in J_m}st_{jt}^{m}Y_{jt}^{m}\le ca_t^{m} \qquad \forall t\in T,\ m\in M \qquad \text{(3)}$$

$$\sum_{m\in M}\sum_{j\in J_m}pe_{jt}^{m}X_{jt}^{m}+\sum_{m\in M}\sum_{j\in J_m}se_{jt}^{m}Y_{jt}^{m}\le em_t \qquad \forall t\in T \qquad \text{(4)}$$

$$X_{jt}^{m}\le BM_{jt}^{m}Y_{jt}^{m} \qquad \forall j\in J,\ t\in T,\ m\in M_j \qquad \text{(5)}$$

$$\sum_{m\in M_j}Y_{jt}^{m}\le 1 \qquad \forall j\in J,\ t\in T \qquad \text{(6)}$$

$$Y_{jt}^{m}\le P^{m} \qquad \forall j\in J,\ t\in T,\ m\in\widetilde M\cap M_j \qquad \text{(7)}$$

$$X_{jt}^{m}\ge 0,\quad I_{jt}\ge 0,\quad Y_{jt}^{m}\in\lbrace 0,1\rbrace,\quad P^{m}\in\lbrace 0,1\rbrace$$

## Constraint families

| Key in `model.jl` | Constraint names | Equation | Role | Expert | AutoLR |
|---|---|---|---|:-:|:-:|
| `c2` | `balance_j_t` | (2) inventory balance | Links consecutive periods of one item | | |
| `c3` | `capacity_m_t` | (3) machine-time capacity | Couples items through a shared machine-period resource | ✓ | ✓ |
| `c4` | `emission_t` | (4) emission limit | Couples all items and machines through the per-period emission budget | ✓ | ✓ |
| `c5` | `bigM_j_t_m` | (5) production–setup link | $X\le BM\cdot Y$ | | |
| `c6` | `one_machine_j_t` | (6) one machine per item-period | At most one machine is set up for an item in a period | | ✓ |
| `c7` | `purchase_link_j_t_m` | (7) purchase link | Couples setups on a purchasable machine with its purchase binary | ✓ | |

- AutoLR builds its family space from the constraint base names in the second column. The `groups` keys `c2`–`c7` and `benchmark.json` use the source equation numbers.
- Nonnegativity and the binary domains are not families.

## Relaxations

### Expert (published)

Wu et al. relax (3), (4) and (7). These couple items through a shared machine-period resource, a shared emission budget, and the link between the machine-purchase binary and the setup binary, respectively. Relaxing them yields a purchase subproblem plus single-item uncapacitated lot-sizing subproblems.

On the medium instances, this relaxation dualizes 21.5 % of the rows and leaves 15 blocks.

### AutoLR

AutoLR keeps the purchase link (7) and dualizes the one-machine rows (6) instead, together with capacity (3) and emission (4).

- **Selection.** This composition ended 6 of the 9 medium-instance LLM–LLM runs, a majority. It is reused unchanged on the hard instances.
- **Structure.** It dualizes 22.1 % of the rows and leaves 2 to 7 blocks on the medium instances (mean 4.3), where the expert relaxation leaves 15.

### Structure-only baseline (hMETIS)

hMETIS bisects the constraint hypergraph recursively into $k = 2,\dots,8$ parts (imbalance factor 5) and dualizes the border rows of the partition with the fewest of them. On the medium instance below, it dualizes 75 rows and leaves 6 blocks, with Dual AUC 0.118. The first bound arrives only after 100 to 122 seconds.

| | hMETIS | Expert | LLM–LLM (final, mean) |
|---|---:|---:|---:|
| Mean Dual AUC, medium | 0.039 | 0.944 | 0.945 |
| Mean Dual AUC, hard | 0.000 | 0.939 | 0.939 |

The LLM–LLM column is the mean final Dual AUC of the runs started on each level's own instances ("own runs"). On the hard level it therefore differs from the 0.922 of the AutoLR relaxation, which is selected on the medium instances and reused unchanged.

## Analysis

The paper's appendix discusses these results.

Dual AUC is the time-integrated normalized dual bound over the 120 s LR budget (higher is better). All runs use the same bundle engine with generic Gurobi MILP subproblems. Bound gaps are measured against the 120 s Gurobi incumbent. In the table, the bound term $B$ is the normalized bound the run reaches and the time loss $D$ is the area it loses before its first bound and while its best bound climbs to $B$, so Dual AUC $= B - D$.

| Metric | Expert | AutoLR |
|---|---:|---:|
| Dual AUC, medium (mean of 3) | 0.944 | 0.945 |
| Dual AUC, hard (mean of 3) | 0.939 | 0.922 |
| Dualized rows / blocks, medium | 21.5 % / 15 | 22.1 % / 4.3 |
| LR bound gap, medium (LP gap 39.5 %) | 4.1 % | 3.9 % |
| LR bound gap, hard (LP gap 28.0 %) | 4.2 % | 3.8 % |
| Bundle iterations, hard | 35 | 37 |
| Time to first bound, hard | 2.0 s | 3.5 s |
| Converged (bundle stopping test), hard | 3/3 | 1/3 |
| Bound term $B$ / time loss $D$, hard | 0.958 / 0.019 | 0.962 / 0.040 |

The next table gives the mean Dual AUC of each search policy over the six instances:

| Expert | Random init | LLM init | Random–Random | Random–BO | LLM–BO | LLM–LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 0.9417 | 0.5472 | 0.9419 | 0.8411 | 0.6653 | 0.9420 | 0.9420 |

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the Expert Dual AUC.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| Expert | AutoLR | hMETIS |
|:-:|:-:|:-:|
| <img src="figures/incidence_expert.png" width="240" alt="Expert incidence"> | <img src="figures/incidence_autolr.png" width="240" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="240" alt="hMETIS incidence"> |
| 216 relaxed rows and 15 blocks. Dual AUC 0.954 | 264 relaxed rows and 7 blocks. Dual AUC 0.953 | 75 relaxed rows and 6 blocks. Dual AUC 0.118 |

### Primal heuristics (Phase 3)

These results use the AutoLR relaxation. Each method gets one 30 s call on the hard instances, and the table gives the % gap to the 120 s Gurobi incumbent:

| LR-aware repair / final | LR-blind repair / final | FJ+$`\bar x`$-RINS | $\bar x$-RINS/RENS |
|:-:|:-:|:-:|:-:|
| 27.79 / 3.87 | >100 / 10.02¹ | fail | 0.40 / **0.40** |

¹ Mean of eight of the nine calls: on one hard instance, one LR-blind program returned a solution that the verifier rejected.

The generated programs serve demand within the capacity, emission and lot limits by a Wagner–Whitin DP or a backward greedy, followed by lot moves. The LR-aware programs price the DP by $\lambda$ and order the items by $\bar x$ or weight the setups by the iterates. The LR-blind programs relax a subset of the expert rows, run their own subgradient method and enumerate the machine purchases.

The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|---|
| Medium | 15 items, 12 periods, 6 machines (J15, T12, M6) | `P04_J15T12M6_low_low_high_low_low_low_1.npz`, `P04_J15T12M6_low_low_high_low_low_low_2.npz`, `P04_J15T12M6_low_low_high_low_low_low_3.npz` | 1.33–1.99 |
| Hard | 30 items, 24 periods, 12 machines (J30, T24, M12) | `P04_J30T24M12_low_low_high_low_low_low_1.npz`, `P04_J30T24M12_low_low_high_low_low_low_2.npz`, `P04_J30T24M12_low_low_high_low_low_low_3.npz` | 4.43–4.78 |

Gaps are the range over the three instances of a 120 s Gurobi run on all cores, as reported in the paper.

### Generator

These notes summarize `generator/p04.py` and `generator/generate_p04.py`.

- **Data rules from the source paper.** The source paper's computational section gives the data rules. It tests two sizes, J30T24M12 and J35T20M15, with six low/high settings: setup time `st`, setup cost `sc`, production emission `pe`, setup emission `se`, time capacity `ca` and emission capacity `em`.
- **Any size.** `generate_instance()` accepts any `J{items}T{periods}M{machines}` size and applies the same rules.
  - Each item can be made on 1 to 5 random machines, so at least 5 machines are needed, and the variable count varies between random instances of the same size.
  - Two machines are purchasable.
- **Levels.** The levels were defined with Gurobi defaults on the generation machine:
  - *Hard*: MIP gap ≥ 3 % at 120 s.
  - *Medium*: MIP gap ≥ 1 % at 60 s and < 3 % at 120 s.

  Both levels use the paper setting `low/low/high/low/low/low` (only production emission is high), which is the suffix of the file names. Hard uses the paper size J30T24M12 and medium uses J15T12M6 (`LEVELS` in `generate_p04.py`). The instances of a level differ only in their random draws.

The shipped npz files are the paper's instances and the reference for all results. To generate new instances of the same distribution, run from the repository root:

```bash
python benchmarks/validation/P04_green_lot_sizing/generator/generate_p04.py --level medium --seeds <your seeds>        # or: --level hard medium
```

- **Paths.** The script resolves its paths from its own location, so it can be run from any directory (for example `cd generator && python generate_p04.py --level medium --seeds 1001 1002 1003`). It finds `instance_io` in `benchmarks/common/` by itself, so no import-path setup is needed.
- **Requirements.** `numpy` and `gurobipy`, which the generator modules import when they load, and a Gurobi license for the solves (`--verify`).
- **Output location.** Files are written to `generated/<level>/` in this benchmark folder, one per seed, named `..._s<seed>.npz`; `--out-dir DIR` writes to `DIR/<level>/` instead. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.
- **Options.**
  - `--seeds`: random seeds of the new instances, one file per level and seed (required).
  - `--verify`: re-solves each instance with Gurobi (about 2 min per instance).
  - `--force`: overwrites existing files.
  - `--dry-run`: only prints file names.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata (id, name, split, sense, source, number of families, expert and AutoLR family keys, instance lists). |
| `model.jl` | `load_P04_npz` (npz loader) and `build_P04_model` (JuMP builder returning `(model, groups)`), registered as `"P04"`. |
| `expert_relaxation.json` | The published relaxation, with location in the source paper, reasons, decomposition effect and noted ambiguities. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is `{"strategy": "expert"}`, the published one in `expert_relaxation.json`. `instance_path` (the first medium instance) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run it from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/validation/P04_green_lot_sizing/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `generator/p04.py` | Data rules (`generate_instance`) and a Gurobi reference model. |
| `generator/generate_p04.py` | Command-line script that writes the npz files. |
| `instances/medium/`, `instances/hard/` | Three npz instances each. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/{lr,blind}/r1.jl`–`r3.jl` | The generated Phase 3 programs of the LR-aware and LR-blind agent, one per generation. |
