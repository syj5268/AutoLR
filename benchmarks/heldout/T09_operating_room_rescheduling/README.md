# T09 · Adaptive rescheduling of patients in operating-room blocks

After a disruption such as the arrival of non-elective patients, an operating theatre reassigns and resequences its patients in the blocks of its operating rooms and its shared post-anesthesia care unit (PACU), trading off cancellations, delays of electives, overtime, surgeon idle time and the start of non-elective surgeries.

| | |
|---|---|
| Set | Held-out (no published LR relaxation) |
| Source | Kamran, M. A., Karimi, B., Dellaert, N. (2020). A column-generation-heuristic-based Benders' decomposition for solving adaptive allocation scheduling of patients in operating rooms. *Computers & Industrial Engineering* 148:106698. [doi:10.1016/j.cie.2020.106698](https://doi.org/10.1016/j.cie.2020.106698) |
| Sense | minimization |
| Constraint families | $m=22$; search space: $\lvert\mathcal Z\rvert$ = 3,096,513 relaxations of at most $k_{\max} = 12$ families |
| AutoLR relaxation | `c7`: the big-M sequence of consecutive positions within a block |

## Formulation

The adaptive allocation scheduling problem (AASP) of Sect. 2.2 of the source paper. Equation tags are the source paper's numbers, which are also the family keys in `model.jl`.

### Sets and parameters
- $\mathcal P$, $\mathcal I$: elective and non-elective patients, $\mathcal Q=\mathcal P\cup\mathcal I$; $\mathcal B$: blocks; $\mathcal R$: operating rooms with blocks $\mathcal B^R_r$; $\mathcal S$: surgeons; $\mathcal K=\lbrace 1,\dots,\lvert\mathcal K\rvert\rbrace$: positions in each block.
- $\mathcal Q_b$: patients permitted in block $b$; $S^P_p$: surgeon of elective $p$; $\mathcal P_s=\lbrace p\in\mathcal P\mid S^P_p=s\rbrace$; $\Pi=\lbrace(p,p')\in\mathcal P^2\mid p\ne p',\ S^P_p=S^P_{p'}\rbrace$: ordered pairs of electives sharing a surgeon.
- $U_q$: priority; $T^{\mathrm{Pre}}_q,T^O_q,T^{\mathrm{Post}}_q,T^{\mathrm{PACU}}_q,T^{\mathrm{Cl}}_q$: pre-operation, surgical, post-operation, PACU and cleaning durations; $D_q=T^{\mathrm{Pre}}_q+T^O_q+T^{\mathrm{Post}}_q+T^{\mathrm{Cl}}_q$: room occupation; $T^S_p$: surgeon rest time; $S^{\mathrm{old}}_p$: start of elective $p$ before the disruption.
- $S^B_b,E^B_b,O^{\max}_b$: regular start, end and overtime limit of block $b$; $E^R_r,O^{\max}_r$: of room $r$; $E^{\mathrm{PACU}},O^{\max,\mathrm{PACU}}$: of the PACU.
- $m_1,\dots,m_5$: objective weights; $M$: big-M constant.

### Decision variables
- $x_{qbk}\in\lbrace 0,1\rbrace$: patient $q$ is assigned to position $k$ of block $b$; $z_{pp'}\in\lbrace 0,1\rbrace$ for $(p,p')\in\Pi$: elective $p$ is operated before $p'$.
- Nonnegative continuous: surgery start $s_q$ and PACU completion $c^{\mathrm{PACU}}_q$ of patient $q$; delay $g_p$ of elective $p$; start $s^S_s$, end $e^S_s$ and idle time $i_s$ of surgeon $s$; completion $c^B_b$ and overtime $o^B_b$ of block $b$; completion $c^R_r$ and overtime $o^R_r$ of room $r$; PACU overtime $o^{\mathrm{PACU}}$.

### MILP
Write $X_q=\sum_{b\in\mathcal B}\sum_{k\in\mathcal K}x_{qbk}$ (patient $q$ is scheduled) and $X_{qb}=\sum_{k\in\mathcal K}x_{qbk}$.

$$\min\ m_1\sum_{q\in\mathcal Q}U_q(1-X_q)+m_2\sum_{p\in\mathcal P}U_pg_p+m_3\sum_{b\in\mathcal B}o^B_b+m_4\sum_{s\in\mathcal S}i_s+m_5\sum_{q\in\mathcal I}U_qs_q \qquad \text{(1)}$$

$$X_{qb}\le 1 \quad \forall b\in\mathcal B,\ q\in\mathcal Q_b;\qquad X_q\le 1 \quad \forall q\in\mathcal Q \qquad \text{(2)}$$

$$X_{qb}=0 \qquad \forall b\in\mathcal B,\ q\in\mathcal Q\setminus\mathcal Q_b \qquad \text{(3)}$$

$$\sum_{q\in\mathcal Q_b}x_{qbk}\le 1 \qquad \forall b\in\mathcal B,\ k\in\mathcal K \qquad \text{(4)}$$

$$\sum_{q\in\mathcal Q_b}x_{qbk}\ge\sum_{q\in\mathcal Q_b}x_{qb,k+1} \qquad \forall b\in\mathcal B,\ k\lt\lvert\mathcal K\rvert \qquad \text{(5)}$$

$$s_q\ge S^B_bX_{qb} \qquad \forall b\in\mathcal B,\ q\in\mathcal Q_b \qquad \text{(6)}$$

$$s_{q'}\ge s_q+D_q-M(2-x_{qbk}-x_{q'b,k+1}) \qquad \forall b\in\mathcal B,\ q,q'\in\mathcal Q_b,\ q\ne q',\ k\lt\lvert\mathcal K\rvert \qquad \text{(7)}$$

$$s_{p'}+T^{\mathrm{Pre}}_{p'}+M(2-X_{pb}-X_{p'b'})\ge s_p+T^{\mathrm{Pre}}_p+T^O_p+T^S_p-M(1-z_{pp'}) \qquad \forall(p,p')\in\Pi,\ b,b'\in\mathcal B,\ b\ne b' \qquad \text{(8)}$$

$$s_p+T^{\mathrm{Pre}}_p+M(2-X_{pb}-X_{p'b'})\ge s_{p'}+T^{\mathrm{Pre}}_{p'}+T^O_{p'}+T^S_{p'}-Mz_{pp'} \qquad \forall(p,p')\in\Pi,\ b,b'\in\mathcal B,\ b\ne b' \qquad \text{(9)}$$

$$s_q\le\sum_{b\in\mathcal B}\sum_{k\in\mathcal K}(E^B_b-D_q)x_{qbk} \qquad \forall q\in\mathcal Q \qquad \text{(10)}$$

$$g_p\ge s_p-S^{\mathrm{old}}_pX_p \qquad \forall p\in\mathcal P \qquad \text{(11)}$$

$$s^S_s\le s_p+T^{\mathrm{Pre}}_p+M(1-X_p),\qquad e^S_s\ge s_p+(T^{\mathrm{Pre}}_p+T^O_p)X_p \qquad \forall s\in\mathcal S,\ p\in\mathcal P_s \qquad \text{(12, 13)}$$

$$i_s\ge e^S_s-s^S_s-\sum_{p\in\mathcal P_s}\sum_{b\in\mathcal B}\sum_{k\in\mathcal K}(T^S_p+T^O_p)x_{pbk} \qquad \forall s\in\mathcal S \qquad \text{(14)}$$

$$c^B_b\ge s_q+D_qx_{qbk} \qquad \forall b\in\mathcal B,\ q\in\mathcal Q_b,\ k\in\mathcal K \qquad \text{(15)}$$

$$o^B_b\ge c^B_b-E^B_b,\qquad o^B_b\le O^{\max}_b \qquad \forall b\in\mathcal B \qquad \text{(16, 17)}$$

$$c^R_r\ge s_q+D_qx_{qbk} \qquad \forall r\in\mathcal R,\ b\in\mathcal B^R_r,\ q\in\mathcal Q_b,\ k\in\mathcal K \qquad \text{(18)}$$

$$o^R_r\ge c^R_r-E^R_r,\qquad o^R_r\le O^{\max}_r \qquad \forall r\in\mathcal R \qquad \text{(19, 20)}$$

$$c^{\mathrm{PACU}}_q\ge s_q+(T^{\mathrm{Pre}}_q+T^O_q+T^{\mathrm{Post}}_q+T^{\mathrm{PACU}}_q)X_q,\qquad o^{\mathrm{PACU}}\ge c^{\mathrm{PACU}}_q-E^{\mathrm{PACU}} \qquad \forall q\in\mathcal Q \qquad \text{(21, 22)}$$

$$o^{\mathrm{PACU}}\le O^{\max,\mathrm{PACU}} \qquad \text{(23)}$$

$$x_{qbk},z_{pp'}\in\lbrace 0,1\rbrace,\qquad s_q,c^{\mathrm{PACU}}_q,g_p,s^S_s,e^S_s,i_s,c^B_b,o^B_b,c^R_r,o^R_r,o^{\mathrm{PACU}}\ge 0 \qquad \text{(24, 25)}$$

Family (2) adds to the source paper's per-block rows the row $X_q\le 1$ per patient, which the source paper states in its text, so that a patient permitted in several blocks is scheduled at most once. The source paper writes (22) as $o^{\mathrm{PACU}}\ge\max(0,c^{\mathrm{PACU}}_q-E^{\mathrm{PACU}})$, which is the same together with $o^{\mathrm{PACU}}\ge 0$.

## Constraint families

| Key in `model.jl` | Equation | Role | AutoLR | hMETIS (hard) |
|---|---|---|:-:|:-:|
| `c2` | (2) | at most one position per block and overall (links blocks) | | |
| `c3` | (3) | patient not permitted in block $b$ | | |
| `c4` | (4) | at most one patient per position | | 0.50 |
| `c5` | (5) | positions are filled in order | | 0.50 |
| `c6` | (6) | start not before the block start | | |
| `c7` | (7) | big-M sequence within a block | ✓ | 0.15 |
| `c8` | (8) | same-surgeon electives in different blocks, $z=1$ (links blocks) | | |
| `c9` | (9) | same-surgeon electives in different blocks, $z=0$ (links blocks) | | |
| `c10` | (10) | finish within the regular block end | | |
| `c11` | (11) | delay of an elective with respect to $S^{\mathrm{old}}$ | | |
| `c12` | (12) | surgeon start, big-M (links blocks) | | |
| `c13` | (13) | surgeon end (links blocks) | | |
| `c14` | (14) | surgeon idle time (links blocks) | | |
| `c15` | (15) | block completion time | | 0.11 |
| `c16` | (16) | block overtime | | |
| `c17` | (17) | block overtime limit | | |
| `c18` | (18) | room completion time (links blocks) | | 0.32 |
| `c19` | (19) | room overtime | | |
| `c20` | (20) | room overtime limit | | |
| `c21` | (21) | PACU completion time of a patient (links blocks) | | 0.35 |
| `c22` | (22) | PACU overtime | | 0.14 |
| `c23` | (23) | PACU overtime limit | | |

The paper's appendix labels these families C2–C23 after the equations. hMETIS (hard) gives the mean share of rows dualized by the hMETIS partition on the hard instances. Besides the families marked as linking, the start $s_q$ and delay $g_p$ are defined per patient rather than per block and enter the rows of every block the patient may join.

## Relaxations

### AutoLR
AutoLR dualizes `c7`, with which six of the nine LLM–LLM runs on the medium instances end (a majority); the final relaxations of the nine runs score within 0.002 of each other on each medium instance. The retained subproblem is one block with every variable.

### Structure-only baseline (hMETIS)
The fixed reference is the minimum-border hMETIS partition (Bergner et al., 2015, *Math. Program.* 149:391–424), which may dualize individual rows of a family. It relaxes half of the rows of `c4` and `c5` and parts of `c7`, `c15`, `c18`, `c21` and `c22`, which keeps most of the sequence and leaves a largest block of 54–57% of the variables. Its first subproblem does not finish within 120 s on any instance.

## Analysis

The paper's appendix discusses these results.

Dual AUC averages, over the 120 s LR budget, the ratio of the best Lagrangian bound found so far to the reference value (the 120 s Gurobi incumbent). The ratio counts as 0 before the first bound and while that bound is negative ([definition](../../../docs/outputs.md#dual-auc)).

| Metric | hMETIS | AutoLR |
|---|--:|--:|
| Dualized rows, medium (%) | 11.2 | 50.4 |
| Blocks, medium | 2 | 1 |
| Bound gap, medium (%; LP 93.5) | — | **93.5** |
| Dual AUC, medium | 0.000 | **0.064** |
| Dual AUC, hard | 0.000 | **0.157** |
| First bound, hard (s) | >120 | **1.4** |
| Bound gap, hard (%; LP 84.1) | — | **84.1** |
| Bundle iterations / converged, hard | 0 / 0 of 3 | 2 / 3 of 3 |

Bound gaps are against the 120 s Gurobi incumbent; — means no finite bound within the budget.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best | Largest block |
|---|---|--:|--:|--:|--:|--:|
| AutoLR | Medium | 0.055–0.070 | 1.4 | 0.056–0.071 | 0.056–0.071 | 100% |
| | Hard | 0.150–0.166 | 1.4 | 0.152–0.167 | 0.152–0.167 | 100% |
| | Hard, own runs | 0.150–0.166 | 1.4–1.6 | 0.152–0.167 | 0.152–0.167 | 85–100% |
| hMETIS | Medium | 0.000 | >120 | 0.094–0.435 | — | 55–57% |
| | Hard | 0.000 | >120 | 0.152–0.167 | — | 54–56% |
| Block reformulation† | Medium | 0.735–0.874 | 2.7 | 0.592–0.860 | 0.769–0.902 | 14% |
| | Hard | 0.805–0.834 | 4.0–4.2 | 0.669–0.824 | 0.856–0.888 | 13% |
| LP | Medium / hard | | | | 0.056–0.071 / 0.152–0.167 | |
| Gurobi, 2 s | Medium / hard | | | | 0.056–0.307 / 0.152–0.167 | |
| Gurobi, 120 s | Medium / hard | | | | 0.943–1.000 / 0.167–0.751 | |

Ranges over the instances; bounds are divided by the reference value. "Own runs" are the final relaxations of the nine LLM–LLM runs on the hard instances themselves; the other AutoLR rows use the medium-selected relaxation. A dash marks a first bound after the budget, which Dual AUC counts as 0. †Reformulation with start times and delays per block, outside the AutoLR search space, one run per instance.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|--:|--:|--:|:-:|:-:|:-:|:-:|
| Random–Random | 0.049 | 0.078 | +0.029 | 2 | 1 | 1/17 | 7 (7–7) |
| Random–BO | 0.049 | **0.118** | **+0.068** | **6** | 1 | **5/17** | 6 (2–13) |
| LLM–BO | **0.110** | 0.111 | +0.000 | **6** | **6** | 0/12 | — |
| LLM–LLM | **0.110** | 0.110 | +0.000 | **6** | **6** | 0/12 | — |

"Pool best" and "Final" are the best Dual AUC in the initial pool and at the end of the run, averaged over the 18 runs (three replicates on each of the six instances); "Gain" is their difference. "Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 2,370 relaxed rows and 1 block; Dual AUC 0.055 | 536 relaxed rows and 2 blocks; Dual AUC 0.000 |

### Primal heuristics (Phase 3)

On the hard instances, one 30 s call of the generated programs reaches a mean final gap to the 120 s Gurobi incumbent of −0.24% (LR-aware) and −1.31% (LR-blind), that is, better than the incumbent, after repair gaps above 100% and of 11.64%; FJ+$`\bar x`$-RINS stays above 100% and $\bar x$-RINS/RENS finds no feasible solution. The programs use a list-scheduling decoder with surgeon-span right shifts and improve by tabu search, iterated local search or LNS with insert, swap and relocate moves; the LR-aware ones take block and position from $x(\lambda)$, roundings of $\bar x$ and the iterate consensus. The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 20 electives | `T09_20_3_1.npz`, `T09_20_3_2.npz`, `T09_20_3_3.npz` | 0.00–5.71 |
| Hard | 24 electives | `T09_24_3_1.npz`, `T09_24_3_2.npz`, `T09_24_3_3.npz` | 24.88–83.25 |

Both levels have 3 non-electives, 2 operating rooms with 4 blocks, 6 surgeons and 6 positions per block. File names are `T09_{P}_{I}`, followed by the instance number. Gaps are the paper's 120 s Gurobi runs on all cores.

### Generator

`generator/t09.py` follows the instance setting of Sect. 4.1 of the source paper: two blocks per room of 300 min each, block and PACU overtime limits of 60 min, priorities $U[1,3]$ for electives and $U[5,6]$ for non-electives, triangular surgery durations on $[25,75]$ with specialty-dependent modes, $T^{\mathrm{Pre}}\sim U[8,10]$, $T^{\mathrm{Cl}}=10$, $T^{\mathrm{PACU}}=0.15T^O$, $T^{\mathrm{Post}}=0.1T^O$, $T^S=\max(T^{\mathrm{Cl}},0.05T^O)$, non-electives permitted in every block, and weights $m=(50,3,2,2,1)$. Not given in the paper and assumed: the block times (morning $[0,300]$, afternoon $[360,660]$), the assignment of specialties to blocks and of surgeons to electives, $\lvert\mathcal K\rvert=6$, $M=2000$, room and PACU end times of 660 with room overtime limit 60, the duration modes, and extra permitted blocks. Following the paper, $S^{\mathrm{old}}$ comes from solving each instance without its non-elective patients (in `t09.py`, the same model without the $m_2$ term, with Gurobi and a 60 s limit). The hard preliminary solves stop at 60 s, so $S^{\mathrm{old}}$ is the incumbent at that point, and a machine with a different core count can produce a different $S^{\mathrm{old}}$; the shipped NPZ files are the reference. The levels differ in the number of electives (`LEVELS` in `generate_t09.py`), and the instances of a level differ only in their random draws. The levels follow the Gurobi gap: hard means a gap of at least 3% at 120 s; medium means at least 1% at 60 s and below 3% at 120 s.

The shipped NPZ files are the paper's instances. To generate new instances of the same distribution (requires `numpy`, `gurobipy` and a Gurobi license, since Gurobi also computes $S^{\mathrm{old}}$; run from the repository root):

```bash
python benchmarks/heldout/T09_operating_room_rescheduling/generator/generate_t09.py --level medium hard --seeds <your seeds>
```

The script resolves its paths from its own location, so it can be run from any directory and needs no import-path setup. It writes one file per level and seed to `generated/{medium,hard}/` in this benchmark folder (`--out-dir DIR`: to `DIR/{medium,hard}/`), named `T09_{P}_{I}_s<seed>.npz`, and keeps existing files unless `--force` is given; `--verify` re-checks the gap criteria with Gurobi (2–3 min per instance including the preliminary solve), and `--dry-run` prints the file names only. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, number of families, AutoLR relaxation, instance lists. |
| `model.jl` | `load_T09_npz` and `build_T09_model`; returns the JuMP model and the `groups` dict of the 22 families. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c7"]}}`. `instance_path` (`instances/medium/T09_20_3_1.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T09_operating_room_rescheduling/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t09.py` (instance generator), `generate_t09.py` (level driver). |
| `instances/{medium,hard}/` | Three NPZ instances per level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/` | Generated Phase 3 programs: `lr/r1.jl`–`r3.jl` (LR-aware agent), `blind/r1.jl`–`r3.jl` (LR-blind agent), one per generation. |
