# T07 · Integrated patient-to-room and nurse-to-patient assignment

A hospital ward assigns its patients to rooms in every early shift and to nurses in every shift of a $D$-day period, trading off transfers, patient inconvenience, continuity of care, nurse workload and walking distance.

| | |
|---|---|
| Set | Held-out (no published LR relaxation) |
| Source | Brandt, T., Klein, T. L., Reuter-Oppermann, M., Schäfer, F., Thielen, C., van de Vrugt, M., Viana, J. (2025). Integrated patient-to-room and nurse-to-patient assignment in hospital wards. *OR Spectrum* 48(3):891–934. [doi:10.1007/s00291-024-00800-z](https://doi.org/10.1007/s00291-024-00800-z) |
| Sense | minimization |
| Constraint families | $m=19$; search space: $\lvert\mathcal Z\rvert$ = 354,521 relaxations of at most $k_{\max} = 10$ families |
| AutoLR relaxation | `c26`: the nurse–room indicator, the only link between the room assignment and the nurse assignment |

## Formulation

The IPRNPA model of Sect. 4 of the source paper. Equation tags are the source paper's numbers, which are also the family keys in `model.jl`.

### Sets and parameters
- Shifts $\mathcal S=\lbrace 1,\dots,S\rbrace$ with $S=3D$; day $d$ has the early, late and night shifts $3d-2$, $3d-1$, $3d$. $\mathcal S^{\mathrm E}$ and $\mathcal S^{\mathrm N}$ collect the early and night shifts, and $e(s)$ is the early shift of the day of $s$.
- $\mathcal R$: rooms; $\mathcal A$: nursing stations; $\mathcal N$: nurses; $\mathcal P=\mathcal P^{\mathrm F}\cup\mathcal P^{\mathrm M}$: female and male patients.
- Patient $p$ stays in the shifts $\mathcal S_p=\lbrace s\mid a_p\le s\le d_p\rbrace$, with $a_p=0$ for a patient already on the ward, and $\mathcal S^{\mathrm E}_p=\mathcal S_p\cap\mathcal S^{\mathrm E}$.
- Room $r$ has $b_r$ beds and equipment $E_r$. Patient $p$ needs equipment $E_{ps}$ in early shift $s$, has age group $g_p$, occupied room $r^0_p$ if $a_p=0$, and had the nurses $\mathcal N^0_p$ in the previous period.
- Nurse $n$ works the shifts $\mathcal S(n)$ with skill level $\kappa_n$ and maximum workload $L_{ns}$; patient $p$ requires skill level $\sigma_{ps}$ and causes workload $\ell_{ps}$; $\rho_{ns}=\sum_{p:\ s\in\mathcal S_p}(\ell_{ps}/L_{ns})x_{pns}$ is the relative workload of nurse $n$ in shift $s$.
- $\delta_{rr'}$, $\delta_{ar}$: walking distances between rooms and from station $a$ to room $r$; $\pi^{\circ}_s$, $\pi^{\star}_s$: weights of the circular and star-like walking pattern; $\omega_1,\dots,\omega_9$: objective weights.

### Decision variables
- Rooms: $`y_{prs}\in\lbrace 0,1\rbrace`$, patient $p$ in room $r$ in early shift $`s\in\mathcal S^{\mathrm E}_p`$; $`f_{rs},m_{rs}\in\lbrace 0,1\rbrace`$, room $r$ holds a female or a male patient; $`v^{\mathrm G}_{rs}\in\lbrace 0,1\rbrace`$, mixed-gender room; $`t_{ps}\in\lbrace 0,1\rbrace`$, transfer after shift $s\in(\lbrace 0\rbrace\cup\mathcal S^{\mathrm N})\setminus\lbrace S\rbrace$ with $`a_p\le s\lt d_p`$; $`g^{\max}_{rs},g^{\min}_{rs}\ge 0`$, largest and smallest age group in room $r$.
- Nurses: $`x_{pns}\in\lbrace 0,1\rbrace`$ for $`s\in\mathcal S(n)\cap\mathcal S_p`$, nurse $n$ cares for patient $p$ in shift $s$; $`u_{pn}\in\lbrace 0,1\rbrace`$, it does so at least once; $`v^{\mathrm K}_{ps}\in\lbrace 0,1\rbrace`$ for $`s\in\mathcal S_p\setminus\mathcal S^{\mathrm N}`$ with $`\sigma_{ps}\ge 1`$, unmet skill requirement; $`v^{\mathrm L}_{ns},v^{\mathrm F}_{nn's},v^{\mathrm F}_{nn'}\ge 0`$, excess workload and unfairness within a shift and over the period.
- Walking: $z_{nrs},q_{nrr's}\in\lbrace 0,1\rbrace$ for $s\in\mathcal S(n)$, nurse $n$ has patients in room $r$, and in both rooms $r$ and $r'$; $w_{ns}\ge 0$, its walking distance.

### MILP
Sums without explicit ranges run over the indices on which a variable is defined.

$$\min\ \omega_1\sum_{(p,s)}t_{ps}+\omega_2\sum_{r\in\mathcal R}\sum_{s\in\mathcal S^{\mathrm E}}(g^{\max}_{rs}-g^{\min}_{rs})+\omega_3\sum_{r\in\mathcal R}\sum_{s\in\mathcal S^{\mathrm E}}v^{\mathrm G}_{rs}+\omega_4\sum_{p\in\mathcal P}\sum_{s\in\mathcal S^{\mathrm E}_p}\sum_{r:\ E_{ps}\not\subseteq E_r}y_{prs} \qquad \text{(1-4)}$$

$$+\ \omega_5\sum_{p\in\mathcal P}\sum_{n\in\mathcal N\setminus\mathcal N^0_p}u_{pn}+\omega_6\sum_{(p,s)}v^{\mathrm K}_{ps}+\omega_7\Bigl(\sum_{(n,s)}v^{\mathrm L}_{ns}+\sum_{(n,n',s)}v^{\mathrm F}_{nn's}+\sum_{n,n'}v^{\mathrm F}_{nn'}\Bigr)+\omega_8\sum_{(n,r,s)}z_{nrs}+\omega_9\sum_{(n,s)}w_{ns} \qquad \text{(5-9)}$$

$$\sum_{r\in\mathcal R}y_{prs}=1 \qquad \forall p\in\mathcal P,\ s\in\mathcal S^{\mathrm E}_p \qquad \text{(10)}$$

$$\sum_{p\in\mathcal P:\ s\in\mathcal S_p}y_{prs}\le b_r \qquad \forall r\in\mathcal R,\ s\in\mathcal S^{\mathrm E} \qquad \text{(11)}$$

$$y_{prs}\le f_{rs}\ \ (p\in\mathcal P^{\mathrm F}),\qquad y_{prs}\le m_{rs}\ \ (p\in\mathcal P^{\mathrm M}) \qquad \forall r\in\mathcal R,\ s\in\mathcal S^{\mathrm E}_p \qquad \text{(12)}$$

$$f_{rs}+m_{rs}\le 1+v^{\mathrm G}_{rs} \qquad \forall r\in\mathcal R,\ s\in\mathcal S^{\mathrm E} \qquad \text{(13)}$$

$$y_{pr,s+1}-y_{pr,s-2}\le t_{ps} \qquad \forall p\in\mathcal P,\ r\in\mathcal R,\ s\in\mathcal S^{\mathrm N}\setminus\lbrace S\rbrace:\ a_p\le s\le d_p-1 \qquad \text{(14)}$$

$$y_{pr1}\le t_{p0} \qquad \forall p\in\mathcal P:\ a_p=0,\ r\in\mathcal R\setminus\lbrace r^0_p\rbrace \qquad \text{(15)}$$

$$g^{\max}_{rs}\ge g_py_{prs},\qquad g^{\min}_{rs}\le g_p+12(1-y_{prs}) \qquad \forall p\in\mathcal P,\ r\in\mathcal R,\ s\in\mathcal S^{\mathrm E}_p \qquad \text{(16, 17)}$$

$$g^{\min}_{rs}\le 12\sum_{p\in\mathcal P:\ s\in\mathcal S_p}y_{prs},\qquad g^{\min}_{rs}\le g^{\max}_{rs} \qquad \forall r\in\mathcal R,\ s\in\mathcal S^{\mathrm E} \qquad \text{(18, 19)}$$

$$\sum_{n\in\mathcal N:\ s\in\mathcal S(n)}x_{pns}=1 \qquad \forall p\in\mathcal P,\ s\in\mathcal S_p \qquad \text{(20)}$$

$$\sum_{n\in\mathcal N:\ s\in\mathcal S(n),\ \kappa_n\ge\sigma_{ps}}x_{pns}=1-v^{\mathrm K}_{ps} \qquad \forall p\in\mathcal P,\ s\in\mathcal S_p\setminus\mathcal S^{\mathrm N}:\ \sigma_{ps}\ge 1 \qquad \text{(21)}$$

$$x_{pns}\le u_{pn}\ \ (s\in\mathcal S(n)\cap\mathcal S_p),\qquad u_{pn}=1\ \ (n\in\mathcal N^0_p),\qquad u_{pn}\le\sum_{s\in\mathcal S(n)\cap\mathcal S_p}x_{pns}\ \ (n\in\mathcal N\setminus\mathcal N^0_p) \qquad \text{(22)}$$

$$\sum_{p\in\mathcal P:\ s\in\mathcal S_p}\ell_{ps}x_{pns}\le L_{ns}+v^{\mathrm L}_{ns} \qquad \forall n\in\mathcal N,\ s\in\mathcal S(n) \qquad \text{(23)}$$

$$\rho_{ns}\le\rho_{n's}+v^{\mathrm F}_{nn's} \qquad \forall n,n'\in\mathcal N,\ s\in\mathcal S(n)\cap\mathcal S(n') \qquad \text{(24)}$$

$$\sum_{s\in\mathcal S(n)}\rho_{ns}\le\sum_{s\in\mathcal S(n')}\rho_{n's}+v^{\mathrm F}_{nn'} \qquad \forall n,n'\in\mathcal N \qquad \text{(25)}$$

$$z_{nrs}\ge x_{pns}+y_{pr,e(s)}-1 \qquad \forall p\in\mathcal P,\ n\in\mathcal N,\ r\in\mathcal R,\ s\in\mathcal S(n)\cap\mathcal S_p \qquad \text{(26)}$$

$$q_{nrr's}\ge z_{nrs}+z_{nr's}-1 \qquad \forall n\in\mathcal N,\ r,r'\in\mathcal R,\ s\in\mathcal S(n) \qquad \text{(27)}$$

$$w_{ns}=\frac{\pi^{\circ}_s}{2}\sum_{r\in\mathcal R}\sum_{r'\in\mathcal R\setminus\lbrace r\rbrace}\delta_{rr'}q_{nrr's}+\pi^{\star}_s\sum_{a\in\mathcal A}\sum_{r\in\mathcal R}\delta_{ar}z_{nrs} \qquad \forall n\in\mathcal N,\ s\in\mathcal S(n) \qquad \text{(28)}$$

Constraint (26) merges the source's three versions for early, late and night shifts, since a patient keeps the room of the day's early shift.

## Constraint families

The paper's appendix numbers the families C1–C19 in the order below; this README uses the `model.jl` keys.

| Key in `model.jl` | Equation | Appendix label | Role | AutoLR | hMETIS (hard) |
|---|---|---|---|:-:|:-:|
| `c10` | (10) | C1 | each patient in one room per early shift | | |
| `c11` | (11) | C2 | room capacity | | |
| `c12` | (12) | C3 | gender of the patients in a room | | |
| `c13` | (13) | C4 | gender mixing | | |
| `c14` | (14) | C5 | transfer between days (links days) | | 0.04 |
| `c15` | (15) | C6 | transfer from the previous period's room | | |
| `c16` | (16) | C7 | maximum age group in a room | | |
| `c17` | (17) | C8 | minimum age group in a room (big-M 12) | | |
| `c18` | (18) | C9 | minimum age group of an empty room | | |
| `c19` | (19) | C10 | $g^{\min}\le g^{\max}$ | | |
| `c20` | (20) | C11 | each patient to one nurse per shift | | |
| `c21` | (21) | C12 | nurse skill requirement | | |
| `c22` | (22) | C13 | continuity of care (links days) | | 0.03 |
| `c23` | (23) | C14 | maximum workload per shift | | |
| `c24` | (24) | C15 | workload fairness within a shift | | |
| `c25` | (25) | C16 | workload fairness over the period (links days) | | 0.88 |
| `c26` | (26) | C17 | nurse in room: the only link between $y$ and $x$ | ✓ | |
| `c27` | (27) | C18 | nurse visits both rooms $r$ and $r'$ | | |
| `c28` | (28) | C19 | walking distance | | |

hMETIS (hard) gives the mean share of rows dualized by the hMETIS partition on the hard instances.

## Relaxations

### AutoLR
AutoLR dualizes `c26`, with which six of the nine LLM–LLM runs on the medium instances end (a majority). It cuts the only link between the room assignment $y$ and the nurse assignment $x$ and leaves a nurse block with all $x$ and $u$ over the whole period, 28–30% of the variables (114.3 blocks on average on the medium instances).

### Structure-only baseline (hMETIS)
The fixed reference is the minimum-border hMETIS partition (Bergner et al., 2015, *Math. Program.* 149:391–424), which may dualize individual rows of a family. It relaxes 56 of the 64 rows of `c25` and the rows of `c14` and `c22` that cross a few day boundaries, which cuts the period into two or three spans of several days. Each span keeps the rooms and nurses of its days together; the largest holds 41–53% of the variables, eight of the 14 days on the hard instances.

## Analysis

The paper's appendix discusses these results.

Dual AUC averages, over the 120 s LR budget, the ratio of the best Lagrangian bound found so far to the reference value (the 120 s Gurobi incumbent). The ratio counts as 0 before the first bound and while that bound is negative ([definition](../../../docs/outputs.md#dual-auc)).

| Metric | hMETIS | AutoLR |
|---|--:|--:|
| Dualized rows, medium (%) | 3.7 | 30.7 |
| Blocks, medium | 74 | 114.3 |
| Bound gap, medium (%; LP 42.7) | **1.3** | 36.4 |
| Dual AUC, medium | **0.832** | 0.612 |
| Dual AUC, hard | 0.000 | **0.463** |
| First bound, hard (s) | >120 | **4.8** |
| Bound gap, hard (%; LP 49.7) | — | **49.2** |
| Bundle iterations / converged, hard | 0 / 0 of 3 | 6 / 0 of 3 |

Bound gaps are against the 120 s Gurobi incumbent; — means no finite bound within the budget.

| Relaxation | Level | Dual AUC | First bound time (s) | First bound value | Best | Largest block |
|---|---|--:|--:|--:|--:|--:|
| AutoLR (room–nurse split) | Medium | 0.601–0.633 | 1.8–2.2 | 0.485–0.554 | 0.627–0.651 | 30% |
| | Hard | 0.438–0.487 | 3.2–5.8 | 0.396–0.466 | 0.474–0.547 | 28–30% |
| | Hard, own runs, 8 of 9 | 0.481–0.583 | 1.4–3.9 | 0.058–0.440 | 0.533–0.597 | 1–30% |
| | Hard, own runs, 1 of 9 | 0.520 | 8.2 | 0.533 | 0.604 | 90% |
| Best over all runs (day split) | Hard | 0.601–0.615 | 1.5 | 0.000–0.060 | 0.649–0.668 | 4% |
| hMETIS | Medium | 0.802–0.859 | 11.7–13.5 | 0.779–0.792 | 0.980–0.997 | 41–52% |
| | Hard | 0.000 | >120 | 0.711–0.782 | — | 52–53% |
| LP | Medium / hard | | | | 0.549–0.586 / 0.480–0.536 | |
| Gurobi, 2 s | Medium / hard | | | | 0.797–0.812 / 0.731–0.744 | |
| Gurobi, 120 s | Medium / hard | | | | 0.963–1.000 / 0.860–0.862 | |

Ranges over the instances; bounds are divided by the reference value. "Own runs" are the final relaxations of the nine LLM–LLM runs on the hard instances themselves; "best over all runs" is the highest-scoring relaxation over the 12 runs on each hard instance. A dash marks a first bound after the budget, which Dual AUC counts as 0.

**Policy comparison.** Each policy is named by its initial pool and its search method.

| Policy | Pool best | Final | Gain | Reached | In pool | By search | Round |
|---|--:|--:|--:|:-:|:-:|:-:|:-:|
| Random–Random | 0.258 | 0.550 | **+0.291** | **3** | 0 | **3/18** | 8 (8–8) |
| Random–BO | 0.258 | 0.472 | +0.214 | 2 | 0 | 2/18 | 3.5 (2–5) |
| LLM–BO | **0.548** | 0.554 | +0.006 | **3** | **3** | 0/15 | — |
| LLM–LLM | **0.548** | **0.572** | +0.024 | **3** | **3** | 0/15 | — |

"Pool best" and "Final" are the best Dual AUC in the initial pool and at the end of the run, averaged over the 18 runs (three replicates on each of the six instances); "Gain" is their difference. "Reached" and "In pool" count the 18 runs that reach the best relaxation of their instance, overall and from the initial pool. "By search" counts the runs that find it by search, out of those whose pool lacks it. "Round" is the median (range) of the search round that finds it.

Best-so-far Dual AUC of each policy over the search budget, averaged over the six instances and three replicates (paper's supplementary material). The Init column shows the three initial candidates of each run, sorted and averaged; shaded bands span the replicate-wise minimum and maximum, and the dashed line marks the hMETIS structure-only baseline.

<p align="center"><img src="figures/best_so_far.png" width="560" alt="Best-so-far Dual AUC of the four policies"></p>

### Decomposition structure

Constraint–variable incidence on one medium instance. Black dots are nonzeros, the blue band marks the relaxed rows, and the colored blocks below it are the independent subproblems.

| AutoLR | hMETIS |
|:-:|:-:|
| <img src="figures/incidence_autolr.png" width="360" alt="AutoLR incidence"> | <img src="figures/incidence_hmetis.png" width="360" alt="hMETIS incidence"> |
| 1,012 relaxed rows and 117 blocks; Dual AUC 0.601 | 113 relaxed rows and 75 blocks; Dual AUC 0.859 |

### Primal heuristics (Phase 3)

On the hard instances, one 30 s call of the generated programs reaches a mean final gap to the 120 s Gurobi incumbent of 1.16% (LR-aware) and 0.59% (LR-blind), after repair gaps of 23.05% and 20.86%; the generic FJ+$`\bar x`$-RINS and $\bar x$-RINS/RENS baselines find no feasible solution. The programs construct rooms first, then nurses, and improve by LNS and iterated local search; the LR-aware ones round rooms from $\bar x$ by confidence and score nurses by $\bar x$ and the multipliers of `c26`. The six programs are in [`programs/`](programs/): `lr/r1.jl`–`r3.jl` from the LR-aware agent and `blind/r1.jl`–`r3.jl` from the LR-blind agent, one per generation ([how to run them](../../README.md#generated-programs-phase-3)).

## Instances

| Level | Size | Files | Gurobi gap at 120 s (%) |
|---|---|---|--:|
| Medium | 7 days, 19 patients | `T07_7_8_8_1.npz`, `T07_7_8_8_2.npz`, `T07_7_8_8_3.npz` | 0.00–3.70 |
| Hard | 14 days, 30–33 patients | `T07_14_8_8_1.npz`, `T07_14_8_8_2.npz`, `T07_14_8_8_3.npz` | 13.78–14.02 |

File names are `T07_{D}_{beds}_{nurses}`, followed by the instance number. Gaps are the paper's 120 s Gurobi runs on all cores.

### Generator

`generator/t07.py` follows the instance setting of Sects. 6.1 and 7.1 of the source paper: 85% occupancy, nurse skill mix (about 20% experienced, 60% regular, 20% trainee) with maximum workloads 10, 12.5 and 15 by skill level, length of stay $U\lbrace 1,\dots,5\rbrace$ days, Gamma-distributed patient workloads that do not increase over the stay, the walking-pattern structure (circular favoured in early, star-like in night shifts) and the objective weights $\omega=(11,1,5,5,1,5,5,2,0.05)$. Both levels use the ward of `t07.py`: 4 rooms with 1, 2, 2 and 3 beds, 3 early, 3 late and 2 night nurses, 3 initial patients and 4 admission attempts per day. Concrete values the paper does not give are set in `t07.py`, for example the equipment probabilities, room positions on a corridor, the walking-pattern weights, a roster in which each nurse works its shift type with probability 0.75, and age groups uniform in $\lbrace 2,\dots,9\rbrace$. The levels differ in the planning horizon ($D=7$ and $D=14$; `LEVELS` in `generate_t07.py`); the number of admitted patients still varies between random instances. The levels follow the Gurobi gap: hard means a gap of at least 3% at 120 s; medium means at least 1% at 60 s and below 3% at 120 s.

The shipped NPZ files are the paper's instances and the reference for all results. To generate new instances of the same distribution (requires `numpy`, `gurobipy` and a Gurobi license; run from the repository root):

```bash
python benchmarks/heldout/T07_patient_nurse_assignment/generator/generate_t07.py --level medium hard --seeds <your seeds>
```

The script resolves its paths from its own location, so it can be run from any directory and needs no import-path setup. It writes one file per level and seed to `generated/{medium,hard}/` in this benchmark folder (`--out-dir DIR`: to `DIR/{medium,hard}/`), named `T07_{D}_{beds}_{nurses}_s<seed>.npz`, and keeps existing files unless `--force` is given; `--verify` re-checks the gap criteria with Gurobi (about 2 min per instance), and `--dry-run` prints the file names only. The experiments read only the files listed under `"instances"` in `benchmark.json`: to use new instances, put them in `instances/<level>/` and add them to that list.

## Files

| Path | Content |
|---|---|
| `benchmark.json` | Metadata: id, name, split, sense, source, number of families, AutoLR relaxation, instance lists. |
| `model.jl` | `load_T07_npz` and `build_T07_model`; returns the JuMP model and the `groups` dict of the 19 families. |
| `lr_config.json` | One LR run under the paper's protocol: proximal bundle (`"algorithm": "bundle"`) from zero multipliers, Gurobi subproblems (blocks solved in parallel, one Julia thread per core, Gurobi 1 thread per block), a 120 s limit (`termination.max_time_sec`) and no primal heuristic. The relaxation is the AutoLR one, `{"strategy": "families", "families": {"names": ["c26"]}}`. `instance_path` (`instances/medium/T07_7_8_8_2.npz`) and `paper_json_path` (`expert_relaxation.json`) are relative to this folder. Run from the repository root with `julia -t auto lr_engine/run_lr.jl benchmarks/heldout/T07_patient_nurse_assignment/lr_config.json [result.json]`; a relative result path is written under `results/`. |
| `expert_relaxation.json` | Empty on purpose (`"relaxed_constraints": []` with a note): no published LR relaxation exists. |
| `generator/` | `t07.py` (instance generator), `generate_t07.py` (level driver). |
| `instances/{medium,hard}/` | Three NPZ instances per level. |
| `figures/` | The figures above, from the paper: incidence plots and best-so-far search trajectories. |
| `programs/` | Generated Phase 3 programs: `lr/r1.jl`–`r3.jl` (LR-aware agent), `blind/r1.jl`–`r3.jl` (LR-blind agent), one per generation. |
