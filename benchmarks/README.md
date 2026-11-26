# Benchmarks

Twenty MILP benchmarks, each with **three medium and three hard instances**
(paper, Section 4.1 and Appendices C–D; full formulations in each folder's README).

- **Validation set P01–P10**: formulations reconstructed from published LR studies,
  each with the source paper's *expert* relaxation.
- **Held-out set T01–T10**: MILPs without a published LR design — four from
  MIPLIB-NL, one from a study on LLM-based model reformulation, five from papers
  that solve their models without LR. The minimum-border hMETIS partition is the
  fixed reference.

Medium instances are what AutoLR designs on (Phases 1–3); hard instances are
larger and test the result. z* is selected on the medium instances only; the
Phase 1 runs on hard instances that some READMEs report are a diagnostic and do
not enter the selection. The levels were fixed when the instances were
generated, with Gurobi defaults on the generation machine: medium = MIP gap
≥ 1 % at 60 s and < 3 % at 120 s, hard = gap ≥ 3 % at 120 s (each README's
generator section gives the exact rule). A medium instance may therefore be
solved within 120 s (all three medium instances of P08, T03, T04, T06 and T08
reach 0.00 %, and several other benchmarks have one or two such), and hard gaps range far
above 3 %. The gaps listed in each README come from the paper's separate
reference run (Gurobi, 120 s, all cores), not from the generation run, so some
fall outside these ranges (e.g. P01 hard from 1.5 %, P07 medium up to 14.6 %).
Gaps depend on the machine; to measure them on yours, run
`python tools/autolr.py reference <benchmark>`.

## Validation set

| | Problem | Source | Sense | m | Expert | AutoLR $z^\ast$ |
|---|---|---|---|---|---|---|
| [P01](validation/P01_capacitated_lot_sizing/) | Capacitated multi-item lot sizing | Gao et al. (2024) | min | 5 | `c3` | `c3` |
| [P02](validation/P02_mine_production_scheduling/) | Constrained long-term production scheduling | Moosavi et al. (2014) | max | 5 | `c2`, `c3`, `c4` | `c2`, `c3`, `c4` |
| [P03](validation/P03_open_pit_mine_scheduling/) | Long-term production scheduling in an open-pit mine | Tolouei et al. (2021) | max | 6 | `c3`, `c5`, `c6` | `c3`, `c7` |
| [P04](validation/P04_green_lot_sizing/) | Green capacitated multi-item lot sizing with parallel machines | Wu et al. (2018) | min | 6 | `c3`, `c4`, `c7` | `c3`, `c4`, `c6` |
| [P05](validation/P05_steelmaking_order_batching/) | Order batching in steelmaking and continuous casting | Tang et al. (2011) | min | 6 | `c2` | `c2`, `c4_lb` |
| [P06](validation/P06_fast_fashion_transshipment/) | Capacity-constrained fast-fashion transshipment | Naderi et al. (2020) | max | 7 | `c4b`, `c4h` | `c4f`, `c4g`, `c4h` |
| [P07](validation/P07_hybrid_flow_shop_storage/) | Two-stage hybrid flow shop with limited storage | Gu et al. (2019) | min | 9 | `c7`, `c11`, `c12` | `c7`, `c8`, `c9`, `c11`, `c12` |
| [P08](validation/P08_flexible_flowshop_batching/) | Batch processing in a flexible flowshop | Gu et al. (2018) | min | 9 | `c6`, `c10`, `c11` | `c8`, `c10`, `c11`, `c12` |
| [P09](validation/P09_production_maintenance_planning/) | Integrated production and preventive-maintenance planning | Alaoui-Selsouli et al. (2012) | min | 9 | `c9.1`, `c9.2` | `c9.1`, `c9.2`, `c13`, `c14`, `c15` |
| [P10](validation/P10_hybrid_flow_shop_earliness_tardiness/) | Hybrid flow-shop scheduling with earliness/tardiness | Ding et al. (2014) | min | 10 | `c8` | `c6` |

## Held-out set

| | Problem | Source | Sense | m | AutoLR $z^\ast$ |
|---|---|---|---|---|---|
| [T01](heldout/T01_transportation_planning/) | Transportation planning with consistency and policy rules | bab1 from MIPLIB-NL (Li et al., 2026) | min | 7 | `c3` |
| [T02](heldout/T02_diagram_placement/) | Diagram entity placement with non-overlap and anchoring | graphdraw-mainerd from MIPLIB-NL (Li et al., 2026) | min | 15 | `c6`, `c8`, `c9` |
| [T03](heldout/T03_robust_regression/) | Robust linear regression with outlier exclusion | neos-3754480-nidda from MIPLIB-NL (Li et al., 2026) | min | 7 | — |
| [T04](heldout/T04_protein_design/) | Molecular redesign as state and interaction selection | proteindesign122trx11p8 from MIPLIB-NL (Li et al., 2026) | min | 5 | `c4` |
| [T05](heldout/T05_residential_tower_design/) | Residential tower design with sector and ownership quotas | dutch_housing_problem from LLMs-For-Optimization-Reformulations (Ferchtandiker, 2025) | max | 7 | `c3`, `c6` |
| [T06](heldout/T06_truck_drone_routing/) | Two-echelon truck and drone routing for post-disaster relief | Nguyen et al. (2026) | min | 19 | `c10a`, `c10c`, `c10d` |
| [T07](heldout/T07_patient_nurse_assignment/) | Integrated patient-to-room and nurse-to-patient assignment | Brandt et al. (2025) | min | 19 | `c26` |
| [T08](heldout/T08_gpu_model_placement/) | Language-model placement on heterogeneous GPUs via max-flow | Mei et al. (2025) | max | 10 | `c4c`, `c4d` |
| [T09](heldout/T09_operating_room_rescheduling/) | Adaptive rescheduling of patients in operating-room blocks | Kamran et al. (2020) | min | 22 | `c7` |
| [T10](heldout/T10_cross_docking_scheduling/) | Network scheduling with cross-docking and loading constraints | Castellucci et al. (2021) | min | 10 | `c5`, `c10` |

m is the number of constraint families; each benchmark README also gives the
search space, the nonempty relaxations of at most k_max = ⌊m/2⌋ + 1 families
(|Z| of them). Relaxations are given as `model.jl`
group keys; T03 has no selected relaxation (every candidate scores zero on its
medium instances). In the Phase 3 experiment P08 uses the expert relaxation,
because its $z^\ast$ returns no bound on the hard instances.

## Folder contents

```
<split>/<id>_<name>/
  README.md               formulation, constraint families, relaxations, analysis, figures
  benchmark.json          id, sense, source, m, relaxations {expert, autolr}, instances (the file lists)
  model.jl                load_<id>_npz + build_<id>_model (JuMP), registered under the id
  expert_relaxation.json  the published relaxation and its rationale (empty for held-out)
  lr_config.json          one LR run under the paper's protocol
  generator/              instance generator (data rules <id>.py + level driver generate_<id>.py, id in lower case)
  instances/{medium,hard}/*.npz
  figures/                the paper's figures for this benchmark: incidence plots, best-so-far search trajectories
  programs/               generated Phase 3 programs {lr,blind}/r1.jl-r3.jl (17 benchmarks; see below)
```

A benchmark's **id** is its label in the paper (P01, T01, ...); the code uses it
everywhere (npz file prefixes, the Julia model registry, result paths).
[`registry.py`](registry.py) and [`registry.jl`](registry.jl) find a benchmark by
its id or folder name, so adding a folder is all it takes to add a
benchmark — here, or outside the repository in a folder listed in
`AUTOLR_BENCHMARK_PATH` — see [`../docs/new_formulation.md`](../docs/new_formulation.md).
Every `model.jl` is included into one Julia session, so its loader and builder
must carry the id: `register_benchmark!` refuses a function already registered
under another id, and `tools/check_benchmark.py` reports such name collisions.

The instances of a level are the files listed in `benchmark.json` under
`"instances": {"medium": [...], "hard": [...]}`, in list order, under
`instances/<level>/`. Every benchmark here lists its three plus three, so other
npz files in its folder never enter an experiment. A benchmark without such a
list (for example your own) uses every `instances/<level>/*.npz`.

```bash
python -m benchmarks.registry      # list all benchmarks and their instance counts
```

## Generated programs (Phase 3)

`programs/` holds the primal heuristics $P^\ast$ behind the paper's Section 5
table: for the LR-aware agent (`lr/`) and the LR-blind agent (`blind/`), the
selected program of each of the three generations (`r1.jl`–`r3.jl`), unchanged
from the paper's runs. They were generated on the medium instances for the
benchmark's AutoLR relaxation $z^\ast$ and are plain Julia that calls no solver.
Seventeen benchmarks have them; P08 (whose Section 5 runs use the expert
relaxation), T03 (no $z^\ast$) and T06 (no LR iteration within 120 s on the hard
instances) have none.

```bash
python tools/autolr.py apply P10 \
    benchmarks/validation/P10_hybrid_flow_shop_earliness_tardiness/instances/hard/P10_10_3_1_dd0p3_1.npz \
    --program benchmarks/validation/P10_hybrid_flow_shop_earliness_tardiness/programs/lr/r1.jl
```

`apply` runs LR with $z^\ast$ for 120 s, calls the program once for at most
30 s on the final LR state, and prints its objective and the primal–dual gap.
The LR run is timed, so the state the program receives, and with it the
objective, can differ from the paper's on another machine. On our machine the
command above returns the paper's objective, 112.55, and `T02`'s `lr/r1.jl` on
`T02_e15_1.npz` returns its 18,894. The LR-blind programs take the same
arguments but use no Lagrangian solution or multiplier. The paper's gaps are
measured against the 120 s Gurobi incumbent, which `python tools/autolr.py
reference <benchmark>` computes.

## Data sources and generating new instances

The shipped `.npz` files are the instances of the paper and the reference for
all results. The generators implement the published data-generation rules
(parameters the sources do not report are assumed, as each benchmark README
records), and the `LEVELS` table of each `generate_<id>.py` fixes the size and
parameters of the medium and hard levels. They generate new instances of the
same distribution, one per level and value of `--seeds`, for example
`python benchmarks/<split>/<folder>/generator/generate_<id>.py --level medium --seeds <your seeds>`.
New files go to `generated/<level>/` in the benchmark folder (git-ignored), apart
from the shipped instances; `--out-dir DIR` writes to `DIR/<level>/` instead. To
use new instances in an experiment, put them in `instances/<level>/` and list
them in `benchmark.json`.
T01–T04 sample sub-instances from MIPLIB-NL source data, which is not
redistributed here: set `MIPLIB_NL_DIR` to a MIPLIB-NL checkout to generate
them. The generators need `numpy` and `gurobipy` (most modules import it, some
use it to build the data; T06 also needs `scikit-learn`), and a Gurobi license
for the difficulty checks (`--verify`); `--help` works without `gurobipy`.
