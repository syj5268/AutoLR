# AutoLR: LLM-Driven Lagrangian Relaxation Design for MILPs

[![arXiv](https://img.shields.io/badge/arXiv-2611.37386-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.37386)
[![Supplementary material (PDF)](https://img.shields.io/badge/Supplementary_material-PDF-B31B1B?style=for-the-badge)](benchmarks/supplementary.pdf)

Code, benchmarks and instances for

> Yoonju Sim, Jimin Nam, Jungwon Ahn, Changhyun Kwon.
> *Towards LLM-Driven Automation of Lagrangian Relaxation Design for Mixed-Integer Linear Programs.*
> arXiv:[2611.37386](https://arxiv.org/abs/2611.37386), 2026.
>
> **Supplementary material:** [`benchmarks/supplementary.pdf`](benchmarks/supplementary.pdf) (59 pages):
> benchmark suite and instance generators, statistical tests, benchmark-level search
> results, the selected relaxations, primal heuristic details, and the complete MILP
> formulations of all 20 benchmarks.

AutoLR is a computational laboratory in which two LLM agents design the two
problem-specific parts of a Lagrangian relaxation (LR) algorithm from the
algebraic formulation of a MILP:

- the **Relaxation Design Agent** chooses which constraint families to dualize
  (Phase 1: search on each instance, Phase 2: one relaxation $z^\ast$ per formulation),
  scoring every candidate by **Dual AUC**, the time-integrated normalized dual bound
  of a budgeted LR run (exact definition: [`docs/outputs.md`](docs/outputs.md#dual-auc));
- the **Primal Heuristic Agent** writes a solver-free repair-and-improvement program
  $P^\ast$ for $z^\ast$ (Phase 3).

The subproblem solver (Gurobi) and the dual method (proximal bundle) are fixed,
so $(z^\ast, P^\ast)$ plus the shared LR engine is an LR algorithm that runs on
unseen instances without further design.

## Installation

Requirements: **Python ≥ 3.12**, **Julia ≥ 1.9**, a **Gurobi license** usable by
Gurobi.jl (pinned to Gurobi 13.0.1, as in the paper), and a **C++17 compiler**.

```bash
./setup.sh            # creates .venv, installs Python and Julia dependencies, builds Feasibility Jump
./setup.sh --check    # only reports what is present or missing
source .venv/bin/activate
```

The agents need `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` with `--llm gpt`) in the
environment, in a `.env` file at the repository root, or in
`~/.config/autolr/anthropic_api_key`. Optional: the **hMETIS 1.5** binary
(`HMETIS_EXECUTABLE=/path/to/hmetis`) for the structure-only baseline, and
`gurobipy` for the instance generators.

## Applying AutoLR to your own formulation

Your formulation enters as a JuMP model builder (`model.jl`) and instance files
(`.npz`).

```bash
python tools/new_benchmark.py my_problem --generate   # working example to edit
python tools/check_benchmark.py my_problem            # model checks, what the LLM sees, search space
python tools/autolr.py estimate my_problem            # runs and API cost of each phase
python tools/autolr.py phase1 my_problem --quick      # cheap relaxation search: 1 replicate, T = 30 s, 4 search steps
python tools/autolr.py phase2 my_problem --quick      # z* of those runs (no API cost)
python tools/autolr.py all my_problem                 # Phase 1 -> 2 -> 3 with the paper's settings
python tools/autolr.py apply my_problem new_instance.npz --program <generated program>
```

Replace the example's `model.jl` and generator with your own formulation first;
its instances are smoke-test sizes. The conventions `model.jl` must follow,
what each step produces and costs, and how to use another LLM or keep your
benchmark outside this repository are in
[`docs/new_formulation.md`](docs/new_formulation.md).

## Reproducing the paper

The 20 benchmarks (validation P01–P10, held-out T01–T10), each with its
formulation, model, generator and instances, are in
[`benchmarks/`](benchmarks/README.md).

```bash
python -m benchmarks.registry                                           # list the 20 benchmarks
python tools/autolr.py score P01 --relaxation expert --level medium     # one Dual AUC of the paper, no LLM
```

`score` runs LR with the given relaxation for 120 s on each medium instance
(computing the Gurobi reference $U_I$ first when it is missing) and prints the
Dual AUC of every instance and their mean; compare it with the table in the
benchmark's README. The Phase 3 programs of the paper are in each benchmark's
`programs/` folder, and `tools/autolr.py apply` runs one on a hard instance
without the LLM
([`benchmarks/README.md`](benchmarks/README.md#generated-programs-phase-3)).

The full experiments, and what they cost, are in
[`experiments/README.md`](experiments/README.md).

## Repository layout

| Folder | What it holds |
|---|---|
| [`tools/`](tools/) | Entry points: `new_benchmark.py`, `check_benchmark.py`, `autolr.py` |
| [`experiments/`](experiments/README.md) | Drivers of the three phases and the paper-only scripts (references, figures) |
| [`relaxation_design/`](relaxation_design/README.md) | Relaxation Design Agent, Phase 1 search and baselines, Dual AUC, the Phase 2 rule (`autolr/selection.py`), LLM transports |
| [`primal_heuristic/`](primal_heuristic/README.md) | Primal Heuristic Agent and the verifier of its programs |
| [`lr_engine/`](lr_engine/README.md) | Julia LR engine: bundle method, subproblem decomposition, Gurobi reference |
| [`benchmarks/`](benchmarks/README.md), [`templates/`](templates/benchmark/README.md) | The 20 benchmarks; the template `new_benchmark.py` copies |
| [`docs/`](docs/) | Using AutoLR on your formulation; output files and Dual AUC |

Python runs everything: `tools/`, `experiments/`, `relaxation_design/`,
`primal_heuristic/` and the instance generators. Julia builds the models and
runs LR: `lr_engine/`, every `model.jl`, and the small runners in
`tools/julia/` and `primal_heuristic/julia/`. The Python side starts Julia as
a subprocess.

## Tests

The tests check the benchmark registry and its instances, the tools for a new
formulation, the LR engine and the Feasibility Jump wrapper.

```bash
python -m pytest                              # ~3 min, includes 3 Julia/Gurobi tests
python -m pytest -m "not julia"               # a few seconds, Python only (what CI runs)
julia lr_engine/test/runtests.jl              # ~1 min, LR engine
julia lr_engine/feasibility_jump/test_fj.jl   # ~1 min, Feasibility Jump wrapper
```

## Citation

If you use the code or the benchmarks, please cite the paper.

```bibtex
@article{sim2026autolr,
  title   = {Towards {LLM}-Driven Automation of {L}agrangian Relaxation Design for Mixed-Integer Linear Programs},
  author  = {Sim, Yoonju and Nam, Jimin and Ahn, Jungwon and Kwon, Changhyun},
  journal = {arXiv preprint arXiv:2611.37386},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.37386}
}
```

## License

MIT (see [LICENSE](LICENSE)). Feasibility Jump in `lr_engine/feasibility_jump/`
is MIT-licensed by its authors ([`LICENSE.feasibilityjump`](lr_engine/feasibility_jump/LICENSE.feasibilityjump)).
The benchmark formulations follow the cited source papers, and T01–T05 are
derived from MIPLIB-NL and LLMs-For-Optimization-Reformulations instances;
please cite those sources when you use the corresponding benchmarks.
