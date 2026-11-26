# Primal Heuristic Agent (Phase 3)

Generates a solver-free Julia program $P = (R_\phi, Q_\psi)$ — a **repair**
function that builds a feasible solution and an **improvement** function that
may only replace it by a better feasible one — for a selected relaxation $z^\ast$
(paper, Section 3.2). The program receives the instance (variables, objective,
constraints) and a frozen LR terminal state $s_I = (x^{LR}, \lambda, \bar x, \mathcal X)$:
the final subproblem solution, the multipliers, the bundle aggregate primal point
and up to 500 past iterates.

**Plan and revise** (`history_loop.py`): one call plans three distinct strategies,
three calls implement them (each with at most five error-driven corrections),
the best program that is feasible on every training instance becomes $P^\ast$,
and three revision rounds use per-instance objectives, gaps, runtimes and failure
logs to improve it. Programs are ranked by the mean primal–dual gap
$\bar\gamma(P)$ against the fixed LR bound; a call without a feasible solution
counts as gap 1 and disqualifies the program.

**Verifier** — the LLM's code is untrusted:

| Check | Where |
|---|---|
| no external solver calls, no model mutation (static) | `validation.py` (`FORBIDDEN_PATTERNS`, `check_generated_code`) |
| isolated Julia subprocess with a minimal environment and a hard timeout | `smoke.py`, `julia/smoke_runner.jl` |
| variable domains and every constraint checked, objective recomputed | `julia/candidate_validation.jl` |
| the program only sees what it may (no dual bound, subgradient or x̄ signals) | `julia/generated_recovery.jl` |
| the repair must use the dual state: it is replayed with the state blanked and rejected if its output is identical on every instance | `workflow.py` (`_lr_dependence_check`, `_lr_dependence_verdict`) |

The **LR-blind** ablation (`RunSettings.lr_blind`) runs the same loop without
the dual state in code inputs, prompts and payloads.

| Path | Content |
|---|---|
| `history_loop.py` | the plan-and-revise loop and the gap-based selection |
| `workflow.py` | `Orchestrator` / `RunSettings`: generation, checks, corrections, publishing |
| `prompts/history/` | prompts of the paper's loop: `system.txt` + `contract.txt`, `plan.txt`, `propose_assigned.txt`, `correct.txt`, `revise.txt`, and the LR-aware / LR-blind fragments |
| `llm_client.py`, `schemas.py` | LLM transport (Anthropic / OpenAI) and the structured response schemas |
| `instance_summary.py` | compact npz summary given to the LLM |
| `artifacts.py` | work directories, atomic publishing, the baseline candidates (x̄-RINS/RENS, FJ+x̄-RINS) wrapped in the same interface |

Drivers: `tools/autolr.py phase3` (one benchmark, the paper's or your own) and
`experiments/primal_heuristic/run_split.py` (the paper's experiment; `--only`
takes any benchmark). A finished program is applied with
`tools/autolr.py apply ... --program <file>`. The program of the LR-aware agent
is written to `<study>/<id>/<relaxation>/lr/r<k>/generated_repair_improvement_<timestamp>.jl`
under `results/primal_heuristic/` (`blind/` for the LR-blind one); see
[`docs/outputs.md`](../docs/outputs.md#phase-3-the-primal-heuristic).
The programs of the paper's Section 5 run are in `benchmarks/<split>/<id>/programs/`
([`benchmarks/README.md`](../benchmarks/README.md#generated-programs-phase-3)).

One generation (plan, three implementations, corrections, three revisions)
took about 45 min and \$7 of API usage with Claude Opus 5.5 in the paper's runs.
The API key is read from `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` with
`--provider openai`, which `tools/autolr.py --llm gpt` passes; the model is then
GPT-5.6-sol unless `--model` names another, and `--base-url` points it at any
OpenAI-compatible server) in the environment, then from that line of the `.env` file at the
repository root (`KEY=...` or `export KEY=...`), then from
`~/.config/autolr/<provider>_api_key` (`llm_client.py`,
`resolve_provider_api_key`); Phase 1 reads the same places.
