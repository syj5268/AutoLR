# Relaxation design (Phase 1)

Python pipeline of the Relaxation Design Agent and its baselines (paper,
Section 3.1). One run searches constraint-family masks on one instance:

1. **Stage 1** builds the initial pool — three LLM proposals from the formulation
   (`autolr/stages/s1_llm.py`, prompt `autolr/stages/prompts/s1_llm.txt`), or a
   random pool given by the driver — and evaluates all of it.
2. **Stage 2** repeats *propose → preview → select → evaluate* until the budget
   (2m − 3 evaluations) or a stopping rule is met (`autolr/stages/s2_adaptive.py`):
   3 unproductive rounds in a row (a proposal that repeats an evaluated mask, is
   empty or fails), or, with `stage2.stall_patience` = N, N evaluations in a row
   that raise the best Dual AUC by less than 1 %. The drivers set N from
   `"search": {"stall_patience": N}` in `benchmark.json` (T06–T10 in the paper,
   N = 5).

Every evaluation is an LR run of T = 120 s scored by **Dual AUC**
(`autolr/core/metrics.py`, `compute_dual_auc`; definition in
[`docs/outputs.md`](../docs/outputs.md#dual-auc)), normalized by the 120 s Gurobi
incumbent of the instance (`autolr/core/direct_solve.py`). The Phase 2 rule
(one relaxation z* from the final masks of the runs) is `autolr/selection.py`;
`experiments/relaxation_design/select_relaxation.py` applies it to Phase 1 runs.

```bash
cd relaxation_design
python -m autolr.run --config <config extending configs/phase1_llm.json> --instances P01
```

Drivers normally write that config: `tools/autolr.py phase1` for one benchmark,
`experiments/relaxation_design/run_policies.py` for the paper's study.

| Path | Content |
|---|---|
| `configs/base.json` | the defaults every config is layered on (LR engine, structure detection, LLM backend) |
| `configs/phase1.json` | the paper's protocol: 120 s trials, 3 LLM initial masks frozen per replicate, evaluation cache |
| `configs/phase1_{llm,bo,random}.json` | the Stage 2 strategy of each policy |
| `autolr/pipeline.py`, `run.py` | per-instance sequencing (reference solve → structure bootstrap → Stage 1 → Stage 2), CLI |
| `autolr/config.py` | config layering; instances resolved through `benchmarks/registry.py` |
| `autolr/core/` | LR trial runner, Dual AUC, Gurobi reference, structure detection and previews, evaluation cache |
| `autolr/core/structure_score/` | scores of structure-detection candidates (border, blocks, incidence layout); `structure.py` imports it and runs `python -m autolr.core.structure_score.scoring` |
| `autolr/core/plots/` | the convergence plot of each LR run (`plot_lr.py`) and the incidence plot of a candidate (`plot_structure_detection.py`) |
| `autolr/selection.py` | the Phase 2 rule: no positive Dual AUC → none; a strict majority final mask; else the highest mean Dual AUC |
| `autolr/family_space.py`, `search/bo.py` | the mask space (nonempty, at most ⌊m/2⌋+1 families) and the Tanimoto-kernel GP-UCB baseline (β = 2) |
| `autolr/search/random.py` | random search; its order of masks is derived from the benchmark id and the replicate, so it repeats from run to run |
| `autolr/agent_adapter/` | bridge from the pipeline to the LLM agent: family catalogue, structural previews (`lookahead.py`, `blocks.py`), measured evidence |
| `agent/` | the LLM agent of Stage 2: formulation map, proposal and selection roles (`prompts/formulation.txt`, `proposal.txt`, `selection.txt`, `knowledge.txt`), round ledger |
| `llm/` | provider transports (`anthropic.py`; `openai.py` with the Responses API, or Chat Completions for OpenAI-compatible servers), YAML defaults (model, reasoning effort, token caps), `profiles.py` (default models, study names of other models) and the formulation parser `common.py` (what the LLM reads from `model.jl`) |

The LLM never sees solver internals it could not have: it reads the objective,
one algebraic relation per family and the family row counts (Stage 1); Stage 2
adds the measured Dual AUC history and, for each shortlisted mask, the block
count and the relaxed-row share. Proposal rationales are withheld from the
selection step.
