# Reproducing the experiments

The phase drivers — [`relaxation_design/run_policies.sh`](relaxation_design/run_policies.sh)
(Phase 1), [`relaxation_design/select_relaxation.py`](relaxation_design/select_relaxation.py)
(Phase 2) and [`primal_heuristic/run_split.py`](primal_heuristic/run_split.py)
(Phase 3) — are also what `tools/autolr.py` runs on a benchmark of your own. The
other scripts here produce the paper's references, figures and tables.

Run every command from the repository root; all drivers write under `results/`
(git-ignored). The instances are the 120 listed under `"instances"` in the
benchmarks' `benchmark.json` files (3 medium + 3 hard per benchmark); other npz
files are ignored until they are listed.

Dual AUC is timed, so numbers depend on the machine; run nothing else during a
measurement. The paper used a 24-thread AMD Ryzen 9 5900X with Julia 1.9,
JuMP 1.29.4 and Gurobi 13.0.1, solving the subproblem blocks in parallel (one
Julia thread per core, one Gurobi thread per block). The reference $U_I$ (the
incumbent of a 120 s all-core Gurobi run) is computed on your machine; the
"Gurobi gap at 120 s" ranges in each benchmark README show how close your
setting is to the paper's. To check one benchmark without an LLM, use
`python tools/autolr.py score <benchmark> --relaxation expert|autolr --level medium|hard`.

The full studies are large; see [Costs](#costs) before starting them.

## Section 4 — relaxation design

### Phase 1: the four policies

`run_policies.sh` runs Random–Random (1), Random–BO (2), LLM–BO (3) and LLM–LLM
(4, the Relaxation Design Agent) with R = 3 replicates on every instance: 3
initial masks plus at most 2m − 3 searched masks, Dual AUC at T = 120 s, policies
with the same initialization sharing one frozen pool, and on T06–T10 an early
stop after 5 evaluations with < 1 % improvement (`"search"` in their
`benchmark.json`).

```bash
R=experiments/relaxation_design
$R/run_policies.sh manifest                 # the 120 instances of the 20 benchmarks
$R/run_policies.sh plan                     # 120 instances x 4 policies x 3 replicates
$R/run_policies.sh prewarm                  # structure detection + 120 s Gurobi reference per instance
$R/run_policies.sh worker --jobs 1          # run the plan
$R/run_policies.sh status
```

`plan`, `prewarm` and `worker` take `--papers P01,P02` or `--instances <key>,...`
to restrict them, and `--dry` to only print what they would do;
`$R/run_policies.sh 4 P01__medium__P01_75_90_0.90_1` runs one policy on one
instance. All runs of an instance share an evaluation cache, so keep them on one
machine (`plan --me NAME` splits the study by instance). Results go to
`results/relaxation_design/phase1/<policy>_<key>_r<r>/`, the cache to
`phase1/cache/`.

Policies 1 and 2 make no LLM call. Their random draws are fixed by the instance
and replicate, but they are not the draws of the paper's runs, so Random–Random
and Random–BO match the paper in distribution, not run for run. `--llm gpt`
repeats the LLM policies with GPT-5.6-sol; it reproduces the k = 3 GPT pools of
the model comparison, but not the k = 1 pools or the Qwen3.8-27B row, which came
from a separate script that is not part of this repository.

### Fixed references

```bash
python $R/measure_expert.py                  # published expert relaxation (the worker also calls it)
python $R/run_hmetis.py --levels medium hard # hMETIS partitions (needs the hMETIS binary)
python $R/measure_hmetis.py                  # Dual AUC of the minimum-border hMETIS candidate
```

`run_hmetis.py` needs the structure-detection folders that `prewarm` creates
(`prewarm --no-direct-solve` skips the Gurobi references). Both `measure_*`
scripts reuse the configuration and evaluation cache of completed Phase 1 runs,
so they measure nothing before Phase 1 has run; `--only` restricts them and
`--dry` lists what would run. Without Phase 1 runs,
`python tools/autolr.py score <id> --relaxation expert` measures the expert
relaxation under the same protocol.

### Phase 2: one relaxation per benchmark

```bash
python $R/select_relaxation.py --paper P08 [--dry]
```

applies the rule of Sec. 3.1.2 to the nine LLM–LLM runs on the medium instances
and writes `results/relaxation_design/phase1/_finals/finals_<id>.json`. The
relaxations the paper selected are stored in each `benchmark.json`
(`relaxations.autolr`).

### Figures

```bash
python $R/plot_all.py                        # best-so-far Dual AUC per instance, and an overview
python $R/plot_all.py --only P01,P03         # these benchmarks (or instance keys) only
```

"Best so far" here is over the candidates of a search run: after each evaluated
candidate, the highest Dual AUC so far. The Dual AUC of one candidate integrates
its LR bound over time ([definition](../docs/outputs.md#dual-auc)). Plots go to
`results/relaxation_design/plots/phase1/`; `dual_auc_best_so_far.py --key <instance key>`
draws one instance.

## Section 5 — primal heuristics

```bash
./experiments/primal_heuristic/run_paper.sh             # print the plan of every call (nothing runs)
./experiments/primal_heuristic/run_paper.sh --execute   # run it, as in the paper
python experiments/primal_heuristic/repair_vs_final.py results/primal_heuristic/split [--tex]
```

`run_paper.sh` runs `run_split.py` for the validation set with z* (P08 with the
expert relaxation) and for T01, T02, T04, T05, T07–T10: per benchmark one 120 s
LR capture per instance, three generations of the LR-aware (`lr`) and LR-blind
(`blind`) agents on the medium instances, then one 30 s call of every program
and of the x̄-RINS/RENS and FJ+x̄-RINS baselines on each hard instance. Without
`--execute`, `run_split.py` only prints the plan and its API cost;
`run_split.py --only <benchmark>` (required) runs one benchmark, your own
included.

`results/primal_heuristic/split/summary.md` compares the methods by the gap to
the 120 s Gurobi incumbent; `repair_vs_final.py` gives the gap after the repair
step and after the improvement step. The programs of the paper's run are shipped
in each benchmark's `programs/` folder
([details](../benchmarks/README.md#generated-programs-phase-3)).

## Costs

API costs are those of the paper's runs with Claude Opus 5.5;
`python tools/autolr.py estimate <benchmark>` prints them for one benchmark.

| Unit | API cost | Time |
|---|---|---|
| Phase 1 LLM–LLM run | \$0.64 on average (\$0.31 at m = 5 to \$1.52 at m = 22) | up to 2m LR evaluations of 120 s |
| Phase 1 LLM–BO run | \$0.04 | same |
| Phase 1 Random–Random / Random–BO run | \$0 | same |
| Phase 3 program generation | about \$7 | about 45 min |

- **Section 4, Phase 1**: 1,440 runs (20 benchmarks × 6 instances × 3 replicates
  × 4 policies), about \$245 of API cost and at most about 25,600 LR evaluations
  (about 1,070 h one at a time), plus about 4 h of Gurobi references.
- **Section 5, Phase 3**: 108 program generations (18 benchmarks × 2 arms × 3),
  about \$750 and 80 h of generation (about 27 h at three at a time), plus the LR
  captures and replays.
