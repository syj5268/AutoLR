#!/usr/bin/env bash
# The Phase 3 runs of the paper (Section 5): programs generated on the three
# medium instances of each benchmark, evaluated on its three hard instances.
# Arms: LR-aware (lr) and LR-blind (blind), 3 generations each, plus the
# x̄-RINS/RENS and FJ+x̄-RINS baselines; 120 s LR capture, one 30 s call.
#
#   ./experiments/primal_heuristic/run_paper.sh             # print the plan only (nothing runs)
#   ./experiments/primal_heuristic/run_paper.sh --execute   # run it
#
# Scale of the full run: 18 benchmarks x 2 arms x 3 generations = 108 program
# generations, at roughly $7 of API calls and 45 min each (Claude Opus 5.5):
# about $750 of API cost and about 80 h of generation (about 27 h of wall time
# with run_split.py's default of 3 generations at a time), plus the LR
# captures and replays.  The plan prints the API cost of each call.  Needs
# ANTHROPIC_API_KEY (environment, .env at the repository root, or
# ~/.config/autolr/anthropic_api_key), Julia and a Gurobi license.  Any other
# argument is passed to run_split.py (see its --help).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY="${PYTHON:-python3}"
RUN=experiments/primal_heuristic/run_split.py

"$PY" -u "$RUN" --only P01,P02,P03,P04,P05,P06,P07,P09,P10 --relaxations autolr "$@"
"$PY" -u "$RUN" --only P08 --relaxations expert "$@"
"$PY" -u "$RUN" --only T01,T02,T04,T05,T07,T08,T09,T10 --relaxations autolr "$@"
