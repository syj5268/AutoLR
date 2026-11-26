#!/usr/bin/env bash
# Phase 1 experiment of the paper (Section 4): initialization x search policies.
# 3 initial + at most 2m-3 searched masks, Dual AUC at 120 s, shared evaluation cache.
# The logic lives in run_policies.py (see its docstring).
#
# One policy, sequentially (JOBS=N for parallel runs):
#   ./run_policies.sh 1 <keys>   # Random--Random
#   ./run_policies.sh 2 <keys>   # Random--BO      (Tanimoto GP-UCB)
#   ./run_policies.sh 3 <keys>   # LLM--BO
#   ./run_policies.sh 4 <keys>   # LLM--LLM        (Relaxation Design Agent)
#   e.g. ./run_policies.sh 4 P01__medium__P01_75_90_0.90_1
#   DRY=1 ./run_policies.sh 1 ...   # print the plan only;  REPS=3 (default)
#
# Many instances (one plan per machine):
#   ./run_policies.sh manifest [--papers P01,P02,...] [--glob ..]  # default: the paper's 20 benchmarks
#   ./run_policies.sh plan [--papers P01,P02,...] [--instances <keys>] [--me NAME]
#   ./run_policies.sh prewarm                  # structure detection + Gurobi reference
#   ./run_policies.sh worker [--jobs N]
#   ./run_policies.sh status
#
# Options (anywhere on the line):
#   --llm claude   (default) Claude writes the LLM pools and runs the Stage 2 agent
#   --llm gpt      OpenAI's GPT-5.6-sol instead (pool label gpt<r>, results in <study>_gpt/)
#   --study NAME   results/relaxation_design/NAME/ instead of phase1
#   --model NAME   another model of the --llm API (results in <study>[_gpt]_m-<slug>/)
#   --base-url URL another endpoint; with --llm gpt any OpenAI-compatible server
#                  (vLLM, Ollama, LiteLLM, ...), called through Chat Completions
#   --reasoning-effort none|low|medium|high|xhigh|max   (default high; none sends no setting)
# API keys: $ANTHROPIC_API_KEY / $OPENAI_API_KEY, a .env file at the repository
# root, or ~/.config/autolr/{anthropic,openai}_api_key.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
DRIVER="$HERE/run_policies.py"

args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --llm) [ $# -ge 2 ] || { echo "--llm needs claude|gpt"; exit 2; }
           export PHASE1_LLM="$2"; shift 2 ;;
    --llm=*) export PHASE1_LLM="${1#--llm=}"; shift ;;
    --study) [ $# -ge 2 ] || { echo "--study needs a name"; exit 2; }
             export PHASE1_STUDY="$2"; shift 2 ;;
    --study=*) export PHASE1_STUDY="${1#--study=}"; shift ;;
    --model) [ $# -ge 2 ] || { echo "--model needs a model name"; exit 2; }
             export PHASE1_MODEL="$2"; shift 2 ;;
    --model=*) export PHASE1_MODEL="${1#--model=}"; shift ;;
    --base-url) [ $# -ge 2 ] || { echo "--base-url needs a URL"; exit 2; }
                export PHASE1_BASE_URL="$2"; shift 2 ;;
    --base-url=*) export PHASE1_BASE_URL="${1#--base-url=}"; shift ;;
    --reasoning-effort) [ $# -ge 2 ] || { echo "--reasoning-effort needs a level"; exit 2; }
                        export PHASE1_REASONING_EFFORT="$2"; shift 2 ;;
    --reasoning-effort=*) export PHASE1_REASONING_EFFORT="${1#--reasoning-effort=}"; shift ;;
    *) args+=("$1"); shift ;;
  esac
done
case "${PHASE1_LLM:-claude}" in
  claude|gpt) ;;
  *) echo "--llm ${PHASE1_LLM}: expected claude or gpt"; exit 2 ;;
esac
set -- "${args[@]+"${args[@]}"}"

case "${1:-}" in
  1|2|3|4) exec "$PY" "$DRIVER" arm "$@" ;;
  manifest|plan|prewarm|worker|status) exec "$PY" "$DRIVER" "$@" ;;
  *) echo "usage: ./run_policies.sh [--llm claude|gpt] [--model NAME] [--base-url URL] [--reasoning-effort LEVEL] [--study NAME] <1|2|3|4> [keys]  |  manifest|plan|prewarm|worker|status [...]"; exit 2 ;;
esac
