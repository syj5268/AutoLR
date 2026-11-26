#!/usr/bin/env bash
# One-time setup and environment check for AutoLR.
#
#   ./setup.sh                # check tools, create .venv, install Python + Julia deps, build FJ
#   ./setup.sh --check        # only report what is present / missing
#   PYTHON=python3.12 JULIA=/opt/julia/bin/julia ./setup.sh
#
# What it needs (see README.md, "Installation"):
#   Python >= 3.12, Julia >= 1.9, a Gurobi license usable by Gurobi.jl,
#   a C++17 compiler; optional: hMETIS binary, an LLM API key.
#
# --check tests the Python packages of requirements.txt with the interpreter
# AutoLR would run on: $PYTHON when set or when a virtual environment is
# active, else .venv/bin/python when ./setup.sh created it, else python3.
# API keys are only tested for presence; their values are never printed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON_GIVEN="${PYTHON:-}"
PYTHON="${PYTHON:-python3}"
JULIA="${JULIA:-julia}"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

ok()   { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; }
fail() { printf '  [FAIL] %s\n' "$*"; FAILED=1; }
FAILED=0

key_configured() {
  local name="$1" lower
  lower=$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')
  [ -n "${!name:-}" ] && return 0
  grep -qsE "^[[:space:]]*(export[[:space:]]+)?${name}[[:space:]]*=[[:space:]]*[^[:space:]]" .env && return 0
  [ -s "$HOME/.config/autolr/$lower" ]
}

echo "== tools"
if PYV=$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null); then
  if "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then ok "python $PYV ($PYTHON)"
  else fail "python $PYV: 3.12 or newer is required (set PYTHON=python3.12)"; fi
else fail "python not found (set PYTHON=...)"; fi

if JLV=$("$JULIA" --version 2>/dev/null); then
  if "$JULIA" -e 'exit(VERSION >= v"1.9" ? 0 : 1)'; then ok "$JLV"; else fail "$JLV: 1.9 or newer is required"; fi
else fail "julia not found (set JULIA=...)"; fi

if command -v "${CXX:-c++}" >/dev/null 2>&1; then ok "C++ compiler: $(command -v "${CXX:-c++}")"
else fail "no C++ compiler (needed once to build lr_engine/feasibility_jump/libfj)"; fi

if [ -n "${HMETIS_EXECUTABLE:-}" ] && [ -x "${HMETIS_EXECUTABLE}" ] || command -v hmetis >/dev/null 2>&1; then
  ok "hMETIS found (structure-only baseline)"
else warn "hMETIS not found: only the hMETIS baseline (run_hmetis.py) needs it; set HMETIS_EXECUTABLE"; fi

if key_configured ANTHROPIC_API_KEY; then ok "ANTHROPIC_API_KEY configured"
else warn "no ANTHROPIC_API_KEY (env, .env or ~/.config/autolr/anthropic_api_key): LLM policies and Phase 3 need it"; fi
if key_configured OPENAI_API_KEY; then ok "OPENAI_API_KEY configured (used with --llm gpt)"
else warn "no OPENAI_API_KEY: optional, only --llm gpt needs it (env, .env or ~/.config/autolr/openai_api_key)"; fi

if [ "$CHECK_ONLY" = 0 ] && [ "$FAILED" = 0 ]; then
  echo "== Python environment (.venv)"
  if [ ! -x .venv/bin/python ]; then "$PYTHON" -m venv .venv || fail "could not create .venv"; fi
  .venv/bin/python -m pip install -q --upgrade pip && .venv/bin/python -m pip install -q -r requirements.txt \
    && ok "installed requirements.txt into .venv" || fail "pip install failed"

  echo "== Julia environment (lr_engine)"
  "$JULIA" --project=lr_engine -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' \
    && ok "lr_engine instantiated (Gurobi_jll pinned to 13.0.1)" || fail "Pkg.instantiate failed"

  echo "== Feasibility Jump library"
  bash lr_engine/feasibility_jump/build.sh >/dev/null && ok "built lr_engine/feasibility_jump/libfj" \
    || fail "build.sh failed"
fi

if [ "$CHECK_ONLY" = 0 ] || { [ -z "$PYTHON_GIVEN" ] && [ -z "${VIRTUAL_ENV:-}" ] && [ -x .venv/bin/python ]; }; then
  RUNPY=.venv/bin/python
else
  RUNPY="$PYTHON"
fi

if "$RUNPY" -c 'pass' 2>/dev/null; then
  echo "== Python packages ($RUNPY)"
  PKGS=$("$RUNPY" - <<'PY'
import importlib.util, re
modules = {"scikit-learn": "sklearn", "pyyaml": "yaml", "pillow": "PIL"}
for line in open("requirements.txt", encoding="utf-8"):
    req = line.split("#", 1)[0].strip()
    if not req:
        continue
    name = re.split(r"[<>=!~\[;\s]", req, maxsplit=1)[0]
    module = modules.get(name.lower(), name.replace("-", "_"))
    print(name, "ok" if importlib.util.find_spec(module) else "missing")
print("gurobipy", "ok" if importlib.util.find_spec("gurobipy") else "missing")
PY
)
  MISSING=$(printf '%s\n' "$PKGS" | awk '$2 == "missing" && $1 != "openai" && $1 != "gurobipy" {print $1}' | xargs)
  if [ -z "$PKGS" ]; then fail "could not read requirements.txt with $RUNPY"
  elif [ -n "$MISSING" ]; then
    fail "missing: $MISSING -- run ./setup.sh (creates .venv), or $RUNPY -m pip install -r requirements.txt"
  else ok "requirements.txt packages importable"; fi
  printf '%s\n' "$PKGS" | grep -q '^openai missing' \
    && warn "openai not installed: optional, only --llm gpt needs it"
  printf '%s\n' "$PKGS" | grep -q '^gurobipy missing' \
    && warn "gurobipy not installed: only the instance generators need it (pip install gurobipy)"
fi

if "$JULIA" --version >/dev/null 2>&1; then
  echo "== Julia packages (lr_engine)"
  if "$JULIA" --project=lr_engine -e 'using JuMP, Gurobi, HiGHS, JSON, NPZ' >/dev/null 2>&1; then
    ok "lr_engine packages load"
  else
    fail "lr_engine is not instantiated: run ./setup.sh (or $JULIA --project=lr_engine -e 'using Pkg; Pkg.instantiate()')"
  fi
fi

if [ "$FAILED" = 0 ]; then
  echo "== Gurobi license"
  if GRBV=$("$JULIA" --project=lr_engine -e 'using Gurobi; redirect_stdout(devnull) do; Gurobi.Env(); end; a = Ref{Cint}(); b = Ref{Cint}(); c = Ref{Cint}(); ccall((:GRBversion, Gurobi.libgurobi), Cvoid, (Ptr{Cint}, Ptr{Cint}, Ptr{Cint}), a, b, c); print(a[], ".", b[], ".", c[])' 2>/dev/null); then
    ok "Gurobi $GRBV license works"
    [ "$GRBV" = "13.0.1" ] || warn "the paper's numbers were measured with Gurobi 13.0.1"
  else fail "Gurobi could not start: check GRB_LICENSE_FILE"; fi
fi

echo
if [ "$FAILED" = 0 ]; then
  if [ "$RUNPY" = .venv/bin/python ]; then
    echo "Ready. Next: source .venv/bin/activate && python -m benchmarks.registry"
  else
    echo "Ready. Next: $RUNPY -m benchmarks.registry"
  fi
else
  if [ "$CHECK_ONLY" = 1 ]; then
    echo "Some checks failed (see above). ./setup.sh without --check installs what is missing."
  else
    echo "Some checks failed (see above)."
  fi
  exit 1
fi
