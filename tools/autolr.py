#!/usr/bin/env python3
"""Run AutoLR on one benchmark -- yours or one of the paper's.

    python tools/autolr.py estimate my_cfl             # runs, LR evaluations and API cost
    python tools/autolr.py reference my_cfl            # Gurobi 120 s reference U_I of every instance
    python tools/autolr.py phase1 my_cfl --reps 3      # relaxation search on every medium instance
    python tools/autolr.py phase2 my_cfl               # select z* -> results/relaxation_design/<study>/zstar.json
    python tools/autolr.py phase3 my_cfl               # generate the primal heuristic P* for z*
    python tools/autolr.py all my_cfl [--dry-run]      # phase1 + phase2 --write + phase3 (paper's z* kept)
    python tools/autolr.py apply my_cfl <new.npz> --program <P*.jl>   # use (z*, P*) on a new instance
    python tools/autolr.py score P01 --relaxation expert --level medium   # Dual AUC of a relaxation, no LLM

Quick exploration (not the paper's protocol):

    python tools/autolr.py phase1 my_cfl --quick       # = --reps 1 --trial-sec 30 --search-budget 4
    python tools/autolr.py phase2 my_cfl --quick       # z* of the quick runs, no API cost

--quick makes Phase 1 and 2 much cheaper (one replicate, 30 s trials, 4 search
steps: under $1 on the example).  It does not make Phase 3 cheap: Phase 3
still generates one full program (about $7; --quick only shortens its LR
captures), so `all --quick` costs about as much as one
Phase 3 run.

Run phase1, phase2 and phase3 with the same --quick / --trial-sec /
--search-budget / --llm / --model (and phase1/phase2 with the same --reps):
these flags pick the study directory (below) and the runs Phase 2 reads.

By default only what using AutoLR needs runs: the LLM--LLM Relaxation Design
Agent in Phase 1 and one LR-aware program in Phase 3.  The paper's baselines are
opt-in (--policy 1/2/3, --baselines, --variants lr,blind, --generations 3); the
full comparison of the paper is experiments/ (see experiments/README.md).

This script is a front end for one benchmark: phase1, phase2 and phase3 run the
phase drivers in experiments/ (relaxation_design/run_policies.sh,
relaxation_design/select_relaxation.py, primal_heuristic/run_split.py) with
these settings, i.e. the same code as the paper's study.  The methods live in
relaxation_design/, primal_heuristic/ and lr_engine/.

Phases (paper, Section 3):
  phase1  The Relaxation Design Agent (policy 4 = LLM initial pool + LLM search;
          --policy 1/2/3 for the random/BO baselines) searches constraint-family
          masks on each medium instance, R replicates, 3 + 2m-3 evaluations
          scored by Dual AUC at T = 120 s.  -> results/relaxation_design/<study>/
          phase1 and all first run check_benchmark's structural checks and
          refuse to start on an error (estimate and --dry-run print them).
  phase2  Majority final mask over the runs, else the highest mean Dual AUC over
          the medium instances.  The selected families are mapped to model.jl
          group keys and written to results/relaxation_design/<study>/zstar.json.
          --write also stores them as relaxations.autolr in benchmark.json; for
          the paper's benchmarks (validation/, heldout/) only with --write --force,
          so the paper's z* is never replaced by accident.
  phase3  The Primal Heuristic Agent writes a solver-free repair + improvement
          program for z* on the medium instances and tests it on the hard ones.
          z* comes from the study's zstar.json, else benchmark.json.
          -> results/primal_heuristic/<study>/<id>/autolr/lr/r<k>/generated_*.jl
          --relaxation expert (-> <study>/<id>/expert/), or group keys / family
          names, e.g. a runner-up mask (-> <study>_groups_<keys>/, apart from z*)
  apply   One LR run with z* or --relaxation (bundle, --seconds), then one call
          of P* (if given) on the final LR state.
          -> results/apply/<id>/<relaxation>/<npz stem>[__<program>].json, with
          its LR config next to it (.config.json)
  score   Dual AUC of one relaxation (expert, autolr, or group keys / family
          names) on the medium or hard instances: Gurobi reference, one LR run
          per instance, Dual AUC; a failed run scores 0, as in Phase 1.  No LLM.
          -> results/score/<id>/<relaxation>/<level>_<T>s[_i<positions>]/
          <relaxation> = expert, autolr__<keys> (benchmark.json), <study>__<keys>
          (a study's zstar.json) or groups__<keys>

Study directory: <study> = autolr_<id>[_t<T>[_b<N>]], with _t<T> when --trial-sec
is not 120 or --search-budget is set, _b<N> for --search-budget N ("." in T
becomes "p"), _gpt appended with --llm gpt, and _m-<model> with a --model other
than the default.  So quick and full runs, and runs of different LLMs, never
share results.

LLM: --llm claude (default; Anthropic API, claude-opus-5-5) or --llm gpt (OpenAI
API, gpt-5.6-sol).  --model picks another model of that API, --base-url another
endpoint (with --llm gpt: any OpenAI-compatible server such as vLLM, Ollama or
LiteLLM, called through Chat Completions), --reasoning-effort the reasoning
setting (default high; none for models without one).  For example:

    python tools/autolr.py all my_cfl --llm gpt --model Qwen/Qwen3-32B \\
        --base-url http://localhost:8000/v1 --reasoning-effort none

Needs: Julia + a Gurobi license (LR engine), and an LLM key for phase1 (policy
3/4) and phase3: ANTHROPIC_API_KEY, or OPENAI_API_KEY with --llm gpt (any
non-empty value for a local server without authentication), from the
environment, the repository's .env or ~/.config/autolr/<anthropic|openai>_api_key.
Check the benchmark first with tools/check_benchmark.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import _common
from _common import (LR_SUBPROBLEM_SOLVER, REPO, classify_lr_failure, describe, families_to_groups, get,
                     inspect_model, name_families, relevant_error_line, run_lr_command, unbounded_note)
from llm.profiles import DEFAULT_MODELS, REASONING_EFFORTS, is_default_model, model_suffix

RUN_POLICIES = REPO / "experiments" / "relaxation_design" / "run_policies.sh"
SELECT = REPO / "experiments" / "relaxation_design" / "select_relaxation.py"
RUN_SPLIT = REPO / "experiments" / "primal_heuristic" / "run_split.py"
SOLVE_NPZ = REPO / "lr_engine" / "solve_npz.jl"
RELAX_RESULTS = REPO / "results" / "relaxation_design"
PH_RESULTS = REPO / "results" / "primal_heuristic"
SCORE_RESULTS = REPO / "results" / "score"
DOTENV = REPO / ".env"
KEY_DIR = Path.home() / ".config" / "autolr"

POLICY_TAGS = {1: "p1_random_random", 2: "p2_random_bo", 3: "p3_llm_bo", 4: "p4_llm_llm"}
POLICY_HELP = {1: "random pool + random search", 2: "random pool + BO search",
               3: "LLM pool + BO search", 4: "LLM pool + LLM search (the Relaxation Design Agent)"}
LLMS = {"claude": {"provider": "anthropic", "key_env": "ANTHROPIC_API_KEY", "suffix": ""},
        "gpt": {"provider": "openai", "key_env": "OPENAI_API_KEY", "suffix": "_gpt"}}
LLM_FILE = "llm.json"
PAPER_SPLITS = ("validation", "heldout")
PAPER_TRIAL_SEC = 120.0
QUICK = {"reps": 1, "trial_sec": 30.0, "search_budget": 4}
REFERENCE_SEC = 120.0

COST_MODEL = "Claude Opus 5.5"
PHASE3_COST_USD = 7.0

PHASE1_RUN_USD = 0.64
PHASE1_STAGE1_USD = 0.04
PAPER_FAMILY_COUNTS = (5, 5, 6, 6, 6, 7, 9, 9, 9, 10, 7, 15, 7, 5, 7, 19, 19, 10, 22, 10)


def rel(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def study(bench, args) -> str:
    trial = getattr(args, "trial_sec", None) or PAPER_TRIAL_SEC
    budget = getattr(args, "search_budget", None)
    name = f"autolr_{bench.id}"
    if trial != PAPER_TRIAL_SEC or budget:
        name += f"_t{trial:g}" + (f"_b{budget}" if budget else "")
    return name.replace(".", "p")


def study_dir_name(bench, args) -> str:
    llm = getattr(args, "llm", "claude")
    return study(bench, args) + LLMS[llm]["suffix"] + model_suffix(LLMS[llm]["provider"], getattr(args, "model", None))


def llm_model(args) -> str:
    llm = getattr(args, "llm", "claude")
    return getattr(args, "model", None) or DEFAULT_MODELS[LLMS[llm]["provider"]]


def llm_flags(args) -> str:
    llm = getattr(args, "llm", "claude")
    parts = []
    if not is_default_model(LLMS[llm]["provider"], getattr(args, "model", None)):
        parts.append(f"--model {args.model}")
    if getattr(args, "base_url", None):
        parts.append(f"--base-url {args.base_url}")
    if getattr(args, "reasoning_effort", None):
        parts.append(f"--reasoning-effort {args.reasoning_effort}")
    return " ".join(parts)


def llm_record(args) -> dict:
    llm = getattr(args, "llm", "claude")
    return {"llm": llm, "provider": LLMS[llm]["provider"], "model": llm_model(args),
            "base_url": getattr(args, "base_url", None) or None,
            "reasoning_effort": getattr(args, "reasoning_effort", None) or "high (default)"}


def arm_tag(policy: int, llm: str = "claude") -> str:
    tag = POLICY_TAGS[policy]
    return tag if llm == "claude" else "_".join("gpt" if p == "llm" else p for p in tag.split("_"))


def zstar_path(study_name: str) -> Path:
    return RELAX_RESULTS / study_name / "zstar.json"


def keys_tag(keys: list[str], limit: int = 60) -> str:
    tag = "-".join(re.sub(r"[^A-Za-z0-9_.]+", "_", str(k)) for k in keys) or "none"
    if len(tag) <= limit:
        return tag
    digest = hashlib.sha1(",".join(map(str, keys)).encode()).hexdigest()[:8]
    return f"{tag[:limit - 10].rstrip('-_')}-{digest}"


def flags_text(trial_sec: float | None, search_budget: int | None, reps: int | None = None,
               llm: str = "claude", none: str = "(no flags: the paper's protocol)", llm_opts: str = "") -> str:
    trial_sec = trial_sec or PAPER_TRIAL_SEC
    parts: list[str] = []
    if trial_sec == QUICK["trial_sec"] and search_budget == QUICK["search_budget"] and reps == 1:
        parts.append("--quick")
    else:
        if trial_sec != PAPER_TRIAL_SEC:
            parts.append(f"--trial-sec {trial_sec:g}")
        if search_budget:
            parts.append(f"--search-budget {search_budget}")
        if reps is not None and reps != 3:
            parts.append(f"--reps {reps}")
    if llm == "gpt":
        parts.append("--llm gpt")
    if llm_opts:
        parts.append(llm_opts)
    return " ".join(parts) or none


def _study_re(bench) -> re.Pattern[str]:
    base = re.escape(f"autolr_{bench.id}".replace(".", "p"))
    return re.compile(base + r"(?:_t(?P<t>[0-9p]+)(?:_b(?P<b>\d+))?)?(?P<gpt>_gpt)?(?:_m-(?P<model>[a-z0-9-]+))?")


def other_studies(bench, exclude: str | None = None) -> list[str]:
    pattern = _study_re(bench)
    lines = []
    root = RELAX_RESULTS
    for d in sorted(root.glob(f"autolr_{bench.id}*".replace(".", "p")) if root.is_dir() else []):
        match = pattern.fullmatch(d.name)
        if not d.is_dir() or not match or d.name == exclude:
            continue
        runs = [r for r in d.iterdir() if r.is_dir() and f"_{bench.id}__" in r.name and
                re.search(r"_r\d+$", r.name)]
        reps = max((int(r.name.rsplit("_r", 1)[1]) for r in runs), default=None)
        t = float(match["t"].replace("p", ".")) if match["t"] else PAPER_TRIAL_SEC
        b = int(match["b"]) if match["b"] else None
        what = [f"{len(runs)} Phase 1 run(s)"] + (["zstar.json"] if (d / "zstar.json").is_file() else [])
        llm_opts = ""
        if match["model"]:
            try:
                rec = json.loads((d / LLM_FILE).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rec = {}
            ns = argparse.Namespace(llm="gpt" if match["gpt"] else "claude", model=rec.get("model") or match["model"],
                                    base_url=rec.get("base_url"), reasoning_effort=None)
            llm_opts = llm_flags(ns)
        flags = flags_text(t, b, reps, "gpt" if match["gpt"] else "claude", llm_opts=llm_opts)
        lines.append(f"  {rel(d)}/  ({', '.join(what)})  flags: {flags}")
    return lines


def _with_other_studies(message: str, bench, exclude: str | None) -> str:
    others = other_studies(bench, exclude)
    if others:
        message += "\nOther studies of this benchmark:\n" + "\n".join(others)
    return message


def run(cmd: list[str], env: dict[str, str] | None = None, *, step: str | None = None,
        hint: str | None = None) -> None:
    step = step or Path(cmd[1] if len(cmd) > 1 else cmd[0]).name
    print("$ " + " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd=REPO, env={**os.environ, **(env or {})}, check=True)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"autolr: {step} failed (exit status {exc.returncode})"
                         + (f" -- {hint}" if hint else "")) from None
    except FileNotFoundError:
        raise SystemExit(f"autolr: {step}: cannot start {cmd[0]!r} (not on PATH?)"
                         + (" -- pass --julia <path to julia>" if "julia" in cmd[0] else "")) from None


def normalize(args) -> None:
    if getattr(args, "model", None):
        try:
            model_suffix(LLMS[args.llm]["provider"], args.model)
        except ValueError as exc:
            raise SystemExit(f"autolr: --model: {exc}") from None
    quick = getattr(args, "quick", False)
    if hasattr(args, "reps") and args.reps is None:
        args.reps = QUICK["reps"] if quick else 3
    if hasattr(args, "trial_sec") and args.trial_sec is None:
        args.trial_sec = QUICK["trial_sec"] if quick else PAPER_TRIAL_SEC
    if hasattr(args, "search_budget") and args.search_budget is None and quick:
        args.search_budget = QUICK["search_budget"]


def inspect(bench, npz: Path, julia: str) -> dict:
    print(f"(building {npz.name} with model.jl to read its constraint groups ...)", flush=True)
    try:
        return inspect_model(bench, npz, julia=julia)
    except FileNotFoundError:
        raise SystemExit(f"autolr: cannot start {julia!r} (not on PATH?) -- pass --julia") from None
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"autolr: {bench.label}: {str(exc).splitlines()[0]} -- "
                         f"run python tools/check_benchmark.py {bench.label}") from None


def sample_instance(bench, fallback: Path | None = None) -> Path:
    found = bench.instances("medium") or bench.instances()
    if found:
        return found[0]
    if fallback is not None:
        return fallback
    raise SystemExit(f"{bench.label}: no instances under {rel(bench.instances_dir)}/")


def resolve_names(bench, names: list[str], julia: str, npz: Path | None = None) -> list[str]:
    info = inspect(bench, sample_instance(bench, npz), julia)
    try:
        return _common.resolve_relax(info, names)
    except ValueError as exc:
        raise SystemExit(f"autolr: {bench.label}: {exc}") from None


def structure_check(bench, args) -> tuple[dict, list[str], list[str]]:
    cached = getattr(args, "_structure", None)
    if cached is None:
        from check_benchmark import registration_issues
        issues = registration_issues(bench) if bench.model_path.is_file() else []
        if not any(lvl == _common.ERROR for lvl, _ in issues):
            info = inspect(bench, sample_instance(bench), args.julia)
            issues += _common.structural_issues(info, bench.sense)
        else:
            info = {}
        cached = (info, [m for lvl, m in issues if lvl == _common.ERROR],
                  [m for lvl, m in issues if lvl == _common.WARNING])
        args._structure = cached
    return cached


def structure_errors_text(bench, errors: list[str], prefix: str = "!! ") -> str:
    lines = [f"{describe(bench)}: model.jl fails {len(errors)} check(s) that Phase 1 relies on:"]
    lines += [f"  ERROR: {msg}" for msg in errors]
    lines.append(f"phase1 and all refuse to start until python tools/check_benchmark.py {bench.label} "
                 "reports no errors")
    return "\n".join(prefix + line for line in lines)


def print_structure(bench, args) -> list[str]:
    if bench.split in PAPER_SPLITS and getattr(args, "_structure", None) is None:
        return []
    _, errors, warnings = structure_check(bench, args)
    _print_structure_notes(args, warnings)
    if errors:
        print(structure_errors_text(bench, errors))
    return errors


def _print_structure_notes(args, warnings: list[str]) -> None:
    if not getattr(args, "_structure_noted", False):
        for msg in warnings:
            print(f"note: {msg}")
        args._structure_noted = True


def require_structure(bench, args) -> None:
    _, errors, warnings = structure_check(bench, args)
    _print_structure_notes(args, warnings)
    if errors:
        raise SystemExit("autolr: " + structure_errors_text(bench, errors, prefix="").replace("\n", "\n        "))


def autolr_groups(bench, study_name: str) -> tuple[list[str], str]:
    path = zstar_path(study_name)
    if path.is_file():
        rec = json.loads(path.read_text(encoding="utf-8"))
        groups = rec.get("groups")
        if not groups:
            raise SystemExit(f"{rel(path)}: Phase 2 selected no relaxation ({rec.get('rule')}); "
                             "there is no z* to use")
        return [str(g) for g in groups], (f"{rel(path)} (phase2 of study {study_name}, "
                                          f"policy {rec.get('arm') or rec.get('policy')}, {rec.get('rule')})")
    stored = bench.relaxation("autolr")
    if stored:
        what = "the paper's z*" if bench.split in PAPER_SPLITS else "stored by phase2 --write"
        others = [line for line in other_studies(bench, study_name) if "zstar.json" in line]
        if others:
            print(f"note: no {rel(path)}; using benchmark.json instead. Studies with a z* of their own "
                  "(phase3: repeat their flags; apply/score: --study <directory name>):\n" + "\n".join(others))
        return stored, f"{rel(bench.dir / 'benchmark.json')} relaxations.autolr ({what})"
    if bench.split in PAPER_SPLITS and "autolr" in (bench.meta.get("relaxations") or {}):
        raise SystemExit(_with_other_studies(
            f"{bench.label}: no z*: in the paper, Phase 2 selected no relaxation for {bench.label} "
            f"(relaxations.autolr is null in benchmark.json; see its README) -- name one with "
            "--relaxation <group keys>, or run phase1 and phase2 for a z* of your own",
            bench, study_name))
    raise SystemExit(_with_other_studies(
        f"{bench.label}: no z*: neither {rel(path)} nor relaxations.autolr in benchmark.json -- "
        "run phase1 and phase2 first, with the same --quick/--trial-sec/--search-budget/--reps/--llm/--model "
        "(or name a relaxation: --relaxation <group keys>)",
        bench, study_name))


def relaxation_groups(bench, spec: str | None, julia: str, study_name: str,
                      npz: Path | None = None) -> tuple[list[str], str]:
    spec = (spec or "autolr").strip()
    if spec == "expert":
        groups = bench.relaxation("expert")
        if not groups:
            raise SystemExit(f"{bench.label} has no expert relaxation (relaxations.expert is null in "
                             f"{rel(bench.dir / 'benchmark.json')}; the held-out benchmarks have no "
                             "published one): use --relaxation autolr or group keys")
        return groups, f"{rel(bench.dir / 'benchmark.json')} relaxations.expert"
    if spec == "autolr":
        return autolr_groups(bench, study_name)
    names = [n.strip() for n in spec.split(",") if n.strip()]
    if not names:
        raise SystemExit("empty relaxation: pass group keys or family names, e.g. --relaxation c3,c4")
    return resolve_names(bench, names, julia, npz), f"--relaxation {spec}"


def _dotenv() -> dict[str, str]:
    out: dict[str, str] = {}
    if not DOTENV.is_file():
        return out
    for line in DOTENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        value = value.strip().strip("'\"")
        if value:
            out.setdefault(name.strip(), value)
    return out


def api_key_source(llm: str) -> str | None:
    name = LLMS[llm]["key_env"]
    if os.environ.get(name):
        return f"environment variable {name}"
    if name in _dotenv():
        return f"{name} in {rel(DOTENV)}"
    key_file = KEY_DIR / name.lower()
    if key_file.is_file() and key_file.stat().st_size > 0:
        return f"~/.config/autolr/{name.lower()}"
    return None


def key_status(llm: str, base_url: str | None = None) -> tuple[bool, str]:
    name = LLMS[llm]["key_env"]
    source = api_key_source(llm)
    if source:
        return True, f"API key: {name} found ({source})"
    local = (f" (a server without authentication at {base_url} accepts any value, e.g. {name}=EMPTY)"
             if base_url else "")
    return False, (f"WARNING: no {name} found (environment, {rel(DOTENV)} or ~/.config/autolr/"
                   f"{name.lower()}): the LLM steps would stop at their first call{local}")


def child_env_with_dotenv() -> dict[str, str]:
    return {k: v for k, v in _dotenv().items() if k not in os.environ}


def family_count(bench, julia: str, info: dict | None = None) -> int:
    from benchmarks.registry import structure_dir
    from llm.common import family_of
    medium = bench.instances("medium")
    graph = structure_dir(bench.id, medium[0]) / "graphs.json" if medium else None
    if graph is not None and graph.is_file():
        names = json.loads(graph.read_text()).get("con_names") or []
        return len({family_of(n) for n in names})
    if isinstance(bench.meta.get("num_constraint_families"), int):
        return int(bench.meta["num_constraint_families"])
    return len(name_families(info if info is not None else inspect(bench, sample_instance(bench), julia)))


def stage2_rounds(m: int, search_budget: int | None = None) -> int:
    full = max(2 * m - 3, 0)
    return min(full, search_budget) if search_budget else full


def stage2_calls(rounds: int) -> int:
    return 1 + 2 * rounds if rounds else 0


def paper_family_counts() -> list[int]:
    from benchmarks.registry import all_benchmarks
    ms = [int(b.meta["num_constraint_families"]) for b in all_benchmarks()
          if b.split in PAPER_SPLITS and re.fullmatch(r"[PT]\d\d", b.label)
          and isinstance(b.meta.get("num_constraint_families"), int)]
    return ms or list(PAPER_FAMILY_COUNTS)


def stage2_call_usd() -> float:
    ms = paper_family_counts()
    mean_calls = sum(stage2_calls(stage2_rounds(m)) for m in ms) / len(ms)
    return (PHASE1_RUN_USD - PHASE1_STAGE1_USD) / mean_calls


def phase1_cost_per_run(policy: int, m: int, search_budget: int | None = None) -> float:
    if policy in (1, 2):
        return 0.0
    if policy == 3:
        return PHASE1_STAGE1_USD
    return PHASE1_STAGE1_USD + stage2_call_usd() * stage2_calls(stage2_rounds(m, search_budget))


def missing_references(bench, level: str | None = None) -> int:
    from benchmarks.registry import structure_dir
    return sum(not (structure_dir(bench.id, p) / "direct_solve.json").is_file() for p in bench.instances(level))


ESTIMATE_PHASES = ("reference", "phase1", "phase2", "phase3")


def cmd_estimate(args, bench, phases: tuple[str, ...] = ESTIMATE_PHASES) -> dict:
    reps, policy, jobs = getattr(args, "reps", None) or 3, getattr(args, "policy", 4), getattr(args, "jobs", 1)
    generations, variants = getattr(args, "generations", 1), getattr(args, "variants", "lr")
    n_med, n_hard = len(bench.instances("medium")), len(bench.instances("hard"))
    errors = print_structure(bench, args) if "phase1" in phases else []
    structure = getattr(args, "_structure", None)
    m = family_count(bench, args.julia, info=structure[0] if structure else None)
    rounds = stage2_rounds(m, args.search_budget)
    evals = 3 + rounds
    runs = n_med * reps
    stall =int((bench.meta.get("search") or {}).get("stall_patience") or 0)
    ref_level = None if "phase3" in phases else "medium"
    n_ref = missing_references(bench, ref_level)
    n_ref_all = n_med + n_hard if ref_level is None else n_med
    ref_what = "instances" if ref_level is None else "medium instances"
    variants = [v for v in variants.split(",") if v]
    gens = generations * len(variants)
    rows = {
        "reference": (0.0, f"Gurobi {REFERENCE_SEC:g} s on {n_ref} of {n_ref_all} {ref_what}"
                           + (" (the others have one)" if 0 < n_ref < n_ref_all else
                              " (all have one)" if n_ref == 0 else "")),
        "phase1": (runs * phase1_cost_per_run(policy, m, args.search_budget),
                   f"{runs} runs (policy {policy}) x <= {evals} LR evaluations of {args.trial_sec:g} s "
                   f"(3 + {rounds} Stage 2 rounds"
                   + (f"; the stall rule (stall_patience {stall}) may stop a run earlier" if stall else "")
                   + f"), --jobs {jobs}"),
        "phase2": (0.0, f"majority: nothing to run; else <= {runs} final masks x {n_med} medium instances "
                        f"of {args.trial_sec:g} s (cached cells are skipped)"),
        "phase3": (gens * PHASE3_COST_USD,
                   f"{gens} generation(s) ({','.join(variants)}) + {n_med + n_hard} LR captures "
                   f"+ hard-instance replays"),
    }
    shown = [ph for ph in ESTIMATE_PHASES if ph in phases]
    est = {"m": m, "evals": evals, "runs": runs, "rounds": rounds, "n_references": n_ref,
           **{f"{ph}_usd": rows[ph][0] for ph in shown}, "total_usd": sum(rows[ph][0] for ph in shown)}
    usd = lambda x: f"~${x:.2f}" if x else "-"  # noqa: E731
    print(f"{describe(bench)}: m = {m} constraint families, {n_med} medium + {n_hard} hard instances; "
          f"study {study_dir_name(bench, args)}")
    print(f"  {'':<10} {'API':<9} work")
    for ph in shown:
        cost, what = rows[ph]
        print(f"  {ph.replace('phase', 'phase '):<10} {usd(cost):<9} {what}")
    if len(shown) > 1:
        print(f"  {'total':<10} {usd(est['total_usd'])}")
    print("  Run and evaluation counts are upper bounds; the evaluation cache skips repeated masks.")
    if any(rows[ph][0] for ph in shown):
        print(f"  API costs are {COST_MODEL} figures: Phase 1 ${PHASE1_RUN_USD} per policy-4 run on average over "
              f"the paper's benchmarks, scaled by this benchmark's Stage 2 rounds; Phase 3 "
              f"${PHASE3_COST_USD:g} per generation.")
        if getattr(args, "llm", "claude") != "claude" or getattr(args, "model", None) or getattr(args, "base_url", None):
            print(f"  {llm_model(args)}: these costs were measured with {COST_MODEL}; the cost of this model "
                  "was not measured and can differ.")
    if "phase3" in shown and getattr(args, "quick", False):
        print(f"  --quick shortens Phase 1 and 2; Phase 3 still generates {gens} full program(s) "
              f"(~${PHASE3_COST_USD:g} each). For a cheap first look, "
              "run phase1 and phase2 with --quick and stop there.")
    if errors:
        print(f"!! {describe(bench)}: {len(errors)} structural error(s) above: phase1 and all would refuse to "
              f"start (m = {m} is not meaningful until they are fixed) -- python tools/check_benchmark.py "
              f"{bench.label}")
    est["structure_errors"] = errors
    return est


def cmd_reference(args, bench) -> None:
    instances = bench.instances(args.level) if args.level else None
    ensure_references(bench, args.julia, seconds=args.seconds, force=args.force, instances=instances)


def reference_path(bench, npz: Path) -> Path:
    from benchmarks.registry import structure_dir
    return structure_dir(bench.id, npz) / "direct_solve.json"


def ensure_references(bench, julia: str, seconds: float = REFERENCE_SEC, force: bool = False,
                      instances: list[Path] | None = None) -> None:
    for npz in bench.instances() if instances is None else instances:
        out = reference_path(bench, npz)
        if out.is_file() and not force:
            print(f"exists  {rel(out)}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        run([julia, str(SOLVE_NPZ), str(npz), str(out), f"--paper-id={bench.id}",
             f"--time-limit={seconds:g}", "--threads=0"],
            step=f"Gurobi reference solve of {npz.name}",
            hint=f"check Julia and the Gurobi license (python tools/check_benchmark.py {bench.label} --gurobi)")
        rec = json.loads(out.read_text())
        print(f"        {npz.name}: {rec.get('termination_status')} obj={rec.get('objective_value')} "
              f"gap={rec.get('relative_gap')}")


def cmd_phase1(args, bench) -> None:
    keys = [f"{bench.id}__medium__{p.stem}" for p in bench.instances("medium")]
    if not keys:
        raise SystemExit(f"{bench.id}: no medium instances (instances/medium/*.npz)")
    require_structure(bench, args)
    env = {"PHASE1_STUDY": study(bench, args), "REPS": str(args.reps), "JOBS": str(args.jobs),
           "PYTHON": sys.executable, "PHASE1_NO_EXTRAS": "1"}
    if args.trial_sec != PAPER_TRIAL_SEC:
        env["PHASE1_TRIAL_SEC"] = f"{args.trial_sec:g}"
    if args.search_budget:
        env["PHASE1_SEARCH_BUDGET"] = str(args.search_budget)
    if args.model:
        env["PHASE1_MODEL"] = args.model
    if args.base_url:
        env["PHASE1_BASE_URL"] = args.base_url
    if args.reasoning_effort:
        env["PHASE1_REASONING_EFFORT"] = args.reasoning_effort
    root = RELAX_RESULTS / study_dir_name(bench, args)
    if args.policy in (3, 4):
        record_llm(root, args)
    run(["bash", str(RUN_POLICIES), "--llm", args.llm, str(args.policy), ",".join(keys)], env,
        step="phase1 (run_policies.sh)",
        hint=f"the log above has the cause; completed runs under {rel(root)}/ are kept, rerun the same "
             "command to resume")
    if args.policy in (3, 4):
        check_llm_answered(root, arm_tag(args.policy, args.llm), bench.id, args)
    print(f"Phase 1 runs: {rel(root)}/  -- next: python tools/autolr.py phase2 {bench.label} "
          + flags_text(args.trial_sec, args.search_budget, args.reps, args.llm, none="",
                       llm_opts=llm_flags(args)))


def llm_failures(root: Path, arm: str, bench_id: str) -> list[tuple[Path, str]]:
    out = []
    for d in sorted(root.glob(f"{arm}_{bench_id}__medium__*_r*")) if root.is_dir() else []:
        states = sorted(d.glob("attempt_*/experiment_state.json"))
        try:
            errors = json.loads(states[-1].read_text(encoding="utf-8")).get("errors") or [] if states else []
        except (OSError, ValueError):
            continue
        message = next((str(e.get("message", "")) for e in errors if isinstance(e, dict)
                        and str(e.get("message", "")).startswith("LLM initial pool failed")), None)
        if message:
            out.append((d, message))
    return out


def check_llm_answered(root: Path, arm: str, bench_id: str, args) -> None:
    failed = llm_failures(root, arm, bench_id)
    if not failed:
        return
    runs = sum(1 for d in root.glob(f"{arm}_{bench_id}__medium__*_r*") if d.is_dir())
    text = (f"{len(failed)} of {runs} Phase 1 run(s) got no answer from the LLM ({llm_model(args)}"
            + (f" at {args.base_url}" if args.base_url else "") + f"): {failed[0][1][:300]}\n"
            "These runs count as finished and are skipped when phase1 runs again. Check --llm, --model, "
            "--base-url and the API key, delete the runs, and run phase1 again:\n"
            + "\n".join(f"  rm -r {rel(d)}" for d, _ in failed))
    if len(failed) == runs:
        raise SystemExit("autolr: " + text)
    print("!! " + text)


def record_llm(root: Path, args) -> None:
    path = root / LLM_FILE
    current = llm_record(args)
    try:
        before = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = None
    if before is not None:
        changed = [k for k in ("base_url", "reasoning_effort") if before.get(k) != current[k]]
        if changed:
            print(f"note: {rel(path)} records " + ", ".join(f"{k}={before.get(k)!r}" for k in changed)
                  + "; this run uses " + ", ".join(f"{k}={current[k]!r}" for k in changed)
                  + " (runs of both settings share the study)")
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def phase1_runs(root: Path, arm: str, bench_id: str) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for d in root.glob(f"{arm}_{bench_id}__medium__*_r*") if root.is_dir() else []:
        key, _, rep = d.name[len(arm) + 1:].rpartition("_r")
        if d.is_dir() and rep.isdigit():
            out.setdefault(key, set()).add(int(rep))
    return out


def check_phase1_runs(bench, args) -> tuple[Path, str]:
    name = study_dir_name(bench, args)
    root, arm = RELAX_RESULTS / name, arm_tag(args.policy, args.llm)
    same = "run phase1 with the same --quick/--trial-sec/--search-budget/--reps/--llm/--model first"
    runs = phase1_runs(root, arm, bench.id)
    if not runs:
        raise SystemExit(_with_other_studies(
            f"autolr: no Phase 1 runs ({arm}) of {bench.id} under {rel(root)}/ -- {same}", bench, name))
    short = {k: sorted(v) for k, v in runs.items() if not set(range(1, args.reps + 1)) <= v}
    if short:
        key, reps = next(iter(short.items()))
        raise SystemExit(f"autolr: phase2 --reps {args.reps} needs r1..r{args.reps} of every medium instance, "
                         f"but {rel(root)}/ has r{reps} of {key} -- pass the --reps (or --quick) phase1 used")
    return root, arm


def cmd_phase2(args, bench) -> None:
    root, arm = check_phase1_runs(bench, args)
    name = root.name
    run([sys.executable, str(SELECT), "--paper", bench.id, "--results-root", str(root),
         "--arm", arm, "--reps", str(args.reps)],
        step="phase2 (select_relaxation.py)",
        hint=f"Phase 2 reads the {arm} runs r1..r{args.reps} under {rel(root)}/: run phase1 with the same "
             "--quick/--trial-sec/--search-budget/--reps and let every run finish")
    finals = root / "_finals" / f"finals_{bench.id}.json"
    record = json.loads(finals.read_text())
    selected = record.get("selected")
    out = zstar_path(name)
    zstar = {"benchmark": bench.id, "label": bench.label, "study": name, "policy": args.policy, "arm": arm,
             "llm": args.llm, "model": llm_model(args) if args.policy in (3, 4) else None, "reps": args.reps, "trial_sec": args.trial_sec, "search_budget": args.search_budget,
             "rule": record.get("rule"), "runs": record.get("runs"), "votes": None, "families": None,
             "groups": None, "finals": rel(finals),
             "created": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")}
    if selected:
        families = list(selected["families"])
        try:
            keys = families_to_groups(families, inspect(bench, sample_instance(bench), args.julia))
        except ValueError as exc:
            raise SystemExit(f"autolr: {bench.label}: {exc}") from None
        zstar.update(votes=selected.get("votes"), families=families, groups=keys)
    out.write_text(json.dumps(zstar, indent=2) + "\n", encoding="utf-8")
    if not selected:
        print(f"{bench.id}: no relaxation selected ({record.get('rule')}); recorded in {rel(out)}")
        return
    print(f"z* ({record['rule']}, {selected['votes']}/{record['runs']} runs): families {families}"
          f" -> model.jl group keys {keys}")
    print(f"wrote {rel(out)} (phase3 with the same flags uses it"
          + (")" if name == f"autolr_{bench.id}" else f"; apply/score with --study {name})"))
    write_benchmark_json(args, bench, keys, out)


def write_benchmark_json(args, bench, keys: list[str], zstar_file: Path) -> None:
    meta_path = bench.dir / "benchmark.json"
    if not args.write:
        print(f"benchmark.json unchanged (--write also stores z* as relaxations.autolr in {rel(meta_path)})")
        return
    if bench.split in PAPER_SPLITS and not getattr(args, "force", False):
        print(f"kept the paper's z* in {rel(meta_path)} (relaxations.autolr = {bench.relaxation('autolr')}); "
              f"yours is in {rel(zstar_file)}. To replace the paper's: --write --force")
        return
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {"id": bench.id}
    meta.setdefault("relaxations", {})["autolr"] = keys
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote relaxations.autolr = {keys} to {rel(meta_path)}")


class Phase3Relaxation:
    def __init__(self, label: str, groups: list[str], out: Path, source: str):
        self.label, self.groups, self.out, self.source = label, groups, out, source


def phase3_relaxation(args, bench) -> Phase3Relaxation:
    spec = (args.relaxation or "autolr").strip()
    name = study_dir_name(bench, args)
    if spec in ("autolr", "expert"):
        groups, source = (autolr_groups(bench, name) if spec == "autolr" else
                          relaxation_groups(bench, "expert", args.julia, name))
        return Phase3Relaxation(spec, groups, PH_RESULTS / name, source)
    groups, source = relaxation_groups(bench, spec, args.julia, name)
    return Phase3Relaxation("autolr", groups, PH_RESULTS / f"{name}_groups_{keys_tag(groups)}", source)


def phase3_command(args, bench, relax: Phase3Relaxation) -> tuple[list[str], Path]:
    out = relax.out
    cmd = [sys.executable, "-u", str(RUN_SPLIT), "--only", bench.id, "--relaxations", relax.label,
           "--reps", str(args.generations), "--variants", args.variants, "--output-dir", str(out),
           "--evaluation-time", f"{args.trial_sec:g}", "--recovery-budget", f"{args.recovery_sec:g}",
           "--provider", LLMS[args.llm]["provider"], "--model", llm_model(args)]
    if args.base_url:
        cmd += ["--base-url", args.base_url]
    if args.reasoning_effort:
        cmd += ["--reasoning-effort", args.reasoning_effort]
    if relax.label == "autolr" and relax.groups:
        cmd += ["--autolr-groups", ",".join(relax.groups)]
    if not args.baselines:
        cmd += ["--methods", "agent"]
    if getattr(args, "regenerate", False):
        cmd += ["--force-generation", "--force-evaluation"]
    return cmd + ["--execute"], out


def phase3_groups(args, bench) -> Phase3Relaxation:
    relax = phase3_relaxation(args, bench)
    print(f"Phase 3 relaxation {args.relaxation} = {relax.groups}  (from {relax.source})"
          + ("" if relax.out == PH_RESULTS / study_dir_name(bench, args) else f"  -> {rel(relax.out)}/"))
    return relax


def cmd_phase3(args, bench) -> None:
    relax = phase3_groups(args, bench)
    ok, text = key_status(args.llm, args.base_url)
    if not ok:
        raise SystemExit(text.replace("WARNING: ", "autolr: ") + " -- Phase 3 needs it")
    ensure_references(bench, args.julia)
    cmd, out = phase3_command(args, bench, relax)
    env = child_env_with_dotenv()
    run(cmd, env, step="phase3 (run_split.py)",
        hint=f"the log above has the cause (LLM key: {LLMS[args.llm]['key_env']}); finished steps under "
             f"{rel(out)}/ are kept, rerun the same command to resume")
    programs = sorted(out.glob(f"{bench.id}/{relax.label}/lr/r*/generated_*.jl"))
    print("generated programs P*:" if programs else "no generated program found")
    for p in programs:
        print(f"  {rel(p)}")


def dry_run(args, bench) -> int:
    est = cmd_estimate(args, bench, {"phase1": ("reference", "phase1"), "phase3": ("reference", "phase3")}.get(
        args.cmd, ESTIMATE_PHASES))
    needs_llm = args.cmd in ("phase3", "all") or getattr(args, "policy", 4) in (3, 4)
    if needs_llm:
        print(key_status(args.llm, args.base_url)[1])
    if args.cmd == "phase3":
        relax = phase3_groups(args, bench)
        print("would run: " + " ".join(phase3_command(args, bench, relax)[0]))
    elif (args.cmd == "phase1" or args.cmd == "all") and not est.get("structure_errors"):
        print(f"would write Phase 1 runs to {rel(RELAX_RESULTS / study_dir_name(bench, args))}/")
    if est.get("structure_errors") and args.cmd in ("phase1", "all"):
        print(f"(dry run: nothing started; {args.cmd} would refuse to start: fix the structural error(s) above)")
        return 1
    print("(dry run: nothing started)")
    return 0


def relaxation_tag(spec: str, groups: list[str], study_name: str) -> str:
    spec = (spec or "autolr").strip()
    if spec == "expert":
        return "expert"
    if spec == "autolr":
        base = study_name if zstar_path(study_name).is_file() else "autolr"
        return f"{base}__{keys_tag(groups)}"
    return f"groups__{keys_tag(groups)}"


def relaxation_study(spec: str, study_name: str) -> str | None:
    return study_name if (spec or "autolr").strip() == "autolr" and zstar_path(study_name).is_file() else None


def cmd_apply(args, bench) -> None:
    npz = Path(args.instance).resolve()
    if not npz.is_file():
        raise SystemExit(f"autolr: no such instance file: {args.instance}")
    study_name = args.study or f"autolr_{bench.id}"
    spec = (args.relaxation or "autolr").strip()
    relax, source = relaxation_groups(bench, spec, args.julia, study_name, npz)
    print(f"relaxation {relax}  (from {source})")
    cfg = {
        "paper_id": bench.id, "instance_path": str(npz), "paper_json_path": str(bench.expert_json_path),
        "algorithm": "bundle", "relaxation": {"strategy": "families", "families": {"names": relax}},
        "subproblem_solver": dict(LR_SUBPROBLEM_SOLVER), "multiplier_init": {"method": "zero"},
        "bundle": {}, "termination": {"max_time_sec": args.seconds},
        "primal_recovery": {"enabled": False}, "report_initial_unbounded": True, "verbose": False,
    }
    program = None
    if args.program:
        program = Path(args.program).resolve()
        if not program.is_file():
            raise SystemExit(f"autolr: no such program file: {args.program}")
        cfg["primal_recovery"] = {"enabled": False, "at_end": True, "method": "agent_generated",
                                  "generated_file": str(program), "max_runtime_sec": args.recovery_sec}
    if args.output:
        out = Path(args.output).resolve()
    else:
        name = npz.stem + (f"__{program.stem}" if program else "")
        out = REPO / "results" / "apply" / bench.id / relaxation_tag(spec, relax, study_name) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cpath = out.with_name(out.stem + ".config.json")
    cpath.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    out.unlink(missing_ok=True)
    run(run_lr_command(args.julia, cpath, out), step="LR run (run_lr.jl)",
        hint=f"config {rel(cpath)}; check the model and the relaxation with python tools/check_benchmark.py "
             f"{bench.label} --lr 30 --relax {','.join(relax)}")
    res = json.loads(out.read_text())
    res["autolr_apply"] = {"benchmark": bench.id, "instance": rel(npz), "relaxation": spec, "groups": relax,
                           "source": source, "study": relaxation_study(spec, study_name),
                           "program": rel(program) if program else None, "config": rel(cpath),
                           "seconds": args.seconds, "recovery_sec": args.recovery_sec if program else None,
                           "created": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")}
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"dual bound {res.get('best_dual_value')} after {res.get('wall_time_sec') or 0:.1f}s "
          f"({res.get('iters')} iterations, {res.get('termination_reason')})")
    note = unbounded_note(res)
    if note:
        print(f"  {note}")
    final = (res.get("bundle") or {}).get("final_primal_recovery") or {}
    if args.program:
        obj, dual = final.get("objective_value"), res.get("best_dual_value")
        gap = (abs(obj - dual) / max(abs(obj), 1e-9)) if final.get("is_feasible") and dual is not None else None
        print(f"primal (P*): feasible={final.get('is_feasible')} objective={obj} "
              f"call={final.get('recovery_wall_sec', 0):.1f}s"
              + ("" if gap is None else f"  primal-dual gap {100 * gap:.2f}%"))
    print(f"result: {rel(out)}  (config: {rel(cpath)})")


def select_instances(bench, level: str, spec: str | None) -> list[Path]:
    found = bench.instances(level)
    if not found:
        raise SystemExit(f"{bench.label}: no {level} instances")
    if not spec:
        return found
    chosen: list[Path] = []
    for token in (t.strip() for t in spec.split(",") if t.strip()):
        if token.isdigit():
            k = int(token)
            if not 1 <= k <= len(found):
                raise SystemExit(f"--instances {token}: {bench.label} has {len(found)} {level} instances "
                                 f"(1-{len(found)})")
            chosen.append(found[k - 1])
        else:
            match = [p for p in found if token in (p.name, p.stem)]
            if not match:
                raise SystemExit(f"--instances {token}: not one of {[p.name for p in found]}")
            chosen.append(match[0])
    return list(dict.fromkeys(chosen))


def lr_protocol(bench) -> dict:
    if bench.lr_config_path.is_file():
        cfg = json.loads(bench.lr_config_path.read_text(encoding="utf-8"))
    else:
        cfg = {"algorithm": "bundle", "subproblem_solver": {"solver_type": "gurobi"},
               "multiplier_init": {"method": "zero"}, "bundle": {}, "termination": {}}
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def reference_value(bench, npz: Path) -> float | None:
    try:
        value = json.loads(reference_path(bench, npz).read_text(encoding="utf-8")).get("objective_value")
    except (OSError, ValueError):
        return None
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


SUBPROBLEM_FAILURES = ("subproblem_unbounded", "subproblem_timeout", "subproblem_failed")


def score_result(result: dict, horizon: float, reference: float | None) -> dict:
    from autolr.core.metrics import compute_dual_auc
    status, termination = str(result.get("status", "unknown")), str(result.get("termination_reason", ""))
    row = {"termination_reason": termination, "iters": result.get("iters"),
           "wall_time_sec": result.get("wall_time_sec"), "reference_U_I": reference,
           "dual_auc": None, "final_dual_bound": None, "first_bound_time_sec": None, "failure": None,
           "partial": None}
    if status != "ok":
        row["failure"] = f"LR result status={status!r}"
    elif termination == "weak_duality_violated":
        row["failure"] = "weak duality violated: the bounds are not certified"
    if row["failure"]:
        row["dual_auc"] = 0.0
        return row
    auc = compute_dual_auc(result.get("dual_history") or [], result.get("iter_time_history") or [],
                           horizon=horizon, objective_sense=str(result.get("objective_sense", "Min")),
                           reference_bound=reference)
    note = unbounded_note(result)
    if not auc["valid"]:
        why = (f"{termination}: no bound before the subproblem failed" if termination in SUBPROBLEM_FAILURES
               else auc["reason"])
        row.update(dual_auc=0.0, failure=why + (f"; {note}" if note else ""))
        return row
    if termination in SUBPROBLEM_FAILURES:
        row["partial"] = (f"stopped on {termination}; Dual AUC counts the bounds until then"
                          + (f"; {note}" if note else ""))
    row.update(final_dual_bound=auc["final_dual_bound"], first_bound_time_sec=auc.get("first_bound_time_sec"),
               dual_auc=auc["normalized_dual_auc"])
    return row


def failed_run_row(returncode: int | None, output: str, horizon: float, reference: float | None) -> dict:
    category = classify_lr_failure(returncode, output, "")
    line = relevant_error_line(output)
    return {"termination_reason": None, "iters": None, "wall_time_sec": None, "reference_U_I": reference,
            "dual_auc": 0.0, "final_dual_bound": None, "first_bound_time_sec": None, "partial": None,
            "failure": f"{category}: run_lr.jl exited with status {returncode} without a result"
                       + (f" -- {line}" if line else "")}


def run_lr_logged(cmd: list[str], env: dict[str, str], log: Path) -> tuple[int, str]:
    print("$ " + " ".join(cmd), flush=True)
    chunks: list[str] = []
    try:
        with subprocess.Popen(cmd, cwd=REPO, env={**os.environ, **env}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                chunks.append(line)
            returncode = proc.wait()
    except FileNotFoundError:
        raise SystemExit(f"autolr: cannot start {cmd[0]!r} (not on PATH?) -- pass --julia <path to julia>") from None
    output = "".join(chunks)
    log.write_text(output, encoding="utf-8")
    return returncode, output


def instance_subset(bench, level: str, chosen: list[Path]) -> tuple[list[int] | None, str]:
    found = bench.instances(level)
    if set(chosen) == set(found):
        return None, ""
    positions = sorted(found.index(p) + 1 for p in chosen)
    return positions, "_i" + "-".join(map(str, positions))


def cmd_score(args, bench) -> dict:
    study_name = args.study or f"autolr_{bench.id}"
    instances = select_instances(bench, args.level, args.instances)
    spec = args.relaxation.strip()
    groups, source = relaxation_groups(bench, spec, args.julia, study_name)
    positions, subset = instance_subset(bench, args.level, instances)
    n_level = len(bench.instances(args.level))
    out_dir = (SCORE_RESULTS / bench.id / relaxation_tag(spec, groups, study_name)
               / (f"{args.level}_{args.seconds:g}s".replace(".", "p") + subset))
    print(f"{describe(bench)} {args.level}: relaxation {spec} = {groups} (from {source}), "
          f"T = {args.seconds:g} s, {len(instances)} of {n_level} instance(s)")
    ensure_references(bench, args.julia, instances=instances)
    protocol = lr_protocol(bench)
    env = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    rows = []
    for k, npz in enumerate(instances, start=1):
        run_dir = out_dir / npz.stem
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = {**protocol, "paper_id": bench.id, "instance_path": str(npz),
               "paper_json_path": str(bench.expert_json_path), "algorithm": "bundle",
               "relaxation": {"strategy": "families", "families": {"names": groups}},
               "subproblem_solver": {**(protocol.get("subproblem_solver") or {}), **LR_SUBPROBLEM_SOLVER},
               "multiplier_init": {"method": "zero"},
               "termination": {**(protocol.get("termination") or {}), "max_time_sec": args.seconds},
               "primal_recovery": {"enabled": False}, "report_initial_unbounded": True, "verbose": False}
        cpath, rpath, log = run_dir / "config.json", run_dir / "result.json", run_dir / "run.log"
        cpath.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        rpath.unlink(missing_ok=True)
        print(f"-- LR run {k}/{len(instances)}: {npz.name}", flush=True)
        returncode, output = run_lr_logged(run_lr_command(args.julia, cpath, rpath), env, log)
        reference = reference_value(bench, npz)
        result = None
        if rpath.is_file():
            try:
                result = json.loads(rpath.read_text(encoding="utf-8"))
            except ValueError:
                result = None
        if returncode != 0 or result is None:
            row = failed_run_row(returncode, output, args.seconds, reference)
            print(f"   failed: {row['failure']}  (log: {rel(log)})")
        else:
            row = score_result(result, args.seconds, reference)
        rows.append({"instance": npz.name, **row, "result": rel(rpath) if result is not None else None,
                     "log": rel(log)})
    scored = [r["dual_auc"] for r in rows if r["dual_auc"] is not None]
    mean = sum(scored) / len(scored) if len(scored) == len(rows) else None
    failed = [{"instance": r["instance"], "failure": r["failure"]} for r in rows if r["failure"]]
    fmt = lambda x, f: format("-", ">" + re.match(r"\d*", f).group()) if x is None else format(x, f)  # noqa: E731
    print(f"\n{'instance':<34} {'Dual AUC':>8} {'final bound':>14} {'U_I':>14} {'bound/U_I':>9} "
          f"{'1st bound':>9} {'iters':>5}  termination")
    for r in rows:
        ratio = (r["final_dual_bound"] / r["reference_U_I"]
                 if r["final_dual_bound"] is not None and r["reference_U_I"] else None)
        r["bound_ratio"] = ratio
        print(f"{r['instance']:<34} {fmt(r['dual_auc'], '8.4f')} {fmt(r['final_dual_bound'], '14.6g')} "
              f"{fmt(r['reference_U_I'], '14.6g')} {fmt(ratio, '9.4f')} "
              f"{fmt(r['first_bound_time_sec'], '8.1f') + ('s' if r['first_bound_time_sec'] is not None else ' ')}"
              f" {fmt(r['iters'], '5d')}  {r['termination_reason'] or 'no result'}"
              + ("  FAILED (scored 0)" if r["failure"] else "")
              + (f"  ({r['partial']})" if r.get("partial") else ""))
    covers = (f"all {n_level} {args.level} instances" if positions is None else
              f"{len(instances)} of {n_level} {args.level} instances (#{', #'.join(map(str, positions))}), "
              "not the whole level")
    print(f"{'mean':<34} {fmt(mean, '8.4f')}   over {covers}"
          + ("" if mean is not None else
             "   (an instance has no Gurobi incumbent U_I, so its Dual AUC is not normalized)"))
    if failed:
        print(f"{len(failed)} failed LR run(s), scored 0 as in Phase 1:")
        for f in failed:
            print(f"  {f['instance']}: {f['failure']}")
        print(f"  diagnose with python tools/check_benchmark.py {bench.label} --lr 30 --relax {','.join(groups)}")
    summary = {"benchmark": bench.id, "label": bench.label, "relaxation": spec, "relaxation_spec": spec,
               "groups": groups, "source": source, "study": relaxation_study(spec, study_name),
               "level": args.level, "horizon_sec": args.seconds,
               "reference": f"Gurobi {REFERENCE_SEC:g} s incumbent (direct_solve.json)",
               "instance_subset": None if positions is None else [p.name for p in instances],
               "instance_positions": positions, "full_level": positions is None,
               "n_level_instances": n_level, "mean_covers": covers,
               "instances": rows, "mean_dual_auc": mean, "failed_instances": failed,
               "created": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
               "note": "Dual AUC integrates the dual bound over wall-clock time: it varies slightly "
                       "with machine speed and load. A failed LR run (no bound) scores 0, as in Phase 1."}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {rel(out_dir / 'summary.json')}")
    print("Dual AUC integrates the bound over wall-clock time, so it varies slightly with machine speed "
          "and load; run nothing else meanwhile.")
    return summary


class _Defaults(argparse.HelpFormatter):
    def _get_help_string(self, action):
        text = action.help or ""
        if ("%(default)" in text or not action.option_strings
                or action.default in (None, False, argparse.SUPPRESS)):
            return text
        return text + " (default: %(default)s)"


class _Help(_Defaults, argparse.RawDescriptionHelpFormatter):
    pass


class _SubHelp(_Defaults):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=_Help)
    parser.add_argument("--julia", default="julia", help="Julia executable")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--julia", default=argparse.SUPPRESS, help="Julia executable (default: julia)")
    common.add_argument("benchmark", help="benchmark id or folder name (e.g. P04, my_cfl)")

    study_opts = argparse.ArgumentParser(add_help=False)
    g = study_opts.add_argument_group("study (repeat the same values on phase1, phase2 and phase3)")
    g.add_argument("--quick", action="store_true",
                   help="cheap Phase 1 and 2, not the paper's protocol: --reps 1 --trial-sec 30 --search-budget 4 "
                        "(Phase 3 still generates a full program, ~$7)")
    g.add_argument("--trial-sec", type=float, default=None, metavar="SEC",
                   help="LR budget T of every evaluation, also the Dual AUC horizon "
                        "(default: 120, the paper's; 30 with --quick)")
    g.add_argument("--search-budget", type=int, default=None, metavar="N",
                   help="cap on the Stage 2 evaluations of a run (default: 2m-3, the paper's; 4 with --quick)")
    g.add_argument("--llm", choices=sorted(LLMS), default="claude",
                   help="LLM API of the agents: claude (Anthropic, ANTHROPIC_API_KEY) or gpt (OpenAI or an "
                        "OpenAI-compatible server, OPENAI_API_KEY; results in <study>_gpt)")
    g.add_argument("--model", default=None, metavar="NAME",
                   help=f"model of the --llm API (default: {DEFAULT_MODELS['anthropic']} for claude, "
                        f"{DEFAULT_MODELS['openai']} for gpt); another model writes to <study>[_gpt]_m-<model>")
    g.add_argument("--base-url", default=None, metavar="URL",
                   help="API endpoint (default: the provider's); with --llm gpt any OpenAI-compatible server, "
                        "e.g. http://localhost:8000/v1 for vLLM (then every call uses Chat Completions)")
    g.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default=None,
                   help="reasoning setting of every LLM call (default: high, the paper's; none sends no setting, "
                        "for models without one)")

    reps_opt = argparse.ArgumentParser(add_help=False)
    reps_opt.add_argument("--reps", type=int, default=None, metavar="R",
                          help="Phase 1 replicates per medium instance; phase2 reads r1..rR "
                               "(default: 3, the paper's; 1 with --quick)")
    policy_opt = argparse.ArgumentParser(add_help=False)
    policy_opt.add_argument("--policy", type=int, choices=sorted(POLICY_TAGS), default=4,
                            help="Phase 1 policy: " + "; ".join(f"{k} = {v}" for k, v in POLICY_HELP.items()))
    jobs_opt = argparse.ArgumentParser(add_help=False)
    jobs_opt.add_argument("--jobs", type=int, default=1, metavar="N",
                          help="Phase 1 runs in parallel (give each enough cores: Dual AUC is timed)")
    gen_opts = argparse.ArgumentParser(add_help=False)
    gen_opts.add_argument("--generations", type=int, default=1, metavar="K",
                          help="Phase 3 programs to generate per variant (paper: 3)")
    gen_opts.add_argument("--variants", default="lr",
                          help="Phase 3 program variants: lr (LR-aware, P*), blind (without the dual state), "
                               "or lr,blind")
    p3_opts = argparse.ArgumentParser(add_help=False)
    p3_opts.add_argument("--relaxation", "--relax", dest="relaxation", default="autolr", metavar="SPEC",
                         help="relaxation of Phase 3: autolr = z* (the study's zstar.json, else benchmark.json "
                              "relaxations.autolr), expert = the published relaxation, or comma-separated "
                              "model.jl group keys or constraint-family names (e.g. a runner-up mask of Phase 1; "
                              "results in results/primal_heuristic/<study>_groups_<keys>/)")
    p3_opts.add_argument("--regenerate", action="store_true",
                         help="generate and evaluate again although results exist (needed after z* changed)")
    p3_opts.add_argument("--recovery-sec", "--recovery-seconds", dest="recovery_sec", type=float, default=30.0,
                         metavar="SEC", help="time limit of one program call")
    p3_opts.add_argument("--baselines", action="store_true",
                         help="also evaluate the x̄-RINS/RENS and FJ+x̄-RINS baselines on the hard instances")
    dry_opt = argparse.ArgumentParser(add_help=False)
    dry_opt.add_argument("--dry-run", action="store_true",
                         help="print the estimate, check the API key and show what would run; start nothing")
    def write_opts(implied: bool) -> argparse.ArgumentParser:
        w = argparse.ArgumentParser(add_help=False)
        w.add_argument("--write", action="store_true", default=implied,
                       help=("implied by all: " if implied else "")
                       + "also store z* as relaxations.autolr in benchmark.json (z* always goes to "
                         "results/relaxation_design/<study>/zstar.json)")
        w.add_argument("--force", action="store_true",
                       help="with --write: overwrite relaxations.autolr of a paper benchmark "
                            "(validation/, heldout/), i.e. the paper's z*")
        return w
    study_name_opt = argparse.ArgumentParser(add_help=False)
    study_name_opt.add_argument("--study", metavar="NAME",
                                help="study whose zstar.json gives z* for 'autolr', e.g. autolr_P04_t30_b4 after "
                                     "--quick (default: autolr_<id>, the paper's protocol; without a zstar.json "
                                     "there, benchmark.json relaxations.autolr)")

    sub = parser.add_subparsers(dest="cmd", required=True, metavar="command")
    kw = {"formatter_class": _SubHelp}

    sub.add_parser("estimate", parents=[common, study_opts, reps_opt, policy_opt, jobs_opt, gen_opts], **kw,
                   help="runs, LR evaluations and API cost of each phase (no LLM, no LR)",
                   description="Print the number of runs and LR evaluations and the API cost "
                               "of every phase for this benchmark and these settings.")

    p = sub.add_parser("reference", parents=[common], **kw,
                       help="Gurobi reference solve (U_I) of every instance",
                       description="Solve every instance with Gurobi on all cores and store "
                                   "results/structure/<id>/<level>/<instance>/direct_solve.json; its incumbent "
                                   "is U_I, which normalizes Dual AUC.  Existing references are kept.")
    p.add_argument("--seconds", type=float, default=REFERENCE_SEC, metavar="SEC",
                   help="Gurobi time limit (U_I of the paper: 120 s)")
    p.add_argument("--level", choices=("medium", "hard"), help="only this level (default: both)")
    p.add_argument("--force", action="store_true", help="solve again even when a reference exists")

    sub.add_parser("phase1", parents=[common, study_opts, reps_opt, policy_opt, jobs_opt, dry_opt], **kw,
                   help="relaxation search on every medium instance (LLM for policies 3 and 4)",
                   description="Phase 1: run the Relaxation Design Agent (or a baseline policy) on every medium "
                               "instance, --reps times.  -> results/relaxation_design/<study>/")

    sub.add_parser("phase2", parents=[common, study_opts, reps_opt, policy_opt, write_opts(False)], **kw,
                   help="select z* from the Phase 1 runs (writes <study>/zstar.json)",
                   description="Phase 2: select z* from the final masks of the Phase 1 runs and write "
                               "results/relaxation_design/<study>/zstar.json.  Use the --quick/--trial-sec/"
                               "--search-budget/--reps/--llm of phase1.  benchmark.json changes only with "
                               "--write (paper benchmarks: --write --force).")

    sub.add_parser("phase3", parents=[common, study_opts, gen_opts, p3_opts, dry_opt], **kw,
                   help="generate the primal heuristic P* for z* (LLM)",
                   description="Phase 3: generate the primal heuristic P* for z* on the medium instances and "
                               "test it on the hard ones.  z* is the study's zstar.json, else benchmark.json "
                               "relaxations.autolr; the source is printed.")

    sub.add_parser("all", parents=[common, study_opts, reps_opt, policy_opt, jobs_opt, gen_opts, p3_opts,
                                   dry_opt, write_opts(True)], **kw,
                       help="phase1 + phase2 + phase3 (implies --write; paper benchmarks keep their z*)",
                       description="phase1, phase2 and phase3 in one go.  Implies phase2 --write, which on the "
                                   "paper's benchmarks (validation/, heldout/) still needs --force.")

    p = sub.add_parser("apply", parents=[common, study_name_opt], **kw,
                       help="LR with z* (+ P*) on one instance",
                       description="One LR run (bundle, zero multipliers) with a relaxation on one instance, "
                                   "then one call of the program P* on the final LR state.")
    p.add_argument("instance", help="instance file (.npz)")
    p.add_argument("--program", help="generated program P* (generated_*.jl)")
    p.add_argument("--relaxation", "--relax", dest="relaxation", metavar="SPEC",
                   help="expert, autolr, or comma-separated model.jl group keys or constraint-family names "
                        "(default: autolr = the study's zstar.json, else benchmark.json relaxations.autolr)")
    p.add_argument("--seconds", "--trial-sec", dest="seconds", type=float, default=PAPER_TRIAL_SEC, metavar="SEC",
                   help="LR wall-clock budget")
    p.add_argument("--recovery-sec", "--recovery-seconds", dest="recovery_sec", type=float, default=30.0,
                   metavar="SEC", help="time limit of the P* call")
    p.add_argument("--output", help="result JSON (default: results/apply/<id>/<relaxation>/<npz stem>"
                                    "[__<program stem>].json); the LR config is written next to it as "
                                    "<name>.config.json")

    p = sub.add_parser("score", parents=[common, study_name_opt], **kw,
                       help="Dual AUC of one relaxation on the medium or hard instances (no LLM)",
                       description="Reproduce a Dual AUC number without an LLM: the Gurobi 120 s reference "
                                   "U_I of each instance (computed when missing), one LR run per instance with "
                                   "the benchmark's lr_config.json protocol (bundle, zero multipliers, T = "
                                   "--seconds), and Dual AUC = time-averaged dual bound / U_I over [0, T].  "
                                   "Dual AUC is time-integrated, so numbers vary slightly with machine speed "
                                   "and load; run nothing else meanwhile.  A failed LR run scores 0, as in "
                                   "Phase 1.  -> results/score/<id>/<relaxation>/<level>_<T>s[_i<positions>]/")
    p.add_argument("--relaxation", "--relax", dest="relaxation", required=True, metavar="SPEC",
                   help="expert (the published relaxation), autolr (z*: the study's zstar.json, else "
                        "benchmark.json), or comma-separated model.jl group keys or constraint-family names")
    p.add_argument("--level", choices=("medium", "hard"), default="medium", help="instance level")
    p.add_argument("--instances", metavar="LIST",
                   help="comma-separated 1-based positions (in the order of benchmark.json \"instances\", "
                        "else of the file names) or npz names (default: every instance of the level)")
    p.add_argument("--seconds", "--trial-sec", dest="seconds", type=float, default=PAPER_TRIAL_SEC, metavar="SEC",
                   help="LR budget T, also the Dual AUC horizon (paper: 120)")
    return parser


def get_benchmark(key: str):
    try:
        bench = get(key)
    except (KeyError, RuntimeError) as exc:
        raise SystemExit(f"autolr: {exc}") from None
    try:
        bench.instances()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"autolr: {exc}") from None
    return bench


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bench = get_benchmark(args.benchmark)
    normalize(args)
    if args.cmd in ("phase1", "phase3", "all") and args.dry_run:
        return dry_run(args, bench)
    if args.cmd == "all":
        ok, text = key_status(args.llm, args.base_url)
        if not ok:
            raise SystemExit(text.replace("WARNING: ", "autolr: ") + " -- Phase 3 needs it; set it first")
        require_structure(bench, args)
        cmd_estimate(args, bench)
        cmd_phase1(args, bench)
        cmd_phase2(args, bench)
        from benchmarks.registry import clear_cache
        clear_cache()
        cmd_phase3(args, get(bench.id))
    else:
        {"estimate": cmd_estimate, "reference": cmd_reference, "phase1": cmd_phase1, "phase2": cmd_phase2,
         "phase3": cmd_phase3, "apply": cmd_apply, "score": cmd_score}[args.cmd](args, bench)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
