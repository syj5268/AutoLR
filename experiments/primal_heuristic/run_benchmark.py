#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.registry import get as get_benchmark  # noqa: E402
DEFAULT_MODELS = {"openai": "gpt-5.6-sol", "anthropic": "claude-opus-5-5"}
API_KEY_ENVS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def default_instance(paper_id: str) -> Path:
    mediums = get_benchmark(paper_id).instances("medium")
    if not mediums:
        raise ValueError(f"benchmark {paper_id} has no medium instance")
    return mediums[0]


def stored_autolr_groups(pid: str) -> tuple[str, ...]:
    return tuple(get_benchmark(pid).relaxation("autolr") or ())


@dataclass(frozen=True)
class Arm:
    paper_id: str
    relaxation: str
    groups: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.paper_id}_{self.relaxation}"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def resolve_api_key(provider: str = "anthropic") -> str:
    from primal_heuristic.llm_client import (api_key_locations,
                                             resolve_provider_api_key)
    key = resolve_provider_api_key(provider)
    if not key:
        name = {"anthropic": "Anthropic", "openai": "OpenAI"}.get(provider, provider)
        raise RuntimeError(f"{name} API key not found. Put it in one of: "
                           f"{api_key_locations(provider)}")
    return key


def expert_groups(pid: str) -> tuple[str, ...]:
    groups = get_benchmark(pid).relaxation("expert") or []
    if not groups:
        raise ValueError(f"no expert relaxation for benchmark {pid}")
    return tuple(groups)


def all_arms(papers: tuple[str, ...], relaxation: str,
             autolr_groups: Optional[dict[str, tuple[str, ...]]] = None) -> list[Arm]:
    overrides = autolr_groups or {}
    arms: list[Arm] = []
    for pid in papers:
        if relaxation == "expert":
            arms.append(Arm(pid, "expert", expert_groups(pid)))
        groups = overrides.get(pid) or stored_autolr_groups(pid)
        if relaxation == "autolr" and groups:
            arms.append(Arm(pid, "autolr", tuple(groups)))
    return arms


MAX_ITERATES = 500


def _compact_iterate(state: dict) -> dict:
    value = state.get("objective_value")
    lagrangian = (float(value) if isinstance(value, (int, float))
                  and not isinstance(value, bool) and math.isfinite(value) else "nan")
    duals = state.get("dual_variables") or []
    nonzero = [(i + 1, float(v)) for i, v in enumerate(duals)
               if isinstance(v, (int, float)) and v != 0.0]
    return {"iteration": state.get("iteration"),
            "lagrangian_value": lagrangian,
            "variables": {k: v for k, v in (state.get("variables") or {}).items()
                          if isinstance(v, (int, float)) and v != 0.0},
            "dual_index": [i for i, _ in nonzero],
            "dual_value": [v for _, v in nonzero]}


def _with_iterates(pick: dict, states: list, max_iterates: int) -> dict:
    upto = [st for st in states
            if isinstance(st.get("iteration"), (int, float))
            and st["iteration"] <= pick.get("iteration", -1)
            and isinstance(st.get("variables"), dict)]
    return {**pick, "iterates": [_compact_iterate(st) for st in upto[-max_iterates:]]}


def _capture_bundle_states(arm, target: Path, julia_timeout: float,
                           time_cap: float = 120.0,
                           instance: Optional[Path] = None,
                           max_iterates: int = 0,
                           julia_threads: int = 0) -> Optional[Path]:
    work = target / "bundle_states"
    work.mkdir(parents=True, exist_ok=True)
    raw = work / "captured.json"
    config = {
        "instance_path": str((instance or default_instance(arm.paper_id)).resolve()),
        "paper_id": arm.paper_id,
        "paper_json_path": str(get_benchmark(arm.paper_id).expert_json_path.resolve()),
        "algorithm": "bundle",
        "relaxation": {"strategy": "families",
                       "families": {"names": list(arm.groups)}},
        "subproblem_solver": {"solver_type": "gurobi",
                              "parallel": julia_threads > 1},
        "multiplier_init": {"method": "zero"},
        "bundle": {"max_bundle_size": 50, "initial_proximity_weight": 1.0},
        "primal_recovery": {"enabled": False},
        "capture_states_path": str(raw.resolve()),
        "verbose": False,
        "julia_threads": julia_threads,
        "termination": {"max_iterations": 1_000_000, "max_time_sec": time_cap},
    }
    config_path = work / "config.json"
    config_path.write_text(json.dumps(config, indent=2))
    command = (["julia"] + (["-t", str(julia_threads)] if julia_threads > 1 else [])
               + [str(ROOT / "lr_engine" / "run_lr.jl"),
                  str(config_path), str(work / "result.json")])
    try:
        done = subprocess.run(command, cwd=ROOT, capture_output=True,
                              text=True, timeout=julia_timeout)
    except subprocess.TimeoutExpired:
        return None
    if done.returncode != 0 or not raw.exists():
        (work / "stderr.log").write_text(done.stderr[-8000:])
        return None
    return select_replay_states(work, max_iterates=max_iterates)


def select_replay_states(work: Path, *, max_iterates: int = 0) -> Optional[Path]:
    states = json.loads((work / "captured.json").read_text()).get("states", [])
    usable = [state for state in states if "aggregate_primal" in state]
    if not usable and max_iterates > 0 and states:
        usable = [states[-1]]
    picks = usable[-1:]
    if max_iterates > 0:
        picks = [_with_iterates(pick, states, max_iterates) for pick in picks]
    (work / "capture_meta.json").write_text(json.dumps({
        "captured": len(states), "usable": len(usable),
        "usable_iterations": [state.get("iteration") for state in usable],
        "picked_iterations": [state.get("iteration") for state in picks],
        "max_iterates": max_iterates,
        "n_iterates": [len(pick.get("iterates") or []) for pick in picks],
        "termination_reason": _read_json_field(work / "result.json", "termination_reason"),
    }, indent=2))
    selected = work / "replay_states.json"
    if not usable:
        selected.unlink(missing_ok=True)
        return None
    selected.write_text(json.dumps({"states": picks}))
    return selected


def model_jl_path(paper_id: str) -> Path:
    return get_benchmark(paper_id).model_path


def _read_json_field(path: Path, key: str) -> Any:
    try:
        return json.loads(path.read_text()).get(key)
    except (OSError, ValueError):
        return None


def generation_worker(args: argparse.Namespace, arm: Arm, *,
                      target: Path, instance: Path, reference: dict,
                      settings_overrides: Optional[dict] = None) -> int:
    api_key = resolve_api_key(args.provider)
    sys.path.insert(0, str(ROOT))
    from primal_heuristic.llm_client import LLMClient
    from primal_heuristic.workflow import Orchestrator, RunSettings

    target.mkdir(parents=True, exist_ok=True)
    instance = instance.resolve()
    model_jl = model_jl_path(arm.paper_id)
    paper_json = get_benchmark(arm.paper_id).expert_json_path
    settings = RunSettings(**{**dict(
        instance_path=str(instance), model_jl_path=str(model_jl.resolve()),
        output_path=str((target / "generated_repair_improvement.jl").resolve()),
        api_key=api_key, relax_group_keys=list(arm.groups),
        paper_json_path=str(paper_json.resolve()), paper_id=arm.paper_id,
        provider=args.provider,
        model=args.model, base_url=getattr(args, "base_url", None) or "", api_timeout=args.api_timeout,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens,
        max_repairs=5,
        julia_solver="gurobi", julia_timeout=args.julia_timeout,
        work_dir=str((target / "generation").resolve()),
        reference_incumbent=reference.get("incumbent"),
    ), **(settings_overrides or {})})
    client = LLMClient(base_url=settings.base_url or None, api_key=settings.api_key,
                       model=settings.model, timeout=settings.api_timeout,
                       reasoning_effort=settings.reasoning_effort,
                       provider=settings.provider,
                       max_output_tokens=settings.max_output_tokens)
    started = time.monotonic()
    report = Orchestrator(settings, llm_client=client).run()
    summary = {
        "paper_id": arm.paper_id, "relaxation": arm.relaxation,
        "relax_group_keys": list(arm.groups), "success": report.success,
        "status": report.status, "output_path": report.output_path,
        "work_dir": report.work_dir, "n_repairs_used": report.n_repairs_used,
        "fatal_reason": report.fatal_reason,
        "generation_wall_sec": time.monotonic() - started,
        "quality": (report.details or {}).get("quality"),
        "comparison": (report.details or {}).get("comparison"),
    }
    write_json(target / "generation_summary.json", summary)
    return 0 if report.success else 2


REPLAY_SUMMARY = "replay_evaluation_summary.json"
REPLAY_SETUP_SLACK_SEC = 900.0


def replay_process_timeout(budget: float, julia_timeout: float) -> float:
    return min(float(julia_timeout), REPLAY_SETUP_SLACK_SEC + 4.0 * float(budget))


def capture_threads(capture_target: Path) -> int:
    config = read_json(capture_target / "bundle_states" / "config.json") or {}
    if not (config.get("subproblem_solver") or {}).get("parallel"):
        return 0
    return int(config.get("julia_threads") or 1)


def capture_info(capture_target: Path) -> Optional[dict[str, Any]]:
    work = capture_target / "bundle_states"
    states = work / "replay_states.json"
    if not states.is_file():
        return None
    result = read_json(work / "result.json") or {}
    meta = read_json(work / "capture_meta.json") or {}

    def finite(value: Any) -> Optional[float]:
        return (float(value) if isinstance(value, (int, float))
                and not isinstance(value, bool) and math.isfinite(value) else None)
    return {"states_path": str(states.resolve()),
            "dual_bound": finite(result.get("best_dual_value")),
            "objective_sense": result.get("objective_sense"),
            "lr_iterations": result.get("iters"),
            "lr_wall_sec": finite(result.get("wall_time_sec")),
            "lr_termination": result.get("termination_reason"),
            "usable_states": meta.get("usable"),
            "picked_iterations": meta.get("picked_iterations"),
            "n_iterates": meta.get("n_iterates"),
            "julia_threads": capture_threads(capture_target)}


def lr_gap(objective: Any, dual_bound: Any) -> Optional[float]:
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) for v in (objective, dual_bound)):
        return None
    return abs(objective - dual_bound) / max(abs(objective), 1e-9)


def replay_config(arm: Arm, candidate: Path, states_path: Path,
                  output_path: Path, *, budget: float,
                  instance: Optional[Path] = None, lr_blind: bool = False,
                  candidate_optimizer: bool = False) -> dict[str, Any]:
    states = json.loads(Path(states_path).read_text(encoding="utf-8"))["states"]
    config: dict[str, Any] = {
        "mode": "smoke",
        "paper_id": arm.paper_id,
        "instance_path": str((instance or default_instance(arm.paper_id)).resolve()),
        "model_jl_path": str(model_jl_path(arm.paper_id).resolve()),
        "solver": "gurobi",
        "candidate_path": str(Path(candidate).resolve()),
        "relax_group_keys": list(arm.groups),
        "iterations": len(states),
        "replay_states_path": str(Path(states_path).resolve()),
        "replay_total_budget_sec": float(budget),
        "output_path": str(Path(output_path).resolve()),
    }
    if lr_blind:
        config["lr_blind"] = True
    if candidate_optimizer:
        config["candidate_optimizer"] = True
    return config


def replay_summary(output: Optional[dict], *, budget: float,
                   capture: Optional[dict] = None,
                   timed_out: bool = False) -> dict[str, Any]:
    output = output if isinstance(output, dict) else {}
    rows = [r for r in output.get("iterations", []) if isinstance(r, dict)]
    sense = ((output.get("setup") or {}).get("objective_sense")
             or (capture or {}).get("objective_sense") or "Min")

    def finite(v: Any) -> bool:
        return (isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v))

    def better(a: float, b: Optional[float]) -> bool:
        return b is None or (a < b if sense == "Min" else a > b)

    best_row, best_at, best_iter, last_cum = None, None, None, 0.0
    for row in rows:
        if finite(row.get("cumulative_recovery_sec")):
            last_cum = float(row["cumulative_recovery_sec"])
        value = row.get("objective_value")
        if row.get("ok") is True and finite(value) and better(value, best_row):
            best_row, best_at, best_iter = float(value), last_cum, row.get("iteration")
    best = output.get("best_incumbent_objective")
    if not finite(best):
        best = best_row
    if output.get("best_incumbent_objective") is not None:
        best_at = output.get("best_found_cumulative_sec", best_at)
        best_iter = output.get("best_found_iteration", best_iter)

    def count(status: str) -> int:
        return sum(row.get("status") == status for row in rows)
    runner_status = output.get("status") or ("timeout" if timed_out else "failed")
    if runner_status in ("error", "timeout") or (not rows and not output):
        status = "failed"
    else:
        status = "ok" if best is not None else "no_incumbent"
    summary: dict[str, Any] = {
        "status": status,
        "mode": "replay",
        "runner_status": runner_status,
        "failure_kind": output.get("failure_kind"),
        "message": (str(output.get("message"))[:500]
                    if output.get("message") is not None else None),
        "objective_sense": sense,
        "budget_sec": float(budget),
        "best_objective": best,
        "best_iteration": best_iter if best is not None else None,
        "time_to_best_sec": best_at if best is not None else None,
        "n_states": len(rows),
        "n_states_called": output.get("n_states_called", count("called")),
        "n_states_skipped_budget": output.get("n_states_skipped_budget",
                                              count("skipped_budget")),
        "n_states_over_cap": output.get("n_states_over_cap",
                                           count("over_cap")),
        "n_failed_calls": sum(row.get("ok") is False for row in rows),
        "cumulative_recovery_sec": output.get("cumulative_recovery_sec", last_cum),
        "state_iterations": [row.get("iteration") for row in rows],
        "state_status": [row.get("status") for row in rows],
    }
    if capture is not None:
        summary.update({
            "dual_bound": capture.get("dual_bound"),
            "lr_iterations": capture.get("lr_iterations"),
            "lr_wall_sec": capture.get("lr_wall_sec"),
            "lr_termination": capture.get("lr_termination"),
            "states_path": capture.get("states_path"),
            "lr_gap": lr_gap(best, capture.get("dual_bound")),
        })
    return summary


def _replay_evaluation(arm: Arm, candidate: Path, states_path: Path,
                       target: Path, *, budget: float, julia_timeout: float,
                       instance: Optional[Path] = None, lr_blind: bool = False,
                       candidate_optimizer: bool = False,
                       capture: Optional[dict] = None,
                       runner: Any = None) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    from primal_heuristic.smoke import JuliaRunner
    work = target / "replay"
    work.mkdir(parents=True, exist_ok=True)
    config = replay_config(arm, candidate, states_path, work / "replay_result.json",
                           budget=budget, instance=instance, lr_blind=lr_blind,
                           candidate_optimizer=candidate_optimizer)
    runner = runner or JuliaRunner(
        timeout_sec=replay_process_timeout(budget, julia_timeout))
    result = runner.run(config, config_path=str(work / "replay_config.json"))
    if result.timed_out or result.output is None or result.returncode not in (0, 3):
        (work / "replay_stderr.log").write_text(
            (result.stderr_tail or "") + "\n" + (result.output_error or ""),
            encoding="utf-8")
    summary = replay_summary(result.output, budget=budget, capture=capture,
                             timed_out=result.timed_out)
    summary["candidate_path"] = str(Path(candidate).resolve())
    summary["replay_wall_sec"] = result.duration_sec
    write_json(target / REPLAY_SUMMARY, summary)
    return summary


def prepare_replay_baselines(output: Path, methods) -> dict[str, Path]:
    sys.path.insert(0, str(ROOT))
    from primal_heuristic.artifacts import (BASELINE_CANDIDATES,
                                                     render_baseline_candidate)
    paths: dict[str, Path] = {}
    for method in methods:
        if method not in BASELINE_CANDIDATES:
            continue
        path = output / f"baseline_{method}.jl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_baseline_candidate(method), encoding="utf-8")
        paths[method] = path
    return paths


def source_hashes() -> dict[str, str]:
    paths = (list((ROOT / "primal_heuristic").glob("*.py")) +
             list((ROOT / "primal_heuristic/prompts").rglob("*.txt")) +
             list((ROOT / "primal_heuristic/julia").glob("*.jl")))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}
