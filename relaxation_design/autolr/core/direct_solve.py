from __future__ import annotations

from pathlib import Path
from typing import Any

from ..util import file_lock, read_json, run_command

DEFAULT_TIME_LIMIT_SEC = 120.0
DEFAULT_SUBPROCESS_MARGIN_SEC = 120.0
DEFAULT_THREADS = 0


def ensure_direct_solve(instance: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    ds_cfg = cfg.get("direct_solve") or {}
    if not ds_cfg.get("enabled", True):
        return {"status": "skipped", "reason": "direct_solve disabled"}

    sd_dir = Path(instance["structure_detection_dir"])
    sd_dir.mkdir(parents=True, exist_ok=True)
    result_path = sd_dir / "direct_solve.json"

    with file_lock(sd_dir / ".direct_solve.lock"):
        return _ensure_direct_solve_locked(instance, cfg, ds_cfg, result_path)


def _ensure_direct_solve_locked(
    instance: dict[str, Any], cfg: dict[str, Any], ds_cfg: dict[str, Any], result_path: Path
) -> dict[str, Any]:
    time_limit = float(ds_cfg.get("time_limit_sec", DEFAULT_TIME_LIMIT_SEC))
    expected_version = ds_cfg.get("expect_solver_version")
    threads = int(ds_cfg.get("threads", DEFAULT_THREADS))
    if result_path.is_file() and ds_cfg.get("skip_if_exists", True):
        try:
            cached = read_json(result_path)
            if is_current(cached, time_limit, expected_version, threads):
                return _summarise(cached)
        except Exception:  # noqa: BLE001
            pass

    repo_root = Path(cfg["repo_root"])
    script = repo_root / "lr_engine" / "solve_npz.jl"
    if not script.is_file():
        return {"status": "failed", "reason": f"{script} not found"}

    solver_type = str(ds_cfg.get("solver_type", "gurobi"))
    timeout = time_limit + float(ds_cfg.get("subprocess_timeout_margin_sec", DEFAULT_SUBPROCESS_MARGIN_SEC))

    proc = run_command(
        [
            cfg["julia_bin"],
            str(script),
            str(instance["instance_path"]),
            str(result_path),
            f"--paper-id={instance['paper_id']}",
            f"--time-limit={time_limit}",
            f"--solver={solver_type}",
            f"--threads={threads}",
        ],
        cwd=repo_root,
        timeout=timeout,
    )
    if not result_path.is_file():
        return {
            "status": "failed",
            "reason": "solve_npz.jl did not produce a result"
            + (" (timed out)" if proc["timed_out"] else f" (returncode={proc['returncode']})"),
            "stderr_tail": proc["stderr"][-2000:],
        }
    try:
        return _summarise(read_json(result_path))
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "reason": f"could not parse direct solve result: {type(exc).__name__}: {exc}"}


def same_time_limit(cached: Any, wanted: float) -> bool:
    if not isinstance(cached, (int, float)):
        return False
    return abs(float(cached) - wanted) <= 1e-6


def is_current(cached: Any, time_limit: float, expected_version: Any = None,
               threads: int | None = None) -> bool:
    if not isinstance(cached, dict):
        return False
    if not same_time_limit(cached.get("time_limit_sec"), time_limit):
        return False
    if threads is not None:
        found_threads = cached.get("threads")
        if isinstance(found_threads, bool) or not isinstance(found_threads, int) \
                or found_threads != int(threads):
            return False
    if not expected_version:
        return True
    found = cached.get("solver_version")
    return isinstance(found, str) and found == str(expected_version)


def cached_at_budget(result_path: Path, time_limit: float,
                     expected_version: Any = None, threads: int | None = None) -> bool:
    try:
        return is_current(read_json(result_path), float(time_limit), expected_version, threads)
    except Exception:  # noqa: BLE001
        return False


def _summarise(raw: dict[str, Any]) -> dict[str, Any]:
    gap = raw.get("relative_gap")
    gap_percent = None
    if isinstance(gap, (int, float)):
        try:
            gap_percent = round(float(gap) * 100, 3)
        except (TypeError, ValueError, OverflowError):
            gap_percent = None
    return {
        "status": "ok",
        "termination_status": raw.get("termination_status"),
        "objective_value": raw.get("objective_value"),
        "objective_bound": raw.get("objective_bound"),
        "relative_gap": gap,
        "gap_percent": gap_percent,
        "time_limit_sec": raw.get("time_limit_sec"),
        "wall_time_sec": raw.get("total_wall_time_sec", raw.get("wall_time_sec")),
    }
