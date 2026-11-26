from __future__ import annotations

import math
import time
from typing import Any, Callable

from .eval_cache import EvaluationCache
from .lr_runner import FAILURE_OOM_KILLED, LRRunner
from .structure import StructureRunner
from .subproblem_analysis import selected_subproblem_summary


def summarise_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scored_runs = [
        run
        for run in runs
        if run.get("dual_auc_score") is not None and math.isfinite(float(run["dual_auc_score"]))
    ]
    scores = [float(run["dual_auc_score"]) for run in scored_runs]
    best_run = max(scored_runs, key=lambda r: float(r["dual_auc_score"])) if scored_runs else None
    n_ok = sum(1 for run in runs if run.get("status") == "ok")
    n_partial = sum(1 for run in runs if run.get("status") == "partial")
    best_run_label = None if best_run is None else best_run.get("label")
    summary: dict[str, Any] = {
        "n_runs": len(runs),
        "n_valid": len(scores),
        "n_ok": n_ok,
        "n_partial": n_partial,
        "failures": sorted({str(run.get("failure")) for run in runs if run.get("failure")}),
        "best_dual_auc_score": max(scores) if scores else None,
        "best_final_dual_bound": None if best_run is None else best_run.get("final_dual_bound"),
        "best_run_label": best_run_label,
        "subproblem_analysis": selected_subproblem_summary(runs, best_run_label),
        "best_run_params": None if best_run is None else best_run.get("params"),
        "any_proximity_clamp_hit": any(run.get("proximity_clamp_hit") for run in runs),
    }
    if not scores:
        summary["score"] = None
        summary["status"] = "failed"
        return summary
    summary["score"] = summary["best_dual_auc_score"]
    summary["status"] = (
        "partial" if best_run.get("status") == "partial" else "ok"
    )
    return summary


def _meminfo_kb() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                name, _, rest = line.partition(":")
                out[name] = int(rest.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return out


def wait_for_memory(free_fraction: float, max_wait_sec: float, poll_sec: float = 15.0) -> float:
    start = time.monotonic()
    while time.monotonic() - start < max_wait_sec:
        info = _meminfo_kb()
        total, available = info.get("MemTotal"), info.get("MemAvailable")
        if not total or available is None or available >= free_fraction * total:
            break
        time.sleep(poll_sec)
    return time.monotonic() - start


class CandidateEvaluator:
    def __init__(
        self,
        cfg: dict[str, Any],
        state: Any,
        structure: StructureRunner,
        lr_for: Callable[[str], LRRunner],
        reference_bound: Callable[[str], float | None],
    ) -> None:
        self.cfg = cfg
        self.state = state
        self.structure = structure
        self.lr_for = lr_for
        self.reference_bound = reference_bound
        self.cache = EvaluationCache(cfg)

    def ensure_structure(self, instance: dict[str, Any], cand: Any) -> dict[str, Any]:
        paper_id = instance["paper_id"]
        record = self.state.candidate(paper_id, cand.candidate_id)
        if (record.get("structure") or {}).get("status") == "ok":
            return record["structure"]
        cached = self.cache.get_structure(instance, cand.indices)
        if cached is not None:
            record["structure"] = cached
            self.state.save()
            return cached
        record["structure"] = {"status": "running"}
        self.state.save()
        try:
            result = self.structure.run(instance, cand)
        except Exception as exc:  # noqa: BLE001
            result = {
                "status": "failed",
                "failure": "structure_detection_failure",
                "message": f"{type(exc).__name__}: {exc}",
            }
        record["structure"] = result
        self.cache.put_structure(instance, cand.indices, result)
        self.state.save()
        if result.get("status") != "ok":
            self.state.add_error(
                f"instance:{paper_id}/candidate:{cand.candidate_id}",
                str(result.get("failure", "structure_detection_failure")),
                str(result.get("message", "structure detection failed")),
                paper_id=paper_id,
                candidate_id=cand.candidate_id,
            )
        return result

    def make_plot(self, instance: dict[str, Any], cand: Any) -> dict[str, Any]:
        paper_id = instance["paper_id"]
        record = self.state.candidate(paper_id, cand.candidate_id)
        if (record.get("structure") or {}).get("status") != "ok":
            result = {"status": "skipped", "path": None, "reason": "structure detection failed"}
        elif not self.cfg["structure_detection"].get("make_incidence_plot", True):
            result = {"status": "disabled", "path": None}
        else:
            try:
                result = self.structure.make_incidence_plot(instance, cand)
            except Exception as exc:  # noqa: BLE001
                result = {
                    "status": "failed",
                    "failure": "incidence_plot_failure",
                    "message": f"{type(exc).__name__}: {exc}",
                    "path": None,
                }
        record["incidence_plot"] = result
        self.state.save()
        if result.get("status") == "failed":
            self.state.add_error(
                f"instance:{paper_id}/candidate:{cand.candidate_id}",
                "incidence_plot_failure",
                str(result.get("message", "incidence plot failed")),
                paper_id=paper_id,
                candidate_id=cand.candidate_id,
            )
        return result

    def _run_trial_retrying_oom(
        self,
        runner: LRRunner,
        instance: dict[str, Any],
        cand: Any,
        params: dict[str, Any],
        stage: str,
        name: str,
    ) -> dict[str, Any]:
        lr_cfg = self.cfg.get("lr") or {}
        retries = int(lr_cfg.get("oom_retries", 3))
        free_fraction = float(lr_cfg.get("oom_retry_free_fraction", 0.6))
        max_wait = float(lr_cfg.get("oom_retry_max_wait_sec", 1800.0))
        history: list[dict[str, Any]] = []
        while True:
            try:
                result = runner.run_trial(
                    instance,
                    cand,
                    params,
                    kind=stage,
                    label=name,
                    reference_bound=self.reference_bound(instance["paper_id"]),
                )
            except Exception as exc:  # noqa: BLE001
                result = {
                    "kind": stage,
                    "label": name,
                    "params": params,
                    "status": "failed",
                    "failure": "unknown_failure",
                    "message": f"{type(exc).__name__}: {exc}",
                    "dual_auc": None,
                    "dual_auc_score": None,
                    "final_dual_bound": None,
                }
            if result.get("failure") != FAILURE_OOM_KILLED or len(history) >= retries:
                break
            waited = wait_for_memory(free_fraction, max_wait)
            history.append({"subprocess_sec": result.get("subprocess_sec"), "waited_sec": round(waited, 1)})
            print(
                f"[autolr] {instance['paper_id']}/{cand.candidate_id}/{stage}:{name} OOM-killed; "
                f"retry {len(history)}/{retries} after waiting {waited:.0f}s for memory",
                flush=True,
            )
        if history:
            result["oom_retries"] = history
        return result

    def evaluate(
        self,
        instance: dict[str, Any],
        cand: Any,
        *,
        stage: str,
        configs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        paper_id = instance["paper_id"]
        record = self.state.candidate(paper_id, cand.candidate_id)

        structure = self.ensure_structure(instance, cand)
        self.make_plot(instance, cand)
        if structure.get("status") != "ok":
            record["evaluation"] = {
                "status": "skipped",
                "stage": stage,
                "reason": "structure detection failed; LR not run",
                "runs": [],
                "summary": None,
            }
            self.state.save()
            return record["evaluation"]

        runner = self.lr_for(stage)

        cached_runs = self.cache.get_runs(instance, cand.indices, runner.budget, configs)
        if cached_runs is not None:
            summary = summarise_runs(cached_runs)
            record["evaluation"] = {
                "status": summary["status"],
                "stage": stage,
                "budget_sec": runner.budget,
                "runs": cached_runs,
                "summary": summary,
                "from_cache": True,
            }
            self.state.save()
            return record["evaluation"]

        runs: list[dict[str, Any]] = []
        record["evaluation"] = {
            "status": "running",
            "stage": stage,
            "budget_sec": runner.budget,
            "runs": runs,
            "summary": None,
        }
        self.state.save()

        for entry in configs or [{"name": "default", "params": {}}]:
            name = str(entry.get("name", "default"))
            params = dict(entry.get("params", {}))
            self.state.set_current_trial(
                {
                    "paper_id": paper_id,
                    "candidate_id": cand.candidate_id,
                    "stage": stage,
                    "kind": stage,
                    "label": name,
                    "structure_status": structure.get("status"),
                    "budget_sec": runner.budget,
                    "params": params,
                    "started_at": self.state.data["updated_at"],
                }
            )
            result = self._run_trial_retrying_oom(runner, instance, cand, params, stage, name)
            runs.append(result)
            record["evaluation"]["runs"] = runs
            self.state.save()
            if result.get("failure"):
                self.state.add_error(
                    f"instance:{paper_id}/candidate:{cand.candidate_id}/{stage}:{name}",
                    str(result["failure"]),
                    str(result.get("message", "")),
                    paper_id=paper_id,
                    candidate_id=cand.candidate_id,
                )

        self.state.set_current_trial(None)
        if not any(run.get("failure") == FAILURE_OOM_KILLED for run in runs):
            self.cache.put_runs(instance, cand.indices, runner.budget, configs, runs)
        summary = summarise_runs(runs)
        record["evaluation"]["summary"] = summary
        record["evaluation"]["status"] = summary["status"]
        self.state.save()
        return record["evaluation"]
