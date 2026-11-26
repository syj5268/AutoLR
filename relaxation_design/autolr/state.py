from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 4
MAX_ERRORS = 500

BASELINE_CANDIDATE_ID = "expert_baseline"

PIPELINE_STAGES = [
    "instance_loading",
    "direct_solve",
    "structure_bootstrap",
    "stage1_initial_exploration",
    "stage2_adaptive_exploration",
]


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _json_safe(node: Any) -> Any:
    if isinstance(node, float):
        return node if node == node and node not in (float("inf"), float("-inf")) else None
    if isinstance(node, dict):
        return {str(k): _json_safe(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_json_safe(v) for v in node]
    if isinstance(node, set):
        return [_json_safe(v) for v in sorted(node)]
    if isinstance(node, Path):
        return str(node)
    return node


class ExperimentState:
    def __init__(
        self,
        path: str | os.PathLike[str],
        config: dict[str, Any],
        run_id: str,
        *,
        run_group_id: str,
        attempt_id: str,
        run_dir: str | os.PathLike[str],
    ) -> None:
        from .core.provenance import collect as collect_provenance

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "run_group_id": run_group_id,
            "attempt_id": attempt_id,
            "run_dir": str(Path(run_dir).expanduser().resolve()),
            "status": "running",
            "current_stage": "init",
            "current_stage_context": {},
            "current_trial": None,
            "started_at": _now(),
            "updated_at": _now(),
            "finished_at": None,
            "config_path": config.get("config_path"),
            "config": _json_safe(config),
            "provenance": _json_safe(collect_provenance(config)),
            "pipeline_stages": list(PIPELINE_STAGES),
            "stage_history": [],
            "instances": {},
            "errors": [],
            "summary": {},
        }
        self.save()

    def _write(self, path: Path) -> None:
        payload = json.dumps(_json_safe(self.data), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=".experiment_state.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except OSError:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def save(self) -> None:
        self.data["updated_at"] = _now()
        self._write(self.path)

    def set_stage(self, stage: str, **context: Any) -> None:
        self.data["current_stage"] = stage
        self.data["current_stage_context"] = _json_safe(context)
        self.data["stage_history"].append({"stage": stage, "at": _now(), **_json_safe(context)})
        self.save()

    def set_status(self, status: str, *, finished: bool = False) -> None:
        self.data["status"] = status
        if finished:
            self.data["finished_at"] = _now()
            self.data["current_trial"] = None
        self.save()

    def instance(self, paper_id: str) -> dict[str, Any]:
        instances = self.data["instances"]
        if paper_id not in instances:
            instances[paper_id] = {
                "paper_id": paper_id,
                "status": "pending",
                "current_stage": None,
                "candidates": {},
                "candidate_order": [],
                "stage2": None,
                "evidence": None,
                "expert_baseline": None,
                "errors": [],
            }
        return instances[paper_id]

    def set_instance_stage(self, paper_id: str, stage: str) -> None:
        inst = self.instance(paper_id)
        inst["current_stage"] = stage
        inst["status"] = "running"
        self.save()

    def _blank_candidate(self, candidate_id: str) -> dict[str, Any]:
        return {
            "candidate_id": candidate_id,
            "sources": [],
            "relaxed_constraint_indices": [],
            "discovered_in": None,
            "round": None,
            "structure": {"status": "pending"},
            "incidence_plot": {"status": "pending", "path": None},
            "evaluation": {"status": "pending", "runs": []},
        }

    def baseline(self, paper_id: str) -> dict[str, Any]:
        inst = self.instance(paper_id)
        if inst.get("expert_baseline") is None:
            inst["expert_baseline"] = self._blank_candidate(BASELINE_CANDIDATE_ID)
        return inst["expert_baseline"]

    def candidate(self, paper_id: str, candidate_id: str) -> dict[str, Any]:
        if candidate_id == BASELINE_CANDIDATE_ID:
            return self.baseline(paper_id)
        inst = self.instance(paper_id)
        cands = inst["candidates"]
        if candidate_id not in cands:
            cands[candidate_id] = self._blank_candidate(candidate_id)
            inst["candidate_order"].append(candidate_id)
        return cands[candidate_id]

    def update_candidate(self, paper_id: str, candidate_id: str, fields: dict[str, Any]) -> None:
        cand = self.candidate(paper_id, candidate_id)
        cand.update(_json_safe(fields))
        cand["candidate_id"] = candidate_id
        self.save()

    def set_current_trial(self, trial: dict[str, Any] | None) -> None:
        self.data["current_trial"] = _json_safe(trial) if trial is not None else None
        self.save()

    def add_error(self, scope: str, category: str, message: str, **context: Any) -> None:
        entry = {
            "at": _now(),
            "scope": scope,
            "category": category,
            "message": str(message)[:4000],
            **_json_safe(context),
        }
        self.data["errors"].append(entry)
        if len(self.data["errors"]) > MAX_ERRORS:
            del self.data["errors"][: len(self.data["errors"]) - MAX_ERRORS]
        paper_id = context.get("paper_id")
        if paper_id:
            self.instance(str(paper_id))["errors"].append(entry)
        self.save()
