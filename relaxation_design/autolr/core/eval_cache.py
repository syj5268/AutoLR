from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any, ContextManager, Sequence

from ..util import file_lock, read_json, write_json

FRAMEWORK_DIR = Path(__file__).resolve().parent.parent.parent

_LR_KEY_FIELDS = (
    "solver_type",
    "base_bundle_params",
    "termination_extra",
    "primal_recovery",
    "subproblem_parallel",
)


def _digest(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


class EvaluationCache:
    def __init__(self, cfg: dict[str, Any]) -> None:
        settings = dict(cfg.get("evaluation_cache") or {})
        self.enabled = bool(settings.get("enabled", False))
        self.store_failures = bool(settings.get("store_failures", True))
        raw_dir = Path(str(settings.get("dir") or "../results/relaxation_design/eval_cache"))
        self.dir = raw_dir if raw_dir.is_absolute() else (FRAMEWORK_DIR / raw_dir).resolve()
        lr_cfg = cfg.get("lr") or {}
        fingerprint = {field: lr_cfg.get(field) for field in _LR_KEY_FIELDS}
        if lr_cfg.get("subproblem_parallel"):
            fingerprint["julia_threads"] = str(lr_cfg.get("julia_threads", "auto"))
        self._lr_fingerprint = _digest(fingerprint)
        self.stats = {"structure_hit": 0, "structure_miss": 0, "runs_hit": 0, "runs_miss": 0}

    def _instance_dir(self, instance: dict[str, Any]) -> Path:
        return self.dir / str(instance["paper_id"]) / Path(instance["instance_path"]).stem

    def _structure_path(self, instance: dict[str, Any], indices: Sequence[int]) -> Path:
        return self._instance_dir(instance) / "structure" / f"{_digest(sorted(indices))}.json"

    def _runs_path(
        self,
        instance: dict[str, Any],
        indices: Sequence[int],
        budget_sec: float,
        configs: list[dict[str, Any]],
    ) -> Path:
        key = {
            "indices": sorted(int(i) for i in indices),
            "budget_sec": round(float(budget_sec), 6),
            "configs": [
                {"name": str(c.get("name", "default")), "params": c.get("params") or {}}
                for c in (configs or [{"name": "default", "params": {}}])
            ],
            "lr": self._lr_fingerprint,
        }
        return self._instance_dir(instance) / "runs" / f"{_digest(key)}.json"

    @staticmethod
    def _load(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            payload = read_json(path)
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def get_structure(
        self, instance: dict[str, Any], indices: Sequence[int]
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        payload = self._load(self._structure_path(instance, indices))
        record = (payload or {}).get("structure")
        if not isinstance(record, dict):
            self.stats["structure_miss"] += 1
            return None
        self.stats["structure_hit"] += 1
        return {**record, "from_cache": True}

    def put_structure(
        self, instance: dict[str, Any], indices: Sequence[int], record: dict[str, Any]
    ) -> None:
        if not self.enabled or record.get("status") != "ok":
            return
        write_json(
            self._structure_path(instance, indices),
            {
                "paper_id": str(instance["paper_id"]),
                "instance_path": instance["instance_path"],
                "n_relaxed_constraints": len(list(indices)),
                "indices": sorted(int(i) for i in indices),
                "structure": record,
            },
        )

    def get_runs(
        self,
        instance: dict[str, Any],
        indices: Sequence[int],
        budget_sec: float,
        configs: list[dict[str, Any]],
    ) -> list[dict[str, Any]] | None:
        if not self.enabled:
            return None
        payload = self._load(self._runs_path(instance, indices, budget_sec, configs))
        runs = (payload or {}).get("runs")
        if not isinstance(runs, list) or not runs:
            self.stats["runs_miss"] += 1
            return None
        self.stats["runs_hit"] += 1
        return [{**run, "from_cache": True} for run in runs]

    def put_runs(
        self,
        instance: dict[str, Any],
        indices: Sequence[int],
        budget_sec: float,
        configs: list[dict[str, Any]],
        runs: list[dict[str, Any]],
    ) -> None:
        if not self.enabled or not runs:
            return
        if not self.store_failures and any(run.get("dual_auc_score") is None for run in runs):
            return
        write_json(
            self._runs_path(instance, indices, budget_sec, configs),
            {
                "paper_id": str(instance["paper_id"]),
                "instance_path": instance["instance_path"],
                "budget_sec": float(budget_sec),
                "configs": configs,
                "lr_fingerprint": self._lr_fingerprint,
                "n_relaxed_constraints": len(list(indices)),
                "indices": sorted(int(i) for i in indices),
                "runs": runs,
            },
        )

    def init_pool_path(self, instance: dict[str, Any], label: str = "") -> Path:
        name = f"init_pool_{label}.json" if label else "init_pool.json"
        return self._instance_dir(instance) / name

    def init_pool_lock(self, instance: dict[str, Any], label: str = "") -> ContextManager[None]:
        if not self.enabled:
            return contextlib.nullcontext()
        path = self.init_pool_path(instance, label)
        return file_lock(path.with_name(path.name + ".lock"))

    def get_init_pool(self, instance: dict[str, Any], label: str = "") -> list[dict[str, Any]] | None:
        if not self.enabled:
            return None
        payload = self._load(self.init_pool_path(instance, label))
        pool = (payload or {}).get("pool")
        return pool if isinstance(pool, list) and pool else None

    def put_init_pool(self, instance: dict[str, Any], pool: list[dict[str, Any]], label: str = "") -> None:
        if not self.enabled or not pool:
            return
        write_json(
            self.init_pool_path(instance, label),
            {
                "paper_id": str(instance["paper_id"]),
                "instance_path": instance["instance_path"],
                "pool": pool,
            },
        )
