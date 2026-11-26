from __future__ import annotations

import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import instance_entry, stage_trial_budget, validate_config
from .core.direct_solve import ensure_direct_solve
from .core.evaluation import CandidateEvaluator
from .core.lr_runner import LRRunner
from .core.structure import StructureRunner, ensure_labels_bootstrapped
from .run_attempts import allocate_run_attempt
from .search.evidence import Evidence
from .stages import s1_initial, s2_adaptive
from .state import ExperimentState


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class Pipeline:
    def __init__(self, cfg: dict[str, Any]) -> None:
        validate_config(cfg)
        self.cfg = cfg
        self.run_id = str(cfg.get("run_id") or f"autolr_{_now_tag()}")
        self.results_dir = Path(cfg["results_dir"])
        attempt = allocate_run_attempt(self.results_dir, self.run_id)
        self.run_group_id = attempt.run_group_id
        self.attempt_id = attempt.attempt_id
        self.group_dir = attempt.group_dir
        self.run_dir = attempt.run_dir
        self.state_path = self.run_dir / "experiment_state.json"
        self.state = ExperimentState(
            self.state_path,
            cfg,
            self.run_id,
            run_group_id=self.run_group_id,
            attempt_id=self.attempt_id,
            run_dir=self.run_dir,
        )

        self.structure = StructureRunner(cfg, self.run_dir)
        self._lr_runners: dict[str, LRRunner] = {}
        self.evaluator = CandidateEvaluator(
            cfg, self.state, self.structure, self.lr_for, self.reference_bound
        )


    def lr_for(self, stage: str) -> LRRunner:
        if stage not in self._lr_runners:
            self._lr_runners[stage] = LRRunner(self.cfg, self.run_dir, stage_trial_budget(self.cfg, stage))
        return self._lr_runners[stage]

    def reference_bound(self, paper_id: str) -> float | None:
        direct_solve = self.state.instance(paper_id).get("direct_solve") or {}
        if direct_solve.get("status") != "ok":
            return None
        value = direct_solve.get("objective_value")
        return float(value) if isinstance(value, (int, float)) else None

    def run(self) -> dict[str, Any]:
        try:
            for entry in self.cfg["instances"]:
                self._run_instance(entry)
            self._summarise()
            self.state.set_status("completed", finished=True)
        except KeyboardInterrupt:
            self.state.add_error("experiment", "unknown_failure", "Interrupted by user")
            self.state.set_status("cancelled", finished=True)
            raise
        except Exception as exc:  # noqa: BLE001
            self.state.add_error(
                "experiment",
                "unknown_failure",
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            )
            self.state.set_status("failed", finished=True)
            raise
        return self.state.data

    def _prepare(self, raw_entry: dict[str, Any]) -> dict[str, Any] | None:
        paper_id = str(raw_entry.get("paper_id", "?"))
        self.state.set_stage("instance_loading", paper_id=paper_id)
        try:
            instance = instance_entry(self.cfg, raw_entry)
        except Exception as exc:  # noqa: BLE001
            self.state.add_error(
                f"instance:{paper_id}", "unknown_failure", f"instance loading failed: {exc}", paper_id=paper_id
            )
            self.state.instance(paper_id)["status"] = "failed"
            self.state.save()
            return None

        inst = self.state.instance(paper_id)
        inst.update(
            {
                "domain": instance["domain"],
                "instance_path": instance["instance_path"],
                "paper_json_path": instance["paper_json_path"],
                "structure_detection_dir": instance["structure_detection_dir"],
                "status": "running",
            }
        )
        self.state.save()

        missing = [p for p in (instance["instance_path"], instance["paper_json_path"]) if not Path(p).is_file()]
        if missing:
            self.state.add_error(
                f"instance:{paper_id}", "unknown_failure", f"missing input files: {missing}", paper_id=paper_id
            )
            inst["status"] = "failed"
            self.state.save()
            return None

        self.state.set_stage("direct_solve", paper_id=paper_id)
        inst["direct_solve"] = ensure_direct_solve(instance, self.cfg)
        self.state.save()

        self.state.set_stage("structure_bootstrap", paper_id=paper_id)
        bootstrap = ensure_labels_bootstrapped(instance, self.cfg)
        inst["structure_bootstrap"] = bootstrap
        self.state.save()
        if bootstrap["status"] == "failed":
            self.state.add_error(
                f"instance:{paper_id}",
                "structure_detection_failure",
                f"automatic structure-detection bootstrap did not produce a candidate pool: {bootstrap}",
                paper_id=paper_id,
            )
        return instance

    def _run_instance(self, raw_entry: dict[str, Any]) -> None:
        instance = self._prepare(raw_entry)
        if instance is None:
            return
        paper_id = instance["paper_id"]
        evidence = Evidence(paper_id)
        candidates = s1_initial.run(self, instance, evidence)
        if not candidates or self.cfg.get("structure_only"):
            return

        if self.cfg.get("stage2", {}).get("enabled", True):
            candidates += s2_adaptive.run(self, instance, evidence)

        self.state.instance(paper_id)["status"] = "completed"
        self.state.save()

    def _summarise(self) -> None:
        totals = {
            "n_instances": len(self.state.data["instances"]),
            "n_candidates": 0,
            "n_structure_ok": 0,
            "n_stage2_evaluated": 0,
            "n_lr_trials": 0,
            "n_failed_trials": 0,
        }
        for inst in self.state.data["instances"].values():
            totals["n_stage2_evaluated"] += int((inst.get("stage2") or {}).get("n_evaluated") or 0)
            def count_trials(record: dict[str, Any]) -> None:
                runs = list((record.get("evaluation") or {}).get("runs") or [])
                totals["n_lr_trials"] += len(runs)
                totals["n_failed_trials"] += sum(1 for r in runs if r.get("status") == "failed")

            for cand in (inst.get("candidates") or {}).values():
                totals["n_candidates"] += 1
                if (cand.get("structure") or {}).get("status") == "ok":
                    totals["n_structure_ok"] += 1
                count_trials(cand)

            baseline = inst.get("expert_baseline")
            if isinstance(baseline, dict):
                count_trials(baseline)
        self.state.data["summary"]["totals"] = totals
        self.state.save()
