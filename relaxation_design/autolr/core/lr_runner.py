from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from ..family_space import FamilySpace
from .metrics import compute_dual_auc, downsample_trajectory
from .subproblem_analysis import normalize_subproblem_telemetry
from ..util import read_json, run_command, write_json

FAILURE_BUNDLE_SETUP = "bundle_setup_failure"
FAILURE_SUBPROBLEM = "subproblem_failure"
FAILURE_SUBPROBLEM_UNBOUNDED = "subproblem_unbounded"
FAILURE_SUBPROBLEM_TIMEOUT = "subproblem_timeout"
FAILURE_INVALID_BOUND = "invalid_dual_bound"
FAILURE_NO_DUAL_BOUND = "no_dual_bound"
FAILURE_HARD_TIMEOUT = "hard_timeout"
FAILURE_OOM_KILLED = "oom_killed"
FAILURE_UNKNOWN = "unknown_failure"

_SUBPROBLEM_FAILURE_TERMINATIONS: dict[str, tuple[str, str]] = {
    "subproblem_unbounded": (
        FAILURE_SUBPROBLEM_UNBOUNDED,
        "Subproblem became unbounded mid-run (a structural side-effect of the relaxation's "
        "constraint partitioning); DualAUC uses the certified prefix only.",
    ),
    "subproblem_timeout": (
        FAILURE_SUBPROBLEM_TIMEOUT,
        "Subproblem hit its time limit without finding any feasible solution mid-run; "
        "DualAUC uses the certified prefix only.",
    ),
    "subproblem_failed": (
        FAILURE_SUBPROBLEM,
        "Subproblem solve failed mid-run; DualAUC uses the certified prefix only.",
    ),
}

_SUBPROBLEM_MARKERS = ("subproblem solve failed", "subproblem_failed", "initial subproblem")

_PHASE_MARKERS: tuple[tuple[str, str], ...] = (
    ("AUTOLR_PHASE: model_setup_done", "bundle_loop"),
    ("AUTOLR_PHASE: bundle_loop_done", "primal_recovery"),
    ("AUTOLR_PHASE: primal_recovery_done", "finalization"),
)


def _infer_timeout_phase(stdout: str) -> str:
    phase = "startup"
    for marker, next_phase in _PHASE_MARKERS:
        if marker in stdout:
            phase = next_phase
    return phase


class LRRunner:
    def __init__(self, cfg: dict[str, Any], run_dir: Path, budget_sec: float) -> None:
        self.cfg = cfg
        self.lr_cfg = cfg["lr"]
        self.repo_root = Path(cfg["repo_root"])
        self.script = self.repo_root / "lr_engine" / "run_lr.jl"
        self.plot_script = Path(__file__).resolve().parent / "plots" / "plot_lr.py"
        self.run_dir = run_dir
        self.budget = float(budget_sec)
        self.timeout = (
            float(self.lr_cfg.get("startup_timeout_sec", 120.0))
            + self.budget
            + float(self.lr_cfg.get("primal_recovery_budget_sec", 60.0))
            + float(self.lr_cfg.get("finalization_grace_sec", 20.0))
            + float(self.lr_cfg.get("hard_kill_grace_sec", 10.0))
        )

    def _trial_dir(self, paper_id: str, candidate_id: str, kind: str, label: str) -> Path:
        return self.run_dir / "lr" / paper_id / candidate_id / f"{kind}_{label}"

    def build_config(
        self, instance: dict[str, Any], candidate: Any, bundle_params: dict[str, Any]
    ) -> dict[str, Any]:
        base = dict(self.lr_cfg.get("base_bundle_params", {}))
        base.update(bundle_params)
        termination = {"max_time_sec": self.budget}
        for key, value in (self.lr_cfg.get("termination_extra") or {}).items():
            if value is not None:
                termination[key] = value
        subproblem_solver: dict[str, Any] = {"solver_type": self.lr_cfg.get("solver_type", "gurobi")}
        subproblem_solver["parallel"] = bool(self.lr_cfg.get("subproblem_parallel", False))
        primal_recovery = dict(self.lr_cfg.get("primal_recovery", {"enabled": False}))
        return {
            "instance_path": instance["instance_path"],
            "paper_id": instance["paper_id"],
            "paper_json_path": instance["paper_json_path"],
            "algorithm": "bundle",
            "relaxation": {"strategy": "agent", "agent": {"indices": list(candidate.indices)}},
            "subproblem_solver": subproblem_solver,
            "multiplier_init": {"method": "zero"},
            "bundle": base,
            "termination": termination,
            "primal_recovery": dict(primal_recovery),
            "verbose": bool(self.lr_cfg.get("verbose", False)),
            "log_frequency": int(self.lr_cfg.get("log_frequency", 25)),
        }

    def run_trial(
        self,
        instance: dict[str, Any],
        candidate: Any,
        bundle_params: dict[str, Any],
        *,
        kind: str,
        label: str,
        reference_bound: float | None = None,
    ) -> dict[str, Any]:
        params = dict(bundle_params)
        trial_dir = self._trial_dir(instance["paper_id"], candidate.candidate_id, kind, label)
        trial_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = trial_dir / "config.json"
        result_path = trial_dir / "result.json"
        log_path = trial_dir / "run.log"
        if result_path.exists():
            result_path.unlink()

        lr_config = self.build_config(instance, candidate, params)
        write_json(cfg_path, lr_config)

        julia_cmd = [self.cfg["julia_bin"]]
        if lr_config["subproblem_solver"].get("parallel"):
            julia_threads = str(self.lr_cfg.get("julia_threads", "auto"))
            julia_cmd += ["-t", julia_threads]
        julia_cmd += [str(self.script), str(cfg_path), str(result_path)]

        proc = run_command(
            julia_cmd,
            cwd=self.script.parent,
            timeout=self.timeout,
        )
        try:
            log_path.write_text(
                f"$ {' '.join(proc['cmd'])}\n\n--- stdout ---\n{proc['stdout']}\n--- stderr ---\n{proc['stderr']}\n",
                encoding="utf-8",
            )
        except OSError:
            pass

        record: dict[str, Any] = {
            "kind": kind,
            "label": label,
            "params": params,
            "budget_sec": self.budget,
            "subprocess_sec": proc["duration_sec"],
            "config_path": str(cfg_path),
            "result_path": str(result_path) if result_path.is_file() else None,
            "log_path": str(log_path),
        }

        if not result_path.is_file():
            record.update(self._classify_process_failure(proc))
            return record

        try:
            result = read_json(result_path)
        except Exception as exc:  # noqa: BLE001
            record.update(
                {
                    "status": "failed",
                    "failure": FAILURE_UNKNOWN,
                    "message": f"Could not parse LR result JSON: {type(exc).__name__}: {exc}",
                    "dual_auc": None,
                    "dual_auc_score": None,
                    "final_dual_bound": None,
                }
            )
            return record

        record.update(
            self._evaluate_result(
                result,
                proc,
                reference_bound,
                constraint_family_by_name=(
                    FamilySpace.from_instance(instance).constraint_name_to_family_id
                ),
            )
        )
        record["convergence_plot_path"] = self._generate_convergence_plot(result_path)
        if not self.lr_cfg.get("keep_result_json", True) and record.get("status") != "failed":
            try:
                result_path.unlink()
                record["result_path"] = None
            except OSError:
                pass
        return record

    def _generate_convergence_plot(self, result_path: Path) -> str | None:
        run_command(
            [self.cfg["python_bin"], str(self.plot_script), str(result_path)],
            cwd=self.plot_script.parent,
            timeout=30.0,
        )
        png_path = result_path.parent / "plots_lr" / f"{result_path.stem}_convergence.png"
        return str(png_path) if png_path.is_file() else None

    def _classify_process_failure(self, proc: dict[str, Any]) -> dict[str, Any]:
        text = f"{proc['stdout']}\n{proc['stderr']}".lower()
        timeout_phase = None
        if proc["timed_out"]:
            failure = FAILURE_HARD_TIMEOUT
            timeout_phase = _infer_timeout_phase(proc["stdout"])
            message = (
                f"Julia process exceeded the hard timeout ({self.timeout:.0f}s) while in the "
                f"'{timeout_phase}' phase (see budget.stage*_trial_sec and lr.startup_timeout_sec / "
                "primal_recovery_budget_sec / finalization_grace_sec) and wrote no result; "
                "no valid dual bound was recorded for this trial."
            )
        elif proc["returncode"] == -9:
            failure = FAILURE_OOM_KILLED
            message = (
                "run_lr.jl exited with returncode=-9 without writing a result: killed from "
                "outside the runner, most likely by the kernel's OOM killer."
            )
        elif any(marker in text for marker in _SUBPROBLEM_MARKERS):
            failure = FAILURE_SUBPROBLEM
            message = "Subproblem solve failed before any result was written."
        elif proc["returncode"] not in (0, None):
            failure = FAILURE_BUNDLE_SETUP
            message = f"run_lr.jl exited with returncode={proc['returncode']} without writing a result."
        else:
            failure = FAILURE_UNKNOWN
            message = "run_lr.jl produced no result file."
        return {
            "status": "failed",
            "failure": failure,
            "message": message,
            "timeout_phase": timeout_phase,
            "stderr_tail": proc["stderr"][-2000:],
            "dual_auc": None,
            "dual_auc_score": None,
            "final_dual_bound": None,
            "trajectory": [],
        }

    def _evaluate_result(
        self,
        result: dict[str, Any],
        proc: dict[str, Any],
        reference_bound: float | None = None,
        *,
        constraint_family_by_name: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        status = str(result.get("status", "unknown"))
        termination = str(result.get("termination_reason", ""))
        sense = str(result.get("objective_sense", "Min"))

        base: dict[str, Any] = {
            "lr_status": status,
            "termination_reason": termination,
            "objective_sense": sense,
            "iters": result.get("iters"),
            "wall_time_sec": result.get("wall_time_sec"),
            "best_dual_value_reported": result.get("best_dual_value"),
            "best_primal_value": result.get("best_primal_value"),
            "gap": result.get("gap"),
            "decomposition_info": result.get("decomposition_info"),
            "subproblem_analysis": normalize_subproblem_telemetry(
                result.get("subproblem_telemetry"),
                constraint_family_by_name=constraint_family_by_name,
            ),
            "master_status": (result.get("bundle") or {}).get("master_status"),
            "used_subproblem_bound": any(result.get("dual_obj_is_bound_history") or []),
            "proximity_clamp_hit": bool(result.get("proximity_clamp_hit", False)),
            "final_primal_recovery": (result.get("bundle") or {}).get("final_primal_recovery"),
        }

        if status != "ok":
            base.update(
                {
                    "status": "failed",
                    "failure": FAILURE_BUNDLE_SETUP,
                    "message": f"LR result status={status!r}",
                    "dual_auc": None,
                    "dual_auc_score": None,
                    "final_dual_bound": None,
                    "trajectory": [],
                }
            )
            return base

        if termination == "weak_duality_violated":
            base.update(
                {
                    "status": "failed",
                    "failure": FAILURE_INVALID_BOUND,
                    "message": "Weak duality violated; recorded dual bounds are not certified.",
                    "dual_auc": None,
                    "dual_auc_score": None,
                    "final_dual_bound": None,
                    "trajectory": [],
                }
            )
            return base

        auc = compute_dual_auc(
            result.get("dual_history") or [],
            result.get("iter_time_history") or [],
            horizon=self.budget,
            objective_sense=sense,
            reference_bound=reference_bound,
        )
        max_points = int(self.cfg["state"].get("max_trajectory_points", 200))
        base.update(
            {
                "dual_auc": auc["dual_auc"],
                "dual_auc_mean": auc["dual_auc_mean"],
                "normalized_dual_auc": auc.get("normalized_dual_auc"),
                "dual_auc_score": auc["dual_auc_score"],
                "reference_bound": auc.get("reference_bound"),
                "final_dual_bound": auc["final_dual_bound"],
                "n_bound_points": auc["n_points"],
                "first_bound_time_sec": auc.get("first_bound_time_sec"),
                "trajectory": downsample_trajectory(auc["trajectory"], max_points),
            }
        )

        subproblem_failure = _SUBPROBLEM_FAILURE_TERMINATIONS.get(termination)

        if not auc["valid"]:
            failure, message = (
                subproblem_failure
                if subproblem_failure
                else (
                    FAILURE_NO_DUAL_BOUND,
                    f"{auc['reason']} (unexpected: the pre-loop subproblem solve "
                    f"should have certified one -- inspect result.json)",
                )
            )
            base.update({"status": "failed", "failure": failure, "message": message})
            return base

        if subproblem_failure:
            failure, message = subproblem_failure
            base.update({"status": "partial", "failure": failure, "message": message})
            return base

        best = base.get("best_dual_value_reported")
        if isinstance(best, (int, float)) and not math.isfinite(float(best)):
            base["best_dual_value_reported"] = None

        base.update({"status": "ok", "failure": None, "message": None})
        base["stdout_tail"] = proc["stdout"][-500:] if proc["stdout"] else ""
        return base
