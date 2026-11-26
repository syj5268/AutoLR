from __future__ import annotations

import datetime
import json
import math
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from . import PROMPT_VERSION, SCHEMA_VERSION
from .artifacts import WorkDir, atomic_publish, sha256_file, sha256_text
from .instance_summary import summarize_npz
from .llm_client import (LLMAPIError, LLMClient, LLMFormatError, MASKED_KEY)
from .schemas import FailurePacket
from .smoke import JuliaRunner, JuliaRunResult, REPO_ROOT
from .validation import (StaticIssue, _strip_strings_and_comments,
                         check_generated_code, first_failure_kind)

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")

BUDGET_ROW_STATUSES = ("skipped_budget", "over_cap")
BLIND_PROMPT_FRAGMENTS = {"TASK": "task_blind", "EVALUATION": "evaluation_blind",
                          "REVISE_MEASURES": "revise_measures_blind",
                          "LR_INPUTS": "lr_inputs_blind"}
BUDGET_OUTPUT_KEYS = ("replay_total_budget_sec", "cumulative_recovery_sec",
                      "n_states_called", "n_states_skipped_budget",
                      "n_states_over_cap", "best_found_cumulative_sec")


class FatalOrchestrationError(Exception):
    pass


@dataclass
class RunSettings:
    instance_path: str
    model_jl_path: str
    output_path: str
    api_key: str
    relax_group_keys: list[str] = field(default_factory=list)
    paper_json_path: str = ""
    provider: str = "anthropic"
    base_url: str = ""
    model: str = "claude-opus-5-5"
    max_output_tokens: int = 128000
    api_timeout: float = 600.0
    reasoning_effort: str = "high"
    paper_id: str = ""
    max_repairs: int = 5
    julia_solver: str = "gurobi"
    julia_timeout: float = 900.0
    julia_bin: str = "julia"
    work_dir: Optional[str] = None
    max_forbidden_streak: int = 3
    reference_incumbent: Optional[float] = None
    external_states_path: Optional[str] = None
    lr_dependence_gate: bool = True
    history_initial_candidates: int = 3
    history_rounds: int = 3
    lr_blind: bool = False
    replay_total_budget_sec: Optional[float] = None
    extra_train_instances: list[dict[str, Any]] = field(default_factory=list)
    train_label: str = ""
    min_improvement: float = 0.0


@dataclass
class RunReport:
    status: str
    output_path: Optional[str] = None
    work_dir: Optional[str] = None
    n_repairs_used: int = 0
    fatal_reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.status in ("generated_success", "repaired_success")


_PROMPT_PLACEHOLDER_RE = re.compile(r"\[\[([A-Z][A-Z0-9_]*)\]\]")


def load_prompt(name: str, prompts_dir: str = PROMPTS_DIR,
                fragments: Optional[dict[str, str]] = None) -> str:
    with open(os.path.join(prompts_dir, name), "r", encoding="utf-8") as f:
        text = f.read()

    def fragment(match: re.Match, depth: int) -> str:
        stem = (fragments or {}).get(match.group(1), match.group(1).lower())
        path = os.path.join(prompts_dir, stem + ".txt")
        if depth > 5 or not os.path.isfile(path):
            return match.group(0)
        with open(path, "r", encoding="utf-8") as f:
            body = f.read().rstrip("\n")
        return _PROMPT_PLACEHOLDER_RE.sub(
            lambda m: fragment(m, depth + 1), body)

    return _PROMPT_PLACEHOLDER_RE.sub(lambda m: fragment(m, 0), text)


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _slim_summary(summary: dict) -> dict:
    excluded = {"path", "sha256"}
    return {k: v for k, v in summary.items() if k not in excluded}


def _numbered_code(code: str) -> str:
    lines = code.splitlines()
    width = max(3, len(str(len(lines))))
    return "\n".join(f"{i:{width}d}| {ln}"
                     for i, ln in enumerate(lines, 1))


def _num_stats(xs: list) -> Optional[dict]:
    xs = [float(x) for x in xs if isinstance(x, (int, float))]
    if not xs:
        return None
    return {"min": min(xs), "max": max(xs), "mean": sum(xs) / len(xs),
            "n": len(xs)}


def quality_from_smoke(output: dict, code: str) -> dict:
    iters = output.get("iterations", []) if isinstance(output, dict) else []
    objs, runtimes, gaps = [], [], []
    for it in iters:
        if not it.get("ok"):
            continue
        p = it.get("objective_value")
        rt = it.get("runtime_sec")
        d = it.get("dual_objective")
        isinstance(p, (int, float)) and objs.append(p)
        isinstance(rt, (int, float)) and runtimes.append(rt)
        if isinstance(p, (int, float)) and isinstance(d, (int, float)):
            gaps.append(abs(p - d) / max(abs(p), 1e-12))
    lines = [ln for ln in code.splitlines() if ln.strip()]
    return {
        "objective": _num_stats(objs),
        "runtime_sec": _num_stats(runtimes),
        "lr_gap_proxy": _num_stats(gaps),
        "code": {"n_lines": len(lines), "n_chars": len(code)},
    }


def _compact_validation(validation: Optional[dict], max_items: int = 10) -> Optional[dict]:
    if not isinstance(validation, dict):
        return validation
    out = dict(validation)
    for key in ("missing_variables", "unknown_variables", "non_finite_variables",
                "domain_violations", "bound_violations", "violated_constraints"):
        v = out.get(key)
        if isinstance(v, list) and len(v) > max_items:
            out[key + "_total"] = len(v)
            out[key] = v[:max_items]
    return out


class Orchestrator:
    def _render_prompt(self, text: str) -> str:
        n_train = len(self.s.extra_train_instances) + 1
        values = {
            "RECOVERY_BUDGET_SEC": f"{float(self.s.replay_total_budget_sec):g}",
            "TRAIN_INSTANCES": (f"{n_train} training instances" if n_train > 1
                                else "1 training instance"),
            "MIN_IMPROVEMENT": f"{float(self.s.min_improvement):g}",
        }
        return _PROMPT_PLACEHOLDER_RE.sub(
            lambda m: values.get(m.group(1), m.group(0)), text)

    def __init__(
        self,
        settings: RunSettings,
        *,
        llm_client: LLMClient,
        julia_runner: Optional[JuliaRunner] = None,
        workdir: Optional[WorkDir] = None,
        prompts_dir: str = PROMPTS_DIR,
        workdir_root: Optional[str] = None,
    ) -> None:
        self.s = settings
        if not settings.external_states_path:
            raise ValueError("external_states_path is required: programs are "
                             "replayed on saved LR states")
        if settings.replay_total_budget_sec is None or not (
                math.isfinite(settings.replay_total_budget_sec)
                and settings.replay_total_budget_sec > 0):
            raise ValueError("replay_total_budget_sec must be finite and > 0")
        if (settings.history_initial_candidates < 1
                or settings.history_rounds < 0):
            raise ValueError("history_initial_candidates must be >= 1 "
                             "and history_rounds >= 0")
        if not (math.isfinite(settings.min_improvement)
                and settings.min_improvement >= 0):
            raise ValueError("min_improvement must be finite and >= 0")
        for item in settings.extra_train_instances:
            if not (isinstance(item, dict) and item.get("instance_path")
                    and item.get("states_path")):
                raise ValueError("each extra training instance needs "
                                 "instance_path and states_path")
        self.llm = llm_client
        self.julia = julia_runner or JuliaRunner(
            julia_bin=settings.julia_bin, timeout_sec=settings.julia_timeout
        )
        self.run_id = uuid.uuid4().hex[:12]
        if workdir is None and not settings.work_dir:
            root = workdir_root or os.path.join(REPO_ROOT, "results",
                                                "primal_heuristic", "runs")
            settings.work_dir = os.path.join(
                root, f"{settings.paper_id}_{self.run_id}")
        self.workdir = workdir or WorkDir(settings.work_dir,
                                          secrets=[settings.api_key])
        self._input_hashes: dict[str, str] = {}
        self._last_quality: Optional[dict] = None
        self._last_smoke_output: Optional[dict] = None
        self._last_attempt_output: Optional[dict] = None
        history_dir = os.path.join(prompts_dir, "history")
        swap = BLIND_PROMPT_FRAGMENTS if settings.lr_blind else None

        def prompt(name: str) -> str:
            return self._render_prompt(load_prompt(name, history_dir, swap))
        self.prompt_history_system = prompt("system.txt")
        self.prompt_plan = prompt("plan.txt")
        self.prompt_propose_assigned = prompt("propose_assigned.txt")
        self.prompt_correct = prompt("correct.txt")
        self.prompt_revise = prompt("revise.txt")
        self.manifest: dict[str, Any] = {
            "run_id": self.run_id,
            "schema_version": SCHEMA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "started_at": _now_iso(),
            "llm": self.llm.describe(),
            "settings": {
                k: v for k, v in vars(settings).items() if k != "api_key"
            },
            "events": [],
            "attempts": [],
        }

    def _event(self, kind: str, **info: Any) -> None:
        entry = {"t": _now_iso(), "event": kind, **info}
        self.manifest["events"].append(entry)
        print(f"[primal-heuristic] {kind}: " +
              json.dumps({k: v for k, v in info.items() if k != 'detail'},
                         ensure_ascii=False, default=str)[:400])

    def _save_manifest(self) -> None:
        self.workdir.save_json("manifest.json", self.manifest)

    def _save_llm_usage(self) -> None:
        summary = getattr(self.llm, "usage_summary", None)
        if summary is None:
            return
        self.manifest["llm_usage"] = summary()
        self.workdir.save_json("llm_usage.json", {
            "summary": self.manifest["llm_usage"],
            "calls": list(getattr(self.llm, "usage_records", [])),
        })

    def _request_meta(self, attempt: int, extra: Optional[dict] = None) -> dict:
        meta = {
            "schema_version": SCHEMA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "run_id": self.run_id,
            "problem_id": self.s.paper_id,
            "attempt": attempt,
            "input_file_hashes": self._input_hashes,
        }
        if extra:
            meta.update(extra)
        return meta

    def _base_julia_config(self) -> dict[str, Any]:
        return {
            "paper_id": self.s.paper_id,
            "instance_path": os.path.abspath(self.s.instance_path),
            "model_jl_path": os.path.abspath(self.s.model_jl_path),
            "solver": self.s.julia_solver,
            **({"lr_blind": True} if self.s.lr_blind else {}),
        }

    def _run_probe(self) -> dict[str, Any]:
        cfg = self._base_julia_config()
        cfg.update({
            "mode": "probe",
            "output_path": self.workdir.file("probe_result.json"),
        })
        res = self.julia.run(cfg, config_path=self.workdir.file("probe_config.json"))
        self.workdir.save_json("probe_run.json", {
            "returncode": res.returncode, "timed_out": res.timed_out,
            "duration_sec": res.duration_sec,
            "stdout_tail": res.stdout_tail, "stderr_tail": res.stderr_tail,
        })
        if res.timed_out:
            raise FatalOrchestrationError(
                f"model probe timed out after {self.s.julia_timeout}s")
        if not res.output or res.output.get("status") != "ok":
            msg = (res.output or {}).get("message", res.output_error or
                   f"probe failed (exit={res.returncode})")
            raise FatalOrchestrationError(f"model probe failed: {msg} | "
                                          f"stderr: {res.stderr_tail[-1000:]}")
        return res.output

    def _run_lr_evidence(self, relax_keys: list[str]) -> dict:
        def failed(reason: str) -> dict:
            self._event("lr_evidence_skipped", reason=reason[:200])
            raise FatalOrchestrationError(
                f"required LR evidence failed: {reason}")

        try:
            cfg = self._base_julia_config()
            cfg.update({
                "mode": "evidence_from_states",
                "relax_group_keys": relax_keys,
                "replay_states_path": os.path.abspath(self.s.external_states_path),
                "output_path": self.workdir.file("lr_evidence_result.json"),
            })
            res = self.julia.run(
                cfg, config_path=self.workdir.file("lr_evidence_config.json"))
            self.workdir.save_json("lr_evidence_run.json", {
                "returncode": res.returncode, "timed_out": res.timed_out,
                "duration_sec": res.duration_sec,
                "stdout_tail": res.stdout_tail, "stderr_tail": res.stderr_tail,
            })
            if res.timed_out:
                return failed("timed out")
            if not res.output or res.output.get("status") != "ok":
                msg = (res.output or {}).get("message") or (
                    res.output_error or f"exit={res.returncode}")
                return failed(str(msg))
            evidence = res.output.get("evidence")
            if not isinstance(evidence, dict):
                return failed("result has no 'evidence' dict")
            self._event("lr_evidence_ok",
                        iterations=evidence.get("iterations_run"),
                        n_dual=(evidence.get("multipliers") or {}).get("n_dual")
                        if isinstance(evidence.get("multipliers"), dict) else None,
                        n_changed=(evidence.get("solution_change") or {}).get("n_changed"))
            self.workdir.save_json("lr_evidence_output.json", res.output)
            return evidence
        except FatalOrchestrationError:
            raise
        except Exception as e:  # noqa: BLE001
            raise FatalOrchestrationError(
                f"required LR evidence failed: exception: {e}") from e

    def _run_smoke(self, candidate_path: str, tag: str, relax_keys: list[str],
                   *, replay_states_path: str,
                   extra_cfg: Optional[dict[str, Any]] = None
                   ) -> JuliaRunResult:
        cfg = self._base_julia_config()
        cfg.update({
            "mode": "smoke",
            "candidate_path": os.path.abspath(candidate_path),
            "relax_group_keys": relax_keys,
            "iterations": 1,
            "output_path": self.workdir.file(f"smoke_{tag}_result.json"),
            "replay_states_path": os.path.abspath(replay_states_path),
            "replay_total_budget_sec": float(self.s.replay_total_budget_sec),
        })
        if extra_cfg:
            cfg.update(extra_cfg)
        return self.julia.run(
            cfg, config_path=self.workdir.file(f"smoke_{tag}_config.json"))

    def _packet_from_static(self, attempt: int, issues) -> FailurePacket:
        return FailurePacket(
            attempt=attempt,
            failure_kind=first_failure_kind(issues),
            phase="static_validation",
            message="; ".join(f"[{i.label}] {i.message}" for i in issues)[:2000],
        )

    def _packet_from_smoke(self, attempt: int, res: JuliaRunResult) -> FailurePacket:
        if res.timed_out:
            return FailurePacket(
                attempt=attempt, failure_kind="timeout",
                phase="smoke_subprocess",
                message=f"Julia smoke subprocess exceeded hard timeout "
                        f"({self.s.julia_timeout}s) and was killed",
                stdout_tail=res.stdout_tail[-2000:],
                stderr_tail=res.stderr_tail[-2000:],
            )
        out = res.output
        if not out:
            return FailurePacket(
                attempt=attempt, failure_kind="runtime_exception",
                phase="smoke_subprocess", exit_code=res.returncode,
                message=res.output_error or
                        f"smoke runner produced no output (exit={res.returncode})",
                stdout_tail=res.stdout_tail[-2000:],
                stderr_tail=res.stderr_tail[-2000:],
            )
        failure = out.get("failure") or {}
        validation = _compact_validation(failure.get("validation"))
        kind = out.get("failure_kind") or "runtime_exception"
        return FailurePacket(
            attempt=attempt,
            failure_kind=kind,
            phase=out.get("phase", "deterministic_candidate_validation"),
            iteration=failure.get("iteration"),
            exit_code=res.returncode,
            exception_type=failure.get("exception_type"),
            message=str(out.get("message") or failure.get("message") or "")[:2000],
            stacktrace=str(failure.get("stacktrace")
                           or out.get("stacktrace") or "")[:4000],
            candidate_diagnostics=failure.get("candidate_diagnostics") or {},
            validation=validation,
            runtime_sec=failure.get("runtime_sec"),
            stdout_tail=res.stdout_tail[-2000:],
            stderr_tail=res.stderr_tail[-2000:],
        )

    @staticmethod
    def _lr_independent_packet(attempt: int, verdict: dict) -> FailurePacket:
        n = verdict.get("states_compared")
        n_instances = verdict.get("instances_compared")
        recovery_stage = verdict.get("compared_stage") == "repair"
        what = ("the solution its recovery function returns (before "
                "improvement)" if recovery_stage else "its returned solution")
        where = (f"The final state of each of the {n_instances} training "
                 "instances was" if n_instances else f"The same {n} states were")
        return FailurePacket(
            attempt=attempt, failure_kind="lr_independent",
            phase="lr_dependence",
            message=(
                f"This recovery is feasible, but {what} does not depend on the "
                f"LR state. {where} replayed "
                "with the LR information (raw_data[\"variables\"], the "
                "multipliers, the subgradient and the aggregate primal) "
                "replaced by uninformative values, the incumbent and dual "
                "bound unchanged, and every state "
                + ("gave the identical recovery solution" if recovery_stage
                   else "returned the identical solution")
                + ". The code must recover a primal solution from the "
                "LR state; one that ignores it is rejected whatever its "
                "objective. Let the relaxed solution, the aggregate primal or "
                "the multipliers decide part of the "
                + ("recovery's solution." if recovery_stage
                   else "returned solution.")))

    @staticmethod
    def _raise_on_infrastructure_error(res: JuliaRunResult) -> None:
        if (not res.timed_out and res.output
                and res.output.get("status") == "error"):
            raise FatalOrchestrationError(
                f"smoke infrastructure error (phase="
                f"{res.output.get('phase')}): {res.output.get('message')}")

    @staticmethod
    def _replay_complete(res: JuliaRunResult) -> bool:
        if res.timed_out or not res.output or res.output.get("status") != "passed":
            return False
        n_done = res.output.get("n_iterations_completed", 0)
        n_req = res.output.get("n_iterations_requested", 1)
        return n_done == n_req == 1

    @staticmethod
    def _improvement_failure_packet(output: dict,
                                    attempt: int) -> Optional[FailurePacket]:
        for row in output.get("iterations", []):
            outcome = (row.get("improvement") if isinstance(row, dict) else None) or {}
            if outcome.get("ok") is False:
                kind = outcome.get("failure_kind") or "runtime_exception"
                return FailurePacket(
                    attempt=attempt, failure_kind=kind,
                    phase="improvement", iteration=row.get("iteration"),
                    exception_type=outcome.get("exception_type"),
                    stacktrace=str(outcome.get("stacktrace") or "")[:4000],
                    runtime_sec=outcome.get("runtime_sec"),
                    message=str(outcome.get("message") or
                                "Improvement rejected; repair retained")[:2000],
                    validation=_compact_validation(outcome.get("validation")),
                    candidate_diagnostics=(
                        outcome.get("candidate_diagnostics") or {}))
        return None

    def _train_instances(self) -> list[dict[str, Any]]:
        s = self.s

        def stem(path: str) -> str:
            return os.path.splitext(os.path.basename(path))[0]
        out = [{"label": s.train_label or stem(s.instance_path),
                "instance_path": os.path.abspath(s.instance_path),
                "states_path": (os.path.abspath(s.external_states_path)
                                if s.external_states_path else None),
                "reference_incumbent": s.reference_incumbent,
                "dual_bound": None, "primary": True}]
        for item in s.extra_train_instances:
            out.append({"label": item.get("label") or stem(item["instance_path"]),
                        "instance_path": os.path.abspath(item["instance_path"]),
                        "states_path": os.path.abspath(item["states_path"]),
                        "reference_incumbent": item.get("reference_incumbent"),
                        "dual_bound": item.get("dual_bound"), "primary": False})
        return out

    def _replay_train_instance(self, candidate_path: str, tag: str,
                               relax_keys: list[str], inst: dict[str, Any],
                               attempt: int
                               ) -> tuple[Optional[FailurePacket], Optional[dict]]:
        res = self._run_smoke(
            candidate_path, tag, relax_keys,
            replay_states_path=inst["states_path"],
            extra_cfg={"instance_path": inst["instance_path"]})
        self.workdir.save_json(f"smoke_{tag}.json", {
            "returncode": res.returncode, "timed_out": res.timed_out,
            "duration_sec": res.duration_sec, "instance": inst["label"],
            "stdout_tail": res.stdout_tail, "stderr_tail": res.stderr_tail,
            "output": res.output,
        })
        self._last_attempt_output = res.output
        self._raise_on_infrastructure_error(res)
        if self._replay_complete(res):
            packet = self._improvement_failure_packet(res.output, attempt)
            if packet is None:
                self._event("train_instance_passed", tag=tag,
                            instance=inst["label"])
                return None, res.output
        else:
            packet = self._packet_from_smoke(attempt, res)
        packet = packet.model_copy(update={
            "message": (f"On training instance {inst['label']}: "
                        + packet.message)[:2000]})
        self._event("smoke_failed", tag=tag, failure_kind=packet.failure_kind,
                    iteration=packet.iteration, instance=inst["label"])
        return packet, None

    def _evaluate_candidate(self, code: str, attempt: int, tag: str,
                            relax_keys: list[str], *,
                            replay_states_path: str) -> Optional[FailurePacket]:
        candidate_path = self.workdir.save_text(f"candidate_{tag}.jl", code)
        issues = check_generated_code(code)
        if self.s.lr_blind and re.search(
                r"\brelaxed_data\b", _strip_strings_and_comments(code)):
            issues.append(StaticIssue(
                "forbidden_operation", "lr_state_access",
                "the LR-blind program may not read lr.relaxed_data"))
        if issues:
            self._last_attempt_output = None
            self._last_quality = None
            self._last_smoke_output = None
            packet = self._packet_from_static(attempt, issues)
            self.workdir.save_json(f"smoke_{tag}.json", {
                "status": "failed", "phase": "static_validation",
                "issues": [vars(i) for i in issues],
            })
            self._event("static_validation_failed", tag=tag,
                        failure_kind=packet.failure_kind)
            return packet

        res = self._run_smoke(candidate_path, tag, relax_keys,
                              replay_states_path=replay_states_path)
        self.workdir.save_json(f"smoke_{tag}.json", {
            "returncode": res.returncode, "timed_out": res.timed_out,
            "duration_sec": res.duration_sec,
            "stdout_tail": res.stdout_tail, "stderr_tail": res.stderr_tail,
            "output": res.output,
        })
        self._last_attempt_output = res.output

        self._raise_on_infrastructure_error(res)

        if self._replay_complete(res):
            n_done = res.output.get("n_iterations_completed", 0)
            packet = self._improvement_failure_packet(res.output, attempt)
            if packet is not None:
                return packet
            self._last_quality = quality_from_smoke(res.output, code)
            self._last_smoke_output = res.output
            obj = self._last_quality.get("objective") or {}
            rt = self._last_quality.get("runtime_sec") or {}
            self._event("smoke_passed", tag=tag, iterations=n_done,
                        best_obj=obj.get("min"),
                        mean_runtime_sec=rt.get("mean"),
                        n_lines=self._last_quality["code"]["n_lines"])
            return None

        self._last_quality = None
        self._last_smoke_output = None
        packet = self._packet_from_smoke(attempt, res)
        self._event("smoke_failed", tag=tag, failure_kind=packet.failure_kind,
                    iteration=packet.iteration)
        return packet

    @staticmethod
    def _compact_candidate_evidence(output: Any) -> Optional[dict]:
        if not isinstance(output, dict):
            return None
        rows: list[dict[str, Any]] = []
        for item in output.get("iterations", []):
            if not isinstance(item, dict):
                continue
            row: dict[str, Any] = {}
            for key in ("iteration", "ok", "status", "failure_kind",
                        "runtime_sec", "dual_objective", "objective_value",
                        "relative_gap", "cumulative_recovery_sec"):
                value = item.get(key)
                if isinstance(value, (bool, int, float, str)):
                    row[key] = value
            outcome = item.get("improvement")
            outcome = outcome if isinstance(outcome, dict) else {}
            for key, fallback in (("improvement_objective_raw", "objective_value"),
                                  ("improvement_accepted", "accepted"),
                                  ("hamming_from_repair", "hamming_from_repair")):
                value = item.get(key, outcome.get(fallback))
                if isinstance(value, (bool, int, float)):
                    row[key] = value
            if isinstance(item.get("improvement"), dict):
                outcome = item["improvement"]
                row["improvement"] = {
                    k: outcome[k] for k in (
                        "ok", "accepted", "failure_kind", "message",
                        "runtime_sec", "objective_value", "baseline_objective",
                        "reason", "candidate_diagnostics") if k in outcome}
                row["improvement"]["validation"] = (
                    Orchestrator._feedback_validation_summary(outcome.get("validation")))
            validation = Orchestrator._feedback_validation_summary(
                item.get("validation"))
            if validation is not None:
                row["validation"] = validation
            rows.append(row)
        return {
            "status": output.get("status"),
            "n_iterations_requested": output.get("n_iterations_requested"),
            "n_iterations_completed": output.get("n_iterations_completed"),
            "best_primal_bound": output.get("best_primal_bound"),
            "best_dual_bound": output.get("best_dual_bound"),
            "relative_gap": output.get("relative_gap"),
            **{key: output[key] for key in BUDGET_OUTPUT_KEYS
               if output.get(key) is not None},
            "iterations": rows,
        }

    @staticmethod
    def _failure_overview(output: Any) -> Optional[dict]:
        if not isinstance(output, dict):
            return None
        kinds: dict[str, int] = {}
        failing: list[Any] = []
        n_states = 0
        for row in output.get("iterations", []):
            if not isinstance(row, dict):
                continue
            n_states += 1
            outcome = row.get("improvement")
            outcome = outcome if isinstance(outcome, dict) else {}
            if row.get("ok") is False:
                kind = row.get("failure_kind") or "runtime_exception"
            elif outcome.get("ok") is False:
                kind = outcome.get("failure_kind") or "runtime_exception"
            else:
                continue
            label = str(kind)[:100]
            kinds[label] = kinds.get(label, 0) + 1
            failing.append(row.get("iteration"))
        if not failing:
            return None
        return {"n_states": n_states, "failure_kinds": kinds,
                "failing_iterations": failing}

    @staticmethod
    def _objective_trace(evidence: Any, sense: str) -> dict[str, Any]:
        def finite(value):
            return (isinstance(value, (int, float))
                    and not isinstance(value, bool) and math.isfinite(value))

        def rows(value):
            return [r for r in (value or {}).get("iterations", [])
                    if isinstance(r, dict)]

        def valid_objective(row):
            validation = row.get("validation") or {}
            value = row.get("objective_value")
            valid = (row.get("ok") is not False
                     and validation.get("is_feasible") is not False
                     and (row.get("ok") is True
                          or validation.get("is_feasible") is True))
            return value if valid and finite(value) else None

        best = None
        best_iteration = None
        trace = []
        for row in rows(evidence):
            iteration = row.get("iteration")
            outcome = row.get("improvement") or {}
            repair = outcome.get("baseline_objective")
            if not finite(repair):
                repair = None
            final = valid_objective(row)
            if final is not None and (best is None or (
                    final < best if sense == "Min" else final > best)):
                best, best_iteration = final, iteration
            row_out = {"iteration": iteration, "repair_objective": repair,
                       "returned_objective": final, "best_so_far": best}
            if row.get("status") in BUDGET_ROW_STATUSES:
                row_out["status"] = row["status"]
            if finite(row.get("cumulative_recovery_sec")):
                row_out["cumulative_recovery_sec"] = row["cumulative_recovery_sec"]
            for key in ("improvement_objective_raw", "improvement_accepted",
                        "hamming_from_repair"):
                if row.get(key) is not None:
                    row_out[key] = row[key]
            trace.append(row_out)
        return {"objective_sense": sense, "order": "saved_lr_states",
                "best_iteration": best_iteration, "states": trace}

    def _state_objectives(self, output: Any, sense: str) -> list[dict]:
        trace = self._objective_trace(
            self._compact_candidate_evidence(output), sense)
        return [{"iteration": row["iteration"],
                 "objective": row["returned_objective"]}
                for row in trace["states"]]

    @staticmethod
    def _feedback_validation_summary(validation: Any) -> Optional[dict]:
        if not isinstance(validation, dict):
            return None
        out: dict[str, Any] = {}
        for key in ("is_feasible", "objective_value", "total_violation",
                    "n_violated_constraints"):
            if key in validation and isinstance(
                    validation[key], (bool, int, float, str)):
                out[key] = validation[key]
        for key in ("missing_variables", "unknown_variables",
                    "non_finite_variables"):
            values = validation.get(key)
            if isinstance(values, list):
                out[key] = [value for value in values[:10]
                            if isinstance(value, str)]
                if len(values) > 10:
                    out[key + "_total"] = len(values)
        for key in ("domain_violations", "bound_violations",
                    "violated_constraints"):
            values = validation.get(key)
            if not isinstance(values, list):
                continue
            compact: list[dict[str, Any]] = []
            for value in values[:10]:
                if not isinstance(value, dict):
                    continue
                item = {
                    name: value[name]
                    for name in ("name", "variable", "sense", "lhs", "rhs",
                                 "violation", "value", "lower", "upper")
                    if name in value and isinstance(
                        value[name], (bool, int, float, str))
                }
                if item:
                    compact.append(item)
            out[key] = compact
            if len(values) > 10:
                out[key + "_total"] = len(values)
        return out or None

    @staticmethod
    def _lr_blanked_state(state: dict) -> dict:
        out = dict(state)
        variables = state.get("variables")
        if isinstance(variables, dict):
            out["variables"] = {k: 0.0 for k in variables}
        for key in ("subgradient", "dual_variables"):
            if isinstance(state.get(key), list):
                out[key] = [0.0] * len(state[key])
        out.pop("aggregate_primal", None)
        out.pop("iterates", None)
        return out

    def _lr_dependence_check(self, candidate_path: str, tag: str,
                             relax_keys: list[str], states_path: str, *,
                             reference_output: Optional[dict],
                             extra_cfg: Optional[dict[str, Any]] = None
                             ) -> Optional[dict]:
        if not os.path.isfile(states_path):
            return None
        try:
            with open(states_path, encoding="utf-8") as handle:
                payload = json.load(handle)
            states = payload.get("states")
            if not isinstance(states, list) or not states:
                return None
            blank_path = self.workdir.save_json(
                f"states_lr_blank_{tag}.json",
                {**payload, "states": [self._lr_blanked_state(st)
                                       if isinstance(st, dict) else st
                                       for st in states]})
            if reference_output is None:
                ref = self._run_smoke(
                    candidate_path, f"lr_ref_{tag}", relax_keys,
                    replay_states_path=states_path, extra_cfg=extra_cfg)
                reference_output = ref.output if isinstance(ref.output, dict) \
                    else None
            blank = self._run_smoke(
                candidate_path, f"lr_blank_{tag}", relax_keys,
                replay_states_path=blank_path, extra_cfg=extra_cfg)
        except Exception as e:  # noqa: BLE001
            self._event("lr_dependence_skipped", tag=tag, reason=str(e)[:200])
            return None
        if not isinstance(reference_output, dict) or not isinstance(
                blank.output, dict):
            self._event("lr_dependence_skipped", tag=tag,
                        reason="replay produced no output")
            return None
        verdict = self._lr_dependence_verdict(reference_output, blank.output)
        self._event("lr_dependence", tag=tag, **{
            k: verdict.get(k) for k in ("verdict", "states_compared",
                                        "states_identical")})
        return verdict

    @staticmethod
    def _lr_dependence_verdict(reference: dict, blank: dict) -> dict:
        def rows(o):
            return {r.get("iteration"): r for r in o.get("iterations", [])
                    if isinstance(r, dict)}

        blank_rows, reference_rows = rows(blank), rows(reference)
        use_repair = any(isinstance(r.get("repair_behavior"), dict)
                         for r in [*blank_rows.values(), *reference_rows.values()])

        def solution(row):
            if not isinstance(row, dict):
                return None
            if not use_repair and row.get("ok") is not True:
                return None
            behavior = row.get("repair_behavior" if use_repair else "behavior")
            if isinstance(behavior, dict) and isinstance(
                    behavior.get("full_hash"), str):
                return behavior["full_hash"]
            return None

        skip = ("skipped_budget",) if use_repair else BUDGET_ROW_STATUSES
        for k in [k for k, r in reference_rows.items()
                  if r.get("status") in skip
                  or (blank_rows.get(k) or {}).get("status") in skip]:
            reference_rows.pop(k)
            blank_rows.pop(k, None)
        if not blank_rows or not reference_rows:
            return {"verdict": "undetermined", "states_compared": 0,
                    "states_identical": 0}
        compared = identical = 0
        for k, row in reference_rows.items():
            a, b = solution(row), solution(blank_rows.get(k))
            if a is None and b is None:
                continue
            compared += 1
            identical += a == b
        need = 1 if len(reference_rows) == 1 else 2
        independent = compared >= need and identical == compared
        return {
            "verdict": ("independent" if independent else
                        "dependent" if compared >= need else "undetermined"),
            "states_compared": compared,
            "states_identical": identical,
            "compared_stage": "repair" if use_repair else "returned",
        }

    @staticmethod
    def _combine_lr_verdicts(per_instance: list[dict]) -> dict:
        decided = [v for v in per_instance
                   if v.get("verdict") in ("independent", "dependent")]
        verdict = ("dependent" if any(v["verdict"] == "dependent" for v in decided)
                   else "independent" if decided else "undetermined")
        stages = {v.get("compared_stage") for v in decided} - {None}
        return {"verdict": verdict,
                "states_compared": sum(int(v.get("states_compared") or 0)
                                       for v in per_instance),
                "states_identical": sum(int(v.get("states_identical") or 0)
                                        for v in per_instance),
                "instances_compared": len(decided),
                "compared_stage": stages.pop() if len(stages) == 1 else None,
                "instances": per_instance}

    def _lr_dependence_across(self, candidate_path: str, tag: str,
                              relax_keys: list[str],
                              train_instances: list[dict],
                              outputs: list[Optional[dict]]) -> dict:
        per: list[dict] = []
        for j, (inst, output) in enumerate(zip(train_instances, outputs)):
            verdict = self._lr_dependence_check(
                candidate_path, tag if j == 0 else f"{tag}_t{j}", relax_keys,
                inst["states_path"], reference_output=output,
                extra_cfg=(None if inst.get("primary")
                           else {"instance_path": inst["instance_path"]}))
            per.append({"instance": inst["label"],
                        **(verdict or {"verdict": "undetermined",
                                       "states_compared": 0,
                                       "states_identical": 0})})
            if (verdict or {}).get("verdict") == "dependent":
                break
        combined = self._combine_lr_verdicts(per)
        self._event("lr_dependence_instances", tag=tag, **{
            k: combined.get(k) for k in ("verdict", "instances_compared",
                                         "states_compared", "states_identical")})
        return combined

    def run(self) -> RunReport:
        try:
            report = self._run_inner()
        except FatalOrchestrationError as e:
            self.manifest["fatal_reason"] = str(e)
            report = RunReport(status="fatal_failure", fatal_reason=str(e),
                               work_dir=self.workdir.path)
        except (LLMAPIError, LLMFormatError) as e:
            msg = self.llm.scrub(str(e))
            self.manifest["fatal_reason"] = msg
            report = RunReport(status="fatal_failure", fatal_reason=msg,
                               work_dir=self.workdir.path)
        except Exception as e:  # noqa: BLE001
            msg = self.llm.scrub(f"{type(e).__name__}: {e}")
            self.manifest["fatal_reason"] = msg
            report = RunReport(status="fatal_failure", fatal_reason=msg,
                               work_dir=self.workdir.path)
        finally:
            self.manifest["finished_at"] = _now_iso()
            self._save_llm_usage()
            self._save_manifest()

        if "llm_usage" in self.manifest:
            report.details["llm_usage"] = self.manifest["llm_usage"]
        self.manifest["final_status"] = report.status
        self._save_manifest()
        self._print_attempt_summary()
        return report

    def _print_attempt_summary(self) -> None:
        attempts = self.manifest.get("attempts", [])
        if not attempts:
            return
        print(f"[primal-heuristic] attempt summary (work_dir: {self.workdir.path})")
        for a in attempts:
            tag = a.get("tag") or f"{a['attempt']:02d}"
            print(f"[primal-heuristic]   candidate_{tag}.jl → {a['result']}"
                  f"  (details: smoke_{tag}.json)")

    def _run_inner(self) -> RunReport:
        s = self.s

        summary = summarize_npz(s.instance_path)
        self.workdir.save_json("instance_summary.json", summary)
        with open(s.model_jl_path, "r", encoding="utf-8") as f:
            model_source = f.read()
        self._input_hashes = {
            "instance_sha256": summary["sha256"],
            "model_jl_sha256": sha256_file(s.model_jl_path),
        }
        self._event("inputs_loaded", instance=os.path.basename(s.instance_path),
                    model_jl=os.path.basename(s.model_jl_path),
                    paper_id=s.paper_id)

        probe = self._run_probe()
        self._event("probe_ok", groups=probe.get("groups"),
                    n_variables=probe.get("n_variables"))

        available = set(probe.get("group_keys", []))
        relax_keys = list(s.relax_group_keys)
        invalid = [k for k in relax_keys if k not in available]
        if invalid or not relax_keys:
            raise FatalOrchestrationError(
                f"expert-label relaxation groups do not exist in the model "
                f"builder or none were given: {invalid or relax_keys} "
                f"(available: {sorted(available)}, "
                f"paper_json: {s.paper_json_path or 'n/a'})")
        self.manifest["relaxation_group_keys"] = relax_keys
        self._event("relax_groups_ok", relax_keys=relax_keys)

        lr_evidence = self._run_lr_evidence(relax_keys)

        from .history_loop import HistoryLoop
        report = HistoryLoop(self, model_source, summary, probe,
                             relax_keys, lr_evidence).run()
        if report is not None:
            self.manifest["quality"] = report.details.get("quality")
            return report
        failure = self.manifest.get("initial_failure", {})
        reason = failure.get("reason") or "no initial program passed"
        fatal_reason = f"all candidates failed smoke ({reason})"
        self.manifest["fatal_reason"] = fatal_reason
        return RunReport(status="fatal_failure", work_dir=self.workdir.path,
                         n_repairs_used=int(failure.get("n_repairs", 0)),
                         fatal_reason=fatal_reason)

    def _run_branch(self, initial_code: str, relax_keys: list[str],
                    branch: str, *, replay_states_path: str,
                    corrector: Callable[..., Optional[str]],
                    train_instances: list[dict[str, Any]],
                    ) -> dict[str, Any]:
        s = self.s
        prefix = f"b{branch}_"
        attempt = 0
        forbidden_streak = 0
        current_code = initial_code
        fail_reason = ""
        last_failure: Optional[dict[str, Any]] = None

        while True:
            tag = f"{prefix}{attempt:02d}"
            packet = self._evaluate_candidate(
                current_code, attempt, tag, relax_keys,
                replay_states_path=replay_states_path)
            instance_outputs: Optional[list[Optional[dict]]] = None
            if packet is None:
                passed_quality = self._last_quality
                passed_output = self._last_smoke_output
                instance_outputs = [passed_output]
                for j, inst in enumerate(train_instances[1:], start=1):
                    packet, out = self._replay_train_instance(
                        self.workdir.file(f"candidate_{tag}.jl"), f"{tag}_t{j}",
                        relax_keys, inst, attempt)
                    if packet is not None:
                        instance_outputs = None
                        self._last_quality = None
                        self._last_smoke_output = None
                        break
                    instance_outputs.append(out)
                else:
                    self._last_quality = passed_quality
                    self._last_smoke_output = passed_output
            lr_dependence = None
            if packet is None and s.lr_dependence_gate and not s.lr_blind:
                lr_dependence = self._lr_dependence_across(
                    self.workdir.file(f"candidate_{tag}.jl"), tag,
                    relax_keys, train_instances, instance_outputs)
                if lr_dependence.get("verdict") == "independent":
                    packet = self._lr_independent_packet(attempt, lr_dependence)
            self.manifest["attempts"].append({
                "attempt": attempt,
                "tag": tag,
                "branch": branch,
                "candidate_sha256": sha256_text(current_code),
                "result": "passed" if packet is None else packet.failure_kind,
                "failure_fingerprint": None if packet is None else
                    sha256_text(f"{packet.failure_kind}|{packet.phase}|"
                                f"{packet.message[:200]}")[:16],
                "quality": self._last_quality if packet is None else None,
                "lr_dependence": lr_dependence,
            })
            self._save_manifest()

            if packet is None:
                return {"passed": True, "code": current_code,
                        "n_repairs": attempt,
                        "quality": self._last_quality,
                        "smoke_output": self._last_smoke_output,
                        "tag": tag, "fail_reason": "",
                        "last_failure": None,
                        "lr_dependence": lr_dependence,
                        "instance_outputs": instance_outputs}

            last_failure = packet.model_dump()

            if packet.failure_kind == "forbidden_operation":
                forbidden_streak += 1
            else:
                forbidden_streak = 0
            if forbidden_streak >= s.max_forbidden_streak:
                fail_reason = (
                    f"security: {forbidden_streak} consecutive "
                    f"forbidden_operation failures")
                break

            if attempt >= s.max_repairs:
                fail_reason = (f"exhausted max_repairs={s.max_repairs} "
                               f"without passing smoke")
                break

            attempt += 1
            corrected = corrector(current_code, packet, attempt,
                                  self._last_attempt_output)
            if not corrected:
                fail_reason = (f"correction returned no code at "
                               f"attempt {attempt}")
                break
            current_code = corrected
            self._event("repair_received", attempt=attempt, branch=branch,
                        n_changes=1)

        return {"passed": False, "code": None, "n_repairs": attempt,
                "quality": None, "smoke_output": None, "tag": None,
                "fail_reason": fail_reason, "last_failure": last_failure,
                "lr_dependence": lr_dependence}

    def _publish(self, code: str) -> str:
        base, ext = os.path.splitext(self.s.output_path)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = os.path.abspath(f"{base}_{stamp}{ext}")

        safe_code = code.replace(self.s.api_key, MASKED_KEY) if self.s.api_key \
            else code
        atomic_publish(safe_code, final_path)
        self.manifest["published_sha256"] = sha256_text(safe_code)
        self.manifest["published_path"] = final_path
        self._event("published", output=final_path)
        return final_path
