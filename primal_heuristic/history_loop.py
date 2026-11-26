from __future__ import annotations

import json
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from .llm_client import LLMAPIError, LLMFormatError
from .schemas import FailurePacket, ProgramResponse, strategy_plan_response
from .workflow import (BUDGET_OUTPUT_KEYS, Orchestrator, RunReport,
                       _numbered_code, _slim_summary, quality_from_smoke)


FAILURE_LINE_CHARS = 300


def _finite(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def lr_gap(objective: Any, dual_bound: Any) -> Optional[float]:
    if not (_finite(objective) and _finite(dual_bound)):
        return None
    return abs(objective - dual_bound) / max(abs(objective), 1e-9)


def states_dual_bound(states_path: Optional[str], sense: str) -> Optional[float]:
    if not states_path:
        return None
    try:
        with open(states_path, encoding="utf-8") as handle:
            states = json.load(handle).get("states") or []
    except (OSError, ValueError, AttributeError):
        return None
    last = states[-1] if states and isinstance(states[-1], dict) else {}
    values = [float(last[k]) for k in ("dual_bound_so_far", "objective_value")
              if _finite(last.get(k))]
    if not values:
        return None
    return max(values) if sense == "Min" else min(values)


def mean_gap_delta(best: dict[str, Any], candidate: dict[str, Any],
                   margin: float) -> dict[str, Any]:
    b, c = best.get("mean_lr_gap"), candidate.get("mean_lr_gap")
    if not (_finite(b) and _finite(c)):
        return {"criterion": "mean_lr_gap", "comparable": False,
                "accepted": False, "decided_by": "not_comparable"}
    accepted = c < b - margin
    return {"criterion": "mean_lr_gap", "comparable": True,
            "mean_lr_gap_best": b, "mean_lr_gap_candidate": c,
            "mean_lr_gap_delta_candidate_minus_best": c - b,
            "min_improvement": margin, "accepted": bool(accepted),
            "decided_by": ("mean_lr_gap" if accepted or c >= b
                           else "within_margin")}


def _failure_line(packet: Optional[dict], lr_dependence: Optional[dict]) -> Optional[str]:
    if not isinstance(packet, dict):
        return None
    kind = packet.get("failure_kind")
    where = (f" at state {packet['iteration']}"
             if packet.get("iteration") is not None else "")
    instance = re.match(r"On training instance (\S+?): ",
                        str(packet.get("message") or ""))
    if instance:
        where = f" on training instance {instance.group(1)}"
        packet = {**packet, "message": packet["message"][instance.end():]}
    if kind == "lr_independent":
        info = lr_dependence or {}
        n = info.get("states_compared")
        what = ("its recovery gave the identical solution"
                if info.get("compared_stage") == "repair"
                else "returned the identical solution")
        where = (f"on all {info['instances_compared']} training instances"
                 if info.get("instances_compared") else f"on all {n} states")
        line = (f"{what} with the LR inputs replaced by uninformative values "
                f"{where}")
    elif isinstance(packet.get("validation"), dict) and packet["validation"].get(
            "violated_constraints"):
        v = packet["validation"]
        rows = ", ".join(
            f"{c.get('name')} ({c.get('violation'):.3g})"
            if isinstance(c.get("violation"), (int, float)) else str(c.get("name"))
            for c in v["violated_constraints"][:3])
        total = v.get("n_violated_constraints") or v.get(
            "violated_constraints_total") or len(v["violated_constraints"])
        line = f"infeasible{where}: {total} violated constraints, e.g. {rows}"
    else:
        message = str(packet.get("message") or "").strip().splitlines()
        exc = packet.get("exception_type")
        line = (f"{kind}{where}" + (f": {exc}" if exc else "")
                + (f": {message[0]}" if message else ""))
    return line[:FAILURE_LINE_CHARS]


class HistoryLoop:
    def __init__(self, orch: Orchestrator, model_source: str, summary: dict,
                 probe: dict, relax_keys: list[str],
                 lr_evidence: Optional[dict]) -> None:
        self.o = orch
        self.s = orch.s
        self.model_source = model_source
        self.summary = summary
        self.probe = probe
        self.relax_keys = relax_keys
        self.lr_evidence = lr_evidence
        self.sense = str(probe.get("objective_sense", "Min"))
        self.states_path = self.s.external_states_path
        self.train_instances = orch._train_instances()
        for inst in self.train_instances:
            if not _finite(inst.get("dual_bound")):
                inst["dual_bound"] = states_dual_bound(inst["states_path"],
                                                       self.sense)
        orch.manifest["training_instances"] = [
            {k: inst.get(k) for k in ("label", "instance_path",
                                      "states_path", "dual_bound",
                                      "reference_incumbent")}
            for inst in self.train_instances]
        self.history: list[dict[str, Any]] = []
        self.best: Optional[dict[str, Any]] = None
        self.n_calls = 0
        self.n_corrections = 0
        self._fixed: Optional[dict[str, Any]] = None
        self._count_lock = threading.Lock()
        self.plan: Optional[list[dict[str, str]]] = None

    def _call(self, instructions: str, payload: dict, tag: str,
              response_model: Any = ProgramResponse,
              schema_name: str = "recovery_program") -> Any:
        with self._count_lock:
            self.n_calls += 1
        result = self.o.llm.call_structured(
            system_prompt=self.o.prompt_history_system,
            cached_payload=self._fixed_payload(),
            user_payload={"instructions": instructions, **payload},
            response_model=response_model, schema_name=schema_name,
            request_meta=self.o._request_meta(0, {"agent": "history_loop",
                                                  "call": tag}))
        self.o.workdir.save_json(f"history_{tag}_request.json", result.request_dump)
        self.o.workdir.save_json(f"history_{tag}_response.json",
                                 json.loads(result.raw_text))
        return result.parsed

    def _fixed_payload(self) -> dict[str, Any]:
        if self._fixed is None:
            fixed = {"model_source": self.model_source,
                     "model_probe": {k: self.probe.get(k) for k in (
                         "n_variables", "n_binary", "n_integer",
                         "n_continuous", "n_constraints", "objective_sense")},
                     "instance_summary": _summary_without_values(
                         _slim_summary(self.summary))}
            if not self.s.lr_blind:
                fixed["relax_group_keys"] = self.relax_keys
                fixed["lr_input_evidence"] = _single_state_evidence(self.lr_evidence)
            self._fixed = json.loads(json.dumps(fixed, default=str))
        return self._fixed

    def _plan(self, n: int) -> list[dict[str, str]]:
        response = self._call(self.o.prompt_plan, {"n_strategies": n}, "plan",
                              response_model=strategy_plan_response(n),
                              schema_name="strategy_plan")
        return [{"name": item.name, "summary": item.summary}
                for item in response.payload.strategies]

    def _propose_assigned(self, index: int,
                          strategies: list[dict[str, str]]) -> ProgramResponse:
        payload = {"assigned_strategy": strategies[index - 1],
                   "other_strategies": [st for k, st in enumerate(strategies, 1)
                                        if k != index]}
        return self._call(self.o.prompt_propose_assigned, payload,
                          f"propose_{index}")

    def _revise(self, round_index: int) -> ProgramResponse:
        payload: dict[str, Any] = {}
        payload["history"] = [self._history_view(h) for h in self.history]
        if self.best is not None:
            payload["current_best_id"] = self.best["id"]
            payload["current_best_code"] = self.best["code"]
        return self._call(self.o.prompt_revise, payload, f"revise_{round_index}")

    def _corrector(self, tag: str):
        def correct(code: str, packet: FailurePacket, attempt: int,
                    last_output: Any) -> Optional[str]:
            self.n_corrections += 1
            payload: dict[str, Any] = {}
            payload["current_code"] = _numbered_code(code)
            payload["failure"] = packet.model_dump()
            overview = self.o._failure_overview(last_output)
            if overview is not None:
                payload["failure_overview"] = overview
            response = self._call(self.o.prompt_correct, payload,
                                  f"correct_{tag}_{attempt:02d}")
            return response.payload.code or None
        return correct

    def _evaluate(self, entry_id: str, code: str) -> dict[str, Any]:
        branch = self.o._run_branch(
            code, self.relax_keys, entry_id,
            replay_states_path=self.states_path,
            corrector=self._corrector(entry_id),
            train_instances=self.train_instances)
        output = branch.get("smoke_output") if branch["passed"] else None
        record = {
            "id": entry_id,
            "passed": bool(branch["passed"]) and output is not None,
            "code": branch.get("code") if branch["passed"] else code,
            "n_corrections": branch.get("n_repairs", 0),
            "lr_dependence": branch.get("lr_dependence"),
            "failure_kind": ((branch.get("last_failure") or {})
                             .get("failure_kind")),
            "failure": _failure_line(branch.get("last_failure"),
                                     branch.get("lr_dependence")),
            "output": output,
        }
        record["evaluation"] = self._evaluation(record)
        outputs = (branch.get("instance_outputs") or []) if record["passed"] else []
        record["evaluation"].update(self._instance_scores(outputs)
                                    if outputs else
                                    {"instances": [], "mean_lr_gap": None})
        return record

    def _instance_scores(self, outputs: list[Optional[dict]]) -> dict[str, Any]:
        rows = []
        for inst, output in zip(self.train_instances, outputs):
            trace = self.o._objective_trace(
                self.o._compact_candidate_evidence(output), self.sense)
            states = trace.get("states", [])
            last = states[-1] if states else {}
            z = trace["states"][-1].get("best_so_far") if states else None
            if not _finite(z):
                z = (output or {}).get("best_incumbent_objective")
            z = float(z) if _finite(z) else None
            gap = lr_gap(z, inst.get("dual_bound"))
            ref = inst.get("reference_incumbent")
            ref_gap = None
            if z is not None and _finite(ref) and abs(ref) > 1e-12:
                signed = (z - ref) if self.sense == "Min" else (ref - z)
                ref_gap = 100.0 * signed / abs(ref)
            raw_rows = [r for r in (output or {}).get("iterations", [])
                        if isinstance(r, dict)]
            runtime = (output or {}).get("cumulative_recovery_sec")
            if not _finite(runtime) and raw_rows:
                runtime = raw_rows[-1].get("runtime_sec")
            rows.append({
                "instance": inst["label"],
                "objective_after_recovery": last.get("repair_objective"),
                "objective_after_improvement": z,
                "lr_gap": gap if gap is not None else 1.0,
                "found_solution": z is not None,
                "gap_to_reference_percent": ref_gap,
                "runtime_sec": runtime if _finite(runtime) else None,
                "over_cap": any(r.get("status") == "over_cap" for r in raw_rows),
            })
        mean = (sum(r["lr_gap"] for r in rows) / len(rows)) if rows else None
        return {"instances": rows, "mean_lr_gap": mean}

    def _evaluation(self, record: dict) -> dict[str, Any]:
        output = record["output"]
        quality = (quality_from_smoke(output, record["code"])
                   if record["passed"] else None)
        return {
            "feasible": record["passed"],
            "state_objectives": (self.o._state_objectives(output, self.sense)
                                 if quality is not None else []),
            "objective": (quality or {}).get("objective"),
            "runtime_sec": (quality or {}).get("runtime_sec"),
            "quality": quality,
            "n_iterations_requested": (output or {}).get("n_iterations_requested"),
            "n_iterations_completed": (output or {}).get("n_iterations_completed"),
            "budget": {k: (output or {}).get(k) for k in BUDGET_OUTPUT_KEYS
                       if (output or {}).get(k) is not None},
        }

    def _instances_view(self, evaluation: dict[str, Any]) -> dict[str, Any]:
        key = "gap_to_bound" if self.s.lr_blind else "lr_gap"
        rows = []
        for r in evaluation.get("instances") or []:
            item = {"instance": r["instance"],
                    "objective_after_recovery": r.get("objective_after_recovery"),
                    "objective_after_improvement": r.get("objective_after_improvement"),
                    key: r.get("lr_gap")}
            item["runtime_sec"] = r.get("runtime_sec")
            item["over_cap"] = r.get("over_cap")
            rows.append(item)
        return {"instances": rows, f"mean_{key}": evaluation.get("mean_lr_gap")}

    def _history_view(self, h: dict[str, Any]) -> dict[str, Any]:
        view: dict[str, Any] = {"id": h["id"], "stage": h["stage"],
                                "strategy_summary": h["strategy_summary"]}
        if not h["passed"]:
            view["outcome"] = h.get("failure_kind") or "failed"
            if h.get("failure"):
                view["failure"] = h["failure"]
            return view
        view["outcome"] = "passed"
        view.update(self._instances_view(h["evaluation"]))
        view["is_current_best"] = (self.best is not None
                                   and self.best["id"] == h["id"])
        return view

    def _step(self, stage: str, entry_id: str, make,
              extra: Optional[dict[str, Any]] = None) -> None:
        extra = extra or {}
        try:
            response = make()
            record = self._evaluate(entry_id, response.payload.code)
        except (LLMAPIError, LLMFormatError, ValueError) as e:
            message = self.o.llm.scrub(str(e))[:500]
            self.history.append({"id": entry_id, "stage": stage, "passed": False,
                                 "strategy_summary": "", "failure_kind": "llm_error",
                                 "error": message, "evaluation": {}, **extra})
            self.o._event("history_call_failed", id=entry_id, reason=message)
            self._save()
            return
        record.update(stage=stage, strategy_summary=response.payload.strategy_summary,
                      **extra)
        accepted = False
        if record["passed"]:
            if self.best is None:
                accepted, record["delta"] = True, None
            else:
                delta = mean_gap_delta(self.best["evaluation"],
                                       record["evaluation"],
                                       float(self.s.min_improvement))
                record["delta"], accepted = delta, bool(delta["accepted"])
        record["accepted"] = accepted
        self.history.append(record)
        if accepted:
            self.best = record
        self.o.workdir.save_text(f"program_{entry_id}.jl", record["code"])
        self.o._event("history_program_evaluated", id=entry_id, stage=stage,
                      passed=record["passed"], accepted=accepted,
                      objective_mean=((record["evaluation"].get("objective") or {})
                                      .get("mean")),
                      mean_lr_gap=record["evaluation"].get("mean_lr_gap"))
        self._save()

    def _save(self) -> None:
        self.o.manifest["history_loop"] = [
            {k: v for k, v in h.items() if k not in ("output", "code")}
            for h in self.history]
        self.o._save_manifest()

    def _initial_parallel(self, n: int) -> bool:
        self._fixed_payload()
        try:
            strategies = self._plan(n)
        except (LLMAPIError, LLMFormatError, ValueError) as e:
            message = self.o.llm.scrub(str(e))[:500]
            self.o.manifest["history_plan"] = {"passed": False, "error": message}
            self.o._event("history_plan_failed", reason=message)
            self._save()
            return False
        self.plan = strategies
        self.o.manifest["history_plan"] = {"passed": True, "stage": "plan",
                                           "strategies": strategies}
        self.o._event("history_plan_ok", names=[st["name"] for st in strategies])

        def implement(i: int) -> Any:
            try:
                return self._propose_assigned(i, strategies)
            except (LLMAPIError, LLMFormatError, ValueError) as e:
                return e

        with ThreadPoolExecutor(max_workers=n,
                                thread_name_prefix="history_propose") as pool:
            futures = [pool.submit(implement, i) for i in range(1, n + 1)]
            results = [f.result() for f in futures]

        for i, result in enumerate(results, 1):
            self._step("initial", f"c{i}", self._replay_result(result),
                       extra={"assigned_strategy": strategies[i - 1]["name"]})
        return True

    @staticmethod
    def _replay_result(result: Any) -> Callable[[], ProgramResponse]:
        def make() -> ProgramResponse:
            if isinstance(result, BaseException):
                raise result
            return result
        return make

    def run(self) -> Optional[RunReport]:
        s = self.s
        self.o.manifest["workflow"] = "history_loop"
        if not self._initial_parallel(s.history_initial_candidates):
            self.o.manifest["initial_failure"] = {
                "reason": "strategy plan call failed",
                "n_repairs": self.n_corrections}
            return None
        init_best = self.best
        if init_best is not None:
            self.o.workdir.save_text("best_initial.jl", init_best["code"])
        if self.best is None:
            self.o.manifest["initial_failure"] = {
                "reason": "no initial program passed",
                "n_repairs": self.n_corrections}
            return None
        for r in range(1, s.history_rounds + 1):
            self._step("revision", f"r{r}", lambda r=r: self._revise(r))

        published = self.o._publish(self.best["code"])
        comparison = {
            "workflow": "history_loop",
            "state_path": self.states_path,
            "objective_sense": self.sense,
            "selection": "mean_lr_gap",
            "training_instances": [i["label"] for i in self.train_instances],
            "selected_id": self.best["id"],
            "selected": self.best["evaluation"],
            "initial_best_id": init_best["id"],
            "initial_best": init_best["evaluation"],
            "initial_best_path": self.o.workdir.file("best_initial.jl"),
            "history": self.o.manifest["history_loop"],
            "n_llm_calls": self.n_calls,
            "n_corrections": self.n_corrections,
        }
        comparison["strategy_plan"] = self.plan
        self.o.manifest["comparison"] = comparison
        self.o._event("history_loop_done", selected=self.best["id"],
                      initial_best=init_best["id"], n_calls=self.n_calls)
        return RunReport(
            status=("generated_success" if self.n_corrections == 0
                    else "repaired_success"),
            output_path=published, work_dir=self.o.workdir.path,
            n_repairs_used=self.n_corrections,
            details={"quality": self.best["evaluation"].get("quality"),
                     "comparison": comparison})


def _summary_without_values(summary: Any) -> Any:
    if not isinstance(summary, dict) or not isinstance(summary.get("arrays"), dict):
        return summary
    arrays = {}
    for name, info in summary["arrays"].items():
        if not isinstance(info, dict):
            arrays[name] = info
            continue
        item = {k: info[k] for k in ("name", "kind", "dtype", "shape", "size", "value")
                if k in info}
        stats = info.get("stats")
        if isinstance(stats, dict):
            item["range"] = [stats.get("min"), stats.get("max")]
        arrays[name] = item
    return {"n_arrays": summary.get("n_arrays", len(arrays)), "arrays": arrays}


def _single_state_evidence(evidence: Any) -> Any:
    if not isinstance(evidence, dict) or len(evidence.get("state_iterations") or []) != 1:
        return evidence

    def last(block: Any) -> Any:
        return block.get("iter_K", block) if isinstance(block, dict) else block

    out: dict[str, Any] = {"state": "final state of the LR run"}
    ap = last(evidence.get("aggregate_primal_summary"))
    if isinstance(ap, dict):
        out["aggregate_primal"] = {k: ap[k] for k in
                                   ("n_discrete", "integral_share", "n_fractional")
                                   if k in ap}
    mult = evidence.get("multipliers")
    if isinstance(mult, dict):
        out["multipliers"] = {**(last(mult) or {}), "n_dual": mult.get("n_dual")}
    groups = evidence.get("violation_by_group")
    if isinstance(groups, dict):
        out["violation_by_group"] = {
            g: {k: v for k, v in (last(b) or {}).items() if k != "top_rows"}
            for g, b in groups.items()}
    return out
