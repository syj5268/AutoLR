from __future__ import annotations

import math
from typing import Any

from ..config import search_budget, stage_trial_budget
from ..core.candidates import candidate_from_collected, proposer_collected

STAGE = "stage2"
STAGE_LABEL = "stage2_adaptive_exploration"
_SAFE_EXCEPTION_CATEGORIES = frozenset(
    {
        "ConnectionError",
        "KeyError",
        "LLMError",
        "NotImplementedError",
        "OSError",
        "RuntimeError",
        "TimeoutError",
        "TypeError",
        "ValueError",
    }
)
_SAFE_FAILURE_OPERATIONS = frozenset({"strategy initialization", "proposer"})
_SAFE_PROPOSER_FAILURE_CODES = frozenset(
    {
        "agent_transport_failure",
        "agent_schema_failure",
        "agent_semantic_failure",
        "agent_blocked_context",
        "agent_artifact_failure",
    }
)


def _round_record(index: int, outcome: str, **fields: Any) -> dict[str, Any]:
    return {"round": index, "outcome": outcome, **fields}


def _safe_failure(operation: str, error: BaseException) -> str:
    class_name = type(error).__name__
    if class_name in _SAFE_EXCEPTION_CATEGORIES:
        safe_class = class_name
    elif isinstance(error, ValueError):
        safe_class = "ValueError"
    elif isinstance(error, RuntimeError):
        safe_class = "RuntimeError"
    else:
        safe_class = "UnexpectedError"
    safe_operation = operation if operation in _SAFE_FAILURE_OPERATIONS else "operation"
    return f"{safe_operation} failed ({safe_class})"


def _safe_failure_code(error: BaseException) -> str | None:
    code = getattr(error, "failure_code", None)
    return code if code in _SAFE_PROPOSER_FAILURE_CODES else None


def _score_fact(entry: Any | None) -> dict[str, object] | None:
    score = _finite_score(entry)
    if entry is None or score is None:
        return None
    return {
        "candidate_id": entry.candidate_id,
        "dual_auc_score": score,
    }


def _finite_score(entry: Any | None) -> float | None:
    if entry is None:
        return None
    raw_score = entry.dual_auc_score
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        return None
    score = float(raw_score)
    return score if math.isfinite(score) else None


def _best_measured(entries: list[Any], *, stage: str | None = None) -> Any | None:
    return max(
        (
            entry
            for entry in entries
            if (stage is None or entry.stage == stage) and _finite_score(entry) is not None
        ),
        key=lambda entry: (_finite_score(entry), entry.candidate_id),
        default=None,
    )


def _update_contribution_facts(
    loop_state: dict[str, Any], evidence: Any, pre_search: Any | None
) -> None:
    added = _best_measured(evidence.entries, stage=STAGE)
    loop_state["best_added_candidate"] = _score_fact(added)
    added_score = _finite_score(added)
    pre_search_score = _finite_score(pre_search)
    improvement = (
        added_score - pre_search_score
        if added_score is not None and pre_search_score is not None
        else None
    )
    loop_state["added_improvement"] = (
        improvement if improvement is not None and math.isfinite(improvement) else None
    )


def run(pipe: Any, instance: dict[str, Any], evidence: Any) -> list[Any]:
    cfg = pipe.cfg
    paper_id = instance["paper_id"]
    state = pipe.state
    inst = state.instance(paper_id)
    stage_cfg = cfg.get(STAGE) or {}

    state.set_stage(STAGE_LABEL, paper_id=paper_id)
    state.set_instance_stage(paper_id, STAGE_LABEL)

    budget = search_budget(cfg)
    max_unproductive = int(stage_cfg.get("max_consecutive_unproductive_rounds", 3))
    stall_patience = int(stage_cfg.get("stall_patience", 0))
    stall_min_rel = float(stage_cfg.get("stall_min_rel_improvement", 0.01))
    strategy = str(stage_cfg.get("strategy", "random"))
    pre_search = _best_measured(evidence.entries)

    loop_state: dict[str, Any] = {
        "strategy": strategy,
        "search_budget": budget,
        "trial_budget_sec": stage_trial_budget(cfg, STAGE),
        "max_consecutive_unproductive_rounds": max_unproductive,
        "stall_patience": stall_patience,
        "stall_min_rel_improvement": stall_min_rel,
        "n_evaluated": 0,
        "n_rounds": 0,
        "stop_reason": None,
        "rounds": [],
        "pre_search_best": _score_fact(pre_search),
        "best_added_candidate": None,
        "added_improvement": None,
    }
    inst[STAGE] = loop_state
    state.save()

    from ..search.base import EvaluationObserver, ProposerRuntime, make_proposer

    try:
        proposer = make_proposer(
            cfg, runtime=ProposerRuntime(state=state, run_dir=pipe.run_dir)
        )
    except (NotImplementedError, ValueError) as exc:
        loop_state["stop_reason"] = _safe_failure("strategy initialization", exc)
        state.add_error(
            f"instance:{paper_id}/stage2",
            "unknown_failure",
            loop_state["stop_reason"],
            paper_id=paper_id,
        )
        state.save()
        return []

    added: list[Any] = []
    evaluated = 0
    unproductive = 0
    stalled = 0
    best_so_far = _finite_score(pre_search)
    round_index = 0

    while (
        evaluated < budget
        and unproductive < max_unproductive
        and not (stall_patience > 0 and stalled >= stall_patience)
    ):
        round_index += 1
        loop_state["n_rounds"] = round_index
        remaining = budget - evaluated

        try:
            proposal = proposer.propose(instance, evidence, remaining=remaining)
        except Exception as exc:  # noqa: BLE001
            unproductive += 1
            failure_code = _safe_failure_code(exc)
            loop_state["rounds"].append(
                _round_record(
                    round_index,
                    "proposer_error",
                    message=_safe_failure("proposer", exc),
                    failure_code=failure_code,
                )
            )
            state.add_error(
                f"instance:{paper_id}/stage2/round:{round_index}",
                failure_code or "unknown_failure",
                _safe_failure("proposer", exc),
                paper_id=paper_id,
            )
            state.save()
            continue

        if proposal is None or not proposal.indices:
            unproductive += 1
            loop_state["rounds"].append(_round_record(round_index, "no_proposal"))
            state.save()
            continue

        evidence.add_note(round_index, proposal.analysis, source=strategy)

        if evidence.is_duplicate(proposal.indices):
            unproductive += 1
            loop_state["rounds"].append(
                _round_record(
                    round_index,
                    "duplicate",
                    families=proposal.families,
                    n_relaxed_constraints=len(proposal.indices),
                )
            )
            state.save()
            continue

        collected = proposer_collected(
            [proposal.as_raw_candidate(f"s2r{round_index:02d}")]
        )
        if not collected:
            unproductive += 1
            loop_state["rounds"].append(
                _round_record(round_index, "empty_proposal")
            )
            state.save()
            continue

        cand = candidate_from_collected(
            collected[0],
            candidate_id=f"s2r{round_index:02d}_{proposal.source}",
            discovered_in=STAGE,
            round_index=round_index,
        )
        state.update_candidate(paper_id, cand.candidate_id, cand.as_state_dict())
        added.append(cand)

        pipe.evaluator.evaluate(
            instance,
            cand,
            stage=STAGE,
            configs=stage_cfg.get("configs") or [],
        )
        entry = evidence.add(
            cand,
            state.candidate(paper_id, cand.candidate_id),
            stage=STAGE,
            round_index=round_index,
        )
        _update_contribution_facts(loop_state, evidence, pre_search)

        evaluated += 1
        unproductive = 0
        loop_state["n_evaluated"] = evaluated
        score = _finite_score(entry)
        if score is not None and (
            best_so_far is None
            or (score > best_so_far and score - best_so_far >= stall_min_rel * abs(best_so_far))
        ):
            stalled = 0
        else:
            stalled += 1
        if score is not None and (best_so_far is None or score > best_so_far):
            best_so_far = score
        loop_state["n_stalled"] = stalled
        selection_fields: dict[str, Any] = {}
        if proposal.source == "llm":
            selection_fields["reason"] = proposal.reasoning
        loop_state["rounds"].append(
            _round_record(
                round_index,
                "evaluated",
                candidate_id=cand.candidate_id,
                families=proposal.families,
                n_relaxed_constraints=len(cand.indices),
                dual_auc_score=entry.dual_auc_score,
                status=entry.status,
                failure=entry.failure,
                reasoning=proposal.reasoning,
                analysis=proposal.analysis,
                **selection_fields,
            )
        )
        inst["evidence"] = evidence.as_state_dict()
        state.save()
        if isinstance(proposer, EvaluationObserver):
            proposer.observe(instance, evidence, entry, proposal, round_index)

    if evaluated >= budget:
        completion_reason = "budget_exhausted"
    elif stall_patience > 0 and stalled >= stall_patience:
        completion_reason = "stall_limit"
    else:
        completion_reason = "unproductive_limit"
    if loop_state["stop_reason"] is None:
        loop_state["stop_reason"] = {
            "budget_exhausted": "search budget exhausted",
            "stall_limit": (
                f"{stalled} consecutive evaluations without a "
                f"{stall_min_rel:.0%} relative gain in best-so-far Dual AUC"
            ),
            "unproductive_limit": f"{unproductive} consecutive unproductive rounds",
        }[completion_reason]
    inst["n_candidates"] = len(inst.get("candidates") or {})
    inst["evidence"] = evidence.as_state_dict()
    _update_contribution_facts(loop_state, evidence, pre_search)
    state.save()
    return added
