from __future__ import annotations

from typing import Any

from ..config import stage_trial_budget
from ..core.candidates import Candidate, merge_candidates, proposer_collected

STAGE = "stage1"
STAGE_LABEL = "stage1_initial_exploration"


def _pool_payload(collected: list[Any]) -> list[dict[str, Any]]:
    return [
        {"indices": list(indices), "origin": origin, "source": source}
        for indices, origin, source in collected
    ]


def _pool_from_payload(payload: list[dict[str, Any]]) -> list[Any]:
    return [
        (
            tuple(sorted({int(v) for v in entry.get("indices") or []})),
            dict(entry.get("origin") or {}),
            str(entry.get("source") or "llm"),
        )
        for entry in payload
        if entry.get("indices")
    ]


def _initial_pool(pipe: Any, instance: dict[str, Any]) -> list[Any]:
    cfg = pipe.cfg
    share = bool((cfg.get(STAGE) or {}).get("shared_init_pool", False))
    label = str((cfg.get(STAGE) or {}).get("shared_init_pool_label", ""))
    cache = getattr(pipe.evaluator, "cache", None)
    if not (share and cache is not None):
        return _llm_pool(pipe, instance)

    with cache.init_pool_lock(instance, label):
        stored = cache.get_init_pool(instance, label)
        if stored:
            return _pool_from_payload(stored)
        collected = _llm_pool(pipe, instance)
        if collected:
            cache.put_init_pool(instance, _pool_payload(collected), label)
        return collected


def _llm_pool(pipe: Any, instance: dict[str, Any]) -> list[Any]:
    cfg = pipe.cfg
    llm_cfg = (cfg.get("candidates") or {}).get("llm") or {}
    if not llm_cfg.get("enabled", True):
        return []
    n = int((cfg.get("stage1") or {}).get("llm_pool_size", 3))
    if n <= 0:
        return []

    from . import s1_llm

    paper_id = instance["paper_id"]
    derived: dict[str, Any] = {}
    try:
        proposals = s1_llm.initial_pool(cfg, instance, n, derived_out=derived)
    except Exception as exc:  # noqa: BLE001
        pipe.state.add_error(
            f"instance:{paper_id}/stage1",
            "unknown_failure",
            f"LLM initial pool failed: {type(exc).__name__}: {exc}",
            paper_id=paper_id,
        )
        return []
    if derived:
        defects = derived.pop("pool_defects", [])
        retried = derived.pop("pool_retried", False)
        calls = derived.pop("llm_calls", [])
        usage = derived.pop("llm_usage", None)
        record = pipe.state.instance(paper_id)
        if usage is not None:
            record["stage1_llm_usage"] = {**usage, "calls": calls}
        if derived:
            record["llm_formulation"] = derived
        if defects or retried:
            record["llm_pool"] = {"defects": defects, "retried": retried}
        if defects:
            pipe.state.add_error(
                f"instance:{paper_id}/stage1",
                "unknown_failure",
                "LLM initial pool is smaller or less varied than asked for, "
                f"seeding every Stage 2 arm from it anyway: {'; '.join(defects)}",
                paper_id=paper_id,
            )
    return proposer_collected(proposals)


def run(pipe: Any, instance: dict[str, Any], evidence: Any) -> list[Candidate]:
    cfg = pipe.cfg
    paper_id = instance["paper_id"]
    state = pipe.state
    inst = state.instance(paper_id)

    state.set_stage(STAGE_LABEL, paper_id=paper_id)
    state.set_instance_stage(paper_id, STAGE_LABEL)

    collected = _initial_pool(pipe, instance)
    candidates = merge_candidates(collected)
    for cand in candidates:
        cand.discovered_in = STAGE
    if not candidates:
        state.add_error(
            f"instance:{paper_id}", "unknown_failure", "Stage 1 produced no candidates", paper_id=paper_id
        )
        inst["status"] = "failed"
        state.save()
        return []

    for cand in candidates:
        state.update_candidate(paper_id, cand.candidate_id, cand.as_state_dict())
    inst["n_candidates"] = len(candidates)
    inst[STAGE] = {
        "n_candidates": len(candidates),
        "trial_budget_sec": stage_trial_budget(cfg, STAGE),
        "sources": sorted({s for cand in candidates for s in cand.sources}),
    }
    state.save()

    if cfg.get("structure_only"):
        for cand in candidates:
            pipe.evaluator.ensure_structure(instance, cand)
            pipe.evaluator.make_plot(instance, cand)
        inst["status"] = "structure_only_complete"
        state.save()
        return candidates

    stage_cfg = cfg.get(STAGE) or {}
    for cand in candidates:
        pipe.evaluator.evaluate(
            instance,
            cand,
            stage=STAGE,
            configs=stage_cfg.get("configs") or [],
        )
        evidence.add(cand, state.candidate(paper_id, cand.candidate_id), stage=STAGE)

    inst["evidence"] = evidence.as_state_dict()
    state.save()
    return candidates
