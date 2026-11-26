from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.subproblem_analysis import closed_subproblem_summary


def _objective_sense(summary: dict[str, Any], runs: list[dict[str, Any]]) -> str | None:
    best_label = summary.get("best_run_label")
    selected = next(
        (run for run in runs if run.get("label") == best_label), None
    )
    candidates = ([selected] if selected is not None else []) + runs
    for run in candidates:
        value = run.get("objective_sense")
        if value in {"Min", "Max"}:
            return value
    return None


@dataclass
class EvidenceEntry:
    candidate_id: str
    stage: str
    round: int | None
    families: list[str]
    indices: tuple[int, ...]
    n_relaxed_constraints: int
    structure: dict[str, Any]
    dual_auc_score: float | None
    final_dual_bound: float | None
    status: str
    failure: str | None
    reasoning: str | None = None
    objective_sense: str | None = None
    best_run_params: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "stage": self.stage,
            "round": self.round,
            "families": self.families,
            "indices": list(self.indices),
            "n_relaxed_constraints": self.n_relaxed_constraints,
            "structure": self.structure,
            "dual_auc_score": self.dual_auc_score,
            "final_dual_bound": self.final_dual_bound,
            "status": self.status,
            "failure": self.failure,
            "reasoning": self.reasoning,
            "objective_sense": self.objective_sense,
            "best_run_params": self.best_run_params,
        }


@dataclass
class Evidence:
    paper_id: str
    entries: list[EvidenceEntry] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    _seen: set[frozenset[int]] = field(default_factory=set)

    def add(
        self,
        candidate: Any,
        record: dict[str, Any],
        *,
        stage: str,
        round_index: int | None = None,
    ) -> EvidenceEntry:
        structure = record.get("structure") or {}
        summary = (record.get("evaluation") or {}).get("summary") or {}
        runs = (record.get("evaluation") or {}).get("runs") or []
        families = sorted(
            {f for names in (record.get("selected_families") or {}).values() for f in names}
        )
        reasoning = next(
            (o.get("reasoning") for o in (record.get("origins") or []) if o.get("reasoning")), None
        )
        subproblem_analysis = closed_subproblem_summary(
            summary.get("subproblem_analysis")
        )
        structure_facts = {
            "n_blocks": structure.get("n_blocks"),
            "n_linking_constraints": structure.get("n_linking_constraints"),
            "n_linking_variables": structure.get("n_linking_variables"),
            "status": structure.get("status"),
        }
        if subproblem_analysis is not None:
            structure_facts.update(subproblem_analysis)
        entry = EvidenceEntry(
            candidate_id=candidate.candidate_id,
            stage=stage,
            round=round_index,
            families=families,
            indices=tuple(candidate.indices),
            n_relaxed_constraints=len(candidate.indices),
            structure=structure_facts,
            dual_auc_score=summary.get("score"),
            final_dual_bound=summary.get("best_final_dual_bound"),
            status=str(summary.get("status") or structure.get("status") or "failed"),
            failure=(summary.get("failures") or [None])[0] if summary.get("failures") else None,
            reasoning=reasoning,
            objective_sense=_objective_sense(summary, runs),
            best_run_params=(
                dict(summary["best_run_params"])
                if isinstance(summary.get("best_run_params"), dict)
                else None
            ),
        )
        self.entries.append(entry)
        self._seen.add(candidate.index_key)
        return entry

    def add_note(self, round_index: int, text: str | None, *, source: str) -> None:
        if text and text.strip():
            self.notes.append({"round": round_index, "source": source, "text": text.strip()})

    def is_duplicate(self, indices: tuple[int, ...]) -> bool:
        return frozenset(indices) in self._seen

    @property
    def n_evaluated(self) -> int:
        return len(self.entries)

    def best(self) -> EvidenceEntry | None:
        scored = [e for e in self.entries if e.dual_auc_score is not None]
        return max(scored, key=lambda e: float(e.dual_auc_score)) if scored else None

    def as_state_dict(self) -> dict[str, Any]:
        best = self.best()
        return {
            "n_evaluated": self.n_evaluated,
            "best_candidate_id": best.candidate_id if best else None,
            "best_dual_auc_score": best.dual_auc_score if best else None,
            "entries": [e.as_dict() for e in self.entries],
            "notes": list(self.notes),
        }
