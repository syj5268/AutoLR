from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from .agents.selection import (
    CompactFormulation,
    ConstraintFamilyInput,
    ExperimentHistory,
    SelectionCandidate,
    SelectionInput,
    SelectionValidationError,
    ProposalInput,
    ProposalValidationError,
)
from .client import ReasoningFailure
from .ledger import RoundLedger, RoundRecord
from .models import (
    FormulationMap,
    Observation,
    PastExperiment,
    PreparedSelection,
    ProposedRelaxation,
    RelaxationProposal,
    RelaxationSelection,
    ResearchContext,
    SearchProgress,
    Shortlist,
    ShortlistedCandidate,
    UnseenCandidate,
)
from .ports import DomainAdapter


class ProposalRole(Protocol):
    def propose(
        self, input: ProposalInput, artifact_dir: Path
    ) -> RelaxationProposal: ...


class SelectionRole(Protocol):
    def select(
        self, input: SelectionInput, artifact_dir: Path
    ) -> RelaxationSelection: ...


class RoundPhase(StrEnum):
    READY = "READY"
    PROPOSAL_MADE = "PROPOSAL_MADE"
    SHORTLIST_MADE = "SHORTLIST_MADE"
    SELECTION_MADE = "SELECTION_MADE"
    ROUND_COMPLETE = "ROUND_COMPLETE"


_ROUND_NAME = re.compile(r"^round_(?P<index>[0-9]+)$")


class SelectionLoop:
    def __init__(
        self,
        adapter: DomainAdapter,
        selection_agent: SelectionRole,
        ledger: RoundLedger,
        *,
        formulation: FormulationMap,
        shortlist_agent: ProposalRole,
        proposal_size: int = 6,
    ) -> None:
        if not isinstance(formulation, FormulationMap):
            raise TypeError("formulation must be a FormulationMap")
        if proposal_size < 2:
            raise ValueError("proposal_size must name at least two relaxations")
        self.adapter = adapter
        self.selection_agent = selection_agent
        self.proposal_agent = shortlist_agent
        self.proposal_size = proposal_size
        self.ledger = ledger
        self.formulation = formulation

    def _round_indices(self) -> tuple[int, ...]:
        root = self.ledger.rounds_root
        if not root.is_dir():
            return ()
        indices: list[int] = []
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            match = _ROUND_NAME.fullmatch(entry.name)
            if match is None:
                raise ValueError(f"unexpected entry in ledger rounds root: {entry.name}")
            indices.append(int(match.group("index")))
        return tuple(sorted(indices))

    def _latest_record(self) -> RoundRecord | None:
        indices = self._round_indices()
        if not indices:
            return None
        index = indices[-1]
        return RoundRecord(index, self.ledger.round_path(index))

    @staticmethod
    def _failure_category(error: BaseException, default: str) -> str:
        category = getattr(error, "category", None)
        if category in {"schema", "transport", "execution", "unknown"}:
            return str(category)
        if category in {"prompt", "payload"}:
            return "schema"
        if category == "reasoning":
            return "unknown"
        return default

    @staticmethod
    def _failure_codes(error: BaseException, fallback: str) -> tuple[str, ...]:
        codes = getattr(error, "codes", None)
        if isinstance(codes, str):
            codes = (codes,)
        try:
            safe_codes = tuple(code for code in codes if isinstance(code, str))
        except TypeError:
            safe_codes = ()
        return safe_codes or (fallback,)

    def _write_failure(
        self,
        record: RoundRecord,
        *,
        phase: str,
        error: BaseException,
        category: str = "unknown",
        codes: tuple[str, ...] | None = None,
        block_context: bool = True,
    ) -> None:
        resolved = self._failure_category(error, category)
        origin = getattr(error, "category", None)
        try:
            self.ledger.write_failure(
                record,
                phase=phase,
                category=resolved,
                codes=codes or self._failure_codes(error, "unknown_failure"),
                raw_response="unavailable",
                context_sha256=self.ledger.context_sha256(
                    self.ledger.read(record, "context")
                ),
                block_context=block_context and origin in {"prompt", "payload"},
            )
        except FileExistsError:
            return

    def _context(self, record: RoundRecord | None) -> ResearchContext:
        if record is not None and record.context_path.exists():
            context = self.ledger.read(record, "context")
            if not isinstance(context, ResearchContext):
                raise TypeError("ledger context artifact is not a ResearchContext")
            return context
        context = self.adapter.get_context()
        if not isinstance(context, ResearchContext):
            raise TypeError("domain adapter did not return ResearchContext")
        return context

    def _open_new_round(
        self, index: int, context: ResearchContext
    ) -> RoundRecord | None:
        if self.ledger.context_is_blocked(self.ledger.context_sha256(context)):
            return None
        return self.ledger.open_round(index, context)

    def _unseen(self) -> tuple[UnseenCandidate, ...]:
        values = self.adapter.get_unseen_candidates()
        if not isinstance(values, tuple) or not all(
            isinstance(value, UnseenCandidate) for value in values
        ):
            raise TypeError(
                "adapter get_unseen_candidates() must return tuple[UnseenCandidate, ...]"
            )
        return values

    def _memory(self) -> tuple[PastExperiment, ...]:
        values = self.adapter.get_memory()
        if not isinstance(values, tuple) or not all(
            isinstance(value, PastExperiment) for value in values
        ):
            raise TypeError(
                "adapter get_memory() must return tuple[PastExperiment, ...]"
            )
        return values

    def _progress(self) -> SearchProgress | None:
        getter = getattr(self.adapter, "get_search_progress", None)
        if getter is None:
            return None
        progress = getter()
        if progress is not None and not isinstance(progress, SearchProgress):
            raise TypeError(
                "adapter get_search_progress() must return SearchProgress or None"
            )
        return progress

    @staticmethod
    def _goal(context: ResearchContext) -> str:
        primary = next(
            metric
            for metric in context.metric_definitions
            if metric.metric_id == context.primary_metric_id
        )
        verb = (
            "maximize"
            if primary.direction == "higher_is_better"
            else "minimize"
        )
        return f"{verb} {context.primary_metric_id}"

    def _compact_formulation(self) -> CompactFormulation:
        families = tuple(
            ConstraintFamilyInput(
                feature_id=feature_id,
                title=feature.title,
                constraint_expression=feature.constraint_expression,
                index_sets=feature.index_sets,
                constraint_count=feature.constraint_count,
            )
            for feature_id, feature in self.formulation.features.items()
        )
        return CompactFormulation(
            problem_summary=self.formulation.objective_summary,
            objective_expression=self.formulation.objective_expression,
            n_constraint_families=len(families),
            families=families,
        )

    @staticmethod
    def _graph_values(lookahead: dict[str, object]) -> tuple[int, float]:
        n_blocks = lookahead.get("n_blocks")
        relaxed_row_share = lookahead.get("relaxed_row_share")
        if isinstance(n_blocks, bool) or not isinstance(n_blocks, int):
            raise TypeError("lookahead n_blocks must be an integer")
        if isinstance(relaxed_row_share, bool) or not isinstance(
            relaxed_row_share, (int, float)
        ):
            raise TypeError("lookahead relaxed_row_share must be numeric")
        return n_blocks, float(relaxed_row_share)

    def _history(self, context: ResearchContext) -> tuple[ExperimentHistory, ...]:
        history: list[ExperimentHistory] = []
        for entry in self._memory():
            n_blocks, relaxed_row_share = self._graph_values(entry.lookahead)
            dual_auc_score = entry.observation.measured_value(
                context.primary_metric_id
            )
            if isinstance(dual_auc_score, bool) or not isinstance(
                dual_auc_score, (int, float)
            ):
                dual_auc_score = None
            history.append(
                ExperimentHistory(
                    candidate_id=entry.candidate_id,
                    relaxed_features=entry.relaxed_features,
                    n_blocks=n_blocks,
                    relaxed_row_share=relaxed_row_share,
                    dual_auc_score=dual_auc_score,
                    status=entry.observation.status,
                    failure=entry.observation.failure,
                )
            )
        return tuple(history)

    @classmethod
    def _selection_candidates(
        cls, unseen: tuple[UnseenCandidate, ...]
    ) -> tuple[SelectionCandidate, ...]:
        candidates: list[SelectionCandidate] = []
        for item in unseen:
            n_blocks, relaxed_row_share = cls._graph_values(item.lookahead)
            candidates.append(
                SelectionCandidate(
                    candidate_id=item.candidate_id,
                    relaxed_features=item.relaxed_features,
                    n_blocks=n_blocks,
                    relaxed_row_share=relaxed_row_share,
                )
            )
        return tuple(candidates)

    def _proposal_input(
        self, record: RoundRecord, context: ResearchContext
    ) -> ProposalInput:
        progress = self._progress()
        return ProposalInput(
            proposal_id=f"prop-{record.round_index:03d}",
            goal=self._goal(context),
            formulation=self._compact_formulation(),
            history=self._history(context),
            budget_remaining=(
                progress.budget_remaining
                if progress is not None
                else context.budget_remaining
            ),
            proposal_size=self.proposal_size,
        )

    def _selection_input(
        self,
        record: RoundRecord,
        context: ResearchContext,
        shortlist: Shortlist,
        unseen: tuple[UnseenCandidate, ...],
    ) -> SelectionInput:
        history = self._history(context)
        candidates = self._selection_candidates(unseen)
        used_features = {
            feature
            for item in (*candidates, *history)
            for feature in item.relaxed_features
        }
        family_relations = tuple(
            ConstraintFamilyInput(
                feature_id=feature_id,
                title=feature.title,
                constraint_expression=feature.constraint_expression,
                index_sets=feature.index_sets,
                constraint_count=feature.constraint_count,
            )
            for feature_id, feature in self.formulation.features.items()
            if feature_id in used_features
        )
        progress = self._progress()
        history_ids = {item.candidate_id for item in history}
        best_candidate_id = (
            progress.best_candidate_id
            if progress is not None
            and progress.best_candidate_id in history_ids
            else None
        )
        return SelectionInput(
            selection_id=f"sel-{record.round_index:03d}",
            goal=self._goal(context),
            family_relations=family_relations,
            candidates=candidates,
            history=history,
            best_candidate_id=best_candidate_id,
            budget_remaining=(
                progress.budget_remaining
                if progress is not None
                else context.budget_remaining
            ),
            shortlist_record=shortlist.candidates,
        )

    def _prepared(self, selection: RelaxationSelection) -> PreparedSelection:
        prepared = self.adapter.prepare_selection(selection)
        if not isinstance(prepared, PreparedSelection):
            raise TypeError("adapter prepare_selection() must return PreparedSelection")
        if prepared.candidate_id != selection.candidate_id:
            raise ValueError("prepared selection names another candidate")
        return prepared

    def _previews(self, proposal: RelaxationProposal) -> tuple[UnseenCandidate, ...]:
        previews: list[UnseenCandidate] = []
        for item in proposal.candidates:
            candidate = self.adapter.preview(item.relaxed_features)
            if isinstance(candidate, UnseenCandidate):
                previews.append(candidate)
        return tuple(previews)

    def _advance_to_proposal(
        self, record: RoundRecord, context: ResearchContext
    ) -> tuple[Shortlist, tuple[UnseenCandidate, ...]] | None:
        try:
            available = self._unseen()
            if len(available) == 1:
                only = RelaxationProposal(
                    proposal_id=f"prop-{record.round_index:03d}",
                    candidates=(
                        ProposedRelaxation(
                            relaxed_features=available[0].relaxed_features,
                            reason="the only relaxation still available",
                        ),
                    ),
                )
                try:
                    self.ledger.write(record, "proposal", only)
                except FileExistsError:
                    stored = self.ledger.read(record, "proposal")
                    if isinstance(stored, RelaxationProposal):
                        only = stored
                return self._shortlist_from(record, only)
            input_ = self._proposal_input(record, context)
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="proposal", error=error, category="schema"
            )
            return None
        try:
            proposal = self.proposal_agent.propose(input_, record.round_dir)
        except (ReasoningFailure, ProposalValidationError) as error:
            self._write_failure(
                record, phase="proposal", error=error, category="schema"
            )
            return None
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="proposal", error=error, category="unknown"
            )
            return None
        if not isinstance(proposal, RelaxationProposal):
            self._write_failure(
                record,
                phase="proposal",
                error=TypeError("proposal role returned a non-proposal"),
                category="schema",
            )
            return None
        try:
            self.ledger.write(record, "proposal", proposal)
        except FileExistsError:
            stored = self.ledger.read(record, "proposal")
            if not isinstance(stored, RelaxationProposal):
                return None
            proposal = stored
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="proposal", error=error, category="execution"
            )
            return None
        return self._shortlist_from(record, proposal)

    def _shortlist_from(
        self, record: RoundRecord, proposal: RelaxationProposal
    ) -> tuple[Shortlist, tuple[UnseenCandidate, ...]] | None:
        try:
            previews = self._previews(proposal)
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="shortlist", error=error, category="execution"
            )
            return None
        reasons = {
            frozenset(item.relaxed_features): item.reason
            for item in proposal.candidates
        }
        candidates = tuple(
            ShortlistedCandidate(
                candidate_id=preview.candidate_id,
                reason=reasons.get(
                    frozenset(preview.relaxed_features),
                    "named by this round",
                ),
            )
            for preview in previews
        )
        if not candidates:
            self._write_failure(
                record,
                phase="shortlist",
                error=ValueError("no proposed relaxation could be previewed"),
                category="schema",
                codes=("no_unseen_candidate",),
            )
            return None
        shortlist = Shortlist(
            shortlist_id=f"short-{record.round_index:03d}", candidates=candidates
        )
        try:
            self.ledger.write(record, "shortlist", shortlist)
        except FileExistsError:
            stored = self.ledger.read(record, "shortlist")
            return stored if isinstance(stored, Shortlist) else None
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="shortlist", error=error, category="execution"
            )
            return None
        return shortlist, previews

    def _advance_to_prepared(
        self,
        record: RoundRecord,
        context: ResearchContext,
        shortlist: Shortlist,
        unseen: tuple[UnseenCandidate, ...],
    ) -> PreparedSelection | None:
        try:
            input_ = self._selection_input(record, context, shortlist, unseen)
        except Exception as error:  # noqa: BLE001
            self._write_failure(record, phase="selection", error=error, category="schema")
            return None
        try:
            selection = self.selection_agent.select(input_, record.round_dir)
        except (ReasoningFailure, SelectionValidationError) as error:
            self._write_failure(
                record, phase="selection", error=error, category="schema"
            )
            return None
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="selection", error=error, category="unknown"
            )
            return None
        if not isinstance(selection, RelaxationSelection):
            self._write_failure(
                record,
                phase="selection",
                error=TypeError("selection role returned a non-selection"),
                category="schema",
            )
            return None
        try:
            self.ledger.write(record, "selection", selection)
        except FileExistsError:
            stored = self.ledger.read(record, "selection")
            if not isinstance(stored, RelaxationSelection):
                return None
            selection = stored
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="selection", error=error, category="execution"
            )
            return None
        try:
            return self._prepared(selection)
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="selection", error=error, category="execution"
            )
            return None

    def _resume_shortlist(self, record: RoundRecord) -> Shortlist | None:
        try:
            shortlist = self.ledger.read(record, "shortlist")
        except (TypeError, ValueError) as error:
            self._write_failure(
                record, phase="shortlist", error=error, category="schema"
            )
            return None
        return shortlist if isinstance(shortlist, Shortlist) else None

    def _resume_proposal(self, record: RoundRecord) -> RelaxationProposal | None:
        try:
            proposal = self.ledger.read(record, "proposal")
        except (TypeError, ValueError) as error:
            self._write_failure(
                record, phase="proposal", error=error, category="schema"
            )
            return None
        return proposal if isinstance(proposal, RelaxationProposal) else None

    def _resume_prepared(self, record: RoundRecord) -> PreparedSelection | None:
        try:
            selection = self.ledger.read(record, "selection")
        except (TypeError, ValueError) as error:
            self._write_failure(
                record, phase="selection", error=error, category="schema"
            )
            return None
        if not isinstance(selection, RelaxationSelection):
            return None
        try:
            return self._prepared(selection)
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                record, phase="selection", error=error, category="execution"
            )
            return None

    def propose(self) -> PreparedSelection | None:
        try:
            latest = self._latest_record()
        except ValueError:
            return None

        if latest is not None and not latest.failure_path.exists():
            phase = RoundPhase(self.ledger.resume_phase(latest.round_index))
            if phase is RoundPhase.READY:
                context = self._context(latest)
                made = self._advance_to_proposal(latest, context)
                if made is None:
                    return None
                return self._advance_to_prepared(latest, context, *made)
            if phase is RoundPhase.PROPOSAL_MADE:
                proposal = self._resume_proposal(latest)
                if proposal is None:
                    return None
                made = self._shortlist_from(latest, proposal)
                if made is None:
                    return None
                return self._advance_to_prepared(
                    latest, self._context(latest), *made
                )
            if phase is RoundPhase.SHORTLIST_MADE:
                shortlist = self._resume_shortlist(latest)
                proposal = self._resume_proposal(latest)
                if shortlist is None or proposal is None:
                    return None
                kept = set(shortlist.candidate_ids)
                unseen = tuple(
                    preview
                    for preview in self._previews(proposal)
                    if preview.candidate_id in kept
                )
                return self._advance_to_prepared(
                    latest, self._context(latest), shortlist, unseen
                )
            if phase is RoundPhase.SELECTION_MADE:
                return self._resume_prepared(latest)

        try:
            exhausted = not self._unseen()
        except Exception:  # noqa: BLE001
            exhausted = False
        if exhausted:
            return None
        context = self._context(None)
        next_index = (latest.round_index + 1) if latest is not None else 1
        record = self._open_new_round(next_index, context)
        if record is None:
            return None
        made = self._advance_to_proposal(record, context)
        if made is None:
            return None
        return self._advance_to_prepared(record, context, *made)

    def observe(self, observation: Observation) -> None:
        try:
            latest = self._latest_record()
        except ValueError:
            return
        if latest is None or latest.failure_path.exists():
            return
        phase = RoundPhase(self.ledger.resume_phase(latest.round_index))
        if phase is not RoundPhase.SELECTION_MADE:
            return
        if not isinstance(observation, Observation):
            self._write_failure(
                latest,
                phase="observation",
                error=TypeError("observe requires an Observation"),
                category="execution",
            )
            return
        try:
            self.ledger.write(latest, "observation", observation)
        except FileExistsError:
            return
        except Exception as error:  # noqa: BLE001
            self._write_failure(
                latest, phase="observation", error=error, category="execution"
            )


__all__ = ["ProposalRole", "RoundPhase", "SelectionLoop", "SelectionRole"]
