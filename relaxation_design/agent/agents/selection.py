from __future__ import annotations

from pathlib import Path
from typing import Iterable

from pydantic import Field, model_validator

from ..client import ReasoningFailure, StructuredReasoningClient
from ..models import (
    CoreModel,
    NonEmptyText,
    RelaxationSelection,
    SafeId,
    ProposedRelaxation,
    RelaxationProposal,
    ShortlistedCandidate,
)
from ..ports import ReasoningClient
from ..validation import ValidationFailure, validate_selection


class ConstraintFamilyInput(CoreModel):
    feature_id: SafeId
    title: NonEmptyText | None = None
    constraint_expression: NonEmptyText
    index_sets: NonEmptyText | None = None
    constraint_count: int | None = Field(default=None, strict=True, ge=1)


class CompactFormulation(CoreModel):
    problem_summary: NonEmptyText
    objective_expression: NonEmptyText | None = None
    n_constraint_families: int = Field(strict=True, ge=1)
    families: tuple[ConstraintFamilyInput, ...]

    @model_validator(mode="after")
    def _matches_its_family_catalogue(self) -> CompactFormulation:
        if len(self.families) != self.n_constraint_families:
            raise ValueError("n_constraint_families does not match families")
        ids = tuple(item.feature_id for item in self.families)
        if len(ids) != len(set(ids)):
            raise ValueError("compact formulation repeats a family")
        return self

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return tuple(item.feature_id for item in self.families)


class ExperimentHistory(CoreModel):
    candidate_id: SafeId
    relaxed_features: tuple[SafeId, ...]
    n_blocks: int = Field(strict=True, ge=0)
    relaxed_row_share: float = Field(strict=True, ge=0.0, le=1.0)
    dual_auc_score: int | float | None
    status: NonEmptyText
    failure: NonEmptyText | None = None

    @model_validator(mode="after")
    def _names_a_distinct_non_empty_relaxation(self) -> ExperimentHistory:
        if not self.relaxed_features:
            raise ValueError("history requires at least one relaxed feature")
        if len(self.relaxed_features) != len(set(self.relaxed_features)):
            raise ValueError("history repeats a relaxed feature")
        return self


class SelectionCandidate(CoreModel):
    candidate_id: SafeId
    relaxed_features: tuple[SafeId, ...]
    n_blocks: int = Field(strict=True, ge=0)
    relaxed_row_share: float = Field(strict=True, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _names_a_distinct_non_empty_relaxation(self) -> SelectionCandidate:
        if not self.relaxed_features:
            raise ValueError("selection candidate requires relaxed features")
        if len(self.relaxed_features) != len(set(self.relaxed_features)):
            raise ValueError("selection candidate repeats a relaxed feature")
        return self


class SelectionInput(CoreModel):
    selection_id: SafeId
    goal: NonEmptyText
    family_relations: tuple[ConstraintFamilyInput, ...]
    candidates: tuple[SelectionCandidate, ...]
    history: tuple[ExperimentHistory, ...] = ()
    best_candidate_id: SafeId | None = None
    budget_remaining: int = Field(strict=True, ge=0)
    shortlist_record: tuple[ShortlistedCandidate, ...] = Field(
        default=(), exclude=True
    )

    @model_validator(mode="after")
    def _offers_a_distinct_non_empty_choice(self) -> SelectionInput:
        if not self.candidates:
            raise ValueError("selection input requires at least one candidate")
        candidate_ids = tuple(item.candidate_id for item in self.candidates)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("selection input repeats a candidate ID")
        observed_ids = tuple(item.candidate_id for item in self.history)
        if len(observed_ids) != len(set(observed_ids)):
            raise ValueError("selection input repeats a history candidate")
        if set(candidate_ids) & set(observed_ids):
            raise ValueError("a selection candidate is already in history")
        relation_ids = {item.feature_id for item in self.family_relations}
        used_ids = {
            feature
            for item in (*self.candidates, *self.history)
            for feature in item.relaxed_features
        }
        if not used_ids <= relation_ids:
            raise ValueError("family_relations omits a used family")
        if self.best_candidate_id is not None and self.best_candidate_id not in observed_ids:
            raise ValueError("best_candidate_id is not in history")
        return self

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(item.candidate_id for item in self.candidates)


class ProposalInput(CoreModel):
    proposal_id: SafeId
    goal: NonEmptyText
    formulation: CompactFormulation
    history: tuple[ExperimentHistory, ...] = ()
    budget_remaining: int = Field(strict=True, ge=0)
    proposal_size: int = 6

    @model_validator(mode="after")
    def _asks_for_a_real_choice(self) -> ProposalInput:
        if self.proposal_size < 2:
            raise ValueError("a proposal must name at least two relaxations")
        ids = tuple(item.candidate_id for item in self.history)
        if len(ids) != len(set(ids)):
            raise ValueError("proposal history repeats a candidate")
        return self

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return self.formulation.feature_ids

    @property
    def measured_keys(self) -> frozenset[frozenset[str]]:
        return frozenset(
            frozenset(entry.relaxed_features) for entry in self.history
        )


class ProposalChoice(CoreModel):
    candidates: tuple[ProposedRelaxation, ...]


class ProposalValidationError(ValueError):
    def __init__(self, failure: ValidationFailure) -> None:
        self.failure = failure
        self.codes = failure.codes
        super().__init__("proposal semantic failure: " + ", ".join(self.codes))


def validate_proposal(
    choice: ProposalChoice, input_: ProposalInput
) -> ValidationFailure | None:
    if not isinstance(choice, ProposalChoice):
        raise TypeError("choice must be a ProposalChoice")
    if not isinstance(input_, ProposalInput):
        raise TypeError("input_ must be a ProposalInput")
    known = set(input_.feature_ids)
    keys = [item.feature_key for item in choice.candidates]
    codes: list[str] = []
    if any(
        feature not in known
        for item in choice.candidates
        for feature in item.relaxed_features
    ):
        codes.append("proposed_feature_unknown")
    if any(key == frozenset(known) for key in keys):
        codes.append("proposed_relaxation_complete")
    if len(keys) != len(set(keys)):
        codes.append("proposal_repeats_a_relaxation")
    measured = input_.measured_keys
    if any(key in measured for key in keys):
        codes.append("proposed_relaxation_already_measured")
    if not 2 <= len(keys) <= input_.proposal_size:
        codes.append("proposal_wrong_size")
    return _ordered_failure(codes)


def materialize_proposal(
    choice: ProposalChoice, input_: ProposalInput
) -> RelaxationProposal:
    failure = validate_proposal(choice, input_)
    if failure is not None:
        raise ProposalValidationError(failure)
    return RelaxationProposal(
        proposal_id=input_.proposal_id,
        candidates=choice.candidates,
    )


class ProposalAgent:
    def __init__(
        self,
        client: ReasoningClient | StructuredReasoningClient | None = None,
        *,
        prompt_file: str | Path | None = None,
    ) -> None:
        if client is None:
            raise TypeError("ProposalAgent requires a reasoning client")
        self._client = client
        self._prompt_file = (
            Path(prompt_file)
            if prompt_file is not None
            else Path(__file__).resolve().parents[1] / "prompts" / "proposal.txt"
        )

    def propose(
        self, input: ProposalInput, artifact_dir: Path
    ) -> RelaxationProposal:
        if not isinstance(input, ProposalInput):
            raise TypeError("input must be a ProposalInput")
        request_options: dict[str, object] = {}
        if isinstance(self._client, StructuredReasoningClient):
            request_options["post_parse_validator"] = lambda response: (
                failure.codes
                if (failure := validate_proposal(response, input)) is not None
                else ()
            )
        response = self._client.request(
            phase="proposal",
            prompt_name="proposal",
            payload=input,
            response_model=ProposalChoice,
            artifact_dir=artifact_dir,
            **request_options,
        )
        return materialize_proposal(response, input)


class SelectionChoice(CoreModel):
    candidate_id: SafeId
    reason: NonEmptyText


class SelectionValidationError(ValueError):
    def __init__(self, failure: ValidationFailure) -> None:
        self.failure = failure
        self.codes = failure.codes
        super().__init__("selection semantic failure: " + ", ".join(self.codes))


def _ordered_failure(codes: Iterable[str]) -> ValidationFailure | None:
    ordered: list[str] = []
    for code in codes:
        if code not in ordered:
            ordered.append(code)
    return ValidationFailure(tuple(ordered)) if ordered else None


def validate_selection_response(
    response: RelaxationSelection,
    input_: SelectionInput,
) -> ValidationFailure | None:
    if not isinstance(response, RelaxationSelection):
        raise TypeError("response must be a RelaxationSelection")
    if not isinstance(input_, SelectionInput):
        raise TypeError("input_ must be a SelectionInput")
    failure = validate_selection(
        response,
        unseen_candidate_ids=input_.candidate_ids,
        shortlisted_candidate_ids=input_.candidate_ids,
    )
    return _ordered_failure(failure.codes) if failure is not None else None


def materialize_selection(
    choice: SelectionChoice,
    input_: SelectionInput,
) -> RelaxationSelection:
    if not isinstance(choice, SelectionChoice):
        raise TypeError("choice must be a SelectionChoice")
    if not isinstance(input_, SelectionInput):
        raise TypeError("input_ must be a SelectionInput")
    try:
        selection = RelaxationSelection(
            selection_id=input_.selection_id,
            candidate_id=choice.candidate_id,
            shortlist=input_.shortlist_record,
            reason=choice.reason,
        )
    except ValueError as error:
        del error
        raise SelectionValidationError(
            ValidationFailure(("invalid_selection",))
        ) from None
    failure = validate_selection_response(selection, input_)
    if failure is not None:
        raise SelectionValidationError(failure)
    return selection


def validate_selection_choice(
    choice: SelectionChoice,
    input_: SelectionInput,
) -> ValidationFailure | None:
    try:
        materialize_selection(choice, input_)
    except SelectionValidationError as error:
        return error.failure
    return None


class SelectionAgent:
    def __init__(
        self,
        client: ReasoningClient | StructuredReasoningClient | None = None,
        *,
        reasoning_client: ReasoningClient | StructuredReasoningClient | None = None,
        prompt_file: str | Path | None = None,
    ) -> None:
        if client is None:
            client = reasoning_client
        if client is None:
            raise TypeError("SelectionAgent requires a reasoning client")
        self._client = client
        self._prompt_file = (
            Path(prompt_file)
            if prompt_file is not None
            else Path(__file__).resolve().parents[1] / "prompts" / "selection.txt"
        )

    def select(self, input: SelectionInput, artifact_dir: Path) -> RelaxationSelection:
        if not isinstance(input, SelectionInput):
            raise TypeError("input must be a SelectionInput")
        request_options: dict[str, object] = {}
        if isinstance(self._client, StructuredReasoningClient):
            request_options["post_parse_validator"] = lambda response: (
                failure.codes
                if (failure := validate_selection_choice(response, input)) is not None
                else ()
            )
        try:
            response = self._client.request(
                phase="selection",
                prompt_name="selection",
                payload=input,
                response_model=SelectionChoice,
                artifact_dir=artifact_dir,
                **request_options,
            )
        except ReasoningFailure:
            raise
        return materialize_selection(response, input)


__all__ = [
    "CompactFormulation",
    "ConstraintFamilyInput",
    "ExperimentHistory",
    "SelectionAgent",
    "SelectionCandidate",
    "ProposalAgent",
    "ProposalChoice",
    "ProposalInput",
    "ProposalValidationError",
    "materialize_proposal",
    "validate_proposal",
    "SelectionChoice",
    "SelectionInput",
    "SelectionValidationError",
    "materialize_selection",
    "validate_selection_choice",
    "validate_selection_response",
]
