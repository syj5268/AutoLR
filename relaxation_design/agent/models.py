from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


NonEmptyText = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1),
]
SafeId = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$",
    ),
]

type ScalarValue = bool | int | float | str | None
type JsonValue = ScalarValue | list[JsonValue] | dict[str, JsonValue]
type ObjectiveSense = Literal["Min", "Max"]

SourceSha256 = Annotated[
    str,
    StringConstraints(
        strict=True,
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-fA-F]{64}$",
    ),
]
SourceExcerpt = Annotated[
    str,
    StringConstraints(strict=True, min_length=1),
]


class CoreModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
    )


class FormulationFeature(CoreModel):
    title: NonEmptyText
    constraint_expression: NonEmptyText
    index_sets: NonEmptyText | None = None
    constraint_count: Annotated[int, Field(strict=True, ge=1)] | None = None
    variables: tuple[NonEmptyText, ...]
    source_start_line: Annotated[int, Field(strict=True, ge=1)]
    source_end_line: Annotated[int, Field(strict=True, ge=1)]
    source_excerpt: SourceExcerpt

    @model_validator(mode="after")
    def _has_valid_source_span(self) -> FormulationFeature:
        if self.source_start_line > self.source_end_line:
            raise ValueError("formulation source_start_line exceeds source_end_line")
        if not self.source_excerpt.strip():
            raise ValueError(
                "formulation source_excerpt must contain non-whitespace text"
            )
        if not self.variables:
            raise ValueError("formulation feature requires variables")
        if len(self.variables) != len(set(self.variables)):
            raise ValueError("formulation feature contains duplicate variables")
        return self


class FormulationMap(CoreModel):
    source_id: SafeId
    source_sha256: SourceSha256
    source_language: NonEmptyText
    objective_sense: ObjectiveSense
    objective_summary: NonEmptyText
    objective_expression: NonEmptyText | None = None
    features: dict[SafeId, FormulationFeature]

    @model_validator(mode="after")
    def _has_features(self) -> FormulationMap:
        if not self.features:
            raise ValueError("formulation map requires at least one feature")
        return self


class MetricDefinition(CoreModel):
    metric_id: SafeId
    description: NonEmptyText
    direction: Literal["higher_is_better", "lower_is_better", "neutral"]
    value_type: Literal["number", "boolean", "category"]


class ResearchContext(CoreModel):
    run_id: SafeId
    domain_name: NonEmptyText
    metric_definitions: tuple[MetricDefinition, ...]
    primary_metric_id: SafeId
    budget_remaining: Annotated[int, Field(strict=True, ge=1)]

    @model_validator(mode="after")
    def _primary_metric_is_optimizable(self) -> ResearchContext:
        primary = next(
            (
                metric
                for metric in self.metric_definitions
                if metric.metric_id == self.primary_metric_id
            ),
            None,
        )
        if (
            primary is None
            or primary.value_type != "number"
            or primary.direction == "neutral"
        ):
            raise ValueError(
                "primary_metric_id must name a declared numeric primary metric"
            )
        return self


class Observation(CoreModel):
    observation_id: SafeId
    candidate_id: SafeId
    metrics: dict[SafeId, ScalarValue]
    structure: dict[SafeId, JsonValue]
    status: NonEmptyText
    failure: NonEmptyText | None = None
    diagnostic_labels: tuple[NonEmptyText, ...] = ()
    unmeasured_metric_ids: tuple[SafeId, ...] = ()
    supporting_facts: dict[SafeId, JsonValue] = Field(default_factory=dict)

    def measured_value(self, metric_id: str) -> ScalarValue:
        if metric_id in self.unmeasured_metric_ids:
            return None
        return self.metrics.get(metric_id)

    @model_validator(mode="after")
    def _unmeasured_metrics_are_declared(self) -> Observation:
        if len(self.unmeasured_metric_ids) != len(set(self.unmeasured_metric_ids)):
            raise ValueError("observation repeats an unmeasured metric ID")
        unknown = [
            metric_id
            for metric_id in self.unmeasured_metric_ids
            if metric_id not in self.metrics
        ]
        if unknown:
            raise ValueError(
                "unmeasured metric IDs must name metrics this observation "
                "carries: " + ", ".join(sorted(unknown))
            )
        return self

class SearchProgress(CoreModel):
    budget_remaining: Annotated[int, Field(strict=True, ge=0)]
    best_candidate_id: SafeId | None = None


class UnseenCandidate(CoreModel):
    candidate_id: SafeId
    relaxed_features: tuple[SafeId, ...]
    lookahead: dict[SafeId, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _relaxes_a_distinct_non_empty_set(self) -> UnseenCandidate:
        if not self.relaxed_features:
            raise ValueError("an unseen candidate must relax at least one feature")
        if len(self.relaxed_features) != len(set(self.relaxed_features)):
            raise ValueError("an unseen candidate repeats a relaxed feature")
        return self


class PastExperiment(CoreModel):
    candidate_id: SafeId
    relaxed_features: tuple[SafeId, ...]
    lookahead: dict[SafeId, JsonValue] = Field(default_factory=dict)
    observation: Observation
    round_index: Annotated[int, Field(strict=True, ge=1)] | None = None

    @model_validator(mode="after")
    def _observation_describes_this_candidate(self) -> PastExperiment:
        if self.observation.candidate_id != self.candidate_id:
            raise ValueError("past experiment observation names another candidate")
        if not self.relaxed_features:
            raise ValueError("a past experiment must relax at least one feature")
        if len(self.relaxed_features) != len(set(self.relaxed_features)):
            raise ValueError("a past experiment repeats a relaxed feature")
        return self


class ProposedRelaxation(CoreModel):
    relaxed_features: tuple[SafeId, ...]
    reason: NonEmptyText

    @model_validator(mode="after")
    def _names_a_distinct_non_empty_set(self) -> ProposedRelaxation:
        if not self.relaxed_features:
            raise ValueError("a proposal must relax at least one feature")
        if len(self.relaxed_features) != len(set(self.relaxed_features)):
            raise ValueError("a proposal repeats a relaxed feature")
        return self

    @property
    def feature_key(self) -> frozenset[str]:
        return frozenset(self.relaxed_features)


class RelaxationProposal(CoreModel):
    proposal_id: SafeId
    candidates: tuple[ProposedRelaxation, ...]

    @model_validator(mode="after")
    def _offers_a_real_choice(self) -> RelaxationProposal:
        if not self.candidates:
            raise ValueError("a proposal must name at least one relaxation")
        keys = [item.feature_key for item in self.candidates]
        if len(keys) != len(set(keys)):
            raise ValueError("a proposal repeats a relaxation")
        return self


class ShortlistedCandidate(CoreModel):
    candidate_id: SafeId
    reason: NonEmptyText


class Shortlist(CoreModel):
    shortlist_id: SafeId
    candidates: tuple[ShortlistedCandidate, ...]

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(item.candidate_id for item in self.candidates)

    @model_validator(mode="after")
    def _offers_a_real_choice(self) -> Shortlist:
        if not self.candidates:
            raise ValueError("a shortlist must name at least one candidate")
        ids = self.candidate_ids
        if len(ids) != len(set(ids)):
            raise ValueError("a shortlist repeats a candidate")
        return self


class RelaxationSelection(CoreModel):
    selection_id: SafeId
    candidate_id: SafeId
    shortlist: tuple[ShortlistedCandidate, ...] = ()
    reason: NonEmptyText


class PreparedSelection(CoreModel):
    selection: RelaxationSelection
    candidate_id: SafeId
    semantic_feature_ids: tuple[SafeId, ...] = ()
    indices: tuple[Annotated[int, Field(strict=True, ge=0)], ...] = ()
    payload: dict[SafeId, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _candidate_matches_selection(self) -> PreparedSelection:
        if self.candidate_id != self.selection.candidate_id:
            raise ValueError("prepared selection candidate_id does not match selection")
        return self


__all__ = [
    "CoreModel",
    "FormulationFeature",
    "FormulationMap",
    "JsonValue",
    "MetricDefinition",
    "NonEmptyText",
    "ObjectiveSense",
    "Observation",
    "PastExperiment",
    "PreparedSelection",
    "ProposedRelaxation",
    "RelaxationProposal",
    "RelaxationSelection",
    "ResearchContext",
    "SafeId",
    "ScalarValue",
    "Shortlist",
    "ShortlistedCandidate",
    "SearchProgress",
    "SourceExcerpt",
    "SourceSha256",
    "UnseenCandidate",
]
