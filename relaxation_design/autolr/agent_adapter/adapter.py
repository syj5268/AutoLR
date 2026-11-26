from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import relaxation_design.agent as _agent
except ModuleNotFoundError as error:  # pragma: no cover
    if error.name != "relaxation_design":
        raise
    import agent as _agent

from ..family_space import FamilySpace
from ..search.evidence import Evidence, EvidenceEntry
from .blocks import ConstraintGraph
from .catalogue import (
    RelaxationCatalogue,
    build_catalogue,
    entry_lookahead,
    evaluated_family_view,
    is_family_composition,
    visible_entries,
)
from .diagnostics import project_observation
from .identifiers import FeatureCatalog
from .lookahead import relaxation_lookahead

MetricDefinition = _agent.MetricDefinition
Observation = _agent.Observation
PastExperiment = _agent.PastExperiment
PreparedSelection = _agent.PreparedSelection
RelaxationSelection = _agent.RelaxationSelection
ResearchContext = _agent.ResearchContext
SearchProgress = _agent.SearchProgress
UnseenCandidate = _agent.UnseenCandidate


_METRIC_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "dual_auc_score",
        "Measured dual-area-under-curve score for the LR candidate.",
        "higher_is_better",
    ),
    (
        "final_dual_bound",
        "Final dual bound from the selected LR parameter profile.",
        "higher_is_better",
    ),
    (
        "reference_bound",
        "Reference bound used to contextualize the selected LR profile.",
        "neutral",
    ),
    (
        "final_bound_gap",
        "Final gap between the selected bound and its reference.",
        "lower_is_better",
    ),
    (
        "first_bound_time_sec",
        "Elapsed time until the first certified dual bound.",
        "lower_is_better",
    ),
    (
        "bound_point_count",
        "Number of certified dual bound points retained in the summary.",
        "neutral",
    ),
    (
        "n_subproblems",
        "Number of measured LR subproblems.",
        "neutral",
    ),
    (
        "n_linking_constraints",
        "Number of measured linking constraints.",
        "neutral",
    ),
    (
        "n_linking_variables",
        "Number of measured linking variables.",
        "neutral",
    ),
    (
        "n_unique_subproblems",
        "Number of structurally unique measured subproblems.",
        "neutral",
    ),
    (
        "structural_reuse_ratio",
        "Measured structural reuse ratio.",
        "higher_is_better",
    ),
    (
        "mean_actual_solves_per_iteration",
        "Mean number of actual subproblem solves per LR iteration.",
        "lower_is_better",
    ),
    (
        "numerical_reuse_ratio",
        "Measured numerical reuse ratio.",
        "higher_is_better",
    ),
    (
        "median_subproblem_solve_sec",
        "Median measured subproblem solve time in seconds.",
        "lower_is_better",
    ),
    (
        "p90_subproblem_solve_sec",
        "90th percentile measured subproblem solve time in seconds.",
        "lower_is_better",
    ),
    (
        "max_subproblem_solve_sec",
        "Maximum measured subproblem solve time in seconds.",
        "lower_is_better",
    ),
    (
        "subproblem_timeout_count",
        "Number of measured subproblem timeouts.",
        "lower_is_better",
    ),
    (
        "subproblem_unbounded_count",
        "Number of observed unbounded subproblem outcomes.",
        "lower_is_better",
    ),
    (
        "subproblem_unbounded_rate",
        "Rate of observed unbounded subproblem outcomes.",
        "lower_is_better",
    ),
    (
        "multiplier_dimension",
        "Dimension of the selected LR multiplier vector.",
        "neutral",
    ),
    (
        "iteration_count",
        "Number of dual optimization iterations.",
        "neutral",
    ),
    (
        "serious_step_count",
        "Number of serious multiplier steps.",
        "neutral",
    ),
    (
        "null_step_count",
        "Number of null multiplier steps.",
        "neutral",
    ),
    (
        "first_violation",
        "Initial relaxed-constraint violation.",
        "lower_is_better",
    ),
    (
        "final_violation",
        "Final relaxed-constraint violation.",
        "lower_is_better",
    ),
    (
        "violation_change",
        "Signed change in relaxed-constraint violation.",
        "neutral",
    ),
    (
        "total_subproblem_time_sec",
        "Total selected-profile subproblem time.",
        "lower_is_better",
    ),
    (
        "non_subproblem_lr_time_sec",
        "Selected-profile LR-loop time outside subproblems.",
        "lower_is_better",
    ),
)

_PRIMARY_METRIC_ID = "dual_auc_score"

_UNSET: object = object()


def _finite_number(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _configured_domain(cfg: Mapping[str, object]) -> str:
    raw_stage2 = cfg.get("stage2")
    stage2 = raw_stage2 if isinstance(raw_stage2, Mapping) else {}
    raw_llm = stage2.get("llm")
    llm = raw_llm if isinstance(raw_llm, Mapping) else {}
    value = llm.get("domain_name", "autolr_lr")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "autolr_lr"


def _configured_run_id(
    cfg: Mapping[str, object], instance: Mapping[str, object] | None
) -> str:
    raw = cfg.get("run_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if instance is not None:
        paper_id = instance.get("paper_id")
        if isinstance(paper_id, str) and paper_id.strip():
            return paper_id.strip()
    return "autolr-run"


class AutoLRDomainAdapter:
    name = "autolr_lr"

    def __init__(
        self,
        space: FamilySpace,
        instance: Mapping[str, object],
        evidence: Evidence,
        cfg: Mapping[str, object],
        *,
        remaining_evaluations: int,
        catalog: FeatureCatalog | None = None,
        feature_catalog_path: str | Path | None = None,
        candidate_states: Mapping[str, Mapping[str, object]] | None = None,
        candidate_records: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        if not isinstance(space, FamilySpace):
            raise TypeError("space must be a FamilySpace")
        if not isinstance(evidence, Evidence):
            raise TypeError("evidence must be an Evidence value")
        if not isinstance(cfg, Mapping):
            raise TypeError("cfg must be a mapping")
        self._validate_remaining_evaluations(remaining_evaluations)
        self._constraint_graph_cache: object = _UNSET

        expected_catalog = FeatureCatalog.from_space(space)
        if catalog is not None and not isinstance(catalog, FeatureCatalog):
            raise TypeError("catalog must be a FeatureCatalog")
        if (
            catalog is not None
            and catalog._mapping_signature != expected_catalog._mapping_signature
        ):
            raise ValueError("catalog does not match supplied FamilySpace")
        self.catalog = catalog or expected_catalog
        self.space = space
        self.instance = dict(instance)
        self.evidence = evidence
        self.cfg = cfg
        if candidate_states is not None and candidate_records is not None:
            raise TypeError("provide only one of candidate_states or candidate_records")
        supplied_states = (
            candidate_states if candidate_states is not None else candidate_records
        )
        if supplied_states is not None and not isinstance(supplied_states, Mapping):
            raise TypeError("candidate_states must be a mapping")
        self._candidate_states = {
            candidate_id: dict(state)
            for candidate_id, state in (supplied_states or {}).items()
            if isinstance(candidate_id, str) and isinstance(state, Mapping)
        }
        self.domain_name = _configured_domain(cfg)
        self.run_id = _configured_run_id(cfg, instance)
        self._remaining_evaluations = remaining_evaluations
        if feature_catalog_path is not None:
            self.catalog.write(feature_catalog_path)

    @staticmethod
    def _validate_remaining_evaluations(value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("remaining_evaluations must be a positive integer")

    @property
    def remaining_evaluations(self) -> int:
        return self._remaining_evaluations

    @remaining_evaluations.setter
    def remaining_evaluations(self, value: int) -> None:
        self._validate_remaining_evaluations(value)
        self._remaining_evaluations = value

    def set_remaining_evaluations(self, value: int) -> None:
        self.remaining_evaluations = value

    def _objective_sense(self) -> str:
        configured = self.cfg.get("objective_sense")
        if isinstance(configured, str) and configured in {"Min", "Max"}:
            return configured
        senses = {
            entry.objective_sense
            for entry in self.evidence.entries
            if entry.objective_sense in {"Min", "Max"}
        }
        if len(senses) == 1:
            return next(iter(senses))
        raw_instance_sense = self.instance.get("objective_sense")
        if isinstance(raw_instance_sense, str):
            normalized = raw_instance_sense.strip().capitalize()
            if normalized in {"Min", "Max"}:
                return normalized
        return "Min"

    def required_objective_sense(self) -> str:
        sources: list[tuple[str, object]] = []
        if "objective_sense" in self.cfg:
            sources.append(("config", self.cfg.get("objective_sense")))
        if "objective_sense" in self.instance:
            sources.append(("instance", self.instance.get("objective_sense")))
        for position, entry in enumerate(self.evidence.entries):
            if entry.objective_sense is not None:
                sources.append((f"evidence[{position}]", entry.objective_sense))
        if not sources:
            raise ValueError("objective_sense must be explicit for formulation")
        normalized: list[tuple[str, str]] = []
        for source, value in sources:
            if not isinstance(value, str) or value not in {"Min", "Max"}:
                raise ValueError(
                    f"objective_sense from {source} must be exactly Min or Max"
                )
            normalized.append((source, value))
        senses = {value for _, value in normalized}
        if len(senses) != 1:
            detail = ", ".join(f"{source}={value}" for source, value in normalized)
            raise ValueError(f"objective_sense sources conflict: {detail}")
        return normalized[0][1]

    def get_context(self) -> ResearchContext:
        objective_sense = self._objective_sense()
        metric_definitions = tuple(
            MetricDefinition(
                metric_id=metric_id,
                description=description,
                direction=(
                    (
                        "higher_is_better"
                        if objective_sense == "Min"
                        else "lower_is_better"
                    )
                    if metric_id == "final_dual_bound"
                    else direction
                ),
                value_type="number",
            )
            for metric_id, description, direction in _METRIC_SPECS
        )
        return ResearchContext(
            run_id=self.run_id,
            domain_name=self.domain_name,
            metric_definitions=metric_definitions,
            primary_metric_id=_PRIMARY_METRIC_ID,
            budget_remaining=self.remaining_evaluations,
        )

    def _constraint_graph(self) -> ConstraintGraph | None:
        if self._constraint_graph_cache is _UNSET:
            directory = self.instance.get("structure_detection_dir")
            self._constraint_graph_cache = (
                ConstraintGraph.from_graphs_json(Path(str(directory)) / "graphs.json")
                if isinstance(directory, (str, Path))
                else None
            )
        return self._constraint_graph_cache

    def get_catalogue(self) -> RelaxationCatalogue:
        return build_catalogue(self.space, self.evidence, self.catalog, None)

    def get_unseen_candidates(self) -> tuple[UnseenCandidate, ...]:
        return self.get_catalogue().unseen_candidates()

    def _entries(self) -> tuple[EvidenceEntry, ...]:
        return visible_entries(self.evidence)

    def _projected_observations(self) -> tuple[tuple[EvidenceEntry, Observation], ...]:
        return tuple(
            (
                entry,
                project_observation(
                    entry,
                    self.catalog,
                    self._candidate_states.get(entry.candidate_id),
                    observation_id=f"obs-{position:03d}",
                ),
            )
            for position, entry in enumerate(self._entries(), start=1)
        )

    _MEMORY_METRICS = ("dual_auc_score", "final_dual_bound")

    @staticmethod
    def _prompt_observation(observation: Observation) -> Observation:
        metrics = {
            key: value
            for key, value in observation.metrics.items()
            if key in AutoLRDomainAdapter._MEMORY_METRICS
        }
        return observation.model_copy(
            update={
                "metrics": metrics,
                "unmeasured_metric_ids": tuple(
                    metric_id
                    for metric_id in observation.unmeasured_metric_ids
                    if metric_id in metrics
                ),
                "structure": {},
                "supporting_facts": {},
                "diagnostic_labels": (),
            }
        )

    def get_memory(self) -> tuple[PastExperiment, ...]:
        catalogue = self.get_catalogue()
        graph = self._constraint_graph()
        memory: list[PastExperiment] = []
        for entry, observation in self._projected_observations():
            if not is_family_composition(entry, self.space):
                continue
            candidate_id = (
                catalogue.candidate_id_for_indices(entry.indices) or entry.candidate_id
            )
            if observation.candidate_id != candidate_id:
                observation = observation.model_copy(
                    update={"candidate_id": candidate_id}
                )
            memory.append(
                PastExperiment(
                    candidate_id=candidate_id,
                    relaxed_features=evaluated_family_view(entry, self.space),
                    lookahead=entry_lookahead(entry, self.space, graph),
                    observation=self._prompt_observation(observation),
                    round_index=entry.round if entry.round and entry.round >= 1 else None,
                )
            )
        return tuple(memory)

    def get_search_progress(self) -> SearchProgress | None:
        catalogue = self.get_catalogue()
        measured = self._projected_observations()
        best_entry: EvidenceEntry | None = None
        best_value: float | None = None
        for entry, observation in measured:
            score = _finite_number(observation.measured_value(_PRIMARY_METRIC_ID))
            if score is None:
                continue
            if best_value is None or float(score) > best_value:
                best_value, best_entry = float(score), entry
        best_candidate_id: str | None = None
        if best_entry is not None:
            best_candidate_id = (
                catalogue.candidate_id_for_indices(best_entry.indices)
                or best_entry.candidate_id
            )
        return SearchProgress(
            budget_remaining=self.remaining_evaluations,
            best_candidate_id=best_candidate_id,
        )

    def preview(self, feature_ids: Sequence[str]) -> UnseenCandidate | None:
        names = tuple(str(name) for name in feature_ids)
        if not names or len(set(names)) != len(names):
            return None
        if len(names) == len(self.catalog.feature_ids):
            return None
        try:
            indices = tuple(self.catalog.indices_for(names))
        except (KeyError, ValueError, TypeError):
            return None
        if not indices:
            return None
        catalogue = self.get_catalogue()
        candidate_id = catalogue.candidate_id_for_indices(indices)
        if candidate_id is None:
            return None
        entry = catalogue.entry(candidate_id)
        if entry is None or entry.already_evaluated:
            return None
        graph = self._constraint_graph()
        lookahead: dict[str, Any] = {}
        if graph is not None:
            family_of_constraint = {
                int(index): definition.model_family_id
                for definition in self.space.definitions
                for index in definition.indices
            }
            lookahead = relaxation_lookahead(
                graph,
                indices,
                family_of_constraint,
                relaxed_families=entry.families,
            )
        return UnseenCandidate(
            candidate_id=candidate_id,
            relaxed_features=entry.families,
            lookahead=lookahead,
        )

    def prepare_selection(self, selection: RelaxationSelection) -> PreparedSelection:
        if not isinstance(selection, RelaxationSelection):
            raise TypeError("selection must be a RelaxationSelection")
        catalogue = self.get_catalogue()
        entry = catalogue.entry(selection.candidate_id)
        if entry is None:
            raise ValueError(f"unknown candidate: {selection.candidate_id}")
        if entry.already_evaluated:
            raise ValueError(f"candidate already evaluated: {selection.candidate_id}")
        if not entry.families:
            raise ValueError("candidate must relax at least one family")
        if len(entry.families) == len(self.catalog.feature_ids):
            raise ValueError("the all-family relaxation is not an intervention")
        indices = self.catalog.indices_for(entry.families)
        if tuple(indices) != tuple(entry.indices):
            raise ValueError("catalogue indices do not match the semantic families")
        return PreparedSelection(
            selection=selection,
            candidate_id=selection.candidate_id,
            semantic_feature_ids=entry.families,
            indices=tuple(indices),
            payload={"relaxed_features": list(entry.families)},
        )


__all__ = ["AutoLRDomainAdapter"]
