from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from ..core.subproblem_analysis import (
    SCALAR_FIELDS,
    UNBOUNDED_SUMMARY_FIELDS,
    closed_subproblem_summary,
    selected_subproblem_summary,
)
from ..search.evidence import EvidenceEntry
from .identifiers import FeatureCatalog

try:
    from relaxation_design.agent import Observation
except ModuleNotFoundError as error:  # pragma: no cover
    if error.name != "relaxation_design":
        raise
    from agent import Observation  # type: ignore[no-redef]


_MISSING = object()
_RUNTIME_KEYS = (
    "lr_runtime_sec",
    "lr_wall_time_sec",
    "wall_time_sec",
    "runtime_sec",
)
_PRIMAL_RUNTIME_KEYS = (
    "primal_recovery_runtime_sec",
    "primal_recovery_wall_time_sec",
    "recovery_wall_sec",
    "wall_time_sec",
    "runtime_sec",
)
_STRUCTURE_FIELDS = (
    "n_subproblems",
    "n_linking_constraints",
    "n_linking_variables",
    "largest_block_size",
    "n_unique_subproblems",
    "structural_reuse_ratio",
    "mean_actual_solves_per_iteration",
    "numerical_reuse_ratio",
    "median_subproblem_solve_sec",
    "p90_subproblem_solve_sec",
    "max_subproblem_solve_sec",
    "subproblem_timeout_count",
)
_COMPACT_BASE_FIELD_ORDER = (*SCALAR_FIELDS, "top_bottleneck_groups")
_COMPACT_BASE_FIELDS = frozenset(_COMPACT_BASE_FIELD_ORDER)
_COMPACT_FULL_FIELD_ORDER = (*_COMPACT_BASE_FIELD_ORDER, *UNBOUNDED_SUMMARY_FIELDS)
_COMPACT_FULL_FIELDS = frozenset(_COMPACT_FULL_FIELD_ORDER)
_UNBOUNDED_FIELDS = frozenset(UNBOUNDED_SUMMARY_FIELDS)
_RAW_STRUCTURE_EXCLUDED_FIELDS = _UNBOUNDED_FIELDS | {"subproblem_analysis"}
_RAW_HISTORY_KEYS = frozenset(
    {
        "dual_history",
        "iter_time_history",
        "subproblem_time_history",
        "violation_history",
        "trajectory",
        "raw_history",
        "raw_trajectory",
        "trajectory_points",
        "raw_vectors",
    }
)
_PROFILE_RUNTIME_FIELDS = (
    "lr_runtime_sec",
    "lr_wall_time_sec",
    "wall_time_sec",
    "runtime_sec",
    "primal_recovery_runtime_sec",
    "primal_recovery_wall_time_sec",
    "recovery_wall_sec",
)
_TELEMETRY_LABELS = frozenset(
    {"telemetry_complete", "telemetry_partial", "telemetry_unavailable"}
)
_PARAMETER_LABELS = frozenset(
    {
        "parameter_insensitive",
        "parameter_sensitive",
        "insufficient_parameter_data",
    }
)
_PERFORMANCE_LABELS = frozenset(
    {"performance_improved", "performance_degraded", "mixed_metric_result"}
)
_OUTCOME_LABELS = frozenset({"bounded", "unbounded", "timeout", "other_failure"})
_UNBOUNDED_LABELS = frozenset(
    {
        "unbounded_telemetry_complete",
        "unbounded_telemetry_partial",
        "unbounded_telemetry_unavailable",
    }
)
_ALLOWED_LABELS = (
    _TELEMETRY_LABELS
    | _PARAMETER_LABELS
    | _PERFORMANCE_LABELS
    | _OUTCOME_LABELS
    | _UNBOUNDED_LABELS
)


def _finite(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _mapping(value: object) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return value
    return None


def _json_value(value: object, *, catalog: FeatureCatalog | None = None) -> Any:
    if isinstance(value, str) and catalog is not None:
        semantic = catalog._feature_id_for_source(value)
        if semantic is not None:
            return semantic
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        projected: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            if catalog is not None:
                semantic_key = catalog._feature_id_for_source(key)
                if semantic_key is not None:
                    key = semantic_key
            if key == "family_id" and catalog is not None and isinstance(item, str):
                semantic = catalog._feature_id_for_source(item)
                if semantic is None:
                    continue
                projected[key] = semantic
                continue
            projected[key] = _json_value(item, catalog=catalog)
        return projected
    if isinstance(value, (list, tuple)):
        return [_json_value(item, catalog=catalog) for item in value]
    return None


def _is_raw_structure_key(key: str) -> bool:
    normalized = key.casefold()
    return (
        normalized in _RAW_STRUCTURE_EXCLUDED_FIELDS
        or normalized in _RAW_HISTORY_KEYS
        or "history" in normalized
        or "trajectory" in normalized
        or "vector" in normalized
        or normalized.startswith("raw_")
        or normalized.endswith("_vector")
        or normalized.endswith("_vectors")
    )


def _safe_structure_value(
    value: object,
    *,
    catalog: FeatureCatalog | None = None,
) -> Any:
    if isinstance(value, Mapping):
        projected: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or _is_raw_structure_key(key):
                continue
            safe = _safe_structure_value(item, catalog=catalog)
            if safe is not _MISSING:
                projected[key] = safe
        return projected
    if isinstance(value, (list, tuple)):
        projected_items: list[Any] = []
        for item in value:
            safe = _safe_structure_value(item, catalog=catalog)
            if safe is not _MISSING:
                projected_items.append(safe)
        return projected_items
    safe = _json_value(value, catalog=catalog)
    return safe


def _safe_raw_structure(
    raw_structure: Mapping[str, Any],
    *,
    catalog: FeatureCatalog | None = None,
) -> dict[str, Any]:
    return {
        key: safe
        for key, value in raw_structure.items()
        if isinstance(key, str)
        and not _is_raw_structure_key(key)
        and (safe := _safe_structure_value(value, catalog=catalog)) is not _MISSING
    }


def _state_mapping(candidate_state: object) -> Mapping[str, Any]:
    value = _mapping(candidate_state)
    return {} if value is None else value


def _evaluation_mapping(candidate_state: object) -> Mapping[str, Any]:
    state = _state_mapping(candidate_state)
    evaluation = _mapping(state.get("evaluation"))
    return {} if evaluation is None else evaluation


def _runs(candidate_state: object) -> tuple[Mapping[str, Any], ...]:
    state = _state_mapping(candidate_state)
    evaluation = _evaluation_mapping(candidate_state)
    raw = evaluation.get("runs", state.get("runs", ()))
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return ()
    return tuple(item for item in raw if _mapping(item) is not None)  # type: ignore[misc]


def _summary(
    candidate_state: object, runs: tuple[Mapping[str, Any], ...]
) -> Mapping[str, Any]:
    evaluation = _evaluation_mapping(candidate_state)
    summary = _mapping(evaluation.get("summary"))
    if summary is not None:
        return summary
    state = _state_mapping(candidate_state)
    direct = _mapping(state.get("summary"))
    return {} if direct is None else direct


def _run_label(run: Mapping[str, Any]) -> str | None:
    value = run.get("label")
    return value if isinstance(value, str) and value else None


def _selected_run(
    entry: EvidenceEntry,
    candidate_state: object,
    runs: tuple[Mapping[str, Any], ...],
) -> Mapping[str, Any] | None:
    if not runs:
        return None
    summary = _summary(candidate_state, runs)
    selected_label = summary.get("best_run_label")
    if isinstance(selected_label, str):
        labelled = [run for run in runs if _run_label(run) == selected_label]
        if len(labelled) == 1:
            selected = labelled[0]
            if entry.best_run_params is not None:
                params = _mapping(selected.get("params"))
                if params is None or dict(params) != dict(entry.best_run_params):
                    return None
            return selected
    if entry.best_run_params is not None:
        matching = [
            run
            for run in runs
            if (params := _mapping(run.get("params"))) is not None
            and dict(params) == entry.best_run_params
        ]
        if len(matching) == 1:
            return matching[0]
    return None


def _profile_identity_mismatch(
    entry: EvidenceEntry,
    candidate_state: object,
    runs: tuple[Mapping[str, Any], ...],
) -> bool:
    if not runs or entry.best_run_params is None:
        return False
    return _selected_run(entry, candidate_state, runs) is None


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return _MISSING


def _recovery_mapping(run: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if run is None:
        return {}
    for key in ("final_primal_recovery", "primal_recovery"):
        value = _mapping(run.get(key))
        if value is not None:
            return value
    return {}


def _raw_structure(entry: EvidenceEntry) -> dict[str, Any]:
    return dict(_mapping(entry.structure) or {})


def _profile_scalar(value: object) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return _MISSING


def _safe_profile_params(value: object) -> dict[str, Any] | None:
    raw = _mapping(value)
    if raw is None:
        return None
    projected: dict[str, Any] = {}
    for key, item in raw.items():
        scalar = _profile_scalar(item)
        if scalar is not _MISSING:
            projected[key] = scalar
    return projected or None


def _project_profile(run: Mapping[str, Any]) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    label = _run_label(run)
    if label is not None:
        projected["label"] = label
    params = _safe_profile_params(run.get("params"))
    if params is not None:
        projected["params"] = params
    for key in (
        "dual_auc_score",
        "dual_auc",
        "final_dual_bound",
        *_PROFILE_RUNTIME_FIELDS,
    ):
        if key in run:
            scalar = _profile_scalar(run[key])
            if scalar is not _MISSING:
                projected[key] = scalar
    for key in ("status", "failure"):
        if key in run:
            value = run[key]
            if value is None or isinstance(value, str):
                projected[key] = value
    return projected


def _validated_compact_summary(value: object) -> dict[str, Any] | None:
    raw = _mapping(value)
    if raw is None:
        return None

    full = {key: raw[key] for key in _COMPACT_FULL_FIELD_ORDER if key in raw}
    if frozenset(full) == _COMPACT_FULL_FIELDS:
        validated = closed_subproblem_summary(full)
        if validated is not None:
            return validated

    base = {key: raw[key] for key in _COMPACT_BASE_FIELD_ORDER if key in raw}
    if frozenset(base) == _COMPACT_BASE_FIELDS:
        return closed_subproblem_summary(base)
    return None


def _selected_subproblem_summary(
    entry: EvidenceEntry,
    candidate_state: object,
    runs: tuple[Mapping[str, Any], ...],
) -> dict[str, Any] | None:
    durable = _validated_compact_summary(entry.structure)
    if _profile_identity_mismatch(entry, candidate_state, runs):
        return durable
    selected = _selected_run(entry, candidate_state, runs)
    label = _run_label(selected) if selected is not None else None
    if label is None:
        label = _summary(candidate_state, runs).get("best_run_label")
    normalized: dict[str, Any] | None = None
    if isinstance(label, str):
        normalized = selected_subproblem_summary(list(runs), label)
        if normalized is not None and _UNBOUNDED_FIELDS.issubset(normalized):
            if durable is None or not _UNBOUNDED_FIELDS.issubset(durable):
                return normalized
    return durable if durable is not None else normalized


_UNBOUNDED_INVALIDATES = (
    "dual_auc",
    "dual_auc_score",
    "final_dual_bound",
    "final_bound_gap",
)


_STRUCTURE_KEYS_PUBLISHED_ELSEWHERE = (
    "top_bottleneck_groups",
    "family_termination_comparison",
)


def _without_copies_published_elsewhere(
    structure: dict[str, Any],
    supporting_facts: Mapping[str, Any],
) -> dict[str, Any]:
    published = list(_published_values(supporting_facts))
    trimmed = dict(structure)
    for key in _STRUCTURE_KEYS_PUBLISHED_ELSEWHERE:
        if key not in trimmed:
            continue
        if any(
            isinstance(carrier, Mapping)
            and key in carrier
            and carrier[key] == trimmed[key]
            for carrier in published
        ):
            del trimmed[key]
    return trimmed


def _published_values(value: object, depth: int = 0) -> Iterator[Mapping[str, Any]]:
    if depth > 3 or not isinstance(value, Mapping):
        return
    yield value
    for item in value.values():
        yield from _published_values(item, depth + 1)


def _unmeasured_metric_ids(
    entry: EvidenceEntry,
    metrics: Mapping[str, Any],
    labels: Sequence[str],
) -> tuple[str, ...]:
    failure = getattr(entry, "failure", None)
    unbounded = "unbounded" in labels or (
        isinstance(failure, str) and "unbounded" in failure
    )
    if not unbounded:
        return ()
    return tuple(
        metric_id for metric_id in _UNBOUNDED_INVALIDATES if metric_id in metrics
    )


def _unbounded_telemetry(
    entry: EvidenceEntry,
    summary: Mapping[str, Any] | None,
    catalog: FeatureCatalog | None = None,
) -> tuple[str, dict[str, Any]]:
    if summary is not None and _UNBOUNDED_FIELDS.issubset(summary):
        location = summary.get("unbounded_location_status")
        if location == "partial":
            return "unbounded_telemetry_partial", dict(
                (key, _json_value(summary.get(key), catalog=catalog))
                for key in UNBOUNDED_SUMMARY_FIELDS
            )
        if location in {"complete", "not_observed"}:
            return "unbounded_telemetry_complete", dict(
                (key, _json_value(summary.get(key), catalog=catalog))
                for key in UNBOUNDED_SUMMARY_FIELDS
            )
    return "unbounded_telemetry_unavailable", {
        "reason": "no validated unbounded telemetry fields"
    }


def _parameter_diagnostic(
    runs: tuple[Mapping[str, Any], ...],
) -> tuple[str, dict[str, Any]]:
    values: dict[str, list[Any]] = {
        "dual_auc_score": [],
        "final_dual_bound": [],
    }
    for run in runs:
        for metric in values:
            source_key = metric
            if source_key not in run and metric == "dual_auc_score":
                source_key = "dual_auc"
            if source_key in run:
                values[metric].append(_json_value(run[source_key]))
    available = {
        metric: items
        for metric, items in values.items()
        if any(item is not None for item in items)
    }
    facts = {
        "profile_count": len(runs),
        "metric_values": available,
    }
    complete = {
        metric: items
        for metric, items in available.items()
        if len(items) == len(runs) and all(item is not None for item in items)
    }
    if len(runs) < 2 or not complete:
        return "insufficient_parameter_data", facts

    varied = False
    for items in complete.values():
        numeric = [float(item) for item in items if _finite(item) is not None]
        if numeric and max(numeric) - min(numeric) > 1e-9:
            varied = True
            break
        if not numeric and len({repr(item) for item in items}) > 1:
            varied = True
            break
    return ("parameter_sensitive" if varied else "parameter_insensitive"), facts


def _reference_metrics(candidate_state: object) -> Mapping[str, Any] | None:
    state = _state_mapping(candidate_state)
    for key in (
        "reference_metrics",
        "reference_observation",
        "reference",
    ):
        value = state.get(key)
        if isinstance(value, Mapping):
            return value
    return None


def _metric_from_reference(reference: Mapping[str, Any], metric: str) -> Any:
    if metric in reference:
        return reference[metric]
    aliases = {
        "dual_auc": "dual_auc_score",
        "dual_auc_score": "dual_auc",
    }
    alias = aliases.get(metric)
    if alias is not None and alias in reference:
        return reference[alias]
    metrics = _mapping(reference.get("metrics"))
    if metrics is not None:
        if metric in metrics:
            return metrics[metric]
        if alias is not None:
            return metrics.get(alias, _MISSING)
    nested = [
        _mapping(value) for value in reference.values() if _mapping(value) is not None
    ]
    if len(nested) == 1:
        nested_metric = _metric_from_reference(nested[0], metric)
        if nested_metric is not _MISSING:
            return nested_metric
    return _MISSING


def _performance_diagnostic(
    entry: EvidenceEntry,
    candidate_state: object,
) -> tuple[str | None, dict[str, Any]]:
    state_reference = _reference_metrics(candidate_state)
    observed: dict[str, Any] = {
        "dual_auc_score": entry.dual_auc_score,
        "final_dual_bound": entry.final_dual_bound,
    }
    reference: dict[str, Any] = {}
    if state_reference is not None:
        for metric in observed:
            value = _metric_from_reference(state_reference, metric)
            if value is not _MISSING:
                reference[metric] = value
    sense = entry.objective_sense if entry.objective_sense in {"Min", "Max"} else "Min"
    improved = False
    degraded = False
    comparisons: dict[str, Any] = {}
    for metric, candidate_value in observed.items():
        reference_value = reference.get(metric, _MISSING)
        candidate_number = _finite(candidate_value)
        reference_number = _finite(reference_value)
        if candidate_number is None or reference_number is None:
            continue
        if metric == "dual_auc_score":
            is_improved = candidate_number > reference_number
        elif metric == "final_dual_bound":
            is_improved = (
                candidate_number > reference_number
                if sense == "Min"
                else candidate_number < reference_number
            )
        else:
            continue
        is_equal = abs(candidate_number - reference_number) <= 1e-9
        comparisons[metric] = {
            "observed": candidate_number,
            "reference": reference_number,
            "improved": bool(is_improved and not is_equal),
        }
        if is_equal:
            continue
        if is_improved:
            improved = True
        else:
            degraded = True
    if not comparisons:
        return None, {"comparisons": comparisons, "objective_sense": sense}
    if improved and degraded:
        label = "mixed_metric_result"
    elif improved:
        label = "performance_improved"
    elif degraded:
        label = "performance_degraded"
    else:
        label = None
    return label, {"comparisons": comparisons, "objective_sense": sense}


def _outcome_diagnostic(
    entry: EvidenceEntry,
    summary: Mapping[str, Any] | None,
) -> tuple[str | None, dict[str, Any]]:
    raw_status = str(entry.status or "").casefold()
    failure = str(entry.failure or "").casefold()
    unbounded_count = summary.get("subproblem_unbounded_count") if summary else None
    timeout_count = summary.get("subproblem_timeout_count") if summary else None
    has_validated_unbounded = summary is not None and _UNBOUNDED_FIELDS.issubset(
        summary
    )
    if (
        "unbound" in raw_status
        or "unbound" in failure
        or (isinstance(unbounded_count, int) and unbounded_count > 0)
    ):
        label = "unbounded"
    elif (
        "timeout" in raw_status
        or "timeout" in failure
        or (isinstance(timeout_count, int) and timeout_count > 0)
    ):
        label = "timeout"
    elif failure:
        label = "other_failure"
    elif (
        has_validated_unbounded
        and raw_status in {"ok", "success", "partial", "reused", "complete"}
        and not failure
    ):
        label = "bounded"
    elif raw_status in {"failed", "failure", "error", "unknown", "skipped"}:
        label = "other_failure"
    else:
        label = None
    return label, {
        "status": entry.status,
        "failure": entry.failure,
        "subproblem_unbounded_count": _json_value(unbounded_count),
        "subproblem_timeout_count": _json_value(timeout_count),
    }


def _telemetry_diagnostic(
    metrics: Mapping[str, Any],
    profiles: tuple[Mapping[str, Any], ...],
    summary: Mapping[str, Any] | None,
    raw_structure: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    groups = {
        "runtime": any(
            key in metrics
            for key in (
                "lr_runtime_sec",
                "lr_wall_time_sec",
                "primal_recovery_runtime_sec",
            )
        ),
        "parameter_profiles": bool(profiles),
        "decomposition": any(key in raw_structure for key in _STRUCTURE_FIELDS),
        "subproblem_telemetry": summary is not None,
    }
    available = [name for name, present in groups.items() if present]
    unavailable = [name for name, present in groups.items() if not present]
    if not available:
        label = "telemetry_unavailable"
    elif not unavailable:
        label = "telemetry_complete"
    else:
        label = "telemetry_partial"
    return label, {"available_groups": available, "unavailable_groups": unavailable}


def _facts_for_label(label: str, facts: Mapping[str, Any]) -> dict[str, Any]:
    return {label: _json_value(dict(facts))}


def project_observation(
    entry: EvidenceEntry,
    catalog: FeatureCatalog,
    candidate_state: Mapping[str, Any] | None = None,
    *,
    candidate_record: Mapping[str, Any] | None = None,
    record: Mapping[str, Any] | None = None,
    observation_id: str | None = None,
    include_telemetry_structure: bool = True,
) -> Observation:
    if not isinstance(entry, EvidenceEntry):
        raise TypeError("entry must be an EvidenceEntry")
    if not isinstance(catalog, FeatureCatalog):
        raise TypeError("catalog must be a FeatureCatalog")

    if candidate_state is not None and (
        candidate_record is not None or record is not None
    ):
        raise TypeError(
            "provide only one of candidate_state, candidate_record, or record"
        )
    if candidate_state is None:
        candidate_state = candidate_record if candidate_record is not None else record

    state = _state_mapping(candidate_state)
    runs = _runs(state)
    selected = _selected_run(entry, state, runs)
    raw_structure = _raw_structure(entry)
    safe_raw_structure = _safe_raw_structure(raw_structure, catalog=catalog)
    validated_summary = _selected_subproblem_summary(entry, state, runs)
    semantic_features = catalog.features_for_indices(entry.indices)

    metrics: dict[str, Any] = {
        "dual_auc_score": _finite(entry.dual_auc_score),
        "dual_auc": _finite(entry.dual_auc_score),
        "final_dual_bound": _finite(entry.final_dual_bound),
        "objective_sense": entry.objective_sense,
        "status": entry.status,
        "failure": entry.failure,
    }

    scalar_source: Mapping[str, Any] = validated_summary or raw_structure
    for key in _STRUCTURE_FIELDS:
        if key in scalar_source:
            metrics[key] = _json_value(scalar_source[key])

    if selected is not None:
        lr_runtime = _first_present(selected, _RUNTIME_KEYS)
        if lr_runtime is not _MISSING:
            metrics["lr_runtime_sec"] = _json_value(lr_runtime)
            metrics["lr_wall_time_sec"] = _json_value(lr_runtime)
        recovery = _recovery_mapping(selected)
        recovery_runtime = _first_present(recovery, _PRIMAL_RUNTIME_KEYS)
        if recovery_runtime is not _MISSING:
            metrics["primal_recovery_runtime_sec"] = _json_value(recovery_runtime)
            metrics["primal_recovery_wall_time_sec"] = _json_value(recovery_runtime)
    if "lr_runtime_sec" not in metrics:
        lr_runtime = _first_present(raw_structure, _RUNTIME_KEYS)
        if lr_runtime is not _MISSING:
            metrics["lr_runtime_sec"] = _json_value(lr_runtime)
            metrics["lr_wall_time_sec"] = _json_value(lr_runtime)
    if "primal_recovery_runtime_sec" not in metrics:
        recovery_runtime = _first_present(raw_structure, _PRIMAL_RUNTIME_KEYS)
        if recovery_runtime is not _MISSING:
            metrics["primal_recovery_runtime_sec"] = _json_value(recovery_runtime)
            metrics["primal_recovery_wall_time_sec"] = _json_value(recovery_runtime)
    for key in ("lr_runtime_sec", "lr_wall_time_sec", "primal_recovery_runtime_sec"):
        if key in state and key not in metrics:
            metrics[key] = _json_value(state[key])

    profiles = tuple(_project_profile(run) for run in runs)
    structure: dict[str, Any] = dict(semantic_features)
    if include_telemetry_structure:
        structure["family_coverage"] = dict(semantic_features)
        structure["n_relaxed_constraints"] = entry.n_relaxed_constraints
        structure["stage"] = entry.stage
        for key, value in safe_raw_structure.items():
            if key not in structure:
                structure[key] = _json_value(value, catalog=catalog)
        if validated_summary is not None:
            for key, value in validated_summary.items():
                structure[key] = _json_value(value, catalog=catalog)
        if profiles:
            structure["parameter_profiles"] = [
                _json_value(profile, catalog=catalog) for profile in profiles
            ]
        if selected is not None:
            selected_payload = _json_value(_project_profile(selected), catalog=catalog)
            structure["selected_parameter_profile"] = selected_payload
    else:
        structure = dict(semantic_features)

    unbounded_label, unbounded_facts = _unbounded_telemetry(
        entry,
        validated_summary,
        catalog,
    )
    parameter_label, parameter_facts = _parameter_diagnostic(profiles)
    performance_label, performance_facts = _performance_diagnostic(entry, state)
    outcome_label, outcome_facts = _outcome_diagnostic(entry, validated_summary)
    telemetry_label, telemetry_facts = _telemetry_diagnostic(
        metrics, profiles, validated_summary, raw_structure
    )

    parameter_source = (
        bool(runs)
        or entry.best_run_params is not None
        or any(
            "parameter_profiles" in source
            for source in (raw_structure, state, _evaluation_mapping(state))
        )
    )
    labels: list[str] = [telemetry_label]
    if parameter_source:
        labels.append(parameter_label)
    if outcome_label is not None:
        labels.append(outcome_label)
    labels.append(unbounded_label)
    if performance_label is not None:
        labels.insert(2, performance_label)
    labels = list(dict.fromkeys(label for label in labels if label in _ALLOWED_LABELS))
    supporting_facts: dict[str, Any] = {
        "telemetry": _json_value(telemetry_facts),
        "parameter_profiles": [
            _json_value(profile, catalog=catalog) for profile in profiles
        ],
        "raw_measurements": {
            "dual_auc_score": _finite(entry.dual_auc_score),
            "final_dual_bound": _finite(entry.final_dual_bound),
            "objective_sense": entry.objective_sense,
            "structure": _json_value(safe_raw_structure, catalog=catalog),
        },
    }
    supporting_facts.update(_facts_for_label(telemetry_label, telemetry_facts))
    if parameter_source:
        supporting_facts.update(_facts_for_label(parameter_label, parameter_facts))
    if outcome_label is not None:
        supporting_facts.update(_facts_for_label(outcome_label, outcome_facts))
    supporting_facts.update(_facts_for_label(unbounded_label, unbounded_facts))
    if performance_label is not None:
        supporting_facts.update(_facts_for_label(performance_label, performance_facts))

    structure = _without_copies_published_elsewhere(structure, supporting_facts)

    return Observation(
        observation_id=observation_id or f"obs-{entry.candidate_id}",
        candidate_id=entry.candidate_id,
        metrics=metrics,
        structure=structure,
        status=entry.status or "unknown",
        failure=entry.failure,
        diagnostic_labels=tuple(labels),
        unmeasured_metric_ids=_unmeasured_metric_ids(entry, metrics, labels),
        supporting_facts=supporting_facts,
    )


__all__ = [
    "project_observation",
]
