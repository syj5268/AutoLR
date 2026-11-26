from __future__ import annotations

import math
import re
from collections import Counter
from copy import deepcopy
from typing import Any, Mapping

SCHEMA_VERSION = 2
MAX_TASK_RECORDS = 10_000
MAX_BOTTLENECK_GROUPS = 5
MAX_UNBOUNDED_EVENTS = 32
TERMINATIONS = (
    "optimal",
    "bound",
    "infeasible",
    "timeout",
    "unbounded",
    "other",
    "no_budget",
)
EXECUTION_MODES = frozenset({"serial", "parallel"})
SCALAR_FIELDS = (
    "n_subproblems",
    "n_unique_subproblems",
    "structural_reuse_ratio",
    "mean_actual_solves_per_iteration",
    "numerical_reuse_ratio",
    "median_subproblem_solve_sec",
    "p90_subproblem_solve_sec",
    "max_subproblem_solve_sec",
    "subproblem_timeout_count",
)
GROUP_FIELDS = (
    "group_id",
    "structural_multiplicity",
    "actual_solve_count",
    "median_subproblem_solve_sec",
    "p90_subproblem_solve_sec",
    "max_subproblem_solve_sec",
    "subproblem_timeout_count",
    "task_solve_share",
)
FAMILY_PROFILE_FIELD = "constraint_families"
UNBOUNDED_SUMMARY_FIELDS = (
    "subproblem_observed_task_count",
    "subproblem_unbounded_count",
    "subproblem_unbounded_rate",
    "unbounded_location_status",
    "unbounded_events",
    "unbounded_events_truncated",
    "family_termination_comparison",
)
_FAMILY_ID_PATTERN = re.compile(r"^family_[0-9]{4}$")


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a string-keyed mapping")
    return value


def _strict_int(value: object, field: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < (1 if positive else 0):
        raise ValueError(f"{field} is outside its closed range")
    return value


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return number


def _termination_counts(value: object, field: str) -> dict[str, int]:
    raw = _mapping(value, field)
    if set(raw) != set(TERMINATIONS):
        raise ValueError(f"{field} contains an unknown or missing category")
    return {
        category: _strict_int(raw[category], f"{field}.{category}")
        for category in TERMINATIONS
    }


def _display_ids(digests: list[str]) -> dict[str, str]:
    prefix_length = 12
    while len({digest[:prefix_length] for digest in digests}) != len(digests):
        prefix_length += 1
        if prefix_length > 64:
            raise ValueError("duplicate structural digest")
    return {digest: f"spg_{digest[:prefix_length]}" for digest in digests}


def _digest(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or value != value.lower()
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} is not a full lowercase SHA-256 digest")
    return value


def _optional_duration(value: object, field: str) -> float | None:
    return None if value is None else _finite(value, field)


def _constraint_names(value: object, field: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or not all(isinstance(name, str) and name for name in value)
        or len(value) != len(set(value))
    ):
        raise ValueError(f"{field} must contain unique non-empty names")
    return tuple(value)


def _constraint_family_profile(
    constraint_names: tuple[str, ...] | None,
    constraint_family_by_name: Mapping[str, str] | None,
) -> list[dict[str, object]] | None:
    if constraint_names is None or constraint_family_by_name is None:
        return None
    family_ids: list[str] = []
    for constraint_name in constraint_names:
        family_id = constraint_family_by_name.get(constraint_name)
        if (
            not isinstance(family_id, str)
            or _FAMILY_ID_PATTERN.fullmatch(family_id) is None
        ):
            return None
        family_ids.append(family_id)
    counts = Counter(family_ids)
    total = len(family_ids)
    return [
        {
            "family_id": family_id,
            "n_constraints": count,
            "share": count / total,
        }
        for family_id, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]


def _validate_task(value: object, index: int) -> dict[str, Any]:
    field = f"tasks[{index}]"
    task = _mapping(value, field)
    required = {
        "structural_digest",
        "structural_multiplicity",
        "objective_multiplicity",
        "solve_sec",
        "termination",
        "is_bound",
        "execution_mode",
        "iteration_index",
    }
    if set(task) != required:
        raise ValueError(f"{field} has unknown or missing fields")
    digest = _digest(task["structural_digest"], f"{field}.structural_digest")
    structural = _strict_int(
        task["structural_multiplicity"],
        f"{field}.structural_multiplicity",
        positive=True,
    )
    objective = _strict_int(
        task["objective_multiplicity"],
        f"{field}.objective_multiplicity",
        positive=True,
    )
    if objective > structural:
        raise ValueError(f"{field} objective multiplicity exceeds structural multiplicity")
    termination = task["termination"]
    if not isinstance(termination, str) or termination not in TERMINATIONS:
        raise ValueError(f"{field}.termination is unknown")
    solve_sec = _optional_duration(task["solve_sec"], f"{field}.solve_sec")
    if (solve_sec is None) != (termination == "no_budget"):
        raise ValueError(f"{field} solve duration conflicts with termination")
    is_bound = task["is_bound"]
    if not isinstance(is_bound, bool) or is_bound != (termination == "bound"):
        raise ValueError(f"{field}.is_bound conflicts with termination")
    execution_mode = task["execution_mode"]
    if not isinstance(execution_mode, str) or execution_mode not in EXECUTION_MODES:
        raise ValueError(f"{field}.execution_mode is unknown")
    iteration_index = _strict_int(
        task["iteration_index"], f"{field}.iteration_index"
    )
    return {
        "digest": digest,
        "structural_multiplicity": structural,
        "solve_sec": solve_sec,
        "termination": termination,
        "iteration_index": iteration_index,
    }


def _normalize_subproblem_telemetry(
    raw: object,
    constraint_family_by_name: Mapping[str, str] | None,
) -> dict[str, Any]:
    payload = _mapping(raw, "subproblem_telemetry")
    schema_version = _strict_int(
        payload.get("schema_version"), "schema_version", positive=True
    )
    if schema_version != SCHEMA_VERSION:
        raise ValueError("unsupported subproblem telemetry schema")

    iterations = _strict_int(payload.get("iterations_observed"), "iterations_observed", positive=True)
    n_subproblems = _strict_int(payload.get("n_subproblems"), "n_subproblems", positive=True)
    n_unique = _strict_int(
        payload.get("n_unique_subproblems"), "n_unique_subproblems", positive=True
    )
    if n_unique > n_subproblems:
        raise ValueError("unique subproblem count exceeds total")
    total_actual = _strict_int(payload.get("total_actual_solves"), "total_actual_solves")
    total_occurrences = _strict_int(
        payload.get("total_block_occurrences"), "total_block_occurrences", positive=True
    )
    if total_actual > total_occurrences:
        raise ValueError("actual solve count exceeds represented blocks")
    total_task_sec = _finite(payload.get("total_task_solve_sec"), "total_task_solve_sec")
    _finite(payload.get("total_phase_wall_sec"), "total_phase_wall_sec")
    total_terminations = _termination_counts(
        payload.get("termination_counts"), "termination_counts"
    )

    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or len(tasks) > MAX_TASK_RECORDS:
        raise ValueError("detailed task records are missing or oversized")
    validated_tasks = [_validate_task(task, index) for index, task in enumerate(tasks)]
    tasks_truncated = _strict_int(payload.get("tasks_truncated"), "tasks_truncated")

    overall_median = _optional_duration(
        payload.get("median_subproblem_solve_sec"),
        "median_subproblem_solve_sec",
    )
    overall_p90 = _optional_duration(
        payload.get("p90_subproblem_solve_sec"),
        "p90_subproblem_solve_sec",
    )
    overall_max = _optional_duration(
        payload.get("max_subproblem_solve_sec"),
        "max_subproblem_solve_sec",
    )
    if total_actual == 0:
        if any(value is not None for value in (overall_median, overall_p90, overall_max)):
            raise ValueError("duration summaries exist without actual solves")
    elif (
        overall_median is None
        or overall_p90 is None
        or overall_max is None
        or not overall_median <= overall_p90 <= overall_max
    ):
        raise ValueError("overall duration summaries are unavailable or unordered")

    raw_groups = payload.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("aggregate groups must be a nonempty list")
    groups: list[dict[str, Any]] = []
    seen_digests: set[str] = set()
    for index, value in enumerate(raw_groups):
        source = _mapping(value, f"groups[{index}]")
        digest = _digest(source.get("structural_digest"), f"groups[{index}].structural_digest")
        if digest in seen_digests:
            raise ValueError("group structural digest is invalid or duplicated")
        seen_digests.add(digest)
        structural_multiplicity = _strict_int(
            source.get("structural_multiplicity"),
            f"groups[{index}].structural_multiplicity",
            positive=True,
        )
        if structural_multiplicity > n_subproblems:
            raise ValueError("group multiplicity exceeds total subproblems")
        planned = _strict_int(
            source.get("planned_task_count"), f"groups[{index}].planned_task_count"
        )
        actual = _strict_int(
            source.get("actual_solve_count"), f"groups[{index}].actual_solve_count"
        )
        block_occurrences = _strict_int(
            source.get("total_block_occurrences"),
            f"groups[{index}].total_block_occurrences",
            positive=True,
        )
        if actual > planned or block_occurrences < planned:
            raise ValueError("group solve multiplicities are inconsistent")
        if block_occurrences > structural_multiplicity * iterations:
            raise ValueError("group block occurrences exceed observed iterations")
        group_total_sec = _finite(
            source.get("total_task_solve_sec"),
            f"groups[{index}].total_task_solve_sec",
        )
        group_median = _optional_duration(
            source.get("median_subproblem_solve_sec"),
            f"groups[{index}].median_subproblem_solve_sec",
        )
        group_p90 = _optional_duration(
            source.get("p90_subproblem_solve_sec"),
            f"groups[{index}].p90_subproblem_solve_sec",
        )
        group_max = _optional_duration(
            source.get("max_subproblem_solve_sec"),
            f"groups[{index}].max_subproblem_solve_sec",
        )
        if actual == 0:
            if any(value is not None for value in (group_median, group_p90, group_max)):
                raise ValueError("group duration summaries exist without actual solves")
        elif (
            group_median is None
            or group_p90 is None
            or group_max is None
            or not group_median <= group_p90 <= group_max
        ):
            raise ValueError("group duration summaries are unavailable or unordered")
        terminations = _termination_counts(
            source.get("termination_counts"), f"groups[{index}].termination_counts"
        )
        constraint_names = _constraint_names(
            source.get("constraint_names"),
            f"groups[{index}].constraint_names",
        )
        if sum(terminations.values()) != planned:
            raise ValueError("group termination count is inconsistent")
        if planned - terminations["no_budget"] != actual:
            raise ValueError("no-budget tasks are inconsistent with actual solves")
        groups.append(
            {
                "digest": digest,
                "structural_multiplicity": structural_multiplicity,
                "planned_task_count": planned,
                "actual_solve_count": actual,
                "total_block_occurrences": block_occurrences,
                "total_task_solve_sec": group_total_sec,
                "median_subproblem_solve_sec": group_median,
                "p90_subproblem_solve_sec": group_p90,
                "max_subproblem_solve_sec": group_max,
                "termination_counts": terminations,
                "constraint_names": constraint_names,
            }
        )

    if len(groups) > n_unique or sum(group["structural_multiplicity"] for group in groups) > n_subproblems:
        raise ValueError("observed structural groups exceed decomposition totals")
    if sum(group["planned_task_count"] for group in groups) != len(tasks) + tasks_truncated:
        raise ValueError("bounded detailed-task count is inconsistent")
    if sum(group["actual_solve_count"] for group in groups) != total_actual:
        raise ValueError("actual solve aggregate is inconsistent")
    if sum(group["total_block_occurrences"] for group in groups) != total_occurrences:
        raise ValueError("block occurrence aggregate is inconsistent")
    if not math.isclose(
        sum(group["total_task_solve_sec"] for group in groups),
        total_task_sec,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("task time aggregate is inconsistent")
    for category in TERMINATIONS:
        if sum(group["termination_counts"][category] for group in groups) != total_terminations[category]:
            raise ValueError("termination aggregate is inconsistent")

    groups_by_digest = {group["digest"]: group for group in groups}
    retained_by_group: dict[str, Counter[str]] = {}
    for task in validated_tasks:
        group = groups_by_digest.get(task["digest"])
        if group is None or group["structural_multiplicity"] != task["structural_multiplicity"]:
            raise ValueError("retained task does not match its aggregate group")
        retained_by_group.setdefault(task["digest"], Counter())[task["termination"]] += 1
    for digest, retained_counts in retained_by_group.items():
        aggregate_counts = groups_by_digest[digest]["termination_counts"]
        if any(
            retained_counts[category] > aggregate_counts[category]
            for category in TERMINATIONS
        ):
            raise ValueError("retained task terminations exceed aggregate counts")

    if total_actual == 0:
        raise ValueError("solve duration distribution is unavailable")
    display_ids = _display_ids([group["digest"] for group in groups])
    family_profiles = {
        group["digest"]: _constraint_family_profile(
            group["constraint_names"],
            constraint_family_by_name,
        )
        for group in groups
    }
    ordered_groups = sorted(
        (group for group in groups if group["actual_solve_count"] > 0),
        key=lambda group: (-group["max_subproblem_solve_sec"], group["digest"]),
    )
    top_groups = []
    for group in ordered_groups[:MAX_BOTTLENECK_GROUPS]:
        time_share = group["total_task_solve_sec"] / total_task_sec if total_task_sec > 0 else 0.0
        compact_group = {
            "group_id": display_ids[group["digest"]],
            "structural_multiplicity": group["structural_multiplicity"],
            "actual_solve_count": group["actual_solve_count"],
            "median_subproblem_solve_sec": group["median_subproblem_solve_sec"],
            "p90_subproblem_solve_sec": group["p90_subproblem_solve_sec"],
            "max_subproblem_solve_sec": group["max_subproblem_solve_sec"],
            "subproblem_timeout_count": group["termination_counts"]["timeout"]
            + group["termination_counts"]["no_budget"],
            "task_solve_share": time_share,
        }
        family_profile = family_profiles[group["digest"]]
        if family_profile is not None:
            compact_group[FAMILY_PROFILE_FIELD] = family_profile
        top_groups.append(compact_group)

    observed_task_count = sum(total_terminations.values())
    unbounded_count = total_terminations["unbounded"]
    retained_unbounded = [
        task for task in validated_tasks if task["termination"] == "unbounded"
    ]
    unbounded_events = []
    for task in retained_unbounded[:MAX_UNBOUNDED_EVENTS]:
        family_profile = family_profiles[task["digest"]]
        unbounded_events.append(
            {
                "iteration_index": task["iteration_index"],
                "subproblem_group_id": display_ids[task["digest"]],
                "solve_sec": task["solve_sec"],
                "structural_multiplicity": task["structural_multiplicity"],
                "constraint_families": family_profile or [],
            }
        )
    unbounded_events_truncated = unbounded_count - len(unbounded_events)
    if unbounded_events_truncated < 0:
        raise ValueError("retained unbounded tasks exceed aggregate count")
    unbounded_family_mapping_complete = all(
        family_profiles[group["digest"]] is not None
        for group in groups
        if group["termination_counts"]["unbounded"] > 0
    )
    if unbounded_count == 0:
        unbounded_location_status = "not_observed"
    elif unbounded_events_truncated == 0 and unbounded_family_mapping_complete:
        unbounded_location_status = "complete"
    else:
        unbounded_location_status = "partial"

    family_counts: dict[str, Counter[str]] = {}
    for group in groups:
        family_profile = family_profiles[group["digest"]]
        if family_profile is None:
            continue
        terminations = group["termination_counts"]
        successful = terminations["optimal"] + terminations["bound"]
        other_failure = sum(
            terminations[category]
            for category in TERMINATIONS
            if category not in {"optimal", "bound", "unbounded"}
        )
        for family in family_profile:
            counts = family_counts.setdefault(family["family_id"], Counter())
            counts["successful"] += successful
            counts["unbounded"] += terminations["unbounded"]
            counts["other_failure"] += other_failure
    family_termination_comparison = []
    for family_id, counts in sorted(family_counts.items()):
        observed = (
            counts["successful"]
            + counts["unbounded"]
            + counts["other_failure"]
        )
        family_termination_comparison.append(
            {
                "family_id": family_id,
                "observed_task_count": observed,
                "successful_count": counts["successful"],
                "unbounded_count": counts["unbounded"],
                "other_failure_count": counts["other_failure"],
                "unbounded_rate": counts["unbounded"] / observed,
            }
        )

    return {
        "n_subproblems": n_subproblems,
        "n_unique_subproblems": n_unique,
        "structural_reuse_ratio": 1.0 - n_unique / n_subproblems,
        "mean_actual_solves_per_iteration": total_actual / iterations,
        "numerical_reuse_ratio": 1.0 - total_actual / total_occurrences,
        "median_subproblem_solve_sec": overall_median,
        "p90_subproblem_solve_sec": overall_p90,
        "max_subproblem_solve_sec": overall_max,
        "subproblem_timeout_count": total_terminations["timeout"]
        + total_terminations["no_budget"],
        "top_bottleneck_groups": top_groups,
        "subproblem_observed_task_count": observed_task_count,
        "subproblem_unbounded_count": unbounded_count,
        "subproblem_unbounded_rate": unbounded_count / observed_task_count,
        "unbounded_location_status": unbounded_location_status,
        "unbounded_events": unbounded_events,
        "unbounded_events_truncated": unbounded_events_truncated,
        "family_termination_comparison": family_termination_comparison,
    }


def normalize_subproblem_telemetry(
    raw: object,
    constraint_family_by_name: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    try:
        return _normalize_subproblem_telemetry(raw, constraint_family_by_name)
    except (TypeError, ValueError, OverflowError):
        return None


def closed_subproblem_summary(value: object) -> dict[str, Any] | None:
    return deepcopy(value) if _is_compact_summary(value) else None


def _is_compact_summary(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    base_fields = {*SCALAR_FIELDS, "top_bottleneck_groups"}
    fields = frozenset(value)
    if fields not in {
        frozenset(base_fields),
        frozenset((*base_fields, *UNBOUNDED_SUMMARY_FIELDS)),
    }:
        return False
    for field in ("n_subproblems", "n_unique_subproblems"):
        if isinstance(value[field], bool) or not isinstance(value[field], int) or value[field] <= 0:
            return False
    if value["n_unique_subproblems"] > value["n_subproblems"]:
        return False
    timeout_count = value["subproblem_timeout_count"]
    if isinstance(timeout_count, bool) or not isinstance(timeout_count, int) or timeout_count < 0:
        return False
    for field in set(SCALAR_FIELDS) - {
        "n_subproblems",
        "n_unique_subproblems",
        "subproblem_timeout_count",
    }:
        number = value[field]
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(float(number))
            or float(number) < 0.0
        ):
            return False
    if not 0.0 <= float(value["structural_reuse_ratio"]) <= 1.0:
        return False
    if not 0.0 <= float(value["numerical_reuse_ratio"]) <= 1.0:
        return False
    groups = value["top_bottleneck_groups"]
    if not isinstance(groups, list) or len(groups) > MAX_BOTTLENECK_GROUPS:
        return False
    group_ids: set[str] = set()
    for group in groups:
        if not isinstance(group, Mapping) or frozenset(group) not in {
            frozenset(GROUP_FIELDS),
            frozenset((*GROUP_FIELDS, FAMILY_PROFILE_FIELD)),
        }:
            return False
        group_id = group["group_id"]
        if (
            not isinstance(group_id, str)
            or not group_id.startswith("spg_")
            or not 12 <= len(group_id[4:]) <= 64
            or any(character not in "0123456789abcdef" for character in group_id[4:])
            or group_id in group_ids
        ):
            return False
        group_ids.add(group_id)
        for field in ("structural_multiplicity", "actual_solve_count", "subproblem_timeout_count"):
            field_value = group[field]
            if (
                isinstance(field_value, bool)
                or not isinstance(field_value, int)
                or field_value < (1 if field == "structural_multiplicity" else 0)
            ):
                return False
        timing = [
            group["median_subproblem_solve_sec"],
            group["p90_subproblem_solve_sec"],
            group["max_subproblem_solve_sec"],
        ]
        if any(
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(float(number))
            or float(number) < 0.0
            for number in timing
        ):
            return False
        if not float(timing[0]) <= float(timing[1]) <= float(timing[2]):
            return False
        share = group["task_solve_share"]
        if (
            isinstance(share, bool)
            or not isinstance(share, (int, float))
            or not math.isfinite(float(share))
            or not 0.0 <= float(share) <= 1.0
        ):
            return False
        family_profile = group.get(FAMILY_PROFILE_FIELD)
        if family_profile is not None and not _is_family_profile(family_profile):
            return False
    if fields == base_fields:
        return True
    return _is_unbounded_summary(value)


def _is_nonnegative_int(value: object, *, positive: bool = False) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= (1 if positive else 0)
    )


def _is_group_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and value.startswith("spg_")
        and 12 <= len(value[4:]) <= 64
        and all(character in "0123456789abcdef" for character in value[4:])
    )


def _is_finite_rate(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def _is_unbounded_summary(value: Mapping[str, Any]) -> bool:
    observed = value["subproblem_observed_task_count"]
    unbounded = value["subproblem_unbounded_count"]
    rate = value["subproblem_unbounded_rate"]
    if (
        not _is_nonnegative_int(observed, positive=True)
        or not _is_nonnegative_int(unbounded)
        or unbounded > observed
        or not _is_finite_rate(rate)
        or not math.isclose(
            float(rate),
            unbounded / observed,
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
    ):
        return False

    status = value["unbounded_location_status"]
    events = value["unbounded_events"]
    truncated = value["unbounded_events_truncated"]
    if (
        status not in {"complete", "partial", "not_observed"}
        or not isinstance(events, list)
        or len(events) > MAX_UNBOUNDED_EVENTS
        or not _is_nonnegative_int(truncated)
        or len(events) + truncated != unbounded
    ):
        return False
    if unbounded == 0 and (
        status != "not_observed" or events or truncated != 0
    ):
        return False
    if unbounded > 0 and status == "not_observed":
        return False

    for event in events:
        if not isinstance(event, Mapping) or set(event) != {
            "iteration_index",
            "subproblem_group_id",
            "solve_sec",
            "structural_multiplicity",
            "constraint_families",
        }:
            return False
        solve_sec = event["solve_sec"]
        families = event["constraint_families"]
        if (
            not _is_nonnegative_int(event["iteration_index"])
            or not _is_group_id(event["subproblem_group_id"])
            or isinstance(solve_sec, bool)
            or not isinstance(solve_sec, (int, float))
            or not math.isfinite(float(solve_sec))
            or float(solve_sec) < 0.0
            or not _is_nonnegative_int(
                event["structural_multiplicity"], positive=True
            )
            or not isinstance(families, list)
            or (families and not _is_family_profile(families))
        ):
            return False
    if status == "complete" and truncated != 0:
        return False

    comparisons = value["family_termination_comparison"]
    if not isinstance(comparisons, list):
        return False
    seen_families: set[str] = set()
    for comparison in comparisons:
        if not isinstance(comparison, Mapping) or set(comparison) != {
            "family_id",
            "observed_task_count",
            "successful_count",
            "unbounded_count",
            "other_failure_count",
            "unbounded_rate",
        }:
            return False
        family_id = comparison["family_id"]
        family_observed = comparison["observed_task_count"]
        successful = comparison["successful_count"]
        family_unbounded = comparison["unbounded_count"]
        other_failure = comparison["other_failure_count"]
        family_rate = comparison["unbounded_rate"]
        if (
            not isinstance(family_id, str)
            or _FAMILY_ID_PATTERN.fullmatch(family_id) is None
            or family_id in seen_families
            or not _is_nonnegative_int(family_observed, positive=True)
            or not _is_nonnegative_int(successful)
            or not _is_nonnegative_int(family_unbounded)
            or not _is_nonnegative_int(other_failure)
            or successful + family_unbounded + other_failure != family_observed
            or not _is_finite_rate(family_rate)
            or not math.isclose(
                float(family_rate),
                family_unbounded / family_observed,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        ):
            return False
        seen_families.add(family_id)
    return True


def _is_family_profile(value: object) -> bool:
    if not isinstance(value, list):
        return False
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {
            "family_id",
            "n_constraints",
            "share",
        }:
            return False
        family_id = item["family_id"]
        count = item["n_constraints"]
        share = item["share"]
        if (
            not isinstance(family_id, str)
            or _FAMILY_ID_PATTERN.fullmatch(family_id) is None
            or family_id in seen
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
            or isinstance(share, bool)
            or not isinstance(share, (int, float))
            or not math.isfinite(float(share))
            or not 0.0 < float(share) <= 1.0
        ):
            return False
        seen.add(family_id)
    return True


def selected_subproblem_summary(
    runs: list[dict[str, Any]], best_run_label: object
) -> dict[str, Any] | None:
    if not isinstance(best_run_label, str) or not best_run_label:
        return None
    matches = [run for run in runs if run.get("label") == best_run_label]
    if len(matches) != 1:
        return None
    summary = matches[0].get("subproblem_analysis")
    return closed_subproblem_summary(summary)
