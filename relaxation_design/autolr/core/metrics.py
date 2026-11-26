from __future__ import annotations

import math
from typing import Any, Sequence

LATE_START_PENALTY_FACTOR = 10.0


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _late_start_penalty(first_bound: float, is_min: bool) -> float:
    margin = LATE_START_PENALTY_FACTOR * (abs(first_bound) + 1.0)
    return first_bound - margin if is_min else first_bound + margin


def dual_bound_trajectory(
    dual_history: Sequence[Any],
    iter_time_history: Sequence[Any],
    *,
    horizon: float,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    iteration_start = 0.0
    for value, t in zip(dual_history, iter_time_history):
        if not _finite(value) or not _finite(t):
            continue
        t = float(t)
        value = float(value)
        if iteration_start > horizon:
            break
        points.append((t, value))
        iteration_start = t
    return points


def _point_closeness(value: float, reference_bound: float | None, is_min: bool) -> float:
    if reference_bound is None or reference_bound == 0:
        return 0.0
    if reference_bound < 0:
        value, reference_bound, is_min = -value, -reference_bound, not is_min
    if is_min:
        return max(0.0, min(1.0, value / reference_bound))
    return max(0.0, min(1.0, reference_bound / value)) if value > 0 else 0.0


def _best_bound_so_far(values: Sequence[float], is_min: bool) -> float | None:
    best: float | None = None
    for value in values:
        if best is None or (value > best if is_min else value < best):
            best = value
    return best


def compute_dual_auc(
    dual_history: Sequence[Any],
    iter_time_history: Sequence[Any],
    *,
    horizon: float,
    objective_sense: str,
    reference_bound: float | None = None,
) -> dict[str, Any]:
    is_min = str(objective_sense).lower().startswith("min")
    points = dual_bound_trajectory(dual_history, iter_time_history, horizon=horizon)
    if not points:
        return {
            "valid": False,
            "reason": "no finite dual bound inside the horizon",
            "dual_auc": None,
            "dual_auc_mean": None,
            "normalized_dual_auc": None,
            "dual_auc_score": None,
            "reference_bound": None,
            "final_dual_bound": None,
            "n_points": 0,
            "horizon_sec": horizon,
            "objective_sense": "Min" if is_min else "Max",
            "trajectory": [],
        }

    has_reference = (
        reference_bound is not None and _finite(reference_bound) and float(reference_bound) != 0
    )
    ref = float(reference_bound) if has_reference else None

    area = 0.0
    normalized_area = 0.0
    prev_t = 0.0
    current = _late_start_penalty(points[0][1], is_min)
    current_closeness = 0.0
    best: float | None = None
    for t, bound in points:
        t = min(t, horizon)
        if t > prev_t:
            area += current * (t - prev_t)
            normalized_area += current_closeness * (t - prev_t)
            prev_t = t
        best = _best_bound_so_far([bound] if best is None else [best, bound], is_min)
        current = best
        current_closeness = _point_closeness(current, ref, is_min)

    final_bound = _best_bound_so_far([b for _, b in points], is_min)

    if horizon > prev_t and final_bound is not None:
        area += final_bound * (horizon - prev_t)
        normalized_area += _point_closeness(final_bound, ref, is_min) * (horizon - prev_t)

    if has_reference and horizon > 0:
        normalized_dual_auc = normalized_area / horizon
        dual_auc_score = normalized_dual_auc
    else:
        normalized_dual_auc = None
        dual_auc_score = area if is_min else -area

    return {
        "valid": True,
        "reason": None,
        "dual_auc": area,
        "dual_auc_mean": area / horizon if horizon > 0 else None,
        "normalized_dual_auc": normalized_dual_auc,
        "dual_auc_score": dual_auc_score,
        "reference_bound": ref,
        "final_dual_bound": final_bound,
        "first_bound_time_sec": points[0][0],
        "n_points": len(points),
        "horizon_sec": horizon,
        "objective_sense": "Min" if is_min else "Max",
        "trajectory": [[t, b] for t, b in points],
    }


def downsample_trajectory(trajectory: Sequence[Sequence[float]], max_points: int) -> list[list[float]]:
    points = [list(p) for p in trajectory]
    if max_points <= 0 or len(points) <= max_points:
        return points
    step = len(points) / float(max_points)
    kept = [points[int(i * step)] for i in range(max_points)]
    if kept[-1] != points[-1]:
        kept[-1] = points[-1]
    return kept
