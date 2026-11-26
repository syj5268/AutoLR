from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "opt_agent_matplotlib")
)

try:
    import matplotlib
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "matplotlib is required. Install it or run with an environment that has it."
    ) from exc

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class LrResult:
    label: str
    path: Path
    payload: JsonObject


def _read_json(path: Path) -> JsonObject:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return raw


def _finite(value: JsonValue | None) -> float | None:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _list_value(payload: JsonObject, key: str) -> list[JsonValue]:
    value = payload.get(key)
    return value if isinstance(value, list) else []


def _finite_points(values: list[JsonValue]) -> tuple[list[int], list[float]]:
    xs: list[int] = []
    ys: list[float] = []
    for idx, value in enumerate(values, start=1):
        val = _finite(value)
        if val is not None and abs(val) < 1.0e15:
            xs.append(idx)
            ys.append(val)
    return xs, ys


def _load_lr_results(inputs: list[Path]) -> list[LrResult]:
    paths: list[Path] = []
    for input_path in inputs:
        if input_path.is_dir():
            paths.extend(sorted(input_path.glob("*.json")))
        elif input_path.is_file():
            paths.append(input_path)

    results: list[LrResult] = []
    for path in paths:
        if "incidence" in path.stem:
            continue
        payload = _read_json(path)
        if "dual_history" not in payload and "best_dual_value" not in payload:
            continue
        results.append(LrResult(label=path.stem, path=path, payload=payload))
    return results


def _gap_label(payload: JsonObject) -> str:
    gap = _finite(payload.get("gap"))
    return "N/A" if gap is None else f"{gap * 100:.2f}%"


def _best_dual_label(payload: JsonObject) -> str:
    best_dual = _finite(payload.get("best_dual_value"))
    if best_dual is None:
        _, values = _finite_points(_list_value(payload, "dual_history"))
        if values:
            is_min = payload.get("objective_sense", "Min") != "Max"
            best_dual = max(values) if is_min else min(values)
    return "N/A" if best_dual is None else f"{best_dual:.6g}"


_ZOOM_MIN_POINTS = 5
_ZOOM_TAIL_FRACTION = 0.2
_ZOOM_MIN_TAIL_POINTS = 3
_ZOOM_TRIGGER_RATIO = 5.0


def _zoom_ylim(dual_hist: list[JsonValue], primal_hist: list[JsonValue]) -> tuple[float, float] | None:
    _, dual_ys = _finite_points(dual_hist)
    _, primal_ys = _finite_points(primal_hist)
    all_ys = dual_ys + primal_ys
    if len(all_ys) < _ZOOM_MIN_POINTS:
        return None
    n_tail = max(_ZOOM_MIN_TAIL_POINTS, round(len(all_ys) * _ZOOM_TAIL_FRACTION))
    tail_dual = dual_ys[-n_tail:] if dual_ys else []
    tail_primal = primal_ys[-n_tail:] if primal_ys else []
    tail_ys = tail_dual + tail_primal
    if not tail_ys:
        return None
    tail_min, tail_max = min(tail_ys), max(tail_ys)
    tail_range = tail_max - tail_min
    full_range = max(all_ys) - min(all_ys)
    if tail_range <= 0 or full_range < _ZOOM_TRIGGER_RATIO * tail_range:
        return None
    pad = max(tail_range * 0.2, abs(tail_max) * 1e-6, 1e-9)
    return tail_min - pad, tail_max + pad


def plot_convergence(result: LrResult, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = result.payload
    dual_hist = _list_value(payload, "dual_history")
    primal_hist = _list_value(payload, "primal_history")
    violation_hist = _list_value(payload, "violation_history")
    is_min = payload.get("objective_sense", "Min") != "Max"

    has_violation = bool(_finite_points(violation_hist)[0])
    zoom_ylim = _zoom_ylim(dual_hist, primal_hist)
    n_rows = 1 + int(has_violation) + int(zoom_ylim is not None)
    if n_rows > 1:
        fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3.5 * n_rows + 1), sharex=True)
        bound_ax = axes[0]
        remaining_axes = list(axes[1:])
    else:
        fig, bound_ax = plt.subplots(figsize=(10, 5))
        remaining_axes = []
    zoom_ax = remaining_axes.pop(0) if zoom_ylim is not None else None
    viol_ax = remaining_axes.pop(0) if has_violation else None

    dual_label = "Lower Bound (Dual)" if is_min else "Upper Bound (Dual)"
    primal_label = "Upper Bound (Primal)" if is_min else "Lower Bound (Primal)"

    all_xs: list[int] = []
    all_ys: list[float] = []
    xs, ys = _finite_points(dual_hist)
    if xs:
        bound_ax.plot(xs, ys, color="#1f5fbf", linewidth=1.4, label=dual_label,
                      **_marker_kwargs(len(xs)))
        all_xs += xs
        all_ys += ys

    xs, ys = _finite_points(primal_hist)
    if xs:
        bound_ax.plot(xs, ys, color="#c0392b", linewidth=1.4, label=primal_label,
                      **_marker_kwargs(len(xs)))
        all_xs += xs
        all_ys += ys

    if zoom_ax is not None:
        xs, ys = _finite_points(dual_hist)
        if xs:
            zoom_ax.plot(xs, ys, color="#1f5fbf", linewidth=1.4, label=dual_label,
                        **_marker_kwargs(len(xs)))
        xs, ys = _finite_points(primal_hist)
        if xs:
            zoom_ax.plot(xs, ys, color="#c0392b", linewidth=1.4, label=primal_label,
                        **_marker_kwargs(len(xs)))
        zoom_ax.set_ylim(*zoom_ylim)
        zoom_ax.set_ylabel("Objective Value")
        zoom_ax.set_title("Converged region (y-axis cropped to the tail)", fontsize=9)
        zoom_ax.grid(True, alpha=0.3)
        zoom_ax.legend(loc="best", fontsize=8)

    bound_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if all_xs and min(all_xs) == max(all_xs):
        bound_ax.set_xlim(min(all_xs) - 1, max(all_xs) + 1)

    subproblem_times = _list_value(payload, "subproblem_time_history")
    marker_color = "#e07b39"
    legend_shown = False
    for idx in (0, 1):
        if idx >= len(subproblem_times) or idx >= len(dual_hist):
            break
        t = _finite(subproblem_times[idx])
        y = _finite(dual_hist[idx])
        if t is None or y is None:
            continue
        x = idx + 1
        label = "Subproblem Solve Time (s)" if not legend_shown else None
        legend_shown = True
        bound_ax.scatter([x], [y], color=marker_color, zorder=5, s=45, marker="D", label=label)
        _annotate_avoiding_edges(bound_ax, x, y, f"{t:.2f}s", xs_range=all_xs, ys_range=all_ys,
                                 color=marker_color)

    final_recovery = payload.get("bundle")
    final_recovery = final_recovery.get("final_primal_recovery") if isinstance(final_recovery, dict) else None
    if isinstance(final_recovery, dict) and final_recovery.get("is_feasible"):
        idx = final_recovery.get("iteration_index")
        obj = _finite(final_recovery.get("objective_value"))
        recovery_label = {
            "agent_generated": "Primal Recovery (llm)",
            "feasibility_jump": "Primal Recovery (FJ)",
        }.get(str(final_recovery.get("method")), "Primal Recovery")
        if isinstance(idx, int) and obj is not None:
            x = idx + 1
            for ax in (a for a in (bound_ax, zoom_ax) if a is not None):
                ax.scatter([x], [obj], color="#2e8b57", zorder=6, s=110, marker="*",
                           label=recovery_label)
                _annotate_avoiding_edges(ax, x, obj, f"{obj:.6g}", xs_range=all_xs, ys_range=all_ys,
                                         color="#2e8b57")

    bound_ax.margins(x=0.08, y=0.12)

    bound_ax.set_ylabel("Objective Value")
    bound_ax.set_title(
        f"{result.label}  |  best dual: {_best_dual_label(payload)}  |  gap: {_gap_label(payload)}"
    )
    bound_ax.grid(True, alpha=0.3)
    bound_ax.legend(loc="best")

    if viol_ax is not None:
        xs, ys = _finite_points(violation_hist)
        viol_ax.plot(xs, ys, color="#4b5563", linewidth=1.2, label="Violation",
                     **_marker_kwargs(len(xs)))
        viol_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        viol_ax.set_ylabel("Violation")
        viol_ax.grid(True, alpha=0.3)
        viol_ax.legend(loc="best")

    (viol_ax or zoom_ax or bound_ax).set_xlabel("Iteration")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _metric(payload: JsonObject, key: str) -> float | None:
    return _finite(payload.get(key))


def _nested_metric(payload: JsonObject, parent: str, key: str) -> float | None:
    value = payload.get(parent)
    if not isinstance(value, dict):
        return None
    return _finite(value.get(key))


def plot_score_summary(results: list[LrResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [result.label for result in results]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    panels = [
        ("Best dual", [_metric(result.payload, "best_dual_value") for result in results]),
        (
            "Gap (%)",
            [None if (gap := _metric(result.payload, "gap")) is None else gap * 100.0 for result in results],
        ),
        ("Wall time (sec)", [_metric(result.payload, "wall_time_sec") for result in results]),
        (
            "Detected blocks",
            [_nested_metric(result.payload, "decomposition_info", "n_blocks") for result in results],
        ),
    ]

    for ax, (title, values) in zip(axes.flat, panels):
        xs = list(range(len(labels)))
        bar_values = [0.0 if value is None else value for value in values]
        ax.bar(xs, bar_values, color="#1f5fbf", alpha=0.82)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
        for x, value in zip(xs, values):
            text = "N/A" if value is None else f"{value:.4g}"
            ax.text(x, 0.0 if value is None else value, text, ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_combined_history(results: list[LrResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for result in results:
        xs, ys = _finite_points(_list_value(result.payload, "dual_history"))
        if xs:
            ax.plot(xs, ys, linewidth=1.4, label=result.label)
    ax.set_title("Dual Bound Comparison")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Dual Bound")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _marker_kwargs(n_points: int) -> dict[str, object]:
    return {"marker": "o", "markersize": 4} if n_points < 5 else {}


def _annotate_avoiding_edges(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    xs_range: list[float],
    ys_range: list[float],
    color: str,
    fontsize: int = 8,
) -> None:
    def _side(value: float, values: list[float]) -> int:
        combined = values + [value]
        lo, hi = min(combined), max(combined)
        if hi == lo:
            return 1
        return -1 if (value - lo) / (hi - lo) > 0.5 else 1

    dx = 8 * _side(x, xs_range)
    dy = 8 * _side(y, ys_range)
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=fontsize,
        color=color,
        ha="left" if dx > 0 else "right",
        va="bottom" if dy > 0 else "top",
    )


def _finite_points_at(times: list[JsonValue], values: list[JsonValue]) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for t_raw, v_raw in zip(times, values):
        t = _finite(t_raw)
        v = _finite(v_raw)
        if t is not None and v is not None and abs(v) < 1.0e15:
            xs.append(t)
            ys.append(v)
    return xs, ys


def plot_time_convergence(results: list[LrResult], out_path: Path) -> None:
    plotted = [r for r in results if _list_value(r.payload, "iter_time_history")]
    if not plotted:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    all_ys: list[float] = []
    for idx, result in enumerate(plotted):
        color = color_cycle[idx % len(color_cycle)]
        times = _list_value(result.payload, "iter_time_history")
        xs, ys = _finite_points_at(times, _list_value(result.payload, "dual_history"))
        if xs:
            ax.plot(xs, ys, color=color, linewidth=1.4, label=f"{result.label} (dual)",
                    **_marker_kwargs(len(xs)))
            all_ys.extend(ys)
        xs, ys = _finite_points_at(times, _list_value(result.payload, "primal_history"))
        if xs:
            ax.plot(xs, ys, color=color, linewidth=1.4, linestyle="--",
                    label=f"{result.label} (primal)", **_marker_kwargs(len(xs)))
            all_ys.extend(ys)

    if len(all_ys) >= 10:
        ys_sorted = sorted(all_ys)
        lo = ys_sorted[max(0, int(0.02 * len(ys_sorted)))]
        hi = ys_sorted[-1]
        if hi > lo and ys_sorted[0] < lo - 0.5 * (hi - lo):
            pad = 0.05 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)

    ax.set_title("Convergence over Time")
    ax.set_xlabel("Elapsed Time (sec)")
    ax.set_ylabel("Objective Value")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_summary(results: list[LrResult], out_path: Path) -> None:
    rows = [
        "label,path,best_dual,best_primal,gap,last_violation,iters,wall_time_sec,is_decomposed,n_blocks,n_unique_blocks"
    ]
    for result in results:
        d = result.payload.get("decomposition_info")
        decomp = d if isinstance(d, dict) else {}
        rows.append(
            ",".join(
                [
                    result.label,
                    str(result.path),
                    str(result.payload.get("best_dual_value", "")),
                    str(result.payload.get("best_primal_value", "")),
                    str(result.payload.get("gap", "")),
                    str(result.payload.get("last_violation", "")),
                    str(result.payload.get("iters", "")),
                    str(result.payload.get("wall_time_sec", "")),
                    str(decomp.get("is_decomposed", "")),
                    str(decomp.get("n_blocks", "")),
                    str(decomp.get("n_unique_blocks", "")),
                ]
            )
        )
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python3 relaxation_design/autolr/core/plots/plot_lr.py <experiment_dir_or_result_json> [...]", file=sys.stderr)
        return 2

    inputs = [Path(arg).resolve() for arg in argv[1:]]
    base_dir = inputs[0] if inputs[0].is_dir() else inputs[0].parent
    out_dir = base_dir / "plots_lr"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = _load_lr_results(inputs)
    for result in results:
        plot_convergence(result, out_dir / f"{result.label}_convergence.png")
    if results:
        plot_combined_history(results, out_dir / "dual_history_comparison.png")
        plot_time_convergence(results, out_dir / "time_convergence_comparison.png")
        plot_score_summary(results, out_dir / "score_summary.png")
        write_summary(results, out_dir / "summary.csv")

    print(f"wrote {len(results)} LR result plot set(s) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
