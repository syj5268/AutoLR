from __future__ import annotations

import bisect
import json
import os
import random
import sys
import tempfile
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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


def _read_json(path: Path) -> JsonObject:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return raw


def _points(value: JsonValue | None) -> list[tuple[int, int]]:
    if not isinstance(value, list):
        return []
    points: list[tuple[int, int]] = []
    for item in value:
        if (
            isinstance(item, list)
            and len(item) == 2
            and isinstance(item[0], int)
            and isinstance(item[1], int)
        ):
            points.append((item[0], item[1]))
    return points


def _ranges(value: JsonValue | None) -> list[tuple[int, int]]:
    if not isinstance(value, list):
        return []
    ranges: list[tuple[int, int]] = []
    for item in value:
        if (
            isinstance(item, list)
            and len(item) == 2
            and isinstance(item[0], int)
            and isinstance(item[1], int)
        ):
            ranges.append((item[0], item[1]))
    return ranges


MAX_PLOT_POINTS = 300_000

MAX_HIGHLIGHTED_BLOCKS = 50


def plot_incidence(
    data: JsonObject,
    out_path: Path,
    title: str | None,
    *,
    figsize: tuple[float, float] | None = None,
    legend: bool = True,
    dpi: int = 150,
    marker_scale: float = 1.0,
    marker_alpha: float = 1.0,
    marker_color: str = "#0a1f44",
) -> None:
    points = _points(data.get("points"))
    if not points:
        return
    n_total_points = len(points)
    downsampled = n_total_points > MAX_PLOT_POINTS
    if downsampled:
        points = random.Random(0).sample(points, MAX_PLOT_POINTS)
    n_rows = int(data.get("n_constraints", 0) or 0)
    n_cols = int(data.get("n_variables", 0) or 0)
    linking_rows = data.get("linking_rows")
    n_linking = len(linking_rows) if isinstance(linking_rows, list) else 0
    block_var_ranges = _ranges(data.get("block_var_ranges"))
    block_row_ranges = _ranges(data.get("block_row_ranges"))
    orphaned_col_range = _ranges([data.get("orphaned_col_range")])

    if figsize is None:
        figsize = (max(7.0, min(16.0, n_cols / 70.0)), max(5.0, min(12.0, n_rows / 40.0)))
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    palette = [
        "#3a7fc1",
        "#e07b39",
        "#4caf72",
        "#9b59b6",
        "#e74c3c",
        "#1abc9c",
        "#f39c12",
        "#2980b9",
        "#8e44ad",
        "#27ae60",
    ]

    rows = [row - 1 for row, _ in points]
    cols = [col - 1 for _, col in points]

    if n_linking > 0:
        ax.add_patch(
            mpatches.Rectangle(
                (-0.5, -0.5), n_cols, n_linking, facecolor=palette[0], alpha=0.55, zorder=1
            )
        )
        link_x = [col for row, col in zip(rows, cols) if row < n_linking]
        link_y = [row for row in rows if row < n_linking]
        ax.scatter(link_x, link_y, s=1.5 * marker_scale, c=marker_color, alpha=marker_alpha, linewidths=0, rasterized=True, zorder=3)

    highlighted_idx = sorted(
        range(len(block_row_ranges)),
        key=lambda i: block_row_ranges[i][1] - block_row_ranges[i][0],
        reverse=True,
    )[:MAX_HIGHLIGHTED_BLOCKS]
    highlighted = set(highlighted_idx)

    block_starts = [r[0] for r in block_row_ranges]
    points_by_block: dict[int, tuple[list[int], list[int]]] = {}
    if highlighted and block_starts:
        for row0, col0, (row1, col1) in zip(rows, cols, points):
            if row1 <= n_linking:
                continue
            i = bisect.bisect_right(block_starts, row1) - 1
            if i not in highlighted:
                continue
            row_start, row_end = block_row_ranges[i]
            col_start, col_end = block_var_ranges[i]
            if row_start <= row1 <= row_end and col_start <= col1 <= col_end:
                bucket = points_by_block.setdefault(i, ([], []))
                bucket[0].append(col0)
                bucket[1].append(row0)

    for idx in sorted(highlighted_idx):
        col_start, col_end = block_var_ranges[idx]
        row_start, row_end = block_row_ranges[idx]
        color = palette[(idx + 1) % len(palette)]
        ax.add_patch(
            mpatches.Rectangle(
                (col_start - 1.5, row_start - 1.5),
                col_end - col_start + 1,
                row_end - row_start + 1,
                facecolor=color,
                edgecolor=color,
                linewidth=0.5,
                alpha=0.40,
                zorder=1,
            )
        )
        block_x, block_y = points_by_block.get(idx, ([], []))
        if block_x:
            ax.scatter(block_x, block_y, s=1.5 * marker_scale, c=marker_color, alpha=marker_alpha, linewidths=0, rasterized=True, zorder=3)

    if orphaned_col_range:
        col_start, col_end = orphaned_col_range[0]
        ax.add_patch(
            mpatches.Rectangle(
                (col_start - 1.5, n_linking - 0.5),
                col_end - col_start + 1,
                n_rows - n_linking,
                facecolor="#aaaaaa",
                edgecolor="none",
                alpha=0.30,
                zorder=1,
            )
        )

    ax.scatter(cols, rows, s=0.7 * marker_scale, c="#555555", alpha=marker_alpha, linewidths=0, rasterized=True, zorder=2)
    ax.set_xlim(-1, n_cols)
    ax.set_ylim(n_rows, -1)
    ax.set_xlabel("Variables", fontsize=9)
    ax.set_ylabel("Constraints", fontsize=9)
    if title:
        subtitle = f"{n_rows} constraints x {n_cols} variables"
        if downsampled:
            subtitle += f" ({MAX_PLOT_POINTS:,} of {n_total_points:,} nonzeros shown)"
        ax.set_title(f"{title}\n{subtitle}", fontsize=9)
    ax.tick_params(labelsize=7)

    legend_patches = []
    if n_linking > 0:
        legend_patches.append(
            mpatches.Patch(facecolor=palette[0], alpha=0.7, label=f"Relaxed rows ({n_linking})")
        )
    for idx in sorted(highlighted_idx)[:5]:
        legend_patches.append(
            mpatches.Patch(facecolor=palette[(idx + 1) % len(palette)], alpha=0.7, label=f"Block {idx + 1}")
        )
    if len(block_var_ranges) > 5:
        legend_patches.append(
            mpatches.Patch(facecolor="grey", alpha=0.5, label=f"... +{len(block_var_ranges) - 5} blocks")
        )
    if legend and legend_patches:
        ax.legend(handles=legend_patches, fontsize=7, loc="lower left", framealpha=0.85)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _load_incidence_files(inputs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for input_path in inputs:
        if input_path.is_dir():
            paths.extend(sorted(input_path.glob("*incidence*.json")))
        elif input_path.is_file() and "incidence" in input_path.stem:
            paths.append(input_path)
    return paths


def plot_incidence_files(inputs: list[Path], out_dir: Path) -> list[Path]:
    saved: list[Path] = []
    for path in _load_incidence_files(inputs):
        payload = _read_json(path)
        incidence_plots = payload.get("incidence_plots")
        if not isinstance(incidence_plots, dict):
            continue
        no_metric_choice = payload.get("metric") is None
        for candidate_id, raw_data in incidence_plots.items():
            if not isinstance(candidate_id, str) or not isinstance(raw_data, dict):
                continue
            out_path = (
                out_dir / f"{path.stem}.png"
                if no_metric_choice
                else out_dir / f"{path.stem}_{candidate_id}_incidence.png"
            )
            plot_incidence(raw_data, out_path, title=f"{path.stem} [{candidate_id}]")
            saved.append(out_path)
    return saved


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python3 relaxation_design/autolr/core/plots/plot_structure_detection.py <experiment_dir_or_incidence_json> [...]", file=sys.stderr)
        return 2

    inputs = [Path(arg).resolve() for arg in argv[1:]]
    base_dir = inputs[0] if inputs[0].is_dir() else inputs[0].parent
    out_dir = base_dir / "plots_structure_detection"
    out_dir.mkdir(parents=True, exist_ok=True)
    incidence_paths = plot_incidence_files(inputs, out_dir)
    print(f"wrote {len(incidence_paths)} structure-detection plot(s) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
