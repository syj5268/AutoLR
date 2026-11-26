#!/usr/bin/env python3
"""Draw the best-so-far Dual AUC plot for every complete Phase 1 instance.

"Best so far" is over the candidates a search run has evaluated (see
``dual_auc_best_so_far.py``), not over the iterations of one LR run.

An instance is complete when all 12 runs (4 policies x r1-r3) have a completed
state under the results tree. Each plot goes where
``dual_auc_best_so_far.py`` puts it, which is also where the
paper's figures are read from:

    results/relaxation_design/plots/<study>/<key>/dual_auc_best_so_far_<key>.{png,pdf}

plus, unless ``--no-overview``, one grid of them all:

    results/relaxation_design/plots/<study>/overview_dual_auc_best_so_far.png

(``<study>`` is ``phase1`` unless ``PHASE1_STUDY`` names another, as in run_policies.py).

A plot is redrawn only when one of its 12 states has changed since it was
drawn (or with ``--force``); what was drawn is remembered in
``<results-root>/_plots_state.json``.

    experiments/relaxation_design/plot_all.py                    # every complete instance
    experiments/relaxation_design/plot_all.py --only P01,P03     # just these benchmarks
    experiments/relaxation_design/plot_all.py --only P01__medium__P01_75_90_0.90_1   # one instance
    experiments/relaxation_design/plot_all.py --force            # redraw regardless
    experiments/relaxation_design/plot_all.py --results-root <results copied from another machine>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

STUDY = os.environ.get("PHASE1_STUDY") or "phase1"
DEFAULT_RESULTS_ROOT = REPO / "results" / "relaxation_design" / STUDY
DEFAULT_PLOT_ROOT = REPO / "results" / "relaxation_design" / "plots"
OVERVIEW_NAME = "overview_dual_auc_best_so_far.png"
PLOTS_STATE = "_plots_state.json"
COLLECTED_FROM = "_collected_from.json"

RUN_RE = re.compile(r"^(?P<tag>p\d_[a-z]+_[a-z]+)_(?P<key>.+)_r(?P<rep>\d+)$")
ARM_TAGS = ("p1_random_random", "p2_random_bo", "p3_llm_bo", "p4_llm_llm")
REPETITIONS = (1, 2, 3)


def only_filter(raw: str | None):
    from benchmarks.registry import UnknownBenchmarkError, canonical_key, get

    keys: set[str] = set()
    papers: set[str] = set()
    try:
        for part in (p.strip() for p in (raw or "").split(",")):
            if part and "__" in part:
                keys.add(canonical_key(part))
            elif part:
                papers.add(get(part).id)
    except (UnknownBenchmarkError, ValueError) as error:
        raise SystemExit(f"!! --only: {error}") from None
    if not keys and not papers:
        return None
    return lambda key: key in keys or key.split("__", 1)[0] in papers


def completed_states(results_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for state in results_root.glob("p[1-4]_*/attempt_*/experiment_state.json"):
        run_id = state.parent.parent.name
        if not RUN_RE.match(run_id):
            continue
        try:
            if json.loads(state.read_text(encoding="utf-8")).get("status") != "completed":
                continue
        except (OSError, ValueError):
            continue
        previous = out.get(run_id)
        if previous is None or state.parent.name > previous.parent.name:
            out[run_id] = state
    return out


def complete_instances(states: dict[str, Path]) -> dict[str, list[Path]]:
    by_key: dict[str, dict[str, Path]] = {}
    for run_id, path in states.items():
        match = RUN_RE.match(run_id)
        if match:
            by_key.setdefault(match["key"], {})[run_id] = path
    out = {}
    for key, runs in by_key.items():
        wanted = [f"{tag}_{key}_r{rep}" for tag in ARM_TAGS for rep in REPETITIONS]
        if all(run_id in runs for run_id in wanted):
            out[key] = [runs[run_id] for run_id in wanted]
    return dict(sorted(out.items()))


def signature(states: list[Path]) -> list[Any]:
    marks = []
    for path in states:
        try:
            stat = path.stat()
            marks.append([str(path), stat.st_mtime_ns, stat.st_size])
        except OSError:
            marks.append([str(path), None, None])
    return marks


def read_path_map(results_root: Path) -> dict[str, Path]:
    path = results_root / COLLECTED_FROM
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, Path] = {}
    for entry in raw.get("servers") or []:
        remote, local = entry.get("remote_repo"), entry.get("local_repo")
        if remote and local:
            out[str(remote)] = Path(local)
    return out


def draw(key: str, results_root: Path, plot_root: Path,
         path_map: Mapping[str, Path] | None = None) -> dict[str, Any]:
    from experiments.relaxation_design.dual_auc_best_so_far import generate_plot_result

    cache = results_root / "cache"
    result = generate_plot_result(key, results_root=results_root, output_root=plot_root,
                                  path_map=dict(path_map) if path_map else None,
                                  cache_root=cache if cache.is_dir() else None,
                                  study=STUDY)
    return {
        "png": str(result.png_path),
        "pdf": str(result.pdf_path),
        "expert_score": result.expert_score,
        "expert_note": result.expert_note,
        "final_best": {
            arm: {"mean": float(s.mean[-1]), "min": float(s.minimum[-1]), "max": float(s.maximum[-1])}
            for arm, s in result.aggregates.items()
        },
    }


def write_overview(entries: dict[str, dict[str, Any]], out_path: Path) -> Path | None:
    items = [(k, Path(e["png"])) for k, e in sorted(entries.items())
             if e.get("png") and Path(e["png"]).is_file()]
    if not items:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    columns = min(4, len(items))
    rows = math.ceil(len(items) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 2.9 * rows + 0.5), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (key, png) in zip(axes.flat, items):
        with Image.open(png) as image:
            image = image.convert("RGB")
            image.thumbnail((1000, 640))
            axis.imshow(image)
        axis.set_title(key, fontsize=8)
    figure.suptitle(f"Phase 1 — best-so-far Dual AUC, {len(items)} completed instances", fontsize=12)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.png")
    try:
        figure.savefig(tmp, dpi=110, facecolor="white")
        tmp.replace(out_path)
    finally:
        plt.close(figure)
        tmp.unlink(missing_ok=True)
    return out_path


def run(results_root: Path, plot_root: Path, *, force: bool, only, overview: bool) -> int:
    if isinstance(only, (set, frozenset)):
        wanted = set(only)
        only = (lambda key: key in wanted) if wanted else None
    instances = complete_instances(completed_states(results_root))
    path_map = read_path_map(results_root)
    if path_map:
        print(f"[plot] remapping {len(path_map)} collected repository root(s)", flush=True)
    state_path = results_root / PLOTS_STATE
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    plots: dict[str, Any] = state.setdefault("plots", {})
    if only is None:
        for key in [k for k in plots if k not in instances]:
            del plots[key]
    drawn = failed = 0
    for key, states in instances.items():
        if only is not None and not only(key):
            continue
        mark = signature(states)
        previous = plots.get(key)
        expected = plot_root / STUDY / key / f"dual_auc_best_so_far_{key}.png"
        if not force and previous and previous.get("signature") == mark and expected.is_file():
            continue
        try:
            entry = draw(key, results_root, plot_root, path_map)
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f"!! {key}: {type(error).__name__}: {error}", file=sys.stderr)
            traceback.print_exc(limit=2, file=sys.stderr)
            continue
        entry["signature"] = mark
        plots[key] = entry
        drawn += 1
        print(f"[plot] {key} -> {os.path.relpath(entry['png'], REPO)}", flush=True)

    overview_path = None
    if overview and plots:
        overview_path = write_overview(plots, plot_root / STUDY / OVERVIEW_NAME)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_name(f".{state_path.name}.tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(state_path)
    print(f"[plot] {len(instances)} complete instances, {drawn} drawn, {failed} failed"
          + (f", overview {os.path.relpath(overview_path, REPO)}" if overview_path else ""))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--plot-root", type=Path, default=DEFAULT_PLOT_ROOT)
    parser.add_argument("--only", default="",
                        help="comma list of instance keys and/or benchmarks (id or folder name, e.g. P01,P03)")
    parser.add_argument("--force", action="store_true", help="redraw even if unchanged")
    parser.add_argument("--no-overview", dest="overview", action="store_false")
    args = parser.parse_args(argv)
    return run(args.results_root, args.plot_root, force=args.force, only=only_filter(args.only),
               overview=args.overview)


if __name__ == "__main__":
    raise SystemExit(main())
