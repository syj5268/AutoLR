"""Best-so-far Dual AUC of the four Phase 1 policies (paper, Fig. "Best Dual AUC
found so far").  Also the shared reader of Phase 1 run states: a failed trial
scores 0 (``extract_trial_scores``), and ``expert_cache_query`` gives the cache
key under which a fixed relaxation is measured beside a study.

"Best so far" is over the candidates of a search run: after each trial (one
evaluated candidate), the highest Dual AUC among the trials so far.  The Dual
AUC of a trial is the score its LR run received
(``autolr.core.metrics.compute_dual_auc``, defined in docs/outputs.md), which
integrates the best bound found so far within the LR run.

An *instance key* names one plotted instance: ``<id>__<level>__<npz-stem>``,
e.g. ``P01__medium__P01_75_90_0.90_1`` (on the command line the benchmark part may also be the
benchmark's folder name).  Runs are found as
``<results-root>/<policy tag>_<key>_r<r>``, the policy tags being
``p1_random_random`` (Random–Random), ``p2_random_bo`` (Random–BO),
``p3_llm_bo`` (LLM–BO) and ``p4_llm_llm`` (LLM–LLM), or, when the runs of
several machines were copied into one results directory with a subdirectory
per machine, ``<results-root>/<machine>/<policy tag>_<key>_r<r>``.

When the states were produced on another machine, the absolute paths they
record (the structure-detection directory, the evaluation-cache directory)
do not exist here.  ``--path-map REMOTE=LOCAL`` (or a ``_hub_meta.json`` file in
a machine's subdirectory, see ``hub_path_map``) redirects them to local copies;
``--cache-root`` names an evaluation cache directly.

    python experiments/relaxation_design/dual_auc_best_so_far.py --key P01__medium__P01_75_90_0.90_1
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ArmSpec:
    key: str
    run_prefix: str
    label: str
    color: str
    marker: str


@dataclass(frozen=True)
class AggregateSeries:
    mean: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray


ARM_SPECS = (
    ArmSpec(
        "random_random",
        "p1_random_random",
        "Random init + Random search",
        "#4C78A8",
        "o",
    ),
    ArmSpec(
        "random_bo",
        "p2_random_bo",
        "Random init + Tanimoto BO",
        "#F58518",
        "s",
    ),
    ArmSpec(
        "llm_bo",
        "p3_llm_bo",
        "LLM init + Tanimoto BO",
        "#54A24B",
        "^",
    ),
    ArmSpec(
        "llm_llm",
        "p4_llm_llm",
        "LLM init + LLM search",
        "#E45756",
        "D",
    ),
)


KEY_SEPARATOR = "__"

_REPO = Path(__file__).resolve().parents[2]

DEFAULT_STUDY = "phase1"

HUB_META_FILENAME = "_hub_meta.json"


def paper_id_of(instance_key: str) -> str:
    return instance_key.split(KEY_SEPARATOR, 1)[0]


def state_instance_id(state: Mapping[str, object], instance_key: str) -> str:
    instances = state.get("instances")
    if not isinstance(instances, Mapping):
        return instance_key
    if instance_key in instances:
        return instance_key
    paper_id = paper_id_of(instance_key)
    if paper_id in instances:
        return paper_id
    if len(instances) == 1:
        return str(next(iter(instances)))
    return instance_key


def load_state(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read experiment state: {path}") from error
    if not isinstance(state, dict):
        raise ValueError(f"state root must be an object: {path}")
    if state.get("status") != "completed":
        raise ValueError(f"state is not completed: {path}")
    return state


def best_so_far(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("scores must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must contain only finite values")
    return np.maximum.accumulate(values)


def aggregate_repetitions(
    repetitions: Sequence[Sequence[float]],
) -> AggregateSeries:
    try:
        values = np.asarray(repetitions, dtype=float)
    except ValueError as error:
        raise ValueError("exactly three equal-length repetitions are required") from error
    if values.ndim != 2 or values.shape[0] != 3 or values.shape[1] == 0:
        raise ValueError("exactly three equal-length repetitions are required")
    if not np.all(np.isfinite(values)):
        raise ValueError("repetition scores must contain only finite values")
    return AggregateSeries(
        mean=values.mean(axis=0),
        minimum=values.min(axis=0),
        maximum=values.max(axis=0),
    )


def extract_trial_scores(
    state: Mapping[str, object], paper_id: str
) -> list[float]:
    instances = state.get("instances")
    instance = instances.get(paper_id) if isinstance(instances, Mapping) else None
    if not isinstance(instance, Mapping):
        raise ValueError(f"paper {paper_id} is missing from experiment state")
    candidates = instance.get("candidates")
    order = instance.get("candidate_order")
    if not isinstance(candidates, Mapping) or not isinstance(order, list) or not order:
        raise ValueError(f"instance {paper_id} has no ordered candidates")

    scores: list[float] = []
    for raw_candidate_id in order:
        candidate_id = str(raw_candidate_id)
        candidate = candidates.get(candidate_id)
        evaluation = candidate.get("evaluation") if isinstance(candidate, Mapping) else None
        summary = evaluation.get("summary") if isinstance(evaluation, Mapping) else None
        if not isinstance(summary, Mapping) or "score" not in summary:
            raise ValueError(
                f"candidate {candidate_id} for paper {paper_id} has no numeric score"
            )
        score = summary["score"]
        if score is None:
            scores.append(0.0)
            continue
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            raise ValueError(
                f"candidate {candidate_id} for paper {paper_id} has no numeric score"
            )
        scores.append(float(score))
    return scores


def _latest_completed_attempt(run_dir: Path) -> tuple[Path, str] | None:
    attempts = sorted(run_dir.glob("attempt_*/experiment_state.json"), reverse=True)
    for path in attempts:
        try:
            with path.open(encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot read experiment state: {path}") from error
        if isinstance(state, Mapping) and state.get("status") == "completed":
            return path, str(state.get("finished_at") or "")
    return None


def discover_state_paths(
    results_root: Path,
    arm: ArmSpec,
    paper_id: str,
    repetitions: Sequence[int] = (1, 2, 3),
) -> list[Path]:
    paths: list[Path] = []
    for repetition in repetitions:
        run_name = f"{arm.run_prefix}_{paper_id}_r{repetition}"
        completed = _latest_completed_attempt(results_root / run_name)
        if completed is None:
            found = [
                hit
                for run_dir in sorted(results_root.glob(f"*/{run_name}"))
                if run_dir.is_dir()
                for hit in [_latest_completed_attempt(run_dir)]
                if hit is not None
            ]
            if found:
                completed = max(found, key=lambda hit: hit[1])
        if completed is None:
            raise FileNotFoundError(
                f"no completed {arm.run_prefix} run of instance {paper_id}, "
                f"replicate r{repetition}, under {results_root}"
            )
        paths.append(completed[0])
    return paths


def hub_path_map(state_path: Path) -> dict[str, Path]:
    for parent in state_path.parents:
        meta_path = parent / HUB_META_FILENAME
        if meta_path.is_file():
            try:
                with meta_path.open(encoding="utf-8") as handle:
                    meta = json.load(handle)
            except (OSError, json.JSONDecodeError):
                return {}
            remote = meta.get("remote_repo") if isinstance(meta, Mapping) else None
            if isinstance(remote, str) and remote:
                return {remote: parent / str(meta.get("mirror_dir") or "_repo")}
            return {}
    return {}


def remap_path(path: str | Path, path_map: Mapping[str, Path] | None) -> list[Path]:
    original = Path(os.path.normpath(str(path)))
    candidates: list[Path] = []
    for prefix, local_root in sorted(
        (path_map or {}).items(), key=lambda item: -len(item[0])
    ):
        prefix_path = Path(os.path.normpath(prefix))
        try:
            relative = original.relative_to(prefix_path)
        except ValueError:
            continue
        candidates.append(Path(local_root) / relative)
    candidates.append(original)
    return candidates


def _cache_dirs(
    config: Mapping[str, Any],
    path_map: Mapping[str, Path] | None,
    cache_root: Path | None,
) -> list[Path | None]:
    dirs: list[Path | None] = []
    if cache_root is not None:
        dirs.append(Path(cache_root))
    settings = config.get("evaluation_cache")
    raw = settings.get("dir") if isinstance(settings, Mapping) else None
    raw = str(raw or "../results/relaxation_design/eval_cache")
    for remote_repo, local_root in (path_map or {}).items():
        remote_dir = (
            Path(raw)
            if Path(raw).is_absolute()
            else Path(remote_repo) / "relaxation_design" / raw
        )
        for candidate in remap_path(remote_dir, {remote_repo: local_root})[:-1]:
            dirs.append(candidate)
    dirs.append(None)
    return dirs


def _mapping(value: object, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def expert_labels_path(
    state: Mapping[str, object],
    paper_id: str,
    path_map: Mapping[str, Path] | None = None,
) -> Path:
    instances = _mapping(state.get("instances"), name="instances")
    instance = _mapping(instances.get(paper_id), name=f"paper {paper_id}")
    structure_dir = instance.get("structure_detection_dir")
    if not isinstance(structure_dir, str) or not structure_dir:
        raise ValueError(f"instance {paper_id} has no structure detection directory")
    candidates = remap_path(Path(structure_dir) / "labels_expert.json", path_map)
    return next((path for path in candidates if path.is_file()), candidates[-1])


def expert_indices(labels_path: Path) -> list[int]:
    try:
        with labels_path.open(encoding="utf-8") as handle:
            labels = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read expert labels: {labels_path}") from error
    label_candidates = labels.get("candidates") if isinstance(labels, Mapping) else None
    if not isinstance(label_candidates, list) or not label_candidates:
        raise ValueError(f"expert labels contain no candidates: {labels_path}")
    expert = next(
        (
            candidate
            for candidate in label_candidates
            if isinstance(candidate, Mapping)
            and candidate.get("selected_by_method") is True
        ),
        label_candidates[0],
    )
    if not isinstance(expert, Mapping):
        raise ValueError(f"expert labels contain an invalid candidate: {labels_path}")
    raw_indices = expert.get("constraint_indices_1idx")
    if not isinstance(raw_indices, list) or not raw_indices:
        raw_indices = expert.get("constraint_indices")
    if not isinstance(raw_indices, list) or not raw_indices:
        raise ValueError(f"expert labels contain no constraint indices: {labels_path}")
    try:
        indices = [int(value) for value in raw_indices if not isinstance(value, bool)]
    except (TypeError, ValueError) as error:
        raise ValueError(f"expert labels contain invalid constraint indices: {labels_path}") from error
    if len(indices) != len(raw_indices):
        raise ValueError(f"expert labels contain invalid constraint indices: {labels_path}")
    return indices


def expert_cache_query(
    state: Mapping[str, object],
) -> tuple[float, list[dict[str, Any]]]:
    config = _mapping(state.get("config"), name="config")
    budget_config = _mapping(config.get("budget"), name="config.budget")
    budget = budget_config.get("stage1_trial_sec")
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or float(budget) <= 0
    ):
        raise ValueError("config.budget.stage1_trial_sec must be positive")
    stage1 = _mapping(config.get("stage1"), name="config.stage1")
    raw_configs = stage1.get("configs")
    if not isinstance(raw_configs, list) or not raw_configs:
        raise ValueError("config.stage1.configs must be a non-empty list")
    configs = [dict(_mapping(item, name="stage1 config")) for item in raw_configs]
    return float(budget), configs


def resolve_expert_score(
    state: Mapping[str, object],
    paper_id: str,
    *,
    path_map: Mapping[str, Path] | None = None,
    cache_root: Path | None = None,
) -> float:
    instances = _mapping(state.get("instances"), name="instances")
    instance = _mapping(instances.get(paper_id), name=f"paper {paper_id}")
    indices = expert_indices(expert_labels_path(state, paper_id, path_map))
    budget, configs = expert_cache_query(state)
    config = _mapping(state.get("config"), name="config")

    from relaxation_design.autolr.core.eval_cache import EvaluationCache
    from relaxation_design.autolr.core.evaluation import summarise_runs

    runs = None
    for cache_dir in _cache_dirs(config, path_map, cache_root):
        cache_config = dict(config)
        if cache_dir is not None:
            cache_config["evaluation_cache"] = {
                **dict(config.get("evaluation_cache") or {}),
                "enabled": True,
                "dir": str(Path(cache_dir).resolve()),
            }
        cache = EvaluationCache(cache_config)
        runs = cache.get_runs(dict(instance), indices, budget, configs)
        if runs is not None:
            break
    if runs is None:
        raise ValueError(
            f"expert evaluation cache is missing for paper {paper_id} at {float(budget):g}s"
        )
    summary = summarise_runs(runs)
    score = summary.get("score")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
    ):
        raise ValueError(f"expert evaluation cache has no numeric score for paper {paper_id}")
    return float(score)


def expert_unavailable_reason(error: Exception) -> str:
    message = str(error)
    if "expert labels" in message:
        return "no expert labels"
    if "is missing for paper" in message:
        return "not measured"
    if "no numeric score" in message:
        return "measurement failed"
    return "unavailable"


def render_comparison(
    aggregates: Mapping[str, AggregateSeries],
    expert_score: float | None,
    paper_id: str,
    initialization_trials: int = 3,
    expert_note: str | None = None,
    *,
    show_expert: bool = True,
    title: str | None = None,
    expert_label: str = "Expert knowledge",
):
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "autolr_phase1_matplotlib"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if expert_score is not None and (
        isinstance(expert_score, bool)
        or not isinstance(expert_score, (int, float))
        or not math.isfinite(float(expert_score))
    ):
        raise ValueError("expert score must be finite and numeric")

    trial_count: int | None = None
    for arm in ARM_SPECS:
        series = aggregates.get(arm.key)
        if series is None:
            raise ValueError(f"missing aggregate for arm {arm.key}")
        lengths = {len(series.mean), len(series.minimum), len(series.maximum)}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
            raise ValueError(f"arm {arm.key} has inconsistent aggregate lengths")
        current_count = len(series.mean)
        if trial_count is None:
            trial_count = current_count
        elif current_count != trial_count:
            raise ValueError("all arms must have the same trial count")
    if trial_count is None:
        raise ValueError("no arm aggregates were provided")
    if initialization_trials < 1 or initialization_trials >= trial_count:
        raise ValueError("initialization trials must split the plotted trials")

    trials = np.arange(1, trial_count + 1)
    figure, axis = plt.subplots(figsize=(10, 6))
    for arm in ARM_SPECS:
        series = aggregates[arm.key]
        axis.fill_between(
            trials,
            series.minimum,
            series.maximum,
            color=arm.color,
            alpha=0.14,
            linewidth=0,
        )
        axis.plot(
            trials,
            series.mean,
            color=arm.color,
            marker=arm.marker,
            linewidth=2.2,
            markersize=5,
            label=arm.label,
        )

    if show_expert and expert_score is not None:
        axis.axhline(
            float(expert_score),
            color="0.18",
            linestyle="--",
            linewidth=1.7,
            label=f"{expert_label} ({float(expert_score):.3f})",
        )
    elif show_expert:
        axis.plot([], [], linestyle="none", label=f"{expert_label}: {expert_note or 'unavailable'}")
    axis.axvline(
        initialization_trials + 0.5,
        color="0.62",
        linestyle=":",
        linewidth=1.2,
    )
    axis.set_title(title or f"Phase 1 — Instance {paper_id}")
    axis.set_xlabel("Trial")
    axis.set_ylabel("Best-so-far Dual AUC score")
    axis.set_xticks(trials)
    axis.set_xlim(0.7, trial_count + 0.3)
    axis.set_ylim(0.0, 1.0)
    axis.grid(True, which="major", color="0.9", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["right", "top"]].set_visible(False)
    axis.legend(loc="lower right", frameon=True, fontsize=9)
    figure.tight_layout()
    return figure


def load_arm_traces(
    instance_key: str,
    results_root: Path = Path("results/relaxation_design/phase1"),
) -> tuple[dict[str, list[np.ndarray]], dict[str, Any], Path]:
    traces: dict[str, list[np.ndarray]] = {}
    first_state: dict[str, Any] | None = None
    first_path: Path | None = None
    for arm in ARM_SPECS:
        repetition_traces: list[np.ndarray] = []
        for state_path in discover_state_paths(results_root, arm, instance_key):
            state = load_state(state_path)
            if first_state is None:
                first_state, first_path = state, state_path
            trace = best_so_far(
                extract_trial_scores(state, state_instance_id(state, instance_key))
            )
            repetition_traces.append(trace)
        traces[arm.key] = repetition_traces
    if first_state is None or first_path is None:
        raise ValueError(f"no completed states found for instance {instance_key}")
    trial_count = max(len(trace) for reps in traces.values() for trace in reps)
    for reps in traces.values():
        reps[:] = [
            np.concatenate([trace, np.full(trial_count - len(trace), trace[-1])])
            for trace in reps
        ]
    return traces, first_state, first_path


@dataclass(frozen=True)
class PlotResult:
    png_path: Path
    pdf_path: Path
    expert_score: float | None
    aggregates: Mapping[str, AggregateSeries]
    expert_note: str | None = None


def generate_dual_auc_best_so_far_plot(
    paper_id: str,
    results_root: Path = Path("results/relaxation_design/phase1"),
    output_root: Path = Path("experiments/plot/results"),
    *,
    path_map: Mapping[str, Path] | None = None,
    cache_root: Path | None = None,
) -> tuple[Path, Path]:
    result = generate_plot_result(
        paper_id,
        results_root,
        output_root,
        path_map=path_map,
        cache_root=cache_root,
    )
    return result.png_path, result.pdf_path


def generate_plot_result(
    paper_id: str,
    results_root: Path = Path("results/relaxation_design/phase1"),
    output_root: Path = Path("experiments/plot/results"),
    *,
    path_map: Mapping[str, Path] | None = None,
    cache_root: Path | None = None,
    study: str | None = None,
) -> PlotResult:
    traces, first_state, first_path = load_arm_traces(paper_id, results_root)
    aggregates = {
        key: aggregate_repetitions(repetitions) for key, repetitions in traces.items()
    }
    expert_note = None
    try:
        expert_score: float | None = expert_score_for(
            first_state, first_path, paper_id, path_map=path_map, cache_root=cache_root
        )
    except ValueError as error:
        expert_score, expert_note = None, expert_unavailable_reason(error)
    figure = render_comparison(
        aggregates,
        expert_score,
        paper_id,
        initialization_trials=3,
        expert_note=expert_note,
    )

    output_dir = output_root / (study or DEFAULT_STUDY) / paper_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = f"dual_auc_best_so_far_{paper_id}"
    png_path = output_dir / f"{output_stem}.png"
    pdf_path = output_dir / f"{output_stem}.pdf"
    try:
        figure.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
        figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)
    return PlotResult(
        png_path,
        pdf_path,
        None if expert_score is None else float(expert_score),
        aggregates,
        expert_note,
    )


def expert_score_for(
    state: Mapping[str, object],
    state_path: Path,
    instance_key: str,
    *,
    path_map: Mapping[str, Path] | None = None,
    cache_root: Path | None = None,
) -> float:
    effective_map = {**hub_path_map(state_path), **dict(path_map or {})}
    instance_id = state_instance_id(state, instance_key)
    if not effective_map and cache_root is None:
        return resolve_expert_score(state, instance_id)
    return resolve_expert_score(
        state, instance_id, path_map=effective_map, cache_root=cache_root
    )


def _path_map_argument(value: str) -> tuple[str, Path]:
    remote, separator, local = value.partition("=")
    if not separator or not remote or not local:
        raise argparse.ArgumentTypeError("expected REMOTE=LOCAL")
    return remote, Path(local)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--key",
        dest="key",
        required=True,
        metavar="KEY",
        help="instance key <benchmark>__<level>__<npz-stem> (benchmark by id or folder name), "
        "e.g. P01__medium__P01_75_90_0.90_1",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=_REPO / "results" / "relaxation_design" / DEFAULT_STUDY,
        help="Phase 1 results directory (default: results/relaxation_design/phase1)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_REPO / "results" / "relaxation_design" / "plots",
        help="figures go to <output-root>/phase1/<key>/ "
        "(default: results/relaxation_design/plots, where plot_all.py puts them)",
    )
    parser.add_argument(
        "--path-map",
        action="append",
        type=_path_map_argument,
        default=[],
        metavar="REMOTE=LOCAL",
        help="redirect recorded paths under REMOTE to LOCAL (repeatable)",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="evaluation cache directory to look the expert score up in first",
    )
    return parser


def _canonical_key(key: str) -> str:
    import sys

    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    from benchmarks.registry import UnknownBenchmarkError, canonical_key, get

    try:
        return canonical_key(key) if KEY_SEPARATOR in key else get(key).id
    except (UnknownBenchmarkError, ValueError) as error:
        raise SystemExit(f"!! --key: {error}") from None


def _with_key_alias(argv: Sequence[str]) -> list[str]:
    out: list[str] = []
    for arg in argv:
        if arg == "--paper-id":
            arg = "--key"
        elif arg.startswith("--paper-id="):
            arg = "--key=" + arg.split("=", 1)[1]
        out.append(arg)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import sys

    args = _parser().parse_args(_with_key_alias(sys.argv[1:] if argv is None else argv))
    try:
        png_path, pdf_path = generate_dual_auc_best_so_far_plot(
            _canonical_key(args.key),
            results_root=args.results_root,
            output_root=args.output_root,
            path_map=dict(args.path_map) or None,
            cache_root=args.cache_root,
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"!! {error}") from None
    print(png_path.resolve())
    print(pdf_path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
