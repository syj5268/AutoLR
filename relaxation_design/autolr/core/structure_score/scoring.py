from __future__ import annotations

import argparse
from pathlib import Path

from .graph import JsonObject, canonical_border_1idx, load_graph, read_json, write_json
from .layout import build_incidence_plot_data, build_layout
from .metrics import METRIC_SPECS, analyze_border, evaluate_scores


def _extract_candidates(labels_payload: JsonObject) -> list[JsonObject]:
    candidates = labels_payload.get("candidates")
    if isinstance(candidates, list) and candidates:
        return [dict(candidate) for candidate in candidates if isinstance(candidate, dict)]

    experts = labels_payload.get("experts", {})
    if not isinstance(experts, dict):
        return []
    output: list[JsonObject] = []
    for candidate_id, raw in experts.items():
        if isinstance(raw, dict):
            output.append({"id": str(candidate_id), **raw})
    return output


def _candidate_id(candidate: JsonObject, fallback_idx: int) -> str:
    raw = candidate.get("id")
    return str(raw) if raw is not None else f"candidate_{fallback_idx:03d}"


def _lambda_score(labels_payload: JsonObject, override: float | None) -> float:
    if override is not None:
        return override
    metadata = labels_payload.get("metadata")
    if isinstance(metadata, dict) and "lambda_score" in metadata:
        return float(metadata["lambda_score"])
    return 5.0


def _mapping(raw) -> JsonObject:
    return raw if isinstance(raw, dict) else {}


def _rank_key(metric_key: str, evaluation: JsonObject) -> tuple[float, float, int, int, int, int]:
    scores = _mapping(evaluation.get("scores"))
    candidate = _mapping(evaluation.get("candidate"))
    metric = float(scores[metric_key])
    goodness = float(scores["goodness_score"])
    n_blocks = int(scores["n_blocks"])
    n_border = int(candidate["n_border_constraints"])
    largest = int(scores["largest_block_size"])
    decomposable = 1 if bool(scores["is_decomposable"]) else 0
    if metric_key == "rba_score":
        return (-metric, goodness, decomposable, n_blocks, -n_border, -largest)
    return (metric, goodness, decomposable, n_blocks, -n_border, -largest)


def _score_labels(run_dir: Path, labels_path: Path, graph_path: Path, lambda_override: float | None) -> list[JsonObject]:
    graph = load_graph(graph_path)
    labels_payload = read_json(labels_path)
    lambda_score = _lambda_score(labels_payload, lambda_override)
    evaluations: list[JsonObject] = []
    for idx, candidate in enumerate(_extract_candidates(labels_payload), start=1):
        candidate_id = _candidate_id(candidate, idx)
        border_1idx = canonical_border_1idx(candidate.get("constraint_indices_1idx") or candidate.get("constraint_indices"))
        layout = build_layout(graph, border_1idx)
        analysis = analyze_border(graph, border_1idx, lambda_score)
        scores, border_types = evaluate_scores(graph, layout, analysis)
        candidate_payload: JsonObject = {
            **candidate,
            "id": candidate_id,
            "constraint_indices_1idx": analysis.border_1idx,
            "n_border_constraints": len(analysis.border_1idx),
            "goodness_score": analysis.goodness_score,
            "score": analysis.goodness_score,
            "n_blocks": analysis.n_blocks,
            "largest_block_size": analysis.largest_block_size,
            "is_decomposable": analysis.is_decomposable,
            "quality_q": analysis.quality_q,
            "border_quality_p": analysis.border_quality_p,
        }
        evaluations.append(
            {
                "candidate_id": candidate_id,
                "method": str(labels_payload.get("method", labels_path.stem.removeprefix("labels_"))),
                "candidate": candidate_payload,
                "scores": scores,
                "border_constraint_types": border_types,
                "incidence_plot_data": build_incidence_plot_data(graph, layout, candidate_id),
            }
        )

    summary_rows: list[JsonObject] = []
    method_slug = labels_path.stem.removeprefix("labels_")

    light_evaluations = [{k: v for k, v in ev.items() if k != "incidence_plot_data"} for ev in evaluations]
    evaluations_path = run_dir / f"evaluations_{method_slug}.json"
    write_json(
        evaluations_path,
        {
            "labels_json": labels_path.name,
            "graph_json": graph_path.name,
            "evaluations": light_evaluations,
        },
    )

    if len(evaluations) == 1:
        winner = evaluations[0]
        score_path = run_dir / f"score_{method_slug}.json"
        incidence_path = run_dir / f"{method_slug}_incidence.json"
        write_json(
            score_path,
            {
                "labels_json": labels_path.name,
                "graph_json": graph_path.name,
                "winner_id": str(winner["candidate_id"]),
                "evaluations_json": evaluations_path.name,
            },
        )
        write_json(
            incidence_path,
            {
                "labels_json": labels_path.name,
                "graph_json": graph_path.name,
                "incidence_plots": {str(winner["candidate_id"]): winner["incidence_plot_data"]},
            },
        )
        summary_rows.append(
            {
                "method": method_slug,
                "metric": None,
                "metric_slug": None,
                "winner_id": str(winner["candidate_id"]),
                "score": winner["scores"]["goodness_score"],
                "score_json": score_path.name,
                "incidence_json": incidence_path.name,
            }
        )
        return summary_rows

    for metric_key, metric_slug, metric_name in METRIC_SPECS:
        if not evaluations:
            continue
        winner = max(evaluations, key=lambda item: _rank_key(metric_key, item))
        score_path = run_dir / f"score_{method_slug}_{metric_slug}.json"
        incidence_path = run_dir / f"{method_slug}_{metric_slug}_incidence.json"
        write_json(
            score_path,
            {
                "metric": metric_key,
                "metric_slug": metric_slug,
                "metric_name": metric_name,
                "labels_json": labels_path.name,
                "graph_json": graph_path.name,
                "winner_id": str(winner["candidate_id"]),
                "evaluations_json": evaluations_path.name,
            },
        )
        write_json(
            incidence_path,
            {
                "metric": metric_key,
                "labels_json": labels_path.name,
                "graph_json": graph_path.name,
                "incidence_plots": {str(winner["candidate_id"]): winner["incidence_plot_data"]},
            },
        )
        summary_rows.append(
            {
                "method": method_slug,
                "metric": metric_key,
                "metric_slug": metric_slug,
                "winner_id": str(winner["candidate_id"]),
                "score": float(_mapping(winner.get("scores"))[metric_key]),
                "score_json": score_path.name,
                "incidence_json": incidence_path.name,
            }
        )
    return summary_rows


def _labels_files(run_dir: Path) -> list[Path]:
    return sorted(path for path in run_dir.glob("labels_*.json") if path.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score structure-detection candidates in a run directory.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--graph-path", type=Path, default=None)
    parser.add_argument("--lambda-score", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    graph_path = args.graph_path.expanduser().resolve() if args.graph_path else run_dir / "graphs.json"
    if not graph_path.is_file():
        raise FileNotFoundError(f"Graph JSON not found: {graph_path}")
    labels_paths = _labels_files(run_dir)
    if not labels_paths:
        raise FileNotFoundError(f"No labels_*.json files found under {run_dir}")

    summary: list[JsonObject] = []
    for labels_path in labels_paths:
        summary.extend(_score_labels(run_dir, labels_path, graph_path, args.lambda_score))
    write_json(run_dir / "scoring_summary.json", {"graph_json": graph_path.name, "scores": summary})
    print(f"wrote scoring_summary.json with {len(summary)} metric winner(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
