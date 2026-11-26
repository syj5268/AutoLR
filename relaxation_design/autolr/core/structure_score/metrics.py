from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .graph import GraphData, JsonObject, JsonValue
from .layout import DecompositionLayout, UnionFind

SETPPC_CARDINALITY_MASTER_TYPES = {"SET_PARTITIONING", "CARDINALITY"}
METRIC_SPECS: tuple[tuple[str, str, str], ...] = (
    ("rba_score", "rba", "Relaxed-constraint ratio"),
    ("mw_score", "mw", "Max-white proxy"),
    ("goodness_score", "goodness", "Goodness score"),
    ("set_partitioning_foreseeing_max_white_score", "spfwh", "Set-partitioning foreseeing max-white score"),
)


@dataclass(frozen=True, slots=True)
class BorderAnalysis:
    border_1idx: list[int]
    goodness_score: float
    quality_q: float
    border_quality_p: float
    n_blocks: int
    largest_block_size: int
    is_decomposable: bool


def analyze_border(graph: GraphData, border_1idx: Sequence[int], lambda_score: float) -> BorderAnalysis:
    border_zero = sorted({idx - 1 for idx in border_1idx if 1 <= idx <= graph.n_constraints})
    border_set = set(border_zero)
    active_rows = [idx for idx in range(graph.n_constraints) if idx not in border_set]
    if not active_rows:
        return BorderAnalysis([idx + 1 for idx in border_zero], 0.0, 0.0, 1.0, 0, 0, False)

    uf = UnionFind(graph.n_variables)
    active_vars: set[int] = set()
    for row_idx in active_rows:
        cols = graph.vars_in_con[row_idx]
        if not cols:
            continue
        active_vars.update(cols)
        anchor = cols[0]
        for col_idx in cols[1:]:
            uf.union(anchor, col_idx)

    if not active_vars:
        return BorderAnalysis([idx + 1 for idx in border_zero], 0.0, 0.0, 1.0, 0, 0, False)

    component_sizes: dict[int, int] = {}
    component_edges: dict[int, int] = {}
    for var_idx in active_vars:
        root = uf.find(var_idx)
        component_sizes[root] = component_sizes.get(root, 0) + 1

    for row_idx in active_rows:
        cols = graph.vars_in_con[row_idx]
        if not cols:
            continue
        root = uf.find(cols[0])
        component_edges[root] = component_edges.get(root, 0) + len(cols)

    total_edges = sum(component_edges.values())
    quality_q = 0.0
    if total_edges > 0:
        for edge_count in component_edges.values():
            ratio = edge_count / total_edges
            quality_q += ratio * (1.0 - ratio)

    border_quality = math.exp(-lambda_score * len(border_zero) / max(1, graph.n_constraints))
    goodness_score = quality_q * border_quality
    n_blocks = len(component_sizes)
    return BorderAnalysis(
        [idx + 1 for idx in border_zero],
        float(goodness_score),
        float(quality_q),
        float(border_quality),
        n_blocks,
        max(component_sizes.values(), default=0),
        n_blocks >= 2,
    )


def compute_area_metrics(graph: GraphData, layout: DecompositionLayout) -> JsonObject:
    total_area = graph.n_constraints * graph.n_variables
    block_area = sum(len(block.rows) * len(block.cols) for block in layout.blocks)
    border_band_area = len(layout.border_rows) * graph.n_variables
    orphaned_variable_area = len(layout.orphaned_cols) * max(0, graph.n_constraints - len(layout.border_rows))
    white_area = max(0, total_area - block_area - border_band_area - orphaned_variable_area)
    area_scale = float(total_area) if total_area > 0 else 1.0
    rba_scale = float(graph.n_constraints) if graph.n_constraints > 0 else 1.0
    return {
        "total_area": total_area,
        "block_area": block_area,
        "border_band_area": border_band_area,
        "orphaned_variable_area": orphaned_variable_area,
        "white_area": white_area,
        "rba_score": len(layout.border_rows) / rba_scale,
        "mw_score": white_area / area_scale,
    }


def _normalize_sense(raw: JsonValue | None) -> str:
    return str(raw).strip().lstrip(":").lower()


def _row_entries(graph_payload: JsonObject, n_constraints: int) -> list[list[tuple[int, float]]]:
    rows: list[list[tuple[int, float]]] = [[] for _ in range(n_constraints)]
    entries = graph_payload.get("matrix_entries", [])
    if not isinstance(entries, list):
        return rows
    for entry in entries:
        if not isinstance(entry, list) or len(entry) < 3:
            continue
        row_idx = int(entry[0]) - 1
        col_idx = int(entry[1]) - 1
        coef = float(entry[2])
        if 0 <= row_idx < n_constraints:
            rows[row_idx].append((col_idx, coef))
    return rows


def _json_list(payload: JsonObject, key: str) -> list[JsonValue]:
    raw = payload.get(key, [])
    return raw if isinstance(raw, list) else []


def _infer_row_type(graph: GraphData, row_idx: int, row_entries: Sequence[tuple[int, float]]) -> str:
    con_senses = _json_list(graph.payload, "con_senses")
    con_rhs = _json_list(graph.payload, "con_rhs")
    var_is_binary = _json_list(graph.payload, "var_is_binary")
    if row_idx >= len(con_senses) or row_idx >= len(con_rhs):
        return "GENERAL_LINEAR"
    if not row_entries:
        return "EMPTY"
    if not all(0 <= col_idx < len(var_is_binary) and bool(var_is_binary[col_idx]) for col_idx, _ in row_entries):
        return "GENERAL_LINEAR"

    unit = all(math.isclose(abs(coef), 1.0, rel_tol=0.0, abs_tol=1e-9) for _, coef in row_entries)
    rhs = float(con_rhs[row_idx])
    sense = _normalize_sense(con_senses[row_idx])
    if unit and sense == "eq" and math.isclose(rhs, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return "SET_PARTITIONING"
    if unit and sense == "leq" and math.isclose(rhs, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return "SET_PACKING"
    if unit and sense == "geq" and math.isclose(rhs, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return "SET_COVERING"
    if unit and sense == "eq" and rhs >= 2.0 and math.isclose(rhs, round(rhs), rel_tol=0.0, abs_tol=1e-9):
        return "CARDINALITY"
    return "GENERAL_LINEAR"


def border_constraint_types(graph: GraphData, border_rows_zero: Sequence[int]) -> list[str]:
    con_types = _json_list(graph.payload, "con_types")
    entries = _row_entries(graph.payload, graph.n_constraints)
    types: list[str] = []
    for row_idx in border_rows_zero:
        if 0 <= row_idx < len(con_types) and str(con_types[row_idx]).strip():
            raw_type = str(con_types[row_idx]).strip()
            if raw_type != "GENERAL_LINEAR":
                types.append(raw_type)
                continue
        types.append(_infer_row_type(graph, row_idx, entries[row_idx] if row_idx < len(entries) else []))
    return types


def evaluate_scores(
    graph: GraphData,
    layout: DecompositionLayout,
    analysis: BorderAnalysis,
) -> tuple[JsonObject, list[str]]:
    area_metrics = compute_area_metrics(graph, layout)
    border_types = border_constraint_types(graph, layout.border_rows)
    has_multiple_blocks = len(layout.blocks) >= 2
    master_is_set_partitioning = bool(border_types) and all(
        item in SETPPC_CARDINALITY_MASTER_TYPES for item in border_types
    )
    bonus_value = 0.5 if master_is_set_partitioning and has_multiple_blocks else 0.0
    mw_score = float(area_metrics["mw_score"])
    scores: JsonObject = {
        **area_metrics,
        "goodness_score": analysis.goodness_score,
        "set_partitioning_foreseeing_max_white_score": 0.5 * mw_score + bonus_value,
        "quality_q": analysis.quality_q,
        "border_quality_p": analysis.border_quality_p,
        "n_blocks": analysis.n_blocks,
        "largest_block_size": analysis.largest_block_size,
        "is_decomposable": analysis.is_decomposable,
        "master_is_set_partitioning": master_is_set_partitioning,
        "has_multiple_blocks": has_multiple_blocks,
        "bonus_applied": bonus_value > 0.0,
        "bonus_value": bonus_value,
    }
    return scores, border_types
