from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .graph import GraphData, JsonObject, JsonValue


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            self.parent[root_left] = root_right
        elif self.rank[root_left] > self.rank[root_right]:
            self.parent[root_right] = root_left
        else:
            self.parent[root_right] = root_left
            self.rank[root_left] += 1


@dataclass(frozen=True, slots=True)
class BlockLayout:
    rows: list[int]
    cols: list[int]


@dataclass(frozen=True, slots=True)
class DecompositionLayout:
    border_rows: list[int]
    blocks: list[BlockLayout]
    orphaned_cols: list[int]
    residual_rows: list[int]
    ordered_rows: list[int]
    ordered_cols: list[int]


def build_layout(graph: GraphData, border_1idx: Sequence[int]) -> DecompositionLayout:
    border_rows = sorted({idx - 1 for idx in border_1idx if 1 <= idx <= graph.n_constraints})
    border_set = set(border_rows)
    active_rows = [idx for idx in range(graph.n_constraints) if idx not in border_set]

    uf = UnionFind(graph.n_variables)
    active_vars: set[int] = set()
    for row_idx in active_rows:
        cols = [col for col in graph.vars_in_con[row_idx] if 0 <= col < graph.n_variables]
        if not cols:
            continue
        active_vars.update(cols)
        anchor = cols[0]
        for col_idx in cols[1:]:
            uf.union(anchor, col_idx)

    root_to_cols: dict[int, set[int]] = {}
    for col_idx in sorted(active_vars):
        root_to_cols.setdefault(uf.find(col_idx), set()).add(col_idx)

    root_to_rows: dict[int, list[int]] = {}
    residual_rows: list[int] = []
    for row_idx in active_rows:
        cols = [col for col in graph.vars_in_con[row_idx] if 0 <= col < graph.n_variables]
        if not cols:
            residual_rows.append(row_idx)
            continue
        root_to_rows.setdefault(uf.find(cols[0]), []).append(row_idx)

    blocks = [
        BlockLayout(rows=sorted(root_to_rows.get(root, [])), cols=sorted(cols))
        for root, cols in root_to_cols.items()
    ]
    blocks.sort(
        key=lambda block: (
            block.rows[0] if block.rows else graph.n_constraints,
            block.cols[0] if block.cols else graph.n_variables,
        )
    )

    orphaned_cols = sorted(col for col in range(graph.n_variables) if col not in active_vars)
    ordered_rows = border_rows + [row for block in blocks for row in block.rows] + sorted(residual_rows)
    ordered_cols = [col for block in blocks for col in block.cols] + orphaned_cols
    return DecompositionLayout(border_rows, blocks, orphaned_cols, sorted(residual_rows), ordered_rows, ordered_cols)


def build_incidence_plot_data(
    graph: GraphData,
    layout: DecompositionLayout,
    candidate_id: str,
) -> JsonObject:
    row_order = layout.ordered_rows or list(range(graph.n_constraints))
    col_order = layout.ordered_cols or list(range(graph.n_variables))
    row_pos = {row_idx: pos for pos, row_idx in enumerate(row_order)}
    col_pos = {col_idx: pos for pos, col_idx in enumerate(col_order)}

    points: list[JsonValue] = []
    for row_idx in row_order:
        for col_idx in graph.vars_in_con[row_idx]:
            if col_idx in col_pos:
                points.append([row_pos[row_idx] + 1, col_pos[col_idx] + 1])

    block_row_ranges: list[JsonValue] = []
    block_var_ranges: list[JsonValue] = []
    next_row = len(layout.border_rows) + 1
    next_col = 1
    for block in layout.blocks:
        if block.cols:
            block_var_ranges.append([next_col, next_col + len(block.cols) - 1])
            next_col += len(block.cols)
        if block.rows:
            block_row_ranges.append([next_row, next_row + len(block.rows) - 1])
            next_row += len(block.rows)

    orphaned_col_range: JsonValue = []
    if layout.orphaned_cols:
        orphaned_col_range = [next_col, next_col + len(layout.orphaned_cols) - 1]

    return {
        "candidate_id": candidate_id,
        "n_constraints": graph.n_constraints,
        "n_variables": graph.n_variables,
        "points": points,
        "linking_rows": [idx + 1 for idx in range(len(layout.border_rows))],
        "block_row_ranges": block_row_ranges,
        "block_var_ranges": block_var_ranges,
        "orphaned_col_range": orphaned_col_range,
    }
