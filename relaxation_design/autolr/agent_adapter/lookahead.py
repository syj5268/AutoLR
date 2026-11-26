from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .blocks import ConstraintGraph


def relaxation_lookahead(
    graph: ConstraintGraph,
    relaxed_indices: Sequence[int],
    family_of_constraint: Mapping[int, str],
    *,
    relaxed_families: Sequence[str] = (),
) -> dict[str, Any]:
    profile = graph.block_profile(relaxed_indices)
    n_relaxed = int(profile["n_relaxed_constraints"])
    lookahead: dict[str, Any] = {"n_blocks": profile["n_blocks"]}
    n_rows = graph.n_constraints
    if n_rows:
        lookahead["relaxed_row_share"] = round(n_relaxed / n_rows, 3)
    del family_of_constraint, relaxed_families
    return lookahead
