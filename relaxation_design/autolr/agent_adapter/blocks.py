from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class ConstraintGraph:
    def __init__(self, vars_in_con: Sequence[Sequence[int]]) -> None:
        self._vars_in_con = [tuple(int(v) for v in row) for row in vars_in_con]
        self._profiles: dict[frozenset[int], dict[str, Any]] = {}
        self._blocks_cache: dict[
            frozenset[int], tuple[tuple[tuple[int, ...], frozenset[int]], ...]
        ] = {}
        self._freed: dict[frozenset[int], int] = {}

    @property
    def n_constraints(self) -> int:
        return len(self._vars_in_con)

    def blocks(
        self, relaxed_indices: Sequence[int]
    ) -> tuple[tuple[tuple[int, ...], frozenset[int]], ...]:
        key = frozenset(int(index) for index in relaxed_indices)
        cached = self._blocks_cache.get(key)
        if cached is None:
            cached = tuple(
                (tuple(constraints), frozenset(variables))
                for constraints, variables in self._blocks(relaxed_indices)
            )
            self._blocks_cache[key] = cached
        return cached

    @classmethod
    def from_graphs_json(cls, path: str | Path) -> "ConstraintGraph | None":
        try:
            with Path(path).open(encoding="utf-8") as handle:
                payload: Any = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, Mapping):
            return None
        rows = payload.get("vars_in_con")
        if not isinstance(rows, list) or not rows:
            return None
        if not all(isinstance(row, list) for row in rows):
            return None
        try:
            return cls(rows)
        except (TypeError, ValueError):
            return None


    def _blocks(
        self, relaxed_indices: Sequence[int]
    ) -> list[tuple[list[int], set[int]]]:
        dropped = {int(index) - 1 for index in relaxed_indices}
        parent: dict[int, int] = {}

        def find(item: int) -> int:
            root = item
            while parent.setdefault(root, root) != root:
                parent[root] = parent[parent[root]]
                root = parent[root]
            return root

        kept: list[tuple[int, tuple[int, ...]]] = []
        for position, variables in enumerate(self._vars_in_con):
            if position in dropped or not variables:
                continue
            kept.append((position, variables))
            for variable in variables[1:]:
                left, right = find(variables[0]), find(variable)
                if left != right:
                    parent[left] = right

        grouped: dict[int, tuple[list[int], set[int]]] = {}
        for position, variables in kept:
            root = find(variables[0])
            constraints, seen = grouped.setdefault(root, ([], set()))
            constraints.append(position)
            seen.update(variables)
        return list(grouped.values())

    def freed_variables(self, relaxed_indices: Sequence[int]) -> int:
        key = frozenset(int(index) for index in relaxed_indices)
        cached = self._freed.get(key)
        if cached is not None:
            return cached

        dropped = {index - 1 for index in key}
        touched: set[int] = set()
        kept: set[int] = set()
        for position, variables in enumerate(self._vars_in_con):
            touched.update(variables)
            if position not in dropped:
                kept.update(variables)
        freed = len(touched - kept)
        self._freed[key] = freed
        return freed

    def block_profile(self, relaxed_indices: Sequence[int]) -> dict[str, int]:
        key = frozenset(int(index) for index in relaxed_indices)
        cached = self._profiles.get(key)
        if cached is not None:
            return dict(cached)

        blocks = self.blocks(relaxed_indices)
        freed = self.freed_variables(relaxed_indices)
        profile = {
            "n_blocks": len(blocks),
            "n_freed_variables": freed,
            "largest_block_size": max(
                (len(variables) for _, variables in blocks), default=0
            ),
            "n_relaxed_constraints": len(key),
            "n_kept_constraints": sum(len(constraints) for constraints, _ in blocks),
        }
        self._profiles[key] = profile
        return dict(profile)


__all__ = ["ConstraintGraph"]
