from __future__ import annotations

import hashlib
import random as stdlib_random
from typing import Any

from ..family_space import FamilySpace
from .base import Proposal
from .evidence import Evidence


class RandomProposer:
    name = "random"

    def __init__(self, cfg: dict[str, Any]) -> None:
        stage2 = cfg.get("stage2") or {}
        random_cfg = stage2.get("random") or {}
        bo_cfg = stage2.get("bo") or {}
        self.seed = int(random_cfg.get("seed", 0))
        self.k_max = bo_cfg.get("k_max")
        self._order: dict[str, tuple[tuple[str, ...], ...]] = {}

    def _ordered_space(
        self, instance: dict[str, Any], space: FamilySpace
    ) -> tuple[tuple[str, ...], ...]:
        paper_id = str(instance["paper_id"])
        if paper_id not in self._order:
            digest = hashlib.sha256(
                f"{self.seed}\0{paper_id}".encode("utf-8")
            ).digest()
            rng = stdlib_random.Random(int.from_bytes(digest[:8], "big"))
            compositions = list(space.unevaluated_compositions(Evidence(paper_id)))
            rng.shuffle(compositions)
            self._order[paper_id] = tuple(compositions)
        return self._order[paper_id]

    def propose(
        self, instance: dict[str, Any], evidence: Evidence, remaining: int = 1
    ) -> Proposal | None:
        del remaining
        space = FamilySpace.from_instance(instance, k_max=self.k_max)
        available = set(space.unevaluated_compositions(evidence))
        for composition in self._ordered_space(instance, space):
            if composition not in available:
                continue
            indices = space.expand(composition)
            if indices is None:
                continue
            return Proposal(
                indices=indices,
                families=list(composition),
                reasoning="seeded random family-composition sample",
                source=self.name,
                extra={"seed": self.seed},
            )
        return None
