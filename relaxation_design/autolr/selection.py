from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from typing import TypeVar

M = TypeVar("M", bound=Hashable)

NO_POSITIVE_DUAL_AUC = "no_positive_dual_auc"
MAJORITY = "majority"
HIGHEST_MEAN_DUAL_AUC = "highest_mean_dual_auc"


def by_votes(votes: Mapping[M, int]) -> list[M]:
    return sorted(votes, key=lambda m: -votes[m])


def no_positive_dual_auc(final_scores: Iterable[float]) -> bool:
    scores = list(final_scores)
    return not scores or max(scores) <= 0.0


def majority_mask(votes: Mapping[M, int]) -> M | None:
    runs = sum(votes.values())
    return next((m for m in by_votes(votes) if votes[m] > runs / 2), None)


def highest_mean_mask(means: Mapping[M, float | None]) -> M:
    scored = {m: v for m, v in means.items() if v is not None}
    if not scored:
        raise ValueError("no composition could be scored on every medium instance")
    return max(scored, key=scored.__getitem__)
