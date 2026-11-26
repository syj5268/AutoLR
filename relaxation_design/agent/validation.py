from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import RelaxationSelection


@dataclass(frozen=True, slots=True)
class ValidationFailure:
    codes: tuple[str, ...]


def _failure(codes: Iterable[str]) -> ValidationFailure | None:
    ordered: list[str] = []
    for code in codes:
        if code not in ordered:
            ordered.append(code)
    return ValidationFailure(tuple(ordered)) if ordered else None


def _ids(values: Iterable[object]) -> set[str]:
    resolved: set[str] = set()
    for value in values:
        if isinstance(value, str):
            resolved.add(value)
            continue
        for attribute in (
            "fact_id",
            "observation_id",
            "evaluation_id",
            "reflection_id",
            "candidate_id",
        ):
            identifier = getattr(value, attribute, None)
            if isinstance(identifier, str):
                resolved.add(identifier)
                break
    return resolved


def validate_selection(
    selection: "RelaxationSelection",
    *,
    unseen_candidate_ids: Iterable[str],
    shortlisted_candidate_ids: Iterable[str] = (),
) -> ValidationFailure | None:
    from .models import RelaxationSelection

    if not isinstance(selection, RelaxationSelection):
        raise TypeError("selection must be a RelaxationSelection")
    unseen = _ids(unseen_candidate_ids)
    shortlisted = _ids(shortlisted_candidate_ids)
    codes: list[str] = []
    if selection.candidate_id not in unseen:
        codes.append("candidate_not_unseen")
    elif shortlisted and selection.candidate_id not in shortlisted:
        codes.append("candidate_not_shortlisted")
    return _failure(codes)


__all__ = [
    "ValidationFailure",
    "validate_selection",
]
