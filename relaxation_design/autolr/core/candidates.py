from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_FRAMEWORK_DIR = Path(__file__).resolve().parent.parent.parent
if str(_FRAMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_DIR))

from llm.common import family_of  # noqa: E402

PROPOSER_METHODS = ("llm", "random", "bo")

Collected = tuple[tuple[int, ...], dict[str, Any], str]


def _family_names(names: list[Any] | None) -> list[str] | None:
    if not names:
        return None
    return sorted({family_of(n) for n in names if isinstance(n, str)})


@dataclass
class Candidate:
    candidate_id: str
    indices: tuple[int, ...]
    sources: list[str] = field(default_factory=list)
    origins: list[dict[str, Any]] = field(default_factory=list)
    goodness_score: float | None = None
    discovered_in: str = "stage1"
    round: int | None = None

    def _selected_families(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for origin in self.origins:
            method = origin.get("method")
            if method not in ("expert", *PROPOSER_METHODS) or method in out:
                continue
            if method in PROPOSER_METHODS and origin.get("families"):
                out[method] = sorted({str(f) for f in origin["families"]})
            else:
                families = _family_names(origin.get("constraint_names"))
                if families:
                    out[method] = families
        return out

    def as_state_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "sources": sorted(set(self.sources)),
            "origins": self.origins,
            "selected_families": self._selected_families(),
            "n_relaxed_constraints": len(self.indices),
            "relaxed_constraint_indices": list(self.indices),
            "prior_goodness_score": self.goodness_score,
            "discovered_in": self.discovered_in,
            "round": self.round,
        }

    @property
    def index_key(self) -> frozenset[int]:
        return frozenset(self.indices)


def _read_labels(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _raw_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw = payload.get("candidates")
    if isinstance(raw, list):
        return [c for c in raw if isinstance(c, dict)]
    return []


def _indices(raw: dict[str, Any]) -> tuple[int, ...]:
    values = raw.get("constraint_indices_1idx") or raw.get("constraint_indices") or []
    if not isinstance(values, list):
        return ()
    return tuple(sorted({int(v) for v in values if isinstance(v, (int, float))}))


def _origin(raw: dict[str, Any], method: str, labels_path: Path, selected: bool) -> dict[str, Any]:
    return {
        "method": method,
        "label_id": str(raw.get("id", "?")),
        "generator": str(raw.get("generator", method)),
        "goodness_score": raw.get("goodness_score"),
        "n_blocks": raw.get("n_blocks"),
        "is_decomposable": raw.get("is_decomposable"),
        "selected_by_method": selected,
        "labels_path": str(labels_path),
        "constraint_names": raw.get("constraint_names"),
    }


def _collect_from_labels(
    labels_path: Path, method: str, *, min_blocks: int, drop_empty: bool
) -> list[tuple[tuple[int, ...], dict[str, Any]]]:
    payload = _read_labels(labels_path)
    if payload is None:
        return []
    selected_id = str(payload.get("selected_label_id", ""))
    out: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    for raw in _raw_candidates(payload):
        idx = _indices(raw)
        if drop_empty and not idx:
            continue
        n_blocks = raw.get("n_blocks")
        if min_blocks and isinstance(n_blocks, (int, float)) and int(n_blocks) < int(min_blocks):
            continue
        out.append((idx, _origin(raw, method, labels_path, str(raw.get("id", "")) == selected_id)))
    return out


def _score(origin: dict[str, Any]) -> float:
    raw = origin.get("goodness_score")
    try:
        return float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("-inf")


def proposer_collected(proposals: list[dict[str, Any]]) -> list[Collected]:
    out: list[Collected] = []
    for raw in proposals:
        idx = tuple(sorted({int(v) for v in raw.get("indices", [])}))
        if not idx:
            continue
        generator = str(raw.get("generator") or "llm")
        out.append(
            (
                idx,
                {
                    "method": generator,
                    "label_id": str(raw.get("id", generator)),
                    "generator": generator,
                    "goodness_score": raw.get("goodness_score"),
                    "n_blocks": None,
                    "is_decomposable": None,
                    "selected_by_method": False,
                    "labels_path": None,
                    "families": raw.get("families"),
                    "reasoning": raw.get("reasoning"),
                },
                generator,
            )
        )
    return out


def expert_candidate(instance: dict[str, Any]) -> Candidate | None:
    sd_dir = Path(instance["structure_detection_dir"])
    collected = [
        (idx, origin, "expert")
        for idx, origin in _collect_from_labels(
            sd_dir / "labels_expert.json", "expert", min_blocks=0, drop_empty=True
        )
    ]
    if not collected:
        return None
    preferred = next((c for c in collected if c[1].get("selected_by_method")), collected[0])
    return candidate_from_collected(
        preferred, candidate_id="expert_baseline", discovered_in="stage1"
    )


def merge_candidates(collected: list[Collected]) -> list[Candidate]:
    merged: dict[frozenset[int], Candidate] = {}
    order: list[frozenset[int]] = []
    for idx, origin, source in collected:
        key = frozenset(idx)
        if key not in merged:
            merged[key] = Candidate(candidate_id="", indices=idx, sources=[], origins=[])
            order.append(key)
        cand = merged[key]
        if source not in cand.sources:
            cand.sources.append(source)
        cand.origins.append(origin)
        score = _score(origin)
        if score > float("-inf") and (cand.goodness_score is None or score > cand.goodness_score):
            cand.goodness_score = score

    def sort_key(key: frozenset[int]) -> tuple[float, int]:
        cand = merged[key]
        score = cand.goodness_score if cand.goodness_score is not None else float("-inf")
        return (-score, len(cand.indices))

    result: list[Candidate] = []
    for position, key in enumerate(sorted(order, key=sort_key), start=1):
        cand = merged[key]
        primary = sorted(cand.sources)[0] if cand.sources else "unknown"
        cand.candidate_id = f"c{position:03d}_{primary}"
        result.append(cand)
    return result


def candidate_from_collected(
    item: Collected, *, candidate_id: str, discovered_in: str, round_index: int | None = None
) -> Candidate:
    indices, origin, source = item
    cand = Candidate(
        candidate_id=candidate_id,
        indices=indices,
        sources=[source],
        origins=[origin],
        goodness_score=None,
        discovered_in=discovered_in,
        round=round_index,
    )
    score = _score(origin)
    if score > float("-inf"):
        cand.goodness_score = score
    return cand
