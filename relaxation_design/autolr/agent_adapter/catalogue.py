from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..family_space import FamilySpace
from ..search.evidence import Evidence, EvidenceEntry
from .blocks import ConstraintGraph
from .identifiers import FeatureCatalog
from .lookahead import relaxation_lookahead

try:
    from relaxation_design.agent import UnseenCandidate
except ModuleNotFoundError as error:  # pragma: no cover
    if error.name != "relaxation_design":
        raise
    from agent import UnseenCandidate  # type: ignore[no-redef]


_HIDDEN_CANDIDATE_IDS = frozenset({"expert", "expert_baseline"})


def _is_hidden_entry(entry: EvidenceEntry) -> bool:
    return entry.candidate_id in _HIDDEN_CANDIDATE_IDS


def visible_entries(evidence: Evidence) -> tuple[EvidenceEntry, ...]:
    return tuple(entry for entry in evidence.entries if not _is_hidden_entry(entry))


@dataclass(frozen=True, slots=True)
class CatalogueEntry:
    candidate_id: str
    families: tuple[str, ...]
    already_evaluated: bool
    source_families: tuple[str, ...] = field(default=(), compare=False, repr=False)
    _space: FamilySpace | None = field(default=None, compare=False, repr=False)

    @property
    def indices(self) -> tuple[int, ...]:
        if self._space is None:
            return ()
        return self._space.expand(self.source_families) or ()


@dataclass(frozen=True, slots=True)
class _Skeleton:
    rows: tuple[tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str]], ...]
    position_by_id: dict[str, int]
    id_by_coordinate: dict[frozenset[str], str]
    coordinate_memo: dict[frozenset[int], frozenset[str] | None] = field(
        default_factory=dict
    )


_SKELETONS: dict[tuple[Any, ...], _Skeleton] = {}
_SKELETON_LIMIT = 8
_COORDINATE_MEMO_LIMIT = 1024


def _skeleton_key(space: FamilySpace, catalog: FeatureCatalog) -> tuple[Any, ...]:
    return (
        space.k_max,
        tuple((item.model_family_id, item.indices) for item in space.definitions),
        catalog._mapping_signature,
    )


def _skeleton(space: FamilySpace, catalog: FeatureCatalog) -> _Skeleton:
    key = _skeleton_key(space, catalog)
    skeleton = _SKELETONS.get(key)
    if skeleton is not None:
        return skeleton
    family_count = len(space.model_family_ids)
    rows: list[tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str]]] = []
    position_by_id: dict[str, int] = {}
    id_by_coordinate: dict[frozenset[str], str] = {}
    for composition in space.numbered_compositions():
        if len(composition.families) == family_count:
            continue
        candidate_id = f"comp-{composition.composition_id:03d}"
        coordinate = frozenset(composition.families)
        position_by_id[candidate_id] = len(rows)
        id_by_coordinate[coordinate] = candidate_id
        rows.append(
            (
                candidate_id,
                tuple(composition.families),
                _semantic_families(composition.families, catalog),
                coordinate,
            )
        )
    skeleton = _Skeleton(
        rows=tuple(rows),
        position_by_id=position_by_id,
        id_by_coordinate=id_by_coordinate,
    )
    if len(_SKELETONS) >= _SKELETON_LIMIT:
        _SKELETONS.pop(next(iter(_SKELETONS)))
    _SKELETONS[key] = skeleton
    return skeleton


def _coordinate_for(
    skeleton: _Skeleton, space: FamilySpace, key: frozenset[int]
) -> frozenset[str] | None:
    memo = skeleton.coordinate_memo
    try:
        return memo[key]
    except KeyError:
        pass
    coordinate = space.exact_coordinate(tuple(key))
    value = frozenset(coordinate) if coordinate is not None else None
    if len(memo) < _COORDINATE_MEMO_LIMIT:
        memo[key] = value
    return value


@dataclass(frozen=True, slots=True)
class RelaxationCatalogue:
    entries: tuple[CatalogueEntry, ...]
    _lookahead: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = ()
    _skeleton: _Skeleton | None = field(default=None, compare=False, repr=False)
    _space: FamilySpace | None = field(default=None, compare=False, repr=False)

    def entry(self, candidate_id: str) -> CatalogueEntry | None:
        if self._skeleton is not None:
            position = self._skeleton.position_by_id.get(candidate_id)
            if position is not None and position < len(self.entries):
                item = self.entries[position]
                if item.candidate_id == candidate_id:
                    return item
        return next(
            (item for item in self.entries if item.candidate_id == candidate_id),
            None,
        )

    def lookahead(self, candidate_id: str) -> dict[str, Any]:
        if not self._lookahead:
            return {}
        return dict(dict(self._lookahead).get(candidate_id, ()))

    @property
    def unseen_entries(self) -> tuple[CatalogueEntry, ...]:
        return tuple(item for item in self.entries if not item.already_evaluated)

    def unseen_candidates(self) -> tuple[UnseenCandidate, ...]:
        lookahead = dict(self._lookahead)
        return tuple(
            UnseenCandidate(
                candidate_id=item.candidate_id,
                relaxed_features=item.families,
                lookahead=dict(lookahead.get(item.candidate_id, ())),
            )
            for item in self.unseen_entries
        )

    def candidate_id_for_indices(self, indices: Sequence[int]) -> str | None:
        key = frozenset(int(index) for index in indices)
        if not key:
            return None
        if self._skeleton is not None and self._space is not None:
            coordinate = _coordinate_for(self._skeleton, self._space, key)
            if coordinate is None:
                return None
            return self._skeleton.id_by_coordinate.get(coordinate)
        return next(
            (
                item.candidate_id
                for item in self.entries
                if frozenset(item.indices) == key
            ),
            None,
        )


def build_catalogue(
    space: FamilySpace,
    evidence: Evidence,
    catalog: FeatureCatalog,
    constraint_graph: ConstraintGraph | None = None,
) -> RelaxationCatalogue:
    if not isinstance(space, FamilySpace):
        raise TypeError("space must be a FamilySpace")
    if not isinstance(evidence, Evidence):
        raise TypeError("evidence must be an Evidence value")
    if not isinstance(catalog, FeatureCatalog):
        raise TypeError("catalog must be a FeatureCatalog")
    expected = FeatureCatalog.from_space(space)
    if catalog._mapping_signature != expected._mapping_signature:
        raise ValueError("catalog does not match supplied FamilySpace")

    skeleton = _skeleton(space, catalog)

    seen_rows = {
        frozenset(entry.indices) for entry in visible_entries(evidence) if entry.indices
    }
    seen_rows.update(key for key in evidence._seen if key)
    seen: set[frozenset[str]] = set()
    for key in seen_rows:
        coordinate = _coordinate_for(skeleton, space, key)
        if coordinate is not None:
            seen.add(coordinate)

    entries = tuple(
        CatalogueEntry(
            candidate_id=candidate_id,
            families=families,
            already_evaluated=coordinate in seen,
            source_families=source_families,
            _space=space,
        )
        for candidate_id, source_families, families, coordinate in skeleton.rows
    )

    lookahead: list[tuple[str, tuple[tuple[str, Any], ...]]] = []
    if constraint_graph is not None:
        family_of_constraint = {
            int(index): definition.model_family_id
            for definition in space.definitions
            for index in definition.indices
        }
        for candidate_id, source_families, families, _coordinate in skeleton.rows:
            indices = space.expand(source_families)
            if indices is None:  # pragma: no cover
                continue
            lookahead.append(
                (
                    candidate_id,
                    tuple(
                        relaxation_lookahead(
                            constraint_graph,
                            indices,
                            family_of_constraint,
                            relaxed_families=families,
                        ).items()
                    ),
                )
            )
    return RelaxationCatalogue(
        entries=entries,
        _lookahead=tuple(lookahead),
        _skeleton=skeleton,
        _space=space,
    )


def entry_lookahead(
    entry: EvidenceEntry,
    space: FamilySpace,
    constraint_graph: ConstraintGraph | None,
) -> dict[str, Any]:
    if constraint_graph is None or not entry.indices:
        return {}
    family_of_constraint = {
        int(index): definition.model_family_id
        for definition in space.definitions
        for index in definition.indices
    }
    families = _families_touched(entry.indices, space)
    result = relaxation_lookahead(
        constraint_graph,
        entry.indices,
        family_of_constraint,
        relaxed_families=families,
    )
    return result


def is_family_composition(entry: EvidenceEntry, space: FamilySpace) -> bool:
    return space.exact_coordinate(tuple(entry.indices)) is not None


def _semantic_families(
    source_family_ids: Sequence[str], catalog: FeatureCatalog
) -> tuple[str, ...]:
    families: list[str] = []
    for source_family_id in source_family_ids:
        feature_id = catalog._feature_id_for_source(source_family_id)
        if feature_id is None:  # pragma: no cover
            raise ValueError(f"unknown source family ID: {source_family_id}")
        families.append(feature_id)
    return tuple(families)


def _families_touched(indices: Sequence[int], space: FamilySpace) -> tuple[str, ...]:
    selected = {int(index) for index in indices}
    return tuple(
        definition.model_family_id
        for definition in space.definitions
        if selected.intersection(definition.indices)
    )


def evaluated_family_view(
    entry: EvidenceEntry, space: FamilySpace
) -> tuple[str, ...]:
    touched = _families_touched(entry.indices, space)
    if touched:
        return touched
    return tuple(entry.families) or ("unmapped",)


__all__ = [
    "CatalogueEntry",
    "RelaxationCatalogue",
    "build_catalogue",
    "entry_lookahead",
    "evaluated_family_view",
    "is_family_composition",
    "visible_entries",
]
