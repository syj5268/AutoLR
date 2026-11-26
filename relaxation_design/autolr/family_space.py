from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

try:
    from relaxation_design.llm import common
    from relaxation_design.llm.client import JsonObject
except ModuleNotFoundError as error:  # pragma: no cover
    if error.name != "relaxation_design":
        raise
    from llm import common  # type: ignore[no-redef]
    from llm.client import JsonObject  # type: ignore[no-redef]

from .search.evidence import Evidence


@dataclass(frozen=True, slots=True)
class FamilySpaceError(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class FamilyDefinition:
    model_family_id: str
    name: str
    indices: tuple[int, ...]
    constraint_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NumberedComposition:
    composition_id: int
    families: tuple[str, ...]


def resolve_family_k_max(k_max: int | None, family_count: int) -> int:
    default_k_max = majority_family_k_max(family_count)
    resolved = default_k_max if k_max is None else k_max
    if (
        isinstance(resolved, bool)
        or not isinstance(resolved, int)
        or resolved < 1
        or resolved > family_count
    ):
        raise FamilySpaceError("k_max must fit the family universe")
    return resolved


def majority_family_k_max(family_count: int) -> int:
    if isinstance(family_count, bool) or not isinstance(family_count, int):
        raise FamilySpaceError("family_count must be an integer")
    if family_count < 1:
        raise FamilySpaceError("family_count must name at least one family")
    return family_count // 2 + 1


@dataclass(frozen=True, slots=True)
class FamilySpace:
    definitions: tuple[FamilyDefinition, ...]
    k_max: int

    @classmethod
    def from_instance(
        cls, instance: JsonObject, k_max: int | None = None
    ) -> FamilySpace:
        graph = common.load_graph(instance)
        raw_names = graph.get("con_names")
        if not isinstance(raw_names, list) or not raw_names:
            raise FamilySpaceError("graphs.json contains no constraint names")
        if not all(isinstance(name, str) and name for name in raw_names):
            raise FamilySpaceError("constraint names must be non-empty strings")
        members: dict[str, list[int]] = {}
        for index, name in enumerate(raw_names, start=1):
            members.setdefault(common.family_of(name), []).append(index)
        definitions = tuple(
            FamilyDefinition(
                model_family_id=f"family_{position:04d}",
                name=name,
                indices=tuple(members[name]),
                constraint_names=tuple(raw_names[index - 1] for index in members[name]),
            )
            for position, name in enumerate(sorted(members), start=1)
        )
        resolved_k_max = resolve_family_k_max(k_max, len(definitions))
        return cls(definitions=definitions, k_max=resolved_k_max)

    @property
    def model_family_ids(self) -> tuple[str, ...]:
        return tuple(item.model_family_id for item in self.definitions)

    @property
    def family_indices(self) -> dict[str, tuple[int, ...]]:
        return {item.model_family_id: item.indices for item in self.definitions}

    @property
    def constraint_name_to_family_id(self) -> dict[str, str]:
        return {
            constraint_name: definition.model_family_id
            for definition in self.definitions
            for constraint_name in definition.constraint_names
        }

    def expand(self, families: tuple[str, ...]) -> tuple[int, ...] | None:
        if not families or len(families) != len(set(families)):
            return None
        mapping = self.family_indices
        if not set(families).issubset(mapping):
            return None
        return tuple(sorted(index for family in families for index in mapping[family]))

    def exact_coordinate(self, indices: tuple[int, ...]) -> tuple[str, ...] | None:
        if not indices or len(indices) != len(set(indices)):
            return None
        selected = set(indices)
        coordinate: list[str] = []
        covered: set[int] = set()
        for definition in self.definitions:
            overlap = selected.intersection(definition.indices)
            if overlap and overlap != set(definition.indices):
                return None
            if overlap:
                coordinate.append(definition.model_family_id)
                covered.update(overlap)
        return tuple(coordinate) if covered == selected else None

    def unevaluated_compositions(
        self, evidence: Evidence
    ) -> tuple[tuple[str, ...], ...]:
        return tuple(
            item.families
            for item in self.available_numbered_compositions(evidence)
        )

    def numbered_compositions(self) -> tuple[NumberedComposition, ...]:
        return tuple(
            NumberedComposition(composition_id, composition)
            for composition_id, composition in enumerate(
                (
                    composition
                    for size in range(1, self.k_max + 1)
                    for composition in combinations(self.model_family_ids, size)
                ),
                start=1,
            )
        )

    def evaluated_coordinates(self, evidence: Evidence) -> set[frozenset[str]]:
        keys = {frozenset(item.indices) for item in evidence.entries if item.indices}
        keys.update(key for key in evidence._seen if key)
        seen: set[frozenset[str]] = set()
        for key in keys:
            coordinate = self.exact_coordinate(tuple(key))
            if coordinate is not None:
                seen.add(frozenset(coordinate))
        return seen

    def available_numbered_compositions(
        self, evidence: Evidence
    ) -> tuple[NumberedComposition, ...]:
        seen = self.evaluated_coordinates(evidence)
        family_count = len(self.model_family_ids)
        return tuple(
            item
            for item in self.numbered_compositions()
            if len(item.families) < family_count
            and frozenset(item.families) not in seen
        )
