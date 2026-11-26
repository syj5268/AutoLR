from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..family_space import FamilyDefinition, FamilySpace


_SEMANTIC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")


@dataclass(frozen=True, slots=True)
class PublicFeature:
    feature_id: str
    constraint_count: int
    constraint_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _FeatureRecord:
    feature_id: str
    source_family_id: str
    constraint_count: int
    indices: tuple[int, ...]
    constraint_names: tuple[str, ...] = ()


class FeatureCatalog:
    def __init__(self, records: Sequence[_FeatureRecord]) -> None:
        self._records = tuple(records)
        self._by_feature = {record.feature_id: record for record in self._records}
        self._by_source = {record.source_family_id: record for record in self._records}

    @classmethod
    def from_space(cls, space: FamilySpace) -> FeatureCatalog:
        if not isinstance(space, FamilySpace):
            raise TypeError("FeatureCatalog requires a FamilySpace")
        return cls.from_definitions(space.definitions)

    @classmethod
    def from_definitions(
        cls, definitions: Iterable[FamilyDefinition]
    ) -> FeatureCatalog:
        try:
            definitions_tuple = tuple(definitions)
        except TypeError as error:
            raise TypeError("family definitions must be iterable") from error
        if not definitions_tuple:
            raise ValueError("semantic feature catalogue cannot be empty")

        records: list[_FeatureRecord] = []
        seen_features: set[str] = set()
        seen_sources: set[str] = set()
        for definition in definitions_tuple:
            if not isinstance(definition, FamilyDefinition):
                raise TypeError("family definitions must be FamilyDefinition values")
            feature_id = definition.model_family_id
            if not isinstance(feature_id, str) or not feature_id.strip():
                raise ValueError("semantic feature name must be non-empty")
            if feature_id != feature_id.strip():
                raise ValueError("semantic feature name must not be padded")
            if _SEMANTIC_ID.fullmatch(feature_id) is None:
                raise ValueError(
                    f"semantic feature name is not a safe identifier: {feature_id!r}"
                )
            if feature_id in seen_features:
                raise ValueError(f"duplicate semantic feature name: {feature_id}")

            source_id = definition.model_family_id
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError("semantic feature source family ID must be non-empty")
            if source_id in seen_sources:
                raise ValueError(
                    f"semantic feature source family ID is not one-to-one: {source_id}"
                )

            indices = tuple(definition.indices)
            if not indices or len(indices) != len(set(indices)):
                raise ValueError(
                    f"semantic feature {feature_id!r} has invalid constraint indices"
                )
            if any(
                isinstance(index, bool) or not isinstance(index, int) or index < 1
                for index in indices
            ):
                raise ValueError(
                    f"semantic feature {feature_id!r} has invalid constraint indices"
                )

            seen_features.add(feature_id)
            seen_sources.add(source_id)
            records.append(
                _FeatureRecord(
                    feature_id=feature_id,
                    source_family_id=source_id,
                    constraint_names=tuple(definition.constraint_names[:3]),
                    constraint_count=len(indices),
                    indices=indices,
                )
            )
        return cls(records)

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return tuple(record.feature_id for record in self._records)

    @property
    def _mapping_signature(
        self,
    ) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
        return tuple(
            (record.feature_id, record.source_family_id, record.indices)
            for record in self._records
        )

    def public_features(self) -> tuple[PublicFeature, ...]:
        return tuple(
            PublicFeature(
                feature_id=record.feature_id,
                constraint_count=record.constraint_count,
                constraint_names=record.constraint_names,
            )
            for record in self._records
        )

    def indices_for(self, feature_ids: Sequence[str]) -> tuple[int, ...]:
        if isinstance(feature_ids, (str, bytes)):
            raise TypeError("feature_ids must be a sequence of semantic IDs")
        selected = tuple(feature_ids)
        if not selected or len(selected) != len(set(selected)):
            raise ValueError("semantic feature IDs must be non-empty and unique")
        unknown = tuple(
            feature_id for feature_id in selected if feature_id not in self._by_feature
        )
        if unknown:
            raise ValueError(f"unknown semantic feature ID(s): {', '.join(unknown)}")
        indices = tuple(
            index
            for feature_id in selected
            for index in self._by_feature[feature_id].indices
        )
        return tuple(sorted(indices))

    def features_for_indices(self, indices: Sequence[int]) -> dict[str, float]:
        selected = {
            index
            for index in indices
            if isinstance(index, int) and not isinstance(index, bool)
        }
        return {
            record.feature_id: round(
                len(selected.intersection(record.indices)) / record.constraint_count,
                12,
            )
            for record in self._records
        }

    def _feature_id_for_source(self, source_family_id: str) -> str | None:
        record = self._by_source.get(source_family_id)
        return None if record is None else record.feature_id

    def write(self, path: str | os.PathLike[str]) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "feature_id": record.feature_id,
                "source_family_id": record.source_family_id,
                "constraint_count": record.constraint_count,
            }
            for record in self._records
        ]
        encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
        with NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        return destination


__all__ = ["FeatureCatalog", "PublicFeature"]
