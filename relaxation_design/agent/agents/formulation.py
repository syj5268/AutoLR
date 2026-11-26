from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Iterable

from pydantic import Field, model_validator

from ..client import ReasoningFailure, StructuredReasoningClient
from ..models import (
    FormulationFeature,
    FormulationMap,
    CoreModel,
    NonEmptyText,
    ObjectiveSense,
    SafeId,
    SourceExcerpt,
)
from ..ports import ReasoningClient
from ..validation import ValidationFailure


SourceText = Annotated[str, Field(strict=True, min_length=1)]
_NUMBERED_LINE = re.compile(r"^\s*(?P<number>[0-9]+)\s*(?::|\|)\s?(?P<text>.*)$")
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")


class FormulationPublicFeature(CoreModel):
    feature_id: SafeId
    constraint_count: Annotated[int, Field(strict=True, ge=1)]
    index_sets: NonEmptyText | None = None
    constraint_expression: NonEmptyText


class FormulationInput(CoreModel):
    source_id: SafeId
    source_language: NonEmptyText
    numbered_source: SourceText
    objective_sense: ObjectiveSense
    objective_expression: NonEmptyText | None = None
    problem_description: NonEmptyText | None = None
    public_features: tuple[FormulationPublicFeature, ...]

    @model_validator(mode="after")
    def _catalogue_is_ordered_and_nonempty(self) -> FormulationInput:
        if not self.public_features:
            raise ValueError("formulation input requires public features")
        feature_ids = tuple(item.feature_id for item in self.public_features)
        if len(feature_ids) != len(set(feature_ids)):
            raise ValueError("formulation input contains duplicate feature IDs")
        return self


def relation_listing(
    features: tuple[FormulationPublicFeature, ...] | list[FormulationPublicFeature],
    objective_sense: str,
    objective_expression: str | None,
) -> str:
    lines = [
        f"objective ({objective_sense}): {objective_expression or 'not parsed'}",
        "",
    ]
    for feature in features:
        index_note = f"   [{feature.index_sets}]" if feature.index_sets else ""
        lines.append(
            f"{feature.feature_id}   {feature.constraint_count} instances{index_note}"
        )
        lines.append(f"  {feature.constraint_expression}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


class FormulationEntry(CoreModel):
    feature_id: SafeId
    title: NonEmptyText
    constraint_expression: NonEmptyText
    variables: tuple[NonEmptyText, ...]
    source_excerpt: SourceExcerpt

    @model_validator(mode="after")
    def _entry_has_unique_lists(self) -> FormulationEntry:
        if not self.source_excerpt.strip():
            raise ValueError("formulation entry source_excerpt must contain text")
        if not self.variables:
            raise ValueError("formulation entry requires variables")
        if len(self.variables) != len(set(self.variables)):
            raise ValueError("formulation entry contains duplicate variables")
        return self

    def as_feature(
        self, *, source_start_line: int, source_end_line: int
    ) -> FormulationFeature:
        return FormulationFeature(
            title=self.title,
            constraint_expression=self.constraint_expression,
            variables=self.variables,
            source_start_line=source_start_line,
            source_end_line=source_end_line,
            source_excerpt=self.source_excerpt,
        )


class FormulationResponse(CoreModel):
    objective_summary: NonEmptyText
    features: tuple[FormulationEntry, ...]


class FormulationValidationError(ValueError):
    def __init__(self, failure: ValidationFailure) -> None:
        self.failure = failure
        self.codes = failure.codes
        super().__init__("formulation semantic failure: " + ", ".join(self.codes))


def number_source(source: str) -> str:
    if not isinstance(source, str):
        raise TypeError("source must be text")
    return "".join(
        f"{line_number:04d}: {line}"
        for line_number, line in enumerate(source.splitlines(keepends=True), 1)
    )


def _unnumber_source(numbered_source: str) -> str:
    unnumbered: list[str] = []
    for line in numbered_source.splitlines(keepends=True):
        match = _NUMBERED_LINE.match(line)
        if match is None:
            unnumbered.append(line)
        else:
            prefix_length = match.start("text")
            unnumbered.append(line[prefix_length:])
    return "".join(unnumbered)


def _source_lines(source: str) -> list[str]:
    return source.splitlines()


def _contains_identifier(text: str, identifier: str) -> bool:
    return (
        re.search(
            rf"(?<![\w!]){re.escape(identifier)}(?![\w!])",
            text,
        )
        is not None
    )


def _ordered_failure(codes: Iterable[str]) -> ValidationFailure | None:
    ordered: list[str] = []
    for code in codes:
        if code not in ordered:
            ordered.append(code)
    return ValidationFailure(tuple(ordered)) if ordered else None


def _comparable(line: str) -> str:
    return re.sub(r"^\s*\d{4}:\s?", "", line).strip()


def _locate_excerpt(excerpt: str, lines: Sequence[str]) -> tuple[int, int] | None:
    rows = [_comparable(row) for row in excerpt.split("\n")]
    while rows and not rows[-1]:
        rows.pop()
    if not rows:
        return None
    comparable = [_comparable(line) for line in lines]
    span = len(rows)
    matches = [
        position
        for position in range(len(comparable) - span + 1)
        if comparable[position : position + span] == rows
    ]
    if len(matches) != 1:
        return None
    return matches[0] + 1, matches[0] + span


def validate_formulation_response(
    response: FormulationResponse,
    input_: FormulationInput,
    *,
    source_text: str | None = None,
) -> ValidationFailure | None:
    if not isinstance(response, FormulationResponse):
        raise TypeError("response must be a FormulationResponse")
    if not isinstance(input_, FormulationInput):
        raise TypeError("input_ must be a FormulationInput")
    source = (
        _unnumber_source(input_.numbered_source)
        if source_text is None
        else source_text
    )
    lines = _source_lines(source)
    expected = tuple(feature.feature_id for feature in input_.public_features)
    entries = response.features
    codes: list[str] = []
    if not isinstance(entries, (tuple, list)):
        codes.append("formulation_response_not_ordered")
        return _ordered_failure(codes)
    entry_ids = tuple(entry.feature_id for entry in entries)
    if len(entry_ids) != len(set(entry_ids)):
        codes.append("formulation_duplicate_feature")
    unknown = [feature_id for feature_id in entry_ids if feature_id not in expected]
    if unknown:
        codes.append("formulation_unknown_feature")
    missing = [feature_id for feature_id in expected if feature_id not in entry_ids]
    if missing:
        codes.append("formulation_missing_feature")
    if entry_ids != expected and not unknown and not missing:
        codes.append("formulation_feature_order_mismatch")

    for entry in entries:
        located = _locate_excerpt(entry.source_excerpt, lines)
        if located is None:
            codes.append("formulation_excerpt_mismatch")
            continue
        start, end = located
        expected_excerpt = "\n".join(lines[start - 1 : end])
        if any(
            not _contains_identifier(expected_excerpt, variable)
            for variable in entry.variables
        ):
            codes.append("formulation_unknown_variable")
    return _ordered_failure(codes)


def _canonical(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_replace(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _signature(input_: FormulationInput) -> list[dict[str, object]]:
    return [
        {
            "feature_id": feature.feature_id,
            "constraint_count": feature.constraint_count,
        }
        for feature in input_.public_features
    ]


def _metadata(
    input_: FormulationInput,
    source_sha256: str,
    map_sha256: str,
) -> dict[str, object]:
    return {
        "source_id": input_.source_id,
        "source_language": input_.source_language,
        "objective_sense": input_.objective_sense,
        "source_sha256": source_sha256,
        "map_sha256": map_sha256,
        "feature_signature": _signature(input_),
    }


def _read_json(path: Path) -> object | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _read_utf8_exact(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _load_cache(
    directory: Path,
    input_: FormulationInput,
    source: str,
    source_sha256: str,
) -> FormulationMap | None:
    source_path = directory / "source.jl"
    metadata_path = directory / "source.json"
    map_path = directory / "formulation_map.json"
    if not all(path.is_file() for path in (source_path, metadata_path, map_path)):
        return None
    try:
        if _read_utf8_exact(source_path) != source:
            return None
        map_bytes = map_path.read_bytes()
        encoded_map = map_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    metadata = _read_json(metadata_path)
    map_sha256 = hashlib.sha256(map_bytes).hexdigest()
    expected_metadata = _metadata(input_, source_sha256, map_sha256)
    if metadata != expected_metadata:
        return None
    try:
        formulation = FormulationMap.model_validate_json(encoded_map)
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if (
        formulation.source_id != input_.source_id
        or formulation.source_language != input_.source_language
        or formulation.objective_sense != input_.objective_sense
        or formulation.objective_expression != input_.objective_expression
        or formulation.source_sha256.lower() != source_sha256
        or set(formulation.features)
        != {feature.feature_id for feature in input_.public_features}
    ):
        return None
    entries = tuple(
        FormulationEntry(
            feature_id=feature_id,
            title=formulation.features[feature_id].title,
            constraint_expression=(
                formulation.features[feature_id].constraint_expression
            ),
            variables=formulation.features[feature_id].variables,
            source_excerpt=formulation.features[feature_id].source_excerpt,
        )
        for feature_id in (
            feature.feature_id for feature in input_.public_features
        )
    )
    if validate_formulation_response(
        FormulationResponse(
            objective_summary=formulation.objective_summary,
            features=entries,
        ),
        input_,
        source_text=source,
    ) is not None:
        return None
    return formulation


def persist_formulation_cache(
    input_: FormulationInput,
    formulation: FormulationMap,
    artifact_dir: str | Path,
) -> None:
    if not isinstance(input_, FormulationInput):
        raise TypeError("input_ must be a FormulationInput")
    if not isinstance(formulation, FormulationMap):
        raise TypeError("formulation must be a FormulationMap")
    source = _unnumber_source(input_.numbered_source)
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    expected_ids = tuple(feature.feature_id for feature in input_.public_features)
    if (
        formulation.source_id != input_.source_id
        or formulation.source_language != input_.source_language
        or formulation.objective_sense != input_.objective_sense
        or formulation.objective_expression != input_.objective_expression
        or formulation.source_sha256.lower() != source_sha256
        or tuple(formulation.features) != expected_ids
    ):
        raise ValueError("formulation map does not match supplied input")
    response = FormulationResponse(
        objective_summary=formulation.objective_summary,
        features=tuple(
            FormulationEntry(
                feature_id=feature_id,
                title=formulation.features[feature_id].title,
                constraint_expression=formulation.features[
                    feature_id
                ].constraint_expression,
                variables=formulation.features[feature_id].variables,
                source_excerpt=formulation.features[feature_id].source_excerpt,
            )
            for feature_id in expected_ids
        ),
    )
    failure = validate_formulation_response(response, input_, source_text=source)
    if failure is not None:
        raise FormulationValidationError(failure)

    directory = Path(artifact_dir) / "formulation"
    directory.mkdir(parents=True, exist_ok=True)
    map_bytes = (_canonical(formulation.model_dump(mode="json")) + "\n").encode(
        "utf-8"
    )
    map_sha256 = hashlib.sha256(map_bytes).hexdigest()
    _atomic_replace(directory / "formulation_map.json", map_bytes)
    _atomic_replace(directory / "source.jl", source.encode("utf-8"))
    _atomic_replace(
        directory / "source.json",
        (_canonical(_metadata(input_, source_sha256, map_sha256)) + "\n").encode(
            "utf-8"
        ),
    )


class FormulationAgent:
    def __init__(
        self,
        client: ReasoningClient | StructuredReasoningClient | None = None,
        *,
        reasoning_client: ReasoningClient | StructuredReasoningClient | None = None,
        prompt_file: str | Path | None = None,
    ) -> None:
        if client is None:
            client = reasoning_client
        if client is None:
            raise TypeError("FormulationAgent requires a reasoning client")
        self._client = client
        self._prompt_file = (
            Path(prompt_file)
            if prompt_file is not None
            else Path(__file__).resolve().parents[1] / "prompts" / "formulation.txt"
        )

    def analyze(
        self, input: FormulationInput, artifact_dir: str | Path
    ) -> FormulationMap:
        if not isinstance(input, FormulationInput):
            raise TypeError("input must be a FormulationInput")
        source = _unnumber_source(input.numbered_source)
        if not source:
            raise ValueError("formulation source cannot be empty")
        source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
        directory = Path(artifact_dir) / "formulation"
        directory.mkdir(parents=True, exist_ok=True)
        cached = _load_cache(directory, input, source, source_sha256)
        if cached is not None:
            return cached
        request_options: dict[str, object] = {}
        if isinstance(self._client, StructuredReasoningClient):
            request_options["post_parse_validator"] = lambda response: (
                failure.codes
                if (
                    failure := validate_formulation_response(
                        response, input, source_text=source
                    )
                )
                is not None
                else ()
            )
        try:
            response = self._client.request(
                phase="formulation",
                prompt_name="formulation",
                payload=input,
                response_model=FormulationResponse,
                artifact_dir=directory,
                **request_options,
            )
        except ReasoningFailure:
            raise
        if not isinstance(response, FormulationResponse):
            raise TypeError("formulation agent received an invalid response model")
        failure = validate_formulation_response(response, input, source_text=source)
        if failure is not None:
            raise FormulationValidationError(failure)
        source_lines = _source_lines(source)
        supplied = {item.feature_id: item for item in input.public_features}
        features: dict[SafeId, FormulationFeature] = {}
        for entry in response.features:
            span = _locate_excerpt(entry.source_excerpt, source_lines)
            if span is None:
                raise FormulationValidationError(
                    ValidationFailure(("formulation_excerpt_mismatch",))
                )
            supplied_entry = supplied.get(entry.feature_id)
            features[entry.feature_id] = entry.as_feature(
                source_start_line=span[0],
                source_end_line=span[1],
            ).model_copy(
                update={
                    "index_sets": (
                        supplied_entry.index_sets if supplied_entry else None
                    ),
                    "constraint_count": (
                        supplied_entry.constraint_count if supplied_entry else None
                    ),
                    **(
                        {"constraint_expression": supplied_entry.constraint_expression}
                        if supplied_entry
                        else {}
                    ),
                }
            )
        formulation = FormulationMap(
            source_id=input.source_id,
            source_sha256=source_sha256,
            source_language=input.source_language,
            objective_sense=input.objective_sense,
            objective_summary=response.objective_summary,
            objective_expression=input.objective_expression,
            features=features,
        )
        persist_formulation_cache(input, formulation, artifact_dir)
        return formulation


__all__ = [
    "FormulationAgent",
    "FormulationEntry",
    "FormulationInput",
    "FormulationMap",
    "FormulationPublicFeature",
    "FormulationResponse",
    "FormulationValidationError",
    "number_source",
    "persist_formulation_cache",
    "resolve_formulation_source",
    "validate_formulation_response",
]


def resolve_formulation_source(
    repo_root: Path, instance: Mapping[str, object]
) -> Path:
    if not isinstance(repo_root, Path):
        repo_root = Path(repo_root)
    if not isinstance(instance, Mapping):
        raise TypeError("instance must be a mapping")
    root = repo_root.resolve(strict=False)
    if not root.is_dir():
        raise ValueError("repo_root must be an existing directory")
    if instance.get("formulation_source") is not None:
        raise ValueError("formulation_source overrides are unsupported")
    paper_id = instance.get("paper_id")
    domain = instance.get("domain")
    if (
        not isinstance(paper_id, str)
        or not paper_id
        or _SAFE_COMPONENT.fullmatch(paper_id) is None
        or not isinstance(domain, str)
        or not domain
        or _SAFE_COMPONENT.fullmatch(domain) is None
    ):
        raise ValueError("instance paper_id/domain are unsafe")
    import sys
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from benchmarks.registry import get as get_benchmark
    try:
        candidate = get_benchmark(paper_id, root=root).model_path
    except KeyError as error:
        raise ValueError("formulation source is missing or not a file") from error
    normalized = Path(os.path.abspath(candidate))
    resolved = normalized.resolve(strict=False)
    if normalized != resolved:
        raise ValueError("formulation source path contains a symlink")
    try:
        normalized.relative_to(root)
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError("formulation source escapes repo_root") from error
    if not normalized.is_file():
        raise ValueError("formulation source is missing or not a file")
    try:
        _read_utf8_exact(normalized)
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError("formulation source is not valid UTF-8") from error
    return normalized
