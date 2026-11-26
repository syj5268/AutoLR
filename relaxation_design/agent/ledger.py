from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TypeVar

from pydantic import ValidationError

from .models import (
    CoreModel,
    Observation,
    RelaxationProposal,
    RelaxationSelection,
    ResearchContext,
    Shortlist,
)


_PHASE_MODELS: dict[str, type[CoreModel]] = {
    "proposal": RelaxationProposal,
    "shortlist": Shortlist,
    "selection": RelaxationSelection,
    "observation": Observation,
}
_PHASE_ORDER = (
    "context",
    "proposal",
    "shortlist",
    "selection",
    "observation",
)
_PHASE_STATUS = {
    "context": "READY",
    "proposal": "PROPOSAL_MADE",
    "shortlist": "SHORTLIST_MADE",
    "selection": "SELECTION_MADE",
    "observation": "ROUND_COMPLETE",
}
_CLOSED_FAILURE_CODES = {
    "invalid_json",
    "schema_validation_error",
    "candidate_not_unseen",
    "candidate_not_shortlisted",
    "shortlist_repeats_a_candidate",
    "shortlist_wrong_size",
    "proposed_relaxation_already_measured",
    "proposed_feature_unknown",
    "proposed_relaxation_complete",
    "proposal_repeats_a_relaxation",
    "proposal_wrong_size",
    "invalid_selection",
    "no_unseen_candidate",
    "prompt_error",
    "payload_error",
    "response_model_error",
    "unknown_phase",
    "configuration_error",
    "schema_error",
    "transport_error",
    "execution_error",
    "unknown_failure",
    "formulation_response_not_ordered",
    "formulation_duplicate_feature",
    "formulation_unknown_feature",
    "formulation_missing_feature",
    "formulation_feature_order_mismatch",
    "formulation_excerpt_mismatch",
    "formulation_unknown_variable",
}
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_. :-]*$")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")

ModelT = TypeVar("ModelT", bound=CoreModel)


@dataclass(frozen=True, slots=True)
class RoundRecord:
    round_index: int
    path: Path

    @property
    def round_dir(self) -> Path:
        return self.path

    @property
    def context_path(self) -> Path:
        return self.path / "context.json"

    @property
    def failure_path(self) -> Path:
        return self.path / "failure.json"

    def artifact_path(self, phase: str) -> Path:
        if phase not in _PHASE_ORDER:
            raise ValueError(f"unknown artifact phase: {phase!r}")
        return self.path / f"{phase}.json"


class RoundLedger:
    def __init__(
        self,
        attempt_run_dir: str | os.PathLike[str],
        domain_name: str,
        run_id: str,
    ) -> None:
        self.attempt_run_dir = Path(attempt_run_dir)
        self.domain_name = self._validate_component(domain_name, "domain_name")
        self.run_id = self._validate_component(run_id, "run_id")
        self.root = self.root_path(
            self.attempt_run_dir,
            self.domain_name,
            self.run_id,
        )
        self.rounds_root = self.root / "rounds"
        self.blocked_contexts_path = self.root / "blocked_contexts.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def root_path(
        cls,
        attempt_run_dir: str | os.PathLike[str],
        domain_name: str,
        run_id: str,
    ) -> Path:
        domain = cls._validate_component(domain_name, "domain_name")
        run = cls._validate_component(run_id, "run_id")
        return Path(attempt_run_dir) / "agent" / domain / run

    @staticmethod
    def _validate_component(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty path component")
        cleaned = value.strip()
        if cleaned in {".", ".."} or "/" in cleaned or "\\" in cleaned:
            raise ValueError(f"{name} must be a safe path component")
        if not _SAFE_COMPONENT.fullmatch(cleaned):
            raise ValueError(f"{name} contains unsafe characters")
        return cleaned

    @staticmethod
    def _round_index(round_index: int) -> int:
        if isinstance(round_index, bool) or not isinstance(round_index, int):
            raise TypeError("round_index must be an integer")
        if round_index < 1:
            raise ValueError("round_index must be positive")
        return round_index

    def _round_path(self, round_index: int) -> Path:
        index = self._round_index(round_index)
        return self.rounds_root / f"round_{index:03d}"

    def round_path(self, round_index: int) -> Path:
        return self._round_path(round_index)

    def _record(self, round_index: int) -> RoundRecord:
        return RoundRecord(
            self._round_index(round_index), self._round_path(round_index)
        )

    @staticmethod
    def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
        return (
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
            + b"\n"
        )

    @classmethod
    def model_sha256(cls, model: CoreModel) -> str:
        payload = model.model_dump(mode="json")
        return hashlib.sha256(cls._canonical_bytes(payload)).hexdigest()

    @classmethod
    def context_sha256(cls, context: ResearchContext) -> str:
        return cls.model_sha256(context)

    context_hash = context_sha256

    @staticmethod
    def _model_validate(model_type: type[ModelT], value: object) -> ModelT:
        if isinstance(value, model_type):
            return value
        if isinstance(value, Mapping):
            try:
                encoded = json.dumps(value, ensure_ascii=False)
                return model_type.model_validate_json(encoded)
            except (TypeError, ValueError, ValidationError) as exc:
                raise ValueError(
                    f"invalid {model_type.__name__} artifact: {exc}"
                ) from exc
        raise TypeError(
            f"artifact must be {model_type.__name__} or a mapping, got "
            f"{type(value).__name__}"
        )

    @staticmethod
    def _atomic_create(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        temp_path: Path | None = None
        try:
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=str(path.parent),
            )
            temp_path = Path(temp_name)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temp_path, path)
            os.unlink(temp_path)
            temp_path = None
            try:
                directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            except OSError:
                directory_fd = None
            if directory_fd is not None:
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass

    def open_round(
        self,
        round_index: int,
        context: ResearchContext,
    ) -> RoundRecord:
        context = self._model_validate(ResearchContext, context)
        index = self._round_index(round_index)
        if context.domain_name != self.domain_name or context.run_id != self.run_id:
            raise ValueError("context does not match ledger domain_name/run_id")
        record = self._record(index)
        record.path.mkdir(parents=True, exist_ok=True)
        context_path = record.context_path
        other_artifacts = [
            record.artifact_path(phase)
            for phase in _PHASE_ORDER[1:]
            if record.artifact_path(phase).exists()
        ]
        if not context_path.exists() and other_artifacts:
            raise ValueError("round contains non-contiguous artifacts without context")
        if context_path.exists() or context_path.is_symlink():
            stored = self._read_model(context_path, ResearchContext, "context")
            if stored != context:
                raise FileExistsError(context_path)
            return record
        context_digest = self.context_sha256(context)
        if self.context_is_blocked(context_digest):
            raise ValueError("context is blocked after a previous failure")
        self._atomic_create(
            context_path,
            self._canonical_bytes(context.model_dump(mode="json")),
        )
        return record

    def _check_record(self, round_: RoundRecord | int) -> RoundRecord:
        if isinstance(round_, int) and not isinstance(round_, bool):
            return self._record(round_)
        if not isinstance(round_, RoundRecord):
            raise TypeError("round must be a RoundRecord or round index")
        expected = self._round_path(round_.round_index)
        if round_.path != expected:
            raise ValueError("round handle is not owned by this ledger")
        return round_

    @staticmethod
    def _read_model(path: Path, model_type: type[ModelT], phase: str) -> ModelT:
        try:
            return model_type.model_validate_json(path.read_text(encoding="utf-8"))
        except (
            OSError,
            json.JSONDecodeError,
            ValidationError,
            TypeError,
            ValueError,
        ) as exc:
            raise ValueError(f"invalid {phase} artifact at {path}") from exc

    def _validate_prefix(self, record: RoundRecord) -> str:
        exists = {phase: record.artifact_path(phase).exists() for phase in _PHASE_ORDER}
        if not exists["context"]:
            if any(exists[phase] for phase in _PHASE_ORDER[1:]):
                raise ValueError("non-contiguous artifacts: context is missing")
            return "READY"
        self._read_model(record.context_path, ResearchContext, "context")
        last = "context"
        missing_seen = False
        for phase in _PHASE_ORDER[1:]:
            if exists[phase]:
                if missing_seen:
                    raise ValueError(f"non-contiguous artifacts before {phase}")
                model_type = _PHASE_MODELS[phase]
                self._read_model(record.artifact_path(phase), model_type, phase)
                last = phase
            else:
                missing_seen = True
        return _PHASE_STATUS[last]

    def resume_phase(self, round_index: int) -> str:
        return self._validate_prefix(self._record(round_index))

    phase = resume_phase

    def read(
        self,
        round_: RoundRecord | int,
        phase: str,
    ) -> CoreModel:
        record = self._check_record(round_)
        if phase == "context":
            return self._read_model(record.context_path, ResearchContext, phase)
        model_type = _PHASE_MODELS.get(phase)
        if model_type is None:
            raise ValueError(f"unknown artifact phase: {phase!r}")
        return self._read_model(record.artifact_path(phase), model_type, phase)

    def write(
        self,
        round_: RoundRecord | int,
        phase: str,
        artifact: object,
    ) -> CoreModel:
        if phase not in _PHASE_MODELS:
            raise ValueError(f"unknown writable artifact phase: {phase!r}")
        record = self._check_record(round_)
        model_type = _PHASE_MODELS[phase]
        model = self._model_validate(model_type, artifact)
        self._validate_prefix(record)
        phase_index = _PHASE_ORDER.index(phase)
        previous_phase = _PHASE_ORDER[phase_index - 1]
        previous_path = record.artifact_path(previous_phase)
        if previous_phase == "context":
            previous_path = record.context_path
        if not previous_path.exists():
            raise ValueError(
                f"cannot write {phase}: preceding {previous_phase} artifact is missing"
            )
        if phase == "selection":
            shortlist = self._read_model(
                record.artifact_path("shortlist"), Shortlist, "shortlist"
            )
            if (
                not isinstance(model, RelaxationSelection)
                or model.candidate_id not in shortlist.candidate_ids
            ):
                raise ValueError("selection did not choose from its own shortlist")
        if phase == "observation":
            selection = self._read_model(
                record.artifact_path("selection"), RelaxationSelection, "selection"
            )
            if (
                not isinstance(model, Observation)
                or model.candidate_id != selection.candidate_id
            ):
                raise ValueError("observation does not describe the selected candidate")
        target = record.artifact_path(phase)
        self._atomic_create(
            target,
            self._canonical_bytes(model.model_dump(mode="json")),
        )
        return model

    @staticmethod
    def _raw_response_sha256(raw_response: object) -> str:
        if isinstance(raw_response, str):
            payload = raw_response.encode("utf-8", errors="replace")
        else:
            try:
                payload = json.dumps(
                    raw_response,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
            except (TypeError, ValueError):
                payload = repr(raw_response).encode("utf-8", errors="replace")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _safe_hash(
        value: str | None, name: str, *, required: bool = False
    ) -> str | None:
        if value is None:
            if required:
                raise ValueError(f"{name} is required")
            return None
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise ValueError(f"{name} must be a SHA-256 hex digest")
        return value.lower()

    @staticmethod
    def _safe_codes(codes: object) -> tuple[str, ...]:
        if isinstance(codes, str):
            values = (codes,)
        else:
            try:
                values = tuple(codes)  # type: ignore[arg-type]
            except TypeError:
                values = ()
        safe = tuple(
            code
            for code in values
            if isinstance(code, str) and code in _CLOSED_FAILURE_CODES
        )
        return safe or ("unknown_failure",)

    @staticmethod
    def _safe_paths(paths: object) -> tuple[str, ...]:
        if isinstance(paths, str):
            values = (paths,)
        else:
            try:
                values = tuple(paths)  # type: ignore[arg-type]
            except TypeError:
                values = ()
        return tuple(
            path
            for path in values
            if isinstance(path, str)
            and path
            and ".." not in path
            and "/" not in path
            and "\\" not in path
            and len(path) <= 200
        )

    def write_failure(
        self,
        round_: RoundRecord | int,
        *,
        phase: str,
        category: str,
        codes: tuple[str, ...],
        raw_response: str,
        context_sha256: str,
        safe_paths: tuple[str, ...] = (),
        request_sha256: str | None = None,
        prompt_sha256: str | None = None,
        schema_sha256: str | None = None,
        block_context: bool = True,
    ) -> Path:
        record = self._check_record(round_)
        if phase not in _PHASE_ORDER[1:]:
            raise ValueError("failure phase must name a reasoning/artifact phase")
        if not record.context_path.exists():
            raise ValueError("cannot record failure without persisted context")
        persisted_context = self._read_model(
            record.context_path, ResearchContext, "context"
        )
        actual_context_hash = self.context_sha256(persisted_context)
        requested_context_hash = self._safe_hash(
            context_sha256, "context_sha256", required=True
        )
        if requested_context_hash != actual_context_hash:
            raise ValueError("context hash does not match persisted context")
        safe_context_hash = actual_context_hash
        if isinstance(category, str) and category in {"provider", "provider_error"}:
            safe_category = "transport"
        elif isinstance(category, str) and category in {
            "schema",
            "semantic",
            "transport",
            "execution",
            "evaluation",
            "unknown",
        }:
            safe_category = category
        else:
            safe_category = "unknown"
        receipt: dict[str, Any] = {
            "category": safe_category,
            "codes": self._safe_codes(codes),
            "context_sha256": safe_context_hash,
            "phase": phase,
            "raw_response": None,
            "raw_response_sha256": self._raw_response_sha256(raw_response),
            "safe_paths": self._safe_paths(safe_paths),
        }
        if safe_category == "transport":
            receipt["error_class"] = "transport_error"
        for field, value in (
            ("request_sha256", request_sha256),
            ("prompt_sha256", prompt_sha256),
            ("schema_sha256", schema_sha256),
        ):
            safe_value = self._safe_hash(value, field)
            if safe_value is not None:
                receipt[field] = safe_value
        self._atomic_create(
            record.failure_path,
            self._canonical_bytes(receipt),
        )
        if block_context:
            blocked_entry = {
                "context_sha256": safe_context_hash,
                "phase": phase,
                "round": record.round_index,
            }
            self.blocked_contexts_path.parent.mkdir(parents=True, exist_ok=True)
            with self.blocked_contexts_path.open("a", encoding="utf-8") as handle:
                handle.write(self._canonical_bytes(blocked_entry).decode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
        return record.failure_path

    def context_is_blocked(self, context_sha256: str) -> bool:
        digest = self._safe_hash(context_sha256, "context_sha256", required=True)
        if not self.blocked_contexts_path.exists():
            return False
        try:
            lines = self.blocked_contexts_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return False
        for line in lines:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, Mapping) and entry.get("context_sha256") == digest:
                return True
        return False


__all__ = ["RoundLedger", "RoundRecord"]
