from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .models import CoreModel

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject = dict[str, JsonValue]
ModelT = TypeVar("ModelT", bound=BaseModel)


_CLOSED_REJECTION_CODES = frozenset(
    {
        "invalid_json",
        "schema_validation_error",
        "transport_error",
        "prompt_error",
        "schema_error",
        "payload_error",
        "response_model_error",
        "unknown_phase",
        "configuration_error",
        "candidate_not_unseen",
        "candidate_not_shortlisted",
        "shortlist_repeats_a_candidate",
        "shortlist_wrong_size",
        "proposal_repeats_a_relaxation",
        "proposal_wrong_size",
        "proposed_feature_unknown",
        "proposed_relaxation_complete",
        "proposed_relaxation_already_measured",
        "invalid_selection",
        "formulation_response_not_ordered",
        "formulation_duplicate_feature",
        "formulation_unknown_feature",
        "formulation_missing_feature",
        "formulation_feature_order_mismatch",
        "formulation_excerpt_mismatch",
        "formulation_unknown_variable",
    }
)
_SAFE_PROMPT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_SAFE_PROVIDER_OBJECT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,255}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_VALID_PHASES = frozenset({"formulation", "proposal", "selection"})
_TRANSPORT_FAILURES = frozenset(
    {"rate_limit", "timeout", "connection", "status", "unknown"}
)
_INVALID_PHASE_TOKEN = "invalid"


def _receipt_phase(value: object) -> str:
    return (
        value
        if isinstance(value, str) and value in _VALID_PHASES
        else _INVALID_PHASE_TOKEN
    )


class ChatTransport(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_schema: Mapping[str, object],
        timeout_seconds: float,
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class CallReceipt:
    root: Path
    paths: tuple[Path, Path, Path, Path, Path]

    @property
    def path(self) -> Path:
        return self.root


class ReasoningFailure(RuntimeError):
    def __init__(
        self,
        codes: tuple[str, ...] | list[str] | str,
        *,
        category: str = "reasoning",
        receipt: CallReceipt | None = None,
    ) -> None:
        self.codes = _closed_codes(codes)
        self.category = (
            category
            if category
            in {
                "reasoning",
                "transport",
                "schema",
                "prompt",
                "payload",
            }
            else "reasoning"
        )
        self.receipt = receipt
        super().__init__(f"{self.category} failure: {', '.join(self.codes)}")

    @property
    def code(self) -> str:
        return self.codes[0]

    @property
    def failure_code(self) -> str:
        return self.code


@dataclass(frozen=True, slots=True)
class Redactor:
    secrets: tuple[str, ...] = ()
    sensitive_keys: frozenset[str] = frozenset(
        {
            "authorization",
            "auth",
            "apikey",
            "api_key",
            "token",
            "access_token",
            "refresh_token",
            "secret",
            "password",
            "cookie",
            "set_cookie",
            "headers",
            "header",
            "error",
            "message",
            "body",
            "content",
            "raw_response",
            "provider",
            "credential",
        }
    )

    @classmethod
    def from_environment(cls) -> Redactor:
        values: list[str] = []
        for name, value in os.environ.items():
            upper = name.upper()
            if (
                "API_KEY" in upper
                or upper.endswith("_TOKEN")
                or "SECRET" in upper
                or "PASSWORD" in upper
                or upper.endswith("_AUTH")
            ) and value:
                values.append(value)
        return cls(secrets=tuple(dict.fromkeys(values)))

    def scrub_text(self, value: str) -> str:
        text = value
        for secret in self.secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        text = re.sub(
            r"(?i)(bearer\s+)[^\s,;]+",
            r"\1[REDACTED]",
            text,
        )
        text = re.sub(
            r"(?i)((?:api[_-]?key|token|secret|password)\s*[:=]\s*)[^\s,;}]+",
            r"\1[REDACTED]",
            text,
        )
        return text


def redactor_without_env() -> Redactor:
    return Redactor(secrets=())


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _closed_codes(codes: tuple[str, ...] | list[str] | str) -> tuple[str, ...]:
    values = (codes,) if isinstance(codes, str) else tuple(codes)
    result: list[str] = []
    for value in values:
        if value in _CLOSED_REJECTION_CODES and value not in result:
            result.append(value)
    return tuple(result) or ("schema_validation_error",)


REPAIR_GUIDANCE: dict[str, str] = {
    "invalid_json": "Return one JSON object and nothing else: no prose, no code fence.",
    "schema_validation_error": (
        "One field broke the declared JSON schema. Re-read the schema and return "
        "every required field with the declared type."
    ),
    "candidate_not_unseen": (
        "`candidate_id` must be copied verbatim from one entry of `candidates` "
        "in the request payload. A candidate listed only in `history` has "
        "already been evaluated and cannot be selected again."
    ),
    "candidate_not_shortlisted": (
        "`candidate_id` must be one of the candidates in `shortlist`. The round "
        "already narrowed the field; choose between those."
    ),
    "shortlist_repeats_a_candidate": (
        "Each entry of `candidates` must name a different candidate."
    ),
    "shortlist_wrong_size": (
        "Return exactly the number of candidates the request asked for, no more "
        "and no fewer."
    ),
    "proposed_feature_unknown": (
        "Every entry of `relaxed_features` must be a feature ID that appears in "
        "`formulation`. Copy the IDs verbatim; do not invent or abbreviate one."
    ),
    "proposed_relaxation_complete": (
        "Do not relax every family in `formulation`. Each proposal must leave "
        "at least one family in the LR subproblem."
    ),
    "proposal_repeats_a_relaxation": (
        "Each proposal must name a different set of features. Two entries that "
        "relax the same families are one proposal written twice."
    ),
    "proposed_relaxation_already_measured": (
        "A set of features that appears in `history` has already been evaluated "
        "and cannot be proposed again. Its result is there to build on, not to "
        "buy a second time."
    ),
    "proposal_wrong_size": (
        "Return at least two relaxations and no more than `proposal_size`. Two "
        "is the floor because one leaves nothing to choose between; do not pad "
        "to the ceiling with variations of one idea."
    ),
    "invalid_selection": (
        "Return `candidate_id` copied from `candidates` and one non-empty "
        "`reason`."
    ),
    "formulation_excerpt_mismatch": (
        "The excerpt does not occur exactly once in the supplied source. Copy "
        "the complete literal span, keeping or dropping the `NNNN: ` display "
        "prefix consistently on every line."
    ),
}


DEFAULT_LIVE_MAX_ATTEMPTS = 4


def resolve_max_attempts(
    config: Mapping[str, Any] | None,
    *,
    default: int = DEFAULT_LIVE_MAX_ATTEMPTS,
) -> int:
    llm = config.get("llm") if isinstance(config, Mapping) else None
    value = llm.get("max_attempts") if isinstance(llm, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return default
    return value


def _schema_error_fields(
    error: BaseException,
    response_model: type[BaseModel],
) -> tuple[str, ...]:
    if not isinstance(error, ValidationError):
        return ()
    declared = set(response_model.model_fields)
    fields: list[str] = []
    for detail in error.errors():
        location = detail.get("loc") or ()
        name = str(location[0]) if location else ""
        if name in declared and name not in fields:
            fields.append(name)
    return tuple(fields)


def _repair_message(
    codes: tuple[str, ...],
    fields: tuple[str, ...] = (),
) -> JsonObject:
    entries: list[JsonValue] = []
    for code in codes:
        entry: dict[str, JsonValue] = {"code": code}
        if code in REPAIR_GUIDANCE:
            entry["fix"] = REPAIR_GUIDANCE[code]
        if fields and code in {"schema_validation_error", "invalid_json"}:
            entry["fields"] = list(fields)
        entries.append(entry)
    return {"repair": entries}


def _sensitive_key(key: str, redactor: Redactor) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    if normalized in redactor.sensitive_keys:
        return True
    return any(
        part in normalized
        for part in (
            "authorization",
            "api_key",
            "token",
            "password",
            "secret",
            "credential",
            "cookie",
            "header",
            "raw_response",
        )
    )


def _resolve_schema(node: object, root: Mapping[str, Any]) -> Mapping[str, Any]:
    current = node
    seen: set[str] = set()
    while isinstance(current, Mapping) and isinstance(current.get("$ref"), str):
        reference = str(current["$ref"])
        if reference in seen or not reference.startswith("#/"):
            return {}
        seen.add(reference)
        resolved: object = root
        for component in reference[2:].split("/"):
            if not isinstance(resolved, Mapping):
                return {}
            resolved = resolved.get(component)
        current = resolved
    return current if isinstance(current, Mapping) else {}


def _schema_options(
    node: object, root: Mapping[str, Any]
) -> tuple[Mapping[str, Any], ...]:
    resolved = _resolve_schema(node, root)
    options = resolved.get("anyOf") or resolved.get("oneOf")
    if not isinstance(options, list):
        return (resolved,)
    return tuple(_resolve_schema(item, root) for item in options)


def _schema_scrub(
    value: object,
    schema: object,
    root: Mapping[str, Any],
    redactor: Redactor,
    *,
    key: str | None = None,
) -> JsonValue | None:
    if key is not None and _sensitive_key(key, redactor):
        return None
    options = _schema_options(schema, root)
    if value is None:
        return None
    if any(option.get("type") == "object" for option in options) or any(
        "properties" in option or "additionalProperties" in option for option in options
    ):
        option = next(
            (
                candidate
                for candidate in options
                if candidate.get("type") == "object"
                or "properties" in candidate
                or "additionalProperties" in candidate
            ),
            options[0] if options else {},
        )
        if not isinstance(value, Mapping):
            return None
        properties = option.get("properties")
        additional = option.get("additionalProperties")
        result: dict[str, JsonValue] = {}
        for name, item in value.items():
            field = str(name)
            if _sensitive_key(field, redactor):
                continue
            if isinstance(properties, Mapping) and field in properties:
                cleaned = _schema_scrub(
                    item, properties[field], root, redactor, key=field
                )
            elif additional is not False and additional is not None:
                cleaned = _schema_scrub(item, additional, root, redactor, key=field)
            else:
                continue
            if cleaned is not None:
                result[field] = cleaned
        return result
    if any(option.get("type") == "array" for option in options):
        option = next(
            (candidate for candidate in options if candidate.get("type") == "array"),
            options[0] if options else {},
        )
        if not isinstance(value, (list, tuple)):
            return None
        item_schema = option.get("items", {})
        return [
            cleaned
            for item in value
            if (cleaned := _schema_scrub(item, item_schema, root, redactor)) is not None
        ]
    if isinstance(value, (str, int, float, bool)):
        return redactor.scrub_text(str(value)) if isinstance(value, str) else value
    return None


def _schema_for_model(response_model: type[BaseModel]) -> dict[str, Any]:
    schema = json.loads(
        json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    )

    def normalize(node: object) -> None:
        if isinstance(node, Mapping):
            if isinstance(node, dict):
                node.pop("default", None)
                properties = node.get("properties")
                pattern_properties = node.get("patternProperties")
                if isinstance(properties, Mapping):
                    node["additionalProperties"] = False
                    node["required"] = sorted(str(name) for name in properties)
                elif isinstance(pattern_properties, Mapping) and pattern_properties:
                    value_schemas = list(pattern_properties.values())
                    node.pop("patternProperties", None)
                    node.pop("propertyNames", None)
                    node["additionalProperties"] = (
                        value_schemas[0]
                        if len(value_schemas) == 1
                        else {"anyOf": value_schemas}
                    )
                elif (
                    node.get("type") == "object" and "additionalProperties" not in node
                ):
                    node["additionalProperties"] = False
                for child in node.values():
                    normalize(child)
        elif isinstance(node, list):
            for child in node:
                normalize(child)

    normalize(schema)
    return schema


def _safe_request(request: object) -> JsonObject:
    if not isinstance(request, Mapping):
        return {}
    messages = request.get("messages")
    safe_messages: list[JsonObject] = []
    if isinstance(messages, (list, tuple)):
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            role = message.get("role")
            content = message.get("content")
            if isinstance(role, str) and isinstance(content, str):
                safe_messages.append(
                    {
                        "role": role
                        if role in {"system", "user", "assistant"}
                        else "unknown",
                        "content_sha256": sha256_text(content),
                        "content_length": len(content),
                    }
                )
    phase = request.get("phase")
    safe: JsonObject = {
        "phase": _receipt_phase(phase) if isinstance(phase, str) else None,
        "message_count": len(safe_messages),
        "messages": safe_messages,
    }
    metadata = request.get("metadata")
    if isinstance(metadata, Mapping):
        for name in ("prompt_sha256", "schema_sha256", "context_sha256"):
            digest = metadata.get(name)
            if isinstance(digest, str) and _SHA256.fullmatch(digest):
                safe[name] = digest
    return safe


def _safe_validation(validation: object) -> JsonObject:
    status = "failed"
    codes: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()
    if isinstance(validation, Mapping):
        if validation.get("status") == "passed":
            status = "passed"
        raw_codes = validation.get("codes", ())
        codes = _closed_codes(raw_codes) if raw_codes else ()
        raw_paths = validation.get("safe_paths", ())
        if isinstance(raw_paths, str):
            raw_paths = (raw_paths,)
        if isinstance(raw_paths, (list, tuple)):
            paths = tuple(
                path
                for path in raw_paths
                if isinstance(path, str)
                and len(path) <= 200
                and ".." not in path
                and "/" not in path
                and "\\" not in path
            )
    result: JsonObject = {"status": status}
    if codes:
        result["codes"] = list(codes)
    if paths:
        result["safe_paths"] = list(paths)
    return result


_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _transport_metadata(transport: object) -> JsonObject:
    value = getattr(transport, "response_metadata", None)
    if not isinstance(value, Mapping):
        return {}
    result: JsonObject = {}
    item = value.get("response_id")
    if isinstance(item, str) and _SAFE_PROVIDER_OBJECT_ID.fullmatch(item):
        result["response_id"] = item
    for key in _USAGE_KEYS:
        item = value.get(key)
        if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
            result[key] = item
    transport_failure = value.get("transport_failure")
    if transport_failure in _TRANSPORT_FAILURES:
        result["transport_failure"] = transport_failure
    return result


def _safe_metadata(
    metadata: Mapping[str, Any] | None,
    *,
    status: str,
    redactor: Redactor,
) -> JsonObject:
    values = metadata or {}
    provider = values.get("provider")
    model = values.get("model")
    reasoning_effort = values.get("reasoning_effort")
    duration_ms = values.get("duration_ms", 0)
    prompt_hash = values.get("prompt_sha256")
    schema_hash = values.get("schema_sha256")
    context_hash = values.get("context_sha256")

    def digest(value: object) -> str | None:
        return value if isinstance(value, str) and _SHA256.fullmatch(value) else None

    result: JsonObject = {
        "provider": (
            redactor.scrub_text(provider) if isinstance(provider, str) else None
        ),
        "model": redactor.scrub_text(model) if isinstance(model, str) else None,
        "reasoning_effort": (
            redactor.scrub_text(reasoning_effort)
            if isinstance(reasoning_effort, str)
            else None
        ),
        "prompt_sha256": digest(prompt_hash),
        "schema_sha256": digest(schema_hash),
        "context_sha256": digest(context_hash),
        "duration_ms": (
            duration_ms
            if isinstance(duration_ms, (int, float)) and duration_ms >= 0
            else 0
        ),
        "status": status if status in {"passed", "failed"} else "failed",
    }
    item = values.get("response_id")
    if isinstance(item, str) and _SAFE_PROVIDER_OBJECT_ID.fullmatch(item):
        result["response_id"] = item
    for key in _USAGE_KEYS:
        item = values.get(key)
        if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
            result[key] = item
    transport_failure = values.get("transport_failure")
    if transport_failure in _TRANSPORT_FAILURES:
        result["transport_failure"] = transport_failure
    return result


def _atomic_write(path: Path, text: str) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def write_call_receipt(
    output_dir: str | os.PathLike[str],
    *,
    request: object,
    raw_response: str | None,
    validation: object,
    parsed_response: object | None = None,
    metadata: Mapping[str, Any] | None = None,
    error: BaseException | None = None,
    redactor: Redactor | None = None,
    response_schema: Mapping[str, Any] | None = None,
) -> CallReceipt:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    scrubber = redactor or Redactor.from_environment()
    failed = error is not None or not (
        isinstance(validation, Mapping) and validation.get("status") == "passed"
    )
    status = "failed" if failed else "passed"

    safe_request = _safe_request(request)
    schema_root: Mapping[str, Any] | None = response_schema
    if isinstance(schema_root, Mapping) and isinstance(
        schema_root.get("schema"), Mapping
    ):
        schema_root = schema_root["schema"]
    safe_model: JsonValue | None = None
    if parsed_response is not None:
        if schema_root is not None:
            safe_model = _schema_scrub(
                parsed_response,
                schema_root,
                schema_root,
                scrubber,
            )
        else:
            safe_model = None
    safe_raw = ""
    if error is None and raw_response is not None and schema_root is not None:
        try:
            decoded = json.loads(raw_response)
        except (TypeError, json.JSONDecodeError):
            decoded = None
        if decoded is not None:
            scrubbed = _schema_scrub(decoded, schema_root, schema_root, scrubber)
            if scrubbed is not None:
                safe_raw = _canonical(scrubbed) + "\n"

    safe_meta = _safe_metadata(metadata, status=status, redactor=scrubber)
    safe_validation = _safe_validation(validation)
    names = (
        "request.json",
        "raw_response.txt",
        "parsed_response.json",
        "validation.json",
        "metadata.json",
    )
    paths = tuple(root / name for name in names)
    _atomic_write(paths[0], _canonical(safe_request) + "\n")
    _atomic_write(paths[1], safe_raw)
    _atomic_write(
        paths[2],
        _canonical(safe_model if safe_model is not None else None) + "\n",
    )
    _atomic_write(paths[3], _canonical(safe_validation) + "\n")
    _atomic_write(paths[4], _canonical(safe_meta) + "\n")
    return CallReceipt(root=root, paths=paths)  # type: ignore[arg-type]


class StructuredReasoningClient:
    def __init__(
        self,
        *,
        transport: ChatTransport,
        redactor: Redactor | None = None,
        prompt_root: str | os.PathLike[str] | None = None,
        prompt_file: str | os.PathLike[str] | None = None,
        cfg: Mapping[str, Any] | None = None,
        backend_cfg: Mapping[str, Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        timeout_seconds: float = 120.0,
        max_attempts: int = 2,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._transport = transport
        self._redactor = redactor or Redactor.from_environment()
        self._prompt_root = (
            Path(prompt_root)
            if prompt_root is not None
            else Path(__file__).resolve().parent / "prompts"
        )
        self._prompt_file = Path(prompt_file) if prompt_file is not None else None
        self._cfg = cfg
        self._backend_cfg = backend_cfg
        self._provider = provider
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._timeout_seconds = float(timeout_seconds)
        self._max_attempts = int(max_attempts)
        self.calls: list[dict[str, Any]] = []

    def _prompt_path(self, prompt_name: str) -> Path:
        if self._prompt_file is not None:
            return self._prompt_file
        if not isinstance(prompt_name, str) or not _SAFE_PROMPT.fullmatch(prompt_name):
            raise ValueError("prompt_name must be a safe prompt identifier")
        filename = prompt_name if prompt_name.endswith(".txt") else f"{prompt_name}.txt"
        return self._prompt_root / filename

    def _prompt_text(self, prompt_name: str) -> str:
        path = self._prompt_path(prompt_name)
        prompt_text = path.read_text(encoding="utf-8").strip()
        if path.name != "formulation.txt":
            return prompt_text
        common_path = path.with_name("formulation_common.txt")
        common_text = common_path.read_text(encoding="utf-8").strip()
        return "\n\n".join(part for part in (common_text, prompt_text) if part)

    def _knowledge_text(self, phase: str) -> str:
        if phase not in {"proposal", "selection"}:
            return ""
        root = (
            self._prompt_file.parent
            if self._prompt_file is not None
            else self._prompt_root
        )
        path = root / "knowledge.txt"
        try:
            return path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""

    def _resolved_metadata(self) -> JsonObject:
        cfg = self._cfg or {}
        llm = (
            cfg.get("candidates", {}).get("llm", {}) if isinstance(cfg, Mapping) else {}
        )
        provider = self._provider or (
            llm.get("backend", "anthropic") if isinstance(llm, Mapping) else None
        )
        backend = self._backend_cfg or {}
        if provider is None and isinstance(backend, Mapping):
            configured_provider = backend.get("_backend")
            provider = (
                configured_provider if isinstance(configured_provider, str) else None
            )
        model = self._model or (
            backend.get("model") if isinstance(backend, Mapping) else None
        )
        reasoning = self._reasoning_effort
        if reasoning is None and isinstance(backend, Mapping):
            value = backend.get("reasoning_effort")
            reasoning = value if isinstance(value, str) else None
        return {
            "provider": provider if isinstance(provider, str) else None,
            "model": str(model) if model is not None else None,
            "reasoning_effort": reasoning,
        }

    @staticmethod
    def _payload_json(payload: object) -> JsonValue:
        if isinstance(payload, BaseModel):
            return payload.model_dump(mode="json")
        if isinstance(payload, Mapping):
            return json.loads(json.dumps(payload, ensure_ascii=False))
        raise TypeError("payload must be a Pydantic model or JSON mapping")

    _USAGE_COUNTS = (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "reasoning_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )

    def _record_call(self, transport: ChatTransport, phase: str, prompt_name: str,
                     attempt: int, duration_sec: float, *, failed: bool = False) -> None:
        call: dict[str, Any] = {
            "phase": phase, "prompt": prompt_name, "attempt": attempt,
            "duration_sec": round(duration_sec, 3),
        }
        if failed:
            call["failed"] = True
        metadata = getattr(transport, "response_metadata", None)
        if isinstance(metadata, Mapping):
            for key in ("response_id", *self._USAGE_COUNTS):
                value = metadata.get(key)
                if value is not None:
                    call[key] = value
        model = getattr(transport, "model", None) or self._model
        if isinstance(model, str) and model:
            call["model"] = model
        self.calls.append(call)

    def _invoke(
        self,
        transport: ChatTransport,
        messages: list[dict[str, str]],
        *,
        schema: Mapping[str, Any],
        timeout_seconds: float,
        phase: str = "",
        prompt_name: str = "",
        attempt: int = 1,
    ) -> str:
        started = time.monotonic()
        try:
            result = transport.chat(
                messages,
                response_schema=schema,
                timeout_seconds=timeout_seconds,
            )
        except BaseException:
            self._record_call(transport, phase, prompt_name, attempt,
                              time.monotonic() - started, failed=True)
            raise
        self._record_call(transport, phase, prompt_name, attempt, time.monotonic() - started)
        if not isinstance(result, str):
            raise TypeError("transport returned a non-text response")
        return result

    @staticmethod
    def _response_codes(raw: str) -> tuple[str, ...]:
        try:
            json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return ("invalid_json",)
        return ("schema_validation_error",)

    def _call_dir(self, artifact_dir: Path, phase: str) -> Path:
        return artifact_dir / "llm_calls" / _receipt_phase(phase) / uuid.uuid4().hex

    def request(
        self,
        *,
        phase: str,
        prompt_name: str,
        payload: CoreModel | BaseModel | Mapping[str, Any],
        response_model: type[ModelT],
        artifact_dir: str | os.PathLike[str],
        repair_feedback: tuple[str, ...] = (),
        post_parse_validator: Callable[[ModelT], tuple[str, ...] | list[str] | None]
        | None = None,
    ) -> ModelT:
        if not isinstance(phase, str) or phase not in _VALID_PHASES:
            raise ReasoningFailure(("unknown_phase",), category="schema")
        started = time.monotonic()
        call_dir = self._call_dir(Path(artifact_dir), phase)
        request_data: JsonObject = {}
        schema_envelope: dict[str, Any] = {}
        raw_response: str | None = None
        parsed: ModelT | None = None
        failure_codes: tuple[str, ...] = ()
        failure_error: BaseException | None = None
        try:
            if not isinstance(response_model, type) or not issubclass(
                response_model, BaseModel
            ):
                raise TypeError("response_model must be a Pydantic model class")
            payload_value = self._payload_json(payload)
            schema = _schema_for_model(response_model)
            schema_envelope = {
                "name": f"{phase}_response",
                "strict": True,
                "schema": schema,
            }
            prompt_text = self._prompt_text(prompt_name)
            if not prompt_text:
                raise ValueError("prompt file is empty")
            knowledge_text = self._knowledge_text(phase)
            if knowledge_text:
                prompt_text = (
                    f"# Background knowledge\n{knowledge_text}\n\n"
                    f"# Task instructions\n{prompt_text}"
                )
            system_prompt = (
                f"{prompt_text}\n\n# Required JSON schema\n"
                "Return exactly one JSON object matching this schema:\n"
                f"{_canonical(schema)}"
            )
            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _canonical(payload_value)},
            ]
            initial_feedback = _closed_codes(repair_feedback) if repair_feedback else ()
            if initial_feedback:
                messages.append(
                    {
                        "role": "user",
                        "content": _canonical(_repair_message(initial_feedback)),
                    }
                )
            prompt_hash = sha256_text(system_prompt)
            schema_hash = sha256_json(schema)
            context_hash = sha256_json(payload_value)
            request_data = {
                "phase": phase,
                "messages": messages,
                "metadata": {
                    "prompt_sha256": prompt_hash,
                    "schema_sha256": schema_hash,
                    "context_sha256": context_hash,
                },
            }
            failure_fields: tuple[str, ...] = ()
            for attempt in range(self._max_attempts):
                current_messages = [dict(message) for message in messages]
                failure_fields = ()
                try:
                    raw_response = self._invoke(
                        self._transport,
                        current_messages,
                        schema=schema_envelope,
                        timeout_seconds=self._timeout_seconds,
                        phase=phase,
                        prompt_name=prompt_name,
                        attempt=attempt + 1,
                    )
                except Exception as error:
                    failure_codes = ("transport_error",)
                    failure_error = error
                    parsed = None
                else:
                    try:
                        json.loads(raw_response)
                        parsed = response_model.model_validate_json(raw_response)
                        if parsed is not None and post_parse_validator is not None:
                            try:
                                semantic_codes = post_parse_validator(parsed)
                            except Exception:
                                parsed = None
                                failure_codes = ("schema_error",)
                                failure_error = None
                            else:
                                if semantic_codes:
                                    parsed = None
                                    failure_codes = _closed_codes(semantic_codes)
                                    failure_error = None
                                else:
                                    failure_codes = ()
                    except (
                        json.JSONDecodeError,
                        ValidationError,
                        TypeError,
                        ValueError,
                    ) as parse_error:
                        parsed = None
                        failure_codes = self._response_codes(raw_response)
                        failure_fields = _schema_error_fields(
                            parse_error, response_model
                        )
                        failure_error = None
                if parsed is not None:
                    failure_codes = ()
                    break
                if attempt < self._max_attempts - 1:
                    messages.append(
                        {
                            "role": "user",
                            "content": _canonical(
                                _repair_message(failure_codes, failure_fields)
                            ),
                        }
                    )
                    continue
                break
            status = "passed" if parsed is not None else "failed"
            duration_ms = round((time.monotonic() - started) * 1000, 3)
            metadata = {
                **self._resolved_metadata(),
                **_transport_metadata(self._transport),
                "prompt_sha256": prompt_hash,
                "schema_sha256": schema_hash,
                "context_sha256": context_hash,
                "duration_ms": duration_ms,
                "status": status,
            }
            request_data["messages"] = messages
            receipt = write_call_receipt(
                call_dir,
                request=request_data,
                raw_response=raw_response,
                parsed_response=(
                    parsed.model_dump(mode="json") if parsed is not None else None
                ),
                validation={"status": status, "codes": failure_codes},
                metadata=metadata,
                error=failure_error,
                redactor=self._redactor,
                response_schema=schema_envelope,
            )
            if parsed is None:
                failure = ReasoningFailure(
                    failure_codes or ("schema_validation_error",),
                    category=(
                        "transport"
                        if failure_codes == ("transport_error",)
                        else "schema"
                    ),
                    receipt=receipt,
                )
                raise failure
            return parsed
        except ReasoningFailure:
            raise
        except Exception as error:
            if isinstance(error, FileNotFoundError):
                failure_codes = ("prompt_error",)
            elif isinstance(error, (TypeError, ValueError, ValidationError)):
                failure_codes = ("payload_error",)
            else:
                failure_codes = ("schema_error",)
            duration_ms = round((time.monotonic() - started) * 1000, 3)
            safe_meta = {
                **self._resolved_metadata(),
                "prompt_sha256": None,
                "schema_sha256": None,
                "context_sha256": None,
                "duration_ms": duration_ms,
                "status": "failed",
            }
            try:
                receipt = write_call_receipt(
                    call_dir,
                    request=request_data,
                    raw_response=None,
                    validation={"status": "failed", "codes": failure_codes},
                    metadata=safe_meta,
                    error=error,
                    redactor=self._redactor,
                    response_schema=schema_envelope or None,
                )
            except Exception:
                receipt = None
            failure = ReasoningFailure(
                failure_codes,
                category="prompt"
                if failure_codes == ("prompt_error",)
                else "reasoning",
                receipt=receipt,
            )
            raise failure


__all__ = [
    "ChatTransport",
    "CallReceipt",
    "ReasoningFailure",
    "Redactor",
    "StructuredReasoningClient",
    "TransportAdapter",
    "redactor_without_env",
    "sha256_json",
    "sha256_text",
    "write_call_receipt",
]

TransportAdapter = ChatTransport
