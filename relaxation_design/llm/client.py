from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import yaml

_MODULE_DIR = Path(__file__).resolve().parent

_BACKENDS = {
    "anthropic": "anthropic_config.yaml",
    "openai": "config.yaml",
}

type JsonValue = (
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
)
type JsonObject = dict[str, JsonValue]


class ResponseSchema(TypedDict):
    name: str
    strict: bool
    schema: JsonObject


class LLMError(RuntimeError):
    pass


def backend_name(cfg: dict[str, Any]) -> str:
    return str(
        ((cfg.get("candidates") or {}).get("llm") or {}).get("backend", "anthropic")
    )


def resolved_backend_config(
    cfg: dict[str, Any], backend: str | None = None
) -> dict[str, Any]:
    name = backend or backend_name(cfg)
    yaml_name = _BACKENDS.get(name)
    if yaml_name is None:
        raise LLMError(
            f"Unknown llm backend {name!r}; expected one of {sorted(_BACKENDS)}"
        )
    path = _MODULE_DIR / yaml_name
    try:
        with path.open(encoding="utf-8") as handle:
            resolved = yaml.safe_load(handle)
    except OSError as exc:
        raise LLMError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(resolved, dict):
        raise LLMError(f"{path} must contain a YAML mapping")
    override = ((cfg.get("candidates") or {}).get("llm") or {}).get(name) or {}
    resolved.update(override)
    resolved["_backend"] = name
    return resolved


def chat(
    messages: list[dict[str, str]],
    *,
    cfg: dict[str, Any],
    backend_cfg: dict[str, Any] | None = None,
    json_response: bool = True,
    response_schema: ResponseSchema | None = None,
    timeout_seconds: float | None = None,
) -> str:
    content, _usage = chat_with_usage(
        messages,
        cfg=cfg,
        backend_cfg=backend_cfg,
        json_response=json_response,
        response_schema=response_schema,
        timeout_seconds=timeout_seconds,
    )
    return content


def chat_with_usage(
    messages: list[dict[str, str]],
    *,
    cfg: dict[str, Any],
    backend_cfg: dict[str, Any] | None = None,
    json_response: bool = True,
    response_schema: ResponseSchema | None = None,
    timeout_seconds: float | None = None,
) -> tuple[str, dict[str, str | int]]:
    resolved = backend_cfg or resolved_backend_config(cfg)
    name = str(resolved.get("_backend", backend_name(cfg)))

    if name == "anthropic":
        from . import anthropic as backend
    elif name == "openai":
        from . import openai as backend
    else:  # pragma: no cover
        raise LLMError(f"Unknown llm backend {name!r}")

    kwargs: dict[str, Any] = {
        "json_response": json_response,
        "response_schema": response_schema,
        "timeout_seconds": timeout_seconds,
    }
    try:
        with_usage = getattr(backend, "chat_with_usage", None)
        if with_usage is not None:
            content, usage = with_usage(messages, resolved, **kwargs)
        else:
            content, usage = backend.chat(messages, resolved, **kwargs), {}
    except LLMError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LLMError(
            f"{name} backend call failed: {type(exc).__name__}: {exc}"
        ) from exc
    if not content or not content.strip():
        raise LLMError(f"{name} backend returned an empty response")
    record: dict[str, str | int] = {"backend": name}
    model = resolved.get("model")
    if isinstance(model, str) and model:
        record["model"] = model
    record.update(usage)
    return content, record
