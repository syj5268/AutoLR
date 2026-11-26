from __future__ import annotations

import os
import re
from types import MappingProxyType
from typing import Any, Mapping

from .client import LLMError, ResponseSchema


_SAFE_PROVIDER_OBJECT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,255}$")


def _api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise LLMError(
            "ANTHROPIC_API_KEY is not set. Export it before using the anthropic "
            "LLM backend."
        )
    return key


def _client(resolved_cfg: Mapping[str, Any]) -> Any:
    key = _api_key()
    import anthropic as anthropic_sdk

    return anthropic_sdk.Anthropic(
        api_key=key,
        base_url=resolved_cfg.get("base_url"),
    )


def _messages_for_api(
    messages: list[dict[str, str]],
) -> tuple[str, list[dict[str, str]]]:
    if len(messages) < 2:
        raise ValueError("messages must contain system instructions and user input")
    first = messages[0]
    if (
        not isinstance(first, Mapping)
        or first.get("role") != "system"
        or not isinstance(first.get("content"), str)
        or not first["content"].strip()
    ):
        raise ValueError("messages must start with non-empty system instructions")

    turns: list[dict[str, str]] = []
    for message in messages[1:]:
        if (
            not isinstance(message, Mapping)
            or message.get("role") not in ("user", "assistant")
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(
                "messages after the system instruction must be user input "
                "or an earlier assistant answer"
            )
        turns.append({"role": message["role"], "content": message["content"]})
    if turns[0]["role"] != "user" or turns[-1]["role"] != "user":
        raise ValueError(
            "messages after the system instruction must start and end with user input"
        )
    return first["content"], turns


def _schema_output_config(response_schema: Mapping[str, object]) -> dict[str, Any]:
    schema = response_schema.get("schema")
    if not isinstance(schema, Mapping):
        raise ValueError("response_schema must contain a schema mapping")
    from anthropic import transform_schema

    return {
        "format": {
            "type": "json_schema",
            "schema": transform_schema(dict(schema)),
        }
    }


def _nonnegative_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _cache_control(value: object) -> dict[str, str] | None:
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "off", "none")):
        return None
    if value == "1h":
        return {"type": "ephemeral", "ttl": "1h"}
    if value == "5m":
        return {"type": "ephemeral"}
    raise ValueError("prompt_cache_ttl must be '1h', '5m' or null")


def _transport_failure(error: BaseException) -> str:
    names = {item.__name__ for item in type(error).__mro__}
    if "RateLimitError" in names:
        return "rate_limit"
    if "APITimeoutError" in names or "TimeoutException" in names:
        return "timeout"
    if "APIConnectionError" in names or "ConnectError" in names:
        return "connection"
    if "APIStatusError" in names:
        return "status"
    return "unknown"


def _response_value(response: object, key: str) -> object:
    if isinstance(response, Mapping):
        return response.get(key)
    return getattr(response, key, None)


def _metadata(response: object) -> dict[str, str | int]:
    result: dict[str, str | int] = {}
    response_id = _response_value(response, "id")
    if (
        isinstance(response_id, str)
        and _SAFE_PROVIDER_OBJECT_ID.fullmatch(response_id)
    ):
        result["response_id"] = response_id

    usage = _response_value(response, "usage")
    for field in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ):
        value = _response_value(usage, field)
        count = _nonnegative_int(value)
        if count is not None:
            result[field] = count
    return result


def _extract_text(response: object) -> str:
    output_text = _response_value(response, "output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    content = _response_value(response, "content")
    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        return ""

    text_blocks: list[str] = []
    for block in content:
        block_type = _response_value(block, "type")
        block_text = _response_value(block, "text")
        if block_type == "text" and isinstance(block_text, str):
            text_blocks.append(block_text)
    return text_blocks[-1] if text_blocks else ""


def _positive_int(value: object, *, default: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


class AnthropicTransport:
    def __init__(
        self,
        resolved_cfg: Mapping[str, Any],
        *,
        client: Any | None = None,
    ) -> None:
        model = resolved_cfg.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Anthropic transport requires a model")
        self._cfg = dict(resolved_cfg)
        self._max_tokens = _positive_int(
            self._cfg.get("max_tokens", 4096),
            default=4096,
            name="max_tokens",
        )
        self._cache_control = _cache_control(self._cfg.get("prompt_cache_ttl", "1h"))
        self._client = client if client is not None else _client(self._cfg)
        self._response_metadata: dict[str, str | int] = {}

    @property
    def response_metadata(self) -> Mapping[str, str | int]:
        return MappingProxyType(dict(self._response_metadata))

    def _output_config(self, response_schema: Mapping[str, object]) -> dict[str, Any]:
        output_config = _schema_output_config(response_schema)
        reasoning_effort = self._cfg.get("reasoning_effort")
        if isinstance(reasoning_effort, str) and reasoning_effort.strip():
            output_config["effort"] = reasoning_effort
        return output_config

    def _request_kwargs(
        self,
        messages: list[dict[str, str]],
        *,
        response_schema: Mapping[str, object] | None,
        timeout_seconds: float | None,
    ) -> dict[str, Any]:
        instructions, turns = _messages_for_api(messages)
        kwargs: dict[str, Any] = {
            "model": str(self._cfg["model"]),
            "max_tokens": self._max_tokens,
            "system": (
                instructions
                if self._cache_control is None
                else [
                    {
                        "type": "text",
                        "text": instructions,
                        "cache_control": dict(self._cache_control),
                    }
                ]
            ),
            "messages": turns,
        }
        if response_schema is not None:
            kwargs["output_config"] = self._output_config(response_schema)
        if timeout_seconds is not None:
            kwargs["timeout"] = timeout_seconds
        return kwargs

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_schema: Mapping[str, object] | None,
        timeout_seconds: float | None,
    ) -> str:
        self._response_metadata = {}
        kwargs = self._request_kwargs(
            messages,
            response_schema=response_schema,
            timeout_seconds=timeout_seconds,
        )
        try:
            response = self._client.messages.create(**kwargs)
        except Exception as error:
            failure = _transport_failure(error)
            self._response_metadata = {"transport_failure": failure}
            raise LLMError(f"anthropic request failed: {failure}") from None

        self._response_metadata = _metadata(response)
        output = _extract_text(response)
        if not output.strip():
            raise LLMError("anthropic Messages returned an empty response")
        return output

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_schema: Mapping[str, object],
        timeout_seconds: float,
    ) -> str:
        return self._chat(
            messages,
            response_schema=response_schema,
            timeout_seconds=timeout_seconds,
        )


def chat(
    messages: list[dict[str, str]],
    resolved_cfg: Mapping[str, Any],
    *,
    json_response: bool = True,
    response_schema: ResponseSchema | None = None,
    timeout_seconds: float | None = None,
) -> str:
    content, _usage = chat_with_usage(
        messages,
        resolved_cfg,
        json_response=json_response,
        response_schema=response_schema,
        timeout_seconds=timeout_seconds,
    )
    return content


def chat_with_usage(
    messages: list[dict[str, str]],
    resolved_cfg: Mapping[str, Any],
    *,
    json_response: bool = True,
    response_schema: ResponseSchema | None = None,
    timeout_seconds: float | None = None,
) -> tuple[str, dict[str, str | int]]:
    del json_response
    transport = AnthropicTransport(resolved_cfg)
    content = transport._chat(
        messages,
        response_schema=response_schema,
        timeout_seconds=timeout_seconds,
    )
    return content, dict(transport.response_metadata)


__all__ = ["AnthropicTransport", "chat", "chat_with_usage"]
