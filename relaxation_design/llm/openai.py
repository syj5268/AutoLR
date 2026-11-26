from __future__ import annotations

import os
import re
from typing import Any, Mapping

from .client import LLMError, ResponseSchema

_SAFE_RESPONSE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,255}$")


def _api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise LLMError(
            "OPENAI_API_KEY is not set. Export it before using the openai LLM backend, "
            "e.g.: export OPENAI_API_KEY=sk-..."
        )
    return key


def _client(resolved_cfg: dict[str, Any]):
    import openai as openai_sdk

    return openai_sdk.OpenAI(api_key=_api_key(), base_url=resolved_cfg.get("base_url"))


def chat(
    messages: list[dict[str, str]],
    resolved_cfg: dict[str, Any],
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


def _field(value: object, key: str) -> object:
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def chat_completions_usage(response: object) -> dict[str, str | int]:
    result: dict[str, str | int] = {}
    response_id = _field(response, "id")
    if isinstance(response_id, str) and _SAFE_RESPONSE_ID.fullmatch(response_id):
        result["response_id"] = response_id
    usage = _field(response, "usage")
    if usage is None:
        return result
    for source, target in (
        ("prompt_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        count = _nonnegative_int(_field(usage, source))
        if count is not None:
            result[target] = count
    for details, source, target in (
        ("completion_tokens_details", "reasoning_tokens", "reasoning_tokens"),
        ("prompt_tokens_details", "cached_tokens", "cache_read_input_tokens"),
    ):
        count = _nonnegative_int(_field(_field(usage, details), source))
        if count is not None:
            result[target] = count
    return result


def chat_with_usage(
    messages: list[dict[str, str]],
    resolved_cfg: dict[str, Any],
    *,
    json_response: bool = True,
    response_schema: ResponseSchema | None = None,
    timeout_seconds: float | None = None,
) -> tuple[str, dict[str, str | int]]:
    kwargs: dict[str, Any] = {
        "model": str(resolved_cfg["model"]),
        "messages": messages,
    }
    reasoning_effort = resolved_cfg.get("reasoning_effort")
    if isinstance(reasoning_effort, str) and reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    else:
        kwargs["temperature"] = float(resolved_cfg.get("temperature", 0.2))
    if response_schema is not None:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": response_schema,
        }
    elif json_response:
        kwargs["response_format"] = {"type": "json_object"}
    if timeout_seconds is not None:
        kwargs["timeout"] = timeout_seconds
    response = _client(resolved_cfg).chat.completions.create(**kwargs)
    return response.choices[0].message.content or "", chat_completions_usage(
        response
    )


def _responses_messages(
    messages: list[dict[str, str]],
) -> tuple[str, list[dict[str, str]]]:
    if len(messages) < 2:
        raise ValueError("messages must contain system instructions and user input")
    first = messages[0]
    if (
        not isinstance(first, dict)
        or first.get("role") != "system"
        or not isinstance(first.get("content"), str)
        or not first["content"].strip()
    ):
        raise ValueError("messages must start with non-empty system instructions")
    inputs: list[dict[str, str]] = []
    for message in messages[1:]:
        if (
            not isinstance(message, dict)
            or message.get("role") != "user"
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError("messages after the system instruction must be user input")
        inputs.append({"role": "user", "content": message["content"]})
    return first["content"], inputs


def _nonnegative_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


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


class ResponsesTransport:
    def __init__(
        self,
        resolved_cfg: Mapping[str, Any],
        *,
        client: Any | None = None,
    ) -> None:
        model = resolved_cfg.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("OpenAI Responses transport requires a model")
        self._cfg = dict(resolved_cfg)
        self._client = client if client is not None else _client(self._cfg)
        self._response_metadata: dict[str, str | int] = {}

    @property
    def response_metadata(self) -> Mapping[str, str | int]:
        return dict(self._response_metadata)

    @staticmethod
    def _metadata(response: object) -> dict[str, str | int]:
        result: dict[str, str | int] = {}
        response_id = getattr(response, "id", None)
        if isinstance(response_id, str) and response_id:
            result["response_id"] = response_id
        usage = getattr(response, "usage", None)
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            value = _nonnegative_int(getattr(usage, field, None))
            if value is not None:
                result[field] = value
        return result

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_schema: Mapping[str, object],
        timeout_seconds: float,
    ) -> str:
        instructions, inputs = _responses_messages(messages)
        kwargs: dict[str, Any] = {
            "model": str(self._cfg["model"]),
            "instructions": instructions,
            "input": inputs,
            "text": {
                "format": {
                    "type": "json_schema",
                    **dict(response_schema),
                }
            },
            "truncation": "disabled",
            "store": False,
            "timeout": timeout_seconds,
        }
        reasoning_effort = self._cfg.get("reasoning_effort")
        if isinstance(reasoning_effort, str) and reasoning_effort:
            kwargs["reasoning"] = {"effort": reasoning_effort}
        self._response_metadata = {}
        try:
            response = self._client.responses.create(**kwargs)
        except Exception as error:
            self._response_metadata["transport_failure"] = _transport_failure(error)
            raise
        self._response_metadata = self._metadata(response)
        output = getattr(response, "output_text", None)
        if not isinstance(output, str) or not output.strip():
            raise LLMError("openai Responses returned an empty response")
        return output


class ChatCompletionsTransport:
    def __init__(
        self,
        resolved_cfg: Mapping[str, Any],
        *,
        client: Any | None = None,
    ) -> None:
        model = resolved_cfg.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("OpenAI Chat Completions transport requires a model")
        self._cfg = dict(resolved_cfg)
        self._client = client if client is not None else _client(self._cfg)
        self._response_metadata: dict[str, str | int] = {}

    @property
    def response_metadata(self) -> Mapping[str, str | int]:
        return dict(self._response_metadata)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_schema: Mapping[str, object],
        timeout_seconds: float,
    ) -> str:
        instructions, inputs = _responses_messages(messages)
        kwargs: dict[str, Any] = {
            "model": str(self._cfg["model"]),
            "messages": [{"role": "system", "content": instructions}, *inputs],
            "response_format": {"type": "json_schema", "json_schema": dict(response_schema)},
            "timeout": timeout_seconds,
        }
        reasoning_effort = self._cfg.get("reasoning_effort")
        if isinstance(reasoning_effort, str) and reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        else:
            kwargs["temperature"] = float(self._cfg.get("temperature", 0.2))
        self._response_metadata = {}
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as error:
            self._response_metadata["transport_failure"] = _transport_failure(error)
            raise
        self._response_metadata = chat_completions_usage(response)
        choices = getattr(response, "choices", None) or []
        output = getattr(getattr(choices[0], "message", None), "content", None) if choices else None
        if not isinstance(output, str) or not output.strip():
            raise LLMError("openai Chat Completions returned an empty response")
        return output
