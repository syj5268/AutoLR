from __future__ import annotations

import json
import threading
import time
import uuid
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Type

from pydantic import BaseModel, ValidationError

MASKED_KEY = "***REDACTED***"

PROVIDERS = ("openai", "anthropic")
DEFAULT_MODELS = {"openai": "gpt-5.6-sol", "anthropic": "claude-opus-5-5"}
API_KEY_ENVS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOTENV_PATH = os.path.join(REPO_ROOT, ".env")

ANTHROPIC_EFFORTS = ("low", "medium", "high", "xhigh", "max")
ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS = 128000

PROMPT_CACHE_TTLS = (None, "5m", "1h")
DEFAULT_PROMPT_CACHE_TTL = "1h"
ANTHROPIC_PRICES_PER_MTOK = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20},
    "claude-opus-5": {"input": 5.0, "output": 25.0, "cache_read": 0.50},
}
CACHE_WRITE_MULTIPLIER = {"5m": 1.25, "1h": 2.0}
USAGE_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                      "cache_read_input_tokens", "cache_write_5m_input_tokens",
                      "cache_write_1h_input_tokens")


FORMAT_RETRY_REPLAY_LIMIT = 8000
FORMAT_RETRY_EXCERPT_CHARS = 1500


def _format_retry_messages(raw: str, schema_name: str,
                           error: str) -> list[dict[str, Any]]:
    instruction = (
        "Return ONLY a corrected JSON object that satisfies the schema. "
        "No markdown, no commentary.")
    if len(raw) <= FORMAT_RETRY_REPLAY_LIMIT:
        return [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": (
                "Your previous response was not valid for the required "
                f"JSON schema '{schema_name}'. Validation error:\n"
                f"{error}\n\n{instruction}")},
        ]
    n = FORMAT_RETRY_EXCERPT_CHARS
    omitted = len(raw) - 2 * n
    return [{"role": "user", "content": (
        "Your previous response was not valid for the required JSON schema "
        f"'{schema_name}'. Validation error:\n{error}\n\n"
        f"It was {len(raw)} characters long; only its beginning and end are "
        "shown below for locating the error. The omission marker is not part "
        "of your response.\n"
        f"--- beginning ---\n{raw[:n]}\n"
        f"[... {omitted} characters omitted ...]\n"
        f"--- end ---\n{raw[-n:]}\n\n"
        f"{instruction} Include the complete code again, not an excerpt.")}]


class LLMAPIError(Exception):
    pass


class LLMNonRetryableError(LLMAPIError):
    pass


class LLMRefusalError(LLMNonRetryableError):
    pass


class LLMFormatError(Exception):
    pass


@dataclass
class LLMCallResult:
    parsed: BaseModel
    raw_text: str
    request_id: str
    n_api_retries: int = 0
    n_format_retries: int = 0
    request_dump: dict[str, Any] = field(default_factory=dict)


def scrub_secret(text: str, secret: Optional[str]) -> str:
    if not secret or not text:
        return text
    return text.replace(secret, MASKED_KEY)


def anthropic_effort(reasoning_effort: Optional[str]) -> str:
    value = (reasoning_effort or "").strip().lower()
    if value in ANTHROPIC_EFFORTS:
        return value
    if value in ("", "none", "minimal"):
        return "low"
    raise ValueError(f"unsupported reasoning_effort for anthropic: {reasoning_effort!r}")


def api_key_file(provider: str) -> str:
    return os.path.join(os.path.expanduser("~"), ".config", "autolr",
                        f"{provider}_api_key")


def read_dotenv_value(name: str, path: Optional[str] = None) -> Optional[str]:
    path = DOTENV_PATH if path is None else path
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        m = re.fullmatch(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", line)
        if not m or m.group(1) != name:
            continue
        value = _unquote(m.group(2))
        if value:
            return value
    return None


def api_key_locations(provider: str) -> str:
    name = API_KEY_ENVS[provider]
    return (f"the {name} environment variable; a line {name}=<key> in {DOTENV_PATH}; "
            f"or the file {api_key_file(provider)}")


def resolve_provider_api_key(provider: str, explicit: Optional[str] = None,
                             env: Optional[dict] = None,
                             dotenv_path: Optional[str] = None,
                             key_file: Optional[str] = None) -> Optional[str]:
    if provider not in API_KEY_ENVS:
        raise ValueError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")
    if explicit and explicit.strip():
        return explicit.strip()
    name = API_KEY_ENVS[provider]
    env = os.environ if env is None else env
    for variable in (name, name.lower()):
        value = env.get(variable)
        if value and value.strip():
            return value.strip()
    value = read_dotenv_value(name, dotenv_path)
    if value:
        return value
    path = api_key_file(provider) if key_file is None else key_file
    try:
        with open(path, "r", encoding="utf-8") as f:
            value = parse_key_file_text(f.read())
    except OSError:
        return None
    return value or None


def parse_key_file_text(text: str) -> str:
    value = text.strip()
    m = re.fullmatch(r"(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*\s*=\s*(.*)", value,
                     flags=re.DOTALL)
    if m:
        value = m.group(1).strip()
    return _unquote(value)


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1].strip()
    return value


def anthropic_request_from_messages(
        messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    i = 0
    while i < len(messages) and messages[i].get("role") == "system":
        system_parts.append(str(messages[i].get("content") or ""))
        i += 1
    converted: list[dict[str, Any]] = []
    for m in messages[i:]:
        role = m.get("role")
        if role not in ("user", "assistant"):
            raise LLMNonRetryableError(
                f"unsupported message role for anthropic after the leading "
                f"system message(s): {role!r}")
        converted.append({"role": role, "content": m.get("content") or ""})
    if not converted or converted[-1]["role"] != "user":
        raise LLMNonRetryableError(
            "anthropic request must end with a user message "
            "(assistant prefill is rejected by this model)")
    return "\n\n".join(system_parts), converted


def anthropic_output_format(response_format: dict[str, Any]) -> dict[str, Any]:
    from anthropic import transform_schema

    if response_format.get("type") != "json_schema":
        raise LLMNonRetryableError(
            f"unsupported response_format type: {response_format.get('type')!r}")
    schema = response_format["json_schema"]["schema"]
    return {"type": "json_schema", "schema": transform_schema(dict(schema))}


_CACHE_MARK = "_cache_prefix"


def _plain_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = [{k: v for k, v in part.items() if k != _CACHE_MARK}
                       for part in content]
        out.append({**m, "content": content})
    return out


def _cache_control(ttl: Optional[str]) -> Optional[dict[str, str]]:
    if ttl is None:
        return None
    return {"type": "ephemeral", **({"ttl": "1h"} if ttl == "1h" else {})}


def _is_retryable_anthropic_error(exc: Exception) -> bool:
    import anthropic

    if isinstance(exc, (anthropic.BadRequestError, anthropic.AuthenticationError,
                        anthropic.PermissionDeniedError, anthropic.NotFoundError)):
        return False
    if isinstance(exc, anthropic.RateLimitError):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code >= 500 or exc.status_code in (408, 409)
    if isinstance(exc, (anthropic.APITimeoutError, anthropic.APIConnectionError)):
        return True
    return True


class LLMClient:
    def __init__(
        self,
        *,
        base_url: Optional[str],
        api_key: str,
        model: str,
        timeout: float = 600.0,
        reasoning_effort: str = "high",
        max_api_retries: int = 3,
        max_format_retries: int = 2,
        backoff_base_sec: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        transport: Optional[Callable[..., str]] = None,
        stream: bool = True,
        provider: str = "anthropic",
        max_output_tokens: int = ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        anthropic_client: Any = None,
        prompt_cache_ttl: Optional[str] = DEFAULT_PROMPT_CACHE_TTL,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")
        if prompt_cache_ttl not in PROMPT_CACHE_TTLS:
            raise ValueError(f"unknown prompt_cache_ttl {prompt_cache_ttl!r}; "
                             f"expected one of {PROMPT_CACHE_TTLS}")
        self.prompt_cache_ttl = prompt_cache_ttl
        self.usage_records: list[dict[str, Any]] = []
        self.provider = provider
        if provider == "anthropic":
            base_url = base_url or None
            anthropic_effort(reasoning_effort)
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.max_api_retries = max_api_retries
        self.max_format_retries = max_format_retries
        self.backoff_base_sec = backoff_base_sec
        self._sleep = sleep
        self._api_key = api_key
        self._transport = transport
        self._openai_client = None
        self._anthropic_client = anthropic_client
        self.max_output_tokens = max_output_tokens
        self._local = threading.local()
        self._client_lock = threading.Lock()
        self.stream = stream

    @property
    def last_response_meta(self) -> dict[str, Any]:
        meta = getattr(self._local, "response_meta", None)
        if meta is None:
            meta = self._local.response_meta = {}
        return meta

    @last_response_meta.setter
    def last_response_meta(self, value: dict[str, Any]) -> None:
        self._local.response_meta = value

    def masked_key(self) -> str:
        return MASKED_KEY

    def scrub(self, text: str) -> str:
        return scrub_secret(text, self._api_key)

    def describe(self) -> dict[str, Any]:
        info = {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "timeout_sec": self.timeout,
            "reasoning_effort": self.reasoning_effort,
            "stream": self.stream,
            "api_key": self.masked_key(),
        }
        if self.provider == "anthropic":
            info["effort"] = anthropic_effort(self.reasoning_effort)
            info["max_output_tokens"] = self.max_output_tokens
            info["thinking"] = "adaptive (parameter omitted)"
            info["prompt_cache_ttl"] = self.prompt_cache_ttl
        return info

    def usage_summary(self) -> dict[str, Any]:
        totals: dict[str, Any] = {"n_calls": len(self.usage_records)}
        for key in USAGE_TOKEN_FIELDS:
            totals[key] = sum(int(r.get(key) or 0) for r in self.usage_records)
        totals.update(provider=self.provider, model=self.model,
                      prompt_cache_ttl=self.prompt_cache_ttl)
        price = ANTHROPIC_PRICES_PER_MTOK.get(self.model) if self.provider == "anthropic" else None
        if price is None:
            totals["estimated_cost_usd"] = None
            return totals
        unsplit = totals["cache_creation_input_tokens"] - (
            totals["cache_write_5m_input_tokens"] + totals["cache_write_1h_input_tokens"])
        w5 = totals["cache_write_5m_input_tokens"] + (unsplit if self.prompt_cache_ttl == "5m" else 0)
        w1 = totals["cache_write_1h_input_tokens"] + (unsplit if self.prompt_cache_ttl != "5m" else 0)
        cost = (totals["input_tokens"] * price["input"]
                + totals["output_tokens"] * price["output"]
                + totals["cache_read_input_tokens"] * price["cache_read"]
                + w5 * price["input"] * CACHE_WRITE_MULTIPLIER["5m"]
                + w1 * price["input"] * CACHE_WRITE_MULTIPLIER["1h"]) / 1e6
        totals["estimated_cost_usd"] = round(cost, 4)
        totals["price_per_mtok"] = price
        return totals

    def _ensure_openai(self):
        with self._client_lock:
            return self._ensure_openai_locked()

    def _ensure_openai_locked(self):
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI(
                base_url=self.base_url,
                api_key=self._api_key,
                timeout=self.timeout,
                max_retries=0,
            )
        return self._openai_client

    def _ensure_anthropic(self):
        with self._client_lock:
            return self._ensure_anthropic_locked()

    def _ensure_anthropic_locked(self):
        if self._anthropic_client is None:
            import anthropic

            self._anthropic_client = anthropic.Anthropic(
                api_key=self._api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,
            )
        return self._anthropic_client

    def _anthropic_call(self, messages: list[dict], response_format: dict) -> str:
        system, converted = anthropic_request_from_messages(messages)
        cache = _cache_control(self.prompt_cache_ttl)
        for m in converted:
            if isinstance(m["content"], list):
                m["content"] = [
                    {**{k: v for k, v in part.items() if k != _CACHE_MARK},
                     **({"cache_control": dict(cache)}
                        if cache and part.get(_CACHE_MARK) else {})}
                    for part in m["content"]]
        output_config = {
            "format": anthropic_output_format(response_format),
            "effort": anthropic_effort(self.reasoning_effort),
        }
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": converted,
            "output_config": output_config,
        }
        if system:
            kwargs["system"] = (
                [{"type": "text", "text": system, "cache_control": dict(cache)}]
                if cache else system)
        client = self._ensure_anthropic()
        try:
            with client.messages.stream(**kwargs) as stream:
                msg = stream.get_final_message()
                request_id = (getattr(stream, "request_id", None)
                              or getattr(msg, "_request_id", None))
        except Exception as e:  # noqa: BLE001
            if _is_retryable_anthropic_error(e):
                raise
            raise LLMNonRetryableError(self.scrub(
                f"anthropic request rejected ({type(e).__name__}): {e}")) from None

        usage = getattr(msg, "usage", None)
        stop_reason = getattr(msg, "stop_reason", None)
        self.last_response_meta = {
            "provider": "anthropic",
            "provider_request_id": request_id,
            "response_model": getattr(msg, "model", None),
            "stop_reason": stop_reason,
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        }
        breakdown = getattr(usage, "cache_creation", None)
        if breakdown is not None:
            self.last_response_meta["cache_write_5m_input_tokens"] = getattr(
                breakdown, "ephemeral_5m_input_tokens", None)
            self.last_response_meta["cache_write_1h_input_tokens"] = getattr(
                breakdown, "ephemeral_1h_input_tokens", None)
        if stop_reason == "refusal":
            details = getattr(msg, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            explanation = getattr(details, "explanation", None) if details else None
            self.last_response_meta["refusal_category"] = category
            raise LLMRefusalError(self.scrub(
                f"anthropic refused the request (model={self.model}, "
                f"category={category}, request_id="
                f"{self.last_response_meta['provider_request_id']}): "
                f"{explanation or ''}"))
        text = "".join(block.text for block in (msg.content or [])
                       if getattr(block, "type", None) == "text")
        if stop_reason == "max_tokens":
            self.last_response_meta["truncated"] = True
            print(f"[llm] anthropic response hit max_tokens="
                  f"{self.max_output_tokens} (stop_reason=max_tokens); "
                  f"passing truncated text to format validation")
        return text

    def _reasoning_extra(self) -> dict:
        if not self.reasoning_effort or self.reasoning_effort == "none":
            return {}
        return {"extra_body": {"reasoning_effort": self.reasoning_effort}}

    def _raw_call(self, messages: list[dict], response_format: dict) -> str:
        if self.provider != "anthropic" or self._transport is not None:
            messages = _plain_messages(messages)
        if self._transport is not None:
            content = self._transport(
                messages=messages,
                response_format=response_format,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                timeout=self.timeout,
            )
        elif self.provider == "anthropic":
            content = self._anthropic_call(messages, response_format)
        elif self.stream:
            client = self._ensure_openai()
            chunks = client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format=response_format,
                stream=True,
                **self._reasoning_extra(),
            )
            parts: list[str] = []
            for chunk in chunks:
                if not getattr(chunk, "choices", None):
                    continue
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    parts.append(piece)
            content = "".join(parts)
        else:
            client = self._ensure_openai()
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format=response_format,
                **self._reasoning_extra(),
            )
            content = resp.choices[0].message.content
        return content if content is not None else ""

    def _call_with_api_retry(
        self, messages: list[dict], response_format: dict, counters: dict
    ) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_api_retries + 1):
            try:
                return self._raw_call(messages, response_format)
            except (LLMFormatError, LLMNonRetryableError):
                raise
            except Exception as e:  # noqa: BLE001
                last_err = e
                counters["api_retries"] += 1 if attempt < self.max_api_retries else 0
                if attempt < self.max_api_retries:
                    self._sleep(self.backoff_base_sec * (2**attempt))
        msg = self.scrub(f"LLM API call failed after {self.max_api_retries + 1} "
                         f"attempts (base_url={self.base_url}, model={self.model}): "
                         f"{last_err}")
        raise LLMAPIError(msg) from None

    def call_structured(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: Type[BaseModel],
        schema_name: str,
        request_meta: Optional[dict[str, Any]] = None,
        cached_payload: Optional[dict[str, Any]] = None,
    ) -> LLMCallResult:
        request_id = uuid.uuid4().hex
        meta = dict(request_meta or {})
        meta.setdefault("request_id", request_id)
        meta.setdefault("model", self.model)
        meta.setdefault("base_url", self.base_url)
        self.last_response_meta = {}

        payload = dict(user_payload)
        if meta.get("call"):
            payload["request_metadata"] = {"call": meta["call"]}

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": response_model.model_json_schema(),
            },
        }

        body = json.dumps(payload, ensure_ascii=False, indent=2)
        if cached_payload is not None:
            user_content: Any = [
                {"type": "text", _CACHE_MARK: True,
                 "text": json.dumps(cached_payload, ensure_ascii=False,
                                    indent=2, sort_keys=True)},
                {"type": "text", "text": body}]
        else:
            user_content = body
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        base_messages = list(messages)
        counters = {"api_retries": 0}
        format_retries = 0
        last_format_error = ""

        while True:
            self.last_response_meta = {}
            raw = self._call_with_api_retry(messages, response_format, counters)
            self.usage_records.append({
                "schema_name": schema_name,
                "agent": meta.get("agent"),
                "phase": meta.get("phase"),
                "format_retry": format_retries,
                "provider_request_id": self.last_response_meta.get("provider_request_id"),
                "stop_reason": self.last_response_meta.get("stop_reason"),
                **{k: self.last_response_meta.get(k) for k in USAGE_TOKEN_FIELDS},
            })
            try:
                data = json.loads(raw)
                parsed = response_model.model_validate(data)
                return LLMCallResult(
                    parsed=parsed,
                    raw_text=raw,
                    request_id=request_id,
                    n_api_retries=counters["api_retries"],
                    n_format_retries=format_retries,
                    request_dump={
                        "request_id": request_id,
                        "model": self.model,
                        "base_url": self.base_url,
                        "provider": self.provider,
                        "provider_response": dict(self.last_response_meta),
                        "schema_name": schema_name,
                        "messages": messages,
                        "metadata": meta,
                    },
                )
            except (json.JSONDecodeError, ValidationError) as e:
                last_format_error = self.scrub(str(e))[:2000]
                if format_retries >= self.max_format_retries:
                    raise LLMFormatError(
                        f"LLM response failed JSON/schema validation after "
                        f"{format_retries} format retries "
                        f"(schema={schema_name}): {last_format_error}"
                    ) from None
                format_retries += 1
                messages = base_messages + _format_retry_messages(
                    self.scrub(raw), schema_name, last_format_error)
