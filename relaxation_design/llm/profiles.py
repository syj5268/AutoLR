from __future__ import annotations

import re

DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "openai": "gpt-5.6-sol"}
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


def model_slug(model: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(model).lower()).strip("-")
    if not slug:
        raise ValueError(f"model name {model!r} has no letter or digit")
    return slug


def is_default_model(provider: str, model: str | None) -> bool:
    return not model or model == DEFAULT_MODELS[provider]


def model_suffix(provider: str, model: str | None) -> str:
    return "" if is_default_model(provider, model) else f"_m-{model_slug(str(model))}"
