from __future__ import annotations

import re


_SAFE_PATH_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def is_safe_artifact_segment(value: str) -> bool:
    return _SAFE_PATH_SEGMENT.fullmatch(value) is not None


__all__ = ["is_safe_artifact_segment"]
