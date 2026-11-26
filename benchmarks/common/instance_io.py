from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def save_npz(arrays: dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **arrays)


def print_instance_row(path: Path, n_vars: int | None = None,
                       n_constrs: int | None = None, elapsed: float | None = None,
                       size_kb: float | None = None) -> None:
    name = path.name
    parts = [f"  {name:<50}"]
    if n_vars is not None:
        parts.append(f"{n_vars:>8} vars")
    if n_constrs is not None:
        parts.append(f"{n_constrs:>9} constrs")
    if elapsed is not None:
        parts.append(f"{elapsed:>7.1f}s")
    if size_kb is not None:
        parts.append(f"{size_kb:>8.1f} KB")
    print("  ".join(parts))
