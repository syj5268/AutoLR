from __future__ import annotations

import hashlib
import os
from typing import Any

import numpy as np

SMALL_ARRAY_LIMIT = 40
SAMPLE_SIZE = 20
QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return v if np.isfinite(v) else str(v)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return [_to_jsonable(v) for v in x.tolist()]
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def _summarize_array(name: str, arr: np.ndarray) -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": name,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "size": int(arr.size),
    }

    if arr.ndim == 0:
        info["kind"] = "scalar"
        info["value"] = _to_jsonable(arr.item())
        return info

    if not np.issubdtype(arr.dtype, np.number):
        info["kind"] = "non_numeric"
        flat = arr.ravel()
        info["sample"] = [str(v) for v in flat[:SAMPLE_SIZE]]
        return info

    info["kind"] = "numeric_array"
    flat = arr.astype(np.float64, copy=False).ravel()

    n_nan = int(np.isnan(flat).sum())
    n_posinf = int(np.isposinf(flat).sum())
    n_neginf = int(np.isneginf(flat).sum())
    if n_nan or n_posinf or n_neginf:
        info["non_finite"] = {
            "n_nan": n_nan,
            "n_pos_inf": n_posinf,
            "n_neg_inf": n_neginf,
        }

    finite = flat[np.isfinite(flat)]
    if finite.size > 0:
        info["stats"] = {
            "min": _to_jsonable(finite.min()),
            "max": _to_jsonable(finite.max()),
            "mean": _to_jsonable(finite.mean()),
            "std": _to_jsonable(finite.std()),
            "sparsity": float((finite == 0.0).sum() / max(1, flat.size)),
        }
        info["quantiles"] = {
            f"q{int(q * 100)}": _to_jsonable(np.quantile(finite, q))
            for q in QUANTILES
        }
    else:
        info["stats"] = None

    if arr.size <= SMALL_ARRAY_LIMIT:
        info["values"] = _to_jsonable(arr)
    else:
        info["sample_first"] = [_to_jsonable(v) for v in flat[:SAMPLE_SIZE]]

    return info


def summarize_npz(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"NPZ instance not found: {path}")

    arrays: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as data:
        for name in sorted(data.files):
            arrays[name] = _summarize_array(name, data[name])

    return {
        "file": os.path.basename(path),
        "path": os.path.abspath(path),
        "sha256": _sha256_file(path),
        "n_arrays": len(arrays),
        "arrays": arrays,
    }
