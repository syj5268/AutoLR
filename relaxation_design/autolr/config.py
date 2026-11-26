from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

FRAMEWORK_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ROOT = FRAMEWORK_DIR.parent
if str(DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO_ROOT))

MAX_EXTENDS_DEPTH = 10


class ConfigValidationError(ValueError):
    pass


BASE_CONFIG = FRAMEWORK_DIR / "configs" / "base.json"
DEFAULTS: dict[str, Any] = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))

STAGE_NAMES = ("stage1", "stage2")


def validate_config(cfg: dict[str, Any]) -> None:
    from pydantic import ValidationError

    stage2 = cfg.get("stage2") or {}
    strategy = str(stage2.get("strategy", "random")).lower()
    if strategy not in {"random", "bo", "llm"}:
        raise ConfigValidationError(
            f"Unknown stage2.strategy {strategy!r}; expected one of "
            "random/bo/llm."
        )
    if strategy == "llm":
        raw_llm = stage2.get("llm", {})
        if raw_llm is None:
            raw_llm = {}
        if not isinstance(raw_llm, dict):
            raise ConfigValidationError("LLM strategy config must be an object")
        allowed = {
            "request_timeout_sec",
            "domain_name",
            "proposal_size",
        }
        unknown = tuple(key for key in raw_llm if key not in allowed)
        if unknown:
            raise ConfigValidationError(
                "stage2.llm configuration contains unsupported key(s): "
                + ", ".join(str(key) for key in unknown)
            )
        try:
            from pydantic import BaseModel, ConfigDict, Field

            class _LLMSettings(BaseModel):
                model_config = ConfigDict(extra="forbid", strict=True)

                request_timeout_sec: float = Field(gt=0, le=600)
                domain_name: str = Field(min_length=1)
                proposal_size: int = Field(ge=2, le=12)

            _LLMSettings.model_validate(
                {
                    "request_timeout_sec": raw_llm.get(
                        "request_timeout_sec", 120.0
                    ),
                    "domain_name": raw_llm.get("domain_name", "autolr_lr"),
                    "proposal_size": raw_llm.get("proposal_size", 6),
                }
            )
        except (TypeError, ValidationError, ValueError) as error:
            raise ConfigValidationError(
                "stage2.llm strategy config is invalid"
            ) from error


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_layer(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"Config root must be a JSON object: {path}")
    return raw


def _resolve_layers(path: Path, seen: list[Path] | None = None) -> tuple[dict[str, Any], list[str]]:
    seen = list(seen or [])
    if path in seen:
        chain = " -> ".join(str(p) for p in [*seen, path])
        raise ValueError(f"Circular config 'extends' chain: {chain}")
    if len(seen) >= MAX_EXTENDS_DEPTH:
        raise ValueError(f"Config 'extends' nested more than {MAX_EXTENDS_DEPTH} deep at {path}")

    layer = _read_layer(path)
    parent_ref = layer.pop("extends", None)
    if parent_ref is None:
        return layer, [str(path)]

    parent_path = Path(str(parent_ref)).expanduser()
    if not parent_path.is_absolute():
        parent_path = (path.parent / parent_path).resolve()
    if not parent_path.is_file():
        raise FileNotFoundError(f"{path} extends {parent_ref!r}, which does not exist ({parent_path})")

    parent, chain = _resolve_layers(parent_path, [*seen, path])
    return _deep_merge(parent, layer), [*chain, str(path)]


def load_config(path: str | os.PathLike[str], require_instances: bool = True) -> dict[str, Any]:
    cfg_path = Path(path).expanduser().resolve()
    layered, chain = _resolve_layers(cfg_path)

    cfg = _deep_merge(DEFAULTS, layered)
    cfg["config_path"] = str(cfg_path)
    cfg["config_chain"] = chain

    repo_root = Path(str(cfg["repo_root"])).expanduser()
    if not repo_root.is_absolute():
        repo_root = (FRAMEWORK_DIR / repo_root).resolve()
    cfg["repo_root"] = str(repo_root)

    results_dir = Path(str(cfg["results_dir"])).expanduser()
    if not results_dir.is_absolute():
        results_dir = (FRAMEWORK_DIR / results_dir).resolve()
    cfg["results_dir"] = str(results_dir)

    if not cfg.get("python_bin"):
        cfg["python_bin"] = sys.executable

    if require_instances and not cfg.get("instances"):
        raise ValueError("Config must list at least one instance under 'instances'.")
    return cfg


def stage_trial_budget(cfg: dict[str, Any], stage: str) -> float:
    if stage not in STAGE_NAMES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGE_NAMES}")
    value = (cfg.get("budget") or {}).get(f"{stage}_trial_sec")
    if value is None:
        raise ValueError(f"Config sets no budget.{stage}_trial_sec")
    return float(value)


def search_budget(cfg: dict[str, Any]) -> int:
    value = (cfg.get("budget") or {}).get("search_budget")
    if value is None:
        raise ValueError("Config sets no budget.search_budget")
    return int(value)


def instance_entry(cfg: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    from benchmarks.registry import get as get_benchmark, structure_dir

    repo_root = Path(cfg["repo_root"])
    paper_id = str(entry["paper_id"])
    bench = get_benchmark(paper_id)
    domain = str(entry.get("domain") or bench.split)

    lr_config_path = Path(entry.get("lr_config") or bench.lr_config_path)
    if not lr_config_path.is_absolute():
        lr_config_path = repo_root / lr_config_path
    with lr_config_path.open(encoding="utf-8") as handle:
        lr_cfg = json.load(handle)

    def _resolve(raw: str, *bases: Path) -> str:
        p = Path(str(raw)).expanduser()
        if p.is_absolute():
            return str(p)
        for base in bases:
            if (base / p).exists():
                return str((base / p).resolve())
        return str((bases[0] / p).resolve())

    if entry.get("instance_path"):
        resolved_instance_path = _resolve(entry["instance_path"], repo_root, lr_config_path.parent)
    else:
        resolved_instance_path = _resolve(lr_cfg["instance_path"], lr_config_path.parent, repo_root)
    if entry.get("paper_json_path"):
        paper_json_path = _resolve(entry["paper_json_path"], repo_root, lr_config_path.parent)
    else:
        paper_json_path = _resolve(lr_cfg.get("paper_json_path", bench.expert_json_path),
                                   lr_config_path.parent, repo_root)

    sd_dir = entry.get("structure_detection_dir")
    sd_path = Path(sd_dir) if sd_dir else structure_dir(paper_id, resolved_instance_path)
    if not sd_path.is_absolute():
        sd_path = repo_root / sd_path

    return {
        "paper_id": paper_id,
        "domain": domain,
        "lr_config_path": str(lr_config_path),
        "structure_detection_dir": str(sd_path),
        "instance_path": resolved_instance_path,
        "paper_json_path": paper_json_path,
    }
