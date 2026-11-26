from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_FRAMEWORK_DIR = Path(__file__).resolve().parent.parent.parent
if str(_FRAMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_DIR))

from llm import common  # noqa: E402
from llm.client import (  # noqa: E402
    LLMError,
    chat_with_usage,
    resolved_backend_config,
)

from ..family_space import FamilySpace
from ..agent_adapter.formulation import (
    build_formulation_input,
    materialize_formulation_map,
)
from ..agent_adapter.identifiers import FeatureCatalog

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "s1_llm.txt"
_FORMULATION_COMMON_PROMPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "agent"
    / "prompts"
    / "formulation_common.txt"
)
_STAGE1_RESPONSE_SCHEMA: dict[str, Any] = {
    "name": "stage1_candidates",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "objective_summary": {"type": "string", "minLength": 1},
            "families": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "family": {"type": "string"},
                        "title": {"type": "string", "minLength": 1},
                    },
                    "required": ["family", "title"],
                    "additionalProperties": False,
                },
            },
            "candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "families": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                        },
                        "reasoning": {"type": "string", "minLength": 1},
                    },
                    "required": ["id", "families", "reasoning"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["objective_summary", "families", "candidates"],
        "additionalProperties": False,
    },
}


def _system_prompt() -> str:
    return "\n\n".join(
        path.read_text(encoding="utf-8").strip()
        for path in (_FORMULATION_COMMON_PROMPT_PATH, _PROMPT_PATH)
    )


@dataclass
class InstanceContext:
    paper_id: str
    objective_sense: str
    family_rows: list[dict[str, Any]]
    family_members: dict[str, list[str]]
    aliases: dict[str, str]
    name_to_index: dict[str, int]
    algebra: dict[str, Any] | None = None

    @property
    def n_constraints(self) -> int:
        return sum(int(row["count"]) for row in self.family_rows)

    def families_block(self) -> str:
        return "\n".join(
            json.dumps(row, ensure_ascii=False) for row in self.family_rows
        )

    def algebra_block(self) -> str:
        if not self.algebra:
            return ""
        by_family = {real: alias for alias, real in self.aliases.items()}
        lines = [
            "Constraint algebra (source-grounded; all cases shown, with "
            "loop index sets in brackets):"
        ]
        for row in common.canonical_family_relations(self.algebra):
            alias = by_family.get(row["family"])
            if alias is None:
                continue
            index_note = f"   [{row['index_sets']}]" if row.get("index_sets") else ""
            lines.append(f"  {alias}: {row['expression']}{index_note}")
        objective = self.algebra.get("objective")
        if objective:
            lines.append(f"  objective: {objective['sense']}  {objective['expression']}")
        return "\n".join(lines) + "\n\n"

    def header(self) -> str:
        return (
            f"Instance: paper {self.paper_id}, objective sense: "
            f"{self.objective_sense}, {self.n_constraints} constraints grouped "
            f"into {len(self.family_rows)} families.\n\n"
            f"{self.algebra_block()}"
        )


def load_context(
    instance: dict[str, Any], cfg: dict[str, Any], backend_cfg: dict[str, Any]
) -> InstanceContext:
    max_families = int(backend_cfg.get("max_families_in_prompt", 200))
    try:
        graph = common.load_graph(instance)
    except (OSError, json.JSONDecodeError) as exc:
        raise LLMError(
            f"cannot read graphs.json for {instance['paper_id']}: {exc}"
        ) from exc

    family_rows, family_members, aliases, truncated = common.constraint_families(
        graph, max_families
    )
    if truncated:
        raise LLMError(
            f"paper {instance['paper_id']} has more than {max_families} constraint "
            "families; refusing to prompt over a truncated family list"
        )
    if not family_rows:
        raise LLMError(
            f"paper {instance['paper_id']}: graphs.json lists no constraints"
        )

    algebra = (
        common.extract_constraint_algebra(str(instance["paper_id"]), instance, cfg)
        if backend_cfg.get("include_constraint_algebra", True)
        else None
    )
    if backend_cfg.get("include_constraint_algebra", True):
        relations = {row["family"] for row in (algebra or {}).get("families") or []}
        missing = sorted(set(aliases.values()) - relations)
        if missing:
            raise LLMError(
                f"paper {instance['paper_id']}: no constraint relation parsed for "
                f"{missing} -- refusing to prompt for a relaxation over families "
                "the model would only see as a row count. Check that "
                "the benchmark's model.jl exists and that its "
                "@constraint blocks bind a base_name."
            )

    return InstanceContext(
        paper_id=str(instance["paper_id"]),
        objective_sense=str(graph.get("objective_sense", "minimize")),
        family_rows=family_rows,
        family_members=family_members,
        aliases=aliases,
        name_to_index={
            name: index + 1
            for index, name in enumerate(graph.get("con_names") or [])
        },
        algebra=algebra,
    )


def _check_size(prompt: str, backend_cfg: dict[str, Any]) -> None:
    cap = int(
        backend_cfg.get("max_prompt_chars", common.DEFAULT_MAX_PROMPT_CHARS)
    )
    if len(prompt) > cap:
        raise LLMError(f"assembled prompt is {len(prompt)} chars, over the {cap} cap")


def build_initial_prompt(ctx: InstanceContext, n_candidates: int) -> str:
    return (
        f"{ctx.header()}"
        f"Propose {n_candidates} candidate relaxation sets.\n\n"
        f"Constraint families -- sizes (JSON lines):\n{ctx.families_block()}"
    )


def _pool_defects(
    candidates: list[dict[str, Any]], n_candidates: int
) -> list[str]:
    defects: list[str] = []
    if len(candidates) < n_candidates:
        defects.append(
            f"you returned {len(candidates)} usable relaxation sets, not "
            f"{n_candidates}"
        )
    seen = [frozenset(candidate["indices"]) for candidate in candidates]
    if len(seen) != len(set(seen)):
        defects.append(
            "two of your sets relax exactly the same constraints, so only one "
            "of them can be measured"
        )
    return defects


def _formulation_defects(
    payload: dict[str, Any], expected_ids: tuple[str, ...]
) -> list[str]:
    defects: list[str] = []
    summary = payload.get("objective_summary")
    if not isinstance(summary, str) or not summary.strip():
        defects.append("objective_summary is empty")

    raw_entries = payload.get("families")
    entries = raw_entries if isinstance(raw_entries, list) else []
    if not isinstance(raw_entries, list) or any(
        not isinstance(entry, dict)
        or set(entry) != {"family", "title"}
        or not isinstance(entry.get("family"), str)
        or not isinstance(entry.get("title"), str)
        for entry in entries
    ):
        defects.append("malformed family title entries")
    ids = [
        entry.get("family")
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("family"), str)
    ]
    duplicate_ids = tuple(
        feature_id
        for feature_id in dict.fromkeys(ids)
        if ids.count(feature_id) > 1
    )
    unknown_ids = tuple(
        feature_id for feature_id in dict.fromkeys(ids) if feature_id not in expected_ids
    )
    missing_ids = tuple(feature_id for feature_id in expected_ids if feature_id not in ids)
    empty_ids = tuple(
        str(entry.get("family"))
        for entry in entries
        if isinstance(entry, dict)
        and isinstance(entry.get("family"), str)
        and (
            not isinstance(entry.get("title"), str)
            or not str(entry.get("title")).strip()
        )
    )
    if missing_ids:
        defects.append("missing family titles: " + ", ".join(missing_ids))
    if duplicate_ids:
        defects.append("duplicate family titles: " + ", ".join(duplicate_ids))
    if unknown_ids:
        defects.append("unknown family titles: " + ", ".join(unknown_ids))
    if empty_ids:
        defects.append("empty family titles: " + ", ".join(dict.fromkeys(empty_ids)))
    return defects


def _feature_titles(payload: dict[str, Any]) -> dict[str, str]:
    return {
        str(entry["family"]): str(entry["title"]).strip()
        for entry in payload.get("families") or []
        if isinstance(entry, dict)
        and isinstance(entry.get("family"), str)
        and isinstance(entry.get("title"), str)
        and str(entry.get("title")).strip()
    }


def _objective_sense(ctx: InstanceContext) -> str:
    objective = (ctx.algebra or {}).get("objective")
    parsed = objective.get("sense") if isinstance(objective, dict) else None
    if parsed in {"Min", "Max"}:
        return parsed
    normalized = ctx.objective_sense.strip().lower()
    if normalized in {"min", "minimize"}:
        return "Min"
    if normalized in {"max", "maximize"}:
        return "Max"
    raise LLMError("objective sense is unavailable for formulation persistence")


def _stage1_formulation_map(
    cfg: dict[str, Any],
    instance: dict[str, Any],
    ctx: InstanceContext,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    if ctx.algebra is None:
        return None
    space = FamilySpace.from_instance(instance)
    catalog = FeatureCatalog.from_space(space)
    configured_root = cfg.get("repo_root")
    repo_root = (
        Path(configured_root)
        if isinstance(configured_root, str) and configured_root.strip()
        else Path(__file__).resolve().parents[3]
    )
    input_, _source_path = build_formulation_input(
        repo_root,
        instance,
        catalog,
        objective_sense=_objective_sense(ctx),
    )
    formulation = materialize_formulation_map(
        input_,
        objective_summary=str(payload["objective_summary"]),
        titles=_feature_titles(payload),
    )
    return formulation.model_dump(mode="json")


_USAGE_COUNTS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _usage_totals(calls: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {"n_calls": len(calls)}
    for call in calls:
        for key in ("backend", "model"):
            if key in call:
                totals.setdefault(key, call[key])
    for key in _USAGE_COUNTS:
        counts = [call[key] for call in calls if isinstance(call.get(key), int)]
        if counts:
            totals[key] = sum(counts)
    totals["duration_sec"] = round(
        sum(float(call.get("duration_sec", 0.0)) for call in calls), 3
    )
    return totals


def initial_pool(
    cfg: dict[str, Any],
    instance: dict[str, Any],
    n_candidates: int,
    derived_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    backend_cfg = resolved_backend_config(cfg)
    ctx = load_context(instance, cfg, backend_cfg)
    prompt = build_initial_prompt(ctx, n_candidates)
    _check_size(prompt, backend_cfg)
    messages = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": prompt},
    ]
    payload: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    defects: list[str] = []
    pool_defects: list[str] = []
    formulation_defects: list[str] = []
    llm_calls: list[dict[str, Any]] = []
    for attempt in range(2):
        if attempt:
            messages = messages + [
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        f"That answer is not usable: {'; '.join(defects)}. "
                        "Return a non-empty objective_summary, exactly one title "
                        "for every supplied family, and "
                        f"{n_candidates} relaxation sets, each relaxing a "
                        "different set of families, in the same JSON shape."
                    ),
                },
            ]
        started = time.monotonic()
        content, usage = chat_with_usage(
            messages,
            cfg=cfg,
            backend_cfg=backend_cfg,
            response_schema=_STAGE1_RESPONSE_SCHEMA,
        )
        call: dict[str, Any] = {
            "attempt": attempt,
            **usage,
            "duration_sec": round(time.monotonic() - started, 3),
            "defects": [],
        }
        llm_calls.append(call)
        payload = common.extract_json(content)
        candidates = common.parse_candidates(
            payload, ctx.family_members, ctx.name_to_index
        )
        pool_defects = _pool_defects(candidates, n_candidates)
        formulation_defects = _formulation_defects(
            payload, tuple(ctx.family_members)
        )
        defects = [*pool_defects, *formulation_defects]
        call["defects"] = list(defects)
        if not defects:
            break
    if derived_out is not None:
        derived_out["pool_defects"] = pool_defects
        derived_out["pool_retried"] = attempt > 0
        derived_out["llm_calls"] = llm_calls
        derived_out["llm_usage"] = _usage_totals(llm_calls)
        if not formulation_defects:
            titles = _feature_titles(payload)
            derived_out["objective_summary"] = str(payload["objective_summary"]).strip()
            derived_out["feature_titles"] = titles
            derived_out["families"] = {
                ctx.aliases[feature_id]: title
                for feature_id, title in titles.items()
            }
            formulation_map = _stage1_formulation_map(cfg, instance, ctx, payload)
            if formulation_map is not None:
                derived_out["formulation_map"] = formulation_map
    for candidate in candidates:
        candidate["families"] = [
            ctx.aliases.get(alias, alias) for alias in candidate["families"]
        ]
    return candidates
