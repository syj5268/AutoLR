from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path

try:
    from relaxation_design.agent.agents.formulation import (
        FormulationAgent,
        FormulationInput,
        FormulationMap,
        FormulationPublicFeature,
        number_source,
        relation_listing,
        resolve_formulation_source,
    )
    from relaxation_design.agent.models import FormulationFeature
except ModuleNotFoundError as error:  # pragma: no cover
    if error.name != "relaxation_design":
        raise
    from agent.agents.formulation import (  # type: ignore[no-redef]
        FormulationAgent,
        FormulationInput,
        FormulationMap,
        FormulationPublicFeature,
        number_source,
        relation_listing,
        resolve_formulation_source,
    )
    from agent.models import FormulationFeature  # type: ignore[no-redef]

from .identifiers import FeatureCatalog

import sys as _sys

_FRAMEWORK_DIR = Path(__file__).resolve().parents[2]
if str(_FRAMEWORK_DIR) not in _sys.path:
    _sys.path.insert(0, str(_FRAMEWORK_DIR))

from llm.common import (  # noqa: E402
    blank_family_labels,
    canonical_family_relations,
    extract_constraint_algebra,
    extract_objective,
    family_of,
    sanitize_relax_target_tags,
)


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def materialize_formulation_map(
    input_: FormulationInput,
    *,
    objective_summary: str,
    titles: Mapping[str, str],
) -> FormulationMap:
    if not isinstance(input_, FormulationInput):
        raise TypeError("input_ must be a FormulationInput")
    if not isinstance(objective_summary, str) or not objective_summary.strip():
        raise ValueError("objective_summary must contain text")
    expected_ids = tuple(feature.feature_id for feature in input_.public_features)
    if set(titles) != set(expected_ids):
        raise ValueError("titles must match the formulation catalogue")
    if any(not isinstance(title, str) or not title.strip() for title in titles.values()):
        raise ValueError("titles must contain text")

    source = relation_listing(
        input_.public_features,
        input_.objective_sense,
        input_.objective_expression,
    )
    features: dict[str, FormulationFeature] = {}
    for position, feature in enumerate(input_.public_features):
        header = f"{feature.feature_id}   {feature.constraint_count} instances"
        if feature.index_sets:
            header += f"   [{feature.index_sets}]"
        relation_line = f"  {feature.constraint_expression}"
        variables = tuple(dict.fromkeys(_IDENTIFIER.findall(feature.constraint_expression)))
        if not variables:
            raise ValueError("constraint_expression contains no identifiers")
        start_line = 3 + 3 * position
        features[feature.feature_id] = FormulationFeature(
            title=titles[feature.feature_id].strip(),
            constraint_expression=feature.constraint_expression,
            index_sets=feature.index_sets,
            constraint_count=feature.constraint_count,
            variables=variables,
            source_start_line=start_line,
            source_end_line=start_line + 1,
            source_excerpt=f"{header}\n{relation_line}",
        )
    return FormulationMap(
        source_id=input_.source_id,
        source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
        source_language=input_.source_language,
        objective_sense=input_.objective_sense,
        objective_summary=objective_summary.strip(),
        objective_expression=input_.objective_expression,
        features=features,
    )


def reusable_formulation_map(
    input_: FormulationInput,
    record: object,
) -> FormulationMap | None:
    if not isinstance(record, Mapping):
        return None
    raw_map = record.get("formulation_map")
    try:
        formulation = FormulationMap.model_validate_json(
            json.dumps(raw_map, ensure_ascii=False)
        )
        expected = materialize_formulation_map(
            input_,
            objective_summary=formulation.objective_summary,
            titles={
                feature_id: feature.title
                for feature_id, feature in formulation.features.items()
            },
        )
    except (TypeError, ValueError):
        return None
    return formulation if formulation == expected else None


def build_formulation_input(
    repo_root: Path,
    instance: Mapping[str, object],
    catalog: FeatureCatalog,
    *,
    objective_sense: str | None,
) -> tuple[FormulationInput, Path]:
    if not isinstance(catalog, FeatureCatalog):
        raise TypeError("catalog must be a FeatureCatalog")
    if objective_sense not in {"Min", "Max"}:
        raise ValueError("objective_sense must be explicitly Min or Max")
    source_path = resolve_formulation_source(repo_root, instance)
    try:
        source = source_path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError("formulation source is not valid UTF-8") from error
    source = sanitize_relax_target_tags(source)
    source = blank_family_labels(source)
    objective = extract_objective(source)
    objective_expression = (objective or {}).get("expression") or None
    paper_id = str(instance.get("paper_id") or "")
    algebra = extract_constraint_algebra(
        paper_id, dict(instance), {"repo_root": str(repo_root)}
    )
    algebra_by_family = {
        row["family"]: row for row in canonical_family_relations(algebra)
    }
    public_features: list[FormulationPublicFeature] = []
    missing: list[str] = []
    for feature in catalog.public_features():
        row = (
            algebra_by_family.get(family_of(feature.constraint_names[0]))
            if feature.constraint_names
            else None
        )
        if row is None or not str(row.get("expression") or "").strip():
            missing.append(feature.feature_id)
            continue
        public_features.append(
            FormulationPublicFeature(
                feature_id=feature.feature_id,
                constraint_count=feature.constraint_count,
                index_sets=row.get("index_sets") or None,
                constraint_expression=str(row["expression"]),
            )
        )
    if missing:
        raise ValueError(
            f"no constraint relation parsed for {missing} in {source_path.name}"
        )
    public_features = tuple(public_features)
    return (
        FormulationInput(
            source_id=source_path.name,
            source_language="julia",
            numbered_source=number_source(
                relation_listing(
                    public_features, objective_sense, objective_expression
                )
            ),
            objective_sense=objective_sense,
            objective_expression=objective_expression,
            problem_description=None,
            public_features=public_features,
        ),
        source_path,
    )


def analyze_formulation(
    *,
    agent: FormulationAgent,
    repo_root: Path,
    instance: Mapping[str, object],
    catalog: FeatureCatalog,
    artifact_dir: Path,
    objective_sense: str,
) -> FormulationMap:
    if not isinstance(agent, FormulationAgent):
        raise TypeError("agent must be a FormulationAgent")
    input_, _source_path = build_formulation_input(
        repo_root,
        instance,
        catalog,
        objective_sense=objective_sense,
    )
    return agent.analyze(input_, artifact_dir)


__all__ = [
    "analyze_formulation",
    "build_formulation_input",
    "materialize_formulation_map",
    "reusable_formulation_map",
    "resolve_formulation_source",
]
