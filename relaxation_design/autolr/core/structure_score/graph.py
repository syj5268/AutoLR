from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class GraphData:
    source_json_path: Path
    instance_path: str
    n_constraints: int
    n_variables: int
    vars_in_con: list[list[int]]
    con_names: list[str]
    var_names: list[str]
    cons_of_var: list[list[int]]
    payload: JsonObject


class JsonObjectError(TypeError):
    def __init__(self, path: Path) -> None:
        super().__init__(f"Expected JSON object in {path}")


def read_json(path: Path) -> JsonObject:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise JsonObjectError(path)
    return raw


def write_json(path: Path, payload: JsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def canonical_border_1idx(raw: JsonValue | list[int] | tuple[int, ...]) -> list[int]:
    if not isinstance(raw, (list, tuple)):
        return []
    values: set[int] = set()
    for value in raw:
        idx = _int_or_none(value)
        if idx is None:
            continue
        if idx >= 1:
            values.add(idx)
    return sorted(values)


def _json_int(payload: JsonObject, key: str) -> int:
    raw = payload[key]
    if isinstance(raw, (str, int, float, bool)):
        return int(raw)
    raise JsonObjectError(Path(key))


def _int_or_none(raw: JsonValue) -> int | None:
    if isinstance(raw, (str, int, float, bool)):
        try:
            return int(raw)
        except ValueError:
            return None
    return None


def _string_list(raw: JsonValue | None, fallback_prefix: str, count: int) -> list[str]:
    values = [str(value) for value in raw] if isinstance(raw, list) else []
    if len(values) < count:
        values.extend(f"{fallback_prefix}{idx + 1}" for idx in range(len(values), count))
    return values[:count]


def load_graph(path: Path) -> GraphData:
    payload = read_json(path)
    n_constraints = _json_int(payload, "n_constraints")
    n_variables = _json_int(payload, "n_variables")
    vars_raw = payload.get("vars_in_con", [])
    vars_in_con: list[list[int]] = []
    if isinstance(vars_raw, list):
        for row in vars_raw:
            if isinstance(row, list):
                values = [_int_or_none(value) for value in row]
                vars_in_con.append(sorted({idx - 1 for idx in values if idx is not None and idx >= 1}))
    while len(vars_in_con) < n_constraints:
        vars_in_con.append([])

    cons_of_var: list[list[int]] = [[] for _ in range(n_variables)]
    for row_idx, cols in enumerate(vars_in_con):
        for col_idx in cols:
            if 0 <= col_idx < n_variables:
                cons_of_var[col_idx].append(row_idx)

    return GraphData(
        source_json_path=path,
        instance_path=str(payload.get("instance_path", "")),
        n_constraints=n_constraints,
        n_variables=n_variables,
        vars_in_con=vars_in_con[:n_constraints],
        con_names=_string_list(payload.get("con_names"), "c", n_constraints),
        var_names=_string_list(payload.get("var_names"), "x", n_variables),
        cons_of_var=cons_of_var,
        payload=payload,
    )
