from __future__ import annotations

import difflib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "relaxation_design"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.registry import Benchmark, get  # noqa: E402,F401
from llm.common import family_of  # noqa: E402

INSPECT_JL = REPO / "tools" / "julia" / "inspect_model.jl"
RUN_LR = REPO / "lr_engine" / "run_lr.jl"

LR_THREADS = os.cpu_count() or 1
LR_SUBPROBLEM_SOLVER = {"solver_type": "gurobi", "parallel": True}


def run_lr_command(julia: str, config: Path | str, result: Path | str) -> list[str]:
    return [julia, "-t", str(LR_THREADS), str(RUN_LR), str(config), str(result)]


def describe(bench: Benchmark) -> str:
    return bench.label if bench.label == bench.id else f"{bench.label} ({bench.id})"


def inspect_model(bench: Benchmark, npz: Path, julia: str = "julia", timeout: float = 1800) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "inspect.json"
        proc = subprocess.run([julia, str(INSPECT_JL), str(bench.model_path), bench.id, str(npz), str(out)],
                              cwd=REPO, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError(f"model inspection failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")
        return json.loads(out.read_text(encoding="utf-8"))


def name_families(info: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    seen: set[str] = set()
    for group in info["groups"].values():
        for name in group["names"]:
            if name in seen:
                continue
            seen.add(name)
            fam = family_of(name)
            counts[fam] = counts.get(fam, 0) + 1
    return dict(sorted(counts.items()))


def group_families(info: dict[str, Any]) -> dict[str, set[str]]:
    return {key: {family_of(n) for n in group["names"]} for key, group in info["groups"].items()}


def families_to_groups(families: list[str], info: dict[str, Any]) -> list[str]:
    wanted = set(families)
    by_group = group_families(info)
    rows = {k: set(g["names"]) for k, g in info["groups"].items()}
    target = {n for g in info["groups"].values() for n in g["names"] if family_of(n) in wanted}
    inside = sorted((k for k, fams in by_group.items() if fams and fams <= wanted),
                    key=lambda k: (len(rows[k]), k))
    chosen: list[str] = []
    covered: set[str] = set()
    for key in inside:
        if not rows[key] <= covered:
            chosen.append(key)
            covered |= rows[key]
    missing = target - covered
    if missing:
        fams = sorted({family_of(n) for n in missing})
        raise ValueError(f"no model.jl groups cover the families {fams} on their own")
    return sorted(chosen)


def resolve_relax(info: dict[str, Any], names: list[str]) -> list[str]:
    groups = info["groups"]
    fams = name_families(info)
    keys: set[str] = set()
    family_names: list[str] = []
    unknown: list[str] = []
    for raw in names:
        name = str(raw).strip()
        if not name:
            continue
        if name in groups:
            keys.add(name)
        elif name in fams:
            family_names.append(name)
        else:
            unknown.append(name)
    valid = (f"Valid model.jl group keys: {', '.join(sorted(groups)) or '(none)'}; "
             f"valid constraint families (name prefixes): {', '.join(fams) or '(none)'}.")
    if unknown:
        hints = []
        for name in unknown:
            close = difflib.get_close_matches(name, list(groups) + list(fams), n=1)
            if close:
                hints.append(f"{close[0]!r} for {name!r}")
        hint = f" Did you mean {', '.join(hints)}?" if hints else ""
        raise ValueError(f"unknown relaxation name(s) {', '.join(map(repr, unknown))}: each name must be a "
                         f"model.jl group key or a constraint family.{hint} {valid}")
    if family_names:
        try:
            keys.update(families_to_groups(family_names, info))
        except ValueError as exc:
            raise ValueError(f"{exc}; give model.jl group keys instead. {valid}") from None
    return sorted(keys)


def search_space(m: int) -> tuple[int, int]:
    k_max = m // 2 + 1
    return k_max, sum(math.comb(m, k) for k in range(1, min(k_max, m) + 1))


ERROR, WARNING = "error", "warning"


def container_families(fams: dict[str, int]) -> list[str]:
    return sorted(f for f in fams if "[" in f)


def structural_issues(info: dict[str, Any], sense: str) -> list[tuple[str, str]]:
    issues: list[tuple[str, str]] = []
    model_sense = {"MIN_SENSE": "min", "MAX_SENSE": "max"}.get(info.get("objective_sense"))
    if model_sense and model_sense != sense:
        issues.append((ERROR, f"benchmark.json says sense={sense!r} but the model is {model_sense}"))
    if info.get("unnamed_constraints"):
        issues.append((ERROR, f"{info['unnamed_constraints']} constraints have no name -- build with "
                              "base_name = name_constraints ? \"<key>_$(i)\" : \"\""))
    if info.get("ungrouped_constraints"):
        issues.append((ERROR, f"{info['ungrouped_constraints']} constraints are in no `groups` key, e.g. "
                              f"{info.get('ungrouped_sample', [])[:3]}"))
    if info.get("rows_in_several_groups"):
        issues.append((WARNING, f"{info['rows_in_several_groups']} rows appear in more than one group "
                                "(fine for alias keys; Phase 1 searches over name families)"))
    fams = name_families(info)
    bracketed = container_families(fams)
    if bracketed:
        stem = bracketed[0].split("[", 1)[0] or "key"
        issues.append((ERROR, f"{sum(fams[f] for f in bracketed)} constraint names use JuMP container syntax "
                              f"(e.g. {bracketed[0]!r}), so every row would be a family of its own. Add each "
                              f"family's rows in a for loop instead: for j in J; cname = name_constraints ? "
                              f"\"{stem}_$(j)\" : \"\"; @constraint(model, <expr>, base_name = cname); end "
                              "(see templates/benchmark/model.jl)"))
    for key in sorted(info["groups"]):
        if "[" not in key and family_of(key) != key:
            issues.append((WARNING, f"group key {key!r} ends in an index-like part "
                                    f"({key[len(family_of(key)) + 1:]!r}): its rows {key}_<i> read as family "
                                    f"{family_of(key)!r}. Use a key whose last '_' part is a word "
                                    "(docs/new_formulation.md: 'cap_t1' is not fine)"))
    for fam in fams:
        if fam in bracketed:
            continue
        try:
            families_to_groups([fam], info)
        except ValueError:
            issues.append((ERROR, f"family {fam!r} shares a group with another family; a Phase 2 selection "
                                  "of it could not be passed to the LR engine -- give it its own group key"))
    if not bracketed and search_space(len(fams))[1] < 3:
        issues.append((ERROR, f"fewer than 3 candidate masks (m={len(fams)} families): Stage 1 needs "
                              "three distinct relaxations"))
    return issues


def relevant_error_line(text: str, limit: int = 400) -> str:
    lines = [ln.strip().lstrip("┌│└").strip() for ln in str(text or "").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("@ ") and not ln.startswith("Stacktrace")]
    if not lines:
        return ""

    def first(pred) -> str | None:
        return next((ln for ln in lines if pred(ln)), None)

    line = (first(lambda ln: ln.startswith("ERROR"))
            or first(lambda ln: "unbounded" in ln.lower())
            or first(lambda ln: "error" in ln.lower())
            or lines[-1])
    while True:
        stripped = line.removeprefix("ERROR:").strip().removeprefix("LoadError:").strip()
        if stripped == line:
            break
        line = stripped
    if len(line) > limit:
        line = line[:limit].rsplit(" ", 1)[0] + " ..."
    return line


def classify_lr_failure(returncode: int | None, stdout: str, stderr: str) -> str:
    from autolr.core import lr_runner

    text = f"{stdout}\n{stderr}".lower()
    if returncode == -9:
        return lr_runner.FAILURE_OOM_KILLED
    if any(marker in text for marker in lr_runner._SUBPROBLEM_MARKERS):
        return lr_runner.FAILURE_SUBPROBLEM
    if returncode not in (0, None):
        return lr_runner.FAILURE_BUNDLE_SETUP
    return lr_runner.FAILURE_UNKNOWN


def unbounded_note(result: dict[str, Any], limit: int = 8) -> str:
    info = result.get("unbounded_variables") or {}
    names = [str(n) for n in info.get("names") or []]
    if not names:
        return ""
    count = int(info.get("count") or len(names))
    names = names[:limit]
    more = f", ... ({count} in all)" if count > len(names) else ""
    return f"unbounded variables (no bound in their improving direction): {', '.join(names)}{more}"
