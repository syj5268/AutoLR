#!/usr/bin/env python3
"""Check that a benchmark follows the conventions AutoLR relies on.

    python tools/check_benchmark.py my_cfl                    # structure + LLM view
    python tools/check_benchmark.py my_cfl --lr 30 --relax demand
    python tools/check_benchmark.py my_cfl --gurobi           # Gurobi gap per instance (120 s each)
    python tools/check_benchmark.py P01                       # works for the paper's benchmarks too

Checks, in order:
 1. benchmark.json and the instance files (medium = design set, hard = test set),
    and the register_benchmark! line of model.jl: its loader and builder are
    named after the id (load_<id>_npz, build_<id>_model) and no other model.jl
    defines or registers these names (the LR engine includes every model.jl
    into one Julia session, where the last definition of a name wins);
 2. model.jl builds the first medium instance (Julia): every affine constraint
    belongs to a `groups` key, constraints are named (no JuMP container names
    such as demand[3]), group keys do not end in an index-like part, and each
    group's rows form whole constraint families (the name prefixes Phase 1
    searches over);
 3. what the LLM will read: the objective and one algebraic relation per
    family, parsed from model.jl exactly as Stage 1 does, plus comments and
    docstrings that name a relaxation or hint at one (the Stage 2 agent reads
    the whole file);
 4. the search space (m families, k_max, |Z|, Phase 1 budget: 3 initial +
    2m-3 searched masks);
 5. optionally one LR run (``--lr SECONDS --relax NAME,NAME``; a name is a
    model.jl group key or a constraint family) and the Gurobi reference gap
    (``--gurobi [--time-limit SECONDS]``; warns when every instance is solved
    to a 0 % gap within seconds; the solves are not kept: `tools/autolr.py
    reference` writes the reference U_I).
The structural checks of step 2 also run before `tools/autolr.py phase1/all`.
Exit status 1 when an error was found.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from _common import (ERROR, LR_SUBPROBLEM_SOLVER, REPO, container_families, describe, get, group_families,
                     inspect_model, name_families, relevant_error_line, resolve_relax,
                     run_lr_command, search_space, structural_issues, unbounded_note)

OK, WARN, ERR = "  ok  ", " warn ", "ERROR "

_HINT_WORDS = re.compile(
    r"\bcomplicating\b|\blinking\b|relax\w*|lagrang\w*|decompos\w*|dualiz\w*|dualis\w*"
    r"|\bhard\s+constraints?\b|\beasy\s+subproblems?\b",
    re.IGNORECASE,
)


def _prose_lines(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    state = "code"
    for number, line in enumerate(text.split("\n"), start=1):
        prose: list[str] = []
        i, in_str = 0, False
        while i < len(line):
            if state == "doc":
                j = line.find('"""', i)
                prose.append(line[i:] if j < 0 else line[i:j])
                if j < 0:
                    break
                state, i = "code", j + 3
                continue
            if state == "block":
                j = line.find("=#", i)
                prose.append(line[i:] if j < 0 else line[i:j])
                if j < 0:
                    break
                state, i = "code", j + 2
                continue
            ch = line[i]
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                in_str = ch != '"'
            elif line.startswith('"""', i):
                state, i = "doc", i + 3
                continue
            elif line.startswith("#=", i):
                state, i = "block", i + 2
                continue
            elif ch == "#":
                prose.append(line[i + 1:])
                break
            elif line.startswith("'\"'", i):
                i += 3
                continue
            elif ch == '"':
                in_str = True
            i += 1
        joined = " ".join(p for p in prose if p.strip())
        if joined:
            out.append((number, joined))
    return out


def _line_range(lines: set[int], around: int) -> tuple[int, int]:
    lo = hi = around
    while lo - 1 in lines:
        lo -= 1
    while hi + 1 in lines:
        hi += 1
    return lo, hi


def _wrap(prefix: str, text: str, indent: int = 10, width: int = 110) -> str:
    return "\n".join(textwrap.wrap(prefix + text, width=width, subsequent_indent=" " * indent,
                                   break_long_words=False, break_on_hyphens=False)) or prefix


_REGISTER = re.compile(r'register_(?:benchmark|paper)!\(\s*"([^"]*)"\s*,\s*([A-Za-z_][\w!]*)\s*,'
                       r'\s*([A-Za-z_][\w!]*)\s*\)')
_EASY_SEC = 10.0
_ZERO_GAP = 1e-4


def _defines(text: str, name: str) -> bool:
    pattern = rf"(?m)^\s*(?:function\s+{re.escape(name)}\s*\(|{re.escape(name)}\s*\([^\n]*\)\s*=(?!=))"
    return re.search(pattern, text) is not None


def registration_issues(bench, model_files: list[Path] | None = None) -> list[tuple[str, str]]:
    text = bench.model_path.read_text(encoding="utf-8")
    match = _REGISTER.search(text)
    if match is None:
        return [(ERROR, f"model.jl has no register_benchmark!(\"{bench.id}\", load_{bench.id}_npz, "
                        f"build_{bench.id}_model) line")]
    issues: list[tuple[str, str]] = []
    rid, loader, builder = match.groups()
    if rid != bench.id:
        issues.append((ERROR, f"model.jl registers {rid!r}, but the benchmark id is {bench.id!r} -- use "
                              f"register_benchmark!(\"{bench.id}\", load_{bench.id}_npz, build_{bench.id}_model)"))
    if model_files is None:
        from benchmarks.registry import model_files as registry_model_files
        model_files = registry_model_files()
    want = {"loader": f"load_{bench.id}_npz", "builder": f"build_{bench.id}_model"}
    collided: set[str] = set()
    mine = bench.model_path.resolve()
    for other in model_files:
        if other.resolve() == mine:
            continue
        try:
            other_text = other.read_text(encoding="utf-8")
        except OSError:
            continue
        other_match = _REGISTER.search(other_text)
        who = rel(other) + (f" (benchmark {other_match.group(1)!r})" if other_match else "")
        for role, name in (("loader", loader), ("builder", builder)):
            registered = bool(other_match) and name in other_match.groups()[1:]
            if registered or _defines(other_text, name):
                collided.add(role)
                issues.append((ERROR, f"the {role} `{name}` is also {'registered' if registered else 'defined'} "
                                      f"by {who}: the LR engine includes every model.jl into one Julia session, "
                                      f"so one file's `{name}` replaces the other's and both benchmarks build the "
                                      f"same model -- " + (f"name it {want[role]}" if name != want[role] else
                                                           f"rename the function in {rel(other)}")))
    for role, name in (("loader", loader), ("builder", builder)):
        if role not in collided and bench.id.lower() not in name.lower():
            issues.append((ERROR, f"the {role} `{name}` does not contain the id {bench.id!r}: the LR engine includes "
                                  f"every model.jl into one Julia session, so another benchmark's function of the "
                                  f"same name would replace it -- name it {want[role]}"))
    return issues


def lr_verdict(res: dict) -> tuple[str, str]:
    term = res.get("termination_reason")
    best = res.get("best_dual_value")
    summary = (f"{res.get('iters')} iterations, {res.get('wall_time_sec') or 0:.1f}s, termination {term}")
    note = unbounded_note(res)
    if best is None or not (res.get("dual_history") or []):
        what = ("the first subproblem is unbounded, so this relaxation gives no Lagrangian bound"
                if term == "subproblem_unbounded" else "no finite Lagrangian bound")
        return ERR, (f"LR: {what} ({summary}; Dual AUC would be 0)" + (f"; {note}" if note else "")
                     + (" -- give these variables bounds in model.jl, or relax other constraints"
                        if term == "subproblem_unbounded" else ""))
    if str(term).startswith("subproblem_") and term != "subproblem_time_limit_no_cut":
        return WARN, (f"LR: best dual bound {best}, but the run stopped on {term} ({summary}); Dual AUC counts "
                      "the bounds until then" + (f"; {note}" if note else ""))
    return OK, f"best dual bound {best}, {summary}"


def too_easy(solved: list[tuple[float | None, float | None]], n_solves: int) -> float | None:
    if not solved or len(solved) != n_solves:
        return None
    if all(gap is not None and gap <= _ZERO_GAP and sec is not None and sec <= _EASY_SEC for gap, sec in solved):
        return max(sec for _, sec in solved)
    return None


def references_present(bench) -> str:
    from benchmarks.registry import structure_dir
    paths = bench.instances()
    have = sum((structure_dir(bench.id, p) / "direct_solve.json").is_file() for p in paths)
    return f"{have} of {len(paths)} instances have one"


def rel(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark", help="benchmark id (P01) or folder name")
    parser.add_argument("--instance", type=Path, help="npz to build (default: first medium instance)")
    parser.add_argument("--lr", type=float, default=0.0, metavar="SECONDS", help="run LR for this long")
    parser.add_argument("--relax", default="", metavar="NAME[,NAME...]",
                        help="what --lr dualizes: model.jl group keys and/or constraint families (name prefixes)")
    parser.add_argument("--gurobi", action="store_true", help="solve every instance with Gurobi (all cores)")
    parser.add_argument("--time-limit", type=float, default=120.0, metavar="SECONDS",
                        help="Gurobi time limit per instance for --gurobi (default: 120, the paper's protocol)")
    parser.add_argument("--julia", default="julia")
    args = parser.parse_args()
    errors = 0

    def report(level: str, msg: str) -> None:
        nonlocal errors
        errors += level == ERR
        print(f"[{level}] {msg}")

    try:
        bench = get(args.benchmark)
    except (KeyError, RuntimeError, ValueError) as exc:
        print(f"check_benchmark: {exc}", file=sys.stderr)
        return 1
    print(f"== {describe(bench)} -- {rel(bench.dir)}")
    if not (bench.dir / "benchmark.json").is_file():
        report(WARN, "no benchmark.json: the folder name is used as id")
    if bench.sense not in ("min", "max"):
        report(ERR, f"benchmark.json sense must be 'min' or 'max', got {bench.sense!r}")
    try:
        for level in ("medium", "hard"):
            n = len(bench.instances(level))
            report(OK if n else WARN, f"{n} {level} instance(s) in instances/{level}/"
                   + ("" if n else " -- Phase 1-3 design on medium, Phase 3 tests on hard"))
    except (OSError, ValueError) as exc:
        report(ERR, str(exc))
        print(f"== {errors} error(s)")
        return 1
    if not bench.model_path.is_file():
        report(ERR, "model.jl missing")
        return 1
    issues = registration_issues(bench)
    for _, msg in issues:
        report(ERR, msg)
    if not issues:
        _, loader, builder = _REGISTER.search(bench.model_path.read_text(encoding="utf-8")).groups()
        report(OK, f"register_benchmark!(\"{bench.id}\", {loader}, {builder}): no other model.jl defines "
                   "these names")
    npz = args.instance or (bench.instances("medium") or bench.instances())[:1]
    npz = npz if isinstance(npz, Path) else (npz[0] if npz else None)
    if npz is None:
        report(ERR, "no instance to build; run the generator first")
        return 1

    print(f"-- building {Path(npz).name} with model.jl (Julia)")
    try:
        info = inspect_model(bench, Path(npz).resolve(), julia=args.julia)
    except RuntimeError as exc:
        report(ERR, str(exc))
        return 1
    objective = {"MIN_SENSE": "minimize", "MAX_SENSE": "maximize"}.get(info["objective_sense"],
                                                                         str(info["objective_sense"]).lower())
    report(OK, f"built in {info['build_sec']:.1f}s: {info['n_variables']} variables "
               f"({info['n_binary']} binary, {info['n_integer']} integer), {info['n_constraints']} constraints, "
               f"objective: {objective}")

    relax_keys: list[str] = []
    relax_names = [k.strip() for k in args.relax.split(",") if k.strip()]
    if args.lr > 0 and not relax_names:
        report(ERR, "--lr needs --relax NAME[,NAME...] (model.jl group keys or constraint families)")
    elif relax_names:
        if args.lr <= 0:
            report(WARN, "--relax is only used together with --lr SECONDS")
        try:
            relax_keys = resolve_relax(info, relax_names)
        except ValueError as exc:
            report(ERR, f"--relax: {exc}")

    for level, msg in structural_issues(info, bench.sense):
        report(ERR if level == ERROR else WARN, msg)
    fams = name_families(info)
    by_group = group_families(info)
    bracketed = container_families(fams)
    print(f"-- {len(info['groups'])} groups, {len(fams)} constraint families (name prefixes)")
    for key in sorted(info["groups"]):
        g = info["groups"][key]
        famset = sorted(by_group[key])
        note = "" if famset == [key] else f"  -> families {famset}"
        if bracketed and len(famset) > 3:
            note = f"  -> {len(famset)} families ({famset[0]!r}, ...)"
        print(f"      {key:<24} {g['rows']:>8} rows{note}")

    from llm import common
    raw = bench.model_path.read_text(encoding="utf-8")
    rel_model = rel(bench.model_path)
    leaks = common.find_leak_phrases(raw)
    blanked: set[int] = set()
    if leaks:
        try:
            cleaned = common.sanitize_relax_target_tags(raw).split("\n")
            original = raw.split("\n")
            if len(cleaned) == len(original):
                blanked = {i for i, (a, b) in enumerate(zip(original, cleaned), start=1) if a != b}
        except RuntimeError:
            pass
        for line, phrase in leaks:
            span = ""
            if line in blanked:
                lo, hi = _line_range(blanked, line)
                span = f", and with it line {lo}" if lo == hi else f", and with it lines {lo}-{hi}"
                if any("@constraint" in raw.split("\n")[i - 1] for i in range(lo, hi + 1)):
                    span += " (constraint code included)"
            report(ERR, f"{rel_model}:{line}: {phrase!r} names a relaxation target; the pipeline removes "
                        f"that sentence before any LLM reads the file{span} -- remove the phrase")
    leak_lines = {line for line, _ in leaks}
    for line, text in _prose_lines(raw):
        if line in leak_lines:
            continue
        words = sorted({m.group(0).lower() for m in _HINT_WORDS.finditer(text)})
        if words:
            report(WARN, f"{rel_model}:{line}: comment/docstring says {', '.join(map(repr, words))} -- the "
                         "Stage 2 agent reads comments; say what the constraint means, not how to relax it "
                         f"({text.strip()[:80]!r})")

    cfg = {"repo_root": str(REPO)}
    instance = {"paper_id": bench.id, "domain": bench.split}
    try:
        algebra = common.extract_constraint_algebra(bench.id, instance, cfg)
    except RuntimeError as exc:
        report(ERR, f"model.jl mentions a relaxation target in prose ({exc}); remove that text")
        algebra = None
    print("-- what the LLM reads (Stage 1 prompt, parsed from model.jl; Stage 1 shows each family "
          "under an opaque id)")
    if not algebra:
        report(ERR, "nothing could be parsed from model.jl")
    else:
        obj = algebra.get("objective")
        if obj:
            print(_wrap("      objective: ", f"{obj['sense']}  {obj['expression']}"))
        else:
            report(ERR, "no @objective(model, Min|Max, ...) found")
        parsed = {row["family"]: row for row in common.canonical_family_relations(algebra)}
        raw_lines = raw.split("\n")
        for fam in fams:
            if fam in bracketed:
                continue
            row = parsed.get(fam)
            if row is None:
                where = next((i for i in sorted(blanked)
                              if re.search(rf'"{re.escape(fam)}(?:_|")', raw_lines[i - 1])), None)
                if where is not None:
                    report(ERR, f"family {fam!r}: its constraint code ({rel_model}:{where}) is removed together "
                                "with the relaxation-target phrase reported above, so no relation is left to show")
                else:
                    report(ERR, f"family {fam!r}: no @constraint(... base_name=...) relation parsed; Stage 1 "
                                "refuses to prompt for a family it can only show as a row count")
                continue
            note = f"   [{row['index_sets']}]" if row.get("index_sets") else ""
            print(_wrap(f"      {fam}: ", f"{row['expression']}{note}"))
            if fams[fam] == 1 and row.get("index_sets"):
                report(WARN, f"family {fam!r} has 1 row on this instance but is shown under the for header "
                             f"[{row['index_sets']}] -- fine if that loop has one iteration here; otherwise "
                             "check that this loop really encloses the constraint")
        for fam in sorted(set(parsed) - set(fams)):
            report(WARN, f"parsed relation for {fam!r}, but the instance has no rows of that family")

    m = len(fams)
    if bracketed:
        print("-- search space: not computed (fix the container-named constraints first)")
    else:
        k_max, size = search_space(m)
        print(f"-- search space: m={m} families, k_max={k_max}, |Z|={size}, "
              f"Phase 1 budget: 3 initial + {max(2 * m - 3, 0)} searched (2m-3) masks"
              + ("  (too few masks: see the error above)" if size < 3 else ""))

    if args.lr > 0 and relax_keys:
        cfg = json.loads(bench.lr_config_path.read_text(encoding="utf-8")) if bench.lr_config_path.is_file() else {}
        cfg.update({"paper_id": bench.id, "instance_path": str(Path(npz).resolve()),
                    "paper_json_path": str(bench.expert_json_path.resolve()),
                    "algorithm": "bundle", "relaxation": {"strategy": "families", "families": {"names": relax_keys}},
                    "subproblem_solver": dict(LR_SUBPROBLEM_SOLVER), "multiplier_init": {"method": "zero"},
                    "termination": {"max_time_sec": args.lr}, "primal_recovery": {"enabled": False},
                    "report_initial_unbounded": True, "verbose": False})
        with tempfile.TemporaryDirectory() as tmp:
            cpath, rpath = Path(tmp) / "config.json", Path(tmp) / "result.json"
            cpath.write_text(json.dumps(cfg))
            given = "" if relax_keys == sorted(relax_names) else f" (from --relax {','.join(relax_names)})"
            print(f"-- LR {args.lr:.0f}s dualizing group keys {relax_keys}{given}")
            proc = subprocess.run(run_lr_command(args.julia, cpath, rpath),
                                  cwd=REPO, capture_output=True, text=True)
            res = json.loads(rpath.read_text()) if rpath.is_file() else None
            if proc.returncode != 0 or res is None:
                line = relevant_error_line(f"{proc.stderr}\n{proc.stdout}")
                report(ERR, f"LR run failed (exit {proc.returncode}): {line or 'no output'}")
            else:
                report(*lr_verdict(res))
    if args.gurobi:
        limit = args.time_limit
        print(f"-- Gurobi {limit:g} s per instance (difficulty check; the paper's levels at 120 s: "
              "medium = gap >= 1 % at 60 s and < 3 % at 120 s, hard = gap >= 3 % at 120 s)")
        solved: list[tuple[float | None, float | None]] = []
        n_solves = 0
        for level in ("medium", "hard"):
            for path in bench.instances(level):
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "solve.json"
                    proc = subprocess.run([args.julia, str(REPO / "lr_engine" / "solve_npz.jl"), str(path), str(out),
                                           f"--paper-id={bench.id}", f"--time-limit={limit:g}", "--threads=0"],
                                          cwd=REPO, capture_output=True, text=True)
                    rec = json.loads(out.read_text()) if out.is_file() else {}
                n_solves += 1
                if proc.returncode != 0 or not rec:
                    msg = relevant_error_line(f"{proc.stderr}\n{proc.stdout}")
                    report(ERR, f"{level} {path.name}: Gurobi solve failed (exit {proc.returncode}): {msg}")
                    continue
                status, obj, gap = rec.get("termination_status"), rec.get("objective_value"), rec.get("relative_gap")
                if obj is None:
                    report(WARN, f"{level} {path.name}: status {status}, no feasible solution within {limit:g} s")
                    continue
                sec = rec.get("solve_time_sec")
                solved.append((gap, sec))
                print(f"      {level:<6} {path.name:<40} {status} obj={obj} "
                      f"gap={'-' if gap is None else f'{100 * gap:.2f}%'}"
                      + ("" if sec is None else f" in {sec:.1f}s"))
        easy = too_easy(solved, n_solves)
        if easy is not None:
            report(WARN, f"every instance solves to a 0 % gap within {easy:.1f} s: too easy for LR to matter "
                         "(the paper's levels were set when the instances were generated: medium = gap >= 1 % at 60 s "
                         "and < 3 % at 120 s, hard = gap >= 3 % at 120 s) -- "
                         "generate larger instances")
        print(_wrap("      ", f"(these solves were not kept. Phase 1 and score divide Dual AUC by the reference U_I, "
                               f"and phase3 reports gaps against it: the incumbent of a Gurobi 120 s all-core solve, "
                               f"written by python tools/autolr.py reference {bench.label} to "
                               f"results/structure/{bench.id}/<level>/<instance>/direct_solve.json; "
                               f"{references_present(bench)}.)", indent=6))

    print(f"== {'no errors' if not errors else f'{errors} error(s)'}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
