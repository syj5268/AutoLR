#!/usr/bin/env python3
"""Initial and final gap of every primal-heuristic method (the paper's primal-recovery table).

Each replayed call first builds a feasible solution and then improves it.  For the
generated programs the first step is the repair function R and the second the
improvement Q; for the generic baselines the first step is FJ (FJ+xbar-RINS) or RENS
(xbar-RINS/RENS) and the second RINS.  replay_result.json records both: the value the
improvement starts from (``improvement.baseline_objective``, the verified repair) and
the verified final solution.

Per benchmark and method this reports the gap (%) to the 120 s Gurobi incumbent of the
repair and of the final solution, averaged over the feasible calls (three hard
instances; three generations for the LLM variants), "fail" when no call is feasible,
and the mean over benchmarks for the LLM variants -- the conventions of the table.
The final gaps are checked against ``summary.json``.

    python experiments/primal_heuristic/repair_vs_final.py \\
        results/primal_heuristic/split [--tex]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.registry import all_benchmarks  # noqa: E402

NAME = {b.id: b.label for b in all_benchmarks()}
METHODS = {"lr": "lr/r*/evaluation/*/agent/replay/replay_result.json",
           "blind": "blind/r*/evaluation/*/agent/replay/replay_result.json",
           "fj": "baselines/*/fj_xbar/replay/replay_result.json",
           "xs": "baselines/*/xbar_strict/replay/replay_result.json"}


def call_gaps(path: Path, reference: float) -> tuple[float | None, float | None]:
    result = json.loads(path.read_text())
    summary = path.parent.parent / "replay_evaluation_summary.json"
    sense = (json.loads(summary.read_text()) if summary.is_file() else {}).get(
        "objective_sense", (result.get("setup") or {}).get("objective_sense", "Min"))
    sign = 1.0 if sense == "Min" else -1.0
    gap = lambda x: 100.0 * sign * (x - reference) / max(abs(reference), 1e-9)  # noqa: E731
    repair = final = None
    for it in result.get("iterations") or []:
        if not (it.get("validation") or {}).get("is_feasible"):
            continue
        r = (it.get("improvement") or {}).get("baseline_objective")
        f = it["validation"].get("objective_value")
        if r is not None and math.isfinite(r):
            repair = gap(r) if repair is None else min(repair, gap(r))
        if f is not None and math.isfinite(f):
            final = gap(f) if final is None else min(final, gap(f))
    return repair, final


def collect(root: Path) -> dict[str, dict[str, dict[str, list[float]]]]:
    rows = json.loads((root / "summary.json").read_text())
    reference = {r["instance"]: r["gurobi_incumbent"] for r in rows if r.get("gurobi_incumbent") is not None}
    expected = defaultdict(list)
    for r in rows:
        key = {"agent": "lr" if r.get("variant") != "blind" else "blind"}.get(r["method"], None)
        key = key or {"fj_xbar": "fj", "xbar_strict": "xs"}.get(r["method"])
        if key and r.get("gap_percent") is not None and r.get("level") == "hard":
            expected[(r["paper_id"], key)].append(float(r["gap_percent"]))
    out: dict = defaultdict(lambda: defaultdict(lambda: {"repair": [], "final": []}))
    for paper_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in NAME):
        for rel_dir in sorted(p for p in paper_dir.iterdir() if p.is_dir()):
            for key, pattern in METHODS.items():
                for f in sorted(glob.glob(str(rel_dir / pattern))):
                    inst = next(part for part in Path(f).parts if "__hard__" in part)
                    if inst not in reference:
                        continue
                    repair, final = call_gaps(Path(f), reference[inst])
                    cell = out[paper_dir.name][key]
                    if repair is not None:
                        cell["repair"].append(repair)
                    if final is not None:
                        cell["final"].append(final)
    bad = [(p, k) for (p, k), v in expected.items()
           if out[p][k]["final"] and abs(st.mean(v) - st.mean(out[p][k]["final"])) > 0.01]
    if bad:
        sys.exit(f"!! final gaps differ from summary.json for {bad}")
    return out


def fmt(values: list[float]) -> str:
    if not values:
        return "fail"
    m = st.mean(values)
    return "$>$100" if m > 100 else (f"$-${-m:.2f}" if m < 0 else f"{m:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", type=Path, help="run_split.py results directory with summary.json")
    ap.add_argument("--tex", action="store_true", help="print table rows instead of plain text")
    args = ap.parse_args()
    data = collect(args.root)
    papers = sorted(data, key=lambda p: NAME[p])
    for p in papers:
        cells = []
        for key in METHODS:
            c = data[p][key]
            cells += [fmt(c["repair"]), fmt(c["final"])]
        if args.tex:
            print(f"    & {NAME[p]} & " + " & ".join(cells) + r" \\")
        else:
            print(f"{NAME[p]:4s} " + "  ".join(f"{a:>8s}|{b:<8s}" for a, b in zip(cells[::2], cells[1::2])))
    for key in ("lr", "blind"):
        for stage in ("repair", "final"):
            means = [st.mean(data[p][key][stage]) for p in papers if data[p][key][stage]]
            if means:
                print(f"# mean over {len(means)} benchmarks, {key} {stage}: {st.mean(means):.2f}")


if __name__ == "__main__":
    main()
