#!/usr/bin/env python3
"""hMETIS structure-only baseline (paper, Sec. 4.1 and Appendix): partition every
instance's constraint hypergraph with hMETIS and keep the minimum-border candidate.

    python experiments/relaxation_design/run_hmetis.py                       # medium instances
    python experiments/relaxation_design/run_hmetis.py --levels medium hard
    python experiments/relaxation_design/run_hmetis.py --papers P10 P08 -j 4 # these benchmarks only
    python experiments/relaxation_design/run_hmetis.py --force               # redo labels_hMETIS.json
    python experiments/relaxation_design/run_hmetis.py --reselect            # only re-pick the candidate, no Julia
    DRY=1 python experiments/relaxation_design/run_hmetis.py                 # list, run nothing

Without --papers, the paper's 20 benchmarks (P01-P10, T01-T10) are covered; a
benchmark of your own joins when named (id or folder name).

Requires the hMETIS 1.5 binary (not shipped): set HMETIS_EXECUTABLE, or put
``hmetis`` on PATH (see lr_engine/structure_detection/algorithm/hmetis.jl).
Each instance's labels_hMETIS.json is written into its structure-detection
directory, results/structure/<id>/<level>/<stem>/, next to labels_expert.json.
Phase 1's prewarm creates that directory, so run it first (from the
repository root; --no-direct-solve skips the Gurobi references, which this
script does not use):

    experiments/relaxation_design/run_policies.sh manifest
    experiments/relaxation_design/run_policies.sh plan
    experiments/relaxation_design/run_policies.sh prewarm [--papers P10,P08] [--no-direct-solve]

An instance without the directory is not run; the script lists them, prints
these commands and exits with status 1.  The config a run used is kept in the
directory as config_<id>_hmetis.json: the benchmark's lr_config.json with
instance_path set to this npz and the relaxation replaced by HMETIS below, so
every benchmark is partitioned the same way.  measure_hmetis.py then scores the
selected candidate.

The selected candidate is the minimum-border one: the partition that relaxes
the fewest (border) constraints, as in the paper's hMETIS baseline. The Julia
runner selects its first candidate (k=2) whatever its quality, so
selected_label_id is rewritten to the candidate with the lowest share of
border constraints (border rows / all rows, recorded as "selection":
"rba_score" in the file's metadata; ties broken by goodness score,
decomposability, block count and largest block), since the pipeline's pool
puts a method's selected candidate first.

One Julia process per instance (the runner takes one instance per call), -j at
a time; most of each run is Julia start-up, not hMETIS. A run's output goes to
hmetis.log in its directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "lr_engine" / "structure_detection" / "run_structure_detection.jl"
sys.path.insert(0, str(REPO))
from benchmarks.registry import (  # noqa: E402
    UnknownBenchmarkError,
    get as get_benchmark,
    get_many,
    paper_benchmarks,
    structure_dir,
)
HMETIS = {"strategy": "hmetis", "hmetis": {"max_partitions": 8, "ptype": "rb", "ufactor": 5}}


def manifest_rows(levels: set[str], papers: list[str] | None) -> list[tuple[str, str, Path]]:
    try:
        benches = get_many(papers) if papers else paper_benchmarks()
    except UnknownBenchmarkError as error:
        raise SystemExit(f"!! --papers: {error}") from None
    rows = []
    for bench in benches:
        for level in sorted(levels):
            try:
                rows += [(bench.id, level, npz.resolve()) for npz in bench.instances(level)]
            except (OSError, ValueError) as error:
                raise SystemExit(f"!! {error}") from None
    return sorted(rows)


def base_config(paper_id: str, npz: Path) -> Path:
    return get_benchmark(paper_id).lr_config_path


def write_config(paper_id: str, npz: Path, out_dir: Path) -> Path:
    src = base_config(paper_id, npz)
    cfg = json.loads(src.read_text(encoding="utf-8"))
    cfg["instance_path"] = str(npz)
    cfg["paper_json_path"] = str(get_benchmark(paper_id).expert_json_path)
    cfg["relaxation"] = HMETIS
    path = out_dir / f"config_{paper_id}_hmetis.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path


def select_rba(labels: Path) -> str:
    payload = json.loads(labels.read_text(encoding="utf-8"))
    winner = max(payload["candidates"], key=lambda c: (
        -c["n_border_constraints"], c["goodness_score"], int(c["is_decomposable"]),
        c["n_blocks"], -c["n_border_constraints"], -c["largest_block_size"]))
    payload["selected_label_id"] = winner["id"]
    payload.setdefault("metadata", {})["selected_label_id"] = winner["id"]
    payload["metadata"]["selection"] = "rba_score"
    labels.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return winner["id"]


def run_one(paper_id: str, out_dir: Path, npz: Path, timeout: int) -> tuple[Path, str, float]:
    t0 = time.time()
    cfg = write_config(paper_id, npz, out_dir)
    log = out_dir / "hmetis.log"
    with log.open("w", encoding="utf-8") as fh:
        try:
            rc = subprocess.run(["julia", str(RUNNER), "--out-dir", str(out_dir), str(cfg)],
                                cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return out_dir, f"timeout {timeout}s", time.time() - t0
    labels = out_dir / "labels_hMETIS.json"
    if rc != 0 or not labels.is_file() or labels.stat().st_mtime < t0:
        return out_dir, f"failed rc={rc}, see {log.relative_to(REPO)}", time.time() - t0
    n = len(json.loads(labels.read_text(encoding="utf-8")).get("candidates", []))
    return out_dir, f"ok, {n} candidate(s), selected {select_rba(labels)} (fewest border constraints)", \
        time.time() - t0


def hmetis_executable() -> str | None:
    import shutil
    here = REPO / "lr_engine" / "structure_detection" / "algorithm"
    candidates = [os.environ.get("HMETIS_EXECUTABLE", ""), os.environ.get("HMETIS_BIN", "")]
    config = here / "hmetis_config.json"
    if config.is_file():
        try:
            candidates.append(str(json.loads(config.read_text(encoding="utf-8")).get("HMETIS_EXECUTABLE") or ""))
        except (ValueError, AttributeError):
            pass
    for raw in candidates:
        raw = os.path.expanduser(raw.strip())
        if raw:
            return raw if Path(raw).is_file() else shutil.which(raw)
    for path in (here / "hmetis", Path.home() / ".local" / "bin" / "hmetis"):
        if path.is_file():
            return str(path)
    return shutil.which("hmetis")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", nargs="+", default=["medium"], choices=("medium", "hard"))
    ap.add_argument("--papers", nargs="+", metavar="BENCHMARK",
                    help="benchmark ids or folder names, space or comma separated, e.g. P10 P08 "
                         "(default: the paper's 20 benchmarks)")
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per instance")
    ap.add_argument("--force", action="store_true", help="rerun where labels_hMETIS.json exists")
    ap.add_argument("--reselect", action="store_true",
                    help="re-pick the minimum-border candidate in existing labels_hMETIS.json, "
                         "run nothing else")
    args = ap.parse_args()

    tasks, notes, blocked = [], [], 0
    no_detection: list[tuple[str, str, str]] = []
    papers = [p.strip() for arg in args.papers or [] for p in arg.split(",") if p.strip()]
    rows = manifest_rows(set(args.levels), papers or None)
    for paper_id, level, npz in rows:
        stem = npz.stem.removeprefix(f"{paper_id}_")
        d = structure_dir(paper_id, npz)
        if not d.is_dir():
            no_detection.append((paper_id, level, stem))
            blocked += 1
        elif args.reselect:
            if (d / "labels_hMETIS.json").is_file():
                tasks.append((paper_id, d, npz))
        elif not npz.is_file():
            notes.append(f"npz missing, not run: {npz.relative_to(REPO)}")
            blocked += 1
        elif not base_config(paper_id, npz).is_file():
            notes.append(f"no lr_config.json, not run: {base_config(paper_id, npz).relative_to(REPO)}")
            blocked += 1
        elif args.force or not (d / "labels_hMETIS.json").is_file():
            tasks.append((paper_id, d, npz))
        else:
            notes.append(f"has labels_hMETIS.json, skipped: {d.relative_to(REPO)}")

    for n in notes:
        print(f"  note: {n}")
    if no_detection:
        print(missing_detection_message(no_detection, len(rows)), file=sys.stderr)
    if args.reselect:
        for _, d, _ in tasks:
            labels = d / "labels_hMETIS.json"
            before = json.loads(labels.read_text(encoding="utf-8")).get("selected_label_id")
            after = before if os.environ.get("DRY") else select_rba(labels)
            print(f"  {d.relative_to(REPO)}: {before} -> {after}")
        if not tasks:
            print("!! nothing to re-select: no labels_hMETIS.json among these instances "
                  "(run run_hmetis.py without --reselect first)", file=sys.stderr)
        sys.exit(1 if blocked or not tasks else 0)
    print(f"{len(tasks)} instance(s) to run, {args.jobs} at a time"
          + (f"; {blocked} cannot run (see above)" if blocked else ""))
    if os.environ.get("DRY") or not tasks:
        for _, d, _ in tasks:
            print(f"  {d.relative_to(REPO)}")
        sys.exit(1 if blocked else 0)

    if hmetis_executable() is None:
        print("!! hMETIS not found: set HMETIS_EXECUTABLE=/path/to/hmetis (or HMETIS_BIN), or put "
              "`hmetis` on PATH. The hMETIS 1.5 binary is not shipped with this repository.",
              file=sys.stderr)
        sys.exit(1)
    failed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, p, d, npz, args.timeout) for p, d, npz in tasks]
        for fut in futures:
            out_dir, status, secs = fut.result()
            failed += not status.startswith("ok")
            print(f"  {out_dir.relative_to(REPO)}: {status} ({secs:.0f}s)", flush=True)
    print(f"done: {len(tasks) - failed} ok, {failed} failed"
          + (f", {blocked} not run (see above)" if blocked else ""))
    sys.exit(1 if failed or blocked else 0)


def missing_detection_message(missing: list[tuple[str, str, str]], n_rows: int, show: int = 5) -> str:
    ids = sorted({paper_id for paper_id, _, _ in missing})
    own = [i for i in ids if i not in {b.id for b in paper_benchmarks()}]
    listed = ", ".join(f"{p} {lvl} {stem}" for p, lvl, stem in missing[:show])
    more = f" and {len(missing) - show} more" if len(missing) > show else ""
    run = "experiments/relaxation_design/run_policies.sh"
    return "\n".join([
        f"!! {len(missing)} of {n_rows} instance(s) have no structure-detection directory "
        f"(results/structure/<id>/<level>/<npz stem>/), so they are not run: {listed}{more}.",
        "   run_hmetis.py writes labels_hMETIS.json into that directory, which Phase 1's prewarm "
        "creates. From the repository root:",
        f"     {run} manifest" + (f" --papers {','.join(ids)}" if own else "")
        + "    # once: the instance list",
        f"     {run} plan        # once: the plan that prewarm works through",
        f"     {run} prewarm --papers {','.join(ids)} --no-direct-solve",
        "   --no-direct-solve skips the 120 s Gurobi reference solves, which run_hmetis.py does not use.",
    ])


if __name__ == "__main__":
    main()
