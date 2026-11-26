#!/usr/bin/env python3
"""Measure the expert relaxation into the evaluation cache, for the plots.

The best-so-far figure draws the expert relaxation as a reference line, read
from the shared evaluation cache at the Stage 1 trial budget. A Phase 1 run
never evaluates the expert relaxation, so this script measures it for every
complete instance whose lookup misses.

The measurement goes through the pipeline's own evaluator
(``expert_candidate`` -> ``CandidateEvaluator.evaluate``), under the config of
the very state the plot reads, so the cache key -- npz, indices, budget,
configs, lr settings -- is the one the plot will look up. A cached *failure*
is a hit, not a miss: it is reported and left alone (``store_failures`` is the
study's own rule) unless ``--retry-failed``, which moves the failed entry aside
(never deletes it) and measures again.

    python experiments/relaxation_design/measure_expert.py              # every miss, default jobs
    python experiments/relaxation_design/measure_expert.py --only P03__medium__P03_8_8_6_T12_medium_1
    python experiments/relaxation_design/measure_expert.py --only P03     # every instance of a benchmark
    python experiments/relaxation_design/measure_expert.py --dry        # list what would run
    python experiments/relaxation_design/measure_expert.py --retry-failed --jobs 1 --only <key>,...

Each measurement's pipeline run lands in ``<results-root>/_expert/`` and its
log beside it, apart from the policy runs the plots are drawn from.

Only *complete* instances are measured: those whose 12 Phase 1 runs (4
policies x 3 replicates) have all finished under ``--results-root`` (default
results/relaxation_design/phase1), since the measurement reuses their config
and evaluation cache.  Before Phase 1 has run there is nothing to measure; the
script then says how many runs it found and where it looked.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "relaxation_design"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_policies  # noqa: E402
from plot_all import (  # noqa: E402
    ARM_TAGS,
    DEFAULT_RESULTS_ROOT,
    REPETITIONS,
    RUN_RE,
    complete_instances,
    completed_states,
    only_filter,
)

EXPERT_DIRNAME = "_expert"


def shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def expert_status(key: str, results_root: Path) -> tuple[str, Path, str]:
    from experiments.relaxation_design.dual_auc_best_so_far import (
        expert_score_for,
        load_arm_traces,
    )

    _, state, path = load_arm_traces(key, results_root)
    try:
        return "ok", path, f"{expert_score_for(state, path, key):.4f}"
    except ValueError as error:
        message = str(error)
        if "is missing" in message:
            return "missing", path, message
        return "failed", path, message


def measure_one(state_path: Path, key: str, results_root: Path, retry_failed: bool = False) -> int:
    from autolr.core.candidates import expert_candidate
    from autolr.pipeline import Pipeline
    from experiments.relaxation_design.dual_auc_best_so_far import expert_cache_query

    state = json.loads(state_path.read_text(encoding="utf-8"))
    budget, configs = expert_cache_query(state)
    cfg = copy.deepcopy(state["config"])
    cfg["results_dir"] = str(results_root / EXPERT_DIRNAME)
    cfg["run_id"] = f"expert_{key}"
    pipe = Pipeline(cfg)
    instance = pipe._prepare(cfg["instances"][0])
    if instance is None:
        print(f"!! {key}: instance could not be prepared (see {pipe.state_path})", flush=True)
        return 1
    cand = expert_candidate(instance)
    if cand is None:
        print(f"!! {key}: no usable labels_expert.json", flush=True)
        return 1
    if retry_failed:
        cached = pipe.evaluator.cache._runs_path(instance, cand.indices, budget, configs)
        if cached.is_file():
            aside = cached.with_name(f"{cached.stem}.failed_{time.strftime('%Y%m%d_%H%M%S')}.json.bak")
            cached.rename(aside)
            print(f"[expert] {key}: moved the cached failure aside -> {aside.name}", flush=True)
    print(f"[expert] {key}: {len(cand.indices)} relaxed constraints, {budget:g}s, "
          f"configs={[c.get('name') for c in configs]}", flush=True)
    evaluation = pipe.evaluator.evaluate(instance, cand, stage="stage1", configs=configs)
    summary = evaluation.get("summary") or {}
    pipe.state.instance(instance["paper_id"])["status"] = "completed"
    pipe.state.set_status("completed", finished=True)
    print(f"[expert] {key}: status={evaluation.get('status')} score={summary.get('score')} "
          f"failures={summary.get('failures')}", flush=True)
    return 0 if summary.get("score") is not None else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT,
                        help="Phase 1 study folder holding the runs "
                             "(default: results/relaxation_design/phase1)")
    parser.add_argument("--only", default=None,
                        help="comma separated instance keys and/or benchmarks (id or folder name, e.g. P03)")
    parser.add_argument("--jobs", type=int, default=run_policies.default_jobs())
    parser.add_argument("--dry", action="store_true", help="list what would be measured")
    parser.add_argument("--retry-failed", action="store_true",
                        help="also re-measure instances whose cached expert measurement failed")
    parser.add_argument("--one", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--key", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    results_root = args.results_root.resolve()

    if args.one:
        return measure_one(args.one, args.key, results_root, retry_failed=args.retry_failed)

    only = only_filter(args.only)
    states = completed_states(results_root)
    complete = complete_instances(states)
    keys = [k for k in complete if only is None or only(k)]
    started = {m["key"] for m in (RUN_RE.match(run_id) for run_id in states) if m}
    print(f"[expert] looked in {shown(results_root)} (--results-root): {len(states)} completed Phase 1 "
          f"run(s) of {len(started)} instance(s); {len(complete)} instance(s) complete (all "
          f"{len(ARM_TAGS) * len(REPETITIONS)} runs: {len(ARM_TAGS)} policies x {len(REPETITIONS)} replicates)"
          + (f", {len(keys)} of them selected by --only" if only is not None else ""), flush=True)
    if not keys:
        print("[expert] nothing to measure: the expert relaxation is measured beside complete Phase 1 "
              "runs, with their config and evaluation cache. Run Phase 1 first "
              "(experiments/relaxation_design/run_policies.sh), or point --results-root at the "
              "study folder that holds the runs.", flush=True)
    todo = []
    for key in keys:
        status, path, detail = expert_status(key, results_root)
        if status == "missing" or (status == "failed" and args.retry_failed):
            todo.append((key, path))
        elif status == "failed":
            print(f"[expert] {key}: cached, but not usable -- {detail} (left alone; --retry-failed)",
                  flush=True)
    print(f"[expert] {len(keys)} complete instances, {len(todo)} to measure, {args.jobs} parallel", flush=True)
    if args.dry or not todo:
        for key, path in todo:
            print(f"[dry] {key}  <- {path.relative_to(REPO)}")
        return 0

    log_dir = results_root / EXPERT_DIRNAME
    log_dir.mkdir(parents=True, exist_ok=True)
    env = run_policies.child_env()

    def run(item: tuple[str, Path]) -> tuple[str, int, float]:
        key, path = item
        t0 = time.time()
        with open(log_dir / f"expert_{key}.log", "a", encoding="utf-8") as log:
            code = subprocess.call(
                [sys.executable, str(Path(__file__).resolve()), "--one", str(path), "--key", key,
                 "--results-root", str(results_root)]
                + (["--retry-failed"] if args.retry_failed else []),
                cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
        return key, code, time.time() - t0

    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for future in as_completed([pool.submit(run, item) for item in todo]):
            key, code, sec = future.result()
            status, _, detail = expert_status(key, results_root)
            failed += status != "ok"
            print(f"[expert] {key}: {status} {detail} ({sec:.0f}s, exit {code})", flush=True)
    print(f"[expert] done: {len(todo) - failed}/{len(todo)} usable; "
          f"now run experiments/relaxation_design/plot_all.py", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
