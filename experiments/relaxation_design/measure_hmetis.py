#!/usr/bin/env python3
"""Measure each instance's hMETIS relaxation into the evaluation cache.

The relaxation is the selected candidate of labels_hMETIS.json, which
run_hmetis.py sets to the candidate with the fewest border (relaxed)
constraints, as in the paper's hMETIS baseline. It is measured the way
measure_expert.py measures the expert one -- ``CandidateEvaluator.evaluate``
at the Stage 1 budget under the config of one of the instance's own Phase 1 runs
-- so the cache key (npz, indices, budget, configs, lr settings) is the
study's and the measurement sits beside the study's own.

    python experiments/relaxation_design/measure_hmetis.py                  # every miss, one at a time
    python experiments/relaxation_design/measure_hmetis.py --dry            # list what would run
    python experiments/relaxation_design/measure_hmetis.py --only P03__medium__P03_8_8_6_T12_medium_1
    python experiments/relaxation_design/measure_hmetis.py --only P03     # every instance of a benchmark

Runs go one at a time (--jobs 1): a measurement is wall-clock, with the
subproblems solved in parallel over every core.

The instance's runs may have been made on another machine. Their config is
kept but for what names that machine's paths:
repo_root, python_bin and results_dir point here, structure_detection_dir to
the local detection directory, and the cache to the one beside those runs.
Before measuring, the expert relaxation is looked up under the result; a miss
means the key is not the study's, and the instance is not measured.

Each measurement's pipeline run and log land in <study results dir>/_hmetis/
(results/relaxation_design/phase1/_hmetis/ by default).

Only instances with a labels_hMETIS.json (run_hmetis.py) and at least one
completed Phase 1 run in the study folder of run_policies.sh are measured
(default results/relaxation_design/phase1; PHASE1_STUDY and PHASE1_LLM select
another, as run_policies.sh --study and --llm do).  Before Phase 1 has run
there is nothing to measure; the script then says how many runs it found and
where it looked.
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
from benchmarks.registry import get as get_benchmark, structure_dir  # noqa: E402
from plot_all import RUN_RE, only_filter  # noqa: E402

ROOTS = ("local",)
HMETIS_DIRNAME = "_hmetis"


def detection_dir(key: str) -> Path | None:
    paper_id, level, stem = key.split("__")
    d = structure_dir(paper_id, get_benchmark(paper_id).instances_dir / level / f"{stem}.npz")
    return d if (d / "labels_hMETIS.json").is_file() else None


def states_by_key() -> dict[str, tuple[str, Path]]:
    out: dict[str, tuple[str, Path]] = {}
    for root in ROOTS:
        for path in sorted(run_policies.results_dir().glob(
                "p[1-4]_*/attempt_*/experiment_state.json")):
            match = RUN_RE.match(path.parent.parent.name)
            if not match or match["key"] in out:
                continue
            try:
                if json.loads(path.read_text(encoding="utf-8")).get("status") == "completed":
                    out[match["key"]] = (root, path)
            except (OSError, ValueError):
                continue
    return out


def local_config(state: dict, key: str, root: str, sd_dir: Path) -> dict:
    cfg = copy.deepcopy(state["config"])
    study = run_policies.results_dir()
    cfg["repo_root"] = str(REPO)
    cfg["python_bin"] = sys.executable
    cfg["results_dir"] = str(study / HMETIS_DIRNAME)
    cfg["run_id"] = f"hmetis_{key}"
    cfg["evaluation_cache"] = {**cfg["evaluation_cache"], "dir": str(study / "cache")}
    cfg["instances"][0]["structure_detection_dir"] = str(sd_dir)
    return cfg


def hmetis_candidate(instance: dict):
    from autolr.core.candidates import _collect_from_labels, candidate_from_collected

    collected = [(idx, origin, "hmetis") for idx, origin in _collect_from_labels(
        Path(instance["structure_detection_dir"]) / "labels_hMETIS.json", "hMETIS",
        min_blocks=0, drop_empty=True)]
    selected = [c for c in collected if c[1].get("selected_by_method")]
    if not selected:
        return None
    return candidate_from_collected(selected[0], candidate_id="hmetis_rba", discovered_in="stage1")


def prepare(key: str, root: str, state_path: Path):
    from autolr.core.candidates import expert_candidate
    from autolr.pipeline import Pipeline
    from experiments.relaxation_design.dual_auc_best_so_far import expert_cache_query

    sd_dir = detection_dir(key)
    if sd_dir is None:
        return "no labels_hMETIS.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    budget, configs = expert_cache_query(state)
    pipe = Pipeline(local_config(state, key, root, sd_dir))
    instance = pipe._prepare(pipe.cfg["instances"][0])
    if instance is None:
        return f"instance could not be prepared (see {pipe.state_path})"
    if Path(instance["structure_detection_dir"]) != sd_dir:
        return f"structure_detection_dir resolved to {instance['structure_detection_dir']}, not {sd_dir}"
    expert = expert_candidate(instance)
    if expert is None or pipe.evaluator.cache.get_runs(instance, expert.indices, budget, configs) is None:
        return "expert relaxation not in the cache under this config: the key is not the study's"
    cand = hmetis_candidate(instance)
    if cand is None:
        return "labels_hMETIS.json has no selected candidate"
    return pipe, instance, cand, budget, configs


def measure_one(key: str, root: str, state_path: Path) -> int:
    prepared = prepare(key, root, state_path)
    if isinstance(prepared, str):
        print(f"!! {key}: {prepared}", flush=True)
        return 1
    pipe, instance, cand, budget, configs = prepared
    print(f"[hmetis] {key}: {len(cand.indices)} relaxed constraints, {budget:g}s, "
          f"configs={[c.get('name') for c in configs]}, cache {pipe.evaluator.cache.dir}", flush=True)
    evaluation = pipe.evaluator.evaluate(instance, cand, stage="stage1", configs=configs)
    summary = evaluation.get("summary") or {}
    pipe.state.instance(instance["paper_id"])["status"] = "completed"
    pipe.state.set_status("completed", finished=True)
    print(f"[hmetis] {key}: status={evaluation.get('status')} score={summary.get('score')} "
          f"from_cache={bool(evaluation.get('from_cache'))} failures={summary.get('failures')}", flush=True)
    return 0 if summary.get("score") is not None else 1


def cached(key: str, root: str, state_path: Path) -> bool | str:
    prepared = prepare(key, root, state_path)
    if isinstance(prepared, str):
        return prepared
    pipe, instance, cand, budget, configs, _ = prepared
    return pipe.evaluator.cache.get_runs(instance, cand.indices, budget, configs) is not None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default=None,
                        help="comma separated instance keys and/or benchmarks (id or folder name, e.g. P03)")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--dry", action="store_true", help="list what would be measured")
    parser.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    states = states_by_key()
    if args.one:
        root, path = states[args.one]
        return measure_one(args.one, root, path)

    only = only_filter(args.only)
    with_labels = {k for k in states if detection_dir(k)}
    keys = sorted(k for k in with_labels if only is None or only(k))
    study = run_policies.results_dir()
    try:
        where = study.resolve().relative_to(REPO)
    except ValueError:
        where = study
    print(f"[hmetis] looked in {where} (the run_policies.sh study folder): {len(states)} instance(s) "
          f"with a completed Phase 1 run, {len(with_labels)} of them with a labels_hMETIS.json"
          + (f", {len(keys)} selected by --only" if only is not None else ""), flush=True)
    if not keys:
        print("[hmetis] nothing to measure: the hMETIS relaxation is measured beside completed Phase 1 "
              "runs, with their config and evaluation cache"
              + ("; run Phase 1 first (experiments/relaxation_design/run_policies.sh)" if not states else
                 "; run experiments/relaxation_design/run_hmetis.py first" if not with_labels else "")
              + ".", flush=True)
    todo = []
    for key in keys:
        root, path = states[key]
        hit = cached(key, root, path)
        if hit is False:
            todo.append(key)
        elif hit is not True:
            print(f"[hmetis] {key}: skipped -- {hit}", flush=True)
    print(f"[hmetis] {len(keys)} instances, {len(todo)} to measure, {args.jobs} at a time", flush=True)
    if args.dry or not todo:
        for key in todo:
            print(f"[dry] {key}  <- {states[key][0]}")
        return 0

    env = run_policies.child_env()

    def run(key: str) -> tuple[str, int, float]:
        log_dir = run_policies.results_dir() / HMETIS_DIRNAME
        log_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(log_dir / f"hmetis_{key}.log", "a", encoding="utf-8") as log:
            code = subprocess.call([sys.executable, str(Path(__file__).resolve()), "--one", key],
                                   cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        return key, code, time.time() - t0

    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for future in as_completed([pool.submit(run, key) for key in todo]):
            key, code, sec = future.result()
            hit = cached(key, *states[key])
            failed += hit is not True
            print(f"[hmetis] {key}: {'cached' if hit is True else 'NOT cached'} ({sec:.0f}s, exit {code})",
                  flush=True)
    print(f"[hmetis] done: {len(todo) - failed}/{len(todo)} measured", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
