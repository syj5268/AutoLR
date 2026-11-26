#!/usr/bin/env python3
"""Phase 2 driver (paper, Sec. 3.1.2): apply the selection rule to Phase 1 runs.

The rule itself is ``relaxation_design/autolr/selection.py``.  This script
reads the Phase 1 runs of one policy (default LLM--LLM, ``p4_llm_llm``) on the
medium instances of a benchmark, R replicates each (3 x 3 = 9 runs in the
paper), takes each run's final (highest-scoring) mask z_{I,r}, and applies the
rule: no positive Dual AUC -> no relaxation; a strict majority mask -> z*;
otherwise every distinct final mask is scored on every medium instance --
missing (mask, instance) cells are measured now, at the study's budget and
into its evaluation cache -- and the highest mean Dual AUC wins.
``tools/autolr.py phase2`` runs this script for one benchmark.

    python experiments/relaxation_design/select_relaxation.py --paper P08 --dry   # list the cells
    python experiments/relaxation_design/select_relaxation.py --paper P08         # select (measure misses)
    python experiments/relaxation_design/select_relaxation.py --paper P08 --grid  # fill the grid on a majority too

``--paper`` names the benchmark by id (``P08``) or folder name.

Each cell is measured the way measure_expert.py measures the expert relaxation:
the instance's own run state supplies the config, so the cache key (npz,
indices, budget, configs, LR settings) is the study's.  Cells run one after
another, since Dual AUC is timed; run nothing else on the machine meanwhile.
The result is written to ``<results root>/_finals/finals_<id>.json``; its
``selected.families`` are the constraint families (name prefixes of the
model's constraints) of z*.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "relaxation_design"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from autolr.selection import (HIGHEST_MEAN_DUAL_AUC, MAJORITY, NO_POSITIVE_DUAL_AUC,  # noqa: E402
                              by_votes, highest_mean_mask, majority_mask, no_positive_dual_auc)
from benchmarks.registry import UnknownBenchmarkError, get as get_benchmark  # noqa: E402
from plot_all import DEFAULT_RESULTS_ROOT  # noqa: E402

ARM = "p4_llm_llm"
POLICY_NAMES = {"p1_random_random": "Random–Random", "p2_random_bo": "Random–BO",
                "p3_llm_bo": "LLM–BO", "p4_llm_llm": "LLM–LLM",
                "p3_gpt_bo": "LLM–BO (GPT)", "p4_gpt_gpt": "LLM–LLM (GPT)"}
REPS = (1, 2, 3)
RESULTS_DIRNAME = "_finals"


def rebase_paths(value, old_root: str, new_root: Path):
    if isinstance(value, dict):
        return {k: rebase_paths(v, old_root, new_root) for k, v in value.items()}
    if isinstance(value, list):
        return [rebase_paths(v, old_root, new_root) for v in value]
    if isinstance(value, str) and (value == old_root or value.startswith(old_root.rstrip("/") + "/")):
        return str(new_root / Path(value).relative_to(old_root))
    return value


def latest_state(results_root: Path, key: str, rep: int) -> Path | None:
    paths = sorted((results_root / f"{ARM}_{key}_r{rep}").glob("attempt_*/experiment_state.json"))
    done = [p for p in paths if json.loads(p.read_text(encoding="utf-8")).get("status") == "completed"]
    return done[-1] if done else None


def medium_keys(results_root: Path, paper: str) -> list[str]:
    prefix = f"{ARM}_{paper}__medium__"
    keys = {d.name[len(f"{ARM}_"):].rsplit("_r", 1)[0]
            for d in results_root.glob(f"{prefix}*") if d.is_dir()}
    return sorted(keys)


class Cell:
    def __init__(self, key: str, state_path: Path, results_root: Path) -> None:
        from autolr.pipeline import Pipeline
        from autolr.search.bo import _FamilyContext
        from experiments.relaxation_design.dual_auc_best_so_far import expert_cache_query

        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.budget, self.configs = expert_cache_query(state)
        cfg = rebase_paths(copy.deepcopy(state["config"]), str(state["config"]["repo_root"]), REPO)
        cfg["python_bin"] = sys.executable
        cfg["results_dir"] = str(results_root / RESULTS_DIRNAME)
        cfg["run_id"] = f"finals_{key}"
        self.pipe = Pipeline(cfg)
        self.instance = self.pipe._prepare(cfg["instances"][0])
        if self.instance is None:
            raise SystemExit(f"!! {key}: instance could not be prepared (see {self.pipe.state_path})")
        self.ctx = _FamilyContext(self.instance)
        self.key, self.state = key, state

    def final_mask(self):
        from experiments.relaxation_design.dual_auc_best_so_far import extract_trial_scores, state_instance_id

        pid = state_instance_id(self.state, self.key)
        trial = extract_trial_scores(self.state, pid)
        inst = self.state["instances"][pid]
        best = inst["candidates"][inst["candidate_order"][trial.index(max(trial))]]
        return self.ctx.indices_to_mask(sorted(int(i) for i in best.get("relaxed_constraint_indices") or []))

    def final_score(self) -> float:
        from experiments.relaxation_design.dual_auc_best_so_far import extract_trial_scores, state_instance_id

        trial = extract_trial_scores(self.state, state_instance_id(self.state, self.key))
        return float(max(trial)) if trial else 0.0

    def cached(self, mask) -> bool:
        indices = tuple(sorted(self.ctx.mask_to_indices(mask)))
        return self.pipe.evaluator.cache._runs_path(self.instance, indices, self.budget, self.configs).is_file()

    def score(self, mask, tag: str) -> float | None:
        from autolr.core.candidates import Candidate

        cand = Candidate(candidate_id=f"final_{tag}", indices=tuple(sorted(self.ctx.mask_to_indices(mask))),
                         discovered_in="stage1")
        evaluation = self.pipe.evaluator.evaluate(self.instance, cand, stage="stage1", configs=self.configs)
        return (evaluation.get("summary") or {}).get("score")


def main(argv: list[str] | None = None) -> int:
    global ARM, REPS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", required=True,
                        help="benchmark id or folder name, e.g. P08 or T06")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--dry", action="store_true", help="list the cells and whether each is cached")
    parser.add_argument("--grid", action="store_true",
                        help="score every (mask, instance) cell even when a majority decides")
    parser.add_argument("--arm", default=ARM,
                        help=f"run-id tag of the Phase 1 policy whose runs are used "
                             f"(default {ARM}, i.e. {POLICY_NAMES[ARM]})")
    parser.add_argument("--reps", type=int, default=len(REPS), help="replicates per instance (default 3)")
    args = parser.parse_args(argv)
    root = args.results_root.resolve()
    ARM = args.arm
    REPS = tuple(range(1, args.reps + 1))
    try:
        bench = get_benchmark(args.paper)
    except UnknownBenchmarkError as error:
        raise SystemExit(f"!! {error}") from None
    args.paper = bench.id
    name = bench.label if bench.label == bench.id else f"{bench.label} ({bench.id})"
    policy = f"{POLICY_NAMES[ARM]} ({ARM})" if ARM in POLICY_NAMES else ARM

    keys = medium_keys(root, args.paper)
    if not keys:
        raise SystemExit(
            f"!! no Phase 1 runs of policy {policy} on the medium instances of benchmark {name} under "
            f"{root}. Run Phase 1 first; --results-root must be its study directory (with "
            f"tools/autolr.py, give phase2 the same --quick/--trial-sec/--search-budget/--reps as phase1).")
    cells, votes, finals = {}, defaultdict(int), []
    for key in keys:
        for rep in REPS:
            path = latest_state(root, key, rep)
            if path is None:
                raise SystemExit(f"!! {key}: replicate r{rep} of policy {policy} has not completed under "
                                 f"{root} (expected --reps {len(REPS)}; Phase 1 may still be running)")
            cell = Cell(key, path, root)
            cells.setdefault(key, cell)
            votes[cell.final_mask()] += 1
            finals.append(cell.final_score())
    masks = by_votes(votes)
    of = sum(votes.values())
    families = lambda m: cells[keys[0]].ctx.mask_to_families(m)  # noqa: E731
    out = root / RESULTS_DIRNAME / f"finals_{args.paper}.json"
    print(f"benchmark {name}: {len(keys)} medium instances, {len(masks)} final compositions over {of} runs")

    def write(selected, rule, means=None, grid=None):
        record = {"paper": args.paper, "arm": ARM, "instances": keys, "runs": of, "rule": rule,
                  "selected": None if selected is None else {
                      "families": families(selected), "mask": str(selected), "votes": votes[selected]},
                  "compositions": [{"families": families(m), "mask": str(m), "votes": votes[m],
                                    "mean": (means or {}).get(m), "scores": (grid or {}).get(m, {})}
                                   for m in masks]}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")

    if no_positive_dual_auc(finals):
        print("  no run reaches a positive Dual AUC: no relaxation is selected")
        if not args.dry:
            write(None, NO_POSITIVE_DUAL_AUC)
        return 0
    majority = majority_mask(votes)
    if majority is not None:
        print(f"  majority winner: {families(majority)} ({votes[majority]}/{of} runs)")
        if not args.grid:
            if not args.dry:
                write(majority, MAJORITY)
            return 0

    grid: dict = defaultdict(dict)
    todo = [(m, k) for m in masks for k in keys if not cells[k].cached(m)]
    print(f"  {len(masks) * len(keys) - len(todo)} cells cached, {len(todo)} to measure")
    for m, k in todo:
        print(f"  {'[dry] ' if args.dry else ''}{k}  {cells[k].ctx.mask_to_families(m)}", flush=True)
    for m in masks:
        for i, k in enumerate(keys):
            if args.dry and (m, k) in todo:
                continue
            grid[m][k] = cells[k].score(m, f"{masks.index(m)}_{i}")

    if args.dry:
        return 0
    print(f"\n{'votes':>5}  {'mean':>6}  " + "  ".join(k.rsplit('_', 1)[-1].rjust(6) for k in keys) + "  families")
    means = {}
    for m in masks:
        vals = [grid[m].get(k) for k in keys]
        means[m] = float(np.mean(vals)) if None not in vals else None
        cells_txt = "  ".join("   ---" if v is None else f"{v:6.3f}" for v in vals)
        mean_txt = "   ---" if means[m] is None else f"{means[m]:6.3f}"
        print(f"{votes[m]:>5}  {mean_txt}  {cells_txt}  {cells[keys[0]].ctx.mask_to_families(m)}")
    if majority is not None:
        write(majority, MAJORITY, means, grid)
        return 0
    try:
        best = highest_mean_mask(means)
    except ValueError as error:
        raise SystemExit(f"!! {error}") from None
    print(f"\nhighest mean: {families(best)} ({means[best]:.4f}, {votes[best]}/{of} votes)")
    write(best, HIGHEST_MEAN_DUAL_AUC, means, grid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
