#!/usr/bin/env python3
"""Phase 3 experiment (paper, Section 5): primal heuristics designed on the
medium instances of a benchmark, tested unchanged on its hard instances.

    python experiments/primal_heuristic/run_split.py --only P04             # print the plan
    python experiments/primal_heuristic/run_split.py --only P04 --execute   # run it
    python experiments/primal_heuristic/run_split.py --only my_cfl --autolr-groups c3,c4

``--only`` (required) takes any benchmark under ``benchmarks/<split>/<name>/``,
by id (P04) or folder name.  Each benchmark has medium and hard instances
(``benchmarks/<split>/<name>/instances/{medium,hard}``; three of each in the
paper).  The Primal Heuristic Agent generates its program on the mediums
(TRAIN) and the program is evaluated on the hards (TEST), so a result says
whether the generated code works on harder instances it has not seen.
Baselines that need no generated code (x̄-RINS/RENS ``xbar_strict``,
FJ+x̄-RINS ``fj_xbar``) run on the same hards.  Every arm is generated
``--reps`` times, since one generation is one sample of the LLM.  Arms:
``lr`` (LR-aware) and ``blind`` (generated and evaluated without the dual
state).

The relaxation is z* from ``benchmark.json`` (``--relaxations autolr``;
``--autolr-groups`` gives its group keys directly, for one benchmark) or the
published one (``--relaxations expert``; the paper uses it for P08), one per
call.

Protocol, the same on every training and every test instance:

1. LR: one bundle run of ``--evaluation-time`` (120 s) from zero multipliers
   with primal recovery off, capturing its states.  Its dual bound and
   iteration count are shared by every method on that instance.
2. State: the last usable state of that run (the converged or time-limited
   end, with an aggregate primal).
3. Recovery: each method is called once on that state with the whole
   recovery budget R = ``--recovery-budget`` (30 s) as its time limit.  A call
   past its cap is discarded.  One untimed warm-up call (capped at 3 s)
   precedes it.

The capture is made once per (benchmark, relaxation, instance) under
``<output>/<benchmark id>/<relaxation>/captures/<instance>/`` and shared: the
generation of every arm and rep replays the training captures, the
evaluation replays the test captures for every method (the generated
programs, the blind arm with the LR-blind view, and the baselines wrapped as
candidate files).  During generation a program is replayed on the final
state of each training instance, one instance after the other, and selected
by its mean LR gap |z - d| / max(|z|, 1e-9) over them (no solution counts
1).  The first medium alone supplies the instance summary and LR evidence
the model sees.  Gaps are against the Gurobi 120 s all-core solve cached per
instance (direct_solve.json; ``python tools/autolr.py reference <benchmark>``
computes it).

Cost: one program generation costs about $7 of API calls (measured with
Claude Opus 5.5); the plan prints the cost estimate of a run.
Without ``--execute`` only the plan is printed; ``--execute`` runs the
selected phase.  Needs Julia and a Gurobi license, and for generation an API
key: ANTHROPIC_API_KEY (or OPENAI_API_KEY with ``--provider openai``) in the
environment, in the .env file at the repository root, or in
~/.config/autolr/<provider>_api_key.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_benchmark as rb  # noqa: E402
from benchmarks.registry import (all_benchmarks, get as get_benchmark,  # noqa: E402
                                 repo_relative, structure_dir)

DEFAULT_OUTPUT = ROOT / "results" / "primal_heuristic" / "split"
VARIANTS = ("lr", "blind")
BASELINE_METHODS = ("fj_xbar", "xbar_strict")
GENERATION_COST_USD = 7.0


@dataclass(frozen=True)
class Instance:
    key: str
    paper_id: str
    level: str
    npz: str

    @property
    def path(self) -> Path:
        return (ROOT / self.npz).resolve()


@dataclass(frozen=True)
class Arm:
    paper_id: str
    relaxation: str
    groups: tuple[str, ...]
    variant: str
    rep: int

    @property
    def key(self) -> str:
        return f"{self.paper_id}_{self.relaxation}_{self.variant}_r{self.rep}"

    def bench_arm(self) -> rb.Arm:
        return rb.Arm(self.paper_id, self.relaxation, self.groups)


def describe(paper_id: str) -> str:
    try:
        bench = get_benchmark(paper_id)
    except KeyError:
        return paper_id
    return bench.id if bench.label == bench.id else f"{bench.label} ({bench.id})"


def resolve_benchmarks(value: str) -> tuple[str, ...]:
    ids: list[str] = []
    unknown: list[str] = []
    for name in (part.strip() for part in str(value).split(",")):
        if not name:
            continue
        try:
            bid = get_benchmark(name).id
        except KeyError:
            unknown.append(name)
            continue
        if bid not in ids:
            ids.append(bid)
    if unknown:
        order = {"validation": 0, "heldout": 1}
        known = sorted(all_benchmarks(), key=lambda b: (order.get(b.split, 2), b.label, b.id))
        raise ValueError(
            f"--only: unknown benchmark {', '.join(repr(n) for n in unknown)}. Known benchmarks: "
            f"{', '.join(describe(b.id) for b in known)}")
    if not ids:
        raise ValueError("--only names no benchmark")
    return tuple(ids)


def load_instances(only: Optional[tuple[str, ...]] = None) -> dict[str, list[Instance]]:
    by_paper: dict[str, list[Instance]] = {}
    benches = all_benchmarks() if only is None else [get_benchmark(pid) for pid in only]
    for bench in benches:
        for level in ("medium", "hard"):
            for npz in bench.instances(level):
                key = f"{bench.id}__{level}__{npz.stem}"
                by_paper.setdefault(bench.id, []).append(
                    Instance(key, bench.id, level, repo_relative(npz)))
    return by_paper


TOLERANCE_ACCEPTED_REFERENCES: dict[str, float] = {
    "T01__hard__T01_c200_cs1200_1": 1.7479e-06,
}


def split(instances: list[Instance]) -> tuple[list[Instance], list[Instance]]:
    mediums = [i for i in instances if i.level == "medium"]
    hards = [i for i in instances if i.level == "hard"]
    if not mediums:
        raise ValueError(f"benchmark {describe(instances[0].paper_id)}: no medium "
                         "instance (instances/medium/*.npz)")
    if not hards:
        raise ValueError(f"benchmark {describe(instances[0].paper_id)}: no hard "
                         "instance (instances/hard/*.npz) to evaluate on")
    return mediums, hards


REFERENCE_THREADS = 0
REFERENCE_TIME_LIMIT_SEC = 120.0


def _is_protocol_reference(path: Path) -> bool:
    record = rb.read_json(path) or {}
    limit = record.get("time_limit_sec")
    return (record.get("threads") == REFERENCE_THREADS
            and isinstance(limit, (int, float))
            and abs(float(limit) - REFERENCE_TIME_LIMIT_SEC) < 1e-6)


def direct_solve_path(inst: Instance) -> Path:
    return structure_dir(inst.paper_id, ROOT / inst.npz) / "direct_solve.json"


def gurobi_reference(inst: Instance) -> dict[str, Any]:
    path = direct_solve_path(inst)
    record = (rb.read_json(path) or {}) if path.exists() and _is_protocol_reference(path) else {}
    if not record:
        return {}

    def finite(key: str) -> Optional[float]:
        value = record.get(key)
        return (float(value) if isinstance(value, (int, float))
                and abs(value) < 1e30 else None)
    transcribed = "_provenance" in record and record.get("primal_status") is None
    feasible = (record.get("has_solution", True)
                and (record.get("primal_status", "FEASIBLE_POINT") == "FEASIBLE_POINT"
                     or transcribed
                     or inst.key in TOLERANCE_ACCEPTED_REFERENCES))
    incumbent = finite("objective_value") if feasible else None
    return {"incumbent": incumbent, "bound": finite("objective_bound"),
            "sense": record.get("objective_sense"),
            "status": record.get("termination_status"),
            "time_limit_sec": record.get("time_limit_sec"),
            "threads": record.get("threads"),
            "label": "Gurobi 120 s (all cores) on that instance"}


def plan_arms(papers: tuple[str, ...], relaxation: str,
              variants: tuple[str, ...], reps: int,
              autolr_groups: Optional[dict[str, tuple[str, ...]]] = None) -> list[Arm]:
    return [Arm(bench.paper_id, bench.relaxation, bench.groups, variant, rep)
            for bench in rb.all_arms(papers, relaxation, autolr_groups)
            for variant in variants for rep in range(1, reps + 1)]


def arm_dir(output: Path, arm: Arm) -> Path:
    return output / arm.paper_id / arm.relaxation / arm.variant / f"r{arm.rep}"


def baseline_dir(output: Path, paper_id: str, relaxation: str) -> Path:
    return output / paper_id / relaxation / "baselines"


def generation_is_complete(output: Path, arm: Arm) -> bool:
    summary = rb.read_json(arm_dir(output, arm) / "generation_summary.json")
    return bool(summary and summary.get("success") and summary.get("output_path")
                and Path(summary["output_path"]).is_file())


def recorded_groups(output: Path, paper_id: str, relaxation: str) -> set[frozenset[str]]:
    base = output / paper_id / relaxation
    found: set[frozenset[str]] = set()
    for path in base.glob("captures/*/bundle_states/config.json"):
        families = ((rb.read_json(path) or {}).get("relaxation") or {}).get("families") or {}
        if families.get("names"):
            found.add(frozenset(map(str, families["names"])))
    for variant in VARIANTS:
        for path in base.glob(f"{variant}/r*/generation_summary.json"):
            keys = (rb.read_json(path) or {}).get("relax_group_keys")
            if keys:
                found.add(frozenset(map(str, keys)))
    return found


def conflicting_results(output: Path, arms: list[Arm]) -> list[str]:
    out: list[str] = []
    planned = {(a.paper_id, a.relaxation): a.groups for a in arms}
    for (paper_id, relaxation), groups in planned.items():
        other = sorted(sorted(g) for g in recorded_groups(output, paper_id, relaxation)
                       if g != frozenset(groups))
        if other:
            out.append(f"{output / paper_id / relaxation} holds results made with group keys "
                       f"{', '.join(map(str, other))}, not {list(groups)}")
    return out


GENERATION_ARGS = ("provider", "model", "base_url", "reasoning_effort", "max_output_tokens",
                   "api_timeout", "julia_timeout", "evaluation_time",
                   "recovery_budget", "min_improvement")


def generation_job(args: argparse.Namespace, arm: Arm, trains: list[Instance],
                   output: Optional[Path] = None) -> dict:
    output = (output or args.output_dir).resolve()
    train = []
    for inst in trains:
        capture = rb.capture_info(capture_dir(output, arm.paper_id,
                                              arm.relaxation, inst)) or {}
        train.append({"instance": asdict(inst),
                      "states_path": capture.get("states_path"),
                      "reference_incumbent": gurobi_reference(inst).get("incumbent")})
    return {"arm": asdict(arm), "train": train,
            "output_dir": str(output),
            "args": {k: getattr(args, k) for k in GENERATION_ARGS}}


def generation_worker(job_path: Path) -> int:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    arm_info = dict(job["arm"])
    arm_info["groups"] = tuple(arm_info["groups"])
    arm = Arm(**arm_info)
    train = [dict(item, instance=Instance(**item["instance"]))
             for item in job["train"]]
    missing = [item["instance"].key for item in train if not item.get("states_path")]
    if missing:
        print(f"[{arm.key}] no training capture for: {', '.join(missing)}",
              flush=True)
        return 2
    primary, extras = train[0], train[1:]
    target = arm_dir(Path(job["output_dir"]), arm)
    args = SimpleNamespace(**job["args"], output_dir=Path(job["output_dir"]))
    reference = gurobi_reference(primary["instance"])
    return rb.generation_worker(args, arm.bench_arm(), target=target,
                                instance=primary["instance"].path,
                                reference=reference,
                                settings_overrides={
                                    "lr_blind": arm.variant == "blind",
                                    "replay_total_budget_sec": getattr(
                                        args, "recovery_budget", None),
                                    "external_states_path": primary["states_path"],
                                    "train_label": primary["instance"].key,
                                    "extra_train_instances": [
                                        {"label": item["instance"].key,
                                         "instance_path": str(item["instance"].path),
                                         "states_path": item["states_path"],
                                         "reference_incumbent":
                                             item.get("reference_incumbent")}
                                        for item in extras],
                                    "min_improvement": float(getattr(
                                        args, "min_improvement", 0.0) or 0.0)})


def run_generation_process(args: argparse.Namespace, arm: Arm,
                           trains: list[Instance]) -> dict[str, Any]:
    output = args.output_dir.resolve()
    base = {"arm": arm.key, "train": [i.key for i in trains]}
    if generation_is_complete(output, arm) and not args.force_generation:
        return {**base, "status": "skipped", "reason": "complete generation exists"}
    target = arm_dir(output, arm)
    target.mkdir(parents=True, exist_ok=True)
    job_path = target / "generation_job.json"
    rb.write_json(job_path, generation_job(args, arm, trains, output))
    rb.write_json(target / "generation_summary.json", {
        **base, "success": False, "status": "running",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat()})
    started = time.monotonic()
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker-generate", str(job_path)]
    with (target / "generation_console.log").open("w", encoding="utf-8") as log:
        try:
            done = subprocess.run(command, cwd=ROOT, stdout=log,
                                  stderr=subprocess.STDOUT, check=False,
                                  timeout=max(args.julia_timeout * 4, 7200))
            returncode, status = done.returncode, ("ok" if done.returncode == 0
                                                   else "failed")
        except subprocess.TimeoutExpired:
            returncode, status = None, "hard_timeout"
        except OSError:
            returncode, status = None, "launch_failed"
    return {**base, "status": status, "returncode": returncode,
            "wall_sec": time.monotonic() - started}


def capture_dir(output: Path, paper_id: str, relaxation: str, inst: Instance) -> Path:
    return output / paper_id / relaxation / "captures" / inst.key


def evaluation_tasks(output: Path, arms: list[Arm], tests: dict[str, list[Instance]],
                     methods: tuple[str, ...]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if "agent" in methods:
        for arm in arms:
            for inst in tests[arm.paper_id]:
                tasks.append({"kind": "agent", "arm": arm, "instance": inst,
                              "target": arm_dir(output, arm) / "evaluation"
                              / inst.key / "agent",
                              "capture": capture_dir(output, arm.paper_id,
                                                     arm.relaxation, inst)})
    seen = set()
    for arm in arms:
        pair = (arm.paper_id, arm.relaxation)
        if pair in seen:
            continue
        seen.add(pair)
        for method in methods:
            if method == "agent":
                continue
            for inst in tests[arm.paper_id]:
                tasks.append({"kind": method, "arm": arm, "instance": inst,
                              "target": baseline_dir(output, *pair)
                              / inst.key / method,
                              "capture": capture_dir(output, *pair, inst)})
    return tasks


def capture_tasks(output: Path, arms: list[Arm],
                  tests: dict[str, list[Instance]]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for arm in arms:
        for inst in tests[arm.paper_id]:
            target = capture_dir(output, arm.paper_id, arm.relaxation, inst)
            if target not in seen:
                seen.add(target)
                tasks.append({"arm": arm, "instance": inst, "target": target})
    return tasks


def _capture_threads(args: argparse.Namespace) -> int:
    threads = int(getattr(args, "julia_threads", 0) or 0)
    return threads if threads > 1 else 0


def run_capture(args: argparse.Namespace, task: dict[str, Any]) -> dict[str, Any]:
    arm, inst, target = task["arm"], task["instance"], task["target"]
    base = {"capture": f"{arm.paper_id}_{arm.relaxation}", "instance": inst.key}
    info = rb.capture_info(target)
    threads = _capture_threads(args)
    if info is not None and not args.force_evaluation:
        if info.get("julia_threads") == threads:
            return {**base, "status": "skipped", "lr_iterations": info["lr_iterations"]}
        print(f"[capture] {base['capture']} {inst.key}: recapturing, stored "
              f"julia_threads={info.get('julia_threads')} != {threads}", flush=True)
    started = time.monotonic()
    states = rb._capture_bundle_states(
        arm.bench_arm(), target, args.julia_timeout,
        time_cap=args.evaluation_time, instance=inst.path,
        max_iterates=args.iterates, julia_threads=threads)
    info = rb.capture_info(target) if states is not None else None
    return {**base, "status": "ok" if info else "failed",
            "wall_sec": time.monotonic() - started,
            "lr_iterations": (info or {}).get("lr_iterations")}


def run_one_evaluation(args: argparse.Namespace, task: dict[str, Any],
                       baseline_paths: dict[str, Path]) -> dict[str, Any]:
    output = args.output_dir.resolve()
    arm, inst, target, method = (task["arm"], task["instance"], task["target"],
                                 task["kind"])
    base = {"arm": arm.key if method == "agent" else
            f"{arm.paper_id}_{arm.relaxation}", "instance": inst.key,
            "method": method, "mode": "replay"}
    existing = rb.read_json(target / rb.REPLAY_SUMMARY)
    if existing is not None and not args.force_evaluation:
        return {**base, "status": "skipped",
                "best_objective": existing.get("best_objective")}
    if method == "agent":
        generated = rb.read_json(arm_dir(output, arm) / "generation_summary.json")
        if not generated or not generated.get("success"):
            return {**base, "status": "generation_missing"}
        candidate = Path(generated["output_path"])
    else:
        candidate = baseline_paths[method]
    blind = method == "agent" and arm.variant == "blind"
    capture = rb.capture_info(task["capture"])
    if capture is None:
        return {**base, "status": "capture_missing"}
    result = rb._replay_evaluation(
        arm.bench_arm(), candidate, Path(capture["states_path"]), target,
        budget=args.recovery_budget, julia_timeout=args.julia_timeout,
        instance=inst.path, lr_blind=blind,
        candidate_optimizer=method != "agent", capture=capture)
    return {**base, "status": result.get("status"),
            "best_objective": result.get("best_objective"),
            "lr_gap": result.get("lr_gap"),
            "n_states_called": result.get("n_states_called")}


def gap_percent(objective: Any, reference: dict[str, Any]) -> Optional[float]:
    incumbent, sense = reference.get("incumbent"), reference.get("sense")
    if not isinstance(objective, (int, float)) or incumbent is None or sense is None:
        return None
    delta = objective - incumbent if sense == "Min" else incumbent - objective
    return 100.0 * delta / max(abs(incumbent), 1e-9)


def summary_row(task: dict[str, Any], result: dict[str, Any],
                reference: dict[str, Any]) -> dict[str, Any]:
    arm, inst = task["arm"], task["instance"]
    objective = result.get("best_objective")
    lr = {"dual_bound": result.get("dual_bound"),
          "lr_iterations": result.get("lr_iterations")}
    return {
        "paper_id": arm.paper_id, "relaxation": arm.relaxation,
        "method": task["kind"],
        "variant": arm.variant if task["kind"] == "agent" else None,
        "rep": arm.rep if task["kind"] == "agent" else None,
        "instance": inst.key, "level": inst.level, "mode": "replay",
        "status": result.get("status", "missing"), "objective": objective,
        "gurobi_incumbent": reference.get("incumbent"),
        "gurobi_status": reference.get("status"),
        "gap_percent": gap_percent(objective, reference),
        "dual_bound": lr["dual_bound"],
        "lr_iterations": lr["lr_iterations"],
        "lr_gap": rb.lr_gap(objective, lr["dual_bound"]),
        "best_at_sec": result.get("time_to_best_sec"),
        "n_states_called": result.get("n_states_called"),
        "n_states": result.get("n_states"),
        "cumulative_recovery_sec": result.get("cumulative_recovery_sec"),
    }


def _mean_cell(runs: list[dict[str, Any]], key: str, scale: float = 1.0) -> str:
    if not runs:
        return "—"
    feasible = [r for r in runs if isinstance(r["objective"], (int, float))]
    values = [scale * r[key] for r in feasible if r.get(key) is not None]
    mean = f"{sum(values) / len(values):.2f}" if values else "—"
    return f"{mean} (n={len(feasible)}/{len(runs)})"


def summarize(output: Path, arms: list[Arm], tests: dict[str, list[Instance]],
              methods: tuple[str, ...],
              budget: Optional[float] = None,
              evaluation_time: float = 120.0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in evaluation_tasks(output, arms, tests, methods):
        result = rb.read_json(task["target"] / rb.REPLAY_SUMMARY) or {}
        rows.append(summary_row(task, result, gurobi_reference(task["instance"])))
    rb.write_json(output / "summary.json", rows)

    cells: dict[tuple, list[dict]] = {}
    for row in rows:
        label = (row["method"] if row["method"] != "agent"
                 else f"agent[{row['variant']}]")
        cells.setdefault((row["paper_id"], row["relaxation"], row["level"],
                          label), []).append(row)
    columns = sorted({key[3] for key in cells},
                     key=lambda c: (not c.startswith("agent"), c))
    groups = sorted({key[:3] for key in cells},
                    key=lambda k: (k[0], k[1], k[2] != "medium"))
    header = ["| Benchmark | Relaxation | Level | " + " | ".join(columns) + " |",
              "|---|---|---|" + "---:|" * len(columns)]

    def table(key: str, scale: float) -> list[str]:
        lines = list(header)
        for paper, relaxation, level in groups:
            parts = [_mean_cell(cells.get((paper, relaxation, level, c), []),
                                key, scale) for c in columns]
            lines.append(f"| {paper} | {relaxation} | {level} | "
                         + " | ".join(parts) + " |")
        return lines

    protocol = ("Protocol: generated on the medium instances, tested on "
                "the hard instances below. Per instance one bundle LR run "
                f"of {evaluation_time:g} s with "
                "primal recovery off; every method is called once on its "
                "last usable state with the recovery budget"
                + (f" of {budget:g} s" if budget else "") + " as its time "
                "limit (a call past it is discarded). "
                "The dual bound and LR iterations are that LR run's and "
                "are shared by all methods on the instance.")
    lines = ["# Primal recovery on unseen hard instances", "", protocol, "",
             "## Gap to Gurobi", "",
             "Mean gap (%) of the best primal objective to the Gurobi 120 s "
             "incumbent over evaluation instances and generation reps; "
             "positive is worse. `n` = runs with a feasible solution / runs; "
             "gaps only where Gurobi has an incumbent.", "",
             *table("gap_percent", 1.0), "",
             "## LR gap", "",
             "Mean LR gap (%) = 100 · |best primal − dual bound| / "
             "max(|best primal|, 1e-9), with the dual bound of the LR run "
             "(best_dual_value); over runs with a feasible solution.", "",
             *table("lr_gap", 100.0)]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    def _get_help_string(self, action: argparse.Action) -> str:
        text = action.help or ""
        if (not action.option_strings or "default:" in text
                or any(action.default is v for v in (None, False, argparse.SUPPRESS))):
            return text
        return f"{text} (default: %(default)s)"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
    p.add_argument("--execute", action="store_true",
                   help="run the selected phase; without it only the plan (arms, "
                        "captures and cost estimate) is printed")
    p.add_argument("--phase", choices=("all", "generate", "evaluate", "summarize"),
                   default="all",
                   help="generate: training LR captures and program generation; "
                        "evaluate: test LR captures and replays; summarize: rebuild "
                        "summary.json/summary.md from existing results; all: the three")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                   help="results directory (default: results/primal_heuristic/split)")
    p.add_argument("--only", required=True,
                   help="benchmarks to run, comma-separated ids or folder "
                        "names (e.g. P04 or my_cfl); any benchmark under "
                        "benchmarks/")
    p.add_argument("--relaxations", choices=("autolr", "expert"), default="autolr",
                   help="the relaxation: autolr (z*: relaxations.autolr of "
                        "benchmark.json, or --autolr-groups) or expert "
                        "(relaxations.expert)")
    p.add_argument("--autolr-groups", default=None, metavar="KEY,KEY,...",
                   help="group keys of model.jl to relax as the autolr relaxation "
                        "(e.g. c3,c4), instead of relaxations.autolr of "
                        "benchmark.json; only with --only naming one benchmark")
    p.add_argument("--variants", default=",".join(VARIANTS),
                   help="program arms, comma-separated: lr (LR-aware: the program "
                        "reads the LR state) and/or blind (generated and evaluated "
                        "without it)")
    p.add_argument("--reps", type=int, default=3,
                   help="programs generated per arm (each generation is one sample "
                        "of the LLM)")
    p.add_argument("--methods", default="agent," + ",".join(BASELINE_METHODS),
                   help="methods evaluated on the hard instances, comma-separated: "
                        "agent (the generated programs), fj_xbar (FJ+x̄-RINS), "
                        "xbar_strict (x̄-RINS/RENS)")
    p.add_argument("--evaluation-time", type=float, default=120.0,
                   help="wall clock of every LR capture, seconds")
    p.add_argument("--recovery-budget", type=float, default=30.0,
                   help="time limit of the call on the replayed state, seconds "
                        "(generation and replay evaluation)")
    p.add_argument("--iterates", type=int, default=rb.MAX_ITERATES,
                   help="each replayed state carries raw_data['iterates']: the "
                        "run's latest N subproblem solutions with their "
                        "multipliers (0: none)")
    p.add_argument("--julia-threads", type=int, default=os.cpu_count() or 1,
                   help="LR captures solve the blocks of a decomposed subproblem "
                        "on this many Julia threads, as the AutoLR study does; "
                        "0 or 1 is serial. Needs --evaluation-jobs 1 "
                        "(default: every core, %(default)s here)")
    p.add_argument("--min-improvement", type=float, default=0.0,
                   help="generation: a program replaces the current best iff "
                        "its mean LR gap over the training instances is lower "
                        "by more than this (absolute, gap units)")
    p.add_argument("--generation-jobs", type=int, default=3,
                   help="program generations run in parallel")
    p.add_argument("--evaluation-jobs", type=int, default=1,
                   help="LR captures and replays run in parallel")
    p.add_argument("--force-generation", action="store_true",
                   help="generate again the programs that already exist (new API calls)")
    p.add_argument("--force-evaluation", action="store_true",
                   help="redo the LR captures and replays that already exist")
    p.add_argument("--provider", choices=("openai", "anthropic"), default="anthropic",
                   help="LLM provider of the Primal Heuristic Agent")
    p.add_argument("--model", default=None,
                   help="LLM model (default: "
                        + ", ".join(f"{m} for {k}" for k, m in rb.DEFAULT_MODELS.items())
                        + ")")
    p.add_argument("--base-url", default=None, metavar="URL",
                   help="API endpoint (default: the provider's); with --provider openai any "
                        "OpenAI-compatible server, e.g. http://localhost:8000/v1 for vLLM")
    p.add_argument("--reasoning-effort",
                   choices=("none", "low", "medium", "high", "xhigh", "max"), default="high",
                   help="reasoning effort sent with every LLM call (none: no reasoning setting for "
                        "OpenAI-compatible models; Anthropic then uses low)")
    p.add_argument("--max-output-tokens", type=int, default=128000,
                   help="output token limit of one LLM call")
    p.add_argument("--api-timeout", type=float, default=600.0,
                   help="seconds before one LLM API call is abandoned")
    p.add_argument("--julia-timeout", type=float, default=1800.0,
                   help="seconds before a Julia run (LR capture, replay, "
                        "generation check) is killed")
    p.add_argument("--worker-generate", type=Path, help=argparse.SUPPRESS)
    return p


def _choices(value: str, allowed: tuple[str, ...], option: str) -> tuple[str, ...]:
    values = tuple(dict.fromkeys(part.strip() for part in str(value).split(",")
                                 if part.strip()))
    unknown = [v for v in values if v not in allowed]
    if unknown or not values:
        raise ValueError(f"{option}: {'unknown value ' + ', '.join(unknown) if unknown else 'empty'}"
                         f"; choose from {', '.join(allowed)}")
    return values


def validate_args(args: argparse.Namespace) -> None:
    if args.model is None:
        args.model = rb.DEFAULT_MODELS[args.provider]
    args.only = resolve_benchmarks(args.only)
    args.variants = _choices(args.variants, VARIANTS, "--variants")
    args.methods = _choices(args.methods, ("agent", *BASELINE_METHODS), "--methods")
    if args.autolr_groups is not None:
        groups = tuple(dict.fromkeys(k.strip() for k in str(args.autolr_groups).split(",")
                                     if k.strip()))
        if not groups:
            raise ValueError("--autolr-groups needs at least one group key of model.jl, "
                             "e.g. --autolr-groups c3,c4")
        if len(args.only) != 1:
            raise ValueError("--autolr-groups gives the relaxation of one benchmark, but "
                             f"--only names {len(args.only)}: "
                             + ", ".join(describe(pid) for pid in args.only))
        args.autolr_groups = groups
        if args.relaxations != "autolr":
            print("note: --autolr-groups is unused: --relaxations is not autolr",
                  file=sys.stderr)
    for pid in args.only:
        bench = get_benchmark(pid)
        if args.relaxations == "expert" and not bench.relaxation("expert"):
            raise ValueError(f"benchmark {describe(pid)} has no expert relaxation "
                             "(relaxations.expert in its benchmark.json); use "
                             "--relaxations autolr")
        if (args.relaxations == "autolr" and not args.autolr_groups
                and not bench.relaxation("autolr")):
            raise ValueError(f"benchmark {describe(pid)} has no AutoLR relaxation z* "
                             "(relaxations.autolr in its benchmark.json is empty); "
                             "select one with Phase 2 (tools/autolr.py phase2) or pass "
                             "--autolr-groups KEY,KEY")
    if args.reps < 1 or args.evaluation_time <= 0 or args.recovery_budget <= 0:
        raise ValueError("--reps, --evaluation-time and --recovery-budget "
                         "must be positive")
    if args.generation_jobs < 1 or args.evaluation_jobs < 1:
        raise ValueError("--generation-jobs and --evaluation-jobs must be at least 1")
    if not args.min_improvement >= 0:
        raise ValueError("--min-improvement must be >= 0")
    if _capture_threads(args) and args.evaluation_jobs > 1:
        raise ValueError("parallel LR captures use every core; run them with "
                         "--evaluation-jobs 1 or pass --julia-threads 0")


def autolr_overrides(args: argparse.Namespace) -> Optional[dict[str, tuple[str, ...]]]:
    groups = getattr(args, "autolr_groups", None)
    return {args.only[0]: tuple(groups)} if groups else None


def estimate_lines(args: argparse.Namespace, n_generations: int, n_captures: int,
                   n_replays: int) -> list[str]:
    model = ("" if args.model == rb.DEFAULT_MODELS["anthropic"]
             else f"; {args.model} will cost differently")
    lines = [f"Estimated API cost: ~${n_generations * GENERATION_COST_USD:,.0f} "
             f"({n_generations} program generations x ~${GENERATION_COST_USD:g}, "
             f"measured with Claude Opus 5.5{model})."]
    lines.append(f"Runs: {n_generations} program generations ({args.generation_jobs} at a time; "
                 f"--generation-jobs), {n_captures} LR captures of {args.evaluation_time:g} s and "
                 f"{n_replays} replays of at most {args.recovery_budget:g} s "
                 f"({args.evaluation_jobs} at a time; --evaluation-jobs).")
    return lines


def main() -> int:
    p = parser()
    args = p.parse_args()
    if args.worker_generate:
        return generation_worker(args.worker_generate)
    output = args.output_dir.resolve()
    try:
        validate_args(args)
        instances = load_instances(args.only)
        missing = [pid for pid in args.only if pid not in instances]
        if missing:
            raise ValueError("no instances in benchmarks/<split>/<name>/instances/"
                             "{medium,hard}/ for: "
                             + ", ".join(describe(pid) for pid in missing))
        trains, tests = {}, {}
        for pid in args.only:
            trains[pid], tests[pid] = split(instances[pid])
    except (ValueError, OSError) as exc:
        p.exit(2, f"{p.prog}: error: {exc}\n")
    arms = plan_arms(args.only, args.relaxations, args.variants, args.reps,
                     autolr_groups=autolr_overrides(args))

    n_eval = len(evaluation_tasks(output, arms, tests, args.methods))
    done = [a for a in arms if generation_is_complete(output, a)]
    print(f"{len(arms)} generation runs"
          + (f" ({len(done)} already complete)" if done else "") + ": "
          + ", ".join(a.key for a in arms))
    for pid in args.only:
        relaxations = {a.relaxation: a.groups for a in arms if a.paper_id == pid}
        print(f"[{describe(pid)}] relax " + "; ".join(
            f"{name}: {','.join(groups)}" for name, groups in relaxations.items()))
        print(f"[{describe(pid)}] generate on " + ", ".join(i.key for i in trains[pid])
              + "; evaluate on " + ", ".join(i.key for i in tests[pid]))
    n_train_cap = len(capture_tasks(output, arms, trains))
    print(f"{n_train_cap} training LR captures of "
          f"{args.evaluation_time:g} s, shared by the arms and reps of a benchmark")
    n_cap = len(capture_tasks(output, arms, tests))
    print(f"{n_cap} LR captures of {args.evaluation_time:g} s (recovery off, "
          f"replayed from their last usable state), then {n_eval} replays under "
          f"a {args.recovery_budget:g} s recovery budget "
          f"(methods: {', '.join(args.methods)})")
    pending = [a for a in arms if args.force_generation or a not in done]
    if args.phase in ("evaluate", "summarize"):
        pending = []
    n_caps = ((n_train_cap if args.phase in ("all", "generate") else 0)
              + (n_cap if args.phase in ("all", "evaluate") else 0))
    for line in estimate_lines(args, len(pending), n_caps,
                               n_eval if args.phase in ("all", "evaluate") else 0):
        print(line)

    instances = [inst for pid in args.only for inst in [*trains[pid], *tests[pid]]]
    no_file = [inst for inst in instances if not (direct_solve_path(inst).is_file()
                                                  and _is_protocol_reference(direct_solve_path(inst)))]
    no_incumbent = [inst for inst in instances if inst not in no_file
                    and gurobi_reference(inst).get("incumbent") is None]
    if no_file:
        print(f"no Gurobi incumbent for {len(no_file)} instances: "
              + ", ".join(inst.key for inst in no_file))
        labels = list(dict.fromkeys(get_benchmark(inst.paper_id).label for inst in no_file))
        command = ("python tools/autolr.py reference " + labels[0] if len(labels) == 1 else
                   f"python tools/autolr.py reference <benchmark> for each of {', '.join(labels)}")
        other = sum(direct_solve_path(inst).is_file() for inst in no_file)
        print("  -> their Gurobi reference (direct_solve.json, 120 s on every core) is missing"
              + (f" ({other} of them hold another solve: add --force)" if other else "")
              + f", so the summary has no gap to Gurobi for them. Compute it first: {command} "
              "(or experiments/relaxation_design/run_policies.sh prewarm for a Phase 1 plan)")
    if no_incumbent:
        print(f"Gurobi found no feasible solution in 120 s on {len(no_incumbent)} "
              "instances (no gap to Gurobi for them): "
              + ", ".join(inst.key for inst in no_incumbent))

    conflicts = conflicting_results(output, arms)
    for line in conflicts:
        print(f"!! {line}")
    if conflicts:
        print("!! use another --output-dir, remove that folder, or pass "
              "--force-generation --force-evaluation to redo it")
    if not args.execute:
        print("Dry-run only. Add --execute to start.")
        return 0
    if conflicts and not (args.force_generation and args.force_evaluation):
        p.exit(2, f"{p.prog}: error: existing results were made with another relaxation "
                  "(see the !! lines above)\n")

    output.mkdir(parents=True, exist_ok=True)
    rb.write_json(output / "protocol.json", {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "split": {pid: {"generate": [i.key for i in trains[pid]],
                        "evaluate": [i.key for i in tests[pid]]}
                  for pid in args.only},
        "arms": [asdict(a) for a in arms],
        "generation": {"bundle_states": True,
                       "state_selection": "last usable state of the capture",
                       "training": "one call per medium instance, in order; "
                                   "selection by the mean LR gap",
                       "min_improvement": args.min_improvement,
                       "recovery_budget_sec": args.recovery_budget,
                       "loop": "history",
                       "capture_span": "trajectory", "provider": args.provider,
                       "model": args.model, "reasoning_effort": args.reasoning_effort},
        "evaluation": {"mode": "replay",
                       "budget_sec": args.evaluation_time,
                       "iterates": args.iterates,
                       "julia_threads": _capture_threads(args),
                       "recovery_budget_sec": args.recovery_budget,
                       "capture": "one per (paper, relaxation, instance), "
                                  "recovery off, shared by all methods",
                       "methods": list(args.methods), "zero_dual_start": True,
                       "gurobi_reference": "direct_solve.json, 120 s, all cores"},
        "source_hashes": rb.source_hashes(),
    })

    if args.phase in ("all", "generate"):
        if any(args.force_generation or not generation_is_complete(output, a)
               for a in arms):
            key_env = rb.API_KEY_ENVS[args.provider]
            try:
                os.environ.setdefault(key_env, rb.resolve_api_key(args.provider))
            except RuntimeError as exc:
                p.exit(2, f"{p.prog}: error: {exc}\n")
        pending = [a for a in arms
                   if args.force_generation or not generation_is_complete(output, a)]
        train_captures = []
        with concurrent.futures.ThreadPoolExecutor(args.evaluation_jobs) as pool:
            futures = [pool.submit(run_capture, args, task)
                       for task in capture_tasks(output, pending, trains)]
            for future in concurrent.futures.as_completed(futures):
                train_captures.append(future.result())
                rb.write_json(output / "train_capture_records.json", train_captures)
                print(json.dumps(train_captures[-1], sort_keys=True), flush=True)
        records: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(args.generation_jobs) as pool:
            futures = [pool.submit(run_generation_process, args, arm,
                                   trains[arm.paper_id]) for arm in arms]
            for future in concurrent.futures.as_completed(futures):
                records.append(future.result())
                rb.write_json(output / "generation_records.json", records)
                print(json.dumps(records[-1], sort_keys=True), flush=True)

    if args.phase in ("all", "evaluate"):
        baseline_paths = rb.prepare_replay_baselines(output, args.methods)
        captures = []
        with concurrent.futures.ThreadPoolExecutor(args.evaluation_jobs) as pool:
            futures = [pool.submit(run_capture, args, task)
                       for task in capture_tasks(output, arms, tests)]
            for future in concurrent.futures.as_completed(futures):
                captures.append(future.result())
                rb.write_json(output / "capture_records.json", captures)
                print(json.dumps(captures[-1], sort_keys=True), flush=True)
        tasks = evaluation_tasks(output, arms, tests, args.methods)
        records = []
        with concurrent.futures.ThreadPoolExecutor(args.evaluation_jobs) as pool:
            futures = [pool.submit(run_one_evaluation, args, task, baseline_paths)
                       for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                records.append(future.result())
                rb.write_json(output / "evaluation_records_replay.json", records)
                summarize(output, arms, tests, args.methods, args.recovery_budget,
                          evaluation_time=args.evaluation_time)
                print(json.dumps(records[-1], sort_keys=True), flush=True)

    summarize(output, arms, tests, args.methods, args.recovery_budget,
              evaluation_time=args.evaluation_time)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
