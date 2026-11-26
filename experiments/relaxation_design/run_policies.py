#!/usr/bin/env python3
"""Phase 1 driver of the paper's relaxation-design experiment (Section 4).

Four policies pair an initialization with a Stage 2 search strategy:

    1  Random--Random   random initial pool, seeded random search
    2  Random--BO       random initial pool, Tanimoto GP-UCB search
    3  LLM--BO          LLM initial pool,    Tanimoto GP-UCB search
    4  LLM--LLM         LLM initial pool,    LLM search  (the Relaxation Design Agent)

Every policy evaluates 3 initial masks plus at most 2m-3 searched masks
(m = number of constraint families), each scored by Dual AUC at T = 120 s, on
every medium and hard instance of every benchmark, for R = 3 replicates.
Policies sharing an initialization start from the same frozen 3-mask pool.

    ./run_policies.sh manifest                    # instance list (the paper's 20 benchmarks)
    ./run_policies.sh manifest --papers my_cfl    # ... or the benchmarks named (id or folder name)
    ./run_policies.sh plan --instances P01__medium__P01_75_90_0.90_1
    ./run_policies.sh prewarm                     # structure detection + Gurobi reference
    ./run_policies.sh worker --jobs 8             # run the plan, 8 at a time
    ./run_policies.sh status                      # progress per policy
    ./run_policies.sh 4 P01__medium__P01_75_90_0.90_1   # one policy, one instance

Instance keys are ``<id>__<level>__<npz stem>``, e.g.
``P01__medium__P01_75_90_0.90_1``; run_id = ``<policy tag>_<key>_r<r>``
with the policy tags ``p1_random_random``, ``p2_random_bo``, ``p3_llm_bo`` and
``p4_llm_llm``.  Results go to ``results/relaxation_design/<study>/`` (default
study ``phase1``), with the shared evaluation cache in ``<study>/cache``.

All runs of one instance should stay on one machine: they share the
evaluation cache.  The frozen random pools come from
``sha256("phase1:<key>:<r>")``, so an instance gets the same pools on every
machine.

Benchmarks can be named by id (``P01``) or folder name wherever a command
takes one (``--papers``, and the first part of an instance key:
``P01_capacitated_lot_sizing__medium__P01_75_90_0.90_1`` is the same instance
as ``P01__medium__P01_75_90_0.90_1``).

``--llm gpt`` (``PHASE1_LLM=gpt``) lets an OpenAI model (GPT-5.6-sol,
``OPENAI_MODEL``) write the LLM pools and run the Stage 2 agent instead of
Claude (pool label ``gpt<r>``, policy tags ``p3_gpt_bo`` / ``p4_gpt_gpt``,
results in ``<study>_gpt``).

Another model or endpoint (``tools/autolr.py`` passes these):
``--model NAME`` (``PHASE1_MODEL``) uses another model of the ``--llm`` API;
a model other than the default writes to ``<study>[_gpt]_m-<slug>`` and labels
its frozen pools ``<llm>-<slug>-<r>``, so its runs never mix with the default
model's (the LR evaluation cache is still shared).  ``--base-url URL``
(``PHASE1_BASE_URL``) calls another endpoint; with ``--llm gpt`` that is any
OpenAI-compatible server, and the Stage 2 agent then uses Chat Completions
instead of the Responses API.  ``--reasoning-effort LEVEL``
(``PHASE1_REASONING_EFFORT``; ``none`` sends no reasoning setting) replaces
the default ``high``.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
FRAMEWORK = REPO / "relaxation_design"
CONFIGS = FRAMEWORK / "configs"
BASE_CFG = CONFIGS / "phase1.json"
RESULTS_ROOT = REPO / "results" / "relaxation_design"
sys.path.insert(0, str(REPO))
from relaxation_design.llm.profiles import (  # noqa: E402
    REASONING_EFFORTS,
    is_default_model,
    model_slug,
    model_suffix,
)
from benchmarks.registry import (  # noqa: E402
    Benchmark,
    UnknownBenchmarkError,
    all_benchmarks,
    canonical_key,
    display_order,
    get as get_benchmark,
    get_many,
    paper_benchmarks,
    repo_relative,
)
DEFAULT_STUDY = "phase1"
STUDY = os.environ.get("PHASE1_STUDY") or DEFAULT_STUDY
if not re.fullmatch(r"[A-Za-z0-9_]+", STUDY):
    raise SystemExit(f"PHASE1_STUDY={STUDY!r}: use letters, digits and _ only")
MANIFEST = RESULTS_ROOT / f"{STUDY}_instances.tsv"
PY = Path(sys.executable)

ARMS: dict[int, tuple[str, str, str, str]] = {
    1: ("phase1_random.json", "random", "p1_random_random", ""),
    2: ("phase1_bo.json", "random", "p2_random_bo", ""),
    3: ("phase1_bo.json", "llm", "p3_llm_bo", ""),
    4: ("phase1_llm.json", "llm", "p4_llm_llm", "llm"),
}

OPENAI_MODEL = "gpt-5.6-sol"

LLM_PROFILES: dict[str, dict[str, str | None]] = {
    "claude": {"backend": "anthropic", "model": None, "label": "claude", "tag": "llm", "suffix": "",
               "key_env": "ANTHROPIC_API_KEY"},
    "gpt": {"backend": "openai", "model": OPENAI_MODEL, "label": "gpt", "tag": "gpt",
            "suffix": "_gpt", "reasoning_effort": "high", "key_env": "OPENAI_API_KEY"},
}


def llm_name() -> str:
    name = os.environ.get("PHASE1_LLM") or "claude"
    if name not in LLM_PROFILES:
        raise SystemExit(f"--llm {name!r}: expected one of {sorted(LLM_PROFILES)}")
    return name


def llm_profile() -> dict[str, str | None]:
    profile = dict(LLM_PROFILES[llm_name()])
    backend = str(profile["backend"])
    model = (os.environ.get("PHASE1_MODEL") or "").strip()
    if not is_default_model(backend, model) and model != profile["model"]:
        slug = model_slug(model)
        profile.update(model=model, suffix=f"{profile['suffix']}{model_suffix(backend, model)}",
                       label=f"{profile['label']}-{slug}-")
    base_url = (os.environ.get("PHASE1_BASE_URL") or "").strip()
    if base_url:
        profile["base_url"] = base_url
        if backend == "openai":
            profile["api"] = "chat"
    effort = (os.environ.get("PHASE1_REASONING_EFFORT") or "").strip()
    if effort:
        if effort not in REASONING_EFFORTS:
            raise SystemExit(f"--reasoning-effort {effort!r}: expected one of {', '.join(REASONING_EFFORTS)}")
        profile["reasoning_effort"] = "" if effort == "none" else effort
    return profile


def llm_key_missing() -> str | None:
    name = str(llm_profile()["key_env"])
    return None if child_env().get(name) else name


def arm_tag(exp: int, profile: dict[str, str | None] | None = None) -> str:
    profile = profile or llm_profile()
    return "_".join(str(profile["tag"]) if part == "llm" else part
                    for part in ARMS[exp][2].split("_"))


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def no_extras() -> bool:
    return os.environ.get("PHASE1_NO_EXTRAS", "") not in ("", "0")


RESULTS_DIRNAME = STUDY


def study_dir(suffix: str = "") -> Path:
    return RESULTS_ROOT / f"{RESULTS_DIRNAME}{suffix}"


def results_dir() -> Path:
    return study_dir(str(llm_profile()["suffix"]))


def gen_dir() -> Path:
    return study_dir() / "_configs"


def default_plan_dir() -> Path:
    return results_dir() / "_plan"


def default_server() -> str:
    return os.environ.get("PHASE1_SERVER") or socket.gethostname()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def atomic_json(path: Path, payload: Any) -> None:
    atomic_write(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


@contextlib.contextmanager
def flock(path: Path, blocking: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
    except BlockingIOError:
        handle.close()
        raise
    try:
        yield handle
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def csv_set(raw: str | None) -> set[str]:
    return {part.strip() for part in (raw or "").split(",") if part.strip()}


def csv_list(raw: str | None) -> list[str]:
    return list(dict.fromkeys(part.strip() for part in (raw or "").split(",") if part.strip()))


class UsageError(ValueError):
    pass


def benchmark_ids(raw: str | None) -> list[str]:
    try:
        return [b.id for b in get_many(csv_list(raw))]
    except UnknownBenchmarkError as error:
        raise UsageError(str(error)) from None


def instance_keys(raw: str | None) -> list[str]:
    try:
        return list(dict.fromkeys(canonical_key(k) for k in csv_list(raw)))
    except (UnknownBenchmarkError, ValueError) as error:
        raise UsageError(str(error)) from None


def benchmark_text(paper_id: str) -> str:
    try:
        b = get_benchmark(paper_id)
    except KeyError:
        return str(paper_id)
    return b.label if b.label == b.id else f"{b.label} ({b.id})"


def parse_key_file_text(text: str) -> str:
    value = text.strip()
    match = re.fullmatch(r"(?:export\s+)?[A-Za-z_]\w*\s*=\s*(.*)", value, flags=re.DOTALL)
    if match:
        value = match.group(1).strip().strip("'\"").strip()
    return value


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    dotenv = REPO / ".env"
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.removeprefix("export ").split("=", 1)
            env.setdefault(name.strip(), value.strip().strip("'\""))
    for profile in LLM_PROFILES.values():
        name = str(profile["key_env"])
        key_file = Path.home() / ".config" / "autolr" / name.lower()
        if not env.get(name) and key_file.is_file():
            key = parse_key_file_text(key_file.read_text(encoding="utf-8"))
            if key:
                env[name] = key
    for name in ("JULIA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


@dataclass(frozen=True)
class Instance:
    key: str
    paper_id: str
    domain: str
    npz: str
    level: str = ""


def instance_for(paper_id: str, npz: str) -> Instance:
    npz = os.path.normpath(npz)
    bench = get_benchmark(paper_id)
    path = (REPO / npz).resolve()
    try:
        rel = path.relative_to(bench.instances_dir.resolve())
    except ValueError:
        raise ValueError(f"{npz}: expected {repo_relative(bench.instances_dir)}/<level>/<file>.npz") from None
    sub = rel.parts[:-1]
    key = "__".join((bench.id, *sub, path.stem))
    return Instance(key, bench.id, bench.split, npz, "/".join(sub))


def resolve_key(key: str) -> Instance:
    key = canonical_key(key)
    paper, rest = key.split("__", 1)
    rel = rest.replace("__", "/")
    npz = get_benchmark(paper).instances_dir / f"{rel}.npz"
    if not npz.is_file():
        raise ValueError(f"{key!r}: {npz} not found")
    return instance_for(paper, repo_relative(npz))


MANIFEST_HEADER = ("key", "paper_id", "level", "npz")


def read_manifest(path: Path = MANIFEST) -> list[Instance]:
    out: list[Instance] = []
    cols_by_name: dict[str, int] | None = None
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split("\t")
        head = [c.strip().lower() for c in cols]
        if cols_by_name is None and "npz" in head and ("key" in head or "paper_id" in head):
            cols_by_name = {name: i for i, name in enumerate(head)}
            continue
        if cols_by_name is not None:
            def cell(name: str) -> str:
                i = cols_by_name.get(name)  # type: ignore[union-attr]
                return cols[i].strip() if i is not None and i < len(cols) else ""

            npz, paper, key = cell("npz"), cell("paper_id"), cell("key")
            if not npz:
                raise ValueError(f"{path}:{n}: no npz column value")
            inst = instance_for(paper or Path(npz).parts[2], npz)
            if key and canonical_key(key) != inst.key:
                raise ValueError(f"{path}:{n}: key {key!r} does not match {npz} (expected {inst.key!r})")
            out.append(inst)
            continue
        if len(cols) < 2:
            raise ValueError(f"{path}:{n}: expected paper_id<TAB>npz_path")
        out.append(instance_for(cols[0].strip(), cols[1].strip()))
    keys = [inst.key for inst in out]
    dupes = {k for k in keys if keys.count(k) > 1}
    if dupes:
        raise ValueError(f"{path}: duplicate instance keys {sorted(dupes)}")
    return out


def manifest_benchmarks(papers: str | None, root: str | Path | None = None,
                        ) -> tuple[list[Benchmark], list[Benchmark]]:
    names = csv_list(papers)
    if names:
        try:
            return get_many(names, root), []
        except UnknownBenchmarkError as error:
            raise UsageError(str(error)) from None
    chosen = paper_benchmarks(root)
    return chosen, display_order(b for b in all_benchmarks(root=root) if b not in chosen)


def cmd_manifest(args: argparse.Namespace) -> int:
    benches, left_out = manifest_benchmarks(args.papers)
    rows: list[Instance] = []
    for bench in benches:
        try:
            npzs = bench.instances()
        except (OSError, ValueError) as error:
            raise UsageError(str(error)) from None
        for npz in npzs:
            if args.glob and not npz.match(args.glob):
                continue
            rows.append(instance_for(bench.id, repo_relative(npz)))
    rows.sort(key=lambda i: (i.paper_id, i.level, i.npz))
    lines = [
        "# Phase 1 instance manifest. Columns: key<TAB>paper_id<TAB>level<TAB>npz",
        "# (npz paths are relative to the repository root). Key = <id>__<level>__<npz-stem>.",
        f"# Regenerate: ./run_policies.sh manifest {' '.join(sys.argv[2:])}".rstrip(),
        "\t".join(MANIFEST_HEADER),
    ]
    row_line = lambda i: f"{i.key}\t{i.paper_id}\t{i.level}\t{i.npz}"  # noqa: E731
    by_level: dict[str, list[Instance]] = {}
    for i in rows:
        by_level.setdefault(i.level, []).append(i)
    for level in sorted(by_level, key=lambda x: (x == "", x)):
        lines.append(f"# --- {level or 'unclassified'} ---")
        lines += [row_line(i) for i in by_level[level]]
    out = Path(args.output)
    atomic_write(out, "\n".join(lines) + "\n")
    per_level = ", ".join(f"{level}: {len(v)}" for level, v in sorted(by_level.items()) if level)
    print(f"[manifest] {out.relative_to(REPO) if out.is_relative_to(REPO) else out}: "
          f"{len(rows)} instances over {len({i.paper_id for i in rows})} benchmarks"
          + (f" ({per_level})" if per_level else ""))
    empty = [benchmark_text(b.id) for b in benches if b.id not in {i.paper_id for i in rows}]
    if empty:
        print(f"[manifest] !! no instances from: {', '.join(empty)} "
              "(none under instances/medium/ or instances/hard/"
              + (", or none matching --glob)" if args.glob else ")"), file=sys.stderr)
    if left_out:
        print(f"[manifest] not included (outside the paper's benchmarks): "
              f"{', '.join(benchmark_text(b.id) for b in left_out)}; "
              "name a benchmark in --papers to include it")
    return 0


RUN_THREADS = os.cpu_count() or 1


def lr_overrides() -> dict[str, Any]:
    return {"subproblem_parallel": True, "julia_threads": RUN_THREADS}


def cache_dir() -> Path:
    return study_dir() / "cache"


def base_cfg() -> dict[str, Any]:
    sys.path.insert(0, str(FRAMEWORK))
    from autolr.config import load_config

    cfg = load_config(BASE_CFG, require_instances=False)
    cache = dict(cfg.get("evaluation_cache") or {})
    cache["dir"] = str(cache_dir())
    cfg["evaluation_cache"] = cache
    cfg["lr"] = {**(cfg.get("lr") or {}), **lr_overrides()}
    return cfg


def instance_json(inst: Instance) -> dict[str, str]:
    return {
        "paper_id": inst.paper_id,
        "domain": inst.domain,
        "instance_path": inst.npz,
    }


def seed_string(inst: Instance, rep: int) -> str:
    return f"phase1:{inst.key}:{rep}"


class PrepError(RuntimeError):
    pass


def prep_path(plan_dir: Path, key: str) -> Path:
    return plan_dir / "prep" / f"{key}.json"


def prep_instance(inst: Instance, reps: int, seed: bool, bootstrap: bool,
                  plan_dir: Path | None, cfg: dict[str, Any] | None = None,
                  log=print) -> dict[str, Any]:
    import numpy as np
    from autolr.config import instance_entry
    from autolr.core.eval_cache import EvaluationCache
    from autolr.search.bo import family_space

    cfg = cfg or base_cfg()
    abs_inst = instance_entry(cfg, instance_json(inst))
    graph = Path(abs_inst["structure_detection_dir"]) / "graphs.json"
    if not graph.is_file() and bootstrap:
        from autolr.core.structure import ensure_labels_bootstrapped

        log(f"[prep] {inst.key}: no graphs.json yet, bootstrapping structure detection")
        result = ensure_labels_bootstrapped(abs_inst, cfg)
        log(f"[prep] {inst.key}: bootstrap {result.get('status')} ({result.get('reason') or ''})")
    if not graph.is_file():
        raise PrepError(f"{inst.key}: {graph.relative_to(REPO)} missing (structure detection not run for this npz)")
    ctx, space = family_space(abs_inst)
    budget = 2 * ctx.m - 3
    if budget < 1 or len(space) < 3:
        raise PrepError(f"{inst.key}: m={ctx.m}, space={len(space)} -- too small for 3 initial + 2m-3 selections")
    seeded: list[str] = []
    if seed:
        cache = EvaluationCache(cfg)
        for r in range(1, reps + 1):
            label = f"random{r}"
            if cache.get_init_pool(abs_inst, label):
                continue
            digest = hashlib.sha256(seed_string(inst, r).encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            picks = [space[i] for i in rng.choice(len(space), size=3, replace=False)]
            pool = [{
                "indices": list(ctx.mask_to_indices(m)),
                "origin": {"method": "llm", "label_id": f"random{r}_{k}", "generator": "llm",
                           "families": ctx.mask_to_families(m),
                           "reasoning": "Phase 1: uniform random initial pool (in place of the LLM pool)"},
                "source": "llm",
            } for k, m in enumerate(picks, 1)]
            cache.put_init_pool(abs_inst, pool, label)
            seeded.append(label)
            log(f"# seeded {inst.key} {label}: " + ", ".join("+".join(p["origin"]["families"]) for p in pool))
    record = {"key": inst.key, "npz": inst.npz, "m": ctx.m, "space": len(space), "budget": budget,
              "updated_at": now()}
    if plan_dir is not None:
        atomic_json(prep_path(plan_dir, inst.key), record)
    return {**record, "seeded": seeded}


def pool_frozen(cfg: dict[str, Any], inst: Instance, label: str) -> bool:
    from autolr.config import instance_entry
    from autolr.core.eval_cache import EvaluationCache

    return bool(EvaluationCache(cfg).get_init_pool(instance_entry(cfg, instance_json(inst)), label))


def llm_candidates(init: str) -> dict[str, Any]:
    if init != "llm":
        return {"enabled": False, "backend": "anthropic"}
    profile = llm_profile()
    backend = str(profile["backend"])
    out: dict[str, Any] = {"enabled": True, "backend": backend}
    overrides = {k: profile[k] for k in ("model", "base_url", "api") if profile.get(k)}
    if profile.get("reasoning_effort") is not None:
        overrides["reasoning_effort"] = profile["reasoning_effort"]
    if overrides:
        out[backend] = overrides
    return out


STALL_MIN_REL = 0.01


def stall_patience(paper_id: str) -> int:
    return int((get_benchmark(paper_id).meta.get("search") or {}).get("stall_patience", 0))


def write_run_config(job: dict[str, Any], budget: int) -> Path:
    arm_cfg, init, _tag, strat = ARMS[job["exp"]]
    gdir = gen_dir()
    stage2: dict[str, Any] = {}
    if strat:
        stage2["strategy"] = strat
    stage2["random"] = {"seed": 2000 + job["rep"]}
    stage2["stall_patience"] = stall_patience(job["paper_id"])
    stage2["stall_min_rel_improvement"] = STALL_MIN_REL
    overlay: dict[str, Any] = {
        "extends": os.path.relpath(CONFIGS / arm_cfg, gdir),
        "run_id": job["run_id"],
        "results_dir": os.path.relpath(results_dir(), FRAMEWORK),
        "budget": {"search_budget": budget},
        "candidates": {"llm": llm_candidates(init)},
        "stage1": {"shared_init_pool_label": job["label"]},
        "stage2": stage2,
        "instances": [instance_json(resolve_key(job["key"]))],
        "evaluation_cache": {"dir": os.path.relpath(cache_dir(), FRAMEWORK)},
        "lr": lr_overrides(),
    }
    if os.environ.get("PHASE1_TRIAL_SEC"):
        overlay["budget"]["stage1_trial_sec"] = float(os.environ["PHASE1_TRIAL_SEC"])
        overlay["budget"]["stage2_trial_sec"] = float(os.environ["PHASE1_TRIAL_SEC"])
    if os.environ.get("PHASE1_SEARCH_BUDGET"):
        overlay["budget"]["search_budget"] = min(budget, int(os.environ["PHASE1_SEARCH_BUDGET"]))
    path = gdir / f"{job['run_id']}.json"
    atomic_json(path, overlay)
    return path


def run_status(run_id: str) -> str | None:
    states = sorted((results_dir() / run_id).glob("attempt_*/experiment_state.json"))
    for path in states:
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("status") == "completed":
                return "completed"
        except (OSError, json.JSONDecodeError):
            continue
    return "started" if states else None


def make_jobs(instances: list[Instance], exps: list[int], reps: int,
              server: str, budgets: dict[str, int | None]) -> list[dict[str, Any]]:
    jobs = []
    llm_label = llm_profile()["label"]
    for inst in instances:
        for exp in exps:
            init, tag = ARMS[exp][1], arm_tag(exp)
            for r in range(1, reps + 1):
                run_id = f"{tag}_{inst.key}_r{r}"
                jobs.append({
                    "exp": exp, "tag": tag, "key": inst.key, "paper_id": inst.paper_id,
                    "npz": inst.npz, "rep": r,
                    "label": f"random{r}" if init == "random" else f"{llm_label}{r}",
                    "init": init, "run_id": run_id,
                    "config": str((gen_dir() / f"{run_id}.json").relative_to(REPO)),
                    "server": server, "budget": budgets.get(inst.key),
                    "seed": seed_string(inst, r) if init == "random" else None,
                })
    return jobs


class NotInManifest(UsageError):
    pass


def select_instances(args: argparse.Namespace) -> list[Instance]:
    manifest = Path(args.manifest)
    if not manifest.is_file():
        raise NotInManifest(
            f"{manifest} does not exist -- run `./run_policies.sh manifest` first")
    keys = set(instance_keys(getattr(args, "instances", None)))
    papers = benchmark_ids(getattr(args, "papers", None))
    instances = read_manifest(manifest)
    if keys:
        unknown = sorted(keys - {i.key for i in instances})
        if unknown:
            hint = ""
            for key in unknown:
                try:
                    inst = resolve_key(key)
                except (KeyError, ValueError):
                    continue
                hint = (f" ({key} is {inst.npz}, which the manifest leaves out"
                        + ("; it is not under instances/medium/ or instances/hard/)" if not inst.level else ")"))
                break
            raise NotInManifest(
                f"not in {manifest.name}: {', '.join(unknown)}{hint}. Write a manifest that "
                "includes it: `./run_policies.sh manifest --papers <benchmark>,...`.")
        instances = [i for i in instances if i.key in keys]
    if papers:
        unknown = [p for p in papers if p not in {i.paper_id for i in instances}]
        if unknown:
            raise NotInManifest(
                f"no instances in {manifest.name} for benchmark(s) "
                f"{', '.join(benchmark_text(p) for p in unknown)}. Write a manifest that includes "
                f"them: `./run_policies.sh manifest --papers {','.join(papers)}`.")
        instances = [i for i in instances if i.paper_id in papers]
    return instances


def summarise(jobs: list[dict[str, Any]]) -> list[str]:
    lines = [f"instances={len({j['key'] for j in jobs})} jobs={len(jobs)}"]
    for exp in sorted({j["exp"] for j in jobs}):
        lines.append(f"  policy {exp}: {sum(1 for j in jobs if j['exp'] == exp)} jobs")
    evals = sum((j["budget"] or 0) + 3 for j in jobs)
    unknown = sum(1 for j in jobs if j["budget"] is None)
    lines.append(f"  evaluations={evals}"
                 + (f" (only the 3 initial ones counted for {unknown} jobs whose search budget "
                    "is not known yet)" if unknown else ""))
    return lines


def write_jobs(plan_dir: Path, jobs: list[dict[str, Any]]) -> None:
    atomic_json(plan_dir / "jobs.json", jobs)
    cols = ["run_id", "exp", "key", "rep", "label", "server", "budget", "config", "npz"]
    atomic_write(plan_dir / "jobs.tsv", "\t".join(cols) + "\n" + "".join(
        "\t".join("" if j[c] is None else str(j[c]) for c in cols) + "\n" for j in jobs))


def cmd_plan(args: argparse.Namespace) -> int:
    me = args.me or default_server()
    exps = sorted(int(e) for e in csv_set(args.exps))
    instances = select_instances(args)
    plan_dir = Path(args.plan_dir)

    cfg = base_cfg()
    budgets: dict[str, int | None] = {}
    seed = (not args.dry and not args.no_seed) and any(ARMS[e][1] == "random" for e in exps)
    errors: dict[str, str] = {}
    for inst in instances:
        try:
            rec = prep_instance(inst, args.reps, seed=seed, bootstrap=False,
                                plan_dir=None if args.dry else plan_dir, cfg=cfg,
                                log=lambda s: print(s, file=sys.stderr))
            budgets[inst.key] = rec["budget"]
        except PrepError as exc:
            budgets[inst.key] = None
            errors[inst.key] = str(exc)
    jobs = make_jobs(instances, exps, args.reps, me, budgets)
    for job in jobs:
        job["status"] = run_status(job["run_id"])

    manifest = Path(args.manifest)
    print(f"[plan] policies {','.join(map(str, exps))}, {args.reps} replicate(s), "
          f"{len({i.paper_id for i in instances})} benchmark(s), manifest "
          f"{manifest.relative_to(REPO) if manifest.resolve().is_relative_to(REPO) else manifest}"
          + (f", machine label {args.me}" if args.me else ""))
    for line in summarise(jobs):
        print("[plan] " + line)
    done = sum(1 for j in jobs if j["status"] == "completed")
    print(f"[plan] already completed: {done} run(s)")
    if errors:
        print(f"[plan] search budget (2m-3, m = number of constraint families) not known yet for "
              f"{len(errors)} instance(s): their structure detection has not run (no graphs.json).")
        for err in list(errors.values())[: args.show_errors]:
            print(f"[plan]   {err}")
        if len(errors) > args.show_errors:
            print(f"[plan]   ... {len(errors) - args.show_errors} more")
        print("[plan] That is expected on a first run. To compute it now, run "
              + ("this plan without --dry, then " if args.dry else "")
              + "experiments/relaxation_design/run_policies.sh prewarm (structure detection and "
              "the Gurobi reference of every planned instance); otherwise the worker does it "
              "before each instance's first run.")
    if args.dry:
        return 0

    for job in jobs:
        if job["budget"] is not None:
            write_run_config(job, job["budget"])
    meta = {"created_at": now(), "server": me, "exps": exps, "reps": args.reps,
            "manifest": str(args.manifest)}
    atomic_json(plan_dir / "plan.json", meta)
    with flock(plan_dir / "jobs.lock"):
        write_jobs(plan_dir, jobs)
    print(f"[plan] wrote {(plan_dir / 'jobs.json').relative_to(REPO)} ({len(jobs)} jobs)")
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    job = json.loads(args.job)
    inst = resolve_key(job["key"])
    plan_dir = Path(args.plan_dir)
    print(f"=== [{now()}] {job['run_id']} on {default_server()} (policy {job['exp']}, key {job['key']}, "
          f"init={job['label']}, attempt {args.attempt})", flush=True)
    try:
        with flock(plan_dir / "locks" / f"{inst.key}.lock"):
            budget = job.get("budget")
            need_seed = job["init"] == "random"
            cfg = base_cfg()
            if budget is None and prep_path(plan_dir, inst.key).is_file():
                budget = json.loads(prep_path(plan_dir, inst.key).read_text())["budget"]
            if budget is None or (need_seed and not pool_frozen(cfg, inst, job["label"])):
                rec = prep_instance(inst, max(job["rep"], 1), seed=need_seed, bootstrap=True,
                                    plan_dir=plan_dir, cfg=cfg, log=lambda s: print(s, flush=True))
                budget = rec["budget"]
            config = write_run_config(job, int(budget))
    except PrepError as exc:
        print(f"!! prep failed: {exc}", flush=True)
        return 3
    print(f"    budget={budget} config={config.relative_to(REPO)}", flush=True)
    proc = subprocess.run(
        [str(PY), "-m", "autolr.run", "--config", str(config),
         "--instances", inst.paper_id],
        cwd=FRAMEWORK, env=child_env(),
    )
    return proc.returncode


class Scheduler:
    def __init__(self, jobs: list[dict[str, Any]], *, server: str, n_jobs: int, plan_dir: Path,
                 max_per_instance: int, tail_per_instance: int, retries: int,
                 no_plot: bool = False):
        self.server, self.n_jobs, self.plan_dir = server, n_jobs, plan_dir
        self.max_per, self.tail_per, self.retries = max_per_instance, tail_per_instance, retries
        self.no_plot = no_plot
        self.queue: dict[str, list[dict[str, Any]]] = {}
        for job in jobs:
            self.queue.setdefault(job["key"], []).append(job)
        self.total = len(jobs)
        self.expert_queue: list[str] = []
        self.expert_seen: set[str] = set()
        self.running: dict[str, dict[str, Any]] = {}
        self.attempts: dict[str, int] = {}
        self.done: list[dict[str, Any]] = []
        self.failed: list[dict[str, Any]] = []
        self.warm: set[str] = set()
        self.started_at = now()
        self.state = "running"
        self.hb_path = results_dir() / f"_worker_{server}.json"
        self.env = {**child_env(), "PHASE1_SERVER": server, "PHASE1_JOBS": str(n_jobs)}
        self.last_hb = 0.0

    def _key_running(self, key: str) -> list[dict[str, Any]]:
        return [r["job"] for r in self.running.values() if r["job"]["key"] == key]

    def _pick(self) -> dict[str, Any] | None:
        for cap in (self.max_per, self.tail_per):
            best = None
            for key, pending in self.queue.items():
                if not pending:
                    continue
                active = self._key_running(key)
                if len(active) >= cap or (active and key not in self.warm):
                    continue
                busy = {a["label"] for a in active}
                job = next((j for j in pending if j["label"] not in busy), None)
                if job is not None and (best is None or len(active) < best[0]):
                    best = (len(active), key, job)
                    if not active:
                        break
            if best is not None:
                self.queue[best[1]].remove(best[2])
                return best[2]
        return None

    def heartbeat(self, force: bool = False) -> None:
        if not force and time.time() - self.last_hb < 15:
            return
        self.last_hb = time.time()
        pending = sum(len(v) for v in self.queue.values())
        atomic_json(self.hb_path, {
            "server": self.server, "host": socket.gethostname(), "pid": os.getpid(),
            "state": self.state, "jobs_parallel": self.n_jobs,
            "started_at": self.started_at, "updated_at": now(),
            "counts": {"total": self.total, "done": len(self.done), "running": len(self.running),
                       "failed": len(self.failed), "pending": pending},
            "running": [{"run_id": rid, "started_at": r["started_at"], "attempt": r["attempt"]}
                        for rid, r in self.running.items()],
            "done": [{"run_id": d["run_id"], "how": d["how"]} for d in self.done],
            "failed": [{"run_id": f["run_id"], "attempts": f["attempts"]} for f in self.failed],
        })

    def _launch(self, job: dict[str, Any]) -> None:
        attempt = self.attempts.get(job["run_id"], 0) + 1
        self.attempts[job["run_id"]] = attempt
        log = open(results_dir() / f"{job['run_id']}.log", "a", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "exec", "--job", json.dumps(job),
             "--plan-dir", str(self.plan_dir), "--attempt", str(attempt)],
            cwd=REPO, env=self.env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        self.running[job["run_id"]] = {"job": job, "proc": proc, "log": log, "attempt": attempt,
                                       "started_at": now(), "t0": time.time()}
        print(f"[{datetime.now():%H:%M:%S}] start {job['run_id']} (attempt {attempt}, "
              f"{len(self.running)}/{self.n_jobs} slots)", flush=True)

    def _instance_finished(self, key: str) -> None:
        if no_extras() or key in self.expert_seen:
            return
        if not get_benchmark(key.split("__", 1)[0]).relaxation("expert"):
            return
        self.expert_seen.add(key)
        self.expert_queue.append(key)

    def _launch_expert(self, key: str) -> None:
        rid = f"expert_{key}"
        log = open(results_dir() / "_expert_measure.log", "a", encoding="utf-8")
        log.write(f"=== [{now()}] {key}\n")
        log.flush()
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parent / "measure_expert.py"),
             "--only", key, "--jobs", "1"],
            cwd=REPO, env=self.env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        self.running[rid] = {"job": {"key": key, "run_id": rid, "label": "expert", "expert": True},
                             "proc": proc, "log": log, "attempt": 1,
                             "started_at": now(), "t0": time.time()}
        print(f"[{datetime.now():%H:%M:%S}] start {rid} ({len(self.running)}/{self.n_jobs} slots)", flush=True)

    def _reap(self) -> None:
        for rid, r in list(self.running.items()):
            rc = r["proc"].poll()
            if rc is None:
                continue
            r["log"].close()
            del self.running[rid]
            job = r["job"]
            if job.get("expert"):
                mins = (time.time() - r["t0"]) / 60
                print(f"[{datetime.now():%H:%M:%S}] done  {rid} (exit {rc}, {mins:.1f} min; "
                      f"see _expert_measure.log)", flush=True)
                self._plot(job["key"])
                self.heartbeat(force=True)
                continue
            self.warm.add(job["key"])
            mins = (time.time() - r["t0"]) / 60
            if run_status(rid) == "completed":
                self.done.append({"run_id": rid, "how": "ran"})
                print(f"[{datetime.now():%H:%M:%S}] done  {rid} ({mins:.1f} min)", flush=True)
                if self._instance_complete(job["key"]):
                    self._instance_finished(job["key"])
            elif rc == 3:
                self.failed.append({"run_id": rid, "attempts": r["attempt"]})
                print(f"[{datetime.now():%H:%M:%S}] FAIL  {rid}: prep failed (see {rid}.log)", flush=True)
            elif r["attempt"] <= self.retries:
                self.queue[job["key"]].insert(0, job)
                print(f"[{datetime.now():%H:%M:%S}] retry {rid} (exit {rc}, {mins:.1f} min)", flush=True)
            else:
                self.failed.append({"run_id": rid, "attempts": r["attempt"]})
                print(f"[{datetime.now():%H:%M:%S}] FAIL  {rid} (exit {rc}, log {rid}.log)", flush=True)
            self.heartbeat(force=True)

    def _instance_complete(self, key: str) -> bool:
        reps = {j["rep"] for jobs in self.queue.values() for j in jobs} | {
            r["job"]["rep"] for r in self.running.values()}
        reps = sorted(reps) or [1, 2, 3]
        return all(
            run_status(f"{arm_tag(exp)}_{key}_r{rep}") == "completed"
            for exp in ARMS
            for rep in reps
        )

    def _plot(self, key: str) -> None:
        if self.no_plot or no_extras():
            return
        script = Path(__file__).resolve().parent / "plot_all.py"
        if not script.is_file():
            return
        try:
            log = open(results_dir() / "_plots.log", "a", encoding="utf-8")
        except OSError:
            return
        try:
            log.write(f"=== [{now()}] {key}\n")
            log.flush()
            subprocess.Popen(
                [sys.executable, str(script), "--only", key, "--no-overview"],
                cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            print(f"[{datetime.now():%H:%M:%S}] plot  {key} (12/12 complete)", flush=True)
        except OSError as error:
            print(f"[{datetime.now():%H:%M:%S}] plot  {key} not started: {error}", flush=True)
        finally:
            log.close()

    def stop(self, signum: int, _frame: Any) -> None:
        self.state = "stopped"
        for r in self.running.values():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(r["proc"].pid, signal.SIGTERM)
        self.heartbeat(force=True)
        print(f"[worker] signal {signum}: killed {len(self.running)} running jobs (restart resumes)", flush=True)
        sys.exit(130)

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.heartbeat(force=True)
        while True:
            self._reap()
            while len(self.running) < self.n_jobs:
                if self.expert_queue:
                    self._launch_expert(self.expert_queue.pop(0))
                    continue
                job = self._pick()
                if job is None:
                    break
                if run_status(job["run_id"]) == "completed":
                    self.done.append({"run_id": job["run_id"], "how": "skipped"})
                    self.warm.add(job["key"])
                    if self._instance_complete(job["key"]):
                        self._instance_finished(job["key"])
                    print(f"[skip] {job['run_id']} (completed)", flush=True)
                    continue
                self._launch(job)
                self.heartbeat(force=True)
            if not self.running and not any(self.queue.values()) and not self.expert_queue:
                break
            self.heartbeat()
            time.sleep(2)
        self.state = "finished"
        self.heartbeat(force=True)
        print(f"[done] {datetime.now()}: {len(self.done)} done "
              f"({sum(d['how'] == 'skipped' for d in self.done)} skipped), {len(self.failed)} failed"
              + (": " + ", ".join(f["run_id"] for f in self.failed) if self.failed else ""), flush=True)
        return 1 if self.failed else 0


def default_jobs() -> int:
    return max(1, (os.cpu_count() or 1) // RUN_THREADS)


def run_jobs(jobs: list[dict[str, Any]], args: argparse.Namespace, server: str) -> int:
    missing = llm_key_missing() if any(j["init"] == "llm" for j in jobs) else None
    if missing:
        print(f"!! policies 3/4 (--llm {llm_name()}) need {missing} "
              f"(.env or ~/.config/autolr/{missing.lower()})", file=sys.stderr)
        return 1
    plan_dir = Path(args.plan_dir)
    try:
        with flock(plan_dir / f"worker_{server}.lock", blocking=False):
            sched = Scheduler(jobs, server=server, n_jobs=args.jobs, plan_dir=plan_dir,
                              max_per_instance=args.max_per_instance,
                              tail_per_instance=args.tail_per_instance, retries=args.retries,
                              no_plot=getattr(args, "no_plot", False))
            print(f"[worker] {len(jobs)} jobs, {args.jobs} parallel, "
                  f"heartbeat {sched.hb_path.relative_to(REPO)}", flush=True)
            return sched.run()
    except BlockingIOError:
        print(f"!! another worker for {server} holds {plan_dir}/worker_{server}.lock", file=sys.stderr)
        return 1


def cmd_worker(args: argparse.Namespace) -> int:
    me = args.me or default_server()
    jobs_file = Path(args.plan_dir) / "jobs.json"
    if not jobs_file.is_file():
        print(f"!! {jobs_file} missing -- run `./run_policies.sh plan` first", file=sys.stderr)
        return 2
    jobs = json.loads(jobs_file.read_text())
    exps, keys, papers = csv_set(args.exps), set(instance_keys(args.instances)), set(benchmark_ids(args.papers))
    jobs = [j for j in jobs if (not exps or str(j["exp"]) in exps) and (not keys or j["key"] in keys)
            and (not papers or j["paper_id"] in papers)]
    if not jobs:
        print(f"!! no jobs in {jobs_file} match --exps/--instances/--papers", file=sys.stderr)
        return 2
    if args.dry:
        for j in jobs:
            print(f"[dry] {j['run_id']} budget={j['budget']} label={j['label']} status={run_status(j['run_id'])}")
        return 0
    return run_jobs(jobs, args, me)


def cmd_prewarm(args: argparse.Namespace) -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from autolr.config import instance_entry
    from autolr.core.direct_solve import DEFAULT_THREADS, DEFAULT_TIME_LIMIT_SEC, cached_at_budget, ensure_direct_solve
    from autolr.core.structure import ensure_labels_bootstrapped

    me = args.me or default_server()
    plan_dir = Path(args.plan_dir)
    jobs_file = plan_dir / "jobs.json"
    if not jobs_file.is_file():
        print(f"!! {jobs_file} missing -- run `./run_policies.sh plan` first", file=sys.stderr)
        return 2
    all_jobs = json.loads(jobs_file.read_text())
    keys = list(dict.fromkeys(j["key"] for j in all_jobs))
    wanted, papers = set(instance_keys(args.instances)), set(benchmark_ids(args.papers))
    if wanted:
        keys = [k for k in keys if k in wanted]
    if papers:
        keys = [k for k in keys if k.split("__", 1)[0] in papers]
    cfg = base_cfg()
    cfg["structure_detection"] = {**cfg.get("structure_detection", {}),
                                  "bootstrap_timeout_sec": float(args.sd_timeout)}
    ds_cfg = cfg.get("direct_solve") or {}
    ds_limit = float(ds_cfg.get("time_limit_sec", DEFAULT_TIME_LIMIT_SEC))
    ds_version = ds_cfg.get("expect_solver_version")
    ds_threads = int(ds_cfg.get("threads", DEFAULT_THREADS))
    todo = []
    for key in keys:
        inst = resolve_key(key)
        abs_inst = instance_entry(cfg, instance_json(inst))
        sd_dir = Path(abs_inst["structure_detection_dir"])
        need_sd = not (sd_dir / "labels_expert.json").is_file() or not (sd_dir / "graphs.json").is_file()
        need_ds = not args.no_direct_solve and not cached_at_budget(
            sd_dir / "direct_solve.json", ds_limit, ds_version, ds_threads)
        if need_sd or need_ds:
            todo.append((inst, abs_inst, need_sd, need_ds))
    print(f"[prewarm] {len(keys)} instances planned, {len(todo)} need work "
          f"(sd={sum(t[2] for t in todo)}, direct_solve={sum(t[3] for t in todo)}), {args.jobs} parallel",
          flush=True)

    def one(item):
        inst, abs_inst, need_sd, need_ds = item
        out = {"key": inst.key}
        if need_sd:
            t0 = time.time()
            res = ensure_labels_bootstrapped(abs_inst, cfg)
            out["sd"] = res.get("status")
            out["sd_sec"] = round(time.time() - t0, 1)
        if need_ds:
            t0 = time.time()
            out["ds"] = ensure_direct_solve(abs_inst, cfg).get("status")
            out["ds_sec"] = round(time.time() - t0, 1)
        return out

    rows = []
    if todo:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for fut in as_completed([pool.submit(one, t) for t in todo]):
                row = fut.result()
                rows.append(row)
                print(f"[prewarm] {row['key']}: sd={row.get('sd', '-')} ({row.get('sd_sec', 0)} s) "
                      f"direct_solve={row.get('ds', '-')} ({row.get('ds_sec', 0)} s)", flush=True)
        with open(plan_dir / "prewarm.tsv", "a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(f"{now()}\t{me}\t{row['key']}\t{row.get('sd', '')}\t{row.get('sd_sec', '')}"
                             f"\t{row.get('ds', '')}\t{row.get('ds_sec', '')}\n")

    reps = max((j["rep"] for j in all_jobs), default=3)
    seed = any(j["init"] == "random" for j in all_jobs)
    budgets: dict[str, int] = {}
    for key in keys:
        inst = resolve_key(key)
        try:
            with flock(plan_dir / "locks" / f"{key}.lock"):
                budgets[key] = prep_instance(inst, reps, seed=seed, bootstrap=False, plan_dir=plan_dir,
                                             cfg=cfg, log=lambda s: print(s, file=sys.stderr))["budget"]
        except PrepError as exc:
            print(f"[prewarm] !! {exc}", flush=True)
    with flock(plan_dir / "jobs.lock"):
        all_jobs = json.loads(jobs_file.read_text())
        for job in all_jobs:
            if job["key"] in budgets:
                job["budget"] = budgets[job["key"]]
                write_run_config(job, job["budget"])
        write_jobs(plan_dir, all_jobs)
    missing = [k for k in keys if k not in budgets]
    print(f"[prewarm] budgets known for {len(budgets)}/{len(keys)} instances"
          + (f"; still missing: {', '.join(missing)}" if missing else ""), flush=True)
    return 1 if missing else 0


def cmd_arm(args: argparse.Namespace) -> int:
    exp = int(args.exp)
    me = default_server()
    keys = instance_keys(args.instances)
    if not keys:
        raise UsageError("name the instance(s) to run: ./run_policies.sh <policy> <key>[,<key>...], "
                         "e.g. ./run_policies.sh 4 P01__medium__P01_75_90_0.90_1")
    try:
        instances = [resolve_key(k) for k in keys]
    except ValueError as error:
        raise UsageError(str(error)) from None
    init = ARMS[exp][1]
    missing = llm_key_missing() if init == "llm" and not args.dry else None
    if missing:
        print(f"!! policy {exp} (--llm {llm_name()}) needs {missing} (policy 4 also calls the LLM in every Stage 2 round)")
        return 1
    plan_dir = Path(args.plan_dir)
    cfg = base_cfg()
    budgets: dict[str, int | None] = {}
    for inst in instances:
        try:
            budgets[inst.key] = prep_instance(inst, args.reps, seed=init == "random", bootstrap=False,
                                              plan_dir=plan_dir, cfg=cfg,
                                              log=lambda s: print(s, file=sys.stderr))["budget"]
        except PrepError as exc:
            budgets[inst.key] = None
            print(f"[plan] search budget not known yet (worked out before the run): {exc}",
                  file=sys.stderr)
    jobs = make_jobs(instances, [exp], args.reps, {i.key: me for i in instances}, budgets)
    if args.dry:
        for j in jobs:
            if run_status(j["run_id"]) == "completed":
                print(f"[skip] {j['run_id']} (completed)")
            else:
                if j["budget"] is not None:
                    write_run_config(j, j["budget"])
                print(f"[dry] {j['run_id']} budget={j['budget']} label={j['label']}")
        return 0
    return run_jobs(jobs, args, me)


def cmd_status(args: argparse.Namespace) -> int:
    jobs_file = Path(args.plan_dir) / "jobs.json"
    if not jobs_file.is_file():
        print(f"!! {jobs_file} missing", file=sys.stderr)
        return 2
    jobs = json.loads(jobs_file.read_text())
    me = args.me
    if me:
        jobs = [j for j in jobs if j["server"] == me]
    table: dict[tuple[int, str], int] = {}
    for j in jobs:
        st = run_status(j["run_id"]) or "pending"
        table[(j["exp"], st)] = table.get((j["exp"], st), 0) + 1
    for exp in sorted({j["exp"] for j in jobs}):
        parts = " ".join(f"{st}={table.get((exp, st), 0)}" for st in ("completed", "started", "pending"))
        print(f"policy {exp}: {parts}")
    for hb in sorted(results_dir().glob("_worker_*.json")):
        d = json.loads(hb.read_text())
        print(f"{hb.name}: state={d['state']} updated={d['updated_at']} {d['counts']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_policies", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True,
                                metavar="{manifest,plan,prewarm,worker,status,arm}")

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--plan-dir", default=str(default_plan_dir()))

    def run_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS") or default_jobs()),
                       help="parallel runs (env JOBS; default 1: each run uses every core)")
        p.add_argument("--max-per-instance", type=int, default=1,
                       help="concurrent runs of one instance while other instances wait (default 1)")
        p.add_argument("--tail-per-instance", type=int, default=3,
                       help="cap when slots would otherwise idle; never two runs sharing an init pool")
        p.add_argument("--retries", type=int, default=1)
        p.add_argument("--no-plot", action="store_true",
                       help="do not draw an instance's plot as it completes")

    p = sub.add_parser("manifest", help="(re)write the instance manifest")
    p.add_argument("--papers", help="comma list of benchmark ids, e.g. P01,P02 "
                                    "(default: the paper's 20 benchmarks, P01-P10 and T01-T10)")
    p.add_argument("--glob", help="filename glob, e.g. 'P01_75_*.npz'")
    p.add_argument("-o", "--output", default=str(MANIFEST))
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("plan", help="write job specs + seed random pools; runs no LR")
    common(p)
    p.add_argument("--manifest", default=str(MANIFEST))
    p.add_argument("--me", help="label for this machine in the plan, its run logs and its "
                               "heartbeat (default: $PHASE1_SERVER or hostname)")
    p.add_argument("--exps", default="1,2,3,4",
                   help="policies to plan: 1 Random–Random, 2 Random–BO, 3 LLM–BO, 4 LLM–LLM (default 1,2,3,4)")
    p.add_argument("--reps", type=int, default=int(os.environ.get("REPS", "3")))
    p.add_argument("--instances", help="comma list of instance keys")
    p.add_argument("--papers", help="comma list of benchmark ids, e.g. P01,P02")
    p.add_argument("--dry", action="store_true", help="print counts only; write and seed nothing")
    p.add_argument("--no-seed", action="store_true", help="do not freeze random pools")
    p.add_argument("--show-errors", type=int, default=5,
                   help="instances without a known search budget to list (default 5)")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("worker", help="run the plan on this machine")
    common(p)
    run_opts(p)
    p.add_argument("--me", help="label for this machine in its heartbeat (default: $PHASE1_SERVER or hostname)")
    p.add_argument("--exps", help="only these policies, e.g. 1,2")
    p.add_argument("--instances", help="only these instance keys")
    p.add_argument("--papers", help="only these benchmarks (ids, e.g. P01,P02)")
    p.add_argument("--dry", action="store_true", help="list the jobs, run nothing")
    p.set_defaults(func=cmd_worker)

    p = sub.add_parser("prewarm", help="structure detection + Gurobi reference solve of every planned "
                                       "instance, before the worker")
    common(p)
    p.add_argument("--me")
    p.add_argument("--jobs", type=int, default=1,
                   help="parallel instances (default 1: each Gurobi reference solve uses every core)")
    p.add_argument("--instances", help="only these instance keys")
    p.add_argument("--papers", help="only these benchmarks (ids, e.g. P01,P02)")
    p.add_argument("--sd-timeout", type=float, default=3600.0,
                   help="seconds for one structure detection (the in-run bootstrap allows only 300)")
    p.add_argument("--no-direct-solve", action="store_true")
    p.set_defaults(func=cmd_prewarm)

    p = sub.add_parser("arm", help="single-policy mode (./run_policies.sh <policy> [keys])")
    common(p)
    run_opts(p)
    p.set_defaults(jobs=int(os.environ.get("JOBS") or 1))
    p.add_argument("exp", choices=["1", "2", "3", "4"])
    p.add_argument("instances", nargs="?", default="")
    p.add_argument("--reps", type=int, default=int(os.environ.get("REPS", "3")))
    p.add_argument("--dry", action="store_true", default=os.environ.get("DRY") == "1")
    p.set_defaults(func=cmd_arm)

    p = sub.add_parser("exec")
    common(p)
    p.add_argument("--job", required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.set_defaults(func=cmd_exec)

    p = sub.add_parser("status", help="local completion per policy + heartbeats")
    common(p)
    p.add_argument("--me")
    p.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    if args.cmd != "manifest":
        sys.path.insert(0, str(FRAMEWORK))
    try:
        return args.func(args)
    except UsageError as error:
        print(f"!! {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
