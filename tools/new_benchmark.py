#!/usr/bin/env python3
"""Create a new benchmark folder from templates/benchmark.

    python tools/new_benchmark.py my_cfl                      # benchmarks/custom/my_cfl/ (git-ignored)
    python tools/new_benchmark.py my_cfl --dir ~/autolr_benchmarks   # ~/autolr_benchmarks/my_cfl/, outside the repository
    python tools/new_benchmark.py my_cfl --name "My facility location" --generate   # also write the example instances

The new folder holds a working example (capacitated facility location) that
follows every convention AutoLR relies on.  Replace model.jl and
generator/generate.py with your own formulation, then run
``python tools/check_benchmark.py <id>``.  See docs/new_formulation.md.

With ``--dir DIR`` the benchmark lives outside the repository (for example in
a repository of your own), and AutoLR finds it once DIR is listed in the
environment variable AUTOLR_BENCHMARK_PATH (``export AUTOLR_BENCHMARK_PATH=DIR``;
several folders are separated by ":").  Results still go to results/ of this
repository.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "templates" / "benchmark"
sys.path.insert(0, str(REPO))
from benchmarks.registry import (BENCHMARK_PATH_ENV, all_benchmarks, clear_cache,  # noqa: E402
                                 extra_benchmark_dirs, repo_relative)

_ID = re.compile(r"^[a-z][a-z0-9_]*$")


def _listed(folder: Path) -> bool:
    try:
        return folder.resolve() in extra_benchmark_dirs()
    except RuntimeError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("id", help="benchmark id: lower-case letters, digits, _ (used in Julia function names)")
    parser.add_argument("--name", default=None, help="human-readable problem name")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--split", default="custom",
                       help="folder under benchmarks/ (default: custom, which git ignores)")
    where.add_argument("--dir", type=Path, default=None, metavar="DIR",
                       help=f"create DIR/<id>/ outside the repository; list DIR in {BENCHMARK_PATH_ENV} "
                            "so that AutoLR finds it")
    parser.add_argument("--generate", action="store_true", help="run the example generator afterwards")
    args = parser.parse_args()

    if not _ID.fullmatch(args.id) or "__" in args.id:
        parser.error("id must match [a-z][a-z0-9_]* without '__' (it becomes part of Julia function names)")
    try:
        existing = all_benchmarks()
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if any(b.id == args.id for b in existing):
        parser.error(f"benchmark id {args.id!r} already exists")
    same = next((b for b in existing if args.id.lower() in {b.id.lower(), b.label.lower(), b.dir.name.lower()}), None)
    if same is not None:
        parser.error(f"benchmark id {args.id!r} already exists as {same.id!r} ({repo_relative(same.dir)}): "
                     "ids must differ in more than letter case, or their result folders collide on "
                     "case-insensitive file systems (macOS, Windows)")
    if args.dir is not None:
        parent = args.dir.expanduser().resolve()
        if parent.is_relative_to(REPO):
            parser.error(f"--dir {args.dir} is inside the repository; use --split to create "
                         "benchmarks/<split>/<id>/ instead")
        target = parent / args.id
        split = "external"
    else:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", args.split):
            parser.error("split must be a simple folder name, e.g. custom")
        target = REPO / "benchmarks" / args.split / args.id
        split = args.split
    if target.exists():
        parser.error(f"{repo_relative(target)} already exists")

    shutil.copytree(TEMPLATE, target, ignore=shutil.ignore_patterns("__pycache__"))
    name = args.name or args.id.replace("_", " ").capitalize()
    first_medium = f"instances/medium/{args.id}_30_120_s0.npz"
    for path in target.rglob("*"):
        if path.is_file() and path.suffix in {".jl", ".py", ".json", ".md"}:
            text = path.read_text(encoding="utf-8")
            text = (text.replace("__ID__", args.id).replace("__NAME__", name)
                        .replace("__SPLIT__", split).replace("__FIRST_MEDIUM__", first_medium)
                        .replace("__REPO__", str(REPO)))
            path.write_text(text, encoding="utf-8")
    meta = json.loads((target / "benchmark.json").read_text(encoding="utf-8"))
    assert meta["id"] == args.id
    (target / "instances" / "medium").mkdir(parents=True, exist_ok=True)
    (target / "instances" / "hard").mkdir(parents=True, exist_ok=True)
    clear_cache()
    print(f"created {repo_relative(target)}/")
    for path in sorted(target.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(target)}")
    if args.generate:
        subprocess.run([sys.executable, str(target / "generator" / "generate.py")], check=True)
    print(f"\nnext: edit {repo_relative(target)}/model.jl and generator/generate.py, then\n"
          f"      python tools/check_benchmark.py {args.id}")
    if args.dir is not None and not _listed(target.parent):
        current = os.environ.get(BENCHMARK_PATH_ENV)
        value = f"{target.parent}{os.pathsep}${BENCHMARK_PATH_ENV}" if current else str(target.parent)
        print(f"\nAutoLR finds {args.id} only when {target.parent} is listed in {BENCHMARK_PATH_ENV}:\n"
              f"      export {BENCHMARK_PATH_ENV}={value}\n"
              f"      (add the line to your shell profile to keep it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
