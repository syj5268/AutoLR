#!/usr/bin/env python3
import argparse
import contextlib
import importlib.util
import io
import math
import sys
import time
from pathlib import Path

_HERE       = Path(__file__).resolve().parent
_BENCH_DIR  = _HERE.parent
_SHARED_DIR = _BENCH_DIR.parents[1] / "common"
_MOD_PATH   = _HERE / "p08.py"

sys.path.insert(0, str(_SHARED_DIR))
from instance_io import save_npz, print_instance_row  # noqa: E402

OUT_DIR = _BENCH_DIR / "generated"

_mod = None


def _load_module():
    global _mod, generate_instance, to_arrays, build_model
    spec = importlib.util.spec_from_file_location("p08", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("gurobipy"):
            raise
        sys.exit(f"{Path(__file__).name} needs gurobipy: pip install gurobipy (or pip install -e \".[generators]\")")
    _mod = mod
    generate_instance = mod.generate_instance
    to_arrays         = mod.to_arrays
    build_model       = mod.build_model

LEVELS = {
    "hard":   [(45, 5, 5, 1)],
    "medium": [(40, 5, 5, 1)],
}

CHECK_TIME = 60.0
TIME_LIMIT = 120.0


def npz_path(n, n_b, M, buffer_type, seed, level):
    return OUT_DIR / level / f"P08_{n}_{n_b}_{M}_{buffer_type}_s{seed}.npz"


def generate_one(n, n_b, M, buffer_type, seed, level, dry_run=False):
    path = npz_path(n, n_b, M, buffer_type, seed, level)

    if dry_run:
        print(f"  [dry-run] {path.relative_to(OUT_DIR)}")
        return True

    t0   = time.time()
    data = generate_instance(
        seed=seed,
        n=n,
        n_b=n_b,
        M=M,
        buffer_type=buffer_type,
    )
    arrs = to_arrays(data)
    save_npz(arrs, path)
    elapsed = time.time() - t0
    size_kb = path.stat().st_size / 1024

    print_instance_row(path, elapsed=elapsed, size_kb=size_kb)
    return True


def verify_one(n, n_b, M, buffer_type, seed, level):
    from gurobipy import GRB

    data = generate_instance(seed=seed, n=n, n_b=n_b, M=M, buffer_type=buffer_type)
    with contextlib.redirect_stdout(io.StringIO()):
        model, _ = build_model(data)
    model.Params.OutputFlag = 0
    model.Params.TimeLimit  = TIME_LIMIT
    rec = {}

    def cb(m, where):
        if where == GRB.Callback.MIP and "gap_check" not in rec:
            if m.cbGet(GRB.Callback.RUNTIME) >= CHECK_TIME:
                inc = m.cbGet(GRB.Callback.MIP_OBJBST)
                bnd = m.cbGet(GRB.Callback.MIP_OBJBND)
                rec["gap_check"] = abs(inc - bnd) / abs(inc) if 0 < abs(inc) < GRB.INFINITY else math.inf

    model.optimize(cb)

    gap_end   = model.MIPGap if model.SolCount > 0 else math.inf
    gap_check = rec.get("gap_check", gap_end)

    if level == "hard":
        ok = model.SolCount > 0 and gap_end >= 0.03
    else:
        ok = gap_check >= 0.01 and gap_end < 0.03

    print(f"    verify  vars={model.NumVars}  solve={model.Runtime:.1f}s  "
          f"gap@{CHECK_TIME:.0f}s={gap_check*100:.3f}%  "
          f"gap@{TIME_LIMIT:.0f}s={gap_end*100:.3f}%  -> {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Generate P08 instances.")
    parser.add_argument(
        "--level", nargs="+", choices=list(LEVELS), required=True,
        help="Generate hard/medium instances into <out-dir>/<level>/"
    )
    parser.add_argument("--seeds", nargs="+", type=int, metavar="SEED", required=True,
                        help="Random seeds of the instances to generate, one file per level and seed")
    parser.add_argument("--verify",  action="store_true",
                        help="Re-check the gap criteria with Gurobi (2 min per instance)")
    parser.add_argument("--out-dir", type=Path, metavar="DIR",
                        help="Root folder of the written files (default: <benchmark>/generated/, "
                             "kept apart from the shipped instances/); an experiment uses a file only "
                             "once it is in instances/<level>/ and listed in benchmark.json")
    parser.add_argument("--dry-run", action="store_true", help="Print filenames without writing")
    parser.add_argument("--force",   action="store_true", help="Overwrite existing NPZ files")
    args = parser.parse_args()
    if args.out_dir is not None:
        OUT_DIR = args.out_dir.resolve()
    _load_module()

    if not args.dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = [(lv, *entry, sd) for lv in args.level for entry in LEVELS[lv] for sd in args.seeds]

    print(f"Generating {len(jobs)} NPZ files  ->  {OUT_DIR}\n")

    done = skipped = errors = failed = 0
    for (level, n, n_b, M, buffer_type, seed) in jobs:
        path = npz_path(n, n_b, M, buffer_type, seed, level)
        if path.exists() and not args.force:
            print(f"  exists  {path.relative_to(OUT_DIR)} (not regenerated)")
            skipped += 1
        else:
            try:
                generate_one(n, n_b, M, buffer_type, seed=seed, level=level, dry_run=args.dry_run)
                done += 1
            except Exception as e:
                print(f"  ERROR  {path.name}  {e}", file=sys.stderr)
                errors += 1
                continue
        if args.verify and not args.dry_run:
            if not verify_one(n, n_b, M, buffer_type, seed, level):
                failed += 1

    if args.dry_run:
        print(f"\nDry run: {done} file(s) would be written, {skipped} exist already; "
              "nothing was written.")
    else:
        print(f"\nDone: {done} written, {skipped} already existed, {errors} errors.")
    if args.verify:
        print(f"Verify: {len(jobs) - errors - failed}/{len(jobs) - errors} passed.")


if __name__ == "__main__":
    main()
