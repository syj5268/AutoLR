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
_MOD_PATH   = _HERE / "p02.py"

sys.path.insert(0, str(_SHARED_DIR))
from instance_io import save_npz, print_instance_row  # noqa: E402

OUT_DIR = _BENCH_DIR / "generated"

_mod = None


def _load_module():
    global _mod, generate_instance, to_arrays, build_and_solve, TIGHTNESS_LEVELS
    spec = importlib.util.spec_from_file_location("p02", _MOD_PATH)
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
    build_and_solve   = mod.build_and_solve
    TIGHTNESS_LEVELS  = mod.TIGHTNESS_LEVELS

N_CLUSTERS      = 4

LEVELS = {
    "hard":   [(2, 5, 10, 8, 2, "high")],
    "medium": [(2, 5, 9, 8, 2, "high")],
}

CHECK_TIME = 60.0
TIME_LIMIT = 120.0


def npz_path(nx, ny, nz, T, D, tightness, level, seed):
    name = f"P02_{nx}_{ny}_{nz}_T{T}_D{D}_{tightness}"
    return OUT_DIR / level / f"{name}_s{seed}.npz"


def _generate(nx, ny, nz, T, D, tightness, seed):
    return generate_instance(
        seed=seed,
        nx=nx, ny=ny, nz=nz, T=T, D=D,
        n_clusters=N_CLUSTERS,
        grade_tightness=TIGHTNESS_LEVELS[tightness],
    )


def generate_one(nx, ny, nz, T, D, tightness, seed, level, dry_run=False):
    path = npz_path(nx, ny, nz, T, D, tightness, level, seed)

    if dry_run:
        print(f"  [dry-run] {path.relative_to(OUT_DIR)}")
        return True

    t0   = time.time()
    data = _generate(nx, ny, nz, T, D, tightness, seed)
    arrs = to_arrays(data)
    save_npz(arrs, path)
    elapsed = time.time() - t0
    size_kb = path.stat().st_size / 1024

    print_instance_row(path, elapsed=elapsed, size_kb=size_kb)
    return True


def verify_one(nx, ny, nz, T, D, tightness, seed, level):
    from gurobipy import GRB

    with contextlib.redirect_stdout(io.StringIO()):
        data = _generate(nx, ny, nz, T, D, tightness, seed)
    rec = {}

    def cb(model, where):
        if where == GRB.Callback.MIP and "gap_check" not in rec:
            if model.cbGet(GRB.Callback.RUNTIME) >= CHECK_TIME:
                inc = model.cbGet(GRB.Callback.MIP_OBJBST)
                bnd = model.cbGet(GRB.Callback.MIP_OBJBND)
                rec["gap_check"] = abs(inc - bnd) / abs(inc) if abs(inc) < GRB.INFINITY else math.inf

    with contextlib.redirect_stdout(io.StringIO()):
        model, _, _ = build_and_solve(data, time_limit=TIME_LIMIT, output_flag=0, callback=cb)

    gap_end   = model.MIPGap if model.SolCount > 0 else math.inf
    gap_check = rec.get("gap_check", gap_end)

    if level == "hard":
        ok = gap_end >= 0.03
    else:
        ok = gap_check >= 0.01 and gap_end < 0.03

    print(f"    verify  vars={model.NumVars}  gap@{CHECK_TIME:.0f}s={gap_check*100:.3f}%  "
          f"gap@{TIME_LIMIT:.0f}s={gap_end*100:.3f}%  -> {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Generate P02 instances.")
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
    for (level, nx, ny, nz, T, D, tightness, seed) in jobs:
        path = npz_path(nx, ny, nz, T, D, tightness, level, seed)
        if path.exists() and not args.force:
            print(f"  exists  {path.relative_to(OUT_DIR)} (not regenerated)")
            skipped += 1
        else:
            try:
                generate_one(nx, ny, nz, T, D, tightness, seed=seed, level=level,
                             dry_run=args.dry_run)
                done += 1
            except Exception as e:
                print(f"  ERROR  {path.name}  {e}", file=sys.stderr)
                errors += 1
                continue
        if args.verify and not args.dry_run:
            if not verify_one(nx, ny, nz, T, D, tightness, seed, level):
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
