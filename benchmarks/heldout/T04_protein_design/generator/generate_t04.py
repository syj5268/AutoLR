#!/usr/bin/env python3
import argparse
import importlib.util
import sys
import time
from pathlib import Path

_HERE       = Path(__file__).resolve().parent
_BENCH_DIR  = _HERE.parent
_SHARED_DIR = _BENCH_DIR.parents[1] / "common"
_MOD_PATH   = _HERE / "t04.py"

sys.path.insert(0, str(_SHARED_DIR))
from instance_io import save_npz, print_instance_row  # noqa: E402

OUT_DIR = _BENCH_DIR / "generated"

_mod = None


def _load_module():
    global _mod, generate_instance, to_arrays, DEFAULT_DATA_DIR
    spec = importlib.util.spec_from_file_location("t04", _MOD_PATH)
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
    DEFAULT_DATA_DIR  = mod.DEFAULT_DATA_DIR

_KNOBS = dict(n_sites=11, energy_noise=60, penalty=60)
LEVELS = {
    "hard": [
        dict(n_states=13, **_KNOBS),
    ],
    "medium": [
        dict(n_states=11, record_frac=0.7, **_KNOBS),
    ],
}

CHECK_TIME = 60.0
TIME_LIMIT = 120.0


def _tok(x):
    return f"{x:g}".replace(".", "p").replace("-", "m")

def level_name(kwargs):
    k = kwargs
    rf = f"_rf{_tok(k['record_frac'])}" if k.get("record_frac", 1.0) < 1.0 else ""
    return (f"T04_si{k['n_sites']}_st{k['n_states']}_n{_tok(k['energy_noise'])}"
            f"_p{_tok(k['penalty'])}{rf}_s{k['seed']}")


def make_level(kwargs, data_dir=None):
    return generate_instance(data_dir=data_dir or DEFAULT_DATA_DIR, **kwargs)

def level_path(level, kwargs):
    return OUT_DIR / level / f"{level_name(kwargs)}.npz"


def write_level(level, kwargs, data_dir=None, dry_run=False):
    path = level_path(level, kwargs)
    if dry_run:
        print(f"  [dry-run] {level}/{path.name}  {kwargs}")
        return True
    t0   = time.time()
    data = make_level(kwargs, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(to_arrays(data), path)
    print_instance_row(path, elapsed=time.time() - t0, size_kb=path.stat().st_size / 1024)
    return True


def verify_one(level, kwargs, data_dir=None):
    import contextlib
    import io
    import math

    import gurobipy as gp
    from gurobipy import GRB

    data = make_level(kwargs, data_dir)
    rec = {}

    def cb(m, where):
        if where == GRB.Callback.MIP and "gap_check" not in rec:
            if m.cbGet(GRB.Callback.RUNTIME) >= CHECK_TIME:
                inc = m.cbGet(GRB.Callback.MIP_OBJBST)
                bnd = m.cbGet(GRB.Callback.MIP_OBJBND)
                rec["gap_check"] = abs(inc - bnd) / abs(inc) if 0 < abs(inc) < GRB.INFINITY else math.inf

    orig_optimize = gp.Model.optimize

    def _optimize(self, callback=None):
        self.Params.OutputFlag = 0
        self.Params.TimeLimit  = TIME_LIMIT
        return orig_optimize(self, cb)

    gp.Model.optimize = _optimize
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = _mod.build_and_solve(data, time_limit=TIME_LIMIT)
    finally:
        gp.Model.optimize = orig_optimize

    if model.SolCount > 0:
        gap_end = abs(model.ObjVal - model.ObjBound) / max(abs(model.ObjVal), 1e-10)
    else:
        gap_end = math.inf
    gap_check = rec.get("gap_check", gap_end)

    if level == "hard":
        ok = model.SolCount > 0 and 0.03 <= gap_end <= 0.10
    else:
        ok = gap_check >= 0.01 and gap_end < 0.03

    print(f"    verify  gurobi {'.'.join(map(str, gp.gurobi.version()))}  vars={model.NumVars}  "
          f"solve={model.Runtime:.1f}s  gap@{CHECK_TIME:.0f}s={gap_check*100:.3f}%  "
          f"gap@{TIME_LIMIT:.0f}s={gap_end*100:.3f}%  -> {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Generate T04 instances.")
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="MIPLIB-NL proteindesign122trx11p8 directory (default: $MIPLIB_NL_DIR/dataset/proteindesign122trx11p8, "
             "else MIPLIB-NL/dataset/proteindesign122trx11p8 in the repository root)"
    )
    parser.add_argument("--level", nargs="+", choices=list(LEVELS), required=True,
                        help="Generate new hard / medium instances into <out-dir>/<level>/")
    parser.add_argument("--seeds", nargs="+", type=int, metavar="SEED", required=True,
                        help="Random seeds of the instances to generate, one file per level setting and seed")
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
    if args.data_dir is None:
        args.data_dir = DEFAULT_DATA_DIR

    if not args.dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = skipped = failed = 0
    for level in args.level:
        for kwargs in (dict(setting, seed=sd) for setting in LEVELS[level] for sd in args.seeds):
            path = level_path(level, kwargs)
            if path.exists() and not args.force:
                print(f"  exists  {level}/{path.name} (not regenerated)")
                skipped += 1
            else:
                write_level(level, kwargs, data_dir=args.data_dir, dry_run=args.dry_run)
                done += 1
            if args.verify and not args.dry_run and not verify_one(level, kwargs, data_dir=args.data_dir):
                failed += 1
    if args.dry_run:
        print(f"\nDry run: {done} file(s) would be written, {skipped} exist already; "
              "nothing was written.")
    else:
        print(f"\nDone: {done} written, {skipped} skipped"
              + (f", {failed} failed verification" if args.verify else "") + ".")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
