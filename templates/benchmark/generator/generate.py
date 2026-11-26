#!/usr/bin/env python3
"""Instance generator for __ID__ (template: capacitated facility location).

Writes ``instances/<level>/__ID___<n_facilities>_<n_customers>_s<seed>.npz``
(the folder Phases 1-3 read; ``--out-dir`` writes elsewhere).
The arrays must be exactly what ``load___ID___npz`` in ../model.jl reads.
Replace ``generate_instance`` and ``LEVELS`` with your own data rules.

    python <benchmark folder>/generator/generate.py               # every level
    python <benchmark folder>/generator/generate.py --level medium
    python <benchmark folder>/generator/generate.py --force        # overwrite

AutoLR's protocol uses two levels: ``medium`` instances to design on (Phase 1
search, Phase 2 selection, Phase 3 program generation) and larger ``hard``
instances to test the result on.  The paper defines them by the Gurobi gap
left after 120 s (medium: 1-3 %, hard: >= 3 %); check yours with
``python tools/check_benchmark.py __ID__ --gurobi``.

The example LEVELS below are smoke-test sizes: Gurobi solves both to
optimality in a few seconds (medium in under one), so they show that the
pipeline runs, not that LR pays off.  Run ``python tools/autolr.py phase1 __ID__ --quick``
and ``phase2 __ID__ --quick`` on them, then replace them with instances that
leave Gurobi a gap.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_BENCH_DIR = _HERE.parent
_COMMON = _BENCH_DIR.parent.parent / "common"       # benchmarks/common of the repository
if not (_COMMON / "instance_io.py").is_file():       # a benchmark outside the repository (new_benchmark.py --dir)
    _COMMON = Path("__REPO__") / "benchmarks" / "common"
sys.path.insert(0, str(_COMMON))
from instance_io import save_npz  # noqa: E402

# level -> (n_facilities, n_customers, seeds); smoke-test sizes, see above
LEVELS = {
    "medium": (30, 120, (0, 1, 2)),
    "hard": (50, 200, (0, 1, 2)),
}


def generate_instance(n_facilities: int, n_customers: int, seed: int) -> dict[str, np.ndarray]:
    """Cornuejols-style random CFL instance (points in the unit square)."""
    rng = np.random.default_rng(seed)
    fac = rng.random((n_facilities, 2))
    cus = rng.random((n_customers, 2))
    dist = np.linalg.norm(fac[:, None, :] - cus[None, :, :], axis=2)
    d = rng.integers(5, 36, size=n_customers).astype(float)
    s = rng.integers(10, 161, size=n_facilities).astype(float)
    s *= 3.0 * d.sum() / s.sum()                      # total capacity = 3 x demand
    f = rng.uniform(0, 90, size=n_facilities) + rng.uniform(100, 110, size=n_facilities) * np.sqrt(s)
    c = 10.0 * dist * d[None, :]
    return {
        "n_facilities": np.int64(n_facilities),
        "n_customers": np.int64(n_customers),
        "f": f, "c": c, "d": d, "s": s,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", nargs="+", choices=sorted(LEVELS), default=sorted(LEVELS),
                        help="levels to write (default: all; medium and hard are smoke-test sizes)")
    parser.add_argument("--out-dir", type=Path, default=_BENCH_DIR / "instances", metavar="DIR",
                        help="files go to DIR/<level>/ (default: this benchmark's instances/, "
                             "the folder Phases 1-3 read)")
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()
    for level in args.level:
        n_fac, n_cus, seeds = LEVELS[level]
        for seed in seeds:
            path = args.out_dir / level / f"__ID___{n_fac}_{n_cus}_s{seed}.npz"
            shown = path.relative_to(_BENCH_DIR) if path.is_relative_to(_BENCH_DIR) else path
            if path.exists() and not args.force:
                print(f"exists  {shown}")
                continue
            save_npz(generate_instance(n_fac, n_cus, seed), path)
            print(f"wrote   {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
