from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
RESULTS_DIR = REPO_ROOT / "results"
LEVELS = ("medium", "hard")
PAPER_SPLITS = ("validation", "heldout")
BENCHMARK_PATH_ENV = "AUTOLR_BENCHMARK_PATH"
EXTERNAL_SPLIT = "external"


class UnknownBenchmarkError(KeyError):
    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "unknown benchmark"


@dataclass(frozen=True)
class Benchmark:
    id: str
    label: str
    dir: Path
    meta: dict[str, Any]
    external: bool = False

    @property
    def split(self) -> str:
        return EXTERNAL_SPLIT if self.external else self.dir.parent.name

    @property
    def name(self) -> str:
        return str(self.meta.get("name", self.dir.name))

    @property
    def sense(self) -> str:
        return str(self.meta.get("sense", "min"))

    @property
    def model_path(self) -> Path:
        return self.dir / "model.jl"

    @property
    def lr_config_path(self) -> Path:
        return self.dir / "lr_config.json"

    @property
    def expert_json_path(self) -> Path:
        return self.dir / "expert_relaxation.json"

    @property
    def instances_dir(self) -> Path:
        return self.dir / "instances"

    def instances(self, level: str | None = None) -> list[Path]:
        where = f"benchmark {_describe(self)}, {self.dir / 'benchmark.json'}"
        listed = self.meta.get("instances")
        if listed is None:
            listed = {}
        if not isinstance(listed, dict):
            raise ValueError(f"{where}: \"instances\" must map a level to a list of npz file "
                             f"names, e.g. {{\"medium\": [\"a.npz\"]}}")
        levels = LEVELS if level is None else (level,)
        out: list[Path] = []
        for lvl in levels:
            names = listed.get(lvl)
            if names is None:
                out += sorted((self.instances_dir / lvl).glob("*.npz"))
                continue
            if not isinstance(names, list):
                raise ValueError(f"{where}: \"instances\".{lvl} must be a list of npz file names")
            for name in map(str, names):
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError(f"{where}: \"instances\".{lvl} entry {name!r} must be a file "
                                     f"name under {self.instances_dir / lvl}")
                path = self.instances_dir / lvl / name
                if not path.is_file():
                    raise FileNotFoundError(
                        f"{where}: {path.name} is listed under \"instances\".{lvl} but "
                        f"{path} does not exist (run the benchmark's generator, or fix the list)")
                out.append(path)
        return out

    def relaxation(self, which: str) -> list[str] | None:
        value = (self.meta.get("relaxations") or {}).get(which)
        return None if value is None else [str(v) for v in value]


def _benchmarks_dir(root: str | Path | None) -> Path:
    return BENCHMARKS_DIR if root is None else Path(root).resolve() / "benchmarks"


def extra_benchmark_dirs() -> tuple[Path, ...]:
    raw = os.environ.get(BENCHMARK_PATH_ENV, "")
    out: list[Path] = []
    for part in raw.split(os.pathsep):
        if not part.strip():
            continue
        path = Path(part.strip()).expanduser().resolve()
        if not path.is_dir():
            raise RuntimeError(f"{BENCHMARK_PATH_ENV} lists {part.strip()!r}, which is not a folder")
        if path not in out:
            out.append(path)
    return tuple(out)


def _external_model_files(folder: Path) -> list[Path]:
    if (folder / "model.jl").is_file():
        return [folder / "model.jl"]
    return sorted(folder.glob("*/model.jl"))


def _load(model_path: Path, external: bool) -> Benchmark:
    meta_path = model_path.parent / "benchmark.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    bid = str(meta.get("id") or model_path.parent.name)
    meta.setdefault("id", bid)
    return Benchmark(id=bid, label=str(meta.get("label", bid)), dir=model_path.parent, meta=meta,
                     external=external)


@lru_cache(maxsize=8)
def _scan_dirs(benchmarks_dir: Path, extra: tuple[Path, ...]) -> tuple[Benchmark, ...]:
    found = [_load(p, False) for p in sorted(benchmarks_dir.glob("*/*/model.jl"))]
    for folder in extra:
        found += [_load(p, True) for p in _external_model_files(folder)
                  if not p.resolve().is_relative_to(benchmarks_dir)]
    by_id: dict[str, list[Benchmark]] = {}
    for b in found:
        by_id.setdefault(b.id, []).append(b)
    dupes = {i: bs for i, bs in by_id.items() if len(bs) > 1}
    if dupes:
        where = "; ".join(f"{i!r} in " + ", ".join(str(b.dir) for b in bs) for i, bs in sorted(dupes.items()))
        raise RuntimeError(f"duplicate benchmark ids: {where}")
    return tuple(found)


def _scan(root: str | Path | None = None) -> tuple[Benchmark, ...]:
    benchmarks_dir = _benchmarks_dir(root)
    extra = extra_benchmark_dirs() if benchmarks_dir == BENCHMARKS_DIR else ()
    return _scan_dirs(benchmarks_dir, extra)


def model_files(root: str | Path | None = None) -> list[Path]:
    return [b.model_path for b in _scan(root)]


def all_benchmarks(split: str | None = None, root: str | Path | None = None) -> list[Benchmark]:
    return [b for b in _scan(root) if split is None or b.split == split]


def paper_benchmarks(root: str | Path | None = None) -> list[Benchmark]:
    return display_order(b for b in _scan(root) if b.split in PAPER_SPLITS)


def display_order(benchmarks: Iterable[Benchmark]) -> list[Benchmark]:
    def key(b: Benchmark) -> tuple:
        rank = PAPER_SPLITS.index(b.split) if b.split in PAPER_SPLITS else len(PAPER_SPLITS)
        natural = tuple((0, int(part), "") if part.isdigit() else (1, 0, part.lower())
                        for part in re.split(r"(\d+)", b.label) if part)
        return rank, natural, b.id

    return sorted(benchmarks, key=key)


def _describe(b: Benchmark) -> str:
    return b.label if b.label == b.id else f"{b.label} ({b.id})"


def _unknown(names: list[str], found: Iterable[Benchmark]) -> UnknownBenchmarkError:
    what = "benchmark" if len(names) == 1 else "benchmarks"
    known = ", ".join(_describe(b) for b in display_order(found)) or "none"
    return UnknownBenchmarkError(
        f"unknown {what} {', '.join(repr(n) for n in names)}. Known benchmarks: {known}. "
        "A benchmark can be named by its id or its folder name; "
        "`python -m benchmarks.registry` lists them.")


def get(key: str, root: str | Path | None = None) -> Benchmark:
    key = str(key).strip()
    found = _scan(root)
    for b in found:
        if key in (b.id, b.label, b.dir.name):
            return b
    raise _unknown([key], found)


def get_many(keys: Iterable[str], root: str | Path | None = None) -> list[Benchmark]:
    out: list[Benchmark] = []
    unknown: list[str] = []
    for key in keys:
        try:
            b = get(key, root)
        except UnknownBenchmarkError:
            unknown.append(str(key).strip())
            continue
        if b not in out:
            out.append(b)
    if unknown:
        raise _unknown(unknown, _scan(root))
    return out


def canonical_key(key: str, root: str | Path | None = None) -> str:
    key = str(key).strip()
    if "__" not in key:
        raise ValueError(f"{key!r} is not an instance key: use <benchmark>__<level>__<npz stem>, "
                         "e.g. P01__medium__P01_75_90_0.90_1")
    head, rest = key.split("__", 1)
    return f"{get(head, root).id}__{rest}"


def clear_cache() -> None:
    _scan_dirs.cache_clear()


def repo_relative(path: str | Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def structure_dir(paper_id: str, instance_path: str | Path) -> Path:
    path = Path(instance_path)
    stem = path.stem
    prefix = f"{paper_id}_"
    suffix = stem[len(prefix):] if stem.startswith(prefix) else stem
    level = path.parent.name if path.parent.parent.name == "instances" else ""
    return RESULTS_DIR / "structure" / str(paper_id) / level / suffix if level else \
        RESULTS_DIR / "structure" / str(paper_id) / suffix


def main() -> None:
    for b in display_order(all_benchmarks()):
        try:
            n = {lvl: str(len(b.instances(lvl))) for lvl in LEVELS}
        except (OSError, ValueError) as error:
            print(f"{_describe(b):<5} {b.split:<10} !! {error}")
            continue
        print(f"{_describe(b):<5} {b.split:<10} medium={n['medium']} hard={n['hard']}  {b.name}"
              + (f"  ({b.dir})" if b.external else ""))


if __name__ == "__main__":
    main()
