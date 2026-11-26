from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks import registry  # noqa: E402

RUN_POLICIES = REPO / "experiments" / "relaxation_design" / "run_policies.py"
P01_MEDIUM_1 = "P01_75_90_0.90_1"


def _bench(root: Path, split: str, folder: str, meta: dict | None, files: tuple[str, ...] = ()) -> Path:
    folder_path = root / "benchmarks" / split / folder
    folder_path.mkdir(parents=True)
    (folder_path / "model.jl").write_text("# test model\n", encoding="utf-8")
    if meta is not None:
        (folder_path / "benchmark.json").write_text(json.dumps(meta), encoding="utf-8")
    for rel in files:
        path = folder_path / "instances" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    return folder_path


@pytest.fixture()
def fake_repo(tmp_path: Path):
    registry.clear_cache()
    _bench(tmp_path, "validation", "P02_listed",
           {"id": "P02", "instances": {"medium": ["m2.npz", "m1.npz"], "hard": ["h1.npz"]}},
           ("medium/m1.npz", "medium/m2.npz", "medium/extra.npz", "hard/h1.npz", "hard/h_extra.npz"))
    _bench(tmp_path, "validation", "P10_medium_listed",
           {"id": "P10", "instances": {"medium": ["a.npz"]}},
           ("medium/a.npz", "medium/b.npz", "hard/z.npz", "hard/y.npz"))
    _bench(tmp_path, "validation", "P01_unlisted", {"id": "P01"},
           ("medium/b.npz", "medium/a.npz"))
    _bench(tmp_path, "heldout", "T01_empty", {"id": "T01", "instances": {"medium": [], "hard": []}})
    _bench(tmp_path, "custom", "my_cfl", {"id": "my_cfl"}, ("medium/s1.npz", "hard/s2.npz"))
    yield tmp_path
    registry.clear_cache()


def _names(paths: list[Path]) -> list[str]:
    return [p.name for p in paths]


def test_listed_levels_are_exactly_the_list_in_list_order(fake_repo):
    bench = registry.get("P02", fake_repo)
    assert _names(bench.instances("medium")) == ["m2.npz", "m1.npz"]
    assert _names(bench.instances("hard")) == ["h1.npz"]
    assert _names(bench.instances()) == ["m2.npz", "m1.npz", "h1.npz"]
    assert all(p.parent == bench.instances_dir / p.parent.name for p in bench.instances())
    assert bench.instances("medium")[0] == bench.instances_dir / "medium" / "m2.npz"


def test_unlisted_levels_fall_back_to_the_glob(fake_repo):
    partly = registry.get("P10", fake_repo)
    assert _names(partly.instances("medium")) == ["a.npz"]
    assert _names(partly.instances("hard")) == ["y.npz", "z.npz"]
    assert _names(registry.get("P01", fake_repo).instances()) == ["a.npz", "b.npz"]
    assert _names(registry.get("my_cfl", fake_repo).instances()) == ["s1.npz", "s2.npz"]


def test_an_empty_list_means_no_instances(fake_repo):
    assert registry.get("T01", fake_repo).instances() == []


def test_a_listed_file_that_is_missing_is_a_clear_error(fake_repo):
    bench = registry.get("P02", fake_repo)
    (bench.instances_dir / "medium" / "m1.npz").unlink()
    with pytest.raises(FileNotFoundError) as caught:
        bench.instances("medium")
    message = str(caught.value)
    assert "benchmark P02," in message and "m1.npz" in message and "benchmark.json" in message
    assert _names(bench.instances("hard")) == ["h1.npz"]


def test_a_malformed_list_is_a_clear_error(fake_repo):
    _bench(fake_repo, "custom", "bad", {"id": "bad", "instances": {"medium": "a.npz"}}, ("medium/a.npz",))
    registry.clear_cache()
    with pytest.raises(ValueError, match="must be a list"):
        registry.get("bad", fake_repo).instances()


def test_the_paper_benchmarks_list_their_instances():
    benches = registry.paper_benchmarks()
    assert len(benches) == 20
    for bench in benches:
        listed = bench.meta.get("instances") or {}
        for level in registry.LEVELS:
            assert listed.get(level), f"{bench.label}: no instances.{level} list in benchmark.json"
            assert _names(bench.instances(level)) == listed[level]
    assert sum(len(b.instances()) for b in benches) == 120


def test_lookup_by_id_or_folder(fake_repo):
    by_id = registry.get("P02", fake_repo)
    assert registry.get("P02_listed", fake_repo) == by_id
    assert by_id.id == "P02" and by_id.label == "P02"


def test_a_label_set_in_benchmark_json_also_names_the_benchmark(fake_repo):
    _bench(fake_repo, "custom", "labelled", {"id": "lab_x", "label": "X1"}, ("medium/a.npz",))
    registry.clear_cache()
    bench = registry.get("X1", fake_repo)
    assert bench == registry.get("lab_x", fake_repo) and bench.label == "X1"
    with pytest.raises(KeyError) as caught:
        registry.get("P99", fake_repo)
    assert "X1 (lab_x)" in str(caught.value)


def test_an_unknown_name_lists_the_known_benchmarks(fake_repo):
    with pytest.raises(KeyError) as caught:
        registry.get("P99", fake_repo)
    assert isinstance(caught.value, registry.UnknownBenchmarkError)
    message = str(caught.value)
    assert message.startswith("unknown benchmark 'P99'")
    assert "Known benchmarks: P01, P02, P10, T01, my_cfl." in message


def test_get_many_reports_every_unknown_name(fake_repo):
    assert [b.id for b in registry.get_many(["P02", "P01_unlisted", "P02_listed"], fake_repo)] == ["P02", "P01"]
    with pytest.raises(KeyError, match="'x', 'y'"):
        registry.get_many(["P01", "x", "y"], fake_repo)


def test_canonical_key_puts_the_id_in_front(fake_repo):
    assert registry.canonical_key("P02_listed__medium__m1", fake_repo) == "P02__medium__m1"
    assert registry.canonical_key("P02__medium__m1", fake_repo) == "P02__medium__m1"
    with pytest.raises(ValueError, match="instance key"):
        registry.canonical_key("m1", fake_repo)
    with pytest.raises(KeyError):
        registry.canonical_key("P77__medium__m1", fake_repo)


def test_display_order_is_p_then_t_then_the_rest(fake_repo):
    ordered = registry.display_order(registry.all_benchmarks(root=fake_repo))
    assert [b.id for b in ordered] == ["P01", "P02", "P10", "T01", "my_cfl"]
    assert [b.id for b in registry.paper_benchmarks(fake_repo)] == ["P01", "P02", "P10", "T01"]


def test_the_registry_listing_starts_with_p01_to_p10_then_t01_to_t10():
    proc = subprocess.run([sys.executable, "-m", "benchmarks.registry"], cwd=REPO,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    labels = [line.split()[0] for line in proc.stdout.splitlines() if line.strip()]
    assert labels[:20] == [f"P{i:02d}" for i in range(1, 11)] + [f"T{i:02d}" for i in range(1, 11)]


def test_manifest_scope_is_the_paper_benchmarks_unless_named(fake_repo):
    from experiments.relaxation_design import run_policies

    chosen, left_out = run_policies.manifest_benchmarks(None, fake_repo)
    assert [b.id for b in chosen] == ["P01", "P02", "P10", "T01"]
    assert [b.id for b in left_out] == ["my_cfl"]
    chosen, left_out = run_policies.manifest_benchmarks("my_cfl,P02,P02_listed", fake_repo)
    assert [b.id for b in chosen] == ["my_cfl", "P02"] and left_out == []
    with pytest.raises(run_policies.UsageError, match="unknown benchmark 'P77'"):
        run_policies.manifest_benchmarks("P01,P77", fake_repo)


def _run_policies(*args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PHASE1_STUDY": f"pytest_{uuid.uuid4().hex[:8]}"}
    return subprocess.run([sys.executable, str(RUN_POLICIES), *args], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=300)


def test_plan_takes_benchmark_ids_and_folder_names(tmp_path):
    manifest = tmp_path / "manifest.tsv"
    proc = _run_policies("manifest", "-o", str(manifest))
    assert proc.returncode == 0, proc.stderr
    assert "120 instances over 20 benchmarks" in proc.stdout
    plan_dir = str(tmp_path / "plan")

    proc = _run_policies("plan", "--manifest", str(manifest), "--plan-dir", plan_dir,
                         "--papers", "P01_capacitated_lot_sizing,P02", "--exps", "4", "--reps", "1", "--dry")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "instances=12 jobs=12" in proc.stdout
    assert "2 benchmark(s)" in proc.stdout

    proc = _run_policies("plan", "--manifest", str(manifest), "--plan-dir", plan_dir,
                         "--instances", f"P01__medium__{P01_MEDIUM_1}", "--exps", "4", "--reps", "1", "--dry")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "instances=1 jobs=1" in proc.stdout

    proc = _run_policies("plan", "--manifest", str(manifest), "--plan-dir", plan_dir,
                         "--papers", "P01,P99", "--dry")
    assert proc.returncode == 2
    assert "unknown benchmark 'P99'" in proc.stderr and "Known benchmarks: P01, P02, P03" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (tmp_path / "plan").exists()


def test_manifest_takes_ids_and_folder_names_and_refuses_unknown_names(tmp_path):
    manifest = tmp_path / "manifest.tsv"
    proc = _run_policies("manifest", "--papers", "P02,P01_capacitated_lot_sizing", "-o", str(manifest))
    assert proc.returncode == 0, proc.stderr
    rows = [line.split("\t") for line in manifest.read_text().splitlines()
            if line and not line.startswith("#") and not line.startswith("key\t")]
    assert {row[1] for row in rows} == {"P01", "P02"} and len(rows) == 12
    assert all(row[0].startswith(f"{row[1]}__") for row in rows)

    proc = _run_policies("manifest", "--papers", "P02,nope", "-o", str(tmp_path / "bad.tsv"))
    assert proc.returncode == 2 and "unknown benchmark 'nope'" in proc.stderr
    assert not (tmp_path / "bad.tsv").exists()


def test_help_does_not_list_the_internal_exec_command():
    proc = _run_policies("--help")
    assert proc.returncode == 0
    assert "SUPPRESS" not in proc.stdout and "exec" not in proc.stdout


def test_only_filter_takes_benchmarks_and_instance_keys():
    from experiments.relaxation_design.plot_all import only_filter

    assert only_filter("") is None and only_filter(None) is None
    match = only_filter(f"P02_mine_production_scheduling,T03__medium__x,"
                        f"P01_capacitated_lot_sizing__hard__{P01_MEDIUM_1}")
    assert match("P02__medium__anything") and match("T03__medium__x")
    assert match(f"P01__hard__{P01_MEDIUM_1}")
    assert not match("T03__medium__y") and not match(f"P01__medium__{P01_MEDIUM_1}")
    with pytest.raises(SystemExit, match="unknown benchmark 'P77'"):
        only_filter("P77")
