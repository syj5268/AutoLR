from __future__ import annotations

import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "relaxation_design"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks import registry  # noqa: E402

if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))


@pytest.fixture(scope="module")
def scaffold():
    tag = uuid.uuid4().hex[:8]
    split, bid = f"pytest_{tag}", f"tst_{tag}"
    folder = REPO / "benchmarks" / split / bid
    try:
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools" / "new_benchmark.py"), bid,
             "--split", split, "--name", "Test facility location", "--generate"],
            cwd=REPO, capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        registry.clear_cache()
        yield bid, folder
    finally:
        shutil.rmtree(REPO / "benchmarks" / split, ignore_errors=True)
        registry.clear_cache()


def test_scaffold_is_a_complete_benchmark(scaffold):
    bid, folder = scaffold
    for name in ("benchmark.json", "model.jl", "lr_config.json", "expert_relaxation.json",
                 "README.md", "generator/generate.py"):
        assert (folder / name).is_file(), name
    assert "__ID__" not in (folder / "model.jl").read_text()
    bench = registry.get(bid)
    assert bench.dir == folder
    assert bench.sense == "min"
    assert len(bench.instances("medium")) == 3 and len(bench.instances("hard")) == 3
    cfg = json.loads(bench.lr_config_path.read_text())
    assert (folder / cfg["instance_path"]).is_file()


def test_llm_reads_one_relation_per_family(scaffold):
    from llm import common

    bid, _ = scaffold
    algebra = common.extract_constraint_algebra(
        bid, {"paper_id": bid, "domain": registry.get(bid).split}, {"repo_root": str(REPO)})
    assert algebra is not None
    families = {row["family"]: row for row in algebra["families"]}
    assert set(families) == {"demand", "capacity", "open_serve"}
    assert families["demand"]["index_sets"] == "j in J"
    assert families["open_serve"]["index_sets"] == "i in I, j in J"
    assert "<=" in families["capacity"]["expression"]
    assert algebra["objective"]["sense"] == "Min"


def test_template_wording_is_plain(scaffold):
    import check_benchmark
    from llm import common

    _, folder = scaffold
    text = (folder / "model.jl").read_text()
    assert common.find_leak_phrases(text) == []
    hits = [(n, line) for n, line in check_benchmark._prose_lines(text) if check_benchmark._HINT_WORDS.search(line)]
    assert hits == []


def test_rejects_duplicate_ids(scaffold):
    bid, _ = scaffold
    proc = subprocess.run([sys.executable, str(REPO / "tools" / "new_benchmark.py"), bid],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0 and "already exists" in proc.stderr


@pytest.mark.julia
def test_check_benchmark_builds_and_runs_lr(scaffold):
    bid, _ = scaffold
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools" / "check_benchmark.py"), bid, "--lr", "10", "--relax", "demand"],
        cwd=REPO, capture_output=True, text=True, timeout=1800)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "== no errors" in out
    assert "3 constraint families" in out
    assert "best dual bound" in out


def _info(groups):
    return {"groups": {k: {"rows": len(v), "names": v} for k, v in groups.items()}}


def test_resolve_relax_accepts_group_keys_and_families():
    from _common import resolve_relax

    info = _info({"c3": ["capacity_1", "capacity_2"], "demand": ["demand_1"],
                  "c6": ["bal_init_1", "bal_term_1"], "c6a": ["bal_init_1"], "c6b": ["bal_term_1"]})
    assert resolve_relax(info, ["capacity"]) == ["c3"]
    assert resolve_relax(info, ["demand", " c3 ", "capacity"]) == ["c3", "demand"]
    assert resolve_relax(info, ["bal_init", "bal_term"]) == ["c6a", "c6b"]
    assert resolve_relax(info, ["c6"]) == ["c6"]
    assert resolve_relax(info, []) == []


def test_resolve_relax_names_the_valid_choices():
    from _common import resolve_relax

    info = _info({"c3": ["capacity_1"], "mix": ["x_1", "y_1"]})
    with pytest.raises(ValueError) as exc:
        resolve_relax(info, ["capcity"])
    msg = str(exc.value)
    assert "'capcity'" in msg and "c3, mix" in msg and "capacity, x, y" in msg and "'capacity' for" in msg
    with pytest.raises(ValueError, match="cover the families"):
        resolve_relax(info, ["x"])


def test_prose_lines_and_hint_words():
    import check_benchmark

    src = '''"""
Module doc: the complicating constraints.
"""
x = "not # a comment"  # the linking rows
y = 1 #= Lagrangian =# + 2
@constraint(model, relax_me[1] <= 1)   # plain words only
'''
    prose = dict(check_benchmark._prose_lines(src))
    assert "complicating" in prose[2] and "linking" in prose[4] and "Lagrangian" in prose[5]
    assert "not # a comment" not in prose.get(4, "")
    assert 6 in prose and not check_benchmark._HINT_WORDS.search(prose[6])


def _run_tool(*argv: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *map(str, argv)], cwd=REPO, capture_output=True, text=True,
                          timeout=timeout)


def test_new_benchmark_rejects_an_id_differing_only_in_case():
    proc = _run_tool(REPO / "tools" / "new_benchmark.py", "p01", "--split", "pytest_never_created")
    assert proc.returncode != 0 and "already exists as 'P01'" in proc.stderr and "letter case" in proc.stderr
    assert not (REPO / "benchmarks" / "pytest_never_created").exists()


def test_check_benchmark_unknown_name_is_one_line():
    proc = _run_tool(REPO / "tools" / "check_benchmark.py", "P99")
    assert proc.returncode == 1 and "Traceback" not in proc.stderr
    (line,) = proc.stderr.strip().splitlines()
    assert "unknown benchmark 'P99'" in line and "Known benchmarks: P01, P02," in line


@pytest.fixture
def broken_listing():
    tag = uuid.uuid4().hex[:8]
    split, bid = f"pytest_{tag}", f"tst_{tag}"
    folder = REPO / "benchmarks" / split / bid
    try:
        (folder / "instances" / "medium").mkdir(parents=True)
        (folder / "model.jl").write_text(f'register_benchmark!("{bid}", load_{bid}_npz, build_{bid}_model)\n')
        (folder / "benchmark.json").write_text(json.dumps(
            {"id": bid, "sense": "min", "instances": {"medium": ["gone.npz"], "hard": []}}))
        registry.clear_cache()
        yield bid
    finally:
        shutil.rmtree(REPO / "benchmarks" / split, ignore_errors=True)
        registry.clear_cache()


def test_missing_listed_instance_is_one_line(broken_listing):
    proc = _run_tool(REPO / "tools" / "check_benchmark.py", broken_listing)
    assert proc.returncode == 1 and "Traceback" not in proc.stdout + proc.stderr
    errors = [ln for ln in proc.stdout.splitlines() if ln.startswith("[ERROR ]")]
    assert len(errors) == 1 and "gone.npz is listed" in errors[0]
    proc = _run_tool(REPO / "tools" / "autolr.py", "estimate", broken_listing)
    assert proc.returncode == 1 and "Traceback" not in proc.stderr
    (line,) = proc.stderr.strip().splitlines()
    assert line.startswith("autolr: ") and "gone.npz is listed" in line


def _fake(folder: Path, bid: str, register: str, extra: str = "") -> SimpleNamespace:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.jl").write_text(f"{extra}\n# model\n{register}\n")
    return SimpleNamespace(id=bid, label=bid, model_path=folder / "model.jl")


def test_registration_names_must_contain_the_id_and_be_unique(tmp_path):
    import check_benchmark as cb

    a = _fake(tmp_path / "a", "my_a", 'register_benchmark!("my_a", load_npz, build_model)')
    b = _fake(tmp_path / "b", "my_b", 'register_benchmark!(\n    "my_b", load_npz,\n    build_model)')
    good = _fake(tmp_path / "c", "my_c", 'register_benchmark!("my_c", load_my_c_npz, build_my_c_model)')
    helper = _fake(tmp_path / "d", "my_d", 'register_benchmark!("my_d", load_my_d_npz, build_my_d_model)',
                   extra="function load_my_c_npz(path, extra)\n    nothing\nend")
    files = [x.model_path for x in (a, b, good, helper)]

    msgs = [m for _, m in cb.registration_issues(a, files)]
    assert len(msgs) == 2
    assert all("also registered by" in m and "'my_b'" in m for m in msgs)
    assert "load_my_a_npz" in msgs[0] and "build_my_a_model" in msgs[1]
    msgs = [m for _, m in cb.registration_issues(good, files)]
    assert len(msgs) == 1 and "`load_my_c_npz` is also defined by" in msgs[0] and "'my_d'" in msgs[0]
    assert cb.registration_issues(helper, files) == []
    alone = [m for _, m in cb.registration_issues(a, [a.model_path])]
    assert len(alone) == 2 and all("does not contain the id 'my_a'" in m for m in alone)
    wrong_id = _fake(tmp_path / "e", "my_e", 'register_benchmark!("my_x", load_my_e_npz, build_my_e_model)')
    assert "registers 'my_x'" in cb.registration_issues(wrong_id, [wrong_id.model_path])[0][1]
    assert cb._defines("f(x) = 1\n", "f") and cb._defines("  function f(x)\n", "f")
    assert not cb._defines("y = f(x) == 1\n", "f") and not cb._defines("g(f(x))\n", "f")


def test_the_paper_benchmarks_pass_the_naming_check():
    import check_benchmark as cb

    for bench in registry.paper_benchmarks():
        assert cb.registration_issues(bench) == [], bench.id


def test_lr_verdict_and_difficulty():
    import check_benchmark as cb

    level, msg = cb.lr_verdict({"termination_reason": "subproblem_unbounded", "best_dual_value": None,
                                "iters": 0, "wall_time_sec": 1.0, "dual_history": [],
                                "unbounded_variables": {"names": ["x[1,1]", "x[2,1]"], "count": 40}})
    assert level == cb.ERR and "first subproblem is unbounded" in msg and "x[1,1], x[2,1], ... (40 in all)" in msg
    level, msg = cb.lr_verdict({"termination_reason": "subproblem_unbounded", "best_dual_value": 5.0,
                                "iters": 9, "dual_history": [1.0, 5.0]})
    assert level == cb.WARN and "stopped on subproblem_unbounded" in msg
    assert cb.lr_verdict({"termination_reason": "time_limit", "best_dual_value": 5.0, "iters": 9,
                          "dual_history": [5.0]})[0] == cb.OK
    assert cb.too_easy([(0.0, 0.4), (0.0, 2.5)], 2) == 2.5
    assert cb.too_easy([(0.0, 0.4), (0.012, 120.0)], 2) is None
    assert cb.too_easy([(0.0, 0.4)], 2) is None
    assert cb.too_easy([(0.0, 30.0)], 1) is None


@pytest.fixture
def scaffolds():
    tag = uuid.uuid4().hex[:8]
    split = f"pytest_{tag}"
    made: list[str] = []

    def make(name: str) -> tuple[str, Path]:
        bid = f"{name}_{tag}"
        proc = _run_tool(REPO / "tools" / "new_benchmark.py", bid, "--split", split, "--generate", timeout=300)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        registry.clear_cache()
        made.append(bid)
        return bid, REPO / "benchmarks" / split / bid

    try:
        yield make
    finally:
        shutil.rmtree(REPO / "benchmarks" / split, ignore_errors=True)
        for bid in made:
            for kind in ("score", "structure", "apply"):
                shutil.rmtree(REPO / "results" / kind / bid, ignore_errors=True)
        for folder in [REPO / "results" / kind for kind in ("score", "structure", "apply")] + [REPO / "results"]:
            try:
                folder.rmdir()
            except OSError:
                pass
        registry.clear_cache()


@pytest.mark.julia
def test_first_subproblem_unbounded_is_reported_not_raised(scaffolds):
    bid, folder = scaffolds("unb")
    model = folder / "model.jl"
    text = model.read_text()
    assert "lower_bound = 0.0, upper_bound = 1.0" in text
    model.write_text(text.replace("lower_bound = 0.0, upper_bound = 1.0", "upper_bound = 1.0"))

    proc = _run_tool(REPO / "tools" / "check_benchmark.py", bid, "--lr", "10", "--relax", "demand", timeout=1800)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1, out
    (line,) = [ln for ln in proc.stdout.splitlines() if ln.startswith("[ERROR ]")]
    assert "first subproblem is unbounded" in line and "x[1,1]" in line
    assert "No external bound found" not in out

    proc = _run_tool(REPO / "tools" / "autolr.py", "score", bid, "--relaxation", "demand", "--instances", "1,2",
                     "--seconds", "5", timeout=1800)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads(next((REPO / "results" / "score" / bid).glob("*/medium_5s_i1-2/summary.json")).read_text())
    assert [r["dual_auc"] for r in summary["instances"]] == [0.0, 0.0]
    assert all("subproblem_unbounded" in r["failure"] for r in summary["instances"])
    assert len(summary["failed_instances"]) == 2 and summary["full_level"] is False


@pytest.mark.julia
def test_two_benchmarks_with_the_same_function_names(scaffolds):
    (one, f1), (two, f2) = scaffolds("dup1"), scaffolds("dup2")
    for bid, folder in ((one, f1), (two, f2)):
        model = folder / "model.jl"
        model.write_text(model.read_text().replace(f"load_{bid}_npz", "load_npz")
                         .replace(f"build_{bid}_model", "build_model"))
    proc = _run_tool(REPO / "tools" / "check_benchmark.py", one, "--lr", "5", "--relax", "demand", timeout=1800)
    errors = [ln for ln in proc.stdout.splitlines() if ln.startswith("[ERROR ]")]
    assert proc.returncode == 1
    assert any("`load_npz` is also registered by" in ln and two in ln for ln in errors)
    lr = [ln for ln in errors if "LR run failed" in ln]
    assert len(lr) == 1 and "cannot be built" in lr[0] and "Stacktrace" not in lr[0]
