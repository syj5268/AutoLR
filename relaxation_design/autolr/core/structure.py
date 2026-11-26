from __future__ import annotations

from pathlib import Path
from typing import Any

from ..util import file_lock, link_or_copy, read_json, run_command, write_json

MAX_REPORTED_BLOCKS = 100
LAMBDA_SCORE = 5.0
DEFAULT_BOOTSTRAP_TIMEOUT_SEC = 300.0

_SCORE_MODULES: dict[str, Any] = {}
_HERE = Path(__file__).resolve().parent
_PACKAGE_ROOT = _HERE.parents[1]
SCORING_MODULE = "autolr.core.structure_score.scoring"


def bootstrap_command(instance: dict[str, Any], script: Path, config_path: Path,
                      julia_bin: str = "julia") -> list[str]:
    return [julia_bin, str(script), "--out-dir", str(instance["structure_detection_dir"]), str(config_path)]


def _bootstrap_config(instance: dict[str, Any], out_path: Path) -> Path:
    cfg = read_json(Path(instance["lr_config_path"])) or {}
    cfg["paper_id"] = str(instance["paper_id"])
    cfg["instance_path"] = str(instance["instance_path"])
    cfg["paper_json_path"] = str(instance["paper_json_path"])
    cfg["relaxation"] = {"strategy": "expert"}
    write_json(out_path, cfg)
    return out_path


def ensure_labels_bootstrapped(instance: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    sd_cfg = cfg.get("structure_detection") or {}
    sd_dir = Path(instance["structure_detection_dir"])
    expert_labels = sd_dir / "labels_expert.json"
    lock_path = sd_dir.parent / f".{sd_dir.name}.bootstrap.lock"
    with file_lock(lock_path):
        if expert_labels.is_file():
            return {"status": "skipped", "reason": "labels already present"}
        if not sd_cfg.get("bootstrap_missing", True):
            return {"status": "skipped", "reason": "bootstrap_missing disabled"}

        repo_root = Path(cfg["repo_root"])
        script = repo_root / "lr_engine" / "structure_detection" / "run_structure_detection.jl"
        if not script.is_file():
            return {"status": "failed", "reason": f"{script} not found"}

        timeout = float(sd_cfg.get("bootstrap_timeout_sec", DEFAULT_BOOTSTRAP_TIMEOUT_SEC))
        sd_dir.mkdir(parents=True, exist_ok=True)
        config_path = _bootstrap_config(instance, sd_dir / "bootstrap_config.json")
        proc = run_command(bootstrap_command(instance, script, config_path, str(cfg.get("julia_bin") or "julia")),
                           cwd=repo_root, timeout=timeout)
        ok = expert_labels.is_file()
        return {
            "status": "ok" if ok else "failed",
            "returncode": proc["returncode"],
            "timed_out": proc["timed_out"],
            "duration_sec": proc["duration_sec"],
            "labels_expert_present": ok,
            "cmd": proc["cmd"],
            "stdout_tail": proc["stdout"][-1000:],
            "stderr_tail": proc["stderr"][-1000:],
        }


def _score_modules(repo_root: Path) -> dict[str, Any]:
    if _SCORE_MODULES:
        return _SCORE_MODULES
    from .structure_score import graph as graph_mod
    from .structure_score import layout as layout_mod
    from .structure_score import metrics as metrics_mod

    _SCORE_MODULES.update({"graph": graph_mod, "layout": layout_mod, "metrics": metrics_mod})
    return _SCORE_MODULES


class StructureRunner:
    def __init__(self, cfg: dict[str, Any], run_dir: Path) -> None:
        self.cfg = cfg
        self.repo_root = Path(cfg["repo_root"])
        self.run_dir = run_dir
        self.sd_script = self.repo_root / "lr_engine" / "structure_detection" / "run_structure_detection.jl"
        self.plot_script = _HERE / "plots" / "plot_structure_detection.py"
        self._graph_cache: dict[str, Any] = {}

    def instance_dir(self, paper_id: str) -> Path:
        return self.run_dir / "structure" / paper_id

    def candidate_dir(self, paper_id: str, candidate_id: str) -> Path:
        return self.instance_dir(paper_id) / candidate_id

    def shared_graph_path(self, paper_id: str) -> Path:
        return self.instance_dir(paper_id) / "graphs.json"

    def run(self, instance: dict[str, Any], candidate: Any) -> dict[str, Any]:
        paper_id = instance["paper_id"]
        out_dir = self.candidate_dir(paper_id, candidate.candidate_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        labels_path = out_dir / "labels_agent.json"

        if not candidate.indices:
            return {
                "status": "failed",
                "failure": "structure_detection_failure",
                "message": "Candidate has an empty relaxed-constraint set.",
                "out_dir": str(out_dir),
            }

        sd_cfg_path = out_dir / "config_agent.json"
        write_json(
            sd_cfg_path,
            {
                "instance_path": instance["instance_path"],
                "paper_id": paper_id,
                "paper_json_path": instance["paper_json_path"],
                "relaxation": {"strategy": "agent", "agent": {"indices": list(candidate.indices)}},
            },
        )

        sd_cfg = self.cfg["structure_detection"]
        shared_graph = self.shared_graph_path(paper_id)
        if sd_cfg.get("reuse_graph_json", True) and shared_graph.is_file():
            link_or_copy(shared_graph, out_dir / "graphs.json")

        proc: dict[str, Any] | None = None
        if labels_path.is_file() and sd_cfg.get("skip_if_exists", True):
            reused = True
        else:
            reused = False
            proc = run_command(
                [
                    self.cfg["julia_bin"],
                    str(self.sd_script),
                    "--out-dir",
                    str(out_dir),
                    str(sd_cfg_path),
                    "--skip-python",
                ],
                cwd=self.sd_script.parent,
                timeout=float(sd_cfg.get("timeout_sec", 1800)),
            )
            if not labels_path.is_file():
                return {
                    "status": "failed",
                    "failure": "structure_detection_failure",
                    "message": "run_structure_detection.jl did not produce labels_agent.json"
                    + (" (timed out)" if proc["timed_out"] else f" (returncode={proc['returncode']})"),
                    "stderr_tail": proc["stderr"][-2000:],
                    "out_dir": str(out_dir),
                    "duration_sec": proc["duration_sec"],
                }

        graph_file = out_dir / "graphs.json"
        if graph_file.is_file() and not shared_graph.is_file() and sd_cfg.get("reuse_graph_json", True):
            try:
                import shutil

                shutil.copyfile(graph_file, shared_graph)
            except OSError:
                pass

        try:
            record = self._structure_record(instance, candidate, labels_path, graph_file)
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "failed",
                "failure": "structure_detection_failure",
                "message": f"Post-processing failed: {type(exc).__name__}: {exc}",
                "out_dir": str(out_dir),
            }

        record["out_dir"] = str(out_dir)
        record["labels_path"] = str(labels_path)
        record["graph_path"] = str(graph_file if graph_file.is_file() else shared_graph)
        record["reused_existing"] = reused
        record["duration_sec"] = None if proc is None else proc["duration_sec"]
        return record

    def _structure_record(
        self,
        instance: dict[str, Any],
        candidate: Any,
        labels_path: Path,
        graph_file: Path,
    ) -> dict[str, Any]:
        labels = read_json(labels_path)
        raw_candidates = labels.get("candidates") or []
        julia_entry = raw_candidates[0] if raw_candidates else {}

        graph_path = graph_file if graph_file.is_file() else self.shared_graph_path(instance["paper_id"])
        mods = _score_modules(self.repo_root)
        graph = self._graph_cache.get(str(graph_path))
        if graph is None:
            graph = mods["graph"].load_graph(Path(graph_path))
            self._graph_cache = {str(graph_path): graph}

        indices = list(candidate.indices)
        layout = mods["layout"].build_layout(graph, indices)
        analysis = mods["metrics"].analyze_border(graph, indices, LAMBDA_SCORE)
        scores, border_types = mods["metrics"].evaluate_scores(graph, layout, analysis)

        border_rows = list(layout.border_rows)
        linking_vars: set[int] = set()
        for row in border_rows:
            linking_vars.update(graph.vars_in_con[row])

        block_sizes = [
            {"block": i + 1, "n_constraints": len(block.rows), "n_variables": len(block.cols)}
            for i, block in enumerate(layout.blocks)
        ]
        truncated = len(block_sizes) > MAX_REPORTED_BLOCKS

        return {
            "status": "ok",
            "failure": None,
            "n_blocks": int(analysis.n_blocks),
            "n_linking_constraints": len(border_rows),
            "n_linking_variables": len(linking_vars),
            "largest_block_size": int(analysis.largest_block_size),
            "is_decomposable": bool(analysis.is_decomposable),
            "goodness_score": float(analysis.goodness_score),
            "quality_q": float(analysis.quality_q),
            "border_quality_p": float(analysis.border_quality_p),
            "n_constraints_total": int(graph.n_constraints),
            "n_variables_total": int(graph.n_variables),
            "block_sizes": block_sizes[:MAX_REPORTED_BLOCKS],
            "block_sizes_truncated": truncated,
            "n_orphaned_variables": len(layout.orphaned_cols),
            "border_constraint_types": sorted(set(border_types)),
            "scores": {k: v for k, v in scores.items()},
            "julia_candidate": {
                "n_blocks": julia_entry.get("n_blocks"),
                "largest_block_size": julia_entry.get("largest_block_size"),
                "goodness_score": julia_entry.get("goodness_score"),
                "n_border_constraints": julia_entry.get("n_border_constraints"),
                "is_decomposable": julia_entry.get("is_decomposable"),
            },
        }

    def make_incidence_plot(self, instance: dict[str, Any], candidate: Any) -> dict[str, Any]:
        paper_id = instance["paper_id"]
        out_dir = self.candidate_dir(paper_id, candidate.candidate_id)
        sd_cfg = self.cfg["structure_detection"]
        timeout = float(sd_cfg.get("plot_timeout_sec", 900))
        graph_path = out_dir / "graphs.json"
        if not graph_path.is_file():
            graph_path = self.shared_graph_path(paper_id)

        png_path = out_dir / "plots_structure_detection" / "agent_incidence.png"
        if png_path.is_file() and sd_cfg.get("skip_if_exists", True):
            return {"status": "ok", "failure": None, "path": str(png_path), "reused_existing": True}

        scoring = run_command(
            [
                self.cfg["python_bin"],
                "-m",
                SCORING_MODULE,
                str(out_dir),
                "--graph-path",
                str(graph_path),
                "--overwrite",
            ],
            cwd=_PACKAGE_ROOT,
            timeout=timeout,
        )
        incidence_json = out_dir / "agent_incidence.json"
        if not incidence_json.is_file():
            return {
                "status": "failed",
                "failure": "incidence_plot_failure",
                "message": "scoring.py did not produce agent_incidence.json"
                + (" (timed out)" if scoring["timed_out"] else f" (returncode={scoring['returncode']})"),
                "stderr_tail": scoring["stderr"][-2000:],
                "path": None,
            }

        plot = run_command(
            [self.cfg["python_bin"], str(self.plot_script), str(incidence_json)],
            cwd=self.plot_script.parent,
            timeout=timeout,
        )
        if not png_path.is_file():
            return {
                "status": "failed",
                "failure": "incidence_plot_failure",
                "message": "plot_structure_detection.py did not produce a PNG"
                + (" (timed out)" if plot["timed_out"] else f" (returncode={plot['returncode']})"),
                "stderr_tail": plot["stderr"][-2000:],
                "path": None,
            }
        return {
            "status": "ok",
            "failure": None,
            "path": str(png_path),
            "reused_existing": False,
            "duration_sec": scoring["duration_sec"] + plot["duration_sec"],
        }
