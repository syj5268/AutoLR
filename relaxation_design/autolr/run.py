from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_FRAMEWORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_FRAMEWORK_DIR.parent))
sys.path.insert(0, str(_FRAMEWORK_DIR))

from autolr.config import (  # noqa: E402
    instance_entry,
    load_config,
    search_budget,
    stage_trial_budget,
    validate_config,
)
from autolr.pipeline import Pipeline  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="autolr.run", description="AutoLR pipeline")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--instances", default=None, help="comma separated paper ids to run")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--strategy",
        default=None,
        choices=["random", "bo", "llm"],
        help="override stage2.strategy for this run",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the resolved budgets and instances and exit")
    parser.add_argument(
        "--structure-only",
        action="store_true",
        help="Stage 1 candidates + structure detection + incidence plots, then stop before any LR",
    )
    return parser.parse_args(argv)


def _print_plan(cfg: dict[str, Any]) -> None:
    print(f"[autolr] config chain: {' -> '.join(cfg.get('config_chain', []))}")
    print(
        f"[autolr] budget: stage1={stage_trial_budget(cfg, 'stage1')}s "
        f"stage2={stage_trial_budget(cfg, 'stage2')}s · "
        f"search_budget={search_budget(cfg)}"
    )
    print(f"[autolr] stage2 strategy: {cfg.get('stage2', {}).get('strategy')}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg: dict[str, Any] = load_config(args.config)
    if args.run_id:
        cfg["run_id"] = args.run_id
    if args.strategy:
        cfg.setdefault("stage2", {})["strategy"] = args.strategy
    if args.instances:
        wanted = {part.strip() for part in args.instances.split(",") if part.strip()}
        cfg["instances"] = [e for e in cfg["instances"] if str(e.get("paper_id")) in wanted]
        if not cfg["instances"]:
            print(f"No configured instance matches --instances {args.instances}", file=sys.stderr)
            return 2

    if args.structure_only:
        cfg["structure_only"] = True

    validate_config(cfg)

    if args.dry_run:
        _print_plan(cfg)
        for entry in cfg["instances"]:
            instance = instance_entry(cfg, entry)
            print(f"=== {instance['paper_id']} ({instance['domain']}): {instance['instance_path']}")
        return 0

    pipeline = Pipeline(cfg)
    _print_plan(cfg)
    print(f"[autolr] run_id={pipeline.run_id}")
    print(f"[autolr] state file: {pipeline.state_path}")
    print(f"[autolr] artefacts:  {pipeline.run_dir}")
    pipeline.run()

    summary = pipeline.state.data["summary"]
    print("[autolr] done:", json.dumps(summary.get("totals", {}), ensure_ascii=False))
    print(f"[autolr] final state: {pipeline.state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
