from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..state import ExperimentState
from .evidence import Evidence, EvidenceEntry


class ProposerFactoryError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ProposerRuntime:
    state: ExperimentState
    run_dir: Path


@dataclass(frozen=True, slots=True)
class Proposal:
    indices: tuple[int, ...]
    families: list[str] = field(default_factory=list)
    reasoning: str | None = None
    analysis: str | None = None
    source: str = "random"
    extra: dict[str, Any] = field(default_factory=dict)

    def as_raw_candidate(self, proposal_id: str) -> dict[str, Any]:
        return {
            "id": proposal_id,
            "indices": list(self.indices),
            "families": self.families or None,
            "reasoning": self.reasoning,
            "generator": self.source,
            "goodness_score": None,
        }


class Proposer(Protocol):
    name: str

    def propose(
        self, instance: dict[str, Any], evidence: Evidence, remaining: int = 1
    ) -> Proposal | None: ...


@runtime_checkable
class EvaluationObserver(Protocol):
    def observe(
        self,
        instance: dict[str, Any],
        evidence: Evidence,
        entry: EvidenceEntry,
        proposal: Proposal,
        round_index: int,
    ) -> None: ...


def make_proposer(
    cfg: dict[str, Any], runtime: ProposerRuntime | None = None
) -> Proposer:
    raw_stage2_cfg = cfg.get("stage2")
    if raw_stage2_cfg is None:
        stage2_cfg: Mapping[str, Any] = {}
    elif not isinstance(raw_stage2_cfg, Mapping):
        raise ProposerFactoryError("stage2 config must be an object")
    else:
        stage2_cfg = raw_stage2_cfg
    strategy = str(stage2_cfg.get("strategy", "random")).lower()
    if strategy == "random":
        from .random import RandomProposer

        return RandomProposer(cfg)
    if strategy == "bo":
        from .bo import BOProposer

        return BOProposer(cfg)
    if strategy == "llm":
        if not isinstance(runtime, ProposerRuntime):
            raise ProposerFactoryError(
                "llm strategy requires a valid Stage 2 proposer runtime"
            )
        context = runtime.state.data.get("current_stage_context") or {}
        paper_id = context.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id:
            raise ProposerFactoryError(
                "llm strategy runtime is missing the current Stage 2 paper_id"
            )
        from ..agent_adapter.proposer import AgentProposer

        try:
            return AgentProposer(cfg, runtime)
        except (TypeError, ValueError) as error:
            raise ProposerFactoryError(
                "LLM strategy config is invalid"
            ) from error
    raise ProposerFactoryError(
        f"Unknown stage2.strategy {strategy!r}; expected one of "
        "random/bo/llm."
    )
