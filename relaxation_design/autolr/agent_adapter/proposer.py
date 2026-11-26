from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..family_space import FamilySpace, majority_family_k_max
from ..search.evidence import Evidence, EvidenceEntry
from .adapter import AutoLRDomainAdapter
from .catalogue import visible_entries
from .diagnostics import project_observation
from .formulation import build_formulation_input, reusable_formulation_map

try:
    from relaxation_design.llm.client import resolved_backend_config as _resolved_backend_config
    from relaxation_design.llm.anthropic import AnthropicTransport
    from relaxation_design.llm.openai import ChatCompletionsTransport, ResponsesTransport
    from relaxation_design.agent import SelectionLoop
    from relaxation_design.agent.agents.formulation import (
        FormulationAgent,
        persist_formulation_cache,
    )
    from relaxation_design.agent.agents.selection import (
        SelectionAgent,
        ProposalAgent,
    )
    from relaxation_design.agent.client import (
        Redactor,
        StructuredReasoningClient,
        resolve_max_attempts,
    )
    from relaxation_design.agent.ledger import RoundLedger
    from relaxation_design.agent.models import FormulationMap
except ModuleNotFoundError as error:  # pragma: no cover
    if error.name != "relaxation_design":
        raise
    from llm.client import (  # type: ignore[no-redef]
        resolved_backend_config as _resolved_backend_config,
    )
    from llm.anthropic import AnthropicTransport  # type: ignore[no-redef]
    from llm.openai import ChatCompletionsTransport, ResponsesTransport  # type: ignore[no-redef]
    from agent import SelectionLoop  # type: ignore[no-redef]
    from agent.agents.formulation import (  # type: ignore[no-redef]
        FormulationAgent,
        persist_formulation_cache,
    )
    from agent.agents.selection import (  # type: ignore[no-redef]
        SelectionAgent,
        ProposalAgent,
    )
    from agent.client import (  # type: ignore[no-redef]
        Redactor,
        StructuredReasoningClient,
        resolve_max_attempts,
    )
    from agent.ledger import RoundLedger  # type: ignore[no-redef]
    from agent.models import FormulationMap  # type: ignore[no-redef]


_KNOWN_FAILURE_CODES = frozenset(
    {
        "agent_transport_failure",
        "agent_schema_failure",
        "agent_semantic_failure",
        "agent_blocked_context",
        "agent_artifact_failure",
    }
)


class AgentBridgeFailure(RuntimeError):
    def __init__(self, failure_code: str) -> None:
        if failure_code not in _KNOWN_FAILURE_CODES:
            raise ValueError("unknown agent bridge failure code")
        self.failure_code = failure_code
        super().__init__(failure_code)


def _make_reasoning_client(cfg: Mapping[str, Any], timeout_seconds: float) -> Any:
    backend_cfg = _resolved_backend_config(dict(cfg))
    if backend_cfg.get("_backend") == "openai":
        transport: Any = (ChatCompletionsTransport(backend_cfg) if backend_cfg.get("api") == "chat"
                          else ResponsesTransport(backend_cfg))
    else:
        transport = AnthropicTransport(backend_cfg)
    return StructuredReasoningClient(
        transport=transport,
        cfg=cfg,
        backend_cfg=backend_cfg,
        redactor=Redactor.from_environment(),
        timeout_seconds=timeout_seconds,
        max_attempts=resolve_max_attempts(cfg),
    )


def _state_candidate_records(
    runtime: Any, paper_id: str
) -> Mapping[str, Mapping[str, object]]:
    state = getattr(runtime, "state", None)
    if state is None or not hasattr(state, "instance"):
        return {}
    try:
        candidates = state.instance(paper_id).get("candidates") or {}
    except Exception:
        return {}
    return candidates if isinstance(candidates, Mapping) else {}


class _TrackedRole:
    def __init__(self, owner: "AgentProposer", delegate: Any, method: str) -> None:
        self._owner = owner
        self._delegate = delegate
        self._method = method

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

    def _call(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return getattr(self._delegate, self._method)(*args, **kwargs)
        except Exception as error:  # noqa: BLE001
            self._owner._mark_role_failure(error)
            raise

    def select(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(*args, **kwargs)

    def propose(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(*args, **kwargs)


@dataclass(slots=True)
class _LoopBundle:
    adapter: AutoLRDomainAdapter
    loop: SelectionLoop
    formulation: FormulationMap


class AgentProposer:
    name = "llm"

    def __init__(
        self,
        cfg: Mapping[str, Any],
        runtime: Any,
        *,
        reasoning_client: Any | None = None,
        reasoning_client_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(cfg, Mapping):
            raise TypeError("cfg must be a mapping")
        if (
            runtime is None
            or not hasattr(runtime, "state")
            or not hasattr(runtime, "run_dir")
        ):
            raise TypeError("runtime must provide state and run_dir")
        self.cfg = cfg
        self.runtime = runtime
        self._reasoning_client = reasoning_client
        self._reasoning_client_factory = (
            reasoning_client_factory or _make_reasoning_client
        )
        self._bundles: dict[str, _LoopBundle] = {}
        self._clients: dict[str, Any] = {}
        self._last_role_failure: str | None = None
        self._last_unknown_failure: BaseException | None = None
        self._reported_failure_rounds: set[tuple[str, int]] = set()

    @staticmethod
    def _agent_cfg(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
        stage2 = cfg.get("stage2")
        stage2_map = stage2 if isinstance(stage2, Mapping) else {}
        llm = stage2_map.get("llm")
        return llm if isinstance(llm, Mapping) else {}

    @classmethod
    def _timeout(cls, cfg: Mapping[str, Any]) -> float:
        value = cls._agent_cfg(cfg).get("request_timeout_sec", 120.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise AgentBridgeFailure("agent_artifact_failure")
        return float(value)

    @classmethod
    def _proposal_size(cls, cfg: Mapping[str, Any]) -> int:
        value = cls._agent_cfg(cfg).get("proposal_size", 6)
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise AgentBridgeFailure("agent_artifact_failure")
        return value

    @classmethod
    def _domain_name(cls, cfg: Mapping[str, Any]) -> str:
        value = cls._agent_cfg(cfg).get("domain_name", "autolr_lr")
        return (
            value.strip() if isinstance(value, str) and value.strip() else "autolr_lr"
        )

    @staticmethod
    def _repo_root(cfg: Mapping[str, Any]) -> Path:
        configured = cfg.get("repo_root")
        if isinstance(configured, str) and configured.strip():
            return Path(configured)
        return Path(__file__).resolve().parents[3]

    def _new_bundle(
        self,
        instance: Mapping[str, object],
        evidence: Evidence,
        remaining: int,
    ) -> _LoopBundle:
        paper_id = instance.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id:
            raise AgentBridgeFailure("agent_artifact_failure")
        try:
            counted = FamilySpace.from_instance(dict(instance))
            space = FamilySpace.from_instance(
                dict(instance),
                k_max=majority_family_k_max(len(counted.model_family_ids)),
            )
            adapter_cfg = dict(self.cfg)
            adapter_cfg["run_id"] = paper_id
            adapter = AutoLRDomainAdapter(
                space,
                instance,
                evidence,
                adapter_cfg,
                remaining_evaluations=remaining,
                candidate_records=_state_candidate_records(self.runtime, paper_id),
            )
            domain_name = self._domain_name(self.cfg)
            formulation_root = RoundLedger.root_path(
                self.runtime.run_dir,
                domain_name=domain_name,
                run_id=paper_id,
            )
            client = self._reasoning_client
            if client is None:
                client = self._reasoning_client_factory(
                    self.cfg, self._timeout(self.cfg)
                )
            self._clients[paper_id] = client
            formulation_input, _source_path = build_formulation_input(
                self._repo_root(self.cfg),
                instance,
                adapter.catalog,
                objective_sense=adapter.required_objective_sense(),
            )
            instance_state = self.runtime.state.instance(paper_id)
            formulation = reusable_formulation_map(
                formulation_input,
                instance_state.get("llm_formulation"),
            )
            if formulation is not None:
                persist_formulation_cache(
                    formulation_input,
                    formulation,
                    formulation_root,
                )
            else:
                formulation = FormulationAgent(client=client).analyze(
                    formulation_input,
                    formulation_root,
                )
            ledger = RoundLedger(
                self.runtime.run_dir,
                domain_name=domain_name,
                run_id=paper_id,
            )
            loop = SelectionLoop(
                adapter=adapter,
                selection_agent=_TrackedRole(
                    self, SelectionAgent(client=client), "select"
                ),
                shortlist_agent=_TrackedRole(
                    self, ProposalAgent(client=client), "propose"
                ),
                proposal_size=self._proposal_size(self.cfg),
                ledger=ledger,
                formulation=formulation,
            )
            return _LoopBundle(adapter=adapter, loop=loop, formulation=formulation)
        except AgentBridgeFailure:
            raise
        except Exception as error:  # noqa: BLE001
            del error
            raise AgentBridgeFailure("agent_artifact_failure") from None

    def _bundle(
        self,
        instance: Mapping[str, object],
        evidence: Evidence,
        remaining: int,
    ) -> _LoopBundle:
        paper_id = instance.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id:
            raise AgentBridgeFailure("agent_artifact_failure")
        bundle = self._bundles.get(paper_id)
        if bundle is None:
            bundle = self._new_bundle(instance, evidence, remaining)
            self._bundles[paper_id] = bundle
            return bundle
        try:
            bundle.adapter.instance = dict(instance)
            bundle.adapter.evidence = evidence
            bundle.adapter.set_remaining_evaluations(remaining)
            bundle.adapter._candidate_states = {
                candidate_id: dict(state)
                for candidate_id, state in _state_candidate_records(
                    self.runtime, paper_id
                ).items()
                if isinstance(candidate_id, str) and isinstance(state, Mapping)
            }
        except Exception as error:  # noqa: BLE001
            del error
            raise AgentBridgeFailure("agent_artifact_failure") from None
        return bundle

    def _mark_role_failure(self, error: BaseException) -> None:
        category = getattr(error, "category", None)
        if category == "transport":
            self._last_role_failure = "transport"
        elif category in {"schema", "prompt", "payload"}:
            self._last_role_failure = "schema"
        elif hasattr(error, "codes"):
            self._last_role_failure = "semantic"
        else:
            self._last_role_failure = "unknown"
            self._last_unknown_failure = error

    def _failure_for_bundle(self, bundle: _LoopBundle) -> AgentBridgeFailure | None:
        def mark_round() -> None:
            try:
                record = bundle.loop._latest_record()
                paper_id = bundle.adapter.instance.get("paper_id")
                if record is not None and isinstance(paper_id, str):
                    self._reported_failure_rounds.add((paper_id, record.round_index))
            except Exception:
                return

        if self._last_role_failure == "transport":
            mark_round()
            return AgentBridgeFailure("agent_transport_failure")
        if self._last_role_failure == "semantic":
            mark_round()
            return AgentBridgeFailure("agent_semantic_failure")
        if self._last_role_failure == "schema":
            mark_round()
            return AgentBridgeFailure("agent_schema_failure")
        if self._last_role_failure == "unknown":
            return None
        try:
            record = bundle.loop._latest_record()
            if record is not None and record.failure_path.exists():
                paper_id = bundle.adapter.instance.get("paper_id")
                key = (
                    paper_id if isinstance(paper_id, str) else "",
                    record.round_index,
                )
                if key in self._reported_failure_rounds:
                    return AgentBridgeFailure("agent_blocked_context")
                payload = json.loads(record.failure_path.read_text(encoding="utf-8"))
                category = (
                    payload.get("category") if isinstance(payload, Mapping) else None
                )
                if category == "transport":
                    self._reported_failure_rounds.add(key)
                    return AgentBridgeFailure("agent_transport_failure")
                if category == "schema":
                    self._reported_failure_rounds.add(key)
                    return AgentBridgeFailure("agent_schema_failure")
                if category in {"execution", "unknown"}:
                    self._reported_failure_rounds.add(key)
                    return AgentBridgeFailure("agent_artifact_failure")
        except Exception:
            return AgentBridgeFailure("agent_artifact_failure")
        try:
            context = bundle.adapter.get_context()
            if bundle.loop.ledger.context_is_blocked(
                bundle.loop.ledger.context_sha256(context)
            ):
                return AgentBridgeFailure("agent_blocked_context")
        except Exception:
            return AgentBridgeFailure("agent_artifact_failure")
        return None

    _USAGE_COUNTS = (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "reasoning_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )

    def _drain_llm_usage(self, paper_id: str) -> None:
        client = self._clients.get(paper_id)
        calls = getattr(client, "calls", None)
        if not calls:
            return
        new_calls = [dict(call) for call in calls]
        calls.clear()
        try:
            record = self.runtime.state.instance(paper_id)
        except Exception:  # noqa: BLE001
            return
        usage = record.get("stage2_llm_usage")
        if not isinstance(usage, dict):
            usage = {"calls": []}
        usage["calls"] = [*usage.get("calls", []), *new_calls]
        usage["n_calls"] = len(usage["calls"])
        for key in ("backend", "model"):
            for call in usage["calls"]:
                if key in call:
                    usage.setdefault(key, call[key])
                    break
        for key in self._USAGE_COUNTS:
            counts = [c[key] for c in usage["calls"] if isinstance(c.get(key), int)]
            if counts:
                usage[key] = sum(counts)
        usage["duration_sec"] = round(
            sum(float(c.get("duration_sec", 0.0)) for c in usage["calls"]), 3
        )
        record["stage2_llm_usage"] = usage

    def propose(
        self,
        instance: dict[str, Any],
        evidence: Evidence,
        remaining: int = 1,
    ) -> Any | None:
        paper_id = instance.get("paper_id")
        self._last_role_failure = None
        self._last_unknown_failure = None
        try:
            bundle = self._bundle(instance, evidence, remaining)
            prepared = bundle.loop.propose()
        except AgentBridgeFailure:
            raise
        except Exception:  # noqa: BLE001
            raise AgentBridgeFailure("agent_artifact_failure") from None
        finally:
            if isinstance(paper_id, str) and paper_id:
                self._drain_llm_usage(paper_id)
        if prepared is None:
            if (
                self._last_role_failure == "unknown"
                and self._last_unknown_failure is not None
            ):
                raise AgentBridgeFailure("agent_artifact_failure") from None
            failure = self._failure_for_bundle(bundle)
            if failure is not None:
                raise failure
            return None
        try:
            selection = prepared.selection
            semantic_ids = tuple(prepared.semantic_feature_ids)
            if not semantic_ids:
                raise ValueError("prepared selection carries no relaxed families")
            indices = bundle.adapter.catalog.indices_for(semantic_ids)
            if tuple(indices) != tuple(prepared.indices):
                raise ValueError("prepared indices do not match the selected families")
            from ..search.base import Proposal

            return Proposal(
                indices=tuple(indices),
                families=list(semantic_ids),
                reasoning=selection.reason,
                analysis=selection.reason,
                source=self.name,
                extra={
                    "selection_id": selection.selection_id,
                    "candidate_id": selection.candidate_id,
                    "shortlist": [
                        item.candidate_id for item in selection.shortlist
                    ],
                },
            )
        except AgentBridgeFailure:
            raise
        except Exception as error:  # noqa: BLE001
            del error
            raise AgentBridgeFailure("agent_artifact_failure") from None

    @staticmethod
    def _observation_id(evidence: Evidence, entry: EvidenceEntry) -> str:
        visible = visible_entries(evidence)
        try:
            position = next(
                index for index, item in enumerate(visible, start=1) if item is entry
            )
        except StopIteration:
            position = len(visible)
        return f"obs-{position:03d}"

    def observe(
        self,
        instance: dict[str, Any],
        evidence: Evidence,
        entry: EvidenceEntry,
        proposal: Any,
        round_index: int,
    ) -> None:
        paper_id = instance.get("paper_id")
        if not isinstance(paper_id, str) or not isinstance(entry, EvidenceEntry):
            return
        del proposal, round_index
        try:
            existing = self._bundles.get(paper_id)
            remaining = existing.adapter.remaining_evaluations if existing else 1
            bundle = self._bundle(instance, evidence, max(1, remaining))
            candidate_state = _state_candidate_records(self.runtime, paper_id).get(
                entry.candidate_id
            )
            observation = project_observation(
                entry,
                bundle.adapter.catalog,
                candidate_state,
                observation_id=self._observation_id(evidence, entry),
            )
            catalogue_id = bundle.adapter.get_catalogue().candidate_id_for_indices(
                entry.indices
            )
            if catalogue_id is not None and observation.candidate_id != catalogue_id:
                observation = observation.model_copy(
                    update={"candidate_id": catalogue_id}
                )
            bundle.loop.observe(observation)
        except Exception:
            return


__all__ = ["AgentBridgeFailure", "AgentProposer"]
