from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, TypeVar

from .models import (
    CoreModel,
    PastExperiment,
    PreparedSelection,
    RelaxationSelection,
    ResearchContext,
    SearchProgress,
    UnseenCandidate,
)


ResponseT = TypeVar("ResponseT", bound=CoreModel)


class DomainAdapter(Protocol):
    def get_context(self) -> ResearchContext: ...

    def get_unseen_candidates(self) -> tuple[UnseenCandidate, ...]: ...

    def preview(self, feature_ids: Sequence[str]) -> UnseenCandidate | None: ...

    def get_memory(self) -> tuple[PastExperiment, ...]: ...

    def get_search_progress(self) -> SearchProgress | None: ...

    def prepare_selection(
        self, selection: RelaxationSelection
    ) -> PreparedSelection: ...


class ReasoningClient(Protocol):
    def request(
        self,
        *,
        phase: str,
        prompt_name: str,
        payload: CoreModel,
        response_model: type[ResponseT],
        artifact_dir: Path,
        repair_feedback: tuple[str, ...] = (),
    ) -> ResponseT: ...


__all__ = ["DomainAdapter", "ReasoningClient", "ResponseT"]
