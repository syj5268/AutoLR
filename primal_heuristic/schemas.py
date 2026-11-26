from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

FailureKind = Literal[
    "json_contract",
    "julia_parse",
    "julia_include",
    "runtime_exception",
    "timeout",
    "invalid_return_schema",
    "missing_variables",
    "unknown_variables",
    "non_finite_value",
    "domain_violation",
    "bound_violation",
    "semantic_infeasibility",
    "objective_evaluation_failure",
    "forbidden_operation",
    "lr_independent",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProgramPayload(_StrictModel):
    strategy_summary: str
    code: str = Field(
        description="the complete source of both functions, "
                    "generated_primal_recovery and generated_primal_improvement "
                    "(no markdown fences)")


class ProgramResponse(_StrictModel):
    schema_version: str
    status: Literal["success"]
    payload: ProgramPayload


class StrategyItem(_StrictModel):
    name: str
    summary: str = Field(
        description="a few sentences: how recovery and improvement work and "
                    "which inputs they use")


class StrategyPlanPayload(_StrictModel):
    strategies: list[StrategyItem]


class StrategyPlanResponse(_StrictModel):
    schema_version: str
    status: Literal["success"]
    payload: StrategyPlanPayload


@lru_cache(maxsize=None)
def strategy_plan_response(n: int) -> type[StrategyPlanResponse]:
    class _Plan(StrategyPlanResponse):
        @model_validator(mode="after")
        def _check(self):
            items = self.payload.strategies
            if len(items) != n:
                raise ValueError(f"expected exactly {n} strategies, got {len(items)}")
            names = [s.name.strip().lower() for s in items]
            if any(not name for name in names):
                raise ValueError("every strategy needs a non-empty name")
            if any(not s.summary.strip() for s in items):
                raise ValueError("every strategy needs a non-empty summary")
            if len(set(names)) != len(names):
                raise ValueError("strategy names must be distinct")
            return self

    _Plan.__name__ = _Plan.__qualname__ = "StrategyPlanResponse"
    return _Plan


class FailurePacket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int
    status: Literal["failed"] = "failed"
    failure_kind: FailureKind
    phase: str
    iteration: Optional[int] = None
    exit_code: Optional[int] = None
    exception_type: Optional[str] = None
    message: str = ""
    stacktrace: str = ""
    candidate_diagnostics: dict[str, Any] = Field(default_factory=dict)
    validation: Optional[dict[str, Any]] = None
    runtime_sec: Optional[float] = None
    stdout_tail: str = ""
    stderr_tail: str = ""
