"""Run-level stop conditions, checked before every model or skill call.

Budgets end a run that is costing too much; guardrails end a run that is
misbehaving; cancellation ends a run because a human said stop.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class GuardrailConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_total_tokens: int = Field(400_000, ge=1, description="Input + output tokens per run.")
    max_invalid_tool_calls: int = Field(6, ge=1, description="Malformed or unknown-id tool calls per run.")
    min_plan_confidence: float = Field(
        0.6, ge=0.0, le=1.0, description="Plans the planner rates below this need human approval."
    )
    require_plan_approval: bool = Field(False, description="Supervised mode: every plan needs approval.")


class RecoveryConfig(BaseModel):
    """Knobs for the recovery policy table (see recovery.py)."""

    model_config = ConfigDict(extra="forbid")

    grasp_offsets: list[tuple[float, float]] = Field(
        default_factory=lambda: [(0.01, 0.0), (-0.01, 0.0), (0.0, 0.01)],
        description="Offsets tried, in order, after a slipped grasp.",
    )
    max_grasp_retries: int = Field(2, ge=0)
    max_unreachable_per_step: int = Field(2, ge=1)
    loop_threshold: int = Field(
        3, ge=2, description="Identical failing calls in one step that count as a loop."
    )


class BudgetExceeded(Exception):
    """A cost or time budget ran out."""


class GuardrailTripped(Exception):
    """The run is misbehaving and must stop."""


class Cancelled(Exception):
    """A human asked the run to stop."""
