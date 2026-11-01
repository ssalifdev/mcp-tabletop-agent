"""Shared plumbing for one run: budgets, logging and the two ways out to the world.

Every LLM call and every skill call goes through Runtime, so counting, tracing
and budget enforcement happen in exactly one place.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tabletop.agent.approval import Approver, DenyAll
from tabletop.agent.guardrails import (
    BudgetExceeded,
    Cancelled,
    GuardrailConfig,
    GuardrailTripped,
    RecoveryConfig,
)
from tabletop.agent.llm import LLMClient, LLMResponse
from tabletop.agent.state import Event, RunState
from tabletop.core.types import ErrorCode, Scene, ToolResult
from tabletop.skills import Skills

if TYPE_CHECKING:
    from tabletop.agent.vision import VisionChecker

INVALID_CODES = frozenset({ErrorCode.INVALID_ARGS, ErrorCode.UNKNOWN_OBJECT})

__all__ = ["AgentConfig", "BudgetExceeded", "Cancelled", "EventHook", "GuardrailTripped", "Runtime"]


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_llm_calls: int = Field(60, ge=1, description="Hard cap on model calls per run.")
    max_wall_s: float = Field(600.0, gt=0, description="Hard cap on wall-clock time per run.")
    max_step_attempts: int = Field(3, ge=1, description="Verify-and-retry rounds per step.")
    max_tool_calls_per_attempt: int = Field(12, ge=1, description="Model turns per step attempt.")
    max_replans: int = Field(2, ge=0)
    max_planner_retries: int = Field(2, ge=0, description="Re-prompts for an invalid or missing plan.")
    guardrails: GuardrailConfig = Field(default_factory=GuardrailConfig)
    recovery: RecoveryConfig = Field(default_factory=RecoveryConfig)
    vision: Literal["off", "warn", "escalate"] = Field(
        "off", description="Camera cross-check after the goal is verified, and what a disagreement does."
    )


EventHook = Callable[[RunState, Event], None]


class Runtime:
    def __init__(
        self,
        llm: LLMClient,
        skills: Skills,
        state: RunState,
        config: AgentConfig,
        on_event: EventHook | None = None,
        approver: Approver | None = None,
        cancel: threading.Event | None = None,
        vision: VisionChecker | None = None,
        frames_dir: Path | None = None,
    ) -> None:
        self.llm = llm
        self.skills = skills
        self.state = state
        self.config = config
        self.on_event = on_event
        self.approver: Approver = approver or DenyAll()
        self.cancel = cancel or threading.Event()
        self.vision = vision
        self.frames_dir = frames_dir
        self._deadline = time.monotonic() + config.max_wall_s

    # ------------------------------------------------------------- logging
    def log(self, kind: str, **data: Any) -> None:
        self.state.log(kind, **data)
        if self.on_event is not None:
            self.on_event(self.state, self.state.events[-1])

    # -------------------------------------------------------------- budget
    def check_budget(self) -> None:
        """Called before every model and skill call."""
        if self.cancel.is_set():
            raise Cancelled("stopped by a human")
        c, g = self.state.counters, self.config.guardrails
        if c.llm_calls >= self.config.max_llm_calls:
            raise BudgetExceeded(f"used all {self.config.max_llm_calls} model calls")
        if c.input_tokens + c.output_tokens >= g.max_total_tokens:
            raise BudgetExceeded(f"used {c.input_tokens + c.output_tokens} of {g.max_total_tokens} tokens")
        if time.monotonic() > self._deadline:
            raise BudgetExceeded(f"ran past the {self.config.max_wall_s:.0f}s time limit")
        if c.invalid_tool_calls >= g.max_invalid_tool_calls:
            raise GuardrailTripped(
                f"{c.invalid_tool_calls} invalid tool calls; the model is not tracking the scene"
            )

    # --------------------------------------------------------------- calls
    def call_llm(
        self, role: str, system: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        self.check_budget()
        start = time.perf_counter()
        resp = self.llm.complete(system, messages, tools)
        self.state.counters.add_usage(resp.usage)
        self.log(
            "llm_call",
            role=role,
            model=resp.model,
            stop_reason=resp.stop_reason,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_s=round(time.perf_counter() - start, 3),
            tool_calls=[{"name": c.name, "input": c.input} for c in resp.tool_calls],
            text=resp.text[:500],
        )
        return resp

    def call_skill(self, name: str, args: dict[str, Any]) -> ToolResult:
        self.check_budget()
        start = time.perf_counter()
        result = self.skills.call(name, args)
        c = self.state.counters
        c.tool_calls += 1
        if result.error_code in INVALID_CODES:
            c.invalid_tool_calls += 1
        self.log(
            "tool_call",
            name=name,
            args=args,
            ok=result.ok,
            error_code=result.error_code,
            message=result.message,
            latency_s=round(time.perf_counter() - start, 3),
        )
        if name != "get_scene":
            self.state.scene = self.skills.backend.observe()
        return result

    def observe(self) -> Scene:
        scene = self.skills.backend.observe()
        self.state.scene = scene
        return scene
