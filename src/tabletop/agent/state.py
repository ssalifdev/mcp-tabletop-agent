"""Everything a run knows, in one serialisable object.

RunState is saved after every step, so a run can be paused, inspected and
resumed from the first unfinished step (see loop.resume).
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tabletop.agent.llm import Usage
from tabletop.core.types import Scene

StepStatus = Literal["pending", "running", "done", "failed"]
RunStatus = Literal[
    "running",
    "succeeded",
    "needs_clarification",
    "refused",
    "escalated",
    "declined",
    "cancelled",
    "failed",
    "budget_exceeded",
]
TERMINAL: frozenset[str] = frozenset(
    {
        "succeeded",
        "needs_clarification",
        "refused",
        "escalated",
        "declined",
        "cancelled",
        "failed",
        "budget_exceeded",
    }
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Step(_Model):
    index: int
    description: str
    goal: list[str] = Field(description="Predicates that must hold when the step is done.")
    status: StepStatus = "pending"
    attempts: int = 0
    note: str = ""


class Plan(_Model):
    version: int = 1
    goal: list[str] = Field(description="Predicates that define success for the whole instruction.")
    steps: list[Step]
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="The planner's own confidence.")

    def next_step(self) -> Step | None:
        return next((s for s in self.steps if s.status != "done"), None)


class Event(_Model):
    t: float = Field(default_factory=time.time)
    kind: str
    data: dict[str, Any] = Field(default_factory=dict)


class Counters(_Model):
    llm_calls: int = 0
    tool_calls: int = 0
    invalid_tool_calls: int = 0
    replans: int = 0
    auto_retries: int = 0
    approvals_requested: int = 0
    approvals_granted: int = 0
    vision_checks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add_usage(self, usage: Usage) -> None:
        self.llm_calls += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens


class RunState(_Model):
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    instruction: str
    status: RunStatus = "running"
    outcome: str = ""
    question: str | None = None  # set when the agent needs the user to clarify
    route: Literal["agent", "fast_path"] = "agent"
    prompt_version: str = ""
    model: str = ""
    plan: Plan | None = None
    scene: Scene | None = None  # last observed world (the world model)
    counters: Counters = Field(default_factory=Counters)
    declined_approvals: list[str] = Field(
        default_factory=list, description="'zone:action' keys a human said no to."
    )
    events: list[Event] = Field(default_factory=list)
    started_at: float = Field(default_factory=time.time)
    finished_at: float | None = None
    meta: dict[str, Any] = Field(
        default_factory=dict, description="How to rebuild the world (backend, scene, faults) for replay."
    )

    def log(self, kind: str, **data: Any) -> None:
        self.events.append(Event(kind=kind, data=data))

    def finish(self, status: RunStatus, outcome: str = "") -> RunState:
        self.status = status
        self.outcome = outcome
        self.finished_at = time.time()
        self.log("run_finished", status=status, outcome=outcome)
        return self

    @property
    def done(self) -> bool:
        return self.status in TERMINAL

    @property
    def elapsed(self) -> float:
        return (self.finished_at or time.time()) - self.started_at

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> RunState:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
