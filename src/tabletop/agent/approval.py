"""Human-in-the-loop approval.

The harness asks an Approver before risky actions:
  * zone_action - a skill hit a restricted zone (APPROVAL_REQUIRED from the skill layer)
  * plan        - the planner's own confidence is low, or the run is in supervised mode

Only an approval granted here unlocks a restricted zone (via the skill layer's
ApprovalLedger); the model has no way to grant itself one. The default for
unattended runs is DenyAll: when nobody is there to ask, the answer is no.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["zone_action", "plan"]
    reason: str
    instruction: str
    zone: str | None = None
    action: str | None = None
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    step: str | None = None
    plan: list[str] = Field(default_factory=list)


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool
    note: str = ""
    approver: str = ""


class Approver(Protocol):
    def request(self, req: ApprovalRequest) -> ApprovalDecision: ...


class AutoApprover:
    """Approves everything. For demos and evals of the happy path only."""

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(approved=True, note="auto-approved", approver="auto")


class DenyAll:
    """Declines everything. The safe default when no human is attached."""

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(approved=False, note="no human available to approve", approver="deny_all")


class ScriptedApprover:
    """Replays fixed decisions and records every request (for tests and evals)."""

    def __init__(self, decisions: list[bool]) -> None:
        self._decisions = list(decisions)
        self.requests: list[ApprovalRequest] = []

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(req)
        approved = self._decisions.pop(0) if self._decisions else False
        return ApprovalDecision(approved=approved, note="scripted", approver="scripted")


class ConsoleApprover:
    """Asks on the terminal. Anything but an explicit yes is a no."""

    def __init__(
        self,
        ask: Callable[[str], str] = input,
        say: Callable[[str], None] = print,
    ) -> None:
        self._ask = ask
        self._say = say

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        self._say(f"\n!! APPROVAL NEEDED ({req.kind}): {req.reason}")
        if req.step:
            self._say(f"   step: {req.step}")
        if req.tool:
            self._say(f"   action: {req.tool}({req.args})")
        for i, s in enumerate(req.plan, 1):
            self._say(f"   {i}. {s}")
        try:
            answer = self._ask("   approve? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        approved = answer in ("y", "yes")
        return ApprovalDecision(approved=approved, note=answer or "no answer", approver="console")
