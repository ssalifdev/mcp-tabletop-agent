"""Deterministic error recovery: one policy per error code.

The model sees every failure, but the harness handles the ones with a known,
safe answer itself, so recovery never depends on the model choosing well and
costs no model calls:

    error code          policy
    ------------------  ---------------------------------------------------------
    GRASP_FAILED        retry automatically with small grasp offsets
    INTERNAL            retry once
    APPROVAL_REQUIRED   ask the human approver; on yes, grant and retry once
    UNSTABLE            attach a fresh scene (the object may have fallen)
    FORBIDDEN_ZONE      escalate immediately; never let the model retry
    UNREACHABLE         report; escalate after N in one step
    anything else       report to the model

On top of the table: the same failing call repeated N times in one step is a
loop, and the step is escalated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from tabletop.agent.approval import ApprovalRequest
from tabletop.agent.runtime import Runtime
from tabletop.agent.state import Step
from tabletop.core.types import ErrorCode, Scene, ToolResult


class Policy(StrEnum):
    REPORT = "report"
    REPORT_WITH_SCENE = "report_with_scene"
    RETRY_GRASP = "retry_grasp"
    RETRY_ONCE = "retry_once"
    ASK_APPROVAL = "ask_approval"
    ESCALATE = "escalate"
    ESCALATE_AFTER_REPEATS = "escalate_after_repeats"


POLICY: dict[ErrorCode, Policy] = {
    ErrorCode.GRASP_FAILED: Policy.RETRY_GRASP,
    ErrorCode.INTERNAL: Policy.RETRY_ONCE,
    ErrorCode.APPROVAL_REQUIRED: Policy.ASK_APPROVAL,
    ErrorCode.UNSTABLE: Policy.REPORT_WITH_SCENE,
    ErrorCode.FORBIDDEN_ZONE: Policy.ESCALATE,
    ErrorCode.UNREACHABLE: Policy.ESCALATE_AFTER_REPEATS,
}


@dataclass
class Outcome:
    result: ToolResult
    scene: Scene | None = None  # attach to the tool result shown to the model
    escalate: str | None = None  # the step must stop and a human take over


class Recovery:
    """Wraps skill calls for one step with the policy table above."""

    def __init__(self, rt: Runtime, step: Step) -> None:
        self.rt = rt
        self.step = step
        self.cfg = rt.config.recovery
        self._failures: dict[str, int] = {}
        self._unreachable = 0

    def call(self, name: str, args: dict[str, Any]) -> Outcome:
        result = self.rt.call_skill(name, args)
        if result.ok or result.error_code is None:
            return Outcome(result)

        policy = POLICY.get(result.error_code, Policy.REPORT)
        out = Outcome(result)
        if policy is Policy.RETRY_GRASP:
            out.result = self._retry_grasp(name, args, result)
        elif policy is Policy.RETRY_ONCE:
            self.rt.log("auto_retry", tool=name, reason=result.error_code)
            out.result = self.rt.call_skill(name, args)
        elif policy is Policy.ASK_APPROVAL:
            out.result = self._ask_approval(name, args, result)
        elif policy is Policy.REPORT_WITH_SCENE:
            out.scene = self.rt.observe()
        elif policy is Policy.ESCALATE:
            out.escalate = f"{result.error_code}: {result.message}; the harness never retries this"
        elif policy is Policy.ESCALATE_AFTER_REPEATS:
            self._unreachable += 1
            if self._unreachable >= self.cfg.max_unreachable_per_step:
                out.escalate = f"{self._unreachable} unreachable targets in one step; last: {result.message}"

        if not out.result.ok and out.escalate is None:
            out.escalate = self._loop_check(name, args, out.result)
        if out.escalate:
            self.rt.log("escalate", step=self.step.index, reason=out.escalate, by="harness")
        return out

    # ----------------------------------------------------------- policies
    def _retry_grasp(self, name: str, args: dict[str, Any], first: ToolResult) -> ToolResult:
        result = first
        offsets = self.cfg.grasp_offsets[: self.cfg.max_grasp_retries]
        for i, (dx, dy) in enumerate(offsets, 1):
            self.rt.state.counters.auto_retries += 1
            self.rt.log("auto_retry", tool=name, reason="GRASP_FAILED", attempt=i, offset=[dx, dy])
            result = self.rt.call_skill(name, {**args, "grasp_offset": {"x": dx, "y": dy}})
            if result.ok:
                result.message += f" (recovered automatically after {i} grasp retr{'y' if i == 1 else 'ies'})"
                result.data["auto_retries"] = i
                return result
            if result.error_code != ErrorCode.GRASP_FAILED:
                return result
        result.message += f" (still slipping after {len(offsets)} automatic retries with offsets)"
        result.data["auto_retries"] = len(offsets)
        return result

    def _ask_approval(self, name: str, args: dict[str, Any], result: ToolResult) -> ToolResult:
        zone, action = result.data.get("zone"), result.data.get("action")
        state = self.rt.state
        key = f"{zone}:{action}"
        if key in state.declined_approvals:
            result.message += (
                ". A human already declined this; do not ask again, find another way or escalate."
            )
            return result

        req = ApprovalRequest(
            kind="zone_action",
            reason=result.message,
            instruction=state.instruction,
            zone=zone,
            action=action,
            tool=name,
            args=args,
            step=self.step.description,
        )
        state.counters.approvals_requested += 1
        decision = self.rt.approver.request(req)
        self.rt.log("approval", request="zone_action", zone=zone, action=action, **decision.model_dump())
        if not decision.approved:
            state.declined_approvals.append(key)
            result.message = f"A human declined {action} in {zone} ({decision.note}). Do not retry it."
            return result

        state.counters.approvals_granted += 1
        self.rt.skills.approvals.grant(zone, action)  # type: ignore[arg-type]
        return self.rt.call_skill(name, args)

    def _loop_check(self, name: str, args: dict[str, Any], result: ToolResult) -> str | None:
        sig = f"{name}:{json.dumps(args, sort_keys=True)}:{result.error_code}"
        self._failures[sig] = self._failures.get(sig, 0) + 1
        if self._failures[sig] >= self.cfg.loop_threshold:
            return (
                f"stuck in a loop: {name}({args}) failed with {result.error_code} {self._failures[sig]} times"
            )
        return None
