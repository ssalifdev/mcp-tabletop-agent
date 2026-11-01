"""Runs one plan step: a tool loop with the model, then verification against the scene.

The model saying "done" is a claim. The step is done only when its goal
predicates hold in a fresh observation. A failed check goes back to the model
as feedback, up to `max_step_attempts` rounds.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import ValidationError

from tabletop.agent.recovery import Recovery
from tabletop.agent.runtime import Runtime
from tabletop.agent.state import Plan, Step
from tabletop.agent.tools import (
    EXECUTOR_TOOLS,
    Escalate,
    harness_result,
    load_prompt,
    scene_json,
    tool_result_block,
)
from tabletop.agent.verifier import verify
from tabletop.skills.schemas import TOOL_SPECS

StepResult = Literal["done", "failed", "escalated"]


def _step_brief(plan: Plan, step: Step) -> str:
    lines = []
    for s in plan.steps:
        marker = "->" if s.index == step.index else ("ok" if s.status == "done" else "  ")
        lines.append(f"{marker} {s.index + 1}. {s.description}")
    return "\n".join(lines)


def run_step(rt: Runtime, plan: Plan, step: Step) -> tuple[StepResult, str]:
    scene = rt.observe()
    if verify(scene, step.goal).ok:
        rt.log("step_verified", step=step.index, already_true=True)
        return "done", "already true"

    system = load_prompt("executor")
    recovery = Recovery(rt, step)
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"Overall instruction: {rt.state.instruction}\n\nPlan:\n{_step_brief(plan, step)}\n\n"
                f"Current step: {step.description}\nStep goal (checked after you finish): "
                f"{json.dumps(step.goal)}\n\nCurrent scene:\n{scene_json(scene)}"
            ),
        }
    ]
    feedback = ""
    for attempt in range(1, rt.config.max_step_attempts + 1):
        step.attempts += 1
        rt.log("step_attempt", step=step.index, attempt=attempt)
        claimed = False
        for _ in range(rt.config.max_tool_calls_per_attempt):
            resp = rt.call_llm("executor", system, messages, EXECUTOR_TOOLS)
            messages.append({"role": "assistant", "content": resp.content})
            results: list[dict[str, Any]] = []
            complete_id: str | None = None
            for c in resp.tool_calls:
                if c.name == "step_complete":
                    complete_id = c.id
                elif c.name == "escalate":
                    try:
                        reason = Escalate.model_validate(c.input).reason
                    except ValidationError:
                        reason = "the executor escalated without a reason"
                    rt.log("escalate", step=step.index, reason=reason)
                    return "escalated", reason
                elif c.name in TOOL_SPECS:
                    out = recovery.call(c.name, c.input)
                    obs = out.scene
                    if c.name == "get_scene" and out.result.ok:
                        obs = rt.observe()
                    results.append(tool_result_block(c.id, out.result, obs))
                    if out.escalate:
                        # The harness, not the model, decided this step must stop.
                        return "escalated", out.escalate
                else:
                    rt.state.counters.invalid_tool_calls += 1
                    results.append(harness_result(c.id, f"unknown tool {c.name!r}", True))

            if complete_id is None and resp.tool_calls:
                messages.append({"role": "user", "content": results})
                continue

            # The model claims the step is done (step_complete, or it simply stopped calling tools).
            claimed = True
            scene = rt.observe()
            verdict = verify(scene, step.goal)
            rt.log("step_verified", step=step.index, ok=verdict.ok, failed=verdict.failed)
            if verdict.ok:
                return "done", resp.text or "step goal verified"
            feedback = (
                f"Verification failed, the step is not done: {verdict.describe()}.\n"
                f"Current scene:\n{scene_json(scene)}\nContinue working on this step."
            )
            if complete_id is not None:
                results.append(harness_result(complete_id, feedback, True))
            else:
                results.append({"type": "text", "text": feedback})
            messages.append({"role": "user", "content": results})
            break

        if not claimed:
            # Ran out of turns for this attempt without a claim: check anyway, then nudge.
            scene = rt.observe()
            verdict = verify(scene, step.goal)
            rt.log("step_verified", step=step.index, ok=verdict.ok, failed=verdict.failed, turn_limit=True)
            if verdict.ok:
                return "done", "step goal verified"
            feedback = f"Turn limit for this attempt reached; {verdict.describe()}."
            messages[-1]["content"].append(
                {"type": "text", "text": feedback + " Finish the step or escalate."}
            )

    return "failed", feedback or "step goal not reached"
