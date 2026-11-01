"""Instruction -> plan (or a clarifying question, or a refusal).

The plan is validated before anything moves: schema, step count, predicate
syntax, and that every id exists. Invalid plans go back to the model with the
errors, a bounded number of times.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from tabletop.agent.runtime import Runtime
from tabletop.agent.state import Plan, Step
from tabletop.agent.tools import (
    PLANNER_TOOL_NAMES,
    PLANNER_TOOLS,
    AskUser,
    PlanSubmission,
    Refuse,
    harness_result,
    load_prompt,
    scene_json,
)
from tabletop.agent.verifier import predicate_errors, verify
from tabletop.core.types import Scene


@dataclass
class PlanOutcome:
    kind: Literal["plan", "ask", "refuse", "failed"]
    plan: Plan | None = None
    text: str = ""


def _brief(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def make_plan(rt: Runtime, scene: Scene, context: str | None = None, version: int = 1) -> PlanOutcome:
    system = load_prompt("planner")
    first = f"Instruction: {rt.state.instruction}\n\nCurrent scene:\n{scene_json(scene)}"
    if context:
        first += f"\n\nRe-planning. What happened so far:\n{context}"
    messages: list[dict[str, Any]] = [{"role": "user", "content": first}]
    warned_trivial = False

    for _ in range(rt.config.max_planner_retries + 1):
        resp = rt.call_llm("planner", system, messages, PLANNER_TOOLS)
        messages.append({"role": "assistant", "content": resp.content})
        calls = resp.tool_calls
        chosen = next((c for c in calls if c.name in PLANNER_TOOL_NAMES), None)
        if chosen is None:
            note = "Respond by calling exactly one tool: submit_plan, ask_user or refuse."
            results: list[dict[str, Any]] = [harness_result(c.id, note, True) for c in calls]
            messages.append({"role": "user", "content": [*results, {"type": "text", "text": note}]})
            continue

        others = [
            harness_result(c.id, "Ignored: call only one tool.", True) for c in calls if c is not chosen
        ]
        try:
            if chosen.name == "ask_user":
                q = AskUser.model_validate(chosen.input)
                return PlanOutcome("ask", text=q.question)
            if chosen.name == "refuse":
                r = Refuse.model_validate(chosen.input)
                return PlanOutcome("refuse", text=r.reason)
            sub = PlanSubmission.model_validate(chosen.input)
        except ValidationError as e:
            errors = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
        else:
            errors = predicate_errors(scene, [*sub.goal, *(g for s in sub.steps for g in s.goal)])
            if not errors and not warned_trivial and verify(scene, sub.goal).ok:
                # A goal that already holds lets a run "succeed" without moving anything.
                # Push back once; a deliberate resubmission is accepted.
                warned_trivial = True
                errors = [
                    f"the goal {sub.goal} already holds in the current scene, so this plan would succeed "
                    "without doing anything. If the instruction asks for a change, write goal predicates "
                    "that are false now (e.g. in_region(x, left) for 'move x to the left'). If nothing "
                    "needs to change, resubmit the same plan."
                ]
            if not errors:
                plan = Plan(
                    version=version,
                    goal=sub.goal,
                    steps=[
                        Step(index=i, description=s.description, goal=s.goal) for i, s in enumerate(sub.steps)
                    ],
                    confidence=sub.confidence,
                )
                rt.log(
                    "plan",
                    version=version,
                    goal=plan.goal,
                    steps=[s.description for s in plan.steps],
                    confidence=plan.confidence,
                )
                return PlanOutcome("plan", plan=plan)

        rt.log("plan_rejected", errors=errors)
        feedback = "The plan was rejected:\n- " + "\n- ".join(errors) + "\nFix it and call submit_plan again."
        messages.append(
            {"role": "user", "content": [*others, harness_result(chosen.id, _brief(feedback, 2000), True)]}
        )

    return PlanOutcome("failed", text="the planner did not produce a valid plan")
