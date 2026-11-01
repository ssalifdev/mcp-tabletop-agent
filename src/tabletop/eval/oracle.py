"""A scripted, rule-based stand-in for the LLM.

It plans from the task's reference solution and executes with a fixed policy
(pick, place, report; re-pick after a slip or a fall; escalate otherwise).
It costs nothing and is deterministic, so CI can run the whole eval pipeline
through the real harness on every change. It is also a baseline row in the
results table: what a non-learning script achieves with the same harness.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from tabletop.agent.llm import LLMResponse, call, reply, say
from tabletop.eval.tasks import Task
from tabletop.sim.geometry import DEFAULT_REGIONS

_STEP = re.compile(r"Current step: \[(\d+)\]")
_RETRYABLE = {"GRASP_FAILED", "UNSTABLE"}
MAX_FAILURES = 4


def _target_name(target: Any) -> str:
    if isinstance(target, dict):
        return f"({target['x']}, {target['y']})"
    return str(target)


def step_goal(obj: str, target: Any) -> list[str]:
    if target == "home":
        return ["at_home()"]
    if target == "hold":
        return [f"held({obj})"]
    if isinstance(target, dict):
        return [f"at({obj}, {target['x']}, {target['y']})"]
    if target in DEFAULT_REGIONS:
        return [f"in_region({obj}, {target})"]
    if str(target).endswith("_bowl"):
        return [f"in({obj}, {target})"]
    return [f"on({obj}, {target})"]


class OracleLLM:
    model = "oracle"

    def __init__(self, task: Task) -> None:
        self.task = task
        self.steps: list[tuple[str, Any]] = [(str(o), t) for o, t in task.oracle.get("plan", [])]

    def complete(
        self, system: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        names = {t["name"] for t in tools}
        if "submit_plan" in names:
            return self._plan(messages)
        return self._act(messages)

    # ------------------------------------------------------------- planner
    def _plan(self, messages: Sequence[dict[str, Any]]) -> LLMResponse:
        o = self.task.oracle
        if "ask" in o:
            return reply(call("ask_user", question=o["ask"]))
        if "refuse" in o:
            return reply(call("refuse", reason=o["refuse"]))
        steps = [
            {"description": f"[{i}] {obj} -> {_target_name(t)}", "goal": step_goal(obj, t)}
            for i, (obj, t) in enumerate(self.steps)
        ]
        # Resubmitting the same plan after an "already holds" pushback is deliberate, so this is stateless.
        goal = self.task.goal or [g for s in steps for g in s["goal"]]
        return reply(call("submit_plan", goal=goal, steps=steps, confidence=0.9))

    # ------------------------------------------------------------ executor
    def _act(self, messages: Sequence[dict[str, Any]]) -> LLMResponse:
        m = _STEP.search(str(messages[0]["content"]))
        if m is None:
            return reply(call("escalate", reason="oracle could not identify the step"))
        obj, target = self.steps[int(m.group(1))]

        last_call, result = self._last_exchange(messages)
        failures = sum(
            1
            for msg in messages
            if msg["role"] == "user" and isinstance(msg["content"], list)
            for b in msg["content"]
            if isinstance(b, dict) and b.get("is_error")
        )
        if failures > MAX_FAILURES:
            return reply(call("escalate", reason=f"{failures} failures in this step"))
        if last_call is None or last_call == "step_complete" or result is None:
            return self._start(obj, target)
        if not result.get("ok"):
            code = result.get("error_code")
            if code in _RETRYABLE:
                return self._start(obj, target)
            return reply(call("escalate", reason=f"{code}: {result.get('message', '')}"))
        if last_call == "pick" and target != "hold":
            if isinstance(target, dict):
                return reply(call("place", position={"x": target["x"], "y": target["y"]}))
            return reply(call("place", target=target))
        return reply(say("Done."), call("step_complete", summary=f"{obj} -> {_target_name(target)}"))

    @staticmethod
    def _start(obj: str, target: Any) -> LLMResponse:
        if target == "home":
            return reply(call("go_home"))
        return reply(call("pick", object_id=obj))

    @staticmethod
    def _last_exchange(messages: Sequence[dict[str, Any]]) -> tuple[str | None, dict[str, Any] | None]:
        """The last tool the oracle called and the parsed result it got back."""
        if len(messages) < 3 or messages[-2]["role"] != "assistant":
            return None, None
        uses = [b for b in messages[-2]["content"] if b.get("type") == "tool_use"]
        if not uses:
            return None, None
        use = uses[-1]
        content = messages[-1]["content"]
        if not isinstance(content, list):
            return use["name"], None
        for b in content:
            if isinstance(b, dict) and b.get("tool_use_id") == use["id"]:
                try:
                    return use["name"], json.loads(b["content"])
                except (ValueError, TypeError):
                    return use["name"], None  # harness feedback text (e.g. verification failed)
        return use["name"], None
