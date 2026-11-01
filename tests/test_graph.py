"""The LangGraph engine must behave exactly like the hand-written loop."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from tabletop.agent.approval import ScriptedApprover
from tabletop.agent.graph import GraphAgent
from tabletop.agent.llm import LLMResponse, ScriptedLLM, call, reply
from tabletop.agent.loop import Agent
from tabletop.agent.runtime import AgentConfig
from tabletop.agent.state import RunState
from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import Skills
from tests.test_agent import BLUE_ON_GREEN, RED_IN_BOWL, do, plan

Scenario = Callable[[], list[LLMResponse]]

SCENARIOS: dict[str, tuple[Scenario, dict[str, Any]]] = {
    "two steps": (
        lambda: [
            plan(("red", RED_IN_BOWL), ("blue", BLUE_ON_GREEN)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
            *do(call("pick", object_id="blue_cube"), call("place", target="green_cube")),
        ],
        {},
    ),
    "false claim then replan": (
        lambda: [
            plan(("red", RED_IN_BOWL)),
            reply(call("step_complete", summary="lie")),
            plan(("red again", RED_IN_BOWL)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ],
        {"max_step_attempts": 1},
    ),
    "refusal": (lambda: [reply(call("refuse", reason="no"))], {}),
    "escalation": (lambda: [plan(("red", RED_IN_BOWL)), reply(call("escalate", reason="stuck"))], {}),
    "budget": (
        lambda: [plan(("red", RED_IN_BOWL))] + [reply(call("get_scene")) for _ in range(9)],
        {"max_llm_calls": 4},
    ),
    "low confidence declined": (lambda: [plan(("red", RED_IN_BOWL), confidence=0.2)], {}),
}


def _run(cls: type[Agent], script: list[LLMResponse], cfg: dict[str, Any]) -> RunState:
    agent = cls(
        ScriptedLLM(script),
        Skills(SymbolicBackend()),
        AgentConfig(**cfg),
        approver=ScriptedApprover([False]),
    )
    return agent.run("red in bowl, blue on green")


def _trace(state: RunState) -> list[tuple[str, Any]]:
    """Everything observable about a run except timings and the engine label."""
    skip = {"t", "latency_s", "engine"}
    return [(e.kind, {k: v for k, v in e.data.items() if k not in skip}) for e in state.events]


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_both_engines_produce_identical_runs(name: str) -> None:
    make, cfg = SCENARIOS[name]
    custom = _run(Agent, make(), cfg)
    graph = _run(GraphAgent, make(), cfg)
    assert (graph.status, graph.outcome) == (custom.status, custom.outcome)
    assert graph.counters == custom.counters
    assert _trace(graph) == _trace(custom)


def test_events_say_which_engine_ran() -> None:
    state = _run(GraphAgent, [reply(call("refuse", reason="no"))], {})
    assert state.events[0].data["engine"] == "langgraph"


def test_graph_shape() -> None:
    diagram = GraphAgent.mermaid()
    for node in ("route", "plan", "dispatch", "step", "goal", "replan"):
        assert node in diagram
