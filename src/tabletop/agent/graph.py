"""The same harness, orchestrated by LangGraph.

Each node calls exactly one step from control.py; the edges route on what that
step returned. There is no harness logic here, so the custom loop and this
graph behave identically and the comparison is purely about orchestration.

    START → route ─┬─────────────────────────────► END   (fast path)
                   └► plan ─┬────────────────────► END   (ask / refuse / declined)
                            └► dispatch ─┬► step ─┬► dispatch
                                ▲        │        ├► replan ─┬► dispatch
                                │        │        │          └► END
                                │        │        └► END     (escalated)
                                │        └► goal ─┬► END     (succeeded)
                                │                 └► replan
                                └─────────────────────┘

Run state lives in RunState (saved to JSON after each step), not in LangGraph's
checkpointer, so both engines persist and resume the same way.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from tabletop.agent.control import STOPPING, Control, Finish
from tabletop.agent.loop import Agent
from tabletop.agent.state import RunState

# Budgets bound every run; this only stops LangGraph's own safety net firing first.
RECURSION_LIMIT = 10_000


class GraphState(TypedDict):
    fresh: bool  # a new run (fast path allowed) rather than a resume
    finish: Finish | None
    failure: str | None  # reason for the next re-plan


Node = Callable[[GraphState], dict[str, Any]]


def _guarded(ctl: Control, fn: Node) -> Node:
    """Turn budget/guardrail/cancel/model errors into a Finish, like the custom loop does."""

    def node(state: GraphState) -> dict[str, Any]:
        try:
            return fn(state)
        except STOPPING as e:
            return {"finish": ctl.stop_on(e)}

    return node


def _outcome(result: Finish | str | None) -> dict[str, Any]:
    if isinstance(result, Finish):
        return {"finish": result, "failure": None}
    return {"finish": None, "failure": result}


def build_graph(ctl: Control) -> Any:
    # Typed as Any: LangGraph's add_node overloads don't accept plain callables under mypy --strict.
    g: Any = StateGraph(GraphState)

    g.add_node("route", _guarded(ctl, lambda s: {"finish": ctl.fast_path() if s["fresh"] else None}))
    g.add_node("plan", _guarded(ctl, lambda s: {"finish": ctl.plan()}))
    g.add_node("dispatch", lambda s: {})
    g.add_node("step", _guarded(ctl, lambda s: _outcome(ctl.step())))
    g.add_node("goal", _guarded(ctl, lambda s: _outcome(ctl.goal())))
    g.add_node("replan", _guarded(ctl, lambda s: _outcome(ctl.replan(s["failure"] or "unknown failure"))))

    def ended_or(nxt: str) -> Callable[[GraphState], str]:
        return lambda s: "end" if s["finish"] is not None else nxt

    def after_step(s: GraphState) -> str:
        if s["finish"] is not None:
            return "end"
        return "replan" if s["failure"] else "dispatch"

    g.add_edge(START, "route")
    g.add_conditional_edges("route", ended_or("plan"), {"end": END, "plan": "plan"})
    g.add_conditional_edges("plan", ended_or("dispatch"), {"end": END, "dispatch": "dispatch"})
    g.add_conditional_edges("dispatch", lambda s: ctl.next(), {"step": "step", "goal": "goal"})
    g.add_conditional_edges("step", after_step, {"end": END, "replan": "replan", "dispatch": "dispatch"})
    g.add_conditional_edges("goal", ended_or("replan"), {"end": END, "replan": "replan"})
    g.add_conditional_edges("replan", ended_or("dispatch"), {"end": END, "dispatch": "dispatch"})
    return g.compile()


class GraphAgent(Agent):
    """Drop-in replacement for Agent that runs the control flow as a LangGraph graph."""

    engine = "langgraph"

    def _drive(self, ctl: Control, fresh: bool) -> RunState:
        graph = build_graph(ctl)
        out = graph.invoke(
            {"fresh": fresh, "finish": None, "failure": None}, {"recursion_limit": RECURSION_LIMIT}
        )
        finish = out["finish"]
        assert isinstance(finish, Finish), "the graph can only reach END with a Finish"
        return ctl.finish(finish)

    @staticmethod
    def mermaid() -> str:
        """The graph as a Mermaid diagram (for the README). Nodes are never run here."""
        return str(build_graph(Control.__new__(Control)).get_graph().draw_mermaid())
