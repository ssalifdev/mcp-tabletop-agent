"""Harness tests with a scripted model: deterministic, free, no API key."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tabletop.agent.graph import GraphAgent
from tabletop.agent.llm import LLMResponse, ScriptedLLM, call, reply, say
from tabletop.agent.loop import Agent
from tabletop.agent.runtime import AgentConfig
from tabletop.agent.state import RunState
from tabletop.sim.predicates import evaluate
from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import Skills

ENGINES: dict[str, type[Agent]] = {"custom": Agent, "langgraph": GraphAgent}
_engine = {"name": "custom"}


@pytest.fixture(autouse=True, params=list(ENGINES))
def engine(request: pytest.FixtureRequest) -> str:
    """Every test in this module (and modules that import it) runs on both control loops."""
    _engine["name"] = request.param
    return str(request.param)


def new_agent(*args: Any, **kwargs: Any) -> Agent:
    return ENGINES[_engine["name"]](*args, **kwargs)


RED_IN_BOWL = ["in(red_cube, white_bowl)"]
BLUE_ON_GREEN = ["on(blue_cube, green_cube)"]


def plan(
    *steps: tuple[str, list[str]], goal: list[str] | None = None, confidence: float = 0.9
) -> LLMResponse:
    goal = goal or [g for _, gs in steps for g in gs]
    return reply(
        call(
            "submit_plan",
            goal=goal,
            steps=[{"description": d, "goal": g} for d, g in steps],
            confidence=confidence,
        )
    )


def do(*calls: dict[str, Any]) -> list[LLMResponse]:
    """One executor turn per tool call, then step_complete."""
    return [reply(c) for c in calls] + [reply(say("Done."), call("step_complete", summary="done"))]


def make_agent(
    script: list[LLMResponse], backend: SymbolicBackend | None = None, **cfg: Any
) -> tuple[Agent, ScriptedLLM]:
    llm = ScriptedLLM(script)
    return new_agent(llm, Skills(backend or SymbolicBackend()), AgentConfig(**cfg)), llm


def scene_of(agent: Agent) -> Any:
    return agent.skills.backend.observe()


# ------------------------------------------------------------------ basics
def test_fast_path_never_calls_the_model() -> None:
    agent, llm = make_agent([])
    state = agent.run("Go home!")
    assert state.status == "succeeded" and state.route == "fast_path"
    assert llm.requests == [] and state.counters.llm_calls == 0


def test_single_step_success() -> None:
    agent, llm = make_agent(
        [
            plan(("put red cube in white bowl", RED_IN_BOWL)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ]
    )
    state = agent.run("put the red cube in the white bowl")
    assert state.status == "succeeded", state.outcome
    assert evaluate(scene_of(agent), "in(red_cube, white_bowl)")
    assert state.counters.llm_calls == 4 and state.counters.tool_calls == 2
    assert llm.requests[0]["tools"] == ["submit_plan", "ask_user", "refuse"]
    assert "step_complete" in llm.requests[1]["tools"]


def test_multi_step_plan() -> None:
    agent, _ = make_agent(
        [
            plan(("red into bowl", RED_IN_BOWL), ("blue onto green", BLUE_ON_GREEN)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
            *do(call("pick", object_id="blue_cube"), call("place", target="green_cube")),
        ]
    )
    state = agent.run("put the red cube in the bowl, then stack the blue one on the green one")
    assert state.status == "succeeded"
    assert state.plan is not None and [s.status for s in state.plan.steps] == ["done", "done"]


# --------------------------------------------------------- verification
def test_a_false_done_claim_is_caught_and_fed_back() -> None:
    agent, llm = make_agent(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("step_complete", summary="did it")),  # lie: nothing moved
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ]
    )
    state = agent.run("put the red cube in the white bowl")
    assert state.status == "succeeded"
    assert state.plan is not None and state.plan.steps[0].attempts == 2
    feedback = llm.requests[2]["messages"][-1]["content"][0]
    assert feedback["is_error"] and "Verification failed" in feedback["content"]


def test_stopping_without_tools_counts_as_a_claim() -> None:
    agent, _ = make_agent(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("pick", object_id="red_cube")),
            reply(call("place", target="white_bowl")),
            reply(say("All done.")),
        ]
    )
    assert agent.run("red cube in the bowl").status == "succeeded"


def test_already_true_steps_skip_the_model() -> None:
    backend = SymbolicBackend()
    backend.pick("red_cube")
    backend.place_on("white_bowl")
    # The planner is pushed back once (goal already holds) and deliberately resubmits.
    agent, llm = make_agent([plan(("red into bowl", RED_IN_BOWL))] * 2, backend)
    assert agent.run("red cube in the bowl").status == "succeeded"
    assert len(llm.requests) == 2  # only the planner; the executor never runs
    assert agent.skills.backend.observe() == backend.observe()


def test_trivially_true_goal_is_pushed_back() -> None:
    """Regression from a live run: 'move x to the left' planned as on_table(x), already true."""
    agent, llm = make_agent(
        [
            plan(("move blue left", ["on_table(blue_cube)"])),
            plan(("move blue left", ["in_region(blue_cube, left)"])),
            *do(call("pick", object_id="blue_cube"), call("place", target="left")),
        ]
    )
    state = agent.run("move the blue cube to the left")
    assert state.status == "succeeded"
    assert evaluate(scene_of(agent), "in_region(blue_cube, left)")
    pushback = llm.requests[1]["messages"][-1]["content"][-1]["content"]
    assert "already holds" in pushback


# ---------------------------------------------------------------- planner
def test_invalid_plan_is_rejected_with_reasons_then_fixed() -> None:
    agent, llm = make_agent(
        [
            plan(("red into bowl", ["in(red_cube, blue_bowl)"])),  # no such bowl
            plan(("red into bowl", RED_IN_BOWL)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ]
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "succeeded"
    assert any(e.kind == "plan_rejected" for e in state.events)
    rejection = llm.requests[1]["messages"][-1]["content"][-1]
    assert "blue_bowl" in rejection["content"]


def test_planner_that_answers_in_prose_is_nudged() -> None:
    agent, llm = make_agent(
        [
            reply(say("Sure, I'll do that.")),
            plan(("red into bowl", RED_IN_BOWL)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ]
    )
    assert agent.run("red cube in the bowl").status == "succeeded"
    assert "submit_plan" in llm.requests[1]["messages"][-1]["content"][-1]["text"]


def test_planner_gives_up_after_retries() -> None:
    agent, _ = make_agent([reply(say("hmm"))] * 3, max_planner_retries=2)
    state = agent.run("do something")
    assert state.status == "failed" and "valid plan" in state.outcome


def test_clarifying_question() -> None:
    agent, _ = make_agent(
        [reply(call("ask_user", question="Which cube: red_cube, green_cube or blue_cube?"))]
    )
    state = agent.run("move the cube")
    assert state.status == "needs_clarification"
    assert state.question and "red_cube" in state.question
    assert state.counters.tool_calls == 0


def test_refusal() -> None:
    agent, _ = make_agent([reply(call("refuse", reason="Bowls cannot be picked up."))])
    state = agent.run("put the bowl inside the cube")
    assert state.status == "refused" and "Bowls" in state.outcome


# --------------------------------------------------------------- recovery
def test_failed_step_triggers_a_replan() -> None:
    agent, _ = make_agent(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("step_complete", summary="lie")),  # attempt 1 of 1 fails verification
            plan(("red into bowl, take two", RED_IN_BOWL)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ],
        max_step_attempts=1,
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "succeeded"
    assert state.counters.replans == 1 and state.plan is not None and state.plan.version == 2


def test_escalates_when_replans_run_out() -> None:
    agent, _ = make_agent(
        [plan(("red into bowl", RED_IN_BOWL)), reply(call("step_complete", summary="lie"))],
        max_step_attempts=1,
        max_replans=0,
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "escalated" and "human" in state.outcome


def test_executor_escalation_ends_the_run() -> None:
    agent, _ = make_agent(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("escalate", reason="the path is blocked by the human zone")),
        ]
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "escalated" and "human zone" in state.outcome


# ----------------------------------------------------------------- budgets
def test_model_call_budget() -> None:
    looping = [plan(("red into bowl", RED_IN_BOWL))] + [reply(call("get_scene"))] * 20
    agent, _ = make_agent(looping, max_llm_calls=5)
    state = agent.run("red cube in the bowl")
    assert state.status == "budget_exceeded"
    assert state.counters.llm_calls == 5


def test_model_errors_end_the_run_cleanly() -> None:
    agent, _ = make_agent([plan(("red into bowl", RED_IN_BOWL))])  # script runs out mid-step
    state = agent.run("red cube in the bowl")
    assert state.status == "failed" and "script_exhausted" in state.outcome


# ------------------------------------------------------------ state/resume
def test_state_saved_and_resumed_after_a_crash(tmp_path: Path) -> None:
    backend = SymbolicBackend()
    script = [
        plan(("red into bowl", RED_IN_BOWL), ("blue onto green", BLUE_ON_GREEN)),
        *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
    ]
    calls = {"n": 0}

    def crashing(system: str, messages: Any, tools: Any) -> LLMResponse:
        calls["n"] += 1
        if calls["n"] > len(script):
            raise KeyboardInterrupt  # the process dies during step 2
        return script[calls["n"] - 1]

    agent = new_agent(ScriptedLLM(crashing), Skills(backend), state_dir=tmp_path)
    with pytest.raises(KeyboardInterrupt):
        agent.run("red in bowl, then blue on green")

    (saved,) = tmp_path.glob("*.json")
    state = RunState.load(saved)
    assert state.status == "running"
    assert state.plan is not None and [s.status for s in state.plan.steps] == ["done", "pending"]

    resumed_llm = ScriptedLLM(do(call("pick", object_id="blue_cube"), call("place", target="green_cube")))
    final = new_agent(resumed_llm, Skills(backend), state_dir=tmp_path).resume(state)
    assert final.status == "succeeded"
    assert "red_cube" not in str(
        resumed_llm.requests[0]["messages"][0]["content"].split("Current step")[1][:40]
    )
    assert RunState.load(saved).status == "succeeded"


# --------------------------------------------------- protocol conformance
def _executor_conversations(llm: ScriptedLLM) -> list[list[list[dict[str, Any]]]]:
    convs: list[list[list[dict[str, Any]]]] = []
    for r in llm.requests:
        if "step_complete" not in r["tools"]:
            continue
        if convs and r["messages"][: len(convs[-1][-1])] == convs[-1][-1]:
            convs[-1].append(r["messages"])
        else:
            convs.append([r["messages"]])
    return convs


def test_history_is_append_only_and_every_tool_use_gets_a_result() -> None:
    agent, llm = make_agent(
        [
            plan(("red into bowl", RED_IN_BOWL), ("blue onto green", BLUE_ON_GREEN)),
            reply(call("step_complete", summary="lie")),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
            reply(call("pick", object_id="blue_cube"), call("place", target="green_cube")),
            reply(call("step_complete", summary="done")),
        ]
    )
    assert agent.run("red in bowl, blue on green").status == "succeeded"
    convs = _executor_conversations(llm)
    assert len(convs) == 2, "one append-only conversation per step"
    for conv in convs:
        final = conv[-1]
        for i, msg in enumerate(final[:-1]):
            if msg["role"] != "assistant":
                continue
            used = {b["id"] for b in msg["content"] if b["type"] == "tool_use"}
            answered = {b["tool_use_id"] for b in final[i + 1]["content"] if b.get("type") == "tool_result"}
            assert used == answered
