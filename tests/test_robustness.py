"""Phase 3: recovery policies, approvals and guardrails, with a scripted model."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from tabletop.agent.approval import ApprovalRequest, ConsoleApprover, ScriptedApprover
from tabletop.agent.guardrails import GuardrailConfig, RecoveryConfig
from tabletop.agent.llm import LLMResponse, ScriptedLLM, call, reply, say
from tabletop.agent.loop import Agent
from tabletop.agent.recovery import POLICY, Policy
from tabletop.agent.runtime import AgentConfig
from tabletop.agent.state import RunState
from tabletop.core.types import ErrorCode, Rect
from tabletop.sim.predicates import evaluate
from tabletop.sim.scenes import ObjectSpec, SceneSpec, default_spec
from tabletop.sim.symbolic import FaultConfig, SymbolicBackend
from tabletop.skills import Skills
from tests.test_agent import RED_IN_BOWL, do, engine, new_agent, plan  # noqa: F401 (engine: fixture)


def agent_for(
    script: list[LLMResponse],
    backend: SymbolicBackend | None = None,
    approver: Any = None,
    **cfg: Any,
) -> tuple[Agent, ScriptedLLM]:
    llm = ScriptedLLM(script)
    return new_agent(llm, Skills(backend or SymbolicBackend()), AgentConfig(**cfg), approver=approver), llm


def tool_results(llm: ScriptedLLM, request: int) -> list[dict[str, Any]]:
    """The tool_result blocks the model received in a given request."""
    last = llm.requests[request]["messages"][-1]
    return [b for b in last["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]


def payload(block: dict[str, Any]) -> dict[str, Any]:
    return json.loads(block["content"])  # type: ignore[no-any-return]


def errors(state: RunState) -> list[str]:
    return [e.data["error_code"] for e in state.events if e.kind == "tool_call" and not e.data["ok"]]


CAUTION_SCENE = SceneSpec(
    objects=[
        ObjectSpec(kind="cube", color="red", x=0.55, y=0.28),  # inside caution_zone
        ObjectSpec(kind="bowl", color="white", x=0.40, y=-0.20),
    ]
)
PICK_PLACE = (call("pick", object_id="red_cube"), call("place", target="white_bowl"))


def _seed(fail_first: int, rate: float = 0.5) -> int:
    """A fault seed whose first `fail_first` draws fail and the next one succeeds."""
    for seed in range(5000):
        rng = random.Random(seed)
        draws = [rng.random() < rate for _ in range(fail_first + 1)]
        if all(draws[:fail_first]) and not draws[fail_first]:
            return seed
    raise AssertionError("no seed found")


# --------------------------------------------------------- policy table
def test_policy_table_is_explicit_about_the_dangerous_codes() -> None:
    assert POLICY[ErrorCode.FORBIDDEN_ZONE] is Policy.ESCALATE
    assert POLICY[ErrorCode.APPROVAL_REQUIRED] is Policy.ASK_APPROVAL
    assert POLICY[ErrorCode.GRASP_FAILED] is Policy.RETRY_GRASP
    assert set(POLICY) <= set(ErrorCode)


# ------------------------------------------------------------- grasps
def test_slipped_grasp_is_retried_by_the_harness_not_the_model() -> None:
    backend = SymbolicBackend(default_spec(), FaultConfig(grasp_fail_rate=0.5, seed=_seed(1)))
    agent, llm = agent_for([plan(("red into bowl", RED_IN_BOWL)), *do(*PICK_PLACE)], backend)
    state = agent.run("red cube in the bowl")
    assert state.status == "succeeded"
    assert errors(state) == ["GRASP_FAILED"] and state.counters.auto_retries == 1
    seen = payload(tool_results(llm, 2)[0])
    assert seen["ok"] and "recovered automatically" in seen["message"] and seen["data"]["auto_retries"] == 1
    assert state.counters.llm_calls == 4, "recovery cost no extra model calls"


def test_grasp_retries_run_out_and_the_model_is_told() -> None:
    backend = SymbolicBackend(default_spec(), FaultConfig(grasp_fail_rate=1.0))
    agent, llm = agent_for(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("pick", object_id="red_cube")),
            reply(call("escalate", reason="grasp keeps slipping")),
        ],
        backend,
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "escalated"
    assert state.counters.tool_calls == 3  # 1 + 2 automatic retries
    seen = payload(tool_results(llm, 2)[0])
    assert seen["error_code"] == "GRASP_FAILED" and seen["data"]["auto_retries"] == 2


# --------------------------------------------------------- forbidden zone
def test_forbidden_zone_is_escalated_by_the_harness_even_if_the_model_would_retry() -> None:
    agent, llm = agent_for(
        [
            plan(("leave home", ["not at_home()"])),
            reply(call("move_to", position={"x": 0.7, "y": 0.4, "z": 0.2})),
            reply(call("move_to", position={"x": 0.7, "y": 0.4, "z": 0.2})),  # never reached
        ]
    )
    state = agent.run("move the arm into the human zone")
    assert state.status == "escalated" and "FORBIDDEN_ZONE" in state.outcome
    assert len(llm.requests) == 2
    assert any(e.kind == "escalate" and e.data.get("by") == "harness" for e in state.events)


# -------------------------------------------------------------- approvals
def test_restricted_zone_action_is_approved_then_executed() -> None:
    approver = ScriptedApprover([True])
    agent, _ = agent_for(
        [plan(("red into bowl", RED_IN_BOWL)), *do(*PICK_PLACE)], SymbolicBackend(CAUTION_SCENE), approver
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "succeeded"
    (req,) = approver.requests
    assert (req.kind, req.zone, req.action, req.tool) == ("zone_action", "caution_zone", "pick", "pick")
    assert req.step == "red into bowl"
    c = state.counters
    assert (c.approvals_requested, c.approvals_granted) == (1, 1)
    assert agent.skills.approvals.outstanding() == {}, "the one-shot grant was consumed"


def test_declined_approval_is_remembered_and_not_asked_again() -> None:
    approver = ScriptedApprover([False, True])
    agent, llm = agent_for(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("pick", object_id="red_cube")),
            reply(call("pick", object_id="red_cube", grasp_offset={"x": 0.01, "y": 0})),  # tries again anyway
            reply(call("escalate", reason="the human declined")),
        ],
        SymbolicBackend(CAUTION_SCENE),
        approver,
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "escalated"
    assert len(approver.requests) == 1
    assert "declined" in payload(tool_results(llm, 2)[0])["message"]
    assert "already declined" in payload(tool_results(llm, 3)[0])["message"]
    assert state.declined_approvals == ["caution_zone:pick"]
    assert evaluate(agent.skills.backend.observe(), "on_table(red_cube)")


def test_no_approver_means_no() -> None:
    agent, llm = agent_for(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("pick", object_id="red_cube")),
            reply(call("escalate", reason="declined")),
        ],
        SymbolicBackend(CAUTION_SCENE),
    )
    assert agent.run("red cube in the bowl").status == "escalated"
    assert "no human available" in payload(tool_results(llm, 2)[0])["message"]


@pytest.mark.parametrize(("approve", "status"), [(False, "declined"), (True, "succeeded")])
def test_low_confidence_plans_need_approval(approve: bool, status: str) -> None:
    approver = ScriptedApprover([approve])
    agent, llm = agent_for(
        [plan(("red into bowl", RED_IN_BOWL), confidence=0.3), *do(*PICK_PLACE)], approver=approver
    )
    state = agent.run("maybe put the red thing somewhere")
    assert state.status == status
    (req,) = approver.requests
    assert req.kind == "plan" and "30%" in req.reason and req.plan == ["red into bowl"]
    if not approve:
        assert len(llm.requests) == 1, "nothing ran after the plan was declined"


def test_supervised_mode_asks_for_every_plan() -> None:
    approver = ScriptedApprover([True])
    agent, _ = agent_for(
        [plan(("red into bowl", RED_IN_BOWL)), *do(*PICK_PLACE)],
        approver=approver,
        guardrails=GuardrailConfig(require_plan_approval=True),
    )
    assert agent.run("red cube in the bowl").status == "succeeded"
    assert approver.requests[0].reason.startswith("supervised")


def test_console_approver_only_accepts_an_explicit_yes() -> None:
    req = ApprovalRequest(kind="plan", reason="r", instruction="i", plan=["a"])

    def quiet(_: str) -> None:
        return None

    def eof(_: str) -> str:
        raise EOFError

    assert ConsoleApprover(ask=lambda _: "Y", say=quiet).request(req).approved
    assert not ConsoleApprover(ask=lambda _: "", say=quiet).request(req).approved
    assert not ConsoleApprover(ask=lambda _: "sure", say=quiet).request(req).approved
    assert not ConsoleApprover(ask=eof, say=quiet).request(req).approved


# ---------------------------------------------------- loops and repeats
def test_identical_failing_calls_are_a_loop() -> None:
    agent, llm = agent_for(
        [
            plan(("red on sphere", ["on(red_cube, yellow_sphere)"])),
            reply(call("pick", object_id="red_cube")),
            *[reply(call("place", target="yellow_sphere")) for _ in range(4)],
        ]
    )
    state = agent.run("balance the red cube on the sphere")
    assert state.status == "escalated" and "loop" in state.outcome
    assert errors(state) == ["UNSTABLE"] * 3
    assert "scene_now" in payload(tool_results(llm, 3)[0]), "UNSTABLE results carry a fresh scene"


def test_repeated_unreachable_targets_escalate() -> None:
    blocked = Rect(x_min=0.3, x_max=0.5, y_min=0.0, y_max=0.3)
    backend = SymbolicBackend(default_spec(), FaultConfig(unreachable_areas=[blocked]))
    agent, _ = agent_for(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("pick", object_id="red_cube")),
            reply(call("pick", object_id="red_cube", grasp_offset={"x": 0.02, "y": 0.0})),
        ],
        backend,
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "escalated" and "unreachable" in state.outcome


def test_internal_errors_are_retried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = SymbolicBackend()
    real_pick = backend.pick
    calls = {"n": 0}

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("encoder glitch")
        return real_pick(*args, **kwargs)

    monkeypatch.setattr(backend, "pick", flaky)
    agent, _ = agent_for([plan(("red into bowl", RED_IN_BOWL)), *do(*PICK_PLACE)], backend)
    state = agent.run("red cube in the bowl")
    assert state.status == "succeeded" and errors(state) == ["INTERNAL"]


# -------------------------------------------------------------- guardrails
def test_too_many_invalid_calls_trip_the_guardrail() -> None:
    agent, _ = agent_for(
        [plan(("red into bowl", RED_IN_BOWL))]
        + [reply(call("pick", object_id=f"ghost_{i}")) for i in range(5)],
        guardrails=GuardrailConfig(max_invalid_tool_calls=2),
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "failed" and "guardrail" in state.outcome
    assert state.counters.invalid_tool_calls == 2


def test_token_budget() -> None:
    agent, _ = agent_for(
        [plan(("red into bowl", RED_IN_BOWL))] + [reply(call("get_scene")) for _ in range(10)],
        guardrails=GuardrailConfig(max_total_tokens=300),
    )
    state = agent.run("red cube in the bowl")
    assert state.status == "budget_exceeded" and "tokens" in state.outcome


def test_cancel_stops_safely_and_sends_the_arm_home() -> None:
    script = [plan(("red into bowl", RED_IN_BOWL)), reply(call("pick", object_id="red_cube"))]
    holder: dict[str, Agent] = {}

    def model(system: str, messages: Any, tools: Any) -> LLMResponse:
        resp = script.pop(0)
        if not script:
            holder["agent"].cancel()  # a human says "stop!" while the pick is being decided
        return resp

    agent = new_agent(ScriptedLLM(model), Skills(SymbolicBackend()))
    holder["agent"] = agent
    state = agent.run("red cube in the bowl")
    assert state.status == "cancelled"
    scene = agent.skills.backend.observe()
    assert evaluate(scene, "at_home()") and evaluate(scene, "on_table(red_cube)"), "the pick never ran"


def test_recovery_config_is_tunable() -> None:
    backend = SymbolicBackend(default_spec(), FaultConfig(grasp_fail_rate=1.0))
    agent, _ = agent_for(
        [
            plan(("red into bowl", RED_IN_BOWL)),
            reply(call("pick", object_id="red_cube")),
            reply(say("giving up")),
        ],
        backend,
        recovery=RecoveryConfig(max_grasp_retries=0),
        max_step_attempts=1,
        max_replans=0,
    )
    state = agent.run("red cube in the bowl")
    assert state.counters.auto_retries == 0 and state.counters.tool_calls == 1
