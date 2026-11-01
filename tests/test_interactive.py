"""The interactive session and real-time pacing."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest

from tabletop.agent.cli import interactive
from tabletop.agent.llm import LLMResponse, ScriptedLLM, call, reply
from tabletop.agent.loop import Agent
from tabletop.core.types import Vec3
from tabletop.sim.predicates import evaluate
from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import Skills
from tests.test_agent import do, plan


def session(
    script: list[LLMResponse] | Callable[..., LLMResponse], lines: list[str]
) -> tuple[Agent, ScriptedLLM, list[str]]:
    llm = ScriptedLLM(script)
    agent = Agent(llm, Skills(SymbolicBackend()))
    inputs = iter(lines)
    out: list[str] = []

    def read(_: str) -> str:
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError from None

    interactive(agent, {}, read=read, write=out.append)
    return agent, llm, out


def test_a_session_keeps_the_scene_and_answers_questions() -> None:
    agent, llm, out = session(
        [
            reply(call("ask_user", question="Which cube: red_cube, green_cube or blue_cube?")),
            plan(("red to the middle", ["in_region(red_cube, center)"])),
            *do(call("pick", object_id="red_cube"), call("place", target="center")),
            plan(("blue on red", ["on(blue_cube, red_cube)"])),
            *do(call("pick", object_id="blue_cube"), call("place", target="red_cube")),
        ],
        [
            "scene",
            "go home",  # fast path: no model call
            "move the cube to the middle",
            "the red one",  # answers the question
            "now put the blue cube on it",  # second instruction on the same, changed scene
            "quit",
        ],
    )
    scene = agent.skills.backend.observe()
    assert evaluate(scene, "in_region(red_cube, center)") and evaluate(scene, "on(blue_cube, red_cube)")
    assert "red_cube" in out[1] and "gripper" in out[1], "the 'scene' command lists the table"
    clarified = llm.requests[1]["messages"][0]["content"]
    assert "Clarification - Q: Which cube" in clarified and "A: the red one" in clarified
    assert len(llm.requests) == 1 + 1 + 3 + 1 + 3


def test_skip_drops_a_pending_question() -> None:
    _, llm, _ = session(
        [reply(call("ask_user", question="Which cube?")), reply(call("refuse", reason="no"))],
        ["move the cube", "skip", "fly to the moon", "quit"],
    )
    assert "Clarification" not in llm.requests[1]["messages"][0]["content"]


def test_ctrl_c_stops_the_instruction_and_sends_the_arm_home() -> None:
    def model(*_: Any) -> LLMResponse:
        raise KeyboardInterrupt

    agent, _, out = session(model, ["put the red cube in the white bowl", "quit"])
    assert any("interrupted" in line for line in out)
    assert evaluate(agent.skills.backend.observe(), "at_home()")


def test_end_of_input_ends_the_session() -> None:
    _, llm, _ = session([], [])
    assert llm.requests == []


@pytest.mark.mujoco
def test_realtime_pacing_slows_motion_to_the_requested_speed() -> None:
    pytest.importorskip("mujoco")
    from tabletop.sim.mujoco_backend import MujocoBackend, panda_path

    try:
        panda_path()
    except FileNotFoundError:
        pytest.skip("Panda assets missing")

    def timed(realtime: float | None) -> tuple[float, float]:
        b = MujocoBackend(realtime=realtime)
        sim0, wall0 = float(b.data.time), time.perf_counter()
        b.move_to(Vec3(x=0.40, y=0.10, z=0.30), 0.25)
        return float(b.data.time) - sim0, time.perf_counter() - wall0

    sim, wall = timed(2.0)
    assert wall >= 0.8 * sim / 2.0, f"{sim:.2f}s of motion played in {wall:.2f}s at 2x"
    _, wall_fast = timed(None)
    assert wall_fast < wall / 2, "unpaced runs stay fast for tests and evals"
