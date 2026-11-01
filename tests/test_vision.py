"""Vision cross-check: PNG frames, the request sent to Claude, and the goal-check policy."""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tabletop.agent.cli import interactive
from tabletop.agent.llm import LLMError, ScriptedLLM, call
from tabletop.agent.loop import Agent
from tabletop.agent.runtime import AgentConfig
from tabletop.agent.vision import ClaudeVision, ScriptedVision, VisionVerdict, beliefs
from tabletop.core.png import encode_png, png_size
from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import Skills
from tests.test_agent import RED_IN_BOWL, do, plan

FRAME = encode_png(np.zeros((4, 6, 3), dtype=np.uint8))
AGREE = VisionVerdict(description="Red cube in the white bowl.", consistent=True, issues=[])
DISAGREE = VisionVerdict(
    description="The white bowl is empty.", consistent=False, issues=["red cube is not in the bowl"]
)


class CameraBackend(SymbolicBackend):
    """The symbolic world plus a fake camera, so the vision path runs without MuJoCo."""

    def __init__(self) -> None:
        super().__init__()
        self.frames = 0

    def render(self) -> bytes:
        self.frames += 1
        return FRAME


# -------------------------------------------------------------------- PNG
def test_png_encoder_round_trip() -> None:
    rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    png = encode_png(rgb)
    assert png_size(png) == (6, 4)
    idat_len = int.from_bytes(png[33:37], "big")
    raw = zlib.decompress(png[41 : 41 + idat_len])
    rows = [raw[i * 19 + 1 : (i + 1) * 19] for i in range(4)]  # 1 filter byte + 6*3 pixels per row
    assert b"".join(rows) == rgb.tobytes()
    with pytest.raises(ValueError):
        encode_png(np.zeros((4, 6), dtype=np.uint8))


# ---------------------------------------------------------------- beliefs
def test_beliefs_describe_the_world_model() -> None:
    b = SymbolicBackend()
    b.pick("red_cube")
    b.place_on("white_bowl")
    b.pick("blue_cube")
    b.place_on("green_cube")
    b.pick("yellow_sphere")
    text = beliefs(b.observe())
    assert "red cube (red_cube) is in the white bowl" in text
    assert "blue cube (blue_cube) is on top of green_cube" in text
    assert "yellow sphere (yellow_sphere) is held by the gripper" in text
    assert "the gripper is holding yellow_sphere" in text


# --------------------------------------------------------------- request
class FakeMessages:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.text, self.stop_reason = text, stop_reason
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=900, output_tokens=60),
        )


def fake_client(text: str, stop_reason: str = "end_turn") -> tuple[Any, FakeMessages]:
    messages = FakeMessages(text, stop_reason)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def test_check_sends_the_frame_beliefs_and_a_schema() -> None:
    client, sent = fake_client(json.dumps(AGREE.model_dump()))
    vision = ClaudeVision(client=client)
    verdict = vision.check(FRAME, SymbolicBackend().observe(), RED_IN_BOWL)
    assert verdict == AGREE
    image, text = sent.kwargs["messages"][0]["content"]
    assert image["source"]["media_type"] == "image/png"
    assert base64.b64decode(image["source"]["data"]) == FRAME
    assert "red cube (red_cube) is on the table" in text["text"]
    assert "in(red_cube, white_bowl)" in text["text"]
    config = sent.kwargs["output_config"]
    assert config["effort"] == "low" and config["format"]["type"] == "json_schema"
    assert set(config["format"]["schema"]["required"]) == {"description", "consistent", "issues"}
    assert sent.kwargs["fallbacks"] == "default" and sent.kwargs["model"] == "claude-opus-5-5"
    assert (vision.usage.input_tokens, vision.usage.output_tokens) == (900, 60)


def test_describe_is_plain_text() -> None:
    client, sent = fake_client("A red cube sits in the white bowl.")
    assert ClaudeVision(client=client).describe(FRAME) == "A red cube sits in the white bowl."
    assert "format" not in sent.kwargs["output_config"]


@pytest.mark.parametrize(
    ("text", "stop", "kind"), [("{}", "end_turn", "bad_output"), ("", "refusal", "refusal")]
)
def test_bad_or_refused_answers_raise(text: str, stop: str, kind: str) -> None:
    client, _ = fake_client(text, stop)
    with pytest.raises(LLMError) as e:
        ClaudeVision(client=client).check(FRAME, SymbolicBackend().observe(), [])
    assert e.value.kind == kind


# --------------------------------------------------------- goal-check policy
def run(mode: str, vision: Any, backend: SymbolicBackend | None = None, frames: Path | None = None) -> Any:
    llm = ScriptedLLM(
        [
            plan(("red", RED_IN_BOWL)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ]
    )
    agent = Agent(
        llm, Skills(backend or CameraBackend()), AgentConfig(vision=mode), vision=vision, frames_dir=frames
    )
    return agent.run("put the red cube in the white bowl")


def test_camera_agrees(tmp_path: Path) -> None:
    vision = ScriptedVision([AGREE])
    state = run("warn", vision, frames=tmp_path)
    assert state.status == "succeeded" and state.outcome == "goal verified in the scene"
    assert vision.calls[0] == (FRAME, RED_IN_BOWL)
    assert state.counters.vision_checks == 1
    ev = next(e for e in state.events if e.kind == "vision_check")
    assert ev.data["consistent"] and Path(ev.data["image"]).read_bytes() == FRAME
    assert state.counters.input_tokens >= 500, "vision tokens count towards the run's budget"


def test_disagreement_warns() -> None:
    state = run("warn", ScriptedVision([DISAGREE]))
    assert state.status == "succeeded"
    assert "camera check disagreed: red cube is not in the bowl" in state.outcome


def test_disagreement_escalates() -> None:
    state = run("escalate", ScriptedVision([DISAGREE]))
    assert state.status == "escalated" and "camera disagrees" in state.outcome


def test_off_never_calls_the_camera() -> None:
    backend = CameraBackend()
    vision = ScriptedVision([AGREE])
    assert run("off", vision, backend).status == "succeeded"
    assert vision.calls == [] and backend.frames == 0


def test_no_camera_is_skipped_not_failed() -> None:
    state = run("escalate", ScriptedVision([DISAGREE]), backend=SymbolicBackend())
    assert state.status == "succeeded"
    assert any(e.kind == "vision_check" and "skipped" in e.data for e in state.events)


def test_a_failing_vision_call_never_blocks_success() -> None:
    class Broken(ScriptedVision):
        def check(self, *a: Any) -> VisionVerdict:
            raise LLMError("http_529", "overloaded")

    state = run("escalate", Broken([]))
    assert state.status == "succeeded"
    assert any(e.kind == "vision_check" and "overloaded" in e.data.get("error", "") for e in state.events)


def test_a_failed_goal_is_never_rescued_by_the_camera() -> None:
    llm = ScriptedLLM([plan(("red", RED_IN_BOWL)), *do()])  # claims done without moving anything
    vision = ScriptedVision([AGREE])
    config = AgentConfig(vision="warn", max_step_attempts=1, max_replans=0)
    agent = Agent(llm, Skills(CameraBackend()), config, vision=vision)
    assert agent.run("red cube in the bowl").status == "escalated"
    assert vision.calls == [], "the camera is only asked after the scene state confirms the goal"


# ------------------------------------------------------------------- look
def test_look_command() -> None:
    agent = Agent(ScriptedLLM([]), Skills(SymbolicBackend()))
    out: list[str] = []
    lines = iter(["look", "What do you see?", "quit"])
    interactive(
        agent, {}, read=lambda _: next(lines), write=out.append, look=lambda: "Three cubes and two bowls."
    )
    assert out.count("  camera: Three cubes and two bowls.") == 2

    out.clear()
    lines = iter(["look", "quit"])
    interactive(agent, {}, read=lambda _: next(lines), write=out.append)
    assert any("needs --backend mujoco" in line for line in out)


# ------------------------------------------------------------- real frame
@pytest.mark.mujoco
def test_mujoco_renders_a_real_frame() -> None:
    pytest.importorskip("mujoco")
    from tabletop.sim.mujoco_backend import MujocoBackend, panda_path

    try:
        panda_path()
    except FileNotFoundError:
        pytest.skip("Panda assets missing")
    b = MujocoBackend()
    try:
        png = b.render()
        assert png_size(png) == (640, 480)
        assert len(png) > 20_000, "a real scene, not a blank frame"
        with pytest.raises(ValueError):
            b.render("ceiling")
    finally:
        b.close()
