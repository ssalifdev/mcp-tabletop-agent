"""Edge/cloud split: the harness drives a skill server over MCP streamable HTTP."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn

from tabletop.agent.approval import ScriptedApprover
from tabletop.agent.llm import ScriptedLLM, call
from tabletop.agent.loop import Agent
from tabletop.core.types import ErrorCode
from tabletop.sim.predicates import evaluate
from tabletop.sim.scenes import ObjectSpec, SceneSpec
from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import Skills
from tabletop.skills_mcp.client import RemoteSkills, RemoteSkillsError
from tabletop.skills_mcp.server import build_server
from tests.test_agent import RED_IN_BOWL, do, plan

TOKEN = "test-approval-token"
CAUTION = SceneSpec(
    objects=[
        ObjectSpec(kind="cube", color="red", x=0.55, y=0.28),
        ObjectSpec(kind="bowl", color="white", x=0.60, y=-0.22),
    ]
)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port: int = s.getsockname()[1]
    s.close()
    return port


class SkillServer:
    def __init__(self, backend: SymbolicBackend) -> None:
        self.backend = backend
        self.port = _free_port()
        app = build_server(Skills(backend), approval_token=TOKEN).streamable_http_app()
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                break
            time.sleep(0.02)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


@pytest.fixture
def server() -> Iterator[SkillServer]:
    s = SkillServer(SymbolicBackend(CAUTION))
    yield s
    s.stop()


@pytest.fixture
def remote(server: SkillServer) -> Iterator[RemoteSkills]:
    r = RemoteSkills(server.url, approval_token=TOKEN, timeout=10)
    yield r
    r.close()


def test_remote_scene_matches_the_server(server: SkillServer, remote: RemoteSkills) -> None:
    assert remote.backend.observe() == server.backend.observe()


def test_invalid_calls_are_rejected_locally(remote: RemoteSkills) -> None:
    assert remote.call("pick", {}).error_code == ErrorCode.INVALID_ARGS
    r = remote.call("grant_approval", {"zone": "caution_zone", "action": "pick", "token": TOKEN})
    assert r.error_code == ErrorCode.INVALID_ARGS, "the model's tool path cannot reach the grant tool"


def test_approvals_need_the_token(server: SkillServer, remote: RemoteSkills) -> None:
    assert remote.call("pick", {"object_id": "red_cube"}).error_code == ErrorCode.APPROVAL_REQUIRED
    impostor = RemoteSkills(server.url, approval_token="guess", timeout=10)
    try:
        with pytest.raises(RemoteSkillsError, match="invalid approval token"):
            impostor.approvals.grant("caution_zone", "pick")
    finally:
        impostor.close()
    remote.approvals.grant("caution_zone", "pick")
    assert remote.call("pick", {"object_id": "red_cube"}).ok
    assert server.backend.observe().gripper.holding == "red_cube"


def test_the_agent_runs_unchanged_against_a_remote_robot(server: SkillServer, remote: RemoteSkills) -> None:
    approver = ScriptedApprover([True])
    llm = ScriptedLLM(
        [
            plan(("red", RED_IN_BOWL)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ]
    )
    state = Agent(llm, remote, approver=approver).run("red cube in the white bowl")  # type: ignore[arg-type]
    assert state.status == "succeeded", state.outcome
    assert len(approver.requests) == 1
    assert evaluate(server.backend.observe(), "in(red_cube, white_bowl)")


def test_a_lost_server_becomes_an_error_result_not_a_crash(server: SkillServer, remote: RemoteSkills) -> None:
    server.stop()
    r = remote.call("get_scene")
    assert r.error_code == ErrorCode.INTERNAL and "unreachable" in r.message


def test_unreachable_server_fails_fast() -> None:
    with pytest.raises(RemoteSkillsError):
        RemoteSkills(f"http://127.0.0.1:{_free_port()}/mcp", timeout=2)
