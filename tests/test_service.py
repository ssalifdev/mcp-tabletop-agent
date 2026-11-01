"""The FastAPI service: runs, live events, approvals over WebSocket, stop, auth."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tabletop.agent.llm import LLMResponse, ScriptedLLM, call, reply
from tabletop.service.app import Service, create_app
from tabletop.sim.predicates import evaluate
from tabletop.sim.scenes import ObjectSpec, SceneSpec
from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import Skills
from tests.test_agent import RED_IN_BOWL, do, plan

CAUTION = SceneSpec(
    objects=[
        ObjectSpec(kind="cube", color="red", x=0.55, y=0.28),
        ObjectSpec(kind="bowl", color="white", x=0.60, y=-0.22),
    ]
)
PICK_PLACE = (call("pick", object_id="red_cube"), call("place", target="white_bowl"))
Script = Callable[[], Any]  # returns a list of replies or a model function


def make(
    script: Script, spec: SceneSpec | None = None, token: str | None = None, **kw: Any
) -> tuple[TestClient, Service]:
    skills = Skills(SymbolicBackend(spec))
    service = Service(skills, lambda: ScriptedLLM(script()), **kw)
    return TestClient(create_app(service, token)), service


def scripted(*responses: LLMResponse) -> Script:
    return lambda: list(responses)


def wait_done(client: TestClient, run_id: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
    for _ in range(250):
        body: dict[str, Any] = client.get(f"/runs/{run_id}", headers=headers).json()
        if body["status"] != "running":
            return body
        time.sleep(0.02)
    raise AssertionError("run did not finish")


@pytest.fixture
def gate() -> Iterator[threading.Event]:
    """Release this to let a blocked model continue."""
    ev = threading.Event()
    yield ev
    ev.set()


def blocking(gate: threading.Event) -> Script:
    def model(*_: Any) -> LLMResponse:
        gate.wait(5)
        return reply(call("refuse", reason="released"))

    return lambda: model


# ------------------------------------------------------------------- basics
def test_health_scene_and_a_run() -> None:
    client, service = make(scripted(plan(("red", RED_IN_BOWL)), *do(*PICK_PLACE)))
    assert client.get("/health").json() == {"ok": True, "backend": "symbolic", "busy": False}
    assert {o["id"] for o in client.get("/scene").json()["objects"]} >= {"red_cube", "white_bowl"}

    r = client.post("/runs", json={"instruction": "put the red cube in the white bowl"})
    assert r.status_code == 202
    body = wait_done(client, r.json()["run_id"])
    assert body["status"] == "succeeded" and body["counters"]["tool_calls"] == 2
    kinds = [e.get("kind") for e in body["events"] if e["type"] == "event"]
    assert kinds[0] == "run_started" and "run_finished" in kinds
    assert body["events"][-1] == {
        "type": "done",
        "status": "succeeded",
        "outcome": "goal verified in the scene",
    }
    assert evaluate(service.skills.backend.observe(), "in(red_cube, white_bowl)")
    assert [x["run_id"] for x in client.get("/runs").json()] == [body["run_id"]]


def test_one_run_at_a_time(gate: threading.Event) -> None:
    client, _ = make(blocking(gate))
    first = client.post("/runs", json={"instruction": "a"}).json()["run_id"]
    assert client.get("/health").json()["busy"] is True
    second = client.post("/runs", json={"instruction": "b"})
    assert second.status_code == 409 and first in second.json()["detail"]
    gate.set()
    wait_done(client, first)
    assert client.post("/runs", json={"instruction": "c"}).status_code == 202


def test_invalid_requests() -> None:
    client, _ = make(scripted())
    assert client.post("/runs", json={"instruction": ""}).status_code == 422
    assert client.post("/runs", json={"instruction": "x", "approve": "maybe"}).status_code == 422
    assert client.get("/runs/nope").status_code == 404


# -------------------------------------------------------------- websocket
def test_websocket_streams_events_and_takes_approvals() -> None:
    client, service = make(scripted(plan(("red", RED_IN_BOWL)), *do(*PICK_PLACE)), spec=CAUTION)
    run_id = client.post("/runs", json={"instruction": "red cube in the bowl", "approve": "ask"}).json()[
        "run_id"
    ]
    seen: list[dict[str, Any]] = []
    with client.websocket_connect(f"/runs/{run_id}/events") as ws:
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg["type"] == "approval_request":
                assert msg["request"]["zone"] == "caution_zone" and msg["request"]["action"] == "pick"
                ws.send_json({"type": "approval", "id": msg["id"], "approved": True, "note": "looks fine"})
            if msg["type"] == "done":
                break
    assert seen[-1]["status"] == "succeeded"
    resolved = next(m for m in seen if m["type"] == "approval_resolved")
    assert resolved["approved"] and resolved["note"] == "looks fine"
    assert evaluate(service.skills.backend.observe(), "in(red_cube, white_bowl)")


def test_late_websocket_gets_the_full_history() -> None:
    client, _ = make(scripted(reply(call("refuse", reason="no"))))
    run_id = client.post("/runs", json={"instruction": "x"}).json()["run_id"]
    wait_done(client, run_id)
    msgs: list[dict[str, Any]] = []
    with client.websocket_connect(f"/runs/{run_id}/events") as ws:
        while not msgs or msgs[-1]["type"] != "done":
            msgs.append(ws.receive_json())
    assert msgs[0]["kind"] == "run_started" and msgs[-1]["status"] == "refused"


def test_unanswered_approval_times_out_to_no() -> None:
    client, service = make(
        scripted(
            plan(("red", RED_IN_BOWL)),
            reply(call("pick", object_id="red_cube")),
            reply(call("escalate", reason="declined")),
        ),
        spec=CAUTION,
        approval_timeout_s=0.2,
    )
    run_id = client.post("/runs", json={"instruction": "red in bowl", "approve": "ask"}).json()["run_id"]
    body = wait_done(client, run_id)
    assert body["status"] == "escalated"
    resolved = next(e for e in body["events"] if e["type"] == "approval_resolved")
    assert not resolved["approved"] and "no answer" in resolved["note"]
    assert evaluate(service.skills.backend.observe(), "on_table(red_cube)")


def test_approval_over_http_post() -> None:
    client, _ = make(scripted(plan(("red", RED_IN_BOWL)), *do(*PICK_PLACE)), spec=CAUTION)
    run_id = client.post("/runs", json={"instruction": "red in bowl"}).json()["run_id"]
    pending: list[str] = []
    for _ in range(250):
        pending = client.get(f"/runs/{run_id}").json()["pending_approvals"]
        if pending:
            break
        time.sleep(0.02)
    assert client.post(f"/runs/{run_id}/approvals/{pending[0]}", json={"approved": True}).json() == {
        "ok": True
    }
    assert wait_done(client, run_id)["status"] == "succeeded"
    assert client.post(f"/runs/{run_id}/approvals/{pending[0]}", json={"approved": True}).status_code == 404


# -------------------------------------------------------------- stop/crash
def test_stop_cancels_and_sends_the_arm_home(gate: threading.Event) -> None:
    calls = {"n": 0}

    def model(*_: Any) -> LLMResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return plan(("red", RED_IN_BOWL))
        gate.wait(5)
        return reply(call("pick", object_id="red_cube"))

    client, service = make(lambda: model)
    run_id = client.post("/runs", json={"instruction": "red in bowl"}).json()["run_id"]
    for _ in range(250):
        if calls["n"] >= 2:
            break
        time.sleep(0.02)
    assert client.post(f"/runs/{run_id}/stop").json()["stopping"] is True
    gate.set()
    body = wait_done(client, run_id)
    assert body["status"] == "cancelled"
    scene = service.skills.backend.observe()
    assert evaluate(scene, "at_home()") and evaluate(scene, "on_table(red_cube)")


def test_a_crashing_run_does_not_take_the_service_down() -> None:
    def broken(*_: Any) -> LLMResponse:
        raise RuntimeError("model client bug")

    client, _ = make(lambda: broken)
    run_id = client.post("/runs", json={"instruction": "x"}).json()["run_id"]
    body = wait_done(client, run_id)
    assert body["status"] == "crashed" and "model client bug" in body["outcome"]
    assert client.get("/health").json()["busy"] is False


# -------------------------------------------------------------------- auth
def test_bearer_token_is_enforced() -> None:
    client, _ = make(scripted(reply(call("refuse", reason="no"))), token="t0k")
    assert client.get("/health").status_code == 200, "health stays open for probes"
    assert client.get("/scene").status_code == 401
    assert (
        client.post("/runs", json={"instruction": "x"}, headers={"Authorization": "Bearer nope"}).status_code
        == 401
    )
    ok = {"Authorization": "Bearer t0k"}
    run_id = client.post("/runs", json={"instruction": "x"}, headers=ok).json()["run_id"]
    wait_done(client, run_id, headers=ok)
    # The handshake is refused without the token.
    with pytest.raises(Exception), client.websocket_connect(f"/runs/{run_id}/events") as ws:  # noqa: B017
        ws.receive_json()
    with client.websocket_connect(f"/runs/{run_id}/events?token=t0k") as ws:
        assert ws.receive_json()["kind"] == "run_started"
