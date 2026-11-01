"""The agent as a service: one robot, one instruction at a time, live events.

    POST /runs                       {"instruction": "...", "approve": "ask|auto|deny"} -> 202 {run_id}
                                     409 if the robot is busy with another run
    GET  /runs/{id}                  status, outcome, counters and every event so far
    POST /runs/{id}/stop             cancel; the arm is sent home without a model call
    POST /runs/{id}/approvals/{aid}  {"approved": true|false, "note": "..."}
    WS   /runs/{id}/events           replays past events, then streams new ones; accepts
                                     {"type": "approval", "id": ..., "approved": ..., "note": ...}
    GET  /scene, GET /health

Approvals in "ask" mode are pushed to WebSocket clients as approval_request
messages; with no answer before the timeout the answer is no.

Config (env): TABLETOP_SKILLS_URL (remote MCP skill server; otherwise an in-process
backend from TABLETOP_BACKEND etc.), TABLETOP_MODEL, TABLETOP_EFFORT, TABLETOP_ENGINE,
TABLETOP_APPROVAL_TIMEOUT, TABLETOP_STATE_DIR, TABLETOP_TRACE, TABLETOP_API_TOKEN
(if set, every request needs "Authorization: Bearer <token>"; WebSockets pass ?token=).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import os
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from tabletop.agent.approval import ApprovalDecision, ApprovalRequest, Approver, AutoApprover, DenyAll
from tabletop.agent.llm import LLMClient
from tabletop.agent.loop import Agent
from tabletop.agent.runtime import AgentConfig, EventHook
from tabletop.agent.state import Event, RunState
from tabletop.agent.tools import scene_view
from tabletop.core.types import Scene, ToolResult

MAX_KEPT_RUNS = 50
Message = dict[str, Any]


class SkillsLike(Protocol):
    """Skills or RemoteSkills."""

    backend: Any
    approvals: Any

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult: ...


class StartRun(BaseModel):
    instruction: str = Field(min_length=1, max_length=2000)
    approve: Literal["ask", "auto", "deny"] = "ask"


class Decision(BaseModel):
    approved: bool
    note: str = ""


# ------------------------------------------------------------------- runs
@dataclass
class Pending:
    request: ApprovalRequest
    answered: threading.Event = field(default_factory=threading.Event)
    decision: ApprovalDecision | None = None


@dataclass
class Run:
    id: str
    instruction: str
    approve: str
    status: str = "running"
    outcome: str = ""
    state: RunState | None = None
    agent: Agent | None = None
    events: list[Message] = field(default_factory=list)
    approvals: dict[str, Pending] = field(default_factory=dict)
    done: threading.Event = field(default_factory=threading.Event)
    _subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Message]]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def publish(self, msg: Message) -> None:
        """Called from the agent's worker thread; fans out to every WebSocket."""
        with self._lock:
            self.events.append(msg)
            subs = list(self._subs)
        for loop, q in subs:
            with contextlib.suppress(RuntimeError):  # that client's loop already closed
                loop.call_soon_threadsafe(q.put_nowait, msg)

    def subscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue[Message]) -> list[Message]:
        """Register for new messages and get the history, atomically (nothing lost or doubled)."""
        with self._lock:
            self._subs.append((loop, q))
            return list(self.events)

    def unsubscribe(self, q: asyncio.Queue[Message]) -> None:
        with self._lock:
            self._subs = [(lp, qq) for lp, qq in self._subs if qq is not q]

    def decide(self, approval_id: str, decision: ApprovalDecision) -> bool:
        p = self.approvals.get(approval_id)
        if p is None or p.answered.is_set():
            return False
        p.decision = decision
        p.answered.set()
        return True

    def summary(self) -> Message:
        c = self.state.counters.model_dump() if self.state else None
        return {
            "run_id": self.id,
            "instruction": self.instruction,
            "status": self.status,
            "outcome": self.outcome,
            "counters": c,
            "pending_approvals": list(self.approvals),
        }


class WebApprover:
    """Pushes approval requests to WebSocket clients and waits for an answer (default: no)."""

    def __init__(self, run: Run, timeout_s: float) -> None:
        self.run = run
        self.timeout_s = timeout_s

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        aid = uuid.uuid4().hex[:8]
        pending = Pending(req)
        self.run.approvals[aid] = pending
        self.run.publish(
            {
                "type": "approval_request",
                "id": aid,
                "timeout_s": self.timeout_s,
                "request": req.model_dump(mode="json"),
            }
        )
        if pending.answered.wait(self.timeout_s) and pending.decision is not None:
            decision = pending.decision
        else:
            decision = ApprovalDecision(
                approved=False, note=f"no answer within {self.timeout_s:.0f}s", approver="web"
            )
        self.run.approvals.pop(aid, None)
        self.run.publish({"type": "approval_resolved", "id": aid, **decision.model_dump()})
        return decision


class Busy(Exception):
    pass


class Service:
    """Owns the robot: at most one run at a time, a bounded history of past runs."""

    def __init__(
        self,
        skills: SkillsLike,
        make_llm: Callable[[], LLMClient],
        config: AgentConfig | None = None,
        engine: str = "custom",
        approval_timeout_s: float = 120.0,
        state_dir: Path | None = None,
        extra_hook: EventHook | None = None,
    ) -> None:
        self.skills = skills
        self.make_llm = make_llm
        self.config = config or AgentConfig()
        self.engine = engine
        self.approval_timeout_s = approval_timeout_s
        self.state_dir = state_dir
        self.extra_hook = extra_hook
        self.runs: OrderedDict[str, Run] = OrderedDict()
        self.active: Run | None = None
        self._lock = threading.Lock()

    def start(self, instruction: str, approve: str) -> Run:
        from tabletop.eval.runner import make_agent_class

        with self._lock:
            if self.active is not None and not self.active.done.is_set():
                raise Busy(self.active.id)
            run = Run(id=uuid.uuid4().hex[:12], instruction=instruction, approve=approve)
            approver: Approver = (
                AutoApprover()
                if approve == "auto"
                else DenyAll()
                if approve == "deny"
                else WebApprover(run, self.approval_timeout_s)
            )

            def on_event(state: RunState, ev: Event) -> None:
                run.publish({"type": "event", **ev.model_dump(mode="json")})
                if self.extra_hook is not None:
                    self.extra_hook(state, ev)

            run.agent = make_agent_class(self.engine)(
                self.make_llm(),
                self.skills,  # type: ignore[arg-type]  # Skills or RemoteSkills (same surface)
                self.config,
                on_event=on_event,
                state_dir=self.state_dir,
                approver=approver,
            )
            self.runs[run.id] = run
            while len(self.runs) > MAX_KEPT_RUNS:
                self.runs.popitem(last=False)
            self.active = run
        threading.Thread(target=self._work, args=(run,), daemon=True, name=f"run-{run.id}").start()
        return run

    def _work(self, run: Run) -> None:
        assert run.agent is not None
        try:
            state = run.agent.run(run.instruction, meta={"service_run": run.id, "engine": self.engine})
            run.state, run.status, run.outcome = state, state.status, state.outcome
        except Exception as e:  # a crash ends this run, never the service
            run.status, run.outcome = "crashed", f"{type(e).__name__}: {e}"
        finally:
            run.publish({"type": "done", "status": run.status, "outcome": run.outcome})
            run.done.set()

    def stop(self, run: Run) -> None:
        if run.agent is not None and not run.done.is_set():
            run.agent.cancel()
            for aid in list(run.approvals):  # unblock a run waiting on a human
                run.decide(aid, ApprovalDecision(approved=False, note="run stopped", approver="web"))

    def busy(self) -> bool:
        return self.active is not None and not self.active.done.is_set()


# -------------------------------------------------------------------- app
def create_app(service: Service, api_token: str | None = None) -> FastAPI:
    app = FastAPI(title="TableTop Agent", version="0.1.0")

    def _token_ok(given: str | None) -> bool:
        return api_token is None or (
            given is not None and hmac.compare_digest(given.encode(), api_token.encode())
        )

    def auth(authorization: str | None = Header(default=None)) -> None:
        given = authorization.removeprefix("Bearer ").strip() if authorization else None
        if not _token_ok(given):
            raise HTTPException(401, "missing or invalid bearer token")

    def get_run(run_id: str) -> Run:
        run = service.runs.get(run_id)
        if run is None:
            raise HTTPException(404, f"no run {run_id}")
        return run

    @app.get("/health")
    def health() -> Message:
        return {"ok": True, "backend": getattr(service.skills.backend, "name", "?"), "busy": service.busy()}

    @app.get("/scene", dependencies=[Depends(auth)])
    def scene() -> Message:
        s: Scene = service.skills.backend.observe()
        return scene_view(s)

    @app.post("/runs", status_code=202, dependencies=[Depends(auth)])
    def start(body: StartRun) -> Message:
        try:
            run = service.start(body.instruction, body.approve)
        except Busy as e:
            raise HTTPException(409, f"the robot is busy with run {e}") from None
        return {"run_id": run.id, "events": f"/runs/{run.id}/events"}

    @app.get("/runs", dependencies=[Depends(auth)])
    def list_runs() -> list[Message]:
        return [r.summary() for r in reversed(service.runs.values())]

    @app.get("/runs/{run_id}", dependencies=[Depends(auth)])
    def get(run_id: str) -> Message:
        run = get_run(run_id)
        return {**run.summary(), "events": list(run.events)}

    @app.post("/runs/{run_id}/stop", dependencies=[Depends(auth)])
    def stop(run_id: str) -> Message:
        run = get_run(run_id)
        service.stop(run)
        return {"run_id": run.id, "stopping": not run.done.is_set()}

    @app.post("/runs/{run_id}/approvals/{approval_id}", dependencies=[Depends(auth)])
    def approve(run_id: str, approval_id: str, body: Decision) -> Message:
        run = get_run(run_id)
        ok = run.decide(approval_id, ApprovalDecision(approved=body.approved, note=body.note, approver="web"))
        if not ok:
            raise HTTPException(404, f"no pending approval {approval_id}")
        return {"ok": True}

    @app.websocket("/runs/{run_id}/events")
    async def events(ws: WebSocket, run_id: str) -> None:
        if not _token_ok(ws.query_params.get("token")):
            await ws.close(code=4401)
            return
        run = service.runs.get(run_id)
        if run is None:
            await ws.close(code=4404)
            return
        await ws.accept()
        q: asyncio.Queue[Message] = asyncio.Queue()
        history = run.subscribe(asyncio.get_running_loop(), q)

        async def receive() -> None:
            with contextlib.suppress(WebSocketDisconnect):
                while True:
                    msg = await ws.receive_json()
                    if msg.get("type") == "approval" and "id" in msg:
                        run.decide(
                            str(msg["id"]),
                            ApprovalDecision(
                                approved=bool(msg.get("approved")),
                                note=str(msg.get("note", "")),
                                approver="web",
                            ),
                        )

        receiver = asyncio.create_task(receive())
        try:
            for m in history:
                await ws.send_json(m)
            if any(m["type"] == "done" for m in history):
                return
            while True:
                m = await q.get()
                await ws.send_json(m)
                if m["type"] == "done":
                    return
        except WebSocketDisconnect:
            pass
        finally:
            run.unsubscribe(q)
            receiver.cancel()
            with contextlib.suppress(Exception):
                await ws.close()

    return app


# ------------------------------------------------------------- from env
def service_from_env() -> tuple[Service, str | None]:
    from tabletop.agent.llm import AnthropicClient

    url = os.environ.get("TABLETOP_SKILLS_URL")
    skills: SkillsLike
    if url:
        from tabletop.skills_mcp.client import RemoteSkills

        skills = RemoteSkills(url)
    else:
        from tabletop.skills import Skills
        from tabletop.skills_mcp.server import backend_from_env

        skills = Skills(backend_from_env())
    model = os.environ.get("TABLETOP_MODEL", "claude-opus-5-5")
    effort = os.environ.get("TABLETOP_EFFORT", "medium")
    hook: EventHook | None = None
    if os.environ.get("TABLETOP_TRACE"):
        from tabletop.obs.tracing import JsonlTracer

        hook = JsonlTracer(Path(os.environ["TABLETOP_TRACE"])).hook
    state_dir = os.environ.get("TABLETOP_STATE_DIR")
    service = Service(
        skills,
        lambda: AnthropicClient(model=model, effort=effort),  # type: ignore[arg-type]
        engine=os.environ.get("TABLETOP_ENGINE", "custom"),
        approval_timeout_s=float(os.environ.get("TABLETOP_APPROVAL_TIMEOUT", "120")),
        state_dir=Path(state_dir) if state_dir else None,
        extra_hook=hook,
    )
    return service, os.environ.get("TABLETOP_API_TOKEN") or None


def app_from_env() -> FastAPI:
    """uvicorn factory: `uvicorn tabletop.service.app:app_from_env --factory`."""
    service, token = service_from_env()
    return create_app(service, token)


def main() -> None:
    import uvicorn

    from tabletop.agent.cli import _load_dotenv

    _load_dotenv()
    uvicorn.run(
        app_from_env(),
        host=os.environ.get("TABLETOP_HOST", "127.0.0.1"),
        port=int(os.environ.get("TABLETOP_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
