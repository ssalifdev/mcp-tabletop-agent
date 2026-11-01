"""Drive a remote robot through its MCP skill server, as a drop-in for `Skills`.

This is the edge/cloud split: the sim (or robot) and its skill server run on the
"edge"; the agent harness runs anywhere and talks to it over MCP. The harness
code does not change: RemoteSkills offers the same `call`, `backend.observe()`
and `approvals.grant()` surface as the in-process Skills.

* Arguments are validated locally first, so malformed calls never leave the box
  and come back with the same INVALID_ARGS messages as in-process.
* Only the skill tools in TOOL_SPECS can be called through `call`; the
  token-protected `grant_approval` tool is reachable only via `approvals.grant`,
  which the harness uses after a human says yes.
* Network failures become INTERNAL results (retried once by the recovery policy),
  never exceptions in the middle of a run.

MCP's Python client is async; the harness is synchronous. One background event
loop holds a single long-lived MCP session for the lifetime of this object.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Any

from mcp import Client
from pydantic import ValidationError

from tabletop.core.types import ErrorCode, Scene, SimError, ToolResult
from tabletop.skills.schemas import TOOL_SPECS
from tabletop.skills.skills import _format_validation
from tabletop.skills_mcp.server import GRANT_TOOL

CONNECT_TIMEOUT_S = 15.0
logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per MCP request is noise


class RemoteSkillsError(RuntimeError):
    pass


class _Session:
    """One MCP client session living in its own thread and event loop."""

    def __init__(self, target: Any, timeout: float) -> None:
        self.timeout = timeout
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._client: Client | None = None
        self._stop: asyncio.Event | None = None
        self._thread = threading.Thread(target=self._run, args=(target,), daemon=True, name="mcp-session")
        self._thread.start()
        if not self._ready.wait(CONNECT_TIMEOUT_S):
            raise RemoteSkillsError(f"timed out connecting to the skill server at {target}")
        if self._error is not None:
            raise RemoteSkillsError(f"cannot connect to the skill server at {target}: {self._error}")

    def _run(self, target: Any) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve(target))

    async def _serve(self, target: Any) -> None:
        # The client is entered and exited in this one task, as anyio requires.
        self._stop = asyncio.Event()
        try:
            async with Client(target, read_timeout_seconds=self.timeout) as client:
                self._client = client
                self._ready.set()
                await self._stop.wait()
        except BaseException as e:
            self._error = e
            self._ready.set()

    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        if self._client is None:
            raise RemoteSkillsError("not connected")
        fut = asyncio.run_coroutine_threadsafe(self._client.call_tool(name, args), self._loop)
        return fut.result(self.timeout + 5)

    def close(self) -> None:
        if self._stop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(timeout=5)


def _to_result(raw: Any) -> ToolResult:
    data = getattr(raw, "structured_content", None)
    if isinstance(data, dict) and "ok" in data:
        return ToolResult.model_validate(data)
    text = " ".join(getattr(c, "text", "") for c in getattr(raw, "content", []) or [])
    return ToolResult.failure(ErrorCode.INTERNAL, f"skill server error: {text or 'no result'}")


class RemoteBackend:
    """Read-only view of the remote world, so Runtime.observe() works unchanged."""

    name = "remote"

    def __init__(self, skills: RemoteSkills) -> None:
        self._skills = skills

    def observe(self) -> Scene:
        r = self._skills.call("get_scene")
        if not r.ok:
            raise SimError(ErrorCode.INTERNAL, f"cannot observe the remote scene: {r.message}")
        return Scene.model_validate(r.data)


class RemoteApprovals:
    """Grants go to the skill server, authenticated with the shared approval token."""

    def __init__(self, session: _Session, token: str | None) -> None:
        self._session = session
        self._token = token

    def grant(self, zone: str, action: str, uses: int = 1) -> None:
        if not self._token:
            raise RemoteSkillsError("TABLETOP_APPROVAL_TOKEN is not set; remote approvals are impossible")
        for _ in range(uses):
            raw = self._session.call_tool(GRANT_TOOL, {"zone": zone, "action": action, "token": self._token})
            r = _to_result(raw)
            if not r.ok:
                raise RemoteSkillsError(f"approval grant refused: {r.message}")

    def outstanding(self) -> dict[str, int]:
        return {}  # held on the skill server; not queryable remotely


class RemoteSkills:
    def __init__(self, target: Any, approval_token: str | None = None, timeout: float = 60.0) -> None:
        """target: an MCP URL such as http://sim:8765/mcp (or an in-process server, for tests)."""
        self._session = _Session(target, timeout)
        self.backend = RemoteBackend(self)
        self.approvals = RemoteApprovals(
            self._session, approval_token or os.environ.get("TABLETOP_APPROVAL_TOKEN")
        )
        self.on_call = None

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        args = args or {}
        spec = TOOL_SPECS.get(name)
        if spec is None:
            return ToolResult.failure(
                ErrorCode.INVALID_ARGS, f"unknown tool {name!r}; available: {', '.join(TOOL_SPECS)}"
            )
        try:
            spec.args_model.model_validate(args)
        except ValidationError as err:
            return ToolResult.failure(ErrorCode.INVALID_ARGS, _format_validation(err))
        try:
            return _to_result(self._session.call_tool(name, args))
        except Exception as e:  # network or protocol trouble: a result, not a crash
            return ToolResult.failure(
                ErrorCode.INTERNAL, f"skill server unreachable: {type(e).__name__}: {e}"
            )

    def close(self) -> None:
        self._session.close()
