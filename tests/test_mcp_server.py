from __future__ import annotations

import asyncio
from typing import Any

from mcp import Client

from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import Skills
from tabletop.skills.schemas import TOOL_SPECS
from tabletop.skills_mcp.server import build_server


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_tools_match_specs() -> None:
    async def go() -> list[str]:
        async with Client(build_server(Skills(SymbolicBackend()))) as c:
            return [t.name for t in (await c.list_tools()).tools]

    assert sorted(_run(go())) == sorted(TOOL_SPECS)


def test_pick_place_over_mcp_mutates_the_shared_backend() -> None:
    backend = SymbolicBackend()

    async def go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        async with Client(build_server(Skills(backend))) as c:
            a = (await c.call_tool("pick", {"object_id": "red_cube"})).structured_content
            b = (await c.call_tool("place", {"target": "white_bowl"})).structured_content
            e = (await c.call_tool("pick", {"object_id": "white_bowl"})).structured_content
            return a, b, e

    picked, placed, err = _run(go())
    assert picked["ok"] and placed["ok"]
    assert err == {**err, "ok": False, "error_code": "NOT_GRASPABLE"}
    red = backend.observe().get("red_cube")
    assert red is not None and red.support == "white_bowl"


def test_schema_errors_over_mcp_are_errors_not_crashes() -> None:
    async def go() -> Any:
        async with Client(build_server(Skills(SymbolicBackend()))) as c:
            return await c.call_tool("pick", {})

    r = _run(go())
    assert r.is_error or not r.structured_content["ok"]
