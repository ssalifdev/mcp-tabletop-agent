"""MCP server over the skill layer.

Every tool is a thin wrapper around `Skills.call`, so validation, guardrails
and error codes are identical whether the agent runs in-process or over MCP.

Approvals: restricted-zone approvals can only be granted with the shared secret
TABLETOP_APPROVAL_TOKEN, which the agent harness holds and the model never sees
(the model's tool list comes from TOOL_SPECS, not from this server). Without the
variable the grant tool is not registered at all.

Run:  tabletop-skills-mcp                                   (stdio)
      tabletop-skills-mcp --http --host 0.0.0.0 --port 8765
Env:  TABLETOP_BACKEND=symbolic|mujoco, TABLETOP_SEED, TABLETOP_GRASP_FAIL_RATE,
      TABLETOP_PLACE_FAIL_RATE, TABLETOP_APPROVAL_TOKEN,
      TABLETOP_ALLOWED_HOSTS (comma-separated Host headers, e.g. "sim:*,localhost:*")
"""

from __future__ import annotations

import argparse
import hmac
import os
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from tabletop.core.types import XY, Vec3
from tabletop.sim.backend import SimBackend
from tabletop.sim.scenes import default_spec, random_spec
from tabletop.sim.symbolic import FaultConfig, SymbolicBackend
from tabletop.skills.schemas import TOOL_SPECS
from tabletop.skills.skills import Skills

INSTRUCTIONS = (
    "Tools for a simulated robot arm on a tabletop. Call get_scene first. Objects are referred to by id. "
    "Every tool returns {ok, data, error_code, message}; on failure, read error_code before retrying."
)


GRANT_TOOL = "grant_approval"


def build_server(skills: Skills, approval_token: str | None = None) -> MCPServer:
    server: MCPServer = MCPServer("tabletop-skills", instructions=INSTRUCTIONS)

    def _call(name: str, **args: Any) -> dict[str, Any]:
        clean = {k: v for k, v in args.items() if v is not None}
        return skills.call(name, clean).model_dump(mode="json")

    def get_scene() -> dict[str, Any]:
        return _call("get_scene")

    def move_to(
        location: str | None = None, position: Vec3 | None = None, speed: float = 0.25
    ) -> dict[str, Any]:
        return _call(
            "move_to",
            location=location,
            position=position.model_dump() if position else None,
            speed=speed,
        )

    def pick(object_id: str, grasp_offset: XY | None = None) -> dict[str, Any]:
        return _call(
            "pick", object_id=object_id, grasp_offset=grasp_offset.model_dump() if grasp_offset else None
        )

    def place(target: str | None = None, position: XY | None = None) -> dict[str, Any]:
        return _call("place", target=target, position=position.model_dump() if position else None)

    def open_gripper() -> dict[str, Any]:
        return _call("open_gripper")

    def close_gripper() -> dict[str, Any]:
        return _call("close_gripper")

    def go_home() -> dict[str, Any]:
        return _call("go_home")

    for fn in (get_scene, move_to, pick, place, open_gripper, close_gripper, go_home):
        server.add_tool(fn, name=fn.__name__, description=TOOL_SPECS[fn.__name__].description)

    if approval_token:

        def grant_approval(zone: str, action: str, token: str) -> dict[str, Any]:
            if not hmac.compare_digest(token.encode(), approval_token.encode()):
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGS",
                    "message": "invalid approval token",
                    "data": {},
                }
            if action not in ("move", "pick", "place"):
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGS",
                    "message": f"bad action {action!r}",
                    "data": {},
                }
            skills.approvals.grant(zone, action)  # type: ignore[arg-type]
            return {"ok": True, "error_code": None, "message": f"granted {action} in {zone}", "data": {}}

        server.add_tool(
            grant_approval,
            name=GRANT_TOOL,
            description="Harness only: grant a one-shot restricted-zone approval after a human said yes.",
        )
    return server


def transport_security_from_env() -> TransportSecuritySettings | None:
    hosts = [h.strip() for h in os.environ.get("TABLETOP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    if not hosts:
        return None
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=[f"http://{h}" for h in hosts],
    )


def backend_from_env() -> SimBackend:
    kind = os.environ.get("TABLETOP_BACKEND", "symbolic")
    seed_env = os.environ.get("TABLETOP_SEED")
    spec = random_spec(int(seed_env)) if seed_env else default_spec()
    faults = FaultConfig(
        grasp_fail_rate=float(os.environ.get("TABLETOP_GRASP_FAIL_RATE", "0")),
        place_fail_rate=float(os.environ.get("TABLETOP_PLACE_FAIL_RATE", "0")),
        seed=int(seed_env or 0),
    )
    if kind == "symbolic":
        return SymbolicBackend(spec, faults)
    if kind == "mujoco":
        from tabletop.sim.mujoco_backend import MujocoBackend  # optional dependency

        return MujocoBackend(spec, faults, viewer=os.environ.get("TABLETOP_VIEWER") == "1")
    raise SystemExit(f"unknown TABLETOP_BACKEND {kind!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--host", default=os.environ.get("TABLETOP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TABLETOP_PORT", "8765")))
    ns = parser.parse_args()
    server = build_server(Skills(backend_from_env()), os.environ.get("TABLETOP_APPROVAL_TOKEN") or None)
    if ns.http:
        security = transport_security_from_env()
        if security is not None:
            server.run("streamable-http", host=ns.host, port=ns.port, transport_security=security)
        else:
            server.run("streamable-http", host=ns.host, port=ns.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
