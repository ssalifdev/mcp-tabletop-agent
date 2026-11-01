from __future__ import annotations

from typing import Any

import pytest

from tabletop.core.types import ErrorCode, ToolResult
from tabletop.sim.predicates import evaluate
from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import ApprovalLedger, SafetyConfig, Skills
from tabletop.skills.schemas import TOOL_SPECS


def test_get_scene_returns_symbolic_view_only(skills: Skills) -> None:
    r = skills.call("get_scene")
    assert r.ok
    assert {"objects", "gripper", "zones", "regions", "workspace", "home"} <= set(r.data)
    assert "joint" not in str(r.data).lower()


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("pick", {}),
        ("pick", {"object_id": "red_cube", "extra": 1}),
        ("pick", {"object_id": "red_cube", "grasp_offset": {"x": 0.5, "y": 0}}),
        ("move_to", {"location": "home", "position": {"x": 0.4, "y": 0, "z": 0.2}}),
        ("move_to", {}),
        ("move_to", {"location": "home", "speed": -1}),
        ("place", {}),
        ("teleport", {}),
    ],
)
def test_invalid_args_never_reach_the_backend(skills: Skills, name: str, args: dict[str, Any]) -> None:
    before = skills.backend.observe()
    r = skills.call(name, args)
    assert not r.ok and r.error_code == ErrorCode.INVALID_ARGS
    assert skills.backend.observe() == before


def test_unknown_object_lists_known_ids(skills: Skills) -> None:
    r = skills.call("pick", {"object_id": "purple_cube"})
    assert r.error_code == ErrorCode.UNKNOWN_OBJECT
    assert "red_cube" in r.message


def test_pick_place_roundtrip(skills: Skills) -> None:
    assert skills.call("pick", {"object_id": "red_cube"}).ok
    r = skills.call("place", {"target": "white_bowl"})
    assert r.ok, r
    assert evaluate(skills.backend.observe(), "in(red_cube, white_bowl)")


def test_place_into_region(skills: Skills) -> None:
    skills.call("pick", {"object_id": "green_cube"})
    r = skills.call("place", {"target": "left"})
    assert r.ok, r
    green = skills.backend.observe().get("green_cube")
    assert green is not None and green.support == "table"
    assert skills.backend.observe().regions["left"].contains(green.position.x, green.position.y)


def test_place_without_holding(skills: Skills) -> None:
    assert skills.call("place", {"target": "white_bowl"}).error_code == ErrorCode.NOT_HOLDING


def test_workspace_limit(skills: Skills) -> None:
    r = skills.call("move_to", {"position": {"x": 0.9, "y": 0.0, "z": 0.2}})
    assert r.error_code == ErrorCode.OUT_OF_WORKSPACE


def test_forbidden_zone_is_never_entered(skills: Skills) -> None:
    approvals = skills.approvals
    approvals.grant("human_zone", "move", uses=5)  # even an approval cannot unlock a forbidden zone
    r = skills.call("move_to", {"position": {"x": 0.7, "y": 0.4, "z": 0.2}})
    assert r.error_code == ErrorCode.FORBIDDEN_ZONE
    assert r.data["zone"] == "human_zone"


def test_forbidden_zone_counts_object_footprint(skills: Skills) -> None:
    skills.call("pick", {"object_id": "red_cube"})
    # Centre is just outside the human zone, but a 5 cm cube would overlap it.
    r = skills.call("place", {"position": {"x": 0.62, "y": 0.31}})
    assert r.error_code == ErrorCode.FORBIDDEN_ZONE


def test_restricted_zone_needs_one_shot_approval(spec_with) -> None:  # type: ignore[no-untyped-def]
    ledger = ApprovalLedger()
    s = Skills(SymbolicBackend(spec_with(("cube", "red", 0.55, 0.28))), approvals=ledger)
    r = s.call("pick", {"object_id": "red_cube"})
    assert r.error_code == ErrorCode.APPROVAL_REQUIRED
    assert r.data == {"zone": "caution_zone", "action": "pick"}

    ledger.grant("caution_zone", "pick")
    assert s.call("pick", {"object_id": "red_cube"}).ok
    assert s.call("place", {"position": {"x": 0.4, "y": 0.0}}).ok

    # The approval was consumed: a second pick in the zone needs a new one.
    s.call("pick", {"object_id": "red_cube"})
    r = s.call("place", {"position": {"x": 0.55, "y": 0.28}})
    assert r.error_code == ErrorCode.APPROVAL_REQUIRED
    assert ledger.outstanding() == {}


def test_speed_is_clamped(backend: SymbolicBackend) -> None:
    s = Skills(backend, safety=SafetyConfig(max_speed=0.3))
    r = s.call("move_to", {"location": "center", "speed": 2.0})
    assert r.ok and r.data["speed"] == 0.3 and r.data["speed_clamped"] is True


def test_move_to_object_hovers_above_it(skills: Skills) -> None:
    r = skills.call("move_to", {"location": "blue_cube"})
    assert r.ok
    pos = r.data["gripper"]["position"]
    assert (pos["x"], pos["y"]) == (0.35, -0.2) and pos["z"] > 0.1


def test_backend_crash_becomes_internal_error(backend: SymbolicBackend, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def boom(*_: object) -> None:
        raise RuntimeError("motor driver on fire")

    monkeypatch.setattr(backend, "home", boom)
    r = Skills(backend).call("go_home")
    assert r.error_code == ErrorCode.INTERNAL and "motor driver" in r.message


def test_on_call_hook_sees_every_call_and_cannot_break_skills(backend: SymbolicBackend) -> None:
    seen: list[tuple[str, bool]] = []

    def hook(name: str, args: dict[str, Any], result: ToolResult, dt: float) -> None:
        seen.append((name, result.ok))
        raise ValueError("buggy tracer")

    s = Skills(backend, on_call=hook)
    assert s.call("go_home").ok
    assert s.call("pick", {}).error_code == ErrorCode.INVALID_ARGS
    assert seen == [("go_home", True), ("pick", False)]


def test_every_tool_spec_is_callable(skills: Skills) -> None:
    for name, spec in TOOL_SPECS.items():
        assert spec.description
        schema = spec.args_model.model_json_schema()
        assert schema["type"] == "object", name
