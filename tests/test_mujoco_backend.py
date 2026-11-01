"""MuJoCo backend tests. Skipped when MuJoCo or the Panda assets are not installed."""

from __future__ import annotations

from collections.abc import Callable

import pytest

pytest.importorskip("mujoco")

from tabletop.core.types import ErrorCode, Rect, SimError, Vec3
from tabletop.sim.backend import SimBackend
from tabletop.sim.mujoco_backend import MujocoBackend, panda_path
from tabletop.sim.predicates import evaluate, evaluate_all
from tabletop.sim.symbolic import FaultConfig, SymbolicBackend
from tabletop.skills import Skills

try:
    panda_path()
except FileNotFoundError:
    pytest.skip("Panda assets missing; run scripts/fetch_assets.py", allow_module_level=True)

pytestmark = pytest.mark.mujoco


@pytest.fixture(scope="module")
def shared() -> MujocoBackend:
    return MujocoBackend()


def _code(fn: Callable[..., object], *args: object) -> ErrorCode:
    with pytest.raises(SimError) as exc:
        fn(*args)
    return exc.value.code


def test_starts_at_home_with_objects_resting(shared: MujocoBackend) -> None:
    shared.reset(shared.spec)
    scene = shared.observe()
    assert evaluate(scene, "at_home()")
    assert all(o.support == "table" for o in scene.objects)


def test_refusals_match_symbolic_semantics(shared: MujocoBackend) -> None:
    shared.reset(shared.spec)
    assert _code(shared.pick, "white_bowl") == ErrorCode.NOT_GRASPABLE
    assert _code(shared.place_at, 0.4, 0.0) == ErrorCode.NOT_HOLDING
    assert _code(shared.move_to, Vec3(x=0.05, y=0.0, z=0.2), 0.25) == ErrorCode.UNREACHABLE
    shared.pick("red_cube")
    assert _code(shared.set_gripper, True) == ErrorCode.INVALID_STATE
    assert _code(shared.place_on, "yellow_sphere") == ErrorCode.UNSTABLE


SEQUENCES: list[tuple[list[tuple[str, tuple[object, ...]]], list[str]]] = [
    (
        [("pick", ("red_cube",)), ("place_on", ("white_bowl",))],
        ["in(red_cube, white_bowl)", "gripper_empty()"],
    ),
    (
        [("pick", ("blue_cube",)), ("place_on", ("green_cube",)), ("pick", ("red_cube",))],
        ["on(blue_cube, green_cube)", "held(red_cube)", "not clear(green_cube)"],
    ),
    (
        [("pick", ("yellow_sphere",)), ("place_at", (0.35, 0.0)), ("home", ())],
        ["on_table(yellow_sphere)", "at_home()"],
    ),
]


@pytest.mark.parametrize(("calls", "goals"), SEQUENCES)
def test_parity_with_symbolic_backend(
    shared: MujocoBackend, calls: list[tuple[str, tuple[object, ...]]], goals: list[str]
) -> None:
    """The same calls must leave both backends in the same symbolic state."""
    shared.reset(shared.spec)
    backends: list[SimBackend] = [SymbolicBackend(shared.spec), shared]
    for b in backends:
        for name, args in calls:
            getattr(b, name)(*args)
    results = [evaluate_all(b.observe(), goals) for b in backends]
    assert results[0] == results[1] == dict.fromkeys(goals, True)


def test_obstructed_after_physical_stack(shared: MujocoBackend) -> None:
    shared.reset(shared.spec)
    shared.pick("blue_cube")
    shared.place_on("green_cube")
    assert _code(shared.pick, "green_cube") == ErrorCode.OBSTRUCTED


def test_injected_grasp_failure() -> None:
    b = MujocoBackend(faults=FaultConfig(grasp_fail_rate=1.0))
    assert _code(b.pick, "red_cube") == ErrorCode.GRASP_FAILED
    scene = b.observe()
    assert scene.gripper.holding is None
    assert evaluate(scene, "on_table(red_cube)")


def test_injected_place_failure_is_detected_from_physics() -> None:
    b = MujocoBackend(faults=FaultConfig(place_fail_rate=1.0))
    b.pick("blue_cube")
    assert _code(b.place_on, "green_cube") == ErrorCode.UNSTABLE
    scene = b.observe()
    assert not evaluate(scene, "on(blue_cube, green_cube)")
    assert scene.gripper.holding is None


def test_unreachable_area_fault() -> None:
    blocked = Rect(x_min=0.35, x_max=0.45, y_min=0.10, y_max=0.20)
    b = MujocoBackend(faults=FaultConfig(unreachable_areas=[blocked]))
    assert _code(b.pick, "red_cube") == ErrorCode.UNREACHABLE


def test_skill_layer_drives_mujoco(shared: MujocoBackend) -> None:
    shared.reset(shared.spec)
    s = Skills(shared)
    assert s.call("pick", {"object_id": "green_cube"}).ok
    r = s.call("place", {"target": "left"})
    assert r.ok, r
    green = shared.observe().get("green_cube")
    assert green is not None and shared.spec.regions["left"].contains(green.position.x, green.position.y)
    assert (
        s.call("move_to", {"position": {"x": 0.7, "y": 0.4, "z": 0.2}}).error_code == ErrorCode.FORBIDDEN_ZONE
    )
