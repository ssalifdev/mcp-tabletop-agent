from __future__ import annotations

import itertools
import math

import pytest

from tabletop.core.types import ErrorCode, Rect, SimError, Vec3
from tabletop.sim import geometry as g
from tabletop.sim.predicates import evaluate
from tabletop.sim.scenes import build_objects, random_spec
from tabletop.sim.symbolic import SymbolicBackend
from tests.conftest import make_backend


def _code(fn: object, *args: object) -> ErrorCode:
    with pytest.raises(SimError) as exc:
        fn(*args)  # type: ignore[operator]
    return exc.value.code


def test_default_scene_ids(backend: SymbolicBackend) -> None:
    ids = [o.id for o in backend.observe().objects]
    assert ids == ["red_cube", "green_cube", "blue_cube", "yellow_sphere", "white_bowl", "black_bowl"]


def test_pick_and_place_in_bowl(backend: SymbolicBackend) -> None:
    backend.pick("red_cube")
    assert evaluate(backend.observe(), "held(red_cube)")
    backend.place_on("white_bowl")
    scene = backend.observe()
    assert evaluate(scene, "in(red_cube, white_bowl)")
    assert evaluate(scene, "gripper_empty()")


def test_stack_then_lower_cube_is_obstructed(backend: SymbolicBackend) -> None:
    backend.pick("blue_cube")
    backend.place_on("green_cube")
    scene = backend.observe()
    assert evaluate(scene, "on(blue_cube, green_cube)")
    blue, green = scene.get("blue_cube"), scene.get("green_cube")
    assert blue and green and math.isclose(blue.position.z, green.position.z + 0.05)
    assert _code(backend.pick, "green_cube") == ErrorCode.OBSTRUCTED


def test_bowls_are_not_graspable(backend: SymbolicBackend) -> None:
    assert _code(backend.pick, "white_bowl") == ErrorCode.NOT_GRASPABLE


def test_nothing_rests_on_a_sphere(backend: SymbolicBackend) -> None:
    backend.pick("red_cube")
    assert _code(backend.place_on, "yellow_sphere") == ErrorCode.UNSTABLE
    assert evaluate(backend.observe(), "held(red_cube)"), "a refused place must leave the object held"


def test_large_on_small_is_unstable(spec_with) -> None:  # type: ignore[no-untyped-def]
    b = SymbolicBackend(spec_with(("cube", "red", 0.4, 0.1, "large"), ("cube", "blue", 0.4, -0.1, "small")))
    b.pick("red_cube")
    assert _code(b.place_on, "blue_cube") == ErrorCode.UNSTABLE


def test_bowl_capacity(spec_with) -> None:  # type: ignore[no-untyped-def]
    cubes = [("cube", c, 0.3 + 0.08 * i, -0.2) for i, c in enumerate(["red", "green", "blue", "orange"])]
    b = SymbolicBackend(spec_with(("bowl", "white", 0.5, 0.15), *cubes))
    for color in ["red", "green", "blue"]:
        b.pick(f"{color}_cube")
        b.place_on("white_bowl")
    b.pick("orange_cube")
    assert _code(b.place_on, "white_bowl") == ErrorCode.COLLISION


def test_stack_height_limit(spec_with) -> None:  # type: ignore[no-untyped-def]
    cubes = [("cube", c, 0.3 + 0.08 * i, -0.2) for i, c in enumerate(["red", "green", "blue", "orange"])]
    b = SymbolicBackend(spec_with(*cubes))
    for top, bottom in [("green", "red"), ("blue", "green")]:
        b.pick(f"{top}_cube")
        b.place_on(f"{bottom}_cube")
    b.pick("orange_cube")
    assert _code(b.place_on, "blue_cube") == ErrorCode.UNSTABLE


def test_place_at_collision_and_success(backend: SymbolicBackend) -> None:
    backend.pick("red_cube")
    green = backend.observe().get("green_cube")
    assert green is not None
    assert _code(backend.place_at, green.position.x, green.position.y) == ErrorCode.COLLISION
    placed = backend.place_at(0.30, 0.0)
    assert placed.support == "table" and placed.position.x == pytest.approx(0.30)


def test_injected_grasp_failure_leaves_world_unchanged(spec_with) -> None:  # type: ignore[no-untyped-def]
    b = make_backend(spec_with(("cube", "red", 0.4, 0.1)), grasp_fail_rate=1.0)
    before = b.observe().get("red_cube")
    assert _code(b.pick, "red_cube") == ErrorCode.GRASP_FAILED
    scene = b.observe()
    assert scene.get("red_cube") == before
    assert scene.gripper.holding is None


def test_fault_sequence_is_deterministic_per_seed(spec_with) -> None:  # type: ignore[no-untyped-def]
    def run(seed: int) -> list[bool]:
        b = make_backend(spec_with(("cube", "red", 0.4, 0.1)), grasp_fail_rate=0.5, seed=seed)
        outcomes = []
        for _ in range(20):
            try:
                b.pick("red_cube")
                b.place_at(0.4, 0.1)
                outcomes.append(True)
            except SimError:
                outcomes.append(False)
        return outcomes

    assert run(7) == run(7)
    assert run(7) != run(8)
    assert 0 < sum(run(7)) < 20


def test_injected_place_failure_drops_object_on_table(backend: SymbolicBackend) -> None:
    backend.faults = backend.faults.model_copy(update={"place_fail_rate": 1.0})
    backend.pick("blue_cube")
    assert _code(backend.place_on, "green_cube") == ErrorCode.UNSTABLE
    scene = backend.observe()
    assert evaluate(scene, "on_table(blue_cube)")
    assert evaluate(scene, "gripper_empty()")
    assert evaluate(scene, "clear(green_cube)")


def test_unreachable_area_and_reach_limit(spec_with) -> None:  # type: ignore[no-untyped-def]
    blocked = Rect(x_min=0.35, x_max=0.45, y_min=0.05, y_max=0.15)
    b = make_backend(spec_with(("cube", "red", 0.4, 0.1)), unreachable_areas=[blocked])
    assert _code(b.pick, "red_cube") == ErrorCode.UNREACHABLE
    assert _code(b.move_to, Vec3(x=0.05, y=0.0, z=0.2), 0.2) == ErrorCode.UNREACHABLE


def test_cannot_open_gripper_while_holding(backend: SymbolicBackend) -> None:
    backend.pick("red_cube")
    assert _code(backend.set_gripper, True) == ErrorCode.INVALID_STATE
    assert _code(backend.pick, "green_cube") == ErrorCode.ALREADY_HOLDING


def test_held_object_moves_with_gripper(backend: SymbolicBackend) -> None:
    backend.pick("red_cube")
    backend.move_to(Vec3(x=0.5, y=0.0, z=0.3), 0.2)
    red = backend.observe().get("red_cube")
    assert red and (red.position.x, red.position.y) == (0.5, 0.0)
    backend.home()
    assert evaluate(backend.observe(), "at_home()")


@pytest.mark.parametrize("seed", range(25))
def test_random_scenes_are_valid_and_deterministic(seed: int) -> None:
    spec = random_spec(seed)
    objs = build_objects(spec)
    assert objs == build_objects(random_spec(seed))
    for o in objs:
        assert g.reachable(o.position.x, o.position.y)
        assert spec.workspace.contains(o.position.x, o.position.y)
        assert not any(z.area.contains(o.position.x, o.position.y) for z in spec.zones)
    for a, b in itertools.combinations(objs, 2):
        assert a.position.dist_xy(b.position) >= (a.size_m + b.size_m) / 2
