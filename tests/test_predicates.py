from __future__ import annotations

import pytest

from tabletop.sim.predicates import PredicateError, evaluate, evaluate_all, parse
from tabletop.sim.symbolic import SymbolicBackend


def test_parse_roundtrip() -> None:
    p = parse("  not in( red_cube ,white_bowl ) ")
    assert (p.name, p.args, p.negated) == ("in", ("red_cube", "white_bowl"), True)
    assert str(p) == "not in(red_cube, white_bowl)"
    assert parse("gripper_empty()").args == ()


@pytest.mark.parametrize(
    "bad", ["in(red_cube)", "fly(red_cube)", "in red_cube white_bowl", "on(a, b, c)", ""]
)
def test_parse_rejects_bad_input(bad: str) -> None:
    with pytest.raises(PredicateError):
        parse(bad)


def test_unknown_object_raises(backend: SymbolicBackend) -> None:
    with pytest.raises(PredicateError, match="unknown object"):
        evaluate(backend.observe(), "held(purple_unicorn)")


def test_in_bowl_through_a_stack(backend: SymbolicBackend) -> None:
    backend.pick("green_cube")
    backend.place_on("white_bowl")
    backend.pick("blue_cube")
    backend.place_on("green_cube")
    result = evaluate_all(
        backend.observe(),
        [
            "in(green_cube, white_bowl)",
            "in(blue_cube, white_bowl)",
            "on(blue_cube, green_cube)",
            "not on(blue_cube, white_bowl)",
            "above(blue_cube, white_bowl)",
            "not clear(green_cube)",
            "in(red_cube, white_bowl)",
        ],
    )
    assert result == {
        "in(green_cube, white_bowl)": True,
        "in(blue_cube, white_bowl)": True,
        "on(blue_cube, green_cube)": True,
        "not on(blue_cube, white_bowl)": True,
        "above(blue_cube, white_bowl)": True,
        "not clear(green_cube)": True,
        "in(red_cube, white_bowl)": False,
    }


def test_in_region(backend: SymbolicBackend) -> None:
    scene = backend.observe()
    assert evaluate(scene, "in_region(red_cube, left)")  # (0.40, 0.15) is in the left region
    assert not evaluate(scene, "in_region(blue_cube, left)")
    backend.pick("blue_cube")
    assert not evaluate(backend.observe(), "in_region(blue_cube, left)")
    backend.place_at(0.42, 0.25)
    assert evaluate(backend.observe(), "in_region(blue_cube, left)")


def test_in_region_validates_the_region_name(backend: SymbolicBackend) -> None:
    with pytest.raises(PredicateError, match="attic"):
        evaluate(backend.observe(), "in_region(red_cube, attic)")
    with pytest.raises(PredicateError, match="left"):
        evaluate(backend.observe(), "in_region(left, left)")


def test_at_position(backend: SymbolicBackend) -> None:
    assert evaluate(backend.observe(), "at(red_cube, 0.40, 0.15)")
    assert evaluate(backend.observe(), "at(red_cube, 0.41, 0.14)")  # within 2 cm
    assert not evaluate(backend.observe(), "at(red_cube, 0.45, 0.15)")
    backend.pick("red_cube")
    assert not evaluate(backend.observe(), "at(red_cube, 0.40, 0.15)"), "held objects are not 'at' a spot"
    with pytest.raises(PredicateError, match="number"):
        parse("at(red_cube, left, 0.1)")


def test_in_requires_a_bowl(backend: SymbolicBackend) -> None:
    backend.pick("blue_cube")
    backend.place_on("green_cube")
    assert not evaluate(backend.observe(), "in(blue_cube, green_cube)")
