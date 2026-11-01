"""Goal predicates over a Scene.

Used three ways: the planner writes expected post-conditions as predicates,
the verifier checks them after each step, and the eval scores tasks with them.
Scoring always reads the simulator's state, never the agent's own claims.

Syntax:  name(arg, ...)  optionally prefixed with "not ".
    in(a, bowl)      a is inside bowl (directly or stacked on something inside it)
    on(a, b)         a rests directly on b
    above(a, b)      b is somewhere below a in the same stack
    on_table(a)      a rests directly on the table
    in_region(a, r)  a is (not held and) inside the named table region r, e.g. left
    at(a, x, y)      a is (not held and) within 2 cm of table position (x, y)
    held(a)          the gripper holds a
    clear(a)         nothing rests on/in a
    gripper_empty()  the gripper holds nothing
    at_home()        the gripper is at its home pose
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from pydantic import BaseModel, ConfigDict

from tabletop.core.types import TABLE, Scene

_PATTERN = re.compile(r"^\s*(not\s+)?([a-z_]+)\s*\(([^()]*)\)\s*$")
_HOME_TOLERANCE = 0.02


class Predicate(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    args: tuple[str, ...]
    negated: bool = False

    def __str__(self) -> str:
        body = f"{self.name}({', '.join(self.args)})"
        return f"not {body}" if self.negated else body


class PredicateError(ValueError):
    pass


def _ancestors(scene: Scene, object_id: str) -> list[str]:
    chain: list[str] = []
    seen: set[str] = set()
    current = scene.get(object_id)
    while current is not None and current.support not in (TABLE, "gripper") and current.support not in seen:
        seen.add(current.support)
        chain.append(current.support)
        current = scene.get(current.support)
    return chain


def _in(scene: Scene, a: str, bowl: str) -> bool:
    target = scene.get(bowl)
    return target is not None and target.kind == "bowl" and bowl in _ancestors(scene, a)


def _on(scene: Scene, a: str, b: str) -> bool:
    obj = scene.get(a)
    return obj is not None and obj.support == b


def _above(scene: Scene, a: str, b: str) -> bool:
    return b in _ancestors(scene, a)


def _on_table(scene: Scene, a: str) -> bool:
    obj = scene.get(a)
    return obj is not None and obj.support == TABLE


def _held(scene: Scene, a: str) -> bool:
    return scene.gripper.holding == a


def _clear(scene: Scene, a: str) -> bool:
    return not scene.children(a)


def _gripper_empty(scene: Scene) -> bool:
    return scene.gripper.holding is None


def _at_home(scene: Scene) -> bool:
    p, h = scene.gripper.position, scene.home
    return (
        abs(p.x - h.x) <= _HOME_TOLERANCE
        and abs(p.y - h.y) <= _HOME_TOLERANCE
        and abs(p.z - h.z) <= _HOME_TOLERANCE
    )


def _in_region(scene: Scene, a: str, region: str) -> bool:
    obj = scene.get(a)
    area = scene.regions[region]
    return obj is not None and obj.support != "gripper" and area.contains(obj.position.x, obj.position.y)


AT_TOLERANCE = 0.02


def _at(scene: Scene, a: str, x: str, y: str) -> bool:
    obj = scene.get(a)
    return (
        obj is not None
        and obj.support != "gripper"
        and abs(obj.position.x - float(x)) <= AT_TOLERANCE
        and abs(obj.position.y - float(y)) <= AT_TOLERANCE
    )


_REGISTRY: dict[str, tuple[int, Callable[..., bool]]] = {
    "in": (2, _in),
    "on": (2, _on),
    "above": (2, _above),
    "on_table": (1, _on_table),
    "in_region": (2, _in_region),
    "at": (3, _at),
    "held": (1, _held),
    "clear": (1, _clear),
    "gripper_empty": (0, _gripper_empty),
    "at_home": (0, _at_home),
}
# Argument positions that name a table region, or hold a number, rather than an object.
_REGION_ARGS: dict[str, frozenset[int]] = {"in_region": frozenset({1})}
_NUMBER_ARGS: dict[str, frozenset[int]] = {"at": frozenset({1, 2})}

PREDICATE_NAMES = tuple(_REGISTRY)


def parse(text: str) -> Predicate:
    m = _PATTERN.match(text)
    if not m:
        raise PredicateError(f"cannot parse predicate {text!r}")
    negated, name, raw_args = bool(m.group(1)), m.group(2), m.group(3)
    if name not in _REGISTRY:
        raise PredicateError(f"unknown predicate {name!r}; known: {', '.join(PREDICATE_NAMES)}")
    args = tuple(a.strip() for a in raw_args.split(",") if a.strip())
    arity = _REGISTRY[name][0]
    if len(args) != arity:
        raise PredicateError(f"{name} takes {arity} argument(s), got {len(args)}")
    for i in _NUMBER_ARGS.get(name, frozenset()):
        try:
            float(args[i])
        except ValueError:
            raise PredicateError(f"{name}: argument {i + 1} must be a number, got {args[i]!r}") from None
    return Predicate(name=name, args=args, negated=negated)


def unknown_objects(scene: Scene, pred: Predicate) -> list[str]:
    """Arguments that name no object (or, in region positions, no region)."""
    region_pos = _REGION_ARGS.get(pred.name, frozenset())
    number_pos = _NUMBER_ARGS.get(pred.name, frozenset())
    return [
        a
        for i, a in enumerate(pred.args)
        if i not in number_pos and (a not in scene.regions if i in region_pos else scene.get(a) is None)
    ]


def evaluate(scene: Scene, pred: Predicate | str) -> bool:
    p = parse(pred) if isinstance(pred, str) else pred
    missing = unknown_objects(scene, p)
    if missing:
        raise PredicateError(f"{p}: unknown object(s) {', '.join(missing)}")
    result = _REGISTRY[p.name][1](scene, *p.args)
    return (not result) if p.negated else result


def evaluate_all(scene: Scene, preds: Iterable[Predicate | str]) -> dict[str, bool]:
    return {str(p): evaluate(scene, p) for p in preds}
