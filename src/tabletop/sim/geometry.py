"""Table geometry shared by all backends: sizes, reach, free-spot search."""

from __future__ import annotations

import math
from collections.abc import Iterable

from tabletop.core.types import ObjectKind, ObjectState, Rect, SizeLabel, Vec3, Zone

TABLE_Z = 0.0
ARM_BASE = Vec3(x=0.0, y=0.0, z=0.0)
REACH_MIN = 0.20
REACH_MAX = 0.85
GRIPPER_Z_MIN = 0.02
GRIPPER_Z_MAX = 0.60
HOVER_Z = 0.20
HOME = Vec3(x=0.35, y=0.0, z=0.35)

BOWL_CAPACITY = 3
MAX_STACK_HEIGHT = 3
STACK_SIZE_TOLERANCE = 0.011
CLEARANCE = 0.01

SIZE_M: dict[SizeLabel, float] = {"small": 0.04, "medium": 0.05, "large": 0.06}
BOWL_DIAMETER = 0.14
BOWL_HEIGHT = 0.05
BOWL_FLOOR = 0.01

DEFAULT_WORKSPACE = Rect(x_min=0.15, x_max=0.85, y_min=-0.45, y_max=0.45)
DEFAULT_ZONES = (
    Zone(name="human_zone", policy="forbidden", area=Rect(x_min=0.60, x_max=0.85, y_min=0.33, y_max=0.45)),
    Zone(name="caution_zone", policy="restricted", area=Rect(x_min=0.50, x_max=0.85, y_min=0.25, y_max=0.45)),
)
DEFAULT_REGIONS = {
    "left": Rect(x_min=0.30, x_max=0.50, y_min=0.12, y_max=0.30),
    "center": Rect(x_min=0.30, x_max=0.55, y_min=-0.10, y_max=0.10),
    "right": Rect(x_min=0.30, x_max=0.55, y_min=-0.32, y_max=-0.12),
}


def object_dims(kind: ObjectKind, size: SizeLabel) -> tuple[float, float]:
    """(footprint diameter / edge, height) in metres."""
    if kind == "bowl":
        return BOWL_DIAMETER, BOWL_HEIGHT
    s = SIZE_M[size]
    return s, s


def footprint_radius(obj: ObjectState) -> float:
    return obj.size_m / 2


def reachable(x: float, y: float) -> bool:
    r = math.hypot(x - ARM_BASE.x, y - ARM_BASE.y)
    return REACH_MIN <= r <= REACH_MAX


def footprint_clear(
    x: float, y: float, radius: float, objects: Iterable[ObjectState], ignore: set[str] | None = None
) -> str | None:
    """Return the id of a table-level object this footprint would hit, or None."""
    ignore = ignore or set()
    for o in objects:
        if o.id in ignore or o.support != "table":
            continue
        if math.hypot(o.position.x - x, o.position.y - y) < radius + footprint_radius(o) + CLEARANCE:
            return o.id
    return None


def find_free_spot(
    area: Rect,
    radius: float,
    objects: Iterable[ObjectState],
    zones: Iterable[Zone] = (),
    near: tuple[float, float] | None = None,
    step: float = 0.01,
    ignore: set[str] | None = None,
) -> tuple[float, float] | None:
    """Deterministic grid search for a collision-free, reachable, zone-free spot.

    Candidates are ordered by distance to `near` (default: the area's centre).
    """
    objs = list(objects)
    zs = list(zones)
    cx, cy = near if near is not None else area.center
    candidates: list[tuple[float, float, float]] = []
    nx = round((area.x_max - area.x_min) / step)
    ny = round((area.y_max - area.y_min) / step)
    for i in range(nx + 1):
        for j in range(ny + 1):
            x = round(area.x_min + i * step, 4)
            y = round(area.y_min + j * step, 4)
            candidates.append((math.hypot(x - cx, y - cy), x, y))
    candidates.sort()
    for _, x, y in candidates:
        if not area.contains(x, y, margin=-radius) and area.x_max - area.x_min > 2 * radius:
            continue
        if not reachable(x, y):
            continue
        if any(z.area.contains(x, y, margin=radius) for z in zs):
            continue
        if footprint_clear(x, y, radius, objs, ignore) is None:
            return x, y
    return None
