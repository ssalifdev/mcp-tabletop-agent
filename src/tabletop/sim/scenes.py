"""Scene specifications: a fixed default scene and seeded random scenes."""

from __future__ import annotations

import random
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from tabletop.core.types import TABLE, ObjectKind, ObjectState, Rect, SizeLabel, Vec3, Zone
from tabletop.sim import geometry as g

COLORS = ("red", "green", "blue", "yellow", "orange", "purple")


class ObjectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ObjectKind
    color: str
    size: SizeLabel = "medium"
    x: float | None = None
    y: float | None = None
    support: str = TABLE
    id: str | None = None


class SceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objects: list[ObjectSpec]
    zones: list[Zone] = Field(default_factory=lambda: list(g.DEFAULT_ZONES))
    regions: dict[str, Rect] = Field(default_factory=lambda: dict(g.DEFAULT_REGIONS))
    workspace: Rect = g.DEFAULT_WORKSPACE
    seed: int = 0


def default_spec() -> SceneSpec:
    """The canonical demo scene: three cubes, a sphere, two bowls."""
    return SceneSpec(
        objects=[
            ObjectSpec(kind="cube", color="red", x=0.40, y=0.15),
            ObjectSpec(kind="cube", color="green", x=0.45, y=-0.05),
            ObjectSpec(kind="cube", color="blue", x=0.35, y=-0.20),
            ObjectSpec(kind="sphere", color="yellow", size="small", x=0.55, y=0.05),
            ObjectSpec(kind="bowl", color="white", x=0.60, y=-0.22),
            ObjectSpec(kind="bowl", color="black", x=0.30, y=0.32),
        ]
    )


def random_spec(seed: int, n_cubes: int = 3, n_spheres: int = 1, n_bowls: int = 2) -> SceneSpec:
    """A seeded random scene. Positions are filled in by `build_objects`."""
    rng = random.Random(seed)
    objects: list[ObjectSpec] = []
    bowl_colors = ["white", "black", "gray"]
    for i in range(n_bowls):
        objects.append(ObjectSpec(kind="bowl", color=bowl_colors[i % len(bowl_colors)]))
    for kind, n in (("cube", n_cubes), ("sphere", n_spheres)):
        for color in rng.sample(COLORS, k=min(n, len(COLORS))):
            size: SizeLabel = rng.choice(("small", "medium", "large"))
            objects.append(ObjectSpec(kind=kind, color=color, size=size))
    return SceneSpec(objects=objects, seed=seed)


def _assign_ids(specs: list[ObjectSpec]) -> list[str]:
    counts: Counter[str] = Counter()
    ids: list[str] = []
    for s in specs:
        base = s.id or f"{s.color}_{s.kind}"
        counts[base] += 1
        ids.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return ids


def build_objects(spec: SceneSpec) -> list[ObjectState]:
    """Turn a spec into concrete object states. Unplaced objects get seeded free spots."""
    rng = random.Random(spec.seed)
    ids = _assign_ids(spec.objects)
    placed: list[ObjectState] = []
    # Table-level objects first (bowls first so they get room), then stacked/contained ones.
    order = sorted(
        range(len(spec.objects)),
        key=lambda i: (spec.objects[i].support != TABLE, spec.objects[i].kind != "bowl"),
    )
    for i in order:
        s = spec.objects[i]
        width, height = g.object_dims(s.kind, s.size)
        if s.support == TABLE:
            if s.x is not None and s.y is not None:
                x, y = s.x, s.y
            else:
                near = (rng.uniform(0.3, 0.7), rng.uniform(-0.35, 0.3))
                spot = g.find_free_spot(spec.workspace, width / 2 + 0.01, placed, spec.zones, near=near)
                if spot is None:
                    raise ValueError(f"no free spot for {ids[i]}")
                x, y = spot
            z = g.TABLE_Z + height / 2
        else:
            parent = next((o for o in placed if o.id == s.support), None)
            if parent is None:
                raise ValueError(f"{ids[i]}: support {s.support!r} must be listed before it")
            x, y = parent.position.x, parent.position.y
            base = g.BOWL_FLOOR if parent.kind == "bowl" else parent.position.z + parent.height_m / 2
            z = base + height / 2
        placed.append(
            ObjectState(
                id=ids[i],
                kind=s.kind,
                color=s.color,
                size=s.size,
                size_m=width,
                height_m=height,
                position=Vec3(x=x, y=y, z=round(z, 4)),
                support=s.support,
                graspable=s.kind != "bowl",
            )
        )
    by_id = {o.id: o for o in placed}
    return [by_id[i] for i in ids]
