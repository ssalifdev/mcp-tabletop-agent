"""A fast, deterministic, physics-free backend.

It has the same contract and failure modes as the MuJoCo backend, so harness
logic can be tested (and evaluated) in milliseconds. Faults are injected from a
seeded RNG, so every run with the same seed fails in the same way.
"""

from __future__ import annotations

import math
import random

from pydantic import BaseModel, ConfigDict, Field

from tabletop.core.types import (
    TABLE,
    ErrorCode,
    GripperState,
    ObjectState,
    Rect,
    Scene,
    SimError,
    Vec3,
)
from tabletop.sim import geometry as g
from tabletop.sim.scenes import SceneSpec, build_objects, default_spec

GRIPPER = "gripper"


class FaultConfig(BaseModel):
    """Injected failures. All draws come from one RNG seeded by `seed`."""

    model_config = ConfigDict(extra="forbid")

    grasp_fail_rate: float = Field(0.0, ge=0.0, le=1.0)
    place_fail_rate: float = Field(0.0, ge=0.0, le=1.0)
    unreachable_areas: list[Rect] = Field(default_factory=list)
    seed: int = 0


class SymbolicBackend:
    name = "symbolic"

    def __init__(self, spec: SceneSpec | None = None, faults: FaultConfig | None = None) -> None:
        self.faults = faults or FaultConfig()
        self.reset(spec or default_spec())

    # ------------------------------------------------------------------ setup
    def reset(self, spec: SceneSpec) -> None:
        self.spec = spec
        self._rng = random.Random(self.faults.seed)
        self._objects: dict[str, ObjectState] = {o.id: o for o in build_objects(spec)}
        self._gripper = GripperState(position=g.HOME, is_open=True, holding=None)

    # ---------------------------------------------------------------- observe
    def observe(self) -> Scene:
        return Scene(
            objects=tuple(self._objects.values()),
            gripper=self._gripper,
            zones=tuple(self.spec.zones),
            regions=dict(self.spec.regions),
            workspace=self.spec.workspace,
            home=g.HOME,
        )

    # ---------------------------------------------------------------- helpers
    def _get(self, object_id: str) -> ObjectState:
        obj = self._objects.get(object_id)
        if obj is None:
            raise SimError(ErrorCode.UNKNOWN_OBJECT, f"no object with id {object_id!r}")
        return obj

    def _check_reach(self, x: float, y: float) -> None:
        if not g.reachable(x, y):
            raise SimError(ErrorCode.UNREACHABLE, f"({x:.2f}, {y:.2f}) is outside the arm's reach")
        for area in self.faults.unreachable_areas:
            if area.contains(x, y):
                raise SimError(ErrorCode.UNREACHABLE, f"({x:.2f}, {y:.2f}) is blocked (no IK solution)")

    def _children(self, support_id: str) -> list[ObjectState]:
        return [o for o in self._objects.values() if o.support == support_id]

    def _stack_depth(self, obj: ObjectState) -> int:
        depth = 1
        current = obj
        while current.support not in (TABLE, GRIPPER):
            parent = self._objects[current.support]
            if parent.kind == "bowl":
                break
            depth += 1
            current = parent
        return depth

    def _set_gripper(self, position: Vec3, is_open: bool, holding: str | None) -> None:
        self._gripper = GripperState(position=position, is_open=is_open, holding=holding)
        if holding is not None:
            held = self._objects[holding]
            carried = Vec3(x=position.x, y=position.y, z=round(position.z - held.height_m / 2, 4))
            self._objects[holding] = held.model_copy(update={"position": carried, "support": GRIPPER})

    def _put(self, obj: ObjectState, x: float, y: float, z: float, support: str) -> ObjectState:
        placed = obj.model_copy(update={"position": Vec3(x=x, y=y, z=round(z, 4)), "support": support})
        self._objects[obj.id] = placed
        hover = Vec3(x=x, y=y, z=g.HOVER_Z)
        self._gripper = GripperState(position=hover, is_open=True, holding=None)
        return placed

    def _held(self) -> ObjectState:
        if self._gripper.holding is None:
            raise SimError(ErrorCode.NOT_HOLDING, "the gripper is not holding anything")
        return self._objects[self._gripper.holding]

    def _drop_near(self, obj: ObjectState, x: float, y: float) -> ObjectState:
        """An injected place failure: the object topples onto the table nearby."""
        others = [o for o in self._objects.values() if o.id != obj.id]
        area = Rect(x_min=x - 0.15, x_max=x + 0.15, y_min=y - 0.15, y_max=y + 0.15)
        spot = g.find_free_spot(area, obj.size_m / 2, others, self.spec.zones, near=(x + 0.07, y))
        sx, sy = spot if spot is not None else (x, y)
        return self._put(obj, sx, sy, g.TABLE_Z + obj.height_m / 2, TABLE)

    # ----------------------------------------------------------------- skills
    def move_to(self, position: Vec3, speed: float) -> GripperState:
        self._check_reach(position.x, position.y)
        if not g.GRIPPER_Z_MIN <= position.z <= g.GRIPPER_Z_MAX:
            raise SimError(ErrorCode.UNREACHABLE, f"z={position.z:.2f} is outside the gripper's height range")
        self._set_gripper(position, self._gripper.is_open, self._gripper.holding)
        return self._gripper

    def pick(self, object_id: str, grasp_offset: tuple[float, float] = (0.0, 0.0)) -> ObjectState:
        obj = self._get(object_id)
        if self._gripper.holding is not None:
            raise SimError(ErrorCode.ALREADY_HOLDING, f"already holding {self._gripper.holding}")
        if not obj.graspable:
            raise SimError(ErrorCode.NOT_GRASPABLE, f"{object_id} is a {obj.kind} and cannot be grasped")
        on_top = self._children(object_id)
        if on_top:
            raise SimError(
                ErrorCode.OBSTRUCTED,
                f"{object_id} has {', '.join(o.id for o in on_top)} on top of it",
                blocking=[o.id for o in on_top],
            )
        self._check_reach(obj.position.x, obj.position.y)
        if self._rng.random() < self.faults.grasp_fail_rate:
            hover = Vec3(x=obj.position.x, y=obj.position.y, z=g.HOVER_Z)
            self._gripper = GripperState(position=hover, is_open=True, holding=None)
            raise SimError(
                ErrorCode.GRASP_FAILED, f"grasp on {object_id} slipped", grasp_offset=list(grasp_offset)
            )
        lift = Vec3(x=obj.position.x, y=obj.position.y, z=g.HOVER_Z)
        self._set_gripper(lift, is_open=False, holding=object_id)
        return self._objects[object_id]

    def place_on(self, target_id: str) -> ObjectState:
        held = self._held()
        target = self._get(target_id)
        if target.id == held.id:
            raise SimError(ErrorCode.INVALID_ARGS, "cannot place an object on itself")
        self._check_reach(target.position.x, target.position.y)
        if target.kind == "sphere":
            raise SimError(ErrorCode.UNSTABLE, f"nothing can rest on {target_id} (a sphere)")
        if target.kind == "bowl":
            contents = self._children(target_id)
            if len(contents) >= g.BOWL_CAPACITY:
                raise SimError(ErrorCode.COLLISION, f"{target_id} is full ({len(contents)} objects)")
            angle = len(contents) * 2 * math.pi / g.BOWL_CAPACITY
            x = target.position.x + 0.025 * math.cos(angle) * (1 if contents else 0)
            y = target.position.y + 0.025 * math.sin(angle) * (1 if contents else 0)
            z = g.BOWL_FLOOR + held.height_m / 2
        else:
            if self._children(target_id):
                raise SimError(ErrorCode.OBSTRUCTED, f"{target_id} already has something on top")
            if target.support == GRIPPER:
                raise SimError(ErrorCode.INVALID_STATE, f"{target_id} is in the gripper")
            if self._stack_depth(target) + 1 > g.MAX_STACK_HEIGHT:
                raise SimError(ErrorCode.UNSTABLE, f"stack under {target_id} is already at the height limit")
            if held.size_m > target.size_m + g.STACK_SIZE_TOLERANCE:
                raise SimError(ErrorCode.UNSTABLE, f"{held.id} is too large to balance on {target_id}")
            x, y = target.position.x, target.position.y
            z = target.position.z + target.height_m / 2 + held.height_m / 2
        if self._rng.random() < self.faults.place_fail_rate:
            dropped = self._drop_near(held, target.position.x, target.position.y)
            raise SimError(
                ErrorCode.UNSTABLE,
                f"{held.id} toppled off {target_id} and landed on the table",
                landed_at=dropped.position.model_dump(),
            )
        return self._put(held, x, y, z, target_id)

    def place_at(self, x: float, y: float) -> ObjectState:
        held = self._held()
        self._check_reach(x, y)
        hit = g.footprint_clear(x, y, held.size_m / 2, self._objects.values(), ignore={held.id})
        if hit is not None:
            raise SimError(ErrorCode.COLLISION, f"({x:.2f}, {y:.2f}) collides with {hit}", colliding_with=hit)
        if self._rng.random() < self.faults.place_fail_rate:
            dropped = self._drop_near(held, x, y)
            raise SimError(
                ErrorCode.UNSTABLE, f"{held.id} rolled away", landed_at=dropped.position.model_dump()
            )
        return self._put(held, x, y, g.TABLE_Z + held.height_m / 2, TABLE)

    def set_gripper(self, open_: bool) -> GripperState:
        if open_ and self._gripper.holding is not None:
            raise SimError(
                ErrorCode.INVALID_STATE,
                f"holding {self._gripper.holding}; use place to release it so it is not dropped",
            )
        self._gripper = self._gripper.model_copy(update={"is_open": open_})
        return self._gripper

    def home(self) -> GripperState:
        self._set_gripper(g.HOME, self._gripper.is_open, self._gripper.holding)
        return self._gripper
