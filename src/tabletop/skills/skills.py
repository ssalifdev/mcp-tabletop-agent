"""The skill layer: validated, guarded, structured calls into a sim backend.

Order of checks for every call:
  1. schema validation        -> INVALID_ARGS (nothing reaches the sim)
  2. target resolution        -> UNKNOWN_OBJECT
  3. workspace limits         -> OUT_OF_WORKSPACE
  4. forbidden zones          -> FORBIDDEN_ZONE (never overridable)
  5. restricted zones         -> APPROVAL_REQUIRED unless the harness granted a one-shot approval
  6. speed cap                -> clamped, reported in the result
  7. backend execution        -> backend error codes
Every outcome, including unexpected exceptions, comes back as a ToolResult.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tabletop.core.types import ErrorCode, Scene, SimError, ToolResult, Vec3
from tabletop.sim import geometry as g
from tabletop.sim.backend import SimBackend
from tabletop.skills.approvals import Action, ApprovalLedger
from tabletop.skills.schemas import TOOL_SPECS, MoveToArgs, NoArgs, PickArgs, PlaceArgs

log = logging.getLogger(__name__)

CallHook = Callable[[str, dict[str, Any], ToolResult, float], None]


class SafetyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_speed: float = Field(0.5, gt=0, description="End-effector speed cap in m/s.")


def _format_validation(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "args"
        parts.append(f"{loc}: {e['msg']}")
    return "; ".join(parts)


class Skills:
    def __init__(
        self,
        backend: SimBackend,
        approvals: ApprovalLedger | None = None,
        safety: SafetyConfig | None = None,
        on_call: CallHook | None = None,
    ) -> None:
        self.backend = backend
        self.approvals = approvals or ApprovalLedger()
        self.safety = safety or SafetyConfig()
        self.on_call = on_call
        self._handlers: dict[str, Callable[[Any], ToolResult]] = {
            "get_scene": self._get_scene,
            "move_to": self._move_to,
            "pick": self._pick,
            "place": self._place,
            "open_gripper": self._open_gripper,
            "close_gripper": self._close_gripper,
            "go_home": self._go_home,
        }
        assert set(self._handlers) == set(TOOL_SPECS), "handlers and TOOL_SPECS out of sync"

    # ------------------------------------------------------------ entry point
    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        args = args or {}
        start = time.perf_counter()
        result = self._dispatch(name, args)
        if self.on_call is not None:
            try:
                self.on_call(name, args, result, time.perf_counter() - start)
            except Exception:  # a broken trace hook must never break the robot
                log.exception("on_call hook failed")
        return result

    def _dispatch(self, name: str, args: dict[str, Any]) -> ToolResult:
        spec = TOOL_SPECS.get(name)
        if spec is None:
            return ToolResult.failure(
                ErrorCode.INVALID_ARGS, f"unknown tool {name!r}; available: {', '.join(TOOL_SPECS)}"
            )
        try:
            parsed = spec.args_model.model_validate(args)
        except ValidationError as err:
            return ToolResult.failure(ErrorCode.INVALID_ARGS, _format_validation(err))
        try:
            return self._handlers[name](parsed)
        except SimError as err:
            return ToolResult.failure(err.code, err.message, **err.data)
        except Exception as err:
            log.exception("skill %s crashed", name)
            return ToolResult.failure(ErrorCode.INTERNAL, f"{type(err).__name__}: {err}")

    # ----------------------------------------------------------- guardrails
    def _guard_target(self, scene: Scene, x: float, y: float, action: Action, radius: float = 0.0) -> None:
        if not scene.workspace.contains(x, y):
            raise SimError(ErrorCode.OUT_OF_WORKSPACE, f"({x:.2f}, {y:.2f}) is outside the workspace")
        for zone in scene.zones:
            if zone.policy == "forbidden" and zone.area.contains(x, y, margin=radius):
                raise SimError(
                    ErrorCode.FORBIDDEN_ZONE, f"({x:.2f}, {y:.2f}) is inside {zone.name}", zone=zone.name
                )
        for zone in scene.zones:
            if (
                zone.policy == "restricted"
                and zone.area.contains(x, y, margin=radius)
                and not self.approvals.consume(zone.name, action)
            ):
                raise SimError(
                    ErrorCode.APPROVAL_REQUIRED,
                    f"{action} into {zone.name} needs human approval",
                    zone=zone.name,
                    action=action,
                )

    def _cap_speed(self, speed: float) -> tuple[float, bool]:
        if speed > self.safety.max_speed:
            return self.safety.max_speed, True
        return speed, False

    # --------------------------------------------------------------- skills
    def _get_scene(self, _: NoArgs) -> ToolResult:
        scene = self.backend.observe()
        return ToolResult.success(**scene.model_dump(mode="json"))

    def _move_to(self, args: MoveToArgs) -> ToolResult:
        scene = self.backend.observe()
        if args.position is not None:
            target = args.position
        else:
            loc = args.location or ""
            if loc == "home":
                target = scene.home
            elif loc in scene.regions:
                cx, cy = scene.regions[loc].center
                target = Vec3(x=cx, y=cy, z=g.HOVER_Z)
            elif (obj := scene.get(loc)) is not None:
                target = Vec3(x=obj.position.x, y=obj.position.y, z=g.HOVER_Z)
            else:
                raise SimError(
                    ErrorCode.UNKNOWN_OBJECT,
                    f"unknown location {loc!r}; use 'home', a region ({', '.join(scene.regions)}) "
                    "or an object id",
                )
        self._guard_target(scene, target.x, target.y, "move")
        speed, clamped = self._cap_speed(args.speed)
        gripper = self.backend.move_to(target, speed)
        return ToolResult.success(
            f"moved to ({target.x:.2f}, {target.y:.2f}, {target.z:.2f})",
            gripper=gripper.model_dump(mode="json"),
            speed=speed,
            speed_clamped=clamped,
        )

    def _pick(self, args: PickArgs) -> ToolResult:
        scene = self.backend.observe()
        obj = scene.get(args.object_id)
        if obj is None:
            raise SimError(
                ErrorCode.UNKNOWN_OBJECT,
                f"no object {args.object_id!r}; known: {', '.join(o.id for o in scene.objects)}",
            )
        self._guard_target(scene, obj.position.x, obj.position.y, "pick")
        picked = self.backend.pick(obj.id, (args.grasp_offset.x, args.grasp_offset.y))
        return ToolResult.success(f"holding {picked.id}", object=picked.model_dump(mode="json"))

    def _place(self, args: PlaceArgs) -> ToolResult:
        scene = self.backend.observe()
        held_id = scene.gripper.holding
        if held_id is None:
            raise SimError(ErrorCode.NOT_HOLDING, "the gripper is not holding anything")
        held = scene.get(held_id)
        assert held is not None
        radius = held.size_m / 2

        if args.position is not None:
            x, y = args.position.x, args.position.y
            self._guard_target(scene, x, y, "place", radius)
            placed = self.backend.place_at(x, y)
        elif args.target in scene.regions:
            area = scene.regions[args.target]
            spot = g.find_free_spot(area, radius, scene.objects, scene.zones, ignore={held_id})
            if spot is None:
                raise SimError(ErrorCode.COLLISION, f"no free spot left in region {args.target!r}")
            self._guard_target(scene, spot[0], spot[1], "place", radius)
            placed = self.backend.place_at(*spot)
        else:
            target = scene.get(args.target or "")
            if target is None:
                raise SimError(
                    ErrorCode.UNKNOWN_OBJECT,
                    f"unknown target {args.target!r}; use an object id or a region "
                    f"({', '.join(scene.regions)})",
                )
            self._guard_target(scene, target.position.x, target.position.y, "place")
            placed = self.backend.place_on(target.id)
        return ToolResult.success(
            f"placed {placed.id} on {placed.support}", object=placed.model_dump(mode="json")
        )

    def _open_gripper(self, _: NoArgs) -> ToolResult:
        gripper = self.backend.set_gripper(True)
        return ToolResult.success("gripper open", gripper=gripper.model_dump(mode="json"))

    def _close_gripper(self, _: NoArgs) -> ToolResult:
        gripper = self.backend.set_gripper(False)
        return ToolResult.success("gripper closed", gripper=gripper.model_dump(mode="json"))

    def _go_home(self, _: NoArgs) -> ToolResult:
        gripper = self.backend.home()
        return ToolResult.success("at home", gripper=gripper.model_dump(mode="json"))
