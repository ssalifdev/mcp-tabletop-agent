"""Argument schemas and descriptions for every skill.

These are the single source of truth for the tool interface: the MCP server
and the agent's LLM tool definitions are both generated from TOOL_SPECS.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tabletop.core.types import XY, Vec3

MAX_GRASP_OFFSET = 0.02


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(_Args):
    pass


class MoveToArgs(_Args):
    location: str | None = Field(
        None, description="'home', a region name, or an object id (moves to hover above it)."
    )
    position: Vec3 | None = Field(None, description="Explicit gripper position in metres.")
    speed: float = Field(0.25, gt=0, description="End-effector speed in m/s. Capped by the safety layer.")

    @model_validator(mode="after")
    def _exactly_one_target(self) -> MoveToArgs:
        if (self.location is None) == (self.position is None):
            raise ValueError("give exactly one of 'location' or 'position'")
        return self


class PickArgs(_Args):
    object_id: str = Field(description="Id of the object to pick, as returned by get_scene.")
    grasp_offset: XY = Field(
        default_factory=lambda: XY(x=0.0, y=0.0),
        description=f"Optional grasp offset in metres (each axis within ±{MAX_GRASP_OFFSET}). "
        "Useful when retrying after GRASP_FAILED.",
    )

    @model_validator(mode="after")
    def _small_offset(self) -> PickArgs:
        if abs(self.grasp_offset.x) > MAX_GRASP_OFFSET or abs(self.grasp_offset.y) > MAX_GRASP_OFFSET:
            raise ValueError(f"grasp_offset must be within ±{MAX_GRASP_OFFSET} m on each axis")
        return self


class PlaceArgs(_Args):
    target: str | None = Field(
        None, description="Object id to place on/in (a cube or a bowl), or a region name."
    )
    position: XY | None = Field(None, description="Explicit table position in metres.")

    @model_validator(mode="after")
    def _exactly_one_target(self) -> PlaceArgs:
        if (self.target is None) == (self.position is None):
            raise ValueError("give exactly one of 'target' or 'position'")
        return self


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[_Args]


TOOL_SPECS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec(
            "get_scene",
            "Observe the table: every object (id, kind, color, size, position, what it rests on), "
            "the gripper, safety zones and named regions. Call this before planning and after failures.",
            NoArgs,
        ),
        ToolSpec(
            "move_to", "Move the gripper (and anything it holds) to a location or position.", MoveToArgs
        ),
        ToolSpec(
            "pick",
            "Grasp an object and lift it. Fails with OBSTRUCTED if something rests on it, "
            "GRASP_FAILED if the grasp slips (safe to retry), UNREACHABLE if the arm cannot get there.",
            PickArgs,
        ),
        ToolSpec(
            "place",
            "Put the held object onto a cube, into a bowl, into a named region, or at a table position. "
            "Fails with COLLISION, UNSTABLE (object may have fallen: re-observe) or NOT_HOLDING.",
            PlaceArgs,
        ),
        ToolSpec("open_gripper", "Open the gripper. Refused while holding an object (use place).", NoArgs),
        ToolSpec("close_gripper", "Close the gripper.", NoArgs),
        ToolSpec("go_home", "Move the gripper to its safe home pose.", NoArgs),
    )
}
