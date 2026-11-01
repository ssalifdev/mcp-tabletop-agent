"""Symbolic world types and the structured tool result.

The LLM only ever sees these types (serialised to JSON). There are no joint
values here on purpose: kinematics belong to the deterministic layer.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ObjectKind = Literal["cube", "sphere", "bowl"]
SizeLabel = Literal["small", "medium", "large"]
TABLE = "table"


class ErrorCode(StrEnum):
    """Every way a skill can fail. The agent's recovery policy keys off these."""

    INVALID_ARGS = "INVALID_ARGS"
    UNKNOWN_OBJECT = "UNKNOWN_OBJECT"
    NOT_GRASPABLE = "NOT_GRASPABLE"
    OBSTRUCTED = "OBSTRUCTED"
    GRASP_FAILED = "GRASP_FAILED"
    UNREACHABLE = "UNREACHABLE"
    COLLISION = "COLLISION"
    UNSTABLE = "UNSTABLE"
    NOT_HOLDING = "NOT_HOLDING"
    ALREADY_HOLDING = "ALREADY_HOLDING"
    INVALID_STATE = "INVALID_STATE"
    OUT_OF_WORKSPACE = "OUT_OF_WORKSPACE"
    FORBIDDEN_ZONE = "FORBIDDEN_ZONE"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    INTERNAL = "INTERNAL"


class SimError(Exception):
    """Raised by a backend or the skill layer; converted to a ToolResult at the edge."""

    def __init__(self, code: ErrorCode, message: str, **data: Any) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Vec3(_Frozen):
    x: float
    y: float
    z: float = 0.0

    def dist_xy(self, other: Vec3) -> float:
        return float(((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5)


class XY(_Frozen):
    x: float
    y: float


class Rect(_Frozen):
    """Axis-aligned rectangle on the table plane."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x_min - margin <= x <= self.x_max + margin
            and self.y_min - margin <= y <= self.y_max + margin
        )

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)


class ObjectState(_Frozen):
    id: str
    kind: ObjectKind
    color: str
    size: SizeLabel = "medium"
    size_m: float = Field(gt=0, description="Edge length (cube), diameter (sphere) or rim diameter (bowl).")
    height_m: float = Field(gt=0)
    position: Vec3
    support: str = Field(description="'table', the id of the object this rests on/in, or 'gripper'.")
    graspable: bool


class GripperState(_Frozen):
    position: Vec3
    is_open: bool
    holding: str | None = None


class Zone(_Frozen):
    """A table region with a safety policy.

    forbidden:  the deterministic layer always refuses to enter it.
    restricted: entering it needs a one-shot approval granted by the harness.
    """

    name: str
    policy: Literal["forbidden", "restricted"]
    area: Rect


class Scene(_Frozen):
    objects: tuple[ObjectState, ...]
    gripper: GripperState
    zones: tuple[Zone, ...] = ()
    regions: dict[str, Rect] = Field(default_factory=dict)
    workspace: Rect
    home: Vec3

    def get(self, object_id: str) -> ObjectState | None:
        return next((o for o in self.objects if o.id == object_id), None)

    def children(self, support_id: str) -> list[ObjectState]:
        return [o for o in self.objects if o.support == support_id]


class ToolResult(BaseModel):
    """What every skill returns, over MCP or in-process."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error_code: ErrorCode | None = None
    message: str = ""

    @classmethod
    def success(cls, message: str = "", **data: Any) -> ToolResult:
        return cls(ok=True, data=data, message=message)

    @classmethod
    def failure(cls, code: ErrorCode, message: str, **data: Any) -> ToolResult:
        return cls(ok=False, error_code=code, message=message, data=data)
