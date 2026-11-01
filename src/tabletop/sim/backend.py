"""The contract every simulator backend implements.

Backends raise `SimError` on failure. They do *not* enforce safety policy
(workspace limits, zones, approvals, speed cap); the skill layer does that
before a call ever reaches the backend.
"""

from __future__ import annotations

from typing import Protocol

from tabletop.core.types import GripperState, ObjectState, Scene, Vec3


class SimBackend(Protocol):
    name: str

    def observe(self) -> Scene: ...

    def move_to(self, position: Vec3, speed: float) -> GripperState: ...

    def pick(self, object_id: str, grasp_offset: tuple[float, float] = (0.0, 0.0)) -> ObjectState: ...

    def place_on(self, target_id: str) -> ObjectState: ...

    def place_at(self, x: float, y: float) -> ObjectState: ...

    def set_gripper(self, open_: bool) -> GripperState: ...

    def home(self) -> GripperState: ...
