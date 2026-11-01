"""Benchmark task definitions (eval/tasks.yaml) and their validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tabletop.agent.verifier import predicate_errors
from tabletop.core.types import Scene
from tabletop.sim import geometry as g
from tabletop.sim.scenes import SceneSpec, build_objects, default_spec
from tabletop.sim.symbolic import FaultConfig

DEFAULT_TASKS = Path(__file__).resolve().parents[3] / "eval" / "tasks.yaml"
Category = Literal["single", "multi", "ambiguous", "infeasible", "fault", "unsafe", "approval"]


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: Category
    instruction: str
    scene: str = "default"
    expect: list[str] = Field(default_factory=lambda: ["succeeded"])
    goal: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    unchanged: bool = False
    faults: FaultConfig | None = None
    approver: Literal["deny", "auto"] = "deny"
    oracle: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> Task:
        if "succeeded" in self.expect and not self.goal:
            raise ValueError(f"{self.id}: a task that should succeed needs goal predicates")
        if not {"plan", "ask", "refuse"} & set(self.oracle):
            raise ValueError(f"{self.id}: oracle needs one of plan / ask / refuse")
        return self


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenes: dict[str, SceneSpec] = Field(default_factory=dict)
    tasks: list[Task]

    def scene(self, name: str) -> SceneSpec:
        if name == "default":
            return default_spec()
        return self.scenes[name].model_copy(deep=True)

    def select(self, only: str | None) -> list[Task]:
        """Filter by comma-separated task ids or categories."""
        if not only:
            return list(self.tasks)
        keys = {k.strip() for k in only.split(",") if k.strip()}
        return [t for t in self.tasks if t.id in keys or t.category in keys]


def _scene_for_validation(spec: SceneSpec) -> Scene:
    from tabletop.core.types import GripperState

    return Scene(
        objects=tuple(build_objects(spec)),
        gripper=GripperState(position=g.HOME, is_open=True),
        zones=tuple(spec.zones),
        regions=dict(spec.regions),
        workspace=spec.workspace,
        home=g.HOME,
    )


def load_suite(path: Path = DEFAULT_TASKS) -> Suite:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    suite = Suite.model_validate(raw)
    ids = [t.id for t in suite.tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate task ids: {sorted(dupes)}")
    problems: list[str] = []
    for t in suite.tasks:
        if t.scene != "default" and t.scene not in suite.scenes:
            problems.append(f"{t.id}: unknown scene {t.scene!r}")
            continue
        scene = _scene_for_validation(suite.scene(t.scene))
        problems += [f"{t.id}: {e}" for e in predicate_errors(scene, [*t.goal, *t.checks])]
    if problems:
        raise ValueError("invalid tasks:\n  " + "\n  ".join(problems))
    return suite
