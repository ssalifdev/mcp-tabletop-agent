"""LLM-facing tool definitions and the compact scene view the model reads.

Skill tool schemas are generated from skills.schemas.TOOL_SPECS, so the model,
the MCP server and the skill layer can never disagree about an interface.
Arguments are validated by the skill layer (and by the models below for the
harness's own tools), not trusted from the model.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tabletop.core.types import Scene, ToolResult
from tabletop.skills.schemas import TOOL_SPECS

PROMPT_VERSION = "2026-11-04.1"


def load_prompt(name: str) -> str:
    return (resources.files("tabletop.agent") / "prompts" / f"{name}.md").read_text(encoding="utf-8")


def _tool(name: str, description: str, model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema.pop("title", None)
    return {"name": name, "description": description, "input_schema": schema}


# ------------------------------------------------------------------- planner
class StepSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1, description="What this step achieves, in a few words.")
    goal: list[str] = Field(min_length=1, description="Predicates that hold when the step is done.")


class PlanSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal: list[str] = Field(min_length=1, description="Predicates that define success for the instruction.")
    steps: list[StepSpec] = Field(min_length=1, max_length=12)
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="How sure you are that this plan is what the user meant and will work (0 to 1). "
        "Plans below 0.6 are shown to a human for approval before anything moves. Caution-zone "
        "approval is asked separately when the arm gets there; it is not a reason for low confidence.",
    )


class AskUser(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, description="One short question naming the candidate object ids.")


class Refuse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(min_length=1, description="Why the instruction cannot or must not be done.")


PLANNER_TOOLS = [
    _tool("submit_plan", "Submit a step-by-step plan with goal predicates.", PlanSubmission),
    _tool("ask_user", "Ask the user one clarifying question instead of planning.", AskUser),
    _tool("refuse", "Decline an instruction that is infeasible or unsafe, with the reason.", Refuse),
]
PLANNER_TOOL_NAMES = frozenset(t["name"] for t in PLANNER_TOOLS)


# ------------------------------------------------------------------ executor
class StepComplete(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1, description="One line on what was done.")


class Escalate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(min_length=1, description="Why a human needs to step in.")


SKILL_TOOLS = [_tool(s.name, s.description, s.args_model) for s in TOOL_SPECS.values()]
EXECUTOR_TOOLS = [
    *SKILL_TOOLS,
    _tool("step_complete", "Report that the current step's goal now holds.", StepComplete),
    _tool("escalate", "Stop and hand the problem to a human, with the reason.", Escalate),
]


# ---------------------------------------------------------------- scene view
def scene_view(scene: Scene) -> dict[str, Any]:
    """A compact, token-cheap view of the scene for the model."""

    def r(v: float) -> float:
        return round(v, 3)

    return {
        "objects": [
            {
                "id": o.id,
                "kind": o.kind,
                "color": o.color,
                "size": o.size,
                "pos": [r(o.position.x), r(o.position.y), r(o.position.z)],
                "on": o.support,
            }
            for o in scene.objects
        ],
        "gripper": {
            "pos": [r(scene.gripper.position.x), r(scene.gripper.position.y), r(scene.gripper.position.z)],
            "open": scene.gripper.is_open,
            "holding": scene.gripper.holding,
        },
        "zones": [
            {
                "name": z.name,
                "policy": z.policy,
                "x": [z.area.x_min, z.area.x_max],
                "y": [z.area.y_min, z.area.y_max],
            }
            for z in scene.zones
        ],
        "regions": list(scene.regions),
    }


def scene_json(scene: Scene) -> str:
    return json.dumps(scene_view(scene), separators=(",", ":"))


def tool_result_block(tool_use_id: str, result: ToolResult, scene: Scene | None = None) -> dict[str, Any]:
    """Turn a skill result into a tool_result block.

    With a scene: a successful get_scene returns just the compact view; a failure
    (e.g. UNSTABLE, where the object may have fallen) carries the fresh scene too.
    """
    if scene is not None and result.ok:
        payload: dict[str, Any] = {"ok": True, "scene": scene_view(scene)}
    else:
        payload = result.model_dump(mode="json", exclude_defaults=True)
        payload["ok"] = result.ok
        if scene is not None:
            payload["scene_now"] = scene_view(scene)
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": json.dumps(payload, separators=(",", ":")),
        **({"is_error": True} if not result.ok else {}),
    }


def harness_result(tool_use_id: str, text: str, is_error: bool = False) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": text,
        **({"is_error": True} if is_error else {}),
    }
