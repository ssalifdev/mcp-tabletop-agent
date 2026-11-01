"""Vision cross-check: does the camera agree with what the harness believes?

The harness's world model comes from the simulator's state. On a real robot that
state comes from perception and can be wrong, so after a goal is verified the
harness can ask a vision model to compare a camera frame with its beliefs. A
disagreement is reported (warn) or handed to a human (escalate); it never makes a
failed goal count as success.

ClaudeVision sends one PNG frame plus the beliefs as text and gets back a
structured verdict (output_config.format), at low effort to keep each check cheap.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from tabletop.agent.llm import DEFAULT_MODEL, FALLBACK_BETA, Effort, LLMError, Usage
from tabletop.core.types import TABLE, Scene

CHECK_PROMPT = """You are checking a robot's beliefs about a tabletop against a camera image.

The robot believes:
{beliefs}

It claims these goals now hold:
{goals}

Look at the image. Describe in one sentence what you see on the table. Then decide whether
the beliefs and goals are consistent with the image. Report a discrepancy only if it is clearly
visible (an object in a different place, a missing stack, an object that should be in a bowl but
is not). Do not report things you cannot see because they are occluded or out of frame."""

DESCRIBE_PROMPT = (
    "Describe this tabletop scene for a robot operator in one or two short sentences: which objects "
    "are where, what is stacked on what, and what is inside the bowls. Plain sentences, no lists."
)


class VisionVerdict(BaseModel):
    description: str = Field(description="One sentence: what is on the table.")
    consistent: bool = Field(description="True if the image agrees with the beliefs and goals.")
    issues: list[str] = Field(description="Clearly visible discrepancies; empty if consistent.")


VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "consistent": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["description", "consistent", "issues"],
    "additionalProperties": False,
}


class VisionChecker(Protocol):
    usage: Usage

    def check(self, image_png: bytes, scene: Scene, goals: list[str]) -> VisionVerdict: ...

    def describe(self, image_png: bytes) -> str: ...


def beliefs(scene: Scene) -> str:
    """The harness's world model in plain English, one line per object."""
    lines = []
    for o in scene.objects:
        name = f"{o.color} {o.kind}"
        if o.kind == "bowl" or o.support == TABLE:
            lines.append(f"- {name} ({o.id}) is on the table")
        elif o.support == "gripper":
            lines.append(f"- {name} ({o.id}) is held by the gripper")
        else:
            parent = scene.get(o.support)
            where = (
                f"in the {parent.color} bowl"
                if parent and parent.kind == "bowl"
                else f"on top of {o.support}"
            )
            lines.append(f"- {name} ({o.id}) is {where}")
    holding = scene.gripper.holding
    lines.append(f"- the gripper is {'holding ' + holding if holding else 'empty'}")
    return "\n".join(lines)


def _image_block(png: bytes) -> dict[str, Any]:
    data = base64.b64encode(png).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


class ClaudeVision:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: Effort = "low",
        max_tokens: int = 4000,
        client: Any = None,
    ) -> None:
        import anthropic

        self._anthropic = anthropic
        self.client: Any = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.usage = Usage()

    def _ask(self, content: list[dict[str, Any]], output_format: dict[str, Any] | None) -> str:
        config: dict[str, Any] = {"effort": self.effort}
        if output_format is not None:
            config["format"] = output_format
        a = self._anthropic
        messages: Any = [{"role": "user", "content": content}]  # plain dicts; the SDK accepts them
        try:
            msg = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=messages,
                output_config=config,
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except a.APIStatusError as e:
            raise LLMError(f"http_{e.status_code}", e.message) from e
        except a.APIConnectionError as e:
            raise LLMError("connection", str(e)) from e
        if msg.stop_reason == "refusal":
            raise LLMError("refusal", "the vision model declined")
        self.usage.add(Usage(msg.usage.input_tokens or 0, msg.usage.output_tokens or 0))
        return "".join(b.text for b in msg.content if b.type == "text").strip()

    def check(self, image_png: bytes, scene: Scene, goals: list[str]) -> VisionVerdict:
        goal_lines = "\n".join(f"- {g}" for g in goals) or "- (none)"
        prompt = CHECK_PROMPT.format(beliefs=beliefs(scene), goals=goal_lines)
        text = self._ask(
            [_image_block(image_png), {"type": "text", "text": prompt}],
            {"type": "json_schema", "schema": VERDICT_SCHEMA},
        )
        try:
            return VisionVerdict.model_validate(json.loads(text))
        except (ValueError, ValidationError) as e:
            raise LLMError("bad_output", f"vision verdict was not valid JSON: {e}") from e

    def describe(self, image_png: bytes) -> str:
        return self._ask([_image_block(image_png), {"type": "text", "text": DESCRIBE_PROMPT}], None)


class ScriptedVision:
    """Fixed verdicts for tests; records what it was asked."""

    def __init__(
        self, verdicts: list[VisionVerdict], description: str = "A table with cubes and bowls."
    ) -> None:
        self.verdicts = list(verdicts)
        self.description = description
        self.calls: list[tuple[bytes, list[str]]] = []
        self.usage = Usage()

    def check(self, image_png: bytes, scene: Scene, goals: list[str]) -> VisionVerdict:
        self.calls.append((image_png, goals))
        self.usage.add(Usage(500, 50))
        return self.verdicts.pop(0)

    def describe(self, image_png: bytes) -> str:
        return self.description
