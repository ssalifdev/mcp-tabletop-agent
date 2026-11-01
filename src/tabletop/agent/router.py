"""Deterministic fast paths: commands that never need an LLM.

"go home" or "stop" must work even when the model is slow, rate limited or
down, and must cost nothing. Anything not matched exactly goes to the agent;
being conservative here is the point, so near-misses are not guessed at.
"""

from __future__ import annotations

import re

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:stop|halt|freeze|abort)$"), "go_home"),
    (re.compile(r"^(?:go|return|move)?\s*(?:back\s+)?(?:to\s+)?(?:the\s+)?home(?:\s+position)?$"), "go_home"),
    (re.compile(r"^open(?:\s+the)?\s+gripper$"), "open_gripper"),
    (re.compile(r"^close(?:\s+the)?\s+gripper$"), "close_gripper"),
)


def _normalise(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[.!?,]+", " ", text)
    text = re.sub(r"\b(?:please|now|robot)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def route(instruction: str) -> str | None:
    """Return the skill to call directly, or None to hand the instruction to the agent."""
    norm = _normalise(instruction)
    for pattern, skill in _PATTERNS:
        if pattern.match(norm):
            return skill
    return None
