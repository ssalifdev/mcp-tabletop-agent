"""LLM clients behind one small interface.

The harness only needs: send (system, messages, tools), get back text, tool calls,
token usage and the raw content blocks (which must be appended back unchanged so
thinking blocks stay valid). Two implementations:

* AnthropicClient - Claude via the official SDK.
* ScriptedLLM     - deterministic replies for unit tests and the CI smoke eval.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Effort = Literal["low", "medium", "high", "xhigh", "max"]
DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class LLMResponse:
    content: list[dict[str, Any]]  # raw blocks, appended back to history unchanged
    stop_reason: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""

    @property
    def text(self) -> str:
        return "\n".join(b["text"] for b in self.content if b.get("type") == "text").strip()

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [
            ToolCall(id=b["id"], name=b["name"], input=dict(b.get("input") or {}))
            for b in self.content
            if b.get("type") == "tool_use"
        ]


class LLMError(RuntimeError):
    """The model could not produce a usable response (refusal, transport failure...)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind


class LLMClient(Protocol):
    model: str

    def complete(
        self, system: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse: ...


class AnthropicClient:
    """Claude through the Messages API.

    A hand-written loop (not the SDK tool runner) is used on purpose: the harness
    owns verification, retries, budgets and approval between every call.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: Effort = "medium",
        max_tokens: int = 16000,
        fallbacks: bool = True,
        client: Any = None,
    ) -> None:
        import anthropic  # imported lazily so tests never need the SDK or a key

        self._anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks

    def complete(
        self, system: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": list(messages),
            "tools": list(tools),
            "output_config": {"effort": self.effort},
        }
        if self.fallbacks:
            # On a safety decline the API re-runs the request on Anthropic's recommended model.
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        a = self._anthropic
        try:
            msg = self.client.beta.messages.create(**kwargs)
        except a.BadRequestError as e:
            raise LLMError("bad_request", e.message) from e
        except a.AuthenticationError as e:
            raise LLMError("auth", "invalid or missing Anthropic credentials") from e
        except a.RateLimitError as e:
            raise LLMError("rate_limited", e.message) from e
        except a.APIStatusError as e:
            raise LLMError(f"http_{e.status_code}", e.message) from e
        except a.APIConnectionError as e:
            raise LLMError("connection", str(e)) from e
        except TypeError as e:
            if "authentication" not in str(e):
                raise
            # The SDK raises TypeError before sending when no credentials are configured.
            raise LLMError("auth", "no Anthropic credentials: set ANTHROPIC_API_KEY or add it to .env") from e
        if msg.stop_reason == "refusal":
            category = getattr(msg.stop_details, "category", None) if msg.stop_details else None
            raise LLMError("refusal", f"model declined (category={category})")
        content = [b.to_dict() for b in msg.content]
        usage = Usage(msg.usage.input_tokens or 0, msg.usage.output_tokens or 0)
        return LLMResponse(content=content, stop_reason=msg.stop_reason or "", usage=usage, model=msg.model)


# --------------------------------------------------------------------- testing
Script = Callable[[str, Sequence[dict[str, Any]], Sequence[dict[str, Any]]], LLMResponse]


def reply(*blocks: dict[str, Any], stop_reason: str | None = None) -> LLMResponse:
    """Build a scripted response from blocks made by `say` / `call`."""
    has_tool = any(b["type"] == "tool_use" for b in blocks)
    return LLMResponse(
        content=list(blocks),
        stop_reason=stop_reason or ("tool_use" if has_tool else "end_turn"),
        usage=Usage(100, 20),
        model="scripted",
    )


def say(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


_counter = 0


def call(name: str, **tool_input: Any) -> dict[str, Any]:
    global _counter
    _counter += 1
    return {"type": "tool_use", "id": f"toolu_{_counter:04d}", "name": name, "input": tool_input}


class ScriptedLLM:
    """Replays a fixed list of responses, or delegates to a function of the request.

    Records every request so tests can assert on what the harness sent.
    """

    model = "scripted"

    def __init__(self, script: Sequence[LLMResponse] | Script) -> None:
        self._fn = script if callable(script) else None
        self._queue = [] if callable(script) else list(script)
        self.requests: list[dict[str, Any]] = []

    def complete(
        self, system: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        # Deep-copy so later appends by the harness don't rewrite what was "sent".
        self.requests.append(
            {
                "system": system,
                "messages": json.loads(json.dumps(list(messages))),
                "tools": [t["name"] for t in tools],
            }
        )
        if self._fn is not None:
            return self._fn(system, messages, tools)
        if not self._queue:
            raise LLMError("script_exhausted", f"no scripted reply left for request #{len(self.requests)}")
        return self._queue.pop(0)
