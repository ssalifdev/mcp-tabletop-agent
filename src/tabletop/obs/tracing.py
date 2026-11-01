"""OpenTelemetry traces for agent runs, built from the run's event stream.

One root span per run ("agent.run"), with a child span per model call
("chat <model>") and per tool call ("execute_tool <name>"), timed from the
recorded latencies. Every other event (plan, verification, approval, retry...)
becomes a span event on the root. Attribute names follow the OpenTelemetry
GenAI conventions where they exist (gen_ai.*).

Spans are written as JSON lines; swap the exporter for an OTLP one to send them
to Jaeger, Langfuse, Honeycomb, etc. Attach with `JsonlTracer(path).hook` as an
Agent's on_event (thread-safe, so it works with parallel eval workers).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Span, Status, StatusCode

from tabletop.agent.state import Event, RunState

_OK_STATUSES = {"succeeded", "needs_clarification", "refused", "declined"}


class JsonlSpanExporter(SpanExporter):
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            for s in spans:
                self._file.write(s.to_json(indent=None) + "\n")
            self._file.flush()
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        with self._lock:
            self._file.close()


def _attr(value: Any) -> Any:
    if isinstance(value, str | bool | int | float):
        return value
    return json.dumps(value, default=str, separators=(",", ":"))


def _ns(seconds: float) -> int:
    return int(seconds * 1e9)


class JsonlTracer:
    def __init__(
        self, path: Path, service: str = "tabletop-agent", exporter: SpanExporter | None = None
    ) -> None:
        self.provider = TracerProvider(resource=Resource.create({"service.name": service}))
        self.provider.add_span_processor(SimpleSpanProcessor(exporter or JsonlSpanExporter(path)))
        self._tracer = self.provider.get_tracer("tabletop.agent")
        self._roots: dict[str, Span] = {}
        self._lock = threading.Lock()

    def _root(self, state: RunState, ev: Event) -> Span:
        with self._lock:
            root = self._roots.get(state.run_id)
            if root is None:
                root = self._tracer.start_span(
                    "agent.run",
                    start_time=_ns(ev.t),
                    attributes={
                        "tabletop.run_id": state.run_id,
                        "tabletop.instruction": state.instruction,
                        "tabletop.prompt_version": state.prompt_version,
                        "gen_ai.request.model": state.model,
                        **{f"tabletop.meta.{k}": _attr(v) for k, v in state.meta.items() if k != "scene"},
                    },
                )
                self._roots[state.run_id] = root
            return root

    def hook(self, state: RunState, ev: Event) -> None:
        root = self._root(state, ev)
        ctx = trace.set_span_in_context(root)
        d = ev.data
        end = _ns(ev.t)
        if ev.kind == "llm_call":
            span = self._tracer.start_span(
                f"chat {d.get('model', '')}",
                context=ctx,
                start_time=end - _ns(d.get("latency_s", 0.0)),
                attributes={
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": state.model,
                    "gen_ai.response.model": d.get("model", ""),
                    "gen_ai.response.finish_reasons": [d.get("stop_reason", "")],
                    "gen_ai.usage.input_tokens": d.get("input_tokens", 0),
                    "gen_ai.usage.output_tokens": d.get("output_tokens", 0),
                    "tabletop.role": d.get("role", ""),
                    "tabletop.tool_calls": _attr([c["name"] for c in d.get("tool_calls", [])]),
                },
            )
            span.end(end_time=end)
        elif ev.kind == "tool_call":
            span = self._tracer.start_span(
                f"execute_tool {d['name']}",
                context=ctx,
                start_time=end - _ns(d.get("latency_s", 0.0)),
                attributes={
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": d["name"],
                    "tabletop.tool.args": _attr(d.get("args", {})),
                    "tabletop.tool.ok": bool(d.get("ok")),
                    "tabletop.tool.error_code": str(d.get("error_code") or ""),
                },
            )
            if not d.get("ok"):
                span.set_status(Status(StatusCode.ERROR, str(d.get("message", ""))))
            span.end(end_time=end)
        elif ev.kind == "run_finished":
            c = state.counters
            root.set_attributes(
                {
                    "tabletop.status": d["status"],
                    "tabletop.outcome": d["outcome"],
                    "tabletop.llm_calls": c.llm_calls,
                    "tabletop.tool_calls": c.tool_calls,
                    "tabletop.replans": c.replans,
                    "gen_ai.usage.input_tokens": c.input_tokens,
                    "gen_ai.usage.output_tokens": c.output_tokens,
                }
            )
            if d["status"] not in _OK_STATUSES:
                root.set_status(Status(StatusCode.ERROR, d["outcome"]))
            root.end(end_time=end)
            with self._lock:
                self._roots.pop(state.run_id, None)
        else:
            root.add_event(ev.kind, attributes={k: _attr(v) for k, v in d.items()}, timestamp=end)

    def close(self) -> None:
        self.provider.shutdown()
