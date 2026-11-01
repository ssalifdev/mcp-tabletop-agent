"""Give the robot instructions from the terminal.

    tabletop-agent --backend mujoco --viewer          # interactive: type instructions, watch them live
    tabletop-agent "put the red cube in the white bowl"
    tabletop-agent "stack blue on green" --backend mujoco --viewer --speed 2
    tabletop-agent "..." --grasp-fail-rate 0.3 --seed 4 --save runs/

With no instruction it starts an interactive session: one scene and one viewer window
stay open while you give instructions one after another.

Needs Anthropic credentials in the environment (ANTHROPIC_API_KEY, or an
`ant auth login` profile). If a .env file exists in the working directory,
ANTHROPIC_API_KEY is read from it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tabletop.agent.approval import Approver, AutoApprover, ConsoleApprover, DenyAll
from tabletop.agent.guardrails import GuardrailConfig
from tabletop.agent.llm import DEFAULT_MODEL, AnthropicClient
from tabletop.agent.loop import Agent
from tabletop.agent.runtime import AgentConfig, EventHook
from tabletop.agent.state import Event, RunState
from tabletop.sim.backend import SimBackend
from tabletop.sim.scenes import default_spec, random_spec
from tabletop.sim.symbolic import FaultConfig, SymbolicBackend
from tabletop.skills import Skills


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "ANTHROPIC_API_KEY" and not os.environ.get("ANTHROPIC_API_KEY"):
            os.environ["ANTHROPIC_API_KEY"] = value.strip().strip('"').strip("'")


def _print_event(state: RunState, ev: Event) -> None:
    d = ev.data
    if ev.kind == "plan":
        print(f"plan v{d['version']}  goal: {', '.join(d['goal'])}")
        for i, s in enumerate(d["steps"], 1):
            print(f"   {i}. {s}")
    elif ev.kind == "tool_call":
        mark = "ok " if d["ok"] else f"ERR {d['error_code']}"
        args = ", ".join(f"{k}={v}" for k, v in d["args"].items())
        print(f"   [{mark}] {d['name']}({args})" + ("" if d["ok"] else f" - {d['message']}"))
    elif ev.kind == "step_verified":
        verdict = "verified" if d.get("ok", True) else f"NOT verified: {d.get('failed')}"
        print(f" step {d['step'] + 1}: {verdict}")
    elif ev.kind == "auto_retry":
        print(
            f"   (harness) auto-retry {d['tool']} after {d['reason']}"
            + (f", offset {d['offset']}" if "offset" in d else "")
        )
    elif ev.kind == "approval":
        verdict = "APPROVED" if d["approved"] else "DECLINED"
        what = d.get("reason") if d["request"] == "plan" else f"{d.get('action')} in {d.get('zone')}"
        print(f"   (human) {verdict} {d['request']}: {what} [{d['approver']}]")
    elif ev.kind == "vision_check":
        if "consistent" in d:
            verdict = "agrees" if d["consistent"] else f"DISAGREES: {'; '.join(d['issues'])}"
            print(
                f" camera check {verdict}\n   sees: {d['description']}"
                + (f"\n   frame: {d['image']}" if d.get("image") else "")
            )
        else:
            print(f" camera check skipped: {d.get('skipped') or d.get('error')}")
    elif ev.kind in ("replan", "plan_rejected", "escalate"):
        print(f" {ev.kind}: {d}")
    elif ev.kind == "run_finished":
        c = state.counters
        print(
            f"\n=> {d['status'].upper()}: {d['outcome']}\n"
            f"   {c.llm_calls} model calls, {c.tool_calls} tool calls ({c.invalid_tool_calls} invalid, "
            f"{c.auto_retries} auto-retried), {c.replans} re-plans, {c.approvals_granted}/"
            f"{c.approvals_requested} approvals, {c.input_tokens}+{c.output_tokens} tokens, "
            f"{state.elapsed:.1f}s"
        )


def _backend(ns: argparse.Namespace) -> tuple[SimBackend, dict[str, Any]]:
    """The world, plus the metadata needed to rebuild it for replay."""
    spec = random_spec(ns.seed) if ns.seed is not None else default_spec()
    faults = FaultConfig(
        grasp_fail_rate=ns.grasp_fail_rate,
        place_fail_rate=ns.place_fail_rate,
        seed=ns.fault_seed if ns.fault_seed is not None else (ns.seed or 0),
    )
    meta = {
        "backend": ns.backend,
        "engine": ns.engine,
        "scene": spec.model_dump(mode="json"),
        "faults": faults.model_dump(mode="json"),
    }
    if ns.backend == "mujoco":
        from tabletop.sim.mujoco_backend import MujocoBackend

        realtime = ns.speed if ns.viewer else None  # pace motion only when someone is watching
        world = MujocoBackend(spec, faults, viewer=ns.viewer, realtime=realtime, view_camera=ns.view_camera)
        return world, meta
    return SymbolicBackend(spec, faults), meta


def _start_voice(ns: argparse.Namespace) -> tuple[Any, Any]:
    """Load the speech model, open the microphone and the voice. Returns (session, microphone)."""
    from tabletop.voice.asr import DEFAULT_MODEL, QwenTranscriber
    from tabletop.voice.mic import Microphone
    from tabletop.voice.session import VoiceSession
    from tabletop.voice.tts import TtsKind, default_speaker

    device: int | str | None = int(ns.mic) if ns.mic and ns.mic.isdigit() else ns.mic
    kind: TtsKind = "off" if ns.no_tts else ns.tts
    print(
        "loading the speech-to-text model" + (" and the Kokoro voice" if kind == "kokoro" else "") + "...",
        flush=True,
    )
    t0 = time.perf_counter()
    # One after the other, never in parallel: while Qwen loads, transformers/accelerate build
    # modules on the "meta" device process-wide, so a Kokoro built at the same time comes
    # out empty ("Cannot copy out of meta tensor", or "cannot import name 'AlbertModel'").
    asr = QwenTranscriber(ns.asr_model or DEFAULT_MODEL).load()
    speaker = default_speaker(kind, ns.tts_voice)
    print(
        f"ready in {time.perf_counter() - t0:.1f}s "
        f"(speech-to-text on {asr.device}, voice: {type(speaker).__name__})"
    )
    mic = Microphone(device)
    session = VoiceSession(asr, speaker, mic.frames())
    return session, mic


QUIT = frozenset({"quit", "exit", "q"})
HELP = (
    "Type an instruction, e.g. 'put the red cube in the white bowl, then stack blue on green'.\n"
    "  scene  list the objects on the table      stop / home  send the arm home (no model call)\n"
    "  skip   drop a pending question            quit         leave\n"
    "  look   describe what the camera sees (MuJoCo + Claude vision)\n"
    "  Ctrl+C stops the current instruction and sends the arm home."
)
LOOK = frozenset({"look", "what do you see", "what can you see", "describe the table"})


def describe_scene(skills: Skills) -> str:
    scene = skills.backend.observe()
    lines = [
        f"  {o.id:14s} on {o.support:12s} at ({o.position.x:.2f}, {o.position.y:.2f})" for o in scene.objects
    ]
    g = scene.gripper
    lines.append(f"  gripper        {'holding ' + g.holding if g.holding else 'empty'}")
    return "\n".join(lines)


def interactive(
    agent: Agent,
    meta: dict[str, Any],
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    look: Callable[[], str] | None = None,
) -> RunState | None:
    """Prompt for instructions until 'quit'. The scene (and viewer) persist between instructions.

    look: describes the camera view (wired up when a camera and a vision model are available).
    """
    write(HELP)
    pending: tuple[str, str] | None = None  # (instruction, question) waiting for the user's answer
    last: RunState | None = None
    while True:
        try:
            line = read("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        cmd = line.lower().strip(" .!?,;:")  # spoken input arrives punctuated ("Quit.")
        if cmd in QUIT:
            break
        if cmd == "scene":
            write(describe_scene(agent.skills))
            continue
        if cmd in LOOK:
            if look is None:
                write("  (no camera: 'look' needs --backend mujoco)")
                continue
            try:
                write(f"  camera: {look()}")
            except Exception as e:  # a failed look never ends the session
                write(f"  (could not look: {e})")
            continue
        if cmd == "skip":
            pending = None
            continue
        instruction = line
        if pending is not None:
            instruction = f"{pending[0]}\n(Clarification - Q: {pending[1]} A: {line})"
            pending = None
        try:
            last = agent.run(instruction, meta=meta)
        except KeyboardInterrupt:
            write("\ninterrupted - sending the arm home")
            agent.skills.call("go_home")
            continue
        if last.status == "needs_clarification" and last.question:
            pending = (instruction, last.question)
            write("(answer the question above, or type 'skip')")
    return last


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instruction", nargs="?", help="run one instruction; omit for an interactive session")
    p.add_argument("--backend", choices=["symbolic", "mujoco"], default="symbolic")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium")
    p.add_argument("--seed", type=int, help="random scene seed (default: the fixed demo scene)")
    p.add_argument("--grasp-fail-rate", type=float, default=0.0)
    p.add_argument("--place-fail-rate", type=float, default=0.0)
    p.add_argument(
        "--fault-seed",
        type=int,
        help="seed for injected failures only (default: --seed), e.g. 245 for the demo",
    )
    p.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer (with --backend mujoco)")
    p.add_argument(
        "--view-camera",
        choices=["overview", "top"],
        help="start the viewer from a fixed camera instead of free",
    )
    p.add_argument(
        "--speed", type=float, default=1.0, help="motion playback speed in the viewer (1 = real time)"
    )
    p.add_argument("--save", type=Path, help="directory to save the run state JSON into")
    p.add_argument(
        "--approve",
        choices=["ask", "auto", "deny"],
        default="ask",
        help="who answers approval requests: ask on the terminal (default; deny if no terminal), "
        "approve everything, or deny everything",
    )
    p.add_argument("--supervised", action="store_true", help="require approval for every plan")
    p.add_argument(
        "--engine",
        choices=["custom", "langgraph"],
        default="custom",
        help="control loop: the hand-written loop or the LangGraph graph (same behaviour)",
    )
    p.add_argument("--trace", type=Path, help="append OpenTelemetry spans to this JSONL file")
    voice = p.add_argument_group("voice (interactive sessions only)")
    voice.add_argument("--voice", action="store_true", help="speak instructions; say 'stop' to interrupt")
    voice.add_argument(
        "--asr-model",
        type=Path,
        help="local Qwen3-ASR folder (default: TABLETOP_ASR_MODEL, else assets/models/Qwen3-ASR-0.6B)",
    )
    voice.add_argument("--mic", help="input device index or name (see --list-mics)")
    voice.add_argument("--list-mics", action="store_true", help="list audio input devices and exit")
    voice.add_argument(
        "--tts",
        choices=["kokoro", "windows", "off"],
        default="kokoro",
        help="spoken replies: local Kokoro voice (default, else Windows), the Windows voice, or none",
    )
    voice.add_argument(
        "--tts-voice", default="af_heart", help="Kokoro voice, e.g. af_heart, af_bella, am_michael, bf_emma"
    )
    voice.add_argument("--no-tts", action="store_true", help="same as --tts off")
    p.add_argument(
        "--vision",
        choices=["off", "warn", "escalate"],
        default="off",
        help="after a goal is verified, check a camera frame with Claude vision (MuJoCo only); "
        "warn reports a disagreement, escalate hands the run to a human",
    )
    p.add_argument("--frames", type=Path, help="save the camera frames of vision checks here")
    ns = p.parse_args(argv)

    if ns.list_mics:
        from tabletop.voice.mic import list_devices

        print(list_devices())
        return 0
    if ns.voice and ns.instruction is not None:
        p.error("--voice is for interactive sessions; leave out the instruction")

    hooks: list[EventHook] = [_print_event]
    tracer = None
    if ns.trace:
        from tabletop.obs.tracing import JsonlTracer

        tracer = JsonlTracer(ns.trace)
        hooks.append(tracer.hook)

    def on_event(state: RunState, ev: Event) -> None:
        for h in hooks:
            h(state, ev)

    session = mic = None
    if ns.voice:
        session, mic = _start_voice(ns)
        hooks.append(session.on_event)

    approver: Approver
    if ns.approve == "auto":
        approver = AutoApprover()
    elif ns.approve == "ask" and session is not None:
        approver = session.approver()
    elif ns.approve == "ask" and sys.stdin.isatty():
        approver = ConsoleApprover()
    else:
        approver = DenyAll()

    _load_dotenv()
    agent_cls: type[Agent] = Agent
    if ns.engine == "langgraph":
        from tabletop.agent.graph import GraphAgent

        agent_cls = GraphAgent
    world, meta = _backend(ns)
    render: Callable[[], bytes] | None = getattr(world, "render", None)
    vision = None
    look: Callable[[], str] | None = None
    if render is not None:  # the MuJoCo backend has a camera
        from tabletop.agent.vision import ClaudeVision

        vision = ClaudeVision(model=ns.model)
        frame = render

        def look() -> str:
            text = vision.describe(frame())
            if session is not None:
                session.speaker.say(text)
            return text

    elif ns.vision != "off":
        print("(--vision needs a camera: use --backend mujoco; continuing without camera checks)")
    agent = agent_cls(
        AnthropicClient(model=ns.model, effort=ns.effort),
        Skills(world),
        AgentConfig(guardrails=GuardrailConfig(require_plan_approval=ns.supervised), vision=ns.vision),
        on_event=on_event,
        state_dir=ns.save,
        approver=approver,
        vision=vision,
        frames_dir=ns.frames,
    )
    try:
        if ns.instruction is None:
            if session is not None:
                session.attach(agent)
                session.start(keyboard=True)
                session.speaker.say("Ready.")
                last = interactive(agent, meta, read=session.read, look=look)
            else:
                last = interactive(agent, meta, look=look)
            return 0 if last is None or last.status == "succeeded" else 1
        instruction = ns.instruction
        state = agent.run(instruction, meta=meta)
        while state.status == "needs_clarification" and sys.stdin.isatty():
            try:
                answer = input(f"\n? {state.question}\n> ").strip()
            except EOFError:  # some shells report a tty but have no input attached
                break
            if not answer:
                break
            instruction = f"{instruction}\n(Clarification - Q: {state.question} A: {answer})"
            state = agent.run(instruction, meta=meta)
        if ns.save:
            print(f"   state saved to {ns.save / (state.run_id + '.json')}")
        if ns.viewer and sys.stdin.isatty():
            input("\npress Enter to close the viewer")
        return 0 if state.status == "succeeded" else 1
    finally:
        if session is not None:
            session.close()
        if mic is not None:
            mic.close()
        if tracer is not None:
            tracer.close()
        close = getattr(world, "close", None)
        if close is not None:
            close()


if __name__ == "__main__":
    raise SystemExit(main())
