"""A hands-free session: speak instructions, hear replies, say "stop" to interrupt.

    microphone ─► VAD ─► speech-to-text ─┐
    keyboard ────────────────────────────┼─► handle(text)
                                         │     approval pending?  → yes / no answer
                                         │     run in progress?   → "stop" cancels it (barge-in)
                                         │     otherwise          → next instruction
    agent events ─► spoken replies (interrupted as soon as you speak) + latency per turn

The text path is the same as typing in the interactive session (cli.interactive),
so fast paths, clarifying questions, approvals and guardrails all behave the same.
"""

from __future__ import annotations

import queue
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable
from difflib import SequenceMatcher

from tabletop.agent.approval import ApprovalDecision, ApprovalRequest
from tabletop.agent.loop import Agent
from tabletop.agent.state import Event, RunState
from tabletop.voice.asr import Transcriber, echoes_hint, scene_context
from tabletop.voice.tts import Speaker
from tabletop.voice.vad import Audio, Segmenter, VadConfig

STOP_WORDS = frozenset({"stop", "halt", "freeze", "abort"})
MAX_STOP_PHRASE_WORDS = 5  # "please stop the robot now" yes; a long instruction mentioning stop, no
SHORT_UTTERANCE_MS = 250  # clips with less loud audio are coughs and clicks, unless they say stop/yes/no
YES = frozenset(
    {"yes", "y", "yeah", "yep", "approve", "approved", "go ahead", "do it", "ok", "okay", "sure", "confirm"}
)
NO = frozenset({"no", "n", "nope", "deny", "denied", "don't", "do not", "negative", "cancel"})
MOTION_TOOLS = frozenset({"pick", "place", "move_to", "go_home", "open_gripper", "close_gripper"})
_EOF = "\x00eof"


def normalise(text: str) -> str:
    text = re.sub(r"[^\w\s']", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def is_stop(norm: str) -> bool:
    """A short phrase containing a stop word: "stop", "Stop! Stop!", "please stop", "robot, halt"."""
    words = norm.split()
    return 0 < len(words) <= MAX_STOP_PHRASE_WORDS and any(w in STOP_WORDS for w in words)


def _first_sentence(text: str, limit: int = 160) -> str:
    s = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return s if len(s) <= limit else s[: limit - 1] + "…"


class VoiceSession:
    def __init__(
        self,
        transcriber: Transcriber,
        speaker: Speaker,
        frames: Iterable[Audio] | None = None,
        vad: VadConfig | None = None,
        write: Callable[[str], None] = print,
        approval_timeout_s: float = 30.0,
        echo_threshold: float = 0.6,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.transcriber = transcriber
        self.speaker = speaker
        self.frames = frames
        self.vad = vad or VadConfig()
        self.write = write
        self.approval_timeout_s = approval_timeout_s
        self.echo_threshold = echo_threshold
        self.clock = clock
        self.agent: Agent | None = None
        self.inbox: queue.Queue[str] = queue.Queue()
        self.answers: queue.Queue[str] = queue.Queue()
        self.running = threading.Event()
        self.awaiting_approval = threading.Event()
        self._turn: dict[str, float | None] = {}
        self._threads: list[threading.Thread] = []
        self.turns: list[dict[str, float | None]] = []  # latency of every finished turn

    # ------------------------------------------------------------ wiring
    def attach(self, agent: Agent) -> None:
        self.agent = agent

    def approver(self) -> VoiceApprover:
        return VoiceApprover(self)

    def start(self, keyboard: bool = True) -> None:
        if self.frames is not None:
            self._spawn(self._listen, "voice-listener")
        if keyboard:
            self._spawn(self._keyboard, "keyboard")

    def _spawn(self, fn: Callable[[], None], name: str) -> None:
        t = threading.Thread(target=fn, daemon=True, name=name)
        t.start()
        self._threads.append(t)

    def close(self) -> None:
        self.inbox.put(_EOF)
        self.speaker.close()

    # ------------------------------------------------------------ inputs
    def _listen(self) -> None:
        assert self.frames is not None
        seg = Segmenter(self.vad, on_speech_start=self._barge_in, clock=self.clock)
        for frame in self.frames:
            for utt in seg.feed(frame):
                t0 = self.clock()
                hint = self._context()
                try:
                    text = self.transcriber.transcribe(utt.audio, context=hint)
                except Exception as e:  # a bad transcription must not kill the listener
                    self.write(f"  (speech-to-text failed: {e})")
                    continue
                if echoes_hint(text, hint):
                    self.write("  (ignored a sound: the speech model read back its hint text)")
                    continue
                self.handle(
                    text, "voice", asr_s=self.clock() - t0, heard_at=utt.ended_at, voiced_ms=utt.voiced_ms
                )

    def _keyboard(self) -> None:
        for line in sys.stdin:
            self.handle(line, "typed")
        self.inbox.put(_EOF)

    def _context(self) -> str:
        """Bias speech-to-text towards what is on the table right now."""
        if self.agent is None:
            return ""
        try:
            return scene_context(self.agent.skills.backend.observe())
        except Exception:
            return ""

    def _barge_in(self) -> None:
        if self.speaker.speaking():
            self.speaker.stop()

    def _is_echo(self, norm: str) -> bool:
        """The microphone hearing our own voice (use a headset to avoid it altogether)."""
        return any(
            SequenceMatcher(None, norm, normalise(said)).ratio() >= self.echo_threshold
            for said in self.speaker.recent(4.0)
        )

    def handle(
        self,
        text: str,
        source: str = "voice",
        asr_s: float | None = None,
        heard_at: float | None = None,
        voiced_ms: float | None = None,
    ) -> None:
        text = text.strip()
        norm = normalise(text)
        if not norm:
            return
        stop = is_stop(norm)
        if source == "voice":
            # A stop is never taken for our own voice: "stop" resembles "Stopped." too closely.
            if not stop and self._is_echo(norm):
                return
            short = voiced_ms is not None and voiced_ms < SHORT_UTTERANCE_MS
            if short and not stop and not self.awaiting_approval.is_set():
                self.write(f'  (ignored a short sound heard as "{text}")')
                return
            self.write(
                f'  (heard: "{text}"' + (f", {asr_s:.2f}s to transcribe)" if asr_s is not None else ")")
            )
        if self.awaiting_approval.is_set():
            self.answers.put(norm)
            return
        if self.running.is_set():
            if stop and self.agent is not None:
                self.agent.cancel()
                self.speaker.say("Stopping.")
            else:
                self.write("  (busy - say 'stop' to cancel the current instruction)")
            return
        self._turn = {
            "heard_at": heard_at if heard_at is not None else self.clock(),
            "asr_s": asr_s,
            "first_action_s": None,
        }
        self.inbox.put(text)

    def read(self, prompt: str) -> str:
        """Drop-in for input() in cli.interactive: the next spoken or typed instruction."""
        self.write(prompt.rstrip() + " (speak or type)")
        while True:
            try:
                text = self.inbox.get(timeout=0.2)  # a timeout keeps Ctrl+C responsive on Windows
            except queue.Empty:
                continue
            if text == _EOF:
                raise EOFError
            return text

    # ------------------------------------------------------------ outputs
    def on_event(self, state: RunState, ev: Event) -> None:
        d = ev.data
        if ev.kind in ("run_started", "run_resumed"):
            self.running.set()
        elif ev.kind == "plan" and d.get("version") == 1:
            self.speaker.say("Okay.")
        elif (
            ev.kind == "tool_call"
            and d.get("name") in MOTION_TOOLS
            and self._turn.get("first_action_s") is None
        ):
            heard = self._turn.get("heard_at")
            if heard is not None:
                self._turn["first_action_s"] = self.clock() - heard
        elif ev.kind == "run_finished":
            self.running.clear()
            self.speaker.say(self._summary(state, d["status"], d["outcome"]))
            self._report_latency(state)

    @staticmethod
    def _summary(state: RunState, status: str, outcome: str) -> str:
        """What to say when a run ends."""
        if status == "succeeded":
            return "OK." if state.route == "fast_path" else "Done."
        if status == "needs_clarification":
            return outcome
        if status == "refused":
            return "I can't do that. " + _first_sentence(outcome)
        if status == "cancelled":
            return "Stopped."
        return f"I stopped. {_first_sentence(outcome)}"

    def _report_latency(self, state: RunState) -> None:
        heard = self._turn.get("heard_at")
        if heard is None:
            return
        turn = {
            "asr_s": self._turn.get("asr_s"),
            "first_action_s": self._turn.get("first_action_s"),
            "agent_s": round(state.elapsed, 2),
            "end_to_end_s": round(self.clock() - heard, 2),
        }
        self.turns.append(turn)
        parts = [
            f"{k.removesuffix('_s').replace('_', ' ')} {v:.2f}s" for k, v in turn.items() if v is not None
        ]
        self.write("  voice turn: " + ", ".join(parts))
        self._turn = {}


class VoiceApprover:
    """Asks out loud and waits for a spoken (or typed) yes / no. Silence or anything unclear means no."""

    def __init__(self, session: VoiceSession) -> None:
        self.session = session

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        s = self.session
        while not s.answers.empty():
            s.answers.get_nowait()
        what = (
            f"{req.action} in the {req.zone.replace('_', ' ')}" if req.zone else _first_sentence(req.reason)
        )
        prompt = f"I need your approval to {what}. Say yes or no."
        s.write(f"\n!! APPROVAL NEEDED ({req.kind}): {req.reason}\n   say or type yes / no")
        s.speaker.say(prompt)
        s.awaiting_approval.set()
        deadline = s.clock() + s.approval_timeout_s
        try:
            reprompted = False
            while (left := deadline - s.clock()) > 0:
                try:
                    ans = s.answers.get(timeout=min(left, 0.2))
                except queue.Empty:
                    continue
                if ans in YES or ans.startswith("yes "):
                    return ApprovalDecision(approved=True, note=f'said "{ans}"', approver="voice")
                if ans in NO or ans.startswith("no "):
                    return ApprovalDecision(approved=False, note=f'said "{ans}"', approver="voice")
                if not reprompted:
                    s.speaker.say("Please say yes or no.")
                    reprompted = True
            return ApprovalDecision(approved=False, note="no answer in time", approver="voice")
        finally:
            s.awaiting_approval.clear()


__all__ = ["NO", "STOP_WORDS", "YES", "VoiceApprover", "VoiceSession", "is_stop", "normalise"]
