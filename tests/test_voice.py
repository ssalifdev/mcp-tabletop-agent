"""Voice front-end: VAD on synthetic audio, session routing, voice approvals, barge-in.

No microphone or speech model is needed. The real Qwen3-ASR check at the bottom
runs only with TABLETOP_ASR_TESTS=1 (it loads a 1.9 GB model).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tabletop.agent.approval import ApprovalRequest
from tabletop.agent.cli import interactive
from tabletop.agent.llm import LLMResponse, ScriptedLLM, call, reply
from tabletop.agent.loop import Agent
from tabletop.agent.runtime import AgentConfig
from tabletop.sim.predicates import evaluate
from tabletop.sim.symbolic import SymbolicBackend
from tabletop.skills import Skills
from tabletop.voice.asr import DEFAULT_MODEL, FakeTranscriber, echoes_hint, scene_context
from tabletop.voice.session import VoiceApprover, VoiceSession, is_stop, normalise
from tabletop.voice.tts import SilentSpeaker
from tabletop.voice.vad import FRAME, SAMPLE_RATE, Segmenter, VadConfig
from tests.test_agent import RED_IN_BOWL, do, plan

RNG = np.random.default_rng(0)


def noise(seconds: float, amp: float = 0.002) -> np.ndarray:
    return (RNG.standard_normal(int(seconds * SAMPLE_RATE)) * amp).astype(np.float32)


def speech(seconds: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * 220 * t) + noise(seconds)).astype(np.float32)


def frames(audio: np.ndarray) -> Iterator[np.ndarray]:
    for i in range(0, len(audio), FRAME):
        yield audio[i : i + FRAME]


def segment(audio: np.ndarray, cfg: VadConfig | None = None) -> tuple[list[float], int]:
    starts = {"n": 0}

    def started() -> None:
        starts["n"] += 1

    seg = Segmenter(cfg or VadConfig(), on_speech_start=started)
    lengths = [u.seconds for f in frames(audio) for u in seg.feed(f)]
    return lengths, starts["n"]


# -------------------------------------------------------------------- VAD
def test_one_utterance_with_preroll_and_trailing_pause() -> None:
    lengths, starts = segment(np.concatenate([noise(0.5), speech(0.8), noise(1.0)]))
    assert starts == 1 and len(lengths) == 1
    assert 0.8 + 0.2 <= lengths[0] <= 0.8 + 0.3 + 0.75  # speech + pre-roll + end pause


def test_clicks_are_ignored_but_a_short_word_is_kept() -> None:
    audio = np.concatenate(
        [noise(0.3), speech(0.6), noise(1.0), speech(0.03), noise(1.0), speech(0.12), noise(1.0)]
    )
    seg = Segmenter()
    utts = [u for f in frames(audio) for u in seg.feed(f)]
    assert len(utts) == 2, "a 30 ms click spans at most 2 frames and never starts an utterance"
    # A quick "Stop!" is only ~120 ms of loud sound; it used to be dropped (minimum was 250 ms).
    assert utts[1].voiced_ms == pytest.approx(120, abs=30)
    assert utts[0].voiced_ms >= 500


def test_long_speech_is_cut_at_the_maximum() -> None:
    lengths, _ = segment(
        np.concatenate([noise(0.2), speech(3.0), noise(1.0)]), VadConfig(max_utterance_s=2.0)
    )
    assert lengths[0] == pytest.approx(2.0, abs=0.05), "cut at the maximum"
    assert len(lengths) == 2, "the rest of the speech becomes the next utterance"


def test_quiet_room_noise_never_triggers() -> None:
    assert segment(noise(5.0, amp=0.004)) == ([], 0)


# ---------------------------------------------------------------- routing
class FakeAgent:
    def __init__(self) -> None:
        self.cancelled = 0

    def cancel(self) -> None:
        self.cancelled += 1


def make_session(**kw: Any) -> tuple[VoiceSession, SilentSpeaker, list[str]]:
    out: list[str] = []
    speaker = SilentSpeaker()
    return VoiceSession(FakeTranscriber([]), speaker, write=out.append, **kw), speaker, out


def test_routing_idle_busy_stop_and_approval() -> None:
    s, speaker, out = make_session()
    agent = FakeAgent()
    s.attach(agent)  # type: ignore[arg-type]

    s.handle("Put the red cube in the bowl.", "voice", asr_s=0.3)
    assert s.inbox.get_nowait() == "Put the red cube in the bowl."
    assert 'heard: "Put the red cube in the bowl."' in out[-1]

    s.running.set()
    s.handle("and the blue one too", "voice")
    assert s.inbox.empty() and "busy" in out[-1]
    s.handle("Stop!", "voice")
    assert agent.cancelled == 1 and speaker.said[-1] == "Stopping."

    s.awaiting_approval.set()
    s.handle("Yes.", "voice")
    assert s.answers.get_nowait() == "yes" and agent.cancelled == 1


@pytest.mark.parametrize(
    ("text", "stop"),
    [
        ("Stop!", True),
        ("Stop! Stop.", True),
        ("Please stop.", True),
        ("Stop the robot.", True),
        ("Robot, halt!", True),
        ("Freeze", True),
        ("Put the red cube in the bowl.", False),
        ("Stop after you put the red cube in the white bowl.", False),  # an instruction, not a stop
        ("Stopping", False),
        ("", False),
    ],
)
def test_is_stop(text: str, stop: bool) -> None:
    assert is_stop(normalise(text)) is stop


def test_a_quick_spoken_stop_cancels_a_running_instruction() -> None:
    """Regression: a short "Stop!" (~120 ms of loud sound) was dropped before it was transcribed."""
    audio = np.concatenate([noise(0.5), speech(0.12), noise(1.0)])
    agent = FakeAgent()
    s = VoiceSession(FakeTranscriber(["Stop!"]), SilentSpeaker(), frames(audio), write=lambda _: None)
    s.attach(agent)  # type: ignore[arg-type]
    s.running.set()
    s.start(keyboard=False)
    s._threads[0].join(timeout=5)
    assert agent.cancelled == 1


def test_stop_is_never_mistaken_for_our_own_voice() -> None:
    s, speaker, _ = make_session()
    agent = FakeAgent()
    s.attach(agent)  # type: ignore[arg-type]
    s.running.set()
    speaker.say("Stopped.")  # "stop" vs "Stopped." scores 0.73, over the echo threshold
    s.handle("Stop.", "voice")
    assert agent.cancelled == 1


def test_short_sounds_only_count_as_stop_or_an_approval_answer() -> None:
    s, _, out = make_session()
    agent = FakeAgent()
    s.attach(agent)  # type: ignore[arg-type]

    s.handle("Hmm.", "voice", voiced_ms=120)  # a cough or a click, transcribed
    assert s.inbox.empty() and "ignored a short sound" in out[-1]
    s.handle("Stop.", "voice", voiced_ms=120)  # idle: goes to the fast path (arm home)
    assert s.inbox.get_nowait() == "Stop."

    s.awaiting_approval.set()
    s.handle("Yes.", "voice", voiced_ms=120)
    assert s.answers.get_nowait() == "yes"

    s.awaiting_approval.clear()
    s.running.set()
    s.handle("Stop!", "voice", voiced_ms=90)
    assert agent.cancelled == 1


def test_hint_text_read_back_by_the_speech_model_is_detected() -> None:
    hint = scene_context(SymbolicBackend().observe())
    leaked = (  # a real transcript from a demo run, which started a pointless model call
        "Commands to a robot arm on a table. Objects: black bowl, blue cube, green cube, red cube, "
        "white bowl, yellow sphere. Regions: left, center, right. Words: put, place, pick up, stack"
    )
    assert echoes_hint(leaked, hint)
    assert echoes_hint(hint, hint)
    assert not echoes_hint("Put the red cube in the white bowl, then stack blue on green.", hint)
    assert not echoes_hint("Place the yellow sphere at x 0.55, y 0.30.", hint)
    assert not echoes_hint("Stop.", hint), "short replies also appear in the hint"
    assert not echoes_hint("go home stop yes no scene look", ""), "no hint, nothing to echo"


def test_own_voice_is_not_taken_as_a_command() -> None:
    s, speaker, _ = make_session()
    speaker.say("I need your approval to pick in the caution zone. Say yes or no.")
    s.handle("I need your approval to pick in the caution zone, say yes or no", "voice")
    assert s.inbox.empty()
    s.handle("I need your approval to pick in the caution zone, say yes or no", "typed")
    assert not s.inbox.empty(), "typed input is never filtered"


def test_normalise() -> None:
    assert normalise("  Stop!! ") == "stop" and normalise("Don't, please.") == "don't please"


# -------------------------------------------------------------- approvals
REQ = ApprovalRequest(
    kind="zone_action", reason="pick into caution_zone", instruction="x", zone="caution_zone", action="pick"
)


@pytest.mark.parametrize(
    ("answers", "approved"),
    [(["yes"], True), (["no"], False), (["banana", "nope"], False), (["banana", "yeah"], True)],
)
def test_voice_approver(answers: list[str], approved: bool) -> None:
    s, speaker, _ = make_session(approval_timeout_s=2.0)

    def answer() -> None:
        while not s.awaiting_approval.is_set():
            time.sleep(0.01)
        for a in answers:
            s.handle(a, "voice")
            time.sleep(0.05)

    threading.Thread(target=answer, daemon=True).start()
    decision = VoiceApprover(s).request(REQ)
    assert decision.approved is approved
    assert "pick in the caution zone" in speaker.said[0]
    if answers[0] == "banana":
        assert "Please say yes or no." in speaker.said
    assert not s.awaiting_approval.is_set()


def test_silence_means_no() -> None:
    s, _, _ = make_session(approval_timeout_s=0.2)
    decision = VoiceApprover(s).request(REQ)
    assert not decision.approved and decision.note == "no answer in time"


# ------------------------------------------------------------ end to end
def test_spoken_session_end_to_end() -> None:
    """Audio in -> VAD -> (fake) speech-to-text -> agent acts -> spoken reply -> latency -> 'quit'."""
    speaker = SilentSpeaker()
    out: list[str] = []
    session = VoiceSession(
        FakeTranscriber(["Put the red cube in the white bowl.", "Quit."]), speaker, write=out.append
    )

    def mic() -> Iterator[np.ndarray]:
        yield from frames(np.concatenate([noise(0.3), speech(0.8), noise(1.0)]))
        while session.running.is_set() or not session.inbox.empty() or not session.turns:
            time.sleep(0.01)  # speak again only after the robot has finished
        yield from frames(np.concatenate([speech(0.5), noise(1.0)]))

    session.frames = mic()
    llm = ScriptedLLM(
        [
            plan(("red", RED_IN_BOWL)),
            *do(call("pick", object_id="red_cube"), call("place", target="white_bowl")),
        ]
    )
    agent = Agent(
        llm, Skills(SymbolicBackend()), AgentConfig(), on_event=session.on_event, approver=session.approver()
    )
    session.attach(agent)
    session.start(keyboard=False)
    last = interactive(agent, {}, read=session.read, write=out.append)

    assert last is not None and last.status == "succeeded"
    assert evaluate(agent.skills.backend.observe(), "in(red_cube, white_bowl)")
    hint = session.transcriber.contexts[0]  # type: ignore[attr-defined]
    assert "white bowl" in hint and "yellow sphere" in hint, "speech-to-text is biased to the scene"
    assert speaker.said == ["Okay.", "Done."]
    (turn,) = session.turns
    assert set(turn) == {"asr_s", "first_action_s", "agent_s", "end_to_end_s"}
    first, total = turn["first_action_s"], turn["end_to_end_s"]
    assert first is not None and total is not None and first <= total
    assert any(line.startswith("  voice turn:") for line in out)


def test_saying_stop_during_a_run_cancels_it_and_sends_the_arm_home() -> None:
    speaker = SilentSpeaker()
    session = VoiceSession(FakeTranscriber([]), speaker, write=lambda _: None)
    calls = {"n": 0}

    def model(*_: Any) -> LLMResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return plan(("red", RED_IN_BOWL))
        session.handle("stop", "voice")  # the user barges in while the executor is thinking
        return reply(call("pick", object_id="red_cube"))

    agent = Agent(ScriptedLLM(model), Skills(SymbolicBackend()), on_event=session.on_event)
    session.attach(agent)
    state = agent.run("put the red cube in the white bowl")
    assert state.status == "cancelled"
    scene = agent.skills.backend.observe()
    assert evaluate(scene, "at_home()") and evaluate(scene, "on_table(red_cube)")
    assert speaker.said[-2:] == ["Stopping.", "Stopped."]


# ------------------------------------------------------------- real model
ASR_MODEL = DEFAULT_MODEL  # TABLETOP_ASR_MODEL, else assets/models, else C:\Qwen3-ASR-0.6B


@pytest.mark.skipif(
    os.environ.get("TABLETOP_ASR_TESTS") != "1", reason="set TABLETOP_ASR_TESTS=1 to load the model"
)
@pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows voice to synthesise test speech")
def test_qwen_transcribes_synthesised_speech(tmp_path: Path) -> None:
    pytest.importorskip("qwen_asr")
    if not (ASR_MODEL / "config.json").is_file():
        pytest.skip(f"no model at {ASR_MODEL}")
    from tabletop.voice.asr import QwenTranscriber, scene_context

    audio = synthesise("Put the yellow sphere in the white bowl.", tmp_path / "say.wav")
    hint = scene_context(SymbolicBackend().observe())
    text = QwenTranscriber(ASR_MODEL).transcribe(audio, context=hint).lower()
    # Without the scene hint this synthetic voice is heard as "yellow fish ... white bottle".
    assert "yellow sphere" in text and "white bowl" in text


def synthesise(text: str, path: Path) -> np.ndarray:
    """Render text to 16 kHz mono with the Windows SAPI voice."""
    import wave

    import comtypes.client

    stream = comtypes.client.CreateObject("SAPI.SpFileStream")
    fmt = comtypes.client.CreateObject("SAPI.SpAudioFormat")
    fmt.Type = 18  # SAFT16kHz16BitMono
    stream.Format = fmt
    stream.Open(str(path), 3)  # SSFMCreateForWrite
    voice = comtypes.client.CreateObject("SAPI.SpVoice")
    voice.AudioOutputStream = stream
    voice.Speak(text)
    stream.Close()
    with wave.open(str(path), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return (pcm.astype(np.float32) / 32768.0).astype(np.float32)


# ------------------------------------------------------------------ Kokoro
class FakePlayer:
    """Pretends each clip plays for its real duration; records what was played."""

    def __init__(self) -> None:
        self.played: list[int] = []
        self.stops = 0
        self._until = 0.0

    def play(self, audio: np.ndarray, rate: int) -> None:
        self.played.append(len(audio))
        self._until = time.monotonic() + len(audio) / rate

    def active(self) -> bool:
        return time.monotonic() < self._until

    def stop(self) -> None:
        self.stops += 1
        self._until = 0.0


def fake_synth(text: str) -> np.ndarray:
    return np.zeros(int(24_000 * 0.05 * len(text.split())), dtype=np.float32)  # 50 ms per word


def wait_until(cond: Any, timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_kokoro_speaker_plays_sentences_in_order() -> None:
    from tabletop.voice.tts import KokoroSpeaker

    player = FakePlayer()
    s = KokoroSpeaker(synth=fake_synth, player=player, warm_up=False)
    try:
        s.say("Okay.")
        s.say("I need your approval to place in the caution zone.")
        assert s.speaking()
        assert wait_until(lambda: len(player.played) == 2 and not s.speaking())
        assert player.played[0] < player.played[1]
        assert "Okay." in s.recent()
    finally:
        s.close()


def test_kokoro_barge_in_drops_queued_speech() -> None:
    from tabletop.voice.tts import KokoroSpeaker

    player = FakePlayer()
    s = KokoroSpeaker(synth=fake_synth, player=player, warm_up=False)
    try:
        s.say("one two three four five six seven eight nine ten")  # 0.5 s
        assert wait_until(lambda: player.active())
        s.say("this must never be heard")
        s.stop()  # the user started talking
        assert not s.speaking() and player.stops >= 1
        time.sleep(0.3)
        assert len(player.played) == 1, "queued speech is dropped on barge-in"
    finally:
        s.close()


def test_voice_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    from tabletop.voice import tts

    def broken(*_: Any, **__: Any) -> Any:
        raise ImportError("No module named 'kokoro'")

    monkeypatch.setattr(tts, "KokoroSpeaker", broken)
    monkeypatch.setattr(tts, "SapiSpeaker", SilentSpeaker)  # stand-in for the Windows voice
    monkeypatch.setattr(tts.sys, "platform", "win32")
    assert isinstance(tts.default_speaker("kokoro"), SilentSpeaker)
    assert isinstance(tts.default_speaker("off"), SilentSpeaker)


@pytest.mark.skipif(
    os.environ.get("TABLETOP_TTS_TESTS") != "1", reason="set TABLETOP_TTS_TESTS=1 to load Kokoro"
)
def test_real_kokoro_synthesises_speech() -> None:
    pytest.importorskip("kokoro")
    from tabletop.voice.tts import load_kokoro

    synth = load_kokoro()
    t0 = time.perf_counter()
    synth("Ready.")  # warm-up
    audio = synth("I need your approval to place in the caution zone. Say yes or no.")
    assert 2.0 < len(audio) / 24_000 < 8.0, "a few seconds of 24 kHz speech"
    assert float(np.abs(audio).max()) > 0.05, "not silence"
    assert time.perf_counter() - t0 < 60
