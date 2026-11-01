"""Text-to-speech that can be interrupted (barge-in).

Three speakers behind one interface:
  KokoroSpeaker  local Kokoro-82M neural voice (default): natural, ~0.15 s per sentence on a GPU
  SapiSpeaker    the built-in Windows voice (fallback when Kokoro is not installed)
  SilentSpeaker  no audio (--tts off, and tests)
All of them stop instantly when `stop()` is called, which the voice session does as
soon as the user starts talking.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

TtsKind = Literal["kokoro", "windows", "off"]
KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_RATE = 24_000
DEFAULT_VOICE = "af_heart"
PROJECT_MODELS = Path(__file__).resolve().parents[3] / "assets" / "models"

SVSF_ASYNC = 1
SVSF_PURGE = 2


class Speaker(Protocol):
    def say(self, text: str) -> None: ...

    def stop(self) -> None: ...

    def speaking(self) -> bool: ...

    def recent(self, window_s: float = 3.0) -> list[str]: ...

    def close(self) -> None: ...


class _History:
    def __init__(self) -> None:
        self._said: list[tuple[float, str]] = []
        self._lock = threading.Lock()

    def add(self, text: str) -> None:
        with self._lock:
            self._said.append((time.monotonic(), text))
            self._said = self._said[-10:]

    def recent(self, window_s: float) -> list[str]:
        now = time.monotonic()
        with self._lock:
            return [t for ts, t in self._said if now - ts <= window_s]


class SilentSpeaker:
    """Records what would have been said (tests, or --no-tts)."""

    def __init__(self) -> None:
        self.said: list[str] = []
        self.stops = 0
        self._history = _History()

    def say(self, text: str) -> None:
        self.said.append(text)
        self._history.add(text)

    def stop(self) -> None:
        self.stops += 1

    def speaking(self) -> bool:
        return False

    def recent(self, window_s: float = 3.0) -> list[str]:
        return self._history.recent(window_s)

    def close(self) -> None:
        pass


class SapiSpeaker:
    """Windows SAPI voice, asynchronous and interruptible."""

    def __init__(self, rate: int = 1) -> None:
        self._q: queue.Queue[tuple[str, str]] = queue.Queue()
        self._history = _History()
        self._ready = threading.Event()
        self._busy = False
        self._error: BaseException | None = None
        self._rate = rate
        self._thread = threading.Thread(target=self._run, daemon=True, name="tts")
        self._thread.start()
        self._ready.wait(10)
        if self._error is not None:
            raise RuntimeError(f"Windows speech is unavailable: {self._error}")

    def _run(self) -> None:
        try:
            import comtypes
            import comtypes.client

            comtypes.CoInitialize()
            voice: Any = comtypes.client.CreateObject("SAPI.SpVoice")
            voice.Rate = self._rate
        except BaseException as e:
            self._error = e
            self._ready.set()
            return
        self._ready.set()
        while True:
            try:
                cmd, text = self._q.get(timeout=0.05)
            except queue.Empty:
                self._busy = not bool(voice.WaitUntilDone(0))
                continue
            if cmd == "quit":
                voice.Speak("", SVSF_ASYNC | SVSF_PURGE)
                return
            if cmd == "stop":
                voice.Speak("", SVSF_ASYNC | SVSF_PURGE)
                self._busy = False
            else:
                voice.Speak(text, SVSF_ASYNC)
                self._busy = True

    def say(self, text: str) -> None:
        self._history.add(text)
        self._q.put(("say", text))

    def stop(self) -> None:
        self._q.put(("stop", ""))

    def speaking(self) -> bool:
        return self._busy

    def recent(self, window_s: float = 3.0) -> list[str]:
        return self._history.recent(window_s)

    def close(self) -> None:
        self._q.put(("quit", ""))
        self._thread.join(timeout=2)


Audio = npt.NDArray[np.float32]


class Player(Protocol):
    def play(self, audio: Audio, rate: int) -> None: ...

    def active(self) -> bool: ...

    def stop(self) -> None: ...


class SoundDevicePlayer:
    """Plays through the default output device (the headset)."""

    def __init__(self) -> None:
        import sounddevice as sd

        self._sd = sd

    def play(self, audio: Audio, rate: int) -> None:
        self._sd.play(audio, rate, blocking=False)

    def active(self) -> bool:
        try:
            return bool(self._sd.get_stream().active)
        except RuntimeError:  # nothing has been played yet
            return False

    def stop(self) -> None:
        self._sd.stop()


def kokoro_dir() -> Path | None:
    """A local copy of Kokoro-82M (scripts/fetch_assets.py --models), if there is one."""
    for d in (os.environ.get("TABLETOP_TTS_MODEL"), PROJECT_MODELS / "Kokoro-82M"):
        if d and (Path(d) / "config.json").is_file():
            return Path(d)
    return None


def load_kokoro(
    voice: str = DEFAULT_VOICE, device: str | None = None, speed: float = 1.0
) -> Callable[[str], Audio]:
    """Load Kokoro and return text -> 24 kHz mono audio. Uses a local copy, else the HF cache."""
    import torch
    from kokoro import KModel, KPipeline

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    local = kokoro_dir()
    if local is not None:
        model = KModel(
            repo_id=KOKORO_REPO, config=str(local / "config.json"), model=str(local / "kokoro-v1_0.pth")
        )
        voice_ref = str(local / "voices" / f"{voice}.pt")
    else:
        model = KModel(repo_id=KOKORO_REPO)
        voice_ref = voice
    model = model.to(device).eval()
    pipeline = KPipeline(lang_code=voice[0], repo_id=KOKORO_REPO, model=model)

    def synth(text: str) -> Audio:
        chunks = [a for _, _, a in pipeline(text, voice=voice_ref, speed=speed) if a is not None]
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(
            [c.detach().cpu().numpy() if hasattr(c, "detach") else np.asarray(c) for c in chunks]
        ).astype(np.float32)

    return synth


class KokoroSpeaker:
    """Kokoro-82M, spoken from a background thread; `stop()` cuts it off at once."""

    def __init__(
        self,
        voice: str = DEFAULT_VOICE,
        synth: Callable[[str], Audio] | None = None,
        player: Player | None = None,
        rate: int = KOKORO_RATE,
        warm_up: bool = True,
    ) -> None:
        self._synth = synth or load_kokoro(voice)
        self._player = player or SoundDevicePlayer()
        self._rate = rate
        if warm_up:
            self._synth("Ready.")  # the first synthesis is slow (~3 s); pay it now, not mid-conversation
        self._q: queue.Queue[tuple[int, str]] = queue.Queue()
        self._gen = 0  # bumped by stop(): anything queued earlier is dropped
        self._lock = threading.Lock()
        self._busy = False
        self._closed = False
        self._history = _History()
        self._thread = threading.Thread(target=self._run, daemon=True, name="tts")
        self._thread.start()

    def _run(self) -> None:
        while not self._closed:
            try:
                gen, text = self._q.get(timeout=0.1)
            except queue.Empty:
                self._busy = self._player.active()
                continue
            if gen != self._gen:
                continue
            self._busy = True
            audio = self._synth(text)
            if gen != self._gen or not len(audio):
                continue
            self._player.play(audio, self._rate)
            while self._player.active() and gen == self._gen and not self._closed:
                time.sleep(0.02)
            self._busy = not self._q.empty()

    def say(self, text: str) -> None:
        self._history.add(text)
        self._busy = True
        self._q.put((self._gen, text))

    def stop(self) -> None:
        with self._lock:
            self._gen += 1
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._player.stop()
        self._busy = False

    def speaking(self) -> bool:
        return self._busy

    def recent(self, window_s: float = 3.0) -> list[str]:
        return self._history.recent(window_s)

    def close(self) -> None:
        self.stop()
        self._closed = True
        self._thread.join(timeout=2)


def default_speaker(kind: TtsKind = "kokoro", voice: str = DEFAULT_VOICE) -> Speaker:
    """The requested voice, falling back Kokoro -> Windows -> silent with a note."""
    if kind == "kokoro":
        try:
            return KokoroSpeaker(voice)
        except Exception as e:  # not installed, no model, no audio device...
            print(f"(Kokoro voice unavailable: {type(e).__name__}: {e}; using the Windows voice)")
            kind = "windows"
    if kind == "windows" and sys.platform == "win32":
        try:
            return SapiSpeaker()
        except RuntimeError as e:
            print(f"(no spoken replies: {e})")
    return SilentSpeaker()
