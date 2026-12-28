"""Energy-based voice activity detection: cut a 16 kHz mono stream into utterances.

Speech starts when frame energy stays above an adaptive noise floor for a few
frames, and ends after a pause. A short pre-roll keeps the first syllable. This
is deliberately simple and dependency-free; it works well for short spoken
commands in a quiet room (use a headset in a noisy one).
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

SAMPLE_RATE = 16_000
FRAME_MS = 30
FRAME = SAMPLE_RATE * FRAME_MS // 1000  # 480 samples

Audio = npt.NDArray[np.float32]


@dataclass(frozen=True)
class VadConfig:
    start_ratio: float = 3.0  # speech = energy this many times above the noise floor ...
    min_rms: float = 0.01  # ... and above this absolute level
    start_frames: int = 3  # consecutive loud frames to start (90 ms)
    end_silence_ms: int = 700  # pause that ends an utterance
    preroll_ms: int = 300
    # Utterances with less loud audio than this are dropped. Kept low on purpose: a quick
    # "Stop!" is only ~120 ms of loud sound (just the vowel), so a higher floor silently ate
    # it. Short clips are reported with their `voiced_ms`; the session decides what to keep.
    min_speech_ms: int = 90
    max_utterance_s: float = 12.0
    noise_adapt: float = 0.05  # how fast the noise floor follows the room


@dataclass
class Utterance:
    audio: Audio
    ended_at: float  # time.monotonic() when the pause was detected
    voiced_ms: float = 0.0  # loud audio in it (pre-roll and pauses excluded)

    @property
    def seconds(self) -> float:
        return len(self.audio) / SAMPLE_RATE


def rms(frame: Audio) -> float:
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) if len(frame) else 0.0


@dataclass
class Segmenter:
    cfg: VadConfig = field(default_factory=VadConfig)
    on_speech_start: Callable[[], None] | None = None  # e.g. stop text-to-speech (barge-in)
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self.noise = self.cfg.min_rms / self.cfg.start_ratio
        self._pre: deque[Audio] = deque(maxlen=max(1, self.cfg.preroll_ms // FRAME_MS))
        self._loud = 0
        self._speech: list[Audio] = []
        self._silent_frames = 0
        self._voiced = 0  # loud frames in the current utterance (pre-roll and pauses excluded)
        self.in_speech = False

    def _threshold(self) -> float:
        return max(self.cfg.min_rms, self.noise * self.cfg.start_ratio)

    def feed(self, frame: Audio) -> list[Utterance]:
        """Feed one frame (any length; 30 ms recommended). Returns finished utterances."""
        level = rms(frame)
        loud = level > self._threshold()
        out: list[Utterance] = []
        if not self.in_speech:
            if loud:
                self._loud += 1
                self._pre.append(frame)
                if self._loud >= self.cfg.start_frames:
                    self.in_speech = True
                    self._speech = list(self._pre)
                    self._silent_frames = 0
                    self._voiced = self._loud
                    if self.on_speech_start is not None:
                        self.on_speech_start()
            else:
                self._loud = 0
                self._pre.append(frame)
                self.noise += self.cfg.noise_adapt * (level - self.noise)
            return out

        self._speech.append(frame)
        self._silent_frames = 0 if loud else self._silent_frames + 1
        self._voiced += int(loud)
        n = sum(len(f) for f in self._speech)
        ended = self._silent_frames * FRAME_MS >= self.cfg.end_silence_ms
        if ended or n >= self.cfg.max_utterance_s * SAMPLE_RATE:
            audio = np.concatenate(self._speech).astype(np.float32)
            voiced_ms = self._voiced * FRAME_MS
            if voiced_ms >= self.cfg.min_speech_ms:
                out.append(Utterance(audio=audio, ended_at=self.clock(), voiced_ms=voiced_ms))
            self.in_speech = False
            self._speech = []
            self._loud = 0
            self._pre.clear()
        return out
