"""Microphone capture: 16 kHz mono float32 frames from the default (or chosen) input device."""

from __future__ import annotations

import queue
from collections.abc import Iterator
from typing import Any

import numpy as np

from tabletop.voice.vad import FRAME, SAMPLE_RATE, Audio


class Microphone:
    def __init__(self, device: int | str | None = None) -> None:
        import sounddevice as sd

        self._q: queue.Queue[Audio] = queue.Queue()
        self._closed = False

        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            self._q.put(np.asarray(indata[:, 0], dtype=np.float32).copy())

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME,
            device=device,
            callback=callback,
        )
        self._stream.start()

    def frames(self) -> Iterator[Audio]:
        while not self._closed:
            try:
                yield self._q.get(timeout=0.2)
            except queue.Empty:
                continue

    def close(self) -> None:
        self._closed = True
        self._stream.stop()
        self._stream.close()


def list_devices() -> str:
    import sounddevice as sd

    return str(sd.query_devices())
