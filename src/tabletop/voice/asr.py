"""Speech-to-text. The default is a local Qwen3-ASR model (no audio leaves the machine)."""

from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol

from tabletop.core.types import Scene
from tabletop.voice.vad import SAMPLE_RATE, Audio

PROJECT_MODEL = Path(__file__).resolve().parents[3] / "assets" / "models" / "Qwen3-ASR-0.6B"


def _default_model() -> Path:
    """TABLETOP_ASR_MODEL, else the project copy (fetch_assets.py --models), else C:\\Qwen3-ASR-0.6B."""
    if os.environ.get("TABLETOP_ASR_MODEL"):
        return Path(os.environ["TABLETOP_ASR_MODEL"])
    if (PROJECT_MODEL / "config.json").is_file():
        return PROJECT_MODEL
    return Path(r"C:\Qwen3-ASR-0.6B")


DEFAULT_MODEL = _default_model()


class Transcriber(Protocol):
    def transcribe(self, audio: Audio, sample_rate: int = SAMPLE_RATE, context: str = "") -> str: ...


def scene_context(scene: Scene) -> str:
    """A hint for the speech model: the words this robot can actually hear right now.

    Biasing towards the objects on the table fixes real mishearings of the synthetic
    test voice ("white bottle" -> "white bowl", "yellow fish" -> "yellow sphere").
    """
    names = sorted({f"{o.color} {o.kind}" for o in scene.objects})
    return (
        "Commands to a robot arm on a table. "
        f"Objects: {', '.join(names)}. "
        f"Regions: {', '.join(scene.regions)}. "
        "Words: put, place, pick up, stack, move, on top of, into, bowl, cube, sphere, "
        "go home, stop, yes, no, scene, look, what do you see, quit."
    )


def echoes_hint(text: str, hint: str, min_words: int = 6, overlap: float = 0.8) -> bool:
    """True if a transcript is mostly the hint text read back (a known Qwen failure).

    On noise or a very short sound Qwen sometimes returns its `context` instead of what
    was said ("Commands to a robot arm on a table. Objects: ..."). Compared word by word,
    in order; short transcripts are never flagged, since "stop" or "yes" also appear in
    the hint.
    """
    words = re.findall(r"[\w']+", text.lower())
    if len(words) < min_words or not hint:
        return False
    hint_words = re.findall(r"[\w']+", hint.lower())
    matched = sum(b.size for b in SequenceMatcher(None, words, hint_words).get_matching_blocks())
    return matched / len(words) >= overlap


class QwenTranscriber:
    """Qwen3-ASR through the `qwen-asr` package (transformers backend).

    fp16 on CUDA (Turing GPUs have no native bfloat16), fp32 on CPU. The model is
    loaded on first use, or eagerly with `load()` so the first command is not slow.
    """

    def __init__(
        self, model_path: Path = DEFAULT_MODEL, device: str | None = None, language: str | None = "English"
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.language = language
        self._model: Any = None

    def load(self) -> QwenTranscriber:
        if self._model is not None:
            return self
        if not (self.model_path / "config.json").is_file():
            raise FileNotFoundError(f"no Qwen3-ASR model at {self.model_path} (set TABLETOP_ASR_MODEL)")
        import torch
        from qwen_asr import Qwen3ASRModel

        device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._model = Qwen3ASRModel.from_pretrained(
            str(self.model_path),
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            device_map=device,
            max_inference_batch_size=1,
            max_new_tokens=128,
        )
        self.device = device
        return self

    def transcribe(self, audio: Audio, sample_rate: int = SAMPLE_RATE, context: str = "") -> str:
        self.load()
        results = self._model.transcribe(audio=(audio, sample_rate), context=context, language=self.language)
        return str(results[0].text).strip() if results else ""


class FakeTranscriber:
    """Returns queued texts in order and records the context it was given (tests and dry runs)."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.calls = 0
        self.contexts: list[str] = []

    def transcribe(self, audio: Audio, sample_rate: int = SAMPLE_RATE, context: str = "") -> str:
        self.calls += 1
        self.contexts.append(context)
        return self.texts.pop(0) if self.texts else ""
