"""Load Whisper once and transcribe files with it."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import backcountry
import mlx_whisper
import numpy as np

from .audio import SAMPLE_RATE, AudioError, load_audio

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


class TranscriptionError(Exception):
    """A file could not be transcribed (unreadable audio, missing model, ...)."""


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    source: str
    text: str
    language: str
    duration: float  # seconds of audio
    elapsed: float  # seconds spent transcribing
    segments: list[Segment] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_model(model: str) -> str:
    """Return a local directory for `model` (a path or a Hugging Face repo id).

    Only the local Hugging Face cache is consulted; nothing is ever downloaded.
    """
    if Path(model).expanduser().is_dir():
        path = Path(model).expanduser()
    else:
        from huggingface_hub import snapshot_download

        try:
            path = Path(snapshot_download(model, local_files_only=True))
        except Exception as e:  # LocalEntryNotFoundError and friends
            raise TranscriptionError(
                f"model {model!r} is not in the local Hugging Face cache; "
                "this app runs offline and will not download it"
            ) from e
    for name in ("config.json", "weights.safetensors"):
        if not (path / name).is_file():
            raise TranscriptionError(f"model at {path} is incomplete: {name} missing")
    return str(path)


class Transcriber:
    """Holds one loaded Whisper model. Create once, call `transcribe` many times."""

    def __init__(self, model: str | None = None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.model_path = resolve_model(model or os.environ.get("WHISPER_MODEL", DEFAULT_MODEL))
        import mlx_whisper  # imported late: loading MLX takes a moment

        self._mlx_whisper = mlx_whisper
        self._load()

    def _load(self) -> None:
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        import numpy as np

        # mlx_whisper caches the model here; transcribe() then reuses it.
        ModelHolder.get_model(self.model_path, mx.float16)
        # One pass over a second of silence compiles the GPU kernels now, so the
        # first real file is not charged for it.
        self._mlx_whisper.transcribe(
            np.zeros(SAMPLE_RATE, np.float32), path_or_hf_repo=self.model_path, language="en", verbose=None
        )

    def transcribe(
        self,
        path: str | Path,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> Transcript:
        try:
            audio = load_audio(path)
        except AudioError as e:
            raise TranscriptionError(str(e)) from e
        transcript = self.transcribe_audio(audio, language=language, initial_prompt=initial_prompt)
        transcript.source = str(path)
        return transcript

    @backcountry.tune
    def transcribe_audio(
        self,
        audio: np.ndarray,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> Transcript:
        """Transcribe a 16 kHz mono float32 waveform (as load_audio returns)."""
        start = time.perf_counter()
        result = self._mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model_path,
            language=language,
            initial_prompt=initial_prompt,
            # Feeding each 30 s window the previous window's text made the model
            # invent ~30 s of repeated or foreign-language text after the end of
            # a 107 s recording, on every run. Without it: no invented tail, a
            # lower error rate, and about twice as fast.
            condition_on_previous_text=False,
            verbose=None,
        )
        elapsed = time.perf_counter() - start

        duration = len(audio) / SAMPLE_RATE
        # A segment that starts after the audio ends cannot be real speech.
        kept = [s for s in result["segments"] if s["start"] < duration]
        segments = [Segment(round(s["start"], 2), round(s["end"], 2), s["text"].strip()) for s in kept]
        return Transcript(
            source="",
            # Whisper's segment texts carry their own leading spaces (none for CJK).
            text="".join(s["text"] for s in kept).strip(),
            language=result.get("language") or (language or ""),
            duration=round(duration, 2),
            elapsed=round(elapsed, 2),
            segments=segments,
        )
