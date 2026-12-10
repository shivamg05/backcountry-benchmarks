"""Decode any audio (or video) file to the 16 kHz mono float32 waveform Whisper expects.

Uses PyAV, whose wheels bundle the FFmpeg libraries, so no system ffmpeg is needed.
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np

SAMPLE_RATE = 16_000


class AudioError(Exception):
    """The file could not be read as audio."""


def load_audio(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"no such file: {path}")
    try:
        container = av.open(str(path))
    except av.FFmpegError as e:
        raise AudioError(f"not a readable audio file: {path} ({e})") from e

    chunks: list[np.ndarray] = []
    with container:
        if not container.streams.audio:
            raise AudioError(f"no audio track in {path}")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        try:
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            # Flush the resampler, or the last few milliseconds are dropped.
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
        except av.FFmpegError as e:
            raise AudioError(f"failed decoding {path} ({e})") from e

    if not chunks:
        raise AudioError(f"audio track in {path} is empty")
    return np.concatenate(chunks).astype(np.float32, copy=False)
