"""Fast checks that need no model: audio decoding and output formats.

    ../env/bin/python -m unittest discover -s tests      (from ~/whisper/app)
"""

import math
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transcribe_app.audio import SAMPLE_RATE, AudioError, load_audio  # noqa: E402
from transcribe_app.engine import Segment, Transcript  # noqa: E402
from transcribe_app.formats import render  # noqa: E402


def write_tone(path: Path, seconds: float, rate: int, channels: int) -> None:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate))) * channels for i in range(n)
        )
        w.writeframes(frames)


class AudioTests(unittest.TestCase):
    def test_resamples_to_16k_mono_and_keeps_length(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tone.wav"
            write_tone(p, 2.5, 44_100, 2)
            a = load_audio(p)
            self.assertEqual(a.ndim, 1)
            self.assertEqual(str(a.dtype), "float32")
            self.assertAlmostEqual(len(a) / SAMPLE_RATE, 2.5, delta=0.01)  # tail not dropped
            self.assertGreater(float(abs(a).max()), 0.1)

    def test_bad_inputs_raise_audio_error(self):
        with tempfile.TemporaryDirectory() as d:
            junk = Path(d) / "junk.wav"
            junk.write_bytes(b"not audio at all")
            for p in (junk, Path(d) / "missing.wav"):
                with self.assertRaises(AudioError):
                    load_audio(p)


class FormatTests(unittest.TestCase):
    t = Transcript("x.wav", "Hello there. Bye.", "en", 4.0, 0.5,
                   [Segment(0.0, 1.5, "Hello there."), Segment(1.5, 3661.25, "Bye.")])

    def test_srt(self):
        self.assertEqual(render(self.t, "srt"),
                         "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n"
                         "2\n00:00:01,500 --> 01:01:01,250\nBye.\n")

    def test_vtt_and_txt(self):
        self.assertTrue(render(self.t, "vtt").startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\n"))
        self.assertEqual(render(self.t, "txt"), "Hello there. Bye.\n")


if __name__ == "__main__":
    unittest.main()
