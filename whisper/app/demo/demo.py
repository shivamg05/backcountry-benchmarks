"""Transcribe the demo recordings and compare each transcript with the script it was spoken from.

    ../env/bin/python demo/demo.py        (from ~/whisper/app; makes the recordings first if needed)
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from transcribe_app import Transcriber  # noqa: E402


def words(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    return re.findall(r"[a-z0-9']+", text)


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = words(reference), words(hypothesis)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / max(len(ref), 1)


def main() -> int:
    audio_dir = HERE / "audio"
    if not audio_dir.exists() or not any(audio_dir.iterdir()):
        print("making demo recordings with `say` ...")
        subprocess.run(["sh", str(HERE / "make_samples.sh")], check=True)

    t0 = time.perf_counter()
    engine = Transcriber()
    print(f"model loaded in {time.perf_counter() - t0:.1f}s\n")

    worst = 0.0
    for path in sorted(audio_dir.iterdir()):
        script = HERE / "scripts" / f"{path.stem}.txt"
        t = engine.transcribe(path)
        print(f"=== {path.name}  ({t.duration:.1f}s of audio, transcribed in {t.elapsed:.1f}s, "
              f"{t.duration / max(t.elapsed, 1e-9):.0f}x real time, language={t.language})")
        print(t.text)
        if script.exists():
            wer = word_error_rate(script.read_text(), t.text)
            worst = max(worst, wer)
            print(f"--- word error rate vs. script: {wer:.1%}")
        print()
    print(f"worst word error rate: {worst:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
