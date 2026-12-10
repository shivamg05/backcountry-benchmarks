"""Command line: transcribe one or more recordings.

    ./transcribe meeting.m4a call.wav               # transcripts to stdout
    ./transcribe *.m4a -f srt -o transcripts/       # one .srt per input
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .engine import Transcriber, TranscriptionError
from .formats import FORMATS, render


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="transcribe", description="Transcribe audio files locally with Whisper (MLX).")
    p.add_argument("files", nargs="+", type=Path, help="audio or video files (wav, mp3, m4a, flac, ogg, mp4, ...)")
    p.add_argument("-f", "--format", choices=FORMATS, default="txt", help="output format (default: txt)")
    p.add_argument("-o", "--output-dir", type=Path, help="write <name>.<format> files here instead of stdout")
    p.add_argument("-l", "--language", help="spoken language code, e.g. en; default: detect")
    p.add_argument("--prompt", help="vocabulary hint: names or terms likely to appear")
    p.add_argument("--model", help="local model dir or cached repo id (default: mlx-community/whisper-large-v3-turbo)")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    try:
        engine = Transcriber(args.model)
    except TranscriptionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"model loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for path in args.files:
        try:
            t = engine.transcribe(path, language=args.language, initial_prompt=args.prompt)
        except TranscriptionError as e:
            failures += 1
            print(f"error: {path}: {e}", file=sys.stderr)
            continue
        out = render(t, args.format)
        print(f"{path}: {t.duration:.1f}s of audio in {t.elapsed:.1f}s ({t.language})", file=sys.stderr)
        if args.output_dir:
            dest = args.output_dir / f"{path.stem}.{args.format}"
            dest.write_text(out, encoding="utf-8")
            print(f"  -> {dest}", file=sys.stderr)
        else:
            if len(args.files) > 1 and args.format == "txt":
                print(f"== {path}")
            sys.stdout.write(out)
            sys.stdout.flush()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
