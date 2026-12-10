#!/bin/sh
# Synthesize the demo recordings from demo/scripts/*.txt with macOS `say`.
# Different voices and file formats on purpose, so the decoder is exercised too.
set -eu
cd "$(dirname "$0")"
mkdir -p audio
say -v Samantha -f scripts/01_short.txt     -o audio/01_short.wav     --file-format=WAVE --data-format=LEI16@22050
say -v Daniel   -f scripts/02_voicemail.txt -o audio/02_voicemail.aiff
say -v Karen    -f scripts/03_standup.txt   -o audio/03_standup.m4a   --file-format=m4af --data-format=aac
say -v Moira    -f scripts/04_lecture.txt   -o audio/04_lecture.m4a   --file-format=m4af --data-format=aac
ls -l audio
