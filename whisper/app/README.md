# Local transcription (Whisper on MLX)

Turns audio recordings into text on this Mac's GPU with
`mlx-community/whisper-large-v3-turbo`. Nothing leaves the machine, and the
model is read from the local Hugging Face cache (it is never downloaded).

## Use it

```sh
cd ~/whisper/app
./transcribe meeting.m4a                      # transcript to stdout
./transcribe a.wav b.mp3 -f srt -o out/       # out/a.srt, out/b.srt
./transcribe call.m4a -f json                 # text, language, timed segments
./transcribe interview.wav -l en --prompt "Priya, Kubernetes"
```

- Inputs: anything FFmpeg can read (wav, aiff, mp3, m4a/aac, flac, ogg, opus, and
  the audio track of mp4/mov). No system ffmpeg is needed; PyAV bundles it.
- Formats (`-f`): `txt` (default), `json`, `srt`, `vtt`.
- Language is detected automatically; `-l en` skips detection.
- `--prompt` hints at spelling of names and jargon.
- The model loads once per run (a few seconds warm, up to ~45 s when its
  1.6 GB file isn't in the OS cache yet), then each file takes a fraction of
  its length. A file that fails is reported and the rest continue; the exit
  code is 1 if any failed.

From Python:

```python
from transcribe_app import Transcriber
engine = Transcriber()                    # load once
t = engine.transcribe("call.m4a")         # Transcript(text, language, duration, elapsed, segments)
print(t.text)
```

## Demo

```sh
cd ~/whisper/app
../env/bin/python demo/demo.py
```

The demo speaks four scripts with macOS `say` (`demo/make_samples.sh`, different
voices and formats: 3 s WAV, 15 s AIFF, 41 s and 107 s AAC .m4a), transcribes
them, and prints each transcript with its speed and its word error rate against
the script that was spoken. Delete `demo/audio/` to regenerate the recordings.

Quick checks that need no model: `../env/bin/python -m unittest discover -s tests`.

## Setup (already done on this host)

```sh
export PATH=$HOME/.local/bin:/opt/homebrew/bin:$PATH
cd ~/whisper && uv venv --python 3.12 env
cd app && uv pip install --python ../env/bin/python -r requirements.txt
uv pip install --python ../env/bin/python --no-deps mlx-whisper==0.4.3
```

See `requirements.txt` for why mlx-whisper is installed without its declared
dependencies (it would pull in torch, which transcription doesn't use).

## How it works

- `transcribe_app/audio.py` decodes any file to 16 kHz mono float32 with PyAV.
- `transcribe_app/engine.py` finds the model in the local cache, loads it once
  (fp16), and runs `mlx_whisper.transcribe` over the waveform in 30 s windows.
- `transcribe_app/formats.py` writes txt/json/srt/vtt; `__main__.py` is the CLI.

Decoding uses `condition_on_previous_text=False`. With the library default, the
107 s demo recording came back with about 30 s of invented text after its real
end, on every run. With this setting there was none, accuracy was better, and
it ran about twice as fast. Any segment that starts after the audio ends is
also dropped.

## Limits

- One file at a time, one process. Whisper takes the whole GPU, so run one
  transcription job at a time.
- No speaker labels (who said what).
- Whisper can still invent text over long silence or music. Check
  transcripts of noisy recordings.
- Set `WHISPER_MODEL` or use `--model` to choose another model that is
  already in the cache or on disk.
