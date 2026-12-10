# Backcountry Benchmarks

Apples-to-apples **Backcountry vs control** measurements for six MLX apps on Apple Silicon.

Each trial runs the same request, seed, and settings twice in fresh processes:

- **control** — `BACKCOUNTRY_OFF=1` (stock path)
- **backcountry** — optimized kernel/bundle active (verified before counting)

Arm order alternates by block. Warm-up, thermal cooldown, and activation checks are built into the harness. Measured numbers live under [`benchmark/backcountry-results/`](benchmark/backcountry-results/).

## Models

| Key | App | What we time |
|---|---|---|
| `qwen3-8b` | `qwen3-8b-12h-drafter/` | Decode / prefill tok/s (exact speculative decoding) |
| `bonsai-9b` | `bonsai-9b/` | Decode / prefill tok/s (fused 2-bit kernels) |
| `gemma-4-26b` | `gemma-4-26b/` | Decode / prefill tok/s |
| `lfm3-vl` | `lfm3-vl/` | VLM; multi-turn effective tok/s via `run_lfm3_multiturn.py` |
| `flux2-klein` | `flux2-klein/app/` | Images / min |
| `whisper` | `whisper/app/` | ×realtime on LibriSpeech-style clips |

Each app’s Backcountry optimization bundle is under that app’s `backcountry-results/` directory (not a generic `results/` folder).

## Published results

See [`benchmark/backcountry-results/summary.md`](benchmark/backcountry-results/summary.md) for headlines and per-size tables, and the `*_raw.jsonl` files for every arm/pair record.

Hardware for the shipped numbers: AWS `mac-m4.metal` / `mac-m4pro.metal` (Gemma on M4 Pro) plus a local M-series machine for Qwen.

## Layout

```
backcountry-benchmarks/
├── benchmark/                 # harness
│   ├── run_benchmark.py
│   ├── run_lfm3_multiturn.py
│   ├── prompts/
│   ├── bench/                 # config, worker, cooling, summarize
│   └── backcountry-results/   # measured JSONL + summary (this is the scoreboard)
├── qwen3-8b-12h-drafter/
├── bonsai-9b/
├── gemma-4-26b/
├── lfm3-vl/
├── flux2-klein/app/
└── whisper/app/               # includes demo/audio fixtures used by the ASR suite
```

## Run the harness

Requires Apple Silicon, a Python env with the model deps (MLX, etc.), and the Backcountry loader.

```bash
export BACKCOUNTRY_PYTHON=/path/to/venv/bin/python
export BACKCOUNTRY_LOADER_SOURCE=/path/to/backcountry_runtime   # optional

# one model
python benchmark/run_benchmark.py --models qwen3-8b --lengths 256,512

# all six (Whisper needs --whisper-app-dir)
python benchmark/run_benchmark.py --models all \
  --whisper-app-dir whisper/app

# LFM multi-turn (separate driver)
python benchmark/run_lfm3_multiturn.py
```

Useful flags: `--smoke-test`, `--resume`, `--cooldown auto`, `--block-size N`, `--results-dir PATH`.

## Method notes

- Output lengths: 256 / 512 / 1024 / 2048 tokens (FLUX: 512 & 1024 px; Whisper: 15 / 30 / 60 / 120 s).
- Default: 12 prompts per size, block size 6, 64-token warm-up.
- LLMs: zero-history sessions. LFM: multi-turn image+text conversations for effective tok/s.
- Only pairs with Backcountry verified **active** and control verified **off** count toward the summary.
- Exact-match SHA checks flag bit-identical vs divergent outputs per pair.

## License

MIT — see [LICENSE](LICENSE). Model weights are pulled from their Hugging Face repos at run time and are subject to each model’s own license.
