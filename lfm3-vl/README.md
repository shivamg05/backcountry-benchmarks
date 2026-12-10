# LFM3-VL image chat (MLX)

Multi-turn chat about images with `LiquidAI/LFM3-VL-2B-MLX-4bit`, running locally via MLX-VLM.

- `chat.py`: the app (`VisionChat` class plus an interactive CLI)
- `demo.py`: plays a scripted 9-turn, 4-image conversation and prints timings
- `images/`: sample photos (see `images/CREDITS.md`)

```bash
source ~/control/env/bin/activate      # HF_HUB_OFFLINE=1 is set by chat.py

python demo.py                         # scripted run, with per-turn + total timing
python demo.py --think                 # same, with reasoning mode

python chat.py --stats                 # interactive
you> /image images/times_square.jpg Where was this taken?
you> What do the billboards say?
you> /image images/burger.jpg Roughly how many calories is this?
you> /reset
```

Notes:
- Sampling follows the model card: temperature 0.1, top_k 50, top_p 1.0, min_p 0, repetition penalty 1.1.
  Reasoning is off by default (as in the model card); max tokens is 1024, or 8192 with `--think`.
- Images go in at the processor's native resolution, so a 1920×1284 photo is about 2.4k tokens.
- History is re-sent every turn. A `PromptCacheState` reuses the KV cache for the shared prefix, so
  text-only follow-ups start in about 0.1s. A turn that adds an image re-prefills the whole conversation
  (about 4–9s here). So does every turn in thinking mode, because earlier reasoning is dropped from history.
