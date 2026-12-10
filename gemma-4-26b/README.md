# Gemma 4 local chat (MLX)

Multi-turn terminal chat with `mlx-community/gemma-4-26B-A4B-it-4bit` on Apple silicon, using MLX-LM.

```sh
source ~/control/env/bin/activate
python chat.py              # interactive (/reset, /quit)
python chat.py --think      # turn on Gemma 4 thinking mode (thoughts shown dimmed)
time python demo.py         # play a scripted 6-turn conversation and print timings
```

- The prompt is built with the model's own chat template, with `enable_thinking` passed explicitly. MLX-LM turns thinking on by default for this model, so it has to be set either way.
- Sampling defaults are Google's recommended settings: temperature 1.0, top-p 0.95, top-k 64. Replies can be up to 2048 tokens (`--max-tokens`).
- The KV cache is reused across turns. Each turn only prefills the previous reply (as the template renders it, with thinking removed) and the new user message.
- Runs offline (`HF_HUB_OFFLINE=1` is set by default). Use `--seed N` to get repeatable runs.
