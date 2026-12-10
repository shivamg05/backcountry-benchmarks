# FLUX.2 Klein 4B app

A small text-to-image app built on [mflux](https://github.com/filipstrand/mflux) (MLX, Apple Silicon) using
`black-forest-labs/FLUX.2-klein-4B`. It runs fully offline from the local Hugging Face cache.

## Run the demo

```sh
HF_HUB_OFFLINE=1 ~/free/env/bin/python flux_app.py
```

This loads the model once, then generates a 512x512 and a 1024x1024 image from the same prompt and seed.
It saves them to `outputs/` and prints the time for each:

```
Model loaded in 29.9s
512x512: 14.1s -> outputs/image_512x512.png
1024x1024: 45.5s -> outputs/image_1024x1024.png
```

Options: `--prompt "..."`, `--seed N`, `--out-dir DIR`.

## Use it from Python

```python
from flux_app import generate

img = generate("a red fox in fresh snow", size=1024, seed=7)        # square
img = generate("a lighthouse at dawn", size=(1024, 576), seed=1)    # (width, height)
img.save("fox.png")
```

`generate()` returns a `PIL.Image`. It always uses 4 denoising steps, which is what the distilled Klein model
is built for. The model is loaded on the first call and reused after that. Width and height should be
multiples of 16.

## Notes

- `HF_HUB_OFFLINE=1` is also set inside `flux_app.py`, so nothing is downloaded even if you forget it.
- The weights are loaded into memory up front, so the per-image times don't include model loading. The
  weights are evaluated one array at a time: a single `mx.eval` over the whole model caused a Metal GPU
  timeout on this machine.
- Each per-image time covers the whole call: prompt encoding, 4 denoising steps and VAE decoding.
