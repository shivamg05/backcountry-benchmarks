"""Tiny text-to-image app around FLUX.2 Klein 4B (via mflux, on Apple Silicon).

Usage:
    HF_HUB_OFFLINE=1 ~/free/env/bin/python flux_app.py
"""

import os

# The model is already in the local Hugging Face cache; never hit the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import backcountry
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from PIL import Image
from mflux.models.common.config import ModelConfig
from mflux.models.flux2.variants import Flux2Klein

STEPS = 4  # Klein 4B is step-distilled; 4 steps is the intended setting.


MODEL: Flux2Klein | None = None  # module global so backcountry can reach the model


def get_model() -> Flux2Klein:
    """Load FLUX.2 Klein 4B once and reuse it for every call."""
    global MODEL
    if MODEL is not None:
        return MODEL
    model = Flux2Klein(model_config=ModelConfig.flux2_klein_4b())
    # MLX is lazy: force the weights into memory now rather than on the first image.
    # Evaluate one array at a time; a single mx.eval over the whole tree can trip a
    # Metal GPU timeout.
    for _, param in tree_flatten(model.parameters()):
        mx.eval(param)
    MODEL = model
    return model


@backcountry.tune
def generate(prompt: str, size: int | tuple[int, int] = 1024, seed: int = 0) -> Image.Image:
    """Generate an image from a text prompt.

    size is either a single int (square) or a (width, height) tuple.
    Width and height should be multiples of 16.
    """
    width, height = (size, size) if isinstance(size, int) else size
    result = get_model().generate_image(
        seed=seed,
        prompt=prompt,
        num_inference_steps=STEPS,
        width=width,
        height=height,
    )
    return result.image


def main() -> None:
    parser = argparse.ArgumentParser(description="FLUX.2 Klein 4B demo")
    parser.add_argument(
        "--prompt",
        default="A cozy cabin in a snowy pine forest at dusk, warm light in the windows, photorealistic",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    get_model()
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s")

    for size in (512, 1024):
        t0 = time.perf_counter()
        image = generate(args.prompt, size, args.seed)
        elapsed = time.perf_counter() - t0
        path = args.out_dir / f"image_{size}x{size}.png"
        image.save(path)
        print(f"{size}x{size}: {elapsed:.1f}s -> {path}")


if __name__ == "__main__":
    main()
