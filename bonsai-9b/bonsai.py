"""Load prism-ml/Ternary-Bonsai-2-9B-mlx-2bit into mlx-lm.

`mlx_lm.load()` rejects this pack. Its weights are 2-bit affine codes stored in a
randomized-Hadamard basis, so every packed projection has to rotate its input
activations before the quantized matmul, and the embedding has to un-rotate its
output. Everything else is stock Qwen3.5, so we build mlx-lm's own `qwen3_5`
TextModel, swap the packed layers in, and drop the vision tower. The `Packed`
layer below mirrors `runtime/runtime.py` shipped inside the pack.

The result is a normal mlx-lm model: `stream_generate`, prompt caches and the
samplers all work on it unchanged.
"""

import json
import math
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
from mlx_lm.tokenizer_utils import TokenizerWrapper, load as load_tokenizer

REPO = "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit"
GROUP_SIZE, BITS = 128, 2


def _hadamard(x, signs, block, inverse=False):
    shape, dtype = x.shape, x.dtype
    x = x.astype(mx.float32)
    if not inverse:
        x = x * signs
    x = mx.hadamard_transform(x.reshape(-1, block), scale=1 / math.sqrt(block))
    x = x.reshape(shape)
    if inverse:
        x = x * signs
    return x.astype(dtype)


class Packed(nn.Module):
    """2-bit linear/embedding layer whose weights live in a rotated basis."""

    def __init__(self, weight, scales, biases, block, signs, embedding):
        super().__init__()
        self.weight, self.scales, self.biases = weight, scales, biases
        self.signs = signs
        self.block, self.embedding = block, embedding

    def __call__(self, x):
        if self.embedding:
            idx = x.reshape(-1)
            out = mx.dequantize(
                self.weight[idx], self.scales[idx], self.biases[idx],
                group_size=GROUP_SIZE, bits=BITS,
            ).reshape(*x.shape, -1).astype(mx.float16)
            return _hadamard(out, self.signs, self.block, inverse=True) if self.block else out

        dtype = x.dtype
        if self.block:
            x = _hadamard(x, self.signs, self.block)
        y = mx.quantized_matmul(
            x, self.weight, self.scales, self.biases,
            transpose=True, group_size=GROUP_SIZE, bits=BITS,
        )
        return y.astype(dtype)


def model_path(repo=REPO) -> Path:
    """Local snapshot of the pack (already downloaded; respects HF_HUB_OFFLINE)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo,
        allow_patterns=["*.json", "*.jinja", "model.safetensors"],
        local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
    ))


def load(repo=REPO) -> tuple[TextModel, TokenizerWrapper]:
    path = model_path(repo)
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "prism_hadamard_qwen35":
        raise ValueError(f"{path} is not a Prism Hadamard Qwen3.5 pack")

    model = TextModel(TextModelArgs.from_dict(config["text_config"]))

    prefix = "language_model."
    weights = {
        k[len(prefix):]: v
        for k, v in mx.load(str(path / "model.safetensors")).items()
        if k.startswith(prefix)  # skip the vision tower; this is a text chat app
    }

    for record in config["modules"]:
        name = record["path"]
        *parents, leaf = name.split(".")
        parent = model
        for p in parents:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        setattr(parent, leaf, Packed(
            weights[f"{name}.weight"], weights[f"{name}.scales"], weights[f"{name}.biases"],
            record["block"], weights.get(f"{name}.signs"), record["embedding"],
        ))

    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())

    # The tokenizer is stock Qwen3.5; transformers just doesn't know our model_type.
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    # generation_config.json lists both <|im_end|> and <|endoftext|>; stop on either.
    gen = json.loads((path / "generation_config.json").read_text())
    eos = gen.get("eos_token_id")
    tokenizer = load_tokenizer(path, eos_token_ids=eos if isinstance(eos, list) else [eos])
    return model, tokenizer
