# Optimized `backcountry_model.py`

This folder makes the model in `model/backcountry_model.py` faster on Apple Silicon. It
comes from one backcountry job: parts of the model now run custom Metal GPU
kernels, and the job checked that the outputs still match the original. The
folder is self-contained, so you don't need the optimizer to use it.

## Result

No kernel was installed. The result is the inference loop below: 1.498x, the same outputs.

Measured on an Apple M4 against the plain model exactly as build() returns it, with both versions timed together at the end of the job. Other machines, weights and input sizes can move these numbers.

The original and the faster version were timed on this Mac's one GPU, taking turns and never at the same time: the speedup compares them side by side on this Mac, not on two machines.

## Quick start

Run these from inside this folder. You need an Apple Silicon Mac and Python 3.12.16.

```sh
pip install -r requirements.txt   # pins mlx 0.32.5
python validate.py                # patched outputs match the original on the saved inputs
python benchmark.py               # re-time original vs patched, the way the job did
```

## Use it in your code

Put this folder next to your code and import it by its folder name. If
you rename the folder, change the import to match.

Nothing to change: `ChatSession.send` in `chat.py` is marked with
`@backcountry.tune`, and its first call in your app installs these kernels
into the model it uses (from the copy of this folder in backcountry's local
store). It says so once:

```
backcountry: ChatSession.send runs with N optimized layers from <this folder>
```

`BACKCOUNTRY_OFF=1 python chat.py` runs it untouched, to compare. To patch a
model you hold elsewhere, use `apply()` on it as below.

```python
from artifact import apply
model = apply(model)   # keep the returned model
```

To build the model from the bundle's own copy of the source instead:

```python
from artifact import load
model = load().inference_model
```

**What it works with.** The kernels were made for this model's exact
operations, layer layout, shapes, dtypes and quantization. Different weight
values with the same structure (for example, a fine-tune) are fine. A
different architecture or quantization needs a new optimization run. Inputs
whose shapes the job didn't measure run the original code: correct, just not
faster. Check speed and correctness on your own weights and inputs before
relying on the result.

**Weights are not included.** `build()` loads or initializes weights exactly
as the original does: a Hub model uses your cache or downloads, a local
checkpoint must be reachable, and random initialization stays random.
`bundle.json` records the checkpoints the job saw (`weight_sources`).

## Reference

### What was replaced

Each row is a set of modules (by attribute path from the model root) and the
kernels that now run inside them. A kernel runs only on the input shapes and
dtypes the job recorded; anything else falls back to the original code.

| modules | count | kernels |
|---|---|---|
| (none) | 0 | |

### Loading options

`load()` runs the bundled `build()` and applies the patch. Calling the returned
object (`loaded(*inputs)`) reproduces the job's benchmark interface;
`loaded.inference_model` is the patched model for normal use.
`load(patched=False)` gives the untouched model. For a side-by-side comparison
with identical weights use `original = load(patched=False)` and
`patched = load(share_weights_with=original.model)`.
The job measured against the plain model, so `load()` returns the plain model; pass `compile=True` to run it under `mx.compile` instead.

### How it was checked

`validate.py` runs every saved workload through the patched and the original
model and applies the job's correctness rule. Edits that keep floating-point
evaluation unchanged must match bit for bit. Edits that change it must satisfy
`abs(patched - original) <= atol + rtol * abs(original)` with the tolerances in
`bundle.json`. Shapes, dtypes and non-floating values must match exactly, and
non-finite values must sit in the same places. The whole patched model is
compared at once, so several replacements share one allowance.
`python validate.py --sequences` also checks consecutive steps and cache state.
`validate.py` exits nonzero on a mismatch.

`benchmark.py` runs that check first, then times whole runs of 1
consecutive steps for both models, alternating their order across 4 pairs
with cooling in between. It exits nonzero unless the patched model is faster by
more than the measurement's own noise. `--steps` and `--pairs` override the
job's settings.

### Files

- `manifest.yaml`: the manifest the job ran, as written (when the job had one);
  its paths point to where the job ran.
- `model/`: the model's source, copied unchanged.
- `workloads/`: the inputs the job measured on, one file per workload:
  - `backcountry_model`: (256,)
  - `backcountry_model_2`: (32,)
  - `backcountry_model_3`: (91,)
  - `backcountry_model_4`: (724,)
  - `backcountry_model_5`: (2048,)
- `kernels/`: one `.metal` body and `.launch.json` per kernel. A staged kernel
  keeps its shader bodies in `<id>.stages/0.metal`, `1.metal`, and so on.
- `patch/wrappers.py` and `swap_table.json`: which module each kernel installs
  into and how.
- `runtime/`: the small package that loads the kernels and installs them. It
  checks MLX, Python and platform compatibility before loading.
- `load.py`, `apply.py`, `validate.py`, `benchmark.py`: the entry points above.
- `bundle.json`: entry file, baseline, versions, workloads, tolerances and patches.
- `report.json`: the job's full record: every region, attempt and measurement.
- `requirements.txt`: the pinned packages. `buffers/` is reserved and empty.

### Changing it

A kernel is `kernels/<id>.metal` (the body; MLX generates the signature from
the input and output names) plus `kernels/<id>.launch.json` (the launch
arithmetic). Edit either, then run `validate.py` and `benchmark.py` again, and
don't use a kernel that no longer matches the original's outputs.
`patch/wrappers.py` is ordinary Python. To change the model itself, edit
`model/` and run the optimizer again: the patch is tied to the exact operations
it recorded.

## Inference loop

`run.py` is a new inference loop the job found: the same outputs for the same inputs, produced differently. `model_loop.py` loads it (usage in its docstring).

- The result: 1.498x, your app with it against your app without it, each loaded as your app loads it, in fresh processes, on 12 requests neither had seen (75492.2 ms vs 48268.6 ms a request).
- Measured against the job's default loop on 24 inputs the search never saw: 1.394x (30279.4 ms vs 21629.9 ms, 12 paired blocks).
- Outputs checked against the function as written, each in a process of its own, on 24 requests the search never used (book, chat, code, math, web, own text): every output bit-identical, and the row of scores behind every token it wrote the same as the function as written's. Before it was stored it was checked again the same way on requests nothing in the search used, loaded as your app loads it.
- Models used beside it: none.
- Measured inside each function's own process, not by the job's clock (the whole call above is what decided): to the first token 3338.8 ms before, 3314.3 ms after; then 27.1 tokens/s before, 39.5 after.
