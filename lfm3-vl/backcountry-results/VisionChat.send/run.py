# target: /Users/ec2-user/free5/lfm3vl/chat.py:VisionChat.send
# written as: f730af28edb65bfd
"""VisionChat.send with an exact prefix-reusing prefill for image turns.

What the function as written does on a turn that adds an image: mlx-vlm's stream_generate finds that
the new prompt's suffix is not text-only, so it throws the previous turn's KV cache away and prefills
the WHOLE conversation again from position 0, in chunks of 2048 tokens (generate_step), running the
vision tower over every image of the conversation. Then it decodes token by token.

This version gives bit-identical outputs and leaves a bit-identical state, but does far less work on
the prefill. The idea, and why it is exact:

* Every operation of the language model is row-independent (a token's row of the result depends only
  on that token's own inputs and the keys/values it attends to), EXCEPT that the Metal kernel MLX picks
  for a matmul or an attention depends on the batch shape. We measured (exhaustively, M = 1..2048, for
  every weight shape of this model) that a quantized matmul over M rows gives bit-identical rows to the
  M = 2048 (full prefill chunk) call when M is at least 1025 (smaller M switches to split-k kernels
  that round differently), and that scaled_dot_product_attention is row-invariant whenever the query
  length is >= 9 (<= 8 uses the vector kernel). Conv1d, RMSNorm, rope and elementwise ops are
  row-invariant. setup() re-checks these facts on this machine with the model's own weights and turns
  the fast path off if any of them fails.
* So the rows the previous turn computed inside full 2048-row prefill chunks (or inside a last chunk of
  at least 1025 rows) are exactly the rows the original computes again now: the same tokens, the same
  image features (images are encoded one by one, and the projector is row-invariant), the same chunk
  layout (chunks always start at multiples of 2048 from position 0). Those are the rows of the
  full-attention layers' KV cache we take over from the previous turn's cache (which the app keeps in
  self.cache_state for exactly this purpose).
* What cannot be taken over is the per-layer state at the reuse point: the short-conv layers' last 6
  inputs and the sliding-window layers' last 255 keys/values. They are recomputed from a window of
  rows before the reuse point P (6 rows per conv layer, 255 per sliding layer, accumulated top-down),
  together with all new rows, layer by layer. Every matmul of rows that the original computes inside
  a full chunk is run in batches of at least the row count above which that weight shape gives the
  M = 2048 rows (zero padding rows fill a short batch; their results are dropped), and every matmul of
  rows in the original's last, partial chunk is run with exactly that chunk's row count when that is
  below the threshold, so the same arithmetic runs on the same rows. Each layer computes only the rows
  something reads (see _plan: the caches, and the inputs of the layers above). When nothing can be
  reused (P = 0) the same loop computes every row from position 0. Sliding-window attention is run per
  original chunk, on a key buffer that starts at the same position as the original's (the chunk start
  minus 255) and with the same boolean window mask; keys older than the window are masked, so they
  contribute exact zeros whatever their value.
* The previous turn's sliding-window layers' rotating buffers still hold, when its reply was short, the
  keys/values its prefill computed for the last rows before the reuse point (see _cached_rows); those
  rows are canonical too, so their keys/values are taken over instead of recomputed (fewer window rows).
* Image preparation and the vision tower handle a picture that appears several times in the
  conversation once per call (same file -> same pixels -> same patches -> same features).
* The cache objects are then filled through their own update_and_fetch with the original's chunk
  sizes (the full-attention KVCache buffers directly in the layout those updates produce), so their
  buffers (sizes, layout, zero padding, offsets) are byte-identical; the last prompt token runs
  exactly as mlx-vlm runs it.
* The decode loop feeds several tokens per model pass (exact speculative decoding, see the section
  "Exact speculative decoding" below): drafted tokens are taken from the conversation itself, every
  row of a pass computes bit-for-bit what the original's single-token pass computes, every sampled
  token goes through the original's processors and sampler with the original's random key sequence,
  and only drafts equal to the original's samples are kept. Yielded items, caches and random state
  are those of the original's loop.

Anything unusual (no image, thinking mode, other settings, a text-only suffix the original itself
reuses, a last chunk of fewer than 9 rows, setup checks that fail) falls back to the function as
written.
"""
import copy as _copy

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL.Image import Image as _PILImage

from mlx_vlm import apc as _apc
from mlx_vlm.generate import ar as _ar
from mlx_vlm.generate import dispatch as _dispatch
from mlx_vlm.generate.common import (
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_REPETITION_CONTEXT_SIZE,
    GenerationResult,
    generation_stream,
    resolve_sampling_defaults,
    wired_limit,
)
from mlx_vlm._generation_stream import on_generation_stream
from mlx_vlm.models import cache as _cache
from mlx_vlm.models.lfm3 import language as _l3
from mlx_vlm import sample_utils as _su
from mlx_vlm.sample_utils import clamp_temperature, make_logits_processors, make_sampler
from mlx_vlm.tokenizer_utils import make_streaming_detokenizer
from mlx_vlm.utils import process_image as _process_image

_STEP = DEFAULT_PREFILL_STEP_SIZE  # 2048: generate_step's prefill chunk
# Quantized matmul (4-bit, group 32) over M rows gives bit-identical rows to the M=2048 call exactly when
# M >= this threshold (below it MLX switches to split-k kernels that round differently). Measured
# exhaustively for M = 1..2048 per weight shape (out, in) of this model, with several random weights and
# inputs: every M below the threshold differed, every M from it to 2048 matched. setup() re-checks them.
_MIN_ROWS = {(16, 2048): 1025, (512, 2048): 513, (2048, 2048): 129, (2048, 7680): 129,
             (6144, 2048): 33, (7680, 2048): 33}
_FULL_OK = max(_MIN_ROWS.values())   # a chunk of at least this many rows gives M=2048 rows in every matmul


def _min_rows(module):
    """The fewest rows a batch of this layer may have and still give the M=2048 rows (2048 itself for
    a shape not in the table: then the batch is exactly a full chunk)."""
    w = module.weight
    if getattr(module, "bits", None) != 4 or getattr(module, "group_size", None) != 32 or w.ndim != 2:
        return _STEP
    return _MIN_ROWS.get((w.shape[0], w.shape[1] * 32 // 4), _STEP)
_SETTINGS = dict(temperature=0.1, top_p=1.0, top_k=50, min_p=0.0, repetition_penalty=1.1)


# --------------------------------------------------------------------------------------------
# setup: check the row-invariance facts on this machine, with the model's own weights
# --------------------------------------------------------------------------------------------
def _probe_ok(model):
    """True if the kernel facts the fast path relies on hold here (else it is never used)."""
    try:
        lm = model.language_model.model
        key = iter(mx.random.split(mx.random.key(1234), 64))   # local keys: the global random state is untouched
        ok = True
        mods = []
        for layer in lm.layers:
            if layer.is_attention_layer:
                a = layer.self_attn
                mods += [a.q_proj, a.k_proj, a.gate_proj, a.o_proj]
            else:
                mods += [layer.conv.in_proj, layer.conv.out_proj]
            mods += [layer.feed_forward.w1, layer.feed_forward.w2]
            if len(mods) > 12:
                break
        for mod in mods:
            k = mod.weight.shape[1] * 32 // mod.bits if hasattr(mod, "bits") else mod.weight.shape[1]
            x = mx.random.normal((1, _STEP, k), key=next(key)).astype(mx.bfloat16)
            full = mod(x)
            t = _min_rows(mod)
            for m in sorted({t, t + 1, 1500, _STEP - 1}):
                if m <= _STEP:
                    ok = ok and mx.array_equal(mod(x[:, _STEP - m:]), full[:, _STEP - m:]).item()
            # zero padding rows do not change the real rows
            xp = mx.concatenate([mx.zeros((1, 100, k), x.dtype), x[:, 100:]], axis=1)
            ok = ok and mx.array_equal(mod(xp)[:, 100:], full[:, 100:]).item()
        # attention: query-length invariance (>= 9 rows) and windowed masks with a shifted key range
        q = mx.random.normal((1, 16, 600, 128), key=next(key)).astype(mx.bfloat16)
        kv = mx.random.normal((1, 4, 600, 128), key=next(key)).astype(mx.bfloat16)
        ref = mx.fast.scaled_dot_product_attention(q[:, :, 300:], kv, kv, scale=0.088, mask="causal")
        sub = mx.fast.scaled_dot_product_attention(q[:, :, 400:500], kv[:, :, :500], kv[:, :, :500],
                                                   scale=0.088, mask="causal")
        ok = ok and mx.array_equal(sub, ref[:, :, 100:200]).item()
        mask = _window_mask(300, 300, 45, 600 - 45)
        ref = mx.fast.scaled_dot_product_attention(q[:, :, 300:], kv[:, :, 45:], kv[:, :, 45:], scale=0.088,
                                                   mask=mask)
        kz = mx.where((mx.arange(500 - 45) >= 400 - 255 - 45)[None, None, :, None], kv[:, :, 45:500], 0)
        sub = mx.fast.scaled_dot_product_attention(q[:, :, 400:500], kz, kz, scale=0.088,
                                                   mask=mask[100:200, :500 - 45])
        ok = ok and mx.array_equal(sub, ref[:, :, 100:200]).item()
        # ... and with the leading keys cut by a multiple of _SBK (the fully masked blocks), as _sliding does
        for r0, r1 in ((400, 500), (300, 309), (431, 600)):
            p0 = 45 + max(0, r0 - 255 - 45) // _SBK * _SBK
            sub = mx.fast.scaled_dot_product_attention(q[:, :, r0:r1], kv[:, :, p0:r1], kv[:, :, p0:r1],
                                                       scale=0.088, mask=_window_mask(r1 - r0, r0, p0, r1 - p0))
            ok = ok and mx.array_equal(sub, ref[:, :, r0 - 300:r1 - 300]).item()
        return bool(ok)
    except Exception:
        return False


def _window_mask(n_rows, first_row, buf_start, n_keys, window=256):
    """Rows of create_causal_mask(N, offset, window) for positions first_row..first_row+n_rows-1,
    over a key buffer that starts at position buf_start and holds n_keys keys (the same booleans the
    original's mask has for those rows and columns)."""
    linds = mx.arange(first_row - buf_start, first_row - buf_start + n_rows)[:, None]
    rinds = mx.arange(n_keys)[None]
    return (linds >= rinds) & (linds < rinds + window)


def setup(model, helpers=None):
    model = getattr(model, "parts", [model])[0]
    fast = _probe_ok(model)
    if fast:
        _warmup(model)
    global _TOPK_OK
    spec = fast and _spec_probe(model)
    _TOPK_OK = bool(spec) and _topk_probe()
    return {"fast": fast, "spec": spec}


def _warmup(model):
    """Speed only: run the prefill path once on made-up token ids with fresh caches of its own (no
    state of the app is touched, nothing is kept), so that MLX builds the Metal kernels this path uses
    before the first call instead of during it."""
    try:
        lm = model.language_model
        ids = mx.random.randint(100, 30000, (1, 2900), key=mx.random.key(99))
        prev = None
        for L, p in ((900, 0), (2400, 0), (2900, 2048)):
            cache = _cache.make_prompt_cache(lm, max_kv_size=None)
            _reuse_prefill(model, ids[:, :L], None, {}, cache, prev, p)
            mx.eval([c.state for c in cache])
            prev = cache
        del prev, cache
    except Exception:
        pass
    try:
        # the vision tower and projector on a made-up 512x512 image (the app's image size: a 32 x 32
        # patch grid); its first call otherwise spends ~0.4 s building kernels inside the first turn
        vt = model.vision_tower
        cfg = vt.config
        side = 512 // cfg.patch_size
        dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size ** 2
        pv = mx.zeros((side * side, dim), mx.float32)
        grid = mx.array([[1, side, side]])
        mx.eval(model.multi_modal_projector(vt(pv, grid)))
        # ... then a whole made-up image turn on fresh caches: image-token prefill (features scattered
        # into the embeddings), the original's first decode step (inputs_embeds), the logits processors
        # and the original sampler (its mx.compile'd top-k traces on first use). The global random key
        # is put back afterwards (seed(s) sets the key to [s >> 32, s & 0xffffffff]).
        key0 = np.array(mx.random.state[0]).astype(np.uint64)
        lm = model.language_model
        n_img = side * side // model.config.downsample_factor ** 2
        txt = mx.random.randint(100, 30000, (1, 600), key=mx.random.key(98))
        ids = mx.concatenate([txt[:, :300], mx.full((1, n_img), model.config.image_token_id, txt.dtype),
                              txt[:, 300:]], axis=1)
        cache = _cache.make_prompt_cache(lm, max_kv_size=None)
        last = _reuse_prefill(model, ids, pv, {"image_grid_thw": grid}, cache, None, 0)
        logits = lm(ids[:, -1:], inputs_embeds=last, cache=cache, logits_to_keep=1).logits[:, -1, :]
        D = DEFAULT_REPETITION_CONTEXT_SIZE
        for proc in make_logits_processors(None, 1.1, D, None, D, None, D):
            logits = proc(ids.flatten(), logits)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(make_sampler(temp=0.1, top_p=1.0, min_p=0.0, top_k=50)(lp))
        mx.random.seed(int(key0[0]) << 32 | int(key0[1]))
        del cache
    except Exception:
        pass
    mx.clear_cache()


# --------------------------------------------------------------------------------------------
# the function
# --------------------------------------------------------------------------------------------
def send(self, text, image=None, helpers=None):
    """Add a user turn and stream the reply. Yields text chunks.

    After the generator is exhausted, ``self.last_stats`` holds timings.
    """
    if image is not None:
        image = str(Path(image).expanduser())
        if not Path(image).is_file():
            raise FileNotFoundError(image)
        self.images.append(image)
        content = [{"type": "image"}, {"type": "text", "text": text}]
    else:
        content = text
    self.messages.append({"role": "user", "content": content})

    prompt = apply_chat_template(
        self.processor,
        self.model.config,
        self.messages,
        num_images=len(self.images),
        enable_thinking=self.enable_thinking,
    )

    stats = TurnStats()
    reply = ""
    start = time.perf_counter()
    fast = bool((helpers or {}).get("fast")) and image is not None and not self.enable_thinking \
        and GENERATION_SETTINGS == _SETTINGS and getattr(self.model.config, "model_type", None) == "lfm3_vl"
    try:
        spec = fast and bool(helpers.get("spec")) and isinstance(self.max_tokens, int)
        stream = (_stream_generate(self, prompt, spec) if fast else stream_generate(
            self.model,
            self.processor,
            prompt,
            image=self.images or None,
            max_tokens=self.max_tokens,
            prompt_cache_state=self.cache_state,
            enable_thinking=self.enable_thinking,
            **GENERATION_SETTINGS,
        ))
        for chunk in stream:
            if chunk.text:
                if not reply:
                    stats.time_to_first_token = time.perf_counter() - start
                reply += chunk.text
                yield chunk.text
            stats.prompt_tokens = chunk.prompt_tokens
            stats.cached_tokens = chunk.cached_tokens
            stats.generation_tokens = chunk.generation_tokens
            stats.prompt_tps = chunk.prompt_tps
            stats.generation_tps = chunk.generation_tps
            stats.peak_memory_gb = chunk.peak_memory
            stats.finish_reason = chunk.finish_reason or stats.finish_reason
    except BaseException:
        # Keep history consistent if generation fails or is interrupted.
        self.messages.pop()
        if image is not None:
            self.images.pop()
        raise

    stats.total_time = time.perf_counter() - start
    self.last_stats = stats
    # With thinking on, the reply is "<reasoning></think><answer>"; the chat
    # template drops the reasoning from earlier turns by itself.
    self.messages.append({"role": "assistant", "content": reply.strip()})


# --------------------------------------------------------------------------------------------
# stream_generate, as mlx-vlm runs it for this call (image turn, no thinking budget, no APC,
# no vision cache), with the prefill replaced
# --------------------------------------------------------------------------------------------
@on_generation_stream
def _stream_generate(self, prompt, spec=False):
    model, processor = self.model, self.processor
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    kwargs = dict(max_tokens=self.max_tokens, **GENERATION_SETTINGS)
    proc_once, images_once = _once_images(processor, self.images, kwargs)
    input_ids, pixel_values, mask, _ = _dispatch._prepare_generation_inputs(
        model, proc_once, prompt, images_once, None, None, kwargs)
    full_ids = input_ids.flatten().tolist()
    cs = self.cache_state
    media = _apc.multimodal_token_ids_from_config(model.config)
    original = lambda: stream_generate(model, processor, prompt, image=self.images or None,
                                       max_tokens=self.max_tokens, prompt_cache_state=cs,
                                       enable_thinking=self.enable_thinking, **GENERATION_SETTINGS)
    if (pixel_values is None or _dispatch.is_diffusion_model(model, kwargs)
            or callable(getattr(model, "resolve_generation_inputs", None))):
        yield from original()
        return
    # the original reuses its cache only for a text-only suffix; an image turn never has one, but if
    # this one did, the function as written runs
    if cs.cache is not None:
        prefix_len = cs.find_prefix_length(full_ids, video_timing=_apc.video_timing_key(kwargs))
        if (0 < prefix_len < input_ids.shape[1]
                and _dispatch._prefix_cache_trim_amount(cs.cache, prefix_len) is not None
                and _apc.prefix_leaves_text_only_suffix(full_ids, prefix_len, media)):
            yield from original()
            return

    reuse = _reuse_point(self, full_ids)
    cached = _cached_rows(self, reuse) if reuse else None
    tokenizer.thinking_budget_criteria = None
    prompt_cache = _cache.make_prompt_cache(model.language_model, max_kv_size=None)
    total_prompt_tokens = input_ids.size

    with wired_limit(model, [generation_stream]):
        detokenizer = make_streaming_detokenizer(processor)
        gen = _generate_step(input_ids, model, pixel_values, mask, prompt_cache, kwargs,
                             cs.cache if reuse else None, reuse, spec=spec,
                             is_stop=tokenizer.stopping_criteria, cached=cached)
        tic = time.perf_counter()
        generated_tokens = []
        finish_reason = None
        for n, (token, logprobs) in enumerate(gen):
            if n == 0:
                prompt_time = time.perf_counter() - tic
                prompt_tps = total_prompt_tokens / prompt_time
                tic = time.perf_counter()
            generated_tokens.append(token)
            if tokenizer.stopping_criteria(token):
                finish_reason = "stop"
                break
            detokenizer.add_token(token, skip_special_token_ids=[])
            yield GenerationResult(
                text=detokenizer.last_segment, token=token, logprobs=logprobs,
                prompt_tokens=total_prompt_tokens, generation_tokens=n + 1,
                total_tokens=total_prompt_tokens + n + 1, prompt_tps=prompt_tps,
                generation_tps=(n + 1) / (time.perf_counter() - tic),
                peak_memory=mx.get_peak_memory() / 1e9, cached_tokens=0)
        else:
            finish_reason = "length"

        if not generated_tokens:
            prompt_time = time.perf_counter() - tic
            prompt_tps = total_prompt_tokens / prompt_time if prompt_time > 0 else 0.0
            yield GenerationResult(
                text="", token=None, logprobs=None, prompt_tokens=total_prompt_tokens,
                generation_tokens=0, total_tokens=total_prompt_tokens, prompt_tps=prompt_tps,
                generation_tps=0.0, peak_memory=mx.get_peak_memory() / 1e9, cached_tokens=0,
                finish_reason="length", token_ids=[])
            return

        detokenizer.finalize()
        yield GenerationResult(
            text=detokenizer.last_segment, token=token, logprobs=logprobs,
            prompt_tokens=total_prompt_tokens, generation_tokens=n + 1,
            total_tokens=total_prompt_tokens + n + 1, prompt_tps=prompt_tps,
            generation_tps=(n + 1) / (time.perf_counter() - tic),
            peak_memory=mx.get_peak_memory() / 1e9, cached_tokens=0, finish_reason=finish_reason,
            token_ids=[int(t.item()) if hasattr(t, "item") else int(t) for t in generated_tokens])

        all_ids = full_ids + [t.item() if hasattr(t, "item") else t for t in generated_tokens]
        cs.update(all_ids, prompt_cache, video_timing=_apc.video_timing_key(kwargs))
        mx.clear_cache()


class _OnceImageProcessor:
    """The processor's image processor, run once per distinct image of a call.

    It maps a list of images to {"pixel_values": concatenation of each image's patches, in order,
    "image_grid_thw": one row per image}, each image processed on its own (_process_one per image,
    then np.concatenate). An image object listed several times therefore gets the same patches every
    time: it is processed once and its patches are repeated in the same concatenation. Anything else
    it is asked goes to the real image processor (which is never modified)."""

    def __init__(self, ip):
        self._ip = ip

    def __getattr__(self, name):
        return getattr(self._ip, name)

    def __call__(self, images=None, **kwargs):
        if not isinstance(images, list) or not images or not all(isinstance(i, _PILImage) for i in images):
            return self._ip(images=images, **kwargs)
        uniq, idx = [], []
        for im in images:
            j = next((j for j, u in enumerate(uniq) if u is im), None)
            if j is None:
                j = len(uniq)
                uniq.append(im)
            idx.append(j)
        if len(uniq) == len(images):
            return self._ip(images=images, **kwargs)
        outs = [self._ip(images=[u], **kwargs) for u in uniq]
        if any(set(o) != {"pixel_values", "image_grid_thw"} for o in outs):
            return self._ip(images=images, **kwargs)
        return {"pixel_values": np.concatenate([outs[j]["pixel_values"] for j in idx], axis=0),
                "image_grid_thw": np.concatenate([outs[j]["image_grid_thw"] for j in idx], axis=0)}


def _once_images(processor, paths, kwargs):
    """(processor, images) to hand to _prepare_generation_inputs: each distinct path loaded once with
    mlx-vlm's own process_image (what prepare_inputs runs on every path: open, EXIF transpose, RGB),
    the same image object listed wherever its path is (prepare_inputs' process_image hands an RGB
    image back unchanged), and a shallow copy of the processor whose image processor runs each
    distinct image once. Same pixels, same patches, same tokens as the original's preparation."""
    ip = getattr(processor, "image_processor", None)
    if (ip is None or not paths or kwargs.get("resize_shape") is not None
            or not all(isinstance(p, str) for p in paths) or len(set(paths)) == len(paths)):
        return processor, paths
    loaded = {}
    images = []
    for p in paths:
        if p not in loaded:
            loaded[p] = _process_image(p, None, ip)
        images.append(loaded[p])
    proc = _copy.copy(processor)
    proc.image_processor = _OnceImageProcessor(ip)
    return proc, images


# --------------------------------------------------------------------------------------------
# generate_step, as mlx-vlm runs it for these settings, with the prefill replaced
# --------------------------------------------------------------------------------------------
@on_generation_stream
def _generate_step(input_ids, model, pixel_values, mask, prompt_cache, kwargs, previous, reuse, spec=False,
                   is_stop=None, cached=None):
    max_tokens = kwargs.pop("max_tokens")
    temperature, top_p, top_k = resolve_sampling_defaults(
        getattr(model, "config", None), temperature=kwargs.pop("temperature"),
        top_p=kwargs.pop("top_p"), top_k=kwargs.pop("top_k"))
    min_p = kwargs.pop("min_p")
    repetition_penalty = kwargs.pop("repetition_penalty")
    temperature = clamp_temperature(temperature)
    make = _ar._generate_module_override("make_sampler", make_sampler)
    sampler = make(temp=temperature, top_p=top_p, min_p=min_p, top_k=top_k, top_n_sigma=0.0, p_less=False,
                   typical_p=1.0)
    fast_sampler = _fast_sampler(make, temperature, top_p, min_p, top_k)
    processors = _ar._generate_module_override("make_logits_processors", make_logits_processors)(
        None, repetition_penalty, DEFAULT_REPETITION_CONTEXT_SIZE, None,
        DEFAULT_REPETITION_CONTEXT_SIZE, None, DEFAULT_REPETITION_CONTEXT_SIZE)
    tokens = input_ids.flatten()
    step_kwargs = dict(kwargs)

    def _step(y, inputs_embeds=None):
        nonlocal step_kwargs
        with mx.stream(generation_stream):
            outputs = model.language_model(y, inputs_embeds=inputs_embeds, cache=prompt_cache,
                                           **step_kwargs, logits_to_keep=1)
            logits = outputs.logits[:, -1, :]
            for processor in processors:
                logits = processor(tokens, logits)
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            y = sampler(logprobs)
            step_kwargs = {}
            return y, logprobs.squeeze(0) if logprobs.shape[0] == 1 else logprobs

    with mx.stream(generation_stream):
        lend = input_ids.shape[1] - 1
        if reuse or (lend >= 64 and not 0 < lend % _STEP < 9):
            # (reuse == 0: nothing is taken over; the same row-exact layer loop computes every row, and
            # skips only what nothing reads. A last chunk of < 9 rows runs the vector attention kernel
            # in the original: then the original's own prefill runs.)
            last_embeds = _reuse_prefill(model, input_ids, pixel_values, kwargs, prompt_cache,
                                         previous, reuse, cached)
        else:
            last_embeds = _full_prefill(model, input_ids, pixel_values, mask, kwargs, prompt_cache)
        y, logprobs = _step(input_ids[:, -1:], inputs_embeds=last_embeds)

    mx.async_eval(y, logprobs)
    if spec:
        # the decode loop below, run several tokens per model pass (exactly: see _spec_decode)
        yield from _spec_decode(model.language_model, prompt_cache, input_ids.flatten().tolist(), y, logprobs,
                                tokens, processors, sampler, max_tokens, is_stop, fast_sampler)
        return
    n = 0
    while True:
        if n != max_tokens:
            if processors:
                with mx.stream(generation_stream):
                    tokens = mx.concat([tokens, y.flatten()])
            next_y, next_logprobs = _step(y[None])
            mx.async_eval(next_y, next_logprobs)
        if n == 0:
            mx.eval(y)
        if n == max_tokens:
            break
        if (n + 1) % _ar.DEFAULT_CACHE_EVAL_INTERVAL == 0:
            mx.eval([c.state for c in prompt_cache])
        yield y.item(), logprobs
        if n % 256 == 0:
            mx.clear_cache()
        y, logprobs = next_y, next_logprobs
        n += 1


def _full_prefill(model, input_ids, pixel_values, mask, kwargs, prompt_cache):
    """generate_step's own chunked prefill (the function as written): returns the last row's embedding."""
    embedding_output = model.get_input_embeddings(input_ids, pixel_values, mask=mask, **kwargs)
    inputs_embeds = embedding_output.inputs_embeds
    kwargs.update({k: v for k, v in embedding_output.to_dict().items()
                   if k != "inputs_embeds" and v is not None})
    while inputs_embeds.shape[1] > 1:
        n_to_process = min(_STEP, inputs_embeds.shape[1] - 1)
        model.language_model(inputs=input_ids[:, :n_to_process], inputs_embeds=inputs_embeds[:, :n_to_process],
                             cache=prompt_cache, n_to_process=n_to_process, **kwargs, logits_to_keep=1)
        mx.eval([c.state for c in prompt_cache])
        inputs_embeds = inputs_embeds[:, n_to_process:]
        input_ids = input_ids[:, n_to_process:]
        mx.clear_cache()
    return inputs_embeds


# --------------------------------------------------------------------------------------------
# the exact reuse
# --------------------------------------------------------------------------------------------
def _canonical(m):
    """Rows computed in a chunk of m rows are the M=2048 rows (see the module doc)."""
    return m >= _FULL_OK


def _reuse_point(self, full_ids):
    """P: how many leading rows of the previous turn's full-attention KV cache are exactly the rows
    the original computes now, or 0 when nothing can be reused."""
    cs = self.cache_state
    stats = getattr(self, "last_stats", None)
    prev = cs.cache
    if prev is None or cs.token_ids is None or stats is None:
        return 0
    # the previous turn must have prefilled from position 0 (no prefix reused): then its chunks
    # started at 0, 2048, 4096, ... exactly as this turn's do. Its prompt was prompt_tokens long.
    if stats.cached_tokens != 0 or not stats.prompt_tokens:
        return 0
    lp = int(stats.prompt_tokens)
    lm = self.model.language_model
    layers = lm.model.layers
    if len(prev) != len(layers):
        return 0
    for layer, c in zip(layers, prev):
        want = (_cache.ArraysCache if layer.layer_type == "conv" else
                _cache.RotatingKVCache if layer.layer_type == "sliding_attention" else _cache.KVCache)
        if type(c) is not want:
            return 0
        if want is _cache.KVCache and (c.keys is None or c.offset != len(cs.token_ids)):
            return 0
    if len(cs.token_ids) < lp:
        return 0
    # rows of the previous prompt computed in canonical chunks
    q_prev, r_prev = divmod(lp - 1, _STEP)
    p = _STEP * q_prev + (r_prev if _canonical(r_prev) else 0)
    # ... that hold the same tokens now
    common = 0
    old = cs.token_ids
    limit = min(p, len(full_ids))
    while common < limit and old[common] == full_ids[common]:
        common += 1
    p = min(p, common)
    lend = len(full_ids) - 1
    q, r = divmod(lend, _STEP)
    if 0 < r < 9:
        return 0                # a last chunk of < 9 rows runs the vector attention kernel: not reproduced here
    if r and not _canonical(r):
        p = min(p, _STEP * q)   # rows in a short last chunk are computed with that chunk's own M
    # worth it, and every attention call keeps >= 9 query rows (new rows are many)
    if p < _FULL_OK or lend - p < 16:
        return 0
    return p


def _cached_rows(self, p):
    """(c0, p, slot) when the previous turn's sliding-window layers' rotating buffers still hold the
    keys/values of rows c0..p-1 as its prefill computed them (rows < p are the rows the original computes
    again now, see _reuse_point), at buffer slots slot..slot+p-c0-1; else None.

    Where they are: the previous prefill left each buffer holding at least its last 256 rows in temporal
    order (a chunk is appended to the last 255 rows; a first chunk is kept whole, and p >= 1025 means it
    had over 256 rows). Its first decode step (one row, _update_in_place) trims the buffer to the last 256
    rows -- rows lend_prev-256..lend_prev-1 in slots 0..255 -- and writes row lend_prev to slot 0; every
    further step writes the next slot. After n rows fed by the decode (offset = lend_prev + n, _idx = n,
    n < 256), slots n..255 still hold rows lend_prev-256+n..lend_prev-1, i.e. row x is in slot
    x - (lend_prev - 256). The checks below confirm that state (all buffers 256 long, same offset and
    _idx, _idx == n)."""
    cs = self.cache_state
    stats = self.last_stats
    lend_prev = int(stats.prompt_tokens) - 1
    T = idx = None
    for layer, c in zip(self.model.language_model.model.layers, cs.cache):
        if layer.layer_type != "sliding_attention":
            continue
        if (type(c) is not _cache.RotatingKVCache or c.keep != 0 or c.max_size != 256 or c.keys is None
                or c.keys.shape[2] != 256 or c.values.shape[2] != 256):
            return None
        if T is None:
            T, idx = c.offset, c._idx
        elif c.offset != T or c._idx != idx:
            return None
    if T is None or lend_prev < 1025 or p > lend_prev:
        return None
    n = T - lend_prev
    if not 1 <= n < 256 or idx != n:
        return None
    c0 = T - 256
    if p - c0 < 16:
        return None
    return c0, p, c0 - (lend_prev - 256)


def _norm(iv):
    """Row intervals [(s, e), ...] sorted, merged, without empty ones."""
    out = []
    for s, e in sorted((s, e) for s, e in iv if e > s):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _minus(iv, a, b):
    """Intervals iv without rows a..b-1."""
    out = []
    for s, e in iv:
        if e <= a or s >= b:
            out.append((s, e))
        else:
            if s < a:
                out.append((s, a))
            if e > b:
                out.append((b, e))
    return out


def _count(iv):
    return sum(e - s for s, e in iv)


def _take(x, have, want):
    """Rows `want` (intervals, a subset of `have`) of x, whose rows (axis 1) are the rows `have` in order."""
    if want == have:
        return x
    pieces, off = [], 0
    starts = []
    for s, e in have:
        starts.append((s, e, off))
        off += e - s
    for s, e in want:
        hs, he, ho = next(t for t in starts if t[0] <= s and e <= t[1])
        pieces.append(x[:, ho + s - hs:ho + e - hs])
    return pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=1)


def _plan(layers, p, lend, cached):
    """(ins, outs): ins[l] are the rows layer l must take as input, outs[l] the rows whose output it
    must produce (row intervals), worked out from the top. Nothing reads the last layer's outputs (the
    prompt's logits are never used; the last token runs in the decode step); what the call leaves is
    the caches: a conv layer's last 6 inputs (rows >= lend - 6), a sliding layer's keys/values of the
    last 255 rows (the rotating buffer keeps no older ones once the last token's step has run), a full
    layer's keys/values of rows >= p (older ones are reused). An output row x needs input rows x-6..x
    (conv), x and the keys/values of rows x-255..x (sliding; those of rows in `cached` = (c0, p) are
    taken from the previous turn's rotating buffer), or x and the keys/values of rows < x (full: cache
    below p, computed from rows >= p). A full layer's query segments are kept >= 9 rows (the original's
    chunks run the non-vector attention kernel); the layer below must produce all inputs."""
    n = len(layers)
    ins, outs = [None] * n, [None] * n
    need = []
    for li in reversed(range(n)):
        t = layers[li].layer_type
        if t == "conv":
            o = need
            i = _norm([(max(0, s - 6), e) for s, e in o] + [(max(0, lend - 6), lend)])
        elif t == "sliding_attention":
            o = need
            kv = _norm([(max(0, s - 255), e) for s, e in o] + [(max(0, lend - 255), lend)])
            if cached:
                kv = _minus(kv, *cached)
            i = _norm(o + kv)
        else:
            o = _norm([(max(0, min(s, e - 9)), e) for s, e in need])
            i = _norm(o + [(p, lend)])
        outs[li], ins[li] = o, i
        need = i
    return ins, outs


class _Rows:
    """Matmuls of a set of prefill rows, batched so that every row comes out exactly as in the
    original. A row of one of the original's full chunks, or of a last chunk whose row count is at
    least the layer's threshold, is the M=2048 row: it is computed in a batch of at most 2048 rows and
    at least the threshold (zero rows pad a short batch; their results are dropped). Rows of a last
    chunk shorter than the threshold are computed in one batch of exactly that chunk's row count, as
    the original computes them."""

    def __init__(self, lend):
        self.q, self.r = divmod(lend, _STEP)
        self.last = _STEP * self.q   # where the original's last, partial chunk starts
        self.lend = lend

    @staticmethod
    def _padded(module, x, m):
        n = x.shape[1]
        if n < m:
            x = mx.concatenate([mx.zeros((1, m - n, x.shape[2]), x.dtype), x], axis=1)
        y = module(x)
        return y[:, m - n:] if n < m else y

    def __call__(self, module, x, rows):
        """x holds the rows `rows` (intervals, in order)."""
        n = x.shape[1]
        least = _min_rows(module)
        exact_last = 0 < self.r < least           # the last chunk's rows need its own row count
        # rows of the last chunk come last in x
        n_exact = sum(max(0, e - max(s, self.last)) for s, e in rows) if exact_last else 0
        outs = []
        pos = 0
        while pos < n - n_exact:
            e = min(n - n_exact, pos + _STEP)
            outs.append(self._padded(module, x[:, pos:e], least))
            pos = e
        if n_exact:
            outs.append(self._padded(module, x[:, n - n_exact:], self.r))
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)


def _embeddings(model, input_ids, pixel_values, kwargs, start):
    """Input embeddings of rows start..L-1, exactly as get_input_embeddings makes them: token
    embeddings, with the image tokens' rows replaced by their image's features. Only the images whose
    tokens fall in that range are encoded (the vision tower encodes each image on its own, and the
    projector is row-invariant)."""
    ids = input_ids[:, start:]
    emb = model.language_model.model.embed_tokens(ids)
    grid = kwargs.get("image_grid_thw")
    token_id = model.config.image_token_id
    all_pos = np.flatnonzero(np.asarray(input_ids).reshape(-1) == token_id)
    if grid is None:
        if len(all_pos):
            raise ValueError("image tokens without image_grid_thw")
        return emb
    g = np.asarray(grid).tolist()
    merge = model.config.downsample_factor ** 2
    counts = [t * h * w // merge for t, h, w in g]
    patches = [t * h * w for t, h, w in g]
    if sum(counts) != len(all_pos) or sum(patches) != pixel_values.shape[0]:
        raise ValueError("image tokens and features do not match")
    feat_off = np.cumsum([0] + counts)
    pix_off = np.cumsum([0] + patches)
    need = [i for i in range(len(g)) if all_pos[feat_off[i + 1] - 1] >= start]
    if not need:
        return emb
    # encode_images = multi_modal_projector(vision_tower(pixels, grid)). The vision tower runs every
    # frame through its layers on its own (a Python loop over frames, then a concatenate), so an image
    # whose patches and grid are equal to an earlier one's gives the very same frames: such a
    # repeat (a conversation often shows the same picture again) is encoded once and its frames
    # are reused. The projector then runs once over all the frames, as encode_images runs it.
    frames, done = [], []
    for i in need:
        pv_i = pixel_values[int(pix_off[i]):int(pix_off[i + 1])]
        f = None
        for g_j, pv_j, f_j in done:
            if g_j == g[i] and mx.array_equal(pv_j, pv_i).item():
                f = f_j
                break
        if f is None:
            f = model.vision_tower(pv_i, mx.array([g[i]]))
            done.append((g[i], pv_i, f))
        frames.append(f)
    feats = model.multi_modal_projector(frames[0] if len(frames) == 1 else mx.concatenate(frames, axis=0))
    pos = np.concatenate([all_pos[feat_off[i]:feat_off[i + 1]] for i in need])
    keep = pos >= start
    if not keep.all():
        feats = feats[mx.array(np.flatnonzero(keep))]
        pos = pos[keep]
    flat = emb.reshape(-1, emb.shape[-1])
    flat[mx.array(pos - start)] = feats.astype(emb.dtype)
    return flat.reshape(emb.shape)


def _reuse_prefill(model, input_ids, pixel_values, kwargs, prompt_cache, previous, p, cached=None):
    """Fill prompt_cache with exactly what the original's chunked prefill leaves in it (rows
    0..L-2), reusing rows 0..p-1 of the previous turn's full-attention caches (and, with cached =
    (c0, p), the keys/values of rows c0..p-1 its sliding layers' rotating buffers still hold). Returns
    the embedding of the last row (fed by the first decode step, as in the original)."""
    lm = model.language_model.model
    layers = lm.layers
    L = input_ids.shape[1]
    lend = L - 1
    ins, outs = _plan(layers, p, lend, cached[:2] if cached else None)
    if cached and any(e - s < 9 for li, layer in enumerate(layers)
                      if layer.layer_type == "full_attention" for s, e in outs[li]):
        cached = None
        ins, outs = _plan(layers, p, lend, None)
    rows = _Rows(lend)
    chunks = [(s, min(s + _STEP, lend)) for s in range(0, lend, _STEP)]

    a0 = ins[0][0][0]
    emb = _embeddings(model, input_ids, pixel_values, kwargs, a0)
    last_embeds = emb[:, -1:]
    have = ins[0]
    h = _take(emb[:, :-1], [(a0, lend)], have)       # rows `have`
    mx.eval(h, last_embeds)
    results, kstarts = [], []
    for li, layer in enumerate(layers):
        I, O = ins[li], outs[li]
        h = _take(h, have, I)
        hn = layer.operator_norm(h)
        hn_o = _take(hn, I, O) if O else None
        if layer.is_attention_layer:
            at = layer.self_attn
            nq = _count(O)
            q = at.q_norm(rows(at.q_proj, hn_o, O).reshape(1, nq, at.n_heads, at.head_dim))
            q = q.transpose(0, 2, 1, 3)
            # rope by position, segment by segment (rope is per row: offset + row index)
            qs, off = [], 0
            for s, e in O:
                qs.append(at.rope(q[:, :, off:off + e - s], s))
                off += e - s
            if layer.layer_type == "full_attention":
                # keys/values of rows >= p (older ones: the previous turn's cache)
                hk = _take(hn, I, [(p, lend)])
                k = at.k_norm(rows(at.k_proj, hk, [(p, lend)]).reshape(1, lend - p, at.n_kv_heads, at.head_dim))
                v = rows(at.v_proj, hk, [(p, lend)]).reshape(1, lend - p, at.n_kv_heads, at.head_dim)
                k = at.rope(k.transpose(0, 2, 1, 3), p)
                v = v.transpose(0, 2, 1, 3)
                if p:
                    keys = mx.concatenate([previous[li].keys[:, :, :p], k], axis=2)
                    values = mx.concatenate([previous[li].values[:, :, :p], v], axis=2)
                else:
                    keys, values = k, v
                # each segment's queries are the last rows of keys 0..e-1: "causal" aligns them
                o_att = [mx.fast.scaled_dot_product_attention(qq, keys[:, :, :e], values[:, :, :e],
                                                              scale=at.scale, mask="causal")
                         for qq, (s, e) in zip(qs, O)]
                results.append((keys, values))
                kstarts.append(0)
            else:
                n = _count(I)
                k = at.k_norm(rows(at.k_proj, hn, I).reshape(1, n, at.n_kv_heads, at.head_dim))
                v = rows(at.v_proj, hn, I).reshape(1, n, at.n_kv_heads, at.head_dim)
                k, v = k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
                ks, vs, off = [], [], 0
                for s, e in I:
                    ks.append(at.rope(k[:, :, off:off + e - s], s))
                    vs.append(v[:, :, off:off + e - s])
                    off += e - s
                # one key/value buffer over positions kst..lend-1: computed rows, rows from the previous
                # turn's rotating buffer, zeros for rows nothing reads
                kst = min(I[0][0], cached[0]) if cached else I[0][0]
                pieces_k, pieces_v, pos = [], [], kst
                srcs = [(s, e, ks[j], vs[j], s) for j, (s, e) in enumerate(I)]
                if cached:
                    c0, c1, slot = cached
                    pk = previous[li].keys[:, :, slot:slot + c1 - c0]
                    pv = previous[li].values[:, :, slot:slot + c1 - c0]
                    srcs.append((c0, c1, pk, pv, c0))
                srcs.sort(key=lambda t: t[0])
                for s, e, sk, sv, base in srcs:
                    if e <= pos:
                        continue
                    if s > pos:
                        z = mx.zeros((1, k.shape[1], s - pos, k.shape[3]), k.dtype)
                        pieces_k.append(z)
                        pieces_v.append(z)
                        pos = s
                    pieces_k.append(sk[:, :, pos - base:e - base])
                    pieces_v.append(sv[:, :, pos - base:e - base])
                    pos = e
                kk = pieces_k[0] if len(pieces_k) == 1 else mx.concatenate(pieces_k, axis=2)
                vv = pieces_v[0] if len(pieces_v) == 1 else mx.concatenate(pieces_v, axis=2)
                o_att = [_sliding(qq, kk, vv, at.scale, kst, s, e) for qq, (s, e) in zip(qs, O)]
                results.append((kk, vv))
                kstarts.append(kst)
            out = o_att[0] if len(o_att) == 1 else mx.concatenate(o_att, axis=2)
            out = out.transpose(0, 2, 1, 3)
            out = out * mx.sigmoid(rows(at.gate_proj, hn_o, O))[..., None]
            out = rows(at.o_proj, out.reshape(1, nq, -1), O)
        else:
            cv = layer.conv
            bcx = rows(cv.in_proj, hn, I)
            b, cc, x = mx.split(bcx, 3, axis=-1)
            bx = b * x
            results.append(bx)
            kstarts.append(0)
            if not O:
                # the last layer: only its conv state (the last 6 rows of bx) is kept
                mx.eval(results[-1])
                h = None
                break
            w = cv.L_cache - 1
            cos = []
            for s, e in O:
                # output rows s..e-1 read inputs s-6..e-1; before position 0 the original's first chunk
                # starts from a zero conv state
                lo = max(0, s - w)
                seg = _take(bx, I, [(lo, e)])
                if s - w < 0:
                    seg = mx.concatenate([mx.zeros((1, w - s, seg.shape[2]), seg.dtype), seg], axis=1)
                cos.append(cv.conv(seg))
            co = cos[0] if len(cos) == 1 else mx.concatenate(cos, axis=1)
            out = rows(cv.out_proj, _take(cc, I, O) * co, O)
        h = _take(h, I, O) + layer.post_operator_norm(out)
        have = O
        hn = layer.ffn_norm(h)
        ff = layer.feed_forward
        f = rows(ff.w2, _swiglu(rows(ff.w1, hn, O), rows(ff.w3, hn, O)), O)
        h = h + layer.post_ffn_norm(f)
        mx.eval(h, results[-1])

    # fill the caches through their own update path, with the original's chunk sizes
    for li, layer in enumerate(layers):
        c = prompt_cache[li]
        if layer.layer_type == "conv":
            c[0] = results[li][:, -(layer.conv.L_cache - 1):, :]
            continue
        k, v = results[li]
        if layer.layer_type == "full_attention" and type(c) is _cache.KVCache and c.keys is None \
                and c.step == 256 and _STEP % 256 == 0:
            # KVCache.update_and_fetch over these chunks: a 2048-row chunk arriving at an offset that is a
            # multiple of 256 grows the buffer by exactly 2048 zero rows (no trim) and fills them; the last
            # chunk of r rows grows it by r rounded up to 256. The final buffer is therefore the rows
            # 0..lend-1 followed by zeros up to that multiple of 256, at offset lend: built in one go.
            pad = -lend % 256
            if pad:
                k = mx.concatenate([k, mx.zeros((1, k.shape[1], pad, k.shape[3]), k.dtype)], axis=2)
                v = mx.concatenate([v, mx.zeros((1, v.shape[1], pad, v.shape[3]), v.dtype)], axis=2)
            c.keys, c.values, c.offset = k, v, lend
            mx.eval(c.keys, c.values)
            continue
        for s, e in chunks:
            if layer.layer_type == "full_attention":
                c.update_and_fetch(k[:, :, s:e], v[:, :, s:e])
            else:   # sliding: rows before kstarts[li] are older than the window the cache keeps at the end
                lo = max(s, kstarts[li])
                if lo >= e:
                    kk = mx.zeros((1, k.shape[1], e - s, k.shape[3]), k.dtype)
                    vv = mx.zeros((1, v.shape[1], e - s, v.shape[3]), v.dtype)
                else:
                    kk, vv = k[:, :, lo - kstarts[li]:e - kstarts[li]], v[:, :, lo - kstarts[li]:e - kstarts[li]]
                    if lo > s:
                        kk = mx.concatenate([mx.zeros((1, k.shape[1], lo - s, k.shape[3]), k.dtype), kk], axis=2)
                        vv = mx.concatenate([mx.zeros((1, v.shape[1], lo - s, v.shape[3]), v.dtype), vv], axis=2)
                c.update_and_fetch(kk, vv)
        mx.eval(c.state)
    mx.clear_cache()
    return last_embeds


@mx.compile
def _swiglu(a, b):
    """nn.silu(a) * b (the MLP's activation) as one fused kernel: speed only. MLX's compiled kernels
    keep every intermediate in its array's dtype (bf16 here) and run the same elementwise ops in the
    same order, so the result is bit-identical to the two separate ops (checked on random data of
    several scales and on inf / nan / signed zero, work/swiglu.py)."""
    return nn.silu(a) * b


def _sliding(q, k, v, scale, start, qstart, qend, window=256):
    """Sliding-window attention of rows qstart..qend-1 (q holds those rows; k, v hold rows
    start..qend-1 at least), run per original chunk on the key buffer the original's RotatingKVCache hands it
    (from the chunk start minus 255 on), with the original's boolean window mask restricted to these
    rows. Keys before `start` are not known here; they are outside the window of every row computed
    (qstart - 255 >= start, or the rows' outputs are not used), so they are zero filled and masked."""
    outs = []
    s = qstart
    while s < qend:
        c = s // _STEP
        e = min(qend, (c + 1) * _STEP)
        bs = c * _STEP - (window - 1) if c > 0 else 0
        # Rows s..e-1 of this chunk, in groups of _SGROUP rows. MLX's attention kernel (bf16, head dim
        # 128: query blocks of 32, key blocks of _SBK keys) walks each row's key blocks in order with an
        # online softmax. A block whose keys are all masked for a row adds exactly nothing in the end:
        # before the row's first unmasked block its terms are wiped by the factor exp2(finite_min - max)
        # = 0 that block applies; after it they are exp2(finite_min - max) = 0. A group therefore runs on
        # the buffer cut to its own keys: from its first row's window start rounded DOWN to a multiple of
        # _SBK in buffer coordinates (so every remaining block holds the same keys as in the original's
        # call) to its last row (later keys are masked by causality), with the same mask booleans.
        g0 = s
        while g0 < e:
            g1 = min(e, g0 + _SGROUP)
            if e - g1 < 9:
                g1 = e            # no group below 9 rows (the vector kernel): merge the tail
            lo_b = max(0, g0 - (window - 1) - bs) // _SBK * _SBK    # buffer index of the first key
            hi_b = g1 - bs
            p0 = bs + lo_b                                          # its position
            lo = max(p0, start)
            kb = k[:, :, lo - start:g1 - start]
            vb = v[:, :, lo - start:g1 - start]
            if lo > p0:
                pad = mx.zeros((1, k.shape[1], lo - p0, k.shape[3]), k.dtype)
                kb = mx.concatenate([pad, kb], axis=2)
                vb = mx.concatenate([pad, vb], axis=2)
            mask = _window_mask(g1 - g0, g0, p0, hi_b - lo_b, window)
            qs = q[:, :, g0 - qstart:g1 - qstart]
            extra = max(0, 9 - (g1 - g0))   # keep >= 9 query rows (vector kernel below that): dummy rows
            if extra:
                qs = mx.concatenate([mx.zeros((1, q.shape[1], extra, q.shape[3]), q.dtype), qs], axis=2)
                mask = mx.concatenate([mx.ones((extra, hi_b - lo_b), mx.bool_), mask], axis=0)
            o = mx.fast.scaled_dot_product_attention(qs, kb, vb, scale=scale, mask=mask)
            outs.append(o[:, :, extra:] if extra else o)
            g0 = g1
        s = e
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


_SGROUP = 128   # query rows per sliding-attention call (speed only)
_SBK = 16       # key block of MLX's steel attention kernel for bf16, head dim 128 (bq32_bk16_bd128)


# ============================================================================================
# Exact speculative decoding
# ============================================================================================
# The function as written decodes one token per model pass: feed the last sampled token (M = 1 row
# through every layer), take the logits, apply the repetition penalty, sample. A pass is bound by
# reading all weights, so feeding R tokens at once costs far less than R passes -- IF row j of the
# R-token pass is bit-identical to what the j-th single-token pass computes. MLX's own kernels do not
# give that (quantized_matmul with M >= 2 switches from the qmv kernel to qmm), so the R-row pass
# below is built from pieces that each give exactly the single-token arithmetic:
#   * matmuls: _qmv_kernel, a copy of MLX's affine qmv_fast kernel (quantized.h, qmv_fast_impl:
#     same lane -> input slice mapping, same per-lane accumulation order, same simd_sum), which only
#     loops over R input rows while the weights are in registers. Every output row is the M = 1
#     qmv_fast result. (4-bit layers and the 8-bit tied embedding / lm_head.)
#   * full attention: sdpa calls of at most 8 query rows with a causal mask. MLX runs them with the
#     same vector kernel as query length 1 (query lengths <= 8), assigning key i to simdgroup
#     i mod 32 (or to block i mod blocks) and skipping masked keys entirely, so row j sees exactly
#     what a single query over keys 0..offset+j sees -- except when the rows straddle the key length
#     at which MLX switches to its 2-pass kernel (4096): then each row is run on its own, exactly as
#     the original. (Measured for every 7th offset up to 40900 keys; setup() re-checks.)
#   * sliding attention: per row, on the very buffer the original's RotatingKVCache returns at that
#     step (a shadow copy of the cache is advanced row by row with its own update_and_fetch).
#   * short conv: per row, the same 7-row window (6 cached rows + this row) through the same Conv1d.
#   * norms, rope (positions offset+j), gates, residuals: row-wise ops.
# Drafts come from the conversation itself (prompt lookup: the tokens that followed the latest
# earlier occurrence of the last few tokens). Each row's logits go through the original's
# processors and sampler in the original's order, so every sampled token is the token the original
# samples; drafts are only accepted while they equal those samples, and the caches then get exactly
# the rows of the accepted tokens through their own update paths. setup() checks all of this on
# this machine with the model's own weights (and keeps it off if any check fails).

_KMAX = 15         # draft tokens per pass (a pass feeds at most 1 + _KMAX rows)
# Speed-only tuning (never changes a result): measured cost (ms) of a pass of R rows, R = 1..16, and of
# the original single-token step; used to pick how many drafted tokens are worth feeding.
_PASS_MS = [0, 14.4, 15.2, 16.2, 18.3, 23.4, 26.1, 30.5, 33.6, 42.1, 43.2, 45.1, 48.3, 57.0, 58.6, 60.6, 64.0]
_SINGLE_MS = 14.2


def _choose_k(p, avail):
    """Number of drafted tokens (0..avail) that maximizes expected tokens per ms, when each drafted
    token is accepted with probability p (given the ones before it were)."""
    best, best_k = 1.0 / _SINGLE_MS, 0
    e, pk = 1.0, 1.0
    for k in range(1, min(avail, _KMAX) + 1):
        pk *= p
        e += pk
        if e / _PASS_MS[k + 1] > best:
            best, best_k = e / _PASS_MS[k + 1], k
    return best_k


# below this acceptance estimate no draft is ever fed (single steps only)
_M_SURE = 16   # context match length from which a draft is taken as likely (speed only)
_P_UNI = 0.21  # measured acceptance of one-token-context drafts (speed only)
_P_SINGLE = max(i / 1000 for i in range(1000) if _choose_k(i / 1000, _KMAX) == 0)
_SDPA_SWITCH = (4096,)   # key length at which MLX's decode attention changes kernel (measured)
_QCHUNK = 8              # query lengths <= 8 run MLX's vector attention kernel (as a single query does)
_SDPA_CHECKED = 40900    # key lengths up to which the batched rows were checked; beyond, one call per row

_QMV_HEADER = """
template <int vpt, int bits>
inline float mr_load_vector(const device bfloat16_t* x, thread float* x_thread) {
  // load_vector<T, float, vpt, bits> of quantized.h
  float sum = 0;
  if (bits == 4) {
    for (int i = 0; i < vpt; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else {
    for (int i = 0; i < vpt; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}
"""

# qmv_fast_impl (quantized.h) with x rows looped inside. Which output rows a simdgroup computes (RPS
# of them; qmv_fast takes 4) and which x rows a threadgroup takes (XC of them, along grid z) is free:
# every output element is still the sum qmv_fast forms -- lane l accumulates the qdot of its 16 (4-bit)
# or 8 (8-bit) values of every 512/256-value block, in block order, then simd_sum over the 32 lanes.
# The weight nibbles/bytes are decoded to half once per block and reused for every x row: the decoded
# values (integers < 2^16 that are multiples of a power of two with <= 8 significant bits) are exact in
# half, and the products and sums are the ones qdot<float, vpt, bits> forms, in the same order.
_QMV_SRC = """
  constexpr int packs_per_thread = 2;
  constexpr int pack_factor = 32 / BITS;
  constexpr int bytes_per_pack = 4;
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * 32;
  constexpr int group_size = 32;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  const int in_vec_size = K;
  const int out_vec_size = N;
  uint3 tid = threadgroup_position_in_grid;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;

  const device uint8_t* ws = (const device uint8_t*)w;
  const device bfloat16_t* sc = scales;
  const device bfloat16_t* bi = biases;
  float result[XC][RPS];
  for (int r = 0; r < XC; r++) for (int q = 0; q < RPS; q++) result[r][q] = 0;

  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (NSG * RPS) + simd_gid * RPS;
  const int r0 = tid.z * XC;            // this threadgroup's x rows: r0 .. r0 + nr - 1
  const int nr = min(XC, R - r0);

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  sc += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  bi += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  const device bfloat16_t* xp = x + r0 * in_vec_size + simd_lid * values_per_thread;

  for (int k = 0; k < in_vec_size; k += block_size) {
    half wf[RPS][values_per_thread];
    float s[RPS], b[RPS];
    for (int row = 0; row < RPS; row++) {
      if (BITS == 4) {
        const device uint16_t* wsr = (const device uint16_t*)(ws + row * in_vec_size_w);
        for (int i = 0; i < values_per_thread / 4; i++) {
          uint16_t wv = wsr[i];
          wf[row][4 * i] = half(wv & 0x000f);
          wf[row][4 * i + 1] = half(wv & 0x00f0);
          wf[row][4 * i + 2] = half(wv & 0x0f00);
          wf[row][4 * i + 3] = half(wv & 0xf000);
        }
      } else {
        const device uint8_t* wsr = ws + row * in_vec_size_w;
        for (int i = 0; i < values_per_thread; i++) wf[row][i] = half(wsr[i]);
      }
      s[row] = sc[row * in_vec_size_g];
      b[row] = bi[row * in_vec_size_g];
    }
    for (int r = 0; r < XC; r++) {
      if (r < nr) {
        float xt[values_per_thread];
        float sm = mr_load_vector<values_per_thread, BITS>(xp + r * in_vec_size, xt);
        for (int row = 0; row < RPS; row++) {
          float accum = 0;
          if (BITS == 4) {
            for (int i = 0; i < values_per_thread / 4; i++) {
              accum += (xt[4 * i] * float(wf[row][4 * i]) +
                        xt[4 * i + 1] * float(wf[row][4 * i + 1]) +
                        xt[4 * i + 2] * float(wf[row][4 * i + 2]) +
                        xt[4 * i + 3] * float(wf[row][4 * i + 3]));
            }
          } else {
            for (int i = 0; i < values_per_thread; i++) accum += xt[i] * float(wf[row][i]);
          }
          result[r][row] += s[row] * accum + sm * b[row];
        }
      }
    }
    ws += block_size * bytes_per_pack / pack_factor;
    sc += block_size / group_size;
    bi += block_size / group_size;
    xp += block_size;
  }
  for (int r = 0; r < XC; r++) {
    if (r < nr) {
      for (int row = 0; row < RPS; row++) {
        float v = simd_sum(result[r][row]);
        if (simd_lid == 0) y[(r0 + r) * out_vec_size + out_row + row] = static_cast<bfloat16_t>(v);
      }
    }
  }
"""

_qmv_kernel = mx.fast.metal_kernel(name="lfm_qmv_rows", input_names=["w", "scales", "biases", "x"],
                                   output_names=["y"], source=_QMV_SRC, header=_QMV_HEADER)

# ---- top-k mask (the sampler's top_k step) --------------------------------------------------------
# mlx_vlm's _apply_top_k(lp, k) = put_along_axis(lp, argpartition(-lp, kth=k-1)[..., k:], -inf): every
# entry outside the partition's first k is set to -inf. MLX runs argpartition as its stable merge sort
# (sort.h: the per-thread odd-even sort swaps only on a strict `<`, merges take the right run's element
# only when strictly smaller, merge-path partitions likewise; NaN compares as largest), so the first k
# are the k smallest of -lp, ties going to the lower index: the k largest of lp, ties to the lower index,
# NaN last. This kernel keeps exactly those k entries (bits copied) and writes -inf elsewhere. On an
# order-preserving 16-bit key (+0 and -0 one key, as they compare equal; NaN the lowest key) the kept set
# is: key > T, or key == T at index <= I, where T is the k-th largest key and I the index of the last kept
# entry equal to T. Finding T and I: L = the k-th largest of the 1024 threads' own maximum keys is a
# lower bound of T (k threads each hold an entry >= L); the entries with key >= L (a few hundred) are
# ranked exactly by (key descending, index ascending) and those of rank < k give T and I. If more than
# _TOPK_CMAX entries are >= L (many equal values), a radix select over all entries (two 8-bit histogram
# passes) gives T and how many entries equal to T are kept, and a prefix count over contiguous index
# ranges finds I. One threadgroup per row, so R rows run in one launch. setup() checks it against
# _apply_top_k on random, log-softmax, tie-heavy (both paths), NaN, signed-zero and -inf inputs.
_TOPK_TG = 1024
_TOPK_CMAX = 2048   # candidate list size (speed only: more candidates take the histogram path)
_TOPK_SRC = """
  const int row = threadgroup_position_in_grid.x;
  const int t = thread_position_in_threadgroup.x;
  const device uint16_t* xr = (const device uint16_t*)x + (size_t)row * V;
  device uint16_t* yr = (device uint16_t*)y + (size_t)row * V;
  threadgroup atomic_uint hist[256];
  threadgroup uint sel[4];
  threadgroup atomic_uint cnt[1];
  threadgroup atomic_uint tmin[1];
  threadgroup atomic_uint imax[1];
  threadgroup uint16_t ck[CMAX];
  threadgroup uint ci[CMAX];
  threadgroup uint* scan = ci;   // (fallback only: the candidate list is not used there)
  #define KEY(u) ((((u) & 0x7fff) > 0x7f80) ? 0u : ((((u) & 0x7fff) == 0) ? 0x8000u : \\
                  (((u) & 0x8000) ? (uint)((~(u)) & 0xffff) : (uint)((u) | 0x8000))))

  // 1. each thread's largest key (strided elements)
  uint mk = 0;
  for (int i = t; i < V; i += TGS) mk = max(mk, KEY(xr[i]));
  // 2. L = the TOPK-th largest of the thread maxima (radix select over TGS values): at least TOPK
  //    elements have key >= L, so the TOPK-th largest key is >= L
  for (int i = t; i < 256; i += TGS) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  if (t == 0) { atomic_store_explicit(&cnt[0], 0u, memory_order_relaxed);
                atomic_store_explicit(&tmin[0], 0xffffffffu, memory_order_relaxed);
                atomic_store_explicit(&imax[0], 0u, memory_order_relaxed); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  atomic_fetch_add_explicit(&hist[mk >> 8], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    uint acc = 0; int b = 255;
    for (; b > 0; b--) { uint h = atomic_load_explicit(&hist[b], memory_order_relaxed); if (acc + h >= (uint)TOPK) break; acc += h; }
    sel[0] = (uint)b; sel[1] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint hb = sel[0], above = sel[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = t; i < 256; i += TGS) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((mk >> 8) == hb) atomic_fetch_add_explicit(&hist[mk & 255], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    uint acc = above; int b = 255;
    for (; b > 0; b--) { uint h = atomic_load_explicit(&hist[b], memory_order_relaxed); if (acc + h >= (uint)TOPK) break; acc += h; }
    sel[2] = (hb << 8) | (uint)b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint L = sel[2];
  // 3. candidates: every element with key >= L (any order)
  for (int i = t; i < V; i += TGS) {
    uint k = KEY(xr[i]);
    if (k >= L) {
      uint s = atomic_fetch_add_explicit(&cnt[0], 1u, memory_order_relaxed);
      if (s < CMAX) { ck[s] = (uint16_t)k; ci[s] = (uint)i; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint C = atomic_load_explicit(&cnt[0], memory_order_relaxed);
  uint T, I;
  if (C <= CMAX) {
    // 4. exact rank of each candidate by (key desc, index asc); the kept ones are rank < TOPK.
    //    T = smallest kept key, I = largest kept index among those with key T
    for (uint c = t; c < C; c += TGS) {
      uint kc = ck[c], ic = ci[c], r = 0;
      for (uint d = 0; d < C; d++) {
        uint kd = ck[d];
        r += (kd > kc || (kd == kc && ci[d] < ic)) ? 1u : 0u;
      }
      if (r < (uint)TOPK) atomic_fetch_min_explicit(&tmin[0], kc, memory_order_relaxed);
      ci[c] = ic | (r < (uint)TOPK ? 0x80000000u : 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T = atomic_load_explicit(&tmin[0], memory_order_relaxed);
    for (uint c = t; c < C; c += TGS)
      if ((ci[c] & 0x80000000u) && ck[c] == T) atomic_fetch_max_explicit(&imax[0], ci[c] & 0x7fffffffu, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    I = atomic_load_explicit(&imax[0], memory_order_relaxed);
  } else {
    // too many candidates (many equal keys): radix select over all elements, then the index of the
    // last kept element equal to the threshold key by a prefix count over contiguous index ranges
    for (int i = t; i < 256; i += TGS) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < V; i += TGS) atomic_fetch_add_explicit(&hist[KEY(xr[i]) >> 8], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      uint acc = 0; int b = 255;
      for (; b > 0; b--) { uint h = atomic_load_explicit(&hist[b], memory_order_relaxed); if (acc + h >= (uint)TOPK) break; acc += h; }
      sel[0] = (uint)b; sel[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hb2 = sel[0], above2 = sel[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < 256; i += TGS) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < V; i += TGS) {
      uint k = KEY(xr[i]);
      if ((k >> 8) == hb2) atomic_fetch_add_explicit(&hist[k & 255], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      uint acc = above2; int b = 255;
      for (; b > 0; b--) { uint h = atomic_load_explicit(&hist[b], memory_order_relaxed); if (acc + h >= (uint)TOPK) break; acc += h; }
      sel[2] = (hb2 << 8) | (uint)b;   // the TOPK-th largest key
      sel[3] = (uint)TOPK - acc;       // entries equal to it that are kept (>= 1), lowest indices first
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T = sel[2];
    const uint need = sel[3];
    const int per = (V + TGS - 1) / TGS;
    const int lo = min(V, t * per), hi = min(V, lo + per);
    uint ne = 0;
    for (int i = lo; i < hi; i++) ne += (KEY(xr[i]) == T) ? 1u : 0u;
    scan[t] = ne;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = 1; d < TGS; d <<= 1) {   // inclusive prefix sum over threads
      uint v = (t >= d) ? scan[t - d] : 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      scan[t] += v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint r = scan[t] - ne;              // equal entries at lower indices than this range
    for (int i = lo; i < hi; i++)
      if (KEY(xr[i]) == T) { if (r == need - 1) atomic_store_explicit(&imax[0], (uint)i, memory_order_relaxed); r++; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    I = atomic_load_explicit(&imax[0], memory_order_relaxed);
  }
  // 5. keep key > T, or key == T at index <= I
  for (int i = t; i < V; i += TGS) {
    uint16_t u = xr[i];
    uint k = KEY(u);
    bool keep = k > T || (k == T && (uint)i <= I);
    yr[i] = keep ? u : (uint16_t)0xff80;
  }
"""
_topk_kernel = mx.fast.metal_kernel(name="lfm_topk_mask", input_names=["x"], output_names=["y"],
                                    source=_TOPK_SRC)


def _topk_mask(lp, k):
    """_apply_top_k(lp, k) for bfloat16 rows lp (R, V), all rows in one launch."""
    R, V = lp.shape
    return _topk_kernel(inputs=[lp], template=[("V", V), ("TOPK", k), ("TGS", _TOPK_TG), ("CMAX", _TOPK_CMAX)],
                        grid=(_TOPK_TG * R, 1, 1), threadgroup=(_TOPK_TG, 1, 1),
                        output_shapes=[(R, V)], output_dtypes=[lp.dtype])[0]


def _fast_sampler(make, temperature, top_p, min_p, top_k):
    """(top_k, temp) when make_sampler(temp, top_p, min_p, top_k, top_n_sigma=0, p_less=False,
    typical_p=1) builds the sampler `categorical_sampling(apply_top_k(lp, top_k), temp)` and nothing
    else (its only enabled method is top_k; see make_sampler), else None."""
    if make is not make_sampler or not _TOPK_OK:
        return None
    if temperature == 0 or (0 < top_p < 1.0) or min_p != 0.0:
        return None
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        return None
    return top_k, clamp_temperature(temperature)


def _sample_rows(fast, lps, sampler):
    """Yields the sampler's token for each row of lps (each (1, V)) in order; a row's random draw
    happens when it is yielded (one draw per row, as the original's per-step calls make), so the caller
    can read the random state after each. fast = _fast_sampler(...): the top-k masks of all rows in one
    launch (no randomness), then categorical_sampling per row."""
    if fast is None or len(lps) < _TOPK_MIN_ROWS or any(x.dtype != mx.bfloat16 or x.shape != (1, lps[0].shape[1]) for x in lps) \
            or lps[0].shape[1] < fast[0]:
        for x in lps:
            yield sampler(x)
        return
    k, temp = fast
    masked = _topk_mask(lps[0] if len(lps) == 1 else mx.concatenate(lps, axis=0), k)
    for j in range(len(lps)):
        yield _su.categorical_sampling(masked[j:j + 1], temp)


_TOPK_MIN_ROWS = 1
_TOPK_OK = False   # set by setup() once the kernel matched _apply_top_k on this machine


def _topk_probe():
    try:
        V, k = 128000, 50
        rng = np.random.default_rng(5)
        cases = []
        for trial in range(6):
            key = mx.random.key(700 + trial)
            if trial == 0:
                x = mx.random.normal((3, V), key=key) * 3
            elif trial == 1:      # coarse values: many ties at the k-th value
                x = mx.round(mx.random.normal((2, V), key=key) * 2) / 2
            elif trial == 2:      # log-softmax rows
                lg = mx.random.normal((2, V), key=key) * 4
                x = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            elif trial == 3:      # few values incl. -inf, -0, +0
                vals = mx.array([-np.inf, -0.0, 0.0, -1.0, -2.0, 3.0], mx.float32)
                x = vals[mx.random.randint(0, 6, (2, V), key=key)]
            elif trial == 4:      # exactly tied at the boundary
                xn = np.full((1, V), -5.0, np.float32)
                idx = rng.choice(V, 70, replace=False)
                xn[0, idx[:30]] = 1.0
                xn[0, idx[30:]] = -1.0
                x = mx.array(xn)
            else:                 # NaNs
                xn = np.array(mx.random.normal((1, V), key=key))
                xn[0, rng.choice(V, 500, replace=False)] = np.nan
                x = mx.array(xn)
            cases.append(x.astype(mx.bfloat16))
        ok = True
        for x in cases:
            got = _topk_mask(x, k)
            for j in range(x.shape[0]):
                ref = _su._apply_top_k(x[j:j + 1], k)
                ok = ok and mx.array_equal(got[j:j + 1].view(mx.uint16), ref.view(mx.uint16)).item()
        return bool(ok)
    except Exception:
        return False


_LAYOUT8 = {1: (4, 1, 1), 2: (4, 2, 2), 3: (4, 4, 3), 4: (4, 4, 4), 5: (4, 1, 5), 6: (4, 1, 6), 7: (1, 2, 7),
            8: (1, 2, 8), 9: (4, 4, 9), 10: (4, 1, 10), 11: (4, 1, 11), 12: (4, 4, 12), 13: (4, 1, 13),
            14: (4, 4, 14), 15: (4, 1, 15), 16: (4, 4, 16)}


def _layout(N, R, bits):
    """(RPS, NSG, XC) for N outputs and R rows: speed only (measured on this machine); any layout gives
    the same bits."""
    if N % 8:
        return 1, 1, R
    if bits == 8:
        # the 8-bit tied embedding / lm_head (128000 x 2048, larger than the caches): all rows in one
        # threadgroup column (XC = R) so the weights stream from memory once (cold-cache sweep, lsweep8.py)
        return _LAYOUT8.get(R, (4, 1, R))
    if N < 1024:
        return 2, 2, min(R, 4)
    return 2, 4 if R > 2 else 2, (R if R <= 6 else 4)


def _qlin(mod, x):
    """x (1, R, K) -> (1, R, N); row r is bit-identical to mod(x[:, r:r+1]) (the M = 1 qmv_fast)."""
    R, K = x.shape[1], x.shape[2]
    w = mod["weight"]
    N = w.shape[0]
    rps, nsg, xc = _layout(N, R, mod.bits)
    y = _qmv_kernel(inputs=[w, mod["scales"], mod["biases"], x.reshape(R, K)],
                    template=[("R", R), ("K", K), ("N", N), ("BITS", mod.bits), ("RPS", rps), ("NSG", nsg),
                              ("XC", xc)],
                    grid=(32 * nsg, N // (rps * nsg), (R + xc - 1) // xc), threadgroup=(32 * nsg, 1, 1),
                    output_shapes=[(R, N)], output_dtypes=[mx.bfloat16])[0]
    return y.reshape(1, R, N)


def _qlin_ok(mod):
    """Modules whose M = 1 call is the 4/8-bit, group-32, affine qmv_fast this kernel copies."""
    return (isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)) and mod.bits in (4, 8)
            and mod.group_size == 32 and getattr(mod, "mode", "affine") == "affine"
            and "bias" not in mod and "biases" in mod and mod["weight"].dtype == mx.uint32
            and mod["scales"].dtype == mx.bfloat16 and mod["biases"].dtype == mx.bfloat16
            and (mod["weight"].shape[1] * 32 // mod.bits) % 512 == 0 and mod["weight"].shape[0] % 8 == 0)


def _spec_modules(lm):
    m = lm.model
    mods = [m.embed_tokens]
    for layer in m.layers:
        if layer.is_attention_layer:
            a = layer.self_attn
            mods += [a.q_proj, a.k_proj, a.v_proj, a.o_proj, a.gate_proj]
        else:
            mods += [layer.conv.in_proj, layer.conv.out_proj]
        f = layer.feed_forward
        mods += [f.w1, f.w2, f.w3]
    return mods


class _RopeTable:
    """RotaryEmbedding.__call__'s cos/sin for positions start..start+n-1, built once per call for the
    decode (each step otherwise rebuilds them from scratch: ~8 small kernels per rope call, 22 calls per
    token). The table is built with the very expressions RotaryEmbedding.__call__ uses -- positions =
    arange + start (int32, the same integers as arange(L) + offset), inv_freq, the float32 angles, cos/sin,
    the cast to the activations' dtype -- all elementwise per position, so row i holds exactly what the
    module computes for position start + i. apply() then does the module's own last two lines."""

    def __init__(self, start, n):
        self.start, self.n, self.tabs = start, n, {}

    def apply(self, rope, x, offset):
        L = x.shape[-2]
        i = offset - self.start if isinstance(offset, int) else -1
        if type(rope) is not _l3.RotaryEmbedding or i < 0 or i + L > self.n:
            return rope(x, offset)
        key = (rope.base, rope.angles, rope.dim, x.dtype)
        if key not in self.tabs:
            positions = mx.arange(self.n) + self.start
            inv_freq = rope.base ** (-mx.arange(rope.angles, dtype=mx.float32) * 2 / rope.dim)
            inv_freq = mx.pad(inv_freq, [(0, rope.dim // 2 - rope.angles)])
            angles = positions[..., None].astype(mx.float32) * inv_freq
            angles = mx.concatenate([angles, angles], axis=-1)
            self.tabs[key] = (mx.cos(angles).astype(x.dtype), mx.sin(angles).astype(x.dtype))
        c, sn = self.tabs[key]
        cos, sin = c[i:i + L], sn[i:i + L]
        a, b = mx.split(x, 2, axis=-1)
        return x * cos + mx.concatenate([-b, a], axis=-1) * sin


def _rope(tab, rope, x, offset):
    return rope(x, offset) if tab is None else tab.apply(rope, x, offset)


def _step_ok(lm):
    """The model is the one _lm_step copies (sandwich norms, tied embeddings)."""
    m = lm.model
    return (type(m) is _l3.Lfm3Model and type(lm) is _l3.LanguageModel and lm.config.tie_word_embeddings
            and all(type(l) is _l3.DecoderLayer and l.use_sandwich_norm for l in m.layers)
            and all(type(l.self_attn) is _l3.Attention for l in m.layers if l.is_attention_layer))


def _lm_step(lm, cache, y, tab):
    """lm(y, cache=cache).logits for one token: LanguageModel / Lfm3Model / DecoderLayer / Attention
    __call__ as written (same modules, same mask functions, same cache update, same order of ops), with
    rope's cos/sin read from tab. Conv layers run their own DecoderLayer.__call__."""
    model = lm.model
    h = model.embed_tokens(y)
    for layer, c in zip(model.layers, cache):
        if not layer.is_attention_layer:
            h = layer(h, _l3.create_ssm_mask(h, c), c, None)
            continue
        window = model.config.sliding_window if layer.layer_type == "sliding_attention" else None
        mask = _l3.create_attention_mask(h, c, window_size=window)
        at = layer.self_attn
        x = layer.operator_norm(h)
        B, L, _ = x.shape
        q = at.q_norm(at.q_proj(x).reshape(B, L, at.n_heads, at.head_dim))
        k = at.k_norm(at.k_proj(x).reshape(B, L, at.n_kv_heads, at.head_dim))
        v = at.v_proj(x).reshape(B, L, at.n_kv_heads, at.head_dim).transpose(0, 2, 1, 3)
        off = c.offset
        q = tab.apply(at.rope, q.transpose(0, 2, 1, 3), off)
        k = tab.apply(at.rope, k.transpose(0, 2, 1, 3), off)
        k, v = c.update_and_fetch(k, v)
        o = _l3.scaled_dot_product_attention(q, k, v, cache=c, scale=at.scale, mask=mask)
        o = o.transpose(0, 2, 1, 3)
        o = o * mx.sigmoid(at.gate_proj(x))[..., None]
        o = at.o_proj(o.reshape(B, L, -1))
        h = h + layer.post_operator_norm(o)
        h = h + layer.post_ffn_norm(layer.feed_forward(layer.ffn_norm(h)))
    return model.embed_tokens.as_linear(model.embedding_norm(h))


def _verify(lm, cache, toks, tab=None):
    """Run tokens toks[0..R-1] (positions offset..offset+R-1) through the language model in one pass.
    Returns logits (1, R, V), row j bit-identical to the single-token pass for toks[j] after toks[:j],
    and the per-layer rows to commit. The caches are not changed."""
    model = lm.model
    R = len(toks)
    h = model.embed_tokens(mx.array(toks)[None])
    pending = []
    for layer, c in zip(model.layers, cache):
        hn = layer.operator_norm(h)
        if layer.is_attention_layer:
            at = layer.self_attn
            q = at.q_norm(_qlin(at.q_proj, hn).reshape(1, R, at.n_heads, at.head_dim))
            k = at.k_norm(_qlin(at.k_proj, hn).reshape(1, R, at.n_kv_heads, at.head_dim))
            v = _qlin(at.v_proj, hn).reshape(1, R, at.n_kv_heads, at.head_dim).transpose(0, 2, 1, 3)
            off = c.offset
            q = _rope(tab, at.rope, q.transpose(0, 2, 1, 3), off)     # row j at position off + j
            k = _rope(tab, at.rope, k.transpose(0, 2, 1, 3), off)
            if layer.layer_type == "full_attention":
                # the keys the original's KVCache returns at row j are these, cut at off + j + 1
                if type(c) is _cache.KVCache and c.keys is not None and off + R <= c.keys.shape[2]:
                    # room in the buffer: write the R rows where KVCache.update_and_fetch puts them
                    # (rows off..off+R-1) instead of concatenating the whole cache every pass. Rows the
                    # pass does not keep are set back to zeros by _commit (a KVCache's rows at and past
                    # its offset are always zeros: it only ever appends into zero-filled steps).
                    c.keys[..., off:off + R, :] = k
                    c.values[..., off:off + R, :] = v
                    keys, vals = c.keys, c.values
                    pending.append((k, v, True))
                else:
                    keys = mx.concatenate([c.keys[..., :off, :], k], axis=2)
                    vals = mx.concatenate([c.values[..., :off, :], v], axis=2)
                    pending.append((k, v, False))
                outs = []
                for j0 in range(0, R, _QCHUNK):     # <= 8 query rows per call: the vector kernel
                    j1 = min(R, j0 + _QCHUNK)
                    if j1 - j0 > 1 and (off + j1 > _SDPA_CHECKED
                                        or any(off + j0 + 1 <= s <= off + j1 for s in _SDPA_SWITCH)):
                        outs += [mx.fast.scaled_dot_product_attention(
                            q[:, :, j:j + 1], keys[:, :, :off + j + 1], vals[:, :, :off + j + 1],
                            scale=at.scale, mask=None) for j in range(j0, j1)]
                    else:   # rows j0..j1-1 are the last queries of keys[:off + j1]: causal aligns them
                        outs.append(mx.fast.scaled_dot_product_attention(
                            q[:, :, j0:j1], keys[:, :, :off + j1], vals[:, :, :off + j1], scale=at.scale,
                            mask="causal" if j1 - j0 > 1 else None))
                o = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)
            else:
                pending.append((k, v, False))
                sh = _copy.copy(c)          # shadow: the real cache's arrays are not written
                sh.keys = c.keys[...]
                sh.values = c.values[...]
                outs = []
                for j in range(R):
                    kk, vv = sh.update_and_fetch(k[:, :, j:j + 1], v[:, :, j:j + 1])
                    outs.append(mx.fast.scaled_dot_product_attention(q[:, :, j:j + 1], kk, vv,
                                                                     scale=at.scale, mask=None))
                o = outs[0] if R == 1 else mx.concatenate(outs, axis=2)
            o = o.transpose(0, 2, 1, 3)
            o = o * mx.sigmoid(_qlin(at.gate_proj, hn))[..., None]
            o = _qlin(at.o_proj, o.reshape(1, R, -1))
        else:
            cv = layer.conv
            b, cc, x = mx.split(_qlin(cv.in_proj, hn), 3, axis=-1)
            bx = b * x
            pending.append(bx)
            full = mx.concatenate([c[0], bx], axis=1)
            n = cv.L_cache
            win = mx.stack([full[0, j:j + n] for j in range(R)], axis=0)   # (R, 7, C): row j's window
            o = _qlin(cv.out_proj, cc * cv.conv(win).reshape(1, R, -1))
        h = h + layer.post_operator_norm(o)
        f = layer.feed_forward
        hn = layer.ffn_norm(h)
        h = h + layer.post_ffn_norm(_qlin(f.w2, _swiglu(_qlin(f.w1, hn), _qlin(f.w3, hn))))
    h = model.embedding_norm(h)
    return _qlin(model.embed_tokens, h), pending


def _commit(lm, cache, pending, n):
    """Append the first n rows exactly as n single-token passes do (same update paths, one row each)."""
    for layer, c, p in zip(lm.model.layers, cache, pending):
        if layer.is_attention_layer:
            k, v, inplace = p
            for j in range(n):
                c.update_and_fetch(k[:, :, j:j + 1], v[:, :, j:j + 1])
            R = k.shape[2]
            if inplace and n < R:
                # _verify wrote rows up to old offset + R - 1 into the buffer: the ones past the kept n
                # go back to the zeros they were (no growth happened: the R rows fitted)
                o = c.offset
                c.keys[..., o:o + R - n, :] = mx.zeros_like(k[:, :, :R - n])
                c.values[..., o:o + R - n, :] = mx.zeros_like(v[:, :, :R - n])
        else:
            keep = layer.conv.L_cache - 1
            st = c[0]
            for j in range(n):
                st = mx.concatenate([st, p[:, j:j + 1]], axis=1)[:, -keep:, :]
            c[0] = st


class _History:
    """The token ids so far (prompt + generated), in a growing numpy buffer, for drafting."""

    def __init__(self, ids):
        self.buf = np.zeros(len(ids) + 2048, np.int64)
        self.buf[:len(ids)] = ids
        self.n = len(ids)

    def extend(self, toks):
        if self.n + len(toks) > len(self.buf):
            self.buf = np.concatenate([self.buf, np.zeros(len(self.buf), np.int64)])
        self.buf[self.n:self.n + len(toks)] = toks
        self.n += len(toks)


def _draft(hist, k, vocab, ns=(3, 2)):
    """(tokens, m): up to k tokens that followed the latest earlier occurrence of the last 3 (else 2)
    tokens, and how many tokens of context that occurrence matches (m; 0 when there is none)."""
    if k <= 0 or hist.n < 4:
        return [], 0
    arr = hist.buf[:hist.n]
    L = len(arr)
    for n in ns:
        pat = arr[L - n:]
        cand = np.flatnonzero(arr[:L - n] == pat[0])
        for i in range(1, n):
            cand = cand[arr[cand + i] == pat[i]]
        if len(cand):
            # the occurrence with the longest matching context (up to 64 tokens back; latest on ties)
            best, best_len = int(cand[-1]), -1
            for c0 in cand[-32:][::-1]:
                c0 = int(c0)
                m = n
                while m < 64 and c0 - (m - n) - 1 >= 0 and arr[c0 - (m - n) - 1] == arr[L - m - 1]:
                    m += 1
                if m > best_len:
                    best, best_len = c0, m
            s = best + n
            d = arr[s:s + k].tolist()
            out = []
            for t in d:
                if not 0 <= t < vocab:
                    break
                out.append(t)
            return out, best_len
    return [], 0


def _spec_decode(lm, cache, prompt_ids, y, logprobs, tokens, processors, sampler, max_tokens, is_stop,
                 fast=None):
    """generate_step's decode loop, several tokens per pass. Invariant kept from the original: a token
    is fed to the model (its rows are in the caches) before it is yielded, and nothing else is fed."""
    vocab = lm.model.embed_tokens["weight"].shape[0]
    # decode positions: from the prompt's length on (the prompt's last token ran in the first step)
    tab = _RopeTable(len(prompt_ids), min(max_tokens, 4096) + _KMAX + 2)   # (later positions: the module's own rope)
    step = _lm_step if _step_ok(lm) else (lambda lm_, cache_, y_, tab_: lm_(y_, cache=cache_).logits)

    def single(y_arr):
        """exactly the original's step (generate_step's _step after its first call), feeding y_arr"""
        nonlocal tokens
        with mx.stream(generation_stream):
            tokens = mx.concat([tokens, y_arr.flatten()])
            lg = step(lm, cache, y_arr.reshape(1, 1), tab)[:, -1, :]
            for proc in processors:
                lg = proc(tokens, lg)
            nlp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            ny = next(_sample_rows(fast, [nlp], sampler))
            nlp = nlp.squeeze(0)
        mx.async_eval(ny, nlp)
        return ny, nlp

    y_arr, lp = y, logprobs
    hist = _History(prompt_ids)
    n = 0
    p = 0.6       # running estimate of the drafts' acceptance rate (decides only how many to feed)
    guess = None  # a draft's first token that was not fed: compared with the real token, to update p
    m = 0         # context match length of the last draft
    while n < max_tokens:
        queued = None
        if p <= _P_SINGLE and m < _M_SURE:
            # no draft would be fed: queue the step that feeds y before y is read, as the original's loop
            # does (it builds step n + 1 from the lazy token n)
            queued = single(y_arr)
        y_tok = int(y_arr.item())
        hist.extend([y_tok])
        if guess is not None:
            p = 0.85 * p + (0.15 if y_tok == guess else 0.0)
            guess = None
        room = max_tokens - n
        full, m = ([], 0) if is_stop(y_tok) else _draft(hist, min(room - 1, _KMAX), vocab)
        # a draft whose occurrence matches a long context (the reply is repeating earlier text) is
        # accepted far more often than the running rate says (measured: >= 16 tokens -> ~93%, >= 32 -> ~100%)
        p_use = max(p, 0.97 if m >= 2 * _M_SURE else 0.92) if m >= _M_SURE else p
        draft = [] if queued is not None else full[:_choose_k(p_use, len(full))]
        uni = False
        if not full and queued is None and not is_stop(y_tok) and room > 1:
            # no 3/2-token match: draft the one token that followed the latest earlier occurrence of
            # y_tok alone. Such drafts are accepted ~21% of the time (measured offline), enough to pay
            # for a 2-row pass over a single step; they get that fixed rate and leave p alone. Speed only:
            # a draft token is kept only if it equals the original's own sample (as for every draft).
            draft = _draft(hist, 1, vocab, ns=(1,))[0][:_choose_k(_P_UNI, 1)]
            uni = bool(draft)
        if not draft:
            guess = full[0] if full else None
            if queued is None:
                queued = single(y_arr)
            yield y_tok, lp
            n += 1
            y_arr, lp = queued
            continue
        feed = [y_tok] + draft
        with mx.stream(generation_stream):
            logits, pending = _verify(lm, cache, feed, tab)
            rows, keys, ctxs = [], [], []
            ctx = tokens
            for j in range(len(feed)):
                # the original's _step for row j: its token context, processors, logsumexp, sampler
                ctx = mx.concat([ctx, mx.array([feed[j]], mx.uint32)])
                lg = logits[:, j, :]
                for proc in processors:
                    lg = proc(ctx, lg)
                rows.append(lg - mx.logsumexp(lg, axis=-1, keepdims=True))
                ctxs.append(ctx)
            samples = []
            for s in _sample_rows(fast, rows, sampler):    # draws in row order (lazy: s is a graph node)
                samples.append(s)
                keys.append(mx.random.state[0])   # the random state after this row's sample
            lps = [r.squeeze(0) for r in rows]
            mx.eval(samples, keys)
        vals = [int(s.item()) for s in samples]
        a = 0   # accepted drafts: they equal the original's samples (a stop token is never fed early)
        while a < len(draft) and vals[a] == draft[a] and not is_stop(vals[a]):
            a += 1
        if not uni:
            for _ in range(a):
                p = 0.85 * p + 0.15
            if a < len(draft):
                p = 0.85 * p
        _commit(lm, cache, pending, a + 1)
        # rows after a were sampled from contexts the original never reaches: undo their random draws by
        # setting the global key back to its value after row a's draw (seed(s) sets the key to
        # [s >> 32, s & 0xffffffff])
        kv = np.array(keys[a]).astype(np.uint64)
        mx.random.seed(int(kv[0]) << 32 | int(kv[1]))
        tokens = ctxs[a]
        yield y_tok, lp
        n += 1
        for j in range(a):
            yield draft[j], lps[j]
            n += 1
        hist.extend(draft[:a])
        y_arr, lp = samples[a], lps[a]
        # (the commit stays lazy: it is evaluated with the next pass, which reads these caches)


def _spec_probe(model):
    """setup(): check on this machine, with the model's weights, that the R-row pieces are exact."""
    try:
        lm = model.language_model
        if getattr(lm.config, "model_type", None) != "lfm3":
            return False
        mods = _spec_modules(lm)
        if not all(_qlin_ok(m) for m in mods):
            return False
        key = iter(mx.random.split(mx.random.key(4321), 256))   # local keys: global state untouched
        seen = set()
        ok = True
        for m in mods:
            shp = (tuple(m["weight"].shape), m.bits)
            if shp in seen:
                continue
            seen.add(shp)
            kdim = m["weight"].shape[1] * 32 // m.bits
            x = mx.random.normal((1, _KMAX + 1, kdim), key=next(key)).astype(mx.bfloat16)
            lin = m.as_linear if isinstance(m, nn.QuantizedEmbedding) else m
            ref = mx.concatenate([lin(x[:, j:j + 1]) for j in range(_KMAX + 1)], axis=1)
            for r in range(1, _KMAX + 2):
                ok = ok and mx.array_equal(_qlin(m, x[:, :r]), ref[:, :r]).item()
        # attention: batched causal rows == single-query rows away from the switch; per-row at it
        kv = mx.random.normal((1, 4, 4200, 128), key=next(key)).astype(mx.bfloat16)
        q = mx.random.normal((1, 16, _QCHUNK, 128), key=next(key)).astype(mx.bfloat16)
        for off in (300, 1500, 4096 + 7, 4000):
            R = _QCHUNK
            if any(off + 1 <= s <= off + R for s in _SDPA_SWITCH):
                continue
            o = mx.fast.scaled_dot_product_attention(q, kv[:, :, :off + R], kv[:, :, :off + R],
                                                     scale=0.088, mask="causal")
            for j in range(R):
                r1 = mx.fast.scaled_dot_product_attention(q[:, :, j:j + 1], kv[:, :, :off + j + 1],
                                                          kv[:, :, :off + j + 1], scale=0.088, mask=None)
                ok = ok and mx.array_equal(o[:, :, j:j + 1], r1).item()
        # the whole pass against single-token passes, on a short random context
        ok = ok and _spec_probe_pass(lm, next(key))
        return bool(ok)
    except Exception:
        return False


def _spec_probe_pass(lm, key):
    def fresh(plen):
        cache = _cache.make_prompt_cache(lm, max_kv_size=None)
        ids = mx.random.randint(100, 30000, (1, plen), key=key)
        lm(ids, cache=cache)
        lm(ids[:, :1], cache=cache)     # one decode step (normalizes the rotating buffers)
        mx.eval([c.state for c in cache])
        return cache

    ok = _step_ok(lm)
    # the one-token step with the rope table: logits and caches equal to lm()'s, step after step
    ca, cb = fresh(400), fresh(400)
    tab = _RopeTable(401, 40)
    for t in (11, 1008, 2005, 3002, 77):
        ra = lm(mx.array([[t]]), cache=ca).logits
        rb = _lm_step(lm, cb, mx.array([[t]]), tab)
        ok = ok and mx.array_equal(ra, rb).item()
    ok = ok and _same_caches(ca, cb)
    for R in sorted({2, 5, _QCHUNK + 1, _KMAX + 1}):    # one and two attention chunks, odd sizes
        toks = [11 + 997 * i for i in range(R)]
        ca, cb = fresh(400), fresh(400)
        ref = []
        for t in toks:
            ref.append(lm(mx.array([[t]]), cache=ca).logits[:, -1, :])
        logits, pending = _verify(lm, cb, toks, _RopeTable(401, 40))
        ok = ok and all(mx.array_equal(logits[:, j, :], ref[j]).item() for j in range(R))
        _commit(lm, cb, pending, R)
        ok = ok and _same_caches(ca, cb)
        # a pass that keeps only 2 of its rows leaves the caches of 2 single steps (zeros after them)
        ca, cb = fresh(400), fresh(400)
        for t in toks[:2]:
            lm(mx.array([[t]]), cache=ca)
        _, pending = _verify(lm, cb, toks, _RopeTable(401, 40))
        _commit(lm, cb, pending, 2)
        ok = ok and _same_caches(ca, cb)
    return ok


def _same_caches(ca, cb):
    ok = True
    for x, y in zip(ca, cb):
        if isinstance(x, _cache.ArraysCache):
            ok = ok and mx.array_equal(x[0], y[0]).item()
        else:
            ok = ok and x.offset == y.offset and getattr(x, "_idx", 0) == getattr(y, "_idx", 0)
            ok = ok and x.keys.shape == y.keys.shape and mx.array_equal(x.keys, y.keys).item()
            ok = ok and mx.array_equal(x.values, y.values).item()
    return ok
