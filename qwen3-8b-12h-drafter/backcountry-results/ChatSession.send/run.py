# target: /Users/ec2-user/long/qwen3/chat.py:ChatSession.send
# written as: d2aa4003afb1749d
"""ChatSession.send with exact speculative decoding.

What the original does per reply (mlx_lm.stream_generate -> generate_step):
prefill the new prompt tokens in chunks of 2048, then one model call per
token; each token is drawn by the sampler from that call's logits row with the
next key of MLX's global key sequence (mx.random). The step for the last
returned token is always queued before the consumer stops, so when the call
returns, the cache holds every returned token and the key sequence has moved
one key past the last returned token.

This version produces the same tokens from the same logits rows, but reads
several tokens per model call:

* A small drafter (Qwen3-0.6B, same tokenizer, from the local HF cache,
  loaded for the call and dropped at its end) guesses the next tokens. It
  draws each guess with the very key the original sampler will use at that
  position (keys are computed ahead from the current key; mx.random.split is
  exactly what the global sequence does), so it tends to pick the same token.
* The main model then reads [last token, guesses...] in one call whose every
  row is computed with one-row arithmetic: the quantized projections run a
  Metal kernel that is MLX's own one-row qmv_fast loop applied per row (so
  row r equals the stock one-token call bit for bit), the attention is
  MLX's sdpa with a causal mask, which for <= 8 query rows runs its vector
  kernel per query row exactly as a one-token call (checked bit-equal; rows
  on both sides of MLX's kernel switch at 4096 keys are read one by one), and
  norms / rope / swiglu are row-wise.
* Each row is sampled with the original sampler chain and that position's key;
  guesses are accepted while they equal the sampled token. The first sampled
  token that differs from the guess (or the one after all guesses) is the
  original's token too. Rejected positions are trimmed from the cache.
* Only the tokens the original produces are produced, each from a row
  bit-identical to the original's, with the original's key; the global key
  sequence is advanced by exactly the number of keys the original takes.
* mlx_lm's KVCache.state is its whole buffer (capacity included), so the
  buffer is kept exactly as the original's: a multi-row write never crosses
  the allocated capacity (growth happens only in a one-token call at
  offset == capacity, which allocates as the original's), and entries a
  rejected guess left past the final offset are restored from a copy taken
  before decoding.
"""
chose = globals().get("chose") or (lambda logits: logits)   # hands each token's scores to a backcountry job's checks; in your app it does nothing

import struct
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import generation_stream, wired_limit
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p
from mlx_lm.tokenizer_utils import TokenizerWrapper

DRAFT_REPO = "mlx-community/Qwen3-0.6B-4bit"
import os
NUM_DRAFT = int(os.environ.get("ND", "2"))
DRAFT_WINDOW = int(os.environ.get("DW", "256"))
DRAFT_CAP = int(os.environ.get("DC", "0"))
DRAFT_TEMP_FACTOR = float(os.environ.get("DTEMP", "0.35"))
STATS = {}    # drafter reads at most this many prompt tokens
FAST_FILTER = int(os.environ.get("FF", "1"))
DRAFT_FAST = int(os.environ.get("DF", "1"))

# ---------------------------------------------------------------------------
# Row-exact quantized projection.
# MLX's affine_qmv_fast (quantized.h, qmv_fast_impl) for 4-bit, group 64, with
# K a multiple of 512: a threadgroup of 2 simdgroups computes 8 outputs, each
# lane covers 16 inputs of every 512-input block, accumulates
# result += scale * qdot + sum * bias block by block, and simd_sum reduces.
# The kernel below is that loop, statement for statement (load_vector and qdot
# for bits == 4 inlined), with the input row taken from the grid's x index:
# every row gets exactly the arithmetic the stock one-row call gives it.
# ---------------------------------------------------------------------------
_QMV_SOURCE = r"""
  constexpr int VPT = 16;
  constexpr int BLOCK = VPT * 32;
  constexpr int GS = 64;
  constexpr int SSTEP = GS / VPT;
  const int K = K_SIZE;
  const int N = N_SIZE;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int row = int(threadgroup_position_in_grid.x);
  const int out_row = int(threadgroup_position_in_grid.y) * 8 + int(simd_gid) * 4;
  if (out_row >= N) return;
  const int in_g = K / GS;
  const device uint8_t* ws = (const device uint8_t*)w + out_row * (K / 2) + simd_lid * 8;
  const device T* sc = scales + out_row * in_g + simd_lid / SSTEP;
  const device T* bi = biases + out_row * in_g + simd_lid / SSTEP;
  const device T* xp = x + row * K + simd_lid * VPT;

  float result[4] = {0, 0, 0, 0};
  float xt[VPT];
  for (int k = 0; k < K; k += BLOCK) {
    float sum = 0;
    for (int i = 0; i < VPT; i += 4) {
      sum += float(xp[i]) + float(xp[i + 1]) + float(xp[i + 2]) + float(xp[i + 3]);
      xt[i] = xp[i];
      xt[i + 1] = xp[i + 1] / 16.0f;
      xt[i + 2] = xp[i + 2] / 256.0f;
      xt[i + 3] = xp[i + 3] / 4096.0f;
    }
    for (int o = 0; o < 4; o++) {
      const device uint16_t* wl = (const device uint16_t*)(ws + o * (K / 2));
      float s = sc[o * in_g];
      float b = bi[o * in_g];
      float accum = 0;
      for (int i = 0; i < VPT / 4; i++) {
        accum += (xt[4 * i] * (wl[i] & 0x000f) + xt[4 * i + 1] * (wl[i] & 0x00f0) +
                  xt[4 * i + 2] * (wl[i] & 0x0f00) + xt[4 * i + 3] * (wl[i] & 0xf000));
      }
      result[o] += s * accum + sum * b;
    }
    ws += BLOCK / 2;
    sc += BLOCK / GS;
    bi += BLOCK / GS;
    xp += BLOCK;
  }
  for (int o = 0; o < 4; o++) {
    float v = simd_sum(result[o]);
    if (simd_lid == 0 && out_row + o < N) {
      y[row * N + out_row + o] = static_cast<T>(v);
    }
  }
"""

# Several rows per thread, weights decoded once per block and output and
# applied to every row. Same per-lane, per-block arithmetic as above, with two
# exact rewrites: (x / 16^j) * (nibble * 16^j) == x * nibble exactly (scaling
# by a power of two is exact), so x is used unscaled with the plain nibble,
# and the nibble is held as a half (integers 0..15 are exact in half). Which
# simdgroup computes which output does not change any output's arithmetic.
_QMV_ROWS_SOURCE = r"""
  constexpr int VPT = 16;
  constexpr int BLOCK = VPT * 32;
  constexpr int GS = 64;
  constexpr int SSTEP = GS / VPT;
  constexpr int RPS = 4;
  const int K = K_SIZE;
  const int N = N_SIZE;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int out_row = int(threadgroup_position_in_grid.y) * (2 * RPS) + int(simd_gid) * RPS;
  if (out_row >= N) return;
  const int in_g = K / GS;
  const device uint8_t* ws = (const device uint8_t*)w + out_row * (K / 2) + simd_lid * 8;
  const device T* sc = scales + out_row * in_g + simd_lid / SSTEP;
  const device T* bi = biases + out_row * in_g + simd_lid / SSTEP;
  const device T* xp = x + simd_lid * VPT;
  float result[ROWS][RPS];
  for (int r = 0; r < ROWS; r++) for (int o = 0; o < RPS; o++) result[r][o] = 0;
  for (int k = 0; k < K; k += BLOCK) {
    T xt[ROWS][VPT];
    float sums[ROWS];
    for (int r = 0; r < ROWS; r++) {
      const device T* xr = xp + r * K + k;
      float sum = 0;
      for (int i = 0; i < VPT; i += 4) {
        sum += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
        xt[r][i] = xr[i];
        xt[r][i + 1] = xr[i + 1];
        xt[r][i + 2] = xr[i + 2];
        xt[r][i + 3] = xr[i + 3];
      }
      sums[r] = sum;
    }
    for (int o = 0; o < RPS; o++) {
      if (out_row + o >= N) break;
      const device uint16_t* wl = (const device uint16_t*)(ws + o * (K / 2));
      half wq[VPT];
      for (int i = 0; i < VPT / 4; i++) {
        uint16_t q = wl[i];
        wq[4 * i] = half(q & 0xf);
        wq[4 * i + 1] = half((q >> 4) & 0xf);
        wq[4 * i + 2] = half((q >> 8) & 0xf);
        wq[4 * i + 3] = half(q >> 12);
      }
      float s = sc[o * in_g];
      float b = bi[o * in_g];
      for (int r = 0; r < ROWS; r++) {
        float accum = 0;
        for (int i = 0; i < VPT / 4; i++) {
          accum += (float(xt[r][4 * i]) * float(wq[4 * i]) + float(xt[r][4 * i + 1]) * float(wq[4 * i + 1]) +
                    float(xt[r][4 * i + 2]) * float(wq[4 * i + 2]) + float(xt[r][4 * i + 3]) * float(wq[4 * i + 3]));
        }
        result[r][o] += s * accum + sums[r] * b;
      }
    }
    ws += BLOCK / 2;
    sc += BLOCK / GS;
    bi += BLOCK / GS;
  }
  for (int r = 0; r < ROWS; r++) {
    for (int o = 0; o < RPS; o++) {
      float v = simd_sum(result[r][o]);
      if (simd_lid == 0 && out_row + o < N) {
        y[r * N + out_row + o] = static_cast<T>(v);
      }
    }
  }
"""

_KERNELS = {}


def _kernel(name, source):
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.metal_kernel(
            name=name, input_names=["x", "w", "scales", "biases"],
            output_names=["y"], header="using namespace metal;\n", source=source)
    return _KERNELS[name]


# The rows kernel over several matrices that read the same x (q/k/v, gate/up)
# in one launch: threadgroup y picks the matrix and its 8 outputs, then runs
# the rows kernel's statements unchanged for them, so every output is the one
# the rows kernel (and the one-row call) gives. One launch instead of three
# keeps the small k/v projections from running with too few threadgroups
# (q/k/v for 3 rows, 36 layers: 6.3 -> 5.5 ms; scratch/t48.py checks every
# output bit-equal).
_QMV_HEAD = """  const int N = N_SIZE;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int out_row = int(threadgroup_position_in_grid.y) * (2 * RPS) + int(simd_gid) * RPS;
  if (out_row >= N) return;
"""


def _multi_source(nm):
    sel = ["  const uint simd_gid = simdgroup_index_in_threadgroup;",
           "  const uint simd_lid = thread_index_in_simdgroup;",
           "  int gr = int(threadgroup_position_in_grid.y) * (2 * RPS) + int(simd_gid) * RPS;",
           "  const device uint32_t* w = w0; const device T* scales = s0; const device T* biases = b0;",
           "  device T* y = y0; int N = N0;"]
    for i in range(1, nm):
        sel += ["  if (gr >= N) {",
                "    gr -= N; w = w%d; scales = s%d; biases = b%d; y = y%d; N = N%d;" % (i, i, i, i, i),
                "  }"]
    sel += ["  const int out_row = gr;", "  if (out_row >= N) return;", ""]
    assert _QMV_HEAD in _QMV_ROWS_SOURCE
    return _QMV_ROWS_SOURCE.replace(_QMV_HEAD, "\n".join(sel))


def _qlin_multi(lins, x):
    """[lin(x) for lin in lins], every row with one-row arithmetic."""
    B, L, D = x.shape
    ns_ = [lin.weight.shape[0] for lin in lins]
    if L not in (3, 4) or any(n % 8 for n in ns_):
        return [_qlin(lin, x) for lin in lins]
    nm = len(lins)
    name = "row_exact_qmv_rows_multi%d" % nm
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.metal_kernel(
            name=name, input_names=["x"] + sum([["w%d" % i, "s%d" % i, "b%d" % i] for i in range(nm)], []),
            output_names=["y%d" % i for i in range(nm)], header="using namespace metal;\n",
            source=_multi_source(nm))
    ys = _KERNELS[name](
        inputs=[x.reshape(L, D)] + sum([[lin.weight, lin.scales, lin.biases] for lin in lins], []),
        template=[("T", x.dtype), ("K_SIZE", D), ("ROWS", L)] + [("N%d" % i, n) for i, n in enumerate(ns_)],
        grid=(64, sum(ns_) // 8, 1), threadgroup=(64, 1, 1),
        output_shapes=[(L, n) for n in ns_], output_dtypes=[x.dtype] * nm)
    return [y.reshape(B, L, n) for y, n in zip(ys, ns_)]


def _qlin(lin, x):
    """lin(x) for x [1, L, K]; for L > 1 every row with one-row arithmetic."""
    B, L, D = x.shape
    if L == 1:
        return lin(x)
    n = lin.weight.shape[0]
    x2 = x.reshape(L, D)
    if L in (3, 4):
        y = _kernel("row_exact_qmv_rows_4b_g64", _QMV_ROWS_SOURCE)(
            inputs=[x2, lin.weight, lin.scales, lin.biases],
            template=[("T", x.dtype), ("K_SIZE", D), ("N_SIZE", n), ("ROWS", L)],
            grid=(64, (n + 7) // 8, 1), threadgroup=(64, 1, 1),
            output_shapes=[(L, n)], output_dtypes=[x.dtype])[0]
    else:
        y = _kernel("row_exact_qmv_fast_4b_g64", _QMV_SOURCE)(
            inputs=[x2, lin.weight, lin.scales, lin.biases],
            template=[("T", x.dtype), ("K_SIZE", D), ("N_SIZE", n)],
            grid=(L * 32, 2 * ((n + 7) // 8), 1), threadgroup=(32, 2, 1),
            output_shapes=[(L, n)], output_dtypes=[x.dtype])[0]
    return y.reshape(B, L, n)


def _supported(model):
    """The layout the kernel reproduces: every projection affine 4-bit, group
    64, no bias, bf16/fp16 scales, K a multiple of 512; untied output head."""
    try:
        lins = [model.lm_head]
        for layer in model.model.layers:
            a, m = layer.self_attn, layer.mlp
            lins += [a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj]
        for lin in lins:
            if (type(lin).__name__ != "QuantizedLinear" or lin.bits != 4 or lin.group_size != 64
                    or getattr(lin, "mode", "affine") != "affine" or "bias" in lin
                    or lin.biases is None or lin.scales.dtype not in (mx.bfloat16, mx.float16)
                    or (lin.scales.shape[-1] * 64) % 512 != 0):
                return False
        return not model.args.tie_word_embeddings
    except Exception:
        return False


# MLX picks its one-query attention kernel by key length: the one-token call
# for a key length below 4096 and the one at or above 4096 differ. A causal
# call over L query rows picks by its full key length and then runs each row as
# the one-token call of that kernel would (checked bit-equal per row for every
# key length up to 34000 and L = 2..8, except across this switch). A block
# whose rows' key lengths fall on both sides of it reads each row separately,
# as the one-token calls do.
_SDPA_SWITCH = 4096
# below this many keys the stock call is cheaper than the shared kernel below
SHARED_MIN = int(os.environ.get("SMIN", "512"))


def _attention(q, k, v, scale, mask, c=None, params=None):
    """Attention of L query rows [1, H, L, D]; returns [1, L, H * D]."""
    B, H, L, D = q.shape
    n = k.shape[2]
    if (L > 1 and params is not None and SHARED_MIN <= n < _SDPA_SWITCH and D == 128
            and H % k.shape[1] == 0 and q.dtype == k.dtype == v.dtype):
        return _attention_shared(q, c.keys, c.values, params, scale)
    if L == 1 or not (n - L + 1 < _SDPA_SWITCH <= n):
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    else:
        o = mx.concatenate(
            [mx.fast.scaled_dot_product_attention(
                q[:, :, i:i + 1], k[:, :, :n - L + i + 1], v[:, :, :n - L + i + 1], scale=scale, mask=None)
             for i in range(L)], axis=2)
    return o.transpose(0, 2, 1, 3).reshape(B, L, -1)


# ---------------------------------------------------------------------------
# Row-exact attention with the KV read once per kv head.
# MLX's one-query kernel (sdpa_vector in kernels/sdpa_vector.h, used for a
# one-token call below 4096 keys) runs one threadgroup per (query head, row):
# simdgroup g of 32 takes keys g, g+32, g+64, ... in order with an online
# softmax (each lane holds 4 of the 128 dims), then the 32 partial results are
# combined with simd_max / simd_sum across groups. Every query head of a GQA
# group and every row re-reads the same keys and values.
# Kernel A below runs, for one kv head and one row, the very loop of simdgroup
# g for each of that kv head's query heads (same statements, same order of
# keys, keys past the row's causal end skipped as the causal kernel skips
# them), loading each key and value once for all of them; it stores each
# group's (max, sum, output) in float. Kernel B is sdpa_vector's epilogue
# statement for statement: lane d holds group d's partials, as in the stock
# threadgroup's exchange through threadgroup memory. So each row's output is
# the one-token call's, bit for bit (checked over key lengths 1..4095,
# 2..4 rows: scratch/t31.py).
# ---------------------------------------------------------------------------
_ATTN_A = r"""
  constexpr int D = 128;
  const uint lid = thread_index_in_simdgroup;
  const uint gid = simdgroup_index_in_threadgroup;
  const int g = int(threadgroup_position_in_grid.y) * GG + int(gid);
  const int kvh = int(threadgroup_position_in_grid.z) / LQ;
  const int r = int(threadgroup_position_in_grid.z) % LQ;
  const int N = params[0];
  const int CAP = params[1];
  const device T* kp = kbuf + (size_t(kvh) * CAP + g) * D + lid * 4;
  const device T* vp = vbuf + (size_t(kvh) * CAP + g) * D + lid * 4;
  float q[GQA][4];
  float o[GQA][4];
  float m[GQA];
  float s[GQA];
  for (int qi = 0; qi < GQA; qi++) {
    const device T* qp = qbuf + (size_t(kvh * GQA + qi) * LQ + r) * D + lid * 4;
    for (int j = 0; j < 4; j++) {
      q[qi][j] = static_cast<float>(SCALE) * qp[j];
      o[qi][j] = 0;
    }
    m[qi] = Limits<float>::finite_min;
    s[qi] = 0;
  }
  const int last = N - LQ + r;   // the row's own position: its causal end
  for (int i = g; i <= last; i += 32) {
    float k[4];
    float v[4];
    for (int j = 0; j < 4; j++) {
      k[j] = kp[j];
      v[j] = vp[j];
    }
    for (int qi = 0; qi < GQA; qi++) {
      float score = 0;
      for (int j = 0; j < 4; j++) {
        score += q[qi][j] * k[j];
      }
      score = simd_sum(score);
      float new_max = max(m[qi], score);
      float factor = fast::exp(m[qi] - new_max);
      float exp_score = fast::exp(score - new_max);
      m[qi] = new_max;
      s[qi] = s[qi] * factor + exp_score;
      for (int j = 0; j < 4; j++) {
        o[qi][j] = o[qi][j] * factor + exp_score * v[j];
      }
    }
    kp += 32 * D;
    vp += 32 * D;
  }
  for (int qi = 0; qi < GQA; qi++) {
    const size_t idx = (size_t(kvh * GQA + qi) * LQ + r) * 32 + g;
    for (int j = 0; j < 4; j++) {
      po[idx * D + lid * 4 + j] = o[qi][j];
    }
    if (lid == 0) {
      pm[idx] = m[qi];
      ps[idx] = s[qi];
    }
  }
"""

_ATTN_B = r"""
  constexpr int D = 128;
  const uint lid = thread_index_in_simdgroup;
  const int c = int(simdgroup_index_in_threadgroup);
  const int qidx = int(threadgroup_position_in_grid.x);   // head * LQ + row
  const size_t base = size_t(qidx) * 32 + lid;
  float max_score = pm[base];
  float new_max = simd_max(max_score);
  float factor = fast::exp(max_score - new_max);
  float sum_exp_score = simd_sum(ps[base] * factor);
  const int h = qidx / LQ;
  const int r = qidx % LQ;
  for (int i = 0; i < 4; i++) {
    float oi = simd_sum(po[base * D + c * 4 + i] * factor);
    oi = sum_exp_score == 0 ? oi : (oi / sum_exp_score);
    if (lid == 0) {
      out[(size_t(r) * NH + h) * D + c * 4 + i] = static_cast<T>(oi);
    }
  }
"""

_ATTN_G = 4   # key groups (simdgroups) per threadgroup of kernel A


def _attention_shared(q, kbuf, vbuf, params, scale):
    _, H, L, D = q.shape
    KVH = kbuf.shape[1]
    key = ("attn", scale)
    if key not in _KERNELS:
        bits = struct.unpack("<I", struct.pack("<f", scale))[0]
        _KERNELS[key] = (
            mx.fast.metal_kernel(name="row_exact_sdpa_gqa_a", input_names=["qbuf", "kbuf", "vbuf", "params"],
                                 output_names=["po", "pm", "ps"], header="using namespace metal;\n",
                                 source=_ATTN_A.replace("SCALE", "as_type<float>(0x%08xu)" % bits)),
            mx.fast.metal_kernel(name="row_exact_sdpa_gqa_b", input_names=["po", "pm", "ps"],
                                 output_names=["out"], header="using namespace metal;\n", source=_ATTN_B))
    ka, kb = _KERNELS[key]
    q = q.reshape(H, L, D)
    po, pm, ps = ka(inputs=[q, kbuf, vbuf, params],
                    template=[("T", q.dtype), ("GQA", H // KVH), ("LQ", L), ("GG", _ATTN_G)],
                    grid=(32 * _ATTN_G, 32 // _ATTN_G, KVH * L), threadgroup=(32 * _ATTN_G, 1, 1),
                    output_shapes=[(H * L * 32 * D,), (H * L * 32,), (H * L * 32,)],
                    output_dtypes=[mx.float32] * 3)
    out = kb(inputs=[po, pm, ps], template=[("T", q.dtype), ("LQ", L), ("NH", H)],
             grid=(32 * 32 * H * L, 1, 1), threadgroup=(32 * 32, 1, 1),
             output_shapes=[(L, H * D)], output_dtypes=[q.dtype])[0]
    return out.reshape(1, L, H * D)


def _forward(model, toks, cache):
    """mlx_lm's Qwen3 forward (models/qwen3.py) with the projections row-exact."""
    m = model.model
    h = m.embed_tokens(toks)
    B, L, _ = h.shape
    mask = "causal" if L > 1 else None
    # keys after this call's update, and the buffers' capacity (kernel A reads
    # the cache buffers directly; every layer's cache has the same shape)
    n_after = cache[0].offset + L
    cap = cache[0].keys.shape[2] if cache[0].keys is not None else 0
    params = mx.array([n_after, cap], dtype=mx.int32) if L > 1 and n_after <= cap else None
    for layer, c in zip(m.layers, cache):
        a = layer.self_attn
        x = layer.input_layernorm(h)
        q, k, v = _qlin_multi([a.q_proj, a.k_proj, a.v_proj], x)
        q = a.q_norm(q.reshape(B, L, a.n_heads, -1)).transpose(0, 2, 1, 3)
        k = a.k_norm(k.reshape(B, L, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = a.rope(q, offset=c.offset)
        k = a.rope(k, offset=c.offset)
        k, v = c.update_and_fetch(k, v)
        o = _attention(q, k, v, a.scale, mask, c, params)
        h = h + _qlin(a.o_proj, o)
        x = layer.post_attention_layernorm(h)
        mlp = layer.mlp
        h = h + _qlin(mlp.down_proj, swiglu(*_qlin_multi([mlp.gate_proj, mlp.up_proj], x)))
        mx.async_eval(h)   # commit layer by layer (see _commit_note)
    h = m.norm(h)
    return _qlin(model.lm_head, h)


def _draft_call(draft, toks, cache):
    """The drafter's forward (mlx_lm Qwen3 Model.__call__: embed, layers,
    norm, tied head) with a commit after every layer (see _commit_note); the
    head reads only the last position, the only row used. Its numbers only
    decide guesses."""
    m = draft.model
    h = m.embed_tokens(toks)
    mask = create_attention_mask(h, cache[0])
    for layer, c in zip(m.layers, cache):
        h = layer(h, mask, c)
        mx.async_eval(h)
    h = m.norm(h[:, -1:, :])
    if getattr(draft.args, "tie_word_embeddings", False):
        return m.embed_tokens.as_linear(h)[:, -1, :]
    return draft.lm_head(h)[:, -1, :]


# _commit_note: scheduling only. MLX's Metal backend sends queued kernels to
# the GPU in command buffers of 40 (on this chip) or at an eval; a round is
# ~550 small drafter kernels and ~700 main-model kernels, so the GPU waited
# for each batch of 40 to be encoded, and the encoding thread slept in long
# waits. mx.async_eval(h) after each layer commits what is queued so far
# (it computes nothing new and changes no value: the same kernels run on the
# same inputs in the same order). Round 64.6 -> 59.4 ms in scratch tests.


# ---------------------------------------------------------------------------
# Sampling with explicit keys
# ---------------------------------------------------------------------------
def _filter(lp, samp):
    """make_sampler(**samp)'s filters, in its order (top_p, min_p, top_k).
    Each works row by row; on [L, V] every row comes out bit-identical to the
    same row filtered alone as [1, V] (sort, cumsum, sums, argpartition and
    logsumexp checked bit-equal row-wise)."""
    top_p, min_p, top_k = samp.get("top_p", 0.0), samp.get("min_p", 0.0), samp.get("top_k", 0)
    if 0 < top_p < 1.0:
        lp = apply_top_p(lp, top_p)
    if min_p != 0.0:
        lp = apply_min_p(lp, min_p, 1)
    if top_k > 0:
        lp = apply_top_k(lp, top_k)
    return lp


# ---------------------------------------------------------------------------
# The same filters, computed without sorting the vocabulary.
# make_sampler's chain on a row lp (log-probabilities, bfloat16 [V]):
#   apply_top_p: s = sort(lp) ascending; p = exp(float32(s));
#     mass_above = reverse exclusive cumsum(p); total = mass_above[0] + p[0];
#     num_dropped = count(mass_above >= top_p * total); thr = s[num_dropped];
#     lp1 = where(lp < thr, -inf, lp)
#   apply_top_k: the indices after the first top_k of argpartition(-lp1) get -inf
#   categorical(lp2 * (1 / temp), key)
# In descending order, mass_above at rank q is A_q, the mass of the q larger
# elements (equal values have equal mass, so the order inside a tie does not
# matter). Ranks with A_q < top_p * total are kept, so top_p keeps the
# r* largest, r* = the first rank with A_r >= top_p * total, and thr is the
# value at rank r* - 1.
# Kernel _CUT_SRC (one threadgroup per row) finds the 21 largest elements
# (pass 1: total and each thread's largest; the 21st largest of those bounds
# the 21st largest element from below; pass 2 collects every element at or
# above it and sorts them), then walks A_r over them. Its sums are in another
# order than MLX's scan: MLX's scan output for 151936 floats is a sum through
# at most ~55 roundings (4 per thread, two depth-5 simd scans, 37 block
# carries) and the kernel's at most ~190, with the same exp (metal::precise,
# which is what mx.exp computes), so both are within 3e-5 * total of the
# exact sums. A rank whose A_r falls within DELTA = 2e-4 * total of
# top_p * total is not decided here (flag): that row takes the stock chain.
# Otherwise every rank is on the same side of the comparison in both, so r*
# and thr are MLX's.
# top_k: if top_p keeps at most top_k elements (by value: count(lp >= thr)),
# argpartition only moves -inf entries, and lp2 = lp1. Otherwise top_k keeps
# the first top_k of argpartition(-lp1), which MLX computes with its merge
# sort (kernels/sort.h). That sort is stable: ThreadSort swaps only when
# strictly less, merges take from the second run only when strictly less, so
# equal values keep index order. The first top_k are then the largest values,
# equal values by lower index; the kernel sorts (value desc, index asc) the
# same way and returns the cut: keep lp > t, and lp == t for index <= c.
# The masked row is then bit-identical to lp2 (kept entries untouched, the
# rest -inf), and the draw is the same categorical call on it.
# Checked on 24k real and flattened logits rows, both settings: every
# unflagged row's draw equal (scratch/t50.py); ~0.5% of rows flagged.
# ---------------------------------------------------------------------------
_CUT_SRC = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint row = threadgroup_position_in_grid.y;
  const int V = V_SIZE;
  const device T* x = lp + size_t(row) * V;
  threadgroup ulong buf[1024];
  threadgroup float red[32];
  threadgroup atomic_uint cnt;
  // pass 1: total probability mass, and each thread's largest element
  float s = 0;
  ulong kmax = 0;
  for (int i = tid; i < V; i += 1024) {
    uint b = uint(as_type<ushort>(x[i]));
    s += metal::precise::exp(as_type<float>(b << 16));
    kmax = max(kmax, pack(b, i));
  }
  s = simd_sum(s);
  if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = s;
  buf[tid] = kmax;
  if (tid == 0) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sort_desc(buf, tid);
  // TOPK + 1 elements (of different threads) are >= floor, so the TOPK + 1
  // first elements in (value desc, index asc) order all are
  const ulong floor_p = buf[TOPK];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  buf[tid] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // pass 2: collect every element >= floor in that order
  for (int i = tid; i < V; i += 1024) {
    ulong p = pack(uint(as_type<ushort>(x[i])), i);
    if (p >= floor_p) {
      uint at = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
      if (at < 1024) buf[at] = p;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = atomic_load_explicit(&cnt, memory_order_relaxed);
  if (n > 1024) {
    if (tid == 0) { flag[row] = 1; thr[row] = static_cast<T>(0.0f); cut[row] = 0; }
    return;
  }
  sort_desc(buf, tid);
  if (tid != 0) return;
  float total = 0;
  for (int g = 0; g < 32; g++) total += red[g];
  const float hi = (params[0] + params[1]) * total;
  const float lo = (params[0] - params[1]) * total;
  float v[TOPK + 1];
  for (int r = 0; r <= TOPK; r++) v[r] = pval(buf[r]);
  // A_r = mass of the r first elements; top_p keeps rank r while
  // A_r < top_p * total: the first dropped rank r* lies in [r_lo, r_hi]
  float A = 0;
  int r_lo = TOPK + 2, r_hi = TOPK + 2;
  for (int r = 1; r <= TOPK + 1; r++) {
    A += metal::precise::exp(v[r - 1]);
    if (r_lo > TOPK + 1 && A > lo) r_lo = r;
    if (A >= hi) { r_hi = r; break; }
  }
  int f = 0;
  float t = 0;
  int c = 0x7fffffff;
  bool topk_binds = false;
  if (r_lo > TOPK + 1) {
    topk_binds = true;               // top_p keeps more than TOPK
  } else if (r_hi != r_lo) {
    f = 1;                           // too close to call
  } else {
    t = v[r_hi - 1];                 // top_p keeps values >= t
    int cb = 0;
    for (int r = 0; r < int(n); r++) { if (pval(buf[r]) >= t) cb++; else break; }
    if (cb > TOPK) topk_binds = true;
  }
  if (topk_binds) {
    // top_k keeps the TOPK first in (value desc, index asc) order
    t = v[TOPK - 1];
    if (v[TOPK] == t) c = pidx(buf[TOPK - 1]);
  }
  flag[row] = f;
  thr[row] = static_cast<T>(t);
  cut[row] = c;
"""

_CUT_HEADER = r"""
using namespace metal;
// (bfloat16 bits, index) -> 64-bit key ordered by value, then by lower index
inline ulong pack(uint b, int i) {
  uint k = (b & 0x8000u) ? (0xFFFFu ^ b) : (b | 0x8000u);
  return (ulong(k) << 20) | ulong(0xFFFFFu - uint(i));
}
inline float pval(ulong p) {
  uint k = uint(p >> 20);
  uint b = (k & 0x8000u) ? (k ^ 0x8000u) : (0xFFFFu ^ k);
  return as_type<float>(b << 16);
}
inline int pidx(ulong p) { return int(0xFFFFFu - uint(p & 0xFFFFFul)); }
inline void sort_desc(threadgroup ulong* buf, uint tid) {
  for (uint k = 2; k <= 1024; k <<= 1) {
    for (uint j = k >> 1; j > 0; j >>= 1) {
      uint p = tid ^ j;
      if (p > tid) {
        ulong a = buf[tid], c = buf[p];
        if (((tid & k) == 0) == (a < c)) { buf[tid] = c; buf[p] = a; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
"""


_CUT_DELTA = 2e-4


def _fast_filter_ok(lp, samp):
    temp, top_p = samp.get("temp", 0.0), samp.get("top_p", 0.0)
    top_k, min_p = samp.get("top_k", 0), samp.get("min_p", 0.0)
    V = lp.shape[-1]
    return (temp > 0 and 0 < top_p < 1.0 and min_p == 0.0 and isinstance(top_k, int)
            and 0 < top_k < min(V, 64) and V < (1 << 20) and V >= 1024 and lp.dtype == mx.bfloat16)


def _fast_filter(lp, samp):
    """(lp2, ok): lp2 = _filter(lp) on every row whose ok is True."""
    if "cut" not in _KERNELS:
        _KERNELS["cut"] = mx.fast.metal_kernel(
            name="topp_topk_cut", input_names=["lp", "params"], output_names=["thr", "cut", "flag"],
            header=_CUT_HEADER, source=_CUT_SRC)
    L, V = lp.shape
    thr, c, flag = _KERNELS["cut"](
        inputs=[lp, mx.array([samp["top_p"], _CUT_DELTA], dtype=mx.float32)],
        template=[("T", lp.dtype), ("V_SIZE", V), ("TOPK", samp["top_k"])],
        grid=(1024, L, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(L, 1)] * 3, output_dtypes=[lp.dtype, mx.int32, mx.int32])
    idx = mx.arange(V, dtype=mx.int32)
    keep = (lp > thr) | ((lp == thr) & (idx <= c))
    return mx.where(keep, lp, -float("inf")), flag[:, 0] == 0


def _draw(lp, key, samp):
    """categorical_sampling(lp, temp) on one [1, V] row, with the key the
    sampler would take from the global sequence passed explicitly."""
    temp = samp.get("temp", 0.0)
    if temp == 0:
        return mx.argmax(lp, axis=-1)
    return mx.random.categorical(lp * (1.0 / temp), key=key)


def _sample(lp, key, samp):
    """make_sampler(**samp)(lp) for one [1, V] row, with an explicit key."""
    if samp.get("temp", 0.0) == 0:
        return mx.argmax(lp, axis=-1)
    return _draw(_filter(lp, samp), key, samp)


def _keys(n):
    """The next n keys of the global sequence, without taking them: the
    sequence's next() is split(state) -> (state <- [0], key = [1])."""
    keys, st = [], mx.random.state[0]
    for _ in range(n):
        kk = mx.random.split(st)
        st = kk[0]
        keys.append(kk[1])
    return keys


def _advance(n, samp):
    """Take n keys from the global sequence, as n sampler calls do (greedy
    sampling takes none)."""
    if samp.get("temp", 0.0) == 0:
        return
    for _ in range(n):
        mx.random.uniform(shape=(1,))


# ---------------------------------------------------------------------------
# Drafter
# ---------------------------------------------------------------------------
def _load_draft(path):
    from mlx_lm.utils import load_model
    # Building the module initialises its layers with mx.random (lazily, the
    # values are replaced by the checkpoint's), which moves the global key
    # sequence: put the key back exactly as it was.
    k0, k1 = mx.random.state[0].tolist()
    try:
        d, _ = load_model(path)
    except Exception:
        d = None
    finally:
        mx.random.seed((k0 << 32) | k1)
    return d


class _WindowCache(KVCache):
    """Drafter cache keeping only its most recent entries. offset stays the
    absolute position (RoPE reads it); buffer index = offset - base. Dropping
    old entries only changes which context the drafter sees (its guesses),
    never a produced token."""

    def __init__(self):
        super().__init__()
        self.base = 0

    def update_and_fetch(self, keys, values):
        self.offset -= self.base
        try:
            return super().update_and_fetch(keys, values)
        finally:
            self.offset += self.base

    def cut(self, keep, sink=4):
        # keep the first entries too: models put a lot of attention on the
        # first tokens they see (attention sinks); dropping them hurts guesses
        n = self.offset - self.base
        if n > keep + sink:
            self.keys = mx.concatenate([self.keys[..., :sink, :], self.keys[..., n - keep:n, :]], axis=2)
            self.values = mx.concatenate([self.values[..., :sink, :], self.values[..., n - keep:n, :]], axis=2)
            self.base = self.offset - keep - sink


def _draft_pick(logits, key, samp):
    """The drafter's guess: its own logits through the same kind of filter
    (top_k first, then top_p by mass among those: the same set as top_p then
    top_k, but without sorting the whole vocabulary), drawn with the key the
    main sampler will use at that position. Only the acceptance rate depends
    on this; every produced token is the main model's own draw."""
    lp = logits - mx.logsumexp(logits, keepdims=True)
    temp, top_p, top_k = samp["temp"], samp.get("top_p", 0.0), samp.get("top_k", 0)
    if DRAFT_FAST and _fast_filter_ok(lp, samp):
        # the cut kernel's mask (its flag only matters for exact rows)
        masked = _fast_filter(lp, samp)[0]
        return mx.random.categorical(masked * (1.0 / (temp * DRAFT_TEMP_FACTOR)), key=key)
    k = top_k if 0 < top_k < lp.shape[-1] else 64
    idx = mx.argpartition(-lp, kth=k - 1, axis=-1)[..., :k]
    vals = mx.take_along_axis(lp, idx, axis=-1)
    if 0 < top_p < 1.0:
        sv = mx.sort(vals, axis=-1)[..., ::-1]
        mass_before = mx.cumsum(mx.exp(sv.astype(mx.float32)), axis=-1) - mx.exp(sv.astype(mx.float32))
        keep = (mass_before < top_p).sum(axis=-1, keepdims=True)
        thr = mx.take_along_axis(sv, keep - 1, axis=-1)
        vals = mx.where(vals < thr, -float("inf"), vals)
    masked = mx.put_along_axis(mx.full(lp.shape, -float("inf"), lp.dtype), idx, vals, axis=-1)
    # The small model's distribution is flatter than the main model's: a
    # sharper draw (lower temperature, same Gumbel noise from the same key)
    # matches the main model's draw more often (acceptance per round
    # 0.87 -> 0.92 in scratch tests). Guesses only; outputs are unaffected.
    return mx.random.categorical(masked * (1.0 / (temp * DRAFT_TEMP_FACTOR)), key=key)


# ---------------------------------------------------------------------------
# Cache buffer tail
# ---------------------------------------------------------------------------
def _snapshot_tail(cache):
    """Copy of each layer's buffer past the offset (stale entries of earlier
    turns, zeros). The original never writes there during decoding."""
    start = cache[0].offset
    end = cache[0].keys.shape[2]
    copies = []
    for c in cache:
        k = c.keys[..., start:end, :]
        v = c.values[..., start:end, :]
        # bit copies (integer ops), so the live buffers keep no extra reference
        copies.append((mx.bitwise_or(k.view(mx.uint16), 0), mx.bitwise_or(v.view(mx.uint16), 0)))
    mx.eval(copies)
    return start, end, copies


def _restore_tail(cache, tail, hw):
    """Put back entries [offset, hw) that rejected guesses wrote: from the copy
    where the buffer existed before decoding, zeros (fresh allocation) after."""
    start, end, copies = tail
    o = cache[0].offset
    if hw <= o:
        return
    for c, (k, v) in zip(cache, copies):
        for name, saved in (("keys", k), ("values", v)):
            buf = getattr(c, name)
            parts = []
            if o < end:
                parts.append(saved[..., o - start:min(hw, end) - start, :])
            if hw > end:
                shape = list(buf.shape)
                shape[2] = hw - max(o, end)
                parts.append(mx.zeros(shape, mx.uint16))
            vals = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
            buf[..., o:hw, :] = vals.view(buf.dtype)


def setup(model, helpers=None):
    model = getattr(model, "parts", [model])[0]
    try:
        from mlx_lm.utils import hf_repo_to_path
        path = Path(hf_repo_to_path(DRAFT_REPO))   # local cache only, never downloads
    except Exception:
        path = None
    return {"draft_path": path, "supported": _supported(model)}


def _route(chunk, in_think, on_text):
    while chunk:
        tag = "</think>" if in_think else "<think>"
        before, found, chunk = chunk.partition(tag)
        if before:
            on_text(before, in_think)
        if found:
            in_think = not in_think
    return in_think


def _original_send(self, user_text, on_text, tokens, new_tokens, sampler):
    """The function as written (used when speculation does not apply)."""
    text, generated, in_think = "", [], False
    start = time.perf_counter()
    first_token_at = None
    last = None
    for resp in stream_generate(
        self.model, self.tokenizer, new_tokens,
        max_tokens=self.max_tokens, sampler=sampler, prompt_cache=self.cache,
        logits_processors=[lambda toks, logits: (chose(logits), logits)[1]],
    ):
        if first_token_at is None:
            first_token_at = time.perf_counter()
        generated.append(resp.token)
        last = resp
        chunk = resp.text
        text += chunk
        if on_text and chunk:
            in_think = _route(chunk, in_think, on_text)
    elapsed = time.perf_counter() - start
    self.cache_tokens += new_tokens + generated
    self.cache_tokens = self.cache_tokens[: self.cache[0].offset]
    reply = text.split("</think>")[-1].strip()
    self.messages.append({"role": "assistant", "content": reply})
    return reply, {
        "prompt_tokens": len(tokens),
        "prefilled_tokens": len(new_tokens),
        "generated_tokens": last.generation_tokens if last else 0,
        "ttft_s": (first_token_at - start) if first_token_at else elapsed,
        "gen_tps": last.generation_tps if last else 0.0,
        "total_s": elapsed,
        "finish_reason": last.finish_reason if last else None,
        "peak_mem_gb": last.peak_memory if last else 0.0,
    }


def send(self, user_text, on_text=None, helpers=None):
    """Add a user message, stream the reply, and return (reply, stats)."""
    self.messages.append({"role": "user", "content": user_text})
    tokens = self._fit_context()
    new_tokens = self._reuse_cache(tokens)

    thinking = self.thinking
    if user_text.rstrip().endswith("/no_think"):
        thinking = False
    elif user_text.rstrip().endswith("/think"):
        thinking = True
    samp = SAMPLING[thinking]
    sampler = make_sampler(**samp)

    if helpers is None:
        helpers = setup(self.model)
    model, cache = self.model, self.cache
    draft = None
    if (helpers.get("supported") and helpers.get("draft_path") is not None
            and set(samp) <= {"temp", "top_p", "top_k", "min_p"} and samp.get("temp", 0) > 0
            and all(type(c) is KVCache for c in cache) and self.max_tokens != 0):
        draft = _load_draft(helpers["draft_path"])
    if draft is None:
        return _original_send(self, user_text, on_text, tokens, new_tokens, sampler)

    text, generated, in_think = "", [], False
    start = time.perf_counter()
    first_token_at = None
    tokenizer = self.tokenizer
    if not isinstance(tokenizer, TokenizerWrapper):
        tokenizer = TokenizerWrapper(tokenizer)
    detok = tokenizer.detokenizer
    eos = tokenizer.eos_token_ids
    max_tokens = self.max_tokens
    finish_reason = None
    n = 0
    tic = time.perf_counter()
    with wired_limit(model, [generation_stream]):
        with mx.stream(generation_stream):
            # ---- prefill, as generate_step does it
            prompt = mx.array(new_tokens)
            total, done = len(new_tokens), 0
            while total - done > 1:
                k = min(2048, total - done - 1)
                model(prompt[:k][None], cache=cache)
                mx.eval([c.state for c in cache])
                done += k
                prompt = prompt[k:]
                mx.clear_cache()
            logits = model(prompt[None], cache=cache)[:, -1, :]
            lp = logits - mx.logsumexp(logits, keepdims=True)
            y = _sample(lp, _keys(1)[0], samp)
            mx.eval(y)
            # pending: produced tokens not yet handed out; all but the last are
            # in the cache. rows: the logits row each was drawn from. Keys of
            # pending tokens are not yet taken from the global sequence.
            pending, rows = [y.item()], [logits]

            # ---- drafter reads the end of the prompt
            dcache = [_WindowCache() for _ in draft.layers]
            dx = mx.array(tokens[-DRAFT_WINDOW:])[None]
            for i in range(0, dx.shape[1], 2048):
                draft(dx[:, i:i + 2048], cache=dcache)
                mx.eval([c.state for c in dcache])
            dpend = [pending[0]]   # tokens the drafter has not read yet

            tail = _snapshot_tail(cache)
            fast = FAST_FILTER and _fast_filter_ok(logits, samp)
            hw = cache[0].offset   # highest buffer position written while decoding
            spin = 0.0             # seconds to busy-wait for a round (see below)
            while True:
                # ---- hand out pending tokens as stream_generate does
                stop_at = None
                for i, tok in enumerate(pending):
                    if first_token_at is None:
                        first_token_at = tic = time.perf_counter()
                    chose(rows[i])
                    generated.append(tok)
                    if tok in eos:
                        finish_reason = "stop"
                    else:
                        detok.add_token(tok)
                        if (n + 1) == max_tokens:
                            finish_reason = "length"
                    if finish_reason is not None:
                        stop_at = i
                        break
                    chunk = detok.last_segment
                    text += chunk
                    if on_text and chunk:
                        in_think = _route(chunk, in_think, on_text)
                    n += 1
                if stop_at is not None:
                    # the original drew the stopping token's key and one more
                    _advance(stop_at + 2, samp)
                    break
                _advance(len(pending), samp)

                # ---- one round: pending[-1] is not in the cache yet
                last = pending[-1]
                budget = (max_tokens - n) if max_tokens > 0 else 1 << 30
                K = min(NUM_DRAFT, budget - 1)
                # a multi-row write stays inside the allocated buffer
                K = max(0, min(K, cache[0].keys.shape[2] - cache[0].offset - 1))
                keys = _keys(K + 1)
                drafts = []
                if K > 0:
                    dl = _draft_call(draft, mx.array(dpend)[None], dcache)
                    for j in range(K):
                        dj = _draft_pick(dl, keys[j], samp)
                        drafts.append(dj)
                        if j + 1 < K:
                            dl = _draft_call(draft, dj[None], dcache)
                    mx.async_eval(drafts)   # the GPU starts while the main graph is built
                    launched = time.perf_counter()
                    out = _forward(model, mx.concatenate([mx.array([last])] + drafts)[None], cache)
                    hw = max(hw, cache[0].offset)
                else:
                    out = model(mx.array([[last]]), cache=cache)
                    launched = time.perf_counter()
                # logprobs and filters for all rows at once (row-wise ops, see
                # _filter), then each row drawn with its own key
                lp = out[0] - mx.logsumexp(out[0], axis=-1, keepdims=True)
                if fast:
                    lps, ok = _fast_filter(lp, samp)
                else:
                    lps, ok = _filter(lp, samp), mx.array(True)
                samples = [_draw(lps[j:j + 1], keys[j], samp) for j in range(K + 1)]
                mx.async_eval(samples, drafts, ok)
                # Wait for the GPU without letting this thread sleep for most
                # of the round: after a ~50 ms blocking wait the CPU clocks
                # down and building the next round's graph takes 3-5x longer.
                # Spin until shortly before the round usually completes (85%
                # of a running average), then block for the rest.
                while time.perf_counter() - launched < spin:
                    pass
                mx.eval(samples, drafts)
                spin = 0.9 * spin + 0.1 * 0.85 * (time.perf_counter() - launched)
                s = [v.item() for v in samples]
                if not ok.all().item():
                    # a row the fast filter could not decide: the stock chain
                    for j, good in enumerate(ok.tolist()):
                        if not good:
                            s[j] = _sample(lp[j:j + 1], keys[j], samp).item()
                dv = [v.item() for v in drafts]
                a = 0
                while a < K and s[a] == dv[a]:
                    a += 1
                STATS.setdefault(K, [0, 0, 0.0])
                STATS[K][0] += 1; STATS[K][1] += a
                # cache now holds last + K guesses; keep last + a accepted
                if K - a:
                    for c in cache:
                        c.trim(K - a)
                if K > 0:
                    if a == K:
                        dpend = [dv[K - 1], s[K]]
                    else:
                        if K - 1 - a:
                            for c in dcache:
                                c.trim(K - 1 - a)
                        dpend = [s[a]]
                else:
                    dpend = dpend + [s[0]]
                pending, rows = s[:a + 1], [out[:, j, :] for j in range(a + 1)]
                if DRAFT_CAP and dcache[0].offset - dcache[0].base > DRAFT_CAP + 256:
                    for c in dcache:
                        c.cut(DRAFT_CAP)

            # ---- leave the cache as generate_step does: the stopping token
            # has been read by the model (the step after it was queued).
            m = len(pending) - 1
            if stop_at < m:
                for c in cache:
                    c.trim(m - 1 - stop_at)
            else:
                model(mx.array([[pending[m]]]), cache=cache)
            _restore_tail(cache, tail, hw)
            mx.eval([c.state for c in cache], mx.random.state[0])
        detok.finalize()
        chunk = detok.last_segment
        text += chunk
        if on_text and chunk:
            in_think = _route(chunk, in_think, on_text)
    del draft, dcache, tail
    mx.clear_cache()
    elapsed = time.perf_counter() - start

    self.cache_tokens += new_tokens + generated
    self.cache_tokens = self.cache_tokens[: self.cache[0].offset]

    reply = text.split("</think>")[-1].strip()
    self.messages.append({"role": "assistant", "content": reply})

    stats = {
        "prompt_tokens": len(tokens),
        "prefilled_tokens": len(new_tokens),
        "generated_tokens": len(generated),
        "ttft_s": (first_token_at - start) if first_token_at else elapsed,
        "gen_tps": len(generated) / max(time.perf_counter() - tic, 1e-9),
        "total_s": elapsed,
        "finish_reason": finish_reason,
        "peak_mem_gb": mx.get_peak_memory() / 1e9,
    }
    return reply, stats
