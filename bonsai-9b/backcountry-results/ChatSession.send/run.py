# target: /Users/ec2-user/free5/bonsai/chat.py:ChatSession.send
# written as: 9ab6c38f89a04e61
"""Faster ChatSession.send: same tokens, same logits rows, same state left behind.

What changes, and why every result is the original's bit for bit:

1. Single-token decode steps (every generated token) run through `_decode_step`
   below instead of `self.model(...)`.  It computes the same values as
   `qwen3_5.TextModel.__call__` for one token, with fewer, fused GPU kernels.
   Prompt prefill (several tokens per call) still goes through `self.model`.

   Each fused kernel reproduces the arithmetic of the MLX kernels it replaces,
   operation for operation and in the same order (each kernel's comment says
   which), so its float32 results are identical:
   - 2-bit projections (`bonsai.Packed`): MLX's affine_qmv_fast (T=float,
     bits=2, group 128), same thread layout, same per-lane accumulation order,
     same simd_sum.  `mx.quantized_matmul` casts the float16 scales/biases to
     float32 before that kernel; we read them as half and widen in registers,
     which gives the same float32 values.  In this model every float16 bias
     is exactly the negated float16 scale of its group (checked bit for bit in
     `setup`), so the kernel uses -scale instead of loading the bias: the
     same float32 value, one memory stream fewer.  Several projections of the same
     input (q/k/v, qkv/z, gate/up) run in one launch; each output row is still
     computed exactly as above.
   - RMSNorm: MLX's rms_single_row (sum of squares per thread, simd_sum, second
     simd_sum over SIMD-groups, precise::rsqrt, w * (x * inv)).
   - The Hadamard rotation of `bonsai._hadamard`: x * signs, then butterflies
     over strides 1, 2, ..., 2048 in ascending order (exactly the pairs and
     operations of MLX's hadamard_n, whatever its radix), then * 1/64.
   - Elementwise ops (sigmoid, silu, swiglu, softplus via logaddexp, exp) use
     the formulas of MLX's unary_ops.h / binary_ops.h, in the order the
     original Python applies them; the depthwise conv1d sums its 4 taps in
     order, as MLX does.
   - Single-query attention: MLX's sdpa_vector (keys < 4096) and
     sdpa_vector_2pass (blocks = 64, keys >= 4096) compute per-head
     online-softmax partials over fixed key subsets and then combine them; we
     compute the same partials with the same operations, but one SIMD-group
     handles all 4 query heads that share a key/value head, so each cached
     key/value row is read once instead of 4 times (see `_sdpa1`).
   The recurrent delta-rule step itself is mlx_lm's own `gated_delta_kernel`,
   and the rest of attention uses the original's own ops (q/k norm, RoPE, KV
   cache update).

   These equalities were checked bit for bit, kernel by kernel and on whole
   generations (every logits row identical).  The fast path is only taken for
   the exact model layout it was written for (checked once in `setup`), and
   for plain decode steps (no masks); anything else calls `self.model`.

2. The generation loop is MLX-LM's `stream_generate`/`generate_step` written
   out inline (same prefill split, same logits processors over the same token
   history, same log-softmax, same sampler objects, same detokenizer, same
   async pipelining including the one never-used step after the last token),
   so the random keys are drawn in the same order and `mx.random.state` ends
   where it would.  The sampler's top-k step reuses the sort its top-p step
   already made instead of a second full sort (`_top_p_top_k_categorical`
   explains why the row it hands to the original categorical sampler is
   identical).

3. Nothing is kept between calls except what `setup` prepares (a few float
   constants and references to the model's own arrays); no weight is copied.
   `setup` also runs the model once on a throwaway cache so that the GPU
   kernels are compiled before the first call (`_warm_up`); it only reads
   the model and draws no random numbers.
"""
chose = globals().get("chose") or (lambda logits: logits)   # hands each token's scores to a backcountry job's checks; in your app it does nothing

import math

import mlx.nn as nn
from mlx_lm.generate import generation_stream, wired_limit
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import gated_delta_kernel as _gated_delta_kernel
from mlx_lm.sample_utils import categorical_sampling as _categorical_sampling

# ----------------------------------------------------------------------------
# Metal kernels.  Each one reproduces, operation for operation, MLX kernels
# whose results it replaces (see the comment above each), so its outputs are
# bit-identical to the original sequence of MLX operations.
# ----------------------------------------------------------------------------

_COMMON = r"""
// ---- 2-bit affine dot product, exactly MLX's load_vector<float,float,16,2> +
// qdot<float,16,2> (quantized.h).  One lane handles 16 consecutive values of a
// 512-wide block: x is pre-divided by 1, 4, 16, 64 so that the masked (not
// shifted) 2-bit fields of each weight byte can be multiplied directly.
inline float bq_loadx(const device float* x, thread float* xt) {
  float sum = 0;
  for (int i = 0; i < 16; i += 4) {
    sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
    xt[i] = x[i];
    xt[i + 1] = x[i + 1] / 4.0f;
    xt[i + 2] = x[i + 2] / 16.0f;
    xt[i + 3] = x[i + 3] / 64.0f;
  }
  return sum;
}
// qdot's final line is `scale * accum + sum * bias`.  In this model every
// group's float16 bias is bit for bit the negated float16 scale (setup checks
// this for every packed matrix, as uint16 bit patterns, before the fast path is
// allowed), so bias == -scale exactly and is not loaded: float(-h) == -float(h).
inline float bq_qdot(const device uint8_t* w, thread const float* xt, float s, float sum) {
  float accum = 0;
  for (int i = 0; i < 4; i++) {
    accum += (xt[4 * i] * (w[i] & 0x03) + xt[4 * i + 1] * (w[i] & 0x0c) +
              xt[4 * i + 2] * (w[i] & 0x30) + xt[4 * i + 3] * (w[i] & 0xc0));
  }
  float b = -s;
  return s * accum + sum * b;
}

// ---- MLX unary ops (unary_ops.h)
inline float bq_sigmoid(float x) {
  float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// ---- Walsh-Hadamard transform of 4096 floats by 1024 threads, thread lid
// holding elements 4*lid .. 4*lid+3 in v; writes out[e] = result[e] * scale.
// Butterfly stages (a = lower index, b = upper) -> (a + b, a - b) over strides
// 1, 2, 4, ..., 2048 in ascending order: exactly the pairs and operations of
// MLX's hadamard_n for N=4096 (whatever radix it groups them in), hence the
// same values.  Strides 1, 2 are inside the thread, 4 .. 64 between lanes of
// the SIMD-group (shuffle_xor: the lower lane computes own + partner, the
// upper partner - own), 128 .. 2048 through threadgroup memory.
inline void bq_fwht4096(thread float* v, threadgroup float* buf, uint lid,
                        device float* out, float scale) {
  uint lane = lid & 31;
  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[2] = a0 - a2; v[1] = a1 + a3; v[3] = a1 - a3;
  for (uint m = 1; m < 32; m <<= 1) {
    bool upper = (lane & m) != 0;
    for (int i = 0; i < 4; i++) {
      float p = simd_shuffle_xor(v[i], (ushort)m);
      v[i] = upper ? (p - v[i]) : (v[i] + p);
    }
  }
  for (int i = 0; i < 4; i++) buf[lid * 4 + i] = v[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int h = 128; h <= 512; h <<= 2) {
    int k = lid & (h - 1);
    int j = ((lid - k) << 2) + k;
    float x0 = buf[j], x1 = buf[j + h], x2 = buf[j + 2 * h], x3 = buf[j + 3 * h];
    float b0 = x0 + x1, b1 = x0 - x1, b2 = x2 + x3, b3 = x2 - x3;   // stride h
    buf[j] = b0 + b2; buf[j + 2 * h] = b0 - b2;                    // stride 2h
    buf[j + h] = b1 + b3; buf[j + 3 * h] = b1 - b3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = 0; r < 2; r++) {                                     // stride 2048
    int e = lid + r * 1024;
    float x0 = buf[e], x1 = buf[e + 2048];
    out[e] = (x0 + x1) * scale;
    out[e + 2048] = (x0 - x1) * scale;
  }
}
"""

# ---- qmv over up to three packed matrices sharing one input row --------------
# Every output row is computed exactly as MLX's affine_qmv_fast (T=float,
# bits=2, group 128) computes it: 2 SIMD-groups of 4 rows per threadgroup, each
# lane 16 values of every 512-wide block, blocks accumulated in order, then
# simd_sum.  Scales are read as half and widened: the same float32 values the
# cast that mx.quantized_matmul applies for float32 activations produces.  The
# matrices are only stacked in one launch (each 8-row tile lies in one matrix).
_MQMV_SRC = r"""
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  int row0 = threadgroup_position_in_grid.y * 8 + simd_gid * 4;  // 2 simdgroups x 4 rows
  const device uint32_t* w; const device half* s; int r;
  if (row0 < N0) { w = w0; s = s0; r = row0; }
  else if (row0 < N0 + N1) { w = w1; s = s1; r = row0 - N0; }
  else { w = w2; s = s2; r = row0 - N0 - N1; }
  const int in_w = K / 4, in_g = K / 128;
  float res[4];
  float xt[16];
  for (int q = 0; q < 4; q++) res[q] = 0;
  const device uint8_t* ws = (const device uint8_t*)w + r * in_w + lane * 4;
  const device half* sc = s + r * in_g + lane / 8;
  const device float* xp = x + lane * 16;
  for (int k = 0; k < K; k += 512) {
    float sum = bq_loadx(xp, xt);
    for (int q = 0; q < 4; q++) {
      res[q] += bq_qdot(ws + q * in_w, xt, float(sc[q * in_g]), sum);
    }
    ws += 128; sc += 4; xp += 512;
  }
  for (int q = 0; q < 4; q++) {
    float v = simd_sum(res[q]);
    if (lane == 0) y[row0 + q] = v;
  }
"""

# ---- gate/up projections + swiglu --------------------------------------------
# gate row and up row computed as above (each exactly affine_qmv_fast), then
# mlx_lm's compiled swiglu: silu(g) * u = (g * sigmoid(g)) * u.
_GU_SRC = r"""
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  int row0 = threadgroup_position_in_grid.y * 8 + simd_gid * 4;
  const int in_w = K / 4, in_g = K / 128;
  float rg[4], ru[4];
  float xt[16];
  for (int q = 0; q < 4; q++) { rg[q] = 0; ru[q] = 0; }
  const device uint8_t* wg = (const device uint8_t*)gw + row0 * in_w + lane * 4;
  const device half* sg = gs + row0 * in_g + lane / 8;
  const device uint8_t* wu = (const device uint8_t*)uw + row0 * in_w + lane * 4;
  const device half* su = us + row0 * in_g + lane / 8;
  const device float* xp = x + lane * 16;
  for (int k = 0; k < K; k += 512) {
    float sum = bq_loadx(xp, xt);
    for (int q = 0; q < 4; q++) {
      rg[q] += bq_qdot(wg + q * in_w, xt, float(sg[q * in_g]), sum);
      ru[q] += bq_qdot(wu + q * in_w, xt, float(su[q * in_g]), sum);
    }
    wg += 128; sg += 4; wu += 128; su += 4; xp += 512;
  }
  for (int q = 0; q < 4; q++) {
    float g = simd_sum(rg[q]);
    float u = simd_sum(ru[q]);
    if (lane == 0) {
      float t1 = g * bq_sigmoid(g);
      y[row0 + q] = t1 * u;
    }
  }
"""

# ---- [residual add] + RMSNorm + rotation -------------------------------------
# h_out = h + r (the residual add, float32), then mx.fast.rms_norm(h_out, w, eps)
# reproduced exactly (MLX rms_single_row: 1024 threads x 4 values, per-thread
# sequential sum of squares, simd_sum, sum of the 32 SIMD-group partials by a
# second simd_sum, precise::rsqrt(acc / D + eps), out = w * (x * inv)), then
# bonsai._hadamard: (x * signs), Hadamard transform, * 1/sqrt(4096).
def _norm_rot_src(has_res, write_xn):
    return (r"""
  uint lid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  threadgroup float buf[4096];
  threadgroup float local_sums[32];
  threadgroup float local_inv[1];
  float v[4];
  for (int i = 0; i < 4; i++) {
    int e = lid * 4 + i;
""" + ("    v[i] = h[e] + r[e];\n    h_out[e] = v[i];\n" if has_res else "    v[i] = h[e];\n") + r"""
  }
  float acc = 0;
  for (int i = 0; i < 4; i++) acc += v[i] * v[i];
  acc = simd_sum(acc);
  if (sg == 0) local_sums[lane] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) local_sums[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    acc = simd_sum(local_sums[lane]);
    if (lane == 0) local_inv[0] = metal::precise::rsqrt(acc / 4096 + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = local_inv[0];
  for (int i = 0; i < 4; i++) {
    int e = lid * 4 + i;
    float xn_i = w[e] * static_cast<float>(v[i] * inv);
""" + ("    xn[e] = xn_i;\n" if write_xn else "") + r"""
    v[i] = xn_i * signs[e];
  }
  bq_fwht4096(v, buf, lid, xr, scale);
""")

# ---- rotation only, for inputs that are several 4096 blocks (down_proj) -------
_ROT_SRC = r"""
  uint lid = thread_position_in_threadgroup.x;
  uint blk = threadgroup_position_in_grid.y;
  threadgroup float buf[4096];
  float v[4];
  for (int i = 0; i < 4; i++) {
    int e = blk * 4096 + lid * 4 + i;
    v[i] = x[e] * signs[e];
  }
  bq_fwht4096(v, buf, lid, xr + blk * 4096, scale);
"""

# ---- GatedDeltaNet front: conv1d + silu + q/k normalization + beta, g ---------
# conv_input = [conv_state (3 rows); qkv]; depthwise conv1d (kernel 4) at the
# single output position: acc += x_t * w[c, t] for t = 0..3 (MLX's order);
# silu(x) = x * sigmoid(x) (two MLX ops).  q and k heads (128 channels = one
# SIMD-group of 4 channels per lane) then go through normalize_qk: rms_norm
# without weight (the 32-thread rms_single_row: a simd_sum, then a second
# simd_sum of that value and 31 zeros, which is the value itself), times the
# float32 constants qscale = inv_scale**2, kscale = inv_scale.
# beta = sigmoid(b); g = compute_g: exp(-exp(A_log) * logaddexp(a + dt_bias, 0)).
# The new conv state is conv_input[:, 1:4].
_GDN_A_SRC = r"""
  uint t = thread_position_in_grid.x;        // 0 .. C/4 - 1
  uint lane = thread_index_in_simdgroup;
  int c0 = t * 4;
  float yv[4];
  for (int i = 0; i < 4; i++) {
    int c = c0 + i;
    float x0 = st[c], x1 = st[C + c], x2 = st[2 * C + c], x3 = qkv[c];
    float acc = 0.0f;
    acc += x0 * cw[c * 4 + 0];
    acc += x1 * cw[c * 4 + 1];
    acc += x2 * cw[c * 4 + 2];
    acc += x3 * cw[c * 4 + 3];
    float sgm = bq_sigmoid(acc);
    yv[i] = acc * sgm;
    st_out[c] = x1; st_out[C + c] = x2; st_out[2 * C + c] = x3;
  }
  if (c0 < 2 * KD) {
    float acc = 0;
    for (int i = 0; i < 4; i++) acc += yv[i] * yv[i];
    acc = simd_sum(acc);
    float inv = metal::precise::rsqrt(acc / 128 + qk_eps);
    if (c0 < KD) {
      for (int i = 0; i < 4; i++) q[c0 + i] = qscale * (1.0f * static_cast<float>(yv[i] * inv));
    } else {
      for (int i = 0; i < 4; i++) k[c0 - KD + i] = kscale * (1.0f * static_cast<float>(yv[i] * inv));
    }
  } else {
    for (int i = 0; i < 4; i++) v[c0 - 2 * KD + i] = yv[i];
  }
  if (t < HV) {
    float t0 = a[t] + dt_bias[t];
    float t1;
    if (metal::isnan(t0)) {
      t1 = NAN;
    } else {
      float maxval = metal::max(t0, 0.0f);
      float minval = metal::min(t0, 0.0f);
      t1 = (minval == -INFINITY || maxval == INFINITY) ? maxval
           : (maxval + log1p(metal::exp(minval - maxval)));
    }
    float t2 = metal::precise::exp(A_log[t]);
    g[t] = metal::precise::exp((-t2) * t1);
    beta[t] = bq_sigmoid(b[t]);
  }
"""

# ---- GatedDeltaNet back: RMSNormGated + rotation for out_proj -----------------
# Per head (128 = one SIMD-group): rms_norm(y, w, eps) as the 32-thread
# rms_single_row; precise_swiglu: (z * sigmoid(z)) * normed; then rotation.
_GDN_C_SRC = r"""
  uint lid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  threadgroup float buf[4096];
  float yv[4];
  float acc = 0;
  for (int i = 0; i < 4; i++) { yv[i] = y[lid * 4 + i]; acc += yv[i] * yv[i]; }
  acc = simd_sum(acc);
  float inv = metal::precise::rsqrt(acc / 128 + eps);
  for (int i = 0; i < 4; i++) {
    int e = lid * 4 + i;
    float nv = nw[lane * 4 + i] * static_cast<float>(yv[i] * inv);
    float zz = z[ZOFF + e];          // z sits after the qkv outputs in the same buffer
    float t1 = zz * bq_sigmoid(zz);
    yv[i] = (t1 * nv) * signs[e];
  }
  bq_fwht4096(yv, buf, lid, xr, scale);
"""

# ---- attention back: output * sigmoid(gate), then rotation for o_proj ---------
_ATT_O_SRC = r"""
  uint lid = thread_position_in_threadgroup.x;
  threadgroup float buf[4096];
  float v[4];
  for (int i = 0; i < 4; i++) {
    int e = lid * 4 + i;
    int hh = e / HD, d = e % HD;
    float gg = qp[hh * 2 * HD + HD + d];
    v[i] = (o[e] * bq_sigmoid(gg)) * signs[e];
  }
  bq_fwht4096(v, buf, lid, xr, scale);
"""

# ---- single-query attention (mx.fast.scaled_dot_product_attention, L == 1) ----
# For one query token, no mask, D = V = 256, float32, MLX runs sdpa_vector
# (key length N < 4096) or sdpa_vector_2pass_1 + _2 with blocks = 64
# (N >= 4096).  (Established by bit-for-bit comparison against
# mx.fast.scaled_dot_product_attention over N = 1 .. 40000.)  Both kernels
# compute, for each query head, independent online-softmax partials over fixed
# key subsets (sdpa_vector: SIMD-group s takes keys s, s+32, s+64, ...;
# 2pass_1: block b takes keys b, b+64, b+128, ...), each in key order with the
# same float operations, then combine the partials.  MLX gives every query head
# its own SIMD-group(s) and so reads each key/value row once per query head
# (4x here); our pass 1 lets one SIMD-group compute the same partials for all
# query heads that share the key/value head, reading each row once.  The
# per-head arithmetic (score accumulation, simd_sum, fast::exp updates) is
# MLX's line for line, so the partials are identical, and the combining
# kernels are MLX's own code with the partials loaded into the same lanes.
_SDPA_1P_A_SRC = r"""
  // partials of sdpa_vector: one SIMD-group per (kv head, stream s = MLX's simdgroup)
  constexpr int QK = D / 32;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  int gid = threadgroup_position_in_grid.x * SGS + sg;   // 0 .. KVH*32-1
  int kvh = gid / 32;
  int s = gid % 32;
  float q[G][QK];
  float o[G][QK];
  float mx_[G], se[G];
  for (int h = 0; h < G; h++) {
    const device float* qp = queries + (kvh * G + h) * D + lane * QK;
    for (int j = 0; j < QK; j++) { q[h][j] = static_cast<float>(scale) * qp[j]; o[h][j] = 0; }
    mx_[h] = -FLT_MAX; se[h] = 0;                 // Limits<float>::finite_min, 0
  }
  const device float* kp = keys + kvh * hs + s * D + lane * QK;
  const device float* vp = values + kvh * hs + s * D + lane * QK;
  for (int i = s; i < N; i += 32) {
    float k[QK], v[QK];
    for (int j = 0; j < QK; j++) k[j] = kp[j];
    for (int j = 0; j < QK; j++) v[j] = vp[j];
    for (int h = 0; h < G; h++) {
      float score = 0;
      for (int j = 0; j < QK; j++) score += q[h][j] * k[j];
      score = simd_sum(score);
      float new_max = max(mx_[h], score);
      float factor = fast::exp(mx_[h] - new_max);
      float exp_score = fast::exp(score - new_max);
      mx_[h] = new_max;
      se[h] = se[h] * factor + exp_score;
      for (int j = 0; j < QK; j++) o[h][j] = o[h][j] * factor + exp_score * v[j];
    }
    kp += 32 * D; vp += 32 * D;
  }
  for (int h = 0; h < G; h++) {
    int qh = kvh * G + h;
    if (lane == 0) { pmax[qh * 32 + s] = mx_[h]; psum[qh * 32 + s] = se[h]; }
    for (int j = 0; j < QK; j++) po[(qh * 32 + s) * D + lane * QK + j] = o[h][j];
  }
"""
_SDPA_1P_B_SRC = r"""
  // sdpa_vector's final combination; one threadgroup of 32 SIMD-groups per
  // query head, SIMD-group g / lane l as in MLX (lane l = stream l).
  constexpr int QK = D / 32;
  uint lane = thread_index_in_simdgroup;
  uint g = simdgroup_index_in_threadgroup;
  int qh = threadgroup_position_in_grid.x;
  float max_score = pmax[qh * 32 + lane];
  float new_max = simd_max(max_score);
  float factor = fast::exp(max_score - new_max);
  float sum_exp_score = simd_sum(psum[qh * 32 + lane] * factor);
  for (int i = 0; i < QK; i++) {
    float val = po[(qh * 32 + lane) * D + g * QK + i];
    float oi = simd_sum(val * factor);
    oi = sum_exp_score == 0 ? oi : (oi / sum_exp_score);
    if (lane == 0) out[qh * D + g * QK + i] = oi;
  }
"""
_SDPA_2P_1_SRC = r"""
  // partials of sdpa_vector_2pass_1 (blocks = BLOCKS): one SIMD-group per
  // (kv head, block); block b takes keys b, b + BLOCKS, ... in order.  (MLX's
  // TK = 4 prefetch only groups the loads; the keys are processed in the same
  // order with the same operations.)
  constexpr int QK = D / 32;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  int gid = threadgroup_position_in_grid.x * SGS + sg;
  int kvh = gid / BLOCKS;
  int block_idx = gid % BLOCKS;
  float q[G][QK]; float o[G][QK]; float mxs[G]; float se[G];
  for (int h = 0; h < G; h++) {
    const device float* qp = queries + (kvh * G + h) * D + lane * QK;
    for (int j = 0; j < QK; j++) { q[h][j] = static_cast<float>(scale) * qp[j]; o[h][j] = 0; }
    mxs[h] = -FLT_MAX; se[h] = 0;
  }
  const device float* kp = keys + kvh * hs + block_idx * D + lane * QK;
  const device float* vp = values + kvh * hs + block_idx * D + lane * QK;
  for (int i = block_idx; i < N; i += BLOCKS) {
    float k[QK], v[QK];
    for (int j = 0; j < QK; j++) k[j] = kp[j];
    for (int j = 0; j < QK; j++) v[j] = vp[j];
    for (int h = 0; h < G; h++) {
      float score = 0;
      for (int j = 0; j < QK; j++) score += q[h][j] * k[j];
      score = simd_sum(score);
      float new_max = max(mxs[h], score);
      float factor = fast::exp(mxs[h] - new_max);
      float exp_score = fast::exp(score - new_max);
      mxs[h] = new_max;
      se[h] = se[h] * factor + exp_score;
      for (int j = 0; j < QK; j++) o[h][j] = o[h][j] * factor + exp_score * v[j];
    }
    kp += BLOCKS * D; vp += BLOCKS * D;
  }
  for (int h = 0; h < G; h++) {
    int qh = kvh * G + h;
    if (lane == 0) { sums[qh * BLOCKS + block_idx] = se[h]; maxs[qh * BLOCKS + block_idx] = mxs[h]; }
    for (int j = 0; j < QK; j++) part[(qh * BLOCKS + block_idx) * D + lane * QK + j] = o[h][j];
  }
"""
_SDPA_2P_2_SRC = r"""
  // sdpa_vector_2pass_2, MLX's code (one threadgroup of 32 SIMD-groups per head)
  constexpr int BN = 32; constexpr int BD = 32; constexpr int E = D / BD;
  uint simd_lid = thread_index_in_simdgroup; uint simd_gid = simdgroup_index_in_threadgroup;
  int head_idx = threadgroup_position_in_grid.x;
  float o[E]; for (int i = 0; i < E; i++) o[i] = 0;
  threadgroup float outputs[BN * BD];
  const device float* partials = part + head_idx * BLOCKS * D + simd_gid * D + simd_lid * E;
  const device float* sm = sums + head_idx * BLOCKS;
  const device float* mm = maxs + head_idx * BLOCKS;
  device float* op = out + head_idx * D + simd_gid * E;
  float sum_exp_score = 0.0; float max_score = -FLT_MAX;
  for (int b = 0; b < BLOCKS / BN; ++b) max_score = max(max_score, mm[simd_lid + BN * b]);
  max_score = simd_max(max_score);
  for (int b = 0; b < BLOCKS / BN; ++b) {
    float factor = fast::exp(mm[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sm[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);
  for (int b = 0; b < BLOCKS / BN; ++b) {
    float factor = fast::exp(mm[simd_gid] - max_score);
    for (int i = 0; i < E; i++) o[i] += factor * static_cast<float>(partials[i]);
    mm += BN; sm += BN; partials += BN * D;
  }
  for (int i = 0; i < E; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_lid == 0) for (int i = 0; i < E; i++) op[i] = o[i];
"""

_K = {}


def _kernel(name, inputs, outputs, src):
    if name not in _K:
        _K[name] = mx.fast.metal_kernel(
            name="bonsai_" + name, input_names=inputs, output_names=outputs,
            source=src, header=_COMMON,
        )
    return _K[name]


def _mqmv(mods, x):
    """Stacked outputs of Packed-projection matmuls of the rotated row x
    (shape (4096,) or (K,)) for 1 to 3 packed modules: [y_0 | y_1 | y_2]."""
    K = x.shape[-1]
    Ns = [m.weight.shape[0] for m in mods]
    full = list(mods) + [mods[0]] * (3 - len(mods))
    Ns3 = Ns + [0] * (3 - len(Ns))
    k = _kernel("mqmv", ["w0", "s0", "w1", "s1", "w2", "s2",
                         "x", "K", "N0", "N1"], ["y"], _MQMV_SRC)
    ins = []
    for m in full:
        ins += [m.weight, m.scales]   # biases == -scales (checked in setup)
    total = sum(Ns)
    return k(inputs=ins + [x, K, Ns3[0], Ns3[1]], grid=(64, total // 8, 1),
             threadgroup=(64, 1, 1), output_shapes=[(total,)],
             output_dtypes=[mx.float32])[0]


def _gu(mg, mu, x):
    """swiglu(gate_proj(x), up_proj(x)) for the rotated row x."""
    N = mg.weight.shape[0]
    k = _kernel("gu", ["gw", "gs", "uw", "us", "x", "K"], ["y"], _GU_SRC)
    return k(inputs=[mg.weight, mg.scales, mu.weight, mu.scales, x, x.shape[-1]],
             grid=(64, N // 8, 1), threadgroup=(64, 1, 1),
             output_shapes=[(N,)], output_dtypes=[mx.float32])[0]


_SCALE4096 = None


def _norm_rot(h, r, w, eps, signs, write_xn):
    """[h + r], rms_norm(., w, eps), and its rotation by signs (block 4096)."""
    has_res = r is not None
    name = f"normrot_{int(has_res)}{int(write_xn)}"
    ins = ["h"] + (["r"] if has_res else []) + ["w", "signs", "eps", "scale"]
    outs = (["h_out"] if has_res else []) + (["xn"] if write_xn else []) + ["xr"]
    k = _kernel(name, ins, outs, _norm_rot_src(has_res, write_xn))
    args = [h] + ([r] if has_res else []) + [w, signs, eps, _SCALE4096]
    res = k(inputs=args, grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[(4096,)] * len(outs), output_dtypes=[mx.float32] * len(outs))
    res = list(res)
    h_out = res.pop(0) if has_res else h
    xn = res.pop(0) if write_xn else None
    return h_out, xn, res[0]


def _rot(x, signs):
    """bonsai._hadamard(x, signs, 4096) for x of n*4096 float32 values."""
    n = x.shape[-1] // 4096
    k = _kernel("rot", ["x", "signs", "scale"], ["xr"], _ROT_SRC)
    return k(inputs=[x, signs, _SCALE4096], grid=(1024, n, 1), threadgroup=(1024, 1, 1),
             output_shapes=[(n * 4096,)], output_dtypes=[mx.float32])[0]


def _gdn_layer(la, P, xn, xr, cache):
    """qwen3_5.GatedDeltaNet.__call__ (S == 1, no mask) from the normalized
    input xn and its rotation xr; returns the layer output (4096,)."""
    buf = _mqmv([la.in_proj_qkv, la.in_proj_z], xr)   # [qkv (8192) | z (4096)]
    x3 = xn.reshape(1, 1, -1)
    b = la.in_proj_b(x3)
    a = la.in_proj_a(x3)
    C = la.conv_dim
    if cache[0] is not None:
        conv_state = cache[0]
    else:
        conv_state = mx.zeros((1, la.conv_kernel_size - 1, C), dtype=mx.float32)
    k = _kernel("gdn_a", ["st", "qkv", "cw", "a", "b", "dt_bias", "A_log",
                          "qscale", "kscale", "qk_eps", "C", "KD", "HV"],
                ["q", "k", "v", "g", "beta", "st_out"], _GDN_A_SRC)
    KD, HV = la.key_dim, la.num_v_heads
    q, kk, v, g, beta, st_new = k(
        inputs=[conv_state, buf, P["conv_w"], a, b, la.dt_bias, la.A_log,
                P["qscale"], P["kscale"], P["qk_eps"], C, KD, HV],
        grid=(C // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, la.num_k_heads, la.head_k_dim),
                       (1, 1, la.num_k_heads, la.head_k_dim),
                       (1, 1, HV, la.head_v_dim), (1, 1, HV), (1, 1, HV),
                       (1, la.conv_kernel_size - 1, C)],
        output_dtypes=[mx.float32] * 6)
    cache[0] = st_new
    state = cache[1] if cache else None
    if state is None:
        state = mx.zeros((1, HV, la.head_v_dim, la.head_k_dim), dtype=mx.float32)
    out, state = _gated_delta_kernel(q, kk, v, g, beta, state, None)
    cache[1] = state
    cache.advance(1)
    kc = _kernel("gdn_c", ["y", "z", "nw", "signs", "eps", "scale"], ["xr"], _GDN_C_SRC)
    xo = kc(inputs=[out, buf, la.norm.weight, la.out_proj.signs, P["norm_eps"], _SCALE4096],
            template=[("ZOFF", C)],   # buf = [qkv (C values) | z]
            grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[(4096,)], output_dtypes=[mx.float32])[0]
    return _mqmv([la.out_proj], xo)


_SDPA_MAX_N = 40000   # key lengths checked against MLX (1-pass below 4096, 2-pass blocks=64 above)


def _sdpa1(queries, keys, values, cache, scale):
    """mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale,
    mask=None) for one query token; keys/values are the cache's views
    cache.keys[..., :N, :], whose full buffers the kernels read directly."""
    B, H, L, D = queries.shape
    kb, vb = cache.keys, cache.values
    N = cache.offset
    ok = (B == 1 and L == 1 and D == 256 and queries.dtype == mx.float32
          and kb is not None and kb.dtype == mx.float32 and vb.dtype == mx.float32
          and kb.shape == vb.shape and kb.ndim == 4 and kb.shape[0] == 1
          and kb.shape[3] == D and H % kb.shape[1] == 0 and 0 < N <= kb.shape[2]
          and N <= _SDPA_MAX_N and keys.shape[2] == N and values.shape[2] == N
          and H // kb.shape[1] == 4)
    if not ok:
        return mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask=None)
    KVH, cap = kb.shape[1], kb.shape[2]
    G = H // KVH
    hs = cap * D
    if N < 4096:
        sgs = 4
        ka = _kernel("sdpa1p_a", ["queries", "keys", "values", "scale", "N", "hs"],
                     ["pmax", "psum", "po"], _SDPA_1P_A_SRC)
        pmax, psum, po = ka(
            inputs=[queries, kb, vb, scale, N, hs],
            template=[("G", G), ("D", D), ("SGS", sgs)],
            grid=(32 * sgs * (KVH * 32 // sgs), 1, 1), threadgroup=(32 * sgs, 1, 1),
            output_shapes=[(H * 32,), (H * 32,), (H * 32 * D,)],
            output_dtypes=[mx.float32] * 3)
        kb2 = _kernel("sdpa1p_b", ["pmax", "psum", "po"], ["out"], _SDPA_1P_B_SRC)
        return kb2(inputs=[pmax, psum, po], template=[("D", D)],
                   grid=(1024 * H, 1, 1), threadgroup=(1024, 1, 1),
                   output_shapes=[(1, H, 1, D)], output_dtypes=[mx.float32])[0]
    blocks, sgs = 64, 2
    k1 = _kernel("sdpa2p_1", ["queries", "keys", "values", "scale", "N", "hs"],
                 ["part", "sums", "maxs"], _SDPA_2P_1_SRC)
    part, sums, maxs = k1(
        inputs=[queries, kb, vb, scale, N, hs],
        template=[("G", G), ("D", D), ("BLOCKS", blocks), ("SGS", sgs)],
        grid=(32 * sgs * (KVH * blocks // sgs), 1, 1), threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(H * blocks * D,), (H * blocks,), (H * blocks,)],
        output_dtypes=[mx.float32] * 3)
    k2 = _kernel("sdpa2p_2", ["part", "sums", "maxs"], ["out"], _SDPA_2P_2_SRC)
    return k2(inputs=[part, sums, maxs], template=[("D", D), ("BLOCKS", blocks)],
              grid=(1024 * H, 1, 1), threadgroup=(1024, 1, 1),
              output_shapes=[(1, H, 1, D)], output_dtypes=[mx.float32])[0]


def _attn_layer(at, P, xr, cache):
    """qwen3_next.Qwen3NextAttention.__call__ (L == 1, no mask) from the
    rotated normalized input xr; returns the layer output (4096,)."""
    B, L = 1, 1
    nq = at.q_proj.weight.shape[0]
    nk = at.k_proj.weight.shape[0]
    buf = _mqmv([at.q_proj, at.k_proj, at.v_proj], xr)  # [q_proj | k_proj | v_proj]
    q_proj_output = buf[:nq].reshape(B, L, nq)
    queries, gate = mx.split(
        q_proj_output.reshape(B, L, at.num_attention_heads, -1), 2, axis=-1)
    keys = buf[nq:nq + nk].reshape(B, L, nk)
    values = buf[nq + nk:].reshape(B, L, nk)
    queries = at.q_norm(queries).transpose(0, 2, 1, 3)
    keys = at.k_norm(keys.reshape(B, L, at.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, at.num_key_value_heads, -1).transpose(0, 2, 1, 3)
    queries = at.rope(queries, offset=cache.offset)
    keys = at.rope(keys, offset=cache.offset)
    keys, values = cache.update_and_fetch(keys, values)
    output = _sdpa1(queries, keys, values, cache, at.scale)
    output = output.transpose(0, 2, 1, 3).reshape(-1)
    k = _kernel("att_o", ["o", "qp", "signs", "scale", "HD"], ["xr"], _ATT_O_SRC)
    xo = k(inputs=[output, buf, at.o_proj.signs, _SCALE4096, at.head_dim],
           grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
           output_shapes=[(4096,)], output_dtypes=[mx.float32])[0]
    return _mqmv([at.o_proj], xo)


def _decode_step(H, tokens, cache):
    """H["model"](tokens[None], cache=cache) for one token, same result."""
    model = H["model"]
    inner = model.model
    inputs = tokens[None]
    if not H["fast"]:
        return model(inputs, cache=cache)
    h = inner.embed_tokens(inputs)
    fa_mask = create_attention_mask(h, cache[inner.fa_idx])
    ssm_mask = create_ssm_mask(h, cache[inner.ssm_idx])
    if fa_mask is not None or ssm_mask is not None or h.dtype not in (mx.float16, mx.float32):
        return model(inputs, cache=cache)  # not a plain decode step
    for c, layer in zip(cache, inner.layers):
        if layer.is_linear:
            plain = type(c) is ArraysCache and c.lengths is None and c.left_padding is None
        else:
            plain = type(c) is KVCache
        if not plain:   # batched/quantized caches: not what the kernels were written for
            return model(inputs, cache=cache)
    # f16 -> f32 is exact; the original promotes the embedding the same way in
    # the first rms_norm and the first residual add.
    h = h.astype(mx.float32).reshape(-1)
    r = None
    for layer, c, P in zip(inner.layers, cache, H["layers"]):
        ln = layer.input_layernorm
        if layer.is_linear:
            la = layer.linear_attn
            h, xn, xr = _norm_rot(h, r, ln.weight, P["in_eps"], la.in_proj_qkv.signs, True)
            r = _gdn_layer(la, P, xn, xr, c)
        else:
            at = layer.self_attn
            h, _, xr = _norm_rot(h, r, ln.weight, P["in_eps"], at.q_proj.signs, False)
            r = _attn_layer(at, P, xr, c)
        mlp = layer.mlp
        h, _, xr = _norm_rot(h, r, layer.post_attention_layernorm.weight, P["post_eps"],
                             mlp.gate_proj.signs, False)
        act = _gu(mlp.gate_proj, mlp.up_proj, xr)
        r = _mqmv([mlp.down_proj], _rot(act, mlp.down_proj.signs))
    _, _, xr = _norm_rot(h, r, inner.norm.weight, H["final_eps"], model.lm_head.signs, False)
    return _mqmv([model.lm_head], xr).reshape(1, 1, -1)


def _check_fast(model):
    """Is the model the one the fused kernels were written for?"""
    inner = model.model
    packed = [m for _, m in model.named_modules() if isinstance(m, bonsai.Packed)]
    for m in packed:
        if m.embedding:
            continue
        if not (m.weight.dtype == mx.uint32 and m.scales.dtype == mx.float16
                and m.biases.dtype == mx.float16 and m.block == 4096
                and m.signs is not None and m.signs.dtype == mx.float32
                and m.weight.shape[0] % 8 == 0 and (m.weight.shape[1] * 16) % 4096 == 0
                and m.scales.shape[1] * 128 == m.weight.shape[1] * 16
                and m.biases.shape == m.scales.shape):
            return False
        # The kernels use bias = -scale instead of loading the biases: require
        # it bit for bit (uint16 patterns, so +0/-0 or NaN payloads can't slip by).
        neg = (-m.scales).view(mx.uint16)
        if not mx.array_equal(neg, m.biases.view(mx.uint16)).item():
            return False
    if not isinstance(model.lm_head, bonsai.Packed) or model.lm_head.weight.shape[1] * 16 != 4096:
        return False
    for norm in [inner.norm] + [l.input_layernorm for l in inner.layers] + \
            [l.post_attention_layernorm for l in inner.layers]:
        if not (isinstance(norm, nn.RMSNorm) and norm.weight.shape == (4096,)
                and norm.weight.dtype == mx.float32):
            return False
    for l in inner.layers:
        mlp = l.mlp
        if not all(isinstance(getattr(mlp, n, None), bonsai.Packed)
                   for n in ("gate_proj", "up_proj", "down_proj")):
            return False
        if not (mx.array_equal(mlp.gate_proj.signs, mlp.up_proj.signs).item()
                and mlp.down_proj.weight.shape[0] == 4096
                and mlp.gate_proj.weight.shape[1] * 16 == 4096):
            return False
        if l.is_linear:
            la = l.linear_attn
            if not (isinstance(la.in_proj_qkv, bonsai.Packed) and isinstance(la.in_proj_z, bonsai.Packed)
                    and isinstance(la.out_proj, bonsai.Packed)
                    and mx.array_equal(la.in_proj_qkv.signs, la.in_proj_z.signs).item()
                    and la.head_k_dim == 128 and la.head_v_dim == 128
                    and la.key_dim * 2 + la.value_dim == la.conv_dim
                    and la.in_proj_qkv.weight.shape[0] == la.conv_dim == 8192
                    and la.in_proj_z.weight.shape[0] == la.value_dim == 4096
                    and la.conv_kernel_size == 4
                    and la.conv1d.weight.shape == (la.conv_dim, 4, 1)
                    and la.conv1d.weight.dtype == mx.float32
                    and la.norm.weight.shape == (128,) and la.norm.weight.dtype == mx.float32
                    and la.A_log.dtype == mx.float32 and la.dt_bias.dtype == mx.float32
                    and la.in_proj_a.weight.dtype == mx.float32
                    and la.in_proj_b.weight.dtype == mx.float32
                    and la.num_v_heads % la.num_k_heads == 0
                    and la.num_v_heads <= la.conv_dim // 4
                    and not la.training and la.sharding_group is None):
                return False
        else:
            at = l.self_attn
            if not (all(isinstance(getattr(at, n), bonsai.Packed)
                        for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
                    and mx.array_equal(at.q_proj.signs, at.k_proj.signs).item()
                    and mx.array_equal(at.q_proj.signs, at.v_proj.signs).item()
                    and at.num_attention_heads * at.head_dim == 4096
                    and at.q_proj.weight.shape[0] == 2 * 4096):
                return False
    return (inner.pipeline_size == 1 and getattr(model, "sharding_group", None) is None
            and not model.args.tie_word_embeddings)


def setup(model, helpers=None):
    global _SCALE4096
    model = getattr(model, "parts", [model])[0]
    _SCALE4096 = 1 / math.sqrt(4096)  # bonsai's scale (1/64; float32 in the kernel, as in MLX)
    H = {"model": model, "fast": False}
    try:
        H["fast"] = bool(_check_fast(model))
    except Exception:
        H["fast"] = False
    if not H["fast"]:
        return H
    layers = []
    for l in model.model.layers:
        P = {"in_eps": float(l.input_layernorm.eps), "post_eps": float(l.post_attention_layernorm.eps)}
        if l.is_linear:
            la = l.linear_attn
            inv_scale = la.head_k_dim ** -0.5          # as normalize_qk computes it
            P["qscale"] = float(inv_scale ** 2)
            P["kscale"] = float(inv_scale)
            P["qk_eps"] = float(1e-6 * inv_scale ** 2)
            P["norm_eps"] = float(la.norm.eps)
            P["conv_w"] = la.conv1d.weight              # (C, 4, 1): w[c, t] at c * 4 + t
        layers.append(P)
    H["layers"] = layers
    H["final_eps"] = float(model.model.norm.eps)
    mx.eval([v for P in layers for v in P.values() if isinstance(v, mx.array)])
    _warm_up(H)
    return H


def _warm_up(H):
    """Compile, once, the GPU kernels a call will use (our Metal kernels and
    MLX's own) by running the model on a throwaway cache: two short prompt
    prefills and two decode steps, plus the long-context attention kernels on
    zeros.  Nothing observable changes: the model is only read, the caches
    are discarded, and no random numbers are drawn (the sampler is left out)."""
    model = H["model"]
    try:
        with mx.stream(generation_stream):
            for n in (64, 7):   # aligned and unaligned prefill matmul variants
                cache = make_prompt_cache(model)
                model(mx.arange(n)[None], cache=cache)
                mx.eval([c.state for c in cache])
            for t in (7, 8):
                mx.eval(_decode_step(H, mx.array([t]), cache))
            # the long-context attention kernels (key length >= 4096)
            at = next(l.self_attn for l in model.model.layers if not l.is_linear)
            kv = KVCache()
            z = mx.zeros((1, at.num_key_value_heads, 4096, at.head_dim), dtype=mx.float32)
            ks, vs = kv.update_and_fetch(z, z)
            q = mx.zeros((1, at.num_attention_heads, 1, at.head_dim), dtype=mx.float32)
            mx.eval(_sdpa1(q, ks, vs, kv, at.scale))
            del cache, kv, z, ks, vs, q
    except Exception:
        pass   # only a warm-up: the kernels compile on first use instead
    mx.clear_cache()
# ----------------------------------------------------------------------------
# send
# ----------------------------------------------------------------------------


def send(self, user_text, helpers=None):
    """Stream the reply as (kind, text) chunks, kind is "think" or "answer".

    The assistant message is added to the history when the generator finishes
    or is closed early (e.g. Ctrl-C), so a partial reply is kept.
    """
    start = time.perf_counter()
    self.stats = stats = TurnStats()
    self.messages.append({"role": "user", "content": user_text})

    history = self._render(add_generation_prompt=False)
    prompt = self._render(add_generation_prompt=True)
    assert prompt[: len(history)] == history

    n = len(self._cached_tokens)
    if self._cache is not None and history[:n] == self._cached_tokens:
        cache = self._cache
    else:
        cache, n = make_prompt_cache(self.model), 0
    self._prefill(history[n:], cache)
    self._cache, self._cached_tokens = copy.deepcopy(cache), history
    stats.cached_tokens, stats.prompt_tokens = n, len(prompt) - n

    cfg = SAMPLING[self.think]
    sampler = make_sampler(temp=cfg["temp"], top_p=cfg["top_p"], top_k=cfg["top_k"])
    sampler = _faster_sampler(sampler, cfg["temp"], cfg["top_p"], cfg["top_k"])
    processors = make_logits_processors(presence_penalty=cfg["presence_penalty"])

    H = helpers
    if H is None or H.get("model") is not self.model:
        H = setup(self.model)

    thinking = self.think  # the prompt already opened <think>
    reasoning, answer = [], []
    try:
        for r in _stream_generate(
            H, self.model, self.tokenizer, prompt[len(history):],
            max_tokens=cfg["max_tokens"], sampler=sampler,
            logits_processors=processors, prompt_cache=cache,
        ):
            if r.generation_tokens == 1:
                stats.ttft = time.perf_counter() - start
            stats.generated_tokens, stats.gen_tps = r.generation_tokens, r.generation_tps
            stats.finish_reason = r.finish_reason or ""
            text = r.text
            if thinking and "</think>" in text:
                head, text = text.split("</think>", 1)
                if head:
                    reasoning.append(head)
                    yield "think", head
                thinking = False
                text = text.lstrip("\n")
            if not text:
                continue
            (reasoning if thinking else answer).append(text)
            yield ("think" if thinking else "answer"), text
    finally:
        stats.total = time.perf_counter() - start
        self.messages.append({"role": "assistant", "content": "".join(answer).strip()})


class _Resp:
    __slots__ = ("text", "generation_tokens", "generation_tps", "finish_reason")

    def __init__(self, text, generation_tokens, generation_tps, finish_reason):
        self.text = text
        self.generation_tokens = generation_tokens
        self.generation_tps = generation_tps
        self.finish_reason = finish_reason


def _top_p_top_k_categorical(logprobs, temp, top_p, top_k):
    """make_sampler(temp, top_p, top_k)(logprobs): apply_top_p, then apply_top_k,
    then categorical_sampling, with the same results and the same random draw.

    apply_top_p below is mlx_lm's, op for op (the compiled original fuses the
    elementwise ops, which does not change their float32 results).  It sorts the
    row; we reuse that sorted row for top-k instead of apply_top_k's
    argpartition.  apply_top_k keeps the first top_k entries of a stable
    ascending argsort of -lp1 (MLX's argpartition on the GPU is its merge
    argsort, which keeps equal keys in index order), i.e. every entry larger
    than the top_k-th largest value vk, plus, among entries equal to vk, those
    with the lowest indices until top_k are kept; everything else becomes -inf.
    vk is the top_k-th largest of lp1: the top_k-th largest of the row if it
    survives top-p, else -inf (then every finite entry is kept, as in the
    original, where only -inf entries are dropped).  The kept values are
    untouched, the others are the same -inf, so the row handed to the
    original compiled categorical_sampling is identical, and so is its key.
    """
    sorted_logprobs = mx.sort(logprobs, axis=-1)
    sorted_probs = mx.exp(sorted_logprobs.astype(mx.float32))
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    total_mass = mass_above[..., :1] + sorted_probs[..., :1]
    num_dropped = (mass_above >= top_p * total_mass).sum(axis=-1, keepdims=True)
    threshold = mx.take_along_axis(sorted_logprobs, num_dropped, axis=-1)
    lp1 = mx.where(logprobs < threshold, -float("inf"), logprobs)

    n = logprobs.shape[-1]
    vk = sorted_logprobs[..., n - top_k:n - top_k + 1]
    vk = mx.where(vk >= threshold, vk, -float("inf"))
    gt = lp1 > vk
    eq = lp1 == vk
    need = top_k - gt.sum(axis=-1, keepdims=True)
    keep = gt | (eq & (mx.cumsum(eq.astype(mx.int32), axis=-1) <= need))
    lp2 = mx.where(keep, lp1, mx.array(-float("inf"), logprobs.dtype))
    return _categorical_sampling(lp2, temp)


def _faster_sampler(sampler, temp, top_p, top_k):
    """The sampler make_sampler(temp=..., top_p=..., top_k=...) built, for the
    settings _top_p_top_k_categorical covers (the chain [top_p, top_k] then
    categorical); anything else keeps the original sampler."""
    if not (isinstance(temp, (int, float)) and temp > 0
            and isinstance(top_p, (int, float)) and 0 < top_p < 1.0
            and isinstance(top_k, int) and top_k > 0):
        return sampler

    def fast(logprobs):
        n = logprobs.shape[-1]
        if not (top_k < n and logprobs.ndim == 2 and logprobs.dtype == mx.float32):
            return sampler(logprobs)
        return _top_p_top_k_categorical(logprobs, temp, top_p, top_k)

    return fast


def _stream_generate(H, model, tokenizer, prompt, max_tokens, sampler,
                     logits_processors, prompt_cache):
    """mlx_lm.stream_generate + generate_step (no draft model, no kv quantization,
    prefill_step_size 2048), yielding the fields send() reads."""
    stream = generation_stream
    prompt = mx.array(prompt)
    detokenizer = tokenizer.detokenizer
    eos = tokenizer.eos_token_ids
    tokens = None

    def _step(input_tokens):
        nonlocal tokens
        with mx.stream(stream):
            if input_tokens.shape[0] == 1:
                logits = _decode_step(H, input_tokens, prompt_cache)
            else:
                logits = model(input_tokens[None], cache=prompt_cache)
            # Two separate array objects viewing the same row: the presence
            # penalty processor assigns into its argument in place
            # (`logits[:, tokens] -= penalty` rebinds that object's value), so
            # the row handed to chose() must be a different object.
            raw = logits[:, -1, :]
            logits = logits[:, -1, :]
            if logits_processors and len(input_tokens) > 0:
                tokens = (
                    mx.concat([tokens, input_tokens]) if tokens is not None else input_tokens
                )
                for processor in logits_processors:
                    logits = processor(tokens, logits)
            logprobs = logits - mx.logsumexp(logits, keepdims=True)
            sampled = sampler(logprobs)
            return sampled, logprobs.squeeze(0), raw

    with wired_limit(model, [stream]):
        tic = time.perf_counter()
        with mx.stream(stream):
            total_prompt_tokens = len(prompt)
            processed_n = 0
            while total_prompt_tokens - processed_n > 1:
                remaining = (total_prompt_tokens - processed_n) - 1
                n_to_process = min(2048, remaining)
                processed = prompt[:n_to_process]
                model(processed[None], cache=prompt_cache)
                mx.eval([c.state for c in prompt_cache])
                if logits_processors and len(processed) > 0:
                    tokens = mx.concat([tokens, processed]) if tokens is not None else processed
                processed_n += n_to_process
                prompt = prompt[n_to_process:]
                mx.clear_cache()

            y, logprobs, raw = _step(prompt)
            mx.async_eval(y, logprobs)

        n = 0
        while True:
            if n != max_tokens:
                next_y, next_logprobs, next_raw = _step(y)
                mx.async_eval(next_y, next_logprobs)
            if n == 0:
                mx.eval(y)
                tic = time.perf_counter()
            if n == max_tokens:
                break
            token = y.item()
            chose(raw)  # the logits row this token was sampled from
            if token in eos:
                break
            detokenizer.add_token(token)
            if (n + 1) == max_tokens:
                break
            yield _Resp(detokenizer.last_segment, n + 1,
                        (n + 1) / (time.perf_counter() - tic), None)
            if n % 256 == 0:
                mx.clear_cache()
            y, logprobs, raw = next_y, next_logprobs, next_raw
            n += 1

        detokenizer.finalize()
        yield _Resp(detokenizer.last_segment, n + 1,
                    (n + 1) / (time.perf_counter() - tic),
                    "stop" if token in eos else "length")
