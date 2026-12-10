# target: /Users/ec2-user/free5/gemma/chat.py:Chat.send
# written as: 6a0208cdcfac0c9a
"""Faster Chat.send for Gemma 4 26B-A4B (4-bit) on MLX: the same messages,
prefill, sampling and streamed chunks as the original; the one-token decode
steps and the sampler run kernels that do exactly MLX's arithmetic.

What changes and why every result is bit-identical
--------------------------------------------------
1. Generation loop (`_generate`): MLX-LM's stream_generate + generate_step
   transcribed line for line (same model calls, same logits row, same
   logsumexp, one sampler call per step in the same order, same detokenizer,
   same yielded chunks). Like the original it computes one step past the final
   token (generate_step runs a step ahead, before the previous token is
   known); that step's sampler call advances MLX's global RNG key, so it is
   kept. Prompt chunks (several tokens) go through the model's own __call__.

2. One-token steps (`_decode_forward`): the model's own forward pass for one
   token (Gemma4TextModel / DecoderLayer / Attention / MLP / Router / Experts
   __call__ code, op for op, using the model's own modules and weights). Some
   ops run in kernels below that reproduce MLX's kernels' arithmetic exactly
   (same per-thread operation order, same simd_sum / reduction structure,
   same float expressions and bf16 roundings), several ops per launch:

   a. Attention of the global layers (head dim 512) over >= 1024 keys
      (`_fast_sdpa`): MLX's 2-pass sdpa_vector chains, MLX's block count and
      second pass; K/V rows staged once per threadgroup (MLX's first pass is
      slow at this head dim).
   b. 4-bit projections with K % 512 != 0 (MLP 2816->2112->2816, experts
      2816->704->2816): MLX's qmv_impl per-lane loop (`bc_qmv_partials`);
      gate+up+GeGLU in one launch, expert down projection + MLX's weighted
      sum over the 8 experts in one launch.
   d. Layer tails: MLX's rms_norm (rms_single_row) for the post-attention /
      pre-FFN / router / post-FFN / next-input norms, with the residual adds
      and layer scale, in two launches per layer.
   e. Router: 8-bit scores (MLX's qmv_fast layout), argpartition top-8 (=
      stable argsort order), MLX's softmax, per-expert scale, one launch.
   f. Attention inputs: q/k/v projections (qmv_impl) in one launch; q/k/v
      RMSNorms and RoPE (MLX's rope kernel) in one launch.
   Each section says how it was checked (bit-equal outputs against the
   model's own ops on real weights; tens of thousands to millions of values).

3. Sampling (g.): the app's make_sampler(temp, top_p, top_k) chain gives the
   same token with the same RNG use, computed without its two full sorts.

Anything outside what was verified (another model layout or sampler, other
quantization, a mask, more than 32768 keys) runs the model's / MLX's own op.
"""
chose = globals().get("chose") or (lambda logits: logits)   # hands each token's scores to a backcountry job's checks; in your app it does nothing

import math

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models.gemma4_text as _gemma4_text
import mlx_lm.models.rope_utils as _rope_utils
import mlx_lm.sample_utils as _sample_utils
from mlx_lm.generate import generation_stream, wired_limit
from mlx_lm.tokenizer_utils import TokenizerWrapper

# ---------------------------------------------------------------------------
# a. Decode attention over >= 1024 keys
# ---------------------------------------------------------------------------

# Pass 1: per (query head, block) chain, as MLX's sdpa_vector_2pass_1: keys
# i = block, block + BLOCKS, ... in order; lane l holds elements 16l..16l+15
# of q (times scale), k and v; per key score = simd_sum(sum_j q_j k_j),
# online softmax with fast::exp, o_j = o_j * factor + exp_score * v_j;
# partials stored as T. MLX prefetches TK keys into registers per simdgroup;
# here the threadgroup (the G query heads of one kv head) stages TK keys at a
# time into threadgroup memory (double-buffered: the next TK keys load while
# these are used), so each K/V row is read once per threadgroup. When and
# where loads happen does not change any arithmetic.
_PASS1 = r"""
  constexpr int BD = 32;
  constexpr int QK = D / BD;
  typedef float U;
  threadgroup T ksh[2][TK * D];
  threadgroup T vsh[2][TK * D];
  const uint simd_lid = thread_index_in_simdgroup;
  const uint tl = thread_index_in_threadgroup;
  const int N = keys_shape[2];
  const int kv_head_idx = threadgroup_position_in_grid.x;
  const int block_idx = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int q_head_idx = G * kv_head_idx + g;
  const size_t k_seq_stride = keys_strides[2];
  const size_t v_seq_stride = values_strides[2];
  const size_t k_d_stride = keys_strides[3];
  const size_t v_d_stride = values_strides[3];
  const device T* kbase = keys + kv_head_idx * keys_strides[1];
  const device T* vbase = values + kv_head_idx * values_strides[1];
  // 16-byte loads when rows are contiguous and 16-byte aligned (always for a
  // KV cache buffer); element loads otherwise. Same values either way.
  const bool vec = k_d_stride == 1 && v_d_stride == 1 && (k_seq_stride % 8) == 0 && (v_seq_stride % 8) == 0 &&
      ((((ulong)kbase) | ((ulong)vbase)) & 15) == 0;
  const device T* qp = queries + q_head_idx * D + simd_lid * QK;
  device T* op = partials + q_head_idx * BLOCKS * D + block_idx * D + simd_lid * QK;
  U q[QK];
  U o[QK];
  for (int i = 0; i < QK; i++) { q[i] = static_cast<U>(scale) * qp[i]; o[i] = 0; }
  U max_score = Limits<U>::finite_min;
  U sum_exp_score = 0;
  constexpr int NTH = G * 32;
  constexpr int VEC = 8;
  constexpr int ITER = (TK * D + NTH * VEC - 1) / (NTH * VEC);   // staging loads per thread
  const int nrounds = (N - block_idx + BLOCKS * TK - 1) / (BLOCKS * TK);
  uint4 kreg[ITER], vreg[ITER];
  // Round r holds keys block + BLOCKS * (TK * r + t), t < TK (those < N).
  // load_round: this thread's share of round r into registers;
  // store_round: registers into buffer r % 2.
  auto load_round = [&](int r) {
    const int i0 = block_idx + r * BLOCKS * TK;
    const int nk = min(TK, (N - i0 + BLOCKS - 1) / BLOCKS);
    for (int it = 0; it < ITER; it++) {
      const int e = (it * NTH + tl) * VEC;
      const int t = e / D;
      const int d = e % D;
      if (e < TK * D && t < nk) {
        const size_t key = size_t(i0 + t * BLOCKS);
        if (vec) {
          kreg[it] = *(const device uint4*)(kbase + key * k_seq_stride + d);
          vreg[it] = *(const device uint4*)(vbase + key * v_seq_stride + d);
        } else {
          thread T* kt = (thread T*)&kreg[it];
          thread T* vt = (thread T*)&vreg[it];
          for (int u = 0; u < VEC; u++) {
            kt[u] = kbase[key * k_seq_stride + (d + u) * k_d_stride];
            vt[u] = vbase[key * v_seq_stride + (d + u) * v_d_stride];
          }
        }
      }
    }
  };
  auto store_round = [&](int r) {
    for (int it = 0; it < ITER; it++) {
      const int e = (it * NTH + tl) * VEC;
      if (e < TK * D) {
        *(threadgroup uint4*)(&ksh[r % 2][e]) = kreg[it];
        *(threadgroup uint4*)(&vsh[r % 2][e]) = vreg[it];
      }
    }
  };
  if (nrounds > 0) { load_round(0); store_round(0); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = 0; r < nrounds; r++) {
    // Issue the next round's loads, use this round from threadgroup memory,
    // then store the next round into the other buffer; one barrier per round
    // (it also keeps buffer r % 2 unwritten until every simdgroup used it).
    if (r + 1 < nrounds) load_round(r + 1);
    const int i0 = block_idx + r * BLOCKS * TK;
    const int nk = min(TK, (N - i0 + BLOCKS - 1) / BLOCKS);
    for (int t = 0; t < nk; t++) {
      const threadgroup T* kk = ksh[r % 2] + t * D + simd_lid * QK;
      const threadgroup T* vv = vsh[r % 2] + t * D + simd_lid * QK;
      U score = 0;
      for (int j = 0; j < QK; j++) score += q[j] * static_cast<U>(kk[j]);
      score = simd_sum(score);
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
      for (int j = 0; j < QK; j++) o[j] = o[j] * factor + exp_score * static_cast<U>(vv[j]);
    }
    if (r + 1 < nrounds) store_round(r + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_lid == 0) {
    sums[q_head_idx * BLOCKS + block_idx] = sum_exp_score;
    maxs[q_head_idx * BLOCKS + block_idx] = max_score;
  }
  for (int i = 0; i < QK; i++) op[i] = static_cast<T>(o[i]);
"""

# Pass 2: MLX's sdpa_vector_2pass_2, transcribed.
_PASS2 = r"""
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;
  typedef float U;
  thread U o[elem_per_thread] = {0};
  threadgroup U outputs[BN * BD];
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int q_offset = threadgroup_position_in_grid.x;
  const device T* pp = partials + q_offset * BLOCKS * D + simd_gid * D + simd_lid * elem_per_thread;
  const device float* sp = sums + q_offset * BLOCKS;
  const device float* mp = maxs + q_offset * BLOCKS;
  device T* op = out + q_offset * D + simd_gid * elem_per_thread;
  U sum_exp_score = 0.0;
  U max_score = Limits<U>::finite_min;
  for (int b = 0; b < BLOCKS / BN; ++b) max_score = max(max_score, mp[simd_lid + BN * b]);
  max_score = simd_max(max_score);
  for (int b = 0; b < BLOCKS / BN; ++b) {
    U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sp[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);
  for (int b = 0; b < BLOCKS / BN; ++b) {
    U factor = fast::exp(mp[simd_gid] - max_score);
    for (int i = 0; i < elem_per_thread; i++) o[i] += factor * static_cast<U>(pp[i]);
    mp += BN; sp += BN; pp += BN * D;
  }
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_lid == 0) for (int i = 0; i < elem_per_thread; i++) op[i] = static_cast<T>(o[i]);
"""

_pass1 = mx.fast.metal_kernel(name="bc_sdpa2_pass1", input_names=["queries", "keys", "values", "scale"],
                              output_names=["partials", "sums", "maxs"], source=_PASS1,
                              ensure_row_contiguous=False)
_pass2 = mx.fast.metal_kernel(name="bc_sdpa2_pass2", input_names=["partials", "sums", "maxs"],
                              output_names=["out"], source=_PASS2)

# Head dims routed to _fast_sdpa, with the keys staged per round (speed
# only). Only D = 512 (the global layers): for D = 256 MLX's own 2-pass
# kernel is as fast, so those stay with MLX.
_TK = {512: 4}


def _blocks(N, gqa):
    """MLX's block count for its 2-pass decode kernel on this GPU (M4 Pro,
    'applegpu_g16s'); n_simds = gqa factor x query length (1). Verified
    bit-for-bit against MLX for the shapes routed here."""
    if N > 1024 and gqa > 4:
        if N <= 8192:
            return 128
        return 256          # N <= 32768 (larger N never reaches here)
    return 64


def _fast_sdpa_ok(q, k, v, mask):
    """One bf16 query row per head, no mask, D in {256, 512}, 1024..32768 keys:
    the shapes for which MLX takes the 2-pass kernel reproduced here."""
    if mask is not None or q.ndim != 4 or q.shape[0] != 1 or q.shape[2] != 1:
        return False
    if q.dtype != mx.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    D, N = q.shape[3], k.shape[2]
    if D not in _TK or k.shape[3] != D or v.shape[3] != D or v.shape[2] != N:
        return False
    if k.shape[1] != v.shape[1] or q.shape[1] % k.shape[1] != 0:
        return False
    return 1024 <= N <= 32768


def _fast_sdpa(q, k, v, scale):
    _, H, _, D = q.shape
    KH = k.shape[1]
    g = H // KH
    blocks = _blocks(k.shape[2], g)
    q = mx.contiguous(q)
    part, sums, maxs = _pass1(
        inputs=[q, k, v, mx.array(scale, mx.float32)],
        template=[("T", q.dtype), ("D", D), ("BLOCKS", blocks), ("G", g), ("TK", _TK[D])],
        grid=(KH * 32 * g, 1, blocks), threadgroup=(32 * g, 1, 1),
        output_shapes=[(H, blocks, D), (H, blocks), (H, blocks)],
        output_dtypes=[q.dtype, mx.float32, mx.float32])
    return _pass2(inputs=[part, sums, maxs], template=[("T", q.dtype), ("D", D), ("BLOCKS", blocks)],
                  grid=(H * 1024, 1, 1), threadgroup=(1024, 1, 1), output_shapes=[q.shape],
                  output_dtypes=[q.dtype])[0]


def _sdpa(q, k, v, scale, mask):
    """mlx_lm's scaled_dot_product_attention for an unquantized cache."""
    if _fast_sdpa_ok(q, k, v, mask):
        return _fast_sdpa(q, k, v, scale)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=None)


# ---------------------------------------------------------------------------
# b. Exact qmv (MLX quantized.h qmv_impl: the kernel MLX runs for one input
#    row of a 4-bit/group-64 layer when K % 512 != 0), plus two fusions
#    (c. the GeGLU, and the weighted sum over experts)
# ---------------------------------------------------------------------------

# bc_qmv_partials: qmv_impl's per-lane loop, transcribed. For each of R output
# rows starting at the given row, lane l accumulates over blocks b = 0..NFULL
# (the last block is MLX's "safe" tail: the same arithmetic, on the lanes that
# still have 8 values):
#   sum = x0+x1+x2+x3 (twice), xt = x / {1, 16, 256, 4096},
#   accum = sum over packs of xt * masked nibbles, result += scale*accum + sum*bias
# The caller then takes simd_sum over the 32 lanes (as MLX) and rounds to T.
# Which rows a simdgroup takes (R per simdgroup, SG per threadgroup) is only
# scheduling: a row's arithmetic does not depend on it.
#
# bc_geglu: gemma4_text.geglu(gate, up) = nn.gelu_approx(gate) * up, written
# the way MLX's compiled-kernel code generator writes it (one functor call per
# op, each result of type T, functors copied from MLX's binary_ops.h /
# unary_ops.h), so the compiler emits the same arithmetic. Checked bit-equal
# to the model's geglu over all 65536 bf16 gate values (with random up).
_HEADER = r"""
constant constexpr int BC_GS = 64;     // group size
constant constexpr int BC_VPT = 8;     // values per lane per block (4-bit, 1 pack)
constant constexpr int BC_BS = 256;    // block = 32 lanes x 8 values

template <typename T, int K, int R, typename XP>
inline void bc_qmv_partials(const device uint8_t* w, const device T* scales, const device T* biases,
                            XP x, uint lane, thread float* result) {
  constexpr int KW = K / 2;            // bytes per weight row
  constexpr int KG = K / BC_GS;        // groups per row
  constexpr int NFULL = (K > BC_BS) ? ((K + BC_BS - 1) / BC_BS - 1) : 0;  // MLX: k < K - block
  w += lane * 4;
  scales += lane / (BC_GS / BC_VPT);
  biases += lane / (BC_GS / BC_VPT);
  x += lane * BC_VPT;
  for (int r = 0; r < R; r++) result[r] = 0;
  float xt[BC_VPT];
  for (int blk = 0; blk <= NFULL; blk++) {
    if (blk < NFULL || (K - blk * BC_BS - (int)lane * BC_VPT > 0)) {
      XP xb = x + blk * BC_BS;   // x in device or threadgroup memory
      float sum = 0;
      for (int i = 0; i < BC_VPT; i += 4) {
        sum += float(xb[i]) + float(xb[i + 1]) + float(xb[i + 2]) + float(xb[i + 3]);
        xt[i] = xb[i];
        xt[i + 1] = xb[i + 1] / 16.0f;
        xt[i + 2] = xb[i + 2] / 256.0f;
        xt[i + 3] = xb[i + 3] / 4096.0f;
      }
      for (int r = 0; r < R; r++) {
        const device uint16_t* ws = (const device uint16_t*)(w + r * KW + blk * (BC_BS / 2));
        const float s = scales[r * KG + blk * (BC_BS / BC_GS)];
        const float b = biases[r * KG + blk * (BC_BS / BC_GS)];
        float accum = 0;
        for (int i = 0; i < BC_VPT / 4; i++) {
          accum += (xt[4 * i] * (ws[i] & 0x000f) + xt[4 * i + 1] * (ws[i] & 0x00f0) +
                    xt[4 * i + 2] * (ws[i] & 0x0f00) + xt[4 * i + 3] * (ws[i] & 0xf000));
        }
        result[r] += s * accum + sum * b;
      }
    }
  }
}

struct BcMaximum { template <typename T> T operator()(T x, T y) { if (metal::isnan(x)) { return x; } return x > y ? x : y; } };
struct BcMinimum { template <typename T> T operator()(T x, T y) { if (metal::isnan(x)) { return x; } return x < y ? x : y; } };
struct BcPower { template <typename T> T operator()(T base, T exp) { return metal::pow(base, exp); } };
struct BcMultiply { template <typename T> T operator()(T x, T y) { return x * y; } };
struct BcAdd { template <typename T> T operator()(T x, T y) { return x + y; } };
struct BcSubtract { template <typename T> T operator()(T x, T y) { return x - y; } };
struct BcTanh { template <typename T> T operator()(T x) { return metal::precise::tanh(x); } };

// gelu_approx(g) * up:  t = clip(g, -10, 10); u = 1 + tanh(s * (t + k * t^3));
// v = stop_gradient(u) = u; (0.5 * g * v + 0.5 * t * (u - v)) * up
template <typename T>
inline T bc_geglu(T g, T up, T c_lo, T c_hi, T c_three, T c_k, T c_s, T c_one, T c_half) {
  T t0 = BcMaximum()(g, c_lo);
  T t = BcMinimum()(t0, c_hi);
  T p = BcPower()(t, c_three);
  T m1 = BcMultiply()(c_k, p);
  T a1 = BcAdd()(t, m1);
  T m2 = BcMultiply()(c_s, a1);
  T th = BcTanh()(m2);
  T u = BcAdd()(c_one, th);
  T v = u;
  T m3 = BcMultiply()(c_half, g);
  T m4 = BcMultiply()(m3, v);
  T m5 = BcMultiply()(c_half, t);
  T s1 = BcSubtract()(u, v);
  T m6 = BcMultiply()(m5, s1);
  T r = BcAdd()(m4, m6);
  return BcMultiply()(r, up);
}
"""

# y = x @ W^T for one row (MLP down projection).
_QMV = r"""
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * R;
  constexpr int KW = K / 2, KG = K / BC_GS;
  float res[R];
  bc_qmv_partials<T, K, R>((const device uint8_t*)w + (size_t)row0 * KW, scales + (size_t)row0 * KG,
                           biases + (size_t)row0 * KG, x, lane, res);
  for (int r = 0; r < R; r++) {
    const float v = simd_sum(res[r]);
    if (lane == 0) y[row0 + r] = static_cast<T>(v);
  }
"""

# act[e] = geglu(gate(x), up(x)) for expert idx[e] (or the dense layer): the
# two projections of a row as MLX computes them (rounded to T, as MLX stores
# them), then bc_geglu, in one launch.
_GLU = r"""
  const uint lane = thread_index_in_simdgroup;
  const int e = threadgroup_position_in_grid.z;
  const int row0 = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * R;
  constexpr int KW = K / 2, KG = K / BC_GS;
  const size_t widx = GATHER ? idx[e] : 0;
  const size_t wo = (widx * N + row0) * KW;
  const size_t so = (widx * N + row0) * KG;
  float rg[R];
  float ru[R];
  bc_qmv_partials<T, K, R>((const device uint8_t*)wg + wo, sg + so, bg + so, x, lane, rg);
  bc_qmv_partials<T, K, R>((const device uint8_t*)wu + wo, su + so, bu + so, x, lane, ru);
  for (int r = 0; r < R; r++) {
    const float vg = simd_sum(rg[r]);
    const float vu = simd_sum(ru[r]);
    if (lane == 0) {
      y[(size_t)e * N + row0 + r] = bc_geglu<T>(static_cast<T>(vg), static_cast<T>(vu),
          cst[0], cst[1], cst[2], cst[3], cst[4], cst[5], cst[6]);
    }
  }
"""

# out = sum_e wts[e] * down_{idx[e]}(act[e]): each expert's projection as MLX
# computes it (rounded to T), then MLX's (w[..., None] * y).sum(-2) over the
# E experts: products in T, accumulated in T from +0 in expert order (MLX's
# sum over that axis; checked bit-equal on real routing).
_DOWN_WSUM = r"""
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * R;
  constexpr int KW = K / 2, KG = K / BC_GS;
  T acc[R];
  for (int r = 0; r < R; r++) acc[r] = static_cast<T>(0);
  for (int e = 0; e < E; e++) {
    const size_t widx = idx[e];
    float res[R];
    bc_qmv_partials<T, K, R>((const device uint8_t*)w + (widx * N + row0) * KW, scales + (widx * N + row0) * KG,
                             biases + (widx * N + row0) * KG, x + e * K, lane, res);
    const T we = wts[e];
    for (int r = 0; r < R; r++) {
      const T ye = static_cast<T>(simd_sum(res[r]));
      acc[r] = BcAdd()(acc[r], BcMultiply()(we, ye));
    }
  }
  if (lane == 0) {
    for (int r = 0; r < R; r++) y[row0 + r] = acc[r];
  }
"""

_qmv_kernel = mx.fast.metal_kernel(name="bc_qmv", input_names=["x", "w", "scales", "biases"],
                                   output_names=["y"], source=_QMV, header=_HEADER)
_glu_kernel = mx.fast.metal_kernel(name="bc_qmv_geglu",
                                   input_names=["x", "wg", "sg", "bg", "wu", "su", "bu", "idx", "cst"],
                                   output_names=["y"], source=_GLU, header=_HEADER)
_down_wsum_kernel = mx.fast.metal_kernel(name="bc_qmv_down_wsum",
                                         input_names=["x", "w", "scales", "biases", "idx", "wts"],
                                         output_names=["y"], source=_DOWN_WSUM, header=_HEADER)
_R, _SG = 4, 2      # rows per simdgroup, simdgroups per threadgroup (speed only)


def _qmv_ok(m):
    """A 4-bit, group-64 affine quantized layer without bias whose input size
    MLX serves with qmv_impl (K % 512 != 0; K % 64 == 0 so each lane's tail
    chunk is 0 or 8 values) and whose rows fill whole simdgroup tiles."""
    if getattr(m, "bits", None) != 4 or getattr(m, "group_size", None) != 64:
        return False
    if getattr(m, "mode", "affine") != "affine" or m.get("biases") is None:
        return False
    if "bias" in m or getattr(m, "global_scale", None) is not None:
        return False
    if m["weight"].dtype != mx.uint32 or m["scales"].dtype != mx.bfloat16:
        return False
    K = m["scales"].shape[-1] * 64
    N = m["weight"].shape[-2]
    return K % 512 != 0 and K % 64 == 0 and N % (_R * _SG) == 0 and m["weight"].shape[-1] * 8 == K


def _grid(N, E=1):
    return dict(grid=(N // (_R * _SG) * 32 * _SG, 1, E), threadgroup=(32 * _SG, 1, 1))


def _qmv(x, m):
    """m(x) for one row x of shape (K,) -> (N,)."""
    K, N = x.shape[-1], m["weight"].shape[-2]
    return _qmv_kernel(inputs=[x, m["weight"], m["scales"], m["biases"]],
                       template=[("T", x.dtype), ("K", K), ("R", _R), ("SG", _SG)],
                       output_shapes=[(N,)], output_dtypes=[x.dtype], **_grid(N))[0]


def _qmv_geglu(x, gate, up, cst, idx=None):
    """geglu(gate(x), up(x)) for one row x (K,): (N,), or (E, N) for experts idx."""
    K, N = x.shape[-1], gate["weight"].shape[-2]
    E = 1 if idx is None else idx.shape[0]
    return _glu_kernel(
        inputs=[x, gate["weight"], gate["scales"], gate["biases"], up["weight"], up["scales"], up["biases"],
                mx.zeros((1,), mx.uint32) if idx is None else idx, cst],
        template=[("T", x.dtype), ("K", K), ("N", N), ("R", _R), ("SG", _SG), ("GATHER", int(idx is not None))],
        output_shapes=[(E, N)], output_dtypes=[x.dtype], **_grid(N, E))[0]


def _qmv_down_wsum(act, down, idx, wts):
    """sum_e wts[e] * down_{idx[e]}(act[e]) for act (E, K): (N,)."""
    E, K = act.shape
    N = down["weight"].shape[-2]
    return _down_wsum_kernel(
        inputs=[act, down["weight"], down["scales"], down["biases"], idx, wts],
        template=[("T", act.dtype), ("K", K), ("N", N), ("R", _R), ("SG", _SG), ("E", E)],
        output_shapes=[(N,)], output_dtypes=[act.dtype], **_grid(N))[0]


def _geglu_constants(dtype):
    """The scalars of gelu_approx as the graph makes them (a Python number
    meeting a bf16 array): -10, 10, 3, 0.044715, sqrt(2/pi), 1, 0.5."""
    one = mx.ones((1,), dtype)
    return mx.concatenate([-10 * one, 10 * one, 3 * one, 0.044715 * one,
                           math.sqrt(2 / math.pi) * one, 1 * one, 0.5 * one])


# ---------------------------------------------------------------------------
# d. Layer tails: the RMSNorms, residual adds and layer scale between the
#    attention and FFN blocks, each fused into one single-threadgroup launch.
# ---------------------------------------------------------------------------

# MLX's rms_single_row kernel (mx.fast.rms_norm over an axis of <= 4096):
# D/4 threads, thread t holds elements 4t..4t+3; per-thread sum of squares in
# float (in order), simd_sum, per-simdgroup partials into 32 zeroed slots,
# simd_sum (bc_rms_reduce: the same steps, for one or two vectors at once);
# then inv = precise::rsqrt(acc / D + eps) and out = w * T(x * inv). Norms of
# the same vector share its reduced sum (identical arithmetic). Checked
# bit-equal to mx.fast.rms_norm and, as fused here, to the model's own
# norm / add / multiply ops on real layer weights.
_TAIL_HEADER = _HEADER + r"""
template <int NV>
inline void bc_rms_reduce(thread float* acc, threadgroup float* local_sums, uint lane, uint sgid) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int v = 0; v < NV; v++) acc[v] = simd_sum(acc[v]);
  if (sgid == 0) for (int v = 0; v < NV; v++) local_sums[v * 32 + lane] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) for (int v = 0; v < NV; v++) local_sums[v * 32 + sgid] = acc[v];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgid == 0) {
    for (int v = 0; v < NV; v++) {
      const float total = simd_sum(local_sums[v * 32 + lane]);
      if (lane == 0) local_sums[64 + v] = total;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int v = 0; v < NV; v++) acc[v] = local_sums[64 + v];
}

template <int AXIS>
inline float bc_rms_inv(float total, float eps) {
  return metal::precise::rsqrt(total / (uint)AXIS + eps);
}

template <typename T>
inline float bc_sumsq4(const thread T* v) {
  float acc = 0;
  for (int i = 0; i < 4; i++) { float xi = v[i]; acc += xi * xi; }
  return acc;
}
"""

# After attention (DecoderLayer.__call__):
#   h = residual + post_attention_layernorm(o)
#   n_ff = pre_feedforward_layernorm(h); n_router = rms_norm(h, router scale)
#   (Router's first op); n_ff2 = pre_feedforward_layernorm_2(h)
_TAIL_ATTN = r"""
  threadgroup float local_sums[96];
  const uint lane = thread_index_in_simdgroup;
  const uint sgid = simdgroup_index_in_threadgroup;
  const int i0 = thread_position_in_threadgroup.x * 4;
  T ov[4], hv[4];
  for (int j = 0; j < 4; j++) ov[j] = o[i0 + j];
  float acc[1] = {bc_sumsq4(ov)};
  bc_rms_reduce<1>(acc, local_sums, lane, sgid);
  const float inv = bc_rms_inv<D>(acc[0], eps[0]);
  for (int j = 0; j < 4; j++) {
    const T a = w_attn[i0 + j] * static_cast<T>(ov[j] * inv);
    hv[j] = BcAdd()(res[i0 + j], a);
    h[i0 + j] = hv[j];
  }
  acc[0] = bc_sumsq4(hv);
  bc_rms_reduce<1>(acc, local_sums, lane, sgid);
  const float inv1 = bc_rms_inv<D>(acc[0], eps[1]);
  const float inv2 = bc_rms_inv<D>(acc[0], eps[2]);
  const float inv3 = bc_rms_inv<D>(acc[0], eps[3]);
  for (int j = 0; j < 4; j++) {
    n_ff[i0 + j] = w_ff[i0 + j] * static_cast<T>(hv[j] * inv1);
    n_router[i0 + j] = w_router[i0 + j] * static_cast<T>(hv[j] * inv2);
    n_ff2[i0 + j] = w_ff2[i0 + j] * static_cast<T>(hv[j] * inv3);
  }
"""

# After the FFN blocks:
#   h1 = post_feedforward_layernorm_1(mlp); h2 = post_feedforward_layernorm_2(expo)
#   h = h1 + h2; h = post_feedforward_layernorm(h); h = residual + h; h = h * layer_scalar
#   nxt = the next layer's input_layernorm(h) (or the final norm after the last layer)
_TAIL_FFN = r"""
  threadgroup float local_sums[96];
  const uint lane = thread_index_in_simdgroup;
  const uint sgid = simdgroup_index_in_threadgroup;
  const int i0 = thread_position_in_threadgroup.x * 4;
  T mv[4], ev[4], sv[4], hv[4];
  for (int j = 0; j < 4; j++) { mv[j] = mlp[i0 + j]; ev[j] = expo[i0 + j]; }
  float acc[2] = {bc_sumsq4(mv), bc_sumsq4(ev)};
  bc_rms_reduce<2>(acc, local_sums, lane, sgid);
  const float inv1 = bc_rms_inv<D>(acc[0], eps[0]);
  const float inv2 = bc_rms_inv<D>(acc[1], eps[1]);
  for (int j = 0; j < 4; j++) {
    const T h1 = w1[i0 + j] * static_cast<T>(mv[j] * inv1);
    const T h2 = w2[i0 + j] * static_cast<T>(ev[j] * inv2);
    sv[j] = BcAdd()(h1, h2);
  }
  acc[0] = bc_sumsq4(sv);
  bc_rms_reduce<1>(acc, local_sums, lane, sgid);
  const float inv3 = bc_rms_inv<D>(acc[0], eps[2]);
  const T sc = scalar[0];
  for (int j = 0; j < 4; j++) {
    const T n3 = w3[i0 + j] * static_cast<T>(sv[j] * inv3);
    const T r = BcAdd()(res[i0 + j], n3);
    hv[j] = HAS_SCALAR ? BcMultiply()(r, sc) : r;
    h[i0 + j] = hv[j];
  }
  acc[0] = bc_sumsq4(hv);
  bc_rms_reduce<1>(acc, local_sums, lane, sgid);
  const float inv4 = bc_rms_inv<D>(acc[0], eps[3]);
  for (int j = 0; j < 4; j++) nxt[i0 + j] = w4[i0 + j] * static_cast<T>(hv[j] * inv4);
"""

_tail_attn_kernel = mx.fast.metal_kernel(
    name="bc_tail_attn", input_names=["o", "res", "w_attn", "w_ff", "w_router", "w_ff2", "eps"],
    output_names=["h", "n_ff", "n_router", "n_ff2"], source=_TAIL_ATTN, header=_TAIL_HEADER)
_tail_ffn_kernel = mx.fast.metal_kernel(
    name="bc_tail_ffn", input_names=["mlp", "expo", "res", "w1", "w2", "w3", "scalar", "w4", "eps"],
    output_names=["h", "nxt"], source=_TAIL_FFN, header=_TAIL_HEADER)


def _tail_attn(o, res, t):
    D = o.size
    return _tail_attn_kernel(
        inputs=[o, res, t["w_attn"], t["w_ff"], t["w_router"], t["w_ff2"], t["eps_attn"]],
        template=[("T", o.dtype), ("D", D)], grid=(D // 4, 1, 1), threadgroup=(D // 4, 1, 1),
        output_shapes=[(D,)] * 4, output_dtypes=[o.dtype] * 4)


def _tail_ffn(mlp, expo, res, t):
    D = mlp.size
    return _tail_ffn_kernel(
        inputs=[mlp, expo, res, t["w1"], t["w2"], t["w3"], t["scalar"], t["w4"], t["eps_ffn"]],
        template=[("T", mlp.dtype), ("D", D), ("HAS_SCALAR", int(t["has_scalar"]))],
        grid=(D // 4, 1, 1), threadgroup=(D // 4, 1, 1),
        output_shapes=[(D,)] * 2, output_dtypes=[mlp.dtype] * 2)


# ---------------------------------------------------------------------------
# e. Router after its norm, in one launch (gemma4_text.Router.__call__):
#    scores = proj(x)                       8-bit qmv: MLX runs qmv_fast here
#                                           (K % 256 == 0 for 8 bits): lane l
#                                           takes 8 values at 256*b + 8*l,
#                                           sum += x, accum += x * w, result +=
#                                           scale * accum + sum * bias; simd_sum.
#                                           (Found by testing: 0 of 76928 outputs
#                                           differ; the 4-value qmv_impl layout
#                                           differs in ~1 in 5000.)
#    idx = argpartition(scores, -k)[-k:]    MLX returns the last k entries of a
#                                           stable ascending argsort (sort.h's
#                                           LessThan: NaN after everything);
#                                           element i lands at #{j: s_j < s_i} +
#                                           #{j < i: s_j == s_i}
#    w = softmax(scores[idx])               MLX softmax_single_row with AccT = T
#                                           (mx.softmax, precise=False): 32
#                                           threads x 4 reads, fast::exp
#    w = w * per_expert_scale[idx]
#    Checked bit-equal (indices and weights) to the model's Router on real
#    weights.
# ---------------------------------------------------------------------------

_ROUTER_HEADER = _HEADER + r"""
template <typename T>
inline bool bc_less(T a, T b) {
  bool an = metal::isnan(a);
  bool bn = metal::isnan(b);
  if (an | bn) return (!an) & bn;
  return a < b;
}
"""

_ROUTER = r"""
  constexpr int VPT = 8;                // qmv_fast for 8 bits: 2 packs of 4 values per lane
  constexpr int BS = VPT * 32;          // 256; K % 256 == 0, so no tail block
  constexpr int KG = K / 64;
  threadgroup T scores[NE];
  threadgroup int sel[TOPK];
  threadgroup T local_max[32];
  threadgroup T local_normalizer[32];
  const uint lane = thread_index_in_simdgroup;
  const uint sgid = simdgroup_index_in_threadgroup;
  const uint tid = thread_position_in_threadgroup.x;
  for (int row0 = sgid * RPS; row0 < NE; row0 += NSG * RPS) {
    float result[RPS];
    for (int r = 0; r < RPS; r++) result[r] = 0;
    const device uint8_t* wb = (const device uint8_t*)w + (size_t)row0 * K + lane * VPT;
    const device T* sc = scales + (size_t)row0 * KG + lane / (64 / VPT);
    const device T* bi = biases + (size_t)row0 * KG + lane / (64 / VPT);
    const device T* xp = x + lane * VPT;
    float xt[VPT];
    for (int k = 0; k < K; k += BS) {
      float sum = 0;
      for (int i = 0; i < VPT; i++) { sum += xp[k + i]; xt[i] = xp[k + i]; }   // load_vector, 8 bits
      for (int r = 0; r < RPS; r++) {
        const device uint8_t* wr = wb + r * K + k;
        const float s = sc[r * KG + k / 64];
        const float b = bi[r * KG + k / 64];
        float accum = 0;
        for (int i = 0; i < VPT; i++) accum += xt[i] * wr[i];                  // qdot, 8 bits
        result[r] += s * accum + sum * b;
      }
    }
    for (int r = 0; r < RPS; r++) {
      const float v = simd_sum(result[r]);
      if (lane == 0) scores[row0 + r] = static_cast<T>(v);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < NE) {
    const T si = scores[tid];
    int pos = 0;
    for (int j = 0; j < NE; j++) {
      const T sj = scores[j];
      pos += (bc_less(sj, si) || (j < (int)tid && !bc_less(si, sj))) ? 1 : 0;
    }
    if (pos >= NE - TOPK) sel[pos - (NE - TOPK)] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgid == 0) {
    constexpr int N_READS = 4;
    T ld[N_READS];
    const int base = lane * N_READS;
    for (int i = 0; i < N_READS; i++) ld[i] = (base + i < TOPK) ? scores[sel[base + i]] : Limits<T>::min;
    local_max[lane] = Limits<T>::min;
    local_normalizer[lane] = 0;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    T maxval = Limits<T>::finite_min;
    for (int i = 0; i < N_READS; i++) maxval = (maxval < ld[i]) ? ld[i] : maxval;
    maxval = simd_max(maxval);
    if (lane == 0) local_max[0] = maxval;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    maxval = simd_max(local_max[lane]);
    if (lane == 0) local_max[0] = maxval;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[0];
    T normalizer = 0;
    for (int i = 0; i < N_READS; i++) {
      T exp_x = fast::exp(ld[i] - maxval);
      ld[i] = exp_x;
      normalizer += exp_x;
    }
    normalizer = simd_sum(normalizer);
    if (lane == 0) local_normalizer[0] = normalizer;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = simd_sum(local_normalizer[lane]);
    if (lane == 0) local_normalizer[0] = normalizer;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = 1 / local_normalizer[0];
    for (int i = 0; i < N_READS; i++) {
      if (base + i < TOPK) {
        const int e = sel[base + i];
        idx_out[base + i] = (uint32_t)e;
        w_out[base + i] = BcMultiply()(T(ld[i] * normalizer), pes[e]);
      }
    }
  }
"""

_router_kernel = mx.fast.metal_kernel(name="bc_router", input_names=["x", "w", "scales", "biases", "pes"],
                                      output_names=["idx_out", "w_out"], source=_ROUTER, header=_ROUTER_HEADER)
_ROUTER_RPS, _ROUTER_NSG = 4, 32


def _router_ok(r):
    p = r.proj
    if getattr(p, "bits", None) != 8 or getattr(p, "group_size", None) != 64 or p.get("biases") is None:
        return False
    if getattr(p, "mode", "affine") != "affine" or "bias" in p or p["scales"].dtype != mx.bfloat16:
        return False
    K = p["scales"].shape[-1] * 64
    NE, k = p["weight"].shape[0], r.config.top_k_experts
    return (K % 256 == 0 and K % 512 != 0 and p["weight"].shape[-1] * 4 == K and NE % _ROUTER_RPS == 0
            and NE <= 32 * _ROUTER_NSG and 0 < k <= min(NE, 128))


def _router(r, x):
    """(top_k_indices (k,) uint32, top_k_weights (k,) bf16) of the Router for
    its normalized input x (D,)."""
    p = r.proj
    k = r.config.top_k_experts
    return _router_kernel(
        inputs=[x, p["weight"], p["scales"], p["biases"], r.per_expert_scale],
        template=[("T", x.dtype), ("K", x.size), ("NE", p["weight"].shape[0]), ("TOPK", k),
                  ("RPS", _ROUTER_RPS), ("NSG", _ROUTER_NSG)],
        grid=(32 * _ROUTER_NSG, 1, 1), threadgroup=(32 * _ROUTER_NSG, 1, 1),
        output_shapes=[(k,), (k,)], output_dtypes=[mx.uint32, x.dtype])


# ---------------------------------------------------------------------------
# f. Attention inputs: q/k/v projections in one launch (exact qmv as in b.),
#    then per-head RMSNorms and RoPE in one launch.
# ---------------------------------------------------------------------------

# Rows of the q, k and v projections (4-bit, K % 512 != 0: MLX's qmv_impl),
# one launch; threadgroup tiles are assigned to q, then k, then v rows.
_QKV = r"""
  const uint lane = thread_index_in_simdgroup;
  constexpr int TILE = R * SG;
  constexpr int TQ = NQ / TILE, TK = NK / TILE;
  constexpr int KW = K / 2, KG = K / BC_GS;
  int t = threadgroup_position_in_grid.x;
  const device uint32_t* w; const device T* s; const device T* b; device T* y;
  if (t < TQ) { w = wq; s = sq; b = bq; y = yq; }
  else if (t < TQ + TK) { t -= TQ; w = wk; s = sk; b = bk; y = yk; }
  else { t -= TQ + TK; w = wv; s = sv; b = bv; y = yv; }
  const int row0 = (t * SG + simdgroup_index_in_threadgroup) * R;
  float res[R];
  bc_qmv_partials<T, K, R>((const device uint8_t*)w + (size_t)row0 * KW, s + (size_t)row0 * KG,
                           b + (size_t)row0 * KG, x, lane, res);
  for (int r = 0; r < R; r++) {
    const float v = simd_sum(res[r]);
    if (lane == 0) y[row0 + r] = static_cast<T>(v);
  }
"""

# One threadgroup of D/4 threads per head: jobs 0..H-1 are query heads
# (q_norm, then RoPE), H..H+KH-1 key heads (k_norm, then RoPE), the rest value
# heads (v_norm, no weight; read from the key projection when K == V).
# The norm is MLX's rms_single_row for an axis of D (D/4 threads, as MLX
# launches it); RoPE is MLX's single-token rope kernel (non-traditional):
# inv_freq = 1 / freqs[i] or exp2(-(i / (D/2)) * log2(base)), theta = scale *
# offset * inv_freq, (x1, x2) = (x[i], x[i + D/2]) -> (x1 c - x2 s, x1 s + x2 c)
# with fast::cos / fast::sin, in float, rounded to T. Checked bit-equal to
# mx.fast.rope (both rope types here) over offsets 0..33333.
_NORM_ROPE = r"""
  threadgroup float local_sums[96];
  threadgroup T tmp[D];
  const uint lane = thread_index_in_simdgroup;
  const uint sgid = simdgroup_index_in_threadgroup;
  const int tid = thread_position_in_threadgroup.x;
  const int job = threadgroup_position_in_grid.x;
  const int i0 = tid * 4;
  int kind, head;
  if (job < H) { kind = 0; head = job; }
  else if (job < H + KH) { kind = 1; head = job - H; }
  else { kind = 2; head = job - H - KH; }
  const device T* src = kind == 0 ? q + head * D : (kind == 1 ? k : (KEQV ? k : v)) + head * D;
  T xv[4];
  for (int j = 0; j < 4; j++) xv[j] = src[i0 + j];
  float acc[1] = {bc_sumsq4(xv)};
  bc_rms_reduce<1>(acc, local_sums, lane, sgid);
  const float inv = bc_rms_inv<D>(acc[0], kind == 0 ? eps[0] : (kind == 1 ? eps[1] : eps[2]));
  if (kind == 2) {
    for (int j = 0; j < 4; j++) vo[head * D + i0 + j] = static_cast<T>(xv[j] * inv);
    return;
  }
  const device T* wn = kind == 0 ? qn : kn;
  for (int j = 0; j < 4; j++) tmp[i0 + j] = wn[i0 + j] * static_cast<T>(xv[j] * inv);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device T* dst = (kind == 0 ? qo : ko) + head * D;
  constexpr int HALF = D / 2;
  const float L = rope_scale[0] * static_cast<float>(offset[0]);
  for (int i = tid; i < HALF; i += D / 4) {
    float inv_freq;
    if (FREQS) {
      inv_freq = 1.0f / freqs[i];
    } else {
      const float d = static_cast<float>(i) / static_cast<float>(HALF);
      inv_freq = metal::exp2(-d * log2_base[0]);
    }
    const float theta = L * inv_freq;
    const float c = metal::fast::cos(theta);
    const float s = metal::fast::sin(theta);
    const float x1 = static_cast<float>(tmp[i]);
    const float x2 = static_cast<float>(tmp[i + HALF]);
    const float rx1 = x1 * c - x2 * s;
    const float rx2 = x1 * s + x2 * c;
    dst[i] = static_cast<T>(rx1);
    dst[i + HALF] = static_cast<T>(rx2);
  }
"""

_qkv_kernel = mx.fast.metal_kernel(
    name="bc_qkv", input_names=["x", "wq", "sq", "bq", "wk", "sk", "bk", "wv", "sv", "bv"],
    output_names=["yq", "yk", "yv"], source=_QKV, header=_HEADER)
_norm_rope_kernel = mx.fast.metal_kernel(
    name="bc_norm_rope", input_names=["q", "k", "v", "qn", "kn", "eps", "offset", "rope_scale", "log2_base", "freqs"],
    output_names=["qo", "ko", "vo"], source=_NORM_ROPE, header=_TAIL_HEADER)


def _attn_inputs(a, x, offset, p):
    """(queries (1,H,1,D), keys (1,KH,1,D), values (1,KH,1,D)) as
    Attention.__call__ computes them before the cache update, for x (K,)."""
    H, KH, D = a.n_heads, a.n_kv_heads, a.head_dim
    v = a.k_proj if a.use_k_eq_v else a.v_proj
    NV = 0 if a.use_k_eq_v else KH * D
    yq, yk, yv = _qkv_kernel(
        inputs=[x, a.q_proj["weight"], a.q_proj["scales"], a.q_proj["biases"],
                a.k_proj["weight"], a.k_proj["scales"], a.k_proj["biases"],
                v["weight"], v["scales"], v["biases"]],
        template=[("T", x.dtype), ("K", x.size), ("NQ", H * D), ("NK", KH * D), ("R", _R), ("SG", _SG)],
        grid=((H * D + KH * D + NV) // (_R * _SG) * 32 * _SG, 1, 1), threadgroup=(32 * _SG, 1, 1),
        output_shapes=[(H * D,), (KH * D,), (max(NV, 8),)], output_dtypes=[x.dtype] * 3)   # >= 8: a device buffer
    return _norm_rope(a, yq, yk, yv, offset, p)


def _norm_rope(a, yq, yk, yv, offset, p):
    """q_norm/k_norm/v_norm and RoPE of the raw projections (one launch)."""
    H, KH, D = a.n_heads, a.n_kv_heads, a.head_dim
    x = yq
    qo, ko, vo = _norm_rope_kernel(
        inputs=[yq, yk, yv, a.q_norm.weight, a.k_norm.weight, p["eps"], offset.reshape(1), p["rope_scale"],
                p["log2_base"], p["freqs"]],
        template=[("T", x.dtype), ("D", D), ("H", H), ("KH", KH), ("KEQV", int(a.use_k_eq_v)),
                  ("FREQS", int(p["has_freqs"]))],
        grid=((H + 2 * KH) * (D // 4), 1, 1), threadgroup=(D // 4, 1, 1),
        output_shapes=[(H * D,), (KH * D,), (KH * D,)], output_dtypes=[x.dtype] * 3)
    return qo.reshape(1, H, 1, D), ko.reshape(1, KH, 1, D), vo.reshape(1, KH, 1, D)


def _attn_inputs_ok(a):
    """Layout check for _attn_inputs (else the attention runs the model's ops)."""
    rope = a.rope
    D = a.head_dim
    if not isinstance(rope, (nn.RoPE, _rope_utils.ProportionalRoPE)) or rope.traditional or rope.dims != D:
        return False
    if isinstance(rope, nn.RoPE) and getattr(rope, "_freqs", None) is None and not isinstance(rope.base, (int, float)):
        return False
    if D % 128 or D > 4096 or not isinstance(a.q_norm, nn.RMSNorm) or not isinstance(a.k_norm, nn.RMSNorm):
        return False
    if not isinstance(a.v_norm, _gemma4_text.RMSNormNoScale):
        return False
    projs = [a.q_proj, a.k_proj] + ([] if a.use_k_eq_v else [a.v_proj])
    return all(_qmv_ok(p) for p in projs) and a.q_norm.weight.dtype == mx.bfloat16 and a.k_norm.weight.dtype == mx.bfloat16


def _attn_params(a):
    """Constants of the norms and the RoPE of one attention layer."""
    rope = a.rope
    freqs = getattr(rope, "_freqs", None)
    scale = getattr(rope, "scale", 1.0) if isinstance(rope, nn.RoPE) else 1.0
    base = getattr(rope, "base", None)
    return {
        "eps": mx.array([a.q_norm.eps, a.k_norm.eps, a.v_norm.eps], mx.float32),
        "rope_scale": mx.array([scale], mx.float32),
        "log2_base": mx.array([math.log2(base) if base else 0.0], mx.float32),
        "freqs": freqs.astype(mx.float32) if freqs is not None else mx.ones((1,), mx.float32),
        "has_freqs": freqs is not None,
    }


# ---------------------------------------------------------------------------
# g. Sampling: the app's sampler is mlx_lm's make_sampler(temp, top_p, top_k):
#    categorical_sampling(apply_top_k(apply_top_p(logprobs, top_p), top_k), temp).
#    apply_top_p and apply_top_k each sort the whole 262144-entry row; here the
#    same masked row is computed without those two sorts, and
#    categorical_sampling (the only random step) is MLX-LM's own function,
#    called once per step as before, so the RNG key advances identically.
# ---------------------------------------------------------------------------

# apply_top_p needs mx.sort(logprobs): the row's values in ascending order. A
# counting sort over the 65536 bf16 bit patterns gives the same values (keys
# map bf16 to an order-preserving uint16; NaN cannot occur: the model
# softcaps its logits to (-30, 30), so log-probabilities are finite). Equal
# values are identical except -0/+0, whose relative order no later step can
# observe (exp(-0) == exp(+0); -0 < +0 is false).
_HIST = r"""
  uint i = thread_position_in_grid.x;
  if (i >= N) return;
  uint16_t u = as_type<uint16_t>(x[i]);
  uint key = (u & 0x8000) ? (uint)(~u & 0xFFFF) : (uint)(u | 0x8000);
  atomic_fetch_add_explicit(&hist[key], 1u, memory_order_relaxed);
"""
_EXPAND = r"""
  uint p = thread_position_in_grid.x;
  if (p >= N) return;
  // the bin holding sorted position p: the largest b with starts[b] <= p
  int lo = 0, hi = 65535;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (starts[mid] <= p) lo = mid; else hi = mid - 1;
  }
  uint key = (uint)lo;
  uint16_t u = (key & 0x8000) ? (uint16_t)(key & 0x7FFF) : (uint16_t)(~key & 0xFFFF);
  out[p] = as_type<bfloat16_t>(u);
"""
_hist_kernel = mx.fast.metal_kernel(name="bc_hist16", input_names=["x"], output_names=["hist"], source=_HIST,
                                    atomic_outputs=True)
_expand_kernel = mx.fast.metal_kernel(name="bc_expand16", input_names=["starts"], output_names=["out"],
                                      source=_EXPAND)


def _sort_bf16(x):
    """mx.sort(x, axis=-1) for one row x (1, N) of finite bf16 values."""
    N = x.size
    hist = _hist_kernel(inputs=[x.reshape(-1)], template=[("N", N)], grid=(N, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(65536,)], output_dtypes=[mx.uint32], init_value=0)[0]
    starts = mx.cumsum(hist, inclusive=False)
    out = _expand_kernel(inputs=[starts], template=[("N", N)], grid=(N, 1, 1), threadgroup=(256, 1, 1),
                         output_shapes=[(N,)], output_dtypes=[x.dtype])[0]
    return out.reshape(x.shape)


@mx.compile
def _top_p_threshold(sorted_logprobs, top_p):
    """mlx_lm apply_top_p after its mx.sort, op for op, up to its threshold
    (apply_top_p then returns where(logprobs < threshold, -inf, logprobs),
    which _TOPK_SELECT applies)."""
    sorted_probs = mx.exp(sorted_logprobs.astype(mx.float32))
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    total_mass = mass_above[..., :1] + sorted_probs[..., :1]
    num_dropped = (mass_above >= top_p * total_mass).sum(axis=-1, keepdims=True)
    return mx.take_along_axis(sorted_logprobs, num_dropped, axis=-1)


# apply_top_p's output x = where(lp < threshold, -inf, lp), then apply_top_k:
# -inf everywhere except the first TOPK entries of argpartition(-x, TOPK - 1),
# which MLX returns in the order of a stable ascending argsort: the TOPK
# largest values of x, ties going to the lowest indices. So with v* = the
# TOPK-th largest value of x: keep x > v*, and of the entries equal to v*,
# the (TOPK - #{x > v*}) with the lowest indices. x's finite values are the
# logprobs >= threshold, i.e. the top of the sorted row, so v* =
# sorted[N - TOPK] if that survived top_p, else -inf (then everything outside
# the kept set is already -inf). Pure selection: every kept value is x's own.
# One threadgroup: thread t takes entries [t*C, (t+1)*C) in index order, so
# a thread's rank among equal entries is the count in earlier chunks plus
# its own running count.
_TOPK_SELECT = r"""
  constexpr int NT = 1024;
  constexpr int C = (N + NT - 1) / NT;
  threadgroup int tg_gt[NT];
  threadgroup int tg_eq[NT];
  const int t = thread_position_in_threadgroup.x;
  const T thr = threshold[0];
  const T kth = sorted_lp[N - TOPK];
  const T neg_inf = static_cast<T>(-INFINITY);
  const T vstar = (kth >= thr) ? kth : neg_inf;
  const int lo = t * C;
  const int hi = min(N, lo + C);
  int gt = 0, eq = 0;
  for (int i = lo; i < hi; i++) {
    const T v = lp[i];
    const T x = (v < thr) ? neg_inf : v;
    gt += (x > vstar) ? 1 : 0;
    eq += (x == vstar) ? 1 : 0;
  }
  tg_gt[t] = gt;
  tg_eq[t] = eq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int total_gt = 0, eq_before = 0;
  for (int j = 0; j < NT; j++) {
    total_gt += tg_gt[j];
    eq_before += (j < t) ? tg_eq[j] : 0;
  }
  const int need = TOPK - total_gt;
  int rank = eq_before;
  for (int i = lo; i < hi; i++) {
    const T v = lp[i];
    const T x = (v < thr) ? neg_inf : v;
    bool keep = x > vstar;
    if (x == vstar) { keep = rank < need; rank++; }
    out[i] = keep ? x : neg_inf;
  }
"""
_topk_select_kernel = mx.fast.metal_kernel(name="bc_topk_select", input_names=["lp", "sorted_lp", "threshold"],
                                           output_names=["out"], source=_TOPK_SELECT)

# Parallel version of _TOPK_SELECT (same output; see the comment above it).
# Many threadgroups, each NT threads x TPT consecutive entries. Every
# threadgroup derives the same v* and threshold. Entries x > v* are kept and
# x < v* dropped without any cross-threadgroup information. Only entries
# x == v* need their rank (index order) among the ties, and only when v* is
# finite and the row holds more ties than the `need` slots left: then
# (rare) a threadgroup holding such an entry counts the ties before its
# chunk itself, and ranks its own by an exclusive prefix over its threads.
# Counts from the sorted row: #{x > v*} = N - upper_bound(sorted, v*), and
# #{x == v*} = upper_bound - lower_bound (for finite v* >= threshold, x == v*
# and x > v* are the same as lp == v* and lp > v*; sorted is ascending).
_TOPK_SELECT_PAR = r"""
  constexpr int NT = 256;
  constexpr int TPT = 4;
  threadgroup int tg_cnt[NT];
  threadgroup int tg_flag;
  const int t = thread_position_in_threadgroup.x;
  const int s = threadgroup_position_in_grid.x * NT * TPT;
  const T thr = threshold[0];
  const T kth = sorted_lp[N - TOPK];
  const T neg_inf = static_cast<T>(-INFINITY);
  const T vstar = (kth >= thr) ? kth : neg_inf;
  const int i0 = s + t * TPT;
  T xv[TPT];
  int eq = 0;
  for (int j = 0; j < TPT; j++) {
    const int i = i0 + j;
    T x = neg_inf;
    if (i < N) { const T v = lp[i]; x = (v < thr) ? neg_inf : v; }
    xv[j] = x;
    eq += (i < N && x == vstar) ? 1 : 0;
  }
  if (t == 0) tg_flag = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (eq) tg_flag = 1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int need = TOPK;
  int rank = 0;
  if (tg_flag && vstar != neg_inf) {
    int lo = 0, hi = N;                                   // upper_bound(sorted, v*)
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (sorted_lp[mid] > vstar) hi = mid; else lo = mid + 1; }
    const int upper = lo;
    lo = 0; hi = N;                                       // lower_bound(sorted, v*)
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (sorted_lp[mid] < vstar) lo = mid + 1; else hi = mid; }
    const int lower = lo;
    need = TOPK - (N - upper);
    if (upper - lower > need) {
      int cnt = 0;
      for (int i = t; i < s; i += NT) cnt += (lp[i] == vstar) ? 1 : 0;
      tg_cnt[t] = cnt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int before = 0;
      for (int j = 0; j < NT; j++) before += tg_cnt[j];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tg_cnt[t] = eq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int prefix = 0;
      for (int j = 0; j < t; j++) prefix += tg_cnt[j];
      rank = before + prefix;
    } else {
      need = N + 1;                                       // every tie fits: keep them all
    }
  }
  for (int j = 0; j < TPT; j++) {
    const int i = i0 + j;
    if (i >= N) break;
    const T x = xv[j];
    bool keep = x > vstar;
    if (x == vstar) { keep = rank < need; rank++; }
    out[i] = keep ? x : neg_inf;
  }
"""
_topk_par_kernel = mx.fast.metal_kernel(name="bc_topk_par", input_names=["lp", "sorted_lp", "threshold"],
                                        output_names=["out"], source=_TOPK_SELECT_PAR)


# h2. apply_top_p's threshold without the single-threadgroup scan.
# MLX's contiguous_scan (scan.h) for cumsum(sorted_probs, reverse=True,
# inclusive=False), one threadgroup of LS = 1024 threads x NR = 4 values
# (launch shape found by bit tests), processes the row in blocks of 4096
# (from the end). In block r, with v_i the thread's inclusive scan of its own
# 4 values, pt = simd_prefix_exclusive_sum of the thread totals in its
# simdgroup, sp = the exclusive scan of the simdgroup totals:
#     value_i = ((v_i + prefix_r) + sp) + pt
# and the carried prefix_{r+1} = the block's last value. v_i, pt, sp depend
# only on the block's own data, so (bc_scan_block, the same arithmetic):
#  A. one threadgroup per block computes the block's last-thread (v, sp, pt);
#  B. one threadgroup per block replays the chain prefix_{r+1} =
#     ((v + prefix_r) + sp) + pt over the blocks before it (thread 0, in
#     order: the same float operations MLX performs), recomputes its block's
#     values -- exactly MLX's mass_above values -- and counts those >=
#     t = top_p (float) * (mass_above[0] + sorted_probs[0]) (mass_above[0]
#     from the block-local parts A saved for it, combined the same way);
#  the top-k kernel then sums the per-block counts (integers: exact) to
#     num_dropped and reads threshold = sorted_lp[num_dropped].
# sorted_probs = Exp(float(sorted_lp)) is MLX's Exp functor (precise::exp).
_SCAN_HEADER = r"""
template <typename T, int N, int NR, int LS>
inline void bc_scan_block(const device T* sorted_lp, int r, uint lid, uint lane, uint sg,
                          threadgroup float* sgs, thread float* values, thread float& pt, thread float& sp) {
  const int offset = r * LS * NR + (int)lid * NR;
  for (int i = 0; i < NR; i++) {
    const int pos = N - offset - NR + i;          // MLX: in + axis_size - offset - N_READS, element i
    values[NR - i - 1] = (pos >= 0) ? metal::precise::exp(static_cast<float>(sorted_lp[pos])) : 0.0f;
  }
  for (int i = 1; i < NR; i++) values[i] = values[i] + values[i - 1];
  pt = simd_prefix_exclusive_sum(values[NR - 1]);
  if (lane == 31) sgs[sg] = pt + values[NR - 1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) sgs[lane] = simd_prefix_exclusive_sum(sgs[lane]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sp = sgs[sg];
}
"""

# A: summary[3r..3r+2] = (v, sp, pt) of block r's last thread; summary[3NB..] =
# (v, sp, pt) of the element at position 1 (mass_above[0] = its value).
_SCAN_A = r"""
  constexpr int NB = (N + NR * LS - 1) / (NR * LS);
  threadgroup float sgs[32];
  const uint lid = thread_position_in_threadgroup.x;
  const int r = threadgroup_position_in_grid.x;
  float values[NR];
  float pt, sp;
  bc_scan_block<T, N, NR, LS>(sorted_lp, r, lid, thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
                              sgs, values, pt, sp);
  if (lid == LS - 1) {
    summary[3 * r] = values[NR - 1];
    summary[3 * r + 1] = sp;
    summary[3 * r + 2] = pt;
  }
  const int offset = r * LS * NR + (int)lid * NR;
  for (int i = 0; i < NR; i++) {
    // values[NR - i - 1] is mass_above[N - offset - 1 - NR + i]
    if (N - offset - 1 - NR + i == 0) {
      summary[3 * NB] = values[NR - i - 1];
      summary[3 * NB + 1] = sp;
      summary[3 * NB + 2] = pt;
    }
  }
"""

# B: counts[r] = #{p in block r: mass_above[p] >= t} (block 0 also holds
# mass_above[N - 1] = 0).
_SCAN_B = r"""
  constexpr int NB = (N + NR * LS - 1) / (NR * LS);
  threadgroup float sgs[32];
  threadgroup float shared[2];
  threadgroup int cnts[32];
  const uint lid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int r = threadgroup_position_in_grid.x;
  constexpr int OFF0 = ((N - 2) / NR) * NR;          // the thread holding mass_above[0]
  constexpr int R0 = OFF0 / (NR * LS);               // and its block
  if (lid == 0) {
    float prefix = 0.0f, mine = 0.0f;
    for (int j = 0; j < NB; j++) {
      if (j == r) mine = prefix;
      if (j == R0) {
        float m0 = summary[3 * NB] + prefix;       // ((v + prefix) + sp) + pt at position 1
        m0 = m0 + summary[3 * NB + 1];
        m0 = m0 + summary[3 * NB + 2];
        const float total = m0 + metal::precise::exp(static_cast<float>(sorted_lp[0]));
        shared[1] = top_p[0] * total;
      }
      float nxt = summary[3 * j] + prefix;
      nxt = nxt + summary[3 * j + 1];
      prefix = nxt + summary[3 * j + 2];
    }
    shared[0] = mine;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float prefix = shared[0];
  const float t = shared[1];
  float values[NR];
  float pt, sp;
  bc_scan_block<T, N, NR, LS>(sorted_lp, r, lid, lane, sg, sgs, values, pt, sp);
  const int offset = r * LS * NR + (int)lid * NR;
  int cnt = (lid == 0 && offset == 0 && 0.0f >= t) ? 1 : 0;
  for (int i = 0; i < NR; i++) {
    float v = values[NR - i - 1] + prefix;
    v = v + sp;
    v = v + pt;
    if (N - offset - 1 - NR + i >= 0) cnt += (v >= t) ? 1 : 0;
  }
  cnt = simd_sum(cnt);
  if (lane == 0) cnts[sg] = cnt;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    int total = 0;
    for (int j = 0; j < LS / 32; j++) total += cnts[j];
    counts[r] = total;
  }
"""
_scan_a_kernel = mx.fast.metal_kernel(name="bc_top_p_scan_a", input_names=["sorted_lp"], output_names=["summary"],
                                      source=_SCAN_A, header=_SCAN_HEADER)
_scan_b_kernel = mx.fast.metal_kernel(name="bc_top_p_scan_b", input_names=["sorted_lp", "summary", "top_p"],
                                      output_names=["counts"], source=_SCAN_B, header=_SCAN_HEADER)
# _TOPK_SELECT_PAR with threshold = sorted_lp[sum of the per-block counts].
_TOPK_SELECT_PAR2 = _TOPK_SELECT_PAR.replace(
    "  const T thr = threshold[0];",
    "  int n_dropped = 0;\n  for (int j = 0; j < NBLK; j++) n_dropped += counts[j];\n  const T thr = sorted_lp[n_dropped];")
assert _TOPK_SELECT_PAR2 != _TOPK_SELECT_PAR
_topk_par2_kernel = mx.fast.metal_kernel(name="bc_topk_par2", input_names=["lp", "sorted_lp", "counts"],
                                         output_names=["out"], source=_TOPK_SELECT_PAR2)
_SCAN_LS, _SCAN_NR = 1024, 4    # MLX's contiguous_scan launch for these rows (bit tests)


def _top_p_top_k(logprobs, top_p, top_k):
    """apply_top_k(apply_top_p(logprobs, top_p), top_k) for one finite bf16 row."""
    N = logprobs.size
    sorted_lp = _sort_bf16(logprobs)
    grid = dict(grid=((N + 1023) // 1024 * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(N,)], output_dtypes=[logprobs.dtype])
    B = _SCAN_LS * _SCAN_NR
    if N < 4 * B:                       # rows outside the bit-tested range: the compiled graph
        threshold = _top_p_threshold(sorted_lp, top_p)
        return _topk_par_kernel(
            inputs=[logprobs.reshape(-1), sorted_lp.reshape(-1), threshold.reshape(-1)],
            template=[("T", logprobs.dtype), ("N", N), ("TOPK", top_k)], **grid)[0].reshape(logprobs.shape)
    NB = (N + B - 1) // B
    scan_t = [("T", logprobs.dtype), ("N", N), ("NR", _SCAN_NR), ("LS", _SCAN_LS)]
    summary = _scan_a_kernel(inputs=[sorted_lp.reshape(-1)], template=scan_t, grid=(NB * _SCAN_LS, 1, 1),
                             threadgroup=(_SCAN_LS, 1, 1), output_shapes=[(3 * NB + 3,)],
                             output_dtypes=[mx.float32])[0]
    counts = _scan_b_kernel(inputs=[sorted_lp.reshape(-1), summary, mx.array([top_p], mx.float32)],
                            template=scan_t, grid=(NB * _SCAN_LS, 1, 1), threadgroup=(_SCAN_LS, 1, 1),
                            output_shapes=[(max(NB, 8),)], output_dtypes=[mx.int32])[0]
    return _topk_par2_kernel(
        inputs=[logprobs.reshape(-1), sorted_lp.reshape(-1), counts],
        template=[("T", logprobs.dtype), ("N", N), ("TOPK", top_k), ("NBLK", NB)], **grid)[0].reshape(logprobs.shape)


def _fast_sampler(sampler, vocab, softcapped):
    """A function giving the same token as `sampler` with the same RNG use, if
    `sampler` is mlx_lm's make_sampler(temp > 0, 0 < top_p < 1, 0 < top_k <
    vocab) with no other method (read from its closure); otherwise None and
    the app's sampler is used as is."""
    try:
        if (getattr(sampler, "__module__", None) != _sample_utils.__name__
                or sampler.__qualname__ != "make_sampler.<locals>.sampler" or not softcapped):
            return None
        cells = dict(zip(sampler.__code__.co_freevars, (c.cell_contents for c in sampler.__closure__)))
        methods, temp = cells["sampling_methods"], cells["temp"]
        if len(methods) != 2 or not isinstance(temp, (int, float)) or temp <= 0:
            return None
        params = []
        for fn, name, arg in zip(methods, ("apply_top_p", "apply_top_k"), ("top_p", "top_k")):
            if fn.__code__.co_names != (name,) or fn.__code__.co_freevars != (arg,):
                return None
            params.append(fn.__closure__[0].cell_contents)
        top_p, top_k = params
        if not (isinstance(top_p, float) and 0 < top_p < 1.0) or not (isinstance(top_k, int) and 0 < top_k < vocab):
            return None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None

    def sample(logprobs):
        if logprobs.dtype != mx.bfloat16 or logprobs.ndim != 2 or logprobs.shape[0] != 1:
            return sampler(logprobs)
        return _sample_utils.categorical_sampling(_top_p_top_k(logprobs, top_p, top_k), temp)
    return sample


# ---------------------------------------------------------------------------
# h. The attention tail folded into the kernels that consume it (one fewer
#    dependent launch per layer). The tails of d. are each one 704-thread
#    (D/4) threadgroup; here every 1024-thread threadgroup of the consuming
#    kernel recomputes the tail itself, with the same arithmetic:
#    threads t < D/4 hold elements 4t..4t+3 exactly as in d.; threads
#    t >= D/4 form whole simdgroups (D/4 = 704 = 22 x 32) holding nothing:
#    their partial sums are +0, so the slots they write in bc_rms_reduce are
#    the +0 the slot was zeroed to in d. -- the 32-slot simd_sum gets the same
#    32 values. Every threadgroup thus gets the tail's exact output (kept in
#    threadgroup memory); threadgroup 0 also stores the residual stream h.
#      dense-MLP gate/up kernel <- tail_attn (n_ff; stores h)
#      router kernel            <- tail_attn (n_router; stores n_ff2 for experts)
#    The projections then read their input from threadgroup memory: the same
#    values, the same qmv arithmetic. (Folding tail_ffn into the next q/k/v
#    kernel the same way was exact too but slower, so tail_ffn stays d.)
# ---------------------------------------------------------------------------

# tail_attn (d.): h = res + post_attention_layernorm(o); xs = W_X * T(h * inv(EPS_X));
# with STORE_H, threadgroup 0 stores h; with STORE_FF2, n_ff2 (device).
_PRO_TAIL_ATTN = r"""
  threadgroup float local_sums[96];
  threadgroup T xs[K];
  {
    const uint ptid = thread_position_in_threadgroup.x;
    const uint plane = thread_index_in_simdgroup;
    const uint psg = simdgroup_index_in_threadgroup;
    const bool act = ptid < K / 4;
    const int i0 = act ? (int)ptid * 4 : 0;
    const bool tg0 = act && threadgroup_position_in_grid.x == 0 && threadgroup_position_in_grid.z == 0;
    T ov[4], hv[4];
    for (int j = 0; j < 4; j++) ov[j] = act ? o[i0 + j] : T(0);
    float acc[1] = {act ? bc_sumsq4(ov) : 0.0f};
    bc_rms_reduce<1>(acc, local_sums, plane, psg);
    const float inv = bc_rms_inv<K>(acc[0], peps[0]);
    for (int j = 0; j < 4; j++) {
      const T a = w_attn[i0 + j] * static_cast<T>(ov[j] * inv);
      hv[j] = BcAdd()(resid[i0 + j], a);
      if (STORE_H && tg0) h_out[i0 + j] = hv[j];
    }
    acc[0] = act ? bc_sumsq4(hv) : 0.0f;
    bc_rms_reduce<1>(acc, local_sums, plane, psg);
    const float invx = bc_rms_inv<K>(acc[0], peps[EPS_X]);
    if (act) for (int j = 0; j < 4; j++) xs[i0 + j] = w_x[i0 + j] * static_cast<T>(hv[j] * invx);
    if (STORE_FF2 && tg0) {
      const float inv3 = bc_rms_inv<K>(acc[0], peps[3]);
      for (int j = 0; j < 4; j++) n_ff2[i0 + j] = w_ff2[i0 + j] * static_cast<T>(hv[j] * inv3);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_PRO_R, _PRO_SG = 2, 32     # 1024-thread threadgroups (>= D/4 threads), 64 rows each

_GLU_PRO = _PRO_TAIL_ATTN + _GLU.replace("sg + so, bg + so, x, lane, rg);", "sg + so, bg + so, (threadgroup const T*)xs, lane, rg);") \
                                .replace("su + so, bu + so, x, lane, ru);", "su + so, bu + so, (threadgroup const T*)xs, lane, ru);")
assert _GLU_PRO.count("(threadgroup const T*)xs") == 2
_glu_pro_kernel = mx.fast.metal_kernel(
    name="bc_qmv_geglu_pro", input_names=["o", "resid", "w_attn", "w_x", "w_ff2", "peps",
                                          "wg", "sg", "bg", "wu", "su", "bu", "idx", "cst"],
    output_names=["y", "h_out", "n_ff2"], source=_GLU_PRO, header=_TAIL_HEADER)

_ROUTER_PRO = _PRO_TAIL_ATTN + _ROUTER.replace("const device T* xp = x + lane * VPT;",
                                               "threadgroup const T* xp = xs + lane * VPT;")
assert _ROUTER_PRO.count("threadgroup const T* xp") == 1
_router_pro_kernel = mx.fast.metal_kernel(
    name="bc_router_pro", input_names=["o", "resid", "w_attn", "w_x", "w_ff2", "peps", "w", "scales", "biases", "pes"],
    output_names=["idx_out", "w_out", "h_out", "n_ff2"], source=_ROUTER_PRO,
    header=_TAIL_HEADER + _ROUTER_HEADER[len(_HEADER):])


def _fuse_ok(lm):
    """Shapes for which h. applies: D/4 <= 1024 threads and whole 64-row tiles."""
    D = lm.args.hidden_size
    if D // 4 > 32 * _PRO_SG or _ROUTER_NSG != _PRO_SG:
        return False
    tile = _PRO_R * _PRO_SG
    for layer in lm.model.layers:
        if layer.mlp.gate_proj["weight"].shape[-2] % tile:
            return False
    return True


def _mlp_glu_pro(o, res, t, gate, up, cst):
    """(geglu(gate(n_ff), up(n_ff)), h) with h, n_ff from tail_attn(o, res)."""
    K, N = o.size, gate["weight"].shape[-2]
    return _glu_pro_kernel(
        inputs=[o, res, t["w_attn"], t["w_ff"], t["w_ff2"], t["eps_attn"],
                gate["weight"], gate["scales"], gate["biases"], up["weight"], up["scales"], up["biases"],
                mx.zeros((1,), mx.uint32), cst],
        template=[("T", o.dtype), ("K", K), ("N", N), ("R", _PRO_R), ("SG", _PRO_SG), ("GATHER", 0),
                  ("STORE_H", 1), ("STORE_FF2", 0), ("EPS_X", 1)],
        grid=(N // (_PRO_R * _PRO_SG) * 32 * _PRO_SG, 1, 1), threadgroup=(32 * _PRO_SG, 1, 1),
        output_shapes=[(1, N), (K,), (8,)], output_dtypes=[o.dtype] * 3)[:2]


def _router_pro(r, o, res, t):
    """(indices, weights, n_ff2) of the Router with n_router, n_ff2 from tail_attn(o, res)."""
    p = r.proj
    k = r.config.top_k_experts
    K = o.size
    idx, w, _, n_ff2 = _router_pro_kernel(
        inputs=[o, res, t["w_attn"], t["w_router"], t["w_ff2"], t["eps_attn"],
                p["weight"], p["scales"], p["biases"], r.per_expert_scale],
        template=[("T", o.dtype), ("K", K), ("NE", p["weight"].shape[0]), ("TOPK", k),
                  ("RPS", _ROUTER_RPS), ("NSG", _ROUTER_NSG), ("STORE_H", 0), ("STORE_FF2", 1), ("EPS_X", 2)],
        grid=(32 * _ROUTER_NSG, 1, 1), threadgroup=(32 * _ROUTER_NSG, 1, 1),
        output_shapes=[(k,), (k,), (8,), (K,)], output_dtypes=[mx.uint32, o.dtype, o.dtype, o.dtype])
    return idx, w, n_ff2


# ---------------------------------------------------------------------------
# One-token forward pass: gemma4.Model -> gemma4_text.Model -> Gemma4TextModel
# -> DecoderLayer -> Attention / MLP / Router / Experts, op for op, for L == 1
# ---------------------------------------------------------------------------

def _attention(a, x, mask, cache, p):
    """gemma4_text.Attention.__call__ with a cache, for its own k/v. With p
    (this layer's constants), q/k/v up to the cache update come from
    _attn_inputs (the same values as the commented ops)."""
    offset = mx.array(cache.offset)
    B, L, _ = x.shape
    if p is not None:
        queries, keys, values = _attn_inputs(a, x.reshape(-1), offset, p)
    else:
        queries = a.q_proj(x).reshape(B, L, a.n_heads, a.head_dim)
        queries = a.q_norm(queries)
        keys = a.k_proj(x).reshape(B, L, a.n_kv_heads, a.head_dim)
        values = keys
        if not a.use_k_eq_v:
            values = a.v_proj(x).reshape(B, L, a.n_kv_heads, a.head_dim)
        keys = a.k_norm(keys)
        keys = keys.transpose(0, 2, 1, 3)
        keys = a.rope(keys, offset=offset)
        values = a.v_norm(values)
        values = values.transpose(0, 2, 1, 3)
        queries = queries.transpose(0, 2, 1, 3)
        queries = a.rope(queries, offset=offset)
    keys, values = cache.update_and_fetch(keys, values)
    output = _sdpa(queries, keys, values, a.scale, mask)
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return a.o_proj(output)


def _decode_forward(helpers, inputs, cache):
    """The model's forward pass for one token (inputs of shape (1, 1)).

    Per layer, as DecoderLayer.__call__:
      o = attention(input_layernorm(h))           (_attention)
      h, n_ff, n_router, n_ff2 = ...               (_tail_attn: post-attention
                                                    norm, residual, three norms)
      mlp = down(geglu(gate(n_ff), up(n_ff)))      (MLP.__call__)
      idx, w = Router after its norm (n_router)   (_router)
      expo = sum_e w_e * down_e(geglu(...))        (Experts.__call__ on n_ff2)
      h, x_next = ...                              (_tail_ffn: post-FFN norms,
                                                    add, norm, residual, layer
                                                    scale, next input norm)
    """
    lm = helpers["lm"]
    tm = lm.model
    cst = helpers["cst"]
    h = tm.embed_tokens(inputs)
    h = h * tm.embed_scale
    masks = tm._make_masks(h, cache)
    shape = h.shape
    x = tm.layers[0].input_layernorm(h)
    h = h.reshape(-1)
    if helpers["fuse"]:
        # h.: the same per-layer computation with tail_attn inside the
        # dense-MLP gate/up kernel (which stores h) and the router kernel
        # (which stores n_ff2); both read the same o and residual.
        for layer, t, ap, c, mask in zip(tm.layers, helpers["tails"], helpers["attn"], cache, masks):
            o = _attention(layer.self_attn, x, mask, c, ap).reshape(-1)
            m = layer.mlp
            res = h                             # the residual tail_attn adds to
            act_mlp, h = _mlp_glu_pro(o, res, t, m.gate_proj, m.up_proj, cst)   # h: tail_attn's
            mlp = _qmv(act_mlp.reshape(-1), m.down_proj)
            ids, top_k_weights, n_ff2 = _router_pro(layer.router, o, res, t)
            sg = layer.experts.switch_glu
            act = _qmv_geglu(n_ff2, sg.gate_proj, sg.up_proj, cst, ids)
            expo = _qmv_down_wsum(act, sg.down_proj, ids, top_k_weights)
            h, x = _tail_ffn(mlp, expo, h, t)
            x = x.reshape(shape)
    else:
      for layer, t, ap, c, mask in zip(tm.layers, helpers["tails"], helpers["attn"], cache, masks):
        o = _attention(layer.self_attn, x, mask, c, ap)
        h, n_ff, n_router, n_ff2 = _tail_attn(o.reshape(-1), h, t)
        m = layer.mlp
        mlp = _qmv(_qmv_geglu(n_ff, m.gate_proj, m.up_proj, cst).reshape(-1), m.down_proj)
        ids, top_k_weights = _router(layer.router, n_router)
        sg = layer.experts.switch_glu
        act = _qmv_geglu(n_ff2, sg.gate_proj, sg.up_proj, cst, ids)
        expo = _qmv_down_wsum(act, sg.down_proj, ids, top_k_weights)
        h, x = _tail_ffn(mlp, expo, h, t)
        x = x.reshape(shape)
    out = tm.embed_tokens.as_linear(x)   # x is tm.norm(h) after the last layer
    if lm.final_logit_softcapping is not None:
        out = _gemma4_text.logit_softcap(lm.final_logit_softcapping, out)
    return out


def _find_text_model(model):
    lm = getattr(model, "language_model", model)
    return lm if isinstance(lm, _gemma4_text.Model) else None


def _layout_ok(lm):
    """The model is the layout _decode_forward transcribes, with the dtypes and
    quantization the kernels reproduce; otherwise one-token steps run the
    model's own __call__."""
    cfg, tm = lm.args, lm.model
    D = cfg.hidden_size
    if not lm.tie_word_embeddings or cfg.num_kv_shared_layers or cfg.hidden_size_per_layer_input:
        return False
    if not cfg.enable_moe_block or D % 128 or D > 4096:
        return False
    if not isinstance(tm.norm, nn.RMSNorm) or tm.norm.weight.dtype != mx.bfloat16:
        return False
    for layer in tm.layers:
        a, m, sg, r = layer.self_attn, layer.mlp, layer.experts.switch_glu, layer.router
        if not a.has_kv or r.config.top_k_experts >= 64 or not isinstance(sg.activation, _gemma4_text.GeGLU):
            return False
        if not all(_qmv_ok(p) for p in (m.gate_proj, m.up_proj, m.down_proj, sg.gate_proj, sg.up_proj, sg.down_proj)):
            return False
        if m.gate_proj["weight"].shape != m.up_proj["weight"].shape:
            return False
        if sg.gate_proj["weight"].shape != sg.up_proj["weight"].shape:
            return False
        norms = (layer.input_layernorm, layer.post_attention_layernorm, layer.pre_feedforward_layernorm,
                 layer.post_feedforward_layernorm_1, layer.pre_feedforward_layernorm_2,
                 layer.post_feedforward_layernorm_2, layer.post_feedforward_layernorm)
        if not all(isinstance(n, nn.RMSNorm) and n.weight.dtype == mx.bfloat16 and n.weight.shape == (D,)
                   for n in norms):
            return False
        if r.scale.dtype != mx.bfloat16 or r.per_expert_scale.dtype != mx.bfloat16 or not _router_ok(r):
            return False
        if layer.layer_scalar is not None and (layer.layer_scalar.dtype != mx.bfloat16 or layer.layer_scalar.size != 1):
            return False
    return True


def setup(model, helpers=None):
    """Check the layout, prepare per-layer constants (references to the
    model's own norm weights, the router's scale * root_size, eps values) and
    compile every kernel variant once."""
    model = getattr(model, "parts", [model])[0]
    lm = _find_text_model(model)
    if lm is None or not _layout_ok(lm):
        return {"fast": False}
    tm = lm.model
    layers = tm.layers
    tails = []
    for i, layer in enumerate(layers):
        nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else tm.norm
        r = layer.router
        scalar = layer.layer_scalar
        tails.append({
            "w_attn": layer.post_attention_layernorm.weight,
            "w_ff": layer.pre_feedforward_layernorm.weight,
            # Router.__call__ computes self.scale * self._root_size (bf16) on
            # every call; both factors are constants, so the product is too.
            "w_router": r.scale * r._root_size,
            "w_ff2": layer.pre_feedforward_layernorm_2.weight,
            "eps_attn": mx.array([layer.post_attention_layernorm.eps, layer.pre_feedforward_layernorm.eps,
                                  r.eps, layer.pre_feedforward_layernorm_2.eps], mx.float32),
            "w1": layer.post_feedforward_layernorm_1.weight,
            "w2": layer.post_feedforward_layernorm_2.weight,
            "w3": layer.post_feedforward_layernorm.weight,
            "scalar": scalar if scalar is not None else mx.ones((1,), mx.bfloat16),
            "has_scalar": scalar is not None,
            "w4": nxt.weight,
            "eps_ffn": mx.array([layer.post_feedforward_layernorm_1.eps, layer.post_feedforward_layernorm_2.eps,
                                 layer.post_feedforward_layernorm.eps, nxt.eps], mx.float32),
        })
    cst = _geglu_constants(mx.bfloat16)
    mx.eval([[t["w_router"], t["eps_attn"], t["eps_ffn"], t["scalar"]] for t in tails], cst)
    attn = [_attn_params(layer.self_attn) if _attn_inputs_ok(layer.self_attn) else None for layer in layers]
    mx.eval([[v for v in p.values() if isinstance(v, mx.array)] for p in attn if p is not None])
    helpers = {"fast": True, "lm": lm, "tails": tails, "cst": cst, "attn": attn,
               "fuse": _fuse_ok(lm) and all(p is not None for p in attn)}
    _warm_up(helpers)
    return helpers


def _warm_up(helpers):
    """Compile each kernel variant now rather than inside the first request
    (outputs discarded; nothing here is kept)."""
    lm, t, cst = helpers["lm"], helpers["tails"][0], helpers["cst"]
    layer = lm.model.layers[0]
    dt = mx.bfloat16
    D = lm.args.hidden_size
    z = mx.zeros((D,), dt)
    outs = list(_tail_attn(z, z, t)) + list(_tail_ffn(z, z, z, t))
    seen = set()
    for lyr, p in zip(lm.model.layers, helpers["attn"]):
        a = lyr.self_attn
        key = (a.head_dim, a.n_kv_heads, a.use_k_eq_v, p is not None and p["has_freqs"])
        if p is not None and key not in seen:
            seen.add(key)
            outs += list(_attn_inputs(a, z, mx.array(0), p))
    m, sg = layer.mlp, layer.experts.switch_glu
    outs.append(_qmv(_qmv_geglu(z, m.gate_proj, m.up_proj, cst).reshape(-1), m.down_proj))
    if helpers["fuse"]:
        outs += list(_mlp_glu_pro(z, z, t, m.gate_proj, m.up_proj, cst))
        outs += list(_router_pro(layer.router, z, z, t))
    k = layer.router.config.top_k_experts
    outs += list(_router(layer.router, z))
    ids = mx.zeros((k,), mx.uint32)
    outs.append(_qmv_down_wsum(_qmv_geglu(z, sg.gate_proj, sg.up_proj, cst, ids), sg.down_proj, ids,
                               mx.zeros((k,), dt)))
    if lm.final_logit_softcapping is not None:
        outs.append(_top_p_top_k(mx.zeros((1, lm.args.vocab_size), dt), 0.95, 64))
    for H, KH, Dh, N in ((16, 2, 512, 1024), (16, 2, 512, 1025), (16, 2, 512, 8193)):
        q = mx.zeros((1, H, 1, Dh), dt)
        kv = mx.zeros((1, KH, N, Dh), dt)
        outs.append(_fast_sdpa(q, kv, kv, 1.0))
    mx.eval(outs)


# ---------------------------------------------------------------------------
# Generation (MLX-LM's stream_generate + generate_step, transcribed)
# ---------------------------------------------------------------------------

def _generate(model, tokenizer, prompt, max_tokens, sampler, prompt_cache, helpers):
    """Yields (text, generation_tokens, finish_reason, generation_tps, peak_memory)
    for each GenerationResponse stream_generate would yield."""
    if max_tokens == 0:
        raise ValueError("Maximum number of tokens must be non-zero (use -1 for no limit).")
    if not isinstance(tokenizer, TokenizerWrapper):
        tokenizer = TokenizerWrapper(tokenizer)
    prompt = mx.array(prompt)
    detokenizer = tokenizer.detokenizer
    eos = tokenizer.eos_token_ids
    stream = generation_stream
    fast = helpers is not None and helpers.get("fast", False)

    def _step(input_tokens):
        with mx.stream(stream):
            if fast and input_tokens.shape[0] == 1:
                logits = _decode_forward(helpers, input_tokens[None], prompt_cache)
            else:
                logits = model(input_tokens[None], cache=prompt_cache)
            logits = logits[:, -1, :]
            logprobs = logits - mx.logsumexp(logits, keepdims=True)
            sampled = sampler(logprobs)
            return sampled, logits

    with wired_limit(model, [stream]):
        tic = time.perf_counter()
        with mx.stream(stream):
            total = len(prompt)
            processed = 0
            # Same chunks, same calls, same order as generate_step.  For short
            # prompts (the usual case: only the few generation-prompt tokens)
            # the chunk is not evaluated on its own: it is evaluated together
            # with the first step below.  Where a graph is cut into evals does
            # not change any value (the same kernels run on the same inputs in
            # the same order); it only removes a GPU-idle sync point.  Long
            # prompts keep generate_step's per-chunk eval + clear_cache.
            while total - processed > 1:
                remaining = (total - processed) - 1
                n_to_process = min(2048, remaining)
                model(prompt[:n_to_process][None], cache=prompt_cache)
                if total > 64:
                    mx.eval([c.state for c in prompt_cache])
                    mx.clear_cache()
                processed += n_to_process
                prompt = prompt[n_to_process:]

            y, logits = _step(prompt)
            mx.async_eval(y)

        n = 0
        token = None
        while True:
            if n != max_tokens:
                next_y, next_logits = _step(y)
                mx.async_eval(next_y)
            if n == 0:
                mx.eval(y)
            if n == max_tokens:
                break
            token = y.item()
            chose(logits)
            if n == 0:
                tic = time.perf_counter()
            # stream_generate's loop body
            if token in eos:
                break
            detokenizer.add_token(token)
            if (n + 1) == max_tokens:
                break
            yield (detokenizer.last_segment, n + 1, None,
                   (n + 1) / (time.perf_counter() - tic), mx.get_peak_memory() / 1e9)
            if n % 256 == 0:
                mx.clear_cache()
            y, logits = next_y, next_logits
            n += 1

        detokenizer.finalize()
        yield (detokenizer.last_segment, n + 1, "stop" if token in eos else "length",
               (n + 1) / (time.perf_counter() - tic), mx.get_peak_memory() / 1e9)


def send(self, user_text, helpers=None):
    """Add a user message and stream the reply as text chunks.

    Yields str chunks; when done, `self.last_stats` holds timing info.
    """
    start = time.perf_counter()
    if helpers is None:
        helpers = setup(self.model)
    self.messages.append({"role": "user", "content": user_text})
    history = self._render(add_generation_prompt=False)
    prompt = self._render(add_generation_prompt=True)

    if self._cache is None or not history.startswith(self._cached_text):
        self._cache = make_prompt_cache(self.model)
        self._cached_text = ""
    new_tokens = self._encode(history[len(self._cached_text):])
    self._prefill(new_tokens)
    self._cached_text = history

    # Generate on a copy so the stored cache stays at the end of the user turn.
    gen_cache = copy.deepcopy(self._cache)
    gen_prompt = self._encode(prompt[len(history):])

    sampler = self.sampler
    if helpers.get("fast", False):
        lm = helpers["lm"]
        sampler = _fast_sampler(self.sampler, lm.args.vocab_size,
                                lm.final_logit_softcapping is not None) or self.sampler

    text, first_token_at, last = "", None, None
    for last in _generate(self.model, self.tokenizer, gen_prompt, self.max_tokens,
                          sampler, gen_cache, helpers):
        if first_token_at is None:
            first_token_at = time.perf_counter()
        text += last[0]
        yield last[0]

    self.messages.append({"role": "assistant", "content": text})
    end = time.perf_counter()
    _, gen_tokens, finish_reason, gen_tps, peak = last
    self.last_stats = {
        "prefill_tokens": len(new_tokens) + len(gen_prompt),
        "context_tokens": len(self._encode(prompt)) + gen_tokens,
        "ttft": first_token_at - start,
        "gen_tokens": gen_tokens,
        "gen_tps": gen_tps,
        "total": end - start,
        "finish_reason": finish_reason,
        "peak_mem_gb": peak,
    }
