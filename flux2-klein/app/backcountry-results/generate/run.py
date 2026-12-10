# target: /Users/ec2-user/flux/app/runs/2026-12-08_01-58-49-199236/app/flux_app.py:generate
# written as: 81ec6e38afa85426
"""Faster generate for FLUX.2 Klein 4B.

It computes exactly what Flux2Klein.generate_image computes, op for op, and returns the same bits.
What changes is how some of those ops are run on the GPU:

1. Transformer, q/k path: the per-head RMSNorm (float32) + RoPE chain, which MLX runs as ~10 separate
   memory-bound kernels per attention layer, is one Metal kernel doing the same float32 arithmetic.
2. Transformer, matmuls with an elementwise neighbour: the matmul runs on MLX's own steel GEMM code
   (MLX's headers, instantiated through mx.fast.metal_kernel) and the neighbouring elementwise ops are
   applied to its output tile before it is stored, with the same bf16 roundings MLX applies:
     - up-projection + SwiGLU          (silu(x1) * x2 of the two halves of the projection)
     - attention output projection reading the attention result in its [B, H, L, D] layout
       (no transpose / concatenate copy) and adding the gated residual  (res + gate * y)
     - feed-forward down-projection + gated residual
     - q, k, v projections of one input as one launch (three weights, three outputs); the text
       encoder's q/k/v and gate/up projections (+ silu * up) use the same kernels
   Used only where the original matmul runs MLX's regular steel GEMM (not its split-K kernel for small
   outputs) and the rows fill whole tiles; see _tiles.
   The last single block computes its per-row work (q, attention rows, MLP, output projection) only for
   the image rows, the only rows the transformer returns (see _single_block).
3. The text encoder's forward pass and the transformer step are mx.compile'd once (setup) instead of
   being traced again on every call; the text-conditioning projection (context_embedder), which does
   not depend on the step, is computed once per call instead of once per step.
4. VAE decode: the same strip decoder ops, without the ~360 intermediate mx.eval round trips, each
   layer mx.compile'd; GroupNorm statistics, GroupNorm apply + SiLU + conv padding, and the upsampler's
   nearest-neighbour + padding copies each run as one Metal kernel doing the same float32/bf16 ops in the
   same order; the per-strip bias (+ residual) adds write directly into the joined layer output instead
   of into per-strip arrays that are then concatenated.
5. Text encoder: attention skips the trailing key blocks that are entirely padding (all -inf in the
   mask), which contribute exactly nothing to MLX's online softmax.

Anything outside the default configuration (quantized / LoRA / other decoders, shapes the fused kernels
do not tile) runs mflux's / MLX's own code path.
"""

import os
import re

import mlx.core as mx
import numpy as np
from mlx import nn
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.flux2.model.flux2_text_encoder.prompt_encoder import Flux2PromptEncoder
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_transformer.feed_forward import Flux2FeedForward, Flux2SwiGLU
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.utils.image_util import ImageUtil

_BF16 = mx.bfloat16

# ---------------------------------------------------------------------------------------------
# 1. Fused q/k RMSNorm + RoPE (+ V gather) kernel.
#
# The original, per attention layer (AttentionUtils.process_qkv + apply_rope_bshd):
#     q = norm_q(q.astype(float32)).astype(bf16)            # nn.RMSNorm -> mx.fast.rms_norm, axis 128
#     (same for k), [double blocks: concatenate txt|img along the sequence]
#     q_f = q.astype(float32); out0 = re*cos + (-im)*sin; out1 = im*cos + re*sin; -> bf16
#
# mx.fast.rms_norm on a 128-wide float32 row runs one simdgroup per row: lane i owns elements
# 4i..4i+3, accumulates x*x sequentially in float, reduces with simd_sum, takes
# metal::precise::rsqrt(sum/128 + eps), and writes w * (x * inv) (weight promoted to float32).
# The kernel below does exactly that, rounds to bf16 (the .astype(bf16)), widens back to float
# (the rope's .astype(float32)), applies the rope products and sums with FMA contraction disabled
# (MLX's elementwise kernels evaluate a*b + c*d as two rounded products and a rounded sum), and
# rounds to bf16. V is only copied (bit-for-bit) into the [B, H, L, D] layout, which is what
# the original's transpose/concatenate produce. Checked bit-for-bit against the original ops.
# ---------------------------------------------------------------------------------------------

_QK_HEADER = """
#include <metal_simdgroup>
#pragma METAL fp contract(off)
"""

_QK_SOURCE = """
    uint gid = thread_position_in_grid.x;
    uint lane = gid & 31;
    uint row = gid >> 5;
    const uint HL = NH * LT;
    if (row >= 3 * HL) return;
    uint which = row / HL;            // 0 = q, 1 = k, 2 = v
    uint rem = row - which * HL;
    uint h = rem / LT;                // head
    uint l = rem - h * LT;            // token in the joint (txt | img) sequence
    bool is_txt = l < LTXT;
    const device bfloat16_t* src;
    uint off;
    if (which == 0) { src = is_txt ? qt : qi; off = is_txt ? OFF_QT : OFF_QI; }
    else if (which == 1) { src = is_txt ? kt : ki; off = is_txt ? OFF_KT : OFF_KI; }
    else { src = is_txt ? vt : vi; off = is_txt ? OFF_VT : OFF_VI; }
    uint srow = is_txt ? l : l - LTXT;
    uint stride = is_txt ? STRIDE_T : STRIDE_I;
    uint d = lane * 4;
    const device bfloat16_t* p = src + (size_t)srow * stride + off + h * 128 + d;
    size_t oidx = ((size_t)(h * LT + l)) * 128 + d;
    if (which == 2) {
        vo[oidx + 0] = p[0]; vo[oidx + 1] = p[1]; vo[oidx + 2] = p[2]; vo[oidx + 3] = p[3];
        return;
    }
    float x0 = float(p[0]), x1 = float(p[1]), x2 = float(p[2]), x3 = float(p[3]);
    float acc = 0.0f;
    acc += x0 * x0; acc += x1 * x1; acc += x2 * x2; acc += x3 * x3;
    acc = simd_sum(acc);
    float inv = metal::precise::rsqrt(acc / 128.0f + EPS);
    const device float* w = (which == 0) ? (is_txt ? wq_t : wq_i) : (is_txt ? wk_t : wk_i);
    float n0 = float(bfloat16_t(w[d + 0] * (x0 * inv)));
    float n1 = float(bfloat16_t(w[d + 1] * (x1 * inv)));
    float n2 = float(bfloat16_t(w[d + 2] * (x2 * inv)));
    float n3 = float(bfloat16_t(w[d + 3] * (x3 * inv)));
    uint ci = l * 64 + lane * 2;
    float c0 = cosv[ci], s0 = sinv[ci], c1 = cosv[ci + 1], s1 = sinv[ci + 1];
    float o0 = n0 * c0 + (-n1) * s0;
    float o1 = n1 * c0 + n0 * s0;
    float o2 = n2 * c1 + (-n3) * s1;
    float o3 = n3 * c1 + n2 * s1;
    device bfloat16_t* o = (which == 0) ? qo : ko;
    o[oidx + 0] = bfloat16_t(o0); o[oidx + 1] = bfloat16_t(o1);
    o[oidx + 2] = bfloat16_t(o2); o[oidx + 3] = bfloat16_t(o3);
"""

_QK_INPUTS = ["qt", "kt", "vt", "qi", "ki", "vi", "wq_t", "wk_t", "wq_i", "wk_i", "cosv", "sinv"]
_kernels = {}


def _qkv_kernel(**consts):
    key = ("qkv",) + tuple(sorted(consts.items()))
    k = _kernels.get(key)
    if k is None:
        defs = "".join(f"#define {name} {value}\n" for name, value in key[1:])
        name = "flux_qk_norm_rope_" + "_".join(f"{n}{v}" for n, v in key[1:]).replace(".", "p").replace("-", "m")
        k = mx.fast.metal_kernel(name=name, input_names=_QK_INPUTS, output_names=["qo", "ko", "vo"],
                                 source=_QK_SOURCE, header=_QK_HEADER + defs)
        _kernels[key] = k
    return k


def _qkv_norm_rope(heads, srcs_txt, srcs_img, layout_t, layout_i, n_txt, n_img, norms_t, norms_i, cos, sin, eps):
    """q, k (normed + roped, bf16) and v as [1, heads, n_txt + n_img, 128].
    layout_* = (row stride, q column offset, k column offset, v column offset) of the txt / img sources."""
    L = n_txt + n_img
    # A zero-row source would be bound as a `constant` buffer (and fail to compile); the kernel never
    # reads the txt sources when n_txt == 0 (or the img ones when n_img == 0), so pass the other set.
    if n_txt == 0:
        srcs_txt, layout_t, norms_t = srcs_img, layout_i, norms_i
    elif n_img == 0:
        srcs_img, layout_i, norms_i = srcs_txt, layout_t, norms_t
    kern = _qkv_kernel(NH=heads, LT=L, LTXT=n_txt, STRIDE_T=layout_t[0], STRIDE_I=layout_i[0],
                       OFF_QT=layout_t[1], OFF_KT=layout_t[2], OFF_VT=layout_t[3],
                       OFF_QI=layout_i[1], OFF_KI=layout_i[2], OFF_VI=layout_i[3],
                       EPS=repr(float(eps)) + "f")
    f32 = mx.float32
    inputs = [*srcs_txt, *srcs_img,
              norms_t[0].weight.astype(f32), norms_t[1].weight.astype(f32),
              norms_i[0].weight.astype(f32), norms_i[1].weight.astype(f32), cos, sin]
    shape = (1, heads, L, 128)
    return kern(inputs=inputs, grid=(3 * heads * L * 32, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[shape] * 3, output_dtypes=[_BF16] * 3)


# ---------------------------------------------------------------------------------------------
# 2. Fused matmuls on MLX's steel GEMM.
#
# nn.Linear (no bias) is x @ W.T, which MLX runs with its steel GEMM kernel. Each output element of
# that kernel is one float32 accumulator updated by 8x8 simdgroup multiply-accumulates over K in
# ascending order, 8 at a time; the tile shape only decides which outputs a threadgroup owns and how
# the K slices are staged through threadgroup memory, never the order of the K sum. So any tiling of
# the same GEMMKernel gives the same float32 accumulators, and rounding them to bf16 gives exactly
# x @ W.T. The kernels below are not a re-implementation: they instantiate MLX's own GEMMKernel /
# BlockLoader / BlockMMA templates (steel/gemm/*.h of the installed MLX, read at import) and run the
# loop of MLX's aligned-shape gemm kernel (load A and B tiles, mma, advance), with three changes that
# do not touch the arithmetic of the dot products:
#   - where A comes from: A may be the attention output in its [1, H, L, 128] layout (row l of the
#     [L, H*128] matrix the original builds with transpose+reshape is O[:, :, l, :]); a K slice of 16
#     never crosses a head, so the loader just reads 16 contiguous values of one head. For the single
#     blocks the K range continues into a second matrix (the original concatenates [attn, mlp]).
#   - which rows of W are staged: for the SwiGLU projections a 64-wide output tile is made of 32 rows of
#     the gate half and the 32 matching rows of the up half of W (the original computes the full
#     projection and splits it); each output element is still the dot product of one row of x with
#     one row of W. The text encoder's MLP has separate gate / up weights: same tile, two pointers.
#     For q/k/v projections that share an input (_mm3), each 64-column tile reads its rows from one of
#     the three weights and stores into that weight's own output: three ordinary matmuls, one launch.
#   - what is done with the accumulator: it is rounded to bf16 (as the original's matmul output) and then
#     the original's next elementwise ops are applied with bf16 roundings at the same places:
#       gated residual:  res + gate * y              (bf16 multiply, then bf16 add)
#       SwiGLU:          (x1 * sigmoid(x1)) * x2     (nn.silu = x * sigmoid(x); sigmoid is MLX's
#                                                     Sigmoid functor from unary_ops.h, copied below)
# FMA contraction is disabled so that no multiply-add is fused where MLX rounds in between. Every
# variant was checked bit-for-bit against the original op chain. They are used only when M and N are
# multiples of 64 and K of 16 (the aligned tiles of MLX's kernel need no edge handling); other shapes
# run the original ops.
# ---------------------------------------------------------------------------------------------
_STEEL_FILES = ["defines.h", "utils/type_traits.h", "utils/integral_constant.h", "utils.h",
                "gemm/transforms.h", "gemm/loader.h", "gemm/mma.h", "gemm/params.h", "gemm/gemm.h"]


def _steel_header():
    root = os.path.join(os.path.dirname(mx.__file__), "include", "mlx", "backend", "metal", "kernels", "steel")
    out = ["#include <metal_simdgroup>", "#include <metal_simdgroup_matrix>", "#include <metal_stdlib>"]
    for f in _STEEL_FILES:
        with open(os.path.join(root, f)) as fh:
            src = fh.read()
        # the files include each other by MLX-internal paths; their contents are concatenated in order instead
        src = re.sub(r'^\s*#include.*$', '', src, flags=re.M)
        out.append(re.sub(r'^\s*#pragma once.*$', '', src, flags=re.M))
    return "\n".join(out) + "\nusing namespace mlx::steel;\n" + """
#pragma METAL fp contract(off)
// MLX's Sigmoid (mlx/backend/metal/kernels/unary_ops.h)
struct FSigmoid {
  template <typename T>
  T operator()(T x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
"""


_GEMM_BODY = """
  constexpr int BM = G_BM, BN = G_BN, BK = G_BK, WM = G_WM, WN = G_WN;
  using gemm_kernel = GEMMKernel<bfloat16_t, bfloat16_t, BM, BN, BK, WM, WN, false, true, true, true, float>;
  using loader_a_t = typename gemm_kernel::loader_a_t;
  using loader_b_t = typename gemm_kernel::loader_b_t;
  using mma_t = typename gemm_kernel::mma_t;
  constexpr short PADB = 16 / sizeof(bfloat16_t);
  using loader_bh_t = BlockLoader<bfloat16_t, BN / 2, BK, BK + PADB, 1, WM * WN * 32>;
  uint3 tid = threadgroup_position_in_grid;
  ushort sgid = simdgroup_index_in_threadgroup;
  ushort slid = thread_index_in_simdgroup;
  threadgroup bfloat16_t As[gemm_kernel::tgp_mem_size_a];
  threadgroup bfloat16_t Bs[gemm_kernel::tgp_mem_size_b];
  const int c_row = tid.y * BM;
  const int c_col = tid.x * BN;
  thread mma_t mma_op(sgid, slid);

#if G_A_MODE == 0
  thread loader_a_t loader_a(A + size_t(c_row) * G_K, G_K, As, sgid, slid);
#else
  // head-major attention output: element (row l, col h*128 + d) is O[h, ROFF + l, d]
  thread loader_a_t loader_a(A + size_t(G_ROFF + c_row) * 128, 128, As, sgid, slid);
#if G_KA < G_K
  thread loader_a_t loader_a2(A2 + size_t(c_row) * (G_K - G_KA), G_K - G_KA, As, sgid, slid);
#endif
#endif

#if G_B_MODE == 0
  thread loader_b_t loader_b(B + size_t(G_WOFF + c_col) * G_K, G_K, Bs, sgid, slid);
#elif G_B_MODE == 2
  // three weights side by side ([W1; W2; W3] without building it): a 64-column tile lies in one of them
  // and is stored to that weight's own output (D, D2, D3 of widths N1, N2, N - N1 - N2)
  const bool in1 = c_col < G_N1, in2 = !in1 && c_col < G_N1 + G_N2;
  const int wcol = in1 ? c_col : (in2 ? c_col - G_N1 : c_col - G_N1 - G_N2);
  const device bfloat16_t* Bsel = in1 ? B : (in2 ? B2 : B3);
  device bfloat16_t* Dsel = in1 ? D : (in2 ? D2 : D3);
  const int ldd = in1 ? G_N1 : (in2 ? G_N2 : G_N - G_N1 - G_N2);
  thread loader_b_t loader_b(Bsel + size_t(wcol) * G_K, G_K, Bs, sgid, slid);
#elif G_B_MODE == 3
  // SwiGLU with separate gate (B) and up (B2) weights: tile = 32 gate rows + the matching 32 up rows
  thread loader_bh_t loader_b(B + size_t(c_col / 2) * G_K, G_K, Bs, sgid, slid);
  thread loader_bh_t loader_b2(B2 + size_t(c_col / 2) * G_K, G_K, Bs + (BN / 2) * (BK + PADB), sgid, slid);
#else
  thread loader_bh_t loader_b(B + size_t(G_WOFF + c_col / 2) * G_K, G_K, Bs, sgid, slid);
  thread loader_bh_t loader_b2(B + size_t(G_WOFF + G_HALF + c_col / 2) * G_K, G_K, Bs + (BN / 2) * (BK + PADB), sgid, slid);
#endif

  for (int k = 0; k < G_K / BK; k++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if G_A_MODE == 0
    loader_a.load_unsafe();
#elif G_KA < G_K
    if (k < G_KA / BK) {
      loader_a.load_unsafe();
    } else {
      loader_a2.load_unsafe();
    }
#else
    loader_a.load_unsafe();
#endif
    loader_b.load_unsafe();
#if G_B_MODE == 1 || G_B_MODE == 3
    loader_b2.load_unsafe();
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(As, Bs);
#if G_A_MODE == 0
    loader_a.next();
#else
#if G_KA < G_K
    if (k < G_KA / BK) {
#endif
      loader_a.next();
      if (((k + 1) % (128 / BK)) == 0) loader_a.src += size_t(G_LO) * 128 - 128;   // next head
#if G_KA < G_K
    } else {
      loader_a2.next();
    }
#endif
#endif
    loader_b.next();
#if G_B_MODE == 1 || G_B_MODE == 3
    loader_b2.next();
#endif
  }
  threadgroup_barrier(mem_flags::mem_none);

  constexpr short TM = BM / (8 * WM), TN = BN / (8 * WN);
  const int r0 = c_row + mma_op.sm;
#if G_EPI == 0 && G_B_MODE == 2
  mma_op.store_result(Dsel + size_t(c_row) * ldd + wcol, ldd);
#elif G_EPI == 0
  mma_op.store_result(D + size_t(c_row) * G_N + c_col, G_N);
#elif G_EPI == 1
  // gated residual: D = res + gate * bf16(acc)
  const int col0 = c_col + mma_op.sn;
  for (short i = 0; i < TM; i++) {
    for (short j = 0; j < TN; j++) {
      thread auto& acc = mma_op.Ctile.frag_at(i, j);
      const size_t r = size_t(r0 + i * 8 * WM);
      const int c = col0 + j * 8 * WN;
      for (short e = 0; e < 2; e++) {
        bfloat16_t y = static_cast<bfloat16_t>(acc[e]);
        bfloat16_t g = gate[c + e] * y;
        D[r * G_N + c + e] = res[r * G_N + c + e] + g;
      }
    }
  }
#else
  // SwiGLU: tile columns [0, BN/2) are gate-half outputs, [BN/2, BN) the matching up-half outputs
  const int col0 = c_col / 2 + mma_op.sn;
  for (short i = 0; i < TM; i++) {
    for (short j = 0; j < TN / 2; j++) {
      thread auto& a1 = mma_op.Ctile.frag_at(i, j);
      thread auto& a2 = mma_op.Ctile.frag_at(i, j + TN / 2);
      const size_t r = size_t(r0 + i * 8 * WM);
      const int c = col0 + j * 8 * WN;
      for (short e = 0; e < 2; e++) {
        bfloat16_t x1 = static_cast<bfloat16_t>(a1[e]);
        bfloat16_t x2 = static_cast<bfloat16_t>(a2[e]);
        bfloat16_t s = x1 * FSigmoid()(x1);
        D[r * G_NOUT + c + e] = s * x2;
      }
    }
  }
#endif
"""

_TILE = dict(BM=64, BN=64, BK=16, WM=2, WN=2)


def _gemm_launch(consts, names, arrays, M, n_out, n_tiles_cols, out_widths=None):
    c = dict(_TILE, **consts)
    out_widths = out_widths or [n_out]
    out_names = ["D", "D2", "D3"][:len(out_widths)]
    key = ("gemm",) + tuple(sorted(c.items())) + tuple(names) + tuple(out_names)
    k = _kernels.get(key)
    if k is None:
        if "steel" not in _kernels:
            _kernels["steel"] = _steel_header()
        defs = "".join(f"#define G_{n} {v}\n" for n, v in sorted(c.items()))
        name = "flux_steel_" + "_".join(f"{n}{v}" for n, v in sorted(c.items())) + "_" + "_".join(names + out_names)
        k = mx.fast.metal_kernel(name=name, input_names=names, output_names=out_names, source=_GEMM_BODY,
                                 header=defs + _kernels["steel"], ensure_row_contiguous=True)
        _kernels[key] = k
    nthr = _TILE["WM"] * _TILE["WN"] * 32
    outs = k(inputs=arrays, grid=(n_tiles_cols * nthr, M // _TILE["BM"], 1), threadgroup=(nthr, 1, 1),
             output_shapes=[(M, w) for w in out_widths], output_dtypes=[_BF16] * len(out_widths))
    return outs[0] if len(out_widths) == 1 else outs


def _consts(**kw):
    c = dict(A_MODE=0, B_MODE=0, EPI=0, WOFF=0, HALF=0, ROFF=0, LO=0)
    c.update(kw)
    c.setdefault("KA", c["K"])
    c.setdefault("NOUT", c["N"])
    return c


def _mm(x2d, w, woff, n):
    """(x2d @ w[woff:woff+n].T) as bf16."""
    M, K = x2d.shape
    return _gemm_launch(_consts(K=K, N=n, WOFF=woff), ["A", "B"], [x2d, w], M, n, n // _TILE["BN"])


def _mm_swiglu(x2d, w, woff, half):
    """Flux2SwiGLU of (x2d @ w[woff:woff+2*half].T): silu(first half) * second half."""
    M, K = x2d.shape
    return _gemm_launch(_consts(K=K, N=2 * half, NOUT=half, WOFF=woff, HALF=half, B_MODE=1, EPI=2),
                        ["A", "B"], [x2d, w], M, half, 2 * half // _TILE["BN"])


def _mm3(x2d, w1, w2, w3):
    """(x2d @ w1.T, x2d @ w2.T, x2d @ w3.T) as bf16, in one launch."""
    M, K = x2d.shape
    n1, n2, n3 = w1.shape[0], w2.shape[0], w3.shape[0]
    N = n1 + n2 + n3
    return _gemm_launch(_consts(K=K, N=N, N1=n1, N2=n2, B_MODE=2), ["A", "B", "B2", "B3"], [x2d, w1, w2, w3],
                        M, None, N // _TILE["BN"], out_widths=[n1, n2, n3])


def _mm_swiglu2(x2d, w_gate, w_up):
    """silu(x2d @ w_gate.T) * (x2d @ w_up.T), as Qwen3VLMLP computes it before down_proj."""
    M, K = x2d.shape
    half = w_gate.shape[0]
    return _gemm_launch(_consts(K=K, N=2 * half, NOUT=half, HALF=half, B_MODE=3, EPI=2),
                        ["A", "B", "B2"], [x2d, w_gate, w_up], M, half, 2 * half // _TILE["BN"])


def _mm_gated(x2d, w, gate, res2d):
    """res + gate * (x2d @ w.T)."""
    M, K = x2d.shape
    N = w.shape[0]
    return _gemm_launch(_consts(K=K, N=N, EPI=1), ["A", "B", "gate", "res"], [x2d, w, gate, res2d],
                        M, N, N // _TILE["BN"])


def _mm_heads_gated(o, roff, M, a2, w, gate, res2d):
    """res + gate * (A @ w.T) with A = [rows roff..roff+M of o (1, H, LO, 128) as (L, H*128) | a2]."""
    _, H, LO, _ = o.shape
    N, K = w.shape
    names, arrays = ["A"], [o]
    if a2 is not None:
        names.append("A2"); arrays.append(a2)
    names += ["B", "gate", "res"]; arrays += [w, gate, res2d]
    return _gemm_launch(_consts(K=K, N=N, KA=H * 128, A_MODE=1, EPI=1, ROFF=roff, LO=LO), names, arrays,
                        M, N, N // _TILE["BN"])


_SPLITK_MAX_MN = 1 << 18


def _tiles(*rows, n=None):
    """Whether the fused GEMMs may replace the original matmuls for these row counts.
    They need whole 64-row tiles (and at least one). And the original matmul must itself run MLX's
    regular steel GEMM: for small outputs MLX switches to a split-K kernel, which adds partial sums over
    K slices and so rounds differently. On this MLX that happens only when M * N <= 2**18 (observed:
    and K >= max(M, N); work/splitk.py maps it), so the fused path requires M * N > 2**18 for the
    smallest N among the original matmuls it replaces; otherwise the original ops run."""
    return all(r > 0 and r % _TILE["BM"] == 0 and r * n > _SPLITK_MAX_MN for r in rows)


# ---------------------------------------------------------------------------------------------
# Transformer forward (Flux2Transformer.__call__ with guidance=None, kv_cache=None)
# ---------------------------------------------------------------------------------------------

def _sdpa(q, k, v):
    # AttentionUtils.compute_attention, before its transpose/reshape
    scale = 1 / mx.sqrt(q.shape[-1])
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=None)


def _heads_to_rows(h, heads, head_dim):
    # AttentionUtils.compute_attention's transpose/reshape: [1, H, L, D] -> [1, L, H*D]
    return mx.reshape(mx.transpose(h, (0, 2, 1, 3)), (1, -1, heads * head_dim))


def _double_block(block, hidden_states, encoder_hidden_states, mod_img, mod_txt, cos, sin):
    # Flux2TransformerBlock.__call__ with Flux2Attention / Flux2FeedForward inlined
    (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = mod_img
    (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = mod_txt

    norm_hidden_states = block.norm1(hidden_states)
    norm_hidden_states = (1 + scale_msa) * norm_hidden_states + shift_msa
    norm_encoder_hidden_states = block.norm1_context(encoder_hidden_states)
    norm_encoder_hidden_states = (1 + c_scale_msa) * norm_encoder_hidden_states + c_shift_msa

    attn = block.attn
    n_img = norm_hidden_states.shape[1]
    n_txt = norm_encoder_hidden_states.shape[1]
    D = hidden_states.shape[2]
    fused = _tiles(n_img, n_txt, n=min(D, attn.heads * attn.dim_head))
    # the six projections of AttentionUtils.process_qkv; the kernel then does the per-head
    # reshape/transpose, the float32 RMSNorms, the txt|img concatenation and the RoPE
    if fused:
        # each stream's q, k, v matmuls in one launch (same three x @ W.T, see _mm3)
        qi, ki, vi = _mm3(norm_hidden_states.reshape(n_img, D), attn.to_q.weight, attn.to_k.weight, attn.to_v.weight)
        qt, kt, vt = _mm3(norm_encoder_hidden_states.reshape(n_txt, D), attn.add_q_proj.weight,
                          attn.add_k_proj.weight, attn.add_v_proj.weight)
    else:
        qi = attn.to_q(norm_hidden_states)
        ki = attn.to_k(norm_hidden_states)
        vi = attn.to_v(norm_hidden_states)
        qt = attn.add_q_proj(norm_encoder_hidden_states)
        kt = attn.add_k_proj(norm_encoder_hidden_states)
        vt = attn.add_v_proj(norm_encoder_hidden_states)
    inner = attn.heads * attn.dim_head
    q, k, v = _qkv_norm_rope(
        attn.heads, (qt, kt, vt), (qi, ki, vi), (inner, 0, 0, 0), (inner, 0, 0, 0), n_txt, n_img,
        (attn.norm_added_q, attn.norm_added_k), (attn.norm_q, attn.norm_k), cos, sin, attn.norm_q.eps)
    o = _sdpa(q, k, v)

    if fused:
        # encoder_hidden_states + c_gate_msa * to_add_out(o[txt rows]); hidden_states + gate_msa * to_out(o[img rows])
        encoder_hidden_states = _mm_heads_gated(o, 0, n_txt, None, attn.to_add_out.weight, c_gate_msa.reshape(D),
                                                encoder_hidden_states.reshape(n_txt, D)).reshape(1, n_txt, D)
        hidden_states = _mm_heads_gated(o, n_txt, n_img, None, attn.to_out.weight, gate_msa.reshape(D),
                                        hidden_states.reshape(n_img, D)).reshape(1, n_img, D)
    else:
        h = _heads_to_rows(o, attn.heads, attn.dim_head)
        encoder_attn_output = attn.to_add_out(h[:, :n_txt])
        attn_output = attn.to_out(h[:, n_txt:])
        hidden_states = hidden_states + gate_msa * attn_output
        encoder_hidden_states = encoder_hidden_states + c_gate_msa * encoder_attn_output

    norm_hidden_states = block.norm2(hidden_states)
    norm_hidden_states = (1 + scale_mlp) * norm_hidden_states + shift_mlp
    norm_encoder_hidden_states = block.norm2_context(encoder_hidden_states)
    norm_encoder_hidden_states = (1 + c_scale_mlp) * norm_encoder_hidden_states + c_shift_mlp
    if fused:
        # hidden_states + gate_mlp * ff(norm_hidden_states), ff = linear_out(silu(x1) * x2), [x1|x2] = linear_in(x)
        for ff, x, n, g, name in ((block.ff, norm_hidden_states, n_img, gate_mlp, "img"),
                                  (block.ff_context, norm_encoder_hidden_states, n_txt, c_gate_mlp, "txt")):
            w_in = ff.linear_in.weight
            act = _mm_swiglu(x.reshape(n, D), w_in, 0, w_in.shape[0] // 2)
            res = hidden_states if name == "img" else encoder_hidden_states
            out = _mm_gated(act, ff.linear_out.weight, g.reshape(D), res.reshape(n, D)).reshape(1, n, D)
            if name == "img":
                hidden_states = out
            else:
                encoder_hidden_states = out
    else:
        hidden_states = hidden_states + gate_mlp * block.ff(norm_hidden_states)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * block.ff_context(norm_encoder_hidden_states)
    return encoder_hidden_states, hidden_states


def _single_block(block, hidden_states, mod, cos, sin, n_txt, keep=0):
    """Flux2SingleTransformerBlock.__call__ with Flux2ParallelSelfAttention inlined.
    keep > 0 (last block only): return only rows keep.. of the output. The transformer discards the
    text rows after the last block, and every op of the block after the q/k/v projection is per row
    (row l of the attention output only uses query l, with all keys / values; the MLP and the output
    projection are row-wise matmuls), so the dropped rows' q, attention, MLP and output projection are
    simply not computed; k and v are still computed for all rows. The kept rows get the same ops as before."""
    mod_shift, mod_scale, mod_gate = mod
    norm_hidden_states = block.norm(hidden_states)
    norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift

    attn = block.attn
    inner = attn.inner_dim
    L, D = hidden_states.shape[1], hidden_states.shape[2]
    w = attn.to_qkv_mlp_proj.weight
    if _tiles(L, n=D) and (keep == 0 or _tiles(L - keep, n=D)):
        x = norm_hidden_states.reshape(L, D)
        qkv = _mm(x, w, 0, 3 * inner)                                   # proj[:, :3*inner]
        x_kept = x[keep:] if keep else x
        mlp_act = _mm_swiglu(x_kept, w, 3 * inner, attn.mlp_hidden_dim)  # mlp_act(proj[:, 3*inner:])
        layout = (3 * inner, 0, inner, 2 * inner)
        q, k, v = _qkv_norm_rope(attn.heads, (qkv,) * 3, (qkv,) * 3, layout, layout, 0, L,
                                 (attn.norm_q, attn.norm_k), (attn.norm_q, attn.norm_k), cos, sin, attn.norm_q.eps)
        if keep:
            q = q[:, :, keep:]
        o = _sdpa(q, k, v)
        # hidden_states + mod_gate * to_out(concatenate([attention, mlp_act]))
        out = _mm_heads_gated(o, 0, L - keep, mlp_act, attn.to_out.weight, mod_gate.reshape(D),
                              hidden_states.reshape(L, D)[keep:])
        return out.reshape(1, L - keep, D)
    if keep:
        return _single_block(block, hidden_states, mod, cos, sin, n_txt)[:, keep:]

    proj = attn.to_qkv_mlp_proj(norm_hidden_states)
    layout = (proj.shape[2], 0, inner, 2 * inner)
    q, k, v = _qkv_norm_rope(attn.heads, (proj,) * 3, (proj,) * 3, layout, layout, 0, L,
                             (attn.norm_q, attn.norm_k), (attn.norm_q, attn.norm_k), cos, sin, attn.norm_q.eps)
    h = _heads_to_rows(_sdpa(q, k, v), attn.heads, attn.dim_head)
    _, mlp_hidden = mx.split(proj, [inner * 3], axis=-1)
    mlp_hidden = attn.mlp_act(mlp_hidden)
    h = mx.concatenate([h, mlp_hidden], axis=-1)
    attn_output = attn.to_out(h)
    return hidden_states + mod_gate * attn_output


def _transformer(tr, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids):
    # encoder_hidden_states arrives as tr.context_embedder(prompt_embeds): it does not depend on the
    # step, so generate computes it once per call (the same matmul on the same input).
    if timestep.ndim == 0:
        timestep = mx.full((hidden_states.shape[0],), timestep, dtype=hidden_states.dtype)
    timestep = timestep.astype(hidden_states.dtype)
    timestep_scale = mx.where(mx.max(timestep) <= 1.0, 1000.0, 1.0).astype(hidden_states.dtype)
    timestep = timestep * timestep_scale
    temb = tr.time_guidance_embed(timestep, None)
    temb = temb.astype(ModelConfig.precision)

    hidden_states = tr.x_embedder(hidden_states)
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    image_rotary_emb = tr.pos_embed(img_ids)
    text_rotary_emb = tr.pos_embed(txt_ids)
    cos = mx.concatenate([text_rotary_emb[0], image_rotary_emb[0]], axis=0)
    sin = mx.concatenate([text_rotary_emb[1], image_rotary_emb[1]], axis=0)

    mod_img = tr.double_stream_modulation_img(temb)
    mod_txt = tr.double_stream_modulation_txt(temb)
    for block in tr.transformer_blocks:
        encoder_hidden_states, hidden_states = _double_block(
            block, hidden_states, encoder_hidden_states, mod_img, mod_txt, cos, sin)

    hidden_states = mx.concatenate([encoder_hidden_states, hidden_states], axis=1)
    mod_single = tr.single_stream_modulation(temb)[0]
    n_txt = encoder_hidden_states.shape[1]
    blocks = tr.single_transformer_blocks
    for i, block in enumerate(blocks):
        # the last block returns only the image rows: the original's hidden_states[:, n_txt:, ...]
        hidden_states = _single_block(block, hidden_states, mod_single, cos, sin, n_txt,
                                      keep=n_txt if i == len(blocks) - 1 else 0)
    if not blocks:
        hidden_states = hidden_states[:, n_txt:, ...]
    hidden_states = tr.norm_out(hidden_states, temb)
    return tr.proj_out(hidden_states)


# ---------------------------------------------------------------------------------------------
# 4. VAE decode: VAEBlockDecoder.decode(strips=True) (the model's decode_mode is LOW_MEMORY), op for op.
# The original calls mx.eval after every row strip, every partial GroupNorm sum and every layer
# (~360 GPU round trips at 1024x1024). mx.eval only decides when the lazy graph runs, not what it
# computes, so here the same ops (same strips, same halo rows, same float32 partial sums in the same
# order) are submitted once per layer (mx.async_eval), which keeps memory bounded but runs each layer's
# kernels back to back. Each layer is also mx.compile'd (see _vae_fns), which fuses its remaining
# elementwise chains into fewer kernels; the custom kernels below replace the GroupNorm statistics, the
# GroupNorm apply + SiLU + padding, the upsampler copies and the bias/residual adds + concatenation.
# ---------------------------------------------------------------------------------------------
_STRIP = 128            # VAEBlockDecoder.STRIP_ROWS
_ATTN_CHUNK = 4096      # VAEBlockDecoder.ATTENTION_CHUNK


def _padded_rows(source, r0, r1, height):
    # the original's conv input for output rows r0..r1: source rows r0-1..r1+1 (clipped), zero padded
    a, b = max(r0 - 1, 0), min(r1 + 1, height)
    return mx.pad(source(a, b), ((0, 0), (1 if r0 == 0 else 0, 1 if r1 == height else 0), (1, 1), (0, 0)))


# GroupNorm statistics kernel. The original computes, per strip of _STRIP rows,
#   rows.astype(f32).reshape(1, N, G, CPG).sum(axis=(1, 3))            (pass 1)
#   ((rows - mean) ** 2 as diff*diff).sum(axis=(1, 3))                 (pass 2)
# MLX runs that reduction as a row reduce over the contiguous CPG values with the N axis looped, one
# simdgroup per output: lane l walks rows r = l, l+32, l+64, ... and adds that row's CPG values one by one
# into a float32 accumulator (thread_reduce), then the 32 lanes are combined with simd_sum. The kernel
# below performs exactly those float32 additions in exactly that order, but reads bf16 straight from x
# (the float32 copy, the subtraction and the square are the same IEEE ops, with FMA contraction off so
# d*d is rounded before it is added, as in the separate multiply and sum kernels). For N < 32 MLX picks a
# different (small) reduce, so _group_stats only uses this kernel when every strip has >= 32 rows;
# this was checked bit-for-bit for N from 32 up to 524288 and C = 128/256/512 (work/gstats_t*.py).
# The per-strip results are still added up strip by strip in the original's order, in Python.
_GSTATS_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint g = threadgroup_position_in_grid.y;
    uint s = threadgroup_position_in_grid.z;
    uint row0 = s * S_ROWS;
    uint rows = min((uint)S_ROWS, (uint)S_H - row0);
    uint N = rows * S_W;
    const device bfloat16_t* base = x + (size_t)row0 * S_W * S_C + g * S_CPG;
#if S_PASS == 2
    float m = mean[g];
#endif
    float total = 0.0f;
    for (uint r = lane; r < N; r += 32) {
        const device bfloat16_t* p = base + (size_t)r * S_C;
        for (int j = 0; j < S_CPG; j++) {
#if S_PASS == 1
            float v = float(p[j]);
#else
            float d = float(p[j]) - m;
            float v = d * d;
#endif
            total = v + total;
        }
    }
    total = simd_sum(total);
    if (lane == 0) out[s * S_G + g] = total;
"""
_gstats_kernels = {}


def _strip_sums(x, groups, pass_, mean=None):
    _, height, width, channels = x.shape
    n_strips = (height + _STRIP - 1) // _STRIP
    consts = dict(S_ROWS=_STRIP, S_H=height, S_W=width, S_C=channels, S_CPG=channels // groups, S_G=groups,
                  S_PASS=pass_)
    key = tuple(sorted(consts.items()))
    kernel = _gstats_kernels.get(key)
    if kernel is None:
        defines = "".join(f"#define {n} {v}\n" for n, v in key)
        kernel = mx.fast.metal_kernel(
            name="gstats_" + "_".join(f"{n}{v}" for n, v in key),
            input_names=["x"] + (["mean"] if pass_ == 2 else []), output_names=["out"],
            source=_GSTATS_SOURCE, header="#pragma METAL fp contract(off)\n" + defines,
            ensure_row_contiguous=True)
        _gstats_kernels[key] = kernel
    inputs = [x] + ([mean.reshape(groups)] if pass_ == 2 else [])
    return kernel(inputs=inputs, grid=(32, groups, n_strips), threadgroup=(32, 1, 1),
                  output_shapes=[(n_strips, groups)], output_dtypes=[mx.float32])[0]


def _group_stats(x, norm):
    batch, height, width, channels = x.shape
    groups = norm.num_groups
    count = x.size // (batch * groups)
    last_strip_rows = height - (height - 1) // _STRIP * _STRIP
    if batch == 1 and x.dtype == mx.bfloat16 and channels % groups == 0 and last_strip_rows * width >= 32:
        sums = _strip_sums(x, groups, 1)
        total = mx.zeros((batch, groups), dtype=mx.float32)
        for i in range(sums.shape[0]):          # same strip-by-strip float32 accumulation as below
            total = total + sums[i][None]
        mean = total / count
        sums = _strip_sums(x, groups, 2, mean)
        squares = mx.zeros((batch, groups), dtype=mx.float32)
        for i in range(sums.shape[0]):
            squares = squares + sums[i][None]
        return mean, mx.rsqrt(squares / count + norm.eps)

    def strips():
        for r0 in range(0, height, _STRIP):
            rows = x[:, r0:r0 + _STRIP].astype(mx.float32)
            yield rows.reshape(batch, -1, groups, channels // groups)

    total = mx.zeros((batch, groups), dtype=mx.float32)
    for rows in strips():
        total = total + rows.sum(axis=(1, 3))
    mean = total / count
    squares = mx.zeros((batch, groups), dtype=mx.float32)
    for rows in strips():
        diff = rows - mean[:, None, :, None]
        squares = squares + (diff * diff).sum(axis=(1, 3))
    return mean, mx.rsqrt(squares / count + norm.eps)


def _stats_norm_silu(rows, norm, mean, inv_std):
    batch, height, width, channels = rows.shape
    groups = norm.num_groups
    x = rows.astype(mx.float32).reshape(batch, height, width, groups, channels // groups)
    x = (x - mean[:, None, None, :, None]) * inv_std[:, None, None, :, None]
    x = x.reshape(batch, height, width, channels) * norm.weight + norm.bias
    return nn.silu(x.astype(ModelConfig.precision))


def _joined(parts):
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


# Strip outputs: the original computes, per strip, conv2d(...) + conv.bias (+ residual) and then
# concatenates the strips along the rows. The kernel below does the same bf16 adds, in the same order
# ((conv + bias) rounded to bf16, then + residual rounded to bf16), and writes each result straight to
# its row of the joined output, which is what the concatenation would have copied it to.
_BIAS_JOIN_SOURCE = """
    uint idx = thread_position_in_grid.x;            // 4 consecutive channels of one pixel
    const uint per_row = N_W * N_C / 4;
    uint row = idx / per_row;
    if (row >= N_H) return;
    uint rem = idx - row * per_row;
    uint s = row / N_STRIP;
    size_t off = (size_t)(row - s * N_STRIP) * N_W * N_C + rem * 4;
    const device bfloat16_t* cp = c0;
#if N_RES
    const device bfloat16_t* rp = r0;
#endif
    switch (s) {
SWITCH_CASES
    }
    uint ch = (rem * 4) % N_C;
    size_t o = (size_t)row * N_W * N_C + rem * 4;
    for (int k = 0; k < 4; k++) {
        bfloat16_t y = cp[off + k] + bias[ch + k];
#if N_RES
        y = y + rp[off + k];
#endif
        out[o + k] = y;
    }
"""
_bias_join_kernels = {}


def _bias_join(triples):
    """joined([conv + bias (+ residual) for each strip]); triples = [(conv output, bias, residual or None)]."""
    raws = [t[0] for t in triples]
    bias = triples[0][1]
    residuals = [t[2] for t in triples]
    has_res = residuals[0] is not None
    _, rows0, width, channels = raws[0].shape
    height = sum(r.shape[1] for r in raws)
    ok = (len(raws) >= 2 and channels % 4 == 0 and bias.dtype == _BF16 and bias.shape == (channels,)
          and all(t[1] is bias for t in triples) and all((r is None) != has_res for r in residuals)
          and all(r.dtype == _BF16 and r.shape[0] == 1 and r.shape[2:] == (width, channels) for r in raws)
          and all(r.shape[1] == _STRIP for r in raws[:-1])
          and (not has_res or all(r.dtype == _BF16 and r.shape == c.shape for r, c in zip(residuals, raws))))
    if not ok:
        parts = [c + b if r is None else c + b + r for c, b, r in triples]
        return _joined(parts)
    n = len(raws)
    key = (n, has_res, height, width, channels, _STRIP)
    kernel = _bias_join_kernels.get(key)
    if kernel is None:
        cases = "\n".join(f"        case {s}: cp = c{s};" + (f" rp = r{s};" if has_res else "") + " break;"
                          for s in range(n))
        defines = (f"#define N_STRIP {_STRIP}\n#define N_H {height}\n#define N_W {width}\n#define N_C {channels}\n"
                   f"#define N_RES {int(has_res)}\n")
        names = [f"c{s}" for s in range(n)] + ["bias"] + ([f"r{s}" for s in range(n)] if has_res else [])
        kernel = mx.fast.metal_kernel(
            name="bias_join_%d_%d_%d_%d_%d_%d" % key, input_names=names, output_names=["out"],
            source=_BIAS_JOIN_SOURCE.replace("SWITCH_CASES", cases), header=defines, ensure_row_contiguous=True)
        _bias_join_kernels[key] = kernel
    inputs = raws + [bias] + (residuals if has_res else [])
    total = height * width * channels // 4
    return kernel(inputs=inputs, grid=(total, 1, 1), threadgroup=(256, 1, 1),
                  output_shapes=[(1, height, width, channels)], output_dtypes=[_BF16])[0]


# GroupNorm apply + SiLU + the conv's zero padding, for every strip of a layer in one launch.
# Output = all padded strips stacked along rows, each _STRIP + 2 rows tall (the last one may use fewer);
# padded strip s, row i, col j holds source pixel (s*_STRIP + i - 1, j - 1), or 0 outside the image.
# Per element it performs the original's ops in the original's dtypes and order (see _stats_norm_silu):
#   f32: t = (float(x) - mean[g]) * inv_std[g];  t = t * float(weight[c]);  t = t + float(bias[c])
#   bf16: h = bf16(t);  silu(h) = h * sigmoid(h), sigmoid written exactly as MLX's Sigmoid op
#   (unary_ops.h) on bfloat16_t values, so each step rounds to bf16 as MLX's kernels do.
# FMA contraction is off, so every multiply and add rounds separately, as in MLX's separate/fused
# elementwise kernels. Zero padding is what mx.pad writes. Checked bit-for-bit against the uncompiled and
# compiled original ops on many shapes and value ranges (work/nsilu.py).
_NSILU_SOURCE = """
    uint c4 = thread_position_in_grid.x;            // 4 channels per thread
    uint j = thread_position_in_grid.y;             // padded column 0 .. W+1
    uint prow = thread_position_in_grid.z;          // padded row, all strips stacked
    uint s = prow / (N_STRIP + 2);
    uint i = prow - s * (N_STRIP + 2);
    int src_row = int(s * N_STRIP + i) - 1;
    int src_col = int(j) - 1;
    bool inside = src_row >= 0 && src_row < N_H && src_col >= 0 && src_col < N_W;
    size_t o = ((size_t)prow * (N_W + 2) + j) * N_C + c4 * 4;
    if (!inside) {
        for (int k = 0; k < 4; k++) out[o + k] = bfloat16_t(0.0f);
        return;
    }
    size_t xi = ((size_t)src_row * N_W + src_col) * N_C + c4 * 4;
    for (int k = 0; k < 4; k++) {
        uint c = c4 * 4 + k;
        uint g = c / N_CPG;
        float t = float(x[xi + k]) - mean[g];
        t = t * inv[g];
        t = t * float(w[c]);
        t = t + float(b[c]);
        bfloat16_t h = bfloat16_t(t);
        bfloat16_t y = 1 / (1 + metal::precise::exp(metal::abs(h)));
        bfloat16_t sg = (h < 0) ? y : 1 - y;
        out[o + k] = h * sg;
    }
"""
_nsilu_kernels = {}


def _fused_padded_strips(x, norm, mean, inv_std):
    _, height, width, channels = x.shape
    n_strips = (height + _STRIP - 1) // _STRIP
    total_rows = n_strips * (_STRIP + 2)
    key = (height, width, channels, norm.num_groups, _STRIP)
    kernel = _nsilu_kernels.get(key)
    if kernel is None:
        defines = (f"#define N_STRIP {_STRIP}\n#define N_H {height}\n#define N_W {width}\n#define N_C {channels}\n"
                   f"#define N_CPG {channels // norm.num_groups}\n")
        kernel = mx.fast.metal_kernel(
            name="nsilu_%d_%d_%d_%d_%d" % key, input_names=["x", "mean", "inv", "w", "b"], output_names=["out"],
            source=_NSILU_SOURCE, header="#pragma METAL fp contract(off)\n" + defines, ensure_row_contiguous=True)
        _nsilu_kernels[key] = kernel
    out = kernel(inputs=[x, mean.reshape(-1), inv_std.reshape(-1), norm.weight, norm.bias],
                 grid=(channels // 4, width + 2, total_rows), threadgroup=(min(channels // 4, 32), 8, 1),
                 output_shapes=[(1, total_rows, width + 2, channels)], output_dtypes=[mx.bfloat16])[0]
    # strip s covers output rows r0..r1 and needs padded rows r0-1..r1+1: (r1 - r0) + 2 rows
    return [out[:, s * (_STRIP + 2): s * (_STRIP + 2) + min(_STRIP, height - s * _STRIP) + 2]
            for s in range(n_strips)]


def _map_rows(x, norm, conv_rows):
    height = x.shape[1]
    mean, inv_std = _group_stats(x, norm)
    starts = range(0, height, _STRIP)
    if (x.shape[0] == 1 and x.dtype == mx.bfloat16 and x.shape[3] % 4 == 0 and x.shape[3] % norm.num_groups == 0
            and norm.weight.dtype == mx.bfloat16 and norm.bias.dtype == mx.bfloat16
            and ModelConfig.precision == mx.bfloat16):
        padded = _fused_padded_strips(x, norm, mean, inv_std)
    else:
        source = lambda a, b: _stats_norm_silu(x[:, a:b], norm, mean, inv_std)  # noqa: E731
        padded = [_padded_rows(source, r0, min(r0 + _STRIP, height), height) for r0 in starts]
    return _bias_join([conv_rows(p, r0, min(r0 + _STRIP, height)) for p, r0 in zip(padded, starts)])


def _resnet_fns(block):
    # VAEBlockDecoder._resnet: two _map_rows (norm1 -> conv1, then norm2 -> conv2 + residual)
    def first(x):
        return _map_rows(x, block.norm1, lambda p, r0, r1: (mx.conv2d(p, block.conv1.weight), block.conv1.bias, None))

    def second(h, x):
        def conv2_with_residual(padded, r0, r1):
            residual = x[:, r0:r1]
            if block.conv_shortcut is not None:
                residual = nn.Conv2d.__call__(block.conv_shortcut, residual)
            return mx.conv2d(padded, block.conv2.weight), block.conv2.bias, residual

        return _map_rows(h, block.norm2, conv2_with_residual)

    return mx.compile(first), mx.compile(second)


def _upsample_fn(block):
    # VAEBlockDecoder._upsample
    def upsample(x):
        batch, low_height, low_width, channels = x.shape
        height = 2 * low_height

        def nearest_rows(a, b):
            ia, ib = a // 2, (b + 1) // 2
            rows = mx.broadcast_to(x[:, ia:ib, None, :, None, :], (batch, ib - ia, 2, low_width, 2, channels))
            rows = rows.reshape(batch, 2 * (ib - ia), 2 * low_width, channels)
            return rows[:, a - 2 * ia:b - 2 * ia]

        starts = range(0, height, _STRIP)
        if batch == 1 and channels % 4 == 0:
            padded = _nearest_padded_strips(x)
        else:
            padded = [_padded_rows(nearest_rows, r0, min(r0 + _STRIP, height), height) for r0 in starts]
        return _bias_join([(mx.conv2d(p, block.conv.weight), block.conv.bias, None) for p in padded])

    return mx.compile(upsample)


# The upsampler's conv inputs (2x nearest-neighbour rows of x, zero padded), all strips in one copy
# kernel. Same stacked layout as _fused_padded_strips: padded strip s, row i, col j holds the
# upsampled pixel (s*_STRIP + i - 1, j - 1), i.e. x[(s*_STRIP + i - 1) // 2, (j - 1) // 2], or 0 outside.
# It only moves bf16 values (no arithmetic), so it equals the broadcast/reshape/slice/pad copies.
_NEAREST_SOURCE = """
    uint c4 = thread_position_in_grid.x;
    uint j = thread_position_in_grid.y;
    uint prow = thread_position_in_grid.z;
    uint s = prow / (N_STRIP + 2);
    uint i = prow - s * (N_STRIP + 2);
    int row = int(s * N_STRIP + i) - 1;
    int col = int(j) - 1;
    size_t o = ((size_t)prow * (2 * N_W + 2) + j) * N_C + c4 * 4;
    if (row < 0 || row >= 2 * N_H || col < 0 || col >= 2 * N_W) {
        for (int k = 0; k < 4; k++) out[o + k] = bfloat16_t(0.0f);
        return;
    }
    size_t xi = ((size_t)(row / 2) * N_W + (col / 2)) * N_C + c4 * 4;
    for (int k = 0; k < 4; k++) out[o + k] = x[xi + k];
"""
_nearest_kernels = {}


def _nearest_padded_strips(x):
    _, low_height, low_width, channels = x.shape
    height, width = 2 * low_height, 2 * low_width
    n_strips = (height + _STRIP - 1) // _STRIP
    total_rows = n_strips * (_STRIP + 2)
    key = (low_height, low_width, channels, _STRIP, str(x.dtype))
    kernel = _nearest_kernels.get(key)
    if kernel is None:
        defines = f"#define N_STRIP {_STRIP}\n#define N_H {low_height}\n#define N_W {low_width}\n#define N_C {channels}\n"
        kernel = mx.fast.metal_kernel(
            name="nearest_%d_%d_%d_%d" % key[:4] + "_" + key[4].replace(".", "_"), input_names=["x"],
            output_names=["out"], source=_NEAREST_SOURCE, header=defines, ensure_row_contiguous=True)
        _nearest_kernels[key] = kernel
    out = kernel(inputs=[x], grid=(channels // 4, width + 2, total_rows), threadgroup=(min(channels // 4, 32), 8, 1),
                 output_shapes=[(1, total_rows, width + 2, channels)], output_dtypes=[x.dtype])[0]
    return [out[:, s * (_STRIP + 2): s * (_STRIP + 2) + min(_STRIP, height - s * _STRIP) + 2]
            for s in range(n_strips)]


def _attention_fn(block):
    # VAEBlockDecoder._attention
    def attention(x):
        batch, height, width, channels = x.shape
        normed = nn.GroupNorm.__call__(block.group_norm, x.astype(mx.float32)).astype(ModelConfig.precision)
        q, k, v = (
            mx.transpose(projection(normed).reshape(batch, height * width, 1, channels), (0, 2, 1, 3))
            for projection in (block.to_q, block.to_k, block.to_v)
        )
        scale = 1 / mx.sqrt(channels)
        parts = []
        for i in range(0, height * width, _ATTN_CHUNK):
            chunk = q[:, :, i:i + _ATTN_CHUNK]
            parts.append(mx.fast.scaled_dot_product_attention(chunk, k, v, scale=scale))
        attended = mx.transpose(mx.concatenate(parts, axis=2), (0, 2, 1, 3)).reshape(batch, height, width, channels)
        to_out = block.to_out[0] if isinstance(block.to_out, list) else block.to_out
        return x + to_out(attended)

    return mx.compile(attention)


def _vae_fns(vae):
    """The decoder's layers as compiled functions (built once, in setup). mx.compile only fuses
    elementwise ops into fewer kernels; each fused kernel still rounds every intermediate to the dtype
    of the op that produced it, so the results are the uncompiled ones (checked bit-for-bit)."""
    decoder = vae.decoder
    fns = {}
    for resnet in list(decoder.mid_block.resnets) + [r for ub in decoder.up_blocks for r in ub.resnets]:
        fns[id(resnet)] = _resnet_fns(resnet)
    for attention in decoder.mid_block.attentions:
        fns[id(attention)] = _attention_fn(attention)
    for ub in decoder.up_blocks:
        for upsampler in ub.upsamplers or []:
            fns[id(upsampler)] = _upsample_fn(upsampler)
    conv_out = decoder.conv_out
    fns[id(conv_out)] = mx.compile(
        lambda x: _map_rows(x, decoder.conv_norm_out, lambda p, r0, r1: (mx.conv2d(p, conv_out.weight), conv_out.bias, None)))
    return fns


def _evaluated(x):
    # each layer is submitted to the GPU as soon as it is built (async_eval), so the next layer's graph is
    # built while this one runs; the GPU still runs the layers one after another, op for op
    mx.async_eval(x)
    return x


def _vae_decode_packed(vae, fns, packed_latents):
    # Flux2VAE.decode_packed_latents -> VAEUtil.decode (no tiling) -> Flux2VAE.decode -> VAEBlockDecoder.decode,
    # one evaluation per layer
    latent = vae.unpack_packed_latents(packed_latents)
    if latent.ndim == 5:
        latent = latent[:, :, 0, :, :]
    latent = latent.astype(ModelConfig.precision)
    x = mx.transpose((latent / vae.scaling_factor) + vae.shift_factor, (0, 2, 3, 1))
    x = vae.post_quant_conv(x)
    decoder = vae.decoder

    def resnet(block, x):
        first, second = fns[id(block)]
        return _evaluated(second(_evaluated(first(x)), x))

    x = _evaluated(nn.Conv2d.__call__(decoder.conv_in, x))
    x = resnet(decoder.mid_block.resnets[0], x)
    for attention in decoder.mid_block.attentions:
        x = _evaluated(fns[id(attention)](x))
    x = resnet(decoder.mid_block.resnets[1], x)
    for up_block in decoder.up_blocks:
        for block in up_block.resnets:
            x = resnet(block, x)
        for upsampler in up_block.upsamplers or []:
            x = _evaluated(fns[id(upsampler)](x))
    x = _evaluated(fns[id(decoder.conv_out)](x))
    return mx.transpose(x, (0, 3, 1, 2))


# ---------------------------------------------------------------------------------------------
# setup / generate
# ---------------------------------------------------------------------------------------------

def _plain_linear(layer, dtype=_BF16):
    return type(layer) is nn.Linear and "bias" not in layer and layer.weight.dtype == dtype


def _supported(model):
    # The fast path reproduces the default configuration (bf16, no quantization / LoRA / compute
    # precision, full text encoder and VAE decoder). Anything else goes to mflux's own code.
    tr = model.transformer
    if getattr(model, "bits", None) is not None or model.lora_paths or getattr(model, "small_text_encoder", False):
        return False
    if getattr(model, "small_decoder", False) or getattr(model, "tiling_config", None) is not None:
        return False
    if model.compute_precision.dtype is not None or ModelConfig.precision != _BF16:
        return False
    if type(model.text_encoder) is not Qwen3TextEncoder:
        return False
    vae = model.vae
    if type(vae) is not Flux2VAE or vae.decode_mode != VAEBlockDecoder.LOW_MEMORY:
        return False
    convs = [vae.decoder.conv_out] + [b.conv for ub in vae.decoder.up_blocks for b in (ub.upsamplers or [])]
    resnets = list(vae.decoder.mid_block.resnets) + [r for ub in vae.decoder.up_blocks for r in ub.resnets]
    convs += [c for r in resnets for c in (r.conv1, r.conv2)]
    for c in convs:  # the strip decoder's own requirement (VAEBlockDecoder._check_conv3x3)
        if (c.weight.shape[1:3], c.stride, c.padding, c.groups) != ((3, 3), (1, 1), (1, 1), 1) or c.dilation not in (1, (1, 1)):
            return False
    norms = [vae.decoder.conv_norm_out] + [n for r in resnets for n in (r.norm1, r.norm2)]
    if not all(n.pytorch_compatible for n in norms):
        return False
    for b in tr.transformer_blocks:
        a = b.attn
        if a.compute_precision.dtype is not None or a.dim_head != 128:
            return False
        for ff in (b.ff, b.ff_context):
            if (type(ff) is not Flux2FeedForward or ff.compute_precision.dtype is not None
                    or type(ff.act) is not Flux2SwiGLU or ff.act.gate_fn is not nn.silu):
                return False
            if not (_plain_linear(ff.linear_in) and _plain_linear(ff.linear_out)):
                return False
        if not all(_plain_linear(l) for l in (a.to_q, a.to_k, a.to_v, a.add_q_proj, a.add_k_proj, a.add_v_proj,
                                               a.to_out, a.to_add_out)):
            return False
    for b in tr.single_transformer_blocks:
        a = b.attn
        if a.compute_precision.dtype is not None or a.dim_head != 128:
            return False
        if type(a.mlp_act) is not Flux2SwiGLU or a.mlp_act.gate_fn is not nn.silu:
            return False
        if not (_plain_linear(a.to_qkv_mlp_proj) and _plain_linear(a.to_out)):
            return False
    return True


# ---------------------------------------------------------------------------------------------
# 5. Text encoder: Qwen3TextEncoder.get_prompt_embeds(hidden_state_layers=(9, 18, 27)), op for op, except
# that attention only looks at the first kv_len keys (kv_len = number of real tokens rounded up to 64).
# The prompt is right-padded to 512 tokens and the padding keys get -inf in every row of the additive
# mask. In MLX's attention kernel (online softmax over key blocks), a block whose scores are all -inf
# leaves the running max unchanged (rescale factor exp(0) = 1, an exact multiply), adds probability 0
# to the running sum and 0 * V = 0 to the output: it changes nothing, bit for bit. Dropping those
# trailing all-masked blocks therefore gives the same output; kv_len is a multiple of 64 so the
# remaining key blocks are the same blocks as before. This needs (checked per call, else the original
# path runs): key 0 is a real token (so every row has a finite score), and every key >= kv_len is padding.
# Layers after 27 and the final norm are never used for the embeddings (lazy evaluation skips them in
# the original too), so they are not built. Verified bit-for-bit on short, empty and 432-token prompts
# (work/text.py).
# ---------------------------------------------------------------------------------------------
_TEXT_LAYERS = (9, 18, 27)
_KV_BUCKET = 64


def _text_attention(at, hidden_states, mask, cos, sin, kv_len):
    # Qwen3VLAttention.__call__ (past_key_value=None, max_cache_length=None), keys/values/mask cut to kv_len
    bsz, q_len, hidden = hidden_states.shape
    if bsz == 1 and _tiles(q_len, n=min(at.q_proj.weight.shape[0], at.k_proj.weight.shape[0], at.v_proj.weight.shape[0])):
        # q_proj, k_proj, v_proj in one launch of the fused GEMM (section 2): same three matmuls
        q_proj, k_proj, v_proj = _mm3(hidden_states.reshape(q_len, hidden), at.q_proj.weight, at.k_proj.weight,
                                      at.v_proj.weight)
    else:
        q_proj, k_proj, v_proj = at.q_proj(hidden_states), at.k_proj(hidden_states), at.v_proj(hidden_states)
    query_states = q_proj.reshape(bsz, q_len, at.num_attention_heads, at.head_dim)
    key_states = k_proj.reshape(bsz, q_len, at.num_key_value_heads, at.head_dim)
    value_states = v_proj.reshape(bsz, q_len, at.num_key_value_heads, at.head_dim)
    query_states = at.q_norm(query_states).transpose(0, 2, 1, 3)
    key_states = at.k_norm(key_states).transpose(0, 2, 1, 3)
    value_states = value_states.transpose(0, 2, 1, 3)
    query_states, key_states = at._apply_rotary_pos_emb(q=query_states, k=key_states, cos=cos, sin=sin)
    key_states = key_states[:, :, :kv_len]
    value_states = value_states[:, :, :kv_len]
    if at.num_key_value_heads != at.num_attention_heads:
        key_states = at._repeat_kv(key_states, at.num_key_value_groups)
        value_states = at._repeat_kv(value_states, at.num_key_value_groups)
    attn_output = mx.fast.scaled_dot_product_attention(
        query_states.astype(mx.float32), key_states.astype(mx.float32), value_states.astype(mx.float32),
        scale=at.scaling, mask=mask[:, :, :, :kv_len])
    attn_output = attn_output.astype(query_states.dtype)
    attn_output = attn_output.transpose(0, 2, 1, 3).reshape(bsz, q_len, at.num_attention_heads * at.head_dim)
    return at.o_proj(attn_output)


def _text_mlp(mlp, x):
    # Qwen3VLMLP.__call__: down_proj(silu(gate_proj(x)) * up_proj(x)); the gate/up matmuls and the
    # silu * up product run as one fused GEMM (section 2) when the rows tile
    bsz, length, hidden = x.shape
    if bsz == 1 and _tiles(length, n=mlp.gate_proj.weight.shape[0]):
        act = _mm_swiglu2(x.reshape(length, hidden), mlp.gate_proj.weight, mlp.up_proj.weight)
        return mlp.down_proj(act.reshape(1, length, -1))
    return mlp(x)


def _text_embeds(te, input_ids, attention_mask, kv_len):
    # Qwen3TextEncoder.__call__(output_hidden_states=True) + get_prompt_embeds
    batch_size, seq_len = input_ids.shape
    hidden_states = te.embed_tokens(input_ids)
    mask_dtype = hidden_states.dtype
    padding_mask = mx.where(attention_mask == 1, mx.zeros(attention_mask.shape, dtype=mask_dtype),
                            mx.full(attention_mask.shape, -float("inf"), dtype=mask_dtype))
    padding_mask = mx.expand_dims(mx.expand_dims(padding_mask, axis=1), axis=1)
    idx = mx.arange(seq_len, dtype=mx.int32)
    tri_bool = mx.expand_dims(idx, axis=0) > mx.expand_dims(idx, axis=1)
    causal_tri_mask = mx.where(tri_bool, mx.full((seq_len, seq_len), -float("inf"), dtype=mask_dtype),
                               mx.zeros((seq_len, seq_len), dtype=mask_dtype))
    causal_tri_mask = mx.expand_dims(mx.expand_dims(causal_tri_mask, axis=0), axis=0)
    causal_tri_mask = mx.broadcast_to(causal_tri_mask, (batch_size, 1, seq_len, seq_len))
    attention_mask_4d = causal_tri_mask + padding_mask
    position_ids = mx.broadcast_to(mx.expand_dims(mx.arange(seq_len, dtype=mx.int32), axis=0), (batch_size, seq_len))
    cos, sin = te.rotary_emb(hidden_states, position_ids)
    hidden_states_list = [hidden_states]
    for layer in te.layers[:max(_TEXT_LAYERS)]:
        # Qwen3VLDecoderLayer.__call__
        residual = hidden_states
        attn_output = _text_attention(layer.self_attn, layer.input_layernorm(hidden_states), attention_mask_4d,
                                      cos, sin, kv_len)
        hidden_states = residual + attn_output
        residual = hidden_states
        hidden_states = residual + _text_mlp(layer.mlp, layer.post_attention_layernorm(hidden_states))
        hidden_states_list.append(hidden_states)
    stacked = mx.stack([hidden_states_list[i] for i in _TEXT_LAYERS], axis=1)
    batch_size, num_layers, seq_len, hidden_dim = stacked.shape
    return mx.transpose(stacked, (0, 2, 1, 3)).reshape(batch_size, seq_len, num_layers * hidden_dim)


def _text_supported(te):
    from mflux.models.common_models.qwen3_vl.qwen3_vl_attention import Qwen3VLAttention
    from mflux.models.common_models.qwen3_vl.qwen3_vl_decoder_layer import Qwen3VLDecoderLayer
    from mflux.models.common_models.qwen3_vl.qwen3_vl_mlp import Qwen3VLMLP
    if type(te) is not Qwen3TextEncoder or len(te.layers) < max(_TEXT_LAYERS):
        return False
    for l in te.layers[:max(_TEXT_LAYERS)]:
        if type(l) is not Qwen3VLDecoderLayer or type(l.self_attn) is not Qwen3VLAttention or type(l.mlp) is not Qwen3VLMLP:
            return False
        at, mlp = l.self_attn, l.mlp
        fused = (at.q_proj, at.k_proj, at.v_proj, mlp.gate_proj, mlp.up_proj)
        # the fused GEMMs (section 2) need plain bf16 linears, K % 16 == 0, N % 64 == 0 (32 for the SwiGLU halves)
        if not all(_plain_linear(f) and f.weight.shape[1] % 16 == 0 for f in fused):
            return False
        if any(f.weight.shape[0] % 64 for f in fused[:3]) or mlp.gate_proj.weight.shape != mlp.up_proj.weight.shape \
                or mlp.gate_proj.weight.shape[0] % 32:
            return False
    return True


def _kv_len(attention_mask):
    # number of keys the attention must see, or None to run the original (see section 5)
    if attention_mask.ndim != 2 or attention_mask.shape[0] != 1 or attention_mask.shape[1] == 0:
        return None
    real = np.array(attention_mask[0]) == 1          # the keys the original's mask leaves finite
    if not real[0]:
        return None
    last = int(np.nonzero(real)[0][-1])               # every key after `last` is -inf in every row
    return min(len(real), -(-(last + 1) // _KV_BUCKET) * _KV_BUCKET)


def setup(model, helpers=None):
    model = getattr(model, "parts", [model])[0]
    tr = model.transformer
    te = model.text_encoder

    def predict(latents, latent_ids, context, text_ids, timestep):
        return _transformer(tr, latents, context, timestep, latent_ids, text_ids)

    def text(input_ids, attention_mask):
        # Qwen3TextEncoder.get_prompt_embeds with Flux2Klein's hidden_state_layers=(9, 18, 27)
        return te.get_prompt_embeds(input_ids=input_ids, attention_mask=attention_mask, hidden_state_layers=(9, 18, 27))

    # one compiled text function per key length (section 5); kv_len is a constant of each graph
    text_cut = {}
    if _text_supported(te):
        for kv_len in range(_KV_BUCKET, 512 + 1, _KV_BUCKET):
            text_cut[kv_len] = mx.compile(lambda i, m, kv_len=kv_len: _text_embeds(te, i, m, kv_len))

    return {"model": model, "predict": mx.compile(predict), "text": mx.compile(text), "text_cut": text_cut,
            "vae": _vae_fns(model.vae), "supported": _supported(model)}


def generate(prompt: str, size: int | tuple[int, int] = 1024, seed: int = 0, helpers=None) -> Image.Image:
    """Generate an image from a text prompt.

    size is either a single int (square) or a (width, height) tuple.
    Width and height should be multiples of 16.
    """
    width, height = (size, size) if isinstance(size, int) else size
    model = get_model()
    if helpers is None or helpers.get("model") is not model:
        helpers = setup(model)
    if not helpers["supported"]:
        return model.generate_image(seed=seed, prompt=prompt, num_inference_steps=STEPS, width=width, height=height).image

    guidance = 1.0
    # Flux2Klein.generate_image, step by step (txt2img: no image_path, guidance 1.0 -> no negative prompt).
    config = Config(
        model_config=model.model_config,
        num_inference_steps=STEPS,
        height=height,
        width=width,
        guidance=guidance,
        image_path=None,
        image_strength=None,
        scheduler="flow_match_euler_discrete",
    )
    # Flux2PromptEncoder.encode_prompt (num_images_per_prompt=1, max_sequence_length=512), with the
    # text encoder's forward pass compiled once in setup; attention skips the all-padding key blocks
    # when that is exact (section 5).
    tokens = model.tokenizers["qwen3"].tokenize(prompt=prompt, max_length=512)
    kv_len = _kv_len(tokens.attention_mask)
    text_fn = helpers["text_cut"].get(kv_len) if tokens.input_ids.shape == (1, 512) else None
    prompt_embeds = (text_fn or helpers["text"])(tokens.input_ids, tokens.attention_mask)
    text_ids = Flux2PromptEncoder.prepare_text_ids(prompt_embeds)
    latents, latent_ids, latent_height, latent_width = model._prepare_generation_latents(seed=seed, config=config)

    # Callbacks are only invoked when some are registered (none are by default); the loop is
    # generate_image's, without its tqdm progress bar.
    reg = model.callbacks
    ctx = reg.start(seed=seed, prompt=prompt, config=config)
    has_cb = bool(reg.before_loop_callbacks() or reg.in_loop_callbacks() or reg.after_loop_callbacks())
    if has_cb:
        ctx.before_loop(latents)
    predict = helpers["predict"]
    context = model.transformer.context_embedder(prompt_embeds)
    scheduler = config.scheduler
    for t in range(config.init_time_step, config.num_inference_steps):
        noise = predict(latents, latent_ids, context, text_ids, scheduler.timesteps[t])
        latents = scheduler.step(noise=noise, timestep=t, latents=latents, sigmas=scheduler.sigmas)
        if has_cb:
            ctx.in_loop(t, latents)
            mx.eval(latents)
        else:
            # Start the step on the GPU and build the next one meanwhile (no CPU/GPU bubble);
            # what is computed is unchanged.
            mx.async_eval(latents)
    mx.eval(latents)
    if has_cb:
        ctx.after_loop(latents)

    packed_latents = latents.reshape(latents.shape[0], latent_height, latent_width, latents.shape[-1]).transpose(0, 3, 1, 2)
    decoded = _vae_decode_packed(model.vae, helpers["vae"], packed_latents)
    return ImageUtil.to_pil(decoded)
