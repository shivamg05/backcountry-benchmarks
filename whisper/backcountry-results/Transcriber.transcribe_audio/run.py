# target: /Users/ec2-user/whisper/app/runs/2026-12-08_10-52-12-243644/app/transcribe_app/engine.py:Transcriber.transcribe_audio
# written as: c2999e79f3ad9e0b
"""Faster Transcriber.transcribe_audio.

This re-states, for the options transcribe_audio passes, what `mlx_whisper.transcribe(...)` does
(transcribe.py, decoding.py of mlx_whisper), running the very same model modules on the very same
arrays.  It changes only *how often* and *in what order* that work is scheduled, never the
arithmetic, so every array it computes is bit-identical to the original's:

1. The encoder pass of the first 30 s window is shared.  The original encodes the first window once
   for language detection (`pad_or_trim(mel, N_FRAMES)`) and again when decoding window 0
   (`pad_or_trim(mel[0:segment_size], N_FRAMES)`).  When the audio is at least 30 s long those two
   mel windows are the same array (mel[0:3000]), and the encoder is a deterministic function, so
   the second pass is skipped and its result reused.  For the fallback temperatures the original
   encodes the same window again too; we pass the already-encoded features, which the original
   DecodingTask itself accepts (`_get_audio_features` skips the encoder when given (1500, 1280)
   features).
2. The token loop keeps the GPU busy.  The original's ApplyTimestampRules
   calls `tokens.tolist()` every step, which waits for the GPU and lets it idle while Python builds
   the next step.  Here the same mask is built on the GPU from the same tokens (0 / -inf values,
   exactly what the numpy mask holds), so step i+1 is queued before step i's result is read.  All
   the floating-point operations (decoder call, float32 cast, the mask additions, logsumexp,
   argmax, sum of log-probabilities, no-speech softmax) are the same MLX ops on the same shapes, in
   the same order, as in decoding.py.
3. Each decoder step reuses the window's cross-attention keys/values.  The original recomputes, in
   every layer and every step, `k.reshape(..).transpose(0, 2, 3, 1) * scale` on the cached audio
   keys (and the transposed view of the values); those depend only on the window, so they are
   computed once per window (same ops, same layouts) and the step's matmuls see identical arrays.
4. The encoder's attention core runs in two Metal kernels instead of MLX's five ops
   (q*scale, k*scale, q@k, softmax(precise), w@v + transpose).  They reproduce MLX's arithmetic
   exactly -- see _ENC_QK_SRC / _ENC_PV_SRC below for the argument, op by op -- and avoid writing
   and re-reading the softmax weights and the transposed copies.  Everything else in the encoder
   (convolutions, layer norms, Linear layers, gelu) is the model's own modules.
Sampling at temperature > 0 (the fallback) goes through the same loop and calls mlx_whisper's own
compiled `categorical` once per constructed step, in the same order as the original loop (which also
constructs one step past the end), so it draws the same random keys and makes the same choices.
"""

import zlib as _zlib

import mlx.core as _mx
import mlx.nn as _nn
import numpy as _np

from mlx_whisper.audio import (
    FRAMES_PER_SECOND as _FRAMES_PER_SECOND,
    HOP_LENGTH as _HOP_LENGTH,
    N_FRAMES as _N_FRAMES,
    N_SAMPLES as _N_SAMPLES,
    SAMPLE_RATE as _MW_SAMPLE_RATE,
    log_mel_spectrogram as _log_mel_spectrogram,
    pad_or_trim as _pad_or_trim,
)
from mlx_whisper.decoding import DecodingOptions as _DecodingOptions
from mlx_whisper.decoding import DecodingResult as _DecodingResult
from mlx_whisper.decoding import DecodingTask as _DecodingTask
from mlx_whisper.decoding import categorical as _mw_categorical
from mlx_whisper.tokenizer import get_tokenizer as _get_tokenizer
from mlx_whisper.transcribe import ModelHolder as _ModelHolder


# ---------------------------------------------------------------------------------------------
# Encoder attention kernels
#
# The original (mlx_whisper.whisper.MultiHeadAttention.qkv_attention, no mask in the encoder):
#     qh = q.reshape(1, n, H, D).transpose(0, 2, 1, 3) * scale     # fp16 multiply, fp16 result
#     kh = k.reshape(1, n, H, D).transpose(0, 2, 3, 1) * scale
#     S  = qh @ kh                                                  # steel GEMM, K = D = 64
#     W  = softmax(S, axis=-1, precise=True)                        # softmax_single_row, float accum
#     O  = (W @ vh).transpose(0, 2, 1, 3).reshape(1, n, H * D)      # steel GEMM, K = n = 1500
#
# MLX's steel GEMM keeps a float accumulator per output and adds 8x8x8 simdgroup MMAs
# (simdgroup_multiply_accumulate on float fragments made from the fp16 inputs) over consecutive
# 8-wide K chunks; when K is not a multiple of its BK it does the zero-padded tail block
# [K_LAST, K_LAST + BK) FIRST and then [0, K_LAST) (steel_gemm_fused.h, "Do unaligned K iterations
# first").  The tile sizes in M and N only decide which threadgroup computes an output, not how it
# is summed.  So a kernel that, per output, runs the same chain of MMAs on the same fragment values
# from a zero accumulator and rounds once to fp16 produces the same bits.  K = 64 is a multiple of
# every BK; for W @ V (K = 1500) MLX picks BK = 16, which we follow (tail [1488, 1504) first).
#
# softmax_single_row (axis 1500 -> 375 threads of 4 values, 12 simdgroups): thread l of simdgroup g
# holds x[128 g + 4 l + i] (i = 0..3; -inf past the end), max is exact in any order, the
# normalizer is ((0 + e0) + e1) + e2) + e3 per thread with e = fast::exp(x - max), simd_sum over the
# simdgroup, then simd_sum over a simdgroup whose lane g holds group g's sum (other lanes 0), and
# W = half(e * (1 / total)).  _ENC_PV_SRC performs exactly these steps, with the same simd_sum
# lane assignments, then feeds W through the MMA chain above.
# ---------------------------------------------------------------------------------------------

_UNROLL = '_Pragma("clang loop unroll(full)")'

_ENC_QK_SRC = r"""
    // S[h, i, j] = sum_d half(q[i, h*D+d] * sc) * half(k[j, h*D+d] * sc), one (BM x BN) tile per threadgroup.
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    constexpr int NT = WM * WN * 32;
    constexpr int TM = BM / (8 * WM);
    constexpr int TN = BN / (8 * WN);
    constexpr int LD = D + PAD;
    constexpr int HD = H * D;
    threadgroup half As[BM * LD];
    threadgroup half Bs[BN * LD];
    const int h = threadgroup_position_in_grid.z;
    const int row0 = threadgroup_position_in_grid.y * BM;
    const int col0 = threadgroup_position_in_grid.x * BN;
    const half sc = scale[0];          // the fp16 scalar MLX multiplies by (`x * python_float` on fp16)
    const short qid = lane / 4;        // steel BaseMMAFrag::get_coord: this lane's (fm, fn), (fm, fn + 1)
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int sm = (sg / WN) * (TM * 8);
    const int sn = (sg % WN) * (TN * 8);

    // q * scale and k * scale, fp16 products as MLX's multiply kernel makes them (rows past n are 0,
    // as steel's safe loads; they only feed outputs that are not stored)
    for (int e = tid; e < BM * D / 8; e += NT) {
        int r = e / (D / 8), c = (e % (D / 8)) * 8;
        int gr = row0 + r;
        vec<half, 8> v = vec<half, 8>(0);
        if (gr < N) v = *(const device vec<half, 8>*)(q + size_t(gr) * HD + h * D + c);
        UNROLL for (int t = 0; t < 8; t++) As[r * LD + c + t] = v[t] * sc;
    }
    for (int e = tid; e < BN * D / 8; e += NT) {
        int r = e / (D / 8), c = (e % (D / 8)) * 8;
        int gr = col0 + r;
        vec<half, 8> v = vec<half, 8>(0);
        if (gr < N) v = *(const device vec<half, 8>*)(k + size_t(gr) * HD + h * D + c);
        UNROLL for (int t = 0; t < 8; t++) Bs[r * LD + c + t] = v[t] * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    UNROLL for (int i = 0; i < TM; i++)
        UNROLL for (int j = 0; j < TN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    UNROLL for (int kk = 0; kk < D; kk += 8) {          // K chunks 0, 8, ..., 56 in order
        simdgroup_matrix<float, 8, 8> af[TM];
        simdgroup_matrix<float, 8, 8> bf[TN];
        UNROLL for (int i = 0; i < TM; i++) {
            const threadgroup half* p = As + (sm + i * 8 + fm) * LD + kk + fn;
            af[i].thread_elements()[0] = float(p[0]);
            af[i].thread_elements()[1] = float(p[1]);
        }
        UNROLL for (int j = 0; j < TN; j++) {            // (k^T) fragment: element (kk + fm, col) = k[col][kk + fm]
            const threadgroup half* p = Bs + (sn + j * 8 + fn) * LD + kk + fm;
            bf[j].thread_elements()[0] = float(p[0]);
            bf[j].thread_elements()[1] = float(p[LD]);
        }
        UNROLL for (int i = 0; i < TM; i++)
            UNROLL for (int j = 0; j < TN; j++)
                simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    device half* Sh = S + size_t(h) * N * N;
    UNROLL for (int i = 0; i < TM; i++) {
        int r = row0 + sm + i * 8 + fm;
        if (r >= N) continue;
        UNROLL for (int j = 0; j < TN; j++) {
            int c = col0 + sn + j * 8 + fn;
            if (c + 1 < N) {
                *(device vec<half, 2>*)(Sh + size_t(r) * N + c) =
                    vec<half, 2>(half(acc[i][j].thread_elements()[0]), half(acc[i][j].thread_elements()[1]));
            } else if (c < N) {
                Sh[size_t(r) * N + c] = half(acc[i][j].thread_elements()[0]);
            }
        }
    }
""".replace("UNROLL", _UNROLL)

_ENC_PV_SRC = r"""
    // O[i, h*D + d] = sum_j W[h, i, j] * v[j, h*D + d] with W = softmax(S[h, i, :]) as MLX computes it.
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    constexpr int NSG = WM * WN;
    constexpr int NT = NSG * 32;
    constexpr int TM = BM / (8 * WM);
    constexpr int TN = D / (8 * WN);
    constexpr int NG = (N + 127) / 128;      // softmax_single_row's simdgroups for this row length
    constexpr int LDW = BK + PAD;
    constexpr int LDV = D + PAD;
    constexpr int HD = H * D;
    threadgroup float row_max[BM];
    threadgroup float row_inv[BM];
    threadgroup half Ws[BM * LDW];
    threadgroup half Vs[BK * LDV];
    const int h = threadgroup_position_in_grid.z;
    const int row0 = threadgroup_position_in_grid.y * BM;
    const device half* Sh = S + size_t(h) * N * N;

    // 1. softmax_single_row's max and 1 / normalizer for each of this block's rows.  One simdgroup per
    //    row; in round g, lane l holds the 4 values thread (32 g + l) of softmax_single_row holds.
    for (int r = sg; r < BM; r += NSG) {
        const int row = row0 + r;
        float m = 0.0f, inv = 0.0f;
        if (row < N) {
            const device half* srow = Sh + size_t(row) * N;
            float maxval = -FLT_MAX;                       // Limits<float>::finite_min
            float x[NG][4];
            UNROLL for (int g = 0; g < NG; g++) {
                const int base = g * 128 + int(lane) * 4;
                if (base + 4 <= N) {
                    vec<half, 4> v4 = *(const device vec<half, 4>*)(srow + base);
                    UNROLL for (int i = 0; i < 4; i++) x[g][i] = float(v4[i]);
                } else {
                    UNROLL for (int i = 0; i < 4; i++) x[g][i] = (base + i < N) ? float(srow[base + i]) : -INFINITY;
                }
                UNROLL for (int i = 0; i < 4; i++) maxval = (maxval < x[g][i]) ? x[g][i] : maxval;
            }
            maxval = simd_max(maxval);                     // the row max (max is exact in any order)
            float mine = 0.0f;
            UNROLL for (int g = 0; g < NG; g++) {
                float normalizer = 0.0f;
                UNROLL for (int i = 0; i < 4; i++) normalizer += fast::exp(x[g][i] - maxval);
                normalizer = simd_sum(normalizer);         // simdgroup g's sum, same lanes as MLX
                if (int(lane) == g) mine = normalizer;     // local_normalizer[g]; other lanes stay 0
            }
            float total = simd_sum(mine);
            m = maxval;
            inv = 1 / total;
        }
        if (lane == 0) { row_max[r] = m; row_inv[r] = inv; }
    }

    // 2. O = W @ V, steel's MMA chain; W is made per tile as softmax_single_row writes it:
    //    half(fast::exp(x - max) * inv).
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int sm = (sg / WN) * (TM * 8);
    const int sn = (sg % WN) * (TN * 8);
    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    UNROLL for (int i = 0; i < TM; i++)
        UNROLL for (int j = 0; j < TN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // steel's chunk order: the unaligned tail block [K_LAST, K_LAST + BK) first, then [0, K_LAST)
    // ascending.  Block blk+1's S values and V rows are loaded into registers while block blk's
    // MMAs run (double buffering); that changes only when loads happen, not any value or order.
    constexpr int K_LAST = (N / BK) * BK;
    constexpr int NBLK = (K_LAST < N) ? (N / BK + 1) : (N / BK);
    constexpr int W_PER = (BM * BK / 4 + NT - 1) / NT;     // 4-value S chunks per thread per block
    constexpr int V_PER = (BK * D / 8 + NT - 1) / NT;      // 8-value V chunks per thread per block
    vec<half, 4> rs[W_PER];
    vec<half, 8> rv[V_PER];
    auto blk_k0 = [&](int blk) { return (K_LAST < N) ? (blk == 0 ? K_LAST : (blk - 1) * BK) : blk * BK; };
    auto load_block = [&](int k0) {                        // device -> registers (0 past n)
        UNROLL for (int p = 0; p < W_PER; p++) {
            int e = tid + p * NT;
            rs[p] = vec<half, 4>(0);
            if (e < BM * BK / 4) {
                int r = e / (BK / 4), c = (e % (BK / 4)) * 4;
                int row = row0 + r;
                if (row < N) {
                    const device half* sp = Sh + size_t(row) * N + k0 + c;
                    if (k0 + c + 4 <= N) {
                        rs[p] = *(const device vec<half, 4>*)sp;
                    } else {
                        UNROLL for (int t = 0; t < 4; t++) if (k0 + c + t < N) rs[p][t] = sp[t];
                    }
                }
            }
        }
        UNROLL for (int p = 0; p < V_PER; p++) {
            int e = tid + p * NT;
            rv[p] = vec<half, 8>(0);
            if (e < BK * D / 8) {
                int r = e / (D / 8), c = (e % (D / 8)) * 8;
                int key = k0 + r;
                if (key < N) rv[p] = *(const device vec<half, 8>*)(V + size_t(key) * HD + h * D + c);
            }
        }
    };
    auto store_block = [&](int k0) {                       // registers -> threadgroup W and V tiles
        UNROLL for (int p = 0; p < W_PER; p++) {
            int e = tid + p * NT;
            if (e < BM * BK / 4) {
                int r = e / (BK / 4), c = (e % (BK / 4)) * 4;
                float mrow = row_max[r], irow = row_inv[r];
                vec<half, 4> w4 = vec<half, 4>(0);
                if (row0 + r < N) {
                    UNROLL for (int t = 0; t < 4; t++)    // softmax_single_row's output value
                        w4[t] = (k0 + c + t < N) ? half(fast::exp(float(rs[p][t]) - mrow) * irow) : half(0);
                }
                *(threadgroup vec<half, 4>*)(Ws + r * LDW + c) = w4;
            }
        }
        UNROLL for (int p = 0; p < V_PER; p++) {
            int e = tid + p * NT;
            if (e < BK * D / 8) {
                int r = e / (D / 8), c = (e % (D / 8)) * 8;
                *(threadgroup vec<half, 8>*)(Vs + r * LDV + c) = rv[p];
            }
        }
    };
    threadgroup_barrier(mem_flags::mem_threadgroup);       // row_max / row_inv are written
    load_block(blk_k0(0));
    for (int blk = 0; blk < NBLK; blk++) {
        store_block(blk_k0(blk));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (blk + 1 < NBLK) load_block(blk_k0(blk + 1));
        UNROLL for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<float, 8, 8> af[TM];
            simdgroup_matrix<float, 8, 8> bf[TN];
            UNROLL for (int i = 0; i < TM; i++) {
                const threadgroup half* p = Ws + (sm + i * 8 + fm) * LDW + kk + fn;
                af[i].thread_elements()[0] = float(p[0]);
                af[i].thread_elements()[1] = float(p[1]);
            }
            UNROLL for (int j = 0; j < TN; j++) {
                const threadgroup half* p = Vs + (kk + fm) * LDV + sn + j * 8 + fn;
                bf[j].thread_elements()[0] = float(p[0]);
                bf[j].thread_elements()[1] = float(p[1]);
            }
            UNROLL for (int i = 0; i < TM; i++)
                UNROLL for (int j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // tiles are free for the next block
    }
    // 3. round once to fp16, written straight into the (n, H*D) layout the transpose+reshape makes
    UNROLL for (int i = 0; i < TM; i++) {
        int r = row0 + sm + i * 8 + fm;
        if (r >= N) continue;
        UNROLL for (int j = 0; j < TN; j++) {
            int c = h * D + sn + j * 8 + fn;
            *(device vec<half, 2>*)(O + size_t(r) * HD + c) =
                vec<half, 2>(half(acc[i][j].thread_elements()[0]), half(acc[i][j].thread_elements()[1]));
        }
    }
""".replace("UNROLL", _UNROLL)

_enc_qk_kernel = _mx.fast.metal_kernel(
    name="whisper_enc_qk", input_names=["q", "k", "scale"], output_names=["S"], source=_ENC_QK_SRC)
_enc_pv_kernel = _mx.fast.metal_kernel(
    name="whisper_enc_pv", input_names=["S", "V"], output_names=["O"], source=_ENC_PV_SRC)

# Tile settings (any M/N tiling gives the same sums; PV_BK must stay 16, MLX's BK for this GEMM).
_QK_CFG = dict(BM=64, BN=64, WM=1, WN=4, PAD=0)
_PV_CFG = dict(BM=32, WM=2, WN=1, PAD=8)
_PV_BK = 16


# ---------------------------------------------------------------------------------------------
# Encoder Linear layers (nn.Linear: `mx.addmm(bias, x, weight.T)`, or `x @ weight.T` without bias)
#
# For these shapes (M = 1500 rows, K = 1280 or 5120, both multiples of every BK) MLX's steel GEMM
# gives each output a float accumulator that starts at 0 and adds one 8x8x8
# simdgroup_multiply_accumulate per consecutive 8-wide K chunk, K ascending, on float fragments
# made from the fp16 inputs; the addmm epilogue is `1 * acc + 1 * float(bias)` and a single
# rounding to fp16.  This kernel runs exactly that per-output chain (k0 = 0, 8, 16, ... in order),
# then `acc + float(bias)` and one rounding, so the bits are the same; only where the fragment
# values are read from differs (straight from device memory instead of through threadgroup
# memory), which does not change any value.  Rows past M are clamped on load and never stored.
# ---------------------------------------------------------------------------------------------
_LIN_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr int TM = BM / (8 * WM);
    constexpr int TN = BN / (8 * WN);
    const int M = M_;
    const int N = N_;
    const int K = K_;
    const int row0 = threadgroup_position_in_grid.y * BM;
    const int col0 = threadgroup_position_in_grid.x * BN;
    // the (row, col) pair of an 8x8 simdgroup fragment this lane holds (as in MLX's BaseMMAFrag)
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int sm = row0 + (sg / WN) * (TM * 8);
    const int sn = col0 + (sg % WN) * (TN * 8);

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    _Pragma("clang loop unroll(full)") for (int i = 0; i < TM; i++)
        _Pragma("clang loop unroll(full)") for (int j = 0; j < TN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device half* ap[TM];
    _Pragma("clang loop unroll(full)") for (int i = 0; i < TM; i++) {
        int r = min(sm + i * 8 + fm, M - 1);
        ap[i] = x + size_t(r) * K + fn;
    }
    const device half* bp[TN];
    _Pragma("clang loop unroll(full)") for (int j = 0; j < TN; j++)
        bp[j] = w + size_t(sn + j * 8 + fn) * K + fm;

    for (int k0 = 0; k0 < K; k0 += BK) {
        _Pragma("clang loop unroll(full)") for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<float, 8, 8> af[TM];
            simdgroup_matrix<float, 8, 8> bf[TN];
            _Pragma("clang loop unroll(full)") for (int i = 0; i < TM; i++) {
                // x fragment: (row fm, k fn), (row fm, k fn + 1)
                half2 v = *(const device half2*)(ap[i] + k0 + kk);
                af[i].thread_elements()[0] = float(v[0]);
                af[i].thread_elements()[1] = float(v[1]);
            }
            _Pragma("clang loop unroll(full)") for (int j = 0; j < TN; j++) {
                // weight.T fragment: (k fm, col fn) = w[fn][fm], (k fm, col fn + 1) = w[fn + 1][fm]
                const device half* p = bp[j] + k0 + kk;
                bf[j].thread_elements()[0] = float(p[0]);
                bf[j].thread_elements()[1] = float(p[K]);
            }
            _Pragma("clang loop unroll(full)") for (int i = 0; i < TM; i++)
                _Pragma("clang loop unroll(full)") for (int j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
    }

    _Pragma("clang loop unroll(full)") for (int i = 0; i < TM; i++) {
        int r = sm + i * 8 + fm;
        if (r >= M) continue;
        _Pragma("clang loop unroll(full)") for (int j = 0; j < TN; j++) {
            int c = sn + j * 8 + fn;
            for (int q = 0; q < 2; q++) {
                float v = acc[i][j].thread_elements()[q];
#if HAS_BIAS
                v = v + float(bias[c + q]);
#endif
                y[size_t(r) * N + c + q] = half(v);
            }
        }
    }
"""
_lin_bias_kernel = _mx.fast.metal_kernel(
    name="whisper_enc_linear_b", input_names=["x", "w", "bias"], output_names=["y"],
    source="#define HAS_BIAS 1\n" + _LIN_SRC)
_lin_nobias_kernel = _mx.fast.metal_kernel(
    name="whisper_enc_linear", input_names=["x", "w"], output_names=["y"],
    source="#define HAS_BIAS 0\n" + _LIN_SRC)
_LIN_CFG = dict(BM=32, BN=64, BK=64, WM=1, WN=2)


def _linear(layer, x):
    """layer(x) for an encoder nn.Linear on a (1, M, K) fp16 activation, via the kernel above when
    the shapes are the ones it handles (K a multiple of BK, N of BN), else the module itself."""
    c = _LIN_CFG
    w = layer.weight
    has_bias = "bias" in layer
    N, K = w.shape
    if (x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != K or x.dtype != _mx.float16 or w.dtype != _mx.float16
            or K % c["BK"] != 0 or N % c["BN"] != 0 or (has_bias and layer.bias.dtype != _mx.float16)):
        return layer(x)
    M = x.shape[1]
    args = dict(
        template=[("M_", M), ("N_", N), ("K_", K), ("BM", c["BM"]), ("BN", c["BN"]), ("BK", c["BK"]),
                  ("WM", c["WM"]), ("WN", c["WN"])],
        grid=((N // c["BN"]) * c["WM"] * c["WN"] * 32, (M + c["BM"] - 1) // c["BM"], 1),
        threadgroup=(c["WM"] * c["WN"] * 32, 1, 1),
        output_shapes=[(1, M, N)], output_dtypes=[_mx.float16])
    if has_bias:
        return _lin_bias_kernel(inputs=[x, w, layer.bias], **args)[0]
    return _lin_nobias_kernel(inputs=[x, w], **args)[0]


def _encoder_attention(q, k, v, n_head):
    """qkv_attention(q, k, v)[0] of an encoder block (no mask), via the two kernels above."""
    _, n, n_state = q.shape
    d = n_state // n_head
    scale = _mx.array([(n_state // n_head) ** -0.25], dtype=_mx.float16)  # as MLX rounds `* scale`
    c = _QK_CFG
    S = _enc_qk_kernel(
        inputs=[q, k, scale],
        template=[("N", n), ("H", n_head), ("D", d), ("BM", c["BM"]), ("BN", c["BN"]), ("WM", c["WM"]),
                  ("WN", c["WN"]), ("PAD", c["PAD"])],
        grid=(((n + c["BN"] - 1) // c["BN"]) * c["WM"] * c["WN"] * 32, (n + c["BM"] - 1) // c["BM"], n_head),
        threadgroup=(c["WM"] * c["WN"] * 32, 1, 1),
        output_shapes=[(n_head, n, n)], output_dtypes=[_mx.float16])[0]
    c = _PV_CFG
    return _enc_pv_kernel(
        inputs=[S, v],
        template=[("N", n), ("H", n_head), ("D", d), ("BM", c["BM"]), ("BK", _PV_BK), ("WM", c["WM"]),
                  ("WN", c["WN"]), ("PAD", c["PAD"])],
        grid=(c["WM"] * c["WN"] * 32, (n + c["BM"] - 1) // c["BM"], n_head),
        threadgroup=(c["WM"] * c["WN"] * 32, 1, 1),
        output_shapes=[(1, n, n_state)], output_dtypes=[_mx.float16])[0]


def _encode(model, mel_batch):
    """AudioEncoder.__call__ with the same modules and ops, the attention core done by the kernels."""
    enc = model.encoder
    n_head = enc.blocks[0].attn.n_head
    n_state = enc.blocks[0].attn.query.weight.shape[0]
    if mel_batch.shape[0] != 1 or mel_batch.dtype != _mx.float16 or (n_state // n_head) % 16 != 0:
        return enc(mel_batch)  # shapes the kernels were not written for: the module itself
    x = _nn.gelu(enc.conv1(mel_batch))
    x = _nn.gelu(enc.conv2(x))
    assert x.shape[1:] == enc._positional_embedding.shape, "incorrect audio shape"
    x = x + enc._positional_embedding
    for block in enc.blocks:
        # ResidualAttentionBlock.__call__ without cross-attention
        attn = block.attn
        h = block.attn_ln(x)
        o = _encoder_attention(_linear(attn.query, h), _linear(attn.key, h), _linear(attn.value, h),
                               attn.n_head)
        x = x + _linear(attn.out, o)
        x = x + _linear(block.mlp2, _nn.gelu(_linear(block.mlp1, block.mlp_ln(x))))
    return enc.ln_post(x)


def _compression_ratio(text) -> float:
    # decoding.compression_ratio
    text_bytes = text.encode("utf-8")
    return len(text_bytes) / len(_zlib.compress(text_bytes))


def _self_attention(attn, x, mask, kv):
    """MultiHeadAttention.__call__ (self-attention, kv cache) + qkv_attention of mlx_whisper, op for op."""
    q = attn.query(x)
    k = attn.key(x)
    v = attn.value(x)
    if kv is not None:
        k = _mx.concatenate([kv[0], k], axis=1)
        v = _mx.concatenate([kv[1], v], axis=1)
    n_batch, n_ctx, n_state = q.shape
    scale = (n_state // attn.n_head) ** -0.25
    qh = q.reshape(*q.shape[:2], attn.n_head, -1).transpose(0, 2, 1, 3) * scale
    kh = k.reshape(*k.shape[:2], attn.n_head, -1).transpose(0, 2, 3, 1) * scale
    vh = v.reshape(*v.shape[:2], attn.n_head, -1).transpose(0, 2, 1, 3)
    qk = qh @ kh
    if mask is not None:
        qk = qk + mask[:n_ctx, :n_ctx]
    w = _mx.softmax(qk, axis=-1, precise=True)
    out = (w @ vh).transpose(0, 2, 1, 3).reshape(n_batch, n_ctx, n_state)
    return attn.out(out), (k, v)


def _cross_kv(attn, xa):
    """The audio side of cross-attention, as MultiHeadAttention computes it on every decoder call:
    k = key(xa), v = value(xa), then qkv_attention's `k.reshape(..).transpose(0, 2, 3, 1) * scale`
    and `v.reshape(..).transpose(0, 2, 1, 3)`.  These depend only on the window's audio features,
    so computing them once per window gives exactly the arrays every step would recompute."""
    k = attn.key(xa)
    v = attn.value(xa)
    n_state = k.shape[-1]
    scale = (n_state // attn.n_head) ** -0.25
    kh = k.reshape(*k.shape[:2], attn.n_head, -1).transpose(0, 2, 3, 1) * scale
    vh = v.reshape(*v.shape[:2], attn.n_head, -1).transpose(0, 2, 1, 3)
    return kh, vh


def _cross_attention(attn, x, kh, vh):
    """MultiHeadAttention.__call__ with xa (cross-attention) + qkv_attention, given _cross_kv's arrays."""
    q = attn.query(x)
    n_batch, n_ctx, n_state = q.shape
    scale = (n_state // attn.n_head) ** -0.25
    qh = q.reshape(*q.shape[:2], attn.n_head, -1).transpose(0, 2, 1, 3) * scale
    qk = qh @ kh
    w = _mx.softmax(qk, axis=-1, precise=True)
    out = (w @ vh).transpose(0, 2, 1, 3).reshape(n_batch, n_ctx, n_state)
    return attn.out(out)


def _decoder_forward(dec, x, self_kv, cross):
    """TextDecoder.__call__ (and ResidualAttentionBlock.__call__) of mlx_whisper with the same modules
    and ops; only the per-window audio keys/values come precomputed (see _cross_kv)."""
    offset = self_kv[0][0].shape[1] if self_kv[0] is not None else 0
    x = dec.token_embedding(x) + dec.positional_embedding[offset: offset + x.shape[-1]]
    new_kv = []
    for e, block in enumerate(dec.blocks):
        y, kv = _self_attention(block.attn, block.attn_ln(x), dec._mask, self_kv[e])
        x = x + y
        y = _cross_attention(block.cross_attn, block.cross_attn_ln(x), *cross[e])
        x = x + y
        x = x + block.mlp2(_nn.gelu(block.mlp1(block.mlp_ln(x))))
        new_kv.append(kv)
    x = dec.ln(x)
    return dec.token_embedding.as_linear(x), new_kv


def _detect_language(model, features):
    """decoding.detect_language(model, features[0]) for one window, as transcribe() calls it
    (tokenizer None), returning (language_probs, the window's cross-attention keys/values).

    model.logits(x, mel) is `decoder(x, mel)[0]`; _decoder_forward computes the same logits (see
    _cross_kv), and the keys/values it uses are exactly those window 0's decoding needs again."""
    tokenizer = _get_tokenizer(model.is_multilingual, num_languages=model.num_languages)
    if tokenizer.language is None or tokenizer.language_token not in tokenizer.sot_sequence:
        raise ValueError("This model doesn't have language tokens so it can't perform lang id")
    dec = model.decoder
    cross = [_cross_kv(block.cross_attn, features) for block in dec.blocks]
    x = _mx.array([[tokenizer.sot]] * 1)
    logits, _ = _decoder_forward(dec, x, [None] * len(dec.blocks), cross)
    logits = logits[:, 0]
    mask = _mx.full(logits.shape[-1], -_mx.inf, dtype=_mx.float32)
    mask[list(tokenizer.all_language_tokens)] = 0.0
    logits = logits + mask  # `logits += mask` in the original: fp16 + float32 -> float32
    language_token_probs = _mx.softmax(logits, axis=-1)
    language_token_probs = _np.array(language_token_probs)
    probs = {
        c: language_token_probs[0, j].item()
        for j, c in zip(tokenizer.all_language_tokens, tokenizer.all_language_codes)
    }
    return probs, cross


def _greedy_decode(task, audio_features, cross=None, end_hint=None):
    """DecodingTask.run for one audio (n_group 1, any temperature), without a host sync per token.

    Mirrors DecodingTask._main_loop / GreedyDecoder.update / the three logit filters op for op."""
    model = task.model
    tokenizer = task.tokenizer
    eot = tokenizer.eot
    tb = tokenizer.timestamp_begin
    sample_begin = task.sample_begin
    n_vocab = model.dims.n_vocab
    temperature = task.decoder.temperature  # GreedyDecoder(options.temperature, eot)
    assert task.n_group == 1  # no beam_size / best_of in the options transcribe passes

    blank_f = suppress_f = ts_f = None
    for f in task.logit_filters:
        name = type(f).__name__
        if name == "SuppressBlank":
            blank_f = f
        elif name == "SuppressTokens":
            suppress_f = f
        elif name == "ApplyTimestampRules":
            ts_f = f
    # The filters are applied in the order DecodingTask appends them: blank, suppress, timestamps.

    # Pieces of ApplyTimestampRules' mask, as 0 / -inf float32 rows (the values np.zeros + -np.inf give).
    idx = _mx.arange(n_vocab)
    neg_inf = _mx.array(-_np.inf, dtype=_mx.float32)
    if ts_f is not None:
        base = _np.zeros((1, n_vocab), _np.float32)
        if tokenizer.no_timestamps is not None:
            base[:, tokenizer.no_timestamps] = -_np.inf
        # first step: no text tokens, and no timestamp later than max_initial_timestamp
        first = base.copy()
        first[:, :tb] = -_np.inf
        if ts_f.max_initial_timestamp_index is not None:
            first[:, tb + ts_f.max_initial_timestamp_index + 1:] = -_np.inf
        base_mx = _mx.array(base)
        first_mx = _mx.array(first)
        is_ts_col = (idx >= tb)[None]
        is_text_col = (idx < eot)[None]
        is_text_ts_col = (idx < tb)[None]

    def ts_mask(tokens, n_seq):
        """ApplyTimestampRules' `mask` before its final mx.where, built on the GPU.

        n_seq = len(tokens[0][sample_begin:]) is known on the host. The rule about timestamps not
        decreasing never masks anything in mlx_whisper (it slices [timestamp_begin:index] with a
        list index < timestamp_begin), so it is omitted. Rows are 0 or -inf exactly as in numpy."""
        if n_seq == 0:
            # tokens.shape[1] == sample_begin: the first sampled token
            return first_mx
        last_ts = tokens[:, -1:] >= tb
        if n_seq >= 2:
            pen_ts = tokens[:, -2:-1] >= tb
        else:
            pen_ts = _mx.array([[True]])  # len(seq) < 2 counts as "penultimate was timestamp"
        # last was timestamp: after a pair, no timestamp; after a single one, no text token (< eot)
        kill = (last_ts & pen_ts & is_ts_col) | (last_ts & ~pen_ts & is_text_col)
        return _mx.where(kill, neg_inf, base_mx)

    dec = model.decoder
    if cross is None:
        cross = [_cross_kv(block.cross_attn, audio_features) for block in dec.blocks]
    kv_cache = [[None] * len(dec.blocks)]

    def step(inputs, tokens, sum_logprobs, n_seq):
        # Inference.logits: decoder forward, then float32
        logits_all, kv_cache[0] = _decoder_forward(dec, inputs, kv_cache[0], cross)
        pre_logits = logits_all.astype(_mx.float32)
        logits = pre_logits[:, -1]
        if blank_f is not None and tokens.shape[1] == blank_f.sample_begin:
            logits = logits + blank_f.mask
        if suppress_f is not None:
            logits = logits + suppress_f.mask
        if ts_f is not None:
            mask = ts_mask(tokens, n_seq)
            logprobs = logits - _mx.logsumexp(logits, axis=-1, keepdims=True)
            timestamp_logprob = logprobs[:, tb:].logsumexp(axis=-1, keepdims=True)
            max_text_token_logprob = logprobs[:, :tb].max(axis=-1, keepdims=True)
            # mask[:, :tb] = where(ts > max_text, -inf, mask[:, :tb]), without writing into `mask`
            # (which may be the shared first-step row): the same 0 / -inf values.
            mask = _mx.where((timestamp_logprob > max_text_token_logprob) & is_text_ts_col, neg_inf, mask)
            logits = logits + mask
        # GreedyDecoder.update
        if temperature == 0:
            next_tokens = logits.argmax(axis=-1)
        else:
            # mlx_whisper's own compiled sampler, called once per constructed step exactly as the
            # original loop calls it, so it draws the same random keys in the same order.
            next_tokens = _mw_categorical(logits, temperature)
        logprobs = logits - _mx.logsumexp(logits, axis=-1, keepdims=True)
        current_logprobs = logprobs[_mx.arange(logprobs.shape[0]), next_tokens]
        sum_logprobs = sum_logprobs + current_logprobs * (tokens[:, -1] != eot)
        eot_mask = tokens[:, -1] == eot
        next_tokens = next_tokens * (1 - eot_mask) + eot * eot_mask
        tokens = _mx.concatenate([tokens, next_tokens[:, None]], axis=-1)
        completed = _mx.all(tokens[:, -1] == eot)
        return tokens, completed, sum_logprobs, pre_logits

    tokens = _mx.array(task.initial_tokens)
    tokens = _mx.broadcast_to(tokens, (1, len(task.initial_tokens)))
    sum_logprobs = _mx.zeros(1)

    tokens, completed, sum_logprobs, pre_logits = step(tokens, tokens, sum_logprobs, 0)
    if tokenizer.no_speech is not None:
        probs_at_sot = _mx.softmax(pre_logits[:, task.sot_index], axis=-1)
        no_speech_probs = probs_at_sot[:, tokenizer.no_speech]
    else:
        no_speech_probs = _mx.full(1, _mx.nan)
    _mx.async_eval(completed, tokens, sum_logprobs, no_speech_probs)

    n_seq = 1  # sampled tokens in `tokens`
    prev_tokens = None  # the (already evaluated) `tokens` of the previous iteration
    for i in range(1, task.sample_len):
        inputs = tokens[:, -1:]
        if tokens.shape[-1] > task.n_ctx:
            break
        next_tokens, next_completed, next_sum_logprobs, _ = step(inputs, tokens, sum_logprobs, n_seq)
        # Scheduling only: the original queues this step and then breaks if `completed`, discarding
        # the step's results.  A window usually ends "<|t|><|t|><|endoftext|>" (an equal timestamp
        # pair), so when the evaluated tokens before `tokens` end that way, look at `completed`
        # first and, if it is set, take the same break without running the discarded step.  At
        # temperature > 0 the step is still built above (its sampler draws its random key when it is
        # built, as in the original); only evaluating it is skipped.  The last window of the audio
        # can also end on a single timestamp at the end of its content (end_hint: a timestamp
        # token 1 s before it), checked the same way.  The break and every kept
        # value are unchanged.
        if prev_tokens is not None and n_seq >= 3:
            a, b = _np.asarray(prev_tokens)[0, -2:].tolist()  # host copy of an evaluated array
            if ((a >= tb and a == b) or (end_hint is not None and a < tb and b >= end_hint)) and completed:
                break
        _mx.async_eval(next_completed, next_tokens, next_sum_logprobs)
        if completed:
            break
        prev_tokens = tokens
        tokens = next_tokens
        completed = next_completed
        sum_logprobs = next_sum_logprobs
        n_seq += 1

    # DecodingTask.run, after the loop (n_audio = n_group = 1)
    tokens = tokens.reshape(1, 1, -1)
    sum_logprobs = sum_logprobs.reshape(1, 1)
    tokens = _mx.pad(tokens, [(0, 0), (0, 0), (0, 1)], constant_values=eot)
    tokens = tokens[..., sample_begin:]
    _mx.eval(tokens, sum_logprobs, no_speech_probs)
    tokens = tokens.tolist()
    sum_logprobs = sum_logprobs.tolist()
    no_speech_probs = no_speech_probs.tolist()
    tokens = [[t[: t.index(eot)] for t in s] for s in tokens]
    # MaximumLikelihoodRanker with one candidate selects index 0
    tokens = tokens[0][0]
    sum_logprob = sum_logprobs[0][0]
    text = tokenizer.decode(tokens).strip()
    return _DecodingResult(
        audio_features=audio_features[0],
        language=task.options.language,  # DecodingTask: [self.options.language] * n_audio
        tokens=tokens,
        text=text,
        avg_logprob=sum_logprob / (len(tokens) + 1),
        no_speech_prob=no_speech_probs[0],
        temperature=task.options.temperature,
        compression_ratio=_compression_ratio(text),
    )


def _transcribe(model, audio, language, initial_prompt):
    """mlx_whisper.transcribe(audio, language=..., initial_prompt=..., condition_on_previous_text=False,
    verbose=None) with every other argument at its default (word_timestamps False, clip_timestamps "0",
    temperatures (0.0, 0.2, ..., 1.0), thresholds 2.4 / -1.0 / 0.6)."""
    temperatures = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    compression_ratio_threshold = 2.4
    logprob_threshold = -1.0
    no_speech_threshold = 0.6
    dtype = _mx.float16
    decode_options = {"language": language}

    mel = _log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=_N_SAMPLES)
    content_frames = mel.shape[-2] - _N_FRAMES

    # Encoded first window and its cross-attention keys/values, kept only within this call (note 1).
    first_window_features = None
    first_window_cross = None

    if decode_options.get("language", None) is None:
        if not model.is_multilingual:
            decode_options["language"] = "en"
        else:
            mel_segment = _pad_or_trim(mel, _N_FRAMES, axis=-2).astype(dtype)
            features = _encode(model, mel_segment[None])
            probs, first_window_cross = _detect_language(model, features)
            decode_options["language"] = max(probs, key=probs.get)
            first_window_features = features

    language = decode_options["language"]
    task_name = decode_options.get("task", "transcribe")
    tokenizer = _get_tokenizer(
        model.is_multilingual, num_languages=model.num_languages, language=language, task=task_name
    )

    seek_clips = [(0, content_frames)]  # clip_timestamps "0"

    def decode_with_fallback(features, cross=None, end_hint=None):
        decode_result = None
        for t in temperatures:
            kwargs = {**decode_options}
            if t > 0:
                kwargs.pop("beam_size", None)
                kwargs.pop("patience", None)
            else:
                kwargs.pop("best_of", None)
            options = _DecodingOptions(**kwargs, temperature=t)
            task = _DecodingTask(model, options)
            decode_result = _greedy_decode(task, features, cross, end_hint)

            needs_fallback = False
            if compression_ratio_threshold is not None and decode_result.compression_ratio > compression_ratio_threshold:
                needs_fallback = True
            if logprob_threshold is not None and decode_result.avg_logprob < logprob_threshold:
                needs_fallback = True
            if no_speech_threshold is not None and decode_result.no_speech_prob > no_speech_threshold:
                needs_fallback = False
            if not needs_fallback:
                break
        return decode_result

    seek = seek_clips[0][0]
    input_stride = _N_FRAMES // model.dims.n_audio_ctx
    time_precision = input_stride * _HOP_LENGTH / _MW_SAMPLE_RATE
    all_tokens = []
    all_segments = []
    prompt_reset_since = 0

    if initial_prompt is not None:
        initial_prompt_tokens = tokenizer.encode(" " + initial_prompt.strip())
        all_tokens.extend(initial_prompt_tokens)
    else:
        initial_prompt_tokens = []

    def new_segment(*, start, end, tokens, result):
        tokens = tokens.tolist()
        text_tokens = [token for token in tokens if token < tokenizer.eot]
        return {
            "seek": seek,
            "start": start,
            "end": end,
            "text": tokenizer.decode(text_tokens),
            "tokens": tokens,
            "temperature": result.temperature,
            "avg_logprob": result.avg_logprob,
            "compression_ratio": result.compression_ratio,
            "no_speech_prob": result.no_speech_prob,
        }

    for seek_clip_start, seek_clip_end in seek_clips:
        while seek < seek_clip_end:
            time_offset = float(seek * _HOP_LENGTH / _MW_SAMPLE_RATE)
            segment_size = min(_N_FRAMES, content_frames - seek, seek_clip_end - seek)
            segment_duration = segment_size * _HOP_LENGTH / _MW_SAMPLE_RATE

            cross = None
            if seek == 0 and segment_size == _N_FRAMES and first_window_features is not None:
                # mel[0:3000] padded to 3000 frames is mel[0:3000]: the window language detection encoded.
                features = first_window_features
                cross = first_window_cross
            else:
                mel_segment = mel[seek: seek + segment_size]
                mel_segment = _pad_or_trim(mel_segment, _N_FRAMES, axis=-2).astype(dtype)
                # DecodingTask._get_audio_features: fp16 mel -> encoder (batch of one)
                features = _encode(model, mel_segment[None])

            decode_options["prompt"] = all_tokens[prompt_reset_since:]
            # scheduling hint only (see _greedy_decode): last window, its content end minus 1 s
            end_hint = None
            if segment_size < _N_FRAMES:
                end_hint = tokenizer.timestamp_begin + max(0, int(segment_duration / time_precision) - 50)
            result = decode_with_fallback(features, cross, end_hint)

            tokens = _np.array(result.tokens)

            if no_speech_threshold is not None:
                should_skip = result.no_speech_prob > no_speech_threshold
                if logprob_threshold is not None and result.avg_logprob > logprob_threshold:
                    should_skip = False
                if should_skip:
                    seek += segment_size
                    continue

            previous_seek = seek
            current_segments = []

            timestamp_tokens = tokens >= tokenizer.timestamp_begin
            single_timestamp_ending = timestamp_tokens[-2:].tolist() == [False, True]

            consecutive = _np.where(_np.logical_and(timestamp_tokens[:-1], timestamp_tokens[1:]))[0]
            consecutive += 1
            if len(consecutive) > 0:
                slices = consecutive.tolist()
                if single_timestamp_ending:
                    slices.append(len(tokens))

                last_slice = 0
                for current_slice in slices:
                    sliced_tokens = tokens[last_slice:current_slice]
                    start_timestamp_pos = sliced_tokens[0].item() - tokenizer.timestamp_begin
                    end_timestamp_pos = sliced_tokens[-1].item() - tokenizer.timestamp_begin
                    current_segments.append(
                        new_segment(
                            start=time_offset + start_timestamp_pos * time_precision,
                            end=time_offset + end_timestamp_pos * time_precision,
                            tokens=sliced_tokens,
                            result=result,
                        )
                    )
                    last_slice = current_slice

                if single_timestamp_ending:
                    seek += segment_size
                else:
                    last_timestamp_pos = tokens[last_slice - 1].item() - tokenizer.timestamp_begin
                    seek += last_timestamp_pos * input_stride
            else:
                duration = segment_duration
                timestamps = tokens[timestamp_tokens.nonzero()[0]]
                if len(timestamps) > 0 and timestamps[-1].item() != tokenizer.timestamp_begin:
                    last_timestamp_pos = timestamps[-1].item() - tokenizer.timestamp_begin
                    duration = last_timestamp_pos * time_precision

                current_segments.append(
                    new_segment(start=time_offset, end=time_offset + duration, tokens=tokens, result=result)
                )
                seek += segment_size

            for i, segment in enumerate(current_segments):
                if segment["start"] == segment["end"] or segment["text"].strip() == "":
                    segment["text"] = ""
                    segment["tokens"] = []
                    segment["words"] = []

            all_segments.extend(
                [{"id": i, **segment} for i, segment in enumerate(current_segments, start=len(all_segments))]
            )
            all_tokens.extend([token for segment in current_segments for token in segment["tokens"]])

            # condition_on_previous_text=False: the prompt is reset after every decoded window
            prompt_reset_since = len(all_tokens)

    return dict(
        text=tokenizer.decode(all_tokens[len(initial_prompt_tokens):]),
        segments=all_segments,
        language=language,
    )


def setup(model, helpers):
    """Compile the two encoder attention kernels once, for this model's shapes, so the first request
    is not charged for Metal compilation.  It runs them on zeros and keeps nothing: every call still
    does all of its own work."""
    model = getattr(model, "parts", [model])[0]
    enc = model.encoder
    attn = enc.blocks[0].attn
    n_ctx, n_state = enc._positional_embedding.shape
    if (n_state // attn.n_head) % 16 == 0:
        z = _mx.zeros((1, n_ctx, n_state), dtype=_mx.float16)
        _mx.eval(_encoder_attention(z, z, z, attn.n_head))
        blk = enc.blocks[0]
        _mx.eval(_linear(attn.query, z), _linear(attn.key, z),
                 _linear(blk.mlp2, _linear(blk.mlp1, z)))
    return {}


def transcribe_audio(
    self,
    audio: np.ndarray,
    language: str | None = None,
    initial_prompt: str | None = None,
    helpers=None,
) -> Transcript:
    """Transcribe a 16 kHz mono float32 waveform (as load_audio returns).

    `helpers` is setup()'s (empty) dict, passed back by the tool on every call; it is not used."""
    start = time.perf_counter()
    # mlx_whisper.transcribe's model lookup: the cached model for this path, fp16.
    model = _ModelHolder.get_model(self.model_path, _mx.float16)
    result = _transcribe(model, audio, language, initial_prompt)
    elapsed = time.perf_counter() - start

    duration = len(audio) / SAMPLE_RATE
    # A segment that starts after the audio ends cannot be real speech.
    kept = [s for s in result["segments"] if s["start"] < duration]
    segments = [Segment(round(s["start"], 2), round(s["end"], 2), s["text"].strip()) for s in kept]
    return Transcript(
        source="",
        # Whisper's segment texts carry their own leading spaces (none for CJK).
        text="".join(s["text"] for s in kept).strip(),
        language=result.get("language") or (language or ""),
        duration=round(duration, 2),
        elapsed=round(elapsed, 2),
        segments=segments,
    )
