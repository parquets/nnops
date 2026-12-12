/// @file matmul_i8_kernel.cuh
/// @brief The integer dense GEMM's kernels behind MatMul and Linear —
///        MatMulInteger semantics over the SM80 16x8x32 s8 tensor-core atom.
///
/// A is s8 or u8 and B is s8, matching the operator's `is_int8_matmul` pair; a
/// u8 A takes `SM80_16x8x32_S32U8S8S32_TN`, an s8 A its signed twin, so the raw
/// accumulate is the true integer dot product in A's own storage domain. No pack
/// shift is left in the accumulator, which is what keeps this route bit-for-bit
/// with the CPU's formula (`simd_epilogue.hpp`'s `matmul_int8_compensate` with
/// u8_offset 0):
///
///     v = raw − zp_a·R_b[n] − (R_a[m] − K·zp_a)·zp_b[n]
///
/// R_a[m] = Σ_k qa[m,k] and R_b[n] = Σ_k qb[k,n] are swept per batch element by
/// the prepass kernels below. The bias — int32 on an integer destination, the
/// output's fp dtype on a dequantizing one — is added after the compensation;
/// an integer destination then applies Relu (the only stage that applies there)
/// and either stores the int32 value or requantizes with the CPU's exact f32
/// round-away-from-zero. An fp destination dequantizes with s_a·s_b, clips and
/// activates, like every other fp route.
///
/// Batch broadcasting and the workspace pool are the shared front end's
/// (matmul_op.cuh / matmul_splitk.cuh); this engine never splits k.
///
/// The shared-memory panels are k-major for both operands — the byte-level
/// transpose `ldmatrix.trans` cannot do — padded 16 B per row so the LDSM reads
/// spread across banks. The 16 B cp.async fast path therefore needs the operand
/// to be k-contiguous: A `[.., M, K]` and a transposed B `[N, K]` qualify, while
/// `transpose_a` and a plain `[K, N]` B take the scalar gather.

#pragma once

#include "matmul_i8.cuh" // the tile geometry and the device fill helpers
#include "matmul_i8_common.cuh"
#include "matmul_i8_host.hpp"

#include "matmul_op.cuh" // the batch layout, the unit-M fold, the epilogue fill
#include "matmul_splitk.cuh" // the pooled workspace, plus the shared front end
#include "nnops/core/data_type.hpp"
#include "nnops/core/quant_params.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace nnops::backend::cuda {

/// The integer GEMM: per-warp value tile from `S`, cp.async ring, k-major panels.
template <class S, class AElem, bool TransA, bool TransB, bool Dequant>
__global__ __launch_bounds__(S::threads, S::MinBlocks) void i8_gemm_kernel(GemmI8Params q)
{
    const GemmParams& gp = q.g;
    constexpr int BM = S::BM, BN = S::BN, BK = S::BK, ST = S::stages;
    constexpr int WM = S::WM, WN = S::WN, MA = S::MA, NA = S::NA;
    constexpr int LD = S::LD;

    extern __shared__ __align__(16) unsigned char i8_smem[];
    int8_t* const sAbase = reinterpret_cast<int8_t*>(i8_smem);
    int8_t* const sBbase = sAbase + ST * S::kABytes;

    const int M = int(gp.m), N = int(gp.n), K = int(gp.k);
    const int k_tiles = (K + BK - 1) / BK;
    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;
    // An int8 tile re-reads its whole operand band from L2 on every pass, which
    // is enough traffic to make 4096^3 bandwidth-bound if consecutive blocks do
    // not share one. `blockIdx.x` therefore walks a band of `kGroupM` m tiles by
    // every n tile: a wave shares the band's k-slab of A and one n tile's slab
    // of B, and the tail band simply has fewer m tiles in it.
    constexpr int kGroupM = 4;
    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int group_span = kGroupM * num_n;
    const int gid = int(blockIdx.x) / group_span;
    const int within = int(blockIdx.x) - gid * group_span;
    const int m_span = (num_m - gid * kGroupM) < kGroupM ? (num_m - gid * kGroupM) : kGroupM;
    const int m_tile = (gid * kGroupM + within % m_span) * BM;
    const int n_tile = (within / m_span) * BN;
    const int batch = detail::gemm_block_batch(gp);

    const AElem* const A =
        static_cast<const AElem*>(gp.a) + detail::gemm_batch_offset(gp, gp.a_bstr, batch);
    const int8_t* const B =
        static_cast<const int8_t*>(gp.b) + detail::gemm_batch_offset(gp, gp.b_bstr, batch);

    /// One 16 B segment of a k-major panel per thread per pass.
    const int vrow = tid / S::kVecPerRow;
    const int vcol = (tid % S::kVecPerRow) * 16;
    // A 16 B cp.async needs the base and the pitch 16 B aligned (`q.a_vec` /
    // `q.b_vec`, decided by the launcher); a 4 B word otherwise, and a byte only
    // when even that fails.
    const bool aWord = (reinterpret_cast<uintptr_t>(A) % 4 == 0) && (gp.lda % 4 == 0);
    const bool bWord = (reinterpret_cast<uintptr_t>(B) % 4 == 0) && (gp.ldb % 4 == 0);

    // One call is one committed group, whether or not it copies anything: the
    // wait's group count has to stay uniform across the ring.
    auto fill = [&](int kt, int stage) {
        if (kt >= k_tiles) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        int8_t* const sA = sAbase + stage * S::kABytes;
        int8_t* const sB = sBbase + stage * S::kBBytes;
        const bool kFull = k0 + BK <= K;
        const bool aFull = kFull && m_tile + BM <= M;
        const bool bFull = kFull && n_tile + BN <= N;
        const int8_t* const a8 = reinterpret_cast<const int8_t*>(A);

        // The async half first, so the transpose's global reads overlap it.
        if constexpr (TransB) {
            if (bFull) {
                i8_fill_kcontig<true, S, BN>(sB, B, gp.ldb, n_tile, N, k0, K, vrow, vcol, q.b_vec,
                                             bWord);
            } else {
                i8_fill_kcontig<false, S, BN>(sB, B, gp.ldb, n_tile, N, k0, K, vrow, vcol, q.b_vec,
                                              bWord);
            }
        }
        if constexpr (!TransA) {
            if (aFull) {
                i8_fill_kcontig<true, S, BM>(sA, a8, gp.lda, m_tile, M, k0, K, vrow, vcol, q.a_vec,
                                             aWord);
            } else {
                i8_fill_kcontig<false, S, BM>(sA, a8, gp.lda, m_tile, M, k0, K, vrow, vcol, q.a_vec,
                                              aWord);
            }
        } else {
            // A arrives `[k][m]`: the transpose fill's 4x4 byte blocks are the
            // only way to a k-major panel without a scatter per byte.
            detail::i8_transpose_fill<BM, BK>(sA, LD, a8, m_tile, k0, M, K, int(gp.lda), aWord,
                                              tid, S::threads);
        }
        if constexpr (!TransB) {
            detail::i8_transpose_fill<BN, BK>(sB, LD, B, n_tile, k0, N, K, int(gp.ldb), bWord,
                                              tid, S::threads);
        }
        cp_async_commit_group();
    };

    int32_t acc[MA][NA][4];
#pragma unroll
    for (int i = 0; i < MA; ++i)
#pragma unroll
        for (int j = 0; j < NA; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[i][j][t] = 0;
            }

    // Prime every stage but one; the loop then keeps exactly ST groups in
    // flight, so `wait_group<ST-2>` retires precisely the tile about to be read.
#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(t, t % ST);
    }
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt % ST;
        // One barrier a tile: the wait retires this tile's group, the barrier
        // then publishes it and retires every warp's reads of the tile before
        // it -- whose stage is the one the fill now overwrites.
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        fill(kt + ST - 1, (kt + ST - 1) % ST);

        i8_gemm_tile<S, AElem>(sAbase + stage * S::kABytes, sBbase + stage * S::kBBytes,
                                      warp_m, warp_n, lane, acc);
    }

    // ---- the destination --------------------------------------------------
    // C: lane l holds (m = l/4, n = 2*(l%4)), plus the +1 column and the +8 row,
    // so the two adjacent columns of an atom row leave as one store whenever the
    // pitch keeps that pair's alignment.
    const int64_t c_off = detail::gemm_batch_offset(gp, gp.c_bstr, batch);
    const int32_t* const r_a_b = q.r_a + int64_t(batch) * int64_t(gp.m);
    // A prepacked B blob's sums are shared by every batch element.
    const int32_t* const r_b_b =
        q.r_b + (q.r_b_device ? 0 : int64_t(batch) * int64_t(gp.n));
    const bool even_pitch = (gp.ldc % 2) == 0;
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);

    if constexpr (!Dequant) {
        if (q.epi_fp && q.out != I8OutKind::S32) {
            // A destination whose epilogue needs the value as a float (a folded
            // activation, a clip, a real-valued bias): dequantize, run the
            // epilogue, then requantize on the store — the conv route's epi_fp.
            int8_t* const ce = static_cast<int8_t*>(gp.c) + c_off;
            const float inv_out = 1.0f / q.out_scale;
            const int32_t out_zp = q.out_zp;
            const bool as_u8 = q.out == I8OutKind::U8;
            const auto requant = [&](float f) {
                int32_t qi = int32_t(nearbyintf(f * inv_out)) + out_zp;
                if (as_u8) {
                    qi = qi < 0 ? 0 : (qi > 255 ? 255 : qi);
                } else {
                    qi = qi < -128 ? -128 : (qi > 127 ? 127 : qi);
                }
                return int8_t(uint8_t(qi));
            };
            // The same row/column factoring the int write-back uses; the bias
            // is read once a column in its own storage type.
            const auto bias_at = [&](int n) -> float {
                if (q.bias == nullptr) {
                    return 0.0f;
                }
                if (q.bias_int) {
                    return 0.0f;  // added in the accumulate domain below
                }
                return q.bias_half
                           ? __half2float(static_cast<const __half*>(q.bias)[n])
                           : static_cast<const float*>(q.bias)[n];
            };
#pragma unroll
            for (int i = 0; i < MA; ++i) {
                const int gm = m_tile + warp_m * WM + i * 16 + cm;
                if (gm >= M) {
                    continue;
                }
                int8_t* const rowp = ce + int64_t(gm) * gp.ldc;
                int8_t* const row8p = rowp + 8 * gp.ldc;
                const bool lo8 = gm + 8 < M;
                const int32_t zp0 = (q.zp_a != nullptr ? q.zp_a[gm] : q.zp_a_scalar) + q.a_shift;
                const int32_t P0 = zp0;
                const int32_t Q0 = r_a_b[gm] + q.a_shift * gp.k - gp.k * zp0;
                const float sa0 = q.sc_a != nullptr ? q.sc_a[gm] : q.sc_a_scalar;
                const int32_t zp8 =
                    lo8 ? (q.zp_a != nullptr ? q.zp_a[gm + 8] : q.zp_a_scalar) + q.a_shift : 0;
                const int32_t P8 = zp8;
                const int32_t Q8 = lo8 ? r_a_b[gm + 8] + q.a_shift * gp.k - gp.k * zp8 : 0;
                const float sa8 =
                    lo8 ? (q.sc_a != nullptr ? q.sc_a[gm + 8] : q.sc_a_scalar) : 0.0f;
                const auto code = [&](int32_t raw, int32_t P, int32_t Q, int32_t R, int32_t S,
                                      float sa, float sb, float b, int32_t bi) {
                    const int32_t v = raw - P * R - Q * S;
                    float f = float(v) * (sa * sb);
                    if (q.bias_int) {
                        f += float(bi) * (sa * sb);
                    } else if (b != 0.0f) {
                        f += b;
                    }
                    return requant(detail::i8_finish_value(gp, f));
                };
#pragma unroll
                for (int j = 0; j < NA; ++j) {
                    const int gn = n_tile + warp_n * WN + j * 8 + cn;
                    if (gn >= N) {
                        continue;
                    }
                    const bool hi = gn + 1 < N;
                    const int32_t R0 = r_b_b[gn];
                    const int32_t S0 = q.zp_b != nullptr ? q.zp_b[gn] : q.zp_b_scalar;
                    const float sb0 = q.sc_b != nullptr ? q.sc_b[gn] : q.sc_b_scalar;
                    const int32_t R1 = hi ? r_b_b[gn + 1] : 0;
                    const int32_t S1 = hi ? (q.zp_b != nullptr ? q.zp_b[gn + 1] : q.zp_b_scalar) : 0;
                    const float sb1 = hi ? (q.sc_b != nullptr ? q.sc_b[gn + 1] : q.sc_b_scalar) : 0.0f;
                    const float b0 = bias_at(gn);
                    const float b1 = hi ? bias_at(gn + 1) : 0.0f;
                    const int32_t bi0 =
                        q.bias_int ? static_cast<const int32_t*>(q.bias)[gn] : 0;
                    const int32_t bi1 =
                        (q.bias_int && hi) ? static_cast<const int32_t*>(q.bias)[gn + 1] : 0;
                    rowp[gn] = code(acc[i][j][0], P0, Q0, R0, S0, sa0, sb0, b0, bi0);
                    if (hi) {
                        rowp[gn + 1] = code(acc[i][j][1], P0, Q0, R1, S1, sa0, sb1, b1, bi1);
                    }
                    if (lo8) {
                        row8p[gn] = code(acc[i][j][2], P8, Q8, R0, S0, sa8, sb0, b0, bi0);
                        if (hi) {
                            row8p[gn + 1] =
                                code(acc[i][j][3], P8, Q8, R1, S1, sa8, sb1, b1, bi1);
                        }
                    }
                }
            }
            return;
        }
        // s32 keeps the raw integer; s8/u8 requantize with the CPU's exact
        // round-away-from-zero. One branch for the kind, then one loop nest.
        const bool wide = q.out == I8OutKind::S32;
        int32_t* const c32 = wide ? static_cast<int32_t*>(gp.c) + c_off : nullptr;
        int8_t* const c8 = wide ? nullptr : static_cast<int8_t*>(gp.c) + c_off;
        const bool pair32 = wide && even_pitch && (reinterpret_cast<uintptr_t>(c32) % 8) == 0;
        const bool pair2 = !wide && even_pitch && (reinterpret_cast<uintptr_t>(c8) % 2) == 0;
        // The compensation `raw - zp_a*R_b[n] - (R_a[m] - K*zp_a)*zp_b[n]`
        // factors into a row scalar and a column scalar,
        //   v = raw - P[m]*R[n] - Q[m]*S[n],
        // P = zp_a + a_shift, Q = R_a + a_shift*K - K*zp_a, R = R_b, S = zp_b.
        // A thread's warp tile spans only MA*2 rows and NA*2 columns, so the
        // four global loads the per-element form costs collapse to a couple of
        // dozen -- and the hundreds of IMADs fall to two per element. This is
        // where the profile said the instructions were: in an int8 GEMM there is
        // one MMA per output element, so every instruction the epilogue spends
        // is one the tensor pipe does not get.
        const auto vint = [](int32_t raw, int32_t P, int32_t Q, int32_t R, int32_t S, int32_t bias,
                             bool relu) {
            int32_t v = raw - P * R - Q * S + bias;
            if (relu) {
                v = v < 0 ? 0 : v;
            }
            return v;
        };
        const int32_t zp_b_scalar = q.zp_b_scalar;
        const int32_t* const zp_b = q.zp_b;
        const int32_t* const bias32 = static_cast<const int32_t*>(q.bias);
        // The requant's two scale factors are per row and per column as well.
        // A division, not a reciprocal multiply: the CPU oracle divides, and
        // the two are not bit-identical.
        const float rq_out = q.out_scale;
        const float rq_zp = float(q.out_zp);
        const bool s8out = q.out == I8OutKind::S8;
#pragma unroll
        for (int i = 0; i < MA; ++i) {
            const int gm = m_tile + warp_m * WM + i * 16 + cm;
            if (gm >= M) {
                continue;
            }
            int32_t* const r32 = wide ? c32 + int64_t(gm) * gp.ldc : nullptr;
            int8_t* const rb = wide ? nullptr : c8 + int64_t(gm) * gp.ldc;
            const bool lo8 = gm + 8 < M;
            // Rows gm and gm+8: two scalars each, and the requant's row factor.
            const int32_t zp0 = (q.zp_a != nullptr ? q.zp_a[gm] : q.zp_a_scalar) + q.a_shift;
            const int32_t P0 = zp0;
            const int32_t Q0 = r_a_b[gm] + q.a_shift * gp.k - gp.k * zp0;
            const float sa0 = q.sc_a != nullptr ? q.sc_a[gm] : q.sc_a_scalar;
            const int32_t zp8 =
                lo8 ? (q.zp_a != nullptr ? q.zp_a[gm + 8] : q.zp_a_scalar) + q.a_shift : 0;
            const int32_t P8 = zp8;
            const int32_t Q8 = lo8 ? r_a_b[gm + 8] + q.a_shift * gp.k - gp.k * zp8 : 0;
            const float sa8 =
                lo8 ? (q.sc_a != nullptr ? q.sc_a[gm + 8] : q.sc_a_scalar) : 0.0f;
#pragma unroll
            for (int j = 0; j < NA; ++j) {
                const int gn = n_tile + warp_n * WN + j * 8 + cn;
                if (gn >= N) {
                    continue;
                }
                const bool hi = gn + 1 < N;
                // Columns gn and gn+1.
                const int32_t R0 = r_b_b[gn];
                const int32_t S0 = zp_b != nullptr ? zp_b[gn] : zp_b_scalar;
                const int32_t B0 = bias32 != nullptr ? bias32[gn] : 0;
                const float sb0 = q.sc_b != nullptr ? q.sc_b[gn] : q.sc_b_scalar;
                const int32_t R1 = hi ? r_b_b[gn + 1] : 0;
                const int32_t S1 = hi ? (zp_b != nullptr ? zp_b[gn + 1] : zp_b_scalar) : 0;
                const int32_t B1 = (hi && bias32 != nullptr) ? bias32[gn + 1] : 0;
                const float sb1 = hi ? (q.sc_b != nullptr ? q.sc_b[gn + 1] : q.sc_b_scalar) : 0.0f;
                // (s_a * s_b) / s_out, ORT's QLinearConv association.
                const float m00 = (sa0 * sb0) / rq_out;
                const float m01 = (sa0 * sb1) / rq_out;
                const float m80 = (sa8 * sb0) / rq_out;
                const float m81 = (sa8 * sb1) / rq_out;
                if (wide) {
                    const int32_t v0 = vint(acc[i][j][0], P0, Q0, R0, S0, B0, q.relu);
                    const int32_t v1 = hi ? vint(acc[i][j][1], P0, Q0, R1, S1, B1, q.relu) : 0;
                    const int32_t v2 = lo8 ? vint(acc[i][j][2], P8, Q8, R0, S0, B0, q.relu) : 0;
                    const int32_t v3 =
                        (lo8 && hi) ? vint(acc[i][j][3], P8, Q8, R1, S1, B1, q.relu) : 0;
                    int32_t* const row8 = r32 + 8 * gp.ldc;
                    if (pair32 && hi) {
                        *reinterpret_cast<int2*>(r32 + gn) = make_int2(v0, v1);
                        if (lo8) {
                            *reinterpret_cast<int2*>(row8 + gn) = make_int2(v2, v3);
                        }
                    } else {
                        r32[gn] = v0;
                        if (hi) {
                            r32[gn + 1] = v1;
                        }
                        if (lo8) {
                            row8[gn] = v2;
                            if (hi) {
                                row8[gn + 1] = v3;
                            }
                        }
                    }
                } else {
                    // Same factoring, and the requant's per-row and per-column
                    // scales are already resolved above.
                    const uint8_t b0 = uint8_t(
                        s8out ?
                            int32_t(detail::i8_requant<int8_t>(
                                vint(acc[i][j][0], P0, Q0, R0, S0, B0, q.relu), m00, rq_zp)) :
                            int32_t(detail::i8_requant<uint8_t>(
                                vint(acc[i][j][0], P0, Q0, R0, S0, B0, q.relu), m00, rq_zp)));
                    const uint8_t b1 =
                        hi ? uint8_t(s8out ? int32_t(detail::i8_requant<int8_t>(
                                                 vint(acc[i][j][1], P0, Q0, R1, S1, B1, q.relu),
                                                 m01, rq_zp)) :
                                             int32_t(detail::i8_requant<uint8_t>(
                                                 vint(acc[i][j][1], P0, Q0, R1, S1, B1, q.relu),
                                                 m01, rq_zp))) :
                             uint8_t(0);
                    const uint8_t b2 =
                        lo8 ? uint8_t(s8out ? int32_t(detail::i8_requant<int8_t>(
                                                  vint(acc[i][j][2], P8, Q8, R0, S0, B0, q.relu),
                                                  m80, rq_zp)) :
                                              int32_t(detail::i8_requant<uint8_t>(
                                                  vint(acc[i][j][2], P8, Q8, R0, S0, B0, q.relu),
                                                  m80, rq_zp))) :
                              uint8_t(0);
                    const uint8_t b3 =
                        (lo8 && hi) ?
                            uint8_t(s8out ? int32_t(detail::i8_requant<int8_t>(
                                                vint(acc[i][j][3], P8, Q8, R1, S1, B1, q.relu), m81, rq_zp)) :
                                            int32_t(detail::i8_requant<uint8_t>(
                                                vint(acc[i][j][3], P8, Q8, R1, S1, B1, q.relu), m81, rq_zp))) :
                            uint8_t(0);
                    int8_t* const row8 = rb + 8 * gp.ldc;
                    if (pair2 && hi) {
                        *reinterpret_cast<uint16_t*>(rb + gn) = uint16_t(b0 | (uint16_t(b1) << 8));
                        if (lo8) {
                            *reinterpret_cast<uint16_t*>(row8 + gn) =
                                uint16_t(b2 | (uint16_t(b3) << 8));
                        }
                    } else {
                        rb[gn] = int8_t(b0);
                        if (hi) {
                            rb[gn + 1] = int8_t(b1);
                        }
                        if (lo8) {
                            row8[gn] = int8_t(b2);
                            if (hi) {
                                row8[gn + 1] = int8_t(b3);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // A dequantizing destination: f32 or f16 under the operator's epilogue.
    const bool wide = q.out == I8OutKind::F32;
    float* const cf = wide ? static_cast<float*>(gp.c) + c_off : nullptr;
    __half* const ch = wide ? nullptr : static_cast<__half*>(gp.c) + c_off;
    const bool pair32 = wide && even_pitch && (reinterpret_cast<uintptr_t>(cf) % 8) == 0;
    const bool pair4 = !wide && even_pitch && (reinterpret_cast<uintptr_t>(ch) % 4) == 0;
#pragma unroll
    for (int i = 0; i < MA; ++i) {
        const int gm = m_tile + warp_m * WM + i * 16 + cm;
        if (gm >= M) {
            continue;
        }
        float* const rf = wide ? cf + int64_t(gm) * gp.ldc : nullptr;
        __half* const rh = wide ? nullptr : ch + int64_t(gm) * gp.ldc;
        const bool lo8 = gm + 8 < M;
        // The compensation factored into per-row and per-column scalars, the
        // form the integer write-back below already uses: `v = raw - P*R - Q*S`
        // is two IMADs, where the per-element form reloads r_a/r_b and redoes
        // the whole expression for every output.
        const int32_t zp0 = (q.zp_a != nullptr ? q.zp_a[gm] : q.zp_a_scalar) + q.a_shift;
        const int32_t P0 = zp0;
        const int32_t Q0 = r_a_b[gm] + q.a_shift * gp.k - gp.k * zp0;
        const float sa0 = q.sc_a != nullptr ? q.sc_a[gm] : q.sc_a_scalar;
        const int32_t zp8 =
            lo8 ? (q.zp_a != nullptr ? q.zp_a[gm + 8] : q.zp_a_scalar) + q.a_shift : 0;
        const int32_t P8 = zp8;
        const int32_t Q8 = lo8 ? r_a_b[gm + 8] + q.a_shift * gp.k - gp.k * zp8 : 0;
        const float sa8 = lo8 ? (q.sc_a != nullptr ? q.sc_a[gm + 8] : q.sc_a_scalar) : 0.0f;
        // The bias rides the output's own element type; read it once a column.
        const auto bias_at = [&](int n) -> float {
            if (q.bias == nullptr) {
                return 0.0f;
            }
            if (q.out == I8OutKind::F32) {
                return static_cast<const float*>(q.bias)[n];
            }
            if (q.out == I8OutKind::BF16) {
                return __bfloat162float(static_cast<const __nv_bfloat16*>(q.bias)[n]);
            }
            return __half2float(static_cast<const __half*>(q.bias)[n]);
        };
        const auto fval = [&](int32_t raw, int32_t P, int32_t Q, int32_t R, int32_t S, float sa,
                              float sb, float b) {
            const int32_t v = raw - P * R - Q * S;
            float f = float(v) * (sa * sb);
            if (b != 0.0f) {
                f += b;
            }
            return detail::i8_finish_value(gp, f);
        };
#pragma unroll
        for (int j = 0; j < NA; ++j) {
            const int gn = n_tile + warp_n * WN + j * 8 + cn;
            if (gn >= N) {
                continue;
            }
            const bool hi = gn + 1 < N;
            const int32_t R0 = r_b_b[gn];
            const int32_t S0 = q.zp_b != nullptr ? q.zp_b[gn] : q.zp_b_scalar;
            const float sb0 = q.sc_b != nullptr ? q.sc_b[gn] : q.sc_b_scalar;
            const int32_t R1 = hi ? r_b_b[gn + 1] : 0;
            const int32_t S1 = hi ? (q.zp_b != nullptr ? q.zp_b[gn + 1] : q.zp_b_scalar) : 0;
            const float sb1 = hi ? (q.sc_b != nullptr ? q.sc_b[gn + 1] : q.sc_b_scalar) : 0.0f;
            const float b0 = bias_at(gn);
            const float b1 = hi ? bias_at(gn + 1) : 0.0f;
            const float f0 = fval(acc[i][j][0], P0, Q0, R0, S0, sa0, sb0, b0);
            const float f1 = hi ? fval(acc[i][j][1], P0, Q0, R1, S1, sa0, sb1, b1) : 0.0f;
            const float f2 = lo8 ? fval(acc[i][j][2], P8, Q8, R0, S0, sa8, sb0, b0) : 0.0f;
            const float f3 =
                (lo8 && hi) ? fval(acc[i][j][3], P8, Q8, R1, S1, sa8, sb1, b1) : 0.0f;
            if (wide) {
                float* const row8 = rf + 8 * gp.ldc;
                if (pair32 && hi) {
                    *reinterpret_cast<float2*>(rf + gn) = make_float2(f0, f1);
                    if (lo8) {
                        *reinterpret_cast<float2*>(row8 + gn) = make_float2(f2, f3);
                    }
                } else {
                    rf[gn] = f0;
                    if (hi) {
                        rf[gn + 1] = f1;
                    }
                    if (lo8) {
                        row8[gn] = f2;
                        if (hi) {
                            row8[gn + 1] = f3;
                        }
                    }
                }
            } else {
                __half* const row8 = rh + 8 * gp.ldc;
                if (pair4 && hi) {
                    const __half2 h0 = __floats2half2_rn(f0, f1);
                    *reinterpret_cast<uint32_t*>(rh + gn) = *reinterpret_cast<const uint32_t*>(&h0);
                    if (lo8) {
                        const __half2 h8 = __floats2half2_rn(f2, f3);
                        *reinterpret_cast<uint32_t*>(row8 + gn) =
                            *reinterpret_cast<const uint32_t*>(&h8);
                    }
                } else {
                    rh[gn] = __float2half(f0);
                    if (hi) {
                        rh[gn + 1] = __float2half(f1);
                    }
                    if (lo8) {
                        row8[gn] = __float2half(f2);
                        if (hi) {
                            row8[gn + 1] = __float2half(f3);
                        }
                    }
                }
            }
        }
    }
}

namespace detail {

/// The candidate tiles. 64x64x64 on four warps is the default: the s8 panels are
/// half the fp16 footprint, so two stages cost 20 KB and four blocks fit an SM.
using I8Tile0 = I8TileShape<32, 32, 2, 2, 64, 2, 4>;
/// Twice the rows per CTA: the byte transpose of a transposed operand is paid
/// once per 128 rows instead of per 64, which is what an n-major B wants.
using I8Tile1 = I8TileShape<64, 32, 2, 2, 64, 2, 2>;
/// Twice the rows *and* the columns per CTA on eight warps.
using I8Tile2 = I8TileShape<64, 32, 2, 4, 64, 2, 2>;

constexpr int kI8TileCount = 3;
constexpr int kI8DefaultTile = 0;

/// A dynamic shared memory request above 48 KB needs the opt-in, once per
/// instantiation; these tiles fit under it, and setting it is still the contract
/// the other hand-written GEMMs share.
template <class S, class AElem, bool Dequant> bool i8_prepare()
{
    static const bool ok = [] {
        const int bytes = S::kSmemBytes;
        const auto set = [bytes](const void* fn) {
            return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess;
        };
        if (!set(reinterpret_cast<const void*>(
                &i8_gemm_kernel<S, AElem, true, true, Dequant>)) ||
            !set(reinterpret_cast<const void*>(
                &i8_gemm_kernel<S, AElem, true, false, Dequant>)) ||
            !set(reinterpret_cast<const void*>(
                &i8_gemm_kernel<S, AElem, false, true, Dequant>)) ||
            !set(reinterpret_cast<const void*>(
                &i8_gemm_kernel<S, AElem, false, false, Dequant>))) {
            cudaGetLastError();
            return false;
        }
        return true;
    }();
    return ok;
}

template <class S, class AElem, bool Dequant>
bool i8_run(GemmI8Params q, bool trans_a, bool trans_b, int batch, cudaStream_t stream)
{
    if (!i8_prepare<S, AElem, Dequant>()) {
        return false;
    }
    // One dimensional in (m, n): the kernel's L2 raster decodes the pair, so a
    // wave shares an operand band instead of walking the n axis.
    const dim3 grid(unsigned(((q.g.m + S::BM - 1) / S::BM) * ((q.g.n + S::BN - 1) / S::BN)), 1,
                    unsigned(batch));
    constexpr int kSmem = S::kSmemBytes;
    if (trans_a && trans_b) {
        i8_gemm_kernel<S, AElem, true, true, Dequant>
            <<<grid, S::threads, kSmem, stream>>>(q);
    } else if (trans_a) {
        i8_gemm_kernel<S, AElem, true, false, Dequant>
            <<<grid, S::threads, kSmem, stream>>>(q);
    } else if (trans_b) {
        i8_gemm_kernel<S, AElem, false, true, Dequant>
            <<<grid, S::threads, kSmem, stream>>>(q);
    } else {
        i8_gemm_kernel<S, AElem, false, false, Dequant>
            <<<grid, S::threads, kSmem, stream>>>(q);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <class AElem, bool Dequant>
bool i8_run_tile(GemmI8Params q, bool trans_a, bool trans_b, int batch, cudaStream_t stream,
                 int tile)
{
    switch (tile) {
    case 0:
        return i8_run<I8Tile0, AElem, Dequant>(q, trans_a, trans_b, batch, stream);
    case 1:
        return i8_run<I8Tile1, AElem, Dequant>(q, trans_a, trans_b, batch, stream);
    default:
        return i8_run<I8Tile2, AElem, Dequant>(q, trans_a, trans_b, batch, stream);
    }
}

} // namespace detail

namespace detail {


// ---------------------------------------------------------------------------
// narrow m (decode shapes)
// ---------------------------------------------------------------------------

/// A product of at most sixteen rows is a bandwidth problem: B is streamed once
/// and the tensor-core tile computes four times the rows it needs. One thread
/// per output column walks k four bytes at a time (`__dp4a`) with the packed A
/// row group broadcast out of shared memory -- the fp engine's narrow-m shape,
/// with the int8 pair dot in place of the FMA sweep.
constexpr int kI8NarrowRows = 16;
constexpr int kI8NarrowThreads = 128;
constexpr int kI8NarrowCols = kI8NarrowThreads; ///< one output column per thread
constexpr int kI8NarrowKC = 32;                 ///< k staged per chunk
constexpr int kI8NarrowPad = 4;                 ///< 36 B rows: 4-byte reads, 32 banks
constexpr int kI8NarrowStages = 2;

/// Split-K: the column axis alone gives N/128 blocks (32 at N=4096), a third of
/// a wave. Mirrors the fp narrow heuristic: a half split per 512 k, capped at
/// sixteen, then capped so the f32 planes stay inside the cache.
inline int i8_narrow_splits(const GemmParams& p)
{
    const int forced = splitk_env();
    if (forced == 0) {
        return 1;
    }
    const int k_tiles = (p.k + kI8NarrowKC - 1) / kI8NarrowKC;
    if (forced > 1) {
        return std::max(1, std::min({forced, k_tiles, 16}));
    }
    const int64_t plane = int64_t(p.m) * p.n * int64_t(sizeof(int32_t));
    int splits = int(std::min<int64_t>(std::max<int64_t>(p.k / 512, 1), 16));
    const int64_t l2 = device_l2_bytes();
    if (l2 > 0) {
        splits = int(std::min<int64_t>(splits, std::max<int64_t>(l2 * 9 / 8 / plane, 1)));
    }
    splits = std::min(splits, k_tiles);
    while (splits > 1 && int64_t(splits) * plane > kSplitKMaxBytes) {
        splits /= 2;
    }
    return splits;
}

template <class AElem, bool TransB>
static __global__
__launch_bounds__(kI8NarrowThreads) void dense_gemm_i8_narrow_kernel(GemmI8Params q)
{
    const GemmParams& p = q.g;
    const int M = p.m;
    const int N = p.n;
    const int K = p.k;
    const int tid = int(threadIdx.x);
    const int n0 = int(blockIdx.x) * kI8NarrowCols;
    const int ncol = n0 + tid;
    const int split = gemm_block_split(p);
    const int batch = gemm_block_batch(p);

    int kt_begin = 0;
    int kt_count = 0;
    gemm_split_range(p, kI8NarrowKC, split, kt_begin, kt_count);
    if (kt_count <= 0) {
        return;
    }
    const int k_begin = kt_begin * kI8NarrowKC;
    const int k_end = min(K, (kt_begin + kt_count) * kI8NarrowKC);

    constexpr int kCols = kI8NarrowCols;
    constexpr int kKC = kI8NarrowKC;
    constexpr int kNG = kKC / 4; // four-byte k groups per chunk
    constexpr int kRow = kKC + kI8NarrowPad;
    constexpr int kStages = kI8NarrowStages;

    __shared__ __align__(16) int8_t smem_b[kStages * kCols * kRow];
    __shared__ __align__(16) uint32_t smem_a[kStages * kI8NarrowRows * kNG];

    const AElem* A = static_cast<const AElem*>(p.a) + gemm_batch_offset(p, p.a_bstr, batch);
    const int8_t* B = static_cast<const int8_t*>(p.b) + gemm_batch_offset(p, p.b_bstr, batch);
    // The u8 form cannot use an unsigned dp4a (there is none for a mixed pair),
    // so the A bytes are shifted by -128 and the epilogue moves the whole
    // compensation into that domain.
    const uint32_t a_xor = q.a_shift != 0 ? 0x80808080u : 0u;
    const int mlim = min(M, kI8NarrowRows);

    auto load_a = [&](int k0, int stage) {
        uint32_t* sa = smem_a + stage * kI8NarrowRows * kNG;
        const int m = tid / kNG;
        const int j = tid - m * kNG;
        uint32_t v = 0;
        if (m < mlim) {
            const AElem* src = A + int64_t(m) * p.lda + k0 + 4 * j;
            if (k0 + 4 * j + 3 < K) {
                v = *reinterpret_cast<const uint32_t*>(src);
            } else {
                uint8_t bb[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (k0 + 4 * j + t < K) {
                        bb[t] = reinterpret_cast<const uint8_t*>(src)[t];
                    }
                }
                v = *reinterpret_cast<uint32_t*>(bb);
            }
        }
        sa[m * kNG + j] = v ^ a_xor;
    };

    // B is staged k-major: [column][k] with a 4 B pad, so a thread's column is
    // four-byte aligned and the warp's reads walk the banks.
    uint32_t rb[kNG];
    auto fetch_b = [&](int k0) {
        if constexpr (TransB) { // B [N, K]: the column's k run is contiguous
            const int8_t* src = B + int64_t(ncol) * p.ldb + k0;
            if (ncol < N && k0 + kKC <= K) {
                #pragma unroll
                for (int g = 0; g < kNG; ++g) {
                    rb[g] = *reinterpret_cast<const uint32_t*>(src + 4 * g);
                }
            } else {
                #pragma unroll
                for (int g = 0; g < kNG; ++g) {
                    uint8_t bb[4] = {0, 0, 0, 0};
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (ncol < N && k0 + 4 * g + t < K) {
                            bb[t] = uint8_t(src[4 * g + t]);
                        }
                    }
                    rb[g] = *reinterpret_cast<uint32_t*>(bb);
                }
            }
        }
    };
    auto store_b = [&](int stage) {
        int8_t* dst = smem_b + stage * kCols * kRow + tid * kRow;
        #pragma unroll
        for (int g = 0; g < kNG; ++g) {
            *reinterpret_cast<uint32_t*>(dst + 4 * g) = rb[g];
        }
    };
    auto load_b_transposed = [&](int k0, int stage) {
        // B [K, N]: the coalesced run is along n, so the 4x4 byte transpose
        // fills the k-major rows (one word store per four k of one column).
        i8_transpose_fill<kCols, kKC>(smem_b + stage * kCols * kRow, kRow, B, n0, k0, N, K,
                                      int(p.ldb),
                                      (reinterpret_cast<uintptr_t>(B) % 4 == 0) &&
                                          (p.ldb % 4 == 0),
                                      tid, kI8NarrowThreads);
    };

    int32_t acc[kI8NarrowRows];
    #pragma unroll
    for (int m = 0; m < kI8NarrowRows; ++m) {
        acc[m] = 0;
    }

    int stage = 0;
    if constexpr (TransB) {
        fetch_b(k_begin);
    }
    for (int k0 = k_begin; k0 < k_end; k0 += kKC) {
        __syncthreads();
        load_a(k0, stage);
        if constexpr (TransB) {
            store_b(stage);
            if (k0 + kKC < k_end) {
                fetch_b(k0 + kKC);
            }
        } else {
            load_b_transposed(k0, stage);
        }
        __syncthreads();

        const int8_t* sb = smem_b + stage * kCols * kRow + tid * kRow;
        const uint32_t* sa = smem_a + stage * kI8NarrowRows * kNG;
        #pragma unroll
        for (int g = 0; g < kNG; ++g) {
            const uint32_t b = *reinterpret_cast<const uint32_t*>(sb + 4 * g);
            for (int m = 0; m < mlim; ++m) {
                acc[m] = __dp4a(int(sa[m * kNG + g]), int(b), acc[m]);
            }
        }
        stage ^= 1;
    }

    if (ncol >= N) {
        return;
    }
    if (p.k_splits > 1) {
        int32_t* part = reinterpret_cast<int32_t*>(p.partial) +
                        (int64_t(batch) * p.k_splits + split) * int64_t(M) * N;
        #pragma unroll
        for (int m = 0; m < mlim; ++m) {
            part[int64_t(m) * N + ncol] = acc[m];
        }
        return;
    }
    const int64_t c_off = gemm_batch_offset(p, p.c_bstr, batch);
    const int32_t* r_a_b = q.r_a + int64_t(batch) * int64_t(p.m);
    const int32_t* r_b_b =
        q.r_b + (q.r_b_device ? 0 : int64_t(batch) * int64_t(p.n));
    #pragma unroll
    for (int m = 0; m < mlim; ++m) {
        i8_epilogue_element(q, c_off, r_a_b, r_b_b, acc[m], m, ncol);
    }
}

/// Sum the k-split planes and run the integer epilogue once, exactly as the
/// single-pass kernel would have.
static __global__ void dense_gemm_i8_reduce_kernel(GemmI8Params q)
{
    const GemmParams& p = q.g;
    const int64_t plane = int64_t(p.m) * p.n;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= plane) {
        return;
    }
    const int m = int(idx / p.n);
    const int n = int(idx - int64_t(m) * p.n);
    const int batch = int(blockIdx.y);

    const int32_t* src =
        reinterpret_cast<const int32_t*>(p.partial) + (int64_t(batch) * p.k_splits) * plane + idx;
    int32_t sum = 0;
    for (int s = 0; s < p.k_splits; ++s) {
        sum += src[int64_t(s) * plane];
    }
    i8_epilogue_element(q, gemm_batch_offset(p, p.c_bstr, batch),
                        q.r_a + int64_t(batch) * int64_t(p.m),
                        q.r_b + (q.r_b_device ? 0 : int64_t(batch) * int64_t(p.n)), sum, m, n);
}

} // namespace detail

/// The int8 twin of `dense_gemm_status`: stage the per-token/per-channel
/// parameters, sweep the two reductions, run the tile, and return a Status.
inline Status dense_gemm_i8_status(GemmI8Params q, DataType a_dt, bool trans_a, bool trans_b,
                                   cudaStream_t stream)
{
    const GemmParams& p = q.g;
    if (a_dt != DataType::s8 && a_dt != DataType::u8) {
        return Status::unsupported;
    }
    // The fp write-back requantizes into a storage grid. A raw int32
    // destination has none, so an fp bias or an activation on it has no
    // implementation — refused rather than silently dropped.
    if (q.epi_fp && q.out == I8OutKind::S32) {
        return Status::unsupported;
    }
    if (p.m <= 0 || p.n <= 0 || p.k <= 0) {
        return Status::unsupported;
    }

    // A tile grid past a billion blocks is not a product anyone means to run;
    // the guard keeps the workspace arithmetic below inside int64 without a
    // second thought about the block count.
    const int64_t num_m = (p.m + 63) / 64;
    const int64_t num_n = (p.n + 63) / 64;
    if (num_m * num_n > (int64_t(1) << 30)) {
        return Status::unsupported;
    }

    // The exact-GELU table is one device buffer per process, uploaded on first
    // use; the epilogue reads this pointer.
    q.g.epi.act_lut = gelu_phi_lut();

    q.a_row_major = !trans_a;
    q.b_row_major = trans_b;
    q.a_vec = !trans_a && i8_operand_vectorizable(p.a, p.lda);
    q.b_vec = trans_b && i8_operand_vectorizable(p.b, p.ldb);

    const int64_t batch = detail::gemm_batch_count(p);
    const bool need_scale = q.out != I8OutKind::S32;

    // A decode-shaped product (at most sixteen rows) takes the column-parallel
    // narrow kernel: the tile would compute four times the rows it needs, and
    // B is the only operand that matters.
    const bool narrow = !trans_a && p.m >= 1 && p.m <= detail::kI8NarrowRows && p.n >= 4 &&
                        p.k >= 256 && batch == 1 && (reinterpret_cast<uintptr_t>(p.a) % 4 == 0) &&
                        (p.lda % 4 == 0) && (reinterpret_cast<uintptr_t>(p.b) % 4 == 0) &&
                        (p.ldb % 4 == 0);
    const int splits = narrow ? detail::i8_narrow_splits(p) : 1;
    const int64_t partial_bytes =
        (splits > 1) ? int64_t(splits) * batch * int64_t(p.m) * p.n * int64_t(sizeof(int32_t)) : 0;

    // ---- workspace -------------------------------------------------------
    // The two reduction planes, then the staged parameter arrays. Each staged
    // array is a host pointer by contract (the same one the CPU route reads),
    // so the launcher owns its device copy.
    // A prepacked B blob carries its own column sums, so the plane is skipped.
    const bool r_b_given = q.r_b != nullptr && q.r_b_device;
    const int64_t r_a_off = 0;
    const int64_t r_b_off =
        r_b_given ? -1 : r_a_off + batch * int64_t(p.m) * int64_t(sizeof(int32_t));
    int64_t cursor = r_a_off + batch * int64_t(p.m) * int64_t(sizeof(int32_t)) +
                     (r_b_given ? 0 : batch * int64_t(p.n) * int64_t(sizeof(int32_t)));

    const auto stage = [&](const void* src, int64_t bytes, int64_t& off) {
        if (src == nullptr) {
            off = -1;
            return;
        }
        off = cursor;
        cursor += (bytes + 15) & ~int64_t(15);
    };
    int64_t off_zpa = -1, off_zpb = -1, off_sca = -1, off_scb = -1;
    // A per-row table the caller already staged (or a dynamic one the
    // quantization kernel wrote) is device memory: neither staged nor replaced.
    // The same holds for a prepacked B's per-channel arrays.
    const bool sc_a_dev = q.sc_a != nullptr && q.sc_a_device;
    const bool zp_a_dev = q.zp_a != nullptr && q.zp_a_device;
    const bool sc_b_dev = q.sc_b != nullptr && q.sc_b_device;
    const bool zp_b_dev = q.zp_b != nullptr && q.zp_b_device;
    if (!zp_a_dev) {
        stage(q.zp_a, int64_t(p.m) * 4, off_zpa);
    }
    if (!zp_b_dev) {
        stage(q.zp_b, int64_t(p.n) * 4, off_zpb);
    }
    if (need_scale) {
        if (!sc_a_dev) {
            stage(q.sc_a, int64_t(p.m) * 4, off_sca);
        }
        if (!sc_b_dev) {
            stage(q.sc_b, int64_t(p.n) * 4, off_scb);
        }
    }
    const int64_t off_partial = cursor;
    cursor += partial_bytes;

    const detail::GemmWorkspace ws = detail::gemm_workspace_alloc(cursor, stream);
    if (ws.ptr == nullptr) {
        return Status::internal;
    }
    char* base = static_cast<char*>(ws.ptr);

    q.r_a = reinterpret_cast<int32_t*>(base + r_a_off);
    if (!r_b_given) {
        q.r_b = reinterpret_cast<int32_t*>(base + r_b_off);
    }
    const auto copy_in = [&](const void* src, int64_t off, int64_t bytes) {
        if (off < 0) {
            return true;
        }
        return cudaMemcpyAsync(base + off, src, size_t(bytes), cudaMemcpyHostToDevice, stream) ==
               cudaSuccess;
    };
    const bool staged = copy_in(q.zp_a, off_zpa, int64_t(p.m) * 4) &&
                        copy_in(q.zp_b, off_zpb, int64_t(p.n) * 4) &&
                        (!need_scale || (copy_in(q.sc_a, off_sca, int64_t(p.m) * 4) &&
                                         copy_in(q.sc_b, off_scb, int64_t(p.n) * 4)));
    if (!staged) {
        detail::gemm_workspace_free(ws, stream);
        cudaGetLastError();
        return Status::internal;
    }
    q.zp_a = zp_a_dev ? q.zp_a :
             (off_zpa >= 0 ? reinterpret_cast<const int32_t*>(base + off_zpa) : nullptr);
    if (!zp_b_dev) {
        q.zp_b = off_zpb >= 0 ? reinterpret_cast<const int32_t*>(base + off_zpb) : nullptr;
    }
    q.sc_a = sc_a_dev ? q.sc_a :
             (off_sca >= 0 ? reinterpret_cast<const float*>(base + off_sca) : nullptr);
    if (!sc_b_dev) {
        q.sc_b = off_scb >= 0 ? reinterpret_cast<const float*>(base + off_scb) : nullptr;
    }

    // ---- reductions ------------------------------------------------------
    constexpr int kSumThreads = 128;
    const dim3 ra_grid(unsigned(p.m), unsigned(batch), 1);
    const dim3 rb_grid(unsigned(p.n), unsigned(batch), 1);
    if (a_dt == DataType::u8) {
        detail::i8_row_sums_kernel<uint8_t><<<ra_grid, kSumThreads, 0, stream>>>(q, q.r_a);
    } else {
        detail::i8_row_sums_kernel<int8_t><<<ra_grid, kSumThreads, 0, stream>>>(q, q.r_a);
    }
    if (!r_b_given) {
        if (q.b_row_major) {
            detail::i8_col_sums_kernel<<<rb_grid, kSumThreads, 0, stream>>>(q, q.r_b);
        } else {
            // The transposed walk accumulates with atomics; the plane is per call.
            cudaMemsetAsync(q.r_b, 0, size_t(batch) * size_t(p.n) * sizeof(int32_t), stream);
            const int64_t cols_per_block = int64_t(kSumThreads) * 4;
            const dim3 rb_grid2(unsigned((p.n + cols_per_block - 1) / cols_per_block),
                                unsigned(batch), 8);
            detail::i8_col_sums_kernel<<<rb_grid2, kSumThreads, 0, stream>>>(q, q.r_b);
        }
    }

    // ---- narrow m --------------------------------------------------------
    if (narrow) {
        q.a_shift = (a_dt == DataType::u8) ? -128 : 0;
        q.g.k_splits = splits;
        q.g.partial = splits > 1 ? reinterpret_cast<float*>(base + off_partial) : nullptr;
        const dim3 ngrid(unsigned((p.n + detail::kI8NarrowCols - 1) / detail::kI8NarrowCols), 1,
                         unsigned(splits));
        constexpr unsigned kNThreads = detail::kI8NarrowThreads;
        if (a_dt == DataType::u8) {
            if (trans_b) {
                detail::dense_gemm_i8_narrow_kernel<uint8_t, true>
                    <<<ngrid, kNThreads, 0, stream>>>(q);
            } else {
                detail::dense_gemm_i8_narrow_kernel<uint8_t, false>
                    <<<ngrid, kNThreads, 0, stream>>>(q);
            }
        } else {
            if (trans_b) {
                detail::dense_gemm_i8_narrow_kernel<int8_t, true>
                    <<<ngrid, kNThreads, 0, stream>>>(q);
            } else {
                detail::dense_gemm_i8_narrow_kernel<int8_t, false>
                    <<<ngrid, kNThreads, 0, stream>>>(q);
            }
        }
        if (splits > 1) {
            constexpr int kReduceThreads = 256;
            const int64_t plane = int64_t(p.m) * p.n;
            const dim3 rgrid(unsigned((plane + kReduceThreads - 1) / kReduceThreads),
                             unsigned(batch), 1);
            detail::dense_gemm_i8_reduce_kernel<<<rgrid, kReduceThreads, 0, stream>>>(q);
        }
        detail::gemm_workspace_free(ws, stream);
        return cuda_launch_status();
    }

    // ---- the tile --------------------------------------------------------
    // The hand-written PTX tile owns every pose: its gate is the destination
    // kind, the transposed-side word addressing and a non-empty reduction
    // scratch, all of which the launcher above has already established. A
    // refusal here means an operand whose row stride is not word-addressable,
    // which no engine below covers any more.
    const bool ran = i8_dense_tile(q, a_dt, trans_a, trans_b, stream, -1);
    detail::gemm_workspace_free(ws, stream);
    if (!ran) {
        return Status::unsupported;
    }
    return cuda_launch_status();
}

/// Bind one product's operands, quantization parameters and destination kind,
/// then run the integer engine. MatMul and Linear resolve the extents and the
/// packed-B pose in their own front ends; everything below is the same call.
inline Status i8_gemm_route(const TensorView& a, const TensorView& b, TensorView& output,
                            const TensorView* bias, int64_t M, int64_t N, int64_t K,
                            bool trans_a, bool trans_b, bool packed_b, I8OutKind kind,
                            const Epilogue& epi, cudaStream_t stream)
{
    GemmI8Params q;
    q.g.a = a.ptr<void>();
    q.g.b = b.ptr<void>();
    q.g.c = output.ptr<void>();
    q.g.m = static_cast<int>(M);
    q.g.n = static_cast<int>(N);
    q.g.k = static_cast<int>(K);
    q.g.lda = a.row_stride_elems();
    q.g.ldb = packed_b ? K : b.row_stride_elems();
    q.g.ldc = output.row_stride_elems();
    q.g.epi = gemm_epilogue(epi);

    if (!gemm_batch_layout(a, b, output, nullptr, q.g)) {
        return Status::unsupported;
    }
    // The ViT QKV pose: `[S, 1, K] x [K, N]` is one `[S, K]` product. Without
    // this the integer engine runs S M=1 tiles, each streaming the weight.
    gemm_coalesce_unit_m(q.g, trans_a);

    const QuantParams& qa = a.quant_params();
    const QuantParams& qb = b.quant_params();
    q.zp_a = qa.zero_point_data;
    q.zp_a_scalar = qa.zero_point;
    q.sc_a = qa.scale_data;
    q.sc_a_scalar = qa.scale;
    q.zp_b_scalar = qb.zero_point;
    q.sc_b_scalar = qb.scale;
    if (packed_b) {
        // The blob's sections: B rows, then the column sums and the per-channel
        // arrays the pack pass wrote once. They are device memory, so the
        // launcher stages nothing and skips the column-sum sweep.
        const bool has_zp = qb.zero_point_data != nullptr;
        const bool has_sc = qb.scale_data != nullptr;
        const detail::PackedBQuantGeom g = detail::packed_b_quant_geom(N, K);
        const char* const base = static_cast<const char*>(b.ptr<void>());
        q.g.b = base + g.data;
        if (has_zp) {
            q.zp_b = reinterpret_cast<const int32_t*>(base + g.zp);
            q.zp_b_device = true;
        }
        if (has_sc) {
            q.sc_b = reinterpret_cast<const float*>(base + g.sc);
            q.sc_b_device = true;
        }
        q.r_b = reinterpret_cast<int32_t*>(const_cast<char*>(base) + g.r_b);
        q.r_b_device = true;
    } else {
        q.zp_b = qb.zero_point_data;
        q.sc_b = qb.scale_data;
    }

    q.out = kind;
    const bool int_out = kind == I8OutKind::S32 || kind == I8OutKind::S8 || kind == I8OutKind::U8;
    if (int_out) {
        const QuantParams& qc = output.quant_params();
        q.out_scale = qc.scale_data != nullptr ? qc.scale_data[0] : qc.scale;
        q.out_zp = qc.zero_point_data != nullptr ? qc.zero_point_data[0] : qc.zero_point;
    }
    // An integer destination whose epilogue needs the value as a float (a
    // folded activation, a clip bound, or a real-valued bias) takes the
    // dequantize → epilogue → requantize write-back, the conv route's epi_fp.
    q.epi_fp = int_out && (epilogue_needs_fp(epi) ||
                           (bias != nullptr && (bias->data_type() == DataType::f32 ||
                                                bias->data_type() == DataType::f16)));
    if (bias != nullptr) {
        q.bias_half = q.epi_fp && bias->data_type() == DataType::f16;
        q.bias_int = q.epi_fp && bias->data_type() == DataType::s32;
        q.bias = q.epi_fp ? bias->ptr<void>() : bias->ptr<int32_t>();
    }
    q.relu = int_out && !q.epi_fp && epi.type == EpilogueActivateType::Relu;

    // A packed blob is the k-contiguous [N, K] pose whatever the operator's own
    // transpose flag says.
    return dense_gemm_i8_status(q, a.data_type(), trans_a, packed_b ? true : trans_b, stream);
}

} // namespace nnops::backend::cuda
