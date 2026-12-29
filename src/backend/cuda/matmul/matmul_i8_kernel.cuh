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

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace nnops::backend::cuda {

/// The compensation's per-row and per-column scalars: `v = raw - P*R - Q*S`
/// with the row factor P/Q/scale and the column factor R/S/scale.
struct I8RowFactors {
    int32_t P = 0;
    int32_t Q = 0;
    float scale = 0.0f;
};

struct I8ColFactors {
    int32_t sum = 0;
    int32_t zp = 0;
    float scale = 0.0f;
};

__device__ __forceinline__ I8RowFactors i8_row_factors(const GemmI8Params& q,
                                                        const int32_t* r_a_b, int row)
{
    const int32_t zp = (q.zp_a != nullptr ? q.zp_a[row] : q.zp_a_scalar) + q.a_shift;
    I8RowFactors f;
    f.P = zp;
    f.Q = r_a_b[row] + q.a_shift * q.g.k - q.g.k * zp;
    f.scale = q.sc_a != nullptr ? q.sc_a[row] : q.sc_a_scalar;
    return f;
}

__device__ __forceinline__ I8ColFactors i8_col_factors(const GemmI8Params& q,
                                                        const int32_t* r_b_b, int col)
{
    I8ColFactors f;
    f.sum = r_b_b[col];
    f.zp = q.zp_b != nullptr ? q.zp_b[col] : q.zp_b_scalar;
    f.scale = q.sc_b != nullptr ? q.sc_b[col] : q.sc_b_scalar;
    return f;
}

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
            const bool ep_rq = q.ep_quant == EpilogueQuantType::Requantize;
            const bool as_u8 = q.out == I8OutKind::U8;
            const auto requant = [&](float f, int row) {
                const float inv_out =
                    1.0f / (ep_rq ? epi_quant_scale_at(q, row) : q.out_scale);
                const int32_t out_zp = ep_rq ? epi_quant_zp_at(q, row) : q.out_zp;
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
                const I8RowFactors r0 = i8_row_factors(q, r_a_b, gm);
                const I8RowFactors r8 = lo8 ? i8_row_factors(q, r_a_b, gm + 8) : I8RowFactors{};
                const auto code = [&](int32_t raw, const I8RowFactors& rr,
                                      const I8ColFactors& cc, float b, int32_t bi,
                                      int row) {
                    const int32_t v = raw - rr.P * cc.sum - rr.Q * cc.zp;
                    float f = float(v) * (rr.scale * cc.scale);
                    if (q.bias_int) {
                        f += float(bi) * (rr.scale * cc.scale);
                    } else if (b != 0.0f) {
                        f += b;
                    }
                    return requant(detail::i8_finish_value(gp, f), row);
                };
#pragma unroll
                for (int j = 0; j < NA; ++j) {
                    const int gn = n_tile + warp_n * WN + j * 8 + cn;
                    if (gn >= N) {
                        continue;
                    }
                    const bool hi = gn + 1 < N;
                    const I8ColFactors c0 = i8_col_factors(q, r_b_b, gn);
                    const I8ColFactors c1 = hi ? i8_col_factors(q, r_b_b, gn + 1) : I8ColFactors{};
                    const float b0 = bias_at(gn);
                    const float b1 = hi ? bias_at(gn + 1) : 0.0f;
                    const int32_t bi0 =
                        q.bias_int ? static_cast<const int32_t*>(q.bias)[gn] : 0;
                    const int32_t bi1 =
                        (q.bias_int && hi) ? static_cast<const int32_t*>(q.bias)[gn + 1] : 0;
                    rowp[gn] = code(acc[i][j][0], r0, c0, b0, bi0, gm);
                    if (hi) {
                        rowp[gn + 1] = code(acc[i][j][1], r0, c1, b1, bi1, gm);
                    }
                    if (lo8) {
                        row8p[gn] = code(acc[i][j][2], r8, c0, b0, bi0, gm + 8);
                        if (hi) {
                            row8p[gn + 1] = code(acc[i][j][3], r8, c1, b1, bi1, gm + 8);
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
        const auto vint = [](int32_t raw, const I8RowFactors& rr, const I8ColFactors& cc,
                             int32_t bias, bool relu) {
            int32_t v = raw - rr.P * cc.sum - rr.Q * cc.zp + bias;
            if (relu) {
                v = v < 0 ? 0 : v;
            }
            return v;
        };
        const int32_t* const bias32 = static_cast<const int32_t*>(q.bias);
        // The requant's two scale factors are per row and per column as well.
        // A division, not a reciprocal multiply: the CPU oracle divides, and
        // the two are not bit-identical.
        const bool ep_rq = q.ep_quant == EpilogueQuantType::Requantize;
        const bool s8out = q.out == I8OutKind::S8;
#pragma unroll
        for (int i = 0; i < MA; ++i) {
            const int gm = m_tile + warp_m * WM + i * 16 + cm;
            if (gm >= M) {
                continue;
            }
            const float rq_out = ep_rq ? epi_quant_scale_at(q, gm) : q.out_scale;
            const float rq_zp = float(ep_rq ? epi_quant_zp_at(q, gm) : q.out_zp);
            int32_t* const r32 = wide ? c32 + int64_t(gm) * gp.ldc : nullptr;
            int8_t* const rb = wide ? nullptr : c8 + int64_t(gm) * gp.ldc;
            const bool lo8 = gm + 8 < M;
            const float rq_out8 =
                ep_rq ? epi_quant_scale_at(q, gm + 8) : q.out_scale;
            const float rq_zp8 =
                float(ep_rq ? epi_quant_zp_at(q, gm + 8) : q.out_zp);
            const I8RowFactors r0 = i8_row_factors(q, r_a_b, gm);
            const I8RowFactors r8 = lo8 ? i8_row_factors(q, r_a_b, gm + 8) : I8RowFactors{};
#pragma unroll
            for (int j = 0; j < NA; ++j) {
                const int gn = n_tile + warp_n * WN + j * 8 + cn;
                if (gn >= N) {
                    continue;
                }
                const bool hi = gn + 1 < N;
                const I8ColFactors c0 = i8_col_factors(q, r_b_b, gn);
                const I8ColFactors c1 = hi ? i8_col_factors(q, r_b_b, gn + 1) : I8ColFactors{};
                const int32_t B0 = bias32 != nullptr ? bias32[gn] : 0;
                const int32_t B1 = (hi && bias32 != nullptr) ? bias32[gn + 1] : 0;
                // (s_a * s_b) / s_out, ORT's QLinearConv association.
                const float m00 = (r0.scale * c0.scale) / rq_out;
                const float m01 = (r0.scale * c1.scale) / rq_out;
                const float m80 = (r8.scale * c0.scale) / rq_out8;
                const float m81 = (r8.scale * c1.scale) / rq_out8;
                if (wide) {
                    const int32_t v0 = vint(acc[i][j][0], r0, c0, B0, q.relu);
                    const int32_t v1 = hi ? vint(acc[i][j][1], r0, c1, B1, q.relu) : 0;
                    const int32_t v2 = lo8 ? vint(acc[i][j][2], r8, c0, B0, q.relu) : 0;
                    const int32_t v3 =
                        (lo8 && hi) ? vint(acc[i][j][3], r8, c1, B1, q.relu) : 0;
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
                    const auto rq = [&](int32_t value, float mult, float zp) {
                        return uint8_t(s8out ? int32_t(detail::i8_requant<int8_t>(
                                                  value, mult, zp)) :
                                               int32_t(detail::i8_requant<uint8_t>(
                                                  value, mult, zp)));
                    };
                    const uint8_t b0 = rq(vint(acc[i][j][0], r0, c0, B0, q.relu), m00, rq_zp);
                    const uint8_t b1 =
                        hi ? rq(vint(acc[i][j][1], r0, c1, B1, q.relu), m01, rq_zp) : uint8_t(0);
                    const uint8_t b2 =
                        lo8 ? rq(vint(acc[i][j][2], r8, c0, B0, q.relu), m80, rq_zp8) : uint8_t(0);
                    const uint8_t b3 = (lo8 && hi) ?
                                           rq(vint(acc[i][j][3], r8, c1, B1, q.relu), m81, rq_zp8) :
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
        const I8RowFactors r0 = i8_row_factors(q, r_a_b, gm);
        const I8RowFactors r8 = lo8 ? i8_row_factors(q, r_a_b, gm + 8) : I8RowFactors{};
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
        const auto fval = [&](int32_t raw, const I8RowFactors& rr, const I8ColFactors& cc,
                              float b) {
            const int32_t v = raw - rr.P * cc.sum - rr.Q * cc.zp;
            float f = float(v) * (rr.scale * cc.scale);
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
            const I8ColFactors c0 = i8_col_factors(q, r_b_b, gn);
            const I8ColFactors c1 = hi ? i8_col_factors(q, r_b_b, gn + 1) : I8ColFactors{};
            const float b0 = bias_at(gn);
            const float b1 = hi ? bias_at(gn + 1) : 0.0f;
            const float f0 = fval(acc[i][j][0], r0, c0, b0);
            const float f1 = hi ? fval(acc[i][j][1], r0, c1, b1) : 0.0f;
            const float f2 = lo8 ? fval(acc[i][j][2], r8, c0, b0) : 0.0f;
            const float f3 = (lo8 && hi) ? fval(acc[i][j][3], r8, c1, b1) : 0.0f;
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
    return cuda_launch_status() == Status::ok;
}

} // namespace detail



} // namespace nnops::backend::cuda
