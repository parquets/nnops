#pragma once
/// @file mma_qblock.hpp
/// @brief Fused block-quant dot kernels for the small-M MatMul route.
///
/// The packed-B route decodes a block (Q4_0/Q4_1/Q8_0) into a dense panel and
/// then reads that panel back in the MMA. At M=1 the panel is consumed by
/// exactly one row, so the round trip is the whole call. These kernels skip the
/// panel: a block is decoded into registers and multiplied straight into the
/// accumulator, read once and never written back.
///
/// A block policy (`Q4Block`) supplies the stride, the width and the two decode
/// entry points — registers for the k body, a scratch array for the trailing
/// partial block — so a new block format costs one policy and no kernel.
///
/// Two physical B layouts, each with its natural loop shape:
///
///  * trans ([N][K], the Linear-weight layout): one n row at a time, its k
///    blocks swept linearly. MR accumulator vectors (MR ≤ 8) hold one row each,
///    so a decode is amortized over all MR rows.
///  * copy ([K][N]): one 32-wide n block at a time. A block is exactly one
///    quant block per k row, and the outer-product form needs four
///    accumulators per row, which caps MR at 2.
///
/// Both sweep the whole K in one call, so the clamp lands once, on the final
/// value. The sum order is the kernels' own (four chunk partials reduced at
/// the end for trans), so a tile must not be shared with the packed route.
///
/// @p MR is the exact number of live rows: a partial M panel instantiates its
/// own width, so no row aliases a duplicate and no per-row guard is needed.
/// @p AC is the activation/output element type — f32 reads through, f16 converts
/// on the load and rounds once at the store, so a w4a16 call decodes a block
/// into f32 registers instead of packing an f16 panel first.

#include <immintrin.h>

#include <algorithm>
#include <cstdint>

#include "backend/cpu/common/common_utils.hpp"
#include "nnops/core/data_type.hpp"
#include "pack_q4.hpp"

namespace nnops::backend::cpu::x86_64 {

// =========================================================================
//  Block policies
// =========================================================================
//
/// One 32-value quant block: its width and byte size, the dtype it names, and
/// the decode pair.

template <DataType FMT> struct Q4Block {
    static constexpr int block_elems = static_cast<int>(q4_block_elems);
    static constexpr int block_bytes = static_cast<int>(data_type_block_bytes(FMT));
    static constexpr DataType dtype = FMT;

    /// Per-layout M ceilings at K=N=4096. The dot kernel amortizes one decode
    /// over MR = 8 rows and the outer product over 2, so copy is capped at half
    /// the trans ceiling — past M=8 the extra pass over B stops paying.
    /// With a float activation the trans route is 2.29x at M=16 and par by M=32;
    /// an f16 activation converts on the load but its packed twin is slower, so
    /// the register decode still reads 1.31x at M=32 and only reaches par by 128.
    static constexpr int fused_max_m_trans = 16;
    static constexpr int fused_max_m_trans_f16 = 32;
    static constexpr int fused_max_m_copy = 8;

    /// Rows per kernel call: eight for the dot kernel, two for the outer
    /// product.
    static constexpr int panel_trans = 8;
    static constexpr int panel_copy = 2;

    static inline void decode_ps(const uint8_t* p, __m256& v0, __m256& v1, __m256& v2,
                                 __m256& v3) noexcept
    {
        decode_q4_block_ps(p, v0, v1, v2, v3, 1.0f, FMT);
    }

    template <class T> static inline void decode(const uint8_t* p, T* out) noexcept
    {
        decode_q4_block<T>(p, out, 1.0f, FMT);
    }
};

using Q4_1Block = Q4Block<DataType::q4_1>;
using Q4_0Block = Q4Block<DataType::q4_0>;
using Q8_0Block = Q4Block<DataType::q8_0>;

static_assert(Q4Block<DataType::q4_1>::block_elems == 32,
              "the fused kernels assume one 32-value block per k step in the "
              "copy layout");

/// Sum the eight lanes of @p v into lane 0.
inline float qblock_hsum_ps(__m256 v) noexcept
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// =========================================================================
//  Activation access — f32 reads through, f16 converts on the fly
// =========================================================================
//
/// The product accumulates in f32 registers either way; only the operand load
/// and the final store differ, so an f16 activation costs eight converts per
/// vector instead of a dense f32 copy of A.

inline __m256 qblock_load8(const float* p) noexcept { return _mm256_loadu_ps(p); }
inline __m256 qblock_load8(const half* p) noexcept
{
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

inline void qblock_store8(float* p, __m256 v) noexcept { _mm256_storeu_ps(p, v); }
inline void qblock_store8(half* p, __m256 v) noexcept
{
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}

inline float qblock_load1(const float* p) noexcept { return *p; }
inline float qblock_load1(const half* p) noexcept { return half_to_float(*p); }

inline void qblock_store1(float* p, float v) noexcept { *p = v; }
inline void qblock_store1(half* p, float v) noexcept { *p = float_to_half(v); }

/// One trans row's k step: its four A vectors against the four decoded B
/// vectors.
#define NNOPS_QBLOCK_DOT_ROW(ACC, ROW)                         \
    do {                                                       \
        const AC* a = A + static_cast<int64_t>(ROW) * lda + k; \
        __m256 t = _mm256_mul_ps(b0, qblock_load8(a));         \
        t = _mm256_fmadd_ps(b1, qblock_load8(a + 8), t);       \
        t = _mm256_fmadd_ps(b2, qblock_load8(a + 16), t);      \
        t = _mm256_fmadd_ps(b3, qblock_load8(a + 24), t);      \
        ACC = _mm256_add_ps(ACC, t);                           \
    } while (0)

// =========================================================================
//  trans: B physically [N][K]
// =========================================================================
//
/// Dot-product form: one n row at a time, applied to every live A row.
///
/// @param C C[m0][n_start]; already offset by the caller.
/// @param A A[m0][0], row stride @p lda.
/// @param B first block of the batch element's [N][K] stream.
template <class BQ, class AC, int MR, bool ZERO>
void mma_qblock_trans(int nc, int kc, AC* NNOPS_RESTRICT C, int ldc, const AC* NNOPS_RESTRICT A,
                      int lda, const uint8_t* NNOPS_RESTRICT B, int64_t row_blocks, int n_start,
                      float alpha, float clamp_min, float clamp_max) noexcept
{
    static_assert(MR >= 1 && MR <= 8, "trans qblock kernel: MR in [1, 8]");

    const int64_t row_bytes = row_blocks * static_cast<int64_t>(BQ::block_bytes);
    const uint8_t* src = B + static_cast<int64_t>(n_start) * row_bytes;

    const __m256 vzero = _mm256_setzero_ps();
    const int nblk = kc / BQ::block_elems;

    for (int n = 0; n < nc; ++n, src += row_bytes) {
        // MR <= 2: one chain per row is latency-bound on the
        // mul -> fma -> fma -> fma -> add sequence once the decode stops
        // covering it, so each row gets four independent chunk chains, reduced
        // once per column. Two rows' worth is all that fits alongside the
        // decoded block; wider panels keep the single chain.
        __m256 q00 = vzero, q01 = vzero, q02 = vzero, q03 = vzero;
        __m256 q10 = vzero, q11 = vzero, q12 = vzero, q13 = vzero;
        __m256 acc0 = vzero, acc1 = vzero, acc2 = vzero, acc3 = vzero;
        __m256 acc4 = vzero, acc5 = vzero, acc6 = vzero, acc7 = vzero;

        int k = 0;
        for (int b = 0; b < nblk; ++b, k += BQ::block_elems) {
            __m256 b0, b1, b2, b3;
            BQ::decode_ps(src + static_cast<int64_t>(b) * BQ::block_bytes, b0, b1, b2, b3);

            if constexpr (MR <= 2) {
#define NNOPS_QBLOCK_CHAINS(Q, ROW)                             \
    do {                                                        \
        const AC* a = A + static_cast<int64_t>(ROW) * lda + k;  \
        Q##0 = _mm256_fmadd_ps(b0, qblock_load8(a), Q##0);      \
        Q##1 = _mm256_fmadd_ps(b1, qblock_load8(a + 8), Q##1);  \
        Q##2 = _mm256_fmadd_ps(b2, qblock_load8(a + 16), Q##2); \
        Q##3 = _mm256_fmadd_ps(b3, qblock_load8(a + 24), Q##3); \
    } while (0)
                NNOPS_QBLOCK_CHAINS(q0, 0);
                if constexpr (MR > 1) {
                    NNOPS_QBLOCK_CHAINS(q1, 1);
                }
#undef NNOPS_QBLOCK_CHAINS
            } else {
                NNOPS_QBLOCK_DOT_ROW(acc0, 0);
                if constexpr (MR > 1) {
                    NNOPS_QBLOCK_DOT_ROW(acc1, 1);
                }
                if constexpr (MR > 2) {
                    NNOPS_QBLOCK_DOT_ROW(acc2, 2);
                }
                if constexpr (MR > 3) {
                    NNOPS_QBLOCK_DOT_ROW(acc3, 3);
                }
                if constexpr (MR > 4) {
                    NNOPS_QBLOCK_DOT_ROW(acc4, 4);
                }
                if constexpr (MR > 5) {
                    NNOPS_QBLOCK_DOT_ROW(acc5, 5);
                }
                if constexpr (MR > 6) {
                    NNOPS_QBLOCK_DOT_ROW(acc6, 6);
                }
                if constexpr (MR > 7) {
                    NNOPS_QBLOCK_DOT_ROW(acc7, 7);
                }
            }
        }

        if constexpr (MR <= 2) {
            acc0 = _mm256_add_ps(_mm256_add_ps(q00, q01), _mm256_add_ps(q02, q03));
            if constexpr (MR > 1) {
                acc1 = _mm256_add_ps(_mm256_add_ps(q10, q11), _mm256_add_ps(q12, q13));
            }
        }

        // Trailing partial block: scalar, at most 31 values.
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
        if (k < kc) {
            float vals[BQ::block_elems];
            BQ::template decode<float>(src + static_cast<int64_t>(nblk) * BQ::block_bytes, vals);
            const int rem = kc - k;
            for (int i = 0; i < rem; ++i) {
                const int kk = k + i;
                const float bv = vals[i];
                t0 += bv * qblock_load1(A + kk);
                if constexpr (MR > 1) {
                    t1 += bv * qblock_load1(A + static_cast<int64_t>(lda) + kk);
                }
                if constexpr (MR > 2) {
                    t2 += bv * qblock_load1(A + 2 * static_cast<int64_t>(lda) + kk);
                }
                if constexpr (MR > 3) {
                    t3 += bv * qblock_load1(A + 3 * static_cast<int64_t>(lda) + kk);
                }
                if constexpr (MR > 4) {
                    t4 += bv * qblock_load1(A + 4 * static_cast<int64_t>(lda) + kk);
                }
                if constexpr (MR > 5) {
                    t5 += bv * qblock_load1(A + 5 * static_cast<int64_t>(lda) + kk);
                }
                if constexpr (MR > 6) {
                    t6 += bv * qblock_load1(A + 6 * static_cast<int64_t>(lda) + kk);
                }
                if constexpr (MR > 7) {
                    t7 += bv * qblock_load1(A + 7 * static_cast<int64_t>(lda) + kk);
                }
            }
        }

        AC* c = C + n;
        auto finish = [&](int row, __m256 acc, float tail) {
            AC* cp = c + static_cast<int64_t>(row) * ldc;
            float v = qblock_hsum_ps(acc) + tail;
            if (alpha != 1.0f) {
                v *= alpha;
            }
            if constexpr (!ZERO) {
                v += qblock_load1(cp);
            }
            qblock_store1(cp, std::min(std::max(v, clamp_min), clamp_max));
        };

        finish(0, acc0, t0);
        if constexpr (MR > 1) {
            finish(1, acc1, t1);
        }
        if constexpr (MR > 2) {
            finish(2, acc2, t2);
        }
        if constexpr (MR > 3) {
            finish(3, acc3, t3);
        }
        if constexpr (MR > 4) {
            finish(4, acc4, t4);
        }
        if constexpr (MR > 5) {
            finish(5, acc5, t5);
        }
        if constexpr (MR > 6) {
            finish(6, acc6, t6);
        }
        if constexpr (MR > 7) {
            finish(7, acc7, t7);
        }
    }
}

#undef NNOPS_QBLOCK_DOT_ROW

// =========================================================================
//  copy: B physically [K][N]
// =========================================================================
//
/// Outer-product form: one 32-wide B block at a time, one A scalar per row.
///
/// @param n_start first column of the tile; must be a multiple of 32, so each
///                decoded block is one panel.
template <class BQ, class AC, int MR, bool ZERO>
void mma_qblock_copy(int nc, int kc, AC* NNOPS_RESTRICT C, int ldc, const AC* NNOPS_RESTRICT A,
                     int lda, const uint8_t* NNOPS_RESTRICT B, int64_t row_blocks, int n_start,
                     float alpha, float clamp_min, float clamp_max) noexcept
{
    static_assert(MR == 1 || MR == 2, "copy qblock kernel: MR in {1, 2}");

    const int64_t row_bytes = row_blocks * static_cast<int64_t>(BQ::block_bytes);
    const int64_t blk0 = n_start / BQ::block_elems;

    const __m256 vlo = _mm256_set1_ps(clamp_min);
    const __m256 vhi = _mm256_set1_ps(clamp_max);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 valpha = _mm256_set1_ps(alpha);
    const bool scaled = (alpha != 1.0f);

    for (int n = 0; n < nc; n += BQ::block_elems) {
        const int width = std::min(BQ::block_elems, nc - n);
        const int64_t blk = blk0 + (n / BQ::block_elems);

        __m256 r0a = vzero, r0b = vzero, r0c = vzero, r0d = vzero;
        __m256 r1a = vzero, r1b = vzero, r1c = vzero, r1d = vzero;

        for (int k = 0; k < kc; ++k) {
            const uint8_t* src = B + static_cast<int64_t>(k) * row_bytes +
                                 blk * static_cast<int64_t>(BQ::block_bytes);
            __m256 b0, b1, b2, b3;
            BQ::decode_ps(src, b0, b1, b2, b3);

            const __m256 va = _mm256_set1_ps(qblock_load1(A + k));
            r0a = _mm256_fmadd_ps(va, b0, r0a);
            r0b = _mm256_fmadd_ps(va, b1, r0b);
            r0c = _mm256_fmadd_ps(va, b2, r0c);
            r0d = _mm256_fmadd_ps(va, b3, r0d);

            if constexpr (MR > 1) {
                const __m256 vb = _mm256_set1_ps(qblock_load1(A + static_cast<int64_t>(lda) + k));
                r1a = _mm256_fmadd_ps(vb, b0, r1a);
                r1b = _mm256_fmadd_ps(vb, b1, r1b);
                r1c = _mm256_fmadd_ps(vb, b2, r1c);
                r1d = _mm256_fmadd_ps(vb, b3, r1d);
            }
        }

        auto emit = [&](int row, __m256 q0, __m256 q1, __m256 q2, __m256 q3) {
            AC* cp = C + static_cast<int64_t>(row) * ldc + n;
            if (width == BQ::block_elems) {
                if (scaled) {
                    q0 = _mm256_mul_ps(q0, valpha);
                    q1 = _mm256_mul_ps(q1, valpha);
                    q2 = _mm256_mul_ps(q2, valpha);
                    q3 = _mm256_mul_ps(q3, valpha);
                }
                if constexpr (!ZERO) {
                    q0 = _mm256_add_ps(q0, qblock_load8(cp + 0));
                    q1 = _mm256_add_ps(q1, qblock_load8(cp + 8));
                    q2 = _mm256_add_ps(q2, qblock_load8(cp + 16));
                    q3 = _mm256_add_ps(q3, qblock_load8(cp + 24));
                }
                qblock_store8(cp + 0, _mm256_min_ps(_mm256_max_ps(q0, vlo), vhi));
                qblock_store8(cp + 8, _mm256_min_ps(_mm256_max_ps(q1, vlo), vhi));
                qblock_store8(cp + 16, _mm256_min_ps(_mm256_max_ps(q2, vlo), vhi));
                qblock_store8(cp + 24, _mm256_min_ps(_mm256_max_ps(q3, vlo), vhi));
            } else {
                float tmp[BQ::block_elems];
                _mm256_storeu_ps(tmp + 0, q0);
                _mm256_storeu_ps(tmp + 8, q1);
                _mm256_storeu_ps(tmp + 16, q2);
                _mm256_storeu_ps(tmp + 24, q3);
                for (int i = 0; i < width; ++i) {
                    float v = tmp[i];
                    if (scaled) {
                        v *= alpha;
                    }
                    if constexpr (!ZERO) {
                        v += qblock_load1(cp + i);
                    }
                    qblock_store1(cp + i, std::min(std::max(v, clamp_min), clamp_max));
                }
            }
        };

        emit(0, r0a, r0b, r0c, r0d);
        if constexpr (MR > 1) {
            emit(1, r1a, r1b, r1c, r1d);
        }
    }
}

} // namespace nnops::backend::cpu::x86_64
