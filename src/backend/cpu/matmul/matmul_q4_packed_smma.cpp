/// @file matmul_q4_packed_smma.cpp
/// @brief AArch64 FEAT_I8MM (SMMLA) Q4 prefill GEMM.
///
/// Same route as matmul_q4_packed.cpp's SDOT kernel: the weight is repacked
/// once per call in 8-column groups (unsigned quants 0..15 plus the f16 d/m
/// header), the activation is quantized to signed q8 blocks. The payload is
/// ordered for SMMLA instead: four 8-k groups per 32-value block, each column's
/// eight k values contiguous, so a 16-byte B fragment is two columns. Two-row
/// A fragments are built on the fly from the row-major q8 scratch. One SMMLA
/// produces a 2x2 int32 result, [r0c0, r0c1, r1c0, r1c1], which is scaled and
/// accumulated per block exactly like the SDOT route.
///
/// Runtime selection: matmul_q4_packed_smma() checks i8mm_enabled(); the
/// shared Q4 packed route falls back to SDOT on cores without FEAT_I8MM or on
/// builds with NNOPS_ENABLE_I8MM=OFF (A76-class targets).

#include "matmul_internal.h"
#include "matmul_helper.h" // i8mm_enabled

#include "backend/cpu/common/scratch.hpp"
#include "backend/cpu/simd_kernel/simd_epilogue.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "nnops/detail/simd/vec_i8x32.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace nnops::backend::cpu {

#if defined(NNOPS_ARCH_AARCH64) && defined(NNOPS_ARCH_I8MM)

#include <arm_neon.h>

namespace {

using nnops::backend::cpu::half;

constexpr int kBlock = 32;
constexpr int kMR = 6;

template <class T> inline float to_f(T v) noexcept
{
    return simd::s_load(&v);
}
template <class T> inline T from_f(float v) noexcept
{
    if constexpr (std::is_same_v<T, half>) {
        return nnops::backend::cpu::float_to_half(v);
    } else {
        return v;
    }
}

template <bool Q41>
struct PackedQ4S {
    static constexpr size_t kHeader = Q41 ? 32 : 16;
    static constexpr size_t kStride = kHeader + 256;
};

/// Repack one 8-column group of raw Q4 blocks into 8-k fragments:
///   header: d f16[8] (Q4_1 also m f16[8])
///   payload: 4 k-groups x 8 columns x 8 k bytes (signed centered q-8).
/// The group's records are written contiguously and immediately consumed by
/// the same worker, so the packed blob stays in that worker's cache instead of
/// round-tripping through memory.
template <bool Q41>
void pack_one_group_smma(const uint8_t* b_data, int64_t row_bytes,
                         int64_t blk_bytes, int64_t N, int64_t nb,
                         int64_t group, uint8_t* gdst)
{
    constexpr size_t kHeader = PackedQ4S<Q41>::kHeader;
    constexpr size_t kStride = PackedQ4S<Q41>::kStride;
    const int64_t n0 = group * 8;
    for (int64_t b = 0; b < nb; ++b) {
        uint8_t* const dst = gdst + b * kStride;
        uint8_t* const hdr = dst;
        uint8_t* const pay = dst + kHeader;
        for (int c = 0; c < 8; ++c) {
            const int64_t n = n0 + c;
            if (n >= N) {
                hdr[c * 2] = 0;
                hdr[c * 2 + 1] = 0;
                if constexpr (Q41) {
                    hdr[16 + c * 2] = 0;
                    hdr[16 + c * 2 + 1] = 0;
                }
                for (int h = 0; h < 4; ++h) {
                    std::memset(pay + h * 64 + c * 8, 0, 8);
                }
                continue;
            }
            const uint8_t* const raw =
                b_data + n * row_bytes + b * blk_bytes;
            std::memcpy(hdr + c * 2, raw, 2);
            if constexpr (Q41) {
                std::memcpy(hdr + 16 + c * 2, raw + 2, 2);
            }
            // Signed centered quants q-8: both operands of SMMLA are signed,
            // so Q4_0's -8*sum(a) bias term disappears.
            const simd::v_s8x32 q =
                simd::v_unpack_q4_s8x32(raw, Q41 ? 4 : 2);
            alignas(32) int8_t qv[32];
            simd::v_store_s8x32(qv, q);
            for (int h = 0; h < 4; ++h) {
                std::memcpy(pay + h * 64 + c * 8, qv + h * 8, 8);
            }
        }
    }
}

/// Repack one 8-column group from the compact packed decode blob into the
/// SMMLA per-worker group layout. The header is byte-identical (fp16 d[8], and
/// m[8] for Q4_1); the compact 16-byte nibble groups become signed centered
/// q-8 fragments, zipped into each h's [column][8 k] bytes.
template <bool Q41>
void unpack_one_group_from_blob_smma(const uint8_t* src, uint8_t* dst,
                                     int64_t nb)
{
    constexpr size_t kHeader = PackedQ4S<Q41>::kHeader;
    constexpr size_t kStride = PackedQ4S<Q41>::kStride;
    constexpr size_t kCompact = Q41 ? 160 : 144;
    static_assert(kCompact == kHeader + 128);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t eight = vdupq_n_u8(8);
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* const sb = src + b * kCompact;
        uint8_t* const db = dst + b * kStride;
        std::memcpy(db, sb, kHeader);
        const uint8_t* const sp = sb + kHeader;
        uint8_t* const dp = db + kHeader;
        for (int h = 0; h < 4; ++h) {
            const uint8x16_t q0 = vld1q_u8(sp + (2 * h) * 16);
            const uint8x16_t q1 = vld1q_u8(sp + (2 * h + 1) * 16);
            const uint8x16_t e_lo = vsubq_u8(vandq_u8(q0, m0f), eight);
            const uint8x16_t e_hi = vsubq_u8(vshrq_n_u8(q0, 4), eight);
            const uint8x16_t o_lo = vsubq_u8(vandq_u8(q1, m0f), eight);
            const uint8x16_t o_hi = vsubq_u8(vshrq_n_u8(q1, 4), eight);
            const uint32x4_t el = vreinterpretq_u32_u8(e_lo);
            const uint32x4_t ol = vreinterpretq_u32_u8(o_lo);
            const uint32x4_t eh = vreinterpretq_u32_u8(e_hi);
            const uint32x4_t oh = vreinterpretq_u32_u8(o_hi);
            uint8_t* const hp = dp + h * 64;
            vst1q_u8(hp + 0, vreinterpretq_u8_u32(vzip1q_u32(el, ol)));
            vst1q_u8(hp + 16, vreinterpretq_u8_u32(vzip2q_u32(el, ol)));
            vst1q_u8(hp + 32, vreinterpretq_u8_u32(vzip1q_u32(eh, oh)));
            vst1q_u8(hp + 48, vreinterpretq_u8_u32(vzip2q_u32(eh, oh)));
        }
    }
}

/// Quantize activation rows to signed q8 blocks plus per-block scale and
/// signed block sum (the latter feeds the Q4_0 -8d and Q4_1 m bias terms).
template <class T, bool Q41>
void quantize_act_smma(const T* a, int64_t lda, int64_t M, int64_t K,
                       int8_t* aq, float* da, float* sum_ac,
                       const ComputeContext& ctx)
{
    const int64_t nb = K / kBlock;
    const auto row = [&](int64_t m) {
        const T* const src = a + m * lda;
        int8_t* const dst = aq;
        float* const drow = da + m * nb;
        float* const srow = sum_ac + m * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const T* const xp = src + b * kBlock;
            const simd::v_f32x8 x0 = simd::v_load_f32(xp + 0);
            const simd::v_f32x8 x1 = simd::v_load_f32(xp + 8);
            const simd::v_f32x8 x2 = simd::v_load_f32(xp + 16);
            const simd::v_f32x8 x3 = simd::v_load_f32(xp + 24);
            simd::v_f32x8 am = simd::v_max(simd::v_abs(x0), simd::v_abs(x1));
            am = simd::v_max(am, simd::v_abs(x2));
            am = simd::v_max(am, simd::v_abs(x3));
            const float amax = simd::v_reduce_max(am);
            const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
            const simd::v_f32x8 vinv =
                simd::v_set1_f32x8(scale > 0.0f ? 1.0f / scale : 0.0f);
            const simd::v_i32x8 q0 =
                simd::v_cvt_f32_i32x8_rne(simd::v_mul(x0, vinv));
            const simd::v_i32x8 q1 =
                simd::v_cvt_f32_i32x8_rne(simd::v_mul(x1, vinv));
            const simd::v_i32x8 q2 =
                simd::v_cvt_f32_i32x8_rne(simd::v_mul(x2, vinv));
            const simd::v_i32x8 q3 =
                simd::v_cvt_f32_i32x8_rne(simd::v_mul(x3, vinv));
            const simd::v_s8x32 packed =
                simd::v_pack_i32_to_s8x32(q0, q1, q2, q3);
            if constexpr (Q41) {
                srow[b] = static_cast<float>(simd::v_sum_s8x32(packed));
            } else {
                (void)srow;
            }
            // SMMLA A layout: [k8 group][row][8] bytes, so a two-row fragment
            // is one contiguous 16-byte load.
            const int64_t gbase = b * 4;
            int8_t* const base = dst + static_cast<size_t>(gbase) * M * 8;
            vst1_s8(base + (0 * M + m) * 8, vget_low_s8(packed.lo));
            vst1_s8(base + (1 * M + m) * 8, vget_high_s8(packed.lo));
            vst1_s8(base + (2 * M + m) * 8, vget_low_s8(packed.hi));
            vst1_s8(base + (3 * M + m) * 8, vget_high_s8(packed.hi));
            drow[b] = scale;
        }
    };
    if (M == 1) {
        row(0);
    } else {
        ctx.cpu.run(0, M, row);
    }
}

/// One ROWS x 8-column output block across K using SMMLA. ROWS <= 4; an odd
/// last row uses a zeroed second row in its A fragment.
template <class T, bool Q41, int ROWS>
__attribute__((target("i8mm")))
void q4_smma_block(int64_t m0, int64_t group, int64_t N, int64_t M,
                   int64_t nb, const int8_t* aq, const float* da,
                   const float* sum_ac, const uint8_t* blob, int64_t stride,
                   T* out, int64_t ldc, const T* bias,
                   const MatMulAttributes& attrs, bool residual_pre)
{
    constexpr size_t kHeader = PackedQ4S<Q41>::kHeader;
    constexpr int P = (ROWS + 1) / 2;
    float32x4_t facc[P][4];
    for (int p = 0; p < P; ++p) {
        for (int j = 0; j < 4; ++j) {
            facc[p][j] = vdupq_n_f32(0.0f);
        }
    }
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* const base = blob + b * stride;
        const uint8_t* const hdr = base;
        const uint8_t* const pay = base + kHeader;
        int32x4_t bacc[P][4];
        for (int p = 0; p < P; ++p) {
            for (int j = 0; j < 4; ++j) {
                bacc[p][j] = vdupq_n_s32(0);
            }
        }
        for (int h = 0; h < 4; ++h) {
            const uint8_t* const ph = pay + h * 64;
            const int8x16_t vb0 = vld1q_s8(reinterpret_cast<const int8_t*>(ph + 0));
            const int8x16_t vb1 = vld1q_s8(reinterpret_cast<const int8_t*>(ph + 16));
            const int8x16_t vb2 = vld1q_s8(reinterpret_cast<const int8_t*>(ph + 32));
            const int8x16_t vb3 = vld1q_s8(reinterpret_cast<const int8_t*>(ph + 48));
            int8x16_t va[P];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const int r0 = 2 * p;
                const int r1 = 2 * p + 1;
                const int8_t* const a0 = aq + (static_cast<size_t>(b * 4 + h) * M +
                                               (m0 + r0)) * 8;
                if (r1 < ROWS) {
                    va[p] = vld1q_s8(a0);
                } else {
                    va[p] = vcombine_s8(vld1_s8(a0), vdup_n_s8(0));
                }
            }
#pragma unroll
            for (int p = 0; p < P; ++p) {
                bacc[p][0] = vmmlaq_s32(bacc[p][0], va[p], vb0);
                bacc[p][1] = vmmlaq_s32(bacc[p][1], va[p], vb1);
                bacc[p][2] = vmmlaq_s32(bacc[p][2], va[p], vb2);
                bacc[p][3] = vmmlaq_s32(bacc[p][3], va[p], vb3);
            }
        }
        const float32x4_t dl = vcvt_f32_f16(
            vld1_f16(reinterpret_cast<const float16_t*>(hdr)));
        const float32x4_t dh = vcvt_f32_f16(
            vld1_f16(reinterpret_cast<const float16_t*>(hdr + 8)));
        float32x4_t dcol[4];
        dcol[0] = vcombine_f32(vget_low_f32(dl), vget_low_f32(dl));
        dcol[1] = vcombine_f32(vget_high_f32(dl), vget_high_f32(dl));
        dcol[2] = vcombine_f32(vget_low_f32(dh), vget_low_f32(dh));
        dcol[3] = vcombine_f32(vget_high_f32(dh), vget_high_f32(dh));
        float32x4_t mcol[4];
        if constexpr (Q41) {
            // Centered quants q-8: d*q + m = d*(q-8) + (8d + m).
            const float32x4_t ml = vcvt_f32_f16(
                vld1_f16(reinterpret_cast<const float16_t*>(hdr + 16)));
            const float32x4_t mh = vcvt_f32_f16(
                vld1_f16(reinterpret_cast<const float16_t*>(hdr + 24)));
            const float32x4_t eight = vdupq_n_f32(8.0f);
            mcol[0] = vfmaq_f32(vcombine_f32(vget_low_f32(ml), vget_low_f32(ml)),
                                dcol[0], eight);
            mcol[1] = vfmaq_f32(vcombine_f32(vget_high_f32(ml), vget_high_f32(ml)),
                                dcol[1], eight);
            mcol[2] = vfmaq_f32(vcombine_f32(vget_low_f32(mh), vget_low_f32(mh)),
                                dcol[2], eight);
            mcol[3] = vfmaq_f32(vcombine_f32(vget_high_f32(mh), vget_high_f32(mh)),
                                dcol[3], eight);
        }
        for (int p = 0; p < P; ++p) {
            const int r0 = 2 * p;
            const int r1 = 2 * p + 1;
            const float d0 = da[(m0 + r0) * nb + b];
            const float d1 = (r1 < ROWS) ? da[(m0 + r1) * nb + b] : 0.0f;
            const float32x4_t rs =
                vcombine_f32(vdup_n_f32(d0), vdup_n_f32(d1));
            float32x4_t sr = vdupq_n_f32(0.0f);
            if constexpr (Q41) {
                const float s0 = sum_ac[(m0 + r0) * nb + b];
                const float s1 = (r1 < ROWS) ? sum_ac[(m0 + r1) * nb + b] : 0.0f;
                sr = vcombine_f32(vdup_n_f32(s0), vdup_n_f32(s1));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float32x4_t dotf = vcvtq_f32_s32(bacc[p][j]);
                float32x4_t val;
                if constexpr (Q41) {
                    const float32x4_t biasv = vmulq_f32(mcol[j], sr);
                    val = vfmaq_f32(biasv, dotf, dcol[j]);
                } else {
                    val = vmulq_f32(dotf, dcol[j]);
                }
                facc[p][j] = vfmaq_f32(facc[p][j], val, rs);
            }
        }
    }
    const int64_t n0 = group * 8;
    const int64_t ncols = std::min<int64_t>(8, N - n0);
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int r0 = 2 * p;
        const int r1 = 2 * p + 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float vals[4];
            vst1q_f32(vals, facc[p][j]);
            const int64_t col0 = 2 * j;
            if (col0 >= ncols) {
                continue;
            }
            const int64_t cols_here = std::min<int64_t>(2, ncols - col0);
            for (int64_t cc = 0; cc < cols_here; ++cc) {
                const int64_t col = col0 + cc;
                if (r0 < ROWS) {
                    T* const crow = out + (m0 + r0) * ldc + n0 + col;
                    float v = vals[cc];
                    if (residual_pre) {
                        v += to_f<T>(crow[0]);
                    }
                    if (bias != nullptr) {
                        v += to_f<T>(bias[n0 + col]);
                    }
                    if (epilogue_is_active(attrs.epilogue)) {
                        v = apply_epilogue(attrs.epilogue, v);
                    }
                    crow[0] = from_f<T>(v);
                }
                if (r1 < ROWS) {
                    T* const crow = out + (m0 + r1) * ldc + n0 + col;
                    float v = vals[2 + cc];
                    if (residual_pre) {
                        v += to_f<T>(crow[0]);
                    }
                    if (bias != nullptr) {
                        v += to_f<T>(bias[n0 + col]);
                    }
                    if (epilogue_is_active(attrs.epilogue)) {
                        v = apply_epilogue(attrs.epilogue, v);
                    }
                    crow[0] = from_f<T>(v);
                }
            }
        }
    }
}

template <class T, bool Q41>
bool run_smma(const MatMulAttributes& attrs, TensorView& output,
              const TensorView& a, const TensorView& b,
              const TensorView* bias, const ComputeContext& ctx)
{
    constexpr size_t kStride = PackedQ4S<Q41>::kStride;
    const int64_t M = a.shape(a.rank() - 2);
    const int64_t K = a.shape(a.rank() - 1);
    const int64_t N = b.shape(0);
    const int64_t nb = K / kBlock;
    const int blk_bytes = Q41 ? 20 : 18;
    const bool packed_b = b.layout() == TensorLayout::PackedB;
    const int64_t row_blocks = packed_b ? nb : b.row_stride_elems();
    const int64_t row_bytes = (row_blocks > 0 ? row_blocks : nb) * blk_bytes;
    const int64_t groups = (N + 7) / 8;

    // One packed group per worker slot, recycled across that worker's tasks.
    // This replaces the whole-matrix transient blob: the pack write and the
    // kernel read stay in cache, and the scratch shrinks from all groups to
    // one group per participant.
    const int workers = std::max(1, ctx.cpu.worker_count());
    const size_t slot_bytes = static_cast<size_t>(nb) * kStride;
    const size_t blob_bytes = static_cast<size_t>(workers) * slot_bytes;
    const size_t aq_bytes =
        (static_cast<size_t>(M) * static_cast<size_t>(K) + 63) & ~size_t{63};
    const size_t meta_elems = static_cast<size_t>(M) * static_cast<size_t>(nb);
    const size_t meta_bytes = (meta_elems * sizeof(float) + 63) & ~size_t{63};
    const size_t total = blob_bytes + aq_bytes + meta_bytes * 2;
    ScratchPtr scratch;
    if (!scratch.reset(ctx, total)) {
        return false;
    }
    auto* const base = static_cast<uint8_t*>(scratch.get());
    uint8_t* const blob = base;
    auto* const aq = reinterpret_cast<int8_t*>(base + blob_bytes);
    auto* const da = reinterpret_cast<float*>(base + blob_bytes + aq_bytes);
    auto* const sum_ac = reinterpret_cast<float*>(
        base + blob_bytes + aq_bytes + meta_bytes);

    quantize_act_smma<T, Q41>(a.ptr<T>(), a.row_stride_elems(), M, K, aq, da,
                              sum_ac, ctx);

    T* const out = output.ptr<T>();
    const int64_t ldc = output.row_stride_elems();
    const T* const bias_data = bias != nullptr ? bias->ptr<T>() : nullptr;
    const bool residual_pre = attrs.residual_pre_activation;
    const uint8_t* const b_data = b.ptr<uint8_t>();
    int64_t m_splits = 1;
    if (groups < static_cast<int64_t>(workers) * 2) {
        const int64_t want =
            (static_cast<int64_t>(workers) * 2 + groups - 1) / groups;
        const int64_t max_splits = (M + kMR - 1) / kMR;
        m_splits = std::clamp<int64_t>(want, 1, std::max<int64_t>(1, max_splits));
    }
    int64_t mt = (M + m_splits - 1) / m_splits;
    mt = (mt + kMR - 1) / kMR * kMR;
    m_splits = (M + mt - 1) / mt;
    const int64_t tasks = groups * m_splits;
    ctx.cpu.run(0, tasks, [&](int64_t task) {
        const int64_t group = task / m_splits;
        const int64_t msplit = task % m_splits;
        int slot = ctx.cpu.current_thread_id();
        if (slot < 0 || slot >= workers) {
            slot = 0;
        }
        uint8_t* const group_blob = blob + static_cast<size_t>(slot) * slot_bytes;
        if (packed_b) {
            const size_t compact_stride =
                q4_decode_blob_group_bytes(Q41 ? DataType::q4_1 : DataType::q4_0);
            unpack_one_group_from_blob_smma<Q41>(
                b_data + static_cast<size_t>(group * nb) * compact_stride,
                group_blob, nb);
        } else {
            pack_one_group_smma<Q41>(b_data, row_bytes, blk_bytes, N, nb, group,
                                     group_blob);
        }
        const int64_t m_start = msplit * mt;
        const int64_t m_end = std::min<int64_t>(m_start + mt, M);
        for (int64_t m0 = m_start; m0 < m_end; m0 += kMR) {
            const int tail = static_cast<int>(std::min<int64_t>(kMR, m_end - m0));
            if (tail == kMR) {
                q4_smma_block<T, Q41, kMR>(
                    m0, group, N, M, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            } else if (tail == 5) {
                q4_smma_block<T, Q41, 5>(
                    m0, group, N, M, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            } else if (tail == 4) {
                q4_smma_block<T, Q41, 4>(
                    m0, group, N, M, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            } else if (tail == 3) {
                q4_smma_block<T, Q41, 3>(
                    m0, group, N, M, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            } else if (tail == 2) {
                q4_smma_block<T, Q41, 2>(
                    m0, group, N, M, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            } else {
                q4_smma_block<T, Q41, 1>(
                    m0, group, N, M, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            }
        }
    });
    return true;
}

}  // namespace

bool matmul_q4_packed_smma(const MatMulAttributes& attrs, TensorView& output,
                           std::span<const TensorView> inputs,
                           const ComputeContext& ctx)
{
    // Runtime gate: the same binary carries both kernels; FEAT_I8MM picks
    // SMMLA and every other core falls back to the SDOT packed route.
    static const bool smma_disabled = [] {
        const char* s = std::getenv("NNOPS_DISABLE_SMMA");
        return s != nullptr && std::atoi(s) != 0;
    }();
    if (smma_disabled || !i8mm_enabled()) {
        return false;
    }
    const TensorView& a = inputs[0];
    const TensorView& b = inputs[1];
    const DataType dt = a.data_type();
    const DataType bdt = b.data_type();
    const TensorView* bias = nullptr;
    if (inputs.size() > 2 && !inputs[2].is_empty()) {
        bias = &inputs[2];
    }
    const bool q41 = bdt == DataType::q4_1;
    if (dt == DataType::f16) {
        return q41 ? run_smma<half, true>(attrs, output, a, b, bias, ctx)
                   : run_smma<half, false>(attrs, output, a, b, bias, ctx);
    }
    return q41 ? run_smma<float, true>(attrs, output, a, b, bias, ctx)
               : run_smma<float, false>(attrs, output, a, b, bias, ctx);
}

#else

bool matmul_q4_packed_smma(const MatMulAttributes&, TensorView&,
                           std::span<const TensorView>,
                           const ComputeContext&)
{
    return false;
}

#endif

}  // namespace nnops::backend::cpu
