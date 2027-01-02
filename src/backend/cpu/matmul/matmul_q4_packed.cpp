/// @file matmul_q4_packed.cpp
/// @brief Column-vectorized Q4_0/Q4_1 prefill GEMM, shared across CPU targets.
///
/// The raw block stream is repacked once per call into 8-column interleaved
/// signed bytes: 8 groups (4 k-values per lane) of 32 bytes plus a small header
/// (column scales and bias sums). The kernel then computes 8 output columns in
/// one vector per row, so the per-block scale and offset finalize runs once per
/// 8 columns instead of once per column. The SIMD layer (vec_i8x32.hpp) maps
/// v_dpbusd to AVX2/VNNI on x86_64, NEON SDOT on AArch64, and portable loops
/// elsewhere; this file contains no architecture switches.
///
/// Only transposed B ([N][K], Linear's weight layout), f32/f16 activations and
/// K a multiple of 32 take this route. It is intended for the prefill shape
/// (M >= 16); decode keeps the raw-block dot route.

#include "matmul_internal.h"

#include "backend/cpu/common/scratch.hpp"
#include "backend/cpu/simd_kernel/simd_epilogue.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "nnops/detail/simd/vec_i8x32.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace nnops::backend::cpu {

namespace {

using nnops::backend::cpu::half;

constexpr int kBlock = 32;
constexpr int kMR = 4;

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
struct PackedQ4 {
    static constexpr size_t kHeader = Q41 ? 32 : 16;
    static constexpr size_t kStride = kHeader + 256;
};

/// Repack one 8-column group of the raw [N][K] block stream. Each (group,
/// block) record carries d f16[8] (and Q4_1's m f16[8]) plus 8 groups of 32
/// unsigned bytes (lane c = column n0 + c, 4 k-values along the lane). The
/// records are written contiguously for the calling worker and consumed from
/// cache immediately by the same task.
template <bool Q41>
void pack_one_group(const uint8_t* b_data, int64_t row_bytes,
                    int64_t blk_bytes, int64_t N, int64_t nb,
                    int64_t group, uint8_t* gdst)
{
    constexpr size_t kHeader = PackedQ4<Q41>::kHeader;
    constexpr size_t kStride = PackedQ4<Q41>::kStride;
    const int64_t n0 = group * 8;
    for (int64_t b = 0; b < nb; ++b) {
        uint8_t* const dst = gdst + b * kStride;
        uint8_t* const hdr = dst;
        uint8_t* const pay = dst + kHeader;
        simd::v_i32x8 cols[8];
        for (int c = 0; c < 8; ++c) {
            const int64_t n = n0 + c;
            if (n >= N) {
                cols[c] = simd::v_zero_i32x8();
                hdr[c * 2] = 0;
                hdr[c * 2 + 1] = 0;
                if constexpr (Q41) {
                    hdr[16 + c * 2] = 0;
                    hdr[16 + c * 2 + 1] = 0;
                }
                continue;
            }
            const uint8_t* const raw =
                b_data + n * row_bytes + b * blk_bytes;
            std::memcpy(hdr + c * 2, raw, 2);
            if constexpr (Q41) {
                std::memcpy(hdr + 16 + c * 2, raw + 2, 2);
                cols[c] = simd::v_u8x32_as_i32x8(
                    simd::v_unpack_q4_u8x32(raw, 4));
            } else {
                cols[c] = simd::v_u8x32_as_i32x8(
                    simd::v_unpack_q4_u8x32(raw, 2));
            }
        }
        simd::v_transpose_8x8_i32(cols);
        for (int g = 0; g < 8; ++g) {
            simd::v_store_s8x32(
                reinterpret_cast<int8_t*>(pay + g * 32),
                simd::v_i32x8_as_s8x32(cols[g]));
        }
    }
}

/// Repack one 8-column group from the compact packed decode blob into the
/// SDOT per-worker group layout: header is byte-identical, and each 16-byte
/// compact nibble group unpacks straight to the 32-byte unsigned quant vector
/// the lane-dot kernel reads.
template <bool Q41>
void unpack_one_group_from_blob(const uint8_t* src, uint8_t* dst, int64_t nb)
{
    constexpr size_t kHeader = PackedQ4<Q41>::kHeader;
    constexpr size_t kStride = PackedQ4<Q41>::kStride;
    constexpr size_t kCompact = Q41 ? 160 : 144;
    static_assert(kCompact == kHeader + 128);
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* const sb = src + b * kCompact;
        uint8_t* const db = dst + b * kStride;
        std::memcpy(db, sb, kHeader);
        const uint8_t* const sp = sb + kHeader;
        uint8_t* const dp = db + kHeader;
        for (int g = 0; g < 8; ++g) {
            const simd::v_u8x32 w = simd::v_unpack_q4_u8x32(sp + g * 16, 0);
            simd::v_store_s8x32(
                reinterpret_cast<int8_t*>(dp + g * 32),
                simd::v_i32x8_as_s8x32(simd::v_u8x32_as_i32x8(w)));
        }
    }
}

/// Quantize activation rows to unsigned q8 blocks (signed q8 + 128) plus the
/// per-block scale; Q4_1 also records the signed quantized block sum.
template <class T, bool Q41>
void quantize_act(const T* a, int64_t lda, int64_t M, int64_t K, int8_t* aq,
                  float* da, float* sum_ac, const ComputeContext& ctx)
{
    const int64_t nb = K / kBlock;
    const auto row = [&](int64_t m) {
        const T* const src = a + m * lda;
        int8_t* const dst = aq + m * K;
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
            srow[b] = static_cast<float>(simd::v_sum_s8x32(packed));
            simd::v_store_s8x32(dst + b * kBlock, packed);
            drow[b] = scale;
        }
    };
    if (M == 1) {
        row(0);
    } else {
        ctx.cpu.run(0, M, row);
    }
}

/// One ROWS x 8-column output block across the whole K, accumulate in
/// registers for the 8 columns at once and write the epilogue result.
template <class T, bool Q41, int ROWS>
void q4_pack_block(int64_t m0, int64_t group, int64_t N, int64_t K,
                   int64_t nb, const int8_t* aq, const float* da,
                   const float* sum_ac, const uint8_t* blob, int64_t stride,
                   T* out, int64_t ldc, const T* bias,
                   const MatMulAttributes& attrs, bool residual_pre)
{
    constexpr size_t kHeader = PackedQ4<Q41>::kHeader;
    simd::v_f32x8 acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = simd::v_zero_f32x8();
    }
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* const base = blob + b * stride;
        const uint8_t* const hdr = base;
        const uint8_t* const pay = base + kHeader;
        simd::v_s8x32 arow[ROWS];
        simd::v_i32x8 dot[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            arow[r] = simd::v_load_s8x32(
                aq + (m0 + r) * K + b * kBlock);
            dot[r] = simd::v_zero_i32x8();
        }
        const auto group = [&]<int G>() {
            const simd::v_u8x32 w = simd::v_load_u8x32(pay + G * 32);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                dot[r] = simd::v_dpbusd_lane<G>(dot[r], w, arow[r]);
            }
        };
        group.template operator()<0>();
        group.template operator()<1>();
        group.template operator()<2>();
        group.template operator()<3>();
        group.template operator()<4>();
        group.template operator()<5>();
        group.template operator()<6>();
        group.template operator()<7>();
        const simd::v_f32x8 vd =
            simd::v_load_f32(reinterpret_cast<const half*>(hdr));
        simd::v_f32x8 mv = simd::v_mul(vd, simd::v_set1_f32x8(-8.0f));
        if constexpr (Q41) {
            mv = simd::v_load_f32(reinterpret_cast<const half*>(hdr + 16));
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const simd::v_f32x8 f = simd::v_cvt_i32_f32x8(dot[r]);
            const simd::v_f32x8 bias = simd::v_mul(
                mv, simd::v_set1_f32x8(sum_ac[(m0 + r) * nb + b]));
            const simd::v_f32x8 val = simd::v_fmadd(f, vd, bias);
            acc[r] = simd::v_fmadd(
                val, simd::v_set1_f32x8(da[(m0 + r) * nb + b]), acc[r]);
        }
    }
    const int64_t n0 = group * 8;
    const int64_t ncols = std::min<int64_t>(8, N - n0);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float vals[8];
        simd::v_store(vals, acc[r]);
        T* const crow = out + (m0 + r) * ldc + n0;
        for (int64_t c = 0; c < ncols; ++c) {
            float v = vals[c];
            if (residual_pre) {
                v += to_f<T>(crow[c]);
            }
            if (bias != nullptr) {
                v += to_f<T>(bias[n0 + c]);
            }
            if (epilogue_is_active(attrs.epilogue)) {
                v = apply_epilogue(attrs.epilogue, v);
            }
            crow[c] = from_f<T>(v);
        }
    }
}

template <class T, bool Q41>
bool run_packed(const MatMulAttributes& attrs, TensorView& output,
                const TensorView& a, const TensorView& b,
                const TensorView* bias, const ComputeContext& ctx)
{
    constexpr size_t kStride = PackedQ4<Q41>::kStride;
    const int64_t M = a.shape(a.rank() - 2);
    const int64_t K = a.shape(a.rank() - 1);
    const int64_t N = b.shape(0);
    const int64_t nb = K / kBlock;
    const int blk_bytes = Q41 ? 20 : 18;
    const bool packed_b = b.layout() == TensorLayout::PackedB;
    const int64_t row_blocks = packed_b ? nb : b.row_stride_elems();
    const int64_t row_bytes = (row_blocks > 0 ? row_blocks : nb) * blk_bytes;
    const int64_t groups = (N + 7) / 8;

    // One packed group per worker slot, recycled across that worker's tasks:
    // the pack write and kernel read stay in cache and the scratch is one
    // group per participant instead of the whole matrix.
    const int workers = std::max(1, ctx.cpu.worker_count());
    const size_t slot_bytes = static_cast<size_t>(nb) * kStride;
    const size_t blob_bytes = static_cast<size_t>(workers) * slot_bytes;
    const size_t aq_bytes =
        (static_cast<size_t>(M) * static_cast<size_t>(K) + 63) & ~size_t{63};
    const size_t meta_elems = static_cast<size_t>(M) * static_cast<size_t>(nb);
    const size_t da_bytes = ((meta_elems * sizeof(float) + 63) & ~size_t{63});
    const size_t sum_bytes = da_bytes;
    const size_t total = blob_bytes + aq_bytes + da_bytes + sum_bytes;
    ScratchPtr scratch;
    if (!scratch.reset(ctx, total)) {
        return false;
    }
    auto* const base = static_cast<uint8_t*>(scratch.get());
    uint8_t* const blob = base;
    auto* const aq = reinterpret_cast<int8_t*>(base + blob_bytes);
    auto* const da = reinterpret_cast<float*>(base + blob_bytes + aq_bytes);
    auto* const sum_ac = reinterpret_cast<float*>(
        base + blob_bytes + aq_bytes + da_bytes);

    quantize_act<T, Q41>(a.ptr<T>(), a.row_stride_elems(), M, K, aq, da,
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
        uint8_t* const group_blob =
            blob + static_cast<size_t>(slot) * slot_bytes;
        if (packed_b) {
            const size_t compact_stride =
                q4_decode_blob_group_bytes(Q41 ? DataType::q4_1 : DataType::q4_0);
            unpack_one_group_from_blob<Q41>(
                b_data + static_cast<size_t>(group * nb) * compact_stride,
                group_blob, nb);
        } else {
            pack_one_group<Q41>(b_data, row_bytes, blk_bytes, N, nb, group,
                                group_blob);
        }
        const int64_t m_start = msplit * mt;
        const int64_t m_end = std::min<int64_t>(m_start + mt, M);
        for (int64_t m0 = m_start; m0 < m_end; m0 += kMR) {
            const int tail = static_cast<int>(std::min<int64_t>(kMR, m_end - m0));
            if (tail == kMR) {
                q4_pack_block<T, Q41, kMR>(
                    m0, group, N, K, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            } else if (tail == 3) {
                q4_pack_block<T, Q41, 3>(
                    m0, group, N, K, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            } else if (tail == 2) {
                q4_pack_block<T, Q41, 2>(
                    m0, group, N, K, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            } else {
                q4_pack_block<T, Q41, 1>(
                    m0, group, N, K, nb, aq, da, sum_ac, group_blob, kStride,
                    out, ldc, bias_data, attrs, residual_pre);
            }
        }
    });
    return true;
}

}  // namespace

bool matmul_q4_packed(const MatMulAttributes& attrs, TensorView& output,
                      std::span<const TensorView> inputs,
                      const ComputeContext& ctx)
{
    const TensorView& a = inputs[0];
    const TensorView& b = inputs[1];
    const DataType dt = a.data_type();
    const DataType bdt = b.data_type();
    if (dt != DataType::f16 && dt != DataType::f32) {
        return false;
    }
    if (!is_q4_block_dtype(bdt)) {
        return false;
    }
    const bool packed_b = b.layout() == TensorLayout::PackedB;
    if (!packed_b && b.layout() != TensorLayout::Dense) {
        return false;
    }
    if (attrs.transpose_a || !attrs.transpose_b || attrs.alpha != 1.0f ||
        attrs.beta != 0.0f) {
        return false;
    }
    if (b.rank() != 2 || a.rank() < 2) {
        return false;
    }
    const int64_t K = a.shape(a.rank() - 1);
    const int64_t N = b.shape(0);
    const int64_t M = a.shape(a.rank() - 2);
    if (M <= 0 || N <= 0 || K <= 0 || K % kBlock != 0 ||
        (!packed_b && K < 256)) {
        return false;
    }
    if (packed_b && (N % 8) != 0) {
        return false;
    }
    for (int64_t d = 0; d + 2 < a.rank(); ++d) {
        if (a.shape(d) != 1) {
            return false;
        }
    }
    if (a.rank() != output.rank() || output.data_type() != a.data_type() ||
        output.shape(output.rank() - 1) != N) {
        return false;
    }
    for (int64_t d = 0; d + 1 < a.rank(); ++d) {
        if (a.shape(d) != output.shape(d)) {
            return false;
        }
    }
    const TensorView* bias = nullptr;
    if (inputs.size() > 2 && !inputs[2].is_empty()) {
        if (inputs[2].data_type() != dt || inputs[2].numel() < N) {
            return false;
        }
        bias = &inputs[2];
    }
    const bool q41 = bdt == DataType::q4_1;
    // AArch64 FEAT_I8MM builds run the SMMLA twin when the core reports it;
    // otherwise (or on every other target) the SDOT/AVX2 kernel below runs.
    if (matmul_q4_packed_smma(attrs, output, inputs, ctx)) {
        return true;
    }
    if (dt == DataType::f16) {
        return q41 ? run_packed<half, true>(attrs, output, a, b, bias, ctx)
                   : run_packed<half, false>(attrs, output, a, b, bias, ctx);
    }
    return q41 ? run_packed<float, true>(attrs, output, a, b, bias, ctx)
               : run_packed<float, false>(attrs, output, a, b, bias, ctx);
}

}  // namespace nnops::backend::cpu
