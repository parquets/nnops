/// @file matmul_q4_decode.cpp
/// @brief Column-vectorized single-row Q4 decode (M = 1), shared across CPU
///        targets.
///
/// A decode token is memory-bound, so the raw Q4 blocks are read in place for
/// 8 output columns at a time: the eight columns' nibble blocks are unpacked to
/// unsigned bytes and transposed in registers into 8 groups of 8-column x 4-k
/// vectors, then dotted against the signed q8 activation row with the generic
/// lane-dot SIMD primitive (AVX2/VNNI on x86_64, SDOT on AArch64, portable
/// otherwise). The per-block scale/bias finalize runs once per 8 columns.
///
/// This keeps the weight stream at its 4-bit size (no transient or persistent
/// byte repack) while cutting the per-column scale arithmetic and activation
/// reloads that dominate the generic row-dot decode path.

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

constexpr int kBlock = 32;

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

/// Quantize one row to signed q8 blocks + per-block scale and signed sum.
template <class T, bool Q41>
void quantize_row_decode(const T* src, int64_t K, int8_t* aq, float* da,
                         float* sum_ac)
{
    const int64_t nb = K / kBlock;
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
        simd::v_store_s8x32(aq + b * kBlock, packed);
        da[b] = scale;
        sum_ac[b] = static_cast<float>(simd::v_sum_s8x32(packed));
    }
}

template <class T, bool Q41>
void decode_group(int64_t group, int64_t N, int64_t K, int64_t nb,
                  const uint8_t* b_data, int64_t row_blocks,
                  const int8_t* aq, const float* da, const float* sum_ac,
                  T* out, const T* bias, const MatMulAttributes& attrs)
{
    const int blk_bytes = Q41 ? 20 : 18;
    const int qoff = Q41 ? 4 : 2;
    const int64_t row_bytes = row_blocks * blk_bytes;
    const int64_t n0 = group * 8;
    const int64_t ncols = std::min<int64_t>(8, N - n0);
    simd::v_f32x8 acc = simd::v_zero_f32x8();
    for (int64_t b = 0; b < nb; ++b) {
        simd::v_i32x8 cols[8];
        uint16_t dbits[8];
        uint16_t mbits[8];
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) {
                cols[c] = simd::v_zero_i32x8();
                dbits[c] = 0;
                mbits[c] = 0;
                continue;
            }
            const uint8_t* const raw =
                b_data + (n0 + c) * row_bytes + b * blk_bytes;
            std::memcpy(&dbits[c], raw, 2);
            if constexpr (Q41) {
                std::memcpy(&mbits[c], raw + 2, 2);
            }
            cols[c] = simd::v_u8x32_as_i32x8(
                simd::v_unpack_q4_u8x32(raw, qoff));
        }
        simd::v_transpose_8x8_i32(cols);
        const simd::v_s8x32 arow =
            simd::v_load_s8x32(aq + b * kBlock);
        simd::v_i32x8 dot = simd::v_zero_i32x8();
        for (int g = 0; g < 8; ++g) {
            const simd::v_u8x32 w = simd::v_i32x8_as_u8x32(cols[g]);
            switch (g) {
            case 0: dot = simd::v_dpbusd_lane<0>(dot, w, arow); break;
            case 1: dot = simd::v_dpbusd_lane<1>(dot, w, arow); break;
            case 2: dot = simd::v_dpbusd_lane<2>(dot, w, arow); break;
            case 3: dot = simd::v_dpbusd_lane<3>(dot, w, arow); break;
            case 4: dot = simd::v_dpbusd_lane<4>(dot, w, arow); break;
            case 5: dot = simd::v_dpbusd_lane<5>(dot, w, arow); break;
            case 6: dot = simd::v_dpbusd_lane<6>(dot, w, arow); break;
            default: dot = simd::v_dpbusd_lane<7>(dot, w, arow); break;
            }
        }
        const simd::v_f32x8 dvec = simd::v_cvt_f16_to_f32(
            simd::v_load_f16x8(dbits));
        const simd::v_f32x8 dotf = simd::v_cvt_i32_f32x8(dot);
        const simd::v_f32x8 sa = simd::v_set1_f32x8(sum_ac[b]);
        simd::v_f32x8 val;
        if constexpr (Q41) {
            const simd::v_f32x8 mvec = simd::v_cvt_f16_to_f32(
                simd::v_load_f16x8(mbits));
            val = simd::v_fmadd(dotf, dvec, simd::v_mul(mvec, sa));
        } else {
            val = simd::v_mul(
                dvec, simd::v_add(dotf, simd::v_mul(sa, simd::v_set1_f32x8(-8.0f))));
        }
        acc = simd::v_fmadd(val, simd::v_set1_f32x8(da[b]), acc);
    }
    float vals[8];
    simd::v_store(vals, acc);
    const bool residual_pre = attrs.residual_pre_activation;
    T* const crow = out + n0;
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

/// One 8-column output group over the compact packed blob: each block's
/// 16-byte header holds the eight scales (and Q4_1 minima), and its 128-byte
/// payload holds eight k4 groups already transposed at the nibble level, so a
/// group's nibble bytes unpack straight into the 32-byte unsigned weight vector
/// the lane-dot primitive consumes.
template <class T, bool Q41>
void decode_packed_group(int64_t group, int64_t nb, const uint8_t* blob,
                         const int8_t* aq, const float* da, const float* sum_ac,
                         T* out, const T* bias, const MatMulAttributes& attrs)
{
    constexpr int kHeader = Q41 ? 32 : 16;
    constexpr int kStride = kHeader + 128;
    const uint8_t* const base = blob + group * nb * kStride;
    simd::v_f32x8 acc = simd::v_zero_f32x8();
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* const blk = base + b * kStride;
        const simd::v_f32x8 dvec = simd::v_cvt_f16_to_f32(
            simd::v_load_f16x8(reinterpret_cast<const uint16_t*>(blk)));
        const simd::v_s8x32 arow = simd::v_load_s8x32(aq + b * kBlock);
        simd::v_i32x8 dot = simd::v_zero_i32x8();
        for (int g = 0; g < 8; ++g) {
            const simd::v_u8x32 w = simd::v_unpack_q4_u8x32(
                blk + kHeader + g * 16, 0);
            switch (g) {
            case 0: dot = simd::v_dpbusd_lane<0>(dot, w, arow); break;
            case 1: dot = simd::v_dpbusd_lane<1>(dot, w, arow); break;
            case 2: dot = simd::v_dpbusd_lane<2>(dot, w, arow); break;
            case 3: dot = simd::v_dpbusd_lane<3>(dot, w, arow); break;
            case 4: dot = simd::v_dpbusd_lane<4>(dot, w, arow); break;
            case 5: dot = simd::v_dpbusd_lane<5>(dot, w, arow); break;
            case 6: dot = simd::v_dpbusd_lane<6>(dot, w, arow); break;
            default: dot = simd::v_dpbusd_lane<7>(dot, w, arow); break;
            }
        }
        const simd::v_f32x8 dotf = simd::v_cvt_i32_f32x8(dot);
        const simd::v_f32x8 sa = simd::v_set1_f32x8(sum_ac[b]);
        simd::v_f32x8 val;
        if constexpr (Q41) {
            const simd::v_f32x8 mvec = simd::v_cvt_f16_to_f32(
                simd::v_load_f16x8(
                    reinterpret_cast<const uint16_t*>(blk + 16)));
            val = simd::v_fmadd(dotf, dvec, simd::v_mul(mvec, sa));
        } else {
            val = simd::v_mul(
                dvec, simd::v_add(dotf, simd::v_mul(sa, simd::v_set1_f32x8(-8.0f))));
        }
        acc = simd::v_fmadd(val, simd::v_set1_f32x8(da[b]), acc);
    }
    float vals[8];
    simd::v_store(vals, acc);
    const bool residual_pre = attrs.residual_pre_activation;
    T* const crow = out + group * 8;
    for (int64_t c = 0; c < 8; ++c) {
        float v = vals[c];
        if (residual_pre) {
            v += to_f<T>(crow[c]);
        }
        if (bias != nullptr) {
            v += to_f<T>(bias[group * 8 + c]);
        }
        if (epilogue_is_active(attrs.epilogue)) {
            v = apply_epilogue(attrs.epilogue, v);
        }
        crow[c] = from_f<T>(v);
    }
}

template <class T, bool Q41>
void pack_group(const uint8_t* b_data, int64_t row_bytes, int64_t n0,
                int64_t nb, uint8_t* blob, int64_t group)
{
    constexpr int kHeader = Q41 ? 32 : 16;
    constexpr int kStride = kHeader + 128;
    const int blk_bytes = Q41 ? 20 : 18;
    const int qoff = Q41 ? 4 : 2;
    for (int64_t b = 0; b < nb; ++b) {
        uint8_t* const out = blob + (group * nb + b) * kStride;
        uint8_t* const pay = out + kHeader;
        const uint8_t* qp[8];
        for (int c = 0; c < 8; ++c) {
            const uint8_t* const raw =
                b_data + (n0 + c) * row_bytes + b * blk_bytes;
            std::memcpy(out + c * 2, raw, 2);
            if constexpr (Q41) {
                std::memcpy(out + 16 + c * 2, raw + 2, 2);
            }
            qp[c] = raw + qoff;
        }
        for (int g = 0; g < 8; ++g) {
            uint8_t* const dst = pay + g * 16;
            for (int i = 0; i < 16; ++i) {
                const int c0 = i >> 2;
                const int k = 4 * g + (i & 3);
                const auto nib = [&](int c) -> uint8_t {
                    const uint8_t* const q = qp[c];
                    return k < 16 ? static_cast<uint8_t>(q[k] & 0x0F) :
                                    static_cast<uint8_t>(q[k - 16] >> 4);
                };
                dst[i] = static_cast<uint8_t>(nib(c0) | (nib(c0 + 4) << 4));
            }
        }
    }
}

template <class T, bool Q41>
bool run_decode(const MatMulAttributes& attrs, TensorView& output,
                const TensorView& a, const TensorView& b,
                const TensorView* bias, const ComputeContext& ctx,
                bool packed_mode)
{
    const int64_t K = a.shape(a.rank() - 1);
    const int64_t N = b.shape(0);
    const int64_t nb = K / kBlock;
    const int blk_bytes = Q41 ? 20 : 18;
    const int64_t row_blocks = b.row_stride_elems();
    const int64_t row_blocks_used = row_blocks > 0 ? row_blocks : nb;
    (void)blk_bytes;

    const size_t aq_bytes = (static_cast<size_t>(K) + 63) & ~size_t{63};
    const size_t meta_elems = static_cast<size_t>(nb);
    const size_t meta_bytes = (meta_elems * sizeof(float) + 63) & ~size_t{63};
    alignas(64) uint8_t stack[32 * 1024];
    ScratchPtr heap;
    uint8_t* scratch = stack;
    const size_t total = aq_bytes + meta_bytes * 2;
    if (total > sizeof(stack)) {
        if (!heap.reset(ctx, total)) {
            return false;
        }
        scratch = static_cast<uint8_t*>(heap.get());
    }
    auto* const aq = reinterpret_cast<int8_t*>(scratch);
    auto* const da = reinterpret_cast<float*>(scratch + aq_bytes);
    auto* const sum_ac = reinterpret_cast<float*>(scratch + aq_bytes + meta_bytes);

    quantize_row_decode<T, Q41>(a.ptr<T>(), K, aq, da, sum_ac);
    T* const out = output.ptr<T>();
    const T* const bias_data = bias != nullptr ? bias->ptr<T>() : nullptr;
    const int64_t groups = (N + 7) / 8;
    if (packed_mode) {
        const uint8_t* const blob = b.ptr<uint8_t>();
        ctx.cpu.run(0, groups, [&](int64_t group) {
            decode_packed_group<T, Q41>(group, nb, blob, aq, da, sum_ac,
                                        out, bias_data, attrs);
        });
    } else {
        ctx.cpu.run(0, groups, [&](int64_t group) {
            decode_group<T, Q41>(group, N, K, nb, b.ptr<uint8_t>(),
                                 row_blocks_used, aq, da, sum_ac, out,
                                 bias_data, attrs);
        });
    }
    return true;
}

}  // namespace

bool matmul_q4_decode(const MatMulAttributes& attrs, TensorView& output,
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
    if (bdt != DataType::q4_0 && bdt != DataType::q4_1) {
        return false;
    }
    if (attrs.transpose_a || !attrs.transpose_b || attrs.alpha != 1.0f ||
        attrs.beta != 0.0f) {
        return false;
    }
    if (b.rank() != 2 || a.rank() < 2) {
        return false;
    }
    const bool packed_mode = b.layout() == TensorLayout::PackedB;
    if (!packed_mode && b.layout() != TensorLayout::Dense) {
        return false;
    }
    const int64_t K = a.shape(a.rank() - 1);
    const int64_t N = b.shape(0);
    const int64_t M = a.shape(a.rank() - 2);
    if (M != 1 || N <= 0 || K <= 0 || K % kBlock != 0) {
        return false;
    }
    if (packed_mode) {
        if ((N % 8) != 0 || K < kBlock) {
            return false;
        }
    } else if (K < 256) {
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
    if (dt == DataType::f16) {
        return q41 ? run_decode<half, true>(attrs, output, a, b, bias, ctx, packed_mode)
                   : run_decode<half, false>(attrs, output, a, b, bias, ctx, packed_mode);
    }
    return q41 ? run_decode<float, true>(attrs, output, a, b, bias, ctx, packed_mode)
               : run_decode<float, false>(attrs, output, a, b, bias, ctx, packed_mode);
}

bool matmul_q4_decode_pack(const TensorView& raw, TensorView& packed,
                           const ComputeContext& ctx)
{
    const DataType dt = raw.data_type();
    if (dt != DataType::q4_0 && dt != DataType::q4_1) {
        return false;
    }
    if (raw.rank() != 2 || packed.rank() != 2) {
        return false;
    }
    const int64_t N = raw.shape(0);
    const int64_t K = raw.shape(1);
    if (N <= 0 || K <= 0 || (N % 8) != 0 || (K % kBlock) != 0) {
        return false;
    }
    if (packed.data_type() != dt || packed.shape(0) != N ||
        packed.shape(1) != K) {
        return false;
    }
    const int64_t nb = K / kBlock;
    const bool q41 = dt == DataType::q4_1;
    const int blk_bytes = q41 ? 20 : 18;
    const int64_t row_blocks = raw.row_stride_elems() > 0 ?
                                   raw.row_stride_elems() :
                                   nb;
    const int64_t row_bytes = row_blocks * blk_bytes;
    const uint8_t* const src = raw.ptr<uint8_t>();
    uint8_t* const dst = packed.ptr<uint8_t>();
    const int64_t groups = N / 8;
    ctx.cpu.run(0, groups, [&](int64_t group) {
        if (q41) {
            pack_group<int8_t, true>(src, row_bytes, group * 8, nb, dst, group);
        } else {
            pack_group<int8_t, false>(src, row_bytes, group * 8, nb, dst, group);
        }
    });
    return true;
}

}  // namespace nnops::backend::cpu
