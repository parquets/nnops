/// @file matmul_q6k_dot.cpp
/// @brief Q6_K weight x q8 activation GEMM/GEMV, shared by every CPU target.
///
/// Q4_0/Q4_1 models keep their (tied) token embedding / lm_head in Q6_K.
/// This route reads that block format directly: the activation is quantized
/// per 32 values (the same q8_0 layout the Q4 dot uses), and each Q6_K block's
/// 256 six-bit values are unpacked in four 32-value groups per 128-half.
/// Every group's two per-16 scales multiply the two 16-value halves of the
/// eight-lane partial sums. The arithmetic runs through the generic 32-byte
/// int8 SIMD layer (vec_i8x32.hpp): AVX2/VNNI on x86, NEON SDOT on AArch64,
/// portable loops elsewhere, so this file has no architecture switches.

#include "matmul_internal.h"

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

namespace {

using nnops::backend::cpu::half;

constexpr int kActBlock = 32;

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

/// Quantize one activation row to q8 blocks (scale amax/127). aux carries
/// 8 * the signed quantized sum of each 16-value half, the bias correction for
/// the unsigned q6 nibble operand in dpbusd.
template <class T>
void quantize_row_q8(const T* src, int64_t K, int8_t* dst, float* da,
                     float* aux)
{
    const int64_t nb = K / kActBlock;
    for (int64_t b = 0; b < nb; ++b) {
        const T* xp = src + b * kActBlock;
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
        const simd::v_s8x32 packed = simd::v_pack_i32_to_s8x32(q0, q1, q2, q3);
        simd::v_store_s8x32(dst + b * kActBlock, packed);
        da[b] = scale;
        int32_t sum0 = 0, sum1 = 0;
        for (int j = 0; j < 16; ++j) {
            sum0 += dst[b * kActBlock + j];
            sum1 += dst[b * kActBlock + 16 + j];
        }
        aux[8 * b + 0] = aux[8 * b + 1] = aux[8 * b + 2] = aux[8 * b + 3] =
            8.0f * static_cast<float>(sum0);
        aux[8 * b + 4] = aux[8 * b + 5] = aux[8 * b + 6] = aux[8 * b + 7] =
            8.0f * static_cast<float>(sum1);
    }
}

/// Dot one Q6_K weight row [K] against one quantized activation row.
float q6k_dot_row(const int8_t* aq, const float* da, const float* aux,
                  const uint8_t* wp, int64_t nb256)
{
    simd::v_f32x8 acc0 = simd::v_zero_f32x8();
    simd::v_f32x8 acc1 = simd::v_zero_f32x8();
    for (int64_t b = 0; b < nb256; ++b) {
        const uint8_t* blk = wp + b * 210;
        uint16_t dbits;
        std::memcpy(&dbits, blk + 208, 2);
        const float vdw = nnops::backend::cpu::half_to_float(
            nnops::backend::cpu::half_from_bits(dbits));
        const int8_t* sc_all = reinterpret_cast<const int8_t*>(blk + 192);
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = blk + h * 64;
            const uint8_t* qh = blk + 128 + h * 32;
            for (int g = 0; g < 4; ++g) {
                const simd::v_u8x32 q6u = simd::v_unpack_q6_u8x32(
                    ql + (g & 1) * 32, qh, g);
                const int64_t ab = b * 8 + h * 4 + g;
                const simd::v_s8x32 av = simd::v_load_s8x32(aq + ab * kActBlock);
                const simd::v_i32x8 p =
                    simd::v_dpbusd(simd::v_zero_i32x8(), q6u, av);
                simd::v_f32x8 f = simd::v_cvt_i32_f32x8(p);
                f = simd::v_sub(f, simd::v_load(aux + 8 * ab));
                const int sidx = h * 8 + g * 2;
                const float dwda = vdw * da[ab];
                const simd::v_f32x8 svec = simd::v_set4x2_f32(
                    static_cast<float>(sc_all[sidx]) * dwda,
                    static_cast<float>(sc_all[sidx + 1]) * dwda);
                if ((g & 1) != 0) {
                    acc1 = simd::v_fmadd(f, svec, acc1);
                } else {
                    acc0 = simd::v_fmadd(f, svec, acc0);
                }
            }
        }
    }
    return simd::v_reduce_sum(simd::v_add(acc0, acc1));
}

template <class T>
void q6k_task(const int8_t* aq_base, const float* da_base,
              const float* aux_base,
              const uint8_t* b_data, int64_t row_bytes, int64_t K,
              int64_t nb256, int64_t k_act_blocks, int64_t m_start,
              int64_t m_end, int64_t n_start, int64_t n_end, T* c_base,
              int64_t ldc, const T* bias, const MatMulAttributes& attrs,
              bool residual_pre)
{
    for (int64_t m = m_start; m < m_end; ++m) {
        const int8_t* aq = aq_base + m * K;
        const float* da = da_base + m * k_act_blocks;
        const float* aux = aux_base + m * k_act_blocks * 8;
        T* crow = c_base + m * ldc;
        for (int64_t n = n_start; n < n_end; ++n) {
            float v = q6k_dot_row(aq, da, aux, b_data + n * row_bytes, nb256);
            if (attrs.alpha != 1.0f) {
                v *= attrs.alpha;
            }
            if (residual_pre) {
                v += to_f<T>(crow[n]);
            }
            if (bias != nullptr) {
                v += to_f<T>(bias[n]);
            }
            if (epilogue_is_active(attrs.epilogue)) {
                v = apply_epilogue(attrs.epilogue, v);
            }
            crow[n] = from_f<T>(v);
        }
    }
}

template <class T>
bool run_q6k(const MatMulAttributes& attrs, TensorView& output,
             const TensorView& a, const TensorView& b, const TensorView* bias,
             const ComputeContext& ctx)
{
    const int64_t M = a.shape(a.rank() - 2);
    const int64_t K = a.shape(a.rank() - 1);
    const int64_t N = b.shape(0);
    const int64_t nb256 = K / 256;
    const int64_t k_act_blocks = K / kActBlock;
    const int64_t row_blocks = b.row_stride_elems();
    const int64_t row_bytes = (row_blocks > 0 ? row_blocks : nb256) * 210;
    const size_t aq_bytes =
        (static_cast<size_t>(M) * static_cast<size_t>(K) + 63) & ~size_t{63};
    const size_t da_elems =
        static_cast<size_t>(M) * static_cast<size_t>(k_act_blocks);
    const size_t da_bytes = da_elems * sizeof(float);
    const size_t aux_bytes = da_elems * 8 * sizeof(float);
    const size_t scratch_bytes = aq_bytes + da_bytes + aux_bytes;
    alignas(64) uint8_t stack_scratch[48 * 1024];
    ScratchPtr heap_scratch;
    uint8_t* scratch_base = stack_scratch;
    if (scratch_bytes > sizeof(stack_scratch)) {
        if (!heap_scratch.reset(ctx, scratch_bytes)) {
            return false;
        }
        scratch_base = static_cast<uint8_t*>(heap_scratch.get());
    }
    auto* aq_all = reinterpret_cast<int8_t*>(scratch_base);
    auto* da_all = reinterpret_cast<float*>(aq_all + aq_bytes);
    auto* aux_all = da_all + da_elems;
    const T* a_data = a.ptr<T>();
    const int64_t lda = a.row_stride_elems();
    const auto quantize_one = [&](int64_t m) {
        quantize_row_q8<T>(a_data + m * lda, K, aq_all + m * K,
                           da_all + m * k_act_blocks,
                           aux_all + m * k_act_blocks * 8);
    };
    if (M == 1) {
        quantize_one(0);
    } else {
        ctx.cpu.run(0, M, quantize_one);
    }

    const uint8_t* b_data = b.ptr<uint8_t>();
    T* c_base = output.ptr<T>();
    const int64_t ldc = output.row_stride_elems();
    const T* bias_data = bias != nullptr ? bias->ptr<T>() : nullptr;
    const bool residual_pre = attrs.residual_pre_activation;

    const int workers = std::max(1, ctx.cpu.worker_count());
    static const int64_t env_mult = [] {
        const char* s = std::getenv("NNOPS_Q6K_MULT");
        return s ? static_cast<int64_t>(std::atoi(s)) : 16;
    }();
    const int64_t target = static_cast<int64_t>(workers) * env_mult;
    int64_t nt = std::max<int64_t>(8, (N + target - 1) / target);
    int64_t m_splits = 1;
    if (M > 1) {
        const int64_t n_tiles = (N + nt - 1) / nt;
        if (n_tiles < target) {
            const int64_t want = (target + n_tiles - 1) / n_tiles;
            m_splits = std::clamp<int64_t>(want, 1, M);
        }
    }
    const int64_t n_tiles = (N + nt - 1) / nt;
    const int64_t tasks = n_tiles * m_splits;
    const int64_t mt = (M + m_splits - 1) / m_splits;
    ctx.cpu.run(0, tasks, [&](int64_t task) {
        const int64_t ntile = task / m_splits;
        const int64_t msplit = task % m_splits;
        const int64_t n_start = ntile * nt;
        const int64_t n_end = std::min<int64_t>(n_start + nt, N);
        const int64_t m_start = msplit * mt;
        const int64_t m_end = std::min<int64_t>(m_start + mt, M);
        q6k_task<T>(aq_all, da_all, aux_all, b_data, row_bytes, K, nb256,
                    k_act_blocks, m_start, m_end, n_start, n_end, c_base,
                    ldc, bias_data, attrs, residual_pre);
    });
    return true;
}

}  // namespace

bool matmul_q6k_dot(const MatMulAttributes& attrs, TensorView& output,
                    std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const TensorView& a = inputs[0];
    const TensorView& b = inputs[1];
    const DataType dt = a.data_type();
    if (dt != DataType::f16 && dt != DataType::f32) {
        return false;
    }
    if (b.data_type() != DataType::q6_k) {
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
    if (M <= 0 || N <= 0 || K <= 0 || K % 256 != 0) {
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
    if (dt == DataType::f16) {
        return run_q6k<half>(attrs, output, a, b, bias, ctx);
    }
    return run_q6k<float>(attrs, output, a, b, bias, ctx);
}

}  // namespace nnops::backend::cpu
