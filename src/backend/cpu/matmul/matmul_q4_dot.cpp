/// @file matmul_q4_dot.cpp
/// @brief Q4_0/Q4_1 weight x q8 activation GEMM/GEMV, shared by every CPU
///        target.
///
/// The activation is quantized to q8 per 32-value block once per call and each
/// weight block's dot runs through the generic 32-byte int8 SIMD layer
/// (vec_i8x32.hpp): AVX2/VNNI on x86_64, NEON SDOT on AArch64, portable loops
/// elsewhere. MP rows of A share each loaded weight block; a single-row call
/// keeps the wider N tile. The raw weight stream is read in place, so no
/// per-call panel decode or scratch weight copy is needed.
///
/// Only transposed B ([N][K], the Linear weight layout), 16-bit activations
/// and K a multiple of the 32-value block take this route; everything else
/// falls through to the packed route.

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

constexpr int kBlockElems = 32;
constexpr int kMaxMP = 8;
constexpr int kMaxNP = 2;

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

/// Quantize one row of activations into per-block q8 values plus scale and
/// sum/8 metadata. The scale is amax/127; the block sums use the rounded bytes
/// so the nibble offset correction matches the stored values.
template <class T, bool Q40>
void quantize_row_q8(const T* src, int64_t K, int8_t* dst, float* da,
                     float* aux)
{
    const int64_t nb = K / kBlockElems;
    for (int64_t b = 0; b < nb; ++b) {
        const T* xp = src + b * kBlockElems;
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
        simd::v_s8x32 packed = simd::v_pack_i32_to_s8x32(q0, q1, q2, q3);
        if constexpr (Q40) {
            // Q4_0's centered path runs unsigned A (signed q8 + 128) against
            // the signed centered weight; flip the sign bit once here.
            packed = simd::v_xor_sign_s8x32(packed);
            simd::v_store_s8x32(dst + b * kBlockElems, packed);
            da[b] = scale;
            (void)aux;
        } else {
            simd::v_store_s8x32(dst + b * kBlockElems, packed);
            da[b] = scale;
            aux[b] = 0.125f * static_cast<float>(simd::v_sum_s8x32(packed));
        }
    }
}

/// One output tile: MP rows of A x NP columns of B over the whole K.
/// MODE 0: Q4_1 (stored minimum); MODE 1: Q4_0 generic (m = -8d, auxiliary
/// sum); MODE 2: Q4_0 centered / unsigned activation (prefill only).
template <class T, int MP, int NP, int MODE>
void q4_dot_tile(const int8_t* const* aq, const float* const* ada,
                 const float* const* aaux, const uint8_t* const* brows,
                 const float* corr8, int64_t nb, T* const* crows,
                 const T* bias, const MatMulAttributes& attrs,
                 bool residual_pre)
{
    simd::v_f32x8 acc[MP][NP];
    for (int mi = 0; mi < MP; ++mi) {
        for (int nj = 0; nj < NP; ++nj) {
            acc[mi][nj] = simd::v_zero_f32x8();
        }
    }
    const int blk_bytes = MODE == 0 ? 20 : 18;
    const int qoff = MODE == 0 ? 4 : 2;
    for (int64_t b = 0; b < nb; ++b) {
        for (int nj = 0; nj < NP; ++nj) {
            const uint8_t* wp = brows[nj] + b * blk_bytes;
            const simd::v_f32x8 vd = simd::v_broadcast_f16_f32x8(wp);
            simd::v_f32x8 vm;
            simd::v_s8x32 qv_s;
            simd::v_u8x32 qv_u;
            if constexpr (MODE == 2) {
                qv_s = simd::v_unpack_q4_s8x32(wp, qoff);
                vm = simd::v_set1_f32x8(corr8[nj * nb + b]);
            } else if constexpr (MODE == 1) {
                qv_u = simd::v_unpack_q4_u8x32(wp, qoff);
                vm = simd::v_mul(vd, simd::v_set1_f32x8(-8.0f));
            } else {
                qv_u = simd::v_unpack_q4_u8x32(wp, qoff);
                vm = simd::v_broadcast_f16_f32x8(wp + 2);
            }
            for (int mi = 0; mi < MP; ++mi) {
                const simd::v_f32x8 vda = simd::v_set1_f32x8(ada[mi][b]);
                if constexpr (MODE == 2) {
                    const simd::v_u8x32 av =
                        simd::v_load_u8x32(aq[mi] + b * kBlockElems);
                    const simd::v_i32x8 p =
                        simd::v_dpbusd(simd::v_zero_i32x8(), av, qv_s);
                    simd::v_f32x8 f = simd::v_cvt_i32_f32x8(p);
                    f = simd::v_fmadd(f, vd, vm);
                    acc[mi][nj] = simd::v_fmadd(f, vda, acc[mi][nj]);
                } else {
                    const simd::v_s8x32 av =
                        simd::v_load_s8x32(aq[mi] + b * kBlockElems);
                    const simd::v_i32x8 p =
                        simd::v_dpbusd(simd::v_zero_i32x8(), qv_u, av);
                    simd::v_f32x8 f = simd::v_cvt_i32_f32x8(p);
                    f = simd::v_mul(f, vd);
                    const simd::v_f32x8 vaux = simd::v_set1_f32x8(aaux[mi][b]);
                    f = simd::v_fmadd(vm, vaux, f);
                    acc[mi][nj] = simd::v_fmadd(f, vda, acc[mi][nj]);
                }
            }
        }
    }
    if (!epilogue_is_active(attrs.epilogue)) {
        for (int mi = 0; mi < MP; ++mi) {
            for (int nj = 0; nj < NP; ++nj) {
                float v = simd::v_reduce_sum(acc[mi][nj]);
                T* cp = crows[mi] + nj;
                if (residual_pre) {
                    v += to_f<T>(cp[0]);
                }
                if (bias != nullptr) {
                    v += to_f<T>(bias[nj]);
                }
                cp[0] = from_f<T>(v);
            }
        }
        return;
    }
    float vals[8] = {};
    float bvals[8] = {};
    for (int mi = 0; mi < MP; ++mi) {
        for (int nj = 0; nj < NP; ++nj) {
            const int slot = mi * NP + nj;
            float v = simd::v_reduce_sum(acc[mi][nj]);
            if (residual_pre) {
                v += to_f<T>(crows[mi][nj]);
            }
            vals[slot] = v;
            bvals[slot] = bias != nullptr ? to_f<T>(bias[nj]) : 0.0f;
        }
    }
    auto v = simd::v_add(simd::v_load(vals), simd::v_load(bvals));
    v = apply_epilogue_vec(attrs.epilogue, static_cast<const float*>(nullptr), v);
    simd::v_store(vals, v);
    for (int mi = 0; mi < MP; ++mi) {
        for (int nj = 0; nj < NP; ++nj) {
            crows[mi][nj] = from_f<T>(vals[mi * NP + nj]);
        }
    }
}

template <class T, int MP, int MAXNP, int MODE>
void q4_dot_tile_n(const int8_t* const* aq, const float* const* ada,
                   const float* const* aaux, const uint8_t* const* brows,
                   const float* corr8, int64_t nb, T* const* crows,
                   const T* bias, int live_n, const MatMulAttributes& attrs,
                   bool residual_pre)
{
    if (live_n >= 3 && MAXNP >= 3) {
        if constexpr (MAXNP >= 3) {
            q4_dot_tile<T, MP, 3, MODE>(aq, ada, aaux, brows, corr8, nb, crows,
                                       bias, attrs, residual_pre);
            return;
        }
    }
    if (live_n == 2 && MAXNP >= 2) {
        if constexpr (MAXNP >= 2) {
            q4_dot_tile<T, MP, 2, MODE>(aq, ada, aaux, brows, corr8, nb, crows,
                                       bias, attrs, residual_pre);
            return;
        }
    }
    q4_dot_tile<T, MP, 1, MODE>(aq, ada, aaux, brows, corr8, nb, crows,
                               bias, attrs, residual_pre);
}

template <class T, int MODE>
void q4_dot_task(const int8_t* aq_base, const float* da_base,
                 const float* aux_base, const uint8_t* b_data,
                 const float* corr8, int64_t row_bytes, int64_t K, int64_t nb,
                 int64_t m_start, int64_t m_end, int64_t n_start,
                 int64_t n_end, T* c_base, int64_t ldc, const T* bias,
                 const MatMulAttributes& attrs, bool residual_pre)
{
    const int8_t* aq_ptrs[kMaxMP];
    const float* da_ptrs[kMaxMP];
    const float* aux_ptrs[kMaxMP];
    T* c_ptrs[kMaxMP];
    constexpr int64_t kStep = MODE == 2 ? kMaxMP : 4;
    for (int64_t m0 = m_start; m0 < m_end; m0 += kStep) {
        const int lm = static_cast<int>(
            std::min<int64_t>(kStep, m_end - m0));
        for (int mi = 0; mi < lm; ++mi) {
            const int64_t row = m0 + mi;
            aq_ptrs[mi] = aq_base + row * K;
            da_ptrs[mi] = da_base + row * nb;
            aux_ptrs[mi] = aux_base + row * nb;
            c_ptrs[mi] = c_base + row * ldc;
        }
        const int np_max = lm <= 2 ? 1 : (lm <= 4 ? 2 : 1);
        for (int64_t n0 = n_start; n0 < n_end; n0 += np_max) {
            const int ln = static_cast<int>(
                std::min<int64_t>(np_max, n_end - n0));
            const uint8_t* b_ptrs[4];
            for (int nj = 0; nj < ln; ++nj) {
                b_ptrs[nj] = b_data + (n0 + nj) * row_bytes;
            }
            T* c_col[kMaxMP];
            for (int mi = 0; mi < lm; ++mi) {
                c_col[mi] = c_ptrs[mi] + n0;
            }
            const T* bias_col = bias != nullptr ? bias + n0 : nullptr;
            switch (lm) {
            case 8:
                q4_dot_tile_n<T, 8, 1, MODE>(aq_ptrs, da_ptrs, aux_ptrs, b_ptrs,
                                            corr8 != nullptr ? corr8 + n0 * nb : nullptr,
                                            nb, c_col, bias_col, ln, attrs,
                                            residual_pre);
                break;
            case 7:
                q4_dot_tile_n<T, 7, 1, MODE>(aq_ptrs, da_ptrs, aux_ptrs, b_ptrs,
                                            corr8 != nullptr ? corr8 + n0 * nb : nullptr,
                                            nb, c_col, bias_col, ln, attrs,
                                            residual_pre);
                break;
            case 6:
                q4_dot_tile_n<T, 6, 1, MODE>(aq_ptrs, da_ptrs, aux_ptrs, b_ptrs,
                                            corr8 != nullptr ? corr8 + n0 * nb : nullptr,
                                            nb, c_col, bias_col, ln, attrs,
                                            residual_pre);
                break;
            case 5:
                q4_dot_tile_n<T, 5, 1, MODE>(aq_ptrs, da_ptrs, aux_ptrs, b_ptrs,
                                            corr8 != nullptr ? corr8 + n0 * nb : nullptr,
                                            nb, c_col, bias_col, ln, attrs,
                                            residual_pre);
                break;
            case 4:
                q4_dot_tile_n<T, 4, 2, MODE>(aq_ptrs, da_ptrs, aux_ptrs, b_ptrs,
                                            corr8 != nullptr ? corr8 + n0 * nb : nullptr,
                                            nb, c_col, bias_col, ln, attrs,
                                            residual_pre);
                break;
            case 3:
                q4_dot_tile_n<T, 3, 2, MODE>(aq_ptrs, da_ptrs, aux_ptrs, b_ptrs,
                                            corr8 != nullptr ? corr8 + n0 * nb : nullptr,
                                            nb, c_col, bias_col, ln, attrs,
                                            residual_pre);
                break;
            case 2:
                q4_dot_tile_n<T, 2, 4, MODE>(aq_ptrs, da_ptrs, aux_ptrs, b_ptrs,
                                            corr8 != nullptr ? corr8 + n0 * nb : nullptr,
                                            nb, c_col, bias_col, ln, attrs,
                                            residual_pre);
                break;
            default:
                q4_dot_tile_n<T, 1, 4, MODE>(aq_ptrs, da_ptrs, aux_ptrs, b_ptrs,
                                            corr8 != nullptr ? corr8 + n0 * nb : nullptr,
                                            nb, c_col, bias_col, ln, attrs,
                                            residual_pre);
                break;
            }
        }
    }
}

template <class T>
bool run_q4_dot(const MatMulAttributes& attrs, TensorView& output,
                const TensorView& a, const TensorView& b,
                const TensorView* bias, const ComputeContext& ctx)
{
    const int64_t M = a.shape(a.rank() - 2);
    const int64_t K = a.shape(a.rank() - 1);
    const int64_t N = b.shape(0);
    const int64_t nb = K / kBlockElems;
    const bool with_min = b.data_type() == DataType::q4_1;
    // Q4_0 uses the generic unsigned-weight / signed-activation block dot
    // (MODE 1); Q4_1 carries its minimum (MODE 0). Every weight byte stays in
    // 0..15, so the AArch64 SDOT path needs no mixed-sign USDOT.
    const int mode = with_min ? 0 : 1;
    const int blk_bytes = with_min ? 20 : 18;
    const int64_t row_blocks = b.row_stride_elems();
    const int64_t row_bytes = (row_blocks > 0 ? row_blocks : nb) * blk_bytes;

    // Scratch: quantized activation rows + per-block (scale, sum/8) metadata.
    const size_t aq_bytes =
        (static_cast<size_t>(M) * static_cast<size_t>(K) + 63) & ~size_t{63};
    const size_t meta_elems = static_cast<size_t>(M) * static_cast<size_t>(nb);
    const size_t meta_bytes = meta_elems * sizeof(float) * 2;
    const size_t scratch_bytes = aq_bytes + meta_bytes;
    // Decode calls allocate a few KB per projection; a stack slab removes the
    // scratch-arena lock/free from every one of the ~250 nodes per token.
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
    auto* aux_all = da_all + meta_elems;

    const T* a_data = a.ptr<T>();
    const int64_t lda = a.row_stride_elems();
    const auto quantize_one = [&](int64_t m) {
        quantize_row_q8<T, false>(a_data + m * lda, K, aq_all + m * K,
                                  da_all + m * nb, aux_all + m * nb);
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

    // Task grid: 8-column strips; split M when the column strips alone would
    // not fill the pool (small N or narrow decode).
    const int workers = std::max(1, ctx.cpu.worker_count());
    static const int64_t env_nt = [] {
        const char* s = std::getenv("NNOPS_Q4_NT");
        return s ? static_cast<int64_t>(std::atoi(s)) : 8;
    }();
    static const int64_t env_dec_mult = [] {
        const char* s = std::getenv("NNOPS_Q4_DEC_MULT");
        return s ? static_cast<int64_t>(std::atoi(s)) : 16;
    }();
    int64_t nt = 8;
    int64_t m_splits = 1;
    if (M > kMaxMP) {
        nt = env_nt;
        const int64_t n_tiles = (N + nt - 1) / nt;
        const int64_t target = static_cast<int64_t>(workers) * 8;
        if (n_tiles < target) {
            const int64_t want = (target + n_tiles - 1) / n_tiles;
            const int64_t max_splits = (M + kMaxMP - 1) / kMaxMP;
            m_splits = std::clamp<int64_t>(want, 1, max_splits);
            int64_t mt = (M + m_splits - 1) / m_splits;
            mt = (mt + kMaxMP - 1) / kMaxMP * kMaxMP;
            m_splits = (M + mt - 1) / mt;
        }
    } else {
        const int64_t target = static_cast<int64_t>(workers) * env_dec_mult;
        int64_t want = (N + target - 1) / target;
        want = (want + 1) / 2 * 2;
        nt = std::max<int64_t>(8, want);
    }
    const int64_t n_tiles = (N + nt - 1) / nt;
    const int64_t tasks = n_tiles * m_splits;
    const int64_t mt = (m_splits > 0 ? (M + m_splits - 1) / m_splits : M);

    ctx.cpu.run(0, tasks, [&](int64_t task) {
        const int64_t ntile = task / m_splits;
        const int64_t msplit = task % m_splits;
        const int64_t n_start = ntile * nt;
        const int64_t n_end = std::min<int64_t>(n_start + nt, N);
        const int64_t m_start = msplit * mt;
        const int64_t m_end = std::min<int64_t>(m_start + mt, M);
        if (mode == 0) {
            q4_dot_task<T, 0>(aq_all, da_all, aux_all, b_data, nullptr,
                              row_bytes, K, nb, m_start, m_end, n_start,
                              n_end, c_base, ldc, bias_data, attrs,
                              residual_pre);
        } else {
            q4_dot_task<T, 1>(aq_all, da_all, aux_all, b_data, nullptr,
                              row_bytes, K, nb, m_start, m_end, n_start,
                              n_end, c_base, ldc, bias_data, attrs,
                              residual_pre);
        }
    });
    return true;
}

}  // namespace

bool matmul_q4_dot(const MatMulAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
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
    const int64_t K = a.shape(a.rank() - 1);
    const int64_t N = b.shape(0);
    const int64_t M = a.shape(a.rank() - 2);
    if (M <= 0 || N <= 0 || K <= 0 || K % kBlockElems != 0 || K < 256) {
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
        return run_q4_dot<half>(attrs, output, a, b, bias, ctx);
    }
    return run_q4_dot<float>(attrs, output, a, b, bias, ctx);
}

}  // namespace nnops::backend::cpu
