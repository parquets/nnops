/// @file matmul_q4_dot.cpp
/// @brief x86_64 AVX2 + AVX-VNNI Q4_0/Q4_1 weight GEMM/GEMV.
///
/// The fused small-M kernel decodes every block into f32 registers and does
/// FMA against the activation; the packed route decodes the whole weight into
/// f16 panels per call. Both are instruction-bound next to llama.cpp's q8
/// activation dot: weight block decode alone is ~20 uops per 32 values.
///
/// This route quantizes the activation to q8 per 32-value block once per call
/// and computes each block's dot with one VNNI vpdpbusd (unsigned weight
/// nibble * signed activation byte). A weight block is d*q + m (Q4_1's stored
/// minimum, or m = -8d for Q4_0); the per-block scale and offset are applied
/// in f32 on the eight lane partial sums, then the activation block scale folds
/// them into the accumulator. MP rows of A x NP columns of B share the loaded
/// blocks through a register tile; the raw weight block stream is read in
/// place, so no per-call panel decode or scratch weight copy is needed.
///
/// Only transposed B ([N][K], the Linear weight layout), 16-bit activations
/// and K a multiple of the 32-value block take this route; everything else
/// falls through to the existing kernels.

#include "matmul_internal.h"

#include "backend/cpu/common/scratch.hpp"
#include "backend/cpu/simd_kernel/simd_epilogue.hpp"
#include "nnops/detail/half.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(NNOPS_ARCH_X86_64) && (defined(__AVXVNNI__) || defined(__AVX512VNNI__))

#include <immintrin.h>

namespace nnops::backend::cpu {

namespace {

using nnops::backend::cpu::half;
using nnops::backend::cpu::half_from_bits;
using nnops::backend::cpu::half_to_float;
using nnops::backend::cpu::float_to_half;

constexpr int kBlockElems = 32;
constexpr int kMaxMP = 8;
constexpr int kMaxNP = 2;

inline __m256i dpbusd(__m256i acc, __m256i a, __m256i b) noexcept
{
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, a, b);
#else
    return _mm256_dpbusd_avx_epi32(acc, a, b);
#endif
}

inline float hsum8(__m256 v) noexcept
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float hmax8(__m256 v) noexcept
{
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtss_f32(m);
}

template <class T> inline __m256 load8(const T* p) noexcept;
template <> inline __m256 load8<float>(const float* p) noexcept
{
    return _mm256_loadu_ps(p);
}
template <> inline __m256 load8<half>(const half* p) noexcept
{
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

template <class T> inline float to_f(T v) noexcept;
template <> inline float to_f<float>(float v) noexcept { return v; }
template <> inline float to_f<half>(half v) noexcept { return half_to_float(v); }
template <class T> inline T from_f(float v) noexcept;
template <> inline float from_f<float>(float v) noexcept { return v; }
template <> inline half from_f<half>(float v) noexcept { return float_to_half(v); }

/// Quantize one row of activations into per-block q8 values plus scale and
/// sum/8 metadata. The scale is amax/127; the block sums use the rounded bytes
/// so the nibble offset correction matches the stored values.
template <class T, bool Q40>
void quantize_row_q8(const T* src, int64_t K, int8_t* dst, float* da,
                     float* aux)
{
    const int64_t nb = K / kBlockElems;
    const __m256 abs_mask =
        _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int64_t b = 0; b < nb; ++b) {
        const T* xp = src + b * kBlockElems;
        const __m256 x0 = load8<T>(xp + 0);
        const __m256 x1 = load8<T>(xp + 8);
        const __m256 x2 = load8<T>(xp + 16);
        const __m256 x3 = load8<T>(xp + 24);
        __m256 am = _mm256_max_ps(_mm256_and_ps(x0, abs_mask),
                                  _mm256_and_ps(x1, abs_mask));
        am = _mm256_max_ps(am, _mm256_and_ps(x2, abs_mask));
        am = _mm256_max_ps(am, _mm256_and_ps(x3, abs_mask));
        const float amax = hmax8(am);
        const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
        const __m256 vinv = _mm256_set1_ps(scale > 0.0f ? 1.0f / scale : 0.0f);
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, vinv));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, vinv));
        const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, vinv));
        const __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, vinv));
        const __m256i p01 = _mm256_packs_epi32(q0, q1);
        const __m256i p23 = _mm256_packs_epi32(q2, q3);
        __m256i packed = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(p01, p23), perm);
        if constexpr (Q40) {
            // Q4_0's dot runs unsigned A (signed q8 + 128) against the signed
            // centered weight; flip the sign bit once here.
            packed = _mm256_xor_si256(packed, _mm256_set1_epi8(static_cast<char>(0x80)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + b * kBlockElems), packed);
            da[b] = scale;
        } else {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + b * kBlockElems), packed);
            __m256i s = _mm256_add_epi32(_mm256_add_epi32(q0, q1),
                                         _mm256_add_epi32(q2, q3));
            __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(s),
                                       _mm256_extracti128_si256(s, 1));
            s2 = _mm_hadd_epi32(s2, s2);
            s2 = _mm_hadd_epi32(s2, s2);
            const float sum = static_cast<float>(_mm_cvtsi128_si32(s2));
            da[b] = scale;
            aux[b] = sum * 0.125f;
        }
    }
}

/// Unpack one 32-value q4 block into 32 unsigned bytes (value j in low nibble
/// of byte j for j < 16, value j+16 in high nibble).
inline __m256i unpack_q4(const uint8_t* p, int qoff) noexcept
{
    const __m128i qs =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + qoff));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(qs, m0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m0f);
    return _mm256_set_m128i(hi, lo);
}

inline __m256 broadcast_f16(const uint8_t* p) noexcept
{
    uint16_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    return _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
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
    __m256 acc[MP][NP];
    for (int mi = 0; mi < MP; ++mi) {
        for (int nj = 0; nj < NP; ++nj) {
            acc[mi][nj] = _mm256_setzero_ps();
        }
    }
    const __m256i zero = _mm256_setzero_si256();
    const __m256 neg8 = _mm256_set1_ps(-8.0f);
    const __m256i eight = _mm256_set1_epi8(8);
    const int blk_bytes = MODE == 0 ? 20 : 18;
    const int qoff = MODE == 0 ? 4 : 2;
    for (int64_t b = 0; b < nb; ++b) {
        for (int nj = 0; nj < NP; ++nj) {
            const uint8_t* wp = brows[nj] + b * blk_bytes;
            const __m256 vd = broadcast_f16(wp);
            __m256 vm;
            __m256i qv;
            if constexpr (MODE == 2) {
                // Centered signed nibbles and the precomputed -128*sum(w_c)
                // correction: one fewer multiply and no activation auxiliary
                // broadcast per pair than the generic Q4_1 shape.
                qv = _mm256_sub_epi8(unpack_q4(wp, qoff),
                                     _mm256_set1_epi8(8));
                vm = _mm256_set1_ps(corr8[nj * nb + b]);
            } else if constexpr (MODE == 1) {
                qv = unpack_q4(wp, qoff);
                vm = _mm256_mul_ps(vd, neg8);
            } else {
                qv = unpack_q4(wp, qoff);
                vm = broadcast_f16(wp + 2);
            }
            for (int mi = 0; mi < MP; ++mi) {
                const __m256i av = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(aq[mi] + b * kBlockElems));
                const __m256 vda = _mm256_set1_ps(ada[mi][b]);
                if constexpr (MODE == 2) {
                    const __m256i p = dpbusd(zero, av, qv);
                    __m256 f = _mm256_cvtepi32_ps(p);
                    f = _mm256_fmadd_ps(f, vd, vm);
                    acc[mi][nj] = _mm256_fmadd_ps(f, vda, acc[mi][nj]);
                } else {
                    const __m256 vaux = _mm256_set1_ps(aaux[mi][b]);
                    const __m256i p = dpbusd(zero, qv, av);
                    __m256 f = _mm256_cvtepi32_ps(p);
                    f = _mm256_mul_ps(f, vd);
                    f = _mm256_fmadd_ps(vm, vaux, f);
                    acc[mi][nj] = _mm256_fmadd_ps(f, vda, acc[mi][nj]);
                }
            }
        }
    }
    (void)eight;
    (void)neg8;
    if (!epilogue_is_active(attrs.epilogue)) {
        for (int mi = 0; mi < MP; ++mi) {
            for (int nj = 0; nj < NP; ++nj) {
                float v = hsum8(acc[mi][nj]);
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
            float v = hsum8(acc[mi][nj]);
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
            const float* corr_ptrs[4];
            for (int nj = 0; nj < ln; ++nj) {
                b_ptrs[nj] = b_data + (n0 + nj) * row_bytes;
                corr_ptrs[nj] = corr8 != nullptr ? corr8 + (n0 + nj) * nb
                                                 : nullptr;
            }
            T* c_col[kMaxMP];
            for (int mi = 0; mi < lm; ++mi) {
                c_col[mi] = c_ptrs[mi] + n0;
            }
            const T* bias_col = bias != nullptr ? bias + n0 : nullptr;
            // corr8 is indexed [column][block] inside the tile; pass a
            // per-column pointer array via the flattened base + stride.
            const bool has_corr = corr8 != nullptr;
            (void)has_corr;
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
            (void)corr_ptrs;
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
    // Q4_0 centered prefill wants the per-block correction pass (an extra
    // weight read) amortized over M rows; decode reads the weights once and
    // keeps the generic Q4_0 arithmetic.
    const bool centered = !with_min && M >= 4;
    const int mode = with_min ? 0 : (centered ? 2 : 1);
    const int blk_bytes = with_min ? 20 : 18;
    const int64_t row_blocks = b.row_stride_elems();
    const int64_t row_bytes = (row_blocks > 0 ? row_blocks : nb) * blk_bytes;

    // Scratch: quantized activation rows + per-block (scale, sum/8) metadata,
    // plus the per-column Q4_0 nibble-bias correction (-16*d*sum(q-8)).
    const size_t aq_bytes =
        (static_cast<size_t>(M) * static_cast<size_t>(K) + 63) & ~size_t{63};
    const size_t meta_elems = static_cast<size_t>(M) * static_cast<size_t>(nb);
    const size_t meta_bytes = meta_elems * sizeof(float) * 2;
    const size_t corr_bytes =
        centered ? (static_cast<size_t>(N) * static_cast<size_t>(nb) *
                        sizeof(float) + 63) &
                       ~size_t{63}
                 : 0;
    const size_t scratch_bytes = aq_bytes + meta_bytes + corr_bytes;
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
    auto* corr8_all = reinterpret_cast<float*>(aux_all + meta_elems);

    const T* a_data = a.ptr<T>();
    const int64_t lda = a.row_stride_elems();
    const auto quantize_one = [&](int64_t m) {
        if (centered) {
            quantize_row_q8<T, true>(a_data + m * lda, K, aq_all + m * K,
                                     da_all + m * nb, aux_all + m * nb);
        } else {
            quantize_row_q8<T, false>(a_data + m * lda, K, aq_all + m * K,
                                      da_all + m * nb, aux_all + m * nb);
        }
    };
    if (M == 1) {
        quantize_one(0);
    } else {
        ctx.cpu.run(0, M, quantize_one);
    }

    const uint8_t* b_data = b.ptr<uint8_t>();
    if (centered) {
        // Precompute the Q4_0 block correction once per column/block. The
        // weight read is one extra pass per GEMM; the inner tile then pays a
        // single broadcast instead of summing nibbles per output row.
        ctx.cpu.run(0, N, [&](int64_t n) {
            const uint8_t* row = b_data + n * row_bytes;
            float* out = corr8_all + n * nb;
            const __m128i mask = _mm_set1_epi8(0x0F);
            for (int64_t k = 0; k < nb; ++k) {
                const uint8_t* wp = row + k * 18;
                uint16_t bits = 0;
                std::memcpy(&bits, wp, 2);
                const float dw = half_to_float(half_from_bits(bits));
                const __m128i qs = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(wp + 2));
                const __m128i lo = _mm_and_si128(qs, mask);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), mask);
                __m128i s = _mm_add_epi64(_mm_sad_epu8(lo, _mm_setzero_si128()),
                                          _mm_sad_epu8(hi, _mm_setzero_si128()));
                const int64_t sum =
                    static_cast<int64_t>(_mm_cvtsi128_si64(s)) +
                    static_cast<int64_t>(_mm_extract_epi64(s, 1));
                const float sum_wc = static_cast<float>(sum - 256);
                out[k] = -16.0f * dw * sum_wc;
            }
        });
    }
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
        // Prefill: wide column strips keep the weight columns hot in L2 while
        // A rows are shared across them; split M only to fill the pool.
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
        // Decode: each output strip streams the whole weight once; make the
        // strips as wide as keeps ~2 tasks per worker, so pool/task overhead
        // stays small and all workers get equal work.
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
        } else if (mode == 1) {
            q4_dot_task<T, 1>(aq_all, da_all, aux_all, b_data, nullptr,
                              row_bytes, K, nb, m_start, m_end, n_start,
                              n_end, c_base, ldc, bias_data, attrs,
                              residual_pre);
        } else {
            q4_dot_task<T, 2>(aq_all, da_all, aux_all, b_data, corr8_all,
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

#else

namespace nnops::backend::cpu {

bool matmul_q4_dot(const MatMulAttributes&, TensorView&, std::span<const TensorView>,
                   const ComputeContext&)
{
    return false;
}

}  // namespace nnops::backend::cpu

#endif
