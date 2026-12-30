/// @file matmul_q6k_dot.cpp
/// @brief x86_64 AVX2 Q6_K weight x q8 activation GEMM/GEMV.
///
/// Q4_0/Q4_1 models keep their (tied) token embedding / lm_head in Q6_K.
/// This route reads that block format directly: the activation is quantized
/// per 32 values (the same q8_0 layout the Q4 dot uses), and each Q6_K block's
/// 256 six-bit values are unpacked in four 32-value groups per 128-half.
/// Every group's two per-16 scales multiply the two 16-value halves of the
/// eight-lane partial sums. Decode is one sequential weight stream per task,
/// matching the memory-bound GEMV regime.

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

constexpr int kActBlock = 32;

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

inline __m256i dpbusd(__m256i acc, __m256i a, __m256i b) noexcept
{
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, a, b);
#else
    return _mm256_dpbusd_avx_epi32(acc, a, b);
#endif
}

/// Quantize one activation row to q8 blocks (scale amax/127). aux carries
/// 8 * the signed quantized sum of each 16-value half, the bias correction for
/// the unsigned q6 nibble operand in dpbusd.
template <class T>
void quantize_row_q8(const T* src, int64_t K, int8_t* dst, float* da,
                     float* aux)
{
    const int64_t nb = K / kActBlock;
    const __m256 abs_mask =
        _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int64_t b = 0; b < nb; ++b) {
        const T* xp = src + b * kActBlock;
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
        const __m256i packed = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(p01, p23), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + b * kActBlock),
                            packed);
        auto sum4 = [](__m256i v) -> float {
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                                      _mm256_extracti128_si256(v, 1));
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            return static_cast<float>(_mm_cvtsi128_si32(s));
        };
        const float sum0 = sum4(_mm256_add_epi32(q0, q1));
        const float sum1 = sum4(_mm256_add_epi32(q2, q3));
        da[b] = scale;
        // Ready-made correction vector: lanes 0..3 belong to the first 16
        // values, lanes 4..7 to the second 16.
        _mm256_storeu_ps(aux + 8 * b,
                         _mm256_set_m128(_mm_set1_ps(8.0f * sum1),
                                         _mm_set1_ps(8.0f * sum0)));
    }
}

inline float f16_at(const uint8_t* p)
{
    uint16_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    return half_to_float(half_from_bits(bits));
}

/// Dot one Q6_K weight row [K] against one quantized activation row.
float q6k_dot_row(const int8_t* aq, const float* da, const float* aux,
                  const uint8_t* wp, int64_t nb256)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i three = _mm256_set1_epi8(0x03);
    const __m256i zero = _mm256_setzero_si256();
    alignas(32) static constexpr int32_t kScalePerm[4][8] = {
        {0, 0, 0, 0, 1, 1, 1, 1},
        {2, 2, 2, 2, 3, 3, 3, 3},
        {4, 4, 4, 4, 5, 5, 5, 5},
        {6, 6, 6, 6, 7, 7, 7, 7},
    };
    const uint8_t* pf = wp + std::min<int64_t>(4, nb256 - 1) * 210;
    for (int64_t b = 0; b < nb256; ++b) {
        const uint8_t* blk = wp + b * 210;
        const char* nxt = reinterpret_cast<const char*>(pf);
        _mm_prefetch(nxt, _MM_HINT_T0);
        _mm_prefetch(nxt + 64, _MM_HINT_T0);
        _mm_prefetch(nxt + 128, _MM_HINT_T0);
        _mm_prefetch(nxt + 192, _MM_HINT_T0);
        if (pf + 210 < wp + nb256 * 210) {
            pf += 210;
        }
        const __m256 vdw = _mm256_set1_ps(f16_at(blk + 208));
        const int8_t* sc_all = reinterpret_cast<const int8_t*>(blk + 192);
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = blk + h * 64;
            const __m256i qhv = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(blk + 128 + h * 32));
            const __m256 scf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(
                    sc_all + h * 8))));
#define NNOPS_Q6K_GROUP(G)                                                      \
    do {                                                                        \
        const __m256i qlv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>( \
            ql + ((G) & 1) * 32));                                              \
        const __m256i lo = _mm256_and_si256(qlv, mask0f);                       \
        const __m256i hi = _mm256_and_si256(                                    \
            _mm256_srli_epi16(qlv, 4), mask0f);                                 \
        const __m256i nib = ((G) >= 2) ? hi : lo;                               \
        __m256i top = _mm256_srli_epi16(qhv, (G) * 2);                          \
        top = _mm256_and_si256(top, three);                                     \
        top = _mm256_slli_epi16(top, 4);                                        \
        const __m256i q6u = _mm256_or_si256(nib, top);                          \
        const int64_t ab = b * 8 + h * 4 + (G);                                 \
        const __m256i av = _mm256_loadu_si256(                                  \
            reinterpret_cast<const __m256i*>(aq + ab * kActBlock));             \
        const __m256i p = dpbusd(zero, q6u, av);                                \
        __m256 f = _mm256_cvtepi32_ps(p);                                       \
        f = _mm256_sub_ps(f, _mm256_loadu_ps(aux + 8 * ab));                    \
        const __m256i idx = _mm256_load_si256(                                  \
            reinterpret_cast<const __m256i*>(kScalePerm[(G)]));                 \
        const __m256 vscale = _mm256_mul_ps(                                    \
            _mm256_permutevar8x32_ps(scf, idx),                                 \
            _mm256_mul_ps(vdw, _mm256_set1_ps(da[ab])));                        \
        if ((G) & 1) {                                                          \
            acc1 = _mm256_fmadd_ps(f, vscale, acc1);                            \
        } else {                                                                \
            acc0 = _mm256_fmadd_ps(f, vscale, acc0);                            \
        }                                                                       \
    } while (0)
            NNOPS_Q6K_GROUP(0);
            NNOPS_Q6K_GROUP(1);
            NNOPS_Q6K_GROUP(2);
            NNOPS_Q6K_GROUP(3);
#undef NNOPS_Q6K_GROUP
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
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
            if (n + 1 < n_end) {
                const char* nxt = reinterpret_cast<const char*>(
                    b_data + (n + 1) * row_bytes);
                _mm_prefetch(nxt, _MM_HINT_T0);
                _mm_prefetch(nxt + 64, _MM_HINT_T0);
                _mm_prefetch(nxt + 128, _MM_HINT_T0);
                _mm_prefetch(nxt + 192, _MM_HINT_T0);
            }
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

#else

namespace nnops::backend::cpu {

bool matmul_q6k_dot(const MatMulAttributes&, TensorView&,
                    std::span<const TensorView>, const ComputeContext&)
{
    return false;
}

}  // namespace nnops::backend::cpu

#endif
