#pragma once
/// @file simd_epilogue.hpp
/// @brief Epilogue kernels — scalar and vector apply_epilogue, the fp write-back
///        sequence (apply_epilogue_store / _vec_dst / _row), epilogue_inplace,
///        and the int8 / fp tile output passes of MatMul and Conv2D. The scalar
///        overloads declared in nnops/core/epilogue.hpp are defined here.
///
/// The int8 routes accumulate (qa + a_bias_offset)·qb in int32, so the passes
/// here recover the MatMulInteger value before requantizing:
///
///     v[n] = raw[n] − coef_rb·R_b[n] − coef_zp·zp_b[n]
///     coef_rb = a_bias_offset + zp_a[m],  coef_zp = R_a[m] − K·zp_a[m]
///
/// with R_a[m] = Σ_k qa[m,k] and R_b[n] = Σ_k qb[k,n]. An int32 bias is in those
/// same units, so it sits after both subtractions and before the requant/Relu.
/// `compensate` / `col_term` gate one subtraction each, because a caller may fold
/// one away: a per-tensor zp_b (MatMul's or Conv2D's) folds into the per-row
/// `bias` (integer output) or `row_off` (fp), clearing `compensate`; the column
/// half has no n-constant fold. Both false with nothing folded means the
/// reductions were never swept and r_a / r_b are null.
///
/// a_bias_offset is the A-pack shift the kernels did not withdraw themselves —
/// the quantity matmul_int8_compensate takes as `u8_offset`: 0 on x86 (the B
/// panel's correction block takes it), −128 for a u8 A on aarch64. The int8
/// passes need int32 vectors, which the portable wrapper (f32/f16/s8/u8) does
/// not expose, so they use the native intrinsics.
///
/// The fp route dequantizes, clips, then activates: the int8 MMA clamps int32,
/// so the fp clip cannot ride the k loop the way fp's own MMA clamp does.
///
/// Rounding is nearest-even (ONNX QuantizeLinear's rounding, like MLAS's
/// requantize), in the scalar and both vector passes, so integer outputs match
/// the reference byte for byte. The requant multiplies in f32 like MLAS's
/// requantize — exact below 2^24, never off by enough to cross a clamp bound —
/// and clamps before the narrowing convert: x86's cvtps is nearest-even and the
/// saturating packs clamp, while AArch64's vcvtnq is nearest-even and the
/// saturating narrow (vqmovn/vqmovun) does the clamp. With a zero output zero
/// point the AArch64 vector pass drops the explicit float min/max and the
/// integer zero-point add, because the saturating narrowing lands on the same
/// bytes.
/// dq_epilogue_row skips a bias of exactly 0: x + 0 turns -0 into +0, and MatMul
/// outputs are compared bitwise.

#include "nnops/core/epilogue.hpp"
#include "nnops/core/quant_params.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "activation_kernels.hpp"
#include "simd_quant.hpp"  // requantize_8, for the fp pass into an integer destination

#include <cmath>
#include <type_traits>
#include <cstdint>
#include <algorithm>

#if defined(NNOPS_ARCH_X86_64)
#include <immintrin.h>
#elif defined(NNOPS_ARCH_AARCH64)
#include <arm_neon.h>
#endif

namespace nnops {

inline float apply_epilogue(const Epilogue& ep, float x)
{
    // The clip bounds are part of the contract for every operator that applies
    // an epilogue: the result is activate(clamp(x, min_clip, max_clip)). They
    // used to be MatMul's alone, which left Conv2D unable to take a general
    // Clip and made one Epilogue struct mean two things. The Q→DQ round trip,
    // when the caller folded one, runs first.
    x = apply_epilogue_qdq(ep, x);
    x = std::min(std::max(x, ep.min_clip), ep.max_clip);
    switch (ep.type) {
    case EpilogueActivateType::None:
        return x;
    case EpilogueActivateType::Relu:
        return x > 0.0f ? x : 0.0f;
    case EpilogueActivateType::Relu6:
        return std::min(std::max(x, 0.0f), 6.0f);
    case EpilogueActivateType::LeakyRelu:
        return x > 0.0f ? x : ep.alpha * x;
    case EpilogueActivateType::Sigmoid:
        return 1.0f / (1.0f + std::exp(-x));
    case EpilogueActivateType::Tanh:
        return std::tanh(x);
    case EpilogueActivateType::Gelu: {
        constexpr float c = 0.7978845608028654f; // sqrt(2/pi)
        return 0.5f * x * (1.0f + std::tanh(c * (x + 0.044715f * x * x * x)));
    }
    case EpilogueActivateType::GeluExact:
        return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f));
    case EpilogueActivateType::Silu:
        return x / (1.0f + std::exp(-x)); // x * sigmoid(x)
    case EpilogueActivateType::HardSwish: {
        float relu6 = std::min(std::max(x + 3.0f, 0.0f), 6.0f);
        return x * relu6 * (ep.beta / 6.0f);
    }
    case EpilogueActivateType::Elu:
        return x > 0.0f ? x : ep.alpha * (std::exp(x) - 1.0f);
    }
    return x;
}

inline float apply_epilogue(const Epilogue& ep, float x, int64_t channel)
{
    // activate(clamp(x)) first, then the quantization stage — the row index is
    // only read by that stage.
    x = apply_epilogue(ep, x);
    switch (ep.quant) {
    case EpilogueQuantType::None:
        return x;
    case EpilogueQuantType::Requantize:
        return std::round(x / epilogue_quant_scale(ep, channel)) +
               static_cast<float>(epilogue_quant_zero(ep, channel));
    case EpilogueQuantType::Dequantize:
        return (x - static_cast<float>(epilogue_quant_zero(ep, channel))) *
               epilogue_quant_scale(ep, channel);
    }
    return x;
}

} // namespace nnops

namespace nnops::backend::cpu {

using namespace simd;
using namespace nnops::kernel;

/// The per-row / per-channel entry when present, else the per-tensor scalar.
inline int32_t quant_zp_at(const QuantParams& q, int64_t idx) noexcept
{
    return (q.zero_point_data != nullptr) ? q.zero_point_data[idx] : q.zero_point;
}
inline float quant_scale_at(const QuantParams& q, int64_t idx) noexcept
{
    return (q.scale_data != nullptr) ? q.scale_data[idx] : q.scale;
}

/// Recover Σ (qa − zp_a)·(qb − zp_b) from a raw int32 accumulate; exact over the
/// int8 range. Shared with the reference so the two agree bit-for-bit.
inline int32_t matmul_int8_compensate(int32_t raw, int32_t u8_offset, int32_t zp_a, int32_t zp_b,
                                      int32_t r_a, int32_t r_b, int32_t k) noexcept
{
    return raw - (u8_offset + zp_a) * r_b - zp_b * r_a + k * zp_a * zp_b;
}

/// Requantize a compensated int32 accumulate: clamp(round(acc·scale) + zp_out,
/// lo, hi), lo/hi being −128..127 for s8 and 0..255 for u8.
template <class TOut>
inline TOut matmul_int8_requant(int32_t acc, float requant_scale, int32_t zp_out) noexcept
{
    constexpr float kMin = std::is_same_v<TOut, uint8_t> ? 0.0f : -128.0f;
    constexpr float kMax = std::is_same_v<TOut, uint8_t> ? 255.0f : 127.0f;
    const float zpf = static_cast<float>(zp_out);
    const float x =
        std::min(std::max(static_cast<float>(acc) * requant_scale, kMin - zpf), kMax - zpf);
    // ONNX QuantizeLinear: round the quotient nearest-even, then add the zero
    // point. The vector pass and the arch `requantize_8` do the same.
    return static_cast<TOut>(static_cast<int32_t>(std::nearbyintf(x)) + zp_out);
}

/// The s8 form, so a call site needs no template argument.
inline int8_t matmul_int8_requant(int32_t acc, float requant_scale, int32_t zp_out) noexcept
{
    return matmul_int8_requant<int8_t>(acc, requant_scale, zp_out);
}

/// (s_a · s_b) / s_out: the association ORT's QLinearConv uses
/// (`input_scale * weight_scale / output_scale`). Folding the output scale into
/// one of the two scales first is the same product but rounds differently and
/// flips a code at a tie.
inline float matmul_int8_requant_scale(float s_a, float s_b, float out_scale) noexcept
{
    return (s_a * s_b) / out_scale;
}

// =========================================================================
//  int8 output pass — a whole output row, vectorized
// =========================================================================

/// The row-constant half of the int8 epilogue.
struct Int8EpilogueRow {
    int32_t a_bias_offset;   ///< A-pack shift the kernels left in the accumulate
    int32_t zp_a;            ///< A zero point for this row
    int32_t r_a;             ///< Σ_k qa[m,k]
    const int32_t* r_b;      ///< Σ_k qb[k,n], indexed by column
    const int32_t* zp_b;     ///< per-channel B zero points, or nullptr
    int32_t zp_b_scalar;     ///< B zero point when zp_b is null
    double s_a;              ///< A scale for this row
    const float* s_b;        ///< per-channel B scales, or nullptr
    float s_b_scalar;        ///< B scale when s_b is null
    double out_scale;        ///< output scale
    int32_t zp_out;          ///< output zero point
    int32_t k;               ///< reduction depth
    bool relu;               ///< fuse Relu before the requant
    int32_t bias;            ///< row-constant int32 bias (Conv2D's [OC]), or 0
    const int32_t* col_bias; ///< per-column int32 bias, or nullptr
    bool compensate;         ///< the −coef_zp·zp_b[n] half is live
    bool col_term;           ///< the −coef_rb·r_b[n] half is live
};

/// Compensate, bias and relu one output row of the raw int32 accumulator, in place.
inline void int8_epilogue_row_s32(int32_t* c, int64_t n0, int64_t n1,
                                  const Int8EpilogueRow& p) noexcept
{
    const int32_t coef_rb = p.a_bias_offset + p.zp_a;
    const int32_t coef_zp = p.r_a - p.k * p.zp_a;
    int64_t n = n0;

    const bool biased = (p.bias != 0);
    const bool col_biased = (p.col_bias != nullptr);
#if defined(NNOPS_ARCH_X86_64)
    const __m256i vcrb = _mm256_set1_epi32(coef_rb);
    const __m256i vczp = _mm256_set1_epi32(coef_zp);
    const __m256i vbias = _mm256_set1_epi32(p.bias);
    for (; n + 8 <= n1; n += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + n));
        if (p.col_term) {
            v = _mm256_sub_epi32(
                v, _mm256_mullo_epi32(
                       vcrb, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.r_b + n))));
        }
        if (p.compensate) {
            const __m256i zps =
                p.zp_b ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.zp_b + n)) :
                         _mm256_set1_epi32(p.zp_b_scalar);
            v = _mm256_sub_epi32(v, _mm256_mullo_epi32(vczp, zps));
        }
        if (biased) {
            v = _mm256_add_epi32(v, vbias);
        }
        if (col_biased) {
            v = _mm256_add_epi32(
                v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.col_bias + n)));
        }
        if (p.relu) {
            v = _mm256_max_epi32(v, _mm256_setzero_si256());
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c + n), v);
    }
#elif defined(NNOPS_ARCH_AARCH64)
    const int32x4_t vcrb = vdupq_n_s32(coef_rb);
    const int32x4_t vczp = vdupq_n_s32(coef_zp);
    const int32x4_t vbias = vdupq_n_s32(p.bias);
    for (; n + 4 <= n1; n += 4) {
        int32x4_t v = vld1q_s32(c + n);
        if (p.col_term) {
            v = vsubq_s32(v, vmulq_s32(vcrb, vld1q_s32(p.r_b + n)));
        }
        if (p.compensate) {
            const int32x4_t zps = p.zp_b ? vld1q_s32(p.zp_b + n) : vdupq_n_s32(p.zp_b_scalar);
            v = vsubq_s32(v, vmulq_s32(vczp, zps));
        }
        if (biased) {
            v = vaddq_s32(v, vbias);
        }
        if (col_biased) {
            v = vaddq_s32(v, vld1q_s32(p.col_bias + n));
        }
        if (p.relu) {
            v = vmaxq_s32(v, vdupq_n_s32(0));
        }
        vst1q_s32(c + n, v);
    }
#endif

    for (; n < n1; ++n) {
        int32_t v = c[n];
        if (p.col_term) {
            v -= coef_rb * p.r_b[n];
        }
        if (p.compensate) {
            v -= coef_zp * (p.zp_b ? p.zp_b[n] : p.zp_b_scalar);
        }
        if (p.bias != 0) {
            v += p.bias;
        }
        if (p.col_bias) {
            v += p.col_bias[n];
        }
        if (p.relu) {
            v = std::max(v, 0);
        }
        c[n] = v;
    }
}

/// The identity-compensation s32 output: raw + bias [+ relu], in place.
inline void int8_epilogue_row_bias(int32_t* c, int64_t n0, int64_t n1,
                                   const Int8EpilogueRow& p) noexcept
{
    const bool biased = (p.bias != 0);
    const bool col_biased = (p.col_bias != nullptr);
    int64_t n = n0;
#if defined(NNOPS_ARCH_X86_64)
    const __m256i vbias = _mm256_set1_epi32(p.bias);
    for (; n + 8 <= n1; n += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + n));
        if (biased) {
            v = _mm256_add_epi32(v, vbias);
        }
        if (col_biased) {
            v = _mm256_add_epi32(
                v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.col_bias + n)));
        }
        if (p.relu) {
            v = _mm256_max_epi32(v, _mm256_setzero_si256());
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c + n), v);
    }
#elif defined(NNOPS_ARCH_AARCH64)
    const int32x4_t vbias = vdupq_n_s32(p.bias);
    for (; n + 4 <= n1; n += 4) {
        int32x4_t v = vld1q_s32(c + n);
        if (biased) {
            v = vaddq_s32(v, vbias);
        }
        if (col_biased) {
            v = vaddq_s32(v, vld1q_s32(p.col_bias + n));
        }
        if (p.relu) {
            v = vmaxq_s32(v, vdupq_n_s32(0));
        }
        vst1q_s32(c + n, v);
    }
#endif

    for (; n < n1; ++n) {
        int32_t v = c[n];
        if (p.bias != 0) {
            v += p.bias;
        }
        if (p.col_bias) {
            v += p.col_bias[n];
        }
        if (p.relu) {
            v = std::max(v, 0);
        }
        c[n] = v;
    }
}

/// Compensate, bias and requantize one output row into s8 or u8. TOut picks the
/// clamp range and the saturating pack, the expression before it being shared.
template <class TOut>
inline void int8_epilogue_row_quant(const int32_t* c, TOut* out, int64_t n0, int64_t n1,
                                    const Int8EpilogueRow& p) noexcept
{
    constexpr bool kU8 = std::is_same_v<TOut, uint8_t>;
    constexpr float kMin = kU8 ? 0.0f : -128.0f;
    constexpr float kMax = kU8 ? 255.0f : 127.0f;
    const int32_t coef_rb = p.a_bias_offset + p.zp_a;
    const int32_t coef_zp = p.r_a - p.k * p.zp_a;
    const bool biased = (p.bias != 0);
    const bool col_biased = (p.col_bias != nullptr);
    // s_a / s_out once per row: a per-channel weight scale is then one multiply.
    // The per-channel requant multiplier is `(s_a * s_w) / s_out`, the
    // association ORT's QLinearConv uses: its real multiplier is
    // `input_scale * weight_scale / output_scale`. Folding differently —
    // `(s_a / s_out) * s_w` or `(s_w / s_out) * s_a` — is the same product but
    // rounds to a different f32 and flips a code at a tie.
    const float s_af = static_cast<float>(p.s_a);
    const float out_f = static_cast<float>(p.out_scale);
    const float req_scalar = (s_af * p.s_b_scalar) / out_f;
    const float zpf = static_cast<float>(p.zp_out);
    int64_t n = n0;
#if defined(NNOPS_ARCH_X86_64)
    const __m256i vcrb = _mm256_set1_epi32(coef_rb);
    const __m256i vczp = _mm256_set1_epi32(coef_zp);
    const __m256i vbias = _mm256_set1_epi32(p.bias);
    const __m256i vzp = _mm256_set1_epi32(p.zp_out);
    const __m256 vsa = _mm256_set1_ps(s_af);
    const __m256 vout = _mm256_set1_ps(out_f);
    const __m256 vreq = _mm256_set1_ps(req_scalar);
    const __m256 vmin = _mm256_set1_ps(kMin - zpf);
    const __m256 vmax = _mm256_set1_ps(kMax - zpf);
    for (; n + 8 <= n1; n += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + n));
        if (p.col_term) {
            v = _mm256_sub_epi32(
                v, _mm256_mullo_epi32(
                       vcrb, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.r_b + n))));
        }
        if (p.compensate) {
            const __m256i zps =
                p.zp_b ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.zp_b + n)) :
                         _mm256_set1_epi32(p.zp_b_scalar);
            v = _mm256_sub_epi32(v, _mm256_mullo_epi32(vczp, zps));
        }
        if (biased) {
            v = _mm256_add_epi32(v, vbias);
        }
        if (col_biased) {
            v = _mm256_add_epi32(
                v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.col_bias + n)));
        }
        if (p.relu) {
            v = _mm256_max_epi32(v, _mm256_setzero_si256());
        }

        __m256 f = _mm256_cvtepi32_ps(v);
        f = _mm256_mul_ps(
            f, p.s_b ? _mm256_div_ps(_mm256_mul_ps(vsa, _mm256_loadu_ps(p.s_b + n)), vout) :
                       vreq);
        f = _mm256_min_ps(_mm256_max_ps(f, vmin), vmax);
        // Round the rescaled value nearest-even, then add the zero point (ONNX
        // QuantizeLinear order). `cvtps` is the nearest-even convert.
        const __m256i q = _mm256_add_epi32(_mm256_cvtps_epi32(f), vzp);
        const __m128i i16 =
            _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        __m128i v8;
        if constexpr (kU8) {
            v8 = _mm_packus_epi16(i16, i16);
        } else {
            v8 = _mm_packs_epi16(i16, i16);
        }
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + n), v8);
    }
#elif defined(NNOPS_ARCH_AARCH64)
    const int32x4_t vcrb = vdupq_n_s32(coef_rb);
    const int32x4_t vczp = vdupq_n_s32(coef_zp);
    const int32x4_t vbias = vdupq_n_s32(p.bias);
    const int32x4_t vzp = vdupq_n_s32(p.zp_out);
    const float32x4_t vsa = vdupq_n_f32(s_af);
    const float32x4_t vout = vdupq_n_f32(out_f);
    const float32x4_t vreq = vdupq_n_f32(req_scalar);
    const float32x4_t vmin = vdupq_n_f32(kMin - zpf);
    const float32x4_t vmax = vdupq_n_f32(kMax - zpf);
    // With a zero output zero point the store's own saturating narrowing lands
    // on exactly the clamp's bytes, so the float min/max and the integer add are
    // dead — the three instructions a requantizing store can drop. The
    // saturating narrowing handles an out-of-range product either way. The
    // rounding is nearest-even, like the rest of the quantize paths. The choice
    // is branched once per row: a live branch inside the loop measured the
    // saving back.
    const auto rows = [&](auto clamp_tag) {
        for (int64_t j = n0; j + 4 <= n1; j += 4) {
            int32x4_t v = vld1q_s32(c + j);
            if (p.col_term) {
                v = vsubq_s32(v, vmulq_s32(vcrb, vld1q_s32(p.r_b + j)));
            }
            if (p.compensate) {
                const int32x4_t zps = p.zp_b ? vld1q_s32(p.zp_b + j) : vdupq_n_s32(p.zp_b_scalar);
                v = vsubq_s32(v, vmulq_s32(vczp, zps));
            }
            if (biased) {
                v = vaddq_s32(v, vbias);
            }
            if (col_biased) {
                v = vaddq_s32(v, vld1q_s32(p.col_bias + j));
            }
            if (p.relu) {
                v = vmaxq_s32(v, vdupq_n_s32(0));
            }

            float32x4_t f = vcvtq_f32_s32(v);
            f = vmulq_f32(
                f, p.s_b ? vdivq_f32(vmulq_f32(vsa, vld1q_f32(p.s_b + j)), vout) : vreq);
            // Nearest-even, then the zero point (ONNX QuantizeLinear order).
            int32x4_t q;
            if constexpr (decltype(clamp_tag)::value) {
                f = vminq_f32(vmaxq_f32(f, vmin), vmax);
                q = vaddq_s32(vcvtnq_s32_f32(f), vzp);
            } else {
                q = vcvtnq_s32_f32(f);
            }
            const int16x4_t i16 = vqmovn_s32(q);
            if constexpr (kU8) {
                const uint8x8_t v8 = vqmovun_s16(vcombine_s16(i16, i16));
                vst1_lane_u32(reinterpret_cast<uint32_t*>(out + j), vreinterpret_u32_u8(v8), 0);
            } else {
                const int8x8_t v8 = vqmovn_s16(vcombine_s16(i16, i16));
                vst1_lane_s32(reinterpret_cast<int32_t*>(out + j), vreinterpret_s32_s8(v8), 0);
            }
        }
    };
    if (p.zp_out != 0) {
        rows(std::true_type{});
    } else {
        rows(std::false_type{});
    }
    n = n0 + ((n1 - n0) & ~int64_t{3});
#endif

    for (; n < n1; ++n) {
        int32_t v = c[n];
        if (p.col_term) {
            v -= coef_rb * p.r_b[n];
        }
        if (p.compensate) {
            v -= coef_zp * (p.zp_b ? p.zp_b[n] : p.zp_b_scalar);
        }
        if (p.bias != 0) {
            v += p.bias;
        }
        if (p.col_bias) {
            v += p.col_bias[n];
        }
        if (p.relu) {
            v = std::max(v, 0);
        }
        const float req = (s_af * (p.s_b ? p.s_b[n] : p.s_b_scalar)) / out_f;
        out[n] = matmul_int8_requant<TOut>(v, req, p.zp_out);
    }
}

/// The SIMD vector for element type T: v_load(float*) → v_f32x8, v_load(half*)
/// → v_f16x8.
template <typename T> using vec_for = decltype(v_load(std::declval<const T*>()));

/// Apply an epilogue to one SIMD vector. `type_tag` only picks the f32 / f16
/// overloads of v_set1 and v_zero; every type is a min/max decomposition, so one
/// kernel serves f32x8, f16x8 and all backends.
/// The Q→DQ round trip on eight f32 lanes — apply_epilogue_qdq's vector twin,
/// lane for lane (round the quotient nearest-even, add the zero point, then the
/// clamp to the storage range).
inline v_f32x8 apply_epilogue_qdq_vec(const Epilogue& ep, v_f32x8 vx)
{
    const v_f32x8 z = v_set1_f32x8(static_cast<float>(ep.qdq_zero_point));
    vx = v_add(v_round_even(v_mul(vx, v_set1_f32x8(1.0f / ep.qdq_scale))), z);
    vx = v_min(v_max(vx, v_set1_f32x8(static_cast<float>(ep.qdq_min))),
               v_set1_f32x8(static_cast<float>(ep.qdq_max)));
    return v_mul(v_sub(vx, z), v_set1_f32x8(ep.qdq_scale));
}

/// True when the vector epilogue is exact against the scalar one: the min/max
/// forms and the round trip are all one correctly-rounded operation per step.
/// The transcendental activations are close but not bit-identical, so those
/// keep the scalar lane loop.
inline bool epilogue_vector_exact(const Epilogue& ep) noexcept
{
    switch (ep.type) {
    case EpilogueActivateType::None:
    case EpilogueActivateType::Relu:
    case EpilogueActivateType::Relu6:
    case EpilogueActivateType::LeakyRelu:
    case EpilogueActivateType::HardSwish:
        return true;
    default:
        return false;
    }
}

/// The gate for a *floating-point* destination: an fp pass stores the
/// dequantized value as-is, so the vector form's f32-level differences from
/// std::exp/std::erf are invisible to the operator's contract — and the fp
/// write-back routes already apply exactly this form (apply_epilogue_row), so
/// the same graph gives the same values whether it rode the fp or the int8
/// route. Every activation takes it: the scalar lane loop cost a scalar
/// exp/erf per element on the model shapes (YOLO q8's fused SiLU in the
/// dequantizing write-back ran ~10x the vectorized standalone activation, and
/// a wide-N MLP's fused GELU made the scalar erf cost more than the int8 GEMM
/// saved). Its tests compare against the fp route's tolerance (the same 1e-5
/// the fp epilogue tests use), not bit for bit.
///
/// An integer destination keeps `epilogue_vector_exact` in both cases: its
/// requantize turns the last bits into a code, and a tie must not move.
inline bool epilogue_vector_fp_out(const Epilogue& /*ep*/) noexcept
{
    return true;
}

template <typename T>
inline vec_for<T> apply_epilogue_vec(const Epilogue& ep, const T* type_tag, vec_for<T> vx)
{
    // Round trip, clamp, then activate — the scalar overload's contract. Only
    // paid when a stage is set.
    if (ep.qdq_scale > 0.0f) {
        if constexpr (std::is_same_v<T, half>) {
            vx = v_cvt_f32_to_f16(apply_epilogue_qdq_vec(ep, v_cvt_f16_to_f32(vx)));
        } else {
            vx = apply_epilogue_qdq_vec(ep, vx);
        }
    }
    if (ep.min_clip > -std::numeric_limits<float>::infinity() ||
        ep.max_clip < std::numeric_limits<float>::infinity()) {
        vx = v_min(v_max(vx, v_set1(type_tag, ep.min_clip)), v_set1(type_tag, ep.max_clip));
    }
    switch (ep.type) {
    case EpilogueActivateType::None:
        return vx;
    case EpilogueActivateType::Relu:
        return v_relu(vx, v_zero(type_tag));
    case EpilogueActivateType::Relu6:
        return v_min(v_max(vx, v_zero(type_tag)), v_set1(type_tag, 6.0f));
    case EpilogueActivateType::LeakyRelu:
        return v_leaky_relu(vx, v_zero(type_tag), v_set1(type_tag, ep.alpha));
    case EpilogueActivateType::Sigmoid:
        return v_sigmoid(vx, v_set1(type_tag, 1.0f));
    case EpilogueActivateType::Tanh:
        return v_tanh(vx);
    case EpilogueActivateType::Gelu: {
        constexpr float c = 0.7978845608028654f;
        return v_gelu(vx, v_set1(type_tag, 0.5f), v_set1(type_tag, 1.0f), v_set1(type_tag, c),
                      v_set1(type_tag, 0.044715f));
    }
    case EpilogueActivateType::GeluExact: {
        // The erf body is f32 lanes, like the standalone activation kernel: a
        // half row widens once and narrows once.
        if constexpr (std::is_same_v<T, half>) {
            v_f32x8 f = v_cvt_f16_to_f32(vx);
            f = v_mul(v_mul(v_set1_f32x8(0.5f), f),
                      v_add(v_set1_f32x8(1.0f),
                            v_erf(v_mul(f, v_set1_f32x8(0.7071067811865476f)))));
            return v_cvt_f32_to_f16(f);
        } else {
            return v_mul(v_mul(v_set1(type_tag, 0.5f), vx),
                         v_add(v_set1(type_tag, 1.0f),
                               v_erf(v_mul(vx, v_set1(type_tag, 0.7071067811865476f)))));
        }
    }
    case EpilogueActivateType::Silu:
        return v_silu(vx, v_set1(type_tag, 1.0f));
    case EpilogueActivateType::HardSwish:
        return v_hard_swish(vx, v_zero(type_tag), v_set1(type_tag, 3.0f), v_set1(type_tag, 6.0f),
                            v_set1(type_tag, ep.beta / 6.0f));
    case EpilogueActivateType::Elu:
        return v_elu(vx, v_zero(type_tag), v_set1(type_tag, ep.alpha), v_set1(type_tag, 1.0f));
    }
    return vx;
}

// =========================================================================
//  The fp write-back sequence — bias, residual order, activation
// =========================================================================
//
// Every fp route ends the same way: add the bias, fold the destination's old
// value in (the residual) on whichever side of the activation the operator's
// order asks for, apply the epilogue, store. Only where the operands live
// differs — a memory run, a live register vector, one element of a strided
// walk — so the sequence lives here once per operand kind rather than once per
// route, and the residual order is decided in one place. pre_act implies
// add_to: the residual is the same value either way.
//
// The quant stage is a per-channel table read element by element, which is what
// drops a run to the scalar path; the vector forms apply the clip and the
// activation only. A route whose epilogue has no quant stage — every fp one
// today — pays nothing for the distinction.

/// One element: epilogue(clamp) with the destination's old value folded in
/// before (@p pre_act) or after the activation, then stored.
template <class T>
inline void apply_epilogue_store(T* dst, float x, const Epilogue& ep, int64_t quant_idx,
                                 bool add_to, bool pre_act)
{
    if (add_to && pre_act) {
        x += s_load(dst);
    }
    x = nnops::apply_epilogue(ep, x, quant_idx);
    if (add_to && !pre_act) {
        x += s_load(dst);
    }
    s_store(dst, x);
}

/// The same sequence for an accumulator that is already a vector: the caller has
/// added the bias, the residual comes from the destination.
template <class T>
inline vec_for<T> apply_epilogue_vec_dst(const Epilogue& ep, const T* type_tag, vec_for<T> v,
                                         const T* dst, bool add_to, bool pre_act)
{
    if (add_to && pre_act) {
        v = v_add(v, v_load(dst));
    }
    v = apply_epilogue_vec(ep, type_tag, v);
    if (add_to && !pre_act) {
        v = v_add(v, v_load(dst));
    }
    return v;
}

/// A contiguous run of an output row, `src` to `dst`:
///
///     dst[i] = epilogue(src[i] + bias[·] + [residual]) [+ residual]
///
/// @p bias is one value for the whole run when @p bias_step is 0, one per
/// element when it is 1, and absent when the pointer is null. The quant stage is
/// indexed by output channel — @p quant_idx + i·@p quant_step — which is 1 for a
/// run over channels and 0 for a run over pixels inside one channel. `src` and
/// `dst` may alias; the residual, always the destination's own old value, is
/// read before the store.
template <class T>
inline void apply_epilogue_row(T* dst, const T* src, int64_t n, const T* bias, int64_t bias_step,
                               const Epilogue& ep, int64_t quant_idx, int64_t quant_step,
                               bool add_to, bool pre_act)
{
    constexpr int L = simd_lane_for<T>;
    const T* type_tag = nullptr;
    const bool pre = add_to && pre_act;
    const bool post = add_to && !pre_act;
    int64_t i = 0;

    if (ep.quant == EpilogueQuantType::None && bias_step <= 1) {
        const auto vb = v_set1(type_tag, bias ? s_load(bias) : 0.0f);
        for (; i + L <= n; i += L) {
            vec_for<T> v = v_load(src + i);
            if (bias != nullptr) {
                v = v_add(v, bias_step == 0 ? vb : v_load(bias + i));
            }
            if (pre) {
                v = v_add(v, v_load(dst + i));
            }
            v = apply_epilogue_vec(ep, type_tag, v);
            if (post) {
                v = v_add(v, v_load(dst + i));
            }
            v_store(dst + i, v);
        }
    }

    for (; i < n; ++i) {
        float x = s_load(src + i);
        if (bias != nullptr) {
            x += s_load(bias + i * bias_step);
        }
        if (pre) {
            x += s_load(dst + i);
        }
        x = nnops::apply_epilogue(ep, x, quant_idx + i * quant_step);
        if (post) {
            x += s_load(dst + i);
        }
        s_store(dst + i, x);
    }
}

/// A specialized in-place activation pass for the two f16-heavy epilogues.
/// Hoisting the constants and unrolling two vectors per iteration removes the
/// per-vector switch/dispatch that dominated the f16 pass (the vector is only
/// 8 lanes wide either way, so that overhead did not shrink with the dtype).
template <class T, EpilogueActivateType ACT>
inline void epilogue_inplace_fast(int M, int N, T* data, int ld,
                                  const Epilogue& ep) noexcept
{
    constexpr int L = simd_lane_for<T>;
    const T* const tag = data;
    const auto vzero = v_zero(tag);
    const auto v3 = v_set1(tag, 3.0f);
    const auto v6 = v_set1(tag, 6.0f);
    const auto vscale = v_set1(tag, ep.beta / 6.0f);
    const auto vone = v_set1(tag, 1.0f);
    const auto op = [&](auto x) {
        if constexpr (ACT == EpilogueActivateType::HardSwish) {
            return v_hard_swish(x, vzero, v3, v6, vscale);
        } else {
            return v_silu(x, vone);
        }
    };
    for (int m = 0; m < M; ++m) {
        T* row = data + m * ld;
        int n = 0;
        for (; n + 2 * L <= N; n += 2 * L) {
            const auto a = v_load(row + n);
            const auto b = v_load(row + n + L);
            v_store(row + n, op(a));
            v_store(row + n + L, op(b));
        }
        for (; n + L <= N; n += L) {
            v_store(row + n, op(v_load(row + n)));
        }
        for (; n < N; ++n) {
            s_store(&row[n], nnops::apply_epilogue(ep, s_load(&row[n])));
        }
    }
}

/// data = epilogue(data + bias) + add_src, in place over an M×N row-major tile.
/// `add_src` is dense M×N (row stride N), added after the activation — how the
/// Conv2D residual fuses into the same write-back pass.
template <class T>
void epilogue_inplace(int M, int N, T* data, int ld, const T* bias, const Epilogue& epilogue,
                      const T* add_src = nullptr, bool add_to = false)
{
    constexpr int L = simd_lane_for<T>;
    {
        constexpr float kInf = std::numeric_limits<float>::infinity();
        if (bias == nullptr && add_src == nullptr && epilogue.qdq_scale <= 0.0f &&
            epilogue.quant == nnops::EpilogueQuantType::None &&
            epilogue.min_clip == -kInf && epilogue.max_clip == kInf) {
            if (epilogue.type == EpilogueActivateType::HardSwish) {
                epilogue_inplace_fast<T, EpilogueActivateType::HardSwish>(M, N, data, ld,
                                                                          epilogue);
                return;
            }
            if (epilogue.type == EpilogueActivateType::Silu) {
                epilogue_inplace_fast<T, EpilogueActivateType::Silu>(M, N, data, ld, epilogue);
                return;
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        T* row = data + m * ld;
        const T* add_row = (add_to && add_src) ? add_src + m * N : nullptr;
        int n = 0;

        for (; n + L <= N; n += L) {
            auto v_data = v_load(row + n);

            if (bias) {
                auto v_bias = v_load(bias + n);
                v_data = v_add(v_data, v_bias);
            }

            v_data = apply_epilogue_vec(epilogue, row + n, v_data);

            if (add_row) {
                v_data = v_add(v_data, v_load(add_row + n));
            }

            v_store(row + n, v_data);
        }

        for (; n < N; ++n) {
            float val = s_load(&row[n]);
            if (bias) {
                val += s_load(&bias[n]);
            }
            val = nnops::apply_epilogue(epilogue, val);
            if (add_row) {
                val += s_load(&add_row[n]);
            }
            s_store(&row[n], val);
        }
    }
}

/// Everything the int8 tile epilogue needs beyond the tile itself. The per-token /
/// per-channel arrays are indexed by the *global* output row / column, so a tile
/// can be handled on its own; the per-row bias offsets are applied by the caller.
struct Int8EpilogueParams {
    const int32_t* r_a;  ///< Σ_k A[m,k]
    const float* s_a;    ///< per-token A scales, or nullptr
    const int32_t* zp_a; ///< per-token A zero points, or nullptr
    const int32_t* r_b;  ///< Σ_k B[k,n]
    const float* s_b;    ///< per-channel B scales, or nullptr
    const int32_t* zp_b; ///< per-channel B zero points, or nullptr
    float s_a_scalar, s_b_scalar;
    int32_t zp_a_scalar, zp_b_scalar;
    double out_scale;
    int32_t zp_out;
    /// Per output row (m0 + r) overrides of out_scale/zp_out — the epilogue's
    /// Requantize stage, or a per-row table on the destination. nullptr keeps
    /// the scalar pair.
    const float* row_out_scales = nullptr;
    const int32_t* row_out_zps = nullptr;
    int32_t a_bias_offset;
    int32_t k;
    bool relu;
    /// The two halves, independently gated: compensate → per element, reads r_a;
    /// col_term → per column, reads r_b. An integer destination does not itself
    /// force the sweep: a symmetric s8 W8A8 setup requantizes from the raw
    /// accumulate with both flags clear.
    bool compensate;
    bool col_term;
    const int32_t* bias;     ///< row int32 bias (Conv2D's [OC] or a folded row term)
    const int32_t* col_bias; ///< column int32 bias (MatMul [N], Conv2D)
    int8_t* out;             ///< s8 destination; nullptr → s32 or u8 (see out_u8)
    uint8_t* out_u8;         ///< u8 destination; takes precedence over out
    int ldc_out;
};

inline int32_t int8_zp_at(const int32_t* data, int32_t scalar, int64_t i) noexcept
{
    return data ? data[i] : scalar;
}
inline float int8_scale_at(const float* data, float scalar, int64_t i) noexcept
{
    return data ? data[i] : scalar;
}

/// Apply the int8 output pass to one C tile — rows [m0, m0+mc) × columns
/// [n0, n0+nc) — at last_k, on the tile the MMA just produced, so C is never
/// swept again.
inline void int8_epilogue_tile(const Int8EpilogueParams& p, int32_t* c, int ldc, int64_t m0, int n0,
                               int64_t mc, int64_t nc) noexcept
{
    for (int64_t r = 0; r < mc; ++r) {
        const int64_t m = m0 + r;
        const Int8EpilogueRow row{
            p.a_bias_offset,
            int8_zp_at(p.zp_a, p.zp_a_scalar, m),
            p.compensate ? p.r_a[m] : 0,
            p.r_b,
            p.zp_b,
            p.zp_b_scalar,
            (p.out || p.out_u8) ? static_cast<double>(int8_scale_at(p.s_a, p.s_a_scalar, m)) : 0.0,
            p.s_b,
            p.s_b_scalar,
            p.row_out_scales ? p.row_out_scales[m] : p.out_scale,
            p.row_out_zps ? p.row_out_zps[m] : p.zp_out,
            p.k,
            p.relu,
            p.bias ? p.bias[m] : 0,
            p.col_bias,
            p.compensate,
            p.col_term,
        };
        if (p.out_u8 != nullptr) {
            int8_epilogue_row_quant<uint8_t>(c + r * ldc, p.out_u8 + m * p.ldc_out, n0, n0 + nc,
                                             row);
        } else if (p.out != nullptr) {
            int8_epilogue_row_quant<int8_t>(c + r * ldc, p.out + m * p.ldc_out, n0, n0 + nc, row);
        } else if (p.compensate || p.col_term) {
            int8_epilogue_row_s32(c + r * ldc, n0, n0 + nc, row);
        } else {
            int8_epilogue_row_bias(c + r * ldc, n0, n0 + nc, row);
        }
    }
}

// =========================================================================
//  fp output pass — compensate, dequantize, clip, activate
// =========================================================================
// Per column n of one output row:
//   acc = raw[n] − coef_rb·R_b[n] − coef_zp·zp_b[n] + row_off
//   out = ep(clamp(float(acc)·(s_a·s_b[n]) + bias + col_bias + C_old,
//                  min_clip, max_clip))
//
// C_old is the destination's own value, read before the store: the
// pre-activation residual, which joins the sum the clip and the activation see.

/// The row-constant half of the fp output pass. TOut is the destination's
/// element type — an fp one stores the value, an integer one requantizes it;
/// TBias is the bias's, which follows the destination on an fp one and is f32
/// whenever the value the bias joins is a float.
template <class TOut, class TBias = TOut> struct DqEpilogueRow {
    int32_t coef_rb; ///< a_bias_offset + zp_a
    int32_t coef_zp; ///< r_a − k·zp_a
    bool compensate; ///< the −coef_zp·zp_b[n] half is live
    bool col_term;   ///< the −coef_rb·r_b[n] half is live
    /// −zp_b·(r_a − k·zp_a) for this row, precomputed by the caller; 0 when the
    /// caller folded nothing.
    int32_t row_off;
    int32_t a_bias_offset;
    int32_t zp_a;
    int32_t r_a;
    const int32_t* r_b;  ///< Σ_k qb[k,n], indexed by column
    const int32_t* zp_b; ///< per-channel B zero points, or nullptr
    int32_t zp_b_scalar;
    float s_a;        ///< A scale for this row
    const float* s_b; ///< per-channel B scales, or nullptr
    float s_b_scalar;
    float bias;           ///< output-row bias, added before the clip (0 if none)
    const TBias* col_bias; ///< per-column bias, indexed by absolute column, or null
    /// A per-column bias in the int32 accumulate domain, scaled by this row's
    /// (s_a·s_b[n]) on the way into the float — the bias form an integer
    /// destination's caller hands over. Null → none; col_bias wins if both.
    const int32_t* col_bias_i32;
    int32_t k;
    const Epilogue* ep; ///< round trip + clip bounds + activation
    bool residual;      ///< add the destination's old value before the clip
    /// An integer destination: the fp value is requantized on the way out with
    /// (out_scale, out_zp), clamped to the storage range.
    float out_scale = 1.0f;
    int32_t out_zp = 0;
};

template <class TOut, class TBias = TOut>
inline void dq_epilogue_row(const int32_t* c, TOut* out, int64_t n0, int64_t n1,
                            const DqEpilogueRow<TOut, TBias>& p) noexcept
{
    constexpr bool kIntOut = std::is_same_v<TOut, int8_t> || std::is_same_v<TOut, uint8_t>;
    const Epilogue& ep = *p.ep;
    // A staged epilogue (round trip) has work even when the activation is None.

    int64_t n = n0;

#if defined(NNOPS_ARCH_X86_64)
    const __m256i vcrb = _mm256_set1_epi32(p.coef_rb);
    const __m256i vczp = _mm256_set1_epi32(p.coef_zp);
    const __m256i vrow = _mm256_set1_epi32(p.row_off);
    const __m256 vsa = _mm256_set1_ps(p.s_a);
    const __m256 vsbs = _mm256_set1_ps(p.s_b_scalar);
    const __m256 vmin = _mm256_set1_ps(ep.min_clip);
    const __m256 vmax = _mm256_set1_ps(ep.max_clip);
    const __m256 vbias = _mm256_set1_ps(p.bias);
    // A zero bias is skipped: x + 0 turns -0 into +0, and MatMul's outputs are
    // compared bitwise.
    const bool biased = (p.bias != 0.0f);
    const bool col_biased = (p.col_bias != nullptr);
    // The integer store's requantizing constants, hoisted out of the lane loop
    // (the value is the same one `requantize_8` takes per call).
    const __m256 v_inv_out = _mm256_set1_ps(1.0f / p.out_scale);
    const __m256i v_zp_out = _mm256_set1_epi32(p.out_zp);
    alignas(32) float fbuf[8];
    for (; n + 8 <= n1; n += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + n));
        if (p.col_term) {
            v = _mm256_sub_epi32(
                v, _mm256_mullo_epi32(
                       vcrb, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.r_b + n))));
        }
        if (p.compensate) {
            const __m256i zps =
                p.zp_b ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.zp_b + n)) :
                         _mm256_set1_epi32(p.zp_b_scalar);
            v = _mm256_sub_epi32(v, _mm256_mullo_epi32(vczp, zps));
        }
        if (p.row_off != 0) {
            v = _mm256_add_epi32(v, vrow);
        }

        const __m256 sb = p.s_b ? _mm256_loadu_ps(p.s_b + n) : vsbs;
        const __m256 vscale = _mm256_mul_ps(vsa, sb);
        __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(v), vscale);
        if (biased) {
            f = _mm256_add_ps(f, vbias);
        }
        if (col_biased) {
            if constexpr (std::is_same_v<TBias, half>) {
                f = _mm256_add_ps(f, _mm256_cvtph_ps(_mm_loadu_si128(
                                         reinterpret_cast<const __m128i*>(p.col_bias + n))));
            } else {
                f = _mm256_add_ps(f, _mm256_loadu_ps(p.col_bias + n));
            }
        }
        if (p.col_bias_i32 != nullptr) {
            f = _mm256_add_ps(
                f, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(
                                         reinterpret_cast<const __m256i*>(p.col_bias_i32 + n))),
                                 vscale));
        }
        if constexpr (!kIntOut) {
            if (p.residual) {
                if constexpr (std::is_same_v<TOut, half>) {
                    f = _mm256_add_ps(f, _mm256_cvtph_ps(_mm_loadu_si128(
                                             reinterpret_cast<const __m128i*>(out + n))));
                } else {
                    f = _mm256_add_ps(f, _mm256_loadu_ps(out + n));
                }
            }
        }
        // A cheap activation (the min/max forms) folds into vectors exactly,
        // round trip and clip included. An fp destination also takes the exact
        // GELU's vector form — the fp routes write the same value — while the
        // integer destination keeps the scalar lane loop, whose codes a
        // requantize tie may depend on.
        // The vector form on an integer destination too: its requantize still
        // runs `requantize_8` below, but the activation no longer costs a
        // scalar exp/erf per element. The exact-vector activations are
        // unchanged bit for bit; a transcendental can move a code at a tie,
        // which the model-shape timings say is worth it (YOLO q8: a fused
        // SiLU on the requantizing store was most of a 1x1 conv's time).
        const bool vec_epi = epilogue_vector_fp_out(ep);
        if (vec_epi) {
            f = apply_epilogue_vec(ep, static_cast<const float*>(nullptr), v_f32x8(f)).val;
        } else {
            f = _mm256_min_ps(_mm256_max_ps(f, vmin), vmax);
        }

        if constexpr (kIntOut) {
            // Never plain: the value is requantized on the way out. The vector
            // form already has it in registers — round, offset, saturate and
            // store with `requantize_8`'s arithmetic, without its stack round
            // trip; the scalar lane path still goes through the call.
            if (vec_epi) {
                const __m256i qi = _mm256_add_epi32(
                    _mm256_cvtps_epi32(_mm256_mul_ps(f, v_inv_out)), v_zp_out);
                const __m128i i16 = _mm_packs_epi32(_mm256_castsi256_si128(qi),
                                                    _mm256_extracti128_si256(qi, 1));
                const __m128i i8 = std::is_same_v<TOut, uint8_t> ?
                                       _mm_packus_epi16(i16, i16) :
                                       _mm_packs_epi16(i16, i16);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(out + n), i8);
            } else {
                _mm256_store_ps(fbuf, f);
                for (int i = 0; i < 8; ++i) {
                    fbuf[i] = nnops::apply_epilogue(ep, fbuf[i]);
                }
                quant_kernel::requantize_8<TOut>(out + n, fbuf, 1.0f / p.out_scale,
                                                 p.out_zp);
            }
        } else if (vec_epi) {
            if constexpr (std::is_same_v<TOut, half>) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + n),
                                 _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT));
            } else {
                _mm256_storeu_ps(out + n, f);
            }
        } else {
            // The scalar epilogue is the reference's, lane for lane.
            _mm256_store_ps(fbuf, f);
            for (int i = 0; i < 8; ++i) {
                s_store(&out[n + i], nnops::apply_epilogue(ep, fbuf[i]));
            }
        }
    }
#elif defined(NNOPS_ARCH_AARCH64)
    const int32x4_t vcrb = vdupq_n_s32(p.coef_rb);
    const int32x4_t vczp = vdupq_n_s32(p.coef_zp);
    const int32x4_t vrow = vdupq_n_s32(p.row_off);
    const float32x4_t vsa = vdupq_n_f32(p.s_a);
    const float32x4_t vsbs = vdupq_n_f32(p.s_b_scalar);
    const float32x4_t vmin = vdupq_n_f32(ep.min_clip);
    const float32x4_t vmax = vdupq_n_f32(ep.max_clip);
    const float32x4_t vbias = vdupq_n_f32(p.bias);
    // A zero bias is skipped: x + 0 turns -0 into +0, and MatMul's outputs are
    // compared bitwise.
    const bool biased = (p.bias != 0.0f);
    const bool col_biased = (p.col_bias != nullptr);
    alignas(16) float fbuf[4];
    // The integer stages and the dequantize, four lanes at a time. The 8-lane
    // loop below runs it twice per step; the 4-lane loop runs it once.
    const auto deq4 = [&](int64_t at) -> float32x4_t {
        int32x4_t v = vld1q_s32(c + at);
        if (p.col_term) {
            v = vsubq_s32(v, vmulq_s32(vcrb, vld1q_s32(p.r_b + at)));
        }
        if (p.compensate) {
            const int32x4_t zps =
                p.zp_b ? vld1q_s32(p.zp_b + at) : vdupq_n_s32(p.zp_b_scalar);
            v = vsubq_s32(v, vmulq_s32(vczp, zps));
        }
        if (p.row_off != 0) {
            v = vaddq_s32(v, vrow);
        }
        const float32x4_t sb = p.s_b ? vld1q_f32(p.s_b + at) : vsbs;
        const float32x4_t vscale = vmulq_f32(vsa, sb);
        float32x4_t f = vmulq_f32(vcvtq_f32_s32(v), vscale);
        if (biased) {
            f = vaddq_f32(f, vbias);
        }
        if (col_biased) {
            if constexpr (std::is_same_v<TBias, half>) {
                f = vaddq_f32(
                    f, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(p.col_bias + at))));
            } else {
                f = vaddq_f32(f, vld1q_f32(p.col_bias + at));
            }
        }
        if (p.col_bias_i32 != nullptr) {
            f = vaddq_f32(f, vmulq_f32(vcvtq_f32_s32(vld1q_s32(p.col_bias_i32 + at)), vscale));
        }
        if constexpr (!kIntOut) {
            if (p.residual) {
                if constexpr (std::is_same_v<TOut, half>) {
                    f = vaddq_f32(
                        f, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(out + at))));
                } else {
                    f = vaddq_f32(f, vld1q_f32(out + at));
                }
            }
        }
        return f;
    };

    if constexpr (!kIntOut) {
        // The fp destination's transcendental activations (today the exact
        // GELU) run eight lanes at a time through the f32x8 helpers — the same
        // vector form the x86 twin and the fp write-back routes use, so the
        // erf fit replaces std::erf exactly as it does there. The integer
        // destination keeps the 4-lane body: its requantize turns the last
        // bits into a code, and a tie must not move.
        if (!epilogue_vector_exact(ep) && epilogue_vector_fp_out(ep)) {
            for (; n + 8 <= n1; n += 8) {
                const v_f32x8 f = apply_epilogue_vec(
                    ep, static_cast<const float*>(nullptr), v_f32x8(deq4(n), deq4(n + 4)));
                if constexpr (std::is_same_v<TOut, half>) {
                    vst1_f16(reinterpret_cast<__fp16*>(out + n), vcvt_f16_f32(f.lo));
                    vst1_f16(reinterpret_cast<__fp16*>(out + n + 4), vcvt_f16_f32(f.hi));
                } else {
                    vst1q_f32(out + n, f.lo);
                    vst1q_f32(out + n + 4, f.hi);
                }
            }
        }
    }

    for (; n + 4 <= n1; n += 4) {
        float32x4_t f = deq4(n);
        // See the x86 twin: the min/max epilogues stay in vectors (the round
        // trip and the clip included); the rest keep the scalar lane loop.
        const bool vec_epi = epilogue_vector_exact(ep);
        if (vec_epi) {
            if (ep.qdq_scale > 0.0f) {
                const float32x4_t z = vdupq_n_f32(static_cast<float>(ep.qdq_zero_point));
                f = vrndnq_f32(vfmaq_f32(z, f, vdupq_n_f32(1.0f / ep.qdq_scale)));
                f = vminq_f32(vmaxq_f32(f, vdupq_n_f32(static_cast<float>(ep.qdq_min))),
                              vdupq_n_f32(static_cast<float>(ep.qdq_max)));
                f = vmulq_f32(vsubq_f32(f, z), vdupq_n_f32(ep.qdq_scale));
            }
            f = vminq_f32(vmaxq_f32(f, vmin), vmax);
            if (ep.type == EpilogueActivateType::Relu) {
                f = vmaxq_f32(f, vdupq_n_f32(0.0f));
            } else if (ep.type == EpilogueActivateType::Relu6) {
                f = vminq_f32(vmaxq_f32(f, vdupq_n_f32(0.0f)), vdupq_n_f32(6.0f));
            } else if (ep.type == EpilogueActivateType::LeakyRelu) {
                const float32x4_t slope = vmulq_f32(f, vdupq_n_f32(ep.alpha));
                f = vbslq_f32(vcgtq_f32(f, vdupq_n_f32(0.0f)), f, slope);
            } else if (ep.type == EpilogueActivateType::HardSwish) {
                // x * relu6(x + 3) * (beta / 6), the scalar's and the x86
                // helper's operation order.
                const float32x4_t relu6 = vminq_f32(
                    vmaxq_f32(vaddq_f32(f, vdupq_n_f32(3.0f)), vdupq_n_f32(0.0f)),
                    vdupq_n_f32(6.0f));
                f = vmulq_f32(vmulq_f32(f, relu6), vdupq_n_f32(ep.beta / 6.0f));
            }
        } else {
            f = vminq_f32(vmaxq_f32(f, vmin), vmax);
        }

        if constexpr (kIntOut) {
            // Never plain: the value is requantized on the way out.
            // requantize_8 is the eight-lane primitive; this path's vector is
            // four, so the other four lanes are staging only.
            vst1q_f32(fbuf, f);
            if (!vec_epi) {
                for (int i = 0; i < 4; ++i) {
                    fbuf[i] = nnops::apply_epilogue(ep, fbuf[i]);
                }
            }
            alignas(16) float lanes8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 4; ++i) {
                lanes8[i] = fbuf[i];
            }
            TOut q[8] = {};
            quant_kernel::requantize_8<TOut>(q, lanes8, 1.0f / p.out_scale, p.out_zp);
            for (int i = 0; i < 4; ++i) {
                out[n + i] = q[i];
            }
        } else if (vec_epi) {
            if constexpr (std::is_same_v<TOut, half>) {
                vst1_f16(reinterpret_cast<__fp16*>(out + n), vcvt_f16_f32(f));
            } else {
                vst1q_f32(out + n, f);
            }
        } else {
            vst1q_f32(fbuf, f);
            for (int i = 0; i < 4; ++i) {
                s_store(&out[n + i], nnops::apply_epilogue(ep, fbuf[i]));
            }
        }
    }
#endif

    for (; n < n1; ++n) {
        const int32_t zp_b = p.zp_b ? p.zp_b[n] : p.zp_b_scalar;
        int32_t acc = c[n];
        if (p.col_term) {
            acc -= p.coef_rb * p.r_b[n];
        }
        if (p.compensate) {
            acc -= p.coef_zp * zp_b;
        }
        acc += p.row_off;
        const float scale = p.s_a * (p.s_b ? p.s_b[n] : p.s_b_scalar);
        float f = static_cast<float>(acc) * scale;
        if (p.bias != 0.0f) {
            f += p.bias;
        }
        if (p.col_bias != nullptr) {
            f += s_load(&p.col_bias[n]);
        } else if (p.col_bias_i32 != nullptr) {
            f += static_cast<float>(p.col_bias_i32[n]) * scale;
        }
        if constexpr (!kIntOut) {
            if (p.residual) {
                f += s_load(&out[n]);
            }
        }
        // apply_epilogue clips; it runs after the round trip it also applies.
        f = nnops::apply_epilogue(ep, f);
        if constexpr (kIntOut) {
            // The vector path's arithmetic, lane for lane: round the quotient
            // nearest-even, add the zero point, saturate.
            constexpr int32_t kLo = std::is_same_v<TOut, uint8_t> ? 0 : -128;
            constexpr int32_t kHi = std::is_same_v<TOut, uint8_t> ? 255 : 127;
            int32_t qi = static_cast<int32_t>(std::nearbyintf(f * (1.0f / p.out_scale))) +
                         p.out_zp;
            qi = std::min(std::max(qi, kLo), kHi);
            out[n] = static_cast<TOut>(qi);
        } else {
            s_store(&out[n], f);
        }
    }
}

/// Everything the fp tile output pass needs beyond the tile itself.
template <class TOut, class TBias = TOut> struct DqEpilogueParams {
    const int32_t* r_a;  ///< Σ_k A[m,k], indexed by global row
    const float* s_a;    ///< per-token A scales, or nullptr
    const int32_t* zp_a; ///< per-token A zero points, or nullptr
    const int32_t* r_b;  ///< Σ_k B[k,n], indexed by column
    const float* s_b;    ///< per-channel B scales, or nullptr
    const int32_t* zp_b; ///< per-channel B zero points, or nullptr
    /// Per-row half of the compensation, already computed: −zp_b·(r_a − k·zp_a)
    /// for row m. nullptr → the row pass applies that term itself, per element.
    const int32_t* row_off;
    float s_a_scalar, s_b_scalar;
    int32_t zp_a_scalar, zp_b_scalar;
    int32_t a_bias_offset;
    int32_t k;
    /// The two halves, independently gated (see Int8EpilogueParams): compensate
    /// → per element, reads r_a; col_term → per column, reads r_b.
    bool compensate;
    bool col_term;
    /// The fused A pack's target storage; read by the driver, not by the row pass.
    bool act_u8;
    const Epilogue* ep;
    /// Per-row bias, added after the dequantize and before the clip — the same
    /// place fp's accumulator seed puts it. nullptr → no bias.
    const TBias* bias;
    /// Per-column bias over the full [N] output width, added in the same place:
    /// MatMul's [N] bias, or Conv2D's per-column one. nullptr → none.
    const TBias* col_bias;
    /// The same, in the int32 accumulate domain (an integer destination's bias):
    /// multiplied by (s_a·s_b[n]) on the way into the float.
    const int32_t* col_bias_i32 = nullptr;
    /// Add the destination's old value to the dequantized sum before the clip —
    /// the pre-activation residual. The int8 routes accumulate into a buffer of
    /// their own, so the destination still holds C_old when this pass runs.
    bool residual = false;
    /// An integer destination requantizes the epilogue's fp value on the way
    /// out (see DqEpilogueRow); unused for an fp one.
    float out_scale = 1.0f;
    int32_t out_zp = 0;
    TOut* out; ///< destination: fp, or the integer storage to requantize into
    int ldc_out;
};

/// Apply the fp output pass to one C tile — rows [m0, m0+mc) × columns
/// [n0, n0+nc) — at last_k, like the int8 pass.
template <class TOut, class TBias = TOut>
inline void dq_epilogue_tile(const DqEpilogueParams<TOut, TBias>& p, const int32_t* c, int ldc,
                             int64_t m0, int n0, int64_t mc, int64_t nc) noexcept
{
    for (int64_t r = 0; r < mc; ++r) {
        const int64_t m = m0 + r;
        const int32_t zp_a = int8_zp_at(p.zp_a, p.zp_a_scalar, m);
        const DqEpilogueRow<TOut, TBias> row{
            p.a_bias_offset + zp_a,
            p.compensate ? p.r_a[m] - p.k * zp_a : 0,
            p.compensate,
            p.col_term,
            p.row_off ? p.row_off[m] : 0,
            p.a_bias_offset,
            zp_a,
            p.compensate ? p.r_a[m] : 0,
            p.r_b,
            p.zp_b,
            p.zp_b_scalar,
            int8_scale_at(p.s_a, p.s_a_scalar, m),
            p.s_b,
            p.s_b_scalar,
            p.bias ? s_load(&p.bias[m]) : 0.0f,
            p.col_bias,
            p.col_bias_i32,
            p.k,
            p.ep,
            p.residual,
            p.out_scale,
            p.out_zp,
        };
        dq_epilogue_row(c + r * ldc, p.out + m * p.ldc_out, n0, n0 + nc, row);
    }
}

} // namespace nnops::backend::cpu