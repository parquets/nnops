#pragma once
/// @file simd.hpp
/// @brief Entry point for the nnops SIMD abstraction layer.
///
/// Type-safe wrappers around x86 SSE/AVX2 and ARM NEON intrinsics, in the
/// spirit of OpenCV's Universal Intrinsics and onnxruntime's MLAS. Include
/// this file to get the 128/256-bit vector types plus the generic helpers below
/// (the 32-byte int8 dot vectors in vec_i8x32.hpp are a separate include, used
/// directly by the block-quantized GEMMs).
///
/// Layout:
///   vec_f32x4.hpp  128-bit f32 (SSE / NEON / scalar)
///   vec_f32x8.hpp  256-bit f32 (AVX2 / NEON-emulated / scalar)
///   vec_f16x8.hpp  128-bit f16 (NEON FP16 / x86 F16C / scalar)
///   vec_s8x16.hpp  128-bit s8  (SSE / NEON / scalar)
///   vec_u8x16.hpp  128-bit u8  (SSE / NEON / scalar)
///   vec_i8x32.hpp  32-byte int8 dot vectors (AVX2/VNNI, NEON SDOT, scalar)
///   arch/{scalar, x86/sse, x86/avx2, arm/neon}.hpp   backend implementations
///   cpu_features.hpp  runtime CpuFeatures detection
///
/// The generic helpers are overloaded on the element pointer type so kernel
/// code stays type-generic: float* → v_f32x8, half* → v_f16x8, int8_t* →
/// v_s8x16, uint8_t* → v_u8x16, bfloat16* → v_f32x8. v_store is the backends'
/// overload set plus a half* overload here that reinterprets to uint16_t*;
/// s_load / s_store are the scalar fp16↔fp32 counterparts.

#include "nnops/detail/simd/cpu_features.hpp"
#include "nnops/detail/simd/vec_f32x4.hpp"
#include "nnops/detail/simd/vec_f32x8.hpp"
#include "nnops/detail/simd/vec_f16x8.hpp"
#include "nnops/detail/simd/vec_s8x16.hpp"
#include "nnops/detail/simd/vec_u8x16.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/bf16.hpp"

#include <type_traits>

/// @brief Number of lanes (elements) in each vector register type.
namespace nnops {
namespace simd {
inline constexpr int simd_lane_f32x4 = 4;
inline constexpr int simd_lane_f32x8 = 8;
inline constexpr int simd_lane_f16x8 = 8;
inline constexpr int simd_lane_i8x16 = 16;
inline constexpr int simd_lane_u8x16 = 16;

/// @brief Default f32 lane count (8): AVX2 native, NEON as two float32x4_t.
inline constexpr int simd_default_lane_f32 = 8;

/// @brief Default f16 lane count (8): x86 F16C cvt→compute→cvt, NEON native float16x8_t.
inline constexpr int simd_default_lane_f16 = 8;

/// @brief Lane count for element type T (8 for both float and half).
template <typename T>
inline constexpr int simd_lane_for = std::is_same_v<T, float>
    ? simd_default_lane_f32
    : simd_default_lane_f16;
} // namespace simd
} // namespace nnops

// ---- Generic load / store / broadcast / zero helpers ----

namespace nnops {
namespace simd {

using ::nnops::backend::cpu::half;

inline v_f32x8 v_load(const float* p) { return v_load_f32x8(p); }
inline v_f16x8 v_load(const half* p) {
    return v_load_f16x8(reinterpret_cast<const uint16_t*>(p));
}
inline v_s8x16 v_load(const int8_t* p) { return v_load_s8x16(p); }
inline v_u8x16 v_load(const uint8_t* p) { return v_load_u8x16(p); }

// Generic broadcast (the first pointer arg only selects the overload)
inline v_f32x8 v_set1(const float*, float s) { return v_set1_f32x8(s); }
inline v_f16x8 v_set1(const half*, float s) { return v_set1_f16x8(s); }
inline v_s8x16 v_set1(const int8_t*, int8_t s) { return v_set1_s8x16(s); }
inline v_u8x16 v_set1(const uint8_t*, uint8_t s) { return v_set1_u8x16(s); }

// Generic zero (same overload-selection trick)
inline v_f32x8 v_zero(const float*) { return v_zero_f32x8(); }
inline v_f16x8 v_zero(const half*) { return v_zero_f16x8(); }
inline v_s8x16 v_zero(const int8_t*) { return v_zero_s8x16(); }
inline v_u8x16 v_zero(const uint8_t*) { return v_zero_u8x16(); }

// Generic vector store — backend provides float*; add half* overload
inline void v_store(half* p, const v_f16x8& v) {
    v_store(reinterpret_cast<uint16_t*>(p), v);
}

// Scalar load — always returns float
inline float s_load(const float* p) { return *p; }
inline float s_load(const half* p) {
    return ::nnops::backend::cpu::half_to_float(*p);
}

// Scalar store — converts float to native element type
inline void s_store(float* p, float v) { *p = v; }
inline void s_store(half* p, float v) {
    *p = ::nnops::backend::cpu::float_to_half(v);
}

// ---- bf16 ----
//
// bf16 *is* the top half of an f32, so the widening load is a shift and the
// narrowing store is a round-to-nearest-even add plus a shift — no table, no
// FEAT_BF16 needed. Only the matrix kernels' BFMMLA path uses the extension.
// v_load returns and v_store takes v_f32x8, so every generic kernel (which
// derives its vector type from v_load) computes in f32 and rounds once per
// store, exactly like a half kernel on the widening routes.

using ::nnops::backend::cpu::bfloat16;

#if defined(NNOPS_ARCH_AARCH64)
inline v_f32x8 v_cvt_bf16_to_f32(const uint16_t* p) {
    const uint16x8_t u = vld1q_u16(p);
    return v_f32x8(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)),
                   vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u), 16)));
}
inline void v_cvt_f32_to_bf16(uint16_t* p, const v_f32x8& a) {
    const auto narrow = [](float32x4_t x) {
        uint32x4_t u = vreinterpretq_u32_f32(x);
        u = vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7FFFu),
                                   vandq_u32(vshrq_n_u32(u, 16),
                                             vdupq_n_u32(1u))));
        return vshrn_n_u32(u, 16);
    };
    vst1q_u16(p, vcombine_u16(narrow(a.lo), narrow(a.hi)));
}
#else
inline v_f32x8 v_cvt_bf16_to_f32(const uint16_t* p) {
    float buf[8];
    for (int i = 0; i < 8; ++i) { buf[i] = ::nnops::bf16_to_float(p[i]); }
    return v_load(buf);
}
inline void v_cvt_f32_to_bf16(uint16_t* p, const v_f32x8& v) {
    float buf[8];
    v_store(buf, v);
    for (int i = 0; i < 8; ++i) { p[i] = ::nnops::float_to_bf16(buf[i]); }
}
#endif

inline v_f32x8 v_load(const bfloat16* p) {
    return v_cvt_bf16_to_f32(reinterpret_cast<const uint16_t*>(p));
}
inline void v_store(bfloat16* p, const v_f32x8& v) {
    v_cvt_f32_to_bf16(reinterpret_cast<uint16_t*>(p), v);
}
inline v_f32x8 v_set1(const bfloat16*, float s) { return v_set1_f32x8(s); }
inline v_f32x8 v_zero(const bfloat16*) { return v_zero_f32x8(); }
inline float s_load(const bfloat16* p) {
    return ::nnops::backend::cpu::bfloat16_to_float(*p);
}
inline void s_store(bfloat16* p, float v) {
    *p = ::nnops::backend::cpu::float_to_bfloat16(v);
}

// ---- Store-with-accumulate helpers (*ptr += val) ----
template <typename Ptr, typename Vec>
inline void v_store_add(Ptr ptr, const Vec& val, bool add_to) {
    if (add_to) {
        v_store(ptr, v_add(v_load(ptr), val));
    } else {
        v_store(ptr, val);
    }
}
template <typename Ptr>
inline void s_store_add(Ptr ptr, float val, bool add_to) {
    if (add_to) {
        s_store(ptr, s_load(ptr) + val);
    } else {
        s_store(ptr, val);
    }
}

template <typename V>
inline V v_pow(V a, V b) {
    return v_exp(v_mul(b, v_log(a)));
}

// ---- error function (f32 lanes) ------------------------------------------
//
// erf has no vector intrinsic, so it is built here from exp/div/fma and a
// bit-level copysign. The caller only needs v_exp, v_div, v_fmadd, v_and and
// v_or, all of which every backend carries — no select/blend, no ldexp.
//
// The approximation is erfc(u) = t·exp(-u² + poly(t)) with t = 1/(1+u/2), the
// coefficients of the Numerical Recipes erfcc fit (fractional error < 1.2e-7
// for every u ≥ 0), then erf(x) = sign(x)·(1 - erfc(|x|)). Because the fit is
// valid over the whole range there is no small/large branch: at u = 0 the
// polynomial reproduces the 1.26551223 constant exactly and the result is 0,
// and ±inf underflows exp to 1. The sign is restored by OR-ing the sign bit of
// x into the magnitude, so NaN in gives NaN out.
inline v_f32x8 v_erf(const v_f32x8& x)
{
    const v_f32x8 u = v_abs(x);
    const v_f32x8 t = v_div(v_set1_f32x8(1.0f), v_fmadd(u, v_set1_f32x8(0.5f), v_set1_f32x8(1.0f)));

    v_f32x8 p = v_set1_f32x8(0.17087277f);
    p = v_fmadd(p, t, v_set1_f32x8(-0.82215223f));
    p = v_fmadd(p, t, v_set1_f32x8(1.48851587f));
    p = v_fmadd(p, t, v_set1_f32x8(-1.13520398f));
    p = v_fmadd(p, t, v_set1_f32x8(0.27886807f));
    p = v_fmadd(p, t, v_set1_f32x8(-0.18628806f));
    p = v_fmadd(p, t, v_set1_f32x8(0.09678418f));
    p = v_fmadd(p, t, v_set1_f32x8(0.37409196f));
    p = v_fmadd(p, t, v_set1_f32x8(1.00002368f));
    p = v_fmadd(p, t, v_set1_f32x8(-1.26551223f));

    // t·exp(-u² + p), with the u² term folded in: exp(-u*u + p).
    //
    // The argument is floored at -80, for the reason the softmax row has the
    // same floor (see simd_softmax.hpp): for u in ~(9.3, 10.2) — an input
    // magnitude of ~13.2-14.4 — exp lands in the f32 denormal range, and an
    // x86 without FTZ/DAZ runs those lanes 30-100x slower. exp(-80) is a
    // normal number, erfc is then at most 1.8e-35, and 1 - erfc rounds to
    // exactly 1.0f, which is what the denormal band produced anyway: the
    // output is unchanged, the cliff is gone (measured 52.3 -> 0.70 ns/elt at
    // the worst input).
    const v_f32x8 erfc = v_mul(t, v_exp(v_max(v_fmadd(v_neg(u), u, p), v_set1_f32x8(-80.0f))));
    const v_f32x8 magnitude = v_sub(v_set1_f32x8(1.0f), erfc);
    return v_or(v_and(x, v_set1_f32x8(-0.0f)), v_abs(magnitude));
}

// ---- Deinterleave (stride-2 gather); v_deinterleave returns {even, odd} ----

inline v_f32x8x2_t v_deinterleave(const float* p) {
    return v_deinterleave_f32x8(p);
}
inline v_f16x8x2_t v_deinterleave(const half* p) {
    return v_deinterleave_f16x8(reinterpret_cast<const uint16_t*>(p));
}

/// The deinterleave inverse: the 16 lanes of {a0,b0,a1,b1,...} split into
/// the first 8 and the last 8.
inline v_f16x8x2_t v_interleave(v_f16x8 a, v_f16x8 b) {
    return v_interleave_f16x8(a, b);
}
inline v_f32x8x2_t v_interleave(v_f32x8 a, v_f32x8 b) {
    return v_interleave_f32x8(a, b);
}

inline v_f32x8 v_load_even(const float* p) {
    return v_load_even_f32x8(p);
}
inline v_f32x8 v_load_odd(const float* p) {
    return v_load_odd_f32x8(p);
}
inline v_f16x8 v_load_even(const half* p) {
    return v_load_even_f16x8(reinterpret_cast<const uint16_t*>(p));
}
inline v_f16x8 v_load_odd(const half* p) {
    return v_load_odd_f16x8(reinterpret_cast<const uint16_t*>(p));
}

inline v_f32x8 v_load_stride2_even(const float* p) {
    return v_load_stride2_even_f32x8(p);
}
inline v_f32x8 v_load_stride2_odd(const float* p) {
    return v_load_stride2_odd_f32x8(p);
}
inline v_f16x8 v_load_stride2_even(const half* p) {
    return v_load_stride2_even_f16x8(reinterpret_cast<const uint16_t*>(p));
}
inline v_f16x8 v_load_stride2_odd(const half* p) {
    return v_load_stride2_odd_f16x8(reinterpret_cast<const uint16_t*>(p));
}

// bf16 has no native deinterleave load; the gated combine's even/odd picks
// widen scalar-wise.
inline v_f32x8x2_t v_deinterleave(const bfloat16* p) {
    float even[8], odd[8];
    for (int i = 0; i < 8; ++i) {
        even[i] = s_load(p + 2 * i);
        odd[i] = s_load(p + 2 * i + 1);
    }
    return {v_load(even), v_load(odd)};
}
inline v_f32x8 v_load_even(const bfloat16* p) {
    float even[8];
    for (int i = 0; i < 8; ++i) { even[i] = s_load(p + 2 * i); }
    return v_load(even);
}
inline v_f32x8 v_load_odd(const bfloat16* p) {
    float odd[8];
    for (int i = 0; i < 8; ++i) { odd[i] = s_load(p + 2 * i + 1); }
    return v_load(odd);
}
inline v_f32x8 v_load_stride2_even(const bfloat16* p) { return v_load_even(p); }
inline v_f32x8 v_load_stride2_odd(const bfloat16* p) { return v_load_odd(p); }

// ---- int8 / uint8 → f32 (8 lanes) ----

#if defined(NNOPS_ARCH_X86_64)
// AVX2 widens eight codes to eight int32 in one instruction; the unpack chain
// this replaced took four and split the halves into two 128-bit converts.
inline v_f32x8 v_cvt_s8_to_f32(const int8_t* p) {
    const __m128i i8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return v_f32x8(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8)));
}
inline v_f32x8 v_cvt_u8_to_f32(const uint8_t* p) {
    const __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return v_f32x8(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u8)));
}

#elif defined(NNOPS_ARCH_AARCH64)
inline v_f32x8 v_cvt_s8_to_f32(const int8_t* p) {
    int8x8_t   i8     = vld1_s8(p);
    int16x8_t  i16    = vmovl_s8(i8);
    int32x4_t  i32_lo = vmovl_s16(vget_low_s16(i16));
    int32x4_t  i32_hi = vmovl_s16(vget_high_s16(i16));
    return v_f32x8(vcvtq_f32_s32(i32_lo), vcvtq_f32_s32(i32_hi));
}
inline v_f32x8 v_cvt_u8_to_f32(const uint8_t* p) {
    uint8x8_t  u8     = vld1_u8(p);
    uint16x8_t u16    = vmovl_u8(u8);
    uint32x4_t u32_lo = vmovl_u16(vget_low_u16(u16));
    uint32x4_t u32_hi = vmovl_u16(vget_high_u16(u16));
    return v_f32x8(vcvtq_f32_u32(u32_lo), vcvtq_f32_u32(u32_hi));
}

#else
inline v_f32x8 v_cvt_s8_to_f32(const int8_t* p) {
    float buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<float>(p[i]);
    }
    return v_load(buf);
}
inline v_f32x8 v_cvt_u8_to_f32(const uint8_t* p) {
    float buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<float>(p[i]);
    }
    return v_load(buf);
}
#endif

// ---- int16 / int32 → f32 (8 lanes) ----

#if defined(NNOPS_ARCH_X86_64)
inline v_f32x8 v_cvt_s16_to_f32(const int16_t* p) {
    const __m128i i16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return v_f32x8(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i16)));
}
inline v_f32x8 v_cvt_s32_to_f32(const int32_t* p) {
    const __m256i i32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return v_f32x8(_mm256_cvtepi32_ps(i32));
}

#elif defined(NNOPS_ARCH_AARCH64)
inline v_f32x8 v_cvt_s16_to_f32(const int16_t* p) {
    const int16x8_t i16 = vld1q_s16(p);
    return v_f32x8(vcvtq_f32_s32(vmovl_s16(vget_low_s16(i16))),
                   vcvtq_f32_s32(vmovl_s16(vget_high_s16(i16))));
}
inline v_f32x8 v_cvt_s32_to_f32(const int32_t* p) {
    return v_f32x8(vcvtq_f32_s32(vld1q_s32(p)), vcvtq_f32_s32(vld1q_s32(p + 4)));
}

#else
inline v_f32x8 v_cvt_s16_to_f32(const int16_t* p) {
    float buf[8];
    for (int i = 0; i < 8; ++i) { buf[i] = static_cast<float>(p[i]); }
    return v_load(buf);
}
inline v_f32x8 v_cvt_s32_to_f32(const int32_t* p) {
    float buf[8];
    for (int i = 0; i < 8; ++i) { buf[i] = static_cast<float>(p[i]); }
    return v_load(buf);
}
#endif

// ---- round half away from zero (std::round), f32 lanes ----
//
// Exact without the floor(|x|+0.5) rounding hazard (the largest float below
// 0.5 would round up to 1): floor the magnitude, add one when the fractional
// part is at least 0.5, and restore the sign bit so -0.0 and negative values
// keep it. The fraction is exact because it never mixes magnitudes.
#if defined(NNOPS_ARCH_AARCH64)
inline v_f32x8 v_round_away(const v_f32x8& x) {
    return v_f32x8(vrndaq_f32(x.lo), vrndaq_f32(x.hi));
}
#else
inline v_f32x8 v_round_away(const v_f32x8& x) {
    const v_f32x8 sign = v_set1_f32x8(-0.0f);
    const v_f32x8 a = v_abs(x);
    const v_f32x8 fl = v_floor(a);
    const v_f32x8 frac = v_sub(a, fl);
    const v_f32x8 up = v_cmpge(frac, v_set1_f32x8(0.5f));
    const v_f32x8 mag = v_select(up, v_add(fl, v_set1_f32x8(1.0f)), fl);
    return v_or(v_and(x, sign), mag);
}
#endif
// ---- f16 → f32 load; returns this build's own v_f32x8 (vec_f16x8.hpp) ----

inline v_f32x8 v_cvt_f16_to_f32(const half* p) {
    return v_cvt_f16_to_f32(v_load_f16x8(reinterpret_cast<const uint16_t*>(p)));
}

/// Load @p T elements as f32 lanes and store f32 lanes back as @p T. For
/// float and bfloat16 v_load / v_store already widen and narrow; for half they
/// widen at load and narrow once at store, so a kernel whose constants or
/// tables are f32 — or that must not round between operations — can be written
/// once.
template <typename T>
inline v_f32x8 v_load_f32(const T* p) {
    if constexpr (std::is_same_v<T, half>) { return v_cvt_f16_to_f32(p); }
    else { return v_load(p); }
}

template <typename T>
inline void v_store_f32(T* p, const v_f32x8& v) {
    if constexpr (std::is_same_v<T, half>) { v_store(p, v_cvt_f32_to_f16(v)); }
    else { v_store(p, v); }
}

// int8/uint8 → f16: direct per-element conversion (8 lanes)
inline v_f16x8 v_cvt_s8_to_f16(const int8_t* p) {
    half buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = ::nnops::backend::cpu::float_to_half(static_cast<float>(p[i]));
    }
    return v_load(buf);
}
inline v_f16x8 v_cvt_u8_to_f16(const uint8_t* p) {
    half buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = ::nnops::backend::cpu::float_to_half(static_cast<float>(p[i]));
    }
    return v_load(buf);
}

} // namespace simd
} // namespace nnops
