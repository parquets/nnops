#pragma once
/// @file avx2.hpp
/// @brief AVX2 + FMA backend for 256-bit float32 (v_f32x8).
///
/// The intrinsics need the AVX2/FMA flags at compile time (/arch:AVX2 or
/// -mavx2 -mfma); the guard below checks the target architecture only. This
/// build passes those flags to every x86_64 TU (AVX2 is the baseline), so
/// nothing gates this code at runtime; a multi-ISA build would have to isolate
/// it in its own translation unit and dispatch on CpuFeatures.
///
/// The v_f32x4 defined here is a plain __m128, used by the 256-bit horizontal
/// reductions and the deinterleave helpers; the exported simd::v_f32x4 comes
/// from sse.hpp.
///
/// v_rcp and v_rsqrt are the AVX approximations (~2^-12 relative error), not
/// exact 1/x and 1/sqrt(x); the scalar fallback's v_rcp is a real division, so
/// the two cannot be compared bit for bit.

#if !defined(NNOPS_ARCH_X86_64)
  #error "avx2.hpp requires x86_64 architecture"
#endif

#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include "sse_mathfunc.hpp"
#include "avx2_mathfunc.hpp"

// v_cvt_f32_to_f16 returns arch::sse::v_f16x8 (the canonical 128-bit fp16 type
// on x86_64), so pull in sse.hpp to make that type visible on the F16C path.
#if defined(__F16C__)
#include "sse.hpp"
#endif

namespace nnops {
namespace simd {
namespace arch {
namespace avx2 {

// ============================================================
// v_f32x4: 128-bit float vector, backed by __m128
// ============================================================
struct v_f32x4 {
    __m128 val;

    v_f32x4() = default;
    explicit v_f32x4(__m128 v) : val(v) {}
    explicit v_f32x4(float s) : val(_mm_set1_ps(s)) {}
    v_f32x4(float v0, float v1, float v2, float v3)
        : val(_mm_setr_ps(v0, v1, v2, v3)) {}

    float operator[](int i) const {
        float tmp[4];
        _mm_storeu_ps(tmp, val);
        return tmp[i];
    }
};

// ============================================================
// v_f32x8 — 256-bit float vector, backed by __m256
// ============================================================
struct v_f32x8 {
    __m256 val;

    v_f32x8() = default;
    explicit v_f32x8(__m256 v) : val(v) {}
    explicit v_f32x8(float s) : val(_mm256_set1_ps(s)) {}
    v_f32x8(float v0, float v1, float v2, float v3,
             float v4, float v5, float v6, float v7)
        : val(_mm256_setr_ps(v0, v1, v2, v3, v4, v5, v6, v7)) {}
};

inline v_f32x4 v_load_f32x4(const float* p) {
    return v_f32x4(_mm_loadu_ps(p));
}
inline void v_store(float* p, const v_f32x4& a) {
    _mm_storeu_ps(p, a.val);
}
inline v_f32x4 v_set1_f32x4(float s)  { return v_f32x4(_mm_set1_ps(s)); }
inline v_f32x4 v_zero_f32x4()         { return v_f32x4(_mm_setzero_ps()); }

inline v_f32x4 v_add(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_add_ps(a.val, b.val)); }
inline v_f32x4 v_sub(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_sub_ps(a.val, b.val)); }
inline v_f32x4 v_mul(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_mul_ps(a.val, b.val)); }
inline v_f32x4 v_div(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_div_ps(a.val, b.val)); }
inline v_f32x4 v_fmadd(const v_f32x4& a, const v_f32x4& b, const v_f32x4& c)
    { return v_f32x4(_mm_fmadd_ps(a.val, b.val, c.val)); }

inline v_f32x4 v_min(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_min_ps(a.val, b.val)); }
inline v_f32x4 v_max(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_max_ps(a.val, b.val)); }
inline v_f32x4 v_abs(const v_f32x4& a)
    { return v_f32x4(_mm_andnot_ps(_mm_set1_ps(-0.0f), a.val)); }
inline v_f32x4 v_neg(const v_f32x4& a)
    { return v_f32x4(_mm_xor_ps(a.val, _mm_set1_ps(-0.0f))); }

inline v_f32x4 v_cmplt(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_cmplt_ps(a.val, b.val)); }
inline v_f32x4 v_cmpgt(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_cmpgt_ps(a.val, b.val)); }

inline v_f32x4 v_and(const v_f32x4& a, const v_f32x4& b)
    { return v_f32x4(_mm_and_ps(a.val, b.val)); }
inline v_f32x4 v_sqrt(const v_f32x4& a)
    { return v_f32x4(_mm_sqrt_ps(a.val)); }

// exp/log/sin/cos/tan/tanh delegate to sse_mathfunc
inline v_f32x4 v_exp(const v_f32x4& a) {
    return v_f32x4(sse::exp_ps(a.val));
}
inline v_f32x4 v_log(const v_f32x4& a) {
    return v_f32x4(sse::log_ps(a.val));
}
inline v_f32x4 v_sin(const v_f32x4& a) {
    return v_f32x4(sse::sin_ps(a.val));
}
inline v_f32x4 v_cos(const v_f32x4& a) {
    return v_f32x4(sse::cos_ps(a.val));
}
inline v_f32x4 v_tan(const v_f32x4& a) {
    return v_f32x4(sse::tan_ps(a.val));
}
inline v_f32x4 v_tanh(const v_f32x4& a) {
    return v_f32x4(sse::tanh_ps(a.val));
}

inline float v_reduce_sum(const v_f32x4& a) {
    __m128 t = _mm_add_ps(a.val, _mm_movehl_ps(a.val, a.val));
    t = _mm_add_ps(t, _mm_shuffle_ps(t, t, 1));
    return _mm_cvtss_f32(t);
}

inline float v_reduce_max(const v_f32x4& a) {
    __m128 t = _mm_max_ps(a.val, _mm_movehl_ps(a.val, a.val));
    t = _mm_max_ps(t, _mm_shuffle_ps(t, t, 1));
    return _mm_cvtss_f32(t);
}
inline float v_reduce_min(const v_f32x4& a) {
    __m128 t = _mm_min_ps(a.val, _mm_movehl_ps(a.val, a.val));
    t = _mm_min_ps(t, _mm_shuffle_ps(t, t, 1));
    return _mm_cvtss_f32(t);
}

inline v_f32x8 v_load_f32x8(const float* p) {
    return v_f32x8(_mm256_loadu_ps(p));
}
inline void v_store(float* p, const v_f32x8& a) {
    _mm256_storeu_ps(p, a.val);
}
inline v_f32x8 v_set1_f32x8(float s)  { return v_f32x8(_mm256_set1_ps(s)); }
inline v_f32x8 v_zero_f32x8()         { return v_f32x8(_mm256_setzero_ps()); }

inline v_f32x8 v_add(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_add_ps(a.val, b.val)); }
inline v_f32x8 v_sub(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_sub_ps(a.val, b.val)); }
inline v_f32x8 v_mul(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_mul_ps(a.val, b.val)); }
inline v_f32x8 v_div(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_div_ps(a.val, b.val)); }

inline v_f32x8 v_fmadd(const v_f32x8& a, const v_f32x8& b, const v_f32x8& c)
    { return v_f32x8(_mm256_fmadd_ps(a.val, b.val, c.val)); }
inline v_f32x8 v_fmsub(const v_f32x8& a, const v_f32x8& b, const v_f32x8& c)
    { return v_f32x8(_mm256_fmsub_ps(a.val, b.val, c.val)); }

inline v_f32x8 v_min(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_min_ps(a.val, b.val)); }
inline v_f32x8 v_max(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_max_ps(a.val, b.val)); }
inline v_f32x8 v_abs(const v_f32x8& a)
    { return v_f32x8(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.val)); }
inline v_f32x8 v_neg(const v_f32x8& a)
    { return v_f32x8(_mm256_xor_ps(a.val, _mm256_set1_ps(-0.0f))); }

inline v_f32x8 v_cmplt(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_cmp_ps(a.val, b.val, _CMP_LT_OS)); }
inline v_f32x8 v_cmple(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_cmp_ps(a.val, b.val, _CMP_LE_OS)); }
inline v_f32x8 v_cmpgt(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_cmp_ps(a.val, b.val, _CMP_GT_OS)); }
inline v_f32x8 v_cmpge(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_cmp_ps(a.val, b.val, _CMP_GE_OS)); }
inline v_f32x8 v_ceq(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_cmp_ps(a.val, b.val, _CMP_EQ_OS)); }

// Comparison masks are all-ones/zero per lane. v_select picks @p yes where the
// mask lane is set; v_mask_bits packs the eight lanes into a bit mask (lane i
// at bit i) and v_store_mask_u8 writes them as eight 0/1 bytes.
inline v_f32x8 v_select(const v_f32x8& mask, const v_f32x8& yes, const v_f32x8& no)
    { return v_f32x8(_mm256_blendv_ps(no.val, yes.val, mask.val)); }
inline uint32_t v_mask_bits(const v_f32x8& mask)
    { return static_cast<uint32_t>(_mm256_movemask_ps(mask.val)); }
inline void v_store_mask_u8(uint8_t* p, const v_f32x8& mask) {
    const __m256i one = _mm256_and_si256(_mm256_castps_si256(mask.val),
                                         _mm256_set1_epi32(1));
    const __m128i lo = _mm256_castsi256_si128(one);
    const __m128i hi = _mm256_extracti128_si256(one, 1);
    const __m128i p16 = _mm_packs_epi32(lo, hi);
    const __m128i p8 = _mm_packs_epi16(p16, p16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), p8);
}

inline v_f32x8 v_floor(const v_f32x8& a)
    { return v_f32x8(_mm256_floor_ps(a.val)); }
inline v_f32x8 v_ceil(const v_f32x8& a)
    { return v_f32x8(_mm256_ceil_ps(a.val)); }
inline v_f32x8 v_trunc(const v_f32x8& a)
    { return v_f32x8(_mm256_round_ps(a.val, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)); }

inline v_f32x8 v_and(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_and_ps(a.val, b.val)); }
inline v_f32x8 v_or(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(_mm256_or_ps(a.val, b.val)); }

inline v_f32x8 v_sqrt(const v_f32x8& a)
    { return v_f32x8(_mm256_sqrt_ps(a.val)); }
inline v_f32x8 v_rcp(const v_f32x8& a)
    { return v_f32x8(_mm256_rcp_ps(a.val)); }
inline v_f32x8 v_rsqrt(const v_f32x8& a)
    { return v_f32x8(_mm256_rsqrt_ps(a.val)); }

/// Round to nearest, ties to even — the ONNX QuantizeLinear rule. Matches
/// std::nearbyintf and the conversion inside requantize_8.
inline v_f32x8 v_round_even(const v_f32x8& a)
{
    return v_f32x8(_mm256_round_ps(a.val, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

// exp/log/sin/cos/tan/tanh delegate to avx2_mathfunc
inline v_f32x8 v_exp(const v_f32x8& a) {
    return v_f32x8(exp256_ps(a.val));
}
inline v_f32x8 v_log(const v_f32x8& a) {
    return v_f32x8(log256_ps(a.val));
}
inline v_f32x8 v_sin(const v_f32x8& a) {
    return v_f32x8(sin256_ps(a.val));
}
inline v_f32x8 v_cos(const v_f32x8& a) {
    return v_f32x8(cos256_ps(a.val));
}
inline v_f32x8 v_tan(const v_f32x8& a) {
    return v_f32x8(tan256_ps(a.val));
}
inline v_f32x8 v_tanh(const v_f32x8& a) {
    return v_f32x8(tanh256_ps(a.val));
}

// AVX shuffles do not cross the 128-bit lane boundary, so the 256-bit
// reductions fold the two halves first and then reduce the __m128 pairwise.
inline float v_reduce_sum(const v_f32x8& a) {
    __m128 lo = _mm256_castps256_ps128(a.val);
    __m128 hi = _mm256_extractf128_ps(a.val, 1);
    __m128 sum128 = _mm_add_ps(lo, hi);
    return v_reduce_sum(v_f32x4(sum128));
}

inline float v_reduce_max(const v_f32x8& a) {
    __m128 lo = _mm256_castps256_ps128(a.val);
    __m128 hi = _mm256_extractf128_ps(a.val, 1);
    __m128 max128 = _mm_max_ps(lo, hi);
    return v_reduce_max(v_f32x4(max128));
}

inline float v_reduce_min(const v_f32x8& a) {
    __m128 lo = _mm256_castps256_ps128(a.val);
    __m128 hi = _mm256_extractf128_ps(a.val, 1);
    __m128 min128 = _mm_min_ps(lo, hi);
    return v_reduce_min(v_f32x4(min128));
}

// ============================================================
// f32 → f16 (F16C). Only the narrowing direction lives here; the widening
// v_cvt_f16_to_f32 belongs to vec_f16x8.hpp, which knows this build's
// v_f32x8 — see the note there and in sse.hpp.
// ============================================================
#if defined(__F16C__)

inline sse::v_f16x8 v_cvt_f32_to_f16(const v_f32x8& a) {
    return sse::v_f16x8(_mm256_cvtps_ph(a.val, 0));
}

#endif  // defined(__F16C__)

/// Round 8 f32 lanes onto the u8 grid — round-to-nearest-even, saturated at
/// [0,255] — and store the eight bytes. The fused exp→probability path writes
/// its result with this, so the fp probabilities never reach memory.
inline void v_store_f32_to_u8(const v_f32x8& a, uint8_t* p) {
    const __m256i i32 = _mm256_cvtps_epi32(a.val);
    const __m128i u16 = _mm_packus_epi32(_mm256_castsi256_si128(i32),
                                         _mm256_extracti128_si256(i32, 1));
    const __m128i u8 = _mm_packus_epi16(u16, u16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), u8);
}

// ============================================================
// Stride-2 gather — three spellings of one load. v_deinterleave_* reads 2N
// elements and returns the {even, odd} pair; v_load_even_* / v_load_odd_*
// return one half of it; v_load_stride2_even_* / v_load_stride2_odd_* are the
// same two functions under explicit names.
// ============================================================

struct v_f32x4x2_t { v_f32x4 even; v_f32x4 odd; };

struct v_f32x8x2_t { v_f32x8 even; v_f32x8 odd; };

/// @brief Load 8 contiguous f32s, return {a0,a2,a4,a6}, {a1,a3,a5,a7}.
inline v_f32x4x2_t v_deinterleave_f32x4(const float* src) {
    __m128 lo   = _mm_loadu_ps(src);       // a0, a1, a2, a3
    __m128 hi   = _mm_loadu_ps(src + 4);   // a4, a5, a6, a7
    __m128 t0   = _mm_unpacklo_ps(lo, hi); // a0, a4, a1, a5
    __m128 t1   = _mm_unpackhi_ps(lo, hi); // a2, a6, a3, a7
    return {v_f32x4(_mm_unpacklo_ps(t0, t1)),   // a0, a2, a4, a6
            v_f32x4(_mm_unpackhi_ps(t0, t1))};  // a1, a3, a5, a7
}

/// @brief Load 16 contiguous f32s, return {even}, {odd} — each v_f32x8.
inline v_f32x8x2_t v_deinterleave_f32x8(const float* src) {
    v_f32x4x2_t lo = v_deinterleave_f32x4(src);
    v_f32x4x2_t hi = v_deinterleave_f32x4(src + 8);
    __m256 even = _mm256_insertf128_ps(
        _mm256_castps128_ps256(lo.even.val), hi.even.val, 1);
    __m256 odd  = _mm256_insertf128_ps(
        _mm256_castps128_ps256(lo.odd.val),  hi.odd.val,  1);
    return {v_f32x8(even), v_f32x8(odd)};
}

/// Interleave two 8-lane vectors: lane 2i is a[i], lane 2i+1 is b[i]. The
/// result spans 16 lanes, returned as {first 8, second 8}.
inline v_f32x8x2_t v_interleave_f32x8(v_f32x8 a, v_f32x8 b) {
    const __m256 lo = _mm256_unpacklo_ps(a.val, b.val);
    const __m256 hi = _mm256_unpackhi_ps(a.val, b.val);
    return {v_f32x8(_mm256_permute2f128_ps(lo, hi, 0x20)),
            v_f32x8(_mm256_permute2f128_ps(lo, hi, 0x31))};
}

inline v_f32x4 v_load_even_f32x4(const float* src) {
    return v_deinterleave_f32x4(src).even;
}
inline v_f32x4 v_load_odd_f32x4(const float* src) {
    return v_deinterleave_f32x4(src).odd;
}
inline v_f32x8 v_load_even_f32x8(const float* src) {
    return v_deinterleave_f32x8(src).even;
}
inline v_f32x8 v_load_odd_f32x8(const float* src) {
    return v_deinterleave_f32x8(src).odd;
}

inline v_f32x4 v_load_stride2_even_f32x4(const float* src) {
    return v_deinterleave_f32x4(src).even;
}
inline v_f32x4 v_load_stride2_odd_f32x4(const float* src) {
    return v_deinterleave_f32x4(src).odd;
}
inline v_f32x8 v_load_stride2_even_f32x8(const float* src) {
    return v_deinterleave_f32x8(src).even;
}
inline v_f32x8 v_load_stride2_odd_f32x8(const float* src) {
    return v_deinterleave_f32x8(src).odd;
}

// ============================================================
// 8×8 f32 transpose, in place — rows in, the same registers are columns out
// ============================================================

// 32-bit interleave, then an in-lane shuffle, then a 128-bit lane permute:
// AVX2 shuffles never cross the 128-bit boundary, hence the third phase.
inline void v_transpose_8x8(v_f32x8& r0, v_f32x8& r1, v_f32x8& r2, v_f32x8& r3,
                             v_f32x8& r4, v_f32x8& r5, v_f32x8& r6, v_f32x8& r7) {
    __m256 t0, t1, t2, t3, t4, t5, t6, t7;
    __m256 s0, s1, s2, s3, s4, s5, s6, s7;

    t0 = _mm256_unpacklo_ps(r0.val, r1.val);
    t1 = _mm256_unpackhi_ps(r0.val, r1.val);
    t2 = _mm256_unpacklo_ps(r2.val, r3.val);
    t3 = _mm256_unpackhi_ps(r2.val, r3.val);
    t4 = _mm256_unpacklo_ps(r4.val, r5.val);
    t5 = _mm256_unpackhi_ps(r4.val, r5.val);
    t6 = _mm256_unpacklo_ps(r6.val, r7.val);
    t7 = _mm256_unpackhi_ps(r6.val, r7.val);

    s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1,0,1,0));  // col 0 | col 4
    s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3,2,3,2));  // col 1 | col 5
    s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1,0,1,0));
    s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3,2,3,2));
    s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1,0,1,0));
    s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3,2,3,2));
    s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1,0,1,0));
    s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3,2,3,2));

    r0.val = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1.val = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2.val = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3.val = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4.val = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5.val = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6.val = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7.val = _mm256_permute2f128_ps(s3, s7, 0x31);
}


// ============================================================
// 32-byte int8 dot-product vectors (8 lanes of 4 packed bytes)
// ============================================================
struct v_u8x32 { __m256i val; };
struct v_s8x32 { __m256i val; };
struct v_i32x8 { __m256i val; };

inline v_u8x32 v_load_u8x32(const void* p) {
    return v_u8x32{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))};
}
inline v_s8x32 v_load_s8x32(const void* p) {
    return v_s8x32{_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))};
}
inline void v_store_s8x32(int8_t* p, const v_s8x32& a) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a.val);
}
inline v_u8x32 v_dup4_u8x32(uint32_t word) {
    return v_u8x32{_mm256_set1_epi32(static_cast<int>(word))};
}
inline v_i32x8 v_zero_i32x8() {
    return v_i32x8{_mm256_setzero_si256()};
}
inline v_i32x8 v_dpbusd(const v_i32x8& acc, const v_u8x32& a, const v_s8x32& b) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return v_i32x8{_mm256_dpbusd_epi32(acc.val, a.val, b.val)};
#elif defined(__AVXVNNI__) || defined(__AVX512VNNI__)
    return v_i32x8{_mm256_dpbusd_avx_epi32(acc.val, a.val, b.val)};
#else
    // maddubs/madd fallback: unsigned a * signed b, pair sums in int16 then
    // widen to int32. Callers preserve the unsigned/signed operand contract.
    const __m256i p16 = _mm256_maddubs_epi16(a.val, b.val);
    const __m256i ones = _mm256_set1_epi16(1);
    return v_i32x8{_mm256_madd_epi16(p16, ones)};
#endif
}
template <int LANE>
inline v_i32x8 v_dpbusd_lane(const v_i32x8& acc, const v_u8x32& w,
                             const v_s8x32& a) {
    const __m256i idx = _mm256_set1_epi32(LANE);
    const __m256i av = _mm256_permutevar8x32_epi32(a.val, idx);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return v_i32x8{_mm256_dpbusd_epi32(acc.val, w.val, av)};
#elif defined(__AVXVNNI__) || defined(__AVX512VNNI__)
    return v_i32x8{_mm256_dpbusd_avx_epi32(acc.val, w.val, av)};
#else
    const __m256i p16 = _mm256_maddubs_epi16(w.val, av);
    return v_i32x8{_mm256_add_epi32(
        acc.val, _mm256_madd_epi16(p16, _mm256_set1_epi16(1)))};
#endif
}
inline v_f32x8 v_cvt_i32_f32x8(const v_i32x8& a) {
    return v_f32x8(_mm256_cvtepi32_ps(a.val));
}
inline v_i32x8 v_cvt_f32_i32x8_rne(const v_f32x8& a) {
    return v_i32x8{_mm256_cvtps_epi32(a.val)};
}
inline v_s8x32 v_pack_i32_to_s8x32(const v_i32x8& a0, const v_i32x8& a1,
                                   const v_i32x8& a2, const v_i32x8& a3) {
    const __m256i p01 = _mm256_packs_epi32(a0.val, a1.val);
    const __m256i p23 = _mm256_packs_epi32(a2.val, a3.val);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    return v_s8x32{_mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm)};
}
inline v_s8x32 v_xor_sign_s8x32(const v_s8x32& a) {
    return v_s8x32{_mm256_xor_si256(a.val, _mm256_set1_epi8(static_cast<char>(0x80)))};
}
inline v_u8x32 v_unpack_q4_u8x32(const uint8_t* p, int qoff) {
    const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + qoff));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(qs, m0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m0f);
    return v_u8x32{_mm256_set_m128i(hi, lo)};
}
inline v_s8x32 v_unpack_q4_s8x32(const uint8_t* p, int qoff) {
    const v_u8x32 u = v_unpack_q4_u8x32(p, qoff);
    return v_s8x32{_mm256_sub_epi8(u.val, _mm256_set1_epi8(8))};
}
inline int32_t v_sum_u8x32(const v_u8x32& a) {
    const __m256i s = _mm256_sad_epu8(a.val, _mm256_setzero_si256());
    __m128i lo = _mm256_castsi256_si128(s);
    __m128i hi = _mm256_extracti128_si256(s, 1);
    __m128i t = _mm_add_epi64(lo, hi);
    return static_cast<int32_t>(_mm_cvtsi128_si64(t) + _mm_extract_epi64(t, 1));
}
inline int32_t v_sum_s8x32(const v_s8x32& a) {
    const __m256i flipped = _mm256_xor_si256(a.val, _mm256_set1_epi8(static_cast<char>(0x80)));
    return v_sum_u8x32(v_u8x32{flipped}) - 128 * 32;
}
inline v_f32x8 v_broadcast_f16_f32x8(const void* p) {
    uint16_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    return v_f32x8(_mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(bits))));
}
inline v_f32x8 v_set4x2_f32(float a, float b) {
    return v_f32x8(_mm256_set_m128(_mm_set1_ps(b), _mm_set1_ps(a)));
}
inline v_i32x8 v_s8x32_as_i32x8(const v_s8x32& a) { return v_i32x8{a.val}; }
inline v_i32x8 v_u8x32_as_i32x8(const v_u8x32& a) { return v_i32x8{a.val}; }
inline v_s8x32 v_i32x8_as_s8x32(const v_i32x8& a) { return v_s8x32{a.val}; }
inline v_u8x32 v_i32x8_as_u8x32(const v_i32x8& a) { return v_u8x32{a.val}; }
inline void v_transpose_8x8_i32(v_i32x8 (&v)[8]) {
    const __m256i t0 = _mm256_unpacklo_epi32(v[0].val, v[1].val);
    const __m256i t1 = _mm256_unpackhi_epi32(v[0].val, v[1].val);
    const __m256i t2 = _mm256_unpacklo_epi32(v[2].val, v[3].val);
    const __m256i t3 = _mm256_unpackhi_epi32(v[2].val, v[3].val);
    const __m256i t4 = _mm256_unpacklo_epi32(v[4].val, v[5].val);
    const __m256i t5 = _mm256_unpackhi_epi32(v[4].val, v[5].val);
    const __m256i t6 = _mm256_unpacklo_epi32(v[6].val, v[7].val);
    const __m256i t7 = _mm256_unpackhi_epi32(v[6].val, v[7].val);
    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi64(t5, t7);
    v[0] = v_i32x8{_mm256_permute2x128_si256(u0, u4, 0x20)};
    v[1] = v_i32x8{_mm256_permute2x128_si256(u1, u5, 0x20)};
    v[2] = v_i32x8{_mm256_permute2x128_si256(u2, u6, 0x20)};
    v[3] = v_i32x8{_mm256_permute2x128_si256(u3, u7, 0x20)};
    v[4] = v_i32x8{_mm256_permute2x128_si256(u0, u4, 0x31)};
    v[5] = v_i32x8{_mm256_permute2x128_si256(u1, u5, 0x31)};
    v[6] = v_i32x8{_mm256_permute2x128_si256(u2, u6, 0x31)};
    v[7] = v_i32x8{_mm256_permute2x128_si256(u3, u7, 0x31)};
}

} // namespace avx2
} // namespace arch
} // namespace simd
} // namespace nnops
