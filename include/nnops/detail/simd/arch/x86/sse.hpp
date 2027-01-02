#pragma once
/// @file sse.hpp
/// @brief x86_64 SSE4.1/AVX2/F16C backend for the 128-bit vector types.
///
/// v_f32x4 is one __m128, v_f32x8 is two of them, and v_s8x16 / v_u8x16 are
/// __m128i. SSE4.1 is baseline on the target.
///
/// The v_f16x8 path (guarded by __F16C__) converts rather than computes in
/// fp16: arithmetic widens to fp32, runs one AVX/AVX2 instruction and narrows
/// back (v_abs/v_neg stay bitwise). Its transcendentals come from
/// avx2_mathfunc.hpp, which must be included at file scope — inside
/// `namespace sse` it nests into sse::nnops::simd::arch::avx2 and the `avx2::`
/// lookups below fail.
///
/// Only the narrowing conversion (v_cvt_f32_to_f16) is defined here; the
/// widening one lives in the f16 layer, where its fp32 return is arch::avx2's
/// single __m256, not this namespace's lo/hi v_f32x8. Two overloads would then
/// share a parameter type, and ADL on a v_f16x8 argument reaches this
/// namespace, so the call would be ambiguous rather than shadowed.
///
/// The fp16 8x8 transpose must double its interleave granularity
/// (16 -> 32 -> 64 bit) each stage; keeping 16-bit throughout is a bit
/// reversal, not a transpose.

#if !defined(NNOPS_ARCH_X86_64)
  #error "sse.hpp requires x86_64 architecture"
#endif

#include <smmintrin.h>  // SSE4.1
#include <immintrin.h>  // FMA + F16C intrinsics used by the helpers below
#include <cstdint>
#include <algorithm>
#include "sse_mathfunc.hpp"

#if defined(__F16C__)
#include "avx2_mathfunc.hpp"
#endif

namespace nnops {
namespace simd {
namespace arch {
namespace sse {

// ============================================================
// v_f32x4 — 128-bit float vector, backed by __m128
// ============================================================
struct v_f32x4 {
    __m128 val;

    v_f32x4() = default;
    explicit v_f32x4(__m128 v) : val(v) {}
    explicit v_f32x4(float s) : val(_mm_set1_ps(s)) {}
    v_f32x4(float v0, float v1, float v2, float v3)
        : val(_mm_setr_ps(v0, v1, v2, v3)) {}

    float operator[](int i) const {
        // A runtime lane index rules out the extract intrinsics (they need a
        // compile-time immediate).
        float tmp[4];
        _mm_storeu_ps(tmp, val);
        return tmp[i];
    }
};

// ============================================================
// v_f32x8 — 256-bit, emulated with two __m128
// ============================================================
struct v_f32x8 {
    __m128 lo, hi;

    v_f32x8() = default;
    explicit v_f32x8(float s) : lo(_mm_set1_ps(s)), hi(_mm_set1_ps(s)) {}
    v_f32x8(__m128 lo_, __m128 hi_) : lo(lo_), hi(hi_) {}
    v_f32x8(float v0, float v1, float v2, float v3,
             float v4, float v5, float v6, float v7)
        : lo(_mm_setr_ps(v0, v1, v2, v3))
        , hi(_mm_setr_ps(v4, v5, v6, v7)) {}
};

// ============================================================
// v_f32x4 operations
// ============================================================
inline v_f32x4 v_load_f32x4(const float* p) {
    return v_f32x4(_mm_loadu_ps(p));
}
inline void v_store(float* p, const v_f32x4& a) {
    _mm_storeu_ps(p, a.val);
}

/// 4x4 f32 transpose in registers: four row vectors become four column
/// vectors. The block primitive the pair-permutation kernels build on
/// (SpaceToDepth / PixelShuffle's 2x2 case turns 4 channel lanes into 4
/// spatial lanes with one of these).
inline void v_transpose_4x4_f32x4(v_f32x4& r0, v_f32x4& r1, v_f32x4& r2, v_f32x4& r3) {
    _MM_TRANSPOSE4_PS(r0.val, r1.val, r2.val, r3.val);
}
inline v_f32x4 v_set1_f32x4(float s)  { return v_f32x4(_mm_set1_ps(s)); }
inline v_f32x4 v_zero_f32x4()         { return v_f32x4(_mm_setzero_ps()); }

inline v_f32x4 v_add(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_add_ps(a.val, b.val));
}
inline v_f32x4 v_sub(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_sub_ps(a.val, b.val));
}
inline v_f32x4 v_mul(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_mul_ps(a.val, b.val));
}
inline v_f32x4 v_div(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_div_ps(a.val, b.val));
}
inline v_f32x4 v_fmadd(const v_f32x4& a, const v_f32x4& b, const v_f32x4& c) {
    // SSE has no FMA. The AVX2 namespace defines its own fused v_fmadd, but
    // the exported simd::v_f32x4 is sse's, so this is the form it gets.
    return v_f32x4(_mm_add_ps(_mm_mul_ps(a.val, b.val), c.val));
}

inline v_f32x4 v_min(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_min_ps(a.val, b.val));
}
inline v_f32x4 v_max(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_max_ps(a.val, b.val));
}
inline v_f32x4 v_abs(const v_f32x4& a) {
    return v_f32x4(_mm_andnot_ps(_mm_set1_ps(-0.0f), a.val));
}
inline v_f32x4 v_neg(const v_f32x4& a) {
    return v_f32x4(_mm_xor_ps(a.val, _mm_set1_ps(-0.0f)));
}

inline v_f32x4 v_cmplt(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_cmplt_ps(a.val, b.val));
}
inline v_f32x4 v_cmple(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_cmple_ps(a.val, b.val));
}
inline v_f32x4 v_cmpgt(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_cmpgt_ps(a.val, b.val));
}
inline v_f32x4 v_cmpge(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_cmpge_ps(a.val, b.val));
}
inline v_f32x4 v_ceq(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_cmpeq_ps(a.val, b.val));
}

inline v_f32x4 v_and(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_and_ps(a.val, b.val));
}
inline v_f32x4 v_or(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_mm_or_ps(a.val, b.val));
}

inline v_f32x4 v_sqrt(const v_f32x4& a) {
    return v_f32x4(_mm_sqrt_ps(a.val));
}

inline v_f32x4 v_rcp(const v_f32x4& a) {
    return v_f32x4(_mm_rcp_ps(a.val));
}
inline v_f32x4 v_rsqrt(const v_f32x4& a) {
    return v_f32x4(_mm_rsqrt_ps(a.val));
}

inline v_f32x4 v_exp(const v_f32x4& a) {
    return v_f32x4(exp_ps(a.val));
}
inline v_f32x4 v_log(const v_f32x4& a) {
    return v_f32x4(log_ps(a.val));
}
inline v_f32x4 v_sin(const v_f32x4& a) {
    return v_f32x4(sin_ps(a.val));
}
inline v_f32x4 v_cos(const v_f32x4& a) {
    return v_f32x4(cos_ps(a.val));
}
inline v_f32x4 v_tan(const v_f32x4& a) {
    return v_f32x4(tan_ps(a.val));
}
inline v_f32x4 v_tanh(const v_f32x4& a) {
    return v_f32x4(tanh_ps(a.val));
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

// ============================================================
// v_f32x8 operations (emulated with two 128-bit lanes)
// ============================================================
inline v_f32x8 v_load_f32x8(const float* p) {
    return v_f32x8(_mm_loadu_ps(p), _mm_loadu_ps(p + 4));
}
inline void v_store(float* p, const v_f32x8& a) {
    _mm_storeu_ps(p, a.lo);
    _mm_storeu_ps(p + 4, a.hi);
}
inline v_f32x8 v_set1_f32x8(float s) {
    __m128 v = _mm_set1_ps(s);
    return v_f32x8(v, v);
}
inline v_f32x8 v_zero_f32x8() {
    __m128 z = _mm_setzero_ps();
    return v_f32x8(z, z);
}

inline v_f32x8 v_add(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_add_ps(a.lo, b.lo), _mm_add_ps(a.hi, b.hi));
}
inline v_f32x8 v_sub(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_sub_ps(a.lo, b.lo), _mm_sub_ps(a.hi, b.hi));
}
inline v_f32x8 v_mul(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_mul_ps(a.lo, b.lo), _mm_mul_ps(a.hi, b.hi));
}
inline v_f32x8 v_div(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_div_ps(a.lo, b.lo), _mm_div_ps(a.hi, b.hi));
}
inline v_f32x8 v_fmadd(const v_f32x8& a, const v_f32x8& b, const v_f32x8& c) {
    return v_f32x8(
        _mm_add_ps(_mm_mul_ps(a.lo, b.lo), c.lo),
        _mm_add_ps(_mm_mul_ps(a.hi, b.hi), c.hi));
}

inline v_f32x8 v_min(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_min_ps(a.lo, b.lo), _mm_min_ps(a.hi, b.hi));
}
inline v_f32x8 v_max(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_max_ps(a.lo, b.lo), _mm_max_ps(a.hi, b.hi));
}
inline v_f32x8 v_abs(const v_f32x8& a) {
    return v_f32x8(_mm_andnot_ps(_mm_set1_ps(-0.0f), a.lo),
                    _mm_andnot_ps(_mm_set1_ps(-0.0f), a.hi));
}
inline v_f32x8 v_neg(const v_f32x8& a) {
    return v_f32x8(_mm_xor_ps(a.lo, _mm_set1_ps(-0.0f)),
                    _mm_xor_ps(a.hi, _mm_set1_ps(-0.0f)));
}
inline v_f32x8 v_rcp(const v_f32x8& a) {
    return v_f32x8(_mm_rcp_ps(a.lo), _mm_rcp_ps(a.hi));
}
inline v_f32x8 v_sqrt(const v_f32x8& a) {
    return v_f32x8(_mm_sqrt_ps(a.lo), _mm_sqrt_ps(a.hi));
}

inline v_f32x8 v_cmplt(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_cmplt_ps(a.lo, b.lo), _mm_cmplt_ps(a.hi, b.hi));
}
inline v_f32x8 v_cmple(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_cmple_ps(a.lo, b.lo), _mm_cmple_ps(a.hi, b.hi));
}
inline v_f32x8 v_cmpgt(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_cmpgt_ps(a.lo, b.lo), _mm_cmpgt_ps(a.hi, b.hi));
}
inline v_f32x8 v_cmpge(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_cmpge_ps(a.lo, b.lo), _mm_cmpge_ps(a.hi, b.hi));
}
inline v_f32x8 v_ceq(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_cmpeq_ps(a.lo, b.lo), _mm_cmpeq_ps(a.hi, b.hi));
}
inline v_f32x8 v_select(const v_f32x8& mask, const v_f32x8& yes, const v_f32x8& no) {
    return v_f32x8(_mm_blendv_ps(no.lo, yes.lo, mask.lo),
                   _mm_blendv_ps(no.hi, yes.hi, mask.hi));
}
inline uint32_t v_mask_bits(const v_f32x8& mask) {
    return static_cast<uint32_t>(_mm_movemask_ps(mask.lo)) |
           (static_cast<uint32_t>(_mm_movemask_ps(mask.hi)) << 4);
}
inline void v_store_mask_u8(uint8_t* p, const v_f32x8& mask) {
    const uint32_t bits = v_mask_bits(mask);
    for (int i = 0; i < 8; ++i) { p[i] = static_cast<uint8_t>((bits >> i) & 1u); }
}
inline v_f32x8 v_floor(const v_f32x8& a) {
    return v_f32x8(_mm_floor_ps(a.lo), _mm_floor_ps(a.hi));
}
inline v_f32x8 v_ceil(const v_f32x8& a) {
    return v_f32x8(_mm_ceil_ps(a.lo), _mm_ceil_ps(a.hi));
}
inline v_f32x8 v_trunc(const v_f32x8& a) {
    constexpr int mode = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
    return v_f32x8(_mm_round_ps(a.lo, mode), _mm_round_ps(a.hi, mode));
}

inline v_f32x8 v_and(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_and_ps(a.lo, b.lo), _mm_and_ps(a.hi, b.hi));
}
inline v_f32x8 v_or(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(_mm_or_ps(a.lo, b.lo), _mm_or_ps(a.hi, b.hi));
}

inline v_f32x8 v_exp(const v_f32x8& a) {
    return v_f32x8(exp_ps(a.lo), exp_ps(a.hi));
}
inline v_f32x8 v_log(const v_f32x8& a) {
    return v_f32x8(log_ps(a.lo), log_ps(a.hi));
}
inline v_f32x8 v_sin(const v_f32x8& a) {
    return v_f32x8(sin_ps(a.lo), sin_ps(a.hi));
}
inline v_f32x8 v_cos(const v_f32x8& a) {
    return v_f32x8(cos_ps(a.lo), cos_ps(a.hi));
}
inline v_f32x8 v_tan(const v_f32x8& a) {
    return v_f32x8(tan_ps(a.lo), tan_ps(a.hi));
}
inline v_f32x8 v_tanh(const v_f32x8& a) {
    return v_f32x8(tanh_ps(a.lo), tanh_ps(a.hi));
}

inline float v_reduce_sum(const v_f32x8& a) {
    v_f32x4 lo(a.lo), hi(a.hi);
    return v_reduce_sum(lo) + v_reduce_sum(hi);
}
inline float v_reduce_max(const v_f32x8& a) {
    v_f32x4 lo(a.lo), hi(a.hi);
    return std::max(v_reduce_max(lo), v_reduce_max(hi));
}
inline float v_reduce_min(const v_f32x8& a) {
    v_f32x4 lo(a.lo), hi(a.hi);
    return std::min(v_reduce_min(lo), v_reduce_min(hi));
}

// ============================================================
// v_f16x8 — 128-bit fp16 vector, backed by __m128i (F16C: assumes a CPU with
// _mm256_cvtph_ps / _mm256_cvtps_ph, AVX2 and FMA3)
// ============================================================
#if defined(__F16C__)

struct v_f16x8 {
    __m128i val;  // 8 × fp16 (binary16) values

    v_f16x8() = default;
    explicit v_f16x8(__m128i v) : val(v) {}
    explicit v_f16x8(float s) : val(_mm256_cvtps_ph(_mm256_set1_ps(s), 0)) {}
};

inline v_f16x8 v_load_f16x8(const uint16_t* p) {
    return v_f16x8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
inline void v_store(uint16_t* p, const v_f16x8& a) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.val);
}

inline v_f16x8 v_set1_f16x8(float s) {
    return v_f16x8(_mm256_cvtps_ph(_mm256_set1_ps(s), 0));
}
inline v_f16x8 v_zero_f16x8() {
    return v_f16x8(_mm_setzero_si128());
}

inline __m256 to_m256(const v_f32x8& a) {
    return _mm256_insertf128_ps(
        _mm256_castps128_ps256(a.lo), a.hi, 1);
}

inline v_f16x8 v_cvt_f32_to_f16(const v_f32x8& a) {
    __m256 f32 = to_m256(a);
    return v_f16x8(_mm256_cvtps_ph(f32, 0));
}

/// Round 8 f32 lanes onto the u8 grid (round-to-nearest-even, saturated at
/// [0,255]) and store the eight bytes; see avx2.hpp's twin.
inline void v_store_f32_to_u8(const v_f32x8& a, uint8_t* p) {
    const __m128i i32_lo = _mm_cvtps_epi32(a.lo);
    const __m128i i32_hi = _mm_cvtps_epi32(a.hi);
    const __m128i u16 = _mm_packus_epi32(i32_lo, i32_hi);
    const __m128i u8 = _mm_packus_epi16(u16, u16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), u8);
}

#define NNOPS_F16X8_BINOP(name, op) \
inline v_f16x8 name(const v_f16x8& a, const v_f16x8& b) { \
    __m256 fa = _mm256_cvtph_ps(a.val); \
    __m256 fb = _mm256_cvtph_ps(b.val); \
    return v_f16x8(_mm256_cvtps_ph(op(fa, fb), 0)); \
}

NNOPS_F16X8_BINOP(v_add, _mm256_add_ps)
NNOPS_F16X8_BINOP(v_sub, _mm256_sub_ps)
NNOPS_F16X8_BINOP(v_mul, _mm256_mul_ps)
NNOPS_F16X8_BINOP(v_div, _mm256_div_ps)
NNOPS_F16X8_BINOP(v_min, _mm256_min_ps)
NNOPS_F16X8_BINOP(v_max, _mm256_max_ps)

#undef NNOPS_F16X8_BINOP

inline v_f16x8 v_fmadd(const v_f16x8& a, const v_f16x8& b, const v_f16x8& c) {
    __m256 fa = _mm256_cvtph_ps(a.val);
    __m256 fb = _mm256_cvtph_ps(b.val);
    __m256 fc = _mm256_cvtph_ps(c.val);
    return v_f16x8(_mm256_cvtps_ph(_mm256_fmadd_ps(fa, fb, fc), 0));
}

inline v_f16x8 v_abs(const v_f16x8& a) {
    return v_f16x8(_mm_andnot_si128(_mm_set1_epi16(0x8000), a.val));
}
inline v_f16x8 v_neg(const v_f16x8& a) {
    return v_f16x8(_mm_xor_si128(a.val, _mm_set1_epi16(0x8000)));
}

// Returns 0xFFFF per lane (true) or 0x0000: compare in fp32, shift the all-ones
// 32-bit mask right by 16, then pack the lanes.
template <int Pred>
inline v_f16x8 f16_cmp_ordered(const v_f16x8& a, const v_f16x8& b) {
    __m256 fa = _mm256_cvtph_ps(a.val);
    __m256 fb = _mm256_cvtph_ps(b.val);
    __m256i mask = _mm256_castps_si256(_mm256_cmp_ps(fa, fb, Pred));
    mask = _mm256_srli_epi32(mask, 16);
    __m128i lo = _mm256_castsi256_si128(mask);
    __m128i hi = _mm256_extracti128_si256(mask, 1);
    return v_f16x8(_mm_packus_epi32(lo, hi));
}
inline v_f16x8 v_cmplt(const v_f16x8& a, const v_f16x8& b) {
    return f16_cmp_ordered<_CMP_LT_OS>(a, b);
}
inline v_f16x8 v_cmple(const v_f16x8& a, const v_f16x8& b) {
    return f16_cmp_ordered<_CMP_LE_OS>(a, b);
}
inline v_f16x8 v_cmpgt(const v_f16x8& a, const v_f16x8& b) {
    return v_cmplt(b, a);
}
inline v_f16x8 v_cmpge(const v_f16x8& a, const v_f16x8& b) {
    return v_cmple(b, a);
}
inline v_f16x8 v_ceq(const v_f16x8& a, const v_f16x8& b) {
    return f16_cmp_ordered<_CMP_EQ_OS>(a, b);
}
inline void v_store_mask_u8(uint8_t* p, const v_f16x8& mask) {
    // Masks are 0xFFFF/0x0000; packs_epi16 keeps 0xFFFF as 0xFF (packus would
    // map the signed 0xFFFF lane to zero), then & 1 gives the 0/1 byte.
    const __m128i bytes = _mm_and_si128(_mm_packs_epi16(mask.val, mask.val),
                                        _mm_set1_epi8(1));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), bytes);
}

inline v_f16x8 v_sqrt(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    return v_f16x8(_mm256_cvtps_ph(_mm256_sqrt_ps(f32), 0));
}
inline v_f16x8 v_rcp(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    return v_f16x8(_mm256_cvtps_ph(_mm256_rcp_ps(f32), 0));
}

inline v_f16x8 v_exp(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    return v_f16x8(_mm256_cvtps_ph(avx2::exp256_ps(f32), 0));
}
inline v_f16x8 v_log(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    return v_f16x8(_mm256_cvtps_ph(avx2::log256_ps(f32), 0));
}
inline v_f16x8 v_sin(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    return v_f16x8(_mm256_cvtps_ph(avx2::sin256_ps(f32), 0));
}
inline v_f16x8 v_cos(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    return v_f16x8(_mm256_cvtps_ph(avx2::cos256_ps(f32), 0));
}
inline v_f16x8 v_tan(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    return v_f16x8(_mm256_cvtps_ph(avx2::tan256_ps(f32), 0));
}
inline v_f16x8 v_tanh(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    return v_f16x8(_mm256_cvtps_ph(avx2::tanh256_ps(f32), 0));
}

inline float v_reduce_sum(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    __m128 lo = _mm256_castps256_ps128(f32);
    __m128 hi = _mm256_extractf128_ps(f32, 1);
    __m128 sum128 = _mm_add_ps(lo, hi);
    __m128 t = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    t = _mm_add_ps(t, _mm_shuffle_ps(t, t, 1));
    return _mm_cvtss_f32(t);
}
inline float v_reduce_max(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    __m128 lo = _mm256_castps256_ps128(f32);
    __m128 hi = _mm256_extractf128_ps(f32, 1);
    __m128 max128 = _mm_max_ps(lo, hi);
    __m128 t = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
    t = _mm_max_ps(t, _mm_shuffle_ps(t, t, 1));
    return _mm_cvtss_f32(t);
}
inline float v_reduce_min(const v_f16x8& a) {
    __m256 f32 = _mm256_cvtph_ps(a.val);
    __m128 lo = _mm256_castps256_ps128(f32);
    __m128 hi = _mm256_extractf128_ps(f32, 1);
    __m128 min128 = _mm_min_ps(lo, hi);
    __m128 t = _mm_min_ps(min128, _mm_movehl_ps(min128, min128));
    t = _mm_min_ps(t, _mm_shuffle_ps(t, t, 1));
    return _mm_cvtss_f32(t);
}

#endif  // defined(__F16C__)

// ============================================================
// v_s8x16 — 128-bit signed int8 vector, backed by __m128i
// ============================================================
struct v_s8x16 {
    __m128i val;

    v_s8x16() = default;
    explicit v_s8x16(__m128i v) : val(v) {}
    explicit v_s8x16(int8_t s) : val(_mm_set1_epi8(s)) {}

    int8_t operator[](int i) const {
        int8_t tmp[16];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp), val);
        return tmp[i];
    }
};

inline v_s8x16 v_load_s8x16(const int8_t* p) {
    return v_s8x16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
inline void v_store(int8_t* p, const v_s8x16& a) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.val);
}
inline v_s8x16 v_set1_s8x16(int8_t s)  { return v_s8x16(_mm_set1_epi8(s)); }
inline v_s8x16 v_zero_s8x16()         { return v_s8x16(_mm_setzero_si128()); }

// ============================================================
// v_u8x16 — 128-bit unsigned int8 vector, backed by __m128i
// ============================================================
struct v_u8x16 {
    __m128i val;

    v_u8x16() = default;
    explicit v_u8x16(__m128i v) : val(v) {}
    explicit v_u8x16(uint8_t s) : val(_mm_set1_epi8(static_cast<int8_t>(s))) {}

    uint8_t operator[](int i) const {
        uint8_t tmp[16];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp), val);
        return tmp[i];
    }
};

inline v_u8x16 v_load_u8x16(const uint8_t* p) {
    return v_u8x16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
inline void v_store(uint8_t* p, const v_u8x16& a) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.val);
}
inline v_u8x16 v_set1_u8x16(uint8_t s)  { return v_u8x16(_mm_set1_epi8(static_cast<int8_t>(s))); }
inline v_u8x16 v_zero_u8x16()         { return v_u8x16(_mm_setzero_si128()); }

// ============================================================
// Deinterleave (stride-2 gather) — load 2N elements, return {even, odd}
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
    return {v_f32x8(lo.even.val, hi.even.val),
            v_f32x8(lo.odd.val,  hi.odd.val)};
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
// FP16 deinterleave (F16C path)
// ============================================================
#if defined(__F16C__)

/// @brief Pair of v_f16x8 registers: even- and odd-indexed half elements.
struct v_f16x8x2_t { v_f16x8 even; v_f16x8 odd; };

/// @brief Load 16 contiguous f16s, return {h0,h2,...,h14}, {h1,h3,...,h15}.
/// Widens to f32, deinterleaves with the UNPCK cascade, narrows back.
inline v_f16x8x2_t v_interleave_f16x8(v_f16x8 a, v_f16x8 b) {
    return {v_f16x8(_mm_unpacklo_epi16(a.val, b.val)),
            v_f16x8(_mm_unpackhi_epi16(a.val, b.val))};
}
inline v_f16x8x2_t v_deinterleave_f16x8(const uint16_t* src) {
    __m256 flo = _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
    __m256 fhi = _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8)));

    __m128 flo_lo = _mm256_castps256_ps128(flo);       // f0,f1,f2,f3
    __m128 flo_hi = _mm256_extractf128_ps(flo, 1);      // f4,f5,f6,f7
    __m128 fhi_lo = _mm256_castps256_ps128(fhi);        // f8,f9,f10,f11
    __m128 fhi_hi = _mm256_extractf128_ps(fhi, 1);       // f12,f13,f14,f15

    // Low pair: deinterleave flo_lo (f0..f3) × fhi_lo (f8..f11)
    __m128 t0 = _mm_unpacklo_ps(flo_lo, fhi_lo);  // f0,f8, f1,f9
    __m128 t1 = _mm_unpackhi_ps(flo_lo, fhi_lo);  // f2,f10,f3,f11
    __m128 even_lo = _mm_unpacklo_ps(t0, t1);      // f0,f2, f8,f10
    __m128 odd_lo  = _mm_unpackhi_ps(t0, t1);      // f1,f3, f9,f11

    // High pair: deinterleave flo_hi (f4..f7) × fhi_hi (f12..f15)
    t0 = _mm_unpacklo_ps(flo_hi, fhi_hi);  // f4,f12, f5,f13
    t1 = _mm_unpackhi_ps(flo_hi, fhi_hi);  // f6,f14, f7,f15
    __m128 even_hi = _mm_unpacklo_ps(t0, t1);  // f4,f6, f12,f14
    __m128 odd_hi  = _mm_unpackhi_ps(t0, t1);  // f5,f7, f13,f15

    // Recombine: even = f0,f2,f4,f6, f8,f10,f12,f14
    __m128 ev_lo = _mm_shuffle_ps(even_lo, even_hi, _MM_SHUFFLE(1,0,1,0));
    __m128 ev_hi = _mm_shuffle_ps(even_lo, even_hi, _MM_SHUFFLE(3,2,3,2));
    __m256 even_f = _mm256_insertf128_ps(
        _mm256_castps128_ps256(ev_lo), ev_hi, 1);

    // Recombine: odd = f1,f3,f5,f7, f9,f11,f13,f15
    __m128 od_lo = _mm_shuffle_ps(odd_lo, odd_hi, _MM_SHUFFLE(1,0,1,0));
    __m128 od_hi = _mm_shuffle_ps(odd_lo, odd_hi, _MM_SHUFFLE(3,2,3,2));
    __m256 odd_f = _mm256_insertf128_ps(
        _mm256_castps128_ps256(od_lo), od_hi, 1);

    return {v_f16x8(_mm256_cvtps_ph(even_f, 0)),
            v_f16x8(_mm256_cvtps_ph(odd_f,  0))};
}

inline v_f16x8 v_load_even_f16x8(const uint16_t* src) {
    return v_deinterleave_f16x8(src).even;
}
inline v_f16x8 v_load_odd_f16x8(const uint16_t* src) {
    return v_deinterleave_f16x8(src).odd;
}

inline v_f16x8 v_load_stride2_even_f16x8(const uint16_t* src) {
    return v_deinterleave_f16x8(src).even;
}
inline v_f16x8 v_load_stride2_odd_f16x8(const uint16_t* src) {
    return v_deinterleave_f16x8(src).odd;
}

#endif  // defined(__F16C__)

// ============================================================
// 8×8 f32 transpose — 8 v_f32x8 rows → 8 v_f32x8 columns
//
// Decomposes into four 4×4 transposes on the lo/hi halves.
// ============================================================

/// @brief Transpose an 8×8 matrix of f32 held in 8 v_f32x8 registers.
inline void v_transpose_8x8(v_f32x8& r0, v_f32x8& r1, v_f32x8& r2, v_f32x8& r3,
                             v_f32x8& r4, v_f32x8& r5, v_f32x8& r6, v_f32x8& r7) {
    // 4×4 transpose of r{0..3}.lo → results go to r{0..3}.lo
    __m128 a0 = r0.lo, a1 = r1.lo, a2 = r2.lo, a3 = r3.lo;
    _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
    r0.lo = a0; r1.lo = a1; r2.lo = a2; r3.lo = a3;

    // Snapshot r{4..7}.lo (bottom-left source) before it is overwritten below.
    __m128 b0 = r4.lo, b1 = r5.lo, b2 = r6.lo, b3 = r7.lo;

    // 4×4 transpose of r{0..3}.hi → results go to r{4..7}.lo
    a0 = r0.hi; a1 = r1.hi; a2 = r2.hi; a3 = r3.hi;
    _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
    r4.lo = a0; r5.lo = a1; r6.lo = a2; r7.lo = a3;

    // 4×4 transpose of r{4..7}.lo (saved above) → results go to r{0..3}.hi
    _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
    r0.hi = b0; r1.hi = b1; r2.hi = b2; r3.hi = b3;

    // 4×4 transpose of r{4..7}.hi → results go to r{4..7}.hi
    a0 = r4.hi; a1 = r5.hi; a2 = r6.hi; a3 = r7.hi;
    _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
    r4.hi = a0; r5.hi = a1; r6.hi = a2; r7.hi = a3;
}

#if defined(__F16C__)
/// @brief Transpose an 8×8 matrix of f16 held in 8 v_f16x8 registers.
inline void v_transpose_8x8(v_f16x8& r0, v_f16x8& r1, v_f16x8& r2, v_f16x8& r3,
                             v_f16x8& r4, v_f16x8& r5, v_f16x8& r6, v_f16x8& r7) {
    // Stage 1: transpose 2×2 blocks (16-bit interleave of low/high halves)
    __m128i t0 = _mm_unpacklo_epi16(r0.val, r1.val);
    __m128i t1 = _mm_unpackhi_epi16(r0.val, r1.val);
    __m128i t2 = _mm_unpacklo_epi16(r2.val, r3.val);
    __m128i t3 = _mm_unpackhi_epi16(r2.val, r3.val);
    __m128i t4 = _mm_unpacklo_epi16(r4.val, r5.val);
    __m128i t5 = _mm_unpackhi_epi16(r4.val, r5.val);
    __m128i t6 = _mm_unpacklo_epi16(r6.val, r7.val);
    __m128i t7 = _mm_unpackhi_epi16(r6.val, r7.val);

    // Stage 2: transpose 4×4 blocks (32-bit interleave)
    __m128i u0 = _mm_unpacklo_epi32(t0, t2);  // rows 0-3, cols 0-1
    __m128i u1 = _mm_unpackhi_epi32(t0, t2);  // rows 0-3, cols 2-3
    __m128i u2 = _mm_unpacklo_epi32(t1, t3);  // rows 0-3, cols 4-5
    __m128i u3 = _mm_unpackhi_epi32(t1, t3);  // rows 0-3, cols 6-7
    __m128i u4 = _mm_unpacklo_epi32(t4, t6);  // rows 4-7, cols 0-1
    __m128i u5 = _mm_unpackhi_epi32(t4, t6);  // rows 4-7, cols 2-3
    __m128i u6 = _mm_unpacklo_epi32(t5, t7);  // rows 4-7, cols 4-5
    __m128i u7 = _mm_unpackhi_epi32(t5, t7);  // rows 4-7, cols 6-7

    // Stage 3: transpose 8×8 blocks (64-bit interleave)
    r0.val = _mm_unpacklo_epi64(u0, u4);  // col 0
    r1.val = _mm_unpackhi_epi64(u0, u4);  // col 1
    r2.val = _mm_unpacklo_epi64(u1, u5);  // col 2
    r3.val = _mm_unpackhi_epi64(u1, u5);  // col 3
    r4.val = _mm_unpacklo_epi64(u2, u6);  // col 4
    r5.val = _mm_unpackhi_epi64(u2, u6);  // col 5
    r6.val = _mm_unpacklo_epi64(u3, u7);  // col 6
    r7.val = _mm_unpackhi_epi64(u3, u7);  // col 7
}
#endif  // defined(__F16C__)

} // namespace sse
} // namespace arch
} // namespace simd
} // namespace nnops
