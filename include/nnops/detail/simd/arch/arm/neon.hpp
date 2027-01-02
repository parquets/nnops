#pragma once
/// @file neon.hpp
/// @brief ARM NEON backend for 128-bit f32 (v_f32x4), f16 (v_f16x8) and int8 vectors.
///
/// NEON (ASIMD) is mandatory on AArch64; there is no 256-bit register, so
/// v_f32x8 is emulated as two float32x4_t halves driven together. v_f16x8 is
/// native; its transcendentals widen to f32, run the Cephes polynomials in
/// neon_mathfunc.hpp, and narrow back — except v_exp, which stays in the f16
/// lanes (native range reduction, cubic polynomial and exponent splice).
///
/// Numerical contract: the f32 v_div and v_sqrt are the correctly-rounded
/// AArch64 FDIV/FSQRT, so they match the scalar reference and IEEE-754
/// (x/0 -> ±inf, 0/0 -> NaN). Do not swap in vrecpeq/vrsqrteq +
/// Newton-Raphson: they are not exact, and the rsqrt form returns NaN for
/// sqrt(0) (0 * inf). The f32 v_rcp is 1/a for the same reason (x86 keeps a
/// 12-bit _mm_rcp_ps, so NEON is the more accurate side here).
///
/// v_transpose_8x8 (f32) is four 4x4 transposes on the lo/hi halves, with the
/// bottom-left quadrant snapshotted because it and the top-right are each
/// other's destinations. The f16 variant interleaves with widening granularity
/// -- ZIP f16 -> u32 -> u64, as on x86 -- since an all-f16 ZIP produces a
/// bit-reversal, not a transpose. v_deinterleave_* use native LD2; the
/// v_load_even_* / v_load_stride2_* families are equivalent aliases.
///
/// Reference: OpenCV intrin_neon.hpp, onnxruntime MLAS NEON kernels.

#if !defined(NNOPS_ARCH_AARCH64)
  #error "neon.hpp requires AArch64 architecture"
#endif

#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include "neon_mathfunc.hpp"

namespace nnops {
namespace simd {
namespace arch {
namespace neon {

struct v_f32x4 {
    float32x4_t val;

    v_f32x4() = default;
    explicit v_f32x4(float32x4_t v) : val(v) {}
    explicit v_f32x4(float s) : val(vdupq_n_f32(s)) {}
    v_f32x4(float v0, float v1, float v2, float v3) {
        float tmp[4] = {v0, v1, v2, v3};
        val = vld1q_f32(tmp);
    }

    float operator[](int i) const {
        // vgetq_lane_f32 needs a compile-time lane index; clang rejects a runtime one.
        switch (i) {
            case 0:  return vgetq_lane_f32(val, 0);
            case 1:  return vgetq_lane_f32(val, 1);
            case 2:  return vgetq_lane_f32(val, 2);
            default: return vgetq_lane_f32(val, 3);
        }
    }
};

struct v_f32x8 {
    float32x4_t lo, hi;

    v_f32x8() = default;
    explicit v_f32x8(float s) : lo(vdupq_n_f32(s)), hi(vdupq_n_f32(s)) {}
    v_f32x8(float32x4_t lo_, float32x4_t hi_) : lo(lo_), hi(hi_) {}
    v_f32x8(float v0, float v1, float v2, float v3,
             float v4, float v5, float v6, float v7) {
        float tmp_lo[4] = {v0, v1, v2, v3};
        float tmp_hi[4] = {v4, v5, v6, v7};
        lo = vld1q_f32(tmp_lo);
        hi = vld1q_f32(tmp_hi);
    }
};

inline v_f32x4 v_load_f32x4(const float* p) {
    return v_f32x4(vld1q_f32(p));
}
inline void v_store(float* p, const v_f32x4& a) {
    vst1q_f32(p, a.val);
}
inline v_f32x4 v_set1_f32x4(float s)  { return v_f32x4(vdupq_n_f32(s)); }
inline v_f32x4 v_zero_f32x4() {
    return v_f32x4(vdupq_n_f32(0.0f));
}

inline v_f32x4 v_add(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vaddq_f32(a.val, b.val));
}
inline v_f32x4 v_sub(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vsubq_f32(a.val, b.val));
}
inline v_f32x4 v_mul(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vmulq_f32(a.val, b.val));
}

inline v_f32x4 v_div(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vdivq_f32(a.val, b.val));
}

inline v_f32x4 v_fmadd(const v_f32x4& a, const v_f32x4& b, const v_f32x4& c) {
    return v_f32x4(vfmaq_f32(c.val, a.val, b.val));
}

inline v_f32x4 v_min(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vminq_f32(a.val, b.val));
}
inline v_f32x4 v_max(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vmaxq_f32(a.val, b.val));
}
inline v_f32x4 v_abs(const v_f32x4& a) {
    return v_f32x4(vabsq_f32(a.val));
}
inline v_f32x4 v_neg(const v_f32x4& a) {
    return v_f32x4(vnegq_f32(a.val));
}

inline v_f32x4 v_cmplt(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vreinterpretq_f32_u32(vcltq_f32(a.val, b.val)));
}
inline v_f32x4 v_cmple(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vreinterpretq_f32_u32(vcleq_f32(a.val, b.val)));
}
inline v_f32x4 v_cmpgt(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vreinterpretq_f32_u32(vcgtq_f32(a.val, b.val)));
}
inline v_f32x4 v_cmpge(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vreinterpretq_f32_u32(vcgeq_f32(a.val, b.val)));
}
inline v_f32x4 v_ceq(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vreinterpretq_f32_u32(vceqq_f32(a.val, b.val)));
}

inline v_f32x4 v_and(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(a.val), vreinterpretq_u32_f32(b.val))));
}
inline v_f32x4 v_or(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(a.val), vreinterpretq_u32_f32(b.val))));
}

inline v_f32x4 v_sqrt(const v_f32x4& a) {
    return v_f32x4(vsqrtq_f32(a.val));
}

inline v_f32x4 v_rcp(const v_f32x4& a) {
    return v_f32x4(vdivq_f32(vdupq_n_f32(1.0f), a.val));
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
    float32x2_t sum2 = vadd_f32(vget_low_f32(a.val), vget_high_f32(a.val));
    sum2 = vpadd_f32(sum2, sum2);
    return vget_lane_f32(sum2, 0);
}
inline float v_reduce_max(const v_f32x4& a) {
    float32x2_t max2 = vpmax_f32(vget_low_f32(a.val), vget_high_f32(a.val));
    max2 = vpmax_f32(max2, max2);
    return vget_lane_f32(max2, 0);
}
inline float v_reduce_min(const v_f32x4& a) {
    float32x2_t min2 = vpmin_f32(vget_low_f32(a.val), vget_high_f32(a.val));
    min2 = vpmin_f32(min2, min2);
    return vget_lane_f32(min2, 0);
}

inline v_f32x8 v_load_f32x8(const float* p) {
    return v_f32x8(vld1q_f32(p), vld1q_f32(p + 4));
}
inline void v_store(float* p, const v_f32x8& a) {
    vst1q_f32(p, a.lo);
    vst1q_f32(p + 4, a.hi);
}
inline v_f32x8 v_set1_f32x8(float s) {
    auto v = vdupq_n_f32(s);
    return v_f32x8(v, v);
}
inline v_f32x8 v_zero_f32x8() {
    auto z = vdupq_n_f32(0.0f);
    return v_f32x8(z, z);
}

inline v_f32x8 v_add(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)); }
inline v_f32x8 v_sub(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)); }
inline v_f32x8 v_mul(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)); }
inline v_f32x8 v_fmadd(const v_f32x8& a, const v_f32x8& b, const v_f32x8& c)
    { return v_f32x8(vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)); }

inline v_f32x8 v_min(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(vminq_f32(a.lo, b.lo), vminq_f32(a.hi, b.hi)); }
inline v_f32x8 v_max(const v_f32x8& a, const v_f32x8& b)
    { return v_f32x8(vmaxq_f32(a.lo, b.lo), vmaxq_f32(a.hi, b.hi)); }
inline v_f32x8 v_abs(const v_f32x8& a)
    { return v_f32x8(vabsq_f32(a.lo), vabsq_f32(a.hi)); }
inline v_f32x8 v_neg(const v_f32x8& a)
    { return v_f32x8(vnegq_f32(a.lo), vnegq_f32(a.hi)); }

inline v_f32x8 v_div(const v_f32x8& a, const v_f32x8& b) {
    v_f32x4 lo_ret = v_div(v_f32x4(a.lo), v_f32x4(b.lo));
    v_f32x4 hi_ret = v_div(v_f32x4(a.hi), v_f32x4(b.hi));
    return v_f32x8(lo_ret.val, hi_ret.val);
}

/// Round to nearest, ties to even — the ONNX QuantizeLinear rule.
inline v_f32x8 v_round_even(const v_f32x8& a) {
    return v_f32x8(vrndnq_f32(a.lo), vrndnq_f32(a.hi));
}

inline v_f32x8 v_rcp(const v_f32x8& a) {
    v_f32x4 lo_ret = v_rcp(v_f32x4(a.lo));
    v_f32x4 hi_ret = v_rcp(v_f32x4(a.hi));
    return v_f32x8(lo_ret.val, hi_ret.val);
}

inline v_f32x8 v_cmplt(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(vreinterpretq_f32_u32(vcltq_f32(a.lo, b.lo)),
                    vreinterpretq_f32_u32(vcltq_f32(a.hi, b.hi)));
}
inline v_f32x8 v_cmple(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(vreinterpretq_f32_u32(vcleq_f32(a.lo, b.lo)),
                    vreinterpretq_f32_u32(vcleq_f32(a.hi, b.hi)));
}
inline v_f32x8 v_cmpgt(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(vreinterpretq_f32_u32(vcgtq_f32(a.lo, b.lo)),
                    vreinterpretq_f32_u32(vcgtq_f32(a.hi, b.hi)));
}
inline v_f32x8 v_cmpge(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(vreinterpretq_f32_u32(vcgeq_f32(a.lo, b.lo)),
                    vreinterpretq_f32_u32(vcgeq_f32(a.hi, b.hi)));
}
inline v_f32x8 v_ceq(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(vreinterpretq_f32_u32(vceqq_f32(a.lo, b.lo)),
                    vreinterpretq_f32_u32(vceqq_f32(a.hi, b.hi)));
}

/// Comparison masks are all-ones/zero per 32-bit lane, as on x86. v_select
/// picks @p yes where the mask lane is set; v_mask_bits packs the eight lanes
/// into a bit mask (lane i at bit i); v_store_mask_u8 narrows them to bytes.
inline v_f32x8 v_select(const v_f32x8& mask, const v_f32x8& yes, const v_f32x8& no) {
    return v_f32x8(vbslq_f32(vreinterpretq_u32_f32(mask.lo), yes.lo, no.lo),
                    vbslq_f32(vreinterpretq_u32_f32(mask.hi), yes.hi, no.hi));
}
inline uint32_t v_mask_bits(const v_f32x8& mask) {
    const uint32x4_t lo = vreinterpretq_u32_f32(mask.lo);
    const uint32x4_t hi = vreinterpretq_u32_f32(mask.hi);
    uint32_t bits = 0;
    bits |= vgetq_lane_u32(lo, 0) ? 1u : 0u;
    bits |= (vgetq_lane_u32(lo, 1) ? 1u : 0u) << 1;
    bits |= (vgetq_lane_u32(lo, 2) ? 1u : 0u) << 2;
    bits |= (vgetq_lane_u32(lo, 3) ? 1u : 0u) << 3;
    bits |= (vgetq_lane_u32(hi, 0) ? 1u : 0u) << 4;
    bits |= (vgetq_lane_u32(hi, 1) ? 1u : 0u) << 5;
    bits |= (vgetq_lane_u32(hi, 2) ? 1u : 0u) << 6;
    bits |= (vgetq_lane_u32(hi, 3) ? 1u : 0u) << 7;
    return bits;
}
inline void v_store_mask_u8(uint8_t* p, const v_f32x8& mask) {
    const uint32x4_t lo = vshrq_n_u32(vreinterpretq_u32_f32(mask.lo), 31);
    const uint32x4_t hi = vshrq_n_u32(vreinterpretq_u32_f32(mask.hi), 31);
    const uint16x8_t w = vcombine_u16(vmovn_u32(lo), vmovn_u32(hi));
    vst1_u8(p, vmovn_u16(w));
}

inline v_f32x8 v_floor(const v_f32x8& a) {
    return v_f32x8(vrndmq_f32(a.lo), vrndmq_f32(a.hi));
}
inline v_f32x8 v_ceil(const v_f32x8& a) {
    return v_f32x8(vrndpq_f32(a.lo), vrndpq_f32(a.hi));
}
inline v_f32x8 v_trunc(const v_f32x8& a) {
    return v_f32x8(vrndq_f32(a.lo), vrndq_f32(a.hi));
}

inline v_f32x8 v_and(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(vreinterpretq_f32_u32(
                        vandq_u32(vreinterpretq_u32_f32(a.lo), vreinterpretq_u32_f32(b.lo))),
                    vreinterpretq_f32_u32(
                        vandq_u32(vreinterpretq_u32_f32(a.hi), vreinterpretq_u32_f32(b.hi))));
}
inline v_f32x8 v_or(const v_f32x8& a, const v_f32x8& b) {
    return v_f32x8(vreinterpretq_f32_u32(
                        vorrq_u32(vreinterpretq_u32_f32(a.lo), vreinterpretq_u32_f32(b.lo))),
                    vreinterpretq_f32_u32(
                        vorrq_u32(vreinterpretq_u32_f32(a.hi), vreinterpretq_u32_f32(b.hi))));
}

inline v_f32x8 v_sqrt(const v_f32x8& a) {
    v_f32x4 lo(a.lo), hi(a.hi);
    return v_f32x8(v_sqrt(lo).val, v_sqrt(hi).val);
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
    return v_reduce_sum(v_f32x4(a.lo))
         + v_reduce_sum(v_f32x4(a.hi));
}
inline float v_reduce_max(const v_f32x8& a) {
    float lo = v_reduce_max(v_f32x4(a.lo));
    float hi = v_reduce_max(v_f32x4(a.hi));
    return lo > hi ? lo : hi;
}
inline float v_reduce_min(const v_f32x8& a) {
    float lo = v_reduce_min(v_f32x4(a.lo));
    float hi = v_reduce_min(v_f32x4(a.hi));
    return lo < hi ? lo : hi;
}

// ---------------------------------------------------------------- float16

struct v_f16x8 {
    float16x8_t val;

    v_f16x8() = default;
    explicit v_f16x8(float16x8_t v) : val(v) {}
    explicit v_f16x8(float s) : val(vdupq_n_f16(static_cast<float16_t>(s))) {}
    v_f16x8(uint16_t v0, uint16_t v1, uint16_t v2, uint16_t v3,
             uint16_t v4, uint16_t v5, uint16_t v6, uint16_t v7) {
        uint16_t tmp[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
        val = vreinterpretq_f16_u16(vld1q_u16(tmp));
    }
};

inline v_f16x8 v_load_f16x8(const uint16_t* p) {
    return v_f16x8(vreinterpretq_f16_u16(vld1q_u16(p)));
}
inline void v_store(uint16_t* p, const v_f16x8& a) {
    vst1q_u16(p, vreinterpretq_u16_f16(a.val));
}
inline v_f16x8 v_set1_f16x8(float s) {
    return v_f16x8(vdupq_n_f16(static_cast<float16_t>(s)));
}
inline v_f16x8 v_zero_f16x8() {
    return v_f16x8(vdupq_n_f16(static_cast<float16_t>(0.0f)));
}

inline v_f32x8 v_cvt_f16_to_f32(const v_f16x8& a) {
    float32x4_t f32_lo = vcvt_f32_f16(vget_low_f16(a.val));
    float32x4_t f32_hi = vcvt_f32_f16(vget_high_f16(a.val));

    return v_f32x8(f32_lo, f32_hi);
}
inline v_f16x8 v_cvt_f32_to_f16(const v_f32x8& a) {
    float16x4_t lo = vcvt_f16_f32(a.lo);
    float16x4_t hi = vcvt_f16_f32(a.hi);
    return v_f16x8(vcombine_f16(lo, hi));
}

/// Round 8 f32 lanes onto the u8 grid — round-to-nearest-even, saturated at
/// [0,255] (FCVTNU already maps negatives to zero) — and store the eight
/// bytes; see avx2.hpp's twin.
inline void v_store_f32_to_u8(const v_f32x8& a, uint8_t* p) {
    const uint32x4_t lo = vcvtnq_u32_f32(a.lo);
    const uint32x4_t hi = vcvtnq_u32_f32(a.hi);
    const uint16x8_t u16 = vcombine_u16(vqmovn_u32(lo), vqmovn_u32(hi));
    vst1_u8(p, vqmovn_u16(u16));
}

inline v_f16x8 v_add(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vaddq_f16(a.val, b.val));
}
inline v_f16x8 v_sub(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vsubq_f16(a.val, b.val));
}
inline v_f16x8 v_mul(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vmulq_f16(a.val, b.val));
}
inline v_f16x8 v_div(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vdivq_f16(a.val, b.val));
}
inline v_f16x8 v_fmadd(const v_f16x8& a, const v_f16x8& b, const v_f16x8& c) {
    return v_f16x8(vfmaq_f16(c.val, a.val, b.val));
}

inline v_f16x8 v_min(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vminq_f16(a.val, b.val));
}
inline v_f16x8 v_max(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vmaxq_f16(a.val, b.val));
}
inline v_f16x8 v_abs(const v_f16x8& a) {
    return v_f16x8(vabsq_f16(a.val));
}
inline v_f16x8 v_neg(const v_f16x8& a) {
    return v_f16x8(vnegq_f16(a.val));
}

inline v_f16x8 v_cmplt(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vreinterpretq_f16_u16(vcltq_f16(a.val, b.val)));
}
inline v_f16x8 v_cmple(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vreinterpretq_f16_u16(vcleq_f16(a.val, b.val)));
}
inline v_f16x8 v_cmpgt(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vreinterpretq_f16_u16(vcgtq_f16(a.val, b.val)));
}
inline v_f16x8 v_cmpge(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vreinterpretq_f16_u16(vcgeq_f16(a.val, b.val)));
}
inline v_f16x8 v_ceq(const v_f16x8& a, const v_f16x8& b) {
    return v_f16x8(vreinterpretq_f16_u16(vceqq_f16(a.val, b.val)));
}
/// f16 comparison masks are 0xFFFF / 0x0000 lanes; narrow them to 0/1 bytes.
inline void v_store_mask_u8(uint8_t* p, const v_f16x8& mask) {
    const uint8_t zero_one = 1;
    vst1_u8(p, vand_u8(vmovn_u16(vreinterpretq_u16_f16(mask.val)), vdup_n_u8(zero_one)));
}

inline v_f16x8 v_sqrt(const v_f16x8& a) {
    return v_f16x8(vsqrtq_f16(a.val));
}
inline v_f16x8 v_rcp(const v_f16x8& a) {
    return v_f16x8(vrecpeq_f16(a.val));
}

inline float v_reduce_sum(const v_f16x8& a) {
    // vaddvq_f16 is GCC-only, so mirror the f32 pairwise reduction.
    float16x4_t sum4 = vpadd_f16(vget_low_f16(a.val), vget_high_f16(a.val));
    sum4 = vpadd_f16(sum4, sum4);
    sum4 = vpadd_f16(sum4, sum4);
    return static_cast<float>(vget_lane_f16(sum4, 0));
}

inline float v_reduce_max(const v_f16x8& a) {
    float16x4_t lo = vget_low_f16(a.val);
    float16x4_t hi = vget_high_f16(a.val);
    float16x4_t max4 = vpmax_f16(lo, hi);
    max4 = vpmax_f16(max4, max4);
    max4 = vpmax_f16(max4, max4);
    return static_cast<float>(vget_lane_f16(max4, 0));
}
inline float v_reduce_min(const v_f16x8& a) {
    float16x4_t lo = vget_low_f16(a.val);
    float16x4_t hi = vget_high_f16(a.val);
    float16x4_t min4 = vpmin_f16(lo, hi);
    min4 = vpmin_f16(min4, min4);
    min4 = vpmin_f16(min4, min4);
    return static_cast<float>(vget_lane_f16(min4, 0));
}

/// Native f16 exp: range reduction by ln2 with a baked-in magic bias, a cubic
/// polynomial (1 + t + t²/2 + t³/6), and the 2^n scale assembled by shifting
/// the biased exponent into the f16 exponent field. Everything stays in the
/// eight f16 lanes; widening to
/// f32 doubles the instruction count for no precision the output can hold.
/// Denormal results (x < -0x1.368p+3) flush to zero, as the f16 exp kernels do.
inline v_f16x8 v_exp(const v_f16x8& a) {
    const float16x8_t x = a.val;
    const float16x8_t vlog2e = vreinterpretq_f16_u16(vmovq_n_u16(UINT16_C(0x3DC5)));
    const float16x8_t vmagic_bias = vreinterpretq_f16_u16(vmovq_n_u16(UINT16_C(0x660F)));
    const float16x8_t vminus_ln2_hi = vreinterpretq_f16_u16(vmovq_n_u16(UINT16_C(0xB98C)));
    const float16x8_t vminus_ln2_lo = vreinterpretq_f16_u16(vmovq_n_u16(UINT16_C(0x0AF4)));
    const float16x8_t vone = vdupq_n_f16(1.0f);
    const float16x8_t vhalf = vdupq_n_f16(0.5f);
    const float16x8_t vsixth = vdupq_n_f16(1.0f / 6.0f);
    const float16x8_t vdenorm_cutoff = vreinterpretq_f16_u16(vmovq_n_u16(UINT16_C(0xC8DA)));
    // exp(x) overflows f16 near x = 11.09; the magic-bias reduction only holds
    // while x*log2e stays inside the bias mantissa, so clamp and select inf.
    const float16x8_t voverflow = vreinterpretq_f16_u16(vmovq_n_u16(UINT16_C(0x4C8A)));  // 11.08
    const float16x8_t vinf = vreinterpretq_f16_u16(vmovq_n_u16(UINT16_C(0x7C00)));

    const float16x8_t xc = vminq_f16(x, voverflow);
    float16x8_t vn = vfmaq_f16(vmagic_bias, xc, vlog2e);
    const float16x8_t vs = vreinterpretq_f16_s16(vshlq_n_s16(vreinterpretq_s16_f16(vn), 10));
    vn = vsubq_f16(vn, vmagic_bias);
    float16x8_t vt = vfmaq_f16(xc, vn, vminus_ln2_hi);
    vt = vfmaq_f16(vt, vn, vminus_ln2_lo);
    // 1 + t + t^2/2 + t^3/6 over |t| <= ln2/2: the cubic turns the 0.1% the
    // degree-2 fit leaves into 6e-4, still four f16 lanes' worth of headroom.
    float16x8_t vp = vfmaq_f16(vhalf, vsixth, vt);
    vp = vfmaq_f16(vone, vp, vt);
    const float16x8_t vts = vmulq_f16(vt, vs);
    float16x8_t vf = vfmaq_f16(vs, vp, vts);

    const uint16x8_t vm_denorm = vcltq_f16(x, vdenorm_cutoff);
    const uint16x8_t vm_inf = vcgtq_f16(x, voverflow);
    uint16x8_t bits = vbicq_u16(vreinterpretq_u16_f16(vf), vm_denorm);
    bits = vbslq_u16(vm_inf, vreinterpretq_u16_f16(vinf), bits);
    return v_f16x8(vreinterpretq_f16_u16(bits));
}
inline v_f16x8 v_log(const v_f16x8& a) {
    v_f32x8 fa = v_cvt_f16_to_f32(a);
    v_f32x8 fr = v_f32x8(log_ps(fa.lo), log_ps(fa.hi));
    return v_cvt_f32_to_f16(fr);
}
inline v_f16x8 v_sin(const v_f16x8& a) {
    v_f32x8 fa = v_cvt_f16_to_f32(a);
    v_f32x8 fr = v_f32x8(sin_ps(fa.lo), sin_ps(fa.hi));
    return v_cvt_f32_to_f16(fr);
}
inline v_f16x8 v_cos(const v_f16x8& a) {
    v_f32x8 fa = v_cvt_f16_to_f32(a);
    v_f32x8 fr = v_f32x8(cos_ps(fa.lo), cos_ps(fa.hi));
    return v_cvt_f32_to_f16(fr);
}
inline v_f16x8 v_tan(const v_f16x8& a) {
    v_f32x8 fa = v_cvt_f16_to_f32(a);
    v_f32x8 fr = v_f32x8(tan_ps(fa.lo), tan_ps(fa.hi));
    return v_cvt_f32_to_f16(fr);
}
inline v_f16x8 v_tanh(const v_f16x8& a) {
    v_f32x8 fa = v_cvt_f16_to_f32(a);
    v_f32x8 fr = v_f32x8(tanh_ps(fa.lo), tanh_ps(fa.hi));
    return v_cvt_f32_to_f16(fr);
}

// ---------------------------------------------------------------- deinterleave

struct v_f32x4x2_t { v_f32x4 even; v_f32x4 odd; };
struct v_f32x8x2_t { v_f32x8 even; v_f32x8 odd; };
struct v_f16x8x2_t { v_f16x8 even; v_f16x8 odd; };

/// Load 8 f32s: even lanes {a0,a2,a4,a6}, odd {a1,a3,a5,a7}.
inline v_f32x4x2_t v_deinterleave_f32x4(const float* src) {
    float32x4x2_t v = vld2q_f32(src);
    return {v_f32x4(v.val[0]), v_f32x4(v.val[1])};
}

/// Load 16 f32s: two v_f32x8 results, {even} and {odd}.
inline v_f32x8x2_t v_deinterleave_f32x8(const float* src) {
    v_f32x4x2_t lo = v_deinterleave_f32x4(src);
    v_f32x4x2_t hi = v_deinterleave_f32x4(src + 8);
    return {v_f32x8(lo.even.val, hi.even.val),
            v_f32x8(lo.odd.val,  hi.odd.val)};
}

/// Load 16 f16s: two v_f16x8 results, {h0,h2,...,h14} and {h1,h3,...,h15}.
inline v_f16x8x2_t v_deinterleave_f16x8(const uint16_t* src) {
    float16x8x2_t v = vld2q_f16(
        reinterpret_cast<const float16_t*>(src));
    return {v_f16x8(v.val[0]), v_f16x8(v.val[1])};
}

/// Interleave two 8-lane vectors: lane 2i is a[i], lane 2i+1 is b[i]. The
/// result spans 16 lanes, returned as {first 8, second 8}.
inline v_f16x8x2_t v_interleave_f16x8(v_f16x8 a, v_f16x8 b) {
    return {v_f16x8(vzip1q_f16(a.val, b.val)), v_f16x8(vzip2q_f16(a.val, b.val))};
}
inline v_f32x8x2_t v_interleave_f32x8(v_f32x8 a, v_f32x8 b) {
    return {v_f32x8(vzip1q_f32(a.lo, b.lo), vzip2q_f32(a.lo, b.lo)),
            v_f32x8(vzip1q_f32(a.hi, b.hi), vzip2q_f32(a.hi, b.hi))};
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
inline v_f16x8 v_load_even_f16x8(const uint16_t* src) {
    return v_deinterleave_f16x8(src).even;
}
inline v_f16x8 v_load_odd_f16x8(const uint16_t* src) {
    return v_deinterleave_f16x8(src).odd;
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
inline v_f16x8 v_load_stride2_even_f16x8(const uint16_t* src) {
    return v_deinterleave_f16x8(src).even;
}
inline v_f16x8 v_load_stride2_odd_f16x8(const uint16_t* src) {
    return v_deinterleave_f16x8(src).odd;
}

// ---------------------------------------------------------------- 8x8 transpose

namespace {

/// In-place 4x4 transpose of four float32x4_t.
inline void transpose_4x4_f32(float32x4_t& r0, float32x4_t& r1,
                               float32x4_t& r2, float32x4_t& r3) {
    float32x4x2_t t01 = vtrnq_f32(r0, r1);   // {a0,b0,a2,b2}, {a1,b1,a3,b3}
    float32x4x2_t t23 = vtrnq_f32(r2, r3);   // {c0,d0,c2,d2}, {c1,d1,c3,d3}
    r0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
    r1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
    r2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
    r3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
}

}  // anonymous namespace

/// 4x4 f32 transpose in registers: four row vectors become four column
/// vectors. The block primitive the pair-permutation kernels build on
/// (SpaceToDepth / PixelShuffle's 2x2 case turns 4 channel lanes into 4
/// spatial lanes with one of these).
inline void v_transpose_4x4_f32x4(v_f32x4& r0, v_f32x4& r1, v_f32x4& r2, v_f32x4& r3) {
    transpose_4x4_f32(r0.val, r1.val, r2.val, r3.val);
}

inline void v_transpose_8x8(v_f32x8& r0, v_f32x8& r1, v_f32x8& r2, v_f32x8& r3,
                             v_f32x8& r4, v_f32x8& r5, v_f32x8& r6, v_f32x8& r7) {
    // Bottom-left must be saved: the next block writes it from the top-right,
    // which is where this quadrant goes.
    float32x4_t t0, t1, t2, t3;
    float32x4_t u0 = r4.lo, u1 = r5.lo, u2 = r6.lo, u3 = r7.lo;

    t0 = r0.lo; t1 = r1.lo; t2 = r2.lo; t3 = r3.lo;
    transpose_4x4_f32(t0, t1, t2, t3);
    r0.lo = t0; r1.lo = t1; r2.lo = t2; r3.lo = t3;

    t0 = r0.hi; t1 = r1.hi; t2 = r2.hi; t3 = r3.hi;
    transpose_4x4_f32(t0, t1, t2, t3);
    r4.lo = t0; r5.lo = t1; r6.lo = t2; r7.lo = t3;

    transpose_4x4_f32(u0, u1, u2, u3);
    r0.hi = u0; r1.hi = u1; r2.hi = u2; r3.hi = u3;

    t0 = r4.hi; t1 = r5.hi; t2 = r6.hi; t3 = r7.hi;
    transpose_4x4_f32(t0, t1, t2, t3);
    r4.hi = t0; r5.hi = t1; r6.hi = t2; r7.hi = t3;
}

/// 8x8 f16 transpose via ZIP with widening lanes: f16, then u32, then u64.
inline void v_transpose_8x8(v_f16x8& r0, v_f16x8& r1, v_f16x8& r2, v_f16x8& r3,
                             v_f16x8& r4, v_f16x8& r5, v_f16x8& r6, v_f16x8& r7) {
    float16x8_t t0 = vzip1q_f16(r0.val, r1.val);
    float16x8_t t1 = vzip2q_f16(r0.val, r1.val);
    float16x8_t t2 = vzip1q_f16(r2.val, r3.val);
    float16x8_t t3 = vzip2q_f16(r2.val, r3.val);
    float16x8_t t4 = vzip1q_f16(r4.val, r5.val);
    float16x8_t t5 = vzip2q_f16(r4.val, r5.val);
    float16x8_t t6 = vzip1q_f16(r6.val, r7.val);
    float16x8_t t7 = vzip2q_f16(r6.val, r7.val);

    uint32x4_t u0 = vzip1q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));  // rows 0-3, cols 0-1
    uint32x4_t u1 = vzip2q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));  // rows 0-3, cols 2-3
    uint32x4_t u2 = vzip1q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));  // rows 0-3, cols 4-5
    uint32x4_t u3 = vzip2q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));  // rows 0-3, cols 6-7
    uint32x4_t u4 = vzip1q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));  // rows 4-7, cols 0-1
    uint32x4_t u5 = vzip2q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));  // rows 4-7, cols 2-3
    uint32x4_t u6 = vzip1q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));  // rows 4-7, cols 4-5
    uint32x4_t u7 = vzip2q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));  // rows 4-7, cols 6-7

    r0.val = vreinterpretq_f16_u64(vzip1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)));
    r1.val = vreinterpretq_f16_u64(vzip2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)));
    r2.val = vreinterpretq_f16_u64(vzip1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)));
    r3.val = vreinterpretq_f16_u64(vzip2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)));
    r4.val = vreinterpretq_f16_u64(vzip1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)));
    r5.val = vreinterpretq_f16_u64(vzip2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)));
    r6.val = vreinterpretq_f16_u64(vzip1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)));
    r7.val = vreinterpretq_f16_u64(vzip2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)));
}

// ---------------------------------------------------------------- int8

struct v_s8x16 {
    int8x16_t val;

    v_s8x16() = default;
    explicit v_s8x16(int8x16_t v) : val(v) {}
    explicit v_s8x16(int8_t s) : val(vdupq_n_s8(s)) {}
};

inline v_s8x16 v_load_s8x16(const int8_t* p) {
    return v_s8x16(vld1q_s8(p));
}
inline void v_store(int8_t* p, const v_s8x16& a) {
    vst1q_s8(p, a.val);
}
inline v_s8x16 v_set1_s8x16(int8_t s)  { return v_s8x16(vdupq_n_s8(s)); }
inline v_s8x16 v_zero_s8x16()         { return v_s8x16(vdupq_n_s8(0)); }

struct v_u8x16 {
    uint8x16_t val;

    v_u8x16() = default;
    explicit v_u8x16(uint8x16_t v) : val(v) {}
    explicit v_u8x16(uint8_t s) : val(vdupq_n_u8(s)) {}
};

inline v_u8x16 v_load_u8x16(const uint8_t* p) {
    return v_u8x16(vld1q_u8(p));
}
inline void v_store(uint8_t* p, const v_u8x16& a) {
    vst1q_u8(p, a.val);
}
inline v_u8x16 v_set1_u8x16(uint8_t s)  { return v_u8x16(vdupq_n_u8(s)); }
inline v_u8x16 v_zero_u8x16()         { return v_u8x16(vdupq_n_u8(0)); }


// ============================================================
// 32-byte int8 dot-product vectors (two 16-byte halves)
// ============================================================
struct v_u8x32 { uint8x16_t lo, hi; };
struct v_s8x32 { int8x16_t lo, hi; };
struct v_i32x8 { int32x4_t lo, hi; };

inline v_u8x32 v_load_u8x32(const void* p) {
    const auto* q = static_cast<const uint8_t*>(p);
    return v_u8x32{vld1q_u8(q), vld1q_u8(q + 16)};
}
inline v_s8x32 v_load_s8x32(const void* p) {
    const auto* q = static_cast<const int8_t*>(p);
    return v_s8x32{vld1q_s8(q), vld1q_s8(q + 16)};
}
inline void v_store_s8x32(int8_t* p, const v_s8x32& a) {
    vst1q_s8(p, a.lo);
    vst1q_s8(p + 16, a.hi);
}
inline v_u8x32 v_dup4_u8x32(uint32_t word) {
    const uint8x16_t b = vreinterpretq_u8_u32(vdupq_n_u32(word));
    return v_u8x32{b, b};
}
inline v_i32x8 v_zero_i32x8() {
    const int32x4_t z = vdupq_n_s32(0);
    return v_i32x8{z, z};
}
// SDOT is signed x signed (FEAT_DotProd; the portable loop below is the
// fallback). The u8 operand is the weight quants in the active callers (Q4
// values 0..15, below 128), so reinterpreting them as signed is the same
// numeric product as an unsigned x signed dot and avoids the FEAT_I8MM-only
// USDOT instruction.
inline v_i32x8 v_dpbusd(const v_i32x8& acc, const v_u8x32& a, const v_s8x32& b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return v_i32x8{vdotq_s32(acc.lo, vreinterpretq_s8_u8(a.lo), b.lo),
                   vdotq_s32(acc.hi, vreinterpretq_s8_u8(a.hi), b.hi)};
#else
    // Portable fallback for AArch64 builds without FEAT_DotProd.
    uint8_t av[32];
    int8_t bv[32];
    vst1q_u8(av, a.lo);
    vst1q_u8(av + 16, a.hi);
    vst1q_s8(bv, b.lo);
    vst1q_s8(bv + 16, b.hi);
    int32_t rv[8];
    vst1q_s32(rv, acc.lo);
    vst1q_s32(rv + 4, acc.hi);
    for (int lane = 0; lane < 8; ++lane) {
        int32_t s = 0;
        for (int t = 0; t < 4; ++t) {
            s += static_cast<int32_t>(av[lane * 4 + t]) *
                 static_cast<int32_t>(bv[lane * 4 + t]);
        }
        rv[lane] += s;
    }
    return v_i32x8{vld1q_s32(rv), vld1q_s32(rv + 4)};
#endif
}
template <int LANE>
inline v_i32x8 v_dpbusd_lane(const v_i32x8& acc, const v_u8x32& w,
                             const v_s8x32& a) {
#if defined(__ARM_FEATURE_DOTPROD)
    if constexpr (LANE < 4) {
        return v_i32x8{
            vdotq_laneq_s32(acc.lo, vreinterpretq_s8_u8(w.lo), a.lo, LANE),
            vdotq_laneq_s32(acc.hi, vreinterpretq_s8_u8(w.hi), a.lo, LANE)};
    } else {
        return v_i32x8{
            vdotq_laneq_s32(acc.lo, vreinterpretq_s8_u8(w.lo), a.hi, LANE - 4),
            vdotq_laneq_s32(acc.hi, vreinterpretq_s8_u8(w.hi), a.hi, LANE - 4)};
    }
#else
    constexpr int lane = LANE;
    uint8_t wv[32];
    int8_t av[32];
    vst1q_u8(wv, w.lo);
    vst1q_u8(wv + 16, w.hi);
    vst1q_s8(av, a.lo);
    vst1q_s8(av + 16, a.hi);
    int32_t rv[8];
    vst1q_s32(rv, acc.lo);
    vst1q_s32(rv + 4, acc.hi);
    for (int c = 0; c < 8; ++c) {
        int32_t s = 0;
        for (int t = 0; t < 4; ++t) {
            s += static_cast<int32_t>(wv[c * 4 + t]) *
                 static_cast<int32_t>(av[lane * 4 + t]);
        }
        rv[c] += s;
    }
    return v_i32x8{vld1q_s32(rv), vld1q_s32(rv + 4)};
#endif
}
inline v_f32x8 v_cvt_i32_f32x8(const v_i32x8& a) {
    return v_f32x8(vcvtq_f32_s32(a.lo), vcvtq_f32_s32(a.hi));
}
inline v_i32x8 v_cvt_f32_i32x8_rne(const v_f32x8& a) {
    return v_i32x8{vcvtnq_s32_f32(a.lo), vcvtnq_s32_f32(a.hi)};
}
inline v_s8x32 v_pack_i32_to_s8x32(const v_i32x8& a0, const v_i32x8& a1,
                                   const v_i32x8& a2, const v_i32x8& a3) {
    const int16x8_t t0 = vcombine_s16(vqmovn_s32(a0.lo), vqmovn_s32(a0.hi));
    const int16x8_t t1 = vcombine_s16(vqmovn_s32(a1.lo), vqmovn_s32(a1.hi));
    const int16x8_t t2 = vcombine_s16(vqmovn_s32(a2.lo), vqmovn_s32(a2.hi));
    const int16x8_t t3 = vcombine_s16(vqmovn_s32(a3.lo), vqmovn_s32(a3.hi));
    return v_s8x32{vcombine_s8(vqmovn_s16(t0), vqmovn_s16(t1)),
                   vcombine_s8(vqmovn_s16(t2), vqmovn_s16(t3))};
}
inline v_s8x32 v_xor_sign_s8x32(const v_s8x32& a) {
    const uint8x16_t m = vdupq_n_u8(0x80);
    return v_s8x32{vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_s8(a.lo), m)),
                   vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_s8(a.hi), m))};
}
inline v_u8x32 v_unpack_q4_u8x32(const uint8_t* p, int qoff) {
    const uint8x16_t qs = vld1q_u8(p + qoff);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t lo = vandq_u8(qs, m0f);
    const uint8x16_t hi = vshrq_n_u8(qs, 4);
    return v_u8x32{lo, hi};
}
inline v_s8x32 v_unpack_q4_s8x32(const uint8_t* p, int qoff) {
    const uint8x16_t qs = vld1q_u8(p + qoff);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    return v_s8x32{vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, m0f)), eight),
                   vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), eight)};
}
inline int32_t v_sum_u8x32(const v_u8x32& a) {
    return static_cast<int32_t>(vaddlvq_u8(a.lo)) +
           static_cast<int32_t>(vaddlvq_u8(a.hi));
}
inline int32_t v_sum_s8x32(const v_s8x32& a) {
    return static_cast<int32_t>(vaddlvq_s8(a.lo)) +
           static_cast<int32_t>(vaddlvq_s8(a.hi));
}
inline v_f32x8 v_broadcast_f16_f32x8(const void* p) {
    uint16_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    const float16x4_t h = vreinterpret_f16_u16(vdup_n_u16(bits));
    const float32x4_t f = vcvt_f32_f16(vdup_lane_f16(h, 0));
    return v_f32x8(f, f);
}
inline v_f32x8 v_set4x2_f32(float a, float b) {
    return v_f32x8(vdupq_n_f32(a), vdupq_n_f32(b));
}
inline v_i32x8 v_s8x32_as_i32x8(const v_s8x32& a) {
    return v_i32x8{vreinterpretq_s32_s8(a.lo), vreinterpretq_s32_s8(a.hi)};
}
inline v_i32x8 v_u8x32_as_i32x8(const v_u8x32& a) {
    return v_i32x8{vreinterpretq_s32_u8(a.lo), vreinterpretq_s32_u8(a.hi)};
}
inline v_s8x32 v_i32x8_as_s8x32(const v_i32x8& a) {
    return v_s8x32{vreinterpretq_s8_s32(a.lo), vreinterpretq_s8_s32(a.hi)};
}
inline v_u8x32 v_i32x8_as_u8x32(const v_i32x8& a) {
    return v_u8x32{vreinterpretq_u8_s32(a.lo), vreinterpretq_u8_s32(a.hi)};
}
inline void v_transpose_4x4_i32(int32x4_t& a0, int32x4_t& a1,
                                int32x4_t& a2, int32x4_t& a3) {
    const int32x4_t t0 = vtrn1q_s32(a0, a1);
    const int32x4_t t1 = vtrn2q_s32(a0, a1);
    const int32x4_t t2 = vtrn1q_s32(a2, a3);
    const int32x4_t t3 = vtrn2q_s32(a2, a3);
    a0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0),
                                          vreinterpretq_s64_s32(t2)));
    a1 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1),
                                          vreinterpretq_s64_s32(t3)));
    a2 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0),
                                          vreinterpretq_s64_s32(t2)));
    a3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1),
                                          vreinterpretq_s64_s32(t3)));
}
inline void v_transpose_8x8_i32(v_i32x8 (&v)[8]) {
    int32x4_t lo0[4] = {v[0].lo, v[1].lo, v[2].lo, v[3].lo};
    int32x4_t lo1[4] = {v[4].lo, v[5].lo, v[6].lo, v[7].lo};
    int32x4_t hi0[4] = {v[0].hi, v[1].hi, v[2].hi, v[3].hi};
    int32x4_t hi1[4] = {v[4].hi, v[5].hi, v[6].hi, v[7].hi};
    v_transpose_4x4_i32(lo0[0], lo0[1], lo0[2], lo0[3]);
    v_transpose_4x4_i32(lo1[0], lo1[1], lo1[2], lo1[3]);
    v_transpose_4x4_i32(hi0[0], hi0[1], hi0[2], hi0[3]);
    v_transpose_4x4_i32(hi1[0], hi1[1], hi1[2], hi1[3]);
    v_i32x8 r[8];
    for (int g = 0; g < 4; ++g) {
        r[g] = v_i32x8{lo0[g], lo1[g]};
        r[g + 4] = v_i32x8{hi0[g], hi1[g]};
    }
    for (int g = 0; g < 8; ++g) {
        v[g] = r[g];
    }
}

} // namespace neon
} // namespace arch
} // namespace simd
} // namespace nnops
