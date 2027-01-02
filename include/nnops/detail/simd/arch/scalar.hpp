#pragma once
/// @file scalar.hpp
/// @brief Scalar C++ fallback for the SIMD vector types.
///
/// Every operation is a plain element loop. This is what the vector types
/// degrade to when no ISA is selected, and the reference the vectorized
/// kernels are checked against.
///
/// f16 is stored as raw binary16 bits, and every arithmetic operation widens
/// to f32, computes, then rounds back — the same convert/compute/convert shape
/// as the x86 F16C path. The conversion itself is the onnxruntime MLAS bit
/// trick (no hardware conversion): subnormals are renormalized by adding and
/// subtracting a magic float.
///
/// f32 comparisons return 0xFFFFFFFF (a NaN bit pattern) for true and 0 for
/// false, and f16 masks 0xFFFF per lane — the SSE/NEON compare convention, so
/// compare results match the SIMD backends bit for bit.
///
/// v_s8x16 and v_u8x16 are storage only — load, store, set1, zero. No scalar
/// int8 arithmetic is provided.

#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>

namespace nnops {
namespace simd {
namespace arch {
namespace scalar {

// ============================================================
// v_f32x4 — 4 floats, stored as float[4]
// ============================================================
struct v_f32x4 {
    float v[4];

    v_f32x4() = default;
    explicit v_f32x4(float s) { v[0] = v[1] = v[2] = v[3] = s; }
    v_f32x4(float v0, float v1, float v2, float v3) {
        v[0] = v0; v[1] = v1; v[2] = v2; v[3] = v3;
    }
    float operator[](int i) const { return v[i]; }
    float& operator[](int i) { return v[i]; }
};

// ============================================================
// v_f32x8 — 8 floats, stored as float[8]
// ============================================================
struct v_f32x8 {
    float v[8];

    v_f32x8() = default;
    explicit v_f32x8(float s) {
        v[0] = v[1] = v[2] = v[3] = v[4] = v[5] = v[6] = v[7] = s;
    }
    v_f32x8(float v0, float v1, float v2, float v3,
             float v4, float v5, float v6, float v7) {
        v[0] = v0; v[1] = v1; v[2] = v2; v[3] = v3;
        v[4] = v4; v[5] = v5; v[6] = v6; v[7] = v7;
    }
    float operator[](int i) const { return v[i]; }
    float& operator[](int i) { return v[i]; }
};

inline v_f32x4 v_load_f32x4(const float* p) {
    return v_f32x4(p[0], p[1], p[2], p[3]);
}
inline void v_store(float* p, const v_f32x4& a) {
    p[0] = a[0]; p[1] = a[1]; p[2] = a[2]; p[3] = a[3];
}
inline v_f32x4 v_set1_f32x4(float s)  { return v_f32x4(s); }
inline v_f32x4 v_zero_f32x4()         { return v_f32x4(0.0f); }

/// 4x4 f32 transpose in registers: four row vectors become four column vectors.
inline void v_transpose_4x4_f32x4(v_f32x4& r0, v_f32x4& r1, v_f32x4& r2, v_f32x4& r3) {
    const float a0 = r0.v[0], a1 = r0.v[1], a2 = r0.v[2], a3 = r0.v[3];
    const float b0 = r1.v[0], b1 = r1.v[1], b2 = r1.v[2], b3 = r1.v[3];
    const float c0 = r2.v[0], c1 = r2.v[1], c2 = r2.v[2], c3 = r2.v[3];
    const float d0 = r3.v[0], d1 = r3.v[1], d2 = r3.v[2], d3 = r3.v[3];
    r0 = v_f32x4(a0, b0, c0, d0);
    r1 = v_f32x4(a1, b1, c1, d1);
    r2 = v_f32x4(a2, b2, c2, d2);
    r3 = v_f32x4(a3, b3, c3, d3);
}

inline v_f32x4 v_add(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]);
}
inline v_f32x4 v_sub(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(a[0]-b[0], a[1]-b[1], a[2]-b[2], a[3]-b[3]);
}
inline v_f32x4 v_mul(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(a[0]*b[0], a[1]*b[1], a[2]*b[2], a[3]*b[3]);
}
inline v_f32x4 v_div(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(a[0]/b[0], a[1]/b[1], a[2]/b[2], a[3]/b[3]);
}
inline v_f32x4 v_fmadd(const v_f32x4& a, const v_f32x4& b, const v_f32x4& c) {
    return v_f32x4(a[0]*b[0]+c[0], a[1]*b[1]+c[1], a[2]*b[2]+c[2], a[3]*b[3]+c[3]);
}

inline v_f32x4 v_min(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(std::min(a[0],b[0]), std::min(a[1],b[1]), std::min(a[2],b[2]), std::min(a[3],b[3]));
}
inline v_f32x4 v_max(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(std::max(a[0],b[0]), std::max(a[1],b[1]), std::max(a[2],b[2]), std::max(a[3],b[3]));
}

inline v_f32x4 v_abs(const v_f32x4& a) {
    return v_f32x4(std::abs(a[0]), std::abs(a[1]), std::abs(a[2]), std::abs(a[3]));
}
inline v_f32x4 v_neg(const v_f32x4& a) {
    return v_f32x4(-a[0], -a[1], -a[2], -a[3]);
}

// All-ones (NaN) mask for true, zero for false — the SSE/NEON convention.
namespace {
inline float _scalar_mask(bool cond) {
    uint32_t v = cond ? 0xFFFFFFFFu : 0u;
    float f;
    std::memcpy(&f, &v, sizeof(f));
    return f;
}
}
inline v_f32x4 v_cmplt(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_scalar_mask(a[0] < b[0]), _scalar_mask(a[1] < b[1]),
                    _scalar_mask(a[2] < b[2]), _scalar_mask(a[3] < b[3]));
}
inline v_f32x4 v_cmpgt(const v_f32x4& a, const v_f32x4& b) {
    return v_f32x4(_scalar_mask(a[0] > b[0]), _scalar_mask(a[1] > b[1]),
                    _scalar_mask(a[2] > b[2]), _scalar_mask(a[3] > b[3]));
}

inline v_f32x4 v_and(const v_f32x4& a, const v_f32x4& b) {
    uint32_t r[4];
    for (int i = 0; i < 4; ++i) {
        uint32_t ai, bi;
        std::memcpy(&ai, &a.v[i], 4);
        std::memcpy(&bi, &b.v[i], 4);
        ai &= bi;
        std::memcpy(&r[i], &ai, 4);
    }
    v_f32x4 result;
    std::memcpy(&result.v[0], r, 16);
    return result;
}

inline v_f32x4 v_sqrt(const v_f32x4& a) {
    return v_f32x4(std::sqrt(a[0]), std::sqrt(a[1]), std::sqrt(a[2]), std::sqrt(a[3]));
}
inline v_f32x4 v_exp(const v_f32x4& a) {
    return v_f32x4(std::exp(a[0]), std::exp(a[1]), std::exp(a[2]), std::exp(a[3]));
}
inline v_f32x4 v_log(const v_f32x4& a) {
    return v_f32x4(std::log(a[0]), std::log(a[1]), std::log(a[2]), std::log(a[3]));
}
inline v_f32x4 v_rcp(const v_f32x4& a) {
    return v_f32x4(1.0f/a[0], 1.0f/a[1], 1.0f/a[2], 1.0f/a[3]);
}
inline v_f32x4 v_sin(const v_f32x4& a) {
    return v_f32x4(std::sin(a[0]), std::sin(a[1]), std::sin(a[2]), std::sin(a[3]));
}
inline v_f32x4 v_cos(const v_f32x4& a) {
    return v_f32x4(std::cos(a[0]), std::cos(a[1]), std::cos(a[2]), std::cos(a[3]));
}
inline v_f32x4 v_tan(const v_f32x4& a) {
    return v_f32x4(std::tan(a[0]), std::tan(a[1]), std::tan(a[2]), std::tan(a[3]));
}
inline v_f32x4 v_tanh(const v_f32x4& a) {
    return v_f32x4(std::tanh(a[0]), std::tanh(a[1]), std::tanh(a[2]), std::tanh(a[3]));
}

// Horizontal reductions
inline float v_reduce_sum(const v_f32x4& a) {
    return a[0] + a[1] + a[2] + a[3];
}
inline float v_reduce_max(const v_f32x4& a) {
    return std::max({a[0], a[1], a[2], a[3]});
}
inline float v_reduce_min(const v_f32x4& a) {
    return std::min({a[0], a[1], a[2], a[3]});
}

inline v_f32x8 v_load_f32x8(const float* p) {
    return v_f32x8(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]);
}
inline void v_store(float* p, const v_f32x8& a) {
    for (int i = 0; i < 8; ++i) { p[i] = a[i]; }
}
inline v_f32x8 v_set1_f32x8(float s)  { return v_f32x8(s); }
inline v_f32x8 v_zero_f32x8()         { return v_f32x8(0.0f); }

inline v_f32x8 v_add(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = a[i] + b[i]; }
    return r;
}
inline v_f32x8 v_sub(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = a[i] - b[i]; }
    return r;
}
inline v_f32x8 v_mul(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = a[i] * b[i]; }
    return r;
}
inline v_f32x8 v_div(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = a[i] / b[i]; }
    return r;
}
inline v_f32x8 v_fmadd(const v_f32x8& a, const v_f32x8& b, const v_f32x8& c) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = a[i] * b[i] + c[i]; }
    return r;
}

inline v_f32x8 v_min(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::min(a[i], b[i]); }
    return r;
}
inline v_f32x8 v_max(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::max(a[i], b[i]); }
    return r;
}
inline v_f32x8 v_sqrt(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::sqrt(a[i]); }
    return r;
}
inline v_f32x8 v_round_even(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::nearbyintf(a[i]); }
    return r;
}
inline v_f32x8 v_exp(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::exp(a[i]); }
    return r;
}
inline v_f32x8 v_log(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::log(a[i]); }
    return r;
}
inline v_f32x8 v_sin(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::sin(a[i]); }
    return r;
}
inline v_f32x8 v_cos(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::cos(a[i]); }
    return r;
}
inline v_f32x8 v_tan(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::tan(a[i]); }
    return r;
}
inline v_f32x8 v_tanh(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::tanh(a[i]); }
    return r;
}
inline v_f32x8 v_abs(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::abs(a[i]); }
    return r;
}
inline v_f32x8 v_neg(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = -a[i]; }
    return r;
}
inline v_f32x8 v_rcp(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = 1.0f / a[i]; }
    return r;
}
inline v_f32x8 v_and(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) {
        uint32_t ai, bi;
        std::memcpy(&ai, &a.v[i], 4);
        std::memcpy(&bi, &b.v[i], 4);
        ai &= bi;
        std::memcpy(&r.v[i], &ai, 4);
    }
    return r;
}
inline v_f32x8 v_or(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) {
        uint32_t ai, bi;
        std::memcpy(&ai, &a.v[i], 4);
        std::memcpy(&bi, &b.v[i], 4);
        ai |= bi;
        std::memcpy(&r.v[i], &ai, 4);
    }
    return r;
}

inline v_f32x8 v_cmplt(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = _scalar_mask(a[i] < b[i]); }
    return r;
}
inline v_f32x8 v_cmple(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = _scalar_mask(a[i] <= b[i]); }
    return r;
}
inline v_f32x8 v_cmpgt(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = _scalar_mask(a[i] > b[i]); }
    return r;
}
inline v_f32x8 v_cmpge(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = _scalar_mask(a[i] >= b[i]); }
    return r;
}
inline v_f32x8 v_ceq(const v_f32x8& a, const v_f32x8& b) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = _scalar_mask(a[i] == b[i]); }
    return r;
}
inline v_f32x8 v_select(const v_f32x8& mask, const v_f32x8& yes, const v_f32x8& no) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) {
        uint32_t m;
        std::memcpy(&m, &mask.v[i], 4);
        r[i] = m != 0 ? yes[i] : no[i];
    }
    return r;
}
inline uint32_t v_mask_bits(const v_f32x8& mask) {
    uint32_t bits = 0;
    for (int i = 0; i < 8; ++i) {
        uint32_t m;
        std::memcpy(&m, &mask.v[i], 4);
        if (m != 0) { bits |= 1u << i; }
    }
    return bits;
}
inline void v_store_mask_u8(uint8_t* p, const v_f32x8& mask) {
    const uint32_t bits = v_mask_bits(mask);
    for (int i = 0; i < 8; ++i) { p[i] = static_cast<uint8_t>((bits >> i) & 1u); }
}
inline v_f32x8 v_floor(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::floor(a[i]); }
    return r;
}
inline v_f32x8 v_ceil(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::ceil(a[i]); }
    return r;
}
inline v_f32x8 v_trunc(const v_f32x8& a) {
    v_f32x8 r;
    for (int i = 0; i < 8; ++i) { r[i] = std::trunc(a[i]); }
    return r;
}

inline float v_reduce_sum(const v_f32x8& a) {
    float s = 0.0f;
    for (int i = 0; i < 8; ++i) { s += a[i]; }
    return s;
}
inline float v_reduce_max(const v_f32x8& a) {
    float best = a[0];
    for (int i = 1; i < 8; ++i) { if (a[i] > best) best = a[i]; }
    return best;
}
inline float v_reduce_min(const v_f32x8& a) {
    float best = a[0];
    for (int i = 1; i < 8; ++i) { if (a[i] < best) best = a[i]; }
    return best;
}

// ============================================================
// binary16 <-> binary32 — onnxruntime MLAS bit tricks
// ============================================================
namespace {

inline float f16_to_f32(uint16_t val) {
    constexpr uint32_t magic_val = 113u << 23;      // magic float for subnormal renormalization
    constexpr uint32_t shifted_exp_mask = 0x7C00u << 13;

    uint32_t bits = (val & 0x7FFFu) << 13;
    uint32_t v_exp = shifted_exp_mask & bits;
    bits += (127u - 15u) << 23;

    if (v_exp == shifted_exp_mask) {
        // Inf/NaN: one more exponent step
        bits += (128u - 16u) << 23;
    } else if (v_exp == 0) {
        // Zero or subnormal
        if (bits != 0) {
            // Subnormal: promote to normal, then renormalize with an FP subtract
            bits += 1u << 23;
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            float magic;
            std::memcpy(&magic, &magic_val, sizeof(magic));
            f -= magic;
            std::memcpy(&bits, &f, sizeof(bits));
        }
    }

    bits |= (val & 0x8000u) << 16;

    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline uint16_t f32_to_f16(float ff) {
    constexpr uint32_t f32infty_u   = 255u << 23;
    constexpr uint32_t f16max_u     = (127u + 16u) << 23;  // 2^16 cutoff: at/above this the value maps to Inf/NaN
    constexpr uint32_t denorm_magic = ((127u - 15u) + (23u - 10u) + 1u) << 23;
    constexpr uint32_t sign_mask    = 0x80000000u;

    uint32_t bits;
    std::memcpy(&bits, &ff, sizeof(bits));

    uint32_t sign = bits & sign_mask;
    bits ^= sign;

    uint16_t val;
    if (bits >= f16max_u) {
        // Inf or NaN (all exponent bits set)
        val = (bits > f32infty_u) ? 0x7E00u  // NaN → quiet NaN
                                  : 0x7C00u; // Inf
    } else {
        if (bits < (113u << 23)) {
            // Subnormal or zero: the magic float add normalizes and rounds
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            float magic_f;
            uint32_t magic_u = denorm_magic;
            std::memcpy(&magic_f, &magic_u, sizeof(magic_f));
            f += magic_f;
            std::memcpy(&bits, &f, sizeof(bits));
            val = static_cast<uint16_t>(bits - magic_u);
        } else {
            uint32_t mant_odd = (bits >> 13) & 1u;  // resulting mantissa LSB for round-to-even
            bits += ((15u - 127u) << 23) + 0xFFFu;  // bias adjust + rounding constant
            bits += mant_odd;
            val = static_cast<uint16_t>(bits >> 13);
        }
    }

    val |= static_cast<uint16_t>(sign >> 16);
    return val;
}

} // anonymous namespace

// ============================================================
// v_f16x8 — 8 halves, stored as raw binary16 bits in uint16_t[8]
// ============================================================
struct v_f16x8 {
    uint16_t bits[8];

    v_f16x8() = default;
    v_f16x8(uint16_t v0, uint16_t v1, uint16_t v2, uint16_t v3,
             uint16_t v4, uint16_t v5, uint16_t v6, uint16_t v7) {
        bits[0] = v0; bits[1] = v1; bits[2] = v2; bits[3] = v3;
        bits[4] = v4; bits[5] = v5; bits[6] = v6; bits[7] = v7;
    }
};

inline v_f16x8 v_load_f16x8(const uint16_t* p) {
    return v_f16x8(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
}
inline void v_store(uint16_t* p, const v_f16x8& a) {
    for (int i = 0; i < 8; ++i) { p[i] = a.bits[i]; }
}
inline v_f16x8 v_set1_f16x8(float s) {
    uint16_t h = f32_to_f16(s);
    return v_f16x8(h, h, h, h, h, h, h, h);
}
inline v_f16x8 v_zero_f16x8() {
    return v_f16x8(0, 0, 0, 0, 0, 0, 0, 0);
}

inline v_f32x8 v_cvt_f16_to_f32(const v_f16x8& a) {
    return v_f32x8(
        f16_to_f32(a.bits[0]), f16_to_f32(a.bits[1]),
        f16_to_f32(a.bits[2]), f16_to_f32(a.bits[3]),
        f16_to_f32(a.bits[4]), f16_to_f32(a.bits[5]),
        f16_to_f32(a.bits[6]), f16_to_f32(a.bits[7]));
}
inline v_f16x8 v_cvt_f32_to_f16(const v_f32x8& a) {
    return v_f16x8(
        f32_to_f16(a[0]), f32_to_f16(a[1]),
        f32_to_f16(a[2]), f32_to_f16(a[3]),
        f32_to_f16(a[4]), f32_to_f16(a[5]),
        f32_to_f16(a[6]), f32_to_f16(a[7]));
}

/// Round 8 f32 lanes onto the u8 grid (round-to-nearest-even, saturated at
/// [0,255]) and store the eight bytes; see x86/avx2.hpp's twin.
inline void v_store_f32_to_u8(const v_f32x8& a, uint8_t* p) {
    for (int i = 0; i < 8; ++i) {
        const float q = std::nearbyintf(a[i]);
        p[i] = static_cast<uint8_t>(q < 0.0f ? 0.0f : (q > 255.0f ? 255.0f : q));
    }
}

inline v_f16x8 v_add(const v_f16x8& a, const v_f16x8& b) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(f16_to_f32(a.bits[i]) + f16_to_f32(b.bits[i]));
    }
    return r;
}
inline v_f16x8 v_sub(const v_f16x8& a, const v_f16x8& b) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(f16_to_f32(a.bits[i]) - f16_to_f32(b.bits[i]));
    }
    return r;
}
inline v_f16x8 v_mul(const v_f16x8& a, const v_f16x8& b) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(f16_to_f32(a.bits[i]) * f16_to_f32(b.bits[i]));
    }
    return r;
}
inline v_f16x8 v_div(const v_f16x8& a, const v_f16x8& b) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(f16_to_f32(a.bits[i]) / f16_to_f32(b.bits[i]));
    }
    return r;
}
inline v_f16x8 v_fmadd(const v_f16x8& a, const v_f16x8& b, const v_f16x8& c) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(f16_to_f32(a.bits[i]) * f16_to_f32(b.bits[i]) + f16_to_f32(c.bits[i]));
    }
    return r;
}
inline v_f16x8 v_min(const v_f16x8& a, const v_f16x8& b) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::min(f16_to_f32(a.bits[i]), f16_to_f32(b.bits[i])));
    }
    return r;
}
inline v_f16x8 v_max(const v_f16x8& a, const v_f16x8& b) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::max(f16_to_f32(a.bits[i]), f16_to_f32(b.bits[i])));
    }
    return r;
}
inline v_f16x8 v_abs(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = a.bits[i] & 0x7FFFu;
    }
    return r;
}
inline v_f16x8 v_neg(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = a.bits[i] ^ 0x8000u;
    }
    return r;
}
inline v_f16x8 v_sqrt(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::sqrt(f16_to_f32(a.bits[i])));
    }
    return r;
}
inline v_f16x8 v_rcp(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(1.0f / f16_to_f32(a.bits[i]));
    }
    return r;
}

// f16 comparison masks are 0xFFFF (true) / 0x0000 per lane, matching the other
// backends; comparisons run on the widened f32 values (NaN false).
template <class Pred> inline v_f16x8 f16_cmp(const v_f16x8& a, const v_f16x8& b, Pred pred) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = pred(f16_to_f32(a.bits[i]), f16_to_f32(b.bits[i])) ? 0xFFFFu : 0x0000u;
    }
    return r;
}
inline v_f16x8 v_cmplt(const v_f16x8& a, const v_f16x8& b) {
    return f16_cmp(a, b, [](float x, float y) { return x < y; });
}
inline v_f16x8 v_cmple(const v_f16x8& a, const v_f16x8& b) {
    return f16_cmp(a, b, [](float x, float y) { return x <= y; });
}
inline v_f16x8 v_cmpgt(const v_f16x8& a, const v_f16x8& b) {
    return f16_cmp(a, b, [](float x, float y) { return x > y; });
}
inline v_f16x8 v_cmpge(const v_f16x8& a, const v_f16x8& b) {
    return f16_cmp(a, b, [](float x, float y) { return x >= y; });
}
inline v_f16x8 v_ceq(const v_f16x8& a, const v_f16x8& b) {
    return f16_cmp(a, b, [](float x, float y) { return x == y; });
}
inline void v_store_mask_u8(uint8_t* p, const v_f16x8& mask) {
    for (int i = 0; i < 8; ++i) { p[i] = static_cast<uint8_t>(mask.bits[i] & 1u); }
}

inline float v_reduce_sum(const v_f16x8& a) {
    float s = 0.0f;
    for (int i = 0; i < 8; ++i) { s += f16_to_f32(a.bits[i]); }
    return s;
}
inline float v_reduce_max(const v_f16x8& a) {
    float best = f16_to_f32(a.bits[0]);
    for (int i = 1; i < 8; ++i) {
        float x = f16_to_f32(a.bits[i]);
        if (x > best) { best = x; }
    }
    return best;
}
inline float v_reduce_min(const v_f16x8& a) {
    float best = f16_to_f32(a.bits[0]);
    for (int i = 1; i < 8; ++i) {
        float x = f16_to_f32(a.bits[i]);
        if (x < best) { best = x; }
    }
    return best;
}

inline v_f16x8 v_exp(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::exp(f16_to_f32(a.bits[i])));
    }
    return r;
}
inline v_f16x8 v_log(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::log(f16_to_f32(a.bits[i])));
    }
    return r;
}
inline v_f16x8 v_sin(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::sin(f16_to_f32(a.bits[i])));
    }
    return r;
}
inline v_f16x8 v_cos(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::cos(f16_to_f32(a.bits[i])));
    }
    return r;
}
inline v_f16x8 v_tan(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::tan(f16_to_f32(a.bits[i])));
    }
    return r;
}
inline v_f16x8 v_tanh(const v_f16x8& a) {
    v_f16x8 r;
    for (int i = 0; i < 8; ++i) {
        r.bits[i] = f32_to_f16(std::tanh(f16_to_f32(a.bits[i])));
    }
    return r;
}

// ============================================================
// Stride-2 gather — three spellings of one load. v_deinterleave_* reads 2N
// elements and returns the {even, odd} pair; v_load_even_* / v_load_odd_*
// return one half of it; v_load_stride2_even_* / v_load_stride2_odd_* are the
// same two functions under explicit names.
// ============================================================

struct v_f32x4x2_t { v_f32x4 even; v_f32x4 odd; };
struct v_f32x8x2_t { v_f32x8 even; v_f32x8 odd; };
struct v_f16x8x2_t { v_f16x8 even; v_f16x8 odd; };

inline v_f32x4x2_t v_deinterleave_f32x4(const float* src) {
    return {v_f32x4(src[0], src[2], src[4], src[6]),
            v_f32x4(src[1], src[3], src[5], src[7])};
}

inline v_f32x8x2_t v_deinterleave_f32x8(const float* src) {
    return {v_f32x8(src[0], src[2], src[4], src[6],
                     src[8], src[10],src[12],src[14]),
            v_f32x8(src[1], src[3], src[5], src[7],
                     src[9], src[11],src[13],src[15])};
}

inline v_f16x8x2_t v_interleave_f16x8(v_f16x8 a, v_f16x8 b) {
    v_f16x8 lo(a.bits[0], b.bits[0], a.bits[1], b.bits[1],
               a.bits[2], b.bits[2], a.bits[3], b.bits[3]);
    v_f16x8 hi(a.bits[4], b.bits[4], a.bits[5], b.bits[5],
               a.bits[6], b.bits[6], a.bits[7], b.bits[7]);
    return {lo, hi};
}
inline v_f16x8x2_t v_deinterleave_f16x8(const uint16_t* src) {
    return {v_f16x8(src[0], src[2], src[4], src[6],
                     src[8], src[10],src[12],src[14]),
            v_f16x8(src[1], src[3], src[5], src[7],
                     src[9], src[11],src[13],src[15])};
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

// ============================================================
// 8×8 transpose, in place — 8 registers of rows in, the same 8 holding
// columns out (f32x8 and f16x8)
// ============================================================

inline void v_transpose_8x8(v_f32x8& r0, v_f32x8& r1, v_f32x8& r2, v_f32x8& r3,
                             v_f32x8& r4, v_f32x8& r5, v_f32x8& r6, v_f32x8& r7) {
    float tmp[8][8];
    for (int i = 0; i < 8; ++i) {
        tmp[0][i] = r0[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[1][i] = r1[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[2][i] = r2[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[3][i] = r3[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[4][i] = r4[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[5][i] = r5[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[6][i] = r6[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[7][i] = r7[i];
    }
    for (int i = 0; i < 8; ++i) {
        r0[i] = tmp[i][0];
    }
    for (int i = 0; i < 8; ++i) {
        r1[i] = tmp[i][1];
    }
    for (int i = 0; i < 8; ++i) {
        r2[i] = tmp[i][2];
    }
    for (int i = 0; i < 8; ++i) {
        r3[i] = tmp[i][3];
    }
    for (int i = 0; i < 8; ++i) {
        r4[i] = tmp[i][4];
    }
    for (int i = 0; i < 8; ++i) {
        r5[i] = tmp[i][5];
    }
    for (int i = 0; i < 8; ++i) {
        r6[i] = tmp[i][6];
    }
    for (int i = 0; i < 8; ++i) {
        r7[i] = tmp[i][7];
    }
}

inline void v_transpose_8x8(v_f16x8& r0, v_f16x8& r1, v_f16x8& r2, v_f16x8& r3,
                             v_f16x8& r4, v_f16x8& r5, v_f16x8& r6, v_f16x8& r7) {
    uint16_t tmp[8][8];
    for (int i = 0; i < 8; ++i) {
        tmp[0][i] = r0.bits[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[1][i] = r1.bits[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[2][i] = r2.bits[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[3][i] = r3.bits[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[4][i] = r4.bits[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[5][i] = r5.bits[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[6][i] = r6.bits[i];
    }
    for (int i = 0; i < 8; ++i) {
        tmp[7][i] = r7.bits[i];
    }
    for (int i = 0; i < 8; ++i) {
        r0.bits[i] = tmp[i][0];
    }
    for (int i = 0; i < 8; ++i) {
        r1.bits[i] = tmp[i][1];
    }
    for (int i = 0; i < 8; ++i) {
        r2.bits[i] = tmp[i][2];
    }
    for (int i = 0; i < 8; ++i) {
        r3.bits[i] = tmp[i][3];
    }
    for (int i = 0; i < 8; ++i) {
        r4.bits[i] = tmp[i][4];
    }
    for (int i = 0; i < 8; ++i) {
        r5.bits[i] = tmp[i][5];
    }
    for (int i = 0; i < 8; ++i) {
        r6.bits[i] = tmp[i][6];
    }
    for (int i = 0; i < 8; ++i) {
        r7.bits[i] = tmp[i][7];
    }
}

// ============================================================
// v_s8x16 — 16 int8, stored as int8_t[16]
// ============================================================
struct v_s8x16 {
    int8_t v[16];

    v_s8x16() = default;
    explicit v_s8x16(int8_t s) {
        for (int i = 0; i < 16; ++i) {
            v[i] = s;
        }
    }
    int8_t operator[](int i) const { return v[i]; }
    int8_t& operator[](int i) { return v[i]; }
};

inline v_s8x16 v_load_s8x16(const int8_t* p) {
    v_s8x16 r;
    for (int i = 0; i < 16; ++i) {
        r[i] = p[i];
    }
    return r;
}
inline void v_store(int8_t* p, const v_s8x16& a) {
    for (int i = 0; i < 16; ++i) {
        p[i] = a[i];
    }
}
inline v_s8x16 v_set1_s8x16(int8_t s)  { return v_s8x16(s); }
inline v_s8x16 v_zero_s8x16()         { return v_s8x16(0); }

// ============================================================
// v_u8x16 — 16 uint8, stored as uint8_t[16]
// ============================================================
struct v_u8x16 {
    uint8_t v[16];

    v_u8x16() = default;
    explicit v_u8x16(uint8_t s) {
        for (int i = 0; i < 16; ++i) {
            v[i] = s;
        }
    }
    uint8_t operator[](int i) const { return v[i]; }
    uint8_t& operator[](int i) { return v[i]; }
};

inline v_u8x16 v_load_u8x16(const uint8_t* p) {
    v_u8x16 r;
    for (int i = 0; i < 16; ++i) {
        r[i] = p[i];
    }
    return r;
}
inline void v_store(uint8_t* p, const v_u8x16& a) {
    for (int i = 0; i < 16; ++i) {
        p[i] = a[i];
    }
}
inline v_u8x16 v_set1_u8x16(uint8_t s)  { return v_u8x16(s); }
inline v_u8x16 v_zero_u8x16()         { return v_u8x16(0); }


// ============================================================
// 32-byte int8 dot-product vectors (portable loops)
// ============================================================
struct v_u8x32 { uint8_t v[32]; };
struct v_s8x32 { int8_t v[32]; };
struct v_i32x8 { int32_t v[8]; };

inline v_u8x32 v_load_u8x32(const void* p) {
    v_u8x32 r;
    std::memcpy(r.v, p, 32);
    return r;
}
inline v_s8x32 v_load_s8x32(const void* p) {
    v_s8x32 r;
    std::memcpy(r.v, p, 32);
    return r;
}
inline void v_store_s8x32(int8_t* p, const v_s8x32& a) {
    std::memcpy(p, a.v, 32);
}
inline v_u8x32 v_dup4_u8x32(uint32_t word) {
    uint8_t b[4];
    std::memcpy(b, &word, 4);
    v_u8x32 r;
    for (int i = 0; i < 32; ++i) {
        r.v[i] = b[i & 3];
    }
    return r;
}
inline v_i32x8 v_zero_i32x8() {
    v_i32x8 r;
    for (int i = 0; i < 8; ++i) { r.v[i] = 0; }
    return r;
}
inline v_i32x8 v_dpbusd(const v_i32x8& acc, const v_u8x32& a, const v_s8x32& b) {
    v_i32x8 r = acc;
    for (int lane = 0; lane < 8; ++lane) {
        int32_t sum = 0;
        for (int t = 0; t < 4; ++t) {
            sum += static_cast<int32_t>(a.v[lane * 4 + t]) *
                   static_cast<int32_t>(b.v[lane * 4 + t]);
        }
        r.v[lane] += sum;
    }
    return r;
}
template <int LANE>
inline v_i32x8 v_dpbusd_lane(const v_i32x8& acc, const v_u8x32& w,
                             const v_s8x32& a) {
    int32_t av[4];
    std::memcpy(av, a.v + LANE * 4, sizeof(av));
    v_i32x8 r = acc;
    for (int c = 0; c < 8; ++c) {
        int32_t sum = 0;
        for (int t = 0; t < 4; ++t) {
            sum += static_cast<int32_t>(w.v[c * 4 + t]) *
                   static_cast<int32_t>(static_cast<int8_t>(av[t]));
        }
        r.v[c] += sum;
    }
    return r;
}
inline v_f32x8 v_cvt_i32_f32x8(const v_i32x8& a) {
    float tmp[8];
    for (int i = 0; i < 8; ++i) { tmp[i] = static_cast<float>(a.v[i]); }
    return v_load_f32x8(tmp);
}
inline v_i32x8 v_cvt_f32_i32x8_rne(const v_f32x8& a) {
    v_i32x8 r;
    for (int i = 0; i < 8; ++i) {
        r.v[i] = static_cast<int32_t>(std::nearbyintf(a.v[i]));
    }
    return r;
}
inline v_s8x32 v_pack_i32_to_s8x32(const v_i32x8& a0, const v_i32x8& a1,
                                   const v_i32x8& a2, const v_i32x8& a3) {
    const v_i32x8* src[4] = {&a0, &a1, &a2, &a3};
    v_s8x32 r;
    for (int q = 0; q < 4; ++q) {
        for (int i = 0; i < 8; ++i) {
            int32_t x = src[q]->v[i];
            x = x < -128 ? -128 : (x > 127 ? 127 : x);
            r.v[q * 8 + i] = static_cast<int8_t>(x);
        }
    }
    return r;
}
inline v_s8x32 v_xor_sign_s8x32(const v_s8x32& a) {
    v_s8x32 r;
    for (int i = 0; i < 32; ++i) {
        r.v[i] = static_cast<int8_t>(a.v[i] ^ static_cast<int8_t>(-128));
    }
    return r;
}
inline v_u8x32 v_unpack_q4_u8x32(const uint8_t* p, int qoff) {
    v_u8x32 r;
    const uint8_t* qs = p + qoff;
    for (int j = 0; j < 16; ++j) {
        r.v[j] = qs[j] & 0x0F;
        r.v[j + 16] = qs[j] >> 4;
    }
    return r;
}
inline v_s8x32 v_unpack_q4_s8x32(const uint8_t* p, int qoff) {
    const v_u8x32 u = v_unpack_q4_u8x32(p, qoff);
    v_s8x32 r;
    for (int i = 0; i < 32; ++i) {
        r.v[i] = static_cast<int8_t>(static_cast<int>(u.v[i]) - 8);
    }
    return r;
}
inline int32_t v_sum_u8x32(const v_u8x32& a) {
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) { s += a.v[i]; }
    return s;
}
inline int32_t v_sum_s8x32(const v_s8x32& a) {
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) { s += a.v[i]; }
    return s;
}
inline v_f32x8 v_broadcast_f16_f32x8(const void* p) {
    uint16_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    const float f = f16_to_f32(bits);
    return v_f32x8(f, f, f, f, f, f, f, f);
}
inline v_f32x8 v_set4x2_f32(float a, float b) {
    return v_f32x8(a, a, a, a, b, b, b, b);
}
inline v_i32x8 v_s8x32_as_i32x8(const v_s8x32& a) {
    v_i32x8 r;
    std::memcpy(r.v, a.v, 32);
    return r;
}
inline v_i32x8 v_u8x32_as_i32x8(const v_u8x32& a) {
    v_i32x8 r;
    std::memcpy(r.v, a.v, 32);
    return r;
}
inline v_s8x32 v_i32x8_as_s8x32(const v_i32x8& a) {
    v_s8x32 r;
    std::memcpy(r.v, a.v, 32);
    return r;
}
inline v_u8x32 v_i32x8_as_u8x32(const v_i32x8& a) {
    v_u8x32 r;
    std::memcpy(r.v, a.v, 32);
    return r;
}
inline void v_transpose_8x8_i32(v_i32x8 (&v)[8]) {
    v_i32x8 r[8];
    for (int g = 0; g < 8; ++g) {
        for (int c = 0; c < 8; ++c) {
            r[g].v[c] = v[c].v[g];
        }
    }
    for (int g = 0; g < 8; ++g) {
        v[g] = r[g];
    }
}

} // namespace scalar
} // namespace arch
} // namespace simd
} // namespace nnops
