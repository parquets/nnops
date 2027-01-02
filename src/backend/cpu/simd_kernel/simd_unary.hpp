#pragma once
/// @file simd_unary.hpp
/// @brief Tiled element-wise unary SIMD kernels over an m×n sub-matrix.
///
/// Each function walks an m-row × n-column tile with a per-row pitch in
/// elements for input and output. The API is type-generic via the
/// v_load_f32/v_store_f32 dispatch, so instantiate it with `float`, `half`
/// (f16) or `bfloat16` (where the CPU carries it). The vector loop computes in
/// f32 lanes for every float storage type, widening f16 once on load and
/// narrowing once on store.
///
/// Every kernel supports `add_to`: true accumulates onto the output
/// (out[i] += fn(in[i])), false overwrites it (out[i] = fn(in[i])).
///
/// Ops without vector primitives (the inverse trig/hyperbolic family, Erfc,
/// Expm1, Log1p) run through the scalar-only loop; Erf has its own f32-lane
/// kernel below. Floor/Ceil/Trunc/Sign/Round vectorize through the generic
/// SIMD ops (v_floor, v_ceil, v_trunc, compare+select, v_round_away).

#include "nnops/detail/simd/simd.hpp"
#include "tiled_map.hpp"

#include <cmath>

namespace nnops::kernel {

using namespace simd;

template <typename T, typename SimdK, typename ScalarK>
inline void tiled_unary_simd(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                             int64_t out_pitch, bool add_to, SimdK&& simd_kernel,
                             ScalarK&& scalar_kernel)
{
    tiled_map_simd<T, 1>({in}, {in_pitch}, out, out_pitch, m, n, add_to, simd_kernel,
                         scalar_kernel);
}

template <typename T, typename ScalarK>
inline void tiled_unary_scalar(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                               int64_t out_pitch, bool add_to, ScalarK&& scalar_kernel)
{
    tiled_map_scalar<T, 1>({in}, {in_pitch}, out, out_pitch, m, n, add_to, scalar_kernel);
}

template <typename T>
inline void exp(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_exp(x); },
        [](float v) { return std::exp(v); });
}

template <typename T>
inline void log(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_log(x); },
        [](float v) { return std::log(v); });
}

template <typename T>
inline void sin(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_sin(x); },
        [](float v) { return std::sin(v); });
}

template <typename T>
inline void cos(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_cos(x); },
        [](float v) { return std::cos(v); });
}

template <typename T>
inline void tan(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_tan(x); },
        [](float v) { return std::tan(v); });
}

template <typename T>
inline void tanh(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_tanh(x); },
        [](float v) { return std::tanh(v); });
}

template <typename T>
inline void abs(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_abs(x); },
        [](float v) { return v < 0.0f ? -v : v; });
}

template <typename T>
inline void neg(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_neg(x); },
        [](float v) { return -v; });
}

template <typename T>
inline void sqrt(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_sqrt(x); },
        [](float v) { return std::sqrt(v); });
}

template <typename T>
inline void recip(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_rcp(x); },
        [](float v) { return 1.0f / v; });
}

/// erf in f32 lanes for every storage dtype: the v_erf body is f32x8, so a
/// half or bf16 row widens once on load and narrows once on store.
template <typename T>
inline void erf(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to = false)
{
    constexpr int64_t L = simd_lane_for<T>;
    for (int64_t r = 0; r < m; ++r) {
        const T* in_row = in + r * in_pitch;
        T* out_row = out + r * out_pitch;
        int64_t i = 0;
        for (; i + L <= n; i += L) {
            const auto y = v_erf(v_load_f32(in_row + i));
            if (add_to) {
                v_store_f32(out_row + i, v_add(v_load_f32(out_row + i), y));
            } else {
                v_store_f32(out_row + i, y);
            }
        }
        for (; i < n; ++i) {
            s_store_add(&out_row[i], std::erf(s_load(&in_row[i])), add_to);
        }
    }
}

template <typename T>
inline void round(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_round_away(x); },
        [](float v) { return std::round(v); });
}

template <typename T>
inline void ceil(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_ceil(x); },
        [](float v) { return std::ceil(v); });
}

template <typename T>
inline void floor(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_floor(x); },
        [](float v) { return std::floor(v); });
}

template <typename T>
inline void sign(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vzero = v_zero_f32x8();
    auto vone = v_set1_f32x8(1.0f);
    auto vneg = v_set1_f32x8(-1.0f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vone, vneg](auto x) {
            const auto zero = vzero;
            const auto pos = v_cmpgt(x, zero);
            const auto neg = v_cmplt(x, zero);
            return v_select(pos, vone, v_select(neg, vneg, zero));
        },
        [](float v) { return (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f); });
}

// ============================================================
// Base-2 / base-10 and hyperbolic route through the existing vector exp/log;
// the inverse trigonometry and the inverse hyperbolics have no vector form in
// the abstraction, so they run through the scalar tail.
// ============================================================

template <typename T>
inline void exp2(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vln2 = v_set1_f32x8(0.6931471805599453f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vln2](auto x) { return v_exp(v_mul(x, vln2)); }, [](float v) { return std::exp2(v); });
}

template <typename T>
inline void log2(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vinvln2 = v_set1_f32x8(1.4426950408889634f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vinvln2](auto x) { return v_mul(v_log(x), vinvln2); },
        [](float v) { return std::log2(v); });
}

template <typename T>
inline void log10(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    auto vinvln10 = v_set1_f32x8(0.4342944819032518f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vinvln10](auto x) { return v_mul(v_log(x), vinvln10); },
        [](float v) { return std::log10(v); });
}

template <typename T>
inline void sinh(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vhalf = v_set1_f32x8(0.5f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vhalf](auto x) { return v_mul(v_sub(v_exp(x), v_exp(v_neg(x))), vhalf); },
        [](float v) { return std::sinh(v); });
}

template <typename T>
inline void cosh(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vhalf = v_set1_f32x8(0.5f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vhalf](auto x) { return v_mul(v_add(v_exp(x), v_exp(v_neg(x))), vhalf); },
        [](float v) { return std::cosh(v); });
}

template <typename T>
inline void asin(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::asin(v); });
}

template <typename T>
inline void acos(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::acos(v); });
}

template <typename T>
inline void atan(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::atan(v); });
}

template <typename T>
inline void asinh(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::asinh(v); });
}

template <typename T>
inline void acosh(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::acosh(v); });
}

template <typename T>
inline void atanh(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::atanh(v); });
}

template <typename T>
inline void erfc(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::erfc(v); });
}

// ============================================================
// graph-support additions: Square/Rsqrt vectorize directly; Trunc, Expm1
// and Log1p have no vector form in the abstraction and run scalar (Expm1 and
// Log1p must use the libm forms to keep their cancellation-free behavior near
// zero).
// ============================================================

template <typename T>
inline void square(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                   int64_t out_pitch, bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_mul(x, x); },
        [](float v) { return v * v; });
}

template <typename T>
inline void rsqrt(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    // v_rsqrt is the AVX approximate reciprocal (~2^-12), so it is not used
    // here: 1/sqrt gives the correctly rounded result the scalar tail expects.
    auto vone = v_set1_f32x8(1.0f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vone](auto x) { return v_div(vone, v_sqrt(x)); },
        [](float v) { return 1.0f / std::sqrt(v); });
}

template <typename T>
inline void trunc(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [](auto x) { return v_trunc(x); },
        [](float v) { return std::trunc(v); });
}

template <typename T>
inline void expm1(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::expm1(v); });
}

template <typename T>
inline void log1p(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                  bool add_to = false)
{
    tiled_unary_scalar(in, out, m, n, in_pitch, out_pitch, add_to,
                       [](float v) { return std::log1p(v); });
}

} // namespace nnops::kernel
