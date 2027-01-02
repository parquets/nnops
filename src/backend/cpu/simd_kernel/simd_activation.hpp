#pragma once
/// @file simd_activation.hpp
/// @brief Tiled activation SIMD wrappers for m×n sub-matrices.
///
/// Each function wraps a pure SIMD kernel from activation_kernels.hpp,
/// pre-computes vector constants once per call, and delegates the
/// row-by-row SIMD+scalar loop to tiled_unary_simd.
///
/// The tiled loop runs in f32 lanes (v_f32x8) for f32/f16/bf16 storage, so
/// f16 widens once on load and narrows once on store.
///
/// Usage:
///   #include "simd_kernel/simd_activation.hpp"
///   using namespace nnops::kernel;
///   relu<float>(in, out, m, n, in_pitch, out_pitch, add_to);

#include "nnops/detail/simd/simd.hpp"
#include "activation_kernels.hpp"
#include "simd_unary.hpp"

#include <algorithm>
#include <cmath>

namespace nnops::kernel {

using namespace simd;

template <typename T>
inline void relu(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vzero = v_zero_f32x8();
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [vzero](auto x) { return v_relu(x, vzero); },
        [](float v) { return v > 0.0f ? v : 0.0f; });
}

template <typename T>
inline void leaky_relu(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                       int64_t out_pitch, bool add_to, float alpha)
{
    auto vzero = v_zero_f32x8();
    auto valpha = v_set1_f32x8(alpha);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, valpha](auto x) { return v_leaky_relu(x, vzero, valpha); },
        [alpha](float v) { return v > 0.0f ? v : alpha * v; });
}

template <typename T>
inline void sigmoid(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                    bool add_to = false)
{
    auto vone = v_set1_f32x8(1.0f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [vone](auto x) { return v_sigmoid(x, vone); },
        [](float v) { return 1.0f / (1.0f + std::exp(-v)); });
}

template <typename T>
inline void gelu(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vhalf = v_set1_f32x8(0.5f);
    auto vone = v_set1_f32x8(1.0f);
    auto vc = v_set1_f32x8(0.7978845608028654f);
    auto vcoeff = v_set1_f32x8(0.044715f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vhalf, vone, vc, vcoeff](auto x) { return v_gelu(x, vhalf, vone, vc, vcoeff); },
        [](float x) {
            return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        });
}

template <typename T>
inline void silu(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vone = v_set1_f32x8(1.0f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to, [vone](auto x) { return v_silu(x, vone); },
        [](float x) { return x / (1.0f + std::exp(-x)); });
}

template <typename T>
inline void hard_swish(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                       int64_t out_pitch, bool add_to, float beta)
{
    auto vzero = v_zero_f32x8();
    auto v3 = v_set1_f32x8(3.0f);
    auto v6 = v_set1_f32x8(6.0f);
    auto vscale = v_set1_f32x8(beta / 6.0f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, v3, v6, vscale](auto x) { return v_hard_swish(x, vzero, v3, v6, vscale); },
        [beta](float x) { return x * std::min(std::max(x + 3.0f, 0.0f), 6.0f) * (beta / 6.0f); });
}

template <typename T>
inline void elu(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                bool add_to, float alpha)
{
    auto vzero = v_zero_f32x8();
    auto valpha = v_set1_f32x8(alpha);
    auto vone = v_set1_f32x8(1.0f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, valpha, vone](auto x) { return v_elu(x, vzero, valpha, vone); },
        [alpha](float x) { return x > 0.0f ? x : alpha * (std::exp(x) - 1.0f); });
}

template <typename T>
inline void hard_sigmoid(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                         int64_t out_pitch, bool add_to, float alpha, float beta)
{
    auto vzero = v_zero_f32x8();
    auto vone = v_set1_f32x8(1.0f);
    auto valpha = v_set1_f32x8(alpha);
    auto vbeta = v_set1_f32x8(beta);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vone, valpha, vbeta](auto x) {
            return v_hard_sigmoid(x, vzero, vone, valpha, vbeta);
        },
        [alpha, beta](float x) { return std::min(std::max(alpha * x + beta, 0.0f), 1.0f); });
}

template <typename T>
inline void softplus(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                     bool add_to, float beta)
{
    auto vzero = v_zero_f32x8();
    auto vone = v_set1_f32x8(1.0f);
    auto vbeta = v_set1_f32x8(beta);
    auto vinv = v_set1_f32x8(1.0f / beta);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vone, vbeta, vinv](auto x) {
            return v_mul(v_softplus(v_mul(x, vbeta), vzero, vone), vinv);
        },
        [beta](float x) {
            const float z = beta * x;
            return (std::max(z, 0.0f) + std::log1p(std::exp(-std::fabs(z)))) / beta;
        });
}

template <typename T>
inline void selu(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to, float alpha, float scale)
{
    auto vzero = v_zero_f32x8();
    auto vone = v_set1_f32x8(1.0f);
    auto valpha = v_set1_f32x8(alpha);
    auto vscale = v_set1_f32x8(scale);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vone, valpha, vscale](auto x) { return v_selu(x, vzero, valpha, vscale, vone); },
        [alpha, scale](float x) { return scale * (x > 0.0f ? x : alpha * (std::exp(x) - 1.0f)); });
}

template <typename T>
inline void mish(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vzero = v_zero_f32x8();
    auto vone = v_set1_f32x8(1.0f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vone](auto x) { return v_mish(x, vzero, vone); },
        [](float x) {
            return x * std::tanh(std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x))));
        });
}

template <typename T>
inline void quick_gelu(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                       int64_t out_pitch, bool add_to, float alpha)
{
    auto vone = v_set1_f32x8(1.0f);
    auto valpha = v_set1_f32x8(alpha);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vone, valpha](auto x) { return v_quick_gelu(x, vone, valpha); },
        [alpha](float x) { return x / (1.0f + std::exp(-alpha * x)); });
}

/// Exact GELU: 0.5x(1 + erf(x/√2)), in f32 lanes for every storage dtype.
template <typename T>
inline void gelu_exact(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                       int64_t out_pitch, bool add_to = false)
{
    constexpr int64_t L = simd_lane_for<T>;
    const auto vsqrt_half = v_set1_f32x8(0.7071067811865476f);
    const auto vhalf = v_set1_f32x8(0.5f);
    const auto vone = v_set1_f32x8(1.0f);
    for (int64_t r = 0; r < m; ++r) {
        const T* in_row = in + r * in_pitch;
        T* out_row = out + r * out_pitch;
        int64_t i = 0;
        for (; i + L <= n; i += L) {
            const auto x = v_load_f32(in_row + i);
            const auto e = v_erf(v_mul(x, vsqrt_half));
            const auto y = v_mul(v_mul(vhalf, x), v_add(vone, e));
            if (add_to) {
                v_store_f32(out_row + i, v_add(v_load_f32(out_row + i), y));
            } else {
                v_store_f32(out_row + i, y);
            }
        }
        for (; i < n; ++i) {
            const float x = s_load(&in_row[i]);
            const float y = 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f));
            s_store_add(&out_row[i], y, add_to);
        }
    }
}

// ============================================================
// graph-support additions. CELU, BNLL, Shrink and Threshold vectorize from the
// generic primitives (Shrink/Threshold use compare + v_select).
// ============================================================

template <typename T>
inline void celu(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to, float alpha)
{
    auto vzero = v_zero_f32x8();
    auto vone = v_set1_f32x8(1.0f);
    auto valpha = v_set1_f32x8(alpha);
    auto vinv = v_set1_f32x8(1.0f / alpha);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vone, valpha, vinv](auto x) { return v_celu(x, vzero, vone, valpha, vinv); },
        [alpha](float x) {
            return x < 0.0f ? alpha * (std::exp(x / alpha) - 1.0f) : x;
        });
}

template <typename T>
inline void bnll(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                 bool add_to = false)
{
    auto vzero = v_zero_f32x8();
    auto vone = v_set1_f32x8(1.0f);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vone](auto x) { return v_softplus(x, vzero, vone); },
        [](float x) {
            return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x)));
        });
}

template <typename T>
inline void shrink(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch, int64_t out_pitch,
                   bool add_to, float bias, float lambda)
{
    auto vzero = v_zero_f32x8();
    auto vbias = v_set1_f32x8(bias);
    auto vlo = v_set1_f32x8(-lambda);
    auto vhi = v_set1_f32x8(lambda);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vbias, vlo, vhi](auto x) {
            const auto below = v_cmplt(x, vlo);
            const auto above = v_cmpgt(x, vhi);
            return v_select(below, v_add(x, vbias),
                            v_select(above, v_sub(x, vbias), vzero));
        },
        [bias, lambda](float v) {
            return v < -lambda ? v + bias : (v > lambda ? v - bias : 0.0f);
        });
}

template <typename T>
inline void threshold(const T* in, T* out, int64_t m, int64_t n, int64_t in_pitch,
                      int64_t out_pitch, bool add_to, float cutoff)
{
    auto vzero = v_zero_f32x8();
    auto vone = v_set1_f32x8(1.0f);
    auto vcut = v_set1_f32x8(cutoff);
    tiled_unary_simd(
        in, out, m, n, in_pitch, out_pitch, add_to,
        [vzero, vone, vcut](auto x) {
            return v_select(v_cmpgt(x, vcut), vone, vzero);
        },
        [cutoff](float v) { return v > cutoff ? 1.0f : 0.0f; });
}

} // namespace nnops::kernel
