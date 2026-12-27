#pragma once
/// @file simd_reduce_primitive.hpp
/// @brief Shared "reduce a contiguous row to a scalar" primitives.
///
/// Reduce, Softmax and Norm share this pattern: 4-wide ILP → 2-wide → 1-wide
/// SIMD → scalar tail, plus horizontal max/min/sum. This header is its single
/// source of truth.
///
///   - ReduceAdd / ReduceMax / ReduceMin: tag types carrying a reduction's
///     identity, vector combine, horizontal reduction and scalar combine. The
///     vector members are templates, so one tag serves both v_f32x8 and v_f16x8.
///   - row_reduce<T, Op>: generic multi-accumulator reduce to scalar. The
///     accumulate order is fixed, so sum results are bit-identical for all users.
///   - row_reduce_sum_sq<T>: fused sum + sum-of-squares reduce; returns floats
///     regardless of T (fp16 values are promoted).
///
/// The vector paths compute in f32 lanes for every float storage type, so f16
/// reductions accumulate in f32 without a per-op convert round trip.

#include "nnops/detail/simd/simd.hpp"

#include <cmath>
#include <limits>
#include <utility>

namespace nnops::kernel {

using namespace simd;

// ============================================================
// Reduction op tags
// ============================================================

struct ReduceAdd {
    template <typename P> static auto vec_identity(const P* p) { return v_zero(p); }
    template <typename V> static V combine(V a, V b) { return v_add(a, b); }
    template <typename V> static float horizontal(V v) { return v_reduce_sum(v); }
    static float scalar_identity() { return 0.0f; }
    static float combine_scalar(float a, float b) { return a + b; }
};

struct ReduceMax {
    template <typename P> static auto vec_identity(const P* p)
    {
        return v_set1(p, -std::numeric_limits<float>::infinity());
    }
    template <typename V> static V combine(V a, V b) { return v_max(a, b); }
    template <typename V> static float horizontal(V v) { return v_reduce_max(v); }
    static float scalar_identity() { return -std::numeric_limits<float>::infinity(); }
    static float combine_scalar(float a, float b) { return a > b ? a : b; }
};

struct ReduceMin {
    template <typename P> static auto vec_identity(const P* p)
    {
        return v_set1(p, std::numeric_limits<float>::infinity());
    }
    template <typename V> static V combine(V a, V b) { return v_min(a, b); }
    template <typename V> static float horizontal(V v) { return v_reduce_min(v); }
    static float scalar_identity() { return std::numeric_limits<float>::infinity(); }
    static float combine_scalar(float a, float b) { return a < b ? a : b; }
};

/// Lane product for the horizontal step of ReduceProd; the abstraction has no
/// vector reduce-product, so the eight lanes are multiplied in scalar code.
inline float v_reduce_prod(const v_f32x8& v)
{
    float lanes[8];
    v_store(lanes, v);
    float p = 1.0f;
    for (int i = 0; i < 8; ++i) {
        p *= lanes[i];
    }
    return p;
}

inline float v_reduce_prod(const v_f16x8& v)
{
    half lanes[8];
    v_store(lanes, v);
    float p = 1.0f;
    for (int i = 0; i < 8; ++i) {
        p *= s_load(&lanes[i]);
    }
    return p;
}

struct ReduceProd {
    template <typename P> static auto vec_identity(const P* p) { return v_set1(p, 1.0f); }
    template <typename V> static V combine(V a, V b) { return v_mul(a, b); }
    template <typename V> static float horizontal(V v) { return v_reduce_prod(v); }
    static float scalar_identity() { return 1.0f; }
    static float combine_scalar(float a, float b) { return a * b; }
};

struct ReduceSumSq {
    template <typename P> static auto vec_identity(const P* p) { return v_zero(p); }
    template <typename V> static V combine(V a, V b) { return v_fmadd(b, b, a); }
    template <typename V> static float horizontal(V v) { return v_reduce_sum(v); }
    static float scalar_identity() { return 0.0f; }
    static float combine_scalar(float a, float b) { return a + b * b; }
};

struct ReduceL1 {
    template <typename P> static auto vec_identity(const P* p) { return v_zero(p); }
    template <typename V> static V combine(V a, V b) { return v_add(a, v_abs(b)); }
    template <typename V> static float horizontal(V v) { return v_reduce_sum(v); }
    static float scalar_identity() { return 0.0f; }
    static float combine_scalar(float a, float b) { return a + std::fabs(b); }
};

// ============================================================
// Contiguous row reduction
// ============================================================

template <typename T, typename Op> inline float row_reduce(const T* x, int64_t n)
{
    // f32 lanes for every float storage type: f16 accumulation in f16 loses
    // precision and on x86 pays a convert round trip per vector op.
    constexpr int L = 8;
    int64_t i = 0;
    const float* tag = nullptr;

    auto a0 = Op::vec_identity(tag);
    auto a1 = Op::vec_identity(tag);
    auto a2 = Op::vec_identity(tag);
    auto a3 = Op::vec_identity(tag);
    for (; i + 4 * L <= n; i += 4 * L) {
        a0 = Op::combine(a0, v_load_f32(x + i));
        a1 = Op::combine(a1, v_load_f32(x + i + L));
        a2 = Op::combine(a2, v_load_f32(x + i + 2 * L));
        a3 = Op::combine(a3, v_load_f32(x + i + 3 * L));
    }
    auto acc = Op::combine(Op::combine(a0, a1), Op::combine(a2, a3));

    auto a4 = Op::vec_identity(tag);
    auto a5 = Op::vec_identity(tag);
    for (; i + 2 * L <= n; i += 2 * L) {
        a4 = Op::combine(a4, v_load_f32(x + i));
        a5 = Op::combine(a5, v_load_f32(x + i + L));
    }
    acc = Op::combine(acc, Op::combine(a4, a5));

    for (; i + L <= n; i += L) {
        acc = Op::combine(acc, v_load_f32(x + i));
    }
    float s = Op::horizontal(acc);

    for (; i < n; ++i) {
        s = Op::combine_scalar(s, s_load(&x[i]));
    }
    return s;
}

template <typename T> inline std::pair<float, float> row_reduce_sum_sq(const T* x, int64_t n)
{
    constexpr int L = 8;
    int64_t i = 0;
    float sum = 0.0f;
    float sum_sq = 0.0f;

    {
        auto v_sum0 = v_zero_f32x8();
        auto v_sum_sq0 = v_zero_f32x8();
        auto v_sum1 = v_zero_f32x8();
        auto v_sum_sq1 = v_zero_f32x8();
        auto v_sum2 = v_zero_f32x8();
        auto v_sum_sq2 = v_zero_f32x8();
        auto v_sum3 = v_zero_f32x8();
        auto v_sum_sq3 = v_zero_f32x8();

        for (; i + 4 * L <= n; i += 4 * L) {
            auto v0 = v_load_f32(x + i);
            auto v1 = v_load_f32(x + i + L);
            auto v2 = v_load_f32(x + i + 2 * L);
            auto v3 = v_load_f32(x + i + 3 * L);
            v_sum0 = v_add(v_sum0, v0);
            v_sum_sq0 = v_fmadd(v0, v0, v_sum_sq0);
            v_sum1 = v_add(v_sum1, v1);
            v_sum_sq1 = v_fmadd(v1, v1, v_sum_sq1);
            v_sum2 = v_add(v_sum2, v2);
            v_sum_sq2 = v_fmadd(v2, v2, v_sum_sq2);
            v_sum3 = v_add(v_sum3, v3);
            v_sum_sq3 = v_fmadd(v3, v3, v_sum_sq3);
        }
        auto v_sum = v_add(v_add(v_sum0, v_sum1), v_add(v_sum2, v_sum3));
        auto v_sum_sq = v_add(v_add(v_sum_sq0, v_sum_sq1), v_add(v_sum_sq2, v_sum_sq3));

        auto v_sum4 = v_zero_f32x8();
        auto v_sum_sq4 = v_zero_f32x8();
        auto v_sum5 = v_zero_f32x8();
        auto v_sum_sq5 = v_zero_f32x8();
        for (; i + 2 * L <= n; i += 2 * L) {
            auto v4 = v_load_f32(x + i);
            auto v5 = v_load_f32(x + i + L);
            v_sum4 = v_add(v_sum4, v4);
            v_sum_sq4 = v_fmadd(v4, v4, v_sum_sq4);
            v_sum5 = v_add(v_sum5, v5);
            v_sum_sq5 = v_fmadd(v5, v5, v_sum_sq5);
        }
        v_sum = v_add(v_sum, v_add(v_sum4, v_sum5));
        v_sum_sq = v_add(v_sum_sq, v_add(v_sum_sq4, v_sum_sq5));

        for (; i + L <= n; i += L) {
            auto v = v_load_f32(x + i);
            v_sum = v_add(v_sum, v);
            v_sum_sq = v_fmadd(v, v, v_sum_sq);
        }

        sum = v_reduce_sum(v_sum);
        sum_sq = v_reduce_sum(v_sum_sq);
    }

    for (; i < n; ++i) {
        float xv = s_load(&x[i]);
        sum += xv;
        sum_sq += xv * xv;
    }

    return {sum, sum_sq};
}

} // namespace nnops::kernel
