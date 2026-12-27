#pragma once
/// @file simd_softmax.hpp
/// @brief SIMD softmax / log-softmax kernels.
///
/// softmax_per_lane is the unified 3-pass kernel — max, then exp((x-max)/T) plus
/// its sum, then normalize — over D elements strided by `stride`, one
/// normalization group per lane. Every strided-axis case is this kernel and
/// differs only in the stride; `stride_y` lets the output walk its own pitch.
///
/// softmax_process_standard_row is structurally different: horizontal
/// v_reduce_max / v_reduce_sum over one contiguous row. HasMask fuses an
/// additive mask (softmax(x + mask)) without materializing x+mask, saving a full
/// buffer pass; `mask` is read only when HasMask is true, and y may alias x.
///
/// softmax_row_max and softmax_row_exp_sum are the per-tile steps of the tiled
/// (FlashAttention) online softmax: the caller keeps the running max/sum across
/// KV tiles and does the final normalization itself.
///
/// The row/lane kernels compute in f32 lanes for every float storage type and
/// narrow once on store.

#include "nnops/detail/simd/simd.hpp"
#include "simd_reduce_primitive.hpp"

#include <cmath>
#include <cfloat>

namespace nnops::kernel {

using namespace simd;

template <typename T>
inline void softmax_per_lane(const T* x, T* y, int64_t D, int64_t stride, bool log_softmax,
                             float inv_T, int64_t stride_y = -1)
{
    // The output may be laid out differently from the input; -1 keeps the input's.
    if (stride_y < 0) {
        stride_y = stride;
    }

    const auto v_inv_T = v_set1_f32x8(inv_T);

    auto v_max_vec = v_set1_f32x8(-std::numeric_limits<float>::infinity());
    for (int64_t k = 0; k < D; ++k) {
        v_max_vec = v_max(v_max_vec, v_load_f32(x + k * stride));
    }

    auto v_sum_vec = v_zero_f32x8();
    auto v_neg_max = v_neg(v_max_vec);
    for (int64_t k = 0; k < D; ++k) {
        auto v = v_add(v_load_f32(x + k * stride), v_neg_max);
        if (inv_T != 1.0f) {
            v = v_mul(v, v_inv_T);
        }
        v = v_exp(v);
        if (!log_softmax) {
            v_store_f32(y + k * stride_y, v);
        }
        v_sum_vec = v_add(v_sum_vec, v);
    }

    if (log_softmax) {
        auto v_bias = v_sub(v_neg(v_mul(v_max_vec, v_inv_T)), v_log(v_sum_vec));
        for (int64_t k = 0; k < D; ++k) {
            v_store_f32(y + k * stride_y,
                        v_add(v_mul(v_load_f32(x + k * stride), v_inv_T), v_bias));
        }
    } else {
        auto v_inv = v_div(v_set1_f32x8(1.0f), v_sum_vec);
        for (int64_t k = 0; k < D; ++k) {
            v_store_f32(y + k * stride_y, v_mul(v_load_f32(y + k * stride_y), v_inv));
        }
    }
}

/// The softmax exponent floor. exp(-80) is 1.8e-35 — a normal number — while
/// anything below about -87 lands in the denormal range, where x86 runs
/// 30-100x slower unless the caller enabled flush-to-zero. A masked lane
/// (attention's -100 bias is the common one) otherwise poisons the whole row's
/// exp, sum and P-V GEMM with denormals. Clamping the exponent keeps the
/// error below 1e-35 of a sum that is at least 1, which is what FTZ would do.
constexpr float kSoftmaxExpFloor = -80.0f;

template <typename T, bool HasMask> inline auto softmax_xm(const T* x, const T* mask, int64_t i)
{
    if constexpr (HasMask) {
        return v_add(v_load_f32(x + i), v_load_f32(mask + i));
    } else {
        return v_load_f32(x + i);
    }
}

template <typename T, bool HasMask>
inline float softmax_xm_scalar(const T* x, const T* mask, int64_t i)
{
    if constexpr (HasMask) {
        return s_load(&x[i]) + s_load(&mask[i]);
    } else {
        return s_load(&x[i]);
    }
}

/// One extra additive term in the softmax denominator — the attention sink. It
/// behaves like a key whose logit is @p sink and whose value is zero: the
/// weights still sum to one, that key simply contributes nothing to the output.
/// A -inf sink is the no-sink case (exp(-inf - max) == 0).
template <typename T, bool HasMask>
inline void softmax_process_standard_row_impl(const T* x, const T* mask, T* y, int64_t D,
                                              bool log_softmax, float inv_T,
                                              float sink = -std::numeric_limits<float>::infinity())
{
    constexpr int L = 8;
    int64_t i = 0;

    float max_val = -std::numeric_limits<float>::infinity();
    {
        auto v_max_val = v_set1_f32x8(max_val);
        for (; i + L <= D; i += L) {
            v_max_val = v_max(v_max_val, softmax_xm<T, HasMask>(x, mask, i));
        }
        max_val = v_reduce_max(v_max_val);
    }
    for (; i < D; ++i) {
        float xv = softmax_xm_scalar<T, HasMask>(x, mask, i);
        if (xv > max_val) {
            max_val = xv;
        }
    }
    if (sink > max_val) {
        max_val = sink;   // keep exp(sink - max) <= 1
    }

    const float neg_max = -max_val;

    float sum_exp = 0.0f;
    i = 0;
    const bool store_exp = !log_softmax;

    {
        auto v_sum = v_zero_f32x8();
        auto v_neg_max = v_set1_f32x8(neg_max);
        auto v_inv_T = v_set1_f32x8(inv_T);
        auto v_floor = v_set1_f32x8(kSoftmaxExpFloor);
        for (; i + L <= D; i += L) {
            auto v = v_add(softmax_xm<T, HasMask>(x, mask, i), v_neg_max);
            if (inv_T != 1.0f) {
                v = v_mul(v, v_inv_T);
            }
            v = v_exp(v_max(v, v_floor));
            if (store_exp) {
                v_store_f32(y + i, v);
            }
            v_sum = v_add(v_sum, v);
        }
        sum_exp = v_reduce_sum(v_sum);
    }
    for (; i < D; ++i) {
        float t = (softmax_xm_scalar<T, HasMask>(x, mask, i) - max_val) * inv_T;
        if (t < kSoftmaxExpFloor) {
            t = kSoftmaxExpFloor;
        }
        const float val = std::exp(t);
        if (store_exp) {
            s_store(&y[i], val);
        }
        sum_exp += val;
    }
    if (sink > -std::numeric_limits<float>::infinity()) {
        sum_exp += std::exp(sink - max_val);
    }

    i = 0;
    if (log_softmax) {
        const float bias = neg_max * inv_T - std::log(sum_exp);
        auto v_bias = v_set1_f32x8(bias);
        if (inv_T != 1.0f) {
            auto v_inv_T = v_set1_f32x8(inv_T);
            for (; i + L <= D; i += L) {
                v_store_f32(y + i, v_add(v_mul(softmax_xm<T, HasMask>(x, mask, i), v_inv_T), v_bias));
            }
            for (; i < D; ++i) {
                s_store(&y[i], softmax_xm_scalar<T, HasMask>(x, mask, i) * inv_T + bias);
            }
        } else {
            for (; i + L <= D; i += L) {
                v_store_f32(y + i, v_add(softmax_xm<T, HasMask>(x, mask, i), v_bias));
            }
            for (; i < D; ++i) {
                s_store(&y[i], softmax_xm_scalar<T, HasMask>(x, mask, i) + bias);
            }
        }
    } else {
        auto v_inv = v_set1_f32x8(1.0f / sum_exp);
        for (; i + L <= D; i += L) {
            v_store_f32(y + i, v_mul(v_load_f32(y + i), v_inv));
        }
        for (; i < D; ++i) {
            s_store(&y[i], s_load(&y[i]) / sum_exp);
        }
    }
}

template <typename T>
inline void softmax_process_standard_row(const T* x, T* y, int64_t D, bool log_softmax,
                                         float inv_T = 1.0f,
                                         float sink = -std::numeric_limits<float>::infinity())
{
    softmax_process_standard_row_impl<T, false>(x, nullptr, y, D, log_softmax, inv_T, sink);
}

template <typename T>
inline void mask_softmax_process_standard_row(const T* x, const T* mask, T* y, int64_t D,
                                              bool log_softmax, float inv_T = 1.0f,
                                              float sink = -std::numeric_limits<float>::infinity())
{
    softmax_process_standard_row_impl<T, true>(x, mask, y, D, log_softmax, inv_T, sink);
}

template <typename T> inline float softmax_row_max(const T* x, int64_t n)
{
    return row_reduce<T, ReduceMax>(x, n);
}

/// y[i] = exp((x[i] - ref_max) * inv_T); returns sum(y).
template <typename T>
inline float softmax_row_exp_sum(const T* x, T* y, int64_t n, float ref_max, float inv_T)
{
    constexpr int L = 8;
    int64_t i = 0;
    float sum = 0.0f;
    {
        auto v_sum = v_zero_f32x8();
        auto v_neg_ref = v_set1_f32x8(-ref_max);
        auto v_inv_T = v_set1_f32x8(inv_T);
        auto v_floor = v_set1_f32x8(kSoftmaxExpFloor);
        for (; i + L <= n; i += L) {
            auto v = v_add(v_load_f32(x + i), v_neg_ref);
            if (inv_T != 1.0f) {
                v = v_mul(v, v_inv_T);
            }
            v = v_exp(v_max(v, v_floor));
            v_store_f32(y + i, v);
            v_sum = v_add(v_sum, v);
        }
        sum = v_reduce_sum(v_sum);
    }
    for (; i < n; ++i) {
        float t = (s_load(&x[i]) - ref_max) * inv_T;
        if (t < kSoftmaxExpFloor) {
            t = kSoftmaxExpFloor;
        }
        const float val = std::exp(t);
        s_store(&y[i], val);
        sum += val;
    }
    return sum;
}

/// y[t] = round(levels · exp((x[t] − ref)·inv_T) · fold[t]), written as bytes,
/// and returns the row's denominator. One pass over the row: the int8 P·V
/// path's exp step, which would otherwise materialize the fp probabilities only
/// to read them back for quantization. @p fold folds a per-key factor (the KV
/// cache's V scale) into the same multiply and may be null.
///
/// The denominator follows the operand. With a fold, the per-key factor is
/// undone again on the product's way out, so the exact Σe is what normalizes
/// it. Without one, the bytes *are* the weights: a weight whose code rounds to
/// zero contributes nothing to the numerator, and dividing by the exact Σe
/// would count that lost share as a zero contribution — a systematic bias
/// toward smaller outputs, which is what a peaked softmax over a long tail
/// produces. The sum returned is then Σ code/levels, the same weights the
/// product applies.
///
/// The bytes may be written over the row they come from: the store of lane
/// block i lands in bytes [L·i, L·i+L) and the loads of later blocks reach
/// L·i·sizeof(T) and beyond, so the head of a row is always consumed memory by
/// the time its bytes overwrite it.
template <typename T>
inline float softmax_row_exp_quant(const T* x, uint8_t* y, int64_t n, float ref, float inv_T,
                                   float levels, const float* fold)
{
    constexpr int64_t L = simd_default_lane_f32;
    int64_t i = 0;
    v_f32x8 v_sum = v_set1_f32x8(0.0f);
    const v_f32x8 v_neg_ref = v_set1_f32x8(-ref);
    const v_f32x8 v_inv_T = v_set1_f32x8(inv_T);
    const v_f32x8 v_levels = v_set1_f32x8(levels);
    const v_f32x8 v_inv_levels = v_set1_f32x8(1.0f / levels);
    for (; i + L <= n; i += L) {
        v_f32x8 e = v_exp(v_mul(v_add(v_load_f32(x + i), v_neg_ref), v_inv_T));
        if (fold != nullptr) {
            v_sum = v_add(v_sum, e);
            e = v_mul(e, v_load(fold + i));
            v_store_f32_to_u8(v_mul(e, v_levels), y + i);
        } else {
            const v_f32x8 q = v_round_even(v_mul(e, v_levels));
            v_sum = v_add(v_sum, v_mul(q, v_inv_levels));
            v_store_f32_to_u8(q, y + i);
        }
    }
    float sum = v_reduce_sum(v_sum);
    for (; i < n; ++i) {
        const float e = std::exp((s_load(&x[i]) - ref) * inv_T);
        float q;
        if (fold != nullptr) {
            sum += e;
            q = e * fold[i] * levels;
        } else {
            q = std::nearbyintf(e * levels);
            sum += q * (1.0f / levels);
        }
        y[i] = static_cast<uint8_t>(q < 0.0f ? 0.0f : (q > 255.0f ? 255.0f : q));
    }
    return sum;
}

} // namespace nnops::kernel
