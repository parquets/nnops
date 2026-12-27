#pragma once
/// @file simd_reduce.hpp
/// @brief SIMD kernels for the Reduce operator.
///
/// Two dispatch paths:
///   1. Contiguous: multi-accumulator unrolling per row, delegated to row_reduce.
///   2. Inner-contiguous: SIMD across the inner (non-reduced) axes.
///
/// The vector paths compute in f32 lanes for every float storage type and
/// narrow once on store, so f16 reductions get f32 accumulation.
///
/// The post-reduction step (Mean divide, L2 sqrt, LogSum log, then the `coeff`
/// multiplier) is factored into reduce_finalize_scalar / reduce_finalize_vec so
/// the contiguous, inner-contiguous and odometer paths apply the same rule.

#include "nnops/detail/simd/simd.hpp"
#include "nnops/ops/reduce.hpp"
#include "simd_reduce_primitive.hpp"

#include <cfloat>
#include <cmath>

namespace nnops::kernel {

using namespace simd;

/// Post-reduction finalize for a scalar result (used by the scalar tails and
/// the general multi-axis path).
inline float reduce_finalize_scalar(float acc, ReduceType type, float inv_count, float coeff)
{
    switch (type) {
    case ReduceType::Mean:
        acc *= inv_count;
        break;
    case ReduceType::L2:
        acc = std::sqrt(acc);
        break;
    case ReduceType::LogSum:
        acc = std::log(acc);
        break;
    default:
        break;
    }
    if (coeff != 1.0f) {
        acc *= coeff;
    }
    return acc;
}

/// The vector twin of reduce_finalize_scalar; LogSumExp is finalized in the
/// kernel itself and falls through unchanged here.
template <typename V>
inline V reduce_finalize_vec(V acc, ReduceType type, float inv_count, float coeff)
{
    switch (type) {
    case ReduceType::Mean:
        acc = v_mul(acc, v_set1_f32x8(inv_count));
        break;
    case ReduceType::L2:
        acc = v_sqrt(acc);
        break;
    case ReduceType::LogSum:
        acc = v_log(acc);
        break;
    default:
        break;
    }
    if (coeff != 1.0f) {
        acc = v_mul(acc, v_set1_f32x8(coeff));
    }
    return acc;
}

/// ln(sum exp(x)) over one contiguous row, max-shifted; `coeff` is applied to
/// the final value. Non-finite maxima pass through (-inf stays -inf, +inf
/// stays +inf, NaN stays NaN) instead of producing NaN from inf - inf.
template <typename T>
inline float row_logsumexp(const T* x, int64_t n, float coeff)
{
    const float maxv = row_reduce<T, ReduceMax>(x, n);
    float result;
    if (!std::isfinite(maxv)) {
        result = maxv;
    } else {
        constexpr int L = 8;
        const auto vmax = v_set1_f32x8(maxv);
        int64_t i = 0;
        auto a0 = v_zero_f32x8();
        auto a1 = v_zero_f32x8();
        for (; i + 2 * L <= n; i += 2 * L) {
            a0 = v_add(a0, v_exp(v_sub(v_load_f32(x + i), vmax)));
            a1 = v_add(a1, v_exp(v_sub(v_load_f32(x + i + L), vmax)));
        }
        auto acc = v_add(a0, a1);
        for (; i + L <= n; i += L) {
            acc = v_add(acc, v_exp(v_sub(v_load_f32(x + i), vmax)));
        }
        float sum = v_reduce_sum(acc);
        for (; i < n; ++i) {
            sum += std::exp(s_load(&x[i]) - maxv);
        }
        result = maxv + std::log(sum);
    }
    return (coeff != 1.0f) ? result * coeff : result;
}

/// Contiguous: one row's reduction through the shared row_reduce primitive.
template <typename T>
inline void reduce_process_contiguous_row(const T* x_row, float* out_scalar, int64_t norm_size,
                                          ReduceType type, float coeff = 1.0f)
{
    if (type == ReduceType::LogSumExp) {
        *out_scalar = row_logsumexp<T>(x_row, norm_size, coeff);
        return;
    }

    float acc = 0.0f;
    switch (type) {
    case ReduceType::Sum:
    case ReduceType::Mean:
    case ReduceType::LogSum:
        acc = row_reduce<T, ReduceAdd>(x_row, norm_size);
        break;
    case ReduceType::Max:
        acc = row_reduce<T, ReduceMax>(x_row, norm_size);
        break;
    case ReduceType::Min:
        acc = row_reduce<T, ReduceMin>(x_row, norm_size);
        break;
    case ReduceType::Prod:
        acc = row_reduce<T, ReduceProd>(x_row, norm_size);
        break;
    case ReduceType::L1:
        acc = row_reduce<T, ReduceL1>(x_row, norm_size);
        break;
    case ReduceType::SumSq:
    case ReduceType::L2:
        acc = row_reduce<T, ReduceSumSq>(x_row, norm_size);
        break;
    case ReduceType::LogSumExp:
        break;  // handled above
    }
    const float inv_count = 1.0f / static_cast<float>(norm_size);
    *out_scalar = reduce_finalize_scalar(acc, type, inv_count, coeff);
}

/// Inner-contiguous: SIMD across the inner axis, L inner elements per block.
/// LogSumExp is rare and has no select to guard a -inf max, so it takes a
/// per-lane scalar loop; the other new types vectorize directly.
template <typename T>
inline void reduce_process_inner_contiguous_block(const T* x_base, T* y_base, int64_t inner_start,
                                                  int64_t inner_end, int64_t reduce_size,
                                                  int64_t axis_stride, ReduceType type,
                                                  float inv_reduce, float coeff = 1.0f)
{
    constexpr int L = 8;
    int64_t inner = inner_start;
    const bool scale_coeff = (coeff != 1.0f);

    switch (type) {
    case ReduceType::Sum:
    case ReduceType::Mean:
    case ReduceType::LogSum: {
        for (; inner + L <= inner_end; inner += L) {
            auto v_sum0 = v_zero_f32x8();
            auto v_sum1 = v_zero_f32x8();
            auto v_sum2 = v_zero_f32x8();
            auto v_sum3 = v_zero_f32x8();

            int64_t k = 0;
            for (; k + 4 <= reduce_size; k += 4) {
                v_sum0 = v_add(v_sum0, v_load_f32(x_base + (k + 0) * axis_stride + inner));
                v_sum1 = v_add(v_sum1, v_load_f32(x_base + (k + 1) * axis_stride + inner));
                v_sum2 = v_add(v_sum2, v_load_f32(x_base + (k + 2) * axis_stride + inner));
                v_sum3 = v_add(v_sum3, v_load_f32(x_base + (k + 3) * axis_stride + inner));
            }
            auto v_sum = v_add(v_add(v_sum0, v_sum1), v_add(v_sum2, v_sum3));

            auto v_sum4 = v_zero_f32x8();
            auto v_sum5 = v_zero_f32x8();
            for (; k + 2 <= reduce_size; k += 2) {
                v_sum4 = v_add(v_sum4, v_load_f32(x_base + (k + 0) * axis_stride + inner));
                v_sum5 = v_add(v_sum5, v_load_f32(x_base + (k + 1) * axis_stride + inner));
            }
            v_sum = v_add(v_sum, v_add(v_sum4, v_sum5));

            for (; k < reduce_size; ++k) {
                v_sum = v_add(v_sum, v_load_f32(x_base + k * axis_stride + inner));
            }

            v_sum = reduce_finalize_vec(v_sum, type, inv_reduce, coeff);
            v_store_f32(y_base + inner, v_sum);
        }
        break;
    }

    case ReduceType::Max: {
        for (; inner + L <= inner_end; inner += L) {
            auto v_best0 = v_set1_f32x8(-std::numeric_limits<float>::infinity());
            auto v_best1 = v_set1_f32x8(-std::numeric_limits<float>::infinity());

            int64_t k = 0;
            for (; k + 2 <= reduce_size; k += 2) {
                v_best0 = v_max(v_best0, v_load_f32(x_base + (k + 0) * axis_stride + inner));
                v_best1 = v_max(v_best1, v_load_f32(x_base + (k + 1) * axis_stride + inner));
            }
            auto v_best = v_max(v_best0, v_best1);

            for (; k < reduce_size; ++k) {
                v_best = v_max(v_best, v_load_f32(x_base + k * axis_stride + inner));
            }

            v_best = reduce_finalize_vec(v_best, type, inv_reduce, coeff);
            v_store_f32(y_base + inner, v_best);
        }
        break;
    }

    case ReduceType::Min: {
        for (; inner + L <= inner_end; inner += L) {
            auto v_best0 = v_set1_f32x8(std::numeric_limits<float>::infinity());
            auto v_best1 = v_set1_f32x8(std::numeric_limits<float>::infinity());

            int64_t k = 0;
            for (; k + 2 <= reduce_size; k += 2) {
                v_best0 = v_min(v_best0, v_load_f32(x_base + (k + 0) * axis_stride + inner));
                v_best1 = v_min(v_best1, v_load_f32(x_base + (k + 1) * axis_stride + inner));
            }
            auto v_best = v_min(v_best0, v_best1);

            for (; k < reduce_size; ++k) {
                v_best = v_min(v_best, v_load_f32(x_base + k * axis_stride + inner));
            }

            v_best = reduce_finalize_vec(v_best, type, inv_reduce, coeff);
            v_store_f32(y_base + inner, v_best);
        }
        break;
    }

    case ReduceType::Prod: {
        const auto v_one = v_set1_f32x8(1.0f);
        for (; inner + L <= inner_end; inner += L) {
            auto v_acc0 = v_one;
            auto v_acc1 = v_one;
            int64_t k = 0;
            for (; k + 2 <= reduce_size; k += 2) {
                v_acc0 = v_mul(v_acc0, v_load_f32(x_base + (k + 0) * axis_stride + inner));
                v_acc1 = v_mul(v_acc1, v_load_f32(x_base + (k + 1) * axis_stride + inner));
            }
            auto v_acc = v_mul(v_acc0, v_acc1);
            for (; k < reduce_size; ++k) {
                v_acc = v_mul(v_acc, v_load_f32(x_base + k * axis_stride + inner));
            }
            v_acc = reduce_finalize_vec(v_acc, type, inv_reduce, coeff);
            v_store_f32(y_base + inner, v_acc);
        }
        break;
    }

    case ReduceType::L1: {
        for (; inner + L <= inner_end; inner += L) {
            auto v_acc0 = v_zero_f32x8();
            auto v_acc1 = v_zero_f32x8();
            int64_t k = 0;
            for (; k + 2 <= reduce_size; k += 2) {
                v_acc0 = v_add(v_acc0, v_abs(v_load_f32(x_base + (k + 0) * axis_stride + inner)));
                v_acc1 = v_add(v_acc1, v_abs(v_load_f32(x_base + (k + 1) * axis_stride + inner)));
            }
            auto v_acc = v_add(v_acc0, v_acc1);
            for (; k < reduce_size; ++k) {
                v_acc = v_add(v_acc, v_abs(v_load_f32(x_base + k * axis_stride + inner)));
            }
            v_acc = reduce_finalize_vec(v_acc, type, inv_reduce, coeff);
            v_store_f32(y_base + inner, v_acc);
        }
        break;
    }

    case ReduceType::SumSq:
    case ReduceType::L2: {
        for (; inner + L <= inner_end; inner += L) {
            auto v_acc0 = v_zero_f32x8();
            auto v_acc1 = v_zero_f32x8();
            int64_t k = 0;
            for (; k + 2 <= reduce_size; k += 2) {
                auto x0 = v_load_f32(x_base + (k + 0) * axis_stride + inner);
                auto x1 = v_load_f32(x_base + (k + 1) * axis_stride + inner);
                v_acc0 = v_fmadd(x0, x0, v_acc0);
                v_acc1 = v_fmadd(x1, x1, v_acc1);
            }
            auto v_acc = v_add(v_acc0, v_acc1);
            for (; k < reduce_size; ++k) {
                auto xv = v_load_f32(x_base + k * axis_stride + inner);
                v_acc = v_fmadd(xv, xv, v_acc);
            }
            v_acc = reduce_finalize_vec(v_acc, type, inv_reduce, coeff);
            v_store_f32(y_base + inner, v_acc);
        }
        break;
    }

    case ReduceType::LogSumExp: {
        for (; inner < inner_end; ++inner) {
            const T* base = x_base + inner;
            float m = -std::numeric_limits<float>::infinity();
            for (int64_t k = 0; k < reduce_size; ++k) {
                const float xv = s_load(&base[k * axis_stride]);
                if (xv > m) {
                    m = xv;
                }
            }
            float r;
            if (!std::isfinite(m)) {
                r = m;
            } else {
                float s = 0.0f;
                for (int64_t k = 0; k < reduce_size; ++k) {
                    s += std::exp(s_load(&base[k * axis_stride]) - m);
                }
                r = m + std::log(s);
            }
            if (scale_coeff) {
                r *= coeff;
            }
            s_store(&y_base[inner], r);
        }
        break;
    }
    }
}

} // namespace nnops::kernel
