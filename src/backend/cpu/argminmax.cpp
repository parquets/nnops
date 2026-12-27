/// @file argminmax.cpp
/// @brief SIMD-optimized CPU implementation of ArgMax / ArgMin.
///
/// The axis is reduced in two passes: an 8-lane max/min over the contiguous run
/// (four accumulators, NaN never winning), then a scan for the first element
/// that holds it. The index scan is what keeps ties and NaN behaviour identical
/// to the element-at-a-time form; the reduction itself is what makes a long
/// axis cheap — a [1, 150k] arg-max used to be a 150k-step dependency chain on
/// one core.
///
/// The walk is described by strides alone — an outer group, the axis, an inner
/// group — so the layout never enters the loop: a padded row, an NHWC view and
/// a dense tensor all reduce to the same two groups.

#include "nnops/ops/argminmax.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "nnops/detail/axis_walk.hpp"
#include "common/dtype_dispatch.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
#include <immintrin.h>
#endif

namespace nnops::backend::cpu {

using namespace nnops::simd;
using nnops::simd::s_load;
using detail::AxisWalk;
using detail::axis_group_offset;

namespace {

/// First index in [0, n) whose value equals @p best. Vectorizes the equality
/// test over contiguous lanes; NaN never compares equal, so an all-NaN row
/// falls through to the scalar default of index 0.
template <typename T>
inline int64_t find_first_equal(const T* row, int64_t n, float best)
{
    int64_t j = 0;
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
    const __m256 bv = _mm256_set1_ps(best);
    for (; j + 8 <= n; j += 8) {
        const v_f32x8 v = v_load_f32(row + j);
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(v.val, bv, _CMP_EQ_OQ));
        if (mask != 0) {
            unsigned m = static_cast<unsigned>(mask);
            int lane = 0;
            while ((m & 1u) == 0u) {
                m >>= 1;
                ++lane;
            }
            return j + lane;
        }
    }
#endif
    for (; j < n; ++j) {
        if (s_load(row + j) == best) {
            return j;
        }
    }
    return 0;
}

} // anonymous namespace

template <typename T, bool IsMax>
void argminmax_impl(const ArgMinMaxAttributes& attrs, TensorView& output,
                    std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& in = inputs[0];
    const int64_t rank = in.rank();
    const int64_t ax = (attrs.axis < 0) ? attrs.axis + rank : attrs.axis;
    const AxisWalk w = detail::make_axis_walk(in, output, ax, attrs.keepdims);

    if (w.axis_dim == 0 || w.outer == 0 || w.inner == 0) {
        return;
    }

    const auto* i_ptr = in.ptr<T>();
    auto* o_ptr = output.ptr<int64_t>();

    // One task per (outer, inner) position: an arg-max over the channel axis of
    // a feature map has inner == 1 and one position per pixel, which used to run
    // on a single thread.
    ctx.cpu.run_with_work(in.numel(), kMinParallelElemsPerThread, 0,
                          w.outer * w.inner, [&](int64_t t) {
        const int64_t outer = t / w.inner;
        const int64_t inner = t % w.inner;
        const int64_t base = axis_group_offset(outer, w.pre) + axis_group_offset(inner, w.post);
        const T* row = i_ptr + base;

        int64_t best_idx = 0;
        if (w.axis_stride == 1) {
            // A NaN at index 0 wins by default in the scalar order (nothing
            // compares greater/less than NaN), and every later NaN is skipped.
            // Short-circuit that first case so the vector reduction below can
            // treat every NaN as absent.
            if (std::isnan(s_load(row))) {
                o_ptr[axis_group_offset(outer, w.out_pre) +
                      axis_group_offset(inner, w.out_post)] = 0;
                return;
            }

            // v_max(x, acc) / v_min(x, acc) keep the accumulatee when the
            // element is NaN, so a NaN never wins — the same rule the scalar
            // compare applies.
            constexpr int L = 8;
            const int64_t n = w.axis_dim;
            int64_t k = 0;
            if (n >= 4 * L) {
                const float inf = std::numeric_limits<float>::infinity();
                v_f32x8 a0 = v_set1_f32x8(IsMax ? -inf : inf);
                v_f32x8 a1 = a0, a2 = a0, a3 = a0;
                for (; k + 4 * L <= n; k += 4 * L) {
                    a0 = IsMax ? v_max(v_load_f32(row + k), a0)
                               : v_min(v_load_f32(row + k), a0);
                    a1 = IsMax ? v_max(v_load_f32(row + k + L), a1)
                               : v_min(v_load_f32(row + k + L), a1);
                    a2 = IsMax ? v_max(v_load_f32(row + k + 2 * L), a2)
                               : v_min(v_load_f32(row + k + 2 * L), a2);
                    a3 = IsMax ? v_max(v_load_f32(row + k + 3 * L), a3)
                               : v_min(v_load_f32(row + k + 3 * L), a3);
                }
                a0 = IsMax ? v_max(v_max(a0, a1), v_max(a2, a3))
                           : v_min(v_min(a0, a1), v_min(a2, a3));
                for (; k + L <= n; k += L) {
                    a0 = IsMax ? v_max(v_load_f32(row + k), a0)
                               : v_min(v_load_f32(row + k), a0);
                }
                float best = IsMax ? v_reduce_max(a0) : v_reduce_min(a0);
                // Remainder lanes the vector walk did not cover.
                for (; k < n; ++k) {
                    const float val = s_load(row + k);
                    if (IsMax ? (val > best) : (val < best)) {
                        best = val;
                    }
                }
                best_idx = find_first_equal(row, n, best);
            } else {
                float best_val = s_load(row);
                for (int64_t j = 1; j < n; ++j) {
                    const float val = s_load(row + j);
                    if (IsMax ? (val > best_val) : (val < best_val)) {
                        best_val = val;
                        best_idx = j;
                    }
                }
            }
        } else {
            float best_val = s_load(row);
            for (int64_t k = 1; k < w.axis_dim; ++k) {
                const float val = s_load(row + k * w.axis_stride);
                if (IsMax ? (val > best_val) : (val < best_val)) {
                    best_val = val;
                    best_idx = k;
                }
            }
        }

        o_ptr[axis_group_offset(outer, w.out_pre) + axis_group_offset(inner, w.out_post)] =
            best_idx;
    });
}

Status argmax_cpu(const ArgMinMaxAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    if (!dispatch_f32_f16(inputs[0].data_type(), "argmax_cpu", [&](auto tag) {
            using T = typename decltype(tag)::type;
            if (attrs.type == ArgMinMaxType::Max) {
                argminmax_impl<T, true>(attrs, output, inputs, ctx);
            } else {
                argminmax_impl<T, false>(attrs, output, inputs, ctx);
            }
        })) {
        return Status::unsupported;
    }
    return Status::ok;
}

Status argmin_cpu(const ArgMinMaxAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    ArgMinMaxAttributes a = attrs;
    a.type = ArgMinMaxType::Min;
    return argmax_cpu(a, output, inputs, ctx);
}

} // namespace nnops::backend::cpu
