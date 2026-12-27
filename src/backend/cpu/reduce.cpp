/// @file reduce.cpp
/// @brief SIMD-optimized CPU implementation of the Reduce operator.
///
/// f32 and f16; dense and spatial layouts; one axis or many.
/// The reduction is driven by the logical axes; stride_elems() turns them into
/// physical offsets, so the same axis means the same thing in either layout.
///
/// A multi-axis set is split into maximal runs of adjacent axes that are dense
/// in memory (stride(d) == shape(d+1) * stride(d+1)); each run becomes one
/// (dim = product, stride = stride_elems(last axis)) pair, and a flat index k
/// over the run maps to base + k * stride.
///
/// Single-axis dispatch (unchanged), in order:
///   1. axis==rank-1            -> kernel::reduce_process_contiguous_row
///   2. inner-contiguous        -> kernel::reduce_process_inner_contiguous_block
///   3. general                 -> scalar strided walk over (outer x inner)
/// Spatial: axis==1 (C) is the contiguous case and runs one row reduction
/// per spatial position; every other axis walks the strided reduce axis.
///
/// Multi-axis dispatch:
///   1. one dense run + no kept dims trailing the run -> row kernel per outer
///      block
///   2. one dense run + a contiguous kept tail       -> inner block kernel per
///      (outer, lane chunk)
///   3. otherwise                                    -> an odometer over the
///      runs, vectorized across the last kept axis when it steps by one

#include "nnops/ops/reduce.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/core/parallel_for.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "simd_kernel/simd_reduce.hpp"
#include "simd_kernel/simd_reduce_primitive.hpp"
#include "common/index.hpp"
#include "common/dtype_dispatch.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <vector>

namespace nnops::backend::cpu {

using namespace nnops::simd;

namespace {

constexpr int64_t kLaneChunk = 256;

/// One reduced run: `dim` elements spaced `stride` apart.
struct ReduceRun {
    int64_t dim;
    int64_t stride;
};

/// Scalar strided reduction of one output element over `n` values spaced
/// `stride` apart, including the type's post-step and the coeff multiplier.
/// Shared by every scalar tail and the general single-axis walk.
template <typename T>
float reduce_scalar_strided(const T* base, int64_t stride, int64_t n, ReduceType type, float coeff)
{
    if (type == ReduceType::LogSumExp) {
        float m = -std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < n; ++k) {
            const float xv = s_load(&base[k * stride]);
            if (xv > m) {
                m = xv;
            }
        }
        float r;
        if (!std::isfinite(m)) {
            r = m;
        } else {
            float sum = 0.0f;
            for (int64_t k = 0; k < n; ++k) {
                sum += std::exp(s_load(&base[k * stride]) - m);
            }
            r = m + std::log(sum);
        }
        return (coeff != 1.0f) ? r * coeff : r;
    }

    float acc = 0.0f;
    switch (type) {
    case ReduceType::Sum:
    case ReduceType::Mean:
    case ReduceType::LogSum:
        acc = 0.0f;
        for (int64_t k = 0; k < n; ++k) {
            acc += s_load(&base[k * stride]);
        }
        break;
    case ReduceType::Prod:
        acc = 1.0f;
        for (int64_t k = 0; k < n; ++k) {
            acc *= s_load(&base[k * stride]);
        }
        break;
    case ReduceType::L1:
        acc = 0.0f;
        for (int64_t k = 0; k < n; ++k) {
            acc += std::fabs(s_load(&base[k * stride]));
        }
        break;
    case ReduceType::SumSq:
    case ReduceType::L2:
        acc = 0.0f;
        for (int64_t k = 0; k < n; ++k) {
            const float xv = s_load(&base[k * stride]);
            acc += xv * xv;
        }
        break;
    case ReduceType::Max:
        acc = -std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < n; ++k) {
            const float xv = s_load(&base[k * stride]);
            if (xv > acc) {
                acc = xv;
            }
        }
        break;
    case ReduceType::Min:
        acc = std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < n; ++k) {
            const float xv = s_load(&base[k * stride]);
            if (xv < acc) {
                acc = xv;
            }
        }
        break;
    case ReduceType::LogSumExp:
        break;  // handled above
    }
    const float inv_count = (n > 0) ? 1.0f / static_cast<float>(n) : 0.0f;
    return kernel::reduce_finalize_scalar(acc, type, inv_count, coeff);
}

/// Collapse the sorted axes into maximal dense runs.
int64_t build_reduced_runs(const TensorView& input, const int64_t* axes, int64_t n_axes,
                           ReduceRun* runs)
{
    int64_t n = 0;
    int64_t dim = input.shape(axes[0]);
    int64_t run_stride = input.stride_elems(axes[0]);
    for (int64_t i = 1; i < n_axes; ++i) {
        const int64_t d = axes[i];
        if (d == axes[i - 1] + 1 && run_stride == input.shape(d) * input.stride_elems(d)) {
            dim *= input.shape(d);
            run_stride = input.stride_elems(d);
            continue;
        }
        runs[n++] = {dim, run_stride};
        dim = input.shape(d);
        run_stride = input.stride_elems(d);
    }
    runs[n++] = {dim, run_stride};
    return n;
}

template <typename T>
void reduce_spatial(const ReduceAttributes& attrs, TensorView& output, const TensorView& input,
                         int64_t axis, const ComputeContext& ctx)
{
    const int64_t rank = input.rank();
    const int64_t rank_out = output.rank();
    const int64_t D = input.shape(axis);
    const int64_t axis_stride = input.stride_elems(axis);
    const bool keepdims = attrs.keepdims;

    int64_t num_positions = 1;
    for (int64_t d = 0; d < rank; ++d) {
        if (d != axis) {
            num_positions *= input.shape(d);
        }
    }

    const T* x_ptr = input.ptr<T>();
    T* y_ptr = output.ptr<T>();

    // A run with a unit stride is one contiguous row: C in a channel-last
    // tensor, the innermost axis in a dense one.
    if (axis_stride == 1) {
        const auto process_pos = [&](int64_t s) {
            const int64_t in_off = decompose_flat_offset(s, input, 0, rank - 1, axis);
            const int64_t out_off =
                decompose_flat_offset(s, output, 0, rank_out - 1, keepdims ? axis : -1);
            float result = 0.0f;
            kernel::reduce_process_contiguous_row<T>(x_ptr + in_off, &result, D, attrs.type,
                                                     attrs.coeff);
            s_store(&y_ptr[out_off], result);
        };
        ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                              num_positions, process_pos);
        return;
    }

    const auto process_pos = [&](int64_t s) {
        const int64_t in_off = decompose_flat_offset(s, input, 0, rank - 1, axis);
        const int64_t out_off =
            decompose_flat_offset(s, output, 0, rank_out - 1, keepdims ? axis : -1);
        const float result =
            reduce_scalar_strided(&x_ptr[in_off], axis_stride, D, attrs.type, attrs.coeff);
        s_store(&y_ptr[out_off], result);
    };
    ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                              num_positions, process_pos);
}

template <typename T>
void reduce_contiguous_simd(const ReduceAttributes& attrs, TensorView& output,
                            const TensorView& input, int64_t axis, const ComputeContext& ctx)
{
    const int64_t rank = input.rank();
    NNOPS_ASSERT(axis == rank - 1);

    const int64_t num_rows = [&]() {
        int64_t n = 1;
        for (int64_t d = 0; d < axis; ++d) {
            n *= input.shape(d);
        }
        return n;
    }();
    const int64_t norm_size = input.shape(axis);
    const int64_t row_stride = input.row_stride_elems();
    const int64_t rank_out = output.rank();

    const T* x_ptr = input.ptr<T>();
    T* y_ptr = output.ptr<T>();

    // Row r's result is logical element r of the output — flat only when the
    // output is compact, so the address comes from its own strides.
    auto process_row = [&](int64_t row) {
        float result = 0.0f;
        kernel::reduce_process_contiguous_row<T>(x_ptr + row * row_stride, &result, norm_size,
                                                 attrs.type, attrs.coeff);
        s_store(&y_ptr[decompose_flat_offset(row, output, 0, rank_out - 1)], result);
    };

    ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                          num_rows, process_row);
}

template <typename T>
void reduce_inner_contiguous_simd(const ReduceAttributes& attrs, TensorView& output,
                                  const TensorView& input, int64_t axis, int64_t num_outer,
                                  int64_t reduce_size, int64_t num_inner, const ComputeContext& ctx)
{
    const int64_t axis_stride = input.stride_elems(axis);
    const int64_t x_outer_stride = (axis > 0) ? input.stride_elems(axis - 1) : 0;

    const int64_t y_outer_stride = (axis > 0) ? output.stride_elems(axis - 1) : num_inner;

    const T* x_ptr = input.ptr<T>();
    T* y_ptr = output.ptr<T>();
    constexpr int L = simd_lane_for<T>;
    const float inv_reduce = 1.0f / static_cast<float>(reduce_size);

    auto process_outer = [&](int64_t outer) {
        const T* x_base = x_ptr + outer * x_outer_stride;
        T* y_base = y_ptr + outer * y_outer_stride;

        int64_t inner = 0;

        kernel::reduce_process_inner_contiguous_block<T>(x_base, y_base, 0, num_inner, reduce_size,
                                                         axis_stride, attrs.type, inv_reduce,
                                                         attrs.coeff);

        // Scalar tail past the SIMD body.
        for (inner = (num_inner / L) * L; inner < num_inner; ++inner) {
            const float result =
                reduce_scalar_strided(&x_base[inner], axis_stride, reduce_size, attrs.type,
                                      attrs.coeff);
            s_store(&y_base[inner], result);
        }
    };

    ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                          num_outer, process_outer);
}

template <typename T>
void reduce_general_scalar(const ReduceAttributes& attrs, TensorView& output,
                           const TensorView& input, int64_t axis, int64_t num_outer,
                           int64_t reduce_size, int64_t num_inner, const ComputeContext& ctx)
{
    const int64_t rank = input.rank();
    const int64_t rank_out = output.rank();

    const ScratchArray<int64_t> inner_offsets =
        build_offsets(ctx, input, axis + 1, rank - 1, num_inner);

    const int64_t y_inner_start = attrs.keepdims ? axis + 1 : axis;
    const ScratchArray<int64_t> y_inner_offsets =
        build_offsets(ctx, output, y_inner_start, rank_out - 1, num_inner);

    const int64_t x_outer_stride = (axis > 0) ? input.stride_elems(axis - 1) : 0;
    const int64_t y_outer_stride = (axis > 0) ? output.stride_elems(axis - 1) : 0;
    const int64_t axis_stride = input.stride_elems(axis);

    const T* x_ptr = input.ptr<T>();
    T* y_ptr = output.ptr<T>();

    auto process_outer = [&](int64_t outer) {
        const int64_t x_row_base = outer * x_outer_stride;
        const int64_t y_row_base = outer * y_outer_stride;

        for (int64_t inner = 0; inner < num_inner; ++inner) {
            const int64_t in_off = x_row_base + inner_offsets[static_cast<size_t>(inner)];
            const int64_t out_off = y_row_base + y_inner_offsets[static_cast<size_t>(inner)];

            const float result =
                reduce_scalar_strided(&x_ptr[in_off], axis_stride, reduce_size, attrs.type,
                                      attrs.coeff);
            s_store(&y_ptr[out_off], result);
        }
    };

    ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                          num_outer, process_outer);
}

/// One dense reduced run with no kept tail: one row reduction per outer block.
template <typename T>
void reduce_multi_fast_row(const ReduceAttributes& attrs, TensorView& output,
                           const TensorView& input, int64_t num_outer, int64_t outer_stride,
                           int64_t reduce_size, const ComputeContext& ctx)
{
    const int64_t rank_out = output.rank();
    const T* x_ptr = input.ptr<T>();
    T* y_ptr = output.ptr<T>();

    ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0, num_outer,
                          [&](int64_t outer) {
        const int64_t out_off = decompose_flat_offset(outer, output, 0, rank_out - 1);
        float result = 0.0f;
        kernel::reduce_process_contiguous_row<T>(x_ptr + outer * outer_stride, &result, reduce_size,
                                                 attrs.type, attrs.coeff);
        s_store(&y_ptr[out_off], result);
    });
}

/// One dense reduced run followed by a contiguous kept tail: the reduce stride
/// equals the lane count, so the inner block kernel works lane by lane.
template <typename T>
void reduce_multi_fast_lanes(const ReduceAttributes& attrs, TensorView& output,
                             const TensorView& input, int64_t num_outer, int64_t outer_stride,
                             int64_t reduce_size, int64_t num_inner, const ComputeContext& ctx)
{
    const T* x_ptr = input.ptr<T>();
    T* y_ptr = output.ptr<T>();
    constexpr int L = simd_lane_for<T>;
    const float inv_reduce = 1.0f / static_cast<float>(reduce_size);
    const int64_t n_chunks = (num_inner + kLaneChunk - 1) / kLaneChunk;

    ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                          num_outer * n_chunks, [&](int64_t task) {
        const int64_t outer = task / n_chunks;
        const int64_t chunk = task % n_chunks;
        const int64_t lane0 = chunk * kLaneChunk;
        const int64_t lane1 = std::min(lane0 + kLaneChunk, num_inner);

        const T* x_base = x_ptr + outer * outer_stride;
        T* y_base = y_ptr + outer * num_inner;

        kernel::reduce_process_inner_contiguous_block<T>(x_base, y_base, lane0, lane1, reduce_size,
                                                         num_inner, attrs.type, inv_reduce,
                                                         attrs.coeff);

        const int64_t vec_end = lane0 + ((lane1 - lane0) / L) * L;
        for (int64_t inner = vec_end; inner < lane1; ++inner) {
            const float result =
                reduce_scalar_strided(&x_base[inner], num_inner, reduce_size, attrs.type,
                                      attrs.coeff);
            s_store(&y_base[inner], result);
        }
    });
}

/// General multi-axis path: an odometer over the runs, vectorized across the
/// last kept axis when its stride is one on both sides.
template <typename T, typename Op>
void reduce_multi_general(const ReduceAttributes& attrs, TensorView& output,
                          const TensorView& input, const ReduceRun* runs, int64_t n_runs,
                          const bool* kept, float inv_count, const ComputeContext& ctx)
{
    const int64_t rank = input.rank();
    const bool keepdims = attrs.keepdims;

    int64_t out_pos[TensorView::kMaxRank] = {};
    int64_t n_kept = 0;
    for (int64_t d = 0, p = 0; d < rank; ++d) {
        if (kept[d]) {
            out_pos[d] = keepdims ? d : p;
            ++p;
            ++n_kept;
        }
    }

    int64_t lane_axis = -1;
    if (n_kept > 0) {
        int64_t last_kept = -1;
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (kept[d]) {
                last_kept = d;
                break;
            }
        }
        if (input.stride_elems(last_kept) == 1 && output.stride_elems(out_pos[last_kept]) == 1) {
            lane_axis = last_kept;
        }
    }
    const int64_t lanes = (lane_axis >= 0) ? input.shape(lane_axis) : 1;

    int64_t unit_axes[TensorView::kMaxRank] = {};
    int64_t n_unit_axes = 0;
    int64_t units = 1;
    for (int64_t d = 0; d < rank; ++d) {
        if (kept[d] && d != lane_axis) {
            unit_axes[n_unit_axes++] = d;
            units *= input.shape(d);
        }
    }

    const T* x_ptr = input.ptr<T>();
    T* y_ptr = output.ptr<T>();
    constexpr int L = 8;
    const bool is_lse = attrs.type == ReduceType::LogSumExp;
    const int64_t n_chunks = (lanes + kLaneChunk - 1) / kLaneChunk;

    ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                          units * n_chunks, [&](int64_t task) {
        const int64_t unit = task / n_chunks;
        const int64_t chunk = task % n_chunks;
        const int64_t lane0 = chunk * kLaneChunk;
        const int64_t lane1 = std::min(lane0 + kLaneChunk, lanes);

        int64_t in_base = 0;
        int64_t out_off = 0;
        int64_t rem = unit;
        for (int64_t i = n_unit_axes - 1; i >= 0; --i) {
            const int64_t ax = unit_axes[i];
            const int64_t idx = rem % input.shape(ax);
            rem /= input.shape(ax);
            in_base += idx * input.stride_elems(ax);
            out_off += idx * output.stride_elems(out_pos[ax]);
        }

        int64_t idx[TensorView::kMaxRank] = {};
        auto step = [&](int64_t& delta) -> bool {
            for (int64_t g = n_runs - 1; g >= 0; --g) {
                delta += runs[g].stride;
                if (++idx[g] < runs[g].dim) {
                    return true;
                }
                idx[g] = 0;
                delta -= runs[g].dim * runs[g].stride;
            }
            return false;
        };

        if (is_lse) {
            // Two odometer passes per lane: max, then sum of exp(x - max).
            for (int64_t lane = lane0; lane < lane1; ++lane) {
                float m = -std::numeric_limits<float>::infinity();
                int64_t delta = 0;
                do {
                    const float xv = s_load(&x_ptr[in_base + delta + lane]);
                    if (xv > m) {
                        m = xv;
                    }
                } while (step(delta));
                float r;
                if (!std::isfinite(m)) {
                    r = m;
                } else {
                    float sum = 0.0f;
                    delta = 0;
                    do {
                        sum += std::exp(s_load(&x_ptr[in_base + delta + lane]) - m);
                    } while (step(delta));
                    r = m + std::log(sum);
                }
                if (attrs.coeff != 1.0f) {
                    r *= attrs.coeff;
                }
                s_store(&y_ptr[out_off + lane], r);
            }
            return;
        }

        int64_t lane = lane0;
        for (; lane + L <= lane1; lane += L) {
            auto acc = Op::vec_identity(static_cast<const float*>(nullptr));
            int64_t delta = 0;
            do {
                acc = Op::combine(acc, v_load_f32(x_ptr + in_base + delta + lane));
            } while (step(delta));
            acc = kernel::reduce_finalize_vec(acc, attrs.type, inv_count, attrs.coeff);
            v_store_f32(y_ptr + out_off + lane, acc);
        }
        for (; lane < lane1; ++lane) {
            float acc = Op::scalar_identity();
            int64_t delta = 0;
            do {
                acc = Op::combine_scalar(acc, s_load(&x_ptr[in_base + delta + lane]));
            } while (step(delta));
            acc = kernel::reduce_finalize_scalar(acc, attrs.type, inv_count, attrs.coeff);
            s_store(&y_ptr[out_off + lane], acc);
        }
    });
}

template <typename T>
void reduce_copy(TensorView& output, const TensorView& input, const ComputeContext& ctx)
{
    const int64_t rank = input.rank();
    const int64_t n = input.numel();
    if (rank < 2) {
        std::copy_n(input.ptr<T>(), static_cast<size_t>(n), output.ptr<T>());
        return;
    }

    // total_rows()/numel() gives the logical elements in one physical row for
    // every layout: the dense row is W, the spatial row C*W, and a packed row
    // is the block width.
    const int64_t rows = input.total_rows();
    if (rows <= 0) {
        return;
    }
    const int64_t cols = n / rows;
    const int64_t in_row = input.row_stride_elems();
    const int64_t out_row = output.row_stride_elems();
    const T* x_ptr = input.ptr<T>();
    T* y_ptr = output.ptr<T>();

    ctx.cpu.run_with_work(input.numel() * static_cast<int64_t>(sizeof(T)),
                          kMinParallelBytesPerThread, 0, rows, [&](int64_t row) {
        std::copy_n(x_ptr + row * in_row, static_cast<size_t>(cols), y_ptr + row * out_row);
    });
}

/// The single-axis dispatch, unchanged: spatial, last axis, inner
/// contiguous, general.
template <typename T>
void reduce_single_axis(const ReduceAttributes& attrs, TensorView& output, const TensorView& input,
                        int64_t axis, const ComputeContext& ctx)
{
    const int64_t rank = input.rank();

    if (is_channel_last(input.layout())) {
        reduce_spatial<T>(attrs, output, input, axis, ctx);
        return;
    }

    if (axis == rank - 1) {
        reduce_contiguous_simd<T>(attrs, output, input, axis, ctx);
        return;
    }

    int64_t num_outer = 1;
    for (int64_t d = 0; d < axis; ++d) {
        num_outer *= input.shape(d);
    }

    const int64_t reduce_size = input.shape(axis);

    int64_t num_inner = 1;
    for (int64_t d = axis + 1; d < rank; ++d) {
        num_inner *= input.shape(d);
    }

    const bool input_inner_contiguous = (input.stride_elems(axis) == num_inner);
    const bool output_inner_contiguous =
        (output.rank() <= 1) || (output.row_stride_elems() == output.shape(output.rank() - 1));

    if (input_inner_contiguous && output_inner_contiguous) {
        reduce_inner_contiguous_simd<T>(attrs, output, input, axis, num_outer, reduce_size,
                                        num_inner, ctx);
        return;
    }

    reduce_general_scalar<T>(attrs, output, input, axis, num_outer, reduce_size, num_inner, ctx);
}

} // anonymous namespace

template <typename T>
void reduce_impl(const ReduceAttributes& attrs, TensorView& output,
                 std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const int64_t rank = input.rank();

    int64_t axes[TensorView::kMaxRank] = {};
    int64_t n_axes = 0;
    if (attrs.axes.empty()) {
        if (attrs.noop_with_empty_axes) {
            reduce_copy<T>(output, input, ctx);
            return;
        }
        for (int64_t d = 0; d < rank; ++d) {
            axes[n_axes++] = d;
        }
    } else {
        for (const int64_t a : attrs.axes) {
            const int64_t ax = a < 0 ? a + rank : a;
            NNOPS_ASSERT(ax >= 0 && ax < rank);
            axes[n_axes++] = ax;
        }
        std::sort(axes, axes + n_axes);
    }

    if (n_axes == 1) {
        reduce_single_axis<T>(attrs, output, input, axes[0], ctx);
        return;
    }

    bool kept[TensorView::kMaxRank] = {};
    for (int64_t d = 0; d < rank; ++d) {
        kept[d] = true;
    }
    for (int64_t i = 0; i < n_axes; ++i) {
        kept[axes[i]] = false;
    }

    int64_t count = 1;
    for (int64_t i = 0; i < n_axes; ++i) {
        count *= input.shape(axes[i]);
    }
    const float inv_count = 1.0f / static_cast<float>(count);

    ReduceRun runs[TensorView::kMaxRank];
    const int64_t n_runs = build_reduced_runs(input, axes, n_axes, runs);

    if (n_runs == 1) {
        const int64_t first = axes[0];
        const int64_t last = axes[n_axes - 1];

        int64_t num_outer = 1;
        for (int64_t d = 0; d < first; ++d) {
            num_outer *= input.shape(d);
        }

        int64_t num_inner = 1;
        for (int64_t d = last + 1; d < rank; ++d) {
            num_inner *= input.shape(d);
        }

        bool outer_dense = true;
        for (int64_t d = 0; d + 1 < first; ++d) {
            if (input.stride_elems(d) != input.shape(d + 1) * input.stride_elems(d + 1)) {
                outer_dense = false;
                break;
            }
        }
        const int64_t outer_stride = (first > 0) ? input.stride_elems(first - 1) : 0;

        if (outer_dense && num_inner == 1 && runs[0].stride == 1) {
            reduce_multi_fast_row<T>(attrs, output, input, num_outer, outer_stride, runs[0].dim,
                                     ctx);
            return;
        }

        const bool output_dense =
            output.rank() < 2 || output.row_stride_elems() == output.shape(output.rank() - 1);
        if (outer_dense && num_inner > 1 && runs[0].stride == num_inner &&
            input.stride_elems(rank - 1) == 1 && output_dense) {
            reduce_multi_fast_lanes<T>(attrs, output, input, num_outer, outer_stride, runs[0].dim,
                                       num_inner, ctx);
            return;
        }
    }

    switch (attrs.type) {
    case ReduceType::Sum:
    case ReduceType::Mean:
    case ReduceType::LogSum:
    case ReduceType::LogSumExp:
        reduce_multi_general<T, kernel::ReduceAdd>(attrs, output, input, runs, n_runs, kept,
                                                   inv_count, ctx);
        break;
    case ReduceType::Max:
        reduce_multi_general<T, kernel::ReduceMax>(attrs, output, input, runs, n_runs, kept,
                                                   inv_count, ctx);
        break;
    case ReduceType::Min:
        reduce_multi_general<T, kernel::ReduceMin>(attrs, output, input, runs, n_runs, kept,
                                                   inv_count, ctx);
        break;
    case ReduceType::Prod:
        reduce_multi_general<T, kernel::ReduceProd>(attrs, output, input, runs, n_runs, kept,
                                                    inv_count, ctx);
        break;
    case ReduceType::L1:
        reduce_multi_general<T, kernel::ReduceL1>(attrs, output, input, runs, n_runs, kept,
                                                  inv_count, ctx);
        break;
    case ReduceType::SumSq:
    case ReduceType::L2:
        reduce_multi_general<T, kernel::ReduceSumSq>(attrs, output, input, runs, n_runs, kept,
                                                     inv_count, ctx);
        break;
    }
}

Status reduce_cpu(const ReduceAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    if (!dispatch_f32_f16(inputs[0].data_type(), "reduce_cpu", [&](auto tag) {
            using T = typename decltype(tag)::type;
            reduce_impl<T>(attrs, output, inputs, ctx);
        })) {
        return Status::unsupported;
    }
    return Status::ok;
}

} // namespace nnops::backend::cpu
