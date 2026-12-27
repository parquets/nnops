/// @file cumsum.cpp
/// @brief CPU CumSum along one axis, forward or reverse, inclusive or exclusive.
///
/// The tensor decomposes into slices above the axis; each slice carries its own
/// running sum over the axis, and the axes after the axis are independent lanes.
/// Reverse runs the same recurrence from the far end; exclusive emits the sum
/// before folding in the current element, inclusive after.
///
/// Two exact-order layouts keep the recurrence off the scalar latency chain
/// without changing a single addition:
///   - lower_dim_size >= 8: the eight lanes are eight independent positions in
///     the lower axes (unit stride), updated together in one f32x8 register.
///   - lower_dim_size == 1 (axis innermost): eight slices run in lockstep in
///     scalar registers, so each slice still adds its elements in axis order.
/// Every lane/slice performs the same ordered f32 additions as the scalar form.

#include "nnops/ops/cumsum.hpp"
#include "nnops/core/parallel_for.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "common/dtype_dispatch.hpp"
#include "common/strided_walk.hpp"

#include <algorithm>
#include <type_traits>

namespace nnops::backend::cpu {

using namespace nnops::simd;

namespace {

/// One axis step over a single lane.
template <typename T, bool Reverse, bool Exclusive>
inline void scan_lane(const T* in, T* out, int64_t dim, int64_t in_step, int64_t out_step)
{
    float running = 0.0f;
    const int64_t k0 = Reverse ? dim - 1 : 0;
    const T* p = in + k0 * in_step;
    T* q = out + k0 * out_step;
    const int64_t istep = Reverse ? -in_step : in_step;
    const int64_t ostep = Reverse ? -out_step : out_step;
    for (int64_t k = 0; k < dim; ++k) {
        if constexpr (Exclusive) {
            s_store(q, running);
        }
        running += s_load(p);
        if constexpr (!Exclusive) {
            s_store(q, running);
        }
        p += istep;
        q += ostep;
    }
}

/// Four slices advanced in lockstep in scalar registers: one ordered running
/// sum per slice, so the add latency is hidden without changing any slice's
/// addition order. Four keeps the eight live row pointers inside the x86-64
/// general-purpose registers (eight rows spills them to the stack).
template <typename T, bool Reverse, bool Exclusive>
inline void scan_rows4(const T* const* in, T* const* out, int64_t dim,
                       int64_t in_step, int64_t out_step)
{
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    const int64_t k0 = Reverse ? dim - 1 : 0;
    const T* p0 = in[0] + k0 * in_step;
    const T* p1 = in[1] + k0 * in_step;
    const T* p2 = in[2] + k0 * in_step;
    const T* p3 = in[3] + k0 * in_step;
    T* q0 = out[0] + k0 * out_step;
    T* q1 = out[1] + k0 * out_step;
    T* q2 = out[2] + k0 * out_step;
    T* q3 = out[3] + k0 * out_step;
    const int64_t is = Reverse ? -in_step : in_step;
    const int64_t os = Reverse ? -out_step : out_step;
    for (int64_t k = 0; k < dim; ++k) {
        if constexpr (Exclusive) {
            s_store(q0, r0); s_store(q1, r1); s_store(q2, r2); s_store(q3, r3);
        }
        r0 += s_load(p0); r1 += s_load(p1); r2 += s_load(p2); r3 += s_load(p3);
        if constexpr (!Exclusive) {
            s_store(q0, r0); s_store(q1, r1); s_store(q2, r2); s_store(q3, r3);
        }
        p0 += is; p1 += is; p2 += is; p3 += is;
        q0 += os; q1 += os; q2 += os; q3 += os;
    }
}

/// One vector of eight contiguous lanes, advanced along the axis in order.
template <typename T, bool Reverse, bool Exclusive>
inline void scan_vec_block(const T* p, T* q, int64_t dim, int64_t in_step, int64_t out_step)
{
    v_f32x8 running = v_set1_f32x8(0.0f);
    for (int64_t k = 0; k < dim; ++k) {
        if constexpr (Exclusive) {
            v_store_f32(q, running);
        }
        running = v_add(running, v_load_f32(p));
        if constexpr (!Exclusive) {
            v_store_f32(q, running);
        }
        p += in_step;
        q += out_step;
    }
}

/// Eight vectors of contiguous lanes (64 elements) advanced together, fully
/// streaming a cache-line aligned chunk of every axis row.
template <typename T, bool Reverse, bool Exclusive>
inline void scan_vec64(const T* p, T* q, int64_t dim, int64_t in_step, int64_t out_step)
{
    constexpr int L = 8;
    v_f32x8 r0 = v_set1_f32x8(0.0f), r1 = v_set1_f32x8(0.0f);
    v_f32x8 r2 = v_set1_f32x8(0.0f), r3 = v_set1_f32x8(0.0f);
    v_f32x8 r4 = v_set1_f32x8(0.0f), r5 = v_set1_f32x8(0.0f);
    v_f32x8 r6 = v_set1_f32x8(0.0f), r7 = v_set1_f32x8(0.0f);
    for (int64_t k = 0; k < dim; ++k) {
        if constexpr (Exclusive) {
            v_store_f32(q + 0 * L, r0); v_store_f32(q + 1 * L, r1);
            v_store_f32(q + 2 * L, r2); v_store_f32(q + 3 * L, r3);
            v_store_f32(q + 4 * L, r4); v_store_f32(q + 5 * L, r5);
            v_store_f32(q + 6 * L, r6); v_store_f32(q + 7 * L, r7);
        }
        r0 = v_add(r0, v_load_f32(p + 0 * L)); r1 = v_add(r1, v_load_f32(p + 1 * L));
        r2 = v_add(r2, v_load_f32(p + 2 * L)); r3 = v_add(r3, v_load_f32(p + 3 * L));
        r4 = v_add(r4, v_load_f32(p + 4 * L)); r5 = v_add(r5, v_load_f32(p + 5 * L));
        r6 = v_add(r6, v_load_f32(p + 6 * L)); r7 = v_add(r7, v_load_f32(p + 7 * L));
        if constexpr (!Exclusive) {
            v_store_f32(q + 0 * L, r0); v_store_f32(q + 1 * L, r1);
            v_store_f32(q + 2 * L, r2); v_store_f32(q + 3 * L, r3);
            v_store_f32(q + 4 * L, r4); v_store_f32(q + 5 * L, r5);
            v_store_f32(q + 6 * L, r6); v_store_f32(q + 7 * L, r7);
        }
        p += in_step;
        q += out_step;
    }
}

/// Nearest 8-multiple below @p n.
constexpr int64_t align_down8(int64_t n) { return n & ~int64_t{7}; }

} // anonymous namespace

template <typename T>
Status cumsum_impl(const CumSumAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const int64_t rank = input.rank();
    NNOPS_ASSERT(rank >= 1);

    int64_t axis = attrs.axis;
    if (axis < 0) {
        axis += rank;
    }
    NNOPS_ASSERT(axis >= 0 && axis < rank);

    const int64_t dim = input.shape(axis);

    int64_t upper_dim_count = 1;
    for (int64_t i = 0; i < axis; ++i) {
        upper_dim_count *= input.shape(i);
    }

    int64_t lower_dim_size = 1;
    for (int64_t i = axis + 1; i < rank; ++i) {
        lower_dim_size *= input.shape(i);
    }

    const auto* in_ptr = input.ptr<T>();
    auto* out_ptr = output.ptr<T>();

    // Pitch-aware: the axis step can exceed lower_dim_size, and the axes above
    // the axis step by their own strides (a padded row is a legal view).
    const int64_t axis_stride = input.stride_elems(axis);
    const int64_t out_axis_stride = output.stride_elems(axis);
    const auto outer_offset = [&](const TensorView& v, int64_t outer) {
        int64_t off = 0;
        int64_t rem = outer;
        for (int64_t d = axis - 1; d >= 0; --d) {
            const int64_t n = v.shape(d);
            off += (rem % n) * v.stride_elems(d);
            rem /= n;
        }
        return off;
    };

    // The lane walk adds the lower-dim index straight to the slice address, so
    // those axes must be physically adjacent to each other — which a padded
    // pitch does not disturb (it widens the row above them). Only an
    // interleaved lower axis has to fall back.
    const auto lower_is_adjacent = [&](const TensorView& v) {
        int64_t want = 1;
        for (int64_t d = v.rank() - 1; d > axis; --d) {
            if (v.shape(d) != 1 && v.stride_elems(d) != want) {
                return false;
            }
            want *= v.shape(d);
        }
        return true;
    };
    if (axis != rank - 1 && (!lower_is_adjacent(input) || !lower_is_adjacent(output))) {
        return Status::unsupported;
    }

    if (dim == 0 || upper_dim_count == 0 || lower_dim_size == 0) {
        return Status::ok;
    }

    const auto run = [&](auto reverse_tag, auto exclusive_tag) {
        constexpr bool Reverse = decltype(reverse_tag)::value;
        constexpr bool Exclusive = decltype(exclusive_tag)::value;

        if (lower_dim_size == 1) {
            // Innermost axis: every slice is an independent ordered scan.
            // Group eight slices per task so the add latency is hidden by ILP
            // while each slice keeps the scalar addition order.
            const int64_t threads = std::max(1, ctx.cpu.thread_count());
            const int64_t full_groups = upper_dim_count / 4;
            const int64_t tail_rows = upper_dim_count - full_groups * 4;
            const bool lockstep = dim >= 32 && full_groups >= threads;

            if (!lockstep) {
                ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                                      upper_dim_count, [&](int64_t outer) {
                    const int64_t in_start = outer_offset(input, outer);
                    const int64_t out_start = outer_offset(output, outer);
                    scan_lane<T, Reverse, Exclusive>(in_ptr + in_start, out_ptr + out_start, dim,
                                                     axis_stride, out_axis_stride);
                });
                return;
            }

            const int64_t tasks = full_groups + tail_rows;
            ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                                  tasks, [&](int64_t t) {
                if (t < full_groups) {
                    const T* in_rows[4];
                    T* out_rows[4];
                    const int64_t base = t * 4;
                    for (int l = 0; l < 4; ++l) {
                        const int64_t outer = base + l;
                        in_rows[l] = in_ptr + outer_offset(input, outer);
                        out_rows[l] = out_ptr + outer_offset(output, outer);
                    }
                    scan_rows4<T, Reverse, Exclusive>(in_rows, out_rows, dim, axis_stride,
                                                      out_axis_stride);
                } else {
                    const int64_t outer = full_groups * 4 + (t - full_groups);
                    const int64_t in_start = outer_offset(input, outer);
                    const int64_t out_start = outer_offset(output, outer);
                    scan_lane<T, Reverse, Exclusive>(in_ptr + in_start, out_ptr + out_start, dim,
                                                     axis_stride, out_axis_stride);
                }
            });
            return;
        }

        // Lower axes are contiguous lanes: each task streams a 64-lane chunk
        // of one slice, eight vectors in flight. A partial chunk runs its full
        // 8-lane blocks and a scalar tail.
        constexpr int64_t kChunk = 64;
        const int64_t lane_chunks = (lower_dim_size + kChunk - 1) / kChunk;
        const int64_t tasks = upper_dim_count * lane_chunks;
        const int64_t k0 = Reverse ? dim - 1 : 0;
        const int64_t istep = Reverse ? -axis_stride : axis_stride;
        const int64_t ostep = Reverse ? -out_axis_stride : out_axis_stride;

        ctx.cpu.run_with_work(input.numel(), kMinParallelElemsPerThread, 0,
                              tasks, [&](int64_t t) {
            const int64_t outer = t / lane_chunks;
            const int64_t chunk = t % lane_chunks;
            const int64_t lane0 = chunk * kChunk;
            const int64_t in_start = outer_offset(input, outer);
            const int64_t out_start = outer_offset(output, outer);

            if (lane0 + kChunk <= lower_dim_size) {
                const T* p = in_ptr + in_start + lane0 + k0 * axis_stride;
                T* q = out_ptr + out_start + lane0 + k0 * out_axis_stride;
                scan_vec64<T, Reverse, Exclusive>(p, q, dim, istep, ostep);
                return;
            }

            const int64_t avail = lower_dim_size - lane0;
            const int64_t full = align_down8(avail);
            for (int64_t off = 0; off < full; off += 8) {
                const T* p = in_ptr + in_start + lane0 + off + k0 * axis_stride;
                T* q = out_ptr + out_start + lane0 + off + k0 * out_axis_stride;
                scan_vec_block<T, Reverse, Exclusive>(p, q, dim, istep, ostep);
            }
            for (int64_t s = lane0 + full; s < lower_dim_size; ++s) {
                scan_lane<T, Reverse, Exclusive>(in_ptr + in_start + s,
                                                 out_ptr + out_start + s, dim, axis_stride,
                                                 out_axis_stride);
            }
        });
    };

    if (attrs.reverse) {
        if (attrs.exclusive) {
            run(std::true_type{}, std::true_type{});
        } else {
            run(std::true_type{}, std::false_type{});
        }
    } else {
        if (attrs.exclusive) {
            run(std::false_type{}, std::true_type{});
        } else {
            run(std::false_type{}, std::false_type{});
        }
    }
    return Status::ok;
}

Status cumsum_cpu(const CumSumAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    Status status = Status::ok;
    if (!dispatch_f32_f16(inputs[0].data_type(), "cumsum_cpu", [&](auto tag) {
            using T = typename decltype(tag)::type;
            status = cumsum_impl<T>(attrs, output, inputs, ctx);
        })) {
        return Status::unsupported;
    }
    return status;
}

} // namespace nnops::backend::cpu
