/// @file concat.cpp
/// @brief Copy-based CPU implementation of Concat (f32/f16).
///
/// Driven by the logical axis, so dense and NHWC tensors share one
/// walk. Every tensor is split into *lines* — the run that is physically
/// contiguous and perpendicular to the concat axis:
///
///   line = the innermost logical dim — one pixel's C channels channel-last,
///   one row of W in a dense tensor
///
/// The axis coordinate selects the source input; the remaining coordinates give
/// the source and destination offsets through stride_elems(), so pitch padding
/// needs no special case. When the concat axis *is* the line axis the output
/// line is filled input by input; otherwise each line comes wholly from one
/// input.

#include "nnops/ops/concat.hpp"
#include "common/dtype_dispatch.hpp"
#include "common/strided_walk.hpp" // is_compact_view — the block-copy fast path

#include <cstring>
#include <vector>

namespace nnops::backend::cpu {

template <typename T>
void concat_impl(const ConcatAttributes& attrs, TensorView& output,
                 std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const int64_t n_in = static_cast<int64_t>(inputs.size());
    if (n_in == 0) {
        return;
    }

    const int64_t rank = inputs[0].rank();
    const int64_t ax = (attrs.axis < 0) ? attrs.axis + rank : attrs.axis;

    auto* o_ptr = output.ptr<T>();

    // rank < 2 is a flat 1-D concat.
    if (rank < 2) {
        int64_t col = 0;
        for (int64_t i = 0; i < n_in; ++i) {
            const auto& in = inputs[static_cast<size_t>(i)];
            const int64_t n = in.numel();
            std::memcpy(o_ptr + col, in.ptr<T>(), static_cast<size_t>(n) * sizeof(T));
            col += n;
        }
        return;
    }

    std::vector<int64_t> axis_offset(static_cast<size_t>(n_in + 1), 0);
    for (int64_t i = 0; i < n_in; ++i) {
        axis_offset[static_cast<size_t>(i + 1)] =
            axis_offset[static_cast<size_t>(i)] + inputs[static_cast<size_t>(i)].shape(ax);
    }

    // Compact fast path: with no padding between axes the concat axis splits
    // the output into `outer` groups of `C_total * unit` contiguous elements,
    // and input i contributes its own `C_i * unit` block to each group. One
    // memcpy per (group, input).
    //
    // The line walk below is what a pitched view needs, and it is the right
    // unit when the axis *is* the innermost dim (a pixel's channels). But on a
    // dense NCHW channel concat it copies one W row per step — 28-224 bytes
    // each on densenet — and its growing memory banks measured 8.25 ms there
    // against 1.95 ms for the same bytes in onnxruntime; the block form below
    // takes 3.3.
    if (ax >= 0 && ax < rank - 1) {
        bool compact = is_compact_view(output);
        for (int64_t i = 0; i < n_in && compact; ++i) {
            compact = is_compact_view(inputs[static_cast<size_t>(i)]);
        }
        if (compact) {
            int64_t unit = 1;
            for (int64_t d = ax + 1; d < rank; ++d) {
                unit *= output.shape(d);
            }
            int64_t outer = 1;
            for (int64_t d = 0; d < ax; ++d) {
                outer *= output.shape(d);
            }
            const int64_t group = axis_offset[static_cast<size_t>(n_in)] * unit;
            const int64_t jobs = outer * n_in;
            const auto copy_job = [&](int64_t job) {
                const int64_t o = job / n_in;
                const int64_t i = job % n_in;
                const auto& in = inputs[static_cast<size_t>(i)];
                const int64_t run = in.shape(ax) * unit;
                std::memcpy(o_ptr + o * group + axis_offset[static_cast<size_t>(i)] * unit,
                            in.ptr<T>() + o * run, static_cast<size_t>(run) * sizeof(T));
            };
            // A compact copy below 32 KiB stays on the caller: tiny channel
            // splits (a recurrent layer's gate concatenation) would wake the
            // pool for a few memcpys.
            constexpr int64_t kMinParallelBytes = 32 * 1024;
            if (jobs > 1 &&
                output.numel() * static_cast<int64_t>(sizeof(T)) >= kMinParallelBytes) {
                ctx.cpu.run(0, jobs, copy_job);
            } else {
                for (int64_t job = 0; job < jobs; ++job) {
                    copy_job(job);
                }
            }
            return;
        }
    }

    // The line is the physically contiguous run perpendicular to the concat
    // axis: the innermost logical dim in either layout (C channel-last, W dense).
    const int64_t line_axis = rank - 1;
    const int64_t line_len = output.shape(line_axis);

    // Every dimension except the line axis is walked as one output line.
    std::vector<int64_t> walk_dims;
    walk_dims.reserve(static_cast<size_t>(rank - 1));
    for (int64_t d = 0; d < rank; ++d) {
        if (d != line_axis) {
            walk_dims.push_back(d);
        }
    }

    int64_t num_lines = 1;
    for (int64_t d : walk_dims) {
        num_lines *= output.shape(d);
    }
    if (num_lines == 0 || line_len == 0) {
        return;
    }

    const bool axis_is_line = (ax == line_axis);
    int64_t ax_pos = -1; // position of the concat axis inside walk_dims
    for (size_t i = 0; i < walk_dims.size(); ++i) {
        if (walk_dims[i] == ax) {
            ax_pos = static_cast<int64_t>(i);
        }
    }

    std::vector<int64_t> out_stride(walk_dims.size());
    for (size_t i = 0; i < walk_dims.size(); ++i) {
        out_stride[i] = output.stride_elems(walk_dims[i]);
    }

    // Lines are independent, so the copy fills the pool; a task keeps a running
    // odometer instead of re-deriving every line's offset from its coordinates.
    // Split into balanced ranges sized for the team: the old fixed 256-line /
    // 64k-element cap left small NHWC concat planes on four uneven tasks.
    constexpr int64_t kMinTaskElems = 2048;
    const int64_t workers = std::max<int64_t>(1, ctx.cpu.thread_count());
    const int64_t numel = num_lines * line_len;
    const int64_t max_tasks = std::max<int64_t>(1, numel / kMinTaskElems);
    const int64_t tasks = std::min<int64_t>({num_lines, max_tasks, workers * 2});

    ctx.cpu.run(0, tasks, [&](int64_t ti) {
        const int64_t begin = ti * num_lines / tasks;
        const int64_t end = (ti + 1) * num_lines / tasks;

        int64_t idx[8] = {};
        int64_t rem = begin;
        int64_t o_off = 0;
        for (int64_t i = static_cast<int64_t>(walk_dims.size()) - 1; i >= 0; --i) {
            idx[i] = (output.shape(walk_dims[static_cast<size_t>(i)]) > 0) ?
                         rem % output.shape(walk_dims[static_cast<size_t>(i)]) :
                         0;
            rem /= std::max<int64_t>(1, output.shape(walk_dims[static_cast<size_t>(i)]));
        }
        for (size_t i = 0; i < walk_dims.size(); ++i) {
            o_off += idx[i] * out_stride[i];
        }

        for (int64_t line = begin; line < end; ++line) {
            if (axis_is_line) {
                int64_t o_col = 0;
                for (int64_t n = 0; n < n_in; ++n) {
                    const auto& in = inputs[static_cast<size_t>(n)];
                    int64_t i_off = 0;
                    for (size_t i = 0; i < walk_dims.size(); ++i) {
                        i_off += idx[i] * in.stride_elems(walk_dims[i]);
                    }
                    const int64_t len = in.shape(ax);
                    std::memcpy(o_ptr + o_off + o_col, in.ptr<T>() + i_off,
                                static_cast<size_t>(len) * sizeof(T));
                    o_col += len;
                }
            } else {
                const int64_t o_ax = idx[static_cast<size_t>(ax_pos)];
                int64_t n = 0;
                while (n + 1 < n_in && o_ax >= axis_offset[static_cast<size_t>(n + 1)]) {
                    ++n;
                }
                const auto& in = inputs[static_cast<size_t>(n)];
                const int64_t i_ax = o_ax - axis_offset[static_cast<size_t>(n)];

                int64_t i_off = 0;
                for (size_t i = 0; i < walk_dims.size(); ++i) {
                    const int64_t d = walk_dims[i];
                    i_off += ((d == ax) ? i_ax : idx[i]) * in.stride_elems(d);
                }
                std::memcpy(o_ptr + o_off, in.ptr<T>() + i_off,
                            static_cast<size_t>(line_len) * sizeof(T));
            }

            // Odometer over the walked dimensions.
            int64_t d = static_cast<int64_t>(walk_dims.size()) - 1;
            while (d >= 0) {
                ++idx[static_cast<size_t>(d)];
                o_off += out_stride[static_cast<size_t>(d)];
                if (idx[static_cast<size_t>(d)] < output.shape(walk_dims[static_cast<size_t>(d)])) {
                    break;
                }
                o_off -= out_stride[static_cast<size_t>(d)] *
                         output.shape(walk_dims[static_cast<size_t>(d)]);
                idx[static_cast<size_t>(d)] = 0;
                --d;
            }
        }
    });
}

Status concat_cpu(const ConcatAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    // A line copy carries every whole-element dtype, f16 bits and int64 indices
    // included.
    if (!for_each_data_type(inputs[0].data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            concat_impl<T>(attrs, output, inputs, ctx);
        })) {
        return Status::unsupported;
    }
    return Status::ok;
}

} // namespace nnops::backend::cpu
