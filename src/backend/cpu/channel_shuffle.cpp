/// @file channel_shuffle.cpp
/// @brief ChannelShuffle — the grouped channel permutation, with the branch
///        concat fused in.
///
/// Channel-first storage keeps one whole channel plane contiguous (a run of
/// inner elements), so an output channel is one memcpy from its source plane:
/// the shuffle costs the same as a concat. Channel-last storage interleaves
/// channels inside each pixel, so the kernel walks pixels and their channel
/// vectors; that layout is accepted for correctness, while the channel-first
/// form is the fast one.
///
/// The mapping is the torch/torchvision shuffle: output channel c reads the
/// concatenated channel (c % G)·(C/G) + c/G. The concatenated channel then
/// names one input and a channel inside it through the inputs' prefix sums.

#include "nnops/ops/channel_shuffle.hpp"
#include "common/dtype_dispatch.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "nnops/core/tensor_layout.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

namespace nnops::backend::cpu {

namespace {

/// For each output channel: which input it comes from and the channel inside
/// that input.
struct ChannelMap {
    std::vector<int32_t> input;
    std::vector<int32_t> channel;
};

ChannelMap build_channel_map(const std::vector<int64_t>& in_channels, int64_t groups)
{
    int64_t channels = 0;
    for (const int64_t c : in_channels) {
        channels += c;
    }
    const int64_t per_group = channels / groups;
    // The owner prefix walk only moves forward, but the shuffle's source
    // channels are not monotonic (c and c+1 can differ by a group), so the
    // walk runs over the sources once and the output order indexes it.
    std::vector<int32_t> owner_of(static_cast<size_t>(channels));
    std::vector<int32_t> channel_of(static_cast<size_t>(channels));
    int64_t owner = 0;
    int64_t owner_start = 0;
    for (int64_t source = 0; source < channels; ++source) {
        while (source >= owner_start + in_channels[static_cast<size_t>(owner)]) {
            owner_start += in_channels[static_cast<size_t>(owner)];
            ++owner;
        }
        owner_of[static_cast<size_t>(source)] = static_cast<int32_t>(owner);
        channel_of[static_cast<size_t>(source)] = static_cast<int32_t>(source - owner_start);
    }
    ChannelMap map;
    map.input.resize(static_cast<size_t>(channels));
    map.channel.resize(static_cast<size_t>(channels));
    for (int64_t c = 0; c < channels; ++c) {
        const int64_t source = (c % groups) * per_group + c / groups;
        map.input[static_cast<size_t>(c)] = owner_of[static_cast<size_t>(source)];
        map.channel[static_cast<size_t>(c)] = channel_of[static_cast<size_t>(source)];
    }
    return map;
}

/// One contiguous run of the concatenated channel axis inside one input.
struct Segment {
    size_t input = 0;
    int64_t start = 0;  ///< channel inside that input
    int64_t length = 0;
};

/// The single segment covering the concatenated channels [lo, hi), or false
/// when the range spans a boundary between inputs.
bool half_segment(const std::vector<int64_t>& in_channels, int64_t lo, int64_t hi,
                  Segment& segment)
{
    int64_t start = 0;
    bool found = false;
    for (size_t i = 0; i < in_channels.size(); ++i) {
        const int64_t a = std::max(lo, start);
        const int64_t b = std::min(hi, start + in_channels[i]);
        if (a < b) {
            if (found) {
                return false;
            }
            found = true;
            segment = Segment{i, a - start, b - a};
        }
        start += in_channels[i];
    }
    return found;
}

template <typename T>
void channel_shuffle_impl(const ChannelShuffleAttributes& attrs, TensorView& output,
                          std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const int64_t rank = inputs[0].rank();
    const bool channel_last = is_channel_last(output.layout());
    const int64_t axis = channel_last ? rank - 1 : 1;

    std::vector<int64_t> in_channels(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        in_channels[i] = inputs[i].shape(axis);
    }
    const ChannelMap map = build_channel_map(in_channels, attrs.groups);
    const int64_t channels = static_cast<int64_t>(map.input.size());

    std::vector<const T*> in_ptr(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        in_ptr[i] = inputs[i].ptr<T>();
    }
    T* out_ptr = output.ptr<T>();

    if (!channel_last) {
        // One channel plane per task: `rows` rows of `cols` elements.
        //   [N][C][inner] -> inner = (rank-2..)-product, cols = last dim.
        int64_t outer = 1;
        for (int64_t d = 0; d < axis; ++d) {
            outer *= output.shape(d);
        }
        int64_t inner = 1;
        for (int64_t d = axis + 1; d < rank; ++d) {
            inner *= output.shape(d);
        }
        const int64_t cols = output.shape(rank - 1);
        const int64_t rows = (cols > 0) ? inner / cols : 0;
        const int64_t out_row = output.row_stride_elems();
        const int64_t out_outer = output.stride_elems(0);
        const int64_t out_plane = output.stride_elems(axis);
        ctx.cpu.run(0, outer * channels, [&](int64_t task) {
            const int64_t o = task / channels;
            const int64_t c = task % channels;
            const size_t i = static_cast<size_t>(map.input[static_cast<size_t>(c)]);
            const int64_t sc = map.channel[static_cast<size_t>(c)];
            const TensorView& in = inputs[i];
            const T* src = in_ptr[i] + o * in.stride_elems(0) + sc * in.stride_elems(axis);
            T* dst = out_ptr + o * out_outer + c * out_plane;
            if (rows == 1) {
                std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(T));
                return;
            }
            const int64_t in_row = in.row_stride_elems();
            for (int64_t r = 0; r < rows; ++r) {
                std::memcpy(dst + r * out_row, src + r * in_row,
                            static_cast<size_t>(cols) * sizeof(T));
            }
        });
        return;
    }

    // Channel-last, two groups: the output interleaves two contiguous channel
    // runs, which is a zip of the half vectors. Only f32 has the interleave
    // primitive; other dtypes take the scalar walk below.
    if constexpr (std::is_same_v<T, float>) {
        if (attrs.groups == 2 && channels % 2 == 0) {
            const int64_t per = channels / 2;
            Segment a_seg;
            Segment b_seg;
            if (half_segment(in_channels, 0, per, a_seg) &&
                half_segment(in_channels, per, channels, b_seg)) {
                const int64_t width = (rank >= 3) ? output.shape(rank - 2) : 1;
                int64_t rows = 1;
                for (int64_t d = 0; d + 2 < rank; ++d) {
                    rows *= output.shape(d);
                }
                const int64_t out_row = output.row_stride_elems();
                const int64_t in_row_a = inputs[a_seg.input].row_stride_elems();
                const int64_t in_row_b = inputs[b_seg.input].row_stride_elems();
                const int64_t pixel_a = inputs[a_seg.input].shape(rank - 1);
                const int64_t pixel_b = inputs[b_seg.input].shape(rank - 1);
                const T* pa_ptr = in_ptr[a_seg.input];
                const T* pb_ptr = in_ptr[b_seg.input];
                ctx.cpu.run(0, rows * width, [&](int64_t p) {
                    const int64_t r = p / width;
                    const int64_t col = p % width;
                    const T* pa = pa_ptr + r * in_row_a + col * pixel_a + a_seg.start;
                    const T* pb = pb_ptr + r * in_row_b + col * pixel_b + b_seg.start;
                    T* dst = out_ptr + r * out_row + col * channels;
                    int64_t i = 0;
                    for (; i + 8 <= per; i += 8) {
                        const auto z = simd::v_interleave(
                            simd::v_load(pa + i), simd::v_load(pb + i));
                        simd::v_store(dst + 2 * i, z.even);
                        simd::v_store(dst + 2 * i + 8, z.odd);
                    }
                    for (; i < per; ++i) {
                        dst[2 * i] = pa[i];
                        dst[2 * i + 1] = pb[i];
                    }
                });
                return;
            }
        }
    }

    // Channel-last: one task per pixel, each gathering its channel vector.
    // A pixel steps one row pitch per `W` positions; the channel runs along
    // the last axis, so the input's pixel step is its own last dim.
    const int64_t width = (rank >= 3) ? output.shape(rank - 2) : 1;
    int64_t spatial_rows = 1;
    for (int64_t d = 0; d + 2 < rank; ++d) {
        spatial_rows *= output.shape(d);
    }
    const int64_t out_row = output.row_stride_elems();
    std::vector<int64_t> in_row(inputs.size());
    std::vector<int64_t> in_pixel(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        in_row[i] = inputs[i].row_stride_elems();
        in_pixel[i] = inputs[i].shape(rank - 1);
    }
    ctx.cpu.run(0, spatial_rows * width, [&](int64_t p) {
        const int64_t r = p / width;
        const int64_t col = p % width;
        T* dst = out_ptr + r * out_row + col * channels;
        for (int64_t c = 0; c < channels; ++c) {
            const size_t i = static_cast<size_t>(map.input[static_cast<size_t>(c)]);
            const int64_t sc = map.channel[static_cast<size_t>(c)];
            dst[c] = in_ptr[i][r * in_row[i] + col * in_pixel[i] + sc];
        }
    });
}

} // anonymous namespace

Status channel_shuffle_cpu(const ChannelShuffleAttributes& attrs, TensorView& output,
                           std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const bool dispatched = for_each_data_type(inputs[0].data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        channel_shuffle_impl<T>(attrs, output, inputs, ctx);
    });
    return dispatched ? Status::ok : Status::unsupported;
}

} // namespace nnops::backend::cpu
