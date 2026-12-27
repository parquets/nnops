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
/// Channel-last f32 handles the common two-group zip and four-group transpose
/// with SIMD; other channel-last cases hoist each operand's pixel base pointer
/// out of the channel loop.

#include "nnops/ops/channel_shuffle.hpp"
#include "common/dtype_dispatch.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "nnops/detail/simd/vec_f32x4.hpp"
#include "nnops/core/tensor_layout.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

namespace nnops::backend::cpu {

namespace {

/// For each output channel: which input it comes from and the channel inside
/// that input, packed into one word pair so the per-pixel loop reads both in a
/// single cache access.
struct ChannelSource {
    int32_t input;
    int32_t channel;
};

struct ChannelMap {
    std::vector<ChannelSource> source;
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
    map.source.resize(static_cast<size_t>(channels));
    for (int64_t c = 0; c < channels; ++c) {
        const int64_t source = (c % groups) * per_group + c / groups;
        map.source[static_cast<size_t>(c)] = {
            owner_of[static_cast<size_t>(source)],
            channel_of[static_cast<size_t>(source)]};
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
    const int64_t channels = static_cast<int64_t>(map.source.size());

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
        ctx.cpu.run_with_work(output.numel() * static_cast<int64_t>(sizeof(T)),
                              kMinParallelBytesPerThread, 0, outer * channels, [&](int64_t task) {
            const int64_t o = task / channels;
            const int64_t c = task % channels;
            const ChannelSource cs = map.source[static_cast<size_t>(c)];
            const size_t i = static_cast<size_t>(cs.input);
            const int64_t sc = cs.channel;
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
    // runs, which is a zip of the half vectors. f32 and f16 have the
    // interleave primitive; other dtypes take the scalar walk below.
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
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
                ctx.cpu.run_with_work(output.numel() * static_cast<int64_t>(sizeof(T)),
                                      kMinParallelBytesPerThread, 0, rows * width, [&](int64_t p) {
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

        // Four groups: output channel 4k+j reads group j at offset k, a 4x4
        // transpose per four offsets when each group's source range sits in one
        // input segment. The 4x4 transpose is f32-only.
        if constexpr (std::is_same_v<T, float>) {
        if (attrs.groups == 4 && channels % 4 == 0) {
            const int64_t per = channels / 4;
            Segment seg[4];
            bool contiguous = true;
            for (int64_t j = 0; j < 4; ++j) {
                if (!half_segment(in_channels, j * per, (j + 1) * per, seg[j])) {
                    contiguous = false;
                    break;
                }
            }
            if (contiguous) {
                const int64_t width = (rank >= 3) ? output.shape(rank - 2) : 1;
                int64_t rows = 1;
                for (int64_t d = 0; d + 2 < rank; ++d) {
                    rows *= output.shape(d);
                }
                const int64_t out_row = output.row_stride_elems();
                int64_t seg_row[4];
                int64_t seg_pixel[4];
                const T* seg_base[4];
                int64_t seg_off[4];
                for (int64_t j = 0; j < 4; ++j) {
                    const TensorView& in = inputs[seg[j].input];
                    seg_row[j] = in.row_stride_elems();
                    seg_pixel[j] = in.shape(rank - 1);
                    seg_base[j] = in_ptr[seg[j].input];
                    seg_off[j] = seg[j].start;
                }
                ctx.cpu.run_with_work(output.numel() * static_cast<int64_t>(sizeof(T)),
                                      kMinParallelBytesPerThread, 0, rows * width, [&](int64_t p) {
                    const int64_t r = p / width;
                    const int64_t col = p % width;
                    const T* g0 = seg_base[0] + r * seg_row[0] + col * seg_pixel[0] + seg_off[0];
                    const T* g1 = seg_base[1] + r * seg_row[1] + col * seg_pixel[1] + seg_off[1];
                    const T* g2 = seg_base[2] + r * seg_row[2] + col * seg_pixel[2] + seg_off[2];
                    const T* g3 = seg_base[3] + r * seg_row[3] + col * seg_pixel[3] + seg_off[3];
                    T* dst = out_ptr + r * out_row + col * channels;
                    int64_t k = 0;
                    for (; k + 4 <= per; k += 4) {
                        auto v0 = simd::v_load_f32x4(g0 + k);
                        auto v1 = simd::v_load_f32x4(g1 + k);
                        auto v2 = simd::v_load_f32x4(g2 + k);
                        auto v3 = simd::v_load_f32x4(g3 + k);
                        simd::v_transpose_4x4_f32x4(v0, v1, v2, v3);
                        simd::v_store(dst + 4 * k + 0, v0);
                        simd::v_store(dst + 4 * k + 4, v1);
                        simd::v_store(dst + 4 * k + 8, v2);
                        simd::v_store(dst + 4 * k + 12, v3);
                    }
                    for (; k < per; ++k) {
                        dst[4 * k + 0] = g0[k];
                        dst[4 * k + 1] = g1[k];
                        dst[4 * k + 2] = g2[k];
                        dst[4 * k + 3] = g3[k];
                    }
                });
                return;
            }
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
    const size_t n_inputs = inputs.size();
    int64_t in_row[8];
    int64_t in_pixel[8];
    if (n_inputs <= 8) {
        for (size_t i = 0; i < n_inputs; ++i) {
            in_row[i] = inputs[i].row_stride_elems();
            in_pixel[i] = inputs[i].shape(rank - 1);
        }
    }
    const ChannelSource* src_map = map.source.data();
    ctx.cpu.run_with_work(output.numel() * static_cast<int64_t>(sizeof(T)),
                          kMinParallelBytesPerThread, 0, spatial_rows * width, [&](int64_t p) {
        const int64_t r = p / width;
        const int64_t col = p % width;
        T* dst = out_ptr + r * out_row + col * channels;
        if (n_inputs <= 8) {
            const T* base[8];
            for (size_t i = 0; i < n_inputs; ++i) {
                base[i] = in_ptr[i] + r * in_row[i] + col * in_pixel[i];
            }
            for (int64_t c = 0; c < channels; ++c) {
                const ChannelSource src = src_map[c];
                dst[c] = base[src.input][src.channel];
            }
            return;
        }
        for (int64_t c = 0; c < channels; ++c) {
            const ChannelSource src = src_map[c];
            const TensorView& in = inputs[static_cast<size_t>(src.input)];
            dst[c] = in_ptr[static_cast<size_t>(src.input)]
                                 [r * in.row_stride_elems() + col * in.shape(rank - 1) +
                                  src.channel];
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
