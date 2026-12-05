/// @file channel_shuffle.cu
/// @brief CUDA ChannelShuffle — the grouped channel permutation, with the
///        branch concat fused in.
///
/// The CPU defines the contract and this file mirrors its two shapes. A
/// channel-first tensor copies one contiguous channel plane per output channel
/// (`outer × channels` planes, each `inner` elements); a channel-last one walks
/// pixels, gathering each output pixel's channel vector.
///
/// One kernel is launched per input rather than building a per-output-channel
/// owner table. Input i owns the concatenated source channels
/// [start, start + C_i), and a source channel `s` maps to exactly one output
/// channel `c = (s % per_group)·G + s / per_group`, so the input's geometry and
/// its `start` are the whole mapping — no table, and no cap on the input count.
///
/// The logical channel axis is 1 for a channel-first descriptor and the last
/// axis for a channel-last (NHWC/NDHWC) one, exactly as on the CPU. Every
/// movement dtype the CPU carries is dispatched through the same
/// `dispatch_move_dtype` set, so the kernels are bit-exact.

#include "move_common.cuh"
#include "nnops/ops/channel_shuffle.hpp"

#include <algorithm>

namespace nnops::backend::cuda {
namespace {

/// Channel-first: one block walks one output channel plane. `rows` rows of
/// `cols` elements start at the plane base and step by the row pitch, so a
/// padded row is copied the same way the CPU's per-row memcpy does.
template <class T>
__global__ void shuffle_planes_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                      int64_t planes, int64_t channels_in, int64_t cols,
                                      int64_t rows, int64_t src_outer, int64_t src_plane,
                                      int64_t src_row, int64_t dst_outer, int64_t dst_plane,
                                      int64_t dst_row, int64_t src_start, int64_t groups,
                                      int64_t per_group)
{
    for (int64_t plane = int64_t(blockIdx.x); plane < planes; plane += gridDim.x) {
        const int64_t o = plane / channels_in;
        const int64_t sc = plane - o * channels_in;
        const int64_t s = src_start + sc;
        const int64_t c = (s % per_group) * groups + s / per_group;
        const T* const sbase = src + o * src_outer + sc * src_plane;
        T* const dbase = dst + o * dst_outer + c * dst_plane;
        for (int64_t r = 0; r < rows; ++r) {
            const T* const sp = sbase + r * src_row;
            T* const dp = dbase + r * dst_row;
            for (int64_t col = int64_t(threadIdx.x); col < cols; col += blockDim.x) {
                dp[col] = sp[col];
            }
        }
    }
}

/// Channel-last: one thread gathers one (pixel, source channel) element. `p` is
/// the pixel over the leading axes, `r` the spatial row and `col` the position
/// inside it; the source channel axis is the innermost, so a pixel's step is the
/// input's own channel count.
template <class T>
__global__ void shuffle_pixels_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                      int64_t total, int64_t width, int64_t src_channels,
                                      int64_t dst_channels, int64_t src_row, int64_t dst_row,
                                      int64_t src_start, int64_t groups, int64_t per_group)
{
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t sc = i % src_channels;
        const int64_t p = i / src_channels;
        const int64_t r = p / width;
        const int64_t col = p - r * width;
        const int64_t s = src_start + sc;
        const int64_t c = (s % per_group) * groups + s / per_group;
        dst[r * dst_row + col * dst_channels + c] = src[r * src_row + col * src_channels + sc];
    }
}

template <class T>
Status shuffle_entry(const ChannelShuffleAttributes& attrs, TensorView& output,
                     std::span<const TensorView> inputs, cudaStream_t stream)
{
    const int64_t rank = output.rank();
    const bool channel_last = is_channel_last(output.layout());
    const int64_t axis = channel_last ? rank - 1 : 1;
    const int64_t channels = output.shape(axis);
    const int64_t per_group = channels / attrs.groups;

    int64_t start = 0;
    for (const TensorView& in : inputs) {
        const int64_t channels_in = in.shape(axis);
        if (!channel_last) {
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
            const int64_t planes = outer * channels_in;
            if (planes > 0 && cols > 0) {
                const unsigned grid = static_cast<unsigned>(
                    std::min<int64_t>(planes, int64_t(1) << 20));
                shuffle_planes_kernel<T><<<grid, kCudaBlockSize, 0, stream>>>(
                    in.ptr<T>(), output.ptr<T>(), planes, channels_in, cols, rows,
                    in.stride_elems(0), in.stride_elems(axis), in.row_stride_elems(),
                    output.stride_elems(0), output.stride_elems(axis),
                    output.row_stride_elems(), start, attrs.groups, per_group);
            }
        } else {
            const int64_t total = in.numel();
            const int64_t width = (rank >= 3) ? output.shape(rank - 2) : 1;
            if (total > 0 && width > 0) {
                const int64_t blocks = (total + kCudaBlockSize - 1) / kCudaBlockSize;
                const unsigned grid =
                    static_cast<unsigned>(std::min<int64_t>(blocks, int64_t(1) << 20));
                shuffle_pixels_kernel<T><<<grid, kCudaBlockSize, 0, stream>>>(
                    in.ptr<T>(), output.ptr<T>(), total, width, channels_in, channels,
                    in.row_stride_elems(), output.row_stride_elems(), start, attrs.groups,
                    per_group);
            }
        }
        start += channels_in;
    }
    return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
}

} // anonymous namespace

Status channel_shuffle_cuda(const ChannelShuffleAttributes& attrs, TensorView& output,
                            std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    return dispatch_move_dtype(inputs[0].data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        return shuffle_entry<T>(attrs, output, inputs, stream);
    });
}

} // namespace nnops::backend::cuda
