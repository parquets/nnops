/// @file channel_shuffle.cu
/// @brief CUDA ChannelShuffle — the grouped channel permutation, with the
///        branch concat fused in.
///
/// The CPU defines the contract. A channel-first tensor copies one channel
/// plane per output channel; a channel-last one walks pixels and permutes each
/// pixel's channel vector. Both storage orders get a vector path:
///
///  - Channel-first: one block per plane, 16 B copies over the whole plane when
///    the rows are compact, else per-row vectors. The plane's source channel is
///    the only mapping arithmetic, so it costs two divisions per plane.
///
///  - Channel-last, groups > 1: a (channel lane × pixel lane) block. Adjacent
///    lanes read adjacent source channels, one 16 B vector per step, and the
///    output channel advances by an increment inside the vector, so the
///    per-element work is a store and a wrap test — no per-element division.
///
///  - Channel-last, groups == 2: the ShuffleNet case, where the two output
///    channels of a pair come from the two halves. It is a single launch: an
///    interleaving zip reads one 4/8 B run from each half and writes one 8/16 B
///    run of the destination, so both sides are coalesced and the output is
///    written whole rather than half a sector per launch. When either half
///    spans an input boundary the general per-input route takes the call.
///
/// `groups == 1` is a plain concat, so the mapping is the identity and the
/// general route becomes a vector copy. Every whole-element dtype the CPU's
/// movement kernels carry is dispatched through `dispatch_move_dtype`.

#include "move_common.cuh"
#include "nnops/ops/channel_shuffle.hpp"

#include <algorithm>
#include <vector>

namespace nnops::backend::cuda {
namespace {

constexpr int kShuffleLanes = 32;  ///< channel lanes per block row
constexpr int kShufflePixels = 8;  ///< pixel lanes (one block covers 8 pixels)
constexpr int kShuffleThreads = kShuffleLanes * kShufflePixels;

/// One contiguous run of the concatenated channel axis inside one input — the
/// CPU's Segment, so the fused-concat reading is the same on both backends.
struct Segment {
    size_t input = 0;
    int64_t start = 0; ///< channel inside that input
};

/// The single segment covering the concatenated channels [lo, hi), or false
/// when the range spans an input boundary.
bool half_segment(const std::vector<int64_t>& channels, int64_t lo, int64_t hi,
                  Segment& segment)
{
    int64_t start = 0;
    bool found = false;
    for (size_t i = 0; i < channels.size(); ++i) {
        const int64_t a = std::max(lo, start);
        const int64_t b = std::min(hi, start + channels[i]);
        if (a < b) {
            if (found) {
                return false;
            }
            found = true;
            segment = Segment{i, a - start};
        }
        start += channels[i];
    }
    return found;
}

/// 16 B copy of `n` elements when both ends are aligned, scalar otherwise.
template <class T>
__device__ inline void copy_flat(T* dst, const T* src, int64_t n, int64_t lane, int64_t nth)
{
    constexpr int64_t VEC = 16 / int64_t(sizeof(T));
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0) {
        const int64_t nvec = (n / VEC) * VEC;
        for (int64_t i = lane * VEC; i < nvec; i += nth * VEC) {
            *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
        }
        for (int64_t i = nvec + lane; i < n; i += nth) {
            dst[i] = src[i];
        }
        return;
    }
    for (int64_t i = lane; i < n; i += nth) {
        dst[i] = src[i];
    }
}

// ============================================================
// Channel-first: one block per output channel plane
// ============================================================

template <class T>
__global__ void shuffle_planes_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                      int64_t planes, int64_t channels_in, int64_t cols,
                                      int64_t rows, int64_t src_outer, int64_t src_plane,
                                      int64_t src_row, int64_t dst_outer, int64_t dst_plane,
                                      int64_t dst_row, int64_t src_start, int64_t groups,
                                      int64_t per_group, bool compact)
{
    const int64_t lane = int64_t(threadIdx.x);
    const int64_t nth = int64_t(blockDim.x);

    for (int64_t plane = int64_t(blockIdx.x); plane < planes; plane += gridDim.x) {
        const int64_t o = plane / channels_in;
        const int64_t sc = plane - o * channels_in;
        const int64_t s = src_start + sc;
        const int64_t c = (s % per_group) * groups + s / per_group;
        const T* const sbase = src + o * src_outer + sc * src_plane;
        T* const dbase = dst + o * dst_outer + c * dst_plane;

        if (compact && rows > 0) {
            copy_flat<T>(dbase, sbase, rows * cols, lane, nth);
            continue;
        }
        for (int64_t r = 0; r < rows; ++r) {
            if (((reinterpret_cast<uintptr_t>(dbase + r * dst_row) |
                  reinterpret_cast<uintptr_t>(sbase + r * src_row)) &
                 15u) == 0) {
                constexpr int64_t VEC = 16 / int64_t(sizeof(T));
                const int64_t nvec = (cols / VEC) * VEC;
                for (int64_t i = lane * VEC; i < nvec; i += nth * VEC) {
                    *reinterpret_cast<uint4*>(dbase + r * dst_row + i) =
                        *reinterpret_cast<const uint4*>(sbase + r * src_row + i);
                }
                for (int64_t i = nvec + lane; i < cols; i += nth) {
                    dbase[r * dst_row + i] = sbase[r * src_row + i];
                }
            } else {
                for (int64_t i = lane; i < cols; i += nth) {
                    dbase[r * dst_row + i] = sbase[r * src_row + i];
                }
            }
        }
    }
}

// ============================================================
// Channel-last: pixel walk, channel lanes, no per-element division
// ============================================================

template <class T>
__global__ void shuffle_pixels_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                      int64_t spatial_rows, int64_t width, int64_t channels_in,
                                      int64_t channels_out, int64_t src_row, int64_t dst_row,
                                      int64_t src_start, int64_t groups, int64_t per_group)
{
    constexpr int64_t VEC = 16 / int64_t(sizeof(T));
    constexpr int64_t kChanStep = int64_t(kShuffleLanes) * VEC;
    const int64_t lane = int64_t(threadIdx.x);
    const int64_t pixel_lane = int64_t(threadIdx.y);

    for (int64_t r = int64_t(blockIdx.y); r < spatial_rows; r += gridDim.y) {
        for (int64_t col = int64_t(blockIdx.x) * kShufflePixels + pixel_lane; col < width;
             col += int64_t(gridDim.x) * kShufflePixels) {
            const T* const sp = src + r * src_row + col * channels_in;
            T* const dp = dst + r * dst_row + col * channels_out;

            if (groups == 1) {
                copy_flat<T>(dp, sp, channels_in, lane, kShuffleLanes);
                continue;
            }

            int64_t sc = lane * VEC;
            for (; sc + VEC <= channels_in; sc += kChanStep) {
                const int64_t s = src_start + sc;
                int64_t residue = s % per_group;
                int64_t quotient = s / per_group;
                if ((reinterpret_cast<uintptr_t>(sp + sc) & 15u) == 0) {
                    alignas(16) T buf[VEC];
                    *reinterpret_cast<uint4*>(buf) =
                        *reinterpret_cast<const uint4*>(sp + sc);
#pragma unroll
                    for (int64_t j = 0; j < VEC; ++j) {
                        dp[residue * groups + quotient] = buf[j];
                        if (++residue == per_group) {
                            residue = 0;
                            ++quotient;
                        }
                    }
                } else {
#pragma unroll
                    for (int64_t j = 0; j < VEC; ++j) {
                        dp[residue * groups + quotient] = sp[sc + j];
                        if (++residue == per_group) {
                            residue = 0;
                            ++quotient;
                        }
                    }
                }
            }
            for (; sc < channels_in; ++sc) {
                const int64_t s = src_start + sc;
                dp[(s % per_group) * groups + s / per_group] = sp[sc];
            }
        }
    }
}

// ============================================================
// Channel-last, groups == 2: interleave the two halves
// ============================================================

/// One channel-lane row and one pixel-lane row. A lane owns `PAIR = 2` pairs
/// (four output channels): one 8 B load from each half for a 4-byte element,
/// one 4 B load for a 2-byte one, and one whole-vector store of the interleaved
/// pair. The destination store is what makes this worth a launch of its own:
/// the two halves land in one 8/16 B run instead of two half-filled sectors.
template <class T>
__global__ void shuffle_zip_kernel(const T* __restrict__ a, int64_t a_row, int64_t a_pix,
                                   int64_t a_start, const T* __restrict__ b, int64_t b_row,
                                   int64_t b_pix, int64_t b_start, T* __restrict__ dst,
                                   int64_t dst_row, int64_t channels_out, int64_t per_group,
                                   int64_t spatial_rows, int64_t width)
{
    constexpr int64_t ESZ = int64_t(sizeof(T));
    constexpr int64_t PAIR = 2;
    constexpr int64_t kPairStep = int64_t(kShuffleLanes) * PAIR;

    const int64_t lane = int64_t(threadIdx.x);
    const int64_t pixel_lane = int64_t(threadIdx.y);

    for (int64_t r = int64_t(blockIdx.y); r < spatial_rows; r += gridDim.y) {
        for (int64_t col = int64_t(blockIdx.x) * kShufflePixels + pixel_lane; col < width;
             col += int64_t(gridDim.x) * kShufflePixels) {
            const T* const ap = a + r * a_row + col * a_pix + a_start;
            const T* const bp = b + r * b_row + col * b_pix + b_start;
            T* const dp = dst + r * dst_row + col * channels_out;

            int64_t i = lane * PAIR;
            if constexpr (ESZ == 4) {
                for (; i + PAIR <= per_group; i += kPairStep) {
                    T* const d = dp + 2 * i;
                    if (((reinterpret_cast<uintptr_t>(d) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(ap + i) |
                          reinterpret_cast<uintptr_t>(bp + i)) &
                         7u) == 0) {
                        const uint2 va = *reinterpret_cast<const uint2*>(ap + i);
                        const uint2 vb = *reinterpret_cast<const uint2*>(bp + i);
                        *reinterpret_cast<uint4*>(d) = make_uint4(va.x, vb.x, va.y, vb.y);
                    } else {
                        for (int64_t j = 0; j < PAIR; ++j) {
                            d[2 * j] = ap[i + j];
                            d[2 * j + 1] = bp[i + j];
                        }
                    }
                }
            } else if constexpr (ESZ == 2) {
                for (; i + PAIR <= per_group; i += kPairStep) {
                    T* const d = dp + 2 * i;
                    if (((reinterpret_cast<uintptr_t>(d) & 7u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(ap + i) |
                          reinterpret_cast<uintptr_t>(bp + i)) &
                         3u) == 0) {
                        const uint32_t va = *reinterpret_cast<const uint32_t*>(ap + i);
                        const uint32_t vb = *reinterpret_cast<const uint32_t*>(bp + i);
                        // Four 16-bit lanes: a0 b0 a1 b1.
                        *reinterpret_cast<uint2*>(d) =
                            make_uint2((va & 0xFFFFu) | ((vb & 0xFFFFu) << 16),
                                       (va >> 16) | ((vb >> 16) << 16));
                    } else {
                        for (int64_t j = 0; j < PAIR; ++j) {
                            d[2 * j] = ap[i + j];
                            d[2 * j + 1] = bp[i + j];
                        }
                    }
                }
            } else {
                for (; i + PAIR <= per_group; i += kPairStep) {
                    for (int64_t j = 0; j < PAIR; ++j) {
                        dp[2 * (i + j)] = ap[i + j];
                        dp[2 * (i + j) + 1] = bp[i + j];
                    }
                }
            }
            // Pairs the vector loop did not cover: one pair per lane step.
            for (; i < per_group; i += kShuffleLanes) {
                dp[2 * i] = ap[i];
                dp[2 * i + 1] = bp[i];
            }
        }
    }
}

// ============================================================
// Entry
// ============================================================

template <class T>
Status shuffle_entry(const ChannelShuffleAttributes& attrs, TensorView& output,
                     std::span<const TensorView> inputs, cudaStream_t stream)
{
    const int64_t rank = output.rank();
    const bool channel_last = is_channel_last(output.layout());
    const int64_t axis = channel_last ? rank - 1 : 1;
    const int64_t channels = output.shape(axis);
    const int64_t per_group = channels / attrs.groups;

    if (channel_last) {
        const int64_t spatial_rows = output.total_rows();
        const int64_t width = (rank >= 3) ? output.shape(rank - 2) : 1;
        const int64_t out_row = output.row_stride_elems();

        // groups == 2 with each half inside one input: one interleaving launch.
        if (attrs.groups == 2 && channels % 2 == 0) {
            std::vector<int64_t> in_channels(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                in_channels[i] = inputs[i].shape(axis);
            }
            Segment a_seg;
            Segment b_seg;
            if (half_segment(in_channels, 0, per_group, a_seg) &&
                half_segment(in_channels, per_group, channels, b_seg)) {
                const TensorView& av = inputs[a_seg.input];
                const TensorView& bv = inputs[b_seg.input];
                const int64_t gx = (width + kShufflePixels - 1) / kShufflePixels;
                const dim3 grid(unsigned(std::min<int64_t>(gx, 65535)),
                                unsigned(std::min<int64_t>(spatial_rows, 65535)), 1);
                shuffle_zip_kernel<T><<<grid, dim3(kShuffleLanes, kShufflePixels), 0, stream>>>(
                    av.ptr<T>(), av.row_stride_elems(), av.shape(rank - 1), a_seg.start,
                    bv.ptr<T>(), bv.row_stride_elems(), bv.shape(rank - 1), b_seg.start,
                    output.ptr<T>(), out_row, channels, per_group, spatial_rows, width);
                return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
            }
        }

        // General route: one launch per input, the input's geometry and start
        // are the whole mapping.
        int64_t start = 0;
        const dim3 block(kShuffleLanes, kShufflePixels, 1);
        const unsigned gx = unsigned(std::min<int64_t>(
            (width + kShufflePixels - 1) / kShufflePixels, 65535));
        const unsigned gy = unsigned(std::min<int64_t>(spatial_rows, 65535));
        for (const TensorView& in : inputs) {
            const int64_t channels_in = in.shape(axis);
            if (channels_in > 0 && spatial_rows > 0 && width > 0) {
                shuffle_pixels_kernel<T><<<dim3(gx, gy), block, 0, stream>>>(
                    in.ptr<T>(), output.ptr<T>(), spatial_rows, width, channels_in, channels,
                    in.row_stride_elems(), out_row, start, attrs.groups, per_group);
            }
            start += channels_in;
        }
        return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
    }

    // Channel-first: one launch per input, one block per plane.
    int64_t start = 0;
    for (const TensorView& in : inputs) {
        const int64_t channels_in = in.shape(axis);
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
        const int64_t src_row = in.row_stride_elems();
        const int64_t dst_row = output.row_stride_elems();
        const bool compact = src_row == cols && dst_row == cols;
        const int64_t planes = outer * channels_in;
        if (planes > 0 && cols > 0) {
            const unsigned grid =
                static_cast<unsigned>(std::min<int64_t>(planes, int64_t(1) << 20));
            shuffle_planes_kernel<T><<<grid, kShuffleThreads, 0, stream>>>(
                in.ptr<T>(), output.ptr<T>(), planes, channels_in, cols, rows,
                in.stride_elems(0), in.stride_elems(axis), src_row, output.stride_elems(0),
                output.stride_elems(axis), dst_row, start, attrs.groups, per_group, compact);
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
