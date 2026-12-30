/// @file slice.cu
/// @brief CUDA Slice — the layout walk with a start folded into the base and a
///        step folded into the source stride.
///
/// `x[s:e:st]` on a listed axis moves the row base by `s` and multiplies that
/// axis's source stride by `st`; the output extent comes from the descriptor,
/// which already carries the ONNX clamp. Everything else — the other axes, the
/// pitch of a padded input, the vectorized row copy — is `move_common.cuh`.
///
/// A strided slice (st > 1) simply leaves the source run non-unit, so the copy
/// falls to the scalar path; the destination stays contiguous.
///
/// f32, f16, bf16, s8, u8, s32 and s64 in, out at the same dtype — the
/// whole-element set the CPU's movement kernels carry.

#include "move_common.cuh"
#include "nnops/ops/slice.hpp"

namespace nnops::backend::cuda {
namespace {

/// Last-axis slices of a compact channel-last tensor are a pitched row copy:
/// `rows` rows of `out_cols` elements, taken from an `in_cols`-wide source at
/// `start`. The generic movement kernel gives each row its own block, so a
/// 58-channel ShuffleNet slice leaves most of a 256-thread block idle (56
/// elements was copied by 15 vector lanes). Here a block is a (column lane x
/// row lane) tile over several rows, and the copy uses 16 B or 8 B words when
/// every row pointer stays aligned.
constexpr int kSliceRowLanesMax = 16;

struct SliceLaunch {
    dim3 grid;
    dim3 block;
};

inline SliceLaunch slice_launch(int64_t cols, int64_t rows) noexcept
{
    int col_lanes = 1;
    while (col_lanes < cols && col_lanes < kCudaBlockSize) {
        col_lanes <<= 1;
    }
    const int row_lanes = static_cast<int>(std::max<int64_t>(
        1, std::min<int64_t>({kCudaBlockSize / col_lanes, kSliceRowLanesMax, rows})));
    const dim3 block(static_cast<unsigned>(col_lanes), static_cast<unsigned>(row_lanes));
    const dim3 grid(
        static_cast<unsigned>(std::max<int64_t>(1, ceil_div(cols, col_lanes))),
        static_cast<unsigned>(std::max<int64_t>(
            1, std::min<int64_t>(ceil_div(rows, row_lanes), 65535))));
    return {grid, block};
}

template <class Word>
__global__ void slice_last_rows_kernel(const Word* __restrict__ src, Word* __restrict__ dst,
                                       int64_t rows, int64_t in_words, int64_t out_words,
                                       int64_t start_words)
{
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t col_stride = int64_t(gridDim.x) * blockDim.x;
    const int64_t row0 = int64_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const int64_t row_stride = int64_t(gridDim.y) * blockDim.y;
    for (int64_t r = row0; r < rows; r += row_stride) {
        const Word* const s = src + r * in_words + start_words;
        Word* const d = dst + r * out_words;
        for (int64_t c = col; c < out_words; c += col_stride) {
            d[c] = s[c];
        }
    }
}

template <class T>
Status slice_entry(const SliceAttributes& attrs, TensorView& output, const TensorView& input,
                   cudaStream_t stream)
{
    const int64_t rank = input.rank();
    const int64_t total = output.numel();
    if (total == 0) {
        return Status::ok;
    }

    int64_t dims[8], src_strides[8], dst_strides[8];
    fill_output_dims(output, dims);
    fill_view_strides(input, src_strides);
    fill_view_strides(output, dst_strides);

    // One axis, unit step, both sides dense: the slice is `outer` contiguous
    // runs, so it is a handful of copies and not a walk. The shifted-window
    // exports slice exactly like this before concatenating the two halves back.
    if (attrs.axes.size() == 1 && view_is_compact(input) && view_is_compact(output)) {
        int64_t ax = attrs.axes[0] < 0 ? attrs.axes[0] + rank : attrs.axes[0];
        const int64_t step = attrs.steps.empty() ? 1 : attrs.steps[0];
        if (ax >= 0 && ax < rank && step == 1) {
            int64_t s = attrs.starts[0];
            if (s < 0) {
                s += input.shape(ax);
            }
            s = std::clamp<int64_t>(s, 0, input.shape(ax));
            int64_t outer = 1;
            for (int64_t d = 0; d < ax; ++d) {
                outer *= output.shape(d);
            }
            const int64_t run = total / outer;
            if (outer <= 8 && static_cast<size_t>(run) * sizeof(T) >= (1u << 14)) {
                const int64_t src_slab = input.numel() / outer;
                const int64_t src_off = s * input.stride_elems(ax);
                for (int64_t o = 0; o < outer; ++o) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        output.ptr<T>() + o * run,
                        input.ptr<T>() + src_off + o * src_slab,
                        static_cast<size_t>(run) * sizeof(T),
                        cudaMemcpyDeviceToDevice, stream));
                }
                return Status::ok;
            }
            if (ax == rank - 1) {
                const int64_t out_cols = output.shape(rank - 1);
                const int64_t in_cols = input.shape(rank - 1);
                const int64_t rows = total / out_cols;
                const int64_t esz = static_cast<int64_t>(sizeof(T));
                const auto aligned = [](const void* p, int64_t bytes) {
                    return (reinterpret_cast<uintptr_t>(p) &
                            static_cast<uintptr_t>(bytes - 1)) == 0;
                };
                int word = 0;
                const int64_t candidates[2] = {16, 8};
                for (const int64_t bytes : candidates) {
                    if (((out_cols * esz) % bytes) == 0 &&
                        ((in_cols * esz) % bytes) == 0 &&
                        ((s * esz) % bytes) == 0 &&
                        aligned(input.ptr<T>(), bytes) &&
                        aligned(output.ptr<T>(), bytes)) {
                        word = static_cast<int>(bytes);
                        break;
                    }
                }
                if (word == 16) {
                    const int64_t in_words = in_cols * esz / 16;
                    const int64_t out_words = out_cols * esz / 16;
                    const int64_t start_words = s * esz / 16;
                    const SliceLaunch l = slice_launch(out_words, rows);
                    slice_last_rows_kernel<uint4><<<l.grid, l.block, 0, stream>>>(
                        reinterpret_cast<const uint4*>(input.ptr<T>()),
                        reinterpret_cast<uint4*>(output.ptr<T>()), rows, in_words, out_words,
                        start_words);
                    return cuda_launch_status();
                }
                if (word == 8) {
                    const int64_t in_words = in_cols * esz / 8;
                    const int64_t out_words = out_cols * esz / 8;
                    const int64_t start_words = s * esz / 8;
                    const SliceLaunch l = slice_launch(out_words, rows);
                    slice_last_rows_kernel<uint2><<<l.grid, l.block, 0, stream>>>(
                        reinterpret_cast<const uint2*>(input.ptr<T>()),
                        reinterpret_cast<uint2*>(output.ptr<T>()), rows, in_words, out_words,
                        start_words);
                    return cuda_launch_status();
                }
                const SliceLaunch l = slice_launch(out_cols, rows);
                slice_last_rows_kernel<T><<<l.grid, l.block, 0, stream>>>(
                    input.ptr<T>(), output.ptr<T>(), rows, in_cols, out_cols, s);
                return cuda_launch_status();
            }
        }
    }

    int64_t base = 0;
    for (size_t a = 0; a < attrs.axes.size(); ++a) {
        int64_t ax = attrs.axes[a] < 0 ? attrs.axes[a] + rank : attrs.axes[a];
        const int64_t n = input.shape(ax);
        int64_t s = attrs.starts[a];
        if (s < 0) {
            s += n;
        }
        s = std::clamp<int64_t>(s, 0, n);
        const int64_t step = (a < attrs.steps.size()) ? attrs.steps[a] : 1;
        base += s * input.stride_elems(ax);
        src_strides[ax] = input.stride_elems(ax) * step;
    }

    MovePlan p;
    p.rank = rank;
    p.src = make_move_layout(dims, src_strides);
    p.dst = make_move_layout(dims, dst_strides);
    p.src_base = base;
    p.cols = dims[rank - 1];
    p.rows = total / p.cols;
    p.src_step = src_strides[rank - 1];
    p.dst_step = dst_strides[rank - 1];
    p.dst_compact = view_is_compact(output);
    for (int d = 0; d < 8; ++d) {
        p.dims[d] = dims[d];
        p.src_strides[d] = src_strides[d];
    }
    return launch_move(input.ptr<T>(), output.ptr<T>(), p, stream);
}

} // anonymous namespace

Status slice_cuda(const SliceAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    return dispatch_move_dtype(inputs[0].data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        return slice_entry<T>(attrs, output, inputs[0], stream);
    });
}

} // namespace nnops::backend::cuda
