/// @file cumsum.cu
/// @brief CUDA implementation of cumulative sum along an axis.
///
/// Algorithm:
///   Decompose tensor along axis into upper (before axis) and lower (after axis)
///   dimension groups. Each independent scan vector has length dim(axis) and
///   is associated with a specific upper-slice-index and lower-element-index.
///
/// Grid:
///   One block per upper slice (upper_dim_count blocks).
///   Within each block, one thread per lower-dim position.
///   Each thread does a sequential scan along the axis.
///
/// Modes: exclusive/inclusive, forward/reverse.
///
/// Supports f32, f16 and bf16. Workspace: not used.

#include "cuda_common.cuh"
#include "nnops/ops/cumsum.hpp"
#include "nnops/detail/assert.hpp"

namespace nnops::backend::cuda {

// ============================================================
// CumSum CUDA kernel
// ============================================================

/// The axes before the scanned axis, with the input and output strides, so a
/// padded pitch or a sliced view offsets each slice like the CPU's
/// outer_offset walk.
struct CumsumWalk {
    int64_t rank = 0;
    int64_t dims[8] = {};
    int64_t in_stride[8] = {};
    int64_t out_stride[8] = {};
};

__device__ inline void cumsum_walk_offsets(const CumsumWalk& w, int64_t outer, int64_t& in_off,
                                           int64_t& out_off) noexcept
{
    in_off = 0;
    out_off = 0;
    int64_t rem = outer;
    for (int64_t d = w.rank - 1; d >= 0; --d) {
        const int64_t n = w.dims[d];
        const int64_t c = n > 0 ? rem % n : 0;
        rem = n > 0 ? rem / n : 0;
        in_off += c * w.in_stride[d];
        out_off += c * w.out_stride[d];
    }
}

template <typename T>
__global__ void
cumsum_kernel(const T* __restrict__ input, T* __restrict__ output,
              int64_t upper,           // outer slice count
              int64_t dim,             // axis size
              int64_t lower_dim_size,  // adjacent elements after axis
              int64_t in_axis_stride,  // stride_elems(axis) of input
              int64_t out_axis_stride, // stride_elems(axis) of output
              CumsumWalk walk, bool exclusive, bool reverse)
{
    for (int64_t outer = int64_t(blockIdx.x); outer < upper; outer += gridDim.x) {
        int64_t in_slice = 0;
        int64_t out_slice = 0;
        cumsum_walk_offsets(walk, outer, in_slice, out_slice);
        for (int64_t lower = int64_t(blockIdx.y) * blockDim.x + threadIdx.x;
             lower < lower_dim_size; lower += int64_t(gridDim.y) * blockDim.x) {
            const int64_t k0 = reverse ? dim - 1 : 0;
            const int64_t kstep = reverse ? -1 : 1;
            const int64_t istep = kstep * in_axis_stride;
            const int64_t ostep = kstep * out_axis_stride;
            int64_t iref = in_slice + k0 * in_axis_stride + lower;
            int64_t oref = out_slice + k0 * out_axis_stride + lower;
            float running = 0.0f;
            if (exclusive) {
                for (int64_t k = 0; k < dim; ++k) {
                    s_store(&output[oref], running);
                    running += s_load(&input[iref]);
                    iref += istep;
                    oref += ostep;
                }
            } else {
                for (int64_t k = 0; k < dim; ++k) {
                    running += s_load(&input[iref]);
                    s_store(&output[oref], running);
                    iref += istep;
                    oref += ostep;
                }
            }
        }
    }
}

// ============================================================
// Innermost-axis scan — one block per row
// ============================================================

/// Inclusive block scan across the per-thread chunk sums. 256 threads, so the
/// warp masks are full; `smem` holds one entry per warp.
__device__ inline float block_scan(float v, float* smem) noexcept
{
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned nwarps = (blockDim.x + 31u) >> 5;

#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float o = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= unsigned(off)) {
            v += o;
        }
    }
    if (lane == 31u) {
        smem[wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        float w = lane < nwarps ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float o = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= unsigned(off)) {
                w += o;
            }
        }
        if (lane < nwarps) {
            smem[lane] = w;
        }
    }
    __syncthreads();
    if (wid > 0) {
        v += smem[wid - 1];
    }
    return v;
}

/// The scan vector is one contiguous row (`axis_stride == 1`), so the block
/// splits it into per-thread chunks: each thread sums its chunk, the block scans
/// its chunk sums, then each thread re-walks its chunk from the exclusive prefix.
template <class T, bool Reverse>
__global__ void cumsum_row_kernel(const T* __restrict__ input, T* __restrict__ output,
                                  int64_t rows, int64_t dim, CumsumWalk walk, bool exclusive)
{
    __shared__ float warp_sums[kCudaBlockSize / kCudaWarpSize];
    const int64_t tid = int64_t(threadIdx.x);
    const int64_t nth = int64_t(blockDim.x);
    const int64_t chunk = (dim + nth - 1) / nth;

    for (int64_t row = int64_t(blockIdx.x); row < rows; row += gridDim.x) {
        int64_t in_row = 0;
        int64_t out_row = 0;
        cumsum_walk_offsets(walk, row, in_row, out_row);
        const T* const src = input + in_row;
        T* const dst = output + out_row;

        const int64_t begin = tid * chunk;
        const int64_t end = (begin < dim) ? (begin + chunk < dim ? begin + chunk : dim) : dim;

        float sum = 0.0f;
        for (int64_t t = begin; t < end; ++t) {
            const int64_t k = Reverse ? dim - 1 - t : t;
            sum += s_load(&src[k]);
        }
        const float incl = block_scan(sum, warp_sums);
        float running = incl - sum;

        for (int64_t t = begin; t < end; ++t) {
            const int64_t k = Reverse ? dim - 1 - t : t;
            if (exclusive) {
                s_store(&dst[k], running);
                running += s_load(&src[k]);
            } else {
                running += s_load(&src[k]);
                s_store(&dst[k], running);
            }
        }
        // The next row reuses the warp-sum scratch.
        __syncthreads();
    }
}

// ============================================================
// Host-side launcher
// ============================================================

template <typename T>
Status cumsum_cuda_impl(const CumSumAttributes& attrs, TensorView& output,
                        std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto& input = inputs[0];
    const int64_t rank = input.rank();
    if (rank <= 0) {
        return Status::invalid_argument;
    }

    int64_t axis = attrs.axis;
    if (axis < 0) {
        axis += rank;
    }
    if (axis < 0 || axis >= rank) {
        return Status::invalid_argument;
    }

    const int64_t dim = input.shape(axis);

    // Number of slices before the axis
    int64_t upper_dim_count = 1;
    for (int64_t i = 0; i < axis; ++i) {
        upper_dim_count *= input.shape(i);
    }

    // Size of the tail after the axis (each treated as an independent scan)
    int64_t lower_dim_size = 1;
    for (int64_t i = axis + 1; i < rank; ++i) {
        lower_dim_size *= input.shape(i);
    }

    // The lane walk adds the lower-dim index straight to the slice address, so
    // those axes have to be physically adjacent in both operands, as on the CPU.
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
    if (axis != rank - 1 &&
        (!lower_is_adjacent(input) || !lower_is_adjacent(output))) {
        return Status::unsupported;
    }

    if (dim == 0 || upper_dim_count == 0 || lower_dim_size == 0) {
        return Status::ok;
    }

    CumsumWalk walk;
    walk.rank = axis;
    for (int64_t d = 0; d < axis; ++d) {
        walk.dims[d] = input.shape(d);
        walk.in_stride[d] = input.stride_elems(d);
        walk.out_stride[d] = output.stride_elems(d);
    }
    const int64_t in_axis_stride = input.stride_elems(axis);
    const int64_t out_axis_stride = output.stride_elems(axis);

    cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    // The innermost axis is one contiguous run per outer slice, so a block can
    // scan it in parallel. Every other pose keeps the vector-of-scans form,
    // whose lower axis already supplies the parallelism.
    if (in_axis_stride == 1 && out_axis_stride == 1 && lower_dim_size == 1) {
        const unsigned grid =
            static_cast<unsigned>(std::min<int64_t>(upper_dim_count, int64_t(1) << 20));
        if (attrs.reverse) {
            cumsum_row_kernel<T, true><<<grid, kCudaBlockSize, 0, stream>>>(
                input.ptr<T>(), output.ptr<T>(), upper_dim_count, dim, walk, attrs.exclusive);
        } else {
            cumsum_row_kernel<T, false><<<grid, kCudaBlockSize, 0, stream>>>(
                input.ptr<T>(), output.ptr<T>(), upper_dim_count, dim, walk, attrs.exclusive);
        }
        return cuda_launch_status();
    }

    const int block_size = std::min(static_cast<int>(lower_dim_size), kCudaBlockSize);
    const int64_t lower_tiles = (lower_dim_size + block_size - 1) / block_size;
    const dim3 grid(static_cast<unsigned>(std::min<int64_t>(upper_dim_count, 65535)),
                    static_cast<unsigned>(std::min<int64_t>(lower_tiles, 65535)));

    cumsum_kernel<T><<<grid, block_size, 0, stream>>>(
        input.ptr<T>(), output.ptr<T>(), upper_dim_count, dim, lower_dim_size, in_axis_stride,
        out_axis_stride, walk, attrs.exclusive, attrs.reverse);
    return cuda_launch_status();
}

// ============================================================
// Entry point
// ============================================================

Status cumsum_cuda(const CumSumAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto dtype = inputs[0].data_type();
    switch (dtype) {
    case DataType::f32:
        return cumsum_cuda_impl<float>(attrs, output, inputs, ctx);
    case DataType::f16:
        return cumsum_cuda_impl<__half>(attrs, output, inputs, ctx);
    case DataType::bf16:
        return cumsum_cuda_impl<__nv_bfloat16>(attrs, output, inputs, ctx);
    default:
        return Status::unsupported;
    }
}

} // namespace nnops::backend::cuda
