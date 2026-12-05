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

template <typename T>
__global__ void
cumsum_kernel(const T* __restrict__ input, T* __restrict__ output,
              int64_t dim,            // axis size
              int64_t lower_dim_size, // elements after axis (treated as vector tail)
              int64_t axis_stride,    // stride_elems(axis)
              bool exclusive, bool reverse)
{
    // Each block: one outer slice
    // Each thread: one lower-dim position, walking the slice in block strides
    // where the tail is wider than the block.
    const int outer = blockIdx.x;

    // The slice spans `dim` axis steps, each `axis_stride` elements apart, so its
    // start steps by dim × the axis stride — not by the lower-dim width, which is
    // the same only for a dense row.
    const int64_t slice_start = outer * dim * axis_stride;

    // The lower axis is independent per position, and on a wide one it is the
    // only parallelism there is: [1024, 4096] along axis 0 used to run as one
    // block of 256 threads and 1.3 ms. `blockIdx.y` splits it without touching
    // the arithmetic, so every scan keeps its exact order.
    for (int64_t lower = int64_t(blockIdx.y) * blockDim.x + threadIdx.x; lower < lower_dim_size;
         lower += int64_t(gridDim.y) * blockDim.x) {
        if (!reverse) {
            // ---- Forward cumulative sum ----
            if (exclusive) {
                // output[0] = 0, output[i] += input[i-1], running sum tracks input
                float running = 0.0f;
                for (int64_t k = 0; k < dim; ++k) {
                    int64_t idx = slice_start + k * axis_stride + lower;
                    float val = running; // exclusive: does not include current element
                    s_store(&output[idx], val);
                    running += s_load(&input[idx]); // add current to running sum
                }
            } else {
                // output[i] = sum(input[0..i])
                float running = 0.0f;
                for (int64_t k = 0; k < dim; ++k) {
                    int64_t idx = slice_start + k * axis_stride + lower;
                    running += s_load(&input[idx]);
                    s_store(&output[idx], running);
                }
            }
        } else {
            // ---- Reverse cumulative sum ----
            if (exclusive) {
                // output[dim-1] = 0, output[i] += input[i+1], running sum tracks input
                float running = 0.0f;
                for (int64_t k = dim - 1; k >= 0; --k) {
                    int64_t idx = slice_start + k * axis_stride + lower;
                    float val = running; // exclusive: does not include current element
                    s_store(&output[idx], val);
                    running += s_load(&input[idx]); // add current to running sum
                }
            } else {
                // output[i] = sum(input[i..dim-1])
                float running = 0.0f;
                for (int64_t k = dim - 1; k >= 0; --k) {
                    int64_t idx = slice_start + k * axis_stride + lower;
                    running += s_load(&input[idx]);
                    s_store(&output[idx], running);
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
/// those sums, then each thread re-walks its chunk from the exclusive prefix.
/// The old form put one thread on the whole row -- a 1024x4096 scan was 1024
/// live threads on the device -- which is what the parallel cut removes.
template <class T, bool Reverse>
__global__ void cumsum_row_kernel(const T* __restrict__ input, T* __restrict__ output,
                                  int64_t rows, int64_t dim, bool exclusive)
{
    __shared__ float warp_sums[kCudaBlockSize / kCudaWarpSize];
    const int64_t tid = int64_t(threadIdx.x);
    const int64_t nth = int64_t(blockDim.x);
    const int64_t chunk = (dim + nth - 1) / nth;

    for (int64_t row = int64_t(blockIdx.x); row < rows; row += gridDim.x) {
        const T* const src = input + row * dim;
        T* const dst = output + row * dim;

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
void cumsum_cuda_impl(const CumSumAttributes& attrs, TensorView& output,
                      std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const int64_t rank = input.rank();
    NNOPS_ASSERT(rank >= 1);

    int64_t axis = attrs.axis;
    if (axis < 0)
        axis += rank;
    NNOPS_ASSERT(axis >= 0 && axis < rank);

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

    const int64_t axis_stride = input.stride_elems(axis);

    cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    // The innermost axis is one contiguous run per outer slice, so a block can
    // scan it in parallel. Every other pose keeps the vector-of-scans form,
    // whose lower axis already supplies the parallelism.
    if (axis_stride == 1 && lower_dim_size == 1) {
        const unsigned grid =
            static_cast<unsigned>(std::min<int64_t>(upper_dim_count, int64_t(1) << 20));
        if (attrs.reverse) {
            cumsum_row_kernel<T, true><<<grid, kCudaBlockSize, 0, stream>>>(
                input.ptr<T>(), output.ptr<T>(), upper_dim_count, dim, attrs.exclusive);
        } else {
            cumsum_row_kernel<T, false><<<grid, kCudaBlockSize, 0, stream>>>(
                input.ptr<T>(), output.ptr<T>(), upper_dim_count, dim, attrs.exclusive);
        }
        return;
    }

    const int block_size = std::min(static_cast<int>(lower_dim_size), kCudaBlockSize);
    const int64_t lower_tiles = (lower_dim_size + block_size - 1) / block_size;
    const dim3 grid(static_cast<unsigned>(std::min<int64_t>(upper_dim_count, 65535)),
                    static_cast<unsigned>(std::min<int64_t>(lower_tiles, 65535)));

    cumsum_kernel<<<grid, block_size, 0, stream>>>(input.ptr<T>(), output.ptr<T>(), dim,
                                                   lower_dim_size, axis_stride, attrs.exclusive,
                                                   attrs.reverse);
}

// ============================================================
// Entry point
// ============================================================

Status cumsum_cuda(const CumSumAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto dtype = inputs[0].data_type();
    switch (dtype) {
    case DataType::f32:
        cumsum_cuda_impl<float>(attrs, output, inputs, ctx);
        return Status::ok;
    case DataType::f16:
        cumsum_cuda_impl<__half>(attrs, output, inputs, ctx);
        return Status::ok;
    case DataType::bf16:
        cumsum_cuda_impl<__nv_bfloat16>(attrs, output, inputs, ctx);
        return Status::ok;
    default:
        return Status::unsupported;
    }
    return Status::ok;
}

} // namespace nnops::backend::cuda
