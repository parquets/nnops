/// @file softmax.cu
/// @brief CUDA implementation of softmax / log-softmax.
///
/// Algorithm (per row, mirrors CPU path exactly):
///   1. ReduceMax — block-level max reduction via shared memory → max_val.
///   2. ComputeSumExp — exp(x - max) reduction + sum; for non-log non-add_to
///      exp values are stored to output buffer to avoid recomputation.
///   3. Normalize — softmax: stored exp * inv_sum or recompute;
///      log_softmax: (x - max) - log(sum).
///
/// Pass 1 writes the row to shared memory when `row_resident_worth` keeps it
/// resident — the float row plus the reduction scratch fits under
/// kCudaSmemBudget and the row is large enough that the later passes would have
/// missed L1 — so passes 2 and 3 read it there rather than from global memory:
/// the op's traffic drops from three reads and two writes to one read and one
/// write per element, and the recompute the two paths share stays as it is. A
/// row that fails either test keeps the global walk.
///
/// The contiguous path moves a 128-bit lane per step (4 elements for f32, 8 for a
/// 2-byte dtype) whenever the row base is 16 B aligned, and the scalar loop covers
/// the tail and any unaligned row.
///
/// Temperature divides the *shifted* logits, `exp((x - max) * (1/T))`, with the max
/// taken on the raw ones — the CPU route's placement, not the algebraically equal
/// `exp(x/T - max/T)`, so the two agree past the last bit.
///
/// Two paths, chosen by where the normalization axis sits in memory (mirrors
/// the CPU backend), over NHWC/NDHWC layouts:
///   - The axis is the innermost axis of the storage (NHWC's C, or the
///     only dim of a rank-1 tensor): every group is D contiguous elements, one
///     block per group (softmax_kernel).
///   - Every other axis: reference-style outer/D/inner decomposition with
///     strided access (softmax_general_kernel).
///
/// Channel-packed layouts are refused by the operator, so no location is
/// `pack`-scaled: stride_elems() is the physical stride.
///
/// Supports f32, f16 and bf16. Workspace: not used.

#include "cuda_common.cuh"
#include "nnops/ops/softmax.hpp"
#include "nnops/detail/assert.hpp"

namespace nnops::backend::cuda {

// ============================================================
// Block-wide reduction over the shared float array
// ============================================================

/// Folds the block's shared array down to slot 0. Each round merges the upper
/// half of the live region into the lower one and, when the live count is odd,
/// the last element into slot 0 too. Halving a *stride* instead (the usual s/2
/// loop) never touches that last element, so a block whose size is not a power
/// of two silently drops it — a 37-wide row gives a 37-thread block, and the
/// element at index 36 never joins the max or the sum. The trailing barrier
/// leaves the array free for the next pass.
template <bool IsMax> __device__ inline float block_reduce(float* smem, float v)
{
    const int tid = threadIdx.x;
    const int n_threads = blockDim.x;

    smem[tid] = v;
    __syncthreads();

    for (int n = n_threads; n > 1; n >>= 1) {
        const int half = n >> 1;
        if (tid < half) {
            if (IsMax) {
                if (smem[tid + half] > smem[tid]) {
                    smem[tid] = smem[tid + half];
                }
            } else {
                smem[tid] += smem[tid + half];
            }
        }
        if (tid == 0 && (n & 1) != 0) {
            if (IsMax) {
                if (smem[n - 1] > smem[0]) {
                    smem[0] = smem[n - 1];
                }
            } else {
                smem[0] += smem[n - 1];
            }
        }
        __syncthreads();
    }

    const float result = smem[0];
    __syncthreads();
    return result;
}

// ============================================================
// Softmax CUDA kernel — single block per row, contiguous tail
// ============================================================

/// Row-resident variant: when the whole row fits in shared memory the first pass
/// leaves it there, so the later passes read shared memory instead of the row
/// again — one global read and one global write instead of three reads and two
/// writes. A row too long for the budget keeps the global form, which is the same
/// script with every `row` dereference replaced by a global one.
template <typename T>
__global__ void softmax_kernel(const T* __restrict__ input, T* __restrict__ output,
                               int64_t num_rows, int64_t norm_size,
                               int64_t in_group_stride, // elements between consecutive input groups
                               int64_t out_group_stride, // and between consecutive output groups
                               bool log_softmax, bool row_resident, float inv_t)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    extern __shared__ float shared_buf[];

    // The row, when it is resident, then the reduction scratch — the scratch is
    // needed either way, so it sits past the row rather than before it.
    float* row = row_resident ? shared_buf : nullptr;
    float* smem = shared_buf + (row_resident ? norm_size : 0);

    const int tid = threadIdx.x;
    const int blk = blockIdx.x;

    if (blk >= num_rows)
        return;

    const T* x_row = input + blk * in_group_stride;
    T* y_row = output + blk * out_group_stride;

    // An unaligned row (2-byte dtype, odd width) and its tail walk scalars.
    const int64_t vec_end = aligned16(x_row, y_row) ? (norm_size / VEC) * VEC : 0;

    // ============================================================
    // Pass 1 — Block-level max reduction, row into smem when resident
    // ============================================================

    float max_val = -std::numeric_limits<float>::infinity();

    for (int64_t i = tid * VEC; i < vec_end; i += int64_t(blockDim.x) * VEC) {
        float v[VEC];
        load_channels<T, VEC>(&x_row[i], v);
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            max_val = fmaxf(max_val, v[k]);
        }
        if (row != nullptr) {
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                row[i + k] = v[k];
            }
        }
    }
    for (int64_t i = vec_end + tid; i < norm_size; i += blockDim.x) {
        const float x = s_load(&x_row[i]);
        max_val = fmaxf(max_val, x);
        if (row != nullptr) {
            row[i] = x;
        }
    }

    max_val = block_reduce<true>(smem, max_val);

    // ============================================================
    // Pass 2 — Sum of exp(x - max)
    // ============================================================
    // A row that is not resident writes the exp values to the output now and
    // scales them in pass 3; a resident one keeps them in smem, and one that is
    // log-softmax keeps the raw values, since pass 3 needs them.

    const bool store_exp = !log_softmax;

    float sum_exp = 0.0f;

    for (int64_t i = tid * VEC; i < vec_end; i += int64_t(blockDim.x) * VEC) {
        float v[VEC];
        if (row != nullptr) {
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] = row[i + k];
            }
        } else {
            load_channels<T, VEC>(&x_row[i], v);
        }
        float e[VEC];
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            e[k] = expf((v[k] - max_val) * inv_t);
            sum_exp += e[k];
        }
        if (store_exp) {
            if (row != nullptr) {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    row[i + k] = e[k];
                }
            } else {
                store_channels<T, VEC>(&y_row[i], e);
            }
        }
    }
    for (int64_t i = vec_end + tid; i < norm_size; i += blockDim.x) {
        const float x = (row != nullptr) ? row[i] : s_load(&x_row[i]);
        const float e = expf((x - max_val) * inv_t);
        if (store_exp) {
            if (row != nullptr) {
                row[i] = e;
            } else {
                s_store(&y_row[i], e);
            }
        }
        sum_exp += e;
    }

    sum_exp = block_reduce<false>(smem, sum_exp);

    // ============================================================
    // Pass 3 — Normalize
    // ============================================================

    if (log_softmax) {
        const float log_sum = logf(sum_exp);

        for (int64_t i = tid * VEC; i < vec_end; i += int64_t(blockDim.x) * VEC) {
            float v[VEC];
            if (row != nullptr) {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] = row[i + k];
                }
            } else {
                load_channels<T, VEC>(&x_row[i], v);
            }
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] = (v[k] - max_val) * inv_t - log_sum;
            }
            store_channels<T, VEC>(&y_row[i], v);
        }
        for (int64_t i = vec_end + tid; i < norm_size; i += blockDim.x) {
            const float x = (row != nullptr) ? row[i] : s_load(&x_row[i]);
            s_store(&y_row[i], (x - max_val) * inv_t - log_sum);
        }
    } else {
        const float inv_sum = 1.0f / sum_exp;

        for (int64_t i = tid * VEC; i < vec_end; i += int64_t(blockDim.x) * VEC) {
            float v[VEC];
            if (row != nullptr) {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] = row[i + k];
                }
            } else {
                // Not resident: pass 2 left the exp values in the output.
                load_channels<T, VEC>(&y_row[i], v);
            }
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] *= inv_sum;
            }
            store_channels<T, VEC>(&y_row[i], v);
        }
        for (int64_t i = vec_end + tid; i < norm_size; i += blockDim.x) {
            const float e = (row != nullptr) ? row[i] : s_load(&y_row[i]);
            s_store(&y_row[i], e * inv_sum);
        }
    }
}

// ============================================================
// General axis softmax
//
// The axis is not the storage-innermost one, so a normalization group is D
// elements at a constant stride. Each block takes one group, and the group's
// two offsets are decoded from the view's own strides: the axes before the
// softmax axis are one odometer, the axes after it another, and each is read
// once per block. The old form built both tables on the host and copied them
// in with a cudaMalloc/cudaFree pair per call, which cost more than the
// softmax of a 64x4096x64 tensor did.
// ============================================================

/// One side of the group decomposition: the axes before (or after) the softmax
/// axis, fastest last, with the strides of both operands.
struct GroupWalk {
    int64_t rank = 0;
    int64_t dims[8] = {};
    int64_t in_stride[8] = {};
    int64_t out_stride[8] = {};
};

__device__ __forceinline__ int64_t group_offset_in(const GroupWalk& w, int64_t flat) noexcept
{
    int64_t off = 0;
    for (int64_t d = w.rank - 1; d >= 0; --d) {
        const int64_t n = w.dims[d];
        off += (flat % n) * w.in_stride[d];
        flat /= n;
    }
    return off;
}

__device__ __forceinline__ int64_t group_offset_out(const GroupWalk& w, int64_t flat) noexcept
{
    int64_t off = 0;
    for (int64_t d = w.rank - 1; d >= 0; --d) {
        const int64_t n = w.dims[d];
        off += (flat % n) * w.out_stride[d];
        flat /= n;
    }
    return off;
}

template <typename T>
__global__ void softmax_general_kernel(const T* __restrict__ input, T* __restrict__ output,
                                       int64_t groups, int64_t inner_total, int64_t D,
                                       int64_t in_axis_stride, int64_t out_axis_stride,
                                       GroupWalk outer, GroupWalk inner, bool log_softmax,
                                       bool row_resident, float inv_t)
{
    extern __shared__ float shared_buf[];
    float* row = row_resident ? shared_buf : nullptr;
    float* smem = shared_buf + (row_resident ? D : 0);

    const int tid = threadIdx.x;

    for (int64_t g = blockIdx.x; g < groups; g += gridDim.x) {
        const int64_t oi = g / inner_total;
        const int64_t ii = g - oi * inner_total;

        const int64_t base = group_offset_in(outer, oi);
        const int64_t inner_off = group_offset_in(inner, ii);
        const int64_t y_base = group_offset_out(outer, oi);
        const int64_t y_inner_off = group_offset_out(inner, ii);

        // ---- Pass 1: find max, and hold the row when it fits ----
        float max_val = -std::numeric_limits<float>::infinity();
        for (int64_t k = tid; k < D; k += blockDim.x) {
            const float x = s_load(&input[base + inner_off + k * in_axis_stride]);
            max_val = fmaxf(max_val, x);
            if (row != nullptr) {
                row[k] = x;
            }
        }

        max_val = block_reduce<true>(smem, max_val);

        // ---- Pass 2: sum of exp(x - max) ----
        // A non-resident row writes its exp values to the output here, and pass 3
        // scales those instead of computing the exponential a second time.
        float sum_exp = 0.0f;
        for (int64_t k = tid; k < D; k += blockDim.x) {
            const float x =
                (row != nullptr) ? row[k] : s_load(&input[base + inner_off + k * in_axis_stride]);
            const float e = expf((x - max_val) * inv_t);
            if (row != nullptr) {
                if (!log_softmax) {
                    row[k] = e;
                }
            } else if (!log_softmax) {
                s_store(&output[y_base + y_inner_off + k * out_axis_stride], e);
            }
            sum_exp += e;
        }

        sum_exp = block_reduce<false>(smem, sum_exp);

        // ---- Pass 3: normalize ----
        if (log_softmax) {
            const float log_sum = logf(sum_exp);
            for (int64_t k = tid; k < D; k += blockDim.x) {
                const int64_t off = base + inner_off + k * in_axis_stride;
                const int64_t y_off = y_base + y_inner_off + k * out_axis_stride;
                const float x = (row != nullptr) ? row[k] : s_load(&input[off]);
                s_store(&output[y_off], (x - max_val) * inv_t - log_sum);
            }
        } else {
            const float inv_sum = 1.0f / sum_exp;
            for (int64_t k = tid; k < D; k += blockDim.x) {
                const int64_t y_off = y_base + y_inner_off + k * out_axis_stride;
                const float e = (row != nullptr) ? row[k] : s_load(&output[y_off]);
                s_store(&output[y_off], e * inv_sum);
            }
        }
    }
}

// ============================================================
// Inner-axis softmax — compact [outer][D][inner] layouts
//
// The general kernel parallelizes across the softmax axis inside one block,
// one thread per group, so a warp reads D addresses one axis stride apart: for
// an NHWC tensor with the norm axis in front of the channel axis that is one
// 4-byte element per 256-byte line and a fifth of the bandwidth. When both
// views are compact the layout is exactly [outer][D][inner], so this kernel
// puts a warp's lanes on adjacent inner columns and splits D across the
// block's thread.y axis. Every global access is then a contiguous run, the
// per-column max and sum fold across thread.y through a tiny shared array, and
// an online (running max, rescaled sum) pass leaves only two reads of the
// input and one write of the output.
// ============================================================

template <typename T>
__global__ void softmax_inner_kernel(const T* __restrict__ input, T* __restrict__ output,
                                     int64_t outer, int64_t inner, int64_t D,
                                     bool log_softmax, float inv_t)
{
    constexpr int kCols = 32;
    constexpr int kMaxSplit = 8;
    __shared__ float sm_m[kMaxSplit][kCols];
    __shared__ float sm_s[kMaxSplit][kCols];

    const int tx = int(threadIdx.x);
    const int ty = int(threadIdx.y);
    const int ny = int(blockDim.y);
    const int64_t col_tiles = (inner + kCols - 1) / kCols;
    const int64_t total = outer * col_tiles;
    const int64_t group_stride = D * inner;

    for (int64_t g = int64_t(blockIdx.x); g < total; g += int64_t(gridDim.x)) {
        const int64_t o = g / col_tiles;
        const int64_t ct = g - o * col_tiles;
        const int64_t c = ct * kCols + tx;
        const bool valid = c < inner;
        const T* xbase = input + o * group_stride + c;
        T* ybase = output + o * group_stride + c;

        float m = -std::numeric_limits<float>::infinity();
        float s = 0.0f;
        if (valid) {
            for (int64_t k = ty; k < D; k += ny) {
                const float x = s_load(&xbase[k * inner]);
                if (x > m) {
                    s = s * expf((m - x) * inv_t) + 1.0f;
                    m = x;
                } else {
                    s += expf((x - m) * inv_t);
                }
            }
        }
        sm_m[ty][tx] = m;
        sm_s[ty][tx] = s;
        __syncthreads();

        if (ty == 0 && valid) {
            float mt = sm_m[0][tx];
            float st = sm_s[0][tx];
            for (int r = 1; r < ny; ++r) {
                const float sr = sm_s[r][tx];
                if (sr == 0.0f) {
                    continue;
                }
                const float mr = sm_m[r][tx];
                if (mr > mt) {
                    st = st * expf((mt - mr) * inv_t) + sr;
                    mt = mr;
                } else {
                    st += sr * expf((mr - mt) * inv_t);
                }
            }
            sm_m[0][tx] = mt;
            sm_s[0][tx] = log_softmax ? logf(st) : (1.0f / st);
        }
        __syncthreads();

        if (valid) {
            const float mt = sm_m[0][tx];
            const float scale = sm_s[0][tx];
            for (int64_t k = ty; k < D; k += ny) {
                const float x = s_load(&xbase[k * inner]);
                const float shifted = (x - mt) * inv_t;
                s_store(&ybase[k * inner],
                        log_softmax ? (shifted - scale) : (expf(shifted) * scale));
            }
        }
        __syncthreads();
    }
}

// ============================================================
// Host-side kernel launcher (templated on T)
// ============================================================

template <typename T>
void softmax_cuda_impl(const SoftmaxAttributes& attrs, TensorView& output,
                       std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto& X = inputs[0];
    const int64_t rank = X.rank();
    NNOPS_ASSERT(rank >= 1);

    const bool log_softmax = attrs.log_softmax;

    int64_t axis = attrs.axis;
    if (axis < 0)
        axis += rank;
    NNOPS_ASSERT(axis >= 0 && axis < rank);

    if (X.numel() == 0 || X.shape(axis) == 0)
        return; // nothing to launch

    const auto* x_ptr = X.ptr<T>();
    auto* y_ptr = output.ptr<T>();

    cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    // ============================================================
    // Fast path: the axis is the innermost axis of the storage, so every group
    // is D contiguous elements and the groups are `group_stride` apart.
    // ============================================================

    const bool spatial = is_channel_last(X.layout()) && rank > 1;
    int64_t in_group_stride = 0;
    int64_t out_group_stride = 0;
    bool contiguous_axis = false;
    if (rank == 1) {
        contiguous_axis = true;
        in_group_stride = out_group_stride = 1;
    } else if (spatial) {
        // The groups are the layout's own rows, so both sides share the shape's
        // stride whatever their pitches are.
        if (axis == rank - 1) {
            contiguous_axis = true;
            in_group_stride = out_group_stride = X.shape(rank - 1);
        } else if (axis == rank - 2 && X.shape(rank - 1) == 1) {
            contiguous_axis = true;
            in_group_stride = out_group_stride = X.shape(rank - 2);
        }
    }

    const int64_t norm_size = X.shape(axis);

    // The contiguous walk steps from one group to the next by a constant
    // group width, which is only the group's true distance when neither view
    // carries a row pitch: a padded channel-last row jumps further along. The
    // CPU takes its strided route for that case; so does this entry, through
    // the general kernel below (both offsets there are decoded per axis).
    if (contiguous_axis && norm_size > 0 && detail::view_is_compact(X) && detail::view_is_compact(output)) {
        const int64_t num_rows = X.numel() / norm_size;

        const int block_size = std::min(static_cast<int>(norm_size), kCudaBlockSize);
        // The row is held in shared memory when it fits next to the reduction
        // scratch; a longer one re-reads it from global in the later passes.
        const int64_t row_bytes = norm_size * static_cast<int64_t>(sizeof(float));
        const bool row_resident =
            row_resident_worth(norm_size, static_cast<int64_t>(sizeof(T)),
                               block_size * static_cast<int64_t>(sizeof(float)));
        const int shared_bytes =
            static_cast<int>(block_size * sizeof(float) + (row_resident ? row_bytes : 0));

        softmax_kernel<<<num_rows, block_size, shared_bytes, stream>>>(
            x_ptr, y_ptr, num_rows, norm_size, in_group_stride, out_group_stride, log_softmax,
            row_resident, 1.0f / attrs.temperature);
        return;
    }

    // ============================================================
    // General axis: outer / D / inner, both offsets decoded on device
    // ============================================================

    {
        GroupWalk outer, inner;
        for (int64_t d = 0; d < axis; ++d) {
            outer.dims[outer.rank] = X.shape(d);
            outer.in_stride[outer.rank] = X.stride_elems(d);
            outer.out_stride[outer.rank] = output.stride_elems(d);
            ++outer.rank;
        }
        // Softmax keeps the input's shape, so the inner axes keep their index.
        for (int64_t d = axis + 1; d < rank; ++d) {
            inner.dims[inner.rank] = X.shape(d);
            inner.in_stride[inner.rank] = X.stride_elems(d);
            inner.out_stride[inner.rank] = output.stride_elems(d);
            ++inner.rank;
        }

        int64_t inner_total = 1;
        for (int64_t d = 0; d < inner.rank; ++d) {
            inner_total *= inner.dims[d];
        }
        int64_t outer_size = 1;
        for (int64_t d = 0; d < outer.rank; ++d) {
            outer_size *= outer.dims[d];
        }

        const int64_t D = norm_size;
        const int64_t in_axis_stride = X.stride_elems(axis);
        const int64_t out_axis_stride = output.stride_elems(axis);

        const int64_t groups = outer_size * inner_total;

        // A compact [outer][D][inner] layout reads coalesced when the lanes
        // span the inner axis; only the single-column case has nothing to
        // spread across the warp and keeps the general kernel.
        if (inner_total > 1 && X.stride_elems(axis) == inner_total &&
            detail::view_is_compact(X) && detail::view_is_compact(output)) {
            const int64_t col_tiles = (inner_total + 31) / 32;
            const int64_t total = outer_size * col_tiles;
            const int by = static_cast<int>(std::min<int64_t>(8, std::max<int64_t>(1, D)));
            const dim3 block(32, by);
            const int64_t grid = std::min<int64_t>(total, 2147483647LL);
            softmax_inner_kernel<T><<<static_cast<unsigned>(grid), block, 0, stream>>>(
                x_ptr, y_ptr, outer_size, inner_total, D, log_softmax,
                1.0f / attrs.temperature);
            return;
        }

        const int block_size = static_cast<int>(std::min(D, int64_t(kCudaBlockSize)));
        const int64_t row_bytes = D * static_cast<int64_t>(sizeof(float));
        const bool row_resident = row_resident_worth(
            D, static_cast<int64_t>(sizeof(T)), block_size * static_cast<int64_t>(sizeof(float)));
        const int shared_bytes =
            static_cast<int>(block_size * sizeof(float) + (row_resident ? row_bytes : 0));

        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(groups, 65535));
        softmax_general_kernel<<<blocks, block_size, shared_bytes, stream>>>(
            x_ptr, y_ptr, groups, inner_total, D, in_axis_stride, out_axis_stride, outer, inner,
            log_softmax, row_resident, 1.0f / attrs.temperature);
    }
}

// ============================================================
// Entry point (dtype dispatch)
// ============================================================

Status softmax_cuda(const SoftmaxAttributes& attrs, TensorView& output,
                    std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto dtype = inputs[0].data_type();
    switch (dtype) {
    case DataType::f32:
        softmax_cuda_impl<float>(attrs, output, inputs, ctx);
        return cuda_launch_status();
    case DataType::f16:
        softmax_cuda_impl<__half>(attrs, output, inputs, ctx);
        return cuda_launch_status();
    case DataType::bf16:
        softmax_cuda_impl<__nv_bfloat16>(attrs, output, inputs, ctx);
        return cuda_launch_status();
    default:
        return Status::unsupported;
    }
}

} // namespace nnops::backend::cuda
