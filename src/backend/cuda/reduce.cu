/// @file reduce.cu
/// @brief CUDA Reduce — one axis, and four ways to walk it.
///
/// The CPU describes a reduction as an outer group, the axis, and an inner
/// group; so does this file, and the split decides the kernel:
///
///   - inner == 1 (the axis is the last one): the outputs are rows. A row
///     that is at most one 16 B load wide gets one thread, a short one a warp,
///     and a long one a block — the fan-out a row can use before the block
///     reduction costs more than it saves.
///   - inner > 1: the inner run is contiguous and the axis stride is a
///     constant, so threads span the inner axis (coalesced on every step) and
///     each carries one accumulator down the axis. That is also the shape of
///     `Reduce(NHWC, axis=0)`, where the old offset table cost 195 ms on
///     4096x4096: the table was an int64 per reduced element plus a
///     `cudaMalloc`/`cudaFree` pair per call, and the strides alone describe
///     the walk.
///
/// The comparison rules are the CPU's: a strict compare, so a NaN never
/// replaces a finite value, and the seed is the op's identity -- -inf for a
/// max and +inf for a min, the values the CPU's ReduceMax/ReduceMin seed with,
/// so an all-NaN row and a row whose values lie past 1e30 answer the same on
/// both. Sum and Mean accumulate in float like the CPU's SIMD path.
///
/// f32, f16 and bf16. Workspace: not used.

#include "cuda_common.cuh"
#include "nnops/ops/reduce.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/detail/assert.hpp"

#include <algorithm>
#include <limits>
#include <span>

namespace nnops::backend::cuda {

using namespace nnops;

namespace {

enum RedOp : int {
    kRedSum = 0,
    kRedMin = 1,
    kRedMax = 2,
    kRedMean = 3,
    kRedProd = 4,
    kRedL1 = 5,
    kRedL2 = 6,
    kRedSumSq = 7,
    kRedLogSum = 8,
    kRedLogSumExp = 9,
};

template <int Op> struct RedTraits {
    using Acc = float;
};
template <> struct RedTraits<kRedLogSumExp> {
    using Acc = float2;
};

template <int Op> __device__ __forceinline__ typename RedTraits<Op>::Acc red_init() noexcept
{
    if constexpr (Op == kRedLogSumExp) {
        return make_float2(-INFINITY, 0.0f);
    } else if constexpr (Op == kRedMin) {
        return INFINITY;
    } else if constexpr (Op == kRedMax) {
        return -INFINITY;
    } else if constexpr (Op == kRedProd) {
        return 1.0f;
    } else {
        return 0.0f;
    }
}

template <int Op>
__device__ __forceinline__ void red_step(typename RedTraits<Op>::Acc& a, float v) noexcept
{
    if constexpr (Op == kRedLogSumExp) {
        if (v > a.x) {
            a.y = (a.x == -INFINITY) ? 1.0f : a.y * expf(a.x - v) + 1.0f;
            a.x = v;
        } else if (!(v == -INFINITY)) {
            a.y += expf(v - a.x);
        }
    } else if constexpr (Op == kRedMin) {
        if (v < a) {
            a = v;
        }
    } else if constexpr (Op == kRedMax) {
        if (v > a) {
            a = v;
        }
    } else if constexpr (Op == kRedProd) {
        a *= v;
    } else if constexpr (Op == kRedL1) {
        a += fabsf(v);
    } else if constexpr (Op == kRedSumSq || Op == kRedL2) {
        a += v * v;
    } else {
        a += v;
    }
}

template <int Op>
__device__ __forceinline__ typename RedTraits<Op>::Acc
red_combine(typename RedTraits<Op>::Acc a, typename RedTraits<Op>::Acc b) noexcept
{
    if constexpr (Op == kRedLogSumExp) {
        const float m = (b.x > a.x) ? b.x : a.x;
        if (m == -INFINITY) {
            return make_float2(-INFINITY, 0.0f);
        }
        const float fa = (a.x == -INFINITY) ? 0.0f
                                            : ((a.x == m) ? a.y : a.y * expf(a.x - m));
        const float fb = (b.x == -INFINITY) ? 0.0f
                                            : ((b.x == m) ? b.y : b.y * expf(b.x - m));
        return make_float2(m, fa + fb);
    } else {
        float r = a;
        red_step<Op>(r, b);
        // For sum-like ops red_step adds b; for min/max/prod it combines in
        // order-independent form. L1/SumSq inputs are already transformed at
        // the leaf, so combining their accumulators is a plain add.
        if constexpr (Op == kRedL1 || Op == kRedSumSq || Op == kRedL2) {
            return a + b;
        }
        return r;
    }
}

template <int Op>
__device__ __forceinline__ float red_finish(typename RedTraits<Op>::Acc a, int64_t n,
                                            float coeff) noexcept
{
    float r;
    if constexpr (Op == kRedLogSumExp) {
        if (!isfinite(a.x)) {
            r = a.x;
        } else {
            r = a.x + logf(a.y);
        }
    } else {
        r = a;
        if constexpr (Op == kRedMean) {
            r = (n > 0) ? r / static_cast<float>(n) : (r / 0.0f);
        } else if constexpr (Op == kRedL2) {
            r = sqrtf(r);
        } else if constexpr (Op == kRedLogSum) {
            r = logf(r);
        }
    }
    if (coeff != 1.0f) {
        r *= coeff;
    }
    return r;
}

template <int Op>
__device__ __forceinline__ typename RedTraits<Op>::Acc
red_warp(typename RedTraits<Op>::Acc v) noexcept
{
    if constexpr (Op == kRedLogSumExp) {
#pragma unroll
        for (int off = kCudaWarpSize / 2; off > 0; off >>= 1) {
            float2 o;
            o.x = __shfl_down_sync(0xffffffffu, v.x, off);
            o.y = __shfl_down_sync(0xffffffffu, v.y, off);
            v = red_combine<Op>(v, o);
        }
        return v;
    } else {
#pragma unroll
        for (int off = kCudaWarpSize / 2; off > 0; off >>= 1) {
            v = red_combine<Op>(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        return v;
    }
}

/// The per-row result is written by one lane, so a warp reduction has to be
/// broadcast back out of lane 0.
template <int Op>
__device__ __forceinline__ typename RedTraits<Op>::Acc
red_block(typename RedTraits<Op>::Acc v, float* smem) noexcept
{
    const int lane = int(threadIdx.x) & (kCudaWarpSize - 1);
    const int wid = int(threadIdx.x) >> 5;
    v = red_warp<Op>(v);
    constexpr int kSlots = (Op == kRedLogSumExp) ? 2 : 1;
    if (lane == 0) {
        if constexpr (Op == kRedLogSumExp) {
            smem[wid * kSlots] = v.x;
            smem[wid * kSlots + 1] = v.y;
        } else {
            smem[wid] = v;
        }
    }
    __syncthreads();
    const int warps = int((blockDim.x + kCudaWarpSize - 1) / kCudaWarpSize);
    auto total = red_init<Op>();
    if (wid == 0) {
        if (lane < warps) {
            if constexpr (Op == kRedLogSumExp) {
                total = make_float2(smem[lane * kSlots], smem[lane * kSlots + 1]);
            } else {
                total = smem[lane];
            }
        }
        total = red_warp<Op>(total);
    }
    return total;
}

// ============================================================
// inner == 1 — a row of outputs, three widths
// ============================================================

/// Rows of at most one 16 B load: one thread per row, so a 16-element f16 row
/// still fills a warp's worth of sectors instead of a block.
template <class T, int Op>
__global__ void reduce_row_thread_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t rows,
                                         int64_t n, int64_t row_stride, int64_t out_stride,
                                         float coeff)
{
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows; r += stride) {
        const T* p = x + r * row_stride;
        auto acc = red_init<Op>();
        for (int64_t k = 0; k < n; ++k) {
            red_step<Op>(acc, s_load(&p[k]));
        }
        s_store(&y[r * out_stride], red_finish<Op>(acc, n, coeff));
    }
}

/// A warp a row: the lanes stride the row, which keeps every step coalesced
/// even when the row is shorter than a block.
template <class T, int Op>
__global__ void reduce_row_warp_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t rows,
                                       int64_t n, int64_t row_stride, int64_t out_stride,
                                       float coeff)
{
    const int lane = int(threadIdx.x) & (kCudaWarpSize - 1);
    const int warps = int(blockDim.x) >> 5;
    const int warp = int(threadIdx.x) >> 5;
    const int64_t stride = int64_t(gridDim.x) * warps;

    for (int64_t r = int64_t(blockIdx.x) * warps + warp; r < rows; r += stride) {
        const T* p = x + r * row_stride;
        auto acc = red_init<Op>();
        for (int64_t k = lane; k < n; k += kCudaWarpSize) {
            red_step<Op>(acc, s_load(&p[k]));
        }
        acc = red_warp<Op>(acc);
        if (lane == 0) {
            s_store(&y[r * out_stride], red_finish<Op>(acc, n, coeff));
        }
    }
}

/// A block a row, for rows too long for one warp to keep in flight.
template <class T, int Op>
__global__ void reduce_row_block_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t rows,
                                        int64_t n, int64_t row_stride, int64_t out_stride,
                                        float coeff)
{
    extern __shared__ float smem[];

    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const T* p = x + r * row_stride;
        auto acc = red_init<Op>();
        for (int64_t k = threadIdx.x; k < n; k += blockDim.x) {
            red_step<Op>(acc, s_load(&p[k]));
        }
        acc = red_block<Op>(acc, smem);
        if (threadIdx.x == 0) {
            s_store(&y[r * out_stride], red_finish<Op>(acc, n, coeff));
        }
        __syncthreads();
    }
}

// ============================================================
// inner > 1 — a thread an inner position
// ============================================================

/// The axes after the reduced one, fastest last, with the strides of both
/// operands — the inner run is only a flat index when both are compact, and a
/// padded pitch or a channel-last row breaks that.
struct InnerWalk {
    int64_t rank = 0;
    int64_t dims[8] = {};
    int64_t in_stride[8] = {};
    int64_t out_stride[8] = {};
};

__device__ __forceinline__ void inner_offsets(const InnerWalk& w, int64_t flat, int64_t& in,
                                              int64_t& out) noexcept
{
    in = 0;
    out = 0;
    for (int64_t d = w.rank - 1; d >= 0; --d) {
        const int64_t n = w.dims[d];
        const int64_t c = flat % n;
        in += c * w.in_stride[d];
        out += c * w.out_stride[d];
        flat /= n;
    }
}

template <class T, int Op>
__global__ void reduce_inner_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t outer,
                                    int64_t d, int64_t inner, int64_t axis_stride,
                                    int64_t in_outer_stride, int64_t out_outer_stride,
                                    InnerWalk w, float coeff)
{
    const int64_t inner_stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const T* p = x + o * in_outer_stride;
        T* q = y + o * out_outer_stride;
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < inner;
             i += inner_stride) {
            int64_t io = 0;
            int64_t oo = 0;
            inner_offsets(w, i, io, oo);
            const T* c = p + io;
            auto acc = red_init<Op>();
            for (int64_t k = 0; k < d; ++k) {
                red_step<Op>(acc, s_load(&c[k * axis_stride]));
            }
            s_store(&q[oo], red_finish<Op>(acc, d, coeff));
        }
    }
}

// ============================================================
// Host side
// ============================================================

int to_op(ReduceType t) noexcept
{
    switch (t) {
    case ReduceType::Sum: return kRedSum;
    case ReduceType::Min: return kRedMin;
    case ReduceType::Max: return kRedMax;
    case ReduceType::Mean: return kRedMean;
    case ReduceType::Prod: return kRedProd;
    case ReduceType::L1: return kRedL1;
    case ReduceType::L2: return kRedL2;
    case ReduceType::SumSq: return kRedSumSq;
    case ReduceType::LogSum: return kRedLogSum;
    case ReduceType::LogSumExp: return kRedLogSumExp;
    }
    return kRedSum;
}

template <class T, int Op>
void launch_rows(const T* x, T* y, int64_t rows, int64_t n, int64_t row_stride,
                 int64_t out_stride, float coeff, cudaStream_t stream)
{
    if (rows <= 0 || n <= 0) {
        return;
    }
    // Up to 64 B a thread reads the whole row itself: 16 f16 or 16 f32 is one
    // or two sectors, which a warp already gathers coalesced, while a warp per
    // row would leave most of its lanes past the end.
    const int64_t row_bytes = n * static_cast<int64_t>(sizeof(T));
    if (row_bytes <= 64) {
        const int64_t threads = std::min<int64_t>(rows, int64_t(1) << 20);
        const unsigned blocks = static_cast<unsigned>((threads + kCudaBlockSize - 1) / kCudaBlockSize);
        reduce_row_thread_kernel<T, Op><<<blocks, kCudaBlockSize, 0, stream>>>(
            x, y, rows, n, row_stride, out_stride, coeff);
        return;
    }
    if (n <= 4096) {
        constexpr int kWarps = 8;
        const int64_t warps = std::min<int64_t>(rows, int64_t(1) << 20);
        const unsigned blocks = static_cast<unsigned>((warps + kWarps - 1) / kWarps);
        reduce_row_warp_kernel<T, Op><<<blocks, kWarps * kCudaWarpSize, 0, stream>>>(
            x, y, rows, n, row_stride, out_stride, coeff);
        return;
    }
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(rows, int64_t(1) << 20));
    const int slots = (Op == kRedLogSumExp) ? 2 : 1;
    const int smem = int((kCudaBlockSize / kCudaWarpSize) * sizeof(float) * slots);
    reduce_row_block_kernel<T, Op><<<blocks, kCudaBlockSize, smem, stream>>>(
        x, y, rows, n, row_stride, out_stride, coeff);
}

template <class T, int Op>
void launch_inner(const T* x, T* y, int64_t outer, int64_t d, int64_t inner, int64_t axis_stride,
                  int64_t in_outer_stride, int64_t out_outer_stride, const InnerWalk& w,
                  float coeff, cudaStream_t stream)
{
    if (outer <= 0 || inner <= 0 || d <= 0) {
        return;
    }
    const int64_t x_blocks = (inner + kCudaBlockSize - 1) / kCudaBlockSize;
    const dim3 grid(static_cast<unsigned>(std::min<int64_t>(x_blocks, 65535)),
                    static_cast<unsigned>(std::min<int64_t>(outer, 65535)));
    reduce_inner_kernel<T, Op><<<grid, kCudaBlockSize, 0, stream>>>(
        x, y, outer, d, inner, axis_stride, in_outer_stride, out_outer_stride, w, coeff);
}

/// `axis` is the closed range [first, last]; a single axis has first == last.
/// Consecutive axes that form one contiguous run in memory collapse into one
/// reduction axis of `n` elements with stride `stride_elems(last)`, which is
/// what a global spatial mean over an NHWC [N, H, W, C] or a Dense [N, C, H, W]
/// is: the group's offset is its flat index times that stride.
template <class T>
void reduce_cuda_impl(const ReduceAttributes& attrs, TensorView& output, const TensorView& input,
                      int64_t first, int64_t last, cudaStream_t stream)
{
    const int64_t rank = input.rank();
    int64_t n = 1;
    for (int64_t d = first; d <= last; ++d) {
        n *= input.shape(d);
    }

    int64_t outer = 1;
    for (int64_t d = 0; d < first; ++d) {
        outer *= input.shape(d);
    }
    int64_t inner = 1;
    for (int64_t d = last + 1; d < rank; ++d) {
        inner *= input.shape(d);
    }

    const T* x = input.ptr<T>();
    T* y = output.ptr<T>();
    const int64_t axis_stride = input.stride_elems(last);
    const int64_t removed = last - first + 1;

    if (inner == 1) {
        // Rows are the pitch of the axis before the group apart: one spatial
        // line of a channel-last view, or one row of a padded Dense one.
        const int64_t row_stride = first > 0 ? input.stride_elems(first - 1) : n;
        const int64_t out_stride = first > 0 ? output.stride_elems(first - 1) : 1;
#define NNOPS_LAUNCH_ROW(Op)                                                             \
    launch_rows<T, Op>(x, y, outer, n, row_stride, out_stride, attrs.coeff, stream)
        switch (to_op(attrs.type)) {
        case kRedSum: NNOPS_LAUNCH_ROW(kRedSum); break;
        case kRedMin: NNOPS_LAUNCH_ROW(kRedMin); break;
        case kRedMax: NNOPS_LAUNCH_ROW(kRedMax); break;
        case kRedMean: NNOPS_LAUNCH_ROW(kRedMean); break;
        case kRedProd: NNOPS_LAUNCH_ROW(kRedProd); break;
        case kRedL1: NNOPS_LAUNCH_ROW(kRedL1); break;
        case kRedL2: NNOPS_LAUNCH_ROW(kRedL2); break;
        case kRedSumSq: NNOPS_LAUNCH_ROW(kRedSumSq); break;
        case kRedLogSum: NNOPS_LAUNCH_ROW(kRedLogSum); break;
        default: NNOPS_LAUNCH_ROW(kRedLogSumExp); break;
        }
#undef NNOPS_LAUNCH_ROW
        return;
    }

    // The axes after the group are one odometer on each side: the input's
    // outer stride past the group is the run between consecutive inner blocks,
    // and the output's is the same axis minus the axes the reduce removed.
    InnerWalk w;
    for (int64_t d = last + 1; d < rank; ++d) {
        w.dims[w.rank] = input.shape(d);
        w.in_stride[w.rank] = input.stride_elems(d);
        w.out_stride[w.rank] =
            output.stride_elems(attrs.keepdims ? d : d - removed);
        ++w.rank;
    }
    const int64_t out_outer_stride = first > 0 ? output.stride_elems(first - 1) : 0;
    const int64_t in_outer_stride = first > 0 ? input.stride_elems(first - 1) : 0;

#define NNOPS_LAUNCH_INNER(Op)                                                           \
    launch_inner<T, Op>(x, y, outer, n, inner, axis_stride, in_outer_stride,            \
                        out_outer_stride, w, attrs.coeff, stream)
    switch (to_op(attrs.type)) {
    case kRedSum: NNOPS_LAUNCH_INNER(kRedSum); break;
    case kRedMin: NNOPS_LAUNCH_INNER(kRedMin); break;
    case kRedMax: NNOPS_LAUNCH_INNER(kRedMax); break;
    case kRedMean: NNOPS_LAUNCH_INNER(kRedMean); break;
    case kRedProd: NNOPS_LAUNCH_INNER(kRedProd); break;
    case kRedL1: NNOPS_LAUNCH_INNER(kRedL1); break;
    case kRedL2: NNOPS_LAUNCH_INNER(kRedL2); break;
    case kRedSumSq: NNOPS_LAUNCH_INNER(kRedSumSq); break;
    case kRedLogSum: NNOPS_LAUNCH_INNER(kRedLogSum); break;
    default: NNOPS_LAUNCH_INNER(kRedLogSumExp); break;
    }
#undef NNOPS_LAUNCH_INNER
}

/// A reduction over an axis with no elements: the CPU stores the op's seed for
/// every output element -- 0, -inf or +inf, and NaN for a mean -- and the row
/// and inner walks here returned early, so the destination kept whatever the
/// arena held. One thread an output element, flat (a compact destination is
/// what the operator's shape inference produces).
template <class T, int Op>
__global__ void reduce_identity_kernel(T* y, int64_t numel, float coeff)
{
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        y[i] = static_cast<T>(red_finish<Op>(red_init<Op>(), 0, coeff));
    }
}

template <class T>
Status reduce_empty(TensorView& output, ReduceType type, float coeff, cudaStream_t stream)
{
    if (output.numel() == 0) {
        return Status::ok;
    }
    if (!detail::view_is_compact(output)) {
        return Status::unsupported;
    }
    const int64_t numel = output.numel();
    const unsigned blocks = static_cast<unsigned>((numel + kCudaBlockSize - 1) / kCudaBlockSize);
    T* y = output.ptr<T>();
#define NNOPS_LAUNCH_ID(Op)                                                              \
    reduce_identity_kernel<T, Op><<<blocks, kCudaBlockSize, 0, stream>>>(y, numel, coeff)
    switch (to_op(type)) {
    case kRedMin: NNOPS_LAUNCH_ID(kRedMin); break;
    case kRedMax: NNOPS_LAUNCH_ID(kRedMax); break;
    case kRedMean: NNOPS_LAUNCH_ID(kRedMean); break;
    case kRedProd: NNOPS_LAUNCH_ID(kRedProd); break;
    case kRedL1: NNOPS_LAUNCH_ID(kRedL1); break;
    case kRedL2: NNOPS_LAUNCH_ID(kRedL2); break;
    case kRedSumSq: NNOPS_LAUNCH_ID(kRedSumSq); break;
    case kRedLogSum: NNOPS_LAUNCH_ID(kRedLogSum); break;
    case kRedLogSumExp: NNOPS_LAUNCH_ID(kRedLogSumExp); break;
    default: NNOPS_LAUNCH_ID(kRedSum); break;
    }
#undef NNOPS_LAUNCH_ID
    return cuda_launch_status();
}

} // anonymous namespace

Status reduce_cuda(const ReduceAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto& input = inputs[0];
    const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const int64_t rank = input.rank();
    if (rank <= 0) {
        return Status::invalid_argument;
    }

    // Resolve the axes, then require them to be one consecutive run whose
    // strides chain (a group that is contiguous in memory). Anything else --
    // two separated axes, a reversed layout -- would need the walk to carry two
    // odometers, so it stays for the caller to fall back on.
    constexpr int64_t kMaxAxes = 16;
    int64_t axes[kMaxAxes];
    const size_t count = attrs.axes.empty() ? static_cast<size_t>(rank) : attrs.axes.size();
    if (count > kMaxAxes || count > static_cast<size_t>(rank)) {
        return Status::invalid_argument;
    }
    for (size_t i = 0; i < count; ++i) {
        int64_t axis = attrs.axes.empty() ? static_cast<int64_t>(i) : attrs.axes[i];
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= rank) {
            return Status::invalid_argument;
        }
        axes[i] = axis;
    }
    std::sort(axes, axes + count);
    for (size_t i = 1; i < count; ++i) {
        if (axes[i] == axes[i - 1]) {
            return Status::invalid_argument;
        }
        if (axes[i] != axes[i - 1] + 1) {
            return Status::unsupported;
        }
    }
    const int64_t first = axes[0];
    const int64_t last = axes[count - 1];
    for (int64_t d = first; d < last; ++d) {
        if (input.stride_elems(d) != input.shape(d + 1) * input.stride_elems(d + 1)) {
            return Status::unsupported;
        }
    }

    // The walks below step from one output row to the next by one constant
    // stride, which is only the next row's true distance when the prefix
    // before the group chains: axis d must be exactly axis d+1's entire run
    // farther out. A pitched view -- a padded channel-last row -- breaks the
    // chain and would be walked across the gap; the CPU decodes the offset per
    // axis, so this route declines instead of mis-reading.
    // Axes above the row axis: the linear outer index steps by
    // stride_elems(first-1), which is the next row's true distance only when
    // those axes chain. (The row axis itself may be pitched -- that is what the
    // walk reads -- and the run inside it is checked above.)
    for (int64_t d = 0; d + 1 < first; ++d) {
        if (input.shape(d) != 1 &&
            input.stride_elems(d) != input.shape(d + 1) * input.stride_elems(d + 1)) {
            return Status::unsupported;
        }
    }
    // The output side is the same walk over its own pitch; a reduce destination
    // is compact in every caller seen, so a padded one declines here rather
    // than guess how its rows chain.
    if (!detail::view_is_compact(output)) {
        return Status::unsupported;
    }

    // No axes named: ONNX reduces everything, unless the caller asked for the
    // identity. The CPU copies the input for that form; this route expanded the
    // empty list to all axes and wrote the total into y[0] of an input-sized
    // destination.
    if (attrs.axes.empty() && attrs.noop_with_empty_axes) {
        if (!detail::view_is_compact(input) || !detail::view_is_compact(output) ||
            input.numel() != output.numel()) {
            return Status::unsupported;
        }
        const size_t bytes = static_cast<size_t>(input.numel() *
                                                 static_cast<int64_t>(data_type_size(input.data_type())));
        if (cudaMemcpyAsync(output.ptr<void>(), input.ptr<void>(), bytes,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return Status::internal;
        }
        return Status::ok;
    }

    // A reduced axis with no elements: the CPU stores the op's identity.
    int64_t reduced = 1;
    for (int64_t d = first; d <= last; ++d) {
        reduced *= input.shape(d);
    }
    if (reduced == 0) {
        switch (input.data_type()) {
        case DataType::f32:
            return reduce_empty<float>(output, attrs.type, attrs.coeff, stream);
        case DataType::f16:
            return reduce_empty<__half>(output, attrs.type, attrs.coeff, stream);
        case DataType::bf16:
            return reduce_empty<__nv_bfloat16>(output, attrs.type, attrs.coeff, stream);
        default:
            return Status::unsupported;
        }
    }

    switch (input.data_type()) {
    case DataType::f32:
        reduce_cuda_impl<float>(attrs, output, input, first, last, stream);
        return Status::ok;
    case DataType::f16:
        reduce_cuda_impl<__half>(attrs, output, input, first, last, stream);
        return Status::ok;
    case DataType::bf16:
        reduce_cuda_impl<__nv_bfloat16>(attrs, output, input, first, last, stream);
        return Status::ok;
    default:
        return Status::unsupported;
    }
}

} // namespace nnops::backend::cuda
