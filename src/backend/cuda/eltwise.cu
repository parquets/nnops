/// @file eltwise.cu
/// @brief CUDA implementation of element-wise binary operations.
///
/// Element-wise operations — flat grid-stride loop for rank < 2,
/// row-by-row pitch-aware kernel for rank >= 2 (supports packed layouts).
///
/// The row and flat kernels are one templated body per operator: the operator
/// is a compile-time template parameter, so the vector loop is straight-line
/// code for each of Add/Sub/Mul/Div/Min/Max/Pow. The broadcast form (operand
/// shape differs from the output's) uses the shared broadcast walk in
/// bcast.cuh with a runtime operator switch.
///
/// f32, f16 and bf16 run the kernels above. The quantized route takes s8/u8
/// inputs and output and fuses both dequantizations and the requantization into
/// one pass, walking dense rows of the last dim as the CPU's fused transform
/// does. It requires the two inputs to have the output's shape — a broadcast
/// would need the index arithmetic re-derived per scale row — and refuses
/// add_to, both matching the CPU.

#include "bcast.cuh"
#include "cuda_common.cuh"
#include "quant_elementwise.cuh"
#include "nnops/ops/eltwise.hpp"
#include "nnops/detail/assert.hpp"

namespace nnops::backend::cuda {

// ============================================================
// Operator helpers
// ============================================================

/// Vector-path operator: min/max use the NaN-aware device intrinsics.
template <EltwiseType Op>
__device__ __forceinline__ float eltwise_vec_op(float a, float b) noexcept
{
    if constexpr (Op == EltwiseType::Add) {
        return a + b;
    } else if constexpr (Op == EltwiseType::Sub) {
        return a - b;
    } else if constexpr (Op == EltwiseType::Mul) {
        return a * b;
    } else if constexpr (Op == EltwiseType::Div) {
        return a / b;
    } else if constexpr (Op == EltwiseType::Min) {
        return fminf(a, b);
    } else if constexpr (Op == EltwiseType::Max) {
        return fmaxf(a, b);
    } else {
        return powf(a, b);
    }
}

/// Scalar-tail operator: min/max keep the comparison form the old scalar
/// loops used, which also defines their NaN result.
template <EltwiseType Op>
__device__ __forceinline__ float eltwise_scalar_op(float a, float b) noexcept
{
    if constexpr (Op == EltwiseType::Min) {
        return a < b ? a : b;
    } else if constexpr (Op == EltwiseType::Max) {
        return a > b ? a : b;
    } else {
        return eltwise_vec_op<Op>(a, b);
    }
}

/// One element of the operator, in float, selected at run time (broadcast and
/// quantized paths).
__device__ __forceinline__ float eltwise_apply_f(EltwiseType t, float a, float b) noexcept
{
    switch (t) {
    case EltwiseType::Add: return a + b;
    case EltwiseType::Sub: return a - b;
    case EltwiseType::Mul: return a * b;
    case EltwiseType::Div: return a / b;
    case EltwiseType::Min: return a < b ? a : b;
    case EltwiseType::Max: return a > b ? a : b;
    case EltwiseType::Pow: return powf(a, b);
    }
    return a;
}

// ============================================================
// The shared vector + scalar body
// ============================================================

/// `n` elements from `a` and `b` to `out`, vectorized over the aligned 128-bit
/// prefix and scalar over the tail. Row and flat kernels differ only in their
/// thread index and stride.
template <class T, EltwiseType Op>
__device__ inline void eltwise_run(const T* __restrict__ a, const T* __restrict__ b,
                                   T* __restrict__ out, int64_t n, int64_t vec_end, int64_t tid,
                                   int64_t nth, bool add_to)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    if constexpr (sizeof(T) == 4) {
        for (int64_t i = tid * VEC; i < vec_end; i += nth * VEC) {
            const float4 va = v4_load(&a[i]);
            const float4 vb = v4_load(&b[i]);
            float r0 = eltwise_vec_op<Op>(va.x, vb.x);
            float r1 = eltwise_vec_op<Op>(va.y, vb.y);
            float r2 = eltwise_vec_op<Op>(va.z, vb.z);
            float r3 = eltwise_vec_op<Op>(va.w, vb.w);
            if (add_to) {
                const float4 vo = v4_load(&out[i]);
                v4_store(&out[i], make_float4(vo.x + r0, vo.y + r1, vo.z + r2, vo.w + r3));
            } else {
                v4_store(&out[i], make_float4(r0, r1, r2, r3));
            }
        }
    } else {
        for (int64_t i = tid * VEC; i < vec_end; i += nth * VEC) {
            const pack8<T> va = v4_load(&a[i]);
            const pack8<T> vb = v4_load(&b[i]);
            float r0 = eltwise_vec_op<Op>(elem_to_float(va.data[0]), elem_to_float(vb.data[0]));
            float r1 = eltwise_vec_op<Op>(elem_to_float(va.data[1]), elem_to_float(vb.data[1]));
            float r2 = eltwise_vec_op<Op>(elem_to_float(va.data[2]), elem_to_float(vb.data[2]));
            float r3 = eltwise_vec_op<Op>(elem_to_float(va.data[3]), elem_to_float(vb.data[3]));
            float r4 = eltwise_vec_op<Op>(elem_to_float(va.data[4]), elem_to_float(vb.data[4]));
            float r5 = eltwise_vec_op<Op>(elem_to_float(va.data[5]), elem_to_float(vb.data[5]));
            float r6 = eltwise_vec_op<Op>(elem_to_float(va.data[6]), elem_to_float(vb.data[6]));
            float r7 = eltwise_vec_op<Op>(elem_to_float(va.data[7]), elem_to_float(vb.data[7]));
            if (add_to) {
                v4_store(&out[i],
                         pack8_add<T>(v4_load(&out[i]), r0, r1, r2, r3, r4, r5, r6, r7));
            } else {
                v4_store(&out[i], pack8_set<T>(r0, r1, r2, r3, r4, r5, r6, r7));
            }
        }
    }
    for (int64_t i = vec_end + tid; i < n; i += nth) {
        float rv = eltwise_scalar_op<Op>(s_load(&a[i]), s_load(&b[i]));
        if (add_to) {
            s_store(&out[i], s_load(&out[i]) + rv);
        } else {
            s_store(&out[i], rv);
        }
    }
}

// ============================================================
// Row-by-row CUDA kernel — pitch-aware (rank >= 2)
// ============================================================

template <typename T, EltwiseType Op>
__global__ void eltwise_kernel(const T* __restrict__ a, const T* __restrict__ b,
                               T* __restrict__ output, int64_t num_rows, int64_t last_dim,
                               int64_t a_row_stride, int64_t b_row_stride, int64_t o_row_stride,
                               bool add_to)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    const int64_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    const T* a_row = a + row * a_row_stride;
    const T* b_row = b + row * b_row_stride;
    T* o_row = output + row * o_row_stride;
    // An unaligned row walks the scalar loops instead of the 16 B ones.
    const int64_t vec_end = aligned16(a_row, b_row, o_row) ? (last_dim / VEC) * VEC : 0;
    eltwise_run<T, Op>(a_row, b_row, o_row, last_dim, vec_end, threadIdx.x, blockDim.x, add_to);
}

// ============================================================
// Flat kernel for 1D / scalar tensors
// ============================================================

template <typename T, EltwiseType Op>
__global__ void eltwise_flat_kernel(const T* __restrict__ a, const T* __restrict__ b,
                                    T* __restrict__ output, int64_t total, bool add_to)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    const int64_t vec_end = aligned16(a, b, output) ? (total / VEC) * VEC : 0;
    eltwise_run<T, Op>(a, b, output, total, vec_end,
                       int64_t(blockIdx.x) * blockDim.x + threadIdx.x,
                       int64_t(gridDim.x) * blockDim.x, add_to);
}

// ============================================================
// Broadcast kernel — operands of different shapes
// ============================================================

/// The broadcast walk `bcast.cuh` shares with Compare, Logical and Where: the
/// output is flat, each operand's offset for an output row comes from one
/// mixed-radix decode on thread 0, and inside the row the operand advances by
/// its last-axis step -- 0 when that axis was broadcast.
template <class T>
__global__ void eltwise_bcast_kernel(const T* __restrict__ a, const T* __restrict__ b,
                                     T* __restrict__ out, int64_t rows, int64_t cols,
                                     int64_t o_row_stride, BcastOperand pa, BcastOperand pb,
                                     EltwiseType op_type, bool add_to)
{
    __shared__ int64_t s_off[2];
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(blockDim.x) * gridDim.x;
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const int64_t base = r * cols;
        if (!(pa.linear && pb.linear)) {
            if (threadIdx.x == 0) {
                s_off[0] = pa.linear ? base : bcast_offset(pa.layout, base);
                s_off[1] = pb.linear ? base : bcast_offset(pb.layout, base);
            }
            __syncthreads();
        }
        const T* const arow = a + (pa.linear ? base : s_off[0]);
        const T* const brow = b + (pb.linear ? base : s_off[1]);
        // The output is walked by its own pitch: a row shorter than the 32 B
        // alignment is padded, and the flat index is not the address there.
        T* const orow = out + r * o_row_stride;
        for (int64_t i = tid; i < cols; i += stride) {
            float rv =
                eltwise_apply_f(op_type, s_load(arow + i * pa.step), s_load(brow + i * pb.step));
            if (add_to) {
                rv += s_load(orow + i);
            }
            s_store(orow + i, rv);
        }
    }
}

// ============================================================
// Host-side launcher
// ============================================================

template <typename T>
void eltwise_cuda_impl(const EltwiseAttributes& attrs, TensorView& output,
                       std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& A = inputs[0];
    const auto& B = inputs[1];
    if (output.numel() == 0) {
        return;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    // The broadcast form first: an operand whose shape is not the output's
    // takes the broadcast row walk. Two dense operands of the output's own
    // shape keep the templated vectorized pair of kernels.
    int64_t dims[8];
    bcast_out_dims(output, dims);
    const int64_t orank = output.rank();
    const BcastOperand pa = make_bcast(A, dims, orank);
    const BcastOperand pb = make_bcast(B, dims, orank);
    if (!(pa.linear && pb.linear)) {
        const int64_t cols = dims[orank - 1];
        const int64_t rows = cols > 0 ? output.numel() / cols : 0;
        if (rows <= 0 || cols <= 0) {
            return;
        }
        const int64_t o_row_stride =
            orank >= 2 ? output.stride_elems(orank - 2) : int64_t{1};
        const dim3 grid = bcast_grid(cols, rows, 1);
        eltwise_bcast_kernel<T><<<grid, kBcastThreads, 0, stream>>>(
            A.ptr<T>(), B.ptr<T>(), output.ptr<T>(), rows, cols, o_row_stride, pa, pb,
            attrs.type, attrs.add_to);
        return;
    }

    const int64_t total = A.numel();
    const int64_t rank = A.rank();
    const int64_t last_dim =
        rank >= 2
            ? ((rank >= 3 && is_channel_last(A.layout()))
                   ? A.shape(rank - 2) * A.shape(rank - 1)
                   : A.shape(rank - 1))
            : total;
    const int64_t num_rows = A.total_rows();
    const int64_t a_row_stride = A.row_stride_elems();
    const int64_t b_row_stride = B.row_stride_elems();
    const int64_t o_row_stride = output.row_stride_elems();
    const int row_block = std::max(1, std::min(static_cast<int>(last_dim), kCudaBlockSize));
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    const int flat_grid = std::min(
        static_cast<int>(ceil_div(total, static_cast<int64_t>(kCudaBlockSize) * VEC)), 65535);

#define NNOPS_ELTWISE_LAUNCH(Op)                                                         \
    do {                                                                                 \
        if (rank <= 1) {                                                                 \
            eltwise_flat_kernel<T, Op><<<flat_grid, kCudaBlockSize, 0, stream>>>(        \
                A.ptr<T>(), B.ptr<T>(), output.ptr<T>(), total, attrs.add_to);           \
        } else {                                                                         \
            eltwise_kernel<T, Op><<<num_rows, row_block, 0, stream>>>(                   \
                A.ptr<T>(), B.ptr<T>(), output.ptr<T>(), num_rows, last_dim,             \
                a_row_stride, b_row_stride, o_row_stride, attrs.add_to);                 \
        }                                                                                \
    } while (false)

    switch (attrs.type) {
    case EltwiseType::Add: NNOPS_ELTWISE_LAUNCH(EltwiseType::Add); break;
    case EltwiseType::Sub: NNOPS_ELTWISE_LAUNCH(EltwiseType::Sub); break;
    case EltwiseType::Mul: NNOPS_ELTWISE_LAUNCH(EltwiseType::Mul); break;
    case EltwiseType::Div: NNOPS_ELTWISE_LAUNCH(EltwiseType::Div); break;
    case EltwiseType::Min: NNOPS_ELTWISE_LAUNCH(EltwiseType::Min); break;
    case EltwiseType::Max: NNOPS_ELTWISE_LAUNCH(EltwiseType::Max); break;
    case EltwiseType::Pow: NNOPS_ELTWISE_LAUNCH(EltwiseType::Pow); break;
    }
#undef NNOPS_ELTWISE_LAUNCH
}

// ============================================================
// Quantized route — dequantize both, apply, requantize in one pass
// ============================================================

struct EltwiseQuantOp {
    EltwiseType type;
    __device__ float operator()(float a, float b) const {
        return eltwise_apply_f(type, a, b);
    }
};

template <class InT, class OutT>
Status eltwise_quant_cuda(const EltwiseAttributes& attrs, TensorView& output,
                          std::span<const TensorView> inputs, cudaStream_t stream)
{
    if (attrs.add_to) {
        return Status::unsupported;
    }
    const TensorView& a = inputs[0];
    const TensorView& b = inputs[1];
    if (a.numel() != b.numel() || a.numel() != output.numel()) {
        return Status::unsupported;
    }
    return qelem::launch_quant_binary<InT, OutT>(a, b, output, EltwiseQuantOp{attrs.type},
                                                 stream);
}

template <class InT>
Status eltwise_quant_pair(const EltwiseAttributes& attrs, TensorView& output,
                          std::span<const TensorView> inputs, cudaStream_t stream)
{
    if (output.data_type() == DataType::s8) {
        return eltwise_quant_cuda<InT, int8_t>(attrs, output, inputs, stream);
    }
    return eltwise_quant_cuda<InT, uint8_t>(attrs, output, inputs, stream);
}

// ============================================================
// Entry point
// ============================================================

Status eltwise_cuda(const EltwiseAttributes& attrs, TensorView& output,
                    std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const DataType dtype = inputs[0].data_type();
    const DataType out_dtype = output.data_type();
    const bool in_int = dtype == DataType::s8 || dtype == DataType::u8;
    const bool out_int = out_dtype == DataType::s8 || out_dtype == DataType::u8;
    if (in_int || out_int) {
        // Both inputs and the output must be s8/u8 (no float↔int mixing).
        if (!in_int || !out_int || inputs[1].data_type() != dtype) {
            return Status::invalid_argument;
        }
        const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
        if (dtype == DataType::s8) {
            return eltwise_quant_pair<int8_t>(attrs, output, inputs, stream);
        }
        return eltwise_quant_pair<uint8_t>(attrs, output, inputs, stream);
    }
    switch (dtype) {
    case DataType::f32:
        eltwise_cuda_impl<float>(attrs, output, inputs, ctx);
        return Status::ok;
    case DataType::f16:
        eltwise_cuda_impl<__half>(attrs, output, inputs, ctx);
        return Status::ok;
    case DataType::bf16:
        eltwise_cuda_impl<__nv_bfloat16>(attrs, output, inputs, ctx);
        return Status::ok;
    default:
        return Status::unsupported;
    }
}

} // namespace nnops::backend::cuda
