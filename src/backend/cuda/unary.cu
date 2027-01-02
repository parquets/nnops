/// @file unary.cu
/// @brief CUDA implementation of element-wise unary math operations.
///
/// Element-wise operations — flat grid-stride loop over all elements,
/// plus a row-by-row kernel for multi-dimensional pitch-aware tensors.
/// All 32 operations: Exp, Log, Sin, Cos, Tan, Tanh, Abs, Neg, Sqrt, Erf,
/// Round, Ceil, Floor, Recip, Sign, Exp2, Log2, Log10, Asin, Acos, Atan, Sinh,
/// Cosh, Asinh, Acosh, Atanh, Erfc, Square, Rsqrt, Trunc, Expm1 and Log1p.
///
/// f32, f16 and bf16 run the element functions above. The quantized route takes
/// an s8/u8 input and output and fuses dequantize → op → requantize around the
/// same device functions, walking dense rows of the last dim as the CPU's fused
/// transform does. add_to and the integer-valued Round/Ceil/Floor/Trunc have no
/// quantized meaning and are refused, as on the CPU.
///
/// Workspace: not used.

#include "cuda_common.cuh"
#include "elementwise_common.cuh"
#include "quant_elementwise.cuh"
#include "nnops/ops/unary.hpp"
#include "nnops/detail/assert.hpp"

namespace nnops::backend::cuda {

// ============================================================
// Device unary functions (compute a single element)
// ============================================================

__device__ inline float unary_exp(float x) { return expf(x); }
__device__ inline float unary_log(float x) { return logf(x); }
__device__ inline float unary_sin(float x) { return sinf(x); }
__device__ inline float unary_cos(float x) { return cosf(x); }
__device__ inline float unary_tan(float x) { return tanf(x); }
__device__ inline float unary_tanh(float x) { return tanhf(x); }
__device__ inline float unary_abs(float x) { return fabsf(x); }
__device__ inline float unary_neg(float x) { return -x; }
__device__ inline float unary_sqrt(float x) { return sqrtf(x); }
__device__ inline float unary_erf(float x) { return erff(x); }
__device__ inline float unary_round(float x) { return rintf(x); }
__device__ inline float unary_ceil(float x) { return ceilf(x); }
__device__ inline float unary_floor(float x) { return floorf(x); }
__device__ inline float unary_recip(float x) { return 1.0f / x; }
__device__ inline float unary_sign(float x)
{
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}
__device__ inline float unary_exp2(float x) { return exp2f(x); }
__device__ inline float unary_log2(float x) { return log2f(x); }
__device__ inline float unary_log10(float x) { return log10f(x); }
__device__ inline float unary_asin(float x) { return asinf(x); }
__device__ inline float unary_acos(float x) { return acosf(x); }
__device__ inline float unary_atan(float x) { return atanf(x); }
__device__ inline float unary_sinh(float x) { return sinhf(x); }
__device__ inline float unary_cosh(float x) { return coshf(x); }
__device__ inline float unary_asinh(float x) { return asinhf(x); }
__device__ inline float unary_acosh(float x) { return acoshf(x); }
__device__ inline float unary_atanh(float x) { return atanhf(x); }
__device__ inline float unary_erfc(float x) { return erfcf(x); }
__device__ inline float unary_square(float x) { return x * x; }
__device__ inline float unary_rsqrt(float x) { return 1.0f / sqrtf(x); }
__device__ inline float unary_trunc(float x) { return truncf(x); }
__device__ inline float unary_expm1(float x) { return expm1f(x); }
__device__ inline float unary_log1p(float x) { return log1pf(x); }

// ============================================================
// Function pointer type for unary
// ============================================================

using UnaryFn = float (*)(float);

__device__ UnaryFn get_unary_fn(UnaryType type)
{
    switch (type) {
    case UnaryType::Exp:
        return unary_exp;
    case UnaryType::Log:
        return unary_log;
    case UnaryType::Sin:
        return unary_sin;
    case UnaryType::Cos:
        return unary_cos;
    case UnaryType::Tan:
        return unary_tan;
    case UnaryType::Tanh:
        return unary_tanh;
    case UnaryType::Abs:
        return unary_abs;
    case UnaryType::Neg:
        return unary_neg;
    case UnaryType::Sqrt:
        return unary_sqrt;
    case UnaryType::Erf:
        return unary_erf;
    case UnaryType::Round:
        return unary_round;
    case UnaryType::Ceil:
        return unary_ceil;
    case UnaryType::Floor:
        return unary_floor;
    case UnaryType::Recip:
        return unary_recip;
    case UnaryType::Sign:
        return unary_sign;
    case UnaryType::Exp2:
        return unary_exp2;
    case UnaryType::Log2:
        return unary_log2;
    case UnaryType::Log10:
        return unary_log10;
    case UnaryType::Asin:
        return unary_asin;
    case UnaryType::Acos:
        return unary_acos;
    case UnaryType::Atan:
        return unary_atan;
    case UnaryType::Sinh:
        return unary_sinh;
    case UnaryType::Cosh:
        return unary_cosh;
    case UnaryType::Asinh:
        return unary_asinh;
    case UnaryType::Acosh:
        return unary_acosh;
    case UnaryType::Atanh:
        return unary_atanh;
    case UnaryType::Erfc:
        return unary_erfc;
    case UnaryType::Square:
        return unary_square;
    case UnaryType::Rsqrt:
        return unary_rsqrt;
    case UnaryType::Trunc:
        return unary_trunc;
    case UnaryType::Expm1:
        return unary_expm1;
    case UnaryType::Log1p:
        return unary_log1p;
    }
    return unary_exp;
}

// ============================================================
// Main unary CUDA kernels - row-by-row and flat
// ============================================================

/// The unary op as a compile-time choice, so the vector loop is straight-line
/// code instead of an indirect device-function call per element.
template <UnaryType Type> struct UnaryApply {
    __device__ __forceinline__ float operator()(float x) const
    {
        if constexpr (Type == UnaryType::Exp) return unary_exp(x);
        else if constexpr (Type == UnaryType::Log) return unary_log(x);
        else if constexpr (Type == UnaryType::Sin) return unary_sin(x);
        else if constexpr (Type == UnaryType::Cos) return unary_cos(x);
        else if constexpr (Type == UnaryType::Tan) return unary_tan(x);
        else if constexpr (Type == UnaryType::Tanh) return unary_tanh(x);
        else if constexpr (Type == UnaryType::Abs) return unary_abs(x);
        else if constexpr (Type == UnaryType::Neg) return unary_neg(x);
        else if constexpr (Type == UnaryType::Sqrt) return unary_sqrt(x);
        else if constexpr (Type == UnaryType::Erf) return unary_erf(x);
        else if constexpr (Type == UnaryType::Round) return unary_round(x);
        else if constexpr (Type == UnaryType::Ceil) return unary_ceil(x);
        else if constexpr (Type == UnaryType::Floor) return unary_floor(x);
        else if constexpr (Type == UnaryType::Recip) return unary_recip(x);
        else if constexpr (Type == UnaryType::Sign) return unary_sign(x);
        else if constexpr (Type == UnaryType::Exp2) return unary_exp2(x);
        else if constexpr (Type == UnaryType::Log2) return unary_log2(x);
        else if constexpr (Type == UnaryType::Log10) return unary_log10(x);
        else if constexpr (Type == UnaryType::Asin) return unary_asin(x);
        else if constexpr (Type == UnaryType::Acos) return unary_acos(x);
        else if constexpr (Type == UnaryType::Atan) return unary_atan(x);
        else if constexpr (Type == UnaryType::Sinh) return unary_sinh(x);
        else if constexpr (Type == UnaryType::Cosh) return unary_cosh(x);
        else if constexpr (Type == UnaryType::Asinh) return unary_asinh(x);
        else if constexpr (Type == UnaryType::Acosh) return unary_acosh(x);
        else if constexpr (Type == UnaryType::Atanh) return unary_atanh(x);
        else if constexpr (Type == UnaryType::Erfc) return unary_erfc(x);
        else if constexpr (Type == UnaryType::Square) return unary_square(x);
        else if constexpr (Type == UnaryType::Rsqrt) return unary_rsqrt(x);
        else if constexpr (Type == UnaryType::Trunc) return unary_trunc(x);
        else if constexpr (Type == UnaryType::Expm1) return unary_expm1(x);
        else return unary_log1p(x);
    }
};

template <typename T, UnaryType Type>
__global__ void unary_kernel(const T* __restrict__ input, T* __restrict__ output, int64_t num_rows,
                             int64_t last_dim, int64_t in_row_stride, int64_t out_row_stride,
                             bool add_to)
{
    const int64_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    const T* in_row = input + row * in_row_stride;
    T* out_row = output + row * out_row_stride;
    constexpr int VEC = elem::vec_width<T>();
    const int64_t vec_end = aligned16(in_row, out_row) ? (last_dim / VEC) * VEC : 0;
    elem::unary_run<T>(in_row, out_row, last_dim, vec_end, threadIdx.x, blockDim.x, add_to,
                       UnaryApply<Type>{});
}

template <typename T, UnaryType Type>
__global__ void unary_flat_kernel(const T* __restrict__ input, T* __restrict__ output,
                                  int64_t total, bool add_to)
{
    constexpr int VEC = elem::vec_width<T>();
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t nth = int64_t(gridDim.x) * blockDim.x;
    const int64_t vec_end = aligned16(input, output) ? (total / VEC) * VEC : 0;
    elem::unary_run<T>(input, output, total, vec_end, tid, nth, add_to, UnaryApply<Type>{});
}

// ============================================================
// Host-side launcher
// ============================================================

template <typename T>
Status unary_cuda_impl(const UnaryAttributes& attrs, TensorView& output,
                       std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto& input = inputs[0];
    if (input.numel() == 0) {
        return Status::ok;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const elem::Geometry g = elem::make_geometry(input, output, elem::vec_width<T>());

#define NNOPS_UNARY_LAUNCH(TypeConst)                                                     \
    do {                                                                                  \
        if (g.flat) {                                                                     \
            unary_flat_kernel<T, TypeConst><<<g.grid, kCudaBlockSize, 0, stream>>>(       \
                input.ptr<T>(), output.ptr<T>(), g.total, attrs.add_to);                  \
        } else {                                                                          \
            unary_kernel<T, TypeConst><<<g.grid, g.block, 0, stream>>>(                   \
                input.ptr<T>(), output.ptr<T>(), g.rows, g.cols, g.in_ld, g.out_ld,       \
                attrs.add_to);                                                            \
        }                                                                                 \
    } while (false)

    switch (attrs.type) {
    case UnaryType::Exp: NNOPS_UNARY_LAUNCH(UnaryType::Exp); break;
    case UnaryType::Log: NNOPS_UNARY_LAUNCH(UnaryType::Log); break;
    case UnaryType::Sin: NNOPS_UNARY_LAUNCH(UnaryType::Sin); break;
    case UnaryType::Cos: NNOPS_UNARY_LAUNCH(UnaryType::Cos); break;
    case UnaryType::Tan: NNOPS_UNARY_LAUNCH(UnaryType::Tan); break;
    case UnaryType::Tanh: NNOPS_UNARY_LAUNCH(UnaryType::Tanh); break;
    case UnaryType::Abs: NNOPS_UNARY_LAUNCH(UnaryType::Abs); break;
    case UnaryType::Neg: NNOPS_UNARY_LAUNCH(UnaryType::Neg); break;
    case UnaryType::Sqrt: NNOPS_UNARY_LAUNCH(UnaryType::Sqrt); break;
    case UnaryType::Erf: NNOPS_UNARY_LAUNCH(UnaryType::Erf); break;
    case UnaryType::Round: NNOPS_UNARY_LAUNCH(UnaryType::Round); break;
    case UnaryType::Ceil: NNOPS_UNARY_LAUNCH(UnaryType::Ceil); break;
    case UnaryType::Floor: NNOPS_UNARY_LAUNCH(UnaryType::Floor); break;
    case UnaryType::Recip: NNOPS_UNARY_LAUNCH(UnaryType::Recip); break;
    case UnaryType::Sign: NNOPS_UNARY_LAUNCH(UnaryType::Sign); break;
    case UnaryType::Exp2: NNOPS_UNARY_LAUNCH(UnaryType::Exp2); break;
    case UnaryType::Log2: NNOPS_UNARY_LAUNCH(UnaryType::Log2); break;
    case UnaryType::Log10: NNOPS_UNARY_LAUNCH(UnaryType::Log10); break;
    case UnaryType::Asin: NNOPS_UNARY_LAUNCH(UnaryType::Asin); break;
    case UnaryType::Acos: NNOPS_UNARY_LAUNCH(UnaryType::Acos); break;
    case UnaryType::Atan: NNOPS_UNARY_LAUNCH(UnaryType::Atan); break;
    case UnaryType::Sinh: NNOPS_UNARY_LAUNCH(UnaryType::Sinh); break;
    case UnaryType::Cosh: NNOPS_UNARY_LAUNCH(UnaryType::Cosh); break;
    case UnaryType::Asinh: NNOPS_UNARY_LAUNCH(UnaryType::Asinh); break;
    case UnaryType::Acosh: NNOPS_UNARY_LAUNCH(UnaryType::Acosh); break;
    case UnaryType::Atanh: NNOPS_UNARY_LAUNCH(UnaryType::Atanh); break;
    case UnaryType::Erfc: NNOPS_UNARY_LAUNCH(UnaryType::Erfc); break;
    case UnaryType::Square: NNOPS_UNARY_LAUNCH(UnaryType::Square); break;
    case UnaryType::Rsqrt: NNOPS_UNARY_LAUNCH(UnaryType::Rsqrt); break;
    case UnaryType::Trunc: NNOPS_UNARY_LAUNCH(UnaryType::Trunc); break;
    case UnaryType::Expm1: NNOPS_UNARY_LAUNCH(UnaryType::Expm1); break;
    case UnaryType::Log1p: NNOPS_UNARY_LAUNCH(UnaryType::Log1p); break;
    }
#undef NNOPS_UNARY_LAUNCH
    return cuda_launch_status();
}

// ============================================================
// Quantized route — dequantize, apply, requantize in one pass
// ============================================================

/// The device functor the shared quantized row kernel runs.
struct UnaryQuantOp {
    UnaryType type;
    __device__ float operator()(float x) const { return get_unary_fn(type)(x); }
};

template <class InT, class OutT>
Status unary_quant_cuda(const UnaryAttributes& attrs, TensorView& output, const TensorView& input,
                        cudaStream_t stream)
{
    if (attrs.add_to) {
        return Status::unsupported;
    }
    // Round/Ceil/Floor/Trunc have no quantized meaning; refuse rather than fall
    // through, matching the CPU contract.
    if (attrs.type == UnaryType::Round || attrs.type == UnaryType::Ceil ||
        attrs.type == UnaryType::Floor || attrs.type == UnaryType::Trunc) {
        return Status::unsupported;
    }
    return qelem::launch_quant_unary<InT, OutT>(input, output, UnaryQuantOp{attrs.type}, stream);
}

template <class InT>
Status unary_quant_pair(const UnaryAttributes& attrs, TensorView& output,
                        std::span<const TensorView> inputs, cudaStream_t stream)
{
    if (output.data_type() == DataType::s8) {
        return unary_quant_cuda<InT, int8_t>(attrs, output, inputs[0], stream);
    }
    return unary_quant_cuda<InT, uint8_t>(attrs, output, inputs[0], stream);
}

// ============================================================
// Entry point
// ============================================================

Status unary_cuda(const UnaryAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const DataType dtype = inputs[0].data_type();
    const DataType out_dtype = output.data_type();
    const bool in_int = dtype == DataType::s8 || dtype == DataType::u8;
    const bool out_int = out_dtype == DataType::s8 || out_dtype == DataType::u8;
    if (in_int || out_int) {
        if (!in_int || !out_int) {
            return Status::invalid_argument;
        }
        const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
        if (dtype == DataType::s8) {
            return unary_quant_pair<int8_t>(attrs, output, inputs, stream);
        }
        return unary_quant_pair<uint8_t>(attrs, output, inputs, stream);
    }
    return dispatch_float_dtype(dtype, [&](auto tag) {
        return unary_cuda_impl<typename decltype(tag)::type>(attrs, output, inputs, ctx);
    });
}

} // namespace nnops::backend::cuda
