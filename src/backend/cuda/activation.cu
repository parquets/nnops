/// @file activation.cu
/// @brief CUDA implementation of activation functions.
///
/// Element-wise operations — flat grid, each thread strides over the tensor.
/// Every activation type is supported except PRelu (which needs a slope
/// tensor): Relu, LeakyRelu, Sigmoid, Tanh, Gelu, Silu (Swish), HardSwish,
/// Elu, HardSigmoid, Softplus, Selu, Mish, GeluExact, QuickGelu, CELU,
/// Shrink, Threshold and BNLL.
///
/// The op moves two elements per unit of work and does one scalar function on
/// each, so it is a bandwidth kernel and the loads are 128-bit lanes: a 2-byte
/// dtype fills a warp's 128 B transaction with 8 per thread, a 4-byte one with
/// 4. The row base has to sit on the 16 B bound for that, so a row that does not
/// — and the tail of one that does — walks the scalar loop.
///
/// f32, f16 and bf16 run the element functions above. The quantized route takes
/// an s8/u8 input and output and fuses the two conversions around the same
/// device functions: dequantize each element with its row's parameters, apply
/// the activation in f32, requantize with the output's. It walks the tensor as
/// dense rows of the last dim, the decomposition the CPU's fused transform
/// uses, and refuses add_to (there is no float destination to accumulate into).
///
/// Workspace: not used.

#include "cuda_common.cuh"
#include "device_activation.cuh"
#include "elementwise_common.cuh"
#include "quant_elementwise.cuh"
#include "nnops/ops/activation.hpp"
#include "nnops/detail/assert.hpp"

namespace nnops::backend::cuda {

// ============================================================
// Device activation functions (compute a single element)
// ============================================================

__device__ inline float activation_relu(float x, float, float) { return act_relu(x); }

__device__ inline float activation_leaky_relu(float x, float alpha, float)
{
    return act_leaky_relu(x, alpha);
}

__device__ inline float activation_sigmoid(float x, float, float) { return act_sigmoid(x); }

__device__ inline float activation_tanh(float x, float, float) { return act_tanh(x); }

__device__ inline float activation_gelu(float x, float, float) { return act_gelu(x); }

__device__ inline float activation_silu(float x, float, float) { return act_silu(x); }

__device__ inline float activation_hard_swish(float x, float, float beta)
{
    return act_hard_swish(x, beta);
}

__device__ inline float activation_elu(float x, float alpha, float)
{
    return act_elu(x, alpha);
}

__device__ inline float activation_hard_sigmoid(float x, float alpha, float beta)
{
    return act_hard_sigmoid(x, alpha, beta);
}

__device__ inline float activation_softplus(float x, float, float beta)
{
    return act_softplus(x, beta);
}

__device__ inline float activation_selu(float x, float alpha, float scale)
{
    return act_selu(x, alpha, scale);
}

__device__ inline float activation_mish(float x, float, float) { return act_mish(x); }

__device__ inline float activation_gelu_exact(float x, float, float)
{
    return act_gelu_exact(x);
}

__device__ inline float activation_quick_gelu(float x, float alpha, float)
{
    return act_quick_gelu(x, alpha);
}

__device__ inline float activation_celu(float x, float alpha, float)
{
    return x < 0.0f ? alpha * (expf(x / alpha) - 1.0f) : x;
}

__device__ inline float activation_shrink(float x, float alpha, float beta)
{
    return x < -beta ? x + alpha : (x > beta ? x - alpha : 0.0f);
}

__device__ inline float activation_threshold(float x, float alpha, float)
{
    return x > alpha ? 1.0f : 0.0f;
}

__device__ inline float activation_bnll(float x, float, float)
{
    return act_softplus(x, 1.0f);
}

// ============================================================
// Function pointer type for activation
// ============================================================

using ActivationFn = float (*)(float, float, float);

__device__ ActivationFn get_activation_fn(ActivationType type)
{
    switch (type) {
    case ActivationType::Relu:
        return activation_relu;
    case ActivationType::LeakyRelu:
        return activation_leaky_relu;
    case ActivationType::Sigmoid:
        return activation_sigmoid;
    case ActivationType::Tanh:
        return activation_tanh;
    case ActivationType::Gelu:
        return activation_gelu;
    case ActivationType::Silu:
        return activation_silu;
    case ActivationType::HardSwish:
        return activation_hard_swish;
    case ActivationType::Elu:
        return activation_elu;
    case ActivationType::HardSigmoid:
        return activation_hard_sigmoid;
    case ActivationType::Softplus:
        return activation_softplus;
    case ActivationType::Selu:
        return activation_selu;
    case ActivationType::Mish:
        return activation_mish;
    case ActivationType::GeluExact:
        return activation_gelu_exact;
    case ActivationType::QuickGelu:
        return activation_quick_gelu;
    case ActivationType::CELU:
        return activation_celu;
    case ActivationType::Shrink:
        return activation_shrink;
    case ActivationType::Threshold:
        return activation_threshold;
    case ActivationType::BNLL:
        return activation_bnll;
    case ActivationType::PRelu:
        return activation_relu; // rejected on entry
    }
    return activation_relu;
}

/// The activation as a compile-time choice. The kernels used to call through
/// `get_activation_fn(type)`, a device function pointer: that call cannot be
/// inlined, so every element paid an indirect branch and the vector lane could
/// not be scheduled around the function body. Templating the kernel on the type
/// turns each into straight-line code. The quantized route keeps the pointer
/// (its conversion work dwarfs the call).
template <ActivationType Type>
__device__ inline float activation_apply(float x, float alpha, float beta)
{
    if constexpr (Type == ActivationType::Relu) {
        return activation_relu(x, alpha, beta);
    } else if constexpr (Type == ActivationType::LeakyRelu) {
        return activation_leaky_relu(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Sigmoid) {
        return activation_sigmoid(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Tanh) {
        return activation_tanh(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Gelu) {
        return activation_gelu(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Silu) {
        return activation_silu(x, alpha, beta);
    } else if constexpr (Type == ActivationType::HardSwish) {
        return activation_hard_swish(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Elu) {
        return activation_elu(x, alpha, beta);
    } else if constexpr (Type == ActivationType::HardSigmoid) {
        return activation_hard_sigmoid(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Softplus) {
        return activation_softplus(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Selu) {
        return activation_selu(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Mish) {
        return activation_mish(x, alpha, beta);
    } else if constexpr (Type == ActivationType::GeluExact) {
        return activation_gelu_exact(x, alpha, beta);
    } else if constexpr (Type == ActivationType::QuickGelu) {
        return activation_quick_gelu(x, alpha, beta);
    } else if constexpr (Type == ActivationType::CELU) {
        return activation_celu(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Shrink) {
        return activation_shrink(x, alpha, beta);
    } else if constexpr (Type == ActivationType::Threshold) {
        return activation_threshold(x, alpha, beta);
    } else if constexpr (Type == ActivationType::BNLL) {
        return activation_bnll(x, alpha, beta);
    } else {
        return x;
    }
}

/// The functor the shared elementwise vector loop calls.
template <ActivationType Type> struct ActivationApply {
    float alpha;
    float beta;
    __device__ __forceinline__ float operator()(float x) const
    {
        return activation_apply<Type>(x, alpha, beta);
    }
};

// ============================================================
// Main activation CUDA kernels - row-by-row and flat
// ============================================================

/// One 128-bit lane per thread step; the shared unary_run covers the tail and
/// any row whose base is not on the 16 B bound.
template <typename T, ActivationType Type>
__global__ void activation_kernel(const T* __restrict__ input, T* __restrict__ output,
                                  int64_t num_rows, int64_t last_dim, int64_t in_row_stride,
                                  int64_t out_row_stride, float alpha, float beta, bool add_to)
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
                       ActivationApply<Type>{alpha, beta});
}

template <typename T, ActivationType Type>
__global__ void activation_flat_kernel(const T* __restrict__ input, T* __restrict__ output,
                                       int64_t total, float alpha, float beta, bool add_to)
{
    constexpr int VEC = elem::vec_width<T>();
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t nth = int64_t(gridDim.x) * blockDim.x;
    const int64_t vec_end = aligned16(input, output) ? (total / VEC) * VEC : 0;
    elem::unary_run<T>(input, output, total, vec_end, tid, nth, add_to,
                       ActivationApply<Type>{alpha, beta});
}

// ============================================================
// Host-side launcher
// ============================================================

template <typename T>
Status activation_cuda_impl(const ActivationAttributes& attrs, TensorView& output,
                            std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto& input = inputs[0];
    if (input.numel() == 0) {
        return Status::ok;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const elem::Geometry g = elem::make_geometry(input, output, elem::vec_width<T>());

#define NNOPS_ACT_LAUNCH(TypeConst)                                                       \
    do {                                                                                  \
        if (g.flat) {                                                                     \
            activation_flat_kernel<T, TypeConst><<<g.grid, kCudaBlockSize, 0, stream>>>(  \
                input.ptr<T>(), output.ptr<T>(), g.total, attrs.alpha, attrs.beta,        \
                attrs.add_to);                                                            \
        } else {                                                                          \
            activation_kernel<T, TypeConst><<<g.grid, g.block, 0, stream>>>(              \
                input.ptr<T>(), output.ptr<T>(), g.rows, g.cols, g.in_ld, g.out_ld,       \
                attrs.alpha, attrs.beta, attrs.add_to);                                   \
        }                                                                                 \
    } while (false)

    switch (attrs.type) {
    case ActivationType::Relu: NNOPS_ACT_LAUNCH(ActivationType::Relu); break;
    case ActivationType::LeakyRelu: NNOPS_ACT_LAUNCH(ActivationType::LeakyRelu); break;
    case ActivationType::Sigmoid: NNOPS_ACT_LAUNCH(ActivationType::Sigmoid); break;
    case ActivationType::Tanh: NNOPS_ACT_LAUNCH(ActivationType::Tanh); break;
    case ActivationType::Gelu: NNOPS_ACT_LAUNCH(ActivationType::Gelu); break;
    case ActivationType::Silu: NNOPS_ACT_LAUNCH(ActivationType::Silu); break;
    case ActivationType::HardSwish: NNOPS_ACT_LAUNCH(ActivationType::HardSwish); break;
    case ActivationType::Elu: NNOPS_ACT_LAUNCH(ActivationType::Elu); break;
    case ActivationType::HardSigmoid: NNOPS_ACT_LAUNCH(ActivationType::HardSigmoid); break;
    case ActivationType::Softplus: NNOPS_ACT_LAUNCH(ActivationType::Softplus); break;
    case ActivationType::Selu: NNOPS_ACT_LAUNCH(ActivationType::Selu); break;
    case ActivationType::Mish: NNOPS_ACT_LAUNCH(ActivationType::Mish); break;
    case ActivationType::GeluExact: NNOPS_ACT_LAUNCH(ActivationType::GeluExact); break;
    case ActivationType::QuickGelu: NNOPS_ACT_LAUNCH(ActivationType::QuickGelu); break;
    case ActivationType::CELU: NNOPS_ACT_LAUNCH(ActivationType::CELU); break;
    case ActivationType::Shrink: NNOPS_ACT_LAUNCH(ActivationType::Shrink); break;
    case ActivationType::Threshold: NNOPS_ACT_LAUNCH(ActivationType::Threshold); break;
    case ActivationType::BNLL: NNOPS_ACT_LAUNCH(ActivationType::BNLL); break;
    case ActivationType::PRelu:
        return Status::unsupported;
    }
#undef NNOPS_ACT_LAUNCH
    return cuda_launch_status();
}

// ============================================================
// Quantized route — dequantize, activate, requantize in one pass
// ============================================================

/// The device functor the shared quantized row kernel runs.
struct ActivationQuantOp {
    ActivationType type;
    float alpha;
    float beta;
    __device__ float operator()(float x) const { return get_activation_fn(type)(x, alpha, beta); }
};

template <class InT, class OutT>
Status activation_quant_cuda(const ActivationAttributes& attrs, TensorView& output,
                             const TensorView& input, cudaStream_t stream)
{
    if (attrs.add_to) {
        return Status::unsupported;
    }
    return qelem::launch_quant_unary<InT, OutT>(
        input, output, ActivationQuantOp{attrs.type, attrs.alpha, attrs.beta}, stream);
}

/// The four storage pairs the fused route carries. Both sides are int8-sized,
/// so one kernel serves each pair with the same lane layout.
template <class InT>
Status activation_quant_pair(const ActivationAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, cudaStream_t stream)
{
    if (output.data_type() == DataType::s8) {
        return activation_quant_cuda<InT, int8_t>(attrs, output, inputs[0], stream);
    }
    return activation_quant_cuda<InT, uint8_t>(attrs, output, inputs[0], stream);
}

// ============================================================
// Entry point
// ============================================================

Status activation_cuda(const ActivationAttributes& attrs, TensorView& output,
                       std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    // PRelu reads a per-channel slope tensor, which the scalar device-function
    // table has no room for.
    if (attrs.type == ActivationType::PRelu) {
        return Status::unsupported;
    }
    const DataType dtype = inputs[0].data_type();
    const DataType out_dtype = output.data_type();
    const bool in_int = dtype == DataType::s8 || dtype == DataType::u8;
    const bool out_int = out_dtype == DataType::s8 || out_dtype == DataType::u8;
    if (in_int || out_int) {
        // No float↔int mixing: the fused route reads and writes integers.
        if (!in_int || !out_int) {
            return Status::invalid_argument;
        }
        const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
        if (dtype == DataType::s8) {
            return activation_quant_pair<int8_t>(attrs, output, inputs, stream);
        }
        return activation_quant_pair<uint8_t>(attrs, output, inputs, stream);
    }
    return dispatch_float_dtype(dtype, [&](auto tag) {
        return activation_cuda_impl<typename decltype(tag)::type>(attrs, output, inputs, ctx);
    });
}

} // namespace nnops::backend::cuda
