/// @file activation.cu
/// @brief CUDA implementation of activation functions.
///
/// Element-wise operations — flat grid, each thread strides over the tensor.
/// All 8 activation types supported: Relu, LeakyRelu, Sigmoid, Tanh,
/// Gelu, Silu (Swish), HardSwish, Elu.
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
#include "quant_elementwise.cuh"
#include "nnops/ops/activation.hpp"
#include "nnops/detail/assert.hpp"

namespace nnops::backend::cuda {

// ============================================================
// Device activation functions (compute a single element)
// ============================================================

__device__ inline float activation_relu(float x, float, float) { return fmaxf(x, 0.0f); }

__device__ inline float activation_leaky_relu(float x, float alpha, float)
{
    return (x > 0.0f) ? x : alpha * x;
}

__device__ inline float activation_sigmoid(float x, float, float)
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ inline float activation_tanh(float x, float, float) { return tanhf(x); }

__device__ inline float activation_gelu(float x, float, float)
{
    const float c = 0.7978845608028654f; // sqrt(2/pi)
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

__device__ inline float activation_silu(float x, float, float) { return x / (1.0f + expf(-x)); }

__device__ inline float activation_hard_swish(float x, float, float beta)
{
    float relu6 = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
    return x * relu6 * (beta / 6.0f);
}

__device__ inline float activation_elu(float x, float alpha, float)
{
    return (x > 0.0f) ? x : alpha * (expf(x) - 1.0f);
}

__device__ inline float activation_hard_sigmoid(float x, float alpha, float beta)
{
    return fminf(fmaxf(alpha * x + beta, 0.0f), 1.0f);
}

__device__ inline float activation_softplus(float x, float, float beta)
{
    const float z = beta * x;
    return (fmaxf(z, 0.0f) + log1pf(expf(-fabsf(z)))) / beta;
}

__device__ inline float activation_selu(float x, float alpha, float scale)
{
    return scale * ((x > 0.0f) ? x : alpha * (expf(x) - 1.0f));
}

__device__ inline float activation_mish(float x, float, float)
{
    return x * tanhf(fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))));
}

__device__ inline float activation_gelu_exact(float x, float, float)
{
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

__device__ inline float activation_quick_gelu(float x, float alpha, float)
{
    return x / (1.0f + expf(-alpha * x));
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
    } else {
        return x;
    }
}

// ============================================================
// Main activation CUDA kernel — row-by-row, pitch-aware
// ============================================================

/// One 128-bit lane per thread step. An unaligned row (a 2-byte dtype with an
/// odd last dim leaves alternate rows off the 16 B bound) drops to the scalar
/// loop instead, and so does the tail.
template <typename T, ActivationType Type>
__global__ void activation_kernel(const T* __restrict__ input, T* __restrict__ output,
                                  int64_t num_rows, int64_t last_dim, int64_t in_row_stride,
                                  int64_t out_row_stride, float alpha, float beta, bool add_to)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;

    const int tid = threadIdx.x;
    const int row = blockIdx.x;

    if (row >= num_rows)
        return;

    const T* in_row = input + row * in_row_stride;
    T* out_row = output + row * out_row_stride;

    const int64_t vec_end = aligned16(in_row, out_row) ? (last_dim / VEC) * VEC : 0;
    for (int64_t i = tid * VEC; i < vec_end; i += int64_t(blockDim.x) * VEC) {
        float v[VEC];
        load_channels<T, VEC>(&in_row[i], v);
        float r[VEC];
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            r[k] = activation_apply<Type>(v[k], alpha, beta);
        }
        if (add_to) {
            float o[VEC];
            load_channels<T, VEC>(&out_row[i], o);
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                r[k] += o[k];
            }
        }
        store_channels<T, VEC>(&out_row[i], r);
    }

    for (int64_t i = vec_end + tid; i < last_dim; i += blockDim.x) {
        float x = s_load(&in_row[i]);
        float rv = activation_apply<Type>(x, alpha, beta);
        if (add_to) {
            s_store(&out_row[i], s_load(&out_row[i]) + rv);
        } else {
            s_store(&out_row[i], rv);
        }
    }
}

// ============================================================
// Flat kernel for 1D / scalar tensors
// ============================================================

template <typename T, ActivationType Type>
__global__ void activation_flat_kernel(const T* __restrict__ input, T* __restrict__ output,
                                       int64_t total, float alpha, float beta, bool add_to)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;

    const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = int64_t(gridDim.x) * blockDim.x;

    const int64_t vec_end = aligned16(input, output) ? (total / VEC) * VEC : 0;
    for (int64_t i = lane * VEC; i < vec_end; i += step * VEC) {
        float v[VEC];
        load_channels<T, VEC>(&input[i], v);
        float r[VEC];
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            r[k] = activation_apply<Type>(v[k], alpha, beta);
        }
        if (add_to) {
            float o[VEC];
            load_channels<T, VEC>(&output[i], o);
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                r[k] += o[k];
            }
        }
        store_channels<T, VEC>(&output[i], r);
    }

    for (int64_t i = vec_end + lane; i < total; i += step) {
        float x = s_load(&input[i]);
        float rv = activation_apply<Type>(x, alpha, beta);
        if (add_to) {
            s_store(&output[i], s_load(&output[i]) + rv);
        } else {
            s_store(&output[i], rv);
        }
    }
}

// ============================================================
// Host-side launcher
// ============================================================

template <typename T>
void activation_cuda_impl(const ActivationAttributes& attrs, TensorView& output,
                          std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const int64_t total = input.numel();
    if (total == 0)
        return;

    const int64_t rank = input.rank();
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    // Row geometry (only meaningful above rank 1) and the flat grid, both
    // independent of the activation type, so the launch switch only picks the
    // kernel instantiation.
    const int64_t last_dim = rank >= 2
                                 ? ((rank >= 3 && is_channel_last(input.layout()))
                                        ? input.shape(rank - 2) * input.shape(rank - 1)
                                        : input.shape(rank - 1))
                                 : total;
    const int64_t num_rows = input.total_rows();
    const int64_t in_row_stride = input.row_stride_elems();
    const int64_t out_row_stride = output.row_stride_elems();
    const int row_block = std::max(1, std::min(static_cast<int>(last_dim), kCudaBlockSize));
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    const int flat_grid = std::min(
        static_cast<int>(ceil_div(total, static_cast<int64_t>(kCudaBlockSize) * VEC)), 65535);

#define NNOPS_ACT_LAUNCH(TypeConst)                                                       \
    do {                                                                                  \
        if (rank <= 1) {                                                                  \
            activation_flat_kernel<T, TypeConst><<<flat_grid, kCudaBlockSize, 0, stream>>>( \
                input.ptr<T>(), output.ptr<T>(), total, attrs.alpha, attrs.beta, attrs.add_to); \
        } else {                                                                          \
            activation_kernel<T, TypeConst><<<num_rows, row_block, 0, stream>>>(          \
                input.ptr<T>(), output.ptr<T>(), num_rows, last_dim, in_row_stride,        \
                out_row_stride, attrs.alpha, attrs.beta, attrs.add_to);                    \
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
    case ActivationType::PRelu:
        // Rejected by the operator's entry: the slope is a second input.
        break;
    }
#undef NNOPS_ACT_LAUNCH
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
    switch (dtype) {
    case DataType::f32:
        activation_cuda_impl<float>(attrs, output, inputs, ctx);
        return Status::ok;
    case DataType::f16:
        activation_cuda_impl<__half>(attrs, output, inputs, ctx);
        return Status::ok;
    case DataType::bf16:
        activation_cuda_impl<__nv_bfloat16>(attrs, output, inputs, ctx);
        return Status::ok;
    default:
        return Status::unsupported;
    }
    return Status::ok;
}

} // namespace nnops::backend::cuda
