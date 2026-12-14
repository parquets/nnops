/// @file device_activation.cuh
/// @brief Shared device activation math: the accurate forms used by the
///        standalone activation operator, gate combines, RNNs and the operator
///        epilogues, plus the fast transcendental forms the tensor-core
///        epilogues select when their destination precision permits it.

#pragma once

#include <cuda_runtime.h>

#include <cmath>

namespace nnops::backend::cuda {

// ============================================================
// Accurate forms
// ============================================================

__device__ inline float act_relu(float x) { return fmaxf(x, 0.0f); }

__device__ inline float act_relu6(float x) { return fminf(fmaxf(x, 0.0f), 6.0f); }

__device__ inline float act_leaky_relu(float x, float alpha)
{
    return (x > 0.0f) ? x : alpha * x;
}

__device__ inline float act_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ inline float act_tanh(float x) { return tanhf(x); }

__device__ inline float act_gelu(float x)
{
    constexpr float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

__device__ inline float act_silu(float x) { return x / (1.0f + expf(-x)); }

__device__ inline float act_hard_swish(float x, float beta)
{
    const float r = act_relu6(x + 3.0f);
    return x * r * (beta / 6.0f);
}

__device__ inline float act_elu(float x, float alpha)
{
    return (x > 0.0f) ? x : alpha * (expf(x) - 1.0f);
}

__device__ inline float act_gelu_exact(float x)
{
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

__device__ inline float act_hard_sigmoid(float x, float alpha, float beta)
{
    return fminf(fmaxf(alpha * x + beta, 0.0f), 1.0f);
}

__device__ inline float act_softplus(float x, float beta)
{
    const float z = beta * x;
    return (fmaxf(z, 0.0f) + log1pf(expf(-fabsf(z)))) / beta;
}

__device__ inline float act_selu(float x, float alpha, float scale)
{
    return scale * ((x > 0.0f) ? x : alpha * (expf(x) - 1.0f));
}

__device__ inline float act_mish(float x)
{
    return x * tanhf(fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))));
}

__device__ inline float act_quick_gelu(float x, float alpha)
{
    return x / (1.0f + expf(-alpha * x));
}

// ============================================================
// Fast forms (the 16-bit / epilogue tolerance)
// ============================================================

/// tanh from one exponential, two instructions against libdevice tanhf's
/// polynomial and range reduction. Written as (e^2x - 1)/(e^2x + 1) rather
/// than 1 - 2/(e^2x + 1): the latter cancels near zero.
__device__ __forceinline__ float fast_tanh(float x)
{
    if (x > 15.0f) {
        return 1.0f;
    }
    if (x < -15.0f) {
        return -1.0f;
    }
    const float e = __expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

__device__ __forceinline__ float fast_sigmoid(float x)
{
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_silu(float x)
{
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_gelu(float x)
{
    constexpr float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + fast_tanh(c * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float fast_elu(float x, float alpha)
{
    return (x > 0.0f) ? x : alpha * (__expf(x) - 1.0f);
}

} // namespace nnops::backend::cuda
