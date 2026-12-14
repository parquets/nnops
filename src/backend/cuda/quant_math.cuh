/// @file quant_math.cuh
/// @brief The stored-integer quantization primitive shared by the CUDA fused
///        elementwise, quantization and staging routes.

#pragma once

#include <cuda_runtime.h>

#include <type_traits>

namespace nnops::backend::cuda {

/// f32 -> s8/u8: scale, round to nearest even, add the zero point and saturate
/// to the storage range (ONNX QuantizeLinear order).
template <class T> __device__ inline T quantize_round(float v, float inv_scale, float zp) noexcept
{
    constexpr float kLo = std::is_same_v<T, uint8_t> ? 0.0f : -128.0f;
    constexpr float kHi = std::is_same_v<T, uint8_t> ? 255.0f : 127.0f;
    const float q = fminf(fmaxf(rintf(v * inv_scale) + zp, kLo), kHi);
    return static_cast<T>(q);
}

} // namespace nnops::backend::cuda
