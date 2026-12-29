/// @file conv_i8_common.cuh
/// @brief Shared pieces of the CUDA quantized convolution family: the int8
///        implicit-GEMM tile, the zero-point compensation, the epilogue and
///        the activation-plane quantizer.
///
/// The tile is Conv2D's int8 tile (64x64x64, three stages, 256 threads) and the
/// compensation is Conv2D's as well: the raw MMA accumulate is
/// `sum(q_x * q_w)`; subtracting `zp_x * R_b[n] + (R_a[m] - K * zp_x) * zp_w[n]`
/// recovers `sum((q_x - zp_x) * (q_w - zp_w))`. Invalid taps enter the A panel
/// as `zp_x` (so their product is exactly zero after compensation) and padded
/// k positions as 0.

#pragma once

#include "../cuda_common.cuh"
#include "../epi_quant.h"
#include "../matmul/gemm_common.cuh"
#include "../matmul/matmul_i8.cuh"
#include "../matmul/matmul_i8_common.cuh"
#include "../quant_math.cuh"
#include "conv2d_common.cuh"

#include <nnops/core/epilogue.hpp>
#include <nnops/core/status.hpp>
#include <nnops/core/tensor_view.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace nnops::backend::cuda {

/// The conv int8 routes' output shape: 0 f32, 1 f16, 2 s8, 3 u8.
struct ConvI8Aux {
    int out_kind = 0;
    float out_scale = 1.0f;
    int32_t out_zp = 0;
    const float* w_scale = nullptr;
    const int32_t* w_zp = nullptr;
    float w_scale_scalar = 1.0f;
    int32_t w_zp_scalar = 0;
    float sc_x = 1.0f;
    int32_t zp_x = 0;
    const int32_t* r_b = nullptr;
};

__device__ inline float conv_i8_w_scale(const ConvI8Aux& a, int64_t oc) noexcept
{
    return a.w_scale != nullptr ? a.w_scale[oc] : a.w_scale_scalar;
}

__device__ inline int32_t conv_i8_w_zp(const ConvI8Aux& a, int64_t oc) noexcept
{
    return a.w_zp != nullptr ? a.w_zp[oc] : a.w_zp_scalar;
}

/// The integer destination's write-back: int32 bias, Relu, ONNX requant. The
/// CPU reference ignores every other epilogue stage on an integer destination.
__device__ inline int32_t conv_i8_int_code(const ConvI8Aux& a, int32_t v, float s_w,
                                           const void* bias, int64_t oc, bool has_bias,
                                           bool relu) noexcept
{
    if (has_bias) {
        v += static_cast<const int32_t*>(bias)[oc];
    }
    if (relu) {
        v = v < 0 ? 0 : v;
    }
    const float mult = (s_w * a.sc_x) / a.out_scale;
    if (a.out_kind == 2) { // s8
        const float zpf = static_cast<float>(a.out_zp);
        float x = float(v) * mult;
        x = fminf(fmaxf(x, -128.0f - zpf), 127.0f - zpf);
        return int32_t(rintf(x)) + a.out_zp;
    }
    const float zpf = static_cast<float>(a.out_zp);
    float x = float(v) * mult;
    x = fminf(fmaxf(x, 0.0f - zpf), 255.0f - zpf);
    return int32_t(rintf(x)) + a.out_zp;
}

/// The fp destination's value: dequantize, bias in the destination's storage
/// (f32/f16), the epilogue chain, then the epilogue's quant stage.
__device__ inline float conv_i8_fp_value(const ConvParams& p, const ConvI8Aux& a,
                                         int32_t v, float s_w, const void* bias,
                                         int64_t oc, bool has_bias) noexcept
{
    float f = float(v) * (s_w * a.sc_x);
    if (has_bias) {
        if (a.out_kind == 1) {
            f += __half2float(static_cast<const __half*>(bias)[oc]);
        } else {
            f += static_cast<const float*>(bias)[oc];
        }
    }
    f = gemm_finish_epilogue(p.qdq, p.epilogue, p.ep_alpha, p.ep_beta, p.min_clip,
                             p.max_clip, f);
    return epi_quant_apply(p, f, oc);
}

/// One element's finished value, stored in the output type selected by kind.
template <class Store>
__device__ inline void conv_i8_finish(const ConvParams& p, const ConvI8Aux& a, int32_t v,
                                      float s_w, const void* bias, int64_t oc,
                                      bool has_bias, Store&& store) noexcept
{
    if (a.out_kind == 2 || a.out_kind == 3) {
        const int32_t code =
            conv_i8_int_code(a, v, s_w, bias, oc, has_bias,
                             p.epilogue == EpilogueActivateType::Relu);
        store(code);
        return;
    }
    const float f = conv_i8_fp_value(p, a, v, s_w, bias, oc, has_bias);
    store(f);
}

/// Quantize an fp activation into a dense [N][D][H][W][C] byte plane of s8 or
/// u8 codes. The plane always carries the activation's own zero point (for u8
/// storage the kernel's signed-weight MMA reads the u8 codes through the u8s8
/// atom, so no shift is needed).
template <class TIn, class TOut>
__global__ void conv_i8_quant_flat_kernel(const TIn* __restrict__ src,
                                          TOut* __restrict__ dst, int64_t n, float inv_scale,
                                          int32_t zp) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = quantize_round<TOut>(elem_to_float(src[i]), inv_scale, float(zp));
}

template <class TIn, class TOut>
__global__ void conv_i8_quant_strided_kernel(const TIn* __restrict__ src,
                                             TOut* __restrict__ dst, int64_t total, int C,
                                             int W, int H, int D, int64_t in_c, int64_t in_w,
                                             int64_t in_h, int64_t in_d, int64_t in_n,
                                             float inv_scale, int32_t zp) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    int64_t r = i;
    const int c = int(r % C);
    r /= C;
    const int w = int(r % W);
    r /= W;
    const int h = int(r % H);
    r /= H;
    const int d = int(r % D);
    const int64_t nb = r / D;
    dst[i] = quantize_round<TOut>(elem_to_float(src[nb * in_n + int64_t(d) * in_d +
                                                    int64_t(h) * in_h + int64_t(w) * in_w +
                                                    int64_t(c) * in_c]),
                                  inv_scale, float(zp));
}

/// Launch the quantization pass for an NHWC/NDHWC view `act` into `dst`.
inline Status conv_i8_quant_plane(const TensorView& act, DataType qdtype, float scale,
                                  int32_t zp, void* dst, int64_t dst_bytes,
                                  cudaStream_t stream) {
    const DataType dt = act.data_type();
    if (dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) {
        return Status::unsupported;
    }
    if (qdtype != DataType::s8 && qdtype != DataType::u8) {
        return Status::unsupported;
    }
    const int64_t total = act.numel();
    if (total <= 0) {
        return Status::ok;
    }
    if (act.rank() != 4 && act.rank() != 5) {
        return Status::unsupported;
    }
    if (dst_bytes < total) {
        return Status::out_of_memory;
    }
    const bool is3d = act.rank() == 5;
    const int64_t N = act.shape(0);
    const int64_t D = is3d ? act.shape(1) : 1;
    const int64_t H = is3d ? act.shape(2) : act.shape(1);
    const int64_t W = is3d ? act.shape(3) : act.shape(2);
    const int64_t C = is3d ? act.shape(4) : act.shape(3);
    const int64_t in_n = act.stride_elems(0);
    const int64_t in_d = is3d ? act.stride_elems(1) : 0;
    const int64_t in_h = act.stride_elems(is3d ? 2 : 1);
    const int64_t in_w = act.stride_elems(is3d ? 3 : 2);
    const int64_t in_c = act.stride_elems(is3d ? 4 : 3);
    const bool flat = in_c == 1 && in_w == C && in_h == W * C && in_n == D * H * W * C &&
                      (!is3d || in_d == H * W * C);
    const float inv = 1.0f / scale;
    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
    const auto launch = [&](auto tag_in, auto tag_out) {
        using TIn = decltype(tag_in);
        using TOut = decltype(tag_out);
        const TIn* src = static_cast<const TIn*>(act.ptr<const void>());
        TOut* out = static_cast<TOut*>(dst);
        if (flat) {
            conv_i8_quant_flat_kernel<TIn, TOut>
                <<<blocks, kThreads, 0, stream>>>(src, out, total, inv, zp);
        } else {
            conv_i8_quant_strided_kernel<TIn, TOut><<<blocks, kThreads, 0, stream>>>(
                src, out, total, int(C), int(W), int(H), int(D), in_c, in_w, in_h, in_d, in_n,
                inv, zp);
        }
    };
    if (qdtype == DataType::u8) {
        if (dt == DataType::f32) {
            launch(float{}, uint8_t{});
        } else if (dt == DataType::f16) {
            launch(__half{}, uint8_t{});
        } else {
            launch(__nv_bfloat16{}, uint8_t{});
        }
    } else {
        if (dt == DataType::f32) {
            launch(float{}, int8_t{});
        } else if (dt == DataType::f16) {
            launch(__half{}, int8_t{});
        } else {
            launch(__nv_bfloat16{}, int8_t{});
        }
    }
    return cuda_launch_status();
}

/// Stage a per-channel host array (scale or zero point) into `ws` and return the
/// device pointer, or nullptr when the host pointer is absent (scalar fallback).
inline const void* conv_i8_stage_array(const void* host, int64_t count, void* dst,
                                       cudaStream_t stream) {
    if (host == nullptr || count <= 0) {
        return nullptr;
    }
    cudaMemcpyAsync(dst, host, size_t(count) * 4, cudaMemcpyHostToDevice, stream);
    return dst;
}

/// `I8TileShape` panel arguments of the shared int8 conv tile.
using ConvShapeI8 = I8TileShape<32, 16, 2, 4, 64, 3, 3>;

} // namespace nnops::backend::cuda
