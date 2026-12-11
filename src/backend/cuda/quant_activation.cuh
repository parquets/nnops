#pragma once
/// @file quant_activation.cuh
/// @brief The CPU route's `materialize_plane`, on the device: a floating-point
///        activation against a quantized weight is quantized with the
///        activation's own per-tensor parameters before the integer kernel.
///
/// The QDQ graph's unoptimized form leaves a `DequantizeLinear(weight)` as an
/// s8 constant against an f32 activation, with the activation's QuantParams on
/// the view. The CPU convolution quantizes that activation per call; the CUDA
/// integer convolutions read pre-quantized codes, so this header fills the gap.
/// The scratch is freed on the same stream after the launch.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "cuda_common.cuh"

#include <type_traits>

namespace nnops::backend::cuda {

/// Rounds the quotient nearest-even, then adds the zero point (the ONNX
/// QuantizeLinear order the CPU kernels use).
template <class TIn, class TOut>
__global__ void quantize_activation_kernel(const TIn* __restrict__ src,
                                           TOut* __restrict__ dst, int64_t n,
                                           float inv_scale, int32_t zero) {
    constexpr bool kU8 = std::is_same_v<TOut, uint8_t>;
    constexpr int32_t kLo = kU8 ? 0 : -128;
    constexpr int32_t kHi = kU8 ? 255 : 127;
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int32_t q = int32_t(rintf(elem_to_float(src[i]) * inv_scale)) + zero;
    q = q < kLo ? kLo : (q > kHi ? kHi : q);
    dst[i] = TOut(q);
}

template <class TIn>
inline void launch_quantize_activation(const TIn* src, void* dst, int64_t n, DataType qdtype,
                                       float scale, int32_t zero, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    constexpr int kThreads = 256;
    const auto blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
    if (qdtype == DataType::u8) {
        quantize_activation_kernel<TIn, uint8_t>
            <<<blocks, kThreads, 0, stream>>>(src, static_cast<uint8_t*>(dst), n, 1.0f / scale,
                                              zero);
    } else {
        quantize_activation_kernel<TIn, int8_t>
            <<<blocks, kThreads, 0, stream>>>(src, static_cast<int8_t*>(dst), n, 1.0f / scale,
                                              zero);
    }
}

/// A per-call device buffer; async-allocated when the pool allows it, so the
/// free is ordered on the same stream as the kernels that read it.
struct DevScratch {
    void* ptr = nullptr;
    bool async = false;
    cudaStream_t stream = nullptr;

    bool alloc(int64_t bytes, cudaStream_t s) {
        if (bytes <= 0) {
            return true;
        }
        stream = s;
        if (cudaMallocAsync(&ptr, size_t(bytes), s) == cudaSuccess) {
            async = true;
            return true;
        }
        cudaGetLastError();
        if (cudaMalloc(&ptr, size_t(bytes)) == cudaSuccess) {
            return true;
        }
        cudaGetLastError();
        return false;
    }
    ~DevScratch() {
        if (ptr == nullptr) {
            return;
        }
        if (async && cudaFreeAsync(ptr, stream) == cudaSuccess) {
            return;
        }
        cudaGetLastError();
        cudaFree(ptr);
    }
    DevScratch() = default;
    DevScratch(const DevScratch&) = delete;
    DevScratch& operator=(const DevScratch&) = delete;
};

/// Quantize @p act in place with its own per-tensor parameters into @p scratch,
/// rebinding the view to the quantized codes. Returns unsupported when the
/// activation is not flat (the quantizer walks it as one run) or has no usable
/// per-tensor parameters.
inline Status quantize_activation_view(TensorView& act, DataType qdtype, DevScratch& scratch,
                                       cudaStream_t stream) {
    const DataType dt = act.data_type();
    if (dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) {
        return Status::ok;  // already quantized
    }
    const QuantParams qa = act.quant_params();
    // `is_active()` is not the test here: a QAT export can write
    // `QuantizeLinear(x, scale=1, zp=0)`, which is an identity re-quantization
    // with a clamp, not "no quantization". The importer only leaves an s8
    // weight in place when the activation has a QDQ boundary, so a per-tensor
    // scale is always available (1.0 included).
    if (qa.scale_data != nullptr || qa.zero_point_data != nullptr || !(qa.scale > 0.0f) ||
        (qdtype != DataType::u8 && qdtype != DataType::s8)) {
        return Status::unsupported;
    }
    int64_t want = 1;
    for (int64_t d = act.rank() - 1; d >= 0; --d) {
        if (act.shape(d) != 1 && act.stride_elems(d) != want) {
            return Status::unsupported;
        }
        want *= act.shape(d);
    }
    const int64_t n = act.numel();
    if (!scratch.alloc(n, stream)) {
        return Status::out_of_memory;
    }
    if (dt == DataType::f32) {
        launch_quantize_activation(act.ptr<const float>(), scratch.ptr, n, qdtype, qa.scale,
                                   qa.zero_point, stream);
    } else if (dt == DataType::f16) {
        launch_quantize_activation(act.ptr<const __half>(), scratch.ptr, n, qdtype, qa.scale,
                                   qa.zero_point, stream);
    } else {
        launch_quantize_activation(act.ptr<const __nv_bfloat16>(), scratch.ptr, n, qdtype,
                                   qa.scale, qa.zero_point, stream);
    }
    act = TensorView(std::span<const int64_t>(act.shape(), static_cast<size_t>(act.rank())),
                     qdtype, scratch.ptr, act.layout(), qa);
    return Status::ok;
}

} // namespace nnops::backend::cuda
