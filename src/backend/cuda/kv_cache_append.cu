/// @file kv_cache_append.cu
/// @brief CUDA KV-cache append: copy or quantize fresh rows at a device position.

#include "nnops/ops/kv_cache_append.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <utility>

namespace nnops {

namespace {

template <typename T>
__device__ __forceinline__ float load_as_float(const T* p);
template <>
__device__ __forceinline__ float load_as_float<float>(const float* p)
{
    return *p;
}
template <>
__device__ __forceinline__ float load_as_float<__half>(const __half* p)
{
    return __half2float(*p);
}

template <typename PosT>
__device__ __forceinline__ int64_t load_position(const PosT* p)
{
    return static_cast<int64_t>(*p);
}

/// Copy fresh rows into cache [B, H, capacity, D] at `start`. One block copies
/// one (b*H+h, i) row; fresh is [B,H,S,D] or, with fresh_bshd, [B,S,H,D].
template <typename T, typename PosT>
__global__ __launch_bounds__(128) void kv_append_copy_kernel(
    T* __restrict__ cache, const T* __restrict__ fresh,
    const PosT* __restrict__ position, int64_t capacity, int64_t D,
    int64_t heads, int64_t seq, bool fresh_bshd)
{
    const int64_t start = load_position(position);
    const int64_t dst_tok = start + int64_t(blockIdx.x);
    if (dst_tok < 0 || dst_tok >= capacity) {
        return;
    }
    const int64_t i = int64_t(blockIdx.x);
    int64_t bh;
    int64_t src_row;
    if (fresh_bshd) {
        // grid = (seq, heads, batch): no division per block.
        const int64_t b = int64_t(blockIdx.z);
        const int64_t h = int64_t(blockIdx.y);
        bh = b * heads + h;
        src_row = ((b * seq + i) * heads + h) * D;
    } else {
        bh = int64_t(blockIdx.y);
        src_row = (bh * seq + i) * D;
    }
    const int64_t dst_row = (bh * capacity + dst_tok) * D;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(fresh + src_row);
    uint8_t* dst = reinterpret_cast<uint8_t*>(cache + dst_row);
    const int64_t row_bytes = D * static_cast<int64_t>(sizeof(T));
    if ((row_bytes & 15) == 0) {
        const int64_t vecs = row_bytes >> 4;
        for (int64_t v = int64_t(threadIdx.x); v < vecs; v += blockDim.x) {
            *reinterpret_cast<uint4*>(dst + (v << 4)) =
                *reinterpret_cast<const uint4*>(src + (v << 4));
        }
        return;
    }
    for (int64_t i = int64_t(threadIdx.x); i < D; i += blockDim.x) {
        reinterpret_cast<T*>(dst)[i] = reinterpret_cast<const T*>(src)[i];
    }
}

/// Quantize one fresh row into the int8 cache and store its f32 scale.
template <typename T, typename PosT>
__global__ __launch_bounds__(128) void kv_append_q8_kernel(
    int8_t* __restrict__ cache, float* __restrict__ scales,
    const T* __restrict__ fresh, const PosT* __restrict__ position,
    int64_t capacity, int64_t D, int64_t heads, int64_t seq, bool fresh_bshd)
{
    const int64_t start = load_position(position);
    const int64_t dst_tok = start + int64_t(blockIdx.x);
    if (dst_tok < 0 || dst_tok >= capacity) {
        return;
    }
    const int64_t i = int64_t(blockIdx.x);
    int64_t bh;
    int64_t src_row;
    if (fresh_bshd) {
        // grid = (seq, heads, batch): no division per block.
        const int64_t b = int64_t(blockIdx.z);
        const int64_t h = int64_t(blockIdx.y);
        bh = b * heads + h;
        src_row = ((b * seq + i) * heads + h) * D;
    } else {
        bh = int64_t(blockIdx.y);
        src_row = (bh * seq + i) * D;
    }
    const int64_t dst_row = (bh * capacity + dst_tok) * D;
    const T* src = fresh + src_row;
    int8_t* dst = cache + dst_row;

    __shared__ float s_max[32];
    __shared__ int s_bad;
    __shared__ float s_scale;
    __shared__ float s_inv;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = int(blockDim.x) >> 5;

    float local_max = 0.0f;
    bool bad = false;
    for (int64_t i = int64_t(tid); i < D; i += int64_t(blockDim.x)) {
        const float v = load_as_float(src + i);
        if (!isfinite(v)) {
            bad = true;
            continue;
        }
        const float a = fabsf(v);
        if (a > local_max) {
            local_max = a;
        }
    }
    if (tid == 0) {
        s_bad = 0;
    }
    __syncthreads();
    if (__any_sync(0xffffffffu, bad) && lane == 0) {
        s_bad = 1;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) {
        s_max[warp] = local_max;
    }
    __syncthreads();
    if (tid == 0) {
        float amax = 0.0f;
        for (int w = 0; w < warps; ++w) {
            amax = fmaxf(amax, s_max[w]);
        }
        const bool zero = s_bad != 0 || !(amax > 0.0f);
        s_scale = zero ? 0.0f : amax / 127.0f;
        s_inv = zero ? 0.0f : 127.0f / amax;
        scales[bh * capacity + dst_tok] = s_scale;
    }
    __syncthreads();
    if (s_scale == 0.0f) {
        for (int64_t i = int64_t(tid); i < D; i += int64_t(blockDim.x)) {
            dst[i] = 0;
        }
        return;
    }
    const float inv = s_inv;
    for (int64_t i = int64_t(tid); i < D; i += int64_t(blockDim.x)) {
        float v = rintf(load_as_float(src + i) * inv);
        if (!isfinite(v)) {
            v = 0.0f;
        }
        v = fmaxf(-127.0f, fminf(127.0f, v));
        dst[i] = static_cast<int8_t>(v);
    }
}

template <typename T>
Status launch_typed(TensorView& cache, const TensorView& fresh,
                    const TensorView& position, const TensorView& scales,
                    bool quantized, cudaStream_t stream,
                    int64_t batch, int64_t heads, int64_t capacity,
                    int64_t head_dim, int64_t seq, bool fresh_bshd)
{
    const dim3 grid(static_cast<unsigned>(seq),
                    static_cast<unsigned>(fresh_bshd ? heads : batch * heads),
                    static_cast<unsigned>(fresh_bshd ? batch : 1));
    const int threads = 128;
    const bool pos64 = position.data_type() == DataType::s64;
    if (!quantized) {
        T* cache_ptr = static_cast<T*>(cache.ptr<void>());
        const T* fresh_ptr = static_cast<const T*>(fresh.ptr<void>());
        if (pos64) {
            kv_append_copy_kernel<T, int64_t><<<grid, threads, 0, stream>>>(
                cache_ptr, fresh_ptr,
                static_cast<const int64_t*>(position.ptr<void>()),
                capacity, head_dim, heads, seq, fresh_bshd);
        } else {
            kv_append_copy_kernel<T, int32_t><<<grid, threads, 0, stream>>>(
                cache_ptr, fresh_ptr,
                static_cast<const int32_t*>(position.ptr<void>()),
                capacity, head_dim, heads, seq, fresh_bshd);
        }
    } else {
        int8_t* cache_ptr = static_cast<int8_t*>(cache.ptr<void>());
        (void)sizeof(T);
        float* scale_ptr = const_cast<float*>(scales.ptr<const float>());
        const T* fresh_ptr = static_cast<const T*>(fresh.ptr<void>());
        if (pos64) {
            kv_append_q8_kernel<T, int64_t><<<grid, threads, 0, stream>>>(
                cache_ptr, scale_ptr, fresh_ptr,
                static_cast<const int64_t*>(position.ptr<void>()),
                capacity, head_dim, heads, seq, fresh_bshd);
        } else {
            kv_append_q8_kernel<T, int32_t><<<grid, threads, 0, stream>>>(
                cache_ptr, scale_ptr, fresh_ptr,
                static_cast<const int32_t*>(position.ptr<void>()),
                capacity, head_dim, heads, seq, fresh_bshd);
        }
    }
    return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
}

} // namespace

namespace {

Status kv_cache_append_impl(TensorView cache, TensorView fresh,
                            TensorView position, TensorView scales,
                            const ComputeContext& ctx, bool fresh_bshd)
{
    if (ctx.backend != Backend::CUDA) {
        return Status::unsupported;
    }
    if (cache.rank() != 4 || fresh.rank() != 4 || position.rank() != 1 ||
        cache.is_empty() || fresh.is_empty() || position.is_empty()) {
        return Status::invalid_argument;
    }
    const int64_t batch = cache.shape(0);
    const int64_t heads = cache.shape(1);
    const int64_t capacity = cache.shape(2);
    const int64_t head_dim = cache.shape(3);
    const int64_t seq = fresh_bshd ? fresh.shape(1) : fresh.shape(2);
    const bool fresh_shape_ok =
        fresh_bshd
            ? (fresh.shape(0) == batch && fresh.shape(2) == heads &&
               fresh.shape(3) == head_dim)
            : (fresh.shape(0) == batch && fresh.shape(1) == heads &&
               fresh.shape(3) == head_dim);
    if (!fresh_shape_ok || position.shape(0) != batch) {
        return Status::invalid_argument;
    }
    if (batch > 65535 || (fresh_bshd ? heads : batch * heads) > 65535) {
        return Status::unsupported;
    }
    if (position.data_type() != DataType::s32 &&
        position.data_type() != DataType::s64) {
        return Status::invalid_argument;
    }
    if (seq <= 0 || capacity <= 0 || head_dim <= 0) {
        return Status::invalid_argument;
    }
    const DataType fresh_dt = fresh.data_type();
    if (fresh_dt != DataType::f16 && fresh_dt != DataType::f32) {
        return Status::invalid_argument;
    }
    const DataType cache_dt = cache.data_type();
    const bool quantized = cache_dt == DataType::s8;
    if (quantized) {
        if (!scales.is_empty() && (scales.rank() != 3 ||
                                   scales.data_type() != DataType::f32 ||
                                   scales.shape(0) != batch ||
                                   scales.shape(1) != heads ||
                                   scales.shape(2) != capacity)) {
            return Status::invalid_argument;
        }
        if (scales.is_empty()) {
            return Status::invalid_argument;
        }
    } else if (cache_dt != fresh_dt || scales.is_empty() == false) {
        return Status::invalid_argument;
    }
    auto* stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    if (fresh_dt == DataType::f16) {
        return launch_typed<__half>(cache, fresh, position, scales, quantized,
                                    stream, batch, heads, capacity, head_dim,
                                    seq, fresh_bshd);
    }
    if (quantized) {
        return launch_typed<float>(cache, fresh, position, scales, true, stream,
                                   batch, heads, capacity, head_dim, seq,
                                   fresh_bshd);
    }
    // cache_dt == fresh_dt == f32
    return launch_typed<float>(cache, fresh, position, scales, false, stream,
                               batch, heads, capacity, head_dim, seq,
                               fresh_bshd);
}

}  // namespace

Status kv_cache_append(TensorView cache, TensorView fresh, TensorView position,
                       TensorView scales, const ComputeContext& ctx)
{
    return kv_cache_append_impl(std::move(cache), std::move(fresh),
                                std::move(position), std::move(scales), ctx,
                                false);
}

Status kv_cache_append_bshd(TensorView cache, TensorView fresh,
                            TensorView position, TensorView scales,
                            const ComputeContext& ctx)
{
    return kv_cache_append_impl(std::move(cache), std::move(fresh),
                                std::move(position), std::move(scales), ctx,
                                true);
}

} // namespace nnops
