/// @file kv_cache_append.cu
/// @brief CUDA KV-cache append: copy or quantize fresh rows at a device position.

#include "nnops/ops/kv_cache_append.hpp"
#include "backend/common/rope_plan.hpp"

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
__device__ __forceinline__ T store_from_float(float v);
template <>
__device__ __forceinline__ float store_from_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half store_from_float<__half>(float v) { return __float2half(v); }

struct RopeCacheParams {
    float4 plan[64];
    int half = 0;
    int rotary_dim = 0;
    int interleaved = 0;
    int scaling = 0; // 0 none, 1 linear, 2 yarn, 3 llama3
    float factor = 1.0f;
    float magnitude = 1.0f;
};

template <typename T, typename PosT>
__global__ __launch_bounds__(128) void kv_append_rope_kernel(
    T* __restrict__ cache, const T* __restrict__ source,
    const PosT* __restrict__ position, int64_t src_b_stride,
    int64_t src_s_stride, int64_t capacity, int64_t D, int64_t heads,
    int64_t source_offset, RopeCacheParams rp)
{
    const int64_t s = int64_t(blockIdx.x);
    const int64_t h = int64_t(blockIdx.y);
    const int64_t b = int64_t(blockIdx.z);
    const int64_t start = load_position(position + b);
    const int64_t dst_tok = start + s;
    if (dst_tok < 0 || dst_tok >= capacity || start < 0) {
        return;
    }
    const T* const src_row = source + b * src_b_stride + s * src_s_stride +
                             source_offset + h * D;
    T* const dst_row = cache + ((b * heads + h) * capacity + dst_tok) * D;
    const int tid = int(threadIdx.x);
    const float posf = static_cast<float>(start + s);
    for (int p = tid; p < rp.half; p += int(blockDim.x)) {
        const float4 pl = rp.plan[p];
        const float extrap = posf / pl.x;
        float theta = extrap;
        if (rp.scaling == 1) {
            theta = extrap / rp.factor;
        } else if (rp.scaling == 2) {
            theta = (extrap / rp.factor) * pl.y + extrap * (1.0f - pl.y);
        } else if (rp.scaling == 3) {
            if (pl.w == 1.0f) {
                theta = extrap / rp.factor;
            } else if (pl.z >= 0.0f) {
                theta = extrap * ((1.0f - pl.z) / rp.factor + pl.z);
            }
        }
        const float c = cosf(theta) * rp.magnitude;
        const float sn = sinf(theta) * rp.magnitude;
        const int d0 = rp.interleaved ? 2 * p : p;
        const int d1 = rp.interleaved ? d0 + 1 : p + rp.half;
        const float x0 = load_as_float(&src_row[d0]);
        const float x1 = load_as_float(&src_row[d1]);
        dst_row[d0] = store_from_float<T>(x0 * c - x1 * sn);
        dst_row[d1] = store_from_float<T>(x1 * c + x0 * sn);
    }
    for (int d = rp.rotary_dim + tid; d < D; d += int(blockDim.x)) {
        dst_row[d] = src_row[d];
    }
}

template <typename T, typename PosT>
__global__ __launch_bounds__(128) void qkv_rope_q_kernel(
    T* __restrict__ out, const T* __restrict__ source,
    const PosT* __restrict__ position, int64_t src_b_stride,
    int64_t src_s_stride, int64_t seq, int64_t D, int64_t heads,
    int64_t source_offset, RopeCacheParams rp)
{
    const int64_t s = int64_t(blockIdx.x);
    const int64_t h = int64_t(blockIdx.y);
    const int64_t b = int64_t(blockIdx.z);
    const T* const src_row = source + b * src_b_stride + s * src_s_stride +
                             source_offset + h * D;
    T* const dst_row = out + ((b * seq + s) * heads + h) * D;
    const int tid = int(threadIdx.x);
    const int64_t start = load_position(position + b);
    const float posf = static_cast<float>(start + s);
    for (int p = tid; p < rp.half; p += int(blockDim.x)) {
        const float4 pl = rp.plan[p];
        const float extrap = posf / pl.x;
        float theta = extrap;
        if (rp.scaling == 1) {
            theta = extrap / rp.factor;
        } else if (rp.scaling == 2) {
            theta = (extrap / rp.factor) * pl.y + extrap * (1.0f - pl.y);
        } else if (rp.scaling == 3) {
            if (pl.w == 1.0f) {
                theta = extrap / rp.factor;
            } else if (pl.z >= 0.0f) {
                theta = extrap * ((1.0f - pl.z) / rp.factor + pl.z);
            }
        }
        const float c = cosf(theta) * rp.magnitude;
        const float sn = sinf(theta) * rp.magnitude;
        const int d0 = rp.interleaved ? 2 * p : p;
        const int d1 = rp.interleaved ? d0 + 1 : p + rp.half;
        const float x0 = load_as_float(&src_row[d0]);
        const float x1 = load_as_float(&src_row[d1]);
        dst_row[d0] = store_from_float<T>(x0 * c - x1 * sn);
        dst_row[d1] = store_from_float<T>(x1 * c + x0 * sn);
    }
    for (int d = rp.rotary_dim + tid; d < D; d += int(blockDim.x)) {
        dst_row[d] = src_row[d];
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

namespace {

Status kv_append_fused_impl(TensorView cache, TensorView source,
                            TensorView position, TensorView scales,
                            const RoPEAttributes* attrs,
                            int64_t source_offset, int64_t source_heads,
                            int64_t source_head_dim, const ComputeContext& ctx)
{
    if (ctx.backend != Backend::CUDA) {
        return Status::unsupported;
    }
    if (cache.rank() != 4 || source.rank() != 3 || position.rank() != 1 ||
        cache.is_empty() || source.is_empty() || position.is_empty()) {
        return Status::invalid_argument;
    }
    if (!scales.is_empty()) {
        return Status::unsupported;
    }
    const int64_t batch = cache.shape(0);
    const int64_t heads = cache.shape(1);
    const int64_t capacity = cache.shape(2);
    const int64_t D = cache.shape(3);
    const int64_t seq = source.shape(1);
    if (source.shape(0) != batch || source.shape(2) < source_offset + heads * D ||
        source_heads != heads || source_head_dim != D || D <= 0 ||
        capacity <= 0 || seq <= 0 || source_offset < 0) {
        return Status::invalid_argument;
    }
    if (position.shape(0) != batch) {
        return Status::invalid_argument;
    }
    if (position.data_type() != DataType::s32 &&
        position.data_type() != DataType::s64) {
        return Status::invalid_argument;
    }
    const DataType dt = cache.data_type();
    if ((dt != DataType::f16 && dt != DataType::f32) || source.data_type() != dt) {
        return Status::unsupported;
    }
    if ((data_type_size(dt) == 0) || (source.pitch() % data_type_size(dt)) != 0) {
        return Status::invalid_argument;
    }
    const int64_t src_s_stride = source.row_stride_elems();
    const int64_t src_b_stride = source.shape(1) * src_s_stride;
    RopeCacheParams rp;
    if (attrs != nullptr) {
        const int64_t rotary_dim = attrs->rotary_dim > 0 ? attrs->rotary_dim : D;
        if (rotary_dim < 2 || rotary_dim > D || (rotary_dim & 1) != 0 ||
            rotary_dim / 2 > 64 || !attrs->mrope_section_dims.empty() ||
            attrs->scaling_type == RoPEScalingType::Dynamic) {
            return Status::unsupported;
        }
        const auto sections = backend::plan_rope_sections(*attrs, rotary_dim, seq, 0);
        const auto pairs = backend::build_rope_pair_plans(sections, *attrs, rotary_dim / 2);
        rp.half = static_cast<int>(rotary_dim / 2);
        rp.rotary_dim = static_cast<int>(rotary_dim);
        rp.interleaved = attrs->interleaved ? 1 : 0;
        rp.scaling = attrs->scaling_type == RoPEScalingType::Linear
                         ? 1
                         : attrs->scaling_type == RoPEScalingType::YaRN
                               ? 2
                               : attrs->scaling_type == RoPEScalingType::Llama3 ? 3 : 0;
        rp.factor = attrs->scaling_factor > 0.0f ? attrs->scaling_factor : 1.0f;
        rp.magnitude = attrs->scaling_type == RoPEScalingType::YaRN
                           ? backend::yarn_attention_scale(*attrs)
                           : 1.0f;
        for (size_t p = 0; p < pairs.size() && p < 64; ++p) {
            rp.plan[p] = make_float4(pairs[p].ratio, pairs[p].ramp,
                                     pairs[p].smooth, pairs[p].long_wl ? 1.0f : 0.0f);
        }
    } else {
        rp.half = 0;
        rp.rotary_dim = 0;
    }
    const unsigned gx = static_cast<unsigned>(seq);
    const unsigned gy = static_cast<unsigned>(heads);
    const unsigned gz = static_cast<unsigned>(batch);
    if (gy > 65535u || gz > 65535u) {
        return Status::unsupported;
    }
    const dim3 grid(gx, gy, gz);
    const int threads = 128;
    const bool pos64 = position.data_type() == DataType::s64;
    auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    if (dt == DataType::f16) {
        __half* cptr = static_cast<__half*>(cache.ptr<void>());
        const __half* sptr = static_cast<const __half*>(source.ptr<void>());
        if (pos64) {
            kv_append_rope_kernel<__half, int64_t><<<grid, threads, 0, stream>>>(
                cptr, sptr, static_cast<const int64_t*>(position.ptr<void>()),
                src_b_stride, src_s_stride, capacity, D, heads, source_offset, rp);
        } else {
            kv_append_rope_kernel<__half, int32_t><<<grid, threads, 0, stream>>>(
                cptr, sptr, static_cast<const int32_t*>(position.ptr<void>()),
                src_b_stride, src_s_stride, capacity, D, heads, source_offset, rp);
        }
    } else {
        float* cptr = static_cast<float*>(cache.ptr<void>());
        const float* sptr = static_cast<const float*>(source.ptr<void>());
        if (pos64) {
            kv_append_rope_kernel<float, int64_t><<<grid, threads, 0, stream>>>(
                cptr, sptr, static_cast<const int64_t*>(position.ptr<void>()),
                src_b_stride, src_s_stride, capacity, D, heads, source_offset, rp);
        } else {
            kv_append_rope_kernel<float, int32_t><<<grid, threads, 0, stream>>>(
                cptr, sptr, static_cast<const int32_t*>(position.ptr<void>()),
                src_b_stride, src_s_stride, capacity, D, heads, source_offset, rp);
        }
    }
    return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
}

}  // namespace

Status kv_cache_append_rope_bshd(TensorView cache, TensorView source,
                                 TensorView position, TensorView scales,
                                 const RoPEAttributes& attrs,
                                 int64_t source_offset, int64_t source_heads,
                                 int64_t source_head_dim,
                                 const ComputeContext& ctx)
{
    return kv_append_fused_impl(std::move(cache), std::move(source),
                                std::move(position), std::move(scales), &attrs,
                                source_offset, source_heads, source_head_dim, ctx);
}

Status kv_cache_append_source_bshd(TensorView cache, TensorView source,
                                   TensorView position, TensorView scales,
                                   int64_t source_offset, int64_t source_heads,
                                   int64_t source_head_dim,
                                   const ComputeContext& ctx)
{
    return kv_append_fused_impl(std::move(cache), std::move(source),
                                std::move(position), std::move(scales), nullptr,
                                source_offset, source_heads, source_head_dim, ctx);
}

Status rope_qkv_q_bshd(const RoPEAttributes& attrs, TensorView& out_q,
                       const TensorView& qkv, const TensorView& position_ids,
                       int64_t source_offset, int64_t heads, int64_t head_dim,
                       const ComputeContext& ctx)
{
    if (ctx.backend != Backend::CUDA) {
        return Status::unsupported;
    }
    if (out_q.rank() != 4 || qkv.rank() != 3 || position_ids.rank() != 1 ||
        out_q.is_empty() || qkv.is_empty() || position_ids.is_empty()) {
        return Status::invalid_argument;
    }
    const int64_t batch = out_q.shape(0);
    const int64_t seq = out_q.shape(1);
    const int64_t D = out_q.shape(3);
    if (qkv.shape(0) != batch || qkv.shape(1) != seq ||
        qkv.shape(2) < source_offset + heads * D || out_q.shape(2) != heads ||
        D != head_dim || D <= 0 || seq <= 0 || heads <= 0 || source_offset < 0 ||
        position_ids.shape(0) != batch) {
        return Status::invalid_argument;
    }
    if (position_ids.data_type() != DataType::s32 &&
        position_ids.data_type() != DataType::s64) {
        return Status::invalid_argument;
    }
    const DataType dt = out_q.data_type();
    if ((dt != DataType::f16 && dt != DataType::f32) || qkv.data_type() != dt) {
        return Status::unsupported;
    }
    if (data_type_size(dt) == 0 || (qkv.pitch() % data_type_size(dt)) != 0) {
        return Status::invalid_argument;
    }
    const int64_t src_s_stride = qkv.row_stride_elems();
    const int64_t src_b_stride = seq * src_s_stride;
    const int64_t rotary_dim = attrs.rotary_dim > 0 ? attrs.rotary_dim : D;
    if (rotary_dim < 2 || rotary_dim > D || (rotary_dim & 1) != 0 ||
        rotary_dim / 2 > 64 || !attrs.mrope_section_dims.empty() ||
        attrs.scaling_type == RoPEScalingType::Dynamic) {
        return Status::unsupported;
    }
    const auto sections = backend::plan_rope_sections(attrs, rotary_dim, seq, 0);
    const auto pairs = backend::build_rope_pair_plans(sections, attrs, rotary_dim / 2);
    RopeCacheParams rp;
    rp.half = static_cast<int>(rotary_dim / 2);
    rp.rotary_dim = static_cast<int>(rotary_dim);
    rp.interleaved = attrs.interleaved ? 1 : 0;
    rp.scaling = attrs.scaling_type == RoPEScalingType::Linear
                     ? 1
                     : attrs.scaling_type == RoPEScalingType::YaRN
                           ? 2
                           : attrs.scaling_type == RoPEScalingType::Llama3 ? 3 : 0;
    rp.factor = attrs.scaling_factor > 0.0f ? attrs.scaling_factor : 1.0f;
    rp.magnitude = attrs.scaling_type == RoPEScalingType::YaRN
                       ? backend::yarn_attention_scale(attrs)
                       : 1.0f;
    for (size_t p = 0; p < pairs.size() && p < 64; ++p) {
        rp.plan[p] = make_float4(pairs[p].ratio, pairs[p].ramp,
                                 pairs[p].smooth, pairs[p].long_wl ? 1.0f : 0.0f);
    }
    if (heads > 65535 || batch > 65535) {
        return Status::unsupported;
    }
    const dim3 grid(static_cast<unsigned>(seq), static_cast<unsigned>(heads),
                    static_cast<unsigned>(batch));
    const int threads = 128;
    const bool pos64 = position_ids.data_type() == DataType::s64;
    auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    if (dt == DataType::f16) {
        __half* optr = static_cast<__half*>(out_q.ptr<void>());
        const __half* sptr = static_cast<const __half*>(qkv.ptr<void>());
        if (pos64) {
            qkv_rope_q_kernel<__half, int64_t><<<grid, threads, 0, stream>>>(
                optr, sptr, static_cast<const int64_t*>(position_ids.ptr<void>()),
                src_b_stride, src_s_stride, seq, D, heads, source_offset, rp);
        } else {
            qkv_rope_q_kernel<__half, int32_t><<<grid, threads, 0, stream>>>(
                optr, sptr, static_cast<const int32_t*>(position_ids.ptr<void>()),
                src_b_stride, src_s_stride, seq, D, heads, source_offset, rp);
        }
    } else {
        float* optr = static_cast<float*>(out_q.ptr<void>());
        const float* sptr = static_cast<const float*>(qkv.ptr<void>());
        if (pos64) {
            qkv_rope_q_kernel<float, int64_t><<<grid, threads, 0, stream>>>(
                optr, sptr, static_cast<const int64_t*>(position_ids.ptr<void>()),
                src_b_stride, src_s_stride, seq, D, heads, source_offset, rp);
        } else {
            qkv_rope_q_kernel<float, int32_t><<<grid, threads, 0, stream>>>(
                optr, sptr, static_cast<const int32_t*>(position_ids.ptr<void>()),
                src_b_stride, src_s_stride, seq, D, heads, source_offset, rp);
        }
    }
    return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
}

} // namespace nnops
