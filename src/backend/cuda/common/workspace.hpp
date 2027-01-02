#pragma once
/// @file workspace.hpp
/// @brief Stream-ordered device scratch for the CUDA routes.
///
/// `DeviceScratch` is the per-call buffer embedding, RoPE, NMS, the quantized
/// activation plane and the elementwise staging blocks used to each declare on
/// their own. Allocation first consults the caller allocator installed through
/// `ComputeContext::cuda_scratch` (a `CudaScratchAllocator`): that allocator can
/// own a persistent device arena, which keeps CUDA graph capture free of graph
/// memory nodes. Without one, allocation prefers a per-device private workspace
/// pool (cudaMallocFromPoolAsync), falls back to cudaMallocAsync on the default
/// pool and then to cudaMalloc, and the destructor releases the block on its
/// stream. During graph capture without a caller allocator allocation fails
/// instead of recording an allocator node.
///
/// The fallback uses a private pool rather than the default one: the default
/// pool's release threshold is 0, so on WDDM every free hands the pages back to
/// the OS and the next alloc costs milliseconds (1.45 ms measured per alloc/free
/// pair against 2 us through this pool). Keeping 128 MiB resident bounds it
/// without touching the process-wide default pool.

#include "nnops/core/compute_context.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace nnops::backend::cuda {

/// Release threshold for the private workspace pool. Exposed for tuning;
/// nnops::cuda::set_workspace_pool_release_threshold() forwards to it and
/// nnops::cuda::trim_workspace_pool() releases idle pages from each pool.
inline std::atomic<unsigned long long>& workspace_pool_threshold() {
    static std::atomic<unsigned long long> threshold{128ull << 20};
    return threshold;
}

inline cudaMemPool_t workspace_pool();

/// True while @p stream is capturing; used to refuse the stream-ordered
/// fallback that would become a CUDA graph memory node.
inline bool cuda_stream_capturing(cudaStream_t stream) noexcept {
#if CUDART_VERSION >= 10000
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) == cudaSuccess) {
        return status != cudaStreamCaptureStatusNone;
    }
    (void)cudaGetLastError();
#endif
    (void)stream;
    return false;
}

/// One stream-ordered buffer. Movable, not copyable.
class DeviceScratch {
public:
    DeviceScratch() = default;
    ~DeviceScratch() { release(); }
    DeviceScratch(const DeviceScratch&) = delete;
    DeviceScratch& operator=(const DeviceScratch&) = delete;

    bool alloc(int64_t bytes, cudaStream_t s) {
        release();
        stream_ = s;
        if (bytes <= 0) {
            return true;
        }
        const size_t want = static_cast<size_t>(bytes);
        if (const nnops::ComputeContext* ctx = nnops::current_cuda_context();
            ctx != nullptr && ctx->cuda_scratch != nullptr) {
            void* p = ctx->cuda_allocate(want);
            if (p == nullptr) {
                return false;
            }
            ptr = p;
            context = ctx;
            alloc_bytes = want;
            async = false;
            return true;
        }
        if (cuda_stream_capturing(s)) {
            return false;
        }
#if CUDART_VERSION >= 11070
        const cudaMemPool_t pool = workspace_pool();
        if (pool != nullptr &&
            cudaMallocFromPoolAsync(&ptr, want, pool, s) == cudaSuccess) {
            async = true;
            return true;
        }
        cudaGetLastError();
#endif
        if (cudaMallocAsync(&ptr, want, s) == cudaSuccess) {
            async = true;
            return true;
        }
        cudaGetLastError();
        if (cudaMalloc(&ptr, want) == cudaSuccess) {
            return true;
        }
        cudaGetLastError();
        return false;
    }

    bool upload(const void* src, int64_t bytes, cudaStream_t s) {
        if (bytes <= 0) {
            return true;
        }
        if (ptr == nullptr) {
            return false;
        }
        return cudaMemcpyAsync(ptr, src, size_t(bytes), cudaMemcpyHostToDevice, s) ==
               cudaSuccess;
    }

    /// Allocate and upload in one step; the common host-table staging case.
    bool stage(const void* src, int64_t bytes, cudaStream_t s) {
        return alloc(bytes, s) && upload(src, bytes, s);
    }

    void release(cudaStream_t s) {
        if (ptr == nullptr) {
            return;
        }
        if (context != nullptr) {
            context->cuda_deallocate(ptr, alloc_bytes);
            ptr = nullptr;
            context = nullptr;
            alloc_bytes = 0;
            async = false;
            return;
        }
        if (async && cudaFreeAsync(ptr, s) == cudaSuccess) {
            ptr = nullptr;
            async = false;
            return;
        }
        if (async) {
            cudaGetLastError();
        }
        cudaFree(ptr);
        ptr = nullptr;
        async = false;
    }
    void release() { release(stream_); }

    void* ptr = nullptr;
    bool async = false;
    const nnops::ComputeContext* context = nullptr;
    size_t alloc_bytes = 0;

private:
    cudaStream_t stream_ = nullptr;
};

namespace workspace_detail {

/// Devices that get their own private pool. A mempool is bound to one device
/// in its properties, so the old single static pool served every device from
/// the first call's device; the table keeps one pool per device instead.
inline constexpr int kMaxWorkspaceDevices = 64;

struct WorkspacePools {
    std::mutex mutex;
    cudaMemPool_t pools[kMaxWorkspaceDevices] = {};
    bool tried[kMaxWorkspaceDevices] = {};
};

inline WorkspacePools& workspace_pools() {
    static WorkspacePools table;
    return table;
}

} // namespace workspace_detail

/// A cached private pool for the workspace allocations on the current device.
inline cudaMemPool_t workspace_pool() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (dev < 0 || dev >= workspace_detail::kMaxWorkspaceDevices) {
        return nullptr;
    }
    workspace_detail::WorkspacePools& t = workspace_detail::workspace_pools();
    std::lock_guard<std::mutex> lock(t.mutex);
    if (t.tried[dev]) {
        return t.pools[dev];
    }
    t.tried[dev] = true;
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = dev;
    cudaMemPool_t p = nullptr;
    if (cudaMemPoolCreate(&p, &props) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    unsigned long long keep = workspace_pool_threshold().load();
    (void)cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &keep);
    t.pools[dev] = p;
    return p;
}

/// One stream-ordered workspace block. Context-backed blocks carry the
/// ComputeContext that must receive the free; fallback blocks come from the
/// private pool (stream-ordered, `async`) or plain cudaMalloc.
struct DeviceWorkspace {
    void* ptr = nullptr;
    bool async = false;
    const nnops::ComputeContext* context = nullptr;
    size_t bytes = 0;
};

inline DeviceWorkspace workspace_alloc(int64_t bytes, cudaStream_t stream) {
    DeviceWorkspace ws;
    if (bytes <= 0) {
        return ws;
    }
    const size_t want = static_cast<size_t>(bytes);
    if (const nnops::ComputeContext* ctx = nnops::current_cuda_context();
        ctx != nullptr && ctx->cuda_scratch != nullptr) {
        ws.ptr = ctx->cuda_allocate(want);
        if (ws.ptr != nullptr) {
            ws.bytes = want;
            ws.context = ctx;
        }
        return ws;
    }
    if (cuda_stream_capturing(stream)) {
        return ws;
    }
#if CUDART_VERSION >= 11070
    const cudaMemPool_t pool = workspace_pool();
    if (pool != nullptr &&
        cudaMallocFromPoolAsync(&ws.ptr, want, pool, stream) == cudaSuccess) {
        ws.async = true;
        return ws;
    }
    cudaGetLastError();
#endif
    if (cudaMalloc(&ws.ptr, want) != cudaSuccess) {
        ws.ptr = nullptr;
        cudaGetLastError();
    }
    return ws;
}

inline void workspace_free(DeviceWorkspace ws, cudaStream_t stream) {
    if (ws.ptr == nullptr) {
        return;
    }
    if (ws.context != nullptr) {
        ws.context->cuda_deallocate(ws.ptr, ws.bytes);
        return;
    }
#if CUDART_VERSION >= 11020
    if (ws.async && cudaFreeAsync(ws.ptr, stream) == cudaSuccess) {
        return;
    }
    cudaGetLastError();
#endif
    cudaFree(ws.ptr);
}

} // namespace nnops::backend::cuda
