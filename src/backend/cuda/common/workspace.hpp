#pragma once
/// @file workspace.hpp
/// @brief Stream-ordered device scratch and the private workspace pool the CUDA
///        routes share.
///
/// `DeviceScratch` is the per-call buffer embedding, RoPE, NMS, the quantized
/// activation plane and the elementwise staging blocks used to each declare on
/// their own. Allocation prefers cudaMallocAsync (so the free is ordered on the
/// stream after its readers), falls back to cudaMalloc, and the destructor
/// releases whichever one owns the pointer.
///
/// The split-K and reduction scratch routes want a private pool instead: the
/// default pool's release threshold is 0, so on WDDM every free hands the pages
/// back to the OS and the next alloc costs milliseconds (1.45 ms measured per
/// alloc/free pair against 2 us through this pool). Keeping 128 MiB resident
/// bounds it without touching the process-wide default pool.

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace nnops::backend::cuda {

/// Release threshold for the private workspace pool. Exposed for tuning and
/// trimmed by nnops::cuda::trim_workspace_pool().
inline std::atomic<unsigned long long>& workspace_pool_threshold() {
    static std::atomic<unsigned long long> threshold{128ull << 20};
    return threshold;
}

inline cudaMemPool_t workspace_pool();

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
#if CUDART_VERSION >= 11070
        const cudaMemPool_t pool = workspace_pool();
        if (pool != nullptr &&
            cudaMallocFromPoolAsync(&ptr, size_t(bytes), pool, s) == cudaSuccess) {
            async = true;
            return true;
        }
        cudaGetLastError();
#endif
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

private:
    cudaStream_t stream_ = nullptr;
};

/// A cached private pool for the workspace allocations.
inline cudaMemPool_t workspace_pool() {
    static const cudaMemPool_t pool = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return cudaMemPool_t{};
        }
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = dev;
        cudaMemPool_t p = nullptr;
        if (cudaMemPoolCreate(&p, &props) != cudaSuccess) {
            cudaGetLastError();
            return cudaMemPool_t{};
        }
        unsigned long long keep = workspace_pool_threshold().load();
        cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &keep);
        return p;
    }();
    return pool;
}

struct DeviceWorkspace {
    void* ptr = nullptr;
    bool async = false;
};

inline DeviceWorkspace workspace_alloc(int64_t bytes, cudaStream_t stream) {
    DeviceWorkspace ws;
    if (bytes <= 0) {
        return ws;
    }
#if CUDART_VERSION >= 11070
    const cudaMemPool_t pool = workspace_pool();
    if (pool != nullptr &&
        cudaMallocFromPoolAsync(&ws.ptr, static_cast<size_t>(bytes), pool, stream) ==
            cudaSuccess) {
        ws.async = true;
        return ws;
    }
    cudaGetLastError();
#endif
    if (cudaMalloc(&ws.ptr, static_cast<size_t>(bytes)) != cudaSuccess) {
        ws.ptr = nullptr;
        cudaGetLastError();
    }
    return ws;
}

inline void workspace_free(DeviceWorkspace ws, cudaStream_t stream) {
    if (ws.ptr == nullptr) {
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
