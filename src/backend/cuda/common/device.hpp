#pragma once
/// @file device.hpp
/// @brief Cached device attributes the CUDA launch code shares: SM count, L2
///        size and the maximum opt-in shared memory per block.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace nnops::backend::cuda {

/// Multiprocessors on the current device; 0 when unavailable.
inline int device_sm_count() {
    static const int count = [] {
        int dev = 0;
        int n = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return 0;
        }
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            return 0;
        }
        return n;
    }();
    return count;
}

/// Multiprocessors, with 1 as the fallback (pool/row-grid sizing).
inline int device_sm_count_or_one() {
    const int n = device_sm_count();
    return n > 0 ? n : 1;
}

/// L2 cache bytes; 0 when unavailable (drops the plane cap).
inline int64_t device_l2_bytes() {
    static const int64_t bytes = [] {
        int dev = 0;
        int n = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return int64_t{0};
        }
        if (cudaDeviceGetAttribute(&n, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
            return int64_t{0};
        }
        return int64_t(n);
    }();
    return bytes;
}

/// The largest dynamic shared memory one block may opt in to; 48 KB fallback.
inline int device_max_smem_optin() {
    static const int v = [] {
        int dev = 0;
        int m = 48 * 1024;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
                cudaSuccess) {
            (void)cudaGetLastError();
            m = 48 * 1024;
        }
        return m;
    }();
    return v;
}

/// The opt-in limit capped at @p cap (the attention tiles' 96 KB budget).
inline int device_smem_budget(int cap = 96 * 1024) {
    return std::min(device_max_smem_optin(), cap);
}

/// Opt one kernel in to `bytes` of dynamic shared memory, cached per kernel
/// pointer so a decode loop does not call the driver on every launch. When
/// `max_carveout` is set the kernel also prefers the largest shared partition
/// (the tensor-core tiles that need two resident CTAs).
inline bool device_set_dyn_smem(const void* fn, size_t bytes, bool max_carveout = false) {
    if (bytes <= 48 * 1024 && !max_carveout) {
        return true;
    }
    struct Entry {
        const void* fn = nullptr;
        int bytes = 0;
        bool carveout = false;
    };
    constexpr int kCacheSize = 128;
    static thread_local Entry cache[kCacheSize];
    static thread_local int used = 0;
    Entry* hit = nullptr;
    Entry* free_slot = nullptr;
    for (int i = 0; i < used; ++i) {
        if (cache[i].fn == fn) {
            hit = &cache[i];
            break;
        }
    }
    const int need = static_cast<int>(bytes);
    if (hit != nullptr && hit->bytes >= need && (!max_carveout || hit->carveout)) {
        return true;
    }
    if (hit == nullptr && used < kCacheSize) {
        free_slot = &cache[used];
    }
    if (need > 48 * 1024 && (hit == nullptr || hit->bytes < need)) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, need) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    if (max_carveout && (hit == nullptr || !hit->carveout)) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    if (hit != nullptr) {
        hit->bytes = std::max(hit->bytes, need);
        hit->carveout = hit->carveout || max_carveout;
    } else if (free_slot != nullptr) {
        free_slot->fn = fn;
        free_slot->bytes = need;
        free_slot->carveout = max_carveout;
        ++used;
    }
    return true;
}

} // namespace nnops::backend::cuda
