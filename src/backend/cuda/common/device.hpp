#pragma once
/// @file device.hpp
/// @brief Cached device attributes the CUDA launch code shares: SM count, L2
///        size and the maximum opt-in shared memory per block.

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace nnops::backend::cuda {

namespace device_cache {

/// Devices that get a cached entry; CUDA exposes far fewer than 64, and a
/// device id past the table simply queried/set directly.
inline constexpr int kMaxCachedDevices = 64;

inline int current_device() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return dev;
}

} // namespace device_cache

/// Multiprocessors on the current device; 0 when unavailable. Cached per
/// device: the slot stores value + 1 so 0 means "not queried yet" and a
/// second device never reads the first one's count.
inline int device_sm_count() {
    static std::atomic<int> cache[device_cache::kMaxCachedDevices];
    const int dev = device_cache::current_device();
    if (dev >= 0 && dev < device_cache::kMaxCachedDevices) {
        const int c = cache[dev].load(std::memory_order_acquire);
        if (c != 0) { return c - 1; }
    }
    int n = 0;
    if (dev >= 0 &&
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        n = 0;
    }
    if (dev >= 0 && dev < device_cache::kMaxCachedDevices) {
        cache[dev].store(n + 1, std::memory_order_release);
    }
    return n;
}

/// Multiprocessors, with 1 as the fallback (pool/row-grid sizing).
inline int device_sm_count_or_one() {
    const int n = device_sm_count();
    return n > 0 ? n : 1;
}

/// L2 cache bytes; 0 when unavailable (drops the plane cap). Cached per device.
inline int64_t device_l2_bytes() {
    static std::atomic<int64_t> cache[device_cache::kMaxCachedDevices];
    const int dev = device_cache::current_device();
    if (dev >= 0 && dev < device_cache::kMaxCachedDevices) {
        const int64_t c = cache[dev].load(std::memory_order_acquire);
        if (c != 0) { return c - 1; }
    }
    int n = 0;
    if (dev >= 0 &&
        cudaDeviceGetAttribute(&n, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        n = 0;
    }
    if (dev >= 0 && dev < device_cache::kMaxCachedDevices) {
        cache[dev].store(int64_t(n) + 1, std::memory_order_release);
    }
    return int64_t(n);
}

/// The largest dynamic shared memory one block may opt in to; 48 KB fallback.
/// Cached per device.
inline int device_max_smem_optin() {
    static std::atomic<int> cache[device_cache::kMaxCachedDevices];
    const int dev = device_cache::current_device();
    if (dev >= 0 && dev < device_cache::kMaxCachedDevices) {
        const int c = cache[dev].load(std::memory_order_acquire);
        if (c != 0) { return c - 1; }
    }
    int m = 48 * 1024;
    if (dev >= 0 &&
        cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
            cudaSuccess) {
        (void)cudaGetLastError();
        m = 48 * 1024;
    }
    if (dev >= 0 && dev < device_cache::kMaxCachedDevices) {
        cache[dev].store(m + 1, std::memory_order_release);
    }
    return m;
}

/// The opt-in limit capped at @p cap (the attention tiles' 96 KB budget).
inline int device_smem_budget(int cap = 96 * 1024) {
    return std::min(device_max_smem_optin(), cap);
}

/// Opt one kernel in to `bytes` of dynamic shared memory, cached per
/// (kernel, device) so a decode loop does not call the driver on every launch;
/// the driver attribute is per-device, so a cache keyed on the kernel pointer
/// alone would silently skip the opt-in on a second GPU. When `max_carveout`
/// is set the kernel also prefers the largest shared partition (the
/// tensor-core tiles that need two resident CTAs).
inline bool device_set_dyn_smem(const void* fn, size_t bytes, bool max_carveout = false) {
    if (bytes <= 48 * 1024 && !max_carveout) {
        return true;
    }
    struct Entry {
        const void* fn = nullptr;
        int device = -1;
        int bytes = 0;
        bool carveout = false;
    };
    constexpr int kCacheSize = 128;
    static thread_local Entry cache[kCacheSize];
    static thread_local int used = 0;
    const int dev = device_cache::current_device();
    Entry* hit = nullptr;
    for (int i = 0; i < used; ++i) {
        if (cache[i].fn == fn && cache[i].device == dev) {
            hit = &cache[i];
            break;
        }
    }
    const int need = static_cast<int>(bytes);
    if (hit != nullptr && hit->bytes >= need && (!max_carveout || hit->carveout)) {
        return true;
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
    if (hit == nullptr) {
        if (used >= kCacheSize) {
            // Full: drop the whole table and start over. The driver attribute
            // stays set, so a later miss only repeats the (idempotent) call.
            for (int i = 0; i < kCacheSize; ++i) {
                cache[i] = Entry{};
            }
            used = 0;
        }
        hit = &cache[used++];
        hit->fn = fn;
        hit->device = dev;
    }
    hit->bytes = std::max(hit->bytes, need);
    hit->carveout = hit->carveout || max_carveout;
    return true;
}

} // namespace nnops::backend::cuda
