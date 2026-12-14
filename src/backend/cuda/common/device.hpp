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

} // namespace nnops::backend::cuda
