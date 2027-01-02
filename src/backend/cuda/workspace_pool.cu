/// @file workspace_pool.cu
/// @brief Public APIs for the shared workspace pool.
///
/// CUDA operators take scratch from the caller allocator in
/// ComputeContext::cuda_scratch when one is installed (for example the
/// persistent arena used during CUDA graph capture). Without one they fall back
/// to this private stream-ordered mempool, whose release threshold keeps pages
/// resident on WDDM instead of returning them to the OS after every call.

#include "common/workspace.hpp"
#include "nnops/cuda/workspace_pool.hpp"

namespace nnops::cuda {

using nnops::backend::cuda::workspace_pool_threshold;

void set_workspace_pool_release_threshold(size_t bytes) {
    workspace_pool_threshold().store(static_cast<unsigned long long>(bytes));
#if CUDART_VERSION >= 11020
    // Pools are per device: update every device pool that has been created so
    // the setting applies to the whole process, not only the current device.
    auto& t = backend::cuda::workspace_detail::workspace_pools();
    std::lock_guard<std::mutex> lock(t.mutex);
    unsigned long long keep = static_cast<unsigned long long>(bytes);
    for (int d = 0; d < backend::cuda::workspace_detail::kMaxWorkspaceDevices; ++d) {
        if (t.tried[d] && t.pools[d] != nullptr) {
            (void)cudaMemPoolSetAttribute(t.pools[d], cudaMemPoolAttrReleaseThreshold, &keep);
        }
    }
    (void)cudaGetLastError();
#endif
}

size_t workspace_pool_release_threshold() {
    return static_cast<size_t>(workspace_pool_threshold().load());
}

void trim_workspace_pool() {
#if CUDART_VERSION >= 11020
    auto& t = backend::cuda::workspace_detail::workspace_pools();
    std::lock_guard<std::mutex> lock(t.mutex);
    for (int d = 0; d < backend::cuda::workspace_detail::kMaxWorkspaceDevices; ++d) {
        if (t.tried[d] && t.pools[d] != nullptr) {
            (void)cudaMemPoolTrimTo(t.pools[d], 0);
        }
    }
    (void)cudaGetLastError();
#endif
}

} // namespace nnops::cuda
