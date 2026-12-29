/// @file workspace_pool.cu
/// @brief Public API for the shared CUDA workspace memory pool.

#include "common/workspace.hpp"
#include "nnops/cuda/workspace_pool.hpp"

namespace nnops::cuda {

using nnops::backend::cuda::workspace_pool;
using nnops::backend::cuda::workspace_pool_threshold;

void set_workspace_pool_release_threshold(size_t bytes) {
    workspace_pool_threshold().store(static_cast<unsigned long long>(bytes));
    const cudaMemPool_t pool = workspace_pool();
#if CUDART_VERSION >= 11020
    if (pool != nullptr) {
        unsigned long long keep = static_cast<unsigned long long>(bytes);
        (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
    }
#endif
}

size_t workspace_pool_release_threshold() {
    return static_cast<size_t>(workspace_pool_threshold().load());
}

void trim_workspace_pool() {
    const cudaMemPool_t pool = workspace_pool();
#if CUDART_VERSION >= 11020
    if (pool != nullptr) {
        (void)cudaMemPoolTrimTo(pool, 0);
    }
#endif
}

} // namespace nnops::cuda
