#pragma once
/// @file workspace_pool.hpp
/// @brief Public controls for nnops' private CUDA workspace memory pool.
///
/// nnops CUDA scratch/workspace routes share one private cudaMemPool per
/// process/device so freed blocks are reused instead of returning pages to the
/// OS on every operator call. The default release threshold keeps 128 MiB
/// cached. Frameworks may lower/raise it or trim idle blocks after a model is
/// torn down.

#include <cstddef>

namespace nnops::cuda {

/// Set the number of cached pool bytes the driver retains before returning
/// memory to the OS (release threshold). Takes effect for future creation and
/// updates an already-created pool.
void set_workspace_pool_release_threshold(size_t bytes);

/// Current configured release threshold in bytes.
size_t workspace_pool_release_threshold();

/// Return idle cached pool pages to the driver. Live allocations are unaffected.
void trim_workspace_pool();

} // namespace nnops::cuda
