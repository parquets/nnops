#pragma once
/// @file backend.hpp
/// @brief Backend enum for selecting the compute backend.
///
/// The CPU operators take transient scratch from the caller's ComputeContext
/// (see compute_context.hpp); the library owns no allocator or pool.

#include <cstdint>

namespace nnops {

/// Available compute backends.
enum class Backend : uint8_t {
    CPU    = 0,  ///< CPU reference or optimized implementation
    CUDA   = 1,  ///< NVIDIA CUDA GPU backend
    Vulkan = 2,  ///< Vulkan GPU backend
    Metal  = 3,  ///< Apple Metal GPU backend (unary and eltwise so far)
    Hexagon = 4, ///< Qualcomm Hexagon DSP backend (HVX/HMX over FastRPC + dspqueue)
};

}  // namespace nnops
