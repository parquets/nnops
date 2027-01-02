#pragma once
/// @file cuda_status.hpp
/// @brief Map CUDA runtime errors onto nnops Status codes.
///
/// A failed CUDA call is classified into the caller-facing categories nnops
/// already speaks: allocation failures are out_of_memory, malformed API or
/// launch-configuration arguments are invalid_argument, features or device
/// images the device cannot run are unsupported, an uninitialized runtime or
/// missing/unavailable device is not_initialized, and every other device or
/// driver failure (asynchronous faults, launch failure, unknown) is the
/// dedicated device_error — distinct from internal, which stays reserved for a
/// broken library invariant.

#include "nnops/core/status.hpp"

#include <cuda_runtime.h>

namespace nnops::backend::cuda {

inline Status cuda_error_status(cudaError_t err) noexcept
{
    switch (err) {
    case cudaSuccess:
        return Status::ok;
    case cudaErrorMemoryAllocation:
        return Status::out_of_memory;
    case cudaErrorInvalidValue:
    case cudaErrorInvalidConfiguration:
    case cudaErrorInvalidPitchValue:
    case cudaErrorInvalidSymbol:
    case cudaErrorInvalidResourceHandle:
    case cudaErrorInvalidDevice:
    case cudaErrorInvalidDevicePointer:
    case cudaErrorInvalidMemcpyDirection:
    case cudaErrorInvalidChannelDescriptor:
    case cudaErrorInvalidTexture:
    case cudaErrorInvalidTextureBinding:
        return Status::invalid_argument;
    case cudaErrorNotSupported:
    case cudaErrorInvalidDeviceFunction:
    case cudaErrorNoKernelImageForDevice:
    case cudaErrorInvalidPtx:
    case cudaErrorLaunchOutOfResources:
    case cudaErrorCooperativeLaunchTooLarge:
#if CUDART_VERSION >= 11000
    case cudaErrorUnsupportedPtxVersion:
    case cudaErrorJitCompilationDisabled:
#endif
        return Status::unsupported;
    case cudaErrorInitializationError:
    case cudaErrorCudartUnloading:
    case cudaErrorInsufficientDriver:
    case cudaErrorNoDevice:
    case cudaErrorDevicesUnavailable:
#if CUDART_VERSION >= 11000
    case cudaErrorCompatNotSupportedOnDevice:
    case cudaErrorDeviceUninitialized:
    case cudaErrorSystemNotReady:
    case cudaErrorCallRequiresNewerDriver:
#endif
        return Status::not_initialized;
    default:
        return Status::device_error;
    }
}

} // namespace nnops::backend::cuda
