#pragma once
/// @file epi_quant.h
/// @brief The epilogue's per-channel quantize/dequantize stage, shared by the
///        CUDA convolution and transpose routes.
///
/// The CPU applies this stage as `apply_epilogue(ep, x, channel)`: after the
/// activation, Requantize gives `round(x / scale) + zp`, Dequantize gives
/// `(x - zp) * scale`, with the table indexed by the output channel when it
/// has more than one entry. The host side stages a host table to the device
/// once per call; the device helper is the one call every write-back makes.

#include "common/workspace.hpp"
#include "nnops/core/epilogue.hpp"
#include "nnops/core/status.hpp"

#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace nnops::backend::cuda {

/// Populate `p`'s ep_quant fields from the operator epilogue, staging a
/// multi-entry table through @p scale_buf / @p zp_buf (which must outlive the
/// kernel launch; DeviceScratch's stream-ordered release does).
template <class P>
inline Status stage_epi_quant(const Epilogue& ep, P& p, cudaStream_t stream,
                              DeviceScratch& scale_buf, DeviceScratch& zp_buf)
{
    p.ep_quant = ep.quant;
    p.ep_quant_scales = nullptr;
    p.ep_quant_zp = nullptr;
    p.ep_quant_count = static_cast<int>(ep.quant_param_count);
    p.ep_quant_scale0 = 1.0f;
    p.ep_quant_zp0 = 0;
    if (ep.quant == EpilogueQuantType::None) {
        return Status::ok;
    }
    const int64_t count = ep.quant_param_count;
    if (ep.quant_scales != nullptr) {
        if (count > 1) {
            if (!scale_buf.stage(ep.quant_scales, count * int64_t(sizeof(float)), stream)) {
                return Status::internal;
            }
            p.ep_quant_scales = static_cast<const float*>(scale_buf.ptr);
        } else {
            p.ep_quant_scale0 = ep.quant_scales[0];
        }
    }
    if (ep.quant_zero_points != nullptr) {
        if (count > 1) {
            if (!zp_buf.stage(ep.quant_zero_points, count * int64_t(sizeof(int32_t)), stream)) {
                return Status::internal;
            }
            p.ep_quant_zp = static_cast<const int32_t*>(zp_buf.ptr);
        } else {
            p.ep_quant_zp0 = ep.quant_zero_points[0];
        }
    }
    return Status::ok;
}

#if defined(__CUDACC__)
/// The scale/zero-point at @p idx: the staged table entry when the call
/// carried a multi-entry table, else the per-tensor scalar (or its default).
template <class P>
__device__ inline float epi_quant_scale_at(const P& p, int64_t idx) noexcept
{
    return p.ep_quant_scales != nullptr ? p.ep_quant_scales[idx] : p.ep_quant_scale0;
}

template <class P>
__device__ inline int32_t epi_quant_zp_at(const P& p, int64_t idx) noexcept
{
    return p.ep_quant_zp != nullptr ? p.ep_quant_zp[idx] : p.ep_quant_zp0;
}

template <class P>
__device__ inline float epi_quant_apply(const P& p, float v, int64_t channel) noexcept
{
    if (p.ep_quant == EpilogueQuantType::None) {
        return v;
    }
    const int64_t idx = p.ep_quant_count > 1 ? channel : 0;
    const float scale =
        p.ep_quant_scales != nullptr ? p.ep_quant_scales[idx] : p.ep_quant_scale0;
    const int32_t zp = p.ep_quant_zp != nullptr ? p.ep_quant_zp[idx] : p.ep_quant_zp0;
    if (p.ep_quant == EpilogueQuantType::Requantize) {
        return roundf(v / scale) + static_cast<float>(zp);
    }
    return (v - static_cast<float>(zp)) * scale;
}
#endif

} // namespace nnops::backend::cuda
