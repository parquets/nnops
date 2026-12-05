#pragma once
/// @file qdq_stage.hpp
/// @brief The folded Quantize→Dequantize round trip, as plain scalars.
///
/// A QDQ graph puts a QuantizeLinear→DequantizeLinear pair between a producer
/// and its clip/activation (`Conv → Q → DQ → Clip → Q`). The CPU folds that
/// chain into the epilogue (nnops::apply_epilogue_qdq); every CUDA route that
/// applies an epilogue folds the same round trip, or a call that runs on this
/// backend would silently drop it.
///
/// The struct is included from plain host translation units as well (the
/// hand-written GEMMs' call structs), so it carries no CUDA qualifiers; the
/// device-side application is compiled only where the CUDA front end sees it.

#include <nnops/core/epilogue.hpp>

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace nnops::backend::cuda {

/// `scale <= 0` disables the stage, the same sentinel the operator's Epilogue
/// uses.
struct QdqStage {
    float scale = 0.0f;
    int32_t zero_point = 0;
    int32_t min = 0;
    int32_t max = 255;
};

/// The stage a caller folded into its Epilogue attributes.
inline QdqStage make_qdq_stage(const Epilogue& ep) noexcept
{
    return QdqStage{ep.qdq_scale, ep.qdq_zero_point, ep.qdq_min, ep.qdq_max};
}

#if defined(__CUDACC__)
/// The round trip on one scalar — the device twin of
/// nnops::apply_epilogue_qdq. An fma into the quantize grid, a nearest-even
/// round, the storage clamp, then back out; identity when disabled.
/// `nearbyintf` is nearest-even under the default rounding mode, and
/// `__fmaf_rn` keeps the multiply and add fused, so the folded chain and the
/// separate kernels agree on the boundary cases.
__device__ inline float gemm_apply_qdq(const QdqStage& q, float x)
{
    if (!(q.scale > 0.0f)) {
        return x;
    }
    const float z = static_cast<float>(q.zero_point);
    float v = nearbyintf(__fmaf_rn(x, 1.0f / q.scale, z));
    v = fminf(fmaxf(v, static_cast<float>(q.min)), static_cast<float>(q.max));
    return (v - z) * q.scale;
}
#endif

} // namespace nnops::backend::cuda
