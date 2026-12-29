/// @file conv_epilogue.cuh
/// @brief Straight-line epilogue helpers shared by the CUDA convolution routes.
///
/// Conv2D's f16/f32 tiles were the first to carry a compile-time activation tag
/// and a straight-line store loop (`conv_epilogue_stream` in conv2d.cu): the
/// generic element chain tests six block-uniform conditions and runs an
/// eleven-way activation switch per output, and unrolled over a fragment it
/// bloats the kernel to 13-19k SASS instructions. ncu on the other routes found
/// the same shape -- `no_instruction` 2.2-3.6 cycles an issued instruction on
/// transpose_conv2d, conv3d and depthwise_transpose_conv. This header holds the
/// tags and the activation arithmetic those routes share; each kernel keeps its
/// own fragment walk and store shape.
///
/// The tags cover the four activations a mobile backbone poses -- none, relu,
/// relu6 and hard-swish -- and one general arm for the rest. Both activation
/// families agree on the four tags (act_relu == fast relu, act_hard_swish uses
/// the same relu6 form); the general arm selects each caller's own family so
/// the numerics of every route stay unchanged.

#pragma once

#include "../cuda_common.cuh"
#include "../epi_quant.h"
#include "../matmul/gemm_common.cuh"
#include "../matmul/matmul_epilogue.cuh"
#include "conv2d_common.cuh"

namespace nnops::backend::cuda {

namespace conv_epi {

constexpr int kNone = 0;
constexpr int kRelu = 1;
constexpr int kRelu6 = 2;
constexpr int kHardSwish = 3;
constexpr int kGeneral = 4;

__host__ __device__ inline int tag_of(EpilogueActivateType ep) noexcept
{
    switch (ep) {
    case EpilogueActivateType::None: return kNone;
    case EpilogueActivateType::Relu: return kRelu;
    case EpilogueActivateType::Relu6: return kRelu6;
    case EpilogueActivateType::HardSwish: return kHardSwish;
    default: return kGeneral;
    }
}

/// The conditions under which a kernel can take the straight-line store: no
/// residual, no QDQ round trip and no epilogue quant stage. Clip bounds always
/// apply, so they stay in the value path (the identity is two instructions).
__device__ inline bool plain_of(bool add_to, const QdqStage& q,
                                EpilogueQuantType quant) noexcept
{
    return !add_to && !(q.scale > 0.0f) && quant == EpilogueQuantType::None;
}

/// `Fast` selects the tensor-core epilogue's fast transcendental forms
/// (`gemm_apply_activation`) against the operator epilogues' accurate ones
/// (`gemm_apply_epilogue`) for the general arm only.
template <int Epi, bool Fast = false>
__device__ __forceinline__ float activate(EpilogueActivateType ep, float alpha, float beta,
                                          float v)
{
    if constexpr (Epi == kNone) {
        return v;
    } else if constexpr (Epi == kRelu) {
        return fmaxf(v, 0.0f);
    } else if constexpr (Epi == kRelu6) {
        return fminf(fmaxf(v, 0.0f), 6.0f);
    } else if constexpr (Epi == kHardSwish) {
        const float r = fminf(fmaxf(v + 3.0f, 0.0f), 6.0f);
        return v * r * (beta / 6.0f);
    } else if constexpr (Fast) {
        return gemm_apply_activation(ep, alpha, beta, v);
    } else {
        return gemm_apply_epilogue(ep, alpha, beta, v);
    }
}

/// One plain-path element: clip then the tagged activation.
template <int Epi, bool Fast = false>
__device__ __forceinline__ float plain_value(float v, float lo, float hi,
                                             EpilogueActivateType ep, float alpha, float beta)
{
    v = fminf(fmaxf(v, lo), hi);
    return activate<Epi, Fast>(ep, alpha, beta, v);
}

/// The full element chain when `plain_of` is false, in the conv contract order:
/// QDQ round trip, clip, activation, epilogue quant stage.
template <bool Fast = false>
__device__ __forceinline__ float full_value(const QdqStage& q, float lo, float hi,
                                            EpilogueActivateType ep, float alpha, float beta,
                                            EpilogueQuantType qt, const float* quant_scales,
                                            const int32_t* quant_zp, int quant_count,
                                            float quant_scale0, int32_t quant_zp0, float v,
                                            int64_t channel)
{
    v = gemm_apply_qdq(q, v);
    v = fminf(fmaxf(v, lo), hi);
    v = activate<kGeneral, Fast>(ep, alpha, beta, v);
    if (qt == EpilogueQuantType::None) {
        return v;
    }
    const int64_t idx = quant_count > 1 ? channel : 0;
    const float scale = quant_scales != nullptr ? quant_scales[idx] : quant_scale0;
    const int32_t zp = quant_zp != nullptr ? quant_zp[idx] : quant_zp0;
    if (qt == EpilogueQuantType::Requantize) {
        return roundf(v / scale) + static_cast<float>(zp);
    }
    return (v - static_cast<float>(zp)) * scale;
}

} // namespace conv_epi

/// Expand the five-tag dispatch once per store site. `CALL(E)` is invoked with a
/// compile-time tag literal (`conv_epi::kNone`, ...).
#define NNOPS_CONV_EPI_SWITCH(tag_expr, CALL)                                \
    switch (tag_expr) {                                                      \
    case conv_epi::kNone: CALL(conv_epi::kNone); break;                      \
    case conv_epi::kRelu: CALL(conv_epi::kRelu); break;                      \
    case conv_epi::kRelu6: CALL(conv_epi::kRelu6); break;                    \
    case conv_epi::kHardSwish: CALL(conv_epi::kHardSwish); break;            \
    default: CALL(conv_epi::kGeneral); break;                                \
    }

} // namespace nnops::backend::cuda
