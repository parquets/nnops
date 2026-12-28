#pragma once
/// @file deformable_conv2d.hpp
/// @brief DeformableConv2D — 2D deformable convolution (DCN v1/v2) over NHWC
///        activations, matching ONNX DeformConv (opset 19).
///
/// Inputs (all floating point, f32 or f16 on the CPU route):
///   X       [N, IH, IW, IC]                       NHWC activation
///   W       [KH, KW, IC/G, OC]                     HWIO filter, OC last
///   offset  [N, OH, OW, 2 * OG * KH * KW]          NHWC, see below
///   bias    [OC]                                   optional
///   mask    [N, OH, OW, OG * KH * KW]              optional
/// Output:
///   Y       [N, OH, OW, OC]                        NHWC, X's dtype
///
/// `G` is `groups` (convolution groups, as Conv2D), `OG` is `offset_groups`
/// (ONNX `offset_group`, must divide IC). The offset/mask tensors are stored
/// channel-last like the activation: per output pixel, channel
///   (og * KH * KW + kh * KW + kw) * 2 + {0: dy, 1: dx}     in offset
///   (og * KH * KW + kh * KW + kw)                          in mask
/// Input channel `c` belongs to offset group `c / (IC / OG)`; its sampling
/// offset is that group's (dy, dx), added in input-pixel units to the regular
/// tap position `oh * SH - pad_top + kh * DH`, `ow * SW - pad_left + kw * DW`.
/// The tap value is the bilinear interpolation of the four surrounding input
/// pixels (corners outside the image contribute zero, per corner, as in
/// onnxruntime / torchvision), multiplied by the mask value when present.
///
/// `auto_pad` and `padding_begin`/`padding_end` follow Conv2D: the symmetric
/// `padding` shorthand or ONNX's explicit `[top, left, bottom, right]` form.
/// The bias, `epilogue`, `add_to` and `residual_pre_activation` follow the fp
/// Conv2D write-back order.
///
/// f32/f16 only; there is no quantized route. CPU and CUDA both run the
/// implicit-GEMM route (the CUDA kernel mirrors the CPU's bilinear activation
/// gather and reuses Conv2D's tiles). The optional prepack pair
/// (deformable_conv2d_prepack_weight_desc / _prepack_weight) fills a
/// caller-owned blob whose packed weight is [G, KH*KW*IC/G, OC/G] (layout
/// PackedDeformHWIO), removing the raw HWIO's full-OC row stride per group;
/// compute() accepts either the raw HWIO weight or the packed blob on both
/// backends. On CUDA the pack runs as a device kernel, so both views must hold
/// device pointers.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include "nnops/detail/padding.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace nnops {

struct DeformableConv2DAttributes {
    std::array<int64_t, 2> kernel_size = {1, 1};
    std::array<int64_t, 2> stride = {1, 1};
    std::array<int64_t, 2> dilation = {1, 1};
    /// Symmetric zero-padding [PH, PW], the shorthand for both ends.
    std::array<int64_t, 2> padding = {0, 0};

    /// ONNX's explicit `pads = [top, left, bottom, right]`, split by end.
    std::array<int64_t, 2> padding_begin = {0, 0};
    std::array<int64_t, 2> padding_end = {0, 0};

    /// Convolution groups (splits input and output channels).
    int64_t groups = 1;

    /// Groups of sampling offsets (ONNX `offset_group`); must divide IC.
    int64_t offset_groups = 1;

    enum class AutoPad : uint8_t {
        NOTSET = 0,
        SAME_UPPER,
        SAME_LOWER,
        VALID,
    };
    AutoPad auto_pad = AutoPad::NOTSET;

    /// Write-back post-processing.
    Epilogue epilogue{};

    /// Accumulate into the existing output instead of overwriting (residual).
    bool add_to = false;

    /// Order of the add_to term relative to the epilogue:
    ///   false: y = epilogue(conv) + residual
    ///   true:  y = epilogue(conv + residual)
    bool residual_pre_activation = false;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor: [N, OH, OW, OC] from input, weight and the spatial attrs.
Status deformable_conv2d_output_desc(const DeformableConv2DAttributes& attrs,
                                     const TensorDesc& input, const TensorDesc& weight,
                                     const TensorDesc& offset, const TensorDesc& bias,
                                     const TensorDesc& mask, TensorDesc& out);

/// Execute; every buffer is the caller's. `bias` and `mask` may be empty views.
/// `weight` is the raw HWIO filter or the packed blob from prepack_weight().
Status deformable_conv2d(const DeformableConv2DAttributes& attrs, TensorView& out,
                         TensorView input, TensorView weight, TensorView offset,
                         TensorView bias, TensorView mask,
                         const ComputeContext& ctx = {});

/// Prepack query: the blob to allocate for this raw HWIO weight, or
/// unsupported for a non-fp weight / an unsupported backend.
Status deformable_conv2d_prepack_weight_desc(const DeformableConv2DAttributes& attrs,
                                             const TensorView& weight,
                                             const ComputeContext& ctx, TensorDesc& out);

/// Fill the caller's buffer from the raw HWIO weight; `dst` must be the
/// PackedDeformHWIO blob described by the query.
Status deformable_conv2d_prepack_weight(const DeformableConv2DAttributes& attrs,
                                        const TensorView& weight, TensorView& dst,
                                        const ComputeContext& ctx);

}  // namespace nnops
