#pragma once
/// @file transpose_conv3d.hpp
/// @brief TransposeConv3D — transposed 3D convolution (deconvolution).
///
/// The 3-D form of TransposeConv2D, in ONNX's ConvTranspose convention: the
/// image is [N, ID, IH, IW, IC] (channel-last); the weight is
/// [IC, OC/G, KD, KH, KW] — input channel outermost, the opposite of Conv3D's
/// weight; and the output is [N, OD, OH, OW, OC], bias
/// [OC] optional. Grouped, dilated and strided, with output_padding
/// resolving the output size when the stride does not:
///   OD = (ID - 1)·SD - 2·PD + DD·(KD - 1) + output_padding[0] + 1.
///
/// Data types: f32/f16 (bf16 on AArch64 CPU builds; CUDA accepts f32/f16 only).
/// The floating-point route only — there is no quantized 3-D transposed route —
/// and the operator is refused on any other layout or dtype.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace nnops {

/// Attributes describing a 3D transposed convolution.
struct TransposeConv3DAttributes {
    /// Kernel size [KD, KH, KW].
    std::array<int64_t, 3> kernel_size = {1, 1, 1};

    /// Stride [SD, SH, SW].
    std::array<int64_t, 3> stride = {1, 1, 1};

    /// Dilation [DD, DH, DW].
    std::array<int64_t, 3> dilation = {1, 1, 1};

    /// Symmetric zero-padding [PD, PH, PW]; subtracted from the output (the
    /// opposite of regular conv).
    std::array<int64_t, 3> padding = {0, 0, 0};

    /// Extra size on each spatial dimension's trailing edge, to disambiguate
    /// the output size when stride > 1.
    std::array<int64_t, 3> output_padding = {0, 0, 0};

    /// Groups for grouped / depthwise transpose convolution.
    int64_t groups = 1;

    /// Post-processing applied during output write-back (default: identity).
    Epilogue epilogue{};

    /// If true, add into the existing output buffer instead of overwriting.
    bool add_to = false;

    /// Order of the add_to term relative to the epilogue:
    ///   false: y = epilogue(conv) + residual
    ///   true:  y = epilogue(conv + residual)
    /// Only meaningful with add_to.
    bool residual_pre_activation = false;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status transpose_conv3d_output_desc(const TransposeConv3DAttributes& attrs,
                                    const TensorDesc& input, const TensorDesc& weight,
                                    const TensorDesc& bias, TensorDesc& out);

/// Execute: every buffer is the caller's; bias may be an empty view. The weight
/// is read raw — [IC][OC/G][KD][KH][KW] — and there is no packed form.
Status transpose_conv3d(const TransposeConv3DAttributes& attrs, TensorView& out,
                        TensorView input, TensorView weight, TensorView bias,
                        const ComputeContext& ctx = {});

}  // namespace nnops
