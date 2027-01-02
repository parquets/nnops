#pragma once
/// @file transpose_conv2d.hpp
/// @brief TransposeConv2D — transposed 2D convolution (deconvolution).
///
/// The backward of a regular convolution. The image tensor is NHWC (the output
/// carries its layout); the weight is [IC, OC/G, KH, KW];
/// bias [OC] optional. Reference: ncnn Deconvolution.
///
/// Data types: f32/f16 (and bf16 where the backend carries it) on every input
/// and output (the floating-point route), or the quantized route — an s8 weight
/// with per-channel QuantParams against a u8/s8/f16/f32 activation with
/// per-tensor QuantParams, producing fp or s8/u8 output (see output_dtype and
/// is_quantized_transpose_conv2d()). The bias dtype follows the output: [OC] in
/// the output's fp dtype on an fp destination, [OC] int32 (the raw accumulate,
/// added before the activation, never scaled) on s8/u8. add_to is refused on
/// the quantized route, and with it the pre-activation order
/// (residual_pre_activation).

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace nnops {

/// True when the weight dtype selects the quantized route; the CPU backend
/// dispatches on this predicate.
inline constexpr bool is_quantized_transpose_conv2d(DataType weight_dtype) noexcept {
    return weight_dtype == DataType::s8;
}

/// Route the caller asks for. There is no inference from the weight shape: the
/// caller names the route, and validate() refuses a weight that does not belong
/// to it.
enum class TransposeConv2DAlgorithm : uint8_t {
    ColGemm = 0,  ///< Pixel/col-GEMM kernel (any geometry)
    Depthwise,    ///< groups == IC == OC, raw [C][1][KH][KW] weight
};

/// Attributes describing a 2D transposed convolution.
struct TransposeConv2DAttributes {
    /// Kernel size [KH, KW].
    std::array<int64_t, 2> kernel_size = {1, 1};

    /// Stride [SH, SW].
    std::array<int64_t, 2> stride = {1, 1};

    /// Dilation [DH, DW].
    std::array<int64_t, 2> dilation = {1, 1};

    /// Symmetric zero-padding [PH, PW]; subtracted from the output (the
    /// opposite of regular conv).
    std::array<int64_t, 2> padding = {0, 0};

    /// Explicit leading/trailing pad, with the same reversed sign as `padding`:
    /// the leading pad is subtracted from the output's start, the trailing one
    /// from its end. Setting any nonzero entry switches to this form. The
    /// current CPU/CUDA routes accept only the symmetric pad and reject an
    /// explicit asymmetric one.
    std::array<int64_t, 2> padding_begin = {0, 0};
    std::array<int64_t, 2> padding_end = {0, 0};

    /// Extra size on each spatial dimension's trailing edge, to disambiguate
    /// the output size when stride > 1.
    std::array<int64_t, 2> output_padding = {0, 0};

    /// Groups for grouped / depthwise transpose convolution.
    int64_t groups = 1;

    /// Post-processing applied during output write-back (default: identity).
    Epilogue epilogue{};

    /// If true, add into the existing output buffer instead of overwriting.
    bool add_to = false;

    /// Route. The caller picks it; `ColGemm` is the universal route and is the
    /// default. `Depthwise` requires groups == IC == OC and the raw
    /// [C][1][KH][KW] weight. A weight that does not belong to the named route
    /// is refused at validate(), never silently rerouted.
    TransposeConv2DAlgorithm algorithm = TransposeConv2DAlgorithm::ColGemm;

    /// Order of the add_to term relative to the epilogue:
    ///   false: y = epilogue(conv) + residual
    ///   true:  y = epilogue(conv + residual)
    /// Only meaningful with add_to. The fp CPU routes (ColGemm and Depthwise)
    /// and the CUDA fp route implement it; the quantized route refuses add_to
    /// altogether, so it has no pre-activation form either.
    bool residual_pre_activation = false;

    // ---- quantized route (is_quantized_transpose_conv2d(weight): s8 weights) --
    // Mirror Conv2D's two attributes: same names, same meaning; ignored on the
    // floating-point route.

    /// Quantized-route output dtype.
    ///   f32 (default) / f16: dequantize the int32 accumulate. With an fp
    ///                        activation the output follows the activation's
    ///                        dtype and this value is ignored; with a
    ///                        pre-quantized (u8/s8) activation it is honoured.
    ///   s8 / u8:             requantize with the output's QuantParams (scale
    ///                        s_w·s_x/out_scale, round to nearest-even,
    ///                        clamped to the storage range; the product is f32).
    ///                        Honoured for every activation dtype; the bias is
    ///                        then int32 rather than the output dtype.
    /// Any other value is refused by the kernel.
    DataType output_dtype = DataType::f32;

    /// Integer storage an fp activation is quantized to inside the kernel: s8
    /// (default) or u8, selecting the clamp range and zero-point convention.
    /// Only read when the activation is f32/f16.
    DataType act_quant_dtype = DataType::s8;
};

/// Recommendation, not a validity gate: true when the weight geometry is the
/// depthwise one (groups == IC == OC and the [C][1][KH][KW] order).
bool depthwise_applicable(const TransposeConv2DAttributes& attrs, const TensorDesc& weight);

/// The route the library would recommend: Depthwise for the depthwise geometry,
/// else ColGemm.
inline TransposeConv2DAlgorithm transpose_conv2d_recommend(
    const TransposeConv2DAttributes& attrs, const TensorDesc& weight)
{
    return depthwise_applicable(attrs, weight) ? TransposeConv2DAlgorithm::Depthwise
                                               : TransposeConv2DAlgorithm::ColGemm;
}

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status transpose_conv2d_output_desc(const TransposeConv2DAttributes& attrs,
                                    const TensorDesc& input, const TensorDesc& weight,
                                    const TensorDesc& bias, TensorDesc& out);

/// Execute: every buffer is the caller's; bias may be an empty view.
Status transpose_conv2d(const TransposeConv2DAttributes& attrs, TensorView& out,
                        TensorView input, TensorView weight, TensorView bias,
                        const ComputeContext& ctx = {});

}  // namespace nnops
