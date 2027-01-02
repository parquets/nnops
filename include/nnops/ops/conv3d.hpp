#pragma once
/// @file conv3d.hpp
/// @brief 3D convolution over NDHWC activations.
///
/// Input [N, ID, IH, IW, IC] (channel-last), weight [KD, KH, KW, IC/G, OC] —
/// TensorFlow's conv3d weight, the shape *is* the weight and the output
/// channel is contiguous — output [N, OD, OH, OW, OC], optional bias [OC].
/// Grouped and dilated. The activation and the weight order must pair (see
/// validate()).
///
/// conv3d() takes the raw weight, or the blob conv3d_prepack_weight() built for it
/// (PackedDHWIO, or PackedDHWIOSme on an AArch64 SME machine). The prepack is
/// the caller's decision because it allocates the buffer; it is what lets a
/// repeated call skip the per-call B pack — and, for the SME blob, what puts
/// each group's GEMM on the ZA tiles — and a prepacked weight is refused by
/// every input it was not packed for.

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
inline constexpr bool is_quantized_conv3d(DataType weight_dtype) noexcept {
    return weight_dtype == DataType::s8;
}

/// Convolution route the caller asks for. There is no inference from the weight
/// shape: the caller names the route, and validate() refuses a weight that does
/// not belong to it.
enum class Conv3DAlgorithm : uint8_t {
    ImplicitGemm = 0,  ///< Grouped im2col + GEMM (any geometry, raw or packed weight)
    Depthwise,         ///< groups == OC and IC/G == 1 (groups > 1), raw [KD][KH][KW][C] weight
};

/// Attributes describing a 3D convolution.
struct Conv3DAttributes {
    std::array<int64_t, 3> kernel_size = {1, 1, 1};
    std::array<int64_t, 3> stride = {1, 1, 1};
    std::array<int64_t, 3> dilation = {1, 1, 1};
    /// Symmetric zero-padding [PD, PH, PW], the shorthand for both ends.
    std::array<int64_t, 3> padding = {0, 0, 0};

    /// Explicit leading/trailing pad per axis; setting any nonzero entry
    /// switches to this form (see detail/padding.hpp).
    std::array<int64_t, 3> padding_begin = {0, 0, 0};
    std::array<int64_t, 3> padding_end = {0, 0, 0};

    int64_t groups = 1;

    enum class AutoPad : uint8_t {
        NOTSET = 0,
        SAME_UPPER,
        SAME_LOWER,
        VALID,
    };
    AutoPad auto_pad = AutoPad::NOTSET;

    Epilogue epilogue{};

    /// Accumulate into the existing output instead of overwriting.
    bool add_to = false;

    /// Route. The caller picks it; `ImplicitGemm` is the universal route and is
    /// the default. `Depthwise` requires groups == OC and IC/G == 1 (groups > 1)
    /// and the raw DHWIO weight, which the channel-lane kernel reads as
    /// [KD][KH][KW][C]. A weight that does not belong to the named route is
    /// refused at validate(), never silently rerouted.
    Conv3DAlgorithm algorithm = Conv3DAlgorithm::ImplicitGemm;

    // ---- quantized route (is_quantized_conv3d(weight): s8 weights) ----------
    // Same contract as Conv2D's: same field names, same meaning, ignored on the
    // floating-point route.

    /// Quantized-route output dtype.
    ///   f32 (default) / f16: dequantize the int32 accumulate. With an fp
    ///                        activation the output follows the activation's
    ///                        dtype and this value is ignored — the two must be
    ///                        one float type, so an f16 activation against a
    ///                        f32 output (or the reverse) is unsupported, not
    ///                        converted. With a pre-quantized (u8/s8) activation
    ///                        this value is honoured.
    ///   s8 / u8:             requantize with the output's QuantParams (scale
    ///                        s_w·s_x/out_scale, round to nearest-even,
    ///                        clamped to the storage range; the product is f32).
    ///                        Honoured for every activation dtype; the bias is
    ///                        then int32 rather than the output dtype.
    /// Any other value is refused (s32 included: the raw MatMulInteger
    /// destination exists on MatMul, not here).
    DataType output_dtype = DataType::f32;

    /// Integer storage an fp activation is quantized to inside the kernel, per
    /// im2col tile: s8 (default) or u8, selecting the clamp range.
    DataType act_quant_dtype = DataType::s8;
};

/// Recommendation, not a validity gate: true when the weight geometry is the
/// depthwise one (groups == OC and IC/G == 1, channel-last).
bool depthwise_applicable(const Conv3DAttributes& attrs, const TensorDesc& weight);

/// The route the library would recommend: Depthwise for the depthwise geometry,
/// else ImplicitGemm. Assigning the result keeps the decision in the caller's
/// code while the policy stays in one place.
inline Conv3DAlgorithm conv3d_recommend(const Conv3DAttributes& attrs,
                                        const TensorDesc& weight)
{
    return depthwise_applicable(attrs, weight) ? Conv3DAlgorithm::Depthwise
                                               : Conv3DAlgorithm::ImplicitGemm;
}

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status conv3d_output_desc(const Conv3DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out);

/// Execute: every buffer is the caller's; bias may be an empty view.
Status conv3d(const Conv3DAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx = {});

/// Prepack query: the blob to allocate for this route, or unsupported when the
/// route has no packed form (Depthwise, or any non-CPU backend). Reads
/// metadata only.
Status conv3d_prepack_weight_desc(const Conv3DAttributes& attrs, const TensorView& weight,
                                  const ComputeContext& ctx, TensorDesc& out);

/// Fill the caller's buffer from the raw weight.
Status conv3d_prepack_weight(const Conv3DAttributes& attrs, const TensorView& weight,
                             TensorView& dst, const ComputeContext& ctx);

}  // namespace nnops
