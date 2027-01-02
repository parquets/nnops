#pragma once
/// @file conv1d.hpp
/// @brief 1D convolution — NHWC input and HWIO weight, with groups and dilation.
///
/// 1D is the 2D convolution with a 1-wide second spatial axis, and that is
/// exactly how it runs: the activation is lifted from [N, L, C] to
/// [N, 1, L, C] and the Conv2D implicit-GEMM kernel is called with a kernel of
/// {1, K}. The lift keeps the caller's row pitch and layout, and because the
/// lifted height is one the derived channel/batch/output strides are the 1D
/// ones — so the GEMM geometry is the one a native 1D conv would have
/// (pixel-major).
///
/// Activation [N, L, IC] (channel-last), weight [K, IC/G, OC] (HWIO), bias [OC]
/// optional, output [N, OL, OC].
///
/// Data types: f32/f16 (and bf16 where the backend carries it) on every tensor
/// (the floating-point route), or the quantized route — an s8 weight with
/// per-channel QuantParams against a u8/s8/f16/f32 activation with per-tensor
/// QuantParams, producing fp or s8/u8 output (see output_dtype and
/// is_quantized_conv1d()). The bias dtype follows the output, as on Conv2D.
///
/// Reused from Conv2D rather than reimplemented: the im2col/GEMM tiling, the
/// int8 route, and the depthwise hand-off (fp weights only; a group of one
/// input and one output channel runs the depthwise kernels on the raw weight).
/// Not offered: Winograd (its square tile has no 1-wide analogue) and
/// prepacked weights (the weight already is the [OC][IC/G·K] matrix the GEMM
/// wants, so there is no prepack query).
///
/// Parallelism: the 2D plan splits over (batch, group, output-row chunk, weight
/// chunk) and a 1D tensor has exactly one output row, so on a wide pool a 1D
/// call can leave most workers idle — an int8 conv at N = 1 has a single task.
/// The CPU driver splits the L axis into contiguous chunks when
/// the plan under-subscribes the pool, each chunk calling the same kernel on a
/// sub-view; the chunks write disjoint output positions and read the same
/// weight, so the result is bit-exact whatever the split. See
/// wide_split_chunks() in src/backend/cpu/conv/conv2d_implicit_gemm.cpp for
/// the rule (a one-row output, long enough to amortize the halo and bounded by
/// weight traffic).

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include <cstdint>
#include <span>

namespace nnops {

/// True when the weight dtype selects the quantized route; both backends
/// dispatch on this predicate.
inline constexpr bool is_quantized_conv1d(DataType weight_dtype) noexcept {
    return weight_dtype == DataType::s8;
}

/// Attributes describing a 1D convolution.
struct Conv1DAttributes {
    int64_t kernel_size = 1;
    int64_t stride = 1;
    int64_t dilation = 1;
    /// Symmetric zero-padding, the shorthand for both ends.
    int64_t padding = 0;

    /// Explicit leading/trailing pad. Setting either nonzero switches to the
    /// explicit form (see detail/padding.hpp).
    int64_t padding_begin = 0;
    int64_t padding_end = 0;

    int64_t groups = 1;

    enum class AutoPad : uint8_t {
        NOTSET = 0,
        SAME_UPPER,
        SAME_LOWER,
        VALID,
    };
    AutoPad auto_pad = AutoPad::NOTSET;

    /// Write-back post-processing. On an s8/u8 destination a plain epilogue
    /// (None, or Relu alone) runs on the int32 accumulate before the requant;
    /// anything else (a round trip, a clip bound, another activation)
    /// dequantizes, applies the epilogue and requantizes — the same rules as
    /// Conv2DAttributes::epilogue.
    Epilogue epilogue{};

    /// Accumulate into the existing output instead of overwriting (residual
    /// connections without a separate add kernel).
    bool add_to = false;

    // ---- quantized route (is_quantized_conv1d(weight): s8 weights) ----------
    // Same names and meanings as Conv2DAttributes; ignored on the fp route.

    /// Quantized-route output dtype.
    ///   f32 (default) / f16: dequantize the int32 accumulate. With an fp
    ///                        activation the output follows the activation's
    ///                        dtype and this value is ignored; with a
    ///                        pre-quantized (u8/s8) activation it is honoured.
    ///   s8 / u8:             requantize with the output's QuantParams. Honoured
    ///                        for every activation dtype; the bias is then int32
    ///                        (or f32, which takes the float write-back path).
    /// Any other value is refused by the kernel plan.
    DataType output_dtype = DataType::f32;

    /// Integer storage an fp activation is quantized to inside the kernel, per
    /// im2col tile: s8 (default) or u8. Only read when the activation is f32/f16.
    DataType act_quant_dtype = DataType::s8;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status conv1d_output_desc(const Conv1DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out);

/// Execute: every buffer is the caller's; bias may be an empty view. The weight
/// is the raw HWIO tensor — there is no packed form, because the weight already
/// is the [OC][IC/G·K] matrix the GEMM reads.
Status conv1d(const Conv1DAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx = {});

}  // namespace nnops
