#pragma once
/// @file quant_linear.hpp
/// @brief QuantizeLinear / DequantizeLinear operators.
///
/// QuantizeLinear:   y = clamp(round(x / scale) + zero_point, type_min, type_max)
/// DequantizeLinear: y = (x - zero_point) * scale
///
/// Three granularities — PerTensor, PerToken, PerChannel — picked from the
/// scale shape and `axis` (ONNX conventions); see resolve_quant_granularity.
/// Layout-agnostic: the kernels treat the tensor as a flat row-major numel()
/// array (rows must be compact — a padded row pitch is unsupported), so no
/// layout tag is interpreted. Floating operands are f32/f16 (bf16 where
/// carried; a bf16 dequantize request reads as f32); integers s8/u8.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/quant_params.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct QuantLinearAttributes {
    /// -1: PerToken — one param per innermost row (for [..., H], numel/H
    ///     entries). >= 0: PerChannel — one param per index along `axis`,
    ///     broadcast over the rest; intended for weights. A scalar scale
    ///     (numel == 1) is PerTensor regardless of `axis`.
    int64_t axis = -1;

    /// QuantizeLinear: output integer type (s8/u8). DequantizeLinear: output
    /// float type (f32/f16; anything else reads as f32 in the query and the
    /// call).
    DataType output_dtype = DataType::s8;
};

/// Scalar scale → PerTensor, axis < 0 → PerToken, else PerChannel.
inline QuantGranularity resolve_quant_granularity(const TensorView& scale,
                                                  int64_t axis) {
    if (scale.numel() <= 1) {
        return QuantGranularity::PerTensor;
    }
    return (axis < 0) ? QuantGranularity::PerToken : QuantGranularity::PerChannel;
}

/// x (f32/f16), y_scale (f32), y_zero_point (s8/u8) → y (s8/u8).
Status quantize_linear_output_desc(const QuantLinearAttributes& attrs,
                                   const TensorDesc& input, const TensorDesc& scale,
                                   const TensorDesc& zero_point, TensorDesc& out);
Status quantize_linear(const QuantLinearAttributes& attrs, TensorView& out, TensorView input,
                       TensorView scale, TensorView zero_point, const ComputeContext& ctx = {});

/// x (s8/u8), x_scale (f32), x_zero_point (s8/u8) → y (f32/f16). An integer
/// attrs.output_dtype is read as f32 — a dequantized output is always float.
Status dequantize_linear_output_desc(const QuantLinearAttributes& attrs,
                                     const TensorDesc& input, const TensorDesc& scale,
                                     const TensorDesc& zero_point, TensorDesc& out);
Status dequantize_linear(const QuantLinearAttributes& attrs, TensorView& out, TensorView input,
                         TensorView scale, TensorView zero_point, const ComputeContext& ctx = {});

}  // namespace nnops
