#pragma once
/// @file cast.hpp
/// @brief Element-wise dtype conversion (ONNX Cast).
///
/// output[i] = (to)input[i]; shape is preserved and the target dtype comes from
/// the attributes, so the operator can describe its own output.
///
///   f32 / f16 / bf16  <->  f32 / f16 / bf16
///   f32 / f16 / bf16  <->  s32 / s64 / s8 / u8
///   s32 / s64 / s8 / u8 <-> s32 / s64 / s8 / u8
///
/// Rules, matching onnxruntime:
///   - float -> integer truncates toward zero and saturates to the destination
///     range; NaN maps to 0. (ONNX leaves both undefined; a fixed answer keeps
///     a graph reproducible instead of depending on the host's cvttsd2si.)
///   - integer -> float rounds to nearest as the hardware converts.
///   - integer -> integer goes through int64, so an index wider than f32's
///     24-bit mantissa survives; float -> integer clamps at ±2^63 before the
///     truncation, so no conversion is undefined.
///   - float -> float rounds to nearest even in the destination format.
///
/// bf16 follows the backend gate: an x86-64 CPU build has no bf16 kernel, so a
/// bf16 operand there returns Status::unsupported (see dtype_in).

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct CastAttributes {
    /// Destination dtype. The caller still allocates the output with this dtype;
    /// validate() rejects a mismatch rather than reinterpreting the buffer.
    DataType to = DataType::f32;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read. The output
/// takes attrs.to, so the caller allocates with that dtype.
Status cast_output_desc(const CastAttributes& attrs, std::span<const TensorDesc> inputs,
                        TensorDesc& out);

/// Execute; the backend is ctx.backend.
Status cast(const CastAttributes& attrs, TensorView& out, TensorView input,
            const ComputeContext& ctx = {});

/// In-place contract: the CPU kernels read before they store.
bool cast_supports_inplace(std::span<const TensorDesc> inputs,
                           std::span<const TensorDesc> outputs) noexcept;

}  // namespace nnops
