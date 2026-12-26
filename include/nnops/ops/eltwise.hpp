#pragma once
/// @file eltwise.hpp
/// @brief Eltwise operator — element-wise binary operations on two tensors.
///
/// Both inputs broadcast against each other under the NumPy rules and share a
/// dtype with the output. Equal shapes take the tiled SIMD route, a broadcast
/// an index-driven general loop. Quantized (s8/u8) in and out is a fused path:
/// dequantize both sides, apply the op in f32, requantize. All three must be
/// quantized — no float/int mixing — share one PerTensor or PerToken
/// granularity, and have the same shape: the fused tile path has no broadcast.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

enum class EltwiseType : uint8_t {
    Add,   ///< C = A + B
    Sub,   ///< C = A - B
    Mul,   ///< C = A * B
    Div,   ///< C = A / B
    Min,   ///< C = element-wise min(A, B)
    Max,   ///< C = element-wise max(A, B)
    Pow,   ///< C = A ^ B  (pow(A, B))

    // ---- graph-support set ----
    Atan2,       ///< C = atan2(A, B)
    Fmod,        ///< C = fmod(A, B) — truncated remainder, sign of A
    LogAddExp,   ///< C = ln(exp(A) + exp(B)), computed stably
    FloorDivide, ///< C = floor(A / B)
    Remainder,   ///< C = remainder(A, B) — IEEE remainder, quotient to nearest even
};

struct EltwiseAttributes {
    EltwiseType type = EltwiseType::Add;

    /// Accumulate into the existing output instead of overwriting (residual);
    /// rejected on the quantized path.
    bool add_to = false;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor: the NumPy broadcast of the two input shapes.
Status eltwise_output_desc(const EltwiseAttributes& attrs, const TensorDesc& a,
                           const TensorDesc& b, TensorDesc& out);

/// Execute; the backend is ctx.backend.
Status eltwise(const EltwiseAttributes& attrs, TensorView& out, TensorView a, TensorView b,
               const ComputeContext& ctx = {});

/// In-place contract: the CPU kernels read before they store.
bool eltwise_supports_inplace(const TensorDesc& a, const TensorDesc& b,
                              const TensorDesc& out) noexcept;

}  // namespace nnops
