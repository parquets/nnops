#pragma once
/// @file unary.hpp
/// @brief Unary operator — element-wise single-tensor math operations.
///
/// output[i] = f(input[i]) with f from UnaryType; shape, rank and layout are
/// preserved. Quantized s8/u8 → s8/u8 runs through a fused
/// dequantize/apply/requantize path (both sides quantized, PerTensor/PerToken
/// only); Round/Ceil/Floor/Trunc are float-meaning ops and reject quantized data.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

enum class UnaryType : uint8_t {
    Exp,    ///< f(x) = exp(x)
    Log,    ///< f(x) = ln(x)
    Sin,    ///< f(x) = sin(x)
    Cos,    ///< f(x) = cos(x)
    Tan,    ///< f(x) = tan(x)
    Tanh,   ///< f(x) = tanh(x)
    Abs,    ///< f(x) = |x|
    Neg,    ///< f(x) = -x
    Sqrt,   ///< f(x) = sqrt(x)
    Erf,    ///< f(x) = erf(x)  (Gauss error function)
    Round,  ///< f(x) = round(x) (nearest integer, ties to even)
    Ceil,   ///< f(x) = ceil(x)
    Floor,  ///< f(x) = floor(x)
    Recip,  ///< f(x) = 1/x
    Sign,   ///< f(x) = sign(x)  (-1, 0, or 1)

    // ---- graph-support set ----
    Exp2,   ///< f(x) = 2^x
    Log2,   ///< f(x) = log2(x)
    Log10,  ///< f(x) = log10(x)
    Asin,   ///< f(x) = asin(x)
    Acos,   ///< f(x) = acos(x)
    Atan,   ///< f(x) = atan(x)
    Sinh,   ///< f(x) = sinh(x)
    Cosh,   ///< f(x) = cosh(x)
    Asinh,  ///< f(x) = asinh(x)
    Acosh,  ///< f(x) = acosh(x)
    Atanh,  ///< f(x) = atanh(x)
    Erfc,   ///< f(x) = erfc(x) = 1 - erf(x)
    Square, ///< f(x) = x * x
    Rsqrt,  ///< f(x) = 1 / sqrt(x)
    Trunc,  ///< f(x) = trunc(x) (round toward zero)
    Expm1,  ///< f(x) = exp(x) - 1, accurate near 0
    Log1p,  ///< f(x) = ln(1 + x), accurate near 0
};

struct UnaryAttributes {
    UnaryType type = UnaryType::Exp;

    /// If true, add into the existing output buffer instead of overwriting.
    bool add_to = false;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status unary_output_desc(const UnaryAttributes& attrs, const TensorDesc& input,
                         TensorDesc& out);

/// Execute; the backend is ctx.backend.
Status unary(const UnaryAttributes& attrs, TensorView& out, TensorView input,
             const ComputeContext& ctx = {});

/// In-place contract: the CPU kernels read before they store, so `out` may take
/// the storage of an input with the same element geometry.
bool unary_supports_inplace(const TensorDesc& input, const TensorDesc& out) noexcept;

}  // namespace nnops
