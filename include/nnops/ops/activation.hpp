#pragma once
/// @file activation.hpp
/// @brief Element-wise Activation operator.
///
/// output[i] = f(input[i]); input and output have the same shape and dtype.
/// Quantized s8/u8 → s8/u8 is a fused dequantize → f32 activation → requantize
/// path; both operands must be quantized, and only PerTensor / PerToken
/// granularity is supported.
///
/// Every type but PRelu takes one input. PRelu takes the activation first and
/// the slope second: a [C] vector (the channel is the last logical axis) or a
/// [1] scalar shared by every channel. PRelu is float-only.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

/// Supported activation types.
enum class ActivationType : uint8_t {
    Relu,
    LeakyRelu,  ///< x > 0 ? x : alpha * x
    Sigmoid,
    Tanh,
    Gelu,       ///< tanh approximation: 0.5x(1 + tanh(c(x + 0.044715x³)))
    Silu,       ///< x * sigmoid(x) (Swish)
    HardSwish,  ///< x * relu6(x + 3) * beta / 6
    Elu,        ///< x > 0 ? x : alpha * (exp(x) - 1)

    // ---- graph-support set ----
    PRelu,       ///< x > 0 ? x : alpha[channel] * x — takes a second input,
                 ///< the slope vector [C] (or [1] for one shared slope)
    HardSigmoid, ///< clamp(alpha * x + beta, 0, 1)
    Softplus,    ///< max(x, 0) + log1p(exp(-|x|)); `beta` scales the input:
                 ///< the result is log1p(exp(beta·x)) / beta
    Selu,        ///< beta (scale) * (x > 0 ? x : alpha * (exp(x) - 1));
                 ///< the published defaults are alpha 1.6732632, beta 1.0507010
    Mish,        ///< x * tanh(softplus(x))
    GeluExact,   ///< 0.5x(1 + erf(x/√2)) — the exact form, slower than Gelu
    QuickGelu,   ///< x * sigmoid(alpha * x); PyTorch's default alpha is 1.702
    CELU,        ///< x > 0 ? x : alpha * (exp(x / alpha) - 1); `alpha` is the CELU parameter (default 1)
    Shrink,      ///< x < -beta ? x + alpha : x > beta ? x - alpha : 0; `alpha` = bias, `beta` = lambda (ONNX defaults 0 / 0.5)
    Threshold,   ///< x > alpha ? 1 : 0; `alpha` is the threshold (default 0)
    BNLL,        ///< ln(1 + exp(x)) (binomial normal log likelihood; numerically stable softplus)
};

/// Attributes for the Activation operator.
struct ActivationAttributes {
    ActivationType type = ActivationType::Relu;
    /// alpha and beta default to the neutral (0 / 1) values LeakyRelu and Elu
    /// expect. A type with a published non-neutral default — HardSigmoid's
    /// (0.2, 0.5), Selu's (1.6732632, 1.0507010), QuickGelu's 1.702, CELU's 1,
    /// Shrink's lambda 0.5 — gets it from the caller; nothing here can tell
    /// "unset" from an explicit 0.
    float alpha = 0.0f;  ///< Slope for LeakyRelu / Elu, the slope of the linear term
                         ///< in HardSigmoid, QuickGelu and Selu; CELU alpha;
                         ///< Shrink bias; Threshold cutoff
    float beta  = 1.0f;  ///< HardSwish scale, HardSigmoid offset, Softplus input scale, Selu scale;
                         ///< Shrink lambda

    /// If true, add result to existing output buffer instead of overwriting.
    bool add_to = false;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status activation_output_desc(const ActivationAttributes& attrs, const TensorDesc& input,
                              const TensorDesc& slope, TensorDesc& out);

/// Execute. `slope` is the PRelu second input ([C] or [1]); every other type
/// takes none and the caller passes an empty view, which is also left out of
/// the input list validate() sees.
Status activation(const ActivationAttributes& attrs, TensorView& out, TensorView input,
                  TensorView slope, const ComputeContext& ctx = {});

/// In-place contract: the CPU kernels read before they store, so `out` may take
/// the storage of an input with the same element geometry.
bool activation_supports_inplace(const TensorDesc& input, const TensorDesc& slope,
                                 const TensorDesc& out) noexcept;

}  // namespace nnops
