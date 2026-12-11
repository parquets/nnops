#pragma once
/// @file epilogue.hpp
/// @brief Epilogue type for operator fusion — apply activation functions or
///        other post-processing during output write-back.
///
/// Deliberately separate from activation.hpp (ActivationType /
/// ActivationAttributes): the standalone Activation operator stays free of a
/// "None" sentinel, and future epilogue types (quantize/dequantize, clamp) have
/// a home without polluting the activation concept. The Epilogue struct lives
/// here so operator headers can embed it; apply_epilogue() (scalar and SIMD) is
/// implemented in src/backend/cpu/simd_kernel/simd_epilogue.hpp.
///
/// Every live epilogue is stateless and applied per element as
/// `activate(clamp(x, min_clip, max_clip))`: the clip bounds belong to the
/// epilogue contract, for every operator, not just MatMul. The quantization
/// fields below are the per-channel Dequantize/Requantize stage and are not
/// live yet.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace nnops {

/// Types of activation post-processing that can be fused into an operator's
/// output write-back step.
enum class EpilogueActivateType : uint8_t {
    None       = 0,   ///< Identity — no epilogue (default)
    Relu       = 1,   ///< f(x) = max(0, x)
    Gelu       = 2,   ///< f(x) ≈ x * Phi(x), tanh approximation (matches activation)
    Sigmoid    = 3,   ///< f(x) = 1 / (1 + exp(-x))
    Tanh       = 4,   ///< f(x) = tanh(x)
    LeakyRelu  = 5,   ///< f(x) = x > 0 ? x : alpha * x
    Silu       = 6,   ///< f(x) = x * sigmoid(x) (Swish)
    HardSwish  = 7,   ///< f(x) = x * relu6(x + 3) * beta / 6
    Elu        = 8,   ///< f(x) = x > 0 ? x : alpha * (exp(x) - 1)
    Relu6      = 9,   ///< f(x) = min(max(0, x), 6)
    GeluExact  = 10,  ///< f(x) = 0.5x(1 + erf(x/√2)) — the exact form, not Gelu's tanh
};

/// The activations the *gated* fusion points implement — Linear's gated form,
/// MoE's experts, Norm's RMSNormGated and attention's output gate. All of them
/// are applied to a gate row and multiplied into a value, so they need the same
/// cheap elementwise set; the remaining activations (LeakyRelu, Elu, Relu6,
/// HardSwish) carry parameters the gated kernels have no slot for.
constexpr bool is_gate_activation(EpilogueActivateType t) noexcept {
    switch (t) {
    case EpilogueActivateType::None:
    case EpilogueActivateType::Silu:
    case EpilogueActivateType::Gelu:
    case EpilogueActivateType::Relu:
    case EpilogueActivateType::Sigmoid:
    case EpilogueActivateType::Tanh:
        return true;
    default:
        return false;
    }
}

/// A quantization stage applied after the activation — the fusion point for a
/// QuantizeLinear/DequantizeLinear that follows a GEMM.
///
/// The stage is per output *row* (the destination's leading axis): a MatMul row
/// is one token, a Conv2D row one output channel, so `quant_scales[k]` is the
/// scale of row k. The int8 GEMM's output pass reads it, which lets a QDQ graph
/// carry the output parameters in the attributes instead of on the tensor; a
/// per-row table on the output view works too. Quantize from a floating-point
/// producer (writing s8 directly) is not implemented.
enum class EpilogueQuantType : uint8_t {
    None = 0,       ///< identity
    Requantize = 1, ///< y = clamp(round(x / scale) + zero_point)
    Dequantize = 2, ///< y = (x − zero_point) · scale
};

/// Epilogue descriptor — bundled into operator attributes.
struct Epilogue {
    EpilogueActivateType type  = EpilogueActivateType::None;
    float                alpha = 0.0f;   ///< Slope for LeakyRelu, alpha for Elu
    float                beta  = 1.0f;   ///< Parameter for HardSwish

    float min_clip = -std::numeric_limits<float>::infinity();  ///< Clamp bounds, applied before the activation.
    float max_clip =  std::numeric_limits<float>::infinity();

    // ---- Quantize→Dequantize round trip, applied before the clip ----------
    //
    // A QDQ graph puts a QuantizeLinear→DequantizeLinear pair between a
    // producer and its activation (`Conv → Q → DQ → Clip → Q`). Folding the
    // whole chain into the epilogue must keep that pair: the round trip is a
    // real re-quantization of the output, not an approximation of one, and
    // dropping it changes the value the following quantize sees (ORT keeps it
    // too — see docs/nnops-quantization-improvements.md). `qdq_scale <= 0`
    // disables the stage; otherwise the round trip is
    //
    //   x ← (clamp(round_half_even(x / qdq_scale) + qdq_zero_point,
    //              qdq_min, qdq_max) − qdq_zero_point) · qdq_scale
    //
    // with [qdq_min, qdq_max] the storage range of the quantize (u8: 0..255,
    // s8: −128..127).
    float qdq_scale = 0.0f;
    int32_t qdq_zero_point = 0;
    int32_t qdq_min = 0;
    int32_t qdq_max = 255;

    // ---- Quantization stage, applied after the activation ----
    EpilogueQuantType quant = EpilogueQuantType::None;

    /// One entry per output row when quant_param_count > 0; a single entry (or
    /// nullptr with quant_param_count == 0) means per-tensor.
    const float* quant_scales = nullptr;
    const int32_t* quant_zero_points = nullptr;  ///< Optional; nullptr means zero.
    int64_t quant_param_count = 0;

    /// Reserved: the row layout makes this the leading axis (0) everywhere.
    int64_t quant_axis = 0;
};

/// True when the epilogue does anything at all: an activation type, a finite
/// clip bound, or the quantization stage. Routes use this — not a type check —
/// to decide whether their write-back pass has work to do, so a pure Clip
/// written as `Epilogue{min_clip, max_clip}` is honoured everywhere.
inline bool epilogue_is_active(const Epilogue& ep) noexcept {
    return ep.type != EpilogueActivateType::None ||
           ep.quant != EpilogueQuantType::None ||
           ep.qdq_scale > 0.0f ||
           ep.min_clip > -std::numeric_limits<float>::infinity() ||
           ep.max_clip <  std::numeric_limits<float>::infinity();
}

/// True when the epilogue cannot be applied to an int32 accumulate: a round
/// trip, a clip bound, or an activation other than Relu. A quantized route
/// whose destination is an integer requantizes straight from the accumulate
/// when this is false; otherwise it dequantizes first — the write-back is then
/// exactly the fp one followed by a requantizing store.
inline bool epilogue_needs_fp(const Epilogue& ep) noexcept {
    return ep.qdq_scale > 0.0f ||
           (ep.type != EpilogueActivateType::None && ep.type != EpilogueActivateType::Relu) ||
           ep.min_clip > -std::numeric_limits<float>::infinity() ||
           ep.max_clip <  std::numeric_limits<float>::infinity();
}

/// The round-trip stage on one scalar; identity when disabled.
inline float apply_epilogue_qdq(const Epilogue& ep, float x) noexcept {
    if (!(ep.qdq_scale > 0.0f)) {
        return x;
    }
    // QuantizeLinear rounds the quotient, then adds the zero point
    // (ONNX: `saturate(round(x / y_scale) + y_zero_point)`). Folding the zero
    // point into the fma rounds `x / scale + zp` instead: with a large zero
    // point the f32 sum loses the fractional bits the rounding needs, and a
    // value a hair below a `.5` boundary lands on it. Round first, add the
    // (integer) zero point after.
    const float z = static_cast<float>(ep.qdq_zero_point);
    float q = std::nearbyintf(x * (1.0f / ep.qdq_scale)) + z;
    q = std::min(std::max(q, static_cast<float>(ep.qdq_min)),
                 static_cast<float>(ep.qdq_max));
    return (q - z) * ep.qdq_scale;
}

/// The per-row scale / zero point of the quant stage, with the per-tensor form
/// (count <= 1) shared by every row. A null table reads as scale 1 / zero 0.
inline float epilogue_quant_scale(const Epilogue& ep, int64_t row) noexcept {
    if (ep.quant_scales == nullptr) { return 1.0f; }
    return ep.quant_scales[ep.quant_param_count > 1 ? row : 0];
}

inline int32_t epilogue_quant_zero(const Epilogue& ep, int64_t row) noexcept {
    if (ep.quant_zero_points == nullptr) { return 0; }
    return ep.quant_zero_points[ep.quant_param_count > 1 ? row : 0];
}

// ---- Scalar apply_epilogue ----
// Defined in src/backend/cpu/simd_kernel/simd_epilogue.hpp.

/// Apply an epilogue to a single scalar value; identity for type == None.
float apply_epilogue(const Epilogue& ep, float x);

/// Apply an epilogue at a channel index. Activation types ignore @p channel;
/// quantization epilogues (future) use per-channel or per-tensor parameters.
float apply_epilogue(const Epilogue& ep, float x, int64_t channel);

}  // namespace nnops
