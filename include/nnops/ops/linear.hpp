#pragma once
/// @file linear.hpp
/// @brief Linear (fully-connected) operator: output = input × weight^T + bias.
///
///   f32 × f32, f16 × f16             → output follows the input dtype
///   bf16 × bf16                      → aarch64 CPU and CUDA, same output rule
///   f32/f16 : q4_0/q4_1/q8_0         → the same, with a block-packed weight
///                                      (decoded inside the RHS pack or the
///                                      fused kernel); bf16 : block weights on
///                                      aarch64
///   CUDA f16/bf16 : q4_0/q4_1/q8_0   → w4a16: the same output rule, with the
///                                      decode fused into the B panel fill
///   u8 × s8, s8 × s8 (quantized)     → output follows `output_dtype`:
///                                      f32/f16 dequantizes, s32/s8/u8 stays
///                                      integral
///   gated (CPU f32/f16 or aarch64 bf16, plus f16 : q4_0/q4_1; CUDA f32/f16
///   dense or f16 : q4_0/q4_1/q8_0)   → the weight is [2N, K]; the output is
///                                      the SwiGLU/GeGLU combine of the halves
///
/// The quantized path folds the QuantParams carried by the two input
/// TensorViews into each int32 accumulate — X's per-tensor / per-token, W's
/// per-tensor / per-channel. Inactive parameters are scale 1 and zero point 0,
/// i.e. a plain integer product. An s8/u8 output requantizes with the output's
/// QuantParams, clamped to the destination's storage range.
///
/// The weight is [N, K] and the product is X × W^T, i.e. the MatMul kernel with
/// `transpose_b`; the input is [..., K] and the output [..., N], leading dims
/// preserved. Bias, epilogue and add_to ride the output write-back; the
/// residual is added after the epilogue unless `residual_pre_activation` folds
/// it into the sum the epilogue sees. The optional [N] bias follows the output
/// dtype — int32 (the accumulate domain), or f32 on an s8/u8 destination (a
/// real value, which the dequantizing write-back adds). With `gated`, the
/// weight carries the gate and value halves ([2N, K]) and the output is the
/// SwiGLU combine of the two.
///
/// prepack is the same caller-driven pair as MatMul's, with the weight's
/// transpose fixed: linear_prepack_weight_desc() answers the blob,
/// linear_prepack_weight() fills the caller's buffer — on CPU and, for an s8
/// weight, CUDA as well. For f32/f16 the blob is MatMul's PackedB panels (cut
/// into k segments of a divisor of K, or the ZA PackedBSme form on an SME
/// machine); AArch64 bf16 uses the BFMMLA PackedB layout. The blob removes the
/// per-call RHS pack — and why alpha must be 1 for those (the s8 route ignores
/// alpha). An s8 weight is packed into
/// the segmented panels cut into ⌈K/512⌉ k segments (read by an s8 activation
/// only), or on SME for an integral output into the ZA blob; CUDA packs it
/// into PackedBCudaQuant. A q4_0/q4_1 weight packs into the compact PackedB
/// decode blob (N % 8 == 0, K % 32 == 0, alpha == 1). u8 and q8_0 weights have
/// no packed form and the query answers unsupported.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include <cstdint>
#include <limits>
#include <span>

namespace nnops {

struct LinearAttributes {
    Epilogue epilogue{};

    /// Accumulate into the existing output instead of overwriting (residual).
    bool add_to = false;

    /// Order of the add_to term relative to the epilogue:
    ///   false: y = epilogue(x·wᵀ + bias) + residual
    ///   true:  y = epilogue(x·wᵀ + bias + residual)
    /// The pre-activation form is the ResNet block's order: the residual joins
    /// the sum MatMul's clamp and activation see, so it folds into the GEMM call
    /// even with an active epilogue, on every CPU route that writes an fp output
    /// — fp, block-quantized and int8. An identity epilogue folds either way.
    /// Only meaningful with add_to; the gated combine, an integer output and
    /// the CUDA kernel refuse it rather than apply the residual on the wrong
    /// side.
    bool residual_pre_activation = false;

    /// Quantized-path output type: f32/f16 dequantize, s32/s8/u8 stay integral
    /// (s8/u8 requantize with the output's QuantParams). Anything else selects
    /// f32. Ignored for fp operands, whose output follows the input dtype.
    ///
    /// An integer output takes its bias as int32 (or f32 on an s8/u8
    /// destination); see MatMulAttributes.
    DataType output_dtype = DataType::f32;

    // ---- gated (SwiGLU / GeGLU) form -------------------------------------
    // The weight is [2N, K] and the bias [2N]: rows [0, N) are the gate, rows
    // [N, 2N) the value, and the output is [..., N]:
    //
    //   y = epilogue( act(gate) · (value + beta) )
    //
    // with both halves clamped to ±limit when limit is finite. act is
    // gate_activation: Silu gives gate·sigmoid(alpha·gate), so alpha 1, beta 0,
    // limit +inf is standard SwiGLU and GPT-OSS uses 1.702 / 1.0 / 7.0; Gelu
    // (tanh approximation) gives GeGLU, the Gemma FFN. This is the same combine
    // the MoE operator applies inside an expert, so a dense FFN's gate/up pair
    // costs one GEMM and one output pass instead of a GEMM, a split and two
    // elementwise passes. fp operands only.
    bool gated = false;

    /// Gate activation of the gated form: Silu (SwiGLU, default), Gelu
    /// (GeGLU), Relu, Sigmoid, Tanh or None. alpha applies to Silu only; any
    /// other type is refused with Status::unsupported.
    EpilogueActivateType gate_activation = EpilogueActivateType::Silu;
    float gate_alpha = 1.0f;
    float gate_beta = 0.0f;
    float gate_limit = std::numeric_limits<float>::infinity();
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status linear_output_desc(const LinearAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out);

/// Execute: every buffer is the caller's; bias may be an empty view.
Status linear(const LinearAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx = {});

/// Prepack query: the blob to allocate for this [N, K] weight, or unsupported
/// when the weight has no packed form.
Status linear_prepack_weight_desc(const LinearAttributes& attrs, const TensorView& weight,
                                  const ComputeContext& ctx, TensorDesc& out);

/// Fill the caller's buffer from the raw [N, K] weight. For a quantized weight
/// the buffer must carry the source's QuantParams.
Status linear_prepack_weight(const LinearAttributes& attrs, const TensorView& weight,
                             TensorView& dst, const ComputeContext& ctx);

}  // namespace nnops
