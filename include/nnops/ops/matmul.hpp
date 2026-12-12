#pragma once
/// @file matmul.hpp
/// @brief MatMul operator: C = A × B.
///
/// C = epilogue(alpha × (A × B) + bias + beta × C_old). The optional third
/// input is a per-column [N] bias; it sits between the product and the
/// activation and is never scaled by alpha. Its dtype follows the output — the
/// output's fp dtype on an fp destination, int32 on an integer one, where it is
/// added to the compensated int32 accumulate before the activation.
/// `residual_pre_activation` folds old C into the same sum on every route,
/// including the integer ones that ignore beta.
///
/// Routes: f32/f16 × f32/f16 (including Q4_0/Q4_1/Q8_0 block weights), s8|u8 × s8 with
/// output_dtype s32/s8/u8 (integral) or f32/f16 (dequantized), and an fp
/// activation carrying QuantParams × s8 (quantized on the fly). On aarch64
/// bf16 takes the float routes too, including a Q4_0/Q4_1/Q8_0 B decoded into the
/// BFMMLA operand layout. On CUDA a 16-bit activation against a block-packed B
/// is the w4a16 kernel (the decode is fused into the B panel fill); a f32
/// activation against one stays on the CPU. N-D batched with
/// numpy-style broadcasting on the leading dims; a batch-free B (rank two,
/// leading dims of one, or a packed blob) folds those axes into M — every batch
/// element multiplies the same B, so [..., M, K] x [K, N] is one GEMM rather
/// than one M-row product per element. alpha rides the RHS pack on the
/// fp routes; the integer routes ignore it, since requantization belongs in the
/// output QuantParams.
///
/// prepack is a caller-driven pair: matmul_prepack_weight_desc() answers the blob that
/// sizes the buffer (unsupported when this B has no packed form), and
/// matmul_prepack_weight() fills the caller's storage. A float blob is cut into
/// k segments of a divisor of K (see matmul_packed_b_geom), so one segment's
/// panels are contiguous at the pack's own stride; the plan pins kc to a
/// segment. That is why alpha, which otherwise rides the RHS pack, must be 1.
/// The segmented int8 blob has its panel correction block read at the call's
/// kc, so its plan pins kc to one segment instead, and only an s8 activation
/// can read it. On an SME machine an
/// s8 weight prepacked for an integral output takes the ZA blob instead: raw B,
/// whole K, s8 and u8 activations both, and an fp output decodes it once. A
/// packed B carries N but no K: the check takes K from A, and the
/// backend's numel check catches a blob packed against another K.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct MatMulAttributes {
    bool transpose_a = false;
    bool transpose_b = false;

    /// Scale for the A×B product only — bias and beta×C_old stay unscaled.
    /// The fp routes fold it into the RHS pack; the integer routes ignore it
    /// (an int32 accumulate has no scale of its own, and requantization belongs
    /// in the output QuantParams).
    float alpha = 1.0f;

    /// Scale for old C; beta = 0 (default) overwrites C, beta = 1 accumulates.
    float beta = 0.0f;

    /// Add the old C to the product before the epilogue — epilogue(A×B + bias +
    /// C_old), the ResNet pre-activation order — so the clamp and the activation
    /// see the residual. The destination is read before it is written, so it
    /// must hold the residual on entry. The routes run the beta = 1 order on
    /// every CPU route, the integer ones included (they ignore beta natively);
    /// when this is set, `beta` is not used. Only an fp output is supported (a
    /// requantized residual would need its own add).
    bool residual_pre_activation = false;

    /// Integer-path output type: s32 (default) is the raw int32 accumulate
    /// (MatMulInteger semantics); s8/u8 requantize it with the output's
    /// QuantParams (round half away from zero, clamped, f32 product) and take
    /// an int32 bias, or an f32 one — a real value the dequantizing write-back
    /// adds, which is how a quantized graph's folded activation and bias land;
    /// f32/f16 dequantize it. Ignored for fp × fp, whose output follows the
    /// input dtype.
    DataType output_dtype = DataType::s32;

    /// Integer storage for the activation quantization on the fp-activation ×
    /// s8 path (s8 default, or u8); only read when is_fp_quant_matmul() holds.
    DataType act_quant_dtype = DataType::s8;

    Epilogue epilogue{};
};

/// True for the integer GEMM — an s8/u8 A against an s8 B (the MatMulInteger
/// operand pairs), whose raw int32 accumulate `output_dtype` returns as s32 or
/// requantizes to s8/u8. The operator and the CPU backend must agree on this
/// pair (the backend fuses exactly the cases whose output dtype the operator
/// resolves), so the test lives here.
inline constexpr bool is_int8_matmul(DataType a, DataType b) noexcept {
    return (a == DataType::s8 || a == DataType::u8) && b == DataType::s8;
}

/// True for the offline-quantized-activation GEMM: a floating-point A carrying
/// active (per-tensor or per-token) QuantParams against an s8 B. The kernel
/// quantizes A to `act_quant_dtype` on the fly, runs the int8 GEMM, and
/// dequantizes the int32 accumulate back to A's dtype. With inactive QuantParams
/// the pair has no defined semantics, so the backend rejects it rather than
/// reading B as floats.
inline bool is_fp_quant_matmul(DataType a, DataType b, const QuantParams& a_qp) noexcept {
    return (a == DataType::f32 || a == DataType::f16) && b == DataType::s8 && a_qp.is_active();
}

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status matmul_output_desc(const MatMulAttributes& attrs, const TensorDesc& a,
                          const TensorDesc& b, const TensorDesc& bias, TensorDesc& out);

/// Execute: every buffer is the caller's; bias may be an empty view.
Status matmul(const MatMulAttributes& attrs, TensorView& out, TensorView a,
              TensorView b, TensorView bias, const ComputeContext& ctx = {});

/// Prepack query: the blob to allocate for this B, or unsupported when the
/// route has no packed form (a non-CPU backend, or a dtype with none).
Status matmul_prepack_weight_desc(const MatMulAttributes& attrs, const TensorView& weight,
                                  const ComputeContext& ctx, TensorDesc& out);

/// Fill the caller's buffer from the raw B, in the order
/// `attrs.transpose_b` says. The buffer must be the blob the query described
/// and, for a quantized B, carry the source weight's QuantParams.
Status matmul_prepack_weight(const MatMulAttributes& attrs, const TensorView& weight,
                             TensorView& dst, const ComputeContext& ctx);

}  // namespace nnops
