#pragma once
/// @file norm.hpp
/// @brief Normalization operators — BatchNorm, LayerNorm, RMSNorm, GroupNorm,
///        InstanceNorm, L2Norm.
///
/// One NormAttributes struct and one norm() entry, distinguished by NormType;
/// the SIMD kernels are consolidated (simd_kernel/simd_norm.hpp).
///
/// Inputs by type: BatchNorm X,scale,bias,mean,var (5); LayerNorm X,scale[,bias]
/// (2-3); RMSNorm X,scale (2); GroupNorm X,scale[,bias] (2-3); InstanceNorm
/// X[,scale[,bias]] (1-3: a channel-last per-(sample, channel) normalization
/// over the spatial axes; the affine is optional, and bias needs scale);
/// L2Norm X (1).
/// With `add_residual`, an extra input R is pre-added to X (see the
/// attribute). The output Y has X's shape.
///
/// LayerNorm and RMSNorm take a 1-centered weight (`(1+w)`, `one_plus_weight`):
/// Gemma's zero-centered norm. The `+1` is applied in the row kernel rather than
/// folded into the stored weight, so an f16/bf16 weight keeps its small-|w|
/// correction.
///
/// RMSNorm takes a gate (`gate_activation`), which turns it into the fused
/// RMSNormGated of the linear-attention blocks: `y = rms_norm(x) · act(g)` with
/// the gate as a trailing input. See the attribute for the slot order.
///
/// `modulate` turns the normalized row into DiT's adaptive LayerNorm (AdaLN /
/// AdaLN-Zero) and Diffusion Policy's FiLM:
///   y = gate? · ((mod_scale + modulation_scale_offset) ⊙ norm(x) + mod_shift)
/// The modulation tensors are appended after the type's existing inputs and
/// broadcast against X under NumPy rules, so one fused pass covers a per-sample
/// [B, D] condition, a per-token [B, S, D] one, or a single [D] vector.
///
/// Quantized input (CPU and CUDA): an s8/u8 X with PerTensor or PerToken params,
/// for LayerNorm / RMSNorm / L2Norm with axis == rank-1 only — one
/// normalization row is then exactly one quantization row. Y is f32/f16 (or
/// bf16 where carried) or s8/u8 per output_dtype, while scale and bias stay
/// f32. BatchNorm, GroupNorm and InstanceNorm have no quantized route, and
/// add_to is rejected on it.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/data_type.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include <cstdint>
#include <span>

namespace nnops {

enum class NormType : uint8_t {
    BatchNorm = 0,   ///< per-channel, with pre-computed mean/var
    LayerNorm = 1,   ///< over [axis, rank), mean + variance
    RMSNorm = 2,     ///< root mean square, no mean subtraction
    GroupNorm = 3,   ///< per group of channels + spatial dims
    L2Norm = 4,      ///< L2 norm, no scale/bias
    InstanceNorm = 5, ///< per-(sample, channel) over spatial dims (channel-last);
                      ///< optional per-channel affine [C]
};

/// Only the fields relevant to the selected `type` are used; the rest are
/// ignored.
struct NormAttributes {
    NormType type = NormType::LayerNorm;

    /// First axis to normalize over (LayerNorm / RMSNorm / L2Norm); -1 is the
    /// last axis.
    int64_t axis = -1;

    /// GroupNorm: number of channel groups. C must be divisible by it; 1 is
    /// LayerNorm-like, C is InstanceNorm-like. InstanceNorm ignores it.
    int64_t num_groups = 1;

    float epsilon = 1e-5f;

    /// BatchNorm: per-channel statistics (true) vs per-element (false).
    bool spatial = true;

    /// Output storage on the quantized path: f32/f16 (or bf16 where the backend
    /// carries it) dequantizes, s8/u8 requantizes with the output view's params.
    /// Ignored for float inputs, whose output follows X's dtype.
    DataType output_dtype = DataType::f32;

    /// Accumulate into the existing output instead of overwriting; rejected on
    /// the quantized-input path.
    bool add_to = false;

    /// 1-centered weight: the effective scale is `(1 + w)` instead of `w`. This
    /// is Gemma's zero-centered RMSNorm (and the Qwen3-Next / 3.5 / 4 norms);
    /// the stored weight is the *offset* from one, so exporting it into a plain
    /// `w` tensor would lose the small-|w| correction in f16/bf16. The `+1`
    /// happens inside the row kernel, so the cost is one vector add per row.
    /// LayerNorm and RMSNorm only — the other types reject it.
    bool one_plus_weight = false;

    /// Pre-add a residual before normalizing: `y = norm(X + R)`, the transformer
    /// block's `norm(x + sublayer(x))` in one pass. R follows the type's own
    /// slots and precedes the gate/modulation slots (see NormInputs):
    ///   LayerNorm  [X, scale, bias?, residual]  (4 inputs; bias may be empty)
    ///   RMSNorm    [X, scale, residual]         (3, or 4 with gate)
    ///   L2Norm     [X, residual]                (1)
    /// R must match X's dims and dtype, and the normalized axis must be the
    /// rank-1 dense tail; InstanceNorm, BatchNorm, GroupNorm and quantized X are
    /// rejected. `add_to` still applies to the output, after the normalization.
    bool add_residual = false;

    /// RMSNormGated (GatedDeltaNet's output norm): the result is multiplied by
    /// `act(gate)`, a trailing input shaped like X:
    ///   RMSNorm  [X, scale, gate]              (3 inputs)
    ///   RMSNorm  [X, scale, residual, gate]    (4, with add_residual)
    /// The multiply rides on the row the norm kernel just wrote, so the fused
    /// call replaces Norm -> Activation -> Eltwise with one pass over the
    /// hidden. None disables; RMSNorm only (the other types' scale/group
    /// geometry has no gated consumer, and the quantized path rejects it).
    EpilogueActivateType gate_activation = EpilogueActivateType::None;

    /// Output epilogue fused into the same write-back pass. Every norm type
    /// accepts the full Epilogue chain: `activate(clamp(qdq(x), min_clip,
    /// max_clip))` followed by the per-channel quantization stage, applied
    /// after normalization/modulation/gating and before `add_to`. Graph form:
    /// Norm -> Activation / Clip becomes one Norm node, removing the second
    /// read+write pass over the activation.
    ///
    /// The quantization stage's channel index is the output channel for
    /// BatchNorm, GroupNorm and InstanceNorm, the position within the
    /// normalized row for LayerNorm / RMSNorm / L2Norm, and the
    /// last-dimension position for non-spatial BatchNorm. CPU and CUDA apply the same chain.
    Epilogue epilogue{};

    /// Adaptive normalization (DiT's AdaLN / AdaLN-Zero, Diffusion Policy's
    /// FiLM): the normalized row is re-scaled and re-shifted by conditioning
    /// tensors supplied as inputs, in the same row pass:
    ///   y = gate? · ((mod_scale + modulation_scale_offset) · norm(x) + mod_shift)
    /// The modulation pair is appended after the type's existing inputs, and a
    /// gate (AdaLN-Zero) is one slot past that:
    ///   LayerNorm  [X, scale?, bias?, residual?, mod_scale, mod_shift, gate?]
    ///   RMSNorm    [X, scale?, residual?, mod_scale, mod_shift, gate?]
    ///   GroupNorm  [X, scale, bias?, mod_scale, mod_shift, gate?]
    ///   L2Norm     [X, residual?, mod_scale, mod_shift, gate?]
    /// `scale` may be an empty view — AdaLN's LayerNorm usually has no learned
    /// affine — and `bias`/`residual` follow their own attributes (a bias can
    /// also be an empty view). The modulation tensors broadcast against X under
    /// NumPy rules with the normalized width as the shared last axis, so
    /// [B, D] applies one condition per sample, [B, S, D] one per token and [D]
    /// one to every row. GroupNorm's modulation is per channel: [C] or [N, C].
    /// The normalized axis must be the rank-1 dense tail (the row kernel's
    /// fast path); the quantized route, BatchNorm, and the RMSNormGated form
    /// (`gate_activation`) reject modulation. CPU only.
    bool modulate = false;

    /// The effective modulation scale is `mod_scale + this`. 1.0 is DiT's
    /// `(1 + scale)` and Diffusion Policy's FiLM, 0.0 a plain
    /// `scale · norm(x) + shift`.
    float modulation_scale_offset = 1.0f;

    /// AdaLN-Zero: one extra trailing input multiplies the modulated result.
    /// Requires `modulate`.
    bool modulation_gate = false;
};

/// ---- functional API -------------------------------------------------------

/// The normalized inputs, named. Only the slots the attributes select are read;
/// the rest stay default (empty) views.
///
/// norm() flattens these back to the positional list the kernel takes, in this
/// order:
///   input,
///   scale, [bias,]               BatchNorm: scale, bias, mean, variance
///                                 LayerNorm/GroupNorm: scale, bias if present
///                                 (LayerNorm's bias slot stays even when empty
///                                 under add_residual); InstanceNorm: each of
///                                 scale/bias present individually (both may
///                                 be absent; bias requires scale); RMSNorm: scale
///                                 L2Norm: none
///   [residual,]                  add_residual
///   [gate,]                      gate_activation (RMSNormGated)
///   [mod_scale, mod_shift,       modulate (+ modulation_gate)
///    mod_gate]
template <class T>
struct NormInputsT {
    T input;
    T scale;     ///< LayerNorm/GroupNorm/RMSNorm; InstanceNorm optional [C]
    T bias;      ///< optional / BatchNorm / InstanceNorm optional [C]
    T mean;      ///< BatchNorm
    T variance;  ///< BatchNorm
    T residual;  ///< add_residual
    T gate;      ///< gate_activation (RMSNormGated)
    T mod_scale; ///< modulate
    T mod_shift; ///< modulate
    T mod_gate;  ///< modulation_gate (AdaLN-Zero)
};

/// The views the operator reads, and the descriptors its shape query reads:
/// one definition, so the two cannot drift apart.
using NormInputs = NormInputsT<TensorView>;
using NormInputsDesc = NormInputsT<TensorDesc>;

/// The same slots as descriptors, for the shape queries.
inline NormInputsDesc norm_descs(const NormInputs& in)
{
    return {in.input.desc(), in.scale.desc(), in.bias.desc(), in.mean.desc(), in.variance.desc(), in.residual.desc(), in.gate.desc(), in.mod_scale.desc(), in.mod_shift.desc(), in.mod_gate.desc()};
}

/// Output descriptor; the output has X's shape, with the storage dtype chosen
/// by `output_dtype` on the quantized-input path.
Status norm_output_desc(const NormAttributes& attrs, const NormInputsDesc& inputs,
                        TensorDesc& out);

/// Execute.
Status norm(const NormAttributes& attrs, TensorView& out, const NormInputs& inputs,
            const ComputeContext& ctx = {});

/// In-place contract: the CPU row kernels read before they store, so `out` may
/// take the storage of an input with the same element geometry.
bool norm_supports_inplace(const NormInputsDesc& inputs, const TensorDesc& out) noexcept;

}  // namespace nnops
