#pragma once
/// @file rope.hpp
/// @brief RoPE (Rotary Position Embedding) with mRoPE, position offset and
///        long-context scaling.
///
/// Rotates pairs of the last dim, head_dim (even), by position-dependent
/// angles: theta_i = pos / base^(2*i/rotary_dim), then
///   x'[i0] = x[i0]*cos(theta_i) - x[i1]*sin(theta_i)
///   x'[i1] = x[i1]*cos(theta_i) + x[i0]*sin(theta_i)
/// mRoPE splits rotary_dim into sections, each with its own base. Input and
/// output are [..., S, D].
///
/// Partial rotary: only the first rotary_dim lanes of each head rotate; the
/// rest are copied through. The frequency exponents keep rotary_dim in the
/// denominator, as in HuggingFace's `inv_freq` built over `rotary_dim`.
///
/// Optional fused Q/K normalization: when input [1] is present the row is
/// RMS-normalized over the whole head_dim before the rotation, with a per-lane
/// scale [1] and optional bias [2] — the q_norm / k_norm step Qwen-family
/// models run between the projection and RoPE. Fusing it here removes a full
/// tensor pass and the intermediate write.
///
/// Row s of a batch sits at absolute position pos0(batch) + s, so a decode step
/// can rotate its new token where it really belongs instead of at 0. pos0 is
/// the optional int64 [B] input [5] `position_ids` — the absolute position of
/// each batch's first row, rows consecutive, which is the same tensor
/// causal_attention takes — and falls back to the
/// scalar attribute `position_offset` when the input is absent. Axis 0 is the
/// batch axis; a rank-2 [S, D] input takes a one-element vector.
///
/// Precomputed cos/sin tables: inputs [3]/[4] carry a [S, rotary_dim/2] pair
/// that replaces the angle computation outright — every table row is used
/// as-is, in row order, so position_offset, position_ids, base, mRoPE sections
/// and the scaling types are all ignored. This is the route for models whose
/// rotary
/// embedding does not fit the formulas above: the axial 2D vision RoPE of
/// Qwen2-VL (and MiniCPM-V's mRoPE), TMRoPE, and any table built by the
/// caller's own frequency schedule. Both tables are required together, and
/// their element type is f32 or the activation dtype.
///
/// Long-context scaling follows the HuggingFace `rope_scaling` conventions and
/// rewrites the same angle:
///   Linear   every inverse frequency is divided by scaling_factor.
///   Dynamic  NTK: the base grows once the run's end position passes
///            original_max_position; scaling_factor is the context multiplier
///            the model was trained for.
///   YaRN     NTK-by-parts: high-frequency pairs keep the original angle,
///            low-frequency pairs are interpolated, the ramp between
///            yarn_beta_fast and yarn_beta_slow deciding where, and cos/sin
///            carry a magnitude of 1 + 0.1*ln(scaling_factor) when the factor
///            grows the context (or the explicit attention_factor).
///   Llama3   wavelength bands: pairs whose wavelength stays under
///            original_max_position / high_freq_factor keep the original
///            angle, pairs beyond / low_freq_factor are scaled by the factor,
///            and the band between the two is interpolated smoothly.
/// With mRoPE sections each section scales independently.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace nnops {

enum class RoPEScalingType : uint8_t {
    None = 0,     ///< theta = pos / base^(2*i/rotary_dim)
    Linear = 1,   ///< inverse frequencies divided by the factor
    Dynamic = 2,  ///< NTK: base grows past original_max_position
    YaRN = 3,     ///< NTK-by-parts interpolation + attention magnitude
    Llama3 = 4,   ///< wavelength bands (Llama 3.1)
};

struct RoPEAttributes {
    /// Rotary base frequency (default 10000.0, standard for most LLMs).
    float base = 10000.0f;

    /// true: adjacent pairs (0,1), (2,3), ... (LLaMA); false: split-half pairs
    /// (0, R/2), (1, R/2+1), ... (GPT-NeoX), R = rotary_dim.
    bool interleaved = true;

    /// Lanes of each head that rotate; 0 means the whole head_dim. Must be
    /// even and no larger than head_dim; the lanes past it are copied through.
    int64_t rotary_dim = 0;

    /// Cap on the number of rotating pairs for proportional RoPE (Gemma 4):
    /// pair p >= active_rotary_pairs keeps theta = 0 (cos = 1, sin = 0) while
    /// the rotary_dim denominator and split-half offset are unchanged. 0 means
    /// every pair of rotary_dim/2 rotates.
    int64_t active_rotary_pairs = 0;

    /// Optional LongRoPE per-pair frequency factors (one per pair of
    /// rotary_dim, length rotary_dim/2). Each multiplies the pair's wavelength
    /// ratio: theta = pos / (base^(2p/rotary_dim) * factor[p]).
    std::vector<float> inv_freq_factors;

    /// mRoPE: per-section dim counts; the sum must equal rotary_dim.
    std::vector<int64_t> mrope_section_dims;

    /// mRoPE: per-section base frequencies, same size as mrope_section_dims.
    /// Empty means every section uses `base`.
    std::vector<float> mrope_section_bases;

    /// Absolute position of row 0 for every batch; rows are consecutive.
    /// Ignored when input [5] `position_ids` is present.
    int64_t position_offset = 0;

    /// Long-context scaling; see the file header.
    RoPEScalingType scaling_type = RoPEScalingType::None;

    /// Context-extension factor (HF rope_scaling["factor"]); > 0, 1 = no-op.
    float scaling_factor = 1.0f;

    /// Pretraining context length, the pivot for Dynamic and YaRN; must be
    /// positive for those two.
    int64_t original_max_position = 0;

    /// YaRN ramp bounds in rotations (the paper's 32 and 1).
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;

    /// YaRN cos/sin magnitude; 0 derives it as 1 + 0.1*ln(scaling_factor) when
    /// scaling_factor > 1, else 1.
    float attention_factor = 0.0f;

    /// Llama3 band bounds as divisors of original_max_position; the paper's
    /// 1 and 4. high_freq_factor must exceed low_freq_factor.
    float llama3_low_freq_factor = 1.0f;
    float llama3_high_freq_factor = 4.0f;

    /// Epsilon of the fused RMSNorm (only read when input [1] is present).
    float norm_epsilon = 1e-5f;

    /// Head layout of the rank-4 input: false is [B, H, S, D] (BHSD, the
    /// default), true is [B, S, H, D] (BSHD, HuggingFace order). In BSHD the
    /// sequence axis is rank-3 and each position's rotation is applied to all
    /// H heads; the output keeps the same layout. Rank-4 only when true.
    bool bshd = false;
};

/// The inputs, named. Only [0] is mandatory; the rest default to empty.
///   input         [..., S, D]  the activation
///   scale, bias   [D]  the fused RMSNorm's per-lane vectors (both optional,
///                 scale turning the norm on)
///   cos, sin      [S, rotary_dim/2]  a precomputed table pair, both or
///                 neither
///   position_ids  int64 [B]  the absolute position of each batch's first row
template <class T>
struct RoPEInputsT {
    T input;
    T scale;
    T bias;
    T cos;
    T sin;
    T position_ids;
};

/// The views the operator reads, and the descriptors its shape query reads:
/// one definition, so the two cannot drift apart.
using RoPEInputs = RoPEInputsT<TensorView>;
using RoPEInputsDesc = RoPEInputsT<TensorDesc>;

/// The same slots as descriptors, for the shape queries.
inline RoPEInputsDesc rope_descs(const RoPEInputs& in)
{
    return {in.input.desc(), in.scale.desc(), in.bias.desc(), in.cos.desc(), in.sin.desc(), in.position_ids.desc()};
}

/// ---- functional API -------------------------------------------------------

/// Output descriptor: the input's shape.
Status rope_output_desc(const RoPEAttributes& attrs, const RoPEInputsDesc& inputs,
                        TensorDesc& out);

/// Execute.
Status rope(const RoPEAttributes& attrs, TensorView& out, const RoPEInputs& inputs,
            const ComputeContext& ctx = {});

/// In-place contract: outputs[0] may take the storage of an input with the same
/// element geometry. The CPU kernel reads every element before storing it; the
/// CUDA kernel marks its operands `__restrict__`, so the answer is no there.
bool rope_supports_inplace(const RoPEInputsDesc& inputs, const TensorDesc& out,
                           Backend backend = Backend::CPU) noexcept;

}  // namespace nnops
