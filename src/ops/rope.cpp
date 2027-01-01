/// @file rope.cpp
/// @brief RoPE operator dispatch.

#include "nnops/ops/rope.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

#include <algorithm>
#include <cmath>

namespace nnops {

namespace {

constexpr size_t kSlots = 6;

/// The named inputs back to the positional list the kernel reads, trailing
/// empty slots dropped.
template <class T>
size_t flatten(const RoPEInputsT<T>& in, T* slots)
{
    slots[0] = in.input;
    slots[1] = in.scale;
    slots[2] = in.bias;
    slots[3] = in.cos;
    slots[4] = in.sin;
    slots[5] = in.position_ids;
    size_t n = kSlots;
    while (n > 0 && detail::absent(slots[n - 1])) {
        --n;
    }
    return n;
}

} // anonymous namespace

namespace backend::cpu {
Status rope_cpu(const RoPEAttributes& attrs, TensorView& out, std::span<const TensorView> inputs,
                const ComputeContext& ctx);
}

#if defined(NNOPS_HAS_CUDA)
namespace backend::cuda {
Status rope_cuda(const RoPEAttributes& attrs, TensorView& out, std::span<const TensorView> inputs,
                 const ComputeContext& ctx);
}
#endif

Status rope_output_desc(const RoPEAttributes&, const RoPEInputsDesc& in, TensorDesc& out)
{
    if (in.input.rank < 1) {
        return Status::invalid_argument;
    }
    out = in.input;
    return Status::ok;
}

Status rope_validate(const RoPEAttributes& attrs, const RoPEInputsDesc& in,
                     const TensorDesc& out)
{
    TensorDesc slots[kSlots];
    const size_t n = flatten(in, slots);
    const std::span<const TensorDesc> inputs(slots, n);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    // [0] x; [1] optional RMSNorm scale, [2] its optional bias; [3]/[4] an
    // optional precomputed cos/sin table; [5] optional int64 [B]
    // position_ids. An omitted slot is a rank-0 desc, so the table pair does
    // not force a dummy scale and bias.
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, kSlots, 1));

    const auto& x = inputs[0];
    NNOPS_TRY(detail::check_rank(x.rank, 2));
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(x.dtype)) {
        return Status::unsupported;
    }
    if (attrs.bshd && x.rank != 4) {
        return Status::invalid_argument;
    }
    const int64_t head_dim = x.dims[static_cast<size_t>(x.rank - 1)];
    if (head_dim <= 0 || head_dim % 2 != 0) {
        return Status::invalid_argument;
    }
    if (attrs.bshd && (x.dims[1] <= 0 || x.dims[2] <= 0)) {
        return Status::invalid_argument;
    }

    const int64_t rotary_dim = attrs.rotary_dim > 0 ? attrs.rotary_dim : head_dim;
    if (rotary_dim < 2 || rotary_dim % 2 != 0 || rotary_dim > head_dim) {
        return Status::invalid_argument;
    }
    if (attrs.active_rotary_pairs < 0 ||
        attrs.active_rotary_pairs > rotary_dim / 2) {
        return Status::invalid_argument;
    }
    if (!attrs.inv_freq_factors.empty() &&
        attrs.inv_freq_factors.size() != static_cast<size_t>(rotary_dim / 2)) {
        return Status::invalid_argument;
    }

    // The fused pre-norm runs over the whole head, so its vectors are
    // head_dim-wide even when only a prefix rotates.
    for (size_t i = 1; i < std::min<size_t>(inputs.size(), 3); ++i) {
        if (inputs[i].rank == 0) {
            continue;
        }
        if (inputs[i].rank != 1 || inputs[i].dims[0] != head_dim || inputs[i].dtype != x.dtype) {
            return Status::invalid_argument;
        }
    }

    // The precomputed tables come as a pair, [S, rotary_dim/2] over the same
    // row order the input uses.
    const bool has_cos = inputs.size() > 3 && inputs[3].rank != 0;
    const bool has_sin = inputs.size() > 4 && inputs[4].rank != 0;
    if (has_cos != has_sin) {
        return Status::invalid_argument;
    }
    if (has_cos) {
        const int64_t seq_len =
            x.dims[static_cast<size_t>(attrs.bshd ? x.rank - 3 : x.rank - 2)];
        for (size_t i = 3; i < 5; ++i) {
            const TensorDesc& t = inputs[i];
            if (t.rank != 2 || t.dims[0] != seq_len || t.dims[1] != rotary_dim / 2 ||
                (t.dtype != DataType::f32 && t.dtype != x.dtype)) {
                return Status::invalid_argument;
            }
        }
    }
    // Per-batch first-row positions: int64 [B], axis 0 of x being the batch
    // axis. A rank-2 [S, D] input (no batch axis) takes one value.
    if (inputs.size() > 5 && inputs[5].rank != 0) {
        const auto& p = inputs[5];
        const bool shape_ok = p.rank == 1 &&
                              (p.dims[0] == 1 ||
                               (x.rank >= 3 && p.dims[0] == x.dims[0]));
        if (p.dtype != DataType::s64 || !shape_ok) {
            return Status::invalid_argument;
        }
    }

    if (!(attrs.norm_epsilon > 0.0f) || !std::isfinite(attrs.norm_epsilon)) {
        return Status::invalid_argument;
    }

    if (!attrs.mrope_section_dims.empty()) {
        int64_t total = 0;
        for (auto d : attrs.mrope_section_dims) {
            total += d;
        }
        if (total != rotary_dim) {
            return Status::invalid_argument;
        }
        if (!attrs.mrope_section_bases.empty() &&
            attrs.mrope_section_bases.size() != attrs.mrope_section_dims.size()) {
            return Status::invalid_argument;
        }
    }

    if (attrs.position_offset < 0) {
        return Status::invalid_argument;
    }
    if (attrs.attention_factor < 0.0f) {
        return Status::invalid_argument;
    }
    if (attrs.scaling_type != RoPEScalingType::None) {
        if (!std::isfinite(attrs.scaling_factor) || attrs.scaling_factor <= 0.0f) {
            return Status::invalid_argument;
        }
        // Every type but Linear pivots on the pretraining context length.
        if (attrs.scaling_type != RoPEScalingType::Linear && attrs.original_max_position <= 0) {
            return Status::invalid_argument;
        }
        if (attrs.scaling_type == RoPEScalingType::Llama3 &&
            (attrs.llama3_low_freq_factor <= 0.0f ||
             attrs.llama3_high_freq_factor <= attrs.llama3_low_freq_factor)) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

Status rope(const RoPEAttributes& attrs, TensorView& out, const RoPEInputs& inputs,
            const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, flatten(inputs, slots));
    TensorView outs[] = {out};

    // Only the activation is mandatory; before the table pair existed the
    // optional slots could simply be dropped, and that has to keep working.
    if (in[0].is_empty() || out.is_empty()) {
        return Status::invalid_argument;
    }
    // Empty optional slots are legal, so the bf16 gate is applied per present
    // view instead of through check_views().
    const bool bf16_ok = detail::backend_has_bf16(ctx.backend);
    if (!bf16_ok && out.data_type() == DataType::bf16) {
        return Status::unsupported;
    }
    for (const auto& v : in) {
        if (!v.is_empty() && !bf16_ok && v.data_type() == DataType::bf16) {
            return Status::unsupported;
        }
    }

    NNOPS_TRY(rope_validate(attrs, rope_descs(inputs), out.desc()));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::rope_cpu(attrs, out, in, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::rope_cuda(attrs, out, in, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

bool rope_supports_inplace(const RoPEInputsDesc& in, const TensorDesc& out,
                           Backend backend) noexcept
{
    return backend == Backend::CPU &&
           detail::may_alias_any(out, in.input, in.scale, in.bias, in.cos, in.sin,
                                 in.position_ids);
}

} // namespace nnops
