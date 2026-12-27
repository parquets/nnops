/// @file norm.cpp
/// @brief Normalization operator dispatch (BatchNorm/LayerNorm/RMSNorm/GroupNorm/
///        InstanceNorm/L2Norm).

#include "nnops/ops/norm.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

#include "nnops/detail/small_vector.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(NormAttributes, norm_cpu)
NNOPS_DECLARE_CUDA(NormAttributes, norm_cuda)

namespace {

constexpr size_t kNormSlots = 10;

/// Expected input count range for each norm type, as {min_inputs, max_inputs}.
/// A pre-add residual occupies one fixed trailing slot, so the count is exact
/// (LayerNorm keeps the bias slot even when it is empty). A gate is one more
/// trailing slot on RMSNorm, after the residual. Modulation appends its
/// (mod_scale, mod_shift) pair, and AdaLN-Zero's gate one more, after
/// everything else.
std::pair<int, int> norm_input_range(NormType type, bool add_residual, bool gated,
                                     bool modulate, bool modulation_gate)
{
    std::pair<int, int> range;
    switch (type) {
    case NormType::BatchNorm:
        range = {5, 5};
        break;
    case NormType::LayerNorm:
        range = add_residual ? std::pair<int, int>{4, 4} : std::pair<int, int>{2, 3};
        break;
    case NormType::RMSNorm:
        range = add_residual ? std::pair<int, int>{gated ? 4 : 3, gated ? 4 : 3} :
                               std::pair<int, int>{gated ? 3 : 2, gated ? 3 : 2};
        break;
    case NormType::GroupNorm:
        range = {2, 3};
        break;
    case NormType::InstanceNorm:
        range = {1, 3};
        break;
    case NormType::L2Norm:
        range = add_residual ? std::pair<int, int>{2, 2} : std::pair<int, int>{1, 1};
        break;
    default:
        return {0, 0};
    }
    if (modulate) {
        range.first += 2;
        range.second += 2;
        if (modulation_gate) {
            range.first += 1;
            range.second += 1;
        }
    }
    return range;
}

/// The named slots back to the positional list the kernels take; see the
/// order documented on NormInputs.
template <class T>
size_t flatten(const NormAttributes& attrs, const NormInputsT<T>& in,
               T (&slots)[kNormSlots])
{
    const bool gated = attrs.gate_activation != EpilogueActivateType::None;
    size_t n = 0;
    slots[n++] = in.input;
    switch (attrs.type) {
    case NormType::BatchNorm:
        slots[n++] = in.scale;
        slots[n++] = in.bias;
        slots[n++] = in.mean;
        slots[n++] = in.variance;
        break;
    case NormType::LayerNorm:
        slots[n++] = in.scale;
        // The residual keeps a fixed slot, so the bias slot stays in the list
        // even when AdaLN supplies no affine.
        if (!detail::absent(in.bias) || attrs.add_residual) {
            slots[n++] = in.bias;
        }
        break;
    case NormType::GroupNorm:
        slots[n++] = in.scale;
        if (!detail::absent(in.bias)) {
            slots[n++] = in.bias;
        }
        break;
    case NormType::InstanceNorm:
        // Affine is optional: no scale/bias is the ncnn affine=0 form. A
        // bias without scale is rejected in validate().
        if (!detail::absent(in.scale)) {
            slots[n++] = in.scale;
        }
        if (!detail::absent(in.bias)) {
            slots[n++] = in.bias;
        }
        break;
    case NormType::RMSNorm:
        slots[n++] = in.scale;
        break;
    case NormType::L2Norm:
        break;
    default:
        break;
    }
    if (attrs.add_residual) {
        slots[n++] = in.residual;
    }
    if (gated) {
        slots[n++] = in.gate;
    }
    if (attrs.modulate) {
        slots[n++] = in.mod_scale;
        slots[n++] = in.mod_shift;
        if (attrs.modulation_gate) {
            slots[n++] = in.mod_gate;
        }
    }
    return n;
}

/// NumPy broadcast of one modulation tensor against X over X's leading dims
/// (the normalized axis is the rank-1 tail, so the last dim is the shared
/// width). `last_dim` is the width the modulation's own last axis must match.
bool modulation_shape_ok(const TensorDesc& mod, const TensorDesc& x, int64_t last_dim)
{
    if (mod.rank <= 0 || mod.rank > x.rank) {
        return false;
    }
    if (mod.dims[static_cast<size_t>(mod.rank - 1)] != last_dim) {
        return false;
    }
    const int64_t offset = x.rank - mod.rank;
    const int64_t outer = x.rank > 0 ? x.rank - 1 : 0;
    for (int64_t d = 0; d < outer; ++d) {
        const int64_t md = d - offset;
        if (md < 0) {
            continue;
        }
        const int64_t m = mod.dims[static_cast<size_t>(md)];
        if (m != 1 && m != x.dims[static_cast<size_t>(d)]) {
            return false;
        }
    }
    return true;
}

} // anonymous namespace

Status norm_output_desc(const NormAttributes& attrs, const NormInputsDesc& in, TensorDesc& out)
{
    if (in.input.rank < 1) {
        return Status::invalid_argument;
    }
    out = in.input;
    // Quantized X (s8/u8): the output storage type is chosen by the caller —
    // f32/f16 to read back dequantized values, s8/u8 to requantize.
    if (is_quantized_dtype(in.input.dtype)) {
        out.dtype = attrs.output_dtype;
    }
    return Status::ok;
}

Status norm_validate(const NormAttributes& attrs, const NormInputsDesc& in,
                     const TensorDesc& out)
{
    TensorDesc slots[kNormSlots];
    const size_t n = flatten(attrs, in, slots);
    const std::span<const TensorDesc> inputs(slots, n);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);
    const bool gated = attrs.gate_activation != EpilogueActivateType::None;
    const bool modulate = attrs.modulate;
    const bool mod_gate = modulate && attrs.modulation_gate;

    // The 1-centered weight is a scale transform: LayerNorm and RMSNorm read
    // scale through norm_apply_row, which applies it. BatchNorm folds ns/nb
    // itself, GroupNorm broadcasts one pair per group, and L2Norm has no
    // weight at all.
    if (attrs.one_plus_weight && attrs.type != NormType::LayerNorm &&
        attrs.type != NormType::RMSNorm) {
        return Status::unsupported;
    }

    // InstanceNorm is the per-channel-over-spatial form; the fused residual
    // belongs to the contiguous row norms and is refused before the input
    // count would see the extra trailing slot.
    if (attrs.type == NormType::InstanceNorm && attrs.add_residual) {
        return Status::unsupported;
    }

    // RMSNormGated is the gated form's one model (GatedDeltaNet): the gate is a
    // per-element multiplier over the normalized row (`act(g)`, then `add_to`),
    // which only the RMSNorm row kernel has -- the CUDA one included.
    if (gated && (attrs.type != NormType::RMSNorm || !is_gate_activation(attrs.gate_activation))) {
        return Status::unsupported;
    }

    // Modulation is the adaptive-normalization form. It needs the row kernel's
    // contiguous tail and has no quantized route, its gate is AdaLN-Zero's
    // (a plain multiply, not an activation), and the two trailing-gate forms
    // would compete for the same slot.
    if (attrs.modulation_gate && !modulate) {
        return Status::invalid_argument;
    }
    if (modulate && (attrs.type == NormType::BatchNorm ||
                     attrs.type == NormType::InstanceNorm || gated)) {
        return Status::unsupported;
    }

    const auto [min_n, max_n] =
        norm_input_range(attrs.type, attrs.add_residual, gated, modulate, mod_gate);
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), static_cast<size_t>(min_n),
                                   static_cast<size_t>(max_n), 1));
    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const TensorDesc& x = inputs[0];
    // Spatial BatchNorm, GroupNorm and InstanceNorm walk the NHWC/NDHWC pixel
    // order; a dense activation has no route.
    if ((attrs.type == NormType::BatchNorm && attrs.spatial) ||
        attrs.type == NormType::GroupNorm || attrs.type == NormType::InstanceNorm) {
        if (!is_channel_last(x.layout)) {
            return Status::unsupported;
        }
    }
    if (attrs.type == NormType::InstanceNorm) {
        // Per-(sample, channel) over the spatial axes in channel-last order:
        // no residual, gate, modulation or quantized route; the learned affine
        // [C] is optional (bias requires scale), and the quantized-input path
        // has no InstanceNorm form.
        if (x.rank < 2 || is_quantized_dtype(x.dtype) || !is_channel_last(x.layout) ||
            attrs.add_residual) {
            return Status::unsupported;
        }
        const int64_t C = x.dims[static_cast<size_t>(x.rank - 1)];
        if (C <= 0) {
            return Status::invalid_argument;
        }
        if (detail::absent(in.scale) && !detail::absent(in.bias)) {
            return Status::invalid_argument;
        }
        const auto check_affine = [&](const TensorDesc& t) {
            if (t.rank != 1 || t.dims[0] != C || t.dtype != x.dtype) {
                return Status::invalid_argument;
            }
            return Status::ok;
        };
        if (!detail::absent(in.scale)) {
            NNOPS_TRY(check_affine(in.scale));
        }
        if (!detail::absent(in.bias)) {
            NNOPS_TRY(check_affine(in.bias));
        }
        const TensorDesc& y = outputs[0];
        if (y.rank != x.rank || y.dtype != x.dtype || y.layout != x.layout) {
            return Status::invalid_argument;
        }
        for (int64_t d = 0; d < x.rank; ++d) {
            if (y.dims[static_cast<size_t>(d)] != x.dims[static_cast<size_t>(d)]) {
                return Status::invalid_argument;
            }
        }
        return Status::ok;
    }
    const int64_t rank = x.rank;
    const int64_t axis = attrs.axis < 0 ? attrs.axis + rank : attrs.axis;
    const bool tail = (axis == rank - 1);
    const auto same_as_x = [&](const TensorDesc& t) {
        if (t.rank != rank || t.numel() != x.numel()) {
            return false;
        }
        for (int64_t i = 0; i < rank; ++i) {
            if (t.dims[static_cast<size_t>(i)] != x.dims[static_cast<size_t>(i)]) {
                return false;
            }
        }
        return true;
    };

    // Every norm type takes the full epilogue chain (round trip, clip,
    // activation and the per-channel quantization stage); both backends apply
    // it in the same write-back pass. Unsupported combinations such as
    // modulation on CUDA are rejected by their own routes.

    // The gate is the trailing slot, after the optional residual. It is one
    // element per normalized element, so it needs the same contiguous-tail
    // shape the residual does.
    if (gated) {
        const TensorDesc& g = inputs.back();
        if (is_quantized_dtype(x.dtype) || g.dtype != x.dtype) {
            return Status::unsupported;
        }
        if (!tail) {
            return Status::unsupported;
        }
        if (!same_as_x(g)) {
            return Status::invalid_argument;
        }
    }

    // The modulation pair (then AdaLN-Zero's gate) is the last group of slots,
    // so the type's own slots keep their indices.
    if (modulate) {
        if (is_quantized_dtype(x.dtype) || !tail ||
            (attrs.type != NormType::LayerNorm && attrs.type != NormType::RMSNorm &&
             attrs.type != NormType::GroupNorm && attrs.type != NormType::L2Norm)) {
            return Status::unsupported;
        }
        const size_t mod_first = inputs.size() - (mod_gate ? 3u : 2u);
        const TensorDesc& ms = inputs[mod_first];
        const TensorDesc& mt = inputs[mod_first + 1];
        if (ms.dtype != x.dtype || mt.dtype != x.dtype) {
            return Status::unsupported;
        }
        if (mod_gate && inputs.back().dtype != x.dtype) {
            return Status::unsupported;
        }

        if (attrs.type == NormType::GroupNorm) {
            // FiLM: per channel, optionally per sample.
            const int64_t C = x.dims[static_cast<size_t>(rank - 1)];
            const auto group_mod_ok = [&](const TensorDesc& m) {
                if (m.rank < 1 || m.rank > 2) {
                    return false;
                }
                if (m.dims[static_cast<size_t>(m.rank - 1)] != C) {
                    return false;
                }
                return m.rank == 1 || m.dims[0] == 1 || m.dims[0] == x.dims[0];
            };
            if (!group_mod_ok(ms) || !group_mod_ok(mt) ||
                (mod_gate && !group_mod_ok(inputs.back()))) {
                return Status::invalid_argument;
            }
        } else {
            const int64_t width = x.dims[static_cast<size_t>(rank - 1)];
            if (!modulation_shape_ok(ms, x, width) || !modulation_shape_ok(mt, x, width)) {
                return Status::invalid_argument;
            }
            if (mod_gate && !modulation_shape_ok(inputs.back(), x, width)) {
                return Status::invalid_argument;
            }
        }
    }

    if (!attrs.add_residual) {
        return Status::ok;
    }

    // The fused `norm(x + r)` is the contiguous-tail case only, on a floating
    // X: the row kernels read both operands as one run.
    if (attrs.type != NormType::LayerNorm && attrs.type != NormType::RMSNorm &&
        attrs.type != NormType::L2Norm) {
        return Status::unsupported;
    }
    const size_t trailing = (gated ? 1u : 0u) + (modulate ? (mod_gate ? 3u : 2u) : 0u);
    const TensorDesc& residual = inputs[inputs.size() - 1 - trailing];
    if (!tail) {
        return Status::unsupported;
    }
    if (is_quantized_dtype(x.dtype) || residual.dtype != x.dtype) {
        return Status::unsupported;
    }
    if (!same_as_x(residual)) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status norm(const NormAttributes& attrs, TensorView& out, const NormInputs& inputs,
            const ComputeContext& ctx)
{
    TensorView slots[kNormSlots];
    const size_t n = flatten(attrs, inputs, slots);
    const std::span<const TensorView> in(slots, n);
    TensorView outs[] = {out};

    if (attrs.modulate) {
        // AdaLN drops the learned affine: `scale`, `bias` and (without
        // add_residual) `residual` may arrive as empty views, so only the
        // slots that hold data are checked.
        if (out.is_empty() || slots[0].is_empty()) {
            return Status::invalid_argument;
        }
        const bool bf16_ok = detail::backend_has_bf16(ctx.backend);
        if (!bf16_ok && out.data_type() == DataType::bf16) {
            return Status::unsupported;
        }
        for (const auto& v : in) {
            if (!v.is_empty() && !bf16_ok && v.data_type() == DataType::bf16) {
                return Status::unsupported;
            }
        }
    } else {
        NNOPS_TRY(detail::check_views(ctx.backend, outs, in, 1));
    }

    NNOPS_TRY(norm_validate(attrs, norm_descs(inputs), out.desc()));

    // Backend capability: the modulated row kernel is CPU-only.
    if (attrs.modulate && ctx.backend != Backend::CPU) {
        return Status::unsupported;
    }

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::norm_cpu(attrs, out, in, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::norm_cuda(attrs, out, in, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

bool norm_supports_inplace(const NormInputsDesc& in, const TensorDesc& out) noexcept
{
    return detail::may_alias_any(out, in.input, in.scale, in.bias, in.mean, in.variance,
                                 in.residual, in.gate, in.mod_scale, in.mod_shift,
                                 in.mod_gate);
}

} // namespace nnops
