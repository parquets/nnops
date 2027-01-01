/// @file linear_attention.cpp
/// @brief LinearAttention dispatch.
///
/// Gated delta-rule linear attention with an optional causal conv1d over the
/// packed Q | K | V channels. Inputs are Q, K, V, Gate [, conv_weights [, beta]],
/// f32 or f16. The key/key-query width is Dk and the value width Dv; they are
/// read from the tensors, so the plain Dk == Dv form needs no extra attributes.
/// num_kv_heads (H_k) defaults to num_heads; K is [B, H_k, S, Dk], V owns the
/// value heads and width [B, H_v, S, Dv], and Q is indexed by the value head
/// (H_q % H_v == 0).
///
/// The operator has two outputs, so the kernel takes the whole span: the
/// attention output [B, H_q, S, Dv] and the recurrent State [B, H_v, Dk, Dv],
/// which the kernel carries across the sequence. The two optional inputs are
/// named: a default (empty) TensorView is absent, not malformed, and
/// conv_weights come shaped [(H_q + H_k) * Dk + H_v * Dv, 1, K].

#include "nnops/ops/linear_attention.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"

#include <algorithm>

namespace nnops {

namespace backend::cpu {
Status linear_attention_cpu(const LinearAttentionAttributes& attrs, std::span<TensorView> outputs,
                            std::span<const TensorView> inputs, const ComputeContext& ctx);
}

#ifdef NNOPS_HAS_CUDA
namespace backend::cuda {
Status linear_attention_cuda(const LinearAttentionAttributes& attrs, std::span<TensorView> outputs,
                             std::span<const TensorView> inputs, const ComputeContext& ctx);
}
#endif

namespace {

constexpr size_t kSlots = 6;

template <class T>
size_t flatten(const LinearAttentionInputsT<T>& in, T* slots)
{
    slots[0] = in.query;
    slots[1] = in.key;
    slots[2] = in.value;
    slots[3] = in.gate;
    slots[4] = in.conv_weight;
    slots[5] = in.beta;
    size_t n = kSlots;
    while (n > 0 && detail::absent(slots[n - 1])) {
        --n;
    }
    return n;
}

} // anonymous namespace

Status linear_attention_output_desc(const LinearAttentionAttributes& attrs,
                                    const LinearAttentionInputsDesc& in, TensorDesc& out,
                                    TensorDesc& state)
{
    if (in.query.rank != 4) {
        return Status::invalid_argument;
    }
    const auto& q = in.query;
    const int64_t b = q.dims[0];
    const int64_t dk = q.dims[3];

    // V owns the value head count and width — the state's columns. Fall back to
    // the attribute-derived geometry when V's descriptor is unavailable.
    const bool has_v = in.value.rank == 4;
    const int64_t hv = has_v ? in.value.dims[1]
                             : (attrs.num_kv_heads > 0 ? attrs.num_kv_heads : attrs.num_heads);
    const int64_t dv = has_v ? in.value.dims[3] : attrs.head_dim;

    // The output keeps Q's batch, heads and sequence, at the value width.
    out = q;
    out.dims[3] = dv;
    state.rank = 4;
    state.dims = {b, hv, dk, dv};
    state.dtype = q.dtype;
    state.layout = q.layout;
    return Status::ok;
}

Status linear_attention_validate(const LinearAttentionAttributes& attrs,
                                 const LinearAttentionInputsDesc& in,
                                 const TensorDesc& out, const TensorDesc& state)
{
    TensorDesc slots[kSlots];
    const std::span<const TensorDesc> inputs(slots, flatten(in, slots));
    const TensorDesc out_arr[] = {out, state};
    const std::span<const TensorDesc> outputs(out_arr, 2);

    // Q, K, V, Gate [, conv_weights [, beta]]
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 4, 6, 2));

    const DataType dt = inputs[0].dtype;
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(dt)) {
        return Status::unsupported;
    }
    for (size_t i = 1; i < 4; ++i) {
        if (inputs[i].dtype != dt) {
            return Status::invalid_argument;
        }
    }
    if (outputs[0].dtype != dt || outputs[1].dtype != dt) {
        return Status::invalid_argument;
    }

    if (inputs[0].rank != 4) {
        return Status::invalid_argument;
    }
    const int64_t b = inputs[0].dims[0];
    const int64_t hq = inputs[0].dims[1];
    const int64_t s = inputs[0].dims[2];
    const int64_t dk = inputs[0].dims[3];
    const int64_t hk = attrs.num_kv_heads > 0 ? attrs.num_kv_heads : hq;
    if (hq <= 0 || hk <= 0) {
        return Status::invalid_argument;
    }

    // K carries the key heads at the state's row width.
    {
        const auto& t = inputs[1];
        if (t.rank != 4 || t.dims[0] != b || t.dims[1] != hk || t.dims[2] != s || t.dims[3] != dk) {
            return Status::invalid_argument;
        }
    }

    // V carries its own head count and width; the value head owns the state, so
    // those are the state's and the output's columns.
    const auto& v = inputs[2];
    if (v.rank != 4 || v.dims[0] != b || v.dims[2] != s) {
        return Status::invalid_argument;
    }
    const int64_t hv = v.dims[1];
    const int64_t dv = v.dims[3];
    if (hv <= 0 || dv <= 0 || hv % hk != 0) {
        return Status::invalid_argument;
    }
    // The query heads are indexed by the value head, so they must be a multiple
    // of H_v; the key-head-to-value-head repeat is the caller's.
    if (hq % hv != 0) {
        return Status::invalid_argument;
    }

    // Gate decays one state row per key channel, so it is per value head and
    // Dk wide; a gate whose last dimension is 1 is a single decay per token
    // broadcast over all Dk rows (Qwen3.5 / GDN). Beta is one scalar per value
    // head and token.
    {
        const auto& g = inputs[3];
        if (g.rank != 4 || g.dims[0] != b || g.dims[1] != hv || g.dims[2] != s ||
            (g.dims[3] != dk && g.dims[3] != 1)) {
            return Status::invalid_argument;
        }
    }
    if (outputs[0].rank != 4 || outputs[0].dims[0] != b || outputs[0].dims[1] != hq ||
        outputs[0].dims[2] != s || outputs[0].dims[3] != dv) {
        return Status::invalid_argument;
    }
    if (outputs[1].rank != 4 || outputs[1].dims[0] != b || outputs[1].dims[1] != hv ||
        outputs[1].dims[2] != dk || outputs[1].dims[3] != dv) {
        return Status::invalid_argument;
    }

    if (inputs.size() > 4 && inputs[4].rank != 0) { // [(H_q + H_k)*Dk + H_v*Dv, 1, K]
        const auto& w = inputs[4];
        if (w.dtype != dt || w.rank != 3 || w.dims[0] != (hq + hk) * dk + hv * dv ||
            w.dims[1] != 1 || w.dims[2] != attrs.conv_kernel_size) {
            return Status::invalid_argument;
        }
    }
    if (inputs.size() > 5 && inputs[5].rank != 0) { // beta: [B, H_v, S]
        const auto& beta = inputs[5];
        if (beta.dtype != dt || beta.rank != 3 || beta.dims[0] != b || beta.dims[1] != hv ||
            beta.dims[2] != s) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

Status linear_attention(const LinearAttentionAttributes& attrs, TensorView& out,
                        TensorView& state, const LinearAttentionInputs& inputs,
                        const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, flatten(inputs, slots));
    TensorView outs[] = {out, state};

    if (out.is_empty() || state.is_empty()) {
        return Status::invalid_argument;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (in[i].is_empty()) {
            return Status::invalid_argument;
        }
    }
    // The optional tail may be an empty view, so the bf16 gate is applied per
    // present view instead of through check_views().
    const bool bf16_ok = detail::backend_has_bf16(ctx.backend);
    if (!bf16_ok && out.data_type() == DataType::bf16) {
        return Status::unsupported;
    }
    for (const auto& v : in) {
        if (!v.is_empty() && !bf16_ok && v.data_type() == DataType::bf16) {
            return Status::unsupported;
        }
    }

    NNOPS_TRY(linear_attention_validate(attrs, linear_attention_descs(inputs), out.desc(),
                                        state.desc()));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::linear_attention_cpu(attrs, outs, in, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::linear_attention_cuda(attrs, outs, in, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
