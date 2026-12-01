/// @file attention.cpp
/// @brief Attention dispatch — one kernel, two contracts.
///
/// attention() and causal_attention() differ in which inputs they take and in
/// where the causal range comes from, not in how a head is computed: both
/// forward to the same backend entry with a flag saying which contract's slot
/// list the positional span follows. See include/nnops/ops/attention.hpp.

#include "nnops/ops/attention.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"

#include <cmath>

namespace nnops {

namespace {

int64_t kv_heads_of(const AttentionAttributes& attrs)
{
    return attrs.kv_num_heads > 0 ? attrs.kv_num_heads : attrs.num_heads;
}

// ---- explicit form (attention) ----
constexpr size_t kAttnBiasSlot = 3;
constexpr size_t kKpmSlot = 4;
constexpr size_t kSinkSlot = 5;
constexpr size_t kCuQSlot = 6;
constexpr size_t kCuKSlot = 7;
constexpr size_t kGateSlot = 8;
// ---- cache form (causal_attention) ----
constexpr size_t kSeqlensSlot = 3;
constexpr size_t kPosIdsSlot = 4;
constexpr size_t kKScaleSlot = 5;
constexpr size_t kVScaleSlot = 6;
constexpr size_t kSinkSlotCached = 7;
constexpr size_t kGateSlotCached = 8;
constexpr size_t kMaxInputs = 9;

bool present(const std::span<const TensorDesc> inputs, size_t slot)
{
    return inputs.size() > slot && inputs[slot].rank != 0;
}

/// The geometry both contracts share: query head count, scale, layout, gate.
Status check_common(const AttentionAttributes& attrs, std::span<const TensorDesc> outputs)
{
    if (attrs.output_gate != EpilogueActivateType::None &&
        !is_gate_activation(attrs.output_gate)) {
        return Status::unsupported;
    }
    if (outputs.size() != 1) {
        return Status::invalid_argument;
    }
    const int64_t h = attrs.num_heads;
    const int64_t hkv = kv_heads_of(attrs);
    if (h <= 0 || hkv <= 0 || h % hkv != 0) {
        return Status::invalid_argument;
    }
    if (attrs.head_layout != AttentionHeadLayout::Auto &&
        attrs.head_layout != AttentionHeadLayout::BSHD) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

/// Q's per-head width and sequence length, from the merged (rank 3) or the
/// per-head (rank 4) form. Writes the head axis position too.
Status query_geometry(const AttentionAttributes& attrs, const TensorDesc& q, int64_t& d,
                      int64_t& sq, int64_t& q_head)
{
    const bool bshd = attrs.head_layout == AttentionHeadLayout::BSHD;
    if (q.rank != 3 && q.rank != 4) {
        return Status::invalid_argument;
    }
    const int64_t h = attrs.num_heads;
    if (q.rank == 3) {
        if (q.dims[2] <= 0 || q.dims[2] % h != 0) {
            return Status::invalid_argument;
        }
        d = q.dims[2] / h;
        sq = q.dims[1];
        q_head = 2;
    } else {
        d = q.dims[3];
        q_head = bshd ? 2 : 1;
        if (d <= 0 || q.dims[static_cast<size_t>(q_head)] != h) {
            return Status::invalid_argument;
        }
        sq = q.dims[bshd ? 1 : 2];
    }
    return (d > 0 && sq > 0) ? Status::ok : Status::invalid_argument;
}

Status check_output_gate(const AttentionAttributes& attrs, std::span<const TensorDesc> inputs,
                         size_t gate_slot, const TensorDesc& q)
{
    const bool has_gate = present(inputs, gate_slot);
    if (attrs.output_gate != EpilogueActivateType::None) {
        if (!has_gate) {
            return Status::invalid_argument;
        }
        const auto& g = inputs[gate_slot];
        if (g.dtype != q.dtype || g.rank != q.rank || g.dims != q.dims) {
            return Status::invalid_argument;
        }
        return Status::ok;
    }
    return has_gate ? Status::invalid_argument : Status::ok;
}

Status check_head_sink(std::span<const TensorDesc> inputs, size_t slot, const TensorDesc& q,
                       const AttentionAttributes& attrs)
{
    if (!present(inputs, slot)) {
        return Status::ok;
    }
    const auto& sink = inputs[slot];
    if (sink.dtype != q.dtype || sink.rank != 1 || sink.dims[0] != attrs.num_heads) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

} // anonymous namespace

namespace backend::cpu {
Status attention_op_cpu(const AttentionAttributes& attrs, bool causal,
                        std::span<TensorView> outputs, std::span<const TensorView> inputs,
                        const ComputeContext& ctx);
} // namespace backend::cpu

#if defined(NNOPS_HAS_CUDA)
namespace backend::cuda {
Status attention_op_cuda(const AttentionAttributes& attrs, bool causal,
                         std::span<TensorView> outputs, std::span<const TensorView> inputs,
                         const ComputeContext& ctx);
} // namespace backend::cuda
#endif

Status attention_output_desc(std::span<const TensorDesc> inputs, TensorDesc& out)
{
    if (inputs.empty() || inputs[0].rank < 1) {
        return Status::invalid_argument;
    }
    out = inputs[0];
    return Status::ok;
}

Status attention_validate(const AttentionAttributes& attrs,
                          std::span<const TensorDesc> inputs,
                          std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 3, kMaxInputs, 1));
    NNOPS_TRY(check_common(attrs, outputs));
    if (!is_layout_supported(inputs[0].layout, LayoutSupport::Any)) {
        return Status::unsupported;
    }

    const DataType dt = inputs[0].dtype;
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(dt)) {
        return Status::unsupported;
    }
    const DataType kdt = inputs[1].dtype;
    if (kdt != dt || inputs[2].dtype != dt) {
        return Status::invalid_argument;
    }
    if (outputs[0].dtype != dt) {
        return Status::invalid_argument;
    }

    int64_t d = 0, sq = 0, q_head = 0;
    NNOPS_TRY(query_geometry(attrs, inputs[0], d, sq, q_head));
    const int64_t hkv = kv_heads_of(attrs);
    const auto& q = inputs[0];
    const auto& k = inputs[1];
    const auto& v = inputs[2];

    // Explicit K/V in Q's layout; the key run may differ from the query.
    if (k.rank != q.rank || v.rank != q.rank) {
        return Status::invalid_argument;
    }
    const int64_t q_seq = (q.rank == 3) ? 1 : (q_head == 2 ? 1 : 2);
    int64_t sk = 0;
    if (q.rank == 3) {
        if (k.dims[0] != q.dims[0] || k.dims[2] != hkv * d) {
            return Status::invalid_argument;
        }
        if (v.dims[0] != q.dims[0] || v.dims[1] != k.dims[1] || v.dims[2] != hkv * d) {
            return Status::invalid_argument;
        }
        sk = k.dims[1];
    } else {
        sk = k.dims[static_cast<size_t>(q_seq)];
        if (k.dims[0] != q.dims[0] || k.dims[static_cast<size_t>(q_head)] != hkv ||
            k.dims[3] != d) {
            return Status::invalid_argument;
        }
        if (v.dims[0] != q.dims[0] || v.dims[static_cast<size_t>(q_head)] != hkv ||
            v.dims[static_cast<size_t>(q_seq)] != sk || v.dims[3] != d) {
            return Status::invalid_argument;
        }
    }
    if (sk <= 0) {
        return Status::invalid_argument;
    }

    // attention_bias: rank 2 [Sq, Sk] or rank 4 [B|1, H|1, Sq, Sk].
    if (present(inputs, kAttnBiasSlot)) {
        const auto& m = inputs[kAttnBiasSlot];
        if (m.dtype != dt) {
            return Status::invalid_argument;
        }
        if (m.rank == 2) {
            if (m.dims[0] != sq || m.dims[1] != sk) {
                return Status::invalid_argument;
            }
        } else if (m.rank == 4) {
            const bool b_ok = m.dims[0] == q.dims[0] || m.dims[0] == 1;
            const bool h_ok = m.dims[1] == attrs.num_heads || m.dims[1] == 1;
            if (!b_ok || !h_ok || m.dims[2] != sq || m.dims[3] != sk) {
                return Status::invalid_argument;
            }
        } else {
            return Status::invalid_argument;
        }
    }
    // key_padding_mask: [B] lengths, [B, Sk] or [B, Sq, Sk] keep-mask.
    if (present(inputs, kKpmSlot)) {
        const auto& m = inputs[kKpmSlot];
        if (m.dtype != DataType::s32) {
            return Status::invalid_argument;
        }
        if (m.rank == 1) {
            if (m.dims[0] != q.dims[0]) {
                return Status::invalid_argument;
            }
        } else if (m.rank == 2) {
            if (m.dims[0] != q.dims[0] || m.dims[1] != sk) {
                return Status::invalid_argument;
            }
        } else if (m.rank == 3) {
            if (m.dims[0] != q.dims[0] || m.dims[1] != sq || m.dims[2] != sk) {
                return Status::invalid_argument;
            }
        } else {
            return Status::invalid_argument;
        }
    }
    // Packed documents: the two cu vectors arrive together, are int32
    // [segments + 1], and rule out a shared mask and a mask bias.
    const bool has_cu_q = present(inputs, kCuQSlot);
    const bool has_cu_k = present(inputs, kCuKSlot);
    if (has_cu_q != has_cu_k) {
        return Status::invalid_argument;
    }
    if (has_cu_q) {
        const auto& cq = inputs[kCuQSlot];
        const auto& ck = inputs[kCuKSlot];
        if (cq.dtype != DataType::s32 || ck.dtype != DataType::s32 || cq.rank != 1 ||
            ck.rank != 1 || cq.dims[0] != ck.dims[0] || cq.dims[0] < 2) {
            return Status::invalid_argument;
        }
        if (q.rank != 3 || q.dims[0] != 1) {
            return Status::invalid_argument;
        }
        if (present(inputs, kKpmSlot) || present(inputs, kAttnBiasSlot)) {
            return Status::invalid_argument;
        }
    }

    NNOPS_TRY(check_head_sink(inputs, kSinkSlot, q, attrs));
    return check_output_gate(attrs, inputs, kGateSlot, q);
}

Status causal_attention_validate(const AttentionAttributes& attrs,
                                 std::span<const TensorDesc> inputs,
                                 std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 3, kMaxInputs, 1));
    NNOPS_TRY(check_common(attrs, outputs));
    if (!is_layout_supported(inputs[0].layout, LayoutSupport::Any)) {
        return Status::unsupported;
    }
    if (!(attrs.softcap >= 0.0f) || !std::isfinite(attrs.softcap) ||
        attrs.local_window_size < -1 || attrs.sink_tokens < 0) {
        return Status::invalid_argument;
    }

    const DataType dt = inputs[0].dtype;
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(dt)) {
        return Status::unsupported;
    }
    // The cache is the query's dtype or a symmetric int8 one; K and V share it.
    const DataType kdt = inputs[1].dtype;
    if ((kdt != dt && kdt != DataType::s8) || inputs[2].dtype != kdt) {
        return Status::invalid_argument;
    }
    if (outputs[0].dtype != dt) {
        return Status::invalid_argument;
    }

    int64_t d = 0, sq = 0, q_head = 0;
    NNOPS_TRY(query_geometry(attrs, inputs[0], d, sq, q_head));
    const int64_t hkv = kv_heads_of(attrs);
    const auto& q = inputs[0];
    const auto& k = inputs[1];
    const auto& v = inputs[2];

    // k / v are [B, H_kv, Skv, D] BNSH, contiguous, written by the caller.
    if (k.rank != 4 || v.rank != 4) {
        return Status::invalid_argument;
    }
    if (k.dims[0] != q.dims[0] || k.dims[1] != hkv || k.dims[3] != d || k.dims[2] <= 0) {
        return Status::invalid_argument;
    }
    if (v.dims != k.dims) {
        return Status::invalid_argument;
    }
    if (sq > k.dims[2]) {
        return Status::invalid_argument;
    }
    // int32 metadata: the per-batch run lengths.
    if (present(inputs, kSeqlensSlot)) {
        const auto& s = inputs[kSeqlensSlot];
        if (s.dtype != DataType::s32 || s.rank != 1 || s.dims[0] != q.dims[0]) {
            return Status::invalid_argument;
        }
    }
    // int64 metadata: the per-batch first-query-row positions.
    if (present(inputs, kPosIdsSlot)) {
        const auto& p = inputs[kPosIdsSlot];
        if (p.dtype != DataType::s64 || p.rank != 1 || p.dims[0] != q.dims[0]) {
            return Status::invalid_argument;
        }
    }
    // The dequantization scales are present exactly for an int8 cache, and
    // are either one value per tensor or one per (batch, kv head, row).
    const bool q8 = kdt == DataType::s8;
    for (const size_t s : {kKScaleSlot, kVScaleSlot}) {
        const bool has = present(inputs, s);
        if (has != q8) {
            return Status::invalid_argument;
        }
        if (has) {
            const auto& sc = inputs[s];
            const bool per_tensor = sc.dtype == DataType::f32 && sc.numel() == 1;
            const bool per_token = sc.dtype == DataType::f32 && sc.rank == 3 &&
                                   sc.dims[0] == q.dims[0] && sc.dims[1] == hkv &&
                                   sc.dims[2] == k.dims[2];
            if (!per_tensor && !per_token) {
                return Status::invalid_argument;
            }
        }
    }

    NNOPS_TRY(check_head_sink(inputs, kSinkSlotCached, q, attrs));
    return check_output_gate(attrs, inputs, kGateSlotCached, q);
}

namespace {

/// The shared front half of both compute entries: the mandatory views must hold
/// data, the optional ones may be empty anywhere in the span, so the bf16 gate
/// is applied per present view instead of through check_views().
Status check_call(Backend be, const AttentionAttributes& attrs, bool causal,
                  std::span<TensorView> outputs, std::span<const TensorView> inputs)
{
    if (outputs.size() != 1 || outputs[0].is_empty()) {
        return Status::invalid_argument;
    }
    if (inputs.size() < 3) {
        return Status::invalid_argument;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (inputs[i].is_empty()) {
            return Status::invalid_argument;
        }
    }
    const bool bf16_ok = detail::backend_has_bf16(be);
    if (!bf16_ok && outputs[0].data_type() == DataType::bf16) {
        return Status::unsupported;
    }
    for (const auto& v : inputs) {
        if (!v.is_empty() && !bf16_ok && v.data_type() == DataType::bf16) {
            return Status::unsupported;
        }
    }

    detail::SmallVector<TensorDesc, kMaxInputs> in_d;
    for (const auto& v : inputs) {
        in_d.push_back(v.desc());
    }
    const TensorDesc out_d = outputs[0].desc();
    return causal
               ? causal_attention_validate(
                     attrs, std::span<const TensorDesc>(in_d.data(), in_d.size()),
                     std::span<const TensorDesc>(&out_d, 1))
               : attention_validate(attrs,
                                    std::span<const TensorDesc>(in_d.data(), in_d.size()),
                                    std::span<const TensorDesc>(&out_d, 1));
}

Status dispatch(const AttentionAttributes& attrs, bool causal, TensorView& out,
                std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    TensorView outs[] = {out};
    NNOPS_TRY(check_call(ctx.backend, attrs, causal, outs, inputs));
    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::attention_op_cpu(attrs, causal, outs, inputs, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::attention_op_cuda(attrs, causal, outs, inputs, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

/// Drop the trailing empty slots so the positional span ends at the last input
/// the caller actually supplied; interior empty slots stay in place.
size_t trim(std::span<const TensorView> slots)
{
    size_t n = slots.size();
    while (n > 0 && slots[n - 1].is_empty()) {
        --n;
    }
    return n;
}

} // anonymous namespace

Status attention(const AttentionAttributes& attrs, TensorView& out,
                 const AttentionInputs& in, const ComputeContext& ctx)
{
    const TensorView slots[kMaxInputs] = {in.query,
                                          in.key,
                                          in.value,
                                          in.attention_bias,
                                          in.key_padding_mask,
                                          in.head_sink,
                                          in.cu_seqlens_q,
                                          in.cu_seqlens_k,
                                          in.output_gate};
    return dispatch(attrs, /*causal=*/false, out,
                    std::span<const TensorView>(slots, trim(slots)), ctx);
}

Status causal_attention(const AttentionAttributes& attrs, TensorView& out,
                        const CausalAttentionInputs& in, const ComputeContext& ctx)
{
    const TensorView slots[kMaxInputs] = {in.query,
                                          in.k_cache,
                                          in.v_cache,
                                          in.kv_seqlens,
                                          in.position_ids,
                                          in.k_scale,
                                          in.v_scale,
                                          in.head_sink,
                                          in.output_gate};
    return dispatch(attrs, /*causal=*/true, out,
                    std::span<const TensorView>(slots, trim(slots)), ctx);
}

} // namespace nnops
