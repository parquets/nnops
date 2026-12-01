/// @file multi_latent_attention.cpp
/// @brief MultiLatentAttention dispatch.
///
/// Absorbed: Q and the packed latent KV [, mask], f32 or f16, dense rows,
/// merged [B, S, H*D] or explicit [B, H, S, D]. D = kv_lora_rank +
/// qk_rope_head_dim on both inputs; the value is the leading v_head_dim
/// channels of each latent row, so there is no third input. Non-absorbed
/// (absorbed = false) takes Q, K, V at the full key width and v_head_dim, with
/// attention()'s slot layout. Everything below the flatten is the shared CPU
/// attention core.

#include "nnops/ops/multi_latent_attention.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"

namespace nnops {

namespace {

int64_t kv_heads_of(const MultiLatentAttentionAttributes& attrs)
{
    return attrs.kv_num_heads > 0 ? attrs.kv_num_heads : attrs.num_heads;
}

int64_t value_dim_of(const MultiLatentAttentionAttributes& attrs)
{
    return attrs.v_head_dim > 0 ? attrs.v_head_dim : attrs.kv_lora_rank;
}

int64_t latent_dim_of(const MultiLatentAttentionAttributes& attrs)
{
    return attrs.kv_lora_rank + attrs.qk_rope_head_dim;
}

constexpr size_t kSlots = 10;

/// The named inputs back to the positional list the kernel reads, trailing
/// empty slots dropped.
template <class T>
Status flatten(const MultiLatentAttentionAttributes& attrs,
               const MultiLatentAttentionInputsT<T>& in, T* slots, size_t& n)
{
    if (attrs.absorbed && (!detail::absent(in.value) || !detail::absent(in.past_value))) {
        // The absorbed form has no V tensor: the value is the latent prefix.
        return Status::invalid_argument;
    }
    n = 0;
    slots[n++] = in.query;
    slots[n++] = in.key;
    if (!attrs.absorbed) {
        slots[n++] = in.value;
    }
    slots[n++] = in.attention_bias;
    slots[n++] = in.past_key;
    if (!attrs.absorbed) {
        slots[n++] = in.past_value;
    }
    slots[n++] = in.seqlens_k;
    slots[n++] = in.position_ids;
    slots[n++] = in.cu_seqlens_q;
    slots[n++] = in.cu_seqlens_k;
    while (n > 0 && detail::absent(slots[n - 1])) {
        --n;
    }
    return Status::ok;
}

} // anonymous namespace

namespace backend::cpu {
Status multi_latent_attention_cpu(const MultiLatentAttentionAttributes& attrs,
                                  TensorView& output, std::span<const TensorView> inputs,
                                  const ComputeContext& ctx);
} // namespace backend::cpu

#if defined(NNOPS_HAS_CUDA)
namespace backend::cuda {
Status multi_latent_attention_cuda(const MultiLatentAttentionAttributes& attrs,
                                   TensorView& output, std::span<const TensorView> inputs,
                                   const ComputeContext& ctx);
} // namespace backend::cuda
#endif

Status multi_latent_attention_output_desc(const MultiLatentAttentionAttributes& attrs,
                                          const MultiLatentAttentionInputsDesc& in,
                                          TensorDesc& out)
{
    if (in.query.rank < 3) {
        return Status::invalid_argument;
    }
    // Q's shape with the last dim swapped from H*Dkv to H*v_head_dim.
    out = in.query;
    const int64_t vd = value_dim_of(attrs);
    if (out.rank == 3) {
        out.dims[2] = attrs.num_heads * vd;
    } else {
        out.dims[3] = vd;
    }
    return Status::ok;
}

Status multi_latent_attention_validate(const MultiLatentAttentionAttributes& attrs,
                                       const MultiLatentAttentionInputsDesc& in,
                                       const TensorDesc& out_desc)
{
    TensorDesc slots[kSlots];
    size_t n = 0;
    NNOPS_TRY(flatten(attrs, in, slots, n));
    const std::span<const TensorDesc> inputs(slots, n);
    const TensorDesc out_arr[] = {out_desc};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    // Absorbed: Q, KV [, mask [, past KV [, seqlens_k [, position_ids
    // [, cu_q, cu_k]]]]]. Non-absorbed takes attention()'s slots: Q, K, V
    // [, mask [, past K, past V [, seqlens_k [, position_ids [, cu_q,
    // cu_k]]]]].
    const bool absorbed = attrs.absorbed;
    const size_t n_req = absorbed ? 2u : 3u;
    const size_t m_slot = absorbed ? 2u : 3u;
    const size_t p_slot = absorbed ? 3u : 4u;
    const size_t s_slot = absorbed ? 4u : 6u;
    const size_t pos_slot = s_slot + 1;
    const size_t cq_slot = pos_slot + 1;
    const size_t ck_slot = pos_slot + 2;

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), n_req, ck_slot + 1, 1));
    if (!is_layout_supported(inputs[0].layout, LayoutSupport::Any)) {
        return Status::unsupported;
    }

    const DataType dt = inputs[0].dtype;
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(dt)) {
        return Status::unsupported;
    }
    for (size_t i = 1; i < n_req; ++i) {
        if (inputs[i].dtype != dt) {
            return Status::invalid_argument;
        }
    }
    if (outputs[0].dtype != dt) {
        return Status::invalid_argument;
    }
    for (size_t i = n_req; i < inputs.size(); ++i) {
        // seqlens_k and the two cu vectors are int32 metadata, not activations.
        if (i >= s_slot || inputs[i].rank == 0) {
            continue;
        }
        if (inputs[i].dtype != dt) {
            return Status::invalid_argument;
        }
    }

    const auto& q = inputs[0];
    const auto& kv = inputs[1];
    if (q.rank != 3 && q.rank != 4) {
        return Status::invalid_argument;
    }
    if (kv.rank != q.rank) {
        return Status::invalid_argument;
    }
    const bool has_seqlens = inputs.size() > s_slot && inputs[s_slot].rank != 0;
    if (has_seqlens) {
        const auto& s = inputs[s_slot];
        if (s.dtype != DataType::s32 || s.rank != 1 || s.dims[0] != q.dims[0]) {
            return Status::invalid_argument;
        }
    }
    // The per-batch first-query-row positions, the same int64 [B] input
    // causal_attention and RoPE take.
    const bool has_pos = inputs.size() > pos_slot && inputs[pos_slot].rank != 0;
    if (has_pos) {
        const auto& p = inputs[pos_slot];
        if (p.dtype != DataType::s64 || p.rank != 1 || p.dims[0] != q.dims[0]) {
            return Status::invalid_argument;
        }
    }

    const int64_t h = attrs.num_heads;
    const int64_t hkv = kv_heads_of(attrs);
    const int64_t vd = value_dim_of(attrs);
    const int64_t dqk = attrs.qk_nope_head_dim + attrs.qk_rope_head_dim;
    if (h <= 0 || hkv <= 0 || h % hkv != 0) {
        return Status::invalid_argument;
    }
    if (attrs.qk_nope_head_dim <= 0 || attrs.qk_rope_head_dim <= 0) {
        return Status::invalid_argument;
    }
    if (vd <= 0) {
        return Status::invalid_argument;
    }
    if (absorbed) {
        if (attrs.kv_lora_rank <= 0 || vd > attrs.kv_lora_rank) {
            return Status::invalid_argument;
        }
    }

    // The key row's per-head width: the latent in the absorbed form, the full
    // query/key width otherwise.
    const int64_t dk = absorbed ? latent_dim_of(attrs) : dqk;

    int64_t sq, sk;
    if (q.rank == 3) {
        sq = q.dims[1];
        sk = kv.dims[1];
        if (q.dims[2] != h * dk) {
            return Status::invalid_argument;
        }
        if (kv.dims[0] != q.dims[0] || kv.dims[2] != hkv * dk) {
            return Status::invalid_argument;
        }
    } else {
        sq = q.dims[2];
        sk = kv.dims[2];
        if (q.dims[1] != h || q.dims[3] != dk) {
            return Status::invalid_argument;
        }
        if (kv.dims[0] != q.dims[0] || kv.dims[1] != hkv || kv.dims[3] != dk) {
            return Status::invalid_argument;
        }
    }
    if (sq <= 0 || sk <= 0) {
        return Status::invalid_argument;
    }

    // Non-absorbed: V is its own tensor, vd wide per kv head.
    if (!absorbed) {
        const auto& v = inputs[2];
        if (v.rank != q.rank) {
            return Status::invalid_argument;
        }
        if (q.rank == 3) {
            if (v.dims[0] != q.dims[0] || v.dims[1] != sk || v.dims[2] != hkv * vd) {
                return Status::invalid_argument;
            }
        } else {
            if (v.dims[0] != q.dims[0] || v.dims[1] != hkv || v.dims[2] != sk || v.dims[3] != vd) {
                return Status::invalid_argument;
            }
        }
    }

    // The output keeps Q's batch/heads and the value width.
    const auto& out = outputs[0];
    if (out.rank != q.rank) {
        return Status::invalid_argument;
    }
    if (q.rank == 3) {
        if (out.dims[0] != q.dims[0] || out.dims[1] != sq || out.dims[2] != h * vd) {
            return Status::invalid_argument;
        }
    } else {
        if (out.dims[0] != q.dims[0] || out.dims[1] != h || out.dims[2] != sq ||
            out.dims[3] != vd) {
            return Status::invalid_argument;
        }
    }

    // Optional past segment(s): the same layout as K/V, with Sk_past rows.
    // Both or neither in the non-absorbed form.
    const int64_t seq_dim = (q.rank == 3) ? 1 : 2;
    const bool has_past_k = inputs.size() > p_slot && inputs[p_slot].rank != 0;
    if (!absorbed) {
        const bool has_past_v = inputs.size() > p_slot + 1 && inputs[p_slot + 1].rank != 0;
        if (has_past_k != has_past_v) {
            return Status::invalid_argument;
        }
    }
    int64_t sk_past = 0;
    if (has_past_k) {
        const auto& pk = inputs[p_slot];
        if (pk.rank != kv.rank) {
            return Status::invalid_argument;
        }
        for (int64_t i = 0; i < pk.rank; ++i) {
            if (i != seq_dim && pk.dims[i] != kv.dims[i]) {
                return Status::invalid_argument;
            }
        }
        sk_past = pk.dims[seq_dim];
        if (sk_past <= 0) {
            return Status::invalid_argument;
        }
        if (!absorbed) {
            const auto& pv = inputs[p_slot + 1];
            const auto& v = inputs[2];
            if (pv.rank != v.rank) {
                return Status::invalid_argument;
            }
            for (int64_t i = 0; i < pv.rank; ++i) {
                if (i == seq_dim) {
                    continue;
                }
                if (pv.dims[i] != v.dims[i]) {
                    return Status::invalid_argument;
                }
            }
            if (pv.dims[seq_dim] != sk_past) {
                return Status::invalid_argument;
            }
        }
    }

    const int64_t sk_all = sk + sk_past;
    if (inputs.size() > m_slot && inputs[m_slot].rank != 0) {
        const auto& m = inputs[m_slot];
        // Rank 2 is the flat [Sq, Sk] every head shares; rank 4 is a per-head
        // additive bias [B, H, Sq, Sk].
        if (m.rank == 2) {
            if (m.dims[0] != sq || m.dims[1] != sk_all) {
                return Status::invalid_argument;
            }
        } else if (m.rank == 4) {
            if (m.dims[0] != q.dims[0] || m.dims[1] != h || m.dims[2] != sq ||
                m.dims[3] != sk_all) {
                return Status::invalid_argument;
            }
        } else {
            return Status::invalid_argument;
        }
    }

    // Varlen: int32 [segments + 1] prefix offsets of a packed batch. Exclusive
    // with the mask, a past segment, seqlens_k and a global position_offset.
    const bool has_cu_q = inputs.size() > cq_slot && inputs[cq_slot].rank != 0;
    const bool has_cu_k = inputs.size() > ck_slot && inputs[ck_slot].rank != 0;
    if (has_cu_q != has_cu_k) {
        return Status::invalid_argument;
    }
    if (has_cu_q) {
        const auto& cq = inputs[cq_slot];
        const auto& ck = inputs[ck_slot];
        if (cq.dtype != DataType::s32 || ck.dtype != DataType::s32 || cq.rank != 1 ||
            ck.rank != 1 || cq.dims[0] != ck.dims[0] || cq.dims[0] < 2) {
            return Status::invalid_argument;
        }
        if (q.rank != 3 || q.dims[0] != 1) {
            return Status::invalid_argument;
        }
        if (has_past_k || has_seqlens || has_pos || attrs.position_offset >= 0) {
            return Status::invalid_argument;
        }
        if (inputs.size() > m_slot && inputs[m_slot].rank != 0) {
            return Status::invalid_argument;
        }
    }

    // Every query row must sit inside the run it attends to.
    if (attrs.causal && attrs.position_offset >= 0 && attrs.position_offset + sq > sk_all) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status multi_latent_attention(const MultiLatentAttentionAttributes& attrs, TensorView& out,
                              const MultiLatentAttentionInputs& inputs,
                              const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    size_t n = 0;
    NNOPS_TRY(flatten(attrs, inputs, slots, n));
    const std::span<const TensorView> in(slots, n);

    TensorView outs[] = {out};
    if (out.is_empty() || in[0].is_empty() || in[1].is_empty()) {
        return Status::invalid_argument;
    }
    // Optional slots may be empty anywhere in the span, so the bf16 gate is
    // applied per present view instead of through check_views().
    const bool bf16_ok = detail::backend_has_bf16(ctx.backend);
    if (!bf16_ok && out.data_type() == DataType::bf16) {
        return Status::unsupported;
    }
    for (const auto& v : in) {
        if (!v.is_empty() && !bf16_ok && v.data_type() == DataType::bf16) {
            return Status::unsupported;
        }
    }

    NNOPS_TRY(multi_latent_attention_validate(attrs, multi_latent_attention_descs(inputs),
                                              out.desc()));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::multi_latent_attention_cpu(attrs, out, in, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::multi_latent_attention_cuda(attrs, out, in, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
