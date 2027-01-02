#pragma once
/// @file multi_latent_attention.hpp
/// @brief Multi-head Latent Attention (DeepSeek-V2/V3), absorbed form.
///
/// MLA compresses K and V into one latent row per token, `[c_KV | k_pe]`:
/// `c_KV` has kv_lora_rank channels and `k_pe` has qk_rope_head_dim. In the
/// absorbed form the talker matrices are folded into the projections, so the
/// query is already `[q_nope·W_UK | q_pe]` — the same width as the latent row —
/// and the value is the leading `v_head_dim` channels of that same row
/// (defaulting to kv_lora_rank). The operator therefore takes two inputs, not
/// three, and never materializes a
/// per-head K or V:
///
///   scores = Q·KVᵀ·scale (+ mask);  output = softmax(scores, -1)·KV[:, :v_head_dim]
///
/// Inputs (the layout onnxruntime's latent PagedAttention reads):
///   query  [B, Sq, H·Dkv]     or [B, H,    Sq, Dkv]
///   key    [B, Sk, H_kv·Dkv]  or [B, H_kv, Sk, Dkv]
///   attention_bias  optional additive mask, flat [Sq, Sk] shared by every
///       batch and head, or a per-head bias [B, H, Sq, Sk] (Sk is the total
///       key run: Sk_new + Sk_past when past_key is present).
/// with Dkv = kv_lora_rank + qk_rope_head_dim, H_kv = kv_num_heads (1 for the
/// DeepSeek models — one latent head shared by every query head).
///
/// Output: [B, Sq, H·v_head_dim] or [B, H, Sq, v_head_dim], v_head_dim
/// defaulting to kv_lora_rank. The per-head output projection (W_UV) stays
/// outside the operator: this returns attention over the latent, so the caller
/// applies the absorbed value side exactly as it applied the absorbed query
/// side.
///
/// `absorbed = false` is the un-absorbed form (MiniCPM3, and DeepSeek's own
/// per-layer spelling when the caller keeps the up-projections): the talkers
/// are not folded in, so Q and K are the full per-head width
/// Dqk = qk_nope_head_dim + qk_rope_head_dim and V is a third tensor of
/// v_head_dim. The inputs then match attention()'s:
///   query [B, Sq, H·Dqk]   or [B, H,    Sq, Dqk]
///   key   [B, Sk, H_kv·Dqk] or [B, H_kv, Sk, Dqk]
///   value [B, Sk, H_kv·vd]  or [B, H_kv, Sk, vd]
///   attention_bias, past_key / past_value, seqlens_k, position_ids,
///   cu_seqlens_q / cu_seqlens_k — all optional, see below.
/// `kv_lora_rank` sets the latent width (with `qk_rope_head_dim`) in the
/// absorbed form; in the un-absorbed form it only supplies the default
/// v_head_dim. The given widths are checked against the tensor shapes rather
/// than inferred from them.
///
/// `scale` is *not* inferred from the latent width: MLA keeps the non-absorbed
/// scale, 1/sqrt(qk_nope_head_dim + qk_rope_head_dim), so the default here uses
/// those two attributes. DeepSeek-V2 is 1/sqrt(128 + 64).
///
/// `causal` (default true) uses j <= q0 + i for query row i, q0 being
/// position_offset or, by default, Sk - Sq (bottom-right): a single-token
/// decode against a cache passes the whole cached run as KV.
///
/// Chunked input: `past_key` is an optional past KV — the same layout, with
/// Sk_past latent rows. The operator reads [past | new] by streaming each
/// segment in place, so latents gathered out of a paged cache need no per-step
/// concatenation, and the mask stays [Sq, Sk_past + Sk_new]. The past is
/// read-only.
///
/// `position_offset` is the absolute position of query row 0; set it when the
/// chunk is not the tail of the run.
///
/// `seqlens_k` is an optional int32 [B], with the same meaning as
/// causal_attention's: the last valid key index of batch b, so the run is
/// the prefix [0, seqlens_k[b] + 1) — right padding is truncated and batches
/// may sit at different positions. Causal masking then takes the per-batch
/// bottom-right q0 = (seqlens_k[b] + 1) - Sq.
///
/// `position_ids` is the optional int64 [B]: the absolute position of batch b's
/// first query row, rows consecutive. It overrides both the bottom-right
/// default and the scalar `position_offset`, and is the same input RoPE and
/// causal_attention read.
///
/// `cu_seqlens_q` / `cu_seqlens_k` are the optional int32 [segments + 1] prefix
/// offsets of a packed varlen batch; see attention(). Exclusive with the mask,
/// a past segment, seqlens_k, position_ids and position_offset.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct MultiLatentAttentionAttributes {
    /// Absorbed form: two inputs, value read from the latent row's prefix.
    /// false selects the un-absorbed three-input form; see the file header.
    bool absorbed = true;

    /// Query heads (H). DeepSeek-V2: 128.
    int64_t num_heads = 16;

    /// Latent heads (H_kv); H % H_kv == 0. DeepSeek-V2: 1.
    int64_t kv_num_heads = 1;

    /// Compressed KV width, and the default value width. DeepSeek-V2: 512.
    int64_t kv_lora_rank = 512;

    /// Decoupled RoPE width carried alongside the latent. DeepSeek-V2: 64.
    int64_t qk_rope_head_dim = 64;

    /// Pre-absorption query/key width; used only for the default scale, since
    /// the absorbed query no longer has it. DeepSeek-V2: 128.
    int64_t qk_nope_head_dim = 128;

    /// Value width; 0 means kv_lora_rank. Must be <= kv_lora_rank and the
    /// latent row's width.
    int64_t v_head_dim = 0;

    /// Attention scale; 0 means 1/sqrt(qk_nope_head_dim + qk_rope_head_dim).
    float scale = 0.0f;

    /// Causal mask: j <= q0 + i, with q0 = position_offset or Sk - Sq.
    bool causal = true;

    /// Absolute position of query row 0; negative means bottom-right. Only
    /// consulted when causal. With a past segment, the chunked-prefill value is
    /// the past length.
    int64_t position_offset = -1;
};

/// The inputs, named. Only the slots the form selects are read; the rest stay
/// default (empty) views. multi_latent_attention() flattens these back to the
/// positional list the kernel takes:
///   absorbed      query, key, [attention_bias], [past_key], [seqlens_k],
///                 [position_ids], [cu_seqlens_q], [cu_seqlens_k]
///   non-absorbed  query, key, value, [attention_bias], [past_key],
///                 [past_value], [seqlens_k], [position_ids],
///                 [cu_seqlens_q], [cu_seqlens_k]
template <class T>
struct MultiLatentAttentionInputsT {
    T query;
    T key;            ///< the packed latent KV row (absorbed) or K
    T value;          ///< non-absorbed only
    T attention_bias;
    T past_key;
    T past_value;     ///< non-absorbed only
    T seqlens_k;
    T position_ids;
    T cu_seqlens_q;
    T cu_seqlens_k;
};

/// The views the operator reads, and the descriptors its shape query reads:
/// one definition, so the two cannot drift apart.
using MultiLatentAttentionInputs = MultiLatentAttentionInputsT<TensorView>;
using MultiLatentAttentionInputsDesc = MultiLatentAttentionInputsT<TensorDesc>;

/// The same slots as descriptors, for the shape queries.
inline MultiLatentAttentionInputsDesc multi_latent_attention_descs(const MultiLatentAttentionInputs& in)
{
    return {in.query.desc(), in.key.desc(), in.value.desc(), in.attention_bias.desc(), in.past_key.desc(), in.past_value.desc(), in.seqlens_k.desc(), in.position_ids.desc(), in.cu_seqlens_q.desc(), in.cu_seqlens_k.desc()};
}

/// ---- functional API -------------------------------------------------------

/// Output descriptor: Q's shape with the last dim swapped from H·Dkv to
/// H·v_head_dim (rank 3) or v_head_dim (rank 4).
Status multi_latent_attention_output_desc(const MultiLatentAttentionAttributes& attrs,
                                          const MultiLatentAttentionInputsDesc& inputs,
                                          TensorDesc& out);

/// Execute.
Status multi_latent_attention(const MultiLatentAttentionAttributes& attrs,
                              TensorView& out, const MultiLatentAttentionInputs& inputs,
                              const ComputeContext& ctx = {});

}  // namespace nnops
