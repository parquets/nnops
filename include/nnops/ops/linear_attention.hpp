#pragma once
/// @file linear_attention.hpp
/// @brief LinearAttention operator — gated linear attention with a recurrent
///        state.
///
/// O(n) linear attention (Gated Delta Net / KDA) instead of O(n²) softmax: no
/// KV cache, one fixed [Dk, Dv] state per value head. The op is stateless — the
/// caller owns that state as `state`, initializes it once and reuses it each
/// step; the kernel reads the old state and overwrites it in place (with S == 1
/// this is incremental decoding).
///
/// Per (batch, value head) and token t:
///   1. gate_t[i] = exp(Gate[t, i]);  S[i][:] *= gate_t[i]   decay
///   2. r[j]      = sum_i S[i][j] * k_t[i]                   retrieve (decayed S)
///   3. d[j]      = beta_t * (v_t[j] - r[j])                 delta correction
///   4. S[i][j]  += k_t[i] * d[j]                            rank-1 update
///   5. o_t[j]    = scale * sum_i q_t[i] * S[i][j]           readout
/// Steps 1-4 are per value head, step 5 per query head: ORT's `update_rule =
/// "gated_delta"`. llama.cpp's ggml_gated_linear_attn omits the delta term.
///
/// The CPU kernel runs this two ways: the direct per-token loop, and from 64
/// tokens up the equivalent chunked (WY) form, which folds the decay into a
/// cumulative product over the chunk and pays it in two state passes instead of
/// three. Both compute this recurrence — they differ only in how the sum over a
/// chunk is associated, so results agree to f32 rounding and never bitwise.
///
/// The key row (i) is Dk wide — one decayed row of the state per key channel —
/// and the value row (j) is Dv wide. Dk == Dv and H_v == H_k is the plain Gated
/// Delta Net; a narrower value is Kimi-style (D_v != D_k), and more value heads
/// than key heads is Qwen3-Next (H_v = 2·H_k).
///
/// Inputs, named; the four required ones carry the sequence and the optional
/// two follow it:
///   query  [B,H_q,S,Dk]   key [B,H_k,S,Dk]   value [B,H_v,S,Dv]
///   gate   [B,H_v,S,Dk] log-space decay (a last dim of 1 broadcasts over Dk)
///   conv_weight  [C,1,K] optional
///   beta   [B,H_v,S] optional update rate, default 1.0
/// `{query,key,value,gate,beta}` does not ask for beta without a conv — beta
/// lands in the conv_weight slot; ask with `{query,key,value,gate,{},beta}` —
/// i.e. set `conv_weight` empty and `beta` populated.
///
/// H_k = num_kv_heads (or num_heads when 0); H_v and Dv come from V, and must
/// satisfy H_v % H_k == 0. Q is indexed by the value head and so must satisfy
/// H_q % H_v == 0 (one or more query heads reading one state). The state is per
/// value head because that is what the readout and the delta correction update;
/// a query head shared by several states would have several outputs and no place
/// to put them, so the caller repeats Q from the key heads — the same repeat the
/// conv blob needs (FLA's `repeat_interleave`).
///
/// C = (H_q + H_k) * Dk + H_v * Dv, with the conv channels packed Q | K | V and
/// one tap set each (depthwise), shared across the batch. Causal, zeros left of
/// t = 0: y[t] = sum_k conv_w[:,k] * x[t-(K-1)+k]. The conv runs iff
/// conv_weight is present, and its tap count must then equal conv_kernel_size
/// (the attribute only checks). The Q block is laid out over the *expanded*
/// query heads, so a blob produced before the key-head-to-value-head repeat must
/// replicate its Q taps.
///
/// Outputs: result [B,H_q,S,Dv], state [B,H_v,Dk,Dv] (read and overwritten).

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct LinearAttentionAttributes {
    /// Key-query width (Dk): the state's rows and the Gate width. The value
    /// width Dv comes from V, so Dv != Dk needs no other attribute.
    int64_t head_dim = 64;

    /// Query heads (H_q).
    int64_t num_heads = 8;

    /// Key heads (H_k) for GQA. 0 means num_heads (no grouping); otherwise
    /// each key head is shared by H_v / num_kv_heads value heads, and each
    /// value head by num_heads / H_v query heads.
    int64_t num_kv_heads = 0;

    /// Attention scale; 0 means 1/sqrt(Dk).
    float scale = 0.0f;

    /// Causal conv tap count, checked against conv_weight — it does not enable
    /// the conv. See the file header: the conv runs iff conv_weight is present.
    int64_t conv_kernel_size = 4;
};

/// The inputs, named. See the file header.
template <class T>
struct LinearAttentionInputsT {
    T query;
    T key;
    T value;
    T gate;
    T conv_weight;
    T beta;
};

/// The views the operator reads, and the descriptors its shape query reads:
/// one definition, so the two cannot drift apart.
using LinearAttentionInputs = LinearAttentionInputsT<TensorView>;
using LinearAttentionInputsDesc = LinearAttentionInputsT<TensorDesc>;

/// The same slots as descriptors, for the shape queries.
inline LinearAttentionInputsDesc linear_attention_descs(const LinearAttentionInputs& in)
{
    return {in.query.desc(), in.key.desc(), in.value.desc(), in.gate.desc(), in.conv_weight.desc(), in.beta.desc()};
}

/// ---- functional API -------------------------------------------------------

/// Output descriptors: the result keeps Q's batch, heads and sequence at the
/// value width, and the state is [B, H_v, Dk, Dv].
Status linear_attention_output_desc(const LinearAttentionAttributes& attrs,
                                    const LinearAttentionInputsDesc& inputs, TensorDesc& out,
                                    TensorDesc& state);

/// Execute: both buffers are the caller's, and `state` is read and overwritten.
Status linear_attention(const LinearAttentionAttributes& attrs, TensorView& out,
                        TensorView& state, const LinearAttentionInputs& inputs,
                        const ComputeContext& ctx = {});

}  // namespace nnops
