#pragma once
/// @file attention.hpp
/// @brief Scaled dot-product attention — one kernel, two named contracts.
///
/// Multi-head attention with at most as many key/value heads as query heads:
/// query head h reads kv head h / (H / H_kv), so consecutive query heads share
/// one K/V pair. **H_kv == H is ordinary multi-head attention** — there is no
/// separate MHA operator; this is the general case and `kv_num_heads` selects
/// the degenerate one. H_kv == 1 is multi-query attention. Latent attention
/// (DeepSeek's compressed KV) is multi_latent_attention().
///
///   scores = Q·Kᵀ·scale (+ bias);  output = softmax(scores, -1)·V
///
/// The two contracts are two functions, not one function with a flag:
/// attention() takes the caller's own keys and values (self- and
/// cross-attention, encoder or decoder), causal_attention() reads a KV cache
/// and derives causality from each batch's position.
///
/// ---- attention(): explicit key/value --------------------------------------
///
/// Masking is an external input: whatever the model means to hide — padding,
/// document isolation, ALiBi-style relative bias, the fully-masked rows of
/// masked-autoencoder queries — it says so with the mask, and the operator
/// never derives one from a position. Cause is not implied either; a decoder
/// prefill passes a causal mask as its attention_bias like any other mask.
///
///   AttentionInputs field     shape
///   query                     [B, Sq, H·D]  or the rank-4 form (see head_layout)
///   key                       [B, Sk, H_kv·D]  same layout as query; Sk may
///                             differ from Sq
///   value                     [B, Sk, H_kv·D]  same layout as key
///   attention_bias            query-dtype additive, [Sq, Sk] shared by every
///                             batch and head or [B|1, H|1, Sq, Sk] (an extent-1
///                             axis broadcasts and is never expanded)
///   key_padding_mask          int32 keep-mask, nonzero = keep: a padded key
///                             takes mask_filter_value. [B, Sk] is one row per
///                             batch, [B, Sq, Sk] one row per query row. Rank 1
///                             [B] is not a mask but the batch's valid key-run
///                             length (right padding is truncated, every batch
///                             may sit at its own position)
///   head_sink                 query-dtype [H]: one extra logit per query head in
///                             the softmax denominator (a virtual key whose
///                             value is zero); a row hidden everywhere then
///                             reads zeros rather than NaN
///   cu_seqlens_q, cu_seqlens_k  packed documents (see below)
///   output_gate               shaped like the output (see output_gate)
///
/// Every query row sees the batch's whole valid run — the mask, and only the
/// mask, narrows it. Fully masked rows read zeros.
///
/// ---- causal_attention(): KV cache -----------------------------------------
///
/// The current step's K/V is already in the cache: the caller appends (and
/// quantizes) it before the call, and the operator only reads. There is no
/// mask input, no past, and no present output — causality is derived from the
/// batch's actual position.
///
///   CausalAttentionInputs field  shape
///   query                        [B, Sq, H·D]  or the rank-4 form
///                                (see head_layout)
///   k_cache                      [B, H_kv, Skv, D]  contiguous,
///                                onnxruntime's BNSH order, always this order
///                                whatever head_layout says for the query
///   v_cache                      [B, H_kv, Skv, D]  a separate tensor, same
///                                order
///   kv_seqlens                   int32 [B]: the number of valid rows in batch
///                                b's cache (the run length). Absent, every
///                                batch runs to Skv.
///   position_ids                 int64 [B]: the absolute position of batch b's
///                                first query row, rows consecutive (row i is
///                                at position_ids[b]+i). This is the same
///                                tensor RoPE takes. Absent, the bottom-right
///                                alignment derives it from kv_seqlens
///                                (kv_seqlens[b] - Sq). Present, it alone fixes
///                                the causal diagonal and the window; kv_seqlens
///                                still bounds which keys are visible, so the
///                                two may differ (a draft row can sit past its
///                                visible prefix).
///   k_scale, v_scale             f32, present exactly when the cache is int8
///   head_sink                    query-dtype [H]
///   output_gate                  shaped like the output
///
/// The cache dtype is the query's (f32 / f16, or bf16 where carried) or s8; the
/// CPU int8-cache path accepts f32/f16 queries only, CUDA also bf16. An s8
/// cache is symmetric — the stored integer times its scale is the value — and
/// the scales come from whoever wrote the cache (the append quantizes and
/// records them), so they stay fixed across steps:
///   - per token: [B, H_kv, Skv], one scale per cache row — the default;
///   - per tensor: numel 1, one scale for the whole cache.
/// The operator dequantizes on the fly (the K scale folds into the score, the
/// V scale into the probabilities); the query stays fp.
///
/// The output follows Q's shape in both forms. scale = 0 means 1/sqrt(D).
///
/// ---- shared semantics -----------------------------------------------------
///
/// The mask is added after the scale and the softcap and before the softmax, so
/// a mask value of -inf behaves as "hidden", while a finite large negative
/// (mask_filter_value) waits for the softmax numerator to underflow. A row
/// whose valid range is empty reads zeros in every route.
///
/// `local_window_size` (Gemma2/3 local layers, Mistral) lowers each causal
/// row's first visible key to pos_i - window + 1; `sink_tokens` then keeps the
/// cache's first N positions visible regardless, so a row reads
/// [0, N) ∪ [pos_i - window + 1, pos_i + 1) — the StreamingLLM/Gemma-3 local
/// pattern with its 4 sink tokens. `softcap` rewrites the scaled logit before
/// the mask as cap·tanh(s/cap). Both are causal_attention() attributes; they
/// are absent from the explicit form's inputs and are not read there.
///
/// Packed documents (the two cu_seqlens inputs): the int32 [segments + 1]
/// prefix offsets of a packed batch — Q is [1, total_q, H·D], K/V are
/// [1, total_kv, H_kv·D], and segment s owns query rows [cu_q[s], cu_q[s+1])
/// and key rows [cu_k[s], cu_k[s+1]). No query attends across a segment
/// boundary. The pair is exclusive with the masks — one packed call carries
/// many independent documents.
///
/// Optional slots are named and default to empty: an omitted input is a default
/// TensorView, never a positional hole to fill.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include "nnops/ops/attention_common.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct AttentionAttributes {
    /// Query heads (H).
    int64_t num_heads = 8;

    /// Key/value heads (H_kv). 0 means num_heads; otherwise H % H_kv == 0.
    int64_t kv_num_heads = 0;

    /// Attention scale; 0 means 1/sqrt(head_dim).
    float scale = 0.0f;

    /// Storage order of the rank-4 per-head form; see AttentionHeadLayout.
    /// The KV cache keeps BNSH regardless.
    AttentionHeadLayout head_layout = AttentionHeadLayout::Auto;

    /// The query is a whole fused projection — [B, Sq, 3, H, D], torch's
    /// `qkv.reshape(B, S, 3, H, D)` — and key/value are absent: the operator
    /// reads the three axis-2 slices itself instead of taking three tensors.
    /// That is the shape a transformer block's qkv split is exported in, and the
    /// slices are a pitched view of it, so nothing is copied. Explicit contract
    /// only; key and value must be empty.
    bool fused_qkv = false;

    /// Output gate (Qwen3-Next / 3.5 / 4): multiply the attention output by
    /// `act(gate)`, where the gate is a trailing input shaped exactly like Q
    /// (the output). Sigmoid is the Qwen form; None disables. One elementwise
    /// pass after the route wrote the output, in place — the two kernels
    /// (activation, multiply) the caller would otherwise run over the hidden,
    /// folded into one.
    EpilogueActivateType output_gate = EpilogueActivateType::None;

    // ---- read by attention() only ----------------------------------------

    /// Value a padded key takes in an integer key_padding_mask
    /// (onnxruntime's mask_filter_value; -10000, not -inf).
    float mask_filter_value = -10000.0f;

    // ---- read by causal_attention() only ---------------------------------

    /// Logit softcap (Gemma2/3): s = softcap·tanh(s/softcap), applied to the
    /// scaled score and before the mask. 0 disables.
    float softcap = 0.0f;

    /// Sliding-window attention (Gemma2/3 local layers, Mistral): a causal
    /// query row i also skips keys older than pos_i - local_window_size + 1.
    /// -1 disables, onnxruntime's sentinel.
    int64_t local_window_size = -1;

    /// StreamingLLM-style sinks: the first `sink_tokens` key positions stay
    /// visible to every query row even outside the window, so a row at
    /// position i reads [0, sink_tokens) ∪ [i - window + 1, i]. Gemma-3-style
    /// local layers keep 4. 0 disables; only meaningful with a window.
    int64_t sink_tokens = 0;

    /// Dynamic int8 quantization of the query for Q·Kᵀ. With an s8 cache the
    /// query still arrives fp; this quantizes each query row on the fly (its
    /// own symmetric scale) and runs Q·Kᵀ on the integer MMA, so the product
    /// costs the hardware's integer rate instead of its fp one. The score tile
    /// is dequantized before the mask and softmax, so every other attribute and
    /// input keeps its meaning — at int8 accuracy for the logits.
    ///
    /// It applies to the flash route only (long or split key runs), and only to
    /// a query-key width the integer pack's k group divides and fits in one k
    /// block; anything else — a short run on the materialized route, the
    /// Sq == 1 GEMV route, an fp cache — runs unchanged on the fp path, so the
    /// attribute is a hint, not a contract. Off by default.
    bool quantize_query = false;

    /// int8 probabilities for P·V. The flash route's probability tile has
    /// already had its row maximum subtracted, so it lies in [0,1] and a static
    /// 255-level grid covers it exactly — no per-row scale and no extra pass.
    /// This rounds the attention weights themselves, which makes it the
    /// lossiest of the integer steps, so it is independent of `quantize_query`
    /// (that one is nearly free numerically). Same eligibility minus the head
    /// width: an s8 cache on the flash route. Off by default.
    bool quantize_pv = false;

    /// Dynamic int8 K/V for Q·Kᵀ, on the explicit form: K and V arrive fp, and
    /// the flash route quantizes each row on the fly (its own symmetric scale,
    /// zero point 0) into an s8 buffer before the stream starts. Q·Kᵀ then runs
    /// on the integer MMA, with the per-row scale folded into the score exactly
    /// as an s8 cache's is; P·V keeps the fp kernel and reads the s8 V back
    /// through the cache path's dequantizing pack.
    ///
    /// P·V is deliberately not quantized here. Its 8-bit probability grid
    /// quantizes the attention weights themselves, and with per-token V scales
    /// over ViT features — a few dozen× spread across a tile, with the odd
    /// dominant channel — the folded probabilities lose enough to move the
    /// output far more than the Q·Kᵀ step does (measured on DepthAnything:
    /// output error 1.26 with it, 0.18 without). An s8 cache keeps the switch
    /// (`quantize_pv`), where the writer controls the scale spread.
    ///
    /// This is the full-attention twin of `quantize_query`: the graph carries
    /// no QDQ around attention (the projection is the quantized boundary), so
    /// the quantization is the kernel's, and the result differs from the fp
    /// route by int8 accuracy — turn it on only where that is the intended
    /// contract.
    ///
    /// Eligibility is the flash route's own (long runs), an fp K/V, no past
    /// segment, separate K and V tensors, and a head width the integer pack's
    /// k group divides and fits in one k block; anything else runs the fp
    /// path, so the attribute is a hint, not a contract. Off by default.
    bool quantize_kv = false;
};

/// The explicit form's inputs, named. See the file header for each shape.
template <class T>
struct AttentionInputsT {
    T query;
    T key;
    T value;
    T attention_bias;
    T key_padding_mask;
    T head_sink;
    T cu_seqlens_q;
    T cu_seqlens_k;
    T output_gate;
};

/// The views the operator reads, and the descriptors its shape query reads:
/// one definition, so the two cannot drift apart.
using AttentionInputs = AttentionInputsT<TensorView>;
using AttentionInputsDesc = AttentionInputsT<TensorDesc>;

/// The same slots as descriptors, for the shape queries.
inline AttentionInputsDesc attention_descs(const AttentionInputs& in)
{
    return {in.query.desc(), in.key.desc(), in.value.desc(), in.attention_bias.desc(), in.key_padding_mask.desc(), in.head_sink.desc(), in.cu_seqlens_q.desc(), in.cu_seqlens_k.desc(), in.output_gate.desc()};
}

/// The KV-cache form's inputs, named. See the file header for each shape.
template <class T>
struct CausalAttentionInputsT {
    T query;
    T k_cache;
    T v_cache;
    T kv_seqlens;
    T position_ids;
    T k_scale;
    T v_scale;
    T head_sink;
    T output_gate;
};

/// The views the operator reads, and the descriptors its shape query reads:
/// one definition, so the two cannot drift apart.
using CausalAttentionInputs = CausalAttentionInputsT<TensorView>;
using CausalAttentionInputsDesc = CausalAttentionInputsT<TensorDesc>;

/// The same slots as descriptors, for the shape queries.
inline CausalAttentionInputsDesc causal_attention_descs(const CausalAttentionInputs& in)
{
    return {in.query.desc(), in.k_cache.desc(), in.v_cache.desc(), in.kv_seqlens.desc(), in.position_ids.desc(), in.k_scale.desc(), in.v_scale.desc(), in.head_sink.desc(), in.output_gate.desc()};
}

/// ---- functional API -------------------------------------------------------

/// Output descriptors: Q's shape, one query per contract.
Status attention_output_desc(const AttentionAttributes& attrs,
                             const AttentionInputsDesc& inputs, TensorDesc& out);
Status causal_attention_output_desc(const AttentionAttributes& attrs,
                                    const CausalAttentionInputsDesc& inputs, TensorDesc& out);

/// Explicit key/value attention: self- (key/value == query) and cross-
/// attention (Sk != Sq) alike. Masks are inputs; nothing is derived.
Status attention(const AttentionAttributes& attrs, TensorView& out,
                 const AttentionInputs& inputs, const ComputeContext& ctx = {});

/// KV-cache attention: the causal range follows each batch's position.
Status causal_attention(const AttentionAttributes& attrs, TensorView& out,
                        const CausalAttentionInputs& inputs,
                        const ComputeContext& ctx = {});

}  // namespace nnops
