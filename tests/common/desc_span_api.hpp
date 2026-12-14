#pragma once
/// @file desc_span_api.hpp
/// @brief Span overloads of the descriptor queries, for the test tree.
///
/// The public shape queries take the operator's own parameters — one
/// `const TensorDesc&` per tensor. The tests were written against a positional
/// `std::span<const TensorDesc>`, and a case that builds its list at run time
/// (an optional tail, a broadcast axis) is clearer in that form. These inline
/// overloads are the same call with the span unpacked; being overloads, a test
/// that passes a single descriptor still resolves to the library's function.
///
/// Not installed, and not part of the library interface.

#include "nnops/ops/activation.hpp"
#include "nnops/ops/argminmax.hpp"
#include "nnops/ops/attention.hpp"
#include "nnops/ops/cast.hpp"
#include "nnops/ops/clamp.hpp"
#include "nnops/ops/compare.hpp"
#include "nnops/ops/concat.hpp"
#include "nnops/ops/conv1d.hpp"
#include "nnops/ops/conv2d.hpp"
#include "nnops/ops/conv3d.hpp"
#include "nnops/ops/cumsum.hpp"
#include "nnops/ops/depthwise_conv.hpp"
#include "nnops/ops/depthwise_transpose_conv.hpp"
#include "nnops/ops/eltwise.hpp"
#include "nnops/ops/embed.hpp"
#include "nnops/ops/flatten.hpp"
#include "nnops/ops/gather.hpp"
#include "nnops/ops/grid_sample.hpp"
#include "nnops/ops/gru.hpp"
#include "nnops/ops/linear.hpp"
#include "nnops/ops/linear_attention.hpp"
#include "nnops/ops/lstm.hpp"
#include "nnops/ops/matmul.hpp"
#include "nnops/ops/moe.hpp"
#include "nnops/ops/multi_latent_attention.hpp"
#include "nnops/ops/non_max_suppression.hpp"
#include "nnops/ops/norm.hpp"
#include "nnops/ops/pad.hpp"
#include "nnops/ops/permute.hpp"
#include "nnops/ops/pixel_shuffle.hpp"
#include "nnops/ops/pool1d.hpp"
#include "nnops/ops/pooling.hpp"
#include "nnops/ops/quant_linear.hpp"
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/resize.hpp"
#include "nnops/ops/rnn.hpp"
#include "nnops/ops/roi_align.hpp"
#include "nnops/ops/rope.hpp"
#include "nnops/ops/scatter.hpp"
#include "nnops/ops/slice.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/split.hpp"
#include "nnops/ops/tile.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/transpose_conv2d.hpp"
#include "nnops/ops/transpose_conv3d.hpp"
#include "nnops/ops/unary.hpp"
#include "nnops/ops/where.hpp"
#include "ops/validate_api.hpp"

#include <span>

namespace nnops::test {

/// Positional slot list read as a descriptor at @p i, or an absent (rank-0)
/// descriptor when the list stops short.
inline TensorDesc at(std::span<const TensorDesc> d, size_t i) noexcept
{
    return i < d.size() ? d[i] : TensorDesc{};
}

inline NormInputsDesc norm_descs_from(std::span<const TensorDesc> in,
                                      const NormAttributes& attrs)
{
    NormInputsDesc n;
    if (in.empty()) {
        return n;
    }
    const bool gated = attrs.gate_activation != EpilogueActivateType::None;
    const size_t trailing =
        (gated ? 1u : 0u) + (attrs.modulate ? (attrs.modulation_gate ? 3u : 2u) : 0u);
    const size_t base = in.size() - trailing;
    size_t i = 0;
    n.input = at(in, i++);
    switch (attrs.type) {
    case NormType::BatchNorm:
        n.scale = at(in, i++); n.bias = at(in, i++); n.mean = at(in, i++);
        n.variance = at(in, i++);
        break;
    case NormType::LayerNorm:
    case NormType::GroupNorm:
        n.scale = at(in, i++);
        if (base >= 3) { n.bias = at(in, i++); }
        break;
    case NormType::RMSNorm:
        n.scale = at(in, i++);
        break;
    default:
        break;
    }
    if (attrs.add_residual) { n.residual = at(in, i++); }
    if (gated) { n.gate = at(in, i++); }
    if (attrs.modulate) {
        n.mod_scale = at(in, i++);
        n.mod_shift = at(in, i++);
        if (attrs.modulation_gate) { n.mod_gate = at(in, i++); }
    }
    return n;
}

/// The positional-list named-input builders shared by the output_desc and
/// validate wrappers below.
inline NonMaxSuppressionInputsDesc nms_descs_from(std::span<const TensorDesc> in)
{
    NonMaxSuppressionInputsDesc d;
    d.boxes = at(in, 0);
    d.scores = at(in, 1);
    d.max_output_boxes_per_class = at(in, 2);
    d.iou_threshold = at(in, 3);
    d.score_threshold = at(in, 4);
    return d;
}

inline AttentionInputsDesc attention_descs_from(std::span<const TensorDesc> in)
{
    AttentionInputsDesc d;
    d.query = at(in, 0);
    d.key = at(in, 1);
    d.value = at(in, 2);
    d.attention_bias = at(in, 3);
    d.key_padding_mask = at(in, 4);
    d.head_sink = at(in, 5);
    d.cu_seqlens_q = at(in, 6);
    d.cu_seqlens_k = at(in, 7);
    d.output_gate = at(in, 8);
    return d;
}

inline CausalAttentionInputsDesc causal_attention_descs_from(std::span<const TensorDesc> in)
{
    CausalAttentionInputsDesc d;
    d.query = at(in, 0);
    d.k_cache = at(in, 1);
    d.v_cache = at(in, 2);
    d.kv_seqlens = at(in, 3);
    d.position_ids = at(in, 4);
    d.k_scale = at(in, 5);
    d.v_scale = at(in, 6);
    d.head_sink = at(in, 7);
    d.output_gate = at(in, 8);
    return d;
}

inline RoPEInputsDesc rope_descs_from(std::span<const TensorDesc> in)
{
    RoPEInputsDesc d;
    d.input = at(in, 0);
    d.scale = at(in, 1);
    d.bias = at(in, 2);
    d.cos = at(in, 3);
    d.sin = at(in, 4);
    d.position_ids = at(in, 5);
    return d;
}

inline MoEInputsDesc moe_descs_from(std::span<const TensorDesc> in)
{
    MoEInputsDesc d;
    d.input = at(in, 0);
    d.router_probs = at(in, 1);
    d.fc1_experts_weights = at(in, 2);
    d.fc1_experts_bias = at(in, 3);
    d.fc2_experts_weights = at(in, 4);
    d.fc2_experts_bias = at(in, 5);
    d.fc3_experts_weights = at(in, 6);
    d.fc3_experts_bias = at(in, 7);
    d.router_weights = at(in, 8);
    return d;
}

inline MultiLatentAttentionInputsDesc mla_descs_from(
    const MultiLatentAttentionAttributes& a, std::span<const TensorDesc> in)
{
    MultiLatentAttentionInputsDesc d;
    size_t i = 0;
    d.query = at(in, i++);
    d.key = at(in, i++);
    if (!a.absorbed) { d.value = at(in, i++); }
    d.attention_bias = at(in, i++);
    d.past_key = at(in, i++);
    if (!a.absorbed) { d.past_value = at(in, i++); }
    d.seqlens_k = at(in, i++);
    d.position_ids = at(in, i++);
    d.cu_seqlens_q = at(in, i++);
    d.cu_seqlens_k = at(in, i++);
    return d;
}

inline LinearAttentionInputsDesc linear_attention_descs_from(std::span<const TensorDesc> in)
{
    LinearAttentionInputsDesc d;
    d.query = at(in, 0);
    d.key = at(in, 1);
    d.value = at(in, 2);
    d.gate = at(in, 3);
    d.conv_weight = at(in, 4);
    d.beta = at(in, 5);
    return d;
}

inline RecurrentInputsDesc recurrent_descs_from(std::span<const TensorDesc> in)
{
    RecurrentInputsDesc d;
    d.x = at(in, 0);
    d.w = at(in, 1);
    d.r = at(in, 2);
    d.b = at(in, 3);
    d.sequence_lens = at(in, 4);
    d.initial_h = at(in, 5);
    d.initial_c = at(in, 6);
    d.p = at(in, 7);
    return d;
}

}  // namespace nnops::test

namespace nnops {

#define NNOPS_SPAN_DESC1(fn, Attr)                                                     \
    inline Status fn##_output_desc(const Attr& a, std::span<const TensorDesc> in,     \
                                   TensorDesc& out)                                    \
    {                                                                                  \
        return fn##_output_desc(a, test::at(in, 0), out);                              \
    }
#define NNOPS_SPAN_DESC2(fn, Attr)                                                     \
    inline Status fn##_output_desc(const Attr& a, std::span<const TensorDesc> in,     \
                                   TensorDesc& out)                                    \
    {                                                                                  \
        return fn##_output_desc(a, test::at(in, 0), test::at(in, 1), out);             \
    }
#define NNOPS_SPAN_DESC3(fn, Attr)                                                     \
    inline Status fn##_output_desc(const Attr& a, std::span<const TensorDesc> in,     \
                                   TensorDesc& out)                                    \
    {                                                                                  \
        return fn##_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),  \
                                out);                                                  \
    }

#define NNOPS_SPAN_VAL1(fn, Attr)                                                      \
    inline Status fn##_validate(const Attr& a, std::span<const TensorDesc> in,        \
                                std::span<const TensorDesc> out)                       \
    {                                                                                  \
        return fn##_validate(a, test::at(in, 0), test::at(out, 0));                    \
    }
#define NNOPS_SPAN_VAL2(fn, Attr)                                                      \
    inline Status fn##_validate(const Attr& a, std::span<const TensorDesc> in,        \
                                std::span<const TensorDesc> out)                       \
    {                                                                                  \
        return fn##_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));   \
    }
#define NNOPS_SPAN_VAL3(fn, Attr)                                                      \
    inline Status fn##_validate(const Attr& a, std::span<const TensorDesc> in,        \
                                std::span<const TensorDesc> out)                       \
    {                                                                                  \
        return fn##_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),     \
                             test::at(out, 0));                                        \
    }

// ---- shape queries and contract checks: one/two/three descriptors in -------

NNOPS_SPAN_DESC1(argminmax, ArgMinMaxAttributes)
NNOPS_SPAN_DESC1(cast, CastAttributes)
NNOPS_SPAN_DESC1(clamp, ClampAttributes)
NNOPS_SPAN_DESC1(cumsum, CumSumAttributes)
NNOPS_SPAN_DESC1(flatten, FlattenAttributes)
NNOPS_SPAN_DESC1(pad, PadAttributes)
NNOPS_SPAN_DESC1(permute, PermuteAttributes)
NNOPS_SPAN_DESC1(space_to_depth, SpaceToDepthAttributes)
NNOPS_SPAN_DESC1(pixel_shuffle, PixelShuffleAttributes)
NNOPS_SPAN_DESC1(pool1d, Pool1DAttributes)
NNOPS_SPAN_DESC1(pooling, PoolingAttributes)
NNOPS_SPAN_DESC1(reduce, ReduceAttributes)
NNOPS_SPAN_DESC1(resize, ResizeAttributes)
NNOPS_SPAN_DESC1(slice, SliceAttributes)
NNOPS_SPAN_DESC1(softmax, SoftmaxAttributes)
NNOPS_SPAN_DESC1(tile, TileAttributes)
NNOPS_SPAN_DESC1(expand, ExpandAttributes)
NNOPS_SPAN_DESC1(unary, UnaryAttributes)

NNOPS_SPAN_DESC2(activation, ActivationAttributes)
NNOPS_SPAN_DESC2(compare, CompareAttributes)
NNOPS_SPAN_DESC2(logical, LogicalAttributes)
NNOPS_SPAN_DESC2(eltwise, EltwiseAttributes)
NNOPS_SPAN_DESC2(embed, EmbedAttributes)
NNOPS_SPAN_DESC2(gather, GatherAttributes)
NNOPS_SPAN_DESC2(gather_elements, GatherElementsAttributes)
NNOPS_SPAN_DESC2(gather_nd, GatherNDAttributes)
NNOPS_SPAN_DESC2(grid_sample, GridSampleAttributes)

NNOPS_SPAN_DESC3(quantize_linear, QuantLinearAttributes)
NNOPS_SPAN_DESC3(dequantize_linear, QuantLinearAttributes)
NNOPS_SPAN_DESC3(scatter_elements, ScatterElementsAttributes)
NNOPS_SPAN_DESC3(scatter_nd, ScatterNDAttributes)
NNOPS_SPAN_DESC3(where, WhereAttributes)
NNOPS_SPAN_DESC3(roi_align, RoiAlignAttributes)
NNOPS_SPAN_DESC3(conv1d, Conv1DAttributes)
NNOPS_SPAN_DESC3(conv2d, Conv2DAttributes)
NNOPS_SPAN_DESC3(conv3d, Conv3DAttributes)
NNOPS_SPAN_DESC3(depthwise_conv, DepthwiseConvAttributes)
NNOPS_SPAN_DESC3(depthwise_transpose_conv2d, DepthwiseTransposeConv2DAttributes)
NNOPS_SPAN_DESC3(transpose_conv2d, TransposeConv2DAttributes)
NNOPS_SPAN_DESC3(transpose_conv3d, TransposeConv3DAttributes)
NNOPS_SPAN_DESC3(linear, LinearAttributes)
NNOPS_SPAN_DESC3(matmul, MatMulAttributes)

NNOPS_SPAN_VAL1(argminmax, ArgMinMaxAttributes)
NNOPS_SPAN_VAL1(cast, CastAttributes)
NNOPS_SPAN_VAL1(clamp, ClampAttributes)
NNOPS_SPAN_VAL1(cumsum, CumSumAttributes)
NNOPS_SPAN_VAL1(flatten, FlattenAttributes)
NNOPS_SPAN_VAL1(pad, PadAttributes)
NNOPS_SPAN_VAL1(permute, PermuteAttributes)
NNOPS_SPAN_VAL1(space_to_depth, SpaceToDepthAttributes)
NNOPS_SPAN_VAL1(pixel_shuffle, PixelShuffleAttributes)
NNOPS_SPAN_VAL1(pool1d, Pool1DAttributes)
NNOPS_SPAN_VAL1(pooling, PoolingAttributes)
NNOPS_SPAN_VAL1(reduce, ReduceAttributes)
NNOPS_SPAN_VAL1(resize, ResizeAttributes)
NNOPS_SPAN_VAL1(slice, SliceAttributes)
NNOPS_SPAN_VAL1(softmax, SoftmaxAttributes)
NNOPS_SPAN_VAL1(tile, TileAttributes)
NNOPS_SPAN_VAL1(expand, ExpandAttributes)
NNOPS_SPAN_VAL1(unary, UnaryAttributes)

NNOPS_SPAN_VAL2(activation, ActivationAttributes)
NNOPS_SPAN_VAL2(compare, CompareAttributes)
NNOPS_SPAN_VAL2(logical, LogicalAttributes)
NNOPS_SPAN_VAL2(eltwise, EltwiseAttributes)
NNOPS_SPAN_VAL2(embed, EmbedAttributes)
NNOPS_SPAN_VAL2(gather, GatherAttributes)
NNOPS_SPAN_VAL2(gather_elements, GatherElementsAttributes)
NNOPS_SPAN_VAL2(gather_nd, GatherNDAttributes)
NNOPS_SPAN_VAL2(grid_sample, GridSampleAttributes)

NNOPS_SPAN_VAL3(quantize_linear, QuantLinearAttributes)
NNOPS_SPAN_VAL3(dequantize_linear, QuantLinearAttributes)
NNOPS_SPAN_VAL3(scatter_elements, ScatterElementsAttributes)
NNOPS_SPAN_VAL3(scatter_nd, ScatterNDAttributes)
NNOPS_SPAN_VAL3(where, WhereAttributes)
NNOPS_SPAN_VAL3(roi_align, RoiAlignAttributes)
NNOPS_SPAN_VAL3(conv1d, Conv1DAttributes)
NNOPS_SPAN_VAL3(conv2d, Conv2DAttributes)
NNOPS_SPAN_VAL3(conv3d, Conv3DAttributes)
NNOPS_SPAN_VAL3(depthwise_conv, DepthwiseConvAttributes)
NNOPS_SPAN_VAL3(depthwise_transpose_conv2d, DepthwiseTransposeConv2DAttributes)
NNOPS_SPAN_VAL3(transpose_conv2d, TransposeConv2DAttributes)
NNOPS_SPAN_VAL3(transpose_conv3d, TransposeConv3DAttributes)
NNOPS_SPAN_VAL3(linear, LinearAttributes)
NNOPS_SPAN_VAL3(matmul, MatMulAttributes)

#undef NNOPS_SPAN_DESC1
#undef NNOPS_SPAN_DESC2
#undef NNOPS_SPAN_DESC3
#undef NNOPS_SPAN_VAL1
#undef NNOPS_SPAN_VAL2
#undef NNOPS_SPAN_VAL3

// ---- multi-output and named-input families ---------------------------------

inline Status topk_output_desc(const TopKAttributes& a, std::span<const TensorDesc> in,
                               TensorDesc& values, TensorDesc& indices)
{
    return topk_output_desc(a, test::at(in, 0), values, indices);
}
inline Status split_output_desc(const SplitAttributes& a, std::span<const TensorDesc> in,
                                std::span<TensorDesc> outs)
{
    return split_output_desc(a, test::at(in, 0), outs);
}
inline Status non_max_suppression_output_desc(const NonMaxSuppressionAttributes& a,
                                              std::span<const TensorDesc> in,
                                              TensorDesc& indices, TensorDesc& num_selected)
{
    return non_max_suppression_output_desc(a, test::nms_descs_from(in), indices, num_selected);
}
inline Status attention_output_desc(std::span<const TensorDesc> in, TensorDesc& out)
{
    return attention_output_desc(AttentionAttributes{}, test::attention_descs_from(in), out);
}
inline Status attention_output_desc(std::span<const TensorDesc> in, TensorDesc& out,
                                    const AttentionAttributes& attrs)
{
    return attention_output_desc(attrs, test::attention_descs_from(in), out);
}
inline Status rope_output_desc(std::span<const TensorDesc> in, TensorDesc& out)
{
    return rope_output_desc(RoPEAttributes{}, test::rope_descs_from(in), out);
}
inline Status rope_output_desc(std::span<const TensorDesc> in, TensorDesc& out,
                               const RoPEAttributes& attrs)
{
    return rope_output_desc(attrs, test::rope_descs_from(in), out);
}
inline Status norm_output_desc(const NormAttributes& a, std::span<const TensorDesc> in,
                               TensorDesc& out)
{
    return norm_output_desc(a, test::norm_descs_from(in, a), out);
}
inline Status moe_output_desc(const MoEAttributes& a, std::span<const TensorDesc> in,
                              TensorDesc& out)
{
    return moe_output_desc(a, test::moe_descs_from(in), out);
}
inline Status multi_latent_attention_output_desc(const MultiLatentAttentionAttributes& a,
                                                 std::span<const TensorDesc> in,
                                                 TensorDesc& out)
{
    return multi_latent_attention_output_desc(a, test::mla_descs_from(a, in), out);
}
inline Status linear_attention_output_desc(const LinearAttentionAttributes& a,
                                           std::span<const TensorDesc> in, TensorDesc& out,
                                           TensorDesc& state)
{
    return linear_attention_output_desc(a, test::linear_attention_descs_from(in), out, state);
}
inline Status rnn_output_desc(const RnnAttributes& a, std::span<const TensorDesc> in,
                              TensorDesc& y, TensorDesc& y_h)
{
    return rnn_output_desc(a, test::recurrent_descs_from(in), y, y_h);
}
inline Status gru_output_desc(const GruAttributes& a, std::span<const TensorDesc> in,
                              TensorDesc& y, TensorDesc& y_h)
{
    return gru_output_desc(a, test::recurrent_descs_from(in), y, y_h);
}
inline Status lstm_output_desc(const LstmAttributes& a, std::span<const TensorDesc> in,
                               TensorDesc& y, TensorDesc& y_h, TensorDesc& y_c)
{
    return lstm_output_desc(a, test::recurrent_descs_from(in), y, y_h, y_c);
}

inline Status topk_validate(const TopKAttributes& a, std::span<const TensorDesc> in,
                            std::span<const TensorDesc> out)
{
    return topk_validate(a, test::at(in, 0), test::at(out, 0), test::at(out, 1));
}
inline Status split_validate(const SplitAttributes& a, std::span<const TensorDesc> in,
                             std::span<const TensorDesc> out)
{
    return split_validate(a, test::at(in, 0), out);
}
inline Status non_max_suppression_validate(const NonMaxSuppressionAttributes& a,
                                           std::span<const TensorDesc> in,
                                           std::span<const TensorDesc> out)
{
    return non_max_suppression_validate(a, test::nms_descs_from(in), test::at(out, 0),
                                        test::at(out, 1));
}
inline Status attention_validate(const AttentionAttributes& a,
                                 std::span<const TensorDesc> in,
                                 std::span<const TensorDesc> out)
{
    return attention_validate(a, test::attention_descs_from(in), test::at(out, 0));
}
inline Status causal_attention_validate(const AttentionAttributes& a,
                                        std::span<const TensorDesc> in,
                                        std::span<const TensorDesc> out)
{
    return causal_attention_validate(a, test::causal_attention_descs_from(in),
                                     test::at(out, 0));
}
inline Status rope_validate(const RoPEAttributes& a, std::span<const TensorDesc> in,
                            std::span<const TensorDesc> out)
{
    return rope_validate(a, test::rope_descs_from(in), test::at(out, 0));
}
inline Status norm_validate(const NormAttributes& a, std::span<const TensorDesc> in,
                            std::span<const TensorDesc> out)
{
    return norm_validate(a, test::norm_descs_from(in, a), test::at(out, 0));
}
inline Status moe_validate(const MoEAttributes& a, std::span<const TensorDesc> in,
                           std::span<const TensorDesc> out)
{
    return moe_validate(a, test::moe_descs_from(in), test::at(out, 0));
}
inline Status multi_latent_attention_validate(const MultiLatentAttentionAttributes& a,
                                              std::span<const TensorDesc> in,
                                              std::span<const TensorDesc> out)
{
    return multi_latent_attention_validate(a, test::mla_descs_from(a, in), test::at(out, 0));
}
inline Status linear_attention_validate(const LinearAttentionAttributes& a,
                                        std::span<const TensorDesc> in,
                                        std::span<const TensorDesc> out)
{
    return linear_attention_validate(a, test::linear_attention_descs_from(in),
                                     test::at(out, 0), test::at(out, 1));
}
inline Status rnn_validate(const RnnAttributes& a, std::span<const TensorDesc> in,
                           std::span<const TensorDesc> out)
{
    return rnn_validate(a, test::recurrent_descs_from(in), test::at(out, 0),
                        test::at(out, 1));
}
inline Status gru_validate(const GruAttributes& a, std::span<const TensorDesc> in,
                           std::span<const TensorDesc> out)
{
    return gru_validate(a, test::recurrent_descs_from(in), test::at(out, 0),
                        test::at(out, 1));
}
inline Status lstm_validate(const LstmAttributes& a, std::span<const TensorDesc> in,
                            std::span<const TensorDesc> out)
{
    return lstm_validate(a, test::recurrent_descs_from(in), test::at(out, 0),
                         test::at(out, 1), test::at(out, 2));
}

// ---- in-place: the same positional lists -----------------------------------

#define NNOPS_SPAN_INPLACE1(fn)                                                        \
    inline bool fn##_supports_inplace(std::span<const TensorDesc> in,                  \
                                      std::span<const TensorDesc> out) noexcept        \
    {                                                                                  \
        return fn##_supports_inplace(test::at(in, 0), test::at(out, 0));               \
    }
#define NNOPS_SPAN_INPLACE2(fn)                                                        \
    inline bool fn##_supports_inplace(std::span<const TensorDesc> in,                  \
                                      std::span<const TensorDesc> out) noexcept        \
    {                                                                                  \
        return fn##_supports_inplace(test::at(in, 0), test::at(in, 1), test::at(out, 0)); \
    }
#define NNOPS_SPAN_INPLACE3(fn)                                                        \
    inline bool fn##_supports_inplace(std::span<const TensorDesc> in,                  \
                                      std::span<const TensorDesc> out) noexcept        \
    {                                                                                  \
        return fn##_supports_inplace(test::at(in, 0), test::at(in, 1), test::at(in, 2), \
                                     test::at(out, 0));                                \
    }

NNOPS_SPAN_INPLACE1(cast)
NNOPS_SPAN_INPLACE1(clamp)
NNOPS_SPAN_INPLACE1(cumsum)
NNOPS_SPAN_INPLACE1(softmax)
NNOPS_SPAN_INPLACE1(unary)
NNOPS_SPAN_INPLACE2(activation)
NNOPS_SPAN_INPLACE2(eltwise)
NNOPS_SPAN_INPLACE3(where)

#undef NNOPS_SPAN_INPLACE1
#undef NNOPS_SPAN_INPLACE2
#undef NNOPS_SPAN_INPLACE3

inline bool norm_supports_inplace(std::span<const TensorDesc> in,
                                  std::span<const TensorDesc> out) noexcept
{
    NormInputsDesc d;
    d.input = test::at(in, 0);
    d.scale = test::at(in, 1);
    d.bias = test::at(in, 2);
    d.mean = test::at(in, 3);
    d.variance = test::at(in, 4);
    d.residual = test::at(in, 5);
    d.gate = test::at(in, 6);
    d.mod_scale = test::at(in, 7);
    d.mod_shift = test::at(in, 8);
    d.mod_gate = test::at(in, 9);
    return norm_supports_inplace(d, test::at(out, 0));
}
inline bool rope_supports_inplace(std::span<const TensorDesc> in,
                                  std::span<const TensorDesc> out,
                                  Backend backend = Backend::CPU) noexcept
{
    return rope_supports_inplace(test::rope_descs_from(in), test::at(out, 0), backend);
}

}  // namespace nnops
