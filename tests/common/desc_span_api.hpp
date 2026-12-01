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

}  // namespace nnops::test

namespace nnops {

// ---- shape queries: one descriptor in --------------------------------------
inline Status activation_output_desc(const ActivationAttributes& a,
                                     std::span<const TensorDesc> in, TensorDesc& out)
{
    return activation_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status argminmax_output_desc(const ArgMinMaxAttributes& a,
                                    std::span<const TensorDesc> in, TensorDesc& out)
{
    return argminmax_output_desc(a, test::at(in, 0), out);
}
inline Status cast_output_desc(const CastAttributes& a, std::span<const TensorDesc> in,
                               TensorDesc& out)
{
    return cast_output_desc(a, test::at(in, 0), out);
}
inline Status clamp_output_desc(const ClampAttributes& a, std::span<const TensorDesc> in,
                                TensorDesc& out)
{
    return clamp_output_desc(a, test::at(in, 0), out);
}
inline Status cumsum_output_desc(const CumSumAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return cumsum_output_desc(a, test::at(in, 0), out);
}
inline Status flatten_output_desc(const FlattenAttributes& a, std::span<const TensorDesc> in,
                                  TensorDesc& out)
{
    return flatten_output_desc(a, test::at(in, 0), out);
}
inline Status pad_output_desc(const PadAttributes& a, std::span<const TensorDesc> in,
                              TensorDesc& out)
{
    return pad_output_desc(a, test::at(in, 0), out);
}
inline Status permute_output_desc(const PermuteAttributes& a, std::span<const TensorDesc> in,
                                  TensorDesc& out)
{
    return permute_output_desc(a, test::at(in, 0), out);
}
inline Status space_to_depth_output_desc(const SpaceToDepthAttributes& a,
                                         std::span<const TensorDesc> in, TensorDesc& out)
{
    return space_to_depth_output_desc(a, test::at(in, 0), out);
}
inline Status pixel_shuffle_output_desc(const PixelShuffleAttributes& a,
                                        std::span<const TensorDesc> in, TensorDesc& out)
{
    return pixel_shuffle_output_desc(a, test::at(in, 0), out);
}
inline Status pool1d_output_desc(const Pool1DAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return pool1d_output_desc(a, test::at(in, 0), out);
}
inline Status pooling_output_desc(const PoolingAttributes& a, std::span<const TensorDesc> in,
                                  TensorDesc& out)
{
    return pooling_output_desc(a, test::at(in, 0), out);
}
inline Status reduce_output_desc(const ReduceAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return reduce_output_desc(a, test::at(in, 0), out);
}
inline Status resize_output_desc(const ResizeAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return resize_output_desc(a, test::at(in, 0), out);
}
inline Status slice_output_desc(const SliceAttributes& a, std::span<const TensorDesc> in,
                                TensorDesc& out)
{
    return slice_output_desc(a, test::at(in, 0), out);
}
inline Status softmax_output_desc(const SoftmaxAttributes& a, std::span<const TensorDesc> in,
                                  TensorDesc& out)
{
    return softmax_output_desc(a, test::at(in, 0), out);
}
inline Status tile_output_desc(const TileAttributes& a, std::span<const TensorDesc> in,
                               TensorDesc& out)
{
    return tile_output_desc(a, test::at(in, 0), out);
}
inline Status expand_output_desc(const ExpandAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return expand_output_desc(a, test::at(in, 0), out);
}
inline Status unary_output_desc(const UnaryAttributes& a, std::span<const TensorDesc> in,
                                TensorDesc& out)
{
    return unary_output_desc(a, test::at(in, 0), out);
}
inline Status quantize_linear_output_desc(const QuantLinearAttributes& a,
                                          std::span<const TensorDesc> in, TensorDesc& out)
{
    return quantize_linear_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                       out);
}
inline Status dequantize_linear_output_desc(const QuantLinearAttributes& a,
                                            std::span<const TensorDesc> in, TensorDesc& out)
{
    return dequantize_linear_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                         out);
}

// ---- shape queries: two descriptors in --------------------------------------
inline Status compare_output_desc(const CompareAttributes& a,
                                  std::span<const TensorDesc> in, TensorDesc& out)
{
    return compare_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status logical_output_desc(const LogicalAttributes& a,
                                  std::span<const TensorDesc> in, TensorDesc& out)
{
    return logical_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status eltwise_output_desc(const EltwiseAttributes& a,
                                  std::span<const TensorDesc> in, TensorDesc& out)
{
    return eltwise_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status embed_output_desc(const EmbedAttributes& a, std::span<const TensorDesc> in,
                                TensorDesc& out)
{
    return embed_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status gather_output_desc(const GatherAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return gather_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status gather_elements_output_desc(const GatherElementsAttributes& a,
                                          std::span<const TensorDesc> in, TensorDesc& out)
{
    return gather_elements_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status gather_nd_output_desc(const GatherNDAttributes& a,
                                    std::span<const TensorDesc> in, TensorDesc& out)
{
    return gather_nd_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status grid_sample_output_desc(const GridSampleAttributes& a,
                                      std::span<const TensorDesc> in, TensorDesc& out)
{
    return grid_sample_output_desc(a, test::at(in, 0), test::at(in, 1), out);
}
inline Status scatter_elements_output_desc(const ScatterElementsAttributes& a,
                                           std::span<const TensorDesc> in, TensorDesc& out)
{
    return scatter_elements_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                        out);
}
inline Status scatter_nd_output_desc(const ScatterNDAttributes& a,
                                     std::span<const TensorDesc> in, TensorDesc& out)
{
    return scatter_nd_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2), out);
}
inline Status where_output_desc(const WhereAttributes& a, std::span<const TensorDesc> in,
                                TensorDesc& out)
{
    return where_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2), out);
}
inline Status roi_align_output_desc(const RoiAlignAttributes& a,
                                    std::span<const TensorDesc> in, TensorDesc& out)
{
    return roi_align_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2), out);
}

// ---- shape queries: conv / gemm family (bias optional) ---------------------
inline Status conv1d_output_desc(const Conv1DAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return conv1d_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2), out);
}
inline Status conv2d_output_desc(const Conv2DAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return conv2d_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2), out);
}
inline Status conv3d_output_desc(const Conv3DAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return conv3d_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2), out);
}
inline Status depthwise_conv_output_desc(const DepthwiseConvAttributes& a,
                                         std::span<const TensorDesc> in, TensorDesc& out)
{
    return depthwise_conv_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                      out);
}
inline Status depthwise_transpose_conv2d_output_desc(
    const DepthwiseTransposeConv2DAttributes& a, std::span<const TensorDesc> in,
    TensorDesc& out)
{
    return depthwise_transpose_conv2d_output_desc(a, test::at(in, 0), test::at(in, 1),
                                                  test::at(in, 2), out);
}
inline Status transpose_conv2d_output_desc(const TransposeConv2DAttributes& a,
                                           std::span<const TensorDesc> in, TensorDesc& out)
{
    return transpose_conv2d_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                        out);
}
inline Status transpose_conv3d_output_desc(const TransposeConv3DAttributes& a,
                                           std::span<const TensorDesc> in, TensorDesc& out)
{
    return transpose_conv3d_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                        out);
}
inline Status linear_output_desc(const LinearAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return linear_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2), out);
}
inline Status matmul_output_desc(const MatMulAttributes& a, std::span<const TensorDesc> in,
                                 TensorDesc& out)
{
    return matmul_output_desc(a, test::at(in, 0), test::at(in, 1), test::at(in, 2), out);
}

// ---- shape queries: multi-output -------------------------------------------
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
    NonMaxSuppressionInputsDesc d;
    d.boxes = test::at(in, 0);
    d.scores = test::at(in, 1);
    d.max_output_boxes_per_class = test::at(in, 2);
    d.iou_threshold = test::at(in, 3);
    d.score_threshold = test::at(in, 4);
    return non_max_suppression_output_desc(a, d, indices, num_selected);
}

// ---- shape queries: named-input families -----------------------------------
inline Status attention_output_desc(std::span<const TensorDesc> in, TensorDesc& out)
{
    AttentionInputsDesc d;
    d.query = test::at(in, 0);
    d.key = test::at(in, 1);
    d.value = test::at(in, 2);
    d.attention_bias = test::at(in, 3);
    d.key_padding_mask = test::at(in, 4);
    d.head_sink = test::at(in, 5);
    d.cu_seqlens_q = test::at(in, 6);
    d.cu_seqlens_k = test::at(in, 7);
    d.output_gate = test::at(in, 8);
    return attention_output_desc(AttentionAttributes{}, d, out);
}
inline Status attention_output_desc(std::span<const TensorDesc> in, TensorDesc& out,
                                    const AttentionAttributes& attrs)
{
    AttentionInputsDesc d;
    d.query = test::at(in, 0);
    d.key = test::at(in, 1);
    d.value = test::at(in, 2);
    d.attention_bias = test::at(in, 3);
    d.key_padding_mask = test::at(in, 4);
    d.head_sink = test::at(in, 5);
    d.cu_seqlens_q = test::at(in, 6);
    d.cu_seqlens_k = test::at(in, 7);
    d.output_gate = test::at(in, 8);
    return attention_output_desc(attrs, d, out);
}
inline Status rope_output_desc(std::span<const TensorDesc> in, TensorDesc& out)
{
    RoPEInputsDesc d;
    d.input = test::at(in, 0);
    d.scale = test::at(in, 1);
    d.bias = test::at(in, 2);
    d.cos = test::at(in, 3);
    d.sin = test::at(in, 4);
    d.position_ids = test::at(in, 5);
    return rope_output_desc(RoPEAttributes{}, d, out);
}
inline Status rope_output_desc(std::span<const TensorDesc> in, TensorDesc& out,
                               const RoPEAttributes& attrs)
{
    RoPEInputsDesc d;
    d.input = test::at(in, 0);
    d.scale = test::at(in, 1);
    d.bias = test::at(in, 2);
    d.cos = test::at(in, 3);
    d.sin = test::at(in, 4);
    d.position_ids = test::at(in, 5);
    return rope_output_desc(attrs, d, out);
}
inline Status norm_output_desc(const NormAttributes& a, std::span<const TensorDesc> in,
                               TensorDesc& out)
{
    return norm_output_desc(a, test::norm_descs_from(in, a), out);
}
inline Status moe_output_desc(const MoEAttributes& a, std::span<const TensorDesc> in,
                              TensorDesc& out)
{
    MoEInputsDesc d;
    d.input = test::at(in, 0);
    d.router_probs = test::at(in, 1);
    d.fc1_experts_weights = test::at(in, 2);
    d.fc1_experts_bias = test::at(in, 3);
    d.fc2_experts_weights = test::at(in, 4);
    d.fc2_experts_bias = test::at(in, 5);
    d.fc3_experts_weights = test::at(in, 6);
    d.fc3_experts_bias = test::at(in, 7);
    d.router_weights = test::at(in, 8);
    return moe_output_desc(a, d, out);
}
inline Status multi_latent_attention_output_desc(const MultiLatentAttentionAttributes& a,
                                                 std::span<const TensorDesc> in,
                                                 TensorDesc& out)
{
    MultiLatentAttentionInputsDesc d;
    size_t i = 0;
    d.query = test::at(in, i++);
    d.key = test::at(in, i++);
    if (!a.absorbed) { d.value = test::at(in, i++); }
    d.attention_bias = test::at(in, i++);
    d.past_key = test::at(in, i++);
    if (!a.absorbed) { d.past_value = test::at(in, i++); }
    d.seqlens_k = test::at(in, i++);
    d.position_ids = test::at(in, i++);
    d.cu_seqlens_q = test::at(in, i++);
    d.cu_seqlens_k = test::at(in, i++);
    return multi_latent_attention_output_desc(a, d, out);
}
inline Status linear_attention_output_desc(const LinearAttentionAttributes& a,
                                           std::span<const TensorDesc> in, TensorDesc& out,
                                           TensorDesc& state)
{
    LinearAttentionInputsDesc d;
    d.query = test::at(in, 0);
    d.key = test::at(in, 1);
    d.value = test::at(in, 2);
    d.gate = test::at(in, 3);
    d.conv_weight = test::at(in, 4);
    d.beta = test::at(in, 5);
    return linear_attention_output_desc(a, d, out, state);
}

namespace test {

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

}  // namespace test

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

// ---- contract checks: the same positional lists ----------------------------
inline Status activation_validate(const ActivationAttributes& a,
                                  std::span<const TensorDesc> in,
                                  std::span<const TensorDesc> out)
{
    return activation_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status argminmax_validate(const ArgMinMaxAttributes& a,
                                 std::span<const TensorDesc> in,
                                 std::span<const TensorDesc> out)
{
    return argminmax_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status cast_validate(const CastAttributes& a, std::span<const TensorDesc> in,
                            std::span<const TensorDesc> out)
{
    return cast_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status clamp_validate(const ClampAttributes& a, std::span<const TensorDesc> in,
                             std::span<const TensorDesc> out)
{
    return clamp_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status cumsum_validate(const CumSumAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return cumsum_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status flatten_validate(const FlattenAttributes& a, std::span<const TensorDesc> in,
                               std::span<const TensorDesc> out)
{
    return flatten_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status pad_validate(const PadAttributes& a, std::span<const TensorDesc> in,
                           std::span<const TensorDesc> out)
{
    return pad_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status permute_validate(const PermuteAttributes& a, std::span<const TensorDesc> in,
                               std::span<const TensorDesc> out)
{
    return permute_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status space_to_depth_validate(const SpaceToDepthAttributes& a,
                                      std::span<const TensorDesc> in,
                                      std::span<const TensorDesc> out)
{
    return space_to_depth_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status pixel_shuffle_validate(const PixelShuffleAttributes& a,
                                     std::span<const TensorDesc> in,
                                     std::span<const TensorDesc> out)
{
    return pixel_shuffle_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status pool1d_validate(const Pool1DAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return pool1d_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status pooling_validate(const PoolingAttributes& a, std::span<const TensorDesc> in,
                               std::span<const TensorDesc> out)
{
    return pooling_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status reduce_validate(const ReduceAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return reduce_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status resize_validate(const ResizeAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return resize_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status slice_validate(const SliceAttributes& a, std::span<const TensorDesc> in,
                             std::span<const TensorDesc> out)
{
    return slice_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status softmax_validate(const SoftmaxAttributes& a, std::span<const TensorDesc> in,
                               std::span<const TensorDesc> out)
{
    return softmax_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status tile_validate(const TileAttributes& a, std::span<const TensorDesc> in,
                            std::span<const TensorDesc> out)
{
    return tile_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status expand_validate(const ExpandAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return expand_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status unary_validate(const UnaryAttributes& a, std::span<const TensorDesc> in,
                             std::span<const TensorDesc> out)
{
    return unary_validate(a, test::at(in, 0), test::at(out, 0));
}
inline Status quantize_linear_validate(const QuantLinearAttributes& a,
                                       std::span<const TensorDesc> in,
                                       std::span<const TensorDesc> out)
{
    return quantize_linear_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                    test::at(out, 0));
}
inline Status dequantize_linear_validate(const QuantLinearAttributes& a,
                                         std::span<const TensorDesc> in,
                                         std::span<const TensorDesc> out)
{
    return dequantize_linear_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                      test::at(out, 0));
}
inline Status compare_validate(const CompareAttributes& a, std::span<const TensorDesc> in,
                               std::span<const TensorDesc> out)
{
    return compare_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status logical_validate(const LogicalAttributes& a, std::span<const TensorDesc> in,
                               std::span<const TensorDesc> out)
{
    return logical_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status eltwise_validate(const EltwiseAttributes& a, std::span<const TensorDesc> in,
                               std::span<const TensorDesc> out)
{
    return eltwise_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status embed_validate(const EmbedAttributes& a, std::span<const TensorDesc> in,
                             std::span<const TensorDesc> out)
{
    return embed_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status gather_validate(const GatherAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return gather_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status gather_elements_validate(const GatherElementsAttributes& a,
                                       std::span<const TensorDesc> in,
                                       std::span<const TensorDesc> out)
{
    return gather_elements_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status gather_nd_validate(const GatherNDAttributes& a, std::span<const TensorDesc> in,
                                 std::span<const TensorDesc> out)
{
    return gather_nd_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status grid_sample_validate(const GridSampleAttributes& a,
                                   std::span<const TensorDesc> in,
                                   std::span<const TensorDesc> out)
{
    return grid_sample_validate(a, test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline Status scatter_elements_validate(const ScatterElementsAttributes& a,
                                        std::span<const TensorDesc> in,
                                        std::span<const TensorDesc> out)
{
    return scatter_elements_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                     test::at(out, 0));
}
inline Status scatter_nd_validate(const ScatterNDAttributes& a,
                                  std::span<const TensorDesc> in,
                                  std::span<const TensorDesc> out)
{
    return scatter_nd_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                               test::at(out, 0));
}
inline Status where_validate(const WhereAttributes& a, std::span<const TensorDesc> in,
                             std::span<const TensorDesc> out)
{
    return where_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                          test::at(out, 0));
}
inline Status roi_align_validate(const RoiAlignAttributes& a, std::span<const TensorDesc> in,
                                 std::span<const TensorDesc> out)
{
    return roi_align_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                              test::at(out, 0));
}
inline Status conv1d_validate(const Conv1DAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return conv1d_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                           test::at(out, 0));
}
inline Status conv2d_validate(const Conv2DAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return conv2d_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                           test::at(out, 0));
}
inline Status conv3d_validate(const Conv3DAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return conv3d_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                           test::at(out, 0));
}
inline Status depthwise_conv_validate(const DepthwiseConvAttributes& a,
                                      std::span<const TensorDesc> in,
                                      std::span<const TensorDesc> out)
{
    return depthwise_conv_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                   test::at(out, 0));
}
inline Status depthwise_transpose_conv2d_validate(
    const DepthwiseTransposeConv2DAttributes& a, std::span<const TensorDesc> in,
    std::span<const TensorDesc> out)
{
    return depthwise_transpose_conv2d_validate(a, test::at(in, 0), test::at(in, 1),
                                               test::at(in, 2), test::at(out, 0));
}
inline Status transpose_conv2d_validate(const TransposeConv2DAttributes& a,
                                        std::span<const TensorDesc> in,
                                        std::span<const TensorDesc> out)
{
    return transpose_conv2d_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                     test::at(out, 0));
}
inline Status transpose_conv3d_validate(const TransposeConv3DAttributes& a,
                                        std::span<const TensorDesc> in,
                                        std::span<const TensorDesc> out)
{
    return transpose_conv3d_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                     test::at(out, 0));
}
inline Status linear_validate(const LinearAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return linear_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                           test::at(out, 0));
}
inline Status matmul_validate(const MatMulAttributes& a, std::span<const TensorDesc> in,
                              std::span<const TensorDesc> out)
{
    return matmul_validate(a, test::at(in, 0), test::at(in, 1), test::at(in, 2),
                           test::at(out, 0));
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
    NonMaxSuppressionInputsDesc d;
    d.boxes = test::at(in, 0);
    d.scores = test::at(in, 1);
    d.max_output_boxes_per_class = test::at(in, 2);
    d.iou_threshold = test::at(in, 3);
    d.score_threshold = test::at(in, 4);
    return non_max_suppression_validate(a, d, test::at(out, 0), test::at(out, 1));
}
inline Status attention_validate(const AttentionAttributes& a,
                                 std::span<const TensorDesc> in,
                                 std::span<const TensorDesc> out)
{
    AttentionInputsDesc d;
    d.query = test::at(in, 0);
    d.key = test::at(in, 1);
    d.value = test::at(in, 2);
    d.attention_bias = test::at(in, 3);
    d.key_padding_mask = test::at(in, 4);
    d.head_sink = test::at(in, 5);
    d.cu_seqlens_q = test::at(in, 6);
    d.cu_seqlens_k = test::at(in, 7);
    d.output_gate = test::at(in, 8);
    return attention_validate(a, d, test::at(out, 0));
}
inline Status causal_attention_validate(const AttentionAttributes& a,
                                        std::span<const TensorDesc> in,
                                        std::span<const TensorDesc> out)
{
    CausalAttentionInputsDesc d;
    d.query = test::at(in, 0);
    d.k_cache = test::at(in, 1);
    d.v_cache = test::at(in, 2);
    d.kv_seqlens = test::at(in, 3);
    d.position_ids = test::at(in, 4);
    d.k_scale = test::at(in, 5);
    d.v_scale = test::at(in, 6);
    d.head_sink = test::at(in, 7);
    d.output_gate = test::at(in, 8);
    return causal_attention_validate(a, d, test::at(out, 0));
}
inline Status rope_validate(const RoPEAttributes& a, std::span<const TensorDesc> in,
                            std::span<const TensorDesc> out)
{
    RoPEInputsDesc d;
    d.input = test::at(in, 0);
    d.scale = test::at(in, 1);
    d.bias = test::at(in, 2);
    d.cos = test::at(in, 3);
    d.sin = test::at(in, 4);
    d.position_ids = test::at(in, 5);
    return rope_validate(a, d, test::at(out, 0));
}
inline Status norm_validate(const NormAttributes& a, std::span<const TensorDesc> in,
                            std::span<const TensorDesc> out)
{
    return norm_validate(a, test::norm_descs_from(in, a), test::at(out, 0));
}
inline Status moe_validate(const MoEAttributes& a, std::span<const TensorDesc> in,
                           std::span<const TensorDesc> out)
{
    MoEInputsDesc d;
    d.input = test::at(in, 0);
    d.router_probs = test::at(in, 1);
    d.fc1_experts_weights = test::at(in, 2);
    d.fc1_experts_bias = test::at(in, 3);
    d.fc2_experts_weights = test::at(in, 4);
    d.fc2_experts_bias = test::at(in, 5);
    d.fc3_experts_weights = test::at(in, 6);
    d.fc3_experts_bias = test::at(in, 7);
    d.router_weights = test::at(in, 8);
    return moe_validate(a, d, test::at(out, 0));
}
inline Status multi_latent_attention_validate(const MultiLatentAttentionAttributes& a,
                                              std::span<const TensorDesc> in,
                                              std::span<const TensorDesc> out)
{
    MultiLatentAttentionInputsDesc d;
    size_t i = 0;
    d.query = test::at(in, i++);
    d.key = test::at(in, i++);
    if (!a.absorbed) { d.value = test::at(in, i++); }
    d.attention_bias = test::at(in, i++);
    d.past_key = test::at(in, i++);
    if (!a.absorbed) { d.past_value = test::at(in, i++); }
    d.seqlens_k = test::at(in, i++);
    d.position_ids = test::at(in, i++);
    d.cu_seqlens_q = test::at(in, i++);
    d.cu_seqlens_k = test::at(in, i++);
    return multi_latent_attention_validate(a, d, test::at(out, 0));
}
inline Status linear_attention_validate(const LinearAttentionAttributes& a,
                                        std::span<const TensorDesc> in,
                                        std::span<const TensorDesc> out)
{
    LinearAttentionInputsDesc d;
    d.query = test::at(in, 0);
    d.key = test::at(in, 1);
    d.value = test::at(in, 2);
    d.gate = test::at(in, 3);
    d.conv_weight = test::at(in, 4);
    d.beta = test::at(in, 5);
    return linear_attention_validate(a, d, test::at(out, 0), test::at(out, 1));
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
inline bool activation_supports_inplace(std::span<const TensorDesc> in,
                                        std::span<const TensorDesc> out) noexcept
{
    return activation_supports_inplace(test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline bool cast_supports_inplace(std::span<const TensorDesc> in,
                                  std::span<const TensorDesc> out) noexcept
{
    return cast_supports_inplace(test::at(in, 0), test::at(out, 0));
}
inline bool clamp_supports_inplace(std::span<const TensorDesc> in,
                                   std::span<const TensorDesc> out) noexcept
{
    return clamp_supports_inplace(test::at(in, 0), test::at(out, 0));
}
inline bool cumsum_supports_inplace(std::span<const TensorDesc> in,
                                    std::span<const TensorDesc> out) noexcept
{
    return cumsum_supports_inplace(test::at(in, 0), test::at(out, 0));
}
inline bool softmax_supports_inplace(std::span<const TensorDesc> in,
                                     std::span<const TensorDesc> out) noexcept
{
    return softmax_supports_inplace(test::at(in, 0), test::at(out, 0));
}
inline bool unary_supports_inplace(std::span<const TensorDesc> in,
                                   std::span<const TensorDesc> out) noexcept
{
    return unary_supports_inplace(test::at(in, 0), test::at(out, 0));
}
inline bool eltwise_supports_inplace(std::span<const TensorDesc> in,
                                     std::span<const TensorDesc> out) noexcept
{
    return eltwise_supports_inplace(test::at(in, 0), test::at(in, 1), test::at(out, 0));
}
inline bool where_supports_inplace(std::span<const TensorDesc> in,
                                   std::span<const TensorDesc> out) noexcept
{
    return where_supports_inplace(test::at(in, 0), test::at(in, 1), test::at(in, 2),
                                  test::at(out, 0));
}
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
    RoPEInputsDesc d;
    d.input = test::at(in, 0);
    d.scale = test::at(in, 1);
    d.bias = test::at(in, 2);
    d.cos = test::at(in, 3);
    d.sin = test::at(in, 4);
    d.position_ids = test::at(in, 5);
    return rope_supports_inplace(d, test::at(out, 0), backend);
}

}  // namespace nnops
