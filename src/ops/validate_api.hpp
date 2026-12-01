#pragma once
/// @file validate_api.hpp
/// @brief The descriptor-only contract checks, for the test tree only.
///
/// The public surface carries `<op>()` and `<op>_output_desc()`: every compute
/// entry runs its own rules at the top, so a caller never has to invoke a
/// separate check and cannot forget to. These declarations exist so a test can
/// probe one rule directly with a hand-built descriptor, without a data buffer.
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

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

#include <span>

namespace nnops {

Status activation_validate(const ActivationAttributes& attrs,
                           std::span<const TensorDesc> inputs,
                           std::span<const TensorDesc> outputs);

Status argminmax_validate(const ArgMinMaxAttributes& attrs,
                          std::span<const TensorDesc> inputs,
                          std::span<const TensorDesc> outputs);

Status attention_validate(const AttentionAttributes& attrs,
                          std::span<const TensorDesc> inputs,
                          std::span<const TensorDesc> outputs);

Status causal_attention_validate(const AttentionAttributes& attrs,
                                 std::span<const TensorDesc> inputs,
                                 std::span<const TensorDesc> outputs);

Status cast_validate(const CastAttributes& attrs, std::span<const TensorDesc> inputs,
                     std::span<const TensorDesc> outputs);

Status clamp_validate(const ClampAttributes& attrs, std::span<const TensorDesc> inputs,
                      std::span<const TensorDesc> outputs);

Status compare_validate(const CompareAttributes& attrs, std::span<const TensorDesc> inputs,
                        std::span<const TensorDesc> outputs);

Status logical_validate(const LogicalAttributes& attrs, std::span<const TensorDesc> inputs,
                        std::span<const TensorDesc> outputs);

Status concat_validate(const ConcatAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status conv1d_validate(const Conv1DAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status conv2d_validate(const Conv2DAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status conv3d_validate(const Conv3DAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status cumsum_validate(const CumSumAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status depthwise_conv_validate(const DepthwiseConvAttributes& attrs,
                               std::span<const TensorDesc> inputs,
                               std::span<const TensorDesc> outputs);

Status depthwise_transpose_conv2d_validate(
    const DepthwiseTransposeConv2DAttributes& attrs, std::span<const TensorDesc> inputs,
    std::span<const TensorDesc> outputs);

Status eltwise_validate(const EltwiseAttributes& attrs, std::span<const TensorDesc> inputs,
                        std::span<const TensorDesc> outputs);

Status embed_validate(const EmbedAttributes& attrs, std::span<const TensorDesc> inputs,
                      std::span<const TensorDesc> outputs);

Status flatten_validate(const FlattenAttributes& attrs, std::span<const TensorDesc> inputs,
                        std::span<const TensorDesc> outputs);

Status gather_validate(const GatherAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status gather_elements_validate(const GatherElementsAttributes& attrs,
                                std::span<const TensorDesc> inputs,
                                std::span<const TensorDesc> outputs);

Status gather_nd_validate(const GatherNDAttributes& attrs, std::span<const TensorDesc> inputs,
                          std::span<const TensorDesc> outputs);

Status grid_sample_validate(const GridSampleAttributes& attrs,
                            std::span<const TensorDesc> inputs,
                            std::span<const TensorDesc> outputs);

Status gru_validate(const GruAttributes& attrs, std::span<const TensorDesc> inputs,
                    std::span<const TensorDesc> outputs);

Status linear_validate(const LinearAttributes& attrs,
                       std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status linear_attention_validate(const LinearAttentionAttributes& attrs,
                                 std::span<const TensorDesc> inputs,
                                 std::span<const TensorDesc> outputs);

Status lstm_validate(const LstmAttributes& attrs, std::span<const TensorDesc> inputs,
                     std::span<const TensorDesc> outputs);

Status matmul_validate(const MatMulAttributes& attrs,
                       std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status moe_validate(const MoEAttributes& attrs, std::span<const TensorDesc> inputs,
                    std::span<const TensorDesc> outputs);

Status multi_latent_attention_validate(const MultiLatentAttentionAttributes& attrs,
                                       std::span<const TensorDesc> inputs,
                                       std::span<const TensorDesc> outputs);

Status non_max_suppression_validate(const NonMaxSuppressionAttributes& attrs,
                                    std::span<const TensorDesc> inputs,
                                    std::span<const TensorDesc> outputs);

Status norm_validate(const NormAttributes& attrs,
                     std::span<const TensorDesc> inputs,
                     std::span<const TensorDesc> outputs);

Status pad_validate(const PadAttributes& attrs, std::span<const TensorDesc> inputs,
                    std::span<const TensorDesc> outputs);

Status permute_validate(const PermuteAttributes& attrs, std::span<const TensorDesc> inputs,
                        std::span<const TensorDesc> outputs);

Status space_to_depth_validate(const SpaceToDepthAttributes& attrs,
                               std::span<const TensorDesc> inputs,
                               std::span<const TensorDesc> outputs);

Status pixel_shuffle_validate(const PixelShuffleAttributes& attrs,
                              std::span<const TensorDesc> inputs,
                              std::span<const TensorDesc> outputs);

Status pool1d_validate(const Pool1DAttributes& attrs,
                       std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status pooling_validate(const PoolingAttributes& attrs,
                        std::span<const TensorDesc> inputs,
                        std::span<const TensorDesc> outputs);

Status quantize_linear_validate(const QuantLinearAttributes& attrs,
                                std::span<const TensorDesc> inputs,
                                std::span<const TensorDesc> outputs);

Status dequantize_linear_validate(const QuantLinearAttributes& attrs,
                                  std::span<const TensorDesc> inputs,
                                  std::span<const TensorDesc> outputs);

Status reduce_validate(const ReduceAttributes& attrs,
                       std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status resize_validate(const ResizeAttributes& attrs,
                       std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status rnn_validate(const RnnAttributes& attrs, std::span<const TensorDesc> inputs,
                    std::span<const TensorDesc> outputs);

Status roi_align_validate(const RoiAlignAttributes& attrs,
                          std::span<const TensorDesc> inputs,
                          std::span<const TensorDesc> outputs);

Status rope_validate(const RoPEAttributes& attrs, std::span<const TensorDesc> inputs,
                     std::span<const TensorDesc> outputs);

Status scatter_elements_validate(const ScatterElementsAttributes& attrs,
                                 std::span<const TensorDesc> inputs,
                                 std::span<const TensorDesc> outputs);

Status scatter_nd_validate(const ScatterNDAttributes& attrs,
                           std::span<const TensorDesc> inputs,
                           std::span<const TensorDesc> outputs);

Status slice_validate(const SliceAttributes& attrs, std::span<const TensorDesc> inputs,
                      std::span<const TensorDesc> outputs);

Status softmax_validate(const SoftmaxAttributes& attrs,
                        std::span<const TensorDesc> inputs,
                        std::span<const TensorDesc> outputs);

Status split_validate(const SplitAttributes& attrs, std::span<const TensorDesc> inputs,
                      std::span<const TensorDesc> outputs);

Status tile_validate(const TileAttributes& attrs, std::span<const TensorDesc> inputs,
                     std::span<const TensorDesc> outputs);

Status expand_validate(const ExpandAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status topk_validate(const TopKAttributes& attrs, std::span<const TensorDesc> inputs,
                     std::span<const TensorDesc> outputs);

Status transpose_conv2d_validate(const TransposeConv2DAttributes& attrs,
                                 std::span<const TensorDesc> inputs,
                                 std::span<const TensorDesc> outputs);

Status transpose_conv3d_validate(const TransposeConv3DAttributes& attrs,
                                 std::span<const TensorDesc> inputs,
                                 std::span<const TensorDesc> outputs);

Status unary_validate(const UnaryAttributes& attrs, std::span<const TensorDesc> inputs,
                      std::span<const TensorDesc> outputs);

Status where_validate(const WhereAttributes& attrs, std::span<const TensorDesc> inputs,
                      std::span<const TensorDesc> outputs);

}  // namespace nnops
