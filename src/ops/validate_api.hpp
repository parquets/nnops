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

Status activation_validate(const ActivationAttributes& attrs, const TensorDesc& input,
                           const TensorDesc& slope_desc, const TensorDesc& out);

Status argminmax_validate(const ArgMinMaxAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& out);

Status attention_validate(const AttentionAttributes& attrs, const AttentionInputsDesc& in,
                          const TensorDesc& out);

Status causal_attention_validate(const AttentionAttributes& attrs,
                                 const CausalAttentionInputsDesc& in, const TensorDesc& out);

Status cast_validate(const CastAttributes& attrs, const TensorDesc& input,
                     const TensorDesc& out);

Status clamp_validate(const ClampAttributes& attrs, const TensorDesc& input,
                      const TensorDesc& out);

Status compare_validate(const CompareAttributes& attrs, const TensorDesc& a_desc,
                        const TensorDesc& b_desc, const TensorDesc& out);

Status logical_validate(const LogicalAttributes& attrs, const TensorDesc& a_desc,
                        const TensorDesc& b_desc, const TensorDesc& out);

Status concat_validate(const ConcatAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs);

Status conv1d_validate(const Conv1DAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& weight, const TensorDesc& bias,
                       const TensorDesc& out);

Status conv2d_validate(const Conv2DAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& weight, const TensorDesc& bias,
                       const TensorDesc& out);

Status conv3d_validate(const Conv3DAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& weight, const TensorDesc& bias,
                       const TensorDesc& out);

Status cumsum_validate(const CumSumAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& out);

Status depthwise_conv_validate(const DepthwiseConvAttributes& attrs, const TensorDesc& input,
                               const TensorDesc& weight, const TensorDesc& bias,
                               const TensorDesc& out);

Status depthwise_transpose_conv2d_validate(const DepthwiseTransposeConv2DAttributes& attrs,
                                           const TensorDesc& input,
                                           const TensorDesc& weight_desc,
                                           const TensorDesc& bias_desc, const TensorDesc& out);

Status eltwise_validate(const EltwiseAttributes& attrs, const TensorDesc& a_desc,
                        const TensorDesc& b_desc, const TensorDesc& out);

Status embed_validate(const EmbedAttributes& attrs, const TensorDesc& weight_desc,
                      const TensorDesc& indices_desc, const TensorDesc& out_desc);

Status flatten_validate(const FlattenAttributes& attrs, const TensorDesc& input,
                        const TensorDesc& out);

Status gather_validate(const GatherAttributes& attrs, const TensorDesc& data_desc,
                       const TensorDesc& indices, const TensorDesc& out);

Status gather_elements_validate(const GatherElementsAttributes& attrs,
                                const TensorDesc& data_desc, const TensorDesc& indices_desc,
                                const TensorDesc& out);

Status gather_nd_validate(const GatherNDAttributes& attrs, const TensorDesc& data_desc,
                          const TensorDesc& indices_desc, const TensorDesc& out);

Status grid_sample_validate(const GridSampleAttributes& attrs, const TensorDesc& input,
                            const TensorDesc& grid, const TensorDesc& out);

Status gru_validate(const GruAttributes& attrs, const RecurrentInputsDesc& in,
                    const TensorDesc& y, const TensorDesc& y_h);

Status linear_validate(const LinearAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& weight, const TensorDesc& bias,
                       const TensorDesc& out);

Status linear_attention_validate(const LinearAttentionAttributes& attrs,
                                 const LinearAttentionInputsDesc& in, const TensorDesc& out,
                                 const TensorDesc& state);

Status lstm_validate(const LstmAttributes& attrs, const RecurrentInputsDesc& in,
                     const TensorDesc& y, const TensorDesc& y_h, const TensorDesc& y_c);

Status matmul_validate(const MatMulAttributes& attrs, const TensorDesc& a_desc,
                       const TensorDesc& b_desc, const TensorDesc& bias_desc,
                       const TensorDesc& out);

Status moe_validate(const MoEAttributes&, const MoEInputsDesc& in, const TensorDesc& out);

Status multi_latent_attention_validate(const MultiLatentAttentionAttributes& attrs,
                                       const MultiLatentAttentionInputsDesc& in,
                                       const TensorDesc& out_desc);

Status non_max_suppression_validate(const NonMaxSuppressionAttributes& attrs,
                                    const NonMaxSuppressionInputsDesc& in,
                                    const TensorDesc& indices, const TensorDesc& num_selected);

Status norm_validate(const NormAttributes& attrs, const NormInputsDesc& in,
                     const TensorDesc& out);

Status pad_validate(const PadAttributes& attrs, const TensorDesc& input,
                    const TensorDesc& out);

Status permute_validate(const PermuteAttributes& attrs, const TensorDesc& input,
                        const TensorDesc& out_desc);

Status space_to_depth_validate(const SpaceToDepthAttributes& attrs, const TensorDesc& input,
                               const TensorDesc& out);

Status pixel_shuffle_validate(const PixelShuffleAttributes& attrs, const TensorDesc& input,
                              const TensorDesc& out);

Status pool1d_validate(const Pool1DAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& out);

Status pooling_validate(const PoolingAttributes& attrs, const TensorDesc& input,
                        const TensorDesc& out);

Status quantize_linear_validate(const QuantLinearAttributes& attrs, const TensorDesc& input,
                                const TensorDesc& scale, const TensorDesc& zero_point,
                                const TensorDesc& out);

Status dequantize_linear_validate(const QuantLinearAttributes& attrs, const TensorDesc& input,
                                  const TensorDesc& scale, const TensorDesc& zero_point,
                                  const TensorDesc& out);

Status reduce_validate(const ReduceAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& out);

Status resize_validate(const ResizeAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& out);

Status rnn_validate(const RnnAttributes& attrs, const RecurrentInputsDesc& in,
                    const TensorDesc& y, const TensorDesc& y_h);

Status roi_align_validate(const RoiAlignAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& rois_desc, const TensorDesc& batch,
                          const TensorDesc& out);

Status rope_validate(const RoPEAttributes& attrs, const RoPEInputsDesc& in,
                     const TensorDesc& out);

Status scatter_elements_validate(const ScatterElementsAttributes& attrs,
                                 const TensorDesc& data_desc, const TensorDesc& indices_desc,
                                 const TensorDesc& updates_desc, const TensorDesc& out);

Status scatter_nd_validate(const ScatterNDAttributes& attrs, const TensorDesc& data_desc,
                           const TensorDesc& indices_desc, const TensorDesc& updates_desc,
                           const TensorDesc& out);

Status slice_validate(const SliceAttributes& attrs, const TensorDesc& input,
                      const TensorDesc& out_desc);

Status softmax_validate(const SoftmaxAttributes& attrs, const TensorDesc& input,
                        const TensorDesc& out);

Status split_validate(const SplitAttributes& attrs, const TensorDesc& input,
                      std::span<const TensorDesc> outs);

Status tile_validate(const TileAttributes& attrs, const TensorDesc& input,
                     const TensorDesc& out);

Status expand_validate(const ExpandAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& out);

Status topk_validate(const TopKAttributes& attrs, const TensorDesc& input,
                     const TensorDesc& values, const TensorDesc& indices);

Status transpose_conv2d_validate(const TransposeConv2DAttributes& attrs,
                                 const TensorDesc& input, const TensorDesc& weight,
                                 const TensorDesc& bias, const TensorDesc& out);

Status transpose_conv3d_validate(const TransposeConv3DAttributes& attrs,
                                 const TensorDesc& input, const TensorDesc& weight,
                                 const TensorDesc& bias, const TensorDesc& out);

Status unary_validate(const UnaryAttributes& attrs, const TensorDesc& input,
                      const TensorDesc& out);

Status where_validate(const WhereAttributes& attrs, const TensorDesc& cond_desc,
                      const TensorDesc& x_desc, const TensorDesc& y_desc,
                      const TensorDesc& out);

}  // namespace nnops
