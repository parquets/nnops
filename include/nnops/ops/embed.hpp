#pragma once
/// @file embed.hpp
/// @brief Embed operator — embedding table lookup (gather).
///
/// output[...] = weight[clamp(indices[...], 0, V-1)], V = weight.shape(0), with
/// D following the index shape.
///
/// An f32/f16 weight is copied row by row. An s8/u8 weight is dequantized per
/// row straight into the f32 or f16 output in one pass, so the op needs no
/// workspace. Only per-row quantization applies: PerToken, or PerChannel on a
/// 2D [V, D] weight (axis 0 is the vocab entry, so it is the same thing);
/// PerTensor is rejected.
///
/// Reads a dense weight and dense indices.
///
///   inputs[0] weight   [V, D]       f32 | f16 | s8 | u8
///   inputs[1] indices  [...]        s64 | s32
///   outputs[0] output  [<indices dims>, D]
///                      the weight's dtype, f32 or f16 when the weight is int

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct EmbedAttributes {
    // Reserved for future: float scale, int64_t padding_idx, etc.
};

Status embed_output_desc(const EmbedAttributes& attrs, const TensorDesc& weight,
                         const TensorDesc& indices, TensorDesc& out);
/// `weight` first, `indices` second; a quantized weight must carry its
/// per-row QuantParams on the view (checked at compute time).
Status embed(const EmbedAttributes& attrs, TensorView& out, TensorView weight,
             TensorView indices, const ComputeContext& ctx = {});

}  // namespace nnops
