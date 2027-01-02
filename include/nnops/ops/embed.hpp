#pragma once
/// @file embed.hpp
/// @brief Embed operator — embedding table lookup (gather).
///
/// output[...] = weight[clamp(indices[...], 0, V-1)], V = weight.shape(0), with
/// D following the index shape.
///
/// An f32/f16 (or bf16 where the backend carries it) weight is copied row by
/// row. An s8/u8 weight is dequantized per row straight into an fp output
/// (f32/f16, or bf16 where carried) in one pass, with no intermediate row
/// buffer (the CUDA route stages the per-row parameters once per call). A
/// block-packed q4_0/q4_1/q8_0 table (D a multiple of 32) decodes each row's
/// blocks into an f16 output. Only per-row quantization applies to s8/u8:
/// PerToken, or PerChannel on a 2D [V, D] weight (axis 0 is the vocab entry,
/// so it is the same thing); PerTensor is not supported: CUDA returns
/// unsupported, while the CPU route only asserts it in debug builds and its
/// release path assumes per-row parameters.
///
/// The weight is read as [V, D] rows by its row pitch; indices are read flat.
///
///   inputs[0] weight   [V, D]       f32 | f16 | bf16 | s8 | u8 |
///                                    q4_0 | q4_1 | q8_0
///   inputs[1] indices  [...]        s64 | s32
///   outputs[0] output  [<indices dims>, D]
///                      the weight's fp dtype; f32/f16 (or bf16 where carried)
///                      for s8/u8; f16 for block-packed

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
