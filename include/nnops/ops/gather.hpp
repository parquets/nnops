#pragma once
/// @file gather.hpp
/// @brief Gather family — Gather (one axis, any index shape), GatherElements
///        (one element per index, indices and data the same rank) and GatherND
///        (an index tuple into the leading axes).
///
/// Indices are s64 or s32 and may be negative, wrapping from the end of the
/// gathered axis; an index outside the wrapped range returns
/// Status::invalid_argument (CUDA clamps instead when index validation is
/// disabled or the stream is capturing). Data may be f32/f16, bf16 where
/// carried, s8/u8/s32/s64 — a gather moves elements without touching them.
/// Logical order.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

/// Gather: output = data[..., indices[...], ...] along `axis`; the index shape
/// replaces the gathered axis, so out.rank = data.rank - 1 + indices.rank.
struct GatherAttributes {
    int64_t axis = 0;  ///< negative values wrap
};

Status gather_output_desc(const GatherAttributes& attrs, const TensorDesc& data,
                          const TensorDesc& indices, TensorDesc& out);
Status gather(const GatherAttributes& attrs, TensorView& out, TensorView data,
              TensorView indices, const ComputeContext& ctx = {});

/// GatherElements: same rank on both sides; the output takes the indices' shape
/// and out[i] = data[i with idx[i] swapped in at `axis`].
struct GatherElementsAttributes {
    int64_t axis = 0;
};

Status gather_elements_output_desc(const GatherElementsAttributes& attrs,
                                   const TensorDesc& data, const TensorDesc& indices,
                                   TensorDesc& out);
Status gather_elements(const GatherElementsAttributes& attrs, TensorView& out, TensorView data,
                       TensorView indices, const ComputeContext& ctx = {});

/// GatherND: indices' last axis is a tuple of length K read into data's axes
/// [batch_dims, batch_dims+K); out = indices[:-1] + data[batch_dims+K:].
struct GatherNDAttributes {
    int64_t batch_dims = 0;
};

Status gather_nd_output_desc(const GatherNDAttributes& attrs, const TensorDesc& data,
                             const TensorDesc& indices, TensorDesc& out);
Status gather_nd(const GatherNDAttributes& attrs, TensorView& out, TensorView data,
                 TensorView indices, const ComputeContext& ctx = {});

}  // namespace nnops
