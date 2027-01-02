#pragma once
/// @file scatter.hpp
/// @brief ScatterElements (ONNX Scatter) and ScatterND — write updates into a
///        copy of data at indices.
///
/// Both start from a copy of `data`, so an index that is visited twice keeps the
/// last write under Reduction::None (concurrent duplicates are unordered) and
/// accumulates under Add/Mul. Indices are s64/s32 and may be negative,
/// wrapping from the end of the axis (ScatterElements) or of each axis the
/// tuple addresses (ScatterND); an index outside the wrapped range returns
/// Status::invalid_argument (CUDA clamps instead when index validation is
/// disabled or the stream is capturing). Data may be f32/f16 (bf16 where
/// carried), s8/u8/s32/s64.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

enum class ScatterReduction : uint8_t {
    None,
    Add,
    Mul,
};

/// ScatterElements: indices and updates share one shape; each writes
/// out[.., idx[..], ..] along `axis`.
struct ScatterElementsAttributes {
    int64_t axis = 0;
    ScatterReduction reduction = ScatterReduction::None;
};

Status scatter_elements_output_desc(const ScatterElementsAttributes& attrs,
                                    const TensorDesc& data, const TensorDesc& indices,
                                    const TensorDesc& updates, TensorDesc& out);
Status scatter_elements(const ScatterElementsAttributes& attrs, TensorView& out, TensorView data,
                        TensorView indices, TensorView updates, const ComputeContext& ctx = {});

/// ScatterND: indices' last axis is a tuple of K, updates address the slice
/// data[tuple..., :]; updates = indices[:-1] + data[K:].
struct ScatterNDAttributes {
    ScatterReduction reduction = ScatterReduction::None;
};

Status scatter_nd_output_desc(const ScatterNDAttributes& attrs, const TensorDesc& data,
                              const TensorDesc& indices, const TensorDesc& updates,
                              TensorDesc& out);
Status scatter_nd(const ScatterNDAttributes& attrs, TensorView& out, TensorView data,
                  TensorView indices, TensorView updates, const ComputeContext& ctx = {});

}  // namespace nnops
