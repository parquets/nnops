#pragma once
/// @file reduce.hpp
/// @brief Reduce operator — reduce a tensor over one or more axes.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/detail/small_vector.hpp"
#include <cstdint>
#include <span>

namespace nnops {

enum class ReduceType : uint8_t {
    Sum,
    Min,
    Max,
    Mean,  ///< arithmetic mean (sum / count)
};

struct ReduceAttributes {
    ReduceType type = ReduceType::Sum;

    /// Axes to reduce over; negative values wrap from the end. An empty set
    /// means every axis (the ONNX Reduce* default), unless
    /// `noop_with_empty_axes` turns that into a copy.
    detail::SmallVector<int64_t, TensorDesc::kMaxRank> axes;

    /// If true, each reduced axis is kept as a size-1 dimension.
    bool keepdims = false;

    /// ONNX opset-18 semantics: with an empty `axes`, pass the input through
    /// unchanged instead of reducing every axis.
    bool noop_with_empty_axes = false;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; the reduced axes are dropped, or kept as size 1 when
/// `keepdims`, through the ONNX opset-18 noop rule.
Status reduce_output_desc(const ReduceAttributes& attrs,
                          std::span<const TensorDesc> inputs, TensorDesc& out);

/// Execute.
Status reduce(const ReduceAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx = {});

}  // namespace nnops
