#pragma once
/// @file slice.hpp
/// @brief Slice operator — extract a sub-tensor along specified axes.
///
/// Equivalent to numpy/torch `x[start:end:step, ...]` on the listed axes
/// (positive steps only); unlisted axes are kept in full. For each listed axis
/// the output dim is ceil((end - start) / step) after clamping to the input
/// extent (0 when end <= start). Logical order.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/detail/small_vector.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct SliceAttributes {
    /// Start index per listed axis (inclusive).
    detail::SmallVector<int64_t, TensorDesc::kMaxRank> starts;

    /// End index per listed axis (exclusive).
    detail::SmallVector<int64_t, TensorDesc::kMaxRank> ends;

    /// Axes to slice; unlisted axes are kept whole.
    detail::SmallVector<int64_t, TensorDesc::kMaxRank> axes;

    /// Step per listed axis (>= 1). Default: all 1.
    detail::SmallVector<int64_t, TensorDesc::kMaxRank> steps;
};

/// output = input[starts[0]:ends[0]:steps[0], ...] along the listed axes.
Status slice_output_desc(const SliceAttributes& attrs, const TensorDesc& input,
                         TensorDesc& out);
Status slice(const SliceAttributes& attrs, TensorView& out, TensorView input,
             const ComputeContext& ctx = {});

}  // namespace nnops
