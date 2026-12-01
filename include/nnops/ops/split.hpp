#pragma once
/// @file split.hpp
/// @brief Split — one tensor into N slices along an axis.
///
/// `split` gives the slice lengths; when empty, `num_outputs` equal slices are
/// taken and the axis must divide evenly. The slices cover the axis in order, so
/// their lengths sum to it. Each output is a plain copy of a contiguous axis
/// region. Logical order.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace nnops {

struct SplitAttributes {
    int64_t axis = 0;  ///< negative values wrap

    /// Slice lengths; empty means equal slices sized by num_outputs.
    std::vector<int64_t> split;

    /// Output count when `split` is empty (ONNX's num_outputs).
    int64_t num_outputs = 0;

    /// The number of outputs the attributes describe: split.size(), else
    /// num_outputs.
    int64_t output_count() const noexcept {
        return split.empty() ? num_outputs : static_cast<int64_t>(split.size());
    }
};

/// ---- functional API -------------------------------------------------------

/// Fill every entry of `outs` (whose size must equal attrs.output_count()) with
/// one slice descriptor. Descriptor-only; no allocation, no data read.
Status split_output_desc(const SplitAttributes& attrs, std::span<const TensorDesc> inputs,
                         std::span<TensorDesc> outs);
/// Execute into the caller's N output views.
Status split(const SplitAttributes& attrs, std::span<TensorView> outputs, TensorView input,
             const ComputeContext& ctx = {});

}  // namespace nnops
