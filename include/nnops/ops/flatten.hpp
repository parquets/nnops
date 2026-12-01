#pragma once
/// @file flatten.hpp
/// @brief Flatten operator — any layout to dense contiguous data.
///
/// The counterpart of `np.ascontiguousarray()` / `.contiguous()`: the logical
/// element order is preserved and pitch padding removed, so the output is a
/// dense tensor in logical order with the input's shape and dtype. Inputs may
/// be dense or spatial (NHWC/NDHWC), 2D or 3D, padded or not; f32 and f16.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <span>

namespace nnops {

struct FlattenAttributes {
    // Reserved for future options (e.g. flatten_to_1d, target_dtype).
};

Status flatten_output_desc(const FlattenAttributes& attrs, std::span<const TensorDesc> inputs,
                           TensorDesc& out);
Status flatten(const FlattenAttributes& attrs, TensorView& out, TensorView input,
               const ComputeContext& ctx = {});

}  // namespace nnops
