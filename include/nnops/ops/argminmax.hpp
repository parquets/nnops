#pragma once
/// @file argminmax.hpp
/// @brief ArgMax / ArgMin — index of the max/min along one axis.
///
/// Returns the index as int64, with optional keepdims. The walk reads the axis
/// stride and the strides of the dims around it, so any layout works — dense,
/// NHWC/NDHWC, or a padded pitch. f32/f16 (and bf16 where carried).

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

/// Operation type for arg reduction.
enum class ArgMinMaxType : uint8_t {
    Max,
    Min,
};

/// Attributes shared by argmax() and argmin().
struct ArgMinMaxAttributes {
    /// The comparison direction. argmax()/argmin() stamp it from their names;
    /// argminmax() reads it as given.
    ArgMinMaxType type = ArgMinMaxType::Max;

    /// Axis; negative values wrap from the end.
    int64_t axis = 0;

    /// Keep the reduced axis as size 1.
    bool keepdims = false;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor: the axis dim becomes the index (s64), dropped or kept as
/// size 1 per `keepdims`.
Status argminmax_output_desc(const ArgMinMaxAttributes& attrs, const TensorDesc& input,
                             TensorDesc& out);

/// Execute with `attrs.type` selecting the comparison direction.
Status argminmax(const ArgMinMaxAttributes& attrs, TensorView& out, TensorView input,
                 const ComputeContext& ctx = {});

/// The two named reductions; they stamp the type and forward to argminmax().
Status argmax(const ArgMinMaxAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx = {});
Status argmin(const ArgMinMaxAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx = {});

}  // namespace nnops
