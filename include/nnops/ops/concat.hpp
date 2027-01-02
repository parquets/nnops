#pragma once
/// @file concat.hpp
/// @brief Concatenate N tensors along one axis.
///
/// N >= 2. All inputs share rank, dtype and layout; every non-axis dimension
/// must match, and the output axis dimension is their sum. Layout-agnostic:
/// every layout is walked by its logical axis; f32, f16 (bf16 where carried),
/// s8, u8, s32 and s64.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

/// Attributes for the Concat operator.
struct ConcatAttributes {
    /// Axis; negative values wrap from the end.
    int64_t axis = -1;
};

/// ---- functional API -------------------------------------------------------

Status concat_output_desc(const ConcatAttributes& attrs, std::span<const TensorDesc> inputs,
                          TensorDesc& out);
/// Execute over N >= 2 inputs; the backend is ctx.backend.
Status concat(const ConcatAttributes& attrs, TensorView& out,
              std::span<const TensorView> inputs, const ComputeContext& ctx = {});

}  // namespace nnops
