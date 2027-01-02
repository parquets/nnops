#pragma once
/// @file where.hpp
/// @brief Where — select from x or y per element by a condition.
///
/// The condition broadcasts against x and y under the NumPy rules (all three
/// share one output shape). A condition element is true when its byte is
/// nonzero; the condition is u8/s8, the branches and the output share one dtype
/// (f32/f16, bf16 where carried, s8/u8/s32/s64).

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct WhereAttributes {
};

/// Output descriptor: the broadcast of cond, x and y (x's dtype).
Status where_output_desc(const WhereAttributes& attrs, const TensorDesc& cond,
                         const TensorDesc& x, const TensorDesc& y, TensorDesc& out);
Status where(const WhereAttributes& attrs, TensorView& out, TensorView cond, TensorView x,
             TensorView y, const ComputeContext& ctx = {});

/// In-place contract: the CPU kernels read before they store.
bool where_supports_inplace(const TensorDesc& cond, const TensorDesc& x, const TensorDesc& y,
                            const TensorDesc& out) noexcept;

}  // namespace nnops
