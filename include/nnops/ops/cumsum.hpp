#pragma once
/// @file cumsum.hpp
/// @brief Cumulative sum along one axis.
///
/// inclusive: out[i] = sum(in[0..i]); exclusive: out[0] = 0, out[i] =
/// sum(in[0..i-1]). reverse walks from the last element backward. Input rank
/// >= 1; output has the input's shape.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

/// Attributes for the CumSum operator.
struct CumSumAttributes {
    bool exclusive = false;
    bool reverse = false;
    int64_t axis = 0;
};

/// ---- functional API -------------------------------------------------------

Status cumsum_output_desc(const CumSumAttributes& attrs, const TensorDesc& input,
                          TensorDesc& out);
Status cumsum(const CumSumAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx = {});

/// In-place contract: the CPU inclusive kernels read before they store; the
/// exclusive kernel writes the running sum before loading the current element
/// (so exclusive in-place is not safe, though this predicate does not see
/// `exclusive`).
bool cumsum_supports_inplace(const TensorDesc& input, const TensorDesc& out) noexcept;

}  // namespace nnops
