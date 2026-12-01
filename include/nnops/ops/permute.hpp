#pragma once
/// @file permute.hpp
/// @brief Permute operator — dimension reordering (transpose).
///
/// Equivalent to `np.transpose()` / `torch.permute()`, with
/// output.shape[i] = input.shape[perm[i]]. Dense layout only; packed layouts
/// must be dense.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/detail/small_vector.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct PermuteAttributes {
    /// perm[i] is the input dim mapped to output dim i; one entry per rank.
    detail::SmallVector<int64_t, TensorDesc::kMaxRank> perm;
};

Status permute_output_desc(const PermuteAttributes& attrs, std::span<const TensorDesc> inputs,
                           TensorDesc& out);
Status permute(const PermuteAttributes& attrs, TensorView& out, TensorView input,
               const ComputeContext& ctx = {});

}  // namespace nnops
