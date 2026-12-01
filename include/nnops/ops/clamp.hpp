#pragma once
/// @file clamp.hpp
/// @brief Element-wise clamp to [min, max].
///
/// output[i] = max(min_val, min(max_val, input[i])). Any shape, rank or layout,
/// processed a row at a time by row stride; output matches input.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

/// Attributes for the Clamp operator.
struct ClampAttributes {
    float min_val = -std::numeric_limits<float>::infinity();
    float max_val = std::numeric_limits<float>::infinity();

    /// Accumulate into the existing output instead of overwriting.
    bool add_to = false;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status clamp_output_desc(const ClampAttributes& attrs, std::span<const TensorDesc> inputs,
                         TensorDesc& out);

/// Execute; the backend is ctx.backend.
Status clamp(const ClampAttributes& attrs, TensorView& out, TensorView input,
             const ComputeContext& ctx = {});

/// In-place contract: the CPU kernels read before they store.
bool clamp_supports_inplace(std::span<const TensorDesc> inputs,
                            std::span<const TensorDesc> outputs) noexcept;

}  // namespace nnops
