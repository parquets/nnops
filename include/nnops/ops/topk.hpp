#pragma once
/// @file topk.hpp
/// @brief TopK operator — top-k (or bottom-k) values and indices along an axis.
///
/// Dense and spatial layouts, f32/f16 (bf16 where carried) input. Two outputs:
/// Values (same dtype, axis dim replaced by k) and Indices (int64, same shape
/// as Values).

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

/// Whether to select the largest or smallest values.
enum class TopKType : uint8_t {
    Max,
    Min,
};

struct TopKAttributes {
    TopKType type = TopKType::Max;

    /// Axis along which to select (negative values wrap; default last).
    int64_t axis = -1;

    /// Number of top elements to select (1 <= k <= the axis length).
    int64_t k = 1;

    /// If true, Values are sorted (descending for Max, ascending for Min).
    bool sorted = true;
};

/// ---- functional API -------------------------------------------------------

/// Both output descriptors in one query: Values carry the input dtype with the
/// axis dim replaced by k, Indices are s64 in the same shape.
Status topk_output_desc(const TopKAttributes& attrs, const TensorDesc& input,
                        TensorDesc& values, TensorDesc& indices);

/// Execute; the two outputs are listed directly.
Status topk(const TopKAttributes& attrs, TensorView& values, TensorView& indices,
            TensorView input, const ComputeContext& ctx = {});

}  // namespace nnops
