#pragma once
/// @file tile.hpp
/// @brief Tile and Expand — the two ways to repeat a tensor.
///
/// Tile repeats each axis `repeats[d]` times, so out.dims = in.dims * repeats.
/// Expand broadcasts the input to a target shape under NumPy rules: the target
/// is right-aligned, a size-1 (or missing) input axis repeats, and every other
/// axis must match the target exactly. Both are element copies.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace nnops {

struct TileAttributes {
    /// One repeat count per input axis, in order.
    std::vector<int64_t> repeats;
};

Status tile_output_desc(const TileAttributes& attrs, std::span<const TensorDesc> inputs,
                        TensorDesc& out);
Status tile(const TileAttributes& attrs, TensorView& out, TensorView input,
            const ComputeContext& ctx = {});

struct ExpandAttributes {
    /// Target shape; a negative entry means "same as the input axis there".
    std::vector<int64_t> shape;
};

Status expand_output_desc(const ExpandAttributes& attrs, std::span<const TensorDesc> inputs,
                          TensorDesc& out);
Status expand(const ExpandAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx = {});

}  // namespace nnops
