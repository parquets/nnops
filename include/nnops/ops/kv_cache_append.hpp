#pragma once
/// @file kv_cache_append.hpp
/// @brief Device-side append of new K/V rows into a fixed-capacity BNSH cache.
///
/// The caller owns the cache layout [B, H, capacity, D] and the fresh rows
/// [B, H, S, D]. This operator writes the S new rows starting at the position
/// read from a device-resident `position` tensor (element 0, s32 or s64), so
/// it needs no host round trip and is safe to capture in a CUDA graph.
///
/// When the cache is int8 (q8), `scales` is a non-empty f32 [B, H, capacity]
/// tensor: each row is quantized symmetrically with scale = max|x| / 127 into
/// [-127, 127], and the row's scale is written at the same slot. A row whose
/// input is non-finite or all zero becomes zeros with scale 0.
///
/// A destination index outside [0, capacity) is skipped (the kernel does not
/// fault on an out-of-range position; the caller is expected to validate the
/// context length before running).

#include "nnops/core/compute_context.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

namespace nnops {

Status kv_cache_append(TensorView cache, TensorView fresh, TensorView position,
                       TensorView scales, const ComputeContext& ctx = {});

/// Same append with the fresh rows in BSHD order [B, S, H, D] (HuggingFace's
/// head layout) instead of [B, H, S, D]; the cache stays BNSH [B, H, cap, D].
/// The kernel writes each token row into its head's cache slot directly.
Status kv_cache_append_bshd(TensorView cache, TensorView fresh, TensorView position,
                            TensorView scales, const ComputeContext& ctx = {});

} // namespace nnops
