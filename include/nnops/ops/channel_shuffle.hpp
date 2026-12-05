#pragma once
/// @file channel_shuffle.hpp
/// @brief ChannelShuffle — the grouped channel permutation ShuffleNet blocks
///        use, with the block's branch concat optionally fused in.
///
/// With one input this is the channel shuffle torchvision exports as
/// `view(N,G,C/G,H,W) -> transpose(1,2) -> view(N,C,H,W)`:
///
///   out[n, c, ...] = in[n, (c % G)·(C/G) + c/G, ...]
///
/// where G = `groups` acts on the *logical* channel axis: axis 1 for a
/// channel-first descriptor, the last axis for a channel-last (NHWC/NDHWC)
/// one. With several inputs the tensors are first concatenated along that axis
/// — the ShuffleNet block's branch join — and the result is shuffled, so the
/// concat's intermediate buffer is never written or read.
///
/// The storage order picks the kernel's shape, not its meaning: a channel-first
/// tensor copies one contiguous channel plane per output channel; a
/// channel-last one walks pixels. Both are exact permutations — no arithmetic,
/// so the operator is dtype-generic and safe for quantized storage.
///
/// `groups == 1` is a plain channel concat, which is what lets a graph builder
/// collapse the pair without special-casing it.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct ChannelShuffleAttributes {
    /// Groups the (concatenated) channel axis is split into.
    int64_t groups = 1;
};

/// Descriptor-only; no allocation, no data read. `inputs` is 1..N tensors with
/// the same rank, dtype and layout, and equal dims except on the channel axis.
Status channel_shuffle_output_desc(const ChannelShuffleAttributes& attrs,
                                   std::span<const TensorDesc> inputs, TensorDesc& out);

/// Execute into the caller's output view.
Status channel_shuffle(const ChannelShuffleAttributes& attrs, TensorView& out,
                       std::span<const TensorView> inputs, const ComputeContext& ctx = {});

} // namespace nnops
