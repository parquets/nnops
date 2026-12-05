/// @file channel_shuffle.cpp
/// @brief ChannelShuffle operator dispatch and validation.

#include "nnops/ops/channel_shuffle.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/core/tensor_layout.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(ChannelShuffleAttributes, channel_shuffle_cpu)
NNOPS_DECLARE_CUDA(ChannelShuffleAttributes, channel_shuffle_cuda)

namespace {

/// The logical channel axis: 1 in channel-first order, the last axis in
/// channel-last order.
int64_t channel_axis(const TensorDesc& desc) noexcept
{
    return is_channel_last(desc.layout) ? desc.rank - 1 : 1;
}

/// Every input shares the rank, dtype and layout, and the dims agree off the
/// channel axis; the output's channel axis is their sum.
Status check_shuffle_shape(const ChannelShuffleAttributes& attrs,
                           std::span<const TensorDesc> inputs)
{
    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const TensorDesc& first = inputs[0];
    const int64_t rank = first.rank;
    if (rank < 3) {
        return Status::invalid_argument;
    }
    const int64_t ax = channel_axis(first);
    if (ax < 0 || ax >= rank) {
        return Status::invalid_argument;
    }
    if (attrs.groups <= 0) {
        return Status::invalid_argument;
    }
    int64_t channels = 0;
    for (const TensorDesc& in : inputs) {
        if (in.rank != rank || in.dtype != first.dtype || in.layout != first.layout) {
            return Status::invalid_argument;
        }
        for (int64_t d = 0; d < rank; ++d) {
            if (d != ax && in.dims[static_cast<size_t>(d)] !=
                               first.dims[static_cast<size_t>(d)]) {
                return Status::invalid_argument;
            }
        }
        if (in.dims[static_cast<size_t>(ax)] <= 0) {
            return Status::invalid_argument;
        }
        channels += in.dims[static_cast<size_t>(ax)];
    }
    if (channels <= 0 || channels % attrs.groups != 0) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

} // anonymous namespace

Status channel_shuffle_output_desc(const ChannelShuffleAttributes& attrs,
                                   std::span<const TensorDesc> inputs, TensorDesc& out)
{
    NNOPS_TRY(check_shuffle_shape(attrs, inputs));
    const TensorDesc& first = inputs[0];
    const int64_t ax = channel_axis(first);
    int64_t channels = 0;
    for (const TensorDesc& in : inputs) {
        channels += in.dims[static_cast<size_t>(ax)];
    }
    out = first;
    out.dims[static_cast<size_t>(ax)] = channels;
    return Status::ok;
}

Status channel_shuffle_validate(const ChannelShuffleAttributes& attrs,
                                std::span<const TensorDesc> inputs,
                                std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, size_t(-1), 1));
    // A permutation moves whole elements: any movement dtype works.
    for (const TensorDesc& in : inputs) {
        if (!detail::is_movement_dtype(in.dtype)) {
            return Status::unsupported;
        }
    }
    NNOPS_TRY(check_shuffle_shape(attrs, inputs));
    if (outputs[0].dtype != inputs[0].dtype || outputs[0].rank != inputs[0].rank ||
        outputs[0].layout != inputs[0].layout) {
        return Status::invalid_argument;
    }
    TensorDesc expected;
    NNOPS_TRY(channel_shuffle_output_desc(attrs, inputs, expected));
    if (outputs[0].numel() != expected.numel()) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status channel_shuffle(const ChannelShuffleAttributes& attrs, TensorView& out,
                       std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<16>(
        ctx.backend, outs, inputs, 1, size_t(-1), 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return channel_shuffle_validate(attrs, i, o);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::channel_shuffle_cpu(attrs, out, inputs, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::channel_shuffle_cuda(attrs, out, inputs, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
