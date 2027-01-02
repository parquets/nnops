/// @file pooling.cpp
/// @brief Pooling operator dispatch — NHWC/NDHWC I/O, direct pass-through
///        (output layout follows the input's).
///
/// Attribute semantics live in pooling.hpp. What this file adds is auto_pad:
/// SAME_UPPER / SAME_LOWER / VALID are resolved here into explicit leading
/// padding, because the kernels only see a resolved pad. f32/f16 (plus bf16 on
/// aarch64) and the quantized s8/u8 pairs (whose lane is the channel).

#include "nnops/ops/pooling.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "nnops/detail/padding.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(PoolingAttributes, pooling_cpu)
NNOPS_DECLARE_CUDA(PoolingAttributes, pooling_cuda)

Status pooling_output_desc(const PoolingAttributes& attrs, const TensorDesc& input,
                           TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty() || inputs[0].rank < 3) {
        return Status::invalid_argument;
    }
    if (attrs.global || attrs.adaptive()) {
        const auto& in = inputs[0];
        const int64_t srank = PoolingAttributes::spatial_rank(in.rank);
        out.rank = in.rank;
        out.layout = in.layout;
        out.dtype = in.dtype;
        out.dims.resize(static_cast<size_t>(in.rank));
        // Channel-last: C is the last axis, the spatial axes sit between.
        out.dims[0] = in.dims[0];
        out.dims[static_cast<size_t>(in.rank - 1)] = in.dims[static_cast<size_t>(in.rank - 1)];
        for (int64_t d = 1; d < in.rank - 1; ++d) {
            // A 2D input reads output_size's H/W slots; 3D reads all three.
            const size_t ai = static_cast<size_t>(3 - srank + (d - 1));
            out.dims[static_cast<size_t>(d)] = attrs.global ? 1 : attrs.output_size[ai];
        }
        return Status::ok;
    }
    const std::array<int64_t, 3> pb = {pad_begin(attrs, 0), pad_begin(attrs, 1),
                                       pad_begin(attrs, 2)};
    const std::array<int64_t, 3> pe = {pad_end(attrs, 0), pad_end(attrs, 1),
                                       pad_end(attrs, 2)};
    out = pooling_output_shape(attrs.kernel_shape, attrs.stride, attrs.dilation, pb, pe,
                               static_cast<int>(attrs.auto_pad), inputs, attrs.ceil_mode)[0];
    return Status::ok;
}

Status pooling_validate(const PoolingAttributes& attrs, const TensorDesc& input,
                        const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    const auto& in = inputs[0];

    if (attrs.adaptive()) {
        // Every spatial axis needs an output size; a 2D input reads [1] and [2].
        const int64_t srank = PoolingAttributes::spatial_rank(in.rank);
        const size_t first = static_cast<size_t>(3 - srank);
        for (int64_t d = 0; d < srank; ++d) {
            if (attrs.output_size[first + static_cast<size_t>(d)] <= 0) {
                return Status::invalid_argument;
            }
        }
    }

    if (!is_channel_last(in.layout)) {
        return Status::unsupported;
    }
    // Adaptive pooling walks the window per output position; the quantized
    // channel-lane kernel has no such form, so it stays float.
    if (attrs.adaptive() && detail::dtype_admitted<DataType::s8, DataType::u8>(in.dtype)) {
        return Status::unsupported;
    }
    return detail::require(
        detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8, DataType::u8>(
            in.dtype));
}

Status pooling(const PoolingAttributes& attrs_in, TensorView& out, TensorView input,
               const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<2>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return pooling_validate(attrs_in, i[0], o[0]);
        }));

    PoolingAttributes attrs = attrs_in;
    // Adaptive ignores the window fields; the all-ones output becomes the
    // global scan in the backend, where the 1D op reaches it too.
    if (attrs.adaptive()) {
        attrs.auto_pad = PoolingAttributes::AutoPad::NOTSET;
    }
    if (attrs.global) {
        attrs.auto_pad = PoolingAttributes::AutoPad::NOTSET;
    } else if (attrs.auto_pad != PoolingAttributes::AutoPad::NOTSET) {
        const int ap = static_cast<int>(attrs.auto_pad);
        const int64_t srank = PoolingAttributes::spatial_rank(input.rank());
        for (int i = 0; i < srank; ++i) {
            // 2D uses [1],[2]; 3D uses [0],[1],[2].
            const size_t ai = static_cast<size_t>(3 - srank + i);
            attrs.padding[ai] = resolve_leading_padding(input.shape(2 + i), attrs.kernel_shape[ai],
                                                        attrs.stride[ai], attrs.dilation[ai],
                                                        attrs.padding[ai], ap);
        }
        attrs.padding_begin = {0, 0, 0};
        attrs.padding_end = {0, 0, 0};
        attrs.auto_pad = PoolingAttributes::AutoPad::NOTSET;
    }

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::pooling_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::pooling_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
