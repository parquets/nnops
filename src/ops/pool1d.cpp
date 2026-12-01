/// @file pool1d.cpp
/// @brief Pool1D operator dispatch — NHWC/NDHWC I/O, output layout follows the
///        input's.
///
/// The dtype rules are Pooling's, read off a rank-3 tensor: f32/f16 and the
/// quantized s8/u8 pairs, whose lane is the channel; adaptive has no quantized
/// form. auto_pad resolution and the adaptive-all-ones shortcut are the 2D
/// backend's (backend/cpu/conv/pooling.cpp), which also carries the rank-4 lift.

#include "nnops/ops/pool1d.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(Pool1DAttributes, pool1d_cpu)
NNOPS_DECLARE_CUDA(Pool1DAttributes, pool1d_cuda)

Status pool1d_output_desc(const Pool1DAttributes& attrs, std::span<const TensorDesc> inputs,
                          TensorDesc& out)
{
    if (inputs.empty() || inputs[0].rank != 3) {
        return Status::invalid_argument;
    }
    if (attrs.global || attrs.adaptive()) {
        const auto& in = inputs[0];
        out.rank = 3;
        out.layout = in.layout;
        out.dtype = in.dtype;
        out.dims.resize(3);
        // Channel-last [N, L, C]: the length is axis 1, the channel axis last.
        out.dims[0] = in.dims[0];
        out.dims[1] = attrs.global ? 1 : attrs.output_size;
        out.dims[2] = in.dims[2];
        return Status::ok;
    }
    out = pool1d_output_shape(attrs.kernel_shape, attrs.stride, attrs.dilation, attrs.padding,
                              static_cast<int>(attrs.auto_pad), inputs)[0];
    return Status::ok;
}

Status pool1d_validate(const Pool1DAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    NNOPS_TRY(detail::check_rank(inputs[0].rank, 3, 3));
    NNOPS_TRY(detail::check_rank(outputs[0].rank, 3, 3));
    const auto& in = inputs[0];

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

Status pool1d(const Pool1DAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<2>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return pool1d_validate(attrs, i, o);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::pool1d_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::pool1d_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
