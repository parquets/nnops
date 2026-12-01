/// @file pad.cpp
/// @brief Pad operator dispatch.

#include "nnops/ops/pad.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(PadAttributes, pad_cpu)
NNOPS_DECLARE_CUDA(PadAttributes, pad_cuda)

Status pad_output_desc(const PadAttributes& attrs, const TensorDesc& input, TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const auto& in = inputs[0];
    out = in;
    for (int64_t d = 0; d < in.rank; ++d) {
        const size_t i = static_cast<size_t>(d);
        if (attrs.pads.size() < static_cast<size_t>(2 * in.rank)) {
            break;
        }
        out.dims[i] = in.dims[i] + attrs.pads[i] + attrs.pads[static_cast<size_t>(in.rank) + i];
    }
    return Status::ok;
}

Status pad_validate(const PadAttributes& attrs, const TensorDesc& input,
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
    if (!is_layout_supported(in.layout, LayoutSupport::Any)) {
        return Status::unsupported;
    }
    if (!detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8, DataType::u8,
                                DataType::s32, DataType::s64>(in.dtype)) {
        return Status::unsupported;
    }
    if (attrs.pads.size() != static_cast<size_t>(2 * in.rank)) {
        return Status::invalid_argument;
    }

    for (int64_t d = 0; d < in.rank; ++d) {
        const int64_t b = attrs.pads[static_cast<size_t>(d)];
        const int64_t e = attrs.pads[static_cast<size_t>(in.rank + d)];
        const int64_t n = in.dims[static_cast<size_t>(d)];
        if (n + b + e < 0) {
            return Status::invalid_argument;
        }
        // A reflection must see the axis inside its own extent, so no window
        // wraps around twice.
        if (attrs.mode == PadAttributes::Mode::Reflect && (b >= n || e >= n)) {
            return Status::invalid_argument;
        }
    }
    if (outputs.size() == 1) {
        if (outputs[0].dtype != in.dtype) {
            return Status::invalid_argument;
        }
        for (int64_t d = 0; d < in.rank; ++d) {
            const int64_t want = in.dims[static_cast<size_t>(d)] +
                                 attrs.pads[static_cast<size_t>(d)] +
                                 attrs.pads[static_cast<size_t>(in.rank + d)];
            if (outputs[0].dims[static_cast<size_t>(d)] != want) {
                return Status::invalid_argument;
            }
        }
    }
    return Status::ok;
}

Status pad(const PadAttributes& attrs, TensorView& out, TensorView input,
           const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return pad_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::pad_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::pad_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
