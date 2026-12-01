/// @file embed.cpp
/// @brief Embed operator dispatch.

#include "nnops/ops/embed.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(EmbedAttributes, embed_cpu)
NNOPS_DECLARE_CUDA(EmbedAttributes, embed_cuda)

Status embed_output_desc(const EmbedAttributes&, std::span<const TensorDesc> inputs,
                         TensorDesc& out)
{
    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    out = embed_output_shape(inputs)[0];
    return Status::ok;
}

Status embed_validate(const EmbedAttributes&, std::span<const TensorDesc> inputs,
                      std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 2, 1));

    const auto& weight = inputs[0];
    const auto& indices = inputs[1];
    const auto& out = outputs[0];

    if (!detail::dtype_admitted<DataType::s64, DataType::s32>(indices.dtype)) {
        return Status::invalid_argument;
    }
    if (weight.rank < 2) {
        return Status::invalid_argument;
    }
    if (!is_layout_supported(weight.layout, LayoutSupport::Any) ||
        !is_layout_supported(indices.layout, LayoutSupport::Any)) {
        return Status::invalid_argument;
    }

    if (detail::dtype_admitted<DataType::f32, DataType::f16>(weight.dtype)) {
        return detail::require(out.dtype == weight.dtype);
    }
    if (detail::dtype_admitted<DataType::s8, DataType::u8>(weight.dtype)) {
        // The output of a quantized weight is always float; the dequant params
        // themselves live on the view and are checked in compute().
        return detail::require(
            detail::dtype_admitted<DataType::f32, DataType::f16>(out.dtype));
    }
    return Status::unsupported;
}

Status embed(const EmbedAttributes& attrs, TensorView& out, TensorView weight,
             TensorView indices, const ComputeContext& ctx)
{
    const TensorView ins[] = {weight, indices};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 2, 2, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return embed_validate(attrs, i, o);
        }));
    // An int8 weight must carry its dequantization parameters.
    if ((weight.data_type() == DataType::s8 || weight.data_type() == DataType::u8) &&
        !weight.is_quantized()) {
        return Status::invalid_argument;
    }

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::embed_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::embed_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
