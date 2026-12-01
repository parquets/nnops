/// @file activation.cpp
/// @brief Activation operator dispatch.

#include "nnops/ops/activation.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(ActivationAttributes, activation_cpu)
NNOPS_DECLARE_CUDA(ActivationAttributes, activation_cuda)

Status activation_output_desc(const ActivationAttributes& attrs, const TensorDesc& input,
                              const TensorDesc& slope, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, slope};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = identity_output_shape(inputs)[0];
    return Status::ok;
}

Status activation_validate(const ActivationAttributes& attrs, const TensorDesc& input,
                           const TensorDesc& slope_desc, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, slope_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    const size_t n_in = attrs.type == ActivationType::PRelu ? 2 : 1;
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), n_in, n_in, 1));
    if (attrs.type != ActivationType::PRelu) {
        return Status::ok;
    }

    // The slope rides as a second input: [C] (the channel axis, last) or [1].
    const auto& x = inputs[0];
    const auto& slope = inputs[1];
    if (x.rank < 2 || slope.rank != 1) {
        return Status::invalid_argument;
    }
    const int64_t c = x.dims[x.rank - 1];
    if (slope.dims[0] != c && slope.dims[0] != 1) {
        return Status::invalid_argument;
    }
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(x.dtype) ||
        slope.dtype != x.dtype) {
        return Status::unsupported;
    }
    // With a spatial axis the per-channel slope needs the NHWC/NDHWC pixel
    // order; rank 2 keeps C on the innermost axis whatever the layout.
    if (x.rank >= 3 && !is_channel_last(x.layout)) {
        return Status::unsupported;
    }
    return Status::ok;
}

Status activation(const ActivationAttributes& attrs, TensorView& out, TensorView input,
                  TensorView slope, const ComputeContext& ctx)
{
    const bool prelu = attrs.type == ActivationType::PRelu;
    const TensorView ins[] = {input, slope};
    TensorView outs[] = {out};
    // A missing PRelu slope, or a slope handed to a type that takes none, is a
    // count mismatch — validate() reports it as one.
    const size_t n_in = (prelu || !slope.is_empty()) ? 2u : 1u;
    const size_t want = prelu ? 2u : 1u;
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, std::span<const TensorView>(ins, n_in), want, want, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return activation_validate(attrs, i[0], i.size() > 1 ? i[1] : TensorDesc{}, o[0]);
        }));

    const std::span<const TensorView> view_in(ins, n_in);
    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::activation_cpu(attrs, out, view_in, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::activation_cuda(attrs, out, view_in, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

bool activation_supports_inplace(const TensorDesc& input, const TensorDesc& slope,
                                 const TensorDesc& out) noexcept
{
    return detail::may_alias_any(out, input, slope);
}

} // namespace nnops
