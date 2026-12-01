/// @file argminmax.cpp
/// @brief ArgMax / ArgMin operator dispatch.

#include "nnops/ops/argminmax.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(ArgMinMaxAttributes, argmax_cpu)
NNOPS_DECLARE_CPU(ArgMinMaxAttributes, argmin_cpu)
NNOPS_DECLARE_CUDA(ArgMinMaxAttributes, argmax_cuda)
NNOPS_DECLARE_CUDA(ArgMinMaxAttributes, argmin_cuda)

Status argminmax_output_desc(const ArgMinMaxAttributes& attrs, const TensorDesc& input,
                             TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty() || inputs[0].rank < 1) {
        return Status::invalid_argument;
    }
    out = argminmax_output_shape(attrs.axis, attrs.keepdims, inputs)[0];
    return Status::ok;
}

Status argminmax_validate(const ArgMinMaxAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(inputs[0].dtype)) {
        return Status::unsupported;
    }
    if (outputs[0].dtype != DataType::s64) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status argminmax(const ArgMinMaxAttributes& attrs, TensorView& out, TensorView input,
                 const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<2>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return argminmax_validate(attrs, i[0], o[0]);
        }));

    const bool is_max = attrs.type == ArgMinMaxType::Max;
    switch (ctx.backend) {
    case Backend::CPU:
        return is_max ? backend::cpu::argmax_cpu(attrs, out, ins, ctx)
                      : backend::cpu::argmin_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return is_max ? backend::cuda::argmax_cuda(attrs, out, ins, ctx)
                      : backend::cuda::argmin_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

Status argmax(const ArgMinMaxAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx)
{
    ArgMinMaxAttributes a = attrs;
    a.type = ArgMinMaxType::Max;
    return argminmax(a, out, input, ctx);
}

Status argmin(const ArgMinMaxAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx)
{
    ArgMinMaxAttributes a = attrs;
    a.type = ArgMinMaxType::Min;
    return argminmax(a, out, input, ctx);
}

} // namespace nnops
