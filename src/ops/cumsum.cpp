/// @file cumsum.cpp
/// @brief CumSum operator dispatch.

#include "nnops/ops/cumsum.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(CumSumAttributes, cumsum_cpu)
NNOPS_DECLARE_CUDA(CumSumAttributes, cumsum_cuda)

Status cumsum_output_desc(const CumSumAttributes&, std::span<const TensorDesc> inputs,
                          TensorDesc& out)
{
    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = identity_output_shape(inputs)[0];
    return Status::ok;
}

Status cumsum_validate(const CumSumAttributes&, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    // The running sum is a float recurrence; there is no integer route.
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(inputs[0].dtype)) {
        return Status::unsupported;
    }
    if (outputs[0].dtype != inputs[0].dtype) {
        return Status::invalid_argument;
    }
    return detail::require(is_layout_supported(inputs[0].layout, LayoutSupport::Any));
}

Status cumsum(const CumSumAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return cumsum_validate(attrs, i, o);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::cumsum_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::cumsum_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

NNOPS_INPLACE_ELEMENTWISE_FN(cumsum)

} // namespace nnops
