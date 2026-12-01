/// @file clamp.cpp
/// @brief Clamp operator dispatch.

#include "nnops/ops/clamp.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(ClampAttributes, clamp_cpu)
NNOPS_DECLARE_CUDA(ClampAttributes, clamp_cuda)

Status clamp_output_desc(const ClampAttributes&, std::span<const TensorDesc> inputs,
                         TensorDesc& out)
{
    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = identity_output_shape(inputs)[0];
    return Status::ok;
}

Status clamp_validate(const ClampAttributes&, std::span<const TensorDesc> inputs,
                      std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(inputs[0].dtype)) {
        return Status::unsupported;
    }
    // The kernel visits the output through the input's element type.
    if (outputs[0].dtype != inputs[0].dtype) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status clamp(const ClampAttributes& attrs, TensorView& out, TensorView input,
             const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return clamp_validate(attrs, i, o);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::clamp_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::clamp_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

NNOPS_INPLACE_ELEMENTWISE_FN(clamp)

} // namespace nnops
