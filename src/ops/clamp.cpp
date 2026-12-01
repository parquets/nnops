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

Status clamp_output_desc(const ClampAttributes& attrs, const TensorDesc& input,
                         TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = identity_output_shape(inputs)[0];
    return Status::ok;
}

Status clamp_validate(const ClampAttributes& attrs, const TensorDesc& input,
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
            return clamp_validate(attrs, i[0], o[0]);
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

bool clamp_supports_inplace(const TensorDesc& input, const TensorDesc& out) noexcept
{
    return detail::may_alias_any(out, input);
}

} // namespace nnops
