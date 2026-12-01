/// @file flatten.cpp
/// @brief Flatten operator dispatch.

#include "nnops/ops/flatten.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(FlattenAttributes, flatten_cpu)
NNOPS_DECLARE_CUDA(FlattenAttributes, flatten_cuda)

Status flatten_output_desc(const FlattenAttributes&, std::span<const TensorDesc> inputs,
                           TensorDesc& out)
{
    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    // Same logical shape, dense row-major (the layout carries no channel axis).
    const auto& in = inputs[0];
    out = TensorDesc{};
    out.rank = in.rank;
    out.layout = TensorLayout::Dense;
    out.dtype = in.dtype;
    out.dims = in.dims;
    return Status::ok;
}

Status flatten_validate(const FlattenAttributes&, std::span<const TensorDesc> inputs,
                        std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    if (!detail::is_movement_dtype(inputs[0].dtype)) {
        return Status::unsupported;
    }
    if (outputs[0].dtype != inputs[0].dtype) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status flatten(const FlattenAttributes& attrs, TensorView& out, TensorView input,
               const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return flatten_validate(attrs, i, o);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::flatten_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::flatten_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
