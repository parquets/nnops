/// @file grid_sample.cpp
/// @brief GridSample operator dispatch.

#include "nnops/ops/grid_sample.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(GridSampleAttributes, grid_sample_cpu)
NNOPS_DECLARE_CUDA(GridSampleAttributes, grid_sample_cuda)

Status grid_sample_output_desc(const GridSampleAttributes&, std::span<const TensorDesc> inputs,
                               TensorDesc& out)
{
    if (inputs.size() < 2 || inputs[0].rank < 1 || inputs[1].rank < 1) {
        return Status::invalid_argument;
    }
    out = grid_sample_output_shape(inputs)[0];
    return Status::ok;
}

Status grid_sample_validate(const GridSampleAttributes&, std::span<const TensorDesc> inputs,
                            std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 2, 1));
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(inputs[0].dtype)) {
        return Status::unsupported;
    }
    if (outputs[0].dtype != inputs[0].dtype) {
        return Status::invalid_argument;
    }
    // The grid is always read as f32 coordinates.
    if (inputs[1].dtype != DataType::f32) {
        return Status::invalid_argument;
    }
    return detail::require(
        is_layout_supported(inputs[0].layout, LayoutSupport::ChannelLastOnly));
}

Status grid_sample(const GridSampleAttributes& attrs, TensorView& out, TensorView input,
                   TensorView grid, const ComputeContext& ctx)
{
    const TensorView ins[] = {input, grid};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<3>(
        ctx.backend, outs, ins, 2, 2, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return grid_sample_validate(attrs, i, o);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::grid_sample_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::grid_sample_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
