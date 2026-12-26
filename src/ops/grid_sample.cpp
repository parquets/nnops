/// @file grid_sample.cpp
/// @brief GridSample operator dispatch.

#include "nnops/ops/grid_sample.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(GridSampleAttributes, grid_sample_cpu)
NNOPS_DECLARE_CUDA(GridSampleAttributes, grid_sample_cuda)

Status grid_sample_output_desc(const GridSampleAttributes& attrs, const TensorDesc& input,
                               const TensorDesc& grid, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, grid};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2 || inputs[0].rank < 1 || inputs[1].rank < 1) {
        return Status::invalid_argument;
    }
    out = grid_sample_output_shape(inputs)[0];
    return Status::ok;
}

Status grid_sample_validate(const GridSampleAttributes& attrs, const TensorDesc& input,
                            const TensorDesc& grid, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, grid};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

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
    // ONNX defines cubic sampling only for the 4-D (2D spatial) case.
    if (attrs.mode == GridSampleMode::Cubic && (inputs[0].rank != 4 || inputs[1].rank != 4)) {
        return Status::unsupported;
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
            return grid_sample_validate(attrs, i[0], i[1], o[0]);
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
