/// @file slice.cpp
/// @brief Slice operator dispatch.

#include "nnops/ops/slice.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(SliceAttributes, slice_cpu)
NNOPS_DECLARE_CUDA(SliceAttributes, slice_cuda)

namespace {

/// The attribute rules the shape helper relies on: one start/end per axis, the
/// axis inside the rank, and a positive step.
Status check_slice_attrs(const SliceAttributes& attrs, const TensorDesc& in)
{
    const size_t n_axes = attrs.axes.size();
    if (attrs.starts.size() != n_axes || attrs.ends.size() != n_axes ||
        (!attrs.steps.empty() && attrs.steps.size() != n_axes)) {
        return Status::invalid_argument;
    }
    for (size_t a = 0; a < n_axes; ++a) {
        const int64_t ax = resolve_axis(attrs.axes[a], in.rank);
        if (ax < 0 || ax >= in.rank) {
            return Status::invalid_argument;
        }
        if (a < attrs.steps.size() && attrs.steps[a] <= 0) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

} // anonymous namespace

Status slice_output_desc(const SliceAttributes& attrs, const TensorDesc& input,
                         TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    NNOPS_TRY(check_slice_attrs(attrs, inputs[0]));
    out = slice_output_shape(attrs.starts, attrs.ends, attrs.axes, attrs.steps, inputs)[0];
    return Status::ok;
}

Status slice_validate(const SliceAttributes& attrs, const TensorDesc& input,
                      const TensorDesc& out_desc)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out_desc};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));

    const auto& in = inputs[0];
    const auto& out = outputs[0];

    NNOPS_TRY(detail::check_rank(in.rank, 1, TensorDesc::kMaxRank));
    if (!detail::is_movement_dtype(in.dtype)) {
        return Status::unsupported;
    }
    if (out.dtype != in.dtype) {
        return Status::invalid_argument;
    }
    if (!is_layout_supported(in.layout, LayoutSupport::Any) ||
        !is_layout_supported(out.layout, LayoutSupport::Any)) {
        return Status::invalid_argument;
    }

    NNOPS_TRY(check_slice_attrs(attrs, in));

    const auto expected =
        slice_output_shape(attrs.starts, attrs.ends, attrs.axes, attrs.steps, inputs);
    if (out.rank != expected[0].rank) {
        return Status::invalid_argument;
    }
    for (int64_t i = 0; i < out.rank; ++i) {
        if (out.dims[static_cast<size_t>(i)] != expected[0].dims[static_cast<size_t>(i)]) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

Status slice(const SliceAttributes& attrs, TensorView& out, TensorView input,
             const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return slice_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::slice_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::slice_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
