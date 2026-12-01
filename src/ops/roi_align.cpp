/// @file roi_align.cpp
/// @brief RoiAlign operator dispatch.

#include "nnops/ops/roi_align.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(RoiAlignAttributes, roi_align_cpu)
NNOPS_DECLARE_CUDA(RoiAlignAttributes, roi_align_cuda)

Status roi_align_output_desc(const RoiAlignAttributes& attrs, const TensorDesc& input,
                             const TensorDesc& rois, const TensorDesc& batch, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, rois, batch};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    out = TensorDesc{};
    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const TensorDesc& x = inputs[0];
    out.dtype = x.dtype;
    out.layout = x.layout;
    out.rank = 4;
    out.dims.resize(4);
    out.dims[0] = (inputs.size() >= 2 && inputs[1].rank >= 1) ? inputs[1].dims[0] : 0;
    out.dims[1] = attrs.output_height;
    out.dims[2] = attrs.output_width;
    out.dims[3] = x.rank >= 4 ? x.dims[3] : 0;
    return Status::ok;
}

Status roi_align_validate(const RoiAlignAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& rois_desc, const TensorDesc& batch,
                          const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, rois_desc, batch};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 3, 1));

    const TensorDesc& x = inputs[0];
    NNOPS_TRY(detail::check_rank(x.rank, 4, 4));
    if (!is_channel_last(x.layout)) {
        return Status::unsupported;
    }
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(x.dtype)) {
        return Status::unsupported;
    }
    if (attrs.output_height < 1 || attrs.output_width < 1 || attrs.sampling_ratio < 0 ||
        !(attrs.spatial_scale > 0.0f)) {
        return Status::invalid_argument;
    }
    for (int64_t d = 0; d < 4; ++d) {
        if (x.dims[static_cast<size_t>(d)] < 1) {
            return Status::invalid_argument;
        }
    }

    const TensorDesc& rois = inputs[1];
    NNOPS_TRY(detail::check_rank(rois.rank, 2, 2));
    if (rois.dims[1] != 4) {
        return Status::invalid_argument;
    }
    const int64_t num_rois = rois.dims[0];
    if (rois.dtype != DataType::f32) {
        return Status::invalid_argument;
    }

    // The batch index list is optional, and a trailing slot when present.
    if (inputs.size() >= 3) {
        const TensorDesc& b = inputs[2];
        NNOPS_TRY(detail::check_rank(b.rank, 1, 1));
        if (b.dims[0] != num_rois) {
            return Status::invalid_argument;
        }
        if (!detail::dtype_admitted<DataType::s32, DataType::s64>(b.dtype)) {
            return Status::invalid_argument;
        }
    }

    const TensorDesc& y = outputs[0];
    if (y.rank != 4 || y.dims[0] != num_rois || y.dims[1] != attrs.output_height ||
        y.dims[2] != attrs.output_width || y.dims[3] != x.dims[3]) {
        return Status::invalid_argument;
    }
    if (y.dtype != x.dtype || y.layout != x.layout) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status roi_align(const RoiAlignAttributes& attrs, TensorView& out, TensorView input,
                 TensorView rois, TensorView batch, const ComputeContext& ctx)
{
    const TensorView ins[] = {input, rois, batch};
    const size_t n = batch.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<3>(
        ctx.backend, outs, std::span<const TensorView>(ins, n), 2, 3, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return roi_align_validate(attrs, i[0], i[1], i.size() > 2 ? i[2] : TensorDesc{}, o[0]);
        }));

    const std::span<const TensorView> view_in(ins, n);
    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::roi_align_cpu(attrs, out, view_in, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::roi_align_cuda(attrs, out, view_in, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
