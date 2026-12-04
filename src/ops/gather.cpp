/// @file gather.cpp
/// @brief Gather, GatherElements and GatherND dispatch.

#include "nnops/ops/gather.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(GatherAttributes, gather_cpu)
NNOPS_DECLARE_CPU(GatherElementsAttributes, gather_elements_cpu)
NNOPS_DECLARE_CPU(GatherNDAttributes, gather_nd_cpu)
NNOPS_DECLARE_CUDA(GatherAttributes, gather_cuda)
NNOPS_DECLARE_CUDA(GatherElementsAttributes, gather_elements_cuda)
NNOPS_DECLARE_CUDA(GatherNDAttributes, gather_nd_cuda)

namespace {

Status check_gather_dtypes(const TensorDesc& data, const TensorDesc& indices)
{
    if (!detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8, DataType::u8,
                                DataType::s32, DataType::s64>(data.dtype)) {
        return Status::unsupported;
    }
    return detail::require(detail::dtype_admitted<DataType::s64, DataType::s32>(indices.dtype));
}

Status check_gather_layouts(const TensorDesc& data, const TensorDesc& indices)
{
    return detail::require(is_layout_supported(data.layout, LayoutSupport::Any) &&
                           is_layout_supported(indices.layout, LayoutSupport::Any));
}

} // anonymous namespace

// ============================================================
// Gather
// ============================================================

Status gather_output_desc(const GatherAttributes& attrs, const TensorDesc& data_desc,
                          const TensorDesc& indices_desc, TensorDesc& out)
{
    // Both inputs are required: rank-0 indices are a single scalar index, whose
    // shape replaces the gathered axis with nothing (out.rank = data.rank - 1).
    const TensorDesc inputs[] = {data_desc, indices_desc};
    const auto& data = inputs[0];
    const auto& indices = inputs[1];
    const int64_t axis = resolve_axis(attrs.axis, data.rank);
    if (data.rank < 1 || axis < 0 || axis >= data.rank) {
        return Status::invalid_argument;
    }

    out = TensorDesc{};
    out.dtype = data.dtype;
    out.layout = data.layout;
    for (int64_t d = 0; d < axis; ++d) {
        out.dims.push_back(data.dims[static_cast<size_t>(d)]);
    }
    for (int64_t d = 0; d < indices.rank; ++d) {
        out.dims.push_back(indices.dims[static_cast<size_t>(d)]);
    }
    for (int64_t d = axis + 1; d < data.rank; ++d) {
        out.dims.push_back(data.dims[static_cast<size_t>(d)]);
    }
    out.rank = static_cast<int64_t>(out.dims.size());
    return Status::ok;
}

Status gather_validate(const GatherAttributes& attrs, const TensorDesc& data_desc,
                       const TensorDesc& indices_desc, const TensorDesc& out)
{
    const TensorDesc inputs[] = {data_desc, indices_desc};
    const TensorDesc outputs[] = {out};

    NNOPS_TRY(check_gather_dtypes(inputs[0], inputs[1]));
    NNOPS_TRY(check_gather_layouts(inputs[0], inputs[1]));
    const auto& data = inputs[0];
    if (data.rank < 1) {
        return Status::invalid_argument;
    }
    const int64_t axis = resolve_axis(attrs.axis, data.rank);
    if (axis < 0 || axis >= data.rank) {
        return Status::invalid_argument;
    }
    return detail::require(outputs[0].dtype == data.dtype);
}

Status gather(const GatherAttributes& attrs, TensorView& out, TensorView data,
              TensorView indices, const ComputeContext& ctx)
{
    const TensorView ins[] = {data, indices};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 2, 2, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return gather_validate(attrs, i[0], i[1], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::gather_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::gather_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

// ============================================================
// GatherElements
// ============================================================

Status gather_elements_output_desc(const GatherElementsAttributes& attrs,
                                   const TensorDesc& data, const TensorDesc& indices,
                                   TensorDesc& out)
{
    // Both inputs are required. Elements keeps the two ranks equal, so rank-0
    // indices can never be valid here (the data rank is at least 1); reject
    // rather than treating it as an absent operand.
    const TensorDesc inputs[] = {data, indices};
    if (inputs[0].rank < 1 || inputs[0].rank != inputs[1].rank) {
        return Status::invalid_argument;
    }
    out = inputs[1];
    out.dtype = inputs[0].dtype;
    out.layout = inputs[0].layout;
    return Status::ok;
}

Status gather_elements_validate(const GatherElementsAttributes& attrs, const TensorDesc& data_desc,
                                const TensorDesc& indices_desc, const TensorDesc& out)
{
    const TensorDesc inputs[] = {data_desc, indices_desc};
    const TensorDesc outputs[] = {out};

    NNOPS_TRY(check_gather_dtypes(inputs[0], inputs[1]));
    NNOPS_TRY(check_gather_layouts(inputs[0], inputs[1]));
    const auto& data = inputs[0];
    const auto& indices = inputs[1];
    if (data.rank < 1 || data.rank != indices.rank) {
        return Status::invalid_argument;
    }
    const int64_t axis = resolve_axis(attrs.axis, data.rank);
    if (axis < 0 || axis >= data.rank) {
        return Status::invalid_argument;
    }
    for (int64_t d = 0; d < data.rank; ++d) {
        if (d == axis) {
            continue;
        }
        if (data.dims[static_cast<size_t>(d)] != indices.dims[static_cast<size_t>(d)]) {
            return Status::invalid_argument;
        }
    }
    return detail::require(outputs[0].dtype == data.dtype);
}

Status gather_elements(const GatherElementsAttributes& attrs, TensorView& out, TensorView data,
                       TensorView indices, const ComputeContext& ctx)
{
    const TensorView ins[] = {data, indices};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 2, 2, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return gather_elements_validate(attrs, i[0], i[1], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::gather_elements_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::gather_elements_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

// ============================================================
// GatherND
// ============================================================

Status gather_nd_output_desc(const GatherNDAttributes& attrs, const TensorDesc& data_desc,
                             const TensorDesc& indices_desc, TensorDesc& out)
{
    // Both inputs are required. The index's last axis is the tuple length, so a
    // rank-0 index has no tuple and is invalid — not an absent operand.
    const TensorDesc inputs[] = {data_desc, indices_desc};
    if (inputs[1].rank < 1) {
        return Status::invalid_argument;
    }
    const auto& data = inputs[0];
    const auto& indices = inputs[1];
    const int64_t qr = indices.rank;
    const int64_t k = (qr >= 1) ? indices.dims[static_cast<size_t>(qr - 1)] : 0;
    const int64_t b = attrs.batch_dims;

    out = TensorDesc{};
    out.dtype = data.dtype;
    out.layout = data.layout;
    for (int64_t d = 0; d + 1 < qr; ++d) {
        out.dims.push_back(indices.dims[static_cast<size_t>(d)]);
    }
    for (int64_t d = b + k; d < data.rank; ++d) {
        out.dims.push_back(data.dims[static_cast<size_t>(d)]);
    }
    out.rank = static_cast<int64_t>(out.dims.size());
    return Status::ok;
}

Status gather_nd_validate(const GatherNDAttributes& attrs, const TensorDesc& data_desc,
                          const TensorDesc& indices_desc, const TensorDesc& out)
{
    const TensorDesc inputs[] = {data_desc, indices_desc};
    const TensorDesc outputs[] = {out};

    NNOPS_TRY(check_gather_dtypes(inputs[0], inputs[1]));
    NNOPS_TRY(check_gather_layouts(inputs[0], inputs[1]));
    const auto& data = inputs[0];
    const auto& indices = inputs[1];
    if (indices.rank < 1) {
        return Status::invalid_argument;
    }
    const int64_t k = indices.dims[static_cast<size_t>(indices.rank - 1)];
    const int64_t b = attrs.batch_dims;
    if (b < 0 || b >= data.rank || b >= indices.rank) {
        return Status::invalid_argument;
    }
    if (k < 1 || b + k > data.rank) {
        return Status::invalid_argument;
    }
    // The batch axes are shared, so their extents must agree.
    for (int64_t d = 0; d < b; ++d) {
        if (indices.dims[static_cast<size_t>(d)] != data.dims[static_cast<size_t>(d)]) {
            return Status::invalid_argument;
        }
    }
    return detail::require(outputs[0].dtype == data.dtype);
}

Status gather_nd(const GatherNDAttributes& attrs, TensorView& out, TensorView data,
                 TensorView indices, const ComputeContext& ctx)
{
    const TensorView ins[] = {data, indices};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 2, 2, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return gather_nd_validate(attrs, i[0], i[1], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::gather_nd_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::gather_nd_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
