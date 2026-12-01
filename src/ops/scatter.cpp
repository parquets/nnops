/// @file scatter.cpp
/// @brief ScatterElements / ScatterND dispatch.

#include "nnops/ops/scatter.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(ScatterElementsAttributes, scatter_elements_cpu)
NNOPS_DECLARE_CPU(ScatterNDAttributes, scatter_nd_cpu)
NNOPS_DECLARE_CUDA(ScatterElementsAttributes, scatter_elements_cuda)
NNOPS_DECLARE_CUDA(ScatterNDAttributes, scatter_nd_cuda)

namespace {

Status check_scatter_dtypes(const TensorDesc& data, const TensorDesc& indices,
                            const TensorDesc& updates)
{
    if (!detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8, DataType::u8,
                                DataType::s32, DataType::s64>(data.dtype)) {
        return Status::unsupported;
    }
    if (updates.dtype != data.dtype) {
        return Status::invalid_argument;
    }
    return detail::require(detail::dtype_admitted<DataType::s64, DataType::s32>(indices.dtype));
}

Status check_scatter_layouts(const TensorDesc& data, const TensorDesc& indices,
                             const TensorDesc& updates)
{
    return detail::require(is_layout_supported(data.layout, LayoutSupport::Any) &&
                           is_layout_supported(indices.layout, LayoutSupport::Any) &&
                           is_layout_supported(updates.layout, LayoutSupport::Any));
}

} // anonymous namespace

// ============================================================
// ScatterElements
// ============================================================

Status scatter_elements_output_desc(const ScatterElementsAttributes& attrs,
                                    const TensorDesc& data, const TensorDesc& indices,
                                    const TensorDesc& updates, TensorDesc& out)
{
    const TensorDesc in_desc[] = {data, indices, updates};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = inputs[0];
    return Status::ok;
}

Status scatter_elements_validate(const ScatterElementsAttributes& attrs,
                                 const TensorDesc& data_desc, const TensorDesc& indices_desc,
                                 const TensorDesc& updates_desc, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {data_desc, indices_desc, updates_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 3, 3, 1));
    const auto& data = inputs[0];
    const auto& indices = inputs[1];
    const auto& updates = inputs[2];
    NNOPS_TRY(check_scatter_dtypes(data, indices, updates));
    NNOPS_TRY(check_scatter_layouts(data, indices, updates));

    if (data.rank < 1 || indices.rank != data.rank || updates.rank != data.rank) {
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
    if (updates.dims != indices.dims) {
        return Status::invalid_argument;
    }
    return detail::require(outputs[0].dtype == data.dtype);
}

Status scatter_elements(const ScatterElementsAttributes& attrs, TensorView& out,
                        TensorView data, TensorView indices, TensorView updates,
                        const ComputeContext& ctx)
{
    const TensorView ins[] = {data, indices, updates};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 3, 3, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return scatter_elements_validate(attrs, i[0], i[1], i[2], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::scatter_elements_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::scatter_elements_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

// ============================================================
// ScatterND
// ============================================================

Status scatter_nd_output_desc(const ScatterNDAttributes& attrs, const TensorDesc& data,
                              const TensorDesc& indices, const TensorDesc& updates,
                              TensorDesc& out)
{
    const TensorDesc in_desc[] = {data, indices, updates};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = inputs[0];
    return Status::ok;
}

Status scatter_nd_validate(const ScatterNDAttributes& attrs, const TensorDesc& data_desc,
                           const TensorDesc& indices_desc, const TensorDesc& updates_desc,
                           const TensorDesc& out)
{
    const TensorDesc in_desc[] = {data_desc, indices_desc, updates_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 3, 3, 1));
    const auto& data = inputs[0];
    const auto& indices = inputs[1];
    const auto& updates = inputs[2];
    NNOPS_TRY(check_scatter_dtypes(data, indices, updates));
    NNOPS_TRY(check_scatter_layouts(data, indices, updates));

    if (indices.rank < 1) {
        return Status::invalid_argument;
    }
    const int64_t qr = indices.rank;
    const int64_t k = indices.dims[static_cast<size_t>(qr - 1)];
    if (k < 1 || k > data.rank) {
        return Status::invalid_argument;
    }

    // updates = indices[:-1] + data[k:], on the nose.
    int64_t want_rank = (qr - 1) + (data.rank - k);
    if (updates.rank != want_rank) {
        return Status::invalid_argument;
    }
    for (int64_t d = 0; d + 1 < qr; ++d) {
        if (updates.dims[static_cast<size_t>(d)] != indices.dims[static_cast<size_t>(d)]) {
            return Status::invalid_argument;
        }
    }
    for (int64_t d = 0; d < data.rank - k; ++d) {
        if (updates.dims[static_cast<size_t>(qr - 1 + d)] !=
            data.dims[static_cast<size_t>(k + d)]) {
            return Status::invalid_argument;
        }
    }
    return detail::require(outputs[0].dtype == data.dtype);
}

Status scatter_nd(const ScatterNDAttributes& attrs, TensorView& out, TensorView data,
                  TensorView indices, TensorView updates, const ComputeContext& ctx)
{
    const TensorView ins[] = {data, indices, updates};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 3, 3, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return scatter_nd_validate(attrs, i[0], i[1], i[2], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::scatter_nd_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::scatter_nd_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
