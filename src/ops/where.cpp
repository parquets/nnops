/// @file where.cpp
/// @brief Where operator dispatch.

#include "nnops/ops/where.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(WhereAttributes, where_cpu)
NNOPS_DECLARE_CUDA(WhereAttributes, where_cuda)

Status where_output_desc(const WhereAttributes& attrs, const TensorDesc& cond_desc,
                         const TensorDesc& x_desc, const TensorDesc& y_desc, TensorDesc& out)
{
    const TensorDesc in_desc[] = {cond_desc, x_desc, y_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 3) {
        return Status::invalid_argument;
    }
    const auto& cond = inputs[0];
    const auto& x = inputs[1];
    const auto& y = inputs[2];

    const auto bc = compute_broadcast_shape(
        compute_broadcast_shape(
            std::span<const int64_t>(cond.dims.data(), static_cast<size_t>(cond.rank)),
            std::span<const int64_t>(x.dims.data(), static_cast<size_t>(x.rank))),
        std::span<const int64_t>(y.dims.data(), static_cast<size_t>(y.rank)));

    out = TensorDesc{};
    out.rank = static_cast<int64_t>(bc.size());
    out.dtype = x.dtype;
    out.layout = (out.rank == x.rank) ? x.layout : TensorLayout::Dense;
    out.dims = bc;
    return Status::ok;
}

Status where_validate(const WhereAttributes& attrs, const TensorDesc& cond_desc,
                      const TensorDesc& x_desc, const TensorDesc& y_desc, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {cond_desc, x_desc, y_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 3, 3, 1));
    const auto& cond = inputs[0];
    const auto& x = inputs[1];
    const auto& y = inputs[2];

    if (!detail::dtype_admitted<DataType::u8, DataType::s8>(cond.dtype)) {
        return Status::unsupported;
    }
    if (x.dtype != y.dtype || outputs[0].dtype != x.dtype) {
        return Status::invalid_argument;
    }
    if (!detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8, DataType::u8,
                                DataType::s32, DataType::s64>(x.dtype)) {
        return Status::unsupported;
    }
    if (!is_layout_supported(cond.layout, LayoutSupport::Any) ||
        !is_layout_supported(x.layout, LayoutSupport::Any) ||
        !is_layout_supported(y.layout, LayoutSupport::Any)) {
        return Status::unsupported;
    }

    return detail::require(
        broadcast_compatible(
            std::span<const int64_t>(cond.dims.data(), static_cast<size_t>(cond.rank)),
            std::span<const int64_t>(x.dims.data(), static_cast<size_t>(x.rank))) &&
        broadcast_compatible(std::span<const int64_t>(x.dims.data(), static_cast<size_t>(x.rank)),
                             std::span<const int64_t>(y.dims.data(), static_cast<size_t>(y.rank))));
}

Status where(const WhereAttributes& attrs, TensorView& out, TensorView cond, TensorView x,
             TensorView y, const ComputeContext& ctx)
{
    const TensorView ins[] = {cond, x, y};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 3, 3, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return where_validate(attrs, i[0], i[1], i[2], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::where_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::where_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

bool where_supports_inplace(const TensorDesc& cond, const TensorDesc& x, const TensorDesc& y,
                            const TensorDesc& out) noexcept
{
    return detail::may_alias_any(out, cond, x, y);
}

} // namespace nnops
