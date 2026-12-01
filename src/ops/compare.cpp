/// @file compare.cpp
/// @brief Compare and Logical dispatch.

#include "nnops/ops/compare.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(CompareAttributes, compare_cpu)
NNOPS_DECLARE_CUDA(CompareAttributes, compare_cuda)
NNOPS_DECLARE_CPU(LogicalAttributes, logical_cpu)
NNOPS_DECLARE_CUDA(LogicalAttributes, logical_cuda)

namespace {

template <size_t N> bool all_channel_first(const TensorDesc* d)
{
    for (size_t i = 0; i < N; ++i) {
        if (!is_layout_supported(d[i].layout, LayoutSupport::Any)) {
            return false;
        }
    }
    return true;
}

TensorDesc broadcast_bool_desc(std::span<const TensorDesc> inputs)
{
    TensorDesc out = broadcast_binary_output_shape(inputs)[0];
    out.dtype = DataType::u8;
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Compare
// ---------------------------------------------------------------------------

Status compare_output_desc(const CompareAttributes& attrs, const TensorDesc& a_desc,
                           const TensorDesc& b_desc, TensorDesc& out)
{
    const TensorDesc in_desc[] = {a_desc, b_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    out = broadcast_bool_desc(inputs);
    return Status::ok;
}

Status compare_validate(const CompareAttributes& attrs, const TensorDesc& a_desc,
                        const TensorDesc& b_desc, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {a_desc, b_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 2, 1));
    const auto& a = inputs[0];
    const auto& b = inputs[1];

    if (a.dtype != b.dtype) {
        return Status::invalid_argument;
    }
    if (!detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s32, DataType::s64>(
            a.dtype)) {
        return Status::unsupported;
    }
    if (outputs[0].dtype != DataType::u8) {
        return Status::invalid_argument;
    }
    if (!all_channel_first<2>(inputs.data())) {
        return Status::unsupported;
    }

    return detail::require(
        broadcast_compatible(std::span<const int64_t>(a.dims.data(), static_cast<size_t>(a.rank)),
                             std::span<const int64_t>(b.dims.data(), static_cast<size_t>(b.rank))));
}

Status compare(const CompareAttributes& attrs, TensorView& out, TensorView a, TensorView b,
               const ComputeContext& ctx)
{
    const TensorView ins[] = {a, b};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 2, 2, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return compare_validate(attrs, i[0], i[1], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::compare_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::compare_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

// ---------------------------------------------------------------------------
// Logical
// ---------------------------------------------------------------------------

Status logical_output_desc(const LogicalAttributes& attrs, const TensorDesc& a_desc,
                           const TensorDesc& b_desc, TensorDesc& out)
{
    const TensorDesc in_desc[] = {a_desc, b_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    if (attrs.type == LogicalType::Not) {
        out = identity_output_shape(inputs)[0];
        out.dtype = DataType::u8;
        return Status::ok;
    }
    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    out = broadcast_bool_desc(inputs);
    return Status::ok;
}

Status logical_validate(const LogicalAttributes& attrs, const TensorDesc& a_desc,
                        const TensorDesc& b_desc, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {a_desc, b_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    const bool unary = (attrs.type == LogicalType::Not);
    const size_t n_in = unary ? 1 : 2;

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), n_in, n_in, 1));

    for (size_t i = 0; i < n_in; ++i) {
        if (!detail::dtype_admitted<DataType::s8, DataType::u8, DataType::s32, DataType::s64>(
                inputs[i].dtype)) {
            return Status::unsupported;
        }
        if (i > 0 && inputs[i].dtype != inputs[0].dtype) {
            return Status::invalid_argument;
        }
    }
    if (outputs[0].dtype != DataType::u8) {
        return Status::invalid_argument;
    }
    for (size_t i = 0; i < n_in; ++i) {
        if (!is_layout_supported(inputs[i].layout, LayoutSupport::Any)) {
            return Status::unsupported;
        }
    }

    if (unary) {
        return Status::ok;
    }

    return detail::require(broadcast_compatible(
        std::span<const int64_t>(inputs[0].dims.data(), static_cast<size_t>(inputs[0].rank)),
        std::span<const int64_t>(inputs[1].dims.data(), static_cast<size_t>(inputs[1].rank))));
}

Status logical(const LogicalAttributes& attrs, TensorView& out, TensorView a, TensorView b,
               const ComputeContext& ctx)
{
    const bool unary = (attrs.type == LogicalType::Not);
    const TensorView ins[] = {a, b};
    TensorView outs[] = {out};
    // Handing `b` to Not is a count mismatch, which validate() reports as one.
    const size_t n = unary ? 1u : 2u;
    const size_t have = (unary && b.is_empty()) ? 1u : 2u;
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, std::span<const TensorView>(ins, have), n, n, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return logical_validate(attrs, i[0], i.size() > 1 ? i[1] : TensorDesc{}, o[0]);
        }));

    const std::span<const TensorView> view_in(ins, n);
    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::logical_cpu(attrs, out, view_in, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::logical_cuda(attrs, out, view_in, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
