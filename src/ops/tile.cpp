/// @file tile.cpp
/// @brief Tile and Expand dispatch.

#include "nnops/ops/tile.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

#include <algorithm>

namespace nnops {

NNOPS_DECLARE_CPU(TileAttributes, tile_cpu)
NNOPS_DECLARE_CPU(ExpandAttributes, expand_cpu)
NNOPS_DECLARE_CUDA(TileAttributes, tile_cuda)
NNOPS_DECLARE_CUDA(ExpandAttributes, expand_cuda)

namespace {

Status check_repeat_dtype(const TensorDesc& in)
{
    if (!detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8, DataType::u8,
                                DataType::s32, DataType::s64>(in.dtype)) {
        return Status::unsupported;
    }
    return detail::require(is_layout_supported(in.layout, LayoutSupport::Any));
}

/// The Expand output descriptor; shared by the query and validate().
TensorDesc expand_desc(const ExpandAttributes& attrs, const TensorDesc& in)
{
    const int64_t target = static_cast<int64_t>(attrs.shape.size());
    const int64_t rank = std::max(target, in.rank);

    TensorDesc out = in;
    out.rank = rank;
    out.dims.resize(static_cast<size_t>(rank));
    for (int64_t d = 0; d < rank; ++d) {
        const int64_t ti = target - rank + d;  // target axis, right-aligned
        const int64_t ii = in.rank - rank + d; // input axis, right-aligned
        const int64_t in_dim = (ii >= 0) ? in.dims[static_cast<size_t>(ii)] : 1;
        int64_t want;
        if (ti >= 0) {
            want = attrs.shape[static_cast<size_t>(ti)];
            if (want < 0) {
                want = in_dim;
            } // -1 = keep the input axis
        } else {
            want = in_dim;
        }
        out.dims[static_cast<size_t>(d)] = want;
    }
    return out;
}

} // anonymous namespace

// ============================================================
// Tile
// ============================================================

Status tile_output_desc(const TileAttributes& attrs, const TensorDesc& input, TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const auto& in = inputs[0];
    out = in;
    if (static_cast<int64_t>(attrs.repeats.size()) == in.rank) {
        for (int64_t d = 0; d < in.rank; ++d) {
            out.dims[static_cast<size_t>(d)] =
                in.dims[static_cast<size_t>(d)] * attrs.repeats[static_cast<size_t>(d)];
        }
    }
    return Status::ok;
}

Status tile_validate(const TileAttributes& attrs, const TensorDesc& input,
                     const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    const auto& in = inputs[0];
    NNOPS_TRY(check_repeat_dtype(in));
    if (static_cast<int64_t>(attrs.repeats.size()) != in.rank) {
        return Status::invalid_argument;
    }
    for (int64_t r : attrs.repeats) {
        if (r < 0) {
            return Status::invalid_argument;
        }
    }
    return detail::require(outputs[0].dtype == in.dtype);
}

Status tile(const TileAttributes& attrs, TensorView& out, TensorView input,
            const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return tile_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::tile_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::tile_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

// ============================================================
// Expand
// ============================================================

Status expand_output_desc(const ExpandAttributes& attrs, const TensorDesc& input,
                          TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = expand_desc(attrs, inputs[0]);
    return Status::ok;
}

Status expand_validate(const ExpandAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    const auto& in = inputs[0];
    NNOPS_TRY(check_repeat_dtype(in));

    const TensorDesc want = expand_desc(attrs, in);
    const int64_t rank = want.rank;
    for (int64_t d = 0; d < rank; ++d) {
        const int64_t ii = in.rank - rank + d;
        const int64_t in_dim = (ii >= 0) ? in.dims[static_cast<size_t>(ii)] : 1;
        const int64_t out_dim = want.dims[static_cast<size_t>(d)];
        // A 1 repeats; anything else must land on the same extent.
        if (in_dim != out_dim && in_dim != 1) {
            return Status::invalid_argument;
        }
    }
    return detail::require(outputs[0].dtype == in.dtype);
}

Status expand(const ExpandAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return expand_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::expand_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::expand_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
