/// @file pixel_shuffle.cpp
/// @brief SpaceToDepth / PixelShuffle dispatch.

#include "nnops/ops/pixel_shuffle.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(SpaceToDepthAttributes, space_to_depth_cpu)
NNOPS_DECLARE_CUDA(SpaceToDepthAttributes, space_to_depth_cuda)
NNOPS_DECLARE_CPU(PixelShuffleAttributes, pixel_shuffle_cpu)
NNOPS_DECLARE_CUDA(PixelShuffleAttributes, pixel_shuffle_cuda)

namespace {

/// The movement dtypes, as everywhere else that only copies elements.
Status check_permute_dtype(const TensorDesc& in)
{
    if (!detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8, DataType::u8,
                                DataType::s32, DataType::s64>(in.dtype)) {
        return Status::unsupported;
    }
    return detail::require(is_layout_supported(in.layout, LayoutSupport::ChannelLastOnly),
                           Status::unsupported);
}

} // anonymous namespace

// ============================================================
// SpaceToDepth
// ============================================================

Status space_to_depth_output_desc(const SpaceToDepthAttributes& attrs,
                                  const TensorDesc& input, TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const TensorDesc& in = inputs[0];
    out = in;
    const int64_t b = attrs.block_size;
    if (in.rank == 4 && b > 0) {
        out.dims[1] = in.dims[1] / b;
        out.dims[2] = in.dims[2] / b;
        out.dims[3] = in.dims[3] * b * b;
    }
    return Status::ok;
}

Status space_to_depth_validate(const SpaceToDepthAttributes& attrs, const TensorDesc& input,
                               const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    const TensorDesc& in = inputs[0];
    NNOPS_TRY(check_permute_dtype(in));
    NNOPS_TRY(detail::check_rank(in.rank, 4, 4));

    const int64_t b = attrs.block_size;
    if (b < 1) {
        return Status::invalid_argument;
    }
    if (in.dims[1] % b != 0 || in.dims[2] % b != 0) {
        return Status::invalid_argument;
    }

    TensorDesc want;
    NNOPS_TRY(space_to_depth_output_desc(attrs, inputs[0], want));
    const TensorDesc& y = outputs[0];
    if (y.dtype != in.dtype || y.layout != in.layout || y.rank != 4) {
        return Status::invalid_argument;
    }
    for (int64_t d = 0; d < 4; ++d) {
        if (y.dims[static_cast<size_t>(d)] != want.dims[static_cast<size_t>(d)]) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

Status space_to_depth(const SpaceToDepthAttributes& attrs, TensorView& out, TensorView input,
                      const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return space_to_depth_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::space_to_depth_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::space_to_depth_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

// ============================================================
// PixelShuffle
// ============================================================

Status pixel_shuffle_output_desc(const PixelShuffleAttributes& attrs, const TensorDesc& input,
                                 TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const TensorDesc& in = inputs[0];
    out = in;
    const int64_t b = attrs.block_size;
    if (in.rank == 4 && b > 0) {
        out.dims[1] = in.dims[1] * b;
        out.dims[2] = in.dims[2] * b;
        out.dims[3] = in.dims[3] / (b * b);
    }
    return Status::ok;
}

Status pixel_shuffle_validate(const PixelShuffleAttributes& attrs, const TensorDesc& input,
                              const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    const TensorDesc& in = inputs[0];
    NNOPS_TRY(check_permute_dtype(in));
    NNOPS_TRY(detail::check_rank(in.rank, 4, 4));

    const int64_t b = attrs.block_size;
    if (b < 1) {
        return Status::invalid_argument;
    }
    if (in.dims[3] % (b * b) != 0) {
        return Status::invalid_argument;
    }

    TensorDesc want;
    NNOPS_TRY(pixel_shuffle_output_desc(attrs, inputs[0], want));
    const TensorDesc& y = outputs[0];
    if (y.dtype != in.dtype || y.layout != in.layout || y.rank != 4) {
        return Status::invalid_argument;
    }
    for (int64_t d = 0; d < 4; ++d) {
        if (y.dims[static_cast<size_t>(d)] != want.dims[static_cast<size_t>(d)]) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

Status pixel_shuffle(const PixelShuffleAttributes& attrs, TensorView& out, TensorView input,
                     const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return pixel_shuffle_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::pixel_shuffle_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::pixel_shuffle_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
