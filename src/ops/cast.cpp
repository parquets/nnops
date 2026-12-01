/// @file cast.cpp
/// @brief Cast operator dispatch.

#include "nnops/ops/cast.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(CastAttributes, cast_cpu)
NNOPS_DECLARE_CUDA(CastAttributes, cast_cuda)

namespace {

/// Every dtype the CPU cast kernels cover. bf16 rides the f16 slot; the
/// per-backend half of that gate is check_views()'s at compute time.
constexpr Status cast_dtype_ok(DataType d)
{
    return detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s32, DataType::s64,
                                  DataType::s8, DataType::u8>(d) ?
               Status::ok :
               Status::unsupported;
}

} // anonymous namespace

Status cast_output_desc(const CastAttributes& attrs, const TensorDesc& input, TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = identity_output_shape(inputs)[0];
    out.dtype = attrs.to;
    return Status::ok;
}

Status cast_validate(const CastAttributes& attrs, const TensorDesc& input,
                     const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    if (outputs[0].dtype != attrs.to) {
        return Status::invalid_argument;
    }
    NNOPS_TRY(cast_dtype_ok(inputs[0].dtype));
    NNOPS_TRY(cast_dtype_ok(attrs.to));

    // Shape is preserved element for element; a differing numel is the caller's
    // mistake, not something to truncate.
    if (inputs[0].numel() != outputs[0].numel()) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status cast(const CastAttributes& attrs, TensorView& out, TensorView input,
            const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return cast_validate(attrs, i[0], o[0]);
        }));
    if (out.data_type() != attrs.to) {
        return Status::invalid_argument;
    }
    NNOPS_TRY(cast_dtype_ok(input.data_type()));
    NNOPS_TRY(cast_dtype_ok(out.data_type()));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::cast_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::cast_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

bool cast_supports_inplace(const TensorDesc& input, const TensorDesc& out) noexcept
{
    return detail::may_alias_any(out, input);
}

} // namespace nnops
