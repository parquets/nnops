/// @file unary.cpp
/// @brief Unary operator dispatch.

#include "nnops/ops/unary.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(UnaryAttributes, unary_cpu)
NNOPS_DECLARE_CUDA(UnaryAttributes, unary_cuda)
NNOPS_DECLARE_VULKAN(UnaryAttributes, unary_vulkan)
NNOPS_DECLARE_METAL(UnaryAttributes, unary_metal)

Status unary_output_desc(const UnaryAttributes& attrs, const TensorDesc& input,
                         TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = identity_output_shape(inputs)[0];
    return Status::ok;
}

Status unary_validate(const UnaryAttributes& attrs, const TensorDesc& input,
                      const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    const DataType d = inputs[0].dtype;
    // Float, or the int8 pair the fused quantized path carries (it needs the
    // per-tensor scale/zero_point, which only compute() can see).
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(d) && d != DataType::s8 &&
        d != DataType::u8) {
        return Status::unsupported;
    }
    if (outputs[0].dtype != d) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status unary(const UnaryAttributes& attrs, TensorView& out, TensorView input,
             const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return unary_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::unary_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::unary_cuda(attrs, out, ins, ctx);
#endif
#if defined(NNOPS_HAS_VULKAN)
    case Backend::Vulkan:
        return backend::vulkan::unary_vulkan(attrs, out, ins, ctx);
#endif
#if defined(NNOPS_HAS_METAL)
    case Backend::Metal:
        return backend::metal::unary_metal(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

bool unary_supports_inplace(const TensorDesc& input, const TensorDesc& out) noexcept
{
    return detail::may_alias_any(out, input);
}

} // namespace nnops
