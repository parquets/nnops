/// @file eltwise.cpp
/// @brief Eltwise operator dispatch.

#include "nnops/ops/eltwise.hpp"
#include "nnops/detail/aliasing.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(EltwiseAttributes, eltwise_cpu)
NNOPS_DECLARE_CUDA(EltwiseAttributes, eltwise_cuda)
NNOPS_DECLARE_VULKAN(EltwiseAttributes, eltwise_vulkan)
NNOPS_DECLARE_METAL(EltwiseAttributes, eltwise_metal)
NNOPS_DECLARE_HEXAGON(EltwiseAttributes, eltwise_hexagon)

Status eltwise_output_desc(const EltwiseAttributes& attrs, const TensorDesc& a_desc,
                           const TensorDesc& b_desc, TensorDesc& out)
{
    // Both operands are required: a rank-0 descriptor is a scalar value, not an
    // absent slot. This is the one place the Conv-bias/Activation-slope "rank-0
    // means omitted" convention does not apply.
    const TensorDesc inputs[] = {a_desc, b_desc};
    out = broadcast_binary_output_shape(inputs)[0];
    return Status::ok;
}

Status eltwise_validate(const EltwiseAttributes& attrs, const TensorDesc& a_desc,
                        const TensorDesc& b_desc, const TensorDesc& out)
{
    const TensorDesc inputs[] = {a_desc, b_desc};
    const TensorDesc outputs[] = {out};

    const auto& a = inputs[0];
    const auto& b = inputs[1];

    if (a.dtype != b.dtype || outputs[0].dtype != a.dtype) {
        return Status::invalid_argument;
    }
    // Float, or the int8 pair the fused quantized path carries (it needs the
    // per-tensor scale/zero_point, which only compute() can see).
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(a.dtype) &&
        a.dtype != DataType::s8 && a.dtype != DataType::u8) {
        return Status::unsupported;
    }
    // A packed or prepacked tag describes a weight, never an activation.
    const auto is_activation = [](TensorLayout l) {
        return l == TensorLayout::Dense || is_channel_last(l);
    };
    if (!is_activation(a.layout) || !is_activation(b.layout)) {
        return Status::invalid_argument;
    }
    return detail::require(
        broadcast_compatible(std::span<const int64_t>(a.dims.data(), static_cast<size_t>(a.rank)),
                             std::span<const int64_t>(b.dims.data(), static_cast<size_t>(b.rank))));
}

Status eltwise(const EltwiseAttributes& attrs, TensorView& out, TensorView a, TensorView b,
               const ComputeContext& ctx)
{
    const TensorView ins[] = {a, b};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 2, 2, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return eltwise_validate(attrs, i[0], i[1], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::eltwise_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::eltwise_cuda(attrs, out, ins, ctx);
#endif
#if defined(NNOPS_HAS_VULKAN)
    case Backend::Vulkan:
        return backend::vulkan::eltwise_vulkan(attrs, out, ins, ctx);
#endif
#if defined(NNOPS_HAS_METAL)
    case Backend::Metal:
        return backend::metal::eltwise_metal(attrs, out, ins, ctx);
#endif
#if defined(NNOPS_HAS_HEXAGON)
    case Backend::Hexagon:
        return backend::hexagon::eltwise_hexagon(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

bool eltwise_supports_inplace(const TensorDesc& a, const TensorDesc& b,
                              const TensorDesc& out) noexcept
{
    return detail::may_alias_any(out, a, b);
}

} // namespace nnops
