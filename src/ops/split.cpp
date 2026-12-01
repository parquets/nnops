/// @file split.cpp
/// @brief Split operator dispatch.

#include "nnops/ops/split.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

namespace backend::cpu {
Status split_cpu(const SplitAttributes& attrs, std::span<TensorView> outputs,
                 std::span<const TensorView> inputs, const ComputeContext& ctx);
}

namespace backend::cuda {
Status split_cuda(const SplitAttributes& attrs, std::span<TensorView> outputs,
                  std::span<const TensorView> inputs, const ComputeContext& ctx);
}

Status split_output_desc(const SplitAttributes& attrs, const TensorDesc& input,
                         std::span<TensorDesc> outs)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const auto& in = inputs[0];
    const int64_t n = attrs.output_count();
    if (n <= 0 || outs.size() != static_cast<size_t>(n) || in.rank < 1) {
        return Status::invalid_argument;
    }
    const int64_t axis = resolve_axis(attrs.axis, in.rank);
    if (axis < 0 || axis >= in.rank) {
        return Status::invalid_argument;
    }

    for (int64_t i = 0; i < n; ++i) {
        TensorDesc d = in;
        const int64_t len = attrs.split.empty() ? in.dims[static_cast<size_t>(axis)] / n :
                                                   attrs.split[static_cast<size_t>(i)];
        d.dims[static_cast<size_t>(axis)] = len;
        outs[static_cast<size_t>(i)] = d;
    }
    return Status::ok;
}

Status split_validate(const SplitAttributes& attrs, const TensorDesc& input,
                      std::span<const TensorDesc> outs)
{
    const std::span<const TensorDesc> inputs(&input, 1);
    const std::span<const TensorDesc> outputs = outs;

    const int64_t n = attrs.output_count();
    if (n <= 0) {
        return Status::invalid_argument;
    }
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, static_cast<size_t>(n)));

    const auto& in = inputs[0];
    if (!is_layout_supported(in.layout, LayoutSupport::Any)) {
        return Status::unsupported;
    }
    if (!detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8, DataType::u8,
                                DataType::s32, DataType::s64>(in.dtype)) {
        return Status::unsupported;
    }
    const int64_t axis = resolve_axis(attrs.axis, in.rank);
    if (axis < 0 || axis >= in.rank) {
        return Status::invalid_argument;
    }
    const int64_t dim = in.dims[static_cast<size_t>(axis)];

    if (attrs.split.empty()) {
        if (dim % n != 0) {
            return Status::invalid_argument;
        }
    } else {
        int64_t sum = 0;
        for (int64_t s : attrs.split) {
            if (s < 0) {
                return Status::invalid_argument;
            }
            sum += s;
        }
        if (sum != dim) {
            return Status::invalid_argument;
        }
    }

    for (int64_t i = 0; i < n; ++i) {
        const auto& o = outputs[static_cast<size_t>(i)];
        if (o.dtype != in.dtype || o.rank != in.rank) {
            return Status::invalid_argument;
        }
        const int64_t want = attrs.split.empty() ? dim / n : attrs.split[static_cast<size_t>(i)];
        if (o.dims[static_cast<size_t>(axis)] != want) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

Status split(const SplitAttributes& attrs, std::span<TensorView> outputs, TensorView input,
             const ComputeContext& ctx)
{
    const int64_t n = attrs.output_count();
    const TensorView ins[] = {input};
    NNOPS_TRY(detail::validate_views<16>(
        ctx.backend, outputs, ins, 1, 1, static_cast<size_t>(n > 0 ? n : 1),
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return split_validate(attrs, i[0], o);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::split_cpu(attrs, outputs, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::split_cuda(attrs, outputs, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
