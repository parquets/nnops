/// @file topk.cpp
/// @brief TopK operator dispatch.

#include "nnops/ops/topk.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

namespace backend::cpu {
Status topk_cpu(const TopKAttributes& attrs, TensorView& values, TensorView& indices,
                std::span<const TensorView> inputs, const ComputeContext& ctx);
}

#ifdef NNOPS_HAS_CUDA
namespace backend::cuda {
Status topk_cuda(const TopKAttributes& attrs, TensorView& values, TensorView& indices,
                 std::span<const TensorView> inputs, const ComputeContext& ctx);
}
#endif

Status topk_output_desc(const TopKAttributes& attrs, const TensorDesc& input,
                        TensorDesc& values, TensorDesc& indices)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty() || inputs[0].rank < 1) {
        return Status::invalid_argument;
    }
    const std::vector<TensorDesc> shape = topk_output_shape(attrs.axis, attrs.k, inputs);
    if (shape.size() < 2) {
        return Status::invalid_argument;
    }
    values = shape[0];
    indices = shape[1];
    return Status::ok;
}

Status topk_validate(const TopKAttributes& attrs, const TensorDesc& input,
                     const TensorDesc& values, const TensorDesc& indices)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {values, indices};
    const std::span<const TensorDesc> outputs(out_arr, 2);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 2));

    const auto& in = inputs[0];
    NNOPS_TRY(detail::check_rank(in.rank, 1, TensorDesc::kMaxRank));
    if (attrs.k < 1) {
        return Status::invalid_argument;
    }

    // A negative axis wraps from the end, as everywhere else in the library.
    const int64_t ax = attrs.axis < 0 ? attrs.axis + in.rank : attrs.axis;
    if (ax < 0 || ax >= in.rank) {
        return Status::invalid_argument;
    }
    // Selecting more elements than the axis holds would read past the row.
    if (attrs.k > in.dims[static_cast<size_t>(ax)]) {
        return Status::invalid_argument;
    }

    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(in.dtype)) {
        return Status::unsupported;
    }
    if (outputs[0].dtype != in.dtype || outputs[1].dtype != DataType::s64) {
        return Status::invalid_argument;
    }
    return detail::require(is_layout_supported(in.layout, LayoutSupport::Any));
}

Status topk(const TopKAttributes& attrs, TensorView& values, TensorView& indices,
            TensorView input, const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {values, indices};
    NNOPS_TRY(detail::validate_views<2>(
        ctx.backend, outs, ins, 1, 1, 2,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return topk_validate(attrs, i[0], o[0], o[1]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::topk_cpu(attrs, values, indices, ins, ctx);
#ifdef NNOPS_HAS_CUDA
    case Backend::CUDA:
        return backend::cuda::topk_cuda(attrs, values, indices, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
