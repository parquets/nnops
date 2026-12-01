/// @file reduce.cpp
/// @brief Reduce operator dispatch.

#include "nnops/ops/reduce.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(ReduceAttributes, reduce_cpu)
NNOPS_DECLARE_CUDA(ReduceAttributes, reduce_cuda)

Status reduce_output_desc(const ReduceAttributes& attrs, const TensorDesc& input,
                          TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = reduce_output_shape(std::span<const int64_t>(attrs.axes.data(), attrs.axes.size()),
                              attrs.keepdims, attrs.noop_with_empty_axes, inputs)[0];
    return Status::ok;
}

Status reduce_validate(const ReduceAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(inputs[0].dtype)) {
        return Status::unsupported;
    }

    const int64_t rank = inputs[0].rank;
    if (rank > TensorDesc::kMaxRank) {
        return Status::invalid_argument;
    }

    bool seen[TensorDesc::kMaxRank] = {};
    for (const int64_t a : attrs.axes) {
        const int64_t ax = a < 0 ? a + rank : a;
        if (ax < 0 || ax >= rank || seen[ax]) {
            return Status::invalid_argument;
        }
        seen[ax] = true;
    }

    TensorDesc expected;
    NNOPS_TRY(reduce_output_desc(attrs, input, expected));
    const TensorDesc& got = outputs[0];
    if (expected.rank != got.rank || expected.dtype != got.dtype) {
        return Status::invalid_argument;
    }
    for (int64_t i = 0; i < expected.rank; ++i) {
        if (expected.dims[static_cast<size_t>(i)] != got.dims[static_cast<size_t>(i)]) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

Status reduce(const ReduceAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<2>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return reduce_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::reduce_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::reduce_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
