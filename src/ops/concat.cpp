/// @file concat.cpp
/// @brief Concat operator dispatch.

#include "nnops/ops/concat.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(ConcatAttributes, concat_cpu)
NNOPS_DECLARE_CUDA(ConcatAttributes, concat_cuda)

namespace {

/// The shape rules the sum relies on: every input has the first one's rank, and
/// the non-axis dims agree. The kernel walks the axis, so a mismatch would read
/// past an input's rows.
Status check_concat_shape(const ConcatAttributes& attrs, std::span<const TensorDesc> inputs)
{
    const int64_t rank = inputs[0].rank;
    if (rank < 1) {
        return Status::invalid_argument;
    }
    const int64_t ax = resolve_axis(attrs.axis, rank);
    if (ax < 0 || ax >= rank) {
        return Status::invalid_argument;
    }
    for (const auto& in : inputs) {
        if (in.rank != rank) {
            return Status::invalid_argument;
        }
        for (int64_t d = 0; d < rank; ++d) {
            if (d != ax && in.dims[static_cast<size_t>(d)] !=
                               inputs[0].dims[static_cast<size_t>(d)]) {
                return Status::invalid_argument;
            }
        }
    }
    return Status::ok;
}

} // anonymous namespace

Status concat_output_desc(const ConcatAttributes& attrs, std::span<const TensorDesc> inputs,
                          TensorDesc& out)
{
    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    NNOPS_TRY(check_concat_shape(attrs, inputs));
    out = concat_output_shape(attrs.axis, inputs)[0];
    return Status::ok;
}

Status concat_validate(const ConcatAttributes& attrs, std::span<const TensorDesc> inputs,
                       std::span<const TensorDesc> outputs)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, size_t(-1), 1));
    // A line copy: any whole-element dtype, all inputs in the same one.
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!detail::is_movement_dtype(inputs[i].dtype)) {
            return Status::unsupported;
        }
        if (inputs[i].dtype != inputs[0].dtype) {
            return Status::invalid_argument;
        }
    }
    if (outputs[0].dtype != inputs[0].dtype) {
        return Status::invalid_argument;
    }
    return check_concat_shape(attrs, inputs);
}

Status concat(const ConcatAttributes& attrs, TensorView& out,
              std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<16>(
        ctx.backend, outs, inputs, 2, size_t(-1), 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return concat_validate(attrs, i, o);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::concat_cpu(attrs, out, inputs, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::concat_cuda(attrs, out, inputs, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
