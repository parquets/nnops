/// @file permute.cpp
/// @brief Permute operator dispatch.

#include "nnops/ops/permute.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(PermuteAttributes, permute_cpu)
NNOPS_DECLARE_CUDA(PermuteAttributes, permute_cuda)

Status permute_output_desc(const PermuteAttributes& attrs, const TensorDesc& input,
                           TensorDesc& out)
{
    const std::span<const TensorDesc> inputs(&input, 1);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    // The helper indexes both perm and the input dims, so the descriptor query
    // refuses a short or out-of-range permutation instead of reading past it.
    const int64_t rank = inputs[0].rank;
    if (static_cast<size_t>(rank) != attrs.perm.size()) {
        return Status::invalid_argument;
    }
    for (int64_t p : attrs.perm) {
        if (p < 0 || p >= rank) {
            return Status::invalid_argument;
        }
    }
    out = permute_output_shape(attrs.perm, inputs)[0];
    return Status::ok;
}

Status permute_validate(const PermuteAttributes& attrs, const TensorDesc& input,
                        const TensorDesc& out_desc)
{
    const TensorDesc in_desc[] = {input};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out_desc};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 1, 1, 1));

    const auto& in = inputs[0];
    const auto& out = outputs[0];
    const int64_t rank = in.rank;

    if (static_cast<size_t>(rank) != attrs.perm.size()) {
        return Status::invalid_argument;
    }
    for (int64_t p : attrs.perm) {
        if (p < 0 || p >= rank) {
            return Status::invalid_argument;
        }
    }
    NNOPS_TRY(detail::check_rank(rank, 1, TensorDesc::kMaxRank));
    if (!detail::is_movement_dtype(in.dtype)) {
        return Status::unsupported;
    }
    if (out.dtype != in.dtype) {
        return Status::invalid_argument;
    }
    if (!is_layout_supported(in.layout, LayoutSupport::DenseOnly) ||
        !is_layout_supported(out.layout, LayoutSupport::DenseOnly)) {
        return Status::invalid_argument;
    }
    if (out.rank != rank) {
        return Status::invalid_argument;
    }
    for (int64_t i = 0; i < rank; ++i) {
        if (out.dims[static_cast<size_t>(i)] !=
            in.dims[static_cast<size_t>(attrs.perm[static_cast<size_t>(i)])]) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

Status permute(const PermuteAttributes& attrs, TensorView& out, TensorView input,
               const ComputeContext& ctx)
{
    const TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 1, 1, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return permute_validate(attrs, i[0], o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::permute_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::permute_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
