/// @file non_max_suppression.cpp
/// @brief NonMaxSuppression operator dispatch (two outputs, like TopK).

#include "nnops/ops/non_max_suppression.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"

#include <algorithm>

namespace nnops {

namespace backend::cpu {
Status nms_cpu(const NonMaxSuppressionAttributes& attrs, TensorView& indices,
               TensorView& num_selected, std::span<const TensorView> inputs,
               const ComputeContext& ctx);
}

#ifdef NNOPS_HAS_CUDA
namespace backend::cuda {
Status nms_cuda(const NonMaxSuppressionAttributes& attrs, TensorView& indices,
                TensorView& num_selected, std::span<const TensorView> inputs,
                const ComputeContext& ctx);
}
#endif

Status non_max_suppression_output_desc(const NonMaxSuppressionAttributes& attrs,
                                       const NonMaxSuppressionInputsDesc& in,
                                       TensorDesc& indices, TensorDesc& num_selected)
{
    // Suggested capacity: every (batch, class) can select at most its candidate
    // count, and top_k caps that. The count output says what was used.
    int64_t cap = 0;
    if (in.boxes.rank == 3 && in.scores.rank == 3) {
        const int64_t B = in.boxes.dims[0];
        const int64_t N = in.boxes.dims[1];
        const int64_t C = in.scores.dims[1];
        const int64_t per_class = attrs.top_k > 0 ? std::min(attrs.top_k, N) : N;
        cap = B * C * per_class;
    }

    indices = TensorDesc{};
    indices.rank = 2;
    indices.dtype = DataType::s64;
    indices.layout = TensorLayout::Dense;
    indices.dims.resize(2);
    indices.dims[0] = cap;
    indices.dims[1] = 3;

    num_selected = TensorDesc{};
    num_selected.rank = 1;
    num_selected.dtype = DataType::s64;
    num_selected.layout = TensorLayout::Dense;
    num_selected.dims.resize(1);
    num_selected.dims[0] = 1;
    return Status::ok;
}

namespace {

/// A [1] scalar slot. Rank 0 is how an absent (empty) optional view reaches
/// validate(), so it is accepted and the kernel's is_empty() decides.
bool scalar_slot_ok(const TensorDesc& d, bool integral)
{
    if (d.rank <= 0) {
        return true;  // absent
    }
    if (d.rank != 1 || d.dims[0] != 1) {
        return false;
    }
    return integral ? detail::dtype_admitted<DataType::s64, DataType::s32>(d.dtype)
                    : d.dtype == DataType::f32;
}

} // anonymous namespace

Status non_max_suppression_validate(const NonMaxSuppressionAttributes& attrs,
                                    const NonMaxSuppressionInputsDesc& in,
                                    const TensorDesc& indices, const TensorDesc& num_selected)
{
    const TensorDesc slots[] = {in.boxes, in.scores, in.max_output_boxes_per_class,
                               in.iou_threshold, in.score_threshold};
    size_t n_in = 5;
    while (n_in > 2 && slots[n_in - 1].rank == 0) { --n_in; }
    const std::span<const TensorDesc> inputs(slots, n_in);
    const TensorDesc out_arr[] = {indices, num_selected};
    const std::span<const TensorDesc> outputs(out_arr, 2);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 5, 2));
    if (attrs.center_point_box != 0 && attrs.center_point_box != 1) {
        return Status::invalid_argument;
    }
    if (attrs.top_k < 0) {
        return Status::invalid_argument;
    }

    const TensorDesc& boxes = inputs[0];
    const TensorDesc& scores = inputs[1];
    NNOPS_TRY(detail::check_rank(boxes.rank, 3, 3));
    NNOPS_TRY(detail::check_rank(scores.rank, 3, 3));
    if (boxes.dims[2] != 4) {
        return Status::invalid_argument;
    }
    if (boxes.dims[0] != scores.dims[0] || scores.dims[2] != boxes.dims[1]) {
        return Status::invalid_argument;
    }
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(boxes.dtype) ||
        scores.dtype != boxes.dtype) {
        return Status::unsupported;
    }

    // Optional scalars: max_output (integral), iou / score (float).
    if (inputs.size() >= 3 && !scalar_slot_ok(inputs[2], true)) {
        return Status::invalid_argument;
    }
    if (inputs.size() >= 4 && !scalar_slot_ok(inputs[3], false)) {
        return Status::invalid_argument;
    }
    if (inputs.size() >= 5 && !scalar_slot_ok(inputs[4], false)) {
        return Status::invalid_argument;
    }

    if (outputs[0].rank != 2 || outputs[0].dims[1] != 3 ||
        outputs[0].dtype != DataType::s64 || outputs[0].layout != TensorLayout::Dense) {
        return Status::invalid_argument;
    }
    if (outputs[1].rank != 1 || outputs[1].dims[0] != 1 ||
        outputs[1].dtype != DataType::s64 || outputs[1].layout != TensorLayout::Dense) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status non_max_suppression(const NonMaxSuppressionAttributes& attrs, TensorView& indices,
                           TensorView& num_selected, const NonMaxSuppressionInputs& in,
                           const ComputeContext& ctx)
{
    // The three optional scalar slots may arrive as empty views; trailing
    // empties are dropped from the positional list the kernel sees.
    const TensorView ins[] = {in.boxes,          in.scores,   in.max_output_boxes_per_class,
                              in.iou_threshold,  in.score_threshold};
    size_t n = 5;
    while (n > 2 && ins[n - 1].is_empty()) {
        --n;
    }
    NNOPS_TRY(detail::check_counts(n, 2, 2, 5, 2));
    if (ins[0].is_empty() || ins[1].is_empty() || indices.is_empty() ||
        num_selected.is_empty()) {
        return Status::invalid_argument;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!ins[i].is_empty() && ins[i].data_type() == DataType::bf16 &&
            !detail::backend_has_bf16(ctx.backend)) {
            return Status::unsupported;
        }
    }
    NNOPS_TRY(non_max_suppression_validate(attrs, non_max_suppression_descs(in),
                                           indices.desc(), num_selected.desc()));

    const std::span<const TensorView> view_in(ins, n);
    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::nms_cpu(attrs, indices, num_selected, view_in, ctx);
#ifdef NNOPS_HAS_CUDA
    case Backend::CUDA:
        return backend::cuda::nms_cuda(attrs, indices, num_selected, view_in, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
