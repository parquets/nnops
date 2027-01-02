#pragma once
/// @file non_max_suppression.hpp
/// @brief NonMaxSuppression — greedy IoU suppression per (batch, class).
///
/// ONNX NonMaxSuppression with the usual fused TopK pre-selection:
///
///   boxes  [B, N, 4]        f32 | f16 (bf16 on AArch64 CPU)
///   scores [B, C, N]        f32 | f16 (bf16 on AArch64 CPU)
///   max_output_boxes_per_class [1]  s32 | s64   optional
///   iou_threshold              [1]  f32         optional
///   score_threshold            [1]  f32         optional
///   -> indices [cap, 3] s64, num_selected [1] s64
///
/// The optional inputs are positional, as in ONNX, and may arrive as empty
/// views; a missing slot takes ONNX's default — 0 for all three, so an absent
/// max_output_boxes_per_class selects nothing. `iou_threshold` suppresses a
/// box when its IoU with an already-selected box is strictly greater.
///
/// Every row of the output is (batch_index, class_index, box_index), emitted in
/// (batch, class) order and, inside a class, in selection order (highest score
/// first). The second output is the number of rows written, `num_selected[0]`:
/// the selected count depends on data, and this library sizes every output at
/// plan time, so the caller allocates a capacity and reads back how much of it
/// the call used. `cap` in the suggested descriptor is the upper bound
/// B·C·(top_k > 0 ? min(N, top_k) : N); a caller is free to allocate less, and
/// the kernel stops at the capacity it is given.
///
/// `top_k` is the fused TopK step: before the O(n²) suppression, each
/// (batch, class) keeps only its k highest-scoring candidates above the score
/// threshold. That is what turns NMS from unusable to routine on a detector
/// with tens of thousands of anchors, and 0 disables it (all candidates).
///
/// `center_point_box` picks the box encoding: 0 is ONNX's corner form
/// [y1, x1, y2, x2], 1 its center form [x_center, y_center, width, height].
/// Boxes and scores must share a dtype; the arithmetic is f32 either way.
///
/// The suppression runs per (batch, class). The CPU route spreads that grid
/// over ctx.cpu's pool when the caller's capacity holds every class's worst
/// case and the per-task scratch stays inside its budget (32 MiB); otherwise it
/// runs serially on the calling thread. The output rows are written in
/// (batch, class) order by one pass after the parallel computation, so class k's
/// positions still follow classes 0..k-1.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct NonMaxSuppressionAttributes {
    /// 0: corner boxes [y1, x1, y2, x2] (ONNX); 1: center boxes
    /// [x_center, y_center, width, height].
    int64_t center_point_box = 0;

    /// Candidates kept per (batch, class) before suppression — the fused TopK
    /// step. 0 keeps every candidate above the score threshold.
    int64_t top_k = 0;
};

/// ---- functional API -------------------------------------------------------

/// The five positional slots, named. The three scalars may be empty views; a
/// missing slot takes ONNX's default of 0.
template <class T>
struct NonMaxSuppressionInputsT {
    T boxes;                     ///< [B, N, 4]
    T scores;                    ///< [B, C, N]
    T max_output_boxes_per_class;  ///< [1] s32 | s64, optional
    T iou_threshold;               ///< [1] f32, optional
    T score_threshold;             ///< [1] f32, optional
};

/// The views the operator reads, and the descriptors its shape query reads:
/// one definition, so the two cannot drift apart.
using NonMaxSuppressionInputs = NonMaxSuppressionInputsT<TensorView>;
using NonMaxSuppressionInputsDesc = NonMaxSuppressionInputsT<TensorDesc>;

/// The same slots as descriptors, for the shape queries.
inline NonMaxSuppressionInputsDesc non_max_suppression_descs(const NonMaxSuppressionInputs& in)
{
    return {in.boxes.desc(), in.scores.desc(), in.max_output_boxes_per_class.desc(), in.iou_threshold.desc(), in.score_threshold.desc()};
}

/// Both output descriptors in one query: indices are [cap, 3] s64 (cap is the
/// suggested upper bound B*C*(top_k > 0 ? min(N, top_k) : N)) and num_selected
/// is [1] s64.
Status non_max_suppression_output_desc(const NonMaxSuppressionAttributes& attrs,
                                       const NonMaxSuppressionInputsDesc& inputs,
                                       TensorDesc& indices, TensorDesc& num_selected);

/// Execute; the caller sizes `indices` and reads `num_selected[0]` back.
Status non_max_suppression(const NonMaxSuppressionAttributes& attrs, TensorView& indices,
                           TensorView& num_selected, const NonMaxSuppressionInputs& inputs,
                           const ComputeContext& ctx = {});

}  // namespace nnops
