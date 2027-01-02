/// @file non_max_suppression.cpp
/// @brief CPU NonMaxSuppression — per-(batch, class) greedy IoU suppression.
///
/// One (batch, class) at a time: score-threshold the candidates, then walk
/// them in (score desc, box index asc) order until the capacity is kept. The
/// walk is a prefix of the sorted order, so it runs a max-heap popped lazily
/// instead of sorting every candidate; `top_k` caps how many candidates may be
/// examined. A candidate is one 64-bit key (order-preserving score in the high
/// half, inverted index in the low half), with a struct heap fallback beyond
/// 2^32 boxes. Boxes whose IoU with an already-kept box is above the threshold
/// are suppressed. The check scans eight kept boxes per vector: the selected
/// set is held as separate x1/y1/x2/y2/area planes, so it is max over lanes
/// with no gathers.
///
/// The box corners and areas are decoded once per batch, not once per class and
/// not once per comparison: the suppression loop then reads a packed
/// [x1, y1, x2, y2, area] array instead of re-reading and re-normalizing the
/// boxes for every pair (the shape onnxruntime's SuppressByIOU pays for). The
/// candidates and the kept indices come from the context's scratch arena.
///
/// The per-class order is (score desc, box index asc), which makes ties
/// deterministic — ONNX leaves ties unspecified. The output is written in
/// (batch, class) order and truncated at the capacity the caller allocated;
/// num_selected[0] is the number of rows actually written.

#include "nnops/ops/non_max_suppression.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "common/dtype_dispatch.hpp"
#include "common/scratch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace nnops::backend::cpu {

using namespace nnops::simd;

namespace {

/// Corner form, normalized (x1 <= x2, y1 <= y2), with the area precomputed.
struct Box {
    float x1, y1, x2, y2, area;
};

/// Scalar IoU, only for the < 8-box tail of the selected set.
inline float box_iou(const Box& a, const Box& b)
{
    if (a.area <= 0.0f || b.area <= 0.0f) {
        return 0.0f;
    }
    const float iw = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    if (iw <= 0.0f) {
        return 0.0f;
    }
    const float ih = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    if (ih <= 0.0f) {
        return 0.0f;
    }
    const float inter = iw * ih;
    const float uni = a.area + b.area - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

/// Largest IoU between @p box and the `n` selected boxes in the structure-of-
/// arrays planes. The division is by `max(union, tiny)`: a degenerate union
/// carries zero intersection, so the guarded quotient is 0 rather than NaN,
/// and the max over lanes needs no mask arithmetic.
inline float max_iou_against_selected(const Box& box, const float* sx1, const float* sy1,
                                      const float* sx2, const float* sy2, const float* sarea,
                                      int64_t n)
{
    constexpr int64_t L = simd_default_lane_f32;
    float max_iou = 0.0f;
    int64_t k = 0;
    for (; k + L <= n; k += L) {
        const auto ix1 = v_max(v_load(sx1 + k), v_set1_f32x8(box.x1));
        const auto ix2 = v_min(v_load(sx2 + k), v_set1_f32x8(box.x2));
        const auto iw = v_max(v_sub(ix2, ix1), v_zero_f32x8());
        const auto iy1 = v_max(v_load(sy1 + k), v_set1_f32x8(box.y1));
        const auto iy2 = v_min(v_load(sy2 + k), v_set1_f32x8(box.y2));
        const auto ih = v_max(v_sub(iy2, iy1), v_zero_f32x8());
        const auto inter = v_mul(iw, ih);
        const auto uni =
            v_sub(v_add(v_load(sarea + k), v_set1_f32x8(box.area)), inter);
        const auto ratio = v_div(inter, v_max(uni, v_set1_f32x8(1e-30f)));
        max_iou = std::max(max_iou, v_reduce_max(ratio));
    }
    for (; k < n; ++k) {
        max_iou = std::max(max_iou, box_iou(box, Box{sx1[k], sy1[k], sx2[k], sy2[k], sarea[k]}));
    }
    return max_iou;
}

struct Candidate {
    float score;
    int64_t index;
};

template <typename T>
void nms_impl(const NonMaxSuppressionAttributes& attrs, TensorView& indices_out,
              TensorView& count_out, std::span<const TensorView> inputs,
              const ComputeContext& ctx)
{
    const auto& boxes = inputs[0];
    const auto& scores = inputs[1];

    const int64_t B = boxes.shape(0);
    const int64_t N = boxes.shape(1);
    const int64_t C = scores.shape(1);

    const bool has_max = inputs.size() >= 3 && !inputs[2].is_empty();
    const bool has_iou = inputs.size() >= 4 && !inputs[3].is_empty();
    const bool has_score = inputs.size() >= 5 && !inputs[4].is_empty();

    int64_t max_out = 0;
    if (has_max) {
        const auto& v = inputs[2];
        max_out = (v.data_type() == DataType::s32) ? static_cast<int64_t>(v.ptr<int32_t>()[0])
                                                   : v.ptr<int64_t>()[0];
        if (max_out < 0) {
            max_out = 0;
        }
    }
    const float iou_thr = has_iou ? inputs[3].ptr<float>()[0] : 0.0f;
    const float score_thr = has_score ? inputs[4].ptr<float>()[0] : 0.0f;

    const bool center_box = attrs.center_point_box == 1;
    const int64_t top_k = attrs.top_k;

    auto* out = indices_out.ptr<int64_t>();
    const int64_t cap = indices_out.shape(0);

    const auto* boxes_ptr = boxes.ptr<T>();
    const auto* scores_ptr = scores.ptr<T>();
    const int64_t bs0 = boxes.stride_elems(0);
    const int64_t bs1 = boxes.stride_elems(1);
    const int64_t ss0 = scores.stride_elems(0);
    const int64_t ss1 = scores.stride_elems(1);

    int64_t written = 0;
    if (max_out == 0 || cap == 0 || N == 0) {
        count_out.ptr<int64_t>()[0] = 0;
        return;
    }

    const int64_t keep_cap = std::min(max_out, N);
    const auto decode_box = [&](const T* p) {
        const float a = s_load(&p[0]);
        const float b = s_load(&p[1]);
        const float c = s_load(&p[2]);
        const float d = s_load(&p[3]);
        Box bx;
        if (center_box) {
            // [x_center, y_center, width, height].
            bx.x1 = a - c * 0.5f;
            bx.x2 = a + c * 0.5f;
            bx.y1 = b - d * 0.5f;
            bx.y2 = b + d * 0.5f;
        } else {
            // ONNX's corner form is [y1, x1, y2, x2].
            bx.y1 = a;
            bx.y2 = c;
            bx.x1 = b;
            bx.x2 = d;
        }
        if (bx.x2 < bx.x1) {
            std::swap(bx.x1, bx.x2);
        }
        if (bx.y2 < bx.y1) {
            std::swap(bx.y1, bx.y2);
        }
        bx.area = (bx.x2 - bx.x1) * (bx.y2 - bx.y1);
        return bx;
    };

    // Greedy suppression of one (batch, class): score-threshold, then walk the
    // candidates in (score desc, index asc) order until keep_cap boxes are kept.
    // That walk is a prefix of the sorted order, so instead of sorting all m
    // candidates (the old O(m log m) cost, ~110k compares for 8400 boxes even
    // when 8 boxes are kept) a max-heap is built once and popped lazily: only
    // the examined candidates pay log m, and a full sort's order is reproduced
    // exactly. top_k caps how many candidates may be examined. Returns the
    // number of kept rows written to `kept` (at most keep_cap).
    //
    // Each candidate is one 8-byte heap key: the float's order-preserving u32
    // (ascending: negative floats below positive ones, -0 normalized to +0) in
    // the high half and the bitwise-inverted index in the low half, so a plain
    // max-heap pop yields the best (highest score, then smallest index) with
    // one integer compare and an 8-byte move instead of a 16-byte Candidate.
    // Box counts beyond 2^32 fall back to the struct heap.
    const auto score_order = [](float s) {
        uint32_t bits;
        std::memcpy(&bits, &s, sizeof(bits));
        if ((bits & 0x7FFFFFFFu) == 0) {
            bits = 0;  // -0 and +0 compare equal in the reference order
        }
        return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
    };
    const auto ranks_after = [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) {
            return a.score < b.score;
        }
        return a.index > b.index;
    };
    const auto suppress = [&](const Box* corners_b, const T* scores_row, Candidate* cand,
                              float* sel, int64_t* kept) -> int64_t {
        // The selected set is held as five structure-of-arrays planes so the
        // suppression check is a straight vector walk.
        float* sx1 = sel;
        float* sy1 = sel + keep_cap;
        float* sx2 = sel + 2 * keep_cap;
        float* sy2 = sel + 3 * keep_cap;
        float* sarea = sel + 4 * keep_cap;
        int64_t nkept = 0;
        const auto accept = [&](int64_t idx) {
            const Box& box = corners_b[idx];
            if (nkept > 0 &&
                max_iou_against_selected(box, sx1, sy1, sx2, sy2, sarea, nkept) > iou_thr) {
                return;
            }
            sx1[nkept] = box.x1;
            sy1[nkept] = box.y1;
            sx2[nkept] = box.x2;
            sy2[nkept] = box.y2;
            sarea[nkept] = box.area;
            kept[nkept] = idx;
            ++nkept;
        };

        if (N <= int64_t{0xFFFFFFFF}) {
            auto* keys = reinterpret_cast<uint64_t*>(cand);
            int64_t m = 0;
            for (int64_t i = 0; i < N; ++i) {
                const float s = s_load(&scores_row[i]);
                if (s > score_thr) {
                    keys[m++] = (static_cast<uint64_t>(score_order(s)) << 32) |
                                static_cast<uint32_t>(~static_cast<uint32_t>(i));
                }
            }
            if (m == 0) {
                return 0;
            }
            const int64_t examine_cap = (top_k > 0 && top_k < m) ? top_k : m;
            std::make_heap(keys, keys + m);
            for (int64_t examined = 0; examined < examine_cap && nkept < keep_cap; ++examined) {
                std::pop_heap(keys, keys + m);
                --m;
                const int64_t idx = static_cast<int64_t>(~static_cast<uint32_t>(keys[m]));
                accept(idx);
            }
            return nkept;
        }

        int64_t m = 0;
        for (int64_t i = 0; i < N; ++i) {
            const float s = s_load(&scores_row[i]);
            if (s > score_thr) {
                cand[m++] = Candidate{s, i};
            }
        }
        if (m == 0) {
            return 0;
        }
        const int64_t examine_cap = (top_k > 0 && top_k < m) ? top_k : m;
        std::make_heap(cand, cand + m, ranks_after);
        for (int64_t examined = 0; examined < examine_cap && nkept < keep_cap; ++examined) {
            std::pop_heap(cand, cand + m, ranks_after);
            --m;
            accept(cand[m].index);
        }
        return nkept;
    };

    const int64_t units = B * C;
    // Per-class work is independent, so the (batch, class) grid runs across the
    // pool. The per-task buffers are bounded; a call whose worst case would
    // exceed the budget (huge top_k, many classes) keeps the serial route.
    const size_t cand_bytes = static_cast<size_t>(units) * static_cast<size_t>(N) *
                              sizeof(Candidate);
    const size_t kept_bytes = static_cast<size_t>(units) * static_cast<size_t>(keep_cap) *
                              sizeof(int64_t);
    const size_t box_bytes = static_cast<size_t>(B) * static_cast<size_t>(N) * sizeof(Box);
    const size_t sel_bytes = static_cast<size_t>(units) * static_cast<size_t>(keep_cap) *
                             5 * sizeof(float);
    constexpr size_t kParallelBudget = size_t{32} << 20;
    // Only when the caller's capacity can hold every class's worst case: a
    // smaller capacity lets the serial route stop as soon as the output is
    // full, which is cheaper than finishing the remaining classes in parallel.
    if (ctx.cpu.parallel_for && units > 1 && cap >= units * keep_cap &&
        cand_bytes + kept_bytes + box_bytes + sel_bytes <= kParallelBudget) {
        ScratchArray<Box> corners(ctx, static_cast<size_t>(B) * static_cast<size_t>(N));
        ScratchArray<Candidate> cands(ctx, static_cast<size_t>(units) * static_cast<size_t>(N));
        ScratchArray<float> sels(ctx, static_cast<size_t>(units) * static_cast<size_t>(keep_cap) *
                                          5);
        ScratchArray<int64_t> keepl(ctx,
                                    static_cast<size_t>(units) * static_cast<size_t>(keep_cap));
        ScratchArray<int64_t> counts(ctx, static_cast<size_t>(units));
        if (corners && cands && sels && keepl && counts) {
            ctx.cpu.run(0, B, [&](int64_t bi) {
                const int64_t base_b = bi * bs0;
                Box* cb = corners.data() + bi * N;
                for (int64_t i = 0; i < N; ++i) {
                    cb[i] = decode_box(boxes_ptr + base_b + i * bs1);
                }
            });
            ctx.cpu.run(0, units, [&](int64_t u) {
                const int64_t bi = u / C;
                const int64_t ci = u % C;
                const int64_t base_s = bi * ss0 + ci * ss1;
                counts[static_cast<size_t>(u)] =
                    suppress(corners.data() + bi * N, scores_ptr + base_s,
                             cands.data() + u * N, sels.data() + u * keep_cap * 5,
                             keepl.data() + u * keep_cap);
            });
            // Write in (batch, class) order, truncated at the caller's capacity.
            int64_t written2 = 0;
            for (int64_t u = 0; u < units && written2 < cap; ++u) {
                const int64_t bi = u / C;
                const int64_t ci = u % C;
                const int64_t n = counts[static_cast<size_t>(u)];
                const int64_t* kp = keepl.data() + u * keep_cap;
                for (int64_t j = 0; j < n && written2 < cap; ++j) {
                    out[written2 * 3 + 0] = bi;
                    out[written2 * 3 + 1] = ci;
                    out[written2 * 3 + 2] = kp[j];
                    ++written2;
                }
            }
            count_out.ptr<int64_t>()[0] = written2;
            return;
        }
    }

    ScratchArray<Candidate> cand(ctx, static_cast<size_t>(N));
    ScratchArray<Box> corners(ctx, static_cast<size_t>(N));
    ScratchArray<float> sel(ctx, static_cast<size_t>(keep_cap) * 5);
    ScratchArray<int64_t> kept(ctx, static_cast<size_t>(keep_cap));

    for (int64_t bi = 0; bi < B && written < cap; ++bi) {
        const int64_t base_b = bi * bs0;
        for (int64_t i = 0; i < N; ++i) {
            corners[static_cast<size_t>(i)] = decode_box(boxes_ptr + base_b + i * bs1);
        }
        for (int64_t ci = 0; ci < C && written < cap; ++ci) {
            const int64_t base_s = bi * ss0 + ci * ss1;
            const int64_t n = suppress(corners.data(), scores_ptr + base_s, cand.data(),
                                       sel.data(), kept.data());
            for (int64_t j = 0; j < n && written < cap; ++j) {
                out[written * 3 + 0] = bi;
                out[written * 3 + 1] = ci;
                out[written * 3 + 2] = kept[static_cast<size_t>(j)];
                ++written;
            }
        }
    }

    count_out.ptr<int64_t>()[0] = written;
}

} // anonymous namespace

Status nms_cpu(const NonMaxSuppressionAttributes& attrs, TensorView& indices,
               TensorView& num_selected, std::span<const TensorView> inputs,
               const ComputeContext& ctx)
{
    if (!dispatch_f32_f16(inputs[0].data_type(), "nms_cpu", [&](auto tag) {
            using T = typename decltype(tag)::type;
            nms_impl<T>(attrs, indices, num_selected, inputs, ctx);
        })) {
        return Status::unsupported;
    }
    return Status::ok;
}

} // namespace nnops::backend::cpu
