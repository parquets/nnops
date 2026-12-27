#pragma once
/// @file broadcast_walk.hpp
/// @brief N-operand NumPy broadcast walks over one output index space.
///
/// Every operand is right-aligned to the output; a size-1 axis (or one the
/// operand does not have) has stride 0, so the same odometer serves all of them.
/// The chunk start is decomposed once into running offsets, and each step adds
/// the per-axis strides, so the inner loop has no division.
///
/// `broadcast_walk` walks one element per step (the general shape).
/// `broadcast_walk_run` walks one *contiguous output run* per step: every
/// operand's innermost stride is 0 (broadcast) or 1 (aligned), so the inner loop
/// can load whole vectors and the per-element odometer disappears. That is the
/// shape of every bias/mask broadcast a graph actually runs, and it is what
/// makes the trailing dimension vectorizable.

#include "nnops/core/compute_context.hpp"
#include "nnops/core/tensor_view.hpp"

#include <algorithm>
#include <cstdint>

namespace nnops::backend::cpu {

/// body(out_offset, in_offsets) for every output element.
template <int N, class F>
inline void broadcast_walk(const TensorView& out, const TensorView* ins, const ComputeContext& ctx,
                           F&& body)
{
    const int64_t rank = out.rank();
    const int64_t numel = out.numel();
    if (numel <= 0) {
        return;
    }

    int64_t dims[8], ostr[8];
    for (int64_t d = 0; d < rank; ++d) {
        dims[d] = out.shape(d);
        ostr[d] = out.stride_elems(d);
    }

    int64_t istr[N][8];
    for (int k = 0; k < N; ++k) {
        const int64_t r = ins[k].rank();
        for (int64_t d = 0; d < rank; ++d) {
            const int64_t i = d - (rank - r);
            istr[k][d] = (i < 0 || ins[k].shape(i) == 1) ? 0 : ins[k].stride_elems(i);
        }
    }

    // Balanced tasks sized from the team rather than a fixed 64k-element
    // chunk: small graphs (a 28x28 SE scale, a 14x14 bias add) otherwise ran
    // the whole op in one task while the pool sat idle.
    constexpr int64_t kMinTaskElems = 2048;
    const int64_t workers = std::max<int64_t>(1, ctx.cpu.thread_count());
    const int64_t max_tasks = std::max<int64_t>(1, numel / kMinTaskElems);
    const int64_t tasks = std::min<int64_t>(max_tasks, workers * 2);

    ctx.cpu.run_with_work(numel, kMinParallelElemsPerThread, 0, tasks,
                          [&](int64_t ci) {
        const int64_t begin = ci * numel / tasks;
        const int64_t end = (ci + 1) * numel / tasks;

        int64_t idx[8] = {};
        int64_t rem = begin;
        for (int64_t d = rank - 1; d >= 0; --d) {
            idx[d] = (dims[d] > 0) ? rem % dims[d] : 0;
            rem = (dims[d] > 0) ? rem / dims[d] : 0;
        }

        int64_t off[N] = {};
        int64_t oo = 0;
        for (int64_t d = 0; d < rank; ++d) {
            for (int k = 0; k < N; ++k) {
                off[k] += idx[d] * istr[k][d];
            }
            oo += idx[d] * ostr[d];
        }

        for (int64_t n = begin; n < end; ++n) {
            body(oo, static_cast<const int64_t*>(off));

            for (int64_t d = rank - 1; d >= 0; --d) {
                ++idx[d];
                for (int k = 0; k < N; ++k) {
                    off[k] += istr[k][d];
                }
                oo += ostr[d];
                if (idx[d] < dims[d]) {
                    break;
                }
                idx[d] = 0;
                for (int k = 0; k < N; ++k) {
                    off[k] -= istr[k][d] * dims[d];
                }
                oo -= ostr[d] * dims[d];
            }
        }
    });
}

/// Run-walking broadcast: `body(out_off, in_offs, in_steps, run)` once per
/// contiguous output run, `in_steps[k]` being 0 (the operand broadcasts along
/// the run) or 1 (it advances with it).
template <int N, class F>
inline void broadcast_walk_run(const TensorView& out, const TensorView* ins,
                               const ComputeContext& ctx, F&& body)
{
    const int64_t rank = out.rank();
    const int64_t numel = out.numel();
    if (numel <= 0) {
        return;
    }

    // The run is the innermost axis when it is one contiguous physical step; a
    // view whose last axis steps by more than one falls back to one element per
    // step, with that axis folded into the walked index space.
    const bool tail_unit = (rank >= 1) && (out.stride_elems(rank - 1) == 1);
    const int64_t run = tail_unit ? out.shape(rank - 1) : 1;
    const int64_t odim_end = tail_unit ? rank - 1 : rank;
    const int64_t num_outer = (run > 0) ? numel / run : 0;
    if (num_outer <= 0) {
        return;
    }

    int64_t odims[8], ostr[8];
    for (int64_t d = 0; d < rank; ++d) {
        odims[d] = out.shape(d);
        ostr[d] = out.stride_elems(d);
    }

    int64_t istr[N][8];
    int64_t istep[N];
    for (int k = 0; k < N; ++k) {
        const int64_t r = ins[k].rank();
        for (int64_t d = 0; d < rank; ++d) {
            const int64_t i = d - (rank - r);
            istr[k][d] = (i < 0 || ins[k].shape(i) == 1) ? 0 : ins[k].stride_elems(i);
        }
        // Right-aligned, so the output's innermost axis maps to the operand's
        // innermost one whenever the operand has it — stride 1 in either layout.
        istep[k] = tail_unit ? istr[k][rank - 1] : 0;
    }

    // Balanced run ranges: target a few tasks per participant, bounded by a
    // minimum work per task, split evenly so the last range is not a tiny
    // straggler that leaves workers idle in the final wave.
    constexpr int64_t kMinTaskElems = 2048;
    const int64_t workers = std::max<int64_t>(1, ctx.cpu.thread_count());
    const int64_t max_tasks = std::max<int64_t>(1, numel / kMinTaskElems);
    const int64_t tasks = std::min<int64_t>({num_outer, max_tasks, workers * 2});

    ctx.cpu.run_with_work(numel, kMinParallelElemsPerThread, 0, tasks,
                          [&](int64_t ti) {
        const int64_t begin = ti * num_outer / tasks;
        const int64_t end = (ti + 1) * num_outer / tasks;

        int64_t idx[8] = {};
        int64_t rem = begin;
        for (int64_t d = odim_end - 1; d >= 0; --d) {
            idx[d] = (odims[d] > 0) ? rem % odims[d] : 0;
            rem = (odims[d] > 0) ? rem / odims[d] : 0;
        }

        int64_t off[N] = {};
        int64_t oo = 0;
        for (int64_t d = 0; d < odim_end; ++d) {
            for (int k = 0; k < N; ++k) {
                off[k] += idx[d] * istr[k][d];
            }
            oo += idx[d] * ostr[d];
        }

        for (int64_t n = begin; n < end; ++n) {
            body(oo, static_cast<const int64_t*>(off), static_cast<const int64_t*>(istep), run);

            for (int64_t d = odim_end - 1; d >= 0; --d) {
                ++idx[d];
                for (int k = 0; k < N; ++k) {
                    off[k] += istr[k][d];
                }
                oo += ostr[d];
                if (idx[d] < odims[d]) {
                    break;
                }
                idx[d] = 0;
                for (int k = 0; k < N; ++k) {
                    off[k] -= istr[k][d] * odims[d];
                }
                oo -= ostr[d] * odims[d];
            }
        }
    });
}

} // namespace nnops::backend::cpu
