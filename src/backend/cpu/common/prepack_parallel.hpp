#pragma once
/// @file prepack_parallel.hpp
/// @brief Participant and serial-gate policy for weight-prepack regions.
///
/// Prepack regions are many small, one-shot jobs at model load. Driving them
/// through the full inference pool oversubscribes them (and on a hybrid CPU
/// leaves the big cores waiting for little-core stragglers), while a region
/// with only a few KB of weight gains nothing from a fork/join at all. This
/// helper caps the team to the fast-core count (at least four participants when
/// the pool offers them, or 8 without a fast-core count) and keeps tiny weights
/// serial; the backend's own parallel_for hook remains the fallback when no
/// capped variant was installed.

#include "nnops/core/compute_context.hpp"
#include "nnops/detail/simd/cpu_features.hpp"
#include "nnops/core/parallel_for.hpp"

#include <algorithm>
#include <cstdint>

namespace nnops::backend::cpu::prepack {

inline int max_threads(const ComputeContext& ctx) noexcept
{
    const int slots = ctx.cpu.thread_slot_count();
    if (slots <= 1) {
        return 1;
    }
    int fast = 0;
    fast = simd::CpuFeatures::get().fast_core_count();
    // At least four participants when the pool offers them: on a big.LITTLE
    // phone two big cores still benefit from the extra pair on a big Winograd
    // transform, and a six-P-core desktop stops at its fast count.
    const int cap = fast > 0 ? std::max(fast, 4) : 8;
    return std::min(slots, cap);
}

/// Run the prepack range [begin, end). @p total_work_bytes is the number of
/// weight bytes touched; below @p min_bytes_per_thread per participant the
/// region stays on the caller, avoiding a barrier that costs more than the
/// copy.
inline void run(const ComputeContext& ctx, int64_t begin, int64_t end,
                int64_t total_work_bytes, int64_t min_bytes_per_thread,
                const ParallelForBody& body)
{
    const int64_t count = end - begin;
    if (count <= 0) {
        return;
    }
    int64_t participants = std::min<int64_t>(count, max_threads(ctx));
    if (total_work_bytes > 0 && min_bytes_per_thread > 0) {
        const int64_t by_work =
            std::max<int64_t>(1, total_work_bytes / min_bytes_per_thread);
        participants = std::min(participants, by_work);
    }
    if (participants <= 1 || !ctx.cpu.parallel_for) {
        for (int64_t i = begin; i < end; ++i) {
            body(i);
        }
        return;
    }
    if (ctx.cpu.parallel_for_threads) {
        ctx.cpu.parallel_for_threads(begin, end, body, participants);
    } else {
        ctx.cpu.parallel_for(begin, end, body);
    }
}

} // namespace nnops::backend::cpu::prepack
