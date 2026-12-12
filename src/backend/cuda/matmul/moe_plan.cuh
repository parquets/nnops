/// @file moe_plan.cuh
/// @brief The per-expert m-tile prefix a grouped MoE stage walks.
///
/// A grouped launch's grid was sized by the route count's upper bound — the
/// worst case that every route lands on one expert — which made a balanced
/// E = 64 layer launch 16x the useful blocks, nearly all exiting. The real
/// count is `sum(ceil(rows_e / BM))`, and that is bounded by
/// `ceil(total/BM) + E` because each expert overstates its row count by less
/// than one tile. The prefix is built on the device after the route counts are
/// known, so the host still never sees them; it sizes the grid by the bound and
/// the kernel skips the few blocks past the real total.

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace nnops::backend::cuda {

/// off[e]..off[e+1] is expert e's route range; mt_off[e] is its first m-tile
/// index and mt_off[E] the total tile count. One thread, E entries.
static __global__ void moe_mtile_kernel(const int32_t* off, int32_t* mt_off, int experts, int bm)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int32_t acc = 0;
    mt_off[0] = 0;
    for (int e = 0; e < experts; ++e) {
        const int32_t rows = off[e + 1] - off[e];
        acc += (rows + bm - 1) / bm;
        mt_off[e + 1] = acc;
    }
}

/// The grouped launcher's tile rule, shared with the host that sizes the
/// stages: a full 128 rows an expert take the deep row, sixteen or fewer the
/// 16-row thin one, everything else the plain 64x64 row.
inline bool moe_deep_rows(int64_t m, int64_t experts) noexcept
{
    return experts > 0 && m >= 128 * experts;
}

inline bool moe_thin_rows(int64_t m, int64_t experts) noexcept
{
    return experts > 0 && m <= 16 * experts;
}

/// The expert owning flat m tile `idx`; mt_off is nondecreasing.
__device__ __forceinline__ int moe_mtile_expert(const int32_t* mt_off, int experts, int idx)
{
    int lo = 0;
    int hi = experts - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (mt_off[mid] <= idx) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

} // namespace nnops::backend::cuda
