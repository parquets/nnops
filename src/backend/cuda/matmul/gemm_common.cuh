/// @file gemm_common.cuh
/// @brief The shared half of the dense GEMM contract: the parameter struct,
///        the shared epilogue, the batch/block/split geometry, the device
///        queries, and the split-K scratch.
///
/// Everything but the tile algebra lives here, so a kernel that fills its own
/// panels -- the int8 engines, and the conv policies built on the hand-written
/// PTX mainloops -- can include it without the tile machinery.

#pragma once

#include "matmul_dense_host.hpp"
#include "../common/device.hpp"
#include "../common/workspace.hpp"

#include <nnops/core/epilogue.hpp>
#include <nnops/core/status.hpp>
#include <detail/bench_knobs.hpp>
#include "../qdq_stage.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace nnops::backend::cuda {

/// The batch axes a kernel carries: with the two matrix axes a CUDA MatMul or
/// Linear is rank six at most. `GemmParams::batch_size` is sized by this.
inline constexpr int kGemmMaxBatchRank = 4;

/// gridDim is 16-bit on every axis. Three counts have to stay under it: the
/// flattened batch on blockIdx.z (times the k splits), the same batch on
/// blockIdx.y in the split-K reduce pass, and the f32 tile's n axis, which walks
/// blockIdx.y. The front end refuses a call that would overflow any of them.
inline constexpr int64_t kGemmMaxGridAxis = 65535;

/// One row of a tile menu: the CTA shape and the `__launch_bounds__` residency
/// the split heuristic measures the grid against. The f16, f32 and q4 engines
/// each keep a table of these, so the struct lives here rather than three times
/// over.
struct TileDesc {
    int bm, bn, bk, threads, min_blocks;
};

/// The dense GEMM's element formats: the f32 SIMT tile, or one of the two
/// 2-byte tensor-core formats (same MMA shape, different operand format).
enum class GemmElem {
    F32,
    F16,
    BF16
};

// ============================================================
// Epilogue
// ============================================================

__device__ inline float gemm_apply_epilogue(EpilogueActivateType ep, float alpha, float beta,
                                            float x)
{
    switch (ep) {
    case EpilogueActivateType::None:
        return x;
    case EpilogueActivateType::Relu:
        return fmaxf(x, 0.0f);
    case EpilogueActivateType::Relu6:
        return fminf(fmaxf(x, 0.0f), 6.0f);
    case EpilogueActivateType::LeakyRelu:
        return (x > 0.0f) ? x : alpha * x;
    case EpilogueActivateType::Sigmoid:
        return 1.0f / (1.0f + expf(-x));
    case EpilogueActivateType::Tanh:
        return tanhf(x);
    case EpilogueActivateType::Gelu: {
        constexpr float c = 0.7978845608028654f;
        return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
    }
    case EpilogueActivateType::Silu:
        return x / (1.0f + expf(-x));
    case EpilogueActivateType::HardSwish: {
        const float r = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
        return x * r * (beta / 6.0f);
    }
    case EpilogueActivateType::Elu:
        return (x > 0.0f) ? x : alpha * (expf(x) - 1.0f);
    case EpilogueActivateType::GeluExact:
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
    }
    return x;
}

/// The whole epilogue chain in its contract order: round trip, clip, activation.
__device__ inline float gemm_finish_epilogue(const QdqStage& q, EpilogueActivateType ep,
                                             float alpha, float beta, float min_clip,
                                             float max_clip, float x)
{
    x = gemm_apply_qdq(q, x);
    x = fminf(fmaxf(x, min_clip), max_clip);
    return gemm_apply_epilogue(ep, alpha, beta, x);
}

template <class Elem> __device__ inline float gemm_to_float(Elem x) { return float(x); }

template <> __device__ inline float gemm_to_float<float>(float x) { return x; }

// ============================================================
// Geometry
// ============================================================

/// The status of the launches issued since the last check: every engine's
/// entry point ends on it.
inline Status cuda_launch_status()
{
    return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
}

namespace detail {

constexpr int kGemmThreads = 128;

/// Reorder the (m, n) tile grid into strips of `Raster` m tiles so the CTAs of
/// one strip walk n before m and reuse the strip's B panels from L2. A zero
/// strip leaves the plain order. Explicit grouped coordinates skip this.
template <int Raster>
__device__ inline void gemm_raster_tile(int& blk_m, int& blk_n)
{
    if constexpr (Raster <= 0) {
        return;
    } else {
        const int bm = int(gridDim.x), bn = int(gridDim.y);
        const int gsize = Raster * bn;
        const int full = bm / Raster;
        const int bid = blk_n * bm + blk_m;
        if (bid < full * gsize) {
            const int gid = bid / gsize;
            const int idx = bid - gid * gsize;
            blk_m = gid * Raster + idx % Raster;
            blk_n = idx / Raster;
        } else {
            const int rem = bm - full * Raster;
            const int idx = bid - full * gsize;
            blk_m = full * Raster + idx % rem;
            blk_n = idx / rem;
        }
    }
}

/// Shared memory a block can ask for on this class of part (GA10x: 128 KB minus
/// the L1 carveout). A tile's `blocks` target has to fit under it.
constexpr int kSmemPerSm = 100 * 1024;

/// The batch index a block owns. Without split-K it is blockIdx.z; with it,
/// blockIdx.z carries batch · k_splits + split, split varying fastest so the
/// slices of one matrix land on different waves of the scheduler.
__device__ inline int gemm_block_batch(const GemmParams& p)
{
    const int z = int(blockIdx.z);
    return p.k_splits > 1 ? z / p.k_splits : z;
}

__device__ inline int gemm_block_split(const GemmParams& p)
{
    return p.k_splits > 1 ? int(blockIdx.z) % p.k_splits : 0;
}

__host__ __device__ inline int64_t gemm_batch_offset(const GemmParams& p, const int64_t* strides,
                                                     int64_t idx)
{
    int64_t off = 0;
    for (int d = 0; d < p.batch_rank; ++d) {
        const int64_t i = idx % p.bsize[d];
        idx /= p.bsize[d];
        off += i * strides[d];
    }
    return off;
}

/// The k-tile range a split owns, as [begin, begin + count). The bounds are
/// proportional cuts of the tile count, so with `k_splits <= k_tiles` every
/// split is non-empty and the ranges differ by at most one tile.
__device__ inline void gemm_split_range(const GemmParams& p, int bK, int split, int& kt_begin,
                                        int& kt_count)
{
    const int k_tiles = (p.k + bK - 1) / bK;
    if (p.k_splits <= 1) {
        kt_begin = 0;
        kt_count = k_tiles;
        return;
    }
    const int64_t tiles = k_tiles;
    kt_begin = int(tiles * split / p.k_splits);
    kt_count = int(tiles * (split + 1) / p.k_splits) - kt_begin;
}

inline int gemm_batch_count(const GemmParams& p)
{
    int count = 1;
    for (int d = 0; d < p.batch_rank; ++d) {
        count *= int(p.bsize[d]);
    }
    return count;
}

/// Device queries shared with the rest of the backend (common/device.hpp).
using nnops::backend::cuda::device_l2_bytes;
using nnops::backend::cuda::device_sm_count;

/// The widest cp.async a view's rows support: 16 B when the base and the row
/// pitch are on the 16 B bound, then 8 B, then 4 B, and 0 for the scalar fill.
/// Both hand-written engines resolve their `avec`/`bvec` with it; `elem_bytes`
/// is the operand's element width (2 for the f16/bf16 engine, 4 for the f32
/// one). A token count such as 1370 (2740 B rows) is only 4 B aligned, and
/// copying those rows two halves at a time instead of one is what a depth
/// model's gather-shaped GEMMs need.
inline int gemm_copy_width(const void* p, int64_t pitch, int elem_bytes)
{
    const uintptr_t base = reinterpret_cast<uintptr_t>(p);
    const int64_t bytes = pitch * elem_bytes;
    if ((base & 15) == 0 && (bytes & 15) == 0) {
        return 16;
    }
    if ((base & 7) == 0 && (bytes & 7) == 0) {
        return 8;
    }
    if ((base & 3) == 0 && (bytes & 3) == 0) {
        return 4;
    }
    return 0;
}

/// Resolve `avec`/`bvec` for a call and its legacy all-16-byte `vec` flag.
template <class Call>
inline void gemm_resolve_copy_widths(Call& call, int elem_bytes)
{
    call.avec = gemm_copy_width(call.a, call.lda, elem_bytes);
    call.bvec = gemm_copy_width(call.b, call.ldb, elem_bytes);
    call.vec = (call.avec == 16 && call.bvec == 16) ? 1 : 0;
}

// ---- split-K --------------------------------------------------------------

/// Bench knob: `detail::cuda_splitk` is 0 to disable split-K, N > 1 to force N
/// splits (clamped like the auto choice), -1 to keep the heuristic. A test or
/// benchmark stores to it directly; no environment is read.
inline int splitk_env() { return ::nnops::detail::cuda_splitk.load(std::memory_order_relaxed); }

/// A split needs enough k tiles for the pipeline prologue to disappear into
/// work, and every split writes one f32 plane of partial stores.
constexpr int kSplitKMinTiles = 4;
constexpr int kSplitKMaxSplits = 64;
constexpr int64_t kSplitKMaxBytes = int64_t{64} << 20;

/// How many k ranges the product should be cut into. `capacity` is the resident
/// block count the tile is built for (`blocks` per SM, three for the 32 KB f16
/// tile) and `elem_size` the operand width.
///
/// The split count is the largest that still fits the machine in one wave:
/// rounding up instead (ceil) was measured at -25% on 512³ and -57% on the f16
/// twin, because the extra blocks become a second, nearly empty wave and each
/// split is also priced in prologue k tiles plus one plane of partial stores.
///
/// One wave is necessary but not sufficient. Splitting multiplies the output
/// stream — every split writes an f32 plane and the reduce reads it back — so
/// against a short K the planes outweigh the product itself: 512³ still pays
/// +19% at two splits even though 64 blocks fill only 42% of a wave. So the cut
/// is taken only when one of two measured conditions holds:
///  - the grid is starved, under an eighth of a wave (128³ and 256³, which gain
///    +15% and +19% despite plane traffic larger than the operands), or
///  - the planes are cheap against the operands, under a quarter of them
///    (16x4096x4096: 1 MB of planes against 67 MB of operands, +11%).
inline int pick_split_k(const GemmParams& p, int bM, int bN, int bK, int capacity, int elem_size)
{
    const int forced = splitk_env();
    if (forced == 0) {
        return 1;
    }
    const int k_tiles = (p.k + bK - 1) / bK;
    if (forced > 1) {
        return std::max(1, std::min({forced, k_tiles, kSplitKMaxSplits}));
    }
    if (capacity <= 0) {
        return 1;
    }

    const int64_t batch = gemm_batch_count(p);
    const int64_t tiles = int64_t((p.m + bM - 1) / bM) * ((p.n + bN - 1) / bN) * batch;

    int64_t splits = std::min<int64_t>(kSplitKMaxSplits, capacity / tiles);
    splits = std::min<int64_t>(splits, k_tiles / kSplitKMinTiles);
    if (splits < 2) {
        return 1;
    }

    const int64_t plane = int64_t(p.m) * p.n * batch;
    const int64_t partial_bytes = int64_t{8} * splits * plane; // f32 write + read
    const int64_t operand_bytes = int64_t(elem_size) * p.k * (int64_t(p.m) + p.n) * batch;
    const bool starved = tiles * 8 <= capacity;
    const bool cheap = partial_bytes * 4 <= operand_bytes;
    return (starved || cheap) ? int(splits) : 1;
}

/// The reduce pass's scratch: the shared private-pool allocator
/// (common/workspace.hpp), under the names the GEMM family already uses.
using GemmWorkspace = DeviceWorkspace;

inline GemmWorkspace gemm_workspace_alloc(int64_t bytes, cudaStream_t stream)
{
    return workspace_alloc(bytes, stream);
}

inline void gemm_workspace_free(GemmWorkspace ws, cudaStream_t stream)
{
    workspace_free(ws, stream);
}

} // namespace detail

} // namespace nnops::backend::cuda
