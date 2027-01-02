/// @file matmul_f32_support.cuh
/// @brief The f32 GEMM's shared support: tile descriptors, split planner, grid
///        gate, device block and reduce-pass declaration. Only this header is
///        needed by the host front end; the kernel body stays in
///        matmul_f32_kernel.cuh.

#pragma once

#include "gemm_common.cuh"
#include "matmul_f32_host.hpp"
#include "matmul_f32.cuh"

#include "detail/bench_knobs.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace nnops::backend::cuda {
namespace {

/// The candidate tiles: the three the automatic rule can name. The sweep that
/// chose them retired the rest, and each one here costs twelve epilogue-tag
/// kernels times four poses times two products (the product and the split-K
/// reduce) -- which is why the menu lives on three translation units' worth of
/// ptxas.
/// The 128-thread tiles declare three blocks of launch bounds: without it the
/// A-transposed instantiation lands at 177 registers and the driver gives it
/// two blocks a SM where the row-major one gets three (ncu: 16.4% against 23.7%
/// occupancy, and the whole 15% between the poses).
using Tile1 = F32TileShape<8, 8, 2, 2, 16, 2, 4, 8, 4, 3>; ///< 128x64, 4 warps, raster strip
using Tile2 = F32TileShape<8, 8, 2, 2, 16, 2, 4, 0, 4, 3>; ///< the same, no raster strip
/// The 1024^3 fix: a 64x64 CTA on 128 threads with an 8x4 lane tile. Its 20.5 KB
/// of panels and ~110 registers let four blocks live on an SM (152 slots), so
/// the 256 blocks a 1024^3 grid makes are 1.68 waves instead of 1.12 -- the
/// wave fill cuBLAS's own 4-block tile gets, without the register cap that
/// killed the earlier attempt. It is also the short-K row (K <= 1024).
using Tile9 = F32TileShape<8, 4, 1, 4, 16, 2, 4, 8, 4, 4>;
/// The grouped thin-shape row: a 32x64 CTA of four 32x16 warps, half the m
/// waste of the 64x64 row when an expert owns a handful of rows, with 18 KB of
/// panels. Named only by the grouped launcher.
using TileThin32 = F32TileShape<4, 4, 1, 4, 16, 2, 4, 8, 4, 4>;

constexpr int kTileCount = 3;
/// One row per index `f32_dense_call` dispatches. Row 0 is the default (the
/// automatic rule's short-K row); the grid gate reads the row a named call
/// picks, and a missing row would be a zero descriptor it divides by.
constexpr TileDesc kTileTable[kTileCount] = {
    {Tile9::BM, Tile9::BN, Tile9::BK, Tile9::threads, Tile9::MinBlocks},
    {Tile1::BM, Tile1::BN, Tile1::BK, Tile1::threads, Tile1::MinBlocks},
    {Tile2::BM, Tile2::BN, Tile2::BK, Tile2::threads, Tile2::MinBlocks},
};
constexpr int kDefaultTile = 0;
/// Past this many blocks the tile grid's B panels no longer stay resident and
/// the strip order starts winning; below it the plain order reuses them better.
constexpr int64_t kRasterBlocks = 512;

/// How many k ranges to cut, on the same terms as the 16-bit engine: fill the
/// machine to a quarter wave, keep the planes near the cache, cap the total.
inline int f32_splits(const F32Call& call, const TileDesc& tile)
{
    // The reduce pass applies the whole operator epilogue per element, so a
    // product with a bias or a fused residual can be cut too (see the f16 twin).
    constexpr int64_t kMaxPlaneBytes = int64_t{64} << 20;
    // The bench knob forces or disables the cut: 0 means one pass, N > 1
    // means N splits (still capped below).
    const int forced = ::nnops::detail::cuda_splitk.load(std::memory_order_relaxed);
    if (forced == 0) {
        return 1;
    }
    const int64_t blocks = ((call.m + tile.bm - 1) / tile.bm) * ((call.n + tile.bn - 1) / tile.bn);
    const int64_t k_tiles = (call.k + tile.bk - 1) / tile.bk;
    const int sm = detail::device_sm_count();
    if (sm <= 0 || blocks <= 0 || k_tiles < 2) {
        return 1;
    }
    // The cut exists to fill the machine, and the plane it costs is f32 like
    // the operands. On the ONNX shapes the starved, deep-K products are the
    // ones that pay: with the earlier 128x128 tile menu, 197x768x3072 (12
    // blocks, K=3072) went 2474 -> 4455 GFLOPS cut four ways and 196x384x1536
    // (6 blocks) 1101 -> 2720; the current 128x64 tile makes twice the blocks,
    // so the automatic rule cuts fewer shapes. A grid within a third of the
    // resident slots already spreads over every SM, and there the planes and
    // the second wave lose (1370x384x1536, 33 blocks: -11% cut four).
    const int64_t slots = int64_t(sm) * std::max(tile.min_blocks, 1);
    if (forced <= 1) {
        if (blocks * 3 > slots || k_tiles < 24) {
            return 1;
        }
    }

    int64_t splits = forced > 1 ? int64_t(forced) :
                                  std::min<int64_t>((slots + blocks - 1) / blocks, 16);
    splits = std::min<int64_t>(splits, 4);
    splits = std::min<int64_t>(splits, k_tiles / 12);
    const int64_t plane = int64_t(call.m) * call.n * int64_t(sizeof(float));
    const int64_t l2 = detail::device_l2_bytes();
    // A forced count is the bench's question, not the heuristic's, so the cache
    // cap does not second-guess it.
    if (l2 > 0 && forced <= 1) {
        splits = std::min<int64_t>(splits, std::max<int64_t>(l2 * 9 / 8 / plane, 1));
    }
    while (splits > 1 && splits * plane > kMaxPlaneBytes) {
        splits /= 2;
    }
    return int(std::max<int64_t>(splits, 1));
}

/// The device block the kernels read, from the host call.
inline F32Params f32_params_from(const F32Call& call) { return call; }

/// The grid gate: below a full wave the per-block fill and the epilogue
/// dominate the tile, so the narrow-m loops are the better engine there and
/// the ladder hands them the call first.
inline bool f32_grid_fills(const F32Call& call, const TileDesc& tile)
{
    const int sm = detail::device_sm_count();
    if (sm <= 0) {
        return true;
    }
    const int64_t blocks =
        ((call.m + tile.bm - 1) / tile.bm) * ((call.n + tile.bn - 1) / tile.bn) * call.batch;
    return blocks >= int64_t(sm);
}


} // namespace

/// Launch the split-K reduce pass for the chosen epilogue tag
/// (matmul_f32_reduce.cu).
void f32_launch_reduce(const F32Params& q, int splits, cudaStream_t stream);

} // namespace nnops::backend::cuda
