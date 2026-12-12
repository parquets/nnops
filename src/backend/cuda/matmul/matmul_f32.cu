/// @file matmul_f32.cu
/// @brief The f32 GEMM's entry point and its tile rows.
///
/// The kernels and the tile menu live in matmul_f32_kernel.cuh. Each tile row
/// costs twelve epilogue-tag kernels by four poses by two products, and ptxas
/// on all of them was 428 s of a 616 s build, so the file is one unit per row
/// group; this one holds the entry and the three rows the automatic rule names.

#include "matmul_f32_kernel.cuh"

namespace nnops::backend::cuda {

bool f32_grouped_call(const F32Call& call_in, const GemmGroupEntry* group, int experts,
                      const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    // The 64x64 four-block row: a routed FFN's tiles are many, and this is the
    // row that fills the machine without a 128-wide tile's prologue.
    using S = Tile9;
    if (group == nullptr || off == nullptr || mt_off == nullptr || experts <= 0 ||
        call_in.m <= 0 || call_in.n <= 0 || call_in.k <= 0 || call_in.trans_a ||
        !call_in.trans_b) {
        return false;
    }
    F32Call call = call_in;
    call.avec = detail::gemm_copy_width(call.a, call.lda, 4);
    call.bvec = detail::gemm_copy_width(call.b, call.ldb, 4);
    call.vec = (call.avec == 16 && call.bvec == 16) ? 1 : 0;

    const dim3 grid(unsigned((call.m + S::BM - 1) / S::BM + experts),
                    unsigned((call.n + S::BN - 1) / S::BN),
                    unsigned(call.k_splits > 0 ? call.k_splits : 1));
    if (grid.y > 65535 || grid.z > 65535) {
        return false;
    }
    if (!f32_grouped_prepare<S, true>()) {
        return false;
    }

    F32Params q = f32_params_from(call);
    q.epi.act_lut = gelu_phi_lut();
    q.k_splits = call.k_splits > 0 ? call.k_splits : 1;

    // A thin average route count takes the 32x64 row: half the m waste.
    if (call.m <= 16 * experts) {
        using D = TileThin32;
        const dim3 dgrid(unsigned((call.m + D::BM - 1) / D::BM + experts),
                         unsigned((call.n + D::BN - 1) / D::BN), unsigned(q.k_splits));
        if (dgrid.y <= 65535 && dgrid.z <= 65535 && f32_grouped_prepare<D, true>()) {
            moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, D::BM);
            f32_gemm_grouped_kernel<D, true>
                <<<dgrid, D::threads, D::panel_bytes(false, true), stream>>>(q, group, mt_off,
                                                                             experts);
            return cudaGetLastError() == cudaSuccess;
        }
    }

    // A full 128 rows an expert halves the panel re-reads on the deep row.
    if (call.m >= 128 * experts) {
        using D = Tile1;
        const dim3 dgrid(unsigned((call.m + D::BM - 1) / D::BM + experts),
                         unsigned((call.n + D::BN - 1) / D::BN), unsigned(q.k_splits));
        if (dgrid.y <= 65535 && dgrid.z <= 65535 && f32_grouped_prepare<D, true>()) {
            moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, D::BM);
            f32_gemm_grouped_kernel<D, true>
                <<<dgrid, D::threads, D::panel_bytes(false, true), stream>>>(q, group, mt_off,
                                                                             experts);
            return cudaGetLastError() == cudaSuccess;
        }
    }

    moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, S::BM);
    f32_gemm_grouped_kernel<S, true>
        <<<grid, S::threads, S::panel_bytes(false, true), stream>>>(q, group, mt_off, experts);
    return cudaGetLastError() == cudaSuccess;
}

bool f32_dense_call(const F32Call& call_in, cudaStream_t stream, bool force)
{
    if (call_in.m <= 0 || call_in.n <= 0 || call_in.k <= 0) {
        return false;
    }
    // The fill's copy width is per operand, resolved below; a view whose rows
    // are only 4 B aligned keeps the scalar path, the same code the tile's
    // edges run.
    F32Call call = call_in;
    // Widest cp.async each operand supports (see the f16 twin): a 1370-float
    // row is 5480 B -- an 8 B multiple -- and copies two floats at a time
    // instead of the scalar path's one.
    call.avec = detail::gemm_copy_width(call.a, call.lda, 4);
    call.bvec = detail::gemm_copy_width(call.b, call.ldb, 4);
    call.vec = (call.avec == 16 && call.bvec == 16) ? 1 : 0;
    // A broadcast-batched product is one taller matrix (see
    // `fold_broadcast_batch`): the batch axis and the m axis fill the grid the
    // same way, and only the flattened shape lets the tile menu see the whole
    // product. The f32 path is the f16 transformer's and the same window-posed
    // MatMuls reach it.
    fold_broadcast_batch(call);
    const bool named = call.tile >= 0 && call.tile < kTileCount;
    const bool forced = named || force;
    const int tile = named ? call.tile : kDefaultTile;
    if (!forced && !f32_grid_fills(call, kTileTable[tile])) {
        if (std::getenv("NNOPS_GEMM_LOG") != nullptr) {
            std::fprintf(stderr, "f32 gemm declined by the grid gate: m=%lld n=%lld k=%lld\n",
                         (long long)call.m, (long long)call.n, (long long)call.k);
        }
        return false;
    }

    // The wide CTA is a documented loser here: 128x256 with 512 threads puts the
    // block at one per SM and costs 20% at 4096^3 (18.84 against 15.52 ms), so
    // both poses take the 128x128 tile.
    if (tile == kDefaultTile) {
        // Both 128x128 tiles keep the raster strip; what the block count picks
        // is the warp count. Eight warps share one A panel and win the small and
        // the large grids (1024^3 6.72 against 6.24 TFLOPS, 4096^3 8.85 against
        // 8.57); four warps pack better in between (2048^3 9.29 against 8.02).
        const int64_t blocks = ((call.m + Tile2::BM - 1) / Tile2::BM) *
                               ((call.n + Tile2::BN - 1) / Tile2::BN) * call.batch;
        // Three regimes, each measured in one warm state: under a wave (fewer
        // than 32 blocks) the small four-warp tile wins on footprint alone
        // (512^2: 0.062 against 0.084 ms); then the pose picks between the
        // three-block 64x128 tile and the four-warp 128x128 one. Deeper cp.async
        // rings (three stages on 128x128, four on 64x128) both lost -- the ring
        // is not what limits this kernel now.
        // A short reduction never amortises a 128-wide tile's fill and
        // epilogue, and the 64x64 four-block tile is the row that does: it wins
        // from 128^3 up through 1024^3 in both poses, where the last is a tie
        // (256^3 1.66 against 0.80 TFLOPS, 512^3 5.39 against 3.95, a short-K
        // 50176x256 product 7.95 against 6.54), so it takes the call before the
        // block-count regimes.
        if (call.k <= 1024) {
            return f32_run<Tile9>(call, stream);
        }
        if (blocks < 32) {
            return f32_run<Tile2>(call, stream);
        }
        // ncu on cuBLAS's 1024^3 launch is what settled this: it runs 256 blocks
        // of 128 threads and reaches 68% of the SM pipe, where our 128x128 grid
        // is 64 blocks on 1.68 waves and sits at 52%. The 64x128 tile doubles the
        // block count for the same bytes per block, which is the same wave fill
        // at half the tile (1024^3: 7.41 against 6.45 TFLOPS).
        // Below a full wave of the 128x128 tile (114 slots) the 64x64 tile is
        // the one that fills the machine: four blocks a SM, so 1024^3's 256
        // blocks are 1.68 waves against 1.12 (7.78 against 7.16 TFLOPS for the
        // n-major pose, 6.36 against 6.11 for the k-major one).
        if (blocks < 114) {
            return f32_run<Tile9>(call, stream);
        }
        // Past that the four-warp 128x64 tile leads both poses. Matching the
        // 64x128 orientation for the n-major pose was tried and measured 2%
        // worse (1.19 against 1.17 of cuBLAS), so the axis order is not what
        // separates the two kernels -- ncu puts ours 29% heavier in instructions
        // at equal occupancy, which is code generation inside the k loop.
        // Forcing a fourth block a SM -- launch bounds to 128 registers plus
        // dropping the panel skew -- was measured and lost badly (6.9 vs 8.85).
        return f32_run<Tile1>(call, stream);
    }
    switch (tile) {
    case 1:
        return f32_run<Tile1>(call, stream);
    case 2:
        return f32_run<Tile2>(call, stream);
    default:
        return f32_run<Tile9>(call, stream);
    }
}

} // namespace nnops::backend::cuda
