/// @file matmul_f16.cu
/// @brief The f16 GEMM's entry point, plus the first half of its tile menu.
///
/// One kernel instantiation costs nvcc a few seconds, so the two element types'
/// 48 kernels are spread over three translation units (this one,
/// matmul_f16_tail.cu and matmul_bf16.cu) and build in parallel.

#include "matmul_f16_kernel.cuh"

#include <cuda_fp16.h>

namespace nnops::backend::cuda {

bool f16_tile_half_lo(const F16Call& call, int tile, cudaStream_t stream)
{
    return f16_dispatch_lo<__half>(call, tile, stream);
}

int f16_auto_tile_blocks(int64_t m, int64_t n)
{
    const TileDesc& t = kTileTable[kF16TileAuto];
    const int64_t bm = (m + t.bm - 1) / t.bm;
    const int64_t bn = (n + t.bn - 1) / t.bn;
    return int(bm * bn);
}

int f16_auto_tile_slots()
{
    const int sm = detail::device_sm_count();
    const int residents = kTileTable[kF16TileAuto].min_blocks > 0 ?
                              kTileTable[kF16TileAuto].min_blocks :
                              1;
    return sm > 0 ? sm * residents : 0;
}

bool f16_grouped_call(const F16Call& call_in, const GemmGroupEntry* group, int experts,
                      const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    if (group == nullptr || off == nullptr || mt_off == nullptr || experts <= 0 ||
        call_in.m <= 0 || call_in.n <= 0 || call_in.k <= 0 || call_in.trans_a ||
        !call_in.trans_b || call_in.bf16) {
        return false;
    }
    F16Call call = call_in;
    // The widest cp.async every expert's slice supports. The group's A bases are
    // the gather plus a whole-row count, so the row pitch decides for all of
    // them -- the same rule the plain call applies to its own base.
    call.avec = detail::gemm_copy_width(call.a, call.lda, 2);
    call.bvec = detail::gemm_copy_width(call.b, call.ldb, 2);
    call.vec = (call.avec == 16 && call.bvec == 16) ? 1 : 0;

    F16Params q = f16_params_from(call);
    q.epi.act_lut = gelu_phi_lut();
    q.chunk_tiles = call.chunk_tiles > 0 ? call.chunk_tiles : 0;
    q.gacc = nullptr;
    q.split_k = call.k_splits > 0 ? call.k_splits : 1;
    // The f16 tile accumulates in halves, so a split plane holds that half sum
    // and the grouped reduce widens each before adding.
    q.partial16 = q.partial != nullptr ? 1 : 0;

    // A routed FFN's rows per expert decide the tile: a batch with a full 128
    // rows a piece halves the panel re-reads on the deep row, while a few rows
    // a piece would waste its m.
    if (moe_deep_rows(call.m, experts)) {
        // The pipelined row is the one the chunk fold is compiled for: its
        // flush stages through the panel buffer, so the plane is written in
        // 16 B runs instead of the scattered 4 B pairs a split plane costs.
        using S = TileDeep;
        const dim3 grid(unsigned((call.m + S::BM - 1) / S::BM + experts),
                        unsigned((call.n + S::BN - 1) / S::BN), unsigned(q.split_k));
        if (grid.y > 65535 || grid.z > 65535) {
            return false;
        }
        moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, S::BM);
        if (q.chunk_tiles > 0) {
            if (!f16_grouped_prepare<S, __half, true, true, true>()) {
                return false;
            }
            f16_gemm_grouped_kernel<S, __half, true, true, true>
                <<<grid, S::threads, S::kSmemBytes, stream>>>(q, group, mt_off, experts);
        } else {
            if (!f16_grouped_prepare<S, __half, true, true>()) {
                return false;
            }
            f16_gemm_grouped_kernel<S, __half, true, true>
                <<<grid, S::threads, S::kSmemBytes, stream>>>(q, group, mt_off, experts);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // A thin average route count takes the 16-row row: no idle rows for the
    // 16-row-per-expert case the many-expert layers pose.
    if (moe_thin_rows(call.m, experts)) {
        using S = TileThin16;
        const dim3 grid(unsigned((call.m + S::BM - 1) / S::BM + experts),
                        unsigned((call.n + S::BN - 1) / S::BN), unsigned(q.split_k));
        if (grid.y <= 65535 && grid.z <= 65535 && f16_grouped_prepare<S, __half, true>()) {
            moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, S::BM);
            f16_gemm_grouped_kernel<S, __half, true>
                <<<grid, S::threads, S::kSmemBytes, stream>>>(q, group, mt_off, experts);
            return cudaGetLastError() == cudaSuccess;
        }
    }

    using S = TileRaster;
    const dim3 grid(unsigned((call.m + S::BM - 1) / S::BM + experts),
                    unsigned((call.n + S::BN - 1) / S::BN), unsigned(q.split_k));
    if (grid.y > 65535 || grid.z > 65535 || !f16_grouped_prepare<S, __half, true>()) {
        return false;
    }
    moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, S::BM);
    f16_gemm_grouped_kernel<S, __half, true>
        <<<grid, S::threads, S::kSmemBytes, stream>>>(q, group, mt_off, experts);
    return cudaGetLastError() == cudaSuccess;
}

/// The narrow-n row: an output of at most 48 channels leaves most of a 64-wide
/// n tile computing columns that do not exist, and on the mobile nets' layers
/// the 64x16 tile measured ahead of the plain row everywhere from 196x40x96
/// (+19%) to 12544x16x32 (+68%). At n = 64 the two are level and above it the
/// plain row wins (1370x1152, where the short tile would cut the machine into
/// 72 n tiles). A batched product is left alone unless it folds (above): the
/// batch axis already multiplies its grid.
inline int f16_narrow_tile(const F16Call& call, int sm)
{
    if (sm <= 0 || call.n > 48 || call.n <= 0) {
        return -1;
    }
    return kF16TileNarrow;
}

bool f16_dense_call(const F16Call& call_in, cudaStream_t stream, bool force)
{
    // A transposed is supported: the panel keeps the `[k][m]` arrival order and
    // the fragment loads go through ldmatrix.trans.
    if (call_in.m <= 0 || call_in.n <= 0 || call_in.k <= 0) {
        return false;
    }
    // The fill's copy width is per operand, resolved below. A view whose rows
    // are only 2 B aligned keeps the scalar path -- the same code the tile's
    // edges run -- so every pose stays covered.
    F16Call call = call_in;
    // Widest cp.async each operand supports; a row that is only 2 B aligned
    // keeps the fill's scalar path.
    call.avec = detail::gemm_copy_width(call.a, call.lda, 2);
    call.bvec = detail::gemm_copy_width(call.b, call.ldb, 2);
    call.vec = (call.avec == 16 && call.bvec == 16) ? 1 : 0;
    // A broadcast-batched product is one taller matrix (see `fold_broadcast_batch`):
    // the batch axis and the m axis fill the grid the same way, and only the
    // flattened shape lets the tile menu see the whole product.
    fold_broadcast_batch(call);

    // An explicit tile skips the gate -- that is how a sweep reaches every
    // shape -- but it does not pick one: an unnamed tile still means the row
    // below.
    const bool named = call.tile >= 0 && call.tile < kTileCount;
    const bool forced = named || force;
    // The shallow 32x32 row, in both B poses: with the strip raster on a grid
    // deep enough to lose its A panels out of L2, and without it below that.
    // The rest of the table was ranked on square products with a deep
    // reduction, and on the shapes an operator actually poses it loses from
    // 512^3 down -- 512^3 4.2 against 12.6, 1024^3 17.2 against 24.6 -- and by
    // 3.5x on a short-K n-major product (50176x256x256: 5.7 against 20.1
    // TFLOPS).
    // The chunk fold and split-K both run inside the pipelined body, so the
    // deep row stays reachable under every accuracy knob.
    int tile = kF16TileAuto;
    if (!named) {
        const int sm = detail::device_sm_count();
        const int64_t batch = call.batch > 0 ? call.batch : 1;
        // The narrow-n rows come first: every rule below assumes a 64-wide n
        // tile at least, and at 16-32 output channels most of that tile would
        // be dead columns (see `f16_narrow_tile`).
        const int narrow = batch == 1 ? f16_narrow_tile(call, sm) : -1;
        if (narrow >= 0) {
            tile = narrow;
        } else {
            const auto blocks_of = [&](int idx) {
                const TileDesc& t = kTileTable[idx];
                return ((call.m + t.bm - 1) / t.bm) * ((call.n + t.bn - 1) / t.bn) * batch;
            };
            const int64_t deep_blocks = blocks_of(kF16TileDeep);
            const int64_t deep_k_tiles =
                (call.k + kTileTable[kF16TileDeep].bk - 1) / kTileTable[kF16TileDeep].bk;
            // The 256x256 megatile stays a menu row, not an automatic pick: its
            // single resident block loses to the 128x128 row's two on every square
            // measured (4096^3 TN 51-57 against 58-65), and its halved panel
            // traffic does not make up the difference. It is also opted out of the
            // build by default (NNOPS_CUDA_F16_MEGA).
            //
            // The 128x128 row wins whenever the grid keeps it busy and the
            // reduction is deep enough to amortize its prologue and per-CTA
            // epilogue. Measured on the ONNX shapes: k >= ~20 tiles is the floor
            // (K=384 and K=96 keep the narrow rows); n must cover one panel; m must
            // cover three quarters of a tile, because a 49-row product pays for 79
            // idle rows and loses 26% deep. A grid below one deep wave is taken
            // only when split-K fills the machine and the reduction is long enough
            // for the cut to pay: 197x768x3072 (12 blocks, K=3072) runs 12.1
            // TFLOPS cut four ways against the narrow rows' 10.8, while whole-K it
            // is 6.0; 197x2304x768 (36 blocks) and 1370x384x1536 (33 blocks) get no
            // cut and stay narrow, where they measure 4% and 5% faster.
            const TileDesc& deep = kTileTable[kF16TileDeep];
            const int64_t deep_slots = sm > 0 ? int64_t(sm) * std::max(deep.min_blocks, 1) : 0;
            // The eight-warp twin wins where the deep tile is latency-bound: a
            // shallow-to-medium reduction on a wide grid (measured against the
            // deep row: vits qkv K=384 +19%, vitb fc1 K=768 +13%, vits fc1 +8%,
            // vitb qk K=64 +39%, and vitb fc2's tn pose +5%). It spills at its
            // two-CTA register cap, so it loses the k-major B pose on the big
            // reductions (2048^3 TN -8%, 4096^3 TN -9%). On the 12-48-block m=197
            // grids the earlier sweep read it 20% behind -- in the k-major pose
            // and on the 36-block 197x2304, which still keep deep or narrow -- but
            // the n-major 48-block 197x3072x768 reads 17.6k wide against 16.0k
            // deep, which is what puts the floor at 48 rather than 64.
            //
            // The n-major pose is the twin's own: the same tile sweep reads
            // 1024^3 32.3k against deep's 30.9k, 2048^3 50.3k against 47.9k and
            // 4096^3 52.9k against 51.0k (NN, whole reduction, one process), so
            // once the grid is three waves deep the twin takes that pose on the
            // big reductions too. Below three waves it does not: 1370x768x3072
            // (66 blocks) measures 34.5k wide against 37.4k deep.
            const int64_t wide_blocks = blocks_of(kF16TileWide);
            const int64_t wide_slots = sm > 0 ? int64_t(sm) * std::max(deep.min_blocks, 1) : 0;
            // bf16 has no eight-warp instantiation (the dispatch declines it), so
            // it never names this row.
            const bool wide_fit = !call.bf16 && call.n >= deep.bn &&
                                  int64_t(call.m) * 4 >= int64_t(deep.bm) * 3;
            // The n-major floor is therefore 48 blocks: a 197-token plane over a
            // 3072-wide mlp is 2 x 24 = 48. Below it the narrow rows stay cheaper
            // (197x2304, 36 blocks: plain 21.8k against wide 18.4k).
            if (sm > 0 && wide_fit &&
                ((deep_k_tiles <= 24 && wide_blocks >= (call.trans_b ? 90 : 48)) ||
                 (!call.trans_b && deep_k_tiles > 24 && wide_blocks >= wide_slots * 3))) {
                tile = kF16TileWide;
            } else if (sm > 0 && call.n >= deep.bn &&
                       int64_t(call.m) * 4 >= int64_t(deep.bm) * 3 && deep_k_tiles >= 20 &&
                       (deep_blocks >= sm ||
                        (deep_k_tiles >= 48 && deep_blocks * 2 <= deep_slots))) {
                // A grid below one block an SM is filled by the split, not by a
                // deeper ring: six stages measured 12% behind three at
                // 197x768x3072 with both rows one CTA an SM, so the panel ring's
                // depth is not what a starved grid is short of.
                tile = kF16TileDeep;
            } else {
                const int64_t blocks = blocks_of(kF16TileAuto);
                const int64_t slots = int64_t(f16_auto_tile_slots());
                tile = (slots > 0 && blocks >= kF16RasterWaves * slots) ? kF16TileAuto
                                                                        : kF16TilePlain;
            }
        }
    } else {
        tile = call.tile;
    }
    // The small-grid gate survives only for a shallow reduction (see
    // `f16_grid_fills`): from K = 256 up this engine beats the fallback on every
    // starved grid measured, and below it the fallback's narrow products win.
    if (!forced && call.k < 256 && !f16_grid_fills(call, kTileTable[tile])) {
        return false;
    }
    if (call.bf16) {
        return f16_tile_bf16(call, tile, stream);
    }
    return f16_tile_half_lo(call, tile, stream) || f16_tile_half_hi(call, tile, stream);
}

} // namespace nnops::backend::cuda
