/// @file matmul_f16.cu
/// @brief The 16-bit GEMM's host front end: the automatic tile pick, the
///        grouped entry and the per-family launch dispatch. The kernel
///        instantiations live in the per-tile translation units.

#include "matmul_f16_support.cuh"
#include "moe_plan.cuh"

namespace nnops::backend::cuda {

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
    // The group's A bases are the gather plus a whole-row count, so the row
    // pitch decides the widest copy for every expert.
    detail::gemm_resolve_copy_widths(call, 2);

    F16Params q = f16_params_from(call);
    q.epi.act_lut = q.epi.type == EpilogueActivateType::GeluExact ? gelu_phi_lut() : nullptr;
    q.chunk_tiles = call.chunk_tiles > 0 ? call.chunk_tiles : 0;
    q.gacc = nullptr;
    q.split_k = call.k_splits > 0 ? call.k_splits : 1;
    q.partial16 = q.partial != nullptr ? 1 : 0;

    if (moe_deep_rows(call.m, experts)) {
        return detail::f16_launch_grouped_deep(q, group, experts, off, mt_off, stream);
    }
    if (moe_thin_rows(call.m, experts) &&
        detail::f16_launch_grouped_thin16(q, group, experts, off, mt_off, stream)) {
        return true;
    }
    return detail::f16_launch_grouped_raster(q, group, experts, off, mt_off, stream);
}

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
    // The fill's copy width is per operand; a row that is only 2 B aligned
    // keeps the scalar path the tile's edges run.
    F16Call call = call_in;
    detail::gemm_resolve_copy_widths(call, 2);
    // A broadcast-batched product is one taller matrix (see
    // `fold_broadcast_batch`).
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
        switch (tile) {
        case kF16TilePlain: return detail::f16_launch_bf16_plain(call, stream);
        case kF16TileRaster: return detail::f16_launch_bf16_raster(call, stream);
        case kF16TileDeep: return detail::f16_launch_bf16_deep(call, stream);
        case kF16TileNarrow: return detail::f16_launch_bf16_narrow(call, stream);
        default: return false;
        }
    }
    switch (tile) {
    case kF16TilePlain: return detail::f16_launch_half_plain(call, stream);
    case kF16TileRaster: return detail::f16_launch_half_raster(call, stream);
    case kF16TileDeep: return detail::f16_launch_half_deep(call, stream);
    case kF16TileWide: return detail::f16_launch_half_wide(call, stream);
    case kF16TileNarrow: return detail::f16_launch_half_narrow(call, stream);
    case kF16TileMega: return detail::f16_launch_half_mega(call, stream);
    default: return false;
    }
}

}
