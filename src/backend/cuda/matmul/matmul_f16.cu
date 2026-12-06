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
    const int sm = f16_sm_count();
    const int residents = kTileTable[kF16TileAuto].min_blocks > 0 ?
                              kTileTable[kF16TileAuto].min_blocks :
                              1;
    return sm > 0 ? sm * residents : 0;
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
    // Widest cp.async each operand supports: 16 B needs the base and the row
    // pitch on the 16 B bound, an 8 B copy the 8 B one, and 4 B the 4 B one.
    // A row that is only 2 B aligned keeps the fill's scalar path.
    const auto width = [](const void* p, int64_t pitch) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(p);
        const int64_t bytes = pitch * 2;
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
    };
    call.avec = width(call.a, call.lda);
    call.bvec = width(call.b, call.ldb);
    call.vec = (call.avec == 16 && call.bvec == 16) ? 1 : 0;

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
    int tile = kF16TileAuto;
    if (!named) {
        const TileDesc& t = kTileTable[kF16TileAuto];
        const int64_t blocks = ((call.m + t.bm - 1) / t.bm) *
                               ((call.n + t.bn - 1) / t.bn) *
                               (call.batch > 0 ? call.batch : 1);
        const int64_t slots = int64_t(f16_auto_tile_slots());
        tile = (slots > 0 && blocks >= kF16RasterWaves * slots) ? kF16TileAuto
                                                                : kF16TilePlain;
    } else {
        tile = call.tile;
    }
    if (!forced && !f16_grid_fills(call, kTileTable[tile])) {
        return false;
    }
    if (call.bf16) {
        return f16_tile_bf16(call, tile, stream);
    }
    return f16_tile_half_lo(call, tile, stream) || f16_tile_half_hi(call, tile, stream);
}

} // namespace nnops::backend::cuda
