/// @file matmul_i8_tiles_u8_fp.cu
/// @brief One (A element type, destination family) slice of the integer tile
///        menu, split out so ptxas optimizes the twelve kernels in parallel
///        with the other slices.

#include "matmul_i8_kernel.cuh"

namespace nnops::backend::cuda { namespace detail {

bool i8_launch_tiles_u8_fp(int tile, GemmI8Params q, bool trans_a, bool trans_b, int batch,
                               cudaStream_t stream)
{
    switch (tile) {
    case 0:
        return i8_run<I8Tile0, uint8_t, false>(q, trans_a, trans_b, batch, stream);
    case 1:
        return i8_run<I8Tile1, uint8_t, false>(q, trans_a, trans_b, batch, stream);
    default:
        return i8_run<I8Tile2, uint8_t, false>(q, trans_a, trans_b, batch, stream);
    }
}

} } // namespace nnops::backend::cuda::detail
