/// @file matmul_f16_tile_deep.cu
/// @brief One tile family of the 16-bit GEMM, compiled in its own translation
///        unit so ptxas optimizes it alongside the other families.

#include "matmul_f16_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f16_launch_half_deep(const F16Call& call, cudaStream_t stream)
{
    return f16_run<TileDeep, __half, true>(call, stream);
}

bool f16_launch_grouped_deep(const F16Params& q, const GemmGroupEntry* group, int experts,
                             const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    return q.chunk_tiles > 0
               ? f16_launch_grouped_tile<TileDeep, true, true>(q, group, experts, off, mt_off,
                                                               stream)
               : f16_launch_grouped_tile<TileDeep, true>(q, group, experts, off, mt_off, stream);
}

} // namespace nnops::backend::cuda::detail
