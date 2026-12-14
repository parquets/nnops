/// @file matmul_f16_tile_raster.cu
/// @brief One tile family of the 16-bit GEMM, compiled in its own translation
///        unit so ptxas optimizes it alongside the other families.

#include "matmul_f16_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f16_launch_half_raster(const F16Call& call, cudaStream_t stream)
{
    return f16_run<TileRaster, __half>(call, stream);
}

bool f16_launch_grouped_raster(const F16Params& q, const GemmGroupEntry* group, int experts,
                               const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    return f16_launch_grouped_tile<TileRaster>(q, group, experts, off, mt_off, stream);
}

} // namespace nnops::backend::cuda::detail
