/// @file matmul_f16_tile_thin16.cu
/// @brief The grouped-only 16-row thin tile.

#include "matmul_f16_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f16_launch_grouped_thin16(const F16Params& q, const GemmGroupEntry* group, int experts,
                               const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    return f16_launch_grouped_tile<TileThin16>(q, group, experts, off, mt_off, stream);
}

} // namespace nnops::backend::cuda::detail
