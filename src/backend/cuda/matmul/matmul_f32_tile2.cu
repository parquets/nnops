/// @file matmul_f32_tile2.cu
/// @brief One f32 tile family, compiled in its own translation unit so ptxas
///        optimizes it alongside the other families.

#include "matmul_f32_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f32_run_tile2(const F32Call& call, cudaStream_t stream)
{
    return f32_run<Tile2>(call, stream);
}


} // namespace nnops::backend::cuda::detail
