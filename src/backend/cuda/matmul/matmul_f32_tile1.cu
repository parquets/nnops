/// @file matmul_f32_tile1.cu
/// @brief One f32 tile family, compiled in its own translation unit so ptxas
///        optimizes it alongside the other families.

#include "matmul_f32_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f32_run_tile1(const F32Call& call, cudaStream_t stream)
{
    return f32_run<Tile1>(call, stream);
}
bool f32_grouped_tile1(const GemmParams& q, const GemmGroupEntry* group, int experts,
                       const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    return f32_launch_grouped_tile<Tile1>(q, group, experts, off, mt_off, stream);
}

} // namespace nnops::backend::cuda::detail
