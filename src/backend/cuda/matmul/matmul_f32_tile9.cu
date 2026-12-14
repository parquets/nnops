/// @file matmul_f32_tile9.cu
/// @brief One f32 tile family, compiled in its own translation unit so ptxas
///        optimizes it alongside the other families.

#include "matmul_f32_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f32_run_tile9(const F32Call& call, cudaStream_t stream)
{
    return f32_run<Tile9>(call, stream);
}
bool f32_grouped_tile9(const GemmParams& q, const GemmGroupEntry* group, int experts,
                       const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    return f32_launch_grouped_tile<Tile9>(q, group, experts, off, mt_off, stream);
}

} // namespace nnops::backend::cuda::detail
