/// @file matmul_bf16_tile_deep.cu
/// @brief One tile family of the 16-bit GEMM, compiled in its own translation
///        unit so ptxas optimizes it alongside the other families.

#include "matmul_f16_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f16_launch_bf16_deep(const F16Call& call, cudaStream_t stream)
{
    return f16_run<TileDeep, __nv_bfloat16, true>(call, stream);
}

} // namespace nnops::backend::cuda::detail
