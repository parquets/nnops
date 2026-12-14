/// @file matmul_bf16_tile_narrow.cu
/// @brief One tile family of the 16-bit GEMM, compiled in its own translation
///        unit so ptxas optimizes it alongside the other families.

#include "matmul_f16_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f16_launch_bf16_narrow(const F16Call& call, cudaStream_t stream)
{
    return f16_run<TileNarrow, __nv_bfloat16>(call, stream);
}

} // namespace nnops::backend::cuda::detail
