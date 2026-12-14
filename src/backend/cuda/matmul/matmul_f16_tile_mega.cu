/// @file matmul_f16_tile_mega.cu
/// @brief The opt-in 256x256 megatile; an empty translation unit unless
///        NNOPS_F16_MEGA is enabled.

#include "matmul_f16_kernel.cuh"

namespace nnops::backend::cuda::detail {

bool f16_launch_half_mega(const F16Call& call, cudaStream_t stream)
{
#if defined(NNOPS_F16_MEGA) && NNOPS_F16_MEGA
    return f16_run<TileMega, __half, true>(call, stream);
#else
    (void)call;
    (void)stream;
    return false;
#endif
}

} // namespace nnops::backend::cuda::detail
