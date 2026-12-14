/// @file matmul_f16_reduce.cu
/// @brief The split-K reduce pass for both 16-bit element types, in one place
///        so the epilogue-tag instantiations are not repeated by every tile TU.

#include "matmul_f16_support.cuh"

namespace nnops::backend::cuda {
namespace {

template <class Elem> void launch_reduce(const F16Params& q, cudaStream_t stream)
{
    constexpr int kThreads = 256;
    const int64_t plane = int64_t(q.m) * q.n;
    const dim3 rgrid(unsigned((plane + kThreads - 1) / kThreads), 1, 1);
#define NNOPS_F16_REDUCE(tag) \
    f16_gemm_reduce_kernel<Elem, EpilogueTag::tag><<<rgrid, kThreads, 0, stream>>>(q)
    NNOPS_EPILOGUE_SWITCH(q.epi.type, NNOPS_F16_REDUCE);
#undef NNOPS_F16_REDUCE
}

} // namespace

void f16_launch_reduce_half(const F16Params& q, cudaStream_t stream)
{
    launch_reduce<__half>(q, stream);
}

void f16_launch_reduce_bf16(const F16Params& q, cudaStream_t stream)
{
    launch_reduce<__nv_bfloat16>(q, stream);
}

} // namespace nnops::backend::cuda
