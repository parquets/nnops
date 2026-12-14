/// @file matmul_f32_reduce.cu
/// @brief The f32 split-K reduce pass and its twelve epilogue-tag kernels.

#include "matmul_f32_support.cuh"
#include "matmul_epilogue.cuh"

namespace nnops::backend::cuda {
namespace {

template <EpilogueTag Tag>
__global__ void f32_gemm_reduce_kernel(F32Params p, int splits)
{
    const int64_t plane = int64_t(p.m) * p.n;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= plane) {
        return;
    }
    for (int64_t b = 0; b < p.batch; ++b) {
        const float* base = p.partial + (b * splits) * plane + idx;
        float sum = 0.0f;
        for (int s = 0; s < splits; ++s) {
            sum += base[s * plane];
        }
        const int m = int(idx / p.n);
        const int n = int(idx - int64_t(m) * p.n);
        float* const dst = static_cast<float*>(p.c) +
                           dense_batch_offset(p.bsize, p.c_bstr, p.batch_rank, b) +
                           int64_t(m) * p.ldc;
        GemmEpilogue epi =
            gemm_epilogue_for_batch<float>(p.epi, p.bsize, p.r_bstr, p.batch_rank, b);
        dst[n] = gemm_epilogue_element<float, Tag>(epi, sum, m, n, dst);
    }
}

} // namespace

void f32_launch_reduce(const F32Params& q, int splits, cudaStream_t stream)
{
    constexpr int kThreads = 256;
    const int64_t plane = int64_t(q.m) * q.n;
    const dim3 rgrid(unsigned((plane + kThreads - 1) / kThreads), 1, 1);
#define NNOPS_F32_REDUCE(tag) \
    f32_gemm_reduce_kernel<EpilogueTag::tag><<<rgrid, kThreads, 0, stream>>>(q, splits)
    NNOPS_EPILOGUE_SWITCH(q.epi.type, NNOPS_F32_REDUCE);
#undef NNOPS_F32_REDUCE
}

} // namespace nnops::backend::cuda
