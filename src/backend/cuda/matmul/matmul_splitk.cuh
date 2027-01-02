/// @file matmul_splitk.cuh
/// @brief The k-split path: cutting the reduction when the grid has no other
///        axis left to fill, and the scratch plane it lands in.
///
/// A grid shallower than the tile wants — the decode-shaped products, where M
/// fits one tile and N is a few dozen — leaves most of the machine idle,
/// because there is no third axis left to cut. The launcher then cuts the
/// reduction instead: blockIdx.z carries batch·k_splits + split, each block owns
/// a proportional range of the k tiles, and it writes its f32 (or f16/int32 on
/// the engines that plane in that width) accumulator tile to a scratch plane
/// instead of running the epilogue. A second kernel sums the planes and applies
/// the epilogue once, so alpha, bias, beta·C, the clamp, the activation and the
/// residual keep their single-pass order. Each engine's own heuristic decides
/// whether a tile splits: the tile rows cut a starved, deep grid, and
/// `f16_splits` / `f32_splits` decline once the grid is half a wave or more.
/// The scratch is stream-ordered through the shared workspace allocator: the
/// caller's arena when ComputeContext::cuda_scratch is set, else the private,
/// retained memory pool (the default pool releases on every free, which measured
/// at 1.45 ms a pair on WDDM). `detail::cuda_splitk` forces or disables it for a
/// bench; -1 means the heuristic.
///
/// What lives here is the reduce pass alone; each engine keeps its own k-split
/// heuristic and launches this pass over its planes.

#pragma once

#include "gemm_common.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace nnops::backend::cuda {

// ============================================================
// split-K reduction
// ============================================================

/// Sum the k-split planes and run the epilogue once, exactly as the single-pass
/// kernels would have. One thread per output element, planes summed in a fixed
/// order, so a given split count is deterministic. The block tile is not
/// involved: this pass is over the whole [M, N] plane.
template <class Elem> __global__ void dense_gemm_splitk_reduce_kernel(GemmParams p)
{
    const int64_t plane = static_cast<int64_t>(p.m) * p.n;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= plane) {
        return;
    }

    const int m = int(idx / p.n);
    const int n = int(idx - static_cast<int64_t>(m) * p.n);
    const int batch = int(blockIdx.y);

    const float* src = p.partial + static_cast<int64_t>(batch) * p.k_splits * plane + idx;
    float sum = 0.0f;
    for (int s = 0; s < p.k_splits; ++s) {
        sum += src[static_cast<int64_t>(s) * plane];
    }

    Elem* C = static_cast<Elem*>(p.c) + detail::gemm_batch_offset(p, p.c_bstr, batch);
    const int64_t off = static_cast<int64_t>(m) * p.ldc + n;

    float v = p.epi.alpha * sum;
    if (p.epi.bias != nullptr) {
        const Elem* bias = static_cast<const Elem*>(p.epi.bias);
        v += gemm_to_float(bias[p.epi.bias_row ? m : n]);
    }
    if (p.epi.beta != 0.0f) {
        v += p.epi.beta * gemm_to_float(C[off]);
    }
    v = gemm_apply_qdq(p.epi.qdq, v);
    v = fminf(fmaxf(v, p.epi.min_clip), p.epi.max_clip);
    v = gemm_apply_epilogue(p.epi.type, p.epi.ep_alpha, p.epi.ep_beta, v);
    if (p.epi.residual != nullptr) {
        const Elem* residual = static_cast<const Elem*>(p.epi.residual) +
                               detail::gemm_batch_offset(p, p.r_bstr, batch);
        v += gemm_to_float(residual[static_cast<int64_t>(m) * p.epi.ldr + n]);
    }
    C[off] = Elem(v);
}

namespace detail {

template <class Elem> inline void launch_splitk_reduce(const GemmParams& p, cudaStream_t stream)
{
    constexpr int kThreads = 256;
    const int64_t plane = static_cast<int64_t>(p.m) * p.n;
    dim3 grid(static_cast<unsigned>((plane + kThreads - 1) / kThreads),
              static_cast<unsigned>(gemm_batch_count(p)), 1);
    dense_gemm_splitk_reduce_kernel<Elem><<<grid, kThreads, 0, stream>>>(p);
}

} // namespace detail

} // namespace nnops::backend::cuda
