/// @file moe_reduce.cuh
/// @brief The grouped split/chunk reduce: sum a stage's k slices and write the
///        destination through the operator epilogue.
///
/// A grouped stage that cuts its reduction writes `[split][routes][n]` planes:
/// split s covers one k range, each expert's rows start at its route offset, and
/// the slice width is the route count (matmul_dense_host.hpp's
/// `split_plane_ld`). That layout is what makes the cut possible with no route
/// count on the host -- every block of the accumulate pass already knows its
/// expert, and this pass only needs the offsets, which are on the device.
///
/// The cut serves two ends. A starved grid fills the machine (split-K's own
/// rule), and an f16 accumulator bounds its running sum: one unbroken f16 sum
/// over a long K is the error the dense engine caps by folding at half the
/// reduction, and a split's f32 plane sum is that same bound -- the accumulated
/// halves are widened before they are added here.

#pragma once

#include "../cuda_common.cuh"
#include "gemm_common.cuh"
#include "matmul_epilogue.cuh"
#include "matmul_f16.cuh"

#include <cstdint>

namespace nnops::backend::cuda {
namespace detail {

/// One block per route row; the row's expert (and so its bias slice) comes from
/// the grouped offsets, and its split planes are summed in f32.
template <class T, bool HalfPlane>
__global__ void moe_split_reduce_kernel(const void* plane, int splits, int64_t total, int64_t n,
                                        const int32_t* off, int experts, const void* bias_base,
                                        int64_t bias_ld, T* c, int64_t ldc,
                                        GemmEpilogue epi_in)
{
    const int64_t s = blockIdx.x;
    int lo = 0;
    int hi = experts - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (off[mid] <= s) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    GemmEpilogue epi = epi_in;
    epi.bias = bias_base != nullptr
                   ? static_cast<const T*>(bias_base) + int64_t(lo) * bias_ld
                   : nullptr;
    epi.fast_math = sizeof(T) == 2;

    T* const crow = c + s * ldc;
    const int64_t row = s * n;
    for (int64_t col = threadIdx.x; col < n; col += blockDim.x) {
        float sum = 0.0f;
        for (int sp = 0; sp < splits; ++sp) {
            const int64_t at = int64_t(sp) * total * n + row + col;
            if constexpr (HalfPlane) {
                sum += __half2float(static_cast<const __half*>(plane)[at]);
            } else {
                sum += static_cast<const float*>(plane)[at];
            }
        }
        crow[col] = gemm_from_float<T>(
            gemm_epilogue_element<T, EpilogueTag::Generic>(epi, sum, s, col, crow));
    }
}

/// Launch the reduce; a no-op for a single slice. `half_plane` names the plane's
/// element width, which follows the engine's accumulator, not the destination.
template <class T>
bool moe_split_reduce(const void* plane, int splits, int64_t total, int64_t n,
                      const int32_t* off, int experts, const void* bias_base, int64_t bias_ld,
                      void* c, int64_t ldc, const Epilogue& ep, bool half_plane,
                      cudaStream_t stream)
{
    if (splits <= 1 || total <= 0 || n <= 0) {
        return true;
    }
    GemmEpilogue e = gemm_epilogue(ep);
    e.alpha = 1.0f;
    e.beta = 0.0f;
    const dim3 grid(static_cast<unsigned>(total));
    auto* const dst = static_cast<T*>(c);
    if (half_plane) {
        moe_split_reduce_kernel<T, true><<<grid, kCudaBlockSize, 0, stream>>>(
            plane, splits, total, n, off, experts, bias_base, bias_ld, dst, ldc, e);
    } else {
        moe_split_reduce_kernel<T, false><<<grid, kCudaBlockSize, 0, stream>>>(
            plane, splits, total, n, off, experts, bias_base, bias_ld, dst, ldc, e);
    }
    return cuda_launch_status() == Status::ok;
}

} // namespace detail
} // namespace nnops::backend::cuda
