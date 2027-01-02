/// @file matmul_i8_narrow.cu
/// @brief The integer narrow-m (at most sixteen rows) decode kernels and their
///        split reduction, instantiated away from the tile TUs.

#include "matmul_i8_common.cuh"
#include "matmul_i8_host.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace nnops::backend::cuda {
namespace detail {




// ---------------------------------------------------------------------------
// narrow m (decode shapes)
// ---------------------------------------------------------------------------

/// A product of at most sixteen rows is a bandwidth problem: B is streamed once
/// and the tensor-core tile computes four times the rows it needs. One thread
/// per output column walks k four bytes at a time (`__dp4a`) with the packed A
/// row group broadcast out of shared memory -- the fp engine's narrow-m shape,
/// with the int8 pair dot in place of the FMA sweep.
constexpr int kI8NarrowThreads = 128;
constexpr int kI8NarrowCols = kI8NarrowThreads; ///< one output column per thread
constexpr int kI8NarrowKC = 32;                 ///< k staged per chunk
constexpr int kI8NarrowPad = 4;                 ///< 36 B rows: 4-byte reads, 32 banks
constexpr int kI8NarrowStages = 2;

/// Split-K: the column axis alone gives N/128 blocks (32 at N=4096), a third of
/// a wave. Mirrors the fp narrow heuristic: a half split per 512 k, capped at
/// sixteen, then capped so the int32 planes stay inside the cache.
int i8_narrow_splits(const GemmParams& p)
{
    const int forced = splitk_env();
    if (forced == 0) {
        return 1;
    }
    const int k_tiles = (p.k + kI8NarrowKC - 1) / kI8NarrowKC;
    if (forced > 1) {
        return std::max(1, std::min({forced, k_tiles, 16}));
    }
    const int64_t plane = int64_t(p.m) * p.n * int64_t(sizeof(int32_t));
    int splits = int(std::min<int64_t>(std::max<int64_t>(p.k / 512, 1), 16));
    const int64_t l2 = device_l2_bytes();
    if (l2 > 0) {
        splits = int(std::min<int64_t>(splits, std::max<int64_t>(l2 * 9 / 8 / plane, 1)));
    }
    splits = std::min(splits, k_tiles);
    while (splits > 1 && int64_t(splits) * plane > kSplitKMaxBytes) {
        splits /= 2;
    }
    return splits;
}

template <class AElem, bool TransB>
static __global__
__launch_bounds__(kI8NarrowThreads) void dense_gemm_i8_narrow_kernel(GemmI8Params q)
{
    const GemmParams& p = q.g;
    const int M = p.m;
    const int N = p.n;
    const int K = p.k;
    const int tid = int(threadIdx.x);
    const int n0 = int(blockIdx.x) * kI8NarrowCols;
    const int ncol = n0 + tid;
    const int split = gemm_block_split(p);
    const int batch = gemm_block_batch(p);

    int kt_begin = 0;
    int kt_count = 0;
    gemm_split_range(p, kI8NarrowKC, split, kt_begin, kt_count);
    if (kt_count <= 0) {
        return;
    }
    const int k_begin = kt_begin * kI8NarrowKC;
    const int k_end = min(K, (kt_begin + kt_count) * kI8NarrowKC);

    constexpr int kCols = kI8NarrowCols;
    constexpr int kKC = kI8NarrowKC;
    constexpr int kNG = kKC / 4; // four-byte k groups per chunk
    constexpr int kRow = kKC + kI8NarrowPad;
    constexpr int kStages = kI8NarrowStages;

    __shared__ __align__(16) int8_t smem_b[kStages * kCols * kRow];
    __shared__ __align__(16) uint32_t smem_a[kStages * kI8NarrowRows * kNG];

    const AElem* A = static_cast<const AElem*>(p.a) + gemm_batch_offset(p, p.a_bstr, batch);
    const int8_t* B = static_cast<const int8_t*>(p.b) + gemm_batch_offset(p, p.b_bstr, batch);
    // The u8 form cannot use an unsigned dp4a (there is none for a mixed pair),
    // so the A bytes are shifted by -128 and the epilogue moves the whole
    // compensation into that domain.
    const uint32_t a_xor = q.a_shift != 0 ? 0x80808080u : 0u;
    const int mlim = min(M, kI8NarrowRows);

    auto load_a = [&](int k0, int stage) {
        uint32_t* sa = smem_a + stage * kI8NarrowRows * kNG;
        const int m = tid / kNG;
        const int j = tid - m * kNG;
        uint32_t v = 0;
        if (m < mlim) {
            const AElem* src = A + int64_t(m) * p.lda + k0 + 4 * j;
            if (k0 + 4 * j + 3 < K) {
                v = *reinterpret_cast<const uint32_t*>(src);
            } else {
                uint8_t bb[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (k0 + 4 * j + t < K) {
                        bb[t] = reinterpret_cast<const uint8_t*>(src)[t];
                    }
                }
                v = *reinterpret_cast<uint32_t*>(bb);
            }
        }
        sa[m * kNG + j] = v ^ a_xor;
    };

    // B is staged k-major: [column][k] with a 4 B pad, so a thread's column is
    // four-byte aligned and the warp's reads walk the banks.
    uint32_t rb[kNG];
    auto fetch_b = [&](int k0) {
        if constexpr (TransB) { // B [N, K]: the column's k run is contiguous
            const int8_t* src = B + int64_t(ncol) * p.ldb + k0;
            if (ncol < N && k0 + kKC <= K) {
                #pragma unroll
                for (int g = 0; g < kNG; ++g) {
                    rb[g] = *reinterpret_cast<const uint32_t*>(src + 4 * g);
                }
            } else {
                #pragma unroll
                for (int g = 0; g < kNG; ++g) {
                    uint8_t bb[4] = {0, 0, 0, 0};
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (ncol < N && k0 + 4 * g + t < K) {
                            bb[t] = uint8_t(src[4 * g + t]);
                        }
                    }
                    rb[g] = *reinterpret_cast<uint32_t*>(bb);
                }
            }
        }
    };
    auto store_b = [&](int stage) {
        int8_t* dst = smem_b + stage * kCols * kRow + tid * kRow;
        #pragma unroll
        for (int g = 0; g < kNG; ++g) {
            *reinterpret_cast<uint32_t*>(dst + 4 * g) = rb[g];
        }
    };
    auto load_b_transposed = [&](int k0, int stage) {
        // B [K, N]: the coalesced run is along n, so the 4x4 byte transpose
        // fills the k-major rows (one word store per four k of one column).
        i8_transpose_fill<kCols, kKC>(smem_b + stage * kCols * kRow, kRow, B, n0, k0, N, K,
                                      int(p.ldb),
                                      (reinterpret_cast<uintptr_t>(B) % 4 == 0) &&
                                          (p.ldb % 4 == 0),
                                      tid, kI8NarrowThreads);
    };

    int32_t acc[kI8NarrowRows];
    #pragma unroll
    for (int m = 0; m < kI8NarrowRows; ++m) {
        acc[m] = 0;
    }

    int stage = 0;
    if constexpr (TransB) {
        fetch_b(k_begin);
    }
    for (int k0 = k_begin; k0 < k_end; k0 += kKC) {
        __syncthreads();
        load_a(k0, stage);
        if constexpr (TransB) {
            store_b(stage);
            if (k0 + kKC < k_end) {
                fetch_b(k0 + kKC);
            }
        } else {
            load_b_transposed(k0, stage);
        }
        __syncthreads();

        const int8_t* sb = smem_b + stage * kCols * kRow + tid * kRow;
        const uint32_t* sa = smem_a + stage * kI8NarrowRows * kNG;
        #pragma unroll
        for (int g = 0; g < kNG; ++g) {
            const uint32_t b = *reinterpret_cast<const uint32_t*>(sb + 4 * g);
            for (int m = 0; m < mlim; ++m) {
                acc[m] = __dp4a(int(sa[m * kNG + g]), int(b), acc[m]);
            }
        }
        stage ^= 1;
    }

    if (ncol >= N) {
        return;
    }
    if (p.k_splits > 1) {
        int32_t* part = reinterpret_cast<int32_t*>(p.partial) +
                        (int64_t(batch) * p.k_splits + split) * int64_t(M) * N;
        #pragma unroll
        for (int m = 0; m < mlim; ++m) {
            part[int64_t(m) * N + ncol] = acc[m];
        }
        return;
    }
    const int64_t c_off = gemm_batch_offset(p, p.c_bstr, batch);
    const int32_t* r_a_b = q.r_a + int64_t(batch) * int64_t(p.m);
    const int32_t* r_b_b =
        q.r_b + (q.r_b_device ? 0 : int64_t(batch) * int64_t(p.n));
    #pragma unroll
    for (int m = 0; m < mlim; ++m) {
        i8_epilogue_element(q, c_off, r_a_b, r_b_b, acc[m], m, ncol);
    }
}

/// Sum the k-split planes and run the integer epilogue once, exactly as the
/// single-pass kernel would have.
static __global__ void dense_gemm_i8_reduce_kernel(GemmI8Params q)
{
    const GemmParams& p = q.g;
    const int64_t plane = int64_t(p.m) * p.n;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= plane) {
        return;
    }
    const int m = int(idx / p.n);
    const int n = int(idx - int64_t(m) * p.n);
    const int batch = int(blockIdx.y);

    const int32_t* src =
        reinterpret_cast<const int32_t*>(p.partial) + (int64_t(batch) * p.k_splits) * plane + idx;
    int32_t sum = 0;
    for (int s = 0; s < p.k_splits; ++s) {
        sum += src[int64_t(s) * plane];
    }
    i8_epilogue_element(q, gemm_batch_offset(p, p.c_bstr, batch),
                        q.r_a + int64_t(batch) * int64_t(p.m),
                        q.r_b + (q.r_b_device ? 0 : int64_t(batch) * int64_t(p.n)), sum, m, n);
}


/// Launch the narrow-m kernel for the batch geometry with `splits` k slices.
bool i8_launch_narrow(const GemmI8Params& q, DataType a_dt, bool trans_b, int splits,
                      cudaStream_t stream)
{
    const GemmParams& p = q.g;
    const dim3 grid(unsigned((p.n + kI8NarrowCols - 1) / kI8NarrowCols), 1, unsigned(splits));
    constexpr unsigned kThreads = kI8NarrowThreads;
    if (a_dt == DataType::u8) {
        if (trans_b) {
            dense_gemm_i8_narrow_kernel<uint8_t, true><<<grid, kThreads, 0, stream>>>(q);
        } else {
            dense_gemm_i8_narrow_kernel<uint8_t, false><<<grid, kThreads, 0, stream>>>(q);
        }
    } else {
        if (trans_b) {
            dense_gemm_i8_narrow_kernel<int8_t, true><<<grid, kThreads, 0, stream>>>(q);
        } else {
            dense_gemm_i8_narrow_kernel<int8_t, false><<<grid, kThreads, 0, stream>>>(q);
        }
    }
    return cuda_launch_status() == Status::ok;
}

/// Sum the narrow route's k-split planes through the integer epilogue.
void i8_launch_narrow_reduce(const GemmI8Params& q, cudaStream_t stream)
{
    constexpr int kReduceThreads = 256;
    const int64_t plane = int64_t(q.g.m) * q.g.n;
    const dim3 rgrid(unsigned((plane + kReduceThreads - 1) / kReduceThreads),
                     unsigned(q.g.batch), 1);
    dense_gemm_i8_reduce_kernel<<<rgrid, kReduceThreads, 0, stream>>>(q);
}

} // namespace detail
} // namespace nnops::backend::cuda
