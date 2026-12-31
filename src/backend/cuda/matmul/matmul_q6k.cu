/// @file matmul_q6k.cu
/// @brief CUDA Q6_K x fp16 GEMV for the vocabulary projection.
///
/// Q4_0/Q4_1 models keep their tied token_embd (lm_head) in Q6_K. The weight
/// row is streamed once per output column: a warp stages one 210-byte Q6_K
/// block through shared memory with coalesced 16-bit loads, then each lane
/// decodes its eight six-bit values (one 16-value scale half) and accumulates
/// against the activation row. Four warps a block, one output column a warp,
/// so the vocab-sized grid keeps the machine full at M = 1.

#include "matmul_q6k_host.hpp"

#include "gemm_common.cuh"
#include "matmul_dense_host.hpp"
#include "matmul_op.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nnops::backend::cuda {

namespace {

constexpr int kQ6KBlockBytes = 210;
constexpr int kQ6KBlockElems = 256;
constexpr int kQ6KWarps = 4;
constexpr int kQ6KThreads = kQ6KWarps * 32;
constexpr int kQ6KRows = 1; ///< output columns one warp streams per block

template <class Elem>
__device__ __forceinline__ float q6k_load_elem(const Elem* p);
template <> __device__ __forceinline__ float q6k_load_elem<__half>(const __half* p)
{
    return __half2float(*p);
}
template <> __device__ __forceinline__ float q6k_load_elem<float>(const float* p)
{
    return *p;
}
template <class Elem>
__device__ __forceinline__ void q6k_store_elem(Elem* p, float v);
template <> __device__ __forceinline__ void q6k_store_elem<__half>(__half* p, float v)
{
    *p = __float2half(v);
}
template <> __device__ __forceinline__ void q6k_store_elem<float>(float* p, float v)
{
    *p = v;
}

/// Quantize one activation row to q8 per 32-value block: q[K] int8, d[K/32]
/// f32 scales. One warp per block; the workspace is stream-ordered.
template <class Elem>
__global__ __launch_bounds__(128) void q6k_quantize_x_kernel(
    const Elem* __restrict__ x, int64_t nb, int8_t* __restrict__ q,
    float* __restrict__ d)
{
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t b = int64_t(blockIdx.x) * 4 + warp;
    if (b >= nb) {
        return;
    }
    const float xv = q6k_load_elem<Elem>(x + b * 32 + lane);
    float amax = fabsf(xv);
    const bool bad = !isfinite(xv);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (__any_sync(0xffffffffu, bad) || !(amax > 0.0f)) {
        q[b * 32 + lane] = 0;
        if (lane == 0) {
            d[b] = 0.0f;
        }
        return;
    }
    const float inv = 127.0f / amax;
    float qf = rintf(xv * inv);
    qf = fmaxf(-127.0f, fminf(127.0f, qf));
    q[b * 32 + lane] = static_cast<int8_t>(int(qf));
    if (lane == 0) {
        d[b] = amax / 127.0f;
    }
}

__device__ __forceinline__ uint32_t q6k_ld32(const uint8_t* p)
{
    return uint32_t(*reinterpret_cast<const uint16_t*>(p)) |
           (uint32_t(*reinterpret_cast<const uint16_t*>(p + 2)) << 16);
}

__device__ __forceinline__ uint32_t q6k_pack4(uint32_t ql, uint32_t qh,
                                               bool high_nibble, int qh_shift)
{
    const uint32_t mask = 0x0F0F0F0Fu;
    const uint32_t nib = high_nibble ? ((ql >> 4) & mask) : (ql & mask);
    const uint32_t top = ((qh >> qh_shift) & 0x03030303u) << 4;
    // q - 32 folds into a byte-wise subtract, giving signed int8 bytes.
    return __vsub4(nib | top, 0x20202020u);
}

/// MMVQ-style Q6_K GEMV for one activation row: two output columns per CTA,
/// 64 threads per column. Each Q6_K block (256 values, 210 bytes) is split
/// across 8 threads: four threads per 128-value half, each owning 32 values
/// (eight from each of the four 6-bit groups). A thread reads its ql/qh bytes
/// straight from global memory, packs each 8-value group into two signed int8
/// words with one byte-wise subtract, and feeds __dp4a with the q8 activation.
template <class Elem>
__global__ __launch_bounds__(128) void q6k_mmvq_kernel(
    const int8_t* __restrict__ qx, const float* __restrict__ da,
    const uint8_t* __restrict__ w, int64_t w_row_bytes, int64_t N, int64_t K,
    Elem* __restrict__ out, int64_t ldc, const Elem* __restrict__ bias,
    const Elem* __restrict__ residual, int64_t ldr, GemmEpilogue epi)
{
    const int tid = int(threadIdx.x);
    const int row_sub = tid >> 6;
    const int ltid = tid & 63;
    const int64_t n = int64_t(blockIdx.x) * 2 + row_sub;
    const int64_t nb256 = K >> 8;
    float tmp = 0.0f;
    if (n < N) {
        const uint8_t* const row = w + n * w_row_bytes;
        const uint32_t* const qxu = reinterpret_cast<const uint32_t*>(qx);
        for (int64_t u = ltid; u < nb256 * 8; u += 64) {
            const int64_t b = u >> 3;
            const int sub = int(u & 7);
            const int half = sub >> 2;
            const int j = sub & 3;
            const uint8_t* const blk = row + b * kQ6KBlockBytes;
            const uint8_t* const ql = blk + half * 64;
            const int l = j * 8;
            const uint8_t* const qla = ql + l;
            const uint8_t* const qlb = ql + 32 + l;
            const uint8_t* const qhp = blk + 128 + half * 32 + l;
            const uint32_t qa0 = q6k_ld32(qla);
            const uint32_t qa1 = q6k_ld32(qla + 4);
            const uint32_t qb0 = q6k_ld32(qlb);
            const uint32_t qb1 = q6k_ld32(qlb + 4);
            const uint32_t qh0 = q6k_ld32(qhp);
            const uint32_t qh1 = q6k_ld32(qhp + 4);
            const uint16_t dbits = *reinterpret_cast<const uint16_t*>(blk + 208);
            const float dw = __half2float(__ushort_as_half(dbits));
            const int8_t* const sc =
                reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const int is = j >> 1;
            const int64_t ab = b * 8 + half * 4;
            const uint32_t* const act =
                qxu + ((ab * 32 + l) >> 2);

            // Group q1: qlA low nibble, qh bits 0-1, values l..l+7.
            int32_t sum = __dp4a(int(q6k_pack4(qa0, qh0, false, 0)),
                                 int(act[0]), 0);
            sum = __dp4a(int(q6k_pack4(qa1, qh1, false, 0)), int(act[1]), sum);
            tmp += float(sum) * (dw * float(sc[is]) * da[ab]);
            // Group q2: qlB low nibble, qh bits 2-3, values l+32..l+39.
            sum = __dp4a(int(q6k_pack4(qb0, qh0, false, 2)), int(act[8]), 0);
            sum = __dp4a(int(q6k_pack4(qb1, qh1, false, 2)), int(act[9]), sum);
            tmp += float(sum) * (dw * float(sc[is + 2]) * da[ab + 1]);
            // Group q3: qlA high nibble, qh bits 4-5, values l+64..l+71.
            sum = __dp4a(int(q6k_pack4(qa0, qh0, true, 4)), int(act[16]), 0);
            sum = __dp4a(int(q6k_pack4(qa1, qh1, true, 4)), int(act[17]), sum);
            tmp += float(sum) * (dw * float(sc[is + 4]) * da[ab + 2]);
            // Group q4: qlB high nibble, qh bits 6-7, values l+96..l+103.
            sum = __dp4a(int(q6k_pack4(qb0, qh0, true, 6)), int(act[24]), 0);
            sum = __dp4a(int(q6k_pack4(qb1, qh1, true, 6)), int(act[25]), sum);
            tmp += float(sum) * (dw * float(sc[is + 6]) * da[ab + 3]);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmp += __shfl_down_sync(0xffffffffu, tmp, off);
    }
    __shared__ float warp_sum[4];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        warp_sum[warp] = tmp;
    }
    __syncthreads();
    if (ltid != 0 || n >= N) {
        return;
    }
    const int wb = row_sub * 2;
    float v = warp_sum[wb] + warp_sum[wb + 1];
    if (bias != nullptr) {
        v += q6k_load_elem<Elem>(bias + n);
    }
    v = gemm_finish_epilogue(epi.qdq, epi.type, epi.ep_alpha, epi.ep_beta,
                             epi.min_clip, epi.max_clip, v);
    if (residual != nullptr) {
        v += q6k_load_elem<Elem>(residual + n);
    }
    q6k_store_elem<Elem>(out + n, v);
}

template <class Elem>
__global__ __launch_bounds__(kQ6KThreads) void q6k_gemv_kernel(
    const Elem* __restrict__ x, int64_t lda, const uint8_t* __restrict__ w,
    int64_t w_row_bytes, int64_t N, int64_t K, Elem* __restrict__ out,
    int64_t ldc, const Elem* __restrict__ bias, const Elem* __restrict__ residual,
    int64_t ldr, GemmEpilogue epi)
{
    __shared__ __align__(16) uint8_t sW[kQ6KWarps][kQ6KRows][224];
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t col_base = (int64_t(blockIdx.x) * kQ6KWarps + warp) * kQ6KRows;
    const int64_t row = int64_t(blockIdx.y);
    if (col_base >= N) {
        return;
    }

    const Elem* xrow = x + row * lda;
    uint8_t* sw = sW[warp][0];
    const int64_t nb = K / kQ6KBlockElems;

    // Lane's eight values inside every 256-value block: one 16-value scale
    // half, so all eight share d * scale.
    const int k0 = lane * 8;
    const int half = k0 >> 7;
    const int within = k0 & 127;
    const int g = within >> 5;
    const int off = within & 31;
    const int nib_shift = (g >= 2) ? 4 : 0;
    const int qh_shift = g * 2;
    const int scale_idx = half * 8 + g * 2 + (off >= 16 ? 1 : 0);

    float acc[kQ6KRows];
#pragma unroll
    for (int r = 0; r < kQ6KRows; ++r) {
        acc[r] = 0.0f;
    }

    for (int64_t b = 0; b < nb; ++b) {
        // Stage each row's 210-byte block through shared memory, coalesced.
        for (int r = 0; r < kQ6KRows; ++r) {
            const int64_t n = col_base + r;
            const uint8_t* src = w + n * w_row_bytes + b * kQ6KBlockBytes;
            uint8_t* dst = sW[warp][r];
            const bool live = n < N;
            for (int i = lane; i < 105; i += 32) {
                reinterpret_cast<uint16_t*>(dst)[i] =
                    live ? __ldg(reinterpret_cast<const uint16_t*>(src) + i)
                         : uint16_t(0);
            }
        }
        __syncwarp();

        const Elem* xp = xrow + b * kQ6KBlockElems + k0;
        float xv[8];
        if constexpr (std::is_same_v<Elem, __half>) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xp);
            const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
            const __half2 h2 = *reinterpret_cast<const __half2*>(&raw.z);
            const __half2 h3 = *reinterpret_cast<const __half2*>(&raw.w);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            xv[0] = f0.x; xv[1] = f0.y;
            xv[2] = f1.x; xv[3] = f1.y;
            xv[4] = f2.x; xv[5] = f2.y;
            xv[6] = f3.x; xv[7] = f3.y;
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                xv[t] = xp[t];
            }
        }

        for (int r = 0; r < kQ6KRows; ++r) {
            const uint8_t* blk = sw + r * 224;
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk + 208);
            const float d = __half2float(__ushort_as_half(d_bits));
            const int8_t sc = static_cast<int8_t>(blk[192 + scale_idx]);
            const float ds = d * static_cast<float>(sc);
            const uint8_t* qlp = blk + half * 64 + (g & 1) * 32 + off;
            const uint8_t* qhp = blk + 128 + half * 32 + off;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = (qlp[t] >> nib_shift) & 0x0F;
                const int top = (qhp[t] >> qh_shift) & 0x03;
                const int q = (nib | (top << 4)) - 32;
                acc[r] = fmaf(ds * static_cast<float>(q), xv[t], acc[r]);
            }
        }
        __syncwarp();
    }

    float vals[kQ6KRows];
#pragma unroll
    for (int r = 0; r < kQ6KRows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        vals[r] = v;
    }
    if (lane != 0) {
        return;
    }
#pragma unroll
    for (int r = 0; r < kQ6KRows; ++r) {
        const int64_t n = col_base + r;
        if (n >= N) {
            continue;
        }
        float v = vals[r];
        if (bias != nullptr) {
            v += q6k_load_elem<Elem>(bias + n);
        }
        v = gemm_finish_epilogue(epi.qdq, epi.type, epi.ep_alpha, epi.ep_beta,
                                 epi.min_clip, epi.max_clip, v);
        if (residual != nullptr) {
            v += q6k_load_elem<Elem>(residual + row * ldr + n);
        }
        q6k_store_elem<Elem>(out + row * ldc + n, v);
    }
}

} // namespace

Status q6k_gemm_route(const TensorView& a, const TensorView& b, TensorView& c,
                      const TensorView* bias, int64_t rows, int64_t N, int64_t K,
                      bool trans_a, bool trans_b, const Epilogue& epi,
                      const TensorView* residual, cudaStream_t stream)
{
    if (trans_a || !trans_b || b.rank() != 2 || b.data_type() != DataType::q6_k) {
        return Status::unsupported;
    }
    const DataType dt = a.data_type();
    if (dt != DataType::f16 && dt != DataType::f32) {
        return Status::unsupported;
    }
    if (c.data_type() != dt || N <= 0 || rows <= 0 || K <= 0 || K % kQ6KBlockElems != 0) {
        return Status::unsupported;
    }
    if (b.shape(0) != N) {
        return Status::invalid_argument;
    }
    if (a.numel() != rows * K || c.numel() != rows * N) {
        return Status::unsupported;
    }
    if (rows > 65535) {
        return Status::unsupported;
    }
    if (bias != nullptr && bias->data_type() != dt) {
        return Status::invalid_argument;
    }
    if (residual != nullptr && residual->data_type() != dt) {
        return Status::invalid_argument;
    }
    if (b.row_stride_elems() != K / kQ6KBlockElems &&
        b.row_stride_elems() != 0) {
        // Padded block rows are fine; the kernel walks blocks * 210 bytes.
    }
    const int64_t row_blocks = b.row_stride_elems() > 0
                                   ? b.row_stride_elems()
                                   : K / kQ6KBlockElems;
    const int64_t w_row_bytes = row_blocks * kQ6KBlockBytes;
    GemmParams p = gemm_params_from_views(a, b, c, bias, rows, N, K, 1.0f, 0.0f, epi,
                                          residual);
    GemmEpilogue ge = p.epi;
    const void* bias_p = bias != nullptr ? bias->ptr<void>() : nullptr;
    const void* res_p = residual != nullptr ? residual->ptr<void>() : nullptr;
    const int64_t ldr = residual != nullptr ? residual->row_stride_elems() : 0;
    if (rows == 1 && K % 32 == 0) {
        const int64_t nb32 = K >> 5;
        const detail::GemmWorkspace ws =
            detail::gemm_workspace_alloc(K + nb32 * int64_t(sizeof(float)), stream);
        if (ws.ptr == nullptr) {
            return Status::out_of_memory;
        }
        int8_t* qx = static_cast<int8_t*>(ws.ptr);
        float* da = reinterpret_cast<float*>(qx + K);
        const dim3 qgrid(static_cast<unsigned>((nb32 + 3) / 4), 1, 1);
        const dim3 vgrid(static_cast<unsigned>((N + 1) / 2), 1, 1);
        if (dt == DataType::f16) {
            q6k_quantize_x_kernel<__half><<<qgrid, 128, 0, stream>>>(
                static_cast<const __half*>(a.ptr<void>()), nb32, qx, da);
            q6k_mmvq_kernel<__half><<<vgrid, 128, 0, stream>>>(
                qx, da, static_cast<const uint8_t*>(b.ptr<void>()), w_row_bytes,
                N, K, static_cast<__half*>(c.ptr<void>()), c.row_stride_elems(),
                static_cast<const __half*>(bias_p),
                static_cast<const __half*>(res_p), ldr, ge);
        } else {
            q6k_quantize_x_kernel<float><<<qgrid, 128, 0, stream>>>(
                static_cast<const float*>(a.ptr<void>()), nb32, qx, da);
            q6k_mmvq_kernel<float><<<vgrid, 128, 0, stream>>>(
                qx, da, static_cast<const uint8_t*>(b.ptr<void>()), w_row_bytes,
                N, K, static_cast<float*>(c.ptr<void>()), c.row_stride_elems(),
                static_cast<const float*>(bias_p),
                static_cast<const float*>(res_p), ldr, ge);
        }
        detail::gemm_workspace_free(ws, stream);
        return cuda_launch_status();
    }
    const dim3 grid(
        static_cast<unsigned>((N + kQ6KWarps * kQ6KRows - 1) /
                              (kQ6KWarps * kQ6KRows)),
        static_cast<unsigned>(rows));
    if (dt == DataType::f16) {
        q6k_gemv_kernel<__half><<<grid, kQ6KThreads, 0, stream>>>(
            static_cast<const __half*>(a.ptr<void>()), a.row_stride_elems(),
            static_cast<const uint8_t*>(b.ptr<void>()), w_row_bytes, N, K,
            static_cast<__half*>(c.ptr<void>()), c.row_stride_elems(),
            static_cast<const __half*>(bias_p), static_cast<const __half*>(res_p),
            ldr, ge);
    } else {
        q6k_gemv_kernel<float><<<grid, kQ6KThreads, 0, stream>>>(
            static_cast<const float*>(a.ptr<void>()), a.row_stride_elems(),
            static_cast<const uint8_t*>(b.ptr<void>()), w_row_bytes, N, K,
            static_cast<float*>(c.ptr<void>()), c.row_stride_elems(),
            static_cast<const float*>(bias_p), static_cast<const float*>(res_p),
            ldr, ge);
    }
    return cuda_launch_status();
}

} // namespace nnops::backend::cuda
