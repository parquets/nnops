/// @file matmul_q4.cu
/// @brief The w4a16 GEMM's host front end and decode kernels: the block-packed
///        weight, the 16-bit activation, and the pose checks around them.
///
/// Both 16-bit element types are instantiated here. The routes are the dense
/// tile's block-decode fill (matmul_q4_kernel.cuh), the w4a8 int8 prefill (f16
/// only), and the decode engines: the warp-per-row GEMV, the MMVQ-style direct
/// and tile-staged dp4a loops, and the narrow-m column loop. The tile pose also
/// serves a whole MoE stage.

#include "matmul_q4_kernel.cuh"
#include "matmul_q4_host.hpp"
#include "matmul_i8.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace nnops::backend::cuda {

namespace {

template <class Elem> bool q4_dispatch(const Q4Call& call, cudaStream_t stream)
{
    return q4_run<Q4Tile, Elem>(call, stream);
}

// ---- warp-per-row GEMV for a single row ------------------------------------
//
// One warp owns one output column and streams the column's contiguous block
// run: all 32 lanes stage a 32-block chunk coalesced into shared memory, each
// lane then decodes one 32-value block and dots it against the activation row.
// A block with 4 warps covers 4 columns, so a hidden-size matrix (N = 2048)
// launches 512 blocks instead of the 16 a 128-columns-per-block kernel gets,
// which is what the decode route needs to keep the memory pipe full. The
// per-block scale is folded into the lane's partial sum before the final
// warp reduction.

__device__ __forceinline__ float q4w_half_to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float q4w_half_to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __half q4w_from_float(__half, float v) { return __float2half(v); }
__device__ __forceinline__ __nv_bfloat16 q4w_from_float(__nv_bfloat16, float v)
{
    return __float2bfloat16(v);
}

template <class Elem, int FMT>
__global__ __launch_bounds__(128) void q4_warp_row_kernel(
    GemmParams p, int64_t b_row_blocks, int block_bytes)
{
    constexpr int WARPS = 4;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t col = int64_t(blockIdx.x) * WARPS + warp;
    const int64_t row = int64_t(blockIdx.y);
    if (row >= p.m) {
        return;
    }
    __shared__ __align__(16) uint8_t sW[WARPS][32 * 34];
    uint8_t* sw = sW[warp];
    const Elem* Arow = static_cast<const Elem*>(p.a) + row * p.lda;
    const uint8_t* B = static_cast<const uint8_t*>(p.b);

    float sum = 0.0f;
    const int64_t nb = int64_t(p.k) >> 5;
    if (col < p.n) {
        const uint8_t* Brow = B + col * b_row_blocks * block_bytes;
        for (int64_t base = 0; base < nb; base += 32) {
            const int cnt = int(nb - base < 32 ? nb - base : 32);
            const int bytes = cnt * block_bytes;
            const uint8_t* src = Brow + base * block_bytes;
            if ((bytes & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
                const int vecs = bytes >> 4;
                for (int v = lane; v < vecs; v += 32) {
                    *reinterpret_cast<uint4*>(sw + (v << 4)) =
                        *reinterpret_cast<const uint4*>(src + (v << 4));
                }
            } else {
                const int words = bytes >> 1;
                for (int w = lane; w < words; w += 32) {
                    *reinterpret_cast<uint16_t*>(sw + (w << 1)) =
                        *reinterpret_cast<const uint16_t*>(src + (w << 1));
                }
            }
            __syncwarp();
            if (lane < cnt) {
                const uint8_t* blk = sw + lane * block_bytes;
                const int64_t k0 = (base + lane) * 32;
                union {
                    uint4 v[4];
                    Elem e[32];
                } xb;
                const uint4* xp = reinterpret_cast<const uint4*>(Arow + k0);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    xb.v[t] = xp[t];
                }
                float xv[32];
#pragma unroll
                for (int t = 0; t < 32; ++t) {
                    xv[t] = q4w_half_to_float(xb.e[t]);
                }
                const float d = __half2float(__ushort_as_half(
                    *reinterpret_cast<const uint16_t*>(blk)));
                if constexpr (FMT == 0) { // q4_0
                    const uint8_t* qs = blk + 2;
                    float dot = 0.0f;
                    float sx = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = qs[i];
                        dot = fmaf(float(byte & 0x0F), xv[i], dot);
                        dot = fmaf(float(byte >> 4), xv[i + 16], dot);
                        sx += xv[i] + xv[i + 16];
                    }
                    sum += d * (dot - 8.0f * sx);
                } else if constexpr (FMT == 1) { // q4_1
                    const float m = __half2float(__ushort_as_half(
                        *reinterpret_cast<const uint16_t*>(blk + 2)));
                    const uint8_t* qs = blk + 4;
                    float dot = 0.0f;
                    float sx = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = qs[i];
                        dot = fmaf(float(byte & 0x0F), xv[i], dot);
                        dot = fmaf(float(byte >> 4), xv[i + 16], dot);
                        sx += xv[i] + xv[i + 16];
                    }
                    sum += d * dot + m * sx;
                } else { // q8_0
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        dot = fmaf(float(qs[i]), xv[i], dot);
                    }
                    sum += d * dot;
                }
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane != 0 || col >= p.n) {
        return;
    }
    Elem* C = static_cast<Elem*>(p.c) + row * p.ldc + col;
    float v = p.epi.alpha * sum;
    if (p.epi.bias != nullptr) {
        const Elem* bias = static_cast<const Elem*>(p.epi.bias);
        v += q4w_half_to_float(bias[p.epi.bias_row ? 0 : col]);
    }
    if (p.epi.beta != 0.0f) {
        v += p.epi.beta * q4w_half_to_float(C[0]);
    }
    v = gemm_finish_epilogue(p.epi.qdq, p.epi.type, p.epi.ep_alpha, p.epi.ep_beta,
                             p.epi.min_clip, p.epi.max_clip, v);
    if (p.epi.residual != nullptr) {
        const Elem* residual = static_cast<const Elem*>(p.epi.residual);
        v += q4w_half_to_float(residual[row * p.epi.ldr + col]);
    }
    C[0] = q4w_from_float(Elem{}, v);
}


// ---- dp4a warp-per-row GEMV -------------------------------------------------
//
// The f16 FMA form above is bound by the instruction count per 18-byte block
// (32 half conversions, 32 FMAs, nibble extraction) long before the memory
// system is. Quantizing the activation row to q8 per 32-value block (scale +
// int32 sum, the q8_1 contract) lets each Q4 block reduce to eight dp4a
// instructions: the payload word's low and high nibbles are the two value
// groups (q and q+16), and the Q4_0 offset folds into one dot with the q8 sum.
// Each warp handles COLS output columns and reuses the q8 block from registers,
// halving the activation read traffic and leaving the kernel weight-bandwidth
// bound. The quantize kernel writes one 32-byte q8 row, f32 scale and i32 sum
// per block into a stream-ordered workspace the GEMM's scratch allocator
// hands out (capture-safe under a CUDA graph).

struct Q4XQ8 {
    int8_t* q = nullptr;
    float* d = nullptr;
    int32_t* sum = nullptr;
    int64_t bytes = 0;
};

inline Q4XQ8 q4_xq8_layout(void* base, int64_t nb)
{
    Q4XQ8 out;
    out.bytes = nb * 40;
    out.q = static_cast<int8_t*>(base);
    out.d = reinterpret_cast<float*>(out.q + nb * 32);
    out.sum = reinterpret_cast<int32_t*>(out.d + nb);
    return out;
}

template <class Elem>
__global__ __launch_bounds__(128) void q4_quantize_x_kernel(
    const Elem* __restrict__ x, int64_t nb, int8_t* __restrict__ q,
    float* __restrict__ d, int32_t* __restrict__ sum)
{
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t b = int64_t(blockIdx.x) * 4 + warp;
    if (b >= nb) {
        return;
    }
    const float xv = q4w_half_to_float(x[b * 32 + lane]);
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
            sum[b] = 0;
        }
        return;
    }
    const float inv = 127.0f / amax;
    float qf = rintf(xv * inv);
    qf = fmaxf(-127.0f, fminf(127.0f, qf));
    const int qi = int(qf);
    q[b * 32 + lane] = static_cast<int8_t>(qi);
    int32_t total = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, off);
    }
    if (lane == 0) {
        d[b] = amax / 127.0f;
        sum[b] = total;
    }
}

__device__ __forceinline__ uint32_t q4w_word2(const uint8_t* p)
{
    const uint32_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return lo | (hi << 16);
}

template <class Elem, int FMT, int COLS>
__global__ __launch_bounds__(128) void q4_warp_row_dp4a_kernel(
    GemmParams p, int64_t b_row_blocks, int block_bytes, Q4XQ8 xq8, int64_t nb)
{
    constexpr int WARPS = 4;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t col0 = (int64_t(blockIdx.x) * WARPS + warp) * COLS;
    const int64_t row = int64_t(blockIdx.y);
    if (row >= p.m || col0 >= p.n) {
        return;
    }
    __shared__ __align__(16) uint8_t sW[WARPS][32 * 34];
    uint8_t* sw = sW[warp];
    const uint8_t* B = static_cast<const uint8_t*>(p.b);
    const uint32_t* qx_words = reinterpret_cast<const uint32_t*>(xq8.q);

    float total[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        total[c] = 0.0f;
    }

    for (int64_t base = 0; base < nb; base += 32) {
        const int cnt = int(nb - base < 32 ? nb - base : 32);
        uint32_t qa[8];
        float da = 0.0f;
        int32_t sa = 0;
        if (lane < cnt) {
            const int64_t b = base + lane;
            const uint4* qp = reinterpret_cast<const uint4*>(qx_words + b * 8);
            const uint4 lo = qp[0];
            const uint4 hi = qp[1];
            qa[0] = lo.x; qa[1] = lo.y; qa[2] = lo.z; qa[3] = lo.w;
            qa[4] = hi.x; qa[5] = hi.y; qa[6] = hi.z; qa[7] = hi.w;
            da = xq8.d[b];
            sa = xq8.sum[b];
        }
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int64_t col = col0 + c;
            const bool live = col < p.n;
            const uint8_t* Brow = B + col * b_row_blocks * block_bytes;
            const uint8_t* src = Brow + base * block_bytes;
            const int bytes = cnt * block_bytes;
            if (live && (bytes & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
                const int vecs = bytes >> 4;
                for (int v = lane; v < vecs; v += 32) {
                    *reinterpret_cast<uint4*>(sw + (v << 4)) =
                        *reinterpret_cast<const uint4*>(src + (v << 4));
                }
            } else {
                const int words = bytes >> 1;
                for (int w = lane; w < words; w += 32) {
                    *reinterpret_cast<uint16_t*>(sw + (w << 1)) =
                        live ? *reinterpret_cast<const uint16_t*>(src + (w << 1))
                             : uint16_t(0);
                }
            }
            __syncwarp();
            if (live && lane < cnt) {
                const uint8_t* blk = sw + lane * block_bytes;
                const float dw = __half2float(__ushort_as_half(
                    *reinterpret_cast<const uint16_t*>(blk)));
                if constexpr (FMT == 0) { // q4_0
                    const uint8_t* qs = blk + 2;
                    const uint32_t w0 = q4w_word2(qs);
                    const uint32_t w1 = q4w_word2(qs + 4);
                    const uint32_t w2 = q4w_word2(qs + 8);
                    const uint32_t w3 = q4w_word2(qs + 12);
                    const uint32_t m = 0x0F0F0F0Fu;
                    int32_t acc = 0;
                    acc = __dp4a(int(w0 & m), int(qa[0]), acc);
                    acc = __dp4a(int((w0 >> 4) & m), int(qa[4]), acc);
                    acc = __dp4a(int(w1 & m), int(qa[1]), acc);
                    acc = __dp4a(int((w1 >> 4) & m), int(qa[5]), acc);
                    acc = __dp4a(int(w2 & m), int(qa[2]), acc);
                    acc = __dp4a(int((w2 >> 4) & m), int(qa[6]), acc);
                    acc = __dp4a(int(w3 & m), int(qa[3]), acc);
                    acc = __dp4a(int((w3 >> 4) & m), int(qa[7]), acc);
                    total[c] += dw * da * float(acc - 8 * sa);
                } else if constexpr (FMT == 1) { // q4_1
                    const float mw = __half2float(__ushort_as_half(
                        *reinterpret_cast<const uint16_t*>(blk + 2)));
                    const uint32_t* qw = reinterpret_cast<const uint32_t*>(blk + 4);
                    const uint32_t mask = 0x0F0F0F0Fu;
                    const uint32_t w0 = qw[0], w1 = qw[1], w2 = qw[2], w3 = qw[3];
                    int32_t acc = 0;
                    acc = __dp4a(int(w0 & mask), int(qa[0]), acc);
                    acc = __dp4a(int((w0 >> 4) & mask), int(qa[4]), acc);
                    acc = __dp4a(int(w1 & mask), int(qa[1]), acc);
                    acc = __dp4a(int((w1 >> 4) & mask), int(qa[5]), acc);
                    acc = __dp4a(int(w2 & mask), int(qa[2]), acc);
                    acc = __dp4a(int((w2 >> 4) & mask), int(qa[6]), acc);
                    acc = __dp4a(int(w3 & mask), int(qa[3]), acc);
                    acc = __dp4a(int((w3 >> 4) & mask), int(qa[7]), acc);
                    total[c] += dw * da * float(acc) + mw * da * float(sa);
                } else { // q8_0
                    const uint8_t* qs = blk + 2;
                    int32_t acc = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc = __dp4a(int(q4w_word2(qs + i * 4)), int(qa[i]), acc);
                    }
                    total[c] += dw * da * float(acc);
                }
            }
            __syncwarp();
        }
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total[c] += __shfl_down_sync(0xffffffffu, total[c], off);
        }
    }
    if (lane != 0) {
        return;
    }
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const int64_t col = col0 + c;
        if (col >= p.n) {
            continue;
        }
        Elem* C = static_cast<Elem*>(p.c) + row * p.ldc + col;
        float v = p.epi.alpha * total[c];
        if (p.epi.bias != nullptr) {
            const Elem* bias = static_cast<const Elem*>(p.epi.bias);
            v += q4w_half_to_float(bias[p.epi.bias_row ? 0 : col]);
        }
        if (p.epi.beta != 0.0f) {
            v += p.epi.beta * q4w_half_to_float(C[0]);
        }
        v = gemm_finish_epilogue(p.epi.qdq, p.epi.type, p.epi.ep_alpha, p.epi.ep_beta,
                                 p.epi.min_clip, p.epi.max_clip, v);
        if (p.epi.residual != nullptr) {
            const Elem* residual = static_cast<const Elem*>(p.epi.residual);
            v += q4w_half_to_float(residual[row * p.epi.ldr + col]);
        }
        C[0] = q4w_from_float(Elem{}, v);
    }
}


// Small-N form: the four warps of a block split the K range for the same
// COLS columns and reduce their partial sums in shared memory. A hidden-size
// or projection matrix with N=256 otherwise launches only a few dozen blocks
// and leaves most of the machine idle; splitting K raises the grid by 4x with
// no partial buffer or second kernel. Each warp walks its own range of blocks,
// so the activation q8 row is still read once per column group.
template <class Elem, int FMT, int COLS>
__global__ __launch_bounds__(128) void q4_warp_split_dp4a_kernel(
    GemmParams p, int64_t b_row_blocks, int block_bytes, Q4XQ8 xq8, int64_t nb)
{
    constexpr int WARPS = 4;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t col0 = int64_t(blockIdx.x) * COLS;
    const int64_t row = int64_t(blockIdx.y);
    if (row >= p.m || col0 >= p.n) {
        return;
    }
    __shared__ __align__(16) uint8_t sW[WARPS][32 * 34];
    __shared__ float sRed[WARPS][COLS];
    uint8_t* sw = sW[warp];
    const uint8_t* B = static_cast<const uint8_t*>(p.b);
    const uint32_t* qx_words = reinterpret_cast<const uint32_t*>(xq8.q);
    const int64_t b_begin = nb * warp / WARPS;
    const int64_t b_end = nb * (warp + 1) / WARPS;

    float total[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        total[c] = 0.0f;
    }

    for (int64_t base = b_begin; base < b_end; base += 32) {
        const int cnt = int(b_end - base < 32 ? b_end - base : 32);
        uint32_t qa[8];
        float da = 0.0f;
        int32_t sa = 0;
        if (lane < cnt) {
            const int64_t b = base + lane;
            const uint4* qp = reinterpret_cast<const uint4*>(qx_words + b * 8);
            const uint4 lo = qp[0];
            const uint4 hi = qp[1];
            qa[0] = lo.x; qa[1] = lo.y; qa[2] = lo.z; qa[3] = lo.w;
            qa[4] = hi.x; qa[5] = hi.y; qa[6] = hi.z; qa[7] = hi.w;
            da = xq8.d[b];
            sa = xq8.sum[b];
        }
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int64_t col = col0 + c;
            const bool live = col < p.n;
            const uint8_t* Brow = B + col * b_row_blocks * block_bytes;
            const uint8_t* src = Brow + base * block_bytes;
            const int bytes = cnt * block_bytes;
            if (live && (bytes & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
                const int vecs = bytes >> 4;
                for (int v = lane; v < vecs; v += 32) {
                    *reinterpret_cast<uint4*>(sw + (v << 4)) =
                        *reinterpret_cast<const uint4*>(src + (v << 4));
                }
            } else {
                const int words = bytes >> 1;
                for (int w = lane; w < words; w += 32) {
                    *reinterpret_cast<uint16_t*>(sw + (w << 1)) =
                        live ? *reinterpret_cast<const uint16_t*>(src + (w << 1))
                             : uint16_t(0);
                }
            }
            __syncwarp();
            if (live && lane < cnt) {
                const uint8_t* blk = sw + lane * block_bytes;
                const float dw = __half2float(__ushort_as_half(
                    *reinterpret_cast<const uint16_t*>(blk)));
                if constexpr (FMT == 0) {
                    const uint8_t* qs = blk + 2;
                    const uint32_t w0 = q4w_word2(qs);
                    const uint32_t w1 = q4w_word2(qs + 4);
                    const uint32_t w2 = q4w_word2(qs + 8);
                    const uint32_t w3 = q4w_word2(qs + 12);
                    const uint32_t m = 0x0F0F0F0Fu;
                    int32_t acc = 0;
                    acc = __dp4a(int(w0 & m), int(qa[0]), acc);
                    acc = __dp4a(int((w0 >> 4) & m), int(qa[4]), acc);
                    acc = __dp4a(int(w1 & m), int(qa[1]), acc);
                    acc = __dp4a(int((w1 >> 4) & m), int(qa[5]), acc);
                    acc = __dp4a(int(w2 & m), int(qa[2]), acc);
                    acc = __dp4a(int((w2 >> 4) & m), int(qa[6]), acc);
                    acc = __dp4a(int(w3 & m), int(qa[3]), acc);
                    acc = __dp4a(int((w3 >> 4) & m), int(qa[7]), acc);
                    total[c] += dw * da * float(acc - 8 * sa);
                } else if constexpr (FMT == 1) {
                    const float mw = __half2float(__ushort_as_half(
                        *reinterpret_cast<const uint16_t*>(blk + 2)));
                    const uint32_t* qw = reinterpret_cast<const uint32_t*>(blk + 4);
                    const uint32_t mask = 0x0F0F0F0Fu;
                    const uint32_t w0 = qw[0], w1 = qw[1], w2 = qw[2], w3 = qw[3];
                    int32_t acc = 0;
                    acc = __dp4a(int(w0 & mask), int(qa[0]), acc);
                    acc = __dp4a(int((w0 >> 4) & mask), int(qa[4]), acc);
                    acc = __dp4a(int(w1 & mask), int(qa[1]), acc);
                    acc = __dp4a(int((w1 >> 4) & mask), int(qa[5]), acc);
                    acc = __dp4a(int(w2 & mask), int(qa[2]), acc);
                    acc = __dp4a(int((w2 >> 4) & mask), int(qa[6]), acc);
                    acc = __dp4a(int(w3 & mask), int(qa[3]), acc);
                    acc = __dp4a(int((w3 >> 4) & mask), int(qa[7]), acc);
                    total[c] += dw * da * float(acc) + mw * da * float(sa);
                } else {
                    const uint8_t* qs = blk + 2;
                    int32_t acc = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc = __dp4a(int(q4w_word2(qs + i * 4)), int(qa[i]), acc);
                    }
                    total[c] += dw * da * float(acc);
                }
            }
            __syncwarp();
        }
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total[c] += __shfl_down_sync(0xffffffffu, total[c], off);
        }
        if (lane == 0) {
            sRed[warp][c] = total[c];
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const int64_t col = col0 + c;
        if (col >= p.n) {
            continue;
        }
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sum += sRed[w][c];
        }
        Elem* C = static_cast<Elem*>(p.c) + row * p.ldc + col;
        float v = p.epi.alpha * sum;
        if (p.epi.bias != nullptr) {
            const Elem* bias = static_cast<const Elem*>(p.epi.bias);
            v += q4w_half_to_float(bias[p.epi.bias_row ? 0 : col]);
        }
        if (p.epi.beta != 0.0f) {
            v += p.epi.beta * q4w_half_to_float(C[0]);
        }
        v = gemm_finish_epilogue(p.epi.qdq, p.epi.type, p.epi.ep_alpha, p.epi.ep_beta,
                                 p.epi.min_clip, p.epi.max_clip, v);
        if (p.epi.residual != nullptr) {
            const Elem* residual = static_cast<const Elem*>(p.epi.residual);
            v += q4w_half_to_float(residual[row * p.epi.ldr + col]);
        }
        C[0] = q4w_from_float(Elem{}, v);
    }
}


// ---- w4a8 int8 tensor-core prefill -----------------------------------------
//
// Prefill (M > 16, f16 only) decodes each Q4 block to int8 in the B panel and
// runs the SM80 m16n8k32 s8 MMA: one mma instruction per 32-value block instead
// of two f16 atoms per block, and the decode is eight nibble word operations
// rather than 32 fp16 conversions. The per-32-block scales are applied after
// each integer mma into a float accumulator, so the result stays exact to the
// Q4 format's block scales (Q4_0's -8 folds into a dot with the activation block
// sum, Q4_1's minimum into a second dot). A prepass quantizes the activation
// rows to q8 per 32-value block into a stream-ordered workspace.

struct Q4PreParams {
    GemmParams g;
    const int8_t* aq = nullptr;
    const float* asc = nullptr;
    const int32_t* asum = nullptr;
    int64_t b_row_blocks = 0;
};

template <class Elem, bool NeedSum>
__global__ __launch_bounds__(256) void q4_quantize_a_kernel(
    const Elem* __restrict__ A, int64_t lda, int64_t M, int64_t K,
    int8_t* __restrict__ q, float* __restrict__ sc, int32_t* __restrict__ sum)
{
    const int64_t nb = K >> 5;
    const int64_t w = int64_t(blockIdx.x) * 256 + int64_t(threadIdx.x);
    if (w >= M * nb) {
        return;
    }
    const int64_t row = w / nb;
    const int64_t b = w - row * nb;
    const Elem* const src = A + row * lda + b * 32;
    union {
        uint4 v[4];
        Elem e[32];
    } buf;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        buf.v[t] = reinterpret_cast<const uint4*>(src)[t];
    }
    float amax = 0.0f;
    bool bad = false;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = q4w_half_to_float(buf.e[i]);
        if (!isfinite(v)) {
            bad = true;
        } else {
            amax = fmaxf(amax, fabsf(v));
        }
    }
    int8_t* const dst = q + row * K + b * 32;
    if (bad || !(amax > 0.0f)) {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dst) = zero;
        *reinterpret_cast<uint4*>(dst + 16) = zero;
        sc[w] = 0.0f;
        if constexpr (NeedSum) {
            sum[w] = 0;
        }
        return;
    }
    const float inv = 127.0f / amax;
    int32_t total = 0;
    uint32_t outw[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t word = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v = rintf(q4w_half_to_float(buf.e[4 * g + t]) * inv);
            v = fmaxf(-127.0f, fminf(127.0f, v));
            const int qi = int(v);
            if constexpr (NeedSum) {
                total += qi;
            }
            word |= (uint32_t(uint8_t(int8_t(qi))) << (8 * t));
        }
        outw[g] = word;
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(dst + 16) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
    sc[w] = amax / 127.0f;
    if constexpr (NeedSum) {
        sum[w] = total;
    }
}

template <int FMT>
__global__ __launch_bounds__(256, 2) void q4_prefill_i8_kernel(Q4PreParams q)
{
    constexpr int BM = 64, BN = 128, BK = 64, ST = 2;
    constexpr int WM = 32, WN = 32, MA = 2, NA = 4;
    constexpr int LD = BK + 16;
    constexpr int kKC = BK / 32;
    constexpr int kASize = kKC * BM; // 128
    constexpr int kBSize = kKC * BN; // 256
    constexpr int kBlockBytes = FMT == 0 ? 18 : (FMT == 1 ? 20 : 34);
    constexpr int kPairBytes = 2 * kBlockBytes;
    constexpr int kVecs = FMT == 0 ? 3 : (FMT == 1 ? 3 : 5);
    constexpr int kRawWords = kVecs * 4;       // aligned raw words per row
    constexpr int kRawStage = BN * kRawWords;  // words
    extern __shared__ __align__(16) unsigned char smem[];
    int8_t* const sA = reinterpret_cast<int8_t*>(smem);
    int8_t* const sB = sA + ST * BM * LD;
    uint32_t* const sRaw = reinterpret_cast<uint32_t*>(sB + ST * BN * LD);
    float* const sASc = reinterpret_cast<float*>(sRaw + kRawStage);
    int32_t* const sASum = reinterpret_cast<int32_t*>(sASc + ST * kASize);
    // Q4_1 interleaves (scale, min) as float2 in the sBSc region, using the
    // full 2 * ST * kBSize float budget the separate arrays occupied.
    float* const sBSc = reinterpret_cast<float*>(sASum + ST * kASize);

    const GemmParams& gp = q.g;
    const int M = int(gp.m), N = int(gp.n), K = int(gp.k);
    const int num_m = (M + BM - 1) / BM;
    const int n_idx = int(blockIdx.x) / num_m;
    const int m_idx = int(blockIdx.x) - n_idx * num_m;
    const int m_tile = m_idx * BM;
    const int n_tile = n_idx * BN;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    const int k_tiles = K / BK;
    const int64_t nb = K >> 5;
    const int64_t row_bytes = q.b_row_blocks * kBlockBytes;
    const uint8_t* const B = static_cast<const uint8_t*>(gp.b);

    // Hoist the per-thread panel addresses out of the k loop: the A row and
    // weight row bases are invariant, and only a small k-dependent byte offset
    // changes each iteration.
    const int a_row = tid >> 2;
    const int a_vec = tid & 3;
    const int a_gm = m_tile + a_row;
    const bool a_ok = a_gm < M;
    const int8_t* const a_src_base =
        a_ok ? (q.aq + int64_t(a_gm) * K + a_vec * 16)
             : static_cast<const int8_t*>(q.aq);
    int8_t* const a_dst_base = sA + a_row * LD + a_vec * 16;

    const int sc_row = tid >> 1;
    const int sc_kb = tid & 1;
    const int sc_gm = m_tile + sc_row;
    const bool sc_ok = sc_gm < M;
    // Pair rows r and r+8 next to each other in the shared scale layout so
    // the MMA fragment scale fetches become vector LDS loads.
    const int sc_perm = (sc_row & 48) | ((sc_row & 7) << 1) |
                        ((sc_row >> 3) & 1);
    const int sc_dst_off = sc_kb * BM + sc_perm;
    const float* const asc_src_base =
        sc_ok ? (q.asc + int64_t(sc_gm) * nb + sc_kb) : q.asc;
    const int32_t* const asum_src_base =
        (FMT == 1 && sc_ok) ? (q.asum + int64_t(sc_gm) * nb + sc_kb) : q.asum;

    constexpr int kRawCopies = (BN * kVecs + 255) / 256;
    const uint8_t* raw_src_base[kRawCopies];
    uint32_t* raw_dst_base[kRawCopies];
    bool raw_ok[kRawCopies];
    bool raw_valid[kRawCopies];
#pragma unroll
    for (int c = 0; c < kRawCopies; ++c) {
        const int idx = tid + c * 256;
        if (idx < BN * kVecs) {
            const int row = idx / kVecs;
            const int v = idx - row * kVecs;
            const int gn = n_tile + row;
            raw_ok[c] = gn < N;
            raw_src_base[c] = raw_ok[c]
                ? (B + int64_t(gn) * row_bytes + v * 16)
                : B;
            raw_dst_base[c] = sRaw + row * kRawWords + v * 4;
            raw_valid[c] = true;
        } else {
            // Skip the copy entirely: a zero-fill predicate (src_size == 0)
            // would still write 16 zero bytes to the destination -- and here
            // there is no safe destination, so it would corrupt row 0 of sRaw.
            raw_ok[c] = false;
            raw_valid[c] = false;
            raw_src_base[c] = B;
            raw_dst_base[c] = sRaw;
        }
    }

    // Issue the asynchronous copies for one k tile into its stage buffers:
    // the quantized A panel, A's block scales/sums, and the raw weight words.
    auto load_async = [&](int kt, int stage) {
        const int k0 = kt * BK;
        const int nb0 = kt * 2;
        cp_async_cg_16B_pred(sA + stage * BM * LD + (a_dst_base - sA),
                             a_src_base + k0, a_ok);
        if (tid < BM * kKC) {
            const int at = stage * kASize + sc_dst_off;
            if (sc_ok) {
                cp_async_ca_4B(&sASc[at], asc_src_base + nb0);
                if constexpr (FMT == 1) {
                    cp_async_ca_4B(&sASum[at], asum_src_base + nb0);
                }
            } else {
                sASc[at] = 0.0f;
                if constexpr (FMT == 1) {
                    sASum[at] = 0;
                }
            }
        }
        const int aligned_off = (kt * kPairBytes) & ~15;
#pragma unroll
        for (int c = 0; c < kRawCopies; ++c) {
            if (raw_valid[c]) {
                cp_async_cg_16B_pred(raw_dst_base[c],
                                     raw_src_base[c] + aligned_off, raw_ok[c]);
            }
        }
        cp_async_commit_group();
    };

    // Decode a stage's raw weight words into the int8 B panel and its scale
    // tables, one 32-value block per thread.
    auto decode_stage = [&](int kt, int stage) {
        const int row = tid >> 1;
        const int kb = tid & 1;
        const int gn = n_tile + row;
        const int bt = kb * BN + row;
        if (gn >= N) {
            // Invalid panel rows are never stored, but zero the scales so no
            // stale NaN can reach a stored tile row.
            if constexpr (FMT == 1) {
                reinterpret_cast<float2*>(sBSc)[stage * kBSize + bt] =
                    make_float2(0.0f, 0.0f);
            } else {
                sBSc[stage * kBSize + bt] = 0.0f;
            }
            return;
        }
        const int woff = int((int64_t(kt) * kPairBytes & 15) >> 2);
        const uint32_t* const w = sRaw + row * kRawWords + woff;
        uint32_t p[4];
        uint32_t p2[4];
        uint16_t dbits = 0, mbits = 0;
        if constexpr (FMT == 0) {
            // Both halves read five words; the second half starts half a word
            // in, so its payload words are just the next aligned word.
            const uint32_t* const wb = w + kb * 4;
            const uint32_t u0 = wb[0], u1 = wb[1], u2 = wb[2];
            const uint32_t u3 = wb[3], u4 = wb[4];
            dbits = kb ? uint16_t(u0 >> 16) : uint16_t(u0 & 0xFFFFu);
            const uint32_t f0 = __funnelshift_r(u0, u1, 16);
            const uint32_t f1 = __funnelshift_r(u1, u2, 16);
            const uint32_t f2 = __funnelshift_r(u2, u3, 16);
            const uint32_t f3 = __funnelshift_r(u3, u4, 16);
            p[0] = kb ? u1 : f0;
            p[1] = kb ? u2 : f1;
            p[2] = kb ? u3 : f2;
            p[3] = kb ? u4 : f3;
        } else if constexpr (FMT == 1) {
            // Each Q4_1 block is 20 bytes = 5 aligned words, so both block
            // halves decode with the same sequence at a kb-dependent offset.
            const uint32_t* const wb = w + kb * 5;
            dbits = uint16_t(wb[0] & 0xFFFFu);
            mbits = uint16_t(wb[0] >> 16);
            p[0] = wb[1]; p[1] = wb[2]; p[2] = wb[3]; p[3] = wb[4];
        } else {
            if (kb == 0) {
                dbits = uint16_t(w[0] & 0xFFFFu);
                p[0] = __funnelshift_r(w[0], w[1], 16);
                p[1] = __funnelshift_r(w[1], w[2], 16);
                p[2] = __funnelshift_r(w[2], w[3], 16);
                p[3] = __funnelshift_r(w[3], w[4], 16);
                p2[0] = __funnelshift_r(w[4], w[5], 16);
                p2[1] = __funnelshift_r(w[5], w[6], 16);
                p2[2] = __funnelshift_r(w[6], w[7], 16);
                p2[3] = __funnelshift_r(w[7], w[8], 16);
            } else {
                dbits = uint16_t(w[8] >> 16);
                p[0] = w[9]; p[1] = w[10]; p[2] = w[11]; p[3] = w[12];
                p2[0] = w[13]; p2[1] = w[14]; p2[2] = w[15]; p2[3] = w[16];
            }
        }
        int8_t* const dst = sB + stage * BN * LD + row * LD + kb * 32;
        if constexpr (FMT == 2) {
            *reinterpret_cast<uint4*>(dst) = make_uint4(p[0], p[1], p[2], p[3]);
            *reinterpret_cast<uint4*>(dst + 16) = make_uint4(p2[0], p2[1], p2[2], p2[3]);
        } else {
            uint4 lo, hi;
            if constexpr (FMT == 0) {
                // Store signed (q - 8) bytes: the MMA result is then the true
                // dot product and needs no activation-sum correction.
                lo.x = __vsub4(p[0] & 0x0F0F0F0Fu, 0x08080808u);
                lo.y = __vsub4(p[1] & 0x0F0F0F0Fu, 0x08080808u);
                lo.z = __vsub4(p[2] & 0x0F0F0F0Fu, 0x08080808u);
                lo.w = __vsub4(p[3] & 0x0F0F0F0Fu, 0x08080808u);
                hi.x = __vsub4((p[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                hi.y = __vsub4((p[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                hi.z = __vsub4((p[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                hi.w = __vsub4((p[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
            } else {
                lo.x = p[0] & 0x0F0F0F0Fu;
                lo.y = p[1] & 0x0F0F0F0Fu;
                lo.z = p[2] & 0x0F0F0F0Fu;
                lo.w = p[3] & 0x0F0F0F0Fu;
                hi.x = (p[0] >> 4) & 0x0F0F0F0Fu;
                hi.y = (p[1] >> 4) & 0x0F0F0F0Fu;
                hi.z = (p[2] >> 4) & 0x0F0F0F0Fu;
                hi.w = (p[3] >> 4) & 0x0F0F0F0Fu;
            }
            *reinterpret_cast<uint4*>(dst) = lo;
            *reinterpret_cast<uint4*>(dst + 16) = hi;
        }
        if constexpr (FMT == 1) {
            const float sc = dbits != 0 ? __half2float(__ushort_as_half(dbits)) : 0.0f;
            const float mn = mbits != 0 ? __half2float(__ushort_as_half(mbits)) : 0.0f;
            reinterpret_cast<float2*>(sBSc)[stage * kBSize + bt] = make_float2(sc, mn);
        } else {
            sBSc[stage * kBSize + bt] =
                dbits != 0 ? __half2float(__ushort_as_half(dbits)) : 0.0f;
        }
    };

    float accf[MA][NA][4];
#pragma unroll
    for (int i = 0; i < MA; ++i)
#pragma unroll
        for (int j = 0; j < NA; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                accf[i][j][t] = 0.0f;
            }

    load_async(0, 0);
    cp_async_wait_group<0>();
    __syncthreads();
    decode_stage(0, 0);
    __syncthreads();

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt & 1;
        if (kt + 1 < k_tiles) {
            load_async(kt + 1, stage ^ 1);
        }
        const int8_t* const sAs = sA + stage * BM * LD;
        const int8_t* const sBs = sB + stage * BN * LD;
        const int a_row = lane % 16;
        const int a_koff = (lane / 16) * 16;
        const int b_row = lane % 8;
        const int b_koff = ((lane / 8) & 1) * 16;
        const uint32_t sAl = smem_addr_u32(sAs + (warp_m * WM + a_row) * LD + a_koff);
        const uint32_t sBl = smem_addr_u32(sBs + (warp_n * WN + b_row) * LD + b_koff);
#pragma unroll
        for (int ks = 0; ks < kKC; ++ks) {
            const int kc = ks * 32;
            uint32_t fa[MA][4];
            uint32_t fb[NA][2];
#pragma unroll
            for (int i = 0; i < MA; ++i) {
                ldmatrix_x4_at(&fa[i][0], &fa[i][1], &fa[i][2], &fa[i][3],
                               sAl + i * 16 * LD + kc);
            }
#pragma unroll
            for (int j = 0; j < NA; ++j) {
                ldmatrix_x2_at(&fb[j][0], &fb[j][1], sBl + j * 8 * LD + kc);
            }
            float ar[MA][2];
            float as[MA][2];
            const int atA = (stage * kKC + ks) * BM;
#pragma unroll
            for (int i = 0; i < MA; ++i) {
                const int p0 = warp_m * WM + i * 16 + cm * 2;
                const float2 v = *reinterpret_cast<const float2*>(&sASc[atA + p0]);
                ar[i][0] = v.x;
                ar[i][1] = v.y;
                if constexpr (FMT == 1) {
                    const int2 sv = *reinterpret_cast<const int2*>(&sASum[atA + p0]);
                    as[i][0] = static_cast<float>(sv.x);
                    as[i][1] = static_cast<float>(sv.y);
                }
            }
            float cw[NA][2];
            float mw[NA][2];
            const int atB = stage * kBSize + ks * BN;
#pragma unroll
            for (int j = 0; j < NA; ++j) {
                const int c0 = warp_n * WN + j * 8 + cn;
                if constexpr (FMT == 1) {
                    const float4 v = *reinterpret_cast<const float4*>(
                        &reinterpret_cast<const float2*>(sBSc)[atB + c0]);
                    cw[j][0] = v.x; cw[j][1] = v.z;
                    mw[j][0] = v.y; mw[j][1] = v.w;
                } else {
                    // Two adjacent columns' scales are contiguous and 8-byte
                    // aligned (c0 is even): one vector LDS instead of two.
                    const float2 sv = *reinterpret_cast<const float2*>(
                        &sBSc[atB + c0]);
                    cw[j][0] = sv.x;
                    cw[j][1] = sv.y;
                }
            }
#pragma unroll
            for (int i = 0; i < MA; ++i) {
#pragma unroll
                for (int j = 0; j < NA; ++j) {
                    int32_t raw[4] = {0, 0, 0, 0};
                    i8_mma<int8_t>(raw, fa[i], fb[j]);
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int rs = l >> 1;
                        const int cs = l & 1;
                        if constexpr (FMT == 0) {
                            accf[i][j][l] =
                                fmaf(float(raw[l]) * ar[i][rs], cw[j][cs], accf[i][j][l]);
                        } else if constexpr (FMT == 1) {
                            const float t = fmaf(float(raw[l]), cw[j][cs],
                                                 mw[j][cs] * as[i][rs]);
                            accf[i][j][l] = fmaf(t, ar[i][rs], accf[i][j][l]);
                        } else {
                            accf[i][j][l] =
                                fmaf(float(raw[l]), ar[i][rs] * cw[j][cs], accf[i][j][l]);
                        }
                    }
                }
            }
        }
        if (kt + 1 < k_tiles) {
            // Double-buffered sB: decode the next tile into the other stage.
            // The wait only covers this thread's copies; decode_stage reads the
            // raw weight tile across all threads, so a block barrier must
            // publish the completed async copies before it runs, and a second
            // one publishes the decoded panels for the next iteration.
            cp_async_wait_group<0>();
            __syncthreads();
            decode_stage(kt + 1, stage ^ 1);
            __syncthreads();
        }
    }

    __half* const C = static_cast<__half*>(gp.c);
    const __half* const bias = static_cast<const __half*>(gp.epi.bias);
    const __half* const resid = static_cast<const __half*>(gp.epi.residual);
#pragma unroll
    for (int i = 0; i < MA; ++i) {
#pragma unroll
        for (int j = 0; j < NA; ++j) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int gm = m_tile + warp_m * WM + i * 16 + cm + ((l >> 1) * 8);
                const int gn = n_tile + warp_n * WN + j * 8 + cn + (l & 1);
                if (gm >= M || gn >= N) {
                    continue;
                }
                float v = gp.epi.alpha * accf[i][j][l];
                if (bias != nullptr) {
                    v += __half2float(bias[gp.epi.bias_row ? gm : gn]);
                }
                const int64_t off = int64_t(gm) * gp.ldc + gn;
                if (gp.epi.beta != 0.0f) {
                    v += gp.epi.beta * __half2float(C[off]);
                }
                v = gemm_finish_epilogue(gp.epi.qdq, gp.epi.type, gp.epi.ep_alpha,
                                         gp.epi.ep_beta, gp.epi.min_clip, gp.epi.max_clip, v);
                if (resid != nullptr) {
                    v += __half2float(resid[int64_t(gm) * gp.epi.ldr + gn]);
                }
                C[off] = __float2half(v);
            }
        }
    }
}

template <class Elem>
bool q4_launch_prefill_i8(const Q4Call& call, cudaStream_t stream)
{
    const GemmParams& p = call.gemm;
    if (call.gemm.trans_a || !call.gemm.trans_b || p.batch != 1 || (p.k & 255) != 0 ||
        p.m <= 0 || p.n <= 0 || p.k <= 0 || (reinterpret_cast<uintptr_t>(p.c) & 1) != 0 ||
        (reinterpret_cast<uintptr_t>(p.a) & 15) != 0 || (p.lda & 7) != 0 ||
        call.b_row_blocks < (p.k + 31) / 32) {
        return false;
    }
    const int fmt = call.fmt;
    if (!is_block_packed_dtype(static_cast<DataType>(fmt))) {
        return false;
    }
    const int64_t M = p.m, N = p.n, K = p.k;
    const int64_t nb = K >> 5;
    const int64_t q_bytes = M * K;
    const int64_t sc_bytes = M * nb * int64_t(sizeof(float));
    const bool need_sum = fmt == int(DataType::q4_1);
    const int64_t sum_bytes = need_sum ? M * nb * int64_t(sizeof(int32_t)) : 0;
    const detail::GemmWorkspace ws =
        detail::gemm_workspace_alloc(q_bytes + sc_bytes + sum_bytes, stream);
    if (ws.ptr == nullptr) {
        return false;
    }
    char* base = static_cast<char*>(ws.ptr);
    int8_t* aq = reinterpret_cast<int8_t*>(base);
    float* asc = reinterpret_cast<float*>(base + q_bytes);
    int32_t* asum = need_sum
                        ? reinterpret_cast<int32_t*>(base + q_bytes + sc_bytes)
                        : nullptr;
    const Elem* A = static_cast<const Elem*>(p.a);
    const int64_t blocks = (M * nb + 255) / 256;
    if (need_sum) {
        q4_quantize_a_kernel<Elem, true><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            A, p.lda, M, K, aq, asc, asum);
    } else {
        q4_quantize_a_kernel<Elem, false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            A, p.lda, M, K, aq, asc, asum);
    }
    Q4PreParams pre;
    pre.g = p;
    pre.aq = aq;
    pre.asc = asc;
    pre.asum = asum;
    pre.b_row_blocks = call.b_row_blocks;
    constexpr int BM = 64, BN = 128;
    const unsigned num_m = static_cast<unsigned>((M + BM - 1) / BM);
    const unsigned num_n = static_cast<unsigned>((N + BN - 1) / BN);
    // Two B stages (int8 panel + scales/min) plus A, raw and A metadata.
    constexpr int kSmemBytes = 47104;
    if (fmt == int(DataType::q4_0)) {
        q4_prefill_i8_kernel<0><<<num_m * num_n, 256, 43008, stream>>>(pre);
    } else if (fmt == int(DataType::q4_1)) {
        q4_prefill_i8_kernel<1><<<num_m * num_n, 256, 43008, stream>>>(pre);
    } else {
        q4_prefill_i8_kernel<2><<<num_m * num_n, 256, kSmemBytes, stream>>>(pre);
    }
    detail::gemm_workspace_free(ws, stream);
    return cudaGetLastError() == cudaSuccess;
}

// ---- MMVQ-style direct decode ---------------------------------------------
//
// One CTA of 128 threads per output row, the row's blocks split between pairs
// of threads that read the packed payload straight from global memory (8 bytes
// per thread per block: two uint32 words built from aligned 16-bit loads for
// Q4_0, two aligned uint32 loads for Q4_1). No shared staging or decode pass:
// each thread masks/negates its nibbles into registers and feeds dp4a directly
// with the q8 activation block, then the four warps reduce in shared memory.
// Q4_0 stores signed (q-8) bytes via __vsub4, so no activation block sum is
// needed; Q4_1 keeps the d*q + m form and adds m*sum(q8) over its 16 values.
template <class Elem, int FMT>
__global__ __launch_bounds__(128) void q4_mmvq_direct_kernel(
    GemmParams p, int64_t b_row_blocks, const int8_t* __restrict__ qx,
    const float* __restrict__ dx, const int32_t* __restrict__ sx)
{
    constexpr int kBlockBytes = FMT == 0 ? 18 : 20;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int half = tid & 1;
    const int pair = tid >> 1;
    const int64_t col = int64_t(blockIdx.x);
    const int64_t nb = int64_t(p.k) >> 5;
    const uint8_t* const row =
        static_cast<const uint8_t*>(p.b) + col * b_row_blocks * kBlockBytes;
    const uint32_t* const qrow = reinterpret_cast<const uint32_t*>(qx);

    float tmp = 0.0f;
    for (int64_t b = pair; b < nb; b += 64) {
        const uint8_t* const blk = row + b * kBlockBytes;
        const uint32_t* const qw = qrow + b * 8;
        const uint32_t u0 = qw[2 * half];
        const uint32_t u1 = qw[2 * half + 1];
        const uint32_t u2 = qw[4 + 2 * half];
        const uint32_t u3 = qw[5 + 2 * half];
        constexpr uint32_t kMask = 0x0F0F0F0Fu;
        if constexpr (FMT == 0) {
            const uint8_t* const qs = blk + 2 + half * 8;
            const uint32_t v0 = uint32_t(*reinterpret_cast<const uint16_t*>(qs)) |
                                (uint32_t(*reinterpret_cast<const uint16_t*>(qs + 2)) << 16);
            const uint32_t v1 = uint32_t(*reinterpret_cast<const uint16_t*>(qs + 4)) |
                                (uint32_t(*reinterpret_cast<const uint16_t*>(qs + 6)) << 16);
            const uint16_t dbits = *reinterpret_cast<const uint16_t*>(blk);
            const int a0 = int(__vsub4(v0 & kMask, 0x08080808u));
            const int a1 = int(__vsub4(v1 & kMask, 0x08080808u));
            const int a2 = int(__vsub4((v0 >> 4) & kMask, 0x08080808u));
            const int a3 = int(__vsub4((v1 >> 4) & kMask, 0x08080808u));
            int32_t sumi = __dp4a(a0, int(u0), 0);
            sumi = __dp4a(a1, int(u1), sumi);
            sumi = __dp4a(a2, int(u2), sumi);
            sumi = __dp4a(a3, int(u3), sumi);
            const float dw = __half2float(__ushort_as_half(dbits));
            tmp += float(sumi) * (dw * dx[b]);
        } else {
            const uint8_t* const qs = blk + 4 + half * 8;
            const uint32_t v0 = *reinterpret_cast<const uint32_t*>(qs);
            const uint32_t v1 = *reinterpret_cast<const uint32_t*>(qs + 4);
            const uint32_t hdr = *reinterpret_cast<const uint32_t*>(blk);
            const uint16_t dbits = uint16_t(hdr);
            const uint16_t mbits = uint16_t(hdr >> 16);
            int32_t sumi = __dp4a(int(v0 & kMask), int(u0), 0);
            sumi = __dp4a(int(v1 & kMask), int(u1), sumi);
            sumi = __dp4a(int((v0 >> 4) & kMask), int(u2), sumi);
            sumi = __dp4a(int((v1 >> 4) & kMask), int(u3), sumi);
            int32_t sq = __dp4a(int(u0), 0x01010101, 0);
            sq = __dp4a(int(u1), 0x01010101, sq);
            sq = __dp4a(int(u2), 0x01010101, sq);
            sq = __dp4a(int(u3), 0x01010101, sq);
            const float dw = __half2float(__ushort_as_half(dbits));
            const float mw = __half2float(__ushort_as_half(mbits));
            const float da = dx[b];
            tmp += float(sumi) * (dw * da) + mw * da * float(sq);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmp += __shfl_down_sync(0xffffffffu, tmp, off);
    }
    __shared__ float warp_sum[4];
    if (lane == 0) {
        warp_sum[warp] = tmp;
    }
    __syncthreads();
    if (tid != 0) {
        return;
    }
    const float sum = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3];
    Elem* const C = static_cast<Elem*>(p.c);
    float v = p.epi.alpha * sum;
    if (p.epi.bias != nullptr) {
        const Elem* bias = static_cast<const Elem*>(p.epi.bias);
        v += q4w_half_to_float(bias[col]);
    }
    if (p.epi.beta != 0.0f) {
        v += p.epi.beta * q4w_half_to_float(C[col]);
    }
    v = gemm_finish_epilogue(p.epi.qdq, p.epi.type, p.epi.ep_alpha, p.epi.ep_beta,
                             p.epi.min_clip, p.epi.max_clip, v);
    if (p.epi.residual != nullptr) {
        const Elem* residual = static_cast<const Elem*>(p.epi.residual);
        v += q4w_half_to_float(residual[col]);
    }
    C[col] = q4w_from_float(Elem{}, v);
}

// ---- tile-staged Q4_0/Q4_1 decode ------------------------------------------
//
// `4 * RPW` output rows per 128-thread CTA (RPW = 1, 2 or 4). The weight tile
// is copied once into shared memory with 16-byte coalesced loads, the quantized
// activation row is copied transposed so the eight words of a block sit at
// conflict-free shared offsets, and then each warp computes RPW output rows.
// Per block, the activation words are loaded once and reused across the warp's
// rows; weight blocks are realigned in shared memory (Q4_0's 18-byte blocks
// with a funnel shift) and feed dp4a with 32-bit loads. The direct kernel reads
// each block with 16-bit loads strided by the block size, which saturates the
// L1/LSU pipe at about 42% of DRAM bandwidth; this route moves the traffic to
// vectorized global loads and reaches the memory pipe instead.
template <class Elem, int FMT, int RPW>
__global__ __launch_bounds__(128) void q4_mmvq_tile_kernel(
    GemmParams p, int64_t b_row_blocks, const int8_t* __restrict__ qx,
    const float* __restrict__ dx, const int32_t* __restrict__ sx)
{
    constexpr int kBlockBytes = FMT == 0 ? 18 : 20;
    constexpr int kRows = 4 * RPW;
    extern __shared__ __align__(16) unsigned char smem[];
    const int nb = int(p.k) >> 5;
    const int row_bytes = int(p.k) * kBlockBytes / 32;
    const int64_t row_stride = b_row_blocks * kBlockBytes;
    const int n = int(p.n);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col0 = int(blockIdx.x) * kRows;
    const uint8_t* const B = static_cast<const uint8_t*>(p.b);
    const uint32_t* const qw = reinterpret_cast<const uint32_t*>(qx);

    // Shared layout: staged weight tile (padded so the 5-word Q4_0 window on
    // the last block stays inside the buffer), transposed q8 words, scales
    // and activation sums.
    const size_t sW_bytes =
        (static_cast<size_t>(kRows) * static_cast<size_t>(row_bytes) + 16 + 15) &
        ~size_t(15);
    unsigned char* const sW = smem;
    uint32_t* const sQ = reinterpret_cast<uint32_t*>(smem + sW_bytes);
    float* const sD = reinterpret_cast<float*>(sQ + size_t(nb) * 8);
    int32_t* const sS = reinterpret_cast<int32_t*>(sD + nb);

    const int vectors_per_row = row_bytes >> 4;
    if (row_stride == row_bytes && col0 + kRows <= n) {
        const uint8_t* const src = B + int64_t(col0) * row_stride;
        const int total = kRows * vectors_per_row;
        for (int i = tid; i < total; i += 128) {
            cp_async_cg_16B_pred(sW + (size_t(i) << 4), src + (size_t(i) << 4), true);
        }
    } else {
        for (int r = 0; r < kRows; ++r) {
            if (col0 + r >= n) {
                break;
            }
            const uint8_t* const src = B + int64_t(col0 + r) * row_stride;
            uint8_t* const dst = sW + r * row_bytes;
            for (int v = tid; v < vectors_per_row; v += 128) {
                cp_async_cg_16B_pred(dst + (v << 4), src + (v << 4), true);
            }
        }
    }
    cp_async_commit_group();
    const int words = nb * 8;
    for (int i = tid; i < words; i += 128) {
        const int b = i >> 3;
        const int w = i & 7;
        sQ[w * nb + b] = qw[i];
    }
    for (int b = tid; b < nb; b += 128) {
        sD[b] = dx[b];
        sS[b] = sx[b];
    }
    cp_async_wait_group<0>();
    __syncthreads();

    float totals[RPW];
#pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
        totals[rr] = 0.0f;
    }
    constexpr uint32_t kMask = 0x0F0F0F0Fu;
    for (int b = lane; b < nb; b += 32) {
        uint32_t qa[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            qa[w] = sQ[w * nb + b];
        }
        const float da = sD[b];
        const int32_t sa = sS[b];
#pragma unroll
        for (int rr = 0; rr < RPW; ++rr) {
            const int r = warp + rr * 4;
            if (col0 + r >= n) {
                continue;
            }
            const int off = r * row_bytes + b * kBlockBytes;
            const uint8_t* const blk = sW + off;
            uint32_t p0, p1, p2, p3;
            float dw, mw = 0.0f;
            if constexpr (FMT == 0) {
                const uint16_t dbits = *reinterpret_cast<const uint16_t*>(blk);
                dw = __half2float(__ushort_as_half(dbits));
                const int a = (off + 2) & ~3;
                const uint32_t* const u =
                    reinterpret_cast<const uint32_t*>(sW + a);
                const int sh = (off & 2) == 0 ? 16 : 0;
                p0 = __funnelshift_r(u[0], u[1], sh);
                p1 = __funnelshift_r(u[1], u[2], sh);
                p2 = __funnelshift_r(u[2], u[3], sh);
                p3 = __funnelshift_r(u[3], u[4], sh);
            } else {
                const uint32_t hdr = *reinterpret_cast<const uint32_t*>(blk);
                dw = __half2float(__ushort_as_half(uint16_t(hdr)));
                mw = __half2float(__ushort_as_half(uint16_t(hdr >> 16)));
                const uint32_t* const u =
                    reinterpret_cast<const uint32_t*>(sW + off + 4);
                p0 = u[0]; p1 = u[1]; p2 = u[2]; p3 = u[3];
            }
            int32_t acc = 0;
            acc = __dp4a(int(p0 & kMask), int(qa[0]), acc);
            acc = __dp4a(int((p0 >> 4) & kMask), int(qa[4]), acc);
            acc = __dp4a(int(p1 & kMask), int(qa[1]), acc);
            acc = __dp4a(int((p1 >> 4) & kMask), int(qa[5]), acc);
            acc = __dp4a(int(p2 & kMask), int(qa[2]), acc);
            acc = __dp4a(int((p2 >> 4) & kMask), int(qa[6]), acc);
            acc = __dp4a(int(p3 & kMask), int(qa[3]), acc);
            acc = __dp4a(int((p3 >> 4) & kMask), int(qa[7]), acc);
            if constexpr (FMT == 0) {
                totals[rr] += dw * da * float(acc - 8 * sa);
            } else {
                totals[rr] += dw * da * float(acc) + mw * da * float(sa);
            }
        }
    }
    Elem* const C = static_cast<Elem*>(p.c);
#pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
        float total = totals[rr];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        const int col = col0 + warp + rr * 4;
        if (lane != 0 || col >= n) {
            continue;
        }
        float v = p.epi.alpha * total;
        if (p.epi.bias != nullptr) {
            const Elem* bias = static_cast<const Elem*>(p.epi.bias);
            v += q4w_half_to_float(bias[col]);
        }
        if (p.epi.beta != 0.0f) {
            v += p.epi.beta * q4w_half_to_float(C[col]);
        }
        v = gemm_finish_epilogue(p.epi.qdq, p.epi.type, p.epi.ep_alpha, p.epi.ep_beta,
                                 p.epi.min_clip, p.epi.max_clip, v);
        if (p.epi.residual != nullptr) {
            const Elem* residual = static_cast<const Elem*>(p.epi.residual);
            v += q4w_half_to_float(residual[col]);
        }
        C[col] = q4w_from_float(Elem{}, v);
    }
}

template <class Elem>
bool q4_launch_warp_row_dp4a(const Q4Call& call, cudaStream_t stream)
{
    const GemmParams& p = call.gemm;
    if (p.m != 1 || p.batch != 1 || (p.k & 31) != 0 || (p.lda & 31) != 0 ||
        (reinterpret_cast<uintptr_t>(p.a) & 15) != 0 ||
        call.b_row_blocks < (p.k + 31) / 32) {
        return false;
    }
    const int fmt = call.fmt;
    const int block_bytes = int(data_type_block_bytes(DataType(fmt)));
    const int64_t nb = p.k >> 5;
    const detail::GemmWorkspace ws = detail::gemm_workspace_alloc(nb * 40, stream);
    if (ws.ptr == nullptr) {
        return false;
    }
    const Q4XQ8 xq8 = q4_xq8_layout(ws.ptr, nb);
    const Elem* x = static_cast<const Elem*>(p.a);
    q4_quantize_x_kernel<Elem><<<unsigned((nb + 3) / 4), 128, 0, stream>>>(
        x, nb, xq8.q, xq8.d, xq8.sum);
    // The tile route pays for a barrier and stages the transposed activation
    // once per CTA, so it pulls ahead of the direct kernel only on the large
    // N, short K projection shapes (qkvz, fused gate/up, q); narrow N keeps
    // the direct kernel's higher block count.
    const int tile_arm = ::nnops::detail::cuda_q4_tile.load(std::memory_order_relaxed);
    if ((tile_arm == 0 || tile_arm == 2) &&
        (fmt == int(DataType::q4_0) || fmt == int(DataType::q4_1)) &&
        p.m == 1 && (p.k & 255) == 0 &&
        (tile_arm == 2 || (p.k <= 1024 && p.n >= 1024)) &&
        (reinterpret_cast<uintptr_t>(p.b) & 15) == 0 &&
        ((call.b_row_blocks * block_bytes) & 15) == 0) {
        const size_t row_bytes = size_t(p.k) * size_t(block_bytes) / 32;
        for (int rpw : {4, 2, 1}) {
            const size_t smem =
                ((size_t(4 * rpw) * row_bytes + 16 + 15) & ~size_t(15)) +
                size_t(nb) * 40;
            if (smem > 24 * 1024) {
                continue;
            }
            const unsigned rows = unsigned(4 * rpw);
            const dim3 tgrid(static_cast<unsigned>((p.n + rows - 1) / rows), 1u, 1u);
            if (fmt == int(DataType::q4_0)) {
                if (rpw == 4) {
                    q4_mmvq_tile_kernel<Elem, 0, 4><<<tgrid, 128, smem, stream>>>(
                        p, call.b_row_blocks, xq8.q, xq8.d, xq8.sum);
                } else if (rpw == 2) {
                    q4_mmvq_tile_kernel<Elem, 0, 2><<<tgrid, 128, smem, stream>>>(
                        p, call.b_row_blocks, xq8.q, xq8.d, xq8.sum);
                } else {
                    q4_mmvq_tile_kernel<Elem, 0, 1><<<tgrid, 128, smem, stream>>>(
                        p, call.b_row_blocks, xq8.q, xq8.d, xq8.sum);
                }
            } else {
                if (rpw == 4) {
                    q4_mmvq_tile_kernel<Elem, 1, 4><<<tgrid, 128, smem, stream>>>(
                        p, call.b_row_blocks, xq8.q, xq8.d, xq8.sum);
                } else if (rpw == 2) {
                    q4_mmvq_tile_kernel<Elem, 1, 2><<<tgrid, 128, smem, stream>>>(
                        p, call.b_row_blocks, xq8.q, xq8.d, xq8.sum);
                } else {
                    q4_mmvq_tile_kernel<Elem, 1, 1><<<tgrid, 128, smem, stream>>>(
                        p, call.b_row_blocks, xq8.q, xq8.d, xq8.sum);
                }
            }
            detail::gemm_workspace_free(ws, stream);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if ((fmt == int(DataType::q4_0) || fmt == int(DataType::q4_1)) &&
        (reinterpret_cast<uintptr_t>(p.b) & 3) == 0) {
        const dim3 dgrid(static_cast<unsigned>(p.n), 1u, 1u);
        if (fmt == int(DataType::q4_0)) {
            q4_mmvq_direct_kernel<Elem, 0><<<dgrid, 128, 0, stream>>>(
                p, call.b_row_blocks, xq8.q, xq8.d, xq8.sum);
        } else {
            q4_mmvq_direct_kernel<Elem, 1><<<dgrid, 128, 0, stream>>>(
                p, call.b_row_blocks, xq8.q, xq8.d, xq8.sum);
        }
        detail::gemm_workspace_free(ws, stream);
        return cudaGetLastError() == cudaSuccess;
    }
    constexpr int COLS = 2;
    const bool split_k = p.n <= 1024;
    const dim3 grid(split_k
                        ? static_cast<unsigned>((p.n + COLS - 1) / COLS)
                        : static_cast<unsigned>((p.n + 4 * COLS - 1) / (4 * COLS)),
                    1u);
    if (fmt == int(DataType::q4_0)) {
        if (split_k) {
            q4_warp_split_dp4a_kernel<Elem, 0, COLS><<<grid, 128, 0, stream>>>(
                p, call.b_row_blocks, block_bytes, xq8, nb);
        } else {
            q4_warp_row_dp4a_kernel<Elem, 0, COLS><<<grid, 128, 0, stream>>>(
                p, call.b_row_blocks, block_bytes, xq8, nb);
        }
    } else if (fmt == int(DataType::q4_1)) {
        if (split_k) {
            q4_warp_split_dp4a_kernel<Elem, 1, COLS><<<grid, 128, 0, stream>>>(
                p, call.b_row_blocks, block_bytes, xq8, nb);
        } else {
            q4_warp_row_dp4a_kernel<Elem, 1, COLS><<<grid, 128, 0, stream>>>(
                p, call.b_row_blocks, block_bytes, xq8, nb);
        }
    } else if (fmt == int(DataType::q8_0)) {
        if (split_k) {
            q4_warp_split_dp4a_kernel<Elem, 2, COLS><<<grid, 128, 0, stream>>>(
                p, call.b_row_blocks, block_bytes, xq8, nb);
        } else {
            q4_warp_row_dp4a_kernel<Elem, 2, COLS><<<grid, 128, 0, stream>>>(
                p, call.b_row_blocks, block_bytes, xq8, nb);
        }
    } else {
        detail::gemm_workspace_free(ws, stream);
        return false;
    }
    detail::gemm_workspace_free(ws, stream);
    return cudaGetLastError() == cudaSuccess;
}

template <class Elem>
bool q4_launch_warp_row(const Q4Call& call, cudaStream_t stream)
{
    const GemmParams& p = call.gemm;
    if (p.m != 1 || p.batch != 1 || (p.k & 31) != 0 || (p.lda & 31) != 0 ||
        (reinterpret_cast<uintptr_t>(p.a) & 15) != 0 ||
        call.b_row_blocks < (p.k + 31) / 32) {
        return false;
    }
    const int fmt = call.fmt;
    const int block_bytes = int(data_type_block_bytes(DataType(fmt)));
    const dim3 grid(static_cast<unsigned>((p.n + 3) / 4), 1u);
    if (fmt == int(DataType::q4_0)) {
        q4_warp_row_kernel<Elem, 0><<<grid, 128, 0, stream>>>(p, call.b_row_blocks, block_bytes);
    } else if (fmt == int(DataType::q4_1)) {
        q4_warp_row_kernel<Elem, 1><<<grid, 128, 0, stream>>>(p, call.b_row_blocks, block_bytes);
    } else if (fmt == int(DataType::q8_0)) {
        q4_warp_row_kernel<Elem, 2><<<grid, 128, 0, stream>>>(p, call.b_row_blocks, block_bytes);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

/// One row block of the narrow loop on either read: the staged block stream or
/// the per-column global read.
template <class Elem, int BM>
void q4_narrow_launch(const GemmParams& q, const Q4Call& call, int block_bytes, bool direct,
                      dim3 grid, cudaStream_t stream)
{
    if (direct) {
        q4_small_nt_direct_kernel<Elem, BM><<<grid, detail::kSmallNTCols, 0, stream>>>(
            q, call.b_row_blocks, call.fmt, block_bytes);
    } else {
        q4_small_nt_kernel<Elem, BM><<<grid, detail::kSmallNTCols, 0, stream>>>(
            q, call.b_row_blocks, call.fmt, block_bytes);
    }
}

/// The narrow-m GEMV: column-parallel, decode in registers, one f32 plane per
/// split and the dense reduce (which carries the whole epilogue).
template <class Elem> bool q4_launch_small_nt(const Q4Call& call, cudaStream_t stream)
{
    const GemmParams p = call.gemm;
    const int splits = detail::small_nt_splits(p);
    const int64_t bytes = int64_t(splits) * p.m * p.n * int64_t(sizeof(float));
    const detail::GemmWorkspace ws = detail::gemm_workspace_alloc(bytes, stream);
    if (ws.ptr == nullptr) {
        return false;
    }

    GemmParams q = p;
    q.k_splits = splits;
    q.partial = static_cast<float*>(ws.ptr);
    const int block_bytes = int(data_type_block_bytes(DataType(call.fmt)));
    const dim3 grid(static_cast<unsigned>((p.n + detail::kSmallNTCols - 1) / detail::kSmallNTCols),
                    1, static_cast<unsigned>(splits));
    // Which read of the block stream: `-1` automatic, 0 forces the staged read,
    // 1 the per-column one this kernel shipped with. Automatic takes the staged
    // read only for one-row calls (q8_0's 34-byte block costs nine loads a
    // column there, and one row against a vocab-sized weight is the call's whole
    // stream). Multi-row q8_0 calls take the direct arm: the staged kernel's
    // Q4Block spills past one row and ran 15x slower at M=8.
    int arm = ::nnops::detail::cuda_q4_narrow.load(std::memory_order_relaxed);
    if (arm < 0) {
        arm = ((p.m == 1 && DataType(call.fmt) == DataType::q8_0) ||
               (p.m == 1 && p.n >= 16384)) ? 0 : 1;
    }
    const bool direct = arm == 1;
    // The row block is the instantiation: a product with eight rows does not pay
    // for sixteen lanes' worth of accumulator chains.
    const int rows = p.m == 1 ? 1 : (p.m <= 4 ? 4 : (p.m <= 8 ? 8 : detail::kSmallMRows));
    if (rows == 1) {
        q4_narrow_launch<Elem, 1>(q, call, block_bytes, direct, grid, stream);
    } else if (rows == 4) {
        q4_narrow_launch<Elem, 4>(q, call, block_bytes, direct, grid, stream);
    } else if (rows == 8) {
        q4_narrow_launch<Elem, 8>(q, call, block_bytes, direct, grid, stream);
    } else {
        q4_narrow_launch<Elem, detail::kSmallMRows>(q, call, block_bytes, direct, grid, stream);
    }
    detail::launch_splitk_reduce<Elem>(q, stream);
    detail::gemm_workspace_free(ws, stream);
    return cuda_launch_status() == Status::ok;
}

/// The pose the column-parallel loop covers: a `Linear` weight, at most
/// sixteen rows, one batch element, and a k deep enough for the loop to have
/// something to cut. Everything else is the tile.
///
/// Where this *beats the dense f16 route* is narrower, and measured at
/// 4096x4096 (ms): 1 row 0.115 against 0.136, 2 rows 0.117 against 0.135, 4
/// rows 0.118 against 0.136, then 8 rows 0.186 against 0.144 and 16 rows 0.178
/// against 0.149 — past four rows the decode's four instructions a value
/// outweigh the bytes it saves. The loop still runs to sixteen because there it
/// beats the q4 tile it would otherwise fall back to (0.178 against 0.237): the
/// choice here is between the block weight's own two engines, not against f16.
/// At N = 32000 even one row is only parity (0.92 against 0.84), so the
/// hidden-size GEMM is where the win lives.
inline bool q4_narrow_applies(const Q4Call& call)
{
    return !call.gemm.trans_a && call.gemm.trans_b && call.gemm.m >= 1 &&
           call.gemm.m <= detail::kSmallMRows && call.gemm.batch == 1 &&
           call.gemm.k >= 1024 && call.gemm.n >= 1;
}

/// One grouped tile launch for the block weight.
template <class S>
bool q4_launch_grouped(const F16Params& q, const Q4Call& call, const GemmGroupEntry* group,
                       int experts, const int32_t* off, int32_t* mt_off, int arm,
                       cudaStream_t stream)
{
    const dim3 grid(unsigned((q.m + S::BM - 1) / S::BM + experts),
                    unsigned((q.n + S::BN - 1) / S::BN), unsigned(q.split_k));
    if (grid.y > 65535 || grid.z > 65535 || !q4_grouped_prepare<S, __half, true>()) {
        return false;
    }
    moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, S::BM);
    q4_gemm_grouped_kernel<S, __half, true>
        <<<grid, S::threads, S::kSmemBytes, stream>>>(q, group, call.b_row_blocks, call.fmt, arm,
                                                      mt_off, experts);
    return cuda_launch_status() == Status::ok;
}

} // namespace

bool q4_grouped_call(const Q4Call& call_in, const GemmGroupEntry* group, int experts,
                     const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    if (group == nullptr || off == nullptr || mt_off == nullptr || experts <= 0 ||
        call_in.gemm.m <= 0 || call_in.gemm.n <= 0 || call_in.gemm.k <= 0 ||
        call_in.gemm.trans_a || !call_in.gemm.trans_b || call_in.gemm.bf16) {
        return false;
    }
    if (!is_block_packed_dtype(static_cast<DataType>(call_in.fmt))) {
        return false;
    }
    F16Params q = f16_params_from(call_in.gemm);
    q.epi.act_lut = q.epi.type == EpilogueActivateType::GeluExact ? gelu_phi_lut() : nullptr;
    q.split_k = call_in.gemm.k_splits > 0 ? call_in.gemm.k_splits : 1;
    const int arm = ::nnops::detail::cuda_q4_fill.load(std::memory_order_relaxed);

    // A thin average route count takes the 32x64 row, as on the dense f16
    // route: half the m waste and a fifth resident CTA.
    if (call_in.gemm.m <= 16 * experts &&
        q4_launch_grouped<TileThin>(q, call_in, group, experts, off, mt_off, arm, stream)) {
        return true;
    }
    return q4_launch_grouped<Q4Tile>(q, call_in, group, experts, off, mt_off, arm, stream);
}

bool q4_dense_call(const Q4Call& call_in, cudaStream_t stream)
{
    if (call_in.gemm.m <= 0 || call_in.gemm.n <= 0 || call_in.gemm.k <= 0) {
        return false;
    }
    if (!is_block_packed_dtype(static_cast<DataType>(call_in.fmt))) {
        return false;
    }

    // Only A rides cp.async: the weight's block stream is read with plain loads
    // at the block's own alignment, so it imposes no vector bound.
    Q4Call call = call_in;
    call.gemm.vec = ((reinterpret_cast<uintptr_t>(call.gemm.a) % 16) == 0 &&
                     (reinterpret_cast<uintptr_t>(call.gemm.c) % 16) == 0 &&
                     (call.gemm.lda % 8) == 0)
                        ? 1
                        : 0;

    if (!call.gemm.bf16 && call.gemm.m > 16 && q4_launch_prefill_i8<__half>(call, stream)) {
        return true;
    }

    // A single row takes the warp-row GEMV before the narrow-m gate: its
    // tile-staged and direct routes cover short K as well as long K.
    if (call.gemm.m == 1) {
        if (call.gemm.bf16 ? q4_launch_warp_row_dp4a<__nv_bfloat16>(call, stream)
                           : q4_launch_warp_row_dp4a<__half>(call, stream)) {
            return true;
        }
    }

    if (q4_narrow_applies(call)) {
        if (call.gemm.m == 1) {
            if (call.gemm.bf16 ? q4_launch_warp_row<__nv_bfloat16>(call, stream)
                               : q4_launch_warp_row<__half>(call, stream)) {
                return true;
            }
        }
        if (call.gemm.bf16 ? q4_launch_small_nt<__nv_bfloat16>(call, stream)
                           : q4_launch_small_nt<__half>(call, stream)) {
            return true;
        }
        // A split plane that could not be had falls back to the tile, which
        // needs no workspace.
    }

    return call.gemm.bf16 ? q4_dispatch<__nv_bfloat16>(call, stream)
                          : q4_dispatch<__half>(call, stream);
}

} // namespace nnops::backend::cuda
