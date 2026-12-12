/// @file matmul_q4_kernel.cuh
/// @brief The w4a16 GEMM: a 16-bit activation against a llama.cpp block-packed
///        weight (Q4_0, Q4_1 or Q8_0), decoded into the B panel as it is filled.
///
/// The tile, the A fill, the mainloop and the write-back are the 16-bit GEMM's
/// (matmul_f16.cuh / matmul_f16_kernel.cuh); this file supplies the one piece
/// they do not have — a panel fill that reads a block stream. That is the whole
/// design: the weight never becomes a dense buffer, and the decode replaces the
/// B copy, so the weight stream is 20 bytes per 32 values (Q4_1) against 64 for
/// a dense f16 one.
///
/// The decode is bit-for-bit q4.hpp's: `d·(q−8)` for Q4_0, `d·q + m` for Q4_1,
/// `d·q` for Q8_0, with `d`/`m` read as fp16 and the arithmetic in f32 before
/// one narrowing to the panel's element type. Each block covers 32 k values, so
/// with a 32-deep k tile one stage is exactly one block per B row, and every
/// row's blocks are at the same k index — the block fetch is a plain strided
/// walk, no comparison against the block grid per k step.
///
/// The k-major pose (`[N, K]`, Linear's weight and MatMul's transposed B) has
/// four lanes sharing one block: the eight values a thread writes are inside
/// one 32-value block, and so are the three neighbouring lanes' vectors, so the
/// four split its payload between them — two words a lane, the header by one
/// shuffle — instead of each reading all of it. Read per vector, a block cost
/// nine scattered loads a vector, thirty-six a block, and the fill was the whole
/// distance to a dense f16 weight (1.21 ms against 0.69 at 512x4096x4096). The
/// shared read measures 1.24-1.47x on the prefill shapes and puts the route at
/// 0.76 against that 0.69 at 512, 0.23 against 0.22 at 128. The n-major pose
/// (`[K, N]`) still decodes a block a vector.
///
/// What is left is the decode itself — four ALU instructions a value, which the
/// tensor cores never see because the operands are 16-bit — and the m blocks
/// that repeat it. Turning that into time beyond a dense 16-bit weight needs the
/// int8 MMA the decode is built for (sm_86 measures 126 TOPS against f16's 30
/// with a per-block dequant, i.e. a ceiling twice the dense tile's), and that is
/// a different engine, not a cheaper fill.

#pragma once

#include "moe_plan.cuh"

#include "matmul_f16_kernel.cuh"
#include "matmul_narrow.cuh"
#include "matmul_q4_host.hpp"

#include "nnops/core/data_type.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace nnops::backend::cuda {

/// The production row of the dense menu (32x32 warp tiles, four blocks an SM,
/// eight-CTA raster strips). The decode is issued between the panel copies, so
/// the tile that fills the machine is still the right one.
using Q4Tile = TileRaster;

/// The eight values at `j0` (a multiple of 8, and inside one 32-value block) of
/// a llama.cpp block. Values at `t >= n` are zero, which is how a row whose k
/// ends inside a block fills its tail.
__device__ __forceinline__ void q4_decode8_f(const uint8_t* blk, int j0, int n, DataType fmt,
                                             float* v)
{
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));

    if (fmt == DataType::q8_0) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = t < n ? d * static_cast<float>(qs[j0 + t]) : 0.0f;
        }
        return;
    }

    // The 16 nibble bytes pack value j in byte j's low nibble for j < 16 and
    // byte j − 16's high nibble past that, so one 8-value chunk is the low or
    // the high nibbles of the same eight bytes.
    const bool with_min = fmt == DataType::q4_1;
    const float m = with_min ?
                        __half2float(__ushort_as_half(
                            *reinterpret_cast<const uint16_t*>(blk + 2))) :
                        0.0f;
    const uint8_t* src = blk + (with_min ? 4 : 2) + ((j0 & 8) ? 8 : 0);
    const int shift = (j0 & 16) ? 4 : 0;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int q = (src[t] >> shift) & 0x0F;
        v[t] = t < n ? static_cast<float>(with_min ? d * static_cast<float>(q) + m :
                                                      d * static_cast<float>(q - 8)) :
                       0.0f;
    }
}

/// The same eight values as the panel's packed 16-bit vector.
template <class Elem>
__device__ __forceinline__ uint4 q4_decode8(const uint8_t* blk, int j0, int n, DataType fmt)
{
    float v[8];
    q4_decode8_f(blk, j0, n, fmt, v);
    return make_uint4(gemm_pack2<Elem>(v[0], v[1]), gemm_pack2<Elem>(v[2], v[3]),
                      gemm_pack2<Elem>(v[4], v[5]), gemm_pack2<Elem>(v[6], v[7]));
}

/// The same eight values from a block's words already in registers: `hdr` is
/// the header (d, with q4_1's m in the high half), `a`/`b` the payload pair the
/// vector reads, `shift` the nibble half. This is what lets four lanes of one
/// block read it between them instead of each reading all of it.
template <class Elem>
__device__ __forceinline__ uint4 q4_words8(uint32_t hdr, uint32_t a, uint32_t b, int shift,
                                           int n, DataType fmt)
{
    const float d = __half2float(__ushort_as_half(uint16_t(hdr)));
    float v[8];
    if (fmt == DataType::q8_0) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            v[t] = t < n ? d * static_cast<float>(int8_t(a >> (8 * t))) : 0.0f;
            v[t + 4] = t < n ? d * static_cast<float>(int8_t(b >> (8 * t))) : 0.0f;
        }
    } else {
        const float m = fmt == DataType::q4_1 ?
                            __half2float(__ushort_as_half(uint16_t(hdr >> 16))) :
                            -8.0f * d;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            v[t] = t < n ? d * static_cast<float>((a >> (8 * t + shift)) & 0x0F) + m : 0.0f;
            v[t + 4] = t < n ? d * static_cast<float>((b >> (8 * t + shift)) & 0x0F) + m : 0.0f;
        }
    }
    return make_uint4(gemm_pack2<Elem>(v[0], v[1]), gemm_pack2<Elem>(v[2], v[3]),
                      gemm_pack2<Elem>(v[4], v[5]), gemm_pack2<Elem>(v[6], v[7]));
}

/// One llama.cpp block read as words: the payload plus `d` and the offset the
/// decode adds (`q4_1`'s minimum, or −8·d so the nibble bias folds into the
/// same FMA, or zero for Q8_0).
///
/// This is the narrow-m loop's form, where one thread owns a whole block and
/// pays for it once: thirty-two values out of five loads for Q4_1. Reading the
/// payload a byte at a time there cost one load instruction per value, and each
/// of those is thirty-two scattered sector requests in a warp — the first
/// version ran 8x slower than the dense loop for exactly that reason.
struct Q4Block {
    uint32_t w[8]; ///< Q4: four 4-byte payload words; Q8_0: eight
    float d = 0.0f;
    float m = 0.0f;
};

/// The payload starts two bytes into a Q4_0/Q8_0 block (odd 4-byte alignment
/// for half the blocks), so those read 16-bit words. A Q4_1 block is a multiple
/// of four bytes and its nibbles start on one, so it reads 32-bit words.
__device__ __forceinline__ void q4_load_block(const uint8_t* blk, DataType fmt, Q4Block& q)
{
    if (fmt == DataType::q4_1) {
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(blk);
        q.d = __half2float(__ushort_as_half(uint16_t(dm)));
        q.m = __half2float(__ushort_as_half(uint16_t(dm >> 16)));
        q.w[0] = *reinterpret_cast<const uint32_t*>(blk + 4);
        q.w[1] = *reinterpret_cast<const uint32_t*>(blk + 8);
        q.w[2] = *reinterpret_cast<const uint32_t*>(blk + 12);
        q.w[3] = *reinterpret_cast<const uint32_t*>(blk + 16);
        return;
    }
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    q.d = d;
    q.m = fmt == DataType::q4_0 ? -8.0f * d : 0.0f;
    const uint8_t* p = blk + 2;
    const int words = fmt == DataType::q4_0 ? 4 : 8;
    for (int i = 0; i < words; ++i) {
        q.w[i] = uint32_t(*reinterpret_cast<const uint16_t*>(p + 4 * i)) |
                 (uint32_t(*reinterpret_cast<const uint16_t*>(p + 4 * i + 2)) << 16);
    }
}

/// The eight values at `j0` (a multiple of 8) of a loaded block.
__device__ __forceinline__ void q4_block8(const Q4Block& q, int j0, DataType fmt, float* v)
{
    if (fmt == DataType::q8_0) {
        const uint32_t a = q.w[j0 >> 2];
        const uint32_t b = q.w[(j0 >> 2) + 1];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            v[t] = q.d * static_cast<float>(int8_t(a >> (8 * t)));
            v[t + 4] = q.d * static_cast<float>(int8_t(b >> (8 * t)));
        }
        return;
    }
    // Value j is byte j's low nibble for j < 16 and byte j − 16's high nibble
    // past that, so one 8-value chunk is two payload words at one shift.
    const int wb = (j0 & 8) ? 2 : 0;
    const int sh = (j0 & 16) ? 4 : 0;
    const uint32_t a = q.w[wb];
    const uint32_t b = q.w[wb + 1];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        v[t] = q.d * static_cast<float>((a >> (8 * t + sh)) & 0x0F) + q.m;
        v[t + 4] = q.d * static_cast<float>((b >> (8 * t + sh)) & 0x0F) + q.m;
    }
}

/// One value at index `j` of a block — the n-major fill's unit, where the eight
/// values of one vector come from eight different blocks.
__device__ __forceinline__ float q4_decode1(const uint8_t* blk, int j, DataType fmt)
{
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    if (fmt == DataType::q8_0) {
        return d * static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[j]);
    }
    const bool with_min = fmt == DataType::q4_1;
    const float m = with_min ?
                        __half2float(__ushort_as_half(
                            *reinterpret_cast<const uint16_t*>(blk + 2))) :
                        0.0f;
    const uint8_t byte = blk[(with_min ? 4 : 2) + (j & 15)];
    const int q = (byte >> (j >= 16 ? 4 : 0)) & 0x0F;
    return with_min ? d * static_cast<float>(q) + m : d * static_cast<float>(q - 8);
}

/// The w4a16 tile: the 16-bit tile with the B panel decoded from blocks.
/// `blk_m_in` / `blk_n_in` name the tile explicitly for a grouped launch (see
/// the f16 body).
template <class S, class Elem, bool TransA, bool TransB>
__device__ __forceinline__ void q4_gemm_body(F16Params p, int64_t b_row_blocks, int fmt_i,
                                             int fill_arm, int blk_m_in = -1, int blk_n_in = -1)
{
    constexpr int BM = S::BM, BN = S::BN, BK = S::BK, ST = S::stages;
    constexpr int MA = S::MA, NA = S::NA;
    const DataType fmt = static_cast<DataType>(fmt_i);
    const int block_bytes = int(data_type_block_bytes(fmt));

    extern __shared__ __align__(16) unsigned char q4_smem_raw[];
    Elem* const smem = reinterpret_cast<Elem*>(q4_smem_raw);
    Elem* const sAbase = smem;
    Elem* const sBbase = smem + ST * S::kAMax;

    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;
    // The same strip rasterization the dense kernel runs: the CTAs of one strip
    // walk n before m, so the strip's B blocks are the ones still in the cache.
    int blk_m = (blk_m_in >= 0) ? blk_m_in : int(blockIdx.x);
    int blk_n = (blk_n_in >= 0) ? blk_n_in : int(blockIdx.y);
    if constexpr (S::Raster > 0) {
        if (blk_m_in < 0 && blk_n_in < 0) {
            const int bm = int(gridDim.x), bn = int(gridDim.y);
            const int gsize = S::Raster * bn;
            const int full = bm / S::Raster;
            const int bid = blk_n * bm + blk_m;
            if (bid < full * gsize) {
                const int gid = bid / gsize;
                const int idx = bid - gid * gsize;
                blk_m = gid * S::Raster + idx % S::Raster;
                blk_n = idx / S::Raster;
            } else {
                const int rem = bm - full * S::Raster;
                const int idx = bid - full * gsize;
                blk_m = full * S::Raster + idx % rem;
                blk_n = idx / rem;
            }
        }
    }
    const int m_tile = blk_m * BM;
    const int n_tile = blk_n * BN;
    const int M = int(p.m), N = int(p.n), K = int(p.k);
    // A grouped launch's m grid is the route count's upper bound; a tile that
    // starts past this expert's rows owns nothing.
    if (m_tile >= M) {
        return;
    }
    const int k_tiles = (K + BK - 1) / BK;
    const int bsz = int(p.batch > 0 ? p.batch : 1);
    const int splits = int(gridDim.z) / bsz;
    const int batch = int(blockIdx.z) / splits;
    const int split = int(blockIdx.z) - batch * splits;
    const int kt_begin = int(int64_t(k_tiles) * split / splits);
    const int kt_end = int(int64_t(k_tiles) * (split + 1) / splits);
    if (kt_begin >= kt_end) {
        return;
    }

    const Elem* const A =
        static_cast<const Elem*>(p.a) + dense_batch_offset(p.bsize, p.a_bstr, p.batch_rank, batch);
    // B is a block stream: the batch strides were resolved in blocks, so the
    // slice offset scales by the block size before it is a byte address.
    const uint8_t* const Bb = static_cast<const uint8_t*>(p.b) +
                              dense_batch_offset(p.bsize, p.b_bstr, p.batch_rank, batch) *
                                  block_bytes;
    Elem* const C =
        static_cast<Elem*>(p.c) + dense_batch_offset(p.bsize, p.c_bstr, p.batch_rank, batch);
    const GemmEpilogue epi =
        gemm_epilogue_for_batch<Elem>(p.epi, p.bsize, p.r_bstr, p.batch_rank, batch);

    constexpr int kVecPerRow = S::kVecPerRow;
    constexpr int kRowsPerPass = S::kRowsPerPass;
    const int vrow = tid / kVecPerRow;
    const int vcol = (tid % kVecPerRow) * 8;
    constexpr int kMVecPerRow = BM / 8;
    constexpr int mRowStep = S::threads / kMVecPerRow;
    const int mCol = (tid % kMVecPerRow) * 8;
    const int mRow0 = tid / kMVecPerRow;
    constexpr int kNVec = BN / 8;

    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        Elem* const sA = sAbase + stage * S::kAMax;
        Elem* const sB = sBbase + stage * S::kBMax;
        const bool kFull = k0 + BK <= K;
        const bool aFull = kFull && m_tile + BM <= M;

        if constexpr (!TransA) {
            if (aFull && p.vec) {
#pragma unroll
                for (int r = 0; r < BM / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    cp_async_ca_16B(&sA[f16_swz<S>(row, vcol)],
                                    A + int64_t(m_tile + row) * p.lda + k0 + vcol);
                }
            } else {
#pragma unroll
                for (int r = 0; r < BM / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    const int am = m_tile + row;
                    if (p.vec && am < M && k0 + vcol + 8 <= K) {
                        cp_async_ca_16B(&sA[f16_swz<S>(row, vcol)],
                                        A + int64_t(am) * p.lda + k0 + vcol);
                    } else {
                        for (int t = 0; t < 8; ++t) {
                            sA[f16_swz<S>(row, vcol + t)] =
                                (am < M && k0 + vcol + t < K) ?
                                    A[int64_t(am) * p.lda + k0 + vcol + t] :
                                    gemm_zero<Elem>();
                        }
                    }
                }
            }
        } else {
            for (int kr = mRow0; kr < BK; kr += mRowStep) {
                const int kk = k0 + kr;
                const int gm = m_tile + mCol;
                if (p.vec && (aFull || (kk < K && gm + 8 <= M))) {
                    cp_async_ca_16B(&sA[f16_swz_t<S>(kr, mCol)], A + int64_t(kk) * p.lda + gm);
                } else {
                    for (int t = 0; t < 8; ++t) {
                        sA[f16_swz_t<S>(kr, mCol + t)] = (kk < K && gm + t < M) ?
                                                             A[int64_t(kk) * p.lda + gm + t] :
                                                             gemm_zero<Elem>();
                    }
                }
            }
        }

        if constexpr (TransB) {
            if (fill_arm == 1) {
#pragma unroll
                for (int r = 0; r < BN / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    const int an = n_tile + row;
                    const int kk = k0 + vcol;
                    uint4 raw = make_uint4(0, 0, 0, 0);
                    if (an < N && kk < K) {
                        const int rem = K - kk;
                        raw = q4_decode8<Elem>(
                            Bb + (int64_t(an) * b_row_blocks + (kk >> 5)) * block_bytes, vcol,
                            rem < 8 ? rem : 8, fmt);
                    }
                    *reinterpret_cast<uint4*>(&sB[f16_swz<S>(row, vcol)]) = raw;
                }
            } else {
                // `[n][k]`: one thread owns eight consecutive k of one row, and
                // with a 32-deep k tile those eight are always inside one block --
                // the same block as the three neighbouring lanes' vectors. So the
                // four lanes of a block split its payload between them (two words
                // a lane, and for q8_0 that is exactly its own pair) and the header
                // arrives in one shuffle. Decoded per lane instead, a block cost
                // nine scattered loads a vector, thirty-six a block.
                static_assert(BK == 32 && kVecPerRow == 4, "the four-lane block group");
                const int sub = lane & 3;                 ///< the lane's vector in the block
                const bool q8 = fmt == DataType::q8_0;
                const int payload = block_bytes - (q8 ? 32 : 16);
                const int wpair = q8 ? sub : (sub & 1);
                const int shift = q8 ? 0 : ((sub >> 1) * 4);
                const int ksrc = lane & ~3;
    #pragma unroll
                for (int r = 0; r < BN / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    const int an = n_tile + row;
                    const int kk = k0 + vcol;
                    uint32_t a = 0, b = 0, hdr = 0;
                    if (an < N && kk < K) {
                        const uint8_t* blk =
                            Bb + (int64_t(an) * b_row_blocks + (kk >> 5)) * block_bytes;
                        const uint8_t* wp = blk + payload + 8 * wpair;
                        if (fmt == DataType::q4_1) {
                            a = *reinterpret_cast<const uint32_t*>(wp);
                            b = *reinterpret_cast<const uint32_t*>(wp + 4);
                        } else { // the payload starts two bytes into a q4_0/q8_0 block
                            a = uint32_t(*reinterpret_cast<const uint16_t*>(wp)) |
                                (uint32_t(*reinterpret_cast<const uint16_t*>(wp + 2)) << 16);
                            b = uint32_t(*reinterpret_cast<const uint16_t*>(wp + 4)) |
                                (uint32_t(*reinterpret_cast<const uint16_t*>(wp + 6)) << 16);
                        }
                        if (sub == 0) {
                            hdr = fmt == DataType::q4_1 ?
                                      *reinterpret_cast<const uint32_t*>(blk) :
                                      uint32_t(*reinterpret_cast<const uint16_t*>(blk));
                        }
                    }
                    hdr = __shfl_sync(0xffffffffu, hdr, ksrc);
                    const int rem = K - kk;
                    const int n = rem <= 0 ? 0 : (rem < 8 ? rem : 8);
                    *reinterpret_cast<uint4*>(&sB[f16_swz<S>(row, vcol)]) =
                        q4_words8<Elem>(hdr, a, b, shift, n, fmt);
                }
                }
        } else {
            // `[k][n]`: a vector is eight consecutive n of one k row, so its
            // eight values are eight consecutive quants of the block that row
            // owns at that n — the same one-header decode as the k-major pose,
            // with the row and the block role swapped.
            for (int i = tid; i < BK * kNVec; i += S::threads) {
                const int kr = i / kNVec;
                const int nv = i - kr * kNVec;
                const int kk = k0 + kr;
                const int nn = n_tile + nv * 8;
                uint4 raw = make_uint4(0, 0, 0, 0);
                if (kk < K && nn < N) {
                    const uint8_t* blk =
                        Bb + (int64_t(kk) * b_row_blocks + (nn >> 5)) * block_bytes;
                    const int j0 = nn & 31;
                    if (nn + 8 <= N) {
                        raw = q4_decode8<Elem>(blk, j0, 8, fmt);
                    } else {
                        float v[8];
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            v[t] = nn + t < N ? q4_decode1(blk, j0 + t, fmt) : 0.0f;
                        }
                        raw = make_uint4(gemm_pack2<Elem>(v[0], v[1]),
                                         gemm_pack2<Elem>(v[2], v[3]),
                                         gemm_pack2<Elem>(v[4], v[5]),
                                         gemm_pack2<Elem>(v[6], v[7]));
                    }
                }
                *reinterpret_cast<uint4*>(&sB[f16_swz_n<S>(kr, nv * 8)]) = raw;
            }
        }
        cp_async_commit_group();
    };

    float acc[MA][NA][4];
#pragma unroll
    for (int i = 0; i < MA; ++i)
#pragma unroll
        for (int j = 0; j < NA; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[i][j][t] = 0.0f;
            }

#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(kt_begin + t, (kt_begin + t) % ST);
    }
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int stage = kt % ST;
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        fill(kt + ST - 1, (kt + ST - 1) % ST);
        f16_gemm_tile<S, Elem, TransA, TransB>(sAbase + stage * S::kAMax,
                                               sBbase + stage * S::kBMax, warp_m, warp_n, lane,
                                               acc);
    }

    // The shared writeback runs its epilogue in f32 whatever the accumulator
    // width; this route accumulates in f32, so it hands the sum over as is, and
    // keeps the runtime-tag dispatch (one instantiation, not twelve).
    f16_gemm_writeback<S, Elem, F16AccF32<S>, EpilogueTag::Generic>(
        p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, F16AccF32<S>{acc});
}

template <class S, class Elem, bool TransA, bool TransB>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void q4_gemm_kernel(F16Params p, int64_t b_row_blocks, int fmt_i, int fill_arm)
{
    q4_gemm_body<S, Elem, TransA, TransB>(p, b_row_blocks, fmt_i, fill_arm);
}

/// One launch for a whole MoE stage over block-packed experts: `blockIdx.x` is a
/// flat (expert, m tile) index and `blockIdx.y` the n tile (see
/// f16_gemm_grouped_kernel).
template <class S, class Elem, bool TransB>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void q4_gemm_grouped_kernel(F16Params p, const GemmGroupEntry* group, int64_t b_row_blocks,
                            int fmt_i, int fill_arm, const int32_t* mt_off, int experts)
{
    const int idx = int(blockIdx.x);
    if (idx >= mt_off[experts]) {
        return;
    }
    const int e = moe_mtile_expert(mt_off, experts, idx);
    const int mt = idx - mt_off[e];
    const GemmGroupEntry g = group[e];
    if (mt * S::BM >= g.m) {
        return;
    }
    p.a = g.a;
    p.b = g.b;
    p.c = g.c;
    p.partial = static_cast<float*>(g.partial);
    p.m = g.m;
    p.epi.bias = g.bias;
    q4_gemm_body<S, Elem, false, TransB>(p, b_row_blocks, fmt_i, fill_arm, mt,
                                         int(blockIdx.y));
}

template <class S, class Elem, bool TransB> bool q4_grouped_prepare()
{
    static const bool ok = [] {
        return cudaFuncSetAttribute(
                   reinterpret_cast<const void*>(&q4_gemm_grouped_kernel<S, Elem, TransB>),
                   cudaFuncAttributeMaxDynamicSharedMemorySize, S::kSmemBytes) == cudaSuccess;
    }();
    return ok;
}

/// The narrow-m GEMV for a block weight: at most sixteen rows, one thread per
/// column, the weight staged through shared memory as a block stream.
///
/// The tile above computes a 64-row mma for a product that has one to sixteen
/// rows, and at these shapes the dense engine leaves the tile entirely — its
/// `small_nt` loop is the one to beat. That loop stages B through shared memory,
/// and so does this one, for the same reason: a thread that reads its own
/// column's blocks reads four bytes at a stride of the whole row from its warp's
/// other lanes, so a warp's load is thirty-two requests of a thirty-second of a
/// line. Read that way the route measured 94 GB/s — the whole M=1 row on a
/// 32000-column weight was that read — against 560 GB/s when the lanes of a warp
/// cover one column's run instead. So the block stream is copied in coalesced
/// and decoded from shared memory.
///
/// A chunk is four llama.cpp blocks (128 k) of a column, held as raw bytes — 18,
/// 20 or 34 a block — not as decoded values: the 16-bit panel the dense loop
/// stages would be 64 bytes a block. Four blocks of an even byte count start on
/// a four-byte boundary, which is what lets the copy run as words; a partial
/// chunk (the k tail) keeps its two-byte remainder.
///
/// The decode then reads the header and payload of its own column's blocks from
/// shared memory, one live block at a time. The earlier version of this kernel
/// read them from global memory into a `Q4Block` array indexed by the chunk's
/// block count, which is a runtime index — the compiler put every block in
/// local memory, a store and a load through L1 per block.
///
/// A stays k-major in shared memory and broadcasts, as it does in the dense
/// loop: every thread reads the same `float4`s, and `m` innermost makes the
/// stage's stores land on consecutive banks.
///
/// Against the dense route this wins to four rows and loses from eight (see
/// `q4_narrow_applies`): one weighted value costs four instructions to decode
/// and one per row to multiply, so the route pays only while a column's weight
/// is used a few times. Against the tile it wins to sixteen, which is why the
/// loop runs that far.
template <class Elem, int BM>
__global__ __launch_bounds__(detail::kSmallNTCols)
void q4_small_nt_kernel(GemmParams p, int64_t b_row_blocks, int fmt_i, int block_bytes)
{
    constexpr int THREADS = detail::kSmallNTCols;
    constexpr int COLS = THREADS;
    constexpr int WARPS = THREADS / 32;
    constexpr int BLK = 2;          ///< llama.cpp blocks in a chunk
    constexpr int KC = 32 * BLK;    ///< k in a chunk
    constexpr int CBMAX = BLK * 34; ///< the widest format's chunk
    constexpr int BW = CBMAX + 4;   ///< a column's bytes, padded to a bank cycle
    constexpr int APAD = (BM + 3) & ~3;
    static_assert((BM & (BM - 1)) == 0, "the A stage splits k by a power of two");

    const DataType fmt = static_cast<DataType>(fmt_i);

    const Elem* __restrict__ A = static_cast<const Elem*>(p.a);
    const uint8_t* B = static_cast<const uint8_t*>(p.b);
    const int M = int(p.m);
    const int N = int(p.n);
    const int K = int(p.k);
    const int lda = int(p.lda);

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = int(blockIdx.x) * COLS;
    const int batch = detail::gemm_block_batch(p);
    const int split = detail::gemm_block_split(p);
    int kt_begin = 0;
    int kt_count = 0;
    detail::gemm_split_range(p, KC, split, kt_begin, kt_count);
    if (kt_count <= 0) {
        return;
    }
    const int k_begin = kt_begin * KC;
    const int k_end = min(K, (kt_begin + kt_count) * KC);

    A += detail::gemm_batch_offset(p, p.a_bstr, batch);
    // The weight's batch stride counts blocks, so the slice is scaled to bytes
    // before it is an address.
    B += detail::gemm_batch_offset(p, p.b_bstr, batch) * block_bytes;

    __shared__ __align__(16) uint8_t sB[COLS][BW];
    __shared__ __align__(16) float sAt[KC][APAD];

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    const auto rank1 = [&](int kk, float b) {
        float av[APAD];
#pragma unroll
        for (int m = 0; m < BM; m += 4) {
            const float4 v = *reinterpret_cast<const float4*>(&sAt[kk][m]);
            av[m] = v.x;
            av[m + 1] = v.y;
            av[m + 2] = v.z;
            av[m + 3] = v.w;
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc[m] = fmaf(av[m], b, acc[m]);
        }
    };

    for (int k0 = k_begin; k0 < k_end; k0 += KC) {
        const int kc = min(KC, k_end - k0);
        const int nblk = (kc + 31) >> 5;
        const int bytes = nblk * block_bytes;
        const int words = bytes >> 2;
        const int tail = bytes & 3;

        __syncthreads();
        // One column's run a warp: the lanes cover its bytes in order, so the
        // read is the stream itself rather than thirty-two columns' headers.
        for (int c = warp; c < COLS; c += WARPS) {
            const bool live = c0 + c < N;
            const uint8_t* src = B + (int64_t(c0 + c) * b_row_blocks + (k0 >> 5)) * block_bytes;
            uint8_t* dst = sB[c];
            for (int w = lane; w < words; w += 32) {
                *reinterpret_cast<uint32_t*>(dst + 4 * w) =
                    live ? *reinterpret_cast<const uint32_t*>(src + 4 * w) : 0u;
            }
            if (tail != 0 && lane == 0) {
                *reinterpret_cast<uint16_t*>(dst + 4 * words) =
                    live ? *reinterpret_cast<const uint16_t*>(src + 4 * words) : uint16_t(0);
            }
        }
        // A, m innermost: the stage's stores are consecutive elements of a row,
        // and the global read is sectors the cache already holds for the other
        // column blocks of this n tile.
        for (int i = tid; i < BM * KC; i += THREADS) {
            const int m = i & (BM - 1);
            const int kk = i / BM;
            sAt[kk][m] = (m < M && kk < kc) ? float(A[int64_t(m) * lda + k0 + kk]) : 0.0f;
        }
        __syncthreads();

        if (c0 + tid >= N) {
            continue;
        }
        const uint8_t* sb = sB[tid];
#pragma unroll
        for (int b = 0; b < BLK; ++b) {
            if (b >= nblk) {
                break;
            }
            const uint8_t* blk = sb + b * block_bytes;
            Q4Block q;
            q4_load_block(blk, fmt, q);
            const int lim = min(32, kc - b * 32);
            int kk = 0;
            for (; kk + 8 <= lim; kk += 8) {
                float v[8];
                q4_block8(q, kk, fmt, v);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    rank1(b * 32 + kk + t, v[t]);
                }
            }
            for (; kk < lim; ++kk) {
                rank1(b * 32 + kk, q4_decode1(blk, kk, fmt));
            }
        }
    }

    if (c0 + tid >= N) {
        return;
    }
    const int64_t plane_m = p.split_plane_ld > 0 ? p.split_plane_ld : M;
    float* part = p.partial + (int64_t(batch) * p.k_splits + split) * plane_m * N;
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            part[int64_t(m) * N + c0 + tid] = acc[m];
        }
    }
}

/// The route this file shipped first, kept as the bench's arm: each thread
/// decodes its own column's blocks straight out of global memory. It is what the
/// comment above measures against — 94 GB/s on the read, and the block array in
/// local memory. `detail::cuda_q4_narrow` selects it for an A/B in one process.
template <class Elem, int BM>
__global__ __launch_bounds__(detail::kSmallNTCols)
void q4_small_nt_direct_kernel(GemmParams p, int64_t b_row_blocks, int fmt_i, int block_bytes)
{
    constexpr int THREADS = detail::kSmallNTCols;
    constexpr int blocks_per_chunk = 4;
    constexpr int KC = 32 * blocks_per_chunk; ///< four llama.cpp blocks a chunk
    constexpr int APAD = (BM + 3) & ~3;
    const DataType fmt = static_cast<DataType>(fmt_i);

    const Elem* __restrict__ A = static_cast<const Elem*>(p.a);
    const uint8_t* B = static_cast<const uint8_t*>(p.b);
    const int M = int(p.m);
    const int N = int(p.n);
    const int K = int(p.k);
    const int lda = int(p.lda);

    const int tid = int(threadIdx.x);
    const int col = int(blockIdx.x) * THREADS + tid;
    const int batch = detail::gemm_block_batch(p);
    const int split = detail::gemm_block_split(p);
    int kt_begin = 0;
    int kt_count = 0;
    detail::gemm_split_range(p, KC, split, kt_begin, kt_count);
    if (kt_count <= 0) {
        return;
    }
    const int k_begin = kt_begin * KC;
    const int k_end = min(K, (kt_begin + kt_count) * KC);

    A += detail::gemm_batch_offset(p, p.a_bstr, batch);
    B += detail::gemm_batch_offset(p, p.b_bstr, batch) * block_bytes;

    __shared__ __align__(16) float sAt[KC][APAD];

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    const auto rank1 = [&](int kk, float b) {
        float av[APAD];
#pragma unroll
        for (int m = 0; m < BM; m += 4) {
            const float4 v = *reinterpret_cast<const float4*>(&sAt[kk][m]);
            av[m] = v.x;
            av[m + 1] = v.y;
            av[m + 2] = v.z;
            av[m + 3] = v.w;
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc[m] = fmaf(av[m], b, acc[m]);
        }
    };

    for (int k0 = k_begin; k0 < k_end; k0 += KC) {
        const int kc = min(KC, k_end - k0);
        __syncthreads();
        for (int i = tid; i < BM * KC; i += THREADS) {
            const int m = i / KC;
            const int kk = i - m * KC;
            sAt[kk][m] = (m < M && k0 + kk < K) ? float(A[int64_t(m) * lda + k0 + kk]) : 0.0f;
        }
        __syncthreads();

        if (col >= N) {
            continue;
        }
        const uint8_t* const bbase = B + (int64_t(col) * b_row_blocks + (k0 >> 5)) * block_bytes;
        Q4Block qb[blocks_per_chunk];
        int nblk = 0;
        for (int b = 0; b < blocks_per_chunk && b * 32 < kc; ++b) {
            q4_load_block(bbase + int64_t(b) * block_bytes, fmt, qb[b]);
            nblk = b + 1;
        }
        for (int b = 0; b < nblk; ++b) {
            const int kb = b * 32;
            const uint8_t* blk = bbase + int64_t(b) * block_bytes;
            const Q4Block& cur = qb[b];
            const int lim = min(32, kc - kb);
            int kk = 0;
            for (; kk + 8 <= lim; kk += 8) {
                float v[8];
                q4_block8(cur, kk, fmt, v);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    rank1(kb + kk + t, v[t]);
                }
            }
            for (; kk < lim; ++kk) {
                rank1(kb + kk, q4_decode1(blk, kk, fmt));
            }
        }
    }

    const int64_t plane_m = p.split_plane_ld > 0 ? p.split_plane_ld : M;
    float* part = p.partial + (int64_t(batch) * p.k_splits + split) * plane_m * N;
    if (col >= N) {
        return;
    }
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            part[int64_t(m) * N + col] = acc[m];
        }
    }
}

/// The dynamic shared memory opt-in, once per (element type, pose).
template <class S, class Elem> bool q4_prepare()
{
    static const bool ok = [] {
        const int bytes = S::kSmemBytes;
        const auto set = [bytes](const void* fn) {
            return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess;
        };
        if (!set(reinterpret_cast<const void*>(&q4_gemm_kernel<S, Elem, true, true>)) ||
            !set(reinterpret_cast<const void*>(&q4_gemm_kernel<S, Elem, true, false>)) ||
            !set(reinterpret_cast<const void*>(&q4_gemm_kernel<S, Elem, false, true>)) ||
            !set(reinterpret_cast<const void*>(&q4_gemm_kernel<S, Elem, false, false>))) {
            cudaGetLastError();
            return false;
        }
        return true;
    }();
    return ok;
}

template <class S, class Elem> bool q4_run(const Q4Call& call, cudaStream_t stream)
{
    if (!q4_prepare<S, Elem>()) {
        return false;
    }

    F16Params q = f16_params_from(call.gemm);

    const dim3 grid(unsigned((call.gemm.m + S::BM - 1) / S::BM),
                    unsigned((call.gemm.n + S::BN - 1) / S::BN), 1);
    constexpr int kLaunchSmem = S::kSmemBytes;
    // The fill's arm, read here: a std::atomic is host-side, so the device sees
    // the choice as a kernel argument.
    const int arm = ::nnops::detail::cuda_q4_fill.load(std::memory_order_relaxed);
    const TileDesc tile{S::BM, S::BN, S::BK, S::threads, S::MinBlocks};
    int splits = f16_splits(call.gemm, tile);
    detail::GemmWorkspace partial_ws;
    if (splits > 1) {
        partial_ws = detail::gemm_workspace_alloc(
            int64_t(splits) * q.batch * call.gemm.m * call.gemm.n * int64_t(sizeof(float)),
            stream);
        if (partial_ws.ptr == nullptr) {
            splits = 1;
        }
    }

    const auto launch = [&](const dim3& g) {
        if (call.gemm.trans_a && call.gemm.trans_b) {
            q4_gemm_kernel<S, Elem, true, true>
                <<<g, S::threads, kLaunchSmem, stream>>>(q, call.b_row_blocks, call.fmt, arm);
        } else if (call.gemm.trans_a) {
            q4_gemm_kernel<S, Elem, true, false>
                <<<g, S::threads, kLaunchSmem, stream>>>(q, call.b_row_blocks, call.fmt, arm);
        } else if (call.gemm.trans_b) {
            q4_gemm_kernel<S, Elem, false, true>
                <<<g, S::threads, kLaunchSmem, stream>>>(q, call.b_row_blocks, call.fmt, arm);
        } else {
            q4_gemm_kernel<S, Elem, false, false>
                <<<g, S::threads, kLaunchSmem, stream>>>(q, call.b_row_blocks, call.fmt, arm);
        }
    };
    if (splits > 1) {
        const dim3 sgrid(grid.x, grid.y, unsigned(splits * q.batch));
        q.partial = static_cast<float*>(partial_ws.ptr);
        q.split_k = splits;
        launch(sgrid);
        constexpr int kThreads = 256;
        const int64_t plane = int64_t(call.gemm.m) * call.gemm.n;
        // One block per 256 elements, once: the reduce walks every split and
        // every batch itself (see `f16_gemm_reduce_kernel`), so a y axis would
        // only repeat the same sum.
        const dim3 rgrid(unsigned((plane + kThreads - 1) / kThreads), 1, 1);
        f16_gemm_reduce_kernel<Elem><<<rgrid, kThreads, 0, stream>>>(q);
        detail::gemm_workspace_free(partial_ws, stream);
        return cudaGetLastError() == cudaSuccess;
    }

    launch(dim3(grid.x, grid.y, unsigned(q.batch)));
    return cudaGetLastError() == cudaSuccess;
}

} // namespace nnops::backend::cuda
