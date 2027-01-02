/// @file matmul_f16_support.cuh
/// @brief Shared 16-bit GEMM support: the panel-store helpers, the staged and
///        direct epilogues, the tile menu, the split-K planner and the reduce
///        kernel. Both the dense launch TUs and the block-quantized kernel read
///        this header; the GEMM body and launch machinery stay in
///        matmul_f16_kernel.cuh.

#pragma once

#include "gemm_common.cuh"
#include "matmul_f16.cuh"
#include "matmul_f16_host.hpp"

#include "detail/bench_knobs.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace nnops::backend::cuda {

/// The streaming twin of `cp_async_ca_16B`: `.cg` skips L1. These kernels take
/// a shared-memory carveout that leaves the data cache a few kilobytes, and the
/// panel fill's L1 hit rate measured 2.2 %, so caching a stream there is pure
/// pollution of the little there is.
__device__ __forceinline__ void f16_cp_async_cg16(void* smem, const void* gmem)
{
#if PTX_SM80_ENABLED
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(smem_addr),
                 "l"(gmem));
#endif
}

/// The output stores. These used to be `.cs` (evict-first): the argument was
/// that C is written once and nobody here reads it back, and a 32 MB
/// destination written through a 3 MB L2 evicts the panels about to be
/// re-read. On the ViT backbones that hint measured a wash (6.73 against 6.74
/// ms end to end), but on a CNN every layer's activation is the next layer's
/// panel, the whole working set is a few MB, and the hint sends each output
/// past the L2 the consumer wants it in. Plain stores keep it there.
__device__ __forceinline__ void f16_st_cs16(void* p, uint4 v)
{
    *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ void f16_st_cs8(void* p, uint2 v)
{
    *reinterpret_cast<uint2*>(p) = v;
}

__device__ __forceinline__ void f16_st_cs4(void* p, uint32_t v)
{
    *reinterpret_cast<uint32_t*>(p) = v;
}

/// The epilogue's element source, one f32 per fragment element. bf16 hands its
/// f32 accumulator over as it stands; f16 keeps the tensor core's packed half
/// sum -- the same half the CPU backend's destination uses -- and adds its chunk
/// plane here, so the tile is never widened into a second register array and the
/// last addition stays in f32.
template <class S>
struct F16AccF32 {
    const float (&a)[S::MA][S::NA][4];

    __device__ __forceinline__ float operator()(int i, int j, int e) const
    {
        return a[i][j][e];
    }
};

template <class S>
struct F16AccHalf {
    const uint32_t (&a)[S::MA][S::NA][2];
    /// The chunk plane, or null when the reduction never left the registers.
    const __half* plane;
    int64_t ld;
    int m0, n0, M, N, lane;

    __device__ __forceinline__ float operator()(int i, int j, int e) const
    {
        const int rr = e >> 1;
        const int cc = e & 1;
        const uint32_t bits = a[i][j][rr];
        float v = __half2float(__ushort_as_half(uint16_t(cc == 0 ? bits : bits >> 16)));
        if (plane != nullptr) {
            // The epilogue's own bounds: a slot outside the product is neither
            // read nor stored, and the plane only covers in-range slots.
            const int row = m0 + i * 16 + lane / 4 + rr * 8;
            const int col = n0 + j * 8 + 2 * (lane % 4) + cc;
            if (row < M && col < N) {
                v += __half2float(plane[int64_t(row) * ld + col]);
            }
        }
        return v;
    }
};

/// The first cell this block owns. A tile moved back to end on the operand
/// starts before its own range; the cells it recomputes belong to the block
/// that moved, so they must not be written again -- with a fold they would be
/// added twice, and the block would also read a plane its neighbour may not
/// have written yet.
__device__ __forceinline__ int f16_own_origin(int tile, int block)
{
    return (tile % block == 0) ? tile : ((tile + block - 1) / block) * block;
}

/// The output half of the mainloop, shared with the block-quantized kernel that
/// fills the same panel layouts by decoding instead of copying: either the
/// split's f32 plane, or the staged epilogue behind one barrier. `AccRead` is
/// the mainloop's own accumulator width, widened one element at a time.
template <class S, class Elem, class AccRead, EpilogueTag Tag = EpilogueTag::Generic>
__device__ __forceinline__ void f16_gemm_writeback(const F16Params& p, Elem* const smem,
                                                   int m_tile, int n_tile, int warp_m,
                                                   int warp_n, int lane, Elem* const C,
                                                   const GemmEpilogue& epi, const AccRead& acc)
{
    const int M = int(p.m), N = int(p.n);
    const int m0 = m_tile + warp_m * S::WM;
    const int n0 = n_tile + warp_n * S::WN;

    // A split's block stops at its accumulator: the sum and the alpha belong to
    // the reduce pass, which sees every plane.
    if (p.partial != nullptr) {
        const int bsz = int(p.batch > 0 ? p.batch : 1);
        const int splits = int(gridDim.z) / bsz;
        const int batch = int(blockIdx.z) / splits;
        const int split = int(blockIdx.z) - batch * splits;
        const int64_t plane_m = p.split_plane_ld > 0 ? p.split_plane_ld : M;
        const int64_t base = (int64_t(batch) * splits + split) * plane_m * N;
        // The narrow plane holds the half sum the accumulator already is; the
        // reduce widens each half to f32 before adding, so the two planes sum
        // to the same value and this only halves the traffic.
        const bool p16 = p.partial16 != 0;
        __half* const part16 = reinterpret_cast<__half*>(p.partial) + base;
        float* const part32 = p.partial + base;
        const auto put = [&](int64_t k, float v) {
            if (p16) {
                part16[k] = __float2half(v);
            } else {
                part32[k] = v;
            }
        };
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
            const int gm = m0 + i * 16 + lane / 4;
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + j * 8 + 2 * (lane % 4);
                if (gm < M && gn + 1 < N) {
                    put(int64_t(gm) * N + gn, acc(i, j, 0));
                    put(int64_t(gm) * N + gn + 1, acc(i, j, 1));
                    if (gm + 8 < M) {
                        put(int64_t(gm + 8) * N + gn, acc(i, j, 2));
                        put(int64_t(gm + 8) * N + gn + 1, acc(i, j, 3));
                    }
                } else {
                    const int rows[2] = {gm, gm + 8};
                    for (int rr = 0; rr < 2; ++rr) {
                        for (int cc = 0; cc < 2; ++cc) {
                            if (rows[rr] < M && gn + cc < N) {
                                put(int64_t(rows[rr]) * N + gn + cc, acc(i, j, rr * 2 + cc));
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // The staging buffer is the panel buffer, and the loop no longer ends on a
    // barrier: this one retires every warp's last ldmatrix before the epilogue
    // writes over it.
    __syncthreads();

    // C: lane l holds (m = l/4, n = 2*(l%4)), plus the +1 column and +8 row.
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    if constexpr (!S::StagedEpi) {
        // Straight out: one 4 B store per atom row, masked at the tile edge.
        // Cheaper than staging (no barrier, no round trip) but the stores are
        // scattered, which is why this is the search's other arm, not the
        // default. A row pitch that is not a whole number of 4 B stores -- an
        // odd N on a dense destination -- walks the same two elements as 2 B
        // writes instead, which is what an unpadded N=4103 does.
        const bool pair4 = (p.ldc % 2) == 0;
        const int m_own = f16_own_origin(m_tile, S::BM);
        const int n_own = f16_own_origin(n_tile, S::BN);
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
            const int gm = m0 + i * 16 + cm;
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + j * 8 + cn;
                if (gn < n_own) {
                    continue;
                }
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = gm + rr * 8;
                    if (row >= M || row < m_own) {
                        continue;
                    }
                    Elem* const dst = C + int64_t(row) * p.ldc;
                    const float v0 = gemm_epilogue_element<Elem, Tag>(epi, acc(i, j, rr * 2), row, gn, dst);
                    const float v1 =
                        gn + 1 < N ?
                            gemm_epilogue_element<Elem, Tag>(epi, acc(i, j, rr * 2 + 1), row, gn + 1, dst) :
                            0.0f;
                    if (pair4 && gn + 2 <= N) {
                        f16_st_cs4(dst + gn, gemm_pack2<Elem>(v0, v1));
                    } else {
                        for (int cc = 0; cc < 2 && gn + cc < N; ++cc) {
                            dst[gn + cc] = gemm_from_float<Elem>(cc == 0 ? v0 : v1);
                        }
                    }
                }
            }
        }
        return;
    }

    // Every slot of the tile is written -- the tail is masked on the way out, not
    // on the way in -- so the staging pass needs no bounds test.
    Elem* const stage = smem;
    // The plain form: alpha 1, no beta term, no qdq round trip. Then the six
    // uniform tests the general element makes are all false, the bias is read
    // once per column pair, and the pass is arithmetic plus a pack. This is the
    // transformer's every GEMM (5, 7 of them a block in ViT/Swin/DA) and the
    // staged loop was paying a BSSY/BSYNC pair a test for each element.
    const bool plain_epi = epi.alpha == 1.0f && !(epi.qdq.scale > 0.0f);
    if (plain_epi) {
        float b0[S::NA];
        float b1[S::NA];
        const Elem* const bias = static_cast<const Elem*>(epi.bias);
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int gn = n0 + j * 8 + cn;
            b0[j] = (bias != nullptr && gn < N) ? float(bias[gn]) : 0.0f;
            b1[j] = (bias != nullptr && gn + 1 < N) ? float(bias[gn + 1]) : 0.0f;
        }
        const Elem* const resid = static_cast<const Elem*>(epi.residual);
        const int64_t ldr = epi.ldr;
        // `beta * C_old` is how a MatMul carries `add_to` (the destination is
        // the residual); it is read before the clamp, the residual after the
        // activation -- the general element's order.
        const float beta = epi.beta;
        const int64_t ldc = p.ldc;
        const auto old_c = [&](int gm, int gn) {
            return beta != 0.0f ? beta * float(C[int64_t(gm) * ldc + gn]) : 0.0f;
        };
        const auto element = [&](float x) {
            x = fminf(fmaxf(x, epi.min_clip), epi.max_clip);
            return gemm_activate<Tag>(epi, x);
        };
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
            const int em = warp_m * S::WM + i * 16 + cm;
            const int gm = m0 + i * 16 + cm;
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int en = warp_n * S::WN + j * 8 + cn;
                const int gn = n0 + j * 8 + cn;
                // Selections, not statements: the pass must stay branch-free.
                const bool in_hi = gm < M && gn < N;
                const bool in_lo = gm + 8 < M && gn < N;
                const bool in_col = gn + 1 < N;
                float v0 = in_hi ? element(acc(i, j, 0) + b0[j] + old_c(gm, gn)) : 0.0f;
                float v1 = (in_hi && in_col) ? element(acc(i, j, 1) + b1[j] + old_c(gm, gn + 1)) : 0.0f;
                float v2 = in_lo ? element(acc(i, j, 2) + b0[j] + old_c(gm + 8, gn)) : 0.0f;
                float v3 =
                    (in_lo && in_col) ? element(acc(i, j, 3) + b1[j] + old_c(gm + 8, gn + 1)) : 0.0f;
                // The residual is added after the activation, the same order
                // the general element keeps; a null pointer makes the load a
                // predicated no-op rather than a branch.
                v0 += (resid != nullptr && in_hi) ? float(resid[int64_t(gm) * ldr + gn]) : 0.0f;
                v1 += (resid != nullptr && in_hi && in_col)
                          ? float(resid[int64_t(gm) * ldr + gn + 1])
                          : 0.0f;
                v2 += (resid != nullptr && in_lo) ? float(resid[int64_t(gm + 8) * ldr + gn]) : 0.0f;
                v3 += (resid != nullptr && in_lo && in_col)
                          ? float(resid[int64_t(gm + 8) * ldr + gn + 1])
                          : 0.0f;
                *reinterpret_cast<uint32_t*>(&stage[f16_epi_offset<S>(em, en)]) =
                    gemm_pack2<Elem>(v0, v1);
                *reinterpret_cast<uint32_t*>(&stage[f16_epi_offset<S>(em + 8, en)]) =
                    gemm_pack2<Elem>(v2, v3);
            }
        }
        __syncthreads();
    } else {
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int em = warp_m * S::WM + i * 16 + cm;
        const int gm = m0 + i * 16 + cm;
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int en = warp_n * S::WN + j * 8 + cn;
            const int gn = n0 + j * 8 + cn;
            // Every slot is written and the tail is masked on the way out, so an
            // out-of-range slot stores zero: the epilogue's own loads (bias, the
            // beta term, the residual) must not run past the tensors.
            const bool in_hi = gm < M && gn < N;
            const bool in_lo = gm + 8 < M && gn < N;
            const Elem* const dhi = C + int64_t(gm) * p.ldc;
            const Elem* const dlo = C + int64_t(gm + 8) * p.ldc;
            const float v0 = in_hi ? gemm_epilogue_element<Elem, Tag>(epi, acc(i, j, 0), gm, gn, dhi) : 0.0f;
            const float v1 = in_hi && gn + 1 < N ?
                                 gemm_epilogue_element<Elem, Tag>(epi, acc(i, j, 1), gm, gn + 1, dhi) :
                                 0.0f;
            const float v2 =
                in_lo ? gemm_epilogue_element<Elem, Tag>(epi, acc(i, j, 2), gm + 8, gn, dlo) : 0.0f;
            const float v3 = in_lo && gn + 1 < N ?
                                 gemm_epilogue_element<Elem, Tag>(epi, acc(i, j, 3), gm + 8, gn + 1, dlo) :
                                 0.0f;
            *reinterpret_cast<uint32_t*>(&stage[f16_epi_offset<S>(em, en)]) =
                gemm_pack2<Elem>(v0, v1);
            *reinterpret_cast<uint32_t*>(&stage[f16_epi_offset<S>(em + 8, en)]) =
                gemm_pack2<Elem>(v2, v3);
        }
    }
    __syncthreads();
    }

    // 16 B per thread per pass: eight consecutive columns of one row. The chunk
    // the swizzle moved them to is the chunk this thread reads, so the store
    // stays inside one 256 B span of the row and the banks stay clean.
    // The destination's row pitch picks the store width: 16 B for a whole
    // eight halves, 8 B and 4 B for a pitch that only meets those bounds. An
    // unpadded token count -- 1370 on the attention products -- is 4 B aligned,
    // and eight 2 B stores per thread there cost the 16440x1370x64 product
    // roughly a third of its time.
    const int cw = (p.ldc % 8) == 0 ? 16 : (p.ldc % 4) == 0 ? 8
                   : (p.ldc % 2) == 0 ? 4
                                      : 0;
    if (cw == 0) {
        // An odd pitch: one half at a time, with consecutive threads taking
        // consecutive halves of a row, so a warp's 2 B stores still fill one
        // line. Eight stores at a 16 B stride -- the chunk-per-thread shape --
        // do not.
        const int n = S::BM * S::BN;
        for (int i = int(threadIdx.x); i < n; i += S::threads) {
            const int row = i / S::BN;
            const int c = i - row * S::BN;
            const int gm = m_tile + row;
            const int gn = n_tile + c;
            const int m_own = f16_own_origin(m_tile, S::BM);
            const int n_own = f16_own_origin(n_tile, S::BN);
            if (gm < M && gn < N && gm >= m_own && gn >= n_own) {
                C[int64_t(gm) * p.ldc + gn] = stage[f16_epi_offset<S>(row, c)];
            }
        }
        return;
    }
    const int total = S::BM * S::kNChunks;
    for (int idx = int(threadIdx.x); idx < total; idx += S::threads) {
        const int row = idx / S::kNChunks;
        const int c = idx - row * S::kNChunks;
        const int gm = m_tile + row;
        if (gm >= M || gm < f16_own_origin(m_tile, S::BM)) {
            continue;
        }
        const int gn = n_tile + c * 8;
        if (gn < f16_own_origin(n_tile, S::BN)) {
            continue;
        }
        const Elem* src = &stage[f16_epi_offset<S>(row, c * 8)];
        Elem* dst = C + int64_t(gm) * p.ldc + gn;
        if (gn + 8 <= N) {
            if (cw == 16) {
                f16_st_cs16(dst, *reinterpret_cast<const uint4*>(src));
            } else if (cw == 8) {
#pragma unroll
                for (int t = 0; t < 8; t += 4) {
                    f16_st_cs8(dst + t, *reinterpret_cast<const uint2*>(src + t));
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    f16_st_cs4(dst + t, *reinterpret_cast<const uint32_t*>(src + t));
                }
            }
        } else {
            for (int t = 0; t < 8 && gn + t < N; ++t) {
                dst[t] = src[t];
            }
        }
    }
}

/// One dispatch per block, not per element: the tag names the activation and the
/// writeback inlines it, which is worth ~0.1 ms on 4.2M outputs.
template <class S, class Elem, class AccRead>
__device__ __forceinline__ void f16_gemm_epilogue(const F16Params& p, Elem* const smem,
                                                  int m_tile, int n_tile, int warp_m, int warp_n,
                                                  int lane, Elem* const C,
                                                  const GemmEpilogue& epi, const AccRead& acc)
{
#define NNOPS_F16_WB(tag) \
    f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::tag>( \
        p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc)
    NNOPS_EPILOGUE_SWITCH(epi.type, NNOPS_F16_WB);
#undef NNOPS_F16_WB
}

/// The epilogue, built after the mainloop: the residual is this slice's, so it
/// rides the same batch offset C does, and the exact-GELU table pointer came in
/// on the host call.
template <class S, class Elem, class AccRead>
__device__ __forceinline__ void f16_gemm_finish(const F16Params& p, Elem* const smem, int m_tile,
                                                int n_tile, int warp_m, int warp_n, int lane,
                                                Elem* const C, int batch, const AccRead& acc)
{
    GemmEpilogue epi =
        gemm_epilogue_for_batch<Elem>(p.epi, p.bsize, p.r_bstr, p.batch_rank, batch);
    epi.fast_math = true;
    f16_gemm_epilogue<S, Elem>(p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
}

/// Sum the split-K planes and write the destination, one thread per element.
template <class Elem, EpilogueTag Tag = EpilogueTag::Generic>
__global__ void f16_gemm_reduce_kernel(F16Params p)
{
    const int64_t plane = int64_t(p.m) * p.n;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= plane) {
        return;
    }
    const int splits = p.split_k;
    const int m = int(idx / p.n);
    const int n = int(idx - int64_t(m) * p.n);
    // The narrow plane is the f16-accumulate sum itself; every half widens
    // exactly, so the two plane widths produce the same f32 total.
    const __half* const hp16 = reinterpret_cast<const __half*>(p.partial);
    for (int64_t b = 0; b < p.batch; ++b) {
        float sum = 0.0f;
        if (p.partial16 != 0) {
            for (int s = 0; s < splits; ++s) {
                sum += __half2float(hp16[(b * splits + s) * plane + idx]);
            }
        } else {
            for (int s = 0; s < splits; ++s) {
                sum += p.partial[(b * splits + s) * plane + idx];
            }
        }
        Elem* const dst =
            static_cast<Elem*>(p.c) + dense_batch_offset(p.bsize, p.c_bstr, p.batch_rank, b) +
            int64_t(m) * p.ldc;
        GemmEpilogue epi =
            gemm_epilogue_for_batch<Elem>(p.epi, p.bsize, p.r_bstr, p.batch_rank, b);
        epi.fast_math = true;
        dst[n] = gemm_from_float<Elem>(gemm_epilogue_element<Elem, Tag>(epi, sum, m, n, dst));
    }
}


/// The production tile menu, six rows, plus the two grouped-only thin shapes
/// below. It was fifteen during the f16-accumulate calibration; the retired
/// arms (8- and 16-warp 128x128 CTAs, skew panels, 2-stage rings) each cost
/// four poses by two accumulators of compile time and none of them beat these
/// rows on a shape a model poses.
/// The 2026-12 branch-free fill + `.cg` re-opened the question and lost it
/// again -- a CTA wide enough to halve the panel reads still paid for its
/// single resident block -- until the cross-tile fragment pipeline changed the
/// trade: with the previous tile's last k step in registers, one resident CTA
/// (the megatile) keeps the tensor pipe fed through the barrier.
///
/// The 64x64 CTA of 128 threads with a 32x32 warp tile is the shallow-grid row:
/// four blocks live on an SM (24.6 KB of panels each), which is what fills the
/// machine on a 2048^3 square. The raster twin only changes the CTA order, so
/// the strip's B panels are still in L2 when the next m tile asks for them.
using TilePlain = F16TileShape<32, 32, 2, 2, 32, 3, 1, true, 4>;
using TileRaster = F16TileShape<32, 32, 2, 2, 32, 3, 1, true, 4, 8>;
/// The deep-grid row: a 128x128 CTA and a 64x64 warp tile. Halving the ldmatrix
/// traffic per MAC and halving the panel bytes per output is what a very deep
/// grid wants; the direct epilogue matters now that the tensor core is twice as
/// fast (4096^3: 3.0 ms direct against 4.0 for the staged twin). It runs the
/// cross-tile fragment pipeline: the per-tile barrier no longer drains the
/// tensor pipe, because the previous tile's last k step is still in registers.
using TileDeep = F16TileShape<64, 64, 2, 2, 32, 3, 1, false, 1, 8>;
/// The megatile: a 256x256 CTA of eight 64x128 warps, one resident. It is the
/// 4096^3 row. Panel bytes per output are (1/BM + 1/BN), so a 256x256 CTA moves
/// half the operands a 128x128 one does per MAC, and the barrier and the fill
/// are issued a quarter as often per output. The 64x128 warp tile keeps the
/// ldmatrix traffic-per-MAC at the 64x64 level while halving the fill; on the
/// probe it runs the product loop at 61.3 TFLOPS (pure-HMMA ceiling 62.7) with
/// 244 registers and no spill. The one cost is residency -- 96 KB of panels
/// leaves one CTA an SM -- which the pipeline covers, and the strip raster keeps
/// its operand slabs in L2 across the n tiles of a strip.
using TileMega = F16TileShape<64, 128, 4, 2, 32, 3, 1, false, 1, 8>;
/// The latency row: the deep tile's 128x128 CTA and panels, cut into eight
/// 64x32 warps instead of four 64x64 ones. Two CTAs still fit (48 KB of
/// panels), so the SMs get sixteen warps instead of eight -- the profiler read
/// the deep tile's tensor pipe at 67% with only 8 warps and 14.5% occupancy.
/// The price is a third more ldmatrix traffic per MAC; the accumulator set
/// halves, which is what keeps the registers inside the 128/thread a two-CTA
/// 256-thread block allows.
using TileWide = F16TileShape<64, 32, 2, 4, 32, 3, 1, false, 2, 8>;
/// The narrow-n row: a mobile net's projection layer is a wide pixel axis
/// against a handful of output channels -- MobileNetV2's features.1 projects
/// 32 channels to 16 over 12544 pixels -- and a 64-wide n tile computes three
/// quarters of its products for columns that do not exist. This row halves the
/// n tile twice: 64 rows of pixels against 16 channels, a 32x16 warp atom and
/// the two-warp CTA that such a row needs. Its 15 KB of panels fit six CTAs an
/// SM, so the smaller tile costs no occupancy, and the n-major shape gains a
/// second and third n tile where the pixel axis was the only axis filling the
/// machine. Measured against the plain row on the mobile nets' layers, from
/// 196x40x96 to 12544x16x32: +19% at the smallest, +68% at the largest; at
/// n = 64 it is a wash and above it the plain row wins.
using TileNarrow = F16TileShape<32, 16, 2, 1, 32, 3, 1, true, 6>;

/// The grouped thin-shape row: a 32x64 CTA of four 32x16 warps. Half the m
/// waste of the plain row when an expert owns a handful of rows, and its 18 KB
/// of panels leave five CTAs resident where the plain row leaves four. Named
/// only by the grouped launcher -- a dense product never poses it.
using TileThin = F16TileShape<32, 16, 1, 4, 32, 3, 1, true, 4>;
/// The 16-row thin row: one m16 atom and four warps along n. An expert with
/// sixteen rows -- a 64-expert layer over a prefill batch -- then computes no
/// idle rows at all. Two stages keep the panels at 18 KB for five residents.
using TileThin16 = F16TileShape<16, 64, 1, 2, 32, 2, 1, true, 4>;

constexpr int kTileCount = 6;
constexpr TileDesc kTileTable[kTileCount] = {
    {TilePlain::BM, TilePlain::BN, TilePlain::BK, TilePlain::threads, TilePlain::MinBlocks},
    {TileRaster::BM, TileRaster::BN, TileRaster::BK, TileRaster::threads, TileRaster::MinBlocks},
    {TileDeep::BM, TileDeep::BN, TileDeep::BK, TileDeep::threads, TileDeep::MinBlocks},
    {TileWide::BM, TileWide::BN, TileWide::BK, TileWide::threads, TileWide::MinBlocks},
    {TileMega::BM, TileMega::BN, TileMega::BK, TileMega::threads, TileMega::MinBlocks},
    {TileNarrow::BM, TileNarrow::BN, TileNarrow::BK, TileNarrow::threads, TileNarrow::MinBlocks},
};

/// The automatic row: the raster tile, with the plain walk below the grid depth
/// where the strip order costs. A CTA re-reads its A panel at every n tile, so
/// the walk only matters when the grid is deep enough that those re-reads fall
/// out of L2: on the ONNX shapes every product under six resident waves runs
/// 3-9% faster without the raster (a 396-block 1370x1152x384 by 7%), while the
/// 5654-block attention QK -- 16440x1370 at K = 64, where A is 45 MB of
/// re-reads -- runs 78% faster with it.
constexpr int kF16TileAuto = 1;
constexpr int kF16TilePlain = 0;
constexpr int kF16RasterWaves = 6;
/// The deep-grid rows. The picker's rule is in `matmul_f16.cu`: the deep row
/// takes a product once its CTA grid fills the machine (one block a SM), its
/// reduction is at least ~20 k tiles, and n covers one panel -- measured
/// against the narrow rows on the ONNX shapes, where K=384 and the n=64
/// attention AV keep the narrow rows and everything deeper goes to the
/// pipeline. The megatile stays a menu row only; its single resident block
/// never beat the deep row on a real shape.
constexpr int kF16TileDeep = 2;
constexpr int kF16TileWide = 3;
constexpr int kF16TileRaster = kF16TileAuto;
constexpr int kF16TileMega = 4;
/// The narrow-n row, named only for a pointwise product whose output is narrow
/// enough that a 64-wide n tile would be mostly dead columns (see
/// `f16_narrow_tile`).
constexpr int kF16TileNarrow = 5;

/// How many k ranges to cut. The split exists to fill the machine, so the grid
/// is measured against the tile's *resident slots* (`SMs x blocks per SM`), not
/// against the SM count: a 64x64 CTA that lives four to an SM makes 152 slots
/// on this card, and a 64-block decode grid is 42% of one wave, not "full".
/// The planes are the price -- every split writes an f32 plane and the reduce
/// reads it back -- so the cut is taken only when the grid is under half a wave
/// and the product is deep enough that each split still has a steady state: at
/// least 24 k tiles to cut at all, and at least twelve per split. That is what
/// the ONNX shapes measure -- 197x768x3072 (48 blocks, K=3072) gains 33% cut
/// four ways, while 196x1152x384 (72 blocks, K=384) loses 26% cut two, and a
/// shallow product like the attention QK (K=64) loses outright.
inline int f16_splits(const F16Call& call, const TileDesc& tile)
{
    const int forced = detail::splitk_env();
    if (forced == 0) {
        return 1;
    }
    // The reduce pass now applies the whole operator epilogue per element --
    // bias, beta·C, clamp, activation, the residual, the Q→DQ round trip --
    // exactly as the single-pass write-back does. That is what lets a product
    // with a fused residual split: the ViT mlp.3 (197x768x3072, its Add folded
    // in as the residual) runs 0.124 ms whole and 0.090 cut four ways.
    constexpr int64_t kMaxPlaneBytes = int64_t{64} << 20;
    const int64_t m_tiles = (call.m + tile.bm - 1) / tile.bm;
    const int64_t n_tiles = (call.n + tile.bn - 1) / tile.bn;
    // The grid is m x n x batch: a small matrix with a large batch already
    // fills the machine, and counting only its own tiles used to cut a split
    // the batch had made unnecessary (measured: 64x64x128 at batch 1024,
    // 1.03 ms split against 0.129 whole; 64x64x128 at batch 32, 0.037 against
    // 0.017).
    const int64_t batch = call.batch > 0 ? call.batch : 1;
    const int64_t blocks = m_tiles * n_tiles * batch;
    const int64_t k_tiles = (call.k + tile.bk - 1) / tile.bk;
    if (k_tiles < 2) {
        return 1;
    }
    if (forced > 1) {
        return int(std::max<int64_t>(1, std::min<int64_t>(forced, std::min<int64_t>(k_tiles, 16))));
    }
    const int sm = detail::device_sm_count();
    if (sm <= 0 || blocks <= 0) {
        return 1;
    }
    const int64_t slots = int64_t(sm) * std::max(tile.min_blocks, 1);
    // A single-digit row count is the CNNs' classifier head and the encoder
    // products of a batch-one graph: the tiled grid is then ceil(n/64) blocks,
    // ten to sixteen on this card, a tenth of a wave. There the whole product
    // is latency, and the k floor below (sixteen tiles a split) would keep the
    // cut away from exactly the shapes it exists for: ResNet18's 1x1000x512
    // measures 22.0 us whole and 13.6 cut eight ways, MobileNetV2's 1x1000x1280
    // 45.8 whole and 18.9 cut eight.
    const bool starved = blocks * 4 <= slots && call.m <= 16;
    if (blocks * 2 > slots || (k_tiles < 24 && !starved)) {
        return 1;
    }

    // One block per SM is the machine's own shape: 197x768x3072 (12 blocks)
    // measures 12.3k cut three ways against 11.8k cut four, because 36 blocks
    // give every SM exactly one while 48 leave ten SMs holding two -- and the
    // wall clock follows the doubled SMs. The slots ceiling (two blocks a SM)
    // only decides the cut when the grid cannot reach one block a SM at all.
    int64_t splits = starved ? (slots + blocks - 1) / blocks : sm / blocks;
    if (splits < 2) {
        splits = std::min<int64_t>((slots + blocks - 1) / blocks, 16);
    }
    splits = std::min<int64_t>(splits, starved ? 8 : 4);
    // A split has to leave a worthwhile k loop behind it: a slice of sixteen k
    // tiles. Twelve let a two-way cut loose on a 24-tile reduction, and that is
    // where the cut costs more than the parallelism buys -- 197x768x768 and
    // 49x3072x768 both measure whole-K ahead of the automatic cut (0.0084 ->
    // 0.0110 ms, 0.0097 -> 0.0139), while 196x384x1536 wants three slices and
    // 197x768x3072 four.
    // A starved grid's splits are short on purpose -- two k tiles each is
    // what eight ways over a 512-deep product leaves -- so its floor is the
    // pipeline's own two-tile ring, not the sixteen the wider grids want.
    splits = std::min<int64_t>(splits, k_tiles / (starved ? 2 : 16));
    const int64_t plane = int64_t(call.m) * call.n * int64_t(sizeof(float));
    const int64_t l2 = detail::device_l2_bytes();
    if (l2 > 0) {
        splits = std::min<int64_t>(splits, std::max<int64_t>(l2 * 9 / 8 / plane, 1));
    }
    while (splits > 1 && splits * plane > kMaxPlaneBytes) {
        splits /= 2;
    }
    if (splits < 2) {
        return 1;
    }
    // A square product's planes are f32 against f16 operands, so the starved
    // branch still needs its bound: 128^3 and 256^3 (planes 16-32x the
    // operands) measured 1.97x and 1.63x slower cut than uncut. The k-tile
    // floor above already excludes both (4 and 8 tiles).
    const int64_t partial_bytes = int64_t{8} * splits * plane; // f32 write + read
    const int64_t operand_bytes = int64_t{2} * call.k * (int64_t(call.m) + call.n);
    return partial_bytes <= operand_bytes * 8 ? int(splits) : 1;
}


/// The grid gate for a shallow reduction. Below a full wave the fallback used
/// to win outright; measured through the public call, that is only true while
/// the reduction is short, where the fallback's narrow products carry the
/// day (2364x197x64 0.0174 -> 0.0311 ms and 2364x64x197 0.0181 -> 0.0215 when
/// this engine takes them). From K = 256 up this engine wins every small grid
/// tried: 256^3 0.0358 -> 0.0150, 1x1280x1280 0.0758 -> 0.0356, 16x1280x1280
/// 0.0686 -> 0.0348, 16x256x256 0.0307 -> 0.0203, 197x768x768 tn 0.0377 ->
/// 0.0214, 784x192x768 0.0256 -> 0.0227. The caller decides the K floor.
inline bool f16_grid_fills(const F16Call& call, const TileDesc& tile)
{
    const int sm = detail::device_sm_count();
    if (sm <= 0) {
        return true;
    }
    const int64_t blocks = ((call.m + tile.bm - 1) / tile.bm) * ((call.n + tile.bn - 1) / tile.bn);
    return blocks >= int64_t(sm);
}

/// A dynamic shared memory request above 48 KB needs the opt-in, cached per
/// (kernel, device) in the device helper; a static `__shared__` array could not
/// carry these tiles.
/// The device block the kernels read, from the host call. Shared with the q4
/// twin, which poses the same call over a block-packed B.
inline F16Params f16_params_from(const F16Call& call)
{
    F16Params q;
    static_cast<GemmParams&>(q) = call;
    return q;
}


/// Launch the split-K reduce pass for one element type (matmul_f16_reduce.cu).
void f16_launch_reduce_half(const F16Params& q, cudaStream_t stream);
void f16_launch_reduce_bf16(const F16Params& q, cudaStream_t stream);
/// Per-tile grouped launches (matmul_f16_tile_*.cu).
namespace detail {
bool f16_launch_grouped_deep(const F16Params& q, const GemmGroupEntry* group, int experts,
                             const int32_t* off, int32_t* mt_off, cudaStream_t stream);
bool f16_launch_grouped_thin16(const F16Params& q, const GemmGroupEntry* group, int experts,
                               const int32_t* off, int32_t* mt_off, cudaStream_t stream);
bool f16_launch_grouped_raster(const F16Params& q, const GemmGroupEntry* group, int experts,
                               const int32_t* off, int32_t* mt_off, cudaStream_t stream);
} // namespace detail

} // namespace nnops::backend::cuda
