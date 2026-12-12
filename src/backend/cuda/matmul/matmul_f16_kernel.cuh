/// @file matmul_f16_kernel.cuh
/// @brief The 16-bit GEMM kernel and its launch machinery, shared by the two
///        translation units that instantiate it: one per element type.
///
/// Only those two include this file. The conv TUs want the tile shapes and the
/// device primitives, which stay in matmul_f16.cuh, and must not pay for the
/// kernel bodies or the 24 instantiations each element type expands to.

#pragma once

#include "moe_plan.cuh"

#include "gemm_common.cuh"
#include "matmul_f16.cuh"
#include "matmul_f16_host.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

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
    switch (epi.type) {
    case EpilogueActivateType::None:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::None>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::Relu:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::Relu>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::Gelu:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::Gelu>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::GeluExact:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::GeluExact>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::HardSwish:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::HardSwish>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::Silu:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::Silu>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::Sigmoid:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::Sigmoid>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::Relu6:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::Relu6>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::Tanh:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::Tanh>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::LeakyRelu:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::LeakyRelu>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    case EpilogueActivateType::Elu:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::Elu>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    default:
        f16_gemm_writeback<S, Elem, AccRead, EpilogueTag::Generic>(
            p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, epi, acc);
        break;
    }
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

/// Add the local f16 accumulator into the f16 chunk plane and zero it. The
/// first chunk of a tile stores; later ones read-add-write, so the plane needs
/// no zeroing pass. This is the CPU backend's k-block accumulation on the
/// tensor core: each chunk starts at zero, the destination holds the total.
///
/// The writes stop at this block's own origin: a tile moved back to end on the
/// operand recomputes its neighbour's cells, and the plane, like C, gets one
/// writer a cell. That is what lets the move run under a split.
template <class S>
__device__ __forceinline__ void f16_acc16_flush16(const uint32_t (&acc)[S::MA][S::NA][2],
                                                  __half* plane, int64_t ld, int m0, int n0,
                                                  int M, int N, int m_own0, int n_own0, int lane,
                                                  bool first)
{
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    // The pair store needs a 4 B-aligned slot: an odd pitch (or an odd batch
    // offset) puts a row's columns on 2 B strides, and then only scalars are
    // legal.
    const bool pair4 = (ld % 2) == 0 && (reinterpret_cast<uintptr_t>(plane) % 4) == 0;
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int gm = m0 + i * 16 + cm;
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int gn = n0 + j * 8 + cn;
            if (gn < n_own0) {
                continue;
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = gm + rr * 8;
                if (row >= M || row < m_own0) {
                    continue;
                }
                const uint32_t bits = acc[i][j][rr];
                __half* const r = plane + int64_t(row) * ld;
                if (pair4 && gn + 1 < N) {
                    __half2* const dst = reinterpret_cast<__half2*>(r + gn);
                    const __half2 v = *reinterpret_cast<const __half2*>(&bits);
                    *dst = first ? v : __hadd2(*dst, v);
                } else {
                    for (int cc = 0; cc < 2 && gn + cc < N; ++cc) {
                        const __half v = __ushort_as_half(
                            uint16_t(cc == 0 ? bits : (bits >> 16)));
                        r[gn + cc] = first ? v : __hadd(r[gn + cc], v);
                    }
                }
            }
        }
    }
}

/// The split's variant: the f32 plane is the accumulator, so the chunk sums add
/// exactly and the reduce pass sees one plane per split, as before.
template <class S>
__device__ __forceinline__ void f16_acc16_flush32(const uint32_t (&acc)[S::MA][S::NA][2],
                                                  float* plane, int m0, int n0, int M, int N,
                                                  int m_own0, int n_own0, int lane, bool first)
{
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int gm = m0 + i * 16 + cm;
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int gn = n0 + j * 8 + cn;
            if (gn < n_own0) {
                continue;
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = gm + rr * 8;
                // The column test is not optional: a tile wider than N would
                // otherwise land its out-of-range columns on the next row.
                if (row >= M || row < m_own0 || gn >= N) {
                    continue;
                }
                const uint32_t bits = acc[i][j][rr];
                float* const p = plane + int64_t(row) * N + gn;
                const float v0 = __half2float(__ushort_as_half(uint16_t(bits)));
                const float v1 = __half2float(__ushort_as_half(uint16_t(bits >> 16)));
                p[0] = first ? v0 : p[0] + v0;
                if (gn + 1 < N) {
                    p[1] = first ? v1 : p[1] + v1;
                }
            }
        }
    }
}

/// The split plane, in whichever width the call asked for: the f16 engine's
/// accumulator is a packed half sum already, so the narrow plane stores those
/// bits as they are and the reduce widens each one before adding. `p16` comes
/// from the parameter block, which keeps one instantiation serving both.
template <class S>
__device__ __forceinline__ void f16_flush_plane(const uint32_t (&acc)[S::MA][S::NA][2],
                                                float* plane, bool p16, int m0, int n0, int M,
                                                int N, int m_own0, int n_own0, int lane,
                                                bool first)
{
    if (p16) {
        f16_acc16_flush16<S>(acc, reinterpret_cast<__half*>(plane), N, m0, n0, M, N, m_own0,
                             n_own0, lane, first);
    } else {
        f16_acc16_flush32<S>(acc, plane, m0, n0, M, N, m_own0, n_own0, lane, first);
    }
}

/// The pending (already loaded) k step, issued where a chunk fold ends so the
/// f16 sum about to be flushed is complete.
template <class S, class Elem>
__device__ __forceinline__ void f16_mma_pending(uint32_t (&acc)[S::MA][S::NA][2],
                                                const uint32_t (&pA)[S::MA][4],
                                                const uint32_t (&pB)[S::NA][2], bool& have)
{
    if (!have) {
        return;
    }
#pragma unroll
    for (int i = 0; i < S::MA; ++i)
#pragma unroll
        for (int j = 0; j < S::NA; ++j) f16_mma_acc16<Elem>(acc[i][j], pA[i], pB[j]);
    have = false;
}

/// The staged accumulator epilogue of the pipelined rows. The direct writeback
/// keeps the half accumulator live through twelve tag bodies of unrolled
/// element stores, and the profiler read that as the kernel's problem: 255
/// registers, a half accumulator spilled to local memory at 1/32 of a sector
/// per access, and global stores half-filling their sectors. Staging the
/// accumulator into the (now dead) panel buffer ends its register live range
/// before the epilogue arithmetic starts, and draining eight elements at a
/// time turns the scattered stores into 16 B runs.
template <class S> constexpr int f16_stage_rows()
{
    constexpr int kFit = S::kPanelHalves / S::BN;
    constexpr int kRows = kFit >= S::BM ? S::BM : (kFit / 64) * 64;
    static_assert(kRows > 0, "the panel buffer must hold a staging phase");
    return kRows;
}

/// `[row][col]` halves inside one staging phase, chunk-XORed so the eight-half
/// drain read stays inside one span of a row.
template <class S> __device__ __forceinline__ int f16_stage_offset(int row, int col)
{
    constexpr int kMask = (S::BN / 8) >= 8 ? 7 : ((S::BN / 8) - 1);
    const int chunk = (col >> 3) ^ (row & kMask);
    return row * S::BN + (chunk << 3) + (col & 7);
}

template <class S, class Elem>
__device__ __forceinline__ void f16_stage_acc(Elem* const stage, int warp_m, int warp_n, int lane,
                                              const uint32_t (&acc)[S::MA][S::NA][2], int r0, int r1)
{
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    const int em0 = warp_m * S::WM, en0 = warp_n * S::WN;
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int em = em0 + i * 16 + cm;
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int en = en0 + j * 8 + cn;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int er = em + rr * 8;
                if (er < r0 || er >= r1) {
                    continue;
                }
                *reinterpret_cast<uint32_t*>(&stage[f16_stage_offset<S>(er - r0, en)]) =
                    acc[i][j][rr];
            }
        }
    }
}

/// Two packed half pairs added in the accumulator's own precision.
__device__ __forceinline__ uint32_t f16_hadd2_bits(uint32_t a, uint32_t b)
{
    const __half2 va = *reinterpret_cast<const __half2*>(&a);
    const __half2 vb = *reinterpret_cast<const __half2*>(&b);
    const __half2 r = __hadd2(va, vb);
    return *reinterpret_cast<const uint32_t*>(&r);
}

/// The chunk fold's store, staged the same way the epilogue's is: the
/// accumulator goes through the (dead) panel buffer and leaves in 16 B runs of
/// eight halves, instead of the fragment's scattered 4 B pairs. A fold's whole
/// cost was this write and its read-modify-write partner: 1370x768x3072 cut
/// three ways paid 34% on 4 B stores at half a sector each, and cuBLAS pays
/// nothing for the same three sums. The runs stay in the cache (no `.cs`): the
/// epilogue reads them back.
///
/// That round trip is two destination-sized DRAM traversals and nothing else:
/// at a fixed grid the fold's cost is flat in K and matches 2 * M * N * 2 bytes
/// at ~350 GB/s (2048^2 pays the same 48 us from K = 1024 to 4096). Keeping
/// the plane in L2 was tried and lost -- an evict-last policy alone changed
/// nothing, and the device set-aside that makes the policy bite starved the
/// panels for 13% at 2048^2 -- so the only reduction available was to stop
/// folding the last segment.
template <class S>
__device__ __forceinline__ void f16_plane_drain(const __half* const stage, __half* const plane,
                                                int64_t ld, int m_tile, int n_tile, int m_own0,
                                                int n_own0, int M, int N, int r0, int r1,
                                                bool first, int tid)
{
    const bool vec16 = (ld % 8) == 0;
    const bool vec4 = !vec16 && (ld % 2) == 0;
    const int vecs = (r1 - r0) * S::kNChunks;
    for (int idx = tid; idx < vecs; idx += S::threads) {
        const int rl = idx / S::kNChunks;
        const int c = idx - rl * S::kNChunks;
        const int gr = m_tile + r0 + rl;
        const int gc0 = n_tile + c * 8;
        // Only this block's own cells: a moved-back tile recomputes the cells
        // the previous one already owns, and a later fold adds into the plane,
        // so a second writer would double them.
        if (gr >= M || gr < m_own0 || gc0 < n_own0) {
            continue;
        }
        const uint4 raw = *reinterpret_cast<const uint4*>(&stage[f16_stage_offset<S>(rl, c * 8)]);
        __half* const dst = plane + int64_t(gr) * ld + gc0;
        if (vec16 && gc0 + 8 <= N) {
            uint4 out = raw;
            if (!first) {
                const uint4 pre = *reinterpret_cast<const uint4*>(dst);
                out.x = f16_hadd2_bits(raw.x, pre.x);
                out.y = f16_hadd2_bits(raw.y, pre.y);
                out.z = f16_hadd2_bits(raw.z, pre.z);
                out.w = f16_hadd2_bits(raw.w, pre.w);
            }
            *reinterpret_cast<uint4*>(dst) = out;
        } else if (vec4 && gc0 + 2 <= N) {
            for (int t = 0; t < 4 && gc0 + 2 * t + 2 <= N; ++t) {
                const uint32_t v = (&raw.x)[t];
                uint32_t* const d2 = reinterpret_cast<uint32_t*>(dst + 2 * t);
                *d2 = first ? v : f16_hadd2_bits(v, *d2);
            }
        } else {
            for (int t = 0; t < 8 && gc0 + t < N; ++t) {
                // `t` walks halves, two to a word: a word stride of four here
                // read the first pair for every column, which only an odd
                // plane pitch (an N no 8 B vector can hold) ever reaches.
                const uint32_t bits = (&raw.x)[t >> 1];
                const __half v = __ushort_as_half(uint16_t((bits >> (16 * (t & 1))) & 0xffffu));
                dst[t] = first ? v : __hadd(dst[t], v);
            }
        }
    }
}

template <class S, class Elem, EpilogueTag Tag>
__device__ __forceinline__ void f16_drain_stage(const F16Params& p, const Elem* const stage,
                                                int m_tile, int n_tile, Elem* const C,
                                                const GemmEpilogue& epi, const __half* plane,
                                                int r0, int r1, int M, int N, int tid)
{
    const int vecs = (r1 - r0) * S::kNChunks;
    const int cw = (p.ldc % 8) == 0 ? 16 : (p.ldc % 4) == 0 ? 8 : (p.ldc % 2) == 0 ? 4 : 0;
    // One 16 B read covers the eight halves whenever the plane's pitch allows
    // it: eight scalar halves per element chunk kept a store-then-load chain in
    // the drain that the wide load does not.
    const bool plane16 = plane != nullptr && (N % 8) == 0;
    // The beta and residual addends take the same width as the store: eight
    // halves an element chunk, read as one 16 B vector when the pitch allows
    // it. A `residual` row is `m * e.ldr`, the beta term is C itself.
    const bool old16 = (p.ldc % 8) == 0;
    const bool res16 = epi.residual != nullptr && (epi.ldr % 8) == 0;
    const int own_m = f16_own_origin(m_tile, S::BM);
    const int own_n = f16_own_origin(n_tile, S::BN);
    for (int idx = tid; idx < vecs; idx += S::threads) {
        const int rl = idx / S::kNChunks;
        const int c = idx - rl * S::kNChunks;
        const int gr = m_tile + r0 + rl;
        if (gr >= M || gr < own_m) {
            continue;
        }
        static_assert(std::is_same_v<Elem, __half>, "the staged drain is the f16 path");
        const int gc0 = n_tile + c * 8;
        if (gc0 < own_n) {
            continue;
        }
        const uint4 raw = *reinterpret_cast<const uint4*>(&stage[f16_stage_offset<S>(rl, c * 8)]);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        Elem* const dst = C + int64_t(gr) * p.ldc;
        const bool wide = gc0 + 8 <= N;
        float v[8];
        if (plane != nullptr) {
            const __half* const src = plane + int64_t(gr) * N + gc0;
            if (plane16 && wide) {
                const uint4 q = *reinterpret_cast<const uint4*>(src);
                const uint32_t pw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    v[t] = __half2float(__ushort_as_half(
                        uint16_t((pw[t >> 1] >> (16 * (t & 1))) & 0xffffu)));
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    v[t] = (gc0 + t < N) ? __half2float(src[t]) : 0.0f;
                }
            }
        }
        uint4 oldv{}, resv{};
        if (epi.beta != 0.0f && old16 && wide) {
            oldv = *reinterpret_cast<const uint4*>(dst + gc0);
        }
        if (epi.residual != nullptr && res16 && wide) {
            resv = *reinterpret_cast<const uint4*>(
                static_cast<const Elem*>(epi.residual) + int64_t(gr) * epi.ldr + gc0);
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int gc = gc0 + t;
            float f = __half2float(
                __ushort_as_half(uint16_t((w[t >> 1] >> (16 * (t & 1))) & 0xffffu)));
            if (plane != nullptr) {
                f += v[t];
            }
            float old_c = 0.0f;
            if (epi.beta != 0.0f) {
                old_c = (old16 && wide)
                            ? __half2float(__ushort_as_half(uint16_t(
                                  (((&oldv.x)[t >> 1]) >> (16 * (t & 1))) & 0xffffu)))
                            : ((gc < N) ? gemm_epilogue_load<Elem>(dst, gc) : 0.0f);
            }
            float resid = 0.0f;
            if (epi.residual != nullptr) {
                resid = (res16 && wide)
                            ? __half2float(__ushort_as_half(uint16_t(
                                  (((&resv.x)[t >> 1]) >> (16 * (t & 1))) & 0xffffu)))
                            : ((gc < N) ? gemm_epilogue_load<Elem>(
                                              static_cast<const Elem*>(epi.residual),
                                              int64_t(gr) * epi.ldr + gc)
                                        : 0.0f);
            }
            v[t] = (gc < N) ? gemm_epilogue_value<Elem, Tag>(epi, f, gr, gc, old_c, resid) : 0.0f;
        }
        if (gc0 + 8 <= N && cw != 0) {
            if (cw == 16) {
                const uint4 o{gemm_pack2<Elem>(v[0], v[1]), gemm_pack2<Elem>(v[2], v[3]),
                              gemm_pack2<Elem>(v[4], v[5]), gemm_pack2<Elem>(v[6], v[7])};
                f16_st_cs16(dst + gc0, o);
            } else if (cw == 8) {
                f16_st_cs8(dst + gc0,
                           uint2{gemm_pack2<Elem>(v[0], v[1]), gemm_pack2<Elem>(v[2], v[3])});
                f16_st_cs8(dst + gc0 + 4,
                           uint2{gemm_pack2<Elem>(v[4], v[5]), gemm_pack2<Elem>(v[6], v[7])});
            } else {
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    f16_st_cs4(dst + gc0 + t, gemm_pack2<Elem>(v[t], v[t + 1]));
                }
            }
        } else {
            for (int t = 0; t < 8 && gc0 + t < N; ++t) {
                dst[gc0 + t] = gemm_from_float<Elem>(v[t]);
            }
        }
    }
}

/// The pipelined rows' finish: barrier, then per staging phase {stage, barrier,
/// drain by tag, barrier}. The first barrier retires every warp's last
/// ldmatrix before the panels become the staging buffer.
template <class S, class Elem>
__device__ __forceinline__ void f16_gemm_finish_pipe(const F16Params& p, Elem* const smem,
                                                     int m_tile, int n_tile, int warp_m,
                                                     int warp_n, int lane, Elem* const C, int batch,
                                                     const uint32_t (&acc)[S::MA][S::NA][2],
                                                     const __half* plane)
{
    // The ring may still be filling the panels this function is about to use
    // as its staging buffer: retire those groups first.
    cp_async_wait_group<0>();
    __syncthreads();
    GemmEpilogue epi =
        gemm_epilogue_for_batch<Elem>(p.epi, p.bsize, p.r_bstr, p.batch_rank, batch);
    epi.fast_math = true;
    const int M = int(p.m), N = int(p.n);
    const int tid = int(threadIdx.x);
    constexpr int kStageRows = f16_stage_rows<S>();
    Elem* const stage = smem;
    // The exact-GELU table, staged beside the accumulator: 8 KB in the panel
    // buffer's tail, which the drain phases never reach. A warp's scattered
    // indices gather through shared memory instead of waiting on a line, and
    // the first phase's barrier publishes it. A tile whose staging fills the
    // buffer (only the 256x256 megatile does) keeps the global table.
    constexpr int kLutHalves = 1024 * 4;
    constexpr bool kLutFits = S::kPanelHalves - kStageRows * S::BN >= kLutHalves;
    if constexpr (kLutFits) {
        if (epi.type == EpilogueActivateType::GeluExact && epi.act_lut != nullptr) {
            float2* const lut = reinterpret_cast<float2*>(smem + (S::kPanelHalves - kLutHalves));
            for (int i = tid; i < 1024; i += S::threads) {
                lut[i] = __ldg(epi.act_lut + i);
            }
            epi.act_lut = lut;
        }
    }
    for (int r0 = 0; r0 < S::BM; r0 += kStageRows) {
        const int r1 = (r0 + kStageRows < S::BM) ? r0 + kStageRows : S::BM;
        f16_stage_acc<S, Elem>(stage, warp_m, warp_n, lane, acc, r0, r1);
        __syncthreads();
        switch (epi.type) {
        case EpilogueActivateType::None:
            f16_drain_stage<S, Elem, EpilogueTag::None>(p, stage, m_tile, n_tile, C, epi, plane,
                                                        r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::Relu:
            f16_drain_stage<S, Elem, EpilogueTag::Relu>(p, stage, m_tile, n_tile, C, epi, plane,
                                                        r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::Gelu:
            f16_drain_stage<S, Elem, EpilogueTag::Gelu>(p, stage, m_tile, n_tile, C, epi, plane,
                                                        r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::GeluExact:
            f16_drain_stage<S, Elem, EpilogueTag::GeluExact>(p, stage, m_tile, n_tile, C, epi,
                                                             plane, r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::HardSwish:
            f16_drain_stage<S, Elem, EpilogueTag::HardSwish>(p, stage, m_tile, n_tile, C, epi,
                                                             plane, r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::Silu:
            f16_drain_stage<S, Elem, EpilogueTag::Silu>(p, stage, m_tile, n_tile, C, epi, plane,
                                                        r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::Sigmoid:
            f16_drain_stage<S, Elem, EpilogueTag::Sigmoid>(p, stage, m_tile, n_tile, C, epi,
                                                           plane, r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::Relu6:
            f16_drain_stage<S, Elem, EpilogueTag::Relu6>(p, stage, m_tile, n_tile, C, epi, plane,
                                                         r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::Tanh:
            f16_drain_stage<S, Elem, EpilogueTag::Tanh>(p, stage, m_tile, n_tile, C, epi, plane,
                                                        r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::LeakyRelu:
            f16_drain_stage<S, Elem, EpilogueTag::LeakyRelu>(p, stage, m_tile, n_tile, C, epi,
                                                             plane, r0, r1, M, N, tid);
            break;
        case EpilogueActivateType::Elu:
            f16_drain_stage<S, Elem, EpilogueTag::Elu>(p, stage, m_tile, n_tile, C, epi, plane,
                                                       r0, r1, M, N, tid);
            break;
        default:
            f16_drain_stage<S, Elem, EpilogueTag::Generic>(p, stage, m_tile, n_tile, C, epi,
                                                           plane, r0, r1, M, N, tid);
            break;
        }
        __syncthreads();
    }
}

/// The pipelined k tile itself is `f16_acc16_pipe_tile_u32` in matmul_f16.cuh:
/// the deep rows run it at this tile's two k steps, and the conv gathers at four
/// (`S::kKSteps`), so the protocol lives with the fragments rather than here.

/// The 16-bit GEMM body: per-warp value tile from `S`, cp.async ring, swizzled
/// panels. `AccT` picks the arithmetic: f16 elements accumulate in the tensor
/// core's f16 form (twice the rate on GA10x), with the chunked fold bounding
/// the running-sum rounding; bf16 has only the f32-accumulate opcode and keeps
/// a float sum all the way through its epilogue. The two never share an
/// accumulator: `f16_gemm_kernel` names the half body, `bf16_gemm_kernel` the
/// float one. `Pipe` is the cross-tile fragment pipeline, taken by the deep
/// tiles: it is what keeps the tensor pipe busy through the per-tile barrier.
/// `blk_m_in`/`blk_n_in` name the tile explicitly for a grouped launch — the
/// MoE entry walks an expert's m tiles in one block, so its coordinates are not
/// blockIdx's. They also switch the strip raster off: a remapped coordinate
/// would move the tile the caller named.
template <class S, class Elem, bool TransA, bool TransB, class AccT, bool Pipe = false,
          bool Fold = false>
__device__ __forceinline__ void f16_gemm_body(const F16Params& p, int blk_m_in = -1,
                                              int blk_n_in = -1)
{
    constexpr int BM = S::BM, BN = S::BN, BK = S::BK, ST = S::stages;
    constexpr int MA = S::MA, NA = S::NA;
    constexpr int LDA = S::LDA;
    constexpr bool Acc16 = std::is_same_v<AccT, __half>;

    // One buffer for both phases: the panels until the k loop ends, the staging
    // buffer after it. The loop's closing barrier is what makes the hand-off
    // legal without a second block of shared memory. Dynamic rather than static,
    // so one launch path covers every tile: the host does the opt-in once and
    // passes the size it computed from the very same constant the kernel
    // indexes with.
    extern __shared__ __align__(16) unsigned char f16_smem_raw[];
    Elem* const smem = reinterpret_cast<Elem*>(f16_smem_raw);
    Elem* const sAbase = smem;
    Elem* const sBbase = smem + ST * BM * LDA;
    // The panels as shared-window byte addresses: the ring's stage and the k
    // step then cost an add each, the way the fill already addresses them.
    const uint32_t sA_u32 = smem_addr_u32(sAbase);
    const uint32_t sB_u32 = smem_addr_u32(sBbase);

    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;
    // The swizzled half of every ldmatrix address is the same for the whole
    // mainloop; only the stage and the k step move. Resolved once here, so the
    // k loop's ldmatrix addressing is an add and an XOR per panel.
    const F16LaneOff<S, TransA, TransB> lane_off =
        f16_lane_off<S, TransA, TransB>(warp_m, warp_n, lane);
    // L2 rasterization: the CTAs of one strip walk n before m, so the strip's
    // B panels are the ones still in the cache (the f32 engine's scheme).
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
    const int M = int(p.m), N = int(p.n), K = int(p.k);
    // A tile that would end past the operand is moved back to end on the
    // operand's last row (column) instead of being clipped copy by copy: the
    // panel fill then stays whole and affine everywhere, and the strip the
    // move overlaps with the previous tile is written twice with identical
    // bits (same products, same k order). Two features cannot take a second
    // writer -- beta's read-modify-write of C, and the chunk fold's flush,
    // whose later chunks add into the plane -- so the move waits for both.
    // The fold no longer blocks the shift: an edge tile is moved back to end on
    // the operand, and the rows the move overlaps with the previous tile are
    // computed again (same products, same k order) but written to the plane
    // only inside this block's own range. Without that, an edge CTA falls back
    // to the predicated fill and, in a one-wave grid, sets the kernel's time
    // (1370x768x3072 +20%).
    //
    // beta no longer blocks it either, and the same mask frees it: the epilogue
    // reads C and writes it only for the cells this block owns, so the previous
    // tile's half of the move is neither read nor written here. A split's plane
    // flush carries the mask too (`f16_own_origin` again), which is what the
    // move needs from a second writer. Worth 20% on a ragged 1370-row product's
    // beta arm, and 44% on 197x768x3072's. The alignment tests below are the
    // move's only remaining condition.
    constexpr bool can_shift = true;
    // A transposed A carries its 16 B copies along m, so its start is bound to
    // eight halves too; the row-major A copies along k and takes any row.
    const bool m_align = !TransA || ((M - BM) % 8) == 0;
    const int m_tile =
        (can_shift && m_align && M >= BM && blk_m * BM + BM > M) ? M - BM : blk_m * BM;
    // The column direction also has to land on an eight-half bound: the
    // epilogue's 16 B stores and the n-major panel's 16 B copies are addressed
    // from `n_tile`, and a shifted start that is not a multiple of eight puts
    // them off alignment (the row direction has no such constraint).
    const int n_tile = (can_shift && N >= BN && blk_n * BN + BN > N && (N - BN) % 8 == 0)
                           ? N - BN
                           : blk_n * BN;
    // A grouped launch's m grid is the route count's upper bound -- the host
    // does not know each expert's row count -- so a tile that starts past this
    // expert's rows owns nothing. The plain grid never reaches this.
    if (m_tile >= M) {
        return;
    }
    // This block's own slice of the product: the moved-back tile overhangs the
    // previous one, and only the cells past this origin belong to this block
    // when the accumulator is written to a plane.
    const int m_own0 = blk_m * BM;
    const int n_own0 = blk_n * BN;
    const int k_tiles = (K + BK - 1) / BK;
    // Split-K: blockIdx.z picks a proportional k-tile range. The tile grid alone
    // leaves a shallow product a fraction of the machine, and there is no third
    // axis left to cut.
    const int bsz = int(p.batch > 0 ? p.batch : 1);
    const int splits = int(gridDim.z) / bsz;
    const int batch = int(blockIdx.z) / splits;
    const int split = int(blockIdx.z) - batch * splits;
    const int kt_begin = int(int64_t(k_tiles) * split / splits);
    const int kt_end = int(int64_t(k_tiles) * (split + 1) / splits);
    if (kt_begin >= kt_end) {
        return;
    }

    // Batch offsets resolved once; a broadcast axis carries stride 0.
    const Elem* const A =
        static_cast<const Elem*>(p.a) + dense_batch_offset(p.bsize, p.a_bstr, p.batch_rank, batch);
    const Elem* const B =
        static_cast<const Elem*>(p.b) + dense_batch_offset(p.bsize, p.b_bstr, p.batch_rank, batch);
    Elem* const C =
        static_cast<Elem*>(p.c) + dense_batch_offset(p.bsize, p.c_bstr, p.batch_rank, batch);

    // gmem -> smem: one 16 B vector per thread per pass. A k row is BK/8 vectors
    // wide, so a pass covers threads/(BK/8) rows and the panel takes BM divided
    // by that many passes. B arrives transposed, so both panels are [rows][k].
    constexpr int kVecPerRow = S::kVecPerRow;
    constexpr int kRowsPerPass = S::kRowsPerPass;
    const int vrow = tid / kVecPerRow;
    const int vcol = (tid % kVecPerRow) * 8;
    // m-major A: one 8-wide vector of every `mRowStep`-th k row.
    constexpr int kMVecPerRow = BM / 8;
    constexpr int mRowStep = S::threads / kMVecPerRow;
    const int mCol = (tid % kMVecPerRow) * 8;
    const int mRow0 = tid / kMVecPerRow;

    constexpr int kNVec = BN / 8; // 16 B vectors along one B row of the NN panel
    // One call is one committed group, whether or not it copies anything: the
    // wait's group count has to stay uniform when a split runs dry near its end.
    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        Elem* const sA = sAbase + stage * S::kAMax;
        Elem* const sB = sBbase + stage * S::kBMax;
        // Interior tiles need no bounds test at all; the per-vector tests were
        // what took 13% off the f32 sibling until they were split out here.
        const bool kFull = k0 + BK <= K;
        const bool aFull = kFull && m_tile + BM <= M;
        const bool bFull = kFull && n_tile + BN <= N;
        if constexpr (!TransB) {
            // B arrives `[k][n]`: a vector is eight consecutive n of one k row
            // -- or four, or two, when the row pitch only meets the 8 B or 4 B
            // bound. The copy is still async and the warp's addresses are still
            // consecutive, which is what the scalar path below loses.
            if (bFull && p.bvec == 16) {
                for (int i = tid; i < BK * kNVec; i += S::threads) {
                    const int kr = i / kNVec;
                    const int nv = i - kr * kNVec;
                    f16_cp_async_cg16(&sB[f16_swz_n<S>(kr, nv * 8)],
                                    B + int64_t(k0 + kr) * p.ldb + n_tile + nv * 8);
                }
            } else if (bFull && p.bvec == 8) {
                constexpr int kNB = BN / 4;
                for (int i = tid; i < BK * kNB; i += S::threads) {
                    const int kr = i / kNB;
                    const int nv = (i - kr * kNB) * 4;
                    cp_async_ca_8B(&sB[f16_swz_n<S>(kr, nv)],
                                   B + int64_t(k0 + kr) * p.ldb + n_tile + nv);
                }
            } else if (bFull && p.bvec == 4) {
                constexpr int kNB = BN / 2;
                for (int i = tid; i < BK * kNB; i += S::threads) {
                    const int kr = i / kNB;
                    const int nv = (i - kr * kNB) * 2;
                    cp_async_ca_4B(&sB[f16_swz_n<S>(kr, nv)],
                                   B + int64_t(k0 + kr) * p.ldb + n_tile + nv);
                }
            } else
                for (int i = tid; i < BK * kNVec; i += S::threads) {
                    const int kr = i / kNVec;
                    const int nv = i - kr * kNVec;
                    const int kk = k0 + kr;
                    const int nn = n_tile + nv * 8;
                    if (p.bvec == 16 && kk < K && nn + 8 <= N) {
                        f16_cp_async_cg16(&sB[f16_swz_n<S>(kr, nv * 8)],
                                        B + int64_t(kk) * p.ldb + nn);
                    } else {
                        for (int t = 0; t < 8; ++t) {
                            sB[f16_swz_n<S>(kr, nv * 8 + t)] =
                                (kk < K && nn + t < N) ? B[int64_t(kk) * p.ldb + nn + t] :
                                                         gemm_zero<Elem>();
                        }
                    }
                }
        }
        if constexpr (!TransA) {
            if (aFull && p.avec == 16) {
#pragma unroll
                for (int r = 0; r < BM / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    f16_cp_async_cg16(&sA[f16_swz<S>(row, vcol)],
                                    A + int64_t(m_tile + row) * p.lda + k0 + vcol);
                }
            } else if (aFull && p.avec == 8) {
                constexpr int kNA = BK / 4;
                for (int i = tid; i < BM * kNA; i += S::threads) {
                    const int row = i / kNA;
                    const int kk = (i - row * kNA) * 4;
                    cp_async_ca_8B(&sA[f16_swz<S>(row, kk)],
                                   A + int64_t(m_tile + row) * p.lda + k0 + kk);
                }
            } else if (aFull && p.avec == 4) {
                constexpr int kNA = BK / 2;
                for (int i = tid; i < BM * kNA; i += S::threads) {
                    const int row = i / kNA;
                    const int kk = (i - row * kNA) * 2;
                    cp_async_ca_4B(&sA[f16_swz<S>(row, kk)],
                                   A + int64_t(m_tile + row) * p.lda + k0 + kk);
                }
            } else {
#pragma unroll
                for (int r = 0; r < BM / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    const int am = m_tile + row;
                    if (p.avec == 16 && am < M && k0 + vcol + 8 <= K) {
                        f16_cp_async_cg16(&sA[f16_swz<S>(row, vcol)],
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
            // A arrives `[k][m]`: a vector is eight consecutive m of one k row,
            // and the panel keeps that order, so the copy stays async.
            for (int kr = mRow0; kr < BK; kr += mRowStep) {
                const int kk = k0 + kr;
                const int gm = m_tile + mCol;
                if (p.avec == 16 && (aFull || (kk < K && gm + 8 <= M))) {
                    f16_cp_async_cg16(&sA[f16_swz_t<S>(kr, mCol)], A + int64_t(kk) * p.lda + gm);
                } else {
                    for (int t = 0; t < 8; ++t) {
                        sA[f16_swz_t<S>(kr, mCol + t)] = (kk < K && gm + t < M) ?
                                                                A[int64_t(kk) * p.lda + gm + t] :
                                                                gemm_zero<Elem>();
                    }
                }
            }
        }
        // The two panels are not the same height: a CTA wider than it is tall
        // (128x256) has twice the B rows of A, so each panel walks its own.
        if constexpr (TransB) {
            if (bFull && p.bvec == 16) {
#pragma unroll
                for (int r = 0; r < BN / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    f16_cp_async_cg16(&sB[f16_swz<S>(row, vcol)],
                                    B + int64_t(n_tile + row) * p.ldb + k0 + vcol);
                }
            } else
#pragma unroll
                for (int r = 0; r < BN / kRowsPerPass; ++r) {
                    const int row = vrow + r * kRowsPerPass;
                    const int an = n_tile + row;
                    if (p.bvec == 16 && an < N && k0 + vcol + 8 <= K) {
                        f16_cp_async_cg16(&sB[f16_swz<S>(row, vcol)],
                                        B + int64_t(an) * p.ldb + k0 + vcol);
                    } else {
                        for (int t = 0; t < 8; ++t) {
                            sB[f16_swz<S>(row, vcol + t)] =
                                (an < N && k0 + vcol + t < K) ?
                                    B[int64_t(an) * p.ldb + k0 + vcol + t] :
                                    gemm_zero<Elem>();
                        }
                    }
                }
        }
        cp_async_commit_group();
    };

    // The whole-tile fill: the same panels, with no bounds test and no vector
    // width test. Only the hot arm of the loop below calls it, and that arm is
    // entered only when every panel the split touches is whole (`fast_fill`).
    auto fill_full = [&](int kt, int stage) {
        const int k0 = kt * BK;
        Elem* const sA = sAbase + stage * S::kAMax;
        Elem* const sB = sBbase + stage * S::kBMax;
        if constexpr (!TransB) {
            // A fixed trip count, not `i < BK * kNVec`: the whole-tile fill only
            // runs where every vector is copied, and an unrolled body folds the
            // index split into shifts. The guarded loop above keeps the
            // running condition.
            constexpr int kBTrip = BK * kNVec / S::threads;
            static_assert(BK * kNVec % S::threads == 0, "the n-major fill must divide the threads");
#pragma unroll
            for (int t = 0; t < kBTrip; ++t) {
                const int i = tid + t * S::threads;
                const int kr = i / kNVec;
                const int nv = i - kr * kNVec;
                f16_cp_async_cg16(&sB[f16_swz_n<S>(kr, nv * 8)],
                                  B + int64_t(k0 + kr) * p.ldb + n_tile + nv * 8);
            }
        }
        // Every copy stays affine in `r`: the edge tile is whole because its
        // origin was moved back (see the tile origins above), and the rows the
        // move overlaps with the previous tile are written twice with
        // identical bits. Clamping the row here instead cost a select per copy
        // and broke ptxas's address strength reduction: 2-6% on a full square,
        // and a separate edge arm inside the fill measured worse still.
        if constexpr (!TransA) {
#pragma unroll
            for (int r = 0; r < BM / kRowsPerPass; ++r) {
                const int row = vrow + r * kRowsPerPass;
                f16_cp_async_cg16(&sA[f16_swz<S>(row, vcol)],
                                  A + int64_t(m_tile + row) * p.lda + k0 + vcol);
            }
        } else {
            constexpr int kATrip = BK / mRowStep;
            static_assert(BK % mRowStep == 0, "the m-major fill must divide the stage depth");
#pragma unroll
            for (int t = 0; t < kATrip; ++t) {
                const int kr = mRow0 + t * mRowStep;
                f16_cp_async_cg16(&sA[f16_swz_t<S>(kr, mCol)],
                                  A + int64_t(k0 + kr) * p.lda + m_tile + mCol);
            }
        }
        if constexpr (TransB) {
#pragma unroll
            for (int r = 0; r < BN / kRowsPerPass; ++r) {
                const int row = vrow + r * kRowsPerPass;
                f16_cp_async_cg16(&sB[f16_swz<S>(row, vcol)],
                                  B + int64_t(n_tile + row) * p.ldb + k0 + vcol);
            }
        }
        cp_async_commit_group();
    };

    // bf16's f32 sum -- the f16 kernel never names it, so it is dead and sized
    // away there -- and the f16 half sums in the tensor core's own packed form
    // (`acc16`). The epilogue reads whichever its kernel writes; its arithmetic
    // (alpha, bias, clamp, activation) runs in f32 on both paths.
    float acc[MA][NA][4];
    uint32_t acc16[MA][NA][2];
    if constexpr (!Acc16) {
#pragma unroll
        for (int i = 0; i < MA; ++i)
#pragma unroll
            for (int j = 0; j < NA; ++j)
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    acc[i][j][t] = 0.0f;
                }
    }

    // The chunk plane this block accumulates into: its split's f32 plane, or
    // the single-pass f16 plane. Both are in device memory, so the CPU
    // backend's k-block scheme costs no registers.
    const int m0 = m_tile + warp_m * S::WM;
    const int n0 = n_tile + warp_n * S::WN;
    const int chunk_tiles = p.chunk_tiles;
    float* part = nullptr;
    __half* gacc = nullptr;
    if constexpr (Acc16) {
        f16_acc16_zero<S>(acc16);
        if (p.partial != nullptr) {
            // The plane's width is the call's: a half plane's base advances
            // by halves, not by floats, or every split past the first lands
            // past the end of what was allocated.
            const int64_t plane_m = p.split_plane_ld > 0 ? p.split_plane_ld : M;
            const int64_t off = (int64_t(batch) * splits + split) * plane_m * N;
            part = p.partial16 != 0
                       ? reinterpret_cast<float*>(reinterpret_cast<__half*>(p.partial) + off)
                       : p.partial + off;
        } else if (p.gacc != nullptr) {
            gacc = static_cast<__half*>(p.gacc) + int64_t(batch) * M * N;
        }
    }
    int since_flush = 0;
    bool flushed = false;

    // One k tile: the products, and the chunk fold on the f16 path.
    auto consume = [&](int kt) {
        const int stage = kt % ST;
        if constexpr (Acc16) {
            f16_gemm_tile_acc16_u32<S, Elem, TransA, TransB>(
                sA_u32 + uint32_t(stage * 2 * S::kAMax), sB_u32 + uint32_t(stage * 2 * S::kBMax),
                lane_off.a, lane_off.b, acc16);
            // A full chunk: hand its sum to the global accumulator and start
            // the f16 sum over from zero, exactly as the CPU backend does per
            // k block.
            if (chunk_tiles > 0 && ++since_flush == chunk_tiles) {
                if (part != nullptr) {
                    f16_flush_plane<S>(acc16, part, p.partial16 != 0, m0, n0, M, N, m_own0,
                                       n_own0, lane, !flushed);
                } else if (gacc != nullptr) {
                    f16_acc16_flush16<S>(acc16, gacc, N, m0, n0, M, N, m_own0, n_own0, lane,
                                         !flushed);
                }
                f16_acc16_zero<S>(acc16);
                since_flush = 0;
                flushed = true;
            }
        } else {
            f16_gemm_tile<S, Elem, TransA, TransB>(sAbase + stage * S::kAMax,
                                                   sBbase + stage * S::kBMax, warp_m, warp_n,
                                                   lane, acc);
        }
    };

    // Whether the split sees nothing but whole panels copied whole: that is the
    // condition for the branch-free fill. Those guards, evaluated once per k
    // tile, are what keeps the guarded arm's 64-bit index arithmetic alive
    // across the products -- the profiler's top stall sites are the fill's
    // address chain reloading exactly those spilled values.
    // The whole-tile fill: the origin shift above makes every tile whole
    // whenever it can (M/N at least one tile, beta 0), so a 197-row product no
    // longer sends half its CTAs down the predicated arm -- that arm is 2-3x
    // the instructions and, in a one-wave grid, the slowest block sets the
    // kernel's time (1370x768x3072 +20%, 197x768x3072 +21%).
    const bool fast_fill = (K % BK) == 0 && m_tile + BM <= M && n_tile + BN <= N &&
                           p.avec == 16 && p.bvec == 16;

    // Prime every stage but one; the loop then keeps exactly ST groups in flight,
    // so `wait_group<ST-1>` retires precisely the tile about to be consumed. The
    // priming takes the guarded fill: a split can be shorter than the ring.
#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(kt_begin + t, (kt_begin + t) % ST);
    }
    if constexpr (Acc16 && Pipe) {
        // The pipelined body owns this instantiation: the plain mainloop below
        // is not compiled here, which is what keeps the tile's registers for
        // the pipeline's two fragment sets.
        //
        // A chunk fold lands here rather than in the plain rows: the deferral
        // only owes the fold the pending k step, which is issued first, so the
        // accuracy knob keeps the deep tile's speed (`cuda_f16_chunk` used to
        // route the whole product to the 64x64 rows). Splits and the fold are
        // exclusive -- f16_run gives a split the f32 plane instead.
        uint32_t qA[MA][4], qB[NA][2], pA[MA][4], pB[NA][2];
        bool have = false;
        int kt = kt_begin;
        // The last ST-1 priming slots fall past this split's end, where the
        // whole-tile fill would read out of range: those tiles take the
        // guarded fill, exactly as the plain loop's tail does.
        const int hot_end = kt_end - (ST - 1);
        if constexpr (Fold) {
            // The fold is a segment boundary in an outer loop, not a test in
            // the k loop: its plane, strides and address arithmetic never join
            // the hot loop's live ranges. As a test inside the loop it pushed
            // the fold variant to REG 255 with a stack spill and a third of the
            // chunk's cost was that spill, not the plane traffic.
            //
            // A segment ends by issuing the pending k step, adding the running
            // sum into the plane and zeroing it; the epilogue then stages the
            // accumulator and adds the plane, so nothing is counted twice. The
            // final segment folds nothing at all: the epilogue's add reads its
            // accumulator as it stands, and a fold would only write this
            // tile's cells out and read them back.
            const int seg = chunk_tiles > 0 ? chunk_tiles : (kt_end - kt_begin);
            for (int kb = kt_begin; kb < kt_end; kb += seg) {
                const int ke = (kb + seg < kt_end) ? kb + seg : kt_end;
                if (fast_fill) {
                    for (; kt < ke && kt < hot_end; ++kt) {
                        cp_async_wait_group<ST - 2>();
                        __syncthreads();
                        fill_full(kt + ST - 1, (kt + ST - 1) % ST);
                        const int stage = kt % ST;
                        f16_acc16_pipe_tile_u32<S, Elem, TransA, TransB>(
                            sA_u32 + uint32_t(stage * 2 * S::kAMax),
                            sB_u32 + uint32_t(stage * 2 * S::kBMax), lane_off.a, lane_off.b,
                            qA, qB, pA, pB, acc16, have);
                    }
                }
                for (; kt < ke; ++kt) {
                    cp_async_wait_group<ST - 2>();
                    __syncthreads();
                    fill(kt + ST - 1, (kt + ST - 1) % ST);
                    const int stage = kt % ST;
                    f16_acc16_pipe_tile_u32<S, Elem, TransA, TransB>(
                        sA_u32 + uint32_t(stage * 2 * S::kAMax),
                        sB_u32 + uint32_t(stage * 2 * S::kBMax), lane_off.a, lane_off.b, qA, qB,
                        pA, pB, acc16, have);
                }
                f16_mma_pending<S, Elem>(acc16, pA, pB, have);
                if (ke >= kt_end) {
                    // The last segment stays in the accumulator: the epilogue
                    // adds the plane to it under one float add, which is the
                    // same half sum the fold would have written back -- and
                    // the automatic cut is exactly two segments, so its fold
                    // was half this cost.
                    break;
                }
                // The fold, staged like the epilogue's store: the accumulator
                // goes through shared memory and leaves in 16 B runs instead
                // of the scattered 4 B pairs (which cost half a sector each --
                // most of the 34% a three-way cut used to pay on
                // 1370x768x3072). It stages into the stage this tile just
                // consumed: that panel is dead, its fill retired when the
                // tile was read, and the ring's next write to it comes at
                // tile kt+3 -- so the loop keeps its lookahead and nothing is
                // drained or primed again.
                // `kt` is the tile the loop stopped *before*; the stage the
                // last tile read is `kt - 1`'s.
                constexpr int kFoldRows = S::kAMax / S::BN;
                Elem* const fold_stage = sAbase + ((kt - 1) % ST) * S::kAMax;
                for (int r0 = 0; r0 < S::BM; r0 += kFoldRows) {
                    const int r1 = (r0 + kFoldRows < S::BM) ? r0 + kFoldRows : S::BM;
                    __syncthreads();
                    f16_stage_acc<S, Elem>(fold_stage, warp_m, warp_n, lane, acc16, r0, r1);
                    __syncthreads();
                    f16_plane_drain<S>(fold_stage, gacc, N, m_tile, n_tile, m_own0, n_own0, M, N,
                                       r0, r1, !flushed, int(threadIdx.x));
                }
                f16_acc16_zero<S>(acc16);
                flushed = true;
            }
        } else {
            if (fast_fill) {
                for (; kt < hot_end; ++kt) {
                    cp_async_wait_group<ST - 2>();
                    __syncthreads();
                    fill_full(kt + ST - 1, (kt + ST - 1) % ST);
                    const int stage = kt % ST;
                    f16_acc16_pipe_tile_u32<S, Elem, TransA, TransB>(
                        sA_u32 + uint32_t(stage * 2 * S::kAMax),
                        sB_u32 + uint32_t(stage * 2 * S::kBMax), lane_off.a, lane_off.b, qA, qB,
                        pA, pB, acc16, have);
                }
            }
            for (; kt < kt_end; ++kt) {
                cp_async_wait_group<ST - 2>();
                __syncthreads();
                fill(kt + ST - 1, (kt + ST - 1) % ST);
                const int stage = kt % ST;
                f16_acc16_pipe_tile_u32<S, Elem, TransA, TransB>(
                    sA_u32 + uint32_t(stage * 2 * S::kAMax),
                    sB_u32 + uint32_t(stage * 2 * S::kBMax), lane_off.a, lane_off.b, qA, qB, pA,
                    pB, acc16, have);
            }
            f16_mma_pending<S, Elem>(acc16, pA, pB, have);
        }
        if (part != nullptr) {
            // A split writes its one running sum to its f32 plane; the reduce
            // pass owns the epilogue. Splits touch the pipeline only here, so
            // the hot loop pays nothing for them.
            f16_flush_plane<S>(acc16, part, p.partial16 != 0, m0, n0, M, N, m_own0, n_own0,
                               lane, true);
            return;
        }
        // `plane` is a literal nullptr unless the fold is compiled in: handing
        // the drain a runtime pointer costs the small-grid shapes dear (the
        // twelve tag bodies lose the constant test, and vit fc2's deep row went
        // 12.3 -> 5.9 TFLOPS). The no-fold instantiation keeps the old code.
        const __half* plane = nullptr;
        if constexpr (Fold) {
            // Only once a fold has happened: a chunk that covers the whole
            // reduction folds nothing, and the plane it was given holds no
            // bits this tile should add.
            plane = flushed ? gacc : nullptr;
        }
        f16_gemm_finish_pipe<S, Elem>(p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, batch,
                                      acc16, plane);
        return;
    } else {
        if (fast_fill) {
            int kt = kt_begin;
            const int hot_end = kt_end - (ST - 1);
            for (; kt < hot_end; ++kt) {
                cp_async_wait_group<ST - 2>();
                __syncthreads();
                fill_full(kt + ST - 1, (kt + ST - 1) % ST);
                consume(kt);
            }
            for (; kt < kt_end; ++kt) {
                cp_async_wait_group<ST - 2>();
                __syncthreads();
                fill(kt + ST - 1, (kt + ST - 1) % ST);
                consume(kt);
            }
        } else {
            for (int kt = kt_begin; kt < kt_end; ++kt) {
                // One barrier a tile: the wait retires this tile's group, the
                // barrier then publishes it and retires every warp's reads of
                // the tile before it -- whose stage is the fill now overwrites.
                cp_async_wait_group<ST - 2>();
                __syncthreads();
                fill(kt + ST - 1, (kt + ST - 1) % ST);
                consume(kt);
            }
        }
        if constexpr (Acc16) {
            if (part != nullptr) {
                // A split's plane is the accumulator: the last chunk lands
                // there and the reduce pass owns the epilogue.
                if (since_flush > 0 || !flushed) {
                    f16_flush_plane<S>(acc16, part, p.partial16 != 0, m0, n0, M, N, m_own0,
                                       n_own0, lane, !flushed);
                }
                return;
            }
        }
    }
    // Built after the loop, not before it: nothing in the k loop reads it, and
    // its two dozen registers would otherwise be held across the whole
    // mainloop, which is what the tile's register budget cannot spare.
    if constexpr (Acc16) {
        // The half stays packed: the epilogue widens one element at a time and
        // adds the chunk plane there, so no second copy of the tile exists.
        f16_gemm_finish<S, Elem>(p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, batch,
                                 F16AccHalf<S>{acc16, gacc, N, m0, n0, M, N, lane});
    } else {
        f16_gemm_finish<S, Elem>(p, smem, m_tile, n_tile, warp_m, warp_n, lane, C, batch,
                                 F16AccF32<S>{acc});
    }
}

/// The two element types' entries. f16 runs the half accumulator and its
/// chunked f16 sum; bf16 runs the f32 accumulator and its f32 epilogue, with
/// no half anywhere on the path. `Pipe` names the cross-tile fragment pipeline
/// and only exists for the f16-accumulate body. `Fold` compiles the chunk fold
/// into the pipelined loop: it costs the loop enough registers that the plain
/// variant's best poses went from 214-242/STACK 0 to 255 with spills, so the
/// default route launches `Fold = false` and only `cuda_f16_chunk` asks for
/// the other.
template <class S, bool TransA, bool TransB, bool Pipe = false, bool Fold = false>
__global__ __launch_bounds__(S::threads, S::MinBlocks) void f16_gemm_kernel(F16Params p)
{
    f16_gemm_body<S, __half, TransA, TransB, __half, Pipe, Fold>(p);
}

template <class S, bool TransA, bool TransB>
__global__ __launch_bounds__(S::threads, S::MinBlocks) void bf16_gemm_kernel(F16Params p)
{
    f16_gemm_body<S, __nv_bfloat16, TransA, TransB, float>(p);
}

/// One launch for a whole MoE stage: `blockIdx.x` is a flat (expert, m tile)
/// index and `blockIdx.y` the n tile. Every block computes exactly one tile,
/// exactly as the plain engine's does -- wrapping the body in an m loop instead
/// cost it its registers (ptxas spilled the tile state across iterations, and
/// the local traffic doubled the DRAM reads). The flat axis keeps `gridDim.z`
/// at one, which is what leaves the body's split-K arithmetic alone.
///
/// `mt_off` is the device-built prefix of per-expert m-tile counts (see
/// moe_plan.cuh), so `blockIdx.x` is a tight flat index: the host sizes the grid
/// by `ceil(total/BM) + E` -- the bound on the real tile count -- without ever
/// seeing the route offsets, and the few blocks past the total exit on one read.
///
/// `group` carries the expert's rows and its A/B/C/bias bases, which replace
/// whatever the batch offsets would have addressed.
template <class S, class Elem, bool TransB, bool Pipe = false, bool Fold = false>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void f16_gemm_grouped_kernel(F16Params p, const GemmGroupEntry* group, const int32_t* mt_off,
                             int experts)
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
    p.gacc = g.acc;
    p.m = g.m;
    p.epi.bias = g.bias;
    f16_gemm_body<S, Elem, false, TransB, Elem, Pipe, Fold>(p, mt, int(blockIdx.y));
}

/// The dynamic-shared-memory opt-in for the grouped instantiation.
template <class S, class Elem, bool TransB, bool Pipe = false, bool Fold = false>
bool f16_grouped_prepare()
{
    static const bool ok = [] {
        return cudaFuncSetAttribute(
                   reinterpret_cast<const void*>(
                       &f16_gemm_grouped_kernel<S, Elem, TransB, Pipe, Fold>),
                   cudaFuncAttributeMaxDynamicSharedMemorySize, S::kSmemBytes) == cudaSuccess;
    }();
    return ok;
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


/// The production tile menu, four rows. It was fifteen during the
/// f16-accumulate calibration; the retired arms (8- and 16-warp 128x128 CTAs,
/// skew panels, 2-stage rings) each cost four poses by two accumulators of
/// compile time and none of them beat these rows on a shape a model poses.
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

/// A dynamic shared memory request above 48 KB needs the opt-in, once per
/// instantiation; a static `__shared__` array could not carry these tiles.
template <class S, class Elem, bool Pipe = false> bool f16_prepare()
{
    static const bool ok = [] {
        const auto set = [](const void* fn, int bytes) {
            return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess;
        };
        // Only the variant this tile launches is instantiated: a pipelined tile
        // is never launched as `Pipe = false` (the chunk fold and split-K both
        // run through the same pipelined body), so the second pose set was two
        // full kernel instantiations per pose that nothing calls -- half of the
        // tail TU's compile time.
        const auto set_poses = [&set](auto piped_tag, auto fold_tag) {
            constexpr bool P = decltype(piped_tag)::value;
            constexpr bool F = decltype(fold_tag)::value;
            constexpr int bytes = S::kSmemBytes;
            if constexpr (std::is_same_v<Elem, __half>) {
                return set(reinterpret_cast<const void*>(&f16_gemm_kernel<S, true, true, P, F>),
                           bytes) &&
                       set(reinterpret_cast<const void*>(&f16_gemm_kernel<S, true, false, P, F>),
                           bytes) &&
                       set(reinterpret_cast<const void*>(&f16_gemm_kernel<S, false, true, P, F>),
                           bytes) &&
                       set(reinterpret_cast<const void*>(&f16_gemm_kernel<S, false, false, P, F>),
                           bytes);
            } else {
                (void)P;
                (void)F;
                return set(reinterpret_cast<const void*>(&bf16_gemm_kernel<S, true, true>),
                           bytes) &&
                       set(reinterpret_cast<const void*>(&bf16_gemm_kernel<S, true, false>),
                           bytes) &&
                       set(reinterpret_cast<const void*>(&bf16_gemm_kernel<S, false, true>),
                           bytes) &&
                       set(reinterpret_cast<const void*>(&bf16_gemm_kernel<S, false, false>),
                           bytes);
            }
        };
        bool ok = true;
        if constexpr (Pipe) {
            // Both fold variants: the knob decides per call which one runs.
            ok = set_poses(std::true_type{}, std::false_type{}) &&
                 set_poses(std::true_type{}, std::true_type{});
        } else {
            ok = set_poses(std::false_type{}, std::false_type{});
        }
        if (!ok) {
            cudaGetLastError();
            return false;
        }
        return true;
    }();
    return ok;
}

/// The device block the kernels read, from the host call. Shared with the q4
/// twin, which poses the same call over a block-packed B.
inline F16Params f16_params_from(const F16Call& call)
{
    F16Params q;
    static_cast<GemmParams&>(q) = call;
    return q;
}

template <class S, class Elem, bool Pipe = false> bool f16_run(const F16Call& call,
                                                               cudaStream_t stream)
{
    if (!f16_prepare<S, Elem, Pipe>()) {
        return false;
    }

    F16Params q = f16_params_from(call);
    q.epi.act_lut = gelu_phi_lut();

    const dim3 grid(unsigned((call.m + S::BM - 1) / S::BM), unsigned((call.n + S::BN - 1) / S::BN),
                    1);
    constexpr int kLaunchSmem = S::kSmemBytes;
    const TileDesc tile{S::BM, S::BN, S::BK, S::threads, S::MinBlocks};
    // The split takes the pipelined row like any other: a starved deep grid is
    // exactly what it exists for (197x768x3072: 12 blocks run 6.0 TFLOPS whole
    // and 12.1 cut four ways, against the narrow rows' 10.8). `f16_splits`
    // declines when the grid is already half a wave or more.
    int splits = f16_splits(call, tile);
    // The f16-accumulate engine's split planes are halves: the accumulator is
    // already a packed half sum, so the narrow plane costs nothing but the
    // traffic, which is the whole price of a cut.
    constexpr int kPlaneBytes = std::is_same_v<Elem, __half> ? 2 : 4;
    detail::GemmWorkspace partial_ws;
    if (splits > 1) {
        partial_ws = detail::gemm_workspace_alloc(
            int64_t(splits) * q.batch * call.m * call.n * int64_t(kPlaneBytes), stream);
        if (partial_ws.ptr == nullptr) {
            splits = 1;
        }
    }
    q.partial16 = (kPlaneBytes == 2) ? 1 : 0;
    detail::GemmWorkspace acc_ws;

    // The chunked f16 accumulation: the CPU backend's k-block scheme with the
    // plane in device memory. A split's f32 plane is its accumulator; a
    // single-pass product gets an f16 plane, allocated only when the reduction
    // spans more than one chunk.
    // The default is one running f16 sum over the whole reduction: every flush
    // writes the m x n plane and the next one reads it back, so the fold is a
    // bandwidth trade -- measured, chunk 512 on a 4096^3 square went 2.43 ->
    // 5.47 ms through the plain rows, most of it the lost deep tile. The knob
    // now folds in the pipelined body, which buys back that part and leaves
    // only the plane traffic. A caller that wants the tighter rounding bound
    // of the CPU backend's k blocks sets the knob.
    int chunk_k = ::nnops::detail::cuda_f16_chunk.load(std::memory_order_relaxed);
    if (chunk_k < 0) {
        // Automatic: one fold at half the reduction. A single f16 running sum
        // over K rounds once per m16n8k16 step, and its worst-case error
        // grows with that count: measured against an f32-accumulate reference,
        // 1024^3 reads 0.25 and 2048^3 0.45, against cuBLAS 16F's 0.11 and
        // 0.23 -- which is exactly this cut, at K/2, summed in f32. cuBLAS 16F
        // splits at 768 as well (1370x3072x768: 0.1016 against a whole sum's
        // 0.1719) and does not at 384 (vits qkv is bit-identical to a whole
        // sum), so the floor is 768. Below it a whole sum already matches.
        constexpr int kAutoChunkMinK = 768;
        chunk_k = (Pipe && !call.bf16 && call.k >= kAutoChunkMinK) ? call.k / 2 : 0;
    }
    q.chunk_tiles = (chunk_k <= 0) ? 0 : std::max(1, chunk_k / S::BK);
    const int64_t k_tiles_all = (int64_t(call.k) + S::BK - 1) / S::BK;
    // Only the pipelined rows fold: their flush is staged through the panel
    // buffer, and the plain rows' scattered 4 B pairs measured 35% on the
    // shape the 64x64 row would otherwise win (1024^3: 0.0952 against the deep
    // row's 0.0774). A plain row that asked for a chunk would also be handed a
    // plane nothing ever writes, and its epilogue reads those bits as a partial
    // sum.
    if constexpr (!Pipe) {
        q.chunk_tiles = 0;
    } else if (splits == 1 && !call.bf16 && q.chunk_tiles > 0) {
        if (k_tiles_all > q.chunk_tiles) {
            acc_ws = detail::gemm_workspace_alloc(int64_t(q.batch) * call.m * call.n * 2, stream);
            q.gacc = acc_ws.ptr;
        }
        // A chunk that covers the whole reduction is no chunk at all: the
        // flush would zero the only sum the tile ever wrote, and with no plane
        // allocated there would be nothing to flush it into.
        if (q.gacc == nullptr) {
            q.chunk_tiles = 0;
        }
    }

    // A fold needs a live plane and a pipelined body; otherwise the no-fold
    // instantiation runs, which keeps the mainloop's registers.
    const bool fold = Pipe && q.chunk_tiles > 0 && q.gacc != nullptr;
    const auto launch = [&](const dim3& g) {
        if constexpr (std::is_same_v<Elem, __half>) {
            const auto pose = [&](auto ta_tag, auto tb_tag, auto fold_tag) {
                constexpr bool TA = decltype(ta_tag)::value;
                constexpr bool TB = decltype(tb_tag)::value;
                constexpr bool F = decltype(fold_tag)::value;
                f16_gemm_kernel<S, TA, TB, Pipe, F><<<g, S::threads, kLaunchSmem, stream>>>(q);
            };
            const auto poses = [&](auto fold_tag) {
                if (call.trans_a && call.trans_b) {
                    pose(std::true_type{}, std::true_type{}, fold_tag);
                } else if (call.trans_a) {
                    pose(std::true_type{}, std::false_type{}, fold_tag);
                } else if (call.trans_b) {
                    pose(std::false_type{}, std::true_type{}, fold_tag);
                } else {
                    pose(std::false_type{}, std::false_type{}, fold_tag);
                }
            };
            if constexpr (Pipe) {
                if (fold) {
                    poses(std::true_type{});
                } else {
                    poses(std::false_type{});
                }
            } else {
                poses(std::false_type{});
            }
        } else {
            if (call.trans_a && call.trans_b) {
                bf16_gemm_kernel<S, true, true><<<g, S::threads, kLaunchSmem, stream>>>(q);
            } else if (call.trans_a) {
                bf16_gemm_kernel<S, true, false><<<g, S::threads, kLaunchSmem, stream>>>(q);
            } else if (call.trans_b) {
                bf16_gemm_kernel<S, false, true><<<g, S::threads, kLaunchSmem, stream>>>(q);
            } else {
                bf16_gemm_kernel<S, false, false><<<g, S::threads, kLaunchSmem, stream>>>(q);
            }
        }
    };
    if (splits > 1) {
        const dim3 sgrid(grid.x, grid.y, unsigned(splits * q.batch));
        q.partial = static_cast<float*>(partial_ws.ptr);
        q.split_k = splits;
        launch(sgrid);
        constexpr int kThreads = 256;
        const int64_t plane = int64_t(call.m) * call.n;
        // One block per 256 elements, once: the pass sums every plane and
        // every batch itself, so a y axis would only repeat the work. Only
        // reached when the serial close could not be set up.
        const dim3 rgrid(unsigned((plane + kThreads - 1) / kThreads), 1, 1);
        switch (q.epi.type) {
        case EpilogueActivateType::None:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::None><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::Relu:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::Relu><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::Gelu:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::Gelu><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::GeluExact:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::GeluExact><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::HardSwish:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::HardSwish><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::Silu:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::Silu><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::Sigmoid:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::Sigmoid><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::Relu6:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::Relu6><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::Tanh:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::Tanh><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::LeakyRelu:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::LeakyRelu><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        case EpilogueActivateType::Elu:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::Elu><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        default:
            f16_gemm_reduce_kernel<Elem, EpilogueTag::Generic><<<rgrid, kThreads, 0, stream>>>(q);
            break;
        }
        detail::gemm_workspace_free(partial_ws, stream);
        return cudaGetLastError() == cudaSuccess;
    }

    launch(dim3(grid.x, grid.y, unsigned(q.batch)));
    if (acc_ws.ptr != nullptr) {
        detail::gemm_workspace_free(acc_ws, stream);
    }
    return cudaGetLastError() == cudaSuccess;
}

/// The tile menu, per element type: one instantiation per (tile, pose).
/// The menu in two halves. Each half is instantiated in its own translation
/// unit, so the eight shapes a half expands to (four poses, two transposes)
/// build beside the other halves instead of after them.
template <class Elem>
inline bool f16_dispatch_lo(const F16Call& call, int tile, cudaStream_t stream)
{
    switch (tile) {
    case 0:
        return f16_run<TilePlain, Elem>(call, stream);
    case 1:
        return f16_run<TileRaster, Elem>(call, stream);
    default:
        return false;
    }
}

template <class Elem>
inline bool f16_dispatch_hi(const F16Call& call, int tile, cudaStream_t stream)
{
    switch (tile) {
    case 2:
        return f16_run<TileDeep, Elem, true>(call, stream);
    case 3:
        // The eight-warp twin of the deep row; bf16 has no pipelined body.
        if constexpr (std::is_same_v<Elem, __half>) {
            return f16_run<TileWide, Elem, true>(call, stream);
        }
        return false;
    case 4:
        // The megatile's pipeline is the f16-accumulate body; bf16 has no such
        // kernel, and the auto rule never names this row for it. The row is
        // compiled only on request (see NNOPS_CUDA_F16_MEGA): it never won a
        // measured shape and dominated the build.
#if defined(NNOPS_F16_MEGA) && NNOPS_F16_MEGA
        if constexpr (std::is_same_v<Elem, __half>) {
            return f16_run<TileMega, Elem, true>(call, stream);
        }
#endif
        return false;
    case 5:
        return f16_run<TileNarrow, Elem>(call, stream);
    default:
        return false;
    }
}

} // namespace nnops::backend::cuda
