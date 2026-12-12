#pragma once

#include "moe_plan.cuh"
/// @file matmul_f32_kernel.cuh
/// @brief The f32 GEMM's kernels, tile menu and split-K plumbing, shared by the
///        three translation units that instantiate them.
///
/// One file used to hold all nine tiles, and ptxas on it was 428 s of a 616 s
/// build: each tile expands twelve epilogue tags by four poses by two kernels
/// (the product and the split-K reduce). Splitting the *tiles* across units
/// costs nothing -- a tile is a self-contained instantiation -- and puts several
/// ptxas processes on the work instead of one. The bench-only rows are gone:
/// they were most of that work and nothing but a bench could name them.

#include "gemm_common.cuh"
#include "matmul_f32_host.hpp"
#include <nnops/core/epilogue.hpp>
#include "matmul_f32.cuh"
#include "detail/bench_knobs.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace nnops::backend::cuda {

/// The epilogue and the store, one instantiation per activation: the generic
/// path pays a per-element switch, and the f16 twin measured that switch at
/// ~30% of every product whose result plane is large against its FLOPs.
/// `acc_row` mirrors the kernel's accumulator map for this pose.
template <class S, bool TransA, EpilogueTag Tag = EpilogueTag::Generic>
__device__ __forceinline__ void f32_gemm_writeback(const F32Params& p,
                                                   const float (&acc)[S::LaneRow][S::LaneCol],
                                                   int m_tile, int n_tile, int row0, int col0,
                                                   float* const C, const GemmEpilogue& epi)
{
    constexpr int LR = S::LaneRow, LC = S::LaneCol;
    const int M = int(p.m), N = int(p.n);
    const auto acc_row = [&](int r) {
        return TransA ? row0 + (r / 4) * 32 + (r % 4) : row0 + r * 8;
    };

    // Straight out, one 16 B store per four adjacent columns; a lane's columns
    // are contiguous, so the warp's stores cover whole rows. A pitch that only
    // meets the 8 B bound takes two-float stores.
    const bool vec4 = (p.ldc % 4) == 0;
    const bool vec2 = !vec4 && (p.ldc % 2) == 0;
#pragma unroll
    for (int r = 0; r < LR; ++r) {
        const int gm = m_tile + acc_row(r);
        if (gm >= M) {
            continue;
        }
        float* const crow = C + int64_t(gm) * p.ldc;
#pragma unroll
        for (int g = 0; g < LC / 4; ++g) {
            const int c = 4 * g;
            const int gn = n_tile + col0 + c;
            // The whole operator epilogue, per element; the vector store only
            // changes how the four results leave. A group that runs past N is
            // done a column at a time: the epilogue's own loads (bias, the beta
            // term, the residual) must not run past the tensors, and for an N
            // that is not a multiple of four they did.
            if (gn + 4 <= N) {
                float v[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    v[q] = gemm_epilogue_element<float, Tag>(epi, acc[r][c + q], gm, gn + q, crow);
                }
                if (vec4) {
                    *reinterpret_cast<float4*>(crow + gn) = make_float4(v[0], v[1], v[2], v[3]);
                } else if (vec2) {
                    *reinterpret_cast<float2*>(crow + gn) = make_float2(v[0], v[1]);
                    *reinterpret_cast<float2*>(crow + gn + 2) = make_float2(v[2], v[3]);
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        crow[gn + q] = v[q];
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (gn + q < N) {
                        crow[gn + q] =
                            gemm_epilogue_element<float, Tag>(epi, acc[r][c + q], gm, gn + q, crow);
                    }
                }
            }
        }
    }
}

/// The f32 tile: 8x8 per thread, cp.async ring, padded panels. `blk_m_in` /
/// `blk_n_in` name the tile explicitly for a grouped launch (see the f16 body).
template <class S, bool TransA, bool TransB>
__device__ __forceinline__ void f32_gemm_body(F32Params p, int blk_m_in = -1,
                                              int blk_n_in = -1)
{
    constexpr int BM = S::BM, BN = S::BN, BK = S::BK, ST = S::stages;
    constexpr int KU = S::KU, LR = S::LaneRow, LC = S::LaneCol;
    constexpr int LDA = TransA ? S::LDAt : S::LDA;
    constexpr int LDK = TransB ? S::LDk : S::LDN;
    // This pose's panel sizes: what the launch above asked for, and all this
    // kernel ever addresses.
    constexpr int kAPanel = S::a_panel(TransA);
    constexpr int kBPanel = S::b_panel(TransB);

    extern __shared__ __align__(16) unsigned char f32_smem[];
    float* const sAbase = reinterpret_cast<float*>(f32_smem);
    float* const sBbase = sAbase + ST * kAPanel;

    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;
    // L2 rasterization: the CTAs of one strip walk n before m, so the strip's
    // B panels are the ones still in the cache.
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

    const int splits = int(gridDim.z / unsigned(p.batch > 0 ? p.batch : 1));
    const int z = int(blockIdx.z);
    const int batch = splits > 0 ? z / splits : 0;
    const int split = splits > 0 ? z - batch * splits : 0;
    const int kt_begin = int(int64_t(k_tiles) * split / (splits > 0 ? splits : 1));
    const int kt_end = int(int64_t(k_tiles) * (split + 1) / (splits > 0 ? splits : 1));
    if (kt_begin >= kt_end) {
        return;
    }

    const float* const A = static_cast<const float*>(p.a) +
                           dense_batch_offset(p.bsize, p.a_bstr, p.batch_rank, batch);
    const float* const B = static_cast<const float*>(p.b) +
                           dense_batch_offset(p.bsize, p.b_bstr, p.batch_rank, batch);
    float* const C =
        static_cast<float*>(p.c) + dense_batch_offset(p.bsize, p.c_bstr, p.batch_rank, batch);

    /// The residual is this slice's, so it rides the same batch offset C does.
    /// The exact-GELU table pointer came in on the host call.
    GemmEpilogue epi =
        gemm_epilogue_for_batch<float>(p.epi, p.bsize, p.r_bstr, p.batch_rank, batch);

    const int vrow = tid / S::kVecPerRow;
    const int vcol = (tid % S::kVecPerRow) * KU;
    // The fill walks a fixed set of rows per thread, so each row's base pointer
    // is resolved once and every k tile only adds its offset. The host refuses a
    // call whose strides overflow 32 bits, which is what lets these be ints.
    // 64-bit on purpose: the products below are per k tile per thread, so the
    // wider arithmetic costs nothing measurable, and an operand whose row pitch
    // times the tile index passes 2^31 stays addressable.
    const int64_t lda_i = p.lda;
    const int64_t ldb_i = p.ldb;
    // Column fills: one 16 B vector of every `kStep`-th k row, so the row index
    // is a base plus a constant step instead of a divide and a modulo per tile.
    constexpr int kAVecPerRow = BM / KU;
    constexpr int kAStep = S::threads / kAVecPerRow;
    const int aCol = (tid % kAVecPerRow) * KU;
    const int aRow0 = tid / kAVecPerRow;
    constexpr int kBSvecPerRow = BN / KU;
    constexpr int kBStep = S::threads / kBSvecPerRow;
    const int bColOff = (tid % kBSvecPerRow) * KU;
    const int bRow0 = tid / kBSvecPerRow;
    constexpr int kAPass = BM / S::kRowsPerPass;
    const float* aFill[kAPass];
    const float* bFill[kAPass];
#pragma unroll
    for (int r = 0; r < kAPass; ++r) {
        aFill[r] = A + (m_tile + vrow + r * S::kRowsPerPass) * lda_i;
        bFill[r] = B + (n_tile + vrow + r * S::kRowsPerPass) * ldb_i;
    }

    // One call is one committed group whether or not it copies, so the wait's
    // group count stays uniform when a split runs dry.
    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        float* const sA = sAbase + stage * kAPanel;
        float* const sB = sBbase + stage * kBPanel;
        // Block-level fullness, decided once per k tile: an interior tile fills
        // with no bounds test at all. Per-vector tests were 41 ISETP per k tile
        // in the SASS body and the FFMA density sat at 72%.
        const bool kFull = k0 + BK <= K;
        const bool aFull = kFull && m_tile + BM <= M;
        const bool bFull = kFull && n_tile + BN <= N;
        if constexpr (TransB) {
            if (bFull && p.bvec == 16) {
                for (int i = tid; i < BN * S::kVecPerRow; i += S::threads) {
                    const int row = i / S::kVecPerRow;
                    const int kk = (i % S::kVecPerRow) * KU;
                    cp_async_ca_16B(&sB[row * LDK + kk], B + (n_tile + row) * ldb_i + k0 + kk);
                }
            } else {
                for (int i = tid; i < BN * S::kVecPerRow; i += S::threads) {
                    const int row = i / S::kVecPerRow;
                    const int kk = (i % S::kVecPerRow) * KU;
                    const int an = n_tile + row;
                    if (p.bvec == 16 && an < N && k0 + kk + KU <= K) {
                        cp_async_ca_16B(&sB[row * LDK + kk], B + an * ldb_i + k0 + kk);
                    } else {
                        for (int t = 0; t < KU; ++t) {
                            sB[row * LDK + kk + t] =
                                (an < N && k0 + kk + t < K) ? B[an * ldb_i + k0 + kk + t] : 0.0f;
                        }
                    }
                }
            }
        } else {
            // B arrives `[k][n]`, which is the order the panel keeps: a vector
            // is four consecutive n of one k row, so the fill is the same async
            // copy the k-major pose gets. Transposing into a k-major panel costs
            // the pipeline its overlap outright -- measured at 30% on 2048^3 --
            // and the inner loop reads this order column-wise instead.
            if (bFull && p.bvec == 16) {
                for (int kr = bRow0; kr < BK; kr += kBStep) {
                    cp_async_ca_16B(&sB[kr * LDK + bColOff],
                                    B + (k0 + kr) * ldb_i + n_tile + bColOff);
                }
            } else if (bFull && p.bvec == 8) {
                constexpr int kNB = BN / 2;
                for (int i = tid; i < BK * kNB; i += S::threads) {
                    const int kr = i / kNB;
                    const int nn = (i - kr * kNB) * 2;
                    cp_async_ca_8B(&sB[kr * LDK + nn],
                                   B + (k0 + kr) * ldb_i + n_tile + nn);
                }
            } else if (bFull && p.bvec == 4) {
                for (int i = tid; i < BK * BN; i += S::threads) {
                    const int kr = i / BN;
                    const int nn = i - kr * BN;
                    cp_async_ca_4B(&sB[kr * LDK + nn],
                                   B + (k0 + kr) * ldb_i + n_tile + nn);
                }
            } else
                for (int kr = bRow0; kr < BK; kr += kBStep) {
                    const int nn = bColOff;
                    const int kk = k0 + kr;
                    const int gn = n_tile + nn;
                    if (p.bvec == 16 && kk < K && gn + KU <= N) {
                        cp_async_ca_16B(&sB[kr * LDK + nn], B + kk * ldb_i + gn);
                    } else {
                        for (int t = 0; t < KU; ++t) {
                            sB[kr * LDK + nn + t] =
                                (kk < K && gn + t < N) ? B[kk * ldb_i + gn + t] : 0.0f;
                        }
                    }
                }
        }
        if constexpr (!TransA) {
            if (aFull && p.avec == 16) {
#pragma unroll
                for (int r = 0; r < kAPass; ++r) {
                    cp_async_ca_16B(&sA[(vrow + r * S::kRowsPerPass) * LDA + vcol],
                                    aFill[r] + k0 + vcol);
                }
            } else if (aFull && p.avec == 8) {
                constexpr int kNA = BK / 2;
                for (int i = tid; i < BM * kNA; i += S::threads) {
                    const int row = i / kNA;
                    const int kk = (i - row * kNA) * 2;
                    cp_async_ca_8B(&sA[row * LDA + kk],
                                   A + (m_tile + row) * lda_i + k0 + kk);
                }
            } else if (aFull && p.avec == 4) {
                for (int i = tid; i < BM * BK; i += S::threads) {
                    const int row = i / BK;
                    const int kk = i - row * BK;
                    cp_async_ca_4B(&sA[row * LDA + kk],
                                   A + (m_tile + row) * lda_i + k0 + kk);
                }
            } else
#pragma unroll
                for (int r = 0; r < kAPass; ++r) {
                    const int row = vrow + r * S::kRowsPerPass;
                    const int am = m_tile + row;
                    if (p.avec == 16 && am < M && k0 + vcol + KU <= K) {
                        cp_async_ca_16B(&sA[row * LDA + vcol], aFill[r] + k0 + vcol);
                    } else {
                        for (int t = 0; t < KU; ++t) {
                            sA[row * LDA + vcol + t] =
                                (am < M && k0 + vcol + t < K) ? aFill[r][k0 + vcol + t] : 0.0f;
                        }
                    }
                }
        } else {
            // A arrives `[k][m]`: a vector is four consecutive m of one k row,
            // and the panel keeps that order, so the copy is async here too.
            if (aFull && p.avec == 16) {
                for (int kr = aRow0; kr < BK; kr += kAStep) {
                    cp_async_ca_16B(&sA[kr * LDA + aCol], A + (k0 + kr) * lda_i + m_tile + aCol);
                }
            } else
                for (int kr = aRow0; kr < BK; kr += kAStep) {
                    const int mm = aCol;
                    const int kk = k0 + kr;
                    const int gm = m_tile + mm;
                    if (p.avec == 16 && kk < K && gm + KU <= M) {
                        cp_async_ca_16B(&sA[kr * LDA + mm], A + kk * lda_i + gm);
                    } else {
                        for (int t = 0; t < KU; ++t) {
                            sA[kr * LDA + mm + t] =
                                (kk < K && gm + t < M) ? A[kk * lda_i + gm + t] : 0.0f;
                        }
                    }
                }
        }
        cp_async_commit_group();
    };

    float acc[LR][LC];
#pragma unroll
    for (int r = 0; r < LR; ++r)
#pragma unroll
        for (int c = 0; c < LC; ++c) {
            acc[r][c] = 0.0f;
        }

    // A warp is eight lane-rows by four lane-cols. A k-major A panel hands a
    // lane the rows eight apart (one per vector); a transposed one hands it four
    // consecutive rows per vector, and the groups step by the warp's 32 so the
    // eight lane reads stay on eight bank quads.
    const int lrow = lane % 8;
    const int lcol = lane / 8;
    const int row0 = warp_m * S::warpRows + (TransA ? 4 * lrow : lrow);
    const int col0 = warp_n * S::warpCols + lcol * LC;
    // The row a lane's accumulator index r owns.
    const auto acc_row = [&](int r) {
        return TransA ? row0 + (r / 4) * 32 + (r % 4) : row0 + r * 8;
    };

#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(kt_begin + t, (kt_begin + t) % ST);
    }
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int stage = kt % ST;
        // One barrier a tile: the wait retires this tile's group, the barrier
        // then both publishes it and retires every warp's reads of the tile
        // before it -- whose stage is exactly the one the fill now overwrites.
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        fill(kt + ST - 1, (kt + ST - 1) % ST);

        f32_gemm_tile<S, TransA, TransB>(sAbase + stage * kAPanel,
                                              sBbase + stage * kBPanel, warp_m, warp_n, lane,
                                              acc);
    }


    // A split's block stops at its accumulator; the reduce pass owns the sum and
    // the alpha.
    if (p.partial != nullptr) {
        const int64_t plane_m = p.split_plane_ld > 0 ? p.split_plane_ld : M;
        float* part = p.partial + (int64_t(batch) * splits + split) * plane_m * N;
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int gm = m_tile + acc_row(r);
            if (gm >= M) {
                continue;
            }
#pragma unroll
            for (int c = 0; c < LC; ++c) {
                const int gn = n_tile + col0 + c;
                if (gn < N) {
                    part[int64_t(gm) * N + gn] = acc[r][c];
                }
            }
        }
        return;
    }

    switch (epi.type) {
    case EpilogueActivateType::None:
        f32_gemm_writeback<S, TransA, EpilogueTag::None>(p, acc, m_tile, n_tile, row0, col0, C,
                                                         epi);
        break;
    case EpilogueActivateType::Relu:
        f32_gemm_writeback<S, TransA, EpilogueTag::Relu>(p, acc, m_tile, n_tile, row0, col0, C,
                                                         epi);
        break;
    case EpilogueActivateType::Gelu:
        f32_gemm_writeback<S, TransA, EpilogueTag::Gelu>(p, acc, m_tile, n_tile, row0, col0, C,
                                                         epi);
        break;
    case EpilogueActivateType::GeluExact:
        f32_gemm_writeback<S, TransA, EpilogueTag::GeluExact>(p, acc, m_tile, n_tile, row0, col0,
                                                              C, epi);
        break;
    case EpilogueActivateType::HardSwish:
        f32_gemm_writeback<S, TransA, EpilogueTag::HardSwish>(p, acc, m_tile, n_tile, row0, col0,
                                                              C, epi);
        break;
    case EpilogueActivateType::Silu:
        f32_gemm_writeback<S, TransA, EpilogueTag::Silu>(p, acc, m_tile, n_tile, row0, col0, C,
                                                         epi);
        break;
    case EpilogueActivateType::Sigmoid:
        f32_gemm_writeback<S, TransA, EpilogueTag::Sigmoid>(p, acc, m_tile, n_tile, row0, col0, C,
                                                            epi);
        break;
    case EpilogueActivateType::Relu6:
        f32_gemm_writeback<S, TransA, EpilogueTag::Relu6>(p, acc, m_tile, n_tile, row0, col0, C,
                                                          epi);
        break;
    case EpilogueActivateType::Tanh:
        f32_gemm_writeback<S, TransA, EpilogueTag::Tanh>(p, acc, m_tile, n_tile, row0, col0, C,
                                                         epi);
        break;
    case EpilogueActivateType::LeakyRelu:
        f32_gemm_writeback<S, TransA, EpilogueTag::LeakyRelu>(p, acc, m_tile, n_tile, row0, col0,
                                                              C, epi);
        break;
    case EpilogueActivateType::Elu:
        f32_gemm_writeback<S, TransA, EpilogueTag::Elu>(p, acc, m_tile, n_tile, row0, col0, C,
                                                        epi);
        break;
    default:
        f32_gemm_writeback<S, TransA, EpilogueTag::Generic>(p, acc, m_tile, n_tile, row0, col0, C,
                                                            epi);
        break;
    }
}

template <class S, bool TransA, bool TransB>
__global__ __launch_bounds__(S::threads, S::MinBlocks) void f32_gemm_kernel(F32Params p)
{
    f32_gemm_body<S, TransA, TransB>(p);
}

/// One launch for a whole MoE stage, the f32 twin of the f16 grouped entry:
/// `blockIdx.x` is a flat (expert, m tile) index, `blockIdx.y` the n tile, and
/// every block computes one tile (see f16_gemm_grouped_kernel).
template <class S, bool TransB>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void f32_gemm_grouped_kernel(F32Params p, const GemmGroupEntry* group, const int32_t* mt_off,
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
    p.m = g.m;
    p.epi.bias = g.bias;
    f32_gemm_body<S, false, TransB>(p, mt, int(blockIdx.y));
}

/// The dynamic-shared-memory opt-in for the grouped instantiation.
template <class S, bool TransB> bool f32_grouped_prepare()
{
    static const bool ok = [] {
        return cudaFuncSetAttribute(
                   reinterpret_cast<const void*>(&f32_gemm_grouped_kernel<S, TransB>),
                   cudaFuncAttributeMaxDynamicSharedMemorySize, S::panel_bytes(false, true)) ==
               cudaSuccess;
    }();
    return ok;
}

/// Sum the split-K planes and write the destination, one thread per element.
/// Internal linkage: this header is included by more than one translation unit,
/// and a kernel has no `inline`.
template <EpilogueTag Tag>
static __global__ void f32_gemm_reduce_kernel(F32Params p, int split_count)
{
    const int64_t plane = int64_t(p.m) * p.n;
    // The split count is a parameter, not gridDim.y: every block sums *all*
    // planes, so a grid.y > 1 would launch that many identical writers. With
    // beta != 0 each one reads the destination (the residual) before writing
    // it, so the redundant writers race and apply beta/epilogue more than
    // once -- nondeterministic across runs.
    const int splits = split_count;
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
        float* const dst =
            static_cast<float*>(p.c) +
            dense_batch_offset(p.bsize, p.c_bstr, p.batch_rank, b) + int64_t(m) * p.ldc;
        GemmEpilogue epi =
            gemm_epilogue_for_batch<float>(p.epi, p.bsize, p.r_bstr, p.batch_rank, b);
            dst[n] = gemm_epilogue_element<float, Tag>(epi, sum, m, n, dst);
    }
}

namespace {

/// The candidate tiles: the three the automatic rule can name. The sweep that
/// chose them retired the rest (a 128x256 CTA, a 64x64 CTA for shallow grids, a
/// deeper ring, a 128-thread pair), and each one here costs twelve epilogue-tag
/// kernels times four poses times two products (the product and the split-K
/// reduce) -- which is why the menu lives on three translation units' worth of
/// ptxas.
/// The 128-thread tiles declare three blocks of launch bounds: without it the
/// A-transposed instantiation lands at 177 registers and the driver gives it
/// two blocks a SM where the row-major one gets three (ncu: 16.4% against 23.7%
/// occupancy, and the whole 15% between the poses).
using Tile1 = F32TileShape<8, 8, 2, 2, 16, 2, 4, 8, 4, 3>; ///< 128x128, 4 warps
using Tile2 = F32TileShape<8, 8, 2, 2, 16, 2, 4, 0, 4, 3>; ///< the same, no raster
/// The 1024^3 fix: a 64x64 CTA on 128 threads with an 8x4 lane tile. Its 20.5 KB
/// of panels and ~110 registers let four blocks live on an SM (152 slots), so
/// the 256 blocks a 1024^3 grid makes are 1.68 waves instead of 1.12 -- the
/// wave fill cuBLAS's own 4-block tile gets, without the register cap that
/// killed the earlier attempt. It is also the short-K row (K <= 1024).
using Tile9 = F32TileShape<8, 4, 1, 4, 16, 2, 4, 8, 4, 4>;
/// The grouped thin-shape row: a 32x64 CTA of four 32x16 warps, half the m
/// waste of the 64x64 row when an expert owns a handful of rows, with 18 KB of
/// panels. Named only by the grouped launcher.
using TileThin32 = F32TileShape<4, 4, 1, 4, 16, 2, 4, 8, 4, 4>;

constexpr int kTileCount = 3;
/// One row per index `f32_dense_call` dispatches. Row 0 is the default (the
/// automatic rule's short-K row); the grid gate reads the row a named call
/// picks, and a missing row would be a zero descriptor it divides by.
constexpr TileDesc kTileTable[kTileCount] = {
    {Tile9::BM, Tile9::BN, Tile9::BK, Tile9::threads, Tile9::MinBlocks},
    {Tile1::BM, Tile1::BN, Tile1::BK, Tile1::threads, Tile1::MinBlocks},
    {Tile2::BM, Tile2::BN, Tile2::BK, Tile2::threads, Tile2::MinBlocks},
};
constexpr int kDefaultTile = 0;
/// Past this many blocks the tile grid's B panels no longer stay resident and
/// the strip order starts winning; below it the plain order reuses them better.
constexpr int64_t kRasterBlocks = 512;

/// How many k ranges to cut, on the same terms as the 16-bit engine: fill the
/// machine to a quarter wave, keep the planes near the cache, cap the total.
inline int f32_splits(const F32Call& call, const TileDesc& tile)
{
    // The reduce pass applies the whole operator epilogue per element, so a
    // product with a bias or a fused residual can be cut too (see the f16 twin).
    constexpr int64_t kMaxPlaneBytes = int64_t{64} << 20;
    // The bench knob forces or disables the cut: 0 means one pass, N > 1
    // means N splits (still capped below).
    const int forced = ::nnops::detail::cuda_splitk.load(std::memory_order_relaxed);
    if (forced == 0) {
        return 1;
    }
    const int64_t blocks = ((call.m + tile.bm - 1) / tile.bm) * ((call.n + tile.bn - 1) / tile.bn);
    const int64_t k_tiles = (call.k + tile.bk - 1) / tile.bk;
    const int sm = detail::device_sm_count();
    if (sm <= 0 || blocks <= 0 || k_tiles < 2) {
        return 1;
    }
    // The cut exists to fill the machine, and the plane it costs is f32 like
    // the operands. On the ONNX shapes the starved, deep-K products are the
    // ones that pay: 197x768x3072 (12 blocks of the 128x128 tile, K=3072) goes
    // 2474 -> 4455 GFLOPS cut four ways, and 196x384x1536 (6 blocks) 1101 ->
    // 2720 cut eight. A grid within a third of the resident slots already
    // spreads over every SM, and there the planes and the second wave lose
    // (1370x384x1536, 33 blocks: -11% cut four).
    const int64_t slots = int64_t(sm) * std::max(tile.min_blocks, 1);
    if (forced <= 1) {
        if (blocks * 3 > slots || k_tiles < 24) {
            return 1;
        }
    }

    int64_t splits = forced > 1 ? int64_t(forced) :
                                  std::min<int64_t>((slots + blocks - 1) / blocks, 16);
    splits = std::min<int64_t>(splits, 4);
    splits = std::min<int64_t>(splits, k_tiles / 12);
    const int64_t plane = int64_t(call.m) * call.n * int64_t(sizeof(float));
    const int64_t l2 = detail::device_l2_bytes();
    // A forced count is the bench's question, not the heuristic's, so the cache
    // cap does not second-guess it.
    if (l2 > 0 && forced <= 1) {
        splits = std::min<int64_t>(splits, std::max<int64_t>(l2 * 9 / 8 / plane, 1));
    }
    while (splits > 1 && splits * plane > kMaxPlaneBytes) {
        splits /= 2;
    }
    return int(std::max<int64_t>(splits, 1));
}

template <class S> bool f32_prepare()
{
    static const bool ok = [] {
        // Each pose asks for what its own panels need; the four differ.
        const auto set = [](const void* fn, int bytes) {
            const cudaError_t e =
                cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (e != cudaSuccess && std::getenv("NNOPS_GEMM_LOG") != nullptr) {
                std::fprintf(stderr, "f32 prepare failed: %s (bytes=%d)\n", cudaGetErrorString(e),
                             bytes);
            }
            return e == cudaSuccess;
        };
        if (!set(reinterpret_cast<const void*>(&f32_gemm_kernel<S, false, true>),
                 S::panel_bytes(false, true)) ||
            !set(reinterpret_cast<const void*>(&f32_gemm_kernel<S, false, false>),
                 S::panel_bytes(false, false)) ||
            !set(reinterpret_cast<const void*>(&f32_gemm_kernel<S, true, true>),
                 S::panel_bytes(true, true)) ||
            !set(reinterpret_cast<const void*>(&f32_gemm_kernel<S, true, false>),
                 S::panel_bytes(true, false))) {
            cudaGetLastError();
            return false;
        }
        return true;
    }();
    return ok;
}

/// The device block the kernels read, from the host call.
inline F32Params f32_params_from(const F32Call& call) { return call; }

template <class S> bool f32_run(const F32Call& call, cudaStream_t stream)
{
    if (!f32_prepare<S>()) {
        return false;
    }

    F32Params q = f32_params_from(call);
    q.epi.act_lut = gelu_phi_lut();

    const dim3 grid(unsigned((call.m + S::BM - 1) / S::BM), unsigned((call.n + S::BN - 1) / S::BN),
                    1);
    const TileDesc tile{S::BM, S::BN, S::BK, S::threads, S::MinBlocks};
    int splits = f32_splits(call, tile);
    if (std::getenv("NNOPS_GEMM_LOG") != nullptr) {
        std::fprintf(stderr,
                     "f32 gemm m=%lld n=%lld k=%lld tile=%dx%d splits=%d beta=%g epi=%d\n",
                     (long long)call.m, (long long)call.n, (long long)call.k, S::BM, S::BN,
                     splits, double(q.epi.beta), int(q.epi.type));
    }
    detail::GemmWorkspace partial_ws;
    if (splits > 1) {
        partial_ws = detail::gemm_workspace_alloc(
            int64_t(splits) * q.batch * call.m * call.n * int64_t(sizeof(float)), stream);
        if (partial_ws.ptr == nullptr) {
            splits = 1;
        }
    }

    const auto launch = [&](const dim3& g) {
        if (call.trans_a && call.trans_b) {
            f32_gemm_kernel<S, true, true>
                <<<g, S::threads, S::panel_bytes(true, true), stream>>>(q);
        } else if (call.trans_a) {
            f32_gemm_kernel<S, true, false>
                <<<g, S::threads, S::panel_bytes(true, false), stream>>>(q);
        } else if (call.trans_b) {
            f32_gemm_kernel<S, false, true>
                <<<g, S::threads, S::panel_bytes(false, true), stream>>>(q);
        } else {
            f32_gemm_kernel<S, false, false>
                <<<g, S::threads, S::panel_bytes(false, false), stream>>>(q);
        }
    };
    if (splits > 1) {
        q.partial = static_cast<float*>(partial_ws.ptr);
        launch(dim3(grid.x, grid.y, unsigned(splits * q.batch)));
        constexpr int kThreads = 256;
        const int64_t plane = int64_t(call.m) * call.n;
        const dim3 rgrid(unsigned((plane + kThreads - 1) / kThreads), 1, 1);
        switch (q.epi.type) {
        case EpilogueActivateType::None:
            f32_gemm_reduce_kernel<EpilogueTag::None><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::Relu:
            f32_gemm_reduce_kernel<EpilogueTag::Relu><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::Gelu:
            f32_gemm_reduce_kernel<EpilogueTag::Gelu><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::GeluExact:
            f32_gemm_reduce_kernel<EpilogueTag::GeluExact><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::HardSwish:
            f32_gemm_reduce_kernel<EpilogueTag::HardSwish><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::Silu:
            f32_gemm_reduce_kernel<EpilogueTag::Silu><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::Sigmoid:
            f32_gemm_reduce_kernel<EpilogueTag::Sigmoid><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::Relu6:
            f32_gemm_reduce_kernel<EpilogueTag::Relu6><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::Tanh:
            f32_gemm_reduce_kernel<EpilogueTag::Tanh><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::LeakyRelu:
            f32_gemm_reduce_kernel<EpilogueTag::LeakyRelu><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        case EpilogueActivateType::Elu:
            f32_gemm_reduce_kernel<EpilogueTag::Elu><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        default:
            f32_gemm_reduce_kernel<EpilogueTag::Generic><<<rgrid, kThreads, 0, stream>>>(q, splits);
            break;
        }
        detail::gemm_workspace_free(partial_ws, stream);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess && std::getenv("NNOPS_GEMM_LOG") != nullptr) {
            std::fprintf(stderr,
                         "f32 gemm (split) launch failed: %s m=%lld n=%lld k=%lld lda=%lld "
                         "ldb=%lld tile=%dx%dx%d smem=%d\n",
                         cudaGetErrorString(err), (long long)call.m, (long long)call.n,
                         (long long)call.k, (long long)call.lda, (long long)call.ldb, S::BM,
                         S::BN, S::BK, S::panel_bytes(call.trans_a, call.trans_b));
        }
        return err == cudaSuccess;
    }

    launch(dim3(grid.x, grid.y, unsigned(q.batch)));
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess && std::getenv("NNOPS_GEMM_LOG") != nullptr) {
        std::fprintf(stderr,
                     "f32 gemm launch failed: %s m=%lld n=%lld k=%lld lda=%lld ldb=%lld "
                     "tile=%dx%dx%d smem=%d trans_a=%d trans_b=%d\n",
                     cudaGetErrorString(err), (long long)call.m, (long long)call.n,
                     (long long)call.k, (long long)call.lda, (long long)call.ldb, S::BM, S::BN,
                     S::BK, S::panel_bytes(call.trans_a, call.trans_b), int(call.trans_a),
                     int(call.trans_b));
    }
    return err == cudaSuccess;
}

/// The grid gate: below a full wave the per-block fill and the epilogue
/// dominate the tile, so the narrow-m loops are the better engine there and
/// the ladder hands them the call first.
inline bool f32_grid_fills(const F32Call& call, const TileDesc& tile)
{
    const int sm = detail::device_sm_count();
    if (sm <= 0) {
        return true;
    }
    const int64_t blocks =
        ((call.m + tile.bm - 1) / tile.bm) * ((call.n + tile.bn - 1) / tile.bn) * call.batch;
    return blocks >= int64_t(sm);
}

} // namespace


} // namespace nnops::backend::cuda
