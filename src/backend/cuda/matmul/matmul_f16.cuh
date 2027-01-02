/// @file matmul_f16.cuh
/// @brief A hand-written 16-bit GEMM: raw PTX (mma.sync / ldmatrix / cp.async)
///        instead of a library tile. The per-warp value tile and the CTA shape
///        are compile-time knobs (`F16TileShape`); the tile menu and the host's
///        automatic pick live in matmul_f16_support.cuh and matmul_f16.cu.
///
/// ncu puts the 32x32 warp tile at ~66% of the shared-memory pipe with no pipe
/// above 90% -- shared-memory traffic and occupancy, not the tensor pipe, are
/// what that tile costs. The deep row re-cuts the CTA as a 128x128x32 tile on
/// four warps as a 2x2 grid, so each warp owns a 64x64 value tile and the
/// ldmatrix traffic per MAC halves. The register mapping is spelled out below
/// from the m16n8k16 layout.
///
/// The CTA shape is a template parameter (`F16TileShape`) rather than a set of
/// constants, so the search instantiates a handful and the host picks one: the
/// per-warp value tile, the warp grid, the k depth and the cp.async ring depth.
/// Shared memory is dynamic and one union covers both the cp.async panels and
/// the epilogue staging, so a 128x128x64 three-stage tile with a 128x128
/// write-back buffer fits in what the panels alone would need.
///
/// The element type is a template parameter too. f16 and bf16 share every
/// register path -- ldmatrix, the 16 B cp.async copies and the fragment map are
/// bit-agnostic -- and differ only in the mma opcode and the f32 conversion.
///
/// The epilogue is staged through that shared memory instead of writing half
/// lanes straight to global: the accumulator fragment hands each lane two
/// adjacent columns eight rows apart, which is a 4 B store per element pair and
/// a scattered pattern even then. Staging turns it into 16 B stores of eight
/// consecutive columns, one per thread per pass, with alpha applied on the way
/// in -- the same shape the CPU kernels' write-back helpers produce.
///
/// Covers A row-major or transposed with B either k-major `[N, K]` (Linear's
/// weight, MatMul's transposed B) or n-major `[K, N]`, plus the batch axis and
/// the operator epilogue. The conv A-gather builds the same panels out of a
/// convolution instead of a dense operand.
///
/// Fragment map for `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`:
///   - A (16x16 per atom): lane l's ldmatrix address is row (l%16) at half
///     8*(l/16); one `ldmatrix.x4` yields the atom's four A registers in order
///     (rows 0-7, k 0-7), (8-15, 0-7), (0-7, 8-15), (8-15, 8-15) = a0..a3.
///   - B (8x16 per atom): the same address shape over the `[n][k]` panel, and
///     the same four matrices land as (atom j: b0, b1) = (m0, m2) and
///     (atom j+1: b0, b1) = (m1, m3). An `[k][n]` panel is read with
///     `ldmatrix.trans`, whose four matrices are already the two atoms' b0/b1 in
///     order -- the transposed 8x8 block is exactly the fragment's
///     (n = l/4, k = 2*(l%4)) layout.
///   - C (16x8 per atom): lane l holds (m = l/4, n = 2*(l%4)) plus the +1
///     column and the +8 row.

#pragma once

#include "matmul_dense_host.hpp"
#include "matmul_epilogue.cuh"
#include "ptx.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace nnops::backend::cuda {

/// One instantiation of the kernel. The per-warp value tile is the primary
/// knob -- it is what the ldmatrix traffic per MAC is drawn from -- and the CTA
/// tile is what the warp grid multiplies it into. Every derived value is a
/// compile-time constant, so a tile costs nothing at run time and the search is
/// a switch.
template <int WarpM_, int WarpN_, int WarpsM_, int WarpsN_, int BK_, int ST_, int Swz_ = 1,
          bool StagedEpi_ = true, int MinBlocks_ = 1, int Raster_ = 0>
struct F16TileShape {
    static constexpr int WM = WarpM_;  ///< rows per warp (16-row atoms)
    static constexpr int WN = WarpN_;  ///< columns per warp (8-col atoms)
    static constexpr int MA = WM / 16; ///< m atoms per warp
    static constexpr int NA = WN / 8;  ///< n atoms per warp
    static constexpr int wm = WarpsM_; ///< warps along m
    static constexpr int wn = WarpsN_; ///< warps along n
    static constexpr int threads = wm * wn * 32;
    /// L2 rasterization strip: the CTAs of one strip walk n before m, so the
    /// strip's B panels are the ones still in the cache. 0 keeps the plain
    /// (m, n) order. The f32 engine's tile knob, ported.
    static constexpr int Raster = Raster_;
    static constexpr int BM = WM * wm; ///< rows per CTA
    static constexpr int BN = WN * wn; ///< columns per CTA
    static constexpr int BK = BK_;     ///< reduction depth per stage
    static constexpr int stages = ST_; ///< cp.async ring depth
    /// `__launch_bounds__` minimum blocks: it caps the register count, which is
    /// what stands between the small tiles and a fourth resident block.
    static constexpr int MinBlocks = MinBlocks_;
    /// Panel layout: 1 = the XOR swizzle (no padding bytes), 0 = a plain skewed
    /// stride. These are the two standard trades, and the search measures both.
    static constexpr int Swz = Swz_;
    /// Whether the epilogue stages through shared memory (16 B stores) or writes
    /// the accumulator fragment straight out (4 B stores).
    static constexpr bool StagedEpi = StagedEpi_;
    /// A skewed panel adds eight elements to the row so consecutive rows land on
    /// different bank quads -- the padding the XOR swizzle exists to avoid.
    static constexpr int kSkew = Swz_ == 0 ? 8 : 0;
    static constexpr int LDA = BK + kSkew; ///< k-major row halves
    static constexpr int LDT = BM + kSkew; ///< m-major row halves (A transposed)
    static constexpr int LDN = BN + kSkew; ///< n-major row halves
    static constexpr int kKSteps = BK / 16;
    static constexpr int kNChunks = BN / 8;
    /// One fill pass is one 16 B vector per thread: BK/8 vectors along a k row,
    /// so a pass covers threads/(BK/8) rows of either panel.
    static constexpr int kVecPerRow = BK / 8;
    static constexpr int kRowsPerPass = threads / kVecPerRow;
    /// The panels and the epilogue share one buffer; the union is the larger.
    /// Each panel is sized to the larger of its two arrival orders, so one
    /// buffer serves every pose.
    static constexpr int kAMax = BM * LDA > BK* LDT ? BM* LDA : BK* LDT;
    static constexpr int kBMax = BN * LDA > BK* LDN ? BN* LDA : BK* LDN;
    static constexpr int kPanelHalves = stages * (kAMax + kBMax);
    /// The staged epilogue's buffer. A direct-epilogue tile never touches it,
    /// so it reserves none -- which is what lets a wide direct tile live two to
    /// an SM.
    static constexpr int kEpiHalves = StagedEpi_ ? BM * LDN : 0;
    static constexpr int kSmemHalves = kPanelHalves > kEpiHalves ? kPanelHalves : kEpiHalves;
    static constexpr int kSmemBytes = kSmemHalves * int(sizeof(__half));

    static_assert(WM % 16 == 0, "the warp tile must hold whole 16-row atoms");
    static_assert(WN % 8 == 0, "the warp tile must hold whole 8-column atoms");
    static_assert(BK % 16 == 0, "BK must hold whole m16n8k16 steps");
    static_assert(BM % kRowsPerPass == 0 && BN % kRowsPerPass == 0,
                  "a fill pass must divide both panels into whole row blocks");
    static_assert(BK >= 32 || BN >= 64, "the swizzle needs eight 16 B chunks");
    static_assert(kSmemBytes <= 227 * 1024, "the tile must fit one SM's memory");
};

/// The dense block plus the 16-bit engine's two extras: the split-plane count
/// and the chunked f16 accumulator.
struct F16Params : GemmParams {
    /// How many planes `partial` holds. The reduce pass used to read it off
    /// `gridDim.y`, which is why that launch duplicated the whole sum once per
    /// split -- an 18.4 us pass on 197x768x3072 against a 6 us one.
    int split_k = 1;
    /// 1 when `partial` holds `Elem` planes instead of f32 ones. The
    /// f16-accumulate engine's plane is the packed half sum it already has, so
    /// the narrow plane loses nothing -- the reduce widens each half to f32 --
    /// and it halves the split's write and read traffic. bf16 sums in f32 and
    /// keeps the wide plane (0).
    int partial16 = 0;
    /// The chunked f16 accumulator: the local f16 sum is added into this f16
    /// plane ([batch][m][n], dense) every `chunk_tiles` k tiles and zeroed.
    /// That is the CPU backend's k-block accumulation -- an fp16 partial sum
    /// per block, the destination holding the running total -- with the plane
    /// in device memory, which is what keeps the registers free for a wider
    /// tile. Null when one chunk covers the reduction; a split's f32 plane is
    /// the accumulator instead.
    void* gacc = nullptr;
    int chunk_tiles = 0; ///< k tiles per f16 chunk; 0 leaves the sum whole
};

/// The k-major panel swizzle (LeetCUDA's scheme): a row is BK/8 16 B chunks, and
/// the chunk index is XORed with the low row bits, so the eight rows one
/// ldmatrix reads land on different bank quads. It is an involution, so the fill
/// and the read use the same function, and it costs no padding bytes -- which is
/// what lets the panels share the epilogue buffer.
template <class S> __device__ __forceinline__ int f16_swz(int row, int col)
{
    if constexpr (S::Swz == 0) {
        return row * S::LDA + col;
    } else {
        constexpr int kMask = S::LDA / 8 - 1;
        const int chunk = (col >> 3) ^ (row & kMask);
        return row * S::LDA + (chunk << 3) + (col & 7);
    }
}

/// The n-major B panel `[k][n]`: its row is a whole BN tile wide, a multiple of
/// the bank cycle, so only the chunk index can spread the rows one
/// ldmatrix.trans reads. The mask is the panel's chunk count, not eight: an x4
/// load reads sixteen k rows (0-7 and 8-15 for the two n halves), and a
/// seven-bit mask would give those two groups the same chunk -- a 2-way bank
/// conflict on every B load, which is what put this pose 20% behind the k-major
/// one.
/// The m-major A panel `[k][m]`: the n-major B scheme, one BM-wide row.
template <class S> __device__ __forceinline__ int f16_swz_t(int row, int col)
{
    if constexpr (S::Swz == 0) {
        return row * S::LDT + col;
    } else {
        constexpr int kMask = (S::BM / 8) >= 16 ? 15 : ((S::BM / 8) - 1);
        const int chunk = (col >> 3) ^ (row & kMask);
        return row * S::LDT + (chunk << 3) + (col & 7);
    }
}

template <class S> __device__ __forceinline__ int f16_swz_n(int row, int col)
{
    if constexpr (S::Swz == 0) {
        return row * S::LDN + col;
    } else {
        constexpr int kMask = (S::BN / 8) >= 16 ? 15 : ((S::BN / 8) - 1);
        const int chunk = (col >> 3) ^ (row & kMask);
        return row * S::BN + (chunk << 3) + (col & 7);
    }
}

/// The epilogue buffer `[bm][bn]`, swizzled the same way: the write is a lane's
/// element pair and the read is a thread's 16 B, and both want eight row groups
/// apart.
template <class S> __device__ __forceinline__ int f16_epi_offset(int row, int col)
{
    if constexpr (S::Swz == 0) {
        return row * S::LDN + col;
    } else {
        constexpr int kMask = (S::BN / 8) >= 8 ? 7 : (S::BN / 8 - 1);
        const int chunk = (col >> 3) ^ (row & kMask);
        return row * S::BN + (chunk << 3) + (col & 7);
    }
}

/// bf16 and f16 differ in exactly two places: the mma opcode, and the f32
/// conversion the epilogue and the reduce pass need. Everything else is bits.
template <class Elem>
__device__ __forceinline__ void f16_mma(float* acc, const uint32_t* a, const uint32_t* b)
{
    if constexpr (std::is_same_v<Elem, __nv_bfloat16>) {
        mma_m16n8k16_bf16_f32(&acc[0], &acc[1], &acc[2], &acc[3], a[0], a[1], a[2], a[3], b[0],
                              b[1], acc[0], acc[1], acc[2], acc[3]);
    } else {
        mma_m16n8k16_f32(&acc[0], &acc[1], &acc[2], &acc[3], a[0], a[1], a[2], a[3], b[0], b[1],
                         acc[0], acc[1], acc[2], acc[3]);
    }
}

/// The f16-accumulate opcode. On GA10x it runs at twice the rate of the
/// f32-accumulate one, because the accumulator fragment is half the registers:
/// each m16n8 atom's four products land in two .f16x2 registers, one per row
/// half, each holding the atom's adjacent column pair. The price is a rounding
/// of the running sum every k step -- bounded by the chunked fold below, which
/// restarts the f16 sum from zero and widens the partials to f32. bf16 has no
/// such opcode wired here.
template <class Elem>
__device__ __forceinline__ void f16_mma_acc16(uint32_t* acc, const uint32_t* a, const uint32_t* b)
{
    static_assert(std::is_same_v<Elem, __half>, "f16 accumulation is an f16-element path");
    mma_m16n8k16_f16(&acc[0], &acc[1], a[0], a[1], a[2], a[3], b[0], b[1], acc[0], acc[1]);
}

template <class S>
__device__ __forceinline__ void f16_acc16_zero(uint32_t (&acc)[S::MA][S::NA][2])
{
#pragma unroll
    for (int i = 0; i < S::MA; ++i)
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            acc[i][j][0] = 0u;
            acc[i][j][1] = 0u;
        }
}

/// The chunked-accumulation fold: add the running f16 sum into the f32 carry
/// and zero it. A native f16 accumulator rounds the running sum every k step,
/// and the rounding is relative to the sum's magnitude, so the error is a
/// random walk against the whole reduction length. Restarting the f16 sum every
/// `kAcc16FoldK` elements -- the way the CPU kernels start each k block at zero
/// and widen the partials -- bounds the walk to that chunk, while the carry
/// stays exact f32. This is what keeps a deep reduction's error proportional to
/// the chunk instead of to K.
template <class S>
__device__ __forceinline__ void f16_acc16_fold(uint32_t (&acc)[S::MA][S::NA][2],
                                               float (&carry)[S::MA][S::NA][4])
{
#pragma unroll
    for (int i = 0; i < S::MA; ++i)
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            // One packed convert per register: the register is already the
            // atom's adjacent column pair.
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&acc[i][j][0]));
            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&acc[i][j][1]));
            carry[i][j][0] += lo.x;
            carry[i][j][1] += lo.y;
            carry[i][j][2] += hi.x;
            carry[i][j][3] += hi.y;
            acc[i][j][0] = 0u;
            acc[i][j][1] = 0u;
        }
}

/// How many k elements one f16 running sum covers. The CPU reference widens
/// every add; the tensor core cannot, so this is the granularity the two
/// implementations agree on: 512 keeps the rounding walk to 32 MMA steps, which
/// measured within 2x of the f32-accumulate reference at every ONNX K.
constexpr int kAcc16FoldK = 512;

template <class Elem> __device__ __forceinline__ Elem gemm_from_float(float v)
{
    if constexpr (std::is_same_v<Elem, __nv_bfloat16>) {
        return __float2bfloat16(v);
    } else {
        return __float2half(v);
    }
}

/// Two adjacent columns as one 4 B store; the accumulator fragment always pairs
/// them, so the epilogue never writes an element on its own.
template <class Elem> __device__ __forceinline__ uint32_t gemm_pack2(float lo, float hi)
{
    if constexpr (std::is_same_v<Elem, __nv_bfloat16>) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&v);
    } else {
        const __half2 v = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&v);
    }
}

template <class Elem> __device__ __forceinline__ Elem gemm_zero()
{
    return gemm_from_float<Elem>(0.0f);
}

/// One k step's fragments: four ldmatrix reads per m atom and two per n atom.
/// Shared by the two accumulation modes -- the fragments are the same bits
/// whichever register the products land in.
template <class S, class Elem, bool TransA, bool TransB>
__device__ __forceinline__ void f16_tile_fragments(const Elem* sA, const Elem* sB, int warp_m,
                                                   int warp_n, int lane, int kcol,
                                                   uint32_t (&frA)[S::MA][4],
                                                   uint32_t (&frB)[S::NA][2], int a_row0 = 0)
{
    constexpr int MA = S::MA, NA = S::NA;
    const int ld_row = lane % 16;
    const int ld_col = (lane / 16) * 8;
#pragma unroll
    for (int i = 0; i < MA; ++i) {
        if constexpr (!TransA) {
            // `a_row0` shifts the A rows inside the panel: the conv band holds
            // one input row and a tap windows into it.
            const Elem* src =
                &sA[f16_swz<S>(a_row0 + warp_m * S::WM + i * 16 + ld_row, kcol + ld_col)];
            ldmatrix_x4(&frA[i][0], &frA[i][1], &frA[i][2], &frA[i][3], src);
        } else {
            // `[k][m]` transposed on load: (k0-7,m0-7) and (k8-15,m0-7) land
            // as a0/a2, the m+8 pair as a1/a3.
            const Elem* src =
                &sA[f16_swz_t<S>(kcol + ld_row, warp_m * S::WM + i * 16 + ld_col)];
            uint32_t r0, r1, r2, r3;
            ldmatrix_x4_trans(&r0, &r1, &r2, &r3, src);
            frA[i][0] = r0;
            frA[i][1] = r2;
            frA[i][2] = r1;
            frA[i][3] = r3;
        }
    }
#pragma unroll
    for (int j = 0; j < NA; j += 2) {
        uint32_t r0, r1, r2, r3;
        if constexpr (TransB) {
            // `[n][k]`: the four 8x8 panels are (n0-7,k0-7), (n8-15,k0-7),
            // (n0-7,k8-15), (n8-15,k8-15).
            const Elem* src = &sB[f16_swz<S>(warp_n * S::WN + j * 8 + ld_row, kcol + ld_col)];
            ldmatrix_x4(&r0, &r1, &r2, &r3, src);
            frB[j][0] = r0;
            frB[j][1] = r2;
            frB[j + 1][0] = r1;
            frB[j + 1][1] = r3;
        } else {
            // `[k][n]` transposed on load: (k0-7,n0-7), (k8-15,n0-7),
            // (k0-7,n8-15), (k8-15,n8-15) are the two atoms' b0/b1.
            const Elem* src =
                &sB[f16_swz_n<S>(kcol + ld_row, warp_n * S::WN + j * 8 + ld_col)];
            ldmatrix_x4_trans(&r0, &r1, &r2, &r3, src);
            frB[j][0] = r0;
            frB[j][1] = r1;
            frB[j + 1][0] = r2;
            frB[j + 1][1] = r3;
        }
    }
}

/// One staged pair of panels through the warp's MMA grid: four ldmatrix reads per
/// m atom and two per n atom, then the m16n8k16 products. The panels are indexed
/// in `S`'s own layouts, so a kernel that fills them by any means -- a dense copy
/// or a convolution gather -- can call this for its mainloop.
template <class S, class Elem, bool TransA, bool TransB>
__device__ __forceinline__ void f16_gemm_tile(const Elem* sA, const Elem* sB, int warp_m,
                                              int warp_n, int lane, float (&acc)[S::MA][S::NA][4])
{
    uint32_t frA[S::MA][4];
    uint32_t frB[S::NA][2];
#pragma unroll
    for (int ks = 0; ks < S::kKSteps; ++ks) {
        f16_tile_fragments<S, Elem, TransA, TransB>(sA, sB, warp_m, warp_n, lane, ks * 16, frA,
                                                    frB);
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                f16_mma<Elem>(acc[i][j], frA[i], frB[j]);
            }
        }
    }
}

/// The same tile through the f16-accumulate opcode. The accumulator is two
/// .f16x2 registers an atom instead of four floats, which is both the double
/// tensor-core rate and 16 registers back on a 32x32 warp tile -- the shallow
/// tiles the ONNX shapes run on are register-capped, so the extra residency is
/// the second half of the trade.
template <class S, class Elem, bool TransA, bool TransB>
__device__ __forceinline__ void f16_gemm_tile_acc16(const Elem* sA, const Elem* sB, int warp_m,
                                                    int warp_n, int lane,
                                                    uint32_t (&acc)[S::MA][S::NA][2])
{
    uint32_t frA[S::MA][4];
    uint32_t frB[S::NA][2];
#pragma unroll
    for (int ks = 0; ks < S::kKSteps; ++ks) {
        f16_tile_fragments<S, Elem, TransA, TransB>(sA, sB, warp_m, warp_n, lane, ks * 16, frA,
                                                    frB);
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                f16_mma_acc16<Elem>(acc[i][j], frA[i], frB[j]);
            }
        }
    }
}

/// The lane-constant half of a pipelined warp's ldmatrix addresses: the
/// swizzled byte offset of every m atom's and n-atom pair's first k step. The
/// rest -- the k step and the stage ring -- is added at the call site, where
/// both are compile-time or one add away. Computing the swizzle once instead of
/// once per tile is worth ~40 of the ~220 integer instructions a k tile used to
/// carry: the swizzled index is invariant across the whole mainloop, and ptxas
/// stopped hoisting it as the register file filled up.
template <class S, bool TransA, bool TransB>
struct F16LaneOff {
    uint32_t a[S::MA];          ///< A panel bytes, atom i, k step 0
    uint32_t b[S::NA / 2];      ///< B panel bytes, n-atom pair j, k step 0
};

template <class S, bool TransA, bool TransB>
__device__ __forceinline__ F16LaneOff<S, TransA, TransB>
f16_lane_off(int warp_m, int warp_n, int lane, int a_row0 = 0)
{
    const int ld_row = lane % 16;
    const int ld_col = (lane / 16) * 8;
    F16LaneOff<S, TransA, TransB> o;
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        if constexpr (!TransA) {
            o.a[i] = uint32_t(f16_swz<S>(a_row0 + warp_m * S::WM + i * 16 + ld_row, ld_col)) * 2u;
        } else {
            o.a[i] = uint32_t(f16_swz_t<S>(ld_row, warp_m * S::WM + i * 16 + ld_col)) * 2u;
        }
    }
#pragma unroll
    for (int j = 0; j < S::NA; j += 2) {
        if constexpr (TransB) {
            o.b[j / 2] = uint32_t(f16_swz<S>(warp_n * S::WN + j * 8 + ld_row, ld_col)) * 2u;
        } else {
            o.b[j / 2] = uint32_t(f16_swz_n<S>(ld_row, warp_n * S::WN + j * 8 + ld_col)) * 2u;
        }
    }
    return o;
}

/// One k step's fragments from a shared-window byte address plus the lane
/// offsets above. The only per-step term is a single add or XOR: a row-major
/// panel (k along the row) moves 16 halves into the next pair of swizzle chunks,
/// which is bit 4 of the index -- an XOR of 32 bytes, safe because the row
/// stride is 64 B or more -- while a column-major panel (k down the rows) moves
/// sixteen rows, a compile-time stride.
template <class S, bool TransA, bool TransB>
__device__ __forceinline__ void f16_fragments_u32(uint32_t sA, uint32_t sB,
                                                  const uint32_t (&aoff)[S::MA],
                                                  const uint32_t (&boff)[S::NA / 2], int kstep,
                                                  uint32_t (&frA)[S::MA][4],
                                                  uint32_t (&frB)[S::NA][2])
{
    // One k step is sixteen halves. A row-major panel moves two swizzle chunks
    // per step, so bit 4 of the index flips once per step -- an XOR of 32 bytes
    // per step, and the low lane bit keeps the sixteen k halves of a step in the
    // same two chunks of their row. A column-major panel moves sixteen rows.
    //
    // The XOR lands on the panel-relative offset, never on the absolute address:
    // an address-level XOR only stays inside the row when the panel base is
    // 128 B aligned, and the conv kernels put the row and tap tables in shared
    // memory ahead of the panels -- 1856 B at a 128-row tile, i.e. 64 B off a
    // 128 B boundary, which carried the XOR into the neighbouring row and made
    // the two 128-voxel tiles read a wrong A panel for the upper half of k.
    const uint32_t ka = TransA ? uint32_t(kstep) * 2u * uint32_t(S::LDT)
                               : uint32_t(kstep / 16) * 32u;
    const uint32_t kb = TransB ? uint32_t(kstep / 16) * 32u
                               : uint32_t(kstep) * 2u * uint32_t(S::BN);
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        if constexpr (!TransA) {
            ldmatrix_x4_at(&frA[i][0], &frA[i][1], &frA[i][2], &frA[i][3], sA + (aoff[i] ^ ka));
        } else {
            uint32_t r0, r1, r2, r3;
            ldmatrix_x4_trans_at(&r0, &r1, &r2, &r3, sA + aoff[i] + ka);
            frA[i][0] = r0;
            frA[i][1] = r2;
            frA[i][2] = r1;
            frA[i][3] = r3;
        }
    }
#pragma unroll
    for (int j = 0; j < S::NA; j += 2) {
        if constexpr (TransB) {
            uint32_t r0, r1, r2, r3;
            ldmatrix_x4_at(&r0, &r1, &r2, &r3, sB + (boff[j / 2] ^ kb));
            frB[j][0] = r0;
            frB[j][1] = r2;
            frB[j + 1][0] = r1;
            frB[j + 1][1] = r3;
        } else {
            uint32_t r0, r1, r2, r3;
            ldmatrix_x4_trans_at(&r0, &r1, &r2, &r3, sB + boff[j / 2] + kb);
            frB[j][0] = r0;
            frB[j][1] = r1;
            frB[j + 1][0] = r2;
            frB[j + 1][1] = r3;
        }
    }
}

/// The f32-accumulate tile from the same precomputed forms, for the conv
/// kernels: they pose `!TransA && !TransB` and their warp tile is the same
/// shape family, so the lane offsets are the same object.
template <class S, class Elem, bool TransA, bool TransB>
__device__ __forceinline__ void f16_gemm_tile_u32(uint32_t sA, uint32_t sB,
                                                  const uint32_t (&aoff)[S::MA],
                                                  const uint32_t (&boff)[S::NA / 2],
                                                  float (&acc)[S::MA][S::NA][4])
{
    uint32_t frA[S::MA][4];
    uint32_t frB[S::NA][2];
#pragma unroll
    for (int ks = 0; ks < S::kKSteps; ++ks) {
        f16_fragments_u32<S, TransA, TransB>(sA, sB, aoff, boff, ks * 16, frA, frB);
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                f16_mma<Elem>(acc[i][j], frA[i], frB[j]);
            }
        }
    }
}

template <class S, class Elem, bool TransA, bool TransB>
__device__ __forceinline__ void f16_gemm_tile_acc16_u32(uint32_t sA, uint32_t sB,
                                                        const uint32_t (&aoff)[S::MA],
                                                        const uint32_t (&boff)[S::NA / 2],
                                                        uint32_t (&acc)[S::MA][S::NA][2])
{
    uint32_t frA[S::MA][4];
    uint32_t frB[S::NA][2];
#pragma unroll
    for (int ks = 0; ks < S::kKSteps; ++ks) {
        f16_fragments_u32<S, TransA, TransB>(sA, sB, aoff, boff, ks * 16, frA, frB);
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                f16_mma_acc16<Elem>(acc[i][j], frA[i], frB[j]);
            }
        }
    }
}


/// The cross-tile pipeline's tile, for any k depth. Each k step's fragments are
/// loaded one step ahead of the MMA that consumes them, and the previous tile's
/// last k step -- already in registers -- is issued before this tile's first
/// product, so the tensor pipe restarts the instant the barrier lifts and both
/// ldmatrix groups land under products instead of stalling the warp.
///
/// Two fragment sets are live whatever `kKSteps` is, and the even count is what
/// pins the last step in `p`: the next tile issues exactly that set first. The
/// deep rows run it at BK=32 (two steps); the step offsets come from `ks` so the
/// protocol also covers the four-step BK=64 tiles. The conv gathers tried that
/// and lost (see `ConvShapeH16`'s note in conv2d.cu): their loop is short enough
/// that the tile's occupancy, not the barrier, is the lever.
template <class S, class Elem, bool TransA, bool TransB>
__device__ __forceinline__ void f16_acc16_pipe_tile_u32(
    uint32_t sA, uint32_t sB, const uint32_t (&aoff)[S::MA], const uint32_t (&boff)[S::NA / 2],
    uint32_t (&qA)[S::MA][4], uint32_t (&qB)[S::NA][2], uint32_t (&pA)[S::MA][4],
    uint32_t (&pB)[S::NA][2], uint32_t (&acc)[S::MA][S::NA][2], bool& have)
{
    static_assert(S::kKSteps % 2 == 0, "the pipeline carries an even number of k steps");
    f16_fragments_u32<S, TransA, TransB>(sA, sB, aoff, boff, 0, qA, qB);
    if (have) {
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
#pragma unroll
            for (int j = 0; j < S::NA; ++j) f16_mma_acc16<Elem>(acc[i][j], pA[i], pB[j]);
        }
    }
#pragma unroll
    for (int ks = 1; ks < S::kKSteps; ++ks) {
        if (ks & 1) {
            f16_fragments_u32<S, TransA, TransB>(sA, sB, aoff, boff, ks * 16, pA, pB);
#pragma unroll
            for (int i = 0; i < S::MA; ++i) {
#pragma unroll
                for (int j = 0; j < S::NA; ++j) f16_mma_acc16<Elem>(acc[i][j], qA[i], qB[j]);
            }
        } else {
            f16_fragments_u32<S, TransA, TransB>(sA, sB, aoff, boff, ks * 16, qA, qB);
#pragma unroll
            for (int i = 0; i < S::MA; ++i) {
#pragma unroll
                for (int j = 0; j < S::NA; ++j) f16_mma_acc16<Elem>(acc[i][j], pA[i], pB[j]);
            }
        }
    }
    have = true;
}

/// The kernel entry points live in matmul_f16_kernel.cuh and are instantiated
/// by the per-tile translation units (matmul_f16_tile_*.cu, matmul_bf16_tile_*.cu),
/// so a caller that only needs the tile shapes and the device primitives does
/// not instantiate them.

} // namespace nnops::backend::cuda
