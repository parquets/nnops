/// @file conv2d.cu
/// @brief CUDA Conv2D — one implicit-GEMM kernel on NHWC activations.
///
/// The convolution is posed as a GEMM: M is the output pixel axis, N the output
/// channels of one group, K the reduction over IC/G × KH × KW. The activation is
/// the gathered operand and therefore lives on A, whose shared-memory tile is
/// filled tap by tap with a bounds check that zeroes the padding ring; the weight
/// is B, read straight out of global memory. An NHWC activation carries the
/// channels innermost, so the weight is HWIO and the k-flattening is
/// channel-major inside a tap (k = tap·ICG + ic); the weight's fill and the
/// gather walk are both built for that order.
///
/// Shape indices follow the library's convention: an NHWC activation's dims are
/// the storage order, [N, H, W, C]. The epilogue writes through the operator's
/// own address arithmetic rather than a strided C tensor, because an NHWC row is
/// padded to a 32 B pitch and the pixel axis is only uniform inside one row. add_to reads the old output at that same
/// address before overwriting it, so the residual lands after the activation as
/// it does on the CPU.
///
/// The grid is one block per 64-pixel by 64-channel tile per batch·group slice,
/// which starves the machine once the plane shrinks: 14x14x256 is 16 blocks
/// against 114 resident slots (three blocks a SM at 30 KB of f32 tile or 32 KB
/// of f16). Those calls cut the reduction instead — blockIdx.z then carries
/// (batch·group)·splits + split, each block owns a proportional k range and
/// writes an f32 accumulator plane, and a second kernel sums the planes and runs
/// the epilogue once. That is what takes 14x14x256 k3 from 0.21 to 0.066 ms and
/// the 7x7x512 tail from 0.059 to 0.023 ms.
///
/// A 1x1 weight at unit stride is never gathered at all: it is the dense GEMM's
/// `[pixels][IC] x [IC][OC]` with the activation row as A, so
/// conv_pointwise_gemm hands that pose to the matmul engine — its shallow tile,
/// which is the shape a short-K product wants — once the reduction is deep
/// enough to beat this kernel. Everything below that threshold stays here.
///
/// f32, f16 and bf16 in the dense kernels; a Winograd weight never reaches them
/// (the dispatch refuses it) and a prepacked weight is opaque to them. The
/// quantized family (an s8 weight against a pre-quantized u8/s8 activation) is
/// conv2d_i8.cu: its own kernel pair, its own split-K reduce and its own
/// prepacked weight. What both families walk — the parameter block, the A-tile
/// row walk, the tap decode, the output addressing and the split-K planner —
/// is conv2d_common.cuh.

#include "conv2d_common.cuh" // params, A-tile row walk, tap decode, split-K planner
#include "conv2d_i8.cuh"      // the quantized route's entry
#include "../matmul/gemm_common.cuh"
#include "../matmul/matmul_op.cuh" // the dense GEMM the 1x1 route borrows
#include "../matmul/matmul_f16.cuh"
#include "../matmul/matmul_f32.cuh"
#include "conv_panel.cuh"
#include "nnops/ops/conv2d.hpp"

namespace nnops::backend::cuda {
namespace {

/// Element (n, k) of one group's weight, walked through its own strides so a
/// padded or sliced weight tensor is read correctly. The k-flattening is
/// channel-major inside a tap (HWIO): k = tap·ICG + ic.
template <class Elem>
__device__ inline Elem conv_weight(const ConvParams& p, const void* base, int n, int k)
{
    const int tap = k / p.icg;
    const int ic = k - tap * p.icg;
    const int kh = tap / p.kw;
    const int kw = tap - kh * p.kw;
    return static_cast<const Elem*>(base)[int64_t(n) * p.w_n + int64_t(ic) * p.w_ic +
                                          int64_t(kh) * p.w_kh + int64_t(kw) * p.w_kw];
}



/// The vector fill, one 16 B vector per (row, k-group): k is the innermost
/// axis, so a group of `kGroup` consecutive k is a run of whole channels
/// inside a single tap -- contiguous in the activation and contiguous in the
/// shared tile, so both the load and the store are one 16 B move. This is the
/// im2col pack the reference kernels do; element-at-a-time it cost 40-70% of the
/// kernel, since a 2-byte scalar load per element halves the traffic a request
/// can carry.
///
/// The copy is `cp.async`: the padding ring's zero fill becomes the copy's own
/// src-size operand, and the gather's latency retires at the ring's wait instead
/// of stalling the warp at the load (ncu put that stall, `long_scoreboard`, third
/// in the wide tile's mix at 1.66 cycles an issued instruction).
/// `Interior` is the whole tile's verdict (see `conv_tile_interior`): every row's
/// nine taps land inside the activation, so the padding test -- three compares
/// and two selects a vector -- and the copy's zero fill both go away, and the
/// fill is left as the row loop's addresses and one copy each.
template <class Elem, int bK, int Rows, bool Interior, class SmemA>
__device__ inline void conv_fill_a_vec(const ConvParams& p, SmemA sA, int stage, const Elem* in,
                                       const ConvRows& rows, int koff, int dh, int dw, bool k_ok)
{
    constexpr int kGroup = 16 / int(sizeof(Elem)); // one 16 B vector of k
    using Vec = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;

    const int kg = int(threadIdx.x) % (bK / kGroup);
    const Elem* const base = in + koff;

    // `Rows` is the tile's own count, not a runtime value: the loop then unrolls
    // whole and the row table is indexed by constants, which is what keeps it in
    // registers. A rolled loop (a `count` bound or a break) turned every table
    // read into a select chain over the four slots, worth 40-70 instructions a
    // tile on the wide planes.
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        Vec* const dst = reinterpret_cast<Vec*>(&sA(rows.row[i], kg * kGroup, stage));
        if constexpr (Interior) {
            // The k tail is still a k tail: the copy stays, zero-filled.
            cp_async_ca_16B_pred(dst, k_ok ? base + rows.off[i] : in, k_ok);
        } else {
            const int ih = rows.oh0[i] + dh;
            const int iw = rows.ow0[i] + dw;
            const bool ok = k_ok && rows.ok[i] && unsigned(ih) < unsigned(p.ih) &&
                            unsigned(iw) < unsigned(p.iw);
            // `in` is a valid 16 B-aligned address for the zero-filled form, so
            // the copy never sees an out-of-range pointer even when off.
            cp_async_ca_16B_pred(dst, ok ? base + rows.off[i] : in, ok);
        }
    }
}

/// The fill's call form, with the tile's row count resolved once: the kernel
/// picks the copy flavor and the interior verdict, and this binds the row loop
/// to a constant.
template <class Elem, class S, int bM, int bK, bool Interior, class SmemA>
__device__ inline void fill_a_vec(const ConvParams& p, SmemA sA, int stage, const Elem* in,
                                  const ConvRows& rows, const ConvKDec& d)
{
    conv_fill_a_vec<Elem, bK, conv_rows_per_thread<Elem, S::threads, bM, bK>(), Interior>(
        p, sA, stage, in, rows, d.koff, d.dh, d.dw, d.ok);
}

/// Whether every row of this thread's share of the tile reads inside the
/// activation for all nine taps: the A fill's padding test is then dead, and the
/// tile takes the fill's interior form. ORed across the block -- it is the
/// tile's verdict, not a thread's -- by the caller, at one barrier before the k
/// loop; every row of the tile is some thread's, so the OR covers the tile.
__device__ inline bool conv_tile_interior(const ConvParams& p, const ConvRows& rows)
{
    const int dh_max = (p.kh - 1) * p.dh;
    const int dw_max = (p.kw - 1) * p.dw;
#pragma unroll
    for (int i = 0; i < ConvRows::kMax; ++i) {
        if (i >= rows.count) {
            break;
        }
        if (!rows.ok[i] || rows.oh0[i] < 0 || rows.oh0[i] + dh_max >= p.ih ||
            rows.ow0[i] < 0 || rows.ow0[i] + dw_max >= p.iw) {
            return false;
        }
    }
    return true;
}

/// Fill one shared-memory A tile with the gathered activation. Threads spread
/// over the k axis in channel order (consecutive threads read consecutive
/// channels).
///
/// The walk decodes its starting index once and then steps it, and every
/// address is a 32-bit offset from the block's already-shifted input pointer.
/// That matters more than it sounds: a division by a runtime value is a
/// ~20-instruction sequence on this ISA, and the element-at-a-time form spent two
/// of them on every element of the tile — 45-79% of the kernel's time sat in
/// this fill. `ic` steps channel-fastest inside a tap, matching the HWIO
/// k-flattening.
template <class Elem, int Threads, int bM, int bK, class SmemA>
__device__ inline void conv_fill_a(const ConvParams& p, SmemA sA, int stage, const Elem* in,
                                   int pixel0, int k0)
{
    const int M = p.oh * p.ow;
    const int K = p.icg * p.kh * p.kw;
    const int tid = int(threadIdx.x);
    // Narrow, so the address arithmetic below stays 32-bit IMAD.
    const int inc = int(p.in_c), inh = int(p.in_h), inw = int(p.in_w);

    static_assert(Threads % bK == 0, "a thread has to own one k column");
    constexpr int per = Threads / bK; // pixels per round
    const int col = tid % bK;
    const int k = k0 + col;
    const int tap = k / p.icg;
    int ic = k - tap * p.icg;
    int kh = tap / p.kw;
    int kw = tap - kh * p.kw;
    int pixel = pixel0 + tid / bK;
    int oh = pixel / p.ow;
    int ow = pixel - oh * p.ow;
    for (int row = tid / bK; row < bM; row += per) {
        const int ih = oh * p.sh - p.ph + kh * p.dh;
        const int iw = ow * p.sw - p.pw + kw * p.dw;
        Elem val = Elem(0);
        if (pixel < M && k < K && unsigned(ih) < unsigned(p.ih) &&
            unsigned(iw) < unsigned(p.iw)) {
            val = in[ic * inc + ih * inh + iw * inw];
        }
        sA(row, col, stage) = val;
        pixel += per;
        ow += per;
        while (ow >= p.ow) {
            ow -= p.ow;
            ++oh;
        }
    }
}


/// The activation tags a conv kernel is compiled for.
///
/// `EpilogueActivateType` has ten kinds, and a kernel per kind would be ten
/// instantiations a dtype -- but a CNN's graph carries a handful. The four a
/// mobile backbone poses -- none, relu, relu6 and hard-swish -- are dispatched
/// at compile time, so their kernel holds no switch at all, and the rest share
/// one run-time switch. The tail is out of the hot path either way; what this
/// buys is a store site of a couple of instructions instead of a copy of every
/// arm. relu6 is MobileNetV2's every conv (a Clip(0, 6) fused as the type), and
/// its run-time switch was the whole difference between this kernel at 42 us
/// and the same shape under an fma-and-store epilogue.
constexpr int kConvEpiNone = 0;
constexpr int kConvEpiRelu = 1;
constexpr int kConvEpiGeneral = 2;
constexpr int kConvEpiRelu6 = 3;
constexpr int kConvEpiHardSwish = 4;

template <int Epi> __device__ inline float conv_activate(const ConvParams& p, float v)
{
    if constexpr (Epi == kConvEpiNone) {
        return v;
    } else if constexpr (Epi == kConvEpiRelu) {
        return fmaxf(v, 0.0f);
    } else if constexpr (Epi == kConvEpiRelu6) {
        return fminf(fmaxf(v, 0.0f), 6.0f);
    } else if constexpr (Epi == kConvEpiHardSwish) {
        const float r = fminf(fmaxf(v + 3.0f, 0.0f), 6.0f);
        return v * r * (p.ep_beta / 6.0f);
    } else {
        return gemm_apply_epilogue(p.epilogue, p.ep_alpha, p.ep_beta, v);
    }
}

/// Which of the tags a call needs.
inline int conv_epi_tag(const ConvParams& p)
{
    switch (p.epilogue) {
    case EpilogueActivateType::None: return kConvEpiNone;
    case EpilogueActivateType::Relu: return kConvEpiRelu;
    case EpilogueActivateType::Relu6: return kConvEpiRelu6;
    case EpilogueActivateType::HardSwish: return kConvEpiHardSwish;
    default: return kConvEpiGeneral;
    }
}

/// Whether the epilogue is the plain form `conv_epilogue_stream` handles.
///
/// The general element loop tests six block-uniform conditions per element --
/// the split plane, the bias, the pre-activation read, the qdq round trip, the
/// clip bounds and the residual add -- and an unrolled short-K epilogue pays a
/// BSSY/BSYNC pair and a branch for each of them. ncu on a 1x1 conv whose whole
/// arithmetic is a bias add reads 1.72M warp instructions for 0.45M outputs,
/// and the SASS is a ladder of divergence bookkeeping around a 2 B store. The
/// six flags are uniform, so they belong to one branch for the block, not to
/// every element.
///
/// The clip stays: it is two instructions and the bounds default to
/// +/-infinity, so the identity is free and a Clipped graph -- MobileNetV2's
/// relu6 is a Clip(0, 6) on a None activation -- keeps the same path.
///
/// Both dtypes take it: the f16 tile's fragment and the f32 tile's lane block
/// are different shapes, so each has its own straight-line loop
/// (`conv_epilogue_stream` and `conv_epilogue_stream_f`), but the flags that
/// decide whether one applies are the same and the f32 kernel was paying the
/// same per-element branches.
__device__ inline bool conv_epilogue_stream_ok(const ConvParams& p)
{
    return p.k_splits <= 1 && !p.pre_act && !p.add_to && !(p.qdq.scale > 0.0f);
}

/// The straight-line epilogue: the accumulator fragment's four elements, the
/// bias (template: present or not) and the activation tag's own arithmetic,
/// then one store. The fragment holds two adjacent columns of one row, and a
/// channel-dense destination makes them one 4 B half2 store -- `Pack2`, decided
/// once for the call -- so the tile's edge is the only reason to write halves
/// one at a time.
template <class Elem, class S, int Epi, bool HasBias, bool Pack2>
__device__ inline void conv_epilogue_stream(const ConvParams& p, const float (&acc)[S::MA][S::NA][4],
                                            const Elem* bias, int64_t out_base, int m0, int n0,
                                            int M, int N, int warp_m, int warp_n, int lane)
{
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    // The bias term depends on the column pair alone, so it is read once here
    // and carried across every tile row. Per element it is a 2 B global load
    // four times over -- the unrolled body would reload it for each atom row of
    // each destination row -- and on a 1x1 conv that is a real share of the
    // kernel.
    float b0[S::NA];
    float b1[S::NA];
#pragma unroll
    for (int j = 0; j < S::NA; ++j) {
        const int gn = n0 + warp_n * S::WN + j * 8 + cn;
        if constexpr (HasBias) {
            b0[j] = float(bias[gn < N ? gn : 0]);
            b1[j] = float(bias[gn + 1 < N ? gn + 1 : 0]);
        } else {
            b0[j] = 0.0f;
            b1[j] = 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            // A slot outside the product still computes: the store is what the
            // bound masks, and nothing here reads through the destination.
            const int m = m0 + warp_m * S::WM + i * 16 + cm + rr * 8;
            const int64_t row_base = conv_pixel_base(p, out_base, m);
            Elem* const row = static_cast<Elem*>(p.output) + row_base;
            const bool row_ok = m < M;
            // The pair store packs two channels into 4 B, so it needs a
            // channel-dense destination and a 4 B-aligned slot: `gn` is even
            // and the row base is even, so the slot lands on a 4 B boundary.
            const bool pair_row = Pack2 && p.out_c == 1 && ((row_base & 1) == 0);
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + warp_n * S::WN + j * 8 + cn;
                const bool in0 = gn < N;
                const bool in1 = gn + 1 < N;
                float v0 = acc[i][j][rr * 2] + b0[j];
                float v1 = acc[i][j][rr * 2 + 1] + b1[j];
                v0 = fminf(fmaxf(v0, p.min_clip), p.max_clip);
                v1 = fminf(fmaxf(v1, p.min_clip), p.max_clip);
                v0 = conv_activate<Epi>(p, v0);
                v1 = conv_activate<Epi>(p, v1);
                Elem* const dst = row + int64_t(gn) * p.out_c;
                if (pair_row && row_ok && in0 && in1) {
                    *reinterpret_cast<uint32_t*>(dst) = gemm_pack2<Elem>(v0, v1);
                } else {
                    if (row_ok && in0) {
                        dst[0] = gemm_from_float<Elem>(v0);
                    }
                    if (row_ok && in1) {
                        dst[p.out_c] = gemm_from_float<Elem>(v1);
                    }
                }
            }
        }
    }
}

/// The f32 tile's straight-line epilogue.
///
/// The f32 lane owns eight consecutive columns of a row, not the fragment's two,
/// so the store side is stronger here: a channel-dense destination takes both
/// 16 B stores of the lane's run when the row base is a multiple of four, and
/// the scalar form is left to the tile's n edge. The arithmetic is the same
/// plain form -- bias per column (hoisted: the run is eight values, read once
/// for four rows), the clip, the activation tag.
template <class S, int Epi>
__device__ inline void conv_epilogue_stream_f(const ConvParams& p,
                                              const float (&acc)[S::LaneRow][S::LaneCol],
                                              const float* bias, int64_t out_base, int m0, int n0,
                                              int M, int N, int row0, int col0)
{
    const int base_n = n0 + col0;
    const int n_room = N - base_n;
    float b[S::LaneCol];
#pragma unroll
    for (int c = 0; c < S::LaneCol; ++c) {
        b[c] = (bias != nullptr && c < n_room) ? bias[base_n + c] : 0.0f;
    }
    // The run is a multiple of four in every tile here (warpCols = 4*LaneCol),
    // so one alignment test a row covers the whole run.
    const bool vec4 = p.out_c == 1 && n_room >= S::LaneCol;
#pragma unroll
    for (int r = 0; r < S::LaneRow; ++r) {
        const int m = m0 + row0 + r * 8;
        const int64_t row_base = conv_pixel_base(p, out_base, m);
        float v[S::LaneCol];
#pragma unroll
        for (int c = 0; c < S::LaneCol; ++c) {
            float x = acc[r][c] + b[c];
            v[c] = conv_activate<Epi>(p, fminf(fmaxf(x, p.min_clip), p.max_clip));
        }
        if (m >= M) {
            continue;
        }
        float* const dst = static_cast<float*>(p.output) + row_base + int64_t(base_n) * p.out_c;
        if (vec4 && (row_base & 3) == 0) {
            float4* const out4 = reinterpret_cast<float4*>(dst);
#pragma unroll
            for (int c = 0; c < S::LaneCol; c += 4) {
                out4[c / 4] = make_float4(v[c], v[c + 1], v[c + 2], v[c + 3]);
            }
            continue;
        }
#pragma unroll
        for (int c = 0; c < S::LaneCol; ++c) {
            if (c < n_room) {
                dst[int64_t(c) * p.out_c] = v[c];
            }
        }
    }
}


// ============================================================
// f16 tensor-core kernel
// ============================================================

/// The f16/bf16 conv tile: 64 pixels by 64 channels, 64 halves of k, two stages,
/// eight warps each holding a 32x16 strip.
///
/// The output tile and the k depth were swept on the CNN layer set in 2026-11-11
/// and have not moved: 32 KB is what fits three blocks a SM, and a deeper k panel
/// or a wider n tile each cost more residency than they return.
///
/// What did move (2026-11-20, on the hardware counters) is how many warps sit in
/// that tile. Four warps of 32x32 put 12 on an SM — 25% occupancy, 2.6 active
/// warps a scheduler, and the counters named it: 72% of cycles had no eligible
/// warp, the tensor pipe was 5.6% active, and per warp *every* MMA carried 11
/// non-MMA instructions. Splitting the same 64x64 of output eight ways instead —
/// 32x16 per warp, four atoms of A and two of B, 16 accumulator registers — uses
/// 80 registers and 32 KB, so three blocks still fit, and the SM then holds 24
/// warps. Stalls move from "waiting on latency" to "waiting on the integer
/// pipes", which is the better side of that trade: the wide-plane set goes
/// 0.940 -> 0.865 ms and the CNN layer set 0.450 -> 0.402 ms, with the small
/// planes up most (7x7x512 k1 -34%, the 224 7x7 stem -22%). The one loss is the
/// deepest k the set has, 56x56x256 k3, at +6%, because 36 k tiles already hid
/// the latency the extra warps are there to hide.
using ConvShapeH = F16TileShape<32, 16, 2, 4, 64, 2, 1, false, 3>;

/// The four-warp tile the eight-warp one replaced, kept for the deep k axis
/// (see `kConvDeepKTiles`): 32x32 per warp, two stages, the same 64x64 of output.
using ConvShapeHDeep = F16TileShape<32, 32, 2, 2, 64, 2, 1, false, 1>;

/// Twice the pixels a block: 128x64 of output from eight warps of 32x32, two
/// blocks a SM. Half the barriers and two-thirds the ldmatrix per HMMA of the
/// A half-width n tile for an output-channel count the 64-wide tile cannot
/// fill — the DPT head's 32, whose 3x3 stack is a third of DepthAnything's
/// convolution time. Same pixels and k depth, four warps instead of eight, so
/// the mma does not carry a dead n half and the filter panel is half the
/// bytes.
using ConvShapeHNarrow = F16TileShape<32, 16, 2, 2, 64, 2, 1, false, 3>;

/// The shallow-reduction row: a 32x32 block of output from four 16x16 warps,
/// BK = 32. A three-channel stem is one or two k tiles, so the block is its
/// prologue and its epilogue, and ncu reads the 64x32 narrow row at 25%
/// occupancy -- 122 registers and 24.6 KB of panels hold it at four blocks an
/// SM, 0.51 eligible warps a scheduler and 8.45 cycles an issued instruction.
/// This row is a quarter of that accumulator and an eighth of those panels, so
/// six to eight blocks fit and the plane splits into twice the pixels a block.
using ConvShapeHShallow = F16TileShape<16, 16, 2, 2, 32, 2, 1, false, 6>;
/// The reduction this row takes: one or two of its 32-deep k tiles, which is a
/// stem's three channels and a strided gather.
constexpr int kConvShallowK = 64;

/// 32x16 warp tile, for the same 48 KB of panels (`kAMax` is BM*LDA here and
/// BK*LDT there, so the wider panel is the cheaper one); it is the search's arm
/// for the wide 3x3 planes, where the loop body's instruction count, not the
/// gather's latency, sets the rate.
using ConvShapeHWide = F16TileShape<32, 32, 4, 2, 64, 2, 1, false, 2>;

/// Twice the *output* of the wide tile instead of twice the pixels: 128x128 from
/// eight 64x32 warps, BK = 32. ncu on the wide tile reads L2 at 81% against 13%
/// of DRAM -- the cost of the same activation being gathered once per n block, of
/// which there are `N/BN` -- so the lever left is the bytes each block moves, not
/// its instruction stream. Halving the n blocks halves the activation traffic;
/// doubling the k-tile count backs out the barrier count, so a tile visit carries
/// the same 32 HMMA and the same one barrier as before, from 32 KB of panels a
/// stage pair instead of 48. The warp tile doubles on m and halves on n, which
/// leaves the ldmatrix per HMMA at 0.375 against 0.5.

/// The cross-tile fragment pipeline the dense GEMM rows run is **not** a conv
/// lever (measured 2026-12-08, three interleaved arms): on the same 64x64 tile
/// with two blocks a SM, the pipeline reads 0.80x the production tile on the
/// deep-k gathers (224x224x128 k3 32068 -> 25652 GFLOPS, 56x56x128 25571 ->
/// 18246), and the same tile *without* the pipeline is already 0.87x, so the
/// block it costs is most of the loss. The gather needs 24 warps a SM to hide
/// its latency; the GEMM's deep tile can afford two CTAs because its loop is
/// dense and long. `cuda_conv2d_occ_ab` prices the tile count on its own.

/// The gather's (row, col, stage) indexer over the k-major swizzled panel.
template <class S, class Elem> using ConvHPanel = conv::KMajorPanel<S, Elem>;

template <class Elem, class S, int Epi>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void conv_gemm_h_kernel(ConvParams p)
{
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;
    /// f16 accumulates in the tensor core's f16 form; bf16 has only f32.
    constexpr bool Acc16 = std::is_same_v<Elem, __half>;

    extern __shared__ __align__(16) unsigned char conv_smem[];
    Elem* const sAbase = reinterpret_cast<Elem*>(conv_smem);
    Elem* const sBbase = sAbase + ST * S::kAMax;

    const int M = p.oh * p.ow;
    const int N = p.ocg;
    const int K = p.icg * p.kh * p.kw;
    const int m0 = int(blockIdx.x) * BM;
    const int n0 = int(blockIdx.y) * BN;
    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;

    const ConvBlock blk = conv_block(p);
    const int zb = blk.zb;
    const int g = blk.g;

    const int64_t in_base = int64_t(zb) * p.in_batch + int64_t(g) * p.icg * p.in_c;
    const int64_t out_base = int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c;

    Elem const* W = static_cast<Elem const*>(p.weight) + int64_t(g) * p.ocg * p.w_n;
    // Shifted once so the gather's own arithmetic stays 32-bit (the launch gate
    // keeps every offset it forms inside int).
    Elem const* in = static_cast<Elem const*>(p.input) + in_base;
    const ConvRows rows = conv_rows<Elem, S::threads, BM, BK>(p, m0);
    constexpr int kGroup = 16 / int(sizeof(Elem)); // one 16 B vector of k
    const int kg = tid % (BK / kGroup);
    // The tile's padding verdict, once: if every row this block reads is inside
    // the activation for all nine taps, the fill's per-vector bound test (three
    // compares and two selects) is dead for the whole k loop.
    const bool tile_interior =
        p.fill_vec && __syncthreads_or(int(!conv_tile_interior(p, rows))) == 0;

    int kt_begin = 0, kt_count = 0;
    conv_split_range(K, BK, p.k_splits, blk.split, kt_begin, kt_count);
    const int kt_end = kt_begin + kt_count;

    const bool n_full = (n0 + BN <= N);
    constexpr int kNVec = BN / 8;
    // The fill's k-region odometer: the ring asks for monotonic k, so the decode
    // can be carried instead of divided.
    ConvTapWalk tap_walk;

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
        if (p.fill_vec) {
            const int kv = k0 + kg * kGroup;
            conv_tap_seek(p, tap_walk, kv);
            const ConvKDec d = conv_k_dec_at(p, kv, tap_walk);
            const ConvHPanel<S, Elem> panel{sA};
            if (tile_interior) {
                fill_a_vec<Elem, S, BM, BK, true>(p, panel, stage, in, rows, d);
            } else {
                fill_a_vec<Elem, S, BM, BK, false>(p, panel, stage, in, rows, d);
            }
        } else {
            conv_fill_a<Elem, S::threads, BM, BK>(p, ConvHPanel<S, Elem>{sA}, stage, in, m0, k0);
        }
        // The weight is HWIO with the channel innermost, so a whole 16 B vector
        // is eight consecutive output channels of one k, and the k stride is the
        // group's channel count.
        //
        // A tile that overhangs N keeps the vector: the groups inside N are
        // copied and the rest are zeroed in place. Falling back to the scalar
        // loop for the whole panel because the last rows are out of range is
        // what made an output-channel count below the 64-wide tile -- the DPT
        // head's 32 -- cost three times a full tile at half the MACs.
        if (p.weight_vec && k0 + BK <= K && n_full) {
            for (int i = tid; i < BK * kNVec; i += S::threads) {
                const int kr = i / kNVec;
                const int nv = i - kr * kNVec;
                cp_async_ca_16B(&sB[f16_swz_n<S>(kr, nv * 8)],
                                W + int64_t(n0 + nv * 8) * p.w_n + int64_t(k0 + kr) * p.w_ic);
            }
        } else if (p.weight_vec && (N - n0) % 8 == 0) {
            // The same vector over an n and/or a k edge: the groups and rows
            // inside the filter are copied, the rest zeroed in place. A whole
            // 16 B vector is one (k, 8 channels) cell, so both edges fall on
            // vector boundaries; only the reduction's last tile is partial.
            const int nvg = (N - n0) / 8; ///< 16 B groups this tile's n0.. reads
            const int krows = std::min(BK, K - k0);
            for (int i = tid; i < BK * kNVec; i += S::threads) {
                const int kr = i / kNVec;
                const int nv = i - kr * kNVec;
                Elem* const dst = &sB[f16_swz_n<S>(kr, nv * 8)];
                if (nv < nvg && kr < krows) {
                    cp_async_ca_16B(dst, W + int64_t(n0 + nv * 8) * p.w_n +
                                             int64_t(k0 + kr) * p.w_ic);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            for (int i = tid; i < BN * BK; i += S::threads) {
                const int row = i / BK;
                const int col = i - row * BK;
                const int n = n0 + row;
                const int k = k0 + col;
                sB[f16_swz_n<S>(col, row)] =
                    (n < N && k < K) ? conv_weight<Elem>(p, W, n, k) : gemm_zero<Elem>();
            }
        }
        cp_async_commit_group();
    };

    // `acc` is the f32 accumulator, or under Acc16 the f32 carry the chunks of
    // the f16 running sum fold into.
    float acc[S::MA][S::NA][4];
    uint32_t acc16[S::MA][S::NA][2];
#pragma unroll
    for (int i = 0; i < S::MA; ++i)
#pragma unroll
        for (int j = 0; j < S::NA; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[i][j][t] = 0.0f;
            }
    if constexpr (Acc16) {
        f16_acc16_zero<S>(acc16);
    }
    constexpr int kFoldTiles = (kAcc16FoldK + BK - 1) / BK;
    const bool fold_on = (kt_end - kt_begin) > kFoldTiles;

    // Prime every stage but one; the loop then keeps exactly ST groups in
    // flight, so `wait_group<ST-2>` retires precisely the tile about to be read.
#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(kt_begin + t, (kt_begin + t) % ST);
    }
    // The panels' ldmatrix addressing, resolved once (see `f16_lane_off`): the
    // swizzle is a lane constant, so the k loop only adds the stage.
    const F16LaneOff<S, false, false> lane_off =
        f16_lane_off<S, false, false>(warp_m, warp_n, lane);
    const uint32_t sA_u32 = smem_addr_u32(sAbase);
    const uint32_t sB_u32 = smem_addr_u32(sBbase);
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int stage = kt % ST;
        // One barrier a tile: the wait retires this tile's group, the barrier
        // then publishes the gather's plain stores and retires every warp's
        // reads of the tile before it -- whose stage the fill now overwrites.
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        fill(kt + ST - 1, (kt + ST - 1) % ST);
        const uint32_t sA_stage = sA_u32 + uint32_t(stage * 2 * S::kAMax);
        const uint32_t sB_stage = sB_u32 + uint32_t(stage * 2 * S::kBMax);
        if constexpr (Acc16) {
            f16_gemm_tile_acc16_u32<S, Elem, false, false>(sA_stage, sB_stage, lane_off.a,
                                                           lane_off.b, acc16);
            if (fold_on && (kt - kt_begin + 1) % kFoldTiles == 0) {
                f16_acc16_fold<S>(acc16, acc);
            }
        } else {
            f16_gemm_tile_u32<S, Elem, false, false>(sA_stage, sB_stage, lane_off.a, lane_off.b,
                                                     acc);
        }
    }
    if constexpr (Acc16) {
        f16_acc16_fold<S>(acc16, acc);
    }

    Elem const* bias =
        p.bias != nullptr ? static_cast<Elem const*>(p.bias) + int64_t(g) * p.ocg : nullptr;

    // A split's block stops at its accumulator: the sum, the bias and the
    // activation all belong to the reduce kernel, which sees every plane.
    float* part = nullptr;
    if (p.k_splits > 1) {
        // blockIdx.z already is zg·splits + split, which is the plane index.
        part = p.partial + int64_t(blockIdx.z) * int64_t(M) * N;
    }

    if constexpr (sizeof(Elem) == 2) {
        if (conv_epilogue_stream_ok(p)) {
            // The plain form: one block-uniform branch instead of six per
            // element (see `conv_epilogue_stream_ok`). The bias stays a
            // template because a conv either has one or does not, and its load
            // would otherwise be a second per-element branch.
            constexpr bool kPack2 = true;
            if (bias != nullptr) {
                conv_epilogue_stream<Elem, S, Epi, true, kPack2>(
                    p, acc, bias, out_base, m0, n0, M, N, warp_m, warp_n, lane);
            } else {
                conv_epilogue_stream<Elem, S, Epi, false, kPack2>(
                    p, acc, bias, out_base, m0, n0, M, N, warp_m, warp_n, lane);
            }
            return;
        }
    }

    // C: lane l holds (m = l/4, n = 2*(l%4)), plus the +1 column and the +8 row.
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int gm = m0 + warp_m * S::WM + i * 16 + cm;
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int m = gm + rr * 8;
                if (m >= M) {
                    continue;
                }
                const int64_t row_base = conv_pixel_base(p, out_base, m);
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int n = gn + cc;
                    if (n >= N) {
                        continue;
                    }
                    float v = acc[i][j][rr * 2 + cc];
                    if (part != nullptr) {
                        part[int64_t(m) * N + n] = v;
                        continue;
                    }
                    if (bias != nullptr) {
                        v += float(bias[n]);
                    }
                    if (p.pre_act) {
                        v += float(*conv_row_addr<Elem>(p, row_base, n));
                    }
                    v = gemm_apply_qdq(p.qdq, v);
                    v = fminf(fmaxf(v, p.min_clip), p.max_clip);
                    v = conv_activate<Epi>(p, v);
                    conv_row_store<Elem>(p, row_base, n, v);
                }
            }
        }
    }
}

// ============================================================
// f16 tensor-core kernel, band-staged 3x3
// ============================================================

/// The eight-warp tile again: the band route keeps the gather's CTA shape and
/// its three-blocks-a-SM residency.
using ConvShapeHDirect = F16TileShape<32, 16, 2, 4, 64, 2, 1, false, 3>;

/// The band a block stages: one input row of BM + KW - 1 pixels over a whole
/// channel group. The three taps of one kh read it, so a 3x3 walks three bands
/// in kh order through one 8 KB slot -- 25 KB of gathers between them.
template <class S> constexpr int conv_band_rows()
{
    return S::BM + 2;
}

template <class S, class Elem> constexpr int conv_direct_smem_bytes()
{
    return (conv_band_rows<S>() * S::BK + S::stages * S::kBMax) * int(sizeof(Elem));
}

/// `f16_gemm_tile` with the A rows taken from an offset: the band holds one
/// input row, and a k tile's tap selects the BM-pixel window kw pixels into it.
template <class S, class Elem>
__device__ __forceinline__ void conv_tile_halo(const Elem* sA, int a_row, const Elem* sB, int warp_m,
                                               int warp_n, int lane, float (&acc)[S::MA][S::NA][4])
{
    uint32_t frA[S::MA][4];
    uint32_t frB[S::NA][2];
#pragma unroll
    for (int ks = 0; ks < S::kKSteps; ++ks) {
        f16_tile_fragments<S, Elem, false, false>(sA, sB, warp_m, warp_n, lane, ks * 16, frA, frB,
                                                  a_row);
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                f16_mma<Elem>(acc[i][j], frA[i], frB[j]);
            }
        }
    }
}

/// The band route's f16-accumulate twin.
template <class S, class Elem>
__device__ __forceinline__ void conv_tile_halo_acc16(const Elem* sA, int a_row, const Elem* sB,
                                                     int warp_m, int warp_n, int lane,
                                                     uint32_t (&acc)[S::MA][S::NA][2])
{
    uint32_t frA[S::MA][4];
    uint32_t frB[S::NA][2];
#pragma unroll
    for (int ks = 0; ks < S::kKSteps; ++ks) {
        f16_tile_fragments<S, Elem, false, false>(sA, sB, warp_m, warp_n, lane, ks * 16, frA, frB,
                                                  a_row);
#pragma unroll
        for (int i = 0; i < S::MA; ++i) {
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                f16_mma_acc16<Elem>(acc[i][j], frA[i], frB[j]);
            }
        }
    }
}

/// The 3x3 gather, replaced by a staged window.
///
/// The gather reads a 3x3 tap's activation nine times: a block gathers 64
/// pixels × 576 k per pass, and nine passes re-read the same three input rows.
/// ncu puts the wide f16 planes at 68% of the L2 pipe with 11% of DRAM and a
/// 95% hit rate, so the repetition is L2 traffic, not bandwidth. A block whose
/// pixels are one output row can stage what the nine taps of one kh read -- one
/// input row of BM+2 pixels, 8 KB against the 25 KB the three gathers move --
/// and let the taps window into it: 2.9x less L2 traffic for A.
///
/// Staging all three input rows at once costs 41 KB a block, which is two
/// blocks an SM instead of three, and the 16 warps it leaves gave the traffic
/// cut back (measured 0.99x). One band at a time is 8 KB, so the ring still
/// fits three blocks and the block keeps its 24 warps; a band switch costs one
/// extra barrier, three a block. The B panel, the split-K cut and the epilogue
/// are the gather kernel's.
template <class Elem, class S, int Epi>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void conv_gemm_h_direct_kernel(ConvParams p)
{
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;
    constexpr bool Acc16 = std::is_same_v<Elem, __half>;
    constexpr int HW = conv_band_rows<S>(); ///< band width in pixels
    constexpr int kBand = HW * BK;          ///< halves per band slot
    constexpr int kBStage = S::kBMax;
    constexpr int kVPerRow = BK / 8; ///< one 16 B vector per eight channels

    extern __shared__ __align__(16) unsigned char conv_smem[];
    Elem* const sHalo = reinterpret_cast<Elem*>(conv_smem);
    Elem* const sBbase = sHalo + kBand;

    const int M = p.oh * p.ow;
    const int N = p.ocg;
    const int K = p.icg * p.kh * p.kw;
    const int m0 = int(blockIdx.x) * BM;
    const int n0 = int(blockIdx.y) * BN;
    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;

    const ConvBlock blk = conv_block(p);
    const int zb = blk.zb;
    const int g = blk.g;

    const int64_t in_base = int64_t(zb) * p.in_batch + int64_t(g) * p.icg * p.in_c;
    const int64_t out_base = int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c;

    Elem const* W = static_cast<Elem const*>(p.weight) + int64_t(g) * p.ocg * p.w_n;
    Elem const* in = static_cast<Elem const*>(p.input) + in_base;

    // The host gate keeps ow a multiple of BM, so the block's pixels are one
    // output row and the window's origin is one subtraction from it.
    const int oh = m0 / p.ow;
    const int ow0 = m0 - oh * p.ow;
    const int inh = int(p.in_h), inw = int(p.in_w);
    const int ih0 = oh - p.ph;  // sh == 1
    const int iw0 = ow0 - p.pw; // sw == 1
    // One input row of the window, written over the band the last kh used: the
    // tile's own barrier retires those reads first, so one slot is enough.
    auto stage_band = [&](int kh) {
        Elem* const dst = sHalo;
        const int ih = ih0 + kh;
        const bool row_ok = unsigned(ih) < unsigned(p.ih);
        Elem const* src = in + ih * inh;
        for (int i = tid; i < HW * kVPerRow; i += S::threads) {
            const int row = i / kVPerRow;
            const int kg = i - row * kVPerRow;
            const int iw = iw0 + row;
            uint4 v = {};
            if (row_ok && unsigned(iw) < unsigned(p.iw)) {
                v = *reinterpret_cast<const uint4*>(src + iw * inw + kg * 8);
            }
            *reinterpret_cast<uint4*>(&dst[f16_swz<S>(row, kg * 8)]) = v;
        }
    };

    int kt_begin = 0, kt_count = 0;
    conv_split_range(K, BK, p.k_splits, blk.split, kt_begin, kt_count);
    const int kt_end = kt_begin + kt_count;

    const bool n_full = (n0 + BN <= N);
    constexpr int kNVec = BN / 8;

    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        Elem* const sB = sBbase + stage * kBStage;
        if (p.weight_vec && n_full && k0 + BK <= K) {
            for (int i = tid; i < BK * kNVec; i += S::threads) {
                const int kr = i / kNVec;
                const int nv = i - kr * kNVec;
                cp_async_ca_16B(&sB[f16_swz_n<S>(kr, nv * 8)],
                                W + int64_t(n0 + nv * 8) * p.w_n + int64_t(k0 + kr) * p.w_ic);
            }
        } else {
            for (int i = tid; i < BN * BK; i += S::threads) {
                const int row = i / BK;
                const int col = i - row * BK;
                const int n = n0 + row;
                const int k = k0 + col;
                sB[f16_swz_n<S>(col, row)] =
                    (n < N && k < K) ? conv_weight<Elem>(p, W, n, k) : gemm_zero<Elem>();
            }
        }
        cp_async_commit_group();
    };

    float acc[S::MA][S::NA][4];
    uint32_t acc16[S::MA][S::NA][2];
#pragma unroll
    for (int i = 0; i < S::MA; ++i)
#pragma unroll
        for (int j = 0; j < S::NA; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[i][j][t] = 0.0f;
            }
    if constexpr (Acc16) {
        f16_acc16_zero<S>(acc16);
    }
    constexpr int kFoldTiles = (kAcc16FoldK + BK - 1) / BK;
    const bool fold_on = (kt_end - kt_begin) > kFoldTiles;

#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(kt_begin + t, (kt_begin + t) % ST);
    }
    int band = -1;
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int stage = kt % ST;
        // BK == IC/G, so a k tile is one tap and its k-tile index is the tap.
        const int kh = kt / p.kw;
        const int kw = kt - kh * p.kw;
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        // A band switch stages the next input row and publishes it with one more
        // barrier, three a block: the tiles in between keep the ring's single
        // barrier.
        if (kh != band) {
            stage_band(kh);
            __syncthreads();
            band = kh;
        }
        fill(kt + ST - 1, (kt + ST - 1) % ST);
        if constexpr (Acc16) {
            conv_tile_halo_acc16<S, Elem>(sHalo, kw, sBbase + stage * kBStage, warp_m, warp_n,
                                          lane, acc16);
            if (fold_on && (kt - kt_begin + 1) % kFoldTiles == 0) {
                f16_acc16_fold<S>(acc16, acc);
            }
        } else {
            conv_tile_halo<S, Elem>(sHalo, kw, sBbase + stage * kBStage, warp_m, warp_n, lane,
                                    acc);
        }
    }
    if constexpr (Acc16) {
        f16_acc16_fold<S>(acc16, acc);
    }

    Elem const* bias =
        p.bias != nullptr ? static_cast<Elem const*>(p.bias) + int64_t(g) * p.ocg : nullptr;

    float* part = nullptr;
    if (p.k_splits > 1) {
        part = p.partial + int64_t(blockIdx.z) * int64_t(M) * N;
    }

    if constexpr (sizeof(Elem) == 2) {
        if (conv_epilogue_stream_ok(p)) {
            constexpr bool kPack2 = true;
            if (bias != nullptr) {
                conv_epilogue_stream<Elem, S, Epi, true, kPack2>(
                    p, acc, bias, out_base, m0, n0, M, N, warp_m, warp_n, lane);
            } else {
                conv_epilogue_stream<Elem, S, Epi, false, kPack2>(
                    p, acc, bias, out_base, m0, n0, M, N, warp_m, warp_n, lane);
            }
            return;
        }
    }

    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int gm = m0 + warp_m * S::WM + i * 16 + cm;
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int m = gm + rr * 8;
                if (m >= M) {
                    continue;
                }
                const int64_t row_base = conv_pixel_base(p, out_base, m);
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int n = gn + cc;
                    if (n >= N) {
                        continue;
                    }
                    float v = acc[i][j][rr * 2 + cc];
                    if (part != nullptr) {
                        part[int64_t(m) * N + n] = v;
                        continue;
                    }
                    if (bias != nullptr) {
                        v += float(bias[n]);
                    }
                    if (p.pre_act) {
                        v += float(*conv_row_addr<Elem>(p, row_base, n));
                    }
                    v = gemm_apply_qdq(p.qdq, v);
                    v = fminf(fmaxf(v, p.min_clip), p.max_clip);
                    v = conv_activate<Epi>(p, v);
                    conv_row_store<Elem>(p, row_base, n, v);
                }
            }
        }
    }
}

// ============================================================
// f32 SIMT kernel
// ============================================================

/// The f32 tile: 64 pixels by 64 channels, 8x8 per lane, and 16 elements of k a
/// stage.
///
/// Unlike the f16 twin the warp count is not the lever here. Eight warps of a
/// 32x16 lane tile do buy 24 warps and 50% occupancy, but the 4x4 lane tile
/// under them costs a quarter of the per-FMA reuse (2 loads a k step against 2.7)
/// and the sum comes out even: 112x112x64 k1 gains 28% and 56x56x256 k3 loses 9%.
/// The 4x8 lane tile keeps its reuse and takes a second stage instead of a third,
/// which is 20 KB and four resident blocks rather than 30 KB and three.
using ConvShapeF = F32TileShape<4, 8, 2, 2, 16, 2, 4, 8, 4, 4>;

/// The three-stage arm, kept for the deep k axis: 20 KB becomes 30 KB and three
/// resident blocks, which is the wrong trade until the pipeline has enough k to
/// run, and then it is the right one.
using ConvShapeFDeep = F32TileShape<4, 8, 2, 2, 16, 3, 4, 8, 4, 1>;

/// The A panel in float units: rows of `BK + Pad`, the padding being what keeps
/// a 16 B gather vector 16 B aligned on every row.
template <class S> using ConvFPanel = conv::PaddedPanel<S::LDA>;

template <class S, int Epi>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void conv_gemm_f_kernel(ConvParams p)
{
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;
    constexpr int KU = S::KU;

    extern __shared__ __align__(16) unsigned char conv_smem[];
    float* const sAbase = reinterpret_cast<float*>(conv_smem);
    float* const sBbase = sAbase + ST * S::a_panel(false);

    const int M = p.oh * p.ow;
    const int N = p.ocg;
    const int K = p.icg * p.kh * p.kw;
    const int m0 = int(blockIdx.x) * BM;
    const int n0 = int(blockIdx.y) * BN;
    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;

    const ConvBlock blk = conv_block(p);
    const int zb = blk.zb;
    const int g = blk.g;

    const int64_t in_base = int64_t(zb) * p.in_batch + int64_t(g) * p.icg * p.in_c;
    const int64_t out_base = int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c;

    float const* W = static_cast<float const*>(p.weight) + int64_t(g) * p.ocg * p.w_n;
    float const* in = static_cast<float const*>(p.input) + in_base;
    const ConvRows rows = conv_rows<float, S::threads, BM, BK>(p, m0);
    constexpr int kGroup = 16 / int(sizeof(float)); // one 16 B vector of k
    const int kg = tid % (BK / kGroup);
    const bool tile_interior =
        p.fill_vec && __syncthreads_or(int(!conv_tile_interior(p, rows))) == 0;

    int kt_begin = 0, kt_count = 0;
    conv_split_range(K, BK, p.k_splits, blk.split, kt_begin, kt_count);
    const int kt_end = kt_begin + kt_count;

    const bool n_full = (n0 + BN <= N);
    // Column fills: one 16 B vector of every `kBStep`-th k row, so the row index
    // is a base plus a constant step instead of a divide per tile.
    constexpr int kBSvecPerRow = BN / KU;
    constexpr int kBStep = S::threads / kBSvecPerRow;
    const int bColOff = (tid % kBSvecPerRow) * KU;
    const int bRow0 = tid / kBSvecPerRow;
    ConvTapWalk tap_walk;

    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        float* const sA = sAbase + stage * S::a_panel(false);
        float* const sB = sBbase + stage * S::b_panel(false);
        if (p.fill_vec) {
            const int kv = k0 + kg * kGroup;
            conv_tap_seek(p, tap_walk, kv);
            const ConvKDec d = conv_k_dec_at(p, kv, tap_walk);
            const ConvFPanel<S> panel{sA};
            if (tile_interior) {
                fill_a_vec<float, S, BM, BK, true>(p, panel, stage, in, rows, d);
            } else {
                fill_a_vec<float, S, BM, BK, false>(p, panel, stage, in, rows, d);
            }
        } else {
            conv_fill_a<float, S::threads, BM, BK>(p, ConvFPanel<S>{sA}, stage, in, m0, k0);
        }
        // The weight is HWIO with the channel innermost, so a vector is four
        // consecutive output channels of one k and the k stride is the group's
        // channel count. The B panel keeps the [k][n] order the loop reads.
        if (p.weight_vec && n_full && k0 + BK <= K) {
            for (int kr = bRow0; kr < BK; kr += kBStep) {
                cp_async_ca_16B(&sB[kr * S::LDN + bColOff],
                                W + int64_t(n0 + bColOff) * p.w_n + int64_t(k0 + kr) * p.w_ic);
            }
        } else if (p.weight_vec && (N - n0) % KU == 0) {
            // A tile over the n or k edge keeps the vector and zeroes what the
            // filter does not hold, as the f16 fill does: the scalar fallback
            // for the whole panel is what a narrow output costs otherwise.
            const int nvg = (N - n0) / KU;
            const int krows = std::min(BK, K - k0);
            for (int kr = bRow0; kr < BK; kr += kBStep) {
                float* const dst = &sB[kr * S::LDN + bColOff];
                if (bColOff / KU < nvg && kr < krows) {
                    cp_async_ca_16B(dst, W + int64_t(n0 + bColOff) * p.w_n +
                                             int64_t(k0 + kr) * p.w_ic);
                } else {
                    *reinterpret_cast<float4*>(dst) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        } else {
            for (int i = tid; i < BN * BK; i += S::threads) {
                const int row = i / BK;
                const int col = i - row * BK;
                const int n = n0 + row;
                const int k = k0 + col;
                sB[col * S::LDN + row] =
                    (n < N && k < K) ? conv_weight<float>(p, W, n, k) : 0.0f;
            }
        }
        cp_async_commit_group();
    };

    float acc[S::LaneRow][S::LaneCol];
#pragma unroll
    for (int r = 0; r < S::LaneRow; ++r)
#pragma unroll
        for (int c = 0; c < S::LaneCol; ++c) {
            acc[r][c] = 0.0f;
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
        f32_gemm_tile<S, false, false>(sAbase + stage * S::a_panel(false),
                                            sBbase + stage * S::b_panel(false), warp_m, warp_n,
                                            lane, acc);
    }

    float const* bias =
        p.bias != nullptr ? static_cast<float const*>(p.bias) + int64_t(g) * p.ocg : nullptr;

    float* part = nullptr;
    if (p.k_splits > 1) {
        part = p.partial + int64_t(blockIdx.z) * int64_t(M) * N;
    }

    // A lane is eight lane-rows by four lane-cols; its accumulator row r is the
    // row eight apart, its column c the next column of the lane's row.
    const int lrow = lane % 8;
    const int lcol = lane / 8;
    const int row0 = warp_m * S::warpRows + lrow;
    const int col0 = warp_n * S::warpCols + lcol * S::LaneCol;
    if (conv_epilogue_stream_ok(p)) {
        // The plain form (see its note): one block-uniform branch in place of
        // the six the general loop tests per element, and the lane's run of
        // eight columns as two 16 B stores.
        conv_epilogue_stream_f<S, Epi>(p, acc, bias, out_base, m0, n0, M, N, row0, col0);
        return;
    }
#pragma unroll
    for (int r = 0; r < S::LaneRow; ++r) {
        const int m = m0 + row0 + r * 8;
        if (m >= M) {
            continue;
        }
        const int64_t row_base = conv_pixel_base(p, out_base, m);
#pragma unroll
        for (int c = 0; c < S::LaneCol; ++c) {
            const int n = n0 + col0 + c;
            if (n >= N) {
                continue;
            }
            float v = acc[r][c];
            if (part != nullptr) {
                part[int64_t(m) * N + n] = v;
                continue;
            }
            if (bias != nullptr) {
                v += bias[n];
            }
            if (p.pre_act) {
                v += float(*conv_row_addr<float>(p, row_base, n));
            }
            v = gemm_apply_qdq(p.qdq, v);
            v = fminf(fmaxf(v, p.min_clip), p.max_clip);
            v = conv_activate<Epi>(p, v);
            conv_row_store<float>(p, row_base, n, v);
        }
    }
}

// ============================================================
// split-K reduction
// ============================================================

/// Sum the k-split planes of one conv and run the epilogue once, exactly as the
/// single-pass kernel would have. One thread per (pixel, channel), planes in
/// split order so a split count is deterministic. The output goes through the
/// operator's own addressing, since an NHWC row is pitch-padded.
template <class Elem> __global__ void conv_splitk_reduce_kernel(ConvParams p)
{
    const int M = p.oh * p.ow;
    const int N = p.ocg;
    const int64_t plane = int64_t(M) * N;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= plane) {
        return;
    }

    const int pixel = int(idx / N);
    const int n = int(idx - int64_t(pixel) * N);
    const int zg = int(blockIdx.y);

    const float* src = p.partial + int64_t(zg) * p.k_splits * plane + idx;
    float sum = 0.0f;
    for (int s = 0; s < p.k_splits; ++s) {
        sum += src[int64_t(s) * plane];
    }

    const int zb = zg / p.groups;
    const int g = zg - zb * p.groups;
    const int64_t out_base = int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c;

    float v = sum;
    if (p.bias != nullptr) {
        v += gemm_to_float(static_cast<const Elem*>(p.bias)[int64_t(g) * p.ocg + n]);
    }
    if (p.pre_act) {
        v += float(*conv_out_addr<Elem>(p, out_base, pixel, n));
    }
    v = gemm_apply_qdq(p.qdq, v);
    v = fminf(fmaxf(v, p.min_clip), p.max_clip);
    v = gemm_apply_epilogue(p.epilogue, p.ep_alpha, p.ep_beta, v);
    conv_store<Elem>(p, out_base, pixel, n, v);
}

// ============================================================
// Launch
// ============================================================


/// Sum the split planes and hand the scratch back. Shared by every tile and
/// both element types.
template <class Elem>
inline void conv_reduce(ConvParams& p, detail::GemmWorkspace ws, cudaStream_t stream)
{
    constexpr int kReduceThreads = 256;
    const int64_t plane = int64_t(p.oh) * p.ow * p.ocg;
    dim3 rgrid(unsigned((plane + kReduceThreads - 1) / kReduceThreads),
               unsigned(p.batch * p.groups), 1);
    conv_splitk_reduce_kernel<Elem><<<rgrid, kReduceThreads, 0, stream>>>(p);
    detail::gemm_workspace_free(ws, stream);
}

template <class Elem, class S, int Epi>
inline void launch_conv_h_as(ConvParams& p, cudaStream_t stream)
{
    constexpr int smem = S::kSmemBytes;
    auto kernel = conv_gemm_h_kernel<Elem, S, Epi>;
    static const cudaError_t cfg =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    (void)cfg;

    // Half a wave, and no cut under 24 k tiles. The layer table
    // (`cuda_conv2d_backbones`) is what redrew the line: a half-wave plane with a
    // deep k axis wants the cut badly -- 14x14x512 k3 (VGG conv5_1, rn18 layer4)
    // 11.8 -> 19.3 TFLOPS, 28x28x256 k3 s2 10.0 -> 14.2 -- while a shallow one
    // loses by it (56x56x64 k3, 9 k tiles, 13.5 -> 9.7 at two splits) because the
    // two-tile prologue and the f32 plane are what a split buys.
    const detail::GemmWorkspace ws =
        conv_split_workspace(p, S::BM, S::BN, S::BK, smem, 2, stream, 4, 24);
    dim3 grid(ceil_div(p.oh * p.ow, S::BM), ceil_div(p.ocg, S::BN),
              p.batch * p.groups * p.k_splits);
    kernel<<<grid, S::threads, smem, stream>>>(p);
    if (p.k_splits > 1) {
        conv_reduce<Elem>(p, ws, stream);
    }
}

/// The reduction depth past which the other arm wins its turn.
///
/// Eight warps of 32x16 are there to hide the gather's latency with more
/// resident warps, and a deep k axis does that by itself: the prologue is the
/// first tile and nothing after it, so once the pipeline is running the latency
/// is gone and what is left is instructions per MMA -- where four warps of 32x32
/// carry a quarter fewer ldmatrix per MMA. The f32 twin's lever is the third
/// stage rather than the warp count, and it turns at the same place.
///
/// The line is drawn on K, not on k tiles, because the two dtypes use different
/// k depths (64 halves against 16 floats) and the crossover is the same shape in
/// both: 112x112x128 3x3 (K = 1152) still wants the shallow arm, 56x56x256 3x3
/// (K = 2304) and 28x28x128 5x5 (K = 3200) want the deep one.
constexpr int kConvDeepK = 1536;

/// The wide-plane tile (128x64 of output, eight 32x32 warps, two blocks a SM)
/// is the gather kernel's other answer to a dense loop: twice the products per
/// barrier and two-thirds the ldmatrix per HMMA. Its price is block count and
/// shared memory, so it wants a plane that still fills the machine when a block
/// covers 128 pixels and a reduction long enough for the loop to dominate the
/// prologue. Measured against the production tiles (`cuda_conv2d_occ_ab`, f16,
/// interleaved): 224x224x128 1.067x, 224x224x256 1.211x, 448x448x256 1.136x,
/// 112x112x256 1.058-1.119x, 112x112x128 1.006x -- while 56x56x128 0.868x,
/// 56x56x256 0.940x and 224x224x64 (K = 576) 0.968x lose.
constexpr int64_t kConvWidePixels = 12544;
constexpr int kConvWideK = 1152;

inline int conv_k_depth(const ConvParams& p)
{
    return p.icg * p.kh * p.kw;
}

inline bool conv_wants_deep(const ConvParams& p)
{
    return conv_k_depth(p) >= kConvDeepK;
}

/// The band route's shape: a 3x3 unit-stride window, one channel group per k
/// tile, the 16 B activation the staging copies, and a block's pixels inside a
/// single output row.
inline bool conv_direct_applies(const ConvParams& p)
{
    return p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 &&
           p.icg == ConvShapeHDirect::BK && p.fill_vec && p.ow % ConvShapeHDirect::BM == 0;
}

template <class Elem, class S, int Epi>
inline void launch_conv_h_direct_as(ConvParams& p, cudaStream_t stream)
{
    constexpr int smem = conv_direct_smem_bytes<S, Elem>();
    auto kernel = conv_gemm_h_direct_kernel<Elem, S, Epi>;
    static const cudaError_t cfg =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    (void)cfg;

    const detail::GemmWorkspace ws = conv_split_workspace(p, S::BM, S::BN, S::BK, smem, 4, stream);
    dim3 grid(ceil_div(p.oh * p.ow, S::BM), ceil_div(p.ocg, S::BN),
              p.batch * p.groups * p.k_splits);
    kernel<<<grid, S::threads, smem, stream>>>(p);
    if (p.k_splits > 1) {
        conv_reduce<Elem>(p, ws, stream);
    }
}

template <class Elem> inline void launch_conv_h_direct(ConvParams& p, cudaStream_t stream)
{
    switch (conv_epi_tag(p)) {
    case kConvEpiNone:
        launch_conv_h_direct_as<Elem, ConvShapeHDirect, kConvEpiNone>(p, stream);
        break;
    case kConvEpiRelu:
        launch_conv_h_direct_as<Elem, ConvShapeHDirect, kConvEpiRelu>(p, stream);
        break;
    case kConvEpiRelu6:
        launch_conv_h_direct_as<Elem, ConvShapeHDirect, kConvEpiRelu6>(p, stream);
        break;
    case kConvEpiHardSwish:
        launch_conv_h_direct_as<Elem, ConvShapeHDirect, kConvEpiHardSwish>(p, stream);
        break;
    default:
        launch_conv_h_direct_as<Elem, ConvShapeHDirect, kConvEpiGeneral>(p, stream);
        break;
    }
}

template <class Elem> void launch_conv_h(ConvParams& p, cudaStream_t stream)
{
    const int knob = ::nnops::detail::cuda_conv_direct.load(std::memory_order_relaxed);
    if (knob != 0 && conv_direct_applies(p)) {
        launch_conv_h_direct<Elem>(p, stream);
        return;
    }
    // The knob is a bench: it prices its tiles on any shape, the deep k row
    // included, so the tile choice and the K line can be judged together.
    // Measured against the production 128x64 tile on the wide 3x3s (f16,
    // interleaved): the 64x64 tile 0.86-0.90x, its three-stage twin 0.77-0.90x,
    // the BK=32 three-block twin 0.36x (the 84-register cap spills) and its
    // four-stage twin 0.71-0.75x. 48 KB of panels is what two blocks a SM buys,
    // and BK=64 is what keeps the barrier per 32 HMMA.
    //
    // Both larger output tiles were measured against the L2 reading below
    // (`cuda_conv2d_big2_ab`, `cuda_conv2d_nofill_ab`'s traffic argument) and
    // lost: 128x128 from eight 64x32 warps 0.64-0.80x -- a 16-atom warp tile's
    // acc16 plus the fold's f32 carry is 96 registers against the 128 two blocks
    // leave, so it spills 120 B -- and 256x64 from sixteen warps in one block
    // 0.72-0.84x, where the halved weight traffic does not pay for the one CTA
    // and the sixteen-warp barrier. A thread's register budget, not the panels,
    // is what pins the output tile at 8192.
    // A reduction that fits one 32-deep k tile, on a plane wide enough to
    // carry the extra blocks: the shallow row (see its note).
    if (conv_k_depth(p) <= kConvShallowK && int64_t(p.oh) * p.ow >= 4096 &&
        (p.sh > 1 || p.sw > 1) && p.ocg > 0 && p.ocg <= 64) {
        switch (conv_epi_tag(p)) {
        case kConvEpiNone:
            launch_conv_h_as<Elem, ConvShapeHShallow, kConvEpiNone>(p, stream);
            return;
        case kConvEpiRelu:
            launch_conv_h_as<Elem, ConvShapeHShallow, kConvEpiRelu>(p, stream);
            return;
        case kConvEpiRelu6:
            launch_conv_h_as<Elem, ConvShapeHShallow, kConvEpiRelu6>(p, stream);
            return;
        case kConvEpiHardSwish:
            launch_conv_h_as<Elem, ConvShapeHShallow, kConvEpiHardSwish>(p, stream);
            return;
        default:
            launch_conv_h_as<Elem, ConvShapeHShallow, kConvEpiGeneral>(p, stream);
            return;
        }
    }
    // An output-channel count under the 64-wide tile: a 32-wide n tile leaves
    // no dead n half (the mma and the filter panel both halve), and four warps
    // a block still fill the plane.
    if (p.ocg > 0 && p.ocg <= ConvShapeHNarrow::BN) {
        switch (conv_epi_tag(p)) {
        case kConvEpiNone:
            launch_conv_h_as<Elem, ConvShapeHNarrow, kConvEpiNone>(p, stream);
            return;
        case kConvEpiRelu:
            launch_conv_h_as<Elem, ConvShapeHNarrow, kConvEpiRelu>(p, stream);
            return;
        case kConvEpiRelu6:
            launch_conv_h_as<Elem, ConvShapeHNarrow, kConvEpiRelu6>(p, stream);
            return;
        case kConvEpiHardSwish:
            launch_conv_h_as<Elem, ConvShapeHNarrow, kConvEpiHardSwish>(p, stream);
            return;
        default:
            launch_conv_h_as<Elem, ConvShapeHNarrow, kConvEpiGeneral>(p, stream);
            return;
        }
    }
    // A plane that still fills the machine at 128 pixels a block, over a
    // reduction long enough to carry the tile's prologue.
    const bool wide = int64_t(p.oh) * p.ow >= kConvWidePixels && conv_k_depth(p) >= kConvWideK;
    if (wide) {
        switch (conv_epi_tag(p)) {
        case kConvEpiNone:
            launch_conv_h_as<Elem, ConvShapeHWide, kConvEpiNone>(p, stream);
            return;
        case kConvEpiRelu:
            launch_conv_h_as<Elem, ConvShapeHWide, kConvEpiRelu>(p, stream);
            return;
        case kConvEpiRelu6:
            launch_conv_h_as<Elem, ConvShapeHWide, kConvEpiRelu6>(p, stream);
            return;
        case kConvEpiHardSwish:
            launch_conv_h_as<Elem, ConvShapeHWide, kConvEpiHardSwish>(p, stream);
            return;
        default:
            launch_conv_h_as<Elem, ConvShapeHWide, kConvEpiGeneral>(p, stream);
            return;
        }
    }
    if (conv_wants_deep(p)) {
        switch (conv_epi_tag(p)) {
        case kConvEpiNone:
            launch_conv_h_as<Elem, ConvShapeHDeep, kConvEpiNone>(p, stream);
            return;
        case kConvEpiRelu:
            launch_conv_h_as<Elem, ConvShapeHDeep, kConvEpiRelu>(p, stream);
            return;
        case kConvEpiRelu6:
            launch_conv_h_as<Elem, ConvShapeHDeep, kConvEpiRelu6>(p, stream);
            return;
        case kConvEpiHardSwish:
            launch_conv_h_as<Elem, ConvShapeHDeep, kConvEpiHardSwish>(p, stream);
            return;
        default:
            launch_conv_h_as<Elem, ConvShapeHDeep, kConvEpiGeneral>(p, stream);
            return;
        }
    }
    switch (conv_epi_tag(p)) {
    case kConvEpiNone:
        launch_conv_h_as<Elem, ConvShapeH, kConvEpiNone>(p, stream);
        break;
    case kConvEpiRelu:
        launch_conv_h_as<Elem, ConvShapeH, kConvEpiRelu>(p, stream);
        break;
    case kConvEpiRelu6:
        launch_conv_h_as<Elem, ConvShapeH, kConvEpiRelu6>(p, stream);
        break;
    case kConvEpiHardSwish:
        launch_conv_h_as<Elem, ConvShapeH, kConvEpiHardSwish>(p, stream);
        break;
    default:
        launch_conv_h_as<Elem, ConvShapeH, kConvEpiGeneral>(p, stream);
        break;
    }
}

template <class S, int Epi> inline void launch_conv_f_as(ConvParams& p, cudaStream_t stream)
{
    constexpr int smem = S::panel_bytes(false, false);
    auto kernel = conv_gemm_f_kernel<S, Epi>;
    static const cudaError_t cfg =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    (void)cfg;

    const detail::GemmWorkspace ws = conv_split_workspace(p, S::BM, S::BN, S::BK, smem, 2, stream);
    dim3 grid(ceil_div(p.oh * p.ow, S::BM), ceil_div(p.ocg, S::BN),
              p.batch * p.groups * p.k_splits);
    kernel<<<grid, S::threads, smem, stream>>>(p);
    if (p.k_splits > 1) {
        conv_reduce<float>(p, ws, stream);
    }
}

inline void launch_conv_f(ConvParams& p, cudaStream_t stream)
{
    if (conv_wants_deep(p)) {
        launch_conv_f_as<ConvShapeFDeep, kConvEpiGeneral>(p, stream);
        return;
    }
    switch (conv_epi_tag(p)) {
    case kConvEpiNone: launch_conv_f_as<ConvShapeF, kConvEpiNone>(p, stream); break;
    case kConvEpiRelu: launch_conv_f_as<ConvShapeF, kConvEpiRelu>(p, stream); break;
    case kConvEpiRelu6: launch_conv_f_as<ConvShapeF, kConvEpiRelu6>(p, stream); break;
    case kConvEpiHardSwish: launch_conv_f_as<ConvShapeF, kConvEpiHardSwish>(p, stream); break;
    default: launch_conv_f_as<ConvShapeF, kConvEpiGeneral>(p, stream); break;
    }
}

/// Where the two engines cross, measured on the pointwise shapes in both
/// dtypes (`bench_cuda_conv2d pointwise`, interleaved arms). The dense GEMM
/// wants a plane wide enough to fill its grid; past that f32 is a win at any
/// reduction depth (112x112x64 1.9x, 64x64x256 1.5x, 224x224x256 1.3x). Below
/// 4096 pixels the conv kernel's split-K covers a starved grid with work the
/// GEMM's own cut does not, and it wins there at every depth measured.
constexpr int64_t kConvPointwiseMinPixels = 4096;
/// The f16 side was re-measured after the conv tile's epilogue became the
/// straight-line one (`conv_epilogue_stream`), which moved the crossing a long
/// way: the conv kernel now wins every shallow plane, and 112^2 at ic 16 is
/// 0.64x the GEMM, 56^2 at 24 0.58x, 14^2 at 96 0.54x. The GEMM keeps three
/// windows -- a deep reduction on a plane that fills its grid (ic 512 at 4096
/// pixels and up: 64^2 1.15x, 96^2 1.45x, 112^2 1.47x) and a 256-deep one on a
/// very wide plane (224^2 1.11x; 96^2 is already 0.95x for the conv).
constexpr int64_t kConvPointwiseF16DeepPixels = 4096;
constexpr int64_t kConvPointwiseF16DeepIc = 512;
constexpr int64_t kConvPointwiseF16WidePixels = 16384;

/// The short-K window where the engine's k-major B pose beats the n-major one.
/// The n-major panel is read with `ldmatrix.trans`, and while a block is short
/// the panel's fill and that read are a bigger share of it. Measured interleaved
/// on one pair of buffers (`bench_cuda_matmul shortk_pose`, Tile7 both arms):
/// K=64 1.000x, K=128 1.03x, K=256 1.06-1.08x, K=512 0.996x, K=1024 0.96x.
constexpr int64_t kConvPointwisePoseMinIc = 128;
constexpr int64_t kConvPointwisePoseMaxIc = 256;

/// `[ic][oc]` to `[oc][ic]` through a 32x32 shared tile. The 1x1 route's weight
/// is at most a few hundred KB, so this is one launch and one copy, and the pose
/// it buys is worth 3-8% of the product at these depths.
template <class Elem>
__global__ void conv_weight_transpose_kernel(const Elem* __restrict__ src, Elem* __restrict__ dst,
                                             int rows, int cols)
{
    __shared__ Elem tile[32][33];
    const int bx = int(blockIdx.x), by = int(blockIdx.y);
    const int tx = int(threadIdx.x), ty = int(threadIdx.y);
    for (int j = 0; j < 32; j += 8) {
        const int r = by * 32 + ty + j; // source row (ic)
        const int c = bx * 32 + tx;     // source column (oc)
        if (r < rows && c < cols) {
            tile[ty + j][tx] = src[int64_t(r) * cols + c];
        }
    }
    __syncthreads();
    for (int j = 0; j < 32; j += 8) {
        const int o = bx * 32 + ty + j; // destination row (oc)
        const int i = by * 32 + tx;     // destination column (ic)
        if (o < cols && i < rows) {
            dst[int64_t(o) * rows + i] = tile[tx][ty + j];
        }
    }
}

/// A 1x1 convolution to a single output channel is one dot product a pixel, not
/// a matrix multiply: as a GEMM it is n = 1, so the dense engine's n tile is
/// 31/32 dead and its panels cost more than the reduction. What the arithmetic
/// actually is, is a pass over the activation — 518x518x32 is 17 MB in and
/// 0.5 MB out, i.e. bandwidth, not FLOPs. One 16 B vector a lane, `LANES` lanes
/// a pixel (the row of a pixel is `LANES * 8` halves wide per step, so a warp's
/// loads are contiguous), one shuffle reduce, one store.
template <int LANES>
__global__ void conv_pw_dot1_kernel(const __half* __restrict__ in,
                                    const __half* __restrict__ w,
                                    const __half* __restrict__ bias, __half* __restrict__ out,
                                    int64_t m, int k, QdqStage q, int epi, float ea, float eb,
                                    float lo, float hi)
{
    const int lane = int(threadIdx.x) & (LANES - 1);
    const int64_t pix = int64_t(blockIdx.x) * (blockDim.x / LANES) + int(threadIdx.x) / LANES;
    // A block whose tail runs past the plane keeps the warp whole -- the reduce
    // below is a shuffle over all 32 lanes -- and drops the store instead.
    const __half* const row = in + (pix < m ? pix : m - 1) * int64_t(k);
    float acc = 0.0f;
    const int kv = k & ~7; ///< the last whole 16 B vector
    for (int kk = lane * 8; kk < kv; kk += LANES * 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(row + kk);
        const uint4 b = *reinterpret_cast<const uint4*>(w + kk);
        const __half2* const ah = reinterpret_cast<const __half2*>(&a);
        const __half2* const bh = reinterpret_cast<const __half2*>(&b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 av = __half22float2(ah[i]);
            const float2 bv = __half22float2(bh[i]);
            acc = fmaf(av.x, bv.x, acc);
            acc = fmaf(av.y, bv.y, acc);
        }
    }
    if (lane == 0) {
        for (int kk = kv; kk < k; ++kk) {
            acc = fmaf(__half2float(row[kk]), __half2float(w[kk]), acc);
        }
    }
#pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0 && pix < m) {
        if (bias != nullptr) {
            acc += __half2float(bias[0]);
        }
        out[pix] = __float2half_rn(
            gemm_finish_epilogue(q, EpilogueActivateType(epi), ea, eb, lo, hi, acc));
    }
}

/// A 1x1 weight at unit stride, no padding and one group is a plain GEMM, the
/// same reduction the CPU route takes as its pointwise plan: the pixel axis is
/// M, the channels are K, and the HWIO weight's `[IC][OC]` rows are B n-major.
///
/// The conv kernel would still gather that A row tap by tap through a
/// shared-memory panel and carry the split-K planner; the dense engine reads the
/// activation row itself, with its own tile and its own k cut. Only a dense NHWC
/// activation and output can be posed as one matrix, which is what the strides
/// below test — an NHWC view is dense by contract, but a caller can still hand a
/// sliced one.
///
/// Returns false when the call is outside the pose; the conv kernel runs then.
Status conv_pointwise_gemm(const Conv2DAttributes& attrs, const TensorView& act,
                           const TensorView& wgt, TensorView& output,
                           const TensorView* bias, cudaStream_t stream)
{
    if (attrs.kernel_size[0] != 1 || attrs.kernel_size[1] != 1 ||
        attrs.stride[0] != 1 || attrs.stride[1] != 1 ||
        attrs.dilation[0] != 1 || attrs.dilation[1] != 1 ||
        pad_begin(attrs, 0) != 0 || pad_end(attrs, 0) != 0 ||
        pad_begin(attrs, 1) != 0 || pad_end(attrs, 1) != 0 || attrs.groups != 1) {
        return Status::unsupported;
    }
    const int knob = ::nnops::detail::cuda_conv_pw.load(std::memory_order_relaxed);
    if (knob == 0) {
        return Status::unsupported;
    }

    const int64_t ic = act.shape(3);
    const int64_t oc = output.shape(3);
    const int64_t iw = act.shape(2);
    const int64_t ih = act.shape(1);
    const int64_t ow = output.shape(2);
    const int64_t oh = output.shape(1);
    // A: pixels x channels, one row per pixel; C: the same rows of the output.
    if (act.stride_elems(3) != 1 || act.stride_elems(2) != ic ||
        act.stride_elems(1) != iw * ic || act.stride_elems(0) != ih * iw * ic) {
        return Status::unsupported;
    }
    if (output.stride_elems(3) != 1 || output.stride_elems(2) != oc ||
        output.stride_elems(1) != ow * oc || output.stride_elems(0) != oh * ow * oc) {
        return Status::unsupported;
    }
    // B n-major: HWIO's oc axis contiguous and its ic row OC long.
    if (wgt.stride_elems(3) != 1 || wgt.stride_elems(2) != oc) {
        return Status::unsupported;
    }

    const int64_t m = act.shape(0) * ih * iw;
    if (m <= 0 || m > (int64_t(1) << 30) || ic <= 0 || oc <= 0) {
        return Status::unsupported;
    }
    // One output channel: the per-pixel dot, which the GEMM pose would price as
    // a tile 31/32 dead. It reads the same dense A rows and the same contiguous
    // IC-long weight, so the strides checked above are all it needs.
    if (act.data_type() == DataType::f16 && oc == 1 && !attrs.add_to && (ic % 8) == 0 &&
        (reinterpret_cast<uintptr_t>(act.ptr<void>()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(wgt.ptr<void>()) & 15u) == 0) {
        constexpr int kLanes = 4;
        constexpr int kThreads = 256;
        const int64_t per_block = kThreads / kLanes;
        const dim3 grid(unsigned(ceil_div(m, per_block)));
        conv_pw_dot1_kernel<kLanes><<<grid, kThreads, 0, stream>>>(
            static_cast<const __half*>(act.ptr<void>()),
            static_cast<const __half*>(wgt.ptr<void>()),
            bias != nullptr ? static_cast<const __half*>(bias->ptr<void>()) : nullptr,
            static_cast<__half*>(output.ptr<void>()), m, int(ic),
            make_qdq_stage(attrs.epilogue), int(attrs.epilogue.type), attrs.epilogue.alpha,
            attrs.epilogue.beta, attrs.epilogue.min_clip, attrs.epilogue.max_clip);
        return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
    }
    // The knob's 1 forces the arm through this gate so a bench can price both
    // engines on a shape the rule declines; the automatic route stops here.
    if (knob < 0) {
        const bool fp32 = act.data_type() == DataType::f32;
        const bool take =
            m >= kConvPointwiseMinPixels &&
            (fp32 || (ic >= kConvPointwiseF16DeepIc && m >= kConvPointwiseF16DeepPixels) ||
             (ic >= 256 && m >= kConvPointwiseF16WidePixels));
        if (!take) {
            return Status::unsupported;
        }
    }

    GemmParams p;
    p.a = act.ptr<void>();
    p.b = wgt.ptr<void>();
    p.c = output.ptr<void>();
    // Short-K f16/bf16 takes the engine's k-major B pose: one transposed copy of
    // the weight into the workspace, and the panel is read instead of
    // `ldmatrix.trans`'d. The knob's 0 is the bench's n-major arm.
    const DataType dt = act.data_type();
    const int pose = ::nnops::detail::cuda_conv_pw_pose.load(std::memory_order_relaxed);
    detail::GemmWorkspace fws;
    if (pose != 0 && (dt == DataType::f16 || dt == DataType::bf16) &&
        ic >= kConvPointwisePoseMinIc && ic <= kConvPointwisePoseMaxIc) {
        fws = detail::gemm_workspace_alloc(ic * oc * int64_t(data_type_size(dt)), stream);
        if (fws.ptr != nullptr) {
            const dim3 grid(unsigned(ceil_div(oc, 32)), unsigned(ceil_div(ic, 32)));
            const dim3 block(32, 8);
            if (dt == DataType::f16) {
                conv_weight_transpose_kernel<__half><<<grid, block, 0, stream>>>(
                    static_cast<const __half*>(wgt.ptr<void>()), static_cast<__half*>(fws.ptr),
                    int(ic), int(oc));
            } else {
                conv_weight_transpose_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(wgt.ptr<void>()),
                    static_cast<__nv_bfloat16*>(fws.ptr), int(ic), int(oc));
            }
            p.b = fws.ptr;
        }
    }
    p.m = static_cast<int>(m);
    p.n = static_cast<int>(oc);
    p.k = static_cast<int>(ic);
    p.lda = ic;
    p.ldb = fws.ptr != nullptr ? ic : oc;
    p.ldc = oc;
    p.epi.alpha = 1.0f;
    p.epi.beta = 0.0f;
    p.epi.bias = bias != nullptr ? bias->ptr<void>() : nullptr;
    p.epi.bias_row = false;
    p.epi.type = attrs.epilogue.type;
    p.epi.ep_alpha = attrs.epilogue.alpha;
    p.epi.ep_beta = attrs.epilogue.beta;
    p.epi.min_clip = attrs.epilogue.min_clip;
    p.epi.max_clip = attrs.epilogue.max_clip;
    p.epi.qdq = make_qdq_stage(attrs.epilogue);
    // add_to reads the destination back after the activation, which is exactly
    // what the dense epilogue's residual pointer does. The pre-activation form
    // is the epilogue's beta slot instead: it adds `beta * C` before the clamp
    // and the activation, which is the ResNet block's relu(conv + identity).
    if (attrs.add_to && attrs.residual_pre_activation) {
        p.epi.beta = 1.0f;
    } else if (attrs.add_to) {
        p.epi.residual = output.ptr<void>();
        p.epi.ldr = oc;
    }

    const Status st = dense_gemm_status(p, act.data_type(), /*transpose_a=*/false,
                                        /*transpose_b=*/fws.ptr != nullptr, stream);
    if (st != Status::ok && std::getenv("NNOPS_CONV_LOG") != nullptr) {
        std::fprintf(stderr,
                     "conv2d: pointwise gemm declined: m=%d n=%d k=%d lda=%d ldb=%d st=%s\n",
                     int(p.m), int(p.n), int(p.k), int(p.lda), int(p.ldb), to_string(st));
    }
    if (fws.ptr != nullptr) {
        detail::gemm_workspace_free(fws, stream);
    }
    return st;
}

} // namespace

Status conv2d_cuda(const Conv2DAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;

    // The quantized family is an s8 weight against a pre-quantized u8/s8
    // activation; it owns its own kernel pair (conv2d_i8.cu).
    if (is_quantized_conv2d(wgt.data_type())) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        return conv2d_i8_cuda(attrs, output, inputs, ctx);
    }

    const DataType dt = act.data_type();
    if ((dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) ||
        wgt.data_type() != dt || output.data_type() != dt) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }
    if (attrs.algorithm == ConvAlgorithm::Winograd) {
        return Status::unsupported;
    }
    // The int8 blob is the quantized kernel's, and this route would read its
    // descriptor as an HWIO weight.
    if (is_packed_conv_weight(wgt.layout()) || is_wino_weight(wgt.layout()) ||
        is_cuda_conv_weight(wgt.layout())) {
        return Status::unsupported;
    }

    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const Status pointwise =
        conv_pointwise_gemm(attrs, act, wgt, output, bias, stream);
    if (pointwise != Status::unsupported) {
        return pointwise;
    }

    ConvParams p;
    p.batch = static_cast<int>(act.shape(0));
    p.ic = static_cast<int>(act.shape(3));
    p.ih = static_cast<int>(act.shape(1));
    p.iw = static_cast<int>(act.shape(2));
    p.oc = static_cast<int>(output.shape(3));
    p.oh = static_cast<int>(output.shape(1));
    p.ow = static_cast<int>(output.shape(2));
    p.icg = static_cast<int>(wgt.shape(2));
    p.groups = static_cast<int>(attrs.groups);
    p.ocg = p.oc / p.groups;

    p.kh = static_cast<int>(attrs.kernel_size[0]);
    p.kw = static_cast<int>(attrs.kernel_size[1]);
    p.sh = static_cast<int>(attrs.stride[0]);
    p.sw = static_cast<int>(attrs.stride[1]);
    p.dh = static_cast<int>(attrs.dilation[0]);
    p.dw = static_cast<int>(attrs.dilation[1]);
    p.ph = static_cast<int>(pad_begin(attrs, 0));
    p.pw = static_cast<int>(pad_begin(attrs, 1));

    p.in_batch = act.stride_elems(0);
    p.in_c = act.stride_elems(3);
    p.in_h = act.stride_elems(1);
    p.in_w = act.stride_elems(2);
    p.out_batch = output.stride_elems(0);
    p.out_c = output.stride_elems(3);
    p.out_h = output.stride_elems(1);
    p.out_w = output.stride_elems(2);

    p.input = act.ptr<void>();
    p.weight = wgt.ptr<void>();
    p.output = output.ptr<void>();
    p.bias = bias != nullptr ? bias->ptr<void>() : nullptr;

    p.epilogue = attrs.epilogue.type;
    p.ep_alpha = attrs.epilogue.alpha;
    p.ep_beta = attrs.epilogue.beta;
    // The epilogue contract is activate(clamp(x, min_clip, max_clip)) on every
    // backend; the descriptor's bounds go through as-is.
    p.min_clip = attrs.epilogue.min_clip;
    p.max_clip = attrs.epilogue.max_clip;
    p.qdq = make_qdq_stage(attrs.epilogue);
    p.add_to = attrs.add_to;
    p.pre_act = attrs.add_to && attrs.residual_pre_activation;

    // The weight's own strides. `w_k_dense` says the k axis (IC/G·KH·KW) is
    // contiguous, which is what lets the kernel pose the weight as a plain
    // [OC/G][K] matrix; a padded weight row is not, and then B is gathered
    // element by element instead.
    // HWIO [KH][KW][IC/G][OC]
    p.w_kh = wgt.stride_elems(0);
    p.w_kw = wgt.stride_elems(1);
    p.w_ic = wgt.stride_elems(2);
    p.w_n = wgt.stride_elems(3);
    p.w_k_dense = p.w_n == 1 && p.w_ic == p.oc && p.w_kw == int64_t(p.icg) * p.oc &&
                  p.w_kh == int64_t(p.kw) * p.icg * p.oc;

    // A 16 B cp.async down the weight's contiguous axis: HWIO rows are OC long,
    // and a group's base moves by a whole number of rows.
    const int64_t esz = static_cast<int64_t>(data_type_size(dt));
    const int64_t row = int64_t(p.oc) * esz;
    p.weight_vec =
        p.w_k_dense && (reinterpret_cast<uintptr_t>(p.weight) % 16 == 0) && (row % 16 == 0);

    // The 16 B A-fill needs four (or eight) whole channels of one
    // tap on a dense channel axis: in_c == 1 puts consecutive channels next to
    // each other, IC/G a multiple of the vector makes a k-group never straddle
    // a tap, and the channel stride is what has to be 16 B aligned.
    const int kGroup = esz == 2 ? 8 : 4;
    p.fill_vec = p.in_c == 1 && p.icg % kGroup == 0 && (p.in_w * esz) % 16 == 0 &&
                 (reinterpret_cast<uintptr_t>(p.input) % 16 == 0);

    // The fill addresses the activation with 32-bit offsets from its block's
    // slice, so it is the slice's span -- not the pixel count -- that has to fit
    // the int range. `conv_offset_span` is that span.
    if (conv_offset_span(p) >= (int64_t(1) << 30) || p.batch * p.groups > 65535 ||
        p.ocg <= 0 || p.icg <= 0 || act.numel() > (int64_t(1) << 30)) {
        // A reduction of nothing is not a product: the CPU route declines an
        // input-channel count of zero, and this one used to launch with an
        // empty k loop and write bias (or the identity) to every output.
        return Status::unsupported;
    }

    if (dt == DataType::bf16) {
        launch_conv_h<__nv_bfloat16>(p, stream);
    } else if (esz == 2) {
        launch_conv_h<__half>(p, stream);
    } else {
        launch_conv_f(p, stream);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (std::getenv("NNOPS_CONV_LOG") != nullptr) {
            std::fprintf(stderr,
                         "conv2d: cuda %s (n=%d ic=%d oc=%d hw=%dx%d k=%dx%d g=%d stride=%d,%d "
                         "pad=%d,%d has_bias=%d add_to=%d epi=%d)\n",
                         cudaGetErrorString(err), p.batch, p.ic, p.oc, p.ih, p.iw, p.kh, p.kw,
                         p.groups, p.sh, p.sw, p.ph, p.pw, int(p.bias != nullptr),
                         int(p.add_to), int(p.epilogue));
        }
        return Status::internal;
    }
    return Status::ok;
}

} // namespace nnops::backend::cuda
