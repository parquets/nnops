/// @file transpose_conv2d.cu
/// @brief CUDA TransposeConv2D — Conv2D's implicit GEMM, cut by output residue
///        class.
///
/// A transposed convolution scatters: every input pixel contributes its whole
/// weight to a neighbourhood of outputs, so posed head-on it is not a GEMM. The
/// obvious repair — walk the output pixels and treat the KH·KW taps as the
/// reduction, zeroing the K positions a stride skips — costs SH·SW times the
/// MACs (4x on the stride-2 upsamplers that are this op's main use).
///
/// The outputs instead sort into residue classes. With
/// c = (oh + PH) mod SH, every output of one class is hit by the same subset of
/// kh, and that subset is an arithmetic progression: kh = k0 + t·step with
/// step = SH/gcd(DH, SH) (for DH = 1 that is just kh ≡ c (mod SH)). Writing
/// oh = c − PH + SH·m turns the class into an ordinary *correlation* with a
/// flipped, cropped kernel — ih = m − j0 − t·(DH/gcd) — which is exactly
/// Conv2D's gather with a negative dilation, a shifted origin and a strided
/// weight tap. So this file poses the same M = pixels, N = OC/G,
/// K = IC/G·Jc_h·Jc_w GEMM as conv2d.cu, one class per blockIdx.z slice,
/// and reuses its tile shapes: the exact MAC count, no padding ring, and a
/// block grid SH·SW times deeper than the undivided one.
///
/// The weight is [IC, OC/G, KH, KW] — the output channel sits *inside* the
/// reduction — so no k-flattening of it is contiguous and B is always gathered
/// element by element; only the activation keeps the 16 B lane, and an NHWC
/// activation has a channel axis dense enough to use it. That also rules out the
/// vectorized weight fill Conv2D's B side has.
///
/// Two geometries do not reach the GEMM. A group one channel wide on both sides
/// — a depthwise transposed convolution, where a 64-wide n tile would run
/// against a 1-wide reduction — has its own route in
/// depthwise_transpose_conv.cu, the same split the CPU backend makes. A
/// geometry the GEMM gates decline (a group under 16 output channels, too many
/// classes or grid slices, a plane past 32-bit indexing) goes to an
/// output-per-thread script instead.
///
/// f32, f16 and bf16 on the float tile. The quantized route — an s8 weight with
/// a pre-quantized or on-the-fly quantized activation — has its own int8 tile
/// over the same class view (transpose_conv2d_i8_cuda_impl below); a depthwise
/// geometry delegates to depthwise_transpose_conv_i8_cuda, and add_to is
/// refused.

#include "../cuda_common.cuh"
#include "../matmul/matmul_f16.cuh"
#include "../matmul/matmul_f32.cuh"
#include "conv_panel.cuh"
#include "transpose_conv_common.cuh"
#include "conv_i8_common.cuh"
#include "nnops/ops/depthwise_transpose_conv.hpp"
#include "nnops/ops/transpose_conv2d.hpp"
#include "nnops/detail/padding.hpp"
#include "../common/device.hpp"

namespace nnops::backend::cuda {

using tconv::ConvParams;
using tconv::TClass;
using tconv::TClassGeom;
using tconv::TClassTable;
using tconv::tconv_apply_geom;
using tconv::tconv_class;
using tconv::tconv_class_table;
using tconv::tconv_geom;
using tconv::tconv_group_off;
using tconv::tconv_store;

Status depthwise_transpose_conv_i8_cuda(const DepthwiseTransposeConv2DAttributes& attrs,
                                        TensorView& output,
                                        std::span<const TensorView> inputs,
                                        const ComputeContext& ctx);

namespace {

/// Element (n, k) of one group's weight, walked through its own strides. The k
/// flattening is channel-fastest inside a tap.
template <class Elem>
__device__ inline Elem tconv_weight(const ConvParams& p, const Elem* base, int n, int k)
{
    const int tap = k / p.icg;
    const int ic = k - tap * p.icg;
    const int kh = tap / p.kw;
    const int kw = tap - kh * p.kw;
    return base[int64_t(n) * p.w_n + int64_t(ic) * p.w_ic + int64_t(kh) * p.w_kh +
                int64_t(kw) * p.w_kw];
}

/// The vector fill, one 16 B vector per (row, k-group): k is the innermost
/// axis, so a group of `kGroup` consecutive k is a run of whole channels
/// inside a single tap -- contiguous in the activation and in the shared tile,
/// so both the load and the store are one 16 B move. The copy is `cp.async`:
/// the per-row bound and k-tail tests become the copy's predicate (zero-filling
/// the shared slot), and its latency retires at the ring's wait instead of
/// stalling the warp inside the gather.
template <class Elem, int Threads, int bM, int bK, class SmemA>
__device__ inline void conv_fill_a_vec(const ConvParams& p, SmemA sA, int stage, const Elem* in,
                                       const ConvRows& rows, int k0)
{
    constexpr int kGroup = 16 / int(sizeof(Elem)); // one 16 B vector of k
    using Vec = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;

    const int K = p.icg * p.kh * p.kw;
    const int kg = int(threadIdx.x) % (bK / kGroup);
    const int k = k0 + kg * kGroup;
    const int tap = k / p.icg;
    const int ic = k - tap * p.icg;
    const int kh = tap / p.kw;
    const int kw = tap - kh * p.kw;
    const int inc = int(p.in_c), inh = int(p.in_h), inw = int(p.in_w);
    const int koff = ic * inc + (kh * p.dh) * inh + (kw * p.dw) * inw;
    const int dh = kh * p.dh, dw = kw * p.dw;
    const bool k_ok = k < K;
    constexpr int Rows = conv_rows_per_thread<Elem, Threads, bM, bK>();

#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        const int ih = rows.oh0[i] + dh;
        const int iw = rows.ow0[i] + dw;
        const bool ok = k_ok && rows.ok[i] && unsigned(ih) < unsigned(p.ih) &&
                        unsigned(iw) < unsigned(p.iw);
        Vec* const dst = reinterpret_cast<Vec*>(&sA(rows.row[i], kg * kGroup, stage));
        cp_async_ca_16B_pred(dst, ok ? in + koff + rows.off[i] : in, ok);
    }
}

/// Fill one shared-memory A tile with the gathered activation. Threads spread
/// over the k axis in channel order (consecutive threads read consecutive
/// channels).
///
/// Every address is a 32-bit offset from the block's already-shifted input
/// pointer, and the walk decodes its starting index once and then steps it: a
/// division by a runtime value is a ~20-instruction sequence on this ISA, and
/// the element-at-a-time form spent two of them on every element of the tile.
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

template <class Elem>
__device__ inline Elem* tconv_out_addr(const ConvParams& p, int64_t base, int pixel, int n)
{
    const int oh = pixel / p.ow;
    const int ow = pixel - oh * p.ow;
    return static_cast<Elem*>(p.output) + base + int64_t(oh) * p.out_h + int64_t(ow) * p.out_w +
           int64_t(n) * p.out_c;
}

/// The f16/bf16 tile's straight-line epilogue: the row decode once an output
/// row, the bias already in registers, then clip and the tagged activation.
template <class Elem, class S, int Epi, bool Fast>
__device__ inline void tconv_store_plain_h(const ConvParams& p, int64_t out_base,
                                           const float (&acc)[S::MA][S::NA][4],
                                           const float (&bv)[S::NA][2], int M, int m0, int n0,
                                           int warp_m, int warp_n, int cm, int cn)
{
    const int N = p.ocg;
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int m = m0 + warp_m * S::WM + i * 16 + cm + rr * 8;
            if (m >= M) {
                continue;
            }
            const int oh = m / p.ow;
            const int ow = m - oh * p.ow;
            const int64_t row_base = out_base + int64_t(oh) * p.out_h + int64_t(ow) * p.out_w;
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int n = gn + cc;
                    if (n >= N) {
                        continue;
                    }
                    float v = acc[i][j][rr * 2 + cc] + bv[j][cc];
                    v = conv_epi::plain_value<Epi, Fast>(v, p.min_clip, p.max_clip, p.epilogue,
                                                         p.ep_alpha, p.ep_beta);
                    *reinterpret_cast<Elem*>(static_cast<Elem*>(p.output) + row_base +
                                             int64_t(n) * p.out_c) = Elem(v);
                }
            }
        }
    }
}

/// A split block writes its raw f32 accumulator into the plane [batch·group]
/// [split][OH·OW][OC/G], indexed by the dense output pixel (oh, ow) so the
/// class decomposition disappears and the reduce pass sees one contiguous
/// image. The host only cuts a split when the output is dense NHWC.
template <class Elem, class S>
__device__ inline void tconv_store_partial_h(const ConvParams& pin, const ConvParams& p,
                                             const TClassGeom& geom, float* __restrict__ part,
                                             const float (&acc)[S::MA][S::NA][4], int M, int m0,
                                             int n0, int warp_m, int warp_n, int cm, int cn)
{
    const int64_t px0 = geom.out_off / pin.out_w;
    const int oh0 = int(px0 / pin.ow);
    const int ow0 = int(px0 - int64_t(oh0) * pin.ow);
    const int N = p.ocg;
    const int OW = pin.ow;
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int m = m0 + warp_m * S::WM + i * 16 + cm + rr * 8;
            if (m >= M) {
                continue;
            }
            const int rc = m / p.ow;
            const int co = m - rc * p.ow;
            const int64_t pix = int64_t(oh0 + pin.sh * rc) * OW + (ow0 + pin.sw * co);
            float* const row = part + pix * N;
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int n = gn + cc;
                    if (n < N) {
                        row[n] = acc[i][j][rr * 2 + cc];
                    }
                }
            }
        }
    }
}

/// Sum the split planes and run the epilogue once, over the dense base output
/// geometry (p is the un-classed parameter block).
template <class Elem>
__global__ void tconv_splitk_reduce_kernel(ConvParams p)
{
    const int64_t N = p.ocg;
    const int64_t P = int64_t(p.oh) * p.ow;
    const int64_t plane = P * N;
    const int64_t zg_n = int64_t(p.batch) * p.groups;
    const int64_t total = zg_n * plane;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int64_t r = idx;
    const int n = int(r % N);
    r /= N;
    const int64_t pix = r % P;
    const int zg = int(r / P);
    const int zb = zg / p.groups;
    const int g = zg - zb * p.groups;
    const float* const base = p.partial + int64_t(zg) * p.k_splits * plane + pix * N + n;
    float sum = 0.0f;
    for (int s = 0; s < p.k_splits; ++s) {
        sum += base[int64_t(s) * plane];
    }
    Elem* const out = static_cast<Elem*>(p.output) + int64_t(zb) * p.out_batch +
                      pix * p.out_w + int64_t(g) * p.ocg + n;
    const Elem* const bias =
        p.bias != nullptr ? static_cast<const Elem*>(p.bias) + int64_t(g) * p.ocg : nullptr;
    tconv_store<Elem>(p, out, sum, n, bias, int64_t(g) * p.ocg + n);
}

// ============================================================
// f16 tensor-core kernel
// ============================================================

/// Conv2D's production f16 tile, for its reasons: 64 pixels by 64 channels from
/// eight 32x16 warps, 64 halves of k, two stages — 80 registers and 32 KB of
/// panels leave three blocks an SM (24 warps), where the old four-warp 32x32
/// tile held 160 registers and twelve warps.
using ConvShapeH = F16TileShape<32, 16, 2, 4, 64, 2, 1, false, 3>;

/// The gather's (row, col, stage) indexer over the k-major swizzled panel.
template <class S, class Elem> using TConvHPanel = conv::KMajorPanel<S, Elem>;

template <class Elem, bool Split>
__global__ __launch_bounds__(ConvShapeH::threads, ConvShapeH::MinBlocks)
void tconv_gemm_h_kernel(ConvParams pin, TClassTable tab)
{
    using S = ConvShapeH;
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;
    /// f16 accumulates in the tensor core's f16 form; bf16 has only f32.
    constexpr bool Acc16 = std::is_same_v<Elem, __half>;

    int zd = int(blockIdx.z);
    int split = 0;
    if constexpr (Split) {
        split = zd % pin.k_splits;
        zd /= pin.k_splits;
    }
    const int cls = zd % pin.classes;
    const int zg = zd / pin.classes;
    const int tid = int(threadIdx.x);
    // The host built the per-class geometry table once; a class count past the
    // table (only depthwise routes) recomputes it here.
    const TClassGeom s_geom =
        tab.valid ? tab.g[cls] : tconv_geom(tconv_class(pin, cls));
    if (s_geom.empty) {
        return;
    }

    const ConvParams p = tconv_apply_geom(pin, s_geom);
    const int M = p.oh * p.ow;
    const int N = p.ocg;
    const int K = p.icg * p.kh * p.kw;
    int kt_begin = 0, kt_count = 0;
    if constexpr (Split) {
        conv_split_range(K, BK, pin.k_splits, split, kt_begin, kt_count);
    } else {
        kt_count = (K + BK - 1) / BK;
    }
    const int kt_end = kt_begin + kt_count;
    const int m0 = int(blockIdx.x) * BM;
    if (m0 >= M) {
        return;
    }
    const int n0 = int(blockIdx.y) * BN;

    const int zb = zg / p.groups;
    const int g = zg - zb * p.groups;

    const int64_t in_base = int64_t(zb) * p.in_batch + int64_t(g) * p.icg * p.in_c;
    const int64_t out_base =
        int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c + s_geom.out_off;

    // A group owns IC/G consecutive input channels, so its weight slice starts
    // at g·IC/G·w_ic -- or the packed blob's own group stride.
    Elem const* W = static_cast<Elem const*>(p.weight) + tconv_group_off(p, g) + s_geom.w_off;
    // Shifted once so the gather's own arithmetic stays 32-bit (the launch gate
    // keeps every offset it forms inside int).
    Elem const* in = static_cast<Elem const*>(p.input) + in_base;
    const ConvRows rows = conv_rows<Elem, S::threads, BM, BK, false>(p, m0);

    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;

    extern __shared__ __align__(16) unsigned char tconv_smem[];
    Elem* const sAbase = reinterpret_cast<Elem*>(tconv_smem);
    Elem* const sBbase = sAbase + ST * S::kAMax;

    const int k_tiles = (K + BK - 1) / BK;
    constexpr int per = S::threads / BK; // weight rows per round

    // One call is one committed group, whether or not it copies anything: the
    // wait's group count has to stay uniform when the reduction runs dry.
    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        Elem* const sA = sAbase + stage * S::kAMax;
        Elem* const sB = sBbase + stage * S::kBMax;
        if (p.fill_vec) {
            conv_fill_a_vec<Elem, S::threads, BM, BK>(p, TConvHPanel<S, Elem>{sA}, stage, in,
                                                      rows, k0);
        } else {
            conv_fill_a<Elem, S::threads, BM, BK>(p, TConvHPanel<S, Elem>{sA}, stage, in, m0, k0);
        }
        // One weight column per thread into the n-major panel. A packed HWIO
        // weight (weight_vec) has its output channels contiguous, so a k row is
        // kNVec 16 B copies through `cp.async`; the raw [IC][OC/G][KH][KW] order
        // still pays the scalar gather.
        const int col = tid % BK;
        const int k = k0 + col;
        const int tap = k / p.icg;
        const int ic = k - tap * p.icg;
        const int kh = tap / p.kw;
        const int kw = tap - kh * p.kw;
        const bool k_ok = k < K;
        const Elem* wc = W + int64_t(ic) * p.w_ic + int64_t(kh) * p.w_kh + int64_t(kw) * p.w_kw;
        if (p.weight_vec) {
            constexpr int kNVec = BN / 8;
            constexpr int kPer = S::threads / BK;
            for (int nv = tid / BK; nv < kNVec; nv += kPer) {
                const int n = n0 + nv * 8;
                Elem* const dst = &sB[f16_swz_n<S>(col, nv * 8)];
                if (n + 8 <= N) {
                    cp_async_ca_16B_pred(dst, k_ok ? wc + n : W, k_ok);
                } else {
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        dst[c] = (k_ok && n + c < N) ? wc[n + c] : gemm_zero<Elem>();
                    }
                }
            }
        } else {
            for (int row = tid / BK; row < BN; row += per) {
                const int n = n0 + row;
                sB[f16_swz_n<S>(col, row)] =
                    (k_ok && n < N) ? wc[int64_t(n) * p.w_n] : gemm_zero<Elem>();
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

    // Prime every stage but one; the loop then keeps exactly ST groups in
    // flight, so `wait_group<ST-2>` retires precisely the tile about to be read.
#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(kt_begin + t, (kt_begin + t) % ST);
    }
    // The panels' ldmatrix addressing, resolved once (see `f16_lane_off`).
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
            if ((kt - kt_begin + 1) % kFoldTiles == 0) { f16_acc16_fold<S>(acc16, acc); }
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

    // C: lane l holds (m = l/4, n = 2*(l%4)), plus the +1 column and the +8 row.
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    if constexpr (Split) {
        const int64_t plane = int64_t(pin.oh) * pin.ow * N;
        float* const part =
            pin.partial + (int64_t(zg) * pin.k_splits + split) * plane;
        tconv_store_partial_h<Elem, S>(pin, p, s_geom, part, acc, M, m0, n0, warp_m, warp_n, cm,
                                       cn);
        return;
    }
    // The bias depends on the column pair alone: read it once per lane here.
    float bv[S::NA][2];
#pragma unroll
    for (int j = 0; j < S::NA; ++j) {
        const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int n = gn + cc;
            bv[j][cc] = (bias != nullptr && n < N) ? gemm_to_float(bias[n]) : 0.0f;
        }
    }
    if (conv_epi::plain_of(p.add_to, p.qdq, p.ep_quant)) {
        const int tag = conv_epi::tag_of(p.epilogue);
#define NNOPS_TCONV_STORE_H(E)                                                                 \
    tconv_store_plain_h<Elem, S, E, false>(p, out_base, acc, bv, M, m0, n0, warp_m, warp_n, \
                                           cm, cn)
        NNOPS_CONV_EPI_SWITCH(tag, NNOPS_TCONV_STORE_H);
#undef NNOPS_TCONV_STORE_H
        return;
    }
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
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int n = gn + cc;
                    if (n >= N) {
                        continue;
                    }
                    Elem* dst = tconv_out_addr<Elem>(p, out_base, m, n);
                    tconv_store<Elem>(p, dst, acc[i][j][rr * 2 + cc], n, bias,
                                      int64_t(g) * p.ocg + n);
                }
            }
        }
    }
}

// ============================================================
// f32 SIMT kernel
// ============================================================

using ConvShapeF = F32TileShape<4, 8, 2, 2, 16, 3>;

/// The A panel in float units, padded rows of `BK + Pad`.
using TConvFPanel = conv::PaddedPanel<ConvShapeF::LDA>;

__global__ __launch_bounds__(ConvShapeF::threads, ConvShapeF::MinBlocks)
void tconv_gemm_f_kernel(ConvParams pin, TClassTable tab)
{
    using S = ConvShapeF;
    using Elem = float;
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;

    const int cls = int(blockIdx.z) % pin.classes;
    const int zg = int(blockIdx.z) / pin.classes;
    const int tid = int(threadIdx.x);
    // The host built the per-class geometry table once; a class count past the
    // table (only depthwise routes) recomputes it here.
    const TClassGeom s_geom =
        tab.valid ? tab.g[cls] : tconv_geom(tconv_class(pin, cls));
    if (s_geom.empty) {
        return;
    }

    const ConvParams p = tconv_apply_geom(pin, s_geom);
    const int M = p.oh * p.ow;
    const int N = p.ocg;
    const int K = p.icg * p.kh * p.kw;
    const int m0 = int(blockIdx.x) * BM;
    if (m0 >= M) {
        return;
    }
    const int n0 = int(blockIdx.y) * BN;

    const int zb = zg / p.groups;
    const int g = zg - zb * p.groups;

    const int64_t in_base = int64_t(zb) * p.in_batch + int64_t(g) * p.icg * p.in_c;
    const int64_t out_base =
        int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c + s_geom.out_off;

    // A group owns IC/G consecutive input channels, so its weight slice starts
    // at g·IC/G·w_ic -- or the packed blob's own group stride.
    Elem const* W = static_cast<Elem const*>(p.weight) + tconv_group_off(p, g) + s_geom.w_off;
    // Shifted once so the gather's own arithmetic stays 32-bit (the launch gate
    // keeps every offset it forms inside int).
    Elem const* in = static_cast<Elem const*>(p.input) + in_base;
    const ConvRows rows = conv_rows<Elem, S::threads, BM, BK, false>(p, m0);

    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;

    extern __shared__ __align__(16) unsigned char tconv_smem[];
    float* const sAbase = reinterpret_cast<float*>(tconv_smem);
    float* const sBbase = sAbase + ST * S::a_panel(false);

    const int k_tiles = (K + BK - 1) / BK;
    constexpr int per = S::threads / BK; // weight rows per round

    auto fill = [&](int kt, int stage) {
        if (kt >= k_tiles) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        float* const sA = sAbase + stage * S::a_panel(false);
        float* const sB = sBbase + stage * S::b_panel(false);
        if (p.fill_vec) {
            conv_fill_a_vec<Elem, S::threads, BM, BK>(p, TConvFPanel{sA}, stage, in, rows, k0);
        } else {
            conv_fill_a<Elem, S::threads, BM, BK>(p, TConvFPanel{sA}, stage, in, m0, k0);
        }
        // One weight column per thread into the [k][n] panel.
        const int col = tid % BK;
        const int k = k0 + col;
        const int tap = k / p.icg;
        const int ic = k - tap * p.icg;
        const int kh = tap / p.kw;
        const int kw = tap - kh * p.kw;
        const bool k_ok = k < K;
        const Elem* wc = W + int64_t(ic) * p.w_ic + int64_t(kh) * p.w_kh + int64_t(kw) * p.w_kw;
        for (int row = tid / BK; row < BN; row += per) {
            const int n = n0 + row;
            sB[col * S::LDN + row] = (k_ok && n < N) ? wc[int64_t(n) * p.w_n] : 0.0f;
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
        fill(t, t % ST);
    }
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt % ST;
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        fill(kt + ST - 1, (kt + ST - 1) % ST);
        f32_gemm_tile<S, false, false>(sAbase + stage * S::a_panel(false),
                                            sBbase + stage * S::b_panel(false), warp_m, warp_n,
                                            lane, acc);
    }

    Elem const* bias =
        p.bias != nullptr ? static_cast<Elem const*>(p.bias) + int64_t(g) * p.ocg : nullptr;

    // A lane is eight lane-rows by four lane-cols; its accumulator row r is the
    // row eight apart, its column c the next column of the lane's row.
    const int lrow = lane % 8;
    const int lcol = lane / 8;
    const int row0 = warp_m * S::warpRows + lrow;
    const int col0 = warp_n * S::warpCols + lcol * S::LaneCol;
#pragma unroll
    for (int r = 0; r < S::LaneRow; ++r) {
        const int m = m0 + row0 + r * 8;
        if (m >= M) {
            continue;
        }
#pragma unroll
        for (int c = 0; c < S::LaneCol; ++c) {
            const int n = n0 + col0 + c;
            if (n >= N) {
                continue;
            }
            Elem* dst = tconv_out_addr<Elem>(p, out_base, m, n);
            tconv_store<Elem>(p, dst, acc[r][c], n, bias, int64_t(g) * p.ocg + n);
        }
    }
}

// ============================================================
// Output-per-thread scripts
// ============================================================

/// Fetch one input channel of one tap with the stride/dilation arithmetic the
/// class decomposition does not need but a general geometry does.
template <class Elem>
__device__ inline bool tconv_tap(const ConvParams& p, const Elem* in, const Elem* w, int ic, int n,
                                 int oh, int ow, int kh, int kw, float& acc)
{
    const int t = oh + p.ph - kh * p.dh;
    if (t < 0 || t % p.sh != 0) {
        return false;
    }
    const int ih = t / p.sh;
    if (ih >= p.ih) {
        return false;
    }
    const int u = ow + p.pw - kw * p.dw;
    if (u < 0 || u % p.sw != 0) {
        return false;
    }
    const int iw = u / p.sw;
    if (iw >= p.iw) {
        return false;
    }
    acc += float(in[int64_t(ih) * p.in_h + int64_t(iw) * p.in_w + int64_t(ic) * p.in_c]) *
           float(w[int64_t(ic) * p.w_ic + int64_t(n) * p.w_n + int64_t(kh) * p.w_kh +
                   int64_t(kw) * p.w_kw]);
    return true;
}

/// One output element per thread, arbitrary layout, stride, dilation and group
/// geometry. blockIdx.x walks (plane, ow tile) flat so the (image, channel) pair
/// needs one division per block rather than one per element.
template <class Elem> __global__ void tconv_plane_kernel(ConvParams p, int ow_tiles)
{
    const int plane = int(blockIdx.x) / ow_tiles;
    const int ow = (int(blockIdx.x) - plane * ow_tiles) * int(blockDim.x) + int(threadIdx.x);
    const int oh = int(blockIdx.y) * int(blockDim.y) + int(threadIdx.y);
    if (ow >= p.ow || oh >= p.oh) {
        return;
    }

    const int oc = plane % p.oc;
    const int zb = plane / p.oc;
    const int g = oc / p.ocg;
    const int n = oc - g * p.ocg;

    const Elem* in =
        static_cast<const Elem*>(p.input) + int64_t(zb) * p.in_batch + int64_t(g) * p.icg * p.in_c;
    const Elem* w = static_cast<const Elem*>(p.weight) + int64_t(g) * p.icg * p.w_ic;

    float acc = 0.0f;
    for (int kh = 0; kh < p.kh; ++kh) {
        for (int kw = 0; kw < p.kw; ++kw) {
            for (int ic = 0; ic < p.icg; ++ic) {
                tconv_tap<Elem>(p, in, w, ic, n, oh, ow, kh, kw, acc);
            }
        }
    }

    const Elem* bias =
        p.bias != nullptr ? static_cast<const Elem*>(p.bias) + int64_t(g) * p.ocg : nullptr;
    Elem* dst = static_cast<Elem*>(p.output) + int64_t(zb) * p.out_batch + int64_t(oc) * p.out_c +
                int64_t(oh) * p.out_h + int64_t(ow) * p.out_w;
    tconv_store<Elem>(p, dst, acc, n, bias, oc);
}

// ============================================================
// Launch
// ============================================================

/// Pack the [IC][OC/G][KH][KW] filter into the HWIO order [KH][KW][IC/G][OC/G]
/// with the output channel innermost, so the f16/bf16 B fill copies one 16 B
/// vector of eight output channels through `cp.async` instead of a strided
/// scalar gather. One call per convolution; the workspace is stream-ordered.
template <class Elem>
__global__ void tconv_weight_pack_kernel(const Elem* __restrict__ src, Elem* __restrict__ dst,
                                         int64_t total, int kh, int kw, int icg, int ocg,
                                         int64_t s_ic, int64_t s_n, int64_t s_kh, int64_t s_kw)
{
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += int64_t(gridDim.x) * blockDim.x) {
        int64_t r = i;
        const int n = int(r % ocg);
        r /= ocg;
        const int ic = int(r % icg);
        r /= icg;
        const int wkw = int(r % kw);
        r /= kw;
        const int wkh = int(r % kh);
        r /= kh;
        const int g = int(r);
        dst[i] = src[int64_t(g) * icg * s_ic + int64_t(ic) * s_ic + int64_t(n) * s_n +
                     int64_t(wkh) * s_kh + int64_t(wkw) * s_kw];
    }
}

/// The dense-source pack as a 32x32 shared-memory transpose: each group's
/// source is a [IC/G·OC/G][taps] matrix, the packed order its transpose. The
/// scalar kernel above read one 2-byte weight per 32-byte sector on the big
/// k4x4 filters (a 4 MB weight cost ~160 us); this reads along taps and writes
/// along the packed row, both coalesced.
template <class Elem>
__global__ void tconv_weight_transpose_pack_kernel(const Elem* __restrict__ src,
                                                   Elem* __restrict__ dst, int R, int taps,
                                                   int64_t g_stride_src,
                                                   int64_t g_stride_dst)
{
    __shared__ Elem tile[32][33];
    const int tx = int(threadIdx.x);
    const int ty = int(threadIdx.y);
    const int col0 = int(blockIdx.x) * 32; // tap column
    const int row0 = int(blockIdx.y) * 32; // packed row r = ic*OC/G + n
    const int g = int(blockIdx.z);
    const Elem* const s = src + int64_t(g) * g_stride_src;
    for (int j = 0; j < 32; j += 8) {
        const int r = row0 + ty + j;
        const int c = col0 + tx;
        tile[ty + j][tx] = (r < R && c < taps) ? s[int64_t(r) * taps + c] : Elem(0);
    }
    __syncthreads();
    Elem* const d = dst + int64_t(g) * g_stride_dst;
    for (int j = 0; j < 32; j += 8) {
        const int tp = col0 + ty + j;
        const int r = row0 + tx;
        if (tp < taps && r < R) {
            d[int64_t(tp) * R + r] = tile[tx][ty + j];
        }
    }
}

template <class Elem>
void tconv_pack_weight(const ConvParams& p, Elem* dst, cudaStream_t stream)
{
    const int taps = p.kh * p.kw;
    const int R = p.icg * p.ocg;
    const bool dense_src =
        p.w_kw == 1 && p.w_kh == p.kw && p.w_n == taps &&
        p.w_ic == int64_t(p.ocg) * taps;
    if (dense_src && p.groups > 0 && p.groups <= 65535) {
        const dim3 block(32, 8);
        const dim3 grid(unsigned((taps + 31) / 32), unsigned((R + 31) / 32),
                        unsigned(p.groups));
        tconv_weight_transpose_pack_kernel<Elem><<<grid, block, 0, stream>>>(
            static_cast<const Elem*>(p.weight), dst, R, taps, int64_t(p.icg) * p.w_ic,
            int64_t(taps) * R);
        return;
    }
    const int64_t total = int64_t(p.groups) * taps * p.icg * p.ocg;
    const int threads = 256;
    const int64_t nb = (total + threads - 1) / threads;
    const int blocks = int(nb > 65535 ? 65535 : nb);
    tconv_weight_pack_kernel<Elem><<<blocks, threads, 0, stream>>>(
        static_cast<const Elem*>(p.weight), dst, total, p.kh, p.kw, p.icg, p.ocg, p.w_ic,
        p.w_n, p.w_kh, p.w_kw);
}

template <class Elem, bool Split>
void launch_tconv_gemm_h_as(const ConvParams& p, const TClassTable& tab, int m_max,
                            cudaStream_t stream)
{
    using S = ConvShapeH;
    constexpr int smem = S::kSmemBytes;
    auto kernel = tconv_gemm_h_kernel<Elem, Split>;
    (void)device_set_dyn_smem(kernel, static_cast<size_t>(smem));

    dim3 grid(ceil_div(m_max, S::BM), ceil_div(p.ocg, S::BN),
              p.batch * p.groups * p.classes * (Split ? p.k_splits : 1));
    kernel<<<grid, S::threads, smem, stream>>>(p, tab);
}

template <class Elem>
void launch_tconv_gemm_h(const ConvParams& p, const TClassTable& tab, int m_max,
                         cudaStream_t stream)
{
    if (p.k_splits > 1) {
        launch_tconv_gemm_h_as<Elem, true>(p, tab, m_max, stream);
    } else {
        launch_tconv_gemm_h_as<Elem, false>(p, tab, m_max, stream);
    }
}

inline void launch_tconv_gemm_f(const ConvParams& p, const TClassTable& tab, int m_max,
                                cudaStream_t stream)
{
    using S = ConvShapeF;
    constexpr int smem = S::panel_bytes(false, false);
    auto kernel = tconv_gemm_f_kernel;
    (void)device_set_dyn_smem(kernel, static_cast<size_t>(smem));

    dim3 grid(ceil_div(m_max, S::BM), ceil_div(p.ocg, S::BN), p.batch * p.groups * p.classes);
    kernel<<<grid, S::threads, smem, stream>>>(p, tab);
}

template <class Elem> void launch_tconv_plane(const ConvParams& p, cudaStream_t stream)
{
    constexpr int bx = 32, by = 8;
    const int ow_tiles = (p.ow + bx - 1) / bx;
    dim3 grid(unsigned(ow_tiles) * unsigned(p.batch) * unsigned(p.oc),
              unsigned((p.oh + by - 1) / by), 1);
    tconv_plane_kernel<Elem><<<grid, dim3(bx, by), 0, stream>>>(p, ow_tiles);
}

} // namespace


// ============================================================
// Quantized TransposeConv2D — the int8 tile on the class view
// ============================================================

struct TConvI8Aux {
    ConvI8Aux a;
    int classes = 1;
    int kt_max = 0;
    int w_nblk = 0;
    const int8_t* w_panel = nullptr;
    int use_fixed_w = 0;
    float fixed_ws[256];
    int32_t fixed_wzp[256];
};

template <int V> struct TConvVecOps;
template <> struct TConvVecOps<16> {
    using T = uint4;
    static __device__ __forceinline__ T splat(uint8_t b) {
        const uint32_t w = uint32_t(b) * 0x01010101u;
        return uint4{w, w, w, w};
    }
    static __device__ __forceinline__ T zero() { return uint4{0, 0, 0, 0}; }
    static __device__ __forceinline__ T load(const void* p) {
        return *reinterpret_cast<const uint4*>(p);
    }
    static __device__ __forceinline__ void store(void* p, T v) {
        *reinterpret_cast<uint4*>(p) = v;
    }
    static __device__ __forceinline__ int32_t sum_word(uint32_t w, bool u8) {
        return u8 ? (__dp4a(int(w ^ 0x80808080u), 0x01010101, 0) + 512)
                  : __dp4a(int(w), 0x01010101, 0);
    }
    static __device__ __forceinline__ int32_t sum(T v, bool u8) {
        return sum_word(v.x, u8) + sum_word(v.y, u8) + sum_word(v.z, u8) +
               sum_word(v.w, u8);
    }
};
template <> struct TConvVecOps<8> {
    using T = uint2;
    static __device__ __forceinline__ T splat(uint8_t b) {
        const uint32_t w = uint32_t(b) * 0x01010101u;
        return uint2{w, w};
    }
    static __device__ __forceinline__ T zero() { return uint2{0, 0}; }
    static __device__ __forceinline__ T load(const void* p) {
        return *reinterpret_cast<const uint2*>(p);
    }
    static __device__ __forceinline__ void store(void* p, T v) {
        *reinterpret_cast<uint2*>(p) = v;
    }
    static __device__ __forceinline__ int32_t sum_word(uint32_t w, bool u8) {
        return u8 ? (__dp4a(int(w ^ 0x80808080u), 0x01010101, 0) + 512)
                  : __dp4a(int(w), 0x01010101, 0);
    }
    static __device__ __forceinline__ int32_t sum(T v, bool u8) {
        return sum_word(v.x, u8) + sum_word(v.y, u8);
    }
};
template <> struct TConvVecOps<4> {
    using T = uint32_t;
    static __device__ __forceinline__ T splat(uint8_t b) {
        return uint32_t(b) * 0x01010101u;
    }
    static __device__ __forceinline__ T zero() { return 0u; }
    static __device__ __forceinline__ T load(const void* p) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    static __device__ __forceinline__ void store(void* p, T v) {
        *reinterpret_cast<uint32_t*>(p) = v;
    }
    static __device__ __forceinline__ int32_t sum(T v, bool u8) {
        return u8 ? (__dp4a(int(v ^ 0x80808080u), 0x01010101, 0) + 512)
                  : __dp4a(int(v), 0x01010101, 0);
    }
};
template <> struct TConvVecOps<1> {
    using T = uint8_t;
    static __device__ __forceinline__ T splat(uint8_t b) { return b; }
    static __device__ __forceinline__ T zero() { return 0u; }
    static __device__ __forceinline__ T load(const void* p) {
        return *reinterpret_cast<const uint8_t*>(p);
    }
    static __device__ __forceinline__ void store(void* p, T v) {
        *reinterpret_cast<uint8_t*>(p) = v;
    }
    static __device__ __forceinline__ int32_t sum(T v, bool u8) {
        return u8 ? int32_t(v) : int32_t(int8_t(v));
    }
};

__global__ void tconv_i8_pack_kernel(const ConvParams pin, const int8_t* __restrict__ W,
                                     int8_t* __restrict__ panels, int32_t* __restrict__ rb,
                                     int kt_max, int nblk, int panel_blocks) {
    constexpr int BN = 64, BK = 64, LD = 80, KV = 16, VC = BK / KV;
    const int64_t panel = int64_t(BN) * LD;
    const int64_t chunks = int64_t(pin.batch == 0 ? 0 : 0); // silence unused warning
    (void)chunks;
    const int64_t total_chunks =
        int64_t(pin.groups) * pin.classes * kt_max * nblk * BN * VC;
    if (int(blockIdx.x) >= panel_blocks) {
        const int warps_per_block = int(blockDim.x) / 32;
        const int64_t total_warps = int64_t(pin.groups) * pin.classes * pin.ocg;
        const int warp = (int(blockIdx.x) - panel_blocks) * warps_per_block +
                         int(threadIdx.x) / 32;
        if (warp >= total_warps) {
            return;
        }
        int64_t r = warp;
        const int n = int(r % pin.ocg);
        r /= pin.ocg;
        const int cls = int(r % pin.classes);
        const int g = int(r / pin.classes);
        const TClass tc = tconv_class(pin, cls);
        const int Kcls = pin.icg * tc.q.kh * tc.q.kw;
        const int8_t* const Wg =
            W + int64_t(g) * pin.icg * pin.w_ic + tc.w_off + int64_t(n) * pin.w_n;
        const int lane = int(threadIdx.x) & 31;
        int32_t sum = 0;
        for (int k = lane; k < Kcls; k += 32) {
            const int tap = k / pin.icg;
            const int ic = k - tap * pin.icg;
            const int kh = tap / tc.q.kw;
            const int kw = tap - kh * tc.q.kw;
            sum += int32_t(Wg[int64_t(ic) * pin.w_ic + int64_t(kh) * tc.q.w_kh +
                              int64_t(kw) * tc.q.w_kw]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            rb[(int64_t(g) * pin.classes + cls) * pin.ocg + n] = sum;
        }
        return;
    }
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total_chunks;
         i += int64_t(panel_blocks) * blockDim.x) {
        int64_t r = i;
        const int c = int(r % VC);
        r /= VC;
        const int row = int(r % BN);
        r /= BN;
        const int nb = int(r % nblk);
        r /= nblk;
        const int kti = int(r % kt_max);
        r /= kt_max;
        const int cls = int(r % pin.classes);
        const int g = int(r / pin.classes);
        const TClass tc = tconv_class(pin, cls);
        if (tc.empty) {
            continue;
        }
        const int Kcls = pin.icg * tc.q.kh * tc.q.kw;
        const int kt_cls = (Kcls + BK - 1) / BK;
        if (kti >= kt_cls) {
            continue;
        }
        const int n = nb * BN + row;
        int8_t* const dst =
            panels + ((int64_t(g) * pin.classes + cls) * kt_max + kti) * nblk * panel +
            int64_t(nb) * panel + row * LD + c * KV;
        if (n >= pin.ocg) {
            *reinterpret_cast<uint4*>(dst) = uint4{};
            continue;
        }
        const int8_t* const row_w =
            W + int64_t(g) * pin.icg * pin.w_ic + tc.w_off + int64_t(n) * pin.w_n;
        int k = kti * BK + c * KV;
        int tap = k / pin.icg;
        int ic = k - tap * pin.icg;
        int kh = tap / tc.q.kw;
        int kw = tap - kh * tc.q.kw;
        int64_t off = int64_t(ic) * pin.w_ic + int64_t(kh) * tc.q.w_kh +
                      int64_t(kw) * tc.q.w_kw;
        uint8_t bytes[KV];
#pragma unroll
        for (int j = 0; j < KV; ++j) {
            bytes[j] = static_cast<uint8_t>((k < Kcls) ? row_w[off] : int8_t(0));
            ++k;
            off += pin.w_ic;
            if (++ic == pin.icg) {
                ic = 0;
                off -= int64_t(pin.icg) * pin.w_ic;
                ++kw;
                off += tc.q.w_kw;
                if (kw == tc.q.kw) {
                    kw = 0;
                    off -= int64_t(tc.q.kw) * tc.q.w_kw;
                    ++kh;
                    off += tc.q.w_kh;
                }
            }
        }
        uint4 v;
        uint8_t* vb = reinterpret_cast<uint8_t*>(&v);
#pragma unroll
        for (int j = 0; j < KV; ++j) {
            vb[j] = bytes[j];
        }
        *reinterpret_cast<uint4*>(dst) = v;
    }
}

template <class S, class AElem, int KVec>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void tconv_gemm_i8_kernel(const ConvParams pin, const TConvI8Aux tax) {
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;
    constexpr int LD = S::LD;
    using VO = TConvVecOps<KVec>;
    using V = typename VO::T;
    constexpr bool kU8 = std::is_same_v<AElem, uint8_t>;
    constexpr int vecs_per_row = BK / KVec;
    constexpr int passes = (BM * vecs_per_row) / S::threads;
    static_assert(passes >= 1 && (BM * vecs_per_row) % S::threads == 0, "bad A fill");

    const int cls = int(blockIdx.z) % pin.classes;
    const int zg = int(blockIdx.z) / pin.classes;
    const TClass tc = tconv_class(pin, cls);
    if (tc.empty) {
        return;
    }
    const ConvParams p = tc.q;
    const int M = p.oh * p.ow;
    const int N = p.ocg;
    const int K = p.icg * p.kh * p.kw;
    const int m0 = int(blockIdx.x) * BM;
    if (m0 >= M) {
        return;
    }
    const int n0 = int(blockIdx.y) * BN;
    const int zb = zg / p.groups;
    const int g = zg - zb * p.groups;
    const int gi = g * p.ocg;
    const ConvI8Aux& ax = tax.a;

    extern __shared__ __align__(16) unsigned char smem[];
    int8_t* const sAbase = reinterpret_cast<int8_t*>(smem);
    int8_t* const sBbase = sAbase + ST * S::kABytes;
    __shared__ int32_t s_ra[BM];
    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;
    if (tid < BM) {
        s_ra[tid] = 0;
    }
    __syncthreads();

    const AElem* const in =
        static_cast<const AElem*>(p.input) + zb * p.in_batch + int64_t(g) * p.icg * p.in_c;
    const int k_tiles = K > 0 ? (K + BK - 1) / BK : 0;
    int32_t ra_acc[passes];
#pragma unroll
    for (int ps = 0; ps < passes; ++ps) {
        ra_acc[ps] = 0;
    }

    auto fill = [&](int kt, int stage) {
        if (kt >= k_tiles) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        int8_t* const sA = sAbase + stage * S::kABytes;
        int8_t* const sB = sBbase + stage * S::kBBytes;
        {
            constexpr int chunks_per_row = BK / 16;
            const int row = tid / chunks_per_row;
            const int cc = (tid % chunks_per_row) * 16;
            const int8_t* const panel =
                tax.w_panel +
                ((int64_t(g) * tax.classes + cls) * tax.kt_max + kt) * tax.w_nblk *
                    (int64_t(BN) * LD) +
                (int64_t(blockIdx.y) * (int64_t(BN) * LD)) + row * LD + cc;
            cp_async_ca_16B(sB + row * LD + cc, panel);
        }
#pragma unroll
        for (int ps = 0; ps < passes; ++ps) {
            const int slot = tid + ps * S::threads;
            const int row = slot / vecs_per_row;
            const int cv = slot - row * vecs_per_row;
            const int col0 = cv * KVec;
            const int k = k0 + col0;
            const int pixel = m0 + row;
            if (pixel >= M || k >= K) {
                VO::store(sA + row * LD + col0, VO::zero());
                continue;
            }
            const int th = pixel / p.ow;
            const int tw = pixel - th * p.ow;
            const int tap = k / p.icg;
            const int ic = k - tap * p.icg;
            const int kh = tap / p.kw;
            const int kw = tap - kh * p.kw;
            const int ih = th - p.ph + kh * p.dh;
            const int iw = tw - p.pw + kw * p.dw;
            const bool valid = unsigned(ih) < unsigned(p.ih) &&
                               unsigned(iw) < unsigned(p.iw);
            if (valid) {
                const int64_t off = int64_t(ih) * p.in_h + int64_t(iw) * p.in_w +
                                    int64_t(ic) * p.in_c;
                const V v = VO::load(in + off);
                VO::store(sA + row * LD + col0, v);
                ra_acc[ps] += VO::sum(v, kU8);
            } else {
                const uint8_t rep = static_cast<uint8_t>(static_cast<AElem>(ax.zp_x));
                VO::store(sA + row * LD + col0, VO::splat(rep));
                ra_acc[ps] += ax.zp_x * KVec;
            }
        }
        cp_async_commit_group();
    };

    int32_t acc[S::MA][S::NA][4];
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[i][j][t] = 0;
            }
        }
    }
    if (k_tiles > 0) {
#pragma unroll
        for (int t = 0; t < ST - 1; ++t) {
            fill(t, t % ST);
        }
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int stage = kt % ST;
            cp_async_wait_group<ST - 2>();
            __syncthreads();
            fill(kt + ST - 1, (kt + ST - 1) % ST);
            i8_gemm_tile<S, AElem>(sAbase + stage * S::kABytes, sBbase + stage * S::kBBytes,
                                   warp_m, warp_n, lane, acc);
        }
    }
#pragma unroll
    for (int ps = 0; ps < passes; ++ps) {
        if (ra_acc[ps] != 0) {
            const int slot = tid + ps * S::threads;
            const int row = slot / vecs_per_row;
            atomicAdd(&s_ra[row], ra_acc[ps]);
        }
    }
    __syncthreads();

    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    const int64_t esz = ax.out_kind == 0 ? 4 : (ax.out_kind == 1 ? 2 : 1);
    const int64_t out_base =
        int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c + tc.out_off;
    const int32_t* const rb_base = ax.r_b + (int64_t(g) * tax.classes + cls) * N;
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int gm = m0 + warp_m * S::WM + i * 16 + cm;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int m = gm + rr * 8;
            if (m >= M) {
                continue;
            }
            const int oh = m / p.ow;
            const int ow = m - oh * p.ow;
            const int32_t ra_row = s_ra[m - m0];
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int n = gn + cc;
                    if (n >= N) {
                        continue;
                    }
                    const int64_t oc = int64_t(gi) + n;
                    const float sw = tax.use_fixed_w ? tax.fixed_ws[oc]
                                                     : conv_i8_w_scale(ax, oc);
                    const int32_t zw = tax.use_fixed_w ? tax.fixed_wzp[oc]
                                                       : conv_i8_w_zp(ax, oc);
                    const int32_t v = acc[i][j][rr * 2 + cc] - ax.zp_x * rb_base[n] -
                                      (ra_row - K * ax.zp_x) * zw;
                    const int64_t obase = out_base + int64_t(oh) * p.out_h +
                                          int64_t(ow) * p.out_w + int64_t(n) * p.out_c;
                    auto store = [&](auto val) {
                        using T = decltype(val);
                        char* const dp = static_cast<char*>(p.output) + obase * esz;
                        if constexpr (std::is_same_v<T, int32_t>) {
                            if (ax.out_kind == 2) {
                                *reinterpret_cast<int8_t*>(dp) = int8_t(val);
                            } else {
                                *reinterpret_cast<uint8_t*>(dp) = uint8_t(val);
                            }
                        } else {
                            if (ax.out_kind == 1) {
                                *reinterpret_cast<__half*>(dp) = __float2half(val);
                            } else {
                                *reinterpret_cast<float*>(dp) = val;
                            }
                        }
                    };
                    conv_i8_finish(p, ax, v, sw, p.bias, oc, p.bias != nullptr, store);
                }
            }
        }
    }
}

template <class S, class AElem, int KVec>
Status launch_tconv_i8(const ConvParams& p, const TConvI8Aux& tax, dim3 grid,
                       cudaStream_t stream) {
    const size_t smem = S::kSmemBytes;
    (void)device_set_dyn_smem(
        reinterpret_cast<const void*>(&tconv_gemm_i8_kernel<S, AElem, KVec>), smem);
    tconv_gemm_i8_kernel<S, AElem, KVec><<<grid, S::threads, smem, stream>>>(p, tax);
    return cuda_launch_status();
}

namespace {

Status transpose_conv2d_i8_cuda_impl(const TransposeConv2DAttributes& attrs, TensorView& output,
                                     std::span<const TensorView> inputs,
                                     const ComputeContext& ctx) {
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;
    const DataType adt = act.data_type();
    const DataType odt = output.data_type();
    const bool fp_act = adt == DataType::f32 || adt == DataType::f16;
    const bool int_out = odt == DataType::s8 || odt == DataType::u8;
    if (wgt.data_type() != DataType::s8 || wgt.rank() != 4) {
        return Status::unsupported;
    }
    if (!fp_act && adt != DataType::s8 && adt != DataType::u8) {
        return Status::unsupported;
    }
    if (!int_out && odt != DataType::f32 && odt != DataType::f16) {
        return Status::unsupported;
    }
    if (!int_out && fp_act && odt != adt) {
        return Status::unsupported;
    }
    if (attrs.add_to) {
        return Status::unsupported;
    }
    if (bias != nullptr) {
        const DataType bdt = bias->data_type();
        if (bdt != (int_out ? DataType::s32 : odt)) {
            return Status::unsupported;
        }
    }
    if (!is_channel_last(act.layout()) || !is_channel_last(output.layout())) {
        return Status::unsupported;
    }
    const QuantParams& qa = act.quant_params();
    const float sc_x = qa.scale_data != nullptr ? qa.scale_data[0] : qa.scale;
    const int32_t zp_x = qa.zero_point_data != nullptr ? qa.zero_point_data[0] : qa.zero_point;
    if (fp_act) {
        if (!(qa.is_active() &&
              (qa.granularity == QuantGranularity::PerTensor ||
               qa.granularity == QuantGranularity::PerToken))) {
            return Status::invalid_argument;
        }
        if (!(sc_x > 0.0f)) {
            return Status::invalid_argument;
        }
        if (attrs.act_quant_dtype != DataType::s8 && attrs.act_quant_dtype != DataType::u8) {
            return Status::unsupported;
        }
    }
    if (output.numel() == 0) {
        return Status::ok;
    }

    const int N = int(act.shape(0));
    const int IH = int(act.shape(1));
    const int IW = int(act.shape(2));
    const int IC = int(act.shape(3));
    const int OH = int(output.shape(1));
    const int OW = int(output.shape(2));
    const int OC = int(output.shape(3));
    const int G = int(attrs.groups);
    const int icg = IC / G;
    const int ocg = OC / G;

    if (icg == 1 && ocg == 1) {
        DepthwiseTransposeConv2DAttributes dw;
        dw.kernel_size = attrs.kernel_size;
        dw.stride = attrs.stride;
        dw.dilation = attrs.dilation;
        dw.padding = attrs.padding;
        dw.output_padding = attrs.output_padding;
        dw.epilogue = attrs.epilogue;
        dw.add_to = attrs.add_to;
        dw.residual_pre_activation = attrs.residual_pre_activation;
        dw.output_dtype = attrs.output_dtype;
        dw.act_quant_dtype = attrs.act_quant_dtype;
        return depthwise_transpose_conv_i8_cuda(dw, output, inputs, ctx);
    }

    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    DeviceWorkspace act_ws, arr_ws;
    void* a_dev = const_cast<void*>(act.ptr<void>());
    int in_c = int(act.stride_elems(3));
    int64_t in_batch = act.stride_elems(0);
    int64_t in_h = act.stride_elems(1);
    int64_t in_w = act.stride_elems(2);
    const DataType plane_dt = fp_act ? attrs.act_quant_dtype : adt;
    const bool a_u8 = plane_dt == DataType::u8;
    if (fp_act) {
        const int64_t bytes = act.numel();
        act_ws = workspace_alloc(bytes, stream);
        if (act_ws.ptr == nullptr) {
            return Status::out_of_memory;
        }
        const Status qst = conv_i8_quant_plane(act, plane_dt, sc_x, zp_x, act_ws.ptr, bytes, stream);
        if (!is_ok(qst)) {
            workspace_free(act_ws, stream);
            return qst;
        }
        a_dev = act_ws.ptr;
        in_batch = int64_t(IH) * IW * IC;
        in_h = int64_t(IW) * IC;
        in_w = IC;
        in_c = 1;
    }

    const QuantParams& qw = wgt.quant_params();
    const int classes = int(attrs.stride[0] * attrs.stride[1]);
    const int64_t rb_count = int64_t(G) * classes * ocg;
    const int w_nblk = (ocg + 63) / 64;
    auto gcd_i = [](int a, int b) {
        while (b != 0) { const int t = a % b; a = b; b = t; }
        return a;
    };
    auto class_k = [&](int cls) {
        const int sh = int(attrs.stride[0]), sw = int(attrs.stride[1]);
        const int dh = int(attrs.dilation[0]), dw = int(attrs.dilation[1]);
        const int kh = int(attrs.kernel_size[0]), kw = int(attrs.kernel_size[1]);
        const int ch = cls / sw, cw = cls - ch * sw;
        const int gh = gcd_i(dh, sh), gw = gcd_i(dw, sw);
        int k0h = -1, k0w = -1;
        if (ch % gh == 0) {
            for (int k = 0; k < sh; ++k) {
                if ((k * dh) % sh == ch) { k0h = k; break; }
            }
        }
        if (cw % gw == 0) {
            for (int k = 0; k < sw; ++k) {
                if ((k * dw) % sw == cw) { k0w = k; break; }
            }
        }
        const int steph = sh / gh, stepw = sw / gw;
        const int jch = k0h >= 0 && k0h < kh ? (kh - k0h + steph - 1) / steph : 0;
        const int jcw = k0w >= 0 && k0w < kw ? (kw - k0w + stepw - 1) / stepw : 0;
        return icg * jch * jcw;
    };
    int kt_max = 0;
    for (int cls = 0; cls < classes; ++cls) {
        const int kc = class_k(cls);
        const int kt = (kc + 63) / 64;
        if (kt > kt_max) { kt_max = kt; }
    }
    const int64_t pack_bytes = int64_t(G) * classes * kt_max * w_nblk * 64 * 80;
    const int64_t w_bytes = int64_t(OC) * 4;
    TConvI8Aux tax{};
    const bool fixed_w = OC <= 256;
    long long sc_off = -1, zp_off = -1;
    int64_t rb_off = 0;
    if (fixed_w) {
        for (int64_t i = 0; i < OC; ++i) {
            tax.fixed_ws[i] = qw.scale_data != nullptr ? qw.scale_data[i] : qw.scale;
            tax.fixed_wzp[i] =
                qw.zero_point_data != nullptr ? qw.zero_point_data[i] : qw.zero_point;
        }
        tax.use_fixed_w = 1;
    } else {
        sc_off = 0;
        zp_off = qw.scale_data != nullptr ? (w_bytes + 15) / 16 * 16 : 0;
        rb_off = zp_off +
                 (qw.zero_point_data != nullptr ? (w_bytes + 15) / 16 * 16 : 0);
    }
    if (fixed_w) { rb_off = 0; }
    const int64_t pack_off = (rb_off + rb_count * 4 + 15) / 16 * 16;
    const int64_t arr_bytes = pack_off + pack_bytes;
    arr_ws = workspace_alloc(arr_bytes, stream);
    if (arr_ws.ptr == nullptr) {
        workspace_free(act_ws, stream);
        return Status::out_of_memory;
    }
    char* const ap = static_cast<char*>(arr_ws.ptr);
    const float* d_sc = nullptr;
    const int32_t* d_zp = nullptr;
    if (!fixed_w) {
        if (qw.scale_data != nullptr) {
            cudaMemcpyAsync(ap + sc_off, qw.scale_data, size_t(w_bytes), cudaMemcpyHostToDevice,
                            stream);
            d_sc = reinterpret_cast<const float*>(ap + sc_off);
        }
        if (qw.zero_point_data != nullptr) {
            cudaMemcpyAsync(ap + zp_off, qw.zero_point_data, size_t(w_bytes),
                            cudaMemcpyHostToDevice, stream);
            d_zp = reinterpret_cast<const int32_t*>(ap + zp_off);
        }
    }
    int32_t* const d_rb = reinterpret_cast<int32_t*>(ap + rb_off);
    int8_t* const d_panels = reinterpret_cast<int8_t*>(ap + pack_off);

    ConvParams p{};
    p.batch = N;
    p.ic = IC; p.ih = IH; p.iw = IW;
    p.oc = OC; p.oh = OH; p.ow = OW;
    p.groups = G; p.icg = icg; p.ocg = ocg;
    p.kh = int(attrs.kernel_size[0]);
    p.kw = int(attrs.kernel_size[1]);
    p.sh = int(attrs.stride[0]);
    p.sw = int(attrs.stride[1]);
    p.dh = int(attrs.dilation[0]);
    p.dw = int(attrs.dilation[1]);
    p.ph = int(attrs.padding[0]);
    p.pw = int(attrs.padding[1]);
    p.in_batch = in_batch;
    p.in_c = in_c; p.in_h = in_h; p.in_w = in_w;
    p.out_batch = output.stride_elems(0);
    p.out_c = output.stride_elems(3);
    p.out_h = output.stride_elems(1);
    p.out_w = output.stride_elems(2);
    p.w_ic = wgt.stride_elems(0);
    p.w_n = wgt.stride_elems(1);
    p.w_kh = wgt.stride_elems(2);
    p.w_kw = wgt.stride_elems(3);
    p.input = a_dev;
    p.weight = wgt.ptr<void>();
    p.output = output.ptr<void>();
    p.bias = bias != nullptr ? bias->ptr<void>() : nullptr;
    p.epilogue = attrs.epilogue.type;
    p.ep_alpha = attrs.epilogue.alpha;
    p.ep_beta = attrs.epilogue.beta;
    p.min_clip = attrs.epilogue.min_clip;
    p.max_clip = attrs.epilogue.max_clip;
    p.qdq = make_qdq_stage(attrs.epilogue);
    p.add_to = false;
    p.pre_act = false;
    p.ep_quant = EpilogueQuantType::None;
    p.classes = classes;
    DeviceScratch quant_sc, quant_zp;
    const Status qst = stage_epi_quant(attrs.epilogue, p, stream, quant_sc, quant_zp);
    if (!is_ok(qst)) {
        workspace_free(arr_ws, stream);
        workspace_free(act_ws, stream);
        return qst;
    }

    // Pack the per-class weight panels and reduce R_b in one launch.
    {
        const int64_t chunks = int64_t(G) * classes * kt_max * w_nblk * 64 * 4;
        unsigned panel_blocks = unsigned((chunks + 255) / 256);
        if (panel_blocks > 65535) { panel_blocks = 65535; }
        if (panel_blocks == 0) { panel_blocks = 1; }
        const int64_t rb_warps = int64_t(G) * classes * ocg;
        const unsigned rb_blocks = unsigned((rb_warps + 7) / 8);
        tconv_i8_pack_kernel<<<panel_blocks + rb_blocks, 256, 0, stream>>>(
            p, static_cast<const int8_t*>(wgt.ptr<void>()), d_panels, d_rb, kt_max,
            w_nblk, int(panel_blocks));
    }

    ConvI8Aux& ax = tax.a;
    tax.classes = classes;
    tax.kt_max = kt_max;
    tax.w_nblk = w_nblk;
    tax.w_panel = d_panels;
    if (int_out) {
        const QuantParams& qc = output.quant_params();
        ax.out_scale = qc.scale_data != nullptr ? qc.scale_data[0] : qc.scale;
        ax.out_zp = qc.zero_point_data != nullptr ? qc.zero_point_data[0] : qc.zero_point;
    }
    ax.out_kind = odt == DataType::f32 ? 0 : odt == DataType::f16 ? 1 : odt == DataType::s8 ? 2 : 3;
    ax.w_scale = d_sc;
    ax.w_zp = d_zp;
    ax.w_scale_scalar = qw.scale;
    ax.w_zp_scalar = qw.zero_point;
    ax.sc_x = sc_x;
    ax.zp_x = zp_x;
    ax.r_b = d_rb;

    using S = ConvShapeI8;
    const int m_max = int((int64_t(OH) + p.sh - 1) / p.sh) *
                      int((int64_t(OW) + p.sw - 1) / p.sw);
    const dim3 grid(static_cast<unsigned>((m_max + S::BM - 1) / S::BM),
                    static_cast<unsigned>((ocg + S::BN - 1) / S::BN),
                    static_cast<unsigned>(N * G * classes));
    if (grid.z > 65535 || m_max > 0x7fffffff) {
        workspace_free(arr_ws, stream);
        workspace_free(act_ws, stream);
        return Status::unsupported;
    }
    int kv = 1;
    {
        auto ok = [&](int v) {
            if (v > 1) {
                if (icg % v != 0 || in_c != 1) { return false; }
                if ((reinterpret_cast<uintptr_t>(a_dev) % unsigned(v)) != 0) { return false; }
                if ((in_batch % v) != 0 || (in_h % v) != 0 || (in_w % v) != 0) {
                    return false;
                }
            }
            return true;
        };
        if (ok(16)) { kv = 16; }
        else if (ok(8)) { kv = 8; }
        else if (ok(4)) { kv = 4; }
    }
    Status st;
    if (a_u8) {
        switch (kv) {
        case 16: st = launch_tconv_i8<S, uint8_t, 16>(p, tax, grid, stream); break;
        case 8: st = launch_tconv_i8<S, uint8_t, 8>(p, tax, grid, stream); break;
        case 4: st = launch_tconv_i8<S, uint8_t, 4>(p, tax, grid, stream); break;
        default: st = launch_tconv_i8<S, uint8_t, 1>(p, tax, grid, stream); break;
        }
    } else {
        switch (kv) {
        case 16: st = launch_tconv_i8<S, int8_t, 16>(p, tax, grid, stream); break;
        case 8: st = launch_tconv_i8<S, int8_t, 8>(p, tax, grid, stream); break;
        case 4: st = launch_tconv_i8<S, int8_t, 4>(p, tax, grid, stream); break;
        default: st = launch_tconv_i8<S, int8_t, 1>(p, tax, grid, stream); break;
        }
    }
    workspace_free(arr_ws, stream);
    workspace_free(act_ws, stream);
    return st;
}

} // anonymous namespace

Status transpose_conv2d_cuda(const TransposeConv2DAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;

    if (is_quantized_transpose_conv2d(wgt.data_type())) {
        return transpose_conv2d_i8_cuda_impl(attrs, output, inputs, ctx);
    }
    const DataType dt = act.data_type();
    if ((dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) ||
        wgt.data_type() != dt || output.data_type() != dt) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }
    if (wgt.rank() != 4) {
        return Status::unsupported;
    }
    ConvParams p;
    conv_fill_geometry(p, attrs, act, wgt, output, bias, 0, /*hwio_weight=*/false);

    // The weight is [IC][OC/G][KH][KW].
    p.w_ic = wgt.stride_elems(0);
    p.w_n = wgt.stride_elems(1);
    p.w_kh = wgt.stride_elems(2);
    p.w_kw = wgt.stride_elems(3);

    // The 16 B A-fill needs whole channels of one tap on a dense
    // channel axis: in_c == 1 puts consecutive channels next to each other, IC/G a
    // multiple of the vector makes a k-group never straddle a tap, and the
    // channel stride is what has to be 16 B aligned.
    const int64_t esz = static_cast<int64_t>(data_type_size(dt));
    const int kGroup = esz == 2 ? 8 : 4;
    p.fill_vec = p.in_c == 1 && p.icg % kGroup == 0 && (p.in_w * esz) % 16 == 0 &&
                 (reinterpret_cast<uintptr_t>(p.input) % 16 == 0);

    p.classes = p.sh * p.sw;
    // Launch gates, in the order the dispatch below reads them: M per class is
    // at most ceil(OH/SH)·ceil(OW/SW), blockIdx.z is 16-bit, and the fills form
    // 32-bit offsets inside one activation plane.
    const int m_max =
        int((int64_t(p.oh) + p.sh - 1) / p.sh) * int((int64_t(p.ow) + p.sw - 1) / p.sw);
    const int64_t zg = int64_t(p.batch) * p.groups * p.classes;
    const bool gemm = p.ocg >= 16 && p.classes <= 16 && zg <= 65535 && m_max <= 65535 &&
                      act.numel() <= (int64_t(1) << 30);
    // A depthwise geometry — one channel on both sides of a group — has no
    // channel axis to tile, so it takes the class-view correlation kernels of
    // depthwise_transpose_conv.cu instead of anything here.
    const int th_max = (p.oh + p.sh - 1) / p.sh;
    const int tw_max = (p.ow + p.sw - 1) / p.sw;
    const bool plane_ok = int64_t(((p.ow + 31) / 32)) * p.batch * p.oc < (int64_t(1) << 31);

    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    DeviceScratch quant_sc, quant_zp;
    const Status qst = stage_epi_quant(attrs.epilogue, p, stream, quant_sc, quant_zp);
    if (!is_ok(qst)) {
        return qst;
    }
    detail::GemmWorkspace wpack;
    detail::GemmWorkspace sk_ws;
    const int64_t zg_bg = int64_t(p.batch) * p.groups;
    if (gemm && esz == 2) {
        // Split-K for a starved grid: the class's M is small enough that the
        // plane leaves most SMs idle, so cut the reduction into the largest
        // count that still fills the resident blocks once. Only a dense NHWC
        // output qualifies (the reduce pass indexes by the base pixel).
        const bool dense_out =
            p.out_c == 1 && p.out_w == p.oc && p.out_h == int64_t(p.ow) * p.oc;
        const TClassTable tab0 = tconv_class_table(p);
        if (dense_out && tab0.valid) {
            int min_kt = 0;
            for (int cls = 0; cls < p.classes; ++cls) {
                const TClassGeom& cg = tab0.g[cls];
                if (cg.empty) {
                    continue;
                }
                const int kt = (p.icg * cg.kh * cg.kw + int(ConvShapeH::BK) - 1) /
                               int(ConvShapeH::BK);
                if (kt > 0 && (min_kt == 0 || kt < min_kt)) {
                    min_kt = kt;
                }
            }
            // Only a deep reduction pays for the cut: the split adds a f32
            // plane write/read and a launch, which a 5-18 k-tile layer cannot
            // buy back (measured 0.80-0.97x on those), while the 32-tile 512
            // channel upsamplers gain 1.3x.
            if (min_kt >= 24) {
                const int64_t gx = ceil_div(m_max, ConvShapeH::BM);
                const int64_t gy = ceil_div(int64_t(p.ocg), int64_t(ConvShapeH::BN));
                const int64_t blocks = gx * gy * zg;
                const int capacity = detail::device_sm_count() * ConvShapeH::MinBlocks;
                int splits = blocks > 0 ? int(capacity / blocks) : 1;
                if (splits > min_kt / 2) {
                    splits = min_kt / 2;
                }
                if (splits > detail::kSplitKMaxSplits) {
                    splits = detail::kSplitKMaxSplits;
                }
                const int64_t plane = int64_t(p.oh) * p.ow * p.ocg;
                const int64_t bytes_per_split = zg_bg * plane * int64_t(sizeof(float));
                while (splits > 1 && (int64_t(zg) * splits > 65535 ||
                                      bytes_per_split * splits > detail::kSplitKMaxBytes)) {
                    splits /= 2;
                }
                if (splits > 1) {
                    if (conv_splitk_log()) {
                        std::fprintf(stderr,
                                     "tconv splitk: m_max=%d ocg=%d classes=%d Kmin_tiles=%d "
                                     "blocks=%lld cap=%d -> %d split(s)\n",
                                     m_max, p.ocg, p.classes, min_kt, (long long)blocks,
                                     capacity, splits);
                    }
                    sk_ws = detail::gemm_workspace_alloc(bytes_per_split * splits, stream);
                    if (sk_ws.ptr != nullptr) {
                        p.k_splits = splits;
                        p.partial = static_cast<float*>(sk_ws.ptr);
                    }
                }
            }
        }
    }
    if (gemm && esz == 2) {
        const int64_t total = int64_t(p.groups) * p.kh * p.kw * p.icg * p.ocg;
        wpack = detail::gemm_workspace_alloc(total * esz, stream);
        if (wpack.ptr != nullptr) {
            if (dt == DataType::f16) {
                tconv_pack_weight<__half>(p, static_cast<__half*>(wpack.ptr), stream);
            } else {
                tconv_pack_weight<__nv_bfloat16>(p, static_cast<__nv_bfloat16*>(wpack.ptr),
                                                 stream);
            }
            p.weight = wpack.ptr;
            p.w_ic = p.ocg;
            p.w_n = 1;
            p.w_kw = int64_t(p.icg) * p.ocg;
            p.w_kh = int64_t(p.kw) * p.icg * p.ocg;
            p.w_group = int64_t(p.kh) * p.kw * p.icg * p.ocg;
            p.weight_vec = (p.ocg % 8 == 0);
            p.w_k_dense = false;
        }
    }
    Status st = Status::ok;
    if (gemm) {
        const TClassTable tab = tconv_class_table(p);
        if (dt == DataType::bf16) {
            launch_tconv_gemm_h<__nv_bfloat16>(p, tab, m_max, stream);
        } else if (esz == 2) {
            launch_tconv_gemm_h<__half>(p, tab, m_max, stream);
        } else {
            launch_tconv_gemm_f(p, tab, m_max, stream);
        }
        if (p.k_splits > 1) {
            const int64_t plane = int64_t(p.oh) * p.ow * p.ocg;
            const int64_t total = zg_bg * plane;
            const int threads = 256;
            const unsigned rb = unsigned((total + threads - 1) / threads);
            if (dt == DataType::bf16) {
                tconv_splitk_reduce_kernel<__nv_bfloat16><<<rb, threads, 0, stream>>>(p);
            } else if (esz == 2) {
                tconv_splitk_reduce_kernel<__half><<<rb, threads, 0, stream>>>(p);
            }
        }
    } else if (tconv::transpose_conv2d_depthwise_cuda(p, th_max, tw_max, dt, stream)) {
        // launched by the depthwise route
    } else if (plane_ok) {
        if (dt == DataType::bf16) {
            launch_tconv_plane<__nv_bfloat16>(p, stream);
        } else if (esz == 2) {
            launch_tconv_plane<__half>(p, stream);
        } else {
            launch_tconv_plane<float>(p, stream);
        }
    } else {
        st = Status::unsupported;
    }
    if (wpack.ptr != nullptr) {
        detail::gemm_workspace_free(wpack, stream);
    }
    if (sk_ws.ptr != nullptr) {
        detail::gemm_workspace_free(sk_ws, stream);
    }
    if (!is_ok(st)) {
        return st;
    }
    return cuda_launch_status();
}

} // namespace nnops::backend::cuda
