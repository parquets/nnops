/// @file deformable_conv2d.cu
/// @brief CUDA DeformableConv2D (DCN v1/v2) on NHWC activations, f32/f16.
///
/// Follows the CPU route and Conv2D's implicit GEMM: the reduction is the
/// tap-major channel-minor k axis, the weight is the GEMM's B operand read in
/// place (raw HWIO or the per-group dense PackedDeformHWIO), and the activation
/// block A [BM][BK] is filled by bilinear sampling — four corner vectors at the
/// deformed coordinates, blended by the bilinear weights times the mask — in
/// the shape the arch's micro-kernel reads: the f16 tensor-core tile's swizzled
/// k-major panel and the f32 SIMT tile's padded panel.
///
/// The fill decodes its tap once per thread per k tile (a monotonic carry, not
/// two divisions) and its offset group once per k-vector; one coordinate and
/// weight computation serves every channel lane of the 16 B vector. Geometry
/// the vector path cannot form (a channel group not a multiple of the vector,
/// an unaligned channel row) falls back to the same kernels' element-wise fill,
/// so every descriptor the operator validates still runs.
///
/// The grid is one block per 64-pixel by 64-channel tile per batch·group slice;
/// a shallow grid is cut along k by conv_split_workspace and summed by the
/// splitk reduce, exactly as Conv2D does. The epilogue reuses Conv2D's
/// straight-line fragment write-back, with a general path for the residual
/// pre-activation and quantization stages.

#include "deformable_conv2d_cuda.h"
#include "conv2d_common.cuh"
#include "conv_epilogue.cuh"
#include "conv_panel.cuh"
#include "../matmul/matmul_f16.cuh"
#include "../matmul/matmul_f32.cuh"
#include "../device_activation.cuh"
#include "../common/workspace.hpp"
#include "nnops/detail/padding.hpp"

#include <climits>
#include "../common/device.hpp"

namespace nnops::backend::cuda {
namespace {

// ============================================================
// Parameter block and tile row walk
// ============================================================

/// DeformableConv2D's parameters: Conv2D's block (strides, epilogue, split-K)
/// plus the offset/mask geometry and the deformable weight stride. The fill
/// addresses corners in int offsets from the block's shifted input pointer, so
/// the host gate keeps every tensor span inside int.
struct DcnParams : ConvParams {
    const void* offset = nullptr;
    const void* mask = nullptr;
    int offset_groups = 0;
    int ic_per_og = 0;

    int off_batch = 0, off_h = 0, off_w = 0;
    int mask_batch = 0, mask_h = 0, mask_w = 0;
    int w_group_step = 0; ///< elements between groups
    int w_k_step = 0;     ///< elements between k rows
    bool has_mask = false;
    bool fill_vec = false;

    /// The quant stage's per-channel table (device pointers, staged by the
    /// host when the attribute carries a host table) and the per-tensor scalar.
    int epi_quant = 0; ///< EpilogueQuantType
    const float* ep_quant_scales = nullptr;
    const int32_t* ep_quant_zp = nullptr;
    int ep_quant_count = 0;
    float ep_quant_scale0 = 1.0f;
    int32_t ep_quant_zp0 = 0;
};

/// The A tile rows one thread feeds and the row-constant addressing: the
/// output coordinates, the tap-0 input origin per row, and the offset/mask
/// pixel offsets. The thread-to-row map is conv_rows' k-group walk.
struct DcnRows {
    static constexpr int kMax = 4;
    int count = 0;
    int row[kMax] = {};
    int oy0[kMax] = {};
    int ox0[kMax] = {};
    int off_off[kMax] = {};
    int mask_off[kMax] = {};
    int ok[kMax] = {};
};

template <class Elem, int Threads, int bM, int bK, int kGroup>
__device__ inline DcnRows dcn_rows(const DcnParams& p, int pixel0)
{
    constexpr int groups = bK / kGroup;
    constexpr int step = Threads / groups;
    static_assert(bM % step == 0 && bM / step <= DcnRows::kMax,
                  "the row walk has to fit DcnRows");
    const int M = p.oh * p.ow;
    const int base = int(threadIdx.x) / groups;
    DcnRows r;
    r.count = bM / step;
#pragma unroll
    for (int i = 0; i < DcnRows::kMax; ++i) {
        if (i >= r.count) {
            break;
        }
        const int lane = base + i * step;
        const int row = conv_fill_row<groups>(lane);
        const int pixel = pixel0 + row;
        const int oh = pixel / p.ow;
        const int ow = pixel - oh * p.ow;
        r.row[i] = row;
        r.oy0[i] = oh * p.sh - p.ph;
        r.ox0[i] = ow * p.sw - p.pw;
        r.off_off[i] = oh * p.off_h + ow * p.off_w;
        r.mask_off[i] = oh * p.mask_h + ow * p.mask_w;
        r.ok[i] = pixel < M;
    }
    return r;
}

/// The tap and channel of a monotonic k position, carried instead of divided
/// twice per fill call (see ConvTapWalk).
struct DcnTapWalk {
    int k = -1;
    int ic = 0;
    int kh = 0;
    int kw = 0;
};

__device__ inline void dcn_tap_seek(const DcnParams& p, DcnTapWalk& w, int k)
{
    if (w.k < 0) {
        w.k = k;
        const int tap = k / p.icg;
        w.ic = k - tap * p.icg;
        w.kh = tap / p.kw;
        w.kw = tap - w.kh * p.kw;
        return;
    }
    w.ic += k - w.k;
    w.k = k;
    while (w.ic >= p.icg) {
        w.ic -= p.icg;
        if (++w.kw == p.kw) {
            w.kw = 0;
            ++w.kh;
        }
    }
}

// ============================================================
// Bilinear sampling
// ============================================================

struct DcnSample {
    float w00 = 0.0f, w01 = 0.0f, w10 = 0.0f, w11 = 0.0f;
    int o00 = 0, o01 = 0, o10 = 0, o11 = 0; ///< corner element offsets
    bool v00 = false, v01 = false, v10 = false, v11 = false;
    bool all = false;
};

/// The four bilinear weights and corner offsets for one (pixel, tap, offset
/// group). Mirrors the CPU's guard (out-of-range floats and a zero mask give a
/// zero sample) and per-corner zero padding.
template <class Elem>
__device__ inline bool dcn_sample_state(const DcnParams& p, const DcnRows& rows, int ri,
                                        const Elem* off_img, const Elem* mask_img, int ch,
                                        int kh, int kw, DcnSample& s)
{
    const Elem* const off_p = off_img + rows.off_off[ri];
    const float dy = s_load(&off_p[ch * 2]);
    const float dx = s_load(&off_p[ch * 2 + 1]);
    const float mask_v = p.has_mask ? s_load(&mask_img[rows.mask_off[ri] + ch]) : 1.0f;
    const float yf = float(rows.oy0[ri] + kh * p.dh) + dy;
    const float xf = float(rows.ox0[ri] + kw * p.dw) + dx;
    if (!(yf >= -1.0e8f && yf <= 1.0e8f && xf >= -1.0e8f && xf <= 1.0e8f) ||
        mask_v == 0.0f) {
        return false;
    }
    const float fy = floorf(yf);
    const float fx = floorf(xf);
    const int y0 = int(fy), x0 = int(fx);
    const int y1 = y0 + 1, x1 = x0 + 1;
    const bool y0ok = unsigned(y0) < unsigned(p.ih);
    const bool y1ok = unsigned(y1) < unsigned(p.ih);
    const bool x0ok = unsigned(x0) < unsigned(p.iw);
    const bool x1ok = unsigned(x1) < unsigned(p.iw);
    s.v00 = y0ok && x0ok;
    s.v01 = y0ok && x1ok;
    s.v10 = y1ok && x0ok;
    s.v11 = y1ok && x1ok;
    if (!(s.v00 || s.v01 || s.v10 || s.v11)) {
        return false;
    }
    const float ly = yf - fy, lx = xf - fx;
    const float hy = 1.0f - ly, hx = 1.0f - lx;
    s.w00 = hy * hx * mask_v;
    s.w01 = hy * lx * mask_v;
    s.w10 = ly * hx * mask_v;
    s.w11 = ly * lx * mask_v;
    const int inh = int(p.in_h), inw = int(p.in_w);
    // One multiply-add for the top-left corner; +1 column / +1 row are the
    // other three offsets. An invalid corner's offset is never dereferenced
    // (its weight is zero and the partial path tests its flag first).
    const int obase = y0 * inh + x0 * inw;
    s.o00 = obase;
    s.o01 = obase + inw;
    s.o10 = obase + inh;
    s.o11 = obase + inh + inw;
    s.all = s.v00 && s.v01 && s.v10 && s.v11;
    return true;
}

template <class Elem>
__device__ inline float dcn_sample_scalar(const Elem* in, const DcnSample& s, int c)
{
    float v = 0.0f;
    if (s.v00) {
        v += s.w00 * s_load(in + s.o00 + c);
    }
    if (s.v01) {
        v += s.w01 * s_load(in + s.o01 + c);
    }
    if (s.v10) {
        v += s.w10 * s_load(in + s.o10 + c);
    }
    if (s.v11) {
        v += s.w11 * s_load(in + s.o11 + c);
    }
    return v;
}

/// Store zero to one 16 B channel vector of the panel.
template <class Elem>
__device__ inline void dcn_store_zero(Elem* dst)
{
    if constexpr (std::is_same_v<Elem, float>) {
        *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// The f16 vector blend stays on half2: one 16 B corner load is four half2,
// and four HFMA2 per pair replace the f32 widen/blend/narrow chain (a tensor
// core tile does an element of A for a fraction of a HMMA, so the fill's
// instruction count is the f16 route's ceiling).
union DcnH2Bits {
    __half2 h;
    uint32_t u;
};

/// Load eight halves as four half2 words through one 16 B uint4 move. (The
/// shift/mask reconstruction is kept on purpose: the union-punned form grew
/// the tiles' register pressure into spills and measured 4-8% slower.)
__device__ inline void dcn_load_h8(const __half* p, __half2 (&o)[4])
{
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    o[0] = __halves2half2(__ushort_as_half(static_cast<unsigned short>(raw.x)),
                          __ushort_as_half(static_cast<unsigned short>(raw.x >> 16)));
    o[1] = __halves2half2(__ushort_as_half(static_cast<unsigned short>(raw.y)),
                          __ushort_as_half(static_cast<unsigned short>(raw.y >> 16)));
    o[2] = __halves2half2(__ushort_as_half(static_cast<unsigned short>(raw.z)),
                          __ushort_as_half(static_cast<unsigned short>(raw.z >> 16)));
    o[3] = __halves2half2(__ushort_as_half(static_cast<unsigned short>(raw.w)),
                          __ushort_as_half(static_cast<unsigned short>(raw.w >> 16)));
}

__device__ inline uint32_t dcn_h2_bits(__half2 h)
{
    DcnH2Bits b;
    b.h = h;
    return b.u;
}

__device__ inline void dcn_store_h8(__half* dst, const __half2 (&h)[4])
{
    uint4 out;
    out.x = dcn_h2_bits(h[0]);
    out.y = dcn_h2_bits(h[1]);
    out.z = dcn_h2_bits(h[2]);
    out.w = dcn_h2_bits(h[3]);
    *reinterpret_cast<uint4*>(dst) = out;
}

__device__ inline void dcn_blend_h8(const DcnSample& s, const __half* in, int c, __half* dst)
{
    const __half2 w00 = __float2half2_rn(s.w00);
    const __half2 w01 = __float2half2_rn(s.w01);
    const __half2 w10 = __float2half2_rn(s.w10);
    const __half2 w11 = __float2half2_rn(s.w11);
    __half2 acc[4];
    if (s.all) {
        __half2 a[4], b[4], c4[4], d[4];
        dcn_load_h8(in + s.o00 + c, a);
        dcn_load_h8(in + s.o01 + c, b);
        dcn_load_h8(in + s.o10 + c, c4);
        dcn_load_h8(in + s.o11 + c, d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 r = __hmul2(w00, a[j]);
            r = __hfma2(w01, b[j], r);
            r = __hfma2(w10, c4[j], r);
            r = __hfma2(w11, d[j], r);
            acc[j] = r;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = __float2half2_rn(0.0f);
        }
        if (s.v00) {
            __half2 a[4];
            dcn_load_h8(in + s.o00 + c, a);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = __hfma2(w00, a[j], acc[j]);
            }
        }
        if (s.v01) {
            __half2 b[4];
            dcn_load_h8(in + s.o01 + c, b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = __hfma2(w01, b[j], acc[j]);
            }
        }
        if (s.v10) {
            __half2 c4[4];
            dcn_load_h8(in + s.o10 + c, c4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = __hfma2(w10, c4[j], acc[j]);
            }
        }
        if (s.v11) {
            __half2 d[4];
            dcn_load_h8(in + s.o11 + c, d);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = __hfma2(w11, d[j], acc[j]);
            }
        }
    }
    dcn_store_h8(dst, acc);
}

template <class Elem, int kVec>
__device__ inline void dcn_blend_f(const DcnSample& s, const Elem* in, int c, Elem* dst)
{
    float acc[kVec];
    if (s.all) {
        float a[kVec], b[kVec], c4[kVec], d[kVec];
        load_channels<Elem, kVec>(in + s.o00 + c, a);
        load_channels<Elem, kVec>(in + s.o01 + c, b);
        load_channels<Elem, kVec>(in + s.o10 + c, c4);
        load_channels<Elem, kVec>(in + s.o11 + c, d);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            const float r0 = fmaf(s.w00, a[j], s.w01 * b[j]);
            const float r1 = fmaf(s.w10, c4[j], s.w11 * d[j]);
            acc[j] = r0 + r1;
        }
    } else {
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            acc[j] = 0.0f;
        }
        if (s.v00) {
            float a[kVec];
            load_channels<Elem, kVec>(in + s.o00 + c, a);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                acc[j] = fmaf(s.w00, a[j], acc[j]);
            }
        }
        if (s.v01) {
            float b[kVec];
            load_channels<Elem, kVec>(in + s.o01 + c, b);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                acc[j] = fmaf(s.w01, b[j], acc[j]);
            }
        }
        if (s.v10) {
            float c4[kVec];
            load_channels<Elem, kVec>(in + s.o10 + c, c4);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                acc[j] = fmaf(s.w10, c4[j], acc[j]);
            }
        }
        if (s.v11) {
            float d[kVec];
            load_channels<Elem, kVec>(in + s.o11 + c, d);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                acc[j] = fmaf(s.w11, d[j], acc[j]);
            }
        }
    }
    store_channels<Elem, kVec>(dst, acc);
}

/// The vector A fill: `kGroup` contiguous channels through the four corners,
/// in 16 B chunks, with one coordinate/weight computation shared by every
/// channel. `kGroup` is twice the vector width when the tile leaves each
/// thread a row (the narrow tiles and both f16 tiles) so the per-row
/// coordinate and offset/mask loads amortize over 8 or 16 channels.
template <class Elem, class S, int kGroup, class Panel>
__device__ inline void dcn_fill_a_vec(const DcnParams& p, Panel sA, int stage, const Elem* in,
                                      const Elem* off_img, const Elem* mask_img,
                                      const DcnRows& rows, int k, const DcnTapWalk& walk, int g)
{
    constexpr int kVec = 16 / int(sizeof(Elem));
    constexpr int nvec = kGroup / kVec;
    static_assert(kGroup % kVec == 0, "the fill group must hold whole 16 B vectors");
    const int col0 = (int(threadIdx.x) % (S::BK / kGroup)) * kGroup;
    const int K = p.icg * p.kh * p.kw;
    const int karea = p.kh * p.kw;
    const bool k_ok = k < K;
    const int ic = walk.ic;
    const int kh = walk.kh;
    const int kw = walk.kw;
    const int tap = kh * p.kw + kw;
    const int glob_lo = g * p.icg + ic;
    const int og_lo = glob_lo / p.ic_per_og;
    const int og_hi = (glob_lo + kGroup - 1) / p.ic_per_og;

    if (k_ok && og_lo == og_hi) {
        const int ch = og_lo * karea + tap;
#pragma unroll
        for (int i = 0; i < DcnRows::kMax; ++i) {
            if (i >= rows.count) {
                break;
            }
            const int row = rows.row[i];
            if (!rows.ok[i]) {
#pragma unroll
                for (int c = 0; c < nvec; ++c) {
                    dcn_store_zero<Elem>(&sA(row, col0 + c * kVec, stage));
                }
                continue;
            }
            DcnSample s;
            if (!dcn_sample_state<Elem>(p, rows, i, off_img, mask_img, ch, kh, kw, s)) {
#pragma unroll
                for (int c = 0; c < nvec; ++c) {
                    dcn_store_zero<Elem>(&sA(row, col0 + c * kVec, stage));
                }
                continue;
            }
#pragma unroll
            for (int c = 0; c < nvec; ++c) {
                const int cc = ic + c * kVec;
                Elem* const dst = &sA(row, col0 + c * kVec, stage);
                if constexpr (std::is_same_v<Elem, __half>) {
                    dcn_blend_h8(s, in, cc, dst);
                } else {
                    dcn_blend_f<Elem, kVec>(s, in, cc, dst);
                }
            }
        }
        return;
    }

    if (k_ok) {
        // A k-group straddling an offset-group boundary: each channel samples
        // its own group. The tap is shared (IC/G is a multiple of the group
        // width on this path).
#pragma unroll
        for (int i = 0; i < DcnRows::kMax; ++i) {
            if (i >= rows.count) {
                break;
            }
            const int row = rows.row[i];
#pragma unroll
            for (int j = 0; j < kGroup; ++j) {
                Elem* const dst = &sA(row, col0 + j, stage);
                if (!rows.ok[i]) {
                    *dst = gemm_zero<Elem>();
                    continue;
                }
                const int glob = g * p.icg + ic + j;
                const int og = glob / p.ic_per_og;
                const int ch = og * karea + tap;
                DcnSample s;
                if (!dcn_sample_state<Elem>(p, rows, i, off_img, mask_img, ch, kh, kw, s)) {
                    *dst = gemm_zero<Elem>();
                    continue;
                }
                s_store(dst, dcn_sample_scalar<Elem>(in, s, ic + j));
            }
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < DcnRows::kMax; ++i) {
        if (i >= rows.count) {
            break;
        }
        const int row = rows.row[i];
#pragma unroll
        for (int c = 0; c < nvec; ++c) {
            dcn_store_zero<Elem>(&sA(row, col0 + c * kVec, stage));
        }
    }
}

/// The element-wise A fill for geometry the vector path cannot form: the k
/// position is decoded per element, so a vector may cross taps or channels.
template <class Elem, class S, int kGroup, class Panel>
__device__ inline void dcn_fill_a_scalar(const DcnParams& p, Panel sA, int stage, const Elem* in,
                                         const Elem* off_img, const Elem* mask_img,
                                         const DcnRows& rows, int k0, int g)
{
    const int col0 = (int(threadIdx.x) % (S::BK / kGroup)) * kGroup;
    const int K = p.icg * p.kh * p.kw;
    const int karea = p.kh * p.kw;
    for (int j = 0; j < kGroup; ++j) {
        const int k = k0 + col0 + j;
        const bool k_ok = k < K;
        int tap = 0, ic = 0, kh = 0, kw = 0;
        if (k_ok) {
            tap = k / p.icg;
            ic = k - tap * p.icg;
            kh = tap / p.kw;
            kw = tap - kh * p.kw;
        }
        for (int i = 0; i < DcnRows::kMax; ++i) {
            if (i >= rows.count) {
                break;
            }
            Elem* const dst = &sA(rows.row[i], col0 + j, stage);
            if (!k_ok || !rows.ok[i]) {
                s_store(dst, 0.0f);
                continue;
            }
            const int glob = g * p.icg + ic;
            const int og = glob / p.ic_per_og;
            const int ch = og * karea + tap;
            DcnSample s;
            if (!dcn_sample_state<Elem>(p, rows, i, off_img, mask_img, ch, kh, kw, s)) {
                s_store(dst, 0.0f);
                continue;
            }
            s_store(dst, dcn_sample_scalar<Elem>(in, s, ic));
        }
    }
}

// ============================================================
// Epilogue
// ============================================================

/// The full epilogue contract on one value: QDQ round trip, clip, activation,
/// then the quant stage — the CPU's nnops::apply_epilogue(ep, x, channel) order.
template <class Elem>
__device__ inline float dcn_apply_epilogue(const DcnParams& p, float x, int oc_global)
{
    x = gemm_apply_qdq(p.qdq, x);
    x = fminf(fmaxf(x, p.min_clip), p.max_clip);
    x = gemm_apply_epilogue(p.epilogue, p.ep_alpha, p.ep_beta, x);
    if (p.epi_quant == 1) {
        const float sc = p.ep_quant_scales != nullptr
                             ? p.ep_quant_scales[p.ep_quant_count > 1 ? oc_global : 0]
                             : p.ep_quant_scale0;
        const int32_t zp = p.ep_quant_zp != nullptr
                               ? p.ep_quant_zp[p.ep_quant_count > 1 ? oc_global : 0]
                               : p.ep_quant_zp0;
        x = roundf(x / sc) + float(zp);
    } else if (p.epi_quant == 2) {
        const float sc = p.ep_quant_scales != nullptr
                             ? p.ep_quant_scales[p.ep_quant_count > 1 ? oc_global : 0]
                             : p.ep_quant_scale0;
        const int32_t zp = p.ep_quant_zp != nullptr
                               ? p.ep_quant_zp[p.ep_quant_count > 1 ? oc_global : 0]
                               : p.ep_quant_zp0;
        x = (x - float(zp)) * sc;
    }
    return x;
}

/// One output element with the residual folded before or after the epilogue,
/// as the operator's residual_pre_activation order asks.
template <class Elem>
__device__ inline void dcn_store_out(const DcnParams& p, int64_t row_base, int n_local,
                                     int oc_global, float v)
{
    Elem* const dst =
        static_cast<Elem*>(p.output) + row_base + int64_t(n_local) * p.out_c;
    if (p.add_to && p.pre_act) {
        v += s_load(dst);
    }
    v = dcn_apply_epilogue<Elem>(p, v, oc_global);
    if (p.add_to && !p.pre_act) {
        v += s_load(dst);
    }
    s_store(dst, v);
}

/// The f16/bf16 tile's straight-line epilogue: the row offset once an output
/// row, the bias already in registers, then clip and the tagged activation.
template <class Elem, class S, int Epi, bool Fast>
__device__ inline void dcn_store_plain_h(const DcnParams& p, int64_t out_base,
                                         const float (&acc)[S::MA][S::NA][4],
                                         const float (&bv)[S::NA][2], int M, int N, int m0,
                                         int n0, int warp_m, int warp_n, int cm, int cn)
{
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int m = m0 + warp_m * S::WM + i * 16 + cm + rr * 8;
            if (m >= M) {
                continue;
            }
            const int64_t row_base = conv_pixel_base(p, out_base, m);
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
                    s_store(static_cast<Elem*>(p.output) + row_base + int64_t(n) * p.out_c, v);
                }
            }
        }
    }
}

// ============================================================
// f16 tensor-core tile
// ============================================================

/// 64 pixels by 64 channels, 64 halves of k, two stages, eight 32x16 warps —
/// Conv2D's production gather tile, which leaves three blocks an SM.
using DcnShapeH = F16TileShape<32, 16, 2, 4, 64, 2, 1, false, 3>;
/// The 64x128 twin for a group with more than 64 output channels: the
/// deformable A gather is this operator's dominant cost and it repeats once
/// per n block, so doubling N halves it. Eight 32x32 warps, 48 KB of panels,
/// two blocks an SM.
using DcnShapeHWide = F16TileShape<32, 32, 2, 4, 64, 2, 1, false, 2>;
/// The f32 SIMT twin: 64x64, 16 k a stage, 4x8 lane tile, four warps.
using DcnShapeF = F32TileShape<4, 8, 2, 2, 16, 2, 4, 8, 4, 4>;
/// The 64x128 f32 twin: eight 4x8 warps (256 threads), 27 KB of panels.
using DcnShapeFWide = F32TileShape<4, 8, 2, 4, 16, 2, 4, 8, 4, 2>;

template <class S, class Elem> using DcnHPanel = conv::KMajorPanel<S, Elem>;
template <class S> using DcnFPanel = conv::PaddedPanel<S::LDA>;

template <class Elem, class S, int FillK, bool UseAcc16>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void dcn_gemm_h_kernel(DcnParams p)
{
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;
    constexpr bool Acc16 = UseAcc16 && std::is_same_v<Elem, __half>;
    constexpr int kGroup = FillK;

    extern __shared__ __align__(16) unsigned char dcn_smem[];
    Elem* const sAbase = reinterpret_cast<Elem*>(dcn_smem);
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

    const int64_t out_base = int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c;
    Elem const* const W = static_cast<Elem const*>(p.weight) + int64_t(g) * p.w_group_step;
    Elem const* const in =
        static_cast<Elem const*>(p.input) + int64_t(zb) * p.in_batch + int64_t(g) * p.icg;
    Elem const* const off_img =
        static_cast<Elem const*>(p.offset) + int64_t(zb) * p.off_batch;
    Elem const* const mask_img = p.has_mask
                                     ? static_cast<Elem const*>(p.mask) +
                                           int64_t(zb) * p.mask_batch
                                     : nullptr;

    const DcnRows rows = dcn_rows<Elem, S::threads, BM, BK, kGroup>(p, m0);
    const int kg = tid % (BK / kGroup);
    int kt_begin = 0, kt_count = 0;
    conv_split_range(K, BK, p.k_splits, blk.split, kt_begin, kt_count);
    const int kt_end = kt_begin + kt_count;
    const bool n_full = (n0 + BN <= N);
    constexpr int kNVec = BN / 8;
    DcnTapWalk tap_walk;

    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        Elem* const sA = sAbase + stage * S::kAMax;
        Elem* const sB = sBbase + stage * S::kBMax;
        const int kv = k0 + kg * kGroup;
        dcn_tap_seek(p, tap_walk, kv);
        const DcnHPanel<S, Elem> panel{sA};
        if (p.fill_vec) {
            dcn_fill_a_vec<Elem, S, kGroup>(p, panel, stage, in, off_img, mask_img, rows, kv,
                                            tap_walk, g);
        } else {
            dcn_fill_a_scalar<Elem, S, kGroup>(p, panel, stage, in, off_img, mask_img, rows, k0,
                                               g);
        }
        if (p.weight_vec && k0 + BK <= K && n_full) {
            for (int i = tid; i < BK * kNVec; i += S::threads) {
                const int kr = i / kNVec;
                const int nv = i - kr * kNVec;
                cp_async_ca_16B(&sB[f16_swz_n<S>(kr, nv * 8)],
                                W + int64_t(k0 + kr) * p.w_k_step +
                                    int64_t(n0 + nv * 8));
            }
        } else if (p.weight_vec && (N - n0) % 8 == 0) {
            const int nvg = (N - n0) / 8;
            const int krows = (K - k0) < BK ? (K - k0) : BK;
            for (int i = tid; i < BK * kNVec; i += S::threads) {
                const int kr = i / kNVec;
                const int nv = i - kr * kNVec;
                Elem* const dst = &sB[f16_swz_n<S>(kr, nv * 8)];
                if (nv < nvg && kr < krows) {
                    cp_async_ca_16B(dst, W + int64_t(k0 + kr) * p.w_k_step +
                                             int64_t(n0 + nv * 8));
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
                    (n < N && k < K) ? W[int64_t(k) * p.w_k_step + n] : gemm_zero<Elem>();
            }
        }
        cp_async_commit_group();
    };

    float acc[S::MA][S::NA][4];
    uint32_t acc16[S::MA][S::NA][2];
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[i][j][t] = 0.0f;
            }
        }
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
    const F16LaneOff<S, false, false> lane_off =
        f16_lane_off<S, false, false>(warp_m, warp_n, lane);
    const uint32_t sA_u32 = smem_addr_u32(sAbase);
    const uint32_t sB_u32 = smem_addr_u32(sBbase);
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int stage = kt % ST;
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

    Elem const* const bias = p.bias != nullptr
                                 ? static_cast<Elem const*>(p.bias) + int64_t(g) * p.ocg
                                 : nullptr;
    float* part = nullptr;
    if (p.k_splits > 1) {
        part = p.partial + int64_t(blockIdx.z) * int64_t(M) * N;
    }

    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    const bool plain_epi = part == nullptr && p.epi_quant == 0 &&
                           conv_epi::plain_of(p.add_to, p.qdq, EpilogueQuantType::None);
    if (plain_epi) {
        float bv[S::NA][2];
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
            const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int n = gn + cc;
                bv[j][cc] = (bias != nullptr && n < N) ? float(bias[n]) : 0.0f;
            }
        }
        const int tag = conv_epi::tag_of(p.epilogue);
#define NNOPS_DCN_STORE_H(E)                                                                  \
    dcn_store_plain_h<Elem, S, E, false>(p, out_base, acc, bv, M, N, m0, n0, warp_m, warp_n, \
                                         cm, cn)
        NNOPS_CONV_EPI_SWITCH(tag, NNOPS_DCN_STORE_H);
#undef NNOPS_DCN_STORE_H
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
                    dcn_store_out<Elem>(p, row_base, n, g * p.ocg + n, v);
                }
            }
        }
    }
}

// ============================================================
// f32 SIMT tile
// ============================================================

template <class S, int FillK>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void dcn_gemm_f_kernel(DcnParams p)
{
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;
    constexpr int KU = S::KU;
    constexpr int kGroup = FillK;

    extern __shared__ __align__(16) unsigned char dcn_smem[];
    float* const sAbase = reinterpret_cast<float*>(dcn_smem);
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

    const int64_t out_base = int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c;
    float const* const W = static_cast<float const*>(p.weight) + int64_t(g) * p.w_group_step;
    float const* const in =
        static_cast<float const*>(p.input) + int64_t(zb) * p.in_batch + int64_t(g) * p.icg;
    float const* const off_img =
        static_cast<float const*>(p.offset) + int64_t(zb) * p.off_batch;
    float const* const mask_img = p.has_mask
                                      ? static_cast<float const*>(p.mask) +
                                            int64_t(zb) * p.mask_batch
                                      : nullptr;

    const DcnRows rows = dcn_rows<float, S::threads, BM, BK, kGroup>(p, m0);
    const int kg = tid % (BK / kGroup);
    int kt_begin = 0, kt_count = 0;
    conv_split_range(K, BK, p.k_splits, blk.split, kt_begin, kt_count);
    const int kt_end = kt_begin + kt_count;
    const bool n_full = (n0 + BN <= N);
    constexpr int kBSvecPerRow = BN / KU;
    constexpr int kBStep = S::threads / kBSvecPerRow;
    const int bColOff = (tid % kBSvecPerRow) * KU;
    const int bRow0 = tid / kBSvecPerRow;
    DcnTapWalk tap_walk;

    auto fill = [&](int kt, int stage) {
        if (kt >= kt_end) {
            cp_async_commit_group();
            return;
        }
        const int k0 = kt * BK;
        float* const sA = sAbase + stage * S::a_panel(false);
        float* const sB = sBbase + stage * S::b_panel(false);
        const int kv = k0 + kg * kGroup;
        dcn_tap_seek(p, tap_walk, kv);
        const DcnFPanel<S> panel{sA};
        if (p.fill_vec) {
            dcn_fill_a_vec<float, S, kGroup>(p, panel, stage, in, off_img, mask_img, rows, kv,
                                             tap_walk, g);
        } else {
            dcn_fill_a_scalar<float, S, kGroup>(p, panel, stage, in, off_img, mask_img, rows, k0,
                                                g);
        }
        if (p.weight_vec && n_full && k0 + BK <= K) {
            for (int kr = bRow0; kr < BK; kr += kBStep) {
                cp_async_ca_16B(&sB[kr * S::LDN + bColOff],
                                W + int64_t(k0 + kr) * p.w_k_step + int64_t(n0 + bColOff));
            }
        } else if (p.weight_vec && (N - n0) % KU == 0) {
            const int nvg = (N - n0) / KU;
            const int krows = (K - k0) < BK ? (K - k0) : BK;
            for (int kr = bRow0; kr < BK; kr += kBStep) {
                float* const dst = &sB[kr * S::LDN + bColOff];
                if (bColOff / KU < nvg && kr < krows) {
                    cp_async_ca_16B(dst, W + int64_t(k0 + kr) * p.w_k_step +
                                             int64_t(n0 + bColOff));
                } else {
                    *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        } else {
            for (int i = tid; i < BN * BK; i += S::threads) {
                const int row = i / BK;
                const int col = i - row * BK;
                const int n = n0 + row;
                const int k = k0 + col;
                sB[col * S::LDN + row] =
                    (n < N && k < K) ? W[int64_t(k) * p.w_k_step + n] : 0.0f;
            }
        }
        cp_async_commit_group();
    };

    float acc[S::LaneRow][S::LaneCol];
#pragma unroll
    for (int r = 0; r < S::LaneRow; ++r) {
#pragma unroll
        for (int c = 0; c < S::LaneCol; ++c) {
            acc[r][c] = 0.0f;
        }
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
                                       sBbase + stage * S::b_panel(false), warp_m, warp_n, lane,
                                       acc);
    }

    float const* const bias = p.bias != nullptr
                                  ? static_cast<float const*>(p.bias) + int64_t(g) * p.ocg
                                  : nullptr;
    float* part = nullptr;
    if (p.k_splits > 1) {
        part = p.partial + int64_t(blockIdx.z) * int64_t(M) * N;
    }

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
            dcn_store_out<float>(p, row_base, n, g * p.ocg + n, v);
        }
    }
}

// ============================================================
// Split-K reduction
// ============================================================

template <class Elem> __global__ void dcn_splitk_reduce_kernel(DcnParams p)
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

    const float* const src = p.partial + int64_t(zg) * p.k_splits * plane + idx;
    float sum = 0.0f;
    for (int s = 0; s < p.k_splits; ++s) {
        sum += src[int64_t(s) * plane];
    }
    const int zb = zg / p.groups;
    const int g = zg - zb * p.groups;
    const int64_t out_base = int64_t(zb) * p.out_batch + int64_t(g) * p.ocg * p.out_c;
    float v = sum;
    if (p.bias != nullptr) {
        v += float(static_cast<const Elem*>(p.bias)[int64_t(g) * p.ocg + n]);
    }
    const int64_t row_base = conv_pixel_base(p, out_base, pixel);
    dcn_store_out<Elem>(p, row_base, n, g * p.ocg + n, v);
}

// ============================================================
// Launch
// ============================================================

/// Split-K for the deformable tile. The Conv2D planner estimates resident
/// blocks from shared memory alone; the f32 tiles are register-limited (the
/// narrow four-warp tile fits four blocks, the wide eight-warp tile two), so
/// that count has to be the tile's `__launch_bounds__` minimum. The picker
/// then prices multi-wave cuts: a 64x128 tile with 26 pixel/channel tiles
/// leaves 0.5 of a full warm-up per SM at two splits, but five splits with
/// two full waves give 0.4 of the same work, and the sweep puts 5 well ahead
/// of 2. A small per-split penalty (the f32 planes and the reduce pass) keeps
/// the tie from drifting to the largest split count.
template <class S>
inline detail::GemmWorkspace dcn_split_workspace(DcnParams& p, int smem_bytes,
                                                 cudaStream_t stream, double split_penalty,
                                                 int min_tiles = 4)
{
    const int64_t zg = int64_t(p.batch) * p.groups;
    const int smem_blocks = std::max(1, int(detail::kSmemPerSm / smem_bytes));
    const int blocks = std::max(1, std::min(smem_blocks, S::MinBlocks));
    const int capacity = detail::device_sm_count() * blocks;
    const int K = p.icg * p.kh * p.kw;
    const int k_tiles = (K + S::BK - 1) / S::BK;
    const int64_t pixels = int64_t(p.oh) * p.ow;
    const int64_t tiles = ((pixels + S::BM - 1) / S::BM) *
                          int64_t((p.ocg + S::BN - 1) / S::BN) * zg;

    const int forced = detail::splitk_env();
    int splits = 1;
    if (forced == 0) {
        splits = 1;
    } else if (forced > 1) {
        splits = std::max(1, std::min({forced, k_tiles, int(detail::kSplitKMaxSplits)}));
    } else if (capacity > 0 && k_tiles >= min_tiles) {
        const int max_s = std::min(k_tiles / min_tiles, int(detail::kSplitKMaxSplits));
        double best_score = 1.0e30;
        for (int s = 1; s <= max_s; ++s) {
            const int waves = int((tiles * s + capacity - 1) / capacity);
            const double work = double(waves) / double(s);
            const double score = work * (1.0 + split_penalty * double(s - 1));
            if (score < best_score - 1.0e-9) {
                best_score = score;
                splits = s;
            }
        }
    }

    const int64_t plane = int64_t(p.oh) * p.ow * p.ocg;
    const int64_t bytes_per_split = zg * plane * int64_t(sizeof(float));
    while (splits > 1 &&
           (zg * splits > 65535 || bytes_per_split * splits > detail::kSplitKMaxBytes)) {
        splits /= 2;
    }
    if (conv_splitk_log()) {
        std::fprintf(stderr,
                     "dcn splitk: %dx%d k%lld m=%lld n=%d K=%d tile=%dx%dx%d blocks/SM=%d "
                     "capacity=%d tiles=%lld -> %d split(s)\n",
                     int(p.oh), int(p.ow), (long long)p.kh, (long long)p.oh * p.ow, p.ocg,
                     K, S::BM, S::BN, S::BK, blocks, capacity, (long long)tiles, splits);
    }
    if (splits <= 1) {
        return {};
    }
    const detail::GemmWorkspace ws =
        detail::gemm_workspace_alloc(bytes_per_split * splits, stream);
    if (ws.ptr == nullptr) {
        return {};
    }
    p.k_splits = splits;
    p.partial = static_cast<float*>(ws.ptr);
    return ws;
}

template <class S, class Elem, class Kernel>
inline void dcn_launch_tile(Kernel kernel, DcnParams& p, cudaStream_t stream, int smem)
{
    // f16's per-split price (a shorter k prologue and the reduce plane) is a
    // larger share of its faster kernel, so its wave cut takes a steeper
    // penalty than f32's.
    constexpr double kPenalty = std::is_same_v<Elem, float> ? 0.05 : 0.10;
    const int min_tiles = std::is_same_v<Elem, float> ? 4 : 2;
    const detail::GemmWorkspace ws =
        dcn_split_workspace<S>(p, smem, stream, kPenalty, min_tiles);
    const dim3 grid(ceil_div(p.oh * p.ow, S::BM), ceil_div(p.ocg, S::BN),
                    p.batch * p.groups * p.k_splits);
    kernel<<<grid, S::threads, smem, stream>>>(p);
    if (p.k_splits > 1) {
        constexpr int kReduceThreads = 256;
        const int64_t plane = int64_t(p.oh) * p.ow * p.ocg;
        const dim3 rgrid(unsigned((plane + kReduceThreads - 1) / kReduceThreads),
                         unsigned(p.batch * p.groups), 1);
        dcn_splitk_reduce_kernel<Elem><<<rgrid, kReduceThreads, 0, stream>>>(p);
        detail::gemm_workspace_free(ws, stream);
    }
}

template <class Elem, class S, int FillK, bool UseAcc16>
inline void launch_dcn_h_as(DcnParams& p, cudaStream_t stream)
{
    constexpr int smem = S::kSmemBytes;
    auto kernel = dcn_gemm_h_kernel<Elem, S, FillK, UseAcc16>;
    (void)device_set_dyn_smem(kernel, static_cast<size_t>(smem));
    dcn_launch_tile<S, Elem>(kernel, p, stream, smem);
}

template <class Elem> inline void launch_dcn_h(DcnParams& p, cudaStream_t stream)
{
    if (p.ocg > DcnShapeH::BN) {
        launch_dcn_h_as<Elem, DcnShapeHWide, 16, true>(p, stream);
    } else {
        launch_dcn_h_as<Elem, DcnShapeH, 16, false>(p, stream);
    }
}

template <class S, int FillK> inline void launch_dcn_f_as(DcnParams& p, cudaStream_t stream)
{
    constexpr int smem = S::panel_bytes(false, false);
    auto kernel = dcn_gemm_f_kernel<S, FillK>;
    (void)device_set_dyn_smem(kernel, static_cast<size_t>(smem));
    dcn_launch_tile<S, float>(kernel, p, stream, smem);
}

inline void launch_dcn_f(DcnParams& p, cudaStream_t stream)
{
    if (p.ocg > DcnShapeF::BN) {
        launch_dcn_f_as<DcnShapeFWide, 4>(p, stream);
    } else {
        launch_dcn_f_as<DcnShapeF, 8>(p, stream);
    }
}

// ============================================================
// Prepack copy
// ============================================================

template <class Bits>
__global__ void dcn_pack_kernel(const Bits* __restrict__ src, Bits* __restrict__ dst,
                                int64_t total, int K, int OCG, int src_kstep, int src_gstep,
                                int dst_kstep, int dst_gstep)
{
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += int64_t(gridDim.x) * blockDim.x) {
        const int o = int(idx % OCG);
        const int64_t r = idx / OCG;
        const int k = int(r % K);
        const int g = int(r / K);
        dst[int64_t(g) * dst_gstep + int64_t(k) * dst_kstep + o] =
            src[int64_t(g) * src_gstep + int64_t(k) * src_kstep + o];
    }
}

}  // namespace

// ============================================================
// Operator entry
// ============================================================

Status deformable_conv2d_cuda(const DeformableConv2DAttributes& attrs, TensorView& output,
                              std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& X = inputs[0];
    const TensorView& W = inputs[1];
    const TensorView& off = inputs[2];
    const bool has_bias = inputs.size() > 3 && !inputs[3].is_empty();
    const bool has_mask = inputs.size() > 4 && !inputs[4].is_empty();

    const DataType dt = X.data_type();
    if ((dt != DataType::f32 && dt != DataType::f16) || W.data_type() != dt ||
        output.data_type() != dt) {
        return Status::unsupported;
    }
    if (output.numel() == 0 || X.numel() == 0) {
        return Status::ok;
    }

    const int64_t Nbatch = X.shape(0);
    const int64_t IH = X.shape(1), IW = X.shape(2), IC = X.shape(3);
    const int64_t OH = output.shape(1), OW = output.shape(2), OC = output.shape(3);
    const int64_t G = attrs.groups, OG = attrs.offset_groups;
    const int64_t KH = attrs.kernel_size[0], KW = attrs.kernel_size[1];
    const int64_t karea = KH * KW;
    const int64_t ICG = IC / G;
    const int64_t OCG = OC / G;
    const int64_t K = karea * ICG;
    const int64_t IC_per_og = IC / OG;

    const bool packed = W.layout() == TensorLayout::PackedDeformHWIO;
    int64_t w_group_step = 0, w_k_step = 0;
    if (!packed) {
        if (W.rank() != 4 || W.stride_elems(3) != 1) {
            return Status::unsupported;
        }
        const int64_t w_ic = W.stride_elems(2);
        if (W.stride_elems(1) != ICG * w_ic ||
            W.stride_elems(0) != KW * ICG * w_ic || w_ic < OC) {
            return Status::unsupported;
        }
        w_k_step = w_ic;
        w_group_step = OCG;
    } else {
        if (W.rank() != 3 || W.stride_elems(2) != 1) {
            return Status::unsupported;
        }
        w_k_step = W.stride_elems(1);
        w_group_step = W.stride_elems(0);
        if (w_k_step < OCG) {
            return Status::unsupported;
        }
    }

    const int64_t in_batch = X.stride_elems(0);
    const int64_t in_h = X.stride_elems(1);
    const int64_t in_w = X.stride_elems(2);
    const int64_t off_batch = off.stride_elems(0);
    const int64_t off_h = off.stride_elems(1);
    const int64_t off_w = off.stride_elems(2);
    const int64_t mask_batch = has_mask ? inputs[4].stride_elems(0) : 0;
    const int64_t mask_h = has_mask ? inputs[4].stride_elems(1) : 0;
    const int64_t mask_w = has_mask ? inputs[4].stride_elems(2) : 0;
    const int64_t out_batch = output.stride_elems(0);
    const int64_t out_h = output.stride_elems(1);
    const int64_t out_w = output.stride_elems(2);
    const int64_t out_c = output.stride_elems(3);

    const int64_t M = OH * OW;
    const int64_t off_ch = 2 * OG * karea;
    const int64_t mask_ch = OG * karea;
    const int64_t in_span = int64_t(Nbatch - 1) * in_batch + int64_t(IH - 1) * in_h +
                            int64_t(IW - 1) * in_w + IC;
    const int64_t off_span = int64_t(Nbatch - 1) * off_batch + int64_t(OH - 1) * off_h +
                             int64_t(OW - 1) * off_w + off_ch;
    const int64_t mask_span = has_mask
                                  ? int64_t(Nbatch - 1) * mask_batch +
                                        int64_t(OH - 1) * mask_h + int64_t(OW - 1) * mask_w +
                                        mask_ch
                                  : 0;
    const int64_t w_span = int64_t(G - 1) * w_group_step + int64_t(K - 1) * w_k_step + OCG;
    constexpr int64_t kIntMax = int64_t(1) << 30;
    if (in_span >= kIntMax || off_span >= kIntMax || mask_span >= kIntMax ||
        w_span >= kIntMax || M >= kIntMax || Nbatch * G > 65535 ||
        X.numel() >= kIntMax || in_h >= kIntMax || in_w >= kIntMax ||
        in_batch >= kIntMax || off_batch >= kIntMax || off_h >= kIntMax ||
        off_w >= kIntMax || mask_batch >= kIntMax || mask_h >= kIntMax ||
        mask_w >= kIntMax || w_k_step >= kIntMax || w_group_step >= kIntMax ||
        in_h < 0 || in_w < 0 || in_batch < 0 || off_batch < 0 || off_h < 0 ||
        off_w < 0 || out_h < 0 || out_w < 0 || out_batch < 0 || w_k_step < 0 ||
        w_group_step < 0 || Nbatch >= INT_MAX || IC >= INT_MAX || IH >= INT_MAX ||
        IW >= INT_MAX || OC >= INT_MAX || OH >= INT_MAX || OW >= INT_MAX ||
        G >= INT_MAX || ICG >= INT_MAX || OCG >= INT_MAX || K >= INT_MAX ||
        KH >= INT_MAX || KW >= INT_MAX || IC_per_og >= INT_MAX || M >= INT_MAX) {
        return Status::unsupported;
    }

    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    DcnParams p;
    p.input = X.ptr<void>();
    p.weight = W.ptr<void>();
    p.offset = off.ptr<void>();
    p.mask = has_mask ? inputs[4].ptr<void>() : nullptr;
    p.bias = has_bias ? inputs[3].ptr<void>() : nullptr;
    p.output = output.ptr<void>();

    p.batch = int(Nbatch);
    p.ic = int(IC);
    p.ih = int(IH);
    p.iw = int(IW);
    p.oc = int(OC);
    p.oh = int(OH);
    p.ow = int(OW);
    p.kh = int(KH);
    p.kw = int(KW);
    p.groups = int(G);
    p.icg = int(ICG);
    p.ocg = int(OCG);
    p.sh = int(attrs.stride[0]);
    p.sw = int(attrs.stride[1]);
    p.dh = int(attrs.dilation[0]);
    p.dw = int(attrs.dilation[1]);
    p.ph = int(pad_begin(attrs, 0));
    p.pw = int(pad_begin(attrs, 1));

    p.in_batch = in_batch;
    p.in_c = X.stride_elems(3);
    p.in_h = in_h;
    p.in_w = in_w;
    p.w_n = 1;
    p.w_ic = w_k_step;
    p.w_kh = KW * ICG * w_k_step;
    p.w_kw = ICG * w_k_step;
    p.w_k_dense = true;
    p.out_batch = out_batch;
    p.out_c = out_c;
    p.out_h = out_h;
    p.out_w = out_w;

    p.offset_groups = int(OG);
    p.ic_per_og = int(IC_per_og);
    p.off_batch = int(off_batch);
    p.off_h = int(off_h);
    p.off_w = int(off_w);
    p.mask_batch = int(mask_batch);
    p.mask_h = int(mask_h);
    p.mask_w = int(mask_w);
    p.w_group_step = int(w_group_step);
    p.w_k_step = int(w_k_step);
    p.has_mask = has_mask;

    p.epilogue = attrs.epilogue.type;
    p.ep_alpha = attrs.epilogue.alpha;
    p.ep_beta = attrs.epilogue.beta;
    p.min_clip = attrs.epilogue.min_clip;
    p.max_clip = attrs.epilogue.max_clip;
    p.qdq = make_qdq_stage(attrs.epilogue);
    p.add_to = attrs.add_to;
    p.pre_act = attrs.add_to && attrs.residual_pre_activation;
    p.k_splits = 1;

    p.epi_quant = static_cast<int>(attrs.epilogue.quant);
    p.ep_quant_scales = nullptr;
    p.ep_quant_zp = nullptr;
    p.ep_quant_count = int(attrs.epilogue.quant_param_count);

    const int64_t esz = dt == DataType::f16 ? 2 : 4;
    // The fill group width the launched tile walks: 16 channels on the f16
    // tiles, 8 on the f32 narrow tile and 4 on its 256-thread wide twin.
    const int kGroup = dt == DataType::f16 ? 16 : (p.ocg > DcnShapeF::BN ? 4 : 8);
    const auto aligned16_elems = [&](int64_t elems) { return (elems * esz) % 16 == 0; };
    p.fill_vec = p.in_c == 1 && (ICG % kGroup == 0) && aligned16_elems(in_h) &&
                 aligned16_elems(in_w) && aligned16_elems(in_batch) &&
                 (reinterpret_cast<uintptr_t>(p.input) % 16 == 0);
    p.weight_vec = aligned16_elems(w_k_step) && aligned16_elems(w_group_step) &&
                   (reinterpret_cast<uintptr_t>(p.weight) % 16 == 0);

    DeviceScratch quant_sc;
    DeviceScratch quant_zp;
    if (p.epi_quant != 0) {
        const Epilogue& ep = attrs.epilogue;
        if (ep.quant_scales != nullptr) {
            if (ep.quant_param_count > 1) {
                if (!quant_sc.stage(ep.quant_scales,
                                    ep.quant_param_count * int64_t(sizeof(float)), stream)) {
                    const Status stage_status = cuda_launch_status();
                    return is_ok(stage_status) ? Status::out_of_memory : stage_status;
                }
                p.ep_quant_scales = static_cast<const float*>(quant_sc.ptr);
            } else {
                p.ep_quant_scale0 = ep.quant_scales[0];
            }
        }
        if (ep.quant_zero_points != nullptr) {
            if (ep.quant_param_count > 1) {
                if (!quant_zp.stage(ep.quant_zero_points,
                                    ep.quant_param_count * int64_t(sizeof(int32_t)), stream)) {
                    const Status stage_status = cuda_launch_status();
                    return is_ok(stage_status) ? Status::out_of_memory : stage_status;
                }
                p.ep_quant_zp = static_cast<const int32_t*>(quant_zp.ptr);
            } else {
                p.ep_quant_zp0 = ep.quant_zero_points[0];
            }
        }
    }

    if (dt == DataType::f16) {
        launch_dcn_h<__half>(p, stream);
    } else {
        launch_dcn_f(p, stream);
    }
    return cuda_launch_status();
}

// ============================================================
// Prepacked weight
// ============================================================

Status deformable_conv2d_prepack_weight_cuda(const DeformableConv2DAttributes& attrs,
                                             const TensorView& weight, TensorView& dst,
                                             const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const DataType dt = weight.data_type();
    if (dt != DataType::f32 && dt != DataType::f16) {
        return Status::unsupported;
    }
    if (weight.rank() != 4 || weight.layout() != TensorLayout::HWIO ||
        dst.layout() != TensorLayout::PackedDeformHWIO || dst.rank() != 3 ||
        dst.data_type() != dt) {
        return Status::invalid_argument;
    }
    const int64_t KH = weight.shape(0), KW = weight.shape(1);
    const int64_t ICG = weight.shape(2), OC = weight.shape(3);
    const int64_t G = attrs.groups;
    if (G <= 0 || OC % G != 0) {
        return Status::invalid_argument;
    }
    const int64_t OCG = OC / G;
    const int64_t K = KH * KW * ICG;
    if (dst.shape(0) != G || dst.shape(1) != K || dst.shape(2) != OCG) {
        return Status::invalid_argument;
    }
    if (weight.stride_elems(3) != 1 || weight.stride_elems(1) != ICG * weight.stride_elems(2) ||
        weight.stride_elems(0) != KW * ICG * weight.stride_elems(2)) {
        return Status::unsupported;
    }
    const int64_t src_kstep = weight.stride_elems(2);
    const int64_t src_gstep = OCG;
    const int64_t dst_kstep = dst.stride_elems(1);
    const int64_t dst_gstep = dst.stride_elems(0);
    const int64_t total = G * K * OCG;
    if (total <= 0) {
        return Status::ok;
    }
    if (G > INT_MAX || K > INT_MAX || OCG > INT_MAX || src_kstep > INT_MAX ||
        src_gstep > INT_MAX || dst_kstep > INT_MAX || dst_gstep > INT_MAX ||
        total > (int64_t(1) << 40)) {
        return Status::unsupported;
    }

    const int threads = 256;
    int64_t blocks = (total + threads - 1) / threads;
    if (blocks > 65536) {
        blocks = 65536;
    }
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    if (dt == DataType::f32) {
        dcn_pack_kernel<uint32_t><<<unsigned(blocks), threads, 0, stream>>>(
            static_cast<const uint32_t*>(weight.ptr<void>()),
            static_cast<uint32_t*>(dst.ptr<void>()), total, int(K), int(OCG), int(src_kstep),
            int(src_gstep), int(dst_kstep), int(dst_gstep));
    } else {
        dcn_pack_kernel<uint16_t><<<unsigned(blocks), threads, 0, stream>>>(
            static_cast<const uint16_t*>(weight.ptr<void>()),
            static_cast<uint16_t*>(dst.ptr<void>()), total, int(K), int(OCG), int(src_kstep),
            int(src_gstep), int(dst_kstep), int(dst_gstep));
    }
    return cuda_launch_status();
}

} // namespace nnops::backend::cuda
