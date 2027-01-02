/// @file depthwise_transpose_conv.cu
/// @brief CUDA depthwise transposed convolution — the class view of
///        transpose_conv_common.cuh, walked as a plain correlation.
///
/// A group of one input and one output channel has no channel axis to tile and
/// no reduction left inside a group, so the GEMM of the main TransposeConv2D
/// route has nothing to work with: it would run one column wide. The class view
/// is what that geometry wants instead. Cutting the outputs by residue class
/// removes the stride from the kernel — a class is a stride-1 correlation with a
/// flipped, cropped weight (see the header) — and nothing is left to do but
/// multiply-accumulate.
///
/// The walk lanes the channel inside a 16 B vector, so a tap is
/// one activation vector against one strided weight vector. The weight is the
/// scalar side — the weight is [C][1][KH][KW], so a channel step is w_ic
/// elements — and one output per thread is what measured fastest here: a window
/// over rows hoists `Vec` weights into a register array that ptxas then keeps in
/// local memory (a 32-128 byte stack frame on every windowed instantiation),
/// which costs more than the loads it saves.
///
/// On the float path the other lever the CPU route has is not here: the weight
/// is read in place. Its [C][1][KH][KW] order costs a strided load per tap, but
/// a per-call [KH][KW][C] repack plus its launch does not pay for itself on
/// kernels this short.
///
/// A geometry the 16 B lane cannot take — a channel count the
/// vector does not divide, or a row it cannot align to — falls to a second
/// script, one output element per thread with the channel innermost (which is
/// the coalesced order on that layout) and the tap search written out the way
/// the CPU's is. It is a fallback, not a route: nothing picks it on a shape the
/// lane can already do.
///
/// f32, f16 and bf16 on the float path. The quantized route sits after its
/// operator entry: an s8 weight (raw, packed per call into [tap][C] in the
/// workspace), an s8/u8 activation or an fp activation quantized on the fly,
/// and f32/f16/s8/u8 destinations; add_to is refused.

#include "transpose_conv_common.cuh"
#include "conv_i8_common.cuh"
#include "nnops/ops/depthwise_transpose_conv.hpp"

namespace nnops::backend::cuda::tconv {
namespace {

/// The vector store of one Vec-wide lane: bias, clamp, activation, as a single
/// 16 B write. add_to takes the scalar path instead, which re-reads the pixel.
template <class Elem, int Vec>
__device__ inline void dw_store(const ConvParams& p, Elem* dst, const float* acc, int c0)
{
    using V = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;
    const Elem* bias = static_cast<const Elem*>(p.bias);
    V out;
    Elem* os = reinterpret_cast<Elem*>(&out);
#pragma unroll
    for (int v = 0; v < Vec; ++v) {
        float x = acc[v];
        if (bias != nullptr) {
            x += float(bias[c0 + v]);
        }
        x = gemm_apply_qdq(p.qdq, x);
        x = fminf(fmaxf(x, p.min_clip), p.max_clip);
        x = gemm_apply_epilogue(p.epilogue, p.ep_alpha, p.ep_beta, x);
        x = epi_quant_apply(p, x, int64_t(c0) + v);
        os[v] = Elem(x);
    }
    *reinterpret_cast<V*>(dst) = out;
}

/// The straight-line store: bias already in registers, then clip and the tagged
/// activation, written as one 16 B vector.
template <class Elem, int Vec, int Epi, bool Fast>
__device__ inline void dw_store_plain(const ConvParams& p, Elem* dst, const float* acc,
                                      const float (&bv)[Vec])
{
    using V = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;
    V out;
    Elem* os = reinterpret_cast<Elem*>(&out);
#pragma unroll
    for (int v = 0; v < Vec; ++v) {
        os[v] = Elem(conv_epi::plain_value<Epi, Fast>(acc[v] + bv[v], p.min_clip, p.max_clip,
                                                      p.epilogue, p.ep_alpha, p.ep_beta));
    }
    *reinterpret_cast<V*>(dst) = out;
}

/// Depthwise on one class: one output per thread on a 16 B channel lane.
/// `SharedW` stages the class's per-block weight chunk transposed into shared
/// memory once per block, so the tap loop reads one 16 B vector a tap instead
/// of `Vec` strided scalar loads (and every y thread shares that chunk).
template <class Elem, int Vec, bool SharedW>
__global__ void dw_kernel(ConvParams pin, TClassTable tab, int th_max, int col_blocks)
{
    using V = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;
    extern __shared__ __align__(16) unsigned char dw_smem[];
    Elem* const sw = reinterpret_cast<Elem*>(dw_smem);
    const int cls = int(blockIdx.z) / col_blocks;
    const TClassGeom geom =
        tab.valid ? tab.g[cls] : tconv_geom(tconv_class(pin, cls));
    if (geom.empty) {
        return;
    }

    const ConvParams p = tconv_apply_geom(pin, geom);
    // Copied out: ConvParams is too wide to stay in registers as one object, and
    // a spilled field costs a local-memory load inside the tap loop.
    const int KH = p.kh, KW = p.kw, DH = p.dh, DW = p.dw, PH = p.ph, PW = p.pw;
    const int IH = p.ih, IW = p.iw, IN_H = p.in_h, IN_W = p.in_w;
    const int W_KH = p.w_kh, W_KW = p.w_kw, W_IC = p.w_ic;
    const int ow = (int(blockIdx.z) - cls * col_blocks) * int(blockDim.y) + int(threadIdx.y);
    const int img = int(blockIdx.x) / th_max;
    const int th = int(blockIdx.x) - img * th_max;
    const int c0 = (int(blockIdx.y) * int(blockDim.x) + int(threadIdx.x)) * Vec;
    const int blockC = int(blockDim.x) * Vec;
    if constexpr (SharedW) {
        const int c_base = int(blockIdx.y) * blockC;
        const int validC = min(blockC, p.oc - c_base);
        if (validC > 0) {
            const int taps = KH * KW;
            const int nthr = int(blockDim.x * blockDim.y);
            const int tid = int(threadIdx.y * blockDim.x + threadIdx.x);
            const Elem* w0 = static_cast<const Elem*>(p.weight) +
                             int64_t(c_base) * p.w_ic + geom.w_off;
            for (int i = tid; i < taps * validC; i += nthr) {
                const int t = i / blockC;
                const int c = i - t * blockC;
                const int kh = t / KW;
                const int kw = t - kh * KW;
                sw[t * blockC + c] =
                    w0[int64_t(c) * p.w_ic + int64_t(kh) * p.w_kh + int64_t(kw) * p.w_kw];
            }
        }
        __syncthreads();
    }
    if (th >= p.oh || ow >= p.ow || c0 >= p.oc) {
        return;
    }

    const Elem* in = static_cast<const Elem*>(p.input) + int64_t(img) * p.in_batch + c0;
    // The class starts at tap k0 of the original kernel, on both axes.
    const Elem* w = static_cast<const Elem*>(p.weight) + int64_t(c0) * p.w_ic + geom.w_off;

    // The taps walk by pointer: DW and W_KW are constants of the class, so each
    // step is one add where an index would be a 64-bit multiply.
    const int64_t in_step = int64_t(DW) * IN_W;

    float acc[Vec] = {};
    const int ih0 = th - PH;
    const int ow_in = ow - PW;
    for (int kh = 0; kh < KH; ++kh) {
        const int ih = ih0 + kh * DH;
        if (unsigned(ih) >= unsigned(IH)) {
            continue;
        }
        const Elem* xp = in + int64_t(ih) * IN_H + int64_t(ow_in) * IN_W;
        const Elem* wp = w + int64_t(kh) * W_KH;
        int iw = ow_in;
        for (int kw = 0; kw < KW; ++kw) {
            if (unsigned(iw) < unsigned(IW)) {
                const V x = *reinterpret_cast<const V*>(xp);
                const Elem* xs = reinterpret_cast<const Elem*>(&x);
                if constexpr (SharedW) {
                    const V f = *reinterpret_cast<const V*>(
                        sw + (kh * KW + kw) * blockC + int(threadIdx.x) * Vec);
                    const Elem* fs = reinterpret_cast<const Elem*>(&f);
#pragma unroll
                    for (int v = 0; v < Vec; ++v) {
                        acc[v] = fmaf(float(fs[v]), float(xs[v]), acc[v]);
                    }
                } else {
                    // Group == output channel here, so lane v's channel is c0 + v.
                    const Elem* wv = wp;
#pragma unroll
                    for (int v = 0; v < Vec; ++v) {
                        acc[v] = fmaf(float(wv[0]), float(xs[v]), acc[v]);
                        wv += W_IC;
                    }
                }
            }
            xp += in_step;
            wp += W_KW;
            iw += DW;
        }
    }

    Elem* dst = static_cast<Elem*>(p.output) + int64_t(img) * p.out_batch + geom.out_off +
                int64_t(th) * p.out_h + int64_t(ow) * p.out_w + c0;
    if (p.add_to) {
        const Elem* bias = static_cast<const Elem*>(p.bias);
        for (int v = 0; v < Vec; ++v) {
            tconv_store<Elem>(p, dst + v, acc[v], c0 + v, bias, int64_t(c0) + v);
        }
    } else if (conv_epi::plain_of(false, p.qdq, p.ep_quant)) {
        const Elem* bias = static_cast<const Elem*>(p.bias);
        float bv[Vec];
#pragma unroll
        for (int v = 0; v < Vec; ++v) {
            bv[v] = bias != nullptr ? float(bias[c0 + v]) : 0.0f;
        }
        const int tag = conv_epi::tag_of(p.epilogue);
#define NNOPS_DW_STORE(E) dw_store_plain<Elem, Vec, E, false>(p, dst, acc, bv)
        NNOPS_CONV_EPI_SWITCH(tag, NNOPS_DW_STORE);
#undef NNOPS_DW_STORE
    } else {
        dw_store<Elem, Vec>(p, dst, acc, c0);
    }
}

// ============================================================
// Launch
// ============================================================

template <class Elem>
void launch_impl(const ConvParams& p, const TClassTable& tab, int th_max, int col_blocks,
                 int by, bool shared_w, int smem_bytes, cudaStream_t stream)
{
    constexpr int Vec = 16 / int(sizeof(Elem));
    const int chunks = p.oc / Vec;
    const int bx = chunks < 32 ? chunks : 32;
    dim3 grid(unsigned(p.batch * th_max), unsigned((chunks + bx - 1) / bx),
              unsigned(p.classes * col_blocks));
    if (shared_w) {
        dw_kernel<Elem, Vec, true>
            <<<grid, dim3(bx, by), smem_bytes, stream>>>(p, tab, th_max, col_blocks);
    } else {
        dw_kernel<Elem, Vec, false>
            <<<grid, dim3(bx, by), 0, stream>>>(p, tab, th_max, col_blocks);
    }
}

template <class Elem>
bool run_impl(const ConvParams& p, int th_max, int tw_max, cudaStream_t stream)
{
    constexpr int Vec = 16 / int(sizeof(Elem));
    constexpr int64_t esz = int64_t(sizeof(Elem));
    if (p.in_c != 1 || p.out_c != 1) {
        return false;
    }
    if (p.ic % Vec != 0 || p.oc % Vec != 0) {
        return false;
    }
    if ((p.in_w * esz) % 16 != 0 || (p.out_w * esz) % 16 != 0) {
        return false;
    }
    if (reinterpret_cast<uintptr_t>(p.input) % 16 != 0) {
        return false;
    }
    if (reinterpret_cast<uintptr_t>(p.output) % 16 != 0) {
        return false;
    }
    if (int64_t(p.batch) * th_max > 0x7fffffff || p.oc > 65535) {
        return false;
    }

    const int chunks = p.oc / Vec;
    const int bx = chunks < 32 ? chunks : 32;
    const int max_by = kCudaBlockSize / bx;
    const int by = tw_max < max_by ? tw_max : max_by;
    const int col_blocks = (tw_max + by - 1) / by;
    if (int64_t(p.classes) * col_blocks > 65535) {
        return false;
    }
    const TClassTable tab = tconv_class_table(p);
    int taps_max = 0;
    if (tab.valid) {
        for (int cls = 0; cls < p.classes; ++cls) {
            const TClassGeom& g = tab.g[cls];
            if (!g.empty) {
                const int t = g.kh * g.kw;
                if (t > taps_max) {
                    taps_max = t;
                }
            }
        }
    }
    const int blockC = bx * Vec;
    const int64_t sw_bytes = int64_t(taps_max) * blockC * int64_t(sizeof(Elem));
    const bool shared_w = tab.valid && taps_max > 0 && sw_bytes <= 16384;
    launch_impl<Elem>(p, tab, th_max, col_blocks, by, shared_w,
                      shared_w ? int(sw_bytes) : 0, stream);
    return true;
}

// ============================================================
// Scalar fallback
// ============================================================

/// One output element per thread with the channel innermost, for a geometry the
/// 16 B lane declines. The tap search is the CPU's: a tap counts
/// when (o + P − k·D) divides by S and the pixel it names exists.
template <class Elem> __global__ void dw_scalar_kernel(ConvParams p)
{
    const int64_t total = int64_t(p.batch) * p.oc * p.oh * p.ow;
    const int64_t step = int64_t(blockDim.x) * gridDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
        int64_t r = i;
        const int c = int(r % p.oc);
        r /= p.oc;
        const int ow = int(r % p.ow);
        r /= p.ow;
        const int oh = int(r % p.oh);
        r /= p.oh;
        const int n = int(r);

        // The channel step is one element on this layout, as in the lane kernel.
        const Elem* in = static_cast<const Elem*>(p.input) + int64_t(n) * p.in_batch + c;
        const Elem* w = static_cast<const Elem*>(p.weight) + int64_t(c) * p.w_ic;

        float acc = 0.0f;
        for (int kh = 0; kh < p.kh; ++kh) {
            const int nh = oh + p.ph - kh * p.dh;
            if (nh < 0 || nh % p.sh != 0) {
                continue;
            }
            const int ih = nh / p.sh;
            if (ih >= p.ih) {
                continue;
            }
            const Elem* row = in + int64_t(ih) * p.in_h;
            const Elem* tap = w + int64_t(kh) * p.w_kh;
            for (int kw = 0; kw < p.kw; ++kw) {
                const int nw = ow + p.pw - kw * p.dw;
                if (nw < 0 || nw % p.sw != 0) {
                    continue;
                }
                const int iw = nw / p.sw;
                if (iw >= p.iw) {
                    continue;
                }
                acc = fmaf(float(row[int64_t(iw) * p.in_w]), float(tap[int64_t(kw) * p.w_kw]), acc);
            }
        }

        Elem* dst = static_cast<Elem*>(p.output) + int64_t(n) * p.out_batch + c +
                    int64_t(oh) * p.out_h + int64_t(ow) * p.out_w;
        tconv_store<Elem>(p, dst, acc, c, static_cast<const Elem*>(p.bias), c);
    }
}

template <class Elem> void launch_scalar(const ConvParams& p, cudaStream_t stream)
{
    const int64_t total = int64_t(p.batch) * p.oc * p.oh * p.ow;
    const int64_t blocks = (total + kCudaBlockSize - 1) / kCudaBlockSize;
    const unsigned grid = unsigned(blocks < 65535 ? blocks : 65535);
    dw_scalar_kernel<Elem><<<grid, kCudaBlockSize, 0, stream>>>(p);
}

} // namespace

bool transpose_conv2d_depthwise_cuda(const ConvParams& p, int th_max, int tw_max,
                                     DataType dtype, cudaStream_t stream)
{
    if (p.icg != 1 || p.ocg != 1) {
        return false;
    }
    if (p.batch <= 0 || th_max <= 0 || tw_max <= 0) {
        return false;
    }
    switch (dtype) {
    case DataType::f16:
        return run_impl<__half>(p, th_max, tw_max, stream);
    case DataType::bf16:
        return run_impl<__nv_bfloat16>(p, th_max, tw_max, stream);
    default:
        return run_impl<float>(p, th_max, tw_max, stream);
    }
}

} // namespace nnops::backend::cuda::tconv

namespace nnops::backend::cuda {

Status depthwise_transpose_conv_i8_cuda(const DepthwiseTransposeConv2DAttributes& attrs,
                                             TensorView& output,
                                             std::span<const TensorView> inputs,
                                             const ComputeContext& ctx);


namespace {

// ============================================================
// Quantized DepthwiseTransposeConv2D — int8 channel lanes
// ============================================================

struct DwTconvI8Geom {
    int N, IH, IW, C, OH, OW;
    int KH, KW, SH, SW, DH, DW, PH, PW;
    int gh, gw;
    int64_t in_batch, in_h, in_w, in_c;
    int64_t out_batch, out_h, out_w, out_c;
    int64_t w_kh, w_kw, w_c;
    const void* input;
    const void* weight;
    void* output;
    const void* bias;
    ConvParams epi;
    ConvI8Aux aux;
    int use_fixed_scale;
    int use_fixed_zp;
    float fixed_ws[128];
    int32_t fixed_wzp[128];
};

template <int Vec> struct DwVec;
template <> struct DwVec<16> { using T = uint4; };
template <> struct DwVec<8> { using T = uint2; };
template <> struct DwVec<4> { using T = uint32_t; };
template <> struct DwVec<1> { using T = uint8_t; };

template <class AElem, int Vec, bool Unit, bool Sym, bool K3, bool S2>
__global__ __launch_bounds__(256) void dwtconv_i8_kernel(const DwTconvI8Geom g) {
    extern __shared__ __align__(16) int32_t sw[];
    const int chunk = int(blockIdx.y) * int(blockDim.x) + int(threadIdx.x);
    const int chunks = (g.C + Vec - 1) / Vec;
    const int ow = int(blockIdx.z) * int(blockDim.y) + int(threadIdx.y);
    const bool active = chunk < chunks && ow < g.OW;
    const int row = int(blockIdx.x);
    const int n = row / g.OH;
    const int oh = row - n * g.OH;
    const int c0 = chunk * Vec;
    const int8_t* const wt = static_cast<const int8_t*>(g.weight);
    const int blk_c0 = int(blockIdx.y) * int(blockDim.x) * Vec;
    const int blk_ch = int(blockDim.x) * Vec;

    // Stage the block's centered weights in shared memory: one copy per block
    // instead of one strided byte load per lane per tap per pixel.
    {
        const int taps = g.KH * g.KW;
        const int lc0 = int(threadIdx.x) * Vec;
        const int gc0 = blk_c0 + lc0;
        for (int tap = int(threadIdx.y); tap < taps; tap += int(blockDim.y)) {
            const int kh = tap / g.KW;
            const int kw = tap - kh * g.KW;
            int32_t wvals[Vec];
#pragma unroll
            for (int v = 0; v < Vec; ++v) {
                const int gc = gc0 + v;
                int32_t wv = 0;
                if (gc < g.C) {
                    const int val = int32_t(wt[int64_t(gc) * g.w_c +
                                               int64_t(kh) * g.w_kh + int64_t(kw) * g.w_kw]);
                    const int z = g.use_fixed_zp ? g.fixed_wzp[gc] : conv_i8_w_zp(g.aux, gc);
                    wv = val - z;
                }
                wvals[v] = wv;
            }
            int32_t* const dst = sw + int64_t(tap) * blk_ch + lc0;
            if constexpr (Vec == 16) {
                *reinterpret_cast<int4*>(dst) = int4{wvals[0], wvals[1], wvals[2], wvals[3]};
                *reinterpret_cast<int4*>(dst + 4) =
                    int4{wvals[4], wvals[5], wvals[6], wvals[7]};
                *reinterpret_cast<int4*>(dst + 8) =
                    int4{wvals[8], wvals[9], wvals[10], wvals[11]};
                *reinterpret_cast<int4*>(dst + 12) =
                    int4{wvals[12], wvals[13], wvals[14], wvals[15]};
            } else if constexpr (Vec == 8) {
                *reinterpret_cast<int4*>(dst) = int4{wvals[0], wvals[1], wvals[2], wvals[3]};
                *reinterpret_cast<int4*>(dst + 4) = int4{wvals[4], wvals[5], wvals[6], wvals[7]};
            } else if constexpr (Vec == 4) {
                *reinterpret_cast<int4*>(dst) = int4{wvals[0], wvals[1], wvals[2], wvals[3]};
            } else {
                dst[0] = wvals[0];
            }
        }
    }
    __syncthreads();
    const bool ok = active && n < g.N;
    const AElem* const in = static_cast<const AElem*>(g.input) + g.in_batch * n;

    int32_t acc[Vec];
#pragma unroll
    for (int v = 0; v < Vec; ++v) {
        acc[v] = 0;
    }

    const int KH = g.KH, KW = g.KW;
    const int IH = g.IH, IW = g.IW;
    const int SH = g.SH, SW = g.SW, DH = g.DH, DW = g.DW;
    const int PH = g.PH, PW = g.PW;
    constexpr bool unit_stride = Unit;
    int kh0 = KH, kh_step = 1, kw0 = KW, kw_step = 1;
    int ih_base = 0, iw_base = 0, ih_dec = 0, iw_dec = 0;
    if constexpr (!Unit && !S2) {
        const int rh = ((oh + PH) % SH + SH) % SH;
        if (rh % g.gh == 0) {
            for (int k = 0; k < SH; ++k) {
                if ((k * DH) % SH == rh) { kh0 = k; break; }
            }
            kh_step = SH / g.gh;
            if (kh0 < KH) {
                ih_base = (oh + PH - kh0 * DH) / SH;
                ih_dec = DH / g.gh;
            }
        }
        const int rw = ((ow + PW) % SW + SW) % SW;
        if (rw % g.gw == 0) {
            for (int k = 0; k < SW; ++k) {
                if ((k * DW) % SW == rw) { kw0 = k; break; }
            }
            kw_step = SW / g.gw;
            if (kw0 < KW) {
                iw_base = (ow + PW - kw0 * DW) / SW;
                iw_dec = DW / g.gw;
            }
        }
    }

    using VT = typename DwVec<Vec>::T;
    auto load_w = [&](int tap, int32_t (&bw)[Vec]) {
        const int32_t* const wsp = sw + int64_t(tap) * blk_ch + int(threadIdx.x) * Vec;
        if constexpr (Vec == 16) {
            const int4 a = *reinterpret_cast<const int4*>(wsp);
            const int4 b = *reinterpret_cast<const int4*>(wsp + 4);
            const int4 c = *reinterpret_cast<const int4*>(wsp + 8);
            const int4 d = *reinterpret_cast<const int4*>(wsp + 12);
            bw[0] = a.x; bw[1] = a.y; bw[2] = a.z; bw[3] = a.w;
            bw[4] = b.x; bw[5] = b.y; bw[6] = b.z; bw[7] = b.w;
            bw[8] = c.x; bw[9] = c.y; bw[10] = c.z; bw[11] = c.w;
            bw[12] = d.x; bw[13] = d.y; bw[14] = d.z; bw[15] = d.w;
        } else if constexpr (Vec == 8) {
            const int4 a = *reinterpret_cast<const int4*>(wsp);
            const int4 b = *reinterpret_cast<const int4*>(wsp + 4);
            bw[0] = a.x; bw[1] = a.y; bw[2] = a.z; bw[3] = a.w;
            bw[4] = b.x; bw[5] = b.y; bw[6] = b.z; bw[7] = b.w;
        } else if constexpr (Vec == 4) {
            const int4 a = *reinterpret_cast<const int4*>(wsp);
            bw[0] = a.x; bw[1] = a.y; bw[2] = a.z; bw[3] = a.w;
        } else {
            bw[0] = wsp[0];
        }
    };
    auto tap_body = [&](int ih, int iw, const int32_t* bwv) {
        const AElem* const xp = in + int64_t(ih) * g.in_h + int64_t(iw) * g.in_w + c0;
        VT xv;
        if constexpr (Vec == 16) {
            xv = *reinterpret_cast<const uint4*>(xp);
        } else if constexpr (Vec == 8) {
            xv = *reinterpret_cast<const uint2*>(xp);
        } else if constexpr (Vec == 4) {
            xv = *reinterpret_cast<const uint32_t*>(xp);
        } else {
            xv = *reinterpret_cast<const uint8_t*>(xp);
        }
        uint32_t xw[Vec == 16 ? 4 : Vec == 8 ? 2 : 1];
        if constexpr (Vec == 16) {
            xw[0] = xv.x; xw[1] = xv.y; xw[2] = xv.z; xw[3] = xv.w;
        } else if constexpr (Vec == 8) {
            xw[0] = xv.x; xw[1] = xv.y;
        } else {
            xw[0] = uint32_t(xv);
        }
        if constexpr (Sym && std::is_same_v<AElem, uint8_t>) {
            constexpr int NWX = (Vec + 3) / 4;
#pragma unroll
            for (int q = 0; q < NWX; ++q) {
                xw[q] ^= 0x80808080u;
            }
        }
        constexpr int NW = (Vec + 3) / 4;
#pragma unroll
        for (int q = 0; q < NW; ++q) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int v = q * 4 + b;
                if (v >= Vec) {
                    continue;
                }
                if constexpr (Sym) {
                    const int32_t bx = int32_t(int8_t((xw[q] >> (8 * b)) & 0xFFu));
                    acc[v] += bx * bwv[v];
                } else {
                    int32_t bx;
                    if constexpr (std::is_same_v<AElem, uint8_t>) {
                        bx = int32_t((xw[q] >> (8 * b)) & 0xFFu);
                    } else {
                        bx = int32_t(int8_t((xw[q] >> (8 * b)) & 0xFFu));
                    }
                    acc[v] += (bx - g.aux.zp_x) * bwv[v];
                }
            }
        }
    };

    if (ok) {
    if constexpr (K3) {
        const int ih0 = oh + PH;
        const int ih1 = ih0 - DH;
        const int ih2 = ih1 - DH;
        const int iw0 = ow + PW;
        const int iw1 = iw0 - DW;
        const int iw2 = iw1 - DW;
        const bool interior =
            unsigned(ih0) < unsigned(IH) && unsigned(ih1) < unsigned(IH) &&
            unsigned(ih2) < unsigned(IH) && unsigned(iw0) < unsigned(IW) &&
            unsigned(iw1) < unsigned(IW) && unsigned(iw2) < unsigned(IW);
        if (interior) {
#pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = ih0 - kh * DH;
#pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    const int iw = iw0 - kw * DW;
                    int32_t bwv[Vec];
                    load_w(kh * 3 + kw, bwv);
                    tap_body(ih, iw, bwv);
                }
            }
        } else {
#pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = ih0 - kh * DH;
                if (unsigned(ih) >= unsigned(IH)) {
                    continue;
                }
#pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    const int iw = iw0 - kw * DW;
                    if (unsigned(iw) >= unsigned(IW)) {
                        continue;
                    }
                    int32_t bwv[Vec];
                    load_w(kh * 3 + kw, bwv);
                    tap_body(ih, iw, bwv);
                }
            }
        }
    } else if constexpr (S2) {
        const int rh = ((oh + PH) % 2 + 2) % 2;
        const int rw = ((ow + PW) % 2 + 2) % 2;
        int ih = (oh + PH - rh) >> 1;
#pragma unroll
        for (int th = 0; th < 2; ++th) {
            const int kh = rh + 2 * th;
            if (kh < 3 && unsigned(ih) < unsigned(IH)) {
                int iw = (ow + PW - rw) >> 1;
#pragma unroll
                for (int tw = 0; tw < 2; ++tw) {
                    const int kw = rw + 2 * tw;
                    if (kw < 3 && unsigned(iw) < unsigned(IW)) {
                        int32_t bwv[Vec];
                        load_w(kh * 3 + kw, bwv);
                        tap_body(ih, iw, bwv);
                    }
                    iw -= 1;
                }
            }
            ih -= 1;
        }
    } else {
        if constexpr (Unit) {
            for (int kh = kh0; kh < KH; kh += kh_step) {
                const int nh = oh + PH - kh * DH;
                if (nh < 0 || nh >= IH) {
                    continue;
                }
                for (int kw = kw0; kw < KW; kw += kw_step) {
                    const int nw = ow + PW - kw * DW;
                    if (nw < 0 || nw >= IW) {
                        continue;
                    }
                    int32_t bwv[Vec];
                    load_w(kh * g.KW + kw, bwv);
                    tap_body(nh, nw, bwv);
                }
            }
        } else {
            int ih = ih_base;
            for (int kh = kh0; kh < KH; kh += kh_step, ih -= ih_dec) {
                if (ih < 0 || ih >= IH) {
                    continue;
                }
                int iw = iw_base;
                for (int kw = kw0; kw < KW; kw += kw_step, iw -= iw_dec) {
                    if (iw < 0 || iw >= IW) {
                        continue;
                    }
                    int32_t bwv[Vec];
                    load_w(kh * g.KW + kw, bwv);
                    tap_body(ih, iw, bwv);
                }
            }
        }
    }
    }

    if (!ok) {
        return;
    }

    const int64_t esz = g.aux.out_kind == 0 ? 4 : (g.aux.out_kind == 1 ? 2 : 1);
    char* const obase_p = static_cast<char*>(g.output) +
                          (int64_t(n) * g.out_batch + int64_t(oh) * g.out_h +
                           int64_t(ow) * g.out_w + int64_t(c0) * g.out_c) * esz;
    const bool has_bias = g.bias != nullptr;
    const bool relu = g.epi.epilogue == EpilogueActivateType::Relu;
    const int out_kind = g.aux.out_kind;
    if (out_kind == 2 || out_kind == 3) {
        uint32_t words[Vec == 16 ? 4 : Vec == 8 ? 2 : 1] = {};
#pragma unroll
        for (int v = 0; v < Vec; ++v) {
            const int c = c0 + v;
            const float sw = g.use_fixed_scale ? g.fixed_ws[c] : conv_i8_w_scale(g.aux, c);
            const int32_t code = conv_i8_int_code(g.aux, acc[v], sw, g.bias, c, has_bias, relu);
            words[v >> 2] |= uint32_t(uint8_t(code)) << (8 * (v & 3));
        }
        if constexpr (Vec == 16) {
            *reinterpret_cast<uint4*>(obase_p) = uint4{words[0], words[1], words[2], words[3]};
        } else if constexpr (Vec == 8) {
            *reinterpret_cast<uint2*>(obase_p) = uint2{words[0], words[1]};
        } else if constexpr (Vec == 4) {
            *reinterpret_cast<uint32_t*>(obase_p) = words[0];
        } else {
            *reinterpret_cast<uint8_t*>(obase_p) = uint8_t(words[0]);
        }
    } else if (out_kind == 1) {
        if constexpr (Vec == 1) {
            const int c = c0;
            const float sw = g.use_fixed_scale ? g.fixed_ws[c] : conv_i8_w_scale(g.aux, c);
            const float f = conv_i8_fp_value(g.epi, g.aux, acc[0], sw, g.bias, c, has_bias);
            *reinterpret_cast<uint16_t*>(obase_p) = __half_as_ushort(__float2half(f));
        } else {
            uint32_t words[(Vec + 1) / 2] = {};
#pragma unroll
            for (int v = 0; v < Vec; ++v) {
                const int c = c0 + v;
                const float sw = g.use_fixed_scale ? g.fixed_ws[c] : conv_i8_w_scale(g.aux, c);
                const float f = conv_i8_fp_value(g.epi, g.aux, acc[v], sw, g.bias, c, has_bias);
                const uint32_t hb = uint32_t(__half_as_ushort(__float2half(f)));
                words[v >> 1] |= hb << (16 * (v & 1));
            }
            if constexpr (Vec == 16) {
                *reinterpret_cast<uint4*>(obase_p) = uint4{words[0], words[1], words[2], words[3]};
                *reinterpret_cast<uint4*>(obase_p + 16) =
                    uint4{words[4], words[5], words[6], words[7]};
            } else if constexpr (Vec == 8) {
                *reinterpret_cast<uint4*>(obase_p) = uint4{words[0], words[1], words[2], words[3]};
            } else if constexpr (Vec == 4) {
                *reinterpret_cast<uint2*>(obase_p) = uint2{words[0], words[1]};
            }
        }
    } else {
        if constexpr (Vec >= 4) {
#pragma unroll
            for (int base = 0; base < Vec; base += 4) {
                float vals[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v = base + i;
                    if (v < Vec) {
                        const int c = c0 + v;
                        const float sw =
                            g.use_fixed_scale ? g.fixed_ws[c] : conv_i8_w_scale(g.aux, c);
                        vals[i] = conv_i8_fp_value(g.epi, g.aux, acc[v], sw, g.bias, c,
                                                   has_bias);
                    } else {
                        vals[i] = 0.0f;
                    }
                }
                if (base + 4 <= Vec) {
                    *reinterpret_cast<float4*>(obase_p + int64_t(base) * 4) =
                        make_float4(vals[0], vals[1], vals[2], vals[3]);
                }
            }
        } else {
            const int c = c0;
            const float sw = g.use_fixed_scale ? g.fixed_ws[c] : conv_i8_w_scale(g.aux, c);
            const float f = conv_i8_fp_value(g.epi, g.aux, acc[0], sw, g.bias, c, has_bias);
            *reinterpret_cast<float*>(obase_p) = f;
        }
    }
}

__global__ void dwtconv_i8_pack_weight_kernel(const int8_t* __restrict__ src,
                                              int8_t* __restrict__ dst, int C, int KH, int KW,
                                              int64_t skh, int64_t skw, int64_t sc) {
    const int64_t total = int64_t(KH) * KW * C;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int c = int(i % C);
        int64_t r = i / C;
        const int kw = int(r % KW);
        const int kh = int(r / KW);
        dst[i] = src[int64_t(kh) * skh + int64_t(kw) * skw + int64_t(c) * sc];
    }
}

} // anonymous namespace

Status depthwise_transpose_conv_cuda(const DepthwiseTransposeConv2DAttributes& attrs,
                                     TensorView& output, std::span<const TensorView> inputs,
                                     const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;

    if (wgt.data_type() == DataType::s8) {
        return depthwise_transpose_conv_i8_cuda(attrs, output, inputs, ctx);
    }
    const DataType dt = act.data_type();
    if ((dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) ||
        wgt.data_type() != dt || output.data_type() != dt) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }

    if (!is_channel_last(act.layout()) || !is_channel_last(output.layout())) {
        return Status::unsupported;
    }
    const int64_t ch = act.shape(3);
    if (ch <= 0 || output.shape(3) != ch) {
        return Status::unsupported;
    }

    tconv::ConvParams p;
    p.batch = int(act.shape(0));
    p.ic = int(ch);
    p.ih = int(act.shape(1));
    p.iw = int(act.shape(2));
    p.oc = p.ic;
    p.oh = int(output.shape(1));
    p.ow = int(output.shape(2));
    p.groups = p.ic;
    p.icg = 1;
    p.ocg = 1;

    p.kh = int(attrs.kernel_size[0]);
    p.kw = int(attrs.kernel_size[1]);
    p.sh = int(attrs.stride[0]);
    p.sw = int(attrs.stride[1]);
    p.dh = int(attrs.dilation[0]);
    p.dw = int(attrs.dilation[1]);
    p.ph = int(attrs.padding[0]);
    p.pw = int(attrs.padding[1]);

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

    // The kernels address the weight by these three strides alone, so both
    // accepted forms are read in place — [C][1][KH][KW], and the per-tap
    // [KH][KW][C] an NHWC activation may carry.
    if (wgt.rank() == 3) {
        p.w_kh = wgt.stride_elems(0);
        p.w_kw = wgt.stride_elems(1);
        p.w_ic = wgt.stride_elems(2);
    } else {
        p.w_ic = wgt.stride_elems(0);
        p.w_kh = wgt.stride_elems(2);
        p.w_kw = wgt.stride_elems(3);
    }

    p.epilogue = attrs.epilogue.type;
    p.ep_alpha = attrs.epilogue.alpha;
    p.ep_beta = attrs.epilogue.beta;
    p.min_clip = attrs.epilogue.min_clip;
    p.max_clip = attrs.epilogue.max_clip;
    p.qdq = make_qdq_stage(attrs.epilogue);
    p.add_to = attrs.add_to;
    p.pre_act = attrs.add_to && attrs.residual_pre_activation;
    p.classes = p.sh * p.sw;

    const int th_max = (p.oh + p.sh - 1) / p.sh;
    const int tw_max = (p.ow + p.sw - 1) / p.sw;
    const bool half_elem = (dt != DataType::f32);
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    DeviceScratch quant_sc, quant_zp;
    const Status qst = stage_epi_quant(attrs.epilogue, p, stream, quant_sc, quant_zp);
    if (!is_ok(qst)) {
        return qst;
    }

    if (!tconv::transpose_conv2d_depthwise_cuda(p, th_max, tw_max, dt, stream)) {
        // The class view declines a geometry or a grid it cannot hold; the
        // scalar script still covers it.
        if (dt == DataType::bf16) {
            tconv::launch_scalar<__nv_bfloat16>(p, stream);
        } else if (half_elem) {
            tconv::launch_scalar<__half>(p, stream);
        } else {
            tconv::launch_scalar<float>(p, stream);
        }
    }
    return cuda_launch_status();
}


namespace {

Status depthwise_transpose_conv_i8_cuda_impl(const DepthwiseTransposeConv2DAttributes& attrs,
                                             TensorView& output,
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
    if (wgt.data_type() != DataType::s8) {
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
    if (act.rank() != 4 || output.rank() != 4) {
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
    const int C = int(act.shape(3));
    const int OH = int(output.shape(1));
    const int OW = int(output.shape(2));
    if (C <= 0 || output.shape(3) != C) {
        return Status::unsupported;
    }
    const int KH = int(attrs.kernel_size[0]);
    const int KW = int(attrs.kernel_size[1]);
    if (KH <= 0 || KW <= 0) {
        return Status::unsupported;
    }
    if (wgt.rank() != 3 && wgt.rank() != 4) {
        return Status::unsupported;
    }
    int64_t w_kh, w_kw, w_c;
    if (wgt.rank() == 3) {
        w_kh = wgt.stride_elems(0);
        w_kw = wgt.stride_elems(1);
        w_c = wgt.stride_elems(2);
    } else {
        w_c = wgt.stride_elems(0);
        w_kh = wgt.stride_elems(2);
        w_kw = wgt.stride_elems(3);
    }

    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    DeviceWorkspace act_ws, pack_ws, arr_ws;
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
        in_batch = int64_t(IH) * IW * C;
        in_h = int64_t(IW) * C;
        in_w = C;
        in_c = 1;
    }

    void* w_dev = const_cast<void*>(wgt.ptr<void>());

    const QuantParams& qw = wgt.quant_params();
    const bool fixed_params = C <= 128;
    const float* d_sc = nullptr;
    const int32_t* d_zp = nullptr;
    if (!fixed_params) {
        const int64_t arr_bytes =
            ((qw.scale_data != nullptr ? int64_t(C) * 4 : 0) + 15) / 16 * 16 +
            ((qw.zero_point_data != nullptr ? int64_t(C) * 4 : 0) + 15) / 16 * 16;
        if (arr_bytes > 0) {
            arr_ws = workspace_alloc(arr_bytes, stream);
            if (arr_ws.ptr == nullptr) {
                workspace_free(pack_ws, stream);
                workspace_free(act_ws, stream);
                return Status::out_of_memory;
            }
            char* ap = static_cast<char*>(arr_ws.ptr);
            int64_t cur = 0;
            if (qw.scale_data != nullptr) {
                cudaMemcpyAsync(ap + cur, qw.scale_data, size_t(C) * 4, cudaMemcpyHostToDevice,
                                stream);
                d_sc = reinterpret_cast<const float*>(ap + cur);
                cur += (int64_t(C) * 4 + 15) / 16 * 16;
            }
            if (qw.zero_point_data != nullptr) {
                cudaMemcpyAsync(ap + cur, qw.zero_point_data, size_t(C) * 4,
                                cudaMemcpyHostToDevice, stream);
                d_zp = reinterpret_cast<const int32_t*>(ap + cur);
            }
        }
    }

    DwTconvI8Geom g{};
    g.N = N; g.IH = IH; g.IW = IW; g.C = C; g.OH = OH; g.OW = OW;
    g.KH = KH; g.KW = KW;
    g.SH = int(attrs.stride[0]); g.SW = int(attrs.stride[1]);
    g.DH = int(attrs.dilation[0]); g.DW = int(attrs.dilation[1]);
    g.PH = int(attrs.padding[0]); g.PW = int(attrs.padding[1]);
    auto gcd_i = [](int a, int b) { while (b != 0) { const int t = a % b; a = b; b = t; } return a; };
    g.gh = gcd_i(g.DH, g.SH);
    g.gw = gcd_i(g.DW, g.SW);
    g.in_batch = in_batch; g.in_h = in_h; g.in_w = in_w; g.in_c = in_c;
    g.out_batch = output.stride_elems(0);
    g.out_h = output.stride_elems(1);
    g.out_w = output.stride_elems(2);
    g.out_c = output.stride_elems(3);
    g.w_kh = w_kh; g.w_kw = w_kw; g.w_c = w_c;
    g.input = a_dev;
    g.weight = w_dev;
    g.output = output.ptr<void>();
    g.bias = bias != nullptr ? bias->ptr<void>() : nullptr;
    if (fixed_params) {
        for (int c = 0; c < C; ++c) {
            g.fixed_ws[c] = qw.scale_data != nullptr ? qw.scale_data[c] : qw.scale;
            g.fixed_wzp[c] = qw.zero_point_data != nullptr ? qw.zero_point_data[c] : qw.zero_point;
        }
        g.use_fixed_scale = 1;
        g.use_fixed_zp = 1;
    } else {
        g.use_fixed_scale = 0;
        g.use_fixed_zp = 0;
    }

    ConvI8Aux ax{};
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
    g.aux = ax;
    g.epi.epilogue = attrs.epilogue.type;
    g.epi.ep_alpha = attrs.epilogue.alpha;
    g.epi.ep_beta = attrs.epilogue.beta;
    g.epi.min_clip = attrs.epilogue.min_clip;
    g.epi.max_clip = attrs.epilogue.max_clip;
    g.epi.qdq = make_qdq_stage(attrs.epilogue);
    g.epi.add_to = false;
    g.epi.pre_act = false;
    g.epi.ep_quant = EpilogueQuantType::None;
    DeviceScratch quant_sc, quant_zp;
    const Status qst = stage_epi_quant(attrs.epilogue, g.epi, stream, quant_sc, quant_zp);
    if (!is_ok(qst)) {
        workspace_free(arr_ws, stream);
        workspace_free(pack_ws, stream);
        workspace_free(act_ws, stream);
        return qst;
    }

    auto pick_vec = [&](int v) {
        if (C % v != 0) {
            return false;
        }
        if (in_c != 1 || g.out_c != 1) {
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(a_dev) % unsigned(v)) != 0) {
            return false;
        }
        if ((in_w % v) != 0 || (in_h % v) != 0) {
            return false;
        }
        if (g.out_c != 1) {
            return false;
        }
        const int64_t out_esz = odt == DataType::f32 ? 4 : (odt == DataType::f16 ? 2 : 1);
        if ((reinterpret_cast<uintptr_t>(output.ptr<void>()) % 16u) != 0) {
            return false;
        }
        if ((g.out_w % v) != 0 || (g.out_h % v) != 0) {
            return false;
        }
        if ((int64_t(v) * out_esz % 16) != 0 && v >= 4) {
            // small vectors still only need natural alignment
            if ((reinterpret_cast<uintptr_t>(output.ptr<void>()) % unsigned(v * out_esz)) != 0) {
                return false;
            }
        }
        return true;
    };
    int vec = 1;
    if (pick_vec(8)) {
        vec = 8;
    } else if (pick_vec(4)) {
        vec = 4;
    }
    const int chunks = C / vec;
    const int bx = chunks < 32 ? chunks : 32;
    const bool unit_stride = (g.SH == 1 && g.SW == 1);
    const bool k3 = unit_stride && KH == 3 && KW == 3;
    const bool s2 = !unit_stride && g.SH == 2 && g.SW == 2 && g.DH == 1 && g.DW == 1 &&
                    KH == 3 && KW == 3;
    const int max_by = 256 / bx > 0 ? 256 / bx : 1;
    const int by = OW < max_by ? OW : max_by;
    const int ppb = by;
    const int col_blocks = (OW + ppb - 1) / ppb;
    if (int64_t(N) * OH > 0x7fffffff || col_blocks > 65535 || C > 65535) {
        workspace_free(arr_ws, stream);
        workspace_free(pack_ws, stream);
        workspace_free(act_ws, stream);
        return Status::unsupported;
    }
    if (bx <= 0 || by <= 0 || ppb <= 0) {
        workspace_free(arr_ws, stream);
        workspace_free(pack_ws, stream);
        workspace_free(act_ws, stream);
        return Status::unsupported;
    }
    const dim3 grid(unsigned(N * OH), unsigned((chunks + bx - 1) / bx), unsigned(col_blocks));
    const dim3 block(unsigned(bx), unsigned(by), 1);
    int64_t smem_bytes =
        int64_t(KH) * KW * (int64_t(bx) * vec) * int64_t(sizeof(int32_t));
    if (smem_bytes > 48 * 1024) {
        workspace_free(arr_ws, stream);
        workspace_free(pack_ws, stream);
        workspace_free(act_ws, stream);
        return Status::unsupported;
    }
    const bool sym = (a_u8 && zp_x == 128) || (!a_u8 && zp_x == 0);
    auto launch = [&](auto tag_a, auto vec_tag) {
        using AElem = decltype(tag_a);
        constexpr int V = decltype(vec_tag)::value;
        const size_t smem = static_cast<size_t>(smem_bytes);
        if (k3) {
            if (sym) dwtconv_i8_kernel<AElem, V, true, true, true, false><<<grid, block, smem, stream>>>(g);
            else dwtconv_i8_kernel<AElem, V, true, false, true, false><<<grid, block, smem, stream>>>(g);
        } else if (s2) {
            if (sym) dwtconv_i8_kernel<AElem, V, false, true, false, true><<<grid, block, smem, stream>>>(g);
            else dwtconv_i8_kernel<AElem, V, false, false, false, true><<<grid, block, smem, stream>>>(g);
        } else if (unit_stride) {
            if (sym) dwtconv_i8_kernel<AElem, V, true, true, false, false><<<grid, block, smem, stream>>>(g);
            else dwtconv_i8_kernel<AElem, V, true, false, false, false><<<grid, block, smem, stream>>>(g);
        } else {
            if (sym) dwtconv_i8_kernel<AElem, V, false, true, false, false><<<grid, block, smem, stream>>>(g);
            else dwtconv_i8_kernel<AElem, V, false, false, false, false><<<grid, block, smem, stream>>>(g);
        }
    };
    const int vsel = vec;
    if (a_u8) {
        if (vsel == 8) launch(uint8_t{}, std::integral_constant<int, 8>{});
        else if (vsel == 4) launch(uint8_t{}, std::integral_constant<int, 4>{});
        else launch(uint8_t{}, std::integral_constant<int, 1>{});
    } else {
        if (vsel == 8) launch(int8_t{}, std::integral_constant<int, 8>{});
        else if (vsel == 4) launch(int8_t{}, std::integral_constant<int, 4>{});
        else launch(int8_t{}, std::integral_constant<int, 1>{});
    }
    const Status st = cuda_launch_status();
    workspace_free(arr_ws, stream);
    workspace_free(pack_ws, stream);
    workspace_free(act_ws, stream);
    return st;
}

} // anonymous namespace

Status depthwise_transpose_conv_i8_cuda(const DepthwiseTransposeConv2DAttributes& attrs,
                                        TensorView& output,
                                        std::span<const TensorView> inputs,
                                        const ComputeContext& ctx) {
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    return depthwise_transpose_conv_i8_cuda_impl(attrs, output, inputs, ctx);
}

} // namespace nnops::backend::cuda
