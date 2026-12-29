/// @file depthwise_transpose_conv3d.cu
/// @brief CUDA depthwise transposed 3-D convolution — one channel a group on
///        both sides, walked as a per-channel correlation.
///
/// TransposeConv3D's implicit GEMM (transpose_conv3d.cu) has nothing to tile
/// here: a group is one input and one output channel, so the reduction is the
/// tap list alone and the tile runs one live column of its 64. That measured
/// 32 GFLOPS on a 2x upsampling — 0.7 ms for arithmetic worth microseconds.
///
/// What the geometry wants instead is the channel in the vector lane. NDHWC
/// keeps a channel run contiguous, so a thread owns 16 B of channels of one
/// output voxel and a tap is one vector load of the activation against one of
/// the weight. The operator's weight order [C][1][KD][KH][KW] puts the tap axes
/// under the channel, so a tap's channel run is a stride; one transposed copy
/// into the workspace — [tap][C], the shape a 16 B load wants — is made per call,
/// the same way transpose_conv3d.cu packs its own weight (and for the same
/// reason: eight strided scalar loads against one vector load).
///
/// The stride is what makes the tap *search* the cost rather than the MACs.
/// `o + p − k·d` has to divide by the stride, and a modulo by a runtime value is
/// a twenty-instruction sequence. So the block builds three tables once: one
/// output row a block means the depth and height indices are block constants,
/// and the width axis varies with the thread, so its table is keyed by the
/// residue `(o + p) mod stride` and carries the quotient's *delta* — the thread
/// adds its own quotient, which is one division for the whole row.
///
/// A geometry the 16 B lane cannot take — a channel count the vector does not
/// divide, an unpitched row, an axis longer than the tables — falls to a scalar
/// kernel, one output element a thread with the tap search written out the way
/// the CPU's is. It is a fallback, not a route: nothing picks it on a shape the
/// lane can already do.

#include "conv3d_common.cuh"
#include "../matmul/gemm_common.cuh" // the workspace the packed weight lives in

#include <algorithm>
#include <climits>
#include <cstdio>

namespace nnops::backend::cuda::conv3d {
namespace {

/// The taps one axis' table holds, and the residue classes the width table
/// holds on a row. A kernel on one axis longer than 32 taps falls back.
constexpr int kD3AxisMax = 32;
constexpr int kD3StrideMax = 16;
/// A width-table entry that names no tap.
constexpr int kD3None = INT_MIN;

/// bias, clamp, activation, residual — as one 16 B store. The residual's two
/// orders differ only in where the old value is added.
template <class Elem, int Vec>
__device__ __forceinline__ void d3_store(const C3Params& p, Elem* dst, const float* acc,
                                         int c0)
{
    using V = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;
    const Elem* bias = static_cast<const Elem*>(p.bias);
    V out;
    Elem* os = reinterpret_cast<Elem*>(&out);
#pragma unroll
    for (int v = 0; v < Vec; ++v) {
        float x = acc[v];
        if (bias != nullptr) {
            x += s_load(bias + c0 + v);
        }
        // The old value is read a lane at a time rather than as one vector:
        // taking a vector's address here would put the accumulate in local
        // memory, and this is the one path that reads it at all.
        if (p.add_to && p.pre_act) {
            x += s_load(dst + v);
        }
        x = gemm_apply_qdq(p.qdq, x);
        x = fminf(fmaxf(x, p.min_clip), p.max_clip);
        x = gemm_apply_activation(p.ep, p.ep_alpha, p.ep_beta, x);
        x = epi_quant_apply(p, x, int64_t(c0) + v);
        if (p.add_to && !p.pre_act) {
            x += s_load(dst + v);
        }
        s_store(os + v, x);
    }
    *reinterpret_cast<V*>(dst) = out;
}

/// One output voxel row per block, a thread holding one 16 B channel run of one
/// voxel. `blockIdx.z` is (batch, depth) and `blockIdx.y` the height index;
/// `blockIdx.x` packs the channel-chunk group and the row's width tile.
template <class Elem, int Vec>
__global__ void dw3_kernel(C3Params p, int ow_blocks)
{
    __shared__ int sd_of[kD3AxisMax];
    __shared__ int sh_of[kD3AxisMax];
    __shared__ int sw_tab[kD3StrideMax * 16];

    const int tid = int(threadIdx.y * blockDim.x + threadIdx.x);
    const int nthr = int(blockDim.x * blockDim.y);
    const int od = int(blockIdx.z) % p.od;
    const int img = int(blockIdx.z) / p.od;
    const int oh = int(blockIdx.y);

    // The depth and height tables: block constants, so their quotients are
    // computed once here rather than once a thread.
    const int d0 = od + p.pd;
    for (int k = tid; k < p.kd; k += nthr) {
        const int n = d0 - k * p.dd;
        const int src = n % p.sd == 0 ? n / p.sd : -1;
        sd_of[k] = unsigned(src) < unsigned(p.id) ? src : -1;
    }
    const int h0 = oh + p.ph;
    for (int k = tid; k < p.kh; k += nthr) {
        const int n = h0 - k * p.dh;
        const int src = n % p.sh == 0 ? n / p.sh : -1;
        sh_of[k] = unsigned(src) < unsigned(p.ih) ? src : -1;
    }
    // The width table: (residue, tap) is the quotient of the head's remainder,
    // which the thread adds to its own quotient of the voxel.
    for (int i = tid; i < p.sw * p.kw; i += nthr) {
        const int r = i / p.kw;
        const int k = i - r * p.kw;
        const int n = r + p.pw - k * p.dw;
        sw_tab[i] = n % p.sw == 0 ? n / p.sw : kD3None;
    }
    __syncthreads();

    const int cg = int(blockIdx.x) / ow_blocks;
    const int ow = (int(blockIdx.x) - cg * ow_blocks) * int(blockDim.y) + int(threadIdx.y);
    const int c0 = (cg * int(blockDim.x) + int(threadIdx.x)) * Vec;
    if (c0 >= p.ic || ow >= p.ow) {
        return;
    }

    const int64_t in_d = p.in_d, in_h = p.in_h, in_w = p.in_w;
    const Elem* in = static_cast<const Elem*>(p.in) + int64_t(img) * p.in_batch + c0;
    const Elem* w = static_cast<const Elem*>(p.w) + c0;
    const int nw = ow / p.sw;
    const int* wt = &sw_tab[(ow - nw * p.sw) * p.kw];

    float acc[Vec] = {};
    for (int kd = 0; kd < p.kd; ++kd) {
        const int sd = sd_of[kd];
        if (sd < 0) {
            continue;
        }
        const int64_t pbase = sd * in_d;
        const Elem* wp = w + (int64_t(kd) * p.kh * p.kw) * p.ic;
        for (int kh = 0; kh < p.kh; ++kh) {
            const int sh = sh_of[kh];
            if (sh < 0) {
                continue;
            }
            const Elem* xp = in + pbase + sh * in_h;
            const Elem* wtap = wp + (int64_t(kh) * p.kw) * p.ic;
            for (int kw = 0; kw < p.kw; ++kw) {
                const int dv = wt[kw];
                const int iw = nw + dv;
                if (dv == kD3None || unsigned(iw) >= unsigned(p.iw)) {
                    continue;
                }
                // One activation vector against one weight vector. The tap's
                // channel run is contiguous on both sides.
                using V = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;
                const V x = *reinterpret_cast<const V*>(xp + iw * in_w);
                const V f = *reinterpret_cast<const V*>(wtap + int64_t(kw) * p.ic);
                const Elem* xs = reinterpret_cast<const Elem*>(&x);
                const Elem* fs = reinterpret_cast<const Elem*>(&f);
#pragma unroll
                for (int v = 0; v < Vec; ++v) {
                    acc[v] = fmaf(s_load(fs + v), s_load(xs + v), acc[v]);
                }
            }
        }
    }

    Elem* dst = static_cast<Elem*>(p.out) + int64_t(img) * p.out_batch + od * p.out_d +
                oh * p.out_h + ow * p.out_w + c0;
    d3_store<Elem, Vec>(p, dst, acc, c0);
}

/// One output element a thread, channel innermost — the coalesced order on this
/// layout — for a geometry the 16 B lane declines. The tap search is the CPU's:
/// a tap counts when (o + P − k·D) divides by S and the voxel it names exists.
template <class Elem>
__global__ void dw3_scalar_kernel(C3Params p, int64_t total)
{
    const int64_t step = int64_t(blockDim.x) * gridDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
        int64_t r = i;
        const int c = int(r % p.oc);
        r /= p.oc;
        const int ow = int(r % p.ow);
        r /= p.ow;
        const int oh = int(r % p.oh);
        r /= p.oh;
        const int od = int(r % p.od);
        const int img = int(r / p.od);

        const Elem* w = static_cast<const Elem*>(p.w) + int64_t(c) * p.w_ic;
        float acc = 0.0f;
        for (int kd = 0; kd < p.kd; ++kd) {
            const int nd = od + p.pd - kd * p.dd;
            if (nd < 0 || nd % p.sd != 0) {
                continue;
            }
            const int id = nd / p.sd;
            if (unsigned(id) >= unsigned(p.id)) {
                continue;
            }
            const Elem* xd = static_cast<const Elem*>(p.in) + int64_t(img) * p.in_batch +
                             int64_t(id) * p.in_d + int64_t(c) * p.in_c;
            for (int kh = 0; kh < p.kh; ++kh) {
                const int nh = oh + p.ph - kh * p.dh;
                if (nh < 0 || nh % p.sh != 0) {
                    continue;
                }
                const int ih = nh / p.sh;
                if (unsigned(ih) >= unsigned(p.ih)) {
                    continue;
                }
                for (int kw = 0; kw < p.kw; ++kw) {
                    const int nw = ow + p.pw - kw * p.dw;
                    if (nw < 0 || nw % p.sw != 0) {
                        continue;
                    }
                    const int iw = nw / p.sw;
                    if (unsigned(iw) >= unsigned(p.iw)) {
                        continue;
                    }
                    const Elem* x = xd + int64_t(ih) * p.in_h + int64_t(iw) * p.in_w;
                    const Elem* wv = w + int64_t(kd) * p.w_kd + int64_t(kh) * p.w_kh +
                                     int64_t(kw) * p.w_kw;
                    acc = fmaf(s_load(wv), s_load(x), acc);
                }
            }
        }

        Elem* dst = static_cast<Elem*>(p.out) + int64_t(img) * p.out_batch +
                    int64_t(od) * p.out_d + int64_t(oh) * p.out_h + int64_t(ow) * p.out_w +
                    int64_t(c) * p.out_c;
        float v = acc;
        const Elem* bias = static_cast<const Elem*>(p.bias);
        if (bias != nullptr) {
            v += s_load(bias + c);
        }
        if (p.add_to && p.pre_act) {
            v += s_load(dst);
        }
        v = gemm_apply_qdq(p.qdq, v);
        v = fminf(fmaxf(v, p.min_clip), p.max_clip);
        v = gemm_apply_activation(p.ep, p.ep_alpha, p.ep_beta, v);
        v = epi_quant_apply(p, v, c);
        if (p.add_to && !p.pre_act) {
            v += s_load(dst);
        }
        s_store(dst, v);
    }
}

/// [C][1][KD][KH][KW] → [tap][C], so a tap's channel run is one 16 B load. The
/// source's channel step is the weight's IC stride, which is the tap list.
template <class Elem, int THREADS>
__global__ void dw3_pack_kernel(const Elem* src, Elem* dst, C3Params p)
{
    using V = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;
    constexpr int Vec = 16 / int(sizeof(Elem));
    const int taps = p.kd * p.kh * p.kw;
    const int nch = (p.ic + Vec - 1) / Vec;
    const int64_t total = int64_t(taps) * nch;
    for (int64_t i = int64_t(blockIdx.x) * THREADS + threadIdx.x; i < total;
         i += int64_t(gridDim.x) * THREADS) {
        const int tap = int(i / nch);
        const int c = int(i - int64_t(tap) * nch) * Vec;

        const int kd = tap / (p.kh * p.kw);
        const int rh = tap - kd * p.kh * p.kw;
        const int kh = rh / p.kw;
        const int kw = rh - kh * p.kw;
        const int64_t so = int64_t(c) * p.w_ic + int64_t(kd) * p.w_kd +
                           int64_t(kh) * p.w_kh + int64_t(kw) * p.w_kw;
        Elem* d = dst + int64_t(tap) * p.ic + c;
        if (c + Vec <= p.ic) {
            V v;
            Elem* e = reinterpret_cast<Elem*>(&v);
#pragma unroll
            for (int j = 0; j < Vec; ++j) {
                e[j] = src[so + int64_t(j) * p.w_ic];
            }
            *reinterpret_cast<V*>(d) = v;
        } else {
            for (int j = 0; c + j < p.ic; ++j) {
                d[j] = src[so + int64_t(j) * p.w_ic];
            }
        }
    }
}

template <class Elem>
void dw3_pack(const C3Params& p, Elem* dst, cudaStream_t stream)
{
    constexpr int kThreads = 256;
    constexpr int Vec = 16 / int(sizeof(Elem));
    const int64_t total = int64_t(p.kd) * p.kh * p.kw * ((p.ic + Vec - 1) / Vec);
    const unsigned blocks =
        static_cast<unsigned>(std::min<int64_t>((total + kThreads - 1) / kThreads, 4096));
    dw3_pack_kernel<Elem, kThreads>
        <<<blocks, kThreads, 0, stream>>>(static_cast<const Elem*>(p.w), dst, p);
}

template <class Elem>
bool dw3_run(const C3Params& p, int64_t batch, cudaStream_t stream)
{
    constexpr int Vec = 16 / int(sizeof(Elem));
    const int chunks = p.ic / Vec;
    // Every stride the lane steps by has to land on a 16 B bound, not just the
    // row: a view whose depths or heights are pitched takes the scalar path.
    const bool lane = p.in_c == 1 && p.out_c == 1 && p.ic % Vec == 0 &&
                      p.in_batch % Vec == 0 && p.in_d % Vec == 0 && p.in_h % Vec == 0 &&
                      p.in_w % Vec == 0 && p.out_batch % Vec == 0 && p.out_d % Vec == 0 &&
                      p.out_h % Vec == 0 && p.out_w % Vec == 0 &&
                      reinterpret_cast<uintptr_t>(p.in) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(p.out) % 16 == 0 && p.kd <= kD3AxisMax &&
                      p.kh <= kD3AxisMax && p.kw <= 16 && p.sw <= kD3StrideMax;
    // The width tile: a lane thread is one 16 B channel run, so the block's
    // second axis is the row it walks. `blockIdx.z` then carries (batch, depth)
    // and the grid's height the output row. A channel count under one vector
    // leaves `chunks` zero, which is why this is only computed for the lane.
    int bx = 0, by = 0, ow_blocks = 0, chunk_groups = 0;
    bool grid_ok = false;
    if (lane) {
        bx = std::min(chunks, 32);
        by = std::min<int>(p.ow, kCudaBlockSize / bx);
        ow_blocks = (p.ow + by - 1) / by;
        chunk_groups = (chunks + bx - 1) / bx;
        grid_ok = p.oh <= 65535 && int64_t(batch) * p.od <= 65535 &&
                  int64_t(ow_blocks) * chunk_groups <= 65535;
    }

    // The weight once a call, into the GEMM workspace: the operator's own order
    // makes a tap's channel run a stride.
    detail::GemmWorkspace ws;
    if (grid_ok) {
        ws = detail::gemm_workspace_alloc(
            int64_t(p.kd) * p.kh * p.kw * p.ic * int64_t(sizeof(Elem)), stream);
    }
    if (ws.ptr != nullptr) {
        dw3_pack<Elem>(p, static_cast<Elem*>(ws.ptr), stream);
        C3Params q = p;
        q.w = ws.ptr;
        dw3_kernel<Elem, Vec><<<dim3(unsigned(ow_blocks) * unsigned(chunk_groups),
                                     unsigned(p.oh), unsigned(int64_t(batch) * p.od)),
                                dim3(unsigned(bx), unsigned(by)), 0, stream>>>(q, ow_blocks);
        detail::gemm_workspace_free(ws, stream);
        return cuda_launch_status() == Status::ok;
    }

    const int64_t total = batch * p.oc * p.od * p.oh * p.ow;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>((total + kCudaBlockSize - 1) / kCudaBlockSize, int64_t(65535)));
    dw3_scalar_kernel<Elem><<<blocks, kCudaBlockSize, 0, stream>>>(p, total);
    return cuda_launch_status() == Status::ok;
}

} // anonymous namespace

bool transpose_conv3d_depthwise_cuda(const C3Params& p, int64_t batch, bool fp32,
                                     cudaStream_t stream)
{
    // One input and one output channel a group, on both sides: the weight's IC
    // stride is then the tap list and its OC/G axis is a singleton.
    if (p.groups != p.ic || p.ocg != 1 || p.icg != 1 || p.ic != p.oc || p.oc <= 0 ||
        batch <= 0) {
        return false;
    }
    return fp32 ? dw3_run<float>(p, batch, stream) : dw3_run<__half>(p, batch, stream);
}

} // namespace nnops::backend::cuda::conv3d
